//! One Llama-style decoder layer over a static cache as one kernel (issues
//! #505, #572 and #619; also with the biases Qwen2 has on its q, k and v
//! projections and the norms Qwen3 has on the heads of its queries and keys): the RMSNorm, the four attention projections, the rotary
//! embedding, the cache append, the attention, the two residual sums and the
//! gated MLP that a replayed trace otherwise issues as about twenty calls, each
//! with its own Python result object.
//!
//! **No arithmetic of its own.** Every step is the function the separate call
//! runs (`aten::rms_norm_rows`, `quant::multiply`, `aten::rope_rows`,
//! `aten::kv_append_f32`, `sdpa_decode::try_attend`, `aten::residual_sum`,
//! `aten::silu_mul`; `quant::multiply_group` gives `multiply`'s bits for several
//! weights over one input), on the same operands in the recorded order, so the layer
//! equals the separate calls bit for bit;
//! `tests/export/test_decoder_layer.py` holds it to that.
//!
//! What changes is what lies between the steps: no result wrapper, argument
//! tuple or dispatcher, and with nothing between them the pool's workers are
//! still spinning when the next step starts. `host_rows::Hot` tells the
//! row loops and the attention so, and they split work that is too small to
//! wake a sleeping worker for.
//!
//! The kernel declines (`Ok(Err(reason))`) only before the cache is written,
//! and the caller then runs the recorded nodes.

use crate::tensor::PyTensorBase;
use candle_core::quantized::QTensor;
use candle_core::{DType, Tensor};
use pyo3::prelude::*;
use std::sync::Arc;

/// The operands of one layer. `heads` and `head_dim` are the attention's.
pub(crate) struct Operands<'a> {
    pub(crate) x: &'a PyTensorBase,
    /// Weight, epsilon, and whether the inverse root is `pow(m, -0.5)`.
    pub(crate) norms: [(&'a PyTensorBase, f64, bool); 2],
    /// The same for the heads of the query and of the key, where there is one.
    pub(crate) head_norms: [Option<(&'a PyTensorBase, f64, bool)>; 2],
    /// q, k, v, o, gate, up, down.
    pub(crate) weights: [&'a PyTensorBase; 7],
    /// Of q, k and v.
    pub(crate) biases: [Option<&'a PyTensorBase>; 3],
    pub(crate) cos: &'a PyTensorBase,
    pub(crate) sin: &'a PyTensorBase,
    pub(crate) length: &'a PyTensorBase,
    pub(crate) step: i64,
    pub(crate) key: &'a PyTensorBase,
    pub(crate) value: &'a PyTensorBase,
    pub(crate) mask: Option<&'a PyTensorBase>,
    pub(crate) scale: Option<f64>,
    pub(crate) is_causal: bool,
    pub(crate) head_dim: usize,
}

const OP: &str = "torch._C fused decoder layer";

/// A contiguous dense `float32` host tensor, or `None`.
fn host_f32<'a>(t: &'a PyTensorBase) -> Option<&'a Tensor> {
    let inner = t.tensor().ok()?;
    let ok = t.tag() == crate::dtype::TorchDType::Float32
        && inner.dtype() == DType::F32
        && inner.device().is_cpu();
    ok.then_some(inner)
}

pub(crate) fn decoder_layer_f32(py: Python<'_>, a: &Operands<'_>) -> PyResult<Result<Py<PyAny>, String>> {
    let no = |why: &str| Ok(Err(why.to_owned()));
    if crate::tensor::grad_enabled_flag() {
        return no("grad mode is on");
    }
    if crate::flash::reference_enabled() {
        return no("the reference attention kernel is on");
    }
    let (Some(x), Some(cos), Some(sin), Some(key), Some(value), Some(w1), Some(w2)) = (
        host_f32(a.x),
        host_f32(a.cos),
        host_f32(a.sin),
        host_f32(a.key),
        host_f32(a.value),
        host_f32(a.norms[0].0),
        host_f32(a.norms[1].0),
    ) else {
        return no("an operand is not a dense float32 host tensor");
    };
    let mask = match a.mask {
        None => None,
        Some(m) => match host_f32(m) {
            Some(m) => Some(m),
            None => return no("the mask is not a dense float32 host tensor"),
        },
    };
    let (Ok((b, l, dim)), Ok((_, hk, _, d))) = (x.dims3(), key.dims4()) else {
        return no("the input is not 3-D or a cache is not 4-D");
    };
    if !x.is_contiguous() || x.elem_count() == 0 || d == 0 || d != a.head_dim {
        return no("the input is not contiguous, is empty, or the head size differs from the cache's");
    }
    if [w1, w2].iter().any(|w| w.dims() != [dim] || !w.is_contiguous()) {
        return no("a norm's weight is not one contiguous row of the input's size");
    }
    let mut weights: Vec<&Arc<QTensor>> = Vec::with_capacity(7);
    for w in a.weights {
        match w.qtensor(OP) {
            Ok(q) if q.device().is_cpu() && q.shape().rank() == 2 => weights.push(q),
            _ => return no("a projection's weight is not a quantised host matrix"),
        }
    }
    let shape = |k: usize| {
        let dims = weights[k].shape().dims();
        (dims[0], dims[1])
    };
    let (wide, hidden) = (shape(0).0, shape(4).0);
    let fits = wide != 0
        && wide % d == 0
        && shape(0) == (wide, dim)
        && shape(1) == (hk * d, dim)
        && shape(2) == (hk * d, dim)
        && shape(3) == (dim, wide)
        && hidden != 0
        && shape(4) == (hidden, dim)
        && shape(5) == (hidden, dim)
        && shape(6) == (dim, hidden);
    if !fits {
        return no("the projections' shapes are not one layer's");
    }
    // A row of `n` floats, or nothing where the layer has none.
    let row = |t: Option<&'_ PyTensorBase>, n: usize| -> Result<Option<Tensor>, ()> {
        t.map(|t| host_f32(t).filter(|t| t.dims() == [n] && t.is_contiguous()).cloned().ok_or(())).transpose()
    };
    let head_norms = [row(a.head_norms[0].map(|n| n.0), d), row(a.head_norms[1].map(|n| n.0), d)];
    let [Ok(q_norm), Ok(k_norm)] = head_norms else {
        return no("the weight of a norm over the heads is not one contiguous row of the head size");
    };
    let biases = [row(a.biases[0], wide), row(a.biases[1], hk * d), row(a.biases[2], hk * d)];
    let [Ok(q_bias), Ok(k_bias), Ok(v_bias)] = biases else {
        return no("a projection's bias is not one contiguous row of its size");
    };
    let h = wide / d;
    let scale = a.scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let err = |e| crate::err::candle_err(OP, e);

    let _hot = crate::host_rows::Hot::begin();
    let mut laps = crate::capture::Laps::begin();
    let Some(normed) = crate::aten::rms_norm_rows(x, w1, a.norms[0].1, a.norms[0].2).map_err(err)? else {
        return no("the first norm is not one the row kernel takes");
    };
    laps.lap("layer: norm 1");
    // `view(b, l, heads, d).transpose(1, 2)` of a projection, without a copy.
    let projected = crate::quant::multiply_group(&weights[..3], &normed).map_err(err)?;
    let heads = |k: usize, heads: usize, bias: &Option<Tensor>, norm: &Option<Tensor>| {
        let split = match bias {
            Some(bias) => projected[k].broadcast_add(bias)?,
            None => projected[k].clone(),
        };
        let split = split.reshape((b, l, heads, d))?;
        let split = match (norm, a.head_norms.get(k).copied().flatten()) {
            (Some(weight), Some((_, eps, power))) => crate::aten::rms_norm_rows(&split, weight, eps, power)?,
            _ => Some(split),
        };
        split.map(|split| split.transpose(1, 2)).transpose()
    };
    let (Some(q), Some(k), Some(v)) = (
        heads(0, h, &q_bias, &q_norm).map_err(err)?,
        heads(1, hk, &k_bias, &k_norm).map_err(err)?,
        heads(2, hk, &v_bias, &None).map_err(err)?,
    ) else {
        return no("a norm over the heads is not one the row kernel takes");
    };
    laps.lap("layer: q k v");
    let q = match crate::aten::rope_rows(&q, cos, sin) {
        Ok(q) => q.map_err(err)?,
        Err(why) => return Ok(Err(why)),
    };
    let k = match crate::aten::rope_rows(&k, cos, sin) {
        Ok(k) => k.map_err(err)?,
        Err(why) => return Ok(Err(why)),
    };
    laps.lap("layer: rope");
    // Asked before the cache is written: past this point nothing may decline.
    if !crate::sdpa_decode::claims(&q, key, value, mask, scale, a.is_causal) {
        return no("the attention is not one the decode kernel takes");
    }
    let (k, v) = (PyTensorBase::new(k)?, PyTensorBase::new(v)?);
    if let Err(why) = crate::aten::kv_append_f32(a.length, a.step, l, [(a.key, &k), (a.value, &v)])? {
        return Ok(Err(why));
    }

    laps.lap("layer: cache append");
    let broken = |what: &str| pyo3::exceptions::PyRuntimeError::new_err(format!("{OP}: {what} after the cache was written"));
    let Some(attended) = crate::sdpa_decode::try_attend(&q, key, value, mask, scale, a.is_causal) else {
        return Err(broken("the attention declined"));
    };
    let attended = attended
        .and_then(|(out, _)| out.transpose(1, 2)?.contiguous()?.reshape((b, l, wide)))
        .map_err(err)?;
    laps.lap("layer: attention");
    let attended = crate::quant::multiply(weights[3], &attended).map_err(err)?;
    laps.lap("layer: o");
    let Some(mid) = crate::aten::residual_sum(x, &attended).map_err(err)? else {
        return Err(broken("the first residual declined"));
    };
    let Some(normed) = crate::aten::rms_norm_rows(&mid, w2, a.norms[1].1, a.norms[1].2).map_err(err)? else {
        return Err(broken("the second norm declined"));
    };
    laps.lap("layer: sum 1, norm 2");
    let gate_up = crate::quant::multiply_group(&weights[4..6], &normed).map_err(err)?;
    laps.lap("layer: gate up");
    let gated = crate::aten::silu_mul(&gate_up[0], &gate_up[1]).map_err(err)?;
    laps.lap("layer: silu mul");
    let down = crate::quant::multiply(weights[6], &gated).map_err(err)?;
    laps.lap("layer: down");
    let Some(out) = crate::aten::residual_sum(&mid, &down).map_err(err)? else {
        return Err(broken("the second residual declined"));
    };
    let out = PyTensorBase::new(out)?.into_pyobject(py)?.into_any().unbind();
    let out = crate::tensor::promote(py, out)?;
    laps.lap("layer: sum 2, result");
    Ok(Ok(out))
}
