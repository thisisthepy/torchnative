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
//! equals the separate calls bit for bit. One exception, on Apple: from
//! `PROMPT_ROWS` rows of one sequence, where the products are float GEMMs, the
//! attention's are too (`sdpa_decode::try_attend_prompt`), and the layer is
//! within a tolerance of the separate calls.
//! `tests/export/test_decoder_layer.py` holds it to both.
//!
//! What changes is what lies between the steps: no result wrapper, argument
//! tuple or dispatcher, and with nothing between them the pool's workers are
//! still spinning when the next step starts. `host_rows::Hot` tells the
//! row loops and the attention so, and they split work that is too small to
//! wake a sleeping worker for.
//!
//! A decode step, one token of one sequence, goes through `one_token`: the same
//! functions on plain slices of memory that the thread keeps from layer to
//! layer (issue #609). The other calls make a tensor of every step's result.
//!
//! The kernel declines (`Ok(Err(reason))`) only before the cache is written,
//! and the caller then runs the recorded nodes.

use crate::aten::Rows;
use crate::tensor::PyTensorBase;
use candle_core::quantized::QTensor;
use candle_core::{CpuStorage, DType, Device, Storage, Tensor};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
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

/// Rows of one sequence from which the attention may be `try_attend_prompt`.
const PROMPT_ROWS: usize = 96;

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
    if b * l == 1 && weights.iter().all(|w| crate::quant::row_goes_in_group(w)) {
        let layer = Layer {
            a,
            x,
            norms: [w1, w2],
            weights: &weights,
            cos,
            sin,
            key,
            value,
            mask,
            head_norms: [&q_norm, &k_norm],
            biases: [&q_bias, &k_bias, &v_bias],
            scale,
            heads: [h, hk, hk],
            hidden,
        };
        if let Some(done) = BUFFERS.with(|buffers| one_token(py, &layer, &mut buffers.borrow_mut()))? {
            return Ok(done);
        }
    }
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
    if let Err(why) = crate::aten::kv_append_f32(a.length, a.step, l, [(a.key, Rows::Of(&k)), (a.value, Rows::Of(&v))])? {
        return Ok(Err(why));
    }

    laps.lap("layer: cache append");
    let broken = |what: &str| pyo3::exceptions::PyRuntimeError::new_err(format!("{OP}: {what} after the cache was written"));
    // A prompt whose products are float GEMMs already has bits that depend on its
    // number of rows, so its attention may be one too. Not for a batch.
    let prompt = b == 1 && l >= PROMPT_ROWS && weights.iter().all(|w| crate::quant::prefill_dense(l, w));
    let attend = if prompt { crate::sdpa_decode::try_attend_prompt } else { crate::sdpa_decode::try_attend };
    let Some(attended) = attend(&q, key, value, mask, scale, a.is_causal) else {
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

/// What `decoder_layer_f32` has checked, for `one_token`.
struct Layer<'a> {
    a: &'a Operands<'a>,
    x: &'a Tensor,
    norms: [&'a Tensor; 2],
    /// q, k, v, o, gate, up, down.
    weights: &'a [&'a Arc<QTensor>],
    cos: &'a Tensor,
    sin: &'a Tensor,
    key: &'a Tensor,
    value: &'a Tensor,
    mask: Option<&'a Tensor>,
    head_norms: [&'a Option<Tensor>; 2],
    biases: [&'a Option<Tensor>; 3],
    scale: f64,
    /// Of q, k and v.
    heads: [usize; 3],
    hidden: usize,
}

/// Layers that `one_token` ran to the end.
pub(crate) static ONE_TOKEN: AtomicU64 = AtomicU64::new(0);

/// The memory of `one_token`: a few rows of the widest layer that ran.
#[derive(Default)]
struct Buffers {
    floats: Vec<f32>,
    roots: Vec<f32>,
}

thread_local! {
    static BUFFERS: std::cell::RefCell<Buffers> = std::cell::RefCell::default();
}

/// `f` of the floats of contiguous `float32` host tensors, read-locked meanwhile.
fn floats<const N: usize, T>(tensors: [&Tensor; N], f: impl FnOnce([&[f32]; N]) -> T) -> Option<T> {
    let held = tensors.map(|t| t.storage_and_layout());
    let mut slices: [&[f32]; N] = [&[]; N];
    for (slice, (guard, layout)) in slices.iter_mut().zip(&held) {
        let (Storage::Cpu(CpuStorage::F32(data)), Some((from, to))) = (&**guard, layout.contiguous_offsets()) else {
            return None;
        };
        *slice = &data[from..to];
    }
    Some(f(slices))
}

/// The layer for one token of one sequence, where every weight's product goes
/// to `matmul_group`; `None`, with nothing written to the cache, for operands
/// that are left to the general steps.
fn one_token(
    py: Python<'_>,
    layer: &Layer<'_>,
    buffers: &mut Buffers,
) -> PyResult<Option<Result<Py<PyAny>, String>>> {
    let a = layer.a;
    let (dim, d, [h, hk, _]) = (layer.x.elem_count(), a.head_dim, layer.heads);
    let (wide, narrow) = (h * d, hk * d);
    if [layer.cos, layer.sin].iter().any(|t| t.dims() != [1, 1, 1, d] || !t.is_contiguous())
        || d % 2 != 0
        || !crate::sdpa_decode::claims_row(h, layer.key, layer.value, layer.mask, layer.scale, a.is_causal)
    {
        return Ok(None);
    }
    let err = |e| crate::err::candle_err(OP, e);
    let broken = |what: &str| pyo3::exceptions::PyRuntimeError::new_err(format!("{OP}: {what} after the cache was written"));
    // Every part is written whole before it is read, so what an earlier layer
    // left in it does not matter.
    let sizes = [dim, dim, wide, narrow, narrow, wide.max(narrow), h, layer.hidden, layer.hidden, layer.hidden];
    let need = sizes.iter().sum();
    let Buffers { floats: memory, roots } = buffers;
    if memory.len() < need {
        memory.resize(need, 0.0);
    }
    let mut rest = &mut memory[..need];
    let [normed, mid, q, k, v, spare, lse, gate, up, gated] = sizes.map(|size| {
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(size);
        rest = tail;
        part
    });
    let product = |weights: &[&Arc<QTensor>], x: &[f32], out: &mut [&mut [f32]]| match weights {
        [w] => QTensor::matmul_group_into(&[w.as_ref()], x, out),
        [w0, w1] => QTensor::matmul_group_into(&[w0.as_ref(), w1.as_ref()], x, out),
        [w0, w1, w2] => QTensor::matmul_group_into(&[w0.as_ref(), w1.as_ref(), w2.as_ref()], x, out),
        _ => Ok(false),
    };

    let mut laps = crate::capture::Laps::begin();
    let ((eps1, power1), (eps2, power2)) = ((a.norms[0].1, a.norms[0].2), (a.norms[1].1, a.norms[1].2));
    let Some(()) = floats([layer.x, layer.norms[0]], |[x, w]| {
        crate::aten::rms_norm_into(x, w, eps1, power1, roots, normed);
    }) else {
        return Ok(None);
    };
    laps.lap("layer: norm 1");
    if !product(&layer.weights[..3], normed, &mut [&mut *q, &mut *k, &mut *v]).map_err(err)? {
        return Ok(None);
    }
    for (row, bias) in [&mut *q, &mut *k, &mut *v].into_iter().zip(layer.biases) {
        if let Some(bias) = bias {
            let Some(()) = floats([bias], |[bias]| row.iter_mut().zip(bias).for_each(|(x, b)| *x += b)) else {
                return Ok(None);
            };
        }
    }
    for ((row, weight), norm) in [&mut *q, &mut *k].into_iter().zip(layer.head_norms).zip(a.head_norms) {
        if let (Some(weight), Some((_, eps, power))) = (weight, norm) {
            let out = &mut spare[..row.len()];
            let Some(()) = floats([weight], |[w]| crate::aten::rms_norm_into(row, w, eps, power, roots, out)) else {
                return Ok(None);
            };
            row.copy_from_slice(out);
        }
    }
    laps.lap("layer: q k v");
    let Some(()) = floats([layer.cos, layer.sin], |[cos, sin]| {
        for row in [&mut *q, &mut *k] {
            let out = &mut spare[..row.len()];
            for (head, out) in row.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                crate::aten::rope_row(head, cos, sin, out);
            }
            row.copy_from_slice(out);
        }
    }) else {
        return Ok(None);
    };
    laps.lap("layer: rope");
    if let Err(why) = crate::aten::kv_append_f32(a.length, a.step, 1, [(a.key, Rows::One(k)), (a.value, Rows::One(v))])? {
        return Ok(Some(Err(why)));
    }
    laps.lap("layer: cache append");
    let attended = &mut spare[..wide];
    crate::sdpa_decode::attend_row(q, layer.key, layer.value, layer.mask, layer.scale, a.is_causal, attended, lse)
        .ok_or_else(|| broken("the attention declined"))?;
    laps.lap("layer: attention");
    let multiplied = |done: bool| if done { Ok(()) } else { Err(broken("a product declined")) };
    multiplied(product(&layer.weights[3..4], attended, &mut [&mut *mid]).map_err(err)?)?;
    laps.lap("layer: o");
    floats([layer.x, layer.norms[1]], |[x, w]| {
        mid.iter_mut().zip(x).for_each(|(m, x)| *m += x);
        crate::aten::rms_norm_into(mid, w, eps2, power2, roots, normed);
    })
    .ok_or_else(|| broken("the second norm declined"))?;
    laps.lap("layer: sum 1, norm 2");
    multiplied(product(&layer.weights[4..6], normed, &mut [&mut *gate, &mut *up]).map_err(err)?)?;
    laps.lap("layer: gate up");
    crate::aten::silu_mul_into(gate, up, gated);
    laps.lap("layer: silu mul");
    let mut out = vec![0f32; dim];
    multiplied(product(&layer.weights[6..7], gated, &mut [&mut out[..]]).map_err(err)?)?;
    laps.lap("layer: down");
    out.iter_mut().zip(&*mid).for_each(|(o, m)| *o += m);
    let out = Tensor::from_vec(out, layer.x.dims(), &Device::Cpu).map_err(err)?;
    let out = PyTensorBase::new(out)?.into_pyobject(py)?.into_any().unbind();
    let out = crate::tensor::promote(py, out)?;
    ONE_TOKEN.fetch_add(1, Ordering::Relaxed);
    laps.lap("layer: sum 2, result");
    Ok(Some(Ok(out)))
}
