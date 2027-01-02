//! A run of `float32` steps as one kernel (issue #629). Gemma 4's layer has a norm
//! before and after everything, a gated MLP with `gelu` and a third block for the
//! inputs each layer has of its own: from the attention's output projection to the
//! end of the layer that is fifteen calls in a row, each with an argument tuple, a
//! result object and, for most, the dispatcher.
//!
//! **No arithmetic of its own.** A step is the function the separate call runs, on
//! the same operands in the recorded order, so a run equals its nodes bit for bit;
//! `tests/export/test_float_run.py` holds it to that.
//!
//! Nothing a run does is seen outside before its end, so it may decline at any step
//! (`Ok(Err(reason))`), and the caller then issues the recorded nodes.

use crate::capture::{Env, Ref, ViewStep};
use crate::dtype::TorchDType;
use crate::tensor::PyTensorBase;
use candle_core::{DType, Tensor};
use pyo3::prelude::*;

/// Where a step finds an operand.
pub(crate) enum Operand {
    /// A value from before the run.
    Outside(Ref),
    /// What step `.0` of the run made.
    Step(usize),
}

pub(crate) enum Op {
    /// `x`, the weight, the epsilon and whether the inverse root is `pow(m, -0.5)`.
    RmsNorm(Operand, Operand, f64, bool),
    /// `_C._quantized_linear` without a bias.
    Linear(Operand, Operand),
    /// `_C._quantized_linear_srq`: the input, then its other five arguments.
    Srq(Operand, usize),
    /// `gelu(approximate="tanh")`.
    Gelu(Operand),
    Add(Operand, Operand),
    /// Of two tensors of one shape, or of a tensor and a single value.
    Mul(Operand, Operand),
    /// Views of a value one after another.
    Views(Operand, Vec<ViewStep>),
    /// The rotary embedding of a value by a cosine and a sine.
    Rope(Operand, Operand, Operand),
    /// A pure call made before, whose result this is.
    Same(Ref),
}

pub(crate) struct Step {
    /// The node whose result this is.
    pub(crate) node: usize,
    pub(crate) op: Op,
    /// Whether something after the run reads the result.
    pub(crate) kept: bool,
    /// The steps whose results nothing reads after this one.
    pub(crate) done: Vec<usize>,
}

/// The dense `float32` host tensor in `value`.
fn host(value: &Bound<'_, PyAny>) -> Option<Tensor> {
    let t = value.cast::<PyTensorBase>().ok()?.borrow();
    let inner = t.tensor().ok()?;
    (t.tag() == TorchDType::Float32 && inner.dtype() == DType::F32 && inner.device().is_cpu()).then(|| inner.clone())
}

/// The results of the kept steps, with their nodes. `rest(node)` gives the arguments of
/// an [`Op::Srq`] after its input.
pub(crate) fn run<'py>(
    py: Python<'py>,
    env: &Env,
    steps: &[Step],
    rest: impl Fn(usize) -> PyResult<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Result<Vec<(usize, Py<PyAny>)>, String>> {
    if crate::tensor::grad_enabled_flag() {
        return Ok(Err("grad mode is on".to_owned()));
    }
    let _hot = crate::host_rows::Hot::begin();
    let mut laps = crate::capture::Laps::begin();
    let mut made: Vec<Option<Tensor>> = (0..steps.len()).map(|_| None).collect();
    let mut kept = Vec::new();
    for (at, step) in steps.iter().enumerate() {
        let read = |from: &Operand| -> PyResult<Option<Tensor>> {
            Ok(match from {
                Operand::Outside(r) => host(&env.get(py, *r)?),
                Operand::Step(k) => made[*k].clone(),
            })
        };
        let both = |a: &Operand, b: &Operand| -> PyResult<Option<(Tensor, Tensor)>> { Ok(read(a)?.zip(read(b)?)) };
        let (name, out) = match &step.op {
            Op::RmsNorm(x, weight, eps, power) => (
                "fused.rms_norm_f32",
                both(x, weight)?.map(|(x, weight)| crate::aten::rms_norm_rows(&x, &weight, *eps, *power)).transpose().map(Option::flatten),
            ),
            Op::Linear(x, weight) => {
                let Operand::Outside(weight) = weight else { return Ok(Err("a weight was made in the run".to_owned())) };
                let weight = env.get(py, *weight)?;
                let weight = weight.cast::<PyTensorBase>()?.borrow();
                let q = weight.qtensor("torch._C fused run")?;
                let x = read(x)?.filter(|x| {
                    let fits = q.shape().dims2().is_ok_and(|(_, columns)| x.dims().last() == Some(&columns));
                    fits && q.device().is_cpu() && x.is_contiguous() && x.elem_count() > 0
                });
                ("torchnative.quantized_linear", x.map(|x| crate::product::multiply(q, &x)).transpose())
            }
            Op::Srq(x, node) => {
                let x = read(x)?;
                let rest = rest(*node)?;
                (crate::quant::QUANTIZED_LINEAR_SRQ_OP, Ok(x.map(|x| crate::quant::srq_product(&x, &rest)).transpose()?))
            }
            Op::Gelu(x) => ("aten.gelu.default", read(x)?.map(|x| crate::aten::gelu_tanh(&x)).transpose()),
            Op::Add(a, b) => ("aten.add.Tensor", both(a, b)?.map(|(a, b)| crate::aten::residual_sum(&a, &b)).transpose().map(Option::flatten)),
            Op::Mul(a, b) => ("aten.mul.Tensor", both(a, b)?.map(|(a, b)| crate::aten::product(&a, &b)).transpose().map(Option::flatten)),
            Op::Views(x, views) => ("fused.view_chain", Ok(read(x)?.and_then(|x| views.iter().try_fold(x, |x, view| crate::aten::view_step(&x, view))))),
            Op::Rope(x, cos, sin) => match both(cos, sin)?.zip(read(x)?).map(|((cos, sin), x)| crate::aten::rope_rows(&x, &cos, &sin)) {
                Some(Ok(out)) => ("fused.rope_f32", out.map(Some)),
                Some(Err(why)) => return Ok(Err(why)),
                None => ("fused.rope_f32", Ok(None)),
            },
            Op::Same(first) => ("same", Ok(host(&env.get(py, *first)?))),
        };
        let out = out.map(|out| out.filter(|out| out.elem_count() > 0));
        let Some(out) = out.map_err(|e| crate::err::candle_err(name, e))? else {
            return Ok(Err(format!("node {} ({name}) has operands the run does not take", step.node)));
        };
        if step.kept {
            let out = PyTensorBase::new(out.clone())?.into_pyobject(py)?.into_any().unbind();
            kept.push((step.node, crate::tensor::promote(py, out)?));
        }
        made[at] = Some(out);
        for &done in &step.done {
            made[done] = None;
        }
        laps.lap(name);
    }
    Ok(Ok(kept))
}
