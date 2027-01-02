//! Block quantisation -- candle's `QTensor`, seen from Python.
//!
//! **Why this is a module and not eight more ops in `aten.rs`.** There is no
//! aten operator this implements. Upstream's quantisation surface
//! (`torch.quantize_per_tensor`, `aten::_int_mm`, `aten::_weight_int8pack_mm`,
//! `aten::_dyn_quant_matmul_4bit`) names per-tensor-affine `int8` and KleidiAI
//! 4-bit packs, and docs/numerics/DTYPE.md §6.1 measured what the non-KleidiAI half of
//! that actually is: the pack casts every `uint8` nibble to `float32` and
//! concatenates, so it *grows* the weight. Wearing those names over a GGML
//! k-quant would be claiming a contract this does not honour. So the entrances
//! carry a leading underscore and no aten name, exactly as `_tensor_from_flat`
//! does, and docs/graph/QUANT2.md §7 records what it would take to earn the names.
//!
//! **What this buys and what it does not.** It replaces a leaf -- one
//! `nn.Linear` at a time, from Python, at run time. It does not fuse, does not
//! see a graph, and cannot reach anything a module boundary hides. That
//! ceiling is structural and is the reason docs/graph/DECOMP.md's path is not made
//! redundant by this one.
//!
//! The verification axis is docs/graph/QUANT2.md §2 and it is not a tolerance: the
//! Q8_0 and Q4_0 quantisers are reimplemented from the format in
//! `tests/_support/ggml_ref.py` and the blob compared **byte for byte**, and the
//! dequantiser is reimplemented for those two plus Q4K and the reconstruction
//! compared **bit for bit** as `float32`. What is left to a bound is only the
//! part that is genuinely lossy, and that bound has a floor as well as a
//! ceiling so that "no quantisation happened" fails it.
use std::borrow::Cow;
use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{Device, Module};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};

use crate::dtype::TorchDType;
use crate::err::{candle_err, not_implemented};
use crate::tensor::PyTensorBase;

/// The spelling of a `GgmlDType` on the Python side.
///
/// GGML's own lower-case names, because the blob these produce is GGML's blob:
/// a `q4_k` tensor written out here has the byte layout `llama.cpp` reads, and
/// calling it something else would hide that. The `_k` suffix is spelled with
/// the underscore GGUF uses in its type names (`Q4_K`), not candle's Rust
/// identifier (`Q4K`).
pub fn format_name(dtype: GgmlDType) -> &'static str {
    match dtype {
        GgmlDType::F32 => "f32",
        GgmlDType::F16 => "f16",
        GgmlDType::BF16 => "bf16",
        GgmlDType::Q4_0 => "q4_0",
        GgmlDType::Q4_1 => "q4_1",
        GgmlDType::Q5_0 => "q5_0",
        GgmlDType::Q5_1 => "q5_1",
        GgmlDType::Q8_0 => "q8_0",
        GgmlDType::Q8_1 => "q8_1",
        GgmlDType::Q2K => "q2_k",
        GgmlDType::Q3K => "q3_k",
        GgmlDType::Q4K => "q4_k",
        GgmlDType::Q5K => "q5_k",
        GgmlDType::Q6K => "q6_k",
        GgmlDType::Q8K => "q8_k",
    }
}

/// Every format this build can hold, in the order `_quantized_formats()`
/// reports them. Derived from the `GgmlDType` enum rather than written twice:
/// a candle upgrade that adds a format makes `format_name` fail to compile,
/// and this list follows from it.
const ALL_FORMATS: [GgmlDType; 15] = [
    GgmlDType::F32,
    GgmlDType::F16,
    GgmlDType::BF16,
    GgmlDType::Q4_0,
    GgmlDType::Q4_1,
    GgmlDType::Q5_0,
    GgmlDType::Q5_1,
    GgmlDType::Q8_0,
    GgmlDType::Q8_1,
    GgmlDType::Q2K,
    GgmlDType::Q3K,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
    GgmlDType::Q8K,
];

/// The inverse, refusing by name. A typo in a format string is the kind of
/// thing that would otherwise quietly pick a default and produce a model that
/// is merely worse, so there is no default.
fn format_from_name(op: &str, name: &str) -> PyResult<GgmlDType> {
    ALL_FORMATS
        .into_iter()
        .find(|d| format_name(*d) == name)
        .ok_or_else(|| {
            not_implemented(format!(
                "{op}: unknown quantisation format {name:?}. This build has: {}",
                ALL_FORMATS
                    .into_iter()
                    .map(format_name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
}

/// `_C._quantized_formats()` -- what `_quantize` will accept.
#[pyfunction]
fn _quantized_formats() -> Vec<&'static str> {
    ALL_FORMATS.into_iter().map(format_name).collect()
}

/// `_C._quantized_rows_kernel()` -- what multiplies several activation rows by
/// a `q4_0` or `q8_0` weight on this CPU: `smmla`, `sdot`, or `ggml` for
/// candle's own one-row kernels (issue #541).
#[pyfunction]
fn _quantized_rows_kernel() -> &'static str {
    candle_core::quantized::rows_kernel()
}

/// `_C._quantized_few_rows_kernel()` -- what multiplied two or three rows left over after
/// the fours since this was last asked (issue #623): `"smmla"`, `"sdot"`, `"in the file"` (weights that are not packed, issue #608) or `"none"`.
/// The kernel that ran says so itself, for a test to know which one did.
#[pyfunction]
fn _quantized_few_rows_kernel() -> &'static str {
    candle_core::quantized::few_rows_kernel()
}

/// `_C._quantize(t, format)` -- a dense tensor to a block-quantised one.
///
/// The result's dtype tag is `float32` and not a `q*` tag; the argument for
/// that is on `PyTensorBase::quantized`.
///
/// **`Q8_1` and `Q8_K` are refused here even though candle can hold them.**
/// They are activation-side formats: `vec_dot` consumes them as the *right*
/// operand and no `GgmlType::VecDotType` names them as a weight, so a weight
/// quantised to either reaches `QMatMul` and fails inside candle with a
/// message about block types. Refusing at the door names the reason instead.
/// docs/graph/QUANT2.md §6.
#[pyfunction]
#[pyo3(name = "_quantize")]
fn quantize(py: Python<'_>, tensor: PyTensorBase, format: &str) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantize";
    let dtype = format_from_name(OP, format)?;
    if matches!(dtype, GgmlDType::Q8_1 | GgmlDType::Q8K) {
        return Err(not_implemented(format!(
            "{OP}: {format} is an activation-side block format -- candle quantises \
             the *input* to it inside vec_dot and no weight format names it as a \
             VecDotType, so a weight stored this way has no matmul. Use q8_0."
        )));
    }
    let src = tensor.tensor()?;
    // Checked here rather than left to candle's `check_shape`, which raises a
    // `RuntimeError` phrased as an internal invariant. This is the wall a
    // caller actually hits -- SmolLM2-135M is 576 wide and no 256-element
    // k-quant can hold a 576-column weight (docs/graph/QUANT2.md §5.2) -- so it
    // refuses by name, at the door, saying which multiple it wanted. The
    // module replacement in `torchnative/quant` groups its skips by this
    // message, so the phrasing is what makes a new wall visible as a new line
    // rather than as a count that got smaller.
    let block = dtype.block_size();
    match src.dims().last() {
        Some(&last) if last.is_multiple_of(block) => {}
        Some(&last) => {
            return Err(not_implemented(format!(
                "{OP}: {format} stores {block} elements per block, so it must have \
                 their last dim divisible by block size -- got {last}, which is not \
                 a multiple of {block} (shape {:?})",
                src.dims()
            )))
        }
        None => {
            return Err(not_implemented(format!(
                "{OP}: a 0-d tensor cannot be quantised"
            )))
        }
    }
    // candle's `QTensor::quantize` reads the whole storage buffer, ignoring
    // the layout, so any view of a larger buffer (`rows[s:s+n]`, even with
    // `s == 0`) panicked in `copy_from_slice` once the buffer was bigger than
    // the view. The layout alone cannot say whether the buffer is larger, so
    // the input is always copied into storage of its own first.
    let owned = src.force_contiguous().map_err(|e| candle_err(OP, e))?;
    let src = &owned;
    let q = QTensor::quantize(src, dtype).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::quantized(Arc::new(q), TorchDType::Float32);
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// `_C._dequantize(t)` -- back to a dense `float32` tensor.
///
/// This is the round trip the verification axis is built on: it is
/// deterministic, it needs no model, and `tests/_support/ggml_ref.py` reimplements it
/// from the format so the comparison is against an independent derivation
/// rather than against candle restating itself.
#[pyfunction]
#[pyo3(name = "_dequantize")]
fn dequantize(py: Python<'_>, tensor: PyTensorBase) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._dequantize";
    let q = tensor.qtensor(OP)?;
    let device = q.device();
    let dense = q.dequantize(&device).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::new(dense)?;
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// `_C._quantized_format(t)` -- `"q4_k"` and friends.
#[pyfunction]
#[pyo3(name = "_quantized_format")]
fn quantized_format(tensor: PyTensorBase) -> PyResult<&'static str> {
    Ok(format_name(
        tensor.qtensor("torch._C._quantized_format")?.dtype(),
    ))
}

/// `_C._quantized_nbytes(t)` -- what the weight actually costs.
///
/// The question `element_size()` refuses, answered. `numel()` divided by this
/// is the compression ratio, and it is the only honest way to state one: the
/// tag says `float32` and the blob is nothing of the kind. Takes a
/// `_PackedIntegers` too, whose bytes are those in its file.
#[pyfunction]
#[pyo3(name = "_quantized_nbytes")]
fn quantized_nbytes(tensor: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(packed) = tensor.cast::<crate::packed::PackedIntegers>() {
        return Ok(packed.get().nbytes());
    }
    Ok(tensor
        .extract::<PyTensorBase>()?
        .qtensor("torch._C._quantized_nbytes")?
        .storage_size_in_bytes())
}

/// `_C._quantized_blob(t)` -- the raw GGML bytes.
///
/// **This exists for the verification axis and nothing else.** It is what lets
/// `tests/_support/ggml_ref.py` compare candle's quantiser against an independent
/// reimplementation *byte for byte* rather than through a tolerance on the
/// reconstruction, which is the difference between checking the format and
/// checking that two lossy things are near each other. docs/graph/QUANT2.md §2.1.
#[pyfunction]
#[pyo3(name = "_quantized_blob")]
fn quantized_blob<'py>(py: Python<'py>, tensor: PyTensorBase) -> PyResult<Bound<'py, PyBytes>> {
    const OP: &str = "torch._C._quantized_blob";
    let q = tensor.qtensor(OP)?;
    let data = q.data().map_err(|e| candle_err(OP, e))?;
    Ok(PyBytes::new(py, &data))
}

/// `_C._quantized_from_blob(bytes, shape, format)` -- the other direction.
///
/// The half of the axis that checks the *reader*: hand candle a blob this
/// process did not produce (a reference one, or a deliberately corrupted one)
/// and see what it reconstructs. Without it, `dequantize(quantize(x))` could
/// only ever compare candle to itself.
#[pyfunction]
#[pyo3(name = "_quantized_from_blob")]
fn quantized_from_blob(
    py: Python<'_>,
    data: &[u8],
    shape: Vec<usize>,
    format: &str,
) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantized_from_blob";
    let dtype = format_from_name(OP, format)?;
    let elem_count: usize = shape.iter().product();
    let blocks = elem_count / dtype.block_size();
    let want = blocks * dtype.type_size();
    if !elem_count.is_multiple_of(dtype.block_size()) || data.len() != want {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{OP}: {format} stores {} elements in {} bytes, so a {shape:?} tensor \
             needs {want} bytes; got {}",
            dtype.block_size(),
            dtype.type_size(),
            data.len()
        )));
    }
    let storage = QStorage::from_data(Cow::Borrowed(data), &Device::Cpu, dtype)
        .map_err(|e| candle_err(OP, e))?;
    let q = QTensor::new(storage, shape).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::quantized(Arc::new(q), TorchDType::Float32);
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// `_C._quantized_linear(input, weight, bias)` -- `input @ weight.T + bias`,
/// with `weight` block-quantised.
///
/// The shape contract is `nn.Linear`'s, so the module replacement in
/// `torchnative/quant` is a swap and not a transpose: `weight` is
/// `(out_features, in_features)` exactly as `nn.Linear.weight` is, and
/// candle's `QMatMul` reads its `QTensor` as already transposed, which is the
/// same convention.
///
/// **`format="f32"` is the exactness control and it is load-bearing.**
/// `QMatMul::from_arc` dequantises F32/F16/BF16 up front and takes a plain
/// `matmul`, so this call with an `f32` "quantised" weight has to be *bit
/// identical* to `torch.nn.functional.linear`. That separates two claims which
/// a tolerance would blur: whether the wiring (transpose, bias, batch dims,
/// contiguity) is right, and whether the quantisation is close. The first is
/// checked exactly; only the second is checked with a bound.
///
/// The activation must be `float32`. `QMatMul::forward` accepts `f32` and
/// `f16` only and this shim's reduced-precision path is `bfloat16`
/// (docs/numerics/DTYPE.md §6.2), so widening would have to happen somewhere; doing it
/// silently here would hide a cost from whoever is measuring. Refused by name
/// until there is a measurement to put next to it.
///
/// Inside a capture region the call is recorded as one node named
/// [`QUANTIZED_LINEAR_OP`] (issue #540): it does not pass through the aten
/// dispatcher, so without this a replay would hand back the recorded result.
/// The replay runs it again through [`quantized_linear_call`].
#[pyfunction]
#[pyo3(name = "_quantized_linear")]
#[pyo3(signature = (input, weight, bias = None))]
fn quantized_linear_py(
    py: Python<'_>,
    input: Bound<'_, PyAny>,
    weight: Bound<'_, PyAny>,
    bias: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let out = quantized_linear(
        py,
        input.extract()?,
        weight.extract()?,
        bias.as_ref().map(|b| b.extract()).transpose()?,
    )?;
    if crate::capture::is_active() {
        let none = py.None().into_bound(py);
        let args = pyo3::types::PyTuple::new(py, [input, weight, bias.unwrap_or(none)])?;
        crate::capture::record(py, QUANTIZED_LINEAR_OP, &args, None, &out);
    }
    Ok(out)
}

/// Rows from which `_quantized_linear` dequantises the weight and runs the
/// dense GEMM instead of QMatMul (issue #541). `TORCHNATIVE_QPREFILL_ROWS`
/// overrides `default`; `0` turns the dense route off.
fn prefill_rows(default: usize) -> usize {
    static ROWS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| std::env::var("TORCHNATIVE_QPREFILL_ROWS").ok().and_then(|v| v.parse().ok())).unwrap_or(default)
}

/// `q.dequantize(cpu)` split by rows across the barrier pool: the same
/// `to_float` per block, so the same floats.
fn dequantize_parallel(q: &QTensor, rows: usize, cols: usize) -> candle_core::Result<candle_core::Tensor> {
    let mut out = vec![0f32; rows * cols];
    let pool = candle_core::utils::barrier_pool();
    // Whole groups of four rows: interleaved weights are read four at a time.
    let per = rows.div_ceil(pool.n_workers() + 1).next_multiple_of(4);
    let out_ptr = out.as_mut_ptr() as usize;
    let failed = std::sync::Mutex::new(None);
    pool.execute(|tid| {
        let start = (tid * per).min(rows);
        let end = rows.min(start + per);
        if start < end {
            // SAFETY: each worker writes its own rows of `out`, which outlives `execute`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start * cols), (end - start) * cols)
            };
            if let Err(e) = q.dequantize_rows(start, dst) {
                *failed.lock().unwrap() = Some(e);
            }
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => candle_core::Tensor::from_vec(out, (rows, cols), &Device::Cpu),
    }
}

/// The dense route on Apple (issue #610): each thread takes a tile of the weight
/// at a time, has `fill(row, column, width, tile)` write it into a buffer that stays in the cache, and adds the
/// tile's product to the output. The whole weight as floats is several times
/// the cache, and writing and reading it cost more than multiplying a prompt of
/// 128 rows. The tiles depend on the shapes only, not on the threads.
#[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
pub(crate) fn multiply_tiles(
    x: &[f32], n: usize, k: usize, fill: impl Fn(usize, usize, usize, &mut [f32]) -> candle_core::Result<()> + Sync,
) -> candle_core::Result<Vec<f32>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    extern "C" {
        // Accelerate's, which candle links: the BLAS symbol, by reference and by columns.
        fn sgemm_(
            transa: *const u8, transb: *const u8, m: *const i32, n: *const i32, k: *const i32, alpha: *const f32,
            a: *const f32, lda: *const i32, b: *const f32, ldb: *const i32, beta: *const f32, c: *mut f32, ldc: *const i32,
        );
    }
    /// Columns of a tile: whole blocks of every format.
    const WIDTH: usize = 768;
    thread_local! {
        static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let rows = x.len() / k;
    // A longer prompt pays for a larger tile: the GEMM packs `x` once for each.
    let height = if rows < 256 { 128 } else { 256 };
    let mut out = vec![0f32; rows * n];
    let (next, failed) = (AtomicUsize::new(0), std::sync::Mutex::new(None));
    let out_ptr = out.as_mut_ptr() as usize;
    candle_core::utils::barrier_pool().execute(|_| {
        TILE.with_borrow_mut(|tile| {
            tile.resize(height * WIDTH, 0.0);
            loop {
                let start = next.fetch_add(height, Ordering::Relaxed);
                if start >= n {
                    return;
                }
                let high = height.min(n - start);
                for from in (0..k).step_by(WIDTH) {
                    let width = WIDTH.min(k - from);
                    let tile = &mut tile[..high * width];
                    if let Err(e) = fill(start, from, width, tile) {
                        *failed.lock().unwrap() = Some(e);
                        return;
                    }
                    let beta = if from == 0 { 0f32 } else { 1f32 };
                    // SAFETY: by columns, the tile is `width x high`, `x` from `from` on
                    // `k x rows`, and the output from `start` on `n x rows`, all inside
                    // their buffers. No other thread has these `high` columns of the
                    // output, which outlives `execute`.
                    unsafe {
                        sgemm_(
                            &b'T', &b'N', &(high as i32), &(rows as i32), &(width as i32), &1f32,
                            tile.as_ptr(), &(width as i32), x.as_ptr().add(from), &(k as i32),
                            &beta, (out_ptr as *mut f32).add(start), &(n as i32),
                        );
                    }
                }
            }
        })
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Which prefill route an interleaved Q4_0/Q8_0 weight takes: `int` (QMatMul's
/// four-row `sdot`/`smmla` tiles, the decode path's own bits) or `dense`
/// (dequantise and float GEMM). `TORCHNATIVE_QPREFILL_KERNEL` picks one, `dense`
/// from 32 rows. The default is `int`, but on Apple, whose float GEMM runs on the
/// AMX unit, `dense` from `INTERLEAVED_ROWS`. `None` where it is `int` for any
/// number of rows, else the rows from which it is `dense`.
fn interleaved_dense_rows() -> Option<usize> {
    /// Issue #610, whole prompts on an M1: the two take the same time at about 80
    /// tokens with Gemma 4 E4B (q4_0) and 130 to 190 with Qwen3-0.6B (q4_0, q8_0).
    const INTERLEAVED_ROWS: usize = 96;
    dense_rows(INTERLEAVED_ROWS)
}

/// `interleaved_dense_rows` with another number of rows for Apple.
pub(crate) fn dense_rows(apple: usize) -> Option<usize> {
    static KERNEL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match KERNEL.get_or_init(|| std::env::var("TORCHNATIVE_QPREFILL_KERNEL").ok()).as_deref() {
        Some("dense") => Some(prefill_rows(32)),
        Some("int") => None,
        _ => cfg!(target_vendor = "apple").then(|| prefill_rows(apple)),
    }
}

fn prefill_dense(rows: usize, q: &QTensor) -> bool {
    let threshold = if q.is_interleaved() { interleaved_dense_rows().unwrap_or(0) } else { prefill_rows(32) };
    threshold != 0
        && rows >= threshold
        && q.device().is_cpu()
        && !matches!(q.dtype(), GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
}

/// The node name a capture records `_C._quantized_linear` under.
pub(crate) const QUANTIZED_LINEAR_OP: &str = "torchnative.quantized_linear";

/// A recorded [`QUANTIZED_LINEAR_OP`] node run again from its arguments.
pub(crate) fn quantized_linear_call(py: Python<'_>, args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Py<PyAny>> {
    let bias = args.get_item(2)?;
    let bias = if bias.is_none() { None } else { Some(bias.extract()?) };
    quantized_linear(py, args.get_item(0)?.extract()?, args.get_item(1)?.extract()?, bias)
}

/// `x` (contiguous `f32`, last dim the weight's columns) times the transposed
/// weight: the product of `quantized_linear`, which has checked its operands.
pub(crate) fn multiply(q: &Arc<QTensor>, x: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
    // Rebuilt per call, and that is cheap on purpose: `from_arc` is an `Arc`
    // clone and a match for every quantised format. It is *not* cheap for
    // F32, where it dequantises -- but those are the control path, not the
    // shipping one.
    let (out_features, in_features) = q.shape().dims2()?;
    let rows: usize = x.dims()[..x.dims().len() - 1].iter().product();
    if q.dtype() == GgmlDType::F16 && q.device().is_cpu() {
        let bytes = q.data()?;
        // SAFETY: any two bytes are an `f16`; what is not aligned is left out.
        let (head, weight, tail) = unsafe { bytes.align_to::<half::f16>() };
        if head.is_empty() && tail.is_empty() {
            let out = crate::half_linear::multiply(weight, out_features, in_features, x)?;
            let mut dims = x.dims().to_vec();
            *dims.last_mut().unwrap() = out_features;
            return candle_core::Tensor::from_vec(out, dims, &Device::Cpu);
        }
    }
    if q.dtype() == GgmlDType::BF16 && q.device().is_cpu() {
        let bytes = q.data()?;
        // SAFETY: any two bytes are a `bf16`; what is not aligned is left out.
        let (head, weight, tail) = unsafe { bytes.align_to::<half::bf16>() };
        if head.is_empty() && tail.is_empty() {
            let out = crate::bf16_linear::multiply(weight, out_features, in_features, x)?;
            let mut dims = x.dims().to_vec();
            *dims.last_mut().unwrap() = out_features;
            return candle_core::Tensor::from_vec(out, dims, &Device::Cpu);
        }
    }
    if prefill_dense(rows, q) {
        // Issue #541: a prefill multiplies many activation rows by the same
        // weight, and there a fast dense GEMM (Accelerate's on Apple) beats
        // the integer kernels even with the weight dequantised first, so from
        // `prefill_dense`'s rows the weight is dequantised once and the
        // activation is not quantised at all. The result is not the decode
        // path's bits (no activation rounding), which is the trade the issue
        // asked for; tokens are checked by the bench.
        let mut dims = x.dims().to_vec();
        *dims.last_mut().unwrap() = out_features;
        #[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
        {
            let (guard, layout) = x.storage_and_layout();
            if let (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(data)), Some((from, to))) =
                (&*guard, layout.contiguous_offsets())
            {
                let out = multiply_tiles(&data[from..to], out_features, in_features, |row, column, width, tile| {
                    q.dequantize_tile(row, column, width, tile)
                })?;
                return candle_core::Tensor::from_vec(out, dims, &Device::Cpu);
            }
        }
        let w = dequantize_parallel(q, out_features, in_features)?;
        let x2 = x.reshape((rows, in_features))?;
        x2.matmul(&w.t()?)?.reshape(dims)
    } else {
        let mm = QMatMul::from_arc(Arc::clone(q))?;
        mm.forward(x)
    }
}

/// `multiply` of 8-bit integers, which go into the product as they are (issue
/// #602): each value is the sum of the integers' products, times the scales of
/// the blocks. `dims` are the activation's.
fn multiply_integers(q: &Arc<QTensor>, x: &[i8], dims: &[usize]) -> candle_core::Result<candle_core::Tensor> {
    let (out_features, in_features) = q.shape().dims2()?;
    let mut dims = dims.to_vec();
    if let Some(last) = dims.last_mut() {
        *last = out_features;
    }
    let rows = x.len() / in_features.max(1);
    if prefill_dense(rows, q) {
        let x: Vec<f32> = x.iter().map(|&x| x as f32).collect();
        let x = candle_core::Tensor::from_vec(x, (rows, in_features), &Device::Cpu)?;
        return multiply(q, &x)?.reshape(dims);
    }
    // The x86 kernels negate the activation where the weight is negative, and
    // -128 has no negative in 8 bits. So it goes in as -127 and, in a second
    // product, as the -1 that is missing.
    let out = if cfg!(not(target_arch = "aarch64")) && x.contains(&i8::MIN) {
        let near: Vec<i8> = x.iter().map(|&x| x.max(-i8::MAX)).collect();
        let rest: Vec<i8> = x.iter().map(|&x| -i8::from(x == i8::MIN)).collect();
        let mut out = q.matmul_i8(&near)?;
        for (out, rest) in out.iter_mut().zip(q.matmul_i8(&rest)?) {
            *out += rest;
        }
        out
    } else {
        q.matmul_i8(x)?
    };
    candle_core::Tensor::from_vec(out, dims, &Device::Cpu)
}

/// `multiply` of the same `x` by each of `weights`: in one parallel region with
/// the rows quantised once where candle has that (`QTensor::matmul_group`), else
/// one after another. The same bits either way.
pub(crate) fn multiply_group(weights: &[&Arc<QTensor>], x: &candle_core::Tensor) -> candle_core::Result<Vec<candle_core::Tensor>> {
    let k = x.dims().last().copied().unwrap_or(0).max(1);
    let rows = x.elem_count() / k;
    if !weights.iter().any(|q| prefill_dense(rows, q)) {
        let refs: Vec<&QTensor> = weights.iter().map(|q| q.as_ref()).collect();
        let (guard, layout) = x.storage_and_layout();
        if let (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(data)), Some((from, to))) =
            (&*guard, layout.contiguous_offsets())
        {
            if let Some(out) = QTensor::matmul_group(&refs, &data[from..to])? {
                let tensors = out.into_iter().map(|out| {
                    let mut dims = x.dims().to_vec();
                    let n = out.len() / rows;
                    if let Some(last) = dims.last_mut() {
                        *last = n;
                    }
                    candle_core::Tensor::from_vec(out, dims, &Device::Cpu)
                });
                return tensors.collect();
            }
        }
    }
    weights.iter().map(|q| multiply(q, x)).collect()
}

/// Whether `multiply_group` gives one row's product with this weight to
/// `QTensor::matmul_group`.
pub(crate) fn row_goes_in_group(q: &QTensor) -> bool {
    q.takes_group() && !prefill_dense(1, q)
}

fn quantized_linear(
    py: Python<'_>,
    input: PyTensorBase,
    weight: PyTensorBase,
    bias: Option<PyTensorBase>,
) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantized_linear";

    let q = weight.qtensor(OP)?;
    let x = input.tensor()?;
    let integers = input.tag() == TorchDType::Int8;
    if !integers && input.tag() != TorchDType::Float32 {
        return Err(not_implemented(format!(
            "{OP}: the activation must be float32, or int8 to go into the product as it is, got torch.{}. candle's QMatMul \
             takes f32 or f16 only, and widening here would spend time the caller \
             cannot see. docs/numerics/DTYPE.md §6.2.",
            input.tag().name()
        )));
    }
    // candle's `QMatMul::forward` dispatches on the *activation's* storage and
    // then `unreachable!()`s when the weight's storage is another backend
    // (`Cannot call metal matmul on non metal QTensor`), which reaches Python
    // as a `PanicException`. Refused here by name instead, in upstream's
    // wording for the same mistake on a dense `linear`. Issue #175.
    if !q.device().same_device(x.device()) {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{OP}: Expected all tensors to be on the same device, but found at \
             least two devices, {} (the input) and {} (the quantised weight). \
             Move the module with `.to(device)`; QuantizedLinear moves its blocks \
             byte for byte (torch._C._quantized_to).",
            crate::device::PyDevice::from_candle(x.device()).__str__(),
            crate::device::PyDevice::from_candle(&q.device()).__str__(),
        )));
    }
    let (out_features, in_features) = q.shape().dims2().map_err(|e| candle_err(OP, e))?;
    match x.dims().last() {
        Some(&k) if k == in_features => {}
        _ => {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "{OP}: mat1 and mat2 shapes cannot be multiplied ({:?} and \
                 {in_features}x{out_features})",
                x.dims()
            )))
        }
    }
    // `QMatMul::cpu_fwd` refuses a non-contiguous input by name rather than
    // reading it wrongly, which is the right refusal but not a useful one for
    // a caller who sliced a batch. Upstream's `linear` accepts any layout, so
    // the copy happens here and is recorded rather than pushed onto the user.
    let x = if x.is_contiguous() {
        x.clone()
    } else {
        x.contiguous().map_err(|e| candle_err(OP, e))?
    };

    let out = if integers {
        x.flatten_all().and_then(|v| v.to_vec1::<i8>()).and_then(|v| multiply_integers(q, &v, x.dims()))
    } else {
        multiply(q, &x)
    };
    let mut out = out.map_err(|e| candle_err(OP, e))?;

    if let Some(bias) = bias.as_ref() {
        let b = bias.tensor()?;
        if bias.tag() != TorchDType::Float32 {
            return Err(not_implemented(format!(
                "{OP}: the bias must be float32, got torch.{}",
                bias.tag().name()
            )));
        }
        if b.dims() != [out_features] {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "{OP}: bias shape {:?} does not match out_features {out_features}",
                b.dims()
            )));
        }
        out = out.broadcast_add(b).map_err(|e| candle_err(OP, e))?;
    }

    let wrapped = PyTensorBase::new(out)?;
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// The node name a capture records `_C._quantized_linear_srq` under.
pub(crate) const QUANTIZED_LINEAR_SRQ_OP: &str = "torchnative.quantized_linear_srq";

/// `_C._quantized_linear_srq(x, weight, input_scale, weight_scale, output_scale, bias)`
/// -- a linear layer trained for fixed ranges (issue #602), as transformers'
/// Gemma has it: the input is rounded to 8 bits by `input_scale`, each output is
/// scaled by its `weight_scale`, and the result is rounded by `output_scale`. A
/// scale of 0 rounds nothing.
///
/// `_quantized_linear` would round an input that is on that grid once more, by
/// the largest value of each block. Here the integers go into the product.
#[pyfunction]
#[pyo3(name = "_quantized_linear_srq")]
#[pyo3(signature = (input, weight, input_scale, weight_scale, output_scale, bias = None))]
fn quantized_linear_srq_py(
    py: Python<'_>,
    input: Bound<'_, PyAny>,
    weight: Bound<'_, PyAny>,
    input_scale: Bound<'_, PyAny>,
    weight_scale: Bound<'_, PyAny>,
    output_scale: Bound<'_, PyAny>,
    bias: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let bias = bias.unwrap_or_else(|| py.None().into_bound(py));
    let args = pyo3::types::PyTuple::new(py, [input, weight, input_scale, weight_scale, output_scale, bias])?;
    let out = quantized_linear_srq_call(py, &args)?;
    if crate::capture::is_active() {
        crate::capture::record(py, QUANTIZED_LINEAR_SRQ_OP, &args, None, &out);
    }
    Ok(out)
}

/// The values of a tensor where they are, or a copy if they are not in a row.
enum Floats<'a> {
    There(candle_core::StorageReadGuard<'a>, std::ops::Range<usize>),
    Copy(Vec<f32>),
}

impl std::ops::Deref for Floats<'_> {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Floats::There(storage, range) => match &**storage {
                candle_core::Storage::Cpu(candle_core::CpuStorage::F32(v)) => &v[range.clone()],
                _ => unreachable!("`floats` has looked"),
            },
            Floats::Copy(v) => v,
        }
    }
}

/// The values of a `float32` tensor on the CPU with `len` of them.
fn floats<'a>(op: &str, name: &str, t: &'a PyTensorBase, len: Option<usize>) -> PyResult<Floats<'a>> {
    values(op, name, float32(op, name, t)?, len)
}

/// The `float32` tensor on the CPU that `t` is, or why it is none.
fn float32<'a>(op: &str, name: &str, t: &'a PyTensorBase) -> PyResult<&'a candle_core::Tensor> {
    let v = t.tensor()?;
    if t.tag() != TorchDType::Float32 || !v.device().is_cpu() {
        return Err(not_implemented(format!(
            "{op}: {name} must be float32 on the CPU, got torch.{} on {}",
            t.tag().name(),
            crate::device::PyDevice::from_candle(v.device()).__str__()
        )));
    }
    Ok(v)
}

/// `floats` of a tensor `float32` has looked at.
fn values<'a>(op: &str, name: &str, v: &'a candle_core::Tensor, len: Option<usize>) -> PyResult<Floats<'a>> {
    if len.is_some_and(|len| len != v.elem_count()) {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{op}: {name} of shape {:?} must have {} elements",
            v.dims(),
            len.unwrap_or(0)
        )));
    }
    let (storage, layout) = v.storage_and_layout();
    if let (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(_)), Some((from, to))) = (&*storage, layout.contiguous_offsets()) {
        return Ok(Floats::There(storage, from..to));
    }
    drop(storage);
    v.flatten_all().and_then(|v| v.to_vec1::<f32>()).map(Floats::Copy).map_err(|e| candle_err(op, e))
}

/// A recorded [`QUANTIZED_LINEAR_SRQ_OP`] node run again from its arguments.
pub(crate) fn quantized_linear_srq_call(py: Python<'_>, args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Py<PyAny>> {
    let input: PyTensorBase = args.get_item(0)?.extract()?;
    let rest = (1..6).map(|i| args.get_item(i)).collect::<PyResult<Vec<_>>>()?;
    let out = srq_product(float32("torch._C._quantized_linear_srq", "the activation", &input)?, &rest)?;
    let wrapped = PyTensorBase::new(out)?;
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// The product of `_quantized_linear_srq`, `input` a `float32` tensor on the CPU and
/// `rest` its other five arguments.
pub(crate) fn srq_product(input: &candle_core::Tensor, rest: &[Bound<'_, PyAny>]) -> PyResult<candle_core::Tensor> {
    const OP: &str = "torch._C._quantized_linear_srq";
    let arg = |i: usize| -> PyResult<PyTensorBase> { Ok(rest[i - 1].extract()?) };
    let weight = &rest[0];
    let packed = weight.cast::<crate::packed::PackedIntegers>().ok().map(|packed| packed.get());
    let weight: Option<PyTensorBase> = if packed.is_none() { Some(weight.extract()?) } else { None };
    let q = weight.as_ref().map(|weight| weight.qtensor(OP)).transpose()?;
    let (out_features, in_features) = match (packed, q) {
        (Some(packed), _) => packed.dims(),
        (None, Some(q)) => q.shape().dims2().map_err(|e| candle_err(OP, e))?,
        (None, None) => unreachable!("one of them is the weight"),
    };
    let dims = input.dims().to_vec();
    if dims.last() != Some(&in_features) {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{OP}: mat1 and mat2 shapes cannot be multiplied ({dims:?} and {in_features}x{out_features})"
        )));
    }
    let x = values(OP, "the activation", input, None)?;
    let input_scale = floats(OP, "input_scale", &arg(2)?, Some(1))?[0];
    let weight_scale = arg(3)?;
    let weight_scale = floats(OP, "weight_scale", &weight_scale, Some(out_features))?;
    let weight_scale: &[f32] = &weight_scale;
    let output_scale = floats(OP, "output_scale", &arg(4)?, Some(1))?[0];
    let bias = &rest[4];
    let bias: Option<PyTensorBase> = if bias.is_none() { None } else { Some(bias.extract()?) };
    let bias = bias.as_ref().map(|bias| floats(OP, "the bias", bias, Some(out_features))).transpose()?;
    let bias: Option<&[f32]> = bias.as_deref();

    let scale = if input_scale == 0.0 { 1.0 } else { input_scale };
    // The sums of an output row, from column `at` on, become its values.
    let finish = |at: usize, out: &mut [f32]| {
        out.iter_mut().zip(&weight_scale[at..]).for_each(|(out, weight)| *out *= scale * weight);
        if let Some(bias) = bias {
            out.iter_mut().zip(&bias[at..]).for_each(|(out, bias)| *out += bias);
        }
        if output_scale != 0.0 {
            for out in out {
                *out = (*out / output_scale).round_ties_even().clamp(-128.0, 127.0) * output_scale;
            }
        }
    };
    let mut finished = false;
    let product = if input_scale == 0.0 {
        match (packed, q) {
            (None, Some(q)) => candle_core::Tensor::from_vec(x.to_vec(), dims.as_slice(), &Device::Cpu).and_then(|x| multiply(q, &x)),
            (packed, _) => {
                let mut dims = dims.clone();
                *dims.last_mut().unwrap() = out_features;
                finished = true;
                let out = packed.map(|packed| packed.multiply_floats(&x, finish)).unwrap_or_default();
                candle_core::Tensor::from_vec(out, dims, &Device::Cpu)
            }
        }
    } else {
        // `as i8` clamps to -128..=127.
        let round = |to: &mut [i8], x: &[f32]| to.iter_mut().zip(x).for_each(|(to, x)| *to = (x / input_scale).round_ties_even() as i8);
        let floats: &[f32] = &x;
        let mut x = vec![0i8; floats.len()];
        if in_features > 0 && floats.len() >= 8 * in_features {
            crate::host_rows::split_out_of(&mut x, in_features, |row, to| round(to, &floats[row * in_features..]));
        } else {
            round(&mut x, floats);
        }
        match (packed, q) {
            (None, Some(q)) => multiply_integers(q, &x, &dims),
            (packed, _) => {
                let mut dims = dims.clone();
                *dims.last_mut().unwrap() = out_features;
                finished = true;
                let out = packed.map(|packed| packed.multiply(&x, finish)).unwrap_or_default();
                candle_core::Tensor::from_vec(out, dims, &Device::Cpu)
            }
        }
    };
    let product = product.map_err(|e| candle_err(OP, e))?;
    if finished {
        return Ok(product);
    }
    let shape = product.dims().to_vec();
    let mut out = product.flatten_all().and_then(|v| v.to_vec1::<f32>()).map_err(|e| candle_err(OP, e))?;
    out.chunks_exact_mut(out_features.max(1)).for_each(|row| finish(0, row));
    candle_core::Tensor::from_vec(out, shape, &Device::Cpu).map_err(|e| candle_err(OP, e))
}

/// `_C._quantized_packed(t)` -- the bytes of a weight in the order this CPU's
/// kernels read, or None for a weight they read as GGML has it. Written to a
/// file, `_quantized_mapped(..., packed=True)` multiplies from there.
#[pyfunction]
#[pyo3(name = "_quantized_packed")]
fn quantized_packed<'py>(py: Python<'py>, tensor: PyTensorBase) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let q = tensor.qtensor("torch._C._quantized_packed")?;
    Ok(q.packed().map(|packed| PyBytes::new(py, packed)))
}

/// `_C._quantized_mapped(path, offset, shape, format, by_row)`: `_quantized_from_blob`
/// of a part of a file, which stays there: a private, read-only mapping whose
/// pages the system reads at the first use and may drop at any time. Gemma 4 E4B
/// is 4.8 GB of blocks, more than a phone has to spare, and a token reads 9 kB
/// of the 2.2 GB of its per-layer embeddings. `by_row` is for such a table; a
/// layer's weight is read from end to end. `packed` is for the bytes of
/// `_quantized_packed`, written by a CPU of this kind.
#[pyfunction]
#[pyo3(name = "_quantized_mapped", signature = (path, offset, shape, format, by_row=true, packed=false))]
fn quantized_mapped(py: Python<'_>, path: std::path::PathBuf, offset: u64, shape: (usize, usize), format: &str, by_row: bool, packed: bool) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantized_mapped";
    let dtype = format_from_name(OP, format)?;
    let (rows, cols) = shape;
    if !cols.is_multiple_of(dtype.block_size()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{OP}: {format} stores {} elements per block, and a row has {cols}",
            dtype.block_size()
        )));
    }
    let len = rows * (cols / dtype.block_size()) * dtype.type_size();
    let file = std::fs::File::open(&path)?;
    if offset + len as u64 > file.metadata()?.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{OP}: {len} bytes from {offset} reach past the end of {}",
            path.display()
        )));
    }
    // SAFETY: as for a mapped checkpoint (`storage.rs`): the file must not be
    // truncated while the table lives.
    let map = unsafe { memmap2::MmapOptions::new().offset(offset).len(len).map(&file) }?;
    // Neighbouring rows have nothing to do with each other.
    #[cfg(unix)]
    if by_row {
        let _ = map.advise(memmap2::Advice::Random);
    }
    #[cfg(not(unix))]
    let _ = by_row;
    let storage = if packed {
        candle_core::quantized::shared_packed(dtype, rows, map)
    } else {
        candle_core::quantized::shared(dtype, map)
    };
    let storage = QStorage::Cpu(storage.map_err(|e| candle_err(OP, e))?);
    let q = QTensor::new(storage, shape).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::quantized(Arc::new(q), TorchDType::Float32);
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// The node name a capture records `_C._quantized_embedding` under.
pub(crate) const QUANTIZED_EMBEDDING_OP: &str = "torchnative.quantized_embedding";

/// `_C._quantized_embedding(ids, weight)` -- the rows of `weight` that `ids`
/// name, dequantised (of a `_PackedIntegers`, its integers):
/// `embedding(dequantize(weight), ids)` bit for bit, without
/// the dense table. The table of a tied model is otherwise its largest tensor
/// (622 MB of `float32` for Qwen3-0.6B next to 88 MB of `q4_0` blocks). The
/// blocks are on the CPU; the rows go to the device of `ids`.
#[pyfunction]
#[pyo3(name = "_quantized_embedding")]
fn quantized_embedding_py(py: Python<'_>, ids: Bound<'_, PyAny>, weight: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let out = quantized_embedding(py, ids.extract()?, &weight)?;
    if crate::capture::is_active() {
        let args = pyo3::types::PyTuple::new(py, [ids, weight])?;
        crate::capture::record(py, QUANTIZED_EMBEDDING_OP, &args, None, &out);
    }
    Ok(out)
}

/// A recorded [`QUANTIZED_EMBEDDING_OP`] node run again from its arguments.
pub(crate) fn quantized_embedding_call(py: Python<'_>, args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Py<PyAny>> {
    quantized_embedding(py, args.get_item(0)?.extract()?, &args.get_item(1)?)
}

thread_local! {
    /// Token ids that were just copied to a GPU, and their values: the next `quantized_embedding` on
    /// this thread reads its rows on the CPU, and would have to ask the GPU for them (issue #724).
    /// The tensor is held, so that no other can have its storage.
    static KNOWN_IDS: std::cell::RefCell<Option<(candle_core::Tensor, Vec<i64>)>> = const { std::cell::RefCell::new(None) };
}

/// `_known_ids(there, here)`: `there` was just made from `here`, which is on the CPU, and nobody writes to it
/// before the model is called with it. Good for one call.
#[pyfunction]
#[pyo3(name = "_known_ids")]
fn known_ids(there: PyTensorBase, here: PyTensorBase) -> PyResult<()> {
    const OP: &str = "torch._C._known_ids";
    let (there, here) = (there.tensor()?.clone(), here.tensor()?);
    if here.device().is_cpu() && here.dims() == there.dims() && here.dtype() == candle_core::DType::I64 {
        let list = here.flatten_all().and_then(|t| t.to_vec1::<i64>()).map_err(|e| candle_err(OP, e))?;
        KNOWN_IDS.with(|k| k.replace(Some((there, list))));
    }
    Ok(())
}

fn quantized_embedding(py: Python<'_>, ids: PyTensorBase, weight: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantized_embedding";
    let packed = weight.cast::<crate::packed::PackedIntegers>().ok().map(|packed| packed.get());
    let weight: Option<PyTensorBase> = if packed.is_none() { Some(weight.extract()?) } else { None };
    let q = weight.as_ref().map(|weight| weight.qtensor(OP)).transpose()?;
    if !matches!(ids.tag(), TorchDType::Int64 | TorchDType::Int32) {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{OP}: Expected tensor for argument #1 'indices' to have one of the following scalar types: \
             Long, Int; but got torch.{} instead",
            ids.tag().name()
        )));
    }
    let (rows, cols) = match (packed, q) {
        (Some(packed), _) => packed.dims(),
        (None, Some(q)) => q.shape().dims2().map_err(|e| candle_err(OP, e))?,
        (None, None) => unreachable!("one of them is the weight"),
    };
    let ids = ids.tensor()?;
    let known = KNOWN_IDS.with(|k| k.take()).filter(|(there, _)| {
        crate::storage::storage_identity(there) == crate::storage::storage_identity(ids)
            && there.layout().start_offset() == ids.layout().start_offset()
            && there.dims() == ids.dims()
            && there.stride() == ids.stride()
    });
    let list = match known {
        Some((_, list)) => list,
        None => ids
            .flatten_all()
            .and_then(|t| t.to_dtype(candle_core::DType::I64))
            .and_then(|t| t.to_vec1::<i64>())
            .map_err(|e| candle_err(OP, e))?,
    };
    if list.iter().any(|&id| id < 0 || id as usize >= rows) {
        return Err(pyo3::exceptions::PyIndexError::new_err("index out of range in self"));
    }
    let mut out = vec![0f32; list.len() * cols];
    if let Some(q) = q.filter(|q| !q.device().is_cpu()) {
        return Err(not_implemented(format!(
            "{OP}: the blocks are on {}, and rows are read from blocks on the CPU only. \
             QuantizedEmbedding keeps its own there.",
            crate::device::PyDevice::from_candle(&q.device()).__str__()
        )));
    }
    for (&id, row) in list.iter().zip(out.chunks_exact_mut(cols.max(1))) {
        match (packed, q) {
            (Some(packed), _) => packed.unpack_row(id as usize, row),
            (None, Some(q)) => q.dequantize_rows(id as usize, row).map_err(|e| candle_err(OP, e))?,
            (None, None) => {}
        }
    }
    let mut dims = ids.dims().to_vec();
    dims.push(cols);
    let out = candle_core::Tensor::from_vec(out, dims, ids.device()).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::new(out)?;
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

/// `_C._quantized_to(t, device)` -- the same blocks, on another device.
///
/// **Byte for byte, never re-quantised.** The blob is read off the source
/// device (`QTensor::data`, a blit on Metal) and handed unchanged to
/// `QStorage::from_data` on the target, so a GGUF file's own blocks
/// (`keep_blocks=True`, S2.5) are still the file's blocks after
/// `model.to("mps")`. Dequantising and quantising again would recompute every
/// block's scale and change the bytes, which is exactly what keeping the blocks
/// exists to avoid. Same device in, the input itself out (no copy), the way a
/// dense `tensor.to(device)` returns `self`.
///
/// `QuantizedLinear._apply` calls this, because its `qweight` is a plain
/// attribute that `nn.Module._apply` does not visit (issue #175).
#[pyfunction]
#[pyo3(name = "_quantized_to")]
fn quantized_to(
    py: Python<'_>,
    tensor: Bound<'_, PyAny>,
    device: Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    const OP: &str = "torch._C._quantized_to";
    let base: PyTensorBase = tensor.extract()?;
    let q = base.qtensor(OP)?;
    let target = crate::device::PyDevice::coerce(&device)?.resolve()?;
    if q.device().same_device(&target) {
        return Ok(tensor.unbind());
    }
    let dtype = q.dtype();
    let data = q.data().map_err(|e| candle_err(OP, e))?;
    let storage =
        QStorage::from_data(data, &target, dtype).map_err(|e| candle_err(OP, e))?;
    let moved = QTensor::new(storage, q.shape().clone()).map_err(|e| candle_err(OP, e))?;
    let wrapped = PyTensorBase::quantized(Arc::new(moved), base.tag());
    crate::tensor::promote(py, wrapped.into_pyobject(py)?.into_any().unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(quantized_to, m)?)?;
    m.add_function(wrap_pyfunction!(_quantized_formats, m)?)?;
    m.add_function(wrap_pyfunction!(_quantized_rows_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(_quantized_few_rows_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(quantize, m)?)?;
    m.add_function(wrap_pyfunction!(dequantize, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_format, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_nbytes, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_blob, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_from_blob, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_linear_py, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_embedding_py, m)?)?;
    m.add_function(wrap_pyfunction!(known_ids, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_linear_srq_py, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_mapped, m)?)?;
    m.add_function(wrap_pyfunction!(quantized_packed, m)?)?;
    m.add_function(wrap_pyfunction!(crate::available::memory_available, m)?)?;
    Ok(())
}

#[cfg(test)]
mod q4k_writer_tests {
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    /// Issue #27: candle's Q4K writer is llama.cpp's `quantize_row_q4_K_ref`
    /// (ggml/src/ggml-quants.c at 3de52ac, lines 1467-1535, with
    /// `make_qkx2_quants` lines 808-887 and the ties-to-even `nearest_int`
    /// lines 630-635), byte for byte.
    ///
    /// The expected bytes were produced by the scalar transcription in
    /// `tests/numerics/test_q4kwriter.py` and agree with `quantize_row_q4_K_ref`
    /// exported by a compiled llama.cpp (`libggml-base.dylib`, read through
    /// ctypes). candle 0.11.0's old `make_qkx1_quants(15, 5)` writer differs on
    /// all four super-blocks. The inputs are exact in `f32`, so no RNG or libm
    /// is involved:
    ///
    ///   0. `((i * 37) % 61 - 30) / 16`, mixed signs;
    ///   1. all `-0.5`: llama.cpp keeps `the_min = 0.5` (dmin != 0, d == 0);
    ///   2. sub-block 0 is `(i % 7 - 3) / 4096` against `/ 8` elsewhere, so its
    ///      6-bit scale rounds to 0 and `if (!d) continue;` keeps the search's
    ///      levels (nonzero nibbles under a zero scale);
    ///   3. `(i * 11 + i / 32) % 33`, where rounding an exact .5 away from zero
    ///      instead of to even changes the bytes.
    ///
    /// The Python suite covers Gaussian and heavy-tailed data through `_C`;
    /// this one runs in `cargo test` with no Python, so a writer regression is
    /// red even when the extension is not imported.
    #[test]
    fn q4k_writer_is_llama_cpp_quantize_row_q4_k_ref() {
        let mut x = Vec::with_capacity(4 * 256);
        for i in 0..256usize {
            x.push((((i * 37) % 61) as f32 - 30.0) / 16.0);
        }
        x.extend(std::iter::repeat_n(-0.5f32, 256));
        for i in 0..256usize {
            x.push(if i < 32 {
                ((i % 7) as f32 - 3.0) / 4096.0
            } else {
                (((i * 13) % 29) as f32 - 14.0) / 8.0
            });
        }
        for i in 0..256usize {
            x.push(((i * 11 + i / 32) % 33) as f32);
        }
        let t = Tensor::from_vec(x, (4, 256), &Device::Cpu).unwrap();
        let q = QTensor::quantize(&t, GgmlDType::Q4K).unwrap();
        let got = q.data().unwrap();
        let want: String = [
            "e51b8d27fffffffefdfffdfeefffefec6009a34dd6701aa44de7711ab45ee7812bb55ef8822bc56ff8923cc66f09933c",
            "3dd6701aa44de7711ab45ee7812bb55ef8822bc56ff8923cc66f09933cd670091aa44de7711ab45ee8812bb55ef8822b",
            "c56ff9923cc66f09933cd6700aa34dd7e7811ab45ef8812bc55ef8922bc56ff9923cd66f09a33cd6700aa34de7711ab4",
            "0000102000000000fffffffff0f0f0f00000000000000000000000000000000000000000000000000000000000000000",
            "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "0f1c5a27c0ffffffc0ffffffffffecff50c245a72a9c1f70e265c74abc3f901285e76adc5fb032a5278a0c7fd052c547",
            "1a72e961c74eb63c941b83e961d85eb63da52b830a72d850c74da52c941a72e9b63c941b83e961d85eb63da52b830a72",
            "d850c74da52c941a72e961c74eb63c9461d85fb63da52c830a72d950c74ea52c941b72e961c74eb63d941b83ea61d85f",
            "78285027ededeef4005400d7052506fff0178ef0178ef0178ef0178ef0178ef0178ef0178ef0178ef0178ef0178ef017",
            "288fe1288fe1288fe1288fe1288fe1288fe1288fe1288fe1288fe1288fe1288f9ef2389ef2389ef2389ef2389ef2389e",
            "f2389ef2389ef2389ef2389ef2389ef2e3499fe3499fe3499fe3499fe3499fe3499fe3499fe3499fe3499fe3499fe349",
        ]
        .concat();
        let got_hex: String = got.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(got.len(), 4 * 144);
        for b in 0..4 {
            let (g, w) = (
                &got_hex[b * 288..(b + 1) * 288],
                &want[b * 288..(b + 1) * 288],
            );
            assert_eq!(g, w, "super-block {b} is not llama.cpp's Q4_K bytes");
        }
    }
}
