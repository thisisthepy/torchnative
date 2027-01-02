//! The product of an activation with a quantised weight, without Python: what `_C._quantized_linear` and the
//! replay compute, and what a program without Python computes with the same lines (issue #710). This file must
//! not name `pyo3`: `torchnative/rust/native` compiles it too.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module};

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
pub(crate) fn multiply_integers(q: &Arc<QTensor>, x: &[i8], dims: &[usize]) -> candle_core::Result<candle_core::Tensor> {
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
