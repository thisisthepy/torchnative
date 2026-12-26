//! A linear layer whose weight is `bfloat16`, as Gemma's QAT checkpoints keep
//! one of E4B's (issue #596): read where it lies, half the bytes of the widened
//! weight. The product is `float32`, and widening a `bfloat16` is exact.

use candle_core::{Device, Result, Tensor};
use half::bf16;

/// Activation rows from which the weight is widened a part at a time and given
/// to the dense product, which then uses each widened value many times.
const DENSE_ROWS: usize = 5;

/// Weight rows widened at a time there.
const PART: usize = 512;

/// `x` (contiguous, `rows` rows of `cols`) times the transposed `weight` of
/// `out` rows, as `rows` rows of `out`.
pub(crate) fn multiply(weight: &[bf16], out: usize, cols: usize, x: &Tensor) -> Result<Vec<f32>> {
    let rows = x.elem_count() / cols.max(1);
    let mut product = vec![0f32; rows * out];
    if rows < DENSE_ROWS {
        let x = x.flatten_all()?.to_vec1::<f32>()?;
        for (x, product) in x.chunks_exact(cols).zip(product.chunks_exact_mut(out)) {
            // 16 outputs are a cache line.
            crate::host_rows::split_out(product, 16, 256, |first, part| {
                for (row, out) in weight[first * 16 * cols..].chunks_exact(cols).zip(part) {
                    *out = dot(row, x);
                }
            });
        }
        return Ok(product);
    }
    let x = x.reshape((rows, cols))?;
    for (at, part) in weight.chunks((PART * cols).max(1)).enumerate() {
        let mut wide = vec![0f32; part.len()];
        crate::host_rows::split_out(&mut wide, cols, 0, |first, wide| {
            wide.iter_mut().zip(&part[first * cols..]).for_each(|(wide, v)| *wide = v.to_f32());
        });
        let n = part.len() / cols;
        let w = Tensor::from_vec(wide, (n, cols), &Device::Cpu)?;
        let made = x.matmul(&w.t()?)?.flatten_all()?.to_vec1::<f32>()?;
        for (product, made) in product.chunks_exact_mut(out).zip(made.chunks_exact(n)) {
            product[at * PART..at * PART + n].copy_from_slice(made);
        }
    }
    Ok(product)
}

/// Sums kept side by side, which the compiler turns into four registers of four.
const LANES: usize = 16;

fn dot(weight: &[bf16], x: &[f32]) -> f32 {
    let mut sums = [0f32; LANES];
    let (mut w, mut v) = (weight.chunks_exact(LANES), x.chunks_exact(LANES));
    for (w, x) in (&mut w).zip(&mut v) {
        for i in 0..LANES {
            sums[i] += f32::from_bits((w[i].to_bits() as u32) << 16) * x[i];
        }
    }
    let rest: f32 = w.remainder().iter().zip(v.remainder()).map(|(w, x)| w.to_f32() * x).sum();
    sums.iter().sum::<f32>() + rest
}
