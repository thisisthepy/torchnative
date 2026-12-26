//! A linear layer whose weight is `bfloat16`, as Gemma's QAT checkpoints keep
//! one of E4B's (issue #596): read where it lies, half the bytes of the widened
//! weight. The product is `float32`, and widening a `bfloat16` is exact.

use candle_core::{Device, Result, Tensor};
use half::bf16;

/// Weight rows taken together: with 2560 columns they stay in the second cache
/// while every activation row passes.
const PART: usize = 16;

/// Activation rows from which the weight is widened a part at a time and given
/// to the dense product: a prompt, which is several times faster there (#627
/// has the same limit for `f16`).
const DENSE_ROWS: usize = 32;

/// Weight rows widened at a time there.
const WIDENED: usize = 512;

/// `x` (contiguous, `rows` rows of `cols`) times the transposed `weight` of
/// `out` rows, as `rows` rows of `out`. Below `DENSE_ROWS` a row's answer
/// has the same bits whatever other rows are beside it: a model checks several
/// drafted tokens in one call and must say what it says one token at a time.
pub(crate) fn multiply(weight: &[bf16], out: usize, cols: usize, x: &Tensor) -> Result<Vec<f32>> {
    let rows = x.elem_count() / cols.max(1);
    if rows * out * cols == 0 {
        return Ok(vec![0f32; rows * out]);
    }
    if rows >= DENSE_ROWS {
        return widened(weight, out, cols, rows, x);
    }
    let x = x.flatten_all()?.to_vec1::<f32>()?;
    // By weight row first, so that a thread's share is one piece of memory.
    let mut by_weight = vec![0f32; out * rows];
    crate::host_rows::split_out(&mut by_weight, PART * rows, 256, |first, made| {
        for (part, made) in weight[first * PART * cols..].chunks(PART * cols).zip(made.chunks_mut(PART * rows)) {
            for (r, x) in x.chunks_exact(cols).enumerate() {
                for (row, made) in part.chunks_exact(cols).zip(made.chunks_exact_mut(rows)) {
                    made[r] = dot(row, x);
                }
            }
        }
    });
    if rows == 1 {
        return Ok(by_weight);
    }
    let mut product = vec![0f32; rows * out];
    for (o, made) in by_weight.chunks_exact(rows).enumerate() {
        for (r, v) in made.iter().enumerate() {
            product[r * out + o] = *v;
        }
    }
    Ok(product)
}

fn widened(weight: &[bf16], out: usize, cols: usize, rows: usize, x: &Tensor) -> Result<Vec<f32>> {
    let mut product = vec![0f32; rows * out];
    let x = x.reshape((rows, cols))?;
    for (at, part) in weight.chunks((WIDENED * cols).max(1)).enumerate() {
        let mut wide = vec![0f32; part.len()];
        crate::host_rows::split_out(&mut wide, cols, 0, |first, wide| {
            wide.iter_mut().zip(&part[first * cols..]).for_each(|(wide, v)| *wide = v.to_f32());
        });
        let n = part.len() / cols;
        let w = Tensor::from_vec(wide, (n, cols), &Device::Cpu)?;
        let made = x.matmul(&w.t()?)?.flatten_all()?.to_vec1::<f32>()?;
        for (product, made) in product.chunks_exact_mut(out).zip(made.chunks_exact(n)) {
            product[at * WIDENED..at * WIDENED + n].copy_from_slice(made);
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
