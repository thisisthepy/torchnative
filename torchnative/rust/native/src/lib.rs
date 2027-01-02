//! The CPU kernels of `torch._C` without Python (issue #710, step 2): the same files, compiled a second time.
//!
//! Nothing is copied: a change of a kernel changes both. What a file says to Python is behind
//! `cfg(not(tn_native))`, and a file that names `pyo3` elsewhere does not compile here, which keeps the two apart.
//! `tests/export/test_native_kernels.py` compares the answers with Python's, bit for bit.

// The kernels have more entry points than a program of one model calls.
#![allow(dead_code)]

#[path = "../../torch_c/src/bf16_linear.rs"]
mod bf16_linear;
#[path = "../../torch_c/src/flash.rs"]
mod flash;
#[path = "../../torch_c/src/half_linear.rs"]
mod half_linear;
#[path = "../../torch_c/src/host_rows.rs"]
mod host_rows;
#[path = "../../torch_c/src/product.rs"]
mod product;
#[path = "../../torch_c/src/reduced.rs"]
mod reduced;
#[path = "../../torch_c/src/sdpa_decode.rs"]
mod sdpa_decode;
#[path = "../../torch_c/src/skinny_gemm.rs"]
mod skinny_gemm;

pub mod c;
pub mod run;
pub mod text;

use std::borrow::Cow;
use std::sync::{Arc, Once};

use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{Device, Result, Tensor};

/// Reads the environment as `torch._C` does when it is imported. Every function below does it first.
fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        skinny_gemm::apply_env();
        sdpa_decode::apply_env();
        flash::apply_env();
    });
}

/// The attention of `q` against `k` and `v` (batch, heads, rows, size), `None` where the kernel does not take it.
pub fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f64, is_causal: bool) -> Option<Result<Tensor>> {
    start();
    Some(sdpa_decode::try_attend(q, k, v, mask, scale, is_causal)?.map(|(out, _)| out))
}

/// A matrix of GGML's blocks, in their plain order.
pub fn blocks(data: &[u8], format: GgmlDType, rows: usize, columns: usize) -> Result<Arc<QTensor>> {
    let storage = QStorage::from_data(Cow::Borrowed(data), &Device::Cpu, format)?;
    Ok(Arc::new(QTensor::new(storage, (rows, columns))?))
}

/// `x` (its last size the weight's columns) times the transposed weight, as `torch._C._quantized_linear`.
pub fn multiply(weight: &Arc<QTensor>, x: &Tensor) -> Result<Tensor> {
    start();
    product::multiply(weight, x)
}
