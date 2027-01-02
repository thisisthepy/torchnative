//! Indices on Metal that nobody has read on the CPU (issue #716).
//!
//! A kernel cannot raise, and reading every index back first costs a wait for the GPU: for a
//! static key cache, one a token. So the kernels here touch nothing outside the buffer and set a
//! flag instead, and the flag is read where the CPU waits for the GPU anyway (`AFTER_WAIT` in the
//! vendored candle): that wait raises `IndexError`. It belongs to an earlier call, and says so.

use crate::fused_metal::{linear, no_cpu, pipeline, u32_of};
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, DType, InplaceOp3, Layout, MetalDevice, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder};
use objc2_metal::MTLSize;
use std::sync::{Arc, OnceLock};

/// How the error starts; `err::candle_err` makes an `IndexError` of it.
pub(crate) const OUT_OF_RANGE: &str = "index out of range on mps";

static FLAG: OnceLock<Arc<Buffer>> = OnceLock::new();

/// The flag's buffer, which the CPU and the GPU share. There is one Metal device in torch_c.
fn flag(device: &MetalDevice) -> Result<&'static Arc<Buffer>> {
    if FLAG.get().is_none() {
        let made = device.new_buffer_with_data(&[0u32])?;
        let _ = FLAG.set(made);
        let _ = candle_core::metal_backend::AFTER_WAIT.set(raise);
    }
    FLAG.get().ok_or_else(|| candle_core::Error::Msg("torchnative: no flag for indices".into()))
}

fn raise() -> Result<()> {
    let Some(buffer) = FLAG.get() else { return Ok(()) };
    // SAFETY: four bytes of shared memory that live as long as the process; the GPU stores to them atomically.
    let value = unsafe { std::sync::atomic::AtomicU32::from_ptr(buffer.contents().cast()) };
    if value.swap(0, std::sync::atomic::Ordering::Relaxed) == 0 {
        return Ok(());
    }
    candle_core::bail!(
        "{OUT_OF_RANGE}: an index_copy_, index_select, scatter or embedding before this call had an index outside \
         its dimension. Those rows were not copied; rows read with such an index are zero."
    )
}

/// Bind the flag without a barrier between the kernels that share it: they only ever set it.
fn bind_flag(enc: &ComputeCommandEncoder, at: usize, device: &MetalDevice) -> Result<()> {
    enc.set_input_buffer(at, Some(flag(device)?), 0);
    Ok(())
}

struct IndexCopy {
    dim: usize,
}

impl InplaceOp3 for IndexCopy {
    fn name(&self) -> &'static str {
        "torchnative-index-copy"
    }
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        no_cpu().map(|_| ())
    }
    fn metal_fwd(&self, to: &mut MetalStorage, tl: &Layout, ids: &MetalStorage, il: &Layout, from: &MetalStorage, fl: &Layout) -> Result<()> {
        let device = to.device();
        let (left, right): (usize, usize) = (tl.dims()[..self.dim].iter().product(), tl.dims()[self.dim + 1..].iter().product());
        let size = to.dtype().size_in_bytes();
        let pipe = pipeline(device, &format!("tn_index_copy_{size}"))?;
        let shape = [u32_of(right)?, u32_of(fl.dims()[self.dim])?, u32_of(tl.dims()[self.dim])?];
        u32_of(tl.shape().elem_count())?; // the kernel counts in 32 bits
        let encoder = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(from.buffer()), fl.start_offset() * size);
        enc.set_input_buffer(1, Some(ids.buffer()), il.start_offset() * 8);
        enc.set_output_buffer(2, Some(to.buffer()), tl.start_offset() * size);
        bind_flag(enc, 3, device)?;
        enc.set_bytes(4, &shape);
        let (groups, group) = linear(left * right, &pipe);
        enc.set_bytes(5, &u32_of(left * right)?);
        enc.dispatch_thread_groups(groups, group);
        Ok(())
    }
}

/// `to[.., ids[j], ..] = from[.., j, ..]` along `dim`, in `to`'s own buffer. `to` and `from` are
/// contiguous, of one type and not of one storage; `ids` is `int64` and has one axis.
pub(crate) fn index_copy(to: &Tensor, dim: usize, ids: &Tensor, from: &Tensor) -> Result<()> {
    if from.elem_count() == 0 {
        return Ok(());
    }
    to.inplace_op3(ids, from, &IndexCopy { dim })
}

struct CheckedIds {
    size: usize,
}

impl CustomOp1 for CheckedIds {
    fn name(&self) -> &'static str {
        "torchnative-checked-ids"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, ids: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = ids.device();
        let n = l.shape().elem_count();
        let pipe = pipeline(device, "tn_checked_ids")?;
        let output = device.new_buffer(n, DType::I64, "torchnative-checked-ids")?;
        let encoder = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(ids.buffer()), l.start_offset() * 8);
        enc.set_output_buffer(1, Some(&output), 0);
        bind_flag(enc, 2, device)?;
        enc.set_bytes(3, &(self.size as u64));
        let width = pipe.max_total_threads_per_threadgroup().min(256).min(n).max(1);
        enc.dispatch_threads(MTLSize { width: n, height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), n, DType::I64), l.shape().clone()))
    }
}

/// `ids` (`int64`) for candle's `index_select`, which answers zeros for the largest `int64`: that
/// is what an index outside `0..size` becomes, beside the flag. Ids on another device come back as they are.
pub(crate) fn checked_ids(ids: &Tensor, size: usize) -> Result<Tensor> {
    if !ids.device().is_metal() || ids.elem_count() == 0 {
        return Ok(ids.clone());
    }
    ids.contiguous()?.apply_op1_no_bwd(&CheckedIds { size })
}

/// Largest rank `scatter` takes.
const AXES: usize = 8;

struct Scatter {
    dim: usize,
}

impl InplaceOp3 for Scatter {
    fn name(&self) -> &'static str {
        "torchnative-scatter"
    }
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        no_cpu().map(|_| ())
    }
    fn metal_fwd(&self, to: &mut MetalStorage, tl: &Layout, ids: &MetalStorage, il: &Layout, from: &MetalStorage, fl: &Layout) -> Result<()> {
        let device = to.device();
        let (rank, size, n, places) = (tl.dims().len(), to.dtype().size_in_bytes(), il.shape().elem_count(), tl.shape().elem_count());
        u32_of(places)?; // the kernels count in 32 bits
        u32_of(n + 1)?;
        let eight = |v: &[usize]| -> Result<[u32; AXES]> {
            let mut out = [0; AXES];
            for (o, v) in out.iter_mut().zip(v) {
                *o = u32_of(*v)?;
            }
            Ok(out)
        };
        let (dims, strides, given) = (eight(il.dims())?, eight(tl.stride())?, eight(fl.stride())?);
        let shape = [u32_of(rank)?, u32_of(self.dim)?, u32_of(tl.dims()[self.dim])?];
        let last = device.new_buffer(places, DType::U32, "torchnative-scatter")?;
        let over = |enc: &ComputeCommandEncoder, pipe: &candle_metal_kernels::metal::ComputePipeline, n: usize| {
            let width = pipe.max_total_threads_per_threadgroup().min(256).min(n).max(1);
            enc.dispatch_threads(MTLSize { width: n, height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        };
        let (zero, which, write) =
            (pipeline(device, "tn_scatter_zero")?, pipeline(device, "tn_scatter_last")?, pipeline(device, &format!("tn_scatter_{size}"))?);
        let encoder = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&zero);
        enc.set_output_buffer(0, Some(&last), 0);
        over(enc, &zero, places);
        enc.set_compute_pipeline_state(&which);
        enc.set_input_buffer(0, Some(ids.buffer()), il.start_offset() * 8);
        enc.set_output_buffer(1, Some(&last), 0);
        bind_flag(enc, 2, device)?;
        enc.set_bytes(3, &dims);
        enc.set_bytes(4, &strides);
        enc.set_bytes(5, &shape);
        over(enc, &which, n);
        enc.set_compute_pipeline_state(&write);
        enc.set_input_buffer(0, Some(from.buffer()), fl.start_offset() * size);
        enc.set_input_buffer(1, Some(ids.buffer()), il.start_offset() * 8);
        enc.set_input_buffer(2, Some(&last), 0);
        enc.set_output_buffer(3, Some(to.buffer()), tl.start_offset() * size);
        enc.set_bytes(4, &dims);
        enc.set_bytes(5, &strides);
        enc.set_bytes(6, &given);
        enc.set_bytes(7, &shape);
        over(enc, &write, n);
        Ok(())
    }
}

/// `to[.., ids[i], ..] = from[i]` for each coordinate `i` of `ids`, the last of several at one place
/// staying, in `to`'s own buffer. `to` and `ids` (`int64`) are contiguous; `from` has the type of `to`,
/// is not of its storage, and is as large as `ids` on every axis at least (`broadcast_as` is fine). An
/// index outside `dim` writes nothing and sets the flag.
pub(crate) fn scatter(to: &Tensor, dim: usize, ids: &Tensor, from: &Tensor) -> Result<()> {
    if to.rank() > AXES {
        candle_core::bail!("torchnative-scatter: {} axes, at most {AXES}", to.rank());
    }
    if ids.elem_count() == 0 {
        return Ok(());
    }
    to.inplace_op3(ids, from, &Scatter { dim })
}

struct Bits {
    kind: u32,
}

impl candle_core::CustomOp2 for Bits {
    fn name(&self) -> &'static str {
        "torchnative-bitwise"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, a: &MetalStorage, al: &Layout, b: &MetalStorage, bl: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = a.device();
        let n = al.shape().elem_count();
        let pipe = pipeline(device, "tn_bitwise")?;
        let output = device.new_buffer(n, DType::I64, "torchnative-bitwise")?;
        let encoder = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(a.buffer()), al.start_offset() * 8);
        enc.set_input_buffer(1, Some(b.buffer()), bl.start_offset() * 8);
        enc.set_output_buffer(2, Some(&output), 0);
        enc.set_bytes(3, &self.kind);
        let width = pipe.max_total_threads_per_threadgroup().min(256).min(n).max(1);
        enc.dispatch_threads(MTLSize { width: n, height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), n, DType::I64), al.shape().clone()))
    }
}

/// `a & b` (`kind` 0), `a | b` (1) or `a ^ b` (2) of two contiguous `int64` tensors of one shape.
pub(crate) fn bitwise(a: &Tensor, b: &Tensor, kind: u32) -> Result<Tensor> {
    a.apply_op2_no_bwd(b, &Bits { kind })
}
