//! Fused scaled-dot-product attention on Metal (S7.3, issue #179).
//!
//! `aten._scaled_dot_product_flash_attention_for_cpu` is the op every
//! `F.scaled_dot_product_attention` reaches here, on every device
//! (`bootstrap.py`'s `scaled_dot_product_attention`). On `mps` its default
//! branch spelled attention out in candle tensor ops: a `q k^T` matmul, a
//! scale-and-mask pass, a row max, `exp`, a row sum, a divide and a `p v`
//! matmul, each its own Metal kernel with its own `[B, H, L, S]` buffer.
//! This is one kernel instead: candle-metal-kernels' MLX-derived
//! `steel_attention` (prefill, or a mask) and `sdpa_vector` (decode, `L == 1`),
//! with an online softmax and no score matrix in device memory.
//!
//! **What it computes is upstream's attention to within a tolerance, not
//! bit for bit.** The online softmax rescales partial sums block by block, so
//! the order of additions differs from upstream's blocked CPU kernel and from
//! the unfused branch. `crate::flash` remains the bit-exact reference.
//!
//! **Where it is used, and why only there** (`eligible`):
//!
//! * an explicit mask (#536, #712), boolean or additive of the
//!   query's dtype, `[B or 1, H or 1, L, S]`, not with `is_causal`. Eager
//!   transformers passes `attn_mask=None, is_causal=True` on an unpadded
//!   prefill, but the graph Dynamo traces of the same model builds the causal
//!   mask explicitly, and that call took the unfused branch at about 35 times
//!   the fused kernel's time (SmolLM2-135M, 512 tokens, M1: 17.7 vs 0.52 ms a
//!   layer). A boolean mask becomes an additive one first (`true` keeps the
//!   key, as upstream). One row with a boolean mask, which a replay hands over
//!   for a step on a static cache, takes `sdpa_vector` with the mask as it is
//!   (`MaskedRow`; `scaled_dot_product_attention` itself makes it additive):
//!   it skips the keys that are masked, where `steel_attention` reads the whole
//!   room. One row with an additive mask goes through `steel_attention`.
//! * `is_causal` only when `L == S`. The kernel's causal mask is bottom-right
//!   aligned (`ql_off = kl - ql` in `call_sdpa_full`); upstream's is top-left.
//!   They are the same mask exactly when the query and key lengths agree.
//! * decode (`L == 1`) only when not causal: a top-left causal mask with one
//!   query attends to the first key alone, which `sdpa_vector` cannot express.
//! * head dims the kernels are instantiated for, and `float32`/`float16`/
//!   `bfloat16`, with `head_dim` equal for q, k and v.
//!
//! **logsumexp is not computed.** The fused kernels do not produce it, and no
//! forward in this repository reads it (`tape.rs`'s `sdpa_backward` recomputes
//! from q, k and v). It is returned as a meta tensor of the right shape and
//! dtype, so reading its values refuses by name instead of returning numbers
//! nobody computed.

use candle_core::{CpuStorage, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::kernels::sdpa::{call_sdpa_full, call_sdpa_vector, SdpaDType};

const FULL_HEAD_DIMS: [usize; 7] = [32, 64, 72, 80, 96, 128, 256];
const VECTOR_HEAD_DIMS: [usize; 6] = [32, 64, 96, 128, 256, 512];

/// Whether the fused kernel computes exactly this call's attention.
/// `q`/`k`/`v` are `[B, H, L, D]`, `[B, Hkv, S, D]`, `[B, Hkv, S, Dv]`.
pub fn eligible(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    is_causal: bool,
) -> bool {
    if !q.device().is_metal() {
        return false;
    }
    if mask.is_some_and(|m| !masks_fit(q, k, m, is_causal)) {
        return false;
    }
    matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
        && k.dtype() == q.dtype()
        && v.dtype() == q.dtype()
        && shapes_fit(q, k, v, mask, is_causal)
}

fn masks_fit(q: &Tensor, k: &Tensor, m: &Tensor, is_causal: bool) -> bool {
    let (qd, md) = (q.dims(), m.dims());
    !is_causal
        && qd.len() == 4
        && m.device().is_metal()
        && (m.dtype() == DType::U8 || m.dtype() == q.dtype())
        && md.len() == 4
        && (md[0] == 1 || md[0] == qd[0])
        && (md[1] == 1 || md[1] == qd[1])
        && md[2] == qd[2]
        && md[3] == k.dims().get(2).copied().unwrap_or(0)
}

/// The cases of `eligible`, but for the types of `q`, `k` and `v`.
fn shapes_fit(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, is_causal: bool) -> bool {
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
        return false;
    }
    let (b, h, l, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (hkv, s) = (kd[1], kd[2]);
    if kd[0] != b || vd[0] != b || vd[1] != hkv || vd[2] != s || kd[3] != d || vd[3] != d {
        return false;
    }
    if hkv == 0 || h % hkv != 0 || l == 0 || s == 0 {
        return false;
    }
    if l == 1 && mask.is_none() {
        !is_causal && VECTOR_HEAD_DIMS.contains(&d)
    } else {
        let row = l == 1 && !is_causal && VECTOR_HEAD_DIMS.contains(&d) && mask.is_some_and(|m| m.dtype() == DType::U8);
        // No pipeline can be made of the float32 kernel for a head of 256 (#727).
        row || (!is_causal || l == s) && FULL_HEAD_DIMS.contains(&d) && !(d == 256 && q.dtype() == DType::F32)
    }
}

/// A `float32` query over keys and values in `float16`, as a replay reads a `float16` cache.
fn over_half(q: &Tensor, k: &Tensor, v: &Tensor) -> bool {
    (q.dtype(), k.dtype(), v.dtype()) == (DType::F32, DType::F16, DType::F16)
}

/// Whether the one-row kernel computes this call with its boolean mask. Keys and values may be
/// `float16` under a `float32` query; who may ask for that is the caller's question.
pub fn takes_a_row(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, is_causal: bool) -> bool {
    mask.dtype() == DType::U8
        && (eligible(q, k, v, Some(mask), is_causal)
            || over_half(q, k, v) && q.device().is_metal() && masks_fit(q, k, mask, is_causal) && shapes_fit(q, k, v, Some(mask), is_causal))
        && q.dims()[2] == 1
        && VECTOR_HEAD_DIMS.contains(&q.dims()[3])
}

thread_local! {
    /// Set by a replay just before an attention node whose result is read only
    /// as `transpose(1, 2).contiguous()` (`capture.rs`, #536): the prefill
    /// kernel then writes `[b, l, h, d]` and the result is its transposed
    /// view, so that `contiguous` finds it contiguous and copies nothing.
    /// Read and cleared by the next `attend`.
    pub(crate) static OUT_BLHD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `softmax(scale * q k^T [+ causal]) v`, fused. Call only when `eligible`.
pub fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f32, is_causal: bool) -> Result<Tensor> {
    // `steel_attention` reads q, k and v through their batch/head/row strides
    // and needs only a unit last stride. `sdpa_vector` reads q densely and
    // k/v as `(batch * kv_heads + head) * head_stride + row * D`, so it needs
    // rows dense and the batch stride to be `kv_heads * head_stride`. A
    // narrowed preallocated KV cache (`torchnative.kernels.kv_cache`, issue
    // #180) has exactly that layout, so it is read in place, not copied.
    let blhd = OUT_BLHD.with(|c| c.replace(false));
    if let Some(m) = mask.filter(|m| takes_a_row(q, k, v, m, is_causal)) {
        let (q, k, v) = (q.contiguous()?, readable(k, true)?, readable(v, true)?);
        return q.apply_op3_no_bwd(&k, &v, &MaskedRow { scale, mask: m.clone() });
    }
    let decode = q.dims()[2] == 1 && mask.is_none();
    let blhd = blhd && !decode;
    let q = if decode { q.contiguous()? } else { readable(q, false)? };
    let k = readable(k, decode)?;
    let v = readable(v, decode)?;
    // The kernel reads the mask from the start of its buffer with a unit last
    // stride (`call_sdpa_full` takes no mask offset), and in the query's dtype.
    let mask = match mask {
        None => None,
        Some(m) => {
            let m = if m.dtype() == DType::U8 {
                // `ln(1) = 0` keeps a key and `ln(0) = -inf` drops it: the
                // additive mask in two element-wise kernels, with no constant
                // tensors to upload from the host on every call.
                m.to_dtype(q.dtype())?.log()?
            } else {
                m.clone()
            };
            let ok = m.layout().start_offset() == 0 && m.stride()[3] == 1;
            Some(if ok { m } else { m.contiguous()? })
        }
    };
    let out = q.apply_op3_no_bwd(&k, &v, &FusedSdpa { scale, is_causal, mask, blhd })?;
    if blhd {
        out.transpose(1, 2)
    } else {
        Ok(out)
    }
}

fn readable(t: &Tensor, vector: bool) -> Result<Tensor> {
    let st = t.stride();
    let d = t.dims();
    let ok = st[3] == 1 && (!vector || (st[2] == d[3] && (d[0] == 1 || st[0] == d[1] * st[1])));
    if ok {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

struct FusedSdpa {
    scale: f32,
    is_causal: bool,
    /// Additive, the query's dtype, offset 0, unit last stride (`attend`).
    mask: Option<Tensor>,
    /// Write `[b, l, h, d]` (the output shape returned is that one).
    blhd: bool,
}

impl CustomOp3 for FusedSdpa {
    fn name(&self) -> &'static str {
        "torchnative-metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("torchnative-metal-sdpa: Metal only; `eligible` keeps CPU tensors away")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;

        let device = q.device();
        let itype = match q.dtype() {
            DType::F32 => SdpaDType::F32,
            DType::F16 => SdpaDType::F16,
            DType::BF16 => SdpaDType::BF16,
            other => candle_core::bail!("torchnative-metal-sdpa: unsupported dtype {other:?}"),
        };
        let qd = q_l.dims();
        let out_shape: Shape = if self.blhd { (qd[0], qd[2], qd[1], qd[3]).into() } else { q_l.shape().clone() };
        let elem_count = out_shape.elem_count();
        let output = device.new_buffer(elem_count, q.dtype(), "torchnative-sdpa-out")?;
        let size = q.dtype().size_in_bytes();
        let encoder = device.command_encoder()?;
        let q_dims = q_l.dims();
        if q_dims[2] == 1 && self.mask.is_none() {
            call_sdpa_vector(
                device.metal_device(),
                &encoder,
                device.kernels(),
                q_l.start_offset() * size,
                q_dims,
                q.buffer(),
                k_l.start_offset() * size,
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * size,
                v_l.stride(),
                v.buffer(),
                &output,
                self.scale,
                1.0,
                itype,
            )
            .map_err(candle_core::MetalError::from)?;
        } else {
            // Strides of the `[b, h, l, d]` the kernel indexes: into a
            // `[b, l, h, d]` buffer when `blhd`.
            let o_strides = if self.blhd {
                vec![qd[2] * qd[1] * qd[3], qd[3], qd[1] * qd[3], 1]
            } else {
                Layout::contiguous(out_shape.clone()).stride().to_vec()
            };
            // The mask's storage stays read-locked for the encode. Broadcast
            // axes (size 1) read with stride 0.
            let held = self.mask.as_ref().map(|m| (m.storage_and_layout(), m.dims().to_vec()));
            let (mask_type, mask_buffer, m_strides) = match &held {
                None => (None, None, None),
                Some(((guard, layout), dims)) => {
                    let candle_core::Storage::Metal(ms) = &**guard else {
                        candle_core::bail!("torchnative-metal-sdpa: the mask is not on Metal");
                    };
                    let st: Vec<usize> = (0..3).map(|i| if dims[i] == 1 { 0 } else { layout.stride()[i] }).collect();
                    (Some(itype), Some(ms.buffer()), Some(st))
                }
            };
            call_sdpa_full(
                device.metal_device(),
                &encoder,
                device.kernels(),
                q_l.start_offset() * size,
                q_dims,
                q_l.stride(),
                q.buffer(),
                k_l.start_offset() * size,
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * size,
                v.buffer(),
                v_l.stride(),
                mask_type,
                mask_buffer,
                m_strides.as_deref(),
                &output,
                &o_strides,
                self.scale,
                self.is_causal,
                itype,
            )
            .map_err(candle_core::MetalError::from)?;
        }
        Ok((
            MetalStorage::new(output, device.clone(), elem_count, q.dtype()),
            out_shape,
        ))
    }
}

/// `sdpa_vector` with its mask, one byte a key, which candle's `call_sdpa_vector` leaves out.
struct MaskedRow {
    scale: f32,
    /// Boolean, `[B or 1, H or 1, 1, S]`.
    mask: Tensor,
}

impl CustomOp3 for MaskedRow {
    fn name(&self) -> &'static str {
        "torchnative-metal-sdpa-row"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("torchnative-metal-sdpa-row: Metal only; `eligible` keeps CPU tensors away")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_l: &Layout,
        k: &MetalStorage,
        k_l: &Layout,
        v: &MetalStorage,
        v_l: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_metal_kernels::metal::{ConstantValues, Value};
        use objc2_metal::MTLSize;

        let device = q.device();
        let (batch, heads, dim) = (q_l.dims()[0], q_l.dims()[1], q_l.dims()[3]);
        let (kv_heads, keys) = (k_l.dims()[1], k_l.dims()[2]);
        // The kernel steps through the mask by key and by head, all batches' heads in one row.
        // Another batch than the first has its own only if each head has (stride `heads`).
        let mask = match self.mask.dims() {
            [1, 1, ..] => self.mask.clone(),
            _ => self.mask.broadcast_as((batch, heads, 1, keys))?.contiguous()?,
        };
        let (guard, m_l) = mask.storage_and_layout();
        let candle_core::Storage::Metal(m) = &*guard else {
            candle_core::bail!("torchnative-metal-sdpa-row: the mask is not on Metal");
        };
        let int = |n: usize| i32::try_from(n).map_err(candle_core::Error::wrap);
        let by_head = if mask.dims()[1] == 1 { 0 } else { int(keys)? };
        let kind = match q.dtype() {
            DType::F32 => "float",
            DType::F16 => "float16_t",
            DType::BF16 => "bfloat16_t",
            other => candle_core::bail!("torchnative-metal-sdpa-row: unsupported dtype {other:?}"),
        };
        // The two kernels take the same arguments in the same places.
        let (pipe, threads) = if k.dtype() == q.dtype() {
            let pipe = device
                .kernels()
                .load_pipeline_with_constants(
                    device.metal_device(),
                    candle_metal_kernels::source::Source::Sdpa,
                    format!("sdpa_vector_{kind}_{dim}"),
                    Some(ConstantValues::new(vec![(20, Value::Bool(true))])),
                )
                .map_err(candle_core::MetalError::from)?;
            (pipe, 1024)
        } else {
            let groups = 32.min(4096 / dim);
            (crate::fused_metal::pipeline(device, &format!("tn_attend_half_{dim}"))?, groups * 32)
        };
        let kept = k.dtype().size_in_bytes();
        let (count, size) = (q_l.shape().elem_count(), q.dtype().size_in_bytes());
        let output = device.new_buffer(count, q.dtype(), "torchnative-sdpa-out")?;
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(q.buffer()), q_l.start_offset() * size);
        enc.set_input_buffer(1, Some(k.buffer()), k_l.start_offset() * kept);
        enc.set_input_buffer(2, Some(v.buffer()), v_l.start_offset() * kept);
        enc.set_output_buffer(3, Some(&output), 0);
        enc.set_bytes(4, &int(heads / kv_heads)?);
        enc.set_bytes(5, &int(keys)?);
        enc.set_bytes(6, &(k_l.stride()[1] as u64));
        enc.set_bytes(7, &(v_l.stride()[1] as u64));
        enc.set_bytes(8, &self.scale);
        enc.set_bytes(9, &1f32); // no soft cap
        enc.set_input_buffer(10, Some(m.buffer()), m_l.start_offset());
        enc.set_bytes(11, &int(m_l.stride()[3])?);
        enc.set_bytes(12, &by_head);
        enc.dispatch_thread_groups(
            MTLSize { width: 1, height: batch * heads, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), count, q.dtype()), q_l.shape().clone()))
    }
}
