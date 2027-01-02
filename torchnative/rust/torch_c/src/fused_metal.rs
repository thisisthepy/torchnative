//! The replay's fused kernels on Metal (issue #536): RMSNorm, the rotary
//! embedding and SiLU times up projection, each one dispatch where the
//! recorded graph issues five, five and two.
//!
//! A 512-token prefill of SmolLM2-135M on `mps` issues about 1900 kernels; the
//! three patterns are about 570 of them, each a full pass over an activation.
//! The CPU replay fuses the same patterns (`aten::rms_norm_f32_fused` and its
//! siblings) with the unfused kernels' own arithmetic. Here the kernels are
//! our own Metal source, compiled once per process on the tensors' device, and
//! the arithmetic is the eager graph's in `float` with one rounding to the
//! storage dtype at the end, so a result may differ from the unfused graph's
//! in the last bits (each unfused op rounds on its own; Metal may contract a
//! multiply-add). The tests bound the difference.

use std::sync::OnceLock;

use candle_core::{CpuStorage, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// One threadgroup per row of `d`: sum of squares in float, then
// x * rsqrt(mean + eps) * w.
template <typename T>
METAL_FUNC void rms_norm_rows(
    device const T *x, device const T *w, device T *out,
    constant uint &d, constant float &eps,
    threadgroup float *shared, uint row, uint tid, uint tpg
) {
    device const T *r = x + ulong(row) * d;
    float acc = 0.0f;
    for (uint i = tid; i < d; i += tpg) { float v = float(r[i]); acc += v * v; }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(shared[0] / float(d) + eps);
    device T *o = out + ulong(row) * d;
    for (uint i = tid; i < d; i += tpg) o[i] = T(float(r[i]) * inv * float(w[i]));
}

#define RMS(NAME, T) \
kernel void NAME(device const T *x [[buffer(0)]], device const T *w [[buffer(1)]], \
    device T *out [[buffer(2)]], constant uint &d [[buffer(3)]], constant float &eps [[buffer(4)]], \
    threadgroup float *shared [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]]) \
{ rms_norm_rows<T>(x, w, out, d, eps, shared, row, tid, tpg); }
RMS(tn_rms_norm_f32, float)
RMS(tn_rms_norm_f16, half)
RMS(tn_rms_norm_bf16, bfloat)

// x * cos + rotate_half(x) * sin over a strided [b, h, s, d] x and
// broadcasting cos/sin (stride 0 on a size-1 axis); out contiguous.
// st = {x strides b,h,s; cos strides b,h,s; sin strides b,h,s}, dims = {h, s, d}.
template <typename T>
METAL_FUNC void rope_one(
    device const T *x, device const T *c, device const T *sn, device T *out,
    constant uint *dims, constant uint *st, uint gid
) {
    uint h = dims[0], s = dims[1], d = dims[2], half_d = d / 2;
    uint i = gid % half_d; uint rest = gid / half_d;
    uint si = rest % s; rest /= s;
    uint hi = rest % h; uint bi = rest / h;
    uint xb = bi * st[0] + hi * st[1] + si * st[2];
    uint cb = bi * st[3] + hi * st[4] + si * st[5];
    uint sb = bi * st[6] + hi * st[7] + si * st[8];
    float x1 = float(x[xb + i]), x2 = float(x[xb + i + half_d]);
    ulong o = ((ulong(bi) * h + hi) * s + si) * d;
    out[o + i] = T(x1 * float(c[cb + i]) + (-x2) * float(sn[sb + i]));
    out[o + i + half_d] = T(x2 * float(c[cb + i + half_d]) + x1 * float(sn[sb + i + half_d]));
}

#define ROPE(NAME, T) \
kernel void NAME(device const T *x [[buffer(0)]], device const T *c [[buffer(1)]], \
    device const T *sn [[buffer(2)]], device T *out [[buffer(3)]], \
    constant uint *dims [[buffer(4)]], constant uint *st [[buffer(5)]], constant uint &n [[buffer(6)]], \
    uint gid [[thread_position_in_grid]]) \
{ if (gid < n) rope_one<T>(x, c, sn, out, dims, st, gid); }
ROPE(tn_rope_f32, float)
ROPE(tn_rope_f16, half)
ROPE(tn_rope_bf16, bfloat)

#define SILU_MUL(NAME, T) \
kernel void NAME(device const T *g [[buffer(0)]], device const T *u [[buffer(1)]], \
    device T *out [[buffer(2)]], constant uint &n [[buffer(3)]], uint gid [[thread_position_in_grid]]) \
{ if (gid < n) { float v = float(g[gid]); out[gid] = T(v / (1.0f + exp(-v)) * float(u[gid])); } }
SILU_MUL(tn_silu_mul_f32, float)
SILU_MUL(tn_silu_mul_f16, half)
SILU_MUL(tn_silu_mul_bf16, bfloat)

// Rows by index (#716): an index outside the dimension touches nothing and sets the flag.
template<typename T> METAL_FUNC void index_copy(
    device const T *from, device const long *ids, device T *to, device atomic_uint *bad,
    constant uint *shape, uint n, uint i) {
    if (i >= n) return;
    const uint right = shape[0], count = shape[1], size = shape[2], l = i / right, r = i % right;
    for (uint j = 0; j < count; j++) {
        const long at = ids[j];
        if (at < 0 || at >= long(size)) { atomic_store_explicit(bad, 1, memory_order_relaxed); continue; }
        to[(l * size + uint(at)) * right + r] = from[(l * count + j) * right + r];
    }
}
#define INDEX_COPY(N, T) kernel void tn_index_copy_##N( \
    device const T *from [[buffer(0)]], device const long *ids [[buffer(1)]], device T *to [[buffer(2)]], \
    device atomic_uint *bad [[buffer(3)]], constant uint *shape [[buffer(4)]], constant uint &n [[buffer(5)]], \
    uint i [[thread_position_in_grid]]) { index_copy<T>(from, ids, to, bad, shape, n, i); }
INDEX_COPY(1, uchar)
INDEX_COPY(2, ushort)
INDEX_COPY(4, uint)
INDEX_COPY(8, ulong)
kernel void tn_checked_ids(
    device const long *ids [[buffer(0)]], device long *out [[buffer(1)]], device atomic_uint *bad [[buffer(2)]],
    constant ulong &size [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const bool outside = ids[i] < 0 || ulong(ids[i]) >= size;
    if (outside) atomic_store_explicit(bad, 1, memory_order_relaxed);
    out[i] = outside ? 0x7FFFFFFFFFFFFFFF : ids[i];
}

// scatter (#730), in three steps over the flat index `i`, whose coordinates give the place in the
// result but for `ids[i]` along `dim`: of several writes to one place the last stays, so each place
// first keeps the largest `i + 1` that names it.
METAL_FUNC uint scatter_place(uint i, long at, constant uint *dims, constant uint *strides, uint rank, uint dim) {
    uint to = uint(at) * strides[dim];
    for (uint d = rank; d-- > 0;) { if (d != dim) to += i % dims[d] * strides[d]; i /= dims[d]; }
    return to;
}
kernel void tn_scatter_zero(device uint *last [[buffer(0)]], uint i [[thread_position_in_grid]]) { last[i] = 0; }
kernel void tn_scatter_last(
    device const long *ids [[buffer(0)]], device atomic_uint *last [[buffer(1)]], device atomic_uint *bad [[buffer(2)]],
    constant uint *dims [[buffer(3)]], constant uint *strides [[buffer(4)]], constant uint *s [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    const long at = ids[i];
    if (at < 0 || at >= long(s[2])) { atomic_store_explicit(bad, 1, memory_order_relaxed); return; }
    atomic_fetch_max_explicit(&last[scatter_place(i, at, dims, strides, s[0], s[1])], i + 1, memory_order_relaxed);
}
template<typename T> METAL_FUNC void scatter(
    device const T *from, device const long *ids, device const uint *last, device T *to,
    constant uint *dims, constant uint *strides, constant uint *given, constant uint *s, uint i) {
    const long at = ids[i];
    if (at < 0 || at >= long(s[2])) return;
    const uint place = scatter_place(i, at, dims, strides, s[0], s[1]);
    if (last[place] != i + 1) return;
    uint rest = i, x = 0;
    for (uint d = s[0]; d-- > 0;) { x += rest % dims[d] * given[d]; rest /= dims[d]; }
    to[place] = from[x];
}
#define SCATTER(N, T) kernel void tn_scatter_##N( \
    device const T *from [[buffer(0)]], device const long *ids [[buffer(1)]], device const uint *last [[buffer(2)]], \
    device T *to [[buffer(3)]], constant uint *dims [[buffer(4)]], constant uint *strides [[buffer(5)]], \
    constant uint *given [[buffer(6)]], constant uint *s [[buffer(7)]], uint i [[thread_position_in_grid]]) { \
    scatter<T>(from, ids, last, to, dims, strides, given, s, i); }
SCATTER(1, uchar)
SCATTER(2, ushort)
SCATTER(4, uint)
SCATTER(8, ulong)

kernel void tn_bitwise(
    device const long *a [[buffer(0)]], device const long *b [[buffer(1)]], device long *out [[buffer(2)]],
    constant uint &kind [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (kind > 2) {  // a / b towards minus infinity, or its remainder; b is not 0, and the smallest number by -1 is itself
        if (b[i] == -1) { out[i] = kind == 3 ? long(0ul - ulong(a[i])) : 0; return; }
        const long q = a[i] / b[i], r = a[i] - q * b[i];
        const bool off = r != 0 && (r < 0) != (b[i] < 0);
        out[i] = kind == 3 ? (off ? q - 1 : q) : (off ? r + b[i] : r);
        return;
    }
    out[i] = kind == 0 ? a[i] & b[i] : kind == 1 ? a[i] | b[i] : a[i] ^ b[i];
}

// One query row of each head over keys and values in half, in float throughout (#726).
// A SIMD group takes every G-th key, a lane of it `D / 32` numbers of a key. What a group has is
// `sum(exp(score - best) * value)` and `total`, the sum of those weights; the groups are then put on
// the largest `best` of all.
template <int D>
METAL_FUNC void attend_half(
    device const float *q, device const half *k, device const half *v, device float *out,
    int per_group, int keys, ulong k_head, ulong v_head, float scale,
    device const uchar *mask, int mask_key, int mask_head,
    threadgroup float *parts, threadgroup float *bests, threadgroup float *totals, int groups,
    uint head, uint sid, uint lane
) {
    constexpr int E = D / 32;
    const int at = int(lane) * E;
    float mine[E], sum[E];
    for (int e = 0; e < E; e++) { mine[e] = q[head * D + at + e] * scale; sum[e] = 0.0f; }
    device const half *kh = k + (head / per_group) * k_head + at;
    device const half *vh = v + (head / per_group) * v_head + at;
    device const uchar *open = mask + int(head) * mask_head;
    float best = -1e38f, total = 0.0f;
    for (int i = int(sid); i < keys; i += groups) {
        if (!open[i * mask_key]) continue;
        float dot = 0.0f;
        for (int e = 0; e < E; e++) dot += mine[e] * float(kh[i * D + e]);
        dot = simd_sum(dot);
        const float top = max(best, dot), keep = exp(best - top), weight = exp(dot - top);
        best = top;
        total = total * keep + weight;
        for (int e = 0; e < E; e++) sum[e] = sum[e] * keep + weight * float(vh[i * D + e]);
    }
    for (int e = 0; e < E; e++) parts[int(sid) * D + at + e] = sum[e];
    if (lane == 0) { bests[sid] = best; totals[sid] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int first = int(sid) * 32 + int(lane);
    if (first >= D) return;
    float top = bests[0];
    for (int g = 1; g < groups; g++) top = max(top, bests[g]);
    float all = 0.0f;
    for (int g = 0; g < groups; g++) all += totals[g] * exp(bests[g] - top);
    for (int i = first; i < D; i += groups * 32) {
        float x = 0.0f;
        for (int g = 0; g < groups; g++) x += parts[g * D + i] * exp(bests[g] - top);
        out[head * D + i] = all == 0.0f ? 0.0f : x / all;  // 0 if every key is masked (#729)
    }
}
#define ATTEND_HALF(D, G) \
kernel void tn_attend_half_##D( \
    device const float *q [[buffer(0)]], device const half *k [[buffer(1)]], device const half *v [[buffer(2)]], \
    device float *out [[buffer(3)]], constant int &per_group [[buffer(4)]], constant int &keys [[buffer(5)]], \
    constant ulong &k_head [[buffer(6)]], constant ulong &v_head [[buffer(7)]], constant float &scale [[buffer(8)]], \
    device const uchar *mask [[buffer(10)]], constant int &mask_key [[buffer(11)]], constant int &mask_head [[buffer(12)]], \
    uint3 head [[threadgroup_position_in_grid]], uint sid [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float parts[G * D]; threadgroup float bests[G]; threadgroup float totals[G]; \
    attend_half<D>(q, k, v, out, per_group, keys, k_head, v_head, scale, mask, mask_key, mask_head, \
        parts, bests, totals, G, head.y, sid, lane); }
ATTEND_HALF(32, 32)
ATTEND_HALF(64, 32)
ATTEND_HALF(96, 32)
ATTEND_HALF(128, 32)
ATTEND_HALF(256, 16)
ATTEND_HALF(512, 8)

kernel void tn_write_bytes(
    device const uchar *from [[buffer(0)]], device uchar *to [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    to[i] = from[i];
}
"#;

/// The pipelines, by kernel name, built on the first call's device. One
/// process uses one Metal device (`device.rs`).
static PIPELINES: OnceLock<std::result::Result<Vec<(String, ComputePipeline)>, String>> = OnceLock::new();

pub(crate) fn pipeline(device: &candle_core::MetalDevice, name: &str) -> Result<ComputePipeline> {
    let built = PIPELINES.get_or_init(|| {
        let lib = device.metal_device().new_library_with_source(SOURCE, None).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for kind in ["rms_norm", "rope", "silu_mul"] {
            for dt in ["f32", "f16", "bf16"] {
                let n = format!("tn_{kind}_{dt}");
                let f = lib.get_function(&n, None).map_err(|e| e.to_string())?;
                let p = device.metal_device().new_compute_pipeline_state_with_function(&f).map_err(|e| e.to_string())?;
                out.push((n, p));
            }
        }
        for n in ["tn_write_bytes", "tn_checked_ids", "tn_index_copy_1", "tn_index_copy_2", "tn_index_copy_4", "tn_index_copy_8",
            "tn_scatter_zero", "tn_scatter_last", "tn_scatter_1", "tn_scatter_2", "tn_scatter_4", "tn_scatter_8", "tn_bitwise",
            "tn_attend_half_32", "tn_attend_half_64", "tn_attend_half_96", "tn_attend_half_128", "tn_attend_half_256", "tn_attend_half_512"] {
            let f = lib.get_function(n, None).map_err(|e| e.to_string())?;
            let p = device.metal_device().new_compute_pipeline_state_with_function(&f).map_err(|e| e.to_string())?;
            out.push((n.to_string(), p));
        }
        Ok(out)
    });
    match built {
        Ok(all) => all
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p.clone())
            .ok_or_else(|| candle_core::Error::Msg(format!("torchnative-fused-metal: no kernel {name}"))),
        Err(e) => candle_core::bail!("torchnative-fused-metal: the kernels did not compile: {e}"),
    }
}

fn suffix(dt: DType) -> Result<&'static str> {
    Ok(match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => candle_core::bail!("torchnative-fused-metal: unsupported dtype {other:?}"),
    })
}

pub(crate) fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| candle_core::Error::Msg(format!("torchnative-fused-metal: {v} exceeds u32")))
}

pub(crate) fn linear(n: usize, pipe: &ComputePipeline) -> (MTLSize, MTLSize) {
    let w = pipe.max_total_threads_per_threadgroup().min(256).max(1);
    (MTLSize { width: n.div_ceil(w), height: 1, depth: 1 }, MTLSize { width: w, height: 1, depth: 1 })
}

pub(crate) fn no_cpu() -> Result<(CpuStorage, Shape)> {
    candle_core::bail!("torchnative-fused-metal: Metal only; the caller keeps host tensors away")
}

struct RmsNorm {
    eps: f32,
}

impl CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "torchnative-fused-rms-norm"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout, w: &MetalStorage, wl: &Layout) -> Result<(MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        let device = x.device();
        let d = *xl.dims().last().unwrap_or(&0);
        let n = xl.shape().elem_count();
        let rows = if d == 0 { 0 } else { n / d };
        let pipe = pipeline(device, &format!("tn_rms_norm_{}", suffix(x.dtype())?))?;
        let output = device.new_buffer(n, x.dtype(), "torchnative-rms-norm")?;
        let size = x.dtype().size_in_bytes();
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(x.buffer()), xl.start_offset() * size);
        enc.set_input_buffer(1, Some(w.buffer()), wl.start_offset() * size);
        enc.set_output_buffer(2, Some(&output), 0);
        let (du, eps) = (u32_of(d)?, self.eps);
        enc.set_bytes(3, &du);
        enc.set_bytes(4, &eps);
        let tpg = pipe.max_total_threads_per_threadgroup().min(256).min(d.next_power_of_two()).max(1);
        // The tree reduction halves `tpg`: keep it a power of two.
        let tpg = if tpg.is_power_of_two() { tpg } else { tpg.next_power_of_two() / 2 };
        enc.set_threadgroup_memory_length(0, tpg * 4);
        enc.dispatch_thread_groups(
            MTLSize { width: rows, height: 1, depth: 1 },
            MTLSize { width: tpg, height: 1, depth: 1 },
        );
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), n, x.dtype()), xl.shape().clone()))
    }
}

struct Rope;

impl CustomOp3 for Rope {
    fn name(&self) -> &'static str {
        "torchnative-fused-rope"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        c: &MetalStorage,
        cl: &Layout,
        s: &MetalStorage,
        sl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        let device = x.device();
        let dims = xl.dims();
        let n = xl.shape().elem_count();
        let pipe = pipeline(device, &format!("tn_rope_{}", suffix(x.dtype())?))?;
        let output = device.new_buffer(n, x.dtype(), "torchnative-rope")?;
        let size = x.dtype().size_in_bytes();
        let st3 = |l: &Layout| -> [usize; 3] {
            let (d, s) = (l.dims(), l.stride());
            [0, 1, 2].map(|k| if d[k] == 1 { 0 } else { s[k] })
        };
        let mut st = [0u32; 9];
        for (j, l) in [xl, cl, sl].into_iter().enumerate() {
            for (k, v) in st3(l).into_iter().enumerate() {
                st[j * 3 + k] = u32_of(v)?;
            }
        }
        let dm = [u32_of(dims[1])?, u32_of(dims[2])?, u32_of(dims[3])?];
        let threads = n / 2;
        let nn = u32_of(threads)?;
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(x.buffer()), xl.start_offset() * size);
        enc.set_input_buffer(1, Some(c.buffer()), cl.start_offset() * size);
        enc.set_input_buffer(2, Some(s.buffer()), sl.start_offset() * size);
        enc.set_output_buffer(3, Some(&output), 0);
        enc.set_bytes(4, &dm);
        enc.set_bytes(5, &st);
        enc.set_bytes(6, &nn);
        let (groups, per) = linear(threads, &pipe);
        enc.dispatch_thread_groups(groups, per);
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), n, x.dtype()), xl.shape().clone()))
    }
}

struct SiluMul;

impl CustomOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "torchnative-fused-silu-mul"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, g: &MetalStorage, gl: &Layout, u: &MetalStorage, ul: &Layout) -> Result<(MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        let device = g.device();
        let n = gl.shape().elem_count();
        let pipe = pipeline(device, &format!("tn_silu_mul_{}", suffix(g.dtype())?))?;
        let output = device.new_buffer(n, g.dtype(), "torchnative-silu-mul")?;
        let size = g.dtype().size_in_bytes();
        let nn = u32_of(n)?;
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(g.buffer()), gl.start_offset() * size);
        enc.set_input_buffer(1, Some(u.buffer()), ul.start_offset() * size);
        enc.set_output_buffer(2, Some(&output), 0);
        enc.set_bytes(3, &nn);
        let (groups, per) = linear(n, &pipe);
        enc.dispatch_thread_groups(groups, per);
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), n, g.dtype()), gl.shape().clone()))
    }
}

fn metal_float(ts: &[&Tensor]) -> std::result::Result<(), String> {
    let dt = ts[0].dtype();
    for t in ts {
        if !t.device().is_metal() {
            return Err("an operand is not on Metal".to_owned());
        }
        if t.dtype() != dt || !matches!(dt, DType::F32 | DType::F16 | DType::BF16) {
            return Err(format!("the operands are not one float dtype ({:?})", t.dtype()));
        }
    }
    Ok(())
}

/// `x * rsqrt(mean(x * x, -1) + eps) * w` for a contiguous `x` and a weight of
/// its last dim, or why not.
pub(crate) fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> std::result::Result<Result<Tensor>, String> {
    metal_float(&[x, w])?;
    let d = *x.dims().last().ok_or("the input has no last axis")?;
    if w.dims() != [d] || !x.is_contiguous() || !w.is_contiguous() || x.elem_count() == 0 {
        return Err(format!("not a contiguous {:?} with a [{d}] weight", x.dims()));
    }
    Ok(x.apply_op2_no_bwd(w, &RmsNorm { eps: eps as f32 }))
}

/// The rotary embedding `x * cos + rotate_half(x) * sin` of a 4-D `x` whose
/// last dim is unit-stride, with `cos`/`sin` broadcasting to it, or why not.
pub(crate) fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> std::result::Result<Result<Tensor>, String> {
    metal_float(&[x, cos, sin])?;
    let dims = x.dims();
    if dims.len() != 4 || cos.rank() != 4 || sin.rank() != 4 || dims[3] % 2 != 0 || dims[3] == 0 {
        return Err("not a 4-D operand with an even last dim".to_owned());
    }
    for t in [x, cos, sin] {
        let (l, td) = (t.layout(), t.dims());
        if l.stride()[3] != 1 || td[3] != dims[3] || (0..3).any(|k| td[k] != dims[k] && td[k] != 1) {
            return Err(format!("{td:?} with strides {:?} is not a unit-stride broadcast of {dims:?}", l.stride()));
        }
    }
    Ok(x.apply_op3_no_bwd(cos, sin, &Rope))
}

/// `silu(g) * u` of two contiguous same-shape tensors, or why not.
pub(crate) fn silu_mul(g: &Tensor, u: &Tensor) -> std::result::Result<Result<Tensor>, String> {
    metal_float(&[g, u])?;
    if g.dims() != u.dims() || !g.is_contiguous() || !u.is_contiguous() {
        return Err("not two contiguous operands of one shape".to_owned());
    }
    Ok(g.apply_op2_no_bwd(u, &SiluMul))
}

/// The bytes up to which an in-place result is written by a kernel, not by a blit.
const SMALL: usize = 4096;

struct WriteBytes;

impl candle_core::InplaceOp2 for WriteBytes {
    fn name(&self) -> &'static str {
        "torchnative-write-bytes"
    }
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        no_cpu().map(|_| ())
    }
    fn metal_fwd(&self, to: &mut MetalStorage, tl: &Layout, from: &MetalStorage, fl: &Layout) -> Result<()> {
        use candle_core::backend::BackendStorage;
        let device = to.device();
        let pipe = pipeline(device, "tn_write_bytes")?;
        let size = to.dtype().size_in_bytes();
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(from.buffer()), fl.start_offset() * size);
        enc.set_output_buffer(1, Some(to.buffer()), tl.start_offset() * size);
        let n = tl.shape().elem_count() * size;
        let width = pipe.max_total_threads_per_threadgroup().min(256).min(n).max(1);
        enc.dispatch_threads(MTLSize { width: n, height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        Ok(())
    }
}

/// Write `from` into `to`, both contiguous, of one type and shape and not of one storage, if they
/// are small; false if they are not. A blit ends the encoder that the kernels around it share, and
/// a step on a static cache adds 1 to a counter in every layer: 60 us of the GPU each on an M1 (#712).
pub(crate) fn write_small(to: &Tensor, from: &Tensor) -> Result<bool> {
    let bytes = to.elem_count() * to.dtype().size_in_bytes();
    if !to.device().is_metal() || !from.device().is_metal() || bytes == 0 || bytes > SMALL {
        return Ok(false);
    }
    to.inplace_op2(from, &WriteBytes)?;
    Ok(true)
}
