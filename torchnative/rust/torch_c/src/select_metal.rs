//! `topk` and `nonzero` on Metal (issue #685): what a mixture-of-experts
//! router and its expert loop need, on the device that holds the tensors.
//!
//! **Why own kernels.** Apple's MPSGraph has `topK` (macOS 12) and `bottomK`
//! (macOS 14); their headers promise neither an order for ties nor a place for
//! NaN, and a graph encodes into its own command encoders, while candle's
//! buffers are hazard-untracked and ordered by candle's own fences, so every
//! call would have to drain the queue first. Upstream's `mps` sorts with its
//! own Metal kernels too.
//!
//! **`topk`.** The order is total: by value (NaN above everything, the two
//! zeros equal), then by position, so ties come out in ascending position:
//! what upstream 2.15's `mps` answered in every case measured, and what
//! `OrderAlgo::Stable` gives. Blocks of `BLOCK` elements are ranked by
//! counting in one dispatch; neighbouring blocks are then merged, each entry
//! finding its rank by a binary search in its sibling. Entries ranked `k` or
//! later are dropped at once, so a merge touches at most `k` per block.
//!
//! **`nonzero`.** One dispatch counts each block of the mask, the counts come
//! to the host (the result's length is a shape, and a shape is a host value),
//! and a second dispatch writes the coordinates.
//!
//! Floats are compared by their bits, not with Metal's float comparisons: the
//! library is compiled with fast math, which may assume there is no NaN.

use std::sync::OnceLock;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, CustomOp2, DType, Layout, MetalDevice, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

/// Elements ranked by counting before the first merge, and mask elements one
/// thread of `nonzero` walks. The source below has the same number.
const BLOCK: usize = 64;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint BLOCK = 64;

// Sign and magnitude to an ordered integer; every NaN is the greatest.
METAL_FUNC long ordered(uint bits, uint sign, uint infinity) {
    uint magnitude = bits & (sign - 1);
    if (magnitude > infinity) return LONG_MAX;
    return (bits & sign) ? -long(magnitude) : long(magnitude);
}
struct F32 { typedef uint raw; static long key(uint v) { return ordered(v, 0x80000000u, 0x7f800000u); } };
struct F16 { typedef ushort raw; static long key(ushort v) { return ordered(v, 0x8000u, 0x7c00u); } };
struct BF16 { typedef ushort raw; static long key(ushort v) { return ordered(v, 0x8000u, 0x7f80u); } };
struct I64 { typedef long raw; static long key(long v) { return v; } };

METAL_FUNC bool before(long a, long b, bool largest) { return largest ? a > b : a < b; }

// How many entries block `b` holds: blocks span `span` elements of a row of
// `n` and keep `width` of them.
METAL_FUNC uint held(uint b, uint span, uint width, uint n) {
    ulong start = ulong(b) * span;
    return start >= n ? 0 : uint(min(ulong(width), min(ulong(span), n - start)));
}

struct Rank { uint n; uint width; uint stride; uint largest; };

template <typename D>
METAL_FUNC void rank_block(device const typename D::raw *x, device uint *out, constant Rank &p, uint gid) {
    uint row = gid / p.n, j = gid % p.n, b = j / BLOCK, start = b * BLOCK;
    uint end = min(start + BLOCK, p.n);
    device const typename D::raw *r = x + ulong(row) * p.n;
    long mine = D::key(r[j]);
    uint rank = 0;
    for (uint i = start; i < end; i++) {
        long other = D::key(r[i]);
        rank += uint(before(other, mine, p.largest) || (other == mine && i < j));
    }
    if (rank < p.width) out[ulong(row) * p.stride + b * p.width + rank] = j;
}

// span, width, stride of the blocks read; width and stride of those written.
struct Merge { uint n; uint span; uint width; uint stride; uint blocks; uint out_width; uint out_stride; uint largest; };

template <typename D>
METAL_FUNC void merge_blocks(device const typename D::raw *x, device const uint *in, device uint *out, constant Merge &p, uint gid) {
    uint row = gid / p.stride, slot = gid % p.stride, b = slot / p.width, at = slot % p.width;
    if (at >= held(b, p.span, p.width, p.n)) return;
    device const typename D::raw *r = x + ulong(row) * p.n;
    device const uint *entries = in + ulong(row) * p.stride;
    uint j = entries[slot];
    long mine = D::key(r[j]);
    uint other = b ^ 1;
    bool second = b & 1;
    // The sibling's entries that come first: ties go to the first block.
    uint low = 0, high = other < p.blocks ? held(other, p.span, p.width, p.n) : 0;
    while (low < high) {
        uint mid = (low + high) / 2;
        long theirs = D::key(r[entries[other * p.width + mid]]);
        if (before(theirs, mine, p.largest) || (second && theirs == mine)) low = mid + 1; else high = mid;
    }
    uint rank = at + low;
    if (rank < p.out_width) out[ulong(row) * p.out_stride + (b / 2) * p.out_width + rank] = j;
}

#define TOPK(NAME, D) \
kernel void tn_rank_##NAME(device const D::raw *x [[buffer(0)]], device uint *out [[buffer(1)]], \
    constant Rank &p [[buffer(2)]], constant uint &total [[buffer(3)]], uint gid [[thread_position_in_grid]]) \
{ if (gid < total) rank_block<D>(x, out, p, gid); } \
kernel void tn_merge_##NAME(device const D::raw *x [[buffer(0)]], device const uint *in [[buffer(1)]], \
    device uint *out [[buffer(2)]], constant Merge &p [[buffer(3)]], constant uint &total [[buffer(4)]], \
    uint gid [[thread_position_in_grid]]) \
{ if (gid < total) merge_blocks<D>(x, in, out, p, gid); }
TOPK(f32, F32)
TOPK(f16, F16)
TOPK(bf16, BF16)
TOPK(i64, I64)

kernel void tn_mask_counts(device const uchar *mask [[buffer(0)]], device uint *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &blocks [[buffer(3)]], uint gid [[thread_position_in_grid]])
{
    if (gid >= blocks) return;
    uint count = 0;
    for (uint i = gid * BLOCK; i < min(gid * BLOCK + BLOCK, n); i++) count += uint(mask[i] != 0);
    out[gid] = count;
}

// Coordinate `axis` of the `row`-th hit goes to out[axis * hits + row].
kernel void tn_mask_coordinates(device const uchar *mask [[buffer(0)]], device const uint *offsets [[buffer(1)]],
    device long *out [[buffer(2)]], constant uint &n [[buffer(3)]], constant uint &blocks [[buffer(4)]],
    constant uint &hits [[buffer(5)]], constant uint &rank [[buffer(6)]], constant uint *strides [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= blocks) return;
    uint row = offsets[gid];
    for (uint i = gid * BLOCK; i < min(gid * BLOCK + BLOCK, n); i++) {
        if (mask[i] == 0) continue;
        uint rest = i;
        for (uint axis = 0; axis < rank; axis++) {
            out[ulong(axis) * hits + row] = long(rest / strides[axis]);
            rest %= strides[axis];
        }
        row++;
    }
}
"#;

/// The most axes `tn_mask_coordinates` is handed.
const MAX_RANK: usize = 16;

const KERNELS: [&str; 10] = [
    "tn_rank_f32", "tn_rank_f16", "tn_rank_bf16", "tn_rank_i64",
    "tn_merge_f32", "tn_merge_f16", "tn_merge_bf16", "tn_merge_i64",
    "tn_mask_counts", "tn_mask_coordinates",
];

/// Built once, on the first call's device: one process uses one Metal device
/// (`device.rs`).
fn pipeline(device: &MetalDevice, name: &str) -> Result<ComputePipeline> {
    static PIPELINES: OnceLock<std::result::Result<Vec<ComputePipeline>, String>> = OnceLock::new();
    let built = PIPELINES.get_or_init(|| {
        let metal = device.metal_device();
        let lib = metal.new_library_with_source(SOURCE, None).map_err(|e| e.to_string())?;
        KERNELS
            .iter()
            .map(|n| {
                let f = lib.get_function(n, None).map_err(|e| e.to_string())?;
                metal.new_compute_pipeline_state_with_function(&f).map_err(|e| e.to_string())
            })
            .collect()
    });
    match (built, KERNELS.iter().position(|n| *n == name)) {
        (Ok(all), Some(at)) => Ok(all[at].clone()),
        (Ok(_), None) => candle_core::bail!("torchnative-select-metal: no kernel {name}"),
        (Err(e), _) => candle_core::bail!("torchnative-select-metal: the kernels did not compile: {e}"),
    }
}

fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| candle_core::Error::Msg(format!("torchnative-select-metal: {v} exceeds u32")))
}

/// Threadgroups for `n` threads; the kernels return at once past the end.
fn linear(n: usize, pipe: &ComputePipeline) -> (MTLSize, MTLSize) {
    let w = pipe.max_total_threads_per_threadgroup().clamp(1, 256);
    (MTLSize { width: n.div_ceil(w), height: 1, depth: 1 }, MTLSize { width: w, height: 1, depth: 1 })
}

fn no_cpu() -> Result<(CpuStorage, Shape)> {
    candle_core::bail!("torchnative-select-metal: Metal only; the caller keeps host tensors away")
}

struct TopK {
    k: usize,
    largest: bool,
}

#[repr(C)]
struct RankParams {
    n: u32,
    width: u32,
    stride: u32,
    largest: u32,
}

#[repr(C)]
struct MergeParams {
    n: u32,
    span: u32,
    width: u32,
    stride: u32,
    blocks: u32,
    out_width: u32,
    out_stride: u32,
    largest: u32,
}

impl CustomOp1 for TopK {
    fn name(&self) -> &'static str {
        "torchnative-topk"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = x.device();
        let kind = match x.dtype() {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::I64 => "i64",
            other => candle_core::bail!("torchnative-topk: unsupported dtype {other:?}"),
        };
        let mut dims = l.dims().to_vec();
        let n = dims.last().copied().unwrap_or(0);
        let rows = l.shape().elem_count() / n.max(1);
        let at = l.start_offset() * x.dtype().size_in_bytes();
        let largest = u32::from(self.largest);

        let mut span = BLOCK;
        let mut blocks = n.div_ceil(BLOCK);
        let mut width = self.k.min(BLOCK);
        let mut entries = device.new_buffer(rows * blocks * width, DType::U32, "torchnative-topk")?;
        {
            let pipe = pipeline(device, &format!("tn_rank_{kind}"))?;
            let encoder = device.command_encoder()?;
            let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_input_buffer(0, Some(x.buffer()), at);
            enc.set_output_buffer(1, Some(&entries), 0);
            enc.set_bytes(2, &RankParams { n: u32_of(n)?, width: u32_of(width)?, stride: u32_of(blocks * width)?, largest });
            enc.set_bytes(3, &u32_of(rows * n)?);
            let (groups, per_group) = linear(rows * n, &pipe);
            enc.dispatch_thread_groups(groups, per_group);
        }
        while blocks > 1 {
            let (out_blocks, out_width) = (blocks.div_ceil(2), self.k.min(2 * span));
            let out = device.new_buffer(rows * out_blocks * out_width, DType::U32, "torchnative-topk")?;
            let pipe = pipeline(device, &format!("tn_merge_{kind}"))?;
            let encoder = device.command_encoder()?;
            let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            enc.set_compute_pipeline_state(&pipe);
            enc.set_input_buffer(0, Some(x.buffer()), at);
            enc.set_input_buffer(1, Some(&entries), 0);
            enc.set_output_buffer(2, Some(&out), 0);
            enc.set_bytes(3, &MergeParams {
                n: u32_of(n)?,
                span: u32_of(span)?,
                width: u32_of(width)?,
                stride: u32_of(blocks * width)?,
                blocks: u32_of(blocks)?,
                out_width: u32_of(out_width)?,
                out_stride: u32_of(out_blocks * out_width)?,
                largest,
            });
            let threads = rows * blocks * width;
            enc.set_bytes(4, &u32_of(threads)?);
            let (groups, per_group) = linear(threads, &pipe);
            enc.dispatch_thread_groups(groups, per_group);
            drop(encoder);
            entries = out;
            (span, blocks, width) = (2 * span, out_blocks, out_width);
        }
        if let Some(last) = dims.last_mut() {
            *last = self.k;
        }
        Ok((MetalStorage::new(entries, device.clone(), rows * self.k, DType::U32), Shape::from(dims)))
    }
}

/// The positions (`u32`) of the `k` greatest or least entries along the last
/// axis, best first. `x` is on Metal, contiguous, not empty, of dtype
/// f32/f16/bf16/i64, and `1 <= k <= n`.
pub(crate) fn topk_positions(x: &Tensor, k: usize, largest: bool) -> Result<Tensor> {
    x.apply_op1_no_bwd(&TopK { k, largest })
}

struct MaskCounts;

impl CustomOp1 for MaskCounts {
    fn name(&self) -> &'static str {
        "torchnative-mask-counts"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, mask: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = mask.device();
        let n = l.shape().elem_count();
        let blocks = n.div_ceil(BLOCK);
        let pipe = pipeline(device, "tn_mask_counts")?;
        let output = device.new_buffer(blocks, DType::U32, "torchnative-mask-counts")?;
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(mask.buffer()), l.start_offset());
        enc.set_output_buffer(1, Some(&output), 0);
        enc.set_bytes(2, &u32_of(n)?);
        enc.set_bytes(3, &u32_of(blocks)?);
        let (groups, per_group) = linear(blocks, &pipe);
        enc.dispatch_thread_groups(groups, per_group);
        drop(encoder);
        Ok((MetalStorage::new(output, device.clone(), blocks, DType::U32), Shape::from(blocks)))
    }
}

/// How many of each `BLOCK` elements of the flat `u8` mask are set.
pub(crate) fn mask_counts(mask: &Tensor) -> Result<Tensor> {
    mask.apply_op1_no_bwd(&MaskCounts)
}

struct MaskCoordinates {
    hits: usize,
    dims: Vec<usize>,
}

impl CustomOp2 for MaskCoordinates {
    fn name(&self) -> &'static str {
        "torchnative-mask-coordinates"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, mask: &MetalStorage, l: &Layout, offsets: &MetalStorage, ol: &Layout) -> Result<(MetalStorage, Shape)> {
        let device = mask.device();
        let n = l.shape().elem_count();
        let (blocks, rank) = (n.div_ceil(BLOCK), self.dims.len());
        if rank > MAX_RANK {
            candle_core::bail!("torchnative-mask-coordinates: {rank} axes, at most {MAX_RANK}");
        }
        let mut strides = [1u32; MAX_RANK];
        let mut stride = 1usize;
        for axis in (0..rank).rev() {
            strides[axis] = u32_of(stride)?;
            stride *= self.dims[axis];
        }
        let pipe = pipeline(device, "tn_mask_coordinates")?;
        let output = device.new_buffer(rank * self.hits, DType::I64, "torchnative-mask-coordinates")?;
        let encoder = device.command_encoder()?;
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        enc.set_input_buffer(0, Some(mask.buffer()), l.start_offset());
        enc.set_input_buffer(1, Some(offsets.buffer()), ol.start_offset() * DType::U32.size_in_bytes());
        enc.set_output_buffer(2, Some(&output), 0);
        enc.set_bytes(3, &u32_of(n)?);
        enc.set_bytes(4, &u32_of(blocks)?);
        enc.set_bytes(5, &u32_of(self.hits)?);
        enc.set_bytes(6, &u32_of(rank)?);
        enc.set_bytes(7, &strides);
        let (groups, per_group) = linear(blocks, &pipe);
        enc.dispatch_thread_groups(groups, per_group);
        drop(encoder);
        let shape = Shape::from((rank, self.hits));
        Ok((MetalStorage::new(output, device.clone(), rank * self.hits, DType::I64), shape))
    }
}

/// `(rank, hits)` `i64` coordinates of the set elements of the flat `u8`
/// mask of a tensor of shape `dims`, in row-major order. `counts` is
/// `mask_counts` of the same mask, read by the caller; at least one is set.
pub(crate) fn mask_coordinates(mask: &Tensor, counts: &[u32], dims: &[usize]) -> Result<Tensor> {
    let mut hits = 0u32;
    let offsets: Vec<u32> = counts.iter().map(|c| { let at = hits; hits += c; at }).collect();
    let offsets = Tensor::from_vec(offsets, counts.len(), mask.device())?;
    mask.apply_op2_no_bwd(&offsets, &MaskCoordinates { hits: hits as usize, dims: dims.to_vec() })
}
