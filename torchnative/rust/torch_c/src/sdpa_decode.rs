//! Decode-shaped scaled dot-product attention on the CPU: a few query rows
//! per head against the whole key/value cache, one fused pass per row.
//!
//! **What this is for.** One decode step of a transformer calls
//! `aten._scaled_dot_product_flash_attention_for_cpu` once per layer with a
//! query of one token per sequence (`q_len` 1, or the packed token count of a
//! continuous batch) against a cache of hundreds of keys. Gemstone's
//! breakdown on an Intel Xeon 8573C runner (issue #74, run 44874740472,
//! SmolLM2-135M `float32`, torchnative 0.1.0b11) put 6.4 to 6.7 ms of a 75 ms
//! batch-4 decode step in those 30 calls: about 220 us per call for about
//! 340 thousand multiply-adds of work, which is overhead, not arithmetic.
//!
//! **Where the 220 us go.** `aten.rs::sdpa_flash_cpu`'s default path spells
//! the attention out in candle ops: widen and `contiguous` each operand
//! (three copies when the query is the transposed `(batch, len, heads, dim)`
//! view it always is), repeat the key/value heads for grouped-query attention
//! (two more copies), transpose and copy the key again, a batched matmul
//! (one `gemm` call per batch x head pair), `affine`, the mask's
//! `broadcast_add`, `amax`, `broadcast_sub`, `exp`, `sum`, `broadcast_div`,
//! a second batched matmul, then `log`, `broadcast_add` and `squeeze` for the
//! logsumexp: about fifteen allocations and some seventy `gemm` entries per
//! call at batch 4, each sized for a (1 x 64) by (64 x 300) product.
//!
//! **What this module does instead.** For every `(batch, head, query row)` it
//! reads the query row and the cache rows in place (any strides on the batch,
//! head and row axes, so neither the transposed query nor a cache slice is
//! copied; grouped-query heads are an index mapping, never a repeat), forms
//! the `kv_len` scores, the row maximum, the exponentials and their sum, and
//! accumulates the normalised weights against the value rows into the output
//! row, writing the logsumexp beside it. Rows are independent, so a call is
//! split across candle's persistent `BarrierPool` (`utils::barrier_pool`, the
//! pool the quantised matmul and `sort` tile over) by rows when the work is
//! at least `TORCHNATIVE_SDPA_DECODE_THREAD_MADDS` multiply-adds.
//!
//! **The arithmetic, stated so a test can pin it.** Per row:
//!
//! 1. `score[j] = (q . k[j]) * scale + 0.0` for each key `j`, the dot product
//!    over the head dimension accumulated into `LANES` partial sums, product
//!    `t` into partial sum `t mod LANES`, each step a fused multiply-add where
//!    the target has one (`avx2,fma` on x86_64 detected at run time, always on
//!    aarch64) and a separate multiply and add otherwise, the partial sums
//!    added in lane order; `scale` as `float32`; `+ 0.0` is the `affine` of the
//!    general path (it turns a negative zero positive). Then `+ mask[b, h, i, j]`
//!    when there is a mask.
//! 2. `max` over the scores (NaN if any score is NaN, as `amax` answers),
//!    `w[j] = exp(score[j] - max)` with the kernel's own `exp_s` (#467; vector
//!    lanes answer the same bits),
//!    `sum` of the `w` in key order, `p[j] = w[j] / sum`.
//! 3. `out[d] = sum over j in key order of p[j] * v[j][d]`, one fused
//!    multiply-add per term where the target has one; `logsumexp = ln(sum) + max`.
//!
//! Consequences a test checks (`tests/ops/test_sdpa_decode.py`): a row's
//! result depends on its own query, its head's cache and its mask row only,
//! so a batch-`b` call equals the `b` batch-1 calls bit for bit and a
//! `q_len`-`l` call equals the `l` one-row calls; the row split decides which
//! thread computes a row, never how, so the thread count cannot move a bit;
//! grouped-query attention equals the same call with the key/value heads
//! repeated. Against the general path, and against upstream, the agreement is
//! a bound (the general path sums the products in `gemm`'s order and the
//! weighted sum in a second GEMM), the same grade the golden harness holds the
//! general path to (`tests/golden/cases.py::_sdpa_pair_check`, 1e-5 for
//! `float32`). A fully masked row answers zeros, as upstream does (issue #729).
//!
//! **What takes this path.** Query, key and value rank 4, `float32`, on the
//! CPU, with the head dimension contiguous (stride 1), any `q_len >= 1`
//! (#466: no row limit), key length and head dimension at least 1, the query head
//! count a multiple of the key/value head count, no dropout, and either a
//! mask that is `None` or a rank-4 `float32` CPU tensor whose every dimension
//! is 1 or the full extent with its last dimension contiguous, or `is_causal`
//! with no mask (both together is upstream's error, left to the general
//! path). The causal rule is upstream's upper-left-aligned one, key `j` of
//! row `i` masked when `j > i`, applied as the `-inf` entry an explicit
//! `where(tril, 0.0, -inf)` mask would add, so a prefill answers the same bits whether transformers passes
//! `is_causal` (eager, the mask skipped) or the explicit mask it builds under
//! Dynamo tracing (run 44913474385: `tests/export/test_compile_qwen3_decode.py`
//! found the two paths one ulp apart when only the second took this kernel).
//! Everything else continues to the general path unchanged. Routed on every
//! build, Accelerate and MKL included, with no row limit (#466, Gemstone's
//! "CPU SDPA batch-invariant"): the general path's batched GEMMs (`gemm`,
//! `sgemm` or MKL) change a row's bits with the batch, the key length and the
//! query row count, so a continuous-batching server answered one request
//! differently depending on what shared its call. This kernel's rows do not.
//! From `PREFILL_ROWS` (32) query rows a call is computed in tiles of
//! `TILE_ROWS` rows of one head (#467): each key and value row is loaded once
//! per tile and the rows' dot products run as independent chains, every row
//! still in the order above, so a row equals its one-row call bit for bit.
//! Below that, query heads that share a key/value head are computed together,
//! four or two at a time, so that their keys and values are read once. Threads
//! take tiles, or rows, as they get to them, so a fast core takes more.
//! The one exception is a long prompt on Apple, `PROMPT_ROWS` or more rows of one
//! sequence: `blas_block`. Its rows are near their one-row calls, not equal.
//! One row per pass measured 2.4 to 3 times slower than the general path on
//! prefills of 128 to 2048 rows; `tests/bench/bench_sdpa_decode.py` measures it. The reference kernel (`crate::flash`), when switched on,
//! keeps its path.
//!
//! **Counters, because a faster answer is not evidence this ran** (AGENTS.md
//! §16): `_C._sdpa_decode_counters()` reports whether the path is built and
//! routed, how many calls took it and how many were split; the suite asserts
//! on counts, not timings. `TORCHNATIVE_SDPA_DECODE=0` turns the routing off
//! for an A/B against the general path on the same binary.

use candle_core::{CpuStorage, Device, DType, Storage, Tensor};
use half::{f16, slice::HalfFloatSliceExt};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Partial sums of the dot product over the head dimension: one AVX2
/// register of `f32`, two NEON registers. Part of the stated arithmetic.
const LANES: usize = 8;

/// Multiply-adds (`2 * rows * kv_len * head_dim`) from which a call is split
/// across the pool. SmolLM2-135M at batch 4 against 74 keys is 340 thousand;
/// one sequence against a 70-key cache is 81 thousand, against 910 keys a
/// million.
///
/// Measured inside a decode step, not in a loop of this call alone (issue
/// #505, Apple M1, 4 workers): in a loop the pool's workers are still spinning
/// when the next call arrives and a split wins from 74 thousand up (20.8
/// against 24.3 microseconds); between two attention calls of a real step
/// there are about 70 other operators, the workers have gone to sleep, and the
/// same 81-thousand call cost about 53 microseconds split against about 10 on
/// one thread (9.4% against 1.8% of the step). The hand-off to sleeping
/// workers is about 40 microseconds, which the split repays from about a
/// million multiply-adds (167 against 96 microseconds at 1.2 million).
pub const DEFAULT_THREAD_MADDS: usize = 1 << 20;

/// The same between the steps of a decoder layer, where the workers have not
/// gone to sleep since the last one.
const HOT_THREAD_MADDS: usize = 1 << 14;

static ENABLED: AtomicBool = AtomicBool::new(true);
static THREAD_MADDS: AtomicUsize = AtomicUsize::new(DEFAULT_THREAD_MADDS);
static CALLS: AtomicU64 = AtomicU64::new(0);
static THREADED_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFILL_TILES: AtomicU64 = AtomicU64::new(0);
/// Units of more than one tile.
static PREFILL_BLOCKS: AtomicU64 = AtomicU64::new(0);
/// Calls whose products were BLAS's (`blas_block`).
static BLAS_CALLS: AtomicU64 = AtomicU64::new(0);

/// Query rows from which a call is computed in row tiles (#467): below this a
/// call is decode-shaped and takes one row per pass over the cache.
pub const PREFILL_ROWS: usize = 32;

/// Rows of one head computed per pass over its cache on the prefill path.
/// Each key row and value row is loaded once for the tile and the rows' dot
/// products run as independent chains; every row keeps the stated arithmetic,
/// so the tile size decides speed only, never a bit.
const TILE_ROWS: usize = 4;

/// Query rows of one head that `blas_block` computes together. A constant, so
/// that the blocks, and with them the bits, do not depend on the threads.
/// Qwen3-0.6B, a prompt of 512 tokens on an M1: blocks of 64, 128 and 256 rows
/// take 87, 90 and 100 ms on 4 threads, 230, 245 and 274 ms on one.
const BLAS_ROWS: usize = 64;

/// Query rows of one sequence from which `try_attend` takes `blas_block` on
/// Apple. From as many rows on, the products of a quantised prompt are float
/// GEMMs there (`product::interleaved_dense_rows`).
const PROMPT_ROWS: usize = 96;

/// Output columns a tile keeps in registers across the keys (four NEON or
/// two AVX2 registers per row).
const CHUNK: usize = 16;

/// Rows of one head that go over the same keys before the next ones are read, at most. More read
/// the keys less often; fewer leave more units for the threads.
const BLOCK_ROWS: usize = 64;

/// Floats of the key or value rows a block goes over before the next (16 KiB).
const VALUE_BLOCK: usize = 1 << 12;

/// Read the switches once, at module initialisation.
pub fn apply_env() {
    if let Ok(raw) = std::env::var("TORCHNATIVE_SDPA_DECODE") {
        ENABLED.store(!matches!(raw.as_str(), "" | "0"), Ordering::Relaxed);
    }
    if let Some(value) = std::env::var("TORCHNATIVE_SDPA_DECODE_THREAD_MADDS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
    {
        THREAD_MADDS.store(value, Ordering::Relaxed);
    }
}

/// Is this kernel routed on this build? On every build since #466; kept as
/// a function so the counters and callers keep one answer to ask.
/// `TORCHNATIVE_SDPA_DECODE_GROUP_TILES=0` keeps grouped-query decode on the
/// one-row path, for an A/B on the same binary.
fn group_tiles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("TORCHNATIVE_SDPA_DECODE_GROUP_TILES").as_deref(), Ok("0")))
}

/// `TORCHNATIVE_SDPA_BLOCK_ROWS`: `BLOCK_ROWS` or fewer, 4 for single tiles, for an A/B on the same binary.
fn block_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| std::env::var("TORCHNATIVE_SDPA_BLOCK_ROWS").ok().and_then(|raw| raw.trim().parse().ok()).unwrap_or(BLOCK_ROWS))
}

thread_local! {
    static NARROW_MASKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While held, a mask may have fewer columns than there are keys: the ones it
/// lacks are `-inf`. Only a replay holds it, for the masks it makes itself
/// (`mask_from_bool`); a program's own mask of another width stays an error.
pub(crate) struct NarrowMasks(bool);

impl NarrowMasks {
    pub(crate) fn allow() -> Self {
        NarrowMasks(NARROW_MASKS.with(|c| c.replace(true)))
    }

    /// Held now: attention on `mps` may then also be given the boolean mask itself.
    pub(crate) fn allowed() -> bool {
        NARROW_MASKS.with(|c| c.get())
    }
}

impl Drop for NarrowMasks {
    fn drop(&mut self) {
        NARROW_MASKS.with(|c| c.set(self.0));
    }
}

thread_local! {
    static HALF_CACHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While held, a `float32` query may come with keys and values in `float16`. Only a replay holds it,
/// for a graph that widens its caches; a program's own mix of types stays the error it is upstream.
pub(crate) struct HalfCaches(bool);

impl HalfCaches {
    pub(crate) fn allow() -> Self {
        HalfCaches(HALF_CACHES.with(|c| c.replace(true)))
    }

    pub(crate) fn allowed() -> bool {
        HALF_CACHES.with(|c| c.get())
    }
}

impl Drop for HalfCaches {
    fn drop(&mut self) {
        HALF_CACHES.with(|c| c.set(self.0));
    }
}

/// `where(keep, 0.0, -inf)` as `float32`, up to the last column any row keeps:
/// a static cache's mask is as wide as the cache has room, and all but the
/// filled part is `-inf` in every row. `None` for a condition that is not a
/// contiguous rank-4 host tensor of bytes, or that keeps nothing.
pub(crate) fn mask_from_bool(keep: &Tensor) -> Option<candle_core::Result<Tensor>> {
    let (b, h, l, s) = keep.dims4().ok()?;
    if keep.dtype() != DType::U8 || !keep.device().is_cpu() || keep.elem_count() == 0 {
        return None;
    }
    let (guard, layout) = keep.storage_and_layout();
    let (start, end) = layout.contiguous_offsets()?;
    let Storage::Cpu(CpuStorage::U8(data)) = &*guard else { return None };
    let data = &data[start..end];
    let mut width = 0;
    for row in data.chunks_exact(s) {
        // The empty tail in blocks, then the byte.
        let mut tail = &row[width..];
        while tail.len() >= 64 && tail[tail.len() - 64..].iter().fold(0, |a, &x| a | x) == 0 {
            tail = &tail[..tail.len() - 64];
        }
        width += tail.iter().rposition(|&x| x != 0).map_or(0, |at| at + 1);
    }
    if width == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(b * h * l * width);
    for row in data.chunks_exact(s) {
        out.extend(row[..width].iter().map(|&x| if x != 0 { 0.0f32 } else { f32::NEG_INFINITY }));
    }
    Some(Tensor::from_vec(out, (b, h, l, width), &Device::Cpu))
}

/// A mask of `NarrowMasks` at the full width `s`, for a kernel that knows no other.
pub(crate) fn full_width(mask: &Tensor, s: usize) -> Option<candle_core::Result<Tensor>> {
    let (b, h, l, width) = mask.dims4().ok()?;
    if !NARROW_MASKS.with(|c| c.get()) || width == s || mask.dtype() != DType::F32 {
        return None;
    }
    let rest = Tensor::full(f32::NEG_INFINITY, (b, h, l, s - width), mask.device());
    Some(rest.and_then(|rest| Tensor::cat(&[mask, &rest], 3)))
}

pub fn routed() -> bool {
    true
}

/// What keys and values are kept in: `float32`, or `float16`, which holds the same number of tokens
/// in half the memory. Each number is widened to `float32` as it is loaded, which is exact, so a call
/// on `float16` answers the bits of the call on the same numbers in `float32` (issue #638).
trait Kept: Copy + Send + Sync + 'static {
    fn slice(storage: &Storage, start: usize) -> Option<&[Self]>;
    fn wide(self) -> f32;
    /// The first `N` numbers of `row`.
    fn lanes<const N: usize>(row: &[Self]) -> [f32; N];
    /// `rows` rows of `d` numbers, `stride` apart, in `float32`, and how far they are apart then.
    fn all<'a>(data: &'a [Self], rows: usize, d: usize, stride: usize, held: &'a mut Vec<f32>) -> (&'a [f32], usize);
    /// The query rows in the type of the keys, which they are multiplied with. `dims` and `q` as in `Query`.
    fn query<'a>(q: Operand<'a>, dims: [usize; 4], held: &'a mut Vec<Self>) -> Operand<'a, Self>;
    /// Whether `query_row` writes to `held`.
    const ROUNDS: bool;
    /// One row of `query`. `held` is as long as `row` where `ROUNDS`.
    fn query_row<'a>(row: &'a [f32], held: &'a mut [Self]) -> &'a [Self];
    const ZERO: Self;
    /// SAFETY: `at` must be valid for reading four numbers.
    #[cfg(target_arch = "aarch64")]
    unsafe fn load(at: *const Self) -> std::arch::aarch64::float32x4_t;
    /// The row, where the processor multiplies `float16` numbers into `float32` sums (FEAT_FHM).
    #[cfg(target_arch = "aarch64")]
    fn long(row: &[Self]) -> Option<&[f16]>;
}

impl Kept for f32 {
    fn slice(storage: &Storage, start: usize) -> Option<&[f32]> {
        f32_slice(storage, start)
    }
    #[inline(always)]
    fn wide(self) -> f32 {
        self
    }
    #[inline(always)]
    fn lanes<const N: usize>(row: &[f32]) -> [f32; N] {
        row[..N].try_into().unwrap()
    }
    fn all<'a>(data: &'a [f32], rows: usize, d: usize, stride: usize, _: &'a mut Vec<f32>) -> (&'a [f32], usize) {
        (&data[..(rows - 1) * stride + d], stride)
    }
    fn query<'a>(q: Operand<'a>, _: [usize; 4], _: &'a mut Vec<f32>) -> Operand<'a> {
        q
    }
    const ROUNDS: bool = false;
    fn query_row<'a>(row: &'a [f32], _: &'a mut [f32]) -> &'a [f32] {
        row
    }
    const ZERO: f32 = 0.0;
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load(at: *const f32) -> std::arch::aarch64::float32x4_t {
        std::arch::aarch64::vld1q_f32(at)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn long(_: &[f32]) -> Option<&[f16]> {
        None
    }
}

impl Kept for f16 {
    fn slice(storage: &Storage, start: usize) -> Option<&[f16]> {
        match storage {
            Storage::Cpu(CpuStorage::F16(data)) => data.get(start..),
            _ => None,
        }
    }
    #[inline(always)]
    fn wide(self) -> f32 {
        self.to_f32()
    }
    #[inline(always)]
    fn lanes<const N: usize>(row: &[f16]) -> [f32; N] {
        let mut wide = [0f32; N];
        row[..N].convert_to_f32_slice(&mut wide);
        wide
    }
    fn all<'a>(data: &'a [f16], rows: usize, d: usize, stride: usize, held: &'a mut Vec<f32>) -> (&'a [f32], usize) {
        held.resize(held.len().max(rows * d), 0.0);
        for (r, wide) in held[..rows * d].chunks_exact_mut(d).enumerate() {
            crate::reduced::widen_f16_slice(&data[r * stride..][..d], wide);
        }
        (&held[..rows * d], d)
    }
    /// Rounded as the keys were: a product of two `float16` numbers is exact in `float32`, so what multiplies
    /// them without widening them first (`long`) and what widens them answer the same bits.
    fn query<'a>(q: Operand<'a>, [b, h, l, d]: [usize; 4], held: &'a mut Vec<f16>) -> Operand<'a, f16> {
        held.resize(b * h * l * d, f16::ZERO);
        for (r, row) in held.chunks_exact_mut(d).enumerate() {
            let at = r / (h * l) * q.s0 + r / l % h * q.s1 + r % l * q.s2;
            crate::reduced::narrow_f16_within(&q.data[at..][..d], row);
        }
        Operand { data: held, s0: h * l * d, s1: l * d, s2: d }
    }
    const ROUNDS: bool = true;
    fn query_row<'a>(row: &'a [f32], held: &'a mut [f16]) -> &'a [f16] {
        crate::reduced::narrow_f16_within(row, held);
        held
    }
    const ZERO: f16 = f16::ZERO;
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load(at: *const f16) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(at.cast())))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn long(row: &[f16]) -> Option<&[f16]> {
        multiplies_float16().then_some(row)
    }
}

/// Whether the processor has `fmlal`: `float16` times `float16`, added to `float32`. Widening costs an
/// instruction for every four numbers, and where the clock is low (a phone after a minute of answers) that
/// costs more than reading half the bytes saves: 22.4 ms a token against 20.3 in `float32`, and 17.7 with `fmlal`
/// (Galaxy Z Flip4 at 883 and 1036 MHz, Qwen3-0.6B's shape, 2048 keys, 4 threads).
pub(crate) fn multiplies_float16() -> bool {
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("fhm");
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// A rank-4 operand read in place: `data[b * s0 + h * s1 + r * s2 + d]`.
struct Operand<'a, T = f32> {
    data: &'a [T],
    s0: usize,
    s1: usize,
    s2: usize,
}

/// The mask, read in place with a zero stride on every broadcast axis.
struct Mask<'a> {
    data: &'a [f32],
    s: [usize; 4],
}

struct Problem<'a, T> {
    heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    n_rep: usize,
    /// The query as given, for `blas_block`.
    #[cfg_attr(not(all(target_vendor = "apple", not(torch_c_no_accelerate))), allow(dead_code))]
    q_given: Operand<'a>,
    /// The query in the type of the keys, for all others.
    q: Operand<'a, T>,
    k: Operand<'a, T>,
    v: Operand<'a, T>,
    mask: Option<Mask<'a>>,
    /// `is_causal` without a mask: key `j` of query row `i` is masked when
    /// `j > i` (upstream's upper-left alignment, the rule the general path's
    /// `scale_and_causal_mask` applies), as the `-inf` entry a mask would add.
    causal: bool,
    /// `q_len >= PREFILL_ROWS`: units are row tiles, not rows.
    /// Rows of a tile, `TILE_ROWS` or 2; 0 for the rows one by one; `BLAS_ROWS`
    /// for `blas_block`.
    tile: usize,
    /// Rows of a unit, which one thread takes: `tile`, or a block of tiles.
    unit: usize,
    scale: f32,
    /// `rows * head_dim` floats, row `r` at `r * head_dim`.
    out: usize,
    /// `rows` floats.
    lse: usize,
}

/// Whether `try_attend` takes these operands: everything it asks of them, so a
/// caller that must not be declined later can ask first.
pub fn claims(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f64, is_causal: bool) -> bool {
    query_of(q).is_some_and(|q| mask_strides(q, k, v, mask, scale, is_causal).is_some())
}

/// `claims` for `attend_row`'s query of `heads` heads.
pub fn claims_row(heads: usize, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f64, is_causal: bool) -> bool {
    let d = k.dims().last().copied().unwrap_or(0);
    mask_strides(row_query(heads, d), k, v, mask, scale, is_causal).is_some()
}

/// The shape of a query, `(batch, heads, rows, head size)`, and its strides.
type Query = ([usize; 4], [usize; 4]);

fn query_of(q: &Tensor) -> Option<Query> {
    if q.dtype() != DType::F32 || !matches!(q.device(), Device::Cpu) {
        return None;
    }
    Some((q.dims().try_into().ok()?, q.layout().stride().try_into().ok()?))
}

/// One row for each of `heads` heads, one after another.
fn row_query(heads: usize, d: usize) -> Query {
    ([1, heads, 1, d], [heads * d, d, d, 1])
}

/// The checks of `try_attend`: `None` for operands it does not take, else the
/// mask's strides with zero on every broadcast axis (`None` without a mask).
fn mask_strides(
    (q_dims, qs): Query,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
) -> Option<Option<[usize; 4]>> {
    // `is_causal` with a mask is upstream's error case; the general path says
    // so. `is_causal` alone is claimed: the rule becomes the mask entry.
    if !ENABLED.load(Ordering::Relaxed) || !routed() || (is_causal && mask.is_some()) || !scale.is_finite() {
        return None;
    }
    let kept = k.dtype();
    if !matches!(kept, DType::F32 | DType::F16) {
        return None;
    }
    for (t, dtype) in [(k, kept), (v, kept)].into_iter().chain(mask.map(|m| (m, DType::F32))) {
        if t.dtype() != dtype || !matches!(t.device(), Device::Cpu) || t.rank() != 4 {
            return None;
        }
    }
    let [b, h, l, d] = q_dims;
    let (kb, hk, s, kd) = k.dims4().ok()?;
    let (vb, vhk, vs, vd) = v.dims4().ok()?;
    if b == 0 || h == 0 || l == 0 || d == 0 || s == 0 || hk == 0 {
        return None;
    }
    if kb != b || vb != b || vhk != hk || vs != s || kd != d || vd != d || h % hk != 0 {
        return None;
    }
    let (ks, vs_) = (k.layout().stride(), v.layout().stride());
    if qs[3] != 1 || ks[3] != 1 || vs_[3] != 1 {
        return None;
    }
    match mask {
        None => Some(None),
        Some(m) => {
            let dims = m.dims();
            let st = m.layout().stride();
            let full = [b, h, l, s];
            let mut strides = [0usize; 4];
            for axis in 0..4 {
                if dims[axis] == 1 && !(axis == 3 && s > 1 && NARROW_MASKS.with(|c| c.get())) {
                    strides[axis] = 0;
                } else if dims[axis] == full[axis] || (axis == 3 && dims[3] < s && NARROW_MASKS.with(|c| c.get())) {
                    strides[axis] = st[axis];
                } else {
                    return None;
                }
            }
            if dims[3] != 1 && strides[3] != 1 {
                return None;
            }
            Some(Some(strides))
        }
    }
}

/// The scaled dot-product attention of `q` against `k` and `v` through this
/// kernel, or `None` when the operands are not a shape or layout it claims,
/// in which case the caller continues to the general path exactly as before.
/// Every `None` is a fall-through, never an error.
pub fn try_attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
) -> Option<candle_core::Result<(Tensor, Tensor)>> {
    let query = query_of(q)?;
    let [b, h, l, d] = query.0;
    let (q_guard, q_layout) = q.storage_and_layout();
    let q_data = f32_slice(&q_guard, q_layout.start_offset())?;
    let mut out = vec![0f32; b * h * l * d];
    let mut lse = vec![0f32; b * h * l];
    // A batch keeps the promise that a sequence's rows are those of its own call.
    let blas = cfg!(all(target_vendor = "apple", not(torch_c_no_accelerate))) && b == 1 && l >= PROMPT_ROWS;
    attend_into(q_data, query, k, v, mask, scale, is_causal, blas, &mut out, &mut lse)?;
    Some(
        Tensor::from_vec(out, (b, h, l, d), &Device::Cpu)
            .and_then(|out| Tensor::from_vec(lse, (b, h, l), &Device::Cpu).map(|lse| (out, lse))),
    )
}

/// `try_attend` for one row of each head, `q` and `out` with the heads one after
/// another and `lse` with a float for each; `None` where that declines.
#[allow(clippy::too_many_arguments)]
pub fn attend_row(
    q: &[f32],
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    out: &mut [f32],
    lse: &mut [f32],
) -> Option<()> {
    let query = row_query(lse.len(), q.len() / lse.len().max(1));
    out.fill(0.0);
    lse.fill(0.0);
    attend_into(q, query, k, v, mask, scale, is_causal, false, out, lse)
}

/// The kernel behind both: `out` holds a row of the head size for each row of
/// the query and `lse` a float, all zero.
#[allow(clippy::too_many_arguments)]
fn attend_into(
    q_data: &[f32],
    query: Query,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    blas: bool,
    out: &mut [f32],
    lse: &mut [f32],
) -> Option<()> {
    match k.dtype() {
        DType::F16 => attend_kept::<f16>(q_data, query, k, v, mask, scale, is_causal, blas, out, lse),
        _ => attend_kept::<f32>(q_data, query, k, v, mask, scale, is_causal, blas, out, lse),
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_kept<T: Kept>(
    q_data: &[f32],
    query: Query,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
    is_causal: bool,
    blas: bool,
    out: &mut [f32],
    lse: &mut [f32],
) -> Option<()> {
    let mask_strides = mask_strides(query, k, v, mask, scale, is_causal)?;
    let ([b, h, l, d], qs) = query;
    let (_, hk, mut s, _) = k.dims4().ok()?;
    let mask_width = mask.map_or(s, |m| m.dims()[3]);
    let (ks, vs_) = (k.layout().stride(), v.layout().stride());

    // The storage read guards live in this frame until the kernel has run;
    // the slices borrow them and are read only.
    let (k_guard, k_layout) = k.storage_and_layout();
    let (v_guard, v_layout) = v.storage_and_layout();
    let mask_held = mask.map(|m| m.storage_and_layout());
    let k_data = T::slice(&k_guard, k_layout.start_offset())?;
    let v_data = T::slice(&v_guard, v_layout.start_offset())?;
    let mask_data = match &mask_held {
        None => None,
        Some((guard, layout)) => Some(f32_slice(guard, layout.start_offset())?),
    };
    // Every element a row reads must exist. candle's layouts are in bounds by
    // construction; this check is what makes the reads below safe code.
    let extent = |len: usize, st: &[usize], dims: [usize; 4]| -> bool {
        len >= (dims[0] - 1) * st[0] + (dims[1] - 1) * st[1] + (dims[2] - 1) * st[2] + dims[3]
    };
    if out.len() != b * h * l * d
        || lse.len() != b * h * l
        || !extent(q_data.len(), &qs, [b, h, l, d])
        || !extent(k_data.len(), ks, [b, hk, s, d])
        || !extent(v_data.len(), vs_, [b, hk, s, d])
    {
        return None;
    }
    let mask = match (mask_data, mask_strides) {
        (Some(data), Some(st)) => {
            // A narrow mask's missing columns are masked for every row: those keys
            // are not read, as with `mask_extent`.
            if st[3] != 0 {
                s = s.min(mask_width);
            }
            let need = (b - 1) * st[0] + (h - 1) * st[1] + (l - 1) * st[2] + (s - 1) * st[3] + 1;
            if data.len() < need {
                return None;
            }
            Some(Mask { data, s: st })
        }
        _ => None,
    };
    let s = match &mask {
        Some(m) => mask_extent(m, [b, h, l, s]),
        None => s,
    };
    // Nor are the keys that a sliding window has left behind in every row.
    let lead = mask.as_ref().map_or(0, |m| mask_lead(m, [b, h, l, s]));
    let (k_data, v_data) = (&k_data[lead * ks[2]..], &v_data[lead * vs_[2]..]);
    let mask = mask.map(|m| Mask { data: &m.data[lead * m.s[3]..], s: m.s });
    let s = s - lead;

    let rows = b * h * l;
    let madds = rows.saturating_mul(s).saturating_mul(d).saturating_mul(2);
    let pool = candle_core::utils::barrier_pool();
    let participants = pool.n_workers() + 1;
    let split_from = THREAD_MADDS.load(Ordering::Relaxed);
    // Inside a decoder layer the workers are awake (`host_rows::Hot`).
    let split_from = if crate::host_rows::hot() { split_from.min(HOT_THREAD_MADDS) } else { split_from };
    let split = participants > 1 && rows >= 2 && madds >= split_from;
    // Grouped-query decode: query heads that read one key/value head share a
    // tile, so each cache row is loaded once for all of them; every row keeps
    // its own arithmetic. A split call needs a tile for each thread, or for three
    // of four: a thread without one costs less than reading the cache twice
    // (SmolLM2, 3 groups of 2048 keys on an M1: 89 microseconds on 3 threads, 124
    // in pairs of rows on 4). Where the groups are fewer it takes pairs of rows,
    // and else the rows one by one.
    let tiles_of = |tile: usize| b * hk * (h / hk * l).div_ceil(tile);
    // BLAS takes the distance between two rows, which is at least their length.
    let tile = if blas && l >= BLAS_ROWS && [qs[2], ks[2], vs_[2]].iter().all(|&row| row >= d) {
        BLAS_ROWS
    } else if l >= PREFILL_ROWS {
        TILE_ROWS
    } else if h == hk || !group_tiles() {
        0
    } else {
        [TILE_ROWS, 2].into_iter().find(|&tile| !split || 4 * tiles_of(tile) >= 3 * participants).unwrap_or(0)
    };
    // A long prompt's tiles in blocks, as large as leaves every thread four or more. A row's bits do
    // not depend on it.
    let unit = if tile == TILE_ROWS && l >= PREFILL_ROWS {
        [64, 32, 16, 8].into_iter().filter(|&unit| unit <= block_rows()).find(|&unit| tiles_of(unit) >= 4 * participants).unwrap_or(tile)
    } else {
        tile
    };
    let given = || Operand { data: q_data, s0: qs[0], s1: qs[1], s2: qs[2] };
    let mut held = Vec::new();
    // `blas_block` does not look at it, and `block` makes its own rows: on every thread, and in the first cache.
    let q = if tile > 0 { Operand { data: &[][..], s0: 0, s1: 0, s2: 0 } } else { T::query(given(), [b, h, l, d], &mut held) };
    let problem = Problem {
        heads: h,
        q_len: l,
        kv_len: s,
        head_dim: d,
        n_rep: h / hk,
        q_given: given(),
        q,
        k: Operand { data: k_data, s0: ks[0], s1: ks[1], s2: ks[2] },
        v: Operand { data: v_data, s0: vs_[0], s1: vs_[1], s2: vs_[2] },
        mask,
        causal: is_causal,
        tile,
        unit,
        scale: scale as f32,
        out: out.as_mut_ptr() as usize,
        lse: lse.as_mut_ptr() as usize,
    };

    CALLS.fetch_add(1, Ordering::Relaxed);
    // The work is split in units: one row each on the decode path, one tile
    // of rows of one (batch, key/value head) else. The threads take them as
    // they get to them: tiles differ in cost (`tile_extent`), cores in speed.
    let units = match tile {
        0 => rows,
        BLAS_ROWS => b * h * l.div_ceil(BLAS_ROWS),
        _ => tiles_of(unit),
    };
    if split && units >= 2 {
        THREADED_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY of the writes inside: a range of units owns its rows of `out`
        // and `lse` and no other thread writes them; both buffers outlive
        // `for_units`, which joins every worker before it returns; nothing
        // reads them until then.
        crate::host_rows::for_units(units, |start, end| dispatch(&problem, start, end));
    } else {
        dispatch(&problem, 0, units);
    }
    if tile == BLAS_ROWS {
        BLAS_CALLS.fetch_add(1, Ordering::Relaxed);
    } else if tile > 0 {
        PREFILL_TILES.fetch_add(tiles_of(tile) as u64, Ordering::Relaxed);
        if unit > tile {
            PREFILL_BLOCKS.fetch_add(units as u64, Ordering::Relaxed);
        }
    }
    Some(())
}

/// The `float32` CPU storage from `start`, or `None` for any other storage.
/// The keys a call has to read: `1 + ` the last key column whose additive
/// mask is not `-inf` in some row, or all `s` when every entry is `-inf` (that
/// row's answer stays the one the full pass gives). Keys past it are skipped
/// (issue #505): a static cache masks its unfilled tail, and each of those
/// keys adds `exp(-inf) = 0` to the sum and `0 * v` to the output, so with a
/// finite cache the result is bit-identical. A NaN or infinity stored in a
/// skipped key or value row is not read, as `is_causal` does not read the keys
/// past the diagonal. docs/perf/SDPA_DECODE.md §2.1.
fn mask_extent(m: &Mask<'_>, [b, h, l, s]: [usize; 4]) -> usize {
    if m.s[3] == 0 {
        return s;
    }
    let span = |n: usize, st: usize| if st == 0 { 1 } else { n };
    let mut keep = 0;
    for bi in 0..span(b, m.s[0]) {
        for hi in 0..span(h, m.s[1]) {
            for i in 0..span(l, m.s[2]) {
                let row = bi * m.s[0] + hi * m.s[1] + i * m.s[2];
                let mut j = s;
                while j > keep && m.data[row + (j - 1) * m.s[3]] == f32::NEG_INFINITY {
                    j -= 1;
                }
                keep = keep.max(j);
                if keep == s {
                    return s;
                }
            }
        }
    }
    if keep == 0 { s } else { keep }
}

/// The keys in front of the first one that some row does not mask: what a sliding
/// window has left behind. Not read, for the reason `mask_extent` gives. 0 when
/// a row masks every key: its answer stays the one the full pass gives.
fn mask_lead(m: &Mask<'_>, [b, h, l, s]: [usize; 4]) -> usize {
    if m.s[3] == 0 {
        return 0;
    }
    let span = |n: usize, st: usize| if st == 0 { 1 } else { n };
    let mut lead = s;
    for bi in 0..span(b, m.s[0]) {
        for hi in 0..span(h, m.s[1]) {
            for i in 0..span(l, m.s[2]) {
                let row = bi * m.s[0] + hi * m.s[1] + i * m.s[2];
                let open = |j: &usize| m.data[row + j * m.s[3]] != f32::NEG_INFINITY;
                match (0..lead).find(open) {
                    Some(j) => lead = j,
                    None if (lead..s).any(|j| open(&j)) => {}
                    None => return 0,
                }
                if lead == 0 {
                    return 0;
                }
            }
        }
    }
    lead
}

fn f32_slice(storage: &Storage, start: usize) -> Option<&[f32]> {
    match storage {
        Storage::Cpu(CpuStorage::F32(data)) => data.get(start..),
        _ => None,
    }
}

/// Which body this machine runs, for the counters.
fn simd_name() -> &'static str {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return "avx2+fma";
        }
        return "x86 baseline (separate multiply and add)";
    }
    #[cfg(target_arch = "aarch64")]
    {
        "neon+fma"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    {
        "portable (separate multiply and add)"
    }
}

/// Rows `row_start..row_end` through the body the CPU has.
fn dispatch<T: Kept>(p: &Problem<'_, T>, row_start: usize, row_end: usize) {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: both features were just detected on this CPU.
            unsafe { rows_avx2_fma(p, row_start, row_end) };
        } else {
            units::<false, T>(p, row_start, row_end);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        units::<true, T>(p, row_start, row_end);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    {
        units::<false, T>(p, row_start, row_end);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2_fma<T: Kept>(p: &Problem<'_, T>, row_start: usize, row_end: usize) {
    units::<true, T>(p, row_start, row_end)
}

/// One step of the stated arithmetic: fused where `FMA`, else a multiply
/// rounded once and an add rounded once.
#[inline(always)]
fn madd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `q . k` over the head dimension: `LANES` partial sums, product `t` into
/// sum `t mod LANES`, added in lane order.
#[inline(always)]
fn dot<const FMA: bool, T: Kept>(q: &[T], k: &[T]) -> f32 {
    let n = q.len();
    let full = n / LANES * LANES;
    let mut acc = [0f32; LANES];
    let mut t = 0;
    while t < full {
        let a: [f32; LANES] = T::lanes(&q[t..]);
        let r: [f32; LANES] = T::lanes(&k[t..]);
        for l in 0..LANES {
            acc[l] = madd::<FMA>(a[l], r[l], acc[l]);
        }
        t += LANES;
    }
    for (l, t) in (full..n).enumerate() {
        acc[l] = madd::<FMA>(q[t].wide(), k[t].wide(), acc[l]);
    }
    let mut s = acc[0];
    for l in 1..LANES {
        s += acc[l];
    }
    s
}

/// Units `start..end`: rows, or row tiles on the prefill path.
#[inline(always)]
fn units<const FMA: bool, T: Kept>(p: &Problem<'_, T>, start: usize, end: usize) {
    #[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
    if p.tile == BLAS_ROWS {
        return (start..end).for_each(|u| blas_block(p, u));
    }
    if p.tile > 0 {
        tiles::<FMA, T>(p, start, end)
    } else {
        rows::<FMA, T>(p, start, end)
    }
}

/// `mask_extent` for the rows of one tile: the keys past every row's last
/// unmasked one are not read (issue #572). Under a causal mask that is about
/// half of a prompt's keys. The same terms are left out as there, each `0` or
/// `0 * v`, so with a finite cache the answer keeps its bits, and a NaN or
/// infinity in a key this row must not see no longer reaches it. All `s` keys
/// for a row that masks every one.
#[inline(always)]
fn tile_extent<T: Kept>(p: &Problem<'_, T>, bi: usize, s: usize, rows: impl Iterator<Item = (usize, usize)>) -> usize {
    let mut keep = 0;
    for (hi, i) in rows {
        let row = match &p.mask {
            Some(m) if m.s[3] == 1 => {
                let base = bi * m.s[0] + hi * m.s[1] + i * m.s[2];
                let row = &m.data[base..base + s];
                row.iter().rposition(|&e| e != f32::NEG_INFINITY).map_or(s, |j| j + 1)
            }
            None if p.causal => s.min(i + 1),
            _ => s,
        };
        keep = keep.max(row);
    }
    keep
}

/// Units `start..end` of `p.unit` rows, each a tile or a block of tiles. The rows of one
/// `(batch, key/value head)` are the `n_rep * q_len` rows of its query heads, numbered
/// `g = r * q_len + i` for query head `kh * n_rep + r` and row `i` (contiguous in `out`);
/// unit `u` is rows `g0..g0 + n` of group `u / per_group`, `g0 = (u % per_group) * p.unit`.
/// With `n_rep == 1` that is rows `i0..i0 + n` of one head.
#[inline(always)]
fn tiles<const FMA: bool, T: Kept>(p: &Problem<'_, T>, start: usize, end: usize) {
    thread_local! {
        static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let group = p.n_rep * p.q_len;
    let per_group = group.div_ceil(p.unit);
    SCORES.with(|held| {
        let mut scores = held.borrow_mut();
        if scores.len() < p.unit * p.kv_len {
            scores.resize(p.unit * p.kv_len, 0.0);
        }
        let mut held = vec![T::ZERO; if T::ROUNDS { p.unit * p.head_dim } else { 0 }];
        for u in start..end {
            let g0 = (u % per_group) * p.unit;
            block::<FMA, T>(p, u / per_group, g0, p.unit.min(group - g0), &mut scores, &mut held);
        }
    })
}

/// Where a tile's rows are: `n` rows from `g0` of group `bk`, and the keys they read.
#[derive(Clone, Copy)]
struct Tile {
    bk: usize,
    g0: usize,
    n: usize,
    s: usize,
}

impl Tile {
    /// (query head, row) of the tile's row `t`; past the last one, the last one.
    #[inline(always)]
    fn at<T: Kept>(&self, p: &Problem<'_, T>, t: usize) -> (usize, usize) {
        let g = self.g0 + t.min(self.n - 1);
        (self.bk % (p.heads / p.n_rep) * p.n_rep + g / p.q_len, g % p.q_len)
    }

    /// (batch, key/value head).
    #[inline(always)]
    fn head<T: Kept>(&self, p: &Problem<'_, T>) -> (usize, usize) {
        let kv_heads = p.heads / p.n_rep;
        (self.bk / kv_heads, self.bk % kv_heads)
    }
}

/// `$call` with the constant `N` the smallest width that holds `$n` rows.
macro_rules! by_rows {
    ($n:expr, $f:ident::<$fma:ident>($($arg:expr),*)) => {
        match $n {
            1 => $f::<$fma, 1, _>($($arg),*),
            2 => $f::<$fma, 2, _>($($arg),*),
            3 => $f::<$fma, 3, _>($($arg),*),
            _ => $f::<$fma, TILE_ROWS, _>($($arg),*),
        }
    };
}

/// The rows `g0..g0 + n` of group `bk` in tiles of `p.tile`, their scores in rows of
/// `p.kv_len` floats.
///
/// All tiles go over one part of the keys, which stays in the first cache, before any goes on to
/// the next, and over the values likewise: tile by tile, a long prompt reads all its keys and
/// values again for every four rows (issue #663). Each row's scores, maximum, weights, sum, output
/// and logsumexp are formed by exactly the operations `rows` performs for that row, in the same
/// order; which rows go together decides when, not what.
#[inline(always)]
fn block<const FMA: bool, T: Kept>(p: &Problem<'_, T>, bk: usize, g0: usize, n: usize, scores: &mut [f32], mut held: &mut [T]) {
    let width = p.kv_len;
    let d = p.head_dim;
    let all = Tile { bk, g0, n, s: 0 };
    let bi = all.head(p).0;
    let mut q: [&[T]; BLOCK_ROWS] = [&[]; BLOCK_ROWS];
    for (t, row) in q[..n].iter_mut().enumerate() {
        let (hi, i) = all.at(p, t);
        let here;
        (here, held) = held.split_at_mut(if T::ROUNDS { d } else { 0 });
        *row = T::query_row(&p.q_given.data[bi * p.q_given.s0 + hi * p.q_given.s1 + i * p.q_given.s2..][..d], here);
    }
    let mut tiles = [(Tile { bk, g0, n: 0, s: 0 }, [0f32; TILE_ROWS], [0f32; TILE_ROWS]); BLOCK_ROWS / 2];
    let count = n.div_ceil(p.tile);
    let mut longest = 0;
    for (c, (tile, ..)) in tiles[..count].iter_mut().enumerate() {
        *tile = Tile { bk, g0: g0 + c * p.tile, n: p.tile.min(n - c * p.tile), s: 0 };
        tile.s = tile_extent(p, tile.head(p).0, width, (0..tile.n).map(|t| tile.at(p, t)));
        longest = longest.max(tile.s);
    }
    // Both a multiple of four keys, which `dot_keys_neon` takes at a time.
    let part = (VALUE_BLOCK / p.head_dim).next_multiple_of(4);

    // 1. the dot products.
    for j0 in (0..longest).step_by(part) {
        for (c, (tile, ..)) in tiles[..count].iter().enumerate() {
            let keys = j0..tile.s.min(j0 + part);
            if !keys.is_empty() {
                by_rows!(tile.n, tile_scores::<FMA>(p, tile, &q[c * p.tile..n], keys, &mut scores[c * p.tile * width..]));
            }
        }
    }
    // 2. the weights.
    for (c, (tile, max, sum)) in tiles[..count].iter_mut().enumerate() {
        by_rows!(tile.n, tile_weights::<FMA>(p, tile, &mut scores[c * p.tile * width..], max, sum));
    }
    // 3. the weighted sums.
    for j0 in (0..longest).step_by(part) {
        for (c, (tile, ..)) in tiles[..count].iter().enumerate() {
            let keys = j0..tile.s.min(j0 + part);
            if !keys.is_empty() {
                by_rows!(tile.n, tile_sums::<FMA>(p, tile, keys, &scores[c * p.tile * width..]));
            }
        }
    }
    for (tile, max, sum) in &tiles[..count] {
        let (bi, kh) = tile.head(p);
        let r0 = (bi * p.heads + kh * p.n_rep) * p.q_len + tile.g0;
        for t in 0..tile.n {
            // SAFETY: row `r0 + t` belongs to this unit, which only this call writes.
            unsafe { *(p.lse as *mut f32).add(r0 + t) = sum[t].ln() + max[t] };
        }
    }
}

/// The dot products of a tile's rows with `keys`, from a multiple of four on: every row against
/// four or two key rows at a time.
#[inline(always)]
fn tile_scores<const FMA: bool, const N: usize, T: Kept>(p: &Problem<'_, T>, tile: &Tile, q: &[&[T]], keys: std::ops::Range<usize>, scores: &mut [f32]) {
    let (width, d, n) = (p.kv_len, p.head_dim, tile.n);
    let (bi, kh) = tile.head(p);
    let k_base = bi * p.k.s0 + kh * p.k.s1;
    let q_rows: [&[T]; N] = std::array::from_fn(|t| q[t.min(n - 1)]);
    let std::ops::Range { start: mut j, end } = keys;
    #[cfg(target_arch = "aarch64")]
    if d % LANES == 0 {
        j = dot_keys_neon(&q_rows, &p.k, k_base, j..end, width, n, scores);
    }
    while j + 1 < end {
        let k0 = &p.k.data[k_base + j * p.k.s2..][..d];
        let k1 = &p.k.data[k_base + (j + 1) * p.k.s2..][..d];
        let (d0, d1) = dot_tile2::<FMA, N, T>(&q_rows, k0, k1);
        for t in 0..n {
            scores[t * width + j] = d0[t];
            scores[t * width + j + 1] = d1[t];
        }
        j += 2;
    }
    if j < end {
        let dots = dot_tile::<FMA, N, T>(&q_rows, &p.k.data[k_base + j * p.k.s2..][..d]);
        for t in 0..n {
            scores[t * width + j] = dots[t];
        }
    }
}

/// From the dot products of a tile's rows to their weights: per row in key order `* scale + 0.0`,
/// the mask entry or the causal `-inf`, and the maximum (NaN if any score is NaN); `exp(score -
/// max)`, four lanes at a time where the target has NEON (the lanes answer `exp_s`'s bits); each
/// row's sum in key order, the rows' chains interleaved; and each weight over it.
#[inline(always)]
fn tile_weights<const FMA: bool, const N: usize, T: Kept>(
    p: &Problem<'_, T>,
    tile: &Tile,
    scores: &mut [f32],
    max: &mut [f32; TILE_ROWS],
    sum: &mut [f32; TILE_ROWS],
) {
    let (width, s, n) = (p.kv_len, tile.s, tile.n);
    let bi = tile.head(p).0;
    for t in 0..n {
        let (hi, i) = tile.at(p, t);
        let row = &mut scores[t * width..][..s];
        for w in row.iter_mut() {
            *w = *w * p.scale + 0.0;
        }
        if let Some(m) = &p.mask {
            let base = bi * m.s[0] + hi * m.s[1] + i * m.s[2];
            if m.s[3] == 1 {
                for (w, &e) in row.iter_mut().zip(&m.data[base..base + s]) {
                    *w += e;
                }
            } else {
                let e = m.data[base];
                for w in row.iter_mut() {
                    *w += e;
                }
            }
        } else if p.causal {
            for w in row[(i + 1).min(s)..].iter_mut() {
                *w += f32::NEG_INFINITY;
            }
        }
        max[t] = row_max(row);
        if max[t] == f32::NEG_INFINITY {
            no_key(row, &mut max[t]);
            continue;
        }
        exp_shifted(row, max[t]);
    }
    let mut total = [0f32; N];
    for j in 0..s {
        for t in 0..n {
            total[t] += scores[t * width + j];
        }
    }
    for t in 0..n {
        sum[t] = of_weights(total[t]);
        for w in scores[t * width..][..s].iter_mut() {
            *w /= sum[t];
        }
    }
}

/// The terms of `keys` added to a tile's outputs, in column chunks of `CHUNK` held in registers:
/// each element is `sum over j in key order of p[j] * v[j][e]`, one fused multiply-add per term,
/// from the zeros `out` was made with.
#[inline(always)]
fn tile_sums<const FMA: bool, const N: usize, T: Kept>(p: &Problem<'_, T>, tile: &Tile, keys: std::ops::Range<usize>, scores: &[f32]) {
    let (width, d, n) = (p.kv_len, p.head_dim, tile.n);
    let (bi, kh) = tile.head(p);
    let v_base = bi * p.v.s0 + kh * p.v.s1;
    let r0 = (bi * p.heads + kh * p.n_rep) * p.q_len + tile.g0;
    // SAFETY: rows `r0 .. r0 + n` of `out` belong to this unit, which only this
    // call writes (see `try_attend`).
    let out_rows = unsafe { std::slice::from_raw_parts_mut((p.out as *mut f32).add(r0 * d), n * d) };
    let p_rows: [&[f32]; N] = std::array::from_fn(|t| &scores[t.min(n - 1) * width..][..tile.s]);
    let mut e0 = 0;
    while e0 < d {
        let w = CHUNK.min(d - e0);
        let mut acc = [[0f32; CHUNK]; N];
        for t in 0..n {
            acc[t][..w].copy_from_slice(&out_rows[t * d + e0..][..w]);
        }
        #[cfg(target_arch = "aarch64")]
        let neon = w == CHUNK;
        #[cfg(not(target_arch = "aarch64"))]
        let neon = false;
        if neon {
            #[cfg(target_arch = "aarch64")]
            chunk_neon(&mut acc, p_rows, &p.v, v_base, e0, keys.clone());
        } else if w == CHUNK {
            for j in keys.clone() {
                let v: [f32; CHUNK] = T::lanes(&p.v.data[v_base + j * p.v.s2 + e0..]);
                for t in 0..N {
                    let pj = p_rows[t][j];
                    for e in 0..CHUNK {
                        acc[t][e] = madd::<FMA>(pj, v[e], acc[t][e]);
                    }
                }
            }
        } else {
            for j in keys.clone() {
                let v = &p.v.data[v_base + j * p.v.s2 + e0..][..w];
                for t in 0..n {
                    let pj = p_rows[t][j];
                    for e in 0..w {
                        acc[t][e] = madd::<FMA>(pj, v[e].wide(), acc[t][e]);
                    }
                }
            }
        }
        for t in 0..n {
            out_rows[t * d + e0..][..w].copy_from_slice(&acc[t][..w]);
        }
        e0 += w;
    }
}

/// Block `u` of a prompt: up to `BLAS_ROWS` query rows of one head, the scores
/// and the weighted sums each one product of Accelerate's, which has the chip's
/// matrix unit. What `tile` computes, but the products and the sum of the
/// weights are added in another order, so a row is near its one-row call and
/// not equal to it. Its bits depend on the shapes only, not on the threads.
#[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
fn blas_block<T: Kept>(p: &Problem<'_, T>, u: usize) {
    extern "C" {
        // The BLAS symbol, by reference and by columns, as in `product::multiply_tiles`.
        fn sgemm_(
            transa: *const u8, transb: *const u8, m: *const i32, n: *const i32, k: *const i32, alpha: *const f32,
            a: *const f32, lda: *const i32, b: *const f32, ldb: *const i32, beta: *const f32, c: *mut f32, ldc: *const i32,
        );
    }
    thread_local! {
        static SCORES: std::cell::RefCell<[Vec<f32>; 3]> = const { std::cell::RefCell::new([Vec::new(), Vec::new(), Vec::new()]) };
    }
    let (l, d) = (p.q_len, p.head_dim);
    let per_head = l.div_ceil(BLAS_ROWS);
    let (head, i0) = (u / per_head, u % per_head * BLAS_ROWS);
    let (bi, hi) = (head / p.heads, head % p.heads);
    let kh = hi / p.n_rep;
    let n = BLAS_ROWS.min(l - i0);
    let s = tile_extent(p, bi, p.kv_len, (i0..i0 + n).map(|i| (hi, i)));
    // The slices check that what the products read is there.
    let q = &p.q_given.data[bi * p.q_given.s0 + hi * p.q_given.s1 + i0 * p.q_given.s2..][..(n - 1) * p.q_given.s2 + d];
    let r0 = head * l + i0;
    // SAFETY: rows `r0 .. r0 + n` of `out` and `lse` belong to block `u`, which only
    // this call writes, and both outlive it (see `attend_into`).
    let (out, lse) = unsafe {
        (
            std::slice::from_raw_parts_mut((p.out as *mut f32).add(r0 * d), n * d),
            std::slice::from_raw_parts_mut((p.lse as *mut f32).add(r0), n),
        )
    };
    let int = |x: usize| x as i32;
    SCORES.with_borrow_mut(|[scores, wide_k, wide_v]| {
        // Accelerate multiplies `float32` only.
        let (k, k_row) = T::all(&p.k.data[bi * p.k.s0 + kh * p.k.s1..], s, d, p.k.s2, wide_k);
        let (v, v_row) = T::all(&p.v.data[bi * p.v.s0 + kh * p.v.s1..], s, d, p.v.s2, wide_v);
        scores.resize(scores.len().max(n * s), 0.0);
        let scores = &mut scores[..n * s];
        // SAFETY: by columns, the keys are `d x s`, the queries `d x n` and the
        // scores `s x n`, all inside their slices.
        unsafe {
            sgemm_(
                &b'T', &b'N', &int(s), &int(n), &int(d), &p.scale,
                k.as_ptr(), &int(k_row), q.as_ptr(), &int(p.q_given.s2),
                &0f32, scores.as_mut_ptr(), &int(s),
            );
        }
        for (t, row) in scores.chunks_exact_mut(s).enumerate() {
            let i = i0 + t;
            if let Some(m) = &p.mask {
                let base = bi * m.s[0] + hi * m.s[1] + i * m.s[2];
                if m.s[3] == 1 {
                    for (w, &e) in row.iter_mut().zip(&m.data[base..base + s]) {
                        *w += e;
                    }
                } else {
                    let e = m.data[base];
                    row.iter_mut().for_each(|w| *w += e);
                }
            } else if p.causal {
                row[(i + 1).min(s)..].fill(f32::NEG_INFINITY);
            }
            let mut max = row_max(row);
            if max == f32::NEG_INFINITY {
                no_key(row, &mut max);
            } else {
                exp_shifted(row, max);
            }
            let mut sums = [0f32; 2 * LANES];
            let parts = row.chunks_exact(sums.len());
            let rest: f32 = parts.remainder().iter().sum();
            for part in parts {
                for (sum, w) in sums.iter_mut().zip(part) {
                    *sum += w;
                }
            }
            let sum = of_weights(sums.iter().sum::<f32>() + rest);
            row.iter_mut().for_each(|w| *w /= sum);
            lse[t] = sum.ln() + max;
        }
        // SAFETY: the values are `d x s`, the weights `s x n` and the output
        // `d x n`, all inside their slices.
        unsafe {
            sgemm_(
                &b'N', &b'N', &int(d), &int(n), &int(s), &1f32,
                v.as_ptr(), &int(v_row), scores.as_ptr(), &int(s),
                &0f32, out.as_mut_ptr(), &int(d),
            );
        }
    });
}

/// A row whose mask hides every key, from its scores and their maximum, which are
/// all `-inf`: no weight, so the row answers zeros and a logsumexp of zero, as
/// upstream's (issue #729). `exp(-inf - -inf)` is NaN. Padding on the left of a
/// batch makes such rows, and their NaN reaches the whole sequence through the
/// next layer's keys.
#[cold]
#[inline(never)]
fn no_key(row: &mut [f32], max: &mut f32) {
    row.fill(0.0);
    *max = 0.0;
}

/// What a row's weights are divided by: their sum, which is one at least unless
/// `no_key` cleared them.
#[inline(always)]
fn of_weights(sum: f32) -> f32 {
    if sum == 0.0 { 1.0 } else { sum }
}

/// The largest value, or NaN if any is.
#[inline(always)]
fn row_max(row: &[f32]) -> f32 {
    let mut max = f32::NEG_INFINITY;
    let mut nan = false;
    let mut rest = row;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let fours = row.chunks_exact(4);
        rest = fours.remainder();
        // SAFETY: each load reads the four floats of its chunk.
        unsafe {
            let mut top = vdupq_n_f32(max);
            let mut same = vdupq_n_u32(u32::MAX);
            for four in fours {
                let x = vld1q_f32(four.as_ptr());
                same = vandq_u32(same, vceqq_f32(x, x));
                top = vmaxnmq_f32(top, x);
            }
            max = vmaxnmvq_f32(top);
            nan = vminvq_u32(same) == 0;
        }
    }
    for &w in rest {
        nan |= w.is_nan();
        max = if w > max { w } else { max };
    }
    if nan { f32::NAN } else { max }
}

/// The dot products of a tile's first `n` rows with `keys`, four at a time, into
/// `scores[t * width + j]`; gives back the first key that is left. Each is `dot`'s result: the `LANES` partial sums of four products are
/// turned round, so that one vector addition adds the next lane to all four.
/// The head dimension is a multiple of `LANES`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_keys_neon<const N: usize, T: Kept>(q: &[&[T]; N], k: &Operand<'_, T>, base: usize, keys: std::ops::Range<usize>, width: usize, n: usize, scores: &mut [f32]) -> usize {
    let end = keys.start + keys.len() / 4 * 4;
    let d = q[0].len();
    for j in (keys.start..end).step_by(4) {
        let rows: [&[T]; 4] = std::array::from_fn(|c| &k.data[base + (j + c) * k.s2..][..d]);
        let mut t = 0;
        while t < n {
            // As many query rows as the registers hold sums of.
            let m = if n - t == 4 { 2 } else { n - t };
            match m {
                1 => dot_4keys::<1, T>([q[t]], &rows, |r, x| scores[(t + r) * width + j..][..4].copy_from_slice(&x)),
                2 => dot_4keys::<2, T>([q[t], q[t + 1]], &rows, |r, x| scores[(t + r) * width + j..][..4].copy_from_slice(&x)),
                _ => dot_4keys::<3, T>([q[t], q[t + 1], q[t + 2]], &rows, |r, x| scores[(t + r) * width + j..][..4].copy_from_slice(&x)),
            }
            t += m;
        }
    }
    end
}

/// Four key rows with each of `M` query rows, all of one length, a multiple of
/// `LANES`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_4keys<const M: usize, T: Kept>(q: [&[T]; M], k: &[&[T]; 4], mut put: impl FnMut(usize, [f32; 4])) {
    use std::arch::aarch64::*;
    let d = k[0].len();
    assert!(d % LANES == 0 && k.iter().all(|row| row.len() == d) && q.iter().all(|row| row.len() == d));
    // SAFETY: every load reads `at..at + 4` with `at + 4 <= d`, or `t..t + 8` with `t + 8 <= d`. The processor has
    // `fmlal` where `long` gives a row, which it does for each or for none.
    unsafe {
        let mut acc = [[[vdupq_n_f32(0.0); 4]; 2]; M];
        if let (Some(_), true) = (T::long(k[0]), d > 0) {
            let long = |row: &[T]| T::long(row).unwrap_unchecked().as_ptr();
            let (q, k) = (q.map(long), k.map(long));
            for t in (0..d).step_by(LANES) {
                for c in 0..4 {
                    let key = vld1q_u16(k[c].add(t).cast());
                    for r in 0..M {
                        let x = vld1q_u16(q[r].add(t).cast());
                        let [low, high] = &mut acc[r];
                        std::arch::asm!(
                            ".arch_extension fp16fml",
                            "fmlal {low:v}.4s, {x:v}.4h, {key:v}.4h",
                            "fmlal2 {high:v}.4s, {x:v}.4h, {key:v}.4h",
                            low = inout(vreg) low[c], high = inout(vreg) high[c], x = in(vreg) x, key = in(vreg) key,
                            options(pure, nomem, nostack, preserves_flags),
                        );
                    }
                }
            }
        } else {
            for t in (0..d).step_by(LANES) {
                for half in 0..2 {
                    let at = t + 4 * half;
                    let keys: [float32x4_t; 4] = std::array::from_fn(|c| T::load(k[c].as_ptr().add(at)));
                    for r in 0..M {
                        let x = T::load(q[r].as_ptr().add(at));
                        for c in 0..4 {
                            acc[r][half][c] = vfmaq_f32(acc[r][half][c], x, keys[c]);
                        }
                    }
                }
            }
        }
        for (r, halves) in acc.iter().enumerate() {
            let [a, b] = halves.map(|h| turned(h));
            let mut sum = a[0];
            for lane in [a[1], a[2], a[3], b[0], b[1], b[2], b[3]] {
                sum = vaddq_f32(sum, lane);
            }
            let mut x = [0f32; 4];
            vst1q_f32(x.as_mut_ptr(), sum);
            put(r, x);
        }
    }
}

/// Lane `l` of each of the four, together in vector `l`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn turned(v: [std::arch::aarch64::float32x4_t; 4]) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let (a, b) = (vtrnq_f32(v[0], v[1]), vtrnq_f32(v[2], v[3]));
    let low = |x, y| vcombine_f32(vget_low_f32(x), vget_low_f32(y));
    let high = |x, y| vcombine_f32(vget_high_f32(x), vget_high_f32(y));
    [low(a.0, b.0), low(a.1, b.1), high(a.0, b.0), high(a.1, b.1)]
}

/// `dot` of each of `N` query rows with one key row, each in exactly
/// `dot`'s order; the rows' chains are independent, so they overlap.
#[inline(always)]
fn dot_tile<const FMA: bool, const N: usize, T: Kept>(q: &[&[T]; N], k: &[T]) -> [f32; N] {
    #[cfg(target_arch = "aarch64")]
    {
        // NEON's `vfmaq_f32` is the same fused multiply-add per lane as
        // `madd::<true>`; aarch64 always takes `FMA`.
        return dot_tile_neon(q, k);
    }
    #[allow(unreachable_code)]
    let n = k.len();
    let full = n / LANES * LANES;
    let mut acc = [[0f32; LANES]; N];
    let mut t = 0;
    while t < full {
        let r: [f32; LANES] = T::lanes(&k[t..]);
        for row in 0..N {
            let a: [f32; LANES] = T::lanes(&q[row][t..]);
            for l in 0..LANES {
                acc[row][l] = madd::<FMA>(a[l], r[l], acc[row][l]);
            }
        }
        t += LANES;
    }
    for (l, t) in (full..n).enumerate() {
        for row in 0..N {
            acc[row][l] = madd::<FMA>(q[row][t].wide(), k[t].wide(), acc[row][l]);
        }
    }
    std::array::from_fn(|row| {
        let mut s = acc[row][0];
        for l in 1..LANES {
            s += acc[row][l];
        }
        s
    })
}

// The exponential of the stated arithmetic (#467): Cephes' `expf`
// (Cody-Waite reduction by `ln 2` in two parts, a degree-5 polynomial,
// scaling by `2^n` in two halves so the subnormal range rounds once). Every
// step is one IEEE operation or one fused multiply-add, written the same way in
// `exp_s` and in the NEON lanes, so both answer the same bits; NaN in, NaN
// out; below `EXP_LO` exactly zero, so a masked key weighs nothing.
const EXP_LO: f32 = -103.5;
const EXP_HI: f32 = 89.0;
const LOG2E: f32 = 1.442_695_04;
const LN2_HI: f32 = 0.693_359_375;
const LN2_LO: f32 = -2.121_944_4e-4;
const EXP_P: [f32; 6] = [1.987_569_15e-4, 1.398_199_95e-3, 8.333_451_9e-3, 4.166_579_59e-2, 1.666_666_55e-1, 5.000_000_12e-1];

/// The scalar twin of the NEON exponential, bit for bit.
#[inline(always)]
pub(crate) fn exp_s(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x < EXP_LO {
        return 0.0;
    }
    let xc = x.min(EXP_HI);
    let fx = (xc * LOG2E + 0.5).floor();
    let r = fx.mul_add(-LN2_HI, xc);
    let r = fx.mul_add(-LN2_LO, r);
    let mut p = EXP_P[0];
    for &c in &EXP_P[1..] {
        p = p.mul_add(r, c);
    }
    let r2 = r * r;
    let y = p.mul_add(r2, r) + 1.0;
    let n = fx as i32;
    let n1 = n >> 1;
    let n2 = n - n1;
    y * f32::from_bits(((n1 + 127) as u32) << 23) * f32::from_bits(((n2 + 127) as u32) << 23)
}

/// `row[j] = exp(row[j] - max)` for every `j`: the subtraction rounded once,
/// then `exp_s`'s bits, four lanes at a time on aarch64.
#[inline(always)]
fn exp_shifted(row: &mut [f32], max: f32) {
    let mut j = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: loads and stores `j..j + 4` with `j + 4 <= row.len()`.
        unsafe {
            let m = vdupq_n_f32(max);
            let lo = vdupq_n_f32(EXP_LO);
            let hi = vdupq_n_f32(EXP_HI);
            let half = vdupq_n_f32(0.5);
            let one = vdupq_n_f32(1.0);
            let bias = vdupq_n_s32(127);
            while j + 4 <= row.len() {
                let x = vsubq_f32(vld1q_f32(row.as_ptr().add(j)), m);
                let xc = vminnmq_f32(x, hi);
                let fx = vrndmq_f32(vaddq_f32(vmulq_f32(xc, vdupq_n_f32(LOG2E)), half));
                let r = vfmaq_f32(xc, fx, vdupq_n_f32(-LN2_HI));
                let r = vfmaq_f32(r, fx, vdupq_n_f32(-LN2_LO));
                let mut p = vdupq_n_f32(EXP_P[0]);
                for &c in &EXP_P[1..] {
                    p = vfmaq_f32(vdupq_n_f32(c), p, r);
                }
                let r2 = vmulq_f32(r, r);
                let y = vaddq_f32(vfmaq_f32(r, p, r2), one);
                let n = vcvtq_s32_f32(fx);
                let n1 = vshrq_n_s32::<1>(n);
                let n2 = vsubq_s32(n, n1);
                let s1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n1, bias)));
                let s2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n2, bias)));
                let mut e = vmulq_f32(vmulq_f32(y, s1), s2);
                // below EXP_LO: zero; NaN: the NaN itself
                e = vbslq_f32(vcltq_f32(x, lo), vdupq_n_f32(0.0), e);
                e = vbslq_f32(vceqq_f32(x, x), e, x);
                vst1q_f32(row.as_mut_ptr().add(j), e);
                j += 4;
            }
        }
    }
    for w in row[j..].iter_mut() {
        *w = exp_s(*w - max);
    }
}

/// `dot_tile` against two key rows at once, each result in `dot`'s order.
#[inline(always)]
fn dot_tile2<const FMA: bool, const N: usize, T: Kept>(q: &[&[T]; N], k0: &[T], k1: &[T]) -> ([f32; N], [f32; N]) {
    #[cfg(target_arch = "aarch64")]
    {
        return dot_tile2_neon(q, k0, k1);
    }
    #[allow(unreachable_code)]
    (dot_tile::<FMA, N, T>(q, k0), dot_tile::<FMA, N, T>(q, k1))
}

/// `dot_tile2` in NEON registers: `4 * N` accumulators, each query load
/// feeding two fused multiply-adds.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_tile2_neon<const N: usize, T: Kept>(q: &[&[T]; N], k0: &[T], k1: &[T]) -> ([f32; N], [f32; N]) {
    use std::arch::aarch64::*;
    let n = k0.len();
    let full = n / LANES * LANES;
    let mut l0 = [[0f32; LANES]; N];
    let mut l1 = [[0f32; LANES]; N];
    // SAFETY: as in `dot_tile_neon`; `k1` holds `n` floats like `k0`.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut a0 = [[z; 2]; N];
        let mut a1 = [[z; 2]; N];
        let mut t = 0;
        while t < full {
            let x0 = T::load(k0.as_ptr().add(t));
            let x1 = T::load(k0.as_ptr().add(t + 4));
            let y0 = T::load(k1.as_ptr().add(t));
            let y1 = T::load(k1.as_ptr().add(t + 4));
            for row in 0..N {
                let qp = q[row].as_ptr().add(t);
                let (q0, q1) = (T::load(qp), T::load(qp.add(4)));
                a0[row][0] = vfmaq_f32(a0[row][0], q0, x0);
                a0[row][1] = vfmaq_f32(a0[row][1], q1, x1);
                a1[row][0] = vfmaq_f32(a1[row][0], q0, y0);
                a1[row][1] = vfmaq_f32(a1[row][1], q1, y1);
            }
            t += LANES;
        }
        for row in 0..N {
            vst1q_f32(l0[row].as_mut_ptr(), a0[row][0]);
            vst1q_f32(l0[row].as_mut_ptr().add(4), a0[row][1]);
            vst1q_f32(l1[row].as_mut_ptr(), a1[row][0]);
            vst1q_f32(l1[row].as_mut_ptr().add(4), a1[row][1]);
        }
    }
    for (l, t) in (full..n).enumerate() {
        for row in 0..N {
            l0[row][l] = q[row][t].wide().mul_add(k0[t].wide(), l0[row][l]);
            l1[row][l] = q[row][t].wide().mul_add(k1[t].wide(), l1[row][l]);
        }
    }
    let fold = |a: &[f32; LANES]| {
        let mut s = a[0];
        for l in 1..LANES {
            s += a[l];
        }
        s
    };
    (std::array::from_fn(|r| fold(&l0[r])), std::array::from_fn(|r| fold(&l1[r])))
}

/// `dot_tile` in NEON registers: lanes `0..4` and `4..8` of the `LANES`
/// partial sums are two `float32x4_t`, each step one `vfmaq_f32`, then the
/// partial sums are added in lane order as `dot` does.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_tile_neon<const N: usize, T: Kept>(q: &[&[T]; N], k: &[T]) -> [f32; N] {
    use std::arch::aarch64::*;
    let n = k.len();
    let full = n / LANES * LANES;
    let mut lanes = [[0f32; LANES]; N];
    // SAFETY: every load reads `t..t + 8` with `t + 8 <= full <= n`, and each
    // query row and the key row hold `n` floats (checked slices above).
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; N];
        let mut t = 0;
        while t < full {
            let k0 = T::load(k.as_ptr().add(t));
            let k1 = T::load(k.as_ptr().add(t + 4));
            for row in 0..N {
                let qp = q[row].as_ptr().add(t);
                acc[row][0] = vfmaq_f32(acc[row][0], T::load(qp), k0);
                acc[row][1] = vfmaq_f32(acc[row][1], T::load(qp.add(4)), k1);
            }
            t += LANES;
        }
        for row in 0..N {
            vst1q_f32(lanes[row].as_mut_ptr(), acc[row][0]);
            vst1q_f32(lanes[row].as_mut_ptr().add(4), acc[row][1]);
        }
    }
    for (l, t) in (full..n).enumerate() {
        for row in 0..N {
            lanes[row][l] = q[row][t].wide().mul_add(k[t].wide(), lanes[row][l]);
        }
    }
    std::array::from_fn(|row| {
        let mut s = lanes[row][0];
        for l in 1..LANES {
            s += lanes[row][l];
        }
        s
    })
}

/// One full `CHUNK` of the weighted sum for a tile: `out[t][e] += p[t][j] *
/// v[j][e]` for the `keys` in order, each a fused multiply-add per lane.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn chunk_neon<const N: usize, T: Kept>(
    out: &mut [[f32; CHUNK]; N],
    p_rows: [&[f32]; N],
    v: &Operand<'_, T>,
    v_base: usize,
    e0: usize,
    keys: std::ops::Range<usize>,
) {
    use std::arch::aarch64::*;
    // SAFETY: row `j` of the value cache holds `head_dim >= e0 + CHUNK`
    // floats from `v_base + j * s2` (the extent check in `try_attend`);
    // `p_rows[t]` holds a weight for each key.
    unsafe {
        let mut acc: [[float32x4_t; CHUNK / 4]; N] =
            std::array::from_fn(|t| std::array::from_fn(|c| vld1q_f32(out[t].as_ptr().add(4 * c))));
        for j in keys {
            let vp = v.data[v_base + j * v.s2 + e0..][..CHUNK].as_ptr();
            let vv = [T::load(vp), T::load(vp.add(4)), T::load(vp.add(8)), T::load(vp.add(12))];
            for t in 0..N {
                let pj = vdupq_n_f32(*p_rows[t].get_unchecked(j));
                for c in 0..CHUNK / 4 {
                    acc[t][c] = vfmaq_f32(acc[t][c], pj, vv[c]);
                }
            }
        }
        for t in 0..N {
            for c in 0..CHUNK / 4 {
                vst1q_f32(out[t].as_mut_ptr().add(4 * c), acc[t][c]);
            }
        }
    }
}

/// Rows `row_start..row_end` of the problem, in the order the module docs
/// state. `#[inline(always)]` so the `avx2,fma` wrapper compiles this body
/// with those features on; the body is safe code over slices except for the
/// two owned-row writes.
#[inline(always)]
fn rows<const FMA: bool, T: Kept>(p: &Problem<'_, T>, row_start: usize, row_end: usize) {
    let (l, s, d) = (p.q_len, p.kv_len, p.head_dim);
    let mut scores: Vec<f32> = Vec::with_capacity(s);
    let out = p.out as *mut f32;
    let lse = p.lse as *mut f32;
    for r in row_start..row_end {
        let bi = r / (p.heads * l);
        let rem = r % (p.heads * l);
        let (hi, i) = (rem / l, rem % l);
        let kh = hi / p.n_rep;
        let q_row = &p.q.data[bi * p.q.s0 + hi * p.q.s1 + i * p.q.s2..][..d];
        let k_base = bi * p.k.s0 + kh * p.k.s1;
        let v_base = bi * p.v.s0 + kh * p.v.s1;

        // 1. the scores
        scores.clear();
        let mut max = f32::NEG_INFINITY;
        let mut any_nan = false;
        for j in 0..s {
            let k_row = &p.k.data[k_base + j * p.k.s2..][..d];
            let mut score = dot::<FMA, T>(q_row, k_row) * p.scale + 0.0;
            if let Some(m) = &p.mask {
                score += m.data[bi * m.s[0] + hi * m.s[1] + i * m.s[2] + j * m.s[3]];
            } else if p.causal && j > i {
                // The same addition an explicit `where(tril, 0.0, -inf)` mask
                // makes, so `is_causal` and that mask answer the same bits.
                score += f32::NEG_INFINITY;
            }
            if score.is_nan() {
                any_nan = true;
            } else if score > max {
                max = score;
            }
            scores.push(score);
        }
        if any_nan {
            max = f32::NAN;
        }

        // 2. the weights and their sum
        let mut sum = 0f32;
        if max == f32::NEG_INFINITY {
            no_key(&mut scores, &mut max);
        } else {
            for score in scores.iter_mut() {
                let w = exp_s(*score - max);
                *score = w;
                sum += w;
            }
        }
        let sum = of_weights(sum);

        // 3. the weighted sum of the value rows, and the logsumexp
        // SAFETY: row `r` of `out` (`d` floats at `r * d`) and element `r` of
        // `lse` belong to this call's `row_start..row_end`, which no other
        // thread writes; both buffers hold `rows * d` and `rows` floats and
        // outlive this function (see `try_attend`).
        let out_row = unsafe { std::slice::from_raw_parts_mut(out.add(r * d), d) };
        for (j, &w) in scores.iter().enumerate() {
            let pj = w / sum;
            let v_row = &p.v.data[v_base + j * p.v.s2..][..d];
            for t in 0..d {
                out_row[t] = madd::<FMA>(pj, v_row[t].wide(), out_row[t]);
            }
        }
        unsafe { *lse.add(r) = sum.ln() + max };
    }
}

#[cfg(not(tn_native))]
pub use python::register;

/// What Python asks this file; a program without Python is compiled without it (issue #710).
#[cfg(not(tn_native))]
mod python {
    use super::*;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    /// `_C._sdpa_decode_counters()`: the runtime answer to "did the decode
    /// attention take this kernel, and was it split?" Process-wide, never reset:
    /// a test takes a bracket. `routed` is true on every build since #466.
    #[pyfunction]
    #[pyo3(name = "_sdpa_decode_counters")]
    fn sdpa_decode_counters(py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("built", true)?;
        d.set_item("routed", routed())?;
        d.set_item("enabled", ENABLED.load(Ordering::Relaxed))?;
        d.set_item("calls", CALLS.load(Ordering::Relaxed))?;
        d.set_item("threaded_calls", THREADED_CALLS.load(Ordering::Relaxed))?;
        d.set_item("threads", candle_core::utils::barrier_pool().n_workers() + 1)?;
        d.set_item("thread_madds", THREAD_MADDS.load(Ordering::Relaxed))?;
        d.set_item("lanes", LANES)?;
        d.set_item("simd", simd_name())?;
        d.set_item("prefill_rows", PREFILL_ROWS)?;
        d.set_item("multiplies_float16", multiplies_float16())?;
        d.set_item("exp", "polynomial (Cephes expf, Cody-Waite), one op sequence for vector lanes and scalar")?;
        d.set_item("tile_rows", TILE_ROWS)?;
        d.set_item("blas_calls", BLAS_CALLS.load(Ordering::Relaxed))?;
        d.set_item("prefill_tiles", PREFILL_TILES.load(Ordering::Relaxed))?;
        d.set_item("prefill_blocks", PREFILL_BLOCKS.load(Ordering::Relaxed))?;
        Ok(d.into_any().unbind())
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(sdpa_decode_counters, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod exp_tests {
    use super::*;

    #[test]
    fn vector_lanes_equal_the_scalar_twin_and_stay_within_two_ulp() {
        let mut xs: Vec<f32> = (0..200_000).map(|i| -110.0 + i as f32 * 0.001_005).collect();
        xs.extend([0.0, -0.0, f32::NEG_INFINITY, f32::NAN, 88.0, 89.5, -87.3, -103.4, -103.6, 1e-30]);
        let mut row = xs.clone();
        exp_shifted(&mut row, 0.0);
        let mut worst = 0f64;
        for (&x, &got) in xs.iter().zip(&row) {
            let twin = exp_s(x - 0.0);
            assert!(got.to_bits() == twin.to_bits() || (got.is_nan() && twin.is_nan()), "x={x}: {got} vs {twin}");
            if x.is_nan() {
                assert!(got.is_nan());
                continue;
            }
            if x < EXP_LO {
                assert_eq!(got, 0.0, "x={x}");
                continue;
            }
            let want = (x as f64).exp();
            if want >= f32::MIN_POSITIVE as f64 && want < f32::MAX as f64 {
                let ulp = (want as f32).abs() * f32::EPSILON;
                worst = worst.max(((got as f64) - want).abs() / ulp as f64);
            }
        }
        assert!(worst <= 2.0, "worst {worst} ulp");
    }
}

#[cfg(test)]
mod kept_tests {
    use super::*;

    /// Keys and values in `float16` answer the bits of the same numbers in `float32`, on every path:
    /// rows one by one, grouped tiles, a prompt's blocks and, on Apple, its BLAS blocks.
    #[test]
    fn float16_answers_the_bits_of_the_same_numbers_in_float32() {
        let mut x = 7u32;
        let mut noise = |dims: [usize; 4]| {
            let data: Vec<f32> = (0..dims.iter().product())
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as f32 / u32::MAX as f32 * 6.0 - 3.0
                })
                .collect();
            // Numbers that `float16` holds: the query too is rounded to it.
            let t = Tensor::from_vec(data, &dims[..], &Device::Cpu).unwrap();
            t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
        };
        let bits = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (heads, kv_heads, rows, keys, d) in
            [(4, 4, 1, 37, 24), (6, 2, 1, 70, 16), (6, 2, 1, 9, 13), (4, 2, 5, 33, 20), (4, 2, 40, 150, 32), (2, 1, 40, 45, 13), (4, 2, 100, 130, 32)]
        {
            for causal in [false, true] {
                let q = noise([1, heads, rows, d]);
                // A cache with room left, so that a head's rows are not next to those of the other head.
                let cut = |t: Tensor| t.to_dtype(DType::F16).unwrap().narrow(2, 1, keys).unwrap();
                let (k, v) = (cut(noise([1, kv_heads, keys + 6, d])), cut(noise([1, kv_heads, keys + 6, d])));
                let wide = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
                let (got, got_lse) = try_attend(&q, &k, &v, None, 0.2, causal).expect("claimed").unwrap();
                let (want, want_lse) = try_attend(&q, &wide(&k), &wide(&v), None, 0.2, causal).expect("claimed").unwrap();
                assert_eq!(bits(&got), bits(&want), "{heads} heads, {kv_heads} for keys, {rows} rows, {keys} keys of {d}, causal {causal}");
                assert_eq!(bits(&got_lse), bits(&want_lse));
                assert!(try_attend(&q, &k, &wide(&v), None, 0.2, causal).is_none(), "one type for both");
            }
        }
        // The query is rounded as the keys were, also one that is a part of a larger tensor.
        let third = |t: Tensor| (t / 3.0).unwrap().narrow(2, 1, 5).unwrap();
        let (q, k, v) = (third(noise([1, 6, 7, 32])), noise([1, 2, 41, 32]), noise([1, 2, 41, 32]));
        let half = |t: &Tensor| t.to_dtype(DType::F16).unwrap();
        let (got, _) = try_attend(&q, &half(&k), &half(&v), None, 0.2, false).unwrap().unwrap();
        let (want, _) = try_attend(&half(&q).to_dtype(DType::F32).unwrap(), &k, &v, None, 0.2, false).unwrap().unwrap();
        assert_eq!(bits(&got), bits(&want));
    }
}
