//! torch's CPU random number generator, ported rather than approximated.
//!
//! docs/numerics/RNG.md settled the question this file answers. candle's CPU backend
//! *refuses* to be seeded -- `set_seed` and `get_current_seed` are both
//! `bail!` -- so "use candle's RNG but line the seeds up" was never an option,
//! and `rand_distr`'s Ziggurat normal consumes a data-dependent number of
//! words, so even a shared bit stream would drift out of alignment. The only
//! way to make `torch.manual_seed(0)` mean the same thing here as upstream is
//! to move torch's generator over. That is what this is.
//!
//! Three layers have to match, and only the first is a library problem:
//!
//!   1. the engine -- MT19937 with Knuth's `init_genrand` seeding and the
//!      `--left` draw order (`ATen/core/MT19937RNGEngine.h`);
//!   2. the transformation -- a *low-bit mask* times a power-of-two divisor,
//!      one 32-bit word for float and two (**high word first**) for double
//!      (`ATen/core/TransformationHelper.h:85`);
//!   3. **the shape of the kernel** (`ATen/native/cpu/DistributionTemplates.h`).
//!
//! Layer 3 is the one no RNG crate could supply, and the one that looks like a
//! numerical bug when it is missed. `normal_` takes an entirely different path
//! -- different consumption, different values -- depending on whether the
//! tensor has 16 or more contiguous elements, and when the size is not a
//! multiple of 16 the kernel *redraws the last 16 elements over the top of
//! values it already wrote*. Same seed, `n=15` and `n=16` share not one value.
//! docs/numerics/RNG.md §1.3 measured all of that; this file transcribes it.
//!
//! Everything here is deliberately arithmetic-for-arithmetic with the C++,
//! down to `2.0f * c10::pi<double>` being evaluated in double and only then
//! narrowed. Where upstream writes `std::fma`, this writes `mul_add`.
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

// ---------------------------------------------------------------------------
// Layer 1 -- the engine
// ---------------------------------------------------------------------------

const MERSENNE_STATE_N: usize = 624;
const MERSENNE_STATE_M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UMASK: u32 = 0x8000_0000;
const LMASK: u32 = 0x7fff_ffff;

/// `at::mt19937_engine`.
///
/// The field names are upstream's because the legacy `get_state()` blob is
/// literally this struct (docs/numerics/RNG.md §1.1), so keeping them aligned is what
/// makes that format implementable later without re-deriving anything.
pub struct Mt19937 {
    seed: u64,
    left: i32,
    #[allow(dead_code)]
    seeded: bool,
    next: usize,
    state: [u32; MERSENNE_STATE_N],
}

impl Mt19937 {
    pub fn new(seed: u64) -> Self {
        let mut engine = Self {
            seed: 0,
            left: 1,
            seeded: false,
            next: 0,
            state: [0; MERSENNE_STATE_N],
        };
        engine.init_with_uint32(seed);
        engine
    }

    fn init_with_uint32(&mut self, seed: u64) {
        self.seed = seed;
        self.seeded = true;
        self.state[0] = (seed & 0xffff_ffff) as u32;
        for j in 1..MERSENNE_STATE_N {
            let prev = self.state[j - 1];
            self.state[j] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(j as u32);
        }
        // `left_ = 1`, not `MERSENNE_STATE_N`. Combined with the pre-decrement
        // in `next_u32`, this makes a twist run *before the first draw* --
        // docs/numerics/RNG.md §1.1 records getting this backwards first, which
        // produces a plausible-looking stream that matches numpy and not
        // torch.
        self.left = 1;
        self.next = 0;
    }

    #[inline]
    fn mix_bits(u: u32, v: u32) -> u32 {
        (u & UMASK) | (v & LMASK)
    }

    #[inline]
    fn twist(u: u32, v: u32) -> u32 {
        (Self::mix_bits(u, v) >> 1) ^ (if v & 1 != 0 { MATRIX_A } else { 0 })
    }

    fn next_state(&mut self) {
        self.left = MERSENNE_STATE_N as i32;
        self.next = 0;

        let mut p = 0usize;
        // `for (int j = N - M + 1; --j; p++)` -- the pre-decrement makes this
        // run N-M times, not N-M+1.
        for _ in 0..(MERSENNE_STATE_N - MERSENNE_STATE_M) {
            self.state[p] =
                self.state[p + MERSENNE_STATE_M] ^ Self::twist(self.state[p], self.state[p + 1]);
            p += 1;
        }
        // `for (int j = M; --j; p++)` -- M-1 times. `p[M-N]` is a *negative*
        // offset in C; here p >= N-M, so `p + M - N` stays in range.
        for _ in 0..(MERSENNE_STATE_M - 1) {
            self.state[p] = self.state[p + MERSENNE_STATE_M - MERSENNE_STATE_N]
                ^ Self::twist(self.state[p], self.state[p + 1]);
            p += 1;
        }
        self.state[p] = self.state[p + MERSENNE_STATE_M - MERSENNE_STATE_N]
            ^ Self::twist(self.state[p], self.state[0]);
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

/// `at::CPUGeneratorImpl`.
///
/// The two `next_*_normal_sample` slots are not an optimisation detail that
/// can be dropped: Box-Muller produces samples in pairs, upstream returns one
/// and *keeps the other on the generator*, and the kept one survives across
/// calls. A `normal_()` on an odd-sized tensor therefore changes what the next
/// `normal_()` returns. Seeding clears them, exactly as
/// `set_current_seed` does.
pub struct CpuGenerator {
    engine: Mt19937,
    next_double_normal: Option<f64>,
    /// Unused today and kept anyway: it is the float half of upstream's pair
    /// cache. Nothing in the CPU kernels reaches it, because `normal_kernel`'s
    /// scalar path instantiates `normal_distribution<double>` regardless of
    /// the tensor's dtype (docs/numerics/RNG.md §1.3) -- but that is a fact about the
    /// *kernel*, not about the generator, and a future op that asks for a
    /// float normal would need this slot to stay in step with upstream.
    #[allow(dead_code)]
    next_float_normal: Option<f32>,
}

impl CpuGenerator {
    pub fn new(seed: u64) -> Self {
        Self {
            engine: Mt19937::new(seed),
            next_double_normal: None,
            next_float_normal: None,
        }
    }

    pub fn set_current_seed(&mut self, seed: u64) {
        self.engine = Mt19937::new(seed);
        self.next_double_normal = None;
        self.next_float_normal = None;
    }

    pub fn current_seed(&self) -> u64 {
        self.engine.seed
    }

    /// `CPUGeneratorImpl::random()`
    #[inline]
    pub fn random(&mut self) -> u32 {
        self.engine.next_u32()
    }

    /// `CPUGeneratorImpl::random64()` -- **high word drawn first.**
    #[inline]
    pub fn random64(&mut self) -> u64 {
        let hi = self.engine.next_u32() as u64;
        let lo = self.engine.next_u32() as u64;
        (hi << 32) | lo
    }

    /// `CPUGeneratorImpl::get_state()`: upstream's `CPUGeneratorImplState`,
    /// field by field, padding zeroed as `make_unique` value-initialises it.
    ///
    /// The legacy `normal_x` / `normal_rho` are written as 0.0 and the cached
    /// double rides in `normal_y`, which is what upstream 2.13.0 writes and
    /// reads back (measured: a cached sample round-trips exactly).
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; STATE_BYTES];
        let e = &self.engine;
        b[0..8].copy_from_slice(&e.seed.to_le_bytes());
        b[8..12].copy_from_slice(&e.left.to_le_bytes());
        b[12..16].copy_from_slice(&i32::from(e.seeded).to_le_bytes());
        b[16..24].copy_from_slice(&(e.next as u64).to_le_bytes());
        for (i, word) in e.state.iter().enumerate() {
            let at = STATE_WORDS_AT + 8 * i;
            b[at..at + 8].copy_from_slice(&u64::from(*word).to_le_bytes());
        }
        if let Some(sample) = self.next_double_normal {
            b[NORMAL_Y_AT..NORMAL_Y_AT + 8].copy_from_slice(&sample.to_le_bytes());
            b[NORMAL_VALID_AT..NORMAL_VALID_AT + 4].copy_from_slice(&1i32.to_le_bytes());
        }
        if let Some(sample) = self.next_float_normal {
            b[FLOAT_NORMAL_AT..FLOAT_NORMAL_AT + 4].copy_from_slice(&sample.to_le_bytes());
            b[FLOAT_VALID_AT] = 1;
        }
        b
    }

    /// `CPUGeneratorImpl::set_state()`. The size check and its wording are
    /// upstream's; the caller has already checked that it holds a uint8 cpu
    /// tensor.
    ///
    /// One refusal upstream does not make: a blob whose next draw would read
    /// outside the 624-word state. Upstream 2.13.0 accepts `left == 0`, and its
    /// next draw then reads past the array, which is undefined behaviour in
    /// C++; `next_u32` here would panic instead. Every state upstream itself
    /// writes has `left == 1` (a twist before the next read) or
    /// `next + left <= 625`, so nothing upstream saves is refused.
    pub fn set_state_bytes(&mut self, b: &[u8]) -> Result<(), String> {
        if b.len() != STATE_BYTES {
            return Err(format!(
                "Expected a CPUGeneratorImplState of size {STATE_BYTES} but found the input \
                 RNG state size to be {}",
                b.len()
            ));
        }
        let u64_at = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let i32_at = |at: usize| i32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let seed = u64_at(0);
        let left = i32_at(8);
        let seeded = i32_at(12) != 0;
        let next = u64_at(16);
        let in_bounds = left == 1 || (left > 1 && next.saturating_add(left as u64) <= 625);
        if !in_bounds {
            return Err(format!(
                "torch._C shim: Generator.set_state -- this MT19937 state has left={left}, \
                 next={next}, so its next draw would read outside the 624-word state array. \
                 Upstream accepts it and reads past the array (undefined behaviour); a state \
                 any generator wrote has left == 1 or next + left <= 625"
            ));
        }
        let mut state = [0u32; MERSENNE_STATE_N];
        for (i, word) in state.iter_mut().enumerate() {
            // `static_cast<uint32_t>` of the widened word, as upstream reads it.
            *word = u64_at(STATE_WORDS_AT + 8 * i) as u32;
        }
        self.engine = Mt19937 { seed, left, seeded, next: next as usize, state };
        self.next_double_normal = (i32_at(NORMAL_VALID_AT) != 0)
            .then(|| f64::from_le_bytes(b[NORMAL_Y_AT..NORMAL_Y_AT + 8].try_into().unwrap()));
        self.next_float_normal = (b[FLOAT_VALID_AT] != 0).then(|| {
            f32::from_le_bytes(b[FLOAT_NORMAL_AT..FLOAT_NORMAL_AT + 4].try_into().unwrap())
        });
        Ok(())
    }
}

/// `sizeof(CPUGeneratorImplState)` and its field offsets (x86-64 and arm64
/// alike: the struct has no field whose alignment differs between them).
/// docs/numerics/RNG.md §1.1 measured the first 40 bytes; the rest follows the
/// C++ layout and is checked byte for byte against upstream in
/// tests/numerics/test_rngstate.py.
pub const STATE_BYTES: usize = 5056;
const STATE_WORDS_AT: usize = 24;
const NORMAL_Y_AT: usize = 5024;
const NORMAL_VALID_AT: usize = 5040;
const FLOAT_NORMAL_AT: usize = 5048;
const FLOAT_VALID_AT: usize = 5052;

/// The process-wide CPU generator behind `torch.default_generator`.
///
/// Upstream seeds it non-deterministically at startup
/// (`getDefaultCPUGenerator()` -> `getNonDeterministicRandom()`), so a program
/// that wants reproducibility has to say `torch.manual_seed(...)`. Matching
/// that matters: seeding it to a constant here would make this shim *more*
/// deterministic than torch, and code that silently depends on the difference
/// would then behave differently on real torch.
static DEFAULT_GENERATOR: OnceLock<Mutex<CpuGenerator>> = OnceLock::new();

fn nondeterministic_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_9abc_def0);
    let pid = std::process::id() as u64;
    // A heap address, for the case where the clock is coarse.
    let boxed = Box::new(0u8);
    let addr = (&*boxed as *const u8) as u64;
    nanos ^ (pid << 32) ^ addr.rotate_left(17)
}

/// The lock upstream's kernels take (`std::lock_guard lock(generator->mutex_)`).
/// The GIL already serialises callers here; this keeps the shape of the
/// upstream kernel rather than relying on that.
pub fn default_generator() -> MutexGuard<'static, CpuGenerator> {
    let cell = DEFAULT_GENERATOR.get_or_init(|| Mutex::new(CpuGenerator::new(nondeterministic_seed())));
    match cell.lock() {
        Ok(guard) => guard,
        // A panic while holding the RNG lock would leave the stream in an
        // unknown position; carrying on with it is still better than aborting
        // the interpreter, and nothing here can panic while the state is
        // half-written.
        Err(poisoned) => poisoned.into_inner(),
    }
}

// ---------------------------------------------------------------------------
// Independent streams -- `torch.Generator()`
// ---------------------------------------------------------------------------

/// Every `torch.Generator()` owns one `CpuGenerator`, kept here under a small
/// integer id that the Python object carries as `_shim_gen_id`.
///
/// Each stream is an `Arc`, and `stream()` hands out a guard that holds its own
/// clone of it. It used to be `Box::leak`ed, with `stream_free` reclaiming it by
/// `Box::from_raw`, which was sound only because a kernel's guard and the
/// Python `__del__` that frees the stream could not both run at once "under
/// the GIL". On a free-threaded interpreter they can, and the guard would point
/// at freed memory (#76). Now `stream_free` only drops the table's reference:
/// a kernel that is still drawing keeps the generator alive until it finishes.
///
/// `None` is the default generator, so a call that names no generator and a
/// call that names `torch.default_generator` take the same path.
type Stream = std::sync::Arc<Mutex<CpuGenerator>>;

static STREAMS: OnceLock<Mutex<HashMap<u64, Stream>>> = OnceLock::new();
static NEXT_STREAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn streams() -> MutexGuard<'static, HashMap<u64, Stream>> {
    match STREAMS.get_or_init(|| Mutex::new(HashMap::new())).lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// A new independent stream. A fresh `torch.Generator()` is seeded with the
/// default seed 67280421310721, as upstream's is -- not from the clock -- so
/// an unseeded generator is reproducible the way upstream's is.
pub const DEFAULT_GENERATOR_SEED: u64 = 67280421310721;

pub fn stream_new(seed: u64) -> u64 {
    let id = NEXT_STREAM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    streams().insert(id, std::sync::Arc::new(Mutex::new(CpuGenerator::new(seed))));
    id
}

pub fn stream_free(id: u64) {
    // Drops the table's reference only. A guard handed out by `stream()`
    // holds its own, so the generator outlives this call if a kernel is
    // still drawing from it.
    streams().remove(&id);
}

/// A locked generator: the default one, or a stream kept alive by the guard.
///
/// Field order is the soundness argument. `guard` borrows from the `Arc` in
/// `_keep` (its `'static` is a lie told to the borrow checker), and fields drop
/// in declaration order, so the lock is released before the last reference
/// this guard owns can go.
pub struct GenGuard {
    guard: MutexGuard<'static, CpuGenerator>,
    _keep: Option<Stream>,
}

impl std::ops::Deref for GenGuard {
    type Target = CpuGenerator;
    fn deref(&self) -> &CpuGenerator {
        &self.guard
    }
}

impl std::ops::DerefMut for GenGuard {
    fn deref_mut(&mut self) -> &mut CpuGenerator {
        &mut self.guard
    }
}

/// The generator a kernel should draw from: stream `id`, or the process-wide
/// default when `id` is `None`. An unknown id is a freed generator -- a bug on
/// the Python side -- and panics rather than quietly drawing from another
/// stream.
pub fn stream(id: Option<u64>) -> GenGuard {
    let Some(id) = id else {
        return GenGuard { guard: default_generator(), _keep: None };
    };
    let keep: Stream = streams()
        .get(&id)
        .cloned()
        .unwrap_or_else(|| panic!("torch._C shim: generator stream {id} was freed"));
    // SAFETY: the pointer is into the heap allocation `keep` owns, and `keep`
    // moves into the same `GenGuard`, declared after `guard`, so it is dropped
    // after the guard; the `Arc` allocation does not move when `keep` does.
    let m: &'static Mutex<CpuGenerator> = unsafe { &*std::sync::Arc::as_ptr(&keep) };
    let guard = match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    GenGuard { guard, _keep: Some(keep) }
}

// ---------------------------------------------------------------------------
// Layer 2 -- the transformations (`ATen/core/TransformationHelper.h`)
// ---------------------------------------------------------------------------

/// `transformation::uniform_real<float>`.
///
/// The mask is on the *low* bits. docs/numerics/RNG.md §1.2 measured the obvious
/// alternative (`val >> 8`) against real torch and it disagreed on every seed.
///
/// The affine step is `mul_add`, not `*` then `+`. Upstream's source says
/// `x * (to - from) + from`, but clang contracts that into a single fused
/// multiply-add by default and torch is built that way, so the *written*
/// expression is a 1-ulp-wrong transcription of the *compiled* one. This
/// hides completely on the ranges anyone tries first -- `(0,1)`, `(-1,1)`,
/// `(-0.5,0.5)` all have a power-of-two width, which makes the multiply exact
/// and the two forms identical. It shows up on `(2.0, 7.5)`, where ~9.5% of
/// draws came out 1 ulp low before this was `mul_add`.
#[inline]
fn uniform_real_f32(val: u32, from: f32, to: f32) -> f32 {
    const MASK: u32 = (1u32 << 24) - 1;
    const DIVISOR: f32 = 1.0 / ((1u32 << 24) as f32);
    let x = (val & MASK) as f32 * DIVISOR;
    // Unfused for the MSVC build, which does not contract (#300).
    crate::contract::madd_f32(x, to - from, from)
}

/// `transformation::uniform_real<double>`. Same contraction as the float form.
#[inline]
fn uniform_real_f64(val: u64, from: f64, to: f64) -> f64 {
    const MASK: u64 = (1u64 << 53) - 1;
    const DIVISOR: f64 = 1.0 / ((1u64 << 53) as f64);
    let x = (val & MASK) as f64 * DIVISOR;
    crate::contract::madd_f64(x, to - from, from)
}

// ---------------------------------------------------------------------------
// Layer 3 -- the kernels (`ATen/native/cpu/DistributionTemplates.h`)
// ---------------------------------------------------------------------------

/// `uniform_kernel`'s draw, in the accumulate type. Producing the whole vector
/// in one call keeps the generator locked for the length of the fill, which is
/// what upstream's single `lock_guard` does.
///
/// The caller applies the narrowing cast and the upper-bound clamp, because
/// both are defined in terms of the *storage* type and only the caller knows
/// it.
pub fn uniform_fill_f32(gen: &mut CpuGenerator, size: usize, from: f32, to: f32) -> Vec<f32> {
    (0..size)
        .map(|_| uniform_real_f32(gen.random(), from, to))
        .collect()
}

pub fn uniform_fill_f64(gen: &mut CpuGenerator, size: usize, from: f64, to: f64) -> Vec<f64> {
    (0..size)
        .map(|_| uniform_real_f64(gen.random64(), from, to))
        .collect()
}

/// `NormalFill16<float>` -- the scalar primary template.
///
/// Not the AVX2/VSX specialisation: neither is compiled on aarch64, so this is
/// what upstream actually runs on the hosts this shim is built for. On a
/// machine where the vector specialisation *is* live the last bits could
/// differ, since `sincos256_ps`/`log256_ps` are not libm -- recorded as
/// unmeasured in docs/numerics/RNG.md §6.
///
/// Two transcription traps here, both invisible in the output until they are
/// wrong by a few ulp:
///   * `u1 = 1 - data[j]` maps `[0,1)` to `(0,1]` so the log never sees zero;
///     it is *not* `data[j]`.
///   * `theta` is computed in **double** (`2.0f * c10::pi<double>` promotes)
///     and narrowed once, rather than being a float multiply throughout.
#[inline]
fn normal_fill_16_f32(data: &mut [f32], mean: f32, std: f32) {
    for j in 0..8 {
        let u1 = 1.0f32 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let theta = (2.0f64 * std::f64::consts::PI * (u2 as f64)) as f32;
        data[j] = (radius * theta.cos()).mul_add(std, mean);
        data[j + 8] = (radius * theta.sin()).mul_add(std, mean);
    }
}

/// `NormalFill16<double>`.
#[inline]
fn normal_fill_16_f64(data: &mut [f64], mean: f64, std: f64) {
    for j in 0..8 {
        let u1 = 1.0f64 - data[j];
        let u2 = data[j + 8];
        let radius = (-2.0f64 * u1.ln()).sqrt();
        let theta = 2.0f64 * std::f64::consts::PI * u2;
        data[j] = (radius * theta.cos()).mul_add(std, mean);
        data[j + 8] = (radius * theta.sin()).mul_add(std, mean);
    }
}

/// `normal_fill<float>` -- path A, the `scalar_t == opmath_t` branch.
///
/// The uniforms go straight into the output buffer and Box-Muller runs over it
/// in place, 16 at a time. When the size is not a multiple of 16 the kernel
/// then steps back to `size - 16` and draws **sixteen fresh uniforms over
/// values it already computed**, so elements near the end of a `n=17` tensor
/// are not the ones a `n=16` tensor would have had, and neither are elements
/// 1..15. That overlap is the single most surprising thing in this file.
pub fn normal_fill_f32(gen: &mut CpuGenerator, size: usize, mean: f32, std: f32) -> Vec<f32> {
    let mut data: Vec<f32> = (0..size)
        .map(|_| uniform_real_f32(gen.random(), 0.0, 1.0))
        .collect();
    let mut i: usize = 0;
    while (i as i64) < size as i64 - 15 {
        normal_fill_16_f32(&mut data[i..i + 16], mean, std);
        i += 16;
    }
    if size % 16 != 0 {
        let offset = size - 16;
        for j in 0..16 {
            data[offset + j] = uniform_real_f32(gen.random(), 0.0, 1.0);
        }
        normal_fill_16_f32(&mut data[offset..offset + 16], mean, std);
    }
    data
}

/// `normal_fill<double>`.
pub fn normal_fill_f64(gen: &mut CpuGenerator, size: usize, mean: f64, std: f64) -> Vec<f64> {
    let mut data: Vec<f64> = (0..size)
        .map(|_| uniform_real_f64(gen.random64(), 0.0, 1.0))
        .collect();
    let mut i: usize = 0;
    while (i as i64) < size as i64 - 15 {
        normal_fill_16_f64(&mut data[i..i + 16], mean, std);
        i += 16;
    }
    if size % 16 != 0 {
        let offset = size - 16;
        for j in 0..16 {
            data[offset + j] = uniform_real_f64(gen.random64(), 0.0, 1.0);
        }
        normal_fill_16_f64(&mut data[offset..offset + 16], mean, std);
    }
    data
}

/// `normal_fill<BFloat16/Half>` -- path A's *other* branch.
///
/// Reduced-precision dtypes do not get a buffer the size of the tensor; they
/// get a sixteen-slot stack buffer that is refilled per block. The consumption
/// pattern is the same, but the tail case draws its sixteen uniforms without
/// the preceding whole-buffer fill, so the stream position at the tail differs
/// from the float path. Returned in `opmath_t` (float); the caller narrows.
pub fn normal_fill_reduced(gen: &mut CpuGenerator, size: usize, mean: f32, std: f32) -> Vec<f32> {
    let mut out: Vec<f32> = vec![0.0; size];
    let mut buf = [0.0f32; 16];
    let mut i: usize = 0;
    while (i as i64) < size as i64 - 15 {
        for slot in buf.iter_mut() {
            *slot = uniform_real_f32(gen.random(), 0.0, 1.0);
        }
        normal_fill_16_f32(&mut buf, mean, std);
        out[i..i + 16].copy_from_slice(&buf);
        i += 16;
    }
    if size % 16 != 0 {
        let offset = size - 16;
        for slot in buf.iter_mut() {
            *slot = uniform_real_f32(gen.random(), 0.0, 1.0);
        }
        normal_fill_16_f32(&mut buf, mean, std);
        out[offset..offset + 16].copy_from_slice(&buf);
    }
    out
}

/// `at::normal_distribution<double>::operator()` -- path B.
///
/// `normal_kernel`'s scalar branch instantiates this with `T = double` for
/// *every* dtype, so a `float16` tensor of 5 elements consumes 64-bit uniforms
/// and rounds at the very end. Assuming the accumulate type followed the
/// tensor dtype was the first thing docs/numerics/RNG.md §1.3 got wrong, and it
/// disagreed with torch on all eighteen combinations it tried.
#[inline]
fn normal_sample_f64(gen: &mut CpuGenerator, mean: f64, stdv: f64) -> f64 {
    // `transformation::normal` is `val * std + mean`, contracted by clang into
    // an fma for the same reason `uniform_real`'s affine step is.
    if let Some(cached) = gen.next_double_normal.take() {
        return cached.mul_add(stdv, mean);
    }
    let u1 = uniform_real_f64(gen.random64(), 0.0, 1.0);
    let u2 = uniform_real_f64(gen.random64(), 0.0, 1.0);
    // `log1p(-u2)`, not `log(1 - u2)`: they differ in the last bits.
    let r = (-2.0f64 * (-u2).ln_1p()).sqrt();
    let theta = 2.0f64 * std::f64::consts::PI * u1;
    let sample = r * theta.sin();
    gen.next_double_normal = Some(sample);
    let ret = r * theta.cos();
    ret.mul_add(stdv, mean)
}

/// Path B for a whole tensor: `size < 16`, or any non-contiguous tensor.
pub fn normal_serial(gen: &mut CpuGenerator, size: usize, mean: f64, stdv: f64) -> Vec<f64> {
    (0..size).map(|_| normal_sample_f64(gen, mean, stdv)).collect()
}

// ---------------------------------------------------------------------------
// Layer 3 -- the *integer* kernels (`random_from_to_kernel`, `randperm_cpu`)
// ---------------------------------------------------------------------------

/// The width at which one `randint` element stops costing one 32-bit word and
/// starts costing two.
///
/// **2^28, and it is not what the header's first branch says.**
/// `ATen/core/DistributionsHelper.h:44-57` has two of them:
///
/// ```text
/// #ifdef FBCODE_CAFFE2
///     if ((is_same_v<T,int64_t> || is_same_v<T,double> ||
///          is_same_v<T,float>   || is_same_v<T,BFloat16>) && range_ >= 1ULL << 32)
/// #else
///     if (range_ >= 1ULL << 28) // allow approx 5% skew in uniform int generation using %
/// #endif
/// ```
///
/// The public wheel is the `#else` arm: **the threshold is 2^28 and the dtype
/// does not enter into it.** Transcribing the first arm instead gives a
/// generator that agrees with upstream below 2^28 and above 2^32 and consumes
/// the stream at the wrong rate for everything between -- so the values are
/// wrong *and* every later draw is displaced. docs/kernels/RANDINT.md §1.1 pins the
/// boundary by measurement (width 2^28-1 -> six words for six elements, width
/// 2^28 -> twelve) rather than by reading either arm.
const RANDINT_WIDE_THRESHOLD: u64 = 1 << 28;

/// `uniform_int_from_to_distribution<T>` over a whole tensor, in `int64_t`.
///
/// `transformation::uniform_int_from_to` is
/// `static_cast<T>(static_cast<int64_t>((val % range) + base))` -- a **biased
/// modulo**, not rejection sampling and not a scaled multiply. The header says
/// so itself ("allow approx 5% skew"), and that is why the consumption is
/// fixed at one draw per element instead of data-dependent: nothing is ever
/// retried. The old kernel here scaled a `[0,1)` uniform and floored it, which
/// is a different distribution *and* a different number of words.
///
/// The arithmetic is deliberately in `u64` up to the final cast, because
/// upstream's is: `range` is `uint64_t`, `base` is `int64_t` and the `+`
/// converts it to unsigned, so a negative `low` arrives by wraparound and only
/// the closing `static_cast<int64_t>` turns it back. The caller applies the
/// dtype's own cast, since only it knows the dtype.
pub fn randint_from_to_fill(
    gen: &mut CpuGenerator,
    size: usize,
    low: i64,
    high: i64,
) -> Vec<i64> {
    // `static_cast<uint64_t>(to) - static_cast<uint64_t>(from)`. The caller has
    // already refused `high <= low`, so this is at least 1 and cannot make the
    // modulo below divide by zero.
    let range = (high as u64).wrapping_sub(low as u64);
    let wide = range >= RANDINT_WIDE_THRESHOLD;
    (0..size)
        .map(|_| {
            let val = if wide {
                gen.random64()
            } else {
                u64::from(gen.random())
            };
            (val % range).wrapping_add(low as u64) as i64
        })
        .collect()
}

/// `randperm_cpu` -- Fisher-Yates over `[0, n)`, in the order upstream walks it.
///
/// It draws from the same engine `randint` does, one 32-bit word per swap and
/// `n - 1` of them, which is why docs/kernels/RANDINT.md §4 concludes `randperm` falls
/// out of this work rather than being its own algorithm. There is no
/// large-`n` alternative path: n = 0, 1, 2, 6, 17, 20, 100, 1000, 29999,
/// 30000, 30001 and 50000 were all reproduced by exactly this loop.
pub fn randperm_fill(gen: &mut CpuGenerator, n: usize) -> Vec<i64> {
    let mut out: Vec<i64> = (0..n as i64).collect();
    for i in 0..n.saturating_sub(1) {
        let z = (gen.random() as usize) % (n - i);
        out.swap(i, z + i);
    }
    out
}

/// How a float dtype rounds, for the two `update_*` functions.
///
/// `max_finite` is not decoration. `float16` tops out at 65504, so
/// `static_cast<at::Half>(1000000001)` is **infinity**, and the `int64_t` cast
/// that immediately follows it saturates rather than producing a large
/// number. That path decides which of two different refusals upstream gives
/// for `randint(10**9, 10**9 + 7, dtype=torch.float16)`, and an integer-only
/// transcription of the rounding gets the other one -- measured, and it is
/// the only disagreement the 2399-case sweep behind docs/kernels/RANDINT.md §5 found
/// once the values matched.
#[derive(Clone, Copy)]
pub struct FloatFormat {
    /// `std::numeric_limits<scalar_t>::digits`.
    pub digits: u32,
    /// `std::numeric_limits<scalar_t>::max()`, or `u128::MAX` when it is past
    /// every `int64_t` and so can never be reached from here.
    pub max_finite: u128,
}

/// `static_cast<int64_t>(static_cast<scalar_t>(v))`.
///
/// Done in integers rather than through a host float, because `digits` is 8
/// for bfloat16 and 11 for float16 and Rust has neither type natively. Ties
/// round to even, as IEEE and the C++ cast do, and the overflow-to-infinity
/// case is handled after the rounding because that is when IEEE decides it
/// (65520 rounds up to 65536, which is past `max_finite`, so it is infinity;
/// 65519 rounds down to 65504, which is not).
fn round_trip_through_float(v: i64, format: FloatFormat) -> i64 {
    if v == 0 {
        return 0;
    }
    let negative = v < 0;
    let magnitude = (v as i128).unsigned_abs();
    let bits = 128 - magnitude.leading_zeros();
    let rounded: u128 = if bits <= format.digits {
        magnitude
    } else {
        let shift = bits - format.digits;
        let quotient = magnitude >> shift;
        let remainder = magnitude & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        let quotient = if remainder > half || (remainder == half && quotient & 1 == 1) {
            quotient + 1
        } else {
            quotient
        };
        quotient << shift
    };
    // Narrowing an infinity -- or any float out of `int64_t`'s range -- is
    // undefined in C++; aarch64's `fcvtzs` saturates, and that is what this
    // reproduces.
    if rounded > format.max_finite {
        return if negative { i64::MIN } else { i64::MAX };
    }
    let signed = if negative {
        -(rounded as i128)
    } else {
        rounded as i128
    };
    signed.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// `floor(log2(v))`, matching C's `int n = 0; while (v >>= 1) ++n;`.
fn log2_floor(v: u128) -> u32 {
    if v == 0 { 0 } else { 127 - v.leading_zeros() }
}

/// `at::native::templates::update_from<scalar_t>`.
///
/// A float `randint` does not draw from the range it was asked for. When an
/// endpoint is not representable in the dtype, upstream moves the endpoint to
/// one that is -- and it moves it *before* the width is computed, so this
/// changes both the modulus and which side of `RANDINT_WIDE_THRESHOLD` the
/// call lands on. Getting the values right while skipping this would still
/// desynchronise the stream.
pub fn update_from(from: i64, format: FloatFormat) -> i64 {
    let from_plus_1 = round_trip_through_float(from.saturating_add(1), format);
    if from_plus_1 < from {
        let n = log2_floor((from as i128 + 1).unsigned_abs());
        // Upstream shifts by `n - digits + 1`; the guard is ours, for a case
        // C++ leaves undefined and this branch cannot actually reach (the
        // round trip only overflows for magnitudes well past `digits` bits).
        if n + 1 >= format.digits {
            return from_plus_1.saturating_add(1i64 << (n + 1 - format.digits));
        }
    }
    from
}

/// `at::native::templates::update_to<scalar_t>`. The mirror of `update_from`.
pub fn update_to(to: i64, format: FloatFormat) -> i64 {
    let to_minus_1 = round_trip_through_float(to.saturating_sub(1), format);
    if to_minus_1 >= to {
        let n = log2_floor((to as i128 - 1).unsigned_abs());
        if n + 1 >= format.digits {
            return to_minus_1.saturating_sub(1i64 << (n + 1 - format.digits));
        }
    }
    to
}

/// One `uniform_real_distribution<double>(from, to)` draw.
///
/// `multinomial`'s with-replacement kernel constructs the distribution *inside*
/// its per-sample loop rather than filling a buffer, so it needs the single-draw
/// form; the vector fills above are the wrong shape of API for it, not merely a
/// slower one. Two 32-bit words per call, high word first.
pub fn uniform_sample_f64(gen: &mut CpuGenerator, from: f64, to: f64) -> f64 {
    uniform_real_f64(gen.random64(), from, to)
}

/// `at::exponential_distribution<double>::operator()`.
///
/// `exponential_kernel` (`DistributionTemplates.h:336-343`) is a
/// `cpu_serial_kernel` that instantiates `exponential_distribution<double>` for
/// every dtype, exactly as `normal_kernel`'s path B does -- so a `float16`
/// tensor consumes 64-bit uniforms here too and only rounds at the very end.
///
/// The transformation is `TransformationHelper.h:129-145`, and the branch that
/// matters is the one this build does *not* take: the CUDA arm clamps the log
/// away from zero, the CPU arm is a plain `-1/lambda * log1p(-val)`. Writing
/// `log(1 - val)` instead would agree to about fifteen digits and disagree in
/// the last bits -- enough to move a sampled token when two categories are
/// close, which is the only place the difference would ever be noticed.
#[inline]
fn exponential_sample_f64(gen: &mut CpuGenerator, lambda: f64) -> f64 {
    let val = uniform_real_f64(gen.random64(), 0.0, 1.0);
    (-1.0f64 / lambda) * (-val).ln_1p()
}

/// `exponential_` over a whole tensor, in the order the serial kernel walks it.
///
/// This exists for `aten.multinomial.default`, whose fast path is
/// `empty_like(self).exponential_(1)` followed by an argmax of `self / q`
/// (docs/models/SAMPLING.md §2). `aten.exponential_` itself is deliberately not
/// implemented: nothing measured calls it directly, and advertising an op this
/// shim has never been asked for is the direction docs/design/TORCH_C.md §1 refuses.
pub fn exponential_serial(gen: &mut CpuGenerator, size: usize, lambda: f64) -> Vec<f64> {
    (0..size)
        .map(|_| exponential_sample_f64(gen, lambda))
        .collect()
}

/// The first largest of `p / q` over a row, `q` drawn as `exponential_serial` does and
/// narrowed to `f32`: `multinomial` for one sample.
///
/// Every element draws, so that the stream goes on as upstream's. The logarithm is
/// skipped where it cannot matter: zero over anything but a zero draw is zero, and after
/// top-k nearly all of the row is zero. Zero over a zero draw is NaN, which is largest.
pub fn pick_one(gen: &mut CpuGenerator, row: &[f32]) -> usize {
    let (mut best, mut at, mut nan) = (f32::NEG_INFINITY, 0, None);
    for (i, &p) in row.iter().enumerate() {
        let val = uniform_real_f64(gen.random64(), 0.0, 1.0);
        // -ln(1 - val) is at least val, so p / val is a bound; the margin is for `f32`.
        if f64::from(p) < f64::from(best) * val * (1.0 - 1e-6) {
            continue;
        }
        let ratio = if p == 0.0 && val != 0.0 { 0.0 } else { p / (-((-val).ln_1p())) as f32 };
        if ratio.is_nan() {
            nan.get_or_insert(i);
        } else if ratio > best {
            (best, at) = (ratio, i);
        }
    }
    nan.unwrap_or(at)
}

// ---------------------------------------------------------------------------
// Seeding, as `torch.default_generator` sees it
// ---------------------------------------------------------------------------

/// `torch.manual_seed`'s remap of a negative seed, from its own docstring:
/// "Negative inputs are remapped to positive values with the formula
/// `0xffff_ffff_ffff_ffff + seed`".
///
/// **The docstring is off by one and this follows the measurement, not the
/// docstring.** On torch 2.13.0 `manual_seed(-1)` reports `initial_seed()` =
/// 18446744073709551615 (2^64 - 1), `-5` gives ...611, `-2^63` gives 2^63: the
/// seed is reinterpreted as a uint64, i.e. `2^64 + seed`. The docstring's
/// formula gave 2^64 - 2 for `-1`; found by `test_cbwalls.py` comparing a
/// negative-seeded `torch.Generator()` with upstream's.
pub fn normalise_seed(seed: i128) -> Option<u64> {
    let value = if seed < 0 {
        if seed < i64::MIN as i128 {
            return None;
        }
        (1i128 << 64) + seed
    } else {
        seed
    };
    u64::try_from(value).ok()
}

pub fn register(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;

    /// Behind `torch.default_generator.manual_seed(...)`; see
    /// `bootstrap.py::_install_default_generator`.
    #[pyfunction]
    #[pyo3(name = "_shim_manual_seed")]
    fn shim_manual_seed(seed: i128) -> PyResult<u64> {
        let seed = normalise_seed(seed).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Overflow when unpacking long: {seed} is outside the inclusive range \
                 [-0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff]"
            ))
        })?;
        let mut gen = default_generator();
        gen.set_current_seed(seed);
        Ok(seed)
    }

    /// `torch.initial_seed()`.
    #[pyfunction]
    #[pyo3(name = "_shim_initial_seed")]
    fn shim_initial_seed() -> u64 {
        default_generator().current_seed()
    }

    /// `torch.seed()` -- reseed non-deterministically and report the seed used.
    #[pyfunction]
    #[pyo3(name = "_shim_reseed")]
    fn shim_reseed() -> u64 {
        let seed = nondeterministic_seed();
        default_generator().set_current_seed(seed);
        seed
    }

    /// `torch.Generator()` -- a new independent stream; returns its id.
    #[pyfunction]
    #[pyo3(name = "_shim_gen_new")]
    fn shim_gen_new() -> u64 {
        stream_new(DEFAULT_GENERATOR_SEED)
    }

    #[pyfunction]
    #[pyo3(name = "_shim_gen_free")]
    fn shim_gen_free(id: u64) {
        stream_free(id);
    }

    /// `Generator.manual_seed(seed)` on stream `id`; same seed remap as the
    /// default generator's, same refusal outside the 64-bit range.
    #[pyfunction]
    #[pyo3(name = "_shim_gen_manual_seed")]
    fn shim_gen_manual_seed(id: u64, seed: i128) -> PyResult<u64> {
        let seed = normalise_seed(seed).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Overflow when unpacking long: {seed} is outside the inclusive range \
                 [-0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff]"
            ))
        })?;
        stream(Some(id)).set_current_seed(seed);
        Ok(seed)
    }

    #[pyfunction]
    #[pyo3(name = "_shim_gen_initial_seed")]
    fn shim_gen_initial_seed(id: u64) -> u64 {
        stream(Some(id)).current_seed()
    }

    #[pyfunction]
    #[pyo3(name = "_shim_gen_reseed")]
    fn shim_gen_reseed(id: u64) -> u64 {
        let seed = nondeterministic_seed();
        stream(Some(id)).set_current_seed(seed);
        seed
    }

    /// `Generator.get_state()` on stream `id`, or on the default generator
    /// when `id` is `None`: upstream's 5056-byte blob (`state_bytes`).
    #[pyfunction]
    #[pyo3(name = "_shim_gen_get_state", signature = (id=None))]
    fn shim_gen_get_state(py: Python<'_>, id: Option<u64>) -> Bound<'_, pyo3::types::PyBytes> {
        let bytes = stream(id).state_bytes();
        pyo3::types::PyBytes::new(py, &bytes)
    }

    /// `Generator.set_state(blob)`; the bootstrap has checked the tensor.
    #[pyfunction]
    #[pyo3(name = "_shim_gen_set_state", signature = (blob, id=None))]
    fn shim_gen_set_state(blob: &[u8], id: Option<u64>) -> PyResult<()> {
        stream(id)
            .set_state_bytes(blob)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    m.add_function(wrap_pyfunction!(shim_gen_get_state, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_set_state, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_new, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_free, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_initial_seed, m)?)?;
    m.add_function(wrap_pyfunction!(shim_gen_reseed, m)?)?;
    m.add_function(wrap_pyfunction!(shim_manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(shim_initial_seed, m)?)?;
    m.add_function(wrap_pyfunction!(shim_reseed, m)?)?;
    Ok(())
}

#[cfg(test)]
mod stream_lifetime_tests {
    use super::*;

    /// #76: a kernel's guard must keep its stream alive when the Python side
    /// frees the generator mid-draw. Freeing, then allocating same-sized
    /// streams with other seeds, is how the old `Box::leak`/`Box::from_raw`
    /// scheme let the guard read another generator's state.
    #[test]
    fn a_live_guard_keeps_drawing_its_own_stream_after_stream_free() {
        let seed = 12345;
        let id = stream_new(seed);
        let mut guard = stream(Some(id));
        stream_free(id);
        let others: Vec<u64> = (0..256).map(|i| stream_new(1_000_000 + i)).collect();
        let mut reference = CpuGenerator::new(seed);
        for _ in 0..64 {
            assert_eq!(guard.random64(), reference.random64(), "guard drew from a reused allocation");
        }
        drop(guard);
        for o in others {
            stream_free(o);
        }
    }
}
