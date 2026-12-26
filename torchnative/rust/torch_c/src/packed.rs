//! Integers of 2, 4 or 8 bits, packed row by row in a file (issue #630): how
//! Gemma's QAT checkpoints store their weights. They are read where they lie.
//!
//! A product with 8-bit integers splits them once into those for the first, the
//! second, ... value of a byte. Then 16 bytes of a row are, shifted and masked,
//! a register for each, and the row is read from front to back as it is stored.

use pyo3::prelude::*;

/// `_C._PackedIntegers(path, offset, (rows, columns), bits)`: a private, read-only
/// mapping of a part of a file. A value of 2 or 4 bits is stored with half of
/// its range added, the first of a byte in its lowest bits; one of 8 bits is an
/// `i8`. `_C._quantized_embedding` takes it as a table: a token of Gemma 4 E4B
/// reads 3 kB of 832 MB (`by_row`). `_C._quantized_linear_srq` takes it as a weight.
#[pyclass(name = "_PackedIntegers", module = "torch._C", frozen)]
pub(crate) struct PackedIntegers {
    map: memmap2::Mmap,
    rows: usize,
    cols: usize,
    bits: usize,
}

#[pymethods]
impl PackedIntegers {
    #[new]
    #[pyo3(signature = (path, offset, shape, bits, by_row = true))]
    fn new(path: std::path::PathBuf, offset: u64, shape: (usize, usize), bits: usize, by_row: bool) -> PyResult<Self> {
        const OP: &str = "torch._C._PackedIntegers";
        let bad = |text: String| pyo3::exceptions::PyValueError::new_err(format!("{OP}: {text}"));
        let (rows, cols) = shape;
        if !matches!(bits, 2 | 4 | 8) || !(cols * bits).is_multiple_of(8) || rows * cols == 0 {
            return Err(bad(format!("{rows} rows of {cols} values of {bits} bits")));
        }
        let len = rows * cols * bits / 8;
        let file = std::fs::File::open(&path)?;
        if offset + len as u64 > file.metadata()?.len() {
            return Err(bad(format!("{len} bytes from {offset} reach past the end of {}", path.display())));
        }
        // SAFETY: as for a mapped checkpoint (`storage.rs`): the file must not be
        // truncated while the table lives.
        let map = unsafe { memmap2::MmapOptions::new().offset(offset).len(len).map(&file) }?;
        // Neighbouring rows have nothing to do with each other.
        #[cfg(unix)]
        if by_row {
            let _ = map.advise(memmap2::Advice::Random);
        }
        #[cfg(not(unix))]
        let _ = by_row;
        Ok(Self { map, rows, cols, bits })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// What multiplies several rows here: `smmla`, `sdot`, or `plain` code, which is slow.
    #[staticmethod]
    fn kernel() -> &'static str {
        match (matrix_product(), dot_product()) {
            (true, _) => "smmla",
            (_, true) => "sdot",
            _ => "plain",
        }
    }

    /// Itself: nothing in it changes.
    fn __deepcopy__(slf: Py<Self>, _memo: Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    #[getter]
    fn bits(&self) -> usize {
        self.bits
    }
}

impl PackedIntegers {
    pub(crate) fn nbytes(&self) -> usize {
        self.map.len()
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The products of each row of `x` with each row of the table, a row of `x`
    /// after the other. Exact: at most 2^14 times the columns.
    pub(crate) fn multiply(&self, x: &[i8]) -> Vec<f32> {
        let (parts, width) = (8 / self.bits, self.cols * self.bits / 8);
        let count = x.len() / self.cols;
        // Values `i * parts + part` of a row of `x` side by side, for each `part`.
        let mut split = vec![0i8; x.len()];
        for (split, x) in split.chunks_exact_mut(self.cols).zip(x.chunks_exact(self.cols)) {
            for (part, split) in split.chunks_exact_mut(width).enumerate() {
                split.iter_mut().zip(x[part..].iter().step_by(parts)).for_each(|(to, &x)| *to = x);
            }
        }
        // What was added to a value of the table is taken off the sum.
        let added = if self.bits == 8 { 0 } else { 1i32 << (self.bits - 1) };
        let less: Vec<i32> = x.chunks_exact(self.cols).map(|x| added * x.iter().map(|&x| x as i32).sum::<i32>()).collect();

        // For SMMLA, whose operands are two rows of eight values: each part of two
        // rows of `x`, eight values of one and eight of the other in turn.
        let woven = if matrix_product() && width.is_multiple_of(16) {
            let mut woven = vec![0i8; count / AT_ONCE * AT_ONCE * self.cols];
            for (woven, x) in woven.chunks_exact_mut(2 * self.cols).zip(split.chunks_exact(2 * self.cols)) {
                let (one, two) = x.split_at(self.cols);
                for ((to, one), two) in woven.chunks_exact_mut(16).zip(one.chunks_exact(8)).zip(two.chunks_exact(8)) {
                    to[..8].copy_from_slice(one);
                    to[8..].copy_from_slice(two);
                }
            }
            woven
        } else {
            Vec::new()
        };

        let mut out = vec![0f32; count * self.rows];
        let base = out.as_mut_ptr() as usize;
        let put = |i: usize, row: usize, sum: i32| {
            // SAFETY: `i < count` and `row < self.rows`, and only the thread that has `row` writes there.
            unsafe { *(base as *mut f32).add(i * self.rows + row) = (sum - less[i]) as f32 };
        };
        let run = |start: usize, end: usize| {
            for first in (0..count).step_by(AT_ONCE) {
                let many = AT_ONCE.min(count - first);
                let x = &split[first * self.cols..(first + many) * self.cols];
                let (mut row, end) = (start * UNIT, self.rows.min(end * UNIT));
                if let Some(woven) = woven.get(first * self.cols..(first + AT_ONCE) * self.cols) {
                    while row + 2 <= end {
                        let sums = self.pairs(&self.map[row * width..(row + 2) * width], woven);
                        for (i, sums) in sums.iter().enumerate() {
                            put(first + i, row, sums[0]);
                            put(first + i, row + 1, sums[1]);
                        }
                        row += 2;
                    }
                }
                for row in row..end {
                    let sums = self.sums(&self.map[row * width..(row + 1) * width], x);
                    for (i, &sum) in sums[..many].iter().enumerate() {
                        put(first + i, row, sum);
                    }
                }
            }
        };
        let units = self.rows.div_ceil(UNIT);
        if count * self.map.len() < SPLIT_FROM {
            run(0, units);
        } else {
            crate::host_rows::for_units(units, run);
        }
        out
    }

    /// `multiply` of floats: they are not rounded to 8 bits, but to steps of a 16256th
    /// of the largest value of their row, `128 * high + low` with 8 bits in each.
    pub(crate) fn multiply_floats(&self, x: &[f32]) -> Vec<f32> {
        const LARGEST: f32 = 127.0 * 128.0;
        let mut halves = vec![0i8; 2 * x.len()];
        let mut steps = Vec::with_capacity(x.len() / self.cols);
        for (halves, x) in halves.chunks_exact_mut(2 * self.cols).zip(x.chunks_exact(self.cols)) {
            let largest = x.iter().fold(0f32, |largest, x| largest.max(x.abs()));
            // A value that is no number has to be seen in the result.
            let finite = largest.is_finite() && !x.iter().any(|x| x.is_nan());
            let step = if !finite { f32::NAN } else if largest == 0.0 { 1.0 } else { largest / LARGEST };
            let (high, low) = halves.split_at_mut(self.cols);
            for ((x, high), low) in x.iter().zip(high).zip(low) {
                let value = (x / step).round_ties_even() as i32;
                *high = ((value + 64) >> 7) as i8;
                *low = (value - ((value + 64) >> 7) * 128) as i8;
            }
            steps.push(step);
        }
        let sums = self.multiply(&halves);
        let mut out = Vec::with_capacity(sums.len() / 2);
        for (sums, step) in sums.chunks_exact(2 * self.rows).zip(steps) {
            let (high, low) = sums.split_at(self.rows);
            out.extend(high.iter().zip(low).map(|(high, low)| (128.0 * high + low) * step));
        }
        out
    }

    /// Two rows of the table by each of [`AT_ONCE`] rows of `x`, woven as `multiply` does it.
    #[cfg(target_arch = "aarch64")]
    fn pairs(&self, rows: &[u8], x: &[i8]) -> [[i32; 2]; AT_ONCE] {
        assert!(matrix_product());
        // SAFETY: the CPU has the instruction.
        unsafe {
            match self.bits {
                2 => neon::pairs::<2, 4>(rows, x),
                4 => neon::pairs::<4, 2>(rows, x),
                _ => neon::pairs::<8, 1>(rows, x),
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn pairs(&self, _: &[u8], _: &[i8]) -> [[i32; 2]; AT_ONCE] {
        unreachable!("only where there is a matrix product")
    }

    /// `row` by each of the up to [`AT_ONCE`] rows of `x`, split as `multiply` does it.
    fn sums(&self, row: &[u8], x: &[i8]) -> [i32; AT_ONCE] {
        #[cfg(target_arch = "aarch64")]
        if dot_product() {
            // SAFETY: the CPU has the instruction.
            return unsafe {
                match (self.bits, x.len() / self.cols) {
                    (2, AT_ONCE) => neon::sums::<2, 4, AT_ONCE, 1>(row, x),
                    (4, AT_ONCE) => neon::sums::<4, 2, AT_ONCE, 2>(row, x),
                    (8, AT_ONCE) => neon::sums::<8, 1, AT_ONCE, 4>(row, x),
                    (2, 2) => neon::sums::<2, 4, 2, 1>(row, x),
                    (4, 2) => neon::sums::<4, 2, 2, 2>(row, x),
                    (8, 2) => neon::sums::<8, 1, 2, 4>(row, x),
                    (2, _) => neon::each::<2, 4, 2>(row, x),
                    (4, _) => neon::each::<4, 2, 4>(row, x),
                    _ => neon::each::<8, 1, 8>(row, x),
                }
            };
        }
        let mut out = [0; AT_ONCE];
        for (out, x) in out.iter_mut().zip(x.chunks_exact(self.cols)) {
            *out = tail(self.bits, row, x, 0);
        }
        out
    }

    /// The values of row `at` as floats, which hold them exactly.
    pub(crate) fn unpack_row(&self, at: usize, out: &mut [f32]) {
        let width = self.cols * self.bits / 8;
        let row = &self.map[at * width..(at + 1) * width];
        match self.bits {
            8 => out.iter_mut().zip(row).for_each(|(out, &v)| *out = v as i8 as f32),
            4 => {
                for (out, &v) in out.chunks_exact_mut(2).zip(row) {
                    out[0] = (v & 15) as f32 - 8.0;
                    out[1] = (v >> 4) as f32 - 8.0;
                }
            }
            _ => {
                for (out, &v) in out.chunks_exact_mut(4).zip(row) {
                    for (i, out) in out.iter_mut().enumerate() {
                        *out = (v >> (2 * i) & 3) as f32 - 2.0;
                    }
                }
            }
        }
    }
}

/// Rows of `x` that are multiplied side by side.
const AT_ONCE: usize = 4;

/// Rows of the table that a thread takes together: the outputs of a cache line.
const UNIT: usize = 16;

/// Bytes read from which a product is split over the threads.
const SPLIT_FROM: usize = 1 << 16;

fn dot_product() -> bool {
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// `TORCHNATIVE_I8MM=0` turns it off, as for blocks.
fn matrix_product() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return *ON.get_or_init(|| {
            dot_product()
                && std::arch::is_aarch64_feature_detected!("i8mm")
                && !matches!(std::env::var("TORCHNATIVE_I8MM").as_deref(), Ok("0"))
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// The sum over the bytes of `row` from `from` on.
fn tail(bits: usize, row: &[u8], x: &[i8], from: usize) -> i32 {
    let mut sum = 0;
    for (part, x) in x.chunks_exact(row.len()).enumerate() {
        for (&v, &x) in row[from..].iter().zip(&x[from..]) {
            let v = if bits == 8 { v as i8 as i32 } else { (v as i32) >> (part * bits) & ((1 << bits) - 1) };
            sum += v * x as i32;
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{tail, AT_ONCE};
    use std::arch::aarch64::*;

    /// `acc` plus the products of four neighbours each: SDOT.
    #[inline]
    #[target_feature(enable = "dotprod")]
    fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: registers only.
        unsafe {
            std::arch::asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc,
                a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack, preserves_flags));
        }
        acc
    }

    /// The values of 16 bytes: `PARTS` registers, not yet less what was added.
    #[inline]
    #[target_feature(enable = "dotprod")]
    fn values<const BITS: usize, const PARTS: usize>(v: uint8x16_t) -> [int8x16_t; PARTS] {
        let mut out = [vreinterpretq_s8_u8(v); PARTS];
        if PARTS > 1 {
            let mask = vdupq_n_u8((1u8 << (BITS % 8)) - 1);
            for (part, out) in out.iter_mut().enumerate() {
                let right = vshlq_u8(v, vdupq_n_s8(-((part * BITS) as i8)));
                *out = vreinterpretq_s8_u8(vandq_u8(right, mask));
            }
        }
        out
    }

    /// `row` by `N` rows of `x`. A sum is ready only after a few steps, so there
    /// are `SETS` of them, which take turns.
    #[target_feature(enable = "dotprod")]
    pub(super) fn sums<const BITS: usize, const PARTS: usize, const N: usize, const SETS: usize>(row: &[u8], x: &[i8]) -> [i32; AT_ONCE] {
        let width = row.len();
        assert_eq!(x.len(), N * PARTS * width);
        let whole = width / 16 * 16;
        let mut sets = [[[vdupq_n_s32(0); PARTS]; N]; SETS];
        let step = |acc: &mut [[int32x4_t; PARTS]; N], at: usize| {
            // SAFETY: 16 bytes from `at + 16 <= width` on, of `row` and of each part of `x`.
            unsafe {
                let values = values::<BITS, PARTS>(vld1q_u8(row.as_ptr().add(at)));
                for (i, acc) in acc.iter_mut().enumerate() {
                    for (part, acc) in acc.iter_mut().enumerate() {
                        let x = vld1q_s8(x.as_ptr().add((i * PARTS + part) * width + at));
                        *acc = sdot(*acc, values[part], x);
                    }
                }
            }
        };
        let turns = whole / (16 * SETS) * (16 * SETS);
        for at in (0..turns).step_by(16 * SETS) {
            for (set, acc) in sets.iter_mut().enumerate() {
                step(acc, at + 16 * set);
            }
        }
        for at in (turns..whole).step_by(16) {
            step(&mut sets[0], at);
        }
        let mut out = [0; AT_ONCE];
        for (i, x) in x.chunks_exact(PARTS * width).enumerate() {
            let sum: i32 = sets.iter().flat_map(|acc| &acc[i]).map(|&acc| vaddvq_s32(acc)).sum();
            out[i] = sum + tail(BITS, row, x, whole);
        }
        out
    }

    /// `acc` plus the products of the two rows of eight in `a` with those in `b`: SMMLA.
    #[inline]
    #[target_feature(enable = "i8mm")]
    fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: registers only.
        unsafe {
            std::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc,
                a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack, preserves_flags));
        }
        acc
    }

    /// Two rows by `AT_ONCE` rows of `x`, woven: `out[i]` is row `i` of `x` by each of the two.
    #[target_feature(enable = "dotprod,i8mm")]
    pub(super) fn pairs<const BITS: usize, const PARTS: usize>(rows: &[u8], x: &[i8]) -> [[i32; 2]; AT_ONCE] {
        const PAIRS: usize = AT_ONCE / 2;
        let width = rows.len() / 2;
        assert!(width.is_multiple_of(16) && x.len() == AT_ONCE * PARTS * width);
        let mut sets = [[[vdupq_n_s32(0); 2]; PAIRS]; PARTS];
        for at in (0..width).step_by(16) {
            // SAFETY: 16 bytes from `at + 16 <= width` on of both rows, and twice as many of each woven part.
            unsafe {
                let one = values::<BITS, PARTS>(vld1q_u8(rows.as_ptr().add(at)));
                let two = values::<BITS, PARTS>(vld1q_u8(rows.as_ptr().add(width + at)));
                for (part, acc) in sets.iter_mut().enumerate() {
                    let (a, b) = (vreinterpretq_s64_s8(one[part]), vreinterpretq_s64_s8(two[part]));
                    let halves = [vreinterpretq_s8_s64(vzip1q_s64(a, b)), vreinterpretq_s8_s64(vzip2q_s64(a, b))];
                    for (pair, acc) in acc.iter_mut().enumerate() {
                        let x = x.as_ptr().add(2 * ((pair * PARTS + part) * width + at));
                        for (half, acc) in acc.iter_mut().enumerate() {
                            *acc = smmla(*acc, vld1q_s8(x.add(16 * half)), halves[half]);
                        }
                    }
                }
            }
        }
        let mut out = [[0; 2]; AT_ONCE];
        for pair in 0..PAIRS {
            // Row 0 of `x` by both rows, then row 1.
            let sum = sets.iter().flat_map(|acc| acc[pair]).fold(vdupq_n_s32(0), |sum, acc| vaddq_s32(sum, acc));
            out[2 * pair] = [vgetq_lane_s32::<0>(sum), vgetq_lane_s32::<1>(sum)];
            out[2 * pair + 1] = [vgetq_lane_s32::<2>(sum), vgetq_lane_s32::<3>(sum)];
        }
        out
    }

    /// `row` by fewer rows of `x` than `AT_ONCE`, one by one.
    #[target_feature(enable = "dotprod")]
    pub(super) fn each<const BITS: usize, const PARTS: usize, const SETS: usize>(row: &[u8], x: &[i8]) -> [i32; AT_ONCE] {
        let mut out = [0; AT_ONCE];
        for (out, x) in out.iter_mut().zip(x.chunks_exact(PARTS * row.len())) {
            *out = sums::<BITS, PARTS, 1, SETS>(row, x)[0];
        }
        out
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PackedIntegers>()
}
