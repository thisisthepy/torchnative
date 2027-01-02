//! Integers of 2, 4 or 8 bits, packed row by row in a file (issue #630): how
//! Gemma's QAT checkpoints store their weights. They are read where they lie.
//!
//! A product with 8-bit integers splits them once into those for the first, the
//! second, ... value of a byte. Then 16 bytes of a row are, shifted and masked,
//! a register for each, and the row is read from front to back as it is stored.

use std::sync::atomic::{AtomicU8, Ordering};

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

    /// What multiplied two or more rows last, in any thread: as `kernel`, `gemm`, or `None`.
    #[staticmethod]
    fn ran() -> Option<&'static str> {
        match RAN.load(Ordering::Relaxed) {
            0 => None,
            1 => Some("plain"),
            2 => Some("sdot"),
            3 => Some("smmla"),
            _ => Some("gemm"),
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
    /// after the other. Exact: at most 2^14 times the columns. `finish(at, part)`
    /// is given each part of an output row once its sums are there, from column `at` on.
    pub(crate) fn multiply(&self, x: &[i8], finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
        let (parts, width) = (8 / self.bits, self.cols * self.bits / 8);
        let count = x.len() / self.cols;
        #[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
        if crate::product::dense_rows(GEMM_FROM).is_some_and(|rows| rows != 0 && count >= rows) && self.exact_in_floats(x) {
            RAN.store(4, Ordering::Relaxed);
            return self.multiply_as_floats(x, finish);
        }
        #[cfg(target_arch = "aarch64")]
        if count >= PANEL && matrix_product() && width.is_multiple_of(16) {
            RAN.store(3, Ordering::Relaxed);
            return self.multiply_panels(x, finish);
        }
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
        // rows of `x`, eight values of one and eight of the other in turn. A third
        // row is woven with zeros; one that is left alone is not worth it.
        let woven = if matrix_product() && width.is_multiple_of(16) {
            let rows = if count % AT_ONCE == 1 { count - 1 } else { count };
            let mut woven = vec![0i8; rows.next_multiple_of(2) * self.cols];
            for (woven, x) in woven.chunks_exact_mut(2 * self.cols).zip(split[..rows * self.cols].chunks(2 * self.cols)) {
                for (second, x) in x.chunks_exact(self.cols).enumerate() {
                    for (to, x) in woven.chunks_exact_mut(16).zip(x.chunks_exact(8)) {
                        to[8 * second..][..8].copy_from_slice(x);
                    }
                }
            }
            woven
        } else {
            Vec::new()
        };

        if count > 1 {
            let ran = if !woven.is_empty() { 3 } else if dot_product() { 2 } else { 1 };
            RAN.store(ran, Ordering::Relaxed);
        }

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
                if let Some(woven) = woven.get(first * self.cols..(first + many.next_multiple_of(2)) * self.cols) {
                    while row + 2 <= end {
                        let sums = self.pairs(&self.map[row * width..(row + 2) * width], woven);
                        for (i, sums) in sums[..many].iter().enumerate() {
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
            let (from, to) = (start * UNIT, self.rows.min(end * UNIT));
            for i in 0..count {
                // SAFETY: as in `put`: these columns are this thread's.
                finish(from, unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(i * self.rows + from), to - from) });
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

    /// Whether every sum on the way to a product with `x` is an integer that a float holds,
    /// in whatever order it is added up: none is above 2^24.
    #[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
    fn exact_in_floats(&self, x: &[i8]) -> bool {
        let most = (1u32 << 24) >> (self.bits - 1);
        // No row that is short enough can be too large.
        self.cols as u32 <= most >> 7
            || x.chunks_exact(self.cols).all(|x| x.iter().map(|x| x.unsigned_abs() as u32).sum::<u32>() <= most)
    }

    /// `multiply` by Accelerate's float GEMM, which Apple's matrix unit runs: the same bits
    /// where `exact_in_floats` holds, and for a long prompt in a fraction of the time.
    #[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
    fn multiply_as_floats(&self, x: &[i8], finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
        let mut floats = vec![0f32; x.len()];
        crate::host_rows::split_out(&mut floats, self.cols, SPLIT_FROM, |row, out| {
            out.iter_mut().zip(&x[row * self.cols..]).for_each(|(out, &x)| *out = x as f32);
        });
        let mut out = crate::product::multiply_tiles(&floats, self.rows, self.cols, |row, from, width, tile| {
            for (row, out) in (row..).zip(tile.chunks_exact_mut(width)) {
                self.unpack(row, from, out);
            }
            Ok(())
        })
        .expect("unpacking does not fail");
        crate::host_rows::split_out_of(&mut out, self.rows, |_, row| {
            // A sum of zeros may be -0.0, which no integer is.
            row.iter_mut().for_each(|out| *out += 0.0);
            finish(0, row);
        });
        out
    }

    /// `multiply` for a prompt. Rows of `x` lie in panels of [`PANEL`], and four rows
    /// of the table are taken apart once for all of them, [`DEPTH`] columns at a time,
    /// so that these and a panel stay in the first cache.
    ///
    /// The columns are not in their order, but in the one a register of the table has
    /// them: of each 16 bytes, the first value of every byte, then the second ...
    #[cfg(target_arch = "aarch64")]
    fn multiply_panels(&self, x: &[i8], finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
        let (parts, width) = (8 / self.bits, self.cols * self.bits / 8);
        let (count, cols, rows) = (x.len() / self.cols, self.cols, self.rows);
        let panels = count.div_ceil(PANEL);
        let mut packed = vec![0i8; panels * PANEL * cols];
        crate::host_rows::split_out_of(&mut packed, PANEL * cols, |panel, to| {
            for (row, x) in x[panel * PANEL * cols..].chunks_exact(cols).take(PANEL).enumerate() {
                for (chunk, x) in x.chunks_exact(16 * parts).enumerate() {
                    for part in 0..parts {
                        for half in 0..2 {
                            let to = &mut to[((chunk * parts + part) * 2 + half) * 8 * PANEL + 8 * row..][..8];
                            for (i, to) in to.iter_mut().enumerate() {
                                *to = x[(8 * half + i) * parts + part];
                            }
                        }
                    }
                }
            }
        });
        let added = if self.bits == 8 { 0 } else { 1i32 << (self.bits - 1) };
        let less: Vec<i32> = x.chunks_exact(cols).map(|x| added * x.iter().map(|&x| x as i32).sum::<i32>()).collect();

        let mut out = vec![0f32; count * rows];
        let base = out.as_mut_ptr() as usize;
        let run = |start: usize, end: usize| {
            let (from, to) = (start * UNIT, rows.min(end * UNIT));
            let mut apart = vec![0i8; AT_ONCE * DEPTH.min(cols)];
            let mut sums = vec![[[0i32; AT_ONCE]; PANEL]; panels];
            for first in (from..to).step_by(AT_ONCE) {
                sums.fill([[0; AT_ONCE]; PANEL]);
                for column in (0..cols).step_by(DEPTH) {
                    let depth = DEPTH.min(cols - column);
                    // Past the last row it is taken again, and its sums are left.
                    let of = |i: usize| {
                        let at = (first + i).min(rows - 1) * width + column * self.bits / 8;
                        &self.map[at..at + depth * self.bits / 8]
                    };
                    let apart = &mut apart[..AT_ONCE * depth];
                    // SAFETY: the CPU has the instructions.
                    unsafe {
                        match self.bits {
                            2 => neon::take_apart::<2, 4>(std::array::from_fn(of), apart),
                            4 => neon::take_apart::<4, 2>(std::array::from_fn(of), apart),
                            _ => neon::take_apart::<8, 1>(std::array::from_fn(of), apart),
                        }
                        for (panel, sums) in sums.iter_mut().enumerate() {
                            neon::panel(apart, &packed[PANEL * (panel * cols + column)..][..PANEL * depth], sums);
                        }
                    }
                }
                for (i, (sums, less)) in sums.iter().flatten().zip(&less).enumerate() {
                    for (row, sum) in (first..to.min(first + AT_ONCE)).zip(sums) {
                        // SAFETY: `i < count`, `row < rows`, and only this thread has `row`.
                        unsafe { *(base as *mut f32).add(i * rows + row) = (sum - less) as f32 };
                    }
                }
            }
            for i in 0..count {
                // SAFETY: as above.
                finish(from, unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(i * rows + from), to - from) });
            }
        };
        crate::host_rows::for_units(rows.div_ceil(UNIT), run);
        out
    }

    /// `multiply` of floats: they are not rounded to 8 bits, but to steps of a 16256th
    /// of the largest value of their row, `128 * high + low` with 8 bits in each.
    pub(crate) fn multiply_floats(&self, x: &[f32], finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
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
        let sums = self.multiply(&halves, |_, _| ());
        const PART: usize = 1 << 10;
        let mut out = vec![0f32; sums.len() / 2];
        for ((out, sums), step) in out.chunks_exact_mut(self.rows).zip(sums.chunks_exact(2 * self.rows)).zip(steps) {
            let (high, low) = sums.split_at(self.rows);
            crate::host_rows::split_out(out, PART, 1 << 14, |part, out| {
                let at = part * PART;
                for ((out, high), low) in out.iter_mut().zip(&high[at..]).zip(&low[at..]) {
                    *out = (128.0 * high + low) * step;
                }
                finish(at, out);
            });
        }
        out
    }

    /// Two rows of the table by each of the two or four ([`AT_ONCE`]) rows of `x`, woven as `multiply` does it.
    #[cfg(target_arch = "aarch64")]
    fn pairs(&self, rows: &[u8], x: &[i8]) -> [[i32; 2]; AT_ONCE] {
        assert!(matrix_product());
        // SAFETY: the CPU has the instruction.
        unsafe {
            match (self.bits, x.len() / self.cols) {
                (2, AT_ONCE) => neon::pairs::<2, 4, 2>(rows, x),
                (4, AT_ONCE) => neon::pairs::<4, 2, 2>(rows, x),
                (_, AT_ONCE) => neon::pairs::<8, 1, 2>(rows, x),
                (2, _) => neon::pairs::<2, 4, 1>(rows, x),
                (4, _) => neon::pairs::<4, 2, 1>(rows, x),
                _ => neon::pairs::<8, 1, 1>(rows, x),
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
        self.unpack(at, 0, out);
    }

    /// The values of row `at` from `from` on, both that and their number whole bytes.
    fn unpack(&self, at: usize, from: usize, out: &mut [f32]) {
        let start = (at * self.cols + from) * self.bits / 8;
        let row = &self.map[start..start + out.len() * self.bits / 8];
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

/// Rows of the input in a panel of `multiply_panels`, which takes that many or more.
#[cfg(target_arch = "aarch64")]
const PANEL: usize = 8;

/// Columns that `multiply_panels` takes together: 20 kB of a panel and 10 kB of the
/// table. A multiple of the 64 values that 16 bytes hold at most.
#[cfg(target_arch = "aarch64")]
const DEPTH: usize = 2560;

/// For `_PackedIntegers.ran`.
static RAN: AtomicU8 = AtomicU8::new(0);

/// Rows of the table that a thread takes together: the outputs of a cache line.
const UNIT: usize = 16;

/// Rows of `x` from which Apple's float GEMM is the faster one, on an M1 with 4 threads; with 1 it is
/// at 32 already. The bits are the same, so nothing but time depends on it.
#[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
const GEMM_FROM: usize = 64;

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
    use super::{tail, AT_ONCE, PANEL};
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

    /// Two rows by `PAIRS` times two rows of `x`, woven: `out[i]` is row `i` of `x` by each of the two.
    #[target_feature(enable = "dotprod,i8mm")]
    pub(super) fn pairs<const BITS: usize, const PARTS: usize, const PAIRS: usize>(rows: &[u8], x: &[i8]) -> [[i32; 2]; AT_ONCE] {
        let width = rows.len() / 2;
        assert!(width.is_multiple_of(16) && x.len() == 2 * PAIRS * PARTS * width && 2 * PAIRS <= AT_ONCE);
        let mut sets = [[[vdupq_n_s32(0); 2]; PAIRS]; PARTS];
        for at in (0..width).step_by(16) {
            // SAFETY: 16 bytes from `at + 16 <= width` on of both rows, and twice as many of each woven part.
            unsafe {
                let one = vreinterpretq_u64_u8(vld1q_u8(rows.as_ptr().add(at)));
                let two = vreinterpretq_u64_u8(vld1q_u8(rows.as_ptr().add(width + at)));
                // Woven before they are taken apart: once for all the parts.
                for (half, both) in [vzip1q_u64(one, two), vzip2q_u64(one, two)].into_iter().enumerate() {
                    let values = values::<BITS, PARTS>(vreinterpretq_u8_u64(both));
                    for (part, acc) in sets.iter_mut().enumerate() {
                        for (pair, acc) in acc.iter_mut().enumerate() {
                            let x = x.as_ptr().add(2 * ((pair * PARTS + part) * width + at) + 16 * half);
                            acc[half] = smmla(acc[half], vld1q_s8(x), values[part]);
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

    /// The values of the same columns of four rows, in the order of `multiply_panels`:
    /// eight of the first row, eight of the second ..., then the next eight of each.
    #[target_feature(enable = "dotprod")]
    pub(super) fn take_apart<const BITS: usize, const PARTS: usize>(rows: [&[u8]; AT_ONCE], out: &mut [i8]) {
        let width = rows[0].len();
        assert!(width.is_multiple_of(16) && rows.iter().all(|row| row.len() == width) && out.len() == AT_ONCE * PARTS * width);
        for at in (0..width).step_by(16) {
            // SAFETY: 16 bytes from `at + 16 <= width` on of each row, and 64 times `PARTS` of `out` for them.
            unsafe {
                let row = |i: usize| vreinterpretq_u64_u8(vld1q_u8(rows[i].as_ptr().add(at)));
                for (pair, (one, two)) in [(row(0), row(1)), (row(2), row(3))].into_iter().enumerate() {
                    for (half, both) in [vzip1q_u64(one, two), vzip2q_u64(one, two)].into_iter().enumerate() {
                        for (part, values) in values::<BITS, PARTS>(vreinterpretq_u8_u64(both)).into_iter().enumerate() {
                            vst1q_s8(out.as_mut_ptr().add(4 * PARTS * at + 64 * part + 32 * half + 16 * pair), values);
                        }
                    }
                }
            }
        }
    }

    /// Adds the products of a panel's rows with the four rows `take_apart` gave.
    #[target_feature(enable = "dotprod,i8mm")]
    pub(super) fn panel(rows: &[i8], x: &[i8], sums: &mut [[i32; AT_ONCE]; PANEL]) {
        assert!(rows.len().is_multiple_of(8 * AT_ONCE) && x.len() * AT_ONCE == rows.len() * PANEL);
        let mut acc = [[vdupq_n_s32(0); AT_ONCE / 2]; PANEL / 2];
        for (rows, x) in rows.chunks_exact(8 * AT_ONCE).zip(x.chunks_exact(8 * PANEL)) {
            // SAFETY: two registers of `rows` and four of `x`.
            unsafe {
                let rows = [vld1q_s8(rows.as_ptr()), vld1q_s8(rows.as_ptr().add(16))];
                for (i, acc) in acc.iter_mut().enumerate() {
                    let x = vld1q_s8(x.as_ptr().add(16 * i));
                    for (acc, rows) in acc.iter_mut().zip(rows) {
                        *acc = smmla(*acc, x, rows);
                    }
                }
            }
        }
        for (i, acc) in acc.into_iter().enumerate() {
            for (j, acc) in acc.into_iter().enumerate() {
                // One row of `x` by both rows, then the other.
                let mut four = [0i32; 4];
                // SAFETY: four values.
                unsafe { vst1q_s32(four.as_mut_ptr(), acc) };
                for (k, sum) in four.into_iter().enumerate() {
                    sums[2 * i + k / 2][2 * j + k % 2] += sum;
                }
            }
        }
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
