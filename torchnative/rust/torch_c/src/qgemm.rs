//! The many-row block-quantised GEMM of a prefill: Q8_0 / Q4_0 weights against
//! Q8_0 activations, integer dot products (issue #541).
//!
//! candle's QMatMul computes a prefill one (row, column) pair at a time
//! (`vec_dot_4`: four columns, one row), so every weight block is reloaded for
//! every activation row. Here a 4 x 4 tile of (rows, columns) is computed per
//! weight block load: `sdot` on any AArch64 with the dot-product extension, and
//! `smmla` (two rows by two columns per instruction, half the instructions) when
//! the CPU has i8mm, which is decided at run time. The M1 has dotprod and not
//! i8mm; i8mm arrived with ARMv8.6 (M2 and later, Graviton 3, Cortex-A710/X2).
//!
//! **The bits do not depend on the path.** Per (row, column) and per 32-element
//! block the integer sum `isum` is exact on every path. The float part is one
//! fixed sequence per output: `acc = fma(float(isum), d_w * d_x, acc)` over the
//! blocks in order, `d_w * d_x` rounded once to `f32`. The 4 x 4 `sdot` tile, the
//! `smmla` tile and the scalar tail all do exactly that, so the result does not
//! change with the tiling, the thread count or the instruction set. It is not
//! QMatMul's result: candle accumulates four partial lanes per output and adds
//! them at the end, a different rounding sequence. The activation is quantised
//! with candle's own `BlockQ8_0::from_float`, the same blocks QMatMul uses.

use candle_core::quantized::k_quants::{BlockQ8_0, GgmlType};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};

const QK: usize = 32;

/// candle's `BlockQ8_0` / `BlockQ4_0`, read through their `repr(C)` layout: an
/// `f16` scale then 32 signed bytes, or 16 bytes of two 4-bit values each
/// (element `i` in the low nibble of byte `i`, element `i + 16` in the high
/// nibble, both offset by 8).
#[repr(C)]
#[derive(Clone, Copy)]
struct Q8 {
    d: u16,
    qs: [i8; QK],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4 {
    d: u16,
    qs: [u8; QK / 2],
}

const _: () = assert!(std::mem::size_of::<Q8>() == std::mem::size_of::<BlockQ8_0>());
const _: () = assert!(std::mem::size_of::<Q4>() == 18);

#[inline(always)]
fn f16(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// A weight in one of the two formats, as blocks.
enum Weight<'a> {
    Q8(&'a [Q8]),
    Q4(&'a [Q4]),
}

/// Whether this build and CPU can run the kernel at all.
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

pub(crate) fn use_i8mm() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("i8mm")
                && !matches!(std::env::var("TORCHNATIVE_QGEMM_I8MM").as_deref(), Ok("0"))
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// `x @ q.T` for an `(m, k)` float32 host `x`, or `None` when the format, the
/// layout or the CPU is not one this kernel takes.
pub(crate) fn try_qgemm(q: &QTensor, x: &Tensor, m: usize, k: usize, n: usize) -> Option<candle_core::Result<Tensor>> {
    if !available() || k % QK != 0 || m == 0 || n == 0 || !q.device().is_cpu() {
        return None;
    }
    let bytes = q.data().ok()?;
    let kb = k / QK;
    let weight = match q.dtype() {
        GgmlDType::Q8_0 => Weight::Q8(cast::<Q8>(&bytes, n * kb)?),
        GgmlDType::Q4_0 => Weight::Q4(cast::<Q4>(&bytes, n * kb)?),
        _ => return None,
    };
    let x = match x.contiguous().and_then(|x| x.flatten_all()).and_then(|x| x.to_vec1::<f32>()) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let act = quantize_rows(&x, m, k);
    let act: &[Q8] = cast::<Q8>(bytemuck_bytes(&act), m * kb)?;
    let mut out = vec![0f32; m * n];
    let i8mm = use_i8mm();
    run(&weight, act, &mut out, m, n, kb, i8mm);
    Some(Tensor::from_vec(out, (m, n), &Device::Cpu))
}

fn cast<T>(bytes: &[u8], count: usize) -> Option<&[T]> {
    if bytes.len() != count * std::mem::size_of::<T>() || (bytes.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
        return None;
    }
    // SAFETY: length and alignment checked; `T` is plain `repr(C)` bytes.
    Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, count) })
}

fn bytemuck_bytes(blocks: &[BlockQ8_0]) -> &[u8] {
    // SAFETY: `BlockQ8_0` is `repr(C)` plain data.
    unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u8, std::mem::size_of_val(blocks)) }
}

/// Each row of `x` as Q8_0 blocks, by candle's own quantiser, rows split
/// across the pool.
fn quantize_rows(x: &[f32], m: usize, k: usize) -> Vec<BlockQ8_0> {
    let kb = k / QK;
    let mut blocks: Vec<BlockQ8_0> = vec![BlockQ8_0::zeros(); m * kb];
    let pool = candle_core::utils::barrier_pool();
    let parts = pool.n_workers() + 1;
    let per = m.div_ceil(parts);
    let ptr = blocks.as_mut_ptr() as usize;
    pool.execute(|tid| {
        let start = (tid * per).min(m);
        let end = m.min(start + per);
        for r in start..end {
            // SAFETY: each worker writes its own rows of `blocks`.
            let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut BlockQ8_0).add(r * kb), kb) };
            BlockQ8_0::from_float(&x[r * k..(r + 1) * k], dst);
        }
    });
    blocks
}

/// Columns in groups of four split across the pool; every worker walks all
/// rows for its groups, four rows at a time, then the row and column tails.
fn run(w: &Weight<'_>, act: &[Q8], out: &mut [f32], m: usize, n: usize, kb: usize, i8mm: bool) {
    let quads = n / 4;
    let pool = candle_core::utils::barrier_pool();
    let parts = pool.n_workers() + 1;
    let per = quads.div_ceil(parts).max(1);
    let out_ptr = out.as_mut_ptr() as usize;
    pool.execute(|tid| {
        let q0 = (tid * per).min(quads);
        let q1 = quads.min(q0 + per);
        let out = out_ptr as *mut f32;
        // Rows in panels of ROW_PANEL so a panel's activation blocks stay in L1
        // while every column group of this worker passes over them.
        const ROW_PANEL: usize = 64;
        let full = m / 4 * 4;
        let mut p0 = 0;
        while p0 < full {
            let p1 = full.min(p0 + ROW_PANEL);
            for quad in q0..q1 {
                let c = quad * 4;
                let mut r = p0;
                while r < p1 {
                    // SAFETY: workers own disjoint column groups of every row.
                    unsafe { tile(w, act, out, r, c, n, kb, i8mm) };
                    r += 4;
                }
            }
            p0 = p1;
        }
        for quad in q0..q1 {
            let c = quad * 4;
            for rr in full..m {
                for cc in c..c + 4 {
                    // SAFETY: as above.
                    unsafe { *out.add(rr * n + cc) = one(w, act, rr, cc, kb) };
                }
            }
        }
    });
    for r in 0..m {
        for c in quads * 4..n {
            out[r * n + c] = one(w, act, r, c, kb);
        }
    }
}

/// One output, the reference sequence every path must reproduce.
fn one(w: &Weight<'_>, act: &[Q8], r: usize, c: usize, kb: usize) -> f32 {
    let mut acc = 0f32;
    for b in 0..kb {
        let y = &act[r * kb + b];
        let (dw, isum) = match w {
            Weight::Q8(blocks) => {
                let x = &blocks[c * kb + b];
                (f16(x.d), x.qs.iter().zip(y.qs.iter()).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>())
            }
            Weight::Q4(blocks) => {
                let x = &blocks[c * kb + b];
                let mut s = 0i32;
                for i in 0..QK / 2 {
                    let lo = (x.qs[i] & 0x0f) as i32 - 8;
                    let hi = (x.qs[i] >> 4) as i32 - 8;
                    s += lo * y.qs[i] as i32 + hi * y.qs[i + QK / 2] as i32;
                }
                (f16(x.d), s)
            }
        };
        acc = (isum as f32).mul_add(dw * f16(y.d), acc);
    }
    acc
}

/// The 4 x 4 tile at rows `r..r+4`, columns `c..c+4`.
///
/// # Safety
/// `out` must be valid for `m * n` writes, the tile inside it, and no other
/// thread may write the tile.
#[allow(clippy::too_many_arguments)]
unsafe fn tile(w: &Weight<'_>, act: &[Q8], out: *mut f32, r: usize, c: usize, n: usize, kb: usize, i8mm: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        let sums = if i8mm { neon::tile_i8mm(w, act, r, c, kb) } else { neon::tile_sdot(w, act, r, c, kb) };
        for (i, row) in sums.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                *out.add((r + i) * n + c + j) = *v;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..4 {
            for j in 0..4 {
                *out.add((r + i) * n + c + j) = one(w, act, r + i, c + j, kb);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Q8, Weight, QK};
    use core::arch::aarch64::*;

    /// `acc[i][j] = fma(float(isum[i][j]), dw[j] * dy[i], acc[i][j])`, the
    /// reference step, for a 4 x 4 tile of exact integer sums.
    #[inline(always)]
    unsafe fn step(acc: &mut [float32x4_t; 4], isum: [int32x4_t; 4], dw: float32x4_t, dy: [f32; 4]) {
        for i in 0..4 {
            acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(isum[i]), vmulq_n_f32(dw, dy[i]));
        }
    }

    unsafe fn store(acc: [float32x4_t; 4]) -> [[f32; 4]; 4] {
        let mut out = [[0f32; 4]; 4];
        for i in 0..4 {
            vst1q_f32(out[i].as_mut_ptr(), acc[i]);
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        acc
    }

    #[target_feature(enable = "i8mm")]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        acc
    }

    /// Column `c`'s block `b` as two vectors of 16 signed bytes (elements 0..16
    /// and 16..32) and its scale: a plain load for Q8_0, a nibble unpack for Q4_0.
    #[inline(always)]
    unsafe fn wload(w: &Weight<'_>, c: usize, b: usize, kb: usize) -> (int8x16_t, int8x16_t, f32) {
        match w {
            Weight::Q8(blocks) => {
                let x = blocks.get_unchecked(c * kb + b);
                (vld1q_s8(x.qs.as_ptr()), vld1q_s8(x.qs.as_ptr().add(16)), super::f16(x.d))
            }
            Weight::Q4(blocks) => {
                let x = blocks.get_unchecked(c * kb + b);
                let v = vld1q_u8(x.qs.as_ptr());
                let eight = vdupq_n_s8(8);
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0f))), eight);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), eight);
                (lo, hi, super::f16(x.d))
            }
        }
    }

    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn tile_sdot(w: &Weight<'_>, act: &[Q8], r: usize, c: usize, kb: usize) -> [[f32; 4]; 4] {
        let mut acc = [vdupq_n_f32(0.0); 4];
        for b in 0..kb {
            let mut dw = [0f32; 4];
            let mut x = [(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
            for j in 0..4 {
                let (a0, a1, d) = wload(w, c + j, b, kb);
                x[j] = (a0, a1);
                dw[j] = d;
            }
            let mut dy = [0f32; 4];
            let mut isum = [vdupq_n_s32(0); 4];
            for i in 0..4 {
                let y = act.get_unchecked((r + i) * kb + b);
                dy[i] = super::f16(y.d);
                let (y0, y1) = (vld1q_s8(y.qs.as_ptr()), vld1q_s8(y.qs.as_ptr().add(16)));
                let mut p = [vdupq_n_s32(0); 4];
                for j in 0..4 {
                    p[j] = sdot(sdot(vdupq_n_s32(0), x[j].0, y0), x[j].1, y1);
                }
                // Lanes of each product summed to one integer per column: [c0, c1, c2, c3].
                isum[i] = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            }
            step(&mut acc, isum, vld1q_f32(dw.as_ptr()), dy);
        }
        store(acc)
    }

    /// `smmla` multiplies a 2 x 8 row pair by a 2 x 8 column pair into a 2 x 2
    /// block of sums: `[r0.c0, r0.c1, r1.c0, r1.c1]`. A 32-element block is four
    /// such 8-element chunks, accumulated in integers.
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn tile_i8mm(w: &Weight<'_>, act: &[Q8], r: usize, c: usize, kb: usize) -> [[f32; 4]; 4] {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut wq = [[0i8; QK]; 4];
        for b in 0..kb {
            let mut dw = [0f32; 4];
            for j in 0..4 {
                let (a0, a1, d) = wload(w, c + j, b, kb);
                vst1q_s8(wq[j].as_mut_ptr(), a0);
                vst1q_s8(wq[j].as_mut_ptr().add(16), a1);
                dw[j] = d;
            }
            let mut dy = [0f32; 4];
            for i in 0..4 {
                dy[i] = super::f16(act[(r + i) * kb + b].d);
            }
            // blk[rp][cp] = [r(2rp).c(2cp), r(2rp).c(2cp+1), r(2rp+1).c(2cp), r(2rp+1).c(2cp+1)]
            let mut blk = [[vdupq_n_s32(0); 2]; 2];
            for chunk in 0..4 {
                let o = chunk * 8;
                for rp in 0..2 {
                    let a = vcombine_s8(
                        vld1_s8(act[(r + 2 * rp) * kb + b].qs.as_ptr().add(o)),
                        vld1_s8(act[(r + 2 * rp + 1) * kb + b].qs.as_ptr().add(o)),
                    );
                    for cp in 0..2 {
                        let bb = vcombine_s8(vld1_s8(wq[2 * cp].as_ptr().add(o)), vld1_s8(wq[2 * cp + 1].as_ptr().add(o)));
                        blk[rp][cp] = smmla(blk[rp][cp], a, bb);
                    }
                }
            }
            // Rearrange into rows: row 2rp is the low halves of blk[rp][0..2],
            // row 2rp+1 the high halves.
            let mut isum = [vdupq_n_s32(0); 4];
            for rp in 0..2 {
                let (b0, b1) = (vreinterpretq_s64_s32(blk[rp][0]), vreinterpretq_s64_s32(blk[rp][1]));
                isum[2 * rp] = vreinterpretq_s32_s64(vzip1q_s64(b0, b1));
                isum[2 * rp + 1] = vreinterpretq_s32_s64(vzip2q_s64(b0, b1));
            }
            step(&mut acc, isum, vld1q_f32(dw.as_ptr()), dy);
        }
        store(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(n: usize, k: usize, fmt: GgmlDType, seed: u32) -> QTensor {
        let mut s = seed;
        let v: Vec<f32> = (0..n * k)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                ((s >> 8) as f32 / 8388608.0) - 1.0
            })
            .collect();
        let t = Tensor::from_vec(v, (n, k), &Device::Cpu).unwrap();
        QTensor::quantize(&t, fmt).unwrap()
    }

    /// Every path (4 x 4 tiles, row and column tails, any thread split, sdot or
    /// smmla) gives the reference sequence `one` bit for bit.
    #[test]
    fn every_output_is_the_reference_sequence_bit_for_bit() {
        if !available() {
            return;
        }
        for fmt in [GgmlDType::Q8_0, GgmlDType::Q4_0] {
            for (m, n) in [(4, 4), (7, 9), (33, 18), (130, 11)] {
                let k = 96;
                let q = weight(n, k, fmt, 7 + m as u32);
                let x = weight(m, k, GgmlDType::F32, 3).dequantize(&Device::Cpu).unwrap();
                let have = try_qgemm(&q, &x, m, k, n).unwrap().unwrap().to_vec2::<f32>().unwrap();
                let bytes = q.data().unwrap();
                let kb = k / QK;
                let w = match fmt {
                    GgmlDType::Q8_0 => Weight::Q8(cast::<Q8>(&bytes, n * kb).unwrap()),
                    _ => Weight::Q4(cast::<Q4>(&bytes, n * kb).unwrap()),
                };
                let xs = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let act = quantize_rows(&xs, m, k);
                let act = cast::<Q8>(bytemuck_bytes(&act), m * kb).unwrap();
                for r in 0..m {
                    for c in 0..n {
                        let want = one(&w, act, r, c, kb);
                        assert_eq!(have[r][c].to_bits(), want.to_bits(), "{fmt:?} m={m} n={n} ({r},{c})");
                    }
                }
            }
        }
    }
}
