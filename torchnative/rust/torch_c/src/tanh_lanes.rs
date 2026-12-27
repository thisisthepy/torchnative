//! Gemma's `gelu` for `f32` host values in one pass, and the `tanh` it takes: the one of
//! `aten.tanh` on each platform, so that `gelu` and what it is lowered to have the same
//! bits. On Apple that is the vector library's, on x86 the C library's, and on any other
//! aarch64 the one in this file: four values at a time, and the rest one at a time with
//! the same bits, so a value does not depend on its place.
//!
//! There `tanh(y)` is `t / (t + 2)` with `t = exp(2|y|) - 1`, and `t` is `2^n (exp(r) - 1) + 2^n - 1`
//! for `2|y| = n ln 2 + r`: no digits are lost near 0. The polynomial and the split
//! `ln 2` are those of `exp_s` (Cephes' `expf`).

/// `2/sqrt(pi) * sqrt(2) * 0.5`, and the cubic's factor, as ATen has them.
const BETA: f32 = (std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::SQRT_2 * 0.5) as f32;
const KAPPA: f32 = 0.044715;

/// aarch64 but Apple: this file's `tanh`, in one loop with `gelu`.
#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
mod lanes {
    use super::{BETA, KAPPA};
    use std::arch::aarch64::*;

    const LOG2E: f32 = 1.442_695_04;
    const LN2_HI: f32 = 0.693_359_375;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP_P: [f32; 6] = [1.987_569_15e-4, 1.398_199_95e-3, 8.333_451_9e-3, 4.166_579_59e-2, 1.666_666_55e-1, 5.000_000_12e-1];
    /// From here on `tanh` is 1 in `f32`.
    const FAR: f32 = 10.0;

    #[inline(always)]
    fn tanh_s(y: f32) -> f32 {
        if y.is_nan() {
            return y;
        }
        let a = y.abs().min(FAR);
        let x = a + a;
        let n = (x * LOG2E).round_ties_even();
        let r = n.mul_add(-LN2_LO, n.mul_add(-LN2_HI, x));
        let mut p = EXP_P[0];
        for &c in &EXP_P[1..] {
            p = p.mul_add(r, c);
        }
        let p = p.mul_add(r * r, r);
        let two_n = f32::from_bits(((n as i32 + 127) as u32) << 23);
        let t = p.mul_add(two_n, two_n - 1.0);
        (t / (t + 2.0)).copysign(y)
    }

    #[inline(always)]
    fn gelu_s(v: f32) -> f32 {
        let inner = (v + v * v * v * KAPPA) * BETA;
        v * 0.5 * (tanh_s(inner) + 1.0)
    }

    #[inline(always)]
    unsafe fn tanh4(y: float32x4_t) -> float32x4_t {
        let c = |v: f32| vdupq_n_f32(v);
        // `vminq` hands on what is no number.
        let a = vminq_f32(vabsq_f32(y), c(FAR));
        let x = vaddq_f32(a, a);
        let n = vrndnq_f32(vmulq_f32(x, c(LOG2E)));
        let r = vfmaq_f32(vfmaq_f32(x, n, c(-LN2_HI)), n, c(-LN2_LO));
        let mut p = c(EXP_P[0]);
        for &k in &EXP_P[1..] {
            p = vfmaq_f32(c(k), p, r);
        }
        let p = vfmaq_f32(r, p, vmulq_f32(r, r));
        let two_n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127))));
        let t = vfmaq_f32(vsubq_f32(two_n, c(1.0)), p, two_n);
        vbslq_f32(vdupq_n_u32(1 << 31), y, vdivq_f32(t, vaddq_f32(t, c(2.0))))
    }

    #[inline(always)]
    unsafe fn whole_lanes(xs: &[f32], out: &mut [f32], gelu: bool) -> usize {
        let whole = xs.len() / 4 * 4;
        for i in (0..whole).step_by(4) {
            let v = vld1q_f32(xs.as_ptr().add(i));
            let y = if gelu {
                let cube = vmulq_n_f32(vmulq_f32(vmulq_f32(v, v), v), KAPPA);
                let tanh = tanh4(vmulq_n_f32(vaddq_f32(v, cube), BETA));
                vmulq_f32(vmulq_n_f32(v, 0.5), vaddq_f32(tanh, vdupq_n_f32(1.0)))
            } else {
                tanh4(v)
            };
            vst1q_f32(out.as_mut_ptr().add(i), y);
        }
        whole
    }

    #[inline(always)]
    pub fn each(xs: &[f32], out: &mut [f32], gelu: bool) {
        assert_eq!(xs.len(), out.len());
        // SAFETY: both are as long.
        let from = unsafe { whole_lanes(xs, out, gelu) };
        for (x, out) in xs[from..].iter().zip(&mut out[from..]) {
            *out = if gelu { gelu_s(*x) } else { tanh_s(*x) };
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
pub(crate) fn tanh(xs: &[f32], out: &mut [f32]) {
    lanes::each(xs, out, false)
}

/// `gelu(x, approximate="tanh")`, in ATen's association: `0.5 v (1 + tanh(beta (v + kappa v^3)))`.
#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
pub(crate) fn gelu(xs: &[f32], out: &mut [f32]) {
    lanes::each(xs, out, true)
}

/// The same where `tanh` is a library's.
#[cfg(not(all(target_arch = "aarch64", not(target_vendor = "apple"))))]
pub(crate) fn gelu(xs: &[f32], out: &mut [f32]) {
    assert_eq!(xs.len(), out.len());
    for (xs, out) in xs.chunks(512).zip(out.chunks_mut(512)) {
        let mut inner = [0f32; 512];
        let inner = &mut inner[..xs.len()];
        for (y, &v) in inner.iter_mut().zip(xs) {
            *y = (v + v * v * v * KAPPA) * BETA;
        }
        library_tanh(inner);
        for ((out, &v), &y) in out.iter_mut().zip(xs).zip(&*inner) {
            *out = v * 0.5 * (y + 1.0);
        }
    }
}

/// What candle's `tanh` calls.
#[cfg(all(target_vendor = "apple", not(torch_c_no_accelerate)))]
fn library_tanh(xs: &mut [f32]) {
    extern "C" {
        fn vvtanhf(out: *mut f32, xs: *const f32, len: *const std::ffi::c_int);
    }
    // SAFETY: Accelerate, which candle links, allows the output to be the input.
    unsafe { vvtanhf(xs.as_mut_ptr(), xs.as_ptr(), &(xs.len() as std::ffi::c_int)) }
}

#[cfg(not(any(
    all(target_arch = "aarch64", not(target_vendor = "apple")),
    all(target_vendor = "apple", not(torch_c_no_accelerate))
)))]
fn library_tanh(xs: &mut [f32]) {
    xs.iter_mut().for_each(|x| *x = x.tanh())
}
