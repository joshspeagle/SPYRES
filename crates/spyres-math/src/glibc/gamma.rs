// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of glibc 2.39's `tgamma` as the MESA `26.4.1`
//! reference host runs it (gfortran's `GAMMA` intrinsic on a `REAL(8)`
//! argument calls `tgamma`), with the `__ieee754_lgamma_r`, `exp2` and
//! `expm1` it calls.
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 1993-2024
//! Free Software Foundation, Inc., licensed under the GNU Lesser General
//! Public License, version 2.1 or (at your option) any later version. The
//! transcription keeps that licence. Sources (glibc tag `glibc-2.39`, SHA-256
//! in `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`):
//! `math/w_tgamma_compat.c:24-45`, `sysdeps/ieee754/k_standard.c:805-941`,
//! `sysdeps/ieee754/dbl-64/e_gamma_r.c:49-237`,
//! `sysdeps/ieee754/ldbl-96/gamma_product.c:32-44`, `math/mul_split.h:28-113`,
//! `sysdeps/ieee754/dbl-64/e_lgamma_r.c:201-310`,
//! `sysdeps/ieee754/dbl-64/e_exp2.c:44-145` and
//! `sysdeps/ieee754/dbl-64/s_expm1.c:117-264`.
//!
//! # Which code runs
//!
//! In the reference host's `libm.so.6` (Ubuntu `2.39-0ubuntu8.8`),
//! `tgamma` (the SVID wrapper), `__ieee754_gamma_r`, its `gamma_positive`,
//! `__ieee754_lgamma_r` and `exp2` are baseline `x86_64`
//! code with no `vfmadd` instruction, so they follow the C source operation
//! by operation (and `mul_split` is Dekker's algorithm, `__FP_FAST_FMA`
//! being unset). Their calls to `exp`, `pow`, `log`, `sin` and `cos` go
//! through the `ifunc` resolvers to the FMA builds ([`super::exp`],
//! [`super::pow`], [`super::log`], [`super::sin`], [`super::cos`]), and the
//! call to `expm1` to `__expm1_fma`
//! (`sysdeps/x86_64/fpu/multiarch/s_expm1.c:24-36`,
//! `sysdeps/x86_64/fpu/multiarch/Makefile:54`), whose instruction sequence
//! [`expm1`] follows: each `vfmadd`/`vfmsub`/`vfnmadd` is one `mul_add`.
//!
//! `__ieee754_lgamma_r` is called by `gamma_positive` only with an argument
//! in `[0.5, 1.5]` (`x + 1` for `0 < x < 0.5`, `x` for `0.5 <= x <= 1.5`,
//! `x - ceil(x - 1.5)` for `1.5 < x < 6.5`), so [`lgamma_r_positive`]
//! transcribes the branches for positive finite arguments; the negative
//! argument branch (`e_lgamma_r.c:224-235`) is never entered from `tgamma`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::suboptimal_flops
)]

use super::exp_pow::{math_oflow, math_uflow};
use super::x87::F80;
use super::{cos, exp, log, pow, sin};
use crate::fast_ops::fused_mul_add as fma;
use crate::glibc_exp_pow_data::{EXP2_POLY, EXP2_SHIFT, EXP_TAB};

/// The `x86_64` SSE default NaN (`0.0 / 0.0`).
const X86_DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;
const QUIET_BIT: u64 = 0x0008_0000_0000_0000;

/// `x + x` for a NaN or infinite `x` (a NaN comes back quieted).
#[inline]
fn twice(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(x.to_bits() | QUIET_BIT)
    } else {
        x + x
    }
}

// ---------------------------------------------------------------------------
// math/mul_split.h (generic build: Dekker's algorithm)
// ---------------------------------------------------------------------------

/// `mul_split` (`math/mul_split.h:28-47`), without `__FP_FAST_FMA`.
#[inline]
fn mul_split(x: f64, y: f64) -> (f64, f64) {
    // C = (1 << (DBL_MANT_DIG + 1) / 2) + 1 = 2^27 + 1.
    const C: f64 = 134_217_729.0;
    let hi = x * y;
    let mut x1 = x * C;
    let mut y1 = y * C;
    x1 = (x - x1) + x1;
    y1 = (y - y1) + y1;
    let x2 = x - x1;
    let y2 = y - y1;
    let lo = (((x1 * y1 - hi) + x1 * y2) + x2 * y1) + x2 * y2;
    (hi, lo)
}

/// `fast_two_sum` (`math/mul_split.h:51-60`).
#[inline]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let e = hi - a;
    (hi, b - e)
}

/// `mul_expansion` (`math/mul_split.h:65-76`).
#[inline]
fn mul_expansion(h1: f64, l1: f64, h2: f64, l2: f64) -> (f64, f64) {
    let (hi, lo) = mul_split(h1, h2);
    let r = h1 * l2 + h2 * l1;
    let (hi, e) = fast_two_sum(hi, r);
    (hi, lo - e)
}

/// `div_split` (`math/mul_split.h:81-93`).
#[inline]
#[allow(clippy::assign_op_pattern)]
fn div_split(x: f64, y: f64) -> (f64, f64) {
    let hi = x / y;
    let (mut a, b) = mul_split(hi, y);
    a = x - a;
    a = a - b;
    (hi, a / y)
}

/// `div_expansion` (`math/mul_split.h:98-111`).
#[inline]
fn div_expansion(h1: f64, l1: f64, h2: f64, l2: f64) -> (f64, f64) {
    let (hi, lo) = div_split(h1, h2);
    let r = (l1 * h2 - l2 * h1) / (h2 * h2);
    let (hi, e) = fast_two_sum(hi, r);
    let lo = lo + e;
    fast_two_sum(hi, lo)
}

// ---------------------------------------------------------------------------
// Exact helpers (`ceil`, `round`, `trunc`, `rint`, `frexp`, `scalbn`)
// ---------------------------------------------------------------------------

/// `__frexp` (`sysdeps/ieee754/dbl-64/s_frexp.c`) for a positive normal
/// `x` (`gamma_positive` calls it with `x_adj >= 6.5`): mantissa in
/// `[0.5, 1)` and exponent.
#[inline]
fn frexp_normal(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let ex = ((bits >> 52) & 0x7ff) as i32;
    let m = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (0x3fe_u64 << 52));
    (m, ex - 0x3fe)
}

/// `__scalbn` (`sysdeps/ieee754/dbl-64/s_scalbn.c:30-60`).
fn scalbn(x: f64, n: i32) -> f64 {
    super::complex::scalbn(x, n)
}

// ---------------------------------------------------------------------------
// exp2 (sysdeps/ieee754/dbl-64/e_exp2.c, baseline build)
// ---------------------------------------------------------------------------

#[inline]
fn top12(x: f64) -> u32 {
    (x.to_bits() >> 52) as u32
}

/// `specialcase` (`sysdeps/ieee754/dbl-64/e_exp2.c:44-81`); `check_oflow`
/// and `check_uflow` only set `errno`.
#[allow(clippy::assign_op_pattern)]
fn exp2_specialcase(tmp: f64, sbits: u64, ki: u64) -> f64 {
    if ki & 0x8000_0000 == 0 {
        let sbits = sbits.wrapping_sub(1_u64 << 52);
        let scale = f64::from_bits(sbits);
        return 2.0 * (scale + scale * tmp);
    }
    let sbits = sbits.wrapping_add(1022_u64 << 52);
    let scale = f64::from_bits(sbits);
    let mut y = scale + scale * tmp;
    if y < 1.0 {
        let mut lo = scale - y + scale * tmp;
        let hi = 1.0 + y;
        lo = 1.0 - hi + y + lo;
        y = (hi + lo) - 1.0;
        if y == 0.0 {
            y = 0.0;
        }
    }
    f64::from_bits(0x0010_0000_0000_0000) * y
}

/// `__exp2` (`sysdeps/ieee754/dbl-64/e_exp2.c:91-145`).
pub(crate) fn exp2(x: f64) -> f64 {
    const N: u64 = 128;
    const EXP_TABLE_BITS: u32 = 7;
    const TOP12_TINY: u32 = 0x3c9; // top12(0x1p-54)
    const TOP12_512: u32 = 0x408;
    const TOP12_1024: u32 = 0x409;
    const TOP12_INF: u32 = 0x7ff;
    let shift = f64::from_bits(EXP2_SHIFT);
    let c = |i: usize| f64::from_bits(EXP2_POLY[i]);
    let mut abstop = top12(x) & 0x7ff;
    if abstop.wrapping_sub(TOP12_TINY) >= TOP12_512 - TOP12_TINY {
        if abstop.wrapping_sub(TOP12_TINY) >= 0x8000_0000 {
            return 1.0 + x;
        }
        if abstop >= TOP12_1024 {
            if x.to_bits() == f64::NEG_INFINITY.to_bits() {
                return 0.0;
            }
            if abstop >= TOP12_INF {
                return if x.is_nan() { twice(x) } else { 1.0 + x };
            }
            if x.to_bits() >> 63 == 0 {
                return math_oflow(false);
            } else if x.to_bits() >= (-1075.0_f64).to_bits() {
                return math_uflow(false);
            }
        }
        // `2 * asuint64 (x)` wraps: the sign bit drops out.
        if x.to_bits().wrapping_mul(2) > 928.0_f64.to_bits().wrapping_mul(2) {
            abstop = 0;
        }
    }
    let mut kd = x + shift;
    let ki = kd.to_bits();
    kd -= shift;
    let r = x - kd;
    let idx = (2 * (ki % N)) as usize;
    let top = ki << (52 - EXP_TABLE_BITS);
    let tail = f64::from_bits(EXP_TAB[idx]);
    let sbits = EXP_TAB[idx + 1].wrapping_add(top);
    let r2 = r * r;
    let tmp =
        tail + r * c(0) + r2 * (c(1) + r * c(2)) + r2 * r2 * (c(3) + r * c(4));
    if abstop == 0 {
        return exp2_specialcase(tmp, sbits, ki);
    }
    let scale = f64::from_bits(sbits);
    scale + scale * tmp
}

// ---------------------------------------------------------------------------
// expm1 (__expm1_fma: s_expm1.c built with -mfma -mavx2)
// ---------------------------------------------------------------------------

/// `__expm1` (`sysdeps/ieee754/dbl-64/s_expm1.c:139-264`) as `__expm1_fma`
/// in the reference `libm.so.6`: GCC fused `hi = x - t*ln2_hi`,
/// `R1 = one + hxs*Q[1]`, `R2 = Q[2] + hxs*Q[3]`, `R3 = Q[4] + hxs*Q[5]`,
/// `r1 = R1 + h2*R2 + h4*R3` (two fused steps), `t = 3.0 - r1*hfx`,
/// `6.0 - x*t`, `x*e - hxs` (`k == 0`), `x*(e - c) - c`,
/// `0.5*(x - e) - 0.5` (`k == -1`) and `one + 2.0*(x - e)` (`k == 1`).
#[allow(clippy::too_many_lines, clippy::approx_constant, clippy::eq_op)]
pub(crate) fn expm1(x: f64) -> f64 {
    const HUGE: f64 = 1.0e+300;
    const TINY: f64 = 1.0e-300;
    const O_THRESHOLD: f64 = 7.09782712893383973096e+02;
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    const INVLN2: f64 = 1.44269504088896338700e+00;
    const Q: [f64; 6] = [
        1.0,
        -3.33333333333331316428e-02,
        1.58730158725481460165e-03,
        -7.93650757867487942473e-05,
        4.00821782732936239552e-06,
        -2.01099218183624371326e-07,
    ];
    let one = Q[0];
    let mut x = x;
    let mut hx = (x.to_bits() >> 32) as u32;
    let xsb = hx & 0x8000_0000;
    hx &= 0x7fff_ffff;

    if hx >= 0x4043_687a {
        if hx >= 0x4086_2e42 {
            if hx >= 0x7ff0_0000 {
                let low = x.to_bits() as u32;
                if ((hx & 0xfffff) | low) != 0 {
                    return twice(x);
                }
                return if xsb == 0 { x } else { -1.0 };
            }
            if x > O_THRESHOLD {
                return HUGE * HUGE;
            }
        }
        if xsb != 0 {
            return TINY - one;
        }
    }

    let k: i32;
    let mut c = 0.0;
    if hx > 0x3fd6_2e42 {
        let (hi, lo);
        if hx < 0x3ff0_a2b2 {
            if xsb == 0 {
                hi = x - LN2_HI;
                lo = LN2_LO;
                k = 1;
            } else {
                hi = x + LN2_HI;
                lo = -LN2_LO;
                k = -1;
            }
        } else {
            // vcvttsd2si: truncation of `invln2*x + (+-0.5)`.
            k = (INVLN2 * x + if xsb == 0 { 0.5 } else { -0.5 }) as i32;
            let t = f64::from(k);
            hi = fma(-t, LN2_HI, x);
            lo = t * LN2_LO;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if hx < 0x3c90_0000 {
        // `x - (t - (huge + x))` with `t = huge + x`: GCC folds the
        // parenthesis to `+0`.
        let t = HUGE + x;
        return x - (t - t);
    } else {
        k = 0;
    }

    let hfx = 0.5 * x;
    let hxs = x * hfx;
    let r_1 = fma(hxs, Q[1], one);
    let h2 = hxs * hxs;
    let r_2 = fma(hxs, Q[3], Q[2]);
    let h4 = h2 * h2;
    let r_3 = fma(hxs, Q[5], Q[4]);
    let r1 = fma(h4, r_3, fma(h2, r_2, r_1));
    let t = fma(-r1, hfx, 3.0);
    let mut e = hxs * ((r1 - t) / fma(-x, t, 6.0));
    if k == 0 {
        return x - fma(e, x, -hxs);
    }
    e = fma(e - c, x, -c);
    e -= hxs;
    if k == -1 {
        return fma(x - e, 0.5, -0.5);
    }
    if k == 1 {
        if x < -0.25 {
            return -2.0 * (e - (x + 0.5));
        }
        return fma(x - e, 2.0, one);
    }
    let with_exponent = |y: f64, k: i32| -> f64 {
        let high = (y.to_bits() >> 32) as u32;
        let high = high.wrapping_add((k << 20) as u32);
        f64::from_bits((u64::from(high) << 32) | (y.to_bits() & 0xffff_ffff))
    };
    if k <= -2 || k > 56 {
        let y = one - (e - x);
        return with_exponent(y, k) - one;
    }
    if k < 20 {
        let t = f64::from_bits(
            u64::from(0x3ff0_0000_u32 - (0x0020_0000_u32 >> k)) << 32,
        );
        let y = t - (e - x);
        with_exponent(y, k)
    } else {
        let t = f64::from_bits(u64::from(((0x3ff - k) << 20) as u32) << 32);
        let mut y = x - (e + t);
        y += one;
        with_exponent(y, k)
    }
}

// ---------------------------------------------------------------------------
// __ieee754_lgamma_r (positive arguments)
// ---------------------------------------------------------------------------

/// `__ieee754_lgamma_r` (`sysdeps/ieee754/dbl-64/e_lgamma_r.c:201-310`) for
/// a positive finite `x` (see the module documentation); the sign is `+1`.
#[allow(clippy::too_many_lines, clippy::needless_late_init)]
fn lgamma_r_positive(x: f64) -> f64 {
    const HALF: f64 = 5.00000000000000000000e-01;
    const ONE: f64 = 1.0;
    const A: [f64; 12] = [
        7.72156649015328655494e-02,
        3.22467033424113591611e-01,
        6.73523010531292681824e-02,
        2.05808084325167332806e-02,
        7.38555086081402883957e-03,
        2.89051383673415629091e-03,
        1.19270763183362067845e-03,
        5.10069792153511336608e-04,
        2.20862790713908385557e-04,
        1.08011567247583939954e-04,
        2.52144565451257326939e-05,
        4.48640949618915160150e-05,
    ];
    const TC: f64 = 1.46163214496836224576e+00;
    const TF: f64 = -1.21486290535849611461e-01;
    const TT: f64 = -3.63867699703950536541e-18;
    const T: [f64; 15] = [
        4.83836122723810047042e-01,
        -1.47587722994593911752e-01,
        6.46249402391333854778e-02,
        -3.27885410759859649565e-02,
        1.79706750811820387126e-02,
        -1.03142241298341437450e-02,
        6.10053870246291332635e-03,
        -3.68452016781138256760e-03,
        2.25964780900612472250e-03,
        -1.40346469989232843813e-03,
        8.81081882437654011382e-04,
        -5.38595305356740546715e-04,
        3.15632070903625950361e-04,
        -3.12754168375120860518e-04,
        3.35529192635519073543e-04,
    ];
    const U: [f64; 6] = [
        -7.72156649015328655494e-02,
        6.32827064025093366517e-01,
        1.45492250137234768737e+00,
        9.77717527963372745603e-01,
        2.28963728064692451092e-01,
        1.33810918536787660377e-02,
    ];
    const V: [f64; 6] = [
        0.0,
        2.45597793713041134822e+00,
        2.12848976379893395361e+00,
        7.69285150456672783825e-01,
        1.04222645593369134254e-01,
        3.21709242282423911810e-03,
    ];
    const S: [f64; 7] = [
        -7.72156649015328655494e-02,
        2.14982415960608852501e-01,
        3.25778796408930981787e-01,
        1.46350472652464452805e-01,
        2.66422703033638609560e-02,
        1.84028451407337715652e-03,
        3.19475326584100867617e-05,
    ];
    const R: [f64; 7] = [
        0.0,
        1.39200533467621045958e+00,
        7.21935547567138069525e-01,
        1.71933865632803078993e-01,
        1.86459191715652901344e-02,
        7.77942496381893596434e-04,
        7.32668430744625636189e-06,
    ];
    const W: [f64; 7] = [
        4.18938533204672725052e-01,
        8.33333333333329678849e-02,
        -2.77777777728775536470e-03,
        7.93650558643019558500e-04,
        -5.95187557450339963135e-04,
        8.36339918996282139126e-04,
        -1.63092934096575273989e-03,
    ];
    debug_assert!(x > 0.0 && x.is_finite());
    let hx = (x.to_bits() >> 32) as i32;
    let lx = x.to_bits() as u32 as i32;
    let ix = hx & 0x7fff_ffff;
    if ix < 0x3b90_0000 {
        return -log(x);
    }
    let r;
    if (((ix - 0x3ff0_0000) | lx) == 0) || (((ix - 0x4000_0000) | lx) == 0) {
        r = 0.0;
    } else if ix < 0x4000_0000 {
        let (mut rr, y, i);
        if ix <= 0x3fec_cccc {
            rr = -log(x);
            if ix >= 0x3fe7_6944 {
                y = ONE - x;
                i = 0;
            } else if ix >= 0x3fcd_a661 {
                y = x - (TC - ONE);
                i = 1;
            } else {
                y = x;
                i = 2;
            }
        } else {
            rr = 0.0;
            if ix >= 0x3ffb_b4c3 {
                y = 2.0 - x;
                i = 0;
            } else if ix >= 0x3ff3_b4c4 {
                y = x - TC;
                i = 1;
            } else {
                y = x - ONE;
                i = 2;
            }
        }
        match i {
            0 => {
                let z = y * y;
                let p1 = A[0]
                    + z * (A[2]
                        + z * (A[4] + z * (A[6] + z * (A[8] + z * A[10]))));
                let p2 = z
                    * (A[1]
                        + z * (A[3]
                            + z * (A[5]
                                + z * (A[7] + z * (A[9] + z * A[11])))));
                let p = y * p1 + p2;
                rr += p - 0.5 * y;
            }
            1 => {
                let z = y * y;
                let w = z * y;
                let p1 =
                    T[0] + w * (T[3] + w * (T[6] + w * (T[9] + w * T[12])));
                let p2 =
                    T[1] + w * (T[4] + w * (T[7] + w * (T[10] + w * T[13])));
                let p3 =
                    T[2] + w * (T[5] + w * (T[8] + w * (T[11] + w * T[14])));
                let p = z * p1 - (TT - w * (p2 + y * p3));
                rr += TF + p;
            }
            _ => {
                let p1 = y
                    * (U[0]
                        + y * (U[1]
                            + y * (U[2] + y * (U[3] + y * (U[4] + y * U[5])))));
                let p2 = ONE
                    + y * (V[1]
                        + y * (V[2] + y * (V[3] + y * (V[4] + y * V[5]))));
                rr += -0.5 * y + p1 / p2;
            }
        }
        r = rr;
    } else if ix < 0x4020_0000 {
        let i = x as i32;
        let y = x - f64::from(i);
        let p = y
            * (S[0]
                + y * (S[1]
                    + y * (S[2]
                        + y * (S[3] + y * (S[4] + y * (S[5] + y * S[6]))))));
        let q = ONE
            + y * (R[1]
                + y * (R[2] + y * (R[3] + y * (R[4] + y * (R[5] + y * R[6])))));
        let mut rr = HALF * y + p / q;
        let mut z = ONE;
        if i >= 3 {
            if i >= 7 {
                z *= y + 6.0;
            }
            if i >= 6 {
                z *= y + 5.0;
            }
            if i >= 5 {
                z *= y + 4.0;
            }
            if i >= 4 {
                z *= y + 3.0;
            }
            z *= y + 2.0;
            rr += log(z);
        }
        r = rr;
    } else if ix < 0x4390_0000 {
        let t = log(x);
        let z = ONE / x;
        let y = z * z;
        let w = W[0]
            + z * (W[1]
                + y * (W[2] + y * (W[3] + y * (W[4] + y * (W[5] + y * W[6])))));
        r = (x - HALF) * (t - ONE) + w;
    } else {
        r = x * (log(x) - ONE);
    }
    r
}

// ---------------------------------------------------------------------------
// __gamma_product, gamma_positive, __ieee754_gamma_r, tgamma
// ---------------------------------------------------------------------------

/// `__gamma_product` as the `x86_64` build selects it: the `long double`
/// version (`sysdeps/ieee754/ldbl-96/gamma_product.c:32-44`), evaluated on
/// the x87 unit (reference `libm.so.6` at `0x33ca0`: `fldl x; faddl x_eps`,
/// then `fildl i; fadd; fmulp` per factor, `fstl`, `fsubl`, `fdivl`,
/// `fstpl`): `(ret, eps)`.
fn gamma_product(x: f64, x_eps: f64, n: i32) -> (f64, f64) {
    let x_full = F80::from_f64(x).add(F80::from_f64(x_eps));
    let mut ret = x_full;
    for i in 1..n {
        ret = ret.mul(F80::from_i32(i).add(x_full));
    }
    let fret = ret.to_f64();
    let f = F80::from_f64(fret);
    let eps = ret.sub(f).div(f).to_f64();
    (fret, eps)
}

/// Coefficients `B_2k / 2k(2k-1)` (`sysdeps/ieee754/dbl-64/e_gamma_r.c:30-38`).
const GAMMA_COEFF: [f64; 6] = [
    f64::from_bits(0x3fb5_5555_5555_5555),
    f64::from_bits(0xbf66_c16c_16c1_6c17),
    f64::from_bits(0x3f4a_01a0_1a01_a01a),
    f64::from_bits(0xbf43_8138_1381_3814),
    f64::from_bits(0x3f4b_951e_2b18_ff23),
    f64::from_bits(0xbf5f_6ab0_d999_3c7d),
];

/// `gamma_positive` (`sysdeps/ieee754/dbl-64/e_gamma_r.c:48-125`):
/// `(r, exp2_adj)`.
#[allow(clippy::similar_names)]
fn gamma_positive(x: f64) -> (f64, i32) {
    if x < 0.5 {
        (exp(lgamma_r_positive(x + 1.0)) / x, 0)
    } else if x <= 1.5 {
        (exp(lgamma_r_positive(x)), 0)
    } else if x < 6.5 {
        let n = (x - 1.5).ceil();
        let x_adj = x - n;
        let (prod, eps) = gamma_product(x_adj, 0.0, n as i32);
        (exp(lgamma_r_positive(x_adj)) * prod * (1.0 + eps), 0)
    } else {
        let mut eps = 0.0;
        let mut x_eps = 0.0;
        let mut x_adj = x;
        let mut prod = 1.0;
        if x < 12.0 {
            let n = (12.0 - x).ceil();
            x_adj = x + n;
            x_eps = x - (x_adj - n);
            (prod, eps) = gamma_product(x_adj - n, x_eps, n as i32);
        }
        let x_adj_int = x_adj.round();
        let x_adj_frac = x_adj - x_adj_int;
        let (mut x_adj_mant, mut x_adj_log2) = frexp_normal(x_adj);
        if x_adj_mant < std::f64::consts::FRAC_1_SQRT_2 {
            x_adj_log2 -= 1;
            x_adj_mant *= 2.0;
        }
        let exp2_adj = x_adj_log2.wrapping_mul(x_adj_int as i32);
        let (h1, l1) = mul_split(
            pow(x_adj_mant, x_adj),
            exp2(f64::from(x_adj_log2) * x_adj_frac),
        );
        let (h2, l2) =
            mul_split(exp(-x_adj), (2.0 * std::f64::consts::PI / x_adj).sqrt());
        let (h1, l1) = mul_expansion(h1, l1, h2, l2);
        let (h1, mut l1) = div_expansion(h1, l1, prod, prod * eps);
        let mut exp_adj = x_eps * log(x_adj);
        let mut bsum = GAMMA_COEFF[5];
        let x_adj2 = x_adj * x_adj;
        for i in 1..=5 {
            bsum = bsum / x_adj2 + GAMMA_COEFF[5 - i];
        }
        exp_adj += bsum / x_adj;
        l1 += h1 * expm1(exp_adj);
        (h1 + l1, exp2_adj)
    }
}

/// `__ieee754_gamma_r` (`sysdeps/ieee754/dbl-64/e_gamma_r.c:127-236`):
/// `(gamma, signgam)`.
fn gamma_r(x: f64) -> (f64, i32) {
    const DBL_MAX: f64 = f64::MAX;
    const DBL_MIN: f64 = f64::MIN_POSITIVE;
    let hx = (x.to_bits() >> 32) as i32;
    let lx = x.to_bits() as u32;
    if ((hx & 0x7fff_ffff) as u32 | lx) == 0 {
        return (1.0 / x, 0);
    }
    if hx < 0 && (hx as u32) < 0xfff0_0000 && x.round_ties_even() == x {
        // (x - x) / (x - x) for a finite x: the default NaN.
        return (f64::from_bits(X86_DEFAULT_NAN), 0);
    }
    if hx as u32 == 0xfff0_0000 && lx == 0 {
        // -Inf - -Inf: invalid, the default NaN.
        return (f64::from_bits(X86_DEFAULT_NAN), 0);
    }
    if (hx & 0x7ff0_0000) == 0x7ff0_0000 {
        return (twice(x), 0);
    }
    let signgam;
    let mut ret;
    if x >= 172.0 {
        return (DBL_MAX * DBL_MAX, 0);
    }
    if x > 0.0 {
        signgam = 0;
        let (tret, exp2_adj) = gamma_positive(x);
        ret = scalbn(tret, exp2_adj);
    } else if x >= -f64::EPSILON / 4.0 {
        signgam = 0;
        ret = 1.0 / x;
    } else {
        let tx = x.trunc();
        signgam = if tx == 2.0 * (tx / 2.0).trunc() {
            -1
        } else {
            1
        };
        if x <= -184.0 {
            ret = DBL_MIN * DBL_MIN;
        } else {
            let mut frac = tx - x;
            if frac > 0.5 {
                frac = 1.0 - frac;
            }
            let sinpix = if frac <= 0.25 {
                sin(std::f64::consts::PI * frac)
            } else {
                cos(std::f64::consts::PI * (0.5 - frac))
            };
            let (h2, exp2_adj) = gamma_positive(-x);
            let (h1, l1) = mul_split(sinpix, h2);
            let (h2, mut l2) = mul_split(h1, x);
            l2 += l1 * x;
            let h1 = f64::from_bits(0x4009_21fb_5444_2d18);
            let l1 = f64::from_bits(0x3ca1_a626_3314_5c07);
            let (h1, _) = div_expansion(h1, l1, h2, l2);
            ret = scalbn(-h1, -exp2_adj);
        }
    }
    if ret.is_infinite() && x != 0.0 {
        if signgam < 0 {
            ret = -(-DBL_MAX.copysign(ret) * DBL_MAX);
        } else {
            ret = DBL_MAX.copysign(ret) * DBL_MAX;
        }
        return (ret, signgam);
    } else if ret == 0.0 {
        if signgam < 0 {
            ret = -(-DBL_MIN.copysign(ret) * DBL_MIN);
        } else {
            ret = DBL_MIN.copysign(ret) * DBL_MIN;
        }
        return (ret, signgam);
    }
    (ret, signgam)
}

/// glibc 2.39 `tgamma` as `tgamma@@GLIBC_2.2.5`, the SVID-compatible
/// wrapper `__tgamma` (`math/w_tgamma_compat.c:24-45`) that `x86_64` keeps
/// as the default version (`LIBM_SVID_COMPAT`). With `_LIB_VERSION` equal
/// to `_POSIX_`, `__kernel_standard` returns `copysign(HUGE_VAL, x)` for a
/// pole (type 50, `sysdeps/ieee754/k_standard.c:927-941`) or an overflow
/// (type 40, `:805-817`) and `NAN` (`0x7FF8000000000000`) for a negative
/// integer or `-inf` (type 41, `:818-834`), and only sets `errno`
/// otherwise.
#[must_use]
pub fn tgamma(x: f64) -> f64 {
    let (y, signgam) = gamma_r(x);
    if (!y.is_finite() || y == 0.0)
        && (x.is_finite() || (x.is_infinite() && x < 0.0))
    {
        if x == 0.0 {
            return f64::INFINITY.copysign(x);
        } else if x.floor() == x && x < 0.0 {
            return f64::from_bits(0x7ff8_0000_0000_0000);
        } else if y == 0.0 {
            // tgamma underflow: errno only.
        } else {
            return f64::INFINITY.copysign(x);
        }
    }
    if signgam < 0 {
        -y
    } else {
        y
    }
}
