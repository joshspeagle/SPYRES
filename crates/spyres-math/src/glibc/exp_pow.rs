// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of glibc 2.39's `exp` and `pow` as the MESA
//! `26.4.1` reference host's `ifunc` resolvers select them: `__exp_fma`
//! (`sysdeps/x86_64/fpu/multiarch/e_exp.c:24-29`, selector
//! `sysdeps/x86_64/fpu/multiarch/ifunc-avx-fma4.h:27-43`) and `__pow_fma`
//! (`sysdeps/x86_64/fpu/multiarch/e_pow.c:24-29`, selector
//! `sysdeps/x86_64/fpu/multiarch/ifunc-fma4.h:27-39`), that is
//! `sysdeps/ieee754/dbl-64/e_exp.c:95-158` and
//! `sysdeps/ieee754/dbl-64/e_pow.c:280-380` compiled with `-mfma -mavx2`
//! (`sysdeps/x86_64/fpu/multiarch/Makefile:49,52`) (`#198`).
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 2018-2024
//! Free Software Foundation, Inc., licensed under the GNU Lesser General
//! Public License, version 2.1 or (at your option) any later version. The
//! transcription keeps that licence.
//!
//! As for [`super::log`], each floating-point step follows one instruction of
//! the compiled routines in the reference host's `libm.so.6` (Ubuntu
//! `2.39-0ubuntu8.8`): a `vfmadd`/`vfmsub` is one `f64::mul_add` (one
//! rounding on every target), any other operation is one IEEE-754 operation.
//! The `exp@@GLIBC_2.29` and `pow@@GLIBC_2.29` wrappers
//! (`math/w_exp_template.c:28-37`, `math/w_pow_template.c:28-49`) only set
//! `errno`. A NaN result reproduces the `x86_64` SSE bit pattern: the first
//! NaN operand, quieted, or the default NaN `0xFFF8_0000_0000_0000`.

use crate::fast_ops::fused_mul_add as fma;
use crate::glibc_exp_pow_data::{
    EXP_INVLN2N, EXP_NEGLN2HIN, EXP_NEGLN2LON, EXP_POLY, EXP_SHIFT, EXP_TAB,
    POW_LN2HI, POW_LN2LO, POW_POLY, POW_TAB,
};

/// `EXP_TABLE_BITS` (`sysdeps/ieee754/dbl-64/math_config.h:192`).
const EXP_TABLE_BITS: u32 = 7;
/// `POW_LOG_TABLE_BITS` (`sysdeps/ieee754/dbl-64/math_config.h:243`).
const POW_LOG_TABLE_BITS: u32 = 7;
/// `OFF` (`sysdeps/ieee754/dbl-64/e_pow.c:39`).
const POW_OFF: u64 = 0x3fe6_9555_0000_0000;
/// `SIGN_BIAS = 0x800 << EXP_TABLE_BITS`
/// (`sysdeps/ieee754/dbl-64/e_pow.c:181`).
const SIGN_BIAS: u64 = 0x800 << EXP_TABLE_BITS;
/// `top12(0x1p-54)`.
const TOP12_TINY: u32 = 0x3c9;
/// `top12(512.0)`.
const TOP12_512: u32 = 0x408;
/// `top12(1024.0)`.
const TOP12_1024: u32 = 0x409;
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;
const INF_BITS: u64 = 0x7ff0_0000_0000_0000;
const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
const QUIET_BIT: u64 = 0x0008_0000_0000_0000;
/// The `x86_64` SSE default NaN (`0.0 / 0.0`).
const X86_DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;
const TWO52: f64 = 4_503_599_627_370_496.0;
/// `0x1p1009`.
const TWO_P1009: f64 = f64::from_bits(0x7f00_0000_0000_0000);
/// `0x1p-1022`.
const TWO_M1022: f64 = f64::from_bits(0x0010_0000_0000_0000);
/// `0x1p769`, the `__math_oflow` operand
/// (`sysdeps/ieee754/dbl-64/math_err.c:66-70`).
const TWO_P769: f64 = f64::from_bits(0x7000_0000_0000_0000);
/// `0x1p-767`, the `__math_uflow` operand
/// (`sysdeps/ieee754/dbl-64/math_err.c:50-54`).
const TWO_M767: f64 = f64::from_bits(0x1000_0000_0000_0000);

#[inline]
fn quieted(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | QUIET_BIT)
}

/// SSE `a + b`: a NaN operand propagates, the first one if both are NaN.
#[inline]
fn add(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        quieted(a)
    } else if b.is_nan() {
        quieted(b)
    } else {
        a + b
    }
}

/// SSE `a * b`, with NaN propagation as [`add`].
#[inline]
fn mul(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        quieted(a)
    } else if b.is_nan() {
        quieted(b)
    } else {
        a * b
    }
}

/// SSE `a / b`, with NaN propagation as [`add`].
#[inline]
fn div(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        quieted(a)
    } else if b.is_nan() {
        quieted(b)
    } else {
        a / b
    }
}

#[inline]
fn top12(x: f64) -> u32 {
    // The shift leaves 12 bits.
    #[allow(clippy::cast_possible_truncation)]
    let t = (x.to_bits() >> 52) as u32;
    t
}

/// `xflow(sign, y) = (sign ? -y : y) * y`
/// (`sysdeps/ieee754/dbl-64/math_err.c:43-48`).
#[inline]
fn xflow(sign: bool, y: f64) -> f64 {
    (if sign { -y } else { y }) * y
}

/// `__math_oflow(sign)`: `+-inf`.
#[inline]
pub(super) fn math_oflow(sign: bool) -> f64 {
    xflow(sign, TWO_P769)
}

/// `__math_uflow(sign)`: `+-0`.
#[inline]
pub(super) fn math_uflow(sign: bool) -> f64 {
    xflow(sign, TWO_M767)
}

#[inline]
fn exp_poly(i: usize) -> f64 {
    f64::from_bits(EXP_POLY[i])
}

/// `specialcase(tmp, sbits, ki)` (`sysdeps/ieee754/dbl-64/e_exp.c:46-82`
/// and its signed variant `sysdeps/ieee754/dbl-64/e_pow.c:140-179`, which
/// differ only in `fabs(y)` and the sign of `one`; `signed` selects the
/// latter).
fn specialcase(tmp: f64, sbits: u64, ki: u64, signed: bool) -> f64 {
    if ki & 0x8000_0000 == 0 {
        // k > 0: `0x1p1009 * (scale + scale * tmp)`, the sum fused.
        let scale = f64::from_bits(sbits.wrapping_sub(1009_u64 << 52));
        return fma(scale, tmp, scale) * TWO_P1009;
    }
    // k < 0: `y = scale + scale * tmp` with the product rounded (it is reused).
    let sbits = sbits.wrapping_add(1022_u64 << 52);
    let scale = f64::from_bits(sbits);
    let st = tmp * scale;
    let mut y = scale + st;
    let small = if signed { y.abs() < 1.0 } else { y < 1.0 };
    if small {
        let one = if signed && y < 0.0 { -1.0 } else { 1.0 };
        let lo = (scale - y) + st;
        let hi = y + one;
        y = (((one - hi) + y) + lo + hi) - one;
        if y == 0.0 {
            y = if signed {
                f64::from_bits(sbits & SIGN_MASK)
            } else {
                0.0
            };
        }
    }
    y * TWO_M1022
}

/// Shared reduction of `exp` (`sysdeps/ieee754/dbl-64/e_exp.c:129-157`) and
/// `exp_inline` (`sysdeps/ieee754/dbl-64/e_pow.c:218-249`): `xtail` is
/// `None` for `exp`, and `special` is `abstop == 0`.
fn exp_reduce(
    x: f64,
    xtail: Option<f64>,
    sign_bias: u64,
    special: bool,
) -> f64 {
    // `z = InvLn2N * x; kd = z + Shift` fused; `ki = asuint64(kd)`.
    let shift = f64::from_bits(EXP_SHIFT);
    let kd = fma(x, f64::from_bits(EXP_INVLN2N), shift);
    let ki = kd.to_bits();
    let kd = kd - shift;
    // `r = x + kd * NegLn2hiN + kd * NegLn2loN`, both products fused.
    let r = fma(kd, f64::from_bits(EXP_NEGLN2HIN), x);
    let mut r = fma(kd, f64::from_bits(EXP_NEGLN2LON), r);
    if let Some(t) = xtail {
        // `r += xtail`; the SSE add is `xtail + r`, the same value.
        r += t;
    }
    // Both shifts leave values below 2^7 and 2^64.
    #[allow(clippy::cast_possible_truncation)]
    let idx = 2 * (ki % (1 << EXP_TABLE_BITS)) as usize;
    let top = ki.wrapping_add(sign_bias) << (52 - EXP_TABLE_BITS);
    let tail = f64::from_bits(EXP_TAB[idx]);
    let sbits = EXP_TAB[idx + 1].wrapping_add(top);
    // `tmp = tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5)`.
    let p23 = fma(r, exp_poly(1), exp_poly(0));
    let tr = r + tail;
    let r2 = r * r;
    let p45 = fma(r, exp_poly(3), exp_poly(2));
    let t = fma(p23, r2, tr);
    let tmp = fma(r2 * r2, p45, t);
    if special {
        return specialcase(tmp, sbits, ki, xtail.is_some());
    }
    let scale = f64::from_bits(sbits);
    fma(scale, tmp, scale)
}

/// Exponential exactly as glibc 2.39's `exp` returns it on `x86_64` with FMA
/// and AVX2 (`__exp_fma`, `sysdeps/ieee754/dbl-64/e_exp.c:95-158`).
///
/// Special cases: `exp(-inf) = +0`, `exp(+inf) = +inf`, a NaN input is
/// returned quieted, and arguments beyond the range give `+0` or `+inf`.
#[must_use]
pub fn exp(x: f64) -> f64 {
    let ix = x.to_bits();
    let abstop = top12(x) & 0x7ff;
    let mut special = false;
    if abstop.wrapping_sub(TOP12_TINY) >= TOP12_512 - TOP12_TINY {
        // `sysdeps/ieee754/dbl-64/e_exp.c:105-125`.
        if abstop.wrapping_sub(TOP12_TINY) >= 0x8000_0000 {
            return add(x, 1.0);
        }
        if abstop >= TOP12_1024 {
            if ix == f64::NEG_INFINITY.to_bits() {
                return 0.0;
            }
            if abstop >= 0x7ff {
                return add(x, 1.0);
            }
            return if ix >> 63 != 0 {
                math_uflow(false)
            } else {
                math_oflow(false)
            };
        }
        special = true;
    }
    exp_reduce(x, None, 0, special)
}

/// `exp_inline(x, xtail, sign_bias)`
/// (`sysdeps/ieee754/dbl-64/e_pow.c:185-250`).
fn exp_inline(x: f64, xtail: f64, sign_bias: u64) -> f64 {
    let abstop = top12(x) & 0x7ff;
    let mut special = false;
    if abstop.wrapping_sub(TOP12_TINY) >= TOP12_512 - TOP12_TINY {
        if abstop.wrapping_sub(TOP12_TINY) >= 0x8000_0000 {
            let one = x + 1.0;
            return if sign_bias != 0 { -one } else { one };
        }
        if abstop >= TOP12_1024 {
            return if x.to_bits() >> 63 != 0 {
                math_uflow(sign_bias != 0)
            } else {
                math_oflow(sign_bias != 0)
            };
        }
        special = true;
    }
    exp_reduce(x, Some(xtail), sign_bias, special)
}

#[inline]
fn pow_poly(i: usize) -> f64 {
    f64::from_bits(POW_POLY[i])
}

/// `log_inline(ix, &tail)` (`sysdeps/ieee754/dbl-64/e_pow.c:51-117`), FMA
/// build: returns `(y, tail)`.
// Variable names follow glibc's source.
#[allow(clippy::many_single_char_names)]
fn log_inline(ix: u64) -> (f64, f64) {
    let tmp = ix.wrapping_sub(POW_OFF);
    #[allow(clippy::cast_possible_truncation)]
    let i = ((tmp >> (52 - POW_LOG_TABLE_BITS)) % (1 << POW_LOG_TABLE_BITS))
        as usize;
    // Arithmetic shift of the reinterpreted bits; `|k| <= 1075`.
    #[allow(clippy::cast_possible_wrap)]
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xfff_u64 << 52));
    let z = f64::from_bits(iz);
    #[allow(clippy::cast_precision_loss)]
    let kd = k as f64;
    let [invc, logc, logctail] = POW_TAB[i].map(f64::from_bits);

    // `r = fma(z, invc, -1.0)`, then `t1 = kd*Ln2hi + logc`,
    // `lo1 = kd*Ln2lo + logctail` (`:77-90`), fused.
    let t1 = fma(kd, f64::from_bits(POW_LN2HI), logc);
    let lo1 = fma(kd, f64::from_bits(POW_LN2LO), logctail);
    let r = fma(z, invc, -1.0);
    let ar = r * pow_poly(0);
    let p12 = fma(r, pow_poly(2), pow_poly(1));
    let p34 = fma(r, pow_poly(4), pow_poly(3));
    // `t2 = t1 + r; lo2 = t1 - t2 + r` (`:89-91`).
    let t2 = r + t1;
    let lo2 = (t1 - t2) + r;
    // `ar2 = r * ar; ar3 = r * ar2; lo3 = fma(ar, r, -ar2)` (`:95-101`).
    let ar2 = r * ar;
    let ar3 = r * ar2;
    let lo3 = fma(ar, r, -ar2);
    // `hi = t2 + ar2; lo4 = t2 - hi + ar2` (`:100-102`).
    let hi = t2 + ar2;
    let p56 = fma(r, pow_poly(6), pow_poly(5));
    let q = fma(p56, ar2, p34);
    let lo4 = (t2 - hi) + ar2;
    let bracket = fma(ar2, q, p12);
    // `p = ar3 * (...); lo = lo1 + lo2 + lo3 + lo4 + p` (`:111-113`).
    let lo = fma(ar3, bracket, ((lo1 + lo2) + lo3) + lo4);
    // `y = hi + lo; tail = hi - y + lo` (`:114-115`).
    let y = hi + lo;
    let tail = (hi - y) + lo;
    (y, tail)
}

/// `checkint(iy)`: 0 if not an integer, 1 if odd, 2 if even
/// (`sysdeps/ieee754/dbl-64/e_pow.c:254-267`).
fn checkint(iy: u64) -> u32 {
    let e = (iy >> 52) & 0x7ff;
    if e < 0x3ff {
        return 0;
    }
    if e > 0x3ff + 52 {
        return 2;
    }
    let s = 0x3ff + 52 - e;
    if iy & ((1_u64 << s) - 1) != 0 {
        return 0;
    }
    if iy & (1_u64 << s) != 0 {
        return 1;
    }
    2
}

/// `zeroinfnan(i)` (`sysdeps/ieee754/dbl-64/e_pow.c:270-274`).
#[inline]
fn zeroinfnan(i: u64) -> bool {
    (i << 1).wrapping_sub(1) >= (INF_BITS << 1).wrapping_sub(1)
}

/// `issignaling_inline(x)` (`sysdeps/ieee754/dbl-64/math_config.h:100-107`).
#[inline]
fn issignaling(i: u64) -> bool {
    (i ^ QUIET_BIT) << 1 > 0x7ff8_0000_0000_0000 << 1
}

/// Power function exactly as glibc 2.39's `pow` returns it on `x86_64` with
/// FMA and AVX2 (`__pow_fma`, `sysdeps/ieee754/dbl-64/e_pow.c:280-380`).
///
/// Special cases follow `sysdeps/ieee754/dbl-64/e_pow.c:292-363`; a negative
/// finite `x` with a non-integer `y` gives NaN `0xFFF8_0000_0000_0000`.
#[must_use]
// Names follow glibc's source (`ix`/`iy`, `topx`/`topy`).
#[allow(clippy::similar_names)]
pub fn pow(x: f64, y: f64) -> f64 {
    let mut sign_bias = 0_u64;
    let mut ix = x.to_bits();
    let iy = y.to_bits();
    let mut topx = top12(x);
    let topy = top12(y);
    if topx.wrapping_sub(0x001) >= 0x7ff - 0x001
        || (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be
    {
        if zeroinfnan(iy) {
            // `:299-313`.
            if (iy << 1) == 0 {
                return if issignaling(ix) { add(x, y) } else { 1.0 };
            }
            if ix == ONE_BITS {
                return if issignaling(iy) { add(x, y) } else { 1.0 };
            }
            if (ix << 1) > (INF_BITS << 1) || (iy << 1) > (INF_BITS << 1) {
                return add(x, y);
            }
            if (ix << 1) == (ONE_BITS << 1) {
                return 1.0;
            }
            if ((ix << 1) < (ONE_BITS << 1)) == (iy >> 63 == 0) {
                return 0.0;
            }
            return y * y;
        }
        if zeroinfnan(ix) {
            // `:314-327`.
            let mut x2 = mul(x, x);
            let mut sb = false;
            if ix >> 63 != 0 && checkint(iy) == 1 {
                x2 = -x2;
                sb = true;
            }
            if (ix << 1) == 0 && iy >> 63 != 0 {
                // `__math_divzero(sign_bias)`.
                return if sb { f64::NEG_INFINITY } else { f64::INFINITY };
            }
            return if iy >> 63 != 0 { div(1.0, x2) } else { x2 };
        }
        // Here x and y are non-zero finite (`:329-339`).
        if ix >> 63 != 0 {
            let yint = checkint(iy);
            if yint == 0 {
                // `__math_invalid(x)` on a finite x: `0.0 / 0.0`.
                return f64::from_bits(X86_DEFAULT_NAN);
            }
            if yint == 1 {
                sign_bias = SIGN_BIAS;
            }
            ix &= !SIGN_MASK;
            topx &= 0x7ff;
        }
        if (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be {
            // `:340-355`.
            if ix == ONE_BITS {
                return 1.0;
            }
            if (topy & 0x7ff) < 0x3be {
                return if ix > ONE_BITS { y + 1.0 } else { 1.0 - y };
            }
            return if (ix > ONE_BITS) == (topy < 0x800) {
                math_oflow(false)
            } else {
                math_uflow(false)
            };
        }
        if topx == 0 {
            // Normalize subnormal x (`:356-362`).
            ix = (x * TWO52).to_bits() & !SIGN_MASK;
            ix = ix.wrapping_sub(52_u64 << 52);
        }
    }

    // `:365-379`, FMA build: `ehi = y * hi; elo = y * lo + fma(y, hi, -ehi)`.
    let (hi, lo) = log_inline(ix);
    let ehi = y * hi;
    let elo = fma(y, lo, fma(hi, y, -ehi));
    exp_inline(ehi, elo, sign_bias)
}
