// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of glibc 2.39's `cpow`, with the `clog`,
//! `cexp`, `sincos`, `log1p`, `scalbn` and `__x2y2m1` it calls, as the MESA
//! `26.4.1` reference build's `libm.so.6` returns them on `x86_64` Linux
//! (`#1301`). Fortran `complex ** complex` compiles to a `cpow` call
//! (GYRE's `wave_m`).
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 1997-2024
//! Free Software Foundation, Inc., which is free software licensed under the
//! GNU Lesser General Public License, version 2.1 or (at your option) any later
//! version. The transcription keeps that licence. Sources: glibc tag
//! `glibc-2.39` (commit `ef321e23c20eebc6d6fb4044425c00e6df27b05f`), listed
//! with their SHA-256 in
//! `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`.
//!
//! # Which glibc code this is
//!
//! `cpow` (`math/s_cpow_template.c:22-26`) is `cexp (c * clog (x))`.
//! `cexp` (`math/s_cexp_template.c`), `clog` (`math/s_clog_template.c`),
//! `cpow` and `scalbn` (`sysdeps/ieee754/dbl-64/s_scalbn.c`) have no `ifunc`
//! variant: they are compiled for baseline `x86_64`, so no operation is
//! contracted. `__x2y2m1` (`sysdeps/ieee754/dbl-64/x2y2m1.c`) is baseline too;
//! its `mul_split` is the Dekker split with the constant `2^27 + 1` that the
//! compiled routine uses, and its `qsort` calls are a stable merge sort of five
//! values, which an insertion sort reproduces.
//!
//! The functions those call are selected by `ifunc` on a CPU with FMA and
//! AVX2: `sincos` (`sysdeps/x86_64/fpu/multiarch/s_sincos.c`, `ifunc-fma4.h`)
//! runs `__sincos_fma`, `log1p` (`s_log1p.c`) runs `__log1p_fma`, and `exp`,
//! `log`, `atan2` run the variants ported in the sibling modules. `hypot`
//! (`__hypot_finite`) has no variant. `__sincos_fma` and `__log1p_fma` are the
//! generic `sysdeps/ieee754/dbl-64/{s_sincos,s_log1p}.c` compiled with
//! `-mfma -mavx2`, so GCC contracts `a * b + c` patterns into `vfmadd`
//! instructions. Both follow the instruction sequences of the reference
//! host's `libm.so.6` (Ubuntu `2.39-0ubuntu8.8`), one Rust operation per
//! instruction; each fused step is `fused_mul_add`, which rounds once on every
//! target, so the results are the same on `x86_64` and `aarch64`. Because the
//! `do_sin` and `do_cos` of `sincos` are inlined into it, the contraction was
//! checked per path; it is the same as in `__sin_fma` and `__cos_fma`, so
//! `sincos` reuses their helpers.
//!
//! The complex product `c * clog (x)` in `cpow` is GCC's inline expansion
//! (four multiplications, a subtraction and an addition) followed by a call to
//! libgcc's `__muldc3` when either part of the product is NaN. The `__muldc3`
//! here follows its compiled copy in the reference `libm.so.6`, branch for
//! branch.
//!
//! NaN results reproduce the `x86_64` SSE bit patterns of the reference build:
//! SSE returns the destination operand's NaN (quieted) when both operands are
//! NaN, then the source operand's, and the default NaN `0xFFF8_0000_0000_0000`
//! for an invalid operation on non-NaN operands. Operations that can see a NaN
//! go through `smul`, `sadd` and `ssub`, which apply those rules explicitly;
//! `NAN` and `HUGE_VAL` are built from bits.

use super::trig::{branred, do_cos, do_sin, reduce_sincos};
use super::{atan2, exp, hypot, log, math_invalid, quieted};
use crate::fast_ops::fused_mul_add;
use crate::glibc_trig_data::{SC_HP0, SC_HP1};

const SIGN: u64 = 0x8000_0000_0000_0000;
/// The `x86_64` SSE default NaN, the result of an invalid operation.
const X86_DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;
/// `M_NAN` (`__builtin_nan ("")`): the positive quiet NaN.
const M_NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);
/// `M_HUGE_VAL`, positive infinity.
const INF: f64 = f64::INFINITY;
/// `DBL_MAX`.
const DBL_MAX: f64 = f64::MAX;
/// `DBL_MIN`, the smallest normal number.
const DBL_MIN: f64 = f64::MIN_POSITIVE;
/// `DBL_EPSILON`.
const DBL_EPSILON: f64 = f64::EPSILON;
/// `M_LN2`.
const M_LN2: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
/// `M_PI`.
const M_PI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
/// `(int) ((DBL_MAX_EXP - 1) * M_LN2)` as a double (`s_cexp_template.c:35`).
const CEXP_T: f64 = 709.0;
/// `ln2_hi`, `ln2_lo` (`sysdeps/ieee754/dbl-64/s_log1p.c:68-69`).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// `two54` (`s_log1p.c:70`).
const TWO54: f64 = f64::from_bits(0x4350_0000_0000_0000);
/// `Lp[1..=7]` (`s_log1p.c:71-78`).
const LP: [u64; 8] = [
    0,
    0x3fe5_5555_5555_5593,
    0x3fd9_9999_9997_fa04,
    0x3fd2_4924_9422_9359,
    0x3fcc_71c5_1d8e_78af,
    0x3fc7_4664_96cb_03de,
    0x3fc3_9a09_d078_c69f,
    0x3fc2_f112_df3e_5244,
];
/// `0.66666666666666666` (`s_log1p.c:152`), rounded to nearest.
const TWO_THIRDS: f64 = f64::from_bits(0x3fe5_5555_5555_5555);
/// `CN = 1 + 2^27`, the Dekker splitting constant of the compiled
/// `__x2y2m1`.
const CN: f64 = 134_217_729.0;

#[inline]
fn lp(i: usize) -> f64 {
    f64::from_bits(LP[i])
}

#[inline]
fn copysign(mag: f64, sgn: f64) -> f64 {
    f64::from_bits((mag.to_bits() & !SIGN) | (sgn.to_bits() & SIGN))
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn hi(x: f64) -> i32 {
    (x.to_bits() >> 32) as u32 as i32
}

/// `SET_HIGH_WORD (x, v)`.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn with_high(x: f64, v: i32) -> f64 {
    f64::from_bits((u64::from(v as u32) << 32) | (x.to_bits() & 0xffff_ffff))
}

/// `isinf` of `x` as the compiled code tests it: `|x| > DBL_MAX`.
#[inline]
fn is_inf(x: f64) -> bool {
    x.abs() > DBL_MAX
}

/// Result of an SSE `dst op src` whose plain IEEE value is `r`: the
/// destination's NaN (quieted), else the source's, else the default NaN for an
/// invalid operation on non-NaN operands.
#[inline]
fn sse(dst: f64, src: f64, r: f64) -> f64 {
    if dst.is_nan() {
        quieted(dst)
    } else if src.is_nan() {
        quieted(src)
    } else if r.is_nan() {
        f64::from_bits(X86_DEFAULT_NAN)
    } else {
        r
    }
}

#[inline]
fn smul(dst: f64, src: f64) -> f64 {
    sse(dst, src, dst * src)
}

#[inline]
fn sadd(dst: f64, src: f64) -> f64 {
    sse(dst, src, dst + src)
}

#[inline]
fn ssub(dst: f64, src: f64) -> f64 {
    sse(dst, src, dst - src)
}

/// `sincos (x, &sinx, &cosx)` exactly as glibc 2.39 returns it on `x86_64`
/// with FMA and AVX2 (`__sincos_fma`,
/// `sysdeps/ieee754/dbl-64/s_sincos.c:29-96`): `(sin x, cos x)`.
///
/// Special cases: `(x, 1)` for `|x| < 2^-27`, and NaN in both slots for an
/// infinity (`0xFFF8_0000_0000_0000`) or a NaN (quieted).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sincos(x: f64) -> (f64, f64) {
    let k = hi(x) & 0x7fff_ffff;
    if k < 0x4003_68fd {
        if k < 0x3e40_0000 {
            return (x, 1.0);
        }
        if k < 0x3feb_6000 {
            return (do_sin(x, 0.0), do_cos(x, 0.0));
        }
        let y = f64::from_bits(SC_HP0) - x.abs();
        let a = y + f64::from_bits(SC_HP1);
        let da = (y - a) + f64::from_bits(SC_HP1);
        return (copysign(do_cos(a, da), x), do_sin(a, da));
    }
    if k < 0x7ff0_0000 {
        let (n, a, da) = if k < 0x4199_21fb {
            reduce_sincos(x)
        } else {
            branred(x)
        };
        let n = n & 3;
        let (a, da) = if n == 1 || n == 2 { (-a, -da) } else { (a, da) };
        let s = do_sin(a, da);
        let xx = do_cos(a, da);
        let cs = if n & 2 != 0 { -xx } else { xx };
        // `n` odd swaps the two output pointers.
        return if n & 1 != 0 { (cs, s) } else { (s, cs) };
    }
    let r = math_invalid(x);
    (r, r)
}

/// `log1p (x)` exactly as glibc 2.39 returns it on `x86_64` with FMA and AVX2
/// (`__log1p_fma`, `sysdeps/ieee754/dbl-64/s_log1p.c:84-212`, behind the
/// `log1p@@GLIBC_2.2.5` wrapper `math/w_log1p_template.c`, which only sets
/// `errno`).
///
/// Special cases: `log1p (-1) = -inf`, NaN `0xFFF8_0000_0000_0000` for
/// `x < -1` (the quieted input for a NaN), `log1p (+inf) = +inf`.
#[must_use]
#[allow(clippy::many_single_char_names, clippy::float_cmp)]
pub fn log1p(x: f64) -> f64 {
    let hx = hi(x);
    let ax = hx & 0x7fff_ffff;
    let mut k: i32 = 1;
    let mut f = 0.0_f64;
    let mut hu: i32 = 0;
    let mut cc = 0.0_f64;
    if hx < 0x3fda_827a {
        if ax >= 0x3ff0_0000 {
            if x == -1.0 {
                return -TWO54 / 0.0;
            }
            return math_invalid(x);
        }
        if ax < 0x3e20_0000 {
            if ax < 0x3c90_0000 {
                return x;
            }
            // `x - x * x * 0.5`, contracted to `vfnmadd231sd`.
            return fused_mul_add(-(x * x), 0.5, x);
        }
        if hx > 0 || hx <= i32::from_be_bytes([0xbf, 0xd2, 0xbe, 0xc3]) {
            k = 0;
            f = x;
            hu = 1;
        }
    } else if hx >= 0x7ff0_0000 {
        return if x.is_nan() { quieted(x) } else { x + x };
    }
    if k != 0 {
        let mut u;
        if hx < 0x4340_0000 {
            u = 1.0 + x;
            hu = hi(u);
            k = (hu >> 20) - 1023;
            cc = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) };
            cc /= u;
        } else {
            u = x;
            hu = hi(u);
            k = (hu >> 20) - 1023;
            cc = 0.0;
        }
        hu &= 0x000f_ffff;
        if hu < 0x6a09e {
            u = with_high(u, hu | 0x3ff0_0000);
        } else {
            k += 1;
            u = with_high(u, hu | 0x3fe0_0000);
            hu = (0x0010_0000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    let hfsq = 0.5 * f * f;
    let kd = f64::from(k);
    if hu == 0 {
        if f == 0.0 {
            if k == 0 {
                return 0.0;
            }
            // `c += k * ln2_lo; return k * ln2_hi + c;`
            let c2 = fused_mul_add(kd, LN2_LO, cc);
            return fused_mul_add(kd, LN2_HI, c2);
        }
        // `R = hfsq * (1.0 - 0.66666666666666666 * f)`.
        let r = fused_mul_add(-TWO_THIRDS, f, 1.0) * hfsq;
        if k == 0 {
            return f - r;
        }
        let t = r - fused_mul_add(kd, LN2_LO, cc);
        return fused_mul_add(kd, LN2_HI, -(t - f));
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let r2 = fused_mul_add(lp(3), z, lp(2));
    let r3 = fused_mul_add(lp(5), z, lp(4));
    let r4 = fused_mul_add(lp(7), z, lp(6));
    let z2 = z * z;
    let z4 = z2 * z2;
    let z6 = z2 * z4;
    // `R = R1 + z2 * R2 + z4 * R3 + z6 * R4`, with `R1 = z * Lp[1]` fused
    // into the first sum.
    let r = fused_mul_add(
        z6,
        r4,
        fused_mul_add(z4, r3, fused_mul_add(z, lp(1), z2 * r2)),
    );
    let sh = s * (hfsq + r);
    if k == 0 {
        f - (hfsq - sh)
    } else {
        let t = sh + fused_mul_add(kd, LN2_LO, cc);
        fused_mul_add(kd, LN2_HI, -((hfsq - t) - f))
    }
}

/// `scalbn (x, n)` (`sysdeps/ieee754/dbl-64/s_scalbn.c:30-60`).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(super) fn scalbn(x: f64, n: i32) -> f64 {
    const TWO54_F: f64 = f64::from_bits(0x4350_0000_0000_0000);
    const TWOM54: f64 = f64::from_bits(0x3c90_0000_0000_0000);
    const HUGE: f64 = 1.0e300;
    const TINY: f64 = 1.0e-300;
    let mut x = x;
    let mut ix = x.to_bits() as i64;
    let mut k = (ix >> 52) & 0x7ff;
    if k == 0 {
        if ix.trailing_zeros() >= 52 {
            return x;
        }
        x *= TWO54_F;
        ix = x.to_bits() as i64;
        k = ((ix >> 52) & 0x7ff) - 54;
    }
    if k == 0x7ff {
        return x + x;
    }
    if n < -50000 {
        return TINY * copysign(TINY, x);
    }
    if n > 50000 || k + i64::from(n) > 0x7fe {
        return HUGE * copysign(HUGE, x);
    }
    k += i64::from(n);
    if k > 0 {
        return f64::from_bits(
            (ix.cast_unsigned() & 0x800f_ffff_ffff_ffff)
                | (k.cast_unsigned() << 52),
        );
    }
    if k <= -54 {
        return TINY * copysign(TINY, x);
    }
    k += 54;
    f64::from_bits(
        (ix.cast_unsigned() & 0x800f_ffff_ffff_ffff)
            | (k.cast_unsigned() << 52),
    ) * TWOM54
}

/// `mul_split (&hi, &lo, x, y)` as compiled in `__x2y2m1` for squares: `hi =
/// x * x` and the Dekker low part.
#[inline]
fn square_split(x: f64) -> (f64, f64) {
    let t = x * CN;
    let hx = t + (x - t);
    let lx = x - hx;
    let hi = x * x;
    let cross = hx * lx;
    let lo = (((hx * hx - hi) + cross) + cross) + lx * lx;
    (hi, lo)
}

/// `__x2y2m1 (x, y)` (`sysdeps/ieee754/dbl-64/x2y2m1.c:56-76`): `x^2 + y^2 -
/// 1` without large cancellation, for `1 > x >= y >= epsilon / 2` and `x^2 +
/// y^2 >= 0.5`.
#[allow(clippy::many_single_char_names)]
fn x2y2m1(x: f64, y: f64) -> f64 {
    // Stable ordering by absolute value, as `qsort` (a merge sort) with
    // `compare` (`x2y2m1.c:38-50`) gives.
    fn sort_by_abs(v: &mut [f64]) {
        for i in 1..v.len() {
            let mut j = i;
            while j > 0 && v[j - 1].abs() > v[j].abs() {
                v.swap(j - 1, j);
                j -= 1;
            }
        }
    }
    let (hx, lx) = square_split(x);
    let (hy, ly) = square_split(y);
    let mut vals = [lx, hx, ly, hy, -1.0];
    sort_by_abs(&mut vals);
    for i in 0..=3 {
        // `add_split (&vals[i + 1], &vals[i], vals[i + 1], vals[i])`.
        let a = vals[i + 1];
        let b = vals[i];
        let h = a + b;
        vals[i + 1] = h;
        vals[i] = (a - h) + b;
        sort_by_abs(&mut vals[i + 1..]);
    }
    vals[4] + vals[3] + vals[2] + vals[1] + vals[0]
}

/// `clog (re + i im)` exactly as glibc 2.39 returns it on `x86_64`
/// (`math/s_clog_template.c:26-115`): `(real, imaginary)`.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::similar_names
)]
pub fn clog(re: f64, im: f64) -> (f64, f64) {
    if re == 0.0 && im == 0.0 {
        // Real and imaginary part are 0.0.
        let ri = copysign(if re.is_sign_negative() { M_PI } else { 0.0 }, im);
        return (-1.0 / re.abs(), ri);
    }
    if re.is_nan() || im.is_nan() {
        let rr = if re.is_infinite() || im.is_infinite() {
            INF
        } else {
            M_NAN
        };
        return (rr, M_NAN);
    }
    let mut absx = re.abs();
    let mut absy = im.abs();
    let mut scale: i32 = 0;
    if absx < absy {
        std::mem::swap(&mut absx, &mut absy);
    }
    if absx > DBL_MAX / 2.0 {
        scale = -1;
        absx = scalbn(absx, scale);
        absy = if absy >= DBL_MIN * 2.0 {
            scalbn(absy, scale)
        } else {
            0.0
        };
    } else if absx < DBL_MIN && absy < DBL_MIN {
        scale = 53;
        absx = scalbn(absx, scale);
        absy = scalbn(absy, scale);
    }
    let rr = if absx == 1.0 && scale == 0 {
        log1p(absy * absy) * 0.5
    } else if absx > 1.0 && absx < 2.0 && absy < 1.0 && scale == 0 {
        let mut d2m1 = (absx - 1.0) * (absx + 1.0);
        if absy >= DBL_EPSILON {
            d2m1 += absy * absy;
        }
        log1p(d2m1) * 0.5
    } else if (0.5..1.0).contains(&absx)
        && absy < DBL_EPSILON / 2.0
        && scale == 0
    {
        let d2m1 = (absx - 1.0) * (absx + 1.0);
        log1p(d2m1) * 0.5
    } else if (0.5..1.0).contains(&absx)
        && scale == 0
        && absx * absx + absy * absy >= 0.5
    {
        log1p(x2y2m1(absx, absy)) * 0.5
    } else {
        let d = hypot(absx, absy);
        log(d) - f64::from(scale) * M_LN2
    };
    (rr, atan2(im, re))
}

/// `exp (re + i im)` exactly as glibc 2.39 returns it on `x86_64`
/// (`math/s_cexp_template.c:26-150`): `(real, imaginary)`.
#[must_use]
pub fn cexp(re: f64, im: f64) -> (f64, f64) {
    let sincos_of = |v: f64| {
        if v.abs() > DBL_MIN {
            sincos(v)
        } else {
            (v, 1.0)
        }
    };
    if re.is_finite() {
        if !im.is_finite() {
            // The imaginary part is +-inf or NaN and the real part is finite.
            return (M_NAN, M_NAN);
        }
        let (mut sinix, mut cosix) = sincos_of(im);
        let mut x = re;
        if x > CEXP_T {
            let exp_t = exp(CEXP_T);
            x -= CEXP_T;
            sinix *= exp_t;
            cosix *= exp_t;
            if x > CEXP_T {
                x -= CEXP_T;
                sinix *= exp_t;
                cosix *= exp_t;
            }
        }
        if x > CEXP_T {
            // Overflow (original real part of x > 3t).
            return (DBL_MAX * cosix, DBL_MAX * sinix);
        }
        let exp_val = exp(x);
        return (exp_val * cosix, exp_val * sinix);
    }
    if re.is_infinite() {
        if im.is_finite() {
            let value = if re.is_sign_negative() { 0.0 } else { INF };
            if im == 0.0 {
                return (value, im);
            }
            let (sinix, cosix) = sincos_of(im);
            return (copysign(value, cosix), copysign(value, sinix));
        }
        if !re.is_sign_negative() {
            return (INF, math_invalid(im));
        }
        return (0.0, copysign(0.0, im));
    }
    // The real part is NaN: the result is NaN + iNaN unless the imaginary
    // part is zero.
    if im == 0.0 {
        (M_NAN, im)
    } else {
        (M_NAN, M_NAN)
    }
}

/// libgcc's `__muldc3 (a, b, c, d)`, the product `(a + ib) (c + id)`, as
/// compiled into the reference `libm.so.6`: `(real, imaginary)`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn muldc3(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let ac = smul(a, c);
    let bd = smul(b, d);
    let ad = smul(a, d);
    let bc = smul(c, b);
    let x = ssub(ac, bd);
    let y = sadd(ad, bc);
    if !(x.is_nan() && y.is_nan()) {
        return (x, y);
    }
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let mut recalc = false;
    if is_inf(a) || is_inf(b) {
        // `z` is infinite: box the infinity and change NaNs in the other
        // factor to 0.
        a = copysign(if is_inf(a) { 1.0 } else { 0.0 }, a);
        b = copysign(if is_inf(b) { 1.0 } else { 0.0 }, b);
        if c.is_nan() {
            c = copysign(0.0, c);
        }
        if d.is_nan() {
            d = copysign(0.0, d);
        }
        recalc = true;
    }
    if is_inf(c) || is_inf(d) {
        c = copysign(if is_inf(c) { 1.0 } else { 0.0 }, c);
        d = copysign(if is_inf(d) { 1.0 } else { 0.0 }, d);
        if a.is_nan() {
            a = copysign(0.0, a);
        }
        if b.is_nan() {
            b = copysign(0.0, b);
        }
        recalc = true;
    }
    if !recalc && (is_inf(ac) || is_inf(bd) || is_inf(ad) || is_inf(bc)) {
        // Recover infinities from overflow by changing NaNs to 0.
        if a.is_nan() {
            a = copysign(0.0, a);
        }
        if b.is_nan() {
            b = copysign(0.0, b);
        }
        if c.is_nan() {
            c = copysign(0.0, c);
        }
        if d.is_nan() {
            d = copysign(0.0, d);
        }
        recalc = true;
    }
    if !recalc {
        return (x, y);
    }
    let ac = smul(a, c);
    let bd = smul(b, d);
    let ad = smul(a, d);
    let bc = smul(b, c);
    let x = smul(ssub(ac, bd), INF);
    let y = smul(INF, sadd(ad, bc));
    (x, y)
}

/// `cpow (x, c)` exactly as glibc 2.39 returns it on `x86_64`
/// (`math/s_cpow_template.c:22-26`, `cexp (c * clog (x))`): `x` and `c` are
/// `(real, imaginary)` pairs, and so is the result.
#[must_use]
pub fn cpow(x: (f64, f64), c: (f64, f64)) -> (f64, f64) {
    let (lr, li) = clog(x.0, x.1);
    let (cr, ci) = c;
    // GCC's inline complex multiplication `c * clog (x)`.
    let pr = ssub(smul(cr, lr), smul(ci, li));
    let pi = sadd(smul(cr, li), smul(ci, lr));
    let (pr, pi) = if pr.is_nan() || pi.is_nan() {
        muldc3(lr, li, cr, ci)
    } else {
        (pr, pi)
    };
    cexp(pr, pi)
}
