// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of glibc 2.39's `sin`, `cos`, `tan`, `atan`
//! and `atan2` (IBM Accurate Mathematical Library) as the MESA `26.4.1`
//! reference build's `libm.so.6` returns them on `x86_64` Linux (`#1301`).
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 2001-2024
//! Free Software Foundation, Inc., which is free software licensed under the
//! GNU Lesser General Public License, version 2.1 or (at your option) any later
//! version. The transcription keeps that licence. Sources: glibc tag
//! `glibc-2.39` (commit `ef321e23c20eebc6d6fb4044425c00e6df27b05f`), listed
//! with their SHA-256 in
//! `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`.
//!
//! # Which glibc code this is
//!
//! On a CPU with FMA and AVX2, glibc's `ifunc` resolvers
//! (`sysdeps/x86_64/fpu/multiarch/{s_sin,s_tan,s_atan,e_atan2}.c`, all using
//! `ifunc-avx-fma4.h`) select `__sin_fma`, `__cos_fma`, `__tan_fma`,
//! `__atan_fma` and `__ieee754_atan2_fma`: the generic
//! `sysdeps/ieee754/dbl-64/{s_sin,s_tan,s_atan,e_atan2}.c` compiled with
//! `-mfma -mavx2` (`sysdeps/x86_64/fpu/multiarch/Makefile:47-58`). GCC
//! contracts most `a * b + c` patterns of that source into `vfmadd`
//! instructions and defines `__FP_FAST_FMA`, which makes `dla.h` build
//! `EMULV` and `MUL12` from a fused multiply-add, so the rounding sequence is
//! the compiled one, not the C source read literally. Every function here
//! follows the instruction sequence of the variant in the reference host's
//! `libm.so.6` (Ubuntu `2.39-0ubuntu8.8`), one Rust operation per
//! instruction; each fused step is `fused_mul_add`, which rounds once on every
//! target, so the results are the same on `x86_64` and `aarch64`. Argument
//! reduction beyond 105,414,350 (`sin`, `cos`) or 1e8 (`tan`) calls `__branred`
//! (`sysdeps/ieee754/dbl-64/branred.c`), which is compiled once for baseline
//! `x86_64` (no contraction) and shared by every variant.
//!
//! `atan2` returns `__ieee754_atan2_fma` unchanged: the `atan2@@GLIBC_2.2.5`
//! compatibility wrapper only sets `errno` (or calls `__kernel_standard` when
//! `_LIB_VERSION` is `_SVID_`, which a program that does not set it never
//! sees).
//!
//! NaN results reproduce the `x86_64` SSE bit patterns of the reference build
//! (the default NaN `0xFFF8_0000_0000_0000` for `x - x` and `x / x` on an
//! infinity, the quieted input NaN otherwise), built from bits.

use super::{math_invalid, quieted};
use crate::fast_ops::fused_mul_add;
use crate::glibc_trig_data::{
    ATAN2_D11, ATAN2_D13, ATAN2_D3, ATAN2_D5, ATAN2_D7, ATAN2_D9, ATAN2_HPI,
    ATAN2_HPI1, ATAN2_INV16, ATAN2_MHPI, ATAN2_MOPI, ATAN2_MQPI, ATAN2_MTQPI,
    ATAN2_OPI, ATAN2_OPI1, ATAN2_QPI, ATAN2_TQPI, ATAN2_TWO500, ATAN2_TWOM500,
    ATAN_A, ATAN_B, ATAN_C, ATAN_D, ATAN_D11, ATAN_D13, ATAN_D3, ATAN_D5,
    ATAN_D7, ATAN_D9, ATAN_E, ATAN_HPI, ATAN_HPI1, ATAN_MHPI, BR_BIG, BR_BIG1,
    BR_HP0, BR_HP1, BR_MP1, BR_MP2, BR_T576, BR_TM24, BR_TM600, CIJ, SC_BIG,
    SC_HP0, SC_HP1, SC_HPINV, SC_MP1, SC_MP2, SC_PP3, SC_PP4, SC_S1, SC_S2,
    SC_S3, SC_S4, SC_S5, SC_TOINT, SINCOSTAB, TAN_D11, TAN_D3, TAN_D5, TAN_D7,
    TAN_D9, TAN_E0, TAN_E1, TAN_G1, TAN_G2, TAN_G3, TAN_G4, TAN_G5, TAN_GY2,
    TAN_HPINV, TAN_MFFTNHF, TAN_MP1, TAN_MP2, TAN_MP3, TAN_PP3, TAN_PP4,
    TAN_TOINT, TOVERP, XFG,
};

/// `sn3`, `sn5`, `cs2`, `cs4`, `cs6` (`sysdeps/ieee754/dbl-64/s_sin.c:80-84`),
/// the decimal literals rounded to nearest.
const SCT_SN3: u64 = 0xbfc5_5555_5555_5515;
const SCT_SN5: u64 = 0x3f81_1110_e829_872f;
const SCT_CS2: u64 = 0x3fe0_0000_0000_0000;
const SCT_CS4: u64 = 0xbfa5_5555_5555_5535;
const SCT_CS6: u64 = 0x3f56_c16b_edd9_e239;

/// `0xfff00000` as an `int4` (the high word of `-inf`).
const NEG_INF_HI: i32 = i32::from_be_bytes([0xff, 0xf0, 0x00, 0x00]);

const SIGN: u64 = 0x8000_0000_0000_0000;
/// `CN = 1 + 2^27` (`sysdeps/ieee754/dbl-64/dla.h:34`).
const CN: f64 = 134_217_729.0;
/// `0x1p52` (`sysdeps/ieee754/dbl-64/s_atan.c:42`, `e_atan2.c:42`).
const TWO52: f64 = 4_503_599_627_370_496.0;
/// `0.126` (`sysdeps/ieee754/dbl-64/s_sin.c:102`).
const SIN_TAYLOR_LIMIT: f64 = f64::from_bits(0x3fc0_20c4_9ba5_e354);

#[inline]
fn c(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// `-(a * b) + c`, one rounding (`vfnmadd`).
#[inline]
fn fnma(a: f64, b: f64, cc: f64) -> f64 {
    fused_mul_add(-a, b, cc)
}

#[inline]
fn copysign(mag: f64, sgn: f64) -> f64 {
    f64::from_bits((mag.to_bits() & !SIGN) | (sgn.to_bits() & SIGN))
}

/// High 32 bits of `x` as `int4` (`u.i[HIGH_HALF]`).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn hi(x: f64) -> i32 {
    (x.to_bits() >> 32) as u32 as i32
}

/// Low 32 bits of `x` as `int4` (`u.i[LOW_HALF]`).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lo(x: f64) -> i32 {
    x.to_bits() as u32 as i32
}

/// `EADD(x, y, z, zz)` (`dla.h:38-39`): `(z, zz)` with `z + zz = x + y`.
#[inline]
fn eadd(x: f64, y: f64) -> (f64, f64) {
    let z = x + y;
    let zz = if x.abs() > y.abs() {
        (x - z) + y
    } else {
        (y - z) + x
    };
    (z, zz)
}

/// `SINCOS_TABLE_LOOKUP` (`s_sin.c:70-77`) for `u = big + |x|`:
/// `(sn, ssn, cs, ccs)`.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn sincos_table(u: f64) -> (f64, f64, f64, f64) {
    let k = (lo(u) << 2) as usize;
    (
        c(SINCOSTAB[k]),
        c(SINCOSTAB[k + 1]),
        c(SINCOSTAB[k + 2]),
        c(SINCOSTAB[k + 3]),
    )
}

/// `do_cos(x, dx)` (`s_sin.c:97-114`): cosine of `x + dx` from the table and
/// the Taylor series, as contracted in `__sin_fma`/`__cos_fma`.
#[inline]
pub(super) fn do_cos(x: f64, dx: f64) -> f64 {
    let dx = if x < 0.0 { -dx } else { dx };
    let ax = x.abs();
    let u = c(SC_BIG) + ax;
    let x = (ax - (u - c(SC_BIG))) + dx;
    let xx = x * x;
    let s = fused_mul_add(x * xx, fused_mul_add(c(SCT_SN5), xx, c(SCT_SN3)), x);
    let cc = xx
        * fused_mul_add(
            fused_mul_add(c(SCT_CS6), xx, c(SCT_CS4)),
            xx,
            c(SCT_CS2),
        );
    let (sn, ssn, cs, ccs) = sincos_table(u);
    // `cor = (ccs - s * ssn - cs * c) - sn * s`.
    let cor = fnma(s, sn, fnma(cc, cs, fnma(ssn, s, ccs)));
    cs + cor
}

/// `do_sin(x, dx)` (`s_sin.c:121-139`, `TAYLOR_SIN` at `:57-63`): sine of
/// `x + dx`, as contracted in `__sin_fma`/`__cos_fma`.
#[inline]
pub(super) fn do_sin(x: f64, dx: f64) -> f64 {
    if x.abs() < SIN_TAYLOR_LIMIT {
        let xx = x * x;
        // `POLYNOMIAL (xx)` (`s_sin.c:48-50`).
        let p = fused_mul_add(
            fused_mul_add(
                fused_mul_add(
                    fused_mul_add(c(SC_S5), xx, c(SC_S4)),
                    xx,
                    c(SC_S3),
                ),
                xx,
                c(SC_S2),
            ),
            xx,
            c(SC_S1),
        );
        // `t = (POLYNOMIAL * x - 0.5 * dx) * xx + dx; res = x + t`.
        let t = fused_mul_add(fused_mul_add(p, x, -(0.5 * dx)), xx, dx);
        return x + t;
    }
    let xold = x;
    let dx = if x <= 0.0 { -dx } else { dx };
    let ax = x.abs();
    let u = c(SC_BIG) + ax;
    let x = ax - (u - c(SC_BIG));
    let xx = x * x;
    // `s = x + (dx + x * xx * (sn3 + xx * sn5))`.
    let s = x + fused_mul_add(
        x * xx,
        fused_mul_add(c(SCT_SN5), xx, c(SCT_SN3)),
        dx,
    );
    // `c = x * dx + xx * (cs2 + xx * (cs4 + xx * cs6))`.
    let cc = fused_mul_add(
        x,
        dx,
        xx * fused_mul_add(
            fused_mul_add(c(SCT_CS6), xx, c(SCT_CS4)),
            xx,
            c(SCT_CS2),
        ),
    );
    let (sn, ssn, cs, ccs) = sincos_table(u);
    // `cor = (ssn + s * ccs - sn * c) + cs * s`.
    let cor = fused_mul_add(cs, s, fnma(cc, sn, fused_mul_add(ccs, s, ssn)));
    copysign(sn + cor, xold)
}

/// `reduce_sincos(x, &a, &da)` (`s_sin.c:147-170`) for `|x| < 105414350`:
/// `(n, a, da)`.
#[inline]
#[allow(clippy::many_single_char_names)]
pub(super) fn reduce_sincos(x: f64) -> (i32, f64, f64) {
    let t = fused_mul_add(x, c(SC_HPINV), c(SC_TOINT));
    let xn = t - c(SC_TOINT);
    let y = fnma(xn, c(SC_MP2), fnma(xn, c(SC_MP1), x));
    let n = lo(t) & 3;
    let t2 = fnma(xn, c(SC_PP3), y);
    let db = fnma(xn, c(SC_PP3), y - t2);
    let b = fnma(xn, c(SC_PP4), t2);
    let db = db + fnma(xn, c(SC_PP4), t2 - b);
    (n, b, db)
}

/// `do_sincos(a, da, n)` (`s_sin.c:173-184`).
#[inline]
fn do_sincos(a: f64, da: f64, n: i32) -> f64 {
    let r = if n & 1 != 0 {
        do_cos(a, da)
    } else {
        do_sin(a, da)
    };
    if n & 2 != 0 {
        -r
    } else {
        r
    }
}

/// `__branred (x, &a, &aa)` (`sysdeps/ieee754/dbl-64/branred.c:49-143`):
/// `x = n * pi/2 + (a + aa)` for `|x| >= 105414350`, returning `(n mod 4, a,
/// aa)`. Baseline `x86_64` build: no contraction.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub(super) fn branred(x: f64) -> (i32, f64, f64) {
    let big = c(BR_BIG);
    let big1 = c(BR_BIG1);
    let tm24 = c(BR_TM24);
    let split = CN;

    // One pass over a half of the split argument (`branred.c:62-90` for `x1`,
    // `:92-122` for `x2`): `(sum, b, bb)`.
    let pass = |xx: f64| -> (f64, f64, f64) {
        let k = ((hi(xx) >> 20) & 2047) - 450;
        let k = (k / 24).max(0);
        let mut gor = f64::from_bits(BR_T576.wrapping_sub(
            (u64::try_from(k * 24).expect("k >= 0") << 20) << 32,
        ));
        let ku = usize::try_from(k).expect("k >= 0");
        let mut r = [0.0_f64; 6];
        for (i, ri) in r.iter_mut().enumerate() {
            *ri = xx * c(TOVERP[ku + i]) * gor;
            gor *= tm24;
        }
        let mut sum = 0.0;
        for ri in r.iter_mut().take(3) {
            let s = (*ri + big) - big;
            sum += s;
            *ri -= s;
        }
        let mut t = 0.0;
        for i in 0..6 {
            t += r[5 - i];
        }
        let bb = (((((r[0] - t) + r[1]) + r[2]) + r[3]) + r[4]) + r[5];
        let s = (t + big) - big;
        sum += s;
        t -= s;
        let b = t + bb;
        let bb = (t - b) + bb;
        let s = (sum + big1) - big1;
        sum -= s;
        (sum, b, bb)
    };

    let x = x * c(BR_TM600);
    let t = x * split;
    let x1 = t - (t - x);
    let x2 = x - x1;
    let (sum1, b1, bb1) = pass(x1);
    let (sum2, b2, bb2) = pass(x2);

    let mut sum = sum1 + sum2;
    let mut b = b1 + b2;
    let bb = if b1.abs() > b2.abs() {
        (b1 - b) + b2
    } else {
        (b2 - b) + b1
    };
    if b > 0.5 {
        b -= 1.0;
        sum += 1.0;
    } else if b < -0.5 {
        b += 1.0;
        sum -= 1.0;
    }
    let s = b + (bb + bb1 + bb2);
    let t = ((b - s) + bb) + (bb1 + bb2);
    let b = s * split;
    let t1 = b - (b - s);
    let t2 = s - t1;
    let b = s * c(BR_HP0);
    let bb = (((t1 * c(BR_MP1) - b) + t1 * c(BR_MP2)) + t2 * c(BR_MP1))
        + (t2 * c(BR_MP2) + s * c(BR_HP1) + t * c(BR_HP0));
    let s = b + bb;
    let t = (b - s) + bb;
    // `((int) sum) & 3`; `sum` is a small integer-valued double here.
    #[allow(clippy::cast_possible_truncation)]
    let n = (sum as i32) & 3;
    (n, s, t)
}

/// Sine exactly as glibc 2.39's `sin` returns it on `x86_64` with FMA and
/// AVX2 (`__sin_fma`, `sysdeps/ieee754/dbl-64/s_sin.c:206-262`).
///
/// Special cases: `sin(x) = x` for `|x| < 2^-26` (including `±0` and
/// subnormals), and NaN for an infinity (`0xFFF8_0000_0000_0000`) or a NaN
/// (quieted).
#[must_use]
pub fn sin(x: f64) -> f64 {
    let k = hi(x) & 0x7fff_ffff;
    if k < 0x3e50_0000 {
        x
    } else if k < 0x3feb_6000 {
        do_sin(x, 0.0)
    } else if k < 0x4003_68fd {
        let t = c(SC_HP0) - x.abs();
        copysign(do_cos(t, c(SC_HP1)), x)
    } else if k < 0x4199_21fb {
        let (n, a, da) = reduce_sincos(x);
        do_sincos(a, da, n)
    } else if k < 0x7ff0_0000 {
        let (n, a, da) = branred(x);
        do_sincos(a, da, n)
    } else {
        // `x / x`.
        math_invalid(x)
    }
}

/// Cosine exactly as glibc 2.39's `cos` returns it on `x86_64` with FMA and
/// AVX2 (`__cos_fma`, `sysdeps/ieee754/dbl-64/s_sin.c:272-328`).
///
/// Special cases: `cos(x) = 1` for `|x| < 2^-27`, and NaN for an infinity
/// (`0xFFF8_0000_0000_0000`) or a NaN (quieted).
#[must_use]
pub fn cos(x: f64) -> f64 {
    let k = hi(x) & 0x7fff_ffff;
    if k < 0x3e40_0000 {
        1.0
    } else if k < 0x3feb_6000 {
        do_cos(x, 0.0)
    } else if k < 0x4003_68fd {
        let y = c(SC_HP0) - x.abs();
        let a = y + c(SC_HP1);
        let da = (y - a) + c(SC_HP1);
        do_sin(a, da)
    } else if k < 0x4199_21fb {
        let (n, a, da) = reduce_sincos(x);
        do_sincos(a, da, n + 1)
    } else if k < 0x7ff0_0000 {
        let (n, a, da) = branred(x);
        do_sincos(a, da, n + 1)
    } else {
        math_invalid(x)
    }
}

/// `xfg[i][j]` (`utan.tbl`).
#[inline]
fn xfg(i: i32, j: usize) -> f64 {
    c(XFG[usize::try_from(i).expect("0 <= i < 186")][j])
}

/// `i = (int) (mfftnhf + 256 * w)`, contracted (`s_tan.c:96`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn tan_index(w: f64) -> i32 {
    fused_mul_add(256.0, w, c(TAN_MFFTNHF)) as i32
}

/// `pz = z + z * z2 * (e0 + z2 * e1)`, contracted.
#[inline]
fn tan_pz(z: f64) -> f64 {
    let z2 = z * z;
    fused_mul_add(z * z2, fused_mul_add(z2, c(TAN_E1), c(TAN_E0)), z)
}

/// `t2 = d3 + a2 * (d5 + a2 * (d7 + a2 * (d9 + a2 * d11)))`, contracted
/// (`s_tan.c:84-88`).
#[inline]
fn tan_poly(a2: f64) -> f64 {
    let t = fused_mul_add(c(TAN_D11), a2, c(TAN_D9));
    let t = fused_mul_add(t, a2, c(TAN_D7));
    let t = fused_mul_add(t, a2, c(TAN_D5));
    fused_mul_add(t, a2, c(TAN_D3))
}

/// The common tail of `__tan_fma` once `x` is reduced to `a + da`, with `n`
/// the parity of the quadrant (`s_tan.c:155-203`, `:211-258`, `:285-337`).
#[allow(clippy::many_single_char_names)]
fn tan_tail(a: f64, da: f64, n: bool) -> f64 {
    let (ya, yya, sy) = if a < 0.0 {
        (-a, -da, -1.0)
    } else {
        (a, da, 1.0)
    };
    if ya <= c(TAN_GY2) {
        let a2 = a * a;
        let t2 = fused_mul_add(a * a2, tan_poly(a2), da);
        if n {
            // `-cot`: `EADD (a, t2, b, db); DIV2 (1.0, 0.0, b, db, c, dc, ...)`.
            let (b, db) = eadd(a, t2);
            let t1 = 1.0 / b;
            // `MUL12 (t1, b, t3, t4)` with `__FP_FAST_FMA`.
            let t3 = t1 * b;
            let t4 = fused_mul_add(t1, b, -t3);
            let t2 = fnma(db, t1, ((1.0 - t3) - t4) + 0.0) / b;
            let cc = t1 + t2;
            let dc = (t1 - cc) + t2;
            -(cc + dc)
        } else {
            a + t2
        }
    } else {
        let i = tan_index(ya);
        let z = (ya - xfg(i, 0)) + yya;
        let pz = tan_pz(z);
        let fi = xfg(i, 1);
        let gi = xfg(i, 2);
        if n {
            let t2 = pz * (fi + gi) / (fi + pz);
            let y = gi - t2;
            (-sy) * y
        } else {
            let t2 = pz * (gi + fi) / (gi - pz);
            let y = fi + t2;
            sy * y
        }
    }
}

/// Tangent exactly as glibc 2.39's `tan` returns it on `x86_64` with FMA and
/// AVX2 (`__tan_fma`, `sysdeps/ieee754/dbl-64/s_tan.c:46-371`).
///
/// Special cases: `tan(x) = x` for `|x| <= 1.259e-8` (including `±0`), and
/// NaN for an infinity (`0xFFF8_0000_0000_0000`) or a NaN (quieted).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn tan(x: f64) -> f64 {
    // `x = +-INF, x = NaN` (`s_tan.c:66-73`).
    if (hi(x) & 0x7ff0_0000) == 0x7ff0_0000 {
        return math_invalid(x);
    }
    let w = if x < 0.0 { -x } else { x };
    if w <= c(TAN_G1) {
        return x;
    }
    if w <= c(TAN_G2) {
        // `s_tan.c:88-101`.
        let x2 = x * x;
        return fused_mul_add(x * x2, tan_poly(x2), x);
    }
    if w <= c(TAN_G3) {
        // `s_tan.c:104-117`.
        let i = tan_index(w);
        let z = w - xfg(i, 0);
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        let pz = tan_pz(z);
        let fi = xfg(i, 1);
        let gi = xfg(i, 2);
        let t2 = pz * (gi + fi) / (gi - pz);
        let y = fi + t2;
        return s * y;
    }
    if w <= c(TAN_G4) {
        // Reduction "i" (`s_tan.c:124-146`).
        let t = fused_mul_add(x, c(TAN_HPINV), c(TAN_TOINT));
        let xn = t - c(TAN_TOINT);
        let t1 = fnma(xn, c(TAN_MP2), fnma(xn, c(TAN_MP1), x));
        let n = (lo(t) & 1) != 0;
        let a = fnma(xn, c(TAN_MP3), t1);
        let da = fnma(xn, c(TAN_MP3), t1 - a);
        return tan_tail(a, da, n);
    }
    if w <= c(TAN_G5) {
        // Reduction "ii" (`s_tan.c:209-232`).
        let t = fused_mul_add(x, c(TAN_HPINV), c(TAN_TOINT));
        let xn = t - c(TAN_TOINT);
        let t1 = fnma(xn, c(TAN_MP2), fnma(xn, c(TAN_MP1), x));
        let n = (lo(t) & 1) != 0;
        let t = fnma(xn, c(TAN_PP3), t1);
        let da = fnma(xn, c(TAN_PP3), t1 - t);
        let a = fnma(xn, c(TAN_PP4), t);
        let da = da + fnma(xn, c(TAN_PP4), t - a);
        let (a, da) = eadd(a, da);
        return tan_tail(a, da, n);
    }
    // Reduction "iii" (`s_tan.c:283-290`).
    let (n, a, da) = branred(x);
    let (a, da) = eadd(a, da);
    tan_tail(a, da, (n & 1) != 0)
}

/// `cij[i][j]` (`uatan.tbl`).
#[inline]
fn cij(i: i32, j: usize) -> f64 {
    c(CIJ[usize::try_from(i).expect("0 <= i < 241")][j])
}

/// `i = (TWO52 + 256 * u) - TWO52; i -= 16` (`s_atan.c:100-101`), contracted.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn atan_index(u: f64) -> i32 {
    (fused_mul_add(u, 256.0, TWO52) - TWO52) as i32 - 16
}

/// `d3 + v * (d5 + v * (d7 + v * (d9 + v * (d11 + v * d13))))`, contracted,
/// with the `atnat.h` coefficients (identical in `atnat2.h`).
#[inline]
fn atan_poly(v: f64) -> f64 {
    let p = fused_mul_add(c(ATAN_D13), v, c(ATAN_D11));
    let p = fused_mul_add(p, v, c(ATAN_D9));
    let p = fused_mul_add(p, v, c(ATAN_D7));
    let p = fused_mul_add(p, v, c(ATAN_D5));
    fused_mul_add(p, v, c(ATAN_D3))
}

/// Arctangent exactly as glibc 2.39's `atan` returns it on `x86_64` with FMA
/// and AVX2 (`__atan_fma`, `sysdeps/ieee754/dbl-64/s_atan.c:47-170`).
///
/// Special cases: `atan(x) = x` for `|x| < 1.29e-8` (including `±0`),
/// `atan(±inf) = ±pi/2`, and a NaN input is returned quieted.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn atan(x: f64) -> f64 {
    let ux = hi(x);
    let dx = lo(x);
    // `x = NaN` (`s_atan.c:61-64`): `x + x`.
    if (ux & 0x7ff0_0000) == 0x7ff0_0000 && ((ux & 0x000f_ffff) | dx) != 0 {
        return quieted(x);
    }
    let u = if x < 0.0 { -x } else { x };
    if u < c(ATAN_C) {
        if u < c(ATAN_B) {
            if u < c(ATAN_A) {
                return x;
            }
            // `A <= u < B` (`:75-86`).
            let v = x * x;
            return fused_mul_add(x * v, atan_poly(v), x);
        }
        // `B <= u < C` (`:90-103`).
        let i = atan_index(u);
        let z = u - cij(i, 0);
        let yy = fused_mul_add(cij(i, 6), z, cij(i, 5));
        let yy = fused_mul_add(yy, z, cij(i, 4));
        let yy = fused_mul_add(yy, z, cij(i, 3));
        let yy = fused_mul_add(yy, z, cij(i, 2));
        let y = fused_mul_add(z, yy, cij(i, 1));
        return copysign(y, x);
    }
    if u < c(ATAN_D) {
        // `C <= u < D` (`:108-123`): `EMULV (w, u, t1, t2)` with
        // `__FP_FAST_FMA`.
        let w = 1.0 / u;
        let t1 = w * u;
        let t2 = fused_mul_add(w, u, -t1);
        let i = atan_index(w);
        let q = (1.0 - t1) - t2;
        // `z = (w - cij[i][0]) + w * q`.
        let z = fused_mul_add(q, w, w - cij(i, 0));
        let yy = fused_mul_add(cij(i, 6), z, cij(i, 5));
        let yy = fused_mul_add(yy, z, cij(i, 4));
        let yy = fused_mul_add(yy, z, cij(i, 3));
        let yy = fused_mul_add(yy, z, cij(i, 2));
        // `yy = HPI1 - z * yy`.
        let yy = fnma(z, yy, c(ATAN_HPI1));
        let t1 = c(ATAN_HPI) - cij(i, 1);
        return copysign(t1 + yy, x);
    }
    if u < c(ATAN_E) {
        // `D <= u < E` (`:128-145`).
        let w = 1.0 / u;
        let v = w * w;
        let t1 = w * u;
        let t2 = fused_mul_add(u, w, -t1);
        let poly = atan_poly(v);
        let wv = w * v;
        let q = (1.0 - t1) - t2;
        // `ESUB (HPI, w, t3, cor)`: `HPI > w`, so the first arm.
        let t3 = c(ATAN_HPI) - w;
        let cor = (c(ATAN_HPI) - t3) - w;
        // `yy = ((HPI1 + cor) - ww) - yy * (w * v)`, `ww = w * q`.
        let e = fnma(q, w, cor + c(ATAN_HPI1));
        let yy = fnma(wv, poly, e);
        return copysign(t3 + yy, x);
    }
    if x > 0.0 {
        c(ATAN_HPI)
    } else {
        c(ATAN_MHPI)
    }
}

/// `EMULV` with `__FP_FAST_FMA` (`dla.h:60-62`): `(z, zz)` with
/// `z + zz = x * y`.
#[inline]
fn emulv(x: f64, y: f64) -> (f64, f64) {
    let z = x * y;
    (z, fused_mul_add(x, y, -z))
}

/// `t3 = ((hpi1 + cor) - du) - zz`-style tails of `atan2` all use the same
/// polynomial `d3 + v * (d5 + ... + v * d13)`, contracted.
#[inline]
fn atan2_poly(v: f64) -> f64 {
    let p = fused_mul_add(c(ATAN2_D13), v, c(ATAN2_D11));
    let p = fused_mul_add(p, v, c(ATAN2_D9));
    let p = fused_mul_add(p, v, c(ATAN2_D7));
    let p = fused_mul_add(p, v, c(ATAN2_D5));
    fused_mul_add(p, v, c(ATAN2_D3))
}

/// Arctangent of `y / x` with the quadrant of `(x, y)`, exactly as glibc
/// 2.39's `atan2` returns it on `x86_64` with FMA and AVX2
/// (`__ieee754_atan2_fma`, `sysdeps/ieee754/dbl-64/e_atan2.c:55-367`, behind
/// the `atan2@@GLIBC_2.2.5` wrapper that only sets `errno`).
///
/// Special cases follow `e_atan2.c:68-166`: a NaN in `x` returns `x + y`
/// (the quieted `x`), a NaN in `y` returns the quieted `y`, `atan2(+-0, x)`
/// is `+-0` for `x > 0` or `x = +0` and `+-pi` for `x < 0` or `x = -0`, and
/// infinities give `+-pi/4`, `+-3pi/4`, `+-pi/2`, `+-0` or `+-pi`.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub fn atan2(y: f64, x: f64) -> f64 {
    const EP: i32 = 59_768_832;
    const EM: i32 = -59_768_832;
    let ux = hi(x);
    let dx = lo(x);
    let uy = hi(y);
    let dy = lo(y);

    // x = NaN or y = NaN (`e_atan2.c:68-82`).
    if (ux & 0x7ff0_0000) == 0x7ff0_0000 && ((ux & 0x000f_ffff) | dx) != 0 {
        return quieted(x);
    }
    if (uy & 0x7ff0_0000) == 0x7ff0_0000 && ((uy & 0x000f_ffff) | dy) != 0 {
        return quieted(y);
    }

    // y = +-0 (`:85-102`).
    if uy == 0 {
        if dy == 0 {
            return if ux >= 0 { 0.0 } else { c(ATAN2_OPI) };
        }
    } else if uy == i32::MIN && dy == 0 {
        return if ux >= 0 { -0.0 } else { c(ATAN2_MOPI) };
    }

    // x = +-0 (`:105-111`).
    if x == 0.0 {
        return if uy >= 0 { c(ATAN2_HPI) } else { c(ATAN2_MHPI) };
    }

    // x = +-INF (`:114-157`).
    if ux == 0x7ff0_0000 {
        if dx == 0 {
            if uy == 0x7ff0_0000 {
                if dy == 0 {
                    return c(ATAN2_QPI);
                }
            } else if uy == NEG_INF_HI {
                if dy == 0 {
                    return c(ATAN2_MQPI);
                }
            } else {
                return if uy >= 0 { 0.0 } else { -0.0 };
            }
        }
    } else if ux == NEG_INF_HI && dx == 0 {
        if uy == 0x7ff0_0000 {
            if dy == 0 {
                return c(ATAN2_TQPI);
            }
        } else if uy == NEG_INF_HI {
            if dy == 0 {
                return c(ATAN2_MTQPI);
            }
        } else {
            return if uy >= 0 { c(ATAN2_OPI) } else { c(ATAN2_MOPI) };
        }
    }

    // y = +-INF (`:160-166`).
    if uy == 0x7ff0_0000 {
        if dy == 0 {
            return c(ATAN2_HPI);
        }
    } else if uy == NEG_INF_HI && dy == 0 {
        return c(ATAN2_MHPI);
    }

    // Either x/y or y/x is very close to zero (`:169-195`).
    let mut ax = if x < 0.0 { -x } else { x };
    let mut ay = if y < 0.0 { -y } else { y };
    let de = (uy & 0x7ff0_0000) - (ux & 0x7ff0_0000);
    if de >= EP {
        return if y > 0.0 { c(ATAN2_HPI) } else { c(ATAN2_MHPI) };
    } else if de <= EM {
        if x > 0.0 {
            return copysign(ay / ax, y);
        }
        return if y > 0.0 { c(ATAN2_OPI) } else { c(ATAN2_MOPI) };
    }

    // Scale abs(x), abs(y) when either is extremely small or large
    // (`:198-208`).
    if ax < c(ATAN2_TWOM500) || ay < c(ATAN2_TWOM500) {
        ax *= c(ATAN2_TWO500);
        ay *= c(ATAN2_TWO500);
    }
    if ax > c(ATAN2_TWO500) || ay > c(ATAN2_TWO500) {
        ax *= c(ATAN2_TWOM500);
        ay *= c(ATAN2_TWOM500);
    }

    // x, y neither special nor extreme (`:211-221`).
    let (u, du) = if ay < ax {
        let u = ay / ax;
        let (v, vv) = emulv(ax, u);
        (u, ((ay - v) - vv) / ax)
    } else {
        let u = ax / ay;
        let (v, vv) = emulv(ay, u);
        (u, ((ax - v) - vv) / ay)
    };
    let inv16 = c(ATAN2_INV16);
    let hpi = c(ATAN2_HPI);
    let hpi1 = c(ATAN2_HPI1);

    if x > 0.0 {
        // (i) x > 0, abs(y) < abs(x): atan(ay / ax) (`:223-262`).
        if ay < ax {
            if u < inv16 {
                let v = u * u;
                let zz = fused_mul_add(u * v, atan2_poly(v), du);
                return copysign(u + zz, y);
            }
            let i = atan_index(u);
            let t3 = u - cij(i, 0);
            let (v, dv) = eadd(t3, du);
            let t1 = cij(i, 1);
            let t2 = cij(i, 2);
            let p = fused_mul_add(cij(i, 6), v, cij(i, 5));
            let p = fused_mul_add(p, v, cij(i, 4));
            let p = fused_mul_add(p, v, cij(i, 3));
            // `zz = v * t2 + (dv * t2 + v * v * p)`.
            let zz = fused_mul_add(v, t2, fused_mul_add(dv, t2, (v * v) * p));
            return copysign(t1 + zz, y);
        }
        // (ii) x > 0, abs(x) <= abs(y): pi/2 - atan(ax / ay) (`:264-289`).
        if u < inv16 {
            let v = u * u;
            let zz = (u * v) * atan2_poly(v);
            // `ESUB (hpi, u, t2, cor)`.
            let t2 = hpi - u;
            let cor = if hpi.abs() > u.abs() {
                (hpi - t2) - u
            } else {
                hpi - (u + t2)
            };
            let t3 = ((hpi1 + cor) - du) - zz;
            return copysign(t2 + t3, y);
        }
        let i = atan_index(u);
        let v = (u - cij(i, 0)) + du;
        let p = fused_mul_add(cij(i, 6), v, cij(i, 5));
        let p = fused_mul_add(p, v, cij(i, 4));
        let p = fused_mul_add(p, v, cij(i, 3));
        let p = fused_mul_add(p, v, cij(i, 2));
        let zz = fnma(v, p, hpi1);
        let t1 = hpi - cij(i, 1);
        return copysign(t1 + zz, y);
    }

    // (iii) x < 0, abs(x) < abs(y): pi/2 + atan(ax / ay) (`:293-318`).
    if ax < ay {
        if u < inv16 {
            let v = u * u;
            let zz = (u * v) * atan2_poly(v);
            let (t2, cor) = eadd(hpi, u);
            let t3 = ((hpi1 + cor) + du) + zz;
            return copysign(t2 + t3, y);
        }
        let i = atan_index(u);
        let v = (u - cij(i, 0)) + du;
        let p = fused_mul_add(cij(i, 6), v, cij(i, 5));
        let p = fused_mul_add(p, v, cij(i, 4));
        let p = fused_mul_add(p, v, cij(i, 3));
        let p = fused_mul_add(p, v, cij(i, 2));
        let zz = fused_mul_add(p, v, hpi1);
        let t1 = hpi + cij(i, 1);
        return copysign(t1 + zz, y);
    }

    // (iv) x < 0, abs(y) <= abs(x): pi - atan(ax / ay) (`:320-345`).
    let opi = c(ATAN2_OPI);
    let opi1 = c(ATAN2_OPI1);
    if u < inv16 {
        let v = u * u;
        let zz = (u * v) * atan2_poly(v);
        let t2 = opi - u;
        let cor = if opi.abs() > u.abs() {
            (opi - t2) - u
        } else {
            opi - (u + t2)
        };
        let t3 = ((opi1 + cor) - du) - zz;
        return copysign(t2 + t3, y);
    }
    let i = atan_index(u);
    let v = (u - cij(i, 0)) + du;
    let p = fused_mul_add(cij(i, 6), v, cij(i, 5));
    let p = fused_mul_add(p, v, cij(i, 4));
    let p = fused_mul_add(p, v, cij(i, 3));
    let p = fused_mul_add(p, v, cij(i, 2));
    let zz = fnma(v, p, opi1);
    let t1 = opi - cij(i, 1);
    copysign(t1 + zz, y)
}
