// SPDX-License-Identifier: GPL-3.0-or-later
//! Non-FMA triple-double arithmetic and final rounding helpers transcribed
//! from INRIA `crlibm 1.0beta4` (`triple-double.h`, `triple-double.c`,
//! LGPL-2.1-or-later).

#![allow(
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use super::dd::{
    add12, add12_cond, add22, add22_cond, bits_dec, bits_inc, hi_i32, lo_u32,
    mul12, mul122, mul22, SQRTTWO52,
};

const SQRTPOLYC0: f64 =
    2.503_852_366_958_887_909_476_061_395_253_054_797_649_383_544_921_88e+00;
const SQRTPOLYC1: f64 =
    -3.297_633_891_143_241_680_055_098_186_130_635_440_349_578_857_421_88e+00;
const SQRTPOLYC2: f64 =
    2.757_260_761_391_245_207_363_454_028_381_966_054_439_544_677_734_38e+00;
const SQRTPOLYC3: f64 =
    -1.152_337_257_779_338_486_329_834_267_962_723_970_413_208_007_812_50e+00;
const SQRTPOLYC4: f64 =
    1.869_000_666_798_009_691_049_742_286_850_232_630_968_093_872_070_31e-01;

/// `Renormalize3(ah, am, al)`.
#[inline]
pub(crate) fn renormalize3(ah: f64, am: f64, al: f64) -> (f64, f64, f64) {
    let (t1h, t1l) = add12(am, al);
    let (resh, t2l) = add12(ah, t1h);
    let (resm, resl) = add12(t2l, t1l);
    (resh, resm, resl)
}

/// `Mul23(ah, al, bh, bl)`: double-double times double-double to triple-double.
#[inline]
pub(crate) fn mul23(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t1) = mul12(ah, bh);
    let (t2, t3) = mul12(ah, bl);
    let (t4, t5) = mul12(al, bh);
    let t6 = al * bl;
    let (t7, t8) = add22_cond(t2, t3, t4, t5);
    let (t9, t10) = add12(t1, t6);
    let (resm, resl) = add22_cond(t7, t8, t9, t10);
    (resh, resm, resl)
}

/// `Mul233(ah, al, bh, bm, bl)`: double-double times triple-double.
#[inline]
pub(crate) fn mul233(
    ah: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = mul12(ah, bh);
    let (t2, t3) = mul12(ah, bm);
    let (t4, t5) = mul12(ah, bl);
    let (t6, t7) = mul12(al, bh);
    let (t8, t9) = mul12(al, bm);
    let t10 = al * bl;
    let (t11, t12) = add22_cond(t2, t3, t4, t5);
    let (t13, t14) = add22_cond(t6, t7, t8, t9);
    let (t15, t16) = add22_cond(t11, t12, t13, t14);
    let (t17, t18) = add12_cond(t1, t10);
    let (resm, resl) = add22_cond(t17, t18, t15, t16);
    (resh, resm, resl)
}

/// `Add33(ah, am, al, bh, bm, bl)`.
#[inline]
pub(crate) fn add33(
    ah: f64,
    am: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = add12(ah, bh);
    let (t2, t3) = add12_cond(am, bm);
    let t6 = al + bl;
    let (t7, t4) = add12_cond(t1, t2);
    let t5 = t3 + t4;
    let t8 = t5 + t6;
    let (resm, resl) = add12_cond(t7, t8);
    (resh, resm, resl)
}

/// `Add33Cond(ah, am, al, bh, bm, bl)`.
#[inline]
pub(crate) fn add33_cond(
    ah: f64,
    am: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = add12_cond(ah, bh);
    let (t2, t3) = add12_cond(am, bm);
    let t6 = al + bl;
    let (t7, t4) = add12_cond(t1, t2);
    let t5 = t3 + t4;
    let t8 = t5 + t6;
    let (resm, resl) = add12_cond(t7, t8);
    (resh, resm, resl)
}

/// `Add233(ah, al, bh, bm, bl)`.
#[inline]
pub(crate) fn add233(
    ah: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = add12(ah, bh);
    let (t2, t3) = add12_cond(al, bm);
    let (t4, t5) = add12_cond(t1, t2);
    let t6 = t3 + bl;
    let t7 = t6 + t5;
    let (resm, resl) = add12_cond(t4, t7);
    (resh, resm, resl)
}

/// `Add123(a, bh, bl)`.
#[inline]
pub(crate) fn add123(a: f64, bh: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t1) = add12(a, bh);
    let (resm, resl) = add12(t1, bl);
    (resh, resm, resl)
}

/// `Add23(ah, al, bh, bl)`.
#[inline]
pub(crate) fn add23(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t1) = add12(ah, bh);
    let (t2, t3) = add12_cond(al, bl);
    let (t4, t5) = add12_cond(t1, t2);
    let t6 = t3 + t5;
    let (resm, resl) = add12_cond(t4, t6);
    (resh, resm, resl)
}

/// `Add133(a, bh, bm, bl)`.
#[inline]
pub(crate) fn add133(a: f64, bh: f64, bm: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t1) = add12(a, bh);
    let (t2, t3) = add12_cond(t1, bm);
    let t4 = t3 + bl;
    let (resm, resl) = add12_cond(t2, t4);
    (resh, resm, resl)
}

/// `Add133Cond(a, bh, bm, bl)`.
#[inline]
pub(crate) fn add133_cond(
    a: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = add12_cond(a, bh);
    let (t2, t3) = add12_cond(t1, bm);
    let t4 = t3 + bl;
    let (resm, resl) = add12_cond(t2, t4);
    (resh, resm, resl)
}

/// `Add233Cond(ah, al, bh, bm, bl)`.
#[inline]
pub(crate) fn add233_cond(
    ah: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = add12_cond(ah, bh);
    let (t2, t3) = add12_cond(al, bm);
    let (t4, t5) = add12_cond(t1, t2);
    let t6 = t3 + bl;
    let t7 = t6 + t5;
    let (resm, resl) = add12_cond(t4, t7);
    (resh, resm, resl)
}

/// `Mul33(ah, am, al, bh, bm, bl)`.
#[inline]
pub(crate) fn mul33(
    ah: f64,
    am: f64,
    al: f64,
    bh: f64,
    bm: f64,
    bl: f64,
) -> (f64, f64, f64) {
    let (resh, t1) = mul12(ah, bh);
    let (t2, t3) = mul12(ah, bm);
    let (t4, t5) = mul12(am, bh);
    let (t6, t7) = mul12(am, bm);
    let t8 = ah * bl;
    let t9 = al * bh;
    let t10 = am * bl;
    let t11 = al * bm;
    let t12 = t8 + t9;
    let t13 = t10 + t11;
    let (t14, t15) = add12_cond(t1, t6);
    let t16 = t7 + t15;
    let t17 = t12 + t13;
    let t18 = t16 + t17;
    let (t19, t20) = add12_cond(t14, t18);
    let (t21, t22) = add22_cond(t2, t3, t4, t5);
    let (resm, resl) = add22_cond(t21, t22, t19, t20);
    (resh, resm, resl)
}

/// `Mul133(a, bh, bm, bl)`.
#[inline]
pub(crate) fn mul133(a: f64, bh: f64, bm: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t2) = mul12(a, bh);
    let (t3, t4) = mul12(a, bm);
    let t5 = a * bl;
    let (t9, t7) = add12_cond(t2, t3);
    let t8 = t4 + t5;
    let t10 = t7 + t8;
    let (resm, resl) = add12_cond(t9, t10);
    (resh, resm, resl)
}

/// `Mul123(a, bh, bl)`.
#[inline]
pub(crate) fn mul123(a: f64, bh: f64, bl: f64) -> (f64, f64, f64) {
    let (resh, t1) = mul12(a, bh);
    let (t2, t3) = mul12(a, bl);
    let (t5, t4) = add12_cond(t1, t2);
    let t6 = t3 + t4;
    let (resm, resl) = add12_cond(t5, t6);
    (resh, resm, resl)
}

/// `ReturnRoundToNearest3` / `RoundToNearest3`.
#[inline]
pub(crate) fn round_to_nearest3(xh: f64, xm: f64, xl: f64) -> f64 {
    let t1 = bits_dec(xh);
    let t4 = bits_inc(xh);
    let t2 = xh - t1;
    let t3 = t2 * -0.5;
    let t5 = t4 - xh;
    let t6 = t5 * 0.5;
    if xm != t3 && xm != t6 {
        xh + xm
    } else if xm * xl > 0.0 {
        if xh * xl > 0.0 {
            t4
        } else {
            t1
        }
    } else {
        xh
    }
}

/// `ReturnRoundToNearest3Other`: used by `sinh_rn` / `cosh_rn` (if needed).
#[inline]
#[allow(dead_code)]
pub(crate) fn round_to_nearest3_other(xh: f64, xm: f64, xl: f64) -> f64 {
    let (mut t3, t4) = add12(xm, xl);
    if t4 != 0.0 && (lo_u32(t3) & 1) == 0 {
        let t3_neg = (hi_i32(t3).cast_unsigned() & 0x8000_0000) != 0;
        if (t4 > 0.0) ^ t3_neg {
            t3 = bits_inc(t3);
        } else {
            t3 = bits_dec(t3);
        }
    }
    xh + t3
}

/// `ReturnRoundUpwards3` / `RoundUpwards3`.
#[inline]
pub(crate) fn round_upwards3(xh: f64, xm: f64, xl: f64) -> f64 {
    let (t1, t2) = add12(xh, xm);
    let t3 = t2 + xl;
    if t3 > 0.0 {
        if t1 > 0.0 {
            bits_inc(t1)
        } else {
            bits_dec(t1)
        }
    } else {
        t1
    }
}

/// `ReturnRoundDownwards3` / `RoundDownwards3`.
#[inline]
pub(crate) fn round_downwards3(xh: f64, xm: f64, xl: f64) -> f64 {
    let (t1, t2) = add12(xh, xm);
    let t3 = t2 + xl;
    if t3 < 0.0 {
        if t1 > 0.0 {
            bits_dec(t1)
        } else {
            bits_inc(t1)
        }
    } else {
        t1
    }
}

/// `ReturnRoundTowardsZero3` / `RoundTowardsZero3`.
#[inline]
pub(crate) fn round_towards_zero3(xh: f64, xm: f64, xl: f64) -> f64 {
    let (t1, t2) = add12(xh, xm);
    let t3 = t2 + xl;
    if t1 > 0.0 {
        if t3 < 0.0 {
            bits_dec(t1)
        } else {
            t1
        }
    } else if t3 > 0.0 {
        bits_dec(t1)
    } else {
        t1
    }
}

/// `ReturnRoundUpwards3Unfiltered(xh, xm, xl, wca)`.
#[inline]
pub(crate) fn round_upwards3_unfiltered(
    xh: f64,
    xm: f64,
    xl: f64,
    wca: f64,
) -> f64 {
    let (t1, t2) = add12(xh, xm);
    let t3 = t2 + xl;
    if t3 > 0.0 {
        let tdb2_exp = hi_i32(wca * t3) & 0x7ff0_0000;
        let tdb_exp = hi_i32(t1) & 0x7ff0_0000;
        if tdb2_exp < tdb_exp {
            return t1;
        }
        if t1 > 0.0 {
            bits_inc(t1)
        } else {
            bits_dec(t1)
        }
    } else {
        t1
    }
}

/// `ReturnRoundDownwards3Unfiltered(xh, xm, xl, wca)`.
#[inline]
pub(crate) fn round_downwards3_unfiltered(
    xh: f64,
    xm: f64,
    xl: f64,
    wca: f64,
) -> f64 {
    let (t1, t2) = add12(xh, xm);
    let t3 = t2 + xl;
    if t3 < 0.0 {
        let tdb2_exp = hi_i32(wca * t3) & 0x7ff0_0000;
        let tdb_exp = hi_i32(t1) & 0x7ff0_0000;
        if tdb2_exp < tdb_exp {
            return t1;
        }
        if t1 > 0.0 {
            bits_dec(t1)
        } else {
            bits_inc(t1)
        }
    } else {
        t1
    }
}

/// `ReturnRoundTowardsZero3Unfiltered(xh, xm, xl, wca)`.
#[inline]
pub(crate) fn round_towards_zero3_unfiltered(
    xh: f64,
    xm: f64,
    xl: f64,
    wca: f64,
) -> f64 {
    if xh > 0.0 {
        round_downwards3_unfiltered(xh, xm, xl, wca)
    } else {
        round_upwards3_unfiltered(xh, xm, xl, wca)
    }
}

/// `Sqrt13(x)`: triple-double square root for non-negative `x`.
#[inline]
pub(crate) fn sqrt13(x: f64) -> (f64, f64, f64) {
    if x == 0.0 {
        return (x, 0.0, 0.0);
    }
    let mut e = 0_i32;
    let mut xval = x;
    if hi_i32(xval) < 0x0010_0000 {
        e = -52;
        xval *= SQRTTWO52;
    }
    let xhi = hi_i32(xval);
    e += (xhi >> 20) - 1023;
    let mut m = super::dd::with_hi_i32(xval, (xhi & 0x000f_ffff) | 0x3ff0_0000);
    if (e & 1) != 0 {
        e += 1;
        m *= 0.5;
    }
    let scale = super::dd::from_i32_lo((e / 2 + 1023) << 20, 0);

    let r0 = SQRTPOLYC0
        + m * (SQRTPOLYC1
            + m * (SQRTPOLYC2 + m * (SQRTPOLYC3 + m * SQRTPOLYC4)));
    let r1 = 0.5 * r0 * (3.0 - m * (r0 * r0));
    let r2 = 0.5 * r1 * (3.0 - m * (r1 * r1));

    let (r2_sqh, r2_sql) = mul12(r2, r2);
    let (r2_phr2h, r2_phr2l) = add12(r2, 0.5 * r2);
    let (m_mr2h, m_mr2l) = mul12(m, r2);
    let (m_mr2_ch, m_mr2_cl) = mul22(m_mr2h, m_mr2l, r2_sqh, r2_sql);
    let (r3h, r3l) =
        add22(r2_phr2h, r2_phr2l, -0.5 * m_mr2_ch, -0.5 * m_mr2_cl);

    let (r3_sqh, r3_sql) = mul22(r3h, r3l, r3h, r3l);
    let (_, m_mr3_sql) = mul22(m, 0.0, r3_sqh, r3_sql);
    let (r4h, r4l) = mul22(r3h, r3l, 1.0, -0.5 * m_mr3_sql);

    let (r4_sqh, r4_sqm, r4_sql) = mul23(r4h, r4l, r4h, r4l);
    let (m4ho, m4mo, m4lo) = mul133(m, r4_sqh, r4_sqm, r4_sql);
    let (_, m_mr4_sqm, m_mr4_sql) = renormalize3(m4ho, m4mo, m4lo);
    let (r5h, r5m, r5l) =
        mul233(r4h, r4l, 1.0, -0.5 * m_mr4_sqm, -0.5 * m_mr4_sql);
    let (sho, smo, slo) = mul133(m, r5h, r5m, r5l);
    let (srtmh, srtmm, srtml) = renormalize3(sho, smo, slo);

    (scale * srtmh, scale * srtmm, scale * srtml)
}

/// `Recpr33(dh, dm, dl)`: triple-double reciprocal `1 / (dh + dm + dl)`.
#[inline]
pub(crate) fn recpr33(dh: f64, dm: f64, dl: f64) -> (f64, f64, f64) {
    let rec_r1 = 1.0 / dh;
    let (rec_t1, rec_t2) = mul12(rec_r1, dh);
    let rec_t3 = rec_t1 - 1.0;
    let (rec_t4, rec_t5) = add12_cond(rec_t3, rec_t2);
    let (rec_t6, rec_t7) = mul12(rec_r1, dm);
    let (rec_t8, rec_t9) = add12(-1.0, rec_t6);
    let rec_t10 = rec_t9 + rec_t7;
    let (rec_t11, rec_t12) = add12(rec_t8, rec_t10);
    let neg_r1 = -rec_r1;
    let (rec_t13, rec_t14) = add22_cond(rec_t4, rec_t5, rec_t11, rec_t12);
    let (rec_r2h, rec_r2l) = mul122(neg_r1, rec_t13, rec_t14);
    let (rec_t15, rec_t16, rec_t17) = mul233(rec_r2h, rec_r2l, dh, dm, dl);
    let (_, rec_t19, rec_t20) = renormalize3(rec_t15, rec_t16, rec_t17);
    let (rec_t21, rec_t22, rec_t23) =
        mul233(rec_r2h, rec_r2l, -1.0, rec_t19, rec_t20);
    renormalize3(-rec_t21, -rec_t22, -rec_t23)
}
