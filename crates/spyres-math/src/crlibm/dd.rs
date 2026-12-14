// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-level IEEE-754 double-precision helpers and non-FMA double-double
//! arithmetic transcribed from INRIA `crlibm 1.0beta4` (`crlibm_private.h`,
//! `crlibm_private.c`, LGPL-2.1-or-later).

#![allow(
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names
)]

/// `x86_64` SSE default NaN bit pattern returned by domain errors and invalid
/// operations (`0.0 / 0.0`, `(x - x) / 0.0`, `Inf - Inf`).
pub(crate) const X86_DEFAULT_NAN: u64 = crate::sse_ops::X86_DEFAULT_NAN;

/// Quiet bit in an IEEE-754 binary64 NaN payload.
pub(crate) const QUIET_BIT: u64 = 0x0008_0000_0000_0000;

/// Veltkamp/Dekker split constant `2^27 + 1` (`134217729.0`).
pub(crate) const DEKKER_SPLIT: f64 = 134_217_729.0;

/// Rounding-shift constant `2^52 + 2^51` (`6755399441055744.0`).
const TWO_52_51: f64 = 6_755_399_441_055_744.0;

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
pub(crate) const SQRTTWO52: f64 =
    4.503_599_627_370_496_000_000_000_000_000_000_000_000_000_000_000_00e+15;

/// Return the `x86_64` SSE default NaN (`0xFFF8_0000_0000_0000`).
#[inline]
pub(crate) fn x86_default_nan() -> f64 {
    f64::from_bits(X86_DEFAULT_NAN)
}

/// Return `x` with its IEEE-754 binary64 quiet NaN bit set (SSE2 `x + x`
/// semantics for NaN arguments across architectures).
#[inline]
pub(crate) fn quieted(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | QUIET_BIT)
}

/// Signed high 32-bit word (`xdb.i[HI]` in C).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn hi_i32(x: f64) -> i32 {
    (x.to_bits() >> 32) as i32
}

/// Unsigned high 32-bit word (`(uint32_t)xdb.i[HI]`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn hi_u32(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}

/// Signed low 32-bit word (`xdb.i[LO]` in C).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn lo_i32(x: f64) -> i32 {
    (x.to_bits() & 0xffff_ffff) as i32
}

/// Unsigned low 32-bit word (`(uint32_t)xdb.i[LO]`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn lo_u32(x: f64) -> u32 {
    (x.to_bits() & 0xffff_ffff) as u32
}

/// Assemble an `f64` from unsigned `(hi, lo)` 32-bit words.
#[inline]
pub(crate) fn from_hi_lo(hi: u32, lo: u32) -> f64 {
    f64::from_bits((u64::from(hi) << 32) | u64::from(lo))
}

/// Assemble an `f64` from signed `hi` (`i32`) and unsigned `lo` (`u32`).
#[inline]
#[allow(clippy::cast_sign_loss)]
pub(crate) fn from_i32_lo(hi: i32, lo: u32) -> f64 {
    from_hi_lo(hi as u32, lo)
}

/// Replace the high 32-bit word of `x` (`xdb.i[HI] = hi`).
#[inline]
#[allow(clippy::cast_sign_loss)]
pub(crate) fn with_hi_i32(x: f64, hi: i32) -> f64 {
    from_hi_lo(hi as u32, lo_u32(x))
}

/// Replace the unsigned low 32-bit word of `x` (`xdb.i[LO] = lo`).
#[inline]
pub(crate) fn with_lo_u32(x: f64, lo: u32) -> f64 {
    from_hi_lo(hi_u32(x), lo)
}

/// Decrement raw 64-bit representation (`xdb.l--` in C).
#[inline]
pub(crate) fn bits_dec(x: f64) -> f64 {
    f64::from_bits(x.to_bits().wrapping_sub(1))
}

/// Increment raw 64-bit representation (`xdb.l++` in C).
#[inline]
pub(crate) fn bits_inc(x: f64) -> f64 {
    f64::from_bits(x.to_bits().wrapping_add(1))
}

/// `DOUBLE2INT(d)`: round `d` using `+ (2^52 + 2^51)` and extract low `i32`.
#[inline]
pub(crate) fn double2int(d: f64) -> i32 {
    lo_i32(d + TWO_52_51)
}

/// `DOUBLE2LONGINT(d)`: round `d` (`|i| < 2^51 - 1`) using `+ (2^52 + 2^51)`
/// and extract sign-extended `i64`.
#[inline]
#[allow(clippy::cast_possible_wrap)]
pub(crate) fn double2longint(d: f64) -> i64 {
    let t = (d + TWO_52_51).to_bits() & 0x0007_ffff_ffff_ffff;
    if d >= 0.0 {
        t as i64
    } else {
        (t | 0xfff8_0000_0000_0000) as i64
    }
}

/// `TEST_AND_RETURN_RU` / `TEST_AND_COPY_RU`: returns `Some(ru)` when the
/// double-double `yh + yl` rounds unambiguously upwards with error bound `eps`,
/// or `None` when the accurate phase is required.
#[inline]
pub(crate) fn test_and_return_ru(yh: f64, yl: f64, eps: f64) -> Option<f64> {
    let yh_bits = yh.to_bits();
    let yl_bits = yl.to_bits();
    let yh_neg = (yh_bits >> 63) != 0;
    let yl_neg = (yl_bits >> 63) != 0;
    let yh_abs = yh_bits & 0x7fff_ffff_ffff_ffff;
    let yl_abs = f64::from_bits(yl_bits & 0x7fff_ffff_ffff_ffff);
    let u53 = f64::from_bits(
        (yh_abs & 0x7ff0_0000_0000_0000) + 0x0010_0000_0000_0000,
    );
    if yl_abs > eps * u53 {
        if yl_neg {
            Some(yh)
        } else if yh_neg {
            Some(f64::from_bits(yh_bits.wrapping_sub(1)))
        } else {
            Some(f64::from_bits(yh_bits.wrapping_add(1)))
        }
    } else {
        None
    }
}

/// `TEST_AND_RETURN_RD` / `TEST_AND_COPY_RD`: returns `Some(rd)` when the
/// double-double `yh + yl` rounds unambiguously downwards with error bound
/// `eps`, or `None` when the accurate phase is required.
#[inline]
pub(crate) fn test_and_return_rd(yh: f64, yl: f64, eps: f64) -> Option<f64> {
    let yh_bits = yh.to_bits();
    let yl_bits = yl.to_bits();
    let yh_neg = (yh_bits >> 63) != 0;
    let yl_neg = (yl_bits >> 63) != 0;
    let yh_abs = yh_bits & 0x7fff_ffff_ffff_ffff;
    let yl_abs = f64::from_bits(yl_bits & 0x7fff_ffff_ffff_ffff);
    let u53 = f64::from_bits(
        (yh_abs & 0x7ff0_0000_0000_0000) + 0x0010_0000_0000_0000,
    );
    if yl_abs > eps * u53 {
        if yl_neg {
            if yh_neg {
                Some(f64::from_bits(yh_bits.wrapping_add(1)))
            } else {
                Some(f64::from_bits(yh_bits.wrapping_sub(1)))
            }
        } else {
            Some(yh)
        }
    } else {
        None
    }
}

/// `TEST_AND_RETURN_RZ` / `TEST_AND_COPY_RZ`: returns `Some(rz)` when the
/// double-double `yh + yl` rounds unambiguously toward zero with error bound
/// `eps`, or `None` when the accurate phase is required.
#[inline]
pub(crate) fn test_and_return_rz(yh: f64, yl: f64, eps: f64) -> Option<f64> {
    let yh_bits = yh.to_bits();
    let yl_bits = yl.to_bits();
    let yh_neg = (yh_bits >> 63) != 0;
    let yl_neg = (yl_bits >> 63) != 0;
    let yh_abs = yh_bits & 0x7fff_ffff_ffff_ffff;
    let yl_abs = f64::from_bits(yl_bits & 0x7fff_ffff_ffff_ffff);
    let u53 = f64::from_bits(
        (yh_abs & 0x7ff0_0000_0000_0000) + 0x0010_0000_0000_0000,
    );
    if yl_abs > eps * u53 {
        if yl_neg == yh_neg {
            Some(yh)
        } else {
            Some(f64::from_bits(yh_bits.wrapping_sub(1)))
        }
    } else {
        None
    }
}

/// `Add12(s, r, a, b)` (`Fast2Sum`, requires `|a| >= |b|`): `s + r == a + b`.
#[inline]
pub(crate) fn add12(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    let r = b - z;
    (s, r)
}

/// `Add12Cond(s, r, a, b)` (branchless `2Sum`, matching `AVOID_BRANCHES = 1`).
#[inline]
pub(crate) fn add12_cond(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let u1 = s - a;
    let u2 = s - u1;
    let u3 = b - u1;
    let u4 = a - u2;
    let r = u4 + u3;
    (s, r)
}

/// `Add22(zh, zl, xh, xl, yh, yl)` (requires `|xh| >= |yh|`).
#[inline]
pub(crate) fn add22(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let r = xh + yh;
    let s = (((xh - r) + yh) + yl) + xl;
    let zh = r + s;
    let zl = (r - zh) + s;
    (zh, zl)
}

/// `Add22Cond(zh, zl, xh, xl, yh, yl)` (`AVOID_BRANCHES = 1`).
#[inline]
pub(crate) fn add22_cond(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let (v1, v2) = add12_cond(xh, yh);
    let v3 = xl + yl;
    let v4 = v2 + v3;
    add12(v1, v4)
}

/// `Add122(a, bh, bl)` (requires `|a| >= |bh|`).
#[inline]
pub(crate) fn add122(a: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (t1, t2) = add12(a, bh);
    let t3 = t2 + bl;
    add12(t1, t3)
}

/// `Add122Cond(a, bh, bl)`.
#[inline]
pub(crate) fn add122_cond(a: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (t1, t2) = add12_cond(a, bh);
    let t3 = t2 + bl;
    add12(t1, t3)
}

/// `Add212(ah, al, b)` (requires `|ah| >= |b|`).
#[inline]
pub(crate) fn add212(ah: f64, al: f64, b: f64) -> (f64, f64) {
    let (t1, t2) = add12(ah, b);
    let t3 = t2 + al;
    add12(t1, t3)
}

/// `Mul12(rh, rl, u, v)`: exact Veltkamp/Dekker product without hardware FMA.
#[inline]
pub(crate) fn mul12(u: f64, v: f64) -> (f64, f64) {
    let up = u * DEKKER_SPLIT;
    let vp = v * DEKKER_SPLIT;
    let u1 = (u - up) + up;
    let v1 = (v - vp) + vp;
    let u2 = u - u1;
    let v2 = v - v1;
    let rh = u * v;
    let rl = (((u1 * v1 - rh) + (u1 * v2)) + (u2 * v1)) + (u2 * v2);
    (rh, rl)
}

/// `Mul22(xh, xl, yh, yl)`: double-double multiplication (`|eps| <= 2^-102`).
#[inline]
pub(crate) fn mul22(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let up = xh * DEKKER_SPLIT;
    let vp = yh * DEKKER_SPLIT;
    let u1 = (xh - up) + up;
    let v1 = (yh - vp) + vp;
    let u2 = xh - u1;
    let v2 = yh - v1;
    let mh = xh * yh;
    let mut ml = (((u1 * v1 - mh) + (u1 * v2)) + (u2 * v1)) + (u2 * v2);
    ml += xh * yl + xl * yh;
    let zh = mh + ml;
    let zl = (mh - zh) + ml;
    (zh, zl)
}

/// `Mul122(a, bh, bl)`.
#[inline]
pub(crate) fn mul122(a: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (t1, t2) = mul12(a, bh);
    let t3 = a * bl;
    let t4 = t2 + t3;
    add12(t1, t4)
}

/// `MulAdd212(ch, cl, a, bh, bl)`.
#[inline]
pub(crate) fn mul_add212(
    ch: f64,
    cl: f64,
    a: f64,
    bh: f64,
    bl: f64,
) -> (f64, f64) {
    let (t1, t2) = mul12(a, bh);
    let (t3, t4) = add12(ch, t1);
    let t5 = bl * a;
    let t6 = cl + t2;
    let t7 = t5 + t6;
    let t8 = t7 + t4;
    add12(t3, t8)
}

/// `MulAdd22(ch, cl, ah, al, bh, bl)`.
#[inline]
pub(crate) fn mul_add22(
    ch: f64,
    cl: f64,
    ah: f64,
    al: f64,
    bh: f64,
    bl: f64,
) -> (f64, f64) {
    let (t1, t2) = mul12(ah, bh);
    let (t3, t4) = add12(ch, t1);
    let t5 = ah * bl;
    let t6 = al * bh;
    let t7 = t2 + cl;
    let t8 = t4 + t7;
    let t9 = t5 + t6;
    let t10 = t8 + t9;
    add12(t3, t10)
}

/// `Div22(xh, xl, yh, yl)`: double-double division (`(xh + xl) / (yh + yl)`).
#[inline]
pub(crate) fn div22(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let ch = xh / yh;
    let (uh, ul) = mul12(ch, yh);
    let mut cl = xh - uh;
    cl -= ul;
    cl += xl;
    cl -= ch * yl;
    cl /= yh;
    let pzh = ch + cl;
    let pzl = (ch - pzh) + cl;
    (pzh, pzl)
}

/// `sqrt12_64_unfiltered(x)`: double-double square root for normal `x > 0`.
#[inline]
pub(crate) fn sqrt12_64_unfiltered(x: f64) -> (f64, f64) {
    let xhi = hi_i32(x);
    let mut e = (xhi >> 20) - 1023;
    let mut m = with_hi_i32(x, (xhi & 0x000f_ffff) | 0x3ff0_0000);
    let half = 0.5;
    if (e & 1) != 0 {
        e += 1;
        m *= half;
    }
    let scale = from_i32_lo((e / 2 + 1023) << 20, 0);

    let r0 = SQRTPOLYC0
        + m * (SQRTPOLYC1
            + m * (SQRTPOLYC2 + m * (SQRTPOLYC3 + m * SQRTPOLYC4)));
    let r1 = half * r0 * (3.0 - m * (r0 * r0));
    let r2 = half * r1 * (3.0 - m * (r1 * r1));

    let (r2_sqh, r2_sql) = mul12(r2, r2);
    let (r2_phr2h, r2_phr2l) = add12(r2, half * r2);
    let (m_mr2h, m_mr2l) = mul12(m, r2);
    let (m_mr2_ch, m_mr2_cl) = mul22(m_mr2h, m_mr2l, r2_sqh, r2_sql);
    let mh_m_mr2_ch = -half * m_mr2_ch;
    let mh_m_mr2_cl = -half * m_mr2_cl;
    let (r3h, r3l) = add22(r2_phr2h, r2_phr2l, mh_m_mr2_ch, mh_m_mr2_cl);
    let (srtmh, srtml) = mul122(m, r3h, r3l);

    (scale * srtmh, scale * srtml)
}
