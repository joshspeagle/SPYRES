// SPDX-License-Identifier: GPL-3.0-or-later
//! Real power routine `pow_rn` transcribed from INRIA `crlibm 1.0beta4`
//! (`pow.c` including SPYRES exact-case/subnormal/NaN patches, LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use super::dd::{
    add12, add122, add12_cond, add212, add22, from_i32_lo, hi_i32, lo_i32,
    lo_u32, mul12, mul22, mul_add22, quieted, with_hi_i32, with_lo_u32,
    x86_default_nan,
};
use super::tables::pow as pow_tbl;
use super::td::{
    add133, add23, add233, add33, mul133, mul233, mul33, renormalize3,
};

#[inline]
fn is_odd_integer(x: f64) -> bool {
    (((x.abs() + 0.900_719_925_474_099_2e16) - 0.900_719_925_474_099_2e16)
        - x.abs())
    .abs()
        == 1.0
}

#[inline]
fn is_integer(x: f64) -> bool {
    x.abs() >= 0.450_359_962_737_049_6e16
        || ((x.abs() + 0.450_359_962_737_049_6e16) - 0.450_359_962_737_049_6e16)
            == x.abs()
}

/// Decompose finite positive `x` into `(m, e)` such that `x = m * 2^e` with
/// odd integer `m`.
#[inline]
fn decompose(x: f64) -> (f64, i32) {
    let mut xval = x;
    let mut ex = 0_i32;
    if (hi_i32(xval) as u32 & 0xfff0_0000) == 0 {
        xval = x * 0.180_143_985_094_819_84e17;
        ex = -54;
    }
    let xhi = hi_i32(xval);
    ex += (xhi >> 20) - 1023;
    let mant_bits =
        (xval.to_bits() & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
    let d = mant_bits.trailing_zeros() as i32;
    let res_m = f64::from_bits(
        (xval.to_bits() & 0x800f_ffff_ffff_ffff)
            | (u64::from(((1075 - d) << 20) as u32) << 32),
    );
    (res_m, d - 52 + ex)
}

/// `log2_130` (`pow.c:102-172`).
#[inline]
fn log2_130(index: usize, ed: f64, xh: f64, xm: f64) -> (f64, f64, f64) {
    let mut p = pow_tbl::LOG2_130_P_COEFF_13H;
    p = pow_tbl::LOG2_130_P_COEFF_12H + p * xh;
    p = pow_tbl::LOG2_130_P_COEFF_11H + p * xh;
    p = pow_tbl::LOG2_130_P_COEFF_10H + p * xh;
    let (p9h, p9m) = add12(pow_tbl::LOG2_130_P_COEFF_9H, p * xh);
    let (p10h, p10m) = mul22(p9h, p9m, xh, xm);
    let (p11h, p11m) = add122(pow_tbl::LOG2_130_P_COEFF_8H, p10h, p10m);
    let (p12h, p12m) = mul_add22(
        pow_tbl::LOG2_130_P_COEFF_7H,
        pow_tbl::LOG2_130_P_COEFF_7M,
        xh,
        xm,
        p11h,
        p11m,
    );
    let (p13h, p13m) = mul_add22(
        pow_tbl::LOG2_130_P_COEFF_6H,
        pow_tbl::LOG2_130_P_COEFF_6M,
        xh,
        xm,
        p12h,
        p12m,
    );
    let (p14h, p14m) = mul_add22(
        pow_tbl::LOG2_130_P_COEFF_5H,
        pow_tbl::LOG2_130_P_COEFF_5M,
        xh,
        xm,
        p13h,
        p13m,
    );
    let (p15h, p15m) = mul22(p14h, p14m, xh, xm);
    let (p16h, p16m, p16l) = add23(
        pow_tbl::LOG2_130_P_COEFF_4H,
        pow_tbl::LOG2_130_P_COEFF_4M,
        p15h,
        p15m,
    );
    let (p17h, p17m, p17l) = mul233(xh, xm, p16h, p16m, p16l);
    let (p18h, p18m, p18l) = add233(
        pow_tbl::LOG2_130_P_COEFF_3H,
        pow_tbl::LOG2_130_P_COEFF_3M,
        p17h,
        p17m,
        p17l,
    );
    let (p19h, p19m, p19l) = mul233(xh, xm, p18h, p18m, p18l);
    let (p20h, p20m, p20l) = add33(
        pow_tbl::LOG2_130_P_COEFF_2H,
        pow_tbl::LOG2_130_P_COEFF_2M,
        pow_tbl::LOG2_130_P_COEFF_2L,
        p19h,
        p19m,
        p19l,
    );
    let (p21h, p21m, p21l) = mul233(xh, xm, p20h, p20m, p20l);
    let (p21_1h, p21_1m, p21_1l) = renormalize3(p21h, p21m, p21l);
    let (p22h, p22m, p22l) = add33(
        pow_tbl::LOG2_130_P_COEFF_1H,
        pow_tbl::LOG2_130_P_COEFF_1M,
        pow_tbl::LOG2_130_P_COEFF_1L,
        p21_1h,
        p21_1m,
        p21_1l,
    );
    let (p_resh, p_resm, p_resl) = mul233(xh, xm, p22h, p22m, p22l);

    let entry = pow_tbl::ARGREDTABLE[index];
    let (log2yh, log2ym, log2yl) = add33(
        entry.logih,
        entry.logim,
        entry.logil,
        p_resh,
        p_resm,
        p_resl,
    );
    let (log2xh, log2xm, log2xl) = add133(ed, log2yh, log2ym, log2yl);
    renormalize3(log2xh, log2xm, log2xl)
}

/// `exp2_120` (`pow.c:183-258`).
#[inline]
fn exp2_120(xh: f64, xm: f64, xl: f64) -> (i32, f64, f64, f64) {
    let xh_mult = xh * pow_tbl::TWO13;
    let shifted = pow_tbl::SHIFT_CONST + xh_mult;
    let rh_mult = xh_mult - (shifted - pow_tbl::SHIFT_CONST);
    let r = rh_mult * pow_tbl::TWO_M13;
    let k = lo_i32(shifted);
    let h = k >> 13;
    let index1 = (k as usize) & pow_tbl::INDEXMASK1;
    let index2 = ((k as usize) & pow_tbl::INDEXMASK2) >> 5;

    let (t1h, t2) = add12_cond(r, xm);
    let (t1m, t1l) = add12_cond(t2, xl);
    let (rh, t3) = add12(t1h, t1m);
    let (rm, rl) = add12(t3, t1l);

    let mut p = pow_tbl::EXP2_120_P_COEFF_6H;
    p = pow_tbl::EXP2_120_P_COEFF_5H + p * rh;
    let (p5h, p5m) = add12(pow_tbl::EXP2_120_P_COEFF_4H, p * rh);
    let (p6h, p6m) = mul_add22(
        pow_tbl::EXP2_120_P_COEFF_3H,
        pow_tbl::EXP2_120_P_COEFF_3M,
        rh,
        rm,
        p5h,
        p5m,
    );
    let (p7h, p7m) = mul_add22(
        pow_tbl::EXP2_120_P_COEFF_2H,
        pow_tbl::EXP2_120_P_COEFF_2M,
        rh,
        rm,
        p6h,
        p6m,
    );
    let (p8h, p8m) = mul22(p7h, p7m, rh, rm);
    let (p9h, p9m, p9l) = add23(
        pow_tbl::EXP2_120_P_COEFF_1H,
        pow_tbl::EXP2_120_P_COEFF_1M,
        p8h,
        p8m,
    );
    let (p10h, p10m, p10l) = mul33(rh, rm, rl, p9h, p9m, p9l);
    let (p11h, p11m, p11l) =
        add133(pow_tbl::EXP2_120_P_COEFF_0H, p10h, p10m, p10l);
    let (p_resh, p_resm, p_resl) = renormalize3(p11h, p11m, p11l);

    let tbl1 = pow_tbl::TWO_POWER_INDEX1[index1];
    let tbl2 = pow_tbl::TWO_POWER_INDEX2[index2];
    let (tables_h, tables_m, tables_l) =
        mul33(tbl1.hi, tbl1.mi, tbl1.lo, tbl2.hi, tbl2.mi, tbl2.lo);
    let (exp2h, exp2m, exp2l) =
        mul33(tables_h, tables_m, tables_l, p_resh, p_resm, p_resl);
    let (rh_out, rm_out, rl_out) = renormalize3(exp2h, exp2m, exp2l);
    (h, rh_out, rm_out, rl_out)
}

/// `pow_120` (`pow.c:279-293`).
fn pow_120(
    y: f64,
    index: usize,
    ed: f64,
    zh: f64,
    zm: f64,
) -> (i32, f64, f64, f64, f64) {
    let (log2xh, log2xm, log2xl) = log2_130(index, ed, zh, zm);
    let (ylog2xh, ylog2xm, ylog2xl) = mul133(y, log2xh, log2xm, log2xl);
    let (h, powh, powm, powl) = exp2_120(ylog2xh, ylog2xm, ylog2xl);
    (h, powh, powm, powl, log2xh)
}

/// `pow_round_and_check_rn` (`pow.c:326-519`).
fn pow_round_and_check_rn(
    mut h: i32,
    mut powh: f64,
    mut powm: f64,
    mut powl: f64,
) -> Result<f64, (i32, f64, f64)> {
    if powh < 1.0 || (powh == 1.0 && powm < 0.0) {
        powh *= 2.0;
        powm *= 2.0;
        powl *= 2.0;
        h -= 1;
    }
    if powh > 2.0 || (powh == 2.0 && powm >= 0.0) {
        powh *= 0.5;
        powm *= 0.5;
        powl *= 0.5;
        h += 1;
    }

    let (mut th, tm, tl, k) = if h <= -1023 {
        let twodb = from_i32_lo((h + (1074 + 1023)) << 20, 0);
        let two_h1074_powh = twodb * powh;
        let two_h1074_powm = twodb * powm;
        let shifted_powh = pow_tbl::TWO52 + two_h1074_powh;
        let th_loc = shifted_powh - pow_tbl::TWO52;
        let delta = two_h1074_powh - th_loc;
        let (tm_loc, tl_loc) = add12_cond(delta, two_h1074_powm);
        (th_loc, tm_loc, tl_loc, -1074_i32)
    } else {
        (
            powh * pow_tbl::TWO52,
            powm * pow_tbl::TWO52,
            powl * pow_tbl::TWO52,
            h - 52,
        )
    };

    let (g, kh, kl) = (k, th, tm);
    let (t1m, t1l) = if tm > 0.0 { (-tm, -tl) } else { (tm, tl) };
    let delta = ((0.5 + t1m) - t1l).abs();
    let scaled_th = th * pow_tbl::PRECISEROUNDCST;

    if delta > scaled_th {
        if tm.abs() >= 0.5 {
            if tm.abs() == 0.5 {
                if tm < 0.0 {
                    if tl < 0.0 {
                        th -= 1.0;
                    }
                } else if tl > 0.0 {
                    th += 1.0;
                }
            } else if tm < 0.0 {
                th -= 1.0;
            } else {
                th += 1.0;
            }
        }
        let k1 = k >> 1;
        let k2 = k - k1;
        let twodb = from_i32_lo((k1 + 1023) << 20, 0);
        let two2db = from_i32_lo((k2 + 1023) << 20, 0);
        return Ok(two2db * (twodb * th));
    }

    Err((g, kh, kl))
}

/// `pow_exact_case` (`pow.c:547-742`).
fn pow_exact_case(
    x: f64,
    y: f64,
    g: i32,
    kh: f64,
    kl: f64,
    log2xh: f64,
) -> Option<f64> {
    let mut xval = x;
    if (hi_i32(xval) as u32 & 0xfff0_0000) == 0 {
        xval *= 0.450_359_962_737_049_6e16;
    }
    if ((hi_i32(xval) & 0x000f_ffff) | (lo_u32(xval) as i32)) == 0 {
        let shifted_y = 0.675_539_944_105_574_4e16 + y;
        let yh = shifted_y - 0.675_539_944_105_574_4e16;
        let yl = y - yh;
        let eyh = log2xh * yh;
        let eyl = log2xh * yl;
        let delta = ((0.675_539_944_105_574_4e16 + eyh)
            - 0.675_539_944_105_574_4e16)
            - eyh;
        if delta != eyl {
            return None;
        }
    } else {
        if !(0.0..=35.0).contains(&y) {
            return None;
        }
        let (n, f_exp) = decompose(y);
        if n > 35.0 || f_exp < -5 {
            return None;
        }
        if f_exp < 0 {
            let (_, e_exp) = decompose(x);
            let ey = f64::from(e_exp) * y;
            let shifted_ey = 0.675_539_944_105_574_4e16 + ey;
            let nearest_ey = shifted_ey - 0.675_539_944_105_574_4e16;
            if nearest_ey != ey {
                return None;
            }
            let scale = from_i32_lo(((g - lo_i32(shifted_ey)) + 1023) << 20, 0);
            let value = (if kl == 0.0 { kh } else { kl }) * scale;
            if !is_odd_integer(value) {
                return None;
            }
        }
    }

    let g1 = g >> 1;
    let g2 = g - g1;
    let mut temp = from_i32_lo((g1 + 1023) << 20, 0);
    let temp2 = from_i32_lo((g2 + 1023) << 20, 0);
    temp *= kh * temp2;

    if kl != 0.0 && (lo_u32(temp) & 1) != 0 {
        if kl > 0.0 {
            temp = f64::from_bits(temp.to_bits().wrapping_add(1));
        } else {
            temp = f64::from_bits(temp.to_bits().wrapping_sub(1));
        }
    }
    Some(temp)
}

/// `pow_exact_rn` (`pow.c:745-771`, including SPYRES midpoint patch).
fn pow_exact_rn(
    x: f64,
    y: f64,
    sign: f64,
    index: usize,
    ed: f64,
    zh: f64,
    zm: f64,
) -> f64 {
    #[cfg(test)]
    super::mark_accurate_phase();
    let (h, powh, powm, powl, log2xh) = pow_120(y, index, ed, zh, zm);
    let (g, kh, kl) = match pow_round_and_check_rn(h, powh, powm, powl) {
        Ok(res) => return sign * res,
        Err(v) => v,
    };
    if let Some(res) = pow_exact_case(x, y, g, kh, kl, log2xh) {
        return sign * res;
    }
    let g1 = g >> 1;
    let g2 = g - g1;
    let s1 = from_i32_lo((g1 + 1023) << 20, 0);
    let s2 = from_i32_lo((g2 + 1023) << 20, 0);
    sign * (s2 * (s1 * (kh + kl)))
}

/// Power function `x^y` rounded to nearest-even (`pow_rn`, `pow.c:774-1406`).
#[must_use]
pub fn pow_rn(x_in: f64, y: f64) -> f64 {
    let mut x = x_in;
    let mut x_hi = hi_i32(x);
    let y_hi = hi_i32(y);

    if ((((x_hi >> 20) + 1) & 0x3ff) <= 1)
        || ((((y_hi >> 20) + 1) & 0x3ff) <= 1)
    {
        if x == 1.0 {
            return 1.0;
        }
        if y == 0.0 {
            return 1.0;
        }
        if y == 1.0 {
            return x;
        }
        if y == 2.0 {
            return x * x;
        }
        if y == -1.0 {
            return 1.0 / x;
        }

        if x == 0.0 && (y_hi & 0x7ff0_0000) != 0x7ff0_0000 {
            if y < 0.0 {
                if is_odd_integer(y) {
                    return 1.0 / x;
                }
                return 1.0 / (x * x);
            }
            if is_odd_integer(y) {
                return x;
            }
            return x * x;
        }

        if (x_hi & 0x7ff0_0000) == 0x7ff0_0000
            && ((x_hi & 0x000f_ffff) | (lo_u32(x) as i32)) != 0
        {
            return quieted(x);
        }
        if (y_hi & 0x7ff0_0000) == 0x7ff0_0000
            && ((y_hi & 0x000f_ffff) | (lo_u32(y) as i32)) != 0
        {
            return quieted(y);
        }

        if (y_hi & 0x7ff0_0000) == 0x7ff0_0000 {
            if x == -1.0 {
                return 1.0;
            }
            if (x.abs() > 1.0) ^ ((y_hi as u32 & 0x8000_0000) == 0) {
                return 0.0;
            }
            return y.abs();
        }

        if (x_hi & 0x7ff0_0000) == 0x7ff0_0000 {
            if (x_hi as u32 & 0x8000_0000) == 0 {
                return if y > 0.0 { x } else { 0.0 };
            }
            if y > 0.0 {
                return if is_odd_integer(y) { x } else { -x };
            }
            return if is_odd_integer(y) { -0.0 } else { 0.0 };
        }
    }

    let mut sign = 1.0;
    if x < 0.0 {
        if !is_integer(y) {
            return x86_default_nan();
        }
        x = -x;
        x_hi &= 0x7fff_ffff;
        if is_odd_integer(y) {
            sign = -sign;
        }
    }

    let mut e = 0_i32;
    let mut xnorm = x;
    if (x_hi as u32 & 0xfff0_0000) == 0 {
        xnorm *= pow_tbl::TWO52;
        e = -52;
    }
    let norm_hi = hi_i32(xnorm);
    e += (norm_hi >> 20) - 1023;
    let mant_hi = norm_hi & 0x000f_ffff;
    xnorm = with_hi_i32(xnorm, mant_hi | 0x3ff0_0000);
    let index = (mant_hi + (1 << (20 - pow_tbl::L - 1))) >> (20 - pow_tbl::L);
    if index >= pow_tbl::MAXINDEX {
        xnorm = with_hi_i32(xnorm, hi_i32(xnorm) - 0x0010_0000);
        e += 1;
    }
    let ed = f64::from(e);
    let yh = with_lo_u32(xnorm, 0);
    let yl = xnorm - yh;

    if yl == 0.0 && (y == 3.0 || y == 4.0) && e > -255 {
        if y == 3.0 {
            return sign * (x * (x * x));
        }
        let x_sq = x * x;
        return sign * (x_sq * x_sq);
    }

    let idx = (index & pow_tbl::INDEXMASK) as usize;
    let f = xnorm - 1.0;
    let log2_fast_approx = ed + pow_tbl::LOG_FAST_COEFF * f;
    let ylog2x_fast = y * log2_fast_approx;

    if ylog2x_fast.abs() >= 1261.0 {
        if ylog2x_fast > 0.0 {
            return (sign * pow_tbl::LARGEST) * pow_tbl::LARGEST;
        }
        return (sign * pow_tbl::SMALLEST) * pow_tbl::SMALLEST;
    }
    if ylog2x_fast.abs() <= pow_tbl::TWO_M55 {
        return sign * (1.0 + pow_tbl::SMALLEST);
    }

    let entry = pow_tbl::ARGREDTABLE[idx];
    let ri = f64::from(entry.ri);
    let logih = entry.logih;
    let logim = entry.logim;

    let yrih = yh * ri;
    let yril = yl * ri;
    let th = yrih - 1.0;
    let (zh, zm) = add12_cond(th, yril);

    let zh_sq = zh * zh;
    let p35 = pow_tbl::LOG2_70_P_COEFF_3H + zh_sq * pow_tbl::LOG2_70_P_COEFF_5H;
    let p46 = pow_tbl::LOG2_70_P_COEFF_4H + zh_sq * pow_tbl::LOG2_70_P_COEFF_6H;
    let zh_four = zh_sq * zh_sq;
    let p36 = p35 + zh * p46;
    let p7 = pow_tbl::LOG2_70_P_COEFF_7H * zh_four;
    let pt9 = p36 + p7;
    let pt10 = pt9 * zh;
    let (pt11h, pt11m) = add212(
        pow_tbl::LOG2_70_P_COEFF_2H,
        pow_tbl::LOG2_70_P_COEFF_2M,
        pt10,
    );
    let (pt12h, pt12m) = mul_add22(
        pow_tbl::LOG2_70_P_COEFF_1H,
        pow_tbl::LOG2_70_P_COEFF_1M,
        zh,
        zm,
        pt11h,
        pt11m,
    );
    let (log2zh, log2zm) = mul22(pt12h, pt12m, zh, zm);

    let (log2yh, log2ym) = add122(ed, logih, logim);
    let (log2xh, log2xm) = add22(log2yh, log2ym, log2zh, log2zm);

    let (ylog2xh, temp1) = mul12(y, log2xh);
    let ylog2xm = temp1 + y * log2xm;

    let shifted = pow_tbl::SHIFT_CONST_TWO_M13 + ylog2xh;
    let r = ylog2xh - (shifted - pow_tbl::SHIFT_CONST_TWO_M13);
    let k = lo_i32(shifted);
    let mut h = k >> 13;
    let index1 = (k as usize) & pow_tbl::INDEXMASK1;
    let index2 = ((k as usize) & pow_tbl::INDEXMASK2) >> 5;
    let rh = r + ylog2xm;

    let tbl1 = pow_tbl::TWO_POWER_INDEX1[index1].hi_m1;
    let t2_entry = pow_tbl::TWO_POWER_INDEX2[index2];
    let tbl2h = t2_entry.hi;
    let tbl2m = t2_entry.mi;

    let mut p = pow_tbl::EXP2_P_COEFF_3H;
    p = pow_tbl::EXP2_P_COEFF_2H + p * rh;
    p = pow_tbl::EXP2_P_COEFF_1H + p * rh;
    let ph = p * rh;
    let lower_terms = tbl1 + (ph + tbl1 * ph);
    let (mut powh, mut powm) = add212(tbl2h, tbl2m, tbl2h * lower_terms);

    if h >= 1025 {
        return (sign * pow_tbl::LARGEST) * pow_tbl::LARGEST;
    }
    if h <= -1077 {
        return (sign * pow_tbl::SMALLEST) * pow_tbl::SMALLEST;
    }

    if h > -1022 {
        if powh == (powh + (powm * pow_tbl::RNROUNDCST)) {
            if h < 1023 {
                let pow_scaled = with_hi_i32(powh, hi_i32(powh) + (h << 20));
                return sign * pow_scaled;
            }
            let pow_scaled = with_hi_i32(powh, hi_i32(powh) + ((h - 3) << 20));
            return sign * pow_scaled * 8.0;
        }
    } else {
        if powh < 1.0 || (powh == 1.0 && powm < 0.0) {
            powh *= 2.0;
            powm *= 2.0;
            h -= 1;
        }
        if powh > 2.0 || (powh == 2.0 && powm >= 0.0) {
            powh *= 0.5;
            powm *= 0.5;
            h += 1;
        }

        if h > -1023 {
            if powh == (powh + (powm * pow_tbl::RNROUNDCST)) {
                let pow_scaled = with_hi_i32(powh, hi_i32(powh) + (h << 20));
                return sign * pow_scaled;
            }
        } else {
            let twodb = from_i32_lo((h + (1074 + 1023)) << 20, 0);
            let two_h1074_powh = twodb * powh;
            let two_h1074_powm = twodb * powm;

            let shifted_powh = pow_tbl::TWO52 + two_h1074_powh;
            let mut nearest_int = shifted_powh - pow_tbl::TWO52;
            let delta_int = two_h1074_powh - nearest_int;
            let mut delta = delta_int + two_h1074_powm;

            if delta.abs() > 0.5 {
                if delta > 0.0 {
                    nearest_int += 1.0;
                    delta -= 1.0;
                } else {
                    nearest_int -= 1.0;
                    delta += 1.0;
                }
            }

            let rest = (0.5 - delta.abs()).abs();
            if rest * pow_tbl::SUBNORMROUNDCST > twodb {
                let packed = nearest_int + pow_tbl::TWO52;
                let res = with_hi_i32(
                    packed,
                    (hi_i32(packed) + (1 << 20)) & 0x001f_ffff,
                );
                return sign * res;
            }
        }
    }

    pow_exact_rn(x, y, sign, idx, ed, zh, zm)
}
