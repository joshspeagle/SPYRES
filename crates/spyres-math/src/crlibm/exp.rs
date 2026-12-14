// SPDX-License-Identifier: GPL-3.0-or-later
//! Exponential family routines (`exp_rn`, `exp_rd`, `expm1_rz`) transcribed
//! from INRIA `crlibm 1.0beta4` (`exp-td.c`, `expm1.c`, LGPL-2.1-or-later).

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
    add12, add12_cond, add22, from_i32_lo, hi_i32, lo_i32, mul12, mul122,
    mul22, mul_add212, quieted, test_and_return_rd, test_and_return_rz,
    with_hi_i32,
};
use super::tables::exp as exp_tbl;
use super::tables::expm1 as expm1_tbl;
use super::td::{
    add123, add133, add133_cond, add233, add233_cond, add33, mul123, mul133,
    mul23, mul233, mul33, renormalize3, round_downwards3, round_to_nearest3,
    round_towards_zero3,
};

/// `exp_td_accurate` (`exp-td.c:38-97`).
fn exp_td_accurate(
    rh: f64,
    rm: f64,
    rl: f64,
    tbl1h: f64,
    tbl1m: f64,
    tbl1l: f64,
    tbl2h: f64,
    tbl2m: f64,
    tbl2l: f64,
) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let high_poly = exp_tbl::ACC_POLY_C5
        + rh * (exp_tbl::ACC_POLY_C6 + rh * exp_tbl::ACC_POLY_C7);

    let (t1h, t1l) = mul12(rh, high_poly);
    let (t2h, t2l) =
        add22(exp_tbl::ACC_POLY_C4H, exp_tbl::ACC_POLY_C4L, t1h, t1l);
    let (t3h, t3l) = mul22(rh, 0.0, t2h, t2l);
    let (t4h, t4l) =
        add22(exp_tbl::ACC_POLY_C3H, exp_tbl::ACC_POLY_C3L, t3h, t3l);

    let (rh_sq_h, rh_sq_l) = mul12(rh, rh);
    let (rh_cube_h, rh_cube_m, rh_cube_l) = mul23(rh, 0.0, rh_sq_h, rh_sq_l);

    let rh_sq_half_h = 0.5 * rh_sq_h;
    let rh_sq_half_l = 0.5 * rh_sq_l;

    let (low_poly_h, low_poly_m, low_poly_l) =
        renormalize3(rh, rh_sq_half_h, rh_sq_half_l);
    let (high_poly_mult_h, high_poly_mult_m, high_poly_mult_l) =
        mul233(t4h, t4l, rh_cube_h, rh_cube_m, rh_cube_l);

    let (ph, pm, pl) = add33(
        low_poly_h,
        low_poly_m,
        low_poly_l,
        high_poly_mult_h,
        high_poly_mult_m,
        high_poly_mult_l,
    );

    let (phnorm, pmnorm) = add12(ph, pm);
    let (rml_mult_ph, rml_mult_pl) = mul22(rm, rl, phnorm, pmnorm);
    let (qh, ql) = add22(rm, rl, rml_mult_ph, rml_mult_pl);

    let (full_poly_h, full_poly_m, full_poly_l) =
        add233_cond(qh, ql, ph, pm, pl);

    let (poly_add_one_h, t5) = add12(1.0, full_poly_h);
    let (poly_add_one_m, t6) = add12_cond(t5, full_poly_m);
    let poly_add_one_l = t6 + full_poly_l;

    let (poly_with_tbl1_h, poly_with_tbl1_m, poly_with_tbl1_l) = mul33(
        tbl1h,
        tbl1m,
        tbl1l,
        poly_add_one_h,
        poly_add_one_m,
        poly_add_one_l,
    );
    let (poly_with_tables_h, poly_with_tables_m, poly_with_tables_l) = mul33(
        tbl2h,
        tbl2m,
        tbl2l,
        poly_with_tbl1_h,
        poly_with_tbl1_m,
        poly_with_tbl1_l,
    );
    renormalize3(poly_with_tables_h, poly_with_tables_m, poly_with_tables_l)
}

/// Exponential rounded to nearest-even (`exp_rn`, `exp-td.c:106-376`).
#[must_use]
pub fn exp_rn(x: f64) -> f64 {
    let x_mult = x * exp_tbl::LOG2_INV_MULT2_L;
    let shifted_x_mult = x_mult + exp_tbl::SHIFT_CONST;
    let kd = shifted_x_mult - exp_tbl::SHIFT_CONST;

    let x_int_hi = hi_i32(x);
    let mut might_be_denorm = false;

    if (x_int_hi & 0x7ff0_0000) == 0 {
        return 1.0;
    }

    if (x_int_hi & 0x7fff_ffff) >= exp_tbl::OVRUDRFLWSMPLBOUND {
        if (x_int_hi & 0x7fff_ffff) >= 0x7ff0_0000 {
            if ((x_int_hi & 0x000f_ffff) | lo_i32(x)) != 0 {
                return quieted(x);
            }
            if (x_int_hi as u32 & 0x8000_0000) == 0 {
                return x;
            }
            return 0.0;
        }
        if x > exp_tbl::OVRFLWBOUND {
            return exp_tbl::LARGEST * exp_tbl::LARGEST;
        }
        if x <= exp_tbl::UNDERFLWBOUND {
            return exp_tbl::SMALLEST * exp_tbl::SMALLEST;
        }
        if x <= exp_tbl::DENORMBOUND {
            might_be_denorm = true;
        }
    }

    let (s1, s2) = mul12(exp_tbl::MS_LOG2_DIV2_LH, kd);
    let s3 = kd * exp_tbl::MS_LOG2_DIV2_LM;
    let s4 = s2 + s3;
    let s5 = x + s1;
    let (mut rh, mut rm) = add12_cond(s5, s4);

    let k = lo_i32(shifted_x_mult);
    let m = k >> exp_tbl::L;
    let index1 = (k as usize) & exp_tbl::INDEXMASK1;
    let index2 = ((k as usize) & exp_tbl::INDEXMASK2) >> exp_tbl::LHALF;

    let tbl1 = exp_tbl::TWO_POWER_INDEX1[index1];
    let tbl2 = exp_tbl::TWO_POWER_INDEX2[index2];
    let (tbl1h, tbl1m) = (tbl1.hi, tbl1.mi);
    let (tbl2h, tbl2m) = (tbl2.hi, tbl2.mi);

    if might_be_denorm {
        let (ms_kh, ms_km, ms_kl) = mul133(
            kd,
            exp_tbl::MS_LOG2_DIV2_LH,
            exp_tbl::MS_LOG2_DIV2_LM,
            exp_tbl::MS_LOG2_DIV2_LL,
        );
        let t1 = x + ms_kh;
        let (rh_acc, t2) = add12_cond(t1, ms_km);
        let (rm_acc, rl_acc) = add12_cond(t2, ms_kl);

        let (poly_tbl_h, poly_tbl_m, poly_tbl_l) = exp_td_accurate(
            rh_acc, rm_acc, rl_acc, tbl1h, tbl1m, tbl1.lo, tbl2h, tbl2m,
            tbl2.lo,
        );

        let t3 = poly_tbl_h * exp_tbl::TWO_POWER_M1000;
        let two_pow_m = from_i32_lo((m + 2023) << 20, 0);
        let t4 = t3 * two_pow_m;

        let neg_m = -m;
        let two_pow_neg_m = from_i32_lo((neg_m + 23) << 20, 0);
        let t5 = t4 * two_pow_neg_m;
        let t6 = t5 * exp_tbl::TWO_POWER1000;
        let t7 = poly_tbl_h - t6;

        let half_ulp = from_i32_lo((neg_m - 52) << 20, 0);
        if t7.abs() != half_ulp {
            return t4;
        }
        let pm = poly_tbl_m + poly_tbl_l;
        if t7 > 0.0 {
            if pm > 0.0 {
                return f64::from_bits(t4.to_bits().wrapping_add(1));
            }
            return t4;
        }
        if pm < 0.0 {
            return f64::from_bits(t4.to_bits().wrapping_sub(1));
        }
        return t4;
    }

    let rh_sq = rh * rh;
    let rh_c3 = exp_tbl::C3 * rh;
    let rh_sq_half = 0.5 * rh_sq;
    let monomial_cube = rh_c3 * rh_sq;
    let rh_four = rh_sq * rh_sq;
    let monomial_four = exp_tbl::C4 * rh_four;
    let high_poly = monomial_cube + monomial_four;
    let high_poly_sq = rh_sq_half + high_poly;

    let (tables_h, tables_l) = mul22(tbl1h, tbl1m, tbl2h, tbl2m);
    let t8 = rm + high_poly_sq;
    let t9 = rh + t8;
    let t10 = tables_h * t9;
    let (t11, t12) = add12(tables_h, t10);
    let t13 = t12 + tables_l;
    let (poly_tbl_h, poly_tbl_m) = add12(t11, t13);

    if poly_tbl_h == (poly_tbl_h + (poly_tbl_m * exp_tbl::ROUNDCST)) {
        return with_hi_i32(poly_tbl_h, hi_i32(poly_tbl_h) + (m << 20));
    }

    let (ms_kh, ms_km, ms_kl) = mul133(
        kd,
        exp_tbl::MS_LOG2_DIV2_LH,
        exp_tbl::MS_LOG2_DIV2_LM,
        exp_tbl::MS_LOG2_DIV2_LL,
    );
    let t1 = x + ms_kh;
    let t2;
    (rh, t2) = add12_cond(t1, ms_km);
    let rl;
    (rm, rl) = add12_cond(t2, ms_kl);

    let (acc_h, acc_m, acc_l) = exp_td_accurate(
        rh, rm, rl, tbl1h, tbl1m, tbl1.lo, tbl2h, tbl2m, tbl2.lo,
    );
    let res = round_to_nearest3(acc_h, acc_m, acc_l);
    with_hi_i32(res, hi_i32(res) + (m << 20))
}

/// Exponential rounded toward `-Inf` (`exp_rd`, `exp-td.c:678-965`).
#[must_use]
pub fn exp_rd(x: f64) -> f64 {
    let x_mult = x * exp_tbl::LOG2_INV_MULT2_L;
    let shifted_x_mult = x_mult + exp_tbl::SHIFT_CONST;
    let kd = shifted_x_mult - exp_tbl::SHIFT_CONST;

    let x_int_hi = hi_i32(x);
    let mut might_be_denorm = false;

    if (x_int_hi & 0x7ff0_0000) == 0 {
        if x == 0.0 {
            return 1.0;
        }
        if x > 0.0 {
            return 1.0 + exp_tbl::SMALLEST;
        }
        return 1.0 + exp_tbl::M_TWO_M53;
    }

    if (x_int_hi & 0x7fff_ffff) >= exp_tbl::OVRUDRFLWSMPLBOUND {
        if (x_int_hi & 0x7fff_ffff) >= 0x7ff0_0000 {
            if ((x_int_hi & 0x000f_ffff) | lo_i32(x)) != 0 {
                return quieted(x);
            }
            if (x_int_hi as u32 & 0x8000_0000) == 0 {
                return x;
            }
            return 0.0;
        }
        if x > exp_tbl::OVRFLWBOUND {
            return exp_tbl::LARGEST * (1.0 + exp_tbl::SMALLEST);
        }
        if x <= exp_tbl::UNDERFLWBOUND {
            return exp_tbl::SMALLEST * exp_tbl::SMALLEST;
        }
        if x <= exp_tbl::DENORMBOUND {
            might_be_denorm = true;
        }
    }

    let (s1, s2) = mul12(exp_tbl::MS_LOG2_DIV2_LH, kd);
    let s3 = kd * exp_tbl::MS_LOG2_DIV2_LM;
    let s4 = s2 + s3;
    let s5 = x + s1;
    let (mut rh, mut rm) = add12_cond(s5, s4);

    let k = lo_i32(shifted_x_mult);
    let m = k >> exp_tbl::L;
    let index1 = (k as usize) & exp_tbl::INDEXMASK1;
    let index2 = ((k as usize) & exp_tbl::INDEXMASK2) >> exp_tbl::LHALF;

    let tbl1 = exp_tbl::TWO_POWER_INDEX1[index1];
    let tbl2 = exp_tbl::TWO_POWER_INDEX2[index2];
    let (tbl1h, tbl1m) = (tbl1.hi, tbl1.mi);
    let (tbl2h, tbl2m) = (tbl2.hi, tbl2.mi);

    if might_be_denorm {
        let (ms_kh, ms_km, ms_kl) = mul133(
            kd,
            exp_tbl::MS_LOG2_DIV2_LH,
            exp_tbl::MS_LOG2_DIV2_LM,
            exp_tbl::MS_LOG2_DIV2_LL,
        );
        let t1 = x + ms_kh;
        let (rh_acc, t2) = add12_cond(t1, ms_km);
        let (rm_acc, rl_acc) = add12_cond(t2, ms_kl);

        let (poly_tbl_h, poly_tbl_m, poly_tbl_l) = exp_td_accurate(
            rh_acc, rm_acc, rl_acc, tbl1h, tbl1m, tbl1.lo, tbl2h, tbl2m,
            tbl2.lo,
        );

        let t3 = poly_tbl_h * exp_tbl::TWO_POWER_M1000;
        let two_pow_m = from_i32_lo((m + 2023) << 20, 0);
        let t4 = t3 * two_pow_m;

        let neg_m = -m;
        let two_pow_neg_m = from_i32_lo((neg_m + 23) << 20, 0);
        let t5 = t4 * two_pow_neg_m;
        let t6 = t5 * exp_tbl::TWO_POWER1000;
        let t7 = poly_tbl_h - t6;

        let t8 = t7 + (poly_tbl_m + poly_tbl_l);
        if t8 > 0.0 {
            return t4;
        }
        return f64::from_bits(t4.to_bits().wrapping_sub(1));
    }

    let rh_sq = rh * rh;
    let rh_c3 = exp_tbl::C3 * rh;
    let rh_sq_half = 0.5 * rh_sq;
    let monomial_cube = rh_c3 * rh_sq;
    let rh_four = rh_sq * rh_sq;
    let monomial_four = exp_tbl::C4 * rh_four;
    let high_poly = monomial_cube + monomial_four;
    let high_poly_sq = rh_sq_half + high_poly;

    let (tables_h, tables_l) = mul22(tbl1h, tbl1m, tbl2h, tbl2m);
    let t8 = rm + high_poly_sq;
    let t9 = rh + t8;
    let t10 = tables_h * t9;
    let (t11, t12) = add12(tables_h, t10);
    let t13 = t12 + tables_l;
    let (poly_tbl_h, poly_tbl_m) = add12(t11, t13);

    if let Some(res) =
        test_and_return_rd(poly_tbl_h, poly_tbl_m, exp_tbl::RDROUNDCST)
    {
        return with_hi_i32(res, hi_i32(res) + (m << 20));
    }

    let (ms_kh, ms_km, ms_kl) = mul133(
        kd,
        exp_tbl::MS_LOG2_DIV2_LH,
        exp_tbl::MS_LOG2_DIV2_LM,
        exp_tbl::MS_LOG2_DIV2_LL,
    );
    let t1 = x + ms_kh;
    let t2;
    (rh, t2) = add12_cond(t1, ms_km);
    let rl;
    (rm, rl) = add12_cond(t2, ms_kl);

    let (acc_h, acc_m, acc_l) = exp_td_accurate(
        rh, rm, rl, tbl1h, tbl1m, tbl1.lo, tbl2h, tbl2m, tbl2.lo,
    );
    let res = round_downwards3(acc_h, acc_m, acc_l);
    with_hi_i32(res, hi_i32(res) + (m << 20))
}

/// `expm1_direct_td` (`expm1.c:39-142`).
fn expm1_direct_td(
    x: f64,
    x_sq_half_h: f64,
    x_sq_half_l: f64,
    x_sq_h: f64,
    x_sq_l: f64,
    expo_x: i32,
) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let high_poly = expm1_tbl::ACCU_DIRECTPOLY_C11H
        + x * (expm1_tbl::ACCU_DIRECTPOLY_C12H
            + x * (expm1_tbl::ACCU_DIRECTPOLY_C13H
                + x * (expm1_tbl::ACCU_DIRECTPOLY_C14H
                    + x * expm1_tbl::ACCU_DIRECTPOLY_C15H)));

    let tt1h = x * high_poly;
    let (low_poly_h, low_poly_m, low_poly_l) =
        add123(x, x_sq_half_h, x_sq_half_l);
    let (x_cube_h, x_cube_m, x_cube_l) = mul123(x, x_sq_h, x_sq_l);

    let (t1h, t1l) = add12(expm1_tbl::ACCU_DIRECTPOLY_C10H, tt1h);
    let (t2h, t2l) = mul_add212(
        expm1_tbl::ACCU_DIRECTPOLY_C9H,
        expm1_tbl::ACCU_DIRECTPOLY_C9M,
        x,
        t1h,
        t1l,
    );
    let (t3h, t3l) = mul_add212(
        expm1_tbl::ACCU_DIRECTPOLY_C8H,
        expm1_tbl::ACCU_DIRECTPOLY_C8M,
        x,
        t2h,
        t2l,
    );
    let (t4h, t4l) = mul_add212(
        expm1_tbl::ACCU_DIRECTPOLY_C7H,
        expm1_tbl::ACCU_DIRECTPOLY_C7M,
        x,
        t3h,
        t3l,
    );
    let (t5h, t5l) = mul_add212(
        expm1_tbl::ACCU_DIRECTPOLY_C6H,
        expm1_tbl::ACCU_DIRECTPOLY_C6M,
        x,
        t4h,
        t4l,
    );
    let (t6h, t6l) = mul_add212(
        expm1_tbl::ACCU_DIRECTPOLY_C5H,
        expm1_tbl::ACCU_DIRECTPOLY_C5M,
        x,
        t5h,
        t5l,
    );

    let (tt6h, tt6m, tt6l) = mul123(x, t6h, t6l);
    let (t7h, t7m, t7l) = add233(
        expm1_tbl::ACCU_DIRECTPOLY_C4H,
        expm1_tbl::ACCU_DIRECTPOLY_C4M,
        tt6h,
        tt6m,
        tt6l,
    );
    let (tt7h, tt7m, tt7l) = mul133(x, t7h, t7m, t7l);
    let (t8h, t8m, t8l) = add33(
        expm1_tbl::ACCU_DIRECTPOLY_C3H,
        expm1_tbl::ACCU_DIRECTPOLY_C3M,
        expm1_tbl::ACCU_DIRECTPOLY_C3L,
        tt7h,
        tt7m,
        tt7l,
    );

    let (fh_ho, fh_mo, fh_lo) =
        mul33(x_cube_h, x_cube_m, x_cube_l, t8h, t8m, t8l);
    let (full_high_h, full_high_m, full_high_l) =
        renormalize3(fh_ho, fh_mo, fh_lo);
    let (polyh, polym, polyl) = add33(
        low_poly_h,
        low_poly_m,
        low_poly_l,
        full_high_h,
        full_high_m,
        full_high_l,
    );

    let (expm1_ho, expm1_mo, expm1_lo) = if expo_x >= 0 {
        let (r1h, r1m, r1l) = add133(2.0, polyh, polym, polyl);
        let (rr1h, rr1m, rr1l) = mul33(r1h, r1m, r1l, polyh, polym, polyl);
        if expo_x >= 1 {
            let (r2h, r2m, r2l) = add133(2.0, rr1h, rr1m, rr1l);
            let (rr2h, rr2m, rr2l) = mul33(r2h, r2m, r2l, rr1h, rr1m, rr1l);
            if expo_x >= 2 {
                let (r3h, r3m, r3l) = add133(2.0, rr2h, rr2m, rr2l);
                mul33(r3h, r3m, r3l, rr2h, rr2m, rr2l)
            } else {
                (rr2h, rr2m, rr2l)
            }
        } else {
            (rr1h, rr1m, rr1l)
        }
    } else {
        (polyh, polym, polyl)
    };

    renormalize3(expm1_ho, expm1_mo, expm1_lo)
}

/// `expm1_common_td` (`expm1.c:144-244`).
fn expm1_common_td(
    rh: f64,
    rm: f64,
    rl: f64,
    tbl1h: f64,
    tbl1m: f64,
    tbl1l: f64,
    tbl2h: f64,
    tbl2m: f64,
    tbl2l: f64,
    m: i32,
) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let high_poly = expm1_tbl::ACCU_COMMONPOLY_C5H
        + rh * (expm1_tbl::ACCU_COMMONPOLY_C6H
            + rh * expm1_tbl::ACCU_COMMONPOLY_C7H);

    let (t1h, t1l) = mul12(rh, high_poly);
    let (t2h, t2l) = add22(
        expm1_tbl::ACCU_COMMONPOLY_C4H,
        expm1_tbl::ACCU_COMMONPOLY_C4M,
        t1h,
        t1l,
    );
    let (t3h, t3l) = mul122(rh, t2h, t2l);
    let (t4h, t4l) = add22(
        expm1_tbl::ACCU_COMMONPOLY_C3H,
        expm1_tbl::ACCU_COMMONPOLY_C3M,
        t3h,
        t3l,
    );

    let (rh_sq_h, rh_sq_l) = mul12(rh, rh);
    let (rh_cube_h, rh_cube_m, rh_cube_l) = mul123(rh, rh_sq_h, rh_sq_l);

    let rh_sq_half_h = 0.5 * rh_sq_h;
    let rh_sq_half_l = 0.5 * rh_sq_l;

    let (low_poly_h, low_poly_m, low_poly_l) =
        renormalize3(rh, rh_sq_half_h, rh_sq_half_l);
    let (high_poly_mult_h, high_poly_mult_m, high_poly_mult_l) =
        mul233(t4h, t4l, rh_cube_h, rh_cube_m, rh_cube_l);

    let (ph, pm, pl) = add33(
        low_poly_h,
        low_poly_m,
        low_poly_l,
        high_poly_mult_h,
        high_poly_mult_m,
        high_poly_mult_l,
    );

    let (phnorm, pmnorm) = add12(ph, pm);
    let (rml_mult_ph, rml_mult_pl) = mul22(rm, rl, phnorm, pmnorm);
    let (qh, ql) = add22(rm, rl, rml_mult_ph, rml_mult_pl);

    let (full_poly_h, full_poly_m, full_poly_l) =
        add233_cond(qh, ql, ph, pm, pl);
    let (poly_add_one_h, t5) = add12(1.0, full_poly_h);
    let (poly_add_one_m, t6) = add12_cond(t5, full_poly_m);
    let poly_add_one_l = t6 + full_poly_l;

    let (poly_with_tbl1_h, poly_with_tbl1_m, poly_with_tbl1_l) = mul33(
        tbl1h,
        tbl1m,
        tbl1l,
        poly_add_one_h,
        poly_add_one_m,
        poly_add_one_l,
    );
    let (mut exph, mut expm, mut expl) = mul33(
        tbl2h,
        tbl2m,
        tbl2l,
        poly_with_tbl1_h,
        poly_with_tbl1_m,
        poly_with_tbl1_l,
    );

    if exph != 0.0 {
        exph = with_hi_i32(exph, hi_i32(exph).wrapping_add(m << 20));
    }
    if expm != 0.0 {
        expm = with_hi_i32(expm, hi_i32(expm).wrapping_add(m << 20));
    }
    if expl != 0.0 {
        expl = with_hi_i32(expl, hi_i32(expl).wrapping_add(m << 20));
    }

    let (expm1_ho, expm1_mo, expm1_lo) = add133_cond(-1.0, exph, expm, expl);
    renormalize3(expm1_ho, expm1_mo, expm1_lo)
}

/// `expm1(x) = exp(x) - 1` rounded toward zero (`expm1_rz`, `expm1.c:1203-1535`).
#[must_use]
pub fn expm1_rz(x: f64) -> f64 {
    let mut xval = x;
    let x_hi_full = hi_i32(xval);
    let mut x_int_hi = x_hi_full & 0x7fff_ffff;

    if x_int_hi < expm1_tbl::RETURNXBOUND {
        if xval == 0.0 {
            return xval;
        }
        if (x_hi_full as u32 & 0x8000_0000) != 0 {
            return f64::from_bits(xval.to_bits().wrapping_sub(1));
        }
        return xval;
    }

    if x_int_hi >= expm1_tbl::SIMPLEOVERFLOWBOUND {
        if x_int_hi >= 0x7ff0_0000 {
            if ((x_int_hi & 0x000f_ffff) | lo_i32(xval)) != 0 {
                return quieted(xval);
            }
            if x_hi_full > 0 {
                return xval + xval;
            }
            return -1.0;
        }
        if xval > expm1_tbl::OVERFLOWBOUND {
            return expm1_tbl::LARGEST * (1.0 + expm1_tbl::SMALLEST);
        }
    }

    if xval < expm1_tbl::MINUSONEBOUND {
        return expm1_tbl::MINUSONEPLUSONEULP;
    }

    if x_int_hi < expm1_tbl::DIRECTINTERVALBOUND {
        let expo_x = ((x_int_hi & 0x7ff0_0000) >> 20) - (1023 - 5);
        if expo_x >= 0 {
            xval = with_hi_i32(xval, x_hi_full + ((-expo_x - 1) << 20));
            x_int_hi = hi_i32(xval) & 0x7fff_ffff;
        }

        let (x_sq_h, x_sq_l) = mul12(xval, xval);
        let middle_poly = expm1_tbl::QUICK_DIRECTPOLY_C4H
            + xval * expm1_tbl::QUICK_DIRECTPOLY_C5H;
        let mut double_poly = middle_poly;

        if x_int_hi > expm1_tbl::SPECIALINTERVALBOUND {
            let high_poly = expm1_tbl::QUICK_DIRECTPOLY_C6H
                + xval
                    * (expm1_tbl::QUICK_DIRECTPOLY_C7H
                        + xval
                            * (expm1_tbl::QUICK_DIRECTPOLY_C8H
                                + xval * expm1_tbl::QUICK_DIRECTPOLY_C9H));
            let high_poly_sq = x_sq_h * high_poly;
            double_poly = middle_poly + high_poly_sq;
        }

        let tt1h = xval * double_poly;
        let x_sq_half_h = 0.5 * x_sq_h;
        let x_sq_half_l = 0.5 * x_sq_l;
        let (t2h, templ) = add12(xval, x_sq_half_h);
        let t2l = templ + x_sq_half_l;

        let (t1h, t1l) = add12(expm1_tbl::QUICK_DIRECTPOLY_C3H, tt1h);
        let (x_cube_h, x_cube_l) = mul122(xval, x_sq_h, x_sq_l);
        let (tt3h, tt3l) = mul22(x_cube_h, x_cube_l, t1h, t1l);
        let (polyh, polyl) = add22(t2h, t2l, tt3h, tt3l);

        let (expm1h, expm1m) = if expo_x >= 0 {
            let (r1h, r1t) = add12(2.0, polyh);
            let r1l = r1t + polyl;
            let (rr1h, rr1l) = mul22(r1h, r1l, polyh, polyl);
            if expo_x >= 1 {
                let (r2h, r2t) = add12(2.0, rr1h);
                let r2l = r2t + rr1l;
                let (rr2h, rr2l) = mul22(r2h, r2l, rr1h, rr1l);
                if expo_x >= 2 {
                    let (r3h, r3t) = add12(2.0, rr2h);
                    let r3l = r3t + rr2l;
                    mul22(r3h, r3l, rr2h, rr2l)
                } else {
                    (rr2h, rr2l)
                }
            } else {
                (rr1h, rr1l)
            }
        } else {
            (polyh, polyl)
        };

        if let Some(res) =
            test_and_return_rz(expm1h, expm1m, expm1_tbl::ROUNDCSTDIRECTRD)
        {
            return res;
        }
        let (acc_h, acc_m, acc_l) = expm1_direct_td(
            xval,
            x_sq_half_h,
            x_sq_half_l,
            x_sq_h,
            x_sq_l,
            expo_x,
        );
        return round_towards_zero3(acc_h, acc_m, acc_l);
    }

    let x_mult = xval * expm1_tbl::LOG2_INV_MULT2_L;
    let shifted_x_mult = x_mult + expm1_tbl::SHIFT_CONST;
    let kd = shifted_x_mult - expm1_tbl::SHIFT_CONST;
    let k = lo_i32(shifted_x_mult);
    let m = k >> 12;
    let index1 = (k as usize) & expm1_tbl::INDEXMASK1;
    let index2 = ((k as usize) & expm1_tbl::INDEXMASK2) >> 6;

    let (s1, s2) = mul12(expm1_tbl::MS_LOG2_DIV2_LH, kd);
    let s3 = kd * expm1_tbl::MS_LOG2_DIV2_LM;
    let s4 = s2 + s3;
    let s5 = xval + s1;
    let (rh, rm) = add12_cond(s5, s4);

    let tbl1 = expm1_tbl::TWO_POWER_INDEX1[index1];
    let tbl2 = expm1_tbl::TWO_POWER_INDEX2[index2];
    let (tbl1h, tbl1m) = (tbl1.hi, tbl1.mi);
    let (tbl2h, tbl2m) = (tbl2.hi, tbl2.mi);

    let rh_sq = rh * rh;
    let rh_c3 = expm1_tbl::QUICK_COMMONPOLY_C3H * rh;
    let rh_sq_half = 0.5 * rh_sq;
    let monomial_cube = rh_c3 * rh_sq;
    let rh_four = rh_sq * rh_sq;
    let monomial_four = expm1_tbl::QUICK_COMMONPOLY_C4H * rh_four;
    let high_poly = monomial_cube + monomial_four;
    let high_poly_sq = rh_sq_half + high_poly;

    let (tables_h, tables_l) = mul22(tbl1h, tbl1m, tbl2h, tbl2m);
    let t8 = rm + high_poly_sq;
    let t9 = rh + t8;
    let t10 = tables_h * t9;
    let (t11, t12) = add12(tables_h, t10);
    let t13 = t12 + tables_l;
    let (poly_tbl_h_raw, poly_tbl_m_raw) = add12(t11, t13);

    let exph = with_hi_i32(
        poly_tbl_h_raw,
        hi_i32(poly_tbl_h_raw).wrapping_add(m << 20),
    );
    let expm = with_hi_i32(
        poly_tbl_m_raw,
        hi_i32(poly_tbl_m_raw).wrapping_add(m << 20),
    );

    let (t1, t2) = add12_cond(-1.0, exph);
    let t3 = t2 + expm;
    let (expm1h, expm1m) = add12_cond(t1, t3);

    if let Some(res) =
        test_and_return_rz(expm1h, expm1m, expm1_tbl::ROUNDCSTCOMMONRD)
    {
        return res;
    }

    let (ms_kh, ms_km, ms_kl) = mul133(
        kd,
        expm1_tbl::MS_LOG2_DIV2_LH,
        expm1_tbl::MS_LOG2_DIV2_LM,
        expm1_tbl::MS_LOG2_DIV2_LL,
    );
    let t1_acc = xval + ms_kh;
    let (rh_acc, t2_acc) = add12_cond(t1_acc, ms_km);
    let (rm_acc, rl_acc) = add12_cond(t2_acc, ms_kl);

    let (acc_h, acc_m, acc_l) = expm1_common_td(
        rh_acc, rm_acc, rl_acc, tbl1h, tbl1m, tbl1.lo, tbl2h, tbl2m, tbl2.lo, m,
    );
    round_towards_zero3(acc_h, acc_m, acc_l)
}

/// `exp13` (`exp-td-standalone.c:33-87`): compute `exp(x)` to ~113 bits as
/// `(exponent, exph, expm, expl)` representing `2^exponent * (exph + expm + expl)`.
pub(crate) fn exp13(x: f64) -> (i32, f64, f64, f64) {
    let x_mult = x * exp_tbl::LOG2_INV_MULT2_L;
    let shifted_x_mult = x_mult + exp_tbl::SHIFT_CONST;
    let kd = shifted_x_mult - exp_tbl::SHIFT_CONST;

    let x_int_hi = hi_i32(x);
    if (x_int_hi & 0x7ff0_0000) == 0 {
        return (0, 1.0, 0.0, 0.0);
    }

    let k = lo_i32(shifted_x_mult);
    let m = k >> exp_tbl::L;
    let index1 = (k as usize) & exp_tbl::INDEXMASK1;
    let index2 = ((k as usize) & exp_tbl::INDEXMASK2) >> exp_tbl::LHALF;

    let tbl1 = exp_tbl::TWO_POWER_INDEX1[index1];
    let tbl2 = exp_tbl::TWO_POWER_INDEX2[index2];

    let (ms_kh, ms_km, ms_kl) = mul133(
        kd,
        exp_tbl::MS_LOG2_DIV2_LH,
        exp_tbl::MS_LOG2_DIV2_LM,
        exp_tbl::MS_LOG2_DIV2_LL,
    );
    let t1 = x + ms_kh;
    let (rh, t2) = add12_cond(t1, ms_km);
    let (rm, rl) = add12_cond(t2, ms_kl);

    let (exph, expm, expl) = exp_td_accurate(
        rh, rm, rl, tbl1.hi, tbl1.mi, tbl1.lo, tbl2.hi, tbl2.mi, tbl2.lo,
    );
    (m, exph, expm, expl)
}

/// `expm1_13` (`expm1-standalone.c:35-119`): compute `expm1(x)` as a
/// renormalized triple-double `(expm1h, expm1m, expm1l)`.
pub(crate) fn expm1_13(x: f64) -> (f64, f64, f64) {
    let mut xval = x;
    let x_int_hi = hi_i32(xval) & 0x7fff_ffff;

    if x_int_hi < expm1_tbl::DIRECTINTERVALBOUND {
        let expo_x = ((x_int_hi & 0x7ff0_0000) >> 20) - (1023 - 5);
        if expo_x >= 0 {
            xval = with_hi_i32(
                xval,
                hi_i32(xval).wrapping_add((-expo_x - 1) << 20),
            );
        }

        let (x_sq_h, x_sq_l) = mul12(xval, xval);
        let x_sq_half_h = 0.5 * x_sq_h;
        let x_sq_half_l = 0.5 * x_sq_l;
        expm1_direct_td(xval, x_sq_half_h, x_sq_half_l, x_sq_h, x_sq_l, expo_x)
    } else {
        let x_mult = xval * expm1_tbl::LOG2_INV_MULT2_L;
        let shifted_x_mult = x_mult + expm1_tbl::SHIFT_CONST;
        let kd = shifted_x_mult - expm1_tbl::SHIFT_CONST;
        let k = lo_i32(shifted_x_mult);
        let m = k >> 12;
        let index1 = (k as usize) & expm1_tbl::INDEXMASK1;
        let index2 = ((k as usize) & expm1_tbl::INDEXMASK2) >> 6;

        let (ms_kh, ms_km, ms_kl) = mul133(
            kd,
            expm1_tbl::MS_LOG2_DIV2_LH,
            expm1_tbl::MS_LOG2_DIV2_LM,
            expm1_tbl::MS_LOG2_DIV2_LL,
        );
        let t1 = xval + ms_kh;
        let (rh, t2) = add12_cond(t1, ms_km);
        let (rm, rl) = add12_cond(t2, ms_kl);

        let tbl1 = expm1_tbl::TWO_POWER_INDEX1[index1];
        let tbl2 = expm1_tbl::TWO_POWER_INDEX2[index2];
        expm1_common_td(
            rh, rm, rl, tbl1.hi, tbl1.mi, tbl1.lo, tbl2.hi, tbl2.mi, tbl2.lo, m,
        )
    }
}
