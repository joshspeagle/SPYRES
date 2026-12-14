// SPDX-License-Identifier: GPL-3.0-or-later
//! Hyperbolic routines (`cosh_rz`, `sinh_rz`) transcribed from INRIA
//! `crlibm 1.0beta4` (`csh_fast.c`, LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::dd::{
    add12, add12_cond, add22_cond, bits_inc, double2int, from_hi_lo,
    from_i32_lo, hi_i32, hi_u32, lo_i32, lo_u32, mul12, test_and_return_rd,
    test_and_return_ru, with_hi_i32,
};
use super::exp::{exp13, expm1_13};
use super::tables::csh as csh_tbl;
use super::td::{add33, renormalize3, round_downwards3, round_upwards3};

/// `do_cosh` (`csh_fast.c:42-168`).
fn do_cosh(x: f64) -> (f64, f64) {
    let k = double2int(x * csh_tbl::INV_LN_2);
    let kd = f64::from(k);
    let (mut b_hi, b_lo) = if k != 0 {
        let temp_hi = x - csh_tbl::LN2_HI * kd;
        let temp_lo = -csh_tbl::LN2_LO * kd;
        add12_cond(temp_hi, temp_lo)
    } else {
        (x, 0.0)
    };

    let two_p_plus_k = from_i32_lo((k - 1 + 1023) << 20, 0);
    let two_p_minus_k = from_i32_lo((-k - 1 + 1023) << 20, 0);

    let table_index_float = b_hi + csh_tbl::TWO_43_44;
    let table_index = lo_i32(table_index_float) + csh_tbl::BIAS;
    let reduced_step = table_index_float - csh_tbl::TWO_43_44;
    b_hi -= reduced_step;

    let square_b_hi = b_hi * b_hi;
    let (tcb_hi, tsb_hi) = if (hi_i32(b_hi) & 0x7fff_ffff)
        < hi_i32(csh_tbl::TWO_MINUS_30)
    {
        (0.0, 0.0)
    } else {
        (
            square_b_hi
                * (csh_tbl::C2
                    + square_b_hi * (csh_tbl::C4 + square_b_hi * csh_tbl::C6)),
            square_b_hi
                * (csh_tbl::S3
                    + square_b_hi * (csh_tbl::S5 + square_b_hi * csh_tbl::S7)),
        )
    };

    let (ch_hi, ch_lo, ca_hi, ca_lo, sa_hi, sa_lo) =
        if table_index == csh_tbl::BIAS {
            let (ch_hi, ch_lo) = add12_cond(1.0, tcb_hi);
            (ch_hi, ch_lo, 0.0, 0.0, 0.0, 0.0)
        } else {
            let row = csh_tbl::COSH_SINH_TABLE[table_index as usize];
            let (ca_hi, ca_lo, sa_hi, sa_lo) = (row[0], row[1], row[2], row[3]);
            let (b_sa_hi, b_sa_lo) = mul12(sa_hi, b_hi);
            let temp = (((((ca_lo + b_hi * sa_lo) + b_lo * sa_hi) + b_sa_lo)
                + b_sa_hi * tsb_hi)
                + ca_hi * tcb_hi)
                + b_sa_hi;
            let (ch_hi, ch_lo) = add12_cond(ca_hi, temp);
            (ch_hi, ch_lo, ca_hi, ca_lo, sa_hi, sa_lo)
        };

    if k != 0 {
        let (sh_hi, sh_lo) = if table_index == csh_tbl::BIAS {
            add12_cond(b_hi, tsb_hi * b_hi + b_lo)
        } else {
            let (b_ca_hi, b_ca_lo) = mul12(ca_hi, b_hi);
            let temp = ((((sa_lo + b_lo * ca_hi) + b_hi * ca_lo) + b_ca_lo)
                + sa_hi * tcb_hi)
                + b_ca_hi * tsb_hi;
            let (temp_hi, temp_lo) = add12(b_ca_hi, temp);
            add22_cond(sa_hi, 0.0, temp_hi, temp_lo)
        };

        if k < 35 && k > -35 {
            let ch_pk_hi = ch_hi * two_p_plus_k;
            let ch_pk_lo = ch_lo * two_p_plus_k;
            let ch_mk_hi = ch_hi * two_p_minus_k;
            let ch_mk_lo = ch_lo * two_p_minus_k;
            let sh_pk_hi = sh_hi * two_p_plus_k;
            let sh_pk_lo = sh_lo * two_p_plus_k;
            let sh_mk_hi = -sh_hi * two_p_minus_k;
            let sh_mk_lo = -sh_lo * two_p_minus_k;
            let (t1h, t1l) = add22_cond(ch_mk_hi, ch_mk_lo, sh_mk_hi, sh_mk_lo);
            let (t2h, t2l) = add22_cond(sh_pk_hi, sh_pk_lo, t1h, t1l);
            add22_cond(ch_pk_hi, ch_pk_lo, t2h, t2l)
        } else if k >= 35 {
            add22_cond(
                ch_hi * two_p_plus_k,
                ch_lo * two_p_plus_k,
                sh_hi * two_p_plus_k,
                sh_lo * two_p_plus_k,
            )
        } else {
            add22_cond(
                ch_hi * two_p_minus_k,
                ch_lo * two_p_minus_k,
                -sh_hi * two_p_minus_k,
                -sh_lo * two_p_minus_k,
            )
        }
    } else {
        (ch_hi, ch_lo)
    }
}

/// `do_cosh_accurate` (`csh_fast.c:172-201`).
fn do_cosh_accurate(mut x: f64) -> (i32, f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    if x < 0.0 {
        x = -x;
    }
    if x > 40.0 {
        exp13(x)
    } else {
        let (exponent, expph, exppm, exppl) = exp13(x);
        let (exponentm, mut expmh, mut expmm, mut expml) = exp13(-x);
        let deltaexponent = exponentm - exponent;
        expmh =
            with_hi_i32(expmh, hi_i32(expmh).wrapping_add(deltaexponent << 20));
        expmm =
            with_hi_i32(expmm, hi_i32(expmm).wrapping_add(deltaexponent << 20));
        expml =
            with_hi_i32(expml, hi_i32(expml).wrapping_add(deltaexponent << 20));
        let (exph, expm, expl) =
            add33(expph, exppm, exppl, expmh, expmm, expml);
        let (rh, rm, rl) = renormalize3(exph, expm, expl);
        (exponent, rh, rm, rl)
    }
}

/// `do_sinh` (`csh_fast.c:377-506`).
fn do_sinh(x: f64) -> (f64, f64) {
    let k = double2int(x * csh_tbl::INV_LN_2);
    let kd = f64::from(k);
    let (mut b_hi, b_lo) = if k != 0 {
        let temp_hi = x - csh_tbl::LN2_HI * kd;
        let temp_lo = -csh_tbl::LN2_LO * kd;
        add12_cond(temp_hi, temp_lo)
    } else {
        (x, 0.0)
    };

    let two_p_plus_k = from_i32_lo((k - 1 + 1023) << 20, 0);
    let two_p_minus_k = from_i32_lo((-k - 1 + 1023) << 20, 0);

    let table_index_float = b_hi + csh_tbl::TWO_43_44;
    let table_index = lo_i32(table_index_float) + csh_tbl::BIAS;
    let reduced_step = table_index_float - csh_tbl::TWO_43_44;
    b_hi -= reduced_step;

    let square_y_hi = b_hi * b_hi;
    let (tsb_hi, tcb_hi) = if (hi_i32(b_hi) & 0x7fff_ffff)
        <= hi_i32(csh_tbl::TWO_MINUS_30)
    {
        (0.0, 0.0)
    } else {
        (
            square_y_hi
                * (csh_tbl::S3
                    + square_y_hi * (csh_tbl::S5 + square_y_hi * csh_tbl::S7)),
            square_y_hi
                * (csh_tbl::C2
                    + square_y_hi * (csh_tbl::C4 + square_y_hi * csh_tbl::C6)),
        )
    };

    let (sh_hi, sh_lo, ch_hi, ch_lo) = if table_index == csh_tbl::BIAS {
        let (sh_hi, sh_lo) = add12_cond(b_hi, tsb_hi * b_hi + b_lo);
        let (ch_hi, ch_lo) = add12_cond(1.0, tcb_hi);
        (sh_hi, sh_lo, ch_hi, ch_lo)
    } else {
        let row = csh_tbl::COSH_SINH_TABLE[table_index as usize];
        let (ca_hi, ca_lo, sa_hi, sa_lo) = (row[0], row[1], row[2], row[3]);

        let mut temp1 = sa_lo;
        temp1 += b_lo * ca_hi;
        temp1 += b_hi * ca_lo;
        let (ca_b_hi, ca_b_lo) = mul12(ca_hi, b_hi);
        temp1 += ca_b_lo;
        temp1 += sa_hi * tcb_hi;
        temp1 += ca_b_hi * tsb_hi;
        let (temp_hi, temp_lo) = add12_cond(ca_b_hi, temp1);
        let (sh_hi, sh_lo) = add22_cond(sa_hi, 0.0, temp_hi, temp_lo);

        let mut temp2 = ca_lo;
        let (sa_b_hi, sa_b_lo) = mul12(sa_hi, b_hi);
        temp2 += b_hi * sa_lo;
        temp2 += b_lo * sa_hi;
        temp2 += sa_b_lo;
        temp2 += sa_b_hi * tsb_hi;
        temp2 += ca_hi * tcb_hi;
        temp2 += sa_b_hi;
        let (ch_hi, ch_lo) = add12_cond(ca_hi, temp2);
        (sh_hi, sh_lo, ch_hi, ch_lo)
    };

    if k != 0 {
        if k < 35 && k > -35 {
            let ch_pk_hi = ch_hi * two_p_plus_k;
            let ch_pk_lo = ch_lo * two_p_plus_k;
            let ch_mk_hi = -ch_hi * two_p_minus_k;
            let ch_mk_lo = -ch_lo * two_p_minus_k;
            let sh_pk_hi = sh_hi * two_p_plus_k;
            let sh_pk_lo = sh_lo * two_p_plus_k;
            let sh_mk_hi = sh_hi * two_p_minus_k;
            let sh_mk_lo = sh_lo * two_p_minus_k;
            let (t1h, t1l) = add22_cond(ch_mk_hi, ch_mk_lo, sh_mk_hi, sh_mk_lo);
            let (t2h, t2l) = add22_cond(sh_pk_hi, sh_pk_lo, t1h, t1l);
            add22_cond(ch_pk_hi, ch_pk_lo, t2h, t2l)
        } else if k >= 35 {
            add22_cond(
                ch_hi * two_p_plus_k,
                ch_lo * two_p_plus_k,
                sh_hi * two_p_plus_k,
                sh_lo * two_p_plus_k,
            )
        } else {
            add22_cond(
                -ch_hi * two_p_minus_k,
                -ch_lo * two_p_minus_k,
                sh_hi * two_p_minus_k,
                sh_lo * two_p_minus_k,
            )
        }
    } else {
        (sh_hi, sh_lo)
    }
}

/// `do_sinh_accurate` (`csh_fast.c:512-552`).
fn do_sinh_accurate(x: f64) -> (i32, f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    if x > 40.0 {
        return exp13(x);
    }
    if x < -40.0 {
        let (exponent, resh, resm, resl) = exp13(-x);
        return (exponent, -resh, -resm, -resl);
    }
    if x > 0.0 {
        let (expph, exppm, exppl) = expm1_13(x);
        let (expmh, expmm, expml) = expm1_13(-x);
        let (exph, expm, expl) =
            add33(expph, exppm, exppl, -expmh, -expmm, -expml);
        let (rh, rm, rl) = renormalize3(exph, expm, expl);
        (0, rh, rm, rl)
    } else {
        let (expph, exppm, exppl) = expm1_13(x);
        let (expmh, expmm, expml) = expm1_13(-x);
        let (exph, expm, expl) =
            add33(-expmh, -expmm, -expml, expph, exppm, exppl);
        let (rh, rm, rl) = renormalize3(exph, expm, expl);
        (0, rh, rm, rl)
    }
}

/// Hyperbolic cosine rounded toward zero (`cosh_rz`, `csh_fast.c:313-366`).
#[must_use]
pub fn cosh_rz(x: f64) -> f64 {
    let x_hi = hi_i32(x);
    let hx = x_hi & 0x7fff_ffff;

    if hx > hi_i32(csh_tbl::MAX_INPUT_CSH) && hx >= 0x7ff0_0000 {
        if (hx & 0x000f_ffff) != 0 || lo_u32(x) != 0 {
            return x;
        }
        return from_hi_lo(hx as u32, lo_u32(x));
    }

    if x >= csh_tbl::MAX_INPUT_CSH || x <= -csh_tbl::MAX_INPUT_CSH {
        return from_hi_lo(0x7fef_ffff, 0xffff_ffff);
    }
    if hx < 0x3e50_0000 {
        return 1.0;
    }

    let (rh, rl) = do_cosh(x);
    if let Some(res) = test_and_return_rd(rh, rl, csh_tbl::MAXEPSILON_CSH) {
        return res;
    }

    let (exponent, resh, resm, resl) = do_cosh_accurate(x);
    let res = round_downwards3(resh, resm, resl);
    let scaled =
        with_hi_i32(res, hi_i32(res).wrapping_add((exponent - 11) << 20));
    1024.0 * scaled
}

fn sinh_rd(x: f64) -> f64 {
    let abs_hi = hi_u32(x) & 0x7fff_ffff;
    let abs_x = from_hi_lo(abs_hi, lo_u32(x));
    if (abs_hi & 0x7ff0_0000) >= 0x7ff0_0000 {
        return x;
    }
    if abs_x > csh_tbl::MAX_INPUT_CSH {
        return if x > 0.0 {
            from_hi_lo(0x7fef_ffff, 0xffff_ffff)
        } else {
            from_hi_lo(0xfff0_0000, 0)
        };
    }
    if abs_hi < 0x3e50_0000 {
        return if x < 0.0 { -bits_inc(abs_x) } else { x };
    }

    let (rh, rl) = do_sinh(x);
    if let Some(res) = test_and_return_rd(rh, rl, csh_tbl::MAXEPSILON_CSH) {
        return res;
    }

    let (exponent, resh, resm, resl) = do_sinh_accurate(x);
    let res = round_downwards3(resh, resm, resl);
    let scaled =
        with_hi_i32(res, hi_i32(res).wrapping_add((exponent - 11) << 20));
    1024.0 * scaled
}

fn sinh_ru(x: f64) -> f64 {
    let abs_hi = hi_u32(x) & 0x7fff_ffff;
    let abs_x = from_hi_lo(abs_hi, lo_u32(x));
    if (abs_hi & 0x7ff0_0000) >= 0x7ff0_0000 {
        return x;
    }
    if abs_x > csh_tbl::MAX_INPUT_CSH {
        return if x > 0.0 {
            from_hi_lo(0x7ff0_0000, 0)
        } else {
            from_hi_lo(0xffef_ffff, 0xffff_ffff)
        };
    }
    if abs_hi < 0x3e50_0000 {
        return if x > 0.0 { bits_inc(abs_x) } else { x };
    }

    let (rh, rl) = do_sinh(x);
    if let Some(res) = test_and_return_ru(rh, rl, csh_tbl::MAXEPSILON_CSH) {
        return res;
    }

    let (exponent, resh, resm, resl) = do_sinh_accurate(x);
    let res = round_upwards3(resh, resm, resl);
    let scaled =
        with_hi_i32(res, hi_i32(res).wrapping_add((exponent - 11) << 20));
    1024.0 * scaled
}

/// Hyperbolic sine rounded toward zero (`sinh_rz`, `csh_fast.c:713-720`).
#[must_use]
pub fn sinh_rz(x: f64) -> f64 {
    if x > 0.0 {
        sinh_rd(x)
    } else {
        sinh_ru(x)
    }
}
