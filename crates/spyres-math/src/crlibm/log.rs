// SPDX-License-Identifier: GPL-3.0-or-later
//! Logarithm family routines (`log_rn`, `log_rz`, `log2_rz`, `log10_rn`,
//! `log10_rz`, `log1p_rz`) transcribed from INRIA `crlibm 1.0beta4` (`log.c`,
//! `log1p.c`, LGPL-2.1-or-later).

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
    add12, add122, add12_cond, add22, add22_cond, from_i32_lo, hi_i32, lo_u32,
    mul12, mul22, mul_add22, quieted, test_and_return_rz, with_hi_i32,
    with_lo_u32, x86_default_nan,
};
use super::tables::log as log_tbl;
use super::tables::log1p as log1p_tbl;
use super::td::{
    add133, add23, add33, mul233, mul33, renormalize3, round_to_nearest3,
    round_towards_zero3, round_towards_zero3_unfiltered,
};

/// `p_accu` (`log.c:12-70`).
fn p_accu(xh: f64, xm: f64) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let p_t_1_0h = log_tbl::P_COEFF_ACCU_12H;
    let p_t_2_0h = p_t_1_0h * xh;
    let p_t_3_0h = log_tbl::P_COEFF_ACCU_11H + p_t_2_0h;
    let p_t_4_0h = p_t_3_0h * xh;
    let p_t_5_0h = log_tbl::P_COEFF_ACCU_10H + p_t_4_0h;
    let p_t_6_0h = p_t_5_0h * xh;
    let p_t_7_0h = log_tbl::P_COEFF_ACCU_9H + p_t_6_0h;
    let p_t_8_0h = p_t_7_0h * xh;
    let (p_t_9_0h, p_t_9_0m) = add12(log_tbl::P_COEFF_ACCU_8H, p_t_8_0h);
    let (p_t_10_0h, p_t_10_0m) = mul_add22(
        log_tbl::P_COEFF_ACCU_7H,
        log_tbl::P_COEFF_ACCU_7M,
        xh,
        xm,
        p_t_9_0h,
        p_t_9_0m,
    );
    let (p_t_11_0h, p_t_11_0m) = mul_add22(
        log_tbl::P_COEFF_ACCU_6H,
        log_tbl::P_COEFF_ACCU_6M,
        xh,
        xm,
        p_t_10_0h,
        p_t_10_0m,
    );
    let (p_t_12_0h, p_t_12_0m) = mul_add22(
        log_tbl::P_COEFF_ACCU_5H,
        log_tbl::P_COEFF_ACCU_5M,
        xh,
        xm,
        p_t_11_0h,
        p_t_11_0m,
    );
    let (p_t_13_0h, p_t_13_0m) = mul22(p_t_12_0h, p_t_12_0m, xh, xm);
    let (p_t_14_0h, p_t_14_0m) =
        add122(log_tbl::P_COEFF_ACCU_4H, p_t_13_0h, p_t_13_0m);
    let (p_t_15_0h, p_t_15_0m) = mul22(p_t_14_0h, p_t_14_0m, xh, xm);
    let (p_t_16_0h, p_t_16_0m, p_t_16_0l) = add23(
        log_tbl::P_COEFF_ACCU_3H,
        log_tbl::P_COEFF_ACCU_3M,
        p_t_15_0h,
        p_t_15_0m,
    );
    let (p_t_17_0h, p_t_17_0m, p_t_17_0l) =
        mul233(xh, xm, p_t_16_0h, p_t_16_0m, p_t_16_0l);
    let (p_t_18_0h, p_t_18_0m, p_t_18_0l) =
        add133(log_tbl::P_COEFF_ACCU_2H, p_t_17_0h, p_t_17_0m, p_t_17_0l);
    let (p_t_19_0h, p_t_19_0m, p_t_19_0l) =
        mul233(xh, xm, p_t_18_0h, p_t_18_0m, p_t_18_0l);
    let (p_t_20_0h, p_t_20_0m, p_t_20_0l) =
        add133(log_tbl::P_COEFF_ACCU_1H, p_t_19_0h, p_t_19_0m, p_t_19_0l);
    let (p_t_21_0h, p_t_21_0m, p_t_21_0l) =
        mul233(xh, xm, p_t_20_0h, p_t_20_0m, p_t_20_0l);
    renormalize3(p_t_21_0h, p_t_21_0m, p_t_21_0l)
}

#[inline]
fn log_quick_poly(zh: f64, zl: f64) -> (f64, f64) {
    let zh_sq = zh * zh;
    let p35 = log_tbl::P_COEFF_3H + zh_sq * log_tbl::P_COEFF_5H;
    let p46 = log_tbl::P_COEFF_4H + zh_sq * log_tbl::P_COEFF_6H;
    let zh_cube = zh_sq * zh;
    let zh_sq_half = log_tbl::P_COEFF_2H * zh_sq;
    let zh_four = zh_sq * zh_sq;
    let p36 = zh_cube * p35 + zh_four * p46;
    let p_upper = (zh_sq_half + zl) + p36;
    add12(zh, p_upper)
}

enum LogPre {
    Return(f64),
    Reduced {
        ed: f64,
        index: usize,
        zh: f64,
        zl: f64,
        ph: f64,
        pl: f64,
        logih: f64,
        logim: f64,
    },
}

#[inline]
fn log_prepare(x: f64) -> LogPre {
    let mut e = 0_i32;
    let mut xval = x;
    if hi_i32(xval) < 0x0010_0000 {
        if ((hi_i32(xval) & 0x7fff_ffff) | (lo_u32(xval) as i32)) == 0 {
            return LogPre::Return(f64::NEG_INFINITY);
        }
        if hi_i32(xval) < 0 {
            if xval.is_nan() {
                return LogPre::Return(quieted(xval));
            }
            return LogPre::Return(x86_default_nan());
        }
        e = -52;
        xval *= log_tbl::TWO52;
    }
    if hi_i32(xval) >= 0x7ff0_0000 {
        return LogPre::Return(if xval.is_nan() {
            quieted(xval)
        } else {
            xval + xval
        });
    }

    let xhi = hi_i32(xval);
    e += (xhi >> 20) - 1023;
    let mant_hi = xhi & 0x000f_ffff;
    xval = with_hi_i32(xval, mant_hi | 0x3ff0_0000);
    let index = (mant_hi + (1 << (20 - log_tbl::L - 1))) >> (20 - log_tbl::L);

    if index >= log_tbl::MAXINDEX {
        xval = with_hi_i32(xval, hi_i32(xval) - 0x0010_0000);
        e += 1;
    }

    let yh = with_lo_u32(xval, 0);
    let yl = xval - yh;
    let idx = (index & log_tbl::INDEXMASK) as usize;
    let ed = f64::from(e);

    let entry = log_tbl::ARGREDTABLE[idx];
    let ri = f64::from(entry.ri);
    let yrih = yh * ri;
    let yril = yl * ri;
    let th = yrih - 1.0;
    let (zh, zl) = add12_cond(th, yril);
    let (ph, pl) = log_quick_poly(zh, zl);

    LogPre::Reduced {
        ed,
        index: idx,
        zh,
        zl,
        ph,
        pl,
        logih: entry.logih,
        logim: entry.logim,
    }
}

/// Natural logarithm rounded to nearest-even (`log_rn`, `log.c:79-250`).
#[must_use]
pub fn log_rn(x: f64) -> f64 {
    let (ed, index, zh, zl, ph, pl, logih, logim) = match log_prepare(x) {
        LogPre::Return(v) => return v,
        LogPre::Reduced {
            ed,
            index,
            zh,
            zl,
            ph,
            pl,
            logih,
            logim,
        } => (ed, index, zh, zl, ph, pl, logih, logim),
    };

    let (log2edh, log2edl) = add12(log_tbl::LOG2H * ed, log_tbl::LOG2M * ed);
    let (log_tab_poly_h, log_tab_poly_l) = add22(logih, logim, ph, pl);
    let (logh, logm) = add22(log2edh, log2edl, log_tab_poly_h, log_tab_poly_l);

    if logh == (logh + (logm * log_tbl::RNROUNDCST)) {
        return logh;
    }

    let logil = log_tbl::ARGREDTABLE[index].logil;
    let (ph_a, pm_a, pl_a) = p_accu(zh, zl);
    let (logyh, logym, logyl) = add33(logih, logim, logil, ph_a, pm_a, pl_a);
    let log2ed_h = log_tbl::LOG2H * ed;
    let log2ed_m = log_tbl::LOG2M * ed;
    let log2ed_l = log_tbl::LOG2L * ed;
    let (lho, lmo, llo) =
        add33(log2ed_h, log2ed_m, log2ed_l, logyh, logym, logyl);
    let (rh, rm, rl) = renormalize3(lho, lmo, llo);
    round_to_nearest3(rh, rm, rl)
}

/// Natural logarithm rounded toward zero (`log_rz`, `log.c:622-787`).
#[must_use]
pub fn log_rz(x: f64) -> f64 {
    if x == 1.0 {
        return 0.0;
    }
    let (ed, index, zh, zl, ph, pl, logih, logim) = match log_prepare(x) {
        LogPre::Return(v) => return v,
        LogPre::Reduced {
            ed,
            index,
            zh,
            zl,
            ph,
            pl,
            logih,
            logim,
        } => (ed, index, zh, zl, ph, pl, logih, logim),
    };

    let (log2edh, log2edl) = add12(log_tbl::LOG2H * ed, log_tbl::LOG2M * ed);
    let (log_tab_poly_h, log_tab_poly_l) = add22(logih, logim, ph, pl);
    let (logh, logm) = add22(log2edh, log2edl, log_tab_poly_h, log_tab_poly_l);

    if let Some(res) = test_and_return_rz(logh, logm, log_tbl::RDROUNDCST) {
        return res;
    }

    let logil = log_tbl::ARGREDTABLE[index].logil;
    let (ph_a, pm_a, pl_a) = p_accu(zh, zl);
    let (logyh, logym, logyl) = add33(logih, logim, logil, ph_a, pm_a, pl_a);
    let log2ed_h = log_tbl::LOG2H * ed;
    let log2ed_m = log_tbl::LOG2M * ed;
    let log2ed_l = log_tbl::LOG2L * ed;
    let (lho, lmo, llo) =
        add33(log2ed_h, log2ed_m, log2ed_l, logyh, logym, logyl);
    let (rh, rm, rl) = renormalize3(lho, lmo, llo);
    round_towards_zero3(rh, rm, rl)
}

/// Base-2 logarithm rounded toward zero (`log2_rz`, `log.c:1330-1498`).
#[must_use]
pub fn log2_rz(x: f64) -> f64 {
    let (ed, index, zh, zl, ph, pl, logih, logim) = match log_prepare(x) {
        LogPre::Return(v) => return v,
        LogPre::Reduced {
            ed,
            index,
            zh,
            zl,
            ph,
            pl,
            logih,
            logim,
        } => (ed, index, zh, zl, ph, pl, logih, logim),
    };

    let (log_tab_poly_h, log_tab_poly_l) = add22(logih, logim, ph, pl);
    let (log2_tab_poly_h, log2_tab_poly_l) = mul22(
        log_tbl::RECPRLOG2_H,
        log_tbl::RECPRLOG2_L,
        log_tab_poly_h,
        log_tab_poly_l,
    );
    let (logh, logm) = add122(ed, log2_tab_poly_h, log2_tab_poly_l);

    if let Some(res) = test_and_return_rz(logh, logm, log_tbl::RDROUNDCST) {
        return res;
    }

    let logil = log_tbl::ARGREDTABLE[index].logil;
    let (ph_a, pm_a, pl_a) = p_accu(zh, zl);
    let (logyh, logym, logyl) = add33(logih, logim, logil, ph_a, pm_a, pl_a);
    let (log2yh, log2ym, log2yl) = mul233(
        log_tbl::RECPRLOG2_H,
        log_tbl::RECPRLOG2_L,
        logyh,
        logym,
        logyl,
    );
    let (lho, lmo, llo) = add133(ed, log2yh, log2ym, log2yl);
    let (rh, rm, rl) = renormalize3(lho, lmo, llo);
    round_towards_zero3(rh, rm, rl)
}

/// Base-10 logarithm rounded to nearest-even (`log10_rn`, `log.c:1505-1685`).
#[must_use]
pub fn log10_rn(x: f64) -> f64 {
    let (ed, index, zh, zl, ph, pl, logih, logim) = match log_prepare(x) {
        LogPre::Return(v) => return v,
        LogPre::Reduced {
            ed,
            index,
            zh,
            zl,
            ph,
            pl,
            logih,
            logim,
        } => (ed, index, zh, zl, ph, pl, logih, logim),
    };

    let (log2edh, log2edl) =
        add12(log_tbl::LOG210H * ed, log_tbl::LOG210M * ed);
    let (log_tab_poly_h, log_tab_poly_l) = add22(logih, logim, ph, pl);
    let (log10_tab_poly_h, log10_tab_poly_l) = mul22(
        log_tbl::RECPRLOG10_H,
        log_tbl::RECPRLOG10_M,
        log_tab_poly_h,
        log_tab_poly_l,
    );
    let (logh, logm) =
        add22(log2edh, log2edl, log10_tab_poly_h, log10_tab_poly_l);

    if logh == (logh + (logm * log_tbl::RNROUNDCST)) {
        return logh;
    }

    let logil = log_tbl::ARGREDTABLE[index].logil;
    let (ph_a, pm_a, pl_a) = p_accu(zh, zl);
    let (logyh, logym, logyl) = add33(logih, logim, logil, ph_a, pm_a, pl_a);
    let (log10yh, log10ym, log10yl) = mul33(
        log_tbl::RECPRLOG10_H,
        log_tbl::RECPRLOG10_M,
        log_tbl::RECPRLOG10_L,
        logyh,
        logym,
        logyl,
    );
    let log2ed_h = log_tbl::LOG210H * ed;
    let log2ed_m = log_tbl::LOG210M * ed;
    let log2ed_l = log_tbl::LOG210L * ed;
    let (lho, lmo, llo) =
        add33(log2ed_h, log2ed_m, log2ed_l, log10yh, log10ym, log10yl);
    let (rh, rm, rl) = renormalize3(lho, lmo, llo);
    round_to_nearest3(rh, rm, rl)
}

/// Base-10 logarithm rounded toward zero (`log10_rz`, `log.c:2070-2244`).
#[must_use]
pub fn log10_rz(x: f64) -> f64 {
    let (ed, index, zh, zl, ph, pl, logih, logim) = match log_prepare(x) {
        LogPre::Return(v) => return v,
        LogPre::Reduced {
            ed,
            index,
            zh,
            zl,
            ph,
            pl,
            logih,
            logim,
        } => (ed, index, zh, zl, ph, pl, logih, logim),
    };

    let (log2edh, log2edl) =
        add12(log_tbl::LOG210H * ed, log_tbl::LOG210M * ed);
    let (log_tab_poly_h, log_tab_poly_l) = add22(logih, logim, ph, pl);
    let (log10_tab_poly_h, log10_tab_poly_l) = mul22(
        log_tbl::RECPRLOG10_H,
        log_tbl::RECPRLOG10_M,
        log_tab_poly_h,
        log_tab_poly_l,
    );
    let (logh, logm) =
        add22(log2edh, log2edl, log10_tab_poly_h, log10_tab_poly_l);

    if let Some(res) = test_and_return_rz(logh, logm, log_tbl::RDROUNDCST) {
        return res;
    }

    let logil = log_tbl::ARGREDTABLE[index].logil;
    let (ph_a, pm_a, pl_a) = p_accu(zh, zl);
    let (logyh, logym, logyl) = add33(logih, logim, logil, ph_a, pm_a, pl_a);
    let (log10yh, log10ym, log10yl) = mul33(
        log_tbl::RECPRLOG10_H,
        log_tbl::RECPRLOG10_M,
        log_tbl::RECPRLOG10_L,
        logyh,
        logym,
        logyl,
    );
    let log2ed_h = log_tbl::LOG210H * ed;
    let log2ed_m = log_tbl::LOG210M * ed;
    let log2ed_l = log_tbl::LOG210L * ed;
    let (lho, lmo, llo) =
        add33(log2ed_h, log2ed_m, log2ed_l, log10yh, log10ym, log10yl);
    let (rh, rm, rl) = renormalize3(lho, lmo, llo);
    round_towards_zero3_unfiltered(rh, rm, rl, log_tbl::WORSTCASEACCURACY)
}

/// `log1p_td_accurate` (`log1p.c:36-156`).
fn log1p_td_accurate(
    ed: f64,
    index: usize,
    zh: f64,
    zm: f64,
    zl: f64,
    logih: f64,
    logim: f64,
) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let high_poly = log1p_tbl::ACC_POLY_C10
        + zh * (log1p_tbl::ACC_POLY_C11
            + zh * (log1p_tbl::ACC_POLY_C12
                + zh * (log1p_tbl::ACC_POLY_C13
                    + zh * log1p_tbl::ACC_POLY_C14)));

    let (t1h, t1l) = mul12(zh, high_poly);
    let (t2h, t2l) =
        add22(log1p_tbl::ACC_POLY_C9H, log1p_tbl::ACC_POLY_C9L, t1h, t1l);
    let (t3h, t3l) = mul22(zh, zm, t2h, t2l);
    let (t4h, t4l) =
        add22(log1p_tbl::ACC_POLY_C8H, log1p_tbl::ACC_POLY_C8L, t3h, t3l);
    let (t5h, t5l) = mul22(zh, zm, t4h, t4l);
    let (t6h, t6l) =
        add22(log1p_tbl::ACC_POLY_C7H, log1p_tbl::ACC_POLY_C7L, t5h, t5l);
    let (t7h, t7l) = mul22(zh, zm, t6h, t6l);
    let (t8h, t8l) =
        add22(log1p_tbl::ACC_POLY_C6H, log1p_tbl::ACC_POLY_C6L, t7h, t7l);
    let (t9h, t9l) = mul22(zh, zm, t8h, t8l);
    let (t10h, t10l) =
        add22(log1p_tbl::ACC_POLY_C5H, log1p_tbl::ACC_POLY_C5L, t9h, t9l);
    let (t11h, t11l) = mul22(zh, zm, t10h, t10l);
    let (t12h, t12l) =
        add22(log1p_tbl::ACC_POLY_C4H, log1p_tbl::ACC_POLY_C4L, t11h, t11l);
    let (t13h, t13l) = mul22(zh, zm, t12h, t12l);
    let (t14h, t14l) =
        add22(log1p_tbl::ACC_POLY_C3H, log1p_tbl::ACC_POLY_C3L, t13h, t13l);

    let (z_sq_h, z_sq_m, z_sq_l) = mul33(zh, zm, zl, zh, zm, zl);
    let (z_cube_h, z_cube_m, z_cube_l) =
        mul33(zh, zm, zl, z_sq_h, z_sq_m, z_sq_l);

    let (hp_mult_zh, hp_mult_zm, hp_mult_zl) =
        mul233(t14h, t14l, z_cube_h, z_cube_m, z_cube_l);

    let z_sq_half_h = z_sq_h * -0.5;
    let z_sq_half_m = z_sq_m * -0.5;
    let z_sq_half_l = z_sq_l * -0.5;

    let (pws_h, pws_m, pws_l) = add33(
        z_sq_half_h,
        z_sq_half_m,
        z_sq_half_l,
        hp_mult_zh,
        hp_mult_zm,
        hp_mult_zl,
    );
    let (polyh, polym, polyl) = add33(zh, zm, zl, pws_h, pws_m, pws_l);

    let logil = log1p_tbl::ARGREDTABLE[index].logil;
    let (logyh, logym, logyl) = add33(logih, logim, logil, polyh, polym, polyl);

    let log2ed_h = log1p_tbl::LOG2H * ed;
    let log2ed_m = log1p_tbl::LOG2M * ed;
    let log2ed_l = log1p_tbl::LOG2L * ed;
    let (lho, lmo, llo) =
        add33(log2ed_h, log2ed_m, log2ed_l, logyh, logym, logyl);
    renormalize3(lho, lmo, llo)
}

/// `log1p(x) = ln(1 + x)` rounded toward zero (`log1p_rz`, `log1p.c:1010-1295`).
#[must_use]
pub fn log1p_rz(x: f64) -> f64 {
    let x_hi = hi_i32(x);
    if (x_hi & 0x7fff_ffff) < 0x3c90_0000 {
        if x > 0.0 {
            return f64::from_bits(x.to_bits().wrapping_sub(1));
        }
        return x;
    }

    if (x_hi as u32 & 0x8000_0000) != 0 && (x_hi & 0x7fff_ffff) >= 0x3ff0_0000 {
        if x == -1.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_nan() {
            return quieted(x);
        }
        return x86_default_nan();
    }

    if (x_hi & 0x7ff0_0000) == 0x7ff0_0000 {
        return if x.is_nan() { quieted(x) } else { x + x };
    }

    let (e, index, ed, logih, logim, zh, zm, zl);
    if (x_hi & 0x7fff_ffff) < 0x3f70_0000 {
        e = 0_i32;
        logih = 0.0;
        logim = 0.0;
        index = 0_usize;
        ed = 0.0;
        zh = x;
        zm = 0.0;
        zl = 0.0;
    } else {
        let (sh, sl) = add12_cond(1.0, x);
        let sh_hi = hi_i32(sh);
        let mut ee = (sh_hi >> 20) - 1023;
        let mant_hi = sh_hi & 0x000f_ffff;
        let mut yh = with_hi_i32(sh, mant_hi | 0x3ff0_0000);
        let idx =
            (mant_hi + (1 << (20 - log1p_tbl::L - 1))) >> (20 - log1p_tbl::L);
        if idx >= log1p_tbl::MAXINDEX {
            yh = with_hi_i32(yh, hi_i32(yh) - 0x0010_0000);
            ee += 1;
        }
        e = ee;
        index = (idx & log1p_tbl::INDEXMASK) as usize;
        ed = f64::from(e);

        let entry = log1p_tbl::ARGREDTABLE[index];
        let ri = f64::from(entry.ri);
        logih = entry.logih;
        logim = entry.logim;

        if sl == 0.0 || e > 125 {
            let (yhrih, yhril) = mul12(yh, ri);
            let t1 = yhrih - 1.0;
            (zh, zm) = add12_cond(t1, yhril);
            zl = 0.0;
        } else {
            let scale = from_i32_lo((-e + 1023) << 20, 0);
            let yl = sl * scale;
            let (yhrih, yhril) = mul12(yh, ri);
            let ylri = yl * ri;
            let t1 = yhrih - 1.0;
            let (t2, t3) = add12_cond(yhril, ylri);
            let (t4, t5) = add12_cond(t1, t2);
            let (t6, zl_loc) = add12_cond(t3, t5);
            (zh, zm) = add12_cond(t4, t6);
            zl = zl_loc;
        }
    }

    let poly_horner = log1p_tbl::C3
        + zh * (log1p_tbl::C4
            + zh * (log1p_tbl::C5 + zh * (log1p_tbl::C6 + zh * log1p_tbl::C7)));

    let (zh_sq_h, zh_sq_l) = mul12(zh, zh);
    let poly_upper = poly_horner * (zh * zh_sq_h);
    let zh_sq_half_h = zh_sq_h * -0.5;
    let zh_sq_half_l = zh_sq_l * -0.5;
    let (t1h, t1l) = add12(poly_upper, -(zh * zm));
    let (t2h, t2l) = add22(zh, zm, zh_sq_half_h, zh_sq_half_l);
    let (ph, pl) = add22(t2h, t2l, t1h, t1l);

    let (log2edh, log2edl) =
        add12(log1p_tbl::LOG2H * ed, log1p_tbl::LOG2M * ed);
    let (log_tab_poly_h, log_tab_poly_l) = add22_cond(logih, logim, ph, pl);
    let (logh, logm) =
        add22_cond(log2edh, log2edl, log_tab_poly_h, log_tab_poly_l);

    let roundcst = if e == 0 {
        log1p_tbl::ROUNDCST1
    } else {
        log1p_tbl::ROUNDCST2
    };

    if let Some(res) = test_and_return_rz(logh, logm, roundcst) {
        return res;
    }

    let (rh, rm, rl) = log1p_td_accurate(ed, index, zh, zm, zl, logih, logim);
    round_towards_zero3(rh, rm, rl)
}
