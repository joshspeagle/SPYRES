// SPDX-License-Identifier: GPL-3.0-or-later
//! Trigonometric routines (`sin_rz`, `cos_rz`, `tan_rz`) transcribed from INRIA
//! `crlibm 1.0beta4` (`trigo_fast.c`, `trigo_accurate.c`, LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::dd::{
    add12, add12_cond, add22, bits_dec, div22, double2int, double2longint,
    from_i32_lo, hi_i32, mul12, test_and_return_rz, x86_default_nan,
};
use super::rem_pio2::rem_pio2_scs;
use super::scs::{Scs, SCS_NB_BITS, SCS_NB_WORDS, SCS_RADIX};
use super::tables::scs::SCS_ONE;
use super::tables::trig as trig_tbl;
use super::tables::trig_acc;

const SIN_FN: i32 = 0;
const COS_FN: i32 = 1;
const TAN_FN: i32 = 2;

const SHIFT1: f64 = 1.0 / ((1_i32 << SCS_NB_BITS) as f64);
const SHIFT2: f64 = SHIFT1 * SHIFT1;
const SHIFT3: f64 = SHIFT2 * SHIFT1;

/// `rem_pio256_scs` (`trigo_fast.c:159-292`).
fn rem_pio256_scs(x: &Scs) -> (i32, Scs) {
    if x.exception != 1.0 || x.index < -2 {
        return (0, *x);
    }

    let mut r = [0_u64; SCS_NB_WORDS + 3];
    let hw0 = u64::from(x.h_word[0]);
    let hw1 = u64::from(x.h_word[1]);
    let hw2 = u64::from(x.h_word[2]);
    let has_hw2 = x.h_word[2] != 0;

    for (i, slot) in r.iter_mut().enumerate() {
        let base = x.index + (i as i32);
        let mut acc = 0_u64;
        if base >= 0 {
            acc += (trig_tbl::DIGITS_256_OVER_PI[base as usize] as u64) * hw0;
        }
        if base > 0 {
            acc += (trig_tbl::DIGITS_256_OVER_PI[(base - 1) as usize] as u64)
                * hw1;
        }
        if has_hw2 && base - 2 >= 0 {
            acc += (trig_tbl::DIGITS_256_OVER_PI[(base - 2) as usize] as u64)
                * hw2;
        }
        *slot = acc;
    }

    // Carry propagate across 30-bit limbs.
    r[SCS_NB_WORDS + 1] += r[SCS_NB_WORDS + 2] >> 30;
    for i in (1..=(SCS_NB_WORDS + 1)).rev() {
        let tmp = r[i] >> 30;
        r[i - 1] += tmp;
        r[i] -= tmp << 30;
    }

    let mut n = r[0] as u32;
    let sign = if r[1] > (u64::from(SCS_RADIX) / 2) {
        n = n.wrapping_add(1);
        for val in r.iter_mut().skip(1) {
            *val = u64::from((!(*val as u32)) & 0x3fff_ffff);
        }
        -1
    } else {
        1
    };

    let cancel = if r[1] == 0 {
        if r[2] == 0 {
            3
        } else {
            2
        }
    } else {
        1
    };

    let mut h_word = [0_u32; SCS_NB_WORDS];
    for j in 0..SCS_NB_WORDS {
        h_word[j] = r[cancel + j] as u32;
    }
    let y = Scs {
        h_word,
        exception: 1.0,
        index: -(cancel as i32),
        sign: sign * x.sign,
    };
    let reduced = y.mul(trig_tbl::PIO256);
    ((n.wrapping_mul(x.sign as u32)) as i32, reduced)
}

#[inline]
fn range_reduction_scs(x: f64) -> (i32, usize, i32, f64, f64) {
    let x_scs = Scs::from_f64(x);
    let (k, y) = rem_pio256_scs(&x_scs);
    let index = ((k & 127) << 2) as usize;
    let quadrant = (k >> 7) & 3;
    let x0 = f64::from(y.h_word[0]);
    let x1 = f64::from(y.h_word[1]) * SHIFT1;
    let x2 = f64::from(y.h_word[2]) * SHIFT2;
    let x3 = f64::from(y.h_word[3]) * SHIFT3;
    let scale = from_i32_lo((y.index * SCS_NB_BITS + 1023) << 20, 0)
        * f64::from(y.sign);
    let yh = (x2 + x1) + x0;
    let yl = (((x0 - yh) + x1) + x2) + x3;
    (k, index, quadrant, yh * scale, yl * scale)
}

#[inline]
fn do_sin_zero(yh: f64, yl: f64) -> (f64, f64) {
    let yh2 = yh * yh;
    let ts = yh2 * (trig_tbl::S3 + yh2 * (trig_tbl::S5 + yh2 * trig_tbl::S7));
    add12(yh, yl + ts * yh)
}

#[inline]
fn do_cos_zero(yh: f64) -> (f64, f64) {
    let yh2 = yh * yh;
    let tc = yh2 * (trig_tbl::C2 + yh2 * (trig_tbl::C4 + yh2 * trig_tbl::C6));
    add12(1.0, tc)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn do_sin_not_zero(
    yh: f64,
    yl: f64,
    sah: f64,
    sal: f64,
    cah: f64,
    cal: f64,
    ts: f64,
    tc: f64,
) -> (f64, f64) {
    let (cahyh_h, cahyh_l) = mul12(cah, yh);
    let (thi, mut tlo) = add12(sah, cahyh_h);
    tlo = tc * sah
        + (ts * cahyh_h + (sal + (tlo + (cahyh_l + (cal * yh + cah * yl)))));
    add12(thi, tlo)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn do_cos_not_zero(
    yh: f64,
    yl: f64,
    sah: f64,
    sal: f64,
    cah: f64,
    cal: f64,
    ts: f64,
    tc: f64,
) -> (f64, f64) {
    let (sahy_h, sahy_l) = mul12(sah, yh);
    let (thi, mut tlo) = add12(cah, -sahy_h);
    tlo = tc * cah
        - (ts * sahy_h - (cal + (tlo - (sahy_l + (sal * yh + sah * yl)))));
    add12(thi, tlo)
}

/// `ComputeTrigWithArgred` (`trigo_fast.c:395-549`).
/// Returns `(rh, rl, changesign)`.
fn compute_trig_with_argred(
    x: f64,
    absxhi: i32,
    function: i32,
) -> (f64, f64, bool) {
    let k: i32;
    let mut quadrant: i32;
    let mut index: usize;
    let yh: f64;
    let yl: f64;
    let use_zero: bool;

    if absxhi < trig_tbl::XMAX_CODY_WAITE_3 {
        k = double2int(x * trig_tbl::INV_PIO256);
        let kd = f64::from(k);
        quadrant = (k >> 7) & 3;
        index = ((k & 127) << 2) as usize;
        if index == 0 {
            let (kch_h, kch_l) = mul12(kd, trig_tbl::RR_DD_MCH);
            let (kcm_h, kcm_l) = mul12(kd, trig_tbl::RR_DD_MCM);
            let (th, tl) = add12(kch_l, kcm_h);
            (yh, yl) =
                add22(x + kch_h, kcm_l - kd * trig_tbl::RR_DD_CL, th, tl);
            use_zero = true;
        } else {
            if absxhi < trig_tbl::XMAX_CODY_WAITE_2 {
                (yh, yl) = add12(
                    x - kd * trig_tbl::RR_CW2_CH,
                    kd * trig_tbl::RR_CW2_MCL,
                );
            } else {
                (yh, yl) = add12_cond(
                    (x - kd * trig_tbl::RR_CW3_CH) - kd * trig_tbl::RR_CW3_CM,
                    kd * trig_tbl::RR_CW3_MCL,
                );
            }
            use_zero = false;
        }
    } else if absxhi < trig_tbl::XMAX_DDRR {
        let kl = double2longint(x * trig_tbl::INV_PIO256);
        let kd = kl as f64;
        quadrant = ((kl >> 7) & 3) as i32;
        index = ((kl & 127) << 2) as usize;
        if index == 0 {
            (k, index, quadrant, yh, yl) = range_reduction_scs(x);
            let _ = k;
            use_zero = index == 0;
        } else {
            let (kch_h, kch_l) = mul12(kd, trig_tbl::RR_DD_MCH);
            let (kcm_h, kcm_l) = mul12(kd, trig_tbl::RR_DD_MCM);
            let (th, tl) = add12(kch_l, kcm_h);
            (yh, yl) =
                add22(x + kch_h, kcm_l - kd * trig_tbl::RR_DD_CL, th, tl);
            use_zero = false;
        }
    } else {
        let (k_scs, index_scs, _, yh_scs, yl_scs) = range_reduction_scs(x);
        index = index_scs;
        quadrant = (k_scs >> 7) & 3;
        yh = yh_scs;
        yl = yl_scs;
        use_zero = index == 0;
    }

    if use_zero {
        match function {
            SIN_FN => {
                let (rh, rl) = if (quadrant & 1) != 0 {
                    do_cos_zero(yh)
                } else {
                    do_sin_zero(yh, yl)
                };
                (rh, rl, quadrant == 2 || quadrant == 3)
            }
            COS_FN => {
                let (rh, rl) = if (quadrant & 1) != 0 {
                    do_sin_zero(yh, yl)
                } else {
                    do_cos_zero(yh)
                };
                (rh, rl, quadrant == 1 || quadrant == 2)
            }
            _ => {
                let (sh, sl, ch, cl) = if (quadrant & 1) != 0 {
                    let (ch, cl) = do_sin_zero(yh, yl);
                    let (sh, sl) = do_cos_zero(yh);
                    (sh, sl, ch, cl)
                } else {
                    let (sh, sl) = do_sin_zero(yh, yl);
                    let (ch, cl) = do_cos_zero(yh);
                    (sh, sl, ch, cl)
                };
                let (rh, rl) = div22(sh, sl, ch, cl);
                (rh, rl, (quadrant & 1) != 0)
            }
        }
    } else {
        let (sah, sal, cah, cal) = if index <= (64 << 2) {
            (
                trig_tbl::SINCOS_TABLE[index],
                trig_tbl::SINCOS_TABLE[index + 1],
                trig_tbl::SINCOS_TABLE[index + 2],
                trig_tbl::SINCOS_TABLE[index + 3],
            )
        } else {
            let sym = (128 << 2) - index;
            (
                trig_tbl::SINCOS_TABLE[sym + 2],
                trig_tbl::SINCOS_TABLE[sym + 3],
                trig_tbl::SINCOS_TABLE[sym],
                trig_tbl::SINCOS_TABLE[sym + 1],
            )
        };
        let yh2 = yh * yh;
        let ts =
            yh2 * (trig_tbl::S3 + yh2 * (trig_tbl::S5 + yh2 * trig_tbl::S7));
        let tc =
            yh2 * (trig_tbl::C2 + yh2 * (trig_tbl::C4 + yh2 * trig_tbl::C6));

        match function {
            SIN_FN => {
                let (rh, rl) = if (quadrant & 1) != 0 {
                    do_cos_not_zero(yh, yl, sah, sal, cah, cal, ts, tc)
                } else {
                    do_sin_not_zero(yh, yl, sah, sal, cah, cal, ts, tc)
                };
                (rh, rl, quadrant == 2 || quadrant == 3)
            }
            COS_FN => {
                let (rh, rl) = if (quadrant & 1) != 0 {
                    do_sin_not_zero(yh, yl, sah, sal, cah, cal, ts, tc)
                } else {
                    do_cos_not_zero(yh, yl, sah, sal, cah, cal, ts, tc)
                };
                (rh, rl, quadrant == 1 || quadrant == 2)
            }
            _ => {
                let (sh, sl, ch, cl) = if (quadrant & 1) != 0 {
                    let (ch, cl) =
                        do_sin_not_zero(yh, yl, sah, sal, cah, cal, ts, tc);
                    let (sh, sl) =
                        do_cos_not_zero(yh, yl, sah, sal, cah, cal, ts, tc);
                    (sh, sl, ch, cl)
                } else {
                    let (sh, sl) =
                        do_sin_not_zero(yh, yl, sah, sal, cah, cal, ts, tc);
                    let (ch, cl) =
                        do_cos_not_zero(yh, yl, sah, sal, cah, cal, ts, tc);
                    (sh, sl, ch, cl)
                };
                let (rh, rl) = div22(sh, sl, ch, cl);
                (rh, rl, (quadrant & 1) != 0)
            }
        }
    }
}

/// `scs_sin` (`trigo_accurate.c:45-61`).
fn scs_sin(x: Scs) -> Scs {
    let x2 = x.square();
    let mut res = trig_acc::SIN_SCS_POLY[0].mul(x2);
    for coeff in &trig_acc::SIN_SCS_POLY[1..(trig_acc::DEGREE_SIN_SCS - 1) / 2]
    {
        res = coeff.add(res).mul(x2);
    }
    res = res.mul(x);
    x.add(res)
}

/// `scs_cos` (`trigo_accurate.c:67-82`).
fn scs_cos(x: Scs) -> Scs {
    let x2 = x.square();
    let mut res = trig_acc::COS_SCS_POLY[0].mul(x2);
    for coeff in &trig_acc::COS_SCS_POLY[1..(trig_acc::DEGREE_COS_SCS / 2)] {
        res = coeff.add(res).mul(x2);
    }
    res.add(SCS_ONE)
}

/// `scs_sin_rz` (`trigo_accurate.c:208-242`).
fn scs_sin_rz(x: f64) -> f64 {
    #[cfg(test)]
    super::mark_accurate_phase();
    let sc1 = Scs::from_f64(x);
    let (n, sc2) = rem_pio2_scs(&sc1);
    match n & 3 {
        0 => scs_sin(sc2).to_f64_rz(),
        1 => scs_cos(sc2).to_f64_rz(),
        2 => -scs_sin(sc2).to_f64_rz(),
        _ => -scs_cos(sc2).to_f64_rz(),
    }
}

/// `scs_cos_rz` (`trigo_accurate.c:362-396`).
fn scs_cos_rz(x: f64) -> f64 {
    #[cfg(test)]
    super::mark_accurate_phase();
    let sc1 = Scs::from_f64(x);
    let (n, sc2) = rem_pio2_scs(&sc1);
    match n & 3 {
        0 => scs_cos(sc2).to_f64_rz(),
        1 => -scs_sin(sc2).to_f64_rz(),
        2 => -scs_cos(sc2).to_f64_rz(),
        _ => scs_sin(sc2).to_f64_rz(),
    }
}

/// `scs_tan_rz` (`trigo_accurate.c:409-437, 488-499`).
fn scs_tan_rz(x: f64) -> f64 {
    #[cfg(test)]
    super::mark_accurate_phase();
    let x_scs = Scs::from_f64(x);
    let (n, y_scs) = rem_pio2_scs(&x_scs);
    let x2 = y_scs.square();
    let mut res = trig_acc::TAN_SCS_POLY[0].mul(x2);
    for coeff in &trig_acc::TAN_SCS_POLY[1..(trig_acc::DEGREE_TAN_SCS - 1) / 2]
    {
        res = coeff.add(res).mul(x2);
    }
    res = y_scs.add(res.mul(y_scs));
    if (n & 1) == 1 {
        res = res.inv();
        res.sign = -res.sign;
    }
    res.to_f64_rz()
}

/// Sine rounded toward zero (`sin_rz`, `trigo_fast.c:741-790`).
#[must_use]
pub fn sin_rz(x: f64) -> f64 {
    let absxhi = hi_i32(x) & 0x7fff_ffff;
    if absxhi >= 0x7ff0_0000 {
        return x86_default_nan();
    }

    let (rh, rl, epsilon) = if absxhi < trig_tbl::XMAX_SIN_CASE2 {
        if absxhi < trig_tbl::XMAX_RETURN_X_FOR_SIN {
            if x == 0.0 {
                return x;
            }
            return bits_dec(x);
        }
        let xx = x * x;
        let ts =
            x * xx * (trig_tbl::S3 + xx * (trig_tbl::S5 + xx * trig_tbl::S7));
        let (rh, rl) = add12(x, ts);
        (rh, rl, trig_tbl::EPS_SIN_CASE2)
    } else {
        let (mut rh, mut rl, changesign) =
            compute_trig_with_argred(x, absxhi, SIN_FN);
        if changesign {
            rh = -rh;
            rl = -rl;
        }
        (rh, rl, trig_tbl::EPS_SINCOS_CASE3)
    };

    if let Some(res) = test_and_return_rz(rh, rl, epsilon) {
        return res;
    }
    scs_sin_rz(x)
}

/// Cosine rounded toward zero (`cos_rz`, `trigo_fast.c:955-998`).
#[must_use]
pub fn cos_rz(x: f64) -> f64 {
    let absxhi = hi_i32(x) & 0x7fff_ffff;
    if absxhi >= 0x7ff0_0000 {
        return x86_default_nan();
    }

    let (rh, rl, epsilon) = if absxhi < trig_tbl::XMAX_COS_CASE2 {
        if x == 0.0 {
            return 1.0;
        }
        if absxhi < trig_tbl::XMAX_RETURN_1_FOR_COS_RDIR {
            return trig_tbl::ONE_ROUNDED_DOWN;
        }
        let x2 = x * x;
        let tc = x2 * (trig_tbl::C2 + x2 * (trig_tbl::C4 + x2 * trig_tbl::C6));
        let (rh, rl) = add12(1.0, tc);
        (rh, rl, trig_tbl::EPS_COS_CASE2)
    } else {
        let (mut rh, mut rl, changesign) =
            compute_trig_with_argred(x, absxhi, COS_FN);
        if changesign {
            rh = -rh;
            rl = -rl;
        }
        (rh, rl, trig_tbl::EPS_SINCOS_CASE3)
    };

    if let Some(res) = test_and_return_rz(rh, rl, epsilon) {
        return res;
    }
    scs_cos_rz(x)
}

/// Tangent rounded toward zero (`tan_rz`, `trigo_fast.c:1184-1231`).
#[must_use]
pub fn tan_rz(x: f64) -> f64 {
    let absxhi = hi_i32(x) & 0x7fff_ffff;
    if absxhi >= 0x7ff0_0000 {
        return x86_default_nan();
    }

    let (rh, rl, epsilon) = if absxhi < trig_tbl::XMAX_TAN_CASE2 {
        if absxhi < trig_tbl::XMAX_RETURN_X_FOR_TAN {
            return x;
        }
        let x2 = x * x;
        let p5 = trig_tbl::T5
            + x2 * (trig_tbl::T7 + x2 * (trig_tbl::T9 + x2 * trig_tbl::T11));
        let tt = x2 * (trig_tbl::T3H + (trig_tbl::T3L + x2 * p5));
        let (rh, rl) = add12(x, x * tt);
        if let Some(res) = test_and_return_rz(rh, rl, trig_tbl::EPS_TAN_CASE2) {
            return res;
        }
        return scs_tan_rz(x);
    } else {
        let (mut rh, mut rl, changesign) =
            compute_trig_with_argred(x, absxhi, TAN_FN);
        if changesign {
            rh = -rh;
            rl = -rl;
        }
        (rh, rl, trig_tbl::EPS_TAN_CASE3)
    };

    if let Some(res) = test_and_return_rz(rh, rl, epsilon) {
        return res;
    }
    scs_tan_rz(x)
}
