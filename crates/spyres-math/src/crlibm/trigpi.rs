// SPDX-License-Identifier: GPL-3.0-or-later
//! Reduced-pi trigonometric routines (`sinpi_rz`, `cospi_rz`, `tanpi_rz`)
//! transcribed from INRIA `crlibm 1.0beta4` (`trigpi.c`, LGPL-2.1-or-later).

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
    add12, hi_i32, lo_i32, mul12, mul22, mul_add22, test_and_return_rz,
    with_lo_u32, x86_default_nan, DEKKER_SPLIT,
};
use super::scs::Scs;
use super::tables::trigpi as trigpi_tbl;
use super::td::{
    add123, add233_cond, add33_cond, mul133, mul33, recpr33, renormalize3,
    round_towards_zero3,
};

const ONE_M_2M53: f64 = f64::from_bits(0x3fef_ffff_ffff_ffff);

/// `sincospiacc` (`trigpi.c:76-127`).
#[inline]
fn sincospi_acc(x: f64) -> ((f64, f64, f64), (f64, f64, f64)) {
    let (x2h, x2m) = mul12(x, x);

    let s1 = trigpi_tbl::SINPIACC_COEFF_11H;
    let s2 = s1 * x2h;
    let s3 = trigpi_tbl::SINPIACC_COEFF_9H + s2;
    let s4 = s3 * x2h;
    let (s5h, s5m) = add12(trigpi_tbl::SINPIACC_COEFF_7H, s4);
    let (s6h, s6m) = mul_add22(
        trigpi_tbl::SINPIACC_COEFF_5H,
        trigpi_tbl::SINPIACC_COEFF_5M,
        x2h,
        x2m,
        s5h,
        s5m,
    );
    let (s7h, s7m) = mul_add22(
        trigpi_tbl::SINPIACC_COEFF_3H,
        trigpi_tbl::SINPIACC_COEFF_3M,
        x2h,
        x2m,
        s6h,
        s6m,
    );
    let (s8h, s8m) = mul22(s7h, s7m, x2h, x2m);
    let (s9h, s9m, s9l) = add233_cond(
        s8h,
        s8m,
        trigpi_tbl::SINPIACC_COEFF_1H,
        trigpi_tbl::SINPIACC_COEFF_1M,
        trigpi_tbl::SINPIACC_COEFF_1L,
    );
    let (s10h, s10m, s10l) = mul133(x, s9h, s9m, s9l);
    let sin_res = renormalize3(s10h, s10m, s10l);

    let c1 = trigpi_tbl::COSPIACC_COEFF_10H;
    let c2 = c1 * x2h;
    let c3 = trigpi_tbl::COSPIACC_COEFF_8H + c2;
    let c4 = c3 * x2h;
    let (c5h, c5m) = add12(trigpi_tbl::COSPIACC_COEFF_6H, c4);
    let (c6h, c6m) = mul_add22(
        trigpi_tbl::COSPIACC_COEFF_4H,
        trigpi_tbl::COSPIACC_COEFF_4M,
        x2h,
        x2m,
        c5h,
        c5m,
    );
    let (c7h, c7m) = mul_add22(
        trigpi_tbl::COSPIACC_COEFF_2H,
        trigpi_tbl::COSPIACC_COEFF_2M,
        x2h,
        x2m,
        c6h,
        c6m,
    );
    let (c8h, c8m) = mul22(c7h, c7m, x2h, x2m);
    let cos_res = add123(trigpi_tbl::COSPIACC_COEFF_0H, c8h, c8m);

    (sin_res, cos_res)
}

/// `sinpi_accurate` (`trigpi.c:156-190`).
fn sinpi_accurate(y: f64, index: usize, quadrant: i32) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let ((syh, sym, syl), (cyh, cym, cyl)) = sincospi_acc(y);
    let entry = trigpi_tbl::SINCOS_TABLE[index];

    let (mut rh, mut rm, mut rl) = if quadrant == 0 || quadrant == 2 {
        let (t1h, t1m, t1l) =
            mul33(syh, sym, syl, entry.ch, entry.cm, entry.cl);
        let (t2h, t2m, t2l) =
            mul33(entry.sh, entry.sm, entry.sl, cyh, cym, cyl);
        add33_cond(t2h, t2m, t2l, t1h, t1m, t1l)
    } else {
        let (t1h, t1m, t1l) =
            mul33(cyh, cym, cyl, entry.ch, entry.cm, entry.cl);
        let (t2h, t2m, t2l) =
            mul33(entry.sh, entry.sm, entry.sl, syh, sym, syl);
        add33_cond(t1h, t1m, t1l, -t2h, -t2m, -t2l)
    };

    if quadrant >= 2 {
        rh = -rh;
        rm = -rm;
        rl = -rl;
    }
    (rh, rm, rl)
}

/// `cospi_accurate` (`trigpi.c:209-243`).
fn cospi_accurate(y: f64, index: usize, quadrant: i32) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let ((syh, sym, syl), (cyh, cym, cyl)) = sincospi_acc(y);
    let entry = trigpi_tbl::SINCOS_TABLE[index];

    let (mut rh, mut rm, mut rl) = if quadrant == 0 || quadrant == 2 {
        let (t1h, t1m, t1l) =
            mul33(cyh, cym, cyl, entry.ch, entry.cm, entry.cl);
        let (t2h, t2m, t2l) =
            mul33(entry.sh, entry.sm, entry.sl, syh, sym, syl);
        add33_cond(t1h, t1m, t1l, -t2h, -t2m, -t2l)
    } else {
        let (t1h, t1m, t1l) =
            mul33(syh, sym, syl, entry.ch, entry.cm, entry.cl);
        let (t2h, t2m, t2l) =
            mul33(entry.sh, entry.sm, entry.sl, cyh, cym, cyl);
        add33_cond(t2h, t2m, t2l, t1h, t1m, t1l)
    };

    if quadrant == 1 || quadrant == 2 {
        rh = -rh;
        rm = -rm;
        rl = -rl;
    }
    (rh, rm, rl)
}

#[inline]
fn reduce_trigpi(x: f64) -> (f64, usize, i32, i32, i32, f64) {
    let absx = if x < 0.0 { -x } else { x };
    let mut xs = x * 128.0;
    if absx > trigpi_tbl::TWOTO42 {
        let t = with_lo_u32(xs, 0);
        xs -= t;
    }
    let td = trigpi_tbl::TWOTO5251 + xs;
    let u = td - trigpi_tbl::TWOTO5251;
    let y = xs - u;
    let t_lo = lo_i32(td);
    let index = (t_lo & 0x3f) as usize;
    let quadrant = (t_lo & 0xff) >> 6;
    let xih = hi_i32(x);
    let absxih = xih & 0x7fff_ffff;
    let sign = if (xih >> 31) != 0 { -1.0 } else { 1.0 };
    (y, index, quadrant, xih, absxih, sign)
}

#[inline]
fn small_pi_x_rz(x: f64, absxih: i32) -> Option<f64> {
    if absxih < 0x0170_0000 {
        #[cfg(test)]
        super::mark_accurate_phase();
        let res = Scs::from_f64(x).mul(trigpi_tbl::PI_SCS);
        return Some(res.to_f64_rz());
    }
    let tt = x * DEKKER_SPLIT;
    let xh = (x - tt) + tt;
    let xl = x - xh;
    let (rh, rl) = add12(
        xh * trigpi_tbl::PIHH,
        (xl * trigpi_tbl::PIHH + xh * trigpi_tbl::PIHM)
            + (xh * trigpi_tbl::PIM + xl * trigpi_tbl::PIHM),
    );
    test_and_return_rz(rh, rl, trigpi_tbl::PIX_EPS_SIN)
}

/// `sin(pi * x)` rounded toward zero (`sinpi_rz`, `trigpi.c:547-614`).
#[must_use]
pub fn sinpi_rz(x: f64) -> f64 {
    let (mut y, index, quadrant, _xih, absxih, sign) = reduce_trigpi(x);

    if index == 0 && y == 0.0 && (quadrant & 1) == 0 {
        return sign * 0.0;
    }
    y *= trigpi_tbl::INV128;

    if absxih >= 0x7ff0_0000 {
        return x86_default_nan();
    }
    if absxih >= 0x4330_0000 {
        return sign * 0.0;
    }
    if absxih <= 0x3e00_0000 {
        if let Some(res) = small_pi_x_rz(x, absxih) {
            return res;
        }
    }

    let (rh, rm, rl) = sinpi_accurate(y, index, quadrant);
    round_towards_zero3(rh, rm, rl)
}

/// `cos(pi * x)` rounded toward zero (`cospi_rz`, `trigpi.c:805-860`).
#[must_use]
pub fn cospi_rz(x: f64) -> f64 {
    let (mut y, index, quadrant, _xih, absxih, _sign) = reduce_trigpi(x);
    y *= trigpi_tbl::INV128;

    if absxih >= 0x7ff0_0000 {
        return x86_default_nan();
    }
    if absxih >= 0x4340_0000 {
        return 1.0;
    }
    if index == 0 && y == 0.0 && (quadrant & 1) == 1 {
        return 0.0;
    }
    if index == 0 && y == 0.0 && quadrant == 0 {
        return 1.0;
    }
    if index == 0 && y == 0.0 && quadrant == 2 {
        return -1.0;
    }
    if absxih < 0x3e20_0000 {
        return ONE_M_2M53;
    }

    let (rh, rm, rl) = cospi_accurate(y, index, quadrant);
    round_towards_zero3(rh, rm, rl)
}

/// `tan(pi * x)` rounded toward zero (`tanpi_rz`, `trigpi.c:1098-1167`).
#[must_use]
pub fn tanpi_rz(x: f64) -> f64 {
    let (mut y, index, quadrant, _xih, absxih, sign) = reduce_trigpi(x);

    if index == 0 && y == 0.0 && (quadrant & 1) == 0 {
        return sign * 0.0;
    }
    y *= trigpi_tbl::INV128;

    if absxih >= 0x7ff0_0000 {
        return x86_default_nan();
    }
    if absxih >= 0x4330_0000 {
        return sign * 0.0;
    }
    if index == 0 && y == 0.0 {
        // Exact half-integer (`|x| < 2^52`, `(quadrant & 1) == 1`): domain
        // singularity where `cospi_accurate == 0` produces `0xFFF8...` on C/x86.
        return x86_default_nan();
    }
    if absxih <= 0x3e00_0000 {
        if let Some(res) = small_pi_x_rz(x, absxih) {
            return res;
        }
    }

    let (ch, cm, cl) = cospi_accurate(y, index, quadrant);
    let (ich, icm, icl) = recpr33(ch, cm, cl);
    let (sh, sm, sl) = sinpi_accurate(y, index, quadrant);
    let (rh, rm, rl) = mul33(sh, sm, sl, ich, icm, icl);
    round_towards_zero3(rh, rm, rl)
}
