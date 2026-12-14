// SPDX-License-Identifier: GPL-3.0-or-later
//! Arctangent family routines (`atan_rn`, `atan_rz`, `atanpi_rz`) transcribed
//! from INRIA `crlibm 1.0beta4` (`atan_fast.c`, `atan_accurate.c`,
//! LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use super::dd::{
    add12, add22, bits_dec, div22, from_hi_lo, hi_i32, lo_u32, mul12, mul22,
    quieted, test_and_return_rd, test_and_return_ru,
};
use super::scs::Scs;
use super::tables::atan as atan_tbl;
use super::tables::atan_acc;
use super::tables::scs::SCS_ONE;

/// `atan_quick` (`atan_fast.c:38-148`) for `x >= 0`.
fn atan_quick(x: f64) -> (f64, f64, usize) {
    if x > atan_tbl::MIN_REDUCTION_NEEDED {
        let i: usize;
        let xm_bi_hi: f64;
        let xm_bi_lo: f64;
        if x > atan_tbl::ARCTAN_TABLE[61][atan_tbl::B] {
            i = 61;
            (xm_bi_hi, xm_bi_lo) =
                add12(x, -atan_tbl::ARCTAN_TABLE[61][atan_tbl::B]);
        } else {
            let mut idx: i32 = 31;
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 16;
            } else {
                idx += 16;
            }
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 8;
            } else {
                idx += 8;
            }
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 4;
            } else {
                idx += 4;
            }
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 2;
            } else {
                idx += 2;
            }
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 1;
            } else {
                idx += 1;
            }
            if x < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
                idx -= 1;
            }
            i = idx as usize;
            xm_bi_hi = x - atan_tbl::ARCTAN_TABLE[i][atan_tbl::B];
            xm_bi_lo = 0.0;
        }

        let (tmphi, tmplo) = mul12(x, atan_tbl::ARCTAN_TABLE[i][atan_tbl::B]);
        let (x0hi, x0lo) = if x > 1.0 {
            add22(tmphi, tmplo, 1.0, 0.0)
        } else {
            add22(1.0, 0.0, tmphi, tmplo)
        };
        let (xred_hi, xred_lo) = div22(xm_bi_hi, xm_bi_lo, x0hi, x0lo);

        let xred2 = xred_hi * xred_hi;
        let q = xred2
            * (atan_tbl::COEF_POLY[3]
                + xred2
                    * (atan_tbl::COEF_POLY[2]
                        + xred2
                            * (atan_tbl::COEF_POLY[1]
                                + xred2 * atan_tbl::COEF_POLY[0])));

        let mut atanlolo =
            xred_lo + atan_tbl::ARCTAN_TABLE[i][atan_tbl::ATAN_BLO];
        atanlolo += xred_hi * q;
        let (tmphi2, tmplo2) =
            add12(atan_tbl::ARCTAN_TABLE[i][atan_tbl::ATAN_BHI], xred_hi);
        let (atanhi, atanlo) = add12(tmphi2, tmplo2 + atanlolo);
        let index_of_e = usize::from(i >= 10);
        (atanhi, atanlo, index_of_e)
    } else {
        let x2 = x * x;
        let q = x2
            * (atan_tbl::COEF_POLY[3]
                + x2 * (atan_tbl::COEF_POLY[2]
                    + x2 * (atan_tbl::COEF_POLY[1]
                        + x2 * atan_tbl::COEF_POLY[0])));
        let (atanhi, atanlo) = add12(x, x * q);
        (atanhi, atanlo, 2)
    }
}

/// `scs_atan` (`atan_accurate.c:72-147`) for `x >= 0`.
fn scs_atan(x: Scs) -> Scs {
    #[cfg(test)]
    super::mark_accurate_phase();
    let xd = x.to_f64_rn();
    if xd > atan_tbl::MIN_REDUCTION_NEEDED {
        let mut idx: i32 = 31;
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 16;
        } else {
            idx += 16;
        }
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 8;
        } else {
            idx += 8;
        }
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 4;
        } else {
            idx += 4;
        }
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 2;
        } else {
            idx += 2;
        }
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 1;
        } else if idx < 61 {
            idx += 1;
        }
        if xd < atan_tbl::ARCTAN_TABLE[idx as usize][atan_tbl::A] {
            idx -= 1;
        }
        let i = idx as usize;

        let b = Scs::from_f64(atan_tbl::ARCTAN_TABLE[i][atan_tbl::B]);
        let denom1 = b.mul(x);
        let denom2 = denom1.add(SCS_ONE);
        let x_red = x.sub(b).div(denom2);

        let x2 = x_red.square();
        let mut poly = atan_acc::CONSTANT_POLY[0];
        for coeff in &atan_acc::CONSTANT_POLY[1..10] {
            poly = poly.mul(x2);
            poly = coeff.add(poly);
        }
        let poly_scs = poly.mul(x_red);

        let atanbhihi =
            Scs::from_f64(atan_tbl::ARCTAN_TABLE[i][atan_tbl::ATAN_BHI]);
        let atanbhilo =
            Scs::from_f64(atan_tbl::ARCTAN_TABLE[i][atan_tbl::ATAN_BLO]);
        let atanblo = Scs::from_f64(atan_acc::ATAN_BLOLO[i]);
        let atanb = atanbhihi.add(atanbhilo).add(atanblo);
        atanb.add(poly_scs)
    } else {
        let x2 = x.square();
        let mut poly = atan_acc::CONSTANT_POLY[0];
        for coeff in &atan_acc::CONSTANT_POLY[1..10] {
            poly = poly.mul(x2);
            poly = coeff.add(poly);
        }
        poly.mul(x)
    }
}

#[inline]
fn scs_atanpi(x: Scs) -> Scs {
    scs_atan(x).mul(atan_acc::INV_PI_SCS)
}

fn scs_atan_rn(x: f64) -> f64 {
    let (sign, ax) = if x < 0.0 { (-1.0, -x) } else { (1.0, x) };
    let sc1 = Scs::from_f64(ax);
    scs_atan(sc1).to_f64_rn() * sign
}

fn scs_atan_rd(x: f64) -> f64 {
    let (neg, ax) = if x < 0.0 { (true, -x) } else { (false, x) };
    let res = scs_atan(Scs::from_f64(ax));
    if neg {
        -res.to_f64_ru()
    } else {
        res.to_f64_rd()
    }
}

fn scs_atan_ru(x: f64) -> f64 {
    let (neg, ax) = if x < 0.0 { (true, -x) } else { (false, x) };
    let res = scs_atan(Scs::from_f64(ax));
    if neg {
        -res.to_f64_rd()
    } else {
        res.to_f64_ru()
    }
}

fn scs_atanpi_rd(x: f64) -> f64 {
    let (neg, ax) = if x < 0.0 { (true, -x) } else { (false, x) };
    let res = scs_atanpi(Scs::from_f64(ax));
    if neg {
        -res.to_f64_ru()
    } else {
        res.to_f64_rd()
    }
}

fn scs_atanpi_ru(x: f64) -> f64 {
    let (neg, ax) = if x < 0.0 { (true, -x) } else { (false, x) };
    let res = scs_atanpi(Scs::from_f64(ax));
    if neg {
        -res.to_f64_rd()
    } else {
        res.to_f64_ru()
    }
}

#[inline]
fn split_abs(x: f64) -> (i32, u32, f64, f64) {
    let x_hi = hi_i32(x);
    let absxhi = x_hi & 0x7fff_ffff;
    let abs_x = from_hi_lo(absxhi as u32, lo_u32(x));
    let sign = if (x_hi & i32::MIN) != 0 { -1.0 } else { 1.0 };
    (absxhi, lo_u32(x), abs_x, sign)
}

/// Arctangent rounded to nearest (`atan_rn`, `atan_fast.c:156-194`).
#[must_use]
pub fn atan_rn(x: f64) -> f64 {
    let (absxhi, x_lo, abs_x, sign) = split_abs(x);

    if absxhi >= 0x4350_0000 {
        if absxhi > 0x7ff0_0000 || (absxhi == 0x7ff0_0000 && x_lo != 0) {
            return quieted(x);
        }
        return sign * atan_tbl::HALFPI;
    }
    if absxhi < 0x3e40_0000 {
        return x;
    }

    let (atanhi, atanlo, index_of_e) = atan_quick(abs_x);
    if atanhi == (atanhi + (atanlo * atan_tbl::RNCST[index_of_e])) {
        sign * atanhi
    } else {
        sign * scs_atan_rn(abs_x)
    }
}

fn atan_rd(x: f64) -> f64 {
    let (absxhi, x_lo, abs_x, sign) = split_abs(x);

    if absxhi >= 0x4350_0000 {
        if absxhi > 0x7ff0_0000 || (absxhi == 0x7ff0_0000 && x_lo != 0) {
            return quieted(x);
        }
        return if sign > 0.0 {
            atan_tbl::HALFPI
        } else {
            -atan_tbl::HALFPI_TO_PLUS_INFINITY
        };
    }
    if absxhi < 0x3e40_0000 {
        return if sign > 0.0 {
            if x == 0.0 {
                x
            } else {
                bits_dec(x)
            }
        } else {
            x
        };
    }

    let (qh, ql, index_of_e) = atan_quick(abs_x);
    let maxepsilon = atan_tbl::EPSILON[index_of_e];
    let atanhi = sign * qh;
    let atanlo = sign * ql;
    if let Some(res) = test_and_return_rd(atanhi, atanlo, maxepsilon) {
        return res;
    }
    scs_atan_rd(sign * abs_x)
}

fn atan_ru(x: f64) -> f64 {
    let (absxhi, x_lo, abs_x, sign) = split_abs(x);

    if absxhi >= 0x4350_0000 {
        if absxhi > 0x7ff0_0000 || (absxhi == 0x7ff0_0000 && x_lo != 0) {
            return quieted(x);
        }
        return if sign > 0.0 {
            atan_tbl::HALFPI_TO_PLUS_INFINITY
        } else {
            -atan_tbl::HALFPI
        };
    }
    if absxhi < 0x3e40_0000 {
        if x == 0.0 {
            return x;
        }
        return if sign < 0.0 { -bits_dec(abs_x) } else { x };
    }

    let (qh, ql, index_of_e) = atan_quick(abs_x);
    let maxepsilon = atan_tbl::EPSILON[index_of_e];
    let atanhi = sign * qh;
    let atanlo = sign * ql;
    if let Some(res) = test_and_return_ru(atanhi, atanlo, maxepsilon) {
        return res;
    }
    scs_atan_ru(x)
}

/// Arctangent rounded toward zero (`atan_rz`, `atan_fast.c:324-329`).
#[must_use]
pub fn atan_rz(x: f64) -> f64 {
    if x > 0.0 {
        atan_rd(x)
    } else {
        atan_ru(x)
    }
}

fn atanpi_rd(x: f64) -> f64 {
    let (absxhi, x_lo, abs_x, sign) = split_abs(x);

    if absxhi >= 0x4350_0000 {
        if absxhi > 0x7ff0_0000 || (absxhi == 0x7ff0_0000 && x_lo != 0) {
            return quieted(x);
        }
        return if sign > 0.0 { 0.5 } else { -0.5 };
    }
    if absxhi < 0x3e40_0000 {
        if x == 0.0 {
            return x;
        }
        return scs_atanpi_rd(sign * abs_x);
    }

    let (atanhi, atanlo, index_of_e) = atan_quick(abs_x);
    let (pihi, pilo) =
        mul22(atan_tbl::INVPIH, atan_tbl::INVPIL, atanhi, atanlo);
    let maxepsilon = atan_tbl::EPSILON[index_of_e];
    let atanpihi = sign * pihi;
    let atanpilo = sign * pilo;
    if let Some(res) = test_and_return_rd(atanpihi, atanpilo, maxepsilon) {
        return res;
    }
    scs_atanpi_rd(sign * abs_x)
}

fn atanpi_ru(x: f64) -> f64 {
    let (absxhi, x_lo, abs_x, sign) = split_abs(x);

    if absxhi >= 0x4350_0000 {
        if absxhi > 0x7ff0_0000 || (absxhi == 0x7ff0_0000 && x_lo != 0) {
            return quieted(x);
        }
        return if sign > 0.0 { 0.5 } else { -0.5 };
    }
    if absxhi < 0x3e40_0000 {
        if x == 0.0 {
            return x;
        }
        return scs_atanpi_ru(x);
    }

    let (atanhi, atanlo, index_of_e) = atan_quick(abs_x);
    let (pihi, pilo) =
        mul22(atan_tbl::INVPIH, atan_tbl::INVPIL, atanhi, atanlo);
    let maxepsilon = atan_tbl::EPSILON[index_of_e];
    let atanpihi = sign * pihi;
    let atanpilo = sign * pilo;
    if let Some(res) = test_and_return_ru(atanpihi, atanpilo, maxepsilon) {
        return res;
    }
    scs_atanpi_ru(x)
}

/// `atan(x) / pi` rounded toward zero (`atanpi_rz`, `atan_fast.c:500-505`).
#[must_use]
pub fn atanpi_rz(x: f64) -> f64 {
    if x > 0.0 {
        atanpi_rd(x)
    } else {
        atanpi_ru(x)
    }
}
