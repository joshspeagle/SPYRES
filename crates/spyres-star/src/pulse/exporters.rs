// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared pulsation export helpers and Fortran `Ew.dEe` formatting.

use crate::controls::StarError;
use crate::pulse::gyre_data::GyreDataError;

#[inline]
pub(super) fn at1(slice: &[f64], k: usize) -> f64 {
    slice[k - 1]
}

#[allow(clippy::needless_pass_by_value)]
pub(super) fn gyre_err(e: GyreDataError) -> StarError {
    StarError::InvalidInput(e.to_string())
}

/// Evaluates Fortran `Ew.dEe` edit descriptor (leading `0.` without `1P`
/// scale factor), matching `gfortran` formatting of `(1X,E24.14E3)`.
#[must_use]
pub fn fortran_e_no_1p(v: f64, w: usize, d: usize, ed: usize) -> String {
    let body = if v.is_nan() {
        String::from("NaN")
    } else if v.is_infinite() {
        let s = if v.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        };
        if s.len() <= w {
            String::from(s)
        } else if v.is_sign_positive() {
            String::from("Inf")
        } else {
            String::from("-Inf")
        }
    } else if v == 0.0 {
        let zeros = "0".repeat(d);
        let ez = "0".repeat(ed);
        let sign = if v.is_sign_negative() { "-" } else { "" };
        format!("{sign}0.{zeros}E+{ez}")
    } else {
        let prec = d.saturating_sub(1);
        let s = format!("{:.prec$e}", v.abs());
        let (mant, exp_str) = s.split_once('e').unwrap_or((s.as_str(), "0"));
        let digits: String = mant.chars().filter(|&c| c != '.').collect();
        let exp: i64 = exp_str.parse().unwrap_or(0);
        let f_exp = exp + 1;
        let exp_mag = f_exp.unsigned_abs();
        let exp_digits = exp_mag.to_string();
        if exp_digits.len() > ed {
            return "*".repeat(w);
        }
        let exp_sign = if f_exp < 0 { '-' } else { '+' };
        let sign = if v < 0.0 { "-" } else { "" };
        format!("{sign}0.{digits}E{exp_sign}{exp_mag:0ed$}")
    };
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}
