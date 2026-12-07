// SPDX-License-Identifier: GPL-3.0-or-later
//! Unified pulsation export dispatch (`star/private/pulse.f90`, Issue #4)
//! and shared Fortran `Ew.dEe` formatting helpers.

use super::cafein::{get_cafein_data, write_cafein_data};
use super::gr1d::export_gr1d;
use super::gsm::{format_gsm_text, try_export_gsm_data};
use super::saio::export_saio;
use crate::controls::StarError;
use crate::pulse::gyre_data::GyreDataError;
use crate::pulse::pulse::{export_fgong, export_gyre, export_osc};
use crate::pulse::write::PulseWriteError;
use crate::state::model::StarModel;

#[inline]
pub(super) fn at1(slice: &[f64], k: usize) -> f64 {
    slice[k - 1]
}

#[allow(clippy::needless_pass_by_value)]
pub(super) fn gyre_err(e: GyreDataError) -> StarError {
    StarError::InvalidInput(e.to_string())
}

#[allow(clippy::needless_pass_by_value)]
fn pulse_write_err(e: PulseWriteError) -> StarError {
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

/// Dispatches pulsation data export by format name (`"gyre"`, `"fgong"`,
/// `"osc"`, `"gsm"`, `"saio"`, `"cafein"`, `"gr1d"`, case-insensitive;
/// `star/private/pulse.f90`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for an unrecognized format name or
/// unsupported option combination.
pub fn export_pulse_by_format(
    model: &StarModel,
    format: &str,
    add_center_point: bool,
) -> Result<String, StarError> {
    let add_atm = model.controls.add_atmosphere_to_pulse_data;
    match format.trim().to_ascii_lowercase().as_str() {
        "gyre" => export_gyre(model, add_center_point, false, add_atm)
            .map_err(pulse_write_err),
        "fgong" => export_fgong(model, add_center_point, false, add_atm)
            .map_err(pulse_write_err),
        "osc" => export_osc(model, add_center_point, false, add_atm)
            .map_err(pulse_write_err),
        "gsm" => {
            let gsm = try_export_gsm_data(
                model,
                add_center_point,
                false,
                add_atm,
                120,
            )?;
            Ok(format_gsm_text(&gsm))
        }
        "saio" => export_saio(model, true, add_atm),
        "cafein" => {
            let (g, p) =
                get_cafein_data(model, add_center_point, true, add_atm)?;
            Ok(write_cafein_data(&g, &p))
        }
        "gr1d" => {
            if add_atm {
                return Err(StarError::InvalidInput(String::from(
                    "add_atmosphere_to_pulse_data is not supported for GR1D",
                )));
            }
            Ok(export_gr1d(model))
        }
        other => Err(StarError::InvalidInput(format!(
            "unrecognized pulse_data_format '{other}' \
             (expected one of gyre, fgong, osc, gsm, saio, cafein, gr1d)"
        ))),
    }
}

/// Dispatches pulsation data export using `model`'s `pulse_data_format`,
/// `add_center_point_to_pulse_data`, and `add_atmosphere_to_pulse_data`
/// controls (`star_export_pulse_data` in `star/private/pulse.f90`).
///
/// # Errors
/// Propagates formatting or configuration errors from [`export_pulse_by_format`].
pub fn export_pulse_with_controls(
    model: &StarModel,
) -> Result<String, StarError> {
    export_pulse_by_format(
        model,
        &model.job.pulse_data_format,
        model.controls.add_center_point_to_pulse_data,
    )
}
