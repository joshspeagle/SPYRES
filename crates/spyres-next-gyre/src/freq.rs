// SPDX-License-Identifier: GPL-3.0-only
//! Frequency scales for the model alone (`common/freq_m.fypp`). The
//! context-dependent scales and shifts are in
//! [`crate::context::Context::freq_scale`] and
//! [`crate::context::Context::freq_shift`] (`common/freq_context_m.fypp`).
//! `freq_scale_parfaitd_model_` belongs to the analytic PARFAITD model,
//! which no MESA run builds.

use crate::constants::GyreConstants;
use crate::model::EvolModel;
use crate::powi::powi_const;
use crate::GyreError;

/// `freq_scale_(units)` (`freq_m.fypp:55-77`).
///
/// # Errors
///
/// [`GyreError::Abort`] for invalid units.
pub fn freq_scale_(units: &str) -> Result<f64, GyreError> {
    match units {
        "NONE" => Ok(1.0),
        "CRITICAL" => Ok((27.0_f64 / 8.0).sqrt()),
        _ => Err(GyreError::Abort("Invalid frequency units")),
    }
}

/// `freq_scale_evol_model_(units, ml)` (`freq_m.fypp:108-131`).
///
/// # Errors
///
/// [`GyreError::Abort`] for invalid units.
pub fn freq_scale_evol_model_(
    units: &str,
    ml: &EvolModel,
    k: &GyreConstants,
) -> Result<f64, GyreError> {
    let twopi = k.math.twopi;
    let base = || -> Result<f64, GyreError> {
        Ok((k.g_gravity * ml.m_star / powi_const(ml.r_star, 3)?).sqrt())
    };
    match units {
        "HZ" => Ok(base()? / twopi),
        "UHZ" => Ok(base()? * 1e6 / twopi),
        "RAD_PER_SEC" => base(),
        "CYC_PER_DAY" => Ok(base()? * 86400.0 / twopi),
        _ => freq_scale_(units),
    }
}

/// `freq_scale_model_(units, ml)` (`freq_m.fypp:81-104`): the
/// `select type` of the model; the only model class here is
/// `evol_model_t`.
///
/// # Errors
///
/// [`GyreError::Abort`] for invalid units.
pub fn freq_scale_model_(
    units: &str,
    ml: &EvolModel,
    k: &GyreConstants,
) -> Result<f64, GyreError> {
    freq_scale_evol_model_(units, ml, k)
}
