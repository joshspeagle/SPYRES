// SPDX-License-Identifier: GPL-3.0-only
//! Atmospheric cutoff frequencies (`common/atmos_m.fypp:218-247`). The
//! atmosphere coefficients and the complex `atmos_chi` are in
//! [`crate::atmos`]; the real `atmos_chi` is `rad::atmos_chi_r`.

use crate::GyreError;

/// `eval_atmos_cutoff_freqs(V, As, c_1, Gamma_1, lambda, omega_cutoff_lo,
/// omega_cutoff_hi)` (`atmos_m.fypp:218-247`): the atmospheric cutoff
/// frequencies from the supplied coefficients, returned as
/// `(omega_cutoff_lo, omega_cutoff_hi)`.
///
/// # Errors
///
/// [`GyreError::Assert`] when the cutoffs come out in the wrong order
/// (`@:ASSERT`).
pub fn eval_atmos_cutoff_freqs(
    v: f64,
    a_s: f64,
    c_1: f64,
    gamma_1: f64,
    lambda: f64,
) -> Result<(f64, f64), GyreError> {
    let sq = |x: f64| x * x;
    let a = -(4.0 * v / gamma_1 * sq(c_1));
    let b =
        (sq(a_s - v / gamma_1 + 4.0) + 4.0 * v / gamma_1 * a_s + 4.0 * lambda)
            * c_1;
    let c = -(4.0 * lambda * a_s);
    let omega_cutoff_lo =
        ((-b + (sq(b) - 4.0 * a * c).sqrt()) / (2.0 * a)).sqrt();
    let omega_cutoff_hi =
        ((-b - (sq(b) - 4.0 * a * c).sqrt()) / (2.0 * a)).sqrt();
    let ordered = omega_cutoff_hi >= omega_cutoff_lo;
    if !ordered {
        return Err(GyreError::Assert("Incorrect cutoff frequency ordering"));
    }
    Ok((omega_cutoff_lo, omega_cutoff_hi))
}
