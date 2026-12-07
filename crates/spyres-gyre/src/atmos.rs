// SPDX-License-Identifier: GPL-3.0-only
//! Atmosphere coefficient evaluation (`common/atmos_m.fypp`).
#![allow(clippy::too_many_arguments)]

use crate::crmath::sqrt_c;
use crate::fcomplex::Cplx;
use crate::grid::Point;
use crate::model::{idx, EvolModel};
use crate::GyreError;

/// `eval_atmos_coeffs_unno(ml, pt, V, As, c_1, Gamma_1)`
/// (`atmos_m.fypp:243-267`, \[Unn1989\] formulation).
///
/// Returns `(V, As, c_1, Gamma_1)`.
///
/// # Errors
///
/// Model evaluation errors.
pub fn eval_atmos_coeffs_unno(
    ml: &EvolModel,
    pt: Point,
) -> Result<(f64, f64, f64, f64), GyreError> {
    let v = ml.coeff(idx::V_2, pt)? * (pt.x * pt.x);
    let a_s = ml.coeff(idx::AS, pt)?;
    let c_1 = ml.coeff(idx::C_1, pt)?;
    let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
    Ok((v, a_s, c_1, gamma_1))
}

/// `eval_atmos_coeffs_isothrm(ml, pt, V, As, c_1, Gamma_1)`
/// (`atmos_m.fypp:271-296`, isothermal massless atmosphere).
///
/// Returns `(V, As, c_1, Gamma_1)`.
///
/// # Errors
///
/// Model evaluation errors.
pub fn eval_atmos_coeffs_isothrm(
    ml: &EvolModel,
    pt: Point,
) -> Result<(f64, f64, f64, f64), GyreError> {
    let v = ml.coeff(idx::V_2, pt)? * (pt.x * pt.x);
    let a_s = ml.coeff(idx::V_2, pt)?
        * (pt.x * pt.x)
        * (1.0 - 1.0 / ml.coeff(idx::GAMMA_1, pt)?);
    let c_1 = ml.coeff(idx::C_1, pt)?;
    let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
    Ok((v, a_s, c_1, gamma_1))
}

/// `atmos_chi(V, As, c_1, Gamma_1, alpha_omg, omega, lambda, branch)` for a
/// complex frequency (`atmos_chi_c_`, `atmos_m.fypp:119-189`): the
/// atmospheric radial wavenumber on solution branch `branch`.
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid `branch`.
pub fn atmos_chi_c(
    v: f64,
    a_s: f64,
    c_1: f64,
    gamma_1: f64,
    alpha_omg: f64,
    omega: Cplx,
    lambda: Cplx,
    branch: &str,
) -> Result<Cplx, GyreError> {
    let c = Cplx::from_real;
    let oc2 = omega.powi2();
    // c_1*alpha_omg*omega**2
    let c1ao2 = Cplx::real_mul(c_1 * alpha_omg, oc2);
    let a_11 = c(v / gamma_1 - 3.0);
    let a_12 = lambda / c1ao2 - c(v / gamma_1);
    let a_21 = c1ao2 - c(a_s);
    let a_22 = c(a_s + 1.0);
    let b = -(a_11 + a_22);
    let cc = a_11 * a_22 - a_12 * a_21;
    let psi2 = b.powi2() - Cplx::real_mul(4.0, cc);
    let mut psi = sqrt_c(psi2);
    // Adjust the sign of psi to choose the correct solution branch
    match branch {
        "E_POS" => {
            if psi.re < 0.0 {
                psi = -psi;
            }
        }
        "E_NEG" => {
            if psi.re > 0.0 {
                psi = -psi;
            }
        }
        "F_POS" => {
            if ((psi - a_11) * omega.conj()).im < 0.0 {
                psi = -psi;
            }
        }
        "F_NEG" => {
            if ((psi - a_11) * omega.conj()).im > 0.0 {
                psi = -psi;
            }
        }
        "V_POS" => {
            if psi.im / omega.re < 0.0 {
                psi = -psi;
            }
        }
        "V_NEG" => {
            if psi.im / omega.re > 0.0 {
                psi = -psi;
            }
        }
        _ => return Err(GyreError::Abort("Invalid branch")),
    }
    // Set up chi
    if 1.0_f64.copysign(psi.re) == 1.0_f64.copysign(b.re) {
        Ok(-(Cplx::real_mul(2.0, cc) / (b + psi)))
    } else {
        Ok((-b + psi).div_real(2.0))
    }
}
