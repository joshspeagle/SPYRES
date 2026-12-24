// SPDX-License-Identifier: GPL-3.0-or-later
//! Toy equation of state: a fully ionised ideal gas plus black-body
//! radiation.
//!
//! With `beta = P_gas / P` the closed forms are
//!
//! - `P = rho k T / (mu m_u) + a T^4 / 3`,
//! - `e = 3/2 P_gas / rho + a T^4 / rho` (erg g^-1),
//! - `chi_rho = dlnP/dlnrho = beta`, `chi_T = dlnP/dlnT = 4 - 3 beta`,
//! - `c_V = (3/2 P_gas + 12 P_rad) / (rho T)`,
//! - `Gamma_3 - 1 = P chi_T / (rho T c_V)`,
//!   `Gamma_1 = chi_T (Gamma_3 - 1) + chi_rho`,
//! - `grad_ad = (Gamma_3 - 1) / Gamma_1`, `c_P = c_V Gamma_1 / chi_rho`,
//! - `s = k/(mu m_u) (3/2 ln T - ln rho) + 4 P_rad / (rho T)` up to a
//!   constant.
//!
//! There is no ionisation, degeneracy or Coulomb correction: the toy star
//! is fully ionised everywhere, including its photosphere.

use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::{A_RAD, K_B, M_U};
use crate::dual::Dual;
use crate::species::inv_mu_from_abar_zbar;

/// Domain of the toy EOS in `ln T` (ln K): 10^2 K to 10^10 K.
pub const LN_T_RANGE: (f64, f64) =
    (4.605_170_185_988_092, 23.025_850_929_940_457);
/// Domain of the toy EOS in `ln rho` (ln g cm^-3): 10^-20 to 10^8.
pub const LN_RHO_RANGE: (f64, f64) =
    (-46.051_701_859_880_914, 18.420_680_743_952_367);

/// Every output of the toy EOS for one zone, as scalars of type `R`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EosState<R> {
    /// Density (g cm^-3).
    pub rho: R,
    /// Temperature (K).
    pub t: R,
    /// Total pressure (dyn cm^-2).
    pub p: R,
    /// ln(P / dyn cm^-2).
    pub ln_p: R,
    /// Gas pressure fraction `beta` (dimensionless).
    pub beta: R,
    /// Specific internal energy (erg g^-1).
    pub e: R,
    /// Specific entropy up to a constant (erg g^-1 K^-1).
    pub s: R,
    /// Adiabatic gradient (dimensionless).
    pub grad_ad: R,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: R,
    /// First adiabatic exponent (dimensionless).
    pub gamma1: R,
    /// `chi_rho = (dln P / dln rho)_T = beta` (dimensionless).
    pub chi_rho: R,
    /// `chi_T = (dln P / dln T)_rho = 4 - 3 beta` (dimensionless).
    pub chi_t: R,
    /// `delta = -dln rho/dln T` at constant pressure, `chi_T / chi_rho`.
    pub delta: R,
}

/// Evaluates the toy EOS at `ln rho` (ln g cm^-3) and `ln T` (ln K) for a
/// mixture with `1 / mu = inv_mu` (dimensionless).
#[must_use]
pub fn eos<R: Real>(ln_rho: R, ln_t: R, inv_mu: f64) -> EosState<R> {
    let c = R::cst;
    let rho = ln_rho.exp();
    let t = ln_t.exp();
    let p_gas = rho * t * c(K_B / M_U * inv_mu);
    let p_rad = c(A_RAD / 3.0) * (c(4.0) * ln_t).exp();
    let p = p_gas + p_rad;
    let beta = p_gas / p;
    let e = (c(1.5) * p_gas + c(3.0) * p_rad) / rho;
    let chi_rho = beta;
    let chi_t = c(4.0) - c(3.0) * beta;
    let rho_t = rho * t;
    let cv = (c(1.5) * p_gas + c(12.0) * p_rad) / rho_t;
    let gamma3m1 = p * chi_t / (rho_t * cv);
    let gamma1 = chi_t * gamma3m1 + chi_rho;
    let s = c(K_B / M_U * inv_mu) * (c(1.5) * ln_t - ln_rho)
        + c(4.0) * p_rad / rho_t;
    EosState {
        rho,
        t,
        p,
        ln_p: p.ln(),
        beta,
        e,
        s,
        grad_ad: gamma3m1 / gamma1,
        cp: cv * gamma1 / chi_rho,
        gamma1,
        chi_rho,
        chi_t,
        delta: chi_t / chi_rho,
    }
}

/// Inverts the toy EOS for `ln T` given `ln rho`, the specific internal
/// energy `e` (erg g^-1) and `1 / mu`, by Newton iteration on `ln T`
/// (`e` increases monotonically with `T` at fixed `rho`).
///
/// # Errors
///
/// Returns [`MicroError::OutOfDomain`] (reported at `zone`) when `e` is not
/// positive and finite or the iteration does not converge to a relative
/// change of `1e-14` in 60 iterations.
pub fn ln_t_from_e<P: MathPolicy>(
    ln_rho: f64,
    e: f64,
    inv_mu: f64,
    zone: usize,
) -> Result<f64, MicroError> {
    let fail = MicroError::OutOfDomain {
        provider: "toy-eos-inversion",
        zone,
    };
    if !(e.is_finite() && e > 0.0) {
        return Err(fail);
    }
    // Start from the gas-only temperature, which is an upper bound.
    let mut ln_t = P::ln(e / (1.5 * K_B / M_U * inv_mu));
    for _ in 0..60 {
        let s = eos(Dual::<P, 1>::cst(ln_rho), Dual::var(ln_t, 0), inv_mu);
        let f = s.e.v - e;
        let step = f / s.e.d[0];
        ln_t -= step;
        if !ln_t.is_finite() {
            return Err(fail);
        }
        if step.abs() <= 1e-14 * ln_t.abs().max(1.0) {
            return Ok(ln_t);
        }
    }
    Err(fail)
}

/// Checks one zone of a batch against the EOS domain.
pub(crate) fn check_zone(
    b: &ThermoBatch,
    k: usize,
    provider: &'static str,
) -> Result<(), MicroError> {
    let ok = b.ln_rho[k].is_finite()
        && b.ln_t[k].is_finite()
        && b.ln_rho[k] >= LN_RHO_RANGE.0
        && b.ln_rho[k] <= LN_RHO_RANGE.1
        && b.ln_t[k] >= LN_T_RANGE.0
        && b.ln_t[k] <= LN_T_RANGE.1
        && b.abar[k] > 0.0
        && b.zbar[k] >= 0.0;
    if ok {
        Ok(())
    } else {
        Err(MicroError::OutOfDomain {
            provider,
            zone: b.first_zone + k,
        })
    }
}

/// The toy EOS as an engine provider ([`spyres_next_engine::micro::Eos`]).
///
/// Partials in `ln rho` and `ln T` are the exact derivatives of the closed
/// forms above, evaluated by forward-mode dual numbers.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToyEos;

impl<P: MathPolicy> Provider<P> for ToyEos {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "toy-eos"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check("toy-eos")?;
        let n = input.len();
        out.resize(n);
        for k in 0..n {
            check_zone(input, k, "toy-eos")?;
            let inv_mu = inv_mu_from_abar_zbar(input.abar[k], input.zbar[k]);
            let s = eos(
                Dual::<P, 2>::var(input.ln_rho[k], 0),
                Dual::var(input.ln_t[k], 1),
                inv_mu,
            );
            for (field, v) in [
                (&mut out.ln_p, s.ln_p),
                (&mut out.e, s.e),
                (&mut out.s, s.s),
                (&mut out.grad_ad, s.grad_ad),
                (&mut out.cp, s.cp),
                (&mut out.gamma1, s.gamma1),
                (&mut out.chi_rho, s.chi_rho),
                (&mut out.chi_t, s.chi_t),
                (&mut out.delta, s.delta),
            ] {
                field.val[k] = v.v;
                field.d_ln_rho[k] = v.d[0];
                field.d_ln_t[k] = v.d[1];
            }
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}
