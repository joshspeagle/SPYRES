// SPDX-License-Identifier: GPL-3.0-or-later
//! Grey Eddington surface boundary condition, and a zero neutrino-loss
//! provider.
//!
//! In the grey Eddington approximation `T(tau)^4 = 3/4 T_eff^4 (tau + 2/3)`
//! with `T_eff^4 = L / (4 pi R^2 sigma)`. Hydrostatic equilibrium with the
//! radiative force `kappa F / c` gives a gas pressure
//! `P_gas(tau) = (1 - Gamma) g tau / kappa`, with
//! `Gamma = kappa L / (4 pi c G M)` and `g = G M / R^2`, and the radiation
//! pressure is `a T(tau)^4 / 3`. The opacity is taken constant above the
//! point where the condition is applied.
//!
//! The structure equations apply the condition at the centre of the
//! outermost cell, at `tau_0 = 2/3 + kappa dm_0 / (8 pi R^2)`, where `R` and
//! `L` are the values at the cell's outer face (the photosphere,
//! `tau = 2/3`).

use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    AtmOut, BatchKey, BatchOutput, NeuOut, Provider, ProviderKind,
    SurfaceInput, ThermoBatch,
};
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G, SIGMA_SB};
use crate::dual::Dual;

/// Temperature and pressure at optical depth `tau` below the photosphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreyOut<R> {
    /// ln(T / K).
    pub ln_t: R,
    /// ln(P / dyn cm^-2), total pressure.
    pub ln_p: R,
    /// Eddington factor `Gamma` (dimensionless).
    pub gamma: R,
}

/// Grey Eddington temperature and pressure at optical depth `tau`
/// (dimensionless) for total mass `mass` (g), photospheric `ln R`
/// (ln cm), luminosity `lum` (erg s^-1) and opacity `kap` (cm^2 g^-1).
#[must_use]
pub fn grey<R: Real>(mass: f64, ln_r: R, lum: R, kap: R, tau: R) -> GreyOut<R> {
    let c = R::cst;
    let r2 = (c(2.0) * ln_r).exp();
    let teff4 = lum / (c(FOUR_PI * SIGMA_SB) * r2);
    let t4 = c(0.75) * teff4 * (tau + c(2.0 / 3.0));
    let gamma = kap * lum / c(FOUR_PI * C_LIGHT * G * mass);
    let p =
        (c(1.0) - gamma) * c(G * mass) / r2 * tau / kap + c(A_RAD / 3.0) * t4;
    GreyOut {
        ln_t: c(0.25) * t4.ln(),
        ln_p: p.ln(),
        gamma,
    }
}

/// The grey atmosphere as an engine provider
/// ([`spyres_next_engine::micro::Atmosphere`]): photospheric (`tau = 2/3`)
/// `ln T` and `ln P` with exact partials in `ln R`, `L` and, through the
/// opacity and its partials [`SurfaceInput::d_kap`], the outermost cell's
/// `ln rho` and `ln T`.
///
/// The structure equations still call [`grey`] directly: they apply the
/// condition at the centre of the outermost cell, where `tau` itself
/// depends on the opacity, and the provider's input has no `tau`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GreyAtmosphere;

impl<P: MathPolicy> Provider<P> for GreyAtmosphere {
    type Input = SurfaceInput;
    type Output = AtmOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "grey-atmosphere"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &SurfaceInput,
        out: &mut AtmOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let bad = MicroError::OutOfDomain {
            provider: "grey-atmosphere",
            zone: 0,
        };
        if !(input.mass > 0.0
            && input.lum > 0.0
            && input.kap > 0.0
            && input.ln_r.is_finite())
        {
            return Err(bad);
        }
        // Partial slots: ln R, L, then the surface cell's ln rho and ln T
        // (through the opacity).
        let s = grey(
            input.mass,
            Dual::<P, 4>::var(input.ln_r, 0),
            Dual::var(input.lum, 1),
            Dual::with_partials(input.kap, &[2, 3], &input.d_kap),
            Dual::cst(2.0 / 3.0),
        );
        if !(s.gamma.v < 1.0 && s.ln_p.v.is_finite()) {
            return Err(bad);
        }
        *out = AtmOut {
            ln_t: s.ln_t.v,
            ln_p: s.ln_p.v,
            d_ln_r: [s.ln_t.d[0], s.ln_p.d[0]],
            d_lum: [s.ln_t.d[1], s.ln_p.d[1]],
            d_ln_rho: [s.ln_t.d[2], s.ln_p.d[2]],
            d_ln_t: [s.ln_t.d[3], s.ln_p.d[3]],
        };
        work.record(WorkEvent::ProviderZones, 1);
        Ok(())
    }
}

/// Neutrino losses of the toy star: zero everywhere. The neutrino energy
/// of hydrogen burning is already excluded from the reaction `Q` values,
/// and the toy star never reaches thermal-neutrino temperatures.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroNeutrino;

impl<P: MathPolicy> Provider<P> for ZeroNeutrino {
    type Input = ThermoBatch;
    type Output = NeuOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "zero-neutrino"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut NeuOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check("zero-neutrino")?;
        out.resize(input.len());
        out.eps_neu.val.fill(0.0);
        out.eps_neu.d_ln_rho.fill(0.0);
        out.eps_neu.d_ln_t.fill(0.0);
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}
