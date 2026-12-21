// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of `star/test_suite/T_tau_gradr/src/run_star_extras.f90`.
//!
//! Exercises the frozen [`StarExtras`] trait, read-only field reads on
//! [`StarModel`], audited runtime control updates via
//! [`StarModel::apply_extras_controls_diff`] (`CFG-RTW-002` `ExtrasHook`), and
//! custom profile columns (`T_check`).

use spyres_const::TWO_THIRDS;
use spyres_math::{exp, log10, pow};
use spyres_star::{
    AtmTTauRelation, ExtrasDirective, StarError, StarExtras, StarModel,
};

/// Evaluates the Hopf function $q(\tau)$ for one of the four upstream
/// `atm_T_tau_relation` choices (`T_tau_gradr/src/run_star_extras.f90:220-246`).
#[must_use]
pub fn eval_t_tau_q(relation: AtmTTauRelation, tau: f64) -> f64 {
    match relation {
        AtmTTauRelation::Eddington => TWO_THIRDS,
        AtmTTauRelation::SolarHopf => {
            (1.0361 - 0.3134 * exp(-2.447_999_95 * tau))
                - 0.295_899_99 * exp(-30.0 * tau)
        }
        AtmTTauRelation::KrishnaSwamy => {
            (1.39 - 0.815 * exp(-2.54 * tau)) - 0.025 * exp(-30.0 * tau)
        }
        AtmTTauRelation::TrampedachSolar => {
            let x = log10(tau);
            (0.688_730_200_592_965_6
                + 0.066_869_786_083_344_9 * (x - 0.114_874_290_276_943_3))
                + 0.765_785_689_340_246_6
                    * exp((x - 0.926_212_649_769_125) / 0.765_785_689_340_246_6)
        }
    }
}

/// Advances `atm_T_tau_relation` through the upstream 4-way cycle
/// (`T_tau_gradr/src/run_star_extras.f90:134-146`).
#[must_use]
pub const fn cycle_atm_t_tau_relation(
    relation: AtmTTauRelation,
) -> AtmTTauRelation {
    match relation {
        AtmTTauRelation::Eddington => AtmTTauRelation::SolarHopf,
        AtmTTauRelation::SolarHopf => AtmTTauRelation::KrishnaSwamy,
        AtmTTauRelation::KrishnaSwamy => AtmTTauRelation::TrampedachSolar,
        AtmTTauRelation::TrampedachSolar => AtmTTauRelation::Eddington,
    }
}

/// Computes the outer-zone ($\tau \le 0.1$) RMS temperature discrepancy in K
/// (`T_tau_gradr/src/run_star_extras.f90:113-126`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn compute_t_rms(model: &StarModel) -> f64 {
    let rel = model.controls.atm_t_tau_relation;
    let teff = model.teff;
    let mut sum_sq = 0.0_f64;
    let mut n = 0_usize;
    for k in 1..model.nz {
        let dq_km1 = model.dq[k - 1];
        let dq_k = model.dq[k];
        let t_face = exp((dq_km1 * model.ln_t[k] + dq_k * model.ln_t[k - 1])
            / (dq_km1 + dq_k));
        let tau_k = model.tau[k];
        let t_check =
            teff * pow(0.75 * (tau_k + eval_t_tau_q(rel, tau_k)), 0.25);
        let diff = t_face - t_check;
        sum_sq += diff * diff;
        n += 1;
        if tau_k > 0.1 {
            break;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum_sq / (n as f64)).sqrt()
    }
}

/// Worked [`StarExtras`] implementation for `star/test_suite/T_tau_gradr`.
#[derive(Debug, Default, Clone)]
pub struct TTauGradrExtras {
    /// Set to `true` if any model exceeds `controls.x_ctrl[0]` (`K`).
    pub failed: bool,
    /// Most recent outer-zone RMS temperature difference (`K`).
    pub last_t_rms: Option<f64>,
    /// Number of relation rotations performed across accepted check calls.
    pub cycle_count: usize,
}

impl StarExtras for TTauGradrExtras {
    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.failed = false;
        self.last_t_rms = None;
        self.cycle_count = 0;
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let t_rms = compute_t_rms(model);
        self.last_t_rms = Some(t_rms);
        let target = model.controls.x_ctrl.first().copied().unwrap_or(1.0);
        if t_rms > target {
            self.failed = true;
        }
        if model.model_number.is_multiple_of(10) {
            let next_rel =
                cycle_atm_t_tau_relation(model.controls.atm_t_tau_relation);
            model.apply_extras_controls_diff("extras:T_tau_gradr", |c| {
                c.atm_t_tau_relation = next_rel;
            });
            self.cycle_count += 1;
        }
        ExtrasDirective::KeepGoing
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let rel = model.controls.atm_t_tau_relation;
        let teff = model.teff;
        let mut vals = Vec::with_capacity(model.nz);
        for &tau_k in model.tau.iter().take(model.nz) {
            vals.push(
                teff * pow(0.75 * (tau_k + eval_t_tau_q(rel, tau_k)), 0.25),
            );
        }
        Ok(vec![(String::from("T_check"), vals)])
    }

    fn extras_after_evolve(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<(), StarError> {
        if !self.failed {
            println!("all values are within tolerance");
        }
        Ok(())
    }
}
