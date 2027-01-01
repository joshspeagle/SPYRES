// SPDX-License-Identifier: GPL-3.0-or-later
//! Profile-target relax routines from MESA `26.4.1`:
//! - [`PmProfile`]: piecewise-monotone cubic interpolation (`interp_pm`,
//!   `interp_1d/private/interp_1d_pm.f90`), reusing
//!   [`crate::conv_speed::pm_slopes`].
//! - [`RelaxComposition`]: `do_relax_composition` (`star/private/relax.f90:316-550`),
//!   relaxing toward a spatially varying composition profile `xa(species, xq)`.
//! - [`RelaxEntropy`]: `do_relax_entropy` (`star/private/relax.f90:694-960`),
//!   injecting `extra_heat(k) = (1 - S/S_target) * E / (timescale_yr * YEAR)`.
//! - [`run_relax_to_star_cut`][]: `do_relax_to_star_cut`
//!   (`star/private/remove_shells.f90:1156-1404`), replacing the star with a
//!   ZAMS model at the cut mass and relaxing composition (and optionally
//!   entropy) onto the saved interior profiles.

use std::path::PathBuf;
use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_num::Exact;

use crate::consts::{M_SUN, YEAR};
use crate::conv_speed::pm_slopes;
use crate::error::ToyError as StarError;
use crate::init_mod::StartOverrides;
use crate::init_zams::{load_zams_file, ZamsSpec};
use crate::recipe::StarConfig;
use crate::relax::{
    relax, RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView,
};
use crate::species::Species;

/// Piecewise-monotone cubic interpolant (`interp_pm`, `mk_pmcub`) over
/// strictly increasing coordinates `xq`.
#[derive(Debug, Clone, PartialEq)]
pub struct PmProfile {
    xq: Vec<f64>,
    vals: Vec<f64>,
    slopes: Vec<f64>,
}

impl PmProfile {
    /// Builds a piecewise-monotone interpolant over strictly increasing `xq`
    /// and matching `vals`.
    ///
    /// # Errors
    /// Returns an error if lengths differ, are empty, contain non-finite values,
    /// or `xq` is not strictly increasing.
    pub fn new(xq: Vec<f64>, vals: Vec<f64>) -> Result<Self, String> {
        let n = xq.len();
        if n == 0 || vals.len() != n {
            return Err(format!(
                "PmProfile: bad lengths xq={n} vals={}",
                vals.len()
            ));
        }
        for i in 0..n {
            if !xq[i].is_finite() || !vals[i].is_finite() {
                return Err(format!(
                    "PmProfile: non-finite entry at index {i}"
                ));
            }
            if i > 0 && xq[i] <= xq[i - 1] {
                return Err(format!(
                    "PmProfile: xq not strictly increasing at index {i} ({} <= {})",
                    xq[i],
                    xq[i - 1]
                ));
            }
        }
        let slopes = if n >= 4 {
            pm_slopes(&xq, &vals)
        } else {
            vec![0.0; n]
        };
        Ok(Self { xq, vals, slopes })
    }

    /// Evaluates the interpolant at `at`, clamping outside the domain.
    #[must_use]
    pub fn eval(&self, at: f64) -> f64 {
        let n = self.xq.len();
        if n == 1 || at <= self.xq[0] {
            return self.vals[0];
        }
        if at >= self.xq[n - 1] {
            return self.vals[n - 1];
        }
        let j = match self.xq.binary_search_by(|v| v.total_cmp(&at)) {
            Ok(i) => return self.vals[i],
            Err(i) => i.saturating_sub(1).min(n - 2),
        };
        let h = self.xq[j + 1] - self.xq[j];
        let dx = at - self.xq[j];
        if n < 4 {
            return self.vals[j] + (self.vals[j + 1] - self.vals[j]) * (dx / h);
        }
        let s = (self.vals[j + 1] - self.vals[j]) / h;
        let c3 = (3.0 * s - 2.0 * self.slopes[j] - self.slopes[j + 1]) / h;
        let c4 = (self.slopes[j] + self.slopes[j + 1] - 2.0 * s) / (h * h);
        self.vals[j] + dx * (self.slopes[j] + dx * (c3 + dx * c4))
    }
}

/// Cell-centered exterior mass fraction `xq = 1 - q` from surface-first cell
/// mass fractions `dq` (`relax.f90:479-482`, `:896-899`).
#[must_use]
pub fn cell_centered_xq(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    let mut xq = vec![0.0_f64; nz];
    if nz == 0 {
        return xq;
    }
    xq[0] = 0.5 * dq[0];
    for k in 1..nz {
        xq[k] = xq[k - 1] + 0.5 * (dq[k] + dq[k - 1]);
    }
    xq
}

/// Cell-centered `xq` over the remaining interior cells `k_remove..nz`
/// (`star/private/remove_shells.f90:1221-1224`).
///
/// # Errors
/// Returns an error when `k_remove >= dm.len()` or remaining mass is `<= 0`.
pub fn remaining_cell_centered_xq(
    dm: &[f64],
    k_remove: usize,
) -> Result<Vec<f64>, String> {
    let nz = dm.len();
    if k_remove >= nz {
        return Err(format!(
            "remaining_cell_centered_xq: k_remove={k_remove} >= nz={nz}"
        ));
    }
    let m_rem: f64 = dm[k_remove..nz].iter().sum();
    if !(m_rem.is_finite() && m_rem > 0.0) {
        return Err(format!(
            "remaining_cell_centered_xq: invalid remaining mass {m_rem:e}"
        ));
    }
    let num_pts = nz - k_remove;
    let mut xq = vec![0.0_f64; num_pts];
    xq[0] = 0.5 * dm[k_remove] / m_rem;
    for k0 in 1..num_pts {
        xq[k0] = xq[k0 - 1]
            + 0.5 * (dm[k_remove + k0] + dm[k_remove + k0 - 1]) / m_rem;
    }
    Ok(xq)
}

/// `extra_heat` kernel for `do_relax_entropy` (`relax.f90:942-943`):
/// `extra_heat(k) = (1 - S / S_target) * E / (timescale_yr * YEAR)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EntropyRelaxHeat {
    /// Target specific entropy profile (`erg g^-1 K^-1`) over cell `xq`.
    pub target: PmProfile,
    /// `timescale_for_relax_entropy` (`yr`, must be `> 0`).
    pub timescale_yr: f64,
}

impl EntropyRelaxHeat {
    /// Evaluates `extra_heat` (`erg g^-1 s^-1`) for a cell at `xq_k` with
    /// specific entropy `s` (`erg g^-1 K^-1`) and specific internal energy
    /// `e` (`erg g^-1`). Returns `0.0` when `s_target <= 0` or non-finite.
    #[must_use]
    pub fn extra_heat(&self, xq_k: f64, s: f64, e: f64) -> f64 {
        let s_target = self.target.eval(xq_k);
        if !(s_target.is_finite()
            && s_target > 0.0
            && s.is_finite()
            && e.is_finite()
            && self.timescale_yr.is_finite()
            && self.timescale_yr > 0.0)
        {
            return 0.0;
        }
        (1.0 - s / s_target) * e / (self.timescale_yr * YEAR)
    }
}

/// Controls for `do_relax_to_star_cut` (`remove_shells.f90:1024-1404`) and its
/// nested `do_relax_composition` / `do_relax_entropy` phases.
#[derive(Debug, Clone, PartialEq)]
pub struct StarCutControls {
    /// `remove_surface_by_relax_to_star_cut` (`star_job`).
    pub enabled: bool,
    /// `remove_surface_do_jrot` (`star_job`, default `.false.`).
    pub do_jrot: bool,
    /// `remove_surface_do_entropy` (`star_job`, default `.false.`).
    pub do_entropy: bool,
    /// `remove_surface_turn_off_energy_sources_and_sinks` (`star_job`,
    /// default `.true.`).
    pub turn_off_energy_sources_and_sinks: bool,
    /// `timescale_for_relax_composition` (`s`, `< 0` uses step-based ramp).
    pub timescale_for_relax_composition: f64,
    /// `num_steps_to_relax_composition` (`star_job.defaults:892`, `100`).
    pub num_steps_to_relax_composition: i64,
    /// `timescale_for_relax_entropy` (`yr`).
    pub timescale_for_relax_entropy: f64,
    /// `max_dt_for_relax_entropy` (`yr`).
    pub max_dt_for_relax_entropy: f64,
    /// `num_timescales_for_relax_entropy`.
    pub num_timescales_for_relax_entropy: f64,
    /// `max_steps_to_relax_entropy`.
    pub max_steps_to_relax_entropy: i64,
    /// Resolved path to `zams_z2m2_y28.data` (`init.f90` `load_zams_model`).
    pub zams_catalog_path: Option<PathBuf>,
}

impl Default for StarCutControls {
    fn default() -> Self {
        Self {
            enabled: false,
            do_jrot: false,
            do_entropy: false,
            turn_off_energy_sources_and_sinks: true,
            timescale_for_relax_composition: -1.0,
            num_steps_to_relax_composition: 100,
            timescale_for_relax_entropy: 1.0e-5,
            max_dt_for_relax_entropy: 1.0e-6,
            num_timescales_for_relax_entropy: 50.0,
            max_steps_to_relax_entropy: 10_000,
            zams_catalog_path: None,
        }
    }
}

/// `do_relax_composition` (`star/private/relax.f90:316-550`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxComposition {
    /// `num_steps_to_use` (used when `timescale_s < 0.0`).
    pub num_steps: i64,
    /// `timescale_for_relax_composition` (`s`; `< 0.0` ramps linearly over
    /// `num_steps`, `>= 0.0` uses `min(1, dt_s / timescale_s)`, matching
    /// `relax.f90:459-464, 537-539`).
    pub timescale_s: f64,
    /// Per-species target abundance profiles over cell-centered `xq`.
    pub profiles: Vec<PmProfile>,
    /// Largest normalized target row-sum error `|sum(X) - 1.0|` (`None` when
    /// every row already summed to `1.0`).
    pub max_norm_err: Option<f64>,
    prev_dt_s: Option<f64>,
}

impl RelaxComposition {
    /// Builds from pre-constructed species target profiles on a shared `xq`.
    ///
    /// # Errors
    /// Returns an error if `profiles` is empty or `timescale_s` is non-finite.
    pub fn from_profiles(
        xq: &[f64],
        xa: &[Vec<f64>],
        num_steps: i64,
        timescale_s: f64,
    ) -> Result<Self, String> {
        Self::from_profiles_labeled(
            xq,
            xa,
            num_steps,
            timescale_s,
            "RelaxComposition profile",
        )
    }

    fn from_profiles_labeled(
        xq: &[f64],
        xa: &[Vec<f64>],
        num_steps: i64,
        timescale_s: f64,
        label: &str,
    ) -> Result<Self, String> {
        if xa.is_empty() {
            return Err("RelaxComposition: empty species list".to_owned());
        }
        if !timescale_s.is_finite() {
            return Err(format!(
                "RelaxComposition: non-finite timescale_s={timescale_s}"
            ));
        }
        let mut cols = xa.to_vec();
        let max_norm_err =
            crate::relax_ops::validate_and_normalize_target_rows(
                &mut cols, label,
            )?;
        let mut profiles = Vec::with_capacity(cols.len());
        for (j, col) in cols.into_iter().enumerate() {
            profiles.push(
                PmProfile::new(xq.to_vec(), col)
                    .map_err(|e| format!("species {j}: {e}"))?,
            );
        }
        Ok(Self {
            num_steps,
            timescale_s,
            profiles,
            max_norm_err,
            prev_dt_s: None,
        })
    }

    /// Extracts composition targets from `state` cells `k_remove..nz`.
    ///
    /// # Errors
    /// Returns an error when `k_remove >= nz` or `PmProfile` validation fails.
    pub fn from_state_cut(
        state: &State,
        k_remove: usize,
        num_steps: i64,
        timescale_s: f64,
    ) -> Result<Self, String> {
        let xq = remaining_cell_centered_xq(&state.dm, k_remove)?;
        let n_sp = state.x.n_species();
        let nz = state.n_zones();
        let mut xa = Vec::with_capacity(n_sp);
        for j in 0..n_sp {
            xa.push(state.x.species(j)[k_remove..nz].to_vec());
        }
        Self::from_profiles_labeled(
            &xq,
            &xa,
            num_steps,
            timescale_s,
            "RelaxComposition cut state",
        )
    }

    /// Relaxation blend fraction `lambda` (`relax.f90:459-464`, `dt_s` in
    /// seconds matching `s% dt`).
    #[must_use]
    pub fn lambda(&self, dt_s: f64, model_number: u64) -> f64 {
        if self.timescale_s < 0.0 {
            #[allow(clippy::cast_precision_loss)]
            let m = model_number as f64;
            #[allow(clippy::cast_precision_loss)]
            let denom = (self.num_steps as f64 - 1.0).max(1.0);
            ((m - 1.0) / denom).clamp(0.0, 1.0)
        } else if self.timescale_s == 0.0 {
            1.0
        } else {
            (dt_s / self.timescale_s).min(1.0)
        }
    }

    /// Applies `relax_composition_adjust_model` (`relax.f90:472-506`) in
    /// place and returns mean `|xa - target|`.
    ///
    /// # Errors
    /// Returns an error when species counts mismatch or total mass is `<= 0`.
    pub fn adjust_state(
        &self,
        state: &mut State,
        dt_s: f64,
        model_number: u64,
    ) -> Result<f64, String> {
        let nz = state.n_zones();
        let n_sp = state.x.n_species();
        if n_sp != self.profiles.len() {
            return Err(format!(
                "RelaxComposition: species mismatch state={n_sp} target={}",
                self.profiles.len()
            ));
        }
        let m_tot: f64 = state.dm.iter().sum();
        if !(m_tot.is_finite() && m_tot > 0.0) {
            return Err(format!("RelaxComposition: bad total mass {m_tot:e}"));
        }
        let dq: Vec<f64> = state.dm.iter().map(|&d| d / m_tot).collect();
        let xq = cell_centered_xq(&dq);
        let lam = self.lambda(dt_s, model_number);
        let mut err_sum = 0.0_f64;
        for (k, &xk) in xq.iter().enumerate() {
            let mut sum = 0.0_f64;
            for (j, prof) in self.profiles.iter().enumerate() {
                let target = prof.eval(xk).max(0.0);
                let v = (1.0 - lam) * state.x.get(j, k) + lam * target;
                state.x.set(j, k, v);
                sum += v;
            }
            if !(sum.is_finite() && sum > 0.0) {
                return Err(format!(
                    "RelaxComposition: cell {k} blended mass-fraction sum is \
                     non-positive or non-finite ({sum:e})"
                ));
            }
            for (j, prof) in self.profiles.iter().enumerate().take(n_sp) {
                let vn = state.x.get(j, k) / sum;
                state.x.set(j, k, vn);
                let target = prof.eval(xk).max(0.0);
                err_sum += (vn - target).abs();
            }
        }
        #[allow(clippy::cast_precision_loss)]
        Ok(err_sum / (nz * n_sp) as f64)
    }

    fn finished(&self, dt_s: f64, model_number: u64) -> bool {
        if self.timescale_s < 0.0 {
            let limit = u64::try_from(self.num_steps.max(0)).unwrap_or(0);
            model_number >= limit
        } else {
            model_number > 1
                && self.prev_dt_s.is_some_and(|old| {
                    dt_s > self.timescale_s && old > self.timescale_s
                })
        }
    }
}

impl RelaxOp for RelaxComposition {
    fn name(&self) -> &'static str {
        "relax_composition"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        if start.x.n_species() != self.profiles.len() {
            return Err(format!(
                "species mismatch: state={} target={}",
                start.x.n_species(),
                self.profiles.len()
            ));
        }
        ctl.burn_composition = false;
        ctl.mixing = false;
        cfg.start_energy = crate::recipe::StartEnergy::TrialComposition;
        Ok(())
    }

    fn has_adjust_try(&self) -> bool {
        true
    }

    fn adjust_try(
        &mut self,
        state: &mut State,
        dt_s: f64,
        next_model: u64,
    ) -> Result<bool, String> {
        let _ = self.adjust_state(state, dt_s, next_model)?;
        Ok(true)
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        _edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        // Match `relax.f90:533-539`: test the step just finished (`s% dt`)
        // and the previous finished step (`s% dt_old`).
        let dt_s = view.row.dt;
        if self.finished(dt_s, view.state.model_number) {
            return Ok(RelaxAction::Finished);
        }
        self.prev_dt_s = Some(dt_s);
        Ok(RelaxAction::KeepGoing)
    }
}

/// `do_relax_entropy` (`star/private/relax.f90:694-960`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxEntropy {
    /// `max_steps_to_relax_entropy`.
    pub max_steps: i64,
    /// `timescale_for_relax_entropy` (`yr`).
    pub timescale_yr: f64,
    /// `max_dt_for_relax_entropy` (`yr`).
    pub max_dt_yr: f64,
    /// `num_timescales_for_relax_entropy`.
    pub num_timescales: f64,
    /// `remove_surface_turn_off_energy_sources_and_sinks`.
    pub turn_off_energy_sources_and_sinks: bool,
    /// Heating kernel installed on `StarConfig::entropy_relax_heat`.
    pub heat: Arc<EntropyRelaxHeat>,
}

impl RelaxEntropy {
    /// Builds from a target specific entropy profile (`erg g^-1 K^-1`) over
    /// `xq`.
    ///
    /// # Errors
    /// Returns an error if inputs are invalid or non-finite.
    pub fn from_entropy(
        xq: &[f64],
        entropy: &[f64],
        cut: &StarCutControls,
    ) -> Result<Self, String> {
        if !(cut.timescale_for_relax_entropy.is_finite()
            && cut.timescale_for_relax_entropy > 0.0)
        {
            return Err(format!(
                "timescale_for_relax_entropy must be finite and > 0 (got {})",
                cut.timescale_for_relax_entropy
            ));
        }
        if !(cut.max_dt_for_relax_entropy.is_finite()
            && cut.max_dt_for_relax_entropy > 0.0)
        {
            return Err(format!(
                "max_dt_for_relax_entropy must be finite and > 0 (got {})",
                cut.max_dt_for_relax_entropy
            ));
        }
        if !(cut.num_timescales_for_relax_entropy.is_finite()
            && cut.num_timescales_for_relax_entropy >= 0.0)
        {
            return Err(format!(
                "num_timescales_for_relax_entropy must be finite and >= 0 (got {})",
                cut.num_timescales_for_relax_entropy
            ));
        }
        if cut.max_steps_to_relax_entropy <= 0 {
            return Err(format!(
                "max_steps_to_relax_entropy must be > 0 (got {})",
                cut.max_steps_to_relax_entropy
            ));
        }
        let target = PmProfile::new(xq.to_vec(), entropy.to_vec())?;
        Ok(Self {
            max_steps: cut.max_steps_to_relax_entropy,
            timescale_yr: cut.timescale_for_relax_entropy,
            max_dt_yr: cut.max_dt_for_relax_entropy,
            num_timescales: cut.num_timescales_for_relax_entropy,
            turn_off_energy_sources_and_sinks: cut
                .turn_off_energy_sources_and_sinks,
            heat: Arc::new(EntropyRelaxHeat {
                target,
                timescale_yr: cut.timescale_for_relax_entropy,
            }),
        })
    }

    fn finished(&self, age_s: f64, model_number: u64) -> bool {
        let target_age_s = self.timescale_yr * self.num_timescales * YEAR;
        let max_models = u64::try_from(self.max_steps.max(0)).unwrap_or(0);
        age_s >= target_age_s || model_number >= max_models
    }
}

impl RelaxOp for RelaxEntropy {
    fn name(&self) -> &'static str {
        "relax_entropy"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        ctl.burn_composition = false;
        ctl.mixing = false;
        let max_dt_s = self.max_dt_yr * YEAR;
        ctl.max_dt = Some(max_dt_s);
        ctl.dt_next = Some(start.dt.min(max_dt_s));
        cfg.entropy_relax_heat = Some(Arc::clone(&self.heat));
        if self.turn_off_energy_sources_and_sinks {
            cfg.eps_nuc_factor = 0.0;
            cfg.structure_eps_nuc_factor = 0.0;
            cfg.non_nuc_neu_factor = 0.0;
        }
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        _edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        if self.finished(view.state.age, view.state.model_number) {
            return Ok(RelaxAction::Finished);
        }
        Ok(RelaxAction::KeepGoing)
    }
}

/// Relative layer-count change below which `SettleMesh` treats the cut mesh
/// as settled (`< 1%`): ignores single-cell remesh jitter while still
/// requiring real re-gridding to finish before `relax_composition` starts.
const SETTLE_REL_TOL: f64 = 0.01;

/// Maximum number of `SettleMesh` steps before finishing gracefully without
/// error: caps pathological cut-mesh oscillation after the bulk `3788 -> ~515`
/// reduction is already done.
const MAX_SETTLE_STEPS: u32 = 30;

/// Executes MESA's `do_relax_to_star_cut`
/// (`star/private/remove_shells.f90:1156-1404`), keeping cells
/// `k_remove..nz` as the target interior profile.
///
/// Pre-composition mesh-settling phase (`1e3 yr`, composition untouched):
/// settles the mesh after the envelope cut, stopping once
/// `|nz_now - nz_prev| / nz_prev < SETTLE_REL_TOL` for 4 consecutive steps, or
/// gracefully after `MAX_SETTLE_STEPS` steps (no error).
struct SettleMesh {
    last_nz: Option<usize>,
    stable: u32,
    steps: u32,
    hit_cap: bool,
    last_rel: Option<f64>,
}

impl SettleMesh {
    fn new() -> Self {
        Self {
            last_nz: None,
            stable: 0,
            steps: 0,
            hit_cap: false,
            last_rel: None,
        }
    }

    fn observe(&mut self, nz_now: usize) -> bool {
        self.steps += 1;
        let rel = match self.last_nz {
            Some(prev) if prev > 0 => {
                (nz_now as f64 - prev as f64).abs() / prev as f64
            }
            _ => f64::INFINITY,
        };
        if self.last_nz.is_some() {
            self.last_rel = Some(rel);
        }
        if self.last_nz.is_some() && rel < SETTLE_REL_TOL {
            self.stable += 1;
        } else {
            self.stable = 0;
        }
        self.last_nz = Some(nz_now);
        if self.stable >= 4 {
            return true;
        }
        if self.steps >= MAX_SETTLE_STEPS {
            self.hit_cap = true;
            return true;
        }
        false
    }

    fn reason(&self) -> &'static str {
        if self.hit_cap {
            "step_cap_30"
        } else {
            "stable_1pct"
        }
    }
}

fn reset_state_after_settle(state: &mut State, saved_dt: f64) {
    state.age = 0.0;
    state.model_number = 0;
    if saved_dt > 0.0 {
        state.dt = saved_dt;
    }
}

impl RelaxOp for SettleMesh {
    fn name(&self) -> &'static str {
        "settle_mesh"
    }

    fn configure(
        &mut self,
        _cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        _start: &State,
    ) -> Result<(), String> {
        ctl.burn_composition = false;
        ctl.mixing = false;
        ctl.dt_next = Some(1.0e3 * YEAR);
        ctl.max_steps = Some(u64::from(MAX_SETTLE_STEPS) + 1);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        _edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        if self.observe(view.state.n_zones()) {
            Ok(RelaxAction::Finished)
        } else {
            Ok(RelaxAction::KeepGoing)
        }
    }
}

/// Collects any deferred-remesh summary lines emitted by a nested relax.
fn push_deferred_notes(notes: &mut Vec<String>, lines: &[String]) {
    for line in lines {
        if line.contains("deferred") {
            notes.push(line.clone());
        }
    }
}

/// Executes MESA `26.4.1` `do_relax_to_star_cut`
/// (`star/private/remove_shells.f90:1156-1404`) and returns `(state, notes)`
/// where `notes` records `settle_mesh` and any deferred-remesh summaries for
/// `run.txt`.
///
/// # Errors
/// Returns an error if `state.inner.r != 0.0`, `zams_catalog_path` is unset,
/// `entropy` is missing when `do_entropy` is set, ZAMS loading fails, or any
/// nested relax fails.
pub fn run_relax_to_star_cut(
    cfg: &StarConfig,
    state: &State,
    species: &Species,
    k_remove: usize,
    entropy: Option<&[f64]>,
    cut: &StarCutControls,
) -> Result<(State, Vec<String>), StarError> {
    if state.inner.r != 0.0 {
        return Err(StarError::Model(
            "do_relax_to_star_cut requires R_center == 0".to_owned(),
        ));
    }
    let nz = state.n_zones();
    if k_remove >= nz {
        return Err(StarError::Model(format!(
            "do_relax_to_star_cut: k_remove={k_remove} >= nz={nz}"
        )));
    }
    let zams_path = cut.zams_catalog_path.as_deref().ok_or_else(|| {
        StarError::Model(
            "do_relax_to_star_cut: zams_z2m2_y28.data path is unset".to_owned(),
        )
    })?;
    let xq = remaining_cell_centered_xq(&state.dm, k_remove)
        .map_err(StarError::Model)?;
    let saved_age = state.age;
    let saved_model = state.model_number;
    let saved_dt = state.dt;
    let had_vel = state.vel.is_some();
    let j_rot_target = if cut.do_jrot {
        state.j_rot.as_ref().map(|jr| jr[k_remove..nz].to_vec())
    } else {
        None
    };

    let m_cut = state.inner.m + state.dm[k_remove..nz].iter().sum::<f64>();
    let zams = load_zams_file(
        zams_path,
        species,
        &ZamsSpec {
            initial_mass: m_cut / M_SUN,
            initial_z: 0.02,
            initial_y: 0.28,
            overrides: StartOverrides {
                net_change: true,
                ..StartOverrides::default()
            },
        },
    )?;
    let mut work = zams.state;
    work.age = 0.0;
    work.model_number = 0;
    work.vel = None;
    work.u = None;
    work.j_rot = None;
    // Match MESA `init.f90:1014-1016` / `remove_shells.f90`: preserve the
    // positive pre-cut `dt_next` (not overwritten by `yrs_for_init_timestep`)
    // when timescale-based composition relaxation uses `dt / timescale`.
    if cut.timescale_for_relax_composition > 0.0 && saved_dt > 0.0 {
        work.dt = saved_dt;
    }

    let mut comp_op = RelaxComposition::from_state_cut(
        state,
        k_remove,
        cut.num_steps_to_relax_composition,
        cut.timescale_for_relax_composition,
    )
    .map_err(StarError::Model)?;
    let mut relax_cfg = cfg.clone();
    relax_cfg.clear_face_caches();
    relax_cfg.receipts = cfg
        .receipts
        .as_ref()
        .map(crate::receipts::ReceiptHandle::fork_for_relax);
    // Match MESA `init.f90:921` (`load_zams_model` sets
    // `doing_first_model_of_run = .true.`): skip remesh on step 1 of
    // `relax_composition` (`evolve.f90:1882-1883`).
    relax_cfg.first_model_of_run = true;
    relax_cfg.entropy_relax_heat = None;
    relax_cfg.star_cut = None;
    // MESA turns off v_flag, u_flag and rotation before loading ZAMS
    // (`remove_shells.f90:1255-1280`).
    if let Some(rc) = &relax_cfg.receipts {
        use crate::receipts::ReceiptValue;
        let at = concat!(file!(), ":", line!());
        let why = "do_relax_to_star_cut disables hydro/velocity flags \
                   (remove_shells.f90:1255-1280)";
        // Unconditionally record on the forked relax handle: a hook may have
        // switched `v_flag` off before the cut (leaving the intake expectation
        // `new_v_flag = true` in place), and `evolve_core` re-checks it on
        // each nested relax.
        rc.record_override(
            "new_v_flag",
            ReceiptValue::Bool(cfg.v_flag.unwrap_or(false)),
            ReceiptValue::Bool(false),
            why,
            at,
        );
        rc.record_override(
            "use_momentum_outer_bc",
            ReceiptValue::Bool(cfg.momentum_outer_bc),
            ReceiptValue::Bool(false),
            why,
            at,
        );
        rc.record_override(
            "use_fixed_vsurf_outer_bc",
            ReceiptValue::Bool(cfg.riemann.fixed_vsurf.is_some()),
            ReceiptValue::Bool(false),
            why,
            at,
        );
    }
    relax_cfg.u_flag = Some(false);
    relax_cfg.v_flag = Some(false);
    relax_cfg.momentum_outer_bc = false;
    relax_cfg.riemann.fixed_vsurf = None;
    relax_cfg.amr.use_split_merge_amr = false;
    if cut.turn_off_energy_sources_and_sinks {
        relax_cfg.eps_nuc_factor = 0.0;
        relax_cfg.structure_eps_nuc_factor = 0.0;
        relax_cfg.non_nuc_neu_factor = 0.0;
    }
    let mut comp_cfg = relax_cfg.clone();
    comp_cfg.rotation = None;
    comp_cfg.rotation_run = None;
    comp_cfg.receipts = relax_cfg
        .receipts
        .as_ref()
        .map(crate::receipts::ReceiptHandle::fork_for_relax);
    if let Some(rc) = &comp_cfg.receipts {
        let at = concat!(file!(), ":", line!());
        let why = "rotation re-enabled after relax_composition \
                   (remove_shells.f90:1328-1342)";
        for key in [
            "change_rotation_flag",
            "change_initial_rotation_flag",
            "new_rotation_flag",
            "change_d_omega_flag",
            "change_initial_d_omega_flag",
            "new_d_omega_flag",
        ] {
            rc.wait(key, why, "run_relax_to_star_cut", at);
        }
    }
    let mut notes = Vec::new();
    if let Some(max_err) = comp_op.max_norm_err {
        notes
            .push(format!("relax_composition_max_row_norm_err: {max_err:.3e}"));
    }
    if cut.timescale_for_relax_composition > 0.0 {
        let nz_before = work.n_zones();
        let mut settle_op = SettleMesh::new();
        let (ro_settle, _) = relax::<Exact>(&comp_cfg, work, &mut settle_op)?;
        push_deferred_notes(&mut notes, &ro_settle.progress_lines);
        work = ro_settle.final_state;
        let nz_after = work.n_zones();
        let last = nz_after.saturating_sub(1);
        let rel_str = settle_op
            .last_rel
            .map_or_else(|| "none".to_owned(), |r| format!("{r:.3e}"));
        notes.push(format!(
            "star_cut_stage: settle_mesh steps={} retries={} nz={} -> {} dt={:.3e} s log_Tc={:.6} log_rhoc={:.6} stop={} last_d_nz_rel={}",
            ro_settle.steps,
            ro_settle.retries.solve + ro_settle.retries.limit + ro_settle.retries.evaluation,
            nz_before,
            nz_after,
            work.dt,
            work.ln_t[last] / std::f64::consts::LN_10,
            work.ln_rho[last] / std::f64::consts::LN_10,
            settle_op.reason(),
            rel_str,
        ));
        reset_state_after_settle(&mut work, saved_dt);
    }
    let (ro_comp, _) = relax::<Exact>(&comp_cfg, work, &mut comp_op)?;
    push_deferred_notes(&mut notes, &ro_comp.progress_lines);
    let mut next = ro_comp.final_state;
    {
        let last = next.n_zones().saturating_sub(1);
        let m_tot: f64 = next.dm.iter().sum();
        let mut m_above = 0.0;
        let mut k_half = 0;
        for (k, &dm) in next.dm.iter().enumerate() {
            if m_above + 0.5 * dm >= 0.5 * m_tot {
                k_half = k;
                break;
            }
            m_above += dm;
        }
        let max_dx_at = |k: usize, xq_k: f64| -> f64 {
            comp_op
                .profiles
                .iter()
                .enumerate()
                .map(|(j, p)| (next.x.get(j, k) - p.eval(xq_k).max(0.0)).abs())
                .fold(0.0_f64, f64::max)
        };
        let xq_k = |k: usize| -> f64 {
            let above: f64 = next.dm[..k].iter().sum();
            (above + 0.5 * next.dm[k]) / m_tot
        };
        eprintln!(
            "star_cut_stage: relax_composition steps={} nz={} dt={:.3e} s log_Tc={:.6} log_rhoc={:.6} max_dX_surf={:.3e} max_dX_mid={:.3e} max_dX_ctr={:.3e}",
            ro_comp.steps,
            next.n_zones(),
            next.dt,
            next.ln_t[last] / std::f64::consts::LN_10,
            next.ln_rho[last] / std::f64::consts::LN_10,
            max_dx_at(0, xq_k(0)),
            max_dx_at(k_half, xq_k(k_half)),
            max_dx_at(last, xq_k(last)),
        );
    }

    // `remove_shells.f90:1328-1342`: re-enable rotation and relax j_rot using
    // `star_job.defaults:1083-1086` values. After `relax_composition` ends,
    // `doing_first_model_of_run` is false (`evolve.f90:2366`).
    relax_cfg.first_model_of_run = false;
    let post_cfg = if let Some(jr_target) = j_rot_target {
        if relax_cfg.rotation_run.is_none() {
            return Err(StarError::Model(
                "do_relax_to_star_cut: j_rot present without rotation_run"
                    .to_owned(),
            ));
        }
        next.age = 0.0;
        next.model_number = 0;
        next.j_rot = Some(vec![0.0; next.n_zones()]);
        let profile = crate::relax_ops::PmProfile::new(xq.clone(), jr_target)
            .map_err(StarError::Model)?;
        let mut jrot_op = crate::relax_ops::RelaxAngularMomentum::new(
            profile, 1.0e-10, 1.0e-9, 1000.0, 1000, true,
        )
        .map_err(StarError::Model)?;
        let (ro_jrot, _) = relax::<Exact>(&relax_cfg, next, &mut jrot_op)?;
        push_deferred_notes(&mut notes, &ro_jrot.progress_lines);
        next = ro_jrot.final_state;
        let last = next.n_zones().saturating_sub(1);
        let j_post: f64 = next
            .j_rot
            .as_deref()
            .map(|jr| next.dm.iter().zip(jr.iter()).map(|(dm, j)| dm * j).sum())
            .unwrap_or(0.0);
        eprintln!(
            "star_cut_stage: relax_angular_momentum steps={} nz={} dt={:.3e} s log_Tc={:.6} log_rhoc={:.6} J_post={:.6e}",
            ro_jrot.steps,
            next.n_zones(),
            next.dt,
            next.ln_t[last] / std::f64::consts::LN_10,
            next.ln_rho[last] / std::f64::consts::LN_10,
            j_post,
        );
        &relax_cfg
    } else {
        comp_cfg.first_model_of_run = false;
        &comp_cfg
    };

    if cut.do_entropy {
        let s_all = entropy.ok_or_else(|| {
            StarError::Model(
                "do_relax_to_star_cut: missing EOS entropy profile".to_owned(),
            )
        })?;
        if s_all.len() != nz {
            return Err(StarError::Model(format!(
                "do_relax_to_star_cut: entropy len {} != nz {nz}",
                s_all.len()
            )));
        }
        next.age = 0.0;
        next.model_number = 0;
        let mut ent_op =
            RelaxEntropy::from_entropy(&xq, &s_all[k_remove..nz], cut)
                .map_err(StarError::Model)?;
        let (ro_ent, _) = relax::<Exact>(post_cfg, next, &mut ent_op)?;
        push_deferred_notes(&mut notes, &ro_ent.progress_lines);
        next = ro_ent.final_state;
        let last = next.n_zones().saturating_sub(1);
        eprintln!(
            "star_cut_stage: relax_entropy steps={} nz={} dt={:.3e} s age={:.3e} s log_Tc={:.6} log_rhoc={:.6}",
            ro_ent.steps,
            next.n_zones(),
            next.dt,
            next.age,
            next.ln_t[last] / std::f64::consts::LN_10,
            next.ln_rho[last] / std::f64::consts::LN_10,
        );
    }

    if had_vel {
        next.vel = Some(vec![0.0; next.n_zones()]);
    }
    next.age = saved_age;
    next.model_number = saved_model;
    next.dt = saved_dt;
    Ok((next, notes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor};

    fn state_with_xa(dm: Vec<f64>, xa: Vec<Vec<f64>>) -> State {
        let nz = dm.len();
        let mut x = SpeciesMajor::zeros(xa.len(), nz);
        for (j, col) in xa.iter().enumerate() {
            x.species_mut(j).copy_from_slice(col);
        }
        State {
            dm,
            ln_rho: vec![0.0; nz],
            ln_t: vec![0.0; nz],
            ln_r: vec![0.0; nz],
            lum: vec![0.0; nz],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0 * YEAR,
            model_number: 0,
            inner: InnerBoundary::default(),
            fields: Vec::new(),
        }
    }

    #[test]
    fn pm_profile_passes_through_nodes_is_monotone_and_clamps() {
        let xq = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let vals = vec![0.0, 0.1, 0.4, 0.9, 1.0];
        let p = PmProfile::new(xq.clone(), vals.clone()).expect("profile");
        for (&x, &y) in xq.iter().zip(vals.iter()) {
            assert!((p.eval(x) - y).abs() < 1.0e-14);
        }
        assert_eq!(p.eval(-0.5), 0.0);
        assert_eq!(p.eval(1.5), 1.0);
        let mid = p.eval(0.375);
        assert!((0.1..=0.4).contains(&mid), "mid={mid}");
    }

    #[test]
    fn remaining_xq_matches_remove_shells_formula() {
        let dm = vec![10.0, 20.0, 30.0, 40.0];
        let xq = remaining_cell_centered_xq(&dm, 1).expect("xq");
        assert_eq!(xq.len(), 3);
        let m_rem = 90.0_f64;
        assert!((xq[0] - 10.0 / m_rem).abs() < 1.0e-15);
        assert!((xq[1] - 35.0 / m_rem).abs() < 1.0e-15);
        assert!((xq[2] - 70.0 / m_rem).abs() < 1.0e-15);
    }

    #[test]
    fn relax_composition_lambda_clamping_and_stop() {
        let xq = vec![0.1, 0.3, 0.6, 0.9];
        let xa = vec![vec![0.7, 0.5, 0.2, 0.0], vec![0.3, 0.5, 0.8, 1.0]];
        let step_op =
            RelaxComposition::from_profiles(&xq, &xa, 5, -1.0).expect("op");
        assert!((step_op.lambda(1.0, 1) - 0.0).abs() < 1.0e-15);
        assert!((step_op.lambda(1.0, 3) - 0.5).abs() < 1.0e-15);
        assert!((step_op.lambda(1.0, 5) - 1.0).abs() < 1.0e-15);
        assert!(!step_op.finished(1.0, 4));
        assert!(step_op.finished(1.0, 5));

        let mut ts_op =
            RelaxComposition::from_profiles(&xq, &xa, 100, 10.0).expect("ts");
        assert!((ts_op.lambda(2.5, 1) - 0.25).abs() < 1.0e-15);
        assert!((ts_op.lambda(20.0, 1) - 1.0).abs() < 1.0e-15);
        ts_op.prev_dt_s = Some(5.0);
        assert!(!ts_op.finished(15.0, 2));
        ts_op.prev_dt_s = Some(12.0);
        assert!(ts_op.finished(15.0, 3));

        // Exact MESA relax.f90:459-464 check (dt in seconds!).
        let mesa_op = RelaxComposition::from_profiles(&xq, &xa, 100, 1.0e12)
            .expect("mesa");
        assert!(
            (mesa_op.lambda(0.037_869_1, 1) - 3.786_91e-14).abs() < 1.0e-28
        );

        let mut st =
            state_with_xa(vec![1.0; 4], vec![vec![0.0; 4], vec![1.0; 4]]);
        let err = ts_op.adjust_state(&mut st, 10.0, 1).expect("adjust");
        assert!(err < 0.2);
        assert!(st.x.species(0).iter().all(|&v| v >= 0.0));

        // Retry recomputes lambda from the restored start composition rather
        // than stacking onto an already-adjusted state (`relax.f90:4066-4086`).
        let base =
            state_with_xa(vec![1.0; 4], vec![vec![0.0; 4], vec![1.0; 4]]);
        let mut try1 = base.clone();
        ts_op.adjust_try(&mut try1, 2.5, 1).expect("try1");
        let mut try2 = base;
        ts_op.adjust_try(&mut try2, 1.25, 1).expect("try2");
        assert!(
            (try2.x.get(0, 0) - 0.5 * try1.x.get(0, 0)).abs() < 1.0e-15,
            "try2 must use half of try1's lambda on the restored base state"
        );
    }

    #[test]
    fn relax_entropy_extra_heat_and_stop_match_mesa() {
        let cut = StarCutControls {
            timescale_for_relax_entropy: 1.0e-5,
            max_dt_for_relax_entropy: 1.0e-6,
            num_timescales_for_relax_entropy: 50.0,
            max_steps_to_relax_entropy: 100,
            ..StarCutControls::default()
        };
        let xq = vec![0.1, 0.3, 0.6, 0.9];
        let s_targ = vec![2.0, 2.0, 2.0, 2.0];
        let op = RelaxEntropy::from_entropy(&xq, &s_targ, &cut).expect("op");
        let q = op.heat.extra_heat(0.5, 1.0, 1.0e14);
        let expected = 0.5 * 1.0e14 / (1.0e-5 * YEAR);
        assert!((q - expected).abs() / expected < 1.0e-14);
        assert!(!op.finished(4.9e-4 * YEAR, 10));
        assert!(op.finished(5.0e-4 * YEAR, 10));
        assert!(op.finished(0.0, 100));
    }

    #[test]
    fn clear_face_caches_detaches_old_maps_even_at_same_nz() {
        let mut cfg = crate::StarConfig::new("basic.net", 0.02, 1.0);
        let old_mixed = crate::remesh::MixedFaces::default();
        old_mixed
            .0
            .lock()
            .expect("lock")
            .extend([true, false, true, false]);
        let old_mesa = crate::remesh::MesaFaces::default();
        old_mesa.0.lock().expect("lock").extend([
            [true, false],
            [false, true],
            [true, true],
        ]);
        cfg.mixed_faces = Some(old_mixed.clone());
        cfg.mesa_faces = Some(old_mesa.clone());

        let mut next = cfg.clone();
        next.clear_face_caches();
        assert!(next.mixed_faces.is_none());
        assert!(next.mesa_faces.is_none());
        // Original handle is untouched, and a fresh run allocates independent
        // empty buffers even if the replacement star has the exact same nz=3.
        assert_eq!(old_mixed.0.lock().expect("lock").len(), 4);
        assert_eq!(old_mesa.0.lock().expect("lock").len(), 3);
        let fresh_mixed = crate::remesh::MixedFaces::default();
        let fresh_mesa = crate::remesh::MesaFaces::default();
        assert!(fresh_mixed.0.lock().expect("lock").is_empty());
        assert!(fresh_mesa.0.lock().expect("lock").is_empty());
    }

    #[test]
    fn settle_mesh_stops_after_four_unchanged_steps_and_resets_state() {
        let mut op = SettleMesh::new();
        assert!(!op.observe(3788));
        assert!(!op.observe(1909));
        assert!(!op.observe(501));
        assert!(!op.observe(501)); // 1 unchanged
        assert!(!op.observe(501)); // 2 unchanged
        assert!(!op.observe(501)); // 3 unchanged
        assert!(op.observe(501)); // 4 unchanged -> finished
        assert!(!op.hit_cap);
        assert_eq!(op.reason(), "stable_1pct");

        // < 1% oscillation settles after 4 steps; >= 1% resets the streak.
        let mut op_pct = SettleMesh::new();
        assert!(!op_pct.observe(500));
        assert!(!op_pct.observe(504)); // 0.8% -> 1
        assert!(!op_pct.observe(500)); // 0.79% -> 2
        assert!(!op_pct.observe(506)); // 1.2% >= 1% -> reset to 0
        assert!(!op_pct.observe(505)); // 0.2% -> 1
        assert!(!op_pct.observe(506)); // 0.2% -> 2
        assert!(!op_pct.observe(505)); // 0.2% -> 3
        assert!(op_pct.observe(506)); // 0.2% -> 4 -> finished
        assert!(!op_pct.hit_cap);
        assert_eq!(op_pct.reason(), "stable_1pct");

        // Persistent >= 1% changes finish gracefully at step 30 (no error).
        let mut op_cap = SettleMesh::new();
        for i in 0..29 {
            let nz = if i % 2 == 0 { 500 } else { 520 };
            assert!(!op_cap.observe(nz), "stopped early at step {}", i + 1);
        }
        assert!(op_cap.observe(520)); // step 30 -> graceful finish
        assert!(op_cap.hit_cap);
        assert_eq!(op_cap.reason(), "step_cap_30");

        let mut st =
            state_with_xa(vec![1.0; 4], vec![vec![0.7; 4], vec![0.3; 4]]);
        st.age = 1.0e10;
        st.model_number = 10;
        st.dt = 1.0e3 * YEAR;
        reset_state_after_settle(&mut st, 0.031_557_6);
        assert_eq!(st.age, 0.0);
        assert_eq!(st.model_number, 0);
        assert!((st.dt - 0.031_557_6).abs() < 1.0e-15);

        // Non-positive saved_dt leaves dt untouched.
        st.dt = 42.0;
        reset_state_after_settle(&mut st, 0.0);
        assert_eq!(st.dt, 42.0);
    }

    #[test]
    fn relax_composition_validates_target_rows_and_normalizes_adjust_state() {
        let xq = vec![0.1, 0.5, 0.9];
        // |sum - 1| = 0.1 > 1e-2 refused naming source and row index.
        let bad_sum = vec![vec![0.7, 0.5, 0.2], vec![0.3, 0.4, 0.8]];
        let err = RelaxComposition::from_profiles(&xq, &bad_sum, 5, -1.0)
            .unwrap_err();
        assert!(
            err.contains("RelaxComposition profile") && err.contains("row 1"),
            "unexpected err: {err}"
        );

        // sum(|X|) = 11.0 > 10.0 refused.
        let bad_abs = vec![vec![0.7, 6.0, 0.2], vec![0.3, -5.0, 0.8]];
        let err_abs = RelaxComposition::from_profiles(&xq, &bad_abs, 5, -1.0)
            .unwrap_err();
        assert!(
            err_abs.contains("RelaxComposition profile")
                && err_abs.contains("row 1")
                && err_abs.contains("sum(|X|)"),
            "unexpected err: {err_abs}"
        );

        // Small error 3e-3 normalized and recorded; adjust_state stays on simplex.
        let ok = vec![vec![0.7, 0.602, 0.2], vec![0.3, 0.401, 0.8]];
        let op = RelaxComposition::from_profiles(&xq, &ok, 5, 0.0)
            .expect("within 1e-2");
        let max_err = op.max_norm_err.expect("recorded");
        assert!((max_err - 3.0e-3).abs() <= 1.0e-14, "max_err={max_err:e}");

        // 1e-16 off from 1.0 is accepted and normalized.
        let tiny = vec![
            vec![0.7, 0.6, 0.2],
            vec![0.3, 0.4 + 2.220_446_049_250_313e-16, 0.8],
        ];
        let op_tiny = RelaxComposition::from_profiles(&xq, &tiny, 5, 0.0)
            .expect("1e-16 accepted");
        assert!(op_tiny.max_norm_err.is_some_and(|e| e > 0.0 && e < 1.0e-14));

        // Non-positive cell sum in adjust_state returns Err naming cell index.
        let op_zero = RelaxComposition::from_profiles(&xq, &ok, 5, 1.0)
            .expect("within 1e-2");
        let mut st_zero =
            state_with_xa(vec![1.0; 2], vec![vec![0.5, 0.0], vec![0.5, 0.0]]);
        let err_zero = op_zero.adjust_state(&mut st_zero, 0.0, 1).unwrap_err();
        assert!(
            err_zero.contains("cell 1"),
            "expected cell index in err: {err_zero}"
        );

        let mut st =
            state_with_xa(vec![1.0; 4], vec![vec![0.5; 4], vec![0.5; 4]]);
        let _ = op.adjust_state(&mut st, 1.0, 1).expect("adjust");
        for k in 0..4 {
            let s = st.x.get(0, k) + st.x.get(1, k);
            assert!(
                st.x.get(0, k) >= 0.0 && st.x.get(1, k) >= 0.0,
                "cell {k} negative"
            );
            assert!((s - 1.0).abs() <= 1.0e-14, "cell {k} sum={s}");
        }
    }
}
