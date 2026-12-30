// SPDX-License-Identifier: GPL-3.0-or-later
//! Profile-target relax routines from MESA `26.4.1`:
//! - [`PmProfile`]: piecewise-monotone cubic interpolation (`interp_pm`,
//!   `interp_1d/private/interp_1d_pm.f90`), reusing
//!   [`crate::conv_speed::pm_slopes`].
//! - [`RelaxComposition`]: `do_relax_composition` (`star/private/relax.f90:316-550`),
//!   relaxing toward a spatially varying composition profile `xa(species, xq)`.
//! - [`RelaxEntropy`]: `do_relax_entropy` (`star/private/relax.f90:694-960`),
//!   injecting `extra_heat(k) = (1 - S/S_target) * E / (timescale_yr * YEAR)`.
//! - [`run_relax_to_star_cut`]: `do_relax_to_star_cut`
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
        if xa.is_empty() {
            return Err("RelaxComposition: empty species list".to_owned());
        }
        if !timescale_s.is_finite() {
            return Err(format!(
                "RelaxComposition: non-finite timescale_s={timescale_s}"
            ));
        }
        let mut profiles = Vec::with_capacity(xa.len());
        for (j, col) in xa.iter().enumerate() {
            profiles.push(
                PmProfile::new(xq.to_vec(), col.clone())
                    .map_err(|e| format!("species {j}: {e}"))?,
            );
        }
        Ok(Self {
            num_steps,
            timescale_s,
            profiles,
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
        Self::from_profiles(&xq, &xa, num_steps, timescale_s)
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
        for (j, prof) in self.profiles.iter().enumerate() {
            let col = state.x.species_mut(j);
            for (k, &xk) in xq.iter().enumerate() {
                let target = prof.eval(xk).max(0.0);
                col[k] = (1.0 - lam) * col[k] + lam * target;
                err_sum += (col[k] - target).abs();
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
            self.prev_dt_s.is_some_and(|old| {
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

    fn adjust_start(&mut self, state: &mut State) -> Result<(), String> {
        let _ = self.adjust_state(state, state.dt, 1)?;
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let dt_s = view.state.dt;
        if self.finished(dt_s, view.state.model_number) {
            return Ok(RelaxAction::Finished);
        }
        self.prev_dt_s = Some(dt_s);
        let mut next = view.state.clone();
        let _ =
            self.adjust_state(&mut next, dt_s, view.state.model_number + 1)?;
        edit.state = Some(next);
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

/// Executes MESA's `do_relax_to_star_cut`
/// (`star/private/remove_shells.f90:1156-1404`), keeping cells
/// `k_remove..nz` as the target interior profile.
///
/// # Errors
/// Returns an error if `state.inner.r != 0.0`, `do_jrot` is requested with
/// rotation active, `zams_catalog_path` is unset, `entropy` is missing when
/// `do_entropy` is set, ZAMS loading fails, or either nested relax fails.
pub fn run_relax_to_star_cut(
    cfg: &StarConfig,
    state: &State,
    species: &Species,
    k_remove: usize,
    entropy: Option<&[f64]>,
    cut: &StarCutControls,
) -> Result<State, StarError> {
    if state.inner.r != 0.0 {
        return Err(StarError::Model(
            "do_relax_to_star_cut requires R_center == 0".to_owned(),
        ));
    }
    if cut.do_jrot && state.j_rot.is_some() {
        return Err(StarError::Model(
            "do_relax_to_star_cut with remove_surface_do_jrot = .true. \
             and active rotation is not ported"
                .to_owned(),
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
    work.j_rot = None;

    let mut comp_op = RelaxComposition::from_state_cut(
        state,
        k_remove,
        cut.num_steps_to_relax_composition,
        cut.timescale_for_relax_composition,
    )
    .map_err(StarError::Model)?;
    let mut relax_cfg = cfg.clone();
    relax_cfg.first_model_of_run = false;
    relax_cfg.entropy_relax_heat = None;
    relax_cfg.star_cut = None;
    if cut.turn_off_energy_sources_and_sinks {
        relax_cfg.eps_nuc_factor = 0.0;
        relax_cfg.structure_eps_nuc_factor = 0.0;
        relax_cfg.non_nuc_neu_factor = 0.0;
    }
    let (ro_comp, _) = relax::<Exact>(&relax_cfg, work, &mut comp_op)?;
    let mut next = ro_comp.final_state;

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
        let mut ent_op =
            RelaxEntropy::from_entropy(&xq, &s_all[k_remove..nz], cut)
                .map_err(StarError::Model)?;
        let (ro_ent, _) = relax::<Exact>(&relax_cfg, next, &mut ent_op)?;
        next = ro_ent.final_state;
    }

    if had_vel {
        next.vel = Some(vec![0.0; next.n_zones()]);
    }
    next.age = saved_age;
    next.model_number = saved_model;
    next.dt = saved_dt;
    Ok(next)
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
}
