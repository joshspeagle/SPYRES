// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` structural relaxation routines and hook families
//! (`star/private/relax.f90`).
//!
//! Covers the 12 previously unmapped `relax_*` families (48 routines total):
//! - `do_relax_to_limit` (`star/private/relax.f90:68-123`)
//! - `do_relax_to_xaccrete` (`star/private/relax.f90:550-692`)
//! - `do_relax_opacity_factor` (`star/private/relax.f90:1505-1616`)
//! - `do_relax_Tsurf_factor` (`star/private/relax.f90:1619-1740`)
//! - `do_relax_mass_change` (`star/private/relax.f90:1876-1996`)
//! - `do_relax_R_center` (`star/private/relax.f90:2490-2613`)
//! - `do_relax_v_center` (`star/private/relax.f90:2639-2754`)
//! - `do_relax_L_center` (`star/private/relax.f90:2757-2868`)
//! - `do_relax_dxdt_nuc_factor` (`star/private/relax.f90:2891-2992`)
//! - `do_relax_eps_nuc_factor` (`star/private/relax.f90:2995-3096`)
//! - `do_relax_opacity_max` (`star/private/relax.f90:3099-3208`)
//! - `do_relax_max_surf_dq` (`star/private/relax.f90:3211-3320`)

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{FOUR_THIRDS_PI, ONE_THIRD, SECYER};
use spyres_math::{exp10, log, safe_log10};

use crate::controls::StarError;
use crate::evolve::termination::{do_check_limits, LimitCheckOutcome};
use crate::init::relax_driver::{
    do_internal_evolve, setup_before_relax, turn_off_winds, RelaxHookResult,
    RelaxHooks, RELAX_FINISHED_OKAY,
};
use crate::inlist::runner::StarExtras;
use crate::mesh::accretion_xa::get_xa_for_accretion;
use crate::state::model::StarModel;

/// Unwired surface temperature factor state (`s% Tsurf_factor` and
/// `s% force_Tsurf_factor`, `star_data/public/star_data_step_input.inc`), kept
/// local to `init/` until wired into [`crate::controls::StarControls`] in
/// PR-b.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxTsurfState {
    /// Current surface temperature scale factor (`s% Tsurf_factor`).
    pub tsurf_factor: f64,
    /// Forced surface temperature scale factor saved at end of relax
    /// (`s% force_Tsurf_factor`).
    pub force_tsurf_factor: f64,
}

impl Default for RelaxTsurfState {
    fn default() -> Self {
        Self {
            tsurf_factor: 1.0,
            force_tsurf_factor: 0.0,
        }
    }
}

fn turn_off_winds_and_clear_max_model(model: &mut StarModel) {
    turn_off_winds(model);
    model.controls.max_model_number = None;
}

fn prepare_multiplier_before_evolve(model: &mut StarModel) {
    model.controls.max_model_number = None;
    model.dt_next = SECYER * 1.0e-3;
    turn_off_winds(model);
}

fn check_multiplier_inputs(
    new_value: f64,
    per_step_multiplier: f64,
    location: &str,
) -> Result<(), StarError> {
    if new_value <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_value {new_value} ({location})"
        )));
    }
    if per_step_multiplier <= 0.0 || per_step_multiplier == 1.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid per_step_multiplier {per_step_multiplier} ({location})"
        )));
    }
    Ok(())
}

fn advance_multiplier_step(
    field: &mut f64,
    new_value: f64,
    per_step_multiplier: f64,
) -> bool {
    *field *= per_step_multiplier;
    if (per_step_multiplier < 1.0 && *field < new_value)
        || (per_step_multiplier > 1.0 && *field > new_value)
    {
        *field = new_value;
        true
    } else {
        false
    }
}

fn step_towards_target(
    current: f64,
    target: f64,
    step: f64,
    use_log10: bool,
) -> f64 {
    if target < current {
        let next = if use_log10 {
            exp10(safe_log10(current) - step)
        } else {
            current - step
        };
        if next < target {
            target
        } else {
            next
        }
    } else {
        let next = if use_log10 {
            exp10(safe_log10(current) + step)
        } else {
            current + step
        };
        if next > target {
            target
        } else {
            next
        }
    }
}

fn finished() -> RelaxHookResult {
    RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY))
}

// ===========================================================================
// 1. do_relax_to_limit (star/private/relax.f90:68-123)
// ===========================================================================

/// Hook state for `do_relax_to_limit` (`star/private/relax.f90:94-123`).
#[derive(Debug, Default, Clone, Copy)]
pub struct RelaxToLimit;

impl RelaxToLimit {
    /// Evaluates [`do_check_limits`] verbatim for `relax_to_limit_check_model`
    /// (`star/private/relax.f90:111-123`), preserving `KeepGoing`, `Redo`,
    /// `Retry`, and `Terminate`.
    ///
    /// # Errors
    /// Propagates errors from [`do_check_limits`].
    pub fn check_model_outcome(
        &self,
        model: &mut StarModel,
    ) -> Result<LimitCheckOutcome, StarError> {
        do_check_limits(model, None, false)
    }
}

impl RelaxHooks for RelaxToLimit {
    /// `before_relax_to_limit` (`star/private/relax.f90:94-101`): no-op setup.
    fn before_evolve(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// `relax_to_limit_adjust_model` (`star/private/relax.f90:103-109`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_to_limit_check_model` (`star/private/relax.f90:111-123`): runs
    /// `do_check_limits` and converts `Terminate` into `RELAX_FINISHED_OKAY`.
    ///
    /// Note (`#169`): `RelaxHookResult` does not yet expose `Redo` or `Retry`
    /// in PR-a1, so those [`LimitCheckOutcome`] variants return an explicit
    /// error until PR-b wires them into `relax_driver`; callers needing all four
    /// outcomes directly can invoke [`Self::check_model_outcome`].
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        match self.check_model_outcome(model)? {
            LimitCheckOutcome::KeepGoing => Ok(RelaxHookResult::KeepGoing),
            LimitCheckOutcome::Terminate { .. } => Ok(finished()),
            LimitCheckOutcome::Redo { dt_new, reason } => {
                Err(StarError::InvalidInput(format!(
                    "relax_to_limit_check_model returned Redo(dt_new={dt_new}, \
                     reason={reason}), which requires PR-b RelaxHookResult::Redo \
                     wiring (#169)"
                )))
            }
            LimitCheckOutcome::Retry { reason } => {
                Err(StarError::InvalidInput(format!(
                    "relax_to_limit_check_model returned Retry(reason={reason}), \
                     which requires PR-b RelaxHookResult::Retry wiring (#169)"
                )))
            }
        }
    }
}

/// Evolves `model` using normal stopping limits via `do_internal_evolve`
/// (`do_relax_to_limit`, `star/private/relax.f90:68-91`).
///
/// # Errors
/// Propagates any error from `do_internal_evolve` or `check_model`.
pub fn do_relax_to_limit(
    model: &mut StarModel,
    restore_at_end: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let mut hooks = RelaxToLimit;
    do_internal_evolve(model, &mut hooks, restore_at_end, extras)
}

// ===========================================================================
// 2. do_relax_to_xaccrete (star/private/relax.f90:550-692)
// ===========================================================================

/// Hook state for `do_relax_to_xaccrete` (`star/private/relax.f90:628-692`).
#[derive(Debug, Clone)]
pub struct RelaxToXaccrete {
    /// `ipar(1)`: `model.model_number` at start of relax.
    pub starting_model_number: isize,
    /// `ipar(2)`: requested number of steps to convert composition.
    pub num_steps_to_use: i32,
    /// `rpar(1..=species)`: target accretion mass fractions from
    /// `get_xa_for_accretion`.
    pub xa: Vec<f64>,
}

impl RelaxHooks for RelaxToXaccrete {
    /// `before_evolve_relax_to_xaccrete` (`star/private/relax.f90:628-636`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        Ok(())
    }

    /// `relax_to_xaccrete_adjust_model` (`star/private/relax.f90:638-644`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_to_xaccrete_check_model` (`star/private/relax.f90:646-692`):
    /// blends `model.xa` quadratically in step fraction towards `self.xa` via
    /// `(1 - frac) * xa(j, k) + frac * xa_accrete(j)` with `frac = ((step)/N)^2`.
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let species = model.species;
        if self.xa.len() != species {
            return Err(StarError::InvalidInput(format!(
                "bad lrpar ({}) != species ({species}) for \
                 relax_to_xaccrete_check_model (star/private/relax.f90:669-672)",
                self.xa.len()
            )));
        }
        let needed_xa = model.nz.checked_mul(species).ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "nz * species overflow in relax_to_xaccrete_check_model (#169)",
            ))
        })?;
        if model.xa.len() < needed_xa {
            return Err(StarError::InvalidInput(format!(
                "model.xa length {} < nz * species ({needed_xa}) (#169)",
                model.xa.len()
            )));
        }
        let step_num =
            (model.model_number as isize) - self.starting_model_number;
        let mut frac = (step_num as f64) / f64::from(self.num_steps_to_use);
        frac = frac * frac;

        for k in 0..model.nz {
            let row = k * species;
            for j in 0..species {
                model.xa[row + j] =
                    (1.0 - frac) * model.xa[row + j] + frac * self.xa[j];
            }
        }

        if step_num >= self.num_steps_to_use as isize {
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Incrementally mixes `model.xa` toward current accretion composition over
/// `num_steps_to_use` steps (`do_relax_to_xaccrete`,
/// `star/private/relax.f90:550-625`).
///
/// Preserves the upstream `star/private/relax.f90:606-607, 619` behavior where
/// local `do_element_diffusion = false` shadows `s% do_element_diffusion`
/// before restoring `s% do_element_diffusion = false` after the relax loop.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `num_steps_to_use <= 0` or propagates
/// errors from `get_xa_for_accretion` or `do_internal_evolve`.
pub fn do_relax_to_xaccrete(
    model: &mut StarModel,
    num_steps_to_use: i32,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let starting_model_number = model.model_number as isize;
    if num_steps_to_use <= 0 {
        return Err(StarError::InvalidInput(format!(
            "invalid num_steps_to_use {num_steps_to_use} to relax_to_xaccrete \
             (star/private/relax.f90:578-582)"
        )));
    }
    let xa = get_xa_for_accretion(model)?;

    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = usize::try_from(num_steps_to_use)
        .ok()
        .and_then(|n| n.checked_add(1));

    let dxdt_nuc_factor = model.controls.dxdt_nuc_factor;
    model.controls.dxdt_nuc_factor = 0.0;
    let mix_factor = model.controls.mix_factor;
    model.controls.mix_factor = 0.0;
    // Upstream quirk (`relax.f90:606-607, 619`): local boolean is set `.false.`
    // instead of saving `s% do_element_diffusion`, disabling diffusion at exit.
    let mut do_element_diffusion = model.controls.do_element_diffusion;
    let _ = do_element_diffusion;
    do_element_diffusion = false;
    let starting_dt_next = model.dt_next;

    let mut hooks = RelaxToXaccrete {
        starting_model_number,
        num_steps_to_use,
        xa,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    model.controls.max_model_number = max_model_number;
    model.dt_next = starting_dt_next;
    model.controls.dxdt_nuc_factor = dxdt_nuc_factor;
    model.controls.mix_factor = mix_factor;
    model.controls.do_element_diffusion = do_element_diffusion;
    res
}

// ===========================================================================
// 3. do_relax_opacity_factor (star/private/relax.f90:1505-1616)
// ===========================================================================

/// Hook state for `do_relax_opacity_factor` (`star/private/relax.f90:1553-1616`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxOpacityFactor {
    /// `rpar(1)`: target opacity factor.
    pub new_opacity_factor: f64,
    /// `rpar(2)`: maximum linear step per model.
    pub dopacity_factor: f64,
}

impl RelaxHooks for RelaxOpacityFactor {
    /// `before_evolve_relax_opacity_factor`
    /// (`star/private/relax.f90:1553-1562`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds_and_clear_max_model(model);
        Ok(())
    }

    /// `relax_opacity_factor_adjust_model`
    /// (`star/private/relax.f90:1564-1570`): returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_opacity_factor_check_model`
    /// (`star/private/relax.f90:1572-1616`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let current = model.controls.opacity_factor;
        if (current - self.new_opacity_factor).abs() < 1.0e-15 {
            model.controls.opacity_factor = self.new_opacity_factor;
            return Ok(finished());
        }
        let next = step_towards_target(
            current,
            self.new_opacity_factor,
            self.dopacity_factor,
            false,
        );
        model.controls.opacity_factor = next;
        model.controls.ts_stop.max_timestep = SECYER * (model.dt / SECYER);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `model.controls.opacity_factor` linearly toward
/// `new_opacity_factor` by at most `dopacity_factor` per step
/// (`do_relax_opacity_factor`, `star/private/relax.f90:1505-1550`).
///
/// Updates `force_opacity_factor` (`star/private/relax.f90:1548`) when
/// `do_internal_evolve` succeeds.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_opacity_factor <= 0` or
/// propagates errors from `do_internal_evolve`.
pub fn do_relax_opacity_factor(
    model: &mut StarModel,
    force_opacity_factor: &mut f64,
    new_opacity_factor: f64,
    dopacity_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_opacity_factor <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_opacity_factor {new_opacity_factor} \
             (star/private/relax.f90:1521-1525)"
        )));
    }
    if (new_opacity_factor - model.controls.opacity_factor).abs() <= 1.0e-6 {
        model.controls.opacity_factor = new_opacity_factor;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxOpacityFactor {
        new_opacity_factor,
        dopacity_factor,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    if res.is_ok() {
        *force_opacity_factor = model.controls.opacity_factor;
    }
    res
}

// ===========================================================================
// 4. do_relax_Tsurf_factor (star/private/relax.f90:1619-1740)
// ===========================================================================

/// Hook state for `do_relax_Tsurf_factor` (`star/private/relax.f90:1680-1740`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxTsurfFactor {
    /// Current `s% Tsurf_factor` value updated across steps.
    pub tsurf_factor: f64,
    /// `rpar(1)`: target surface temperature factor.
    pub new_tsurf_factor: f64,
    /// `rpar(2)`: maximum $\log_{10}$ change per step.
    pub dlogtsurf_factor: f64,
}

impl RelaxHooks for RelaxTsurfFactor {
    /// `before_evolve_relax_Tsurf_factor`
    /// (`star/private/relax.f90:1680-1689`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds_and_clear_max_model(model);
        Ok(())
    }

    /// `relax_Tsurf_factor_adjust_model`
    /// (`star/private/relax.f90:1691-1697`): returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_Tsurf_factor_check_model` (`star/private/relax.f90:1699-1740`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let current = self.tsurf_factor;
        if (current - self.new_tsurf_factor).abs() < 1.0e-15 {
            self.tsurf_factor = self.new_tsurf_factor;
            return Ok(finished());
        }
        let next = step_towards_target(
            current,
            self.new_tsurf_factor,
            self.dlogtsurf_factor,
            true,
        );
        self.tsurf_factor = next;
        model.controls.ts_stop.max_timestep = SECYER * (model.dt / SECYER);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `state.tsurf_factor` in $\log_{10}$ space toward `new_tsurf_factor`
/// (`do_relax_Tsurf_factor`, `star/private/relax.f90:1619-1677`).
///
/// Matches upstream `relax.f90:1669-1673`: after a successful run, sets
/// `force_tsurf_factor = 0.0` when `new_tsurf_factor == 1.0` and
/// `state.tsurf_factor` otherwise. Where upstream `relax.f90:1666` invokes
/// `mesa_error` on failure, this Rust port returns `Err(...)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_tsurf_factor <= 0` or
/// propagates errors from `do_internal_evolve`.
pub fn do_relax_tsurf_factor(
    model: &mut StarModel,
    state: &mut RelaxTsurfState,
    new_tsurf_factor: f64,
    dlogtsurf_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_tsurf_factor <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_Tsurf_factor {new_tsurf_factor} \
             (star/private/relax.f90:1635-1639)"
        )));
    }
    if (new_tsurf_factor - state.tsurf_factor).abs() <= 1.0e-6 {
        state.tsurf_factor = new_tsurf_factor;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxTsurfFactor {
        tsurf_factor: state.tsurf_factor,
        new_tsurf_factor,
        dlogtsurf_factor,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    state.tsurf_factor = hooks.tsurf_factor;
    model.controls.max_model_number = max_model_number;
    res?;
    if new_tsurf_factor == 1.0 {
        state.force_tsurf_factor = 0.0;
    } else {
        state.force_tsurf_factor = state.tsurf_factor;
    }
    Ok(())
}

// ===========================================================================
// 5. do_relax_mass_change (star/private/relax.f90:1876-1996)
// ===========================================================================

/// Hook state for `do_relax_mass_change` (`star/private/relax.f90:1932-1996`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxMassChange {
    /// `ipar(1)`: reference model number incremented while `dt < max_yr*secyer`.
    pub adjust_model: isize,
    /// `ipar(2)`: requested `min_steps`.
    pub max_num_steps: i32,
    /// `rpar(1)`: starting `mass_change` in $M_\odot\,\mathrm{yr}^{-1}$.
    pub init_mass_change: f64,
    /// `rpar(2)`: target `mass_change` in $M_\odot\,\mathrm{yr}^{-1}$.
    pub final_mass_change: f64,
}

impl RelaxHooks for RelaxMassChange {
    /// `before_evolve_relax_mass_change` (`star/private/relax.f90:1932-1941`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds_and_clear_max_model(model);
        Ok(())
    }

    /// `relax_mass_change_adjust_model` (`star/private/relax.f90:1943-1949`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_mass_change_check_model` (`star/private/relax.f90:1951-1996`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let num_steps = (model.model_number as isize) - self.adjust_model;
        let frac = (num_steps as f64) / f64::from(self.max_num_steps);
        if model.dt < model.controls.max_years_for_timestep * SECYER {
            self.adjust_model += 1;
            return Ok(RelaxHookResult::KeepGoing);
        }
        if frac >= 1.0 {
            model.controls.mass_change = self.final_mass_change;
            return Ok(finished());
        }
        model.controls.mass_change = frac * self.final_mass_change
            + (1.0 - frac) * self.init_mass_change;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Ramps `model.controls.mass_change` linearly from `initial_mass_change` to
/// `final_mass_change` over at least `min_steps` full timesteps
/// (`do_relax_mass_change`, `star/private/relax.f90:1876-1929`).
///
/// # Errors
/// Propagates any error returned by `do_internal_evolve`.
pub fn do_relax_mass_change(
    model: &mut StarModel,
    min_steps: i32,
    initial_mass_change: f64,
    final_mass_change: f64,
    relax_mass_change_max_yrs_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if (initial_mass_change - final_mass_change).abs() < 1.0e-10 {
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_years_for_timestep = relax_mass_change_max_yrs_dt;

    let mut hooks = RelaxMassChange {
        adjust_model: model.model_number as isize,
        max_num_steps: min_steps,
        init_mass_change: initial_mass_change,
        final_mass_change,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    if res.is_ok() {
        model.controls.mass_change = final_mass_change;
    }
    res
}

// ===========================================================================
// 6. do_relax_R_center (star/private/relax.f90:2490-2613)
// ===========================================================================

fn apply_relax_r_center_local(
    model: &mut StarModel,
    new_rcenter: f64,
) -> Result<(), StarError> {
    // Matches `do1_relax_R_center` (`star/private/relax.f90:2616-2637`).
    model.r_center = new_rcenter;
    let mut rp13 = model.r_center * model.r_center * model.r_center;
    for k in (0..model.nz).rev() {
        let dr3 = model.dm[k] / (model.rho[k] * FOUR_THIRDS_PI);
        model.ln_r[k] = log(rp13 + dr3) * ONE_THIRD;
        model.store_cell_lnr_in_xh(k)?;
        rp13 += dr3;
    }
    Ok(())
}

/// Hook state for `do_relax_R_center` (`star/private/relax.f90:2541-2613`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxRCenter {
    /// `rpar(1)`: target inner boundary radius in cm.
    pub new_r_center: f64,
    /// `rpar(2)`: maximum $\log_{10}$ radius step per model.
    pub dlgr_per_step: f64,
    /// `rpar(3)`: timestep in seconds during relaxation.
    pub relax_r_center_dt: f64,
}

impl RelaxHooks for RelaxRCenter {
    /// `before_evolve_relax_R_center` (`star/private/relax.f90:2541-2551`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_r_center_dt;
        Ok(())
    }

    /// `relax_R_center_adjust_model` (`star/private/relax.f90:2553-2559`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_R_center_check_model` (`star/private/relax.f90:2561-2613`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if (model.r_center - self.new_r_center).abs() < 1.0e-15 {
            apply_relax_r_center_local(model, self.new_r_center)?;
            return Ok(finished());
        }
        if model.dt < self.relax_r_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        let next = if self.new_r_center < model.r_center {
            let n = exp10(safe_log10(model.r_center) - self.dlgr_per_step);
            if n < self.new_r_center {
                self.new_r_center
            } else {
                n
            }
        } else if model.r_center < 1.0 {
            1.0
        } else {
            let n = exp10(safe_log10(model.r_center) + self.dlgr_per_step);
            if n > self.new_r_center {
                self.new_r_center
            } else {
                n
            }
        };
        apply_relax_r_center_local(model, next)?;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes inner boundary radius `model.r_center` (cm) toward `new_r_center`
/// (`do_relax_R_center`, `star/private/relax.f90:2490-2538`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_r_center < 0` or propagates
/// errors from `do_internal_evolve` and radius updates.
pub fn do_relax_r_center(
    model: &mut StarModel,
    new_r_center: f64,
    dlgr_per_step: f64,
    relax_r_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_r_center < 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_R_center {new_r_center} \
             (star/private/relax.f90:2506-2510)"
        )));
    }
    if (new_r_center - model.r_center).abs() <= 1.0e-6 {
        model.r_center = new_r_center;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_model_number = None;
    model.controls.max_years_for_timestep = relax_r_center_dt / SECYER;
    let mut hooks = RelaxRCenter {
        new_r_center,
        dlgr_per_step,
        relax_r_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

// ===========================================================================
// 7. do_relax_v_center (star/private/relax.f90:2639-2754)
// ===========================================================================

/// Hook state for `do_relax_v_center` (`star/private/relax.f90:2691-2754`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxVCenter {
    /// `rpar(1)`: target inner boundary velocity in $\mathrm{cm}\,\mathrm{s}^{-1}$.
    pub new_v_center: f64,
    /// `rpar(2)`: maximum linear velocity change per step.
    pub dv_per_step: f64,
    /// `rpar(3)`: timestep in seconds during relaxation.
    pub relax_v_center_dt: f64,
}

impl RelaxHooks for RelaxVCenter {
    /// `before_evolve_relax_v_center` (`star/private/relax.f90:2691-2701`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_v_center_dt;
        Ok(())
    }

    /// `relax_v_center_adjust_model` (`star/private/relax.f90:2703-2709`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_v_center_check_model` (`star/private/relax.f90:2711-2754`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `star/make/relax.o:0x1f82,0x1f92`: `maxsd 1d-6, |v_center|` then
        // `maxsd |new_v_center|, ...`.
        let tol = 1.0e-6
            * f_max_mesa(
                f_max_mesa(model.v_center.abs(), 1.0e-6),
                self.new_v_center.abs(),
            );
        if (model.v_center - self.new_v_center).abs() < tol {
            model.v_center = self.new_v_center;
            return Ok(finished());
        }
        if model.dt < self.relax_v_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        let next = step_towards_target(
            model.v_center,
            self.new_v_center,
            self.dv_per_step,
            false,
        );
        model.v_center = next;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes inner boundary velocity `model.v_center` ($\mathrm{cm}\,\mathrm{s}^{-1}$)
/// linearly toward `new_v_center`
/// (`do_relax_v_center`, `star/private/relax.f90:2639-2688`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_v_center < 0` or propagates
/// errors from `do_internal_evolve`.
pub fn do_relax_v_center(
    model: &mut StarModel,
    new_v_center: f64,
    dv_per_step: f64,
    relax_v_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_v_center < 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_v_center {new_v_center} \
             (star/private/relax.f90:2655-2659)"
        )));
    }
    // `star/make/relax.o:0xd396,0xd39a`: `maxsd 1d-6, |v_center|` then
    // `maxsd |new_v_center|, ...`.
    let tol = 1.0e-6
        * f_max_mesa(
            f_max_mesa(model.v_center.abs(), 1.0e-6),
            new_v_center.abs(),
        );
    if (model.v_center - new_v_center).abs() < tol {
        model.v_center = new_v_center;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_model_number = None;
    model.controls.max_years_for_timestep = relax_v_center_dt / SECYER;
    let mut hooks = RelaxVCenter {
        new_v_center,
        dv_per_step,
        relax_v_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

// ===========================================================================
// 8. do_relax_L_center (star/private/relax.f90:2757-2868)
// ===========================================================================

fn apply_relax_l_center_local(
    model: &mut StarModel,
    new_lcenter: f64,
) -> Result<(), StarError> {
    // Matches `do1_relax_L_center` (`star/private/relax.f90:2871-2889`).
    let dl = new_lcenter - model.l_center;
    model.l_center = new_lcenter;
    for k in 0..model.nz {
        model.lum[k] += dl;
        model.store_cell_lum_in_xh(k)?;
    }
    Ok(())
}

/// Hook state for `do_relax_L_center` (`star/private/relax.f90:2804-2868`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxLCenter {
    /// `rpar(1)`: target inner boundary luminosity in $\mathrm{erg}\,\mathrm{s}^{-1}$.
    pub new_l_center: f64,
    /// `rpar(2)`: constant linear step `dlgL_per_step * (new_L_center - L_center)`.
    pub dl: f64,
    /// `rpar(3)`: timestep in seconds during relaxation.
    pub relax_l_center_dt: f64,
}

impl RelaxHooks for RelaxLCenter {
    /// `before_evolve_relax_L_center` (`star/private/relax.f90:2804-2814`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_l_center_dt;
        Ok(())
    }

    /// `relax_L_center_adjust_model` (`star/private/relax.f90:2816-2822`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_L_center_check_model` (`star/private/relax.f90:2824-2868`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if (self.new_l_center - model.l_center).abs() < self.dl.abs() {
            apply_relax_l_center_local(model, self.new_l_center)?;
            return Ok(finished());
        }
        if model.dt < self.relax_l_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        let next = model.l_center + self.dl;
        apply_relax_l_center_local(model, next)?;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes inner boundary luminosity `model.l_center`
/// ($\mathrm{erg}\,\mathrm{s}^{-1}$) linearly by
/// `dlgl_per_step * (new_l_center - model.l_center)` per step
/// (`do_relax_L_center`, `star/private/relax.f90:2757-2801`).
///
/// # Errors
/// Propagates errors from `do_internal_evolve` and luminosity updates.
pub fn do_relax_l_center(
    model: &mut StarModel,
    new_l_center: f64,
    dlgl_per_step: f64,
    relax_l_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // `star/make/relax.o:0xce8e,0xce9e`: `maxsd 1d0, |L_center|` then
    // `maxsd |new_L_center|, ...`.
    let tol = 1.0e-10
        * f_max_mesa(f_max_mesa(model.l_center.abs(), 1.0), new_l_center.abs());
    if (new_l_center - model.l_center).abs() <= tol {
        model.l_center = new_l_center;
        return Ok(());
    }
    let dl = dlgl_per_step * (new_l_center - model.l_center);
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_model_number = None;
    model.controls.max_years_for_timestep = relax_l_center_dt / SECYER;
    let mut hooks = RelaxLCenter {
        new_l_center,
        dl,
        relax_l_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

// ===========================================================================
// 9. do_relax_dxdt_nuc_factor (star/private/relax.f90:2891-2992)
// ===========================================================================

/// Hook state for `do_relax_dxdt_nuc_factor`
/// (`star/private/relax.f90:2942-2992`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxDxdtNucFactor {
    /// `rpar(1)`: target `dxdt_nuc_factor`.
    pub new_value: f64,
    /// `rpar(2)`: multiplicative factor applied each step.
    pub per_step_multiplier: f64,
}

impl RelaxHooks for RelaxDxdtNucFactor {
    /// `before_evolve_relax_dxdt_nuc_factor`
    /// (`star/private/relax.f90:2942-2952`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.controls.max_model_number = None;
        model.dt_next = SECYER * 1.0e-3;
        Ok(())
    }

    /// `relax_dxdt_nuc_factor_adjust_model`
    /// (`star/private/relax.f90:2954-2960`): returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_dxdt_nuc_factor_check_model`
    /// (`star/private/relax.f90:2962-2992`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if advance_multiplier_step(
            &mut model.controls.dxdt_nuc_factor,
            self.new_value,
            self.per_step_multiplier,
        ) {
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Multiplicatively relaxes `model.controls.dxdt_nuc_factor` toward
/// `new_value` (`do_relax_dxdt_nuc_factor`, `star/private/relax.f90:2891-2939`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_value <= 0`,
/// `per_step_multiplier <= 0`, or `per_step_multiplier == 1`, or propagates
/// errors from `do_internal_evolve`.
pub fn do_relax_dxdt_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    check_multiplier_inputs(
        new_value,
        per_step_multiplier,
        "star/private/relax.f90:2906-2915",
    )?;
    if (new_value - model.controls.dxdt_nuc_factor).abs() <= 1.0e-6 {
        model.controls.dxdt_nuc_factor = new_value;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxDxdtNucFactor {
        new_value,
        per_step_multiplier,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.dxdt_nuc_factor = new_value;
    res
}

// ===========================================================================
// 10. do_relax_eps_nuc_factor (star/private/relax.f90:2995-3096)
// ===========================================================================

/// Hook state for `do_relax_eps_nuc_factor`
/// (`star/private/relax.f90:3046-3096`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxEpsNucFactor {
    /// `rpar(1)`: target `eps_nuc_factor`.
    pub new_value: f64,
    /// `rpar(2)`: multiplicative factor applied each step.
    pub per_step_multiplier: f64,
}

impl RelaxHooks for RelaxEpsNucFactor {
    /// `before_evolve_relax_eps_nuc_factor`
    /// (`star/private/relax.f90:3046-3056`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.controls.max_model_number = None;
        model.dt_next = SECYER * 1.0e-3;
        Ok(())
    }

    /// `relax_eps_nuc_factor_adjust_model`
    /// (`star/private/relax.f90:3058-3064`): returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_eps_nuc_factor_check_model`
    /// (`star/private/relax.f90:3066-3096`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if advance_multiplier_step(
            &mut model.controls.eps_nuc_factor,
            self.new_value,
            self.per_step_multiplier,
        ) {
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Multiplicatively relaxes `model.controls.eps_nuc_factor` toward `new_value`
/// (`do_relax_eps_nuc_factor`, `star/private/relax.f90:2995-3043`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_value <= 0`,
/// `per_step_multiplier <= 0`, or `per_step_multiplier == 1`, or propagates
/// errors from `do_internal_evolve`.
pub fn do_relax_eps_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    check_multiplier_inputs(
        new_value,
        per_step_multiplier,
        "star/private/relax.f90:3010-3019",
    )?;
    if (new_value - model.controls.eps_nuc_factor).abs() <= 1.0e-6 {
        model.controls.eps_nuc_factor = new_value;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxEpsNucFactor {
        new_value,
        per_step_multiplier,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.eps_nuc_factor = new_value;
    res
}

// ===========================================================================
// 11. do_relax_opacity_max (star/private/relax.f90:3099-3208)
// ===========================================================================

/// Hook state for `do_relax_opacity_max` (`star/private/relax.f90:3157-3208`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxOpacityMax {
    /// Target `opacity_max` in $\mathrm{cm}^2\,\mathrm{g}^{-1}$.
    pub new_value: f64,
    /// `rpar(1)`: starts as `new_value`; overwritten with `model.dt` upon
    /// termination so `do_relax_opacity_max` preserves the relaxed timestep.
    pub rpar_1: f64,
    /// `rpar(2)`: multiplicative factor applied each step.
    pub per_step_multiplier: f64,
}

impl RelaxHooks for RelaxOpacityMax {
    /// `before_evolve_relax_opacity_max` (`star/private/relax.f90:3157-3167`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        prepare_multiplier_before_evolve(model);
        Ok(())
    }

    /// `relax_opacity_max_adjust_model` (`star/private/relax.f90:3169-3175`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_opacity_max_check_model` (`star/private/relax.f90:3177-3208`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if advance_multiplier_step(
            &mut model.controls.opacity_max,
            self.new_value,
            self.per_step_multiplier,
        ) {
            self.rpar_1 = model.dt;
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Multiplicatively relaxes `model.controls.opacity_max` toward `new_value`
/// and retains the relaxed timestep on `model.dt_next`
/// (`do_relax_opacity_max`, `star/private/relax.f90:3099-3154`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_value <= 0`,
/// `per_step_multiplier <= 0`, `per_step_multiplier == 1`, or
/// `model.controls.opacity_max <= 0`, or propagates errors from
/// `do_internal_evolve`.
pub fn do_relax_opacity_max(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    check_multiplier_inputs(
        new_value,
        per_step_multiplier,
        "star/private/relax.f90:3114-3123",
    )?;
    if model.controls.opacity_max <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid opacity_max {} (star/private/relax.f90:3126-3130)",
            model.controls.opacity_max
        )));
    }
    if (new_value - model.controls.opacity_max).abs() <= 1.0e-6 {
        model.controls.opacity_max = new_value;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxOpacityMax {
        new_value,
        rpar_1: new_value,
        per_step_multiplier,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.opacity_max = new_value;
    model.dt_next = hooks.rpar_1;
    res
}

// ===========================================================================
// 12. do_relax_max_surf_dq (star/private/relax.f90:3211-3320)
// ===========================================================================

/// Hook state for `do_relax_max_surf_dq` (`star/private/relax.f90:3269-3320`).
#[derive(Debug, Clone, Copy)]
pub struct RelaxMaxSurfDq {
    /// Target `max_surface_cell_dq`.
    pub new_value: f64,
    /// `rpar(1)`: starts as `new_value`; overwritten with `model.dt` upon
    /// termination so `do_relax_max_surf_dq` preserves the relaxed timestep.
    pub rpar_1: f64,
    /// `rpar(2)`: multiplicative factor applied each step.
    pub per_step_multiplier: f64,
}

impl RelaxHooks for RelaxMaxSurfDq {
    /// `before_evolve_relax_max_surf_dq` (`star/private/relax.f90:3269-3279`).
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        prepare_multiplier_before_evolve(model);
        Ok(())
    }

    /// `relax_max_surf_dq_adjust_model` (`star/private/relax.f90:3281-3287`):
    /// returns `keep_going`.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `relax_max_surf_dq_check_model` (`star/private/relax.f90:3289-3320`).
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if advance_multiplier_step(
            &mut model.controls.mix_wind.max_surface_cell_dq,
            self.new_value,
            self.per_step_multiplier,
        ) {
            self.rpar_1 = model.dt;
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Multiplicatively relaxes `model.controls.mix_wind.max_surface_cell_dq`
/// toward `new_value` and retains the relaxed timestep on `model.dt_next`
/// (`do_relax_max_surf_dq`, `star/private/relax.f90:3211-3266`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_value <= 0`,
/// `per_step_multiplier <= 0`, `per_step_multiplier == 1`, or
/// `max_surface_cell_dq <= 0`, or propagates errors from
/// `do_internal_evolve`.
pub fn do_relax_max_surf_dq(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    check_multiplier_inputs(
        new_value,
        per_step_multiplier,
        "star/private/relax.f90:3226-3235",
    )?;
    let cur_dq = model.controls.mix_wind.max_surface_cell_dq;
    if cur_dq <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid max_surf_dq {cur_dq} (star/private/relax.f90:3238-3242)"
        )));
    }
    // `star/make/relax.o:0xb585`: `minsd new_value, cur_dq`.
    if (new_value - cur_dq).abs() <= 1.0e-6 * f_min_mesa(cur_dq, new_value) {
        model.controls.mix_wind.max_surface_cell_dq = new_value;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxMaxSurfDq {
        new_value,
        rpar_1: new_value,
        per_step_multiplier,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.mix_wind.max_surface_cell_dq = new_value;
    model.dt_next = hooks.rpar_1;
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;
    use crate::inlist::runner::DefaultStarExtras;

    fn zams_fixture() -> StarModel {
        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        model.pack_xh();
        model
    }

    #[test]
    fn relax_to_limit_hooks_and_terminate() {
        let mut model = zams_fixture();
        let mut hooks = RelaxToLimit;
        hooks.before_evolve(&mut model).expect("before_evolve");
        assert_eq!(
            hooks.adjust_model(&mut model).expect("adjust"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            hooks.check_model_outcome(&mut model).expect("outcome"),
            LimitCheckOutcome::KeepGoing
        );

        model.controls.max_model_number = Some(1);
        model.model_number = 1;
        assert_eq!(hooks.check_model(&mut model).expect("check"), finished());
    }

    #[test]
    fn relax_to_xaccrete_validates_and_blends_quadratically() {
        let mut model = zams_fixture();
        let mut extras = DefaultStarExtras;
        assert!(do_relax_to_xaccrete(&mut model, 0, &mut extras).is_err());

        let species = model.species;
        let orig_x0 = model.xa[0];
        let mut target_xa = vec![0.0; species];
        target_xa[0] = 1.0;
        let mut hooks = RelaxToXaccrete {
            starting_model_number: 10,
            num_steps_to_use: 2,
            xa: target_xa,
        };
        hooks.before_evolve(&mut model).expect("before");
        assert_eq!(
            hooks.adjust_model(&mut model).expect("adjust"),
            RelaxHookResult::KeepGoing
        );
        model.model_number = 11; // step 1 => frac = 0.25
        assert_eq!(
            hooks.check_model(&mut model).expect("step 1"),
            RelaxHookResult::KeepGoing
        );
        assert!((model.xa[0] - (0.75 * orig_x0 + 0.25)).abs() < 1.0e-15);
        model.model_number = 12; // step 2 => frac = 1.0
        assert_eq!(hooks.check_model(&mut model).expect("step 2"), finished());
        assert!((model.xa[0] - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn relax_opacity_factor_and_tsurf_factor_step_and_validate() {
        let mut model = zams_fixture();
        let mut extras = DefaultStarExtras;
        let mut force_op = 0.0;
        assert!(do_relax_opacity_factor(
            &mut model,
            &mut force_op,
            0.0,
            0.1,
            &mut extras
        )
        .is_err());
        model.controls.opacity_factor = 1.0;
        do_relax_opacity_factor(
            &mut model,
            &mut force_op,
            1.0 + 5.0e-7,
            0.1,
            &mut extras,
        )
        .expect("early return");
        assert!(
            (model.controls.opacity_factor - (1.0 + 5.0e-7)).abs() < 1.0e-15
        );

        let mut op_hooks = RelaxOpacityFactor {
            new_opacity_factor: 1.5,
            dopacity_factor: 0.3,
        };
        model.controls.opacity_factor = 1.0;
        op_hooks.before_evolve(&mut model).expect("before");
        assert_eq!(
            op_hooks.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            op_hooks.check_model(&mut model).expect("step 1"),
            RelaxHookResult::KeepGoing
        );
        assert!((model.controls.opacity_factor - 1.3).abs() < 1.0e-15);

        let mut ts_state = RelaxTsurfState::default();
        assert!(do_relax_tsurf_factor(
            &mut model,
            &mut ts_state,
            0.0,
            0.1,
            &mut extras
        )
        .is_err());
        let mut ts_hooks = RelaxTsurfFactor {
            tsurf_factor: 1.0,
            new_tsurf_factor: 2.0,
            dlogtsurf_factor: 0.1,
        };
        ts_hooks.before_evolve(&mut model).expect("before");
        assert_eq!(
            ts_hooks.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            ts_hooks.check_model(&mut model).expect("step"),
            RelaxHookResult::KeepGoing
        );
        assert!((ts_hooks.tsurf_factor - exp10(0.1)).abs() < 1.0e-14);
    }

    #[test]
    fn relax_mass_change_and_center_families_smoke() {
        let mut model = zams_fixture();
        let mut extras = DefaultStarExtras;
        do_relax_mass_change(&mut model, 4, 1.0e-5, 1.0e-5, 1.0, &mut extras)
            .expect("early no-op");
        let mut mc_hooks = RelaxMassChange {
            adjust_model: 0,
            max_num_steps: 4,
            init_mass_change: 0.0,
            final_mass_change: 4.0e-5,
        };
        mc_hooks.before_evolve(&mut model).expect("before");
        assert_eq!(
            mc_hooks.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        model.controls.max_years_for_timestep = 1.0;
        model.dt = 2.0 * SECYER;
        model.model_number = 2;
        assert_eq!(
            mc_hooks.check_model(&mut model).expect("half"),
            RelaxHookResult::KeepGoing
        );
        assert!((model.controls.mass_change - 2.0e-5).abs() < 1.0e-18);

        assert!(
            do_relax_r_center(&mut model, -1.0, 0.1, 1.0, &mut extras).is_err()
        );
        let mut r_hooks = RelaxRCenter {
            new_r_center: 100.0,
            dlgr_per_step: 1.0,
            relax_r_center_dt: 10.0,
        };
        model.r_center = 0.0;
        model.dt = 10.0;
        r_hooks.before_evolve(&mut model).expect("before r");
        assert_eq!(
            r_hooks.adjust_model(&mut model).expect("adj r"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            r_hooks.check_model(&mut model).expect("step r"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(model.r_center, 1.0);

        assert!(
            do_relax_v_center(&mut model, -5.0, 1.0, 1.0, &mut extras).is_err()
        );
        let mut v_hooks = RelaxVCenter {
            new_v_center: 10.0,
            dv_per_step: 4.0,
            relax_v_center_dt: 10.0,
        };
        model.v_center = 0.0;
        v_hooks.before_evolve(&mut model).expect("before v");
        assert_eq!(
            v_hooks.adjust_model(&mut model).expect("adj v"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            v_hooks.check_model(&mut model).expect("step v"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(model.v_center, 4.0);

        let mut l_hooks = RelaxLCenter {
            new_l_center: 1.0e32,
            dl: 2.5e31,
            relax_l_center_dt: 10.0,
        };
        model.l_center = 0.0;
        l_hooks.before_evolve(&mut model).expect("before l");
        assert_eq!(
            l_hooks.adjust_model(&mut model).expect("adj l"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            l_hooks.check_model(&mut model).expect("step l"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(model.l_center, 2.5e31);
    }

    #[test]
    fn relax_multiplier_families_smoke() {
        let mut model = zams_fixture();
        let mut extras = DefaultStarExtras;
        assert!(do_relax_dxdt_nuc_factor(&mut model, 1.0, 1.0, &mut extras)
            .is_err());
        assert!(
            do_relax_eps_nuc_factor(&mut model, 0.0, 2.0, &mut extras).is_err()
        );
        model.controls.opacity_max = 0.0;
        assert!(
            do_relax_opacity_max(&mut model, 1.0, 2.0, &mut extras).is_err()
        );
        model.controls.opacity_max = 10.0;
        model.controls.mix_wind.max_surface_cell_dq = 0.0;
        assert!(
            do_relax_max_surf_dq(&mut model, 1.0e-3, 0.5, &mut extras).is_err()
        );

        model.controls.dxdt_nuc_factor = 1.0;
        let mut dxdt = RelaxDxdtNucFactor {
            new_value: 3.0,
            per_step_multiplier: 2.0,
        };
        dxdt.before_evolve(&mut model).expect("before");
        assert_eq!(
            dxdt.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(
            dxdt.check_model(&mut model).expect("1"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(dxdt.check_model(&mut model).expect("2"), finished());
        assert_eq!(model.controls.dxdt_nuc_factor, 3.0);

        model.controls.eps_nuc_factor = 1.0;
        let mut eps = RelaxEpsNucFactor {
            new_value: 0.2,
            per_step_multiplier: 0.1,
        };
        eps.before_evolve(&mut model).expect("before");
        assert_eq!(
            eps.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(eps.check_model(&mut model).expect("1"), finished());
        assert_eq!(model.controls.eps_nuc_factor, 0.2);

        model.dt = 42.0;
        let mut omax = RelaxOpacityMax {
            new_value: 20.0,
            rpar_1: 20.0,
            per_step_multiplier: 3.0,
        };
        omax.before_evolve(&mut model).expect("before");
        assert_eq!(
            omax.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(omax.check_model(&mut model).expect("1"), finished());
        assert_eq!(omax.rpar_1, 42.0);

        model.controls.mix_wind.max_surface_cell_dq = 1.0e-4;
        let mut sdq = RelaxMaxSurfDq {
            new_value: 1.0e-5,
            rpar_1: 1.0e-5,
            per_step_multiplier: 0.05,
        };
        sdq.before_evolve(&mut model).expect("before");
        assert_eq!(
            sdq.adjust_model(&mut model).expect("adj"),
            RelaxHookResult::KeepGoing
        );
        assert_eq!(sdq.check_model(&mut model).expect("1"), finished());
        assert_eq!(sdq.rpar_1, 42.0);
    }

    #[test]
    fn relax_extra_nan_mesa_min_max_operand_orders() {
        // `relax.o:0x1f82,0x1f92,0xd396,0xd39a`: `maxsd 1e-6, |v_center|`
        // returns `1e-6` if `v_center` is NaN, then `maxsd |new|, ...`.
        assert_eq!(
            f_max_mesa(f_max_mesa(f64::NAN, 1.0e-6), 2.5).to_bits(),
            2.5_f64.to_bits()
        );
        // `relax.o:0xce8e,0xce9e`: `maxsd 1.0, |L_center|` then `maxsd |new|, ...`.
        assert_eq!(
            f_max_mesa(f_max_mesa(f64::NAN, 1.0), 0.25).to_bits(),
            1.0_f64.to_bits()
        );
        // `relax.o:0xb585`: `minsd new_value, cur_dq` preserves NaN `new_value`.
        assert!(f_min_mesa(1.0e-4, f64::NAN).is_nan());
        assert_eq!(
            f_min_mesa(f64::NAN, 1.0e-4).to_bits(),
            1.0e-4_f64.to_bits()
        );

        // Exercise `RelaxVCenter::check_model` with `v_center = NaN` so
        // `tol` stays finite (does not propagate NaN) and steps cleanly.
        let mut model = zams_fixture();
        model.v_center = f64::NAN;
        model.dt = 10.0;
        let mut v_hooks = RelaxVCenter {
            new_v_center: 5.0,
            dv_per_step: 2.0,
            relax_v_center_dt: 10.0,
        };
        assert_eq!(
            v_hooks.check_model(&mut model).expect("NaN v_center steps"),
            RelaxHookResult::KeepGoing
        );
    }
}
