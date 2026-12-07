// SPDX-License-Identifier: GPL-3.0-or-later
//! Relaxation loops from `star/private/relax.f90` built on
//! `crate::init::relax_driver::do_internal_evolve` (`do_relax_to_limit`,
//! `do_relax_to_xaccrete`, `do_relax_opacity_factor`, `do_relax_Tsurf_factor`,
//! `do_relax_mass_change`, `do_relax_R_center`, `do_relax_v_center`,
//! `do_relax_L_center`, `do_relax_dxdt_nuc_factor`, `do_relax_eps_nuc_factor`,
//! `do_relax_opacity_max`, and `do_relax_max_surf_dq`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::SECYER;
use spyres_math::{exp10, safe_log10};

use crate::controls::StarError;
use crate::evolve::termination::{check_termination_limits, LimitCheckOutcome};
use crate::init::relax_driver::{
    do_internal_evolve, setup_before_relax, turn_off_winds, RelaxHookResult,
    RelaxHooks, RELAX_FINISHED_OKAY,
};
use crate::init::relax_mass_comp::{do1_relax_l_center, do1_relax_r_center};
use crate::inlist::runner::StarExtras;
use crate::mesh::accretion_xa::get_xa_for_accretion;
use crate::state::model::StarModel;

/// Unwired forced-opacity multiplier state corresponding to
/// `s% force_opacity_factor` (`star_data_def.inc` and
/// `star/private/relax.f90:1548`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpacityFactorState {
    /// Forced opacity multiplier persisted across restart (`0.0` disables).
    pub force_opacity_factor: f64,
}

/// Unwired surface temperature modifier state corresponding to
/// `s% Tsurf_factor` and `s% force_Tsurf_factor` (`star_data_def.inc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsurfFactorState {
    /// Active surface-temperature multiplier (`Tsurf_factor`, `1.0` default).
    pub tsurf_factor: f64,
    /// Forced surface-temperature multiplier persisted across restart (`0.0` disables).
    pub force_tsurf_factor: f64,
}

impl Default for TsurfFactorState {
    fn default() -> Self {
        Self {
            tsurf_factor: 1.0,
            force_tsurf_factor: 0.0,
        }
    }
}

fn finished() -> RelaxHookResult {
    RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY))
}

struct RelaxToLimitHooks;

impl RelaxHooks for RelaxToLimitHooks {
    fn before_evolve(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        match check_termination_limits(model)? {
            LimitCheckOutcome::Terminate { .. } => Ok(finished()),
            LimitCheckOutcome::KeepGoing => Ok(RelaxHookResult::KeepGoing),
            LimitCheckOutcome::Redo { reason, .. }
            | LimitCheckOutcome::Retry { reason } => {
                Err(StarError::InvalidInput(format!(
                    "do_relax_to_limit: '{reason}' requires Redo/Retry support \
                     in RelaxHookResult (unwired in PR-a; #169)"
                )))
            }
        }
    }
}

/// Evolves `model` until stopping limits trigger
/// (`do_relax_to_limit` in `star/private/relax.f90:68-123`).
///
/// # Errors
/// Returns [`StarError`] if the internal evolution fails.
pub fn do_relax_to_limit(
    model: &mut StarModel,
    restore_at_end: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let mut hooks = RelaxToLimitHooks;
    do_internal_evolve(model, &mut hooks, restore_at_end, extras)
}

struct RelaxToXaccreteHooks {
    starting_model_number: usize,
    num_steps_to_use: usize,
    xa_target: Vec<f64>,
}

impl RelaxHooks for RelaxToXaccreteHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let elapsed = model
            .model_number
            .saturating_sub(self.starting_model_number);
        let frac_raw = (elapsed as f64) / (self.num_steps_to_use as f64);
        let frac = frac_raw * frac_raw;
        let species = model.species;
        for k in 0..model.nz {
            let row = model.cell_xa_mut(k);
            for j in 0..species {
                row[j] = (1.0 - frac) * row[j] + frac * self.xa_target[j];
            }
        }
        if elapsed >= self.num_steps_to_use {
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Smoothly relaxes abundances across `num_steps_to_use` steps toward the
/// accretion composition from [`get_xa_for_accretion`]
/// (`do_relax_to_xaccrete` in `star/private/relax.f90:550-692`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `num_steps_to_use <= 0`, or
/// propagates errors from [`get_xa_for_accretion`] or evolution.
pub fn do_relax_to_xaccrete(
    model: &mut StarModel,
    num_steps_to_use: isize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if num_steps_to_use <= 0 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_to_xaccrete: invalid num_steps_to_use={num_steps_to_use} \
             (star/private/relax.f90:578-582)"
        )));
    }
    let steps = num_steps_to_use as usize;
    let xa_target = get_xa_for_accretion(model)?;
    let starting_model_number = model.model_number;
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = Some(steps + 1);
    let dxdt_nuc_factor = model.controls.dxdt_nuc_factor;
    model.controls.dxdt_nuc_factor = 0.0;
    let mix_factor = model.controls.mix_factor;
    model.controls.mix_factor = 0.0;
    // Upstream `do_element_diffusion = .false.` (`relax.f90:606-607`) omits `s%`.
    let do_element_diffusion = model.controls.do_element_diffusion;
    let starting_dt_next = model.dt_next;

    let mut hooks = RelaxToXaccreteHooks {
        starting_model_number,
        num_steps_to_use: steps,
        xa_target,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    model.controls.max_model_number = max_model_number;
    model.dt_next = starting_dt_next;
    model.controls.dxdt_nuc_factor = dxdt_nuc_factor;
    model.controls.mix_factor = mix_factor;
    model.controls.do_element_diffusion = do_element_diffusion;
    res
}

struct RelaxOpacityFactorHooks {
    new_opacity_factor: f64,
    dopacity_factor: f64,
}

impl RelaxHooks for RelaxOpacityFactorHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.controls.max_model_number = None;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let cur = model.controls.opacity_factor;
        if (cur - self.new_opacity_factor).abs() < 1.0e-15 {
            model.controls.opacity_factor = self.new_opacity_factor;
            return Ok(finished());
        }
        let next = if self.new_opacity_factor < cur {
            f_max_mesa(cur - self.dopacity_factor, self.new_opacity_factor)
        } else {
            f_min_mesa(cur + self.dopacity_factor, self.new_opacity_factor)
        };
        model.controls.opacity_factor = next;
        model.controls.ts_stop.max_timestep = SECYER * (model.dt / SECYER);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `opacity_factor` by linear step `dopacity_factor` toward
/// `new_opacity_factor`, updating `opacity_state.force_opacity_factor` on
/// completion (`do_relax_opacity_factor` in `star/private/relax.f90:1505-1616`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `new_opacity_factor <= 0.0`, and
/// propagates evolution failures.
pub fn do_relax_opacity_factor(
    model: &mut StarModel,
    opacity_state: &mut OpacityFactorState,
    new_opacity_factor: f64,
    dopacity_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_opacity_factor <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_opacity_factor: invalid new_opacity_factor={new_opacity_factor} \
             (star/private/relax.f90:1521-1525)"
        )));
    }
    if (new_opacity_factor - model.controls.opacity_factor).abs() <= 1.0e-6 {
        model.controls.opacity_factor = new_opacity_factor;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = RelaxOpacityFactorHooks {
        new_opacity_factor,
        dopacity_factor,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    res?;
    // `if (ierr == 0) s% force_opacity_factor = s% opacity_factor`
    // (`star/private/relax.f90:1548`).
    opacity_state.force_opacity_factor = model.controls.opacity_factor;
    Ok(())
}

struct RelaxTsurfFactorHooks<'a> {
    state: &'a mut TsurfFactorState,
    new_tsurf_factor: f64,
    dlog_tsurf_factor: f64,
}

impl RelaxHooks for RelaxTsurfFactorHooks<'_> {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.controls.max_model_number = None;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let cur = self.state.tsurf_factor;
        if (cur - self.new_tsurf_factor).abs() < 1.0e-15 {
            self.state.tsurf_factor = self.new_tsurf_factor;
            return Ok(finished());
        }
        let next = if self.new_tsurf_factor < cur {
            f_max_mesa(
                exp10(safe_log10(cur) - self.dlog_tsurf_factor),
                self.new_tsurf_factor,
            )
        } else {
            f_min_mesa(
                exp10(safe_log10(cur) + self.dlog_tsurf_factor),
                self.new_tsurf_factor,
            )
        };
        self.state.tsurf_factor = next;
        model.controls.ts_stop.max_timestep = SECYER * (model.dt / SECYER);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `tsurf_state.tsurf_factor` geometrically by `dlog_tsurf_factor`
/// per step toward `new_tsurf_factor`, updating `force_tsurf_factor`
/// (`do_relax_Tsurf_factor` in `star/private/relax.f90:1619-1740`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `new_tsurf_factor <= 0.0`, and
/// propagates evolution failures.
pub fn do_relax_tsurf_factor(
    model: &mut StarModel,
    tsurf_state: &mut TsurfFactorState,
    new_tsurf_factor: f64,
    dlog_tsurf_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_tsurf_factor <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_Tsurf_factor: invalid new_Tsurf_factor={new_tsurf_factor} \
             (star/private/relax.f90:1635-1639)"
        )));
    }
    if (new_tsurf_factor - tsurf_state.tsurf_factor).abs() <= 1.0e-6 {
        tsurf_state.tsurf_factor = new_tsurf_factor;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let res = {
        let mut hooks = RelaxTsurfFactorHooks {
            state: tsurf_state,
            new_tsurf_factor,
            dlog_tsurf_factor,
        };
        do_internal_evolve(model, &mut hooks, true, extras)
    };
    model.controls.max_model_number = max_model_number;
    res?;
    tsurf_state.force_tsurf_factor = if new_tsurf_factor == 1.0 {
        0.0
    } else {
        tsurf_state.tsurf_factor
    };
    Ok(())
}

struct RelaxMassChangeHooks {
    adjust_model: usize,
    max_num_steps: usize,
    init_mass_change: f64,
    final_mass_change: f64,
}

impl RelaxHooks for RelaxMassChangeHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.controls.max_model_number = None;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let num_steps = model.model_number.saturating_sub(self.adjust_model);
        let frac = (num_steps as f64) / (self.max_num_steps as f64);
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
/// `final_mass_change` ($M_\odot\,\mathrm{yr}^{-1}$) over at least `min_steps`
/// steps once `dt` reaches `relax_mass_change_max_yrs_dt`
/// (`do_relax_mass_change` in `star/private/relax.f90:1876-1995`).
///
/// # Errors
/// Propagates evolution errors (`#169` guards `min_steps == 0` when ramping).
pub fn do_relax_mass_change(
    model: &mut StarModel,
    min_steps: usize,
    initial_mass_change: f64,
    final_mass_change: f64,
    relax_mass_change_max_yrs_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if (initial_mass_change - final_mass_change).abs() < 1.0e-10 {
        return Ok(());
    }
    if min_steps == 0 {
        return Err(StarError::InvalidInput(String::from(
            "do_relax_mass_change: min_steps must be >= 1 (#169)",
        )));
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_years_for_timestep = relax_mass_change_max_yrs_dt;
    let mut hooks = RelaxMassChangeHooks {
        adjust_model: model.model_number,
        max_num_steps: min_steps,
        init_mass_change: initial_mass_change,
        final_mass_change,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res?;
    model.controls.mass_change = final_mass_change;
    Ok(())
}

struct RelaxRCenterHooks {
    new_r_center: f64,
    dlgr_per_step: f64,
    relax_r_center_dt: f64,
}

impl RelaxHooks for RelaxRCenterHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_r_center_dt;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if (model.r_center - self.new_r_center).abs() < 1.0e-15 {
            do1_relax_r_center(model, self.new_r_center)?;
            return Ok(finished());
        }
        if model.dt < self.relax_r_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        let next = if self.new_r_center < model.r_center {
            f_max_mesa(
                exp10(safe_log10(model.r_center) - self.dlgr_per_step),
                self.new_r_center,
            )
        } else if model.r_center < 1.0 {
            1.0
        } else {
            f_min_mesa(
                exp10(safe_log10(model.r_center) + self.dlgr_per_step),
                self.new_r_center,
            )
        };
        do1_relax_r_center(model, next)?;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `model.r_center` toward `new_r_center` (`cm`) logarithmically
/// (`do_relax_R_center` in `star/private/relax.f90:2490-2636`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `new_r_center < 0.0`, and propagates
/// evolution errors.
pub fn do_relax_r_center(
    model: &mut StarModel,
    new_r_center: f64,
    dlgr_per_step: f64,
    relax_r_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_r_center < 0.0 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_R_center: invalid new_R_center={new_r_center} \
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
    let mut hooks = RelaxRCenterHooks {
        new_r_center,
        dlgr_per_step,
        relax_r_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

struct RelaxVCenterHooks {
    new_v_center: f64,
    dv_per_step: f64,
    relax_v_center_dt: f64,
}

impl RelaxHooks for RelaxVCenterHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_v_center_dt;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let scale = f_max_mesa(
            1.0e-6,
            f_max_mesa(model.v_center.abs(), self.new_v_center.abs()),
        );
        if (model.v_center - self.new_v_center).abs() < 1.0e-6 * scale {
            model.v_center = self.new_v_center;
            return Ok(finished());
        }
        if model.dt < self.relax_v_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        let next = if self.new_v_center < model.v_center {
            f_max_mesa(model.v_center - self.dv_per_step, self.new_v_center)
        } else {
            f_min_mesa(model.v_center + self.dv_per_step, self.new_v_center)
        };
        model.v_center = next;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `model.v_center` toward `new_v_center` ($\mathrm{cm\,s^{-1}}$)
/// (`do_relax_v_center` in `star/private/relax.f90:2639-2754`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `new_v_center < 0.0`, and propagates
/// evolution errors.
pub fn do_relax_v_center(
    model: &mut StarModel,
    new_v_center: f64,
    dv_per_step: f64,
    relax_v_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_v_center < 0.0 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_v_center: invalid new_v_center={new_v_center} \
             (star/private/relax.f90:2655-2659)"
        )));
    }
    let scale = f_max_mesa(
        1.0e-6,
        f_max_mesa(model.v_center.abs(), new_v_center.abs()),
    );
    if (model.v_center - new_v_center).abs() < 1.0e-6 * scale {
        model.v_center = new_v_center;
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_model_number = None;
    model.controls.max_years_for_timestep = relax_v_center_dt / SECYER;
    let mut hooks = RelaxVCenterHooks {
        new_v_center,
        dv_per_step,
        relax_v_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

struct RelaxLCenterHooks {
    new_l_center: f64,
    dl: f64,
    relax_l_center_dt: f64,
}

impl RelaxHooks for RelaxLCenterHooks {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.controls.max_model_number = None;
        model.dt_next = self.relax_l_center_dt;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        if (self.new_l_center - model.l_center).abs() < self.dl.abs() {
            do1_relax_l_center(model, self.new_l_center)?;
            return Ok(finished());
        }
        if model.dt < self.relax_l_center_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }
        do1_relax_l_center(model, model.l_center + self.dl)?;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// Relaxes `model.l_center` toward `new_l_center` ($\mathrm{erg\,s^{-1}}$)
/// (`do_relax_L_center` in `star/private/relax.f90:2757-2888`).
///
/// # Errors
/// Propagates evolution errors.
pub fn do_relax_l_center(
    model: &mut StarModel,
    new_l_center: f64,
    dlgl_per_step: f64,
    relax_l_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let tol = 1.0e-10
        * f_max_mesa(new_l_center.abs(), f_max_mesa(model.l_center.abs(), 1.0));
    if (new_l_center - model.l_center).abs() <= tol {
        model.l_center = new_l_center;
        return Ok(());
    }
    let dl = dlgl_per_step * (new_l_center - model.l_center);
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.controls.max_model_number = None;
    model.controls.max_years_for_timestep = relax_l_center_dt / SECYER;
    let mut hooks = RelaxLCenterHooks {
        new_l_center,
        dl,
        relax_l_center_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    model.controls.max_years_for_timestep = max_years_for_timestep;
    res
}

struct MultiplierRelaxHooks<Get, Set> {
    new_value: f64,
    per_step_multiplier: f64,
    keep_final_dt: bool,
    final_dt: Option<f64>,
    get: Get,
    set: Set,
}

impl<Get, Set> RelaxHooks for MultiplierRelaxHooks<Get, Set>
where
    Get: Fn(&StarModel) -> f64,
    Set: Fn(&mut StarModel, f64),
{
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        model.controls.max_model_number = None;
        model.dt_next = SECYER * 1.0e-3;
        turn_off_winds(model);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let updated = (self.get)(model) * self.per_step_multiplier;
        (self.set)(model, updated);
        if (self.per_step_multiplier < 1.0 && updated < self.new_value)
            || (self.per_step_multiplier > 1.0 && updated > self.new_value)
        {
            (self.set)(model, self.new_value);
            if self.keep_final_dt {
                self.final_dt = Some(model.dt);
            }
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_multiplier_relax<Get, Set>(
    model: &mut StarModel,
    label: &str,
    new_value: f64,
    per_step_multiplier: f64,
    require_positive_cur: bool,
    scale_tol_by_min: bool,
    keep_final_dt: bool,
    get: Get,
    set: Set,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError>
where
    Get: Fn(&StarModel) -> f64,
    Set: Fn(&mut StarModel, f64),
{
    if new_value <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "{label}: invalid new_value={new_value}"
        )));
    }
    if per_step_multiplier <= 0.0 || per_step_multiplier == 1.0 {
        return Err(StarError::InvalidInput(format!(
            "{label}: invalid per_step_multiplier={per_step_multiplier}"
        )));
    }
    let cur = get(model);
    if require_positive_cur && cur <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "{label}: invalid current value={cur}"
        )));
    }
    let tol = if scale_tol_by_min {
        1.0e-6 * f_min_mesa(new_value, cur)
    } else {
        1.0e-6
    };
    if (new_value - cur).abs() <= tol {
        set(model, new_value);
        return Ok(());
    }
    let max_model_number = model.controls.max_model_number;
    model.controls.max_model_number = None;
    let mut hooks = MultiplierRelaxHooks {
        new_value,
        per_step_multiplier,
        keep_final_dt,
        final_dt: None,
        get,
        set,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.controls.max_model_number = max_model_number;
    (hooks.set)(model, new_value);
    if let Some(dt) = hooks.final_dt {
        model.dt_next = dt;
    }
    res
}

/// Geometrically relaxes `model.controls.dxdt_nuc_factor` toward `new_value`
/// (`do_relax_dxdt_nuc_factor` in `star/private/relax.f90:2891-2992`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on non-positive `new_value` or
/// invalid `per_step_multiplier`, and propagates evolution errors.
pub fn do_relax_dxdt_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    run_multiplier_relax(
        model,
        "do_relax_dxdt_nuc_factor",
        new_value,
        per_step_multiplier,
        false,
        false,
        false,
        |m| m.controls.dxdt_nuc_factor,
        |m, v| m.controls.dxdt_nuc_factor = v,
        extras,
    )
}

/// Geometrically relaxes `model.controls.eps_nuc_factor` toward `new_value`
/// (`do_relax_eps_nuc_factor` in `star/private/relax.f90:2995-3096`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on non-positive `new_value` or
/// invalid `per_step_multiplier`, and propagates evolution errors.
pub fn do_relax_eps_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    run_multiplier_relax(
        model,
        "do_relax_eps_nuc_factor",
        new_value,
        per_step_multiplier,
        false,
        false,
        false,
        |m| m.controls.eps_nuc_factor,
        |m, v| m.controls.eps_nuc_factor = v,
        extras,
    )
}

/// Geometrically relaxes `model.controls.opacity_max` toward `new_value`,
/// preserving the final timestep `dt` into `dt_next`
/// (`do_relax_opacity_max` in `star/private/relax.f90:3099-3208`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on non-positive inputs or current
/// `opacity_max <= 0.0`, and propagates evolution errors.
pub fn do_relax_opacity_max(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    run_multiplier_relax(
        model,
        "do_relax_opacity_max",
        new_value,
        per_step_multiplier,
        true,
        false,
        true,
        |m| m.controls.opacity_max,
        |m, v| m.controls.opacity_max = v,
        extras,
    )
}

/// Geometrically relaxes `model.controls.mix_wind.max_surface_cell_dq` toward
/// `new_value`, preserving the final timestep `dt` into `dt_next`
/// (`do_relax_max_surf_dq` in `star/private/relax.f90:3211-3320`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on non-positive inputs or current
/// `max_surface_cell_dq <= 0.0`, and propagates evolution errors.
pub fn do_relax_max_surf_dq(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    run_multiplier_relax(
        model,
        "do_relax_max_surf_dq",
        new_value,
        per_step_multiplier,
        true,
        true,
        true,
        |m| m.controls.mix_wind.max_surface_cell_dq,
        |m, v| m.controls.mix_wind.max_surface_cell_dq = v,
        extras,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::relax_driver::{RelaxHookResult, RelaxHooks};
    use crate::inlist::runner::DefaultStarExtras;
    use spyres_chem::NuclideCatalog;

    fn mini_model(nz: usize) -> StarModel {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut m = StarModel::new(
            nz,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.dt = 1.234_567_890_123_456_7e7;
        m.r_center = 1.0e9;
        m.l_center = 1.0e32;
        m.dm = vec![1.0e30; nz];
        m.rho = vec![1.0; nz];
        m
    }

    #[test]
    fn opacity_factor_state_only_updates_on_evolve_success() {
        let mut extras = DefaultStarExtras;
        let mut m = mini_model(2);
        m.controls.opacity_factor = 1.0;
        let mut op_state = OpacityFactorState {
            force_opacity_factor: 9.25,
        };
        do_relax_opacity_factor(
            &mut m,
            &mut op_state,
            1.0 + 1.0e-7,
            0.1,
            &mut extras,
        )
        .expect("close-target early return");
        assert_eq!(m.controls.opacity_factor, 1.0 + 1.0e-7);
        assert_eq!(op_state.force_opacity_factor, 9.25);

        assert!(do_relax_opacity_factor(
            &mut m,
            &mut op_state,
            -1.0,
            0.1,
            &mut extras,
        )
        .is_err());
        assert_eq!(op_state.force_opacity_factor, 9.25);
    }

    #[test]
    fn check_model_rounds_max_timestep_via_secyer_and_propagates_xh_errs() {
        let mut m = mini_model(2);
        let expected_max_ts = SECYER * (m.dt / SECYER);

        let mut op_hooks = RelaxOpacityFactorHooks {
            new_opacity_factor: 2.0,
            dopacity_factor: 0.2,
        };
        let res = op_hooks
            .check_model(&mut m)
            .expect("opacity check_model step");
        assert_eq!(res, RelaxHookResult::KeepGoing);
        assert_eq!(
            m.controls.ts_stop.max_timestep.to_bits(),
            expected_max_ts.to_bits()
        );

        let mut ts_state = TsurfFactorState {
            tsurf_factor: 1.0,
            force_tsurf_factor: 1.0,
        };
        let mut ts_hooks = RelaxTsurfFactorHooks {
            state: &mut ts_state,
            new_tsurf_factor: 4.0,
            dlog_tsurf_factor: 0.1,
        };
        m.controls.ts_stop.max_timestep = 0.0;
        let res = ts_hooks
            .check_model(&mut m)
            .expect("tsurf check_model step");
        assert_eq!(res, RelaxHookResult::KeepGoing);
        assert_eq!(
            m.controls.ts_stop.max_timestep.to_bits(),
            expected_max_ts.to_bits()
        );

        m.xh.clear();
        let mut r_hooks = RelaxRCenterHooks {
            new_r_center: 2.0e9,
            dlgr_per_step: 0.1,
            relax_r_center_dt: 1.0,
        };
        assert!(r_hooks.check_model(&mut m).is_err());

        let mut l_hooks = RelaxLCenterHooks {
            new_l_center: 2.0e32,
            dl: 1.0e31,
            relax_l_center_dt: 1.0,
        };
        assert!(l_hooks.check_model(&mut m).is_err());
    }
}
