// SPDX-License-Identifier: GPL-3.0-or-later
//! The relax driver `do_internal_evolve` (`star/private/relax.f90:3905-4286`)
//! and the relaxes built on it: `do_relax_num_steps`
//! (`star/private/relax.f90:3323-3394`) and `do_relax_to_radiative_core`
//! (`star/private/relax.f90:3421-3541`).
//!
//! A relax evolves the model with the ordinary step machinery while a set of
//! controls is overridden, then restores those controls and the clock. Each
//! relax supplies `before_evolve`, `adjust_model`, `check_model` and
//! `finish_model` through [`RelaxHooks`].

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{M_SUN, RSUN, SECYER};
use spyres_turb::MltOption;

use crate::controls::StarError;
use crate::evolve::evolve::{star_evolve_step_outcome_checked, StepChecks};
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

/// Termination code of a relax that reached its goal
/// (`termination_code_str(t_relax_finished_okay)`,
/// `star/private/star_private_def.f90:205`).
pub(crate) const RELAX_FINISHED_OKAY: &str = "relax_finished_okay";

/// Termination code set by `extras_check_model`
/// (`termination_code_str(t_extras_check_model)`,
/// `star/private/star_private_def.f90:212`).
pub(crate) const EXTRAS_CHECK_MODEL: &str = "extras_check_model";

/// Result of a relax hook: `keep_going`, `terminate`, `redo` or `retry`
/// (`star/private/relax.f90:4073-4083`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RelaxHookResult {
    /// `keep_going`.
    KeepGoing,
    /// `terminate`, with the `termination_code_str` the hook set.
    Terminate(String),
    /// `redo`, with the `dt` the check set and the reason
    /// (`relax_to_limit_check_model` through `do_check_limits`).
    Redo { dt_new: f64, reason: String },
    /// `retry`, with the reason.
    Retry(String),
}

/// The procedure arguments of `do_internal_evolve`
/// (`star/private/relax.f90:3905-3950`).
pub(crate) trait RelaxHooks {
    /// `before_evolve`, called after the control overrides and before the
    /// first step.
    ///
    /// # Errors
    /// Returns [`StarError`] for `ierr /= 0`.
    fn before_evolve(&mut self, model: &mut StarModel)
        -> Result<(), StarError>;

    /// `adjust_model`, called between `do_evolve_step_part1` and
    /// `do_evolve_step_part2`.
    ///
    /// # Errors
    /// Returns [`StarError`] when the hook fails.
    fn adjust_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }

    /// `check_model`, called after `do_evolve_step_part2` and before
    /// `pick_next_timestep`.
    ///
    /// # Errors
    /// Returns [`StarError`] when the hook fails.
    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError>;

    /// `finish_model`, called after the step loop accepts a step; the relaxes
    /// ported here pass `null_finish_model` (`star/private/relax.f90:4290`).
    ///
    /// # Errors
    /// Returns [`StarError`] when the hook fails.
    fn finish_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// The values `save_stuff` stores and `restore_stuff` puts back
/// (`star/private/relax.f90:4173-4283`).
#[derive(Clone)]
struct SavedStuff {
    do_history_file: bool,
    recent_log_header: i64,
    write_profiles_flag: bool,
    warning_limit_for_max_residual: f64,
    mass_change: f64,
    reimers_scaling_factor: f64,
    blocker_scaling_factor: f64,
    de_jager_scaling_factor: f64,
    van_loon_scaling_factor: f64,
    nieuwenhuijzen_scaling_factor: f64,
    vink_scaling_factor: f64,
    dutch_scaling_factor: f64,
    bjorklund_scaling_factor: f64,
    use_other_wind: bool,
    num_retries: usize,
    star_age: f64,
    time_sec: f64,
    model_number: usize,
    dxdt_nuc_factor: f64,
    max_age: f64,
    max_age_in_days: f64,
    max_age_in_seconds: Option<f64>,
    max_timestep_factor: f64,
    varcontrol_target: f64,
    max_timestep: f64,
    model_number_for_last_retry: i64,
    photo_interval: isize,
    profile_interval: usize,
    priority_profile_interval: isize,
    dt_next: f64,
    max_number_retries: isize,
    mlt_option: MltOption,
    use_gold2_tolerances: bool,
    steps_before_use_gold2_tolerances: isize,
    use_gold_tolerances: bool,
    steps_before_use_gold_tolerances: isize,
    solver_iters_timestep_limit: isize,
    tol_correction_norm: f64,
    tol_max_correction: f64,
    iter_for_resid_tol2: usize,
    tol_residual_norm1: f64,
    tol_max_residual1: f64,
    iter_for_resid_tol3: usize,
    tol_residual_norm2: f64,
    tol_max_residual2: f64,
    tol_residual_norm3: f64,
    tol_max_residual3: f64,
    max_t_for_gold_tolerances: f64,
    // "selected history"
    star_age_old: f64,
    time_old_sec: f64,
    model_number_old: usize,
}

impl SavedStuff {
    /// `save_stuff` (`star/private/relax.f90:4173-4232`).
    fn save(model: &StarModel) -> Self {
        let c = &model.controls;
        let mw = &c.mix_wind;
        let ts = &c.ts_stop;
        Self {
            do_history_file: c.output.do_history_file,
            recent_log_header: model.aux.step_hist.recent_log_header,
            write_profiles_flag: c.output.write_profiles_flag,
            warning_limit_for_max_residual: c.warning_limit_for_max_residual,
            mass_change: c.mass_change,
            reimers_scaling_factor: c.reimers_scaling_factor,
            blocker_scaling_factor: c.blocker_scaling_factor,
            de_jager_scaling_factor: mw.de_jager_scaling_factor,
            van_loon_scaling_factor: mw.van_loon_scaling_factor,
            nieuwenhuijzen_scaling_factor: mw.nieuwenhuijzen_scaling_factor,
            vink_scaling_factor: c.vink_scaling_factor,
            dutch_scaling_factor: c.dutch_scaling_factor,
            bjorklund_scaling_factor: mw.bjorklund_scaling_factor,
            use_other_wind: c.use_other_wind,
            num_retries: model.num_retries,
            star_age: model.star_age,
            time_sec: model.time_sec,
            model_number: model.model_number,
            dxdt_nuc_factor: c.dxdt_nuc_factor,
            max_age: c.max_age,
            max_age_in_days: ts.max_age_in_days,
            max_age_in_seconds: c.max_age_in_seconds,
            max_timestep_factor: ts.max_timestep_factor,
            varcontrol_target: c.varcontrol_target,
            max_timestep: ts.max_timestep,
            model_number_for_last_retry: model
                .aux
                .step_hist
                .model_number_for_last_retry,
            photo_interval: c.output.photo_interval,
            profile_interval: c.output.profile_interval,
            priority_profile_interval: c.output.priority_profile_interval,
            dt_next: model.dt_next,
            max_number_retries: c.max_number_retries,
            mlt_option: c.mlt_option,
            use_gold2_tolerances: c.use_gold2_tolerances,
            steps_before_use_gold2_tolerances: c
                .steps_before_use_gold2_tolerances,
            use_gold_tolerances: c.use_gold_tolerances,
            steps_before_use_gold_tolerances: c
                .steps_before_use_gold_tolerances,
            solver_iters_timestep_limit: ts.solver_iters_timestep_limit,
            tol_correction_norm: c.tol_correction_norm,
            tol_max_correction: c.tol_max_correction,
            iter_for_resid_tol2: c.iter_for_resid_tol2,
            tol_residual_norm1: c.tol_residual_norm1,
            tol_max_residual1: c.tol_max_residual1,
            iter_for_resid_tol3: c.iter_for_resid_tol3,
            tol_residual_norm2: c.tol_residual_norm2,
            tol_max_residual2: c.tol_max_residual2,
            tol_residual_norm3: c.tol_residual_norm3,
            tol_max_residual3: c.tol_max_residual3,
            max_t_for_gold_tolerances: c.max_t_for_gold_tolerances,
            star_age_old: model.star_age_old,
            time_old_sec: model.time_old_sec,
            model_number_old: model.model_number_old,
        }
    }

    /// `restore_stuff` (`star/private/relax.f90:4234-4283`).
    fn restore(self, model: &mut StarModel) {
        model.with_internal_controls_diff(
            "relax:restore_stuff:l4234",
            "star/private/relax.f90:4234-4283",
            |c| {
                c.output.do_history_file = self.do_history_file;
                c.output.write_profiles_flag = self.write_profiles_flag;
                // `star/private/relax.f90:4230`.
                c.warning_limit_for_max_residual =
                    self.warning_limit_for_max_residual;
                c.mass_change = self.mass_change;
                c.reimers_scaling_factor = self.reimers_scaling_factor;
                c.blocker_scaling_factor = self.blocker_scaling_factor;
                c.mix_wind.de_jager_scaling_factor =
                    self.de_jager_scaling_factor;
                c.mix_wind.van_loon_scaling_factor =
                    self.van_loon_scaling_factor;
                c.mix_wind.nieuwenhuijzen_scaling_factor =
                    self.nieuwenhuijzen_scaling_factor;
                c.vink_scaling_factor = self.vink_scaling_factor;
                c.dutch_scaling_factor = self.dutch_scaling_factor;
                c.mix_wind.bjorklund_scaling_factor =
                    self.bjorklund_scaling_factor;
                c.use_other_wind = self.use_other_wind;
                c.dxdt_nuc_factor = self.dxdt_nuc_factor;
                c.max_age = self.max_age;
                c.ts_stop.max_age_in_days = self.max_age_in_days;
                c.max_age_in_seconds = self.max_age_in_seconds;
                c.ts_stop.max_timestep_factor = self.max_timestep_factor;
                c.varcontrol_target = self.varcontrol_target;
                c.ts_stop.max_timestep = self.max_timestep;
                c.output.photo_interval = self.photo_interval;
                c.output.profile_interval = self.profile_interval;
                c.output.priority_profile_interval =
                    self.priority_profile_interval;
                c.max_number_retries = self.max_number_retries;
                c.mlt_option = self.mlt_option;
                c.use_gold2_tolerances = self.use_gold2_tolerances;
                c.steps_before_use_gold2_tolerances =
                    self.steps_before_use_gold2_tolerances;
                c.use_gold_tolerances = self.use_gold_tolerances;
                c.steps_before_use_gold_tolerances =
                    self.steps_before_use_gold_tolerances;
                c.ts_stop.solver_iters_timestep_limit =
                    self.solver_iters_timestep_limit;
                c.tol_correction_norm = self.tol_correction_norm;
                c.tol_max_correction = self.tol_max_correction;
                c.iter_for_resid_tol2 = self.iter_for_resid_tol2;
                c.tol_residual_norm1 = self.tol_residual_norm1;
                c.tol_max_residual1 = self.tol_max_residual1;
                c.iter_for_resid_tol3 = self.iter_for_resid_tol3;
                c.tol_residual_norm2 = self.tol_residual_norm2;
                c.tol_max_residual2 = self.tol_max_residual2;
                c.tol_residual_norm3 = self.tol_residual_norm3;
                c.tol_max_residual3 = self.tol_max_residual3;
                c.max_t_for_gold_tolerances = self.max_t_for_gold_tolerances;
            },
        );
        model.aux.step_hist.recent_log_header = self.recent_log_header;
        model.num_retries = self.num_retries;
        model.star_age = self.star_age;
        model.time_sec = self.time_sec;
        model.model_number = self.model_number;
        model.aux.step_hist.model_number_for_last_retry =
            self.model_number_for_last_retry;
        model.dt_next = self.dt_next;
        model.star_age_old = self.star_age_old;
        model.time_old_sec = self.time_old_sec;
        model.model_number_old = self.model_number_old;
        // Upstream `RSP` tracks the step clock through `s% time` / `s% time_old`;
        // keep `aux.rsp` in lockstep when relax restores them
        // (`star/private/relax.f90:4234-4283`).
        model.aux.rsp.time_sec = model.time_sec;
        model.aux.rsp.time_old_sec = model.time_old_sec;
    }
}

/// Applies the control overrides at the start of `do_internal_evolve`
/// (`star/private/relax.f90:3976-4022`).
fn override_controls_for_relax(model: &mut StarModel) {
    // `s% recent_log_header = -1` (`star/private/relax.f90:3989`).
    model.aux.step_hist.recent_log_header = -1;
    model.with_internal_controls_diff(
        "relax:override_controls_for_relax:l3976",
        "star/private/relax.f90:3976-4022",
        |c| {
            c.output.do_history_file = false;
            c.output.write_profiles_flag = false;
            // `star/private/relax.f90:3988`.
            c.warning_limit_for_max_residual = 1.0e99;
            c.max_number_retries = c.relax_max_number_retries;
            c.use_gold_tolerances = c.relax_use_gold_tolerances;
            c.steps_before_use_gold_tolerances = -1;
            c.use_gold2_tolerances = false;
            c.steps_before_use_gold2_tolerances = -1;
            if c.mlt_option == MltOption::Tdc {
                c.mlt_option = MltOption::Cox;
            }
            if c.relax_solver_iters_timestep_limit != 0 {
                c.ts_stop.solver_iters_timestep_limit =
                    c.relax_solver_iters_timestep_limit;
            }
            if c.relax_tol_correction_norm != 0.0 {
                c.tol_correction_norm = c.relax_tol_correction_norm;
            }
            if c.relax_tol_max_correction != 0.0 {
                c.tol_max_correction = c.relax_tol_max_correction;
            }
            if c.relax_iter_for_resid_tol2 != 0 {
                c.iter_for_resid_tol2 = c.relax_iter_for_resid_tol2;
            }
            if c.relax_tol_residual_norm1 != 0.0 {
                c.tol_residual_norm1 = c.relax_tol_residual_norm1;
            }
            if c.relax_tol_max_residual1 != 0.0 {
                c.tol_max_residual1 = c.relax_tol_max_residual1;
            }
            if c.relax_iter_for_resid_tol3 != 0 {
                c.iter_for_resid_tol3 = c.relax_iter_for_resid_tol3;
            }
            if c.relax_tol_residual_norm2 != 0.0 {
                c.tol_residual_norm2 = c.relax_tol_residual_norm2;
            }
            if c.relax_tol_max_residual2 != 0.0 {
                c.tol_max_residual2 = c.relax_tol_max_residual2;
            }
            if c.relax_tol_residual_norm3 != 0.0 {
                c.tol_residual_norm3 = c.relax_tol_residual_norm3;
            }
            if c.relax_tol_max_residual3 != 0.0 {
                c.tol_max_residual3 = c.relax_tol_max_residual3;
            }
            if c.relax_maxt_for_gold_tolerances != 0.0 {
                c.max_t_for_gold_tolerances = c.relax_maxt_for_gold_tolerances;
            }
        },
    );
}

/// `setup_before_relax` (`star/private/relax.f90:3878-3887`) with
/// `turn_off_winds` (`star/private/relax.f90:3890-3902`).
pub(crate) fn setup_before_relax(model: &mut StarModel) {
    model.with_internal_controls_diff(
        "relax:setup_before_relax:l3878",
        "star/private/relax.f90:3878-3887",
        |c| {
            c.dxdt_nuc_factor = 0.0;
            c.max_age = 1.0e50;
            c.ts_stop.max_age_in_days = 1.0e50;
            c.max_age_in_seconds = Some(1.0e50);
            c.ts_stop.max_timestep_factor = 2.0;
            // `max_model_number = -1111`: no limit.
            c.max_model_number = None;
        },
    );
    turn_off_winds(model);
}

/// `turn_off_winds` (`star/private/relax.f90:3890-3902`).
pub(crate) fn turn_off_winds(model: &mut StarModel) {
    model.with_internal_controls_diff(
        "relax:turn_off_winds:l3890",
        "star/private/relax.f90:3890-3902",
        |c| {
            c.mass_change = 0.0;
            c.reimers_scaling_factor = 0.0;
            c.blocker_scaling_factor = 0.0;
            c.mix_wind.de_jager_scaling_factor = 0.0;
            c.mix_wind.van_loon_scaling_factor = 0.0;
            c.mix_wind.nieuwenhuijzen_scaling_factor = 0.0;
            c.vink_scaling_factor = 0.0;
            c.dutch_scaling_factor = 0.0;
            c.mix_wind.bjorklund_scaling_factor = 0.0;
            c.use_other_wind = false;
        },
    );
}

/// `do_internal_evolve` (`star/private/relax.f90:3905-4166`): evolves `model`
/// under the relax control overrides until a hook terminates the loop, then
/// restores the saved controls and clock when `restore_at_end` is set.
///
/// # Errors
/// Returns [`StarError`] when `before_evolve` fails, a step fails, or the
/// loop ends with a termination code other than `relax_finished_okay` or
/// `extras_check_model` (`ierr = -1` at `star/private/relax.f90:4144-4145`).
pub(crate) fn do_internal_evolve(
    model: &mut StarModel,
    hooks: &mut dyn RelaxHooks,
    restore_at_end: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let saved = SavedStuff::save(model);
    override_controls_for_relax(model);

    if model.doing_first_model_of_run {
        model.num_retries = 0;
        // `s% time = 0; s% star_age = 0` (`star/private/relax.f90:4029-4037`);
        // `time_old` is left alone. Keep `aux.rsp.time_sec` aligned when
        // `RSP_flag` is set.
        model.time_sec = 0.0;
        model.aux.rsp.time_sec = 0.0;
        model.star_age = 0.0;
        model.aux.step_hist.model_number_for_last_retry = 0;
        model.with_internal_controls_diff(
            "relax:zero_intervals",
            "star/private/relax.f90:4030",
            |c| {
                c.output.photo_interval = 0;
                c.output.profile_interval = 0;
                c.output.priority_profile_interval = 0;
            },
        );
    }
    // `pgstar_flag` (`star/private/relax.f90:4038-4050`): `SPYRES` runs
    // headless (`#147`).

    // Upstream returns `ierr` here without `restore_stuff`
    // (`star/private/relax.f90:4052-4056`).
    hooks.before_evolve(model)?;
    crate::io::phase_tap::relax_sub_current("before_evolve", model);

    model.aux.step_hist.termination_code = None;
    model.aux.doing_relax = true;
    // `s% need_to_setvars = .true.` (`star/private/relax.f90:4060`).
    model.aux.need_to_setvars = true;

    // Upstream `prepare_for_new_step` / `do_mesh` gates remeshing on
    // `okay_to_remesh` alone (`star/private/evolve.f90:1882, 1970`, #942).
    let do_remesh = model.controls.okay_to_remesh;
    let op_split_burn = model.controls.op_split_burn;
    let mut termination: Option<String> = None;
    let mut step_error: Option<StarError> = None;
    // `other_cgrav` and `other_alpha_mlt` run inside `set_hydro_vars`
    // (`star/private/hydro_vars.f90:525,572-579,763-776`), not once per step.
    crate::inlist::runner::install_star_aux_hooks(&*extras, model);
    loop {
        match star_evolve_step_outcome_checked(
            model,
            do_remesh,
            op_split_burn,
            true,
            extras,
            StepChecks::Relax(&mut *hooks),
        ) {
            Ok((_, Some(code))) => {
                termination = Some(code);
                break;
            }
            Ok((_, None)) => {}
            // `prepare_to_retry`/`prepare_to_redo` returned `terminate`
            // (`star/private/evolve.f90:2148-2277`).
            Err(StarError::Terminated { reason, .. }) => {
                termination = Some(reason);
                break;
            }
            Err(e) => {
                step_error = Some(e);
                break;
            }
        }

        // No between-step hydro/start-value refresh (`star/private/relax.f90:4067-4128`, #761);
        // next step's `do_struct_burn_mix` sets variables and `save_start_values`.
        match hooks.finish_model(model) {
            Ok(RelaxHookResult::KeepGoing) => {
                crate::io::phase_tap::relax_sub_current("step_done", model);
            }
            Ok(RelaxHookResult::Terminate(code)) => {
                crate::io::phase_tap::relax_sub_current("step_done", model);
                termination = Some(code);
                break;
            }
            // `if (result /= keep_going) exit evolve_loop`
            // (`star/private/relax.f90:4103-4104`): any other result ends the
            // relax without a termination code.
            Ok(
                RelaxHookResult::Redo { reason, .. }
                | RelaxHookResult::Retry(reason),
            ) => {
                termination = Some(reason);
                break;
            }
            Err(e) => {
                step_error = Some(e);
                break;
            }
        }
        // `finish_step` (`star/private/evolve.f90:2287-2387`) with history
        // and profiles off and no photo while relaxing: `need_to_update_history_now`
        // stays untouched (`do_history_file = .false.`) and
        // `doing_first_model_of_run = .false.` runs only when `finish_step`
        // is reached (`star/private/relax.f90:4101-4121`, `evolve.f90:2325-2366`).
        model.doing_first_model_of_run = false;
        // `finish_step` sets `s% result_reason = result_reason_normal`
        // (`star/private/evolve.f90:2316`).
        model.aux.step_hist.result_reason =
            crate::state::aux_hooks::ResultReason::Normal;

        // `if (associated(s% finish_relax_step))`: any result other than
        // `keep_going` exits the loop with the step's termination code, 0
        // (`star/private/relax.f90:4123-4126`, `evolve.f90:310`).
        if !matches!(
            extras.finish_relax_step(model),
            crate::inlist::runner::ExtrasDirective::KeepGoing
        ) {
            break;
        }
    }

    model.aux.doing_relax = false;
    // Matches `star/private/relax.f90:4141-4142`.
    model.aux.need_to_setvars = true;
    model.aux.st_start.have_st_start_info = false;
    let finished_okay = matches!(
        termination.as_deref(),
        Some(RELAX_FINISHED_OKAY | EXTRAS_CHECK_MODEL)
    );
    model.aux.step_hist.termination_code = None;

    // `if (associated(s% finished_relax)) call s% finished_relax(id)`
    // (`star/private/relax.f90:4149`).
    extras.finished_relax(model);

    crate::io::phase_tap::relax_sub_current("end_pre_restore", model);
    if restore_at_end {
        saved.restore(model);
    }

    if model.job.set_cumulative_energy_error_each_relax {
        model.aux.cumulative_energy_error =
            model.job.new_cumulative_energy_error;
    }

    model.dt = 0.0;
    model.dt_old = 0.0;
    // `timestep_hold = -100` and `model_number_for_last_retry = -100`
    // (`star/private/relax.f90:4159-4160`).
    model.aux.step_hist.timestep_hold = -100;
    model.aux.step_hist.model_number_for_last_retry = -100;
    crate::io::phase_tap::relax_sub_current("end_post_restore", model);

    if let Some(e) = step_error {
        return Err(e);
    }
    if finished_okay {
        Ok(())
    } else {
        Err(StarError::ConvergenceFailure(format!(
            "relax ended with termination code '{}' instead of \
             relax_finished_okay (star/private/relax.f90:4144-4145)",
            termination.as_deref().unwrap_or("none")
        )))
    }
}

/// `before_evolve_relax_num_steps` and `relax_num_steps_check_model`
/// (`star/private/relax.f90:3377-3419`).
struct RelaxNumSteps {
    num_steps: usize,
    max_timestep: f64,
}

impl RelaxHooks for RelaxNumSteps {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        let max_ts = self.max_timestep;
        let num_steps = self.num_steps;
        model.with_internal_controls_diff(
            "relax_num_steps:before_evolve",
            "star/private/relax.f90:3377-3419",
            |c| {
                c.ts_stop.max_timestep = max_ts;
                c.max_years_for_timestep = max_ts / SECYER;
                c.max_model_number = Some(num_steps);
            },
        );
        model.dt_next = model.controls.ts_stop.max_timestep;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `do_bare_bones_check_model` only gathers history values.
        if model.model_number >= self.num_steps {
            return Ok(RelaxHookResult::Terminate(String::from(
                RELAX_FINISHED_OKAY,
            )));
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_num_steps` (`star/private/relax.f90:3323-3374`): takes
/// `num_steps` steps with `dxdt_nuc_factor = 0`, winds off and the timestep
/// held at or below `max_timestep` (seconds; one year when `<= 0`), then
/// restores the controls, clock and `model_number`.
///
/// # Errors
/// Returns [`StarError`] when the relax fails.
pub fn do_relax_num_steps(
    model: &mut StarModel,
    num_steps: isize,
    max_timestep: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let Ok(num_steps) = usize::try_from(num_steps) else {
        return Ok(());
    };
    if num_steps == 0 {
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("num_steps", model);
    let max_timestep = if max_timestep <= 0.0 {
        SECYER
    } else {
        max_timestep
    };
    let max_model_number = model.controls.max_model_number;
    let model_number = model.model_number;
    let save_max_timestep = model.controls.ts_stop.max_timestep;
    let save_max_years_for_timestep = model.controls.max_years_for_timestep;
    let save_use_grad_t = model
        .controls
        .use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn;
    model.with_internal_controls_diff(
        "relax_num_steps:set_gradt",
        "star/private/relax.f90:3350",
        |c| c.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = false,
    );
    model.model_number = 0;
    let mut hooks = RelaxNumSteps {
        num_steps,
        max_timestep,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.model_number = model_number;
    model.with_internal_controls_diff(
        "relax_num_steps:restore",
        "star/private/relax.f90:3365",
        |c| {
            c.max_model_number = max_model_number;
            c.ts_stop.max_timestep = save_max_timestep;
            c.max_years_for_timestep = save_max_years_for_timestep;
            c.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn =
                save_use_grad_t;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `before_evolve_relax_to_radiative_core` and
/// `relax_to_radiative_core_check_model`
/// (`star/private/relax.f90:3475-3541`).
struct RelaxToRadiativeCore {
    /// `rpar(2)`, the smallest `conv_mx1_bot` seen so far.
    min_conv_mx1_bot: f64,
}

impl RelaxHooks for RelaxToRadiativeCore {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        // The `max_timestep` settings are commented out upstream
        // (`star/private/relax.f90:3484-3486`); reproduced, deferred #415.
        setup_before_relax(model);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `do_bare_bones_check_model` (`get_history_info`) and
        // `set_power_info` (`star/private/relax.f90:3510`).
        crate::state::core_boundaries::set_power_info(model)?;
        let ctx = crate::io::report::StepReportContext::compute_checked(model)?;
        let job = &model.job;
        // `s% L_nuc_burn_total/s% L_phot` with `L_nuc_burn_total =
        // power_nuc_burn` (`report.f90:112`) and `L_phot = L(1)/Lsun`
        // (`hydro_vars.f90:711`), the surface luminosity, not the
        // photosphere cell's (`star/private/relax.f90:3511`).
        let l_phot = model.lum[0] / spyres_const::L_SUN;
        if ctx.powers.power_nuc_burn / l_phot
            > job.pre_ms_check_radiative_core_lnuc_div_l_limit
        {
            return Ok(RelaxHookResult::Terminate(String::from(
                RELAX_FINISHED_OKAY,
            )));
        }
        let conv_mx1_bot = ctx.mix.conv_mx_q[1];
        if conv_mx1_bot < self.min_conv_mx1_bot {
            self.min_conv_mx1_bot = conv_mx1_bot;
        }
        if self.min_conv_mx1_bot < job.pre_ms_check_radiative_core_start
            && conv_mx1_bot > job.pre_ms_check_radiative_core_stop
        {
            return Ok(RelaxHookResult::Terminate(String::from(
                RELAX_FINISHED_OKAY,
            )));
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_to_radiative_core` (`star/private/relax.f90:3421-3473`): relaxes
/// a pre-main-sequence model until a radiative core starts to form or
/// $L_{\mathrm{nuc}}/L_{\mathrm{phot}}$ exceeds
/// `pre_ms_check_radiative_core_Lnuc_div_L_limit`. Skipped below
/// `pre_ms_check_radiative_core_min_mass`.
///
/// # Errors
/// Returns [`StarError`] when the relax fails.
pub(crate) fn do_relax_to_radiative_core(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let tap = crate::io::phase_tap::RelaxScope::enter("rad_core", model);
    if model.mstar / M_SUN < model.job.pre_ms_check_radiative_core_min_mass {
        tap.exit(model);
        return Ok(());
    }
    // `max_timestep = 1d3*secyer` fills `rpar(1)`, which the hooks never
    // read (`star/private/relax.f90:3447-3457`).
    let max_model_number = model.controls.max_model_number;
    let model_number = model.model_number;
    let save_max_timestep = model.controls.ts_stop.max_timestep;
    let save_max_years_for_timestep = model.controls.max_years_for_timestep;
    model.model_number = 0;
    let mut hooks = RelaxToRadiativeCore {
        min_conv_mx1_bot: 1.0e99,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.model_number = model_number;
    model.with_internal_controls_diff(
        "relax_to_radiative_core:restore",
        "star/private/relax.f90:3465",
        |c| {
            c.max_model_number = max_model_number;
            c.ts_stop.max_timestep = save_max_timestep;
            c.max_years_for_timestep = save_max_years_for_timestep;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `kind_of_relax` of `do_relax_uniform_omega`
/// (`star/private/star_private_def.f90`: `relax_to_new_omega`,
/// `relax_to_new_omega_div_omega_crit`, `relax_to_new_surface_rotation_v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelaxOmegaKind {
    /// Target $\Omega$ in $\mathrm{rad\,s^{-1}}$.
    NewOmega,
    /// Target $\Omega/\Omega_{\mathrm{crit,avg\,surf}}$.
    NewOmegaDivOmegaCrit,
    /// Target surface rotation velocity in $\mathrm{km\,s^{-1}}$.
    NewSurfaceRotationV,
}

/// `before_evolve_relax_omega`, `relax_omega_adjust_model` and
/// `relax_omega_check_model` (`star/private/relax.f90:1313-1391`).
struct RelaxOmega {
    kind: RelaxOmegaKind,
    /// `rpar(1)`.
    target_value: f64,
    /// `rpar(2)`, the surface $\Omega$ when the relax starts.
    starting_omega: f64,
    /// `ipar(1)`.
    starting_model_number: usize,
    /// `ipar(2)`.
    num_steps_to_use: usize,
}

impl RelaxHooks for RelaxOmega {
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
        crate::hydro::rotation::require_rotation_hooks(model)?;
        // `do_bare_bones_check_model` only gathers history values.
        let since_start =
            model.model_number as f64 - self.starting_model_number as f64;
        // `star/private/relax.f90:1354-1355`,
        // `star/make/relax.o:0x2fd5,0x2fd9`.
        let frac = f_max_mesa(
            f_min_mesa(since_start / self.num_steps_to_use as f64, 1.0),
            0.0,
        );
        let new_omega = match self.kind {
            RelaxOmegaKind::NewOmega => self.target_value,
            RelaxOmegaKind::NewOmegaDivOmegaCrit => {
                crate::hydro::rotation::set_i_rot(model, false);
                // `star/private/relax.f90:1360-1362`.
                crate::io::report::set_surf_avg_rotation_info(model);
                self.target_value * model.aux.surf_avg_rot.omega_crit
            }
            RelaxOmegaKind::NewSurfaceRotationV => {
                let phot = crate::io::report::cached_photosphere_info(model)?;
                self.target_value * 1.0e5 / (phot.r_rsun * RSUN)
            }
        };
        let this_step_omega =
            frac * new_omega + (1.0 - frac) * self.starting_omega;
        let &omega_surf = model.omega.first().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "relax_omega_check_model: empty omega reads omega(1) OOB \
                 (star/private/relax.f90:1373; #169, #1433)",
            ))
        })?;
        let result = if model.model_number
            > self.starting_model_number + self.num_steps_to_use + 50
            // `star/private/relax.f90:1373`, `star/make/relax.o:0x2ff7`
            // (`maxsd 1.0d-10, |new_omega|`).
            || (omega_surf - new_omega).abs()
                < 1.0e-4 * f_max_mesa(new_omega.abs(), 1.0e-10)
        {
            RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY))
        } else {
            RelaxHookResult::KeepGoing
        };
        // `set_uniform_omega` runs on the final step as well
        // (`star/private/relax.f90:1383-1389`).
        crate::init::relax::apply_uniform_rotation(model, this_step_omega);
        Ok(result)
    }
}

/// `do_relax_uniform_omega` (`star/private/relax.f90:1234-1310`): relaxes a
/// rotating model to a uniform $\Omega$ over `num_steps_to_relax_rotation`
/// steps with nuclear burning, mixing and angular-momentum mixing off, winds
/// off (`setup_before_relax`), and the timestep at most
/// `relax_omega_max_yrs_dt` years, setting a uniform $\Omega$ ramped
/// linearly from the starting surface value after every step.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `num_steps_to_relax_rotation <= 0`
/// (`ierr = -1`, `relax.f90:1279-1283`) and the [`StarError`] of a failed
/// relax.
pub(crate) fn do_relax_uniform_omega(
    model: &mut StarModel,
    kind: RelaxOmegaKind,
    target_value: f64,
    num_steps_to_relax_rotation: isize,
    relax_omega_max_yrs_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if !model.controls.rotation_flag {
        return Ok(());
    }
    if model.omega.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "do_relax_uniform_omega: omega length {} < nz {} \
             (star/private/relax.f90:1266-1274; #169, #1433)",
            model.omega.len(),
            model.nz
        )));
    }
    if model.omega[..model.nz].iter().all(|&w| w == target_value) {
        return Ok(());
    }
    let starting_omega = model.omega[0];
    let starting_model_number = model.model_number;
    let num_steps_to_use = match usize::try_from(num_steps_to_relax_rotation) {
        Ok(n) if n > 0 => n,
        _ => {
            return Err(StarError::InvalidInput(format!(
                "invalid num_steps_to_relax_rotation {num_steps_to_relax_rotation} \
                 (star/private/relax.f90:1279-1283)"
            )));
        }
    };
    let tap = crate::io::phase_tap::RelaxScope::enter("uniform_omega", model);

    let dxdt_nuc_factor = model.controls.dxdt_nuc_factor;
    let mix_factor = model.controls.mix_factor;
    let am_d_mix_factor = model.controls.mix_wind.am_d_mix_factor;
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    // `setup_before_relax` then sets `max_model_number = -1111` in
    // `before_evolve`, as upstream (`relax.f90:1292, 1320`, `:3885`).
    model.with_internal_controls_diff(
        "relax_uniform_omega:set",
        "star/private/relax.f90:1285-1295",
        |c| {
            c.dxdt_nuc_factor = 0.0;
            c.mix_factor = 0.0;
            c.mix_wind.am_d_mix_factor = 0.0;
            c.max_model_number = Some(num_steps_to_use + 1);
            c.max_years_for_timestep = relax_omega_max_yrs_dt;
        },
    );

    let mut hooks = RelaxOmega {
        kind,
        target_value,
        starting_omega,
        starting_model_number,
        num_steps_to_use,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    model.with_internal_controls_diff(
        "relax_uniform_omega:restore",
        "star/private/relax.f90:1300-1308",
        |c| {
            c.dxdt_nuc_factor = dxdt_nuc_factor;
            c.mix_factor = mix_factor;
            c.mix_wind.am_d_mix_factor = am_d_mix_factor;
            c.max_model_number = max_model_number;
            c.max_years_for_timestep = max_years_for_timestep;
        },
    );
    // `s% D_omega(1:s% nz) = 0; s% am_nu_rot(1:s% nz) = 0`
    // (`star/private/relax.f90:1307-1308`).
    let nz = model.nz;
    model.aux.rotmix.d_omega.resize(nz, 0.0);
    model.aux.rotmix.d_omega.fill(0.0);
    model.aux.am_nu_rot.resize(nz, 0.0);
    model.aux.am_nu_rot.fill(0.0);
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

#[cfg(test)]
#[path = "../unit_tests/inline/init_relax_driver.rs"]
mod tests;
