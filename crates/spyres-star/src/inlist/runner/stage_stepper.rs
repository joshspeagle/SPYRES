// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-stage evolution stepper (`StageStepper`, `run_inlist_stage`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::extras_traits::{
    install_star_aux_hooks, ExtrasDirective, StarExtras,
};
use super::helpers::{
    record_logs_step_with_extras, rel_run_e_err_exceeds_warn_limit,
    termination_code_string_okay_opt, virial_thm_rel_err_exceeds_warn_limit,
    write_mod_to_path, write_photo_to_case_dir, write_pulse_data_to_case_dir,
    StageCounters, StageRunReport, StarLogsOptions,
};
use crate::controls::StarError;
use crate::evolve::evolve::star_evolve_step;
use crate::evolve::termination::{do_check_limits, LimitCheckOutcome};
use crate::init::job_init::InitModelOutcome;
use crate::init::rn_parser::MultiStarsJob;
use crate::inlist::parser::{InlistBundle, InlistLoadOptions};
use crate::io::history_cols_legacy::{extract_history_row, HistoryRow};
use crate::io::logs_writer::StarLogsWriter;
use crate::io::model_io::{
    compute_photo_checksum, load_photo_bytes, write_photo_bytes,
};
use crate::state::aux_hooks::ResultReason;
use crate::state::model::StarModel;

/// Executes a single `inlist` stage on `model`, stepping until either a
/// built-in `&controls` termination limit, an [`ExtrasDirective::Terminate`],
/// or `max_steps_cap` is reached.
///
/// # Errors
/// Returns [`StarError`] if a step fails to converge after all retries or if
/// saving the final `.mod` file fails.
pub fn run_inlist_stage(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
) -> Result<StageRunReport, StarError> {
    run_inlist_stage_with_logs(model, bundle, extras, max_steps_cap, None)
}

/// Executes a single `inlist` stage on `model`, optionally streaming incremental
/// MESA-format `LOGS/history.data`, `LOGS/profileN.data`, and `LOGS/profiles.index`
/// through `logs_writer` (`#163`).
///
/// # Errors
/// Returns [`StarError`] if step evolution, log emission, or final `.mod` saving fails.
pub fn run_inlist_stage_with_logs(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
    logs_writer: Option<&mut StarLogsWriter>,
) -> Result<StageRunReport, StarError> {
    let (rep, _) = run_inlist_stage_with_logs_inner(
        model,
        bundle,
        extras,
        max_steps_cap,
        logs_writer,
    )?;
    Ok(rep)
}

/// One star's evolve loop, split as upstream's `run1_star` drives it
/// (`star/job/run_star_support.f90`): [`StageStepper::begin`] is the set-up
/// before the loop, each [`StageStepper::step`] is one `do_evolve_one_step`
/// (`:176-275`), and [`StageStepper::finish`] is the end of the run
/// (`after_evolve_loop` and the termination saves). A driver that interleaves
/// several stars (`star/job/multi_stars_extras.inc`) calls `step` on each in
/// turn; [`run_inlist_stage_with_logs_inner`] calls it until it stops.
pub(crate) struct StageStepper<'a> {
    bundle: &'a InlistBundle,
    _net_dir_guard: crate::micro::micro::NetSearchDirGuard,
    t0: Instant,
    max_steps_cap: Option<usize>,
    cap: usize,
    iterations: usize,
    done: bool,
    init_hr: HistoryRow,
    steps_taken: usize,
    total_newton_iterations: usize,
    total_retries: usize,
    history_rows: Vec<HistoryRow>,
    termination_code: String,
    termination_code_is_set: bool,
    terminated_by_extras: bool,
    last_default_photo_model: Option<usize>,
    /// The photo words the LOGS writer owns, as of the last step.
    photo_ctx: crate::io::photo_mesa_build::MesaPhotoContext,
    termination_saves_done: bool,
}

impl<'a> StageStepper<'a> {
    /// Set-up before the evolve loop.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn begin(
        model: &mut StarModel,
        bundle: &'a InlistBundle,
        extras: &mut dyn StarExtras,
        max_steps_cap: Option<usize>,
        mut logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<Self, StarError> {
        let net_dir_guard =
            crate::micro::micro::NetSearchDirGuard::new(&bundle.case_dir);
        model.aux.step_hist.history_interval_override = logs_writer
            .as_deref()
            .and_then(StarLogsWriter::history_interval_override);
        if logs_writer.is_none() && model.controls.colors.use_colors {
            let _ = crate::io::history::load_star_colors_context(
                model,
                Some(&bundle.case_dir),
            )?;
        }
        install_star_aux_hooks(extras, model);
        crate::inlist::runner::check_if_want_to_stop_warnings(
            model,
            Some(&bundle.case_dir),
        );
        let t0 = Instant::now();

        // `steps_to_take_before_terminate` set `max_model_number` in
        // `do_star_job_controls_after` (`star/job/run_star_support.f90:
        // 2013-2019`); MESA still enters `do_evolve_one_step` at least once
        // (`:108-116`), stopping via `do_check_limits`.
        let cap = max_steps_cap.unwrap_or_else(|| {
            let min_job_cap = if model.job.steps_to_take_before_terminate >= 0 {
                (model.job.steps_to_take_before_terminate as usize)
                    .saturating_add(1)
            } else {
                0
            };
            50_000_usize.max(min_job_cap)
        });
        // `start_run1_star` (`star/job/run_star_support.f90:167-171`): a
        // new run starts without timing.
        model.aux.timing = crate::state::timing::StarTiming::default();
        let init_hr = extract_history_row(model)?;
        let mut stepper = Self {
            bundle,
            _net_dir_guard: net_dir_guard,
            t0,
            max_steps_cap,
            cap,
            iterations: 0,
            done: false,
            init_hr,
            steps_taken: 0,
            total_newton_iterations: 0,
            total_retries: 0,
            history_rows: Vec::new(),
            termination_code: String::from("max_steps_cap"),
            termination_code_is_set: true,
            terminated_by_extras: false,
            last_default_photo_model: None,
            photo_ctx: crate::io::photo_mesa_build::MesaPhotoContext::default(),
            termination_saves_done: false,
        };
        // A restart star brings the photo words of the run's output
        // bookkeeping (`star/private/photo_in.f90:162-166, 196, 242-277`).
        if let Some(ctx) = model.aux.restart_photo.take() {
            if let Some(lw) = logs_writer.as_deref_mut() {
                lw.restore_photo_context(&ctx);
            }
            stepper.photo_ctx = ctx;
        }
        if cap == 0 {
            let was_first_model = model.doing_first_model_of_run;
            model.aux.step_hist.result_reason = ResultReason::Normal;
            if let LimitCheckOutcome::Terminate { code, .. } =
                do_check_limits(model, None, was_first_model)?
            {
                crate::evolve::evolve::apply_get_history_info(
                    model, true, &*extras,
                )?;
                model.aux.step_hist.result_reason =
                    if code == "exceeded max abs rel_run_E_err" {
                        ResultReason::AbsRelRunEErr
                    } else {
                        ResultReason::Normal
                    };
                stepper.termination_code_is_set = !code.trim().is_empty();
                stepper.termination_code = code;
            }
            let is_normal_term =
                model.aux.step_hist.result_reason == ResultReason::Normal;
            if is_normal_term {
                model.aux.step_hist.need_to_update_history_now = true;
            }
            if let Some(lw) = logs_writer {
                record_logs_step_with_extras(
                    lw,
                    model,
                    extras,
                    was_first_model,
                    true,
                    is_normal_term,
                )?;
                lw.update_photo_context(&mut stepper.photo_ctx)?;
            }
            model.doing_first_model_of_run = false;
            stepper.done = true;
        }
        Ok(stepper)
    }

    fn prepare_photo_ctx(
        &mut self,
        model: &StarModel,
        extras: &mut dyn StarExtras,
    ) -> Result<(), StarError> {
        self.photo_ctx.other_photo_records = extras.other_photo_write(model)?;
        self.photo_ctx.extra_info = extras.extra_info(model)?;
        self.photo_ctx.ixtra = model.aux.step_hist.ixtra.to_vec();
        self.photo_ctx.xtra = model.aux.step_hist.xtra.to_vec();
        self.photo_ctx.lxtra = model.aux.step_hist.lxtra.to_vec();
        Ok(())
    }

    /// Whether the loop has stopped (`continue_evolve_loop = .false.`).
    pub(crate) fn is_done(&self) -> bool {
        self.done
    }

    /// The termination code so far (`max_steps_cap` while running).
    #[cfg(test)]
    pub(crate) fn termination_code(&self) -> &str {
        &self.termination_code
    }

    fn set_termination_code(&mut self, code: String, is_set: bool) {
        self.termination_code = code;
        self.termination_code_is_set = is_set;
    }

    /// Records a termination requested by the extras hook `hook`.
    ///
    /// A hook that returns `terminate` without assigning
    /// `s% termination_code` leaves it 0: MESA prints no code and
    /// `termination_code_string_okay` is `.true.`
    /// (`star/job/run_star_support.f90:830-831`). The code then stays unset
    /// for the termination saves, and the stage report names the hook so
    /// the harness can match it to the manifest's `required_termination`
    /// (`hook_without_code` in `mesa_termination_exceptions.toml`).
    fn set_extras_termination(
        &mut self,
        hook: &str,
        reason: String,
        is_set: bool,
    ) {
        let label = if !is_set && reason.trim().is_empty() {
            hook.to_string()
        } else {
            reason
        };
        self.set_termination_code(label, is_set);
        self.terminated_by_extras = true;
    }

    fn stop(&mut self) -> bool {
        self.done = true;
        true
    }

    /// One pass of the evolve loop (`do_evolve_one_step`); returns `true`
    /// when the loop stops.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn step(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        mut logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<bool, StarError> {
        if self.done {
            return Ok(true);
        }
        if self.iterations == self.cap {
            return Ok(self.stop());
        }
        self.iterations += 1;
        // Step dump with a selected stage: stop once its window is done.
        if crate::io::stepdump::stop_after_window() {
            model.aux.step_hist.result_reason = ResultReason::Normal;
            self.set_termination_code(
                String::from("stepdump_window_done"),
                true,
            );
            return Ok(self.stop());
        }
        model.aux.step_hist.result_reason = ResultReason::Normal;
        // `before_step_loop` (`star/job/run_star_support.f90:527-543`).
        let first_model_for_timing = model.job.first_model_for_timing;
        model.aux.timing.before_step_loop_start(
            i64::try_from(model.model_number).unwrap_or(i64::MAX),
            first_model_for_timing,
        );
        // Garbage collection (`star/job/run_star_support.f90:545-561`):
        // every `num_steps_for_garbage_collection` models upstream calls
        // `star_do_garbage_collection`, `eos_shutdown` then `eos_init`
        // (`star/private/init.f90:1218-1230`), which frees the loaded EOS
        // tables; they are read again from the same files when next needed,
        // so the values the star sees do not change. SPYRES keeps the data
        // and clears only the loaded flags that `report_garbage_collection`
        // counts.
        before_step_garbage_collection(model)?;
        // `s% center_ye` from the last `do_report` (`star/private/report.f90:
        // 188`), read by `before_step_loop` at `:613` after the surface,
        // fallback and center removals have changed the model.
        let center_ye_at_report =
            crate::io::report::center_value(model, &model.ye)?;
        // `before_step_loop` (`star/job/run_star_support.f90:567-577`)
        // runs before `extras_start_step` (`:191-194`).
        if model.job.enable_adaptive_network {
            crate::micro::adjust_net::check_adjust_net_with_extras(
                model,
                &self.bundle.case_dir,
                extras,
            )?;
        }
        // `run_star_support.f90:579-582`.
        if model.job.auto_extend_net {
            crate::micro::extend_net::extend_net_with_extras(
                model,
                &self.bundle.case_dir,
                extras,
            )?;
        }
        // `before_step_loop` (`star/job/run_star_support.f90:584-594`).
        // On the `use_other_remove_surface` arm upstream does not check
        // `ierr` after the cut or `do_remove_surface`; both errors are
        // returned here (#1712).
        if model.controls.use_other_remove_surface {
            // `failed('other_remove_surface', ierr)` returns
            // (`run_star_support.f90:586`).
            let j = extras.other_remove_surface(model)?;
            if j > 0 {
                // `call star_remove_surface_at_cell_k(s% id, j, ierr)`
                // (`run_star_support.f90:587-589`).
                crate::mesh::remove_surface_cut::remove_surface_at_cell_k(
                    model,
                    j,
                    Some(self.bundle.case_dir.as_path()),
                    extras,
                )?;
            }
        }
        // `call do_remove_surface(id, s, ierr)` (`run_star_support.f90:590,
        // 592`).
        {
            let job = model.job.clone();
            crate::init::job_init::do_remove_surface(
                model,
                &job,
                &self.bundle.case_dir,
                extras,
            )?;
        }
        // `before_step_loop` (`star/job/run_star_support.f90:596-599`).
        if model.job.remove_fallback_at_each_step {
            crate::mesh::remove_center::do_remove_fallback(model, extras)?;
        }
        before_step_loop_tail(model, extras, center_ye_at_report)?;
        // `before_step_loop` (`star/job/run_star_support.f90:636-640`):
        // reset cumulative energy error before each step while `star_age`
        // is below `set_cumulative_energy_error_each_step_if_age_less_than`,
        // printing the reset every `terminal_interval` models.
        if model.star_age
            < model
                .job
                .set_cumulative_energy_error_each_step_if_age_less_than
        {
            let ti = i64::try_from(model.controls.output.terminal_interval)
                .unwrap_or(i64::MAX);
            if ti == 0 {
                // `mod(model_number, 0)` is an integer division by zero.
                return Err(StarError::InvalidInput(String::from(
                    "terminal_interval = 0: upstream evaluates \
                     mod(model_number, terminal_interval) here \
                     (star/job/run_star_support.f90:637, #169)",
                )));
            }
            let mn = i64::try_from(model.model_number).unwrap_or(i64::MAX);
            if mn % ti == 0 {
                println!(
                    "{}",
                    before_step_fmt1(
                        "cumulative_energy_error reset to",
                        &[model.job.new_cumulative_energy_error],
                    )
                );
            }
            model.aux.cumulative_energy_error =
                model.job.new_cumulative_energy_error;
        }
        // The end of `before_step_loop` (`star/job/run_star_support.f90:
        // 642-655`).
        model.aux.timing.before_step_loop_end();
        match extras.extras_start_step(model) {
            ExtrasDirective::Terminate(reason) => {
                let is_set = !reason.trim().is_empty();
                self.set_extras_termination(
                    "extras_start_step",
                    reason,
                    is_set,
                );
                return Ok(self.stop());
            }
            ExtrasDirective::TerminateBlank => {
                self.set_termination_code(String::new(), true);
                self.terminated_by_extras = true;
                return Ok(self.stop());
            }
            ExtrasDirective::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
            // Any result other than `keep_going` ends the evolve loop before
            // the step loop, with no retry or redo and no termination code
            // (`star/job/run_star_support.f90:194-198`).
            ExtrasDirective::Retry | ExtrasDirective::Redo => {
                // `s% termination_code` stays 0 (unset).
                self.set_termination_code(String::new(), false);
                self.terminated_by_extras = true;
                return Ok(self.stop());
            }
            ExtrasDirective::KeepGoing => {}
        }
        // `stop_is_requested(s)` at the top of `step_loop`
        // (`star/job/run_star_support.f90:204-208`): `result = terminate`
        // before any step.
        if crate::init::run_star_support_extra::stop_is_requested(
            model.model_number,
            &model.job.stop_if_this_file_exists,
            &self.bundle.case_dir,
        ) {
            return self.terminate_without_step(model, extras, logs_writer);
        }
        // `other_cgrav` and `other_alpha_mlt` run from the installed
        // `model.aux` handles inside `set_hydro_vars` (`set_cgrav`,
        // `star/private/hydro_vars.f90:525,763-776`; `other_alpha_mlt`,
        // `star/private/hydro_vars.f90:572-579`); `set_cgrav` also runs at the
        // start of the step with `rotation_flag` or `RSP_flag`
        // (`star/private/evolve.f90:340-341, 583-586`).

        // Read every step, as upstream does: `okay_to_remesh` in
        // `prepare_for_new_step` and `do_mesh` (`star/private/evolve.f90:1882,
        // 1970`, #942) and `op_split_burn` in `do_struct_burn_mix`
        // (`struct_burn_mix.f90:82,100`). Extras and `star_read_controls` may
        // change them between steps.
        let do_remesh = model.controls.okay_to_remesh;
        let op_split_burn = model.controls.op_split_burn;
        // Capture `doing_first_model_of_run` before `finalize_accepted_step`
        // clears it so `do_check_limits` (`phase_of_evolution`) and history/
        // profile cadence (`need_to_save_history_now`) match MESA
        // (`evolve.f90:723,2318-2366`, `history.f90:65-80`).
        model.aux.step_hist.history_interval_override = logs_writer
            .as_deref()
            .and_then(StarLogsWriter::history_interval_override);
        if model.controls.rsp_flag {
            // Where the `RSP` step writes `LINA_*.data`, the work-integral
            // file and the map (`star/private/rsp.f90:519, 885`).
            model.aux.rsp.case_dir = Some(self.bundle.case_dir.clone());
            model.aux.rsp.log_dir = logs_writer
                .as_deref()
                .filter(|lw| !lw.is_explicit_history_file())
                .map(|lw| lw.log_dir().to_path_buf());
        }
        let (step_rep, check_term_opt) =
            match crate::evolve::evolve::star_evolve_step_outcome_checked(
                model,
                do_remesh,
                op_split_burn,
                true,
                extras,
                crate::evolve::evolve::StepChecks::RunStage(
                    &self.bundle.case_dir,
                ),
            ) {
                Ok(pair) => pair,
                // `star_evolve_step` returned `terminate`: `step_loop` is
                // left, `after_step_loop` runs with `result = terminate`,
                // and `terminate_normal_evolve_loop` follows when
                // `result_reason` is still normal
                // (`star/job/run_star_support.f90:230-258`).
                Err(StarError::Terminated { reason, .. }) => {
                    let is_set = !reason.trim().is_empty()
                        || model.aux.step_hist.termination_code.is_some();
                    self.set_termination_code(reason, is_set);
                    return self.finish_terminated_step_loop(
                        model,
                        extras,
                        logs_writer,
                    );
                }
                // `prepare_to_retry` returns `terminate` once `retry_cnt`
                // passes `retry_limit` and sets no `termination_code`
                // (`star/private/evolve.f90:2214-2217`; the `dt` floor branch
                // at `:2240-2246` does set one). `do_evolve_one_step` then
                // leaves `step_loop` with `continue_evolve_loop = .false.`
                // (`star/job/run_star_support.f90:230-233`), runs
                // `after_step_loop` with `result = terminate`, which only
                // calls `extras_finish_step` once more and discards its
                // result (`:734-737`), and returns with `ierr = 0`.
                // `terminate_normal_evolve_loop` (final history row via
                // `star_finish_step`, profile, termination photo and model,
                // `do_saves`; `:768-845`) runs only when `result_reason` is
                // still normal (`:254-258`). It is normal after
                // `prepare_for_new_try` (`evolve.f90:2007, 2016`) unless the
                // failed try set another reason: solver, timestep, mesh and
                // ierr retries do (`struct_burn_mix.f90:600`,
                // `timestep.f90:47`, `adjust_mesh.f90`), so for them this arm
                // ends the stage with no writes. The retries that leave it
                // normal are `extras_check_model` returning `retry`
                // (`run_star_support.f90:212`), the implicit-wind forced
                // retry and the `R_center < 0` retry (`evolve.f90:571-576`):
                // `star_evolve_step` turns those into a normal terminate
                // from the state the failed try left (the `Ok` arm above),
                // with the `*_old` arrays rewritten from the `prev_mesh_*`
                // model under `restore_mesh_on_retry` (`evolve.f90:2190-2209`).
                // `run1_star` then calls `after_evolve_loop` (`:118`). Read
                // from the Fortran, not measured on a MESA run.
                Err(StarError::StepFailure(info))
                    if info.retry_limit_exhausted =>
                {
                    self.set_termination_code(String::new(), false);
                    return self.finish_terminated_step_loop(
                        model,
                        extras,
                        logs_writer,
                    );
                }
                Err(e) => return Err(e),
            };
        self.steps_taken += 1;
        self.total_newton_iterations += step_rep.iterations;
        self.total_retries += step_rep.retries;

        // `after_step_loop` (`star/job/run_star_support.f90:678-687`).
        model.aux.timing.after_step_loop_start();
        // `after_step_loop` (`star/job/run_star_support.f90:689-692`):
        // reset `cumulative_energy_error` before `rel_run_E_err` checks,
        // `extras_finish_step`, and history/profile output.
        set_cumulative_energy_error_at_step(model);
        after_step_loop_energy_checks(model)?;

        let in_step_termination = model.aux.step_hist.termination_code.clone();
        // Upstream `after_step_loop` invokes `extras_finish_step` before
        // `star_finish_step` clears `s% doing_first_model_of_run`
        // (`star/job/run_star_support.f90:733-744`, `star/private/evolve.f90:2366`),
        // and `record_logs_step_with_extras` runs before `star_finish_step` clears
        // it below (unless an internal relax/cut inside `extras_finish_step`
        // already cleared it).
        let finish_dir = extras.extras_finish_step(model);
        // History and profiles are written from the variables the step
        // left (`set_final_vars`, `star/private/hydro_vars.f90:91-164`):
        // `after_step_loop` (`star/job/run_star_support.f90:662-765`) and
        // `star_finish_step` do not modify `mstar_start` or pack/save start
        // values between steps (`#761`), so `mlt_vc` and mixing keep step-end state.
        let hr = extract_history_row(model)?;
        self.history_rows.push(hr);

        let mut will_terminate = false;
        if let Some(code) = in_step_termination {
            self.set_termination_code(code, true);
            will_terminate = true;
        } else if let Some(code) = check_term_opt {
            let is_set = !code.trim().is_empty()
                || model.aux.step_hist.termination_code.is_some();
            will_terminate = true;
            // A retry exhaustion ends with no termination code and is not a
            // termination by `extras_check_model` (`evolve.f90:2214-2217`).
            if step_rep.retry_limit_exhausted {
                self.set_termination_code(code, is_set);
                self.terminated_by_extras = false;
            } else {
                self.set_extras_termination("extras_check_model", code, is_set);
            }
        }
        match finish_dir {
            ExtrasDirective::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
            // `after_step_loop` skips `star_finish_step` for any result but
            // `keep_going`; `do_evolve_one_step` then writes three lines and
            // ends the evolve loop with `ierr = 0`, so `after_evolve_loop`
            // runs as for any other end (`star/job/run_star_support.f90:
            // 740, 246-252`; `redo = 1`, `retry = 2`,
            // `star_data/public/star_data_def.inc:18-21`).
            ExtrasDirective::Retry | ExtrasDirective::Redo => {
                use crate::solver::progress::{fmt1, fmt2};
                let result = if matches!(finish_dir, ExtrasDirective::Redo) {
                    1
                } else {
                    2
                };
                println!(
                    "{}",
                    fmt2(
                        "ERROR in result value in run_star_extras: model",
                        i64::try_from(model.model_number).unwrap_or(i64::MAX),
                        &[],
                    )
                );
                println!(
                    "{}",
                    fmt1(
                        "extras_finish_step must return keep_going or terminate",
                        &[],
                    )
                );
                println!("{}", fmt2("result", result, &[]));
                if !will_terminate {
                    self.set_termination_code(String::new(), false);
                }
                return Ok(self.stop());
            }
            ExtrasDirective::Terminate(reason) => {
                if !will_terminate {
                    let is_set = !reason.trim().is_empty();
                    self.set_extras_termination(
                        "extras_finish_step",
                        reason,
                        is_set,
                    );
                    will_terminate = true;
                }
            }
            ExtrasDirective::TerminateBlank => {
                if !will_terminate {
                    self.set_termination_code(String::new(), true);
                    will_terminate = true;
                    self.terminated_by_extras = true;
                }
            }
            ExtrasDirective::KeepGoing => {}
        }
        let is_last_cap_step = self.steps_taken == self.cap;
        let is_terminating = will_terminate || is_last_cap_step;
        // Upstream tests `s% result_reason == result_reason_normal`
        // (`star/job/run_star_support.f90:254`).
        let is_normal_step_end = !is_terminating
            || model.aux.step_hist.result_reason == ResultReason::Normal;
        if will_terminate && is_normal_step_end {
            // `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:254-258, 768-788`):
            // runs `star_pick_next_timestep` after `extras_finish_step`, sets
            // `need_to_update_history_now = .true.`, saves profile/history,
            // and calls `star_finish_step`. Abnormal terminations skip all of
            // these (`:254`).
            crate::evolve::evolve::pick_next_timestep_after_terminate(
                model, extras,
            )?;
            model.aux.step_hist.need_to_update_history_now = true;
        }
        if let Some(lw) = logs_writer.as_deref_mut() {
            // `extras_finish_step` runs before `star_finish_step` in upstream
            // MESA (`star/job/run_star_support.f90:733-744`): `doing_first_model_of_run`,
            // `need_to_update_history_now`, and `need_to_set_history_names_etc`
            // already reflect any in-hook relax, `do_relax_to_star_cut`, or
            // trace-history evaluation (`evolve.f90:1942, 2325-2366`,
            // `history.f90:312-313, 499`, `remove_shells.f90:1384`).
            record_logs_step_with_extras(
                lw,
                model,
                extras,
                model.doing_first_model_of_run,
                is_terminating,
                is_normal_step_end,
            )?;
            lw.update_photo_context(&mut self.photo_ctx)?;
        }
        // `star_finish_step` (`star/private/evolve.f90:2340-2366`) runs when
        // `after_step_loop` remains `keep_going` (`run_star_support.f90:740-744`)
        // or inside `terminate_normal_evolve_loop` (`:787`), not on abnormal
        // termination (`result_reason /= result_reason_normal`, `:254`).
        // Periodic restart photo output belongs to `star_finish_step`, so
        // abnormal terminations skip both clearing `doing_first_model_of_run`
        // and writing periodic photos.
        if !will_terminate || is_normal_step_end {
            model.doing_first_model_of_run = false;
            let photo_interval = model.controls.output.photo_interval;
            let save_call = model.controls.misc.solver_save_photo_call_number;
            // `will_do_photo` (`star/private/evolve.f90:2340-2348`).
            let will_do_photo = !model.aux.doing_relax
                && ((photo_interval > 0
                    && model
                        .model_number
                        .is_multiple_of(photo_interval as usize))
                    || (save_call > 0
                        && i64::try_from(model.solver_call_number)
                            .is_ok_and(|n| n == save_call - 1)));
            if will_do_photo {
                // `call s% other_photo_write(s% id, iounit)`
                // (`star/private/photo_out.f90:168`).
                self.prepare_photo_ctx(model, extras)?;
                write_photo_to_case_dir(
                    model,
                    &self.bundle.case_dir,
                    "",
                    &self.photo_ctx,
                )?;
                self.last_default_photo_model = Some(model.model_number);
            }
        }
        if will_terminate {
            // `terminate_normal_evolve_loop` ends with `do_saves`
            // (`star/job/run_star_support.f90:254-258, 823`), inside this
            // step and before `after_evolve_loop`.
            self.termination_saves(model, extras, logs_writer)?;
            return Ok(self.stop());
        }
        // `update_pgstar_plots` after `star_finish_step` returned
        // `keep_going` (`star/job/run_star_support.f90:746-750`): its
        // `update_pgstar_data` gathers this model's history row into
        // `pgstar_hist_vals` (`star/private/pgstar_full.f90:1572-1614`, `#1796`),
        // after the photo `star_finish_step` wrote. Graphical plot rendering
        // remains headless (`#173`).
        if model.job.pgstar_flag {
            if let Some(lw) = logs_writer.as_deref_mut() {
                lw.update_pgstar_history_row(model, extras)?;
            } else {
                model.aux.step_hist.history_data_model_number =
                    model.model_number as i64;
                model.update_pgstar_extra_profile_cols(extras);
            }
        }
        // `adjust_tau_factor`, `do_rotation_near_zams` and `do_rotation`
        // after `star_finish_step` returned `keep_going`
        // (`star/job/run_star_support.f90:752-763`).
        crate::controls::job_rotation::after_step_rotation_and_tau(
            model, extras,
        )?;
        // `call do_saves(id, ierr)` once the step returned `keep_going`
        // (`star/job/run_star_support.f90:262-263`).
        self.do_saves(model, extras, logs_writer)?;
        // `star/job/run_star_support.f90:266-273`.
        model.aux.timing.evolve_one_step_end();
        Ok(false)
    }

    /// `after_step_loop` with `result = terminate` and then
    /// `terminate_normal_evolve_loop` when `step_loop` is left before a step
    /// (`star/job/run_star_support.f90:230-258, 662-765, 768-845`): the
    /// energy reset and warnings, `extras_finish_step` once more with its
    /// result discarded, `star_pick_next_timestep`, the final profile and
    /// history row through `star_finish_step`, and the termination saves at
    /// the end of the run. No termination code is set.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn terminate_without_step(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<bool, StarError> {
        self.set_termination_code(String::new(), false);
        self.finish_terminated_step_loop(model, extras, logs_writer)
    }

    /// `step_loop` left with `result = terminate`: `after_step_loop`
    /// (`star/job/run_star_support.f90:662-765`) resets the energy error,
    /// checks and warns, and calls `extras_finish_step` once more with its
    /// result discarded (`:734-737`); `star_finish_step` does not run. When
    /// `result_reason` is still normal, `terminate_normal_evolve_loop`
    /// (`:254-258, 768-845`) follows: `star_pick_next_timestep`, the final
    /// profile and history row through `star_finish_step`, and the
    /// termination saves. The termination code is set by the caller.
    ///
    /// # Errors
    /// Propagates the energy check, logging and save errors.
    fn finish_terminated_step_loop(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        mut logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<bool, StarError> {
        model.aux.timing.after_step_loop_start();
        set_cumulative_energy_error_at_step(model);
        after_step_loop_energy_checks(model)?;
        let _ = extras.extras_finish_step(model);
        if model.aux.step_hist.result_reason != ResultReason::Normal {
            return Ok(self.stop());
        }
        crate::evolve::evolve::pick_next_timestep_after_terminate(
            model, extras,
        )?;
        model.aux.step_hist.need_to_update_history_now = true;
        if let Some(lw) = logs_writer.as_deref_mut() {
            record_logs_step_with_extras(
                lw,
                model,
                extras,
                model.doing_first_model_of_run,
                true,
                true,
            )?;
            lw.update_photo_context(&mut self.photo_ctx)?;
        }
        model.doing_first_model_of_run = false;
        // `terminate_normal_evolve_loop`'s `do_saves` (`:823`).
        self.termination_saves(model, extras, logs_writer)?;
        Ok(self.stop())
    }

    /// `do_saves` (`star/job/run_star_support.f90:1260-1298`): the model,
    /// photo, pulsation data and profile requested for this model number,
    /// each with its line.
    fn do_saves(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<(), StarError> {
        let mn = i64::try_from(model.model_number).unwrap_or(i64::MAX);
        let case_dir = self.bundle.case_dir.clone();
        if i64::try_from(model.job.save_model_number).is_ok_and(|n| n == mn) {
            let fname = model.job.save_model_filename.trim_end().to_owned();
            write_mod_to_path(model, &case_dir.join(&fname))?;
            println!(" model saved to {fname}");
        }
        if i64::try_from(model.job.save_photo_number).is_ok_and(|n| n == mn) {
            let fname = model.job.save_photo_filename.trim_end().to_owned();
            // A blank name is the periodic photo, which `star_finish_step`
            // may already have written for this model.
            if !fname.is_empty()
                || self.last_default_photo_model != Some(model.model_number)
            {
                // `star/private/photo_out.f90:168`.
                self.prepare_photo_ctx(model, extras)?;
                write_photo_to_case_dir(
                    model,
                    &case_dir,
                    &fname,
                    &self.photo_ctx,
                )?;
                if fname.is_empty() {
                    self.last_default_photo_model = Some(model.model_number);
                }
            }
            if !fname.is_empty() {
                println!(" photo saved to {fname}");
            }
        }
        if model.job.save_pulse_data_for_model_number == mn {
            let fname =
                model.job.save_pulse_data_filename.trim_end().to_owned();
            write_pulse_data_to_case_dir(model, &case_dir, &fname)?;
            println!(" pulsation data saved to {fname}");
        }
        if model.job.profile_model_number == mn {
            println!("save profile for model number{:>7}", model.model_number);
            if let Some(lw) = logs_writer {
                let hdr = extras.extra_profile_header_items(model)?;
                let cols = extras.extra_profile_columns(model)?;
                lw.save_profile_now(model, &hdr, &cols, 3)?;
            }
        }
        Ok(())
    }

    /// End of the run: `after_evolve_loop`, then the termination saves
    /// ([`Self::termination_saves`]) unless a driver already ran them in the
    /// star's step.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn finish(
        self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
    ) -> Result<(StageRunReport, bool), StarError> {
        self.finish_inner(model, extras, true)
    }

    /// End of the run of a star whose evolve loop a driver stopped before the
    /// star terminated (`do_run_multi_stars`, `star/job/
    /// multi_stars_extras.inc:91-101`): `result_reason = forced_stop`, then
    /// `after_evolve_loop` only. The termination saves belong to
    /// `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:
    /// 770-825`), which such a star never reaches.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn finish_forced_stop(
        mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
    ) -> Result<(StageRunReport, bool), StarError> {
        model.aux.step_hist.result_reason = ResultReason::ForcedStop;
        self.set_termination_code(String::from("forced_stop"), true);
        self.finish_inner(model, extras, false)
    }

    /// The saves of `terminate_normal_evolve_loop` (`star/job/
    /// run_star_support.f90:768-825`) for a stopped star: the termination
    /// photo, model and pulsation data. `do_run_multi_stars` reaches them
    /// inside the star's step, when `do_evolve_one_step` returns `terminate`
    /// with a normal result (`:252-257`), before `after_evolve_loop` runs for
    /// every star at the end of the run (`star/job/
    /// multi_stars_extras.inc:91-101`). [`Self::finish`] runs them after
    /// `extras_after_evolve` unless they already ran. A no-op after an
    /// abnormal termination, whose result is not normal, or on a second call.
    ///
    /// # Errors
    /// As [`run_inlist_stage_with_logs`].
    pub(crate) fn termination_saves(
        &mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        logs_writer: Option<&mut StarLogsWriter>,
    ) -> Result<(), StarError> {
        if self.termination_saves_done
            || model.aux.step_hist.result_reason != ResultReason::Normal
        {
            return Ok(());
        }
        self.termination_saves_done = true;
        // `show_retry_counts_when_terminate` and
        // `show_timestep_limit_counts_when_terminate`, before `do_saves`
        // (`star/job/run_star_support.f90:807-822`).
        let show = |counts: &[usize], suffix: &str| {
            let sh = &model.aux.step_hist;
            for (i, &n) in counts.iter().enumerate().take(
                crate::state::star_private_def::DT_WHY_STR.len(),
            ) {
                if n > 0 {
                    let name = match sh.dt_why_str_binary.as_deref() {
                        Some(label)
                            if i + 1 == crate::evolve::timestep::tlim::BINARY =>
                        {
                            label.trim_end()
                        }
                        _ => crate::state::star_private_def::DT_WHY_STR[i]
                            .trim_end(),
                    };
                    println!(
                        "{}",
                        crate::solver::progress::fmt2(
                            &format!("{name}{suffix}"),
                            i64::try_from(n).unwrap_or(i64::MAX),
                            &[],
                        )
                    );
                }
            }
            println!();
        };
        if model.job.show_retry_counts_when_terminate {
            show(&model.aux.step_hist.dt_why_retry_count, " retries");
        }
        if model.job.show_timestep_limit_counts_when_terminate {
            show(&model.aux.step_hist.dt_why_count, " dt limit");
        }
        let bundle = self.bundle;
        let termination_code = self.termination_code.as_str();
        let term_opt = self.termination_code_is_set.then_some(termination_code);
        let term_str_ok = termination_code_string_okay_opt(
            &model.job.required_termination_code_string,
            term_opt,
        );

        // `terminate_normal_evolve_loop` sets `save_photo_number`,
        // `save_model_number` and `save_pulse_data_for_model_number` to this
        // model (`star/job/run_star_support.f90:789-794`), then `do_saves`
        // (`:823, 1260-1298`) writes them in that order with their lines.
        let mn = model.model_number;
        let mn_isize = isize::try_from(mn).map_err(|_| {
            StarError::InvalidInput(format!(
                "model_number {mn} overflows isize"
            ))
        })?;
        let mn_i64 = i64::try_from(mn).map_err(|_| {
            StarError::InvalidInput(format!("model_number {mn} overflows i64"))
        })?;
        let is_mn_isize = |n: isize| usize::try_from(n).is_ok_and(|n| n == mn);
        let is_mn_i64 = |n: i64| usize::try_from(n).is_ok_and(|n| n == mn);
        // A step-capped smoke stage takes the same `do_saves` path as a normal
        // termination so later stages can reload the handoff model.
        let is_capped_smoke =
            self.max_steps_cap.is_some() && termination_code == "max_steps_cap";
        if model.job.save_photo_when_terminate && term_str_ok {
            model.with_internal_job_diff(
                "run_star_support:save_photo_number",
                "star/job/run_star_support.f90",
                |j| j.save_photo_number = mn_isize,
            );
        }
        if (term_str_ok || is_capped_smoke)
            && model.job.save_model_when_terminate
        {
            model.with_internal_job_diff(
                "run_star_support:save_model_number",
                "star/job/run_star_support.f90",
                |j| j.save_model_number = mn_isize,
            );
        }
        if model.job.save_pulse_data_when_terminate {
            model.with_internal_job_diff(
                "run_star_support:save_pulse_data_for_model_number",
                "star/job/run_star_support.f90",
                |j| j.save_pulse_data_for_model_number = mn_i64,
            );
        }

        let fname = model.job.save_model_filename.trim_end().to_owned();
        if is_mn_isize(model.job.save_model_number) && !fname.is_empty() {
            // The default name `'undefined'` is written like any other
            // (`star/job/run_star_support.f90:1270-1273`).
            write_mod_to_path(model, &bundle.case_dir.join(&fname))?;
            println!(" model saved to {fname}");
        }
        if is_mn_isize(model.job.save_photo_number) {
            let fname = model.job.save_photo_filename.trim();
            if !fname.is_empty()
                || self.last_default_photo_model != Some(model.model_number)
            {
                // `star/private/photo_out.f90:168`.
                self.prepare_photo_ctx(model, extras)?;
                write_photo_to_case_dir(
                    model,
                    &bundle.case_dir,
                    fname,
                    &self.photo_ctx,
                )?;
            }
            if !fname.is_empty() {
                println!(" photo saved to {fname}");
            }
        }
        if is_mn_i64(model.job.save_pulse_data_for_model_number) {
            let fname =
                model.job.save_pulse_data_filename.trim_end().to_owned();
            let _ =
                write_pulse_data_to_case_dir(model, &bundle.case_dir, &fname)?;
            println!(" pulsation data saved to {fname}");
        }
        // `do_saves`' `profile_model_number` save (`star/job/
        // run_star_support.f90:1292-1296`), as in [`Self::do_saves`].
        if is_mn_i64(model.job.profile_model_number) {
            println!("save profile for model number{mn:>7}");
            if let Some(lw) = logs_writer {
                let hdr = extras.extra_profile_header_items(model)?;
                let cols = extras.extra_profile_columns(model)?;
                lw.save_profile_now(model, &hdr, &cols, 3)?;
            }
        }

        Ok(())
    }

    fn should_skip_after_evolve(&self, stepdump_active: bool) -> bool {
        self.termination_code == "stepdump_window_done"
            || (stepdump_active
                && self.max_steps_cap.is_some()
                && self.termination_code == "max_steps_cap")
    }

    fn finish_inner(
        self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        termination_saves: bool,
    ) -> Result<(StageRunReport, bool), StarError> {
        self.finish_inner_with_stepdump(
            model,
            extras,
            termination_saves,
            crate::io::stepdump::active(),
        )
    }

    fn finish_inner_with_stepdump(
        mut self,
        model: &mut StarModel,
        extras: &mut dyn StarExtras,
        termination_saves: bool,
        stepdump_active: bool,
    ) -> Result<(StageRunReport, bool), StarError> {
        if !self.should_skip_after_evolve(stepdump_active) {
            // `after_evolve_loop` (`star/job/run_star_support.f90:856-861`).
            if model.aux.timing.after_evolve_loop() {
                let net_name = model.job.net_name.clone();
                let counts = crate::state::timing::ShowTimesCounts {
                    nz: model.nz,
                    nvar_total: model.layout.nvar_total,
                    net_name: &net_name,
                    species: model.species,
                    total_num_solver_iterations: model
                        .total_num_solver_iterations,
                };
                for line in crate::state::timing::show_times(
                    &mut model.aux.timing,
                    &counts,
                ) {
                    println!("{line}");
                }
            }
            // `after_evolve_loop` writes the result before
            // `extras_after_evolve` (`star/job/run_star_support.f90:865-881`).
            crate::io::terminal::write_terminated_evolution(model)?;
            // `termination_code > 0`: `'termination code: ' //
            // trim(termination_code_str(...))` (`:870-873`).
            if self.termination_code_is_set {
                let code = self.termination_code.trim();
                if !code.is_empty() {
                    println!("termination code: {code}");
                }
            }
            // `pause_before_terminate` (`:875-878`): the line, then a
            // list-directed `read(*,*)`. At end of input gfortran stops the
            // program with a runtime error, so an empty standard input is an
            // error here.
            if model.job.pause_before_terminate {
                println!("pause_before_terminate: hit RETURN to continue");
                let mut line = String::new();
                let n = std::io::stdin().read_line(&mut line).map_err(|e| {
                    StarError::IoError(format!(
                        "pause_before_terminate: reading standard input: {e}"
                    ))
                })?;
                if n == 0 {
                    return Err(StarError::IoError(String::from(
                        "pause_before_terminate: end of standard input \
                         (read(*,*) at star/job/run_star_support.f90:877)",
                    )));
                }
            }
            extras.extras_after_evolve(model)?;
            crate::io::terminal::after_evolve_terminal_output(
                model,
                &crate::io::terminal::HistoryValueSources::single(&*extras),
            )?;
            // `star/job/run_star_support.f90:899-903`.
            let echo = model.job.echo_at_end.trim_end();
            if !echo.is_empty() {
                println!();
                println!("{echo}");
                println!();
            }
        }
        if termination_saves {
            // Only a run stopped by the step cap reaches the saves here; a
            // normal termination ran them in its step.
            self.termination_saves(model, extras, None)?;
        }
        model.aux.step_hist.history_interval_override = None;
        let StageStepper {
            bundle,
            _net_dir_guard: _guard,
            t0,
            init_hr,
            steps_taken,
            total_newton_iterations,
            total_retries,
            history_rows,
            termination_code,
            termination_code_is_set,
            terminated_by_extras,
            ..
        } = self;

        let final_history = history_rows.last().copied().unwrap_or(init_hr);

        Ok((
            StageRunReport {
                inlist_name: bundle.entry_inlist.clone(),
                steps_taken,
                total_newton_iterations,
                total_retries,
                termination_code,
                has_termination_code: termination_code_is_set,
                runtime_sec: t0.elapsed().as_secs_f64(),
                final_history,
                history_rows,
                counters: Some(StageCounters::of_model(model)),
            },
            terminated_by_extras,
        ))
    }
}

pub(super) fn run_inlist_stage_with_logs_inner(
    model: &mut StarModel,
    bundle: &InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
    mut logs_writer: Option<&mut StarLogsWriter>,
) -> Result<(StageRunReport, bool), StarError> {
    let mut stepper = StageStepper::begin(
        model,
        bundle,
        extras,
        max_steps_cap,
        logs_writer.as_deref_mut(),
    )?;
    while !stepper.step(model, extras, logs_writer.as_deref_mut())? {}
    stepper.finish(model, extras)
}

/// `set_cumulative_energy_error_at_step` in `after_step_loop`
/// (`star/job/run_star_support.f90:689-692`): resets
/// `cumulative_energy_error` with its `write(*,1)` line.
fn set_cumulative_energy_error_at_step(model: &mut StarModel) {
    if i64::try_from(model.model_number)
        .is_ok_and(|m| m == model.job.set_cumulative_energy_error_at_step)
    {
        use spyres_kap::op_mono::fortran_write::{a55, d26_16};
        println!(
            "{}{}",
            a55("set_cumulative_energy_error"),
            d26_16(model.job.new_cumulative_energy_error)
        );
        model.aux.cumulative_energy_error =
            model.job.new_cumulative_energy_error;
    }
}

/// `before_step_loop`'s own format `1`, `(a35, 99(1pe26.16))`
/// (`star/job/run_star_support.f90:516`): an `E` exponent letter where
/// `include/formats` has `D`.
fn before_step_fmt1(label: &str, vals: &[f64]) -> String {
    use spyres_kap::op_mono::fortran_write::d26_16;
    let mut s = format!("{label:>35}");
    for &v in vals {
        s.push_str(&d26_16(v).replacen('D', "E", 1));
    }
    s
}

/// The energy checks of `after_step_loop`
/// (`star/job/run_star_support.f90:694-716`): a bad `total_energy_end`
/// sets `ierr = 1`, which `failed('after_step_loop', ierr)` reports (`:241`),
/// and the `rel_run_E_err` and `virial_thm_rel_err` warnings are format-2
/// lines on standard output.
///
/// # Errors
/// [`StarError::InvalidInput`] when `total_energy_end` is NaN or infinite.
fn after_step_loop_energy_checks(model: &StarModel) -> Result<(), StarError> {
    use crate::solver::progress::{fmt2, list_text_int};
    let mn = i64::try_from(model.model_number).unwrap_or(i64::MAX);
    if spyres_utils::is_bad(model.aux.step_hist.total_energy_end) {
        println!("{}", list_text_int("after_step_loop ierr", 1));
        return Err(StarError::InvalidInput(String::from(
            "after_step_loop: total_energy_end is bad \
             (star/job/run_star_support.f90:694-697)",
        )));
    }
    if let Some(rel_err) = rel_run_e_err_exceeds_warn_limit(model) {
        println!("{}", fmt2("WARNING: rel_run_E_err", mn, &[rel_err]));
    }
    if let Some(rel_err) = virial_thm_rel_err_exceeds_warn_limit(model) {
        println!(
            "{}",
            fmt2(
                "WARNING: virial_thm_rel_err",
                mn,
                &[
                    rel_err,
                    model.controls.output.warn_when_large_virial_thm_rel_err,
                    model.aux.step_hist.total_gravitational_energy_end.abs(),
                    model.aux.step_hist.virial_thm_p_avg,
                ],
            )
        );
    }
    Ok(())
}

/// `before_step_loop` from the per-step center removals to the reports
/// (`star/job/run_star_support.f90:601-631`), after `remove_fallback` and
/// before the `cumulative_energy_error` reset. `center_ye` is `s% center_ye`
/// as the last `do_report` set it (`star/private/report.f90:188`), taken
/// before this step's removals.
///
/// # Errors
/// Propagates the removal and flag-change errors.
fn before_step_loop_tail(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
    center_ye: f64,
) -> Result<(), StarError> {
    use crate::init::run_star_support_extra::{
        do_report_cell_for_xm, do_report_mass_not_fe56,
    };
    let v = model.job.limit_center_logp_at_each_step;
    if v > -1.0e90 {
        crate::state::star_lib_ext::star_limit_center_logp(model, v, extras)?;
    }
    let v = model.job.remove_center_logrho_limit;
    if v > -1.0e90 {
        crate::state::star_lib_ext::star_remove_center_by_logrho(
            model, v, extras,
        )?;
    }
    let limit = model.job.center_ye_limit_for_v_flag;
    if center_ye <= limit && !model.controls.v_flag && !model.controls.u_flag {
        println!(
            "{}",
            before_step_fmt1("have reached center ye limit", &[center_ye, limit])
        );
        println!("{}", before_step_fmt1("set v_flag true", &[]));
        model.set_v_flag(true)?;
    }
    // `star/job/run_star_support.f90:623-628`.
    let at = model.controls.rsp2.change_rsp2_flag_at_model_number;
    if usize::try_from(at).is_ok_and(|m| m == model.model_number) {
        use spyres_utils::fortran_format::FortranValue::{Int, Logical, Str};
        let new_flag = model.controls.rsp2.new_rsp2_flag;
        let line = spyres_utils::fortran_write::write_list_directed(
            &[
                Str("have reached model number for new_RSP2_flag"),
                Int(i64::try_from(model.model_number).unwrap_or(i64::MAX)),
                Logical(new_flag),
            ],
            false,
        )
        .map_err(StarError::InvalidInput)?;
        println!("{line}");
        crate::state::star_lib_ext::star_set_rsp2_flag(model, new_flag)?;
    }
    if model.job.report_mass_not_fe56 {
        do_report_mass_not_fe56(model);
    }
    if model.job.report_cell_for_xm > 0.0 {
        do_report_cell_for_xm(model, model.job.report_cell_for_xm);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../unit_tests/inline/inlist_runner_stage_stepper.rs"]
mod tests;

/// The garbage-collection block of `before_step_loop`
/// (`star/job/run_star_support.f90:545-561`): at every
/// `num_steps_for_garbage_collection`-th model, `eos_shutdown` and
/// `eos_init` clear the loaded EOS tables, and with
/// `report_garbage_collection` the counts of loaded tables are written
/// before the collection and on the next step.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a count overflows a default
/// integer in the report line.
pub fn before_step_garbage_collection(
    model: &StarModel,
) -> Result<(), StarError> {
    let n = model.job.num_steps_for_garbage_collection;
    let mn = i64::try_from(model.model_number).unwrap_or(i64::MAX);
    if n <= 0 || mn <= 1 {
        return Ok(());
    }
    let report = |what: &str| -> Result<(), StarError> {
        let (num_dt, num_free) = spyres_eos::tables_4d::num_eos_files_loaded();
        let to_i64 = |v: usize| i64::try_from(v).unwrap_or(i64::MAX);
        use spyres_utils::fortran_format::FortranValue;
        use spyres_utils::fortran_write::write_list_directed;
        let line = write_list_directed(
            &[
                FortranValue::Str(what),
                FortranValue::Int(mn),
                FortranValue::Str("num eosDT"),
                FortranValue::Int(to_i64(num_dt)),
                FortranValue::Str("num FreeEOS"),
                FortranValue::Int(to_i64(num_free)),
            ],
            false,
        )
        .map_err(StarError::InvalidInput)?;
        println!("{line}");
        Ok(())
    };
    if mn % n == 0 {
        if model.job.report_garbage_collection {
            report("Start garbage collection model_number")?;
        }
        spyres_eos::tables_4d::clear_eos_files_loaded();
    }
    // `:557-560`: the step after a collection reports again.
    if (mn - 1) % n == 0 && model.job.report_garbage_collection {
        report("End garbage collection model_number  ")?;
    }
    Ok(())
}

/// Checks bit-identical `.photo` restart behavior on `model`:
/// 1. Clones `model`, advances 1 warm-up step if `lnd_old` is unpopulated so
///    H211 filter memory (`dt_limit_ratio_old`) and `*_old` arrays are active,
///    then serializes `.photo` bytes and deserializes a fresh `restarted` model.
/// 2. Evolves both `continued` and `restarted` for `n_verify_steps` steps.
/// 3. Asserts `compute_photo_checksum` of both serialized states is equal.
///
/// # Errors
/// Returns [`StarError`] if `.photo` serialization, step evolution, or
/// bit-identical checksum comparison fails.
pub fn verify_photo_restart_parity<E: StarExtras + ?Sized>(
    model: &StarModel,
    n_verify_steps: usize,
    extras: &E,
) -> Result<(u64, u64), StarError> {
    let mut continued = model.clone();
    continued.with_internal_controls_diff(
        "runner:verify_photo_restart_parity",
        "star/job/run_star_support.f90",
        |c| {
            c.max_age = -1.0;
            c.ts_stop.max_age_in_days = -1.0;
            c.max_age_in_seconds = None;
            c.ts_stop.num_adjusted_dt_steps_before_max_age = 0;
        },
    );
    continued.aux.step_hist.using_revised_max_yr_dt = false;
    if continued.dt_next <= 0.0 {
        let fallback_dt = continued.dt.max(continued.dt_old);
        if fallback_dt > 0.0 {
            continued.dt_next = fallback_dt;
        }
    }
    let do_remesh = continued.controls.okay_to_remesh;
    let op_split = continued.controls.op_split_burn;
    if continued.lnd_old.is_empty() || continued.doing_first_model_of_run {
        star_evolve_step(&mut continued, do_remesh, op_split, true)?;
    }

    let photo_bytes = write_photo_bytes(&continued);
    let mut restarted = load_photo_bytes(&photo_bytes)?;
    // Hook handles are not in the photo. Upstream registers the case's
    // hooks in `extras_controls` before the photo is read
    // (`star/job/run_star_support.f90:430, 459`); install them through the
    // same `install_star_aux_hooks` a production restart uses
    // (`read_photo_bytes_with_extras`).
    install_star_aux_hooks(extras, &mut restarted);
    // The binary system, not the star extras, installs these on its stars
    // (`spyres-binary` `system/init.rs`).
    restarted
        .aux
        .tidal_deformation
        .clone_from(&continued.aux.tidal_deformation);
    restarted
        .aux
        .binary_other_torque
        .clone_from(&continued.aux.binary_other_torque);
    restarted
        .aux
        .binary_other_torque_implicit
        .clone_from(&continued.aux.binary_other_torque_implicit);
    // The photo holds no paths. An upstream restart runs in the same case
    // directory, where `read_map_specs` opens `RSP_map_columns_filename`
    // (`star/private/rsp.f90:585-590`) and the RSP step writes its LOGS files
    // (`rsp.f90:519, 885`), so the restarted model keeps the run's paths.
    restarted
        .aux
        .rsp
        .case_dir
        .clone_from(&continued.aux.rsp.case_dir);
    restarted
        .aux
        .rsp
        .log_dir
        .clone_from(&continued.aux.rsp.log_dir);
    // Nor does it hold the rates state or host paths, which upstream keeps in
    // process globals or working directories (#1656). This check compares
    // photo state, so the restarted model keeps the run, net definition, net
    // search directory, and rate factors of the continued one.
    restarted.rates_run = continued.rates_run.clone();
    restarted.net_definition = continued.net_definition;
    restarted
        .aux
        .net_search_dir
        .clone_from(&continued.aux.net_search_dir);
    restarted
        .aux
        .rate_factors
        .clone_from(&continued.aux.rate_factors);

    for _ in 0..n_verify_steps {
        star_evolve_step(&mut continued, do_remesh, op_split, true)?;
        star_evolve_step(&mut restarted, do_remesh, op_split, true)?;
    }

    let (b_cont, b_rest) =
        (write_photo_bytes(&continued), write_photo_bytes(&restarted));
    let (c_cont, c_rest) = (
        compute_photo_checksum(&b_cont),
        compute_photo_checksum(&b_rest),
    );
    if c_cont != c_rest {
        let diff_at = b_cont
            .iter()
            .zip(&b_rest)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| b_cont.len().min(b_rest.len()));
        return Err(StarError::IoError(format!(
            "photo restart parity mismatch at byte {diff_at}: {c_cont:#x} != {c_rest:#x}"
        )));
    }
    Ok((c_cont, c_rest))
}

/// Outcome of executing a single `do_one` stage via [`run_do_one_stage`].
pub struct StarStageOutcome {
    /// Stage telemetry report.
    pub report: StageRunReport,
    /// Final evolved model, or `None` when `&star_job` terminated in init.
    pub model: Option<StarModel>,
    /// Whether initialization terminated before entering the evolve loop.
    pub terminated_in_init: bool,
    /// Whether an extras hook requested termination.
    pub terminated_by_extras: bool,
    /// Whether the final `result_reason` was non-`Normal`.
    pub abnormal_termination: bool,
    /// Whether `required_termination_code_string` matched the stop code.
    pub required_termination_ok: bool,
    /// Whether a required termination mismatch occurred outside a capped run.
    pub stage_term_mismatch: bool,
    /// Whether `max_steps` terminated the stage early.
    pub is_capped_smoke: bool,
    /// Whether the step-dump window finished early.
    pub is_stepdump_done: bool,
    /// Starting model number of the stage (for photo-restart reporting).
    pub photo_model_number: usize,
    /// Path to `history.data` emitted during this stage, if enabled.
    pub history_path: Option<PathBuf>,
}

/// Outcome for one star returned by [`run_multi_stars_stage`].
pub struct MultiStarStageOutcome {
    /// Per-star stage report.
    pub report: StageRunReport,
    /// Per-star final model.
    pub model: StarModel,
    /// Whether an extras hook requested termination.
    pub terminated_by_extras: bool,
    /// Whether the multi-star loop stopped this star before termination.
    pub forced_stop: bool,
}

/// Canonical single-stage `do_one` entry point driving initialization, logs,
/// and evolution without test-suite staging or guard rails (`#1841`).
///
/// # Errors
/// Returns [`StarError`] if inlist loading, initialization, evolution, or
/// expected `output_mod` checks fail.
#[allow(clippy::too_many_arguments)]
pub fn run_do_one_stage(
    case_dir: &Path,
    inlist: &str,
    output_mod: Option<&str>,
    logs_dir: Option<&str>,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
    t0: Instant,
) -> Result<StarStageOutcome, StarError> {
    run_do_one_stage_with_stage_id(
        case_dir,
        inlist,
        output_mod,
        logs_dir,
        max_steps,
        logs_opts,
        load_opts,
        extras,
        t0,
        "stage_1",
    )
}

/// Variant of [`run_do_one_stage`] attributing stage initialization provenance
/// writes to `stage_id` (for example, `"stage_2"` in multi-stage runs).
///
/// # Errors
/// Returns [`StarError`] if inlist loading, initialization, evolution, or
/// expected `output_mod` checks fail.
#[allow(clippy::too_many_arguments)]
pub fn run_do_one_stage_with_stage_id(
    case_dir: &Path,
    inlist: &str,
    output_mod: Option<&str>,
    logs_dir: Option<&str>,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
    t0: Instant,
    stage_id: &str,
) -> Result<StarStageOutcome, StarError> {
    crate::io::stepdump::begin_stage();
    crate::io::phase_tap::begin_stage();
    // Each `do_one` is one MESA process with its own rates state (#1656).
    let _rates_run = crate::micro::rates_run::RatesRunScope::enter_from_env()?;
    let bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir, inlist, load_opts,
    )?;
    run_do_one_stage_from_bundle_with_stage_id(
        &bundle,
        output_mod,
        logs_dir,
        max_steps,
        logs_opts,
        extras,
        t0,
        stage_id,
    )
}

/// Runs a single stage directly from a pre-resolved [`InlistBundle`] without
/// re-reading Fortran `inlist` files (`#1827`).
///
/// # Errors
/// Returns [`StarError`] if initialization, evolution, or expected
/// `output_mod` checks fail.
#[allow(clippy::too_many_arguments)]
pub fn run_do_one_stage_from_bundle(
    bundle: &InlistBundle,
    output_mod: Option<&str>,
    logs_dir: Option<&str>,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    t0: Instant,
) -> Result<StarStageOutcome, StarError> {
    run_do_one_stage_from_bundle_with_stage_id(
        bundle,
        output_mod,
        logs_dir,
        max_steps,
        logs_opts,
        extras,
        t0,
        "stage_1",
    )
}

/// Variant of [`run_do_one_stage_from_bundle`] attributing stage
/// initialization provenance writes to `stage_id`.
///
/// # Errors
/// Returns [`StarError`] if initialization, evolution, or expected
/// `output_mod` checks fail.
#[allow(clippy::too_many_arguments)]
pub fn run_do_one_stage_from_bundle_with_stage_id(
    bundle: &InlistBundle,
    output_mod: Option<&str>,
    logs_dir: Option<&str>,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    t0: Instant,
    stage_id: &str,
) -> Result<StarStageOutcome, StarError> {
    let case_dir = bundle.case_dir.as_path();
    let inlist = bundle.entry_inlist.as_str();
    if let Some(out_name) = output_mod {
        let out_path = case_dir.join(out_name);
        if out_path.is_file() {
            fs::remove_file(&out_path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to remove stale {}: {e}",
                    out_path.display()
                ))
            })?;
        }
    }

    let mut model =
        match crate::init::job_init::init_or_update_model_from_bundle_outcome_with_stage_id(
            bundle, None, extras, stage_id,
        )? {
            InitModelOutcome::Model(m) => *m,
            InitModelOutcome::Terminate(reason) => {
                let has_code = !reason.trim().is_empty();
                let required_termination_ok = termination_code_string_okay_opt(
                    &bundle.job.required_termination_code_string,
                    has_code.then_some(reason.as_str()),
                );
                return Ok(StarStageOutcome {
                    report: StageRunReport {
                        inlist_name: bundle.entry_inlist.clone(),
                        steps_taken: 0,
                        total_newton_iterations: 0,
                        total_retries: 0,
                        termination_code: reason,
                        has_termination_code: has_code,
                        runtime_sec: t0.elapsed().as_secs_f64(),
                        final_history: HistoryRow::default(),
                        history_rows: Vec::new(),
                        counters: None,
                    },
                    model: None,
                    terminated_in_init: true,
                    terminated_by_extras: false,
                    abnormal_termination: false,
                    required_termination_ok,
                    stage_term_mismatch: !required_termination_ok,
                    is_capped_smoke: false,
                    is_stepdump_done: false,
                    photo_model_number: 0,
                    history_path: None,
                });
            }
        };

    let photo_model_number = model.model_number;
    let mut stage_logs = logs_opts.build_writer_with_extras(
        &mut model,
        case_dir,
        logs_dir,
        extras,
    )?;
    let history_path = stage_logs
        .as_ref()
        .and_then(|lw| lw.history_path().map(Path::to_path_buf));
    extras.set_logs_dir(stage_logs.as_ref().map(StarLogsWriter::log_dir));

    let (report, terminated_by_extras) = run_inlist_stage_with_logs_inner(
        &mut model,
        bundle,
        extras,
        max_steps,
        stage_logs.as_mut(),
    )?;

    let abnormal_termination =
        model.aux.step_hist.result_reason != ResultReason::Normal;
    let required_termination_ok = termination_code_string_okay_opt(
        &model.job.required_termination_code_string,
        report.termination_code_opt(),
    );
    let is_capped_smoke =
        max_steps.is_some() && report.termination_code == "max_steps_cap";
    let is_stepdump_done = report.termination_code == "stepdump_window_done";
    let stage_term_mismatch = !required_termination_ok && !is_capped_smoke;
    if !abnormal_termination
        && !stage_term_mismatch
        && !is_capped_smoke
        && !is_stepdump_done
    {
        if let Some(out_name) = output_mod {
            let out_path = case_dir.join(out_name);
            if !out_path.is_file() {
                return Err(StarError::IoError(format!(
                    "failed to create {} when running {} \
                     (`star/test_suite/test_suite_helpers:32-43`)",
                    out_path.display(),
                    inlist
                )));
            }
        }
    }

    Ok(StarStageOutcome {
        report,
        model: Some(model),
        terminated_in_init: false,
        terminated_by_extras,
        abnormal_termination,
        required_termination_ok,
        stage_term_mismatch,
        is_capped_smoke,
        is_stepdump_done,
        photo_model_number,
        history_path,
    })
}

fn prepend_star_config_logs(
    stage: &crate::inlist::config_intake::StarConfigStage,
    model: &mut StarModel,
) {
    model.job.prepend_load_log(stage.job.write_log());
    model.controls.prepend_load_log(stage.controls.write_log());
    model
        .eos_config
        .prepend_load_log(stage.eos_config.write_log());
    model
        .kap_config
        .prepend_load_log(stage.kap_config.write_log());
}

/// Runs a single resolved `spyres-config/1` [`crate::inlist::config_intake::StarConfigStage`]
/// via [`run_do_one_stage_from_bundle`] and prepends the stage's static load
/// provenance logs onto the returned [`StarModel`]'s frozen control logs
/// (`#1827`).
///
/// # Errors
/// Returns [`StarError`] if initialization, evolution, or expected
/// `output_mod` checks fail.
pub fn run_do_one_stage_from_config_stage(
    stage: &crate::inlist::config_intake::StarConfigStage,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    t0: Instant,
) -> Result<StarStageOutcome, StarError> {
    run_do_one_stage_from_config_stage_with_stage_id(
        stage,
        max_steps,
        logs_opts,
        extras,
        t0,
        "stage_1",
    )
}

/// Variant of [`run_do_one_stage_from_config_stage`] attributing stage
/// initialization provenance writes to `stage_id`.
///
/// # Errors
/// Returns [`StarError`] if initialization, evolution, or expected
/// `output_mod` checks fail.
pub fn run_do_one_stage_from_config_stage_with_stage_id(
    stage: &crate::inlist::config_intake::StarConfigStage,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    t0: Instant,
    stage_id: &str,
) -> Result<StarStageOutcome, StarError> {
    crate::io::stepdump::begin_stage();
    crate::io::phase_tap::begin_stage();
    let _rates_run = crate::micro::rates_run::RatesRunScope::enter_from_env()?;
    let mut outcome = run_do_one_stage_from_bundle_with_stage_id(
        &stage.bundle,
        stage.output_model.as_deref(),
        stage.logs_dir.as_deref(),
        max_steps,
        logs_opts,
        extras,
        t0,
        stage_id,
    )?;
    if let Some(ref mut model) = outcome.model {
        prepend_star_config_logs(stage, model);
    }
    Ok(outcome)
}

/// Canonical entry point executing a `multi_stars_job` stage across all stars
/// while keeping `state::multi_stars` internal (`#1841`).
///
/// # Errors
/// Propagates any setup or evolution error from the multi-star loop.
pub fn run_multi_stars_stage(
    job: &MultiStarsJob,
    case_dir: &Path,
    load_opts: InlistLoadOptions,
    logs_opts: &StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    max_steps_per_stage: Option<usize>,
) -> Result<Vec<MultiStarStageOutcome>, StarError> {
    let outcomes = crate::state::multi_stars::run_multi_stars(
        job,
        case_dir,
        load_opts,
        logs_opts,
        extras,
        max_steps_per_stage,
    )?;
    Ok(outcomes
        .into_iter()
        .map(|o| MultiStarStageOutcome {
            report: o.report,
            model: o.model,
            terminated_by_extras: o.terminated_by_extras,
            forced_stop: o.forced_stop,
        })
        .collect())
}

/// Executes a resolved `spyres-config/1`
/// [`crate::inlist::config_intake::MultiStarConfigBundle`] via the identical
/// youngest-first multi-star loop as [`run_multi_stars_stage`], prepending each
/// star's static load provenance logs onto its returned [`StarModel`] (`#1827`).
///
/// # Errors
/// Propagates any job conversion, setup, or evolution error.
pub fn run_multi_stars_stage_from_config(
    ms: &crate::inlist::config_intake::MultiStarConfigBundle,
    case_dir: &Path,
    logs_opts: &StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    max_steps_per_stage: Option<usize>,
) -> Result<Vec<MultiStarStageOutcome>, StarError> {
    let job = ms.to_multi_stars_job()?;
    let bundles: Vec<InlistBundle> =
        ms.stars.iter().map(|s| s.bundle.clone()).collect();
    let outcomes = crate::state::multi_stars::run_multi_stars_from_bundles(
        &job,
        &bundles,
        case_dir,
        logs_opts,
        extras,
        max_steps_per_stage,
    )?;
    Ok(outcomes
        .into_iter()
        .zip(ms.stars.iter())
        .map(|(mut o, stage)| {
            prepend_star_config_logs(stage, &mut o.model);
            MultiStarStageOutcome {
                report: o.report,
                model: o.model,
                terminated_by_extras: o.terminated_by_extras,
                forced_stop: o.forced_stop,
            }
        })
        .collect())
}
