// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-track execution (`eval1` / `run_track`) and persistent star state
//! across tracks (`astero/private/astero_run_support.f90:58,193-256`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_star::controls::{StarError, StarJobControls};
use spyres_star::init::init_extra::doing_restart;
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::restart::RESTART_PHOTO_NAME;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    run_inlist_stage_with_logs, termination_code_string_okay_opt,
    StageRunReport, StarLogsOptions,
};
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::state::aux_hooks::ResultReason;
use spyres_star::state::model::StarModel;

use crate::eval::sample::{
    eval_model_astero_sample_with_output_root, AsteroSampleResult,
};
use crate::eval::surface_corr::init_obs_data;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use crate::search::best_report::format_show_best_report;
use crate::search::track_extras::{
    AsteroTrackExtras, SampleAverages, FAILED_TRACK_CHI2,
};

use super::hooks::{apply_params_to_bundle, AsteroCaseHooks};

/// Builds a zeroed failed-track sample sentinel with `chi2 = 1.0e99`
/// matching upstream `zero_best_info` and `simplex_f = 1d99` when a track
/// finishes without accepting any model (`astero_run_support.f90:241-246,749-753`).
pub(crate) fn failed_sample_result(
    model: &StarModel,
    params: AsteroParamSet,
    sample_number: usize,
) -> Result<AsteroSampleResult, StarError> {
    let hr = extract_history_row(model)?;
    Ok(AsteroSampleResult {
        sample_number,
        params,
        model_number: model.model_number,
        age_yr: model.star_age,
        teff: model.teff,
        logg: hr.log_g,
        log_l: hr.log_l,
        log_r: hr.log_r,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        delta_nu_uhz: 0.0,
        nu_max_uhz: 0.0,
        a_div_r: -1.0,
        correction_r: -1.0,
        chi2: FAILED_TRACK_CHI2,
        chi2_seismo: FAILED_TRACK_CHI2,
        chi2_spectro: FAILED_TRACK_CHI2,
        chi2_radial: FAILED_TRACK_CHI2,
        chi2_r010: 0.0,
        chi2_r02: 0.0,
        model_freqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_freqs_corr: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_inertias: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_orders: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        surf_coef1: 0.0,
        surf_coef2: 0.0,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: Vec::new(),
        obs_r01_sigmas: Vec::new(),
        model_r01: Vec::new(),
        obs_r10: Vec::new(),
        obs_r10_sigmas: Vec::new(),
        model_r10: Vec::new(),
        obs_r02: Vec::new(),
        obs_r02_sigmas: Vec::new(),
        model_r02: Vec::new(),
        model_freqs_alt_up: Default::default(),
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up: Default::default(),
        model_orders_alt_up: Default::default(),
        model_freqs_alt_down: Default::default(),
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down: Default::default(),
        model_orders_alt_down: Default::default(),
        op_code: None,
        freq_corr_applied: false,
    })
}

/// `star_info` and `&star_job` state allocated once before the search loop and
/// preserved across `eval1` tracks when upstream calls
/// `run1_star(do_alloc_star=.false.)`
/// (`astero/private/astero_run_support.f90:58, 224-232`,
/// `star/private/init.f90:349-387, 478-775`,
/// `star/job/run_star_support.f90:789-794`).
#[derive(Debug, Clone)]
pub(super) struct PersistentStarState {
    pub(super) photo: isize,
    pub(super) model: isize,
    pulse_data: i64,
    have_initial_energy_integrals: bool,
    total_energy_initial: f64,
    total_energy_end: f64,
    error_in_energy_conservation: f64,
    cumulative_energy_error: Option<f64>,
    using_revised_net_name: bool,
    revised_net_name: String,
    using_revised_max_yr_dt: bool,
    revised_max_yr_dt: f64,
    cumulative_extra_heating: f64,
    pub(super) total_step_attempts: i64,
    total_relax_step_attempts: i64,
    total_step_retries: i64,
    total_relax_step_retries: i64,
    total_step_redos: i64,
    total_relax_step_redos: i64,
    total_steps_finished: i64,
    total_relax_steps_finished: i64,
    dt_why_count: Vec<usize>,
    dt_why_retry_count: Vec<usize>,
}

impl PersistentStarState {
    pub(super) fn from_job(job: &StarJobControls) -> Self {
        Self {
            photo: job.save_photo_number,
            model: job.save_model_number,
            pulse_data: job.save_pulse_data_for_model_number,
            have_initial_energy_integrals: false,
            total_energy_initial: 0.0,
            total_energy_end: 0.0,
            error_in_energy_conservation: 0.0,
            cumulative_energy_error: None,
            using_revised_net_name: false,
            revised_net_name: String::new(),
            using_revised_max_yr_dt: false,
            revised_max_yr_dt: 0.0,
            cumulative_extra_heating: 0.0,
            total_step_attempts: 0,
            total_relax_step_attempts: 0,
            total_step_retries: 0,
            total_relax_step_retries: 0,
            total_step_redos: 0,
            total_relax_step_redos: 0,
            total_steps_finished: 0,
            total_relax_steps_finished: 0,
            dt_why_count: Vec::new(),
            dt_why_retry_count: Vec::new(),
        }
    }

    pub(super) fn apply_to_job(&self, job: &mut StarJobControls) {
        job.save_photo_number = self.photo;
        job.save_model_number = self.model;
        job.save_pulse_data_for_model_number = self.pulse_data;
    }

    /// Merges prior tracks' `alloc_star_data`-only `star_info` state into a
    /// freshly initialized track model (adding prior cumulative counters on top
    /// of any pre-MS/relax steps performed by `init_or_update_model_from_bundle`,
    /// `star/private/init.f90:349-387, 478-775`).
    pub(super) fn apply_after_init(&self, model: &mut StarModel) {
        if let Some(prev_energy_err) = self.cumulative_energy_error {
            let job = &model.job;
            let at_init_step = i64::try_from(model.model_number)
                .is_ok_and(|m| m == job.set_cumulative_energy_error_at_step);
            let did_relax = model.aux.step_hist.total_relax_step_attempts > 0
                || model.aux.step_hist.total_relax_steps_finished > 0;
            let explicitly_set = job.set_cumulative_energy_error
                || (job.set_initial_cumulative_energy_error
                    && model.aux.restart_photo.is_none())
                || model.aux.restart_photo.is_some()
                || at_init_step
                || job.load_saved_model
                || job.misc.create_merger_model
                || (job.set_cumulative_energy_error_each_relax && did_relax);
            // `star/private/init.f90:358`: `cumulative_energy_error = 0` lives
            // only in `alloc_star_data`, so Track 2+ (`do_alloc_star = .false.`)
            // carries Track 1's value unless `&star_job` or a model/photo load
            // explicitly sets it.
            if !explicitly_set {
                model.aux.cumulative_energy_error = prev_energy_err;
                model.aux.step_hist.cumulative_energy_error_old =
                    prev_energy_err;
            }
        }
        let sh = &mut model.aux.step_hist;
        if self.have_initial_energy_integrals {
            sh.have_initial_energy_integrals = true;
            sh.total_energy_initial = self.total_energy_initial;
        }
        // `star/private/init.f90:478-775` and `star/private/photo_in.f90:70-90`
        // leave `total_energy_end` and `error_in_energy_conservation` untouched,
        // so Track 2+ (`do_alloc_star = .false.`, `astero_run_support.f90:202,
        // 225`) keeps the prior track's end-of-step values unless init ran a
        // relax step. A 0-step `load_saved_photo` track
        // (`doing_first_model_of_run = .false.`, `init.f90:900`) reaches
        // `check_rel_error_in_energy` in `terminate_normal_evolve_loop`
        // (`run_star_support.f90:781`, `timestep.f90:132, 2032`) before any
        // evolution step updates them.
        if sh.total_energy_end == 0.0 && self.total_energy_end != 0.0 {
            sh.total_energy_end = self.total_energy_end;
            sh.error_in_energy_conservation = self.error_in_energy_conservation;
        }
        // Reset between fresh non-photo tracks (`astero_run_support.f90:231-233`),
        // without clobbering values restored from `restart_photo` or
        // `load_saved_photo` (`photo_in.f90:85-86, 119-120`). Because
        // `astero_def.f90:514` leaves `initial_max_years_for_timestep`
        // unassigned (`.bss` `0.0d0` in compiled MESA 26.4.1, #1747, matching
        // `star/private/init.f90:355-356`), Track 2+ starts at `(false, 0.0)`
        // while `star_setup` reloads `max_years_for_timestep` from `&controls`.
        if model.aux.restart_photo.is_none() {
            sh.astero_using_revised_max_yr_dt = false;
            sh.astero_revised_max_yr_dt = 0.0;
        }
        if self.using_revised_net_name && !sh.using_revised_net_name {
            sh.using_revised_net_name = true;
            sh.revised_net_name.clone_from(&self.revised_net_name);
        }
        if self.using_revised_max_yr_dt && !sh.using_revised_max_yr_dt {
            sh.using_revised_max_yr_dt = true;
            sh.revised_max_yr_dt = self.revised_max_yr_dt;
        }
        sh.cumulative_extra_heating += self.cumulative_extra_heating;
        sh.total_step_attempts += self.total_step_attempts;
        sh.total_relax_step_attempts += self.total_relax_step_attempts;
        sh.total_step_retries += self.total_step_retries;
        sh.total_relax_step_retries += self.total_relax_step_retries;
        sh.total_step_redos += self.total_step_redos;
        sh.total_relax_step_redos += self.total_relax_step_redos;
        sh.total_steps_finished += self.total_steps_finished;
        sh.total_relax_steps_finished += self.total_relax_steps_finished;
        if sh.dt_why_count.len() < self.dt_why_count.len() {
            sh.dt_why_count.resize(self.dt_why_count.len(), 0);
        }
        for (dst, &src) in sh.dt_why_count.iter_mut().zip(&self.dt_why_count) {
            *dst += src;
        }
        if sh.dt_why_retry_count.len() < self.dt_why_retry_count.len() {
            sh.dt_why_retry_count
                .resize(self.dt_why_retry_count.len(), 0);
        }
        for (dst, &src) in sh
            .dt_why_retry_count
            .iter_mut()
            .zip(&self.dt_why_retry_count)
        {
            *dst += src;
        }
    }

    /// Captures post-track `alloc_star_data`-only `star_info` state and mirrors
    /// `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:254,
    /// 789-794`) using the pre-`after_evolve` termination status.
    pub(super) fn update_after_track(
        &mut self,
        model: &StarModel,
        stage: &StageRunReport,
    ) {
        let sh = &model.aux.step_hist;
        self.have_initial_energy_integrals = sh.have_initial_energy_integrals;
        self.total_energy_initial = sh.total_energy_initial;
        self.total_energy_end = sh.total_energy_end;
        self.error_in_energy_conservation = sh.error_in_energy_conservation;
        self.cumulative_energy_error = Some(model.aux.cumulative_energy_error);
        self.using_revised_net_name = sh.using_revised_net_name;
        self.revised_net_name.clone_from(&sh.revised_net_name);
        self.using_revised_max_yr_dt = sh.using_revised_max_yr_dt;
        self.revised_max_yr_dt = sh.revised_max_yr_dt;
        self.cumulative_extra_heating = sh.cumulative_extra_heating;
        self.total_step_attempts = sh.total_step_attempts;
        self.total_relax_step_attempts = sh.total_relax_step_attempts;
        self.total_step_retries = sh.total_step_retries;
        self.total_relax_step_retries = sh.total_relax_step_retries;
        self.total_step_redos = sh.total_step_redos;
        self.total_relax_step_redos = sh.total_relax_step_redos;
        self.total_steps_finished = sh.total_steps_finished;
        self.total_relax_steps_finished = sh.total_relax_steps_finished;
        self.dt_why_count.clone_from(&sh.dt_why_count);
        self.dt_why_retry_count.clone_from(&sh.dt_why_retry_count);

        if sh.result_reason != ResultReason::Normal {
            return;
        }
        let term_opt = stage
            .has_termination_code
            .then_some(stage.termination_code.as_str());
        let term_str_ok = termination_code_string_okay_opt(
            &model.job.required_termination_code_string,
            term_opt,
        );
        if model.job.save_photo_when_terminate && term_str_ok {
            self.photo =
                isize::try_from(model.model_number).unwrap_or(isize::MAX);
        }
        if model.job.save_model_when_terminate && term_str_ok {
            self.model =
                isize::try_from(model.model_number).unwrap_or(isize::MAX);
        }
        if model.job.save_pulse_data_when_terminate {
            self.pulse_data =
                i64::try_from(model.model_number).unwrap_or(i64::MAX);
        }
    }
}

/// Synchronizes solar reference constants (`nu_max_sun`, `delta_nu_sun`) from
/// `base_bundle` and runs `init_obs_data` (`astero/private/astero_run_support.f90:147-153`,
/// `astero/private/astero_support.f90:590-699`).
pub(crate) fn init_obs_controls_for_bundle(
    base_bundle: &InlistBundle,
    ctrl: &mut AsteroSearchControls,
) -> Result<(), StarError> {
    if base_bundle.controls.output.nu_max_sun > 0.0 {
        ctrl.solar_nu_max = base_bundle.controls.output.nu_max_sun;
    }
    if base_bundle.controls.output.delta_nu_sun > 0.0 {
        ctrl.solar_delta_nu = base_bundle.controls.output.delta_nu_sun;
    }
    let obs_data = init_obs_data(ctrl)?;
    ctrl.delta_nu = obs_data.delta_nu;
    ctrl.delta_nu_sigma = obs_data.delta_nu_sigma;
    ctrl.l0_n_obs = obs_data.l0_n_obs;
    Ok(())
}

static NO_RESTART_INIT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Scoped staging copy of `case_dir` omitting `restart_photo` so Track 2+ can
/// initialize a fresh star when `restart_photo` exists in `case_dir`
/// (`okay_to_restart = .false.`, `astero_run_support.f90:235`,
/// `run_star_support.f90:438-442`) without calling `pub(crate)` internals in
/// `spyres-star`.
struct NoRestartInitDir {
    root: PathBuf,
}

impl NoRestartInitDir {
    fn stage_without_restart_photo(case_dir: &Path) -> Result<Self, StarError> {
        let seq = NO_RESTART_INIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_astero_no_restart_{}_{}",
            std::process::id(),
            seq
        ));
        copy_without_restart(case_dir, &root, 0)?;
        Ok(Self { root })
    }
}

impl Drop for NoRestartInitDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn copy_without_restart(
    src: &Path,
    dst: &Path,
    depth: usize,
) -> Result<(), StarError> {
    if depth > 12 {
        return Ok(());
    }
    fs::create_dir_all(dst).map_err(|e| StarError::IoError(e.to_string()))?;
    for entry in
        fs::read_dir(src).map_err(|e| StarError::IoError(e.to_string()))?
    {
        let entry = entry.map_err(|e| StarError::IoError(e.to_string()))?;
        let name = entry.file_name();
        if depth == 0
            && (name == RESTART_PHOTO_NAME
                || name == "LOGS"
                || name == "tracks"
                || name == "docs"
                || name == ".mesa_temp_cache")
        {
            continue;
        }
        let (sp, dp) = (entry.path(), dst.join(&name));
        let meta =
            fs::metadata(&sp).map_err(|e| StarError::IoError(e.to_string()))?;
        if meta.is_dir() {
            copy_without_restart(&sp, &dp, depth + 1)?;
        } else if meta.is_file() {
            fs::copy(&sp, &dp)
                .map_err(|e| StarError::IoError(e.to_string()))?;
        }
    }
    Ok(())
}

/// Evolves one stellar track for `params`, optionally streaming `LOGS/history.data`,
/// with the case's `set_param` hook ([`AsteroCaseHooks`]) (`eval1`,
/// `astero/private/astero_run_support.f90:230-256`).
///
/// This does not start an ADIPLS run: the `save`d ADIPLS state of `case_dir`
/// is whatever earlier tracks left, as for the later tracks of one upstream
/// process. A caller that wants a fresh process calls
/// `AsteroAdipls::begin_run(case_dir)` first, as
/// `run_star_astero_with_case_hooks` does.
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or the track fails.
#[allow(clippy::too_many_arguments)]
pub fn run_single_astero_track_with_case_hooks(
    base_bundle: &InlistBundle,
    ctrl: &AsteroSearchControls,
    params: AsteroParamSet,
    sample_number: usize,
    max_steps_cap: Option<usize>,
    case_dir: &Path,
    logs_opts: StarLogsOptions<'_>,
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<(AsteroSampleResult, StageRunReport, StarModel), StarError> {
    // `run1_star` loads the star again for each sample, defining its net
    // again (`astero/private/astero_run_support.f90:224-235`, #1656).
    spyres_star::micro::rates_run::begin_star();
    let mut active_ctrl = ctrl.clone();
    init_obs_controls_for_bundle(base_bundle, &mut active_ctrl)?;
    let output_root = logs_opts.output_root.unwrap_or(case_dir);
    // Measured emulation (#169, #796, #1058; [Parity] #1058): upstream
    // `astero_def.f90:590` leaves `surf_coef1`/`surf_coef2` uninitialized in
    // module storage until the first `get_freq_corr`; MESA `26.4.1` `v4`
    // histories read `+0.0` (`0.0000000000000000E+000`).
    let mut surf_coefs = (0.0, 0.0);
    let mut module_ratios: Option<AsteroSampleResult> = None;
    let mut persistent_state = PersistentStarState::from_job(&base_bundle.job);
    let outcome = run_track(
        base_bundle,
        &active_ctrl,
        params,
        sample_number,
        max_steps_cap,
        case_dir,
        output_root,
        logs_opts,
        set_param,
        SampleAverages::NONE,
        &mut surf_coefs,
        &mut module_ratios,
        &mut persistent_state,
        true,
    )?;
    Ok((outcome.sample, outcome.stage, outcome.model))
}

pub(super) struct TrackRunOutcome {
    pub(super) sample: AsteroSampleResult,
    pub(super) stage: StageRunReport,
    pub(super) model: StarModel,
    pub(super) track_astero_reason: Option<String>,
    pub(super) wrote_history: bool,
}

/// One track of a search, with the sample averages of the tracks before it
/// (`eval1`, `astero/private/astero_run_support.f90:193-256`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_track(
    base_bundle: &InlistBundle,
    ctrl: &AsteroSearchControls,
    params: AsteroParamSet,
    sample_number: usize,
    max_steps_cap: Option<usize>,
    case_dir: &Path,
    output_root: &Path,
    logs_opts: StarLogsOptions<'_>,
    mut set_param: Option<&mut dyn AsteroCaseHooks>,
    averages: SampleAverages,
    surf_coefs: &mut (f64, f64),
    module_ratios: &mut Option<AsteroSampleResult>,
    persistent_state: &mut PersistentStarState,
    okay_to_restart: bool,
) -> Result<TrackRunOutcome, StarError> {
    let mut bundle = base_bundle.clone();
    persistent_state.apply_to_job(&mut bundle.job);
    apply_params_to_bundle(
        &mut bundle,
        ctrl,
        &params,
        set_param
            .as_mut()
            .map(|h| &mut **h as &mut dyn AsteroCaseHooks),
    )?;
    if let Some(cap) = max_steps_cap {
        bundle.controls.max_model_number =
            Some(bundle.controls.max_model_number.map_or(cap, |m| m.min(cap)));
    }
    let just_call_my_extras = bundle.job.astero_just_call_my_extras_check_model;
    let write_profiles_enabled = logs_opts.output_root.is_some()
        && logs_opts.write_profiles_override != Some(false);
    let mut extras = AsteroTrackExtras {
        ctrl,
        hooks: set_param,
        after_evolve_termination: None,
        params,
        sample_number,
        case_dir,
        output_root,
        write_profiles_enabled,
        best_sample: None,
        astero_termination_reason: None,
        averages,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: bundle.controls.max_years_for_timestep,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras,
        current_chi2: 0.0,
        current_delta_nu_model: 0.0,
        current_surf_coef1: surf_coefs.0,
        current_surf_coef2: surf_coefs.1,
        module_ratios: module_ratios.clone(),
    };
    let _no_restart_guard;
    let mut model = if !okay_to_restart
        && doing_restart(&bundle.case_dir.join(RESTART_PHOTO_NAME))
    {
        let staged =
            NoRestartInitDir::stage_without_restart_photo(&bundle.case_dir)?;
        let mut init_bundle = bundle.clone();
        init_bundle.case_dir.clone_from(&staged.root);
        _no_restart_guard = Some(staged);
        init_or_update_model_from_bundle(&init_bundle, None, &mut extras)?
    } else {
        _no_restart_guard = None;
        init_or_update_model_from_bundle(&bundle, None, &mut extras)?
    };
    persistent_state.apply_after_init(&mut model);
    // Sync photo/restart-restored `astero_using_revised_max_yr_dt` and
    // `astero_revised_max_yr_dt` (`photo_in.f90:85-86, 119-120`) onto
    // `AsteroTrackExtras` before step 1, and fall back to the initialized
    // `model.controls.max_years_for_timestep` on non-photo tracks.
    extras.astero_using_revised_max_yr_dt =
        model.aux.step_hist.astero_using_revised_max_yr_dt;
    extras.astero_revised_max_yr_dt =
        if model.aux.step_hist.astero_using_revised_max_yr_dt {
            model.aux.step_hist.astero_revised_max_yr_dt
        } else {
            model.controls.max_years_for_timestep
        };
    let mut logs_writer = logs_opts
        .build_writer_with_extras(&mut model, case_dir, None, &extras)?;
    let mut stage = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        max_steps_cap,
        logs_writer.as_mut(),
    )?;
    let wrote_history = logs_writer
        .as_ref()
        .is_some_and(|lw| lw.history_rows_written() > 0);
    drop(logs_writer);
    *surf_coefs = (extras.current_surf_coef1, extras.current_surf_coef2);
    module_ratios.clone_from(&extras.module_ratios);
    if let Some(err) = extras.eval_error.take() {
        return Err(err);
    }
    persistent_state.update_after_track(&model, &stage);
    let track_astero_reason = extras.astero_termination_reason.take();
    if let Some(code) = extras.after_evolve_termination.take() {
        stage.has_termination_code = true;
        stage.termination_code = code;
    }
    let results_dir = output_root.join(&ctrl.astero_results_directory);
    if ctrl.save_info_for_last_model {
        let vals = extras.eval_constraint_values(&model)?;
        let last_sample = eval_model_astero_sample_with_output_root(
            &model,
            ctrl,
            &vals,
            params,
            sample_number,
            case_dir,
            output_root,
        )?;
        let fname = ctrl.last_model_save_info_filename.trim();
        let fname = if fname.is_empty() {
            "last_model_info.data"
        } else {
            fname
        };
        fs::create_dir_all(&results_dir).map_err(|e| {
            StarError::IoError(format!(
                "failed creating astero_results_directory '{}': {e}",
                results_dir.display()
            ))
        })?;
        let report_text = format_show_best_report(ctrl, &last_sample)?;
        let p = results_dir.join(fname);
        fs::write(&p, report_text).map_err(|e| {
            StarError::IoError(format!(
                "failed writing last_model_save_info_filename '{}': {e}",
                p.display()
            ))
        })?;
    }
    let best = extras.best_sample.map_or_else(
        || failed_sample_result(&model, params, sample_number),
        Ok,
    )?;
    Ok(TrackRunOutcome {
        sample: best,
        stage,
        model,
        track_astero_reason,
        wrote_history,
    })
}
