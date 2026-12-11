// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-track asteroseismic search driver (`run_star_astero`) and case hook
//! interface (`astero/private/astero_run_support.f90:36-256`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_num::SimplexOp;
use spyres_star::controls::StarError;
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{
    run_inlist_stage_with_logs, StageRunReport, StarLogsOptions,
};
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::state::model::StarModel;

use crate::eval::sample::{
    eval_model_astero_sample_with_output_root, AsteroSampleResult,
};
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use crate::search::best_report::{
    format_show_best_report, write_best_sample_file,
};
use crate::search::methods::{
    build_scan_grid_params, checked_active_search_params,
    extract_simplex_restart, run_powell_driver, run_simplex_driver,
};
use crate::search::sample_io::{
    read_samples_from_file, write_search_results_table,
};
use crate::search::track_extras::{
    AsteroTrackExtras, SampleAverages, FAILED_TRACK_CHI2,
};

/// Complete multi-track optimization report returned by [`run_star_astero`].
#[derive(Debug, Clone)]
pub struct AsteroSearchReport {
    /// Optimization driver name (`search_type`).
    pub search_type: String,
    /// Per-track best-fitting sample summaries in evaluation order.
    pub samples: Vec<AsteroSampleResult>,
    /// 0-based index of the minimum-$\chi^2$ sample in `samples`.
    pub best_sample_idx: Option<usize>,
    /// Minimum $\chi^2$ achieved across all evaluated tracks.
    pub best_chi2: f64,
    /// Total Henyey evolutionary steps taken across all tracks.
    pub total_steps: usize,
    /// Per-track evolutionary stage reports in evaluation order.
    pub track_stages: Vec<StageRunReport>,
    /// Termination code of the track that achieved `best_chi2`, if any.
    pub best_termination: Option<String>,
    /// Termination code of the last evaluated track.
    pub last_termination: String,
    /// Final model of the last evaluated track (for restart parity checks).
    pub last_model: Option<StarModel>,
}

/// A case's own `set_param` and `set_constraint_value` from its
/// `run_star_extras.f90` (for example
/// `astero/test_suite/fast_newuoa/src/run_star_extras.f90:58-184`).
///
/// Upstream `astero_extras_controls` calls `set_param` for every named search
/// parameter, in index order, before the model is loaded or built
/// (`astero/private/extras_support.f90:974-988`). Both routines are case
/// code, so they are supplied by the caller (test-side extras) and never by
/// this crate.
pub trait AsteroCaseHooks {
    /// Applies parameter `name` (as written in `param_name(i)`) with value
    /// `val` to the run's `&star_job` and `&controls` in `bundle`.
    ///
    /// # Errors
    /// Returns [`StarError`] when the case's `set_param` reports `ierr /= 0`
    /// (for example an unknown `name`).
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError>;

    /// The case's `set_constraint_value` (for example
    /// `astero/test_suite/fast_newuoa/src/run_star_extras.f90:58-112`):
    /// the current value of constraint `name` (as written in
    /// `constraint_name(i)`) for `model`. Upstream calls it for every named
    /// constraint before `check_limits` (`extras_support.f90:204-209`).
    ///
    /// # Errors
    /// Returns [`StarError`] when the case's routine fails (`ierr /= 0`).
    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError>;

    /// Optional `extras_after_evolve` hook invoked at the end of a track
    /// (`astero/private/extras_support.f90:1116`), receiving the final model
    /// and the running `best_chi2` (`-1.0` when no accepted sample exists yet;
    /// `astero/private/astero_run_support.f90:220`).
    ///
    /// Returning `Ok(Some(code))` records a custom post-evolve termination code
    /// such as `"xtra1"`
    /// (`astero/test_suite/example_astero/src/run_star_extras.f90:214`),
    /// overriding the track's [`StageRunReport`] termination code and updating
    /// [`AsteroSearchReport::last_termination`] and
    /// [`AsteroSearchReport::best_termination`].
    fn extras_after_evolve(
        &mut self,
        _model: &StarModel,
        _best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        Ok(None)
    }

    /// [`Self::extras_after_evolve`] with the search state that
    /// `astero_def` module variables give a case's routine: the controls
    /// (`num_digits`, `sample_results_prefix`, `best_model_*_filename`), the
    /// resolved `astero_results_directory` and the number of the sample the
    /// track will become, `sample_number + 1` (`sample_number` is not
    /// incremented until `eval1` returns,
    /// `astero/private/astero_run_support.f90:241-254`). The default calls
    /// [`Self::extras_after_evolve`].
    ///
    /// The `best_model_*` files of the track have already been written to
    /// `results_dir` when this runs (`extras_support.f90:780-858`).
    ///
    /// # Errors
    /// Same as [`Self::extras_after_evolve`].
    fn extras_after_evolve_for_sample(
        &mut self,
        model: &StarModel,
        best_chi2: f64,
        ctrl: &AsteroSearchControls,
        results_dir: &Path,
        next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        let _ = (ctrl, results_dir, next_sample_number);
        self.extras_after_evolve(model, best_chi2)
    }

    /// Whether `other_after_get_chi2` is enabled for this run
    /// (`use_other_after_get_chi2`, `astero/private/extras_support.f90:436`).
    fn use_other_after_get_chi2(&self) -> bool {
        false
    }

    /// Optional `other_after_get_chi2` hook called immediately after
    /// `get_chi2` returns (`astero/private/extras_support.f90:436-443`).
    ///
    /// Returning `Err(_)` mirrors `ierr /= 0` and terminates the track.
    ///
    /// # Errors
    /// Returns [`StarError`] when the user hook fails (`ierr /= 0`).
    fn other_after_get_chi2(
        &mut self,
        _model: &StarModel,
        _chi2: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Optional per-step `extras_check_model` hook called alongside
    /// `do_astero_extras_check_model` (`astero/private/extras_support.f90:898-908`).
    fn extras_check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }

    /// Optional per-step `extras_finish_step` hook invoked inside
    /// `astero_extras_finish_step` (`astero/private/extras_support.f90:932`).
    fn extras_finish_step(
        &mut self,
        _model: &mut StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }
}

/// Value of the search parameter named `name` in `params`, by the slot the
/// inlist parser assigned to that name (`inlist_parser.rs`).
fn param_value(params: &AsteroParamSet, name: &str) -> Option<f64> {
    Some(match name.to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => params.initial_mass,
        "initial_y" | "y" => params.initial_y,
        "initial_feh" | "feh" => params.initial_feh,
        "alpha" => params.alpha,
        "f_ov" => params.f_ov,
        "my_param1" | "semiconv" => params.my_param1,
        "my_param2" | "thermohal" => params.my_param2,
        "my_param3" | "diffusion" => params.my_param3,
        _ => return None,
    })
}

pub(crate) fn apply_params_to_bundle(
    bundle: &mut InlistBundle,
    ctrl: &AsteroSearchControls,
    params: &AsteroParamSet,
    mut set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<(), StarError> {
    // `astero_extras_controls` returns immediately after hook registration when
    // `astero_just_call_my_extras_check_model` is true
    // (`astero/private/extras_support.f90:969`).
    if bundle.job.astero_just_call_my_extras_check_model {
        return Ok(());
    }
    // `astero_extras_controls` calls the case's `set_param` for every named
    // parameter in index order (`astero/private/extras_support.f90:974-988`).
    for raw in &ctrl.param_names {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let val = param_value(params, name).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "astero param_name '{name}' has no parameter slot"
            ))
        })?;
        let hook = set_param.as_deref_mut().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "astero search parameter '{name}' needs the case's set_param \
                 from its run_star_extras.f90 \
                 (astero/private/extras_support.f90:974-988), but no \
                 set_param hook was supplied"
            ))
        })?;
        hook.set_param(bundle, ctrl, name, val)?;
    }
    Ok(())
}

/// Clears best-sample accumulators (`zero_best_info`,
/// `astero/private/astero_run_support.f90:1105-1124`).
#[doc(hidden)]
pub fn zero_best_info(sample: &mut AsteroSampleResult) {
    sample.chi2 = 0.0;
    sample.chi2_seismo = 0.0;
    sample.chi2_spectro = 0.0;
    sample.chi2_radial = 0.0;
    sample.chi2_r010 = 0.0;
    sample.chi2_r02 = 0.0;
    sample.age_yr = 0.0;
    sample.constraint_values = [0.0; MAX_CONSTRAINTS];
    sample.delta_nu_uhz = 0.0;
    sample.nu_max_uhz = 0.0;
    sample.surf_coef1 = 0.0;
    sample.surf_coef2 = 0.0;
    sample.model_number = 0;
    for l in 0..4 {
        sample.model_orders[l].clear();
        sample.model_freqs[l].clear();
        sample.model_freqs_corr[l].clear();
        sample.model_inertias[l].clear();
    }
    sample.model_r01.clear();
    sample.model_r10.clear();
    sample.model_r02.clear();
}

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
    let output_root = logs_opts.output_root.unwrap_or(case_dir);
    // Measured emulation (#169, #796, #1058; [Parity] #1058): upstream
    // `astero_def.f90:590` leaves `surf_coef1`/`surf_coef2` uninitialized in
    // module storage until the first `get_freq_corr`; MESA `26.4.1` `v4`
    // histories read `+0.0` (`0.0000000000000000E+000`).
    let mut surf_coefs = (0.0, 0.0);
    let mut module_ratios: Option<AsteroSampleResult> = None;
    run_track(
        base_bundle,
        ctrl,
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
    )
}

/// One track of a search, with the sample averages of the tracks before it
/// (`eval1`, `astero/private/astero_run_support.f90:193-256`).
#[allow(clippy::too_many_arguments)]
fn run_track(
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
) -> Result<(AsteroSampleResult, StageRunReport, StarModel), StarError> {
    let mut bundle = base_bundle.clone();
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
    let mut extras = AsteroTrackExtras {
        ctrl,
        hooks: set_param,
        after_evolve_termination: None,
        params,
        sample_number,
        case_dir,
        output_root,
        best_sample: None,
        best_model: None,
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
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)?;
    let mut logs_writer = logs_opts.build_writer(&mut model, case_dir, None)?;
    let mut stage = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        max_steps_cap,
        logs_writer.as_mut(),
    )?;
    *surf_coefs = (extras.current_surf_coef1, extras.current_surf_coef2);
    module_ratios.clone_from(&extras.module_ratios);
    if let Some(err) = extras.eval_error.take() {
        return Err(err);
    }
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
    Ok((best, stage, model))
}

/// Runs the multi-track asteroseismic search driver (`run_star_astero` in
/// `astero/public/astero_lib.f90:41-57`, `do_run_star_astero` in
/// `astero/private/astero_run_support.f90:36-191`).
pub fn run_star_astero(
    case_dir: &Path,
    entry_inlist: &str,
    max_steps_per_stage: Option<usize>,
    ctrl: &AsteroSearchControls,
) -> Result<AsteroSearchReport, StarError> {
    run_star_astero_with_logs(
        case_dir,
        entry_inlist,
        max_steps_per_stage,
        ctrl,
        StarLogsOptions::default(),
    )
}

/// Runs the multi-track asteroseismic search driver while streaming `LOGS/` and
/// search results into `logs_opts.output_root` when requested (`#143`).
pub fn run_star_astero_with_logs(
    case_dir: &Path,
    entry_inlist: &str,
    max_steps_per_stage: Option<usize>,
    ctrl: &AsteroSearchControls,
    logs_opts: StarLogsOptions<'_>,
) -> Result<AsteroSearchReport, StarError> {
    run_star_astero_with_options(
        case_dir,
        entry_inlist,
        max_steps_per_stage,
        ctrl,
        logs_opts,
        InlistLoadOptions::default(),
    )
}

/// Runs the multi-track asteroseismic search driver with explicit [`InlistLoadOptions`].
pub fn run_star_astero_with_options(
    case_dir: &Path,
    entry_inlist: &str,
    max_steps_per_stage: Option<usize>,
    ctrl: &AsteroSearchControls,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
) -> Result<AsteroSearchReport, StarError> {
    run_star_astero_with_case_hooks(
        case_dir,
        entry_inlist,
        max_steps_per_stage,
        ctrl,
        logs_opts,
        inlist_opts,
        None,
    )
}

/// [`run_star_astero_with_options`] with the case's `set_param` hook
/// ([`AsteroCaseHooks`]), called for every track.
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or a track fails.
pub fn run_star_astero_with_case_hooks(
    case_dir: &Path,
    entry_inlist: &str,
    max_steps_per_stage: Option<usize>,
    ctrl: &AsteroSearchControls,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    mut set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<AsteroSearchReport, StarError> {
    // One astero run is one upstream process: the `save`d state of ADIPLS
    // starts fresh (`astero_run_support.f90:117-124`) and is shared by every
    // track of this search.
    if ctrl.oscillation_code.trim().eq_ignore_ascii_case("adipls") {
        crate::pulse::adipls_support::AsteroAdipls::begin_run(case_dir);
    }
    let base_bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        entry_inlist,
        inlist_opts,
    )?;
    let results_base = logs_opts.output_root.unwrap_or(case_dir);
    let out_dir: PathBuf = results_base.join(&ctrl.astero_results_directory);
    fs::create_dir_all(&out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create astero results directory '{}': {e}",
            out_dir.display()
        ))
    })?;

    let mut smoke_ctrl;
    let active_ctrl = if max_steps_per_stage.is_some() {
        smoke_ctrl = ctrl.clone();
        (smoke_ctrl.simplex_itermax, smoke_ctrl.simplex_fcn_calls_max) = (1, 2);
        // NEWUOA needs MAXFUN >= NPT: with fewer calls upstream returns X
        // from an unset XOPT (`mod_newuoa.f:432-436, 691`, Deferred bug #755),
        // so the bounded smoke run allows exactly the NPT = 2n+1 initial
        // interpolation points.
        let n_newuoa = checked_active_search_params(&smoke_ctrl)?.len();
        (
            smoke_ctrl.newuoa_max_fcn_calls,
            smoke_ctrl.bobyqa_max_fcn_calls,
        ) = (2 * n_newuoa + 1, 2 * n_newuoa + 1);
        &smoke_ctrl
    } else {
        ctrl
    };
    let track_cap = if max_steps_per_stage.is_some() {
        1
    } else {
        usize::MAX
    };
    let want_logs = logs_opts.output_root.is_some()
        || logs_opts.explicit_history_file.is_some();
    active_ctrl.write_controls_if_requested(results_base)?;
    let st = active_ctrl.search_type.trim().to_ascii_lowercase();
    let mut best_chi2_seen = f64::INFINITY;
    let mut best_termination: Option<String> = None;
    let (mut samples, mut total_steps, mut tracks_evaluated) =
        (Vec::new(), 0usize, 0usize);
    let mut scan_grid_skip = 0usize;
    let mut scan_grid_total: Option<usize> = None;
    let mut initial_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)> = None;
    if st == "scan_grid" {
        let grid_len = build_scan_grid_params(active_ctrl).len();
        scan_grid_total = Some(grid_len);
        if active_ctrl.restart_scan_grid_from_file
            && max_steps_per_stage.is_none()
        {
            let prior = read_samples_from_file(
                &out_dir.join(&active_ctrl.scan_grid_output_filename),
                active_ctrl,
            )?;
            for s in &prior {
                if s.chi2.is_finite() && s.chi2 < best_chi2_seen {
                    best_chi2_seen = s.chi2;
                }
            }
            scan_grid_skip = prior.len();
            samples = prior;
        }
    } else if st == "simplex"
        && active_ctrl.restart_simplex_from_file
        && max_steps_per_stage.is_none()
    {
        let prior = read_samples_from_file(
            &out_dir.join(&active_ctrl.simplex_output_filename),
            active_ctrl,
        )?;
        let (kept, verts, f_vals) =
            extract_simplex_restart(active_ctrl, &prior)?;
        for s in &kept {
            if s.chi2.is_finite() && s.chi2 < best_chi2_seen {
                best_chi2_seen = s.chi2;
            }
        }
        samples = kept;
        initial_simplex = Some((verts, f_vals));
    }

    let force_first = base_bundle.job.astero_just_call_my_extras_check_model;
    let effective_st = if force_first {
        "use_first_values"
    } else {
        st.as_str()
    };
    let is_powell =
        !force_first && (effective_st == "newuoa" || effective_st == "bobyqa");
    let (mut last_termination, mut last_model) = (String::new(), None);
    let mut track_stages: Vec<StageRunReport> = Vec::new();
    // Measured emulation (#169, #796, #1058; [Parity] #1058): upstream
    // `astero_def.f90:590` leaves `surf_coef1`/`surf_coef2` uninitialized in
    // module storage until the first `get_freq_corr`; MESA `26.4.1` `v4`
    // histories read `+0.0` (`0.0000000000000000E+000`).
    let mut last_surf_coefs = (0.0, 0.0);
    let mut last_module_ratios: Option<AsteroSampleResult> = None;
    let mut eval_param_set = |p: AsteroParamSet,
                              op_code: Option<SimplexOp>|
     -> Result<f64, StarError> {
        if tracks_evaluated >= track_cap {
            return Ok(FAILED_TRACK_CHI2);
        }
        tracks_evaluated += 1;
        let next_sample_num =
            samples.iter().map(|s| s.sample_number).max().unwrap_or(0) + 1;
        let sample_hist_path =
            out_dir.join(format!("sample_{tracks_evaluated:04}_history.data"));
        let trial_logs = if want_logs {
            StarLogsOptions {
                output_root: None,
                explicit_history_file: Some(sample_hist_path.as_path()),
                history_interval_override: logs_opts.history_interval_override,
                write_profiles_override: Some(false),
            }
        } else {
            StarLogsOptions::default()
        };
        let (mut sample, stage, m) = run_track(
            &base_bundle,
            active_ctrl,
            p,
            next_sample_num,
            max_steps_per_stage,
            case_dir,
            results_base,
            trial_logs,
            set_param
                .as_mut()
                .map(|h| &mut **h as &mut dyn AsteroCaseHooks),
            SampleAverages::from_samples(&samples, active_ctrl),
            &mut last_surf_coefs,
            &mut last_module_ratios,
        )?;
        sample.op_code = op_code;
        total_steps += stage.steps_taken;
        let stage_term = stage.termination_code.clone();
        track_stages.push(stage);
        last_termination.clone_from(&stage_term);
        let c2 = sample.chi2;
        let accepted = c2.is_finite() && c2 < 1.0e90;
        // Upstream `eval1` calls `run1_star` once per track
        // (`astero_run_support.f90:224-229`), and every run reopens
        // `LOGS/history.data` without `position='append'` because
        // `doing_first_model_of_run` is set (`star/private/history.f90:313-321`).
        // The history left at the end of a search is therefore the last
        // track's, accepted or not, so every track overwrites it here (#430).
        if want_logs && sample_hist_path.is_file() {
            if let Some(exp_dst) = logs_opts.explicit_history_file {
                if let Some(parent) = exp_dst.parent() {
                    fs::create_dir_all(parent).map_err(|e| {
                        StarError::IoError(format!(
                            "failed to create history dir '{}': {e}",
                            parent.display()
                        ))
                    })?;
                }
                fs::copy(&sample_hist_path, exp_dst).map_err(|e| {
                    StarError::IoError(format!(
                        "failed copying history to '{}': {e}",
                        exp_dst.display()
                    ))
                })?;
            } else if let Some(out_root) = logs_opts.output_root {
                let dst_dir = out_root.join(&m.controls.output.log_directory);
                fs::create_dir_all(&dst_dir).map_err(|e| {
                    StarError::IoError(format!(
                        "failed creating log dir '{}': {e}",
                        dst_dir.display()
                    ))
                })?;
                let dst_hist =
                    dst_dir.join(&m.controls.output.star_history_name);
                fs::copy(&sample_hist_path, &dst_hist).map_err(|e| {
                    StarError::IoError(format!(
                        "failed copying history to '{}': {e}",
                        dst_hist.display()
                    ))
                })?;
            }
        }
        last_model = Some(m);
        if accepted {
            if c2 < best_chi2_seen {
                best_chi2_seen = c2;
                best_termination = Some(stage_term);
            }
            sample.sample_number = next_sample_num;
            if active_ctrl.write_best_model_data_for_each_sample {
                write_best_sample_file(
                    &out_dir,
                    active_ctrl,
                    &sample,
                    last_module_ratios.as_ref(),
                )?;
            }
            samples.push(sample);
            Ok(c2)
        } else {
            if is_powell && max_steps_per_stage.is_none() && samples.is_empty()
            {
                return Err(StarError::InvalidInput(String::from(
                    "failed to find chi^2 on 1st try; must give 'first' values that yield a chi^2 result",
                )));
            }
            // Upstream `eval1` / `simplex_f` (`astero_run_support.f90:241-246,
            // 510-526,749-753`): uncapped failed tracks in `scan_grid` zero
            // best fields, assign `best_chi2 = 999999d0`, and call
            // `save_best_for_sample`; bounded smoke runs also push the sentinel
            // entry so smoke diagnostics report a track.
            if max_steps_per_stage.is_some() {
                if best_termination.is_none() {
                    best_termination = Some(stage_term);
                }
                samples.push(sample);
            } else if effective_st == "scan_grid" {
                zero_best_info(&mut sample);
                sample.chi2 = 999_999.0;
                sample.sample_number = next_sample_num;
                samples.push(sample);
            }
            Ok(FAILED_TRACK_CHI2)
        }
    };

    let results_fname = match effective_st {
        "from_file" => {
            for p in active_ctrl
                .read_parameters_from_file(case_dir)?
                .into_iter()
                .take(track_cap)
            {
                let _ = eval_param_set(p, None)?;
            }
            &active_ctrl.from_file_output_filename
        }
        "scan_grid" => {
            for p in build_scan_grid_params(active_ctrl)
                .into_iter()
                .skip(scan_grid_skip)
                .take(track_cap)
            {
                let _ = eval_param_set(p, None)?;
            }
            &active_ctrl.scan_grid_output_filename
        }
        "simplex" => {
            run_simplex_driver(
                active_ctrl,
                initial_simplex,
                &mut eval_param_set,
            )?;
            &active_ctrl.simplex_output_filename
        }
        "newuoa" | "bobyqa" => {
            run_powell_driver(
                active_ctrl,
                effective_st == "bobyqa",
                &mut |p| eval_param_set(p, None),
            )?;
            if effective_st == "bobyqa" {
                &active_ctrl.bobyqa_output_filename
            } else {
                &active_ctrl.newuoa_output_filename
            }
        }
        "use_first_values" => {
            let _ = eval_param_set(active_ctrl.first_params(), None)?;
            &active_ctrl.scan_grid_output_filename
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "unrecognized astero search_type '{other}'"
            )));
        }
    };
    write_search_results_table(
        &out_dir.join(results_fname),
        active_ctrl,
        &samples,
        scan_grid_total,
    )?;
    let best_sample_idx = samples
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.chi2.total_cmp(&b.chi2))
        .map(|(i, _)| i);
    let best_chi2 = best_sample_idx.map_or(f64::INFINITY, |i| samples[i].chi2);
    Ok(AsteroSearchReport {
        search_type: ctrl.search_type.clone(),
        samples,
        best_sample_idx,
        best_chi2,
        total_steps,
        track_stages,
        best_termination,
        last_termination,
        last_model,
    })
}
