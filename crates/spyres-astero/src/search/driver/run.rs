// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-track search orchestration (`do_run_star_astero` / `run_star_astero`)
//! across grid, scan, simplex, BOBYQA, and NEWUOA drivers.

use std::fs;
use std::path::{Path, PathBuf};

use spyres_num::SimplexOp;
use spyres_schema::provenance::{FrozenControls, ProvenanceValue};
use spyres_star::controls::StarError;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{StageRunReport, StarLogsOptions};

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{AsteroParamSet, AsteroSearchControls};
use crate::inlist::overrides::override_astero_control;
use crate::search::best_report::write_best_sample_file;
use crate::search::methods::{
    build_scan_grid_params, checked_active_search_params,
    extract_simplex_restart, run_powell_driver, run_simplex_driver,
};
use crate::search::sample_io::{
    read_samples_from_file, write_search_results_table,
};
use crate::search::track_extras::{SampleAverages, FAILED_TRACK_CHI2};

use super::hooks::{zero_best_info, AsteroCaseHooks};
use super::track::{
    init_obs_controls_for_bundle, run_track, PersistentStarState,
    TrackRunOutcome,
};
use super::AsteroSearchReport;

fn copy_file_creating_parent(
    src: &Path,
    dst: &Path,
    label: &str,
) -> Result<(), StarError> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| {
            StarError::IoError(format!(
                "failed creating dir '{}': {e}",
                parent.display()
            ))
        })?;
    }
    fs::copy(src, dst).map_err(|e| {
        StarError::IoError(format!(
            "failed copying {label} to '{}': {e}",
            dst.display()
        ))
    })?;
    Ok(())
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
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<AsteroSearchReport, StarError> {
    let frozen = FrozenControls::freeze_initial(
        ctrl.clone(),
        "stage_1",
        "astero_search_controls",
        entry_inlist,
    );
    run_star_astero_frozen_with_case_hooks(
        case_dir,
        entry_inlist,
        max_steps_per_stage,
        &frozen,
        logs_opts,
        inlist_opts,
        set_param,
    )
}

/// [`run_star_astero_with_case_hooks`] preserving the caller's session
/// [`FrozenControls`] write log (including `mesa_dir` env overrides).
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or a track fails.
pub fn run_star_astero_frozen_with_case_hooks(
    case_dir: &Path,
    entry_inlist: &str,
    max_steps_per_stage: Option<usize>,
    ctrl: &FrozenControls<AsteroSearchControls>,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<AsteroSearchReport, StarError> {
    let base_bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        entry_inlist,
        inlist_opts,
    )?;
    run_star_astero_from_frozen_bundle_with_case_hooks(
        &base_bundle,
        max_steps_per_stage,
        ctrl,
        logs_opts,
        inlist_opts,
        set_param,
    )
}

/// Runs the multi-track asteroseismic search driver directly from a
/// pre-resolved [`InlistBundle`] without re-reading Fortran `inlist` files
/// (`#1827`).
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or a track fails.
pub fn run_star_astero_from_bundle_with_case_hooks(
    base_bundle: &InlistBundle,
    max_steps_per_stage: Option<usize>,
    ctrl: &AsteroSearchControls,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<AsteroSearchReport, StarError> {
    let frozen = FrozenControls::freeze_initial(
        ctrl.clone(),
        "stage_1",
        "astero_search_controls",
        &base_bundle.entry_inlist,
    );
    run_star_astero_from_frozen_bundle_with_case_hooks(
        base_bundle,
        max_steps_per_stage,
        &frozen,
        logs_opts,
        inlist_opts,
        set_param,
    )
}

/// [`run_star_astero_from_bundle_with_case_hooks`] preserving the caller's
/// session [`FrozenControls`] write log and returning the updated log in
/// [`AsteroSearchReport::astero_write_log`].
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or a track fails.
pub fn run_star_astero_from_frozen_bundle_with_case_hooks(
    base_bundle: &InlistBundle,
    max_steps_per_stage: Option<usize>,
    ctrl: &FrozenControls<AsteroSearchControls>,
    logs_opts: StarLogsOptions<'_>,
    _inlist_opts: InlistLoadOptions,
    mut set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<AsteroSearchReport, StarError> {
    let case_dir = base_bundle.case_dir.as_path();
    // One astero run is one upstream process: the `save`d state of ADIPLS
    // starts fresh (`astero_run_support.f90:117-124`) and is shared by every
    // track of this search.
    if ctrl.oscillation_code.trim().eq_ignore_ascii_case("adipls") {
        crate::pulse::adipls_support::AsteroAdipls::begin_run(case_dir);
    }
    let results_base = logs_opts.output_root.unwrap_or(case_dir);
    let out_dir: PathBuf = results_base.join(&ctrl.astero_results_directory);
    fs::create_dir_all(&out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create astero results directory '{}': {e}",
            out_dir.display()
        ))
    })?;

    let mut active_ctrl = ctrl.clone();
    if max_steps_per_stage.is_some() {
        override_astero_control(
            &mut active_ctrl,
            "astero_search_controls",
            "simplex_itermax",
            None,
            &ProvenanceValue::Int(1),
            "runner:max_steps_cap",
            "bounded smoke run",
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        override_astero_control(
            &mut active_ctrl,
            "astero_search_controls",
            "simplex_fcn_calls_max",
            None,
            &ProvenanceValue::Int(2),
            "runner:max_steps_cap",
            "bounded smoke run",
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        // NEWUOA needs MAXFUN >= NPT: with fewer calls upstream returns X
        // from an unset XOPT (`mod_newuoa.f:432-436, 691`, Deferred bug #755),
        // so the bounded smoke run allows exactly the NPT = 2n+1 initial
        // interpolation points.
        let n_newuoa = checked_active_search_params(&active_ctrl)?.len();
        let npt = i64::try_from(2 * n_newuoa + 1).unwrap_or(i64::MAX);
        override_astero_control(
            &mut active_ctrl,
            "astero_search_controls",
            "newuoa_max_fcn_calls",
            None,
            &ProvenanceValue::Int(npt),
            "runner:max_steps_cap",
            "bounded smoke run",
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        override_astero_control(
            &mut active_ctrl,
            "astero_search_controls",
            "bobyqa_max_fcn_calls",
            None,
            &ProvenanceValue::Int(npt),
            "runner:max_steps_cap",
            "bounded smoke run",
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    }
    let track_cap = if max_steps_per_stage.is_some() {
        1
    } else {
        usize::MAX
    };
    let want_logs = logs_opts.output_root.is_some()
        || logs_opts.explicit_history_file.is_some();
    active_ctrl.write_controls_if_requested(results_base)?;
    init_obs_controls_for_bundle(base_bundle, &mut active_ctrl)?;
    let active_ctrl = &active_ctrl;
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
            // `astero/private/astero_run_support.f90:399-405` (#1389):
            // save `scan_grid_skip_number = sample_number`, then reset
            // `sample_number = 0` without reading uninitialized `sample_chi2`.
            scan_grid_skip = prior.len();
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
    let mut persistent_state = PersistentStarState::from_job(&base_bundle.job);
    let tracks_dir = results_base.join("tracks");
    let mut written_track_histories: usize = 0;
    let mut eval_param_set = |p: AsteroParamSet,
                              op_code: Option<SimplexOp>|
     -> Result<f64, StarError> {
        if tracks_evaluated >= track_cap {
            return Ok(FAILED_TRACK_CHI2);
        }
        tracks_evaluated += 1;
        let okay_to_restart = tracks_evaluated == 1;
        let next_sample_num =
            samples.iter().map(|s| s.sample_number).max().unwrap_or(0) + 1;
        let pending_hist_path = if logs_opts.save_search_tracks {
            tracks_dir.join(format!(
                "sample_{:04}_history.data",
                written_track_histories + 1
            ))
        } else {
            out_dir.join(".pending_track_history.data")
        };
        let trial_logs = if let Some(out_root) = logs_opts.output_root {
            // Stream `LOGS/history.data`, `LOGS/profile*.data`, and
            // `LOGS/profiles.index` directly under `out_root` across tracks,
            // matching upstream `eval1` (`astero_run_support.f90:224-229`).
            StarLogsOptions {
                output_root: Some(out_root),
                explicit_history_file: None,
                history_interval_override: logs_opts.history_interval_override,
                write_profiles_override: logs_opts.write_profiles_override,
                save_search_tracks: false,
            }
        } else if logs_opts.explicit_history_file.is_some() {
            if logs_opts.save_search_tracks {
                fs::create_dir_all(&tracks_dir).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create astero tracks directory '{}': {e}",
                        tracks_dir.display()
                    ))
                })?;
            }
            StarLogsOptions {
                output_root: None,
                explicit_history_file: Some(pending_hist_path.as_path()),
                history_interval_override: logs_opts.history_interval_override,
                write_profiles_override: Some(false),
                save_search_tracks: false,
            }
        } else {
            StarLogsOptions::default()
        };
        let TrackRunOutcome {
            mut sample,
            stage,
            model: m,
            track_astero_reason,
            wrote_history,
        } = run_track(
            base_bundle,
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
            &mut persistent_state,
            okay_to_restart,
        )?;
        sample.op_code = op_code;
        let track_steps = stage.steps_taken;
        total_steps += track_steps;
        let stage_term = stage
            .termination_code_opt()
            .map(str::to_owned)
            .or(track_astero_reason)
            .unwrap_or_else(|| stage.termination_code.clone());
        track_stages.push(stage);
        last_termination.clone_from(&stage_term);
        let c2 = sample.chi2;
        let accepted = c2.is_finite() && c2 < 1.0e90;
        // Upstream `eval1` calls `run1_star` once per track
        // (`astero_run_support.f90:224-229`), and every run reopens
        // `LOGS/history.data` without `position='append'` when it writes a
        // row (`star/private/history.f90:313-321`). On 0-step tracks,
        // `stop_is_requested` and `max_age` run `terminate_normal_evolve_loop`
        // (`star/job/run_star_support.f90:204-208, 254-260, 768-831`) and
        // emit model 0, whereas `extras_start_step` returning `terminate`
        // (`:194-198`) and abnormal `ResultReason` stops (`dt_is_zero` /
        // `min_timestep_limit`) write no rows. Gate archiving on
        // `wrote_history` (`history_rows_written() > 0`) and number
        // `tracks/sample_NNNN_history.data` contiguously `1..N` so prior-track
        // `LOGS/history.data` is never re-copied as a stale 0-row track and
        // skipped tracks never leave a numbering gap.
        if want_logs && wrote_history {
            if let Some(out_root) = logs_opts.output_root {
                let track_hist = out_root
                    .join(m.controls.output.log_directory.trim())
                    .join(m.controls.output.star_history_name.trim());
                if track_hist.is_file() {
                    if logs_opts.save_search_tracks {
                        written_track_histories += 1;
                        let sample_hist_path = tracks_dir.join(format!(
                            "sample_{written_track_histories:04}_history.data"
                        ));
                        copy_file_creating_parent(
                            &track_hist,
                            &sample_hist_path,
                            "track history",
                        )?;
                    }
                    if let Some(exp_dst) = logs_opts.explicit_history_file {
                        copy_file_creating_parent(
                            &track_hist,
                            exp_dst,
                            "history",
                        )?;
                    }
                }
            } else if let Some(exp_dst) = logs_opts.explicit_history_file {
                if pending_hist_path.is_file() {
                    if logs_opts.save_search_tracks {
                        written_track_histories += 1;
                    }
                    copy_file_creating_parent(
                        &pending_hist_path,
                        exp_dst,
                        "history",
                    )?;
                }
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
            Some(active_ctrl.from_file_output_filename.as_str())
        }
        "scan_grid" => {
            for p in build_scan_grid_params(active_ctrl)
                .into_iter()
                .skip(scan_grid_skip)
                .take(track_cap)
            {
                let _ = eval_param_set(p, None)?;
            }
            Some(active_ctrl.scan_grid_output_filename.as_str())
        }
        "simplex" => {
            run_simplex_driver(
                active_ctrl,
                initial_simplex,
                &mut eval_param_set,
            )?;
            Some(active_ctrl.simplex_output_filename.as_str())
        }
        "newuoa" | "bobyqa" => {
            run_powell_driver(
                active_ctrl,
                effective_st == "bobyqa",
                &mut |p| eval_param_set(p, None),
            )?;
            if effective_st == "bobyqa" {
                Some(active_ctrl.bobyqa_output_filename.as_str())
            } else {
                Some(active_ctrl.newuoa_output_filename.as_str())
            }
        }
        "use_first_values" => {
            // `astero/private/astero_run_support.f90:171-174`: single `eval1`
            // call writes no search-results summary table.
            let _ = eval_param_set(active_ctrl.first_params(), None)?;
            None
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "unrecognized astero search_type '{other}'"
            )));
        }
    };
    if let Some(results_fname) = results_fname {
        write_search_results_table(
            &out_dir.join(results_fname),
            active_ctrl,
            &samples,
            scan_grid_total,
        )?;
    }
    let best_sample_idx = samples
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.chi2.total_cmp(&b.chi2))
        .map(|(i, _)| i);
    let best_chi2 = best_sample_idx.map_or(f64::INFINITY, |i| samples[i].chi2);
    let astero_write_log = Some(active_ctrl.write_log().clone());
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
        astero_write_log,
    })
}
