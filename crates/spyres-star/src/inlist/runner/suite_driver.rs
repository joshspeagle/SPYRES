// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `./rn` test-suite runner and `.photo` restart parity harness.

use std::fs;
use std::path::Path;
use std::time::Instant;

use super::extras_traits::{
    install_star_aux_hooks, DefaultStarExtras, StarExtras,
};
use super::helpers::{
    termination_code_string_okay_opt, CaseRunReport, StageRunReport,
    StarLogsOptions,
};
use super::stage_stepper::run_inlist_stage_with_logs_inner;
use crate::controls::StarError;
use crate::evolve::evolve::star_evolve_step;
use crate::init::job_init::{
    init_or_update_model_from_bundle_outcome, InitModelOutcome,
};
use crate::init::rn_parser::{parse_rn_stages_with_multi_stars, RnStage};
use crate::inlist::parser::{InlistBundle, InlistLoadOptions};
use crate::io::history_cols_legacy::{extract_history_row, HistoryRow};
use crate::io::logs_writer::StarLogsWriter;
use crate::io::model_io::{
    compute_photo_checksum, load_photo_bytes, write_photo_bytes,
};
use crate::state::case_staging::TempCaseStaging;
use crate::state::model::StarModel;

/// Verifies bit-identical `.photo` restart parity on `model`:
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
    // Clear age-stop limits on the cloned parity models so a model that ended
    // at `max_age`, `max_age_in_days`, or `max_age_in_seconds` can still take
    // `n_verify_steps` continuation steps instead of immediately returning
    // `StarError::Terminated`.
    continued.controls.max_age = -1.0;
    continued.controls.ts_stop.max_age_in_days = -1.0;
    continued.controls.max_age_in_seconds = None;
    continued
        .controls
        .ts_stop
        .num_adjusted_dt_steps_before_max_age = 0;
    continued.aux.step_hist.using_revised_max_yr_dt = false;
    if continued.dt_next <= 0.0 {
        let fallback_dt = continued.dt.max(continued.dt_old);
        if fallback_dt > 0.0 {
            continued.dt_next = fallback_dt;
        }
    }
    let do_remesh = continued.controls.okay_to_remesh
        && continued.controls.mesh_delta_coeff > 0.0;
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
    // process globals or working directories (#1656). A MESA restart is a new
    // process that defines the photo's net first; its reaction order matches
    // the continued run's only when that run defined its net with the same lazy
    // rates caches, which depends on the rate-table cache it started from, not
    // on the photo. This check compares photo state, so the restarted model
    // keeps the run, net definition, net search directory, and rate factors of
    // the continued one.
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

/// Executes all stages of an upstream MESA `test_suite` case directory
/// according to its `./rn` script (`skip_optional` controls whether
/// `MESA_SKIP_OPTIONAL` branches are skipped).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing or stage execution fails.
pub fn run_test_suite_case(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
) -> Result<CaseRunReport, StarError> {
    run_test_suite_case_with_logs(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        StarLogsOptions::default(),
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory while
/// optionally streaming incremental MESA-format `LOGS/history.data`,
/// `LOGS/profileN.data`, and `LOGS/profiles.index` files according to `logs_opts` (`#163`).
///
/// Uses default strict inlist validation (`allow_unsupported_controls = false`).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_logs(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
) -> Result<CaseRunReport, StarError> {
    run_test_suite_case_with_options(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        InlistLoadOptions::default(),
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory with
/// explicit `logs_opts` and `load_opts` (`#147`).
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_options(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
) -> Result<CaseRunReport, StarError> {
    let mut extras = DefaultStarExtras;
    run_test_suite_case_with_extras(
        orig_case_dir,
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        load_opts,
        &mut extras,
    )
}

/// Executes all stages of an upstream MESA `test_suite` case directory with
/// explicit `logs_opts`, `load_opts`, and caller-supplied [`StarExtras`] hooks.
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_extras(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
) -> Result<CaseRunReport, StarError> {
    let t0 = Instant::now();
    let staging = TempCaseStaging::new(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let _net_dir_guard = crate::micro::micro::NetSearchDirGuard::new(case_dir);
    extras.set_staged_case_dir(case_dir);
    extras
        .set_profile_output(logs_opts.write_profiles_override.unwrap_or(true));
    let output_dir = logs_opts.output_root.or_else(|| {
        logs_opts
            .explicit_history_file
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
    });
    extras.set_output_dir(output_dir);
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (rn_stages, multi_stars) =
        parse_rn_stages_with_multi_stars(case_dir, skip_optional)?;

    // Each `do_one` is a separate MESA process: nothing but files in the
    // work directory crosses a stage boundary, so the model of a finished
    // stage is kept only for the end-of-case assertions and never handed to
    // the next stage (`star/job/run_star_support.f90:do_load1_star`).
    let mut last_stage_model: Option<StarModel> = None;
    let mut stage_reports = Vec::with_capacity(rn_stages.len());
    let (mut total_steps, mut total_newton, mut total_retries) = (0, 0, 0);
    let mut photo_restart_verified = false;
    let mut terminated_in_init = false;
    let mut last_stage_terminated_by_extras = false;
    let mut all_required_terminations_ok = true;
    let mut abnormal_termination = false;

    let mut next_stage = 0;
    while next_stage < rn_stages.len() {
        let stage = &rn_stages[next_stage];
        // The `do_one` of a multi-star run (`./star` runs
        // `do_run_multi_stars`): its stars evolve together, one report each.
        if let Some(job) =
            multi_stars.as_ref().filter(|j| j.first_stage == next_stage)
        {
            next_stage += job.num_stars;
            let outcomes = crate::state::multi_stars::run_multi_stars(
                job,
                case_dir,
                load_opts,
                &logs_opts,
                extras,
                max_steps_per_stage,
            )?;
            let mut stop_case = false;
            abnormal_termination = false;
            for o in outcomes {
                let (rep, model) = (o.report, o.model);
                last_stage_terminated_by_extras = o.terminated_by_extras;
                // A star stopped by the multi-star loop (`stop_when_1st_finishes` or
                // `stopping_age`, `star/job/multi_stars_extras.inc:74-101`) ends with
                // `ResultReason::ForcedStop` rather than an evolve error.
                let stage_abnormal = !o.forced_stop
                    && model.aux.step_hist.result_reason
                        != crate::state::aux_hooks::ResultReason::Normal;
                abnormal_termination |= stage_abnormal;
                // A star the loop stopped never reaches
                // `terminate_normal_evolve_loop`, the only place upstream
                // checks `required_termination_code_string`
                // (`star/job/run_star_support.f90:828-842`).
                let stage_term_ok = o.forced_stop
                    || termination_code_string_okay_opt(
                        &model.job.required_termination_code_string,
                        rep.termination_code_opt(),
                    );
                if !stage_term_ok {
                    all_required_terminations_ok = false;
                }
                let is_capped_smoke = max_steps_per_stage.is_some()
                    && rep.termination_code == "max_steps_cap";
                if verify_restart
                    && !photo_restart_verified
                    && !abnormal_termination
                {
                    let (c1, c2) =
                        verify_photo_restart_parity(&model, 1, &*extras)?;
                    photo_restart_verified = c1 == c2;
                }
                total_steps += rep.steps_taken;
                total_newton += rep.total_newton_iterations;
                total_retries += rep.total_retries;
                stage_reports.push(rep);
                last_stage_model = Some(model);
                if stage_abnormal || (!stage_term_ok && !is_capped_smoke) {
                    stop_case = true;
                }
            }
            if stop_case || crate::io::stepdump::stage_dump_complete() {
                break;
            }
            continue;
        }
        next_stage += 1;
        match stage {
            RnStage::CopyCheckpoint { src_mod, dst_mod } => {
                last_stage_model = None;
                last_stage_terminated_by_extras = false;
                abnormal_termination = false;
                let (src, dst) =
                    (case_dir.join(src_mod), case_dir.join(dst_mod));
                if !src.exists() {
                    return Err(StarError::IoError(format!(
                        "missing checkpoint '{}' for copy to '{}'",
                        src.display(),
                        dst.display()
                    )));
                }
                fs::copy(&src, &dst).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to copy checkpoint {} -> {}: {e}",
                        src.display(),
                        dst.display()
                    ))
                })?;
            }
            RnStage::DoOne {
                inlist,
                output_mod,
                logs_dir,
            } => {
                crate::io::stepdump::begin_stage();
                crate::io::phase_tap::begin_stage();
                // Each `do_one` is one MESA process with its own rates state
                // (#1656).
                let _rates_run =
                    crate::micro::rates_run::RatesRunScope::enter_from_env()?;
                let bundle = InlistBundle::from_file_in_case_dir_with_options(
                    case_dir, inlist, load_opts,
                )?;
                // Remove stale stage output `.mod` before execution so a
                // `required_termination_code_string` mismatch cannot mask a
                // withheld save, and missing stage output fails loudly
                // (`star/test_suite/test_suite_helpers:22`).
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

                let mut model = match init_or_update_model_from_bundle_outcome(
                    &bundle, None, extras,
                )? {
                    InitModelOutcome::Model(m) => *m,
                    InitModelOutcome::Terminate(reason) => {
                        terminated_in_init = true;
                        let has_code = !reason.trim().is_empty();
                        if !termination_code_string_okay_opt(
                            &bundle.job.required_termination_code_string,
                            has_code.then_some(reason.as_str()),
                        ) {
                            all_required_terminations_ok = false;
                        }
                        stage_reports.push(StageRunReport {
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
                        });
                        break;
                    }
                };

                let mut stage_logs = logs_opts.build_writer_with_extras(
                    &mut model,
                    case_dir,
                    logs_dir.as_deref(),
                    extras,
                )?;
                extras.set_logs_dir(
                    stage_logs.as_ref().map(StarLogsWriter::log_dir),
                );

                let (rep, stage_terminated_by_extras) =
                    run_inlist_stage_with_logs_inner(
                        &mut model,
                        &bundle,
                        extras,
                        max_steps_per_stage,
                        stage_logs.as_mut(),
                    )?;
                last_stage_terminated_by_extras = stage_terminated_by_extras;

                let stage_abnormal = model.aux.step_hist.result_reason
                    != crate::state::aux_hooks::ResultReason::Normal;
                abnormal_termination = stage_abnormal;
                let stage_term_ok = termination_code_string_okay_opt(
                    &model.job.required_termination_code_string,
                    rep.termination_code_opt(),
                );
                if !stage_term_ok {
                    all_required_terminations_ok = false;
                }
                let is_capped_smoke = max_steps_per_stage.is_some()
                    && rep.termination_code == "max_steps_cap";
                let is_stepdump_done =
                    rep.termination_code == "stepdump_window_done";
                let stage_term_mismatch = !stage_term_ok && !is_capped_smoke;
                if verify_restart
                    && !photo_restart_verified
                    && !abnormal_termination
                {
                    let (c1, c2) =
                        verify_photo_restart_parity(&model, 1, &*extras)?;
                    photo_restart_verified = c1 == c2;
                }
                if !stage_abnormal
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
                total_steps += rep.steps_taken;
                total_newton += rep.total_newton_iterations;
                total_retries += rep.total_retries;
                stage_reports.push(rep);
                last_stage_model = Some(model);
                let capped_missing_handoff = is_capped_smoke
                    && output_mod.as_ref().is_some_and(|out_name| {
                        !case_dir.join(out_name).is_file()
                    });
                if stage_abnormal
                    || stage_term_mismatch
                    || capped_missing_handoff
                    || is_stepdump_done
                {
                    break;
                }
                // Stop once the active step dump needs no later stages.
                if crate::io::stepdump::stage_dump_complete() {
                    break;
                }
            }
        }
    }

    let runtime_sec = t0.elapsed().as_secs_f64();
    let assertions_passed = terminated_in_init
        || last_stage_model
            .as_ref()
            .is_some_and(|m| m.nz >= 2 && m.teff.is_finite() && m.teff > 0.0);
    let final_hr = match stage_reports.last().map(|s| s.final_history) {
        Some(hr) => Some(hr),
        None => last_stage_model
            .as_ref()
            .map(extract_history_row)
            .transpose()?,
    };
    let termination_code = stage_reports.last().map_or_else(
        || String::from("no_stages_executed"),
        |s| s.termination_code.clone(),
    );
    let last_has_code =
        stage_reports.last().is_some_and(|s| s.has_termination_code);
    let reached_terminal_stop = (last_stage_terminated_by_extras
        || last_has_code)
        && termination_code != "max_steps_cap"
        && termination_code != "no_stages_executed"
        && !abnormal_termination;
    let passed = assertions_passed
        && reached_terminal_stop
        && all_required_terminations_ok
        && (terminated_in_init || !verify_restart || photo_restart_verified);

    Ok(CaseRunReport {
        case_name,
        tier: 0,
        passed,
        termination_code,
        stages: stage_reports,
        total_steps,
        total_newton_iterations: total_newton,
        total_retries,
        total_runtime_sec: runtime_sec,
        wall_time_ms: runtime_sec * 1000.0,
        final_teff: final_hr.map_or(0.0, |h| spyres_math::exp10(h.log_teff)),
        final_log_l: final_hr.map_or(0.0, |h| h.log_l),
        final_log_r: final_hr.map_or(0.0, |h| h.log_r),
        final_log_tc: final_hr.map_or(0.0, |h| h.log_center_t),
        final_log_rhoc: final_hr.map_or(0.0, |h| h.log_center_rho),
        final_center_h1: final_hr.map_or(0.0, |h| h.center_h1),
        final_center_he4: final_hr.map_or(0.0, |h| h.center_he4),
        photo_restart_verified,
        assertions_passed,
    })
}
