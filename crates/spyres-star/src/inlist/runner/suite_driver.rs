// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `./rn` test-suite runner and `.photo` restart parity harness.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::extras_traits::{
    install_star_aux_hooks, DefaultStarExtras, StarExtras,
};
use super::helpers::{
    termination_code_string_okay_opt, CaseRunReport, StageRunReport,
    StarLogsOptions, StarPhotoRestartReport,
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

struct DoOneStageOutcome {
    report: StageRunReport,
    model: Option<StarModel>,
    terminated_in_init: bool,
    terminated_by_extras: bool,
    abnormal_termination: bool,
    required_termination_ok: bool,
    stage_term_mismatch: bool,
    is_capped_smoke: bool,
    is_stepdump_done: bool,
    photo_model_number: usize,
    history_path: Option<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn execute_do_one_stage(
    case_dir: &Path,
    inlist: &str,
    output_mod: Option<&str>,
    logs_dir: Option<&str>,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
    t0: Instant,
) -> Result<DoOneStageOutcome, StarError> {
    crate::io::stepdump::begin_stage();
    crate::io::phase_tap::begin_stage();
    // Each `do_one` is one MESA process with its own rates state (#1656).
    let _rates_run = crate::micro::rates_run::RatesRunScope::enter_from_env()?;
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

    let mut model =
        match init_or_update_model_from_bundle_outcome(&bundle, None, extras)? {
            InitModelOutcome::Model(m) => *m,
            InitModelOutcome::Terminate(reason) => {
                let has_code = !reason.trim().is_empty();
                let required_termination_ok = termination_code_string_okay_opt(
                    &bundle.job.required_termination_code_string,
                    has_code.then_some(reason.as_str()),
                );
                return Ok(DoOneStageOutcome {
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
        &bundle,
        extras,
        max_steps,
        stage_logs.as_mut(),
    )?;

    let abnormal_termination = model.aux.step_hist.result_reason
        != crate::state::aux_hooks::ResultReason::Normal;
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

    Ok(DoOneStageOutcome {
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

#[allow(clippy::too_many_arguments)]
fn finalize_case_run_report(
    case_name: String,
    t0: Instant,
    terminated_in_init: bool,
    last_stage_model: Option<&StarModel>,
    stage_reports: Vec<StageRunReport>,
    total_steps: usize,
    total_newton_iterations: usize,
    total_retries: usize,
    last_stage_terminated_by_extras: bool,
    all_required_terminations_ok: bool,
    abnormal_termination: bool,
    verify_restart: bool,
    photo_restart_verified: bool,
) -> Result<CaseRunReport, StarError> {
    let runtime_sec = t0.elapsed().as_secs_f64();
    let assertions_passed = terminated_in_init
        || last_stage_model
            .is_some_and(|m| m.nz >= 2 && m.teff.is_finite() && m.teff > 0.0);
    let final_hr = match stage_reports.last().map(|s| s.final_history) {
        Some(hr) => Some(hr),
        None => last_stage_model.map(extract_history_row).transpose()?,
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
        total_newton_iterations,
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

fn prepare_extras_for_case(
    extras: &mut dyn StarExtras,
    case_dir: &Path,
    logs_opts: StarLogsOptions<'_>,
) {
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
}

fn resolve_restart_final_model<'a>(
    final_model: Option<&'a str>,
    output_mod: Option<&'a str>,
) -> Option<&'a str> {
    match final_model.map(str::trim) {
        Some("") | None => Some(output_mod.unwrap_or("final.mod")),
        Some("skip") => None,
        Some(name) => Some(name),
    }
}

fn remove_preexisting_final_model(
    case_dir: &Path,
    out_root: Option<&Path>,
    target_final_model: Option<&str>,
) -> Result<(), StarError> {
    let Some(name) = target_final_model else {
        return Ok(());
    };
    for dir in std::iter::once(case_dir).chain(out_root) {
        let p = dir.join(name);
        if p.is_file() {
            fs::remove_file(&p).map_err(|e| {
                StarError::IoError(format!(
                    "failed to remove stale target final_model {}: {e}",
                    p.display()
                ))
            })?;
        }
    }
    Ok(())
}

fn export_final_restart_model(
    case_dir: &Path,
    out_root: &Path,
    target_final_model: &str,
) -> Result<PathBuf, StarError> {
    fs::create_dir_all(out_root).map_err(|e| {
        StarError::IoError(format!(
            "failed to create output root {}: {e}",
            out_root.display()
        ))
    })?;
    let src = case_dir.join(target_final_model);
    if !src.is_file() {
        return Err(StarError::IoError(format!(
            "restarted run did not write final_model {} \
             (star/test_suite/each_test_run:166, 190)",
            src.display()
        )));
    }
    let dest = out_root.join(target_final_model);
    if src != dest {
        fs::copy(&src, &dest).map_err(|e| {
            StarError::IoError(format!(
                "failed to copy final model {} -> {}: {e}",
                src.display(),
                dest.display()
            ))
        })?;
    }
    Ok(dest)
}

fn is_same_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn read_regular_nets_map(
    nets_dir: &Path,
    strict_symlinks: bool,
) -> Result<BTreeMap<OsString, Vec<u8>>, StarError> {
    let mut out = BTreeMap::new();
    if !nets_dir.is_dir() {
        return Ok(out);
    }
    let entries = fs::read_dir(nets_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to read nets directory {}: {e}",
            nets_dir.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| StarError::IoError(e.to_string()))?;
        let src = entry.path();
        let ft = entry
            .file_type()
            .map_err(|e| StarError::IoError(e.to_string()))?;
        let is_regular = if ft.is_file() {
            true
        } else if ft.is_symlink() {
            match fs::metadata(&src) {
                Ok(m) => m.is_file(),
                Err(e) if strict_symlinks => {
                    return Err(StarError::IoError(format!(
                        "broken or unreadable symlink in nets directory {}: {e}",
                        src.display()
                    )));
                }
                Err(_) => false,
            }
        } else {
            false
        };
        if !is_regular {
            continue;
        }
        let bytes = fs::read(&src).map_err(|e| {
            StarError::IoError(format!(
                "failed to read net file {}: {e}",
                src.display()
            ))
        })?;
        out.insert(entry.file_name(), bytes);
    }
    Ok(out)
}

fn write_writable_net_file(dst: &Path, bytes: &[u8]) -> Result<(), StarError> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            StarError::IoError(format!(
                "failed to create staged nets directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(dst, bytes).map_err(|e| {
        StarError::IoError(format!(
            "failed to write staged net {}: {e}",
            dst.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(dst)
            .map_err(|e| StarError::IoError(e.to_string()))?
            .permissions();
        if perms.readonly() {
            perms.set_mode(perms.mode() | 0o200);
            fs::set_permissions(dst, perms)
                .map_err(|e| StarError::IoError(e.to_string()))?;
        }
    }
    Ok(())
}

/// Stages SPYRES's own cold-run `nets/` directory into `case_dir/nets/`.
///
/// Never searches or copies beside `photo_path` (which holds MESA's reference
/// outputs in test-suite artifact bundles). Passing `None` is a no-op; passing
/// `Some(dir)` when `dir` is not an existing directory returns an error.
///
/// # Errors
/// Returns [`StarError`] if `cold_nets_dir` is `Some` and does not exist as a
/// directory, or if reading source files or writing staged files fails.
pub fn stage_cold_run_nets(
    cold_nets_dir: Option<&Path>,
    case_dir: &Path,
) -> Result<(), StarError> {
    let Some(src_nets) = cold_nets_dir else {
        return Ok(());
    };
    if !src_nets.is_dir() {
        return Err(StarError::IoError(format!(
            "cold_nets_dir {} does not exist or is not a directory",
            src_nets.display()
        )));
    }
    let dst_nets = case_dir.join("nets");
    let src_files = read_regular_nets_map(src_nets, true)?;
    for (name, bytes) in src_files {
        let dst = dst_nets.join(&name);
        if dst.exists() {
            continue;
        }
        write_writable_net_file(&dst, &bytes)?;
    }
    Ok(())
}

/// RAII guard that preserves newly generated or modified cold-run `nets/*`
/// files from a temporary staged `case_dir` into `output_root/nets/` before
/// [`TempCaseStaging`] deletes its scratch directory.
pub struct ColdNetsOutputGuard {
    case_dir: PathBuf,
    out_root: Option<PathBuf>,
    preexisting: BTreeMap<OsString, Vec<u8>>,
    flushed: bool,
}

impl ColdNetsOutputGuard {
    /// Captures pre-existing `case_dir/nets/*` files before execution starts.
    ///
    /// # Errors
    /// Returns [`StarError`] if pre-existing files in `case_dir/nets/` cannot
    /// be read.
    pub fn new(
        case_dir: &Path,
        out_root: Option<&Path>,
    ) -> Result<Self, StarError> {
        let preexisting = if out_root.is_some() {
            read_regular_nets_map(&case_dir.join("nets"), false)?
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            case_dir: case_dir.to_path_buf(),
            out_root: out_root.map(Path::to_path_buf),
            preexisting,
            flushed: false,
        })
    }

    /// Copies newly created or modified `case_dir/nets/*` files to
    /// `out_root/nets/`.
    ///
    /// # Errors
    /// Returns [`StarError`] if reading or writing generated net files fails.
    pub fn flush(&mut self) -> Result<(), StarError> {
        self.flushed = true;
        let Some(out_root) = self.out_root.as_deref() else {
            return Ok(());
        };
        if is_same_dir(&self.case_dir, out_root) {
            return Ok(());
        }
        let current = read_regular_nets_map(&self.case_dir.join("nets"), false)?;
        let dst_nets = out_root.join("nets");
        for (name, bytes) in current {
            if self.preexisting.get(&name) == Some(&bytes) {
                continue;
            }
            write_writable_net_file(&dst_nets.join(&name), &bytes)?;
        }
        Ok(())
    }
}

impl Drop for ColdNetsOutputGuard {
    fn drop(&mut self) {
        if !self.flushed {
            let _ = self.flush();
        }
    }
}

/// Restarts only the final `do_one` stage of an upstream MESA `test_suite` case
/// from `photo_path` (upstream `./re <photo>` semantics), emitting fresh logs
/// under `logs_opts.output_root` and verifying `final_model` (defaulting to
/// `output_mod` or `final.mod`) was written without synthesizing from memory.
///
/// Cold-run generated reaction networks (from `adjust_net`) must be supplied
/// via `cold_nets_dir` (from SPYRES's own cold run), never copied beside MESA's
/// `photo_path`.
///
/// # Errors
/// Returns [`StarError`] if `photo_path` is missing, `cold_nets_dir` is `Some`
/// and invalid, `inlist` parsing or photo restart fails, the target
/// `final_model` file was not created by the restarted stage, or the final
/// stage is a `multi_stars` stage.
#[allow(clippy::too_many_arguments)]
pub fn run_test_suite_photo_restart_with_extras(
    orig_case_dir: &Path,
    photo_path: &Path,
    skip_optional: bool,
    max_steps: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    final_model: Option<&str>,
    cold_nets_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<StarPhotoRestartReport, StarError> {
    if !photo_path.is_file() {
        return Err(StarError::IoError(format!(
            "restart photo {} does not exist",
            photo_path.display()
        )));
    }
    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let _net_dir_guard = crate::micro::micro::NetSearchDirGuard::new(case_dir);
    prepare_extras_for_case(extras, case_dir, logs_opts);
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (rn_stages, multi_stars) =
        parse_rn_stages_with_multi_stars(case_dir, skip_optional)?;
    let (last_idx, inlist, output_mod, logs_dir) = rn_stages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, st)| match st {
            RnStage::DoOne {
                inlist,
                output_mod,
                logs_dir,
            } => Some((
                idx,
                inlist.as_str(),
                output_mod.as_deref(),
                logs_dir.as_deref(),
            )),
            RnStage::CopyCheckpoint { .. } => None,
        })
        .ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "no do_one stage found in rn script for photo restart",
            ))
        })?;
    if multi_stars.as_ref().is_some_and(|j| {
        j.first_stage <= last_idx && last_idx < j.first_stage + j.num_stars
    }) {
        return Err(StarError::InvalidInput(format!(
            "single-photo restart (`run_test_suite_photo_restart_with_extras`) \
             applies to single-star stages; multi_stars stage '{inlist}' \
             restarts per star via `inlist_multi_stars_job::restart_names(i)` \
             in `run_multi_stars_stage` (star/job/multi_stars_extras.inc:35-61; \
             star/test_suite/do1_test_source:91)"
        )));
    }

    let target_final_model =
        resolve_restart_final_model(final_model, output_mod);
    remove_preexisting_final_model(
        case_dir,
        logs_opts.output_root,
        target_final_model,
    )?;

    let staged_photo = case_dir.join(crate::init::restart::RESTART_PHOTO_NAME);
    fs::copy(photo_path, &staged_photo).map_err(|e| {
        StarError::IoError(format!(
            "failed to stage restart photo {} -> {}: {e}",
            photo_path.display(),
            staged_photo.display()
        ))
    })?;
    stage_cold_run_nets(cold_nets_dir, case_dir)?;

    let stage = execute_do_one_stage(
        case_dir, inlist, output_mod, logs_dir, max_steps, logs_opts,
        load_opts, extras, t0,
    )?;

    let saved_model_path = if !stage.terminated_in_init
        && !stage.abnormal_termination
        && !stage.stage_term_mismatch
        && !stage.is_capped_smoke
        && !stage.is_stepdump_done
    {
        if let Some(target_name) = target_final_model {
            if let Some(out_root) = logs_opts.output_root {
                Some(export_final_restart_model(
                    case_dir,
                    out_root,
                    target_name,
                )?)
            } else if !case_dir.join(target_name).is_file() {
                return Err(StarError::IoError(format!(
                    "restarted run did not write final_model {} \
                     (star/test_suite/each_test_run:166, 190)",
                    case_dir.join(target_name).display()
                )));
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let steps = stage.report.steps_taken;
    let newton = stage.report.total_newton_iterations;
    let retries = stage.report.total_retries;
    let report = finalize_case_run_report(
        case_name,
        t0,
        stage.terminated_in_init,
        stage.model.as_ref(),
        vec![stage.report],
        steps,
        newton,
        retries,
        stage.terminated_by_extras,
        stage.required_termination_ok,
        stage.abnormal_termination,
        false,
        false,
    )?;
    Ok(StarPhotoRestartReport {
        report,
        photo_model_number: stage.photo_model_number,
        saved_model_path,
        history_path: stage.history_path,
    })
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
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let _net_dir_guard = crate::micro::micro::NetSearchDirGuard::new(case_dir);
    prepare_extras_for_case(extras, case_dir, logs_opts);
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
                let stage = execute_do_one_stage(
                    case_dir,
                    inlist,
                    output_mod.as_deref(),
                    logs_dir.as_deref(),
                    max_steps_per_stage,
                    logs_opts,
                    load_opts,
                    extras,
                    t0,
                )?;
                if !stage.required_termination_ok {
                    all_required_terminations_ok = false;
                }
                if stage.terminated_in_init {
                    terminated_in_init = true;
                    stage_reports.push(stage.report);
                    break;
                }
                last_stage_terminated_by_extras = stage.terminated_by_extras;
                abnormal_termination = stage.abnormal_termination;
                if let Some(model) = stage.model {
                    if verify_restart
                        && !photo_restart_verified
                        && !abnormal_termination
                    {
                        let (c1, c2) =
                            verify_photo_restart_parity(&model, 1, &*extras)?;
                        photo_restart_verified = c1 == c2;
                    }
                    total_steps += stage.report.steps_taken;
                    total_newton += stage.report.total_newton_iterations;
                    total_retries += stage.report.total_retries;
                    stage_reports.push(stage.report);
                    let capped_missing_handoff = stage.is_capped_smoke
                        && output_mod.as_ref().is_some_and(|out_name| {
                            !case_dir.join(out_name).is_file()
                        });
                    last_stage_model = Some(model);
                    if abnormal_termination
                        || stage.stage_term_mismatch
                        || capped_missing_handoff
                        || stage.is_stepdump_done
                    {
                        break;
                    }
                }
                // Stop once the active step dump needs no later stages.
                if crate::io::stepdump::stage_dump_complete() {
                    break;
                }
            }
        }
    }

    cold_nets_guard.flush()?;

    finalize_case_run_report(
        case_name,
        t0,
        terminated_in_init,
        last_stage_model.as_ref(),
        stage_reports,
        total_steps,
        total_newton,
        total_retries,
        last_stage_terminated_by_extras,
        all_required_terminations_ok,
        abnormal_termination,
        verify_restart,
        photo_restart_verified,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("spyres_suite_driver_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn export_final_restart_model_errors_when_missing_never_synthesizes() {
        let root = scratch_dir("missing_final");
        let case_dir = root.join("case");
        let out_root = root.join("out");
        fs::create_dir_all(&case_dir).unwrap();
        let err = export_final_restart_model(&case_dir, &out_root, "tams.mod")
            .expect_err("missing target final_model must fail loudly");
        assert!(err.to_string().contains("tams.mod"), "{err}");
        assert!(!out_root.join("tams.mod").exists());
        assert!(!out_root.join("final.mod").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn remove_preexisting_final_model_deletes_stale_targets() {
        let root = scratch_dir("remove_stale");
        let case_dir = root.join("case");
        let out_root = root.join("out");
        fs::create_dir_all(&case_dir).unwrap();
        fs::create_dir_all(&out_root).unwrap();
        fs::write(case_dir.join("shock_part5.mod"), b"stale_case").unwrap();
        fs::write(out_root.join("shock_part5.mod"), b"stale_out").unwrap();

        remove_preexisting_final_model(
            &case_dir,
            Some(&out_root),
            Some("shock_part5.mod"),
        )
        .expect("remove stale final_model");
        assert!(!case_dir.join("shock_part5.mod").exists());
        assert!(!out_root.join("shock_part5.mod").exists());

        fs::write(case_dir.join("shock_part5.mod"), b"fresh").unwrap();
        let copied =
            export_final_restart_model(&case_dir, &out_root, "shock_part5.mod")
                .expect("copies actual target final_model");
        assert_eq!(copied, out_root.join("shock_part5.mod"));
        assert_eq!(fs::read(&copied).unwrap(), b"fresh");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stage_cold_run_nets_copies_writable_and_preserves_existing() {
        let root = scratch_dir("stage_cold_nets");
        let cold_nets = root.join("cold_run").join("nets");
        let case_dir = root.join("case_dir");
        let dst_nets = case_dir.join("nets");
        fs::create_dir_all(cold_nets.join("nested_dir")).unwrap();
        fs::create_dir_all(&dst_nets).unwrap();

        let ro_net = cold_nets.join("00003_59.net");
        fs::write(&ro_net, b"! net 00003_59\n").unwrap();
        let mut perms = fs::metadata(&ro_net).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro_net, perms).unwrap();

        fs::write(cold_nets.join("existing.net"), b"from_cold_run").unwrap();
        fs::write(dst_nets.join("existing.net"), b"keep_existing").unwrap();

        stage_cold_run_nets(Some(&cold_nets), &case_dir)
            .expect("stage_cold_run_nets copies cold-run nets");

        let staged_net = dst_nets.join("00003_59.net");
        assert_eq!(fs::read(&staged_net).unwrap(), b"! net 00003_59\n");
        assert!(
            !fs::metadata(&staged_net).unwrap().permissions().readonly(),
            "staged net file must remain writable"
        );
        assert_eq!(
            fs::read(dst_nets.join("existing.net")).unwrap(),
            b"keep_existing"
        );
        assert!(!dst_nets.join("nested_dir").exists());

        fs::remove_dir_all(&root).unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn stage_cold_run_nets_none_noop_and_missing_dir_errors() {
        let root = scratch_dir("stage_cold_nets_errors");

        // None must be a no-op even if the photo sits next to a MESA nets/ dir.
        let mesa_run = root.join("mesa_run");
        fs::create_dir_all(mesa_run.join("photos")).unwrap();
        fs::create_dir_all(mesa_run.join("nets")).unwrap();
        fs::write(mesa_run.join("photos").join("x020"), b"photo").unwrap();
        fs::write(mesa_run.join("nets").join("mesa_leak.net"), b"mesa_only")
            .unwrap();
        let case_dir = root.join("case_dir");
        fs::create_dir_all(&case_dir).unwrap();
        stage_cold_run_nets(None, &case_dir)
            .expect("None cold_nets_dir must be a non-destructive no-op");
        assert!(!case_dir.join("nets").exists());

        // Passing Some(missing) must fail loudly rather than falling back.
        let missing = root.join("does_not_exist_nets");
        let err = stage_cold_run_nets(Some(&missing), &case_dir)
            .expect_err("missing explicit cold_nets_dir must fail loudly");
        assert!(err.to_string().contains("cold_nets_dir"), "{err}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cold_nets_output_guard_preserves_new_nets_and_skips_unchanged_static() {
        let root = scratch_dir("cold_nets_guard");
        let case_dir = root.join("case_dir");
        let out_root = root.join("out_root");
        fs::create_dir_all(case_dir.join("nets")).unwrap();
        fs::create_dir_all(&out_root).unwrap();
        fs::write(case_dir.join("nets").join("static.net"), b"static_in")
            .unwrap();

        {
            let mut guard =
                ColdNetsOutputGuard::new(&case_dir, Some(&out_root)).unwrap();
            fs::write(case_dir.join("nets").join("00003_59.net"), b"cold_gen")
                .unwrap();
            guard.flush().unwrap();
        }

        assert!(!out_root.join("nets").join("static.net").exists());
        assert_eq!(
            fs::read(out_root.join("nets").join("00003_59.net")).unwrap(),
            b"cold_gen"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn photo_restart_rejects_multi_stars_stage_directing_to_restart_names() {
        let root = scratch_dir("multi_stars_restart");
        fs::write(
            root.join("rn"),
            "#!/usr/bin/env bash\ndo_one inlist final.mod\n",
        )
        .unwrap();
        fs::write(
            root.join("inlist_multi_stars_job"),
            "&multi_stars_job\n\
               num_stars = 2\n\
               inlist_names(1) = 'inlist_1'\n\
               inlist_names(2) = 'inlist_2'\n\
             /\n",
        )
        .unwrap();
        let photo = root.join("x010");
        let stub_model = crate::load_zams_model(
            crate::controls::StarControls {
                zbase: 0.02,
                ..crate::controls::StarControls::default()
            },
            crate::controls::StarJobControls::default(),
        )
        .expect("zams for stub photo");
        fs::write(&photo, write_photo_bytes(&stub_model)).unwrap();
        let mut extras = crate::inlist::runner::DefaultStarExtras;
        let err = run_test_suite_photo_restart_with_extras(
            &root,
            &photo,
            false,
            None,
            StarLogsOptions::default(),
            InlistLoadOptions::default(),
            None,
            None,
            &mut extras,
        )
        .expect_err("multi_stars single-photo restart must error");
        let msg = err.to_string();
        assert!(
            msg.contains("restart_names") && msg.contains("run_multi_stars_stage"),
            "{msg}"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
