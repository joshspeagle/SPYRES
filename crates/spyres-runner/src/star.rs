// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `./rn` star suite runner, `.photo` restart wrapper, and
//! `ColdNetsOutputGuard` (`#1841`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_schema::provenance::ControlWriteLog;
use spyres_schema::run_record::RunRecord;
use spyres_star::controls::StarError;
use spyres_star::init::rn_parser::{parse_rn_stages_with_multi_stars, RnStage};
use spyres_star::inlist::config_intake::{
    load_star_config, StarConfigBundle, StarConfigStage,
};
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::{
    run_do_one_stage_from_config_stage_with_stage_id,
    run_do_one_stage_with_stage_id, run_multi_stars_stage,
    run_multi_stars_stage_from_config, termination_code_string_okay_opt,
    verify_photo_restart_parity, CaseRunReport, DefaultStarExtras,
    StageRunReport, StarExtras, StarLogsOptions, StarPhotoRestartReport,
};
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::state::aux_hooks::ResultReason;
use spyres_star::state::model::StarModel;

use crate::inlist_env::apply_runner_inlist_env;
use crate::provenance::{
    collect_star_model_logs, maybe_write_run_record, ProvenanceCollector,
};
use crate::staging::TempCaseStaging;

/// Options controlling a single or multi-stage `star` suite run (`#1841`).
#[derive(Debug, Clone, Copy)]
pub struct StarRunOptions<'a> {
    /// Whether `MESA_SKIP_OPTIONAL` branches in `./rn` (or optional config
    /// stages) are skipped.
    pub skip_optional: bool,
    /// Optional per-stage step cap for smoke or windowed runs.
    pub max_steps_per_stage: Option<usize>,
    /// Whether to run a photo restart round-trip check after evolution.
    pub verify_restart: bool,
    /// Streaming log and artifact output options.
    pub logs_opts: StarLogsOptions<'a>,
    /// Inlist parsing and resolution-factor options (ignored by
    /// [`run_star_config`], which reads those fields from `cfg_opts`).
    pub load_opts: InlistLoadOptions,
}

impl Default for StarRunOptions<'_> {
    fn default() -> Self {
        Self {
            skip_optional: true,
            max_steps_per_stage: None,
            verify_restart: false,
            logs_opts: StarLogsOptions::default(),
            load_opts: InlistLoadOptions::default(),
        }
    }
}

/// Executes all stages of an upstream MESA `test_suite` case directory
/// according to its `./rn` script (`skip_optional` controls whether
/// `MESA_SKIP_OPTIONAL` branches are skipped).
///
/// Thin wrapper over [`run_star_case`].
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing or stage execution fails.
pub fn run_test_suite_case(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
) -> Result<CaseRunReport, StarError> {
    let mut extras = DefaultStarExtras;
    let (report, _record) = run_star_case(
        orig_case_dir,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts: StarLogsOptions::default(),
            load_opts: InlistLoadOptions::default(),
        },
        &mut extras,
    )?;
    Ok(report)
}

/// Executes all stages of an upstream MESA `test_suite` case directory while
/// optionally streaming incremental MESA-format logs according to `logs_opts`.
///
/// Thin wrapper over [`run_star_case`].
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
    let mut extras = DefaultStarExtras;
    let (report, _record) = run_star_case(
        orig_case_dir,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts: InlistLoadOptions::default(),
        },
        &mut extras,
    )?;
    Ok(report)
}

/// Executes all stages of an upstream MESA `test_suite` case directory with
/// explicit `logs_opts` and `load_opts` (`#147`).
///
/// Thin wrapper over [`run_star_case`].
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
    let (report, _record) = run_star_case(
        orig_case_dir,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts,
        },
        &mut extras,
    )?;
    Ok(report)
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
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

/// RAII guard preserving newly generated or modified cold-run `nets/*` files
/// from a temporary staged `case_dir` into `output_root/nets/` before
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
        let current =
            read_regular_nets_map(&self.case_dir.join("nets"), false)?;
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
/// from `photo_path` (upstream `./re <photo>` semantics).
///
/// Kept separate from [`run_star_case`] because it takes photo-restart inputs
/// and returns [`StarPhotoRestartReport`].
///
/// # Errors
/// Returns [`StarError`] if `photo_path` is missing, `cold_nets_dir` is `Some`
/// and invalid, `inlist` parsing or photo restart fails, the target
/// `final_model` file was not created by the restarted stage, or the final
/// stage is a `multi_stars` stage.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    let load_opts = apply_runner_inlist_env(load_opts)?;
    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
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

    let staged_photo =
        case_dir.join(spyres_star::init::restart::RESTART_PHOTO_NAME);
    fs::copy(photo_path, &staged_photo).map_err(|e| {
        StarError::IoError(format!(
            "failed to stage restart photo {} -> {}: {e}",
            photo_path.display(),
            staged_photo.display()
        ))
    })?;
    stage_cold_run_nets(cold_nets_dir, case_dir)?;

    let stage = run_do_one_stage_with_stage_id(
        case_dir, inlist, output_mod, logs_dir, max_steps, logs_opts,
        load_opts, extras, t0, "stage_1",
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
/// explicit `logs_opts`, `load_opts`, and caller-supplied [`StarExtras`] hooks,
/// writing `<output_root>/run_record.json` when `logs_opts.output_root` is set.
///
/// Thin wrapper over [`run_star_case`].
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
    let (report, _record) = run_star_case(
        orig_case_dir,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts,
        },
        extras,
    )?;
    Ok(report)
}

/// Executes a single `do_one` stage matching `stage_inlist` (with preceding
/// `MESA_SKIP_OPTIONAL=t` checkpoint copies) from an upstream MESA
/// `test_suite` case directory (`#2222`).
///
/// Scans the full `./rn` script to locate `stage_inlist` even when it sits
/// inside an optional `else` branch, executes only the active
/// `MESA_SKIP_OPTIONAL=t` `cp` mappings from strictly earlier blocks, and
/// runs the target `do_one` alone as `stage_1` (so `SPYRES_STEPDUMP_STAGE=1`
/// selects it). Fails closed when `skip_optional` is `false`, `stage_inlist`
/// is empty, missing, duplicated, or belongs to a `multi_stars` job.
///
/// # Errors
/// Returns [`StarError`] if arguments, `./rn` selection, inlist parsing,
/// stage execution, or log output fails.
#[allow(clippy::too_many_arguments)]
pub fn run_test_suite_case_for_stage_inlist(
    orig_case_dir: &Path,
    stage_inlist: &str,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
) -> Result<CaseRunReport, StarError> {
    if !skip_optional {
        return Err(StarError::InvalidInput(String::from(
            "stage_inlist cannot be combined with skip_optional=false (--full-stages)",
        )));
    }
    let trimmed = stage_inlist.trim();
    if trimmed.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "stage_inlist must not be empty",
        )));
    }
    let (report, _record) = run_star_case_inner(
        orig_case_dir,
        StarRunOptions {
            skip_optional: true,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts,
        },
        extras,
        Vec::new(),
        Some(trimmed),
    )?;
    Ok(report)
}

/// Evaluates whether an `if`/`elif` line conditions on `MESA_SKIP_OPTIONAL`.
/// Returns `Some(true)`/`Some(false)` for `skip_optional = true`, or `None`
/// when unrelated.
fn eval_skip_optional_cond(toks: &[&str], skip_optional: bool) -> Option<bool> {
    let has_skip = toks.iter().any(|t| t.contains("MESA_SKIP_OPTIONAL"));
    let has_run = toks.iter().any(|t| t.contains("MESA_RUN_OPTIONAL"));
    if !has_skip && !has_run {
        return None;
    }
    let has_z = toks.contains(&"-z");
    let negated = toks.iter().filter(|&&t| t == "!").count() % 2 == 1;
    let var_nonempty = if has_run {
        !skip_optional
    } else {
        skip_optional
    };
    let base = if has_z { !var_nonempty } else { var_nonempty };
    Some(if negated { !base } else { base })
}

/// Updates the `MESA_SKIP_OPTIONAL=t` branch stack for `if`/`elif`/`else`/`fi`.
/// Returns `true` when `head` was a control-flow keyword and handled.
fn update_skip_if_stack(
    head: &str,
    toks: &[&str],
    if_stack: &mut Vec<(bool, bool, Option<bool>, usize)>,
    prior_len: usize,
) -> bool {
    match head {
        "if" | "if[" => {
            let parent_active = if_stack
                .last()
                .is_none_or(|&(pa, _, cur, _)| pa && cur != Some(false));
            let branch = eval_skip_optional_cond(toks, true);
            if_stack.push((
                parent_active,
                branch == Some(true),
                branch,
                prior_len,
            ));
            true
        }
        "elif" | "elif[" => {
            if let Some(top) = if_stack.last_mut() {
                if top.1 {
                    top.2 = Some(false);
                } else if top.2.is_some() {
                    let branch = eval_skip_optional_cond(toks, true);
                    if branch == Some(true) {
                        top.1 = true;
                        top.2 = Some(true);
                    } else if branch == Some(false) {
                        top.2 = Some(false);
                    } else {
                        top.1 = true;
                        top.2 = None;
                    }
                }
            }
            true
        }
        "else" => {
            if let Some(top) = if_stack.last_mut() {
                if top.1 {
                    top.2 = Some(false);
                } else if let Some(prev) = top.2 {
                    let nxt = !prev;
                    top.1 = top.1 || nxt;
                    top.2 = Some(nxt);
                }
            }
            true
        }
        "fi" => {
            if_stack.pop();
            true
        }
        "then" => true,
        _ => false,
    }
}

/// Parses a `cp [flags] <src> <dst>` statement into [`RnStage::CopyCheckpoint`].
fn parse_cp_stage(toks: &[&str]) -> Option<RnStage> {
    let mut operands = Vec::new();
    let mut after_sep = false;
    for arg in &toks[1..] {
        if !after_sep && *arg == "--" {
            after_sep = true;
            continue;
        }
        if !after_sep && arg.starts_with('-') && arg.len() > 1 {
            continue;
        }
        operands.push(*arg);
    }
    if operands.len() >= 2 {
        Some(RnStage::CopyCheckpoint {
            src_mod: operands[0].to_string(),
            dst_mod: operands[1].to_string(),
        })
    } else {
        None
    }
}

/// Finds the unique `RnStage::DoOne` matching `trimmed` across the full
/// `./rn` script (including `else` branches), rejecting `multi_stars` cases.
fn find_target_do_one_stage(
    case_dir: &Path,
    trimmed: &str,
) -> Result<RnStage, StarError> {
    if trimmed.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "stage_inlist must not be empty",
        )));
    }
    let (full_stages, multi_stars) =
        parse_rn_stages_with_multi_stars(case_dir, false)?;
    if multi_stars.is_some() {
        return Err(StarError::InvalidInput(format!(
            "stage_inlist '{trimmed}' applies only to single-star cases, \
             not multi_stars"
        )));
    }
    let full_matches: Vec<&RnStage> = full_stages
        .iter()
        .filter(
            |s| matches!(s, RnStage::DoOne { inlist, .. } if inlist == trimmed),
        )
        .collect();
    if full_matches.is_empty() {
        return Err(StarError::InvalidInput(format!(
            "stage_inlist '{trimmed}' not found in case rn script"
        )));
    }
    if full_matches.len() > 1 {
        return Err(StarError::InvalidInput(format!(
            "stage_inlist '{trimmed}' matches {} do_one stages in case rn script; expected 1",
            full_matches.len()
        )));
    }
    Ok(full_matches[0].clone())
}

/// Selects the active `MESA_SKIP_OPTIONAL=t` checkpoint copies from strictly
/// earlier blocks in `./rn` plus the single `RnStage::DoOne` matching
/// `target_inlist` (`#2222`).
fn select_stage_inlist_stages(
    case_dir: &Path,
    target_inlist: &str,
) -> Result<Vec<RnStage>, StarError> {
    let trimmed = target_inlist.trim();
    let target_stage = find_target_do_one_stage(case_dir, trimmed)?;
    let rn_path = case_dir.join("rn");
    if !rn_path.is_file() {
        return Ok(vec![target_stage]);
    }
    let text = fs::read_to_string(&rn_path).map_err(|e| {
        StarError::IoError(format!("failed to read {}: {e}", rn_path.display()))
    })?;
    let mut if_stack: Vec<(bool, bool, Option<bool>, usize)> = Vec::new();
    let mut prior_copies: Vec<RnStage> = Vec::new();
    let mut found_in_rn = false;
    let mut pending = String::new();
    for raw_line in text.lines() {
        let stripped = raw_line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        if let Some(cont) = stripped.strip_suffix('\\') {
            pending.push_str(cont);
            pending.push(' ');
            continue;
        }
        pending.push_str(stripped);
        let logical = std::mem::take(&mut pending);
        for stmt in logical.split(';') {
            let toks: Vec<&str> = stmt.split_whitespace().collect();
            let Some(&head) = toks.first() else {
                continue;
            };
            if update_skip_if_stack(
                head,
                &toks,
                &mut if_stack,
                prior_copies.len(),
            ) {
                continue;
            }
            let active_skip = if_stack
                .last()
                .is_none_or(|&(pa, _, cur, _)| pa && cur != Some(false));
            if head == "do_one" {
                let inlist = toks
                    .get(1)
                    .copied()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("inlist");
                if inlist == trimmed {
                    // Discard any `MESA_SKIP_OPTIONAL=t` fallback copy from
                    // the same enclosing `if` block.
                    if let Some(&(_, _, _, block_start)) = if_stack.first() {
                        prior_copies.truncate(block_start);
                    }
                    found_in_rn = true;
                    break;
                }
            } else if active_skip && head == "cp" {
                if let Some(cp) = parse_cp_stage(&toks) {
                    prior_copies.push(cp);
                }
            }
        }
        if found_in_rn {
            break;
        }
    }
    if !found_in_rn {
        return Err(StarError::InvalidInput(format!(
            "stage_inlist '{trimmed}' could not be located uniquely in {}",
            rn_path.display()
        )));
    }
    prior_copies.push(target_stage);
    Ok(prior_copies)
}

/// Executes [`run_star_case`] and returns the assembled `spyres-run-record/1`
/// provenance record alongside the [`CaseRunReport`].
///
/// Thin wrapper over [`run_star_case`].
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_test_suite_case_with_run_record(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_star_case(
        orig_case_dir,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts,
        },
        extras,
    )
}

/// Canonical entry point for executing all stages of a `star` `./rn` case
/// directory with explicit [`StarRunOptions`] and caller-supplied
/// [`StarExtras`] hooks (`#1841`).
///
/// Writes `<output_root>/run_record.json` when `opts.logs_opts.output_root` is
/// set and returns the assembled `spyres-run-record/1` provenance record
/// alongside the [`CaseRunReport`].
///
/// # Errors
/// Returns [`StarError`] if `inlist` parsing, stage execution, or log output fails.
pub fn run_star_case(
    orig_case_dir: &Path,
    opts: StarRunOptions<'_>,
    extras: &mut dyn StarExtras,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_star_case_with_unstaged_logs(orig_case_dir, opts, extras, Vec::new())
}

/// [`run_star_case`], with `unstaged_logs` (the search controls of an astero
/// `astero_just_call_my_extras_check_model` case) added to the run record
/// outside any stage.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_star_case_with_unstaged_logs(
    orig_case_dir: &Path,
    opts: StarRunOptions<'_>,
    extras: &mut dyn StarExtras,
    unstaged_logs: Vec<(String, ControlWriteLog)>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_star_case_inner(orig_case_dir, opts, extras, unstaged_logs, None)
}

#[allow(clippy::too_many_lines)]
fn run_star_case_inner(
    orig_case_dir: &Path,
    opts: StarRunOptions<'_>,
    extras: &mut dyn StarExtras,
    unstaged_logs: Vec<(String, ControlWriteLog)>,
    stage_inlist: Option<&str>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    let StarRunOptions {
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        load_opts,
    } = opts;
    let load_opts = apply_runner_inlist_env(load_opts)?;
    let t0 = Instant::now();
    let staging = TempCaseStaging::new(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    prepare_extras_for_case(extras, case_dir, logs_opts);
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (rn_stages, multi_stars) = match stage_inlist {
        Some(target) => (select_stage_inlist_stages(case_dir, target)?, None),
        None => parse_rn_stages_with_multi_stars(case_dir, skip_optional)?,
    };

    let mut last_stage_model: Option<StarModel> = None;
    let mut stage_reports = Vec::with_capacity(rn_stages.len());
    let mut provenance = ProvenanceCollector::new(orig_case_dir);
    let mut stage_counter = 0_usize;
    let (mut total_steps, mut total_newton, mut total_retries) = (0, 0, 0);
    let mut photo_restart_verified = false;
    let mut terminated_in_init = false;
    let mut last_stage_terminated_by_extras = false;
    let mut all_required_terminations_ok = true;
    let mut abnormal_termination = false;

    let mut next_stage = 0;
    while next_stage < rn_stages.len() {
        let stage = &rn_stages[next_stage];
        if let Some(job) =
            multi_stars.as_ref().filter(|j| j.first_stage == next_stage)
        {
            next_stage += job.num_stars;
            let outcomes = run_multi_stars_stage(
                job,
                case_dir,
                load_opts,
                &logs_opts,
                extras,
                max_steps_per_stage,
            )?;
            let mut stop_case = false;
            abnormal_termination = false;
            for (star_idx, o) in outcomes.into_iter().enumerate() {
                let (rep, model) = (o.report, o.model);
                stage_counter += 1;
                provenance.push_direct_star_stage(
                    &format!("stage_{stage_counter}"),
                    case_dir,
                    &job.inlist_names[star_idx],
                    &model,
                );
                last_stage_terminated_by_extras = o.terminated_by_extras;
                let stage_abnormal = !o.forced_stop
                    && model.aux.step_hist.result_reason
                        != ResultReason::Normal;
                abnormal_termination |= stage_abnormal;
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
            if stop_case || spyres_star::io::stepdump::stage_dump_complete() {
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
                let stage_tag = format!("stage_{}", stage_counter + 1);
                let stage = run_do_one_stage_with_stage_id(
                    case_dir,
                    inlist,
                    output_mod.as_deref(),
                    logs_dir.as_deref(),
                    max_steps_per_stage,
                    logs_opts,
                    load_opts,
                    extras,
                    t0,
                    &stage_tag,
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
                    stage_counter += 1;
                    provenance.push_direct_star_stage(
                        &format!("stage_{stage_counter}"),
                        case_dir,
                        inlist,
                        &model,
                    );
                    last_stage_model = Some(model);
                    if abnormal_termination
                        || stage.stage_term_mismatch
                        || capped_missing_handoff
                        || stage.is_stepdump_done
                    {
                        break;
                    }
                }
                if spyres_star::io::stepdump::stage_dump_complete() {
                    break;
                }
            }
        }
    }

    cold_nets_guard.flush()?;

    provenance.push_unstaged(unstaged_logs);
    let run_record = provenance.finish_suite("star", &case_name);
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    let report = finalize_case_run_report(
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
    )?;
    Ok((report, run_record))
}

fn effective_config_opts(
    cfg_opts: &ConfigLoadOptions,
) -> Result<ConfigLoadOptions, StarError> {
    let base_inlist = InlistLoadOptions {
        allow_unsupported_controls: cfg_opts.allow_unsupported_controls,
        resolution_factor: cfg_opts.resolution_factor,
    };
    let applied = apply_runner_inlist_env(base_inlist)?;
    let mut out = cfg_opts.clone();
    out.allow_unsupported_controls = applied.allow_unsupported_controls;
    out.resolution_factor = applied.resolution_factor;
    Ok(out)
}

fn config_base_dir(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
) -> PathBuf {
    cfg_opts
        .inputs_base_dir
        .clone()
        .or_else(|| {
            config_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

fn load_staged_star_bundle(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    staged_dir: &Path,
) -> Result<StarConfigBundle, StarError> {
    let mut staged_opts = cfg_opts.clone();
    staged_opts.inputs_base_dir = Some(staged_dir.to_path_buf());
    load_star_config(config_path, &staged_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))
}

fn same_file_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn copy_file_if_different(src: &Path, dst: &Path) -> Result<(), StarError> {
    if same_file_path(src, dst) {
        return Ok(());
    }
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| {
            StarError::IoError(format!(
                "failed to create directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    fs::copy(src, dst).map_err(|e| {
        StarError::IoError(format!(
            "failed to copy {} -> {}: {e}",
            src.display(),
            dst.display()
        ))
    })?;
    Ok(())
}

fn model_exists_in_roots(
    name: &str,
    out_root: Option<&Path>,
    orig_base: &Path,
) -> bool {
    out_root.is_some_and(|r| r.join(name).is_file())
        || orig_base.join(name).is_file()
}

/// Selects the 0-based stage index to resume for a `spyres-config/1` star
/// restart (`star/work/re:1-31`, extended to multi-stage configs).
///
/// With `restart_stage = None`, picks the first active (non-skipped) stage
/// whose `output_model` is absent from both `out_root` and `orig_base`, or the
/// last active stage if all declared outputs already exist.
fn resolve_config_restart_stage_index(
    stages: &[StarConfigStage],
    skip_optional: bool,
    restart_stage: Option<&str>,
    out_root: Option<&Path>,
    orig_base: &Path,
) -> Result<usize, StarError> {
    let active: Vec<usize> = (0..stages.len())
        .filter(|&i| !(stages[i].optional && skip_optional))
        .collect();
    if active.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "no active stages available for photo restart",
        )));
    }
    if let Some(raw_spec) = restart_stage {
        let spec = raw_spec.trim();
        if spec.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "restart_stage must not be empty",
            )));
        }
        let matched = stages
            .iter()
            .position(|st| st.name == spec)
            .or_else(|| {
                spec.parse::<usize>()
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .filter(|&idx| idx < stages.len())
            })
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "restart_stage '{spec}' does not match any configured stage"
                ))
            })?;
        if stages[matched].optional && skip_optional {
            return Err(StarError::InvalidInput(format!(
                "restart_stage '{spec}' refers to an optional stage skipped by skip_optional=true"
            )));
        }
        return Ok(matched);
    }
    if active.len() == 1 {
        return Ok(active[0]);
    }
    Ok(active
        .iter()
        .copied()
        .find(|&idx| {
            stages[idx]
                .output_model
                .as_deref()
                .is_none_or(|m| !model_exists_in_roots(m, out_root, orig_base))
        })
        .unwrap_or_else(|| active[active.len() - 1]))
}

/// Selects the 0-based `rn_stages` index to resume for a raw `./rn` star
/// restart (`star/work/re:1-31`).
fn resolve_rn_restart_stage_index(
    rn_stages: &[RnStage],
    restart_stage: Option<&str>,
    out_root: Option<&Path>,
    orig_case_dir: &Path,
) -> Result<usize, StarError> {
    let do_one: Vec<(usize, &str, Option<&str>)> = rn_stages
        .iter()
        .enumerate()
        .filter_map(|(idx, st)| match st {
            RnStage::DoOne {
                inlist, output_mod, ..
            } => Some((idx, inlist.as_str(), output_mod.as_deref())),
            RnStage::CopyCheckpoint { .. } => None,
        })
        .collect();
    if do_one.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "no do_one stage found in rn script for photo restart",
        )));
    }
    if let Some(raw_spec) = restart_stage {
        let spec = raw_spec.trim();
        if spec.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "restart_stage must not be empty",
            )));
        }
        let matched = do_one
            .iter()
            .enumerate()
            .find_map(|(pos, &(rn_idx, inlist, _))| {
                let stage_tag = format!("stage_{}", pos + 1);
                (spec == stage_tag || spec == inlist).then_some(rn_idx)
            })
            .or_else(|| {
                spec.parse::<usize>()
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .and_then(|pos| do_one.get(pos))
                    .map(|&(rn_idx, _, _)| rn_idx)
            })
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "restart_stage '{spec}' does not match any do_one stage in rn"
                ))
            })?;
        return Ok(matched);
    }
    if do_one.len() == 1 {
        return Ok(do_one[0].0);
    }
    Ok(do_one
        .iter()
        .find_map(|&(rn_idx, _, output_mod)| {
            output_mod
                .is_none_or(|m| {
                    !model_exists_in_roots(m, out_root, orig_case_dir)
                })
                .then_some(rn_idx)
        })
        .unwrap_or_else(|| do_one[do_one.len() - 1].0))
}

fn remove_staged_restart_photo(case_dir: &Path) {
    let p = case_dir.join(spyres_star::init::restart::RESTART_PHOTO_NAME);
    if p.is_file() {
        let _ = fs::remove_file(&p);
    }
}

fn stage_prior_config_handoffs(
    stages: &[StarConfigStage],
    start_stage_idx: usize,
    out_root: Option<&Path>,
    case_dir: &Path,
) -> Result<(), StarError> {
    let Some(out_root) = out_root else {
        return Ok(());
    };
    for st in &stages[..start_stage_idx] {
        for name in st
            .output_model
            .as_deref()
            .into_iter()
            .chain(st.fallback_model.as_deref())
            .chain(st.pre_copy.iter().map(|c| c.dst.as_str()))
        {
            let src = out_root.join(name);
            if src.is_file() {
                copy_file_if_different(&src, &case_dir.join(name))?;
            }
        }
    }
    let active = &stages[start_stage_idx];
    for name in active
        .input_model
        .as_deref()
        .into_iter()
        .chain(active.pre_copy.iter().map(|c| c.dst.as_str()))
    {
        let src = out_root.join(name);
        if src.is_file() {
            copy_file_if_different(&src, &case_dir.join(name))?;
        }
    }
    Ok(())
}

/// Restarts a raw `./rn` star case directory from `photo_path` (resuming in the
/// active stage and continuing through any remaining stages while preserving
/// existing `LOGS/` and persisting newly generated artifacts to `output_root`;
/// `star/work/re:1-31`, `star/job/run_star_support.f90:433-488`).
///
/// Unlike [`run_test_suite_photo_restart_with_extras`], this entry point does
/// not delete or demand a harness `final_model`. Kept separate from
/// [`run_star_case`] because it takes photo-restart inputs and returns
/// [`StarPhotoRestartReport`].
///
/// # Errors
/// Returns [`StarError`] if `photo_path` is missing, `restart_stage` is
/// invalid, the target stage belongs to a `multi_stars` block, or evolution
/// fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_test_suite_restart_with_extras(
    orig_case_dir: &Path,
    photo_path: &Path,
    restart_stage: Option<&str>,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    logs_opts: StarLogsOptions<'_>,
    load_opts: InlistLoadOptions,
    extras: &mut dyn StarExtras,
) -> Result<StarPhotoRestartReport, StarError> {
    if !photo_path.is_file() {
        return Err(StarError::IoError(format!(
            "restart photo {} does not exist",
            photo_path.display()
        )));
    }
    let load_opts = apply_runner_inlist_env(load_opts)?;
    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    prepare_extras_for_case(extras, case_dir, logs_opts);
    let case_name = orig_case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let (rn_stages, multi_stars) =
        parse_rn_stages_with_multi_stars(case_dir, skip_optional)?;
    let start_idx = resolve_rn_restart_stage_index(
        &rn_stages,
        restart_stage,
        logs_opts.output_root,
        orig_case_dir,
    )?;
    if multi_stars
        .as_ref()
        .is_some_and(|j| j.first_stage + j.num_stars > start_idx)
    {
        return Err(StarError::InvalidInput(String::from(
            "single-photo restart (`run_test_suite_restart_with_extras`) \
             applies to single-star stages; multi_stars stages restart per \
             star via `inlist_multi_stars_job::restart_names(i)` in \
             `run_multi_stars_stage` (star/job/multi_stars_extras.inc:35-61)",
        )));
    }

    if let Some(out_root) = logs_opts.output_root {
        for st in &rn_stages[..start_idx] {
            let name = match st {
                RnStage::DoOne { output_mod, .. } => output_mod.as_deref(),
                RnStage::CopyCheckpoint { dst_mod, .. } => {
                    Some(dst_mod.as_str())
                }
            };
            if let Some(name) = name {
                let src = out_root.join(name);
                if src.is_file() {
                    copy_file_if_different(&src, &case_dir.join(name))?;
                }
            }
        }
    }

    let staged_photo =
        case_dir.join(spyres_star::init::restart::RESTART_PHOTO_NAME);
    copy_file_if_different(photo_path, &staged_photo)?;
    let pre_snapshot = logs_opts
        .output_root
        .map(|_| crate::astero::snapshot_staged_files(case_dir))
        .transpose()?;

    let mut last_stage_model: Option<StarModel> = None;
    let mut stage_reports = Vec::new();
    let (mut total_steps, mut total_newton, mut total_retries) = (0, 0, 0);
    let mut terminated_in_init = false;
    let mut last_stage_terminated_by_extras = false;
    let mut all_required_terminations_ok = true;
    let mut abnormal_termination = false;
    let mut first_photo_model_number = 0_usize;
    let mut first_history_path: Option<PathBuf> = None;
    let mut consumed_restart_photo = false;
    let mut stage_counter = rn_stages[..start_idx]
        .iter()
        .filter(|s| matches!(s, RnStage::DoOne { .. }))
        .count();

    let exec_result: Result<(), StarError> = (|| {
        for st in &rn_stages[start_idx..] {
            match st {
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
                    copy_file_if_different(&src, &dst)?;
                }
                RnStage::DoOne {
                    inlist,
                    output_mod,
                    logs_dir,
                } => {
                    let stage_tag = format!("stage_{}", stage_counter + 1);
                    let stage = run_do_one_stage_with_stage_id(
                        case_dir,
                        inlist,
                        output_mod.as_deref(),
                        logs_dir.as_deref(),
                        max_steps_per_stage,
                        logs_opts,
                        load_opts,
                        extras,
                        t0,
                        &stage_tag,
                    )?;
                    if !consumed_restart_photo {
                        // Prevent later stages from restarting from this photo.
                        remove_staged_restart_photo(case_dir);
                        first_photo_model_number = stage.photo_model_number;
                        first_history_path.clone_from(&stage.history_path);
                        consumed_restart_photo = true;
                    }
                    if !stage.required_termination_ok {
                        all_required_terminations_ok = false;
                    }
                    if stage.terminated_in_init {
                        terminated_in_init = true;
                        stage_reports.push(stage.report);
                        break;
                    }
                    last_stage_terminated_by_extras =
                        stage.terminated_by_extras;
                    abnormal_termination = stage.abnormal_termination;
                    if let Some(model) = stage.model {
                        total_steps += stage.report.steps_taken;
                        total_newton += stage.report.total_newton_iterations;
                        total_retries += stage.report.total_retries;
                        stage_reports.push(stage.report);
                        let capped_missing_handoff = stage.is_capped_smoke
                            && output_mod.as_ref().is_some_and(|out_name| {
                                !case_dir.join(out_name).is_file()
                            });
                        stage_counter += 1;
                        last_stage_model = Some(model);
                        if abnormal_termination
                            || stage.stage_term_mismatch
                            || capped_missing_handoff
                            || stage.is_stepdump_done
                        {
                            break;
                        }
                    }
                    if spyres_star::io::stepdump::stage_dump_complete() {
                        break;
                    }
                }
            }
        }
        Ok(())
    })();
    remove_staged_restart_photo(case_dir);
    if let (Some(out_root), Some(pre_snap)) =
        (logs_opts.output_root, pre_snapshot.as_ref())
    {
        if let Err(copy_err) = crate::astero::copy_generated_staged_artifacts(
            case_dir, pre_snap, out_root,
        ) {
            if exec_result.is_ok() {
                return Err(copy_err);
            }
        }
    }
    exec_result?;

    let report = finalize_case_run_report(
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
        false,
        false,
    )?;
    Ok(StarPhotoRestartReport {
        report,
        photo_model_number: first_photo_model_number,
        saved_model_path: None,
        history_path: first_history_path,
    })
}

/// Executes a single-star, multi-stage, or `multi_stars` run natively from a
/// `spyres-config/1` TOML file and returns the [`CaseRunReport`] alongside the
/// assembled `spyres-run-record/1` provenance record (`#1827`).
///
/// Thin wrapper over [`run_star_config`].
///
/// Fails closed before staging or stepping when `extras.status` marks
/// unmigrated Fortran extras or when any input SHA-256 or schema check fails.
///
/// # Errors
/// Returns [`StarError`] on config validation, staging, stage execution, or
/// run-record output failure.
#[allow(clippy::too_many_arguments)]
pub fn run_star_config_with_run_record(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_star_config(
        config_path,
        cfg_opts,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts: InlistLoadOptions::default(),
        },
        None,
        None,
        extras,
    )
}

/// Variant of [`run_star_config_with_run_record`] supporting MESA `./re` photo
/// restart (`restart_photo`) and optional explicit multi-stage selection
/// (`restart_stage`) (`star/work/re:1-31`, `star/job/run_star_support.f90:433-488`).
///
/// Thin wrapper over [`run_star_config`].
///
/// # Errors
/// Returns [`StarError`] on config validation, invalid `restart_photo` or
/// `restart_stage`, `multi_stars` restart refusal, staging, stage execution,
/// or run-record output failure.
#[allow(clippy::too_many_arguments)]
pub fn run_star_config_with_restart_and_run_record(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    restart_photo: Option<&Path>,
    restart_stage: Option<&str>,
    logs_opts: StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_star_config(
        config_path,
        cfg_opts,
        StarRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            load_opts: InlistLoadOptions::default(),
        },
        restart_photo,
        restart_stage,
        extras,
    )
}

/// Canonical entry point for executing a single-star, multi-stage, or
/// `multi_stars` run from a `spyres-config/1` TOML file with explicit
/// [`StarRunOptions`] (`#1827`, `#1841`).
///
/// `opts.load_opts` is ignored because pre-resolved `spyres-config/1` inputs
/// carry `allow_unsupported_controls` and `resolution_factor` on `cfg_opts`.
/// When `restart_photo` is `None`, any stale `restart_photo` in the staged
/// directory is removed so fresh runs never restart unexpectedly.
///
/// # Errors
/// Returns [`StarError`] on config validation, invalid `restart_photo` or
/// `restart_stage`, `multi_stars` restart refusal, staging, stage execution,
/// or run-record output failure.
#[allow(clippy::too_many_lines)]
pub fn run_star_config(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    opts: StarRunOptions<'_>,
    restart_photo: Option<&Path>,
    restart_stage: Option<&str>,
    extras: &mut dyn StarExtras,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    let StarRunOptions {
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        load_opts: _,
    } = opts;
    let eff_opts = effective_config_opts(cfg_opts)?;
    // Fail closed on unmigrated extras, schema violations, or bad input digests
    // before touching staging or taking any evolution step.
    let _validated = load_star_config(config_path, &eff_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    if let Some(photo) = restart_photo {
        if !photo.is_file() {
            return Err(StarError::IoError(format!(
                "restart photo {} does not exist",
                photo.display()
            )));
        }
    }

    let orig_base = config_base_dir(config_path, &eff_opts);
    let t0 = Instant::now();
    let staging = TempCaseStaging::new(&orig_base)?;
    let case_dir = staging.staged_dir.as_path();
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    prepare_extras_for_case(extras, case_dir, logs_opts);
    let bundle = load_staged_star_bundle(config_path, &eff_opts, case_dir)?;
    let case_name = orig_base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let start_stage_idx = if let Some(photo) = restart_photo {
        if bundle.multi_stars.is_some() {
            return Err(StarError::InvalidInput(String::from(
                "single-photo restart applies to single-star stages; \
                 multi_stars configs restart per star via \
                 multi_stars_job::restart_flag and restart_names \
                 (star/job/multi_stars_extras.inc:35-61)",
            )));
        }
        let idx = resolve_config_restart_stage_index(
            &bundle.stages,
            skip_optional,
            restart_stage,
            logs_opts.output_root,
            &orig_base,
        )?;
        stage_prior_config_handoffs(
            &bundle.stages,
            idx,
            logs_opts.output_root,
            case_dir,
        )?;
        copy_file_if_different(
            photo,
            &case_dir.join(spyres_star::init::restart::RESTART_PHOTO_NAME),
        )?;
        idx
    } else {
        if restart_stage.is_some() {
            return Err(StarError::InvalidInput(String::from(
                "restart_stage requires restart_photo",
            )));
        }
        // Fresh `./rn` runs never accidentally pick up a stale `restart_photo`.
        remove_staged_restart_photo(case_dir);
        0
    };

    let mut last_stage_model: Option<StarModel> = None;
    let mut stage_reports = Vec::new();
    let mut provenance = ProvenanceCollector::new(&orig_base);
    let mut stage_counter = start_stage_idx;
    let (mut total_steps, mut total_newton, mut total_retries) = (0, 0, 0);
    let mut photo_restart_verified = false;
    let mut terminated_in_init = false;
    let mut last_stage_terminated_by_extras = false;
    let mut all_required_terminations_ok = true;
    let mut abnormal_termination = false;
    let mut consumed_restart_photo = restart_photo.is_none();

    let pre_snapshot = if logs_opts.output_root.is_some() {
        Some(crate::astero::snapshot_staged_files(case_dir)?)
    } else {
        None
    };
    let exec_result: Result<(), StarError> = (|| {
        if let Some(ref ms) = bundle.multi_stars {
            let outcomes = run_multi_stars_stage_from_config(
                ms,
                case_dir,
                &logs_opts,
                extras,
                max_steps_per_stage,
            )?;
            for o in outcomes {
                let (rep, model) = (o.report, o.model);
                stage_counter += 1;
                let stage_id = format!("stage_{stage_counter}");
                provenance.push_stage(
                    &stage_id,
                    collect_star_model_logs(&stage_id, &model),
                );
                last_stage_terminated_by_extras = o.terminated_by_extras;
                let stage_abnormal = !o.forced_stop
                    && model.aux.step_hist.result_reason
                        != ResultReason::Normal;
                abnormal_termination |= stage_abnormal;
                let stage_term_ok = o.forced_stop
                    || termination_code_string_okay_opt(
                        &model.job.required_termination_code_string,
                        rep.termination_code_opt(),
                    );
                if !stage_term_ok {
                    all_required_terminations_ok = false;
                }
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
                let is_capped_smoke = max_steps_per_stage.is_some()
                    && stage_reports
                        .last()
                        .is_some_and(|s| s.termination_code == "max_steps_cap");
                if stage_abnormal || (!stage_term_ok && !is_capped_smoke) {
                    break;
                }
            }
        } else {
            for (offset, stage_cfg) in
                bundle.stages[start_stage_idx..].iter().enumerate()
            {
                if stage_cfg.optional && skip_optional {
                    if let (Some(src_name), Some(dst_name)) = (
                        stage_cfg.fallback_model.as_deref(),
                        stage_cfg.output_model.as_deref(),
                    ) {
                        let (src, dst) =
                            (case_dir.join(src_name), case_dir.join(dst_name));
                        if !src.is_file() {
                            return Err(StarError::IoError(format!(
                                "missing fallback model '{}' for optional stage '{}' copy to '{}'",
                                src.display(),
                                stage_cfg.name,
                                dst.display()
                            )));
                        }
                        copy_file_if_different(&src, &dst)?;
                    }
                    continue;
                }
                if offset != 0 || consumed_restart_photo {
                    for cp in &stage_cfg.pre_copy {
                        let (src, dst) =
                            (case_dir.join(&cp.src), case_dir.join(&cp.dst));
                        if !src.is_file() {
                            return Err(StarError::IoError(format!(
                                "missing pre_copy source '{}' for stage '{}' copy to '{}'",
                                src.display(),
                                stage_cfg.name,
                                dst.display()
                            )));
                        }
                        copy_file_if_different(&src, &dst)?;
                    }
                }
                let stage_tag = format!("stage_{}", stage_counter + 1);
                let stage = run_do_one_stage_from_config_stage_with_stage_id(
                    stage_cfg,
                    max_steps_per_stage,
                    logs_opts,
                    extras,
                    t0,
                    &stage_tag,
                )?;
                if !consumed_restart_photo {
                    // Prevent stage k+1 from restarting from stage k's photo.
                    remove_staged_restart_photo(case_dir);
                    consumed_restart_photo = true;
                }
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
                        && stage_cfg.output_model.as_deref().is_some_and(
                            |out_name| !case_dir.join(out_name).is_file(),
                        );
                    stage_counter += 1;
                    let stage_id = format!("stage_{stage_counter}");
                    provenance.push_stage(
                        &stage_id,
                        collect_star_model_logs(&stage_id, &model),
                    );
                    last_stage_model = Some(model);
                    if abnormal_termination
                        || stage.stage_term_mismatch
                        || capped_missing_handoff
                        || stage.is_stepdump_done
                    {
                        break;
                    }
                }
                if spyres_star::io::stepdump::stage_dump_complete() {
                    break;
                }
            }
        }
        Ok(())
    })();
    remove_staged_restart_photo(case_dir);
    if let (Some(out_root), Some(pre_snap)) =
        (logs_opts.output_root, pre_snapshot.as_ref())
    {
        if let Err(copy_err) = crate::astero::copy_generated_staged_artifacts(
            case_dir, pre_snap, out_root,
        ) {
            if exec_result.is_ok() {
                return Err(copy_err);
            }
        }
    }
    exec_result?;

    cold_nets_guard.flush()?;
    let run_record = provenance.finish_config(
        "star",
        config_path,
        &bundle.config.config_sha256,
    );
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    let report = finalize_case_run_report(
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
    )?;
    Ok((report, run_record))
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
        let stub_model = spyres_star::load_zams_model(
            spyres_star::controls::StarControls {
                zbase: 0.02,
                ..spyres_star::controls::StarControls::default()
            },
            spyres_star::controls::StarJobControls::default(),
        )
        .expect("zams for stub photo");
        fs::write(
            &photo,
            spyres_star::io::model_io::write_photo_bytes(&stub_model),
        )
        .unwrap();
        let mut extras = DefaultStarExtras;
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
            msg.contains("restart_names")
                && msg.contains("run_multi_stars_stage"),
            "{msg}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_rn_restart_stage_selects_first_missing_output_or_explicit() {
        let root = scratch_dir("rn_restart_stage");
        let out = root.join("out");
        let case = root.join("case");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&case).unwrap();
        let stages = vec![
            RnStage::DoOne {
                inlist: String::from("inlist_1"),
                output_mod: Some(String::from("m1.mod")),
                logs_dir: None,
            },
            RnStage::DoOne {
                inlist: String::from("inlist_2"),
                output_mod: Some(String::from("m2.mod")),
                logs_dir: None,
            },
            RnStage::DoOne {
                inlist: String::from("inlist_3"),
                output_mod: Some(String::from("m3.mod")),
                logs_dir: None,
            },
        ];
        assert_eq!(
            resolve_rn_restart_stage_index(&stages, None, Some(&out), &case)
                .unwrap(),
            0
        );
        fs::write(out.join("m1.mod"), b"m1").unwrap();
        assert_eq!(
            resolve_rn_restart_stage_index(&stages, None, Some(&out), &case)
                .unwrap(),
            1
        );
        fs::write(out.join("m2.mod"), b"m2").unwrap();
        assert_eq!(
            resolve_rn_restart_stage_index(&stages, None, Some(&out), &case)
                .unwrap(),
            2
        );
        fs::write(out.join("m3.mod"), b"m3").unwrap();
        assert_eq!(
            resolve_rn_restart_stage_index(&stages, None, Some(&out), &case)
                .unwrap(),
            2
        );
        assert_eq!(
            resolve_rn_restart_stage_index(
                &stages,
                Some("stage_2"),
                Some(&out),
                &case
            )
            .unwrap(),
            1
        );
        assert_eq!(
            resolve_rn_restart_stage_index(
                &stages,
                Some("inlist_1"),
                Some(&out),
                &case
            )
            .unwrap(),
            0
        );
        assert_eq!(
            resolve_rn_restart_stage_index(
                &stages,
                Some("3"),
                Some(&out),
                &case
            )
            .unwrap(),
            2
        );
        assert!(resolve_rn_restart_stage_index(
            &stages,
            Some("stage_9"),
            Some(&out),
            &case
        )
        .is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_config_restart_stage_honors_optional_and_outputs() {
        let root = scratch_dir("cfg_restart_stage");
        let out = root.join("out");
        let case = root.join("case");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&case).unwrap();
        let make_stage = |name: &str, optional: bool, output: &str| {
            let dummy =
                spyres_star::inlist::parser::InlistBundle::from_sections_in_case_dir(
                    &case,
                    name,
                    std::collections::HashMap::new(),
                    InlistLoadOptions::default(),
                )
                .unwrap();
            StarConfigStage {
                name: name.to_string(),
                optional,
                fallback_model: None,
                handoff: String::from("fresh"),
                input_model: None,
                output_model: Some(output.to_string()),
                logs_dir: None,
                pre_copy: Vec::new(),
                bundle: dummy,
                job: spyres_schema::provenance::FrozenControls::freeze_initial(
                    spyres_star::controls::StarJobControls::default(),
                    name,
                    "star_job",
                    "test",
                ),
                controls:
                    spyres_schema::provenance::FrozenControls::freeze_initial(
                        spyres_star::controls::StarControls::default(),
                        name,
                        "controls",
                        "test",
                    ),
                eos_config:
                    spyres_schema::provenance::FrozenControls::freeze_initial(
                        spyres_eos::EosConfig::default(),
                        name,
                        "eos",
                        "test",
                    ),
                kap_config:
                    spyres_schema::provenance::FrozenControls::freeze_initial(
                        spyres_kap::KapConfig::default(),
                        name,
                        "kap",
                        "test",
                    ),
            }
        };
        let stages = vec![
            make_stage("stage_1", true, "opt.mod"),
            make_stage("stage_2", false, "s2.mod"),
            make_stage("stage_3", false, "s3.mod"),
        ];
        let res = |skip: bool, s: Option<&str>| {
            resolve_config_restart_stage_index(
                &stages,
                skip,
                s,
                Some(&out),
                &case,
            )
        };
        assert_eq!(res(true, None).unwrap(), 1);
        assert!(res(true, Some("stage_1")).is_err());
        fs::write(out.join("s2.mod"), b"s2").unwrap();
        assert_eq!(res(true, None).unwrap(), 2);
        assert_eq!(res(false, Some("1")).unwrap(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn star_run_options_default_matches_legacy_entry_defaults() {
        let opts = StarRunOptions::default();
        assert!(opts.skip_optional);
        assert!(opts.max_steps_per_stage.is_none());
        assert!(!opts.verify_restart);
        assert_eq!(opts.load_opts, InlistLoadOptions::default());
        assert!(opts.logs_opts.output_root.is_none());
    }

    fn write_seed_mod(path: &Path) {
        let model = spyres_star::init::zams::load_zams_model(
            spyres_star::controls::StarControls {
                zbase: 0.02,
                ..spyres_star::controls::StarControls::default()
            },
            spyres_star::controls::StarJobControls::default(),
        )
        .expect("zams seed");
        let text = spyres_star::io::model_io::write_mod_string(&model)
            .expect("write seed mod");
        fs::write(path, text).unwrap();
    }

    #[test]
    fn run_star_config_executes_pre_copy_exports_dst_and_fails_when_missing() {
        let root = scratch_dir("cfg_pre_copy");
        let case_dir = root.join("case");
        let out_root = root.join("out");
        fs::create_dir_all(&case_dir).unwrap();
        fs::create_dir_all(&out_root).unwrap();
        write_seed_mod(&case_dir.join("standard_seed.mod"));
        let cfg_path = case_dir.join("spyres.toml");
        fs::write(
            &cfg_path,
            r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
handoff = "fresh"
pre_copy = [{ src = "standard_seed.mod", dst = "seed.mod" }]
output_model = "final.mod"
[stages.star_job]
load_saved_model = true
load_model_filename = "seed.mod"
save_model_when_terminate = true
save_model_filename = "final.mod"
[stages.kap]
zbase = 0.02
[stages.controls]
initial_mass = 1.0
initial_z = 0.02
max_model_number = 1
"#,
        )
        .unwrap();
        let mut extras = DefaultStarExtras;
        let logs_opts = StarLogsOptions {
            output_root: Some(&out_root),
            ..StarLogsOptions::default()
        };
        let (rep, _rec) = run_star_config_with_run_record(
            &cfg_path,
            &ConfigLoadOptions::default(),
            true,
            Some(1),
            false,
            logs_opts,
            &mut extras,
        )
        .expect("pre_copy stages seed.mod and runs step 1");
        assert!(rep.total_steps >= 1);
        assert!(out_root.join("seed.mod").is_file());

        // Missing pre_copy.src fails loudly with explicit message.
        fs::remove_file(case_dir.join("standard_seed.mod")).unwrap();
        let err = run_star_config_with_run_record(
            &cfg_path,
            &ConfigLoadOptions::default(),
            true,
            Some(1),
            false,
            StarLogsOptions::default(),
            &mut extras,
        )
        .expect_err("missing pre_copy source must fail loudly");
        assert!(err.to_string().contains("missing pre_copy source"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn run_star_config_optional_fallback_exports_and_fails_when_missing() {
        let root = scratch_dir("cfg_opt_fallback");
        let case_dir = root.join("case");
        let out_root = root.join("out");
        fs::create_dir_all(&case_dir).unwrap();
        fs::create_dir_all(&out_root).unwrap();
        write_seed_mod(&case_dir.join("standard_mid.mod"));
        let cfg_path = case_dir.join("spyres.toml");
        fs::write(
            &cfg_path,
            r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
optional = true
fallback_model = "standard_mid.mod"
handoff = "fresh"
output_model = "mid.mod"
[[stages]]
name = "stage_2"
handoff = "saved_model"
input_model = "mid.mod"
output_model = "final.mod"
[stages.star_job]
load_saved_model = true
load_model_filename = "mid.mod"
save_model_when_terminate = true
save_model_filename = "final.mod"
[stages.kap]
zbase = 0.02
[stages.controls]
initial_mass = 1.0
initial_z = 0.02
max_model_number = 1
"#,
        )
        .unwrap();
        let mut extras = DefaultStarExtras;
        let logs_opts = StarLogsOptions {
            output_root: Some(&out_root),
            ..StarLogsOptions::default()
        };
        run_star_config_with_run_record(
            &cfg_path,
            &ConfigLoadOptions::default(),
            true,
            Some(1),
            false,
            logs_opts,
            &mut extras,
        )
        .expect("optional fallback copies mid.mod for stage_2");
        assert!(out_root.join("mid.mod").is_file());

        fs::remove_file(case_dir.join("standard_mid.mod")).unwrap();
        let err = run_star_config_with_run_record(
            &cfg_path,
            &ConfigLoadOptions::default(),
            true,
            Some(1),
            false,
            StarLogsOptions::default(),
            &mut extras,
        )
        .expect_err("missing fallback model must fail loudly");
        assert!(err.to_string().contains("missing fallback model"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn run_star_config_single_stage_logs_dir_writes_under_custom_dir() {
        let root = scratch_dir("cfg_logs_custom");
        let case_dir = root.join("case");
        let out_root = root.join("out");
        fs::create_dir_all(&case_dir).unwrap();
        fs::create_dir_all(&out_root).unwrap();
        write_seed_mod(&case_dir.join("seed.mod"));
        let cfg_path = case_dir.join("spyres.toml");
        fs::write(
            &cfg_path,
            r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
handoff = "fresh"
output_model = "final.mod"
logs_dir = "LOGS_custom"
[stages.star_job]
load_saved_model = true
load_model_filename = "seed.mod"
save_model_when_terminate = true
save_model_filename = "final.mod"
[stages.kap]
zbase = 0.02
[stages.controls]
initial_mass = 1.0
initial_z = 0.02
history_interval = 1
profile_interval = 1
max_model_number = 1
"#,
        )
        .unwrap();
        let mut extras = DefaultStarExtras;
        let logs_opts = StarLogsOptions {
            output_root: Some(&out_root),
            ..StarLogsOptions::default()
        };
        run_star_config_with_run_record(
            &cfg_path,
            &ConfigLoadOptions::default(),
            true,
            Some(1),
            false,
            logs_opts,
            &mut extras,
        )
        .expect("single-stage logs_dir run succeeds");
        assert!(out_root.join("LOGS_custom").join("history.data").is_file());
        assert!(out_root
            .join("LOGS_custom")
            .join("profiles.index")
            .is_file());
        assert!(!out_root.join("LOGS").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn select_stage_inlist_keeps_prior_skip_optional_copies_and_rejects_bad_targets(
    ) {
        let root = scratch_dir("stage_inlist_rn");
        fs::create_dir_all(&root).unwrap();
        let rn = r#"#!/usr/bin/env bash
if [ -n "$MESA_SKIP_OPTIONAL" ]; then
   cp standard_a.mod a.mod
else
   do_one inlist_a_header a.mod
   cp a.mod standard_a.mod
fi

if [ -n "$MESA_SKIP_OPTIONAL" ]; then
   cp standard_b.mod b.mod
else
   do_one inlist_b_header b.mod
   cp b.mod standard_b.mod
fi

do_one inlist_c_header final.mod
"#;
        fs::write(root.join("rn"), rn).unwrap();

        let selected =
            select_stage_inlist_stages(&root, "inlist_b_header").unwrap();
        assert_eq!(
            selected,
            vec![
                RnStage::CopyCheckpoint {
                    src_mod: "standard_a.mod".to_string(),
                    dst_mod: "a.mod".to_string(),
                },
                RnStage::DoOne {
                    inlist: "inlist_b_header".to_string(),
                    output_mod: Some("b.mod".to_string()),
                    logs_dir: None,
                },
            ]
        );

        let selected_c =
            select_stage_inlist_stages(&root, "inlist_c_header").unwrap();
        assert_eq!(
            selected_c,
            vec![
                RnStage::CopyCheckpoint {
                    src_mod: "standard_a.mod".to_string(),
                    dst_mod: "a.mod".to_string(),
                },
                RnStage::CopyCheckpoint {
                    src_mod: "standard_b.mod".to_string(),
                    dst_mod: "b.mod".to_string(),
                },
                RnStage::DoOne {
                    inlist: "inlist_c_header".to_string(),
                    output_mod: Some("final.mod".to_string()),
                    logs_dir: None,
                },
            ]
        );

        let err_missing =
            select_stage_inlist_stages(&root, "inlist_nope").unwrap_err();
        assert!(
            err_missing.to_string().contains("not found"),
            "{err_missing}"
        );

        let err_empty = select_stage_inlist_stages(&root, "   ").unwrap_err();
        assert!(
            err_empty.to_string().contains("must not be empty"),
            "{err_empty}"
        );

        // Duplicate `do_one` target must fail closed.
        let dup_root = scratch_dir("stage_inlist_dup");
        fs::create_dir_all(&dup_root).unwrap();
        fs::write(
            dup_root.join("rn"),
            "do_one inlist_dup a.mod\ndo_one inlist_dup b.mod\n",
        )
        .unwrap();
        let err_dup =
            select_stage_inlist_stages(&dup_root, "inlist_dup").unwrap_err();
        assert!(err_dup.to_string().contains("matches 2"), "{err_dup}");

        // `skip_optional = false` must fail closed before running.
        let mut extras = DefaultStarExtras;
        let err_skip = run_test_suite_case_for_stage_inlist(
            &root,
            "inlist_b_header",
            false,
            Some(1),
            false,
            StarLogsOptions::default(),
            InlistLoadOptions::default(),
            &mut extras,
        )
        .unwrap_err();
        assert!(
            err_skip.to_string().contains("skip_optional=false"),
            "{err_skip}"
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&dup_root);
    }
}
