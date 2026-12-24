// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end `astero/test_suite` runner using canonical [`TempCaseStaging`]
//! (`#148`, `#1841`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_astero::inlist::config_intake::load_astero_config;
use spyres_astero::inlist::overrides::{
    override_astero_control, FrozenAsteroControls,
};
use spyres_astero::inlist::parser::parse_astero_search_controls_with_options;
use spyres_astero::search::driver::{
    init_obs_controls_for_bundle,
    run_star_astero_from_frozen_bundle_with_case_hooks,
    run_star_astero_frozen_with_case_hooks, validate_astero_case_controls,
    AsteroCaseHooks, AsteroSearchReport,
};
use spyres_schema::provenance::{ControlWriteLog, ProvenanceValue};
use spyres_star::controls::StarError;
use spyres_star::init::rn_parser::{parse_rn_stages, RnStage};
use spyres_star::inlist::config_intake::StarConfigStage;
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{
    run_do_one_stage_from_config_stage, verify_photo_restart_parity,
    CaseRunReport, StageRunReport, StarExtras, StarLogsOptions,
};
use spyres_star::io::history_cols_legacy::{extract_history_row, HistoryRow};
use spyres_star::state::model::StarModel;

use crate::inlist_env::{apply_runner_inlist_env, resolve_mesa_dir_env};
use crate::provenance::{
    build_config_run_record, collect_star_model_logs, maybe_write_run_record,
    ProvenanceCollector, STAR_NAMELISTS,
};
use crate::staging::TempCaseStaging;
use crate::star::{
    run_star_case_with_unstaged_logs, ColdNetsOutputGuard, StarRunOptions,
};
use spyres_schema::run_record::{RunRecord, RunRecordInput};
use spyres_utils::sha256::compute_sha256_bytes;

fn record_harness_tracks_instrument(
    record: &mut RunRecord,
    save_search_tracks: bool,
) {
    if !save_search_tracks {
        return;
    }
    record.inputs.push(RunRecordInput {
        stage: String::from("harness"),
        kind: String::from("instrument"),
        path: String::from("save_search_tracks=true"),
        sha256: None,
        includes: Vec::new(),
    });
    let canonical = record.canonical_provenance_json();
    record.config_digest_sha256 = compute_sha256_bytes(canonical.as_bytes());
}

pub(crate) fn ensure_entry_inlist_copied(
    staged_dir: &Path,
) -> Result<(), StarError> {
    let inlist_dst = staged_dir.join("inlist");
    if !inlist_dst.exists() && staged_dir.join("rn").is_file() {
        if let Some(first_inlist) = parse_rn_stages(staged_dir, true)?
            .into_iter()
            .find_map(|st| match st {
                RnStage::DoOne { inlist, .. } => Some(inlist),
                RnStage::CopyCheckpoint { .. } => None,
            })
        {
            let src = staged_dir.join(&first_inlist);
            if src.is_file() {
                fs::copy(&src, &inlist_dst).map_err(|e| {
                    StarError::IoError(format!(
                        "failed copying '{}' to '{}': {e}",
                        src.display(),
                        inlist_dst.display()
                    ))
                })?;
            }
        }
    }
    Ok(())
}

fn collect_staged_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut BTreeMap<PathBuf, Vec<u8>>,
) -> Result<(), StarError> {
    if depth > 12 || !dir.is_dir() {
        return Ok(());
    }
    for entry in
        fs::read_dir(dir).map_err(|e| StarError::IoError(e.to_string()))?
    {
        let entry = entry.map_err(|e| StarError::IoError(e.to_string()))?;
        let name = entry.file_name();
        if depth == 0 && (name == "docs" || name == ".mesa_temp_cache") {
            continue;
        }
        let path = entry.path();
        let meta = fs::metadata(&path)
            .map_err(|e| StarError::IoError(e.to_string()))?;
        if meta.is_dir() {
            collect_staged_files(root, &path, depth + 1, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| StarError::IoError(e.to_string()))?
                .to_path_buf();
            let bytes = fs::read(&path)
                .map_err(|e| StarError::IoError(e.to_string()))?;
            out.insert(rel, bytes);
        }
    }
    Ok(())
}

/// Snapshots relative file contents under `staged_dir` prior to running a
/// search case, skipping `docs/` and `.mesa_temp_cache/`.
///
/// # Errors
/// Returns [`StarError`] if directory traversal or file reads fail.
pub fn snapshot_staged_files(
    staged_dir: &Path,
) -> Result<BTreeMap<PathBuf, Vec<u8>>, StarError> {
    let mut snap = BTreeMap::new();
    collect_staged_files(staged_dir, staged_dir, 0, &mut snap)?;
    Ok(snap)
}

/// Copies files created or modified inside `staged_dir` into `out_root` before
/// [`TempCaseStaging`] drops, skipping driver wrappers (`rn`,
/// `.rn_stage_capture`, `inlist`) and preserving streamed history files.
///
/// # Errors
/// Returns [`StarError`] if snapshotting or copying staged artifacts fails.
pub fn copy_generated_staged_artifacts(
    staged_dir: &Path,
    pre_snapshot: &BTreeMap<PathBuf, Vec<u8>>,
    out_root: &Path,
) -> Result<Vec<PathBuf>, StarError> {
    let mut copied = Vec::new();
    if !staged_dir.is_dir() {
        return Ok(copied);
    }
    if let (Ok(a), Ok(b)) =
        (fs::canonicalize(staged_dir), fs::canonicalize(out_root))
    {
        if a == b {
            return Ok(copied);
        }
    }
    let post = snapshot_staged_files(staged_dir)?;
    for (rel, bytes) in post {
        let is_root_driver =
            rel.parent().is_none_or(|p| p.as_os_str().is_empty())
                && matches!(
                    rel.file_name().and_then(|n| n.to_str()),
                    Some("rn" | ".rn_stage_capture" | "inlist")
                );
        if is_root_driver {
            continue;
        }
        if pre_snapshot.get(&rel).is_some_and(|prev| prev == &bytes) {
            continue;
        }
        let dst = out_root.join(&rel);
        let is_streamed_hist = matches!(
            rel.file_name().and_then(|n| n.to_str()),
            Some("history.data" | "map_history.data" | "binary_history.data")
        );
        if is_streamed_hist && dst.is_file() {
            continue;
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "failed creating artifact directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        fs::copy(staged_dir.join(&rel), &dst).map_err(|e| {
            StarError::IoError(format!(
                "failed copying staged artifact '{}' to '{}': {e}",
                rel.display(),
                dst.display()
            ))
        })?;
        copied.push(rel);
    }
    Ok(copied)
}

/// Options controlling an `astero` suite run (`#1841`).
#[derive(Debug, Clone, Copy)]
pub struct AsteroRunOptions<'a> {
    /// Whether `MESA_SKIP_OPTIONAL` branches in `./rn` are skipped (ignored
    /// by [`run_astero_config`]).
    pub skip_optional: bool,
    /// Optional per-stage step cap for smoke or windowed runs.
    pub max_steps_per_stage: Option<usize>,
    /// Whether to run a photo restart round-trip check after evolution.
    pub verify_restart: bool,
    /// Streaming log and artifact output options.
    pub logs_opts: StarLogsOptions<'a>,
    /// Inlist parsing and resolution-factor options (ignored by
    /// [`run_astero_config`], which reads those fields from `cfg_opts`).
    pub inlist_opts: InlistLoadOptions,
}

impl Default for AsteroRunOptions<'_> {
    fn default() -> Self {
        Self {
            skip_optional: true,
            max_steps_per_stage: None,
            verify_restart: true,
            logs_opts: StarLogsOptions::default(),
            inlist_opts: InlistLoadOptions::default(),
        }
    }
}

/// Executes a single `astero/test_suite/<case>` directory inside
/// [`TempCaseStaging`].
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// Propagates inlist, staging, or optimization errors.
pub fn run_astero_test_suite_case(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
) -> Result<CaseRunReport, StarError> {
    let (report, _record) = run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts: StarLogsOptions::default(),
            inlist_opts: InlistLoadOptions::default(),
        },
        None,
        None,
    )?;
    Ok(report)
}

/// Executes a single `astero/test_suite/<case>` directory while streaming
/// incremental MESA logs according to `logs_opts`.
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// Propagates inlist, staging, or optimization errors.
pub fn run_astero_test_suite_case_with_logs(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
) -> Result<CaseRunReport, StarError> {
    let (report, _record) = run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts: InlistLoadOptions::default(),
        },
        None,
        None,
    )?;
    Ok(report)
}

/// Executes a single `astero/test_suite/<case>` directory with explicit
/// [`StarLogsOptions`] and [`InlistLoadOptions`].
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// Propagates inlist, staging, or optimization errors.
pub fn run_astero_test_suite_case_with_options(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
) -> Result<CaseRunReport, StarError> {
    let (report, _record) = run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts,
        },
        None,
        None,
    )?;
    Ok(report)
}

/// [`run_astero_test_suite_case_with_options`] with the case's `set_param`
/// hook ([`AsteroCaseHooks`]).
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or the run fails.
pub fn run_astero_test_suite_case_with_case_hooks(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<CaseRunReport, StarError> {
    let (report, _record) = run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts,
        },
        set_param,
        None,
    )?;
    Ok(report)
}

/// [`run_astero_test_suite_case_with_case_hooks`] with the case's own star
/// extras as well, writing `<output_root>/run_record.json` when
/// `logs_opts.output_root` is set.
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// As [`run_astero_test_suite_case_with_case_hooks`].
#[allow(clippy::too_many_arguments)]
pub fn run_astero_test_suite_case_with_hooks(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
    star_extras: Option<&mut dyn StarExtras>,
) -> Result<CaseRunReport, StarError> {
    let (report, _record) = run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts,
        },
        set_param,
        star_extras,
    )?;
    Ok(report)
}

/// Executes [`run_astero_case`] and returns the assembled `spyres-run-record/1`
/// provenance record alongside the report.
///
/// Thin wrapper over [`run_astero_case`].
///
/// # Errors
/// As [`run_astero_test_suite_case_with_case_hooks`].
#[allow(clippy::too_many_arguments)]
pub fn run_astero_test_suite_case_with_run_record(
    orig_case_dir: &Path,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
    star_extras: Option<&mut dyn StarExtras>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_astero_case(
        orig_case_dir,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts,
        },
        set_param,
        star_extras,
    )
}

/// Canonical entry point for executing an `astero` suite case directory with
/// explicit [`AsteroRunOptions`] and optional [`AsteroCaseHooks`] /
/// [`StarExtras`] hooks (`#1841`).
///
/// Writes `<output_root>/run_record.json` when `opts.logs_opts.output_root` is
/// set and returns the assembled `spyres-run-record/1` provenance record
/// alongside the [`CaseRunReport`].
///
/// # Errors
/// Returns [`StarError`] when a named search parameter has no hook, the hook
/// fails, or staging or evolution fails.
pub fn run_astero_case(
    orig_case_dir: &Path,
    opts: AsteroRunOptions<'_>,
    set_param: Option<&mut dyn AsteroCaseHooks>,
    star_extras: Option<&mut dyn StarExtras>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    let AsteroRunOptions {
        skip_optional,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        inlist_opts,
    } = opts;
    let inlist_opts = apply_runner_inlist_env(inlist_opts)?;
    let case_name = orig_case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    ensure_entry_inlist_copied(staging.staged_dir.as_path())?;
    let first_bundle = InlistBundle::from_file_in_case_dir_with_options(
        staging.staged_dir.as_path(),
        "inlist",
        inlist_opts,
    )?;
    validate_astero_case_controls(
        staging.staged_dir.as_path(),
        &first_bundle,
        inlist_opts,
    )?;
    if first_bundle.job.astero_just_call_my_extras_check_model {
        // `run_star_astero` reads the search controls and runs
        // `init_obs_data` before it checks
        // `astero_just_call_my_extras_check_model`
        // (`astero/private/astero_run_support.f90:147-153, 172-174`), as
        // `run_astero_config` does; the run record keeps those writes.
        let mut frozen_ctrl = direct_astero_search_controls(
            staging.staged_dir.as_path(),
            inlist_opts,
        )?;
        init_obs_controls_for_bundle(&first_bundle, &mut frozen_ctrl)?;
        drop(staging);
        let mut default_extras = spyres_star::DefaultStarExtras;
        let ex: &mut dyn StarExtras =
            star_extras.unwrap_or(&mut default_extras);
        return run_star_case_with_unstaged_logs(
            orig_case_dir,
            StarRunOptions {
                skip_optional,
                max_steps_per_stage,
                verify_restart,
                logs_opts,
                load_opts: inlist_opts,
            },
            ex,
            vec![(
                String::from("astero:search_controls"),
                frozen_ctrl.write_log().clone(),
            )],
        );
    }
    run_astero_search_case_with_run_record(
        &staging,
        case_name,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        inlist_opts,
        set_param,
    )
}

/// Reads a direct run's `&astero_search_controls` and applies the `MESA_DIR`
/// fallback, as [`run_astero_config`] does for a `spyres-config/1` run. The
/// controls are labelled with the `astero` stage, the label the config
/// intake gives them, so both modes record the same events (`#2234`).
pub(crate) fn direct_astero_search_controls(
    case_dir: &Path,
    inlist_opts: InlistLoadOptions,
) -> Result<FrozenAsteroControls, StarError> {
    let ctrl =
        parse_astero_search_controls_with_options(case_dir, inlist_opts)?;
    let mut frozen_ctrl = FrozenAsteroControls::freeze_initial(
        ctrl,
        "astero",
        "astero_search_controls",
        "inlist_astero_search_controls",
    );
    if frozen_ctrl.mesa_dir.is_none() {
        if let Some(mesa_dir) = resolve_mesa_dir_env() {
            override_astero_control(
                &mut frozen_ctrl,
                "astero_search_controls",
                "mesa_dir",
                None,
                &ProvenanceValue::String(
                    mesa_dir.to_string_lossy().into_owned(),
                ),
                "runner:mesa_dir_env",
                "MESA_DIR environment fallback",
            )
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        }
    }
    Ok(frozen_ctrl)
}

pub(crate) fn run_astero_search_case_with_run_record(
    staging: &TempCaseStaging,
    case_name: &str,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    let t0 = Instant::now();
    let case_dir = staging.staged_dir.as_path();
    let _rates_run =
        spyres_star::micro::rates_run::RatesRunScope::enter_from_env()?;
    let frozen_ctrl = direct_astero_search_controls(case_dir, inlist_opts)?;

    let pre_snapshot = if logs_opts.output_root.is_some() {
        Some(snapshot_staged_files(case_dir)?)
    } else {
        None
    };

    let search_outcome = run_star_astero_frozen_with_case_hooks(
        case_dir,
        "inlist",
        max_steps_per_stage,
        &frozen_ctrl,
        logs_opts,
        inlist_opts,
        set_param,
    );
    if let (Some(out_root), Some(pre_snap)) =
        (logs_opts.output_root, pre_snapshot.as_ref())
    {
        if let Err(copy_err) =
            copy_generated_staged_artifacts(case_dir, pre_snap, out_root)
        {
            if search_outcome.is_ok() {
                return Err(copy_err);
            }
        }
    }
    let search_rep = search_outcome?;
    let last_mod = search_rep.last_model.as_ref().ok_or_else(|| {
        StarError::ConvergenceFailure(format!(
            "{case_name}: no astero tracks evaluated"
        ))
    })?;
    let mut photo_restart_verified = false;
    if verify_restart {
        let (c1, c2) = verify_photo_restart_parity(
            last_mod,
            1,
            &spyres_star::DefaultStarExtras,
        )?;
        photo_restart_verified = c1 == c2;
    }
    let search_log = search_rep
        .astero_write_log
        .clone()
        .unwrap_or_else(|| frozen_ctrl.write_log().clone());
    let mut run_record =
        direct_astero_run_record(case_dir, case_name, search_log, last_mod);
    record_harness_tracks_instrument(
        &mut run_record,
        logs_opts.save_search_tracks,
    );
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    let runtime_sec = t0.elapsed().as_secs_f64();
    let report = finalize_astero_case_report(
        case_name,
        &search_rep,
        last_mod,
        runtime_sec,
        max_steps_per_stage,
        verify_restart,
        photo_restart_verified,
    )?;
    Ok((report, run_record))
}

/// The run record of a direct astero search: the search controls log, then
/// the last star's logs with its `&star_job`, `&controls`, `&eos` and `&kap`
/// inlist load events (`#2234`). The search controls keep their single
/// baseline event.
fn direct_astero_run_record(
    case_dir: &Path,
    case_name: &str,
    search_log: ControlWriteLog,
    last_mod: &StarModel,
) -> RunRecord {
    let mut logs = vec![(String::from("astero:search_controls"), search_log)];
    logs.extend(collect_star_model_logs("stage_1", last_mod));
    let mut provenance = ProvenanceCollector::new(case_dir);
    provenance.add_inlist_load_events(
        "stage_1",
        case_dir,
        "inlist",
        &STAR_NAMELISTS,
        "stage_1:",
        &mut logs,
    );
    provenance.push_unstaged(logs);
    provenance.finish_suite("astero", case_name)
}

fn prepend_config_stage_logs_onto_collected(
    stage: &StarConfigStage,
    logs: &mut [(String, ControlWriteLog)],
) {
    let sources = [
        (":controls", stage.controls.write_log()),
        (":job", stage.job.write_log()),
        (":eos", stage.eos_config.write_log()),
        (":kap", stage.kap_config.write_log()),
    ];
    for (label, log) in logs.iter_mut() {
        for (suffix, src_log) in sources {
            if label.ends_with(suffix) {
                log.prepend_events(src_log.events());
                break;
            }
        }
    }
}

/// Executes an asteroseismic search run natively from a `spyres-config/1` TOML
/// file and returns the [`CaseRunReport`] alongside the assembled
/// `spyres-run-record/1` provenance record (`#1827`).
///
/// Thin wrapper over [`run_astero_config`].
///
/// Fails closed before staging or evolving when `extras.status` marks
/// unmigrated Fortran extras or when any input SHA-256 or schema check fails.
///
/// # Errors
/// Returns [`StarError`] on config validation, staging, optimization, or
/// run-record output failure.
#[allow(clippy::too_many_arguments)]
pub fn run_astero_config_with_run_record(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    skip_optional: bool,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    logs_opts: StarLogsOptions<'_>,
    set_param: Option<&mut dyn AsteroCaseHooks>,
    star_extras: Option<&mut dyn StarExtras>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    run_astero_config(
        config_path,
        cfg_opts,
        AsteroRunOptions {
            skip_optional,
            max_steps_per_stage,
            verify_restart,
            logs_opts,
            inlist_opts: InlistLoadOptions::default(),
        },
        set_param,
        star_extras,
    )
}

/// Canonical entry point for executing an asteroseismic search run from a
/// `spyres-config/1` TOML file with explicit [`AsteroRunOptions`] (`#1827`,
/// `#1841`).
///
/// `opts.skip_optional` and `opts.inlist_opts` are ignored because pre-resolved
/// `spyres-config/1` inputs carry `allow_unsupported_controls` and
/// `resolution_factor` on `cfg_opts`.
///
/// # Errors
/// Returns [`StarError`] on config validation, staging, optimization, or
/// run-record output failure.
#[allow(clippy::too_many_lines)]
pub fn run_astero_config(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    opts: AsteroRunOptions<'_>,
    set_param: Option<&mut dyn AsteroCaseHooks>,
    star_extras: Option<&mut dyn StarExtras>,
) -> Result<(CaseRunReport, RunRecord), StarError> {
    let AsteroRunOptions {
        skip_optional: _,
        max_steps_per_stage,
        verify_restart,
        logs_opts,
        inlist_opts: _,
    } = opts;
    let applied = apply_runner_inlist_env(InlistLoadOptions {
        allow_unsupported_controls: cfg_opts.allow_unsupported_controls,
        resolution_factor: cfg_opts.resolution_factor,
    })?;
    let mut eff_opts = cfg_opts.clone();
    eff_opts.allow_unsupported_controls = applied.allow_unsupported_controls;
    eff_opts.resolution_factor = applied.resolution_factor;
    // Fail closed on unmigrated extras, schema violations, or bad input digests
    // before touching staging or evolving.
    let _validated = load_astero_config(config_path, &eff_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;

    let orig_base = eff_opts
        .inputs_base_dir
        .clone()
        .or_else(|| {
            config_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("."));
    let case_name = orig_base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");

    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(&orig_base)?;
    let case_dir = staging.staged_dir.as_path();
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    let mut staged_opts = eff_opts;
    staged_opts.inputs_base_dir = Some(case_dir.to_path_buf());
    let bundle = load_astero_config(config_path, &staged_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    let mut frozen_ctrl = bundle.astero_controls.clone();
    if frozen_ctrl.mesa_dir.is_none() {
        if let Some(mesa_dir) = resolve_mesa_dir_env() {
            override_astero_control(
                &mut frozen_ctrl,
                "astero_search_controls",
                "mesa_dir",
                None,
                &ProvenanceValue::String(
                    mesa_dir.to_string_lossy().into_owned(),
                ),
                "runner:mesa_dir_env",
                "MESA_DIR environment fallback",
            )
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        }
    }

    if bundle
        .star
        .bundle
        .job
        .astero_just_call_my_extras_check_model
    {
        init_obs_controls_for_bundle(&bundle.star.bundle, &mut frozen_ctrl)?;
        let mut default_extras = spyres_star::DefaultStarExtras;
        let ex: &mut dyn StarExtras =
            star_extras.unwrap_or(&mut default_extras);
        ex.set_staged_case_dir(case_dir);
        ex.set_profile_output(
            logs_opts.write_profiles_override.unwrap_or(true),
        );
        let output_dir = logs_opts.output_root.or_else(|| {
            logs_opts
                .explicit_history_file
                .and_then(Path::parent)
                .filter(|p| !p.as_os_str().is_empty())
        });
        ex.set_output_dir(output_dir);
        let pre_snapshot = if logs_opts.output_root.is_some() {
            Some(snapshot_staged_files(case_dir)?)
        } else {
            None
        };
        let stage_outcome = run_do_one_stage_from_config_stage(
            &bundle.star,
            max_steps_per_stage,
            logs_opts,
            ex,
            t0,
        );
        if let (Some(out_root), Some(pre_snap)) =
            (logs_opts.output_root, pre_snapshot.as_ref())
        {
            if let Err(copy_err) =
                copy_generated_staged_artifacts(case_dir, pre_snap, out_root)
            {
                if stage_outcome.is_ok() {
                    return Err(copy_err);
                }
            }
        }
        let stage = stage_outcome?;
        cold_nets_guard.flush()?;
        let mut logs = vec![(
            String::from("astero:search_controls"),
            frozen_ctrl.write_log().clone(),
        )];
        let mut photo_restart_verified = false;
        let mut hr = HistoryRow::default();
        let mut assertions_passed = stage.terminated_in_init;
        if let Some(ref model) = stage.model {
            logs.extend(collect_star_model_logs("stage_1", model));
            hr = extract_history_row(model)?;
            assertions_passed =
                model.nz >= 2 && model.teff.is_finite() && model.teff > 0.0;
            if verify_restart && !stage.abnormal_termination {
                let (c1, c2) = verify_photo_restart_parity(model, 1, &*ex)?;
                photo_restart_verified = c1 == c2;
            }
        }
        let run_record = build_config_run_record(
            "astero",
            config_path,
            &bundle.config.config_sha256,
            &logs,
        );
        maybe_write_run_record(logs_opts.output_root, &run_record)?;
        let term = stage.report.termination_code.clone();
        let has_code = stage.report.has_termination_code;
        let passed = assertions_passed
            && (stage.terminated_by_extras || has_code)
            && term != "max_steps_cap"
            && term != "no_stages_executed"
            && !stage.abnormal_termination
            && stage.required_termination_ok
            && (stage.terminated_in_init
                || !verify_restart
                || photo_restart_verified);
        let report = build_case_report(
            case_name,
            passed,
            term,
            vec![stage.report],
            t0.elapsed().as_secs_f64(),
            hr,
            photo_restart_verified,
            assertions_passed,
        );
        return Ok((report, run_record));
    }

    let _rates_run =
        spyres_star::micro::rates_run::RatesRunScope::enter_from_env()?;
    let pre_snapshot = if logs_opts.output_root.is_some() {
        Some(snapshot_staged_files(case_dir)?)
    } else {
        None
    };
    let search_outcome = run_star_astero_from_frozen_bundle_with_case_hooks(
        &bundle.star.bundle,
        max_steps_per_stage,
        &frozen_ctrl,
        logs_opts,
        InlistLoadOptions {
            allow_unsupported_controls: staged_opts.allow_unsupported_controls,
            resolution_factor: staged_opts.resolution_factor,
        },
        set_param,
    );
    if let (Some(out_root), Some(pre_snap)) =
        (logs_opts.output_root, pre_snapshot.as_ref())
    {
        if let Err(copy_err) =
            copy_generated_staged_artifacts(case_dir, pre_snap, out_root)
        {
            if search_outcome.is_ok() {
                return Err(copy_err);
            }
        }
    }
    let search_rep = search_outcome?;
    cold_nets_guard.flush()?;
    let last_mod = search_rep.last_model.as_ref().ok_or_else(|| {
        StarError::ConvergenceFailure(format!(
            "{case_name}: no astero tracks evaluated"
        ))
    })?;
    let mut photo_restart_verified = false;
    if verify_restart {
        let (c1, c2) = verify_photo_restart_parity(
            last_mod,
            1,
            &spyres_star::DefaultStarExtras,
        )?;
        photo_restart_verified = c1 == c2;
    }
    let mut star_logs = collect_star_model_logs("stage_1", last_mod);
    prepend_config_stage_logs_onto_collected(&bundle.star, &mut star_logs);
    let mut logs = vec![(
        String::from("astero:search_controls"),
        search_rep
            .astero_write_log
            .clone()
            .unwrap_or_else(|| frozen_ctrl.write_log().clone()),
    )];
    logs.extend(star_logs);
    let mut run_record = build_config_run_record(
        "astero",
        config_path,
        &bundle.config.config_sha256,
        &logs,
    );
    record_harness_tracks_instrument(
        &mut run_record,
        logs_opts.save_search_tracks,
    );
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    let report = finalize_astero_case_report(
        case_name,
        &search_rep,
        last_mod,
        t0.elapsed().as_secs_f64(),
        max_steps_per_stage,
        verify_restart,
        photo_restart_verified,
    )?;
    Ok((report, run_record))
}

/// Evaluates whether an asteroseismic search run ended cleanly.
#[must_use]
pub fn is_astero_search_passed(
    assertions_passed: bool,
    effective_term: &str,
    uncapped: bool,
    restart_ok: bool,
) -> bool {
    let abnormal_termination = matches!(
        effective_term,
        "max_steps_cap"
            | "min_timestep_limit"
            | "max_number_retries"
            | "redo_limit"
            | "dt_is_zero"
            | "varcontrol_target < min_allowed_varcontrol_target"
            | "invalid dt_next in timestep_controller"
    );
    assertions_passed && !abnormal_termination && uncapped && restart_ok
}

#[allow(clippy::too_many_arguments)]
fn build_case_report(
    case_name: &str,
    passed: bool,
    termination_code: String,
    stages: Vec<StageRunReport>,
    runtime_sec: f64,
    hr: HistoryRow,
    photo_restart_verified: bool,
    assertions_passed: bool,
) -> CaseRunReport {
    let total_steps = stages.iter().map(|s| s.steps_taken).sum();
    let total_newton_iterations =
        stages.iter().map(|s| s.total_newton_iterations).sum();
    let total_retries = stages.iter().map(|s| s.total_retries).sum();
    CaseRunReport {
        case_name: String::from(case_name),
        tier: 0,
        passed,
        termination_code,
        stages,
        total_steps,
        total_newton_iterations,
        total_retries,
        total_runtime_sec: runtime_sec,
        wall_time_ms: runtime_sec * 1000.0,
        final_teff: spyres_math::exp10(hr.log_teff),
        final_log_l: hr.log_l,
        final_log_r: hr.log_r,
        final_log_tc: hr.log_center_t,
        final_log_rhoc: hr.log_center_rho,
        final_center_h1: hr.center_h1,
        final_center_he4: hr.center_he4,
        photo_restart_verified,
        assertions_passed,
    }
}

pub(crate) fn finalize_astero_case_report(
    case_name: &str,
    search_rep: &AsteroSearchReport,
    last_mod: &StarModel,
    runtime_sec: f64,
    max_steps_per_stage: Option<usize>,
    verify_restart: bool,
    photo_restart_verified: bool,
) -> Result<CaseRunReport, StarError> {
    let best = search_rep
        .best_sample_idx
        .and_then(|i| search_rep.samples.get(i));

    let assertions_passed = best.is_some_and(|b| {
        b.chi2.is_finite()
            && b.chi2 > 0.0
            && (max_steps_per_stage.is_some() || b.chi2 < 1.0e90)
    });

    let mut hr = extract_history_row(last_mod)?;
    let end_model_number = hr.model_number;
    if let Some(b) = best {
        hr.model_number = b.model_number;
        hr.star_age = b.age_yr;
        hr.star_mass = b.params.initial_mass;
        hr.log_teff = spyres_math::log10(b.teff.max(1.0));
        hr.log_l = b.log_l;
        hr.log_r = b.log_r;
        hr.log_g = b.logg;
    }
    let term_tail = search_rep.last_termination.as_str();
    let effective_term =
        search_rep.best_termination.as_deref().unwrap_or(term_tail);
    let case_termination = format!(
        "astero_{}_samples={}_best_chi2={:.6e}_term={term_tail}",
        search_rep.search_type,
        search_rep.samples.len(),
        search_rep.best_chi2,
    );
    let stages = if search_rep.track_stages.is_empty() {
        let mut stage_hr = hr;
        stage_hr.model_number = end_model_number;
        vec![StageRunReport {
            inlist_name: String::from("inlist"),
            steps_taken: search_rep.total_steps,
            total_newton_iterations: last_mod.total_num_solver_iterations,
            total_retries: 0,
            termination_code: String::new(),
            has_termination_code: false,
            runtime_sec,
            final_history: stage_hr,
            history_rows: vec![stage_hr],
            counters: None,
        }]
    } else {
        search_rep.track_stages.clone()
    };
    let passed = is_astero_search_passed(
        assertions_passed,
        effective_term,
        max_steps_per_stage.is_none(),
        !verify_restart || photo_restart_verified,
    );
    Ok(build_case_report(
        case_name,
        passed,
        case_termination,
        stages,
        runtime_sec,
        hr,
        photo_restart_verified,
        assertions_passed,
    ))
}

#[cfg(test)]
#[path = "astero_tests.rs"]
mod tests;
