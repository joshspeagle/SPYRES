// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled binary `test_suite` runner and photo-restart wrapper (`#1841`).

use std::fs;
use std::path::Path;
use std::time::Instant;

use spyres_binary::inlist::config_intake::load_binary_config;
use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::step::extras::{BinaryExtras, DefaultBinaryExtras};
use spyres_binary::step::session::{
    run_binary_case_from_config_photo_restart_with_logs_and_record,
    run_binary_case_from_config_with_logs_and_record,
    run_binary_case_with_logs_and_record, run_binary_photo_restart_case,
    BinaryCaseRunReport, BinaryLogsOptions, BinaryPhotoRestartReport,
};
use spyres_binary::system::photos::load_mesa_binary_photo;
use spyres_schema::run_record::RunRecord;
use spyres_star::controls::StarError;
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::InlistLoadOptions;

use crate::inlist_env::apply_runner_inlist_env;
use crate::provenance::{
    build_config_run_record, maybe_write_run_record, ProvenanceCollector,
    STAR_NAMELISTS,
};
use crate::staging::TempCaseStaging;
use crate::star::{stage_cold_run_nets, ColdNetsOutputGuard};

/// Options controlling a coupled `binary` suite run (`#1841`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BinaryRunOptions<'a> {
    /// Optional step cap for smoke or windowed runs.
    pub max_steps_cap: Option<usize>,
    /// Streaming log and artifact output options.
    pub logs_opts: BinaryLogsOptions<'a>,
    /// Inlist parsing and resolution-factor options (ignored by
    /// [`run_binary_config`], which reads those fields from `cfg_opts`).
    pub inlist_opts: InlistLoadOptions,
}

/// Executes a single `binary/test_suite/<case>` directory with default logging
/// and strict inlist validation.
///
/// Thin wrapper over [`run_binary_suite_case`].
///
/// # Errors
/// Propagates inlist, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
) -> Result<BinaryCaseRunReport, StarError> {
    let mut extras = DefaultBinaryExtras;
    let (report, _record) = run_binary_suite_case(
        case_dir,
        BinaryRunOptions {
            max_steps_cap,
            ..BinaryRunOptions::default()
        },
        &mut extras,
    )?;
    Ok(report)
}

/// Executes a single `binary/test_suite/<case>` directory while optionally
/// streaming incremental MESA-format logs according to `logs_opts`.
///
/// Thin wrapper over [`run_binary_suite_case`].
///
/// # Errors
/// Propagates inlist, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case_with_logs(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
) -> Result<BinaryCaseRunReport, StarError> {
    let mut extras = DefaultBinaryExtras;
    let (report, _record) = run_binary_suite_case(
        case_dir,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts: InlistLoadOptions::default(),
        },
        &mut extras,
    )?;
    Ok(report)
}

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`] and default no-op [`DefaultBinaryExtras`].
///
/// Thin wrapper over [`run_binary_suite_case`].
///
/// # Errors
/// Propagates inlist, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case_with_options(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
) -> Result<BinaryCaseRunReport, StarError> {
    let mut extras = DefaultBinaryExtras;
    let (report, _record) = run_binary_suite_case(
        case_dir,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts,
        },
        &mut extras,
    )?;
    Ok(report)
}

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`], [`ColdNetsOutputGuard`], runner env resolution, and
/// caller-supplied [`BinaryExtras`] hooks (`#148`, `#1841`), writing
/// `<output_root>/run_record.json` when `logs_opts.output_root` is set.
///
/// Thin wrapper over [`run_binary_suite_case`].
///
/// # Errors
/// Propagates inlist, cold-net guard, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case_with_extras(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<BinaryCaseRunReport, StarError> {
    let (report, _record) = run_binary_suite_case(
        case_dir,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts,
        },
        extras,
    )?;
    Ok(report)
}

/// Executes [`run_binary_suite_case`] and returns the assembled
/// `spyres-run-record/1` provenance record alongside the report.
///
/// Thin wrapper over [`run_binary_suite_case`].
///
/// # Errors
/// Propagates inlist, cold-net guard, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case_with_run_record(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    run_binary_suite_case(
        case_dir,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts,
        },
        extras,
    )
}

/// Canonical entry point for executing a coupled `binary` suite case directory
/// with explicit [`BinaryRunOptions`] and caller-supplied [`BinaryExtras`]
/// hooks (`#148`, `#1841`).
///
/// Named `run_binary_suite_case` to avoid shadowing
/// `spyres_binary::step::session::run_binary_case`.
///
/// # Errors
/// Propagates inlist, cold-net guard, setup, or coupled evolution errors.
pub fn run_binary_suite_case(
    case_dir: &Path,
    opts: BinaryRunOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    let BinaryRunOptions {
        max_steps_cap,
        logs_opts,
        inlist_opts,
    } = opts;
    let inlist_opts = apply_runner_inlist_env(inlist_opts)?;
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let (report, logs) = run_binary_case_with_logs_and_record(
        case_dir,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        extras,
    )?;
    cold_nets_guard.flush()?;
    let mut logs = logs;
    let mut provenance = ProvenanceCollector::new(case_dir);
    add_binary_direct_load_events(
        &mut provenance,
        case_dir,
        inlist_opts,
        &mut logs,
    );
    provenance.push_unstaged(logs);
    let run_record = provenance.finish_suite("binary", case_name);
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    Ok((report, run_record))
}

/// Adds the inlist load events of a direct binary run (`#2234`): the
/// `&binary_job` and `&binary_controls` reads of the entry inlist onto the
/// binary log, and each star's inlist onto its `donor:` / `accretor:` logs,
/// matching the logs a `spyres-config/1` binary run records.
pub(crate) fn add_binary_direct_load_events(
    provenance: &mut ProvenanceCollector,
    case_dir: &Path,
    inlist_opts: InlistLoadOptions,
    logs: &mut [(String, spyres_schema::provenance::ControlWriteLog)],
) {
    // `BinaryInlistControls::from_case_dir_with_options` picks the same entry.
    let entry = if case_dir.join("inlist").is_file() {
        "inlist"
    } else {
        "inlist_project"
    };
    if let Some((_, log)) = logs
        .iter_mut()
        .find(|(label, _)| label == "binary:controls")
    {
        provenance.add_inlist_load_events_onto(
            "binary",
            case_dir,
            entry,
            &["binary_job", "binary_controls"],
            log,
        );
    }
    let bctrl = match BinaryInlistControls::from_case_dir_with_options(
        case_dir,
        inlist_opts,
    ) {
        Ok(b) => b,
        Err(e) => {
            provenance.record_error(
                "CFG-ERR-PROV-002",
                "binary",
                format!("cannot read the binary star inlist names: {e}"),
            );
            return;
        }
    };
    for (prefix, inlist) in [
        ("donor:", &bctrl.inlist_names[0]),
        ("accretor:", &bctrl.inlist_names[1]),
    ] {
        if logs.iter().any(|(label, _)| label.starts_with(prefix)) {
            provenance.add_inlist_load_events(
                "stage_1",
                case_dir,
                inlist,
                &STAR_NAMELISTS,
                prefix,
                logs,
            );
        }
    }
}

/// Executes a coupled binary run natively from a `spyres-config/1` TOML file
/// and returns the [`BinaryCaseRunReport`] alongside the assembled
/// `spyres-run-record/1` provenance record (`#1827`).
///
/// Thin wrapper over [`run_binary_config`].
///
/// Fails closed before evolving when `extras.status` marks unmigrated Fortran
/// extras or when any input SHA-256 or schema check fails.
///
/// # Errors
/// Returns [`StarError`] on config validation, cold-net guard, setup, coupled
/// evolution, or run-record output failure.
pub fn run_binary_config_with_run_record(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    run_binary_config(
        config_path,
        cfg_opts,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts: InlistLoadOptions::default(),
        },
        None,
        extras,
    )
}

fn validate_binary_photo_path(
    photo_path: &Path,
) -> Result<(&str, &Path), StarError> {
    if !photo_path.is_file() {
        return Err(StarError::IoError(format!(
            "binary restart photo {} does not exist",
            photo_path.display()
        )));
    }
    let fname =
        photo_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "invalid binary photo path {}",
                    photo_path.display()
                ))
            })?;
    let photo_stem = fname.strip_prefix("b_").ok_or_else(|| {
        StarError::InvalidInput(format!(
            "binary restart photo {} must be named b_<photo>",
            photo_path.display()
        ))
    })?;
    let photo_dir = photo_path.parent().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "binary restart photo {} has no parent directory",
            photo_path.display()
        ))
    })?;
    Ok((photo_stem, photo_dir))
}

fn copy_binary_file_if_different(
    src: &Path,
    dst: &Path,
) -> Result<(), StarError> {
    if src == dst {
        return Ok(());
    }
    if let (Ok(a), Ok(b)) = (fs::canonicalize(src), fs::canonicalize(dst)) {
        if a == b {
            return Ok(());
        }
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

fn run_binary_config_restart_inner(
    config_path: &Path,
    eff_opts: ConfigLoadOptions,
    photo_path: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    let (photo_stem, photo_dir) = validate_binary_photo_path(photo_path)?;
    let loaded = load_mesa_binary_photo(photo_path)?;
    let orig_base = eff_opts
        .inputs_base_dir
        .clone()
        .or_else(|| {
            config_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    // Validate config before touching staging.
    let _validated = load_binary_config(config_path, &eff_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    let staging = TempCaseStaging::new(&orig_base)?;
    let case_dir = staging.staged_dir.as_path();
    let mut staged_opts = eff_opts;
    staged_opts.inputs_base_dir = Some(case_dir.to_path_buf());
    let bundle = load_binary_config(config_path, &staged_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;

    // Stage restart photo set before snapshotting so pre-existing photos
    // are not copied back over output_root.
    let b_dst = case_dir
        .join(bundle.controls.photo_directory.trim())
        .join(format!("b_{photo_stem}"));
    copy_binary_file_if_different(photo_path, &b_dst)?;
    if loaded.photo.have_star[0] {
        let src1 = photo_dir.join(format!("1_{photo_stem}"));
        let dst1 = case_dir
            .join(bundle.star1.bundle.controls.output.photo_directory.trim())
            .join(format!("1_{photo_stem}"));
        if src1.is_file() {
            copy_binary_file_if_different(&src1, &dst1)?;
        }
    }
    if loaded.photo.have_star[1] {
        if let Some(ref s2) = bundle.star2 {
            let src2 = photo_dir.join(format!("2_{photo_stem}"));
            let dst2 = case_dir
                .join(s2.bundle.controls.output.photo_directory.trim())
                .join(format!("2_{photo_stem}"));
            if src2.is_file() {
                copy_binary_file_if_different(&src2, &dst2)?;
            }
        }
    }
    let pre_snapshot = logs_opts
        .output_root
        .map(|_| crate::astero::snapshot_staged_files(case_dir))
        .transpose()?;
    let exec_result =
        run_binary_case_from_config_photo_restart_with_logs_and_record(
            &bundle,
            photo_path,
            max_steps_cap,
            logs_opts,
            extras,
        );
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
    let (report, logs) = exec_result?;
    cold_nets_guard.flush()?;
    let run_record = build_config_run_record(
        "binary",
        config_path,
        &bundle.config.config_sha256,
        &logs,
    );
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    Ok((report, run_record))
}

/// Variant of [`run_binary_config_with_run_record`] supporting MESA `./re`
/// binary photo restart (`binary/work/re:1-31`,
/// `binary/private/run_binary_support.f90:114-126`).
///
/// Thin wrapper over [`run_binary_config`].
///
/// # Errors
/// Returns [`StarError`] on config validation, invalid `restart_photo` or
/// missing companion `{1,2}_<photo>`, staging, coupled evolution, or
/// run-record output failure.
pub fn run_binary_config_with_restart_and_run_record(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    max_steps_cap: Option<usize>,
    restart_photo: Option<&Path>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    run_binary_config(
        config_path,
        cfg_opts,
        BinaryRunOptions {
            max_steps_cap,
            logs_opts,
            inlist_opts: InlistLoadOptions::default(),
        },
        restart_photo,
        extras,
    )
}

/// Canonical entry point for executing a coupled binary run from a
/// `spyres-config/1` TOML file with explicit [`BinaryRunOptions`] (`#1827`,
/// `#1841`).
///
/// `opts.inlist_opts` is ignored because pre-resolved `spyres-config/1` inputs
/// carry `allow_unsupported_controls` and `resolution_factor` on `cfg_opts`.
///
/// # Errors
/// Returns [`StarError`] on config validation, invalid `restart_photo` or
/// missing companion `{1,2}_<photo>`, staging, coupled evolution, or
/// run-record output failure.
pub fn run_binary_config(
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    opts: BinaryRunOptions<'_>,
    restart_photo: Option<&Path>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, RunRecord), StarError> {
    let BinaryRunOptions {
        max_steps_cap,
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
    if let Some(photo_path) = restart_photo {
        return run_binary_config_restart_inner(
            config_path,
            eff_opts,
            photo_path,
            max_steps_cap,
            logs_opts,
            extras,
        );
    }
    let bundle = load_binary_config(config_path, &eff_opts)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    let case_dir = bundle.star1.bundle.case_dir.as_path();
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let pre_snapshot = logs_opts
        .output_root
        .map(|_| crate::astero::snapshot_staged_files(case_dir))
        .transpose()?;
    let exec_result = run_binary_case_from_config_with_logs_and_record(
        &bundle,
        max_steps_cap,
        logs_opts,
        extras,
    );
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
    let (report, logs) = exec_result?;
    cold_nets_guard.flush()?;
    let run_record = build_config_run_record(
        "binary",
        config_path,
        &bundle.config.config_sha256,
        &logs,
    );
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    Ok((report, run_record))
}

/// Restarts a raw coupled `binary` case directory from a MESA `b_<photo>`
/// checkpoint file (`binary/work/re:1-31`), preserving existing logs for
/// append and copying newly generated artifacts back to `output_root`.
///
/// Unlike [`run_binary_test_suite_photo_restart_with_extras`], this entry point
/// passes `final_model = Some("skip")` so cases without `final.mod` succeed.
/// Kept separate from [`run_binary_suite_case`] because it takes photo-restart
/// inputs and returns [`BinaryPhotoRestartReport`].
///
/// # Errors
/// Returns [`StarError`] if `photo_path` or companion `{1,2}_<photo>` files
/// cannot be read, non-zero `BinaryXtra` cannot be restored, or evolution
/// fails.
pub fn run_binary_test_suite_restart_with_extras(
    orig_case_dir: &Path,
    photo_path: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<BinaryPhotoRestartReport, StarError> {
    let inlist_opts = apply_runner_inlist_env(inlist_opts)?;
    let (photo_stem, photo_dir) = validate_binary_photo_path(photo_path)?;
    let loaded = load_mesa_binary_photo(photo_path)?;
    if (loaded.cur_xtra.is_non_default() || loaded.old_xtra.is_non_default())
        && !extras.supports_set_binary_xtra()
    {
        return Err(StarError::InvalidInput(format!(
            "binary photo {} has non-default ixtra/xtra/lxtra words and extras \
             does not implement set_binary_xtra",
            photo_path.display()
        )));
    }

    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let case_name = orig_case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let bctrl = BinaryInlistControls::from_case_dir_with_options(
        case_dir,
        inlist_opts,
    )?;

    let b_dst = case_dir
        .join(bctrl.photo_directory.trim())
        .join(format!("b_{photo_stem}"));
    copy_binary_file_if_different(photo_path, &b_dst)?;
    for idx in 1..=2_usize {
        if loaded.photo.have_star[idx - 1] {
            let src = photo_dir.join(format!("{idx}_{photo_stem}"));
            if src.is_file() {
                if let Ok(sb) = spyres_star::InlistBundle::from_file_in_case_dir_with_options(
                    case_dir,
                    &bctrl.inlist_names[idx - 1],
                    inlist_opts,
                ) {
                    let dst = case_dir
                        .join(sb.controls.output.photo_directory.trim())
                        .join(format!("{idx}_{photo_stem}"));
                    copy_binary_file_if_different(&src, &dst)?;
                }
            }
        }
    }
    let pre_snapshot = logs_opts
        .output_root
        .map(|_| crate::astero::snapshot_staged_files(case_dir))
        .transpose()?;
    let exec_result = run_binary_photo_restart_case(
        case_dir,
        &case_name,
        photo_dir,
        photo_stem,
        &loaded,
        bctrl,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        Some("skip"),
        extras,
        t0,
    );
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
    exec_result
}

/// Restarts a coupled `binary/test_suite` case from a MESA `b_<photo>`
/// checkpoint file (`photo_path`) inside [`TempCaseStaging`].
///
/// Kept separate from [`run_binary_suite_case`] because it takes photo-restart
/// inputs and returns [`BinaryPhotoRestartReport`].
///
/// # Errors
/// Returns [`StarError`] if `photo_path` or companion `{1,2}_<photo>` files
/// cannot be read, `cold_nets_dir` is `Some` and invalid, non-zero
/// `BinaryXtra` cannot be restored, evolution fails, or a terminating run does
/// not write the target `final_model`.
#[allow(clippy::too_many_arguments)]
pub fn run_binary_test_suite_photo_restart_with_extras(
    orig_case_dir: &Path,
    photo_path: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    final_model: Option<&str>,
    cold_nets_dir: Option<&Path>,
    extras: &mut dyn BinaryExtras,
) -> Result<BinaryPhotoRestartReport, StarError> {
    let inlist_opts = apply_runner_inlist_env(inlist_opts)?;
    let fname =
        photo_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "invalid binary photo path {}",
                    photo_path.display()
                ))
            })?;
    let photo_stem = fname.strip_prefix("b_").ok_or_else(|| {
        StarError::InvalidInput(format!(
            "binary restart photo {} must be named b_<photo>",
            photo_path.display()
        ))
    })?;
    let photo_dir = photo_path.parent().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "binary restart photo {} has no parent directory",
            photo_path.display()
        ))
    })?;
    let loaded = load_mesa_binary_photo(photo_path)?;
    if (loaded.cur_xtra.is_non_default() || loaded.old_xtra.is_non_default())
        && !extras.supports_set_binary_xtra()
    {
        return Err(StarError::InvalidInput(format!(
            "binary photo {} has non-default ixtra/xtra/lxtra words and extras \
             does not implement set_binary_xtra",
            photo_path.display()
        )));
    }

    let t0 = Instant::now();
    let staging = TempCaseStaging::new_temp_copy(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    stage_cold_run_nets(cold_nets_dir, case_dir)?;
    let case_name = orig_case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let bctrl = BinaryInlistControls::from_case_dir_with_options(
        case_dir,
        inlist_opts,
    )?;

    let b_dst_dir = case_dir.join(bctrl.photo_directory.trim());
    fs::create_dir_all(&b_dst_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create staged binary photo dir {}: {e}",
            b_dst_dir.display()
        ))
    })?;
    fs::copy(photo_path, b_dst_dir.join(fname)).map_err(|e| {
        StarError::IoError(format!(
            "failed to stage binary photo {}: {e}",
            photo_path.display()
        ))
    })?;

    run_binary_photo_restart_case(
        case_dir,
        &case_name,
        photo_dir,
        photo_stem,
        &loaded,
        bctrl,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        final_model,
        extras,
        t0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_run_options_default_matches_legacy_entry_defaults() {
        let opts = BinaryRunOptions::default();
        assert!(opts.max_steps_cap.is_none());
        assert_eq!(opts.inlist_opts, InlistLoadOptions::default());
        assert!(opts.logs_opts.output_root.is_none());
        assert!(!opts.logs_opts.write_star_logs);
    }
}
