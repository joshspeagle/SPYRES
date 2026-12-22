// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled binary `test_suite` runner and photo-restart wrapper (`#1841`).

use std::fs;
use std::path::Path;
use std::time::Instant;

use spyres_binary::inlist::config_intake::load_binary_config;
use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::step::extras::{BinaryExtras, DefaultBinaryExtras};
use spyres_binary::step::session::{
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
    build_config_run_record, build_suite_run_record, maybe_write_run_record,
};
use crate::staging::TempCaseStaging;
use crate::star::{stage_cold_run_nets, ColdNetsOutputGuard};

/// Executes a single `binary/test_suite/<case>` directory with default logging
/// and strict inlist validation.
///
/// # Errors
/// Propagates inlist, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
) -> Result<BinaryCaseRunReport, StarError> {
    run_binary_test_suite_case_with_logs(
        case_dir,
        max_steps_cap,
        BinaryLogsOptions::default(),
    )
}

/// Executes a single `binary/test_suite/<case>` directory while optionally
/// streaming incremental MESA-format logs according to `logs_opts`.
///
/// # Errors
/// Propagates inlist, setup, or coupled evolution errors.
pub fn run_binary_test_suite_case_with_logs(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
) -> Result<BinaryCaseRunReport, StarError> {
    run_binary_test_suite_case_with_options(
        case_dir,
        max_steps_cap,
        logs_opts,
        InlistLoadOptions::default(),
    )
}

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`] and default no-op [`DefaultBinaryExtras`].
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
    run_binary_test_suite_case_with_extras(
        case_dir,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        &mut extras,
    )
}

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`], [`ColdNetsOutputGuard`], runner env resolution, and
/// caller-supplied [`BinaryExtras`] hooks (`#148`, `#1841`), writing
/// `<output_root>/run_record.json` when `logs_opts.output_root` is set.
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
    let (report, _record) = run_binary_test_suite_case_with_run_record(
        case_dir,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        extras,
    )?;
    Ok(report)
}

/// Executes [`run_binary_test_suite_case_with_extras`] and returns the
/// assembled `spyres-run-record/1` provenance record alongside the report.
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
    let run_record = build_suite_run_record("binary", case_name, &logs);
    maybe_write_run_record(logs_opts.output_root, &run_record)?;
    Ok((report, run_record))
}

/// Executes a coupled binary run natively from a `spyres-config/1` TOML file
/// and returns the [`BinaryCaseRunReport`] alongside the assembled
/// `spyres-run-record/1` provenance record (`#1827`).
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
    let applied = apply_runner_inlist_env(InlistLoadOptions {
        allow_unsupported_controls: cfg_opts.allow_unsupported_controls,
        resolution_factor: cfg_opts.resolution_factor,
    })?;
    let mut eff_opts = cfg_opts.clone();
    eff_opts.allow_unsupported_controls = applied.allow_unsupported_controls;
    eff_opts.resolution_factor = applied.resolution_factor;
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

/// Restarts a coupled `binary/test_suite` case from a MESA `b_<photo>`
/// checkpoint file (`photo_path`) inside [`TempCaseStaging`].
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
