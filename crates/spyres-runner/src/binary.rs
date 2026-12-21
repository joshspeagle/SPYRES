// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled binary `test_suite` runner and photo-restart wrapper (`#1841`).

use std::fs;
use std::path::Path;
use std::time::Instant;

use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::step::extras::{BinaryExtras, DefaultBinaryExtras};
use spyres_binary::step::session::{
    run_binary_case, run_binary_photo_restart_case, BinaryCaseRunReport,
    BinaryLogsOptions, BinaryPhotoRestartReport,
};
use spyres_binary::system::photos::load_mesa_binary_photo;
use spyres_star::controls::StarError;
use spyres_star::inlist::parser::InlistLoadOptions;

use crate::inlist_env::{apply_runner_inlist_env, resolve_bench_log_enabled};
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
/// caller-supplied [`BinaryExtras`] hooks (`#148`, `#1841`).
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
    let inlist_opts = apply_runner_inlist_env(inlist_opts)?;
    let mut cold_nets_guard =
        ColdNetsOutputGuard::new(case_dir, logs_opts.output_root)?;
    let report =
        run_binary_case(case_dir, max_steps_cap, logs_opts, inlist_opts, extras)?;
    cold_nets_guard.flush()?;
    if resolve_bench_log_enabled() {
        let uncapped = max_steps_cap.is_none();
        eprintln!(
            "[binary_e2e] case={} uncapped={uncapped} passed={} steps={} term={} m1={:.4} m2={:.4} sep={:.4} wall_s={:.2}",
            report.case_name,
            report.passed,
            report.total_steps,
            report.termination_code,
            report.final_m1_msun,
            report.final_m2_msun,
            report.final_separation_rsun,
            report.wall_time_ms / 1000.0,
        );
    }
    Ok(report)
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
        max_steps_cap,
        logs_opts,
        inlist_opts,
        final_model,
        extras,
        t0,
    )
}
