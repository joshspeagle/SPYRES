// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled binary evolution session driver for `SPYRES` (`#148`, `#1841`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_const::{MSUN, RSUN, SECDAY, SECYER};
use spyres_schema::provenance::ControlWriteLog;
use spyres_star::inlist::runner::termination_code_string_okay_opt;
use spyres_star::io::terminal::HistoryValueSources;
use spyres_star::state::aux_hooks::{ResultReason, TerminalOutputTarget};
use spyres_star::{
    init_model_from_restart_photo, DefaultStarExtras, InlistBundle,
    InlistLoadOptions, StarError, StarModel,
};

use crate::history::columns::resolve_binary_history_columns;
use crate::history::pgbinary_data::PgbinaryData;
use crate::history::writer::BinaryLogsWriter;
use crate::inlist::config_intake::BinaryConfigBundle;
use crate::inlist::controls::BinaryInlistControls;
use crate::step::extras::{BinaryExtras, BinaryExtrasAction};
use crate::system::init::{
    apply_binary_controls_to_star, init_binary_star_component,
    init_binary_star_component_from_bundle,
};
use crate::system::photo_mesa_build::{BinaryPhotoHistory, BinaryStepValues};
use crate::system::photos::{load_mesa_binary_photo, LoadedMesaBinaryPhoto};
use crate::system::system::{BinaryCompanion, BinarySystem};

/// Telemetry report for a coupled binary evolution run.
#[derive(Debug, Clone)]
pub struct BinaryCaseRunReport {
    /// Directory basename of the executed case.
    pub case_name: String,
    /// Whether physical evolution terminated before any external `max_steps_cap`.
    pub passed: bool,
    /// Termination code string (e.g., `"max_age"`, `"accretor_overflow_terminate"`, `"MaxStepsCap"`).
    pub termination_code: String,
    /// Number of coupled binary steps completed.
    pub total_steps: usize,
    /// Final star 1 mass $M_1$ ($M_\odot$).
    pub final_m1_msun: f64,
    /// Final star 2 mass $M_2$ ($M_\odot$).
    pub final_m2_msun: f64,
    /// Final orbital separation $a$ ($R_\odot$).
    pub final_separation_rsun: f64,
    /// Final orbital period $P$ (days).
    pub final_period_days: f64,
    /// Final mass-transfer rate $|\dot{M}_{\mathrm{tr}}|$ ($M_\odot\,\mathrm{yr}^{-1}$).
    pub final_abs_mdot_msun_yr: f64,
    /// Wall-clock runtime in milliseconds (`ms`).
    pub wall_time_ms: f64,
    /// Cumulative outer binary retries (`outer_retry > 0`).
    pub binary_retries: usize,
    /// Cumulative coupled implicit mass-transfer trials.
    pub implicit_trials: usize,
    /// Cumulative solver `CutDt` restarts.
    pub dt_cuts: usize,
    /// Cumulative hard-limit / `delta_mdot_hard_limit` retries.
    pub hard_limit_retries: usize,
    /// Cumulative outer retries accumulated by the active donor star.
    pub donor_retries: usize,
    /// Cumulative outer retries accumulated by the accretor star (`0` for point mass).
    pub accretor_retries: usize,
}

/// Telemetry and output paths returned by restarting a `binary/test_suite` case
/// from a MESA `b_<photo>` checkpoint set.
#[derive(Debug, Clone)]
pub struct BinaryPhotoRestartReport {
    /// Standard [`BinaryCaseRunReport`] with `total_steps` counting restarted steps.
    pub report: BinaryCaseRunReport,
    /// `model_number` decoded from `b_<photo>` before restarted steps run.
    pub photo_model_number: usize,
    /// `model_number` decoded from `1_<photo>` before restarted steps run (when present).
    pub star1_photo_model_number: Option<usize>,
    /// `model_number` decoded from `2_<photo>` before restarted steps run (when present).
    pub star2_photo_model_number: Option<usize>,
    /// Path to target `final_model` written under `output_root` (when any).
    pub saved_model_path: Option<PathBuf>,
    /// Path to restarted `binary_history.data` written under `output_root` (when any).
    pub history_path: Option<PathBuf>,
    /// Path to restarted star 1 component history file (when written).
    pub star1_history_path: Option<PathBuf>,
    /// Path to restarted star 2 component history file (when written).
    pub star2_history_path: Option<PathBuf>,
}

/// Configuration for incremental MESA `binary_history.data` and component
/// `LOGS1/`/`LOGS2/` output during `binary/test_suite` execution (`#163`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BinaryLogsOptions<'a> {
    /// Optional root directory under which `<log_directory>/<history_name>` and
    /// component `LOGS1/` / `LOGS2/` files are written.
    pub output_root: Option<&'a Path>,
    /// Optional explicit output file path for `binary_history.data`.
    pub explicit_binary_history_file: Option<&'a Path>,
    /// Optional override for `history_interval` (`Some(1)` writes every step).
    pub history_interval_override: Option<usize>,
    /// Whether to also write component stellar `LOGS1/` / `LOGS2/` files when
    /// `output_root` is provided (`true` by default when targeting a directory).
    pub write_star_logs: bool,
}

fn contextualize_binary_step_error(
    case_name: &str,
    step_num: usize,
    err: StarError,
) -> StarError {
    match err {
        StarError::InvalidInput(msg) => StarError::InvalidInput(format!(
            "[{case_name} step {step_num}] {msg}"
        )),
        StarError::IoError(msg) => {
            StarError::IoError(format!("[{case_name} step {step_num}] {msg}"))
        }
        StarError::MicrophysicsError(msg) => StarError::MicrophysicsError(
            format!("[{case_name} step {step_num}] {msg}"),
        ),
        StarError::Terminated {
            model_number,
            reason,
        } => StarError::Terminated {
            model_number,
            reason: format!("[{case_name} step {step_num}] {reason}"),
        },
        StarError::StepFailure(mut info) => {
            info.detail =
                format!("[{case_name} step {step_num}] {}", info.detail);
            StarError::StepFailure(info)
        }
        StarError::ConvergenceFailure(msg) => StarError::ConvergenceFailure(
            format!("[{case_name} step {step_num}] {msg}"),
        ),
    }
}

/// The per-star `before_step_loop` work a binary run performs
/// (`star/job/run_star_support.f90:567-640`): `star_adjust_net` when
/// `enable_adaptive_network`, `extend_net` when `auto_extend_net`,
/// `star_remove_fallback` when `remove_fallback_at_each_step`, and
/// `set_cumulative_energy_error_each_step_if_age_less_than`.
/// Returns whether `extend_net` changed a star's net (it divides `dt_next`).
///
/// # Errors
/// Propagates `star_adjust_net`, `extend_net` and `star_remove_fallback`
/// errors (`failed(...)`, `run_star_support.f90:576, 581, 598`).
fn before_step_loop_for_stars(
    bin: &mut BinarySystem,
    case_dir: &Path,
) -> Result<bool, StarError> {
    let mut changed = false;
    let mut stars: Vec<&mut StarModel> = vec![&mut bin.donor];
    if let BinaryCompanion::Star(ref mut s2) = bin.companion {
        stars.push(s2);
    }
    for s in stars {
        // `star/job/run_star_support.f90:525`.
        s.aux.step_hist.result_reason = ResultReason::Normal;
        // `star/job/run_star_support.f90:545-561`.
        spyres_star::inlist::runner::stage_stepper::before_step_garbage_collection(s)?;
        // `star/job/run_star_support.f90:567-577`.
        if s.job.enable_adaptive_network {
            spyres_star::micro::adjust_net::check_adjust_net(s, case_dir)?;
        }
        if s.job.auto_extend_net {
            changed |= spyres_star::micro::extend_net::extend_net(s, case_dir)?;
        }
        // `star/job/run_star_support.f90:596-599`; binary stars run with the
        // default star extras (as in `init_model_from_zams_seed` above).
        if s.job.remove_fallback_at_each_step {
            spyres_star::mesh::remove_center::do_remove_fallback(
                s,
                &mut DefaultStarExtras,
            )?;
        }
        if s.star_age
            < s.job.set_cumulative_energy_error_each_step_if_age_less_than
        {
            // `star/job/run_star_support.f90:636-640`: sets only
            // `s% cumulative_energy_error`, leaving `cumulative_energy_error_old`
            // untouched.
            s.aux.cumulative_energy_error = s.job.new_cumulative_energy_error;
        }
    }
    Ok(changed)
}

/// The per-star `after_step_loop` bookkeeping performed after an accepted binary
/// step (`binary/private/run_binary_support.f90:691-704` ->
/// `star/job/run_star_support.f90:689-692`).
fn after_step_loop_for_stars(bin: &mut BinarySystem) {
    let reset_at_step = |s: &mut StarModel| {
        if i64::try_from(s.model_number)
            .is_ok_and(|m| m == s.job.set_cumulative_energy_error_at_step)
        {
            // `star/job/run_star_support.f90:689-692`: sets only
            // `s% cumulative_energy_error`, leaving `cumulative_energy_error_old`
            // untouched.
            s.aux.cumulative_energy_error = s.job.new_cumulative_energy_error;
        }
    };
    reset_at_step(&mut bin.donor);
    if let BinaryCompanion::Star(ref mut s2) = bin.companion {
        reset_at_step(s2);
    }
}

/// Collect cloned provenance write logs across `bin.controls`, `bin.donor`,
/// and (when present) the accretor [`StarModel`].
#[must_use]
pub fn collect_binary_provenance_logs(
    bin: &BinarySystem,
) -> Vec<(String, ControlWriteLog)> {
    let mut out = Vec::with_capacity(9);
    out.push((
        String::from("binary:controls"),
        bin.controls.write_log().clone(),
    ));
    for (suffix, log) in [
        ("controls", bin.donor.controls.write_log()),
        ("job", bin.donor.job.write_log()),
        ("eos", bin.donor.eos_config.write_log()),
        ("kap", bin.donor.kap_config.write_log()),
    ] {
        out.push((format!("donor:{suffix}"), log.clone()));
    }
    if let BinaryCompanion::Star(s2) = &bin.companion {
        for (suffix, log) in [
            ("controls", s2.controls.write_log()),
            ("job", s2.job.write_log()),
            ("eos", s2.eos_config.write_log()),
            ("kap", s2.kap_config.write_log()),
        ] {
            out.push((format!("accretor:{suffix}"), log.clone()));
        }
    }
    out
}

/// Canonical coupled binary evolution entry point operating directly on
/// `case_dir` without test-suite staging or cold-run net guards (`#1841`).
///
/// # Errors
/// Propagates inlist loading, component initialization, or coupled evolution
/// errors.
pub fn run_binary_case(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<BinaryCaseRunReport, StarError> {
    let (report, _logs) = run_binary_case_with_logs_and_record(
        case_dir,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        extras,
    )?;
    Ok(report)
}

/// Execute [`run_binary_case`] and return the collected provenance write logs
/// across binary, donor, and optional accretor frozen controls (`#1815`).
///
/// # Errors
/// Propagates inlist loading, component initialization, or coupled evolution
/// errors.
pub fn run_binary_case_with_logs_and_record(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, Vec<(String, ControlWriteLog)>), StarError> {
    let bctrl = BinaryInlistControls::from_case_dir_with_options(
        case_dir,
        inlist_opts,
    )?;
    run_binary_case_inner(
        case_dir,
        bctrl,
        None,
        max_steps_cap,
        logs_opts,
        inlist_opts,
        extras,
    )
}

/// Executes a coupled binary run directly from a resolved [`BinaryConfigBundle`]
/// using the identical inner loop as [`run_binary_case_with_logs_and_record`],
/// prepending static load provenance logs onto `bin.controls`, `bin.donor`,
/// and (when present) the accretor star (`#1827`).
///
/// # Errors
/// Propagates component initialization or coupled evolution errors.
pub fn run_binary_case_from_config_with_logs_and_record(
    bundle: &BinaryConfigBundle,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, Vec<(String, ControlWriteLog)>), StarError> {
    let case_dir = bundle.star1.bundle.case_dir.as_path();
    run_binary_case_inner(
        case_dir,
        bundle.controls.get().clone(),
        Some(bundle),
        max_steps_cap,
        logs_opts,
        InlistLoadOptions::default(),
        extras,
    )
}

fn prepend_star_stage_load_logs(
    star: &mut StarModel,
    stage: &spyres_star::inlist::config_intake::StarConfigStage,
) {
    star.job.prepend_load_log(stage.job.write_log());
    star.controls.prepend_load_log(stage.controls.write_log());
    star.eos_config
        .prepend_load_log(stage.eos_config.write_log());
    star.kap_config
        .prepend_load_log(stage.kap_config.write_log());
}

fn run_binary_case_inner(
    case_dir: &Path,
    bctrl: BinaryInlistControls,
    config_bundle: Option<&BinaryConfigBundle>,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, Vec<(String, ControlWriteLog)>), StarError> {
    extras.set_staged_case_dir(case_dir);
    // One `./binary` process: one rates state for both stars (#1656).
    let rates_run =
        spyres_star::micro::rates_run::RatesRunScope::enter_from_env()?;
    let t0 = Instant::now();
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let have_star_2 = bctrl.evolve_both_stars && !bctrl.model_twins_requested();
    let terminal_target = |idx: usize| {
        logs_opts.output_root.map(|root| TerminalOutputTarget {
            root: root.to_path_buf(),
            star_id: have_star_2.then_some(idx),
        })
    };
    let mut donor = match config_bundle {
        Some(cfg) => init_binary_star_component_from_bundle(
            &cfg.star1.bundle,
            bctrl.m1_msun,
        )?,
        None => init_binary_star_component(
            case_dir,
            &bctrl.inlist_names[0],
            bctrl.m1_msun,
            inlist_opts,
        )?,
    };
    donor.aux.step_hist.terminal_output = terminal_target(1);
    let mut bin = if have_star_2 {
        rates_run.begin_star();
        let mut accretor = spyres_star::io::stepdump::with_star_id(2, || {
            match config_bundle {
                Some(cfg) => {
                    let s2 = cfg.star2.as_ref().ok_or_else(|| {
                            StarError::InvalidInput(String::from(
                                "binary config missing [binary.star2] while have_star_2 is true",
                            ))
                        })?;
                    init_binary_star_component_from_bundle(
                        &s2.bundle,
                        bctrl.m2_msun,
                    )
                }
                None => init_binary_star_component(
                    case_dir,
                    &bctrl.inlist_names[1],
                    bctrl.m2_msun,
                    inlist_opts,
                ),
            }
        })?;
        accretor.aux.step_hist.terminal_output = terminal_target(2);
        check_colliding_save_models(&case_name, &donor, Some(&accretor))?;
        BinarySystem::from_controls_two_stars_before_startup(
            donor,
            accretor,
            bctrl.clone(),
        )?
    } else {
        BinarySystem::from_controls_point_mass_before_startup(donor, bctrl)?
    };
    let finish_old = BinaryStepValues::default();
    let (report, _, _, _, _) = run_binary_evolve_session(
        case_dir,
        &case_name,
        &mut bin,
        finish_old,
        None,
        false,
        None,
        0,
        max_steps_cap,
        logs_opts,
        extras,
        t0,
    )?;
    if let Some(cfg) = config_bundle {
        bin.controls.prepend_load_log(cfg.controls.write_log());
        prepend_star_stage_load_logs(&mut bin.donor, &cfg.star1);
        if let (BinaryCompanion::Star(ref mut s2), Some(ref star2_stage)) =
            (&mut bin.companion, &cfg.star2)
        {
            prepend_star_stage_load_logs(s2, star2_stage);
        }
    }
    let logs = collect_binary_provenance_logs(&bin);
    Ok((report, logs))
}

fn check_colliding_save_models(
    case_name: &str,
    s1: &StarModel,
    s2: Option<&StarModel>,
) -> Result<(), StarError> {
    let Some(s2) = s2 else {
        return Ok(());
    };
    if s1.job.save_model_when_terminate && s2.job.save_model_when_terminate {
        let f1 = s1.job.save_model_filename.trim();
        let f2 = s2.job.save_model_filename.trim();
        if !f1.is_empty() && f1 == f2 {
            return Err(StarError::InvalidInput(format!(
                "[{case_name}] both stars set save_model_when_terminate with colliding save_model_filename '{f1}'"
            )));
        }
    }
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn copy_if_different(src: &Path, dst: &Path) -> Result<(), StarError> {
    if same_path(src, dst) {
        return Ok(());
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

fn stage_and_load_binary_star_photo(
    case_dir: &Path,
    photo_dir: &Path,
    star_idx: usize,
    photo_stem: &str,
    inlist_name: &str,
    mass_msun: f64,
    photo_digits: usize,
    inlist_opts: InlistLoadOptions,
    terminal_target: Option<TerminalOutputTarget>,
) -> Result<StarModel, StarError> {
    let photo_leaf = format!("{star_idx}_{photo_stem}");
    let src = photo_dir.join(&photo_leaf);
    if !src.is_file() {
        return Err(StarError::IoError(format!(
            "missing binary star photo {}",
            src.display()
        )));
    }
    let mut bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        inlist_name,
        inlist_opts,
    )?;
    let dst_dir = case_dir.join(bundle.controls.output.photo_directory.trim());
    fs::create_dir_all(&dst_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create staged star photo dir {}: {e}",
            dst_dir.display()
        ))
    })?;
    let dst = dst_dir.join(&photo_leaf);
    copy_if_different(&src, &dst)?;
    bundle.controls.initial_mass = mass_msun;
    let mut star_extras = DefaultStarExtras;
    let mut star = if star_idx == 2 {
        spyres_star::io::stepdump::with_star_id(2, || {
            init_model_from_restart_photo(
                &bundle,
                &photo_leaf,
                &mut star_extras,
            )
        })?
    } else {
        init_model_from_restart_photo(&bundle, &photo_leaf, &mut star_extras)?
    };
    star.aux.step_hist.terminal_output = terminal_target;
    apply_binary_controls_to_star(&mut star, photo_digits);
    Ok(star)
}

fn stage_and_load_binary_star_photo_from_bundle(
    case_dir: &Path,
    photo_dir: &Path,
    star_idx: usize,
    photo_stem: &str,
    star_stage: &spyres_star::inlist::config_intake::StarConfigStage,
    mass_msun: f64,
    photo_digits: usize,
    terminal_target: Option<TerminalOutputTarget>,
) -> Result<StarModel, StarError> {
    let photo_leaf = format!("{star_idx}_{photo_stem}");
    let src = photo_dir.join(&photo_leaf);
    if !src.is_file() {
        return Err(StarError::IoError(format!(
            "missing binary star photo {}",
            src.display()
        )));
    }
    let mut bundle = star_stage.bundle.clone();
    let dst_dir = case_dir.join(bundle.controls.output.photo_directory.trim());
    fs::create_dir_all(&dst_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create staged star photo dir {}: {e}",
            dst_dir.display()
        ))
    })?;
    let dst = dst_dir.join(&photo_leaf);
    copy_if_different(&src, &dst)?;
    bundle.controls.initial_mass = mass_msun;
    let mut star_extras = DefaultStarExtras;
    let mut star = if star_idx == 2 {
        spyres_star::io::stepdump::with_star_id(2, || {
            init_model_from_restart_photo(
                &bundle,
                &photo_leaf,
                &mut star_extras,
            )
        })?
    } else {
        init_model_from_restart_photo(&bundle, &photo_leaf, &mut star_extras)?
    };
    star.aux.step_hist.terminal_output = terminal_target;
    apply_binary_controls_to_star(&mut star, photo_digits);
    Ok(star)
}

/// Restarts a coupled binary run directly from a resolved [`BinaryConfigBundle`]
/// and a MESA `b_<photo>` checkpoint file (`binary/work/re:1-31`,
/// `binary/private/run_binary_support.f90:114-126`), appending to existing
/// `binary_history.data` and component `LOGS*/` files when present.
///
/// # Errors
/// Propagates photo validation/staging errors, non-default `BinaryXtra`
/// guard failures, missing `[binary.star2]` when `have_star_2` is set, or
/// coupled evolution errors.
pub fn run_binary_case_from_config_photo_restart_with_logs_and_record(
    bundle: &BinaryConfigBundle,
    photo_path: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
) -> Result<(BinaryCaseRunReport, Vec<(String, ControlWriteLog)>), StarError> {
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

    let case_dir = bundle.star1.bundle.case_dir.as_path();
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    extras.set_staged_case_dir(case_dir);
    let rates_run =
        spyres_star::micro::rates_run::RatesRunScope::enter_from_env()?;
    let t0 = Instant::now();
    let case_name = case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let bctrl = bundle.controls.get().clone();
    let b_dst_dir = case_dir.join(bctrl.photo_directory.trim());
    fs::create_dir_all(&b_dst_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed to create staged binary photo dir {}: {e}",
            b_dst_dir.display()
        ))
    })?;
    copy_if_different(photo_path, &b_dst_dir.join(fname))?;

    let terminal_target = |idx: usize| {
        logs_opts.output_root.map(|root| TerminalOutputTarget {
            root: root.to_path_buf(),
            star_id: bctrl.evolve_both_stars.then_some(idx),
        })
    };
    let s1 = if loaded.photo.have_star[0] {
        Some(Box::new(stage_and_load_binary_star_photo_from_bundle(
            case_dir,
            photo_dir,
            1,
            photo_stem,
            &bundle.star1,
            bctrl.m1_msun,
            bctrl.photo_digits,
            terminal_target(1),
        )?))
    } else {
        None
    };
    let s2 = if loaded.photo.have_star[1] {
        let star2_stage = bundle.star2.as_ref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "binary config missing [binary.star2] while photo has have_star_2 = true",
            ))
        })?;
        rates_run.begin_star();
        Some(Box::new(stage_and_load_binary_star_photo_from_bundle(
            case_dir,
            photo_dir,
            2,
            photo_stem,
            star2_stage,
            bctrl.m2_msun,
            bctrl.photo_digits,
            terminal_target(2),
        )?))
    } else {
        None
    };
    if let (Some(ref st1), Some(ref st2)) = (&s1, &s2) {
        check_colliding_save_models(&case_name, st1, Some(st2))?;
    }

    let (mut bin, finish_old) =
        BinarySystem::from_mesa_binary_photo_with_extras(
            &loaded,
            (s1, s2),
            bctrl,
            extras,
        )?;
    let photo_model_number = bin.model_number;
    bin.xtra_old = loaded.old_xtra.clone();
    let (report, _, _, _, _) = run_binary_evolve_session(
        case_dir,
        &case_name,
        &mut bin,
        finish_old,
        Some(&loaded.photo_history),
        true,
        None,
        photo_model_number,
        max_steps_cap,
        logs_opts,
        extras,
        t0,
    )?;
    bin.controls.prepend_load_log(bundle.controls.write_log());
    prepend_star_stage_load_logs(&mut bin.donor, &bundle.star1);
    if let (BinaryCompanion::Star(ref mut s2), Some(ref star2_stage)) =
        (&mut bin.companion, &bundle.star2)
    {
        prepend_star_stage_load_logs(s2, star2_stage);
    }
    let logs = collect_binary_provenance_logs(&bin);
    Ok((report, logs))
}

/// Canonical coupled binary photo-restart entry point operating on an
/// already-staged `case_dir` without test-suite staging or cold-net guards
/// (`#1841`).
///
/// # Errors
/// Propagates component photo staging, collision checks, restoration, or
/// evolution errors.
#[allow(clippy::too_many_arguments)]
pub fn run_binary_photo_restart_case(
    case_dir: &Path,
    case_name: &str,
    photo_dir: &Path,
    photo_stem: &str,
    loaded: &LoadedMesaBinaryPhoto,
    bctrl: BinaryInlistControls,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    final_model: Option<&str>,
    extras: &mut dyn BinaryExtras,
    t0: Instant,
) -> Result<BinaryPhotoRestartReport, StarError> {
    let _net_dir_guard =
        spyres_star::micro::micro::NetSearchDirGuard::new(case_dir);
    extras.set_staged_case_dir(case_dir);
    let rates_run =
        spyres_star::micro::rates_run::RatesRunScope::enter_from_env()?;

    let terminal_target = |idx: usize| {
        logs_opts.output_root.map(|root| TerminalOutputTarget {
            root: root.to_path_buf(),
            star_id: bctrl.evolve_both_stars.then_some(idx),
        })
    };
    let s1 = if loaded.photo.have_star[0] {
        Some(Box::new(stage_and_load_binary_star_photo(
            case_dir,
            photo_dir,
            1,
            photo_stem,
            &bctrl.inlist_names[0],
            bctrl.m1_msun,
            bctrl.photo_digits,
            inlist_opts,
            terminal_target(1),
        )?))
    } else {
        None
    };
    let s2 = if loaded.photo.have_star[1] {
        rates_run.begin_star();
        Some(Box::new(stage_and_load_binary_star_photo(
            case_dir,
            photo_dir,
            2,
            photo_stem,
            &bctrl.inlist_names[1],
            bctrl.m2_msun,
            bctrl.photo_digits,
            inlist_opts,
            terminal_target(2),
        )?))
    } else {
        None
    };
    if let (Some(ref st1), Some(ref st2)) = (&s1, &s2) {
        check_colliding_save_models(case_name, st1, Some(st2))?;
    }

    let (mut bin, finish_old) =
        BinarySystem::from_mesa_binary_photo_with_extras(
            loaded,
            (s1, s2),
            bctrl,
            extras,
        )?;
    let photo_model_number = bin.model_number;
    let star1_photo_model_number = bin.star_ref(1).map(|s| s.model_number);
    let star2_photo_model_number = bin.star_ref(2).map(|s| s.model_number);
    bin.xtra_old = loaded.old_xtra.clone();
    let target_final_model = match final_model.map(str::trim) {
        Some("") | None => Some("final.mod"),
        Some("skip") => None,
        Some(name) => Some(name),
    };

    let (
        report,
        saved_model_path,
        history_path,
        star1_history_path,
        star2_history_path,
    ) = run_binary_evolve_session(
        case_dir,
        case_name,
        &mut bin,
        finish_old,
        Some(&loaded.photo_history),
        true,
        target_final_model,
        photo_model_number,
        max_steps_cap,
        logs_opts,
        extras,
        t0,
    )?;
    Ok(BinaryPhotoRestartReport {
        report,
        photo_model_number,
        star1_photo_model_number,
        star2_photo_model_number,
        saved_model_path,
        history_path,
        star1_history_path,
        star2_history_path,
    })
}

/// Computes `min(s1% dt_next, s2% dt_next)` capped by `b% max_timestep`
/// (`binary/private/binary_timestep.f90:40-62`), without inventing a `> 0`
/// guard that upstream does not have.
pub(crate) fn cap_binary_dt_next_with_max_timestep(bin: &BinarySystem) -> f64 {
    let mut dt_min = 1.0e99_f64;
    for i in 1..=2 {
        if let Some(s) = bin.star_ref(i) {
            if s.dt_next < dt_min {
                dt_min = s.dt_next;
            }
        }
    }
    if bin.max_timestep_sec <= dt_min {
        dt_min = bin.max_timestep_sec;
    }
    dt_min
}

type BinarySessionResult = Result<
    (
        BinaryCaseRunReport,
        Option<PathBuf>,
        Option<PathBuf>,
        Option<PathBuf>,
        Option<PathBuf>,
    ),
    StarError,
>;

fn clear_stale_binary_final_model(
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

#[allow(clippy::too_many_arguments)]
fn run_binary_evolve_session(
    case_dir: &Path,
    case_name: &str,
    bin: &mut BinarySystem,
    mut finish_old: BinaryStepValues,
    photo_history: Option<&BinaryPhotoHistory>,
    doing_restart: bool,
    target_final_model: Option<&str>,
    start_model_number: usize,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    extras: &mut dyn BinaryExtras,
    t0: Instant,
) -> BinarySessionResult {
    // `run_binary_support.f90:345-355`: `extras_binary_startup`, then
    // `do_binary_job_controls_after`, then `ce_init` on restart if active.
    if let Some(handle) = extras.other_tides_handle() {
        bin.other_tides = handle;
    }
    match extras.startup(bin, doing_restart) {
        BinaryExtrasAction::KeepGoing
        | BinaryExtrasAction::Redo
        | BinaryExtrasAction::Retry => {}
        BinaryExtrasAction::Terminate(reason) => {
            bin.last_termination_reason = Some(reason);
        }
        BinaryExtrasAction::Error(msg) => {
            return Err(StarError::InvalidInput(format!(
                "[{case_name} startup] {msg}"
            )));
        }
    }
    bin.apply_binary_job_controls_after(doing_restart)?;
    if doing_restart {
        if bin.ce_flag && bin.ce.ce_init {
            bin.run_ce_init(true, extras)?;
        }
    } else {
        // `do_binary_job_controls_after` ends with `binary_finish_step`, which
        // sets the `_old` values a photo writes (`run_binary_support.f90:
        // 995-1005`).
        bin.xtra_old = extras.binary_xtra();
        finish_old = bin.binary_step_values(bin.xtra_old.clone())?;
    }

    // `get1_hist_value` searches the binary history columns for a trace name
    // that is not a star history column (`star/private/history.f90:
    // 3315-3333`); the summary is written only with a run directory.
    if logs_opts.output_root.is_some()
        && (1..=2).any(|i| {
            bin.star_ref(i).is_some_and(
                spyres_star::io::terminal::trace_history_needs_get1,
            )
        })
    {
        bin.history_column_specs =
            Some(resolve_binary_history_columns(bin, Some(case_dir))?);
    }
    let mut logs_writer = if logs_opts.output_root.is_some()
        || logs_opts.explicit_binary_history_file.is_some()
    {
        let root = logs_opts
            .output_root
            .or_else(|| {
                logs_opts
                    .explicit_binary_history_file
                    .and_then(Path::parent)
                    .filter(|p| !p.as_os_str().is_empty())
            })
            .unwrap_or_else(|| Path::new("."));
        Some(if let Some(ph) = photo_history {
            BinaryLogsWriter::for_restart(
                bin,
                case_dir,
                root,
                logs_opts.explicit_binary_history_file,
                logs_opts.history_interval_override,
                logs_opts.write_star_logs,
                ph.clone(),
            )?
        } else {
            BinaryLogsWriter::for_run(
                bin,
                case_dir,
                root,
                logs_opts.explicit_binary_history_file,
                logs_opts.history_interval_override,
                logs_opts.write_star_logs,
            )?
        })
    } else {
        None
    };
    let history_path = logs_writer
        .as_ref()
        .map(|lw| lw.binary_history_path().to_path_buf());
    let star1_history_path = logs_writer
        .as_ref()
        .and_then(|lw| lw.star_history_path(1).map(Path::to_path_buf));
    let star2_history_path = logs_writer
        .as_ref()
        .and_then(|lw| lw.star_history_path(2).map(Path::to_path_buf));

    if doing_restart {
        clear_stale_binary_final_model(
            case_dir,
            logs_opts.output_root,
            target_final_model,
        )?;
    }

    // `run_binary_support.f90:303-310`: `start_new_run_for_pgbinary`.
    let mut pgbinary = match logs_opts.output_root {
        Some(root) => Some(PgbinaryData::start_new_run(
            &root.join(bin.controls.photo_directory.trim()),
        )?),
        None => None,
    };

    let step_limit = start_model_number
        .saturating_add(max_steps_cap.unwrap_or(100_000).max(1));

    let mut dt_next = cap_binary_dt_next_with_max_timestep(bin);
    if !dt_next.is_finite() || dt_next <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "[{case_name}] non-positive initial binary dt_next ({dt_next})"
        )));
    }

    let mut term_code = String::from("MaxStepsCap");
    if let Some(ref startup_reason) = bin.last_termination_reason {
        term_code.clone_from(startup_reason);
    }
    let mut start_step_exited = false;
    while bin.last_termination_reason.is_none() && bin.model_number < step_limit
    {
        let step_num = bin.model_number + 1;
        // `before_step_loop` for each star (`binary/private/run_binary_support.f90:365-382`).
        if before_step_loop_for_stars(bin, case_dir)? {
            // `set_star_timesteps` (`binary/private/binary_timestep.f90:33-62`)
            // takes the stars' `dt_next` after `extend_net` divided it by 5.
            dt_next = cap_binary_dt_next_with_max_timestep(bin);
        }
        // Capture each star's pre-step `doing_first_model_of_run` before
        // `try_step_with_extras` clears it (`star/private/evolve.f90:2366`,
        // `run_binary_support.f90:691-752`), preserving star 1/2 slots even if
        // `donor` and `companion` swap mid-step.
        let star_is_first = [
            bin.star_ref(1).is_some_and(|s| s.doing_first_model_of_run),
            bin.star_ref(2).is_some_and(|s| s.doing_first_model_of_run),
        ];
        let suggested_dt =
            match bin.try_step_with_extras_outcome(dt_next, extras).map_err(
                |e| contextualize_binary_step_error(case_name, step_num, e),
            )? {
                crate::step::driver::BinaryStepOutcome::Completed {
                    next_dt,
                    ..
                } => next_dt,
                crate::step::driver::BinaryStepOutcome::StartStepExit {
                    ..
                } => {
                    // `run_binary_support.f90:401`: `if (result /= keep_going) exit evolve_loop`
                    // jumps straight to end-of-run `do_saves_for_binary`,
                    // `binary_after_evolve`, `extras_binary_after_evolve`, and
                    // `after_evolve_loop` (:785-819), skipping finish_step,
                    // history/terminal writes, `after_step_loop`, and per-star
                    // `terminate_normal_evolve_loop` saves.
                    start_step_exited = true;
                    if let Some(ref reason) = bin.last_termination_reason {
                        term_code.clone_from(reason);
                    } else {
                        term_code.clear();
                    }
                    break;
                }
            };
        dt_next = suggested_dt;
        after_step_loop_for_stars(bin);
        let has_term = bin.last_termination_reason.is_some();
        // `run_binary_support.f90:654-657`: `binary_finish_step` runs after
        // `extras_binary_finish_step` on a `keep_going` step, before the
        // history write lets the extras change `b% xtra` again.
        if !has_term {
            finish_old = bin.binary_step_values(bin.xtra_old.clone())?;
        }
        let is_terminating = has_term || bin.model_number >= step_limit;
        if let Some(ref mut lw) = logs_writer {
            let (bin_due, star_due) =
                lw.extra_history_due_flags(bin, star_is_first, is_terminating);
            let need_extra_bin = bin_due
                || (bin.controls.append_to_star_history
                    && (star_due[0] || star_due[1]));
            let extra_bin_cols = if need_extra_bin {
                extras.extra_binary_history_columns(bin)
            } else {
                Vec::new()
            };
            let extra_star_cols = [
                if star_due[0] {
                    extras.extra_star_history_columns(bin, 1)
                } else {
                    Vec::new()
                },
                if star_due[1] {
                    extras.extra_star_history_columns(bin, 2)
                } else {
                    Vec::new()
                },
            ];
            // `binary/private/binary_history.f90:262-289`: the header items
            // are asked for when the header is written.
            if bin_due && lw.binary_history_header_pending() {
                lw.set_extra_binary_history_header_items(
                    extras.extra_binary_history_header_items(bin),
                );
            }
            lw.record_step_with_extra(
                bin,
                star_is_first,
                is_terminating,
                &extra_bin_cols,
                &extra_star_cols,
            )?;
            // `run_binary_support.f90:718-722`: on a `keep_going` step with
            // `pgbinary_flag`, `update_pgbinary_plots` appends the step's
            // binary history values to `pgbinary.dat`. The values computed
            // for the history this step are reused (`pgbinary_full.f90:
            // 1048-1052`); otherwise they are evaluated, extras included.
            if let (true, None, Some(pg)) = (
                bin.controls.pgbinary_flag,
                bin.last_termination_reason.as_ref(),
                pgbinary.as_mut(),
            ) {
                let known = lw.binary_history_values_evaluated();
                let extra = if need_extra_bin {
                    extra_bin_cols
                } else {
                    extras.extra_binary_history_columns(bin)
                };
                let vals = lw.binary_history_values(bin, &extra)?;
                pg.update(
                    bin.model_number,
                    bin.binary_age_yr,
                    known.then_some(vals.len()),
                    &vals,
                )?;
            }
        }
        // `run_binary_support.f90:754-765`: `do_saves` for each star on a
        // `keep_going` step before periodic binary photos.
        if bin.last_termination_reason.is_none()
            && (1..=2).any(|i| bin.star_ref(i).is_some_and(star_has_save_due))
        {
            let save_root =
                ensure_star_save_root(case_dir, logs_opts.output_root)?;
            let ctx = star_photo_contexts(logs_writer.as_ref())?;
            for i in 1..=2 {
                let Some(s) = bin.star_mut(i) else {
                    continue;
                };
                if star_has_save_due(s) {
                    let _ = do_star_saves(s, case_dir, save_root, &ctx[i - 1])?;
                }
            }
        }
        // `run_binary_support.f90:776-779`: save periodic binary + star photos.
        if let Some(out_root) = logs_opts.output_root {
            if let Ok(p_int) = usize::try_from(bin.controls.photo_interval) {
                if p_int > 0 && bin.model_number.is_multiple_of(p_int) {
                    let ctx = star_photo_contexts(logs_writer.as_ref())?;
                    let b_photo = binary_photo_now(
                        bin,
                        &*extras,
                        logs_writer.as_ref(),
                        &finish_old,
                    )?;
                    let _ = crate::system::photos::do_saves_for_binary(
                        bin,
                        out_root,
                        Path::new(&bin.controls.photo_directory),
                        bin.controls.photo_digits,
                        &b_photo,
                        [&ctx[0], &ctx[1]],
                    )?;
                }
            }
        }
        if let Some(ref reason) = bin.last_termination_reason {
            term_code.clone_from(reason);
            break;
        }
    }
    // `run_binary_support.f90:731-752`: on a terminate result each active
    // non-point-mass star with `result_reason_normal` runs
    // `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:789-794,
    // 823, 1260-1298`), mutating `save_photo_number`, `save_model_number`, and
    // `save_pulse_data_for_model_number` before `do_saves` writes matching
    // outputs relative to `output_root` (or `case_dir` when `None`).
    let mut star1_saved_path: Option<PathBuf> = None;
    if !start_step_exited && bin.last_termination_reason.is_some() {
        let photo_ctx = star_photo_contexts(logs_writer.as_ref())?;
        let mut save_root: Option<&Path> = None;
        for i in 1..=2 {
            let Some(s) = bin.star_mut(i) else {
                continue;
            };
            if s.aux.step_hist.result_reason != ResultReason::Normal {
                continue;
            }
            let term_str_ok = termination_code_string_okay_opt(
                &s.job.required_termination_code_string,
                s.aux.step_hist.termination_code.as_deref(),
            );
            let mn = s.model_number;
            let mn_isize = isize::try_from(mn).map_err(|_| {
                StarError::InvalidInput(format!(
                    "star {i} model_number {mn} overflows isize"
                ))
            })?;
            let mn_i64 = i64::try_from(mn).map_err(|_| {
                StarError::InvalidInput(format!(
                    "star {i} model_number {mn} overflows i64"
                ))
            })?;
            let save_photo = s.job.save_photo_when_terminate && term_str_ok;
            let save_model = s.job.save_model_when_terminate && term_str_ok;
            let save_pulse = s.job.save_pulse_data_when_terminate;
            if save_photo || save_model || save_pulse {
                s.with_internal_job_diff(
                    "binary_session:set_terminal_save_numbers",
                    "star/job/run_star_support.f90:840-870",
                    |j| {
                        if save_photo {
                            j.save_photo_number = mn_isize;
                        }
                        if save_model {
                            j.save_model_number = mn_isize;
                        }
                        if save_pulse {
                            j.save_pulse_data_for_model_number = mn_i64;
                        }
                    },
                );
            }
            if star_has_save_due(s) {
                let root = if let Some(root) = save_root {
                    root
                } else {
                    let resolved =
                        ensure_star_save_root(case_dir, logs_opts.output_root)?;
                    save_root = Some(resolved);
                    resolved
                };
                let saved =
                    do_star_saves(s, case_dir, root, &photo_ctx[i - 1])?;
                if i == 1 && saved.is_some() {
                    star1_saved_path = saved;
                }
            }
        }
    }
    let saved_model_path = if doing_restart {
        if bin.last_termination_reason.is_some() && term_code != "MaxStepsCap" {
            if let (Some(target_name), Some(out_root)) =
                (target_final_model, logs_opts.output_root)
            {
                let final_dest = out_root.join(target_name);
                if final_dest.is_file() {
                    Some(final_dest)
                } else {
                    let case_src = case_dir.join(target_name);
                    if case_src.is_file() {
                        fs::copy(&case_src, &final_dest).map_err(|e| {
                            StarError::IoError(format!(
                                "failed copying final binary model {} -> {}: {e}",
                                case_src.display(),
                                final_dest.display()
                            ))
                        })?;
                        Some(final_dest)
                    } else {
                        return Err(StarError::IoError(format!(
                            "restarted binary run did not write final_model {} \
                             (star/test_suite/each_test_run:166, 190)",
                            final_dest.display()
                        )));
                    }
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        star1_saved_path
    };
    // `run_binary_support.f90:785-787`: save photos at end of run.
    if let Some(out_root) = logs_opts.output_root {
        let ctx = star_photo_contexts(logs_writer.as_ref())?;
        let b_photo =
            binary_photo_now(bin, &*extras, logs_writer.as_ref(), &finish_old)?;
        let _ = crate::system::photos::do_saves_for_binary(
            bin,
            out_root,
            Path::new(&bin.controls.photo_directory),
            bin.controls.photo_digits,
            &b_photo,
            [&ctx[0], &ctx[1]],
        )?;
    }
    extras.after_evolve(bin)?;
    // `after_evolve_loop` for each star (`binary/private/
    // run_binary_support.f90:805-819`, `star/job/run_star_support.f90:883-897`).
    for idx in 1..=2_usize {
        let binary = bin.binary_history_values_for_get1(idx)?;
        if let Some(star) = bin.star_mut(idx) {
            spyres_star::io::terminal::after_evolve_terminal_output(
                star,
                &HistoryValueSources {
                    extras: &DefaultStarExtras,
                    binary,
                },
            )?;
        }
        // `after_evolve_loop(id, .true., ierr)` frees the star after its
        // summary (`star/job/run_star_support.f90:904-907`), so the next
        // star's final summary sees one allocated star and prints no id
        // (`star/private/do_one_utils.f90:310-314`).
        for other in (idx + 1)..=2 {
            if let Some(star) = bin.star_mut(other) {
                if let Some(t) = star.aux.step_hist.terminal_output.as_mut() {
                    t.star_id = None;
                }
            }
        }
    }

    let [m1_final_g, m2_final_g] = bin.star_masses_g();
    let m1_msun = m1_final_g / MSUN;
    let m2_msun = m2_final_g / MSUN;
    let passed = term_code != "MaxStepsCap" && !term_code.is_empty();
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let steps_taken = bin.model_number.saturating_sub(start_model_number);

    let accretor_retries = match &bin.companion {
        BinaryCompanion::PointMass { .. } => 0,
        BinaryCompanion::Star(s2) => s2.num_retries,
    };
    let report = BinaryCaseRunReport {
        case_name: case_name.to_owned(),
        passed,
        termination_code: term_code,
        total_steps: steps_taken,
        final_m1_msun: m1_msun,
        final_m2_msun: m2_msun,
        final_separation_rsun: bin.separation / RSUN,
        final_period_days: bin.period / SECDAY,
        final_abs_mdot_msun_yr: bin.mtransfer_rate.abs() * SECYER / MSUN,
        wall_time_ms: wall_ms,
        binary_retries: bin.counters.num_retries,
        implicit_trials: bin.counters.num_implicit_trials,
        dt_cuts: bin.counters.num_dt_cuts,
        hard_limit_retries: bin.counters.num_hard_limit_retries,
        donor_retries: bin.donor.num_retries,
        accretor_retries,
    };
    Ok((
        report,
        saved_model_path,
        history_path,
        star1_history_path,
        star2_history_path,
    ))
}

#[cfg(test)]
#[path = "../unit_tests/inline/step_e2e.rs"]
mod tests;

/// Returns whether `do_saves` (`star/job/run_star_support.f90:1260-1298`) has
/// any model, photo, pulsation data, or profile save due at `s.model_number`.
fn star_has_save_due(s: &StarModel) -> bool {
    let mn = s.model_number;
    usize::try_from(s.job.save_model_number).is_ok_and(|n| n == mn)
        || usize::try_from(s.job.save_photo_number).is_ok_and(|n| n == mn)
        || usize::try_from(s.job.save_pulse_data_for_model_number)
            .is_ok_and(|n| n == mn)
        || usize::try_from(s.job.profile_model_number).is_ok_and(|n| n == mn)
}

/// Resolves the star `do_saves` output root (`output_root` if supplied,
/// creating that root directory only; otherwise `case_dir` without creating
/// subdirs).
fn ensure_star_save_root<'a>(
    case_dir: &'a Path,
    output_root: Option<&'a Path>,
) -> Result<&'a Path, StarError> {
    let Some(out_root) = output_root else {
        return Ok(case_dir);
    };
    fs::create_dir_all(out_root).map_err(|e| {
        StarError::IoError(format!(
            "failed creating output root {}: {e}",
            out_root.display()
        ))
    })?;
    Ok(out_root)
}

/// Executes `do_saves` (`star/job/run_star_support.f90:1260-1298`) for one
/// binary component star under `save_root`, returning the written `.mod` path
/// when `save_model_number` matched.
fn do_star_saves(
    s: &mut StarModel,
    case_dir: &Path,
    save_root: &Path,
    photo_ctx: &spyres_star::io::photo_mesa_build::MesaPhotoContext,
) -> Result<Option<PathBuf>, StarError> {
    let mn = s.model_number;
    let is_mn_isize = |n: isize| usize::try_from(n).is_ok_and(|n| n == mn);
    let is_mn_i64 = |n: i64| usize::try_from(n).is_ok_and(|n| n == mn);

    let mut saved_mod_path = None;
    let mod_fname = s.job.save_model_filename.trim_end();
    if is_mn_isize(s.job.save_model_number) && !mod_fname.is_empty() {
        let out_p = save_root.join(mod_fname);
        spyres_star::state::star_lib::star_write_model(s, &out_p)?;
        println!(" model saved to {mod_fname}");
        saved_mod_path = Some(out_p);
    }

    if is_mn_isize(s.job.save_photo_number) {
        let photo_fname = s.job.save_photo_filename.trim_end();
        let mut ctx = photo_ctx.clone();
        ctx.ixtra = s.aux.step_hist.ixtra.to_vec();
        ctx.xtra = s.aux.step_hist.xtra.to_vec();
        ctx.lxtra = s.aux.step_hist.lxtra.to_vec();
        if photo_fname.is_empty() {
            spyres_star::state::star_lib_io::star_write_photo(
                s,
                save_root,
                photo_fname,
                &ctx,
            )?;
        } else {
            let out_p = save_root.join(photo_fname);
            let bytes =
                spyres_star::io::photo_mesa_build::mesa_star_photo_bytes(
                    s,
                    &ctx,
                    photo_fname,
                )?;
            fs::write(&out_p, bytes).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write photo {}: {e}",
                    out_p.display()
                ))
            })?;
            println!(" photo saved to {photo_fname}");
        }
    }

    if is_mn_i64(s.job.save_pulse_data_for_model_number) {
        let pulse_fname = s.job.save_pulse_data_filename.trim_end();
        let trimmed = pulse_fname.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("undefined") {
            return Err(StarError::InvalidInput(String::from(
                "save_pulse_data_filename must be set to a valid filename \
                 when saving pulsation data",
            )));
        }
        let out_p = save_root.join(trimmed);
        spyres_star::pulse::pulse::export_pulse_data(
            s,
            &s.job.pulse_data_format,
            &out_p,
            s.controls.add_center_point_to_pulse_data,
            s.controls.output.keep_surface_point_for_pulse_data,
            s.controls.add_atmosphere_to_pulse_data,
        )
        .map_err(|e| {
            StarError::IoError(format!(
                "failed to write pulsation data {}: {e}",
                out_p.display()
            ))
        })?;
        println!(" pulsation data saved to {pulse_fname}");
    }

    if is_mn_i64(s.job.profile_model_number) {
        println!("save profile for model number{mn:>7}");
        s.aux.step_hist.save_profiles_model_priority = 3;
        if s.controls.output.write_profiles_flag {
            let log_dir =
                save_root.join(s.controls.output.log_directory.trim());
            let specs =
                spyres_star::resolve_star_profile_columns(s, Some(case_dir))?;
            let step_ctx = spyres_star::StepReportContext::compute_checked(s)?;
            let mut prof_idx = spyres_star::ProfilesIndex::default();
            let _ = spyres_star::state::star_lib_io::save_profile(
                &mut prof_idx,
                s,
                3,
                &specs,
                &step_ctx,
                &log_dir,
                &[],
                &[],
                &spyres_star::io::profile::ProfileEvalExtras::default(),
            )?;
        }
    }

    Ok(saved_mod_path)
}

/// Each star's photo words from the run's LOGS writers, for
/// `do_saves_for_binary` (`binary/private/binary_photos.f90:52-61`).
fn star_photo_contexts(
    lw: Option<&BinaryLogsWriter>,
) -> Result<[spyres_star::io::photo_mesa_build::MesaPhotoContext; 2], StarError>
{
    let Some(lw) = lw else {
        return Ok(Default::default());
    };
    Ok([lw.star_photo_context(1)?, lw.star_photo_context(2)?])
}

/// The binary photo `binary_photo_write` would write now
/// (`binary/private/binary_photos.f90:72-161`): the current values paired
/// with `finish_old`, those of the last `binary_finish_step`, and the history
/// words of the run's binary LOGS writer.
fn binary_photo_now(
    bin: &BinarySystem,
    extras: &dyn BinaryExtras,
    lw: Option<&BinaryLogsWriter>,
    finish_old: &crate::system::photo_mesa_build::BinaryStepValues,
) -> Result<crate::system::photo_mesa::MesaBinaryPhoto, StarError> {
    let hist = lw.map_or_default(|w| w.photo_history().clone());
    let cur = bin.binary_step_values(extras.binary_xtra())?;
    bin.mesa_binary_photo_with_extras(&cur, finish_old, &hist, extras)
}
