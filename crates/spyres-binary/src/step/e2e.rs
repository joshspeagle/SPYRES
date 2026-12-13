// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled binary evolution case runner for `SPYRES` (`#148`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use spyres_const::{MSUN, RSUN, SECDAY, SECYER};
use spyres_star::io::terminal::HistoryValueSources;
use spyres_star::state::aux_hooks::TerminalOutputTarget;
use spyres_star::inlist::runner::termination_code_string_okay_opt;
use spyres_star::{
    init_model_from_zams_seed, init_or_update_model_from_bundle,
    load_zams_model_from_catalog, DefaultStarExtras, InlistBundle,
    InlistLoadOptions, StarError, StarModel, ZamsCatalog,
};

use crate::history::columns::resolve_binary_history_columns;
use crate::history::pgbinary_data::PgbinaryData;
use crate::history::writer::BinaryLogsWriter;
use crate::inlist::controls::BinaryInlistControls;
use crate::step::extras::{
    BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras,
};
use crate::system::system::{BinaryCompanion, BinarySystem};

static ZAMS_CATALOG_CACHE: OnceLock<Mutex<BTreeMap<String, Arc<ZamsCatalog>>>> =
    OnceLock::new();

fn resolve_zams_catalog(
    case_dir: &Path,
    zams_filename: &str,
) -> Result<Option<Arc<ZamsCatalog>>, StarError> {
    let fname = if zams_filename.trim().is_empty() {
        "zams_z2m2_y28.data"
    } else {
        zams_filename.trim()
    };
    let candidate = Path::new(fname);
    let resolved_path = if candidate.is_absolute() {
        candidate.is_file().then(|| candidate.to_path_buf())
    } else {
        let local = case_dir.join(candidate);
        if local.is_file() {
            Some(local)
        } else {
            case_dir.ancestors().find_map(|anc| {
                let p = anc
                    .join("data")
                    .join("star_data")
                    .join("zams_models")
                    .join(fname);
                p.is_file().then_some(p)
            })
        }
    };
    let Some(zams_path) = resolved_path else {
        return Ok(None);
    };
    let cache_key = zams_path.to_string_lossy().into_owned();
    let cache = ZAMS_CATALOG_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Some(existing) = cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&cache_key)
        .cloned()
    {
        return Ok(Some(existing));
    }
    let text = fs::read_to_string(&zams_path).map_err(|e| {
        StarError::IoError(format!(
            "failed reading ZAMS catalog '{}': {e}",
            zams_path.display()
        ))
    })?;
    let cat = ZamsCatalog::parse_ascii(&text).map_err(|e| {
        StarError::IoError(format!(
            "failed parsing ZAMS catalog '{}': {e}",
            zams_path.display()
        ))
    })?;
    let arc_cat = Arc::new(cat);
    cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(cache_key, Arc::clone(&arc_cat));
    Ok(Some(arc_cat))
}

/// Synchronizes per-star photo output controls to binary ownership
/// (`binary_controls` in `binary/private/run_binary_support.f90:878-881`).
#[doc(hidden)]
pub fn apply_binary_controls_to_star(
    model: &mut StarModel,
    photo_digits: usize,
) {
    model.controls.output.photo_interval = -1;
    model.job.save_photo_when_terminate = false;
    model.controls.output.photo_digits = photo_digits;
}

fn init_binary_star_component(
    case_dir: &Path,
    inlist_name: &str,
    mass_msun: f64,
    options: InlistLoadOptions,
) -> Result<StarModel, StarError> {
    let mut bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        inlist_name,
        options,
    )?;
    bundle.controls.initial_mass = mass_msun;
    // `relax_Z` / `relax_Y` run inside `init_or_update_model_from_bundle`
    // through `do_internal_evolve` (`star/job/run_star_support.f90:2386-2420`).
    let init_bundle = bundle.clone();
    let zams_fname = bundle.controls.zams_filename.trim();
    let custom_zams = !zams_fname.is_empty()
        && !zams_fname.eq_ignore_ascii_case("zams_z2m2_y28.data");
    let uses_zams_catalog = !bundle.job.load_saved_model
        && !bundle.job.create_pre_ms_model
        && !bundle.job.create_initial_model
        && !bundle.job.use_other_build_initial_model
        && (custom_zams
            || ((bundle.job.changes_z()
                || (bundle.controls.initial_z - 0.02).abs() <= 1.0e-4)
                && (bundle.job.changes_y()
                    || bundle.controls.initial_y < 0.0
                    || (bundle.controls.initial_y - 0.28).abs() <= 1.0e-4)));
    let seed_zams = if uses_zams_catalog {
        if let Some(cat) = resolve_zams_catalog(case_dir, zams_fname)? {
            Some(load_zams_model_from_catalog(
                &cat,
                init_bundle.controls.clone(),
                init_bundle.job.clone(),
            )?)
        } else if custom_zams {
            return Err(StarError::IoError(format!(
                "configured zams_filename '{zams_fname}' not found relative to '{}' or data/star_data/zams_models",
                case_dir.display()
            )));
        } else {
            None
        }
    } else {
        None
    };
    let mut star_extras = DefaultStarExtras;
    let mut model = match seed_zams {
        Some(seed) => {
            init_model_from_zams_seed(&init_bundle, seed, &mut star_extras)?
        }
        None => init_or_update_model_from_bundle(
            &init_bundle,
            None,
            &mut star_extras,
        )?,
    };
    model.job = bundle.job.clone();
    apply_binary_controls_to_star(&mut model, 3);
    Ok(model)
}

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

/// Executes a single `binary/test_suite/<case>` directory through genuine
/// coupled [`BinarySystem::try_step_with_extras`] + [`StarModel`] Henyey
/// evolution and verifies its upstream `run_binary_extras.f90` /
/// `run_star_extras.f90` physical and analytical assertions.
///
/// When `max_steps_cap` is `None` (the default), evolves to physical
/// termination. When `Some(cap)` is supplied, evolves up to `cap` coupled
/// steps while enforcing every per-step analytical oracle bound.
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
/// streaming incremental MESA-format `binary_history.data` (and component
/// `LOGS1/` / `LOGS2/` files) according to `logs_opts` (`#163`).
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

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`] and default no-op [`DefaultBinaryExtras`].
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

/// Executes a single coupled binary directory with explicit
/// [`InlistLoadOptions`] and caller-supplied [`BinaryExtras`] hooks (`#148`).
pub fn run_binary_test_suite_case_with_extras(
    case_dir: &Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<BinaryCaseRunReport, StarError> {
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
    let bctrl = BinaryInlistControls::from_case_dir_with_options(
        case_dir,
        inlist_opts,
    )?;

    // Each star copies its terminal output to `extra_terminal_output_file`
    // in the run directory (`star/private/do_one_utils.f90:116-246`), from
    // the initial orbit synchronisation on (`binary/private/
    // run_binary_support.f90:319-340`); with both stars allocated the
    // summary starts with the star id (`:300-304`).
    let terminal_target = |idx: usize| {
        logs_opts.output_root.map(|root| TerminalOutputTarget {
            root: root.to_path_buf(),
            star_id: bctrl.evolve_both_stars.then_some(idx),
        })
    };
    let mut donor = init_binary_star_component(
        case_dir,
        &bctrl.inlist_names[0],
        bctrl.m1_msun,
        inlist_opts,
    )?;
    donor.aux.step_hist.terminal_output = terminal_target(1);
    let mut bin = if bctrl.evolve_both_stars {
        // Star 2 is the second star `before_evolve_loop` allocates, so its
        // `s% id` is 2 during its `relax_Z` / `relax_Y` startup phases
        // (`binary/private/run_binary_support.f90:222-250`); step dumps of
        // those phases carry that id.
        rates_run.begin_star();
        let mut accretor = spyres_star::io::stepdump::with_star_id(2, || {
            init_binary_star_component(
                case_dir,
                &bctrl.inlist_names[1],
                bctrl.m2_msun,
                inlist_opts,
            )
        })?;
        accretor.aux.step_hist.terminal_output = terminal_target(2);
        // `run_binary_support.f90:285-294`: reject colliding termination `.mod` paths.
        if donor.job.save_model_when_terminate
            && accretor.job.save_model_when_terminate
        {
            let f1 = donor.job.save_model_filename.trim();
            let f2 = accretor.job.save_model_filename.trim();
            if !f1.is_empty() && f1 == f2 {
                return Err(StarError::InvalidInput(format!(
                    "[{case_name}] both stars set save_model_when_terminate with colliding save_model_filename '{f1}'"
                )));
            }
        }
        BinarySystem::from_controls_two_stars_before_startup(
            donor,
            accretor,
            bctrl.clone(),
        )?
    } else {
        BinarySystem::from_controls_point_mass_before_startup(donor, bctrl)?
    };

    // `run_binary_support.f90:345-350`: `extras_binary_startup` followed by
    // `do_binary_job_controls_after`.
    match extras.startup(&mut bin, false) {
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
    bin.apply_binary_job_controls_after(false)?;
    // `do_binary_job_controls_after` ends with `binary_finish_step`, which
    // sets the `_old` values a photo writes (`run_binary_support.f90:
    // 995-1005`).
    bin.xtra_old = extras.binary_xtra();
    let mut finish_old = bin.binary_step_values(bin.xtra_old.clone())?;

    // `get1_hist_value` searches the binary history columns for a trace name
    // that is not a star history column (`star/private/history.f90:
    // 3315-3333`); the summary is written only with a run directory.
    if logs_opts.output_root.is_some()
        && (1..=2).any(|i| {
            bin.star_ref(i)
                .is_some_and(spyres_star::io::terminal::trace_history_needs_get1)
        })
    {
        bin.history_column_specs =
            Some(resolve_binary_history_columns(&bin, Some(case_dir))?);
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
        Some(BinaryLogsWriter::for_run(
            &bin,
            case_dir,
            root,
            logs_opts.explicit_binary_history_file,
            logs_opts.history_interval_override,
            logs_opts.write_star_logs,
        )?)
    } else {
        None
    };

    // `run_binary_support.f90:303-310`: `start_new_run_for_pgbinary`.
    let mut pgbinary = match logs_opts.output_root {
        Some(root) => Some(PgbinaryData::start_new_run(
            &root.join(bin.controls.photo_directory.trim()),
        )?),
        None => None,
    };

    let uncapped = max_steps_cap.is_none();
    let step_limit = max_steps_cap.unwrap_or(100_000).max(1);

    let mut dt_next = match &bin.companion {
        BinaryCompanion::PointMass { .. } => bin.donor.dt_next,
        // `binary/private/binary_timestep.f90:54-62` (`binary_timestep.o:0xe6e`):
        // `minsd %xmm1(s1% dt_next), %xmm2(s2% dt_next)`.
        BinaryCompanion::Star(s2) => {
            spyres_autodiff::f_min_mesa(s2.dt_next, bin.donor.dt_next)
        }
    };
    if !dt_next.is_finite() || dt_next <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "[{case_name}] non-positive initial binary dt_next ({dt_next})"
        )));
    }

    let mut term_code = String::from("MaxStepsCap");
    if let Some(ref startup_reason) = bin.last_termination_reason {
        term_code.clone_from(startup_reason);
    }
    while bin.last_termination_reason.is_none() && bin.model_number < step_limit
    {
        let step_num = bin.model_number + 1;
        // `before_step_loop` for each star (`binary/private/run_binary_support.f90:365-382`).
        if before_step_loop_for_stars(&mut bin, case_dir)? {
            // `set_star_timesteps` (`binary/private/binary_timestep.f90:33-62`)
            // takes the stars' `dt_next` after `extend_net` divided it by 5.
            let star_min = match &bin.companion {
                BinaryCompanion::PointMass { .. } => bin.donor.dt_next,
                BinaryCompanion::Star(s2) => {
                    spyres_autodiff::f_min_mesa(s2.dt_next, bin.donor.dt_next)
                }
            };
            dt_next = if bin.max_timestep_sec <= star_min {
                bin.max_timestep_sec
            } else {
                star_min
            };
        }
        // Capture each star's pre-step `doing_first_model_of_run` before
        // `try_step_with_extras` clears it (`star/private/evolve.f90:2366`,
        // `run_binary_support.f90:691-752`), preserving star 1/2 slots even if
        // `donor` and `companion` swap mid-step.
        let star_is_first = [
            bin.star_ref(1).is_some_and(|s| s.doing_first_model_of_run),
            bin.star_ref(2).is_some_and(|s| s.doing_first_model_of_run),
        ];
        let (suggested_dt, _) =
            bin.try_step_with_extras(dt_next, extras).map_err(|e| {
                contextualize_binary_step_error(&case_name, step_num, e)
            })?;
        dt_next = suggested_dt;
        after_step_loop_for_stars(&mut bin);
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
                lw.extra_history_due_flags(&bin, star_is_first, is_terminating);
            let need_extra_bin = bin_due
                || (bin.controls.append_to_star_history
                    && (star_due[0] || star_due[1]));
            let extra_bin_cols = if need_extra_bin {
                extras.extra_binary_history_columns(&bin)
            } else {
                Vec::new()
            };
            let extra_star_cols = [
                if star_due[0] {
                    extras.extra_star_history_columns(&bin, 1)
                } else {
                    Vec::new()
                },
                if star_due[1] {
                    extras.extra_star_history_columns(&bin, 2)
                } else {
                    Vec::new()
                },
            ];
            // `binary/private/binary_history.f90:262-289`: the header items
            // are asked for when the header is written.
            if bin_due && lw.binary_history_header_pending() {
                lw.set_extra_binary_history_header_items(
                    extras.extra_binary_history_header_items(&bin),
                );
            }
            lw.record_step_with_extra(
                &mut bin,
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
                    extras.extra_binary_history_columns(&bin)
                };
                let vals = lw.binary_history_values(&bin, &extra)?;
                pg.update(
                    bin.model_number,
                    bin.binary_age_yr,
                    known.then_some(vals.len()),
                    &vals,
                )?;
            }
        }
        // `run_binary_support.f90:776-779`: save periodic binary + star photos.
        if let Some(out_root) = logs_opts.output_root {
            if let Ok(p_int) = usize::try_from(bin.controls.photo_interval) {
                if p_int > 0 && bin.model_number.is_multiple_of(p_int) {
                    let ctx = star_photo_contexts(logs_writer.as_ref())?;
                    let b_photo = binary_photo_now(
                        &bin,
                        &*extras,
                        logs_writer.as_ref(),
                        &finish_old,
                    )?;
                    let _ = crate::system::photos::do_saves_for_binary(
                        &bin,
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
    // `run_binary_support.f90:753-772`: on a terminate result each star with
    // `result_reason_normal` runs `terminate_normal_evolve_loop`, whose
    // `do_saves` (`star/job/run_star_support.f90:791-792, 823, 1270-1274`)
    // writes `save_model_filename` when `save_model_when_terminate` and
    // `termination_code_string_okay` hold (`:828-843`). Stars are visited in
    // order, skipping star 1 when it is the point mass (`:754-759`).
    if bin.last_termination_reason.is_some() {
        if let Some(out_root) = logs_opts.output_root {
            for i in 1..=2 {
                let Some(s) = bin.star_ref(i) else {
                    continue;
                };
                let fname = s.job.save_model_filename.trim_end();
                if s.job.save_model_when_terminate
                    && termination_code_string_okay_opt(
                        &s.job.required_termination_code_string,
                        s.aux.step_hist.termination_code.as_deref(),
                    )
                {
                    spyres_star::state::star_lib::star_write_model(
                        s,
                        &out_root.join(fname),
                    )?;
                }
            }
        }
    }
    // `run_binary_support.f90:785-787`: save photos at end of run.
    if let Some(out_root) = logs_opts.output_root {
        let ctx = star_photo_contexts(logs_writer.as_ref())?;
        let b_photo = binary_photo_now(
            &bin,
            &*extras,
            logs_writer.as_ref(),
            &finish_old,
        )?;
        let _ = crate::system::photos::do_saves_for_binary(
            &bin,
            out_root,
            Path::new(&bin.controls.photo_directory),
            bin.controls.photo_digits,
            &b_photo,
            [&ctx[0], &ctx[1]],
        )?;
    }
    extras.after_evolve(&mut bin)?;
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
    if std::env::var("SPYRES_BENCH_LOG").is_ok() {
        eprintln!(
            "[binary_e2e] case={case_name} uncapped={uncapped} passed={passed} steps={} term={term_code} m1={m1_msun:.4} m2={m2_msun:.4} sep={:.4} wall_s={:.2}",
            bin.model_number,
            bin.separation / RSUN,
            wall_ms / 1000.0
        );
    }

    let accretor_retries = match &bin.companion {
        BinaryCompanion::PointMass { .. } => 0,
        BinaryCompanion::Star(s2) => s2.num_retries,
    };
    Ok(BinaryCaseRunReport {
        case_name,
        passed,
        termination_code: term_code,
        total_steps: bin.model_number,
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
    })
}

#[cfg(test)]
#[path = "../unit_tests/inline/step_e2e.rs"]
mod tests;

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
    bin.mesa_binary_photo(&cur, finish_old, &hist)
}
