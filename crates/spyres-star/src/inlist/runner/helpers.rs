// SPDX-License-Identifier: GPL-3.0-or-later
//! Case staging I/O helpers, run warning checks, reports, and log options.

use std::fs;
use std::path::{Path, PathBuf};

use super::extras_traits::{DefaultStarExtras, StarExtras};
use crate::controls::StarError;
use crate::io::history_cols_legacy::HistoryRow;
use crate::io::logs_writer::{StarLogsWriter, StarStepLogExtras};
use crate::io::model_io::write_mod_string;
use crate::state::aux_hooks::TerminalOutputTarget;
use crate::state::model::StarModel;

/// Formats the restart `.photo` leaf filename for `model_number` and
/// `photo_digits`: `get_name_for_restart_file`
/// (`star/private/star_utils.f90:329-351`, `star/private/evolve_support.f90:262`),
/// see [`crate::state::star_utils_misc::get_string_for_model_number`].
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `model_number` or
/// `photo_digits` is not a default integer, or `10**photo_digits`
/// overflows (`#169`).
pub fn photo_restart_filename(
    model_number: usize,
    photo_digits: usize,
) -> Result<String, StarError> {
    let n = i32::try_from(model_number).map_err(|_| {
        StarError::InvalidInput(format!(
            "model_number {model_number} is not a default integer"
        ))
    })?;
    let d = i32::try_from(photo_digits).map_err(|_| {
        StarError::InvalidInput(format!(
            "photo_digits {photo_digits} is not a default integer"
        ))
    })?;
    crate::state::star_utils_misc::get_name_for_restart_file(n, d)
}

/// Number of `required_termination_code_string` slots in MESA
/// (`star_data/public/star_data_def.inc:369`).
const NUM_TERMINATION_CODE_STRINGS: usize = 9;

/// Checks whether `termination_code` satisfies
/// `&star_job::required_termination_code_string(1:9)`, matching
/// `termination_code_string_okay` (`star/job/run_star_support.f90:828-843`).
///
/// `None` represents unset `s% termination_code == 0` (passes unconditionally
/// at `:831`); `Some(code)` represents `s% termination_code /= 0`, including
/// `Some("")` when a runtime `termination_code_str(t_xtraN)` override was set
/// to a blank string (`#1205`). Compares all `9` slots with Fortran `==`
/// semantics (trailing blanks ignored, leading blanks preserved), so a blank
/// `termination_code_str` matches any blank slot among the `9` entries.
#[must_use]
pub fn termination_code_string_okay_opt(
    required: &[String],
    termination_code: Option<&str>,
) -> bool {
    let Some(raw_term) = termination_code else {
        return true;
    };
    let term = raw_term.trim_end();
    let any_non_empty = (0..NUM_TERMINATION_CODE_STRINGS)
        .any(|j| required.get(j).is_some_and(|s| !s.trim_end().is_empty()));
    if !any_non_empty {
        return true;
    }
    for j in 0..NUM_TERMINATION_CODE_STRINGS {
        let req = required.get(j).map_or("", String::as_str).trim_end();
        // `required_termination_code_string(j) ==
        // termination_code_str(s% termination_code)` (`:837-838`).
        if req == term {
            return true;
        }
    }
    false
}

/// Checks whether `termination_code` satisfies
/// `&star_job::required_termination_code_string(1:9)`, matching
/// `termination_code_string_okay` (`star/job/run_star_support.f90:828-843`).
///
/// Returns `true` when `termination_code` is blank (`s% termination_code == 0`
/// sentinel on `&str` inputs at `:831`), when all `9` entries of `required`
/// are blank (`:833-834`), or when any of the `9` entries equals
/// `termination_code` with trailing blanks ignored and leading blanks
/// preserved.
#[must_use]
pub fn termination_code_string_okay(
    required: &[String],
    termination_code: &str,
) -> bool {
    let term = termination_code.trim_end();
    termination_code_string_okay_opt(
        required,
        (!term.is_empty()).then_some(term),
    )
}

/// Checks for `<mesa_dir>/stop_warnings_for_rel_E_err`
/// (`check_if_want_to_stop_warnings`,
/// `star/job/run_star_support.f90:1117-1134, 2789`).
///
/// When `warn_when_large_rel_run_E_err < 100` and the sentinel file exists
/// under active `&star_job::mesa_dir` (or `$MESA_DIR` when blank,
/// `const/public/const_def.f90:186-192`), sets `warn_when_large_rel_run_e_err`
/// to `1.0e99` and prints `' turn off warnings for rel_run_E_err'`.
pub fn check_if_want_to_stop_warnings(
    model: &mut StarModel,
    case_dir: Option<&Path>,
) {
    if model.controls.output.warn_when_large_rel_run_e_err >= 1.0e2 {
        return;
    }
    let mesa_dir = crate::controls::star_job::resolve_star_mesa_dir(
        &model.job.mesa_dir,
        case_dir,
    )
    .or_else(|| {
        std::env::var_os("MESA_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    if let Some(dir) = mesa_dir {
        if dir.join("stop_warnings_for_rel_E_err").exists() {
            model.with_internal_controls_diff(
                "run_star_support:warn_when_large_rel_run_E_err",
                "star/job/run_star_support.f90:1129",
                |c| c.output.warn_when_large_rel_run_e_err = 1.0e99,
            );
            println!(" turn off warnings for rel_run_E_err");
        }
    }
}

/// Checks whether `abs(cumulative_energy_error / total_energy_end)` exceeds
/// `warn_when_large_rel_run_E_err`, matching
/// `star/job/run_star_support.f90:699-705`.
#[must_use]
pub fn rel_run_e_err_exceeds_warn_limit(model: &StarModel) -> Option<f64> {
    let tot = model.aux.step_hist.total_energy_end;
    if tot == 0.0 {
        return None;
    }
    let rel_err = (model.aux.cumulative_energy_error / tot).abs();
    if rel_err > model.controls.output.warn_when_large_rel_run_e_err {
        Some(rel_err)
    } else {
        None
    }
}

/// Checks whether `abs(1 + total_gravitational_energy_end / virial_thm_P_avg)`
/// exceeds `warn_when_large_virial_thm_rel_err` for static non-rotating models
/// without `u`/`v`, mass corrections, nonzero inner core mass, or mass
/// loss/accretion, matching `star/job/run_star_support.f90:707-715`.
#[must_use]
pub fn virial_thm_rel_err_exceeds_warn_limit(model: &StarModel) -> Option<f64> {
    let c = &model.controls;
    if c.rotation_flag
        || c.u_flag
        || c.use_mass_corrections
        || c.v_flag
        || model.m_center > 0.0
        || model.mstar_dot != 0.0
    {
        return None;
    }
    // No guard on the divisor: upstream divides by `virial_thm_P_avg` as it
    // stands, so a zero gives an infinite error that warns
    // (`star/job/run_star_support.f90:708`).
    let virial = model.aux.step_hist.virial_thm_p_avg;
    let rel_err = (1.0
        + model.aux.step_hist.total_gravitational_energy_end / virial)
        .abs();
    if rel_err > c.output.warn_when_large_virial_thm_rel_err {
        Some(rel_err)
    } else {
        None
    }
}

/// Writes a photo inside `case_dir` in MESA's layout
/// ([`crate::io::photo_mesa::MesaStarPhoto`], `output_star_photo`,
/// `star/private/photo_out.f90:31-176`), matching `star_write_photo`
/// (`star/public/star_lib.f90:492-502`), `output`
/// (`star/private/evolve_support.f90:243-272`), and `output_to_file`
/// (`star/private/evolve_support.f90:275-303`).
///
/// When `explicit_filename` is empty, writes
/// `<case_dir>/<photo_directory>/<photo_restart_filename(model_number, photo_digits)>`.
/// When `explicit_filename` is non-empty, writes `<case_dir>/<explicit_filename>`.
/// `ctx` supplies the LOGS-writer words of the photo; its
/// `most_recent_photo_name` is replaced by the name of this file
/// (`evolve_support.f90:296`). An `RSP_flag` star, whose RSP block is not
/// ported yet, still gets the SPYRES snapshot of
/// [`crate::io::photo_io::try_write_photo_bytes`] (`#1024`).
///
/// `case_dir` stands for MESA's working directory. A missing `case_dir` is
/// an I/O error: `output_to_file` fails its `open` and `finish_step`
/// terminates with `nonzero_ierr` (`star/private/evolve.f90:2352-2358`,
/// `evolve_support.f90:293-299`). With an empty `photo_directory`, MESA
/// builds `'/' // num_str` (`evolve_support.f90:263`) but never opens it:
/// `folder_exists('')` is false, so `output_to_file` calls `mkdir('')`
/// (`:291`), whose `c_mkdir_p("")` fails (`mkdir("")` is `ENOENT`,
/// `utils/private/utils_c_system.c:44-50, 57-90`), and `mkdir` stops the
/// run with `mesa_error` (`utils/public/utils_lib.f90:856-861`). That is
/// the I/O error returned here (#1616).
pub(crate) fn write_photo_to_case_dir(
    model: &StarModel,
    case_dir: &Path,
    explicit_filename: &str,
    ctx: &crate::io::photo_mesa_build::MesaPhotoContext,
) -> Result<Option<PathBuf>, StarError> {
    if !case_dir.is_dir() {
        return Err(StarError::IoError(format!(
            "photo output case_dir '{}' is not a directory",
            case_dir.display()
        )));
    }
    let trimmed_explicit = explicit_filename.trim();
    let mut mesa_name = trimmed_explicit.to_owned();
    let out_path = if trimmed_explicit.is_empty() {
        // Fortran `trim` drops trailing blanks only.
        let photo_dir = model.controls.output.photo_directory.trim_end();
        if photo_dir.is_empty() {
            // `call mkdir(trim(s% photo_directory))` with an empty name
            // fails and calls `mesa_error` (`evolve_support.f90:291`,
            // `utils/public/utils_lib.f90:856-861`).
            return Err(StarError::IoError(String::from(
                "mkdir failed for '' (photo_directory is empty; \
                 star/private/evolve_support.f90:291, \
                 utils/public/utils_lib.f90:856-861)",
            )));
        }
        let dir_path = case_dir.join(photo_dir);
        fs::create_dir_all(&dir_path).map_err(|e| {
            StarError::IoError(format!(
                "failed to create photo_directory {}: {e}",
                dir_path.display()
            ))
        })?;
        let leaf = photo_restart_filename(
            model.model_number,
            model.controls.output.photo_digits,
        )?;
        // `trim(s% photo_directory) // '/' // trim(num_str)`
        // (`star/private/evolve_support.f90:263`).
        mesa_name = format!("{photo_dir}/{leaf}");
        dir_path.join(leaf)
    } else {
        let target = case_dir.join(trimmed_explicit);
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create parent directory for {}: {e}",
                        target.display()
                    ))
                })?;
            }
        }
        target
    };
    let bytes = crate::io::photo_mesa_build::mesa_star_photo_bytes(
        model, ctx, &mesa_name,
    )?;
    fs::write(&out_path, bytes).map_err(|e| {
        StarError::IoError(format!(
            "failed to write photo {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(Some(out_path))
}

/// Writes `model` in MESA `.mod` format to `out_path` unconditionally
/// (`do_saves`, `star/job/run_star_support.f90:1270-1274`).
pub(super) fn write_mod_to_path(
    model: &StarModel,
    out_path: &Path,
) -> Result<(), StarError> {
    let mod_text = write_mod_string(model)?;
    fs::write(out_path, mod_text).map_err(|e| {
        StarError::IoError(format!(
            "failed to write {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(())
}

/// Exports pulsation data for `model` into `case_dir.join(filename)` using
/// `model.job.pulse_data_format`, `model.controls.add_center_point_to_pulse_data`,
/// and `model.controls.add_atmosphere_to_pulse_data`
/// (`star_export_pulse_data`, `star/job/run_star_support.f90:1283-1290`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `filename` is empty or `"undefined"`,
/// or if pulsation export fails; returns [`StarError::IoError`] if writing fails.
pub fn write_pulse_data_to_case_dir(
    model: &StarModel,
    case_dir: &Path,
    filename: &str,
) -> Result<std::path::PathBuf, StarError> {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("undefined") {
        return Err(StarError::InvalidInput(String::from(
            "save_pulse_data_filename must be set to a valid filename when \
             saving pulsation data",
        )));
    }
    let out_path = case_dir.join(trimmed);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "failed to create parent directory for {}: {e}",
                    out_path.display()
                ))
            })?;
        }
    }
    // `star_export_pulse_data(id, s%pulse_data_format,
    // s%job%save_pulse_data_filename, s%add_center_point_to_pulse_data,
    // s%keep_surface_point_for_pulse_data, s%add_atmosphere_to_pulse_data,
    // ierr)` (`star/job/run_star_support.f90:1283-1287`).
    crate::pulse::pulse::export_pulse_data(
        model,
        &model.job.pulse_data_format,
        &out_path,
        model.controls.add_center_point_to_pulse_data,
        model.controls.output.keep_surface_point_for_pulse_data,
        model.controls.add_atmosphere_to_pulse_data,
    )
    .map_err(|e| {
        StarError::IoError(format!(
            "failed to write pulsation data {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(out_path)
}

/// Telemetry and final state returned by a single `inlist` stage execution.
#[derive(Debug, Clone)]
pub struct StageRunReport {
    /// Entry `inlist` name executed in this stage.
    pub inlist_name: String,
    /// Number of evolutionary steps completed in this stage.
    pub steps_taken: usize,
    /// Total Henyey Newton-Raphson iterations across all steps in this stage.
    pub total_newton_iterations: usize,
    /// Total step retries across all steps in this stage.
    pub total_retries: usize,
    /// Termination code that ended the stage (e.g. `"max_age"`,
    /// `"xa_central_lower_limit"`, `"max_model_number"`).
    pub termination_code: String,
    /// `true` when `s% termination_code /= 0` (including blank runtime
    /// `termination_code_str(t_xtraN)` overrides, `#1205`), `false` when
    /// `s% termination_code == 0` (unset).
    pub has_termination_code: bool,
    /// Wall-clock runtime of the stage in seconds (`s`).
    pub runtime_sec: f64,
    /// Final [`HistoryRow`] summary at the end of the stage.
    pub final_history: HistoryRow,
    /// Complete sequence of [`HistoryRow`] records across the stage.
    pub history_rows: Vec<HistoryRow>,
    /// Run counters of the stage's model when the stage ended, or `None`
    /// when the stage did not run its own evolve loop.
    pub counters: Option<StageCounters>,
}

impl StageRunReport {
    /// Returns the explicit termination string when `has_termination_code` is
    /// `true`, or `None` when `s% termination_code == 0` (unset).
    #[must_use]
    pub fn termination_code_opt(&self) -> Option<&str> {
        self.has_termination_code
            .then_some(self.termination_code.as_str())
    }
}

/// Cumulative run counters of a stage's model when the stage ended, read
/// for comparison with the per-inlist counters MESA writes to `testhub.yml`
/// (`star/job/test_suite_extras.inc:39-50`). Reporting only: nothing reads
/// them back into the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageCounters {
    /// `num_retries` (`s% num_retries`).
    pub num_retries: usize,
    /// Newton iterations of the stage's model (`total_num_solver_iterations`).
    pub total_num_solver_iterations: usize,
    /// `solve_henyey_step` calls of the stage's model
    /// (`total_num_solver_calls`); `None` for an `RSP` stage, whose steps do
    /// not count solver calls.
    pub total_num_solver_calls: Option<usize>,
}

impl StageCounters {
    /// Reads the counters of `model`.
    #[must_use]
    pub fn of_model(model: &StarModel) -> Self {
        Self {
            num_retries: model.num_retries,
            total_num_solver_iterations: model.total_num_solver_iterations,
            total_num_solver_calls: (!model.controls.rsp_flag)
                .then_some(model.total_num_solver_calls),
        }
    }
}

/// Telemetry and stage reports returned by a full multi-stage `test_suite` case.
#[derive(Debug, Clone)]
pub struct CaseRunReport {
    /// Case directory name (e.g. `"1M_pre_ms_to_wd"`).
    pub case_name: String,
    /// Suite tier number (`1` for Tier 1 cases, `0` otherwise).
    pub tier: usize,
    /// Whether the case passed execution, physical assertions, and restart parity.
    pub passed: bool,
    /// Final stage termination code string.
    pub termination_code: String,
    /// Per-stage execution reports in chronological order.
    pub stages: Vec<StageRunReport>,
    /// Total evolutionary steps across all stages.
    pub total_steps: usize,
    /// Total Newton-Raphson iterations across all stages.
    pub total_newton_iterations: usize,
    /// Total retries across all stages.
    pub total_retries: usize,
    /// Total wall-clock runtime in seconds (`s`).
    pub total_runtime_sec: f64,
    /// Total wall-clock runtime in milliseconds (`ms`).
    pub wall_time_ms: f64,
    /// Final effective temperature $T_{\mathrm{eff}}$ (`K`).
    pub final_teff: f64,
    /// Final $\log_{10}(L / L_\odot)$.
    pub final_log_l: f64,
    /// Final $\log_{10}(R / R_\odot)$.
    pub final_log_r: f64,
    /// Final central $\log_{10} T_c$ (`K`).
    pub final_log_tc: f64,
    /// Final central $\log_{10} \rho_c$ ($\mathrm{g\,cm^{-3}}$).
    pub final_log_rhoc: f64,
    /// Final central ${}^1\mathrm{H}$ mass fraction $X_{\mathrm{c,H1}}$.
    pub final_center_h1: f64,
    /// Final central ${}^4\mathrm{He}$ mass fraction $X_{\mathrm{c,He4}}$.
    pub final_center_he4: f64,
    /// Whether bit-identical `.photo` restart parity passed.
    pub photo_restart_verified: bool,
    /// Whether post-run physical assertions passed.
    pub assertions_passed: bool,
}

/// Telemetry and output artifact paths returned by restarting the final stage of
/// a `test_suite` case from a MESA or SPYRES restart photo.
#[derive(Debug, Clone)]
pub struct StarPhotoRestartReport {
    /// Standard [`CaseRunReport`] for the restarted final stage.
    pub report: CaseRunReport,
    /// `model_number` read from the restart photo before taking restarted steps.
    pub photo_model_number: usize,
    /// Path to the final saved `.mod` written inside `output_root` (when any).
    pub saved_model_path: Option<PathBuf>,
    /// Path to the restarted `history.data` written inside `output_root` (when any).
    pub history_path: Option<PathBuf>,
}

/// Configuration for incremental MESA `LOGS/` file emission (`history.data`,
/// `profileN.data`, `profiles.index`) during stage and `test_suite` execution (`#163`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StarLogsOptions<'a> {
    /// Optional root directory under which `<log_directory>/` files are written.
    pub output_root: Option<&'a Path>,
    /// Optional explicit output file path for `history.data` (used by `star_case_trace`).
    pub explicit_history_file: Option<&'a Path>,
    /// Optional override for `&controls` `history_interval` (`Some(1)` writes every step).
    pub history_interval_override: Option<usize>,
    /// Optional override for `&controls` `write_profiles_flag`.
    pub write_profiles_override: Option<bool>,
    /// Harness-only instrument flag (`#2107`): when `true`, the multi-track
    /// `astero` search driver copies each track's `LOGS/history.data` into
    /// `tracks/sample_NNNN_history.data`. Off by default; not an inlist control.
    pub save_search_tracks: bool,
}

impl<'a> StarLogsOptions<'a> {
    /// Constructs [`StarLogsOptions`] targeting either a `LOGS/` root directory
    /// (`is_logs_dir = true`) or an explicit `history.data` path (`false`).
    #[must_use]
    pub fn from_target(
        out_target: &'a Path,
        is_logs_dir: bool,
        respect_intervals: bool,
        write_profiles: bool,
    ) -> Self {
        let history_interval_override = (!respect_intervals).then_some(1);
        if is_logs_dir {
            Self {
                output_root: Some(out_target),
                explicit_history_file: None,
                history_interval_override,
                // `write_profiles = true` writes profiles as the inlist's
                // `write_profiles_flag` says (`star/private/profile.f90:958`);
                // `false` turns them off for runs that compare histories only.
                write_profiles_override: (!write_profiles).then_some(false),
                save_search_tracks: false,
            }
        } else {
            Self {
                output_root: None,
                explicit_history_file: Some(out_target),
                history_interval_override,
                write_profiles_override: Some(false),
                save_search_tracks: false,
            }
        }
    }

    /// Enables or disables harness-only per-track `astero` history archiving
    /// (`tracks/sample_NNNN_history.data`, `#2107`).
    #[must_use]
    pub const fn with_save_search_tracks(mut self, enabled: bool) -> Self {
        self.save_search_tracks = enabled;
        self
    }

    /// Builds the per-stage [`StarLogsWriter`] configured by `self` (if any).
    ///
    /// # Errors
    /// Returns [`StarError`] if column resolution or output directory setup fails.
    pub fn build_writer(
        &self,
        model: &mut StarModel,
        case_dir: &Path,
        stage_logs_dir: Option<&str>,
    ) -> Result<Option<StarLogsWriter>, StarError> {
        self.build_writer_with_extras(
            model,
            case_dir,
            stage_logs_dir,
            &DefaultStarExtras,
        )
    }

    /// Builds the per-stage [`StarLogsWriter`] configured by `self`, forwarding
    /// `extras` into `profile_starting_model` if enabled, and points the
    /// copy of the terminal output (`extra_terminal_output_file`) at the
    /// output root, or turns it off without one.
    ///
    /// # Errors
    /// Returns [`StarError`] if column resolution, extra profile hook calls, or
    /// output directory setup fails.
    pub fn build_writer_with_extras(
        &self,
        model: &mut StarModel,
        case_dir: &Path,
        stage_logs_dir: Option<&str>,
        extras: &dyn StarExtras,
    ) -> Result<Option<StarLogsWriter>, StarError> {
        // `extra_terminal_output_file` sits beside `LOGS` in the run
        // directory (`star/private/do_one_utils.f90:120-122`).
        model.aux.step_hist.terminal_output =
            self.output_root.map(|root| TerminalOutputTarget {
                root: root.to_path_buf(),
                star_id: None,
            });
        let writer =
            self.build_writer_inner(model, case_dir, stage_logs_dir, extras)?;
        // `star/job/run_star_support.f90:490-497`: `star_set_vars(id, 0d0)`
        // runs unconditionally (including with `RSP_flag`, where `update_vars`
        // skips `unpack_xh` and `set_mlt_vars` per `hydro_vars.f90:225, 232,
        // 565`), then the model is written to `initial.mod` in the run
        // directory.
        if i64::try_from(model.model_number)
            .is_ok_and(|n| n == model.job.save_model_number as i64)
        {
            crate::hydro::vars::set_vars(model)?;
            println!("write initial model {:>12}", model.model_number);
            write_mod_to_path(model, &case_dir.join("initial.mod"))?;
            println!(" saved to initial.mod");
        }
        // `echo_at_start` closes `do_before_evolve_loop`, after the
        // `profile_starting_model` profile
        // (`star/job/run_star_support.f90:499-503`).
        let echo = model.job.echo_at_start.trim_end();
        if !echo.is_empty() {
            println!();
            println!("{echo}");
            println!();
        }
        Ok(writer)
    }

    fn build_writer_inner(
        &self,
        model: &mut StarModel,
        case_dir: &Path,
        stage_logs_dir: Option<&str>,
        extras: &dyn StarExtras,
    ) -> Result<Option<StarLogsWriter>, StarError> {
        if let Some(exp_hist) = self.explicit_history_file {
            Ok(Some(StarLogsWriter::for_explicit_history_file(
                model,
                case_dir,
                exp_hist.to_path_buf(),
                self.history_interval_override,
            )?))
        } else if let Some(out_root) = self.output_root {
            Ok(Some(
                StarLogsWriter::for_stage_with_logs_dir_and_profile_extras(
                    model,
                    case_dir,
                    out_root,
                    stage_logs_dir,
                    self.history_interval_override,
                    self.write_profiles_override,
                    |m| {
                        Ok((
                            extras.extra_profile_header_items(m)?,
                            extras.extra_profile_columns(m)?,
                        ))
                    },
                )?,
            ))
        } else {
            Ok(None)
        }
    }
}

pub(super) fn record_logs_step_with_extras(
    lw: &mut StarLogsWriter,
    model: &mut StarModel,
    extras: &dyn StarExtras,
    is_first_step: bool,
    is_terminating: bool,
    is_normal_result: bool,
) -> Result<(), StarError> {
    lw.sync_direct_saved_profile(model);
    if is_terminating && !is_normal_result {
        return Ok(());
    }
    let hist_due = if lw.has_history_interval_override() {
        lw.is_history_due(model, is_first_step, is_terminating)
    } else {
        lw.has_history_writer()
            && model.controls.output.do_history_file
            && model.aux.step_hist.need_to_update_history_now
    };
    let prof_due = lw.is_profile_due(model, is_first_step, is_terminating);
    if !hist_due && !prof_due {
        return Ok(());
    }
    if hist_due {
        lw.sync_history_target(model);
    }
    let hist_hdr =
        if hist_due && lw.needs_history_header_for(model, is_first_step) {
            extras.extra_history_header_items(model)?
        } else {
            Vec::new()
        };
    let hist_cols = if hist_due {
        extras.extra_history_columns(model)?
    } else {
        Vec::new()
    };
    let prof_hdr = if prof_due {
        extras.extra_profile_header_items(model)?
    } else {
        Vec::new()
    };
    let prof_cols = if prof_due {
        extras.extra_profile_columns(model)?
    } else {
        Vec::new()
    };
    lw.record_step_with_extras_inner(
        model,
        is_first_step,
        is_terminating,
        Some(hist_due),
        StarStepLogExtras {
            history_header_items: &hist_hdr,
            history_columns: &hist_cols,
            profile_header_items: &prof_hdr,
            profile_columns: &prof_cols,
        },
    )?;
    if hist_due {
        model.aux.step_hist.need_to_update_history_now = false;
    }
    Ok(())
}
