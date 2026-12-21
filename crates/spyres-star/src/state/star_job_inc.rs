// SPDX-License-Identifier: GPL-3.0-or-later
//! Remaining runtime hook implementations from `star/job/*.inc` (unwired PR-a2
//! batch): `standard_run_star_extras.inc`, `test_suite_extras.inc`,
//! `gyre_in_mesa_extras_finish_step.inc`, and
//! `gyre_in_mesa_extras_set_velocities.inc`.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use spyres_const::PI;
use spyres_interp1d::interpolate_vector_pm;
use spyres_math::safe_log10;
use spyres_utils::fortran_format::{FortranFormat, FortranValue};

use crate::controls::StarError;
use crate::inlist::runner::{ExtrasDirective, StarExtras};
use crate::pulse::write::write_gyre_data;
use crate::state::model::StarModel;

/// Maximum user-defined extra fields recorded in `testhub.yml`
/// (`NUM_TESTHUB_EXTRAS` in `star/job/test_suite_extras_def.inc:6`).
pub const NUM_TESTHUB_EXTRAS: usize = 10;

/// Canonical termination string set by `extras_check_model`
/// (`termination_code_str(t_extras_check_model)`,
/// `star/private/star_private_def.f90:212`).
const T_EXTRAS_CHECK_MODEL_STR: &str = "extras_check_model";

/// Canonical termination string set by `extras_finish_step`
/// (`termination_code_str(t_extras_finish_step)`,
/// `star/private/star_private_def.f90:213`).
const T_EXTRAS_FINISH_STEP_STR: &str = "extras_finish_step";

// ---------------------------------------------------------------------------
// star/job/standard_run_star_extras.inc (14 routines)
// ---------------------------------------------------------------------------

/// `write(unit, fmt) x` for a constant one-real format `fmt`, through the
/// gfortran format engine.
fn fortran_real(fmt: &str, x: f64) -> String {
    let f = FortranFormat::parse(fmt)
        .unwrap_or_else(|e| unreachable!("constant format {fmt}: {e}"));
    let mut out = String::new();
    f.write(&mut out, FortranValue::Real(x))
        .unwrap_or_else(|e| unreachable!("real into {fmt}: {e}"));
    out
}

/// The text of an `eigfunc.*.dat` file: the header
/// `write(unit, 130) 'x=r/R', ...` with `130 format(6(1X,A24))`, then one
/// `eigfunc_row` per grid point (`process_mode` in
/// `star/test_suite/rsp_gyre/src/run_star_extras.f90:229-238`,
/// `star/job/gyre_in_mesa_extras_set_velocities.inc:222-231`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the slices differ in length, or
/// [`StarError::IoError`] if formatting fails.
pub fn eigfunc_file_text(
    x: &[f64],
    xi_r: &[(f64, f64)],
    xi_h: &[(f64, f64)],
    dw_dx: &[f64],
) -> Result<String, StarError> {
    let n = x.len();
    if xi_r.len() != n || xi_h.len() != n || dw_dx.len() != n {
        return Err(StarError::InvalidInput(String::from(
            "eigfunc_file_text: eigenfunction vectors differ in length",
        )));
    }
    let mut text = format!(
        " {:>24} {:>24} {:>24} {:>24} {:>24} {:>24}\n",
        "x=r/R",
        "Real(xi_r/R)",
        "Imag(xi_r/R)",
        "Real(xi_h/R)",
        "Imag(xi_h/R)",
        "dW/dx"
    );
    for k in 0..n {
        eigfunc_row(
            &mut text,
            [x[k], xi_r[k].0, xi_r[k].1, xi_h[k].0, xi_h[k].1, dw_dx[k]],
        )?;
    }
    Ok(text)
}

/// One eigenfunction row, `write(unit, 140) x, xi_r, xi_h, dW_dx` with
/// `140 format(6(1X,E24.16))`: the complex `xi_r` and `xi_h` each take two
/// `E24.16` fields, real part first
/// (`star/job/gyre_in_mesa_extras_set_velocities.inc:229-230`,
/// `gyre_in_mesa_extras_finish_step.inc`).
fn eigfunc_row(text: &mut String, vals: [f64; 6]) -> Result<(), StarError> {
    static FMT: std::sync::OnceLock<FortranFormat> = std::sync::OnceLock::new();
    let fmt = FMT.get_or_init(|| {
        FortranFormat::parse("(1X,E24.16)")
            .unwrap_or_else(|e| unreachable!("constant format: {e}"))
    });
    for v in vals {
        fmt.write(text, FortranValue::Real(v))
            .map_err(StarError::IoError)?;
    }
    text.push('\n');
    Ok(())
}

/// Default `extras_controls` binding `extras` hooks onto `model`
/// (`star/job/standard_run_star_extras.inc:1-32`).
///
/// # Errors
/// Propagates [`StarExtras::extras_controls`] errors.
pub fn extras_controls<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> Result<(), StarError> {
    extras.extras_controls(model)
}

/// Default `extras_startup` hook (`star/job/standard_run_star_extras.inc:35-43`).
///
/// # Errors
/// Propagates [`StarExtras::extras_startup`] errors.
pub fn extras_startup<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
    restart: bool,
) -> Result<(), StarError> {
    extras.extras_startup(model, restart)
}

/// Default `extras_start_step` returning [`ExtrasDirective::KeepGoing`] (`0`
/// in `star/job/standard_run_star_extras.inc:46-54`).
pub fn extras_start_step<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> ExtrasDirective {
    extras.extras_start_step(model)
}

/// Default `extras_check_model` setting `termination_code =
/// "extras_check_model"` when terminating
/// (`star/job/standard_run_star_extras.inc:58-84`).
pub fn extras_check_model<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> ExtrasDirective {
    let dir = extras.extras_check_model(model);
    if matches!(dir, ExtrasDirective::Terminate(_)) {
        model.aux.step_hist.termination_code =
            Some(String::from(T_EXTRAS_CHECK_MODEL_STR));
    }
    dir
}

/// Default `how_many_extra_history_columns` returning `0`
/// (`star/job/standard_run_star_extras.inc:87-95`).
#[must_use]
pub const fn how_many_extra_history_columns(_model: &StarModel) -> usize {
    0
}

/// Default no-op `data_for_extra_history_columns`
/// (`star/job/standard_run_star_extras.inc:98-113`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn data_for_extra_history_columns(
    _model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
) -> Result<(), StarError> {
    Ok(())
}

/// Default `how_many_extra_profile_columns` returning `0`
/// (`star/job/standard_run_star_extras.inc:116-124`).
#[must_use]
pub const fn how_many_extra_profile_columns(_model: &StarModel) -> usize {
    0
}

/// Default no-op `data_for_extra_profile_columns`
/// (`star/job/standard_run_star_extras.inc:127-149`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn data_for_extra_profile_columns(
    _model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
) -> Result<(), StarError> {
    Ok(())
}

/// Default `how_many_extra_history_header_items` returning `0`
/// (`star/job/standard_run_star_extras.inc:152-160`).
#[must_use]
pub const fn how_many_extra_history_header_items(_model: &StarModel) -> usize {
    0
}

/// Default no-op `data_for_extra_history_header_items`
/// (`star/job/standard_run_star_extras.inc:163-178`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn data_for_extra_history_header_items(
    _model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
) -> Result<(), StarError> {
    Ok(())
}

/// Default `how_many_extra_profile_header_items` returning `0`
/// (`star/job/standard_run_star_extras.inc:181-189`).
#[must_use]
pub const fn how_many_extra_profile_header_items(_model: &StarModel) -> usize {
    0
}

/// Default no-op `data_for_extra_profile_header_items`
/// (`star/job/standard_run_star_extras.inc:192-207`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn data_for_extra_profile_header_items(
    _model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
) -> Result<(), StarError> {
    Ok(())
}

/// Default `extras_finish_step` setting `termination_code =
/// "extras_finish_step"` when terminating
/// (`star/job/standard_run_star_extras.inc:212-229`).
pub fn extras_finish_step<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> ExtrasDirective {
    let dir = extras.extras_finish_step(model);
    if matches!(dir, ExtrasDirective::Terminate(_)) {
        model.aux.step_hist.termination_code =
            Some(String::from(T_EXTRAS_FINISH_STEP_STR));
    }
    dir
}

/// Default `extras_after_evolve` hook
/// (`star/job/standard_run_star_extras.inc:232-239`).
///
/// # Errors
/// Propagates [`StarExtras::extras_after_evolve`] errors.
pub fn extras_after_evolve<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> Result<(), StarError> {
    extras.extras_after_evolve(model)
}

// ---------------------------------------------------------------------------
// star/job/test_suite_extras.inc (5 routines)
// ---------------------------------------------------------------------------

/// Unwired per-run counters matching `testhub.yml` fields not yet stored on
/// `StarModel` (`star/job/test_suite_extras.inc:45-50`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TesthubCounters {
    /// Total finished evolutionary steps (`s% total_steps_finished`).
    pub total_steps_finished: usize,
    /// Total step retries (`s% total_step_retries`).
    pub total_step_retries: usize,
    /// Total step redos (`s% total_step_redos`).
    pub total_step_redos: usize,
    /// Total solver calls made (`s% total_num_solver_calls_made`).
    pub total_num_solver_calls_made: usize,
    /// Total solver calls converged (`s% total_num_solver_calls_converged`).
    pub total_num_solver_calls_converged: usize,
}

/// Mutable module-level state corresponding to
/// `star/job/test_suite_extras_def.inc:1-8`.
#[derive(Debug, Clone)]
pub struct TesthubState {
    /// Wall-clock start instant (`test_suite_time0`).
    pub start_time: Option<Instant>,
    /// Elapsed wall-clock runtime in minutes (`test_suite_runtime`).
    pub runtime_minutes: f64,
    /// Whether this stage began as a restart (`test_suite_restart_flag`).
    pub restart_flag: bool,
    /// Custom extra names (`testhub_extras_names(1..=NUM_TESTHUB_EXTRAS)`).
    pub extras_names: [String; NUM_TESTHUB_EXTRAS],
    /// Custom extra values (`testhub_extras_vals(1..=NUM_TESTHUB_EXTRAS)`).
    pub extras_vals: [f64; NUM_TESTHUB_EXTRAS],
}

impl Default for TesthubState {
    fn default() -> Self {
        Self {
            start_time: None,
            runtime_minutes: 0.0,
            restart_flag: false,
            extras_names: std::array::from_fn(|_| String::new()),
            extras_vals: [0.0; NUM_TESTHUB_EXTRAS],
        }
    }
}

/// Appends/creates the `testhub.yml` output file
/// (`test_suite_testhub_start` in `star/job/test_suite_extras.inc:1-13`).
///
/// # Errors
/// Returns [`StarError::IoError`] if opening `path` fails.
pub fn test_suite_testhub_start(
    _model: &StarModel,
    path: &Path,
) -> Result<(), StarError> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| {
            StarError::IoError(format!(
                "test_suite_testhub_start: failed to open '{}': {e}",
                path.display()
            ))
        })?;
    Ok(())
}

/// Formats `extra_testhub_names:` and `extra_testhub_vals:` YAML blocks up to
/// the first empty name slot (`write_testhub_extras` in
/// `star/job/test_suite_extras.inc:60-77`).
#[must_use]
pub fn write_testhub_extras(state: &TesthubState) -> String {
    let mut out = String::new();
    for (i, name) in state.extras_names.iter().enumerate() {
        if name.is_empty() {
            break;
        }
        if i == 0 {
            out.push_str("      extra_testhub_names:\n");
        }
        let _ = writeln!(out, "            - '{}'", name.trim_end());
    }
    for (i, name) in state.extras_names.iter().enumerate() {
        if name.is_empty() {
            break;
        }
        if i == 0 {
            out.push_str("      extra_testhub_vals:\n");
        }
        // `write(iounit,'(12X, A, ES26.16)') "- ", testhub_extras_vals(i)`
        // (`star/job/test_suite_extras.inc:74`).
        let _ = writeln!(
            out,
            "            - {}",
            fortran_real("(ES26.16)", state.extras_vals[i])
        );
    }
    out
}

/// Appends runtime, cumulative energy-error, model, and solver counters to
/// `testhub.yml` (`test_suite_testhub_end` in
/// `star/job/test_suite_extras.inc:16-57`).
///
/// # Errors
/// Returns [`StarError::IoError`] if opening or writing `path` fails.
pub fn test_suite_testhub_end(
    model: &StarModel,
    state: &TesthubState,
    counters: &TesthubCounters,
    path: &Path,
) -> Result<(), StarError> {
    let val = if model.aux.step_hist.total_energy_end == 0.0 {
        -99.0
    } else {
        safe_log10(
            (model.aux.cumulative_energy_error
                / model.aux.step_hist.total_energy_end)
                .abs(),
        )
    };
    let solver_failed = counters
        .total_num_solver_calls_made
        .saturating_sub(counters.total_num_solver_calls_converged);

    let mut block = String::new();
    // Formats of `test_suite_extras.inc:30-50`.
    let _ = writeln!(
        block,
        "      runtime_minutes: {}",
        fortran_real("(F6.2)", state.runtime_minutes)
    );
    let _ = writeln!(block, "      model_number: {:12}", model.model_number);
    let _ = writeln!(
        block,
        "      star_age: {}",
        fortran_real("(ES26.16)", model.star_age)
    );
    let _ = writeln!(block, "      num_retries: {:12}", model.num_retries);
    let _ = writeln!(
        block,
        "      log_rel_run_E_err: {}",
        fortran_real("(F26.16)", val)
    );
    let _ =
        writeln!(block, "      steps: {:12}", counters.total_steps_finished);
    let _ =
        writeln!(block, "      retries: {:12}", counters.total_step_retries);
    let _ = writeln!(block, "      redos: {:12}", counters.total_step_redos);
    let _ = writeln!(
        block,
        "      solver_calls_made: {:12}",
        counters.total_num_solver_calls_made
    );
    let _ = writeln!(block, "      solver_calls_failed: {solver_failed:12}");
    let _ = writeln!(
        block,
        "      solver_iterations: {:12}",
        model.total_num_solver_iterations
    );
    block.push_str(&write_testhub_extras(state));

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| {
            StarError::IoError(format!(
                "test_suite_testhub_end: failed to open '{}': {e}",
                path.display()
            ))
        })?;
    file.write_all(block.as_bytes()).map_err(|e| {
        StarError::IoError(format!(
            "test_suite_testhub_end: failed to write '{}': {e}",
            path.display()
        ))
    })?;
    Ok(())
}

/// Initializes `state` timing, clears custom extra arrays, and touches
/// `testhub.yml` when `!restart` (`test_suite_startup` in
/// `star/job/test_suite_extras.inc:80-91`).
///
/// # Errors
/// Propagates [`test_suite_testhub_start`] I/O errors.
pub fn test_suite_startup(
    model: &StarModel,
    state: &mut TesthubState,
    restart: bool,
    path: &Path,
) -> Result<(), StarError> {
    state.start_time = Some(Instant::now());
    state.restart_flag = restart;
    if !state.restart_flag {
        test_suite_testhub_start(model, path)?;
    }
    for name in &mut state.extras_names {
        name.clear();
    }
    state.extras_vals.fill(0.0);
    Ok(())
}

/// Records `state.runtime_minutes` and calls [`test_suite_testhub_end`] when
/// `!state.restart_flag` (`test_suite_after_evolve` in
/// `star/job/test_suite_extras.inc:94-107`).
///
/// # Errors
/// Propagates [`test_suite_testhub_end`] I/O errors.
pub fn test_suite_after_evolve(
    model: &StarModel,
    state: &mut TesthubState,
    counters: &TesthubCounters,
    path: &Path,
) -> Result<(), StarError> {
    if !state.restart_flag {
        if let Some(t0) = state.start_time {
            state.runtime_minutes = t0.elapsed().as_secs_f64() / 60.0;
        }
        test_suite_testhub_end(model, state, counters, path)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// star/job/gyre_in_mesa_extras_{finish_step,set_velocities}.inc (4 routines)
// ---------------------------------------------------------------------------

/// One GYRE eigenmode passed into `process_mode_` callbacks
/// (`star/job/gyre_in_mesa_extras_finish_step.inc:84-175`,
/// `star/job/gyre_in_mesa_extras_set_velocities.inc:167-236`).
#[derive(Debug, Clone, PartialEq)]
pub struct GyreModeSummary {
    /// Radial/mixed mode order (`md% n_pg`).
    pub n_pg: i32,
    /// Real frequency component in $\mathrm{Hz}$ (`REAL(md% freq('HZ'))`).
    pub freq_hz: f64,
    /// Imaginary growth component in $\mathrm{s^{-1}}$ (`AIMAG(md% freq('HZ'))`).
    pub growth_per_s: f64,
    /// Dimensionless grid coordinate `x = r / R` (`gr% pt(k)% x`).
    pub grid_x: Vec<f64>,
    /// Complex radial displacement $\xi_r / R = (\mathrm{Re}, \mathrm{Im})$.
    pub xi_r: Vec<(f64, f64)>,
    /// Complex horizontal displacement $\xi_h / R = (\mathrm{Re}, \mathrm{Im})$.
    pub xi_h: Vec<(f64, f64)>,
    /// Differential work `dW / dx` (`md% dW_dx(k)`).
    pub dw_dx: Vec<f64>,
}

/// Unwired mode storage corresponding to `s% ixtra*_array` and
/// `s% xtra*_array` (`star/job/gyre_in_mesa_extras_finish_step.inc:45, 74,
/// 139-146`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GyreExtrasBuffers {
    /// Mode `n_pg` entries (`s% ixtra1_array`).
    pub ixtra1_array: Vec<i32>,
    /// Count of recorded modes (`s% ixtra3_array`).
    pub ixtra3_array: Vec<i32>,
    /// Growth rates (`s% xtra1_array`).
    pub xtra1_array: Vec<f64>,
    /// Frequencies (`s% xtra2_array`).
    pub xtra2_array: Vec<f64>,
    /// E-folding cycles `freq / (2 * pi * growth)` (`s% xtra3_array`).
    pub xtra3_array: Vec<f64>,
}

/// Abstract GYRE runner passed to `gyre_in_mesa_extras_*` hooks so unwired
/// `spyres-star` remains acyclic with `spyres-gyre`.
pub trait GyreInMesaRunner {
    /// Initializes GYRE from `inlist_path` (`gyre_init`).
    ///
    /// # Errors
    /// Returns [`StarError`] if initialization fails.
    fn init(&mut self, inlist_path: &str) -> Result<(), StarError>;

    /// Sets a named physical constant (`set_constant`).
    fn set_constant(&mut self, name: &str, value: f64);

    /// Sets a named directory constant (`set_constant('GYRE_DIR', ...)`).
    fn set_constant_str(&mut self, name: &str, value: &str);

    /// Uploads stellar `(global_data, point_data)` under `schema` (`set_model`).
    ///
    /// # Errors
    /// Returns [`StarError`] if GYRE model setup fails.
    fn set_model(
        &mut self,
        global_data: &[f64],
        point_data: &[Vec<f64>],
        schema: i32,
    ) -> Result<(), StarError>;

    /// Solves modes of spherical harmonic degree `mode_l` and feeds each mode to
    /// `cb` (`get_modes`).
    ///
    /// # Errors
    /// Returns [`StarError`] if mode finding fails.
    fn get_modes(
        &mut self,
        mode_l: i32,
        cb: &mut dyn FnMut(&GyreModeSummary) -> Result<(), StarError>,
    ) -> Result<(), StarError>;
}

/// Processes a single GYRE mode during `gyre_in_mesa_extras_finish_step`
/// (`gyre_in_mesa_extras_finish_step::process_mode_` in
/// `star/job/gyre_in_mesa_extras_finish_step.inc:82-176`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if mode grid arrays are mismatched or
/// `max_to_write` is negative (`#169`, `#1341`), or [`StarError::IoError`] if
/// eigenfunction output fails.
pub fn gyre_finish_process_mode(
    model: &StarModel,
    buffers: &mut GyreExtrasBuffers,
    md: &GyreModeSummary,
    num_written: &mut usize,
    output_dir: &Path,
) -> Result<(), StarError> {
    let max_raw = model.controls.x_integer_ctrl[1];
    if max_raw <= 0 {
        return Ok(());
    }
    let max_to_write = usize::try_from(max_raw).map_err(|_| {
        StarError::InvalidInput(format!(
            "gyre_finish_process_mode: invalid max_to_write={max_raw} (#169)"
        ))
    })?;
    if *num_written >= max_to_write {
        return Ok(());
    }
    *num_written += 1;

    let write_flag = model.controls.x_logical_ctrl[1];
    let growth = md.growth_per_s;
    let freq = md.freq_hz;
    let slot = *num_written - 1;
    if buffers.ixtra1_array.len() < *num_written {
        buffers.ixtra1_array.resize(*num_written, 0);
    }
    if buffers.xtra1_array.len() < *num_written {
        buffers.xtra1_array.resize(*num_written, 0.0);
    }
    if buffers.xtra2_array.len() < *num_written {
        buffers.xtra2_array.resize(*num_written, 0.0);
    }
    if buffers.xtra3_array.len() < *num_written {
        buffers.xtra3_array.resize(*num_written, 0.0);
    }
    buffers.ixtra1_array[slot] = md.n_pg;
    buffers.xtra1_array[slot] = growth;
    buffers.xtra2_array[slot] = freq;
    buffers.xtra3_array[slot] = if growth > 0.0 {
        freq / (2.0 * PI * growth)
    } else {
        -1.0
    };

    if write_flag {
        let n = md.grid_x.len();
        if md.xi_r.len() < n || md.xi_h.len() < n || md.dw_dx.len() < n {
            return Err(StarError::InvalidInput(String::from(
                "gyre_finish_process_mode: eigenfunction vectors shorter than \
                 grid (#169, #1341)",
            )));
        }
        let filename =
            format!("eigfunc.{}.{}.dat", model.model_number, md.n_pg);
        let text = eigfunc_file_text(
            &md.grid_x[..n],
            &md.xi_r[..n],
            &md.xi_h[..n],
            &md.dw_dx[..n],
        )?;
        fs::write(output_dir.join(&filename), text).map_err(|e| {
            StarError::IoError(format!(
                "gyre_finish_process_mode: failed to write '{filename}': {e}"
            ))
        })?;
    }
    Ok(())
}

/// Evaluates GYRE pulsation modes at step end when triggered by `x_integer_ctrl`
/// / `x_logical_ctrl` (`gyre_in_mesa_extras_finish_step` in
/// `star/job/gyre_in_mesa_extras_finish_step.inc:14-79`).
///
/// # Errors
/// Returns [`StarError`] if pulse-data extraction, GYRE execution, or output
/// writing fails.
pub fn gyre_in_mesa_extras_finish_step(
    model: &StarModel,
    buffers: &mut GyreExtrasBuffers,
    runner: &mut dyn GyreInMesaRunner,
    output_dir: &Path,
) -> Result<ExtrasDirective, StarError> {
    let step_interval = model.controls.x_integer_ctrl[0];
    let mode_l =
        i32::try_from(model.controls.x_integer_ctrl[2]).map_err(|_| {
            StarError::InvalidInput(String::from(
            "gyre_in_mesa_extras_finish_step: mode_l out of i32 range (#169)",
        ))
        })?;
    let call_gyre = if model.aux.step_hist.need_to_save_profiles_now
        && model.controls.x_logical_ctrl[0]
    {
        true
    } else if step_interval > 0 {
        let interval = usize::try_from(step_interval).map_err(|_| {
            StarError::InvalidInput(String::from(
                "gyre_in_mesa_extras_finish_step: bad step_interval (#169)",
            ))
        })?;
        model.model_number.is_multiple_of(interval)
    } else {
        false
    };

    if buffers.ixtra3_array.is_empty() {
        buffers.ixtra3_array.resize(1, 0);
    }
    buffers.ixtra3_array[0] = 0;

    if call_gyre {
        let ds = crate::pulse::pulse::get_pulse_data(
            model, "GYRE", false, false, false,
        )
        .map_err(|e| {
            StarError::InvalidInput(format!("star_get_pulse_data: {e}"))
        })?;
        let crate::pulse::pulse::PulseDataset::Gyre {
            global: global_data,
            point: point_data,
        } = ds
        else {
            unreachable!("GYRE branch returns PulseDataset::Gyre");
        };
        runner.set_model(
            &global_data,
            &point_data,
            model.controls.gyre_data_schema,
        )?;
        let mut num_written = 0_usize;
        let mut cb = |md: &GyreModeSummary| -> Result<(), StarError> {
            gyre_finish_process_mode(
                model,
                buffers,
                md,
                &mut num_written,
                output_dir,
            )
        };
        runner.get_modes(mode_l, &mut cb)?;
        buffers.ixtra3_array[0] =
            i32::try_from(num_written).unwrap_or(i32::MAX);
    }
    Ok(ExtrasDirective::KeepGoing)
}

/// Accumulator passed into [`gyre_vel_process_mode`]
/// (`star/job/gyre_in_mesa_extras_set_velocities.inc:25-32`).
#[derive(Debug, Clone)]
pub struct GyreVelCollect {
    /// Maximum modes captured (`modes = 3`).
    pub r: [Vec<f64>; 3],
    /// Radial eigenfunction `Re(xi_r)` per captured mode `1..=3`.
    pub v: [Vec<f64>; 3],
    /// Mode periods `1 / freq` per captured mode `1..=3`.
    pub period: [f64; 3],
    /// Number of written modes (`ipar(5)`).
    pub num_written: usize,
    /// Maximum modes to capture (`ipar(4)`).
    pub max_to_write: usize,
    /// Whether to write `eigfunc.<n_pg>.dat` (`ipar(3) == 1`).
    pub write_flag: bool,
}

impl Default for GyreVelCollect {
    fn default() -> Self {
        Self {
            r: [Vec::new(), Vec::new(), Vec::new()],
            v: [Vec::new(), Vec::new(), Vec::new()],
            period: [0.0; 3],
            num_written: 0,
            max_to_write: 3,
            write_flag: false,
        }
    }
}

/// Processes a single GYRE mode during `gyre_in_mesa_extras_set_velocities`
/// (`gyre_in_mesa_extras_set_velocities::process_mode_` in
/// `star/job/gyre_in_mesa_extras_set_velocities.inc:165-237`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `md.n_pg < 1` (`#169`, `#1341`
/// upstream g/f-mode OOB) or eigenfunction vector lengths mismatch, or
/// [`StarError::IoError`] if file output fails.
pub fn gyre_vel_process_mode(
    collect: &mut GyreVelCollect,
    md: &GyreModeSummary,
    output_dir: &Path,
) -> Result<(), StarError> {
    if collect.num_written >= collect.max_to_write {
        return Ok(());
    }
    collect.num_written += 1;
    if md.n_pg < 1 {
        return Err(StarError::InvalidInput(format!(
            "gyre_vel_process_mode: mode order n_pg={} < 1 would index \
             period(n_pg) OOB \
             (star/job/gyre_in_mesa_extras_set_velocities.inc:208-216; \
             #169, #1341)",
            md.n_pg
        )));
    }
    if md.n_pg > 3 {
        return Ok(());
    }
    let idx = usize::try_from(md.n_pg - 1).map_err(|_| {
        StarError::InvalidInput(String::from(
            "gyre_vel_process_mode: negative mode order (#169, #1341)",
        ))
    })?;
    let n = md.grid_x.len();
    if md.xi_r.len() < n || md.xi_h.len() < n || md.dw_dx.len() < n {
        return Err(StarError::InvalidInput(String::from(
            "gyre_vel_process_mode: eigenfunction vectors shorter than grid \
             (#169, #1341)",
        )));
    }
    if md.freq_hz == 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "gyre_vel_process_mode: zero frequency in 1/freq \
             (star/job/gyre_in_mesa_extras_set_velocities.inc:212; #169, #1341)",
        )));
    }
    collect.period[idx] = 1.0 / md.freq_hz;
    collect.r[idx].clone_from(&md.grid_x);
    collect.v[idx] = md.xi_r.iter().map(|&(re, _)| re).collect();

    if collect.write_flag {
        let filename = format!("eigfunc.{}.dat", md.n_pg);
        let text = eigfunc_file_text(
            &md.grid_x[..n],
            &md.xi_r[..n],
            &md.xi_h[..n],
            &md.dw_dx[..n],
        )?;
        fs::write(output_dir.join(&filename), text).map_err(|e| {
            StarError::IoError(format!(
                "gyre_vel_process_mode: failed to write '{filename}': {e}"
            ))
        })?;
    }
    Ok(())
}

/// Initializes GYRE linear-eigenmode velocities across `model`'s radial grid
/// when `!restart` (`gyre_in_mesa_extras_set_velocities` in
/// `star/job/gyre_in_mesa_extras_set_velocities.inc:10-149`).
///
/// # Errors
/// Returns [`StarError`] if pulse export, GYRE solving, cubic PM velocity
/// interpolation, or active `v_flag` / `u_flag` checks fail.
pub fn gyre_in_mesa_extras_set_velocities(
    model: &mut StarModel,
    restart: bool,
    mesa_dir: &str,
    runner: &mut dyn GyreInMesaRunner,
    output_dir: &Path,
) -> Result<(), StarError> {
    if restart {
        return Ok(());
    }
    let nz = model.nz;
    if nz == 0 || model.r.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "gyre_in_mesa_extras_set_velocities: empty or short model.r \
             (#169)",
        )));
    }

    runner.init("gyre.in")?;
    runner.set_constant("G_GRAVITY", spyres_const::STANDARD_CGRAV);
    runner.set_constant("C_LIGHT", spyres_const::CLIGHT);
    runner.set_constant("A_RADIATION", spyres_const::CRAD);
    runner.set_constant("M_SUN", spyres_const::M_SUN);
    runner.set_constant("R_SUN", spyres_const::R_SUN);
    runner.set_constant("L_SUN", spyres_const::L_SUN);
    runner.set_constant_str("GYRE_DIR", &format!("{mesa_dir}/gyre/gyre"));

    let ds =
        crate::pulse::pulse::get_pulse_data(model, "GYRE", false, false, false)
            .map_err(|e| {
                StarError::InvalidInput(format!("star_get_pulse_data: {e}"))
            })?;
    let crate::pulse::pulse::PulseDataset::Gyre {
        global: global_data,
        point: point_data,
    } = ds
    else {
        unreachable!("GYRE branch returns PulseDataset::Gyre");
    };
    let gyre_text = write_gyre_data(
        &global_data,
        &point_data,
        model.controls.gyre_data_schema,
    )
    .map_err(|e| StarError::IoError(format!("star_write_pulse_data: {e}")))?;
    fs::write(output_dir.join("gyre.data"), gyre_text).map_err(|e| {
        StarError::IoError(format!(
            "gyre_in_mesa_extras_set_velocities: write gyre.data: {e}"
        ))
    })?;

    runner.set_model(
        &global_data,
        &point_data,
        model.controls.gyre_data_schema,
    )?;

    let mut collect = GyreVelCollect {
        max_to_write: 3,
        write_flag: true,
        ..GyreVelCollect::default()
    };
    let mut cb = |md: &GyreModeSummary| -> Result<(), StarError> {
        gyre_vel_process_mode(&mut collect, md, output_dir)
    };
    runner.get_modes(0, &mut cb)?;

    let mode = if model.controls.x_ctrl[3] == 1.0 {
        1_usize
    } else if model.controls.x_ctrl[4] == 1.0 {
        2_usize
    } else if model.controls.x_ctrl[3] + model.controls.x_ctrl[4] == 0.0 {
        0_usize
    } else {
        return Err(StarError::InvalidInput(String::from(
            "cannot merge modes for starting velocities. pick 1. \
             (star/job/gyre_in_mesa_extras_set_velocities.inc:102-104)",
        )));
    };

    let nz_gyre = collect.r[mode].len();
    if nz_gyre == 0 {
        return Err(StarError::InvalidInput(String::from(
            "Failed to find requested mode for setting velocities \
             (star/job/gyre_in_mesa_extras_set_velocities.inc:108-111)",
        )));
    }
    let v_surf = collect.v[mode][nz_gyre - 1];
    let mut v1 = 1.0e5 / v_surf;
    if model.controls.x_ctrl[5] > 0.0 {
        v1 *= model.controls.x_ctrl[5];
    }

    let r_surf = model.r[0];
    let mut r_old = vec![0.0_f64; nz_gyre];
    let mut v_old = vec![0.0_f64; nz_gyre];
    for i in 0..nz_gyre {
        let k = nz_gyre - 1 - i;
        v_old[k] = v1 * collect.v[mode][i];
        r_old[k] = collect.r[mode][i] * r_surf;
    }
    let r_new = &model.r[..nz];
    let v_new = interpolate_vector_pm(&r_old, &v_old, r_new).map_err(|e| {
        StarError::InvalidInput(format!(
            "gyre_in_mesa_extras_set_velocities interpolate_vector_pm: {e}"
        ))
    })?;

    let nvar = model.layout.nvar_hydro;
    if model.controls.v_flag {
        let iv = model.layout.i_v.ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "gyre_in_mesa_extras_set_velocities: missing i_v slot (#169)",
            ))
        })?;
        for (k, &vn) in v_new.iter().enumerate() {
            model.xh[k * nvar + iv] = vn;
        }
    } else if model.controls.u_flag {
        let iu = model.layout.i_u.ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "gyre_in_mesa_extras_set_velocities: missing i_u slot (#169)",
            ))
        })?;
        for (k, &vn) in v_new.iter().enumerate() {
            model.xh[k * nvar + iu] = vn;
        }
    } else {
        return Err(StarError::InvalidInput(String::from(
            "set_gyre_linear_analysis failed to set velocities \
             (star/job/gyre_in_mesa_extras_set_velocities.inc:146)",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::inlist::runner::DefaultStarExtras;
    use spyres_chem::NuclideCatalog;

    fn mini_model(nz: usize) -> StarModel {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let ctrl = StarControls {
            u_flag: true,
            ..StarControls::default()
        };
        let mut m =
            StarModel::new(nz, vec![h1], StarJobControls::default(), ctrl);
        m.model_number = 10;
        m.mstar = spyres_const::M_SUN;
        m.xmstar = m.mstar;
        m.r_center = 1.0e8;
        m.m_center = 0.0;
        for k in 0..nz {
            let frac = 1.0 - (k as f64) / (nz as f64);
            m.dq[k] = 1.0 / (nz as f64);
            m.q[k] = frac;
            m.dm[k] = m.dq[k] * m.mstar;
            m.m[k] = frac * m.mstar;
            m.m_grav[k] = m.m[k];
            m.r[k] = 7.0e10 * (0.2 + 0.8 * frac);
            m.rmid[k] = 0.99 * m.r[k];
            m.peos[k] = 1.0e10 * (1.0 + k as f64);
            m.ln_peos[k] = spyres_math::log(m.peos[k]);
            m.rho[k] = 1.0e-3 * (1.0 + k as f64);
            m.lnd[k] = spyres_math::log(m.rho[k]);
            m.t[k] = 1.0e5 * (1.0 + k as f64);
            m.ln_t[k] = spyres_math::log(m.t[k]);
            m.csound[k] = 1.0e7;
            m.lum[k] = 3.8e33;
            m.chi_rho[k] = 1.0;
            m.chi_t[k] = 1.0;
            m.cp[k] = 1.0e8;
            m.gamma1[k] = 5.0 / 3.0;
            m.grada[k] = 0.4;
            m.gradt[k] = 0.4;
            m.mu[k] = 1.0;
            m.grav[k] = 1.0e4;
            m.cgrav[k] = 6.67430e-8;
            m.opacity[k] = 1.0;
            m.brunt_n2[k] = 1.0e-6;
            m.xa[k] = 1.0;
        }
        m.photosphere = Some(crate::io::report::PhotosphereInfo {
            r_cm: 7.0e10,
            l_erg: 3.8e33,
            r_rsun: 1.0,
            m_msun: 1.0,
            v_cm_s: 0.0,
            l_lsun: 1.0,
            t_phot: 5800.0,
            black_body_t: 5800.0,
            csound: 1.0e6,
            opacity: 1.0,
            logg: 4.44,
            column_density: Some(1.0),
            cell_k_1based: 1,
        });
        m.set_dm_bar();
        m.pack_xh();
        m
    }

    #[test]
    fn standard_and_testhub_extras_smoke() {
        let mut m = mini_model(4);
        let mut def = DefaultStarExtras;
        extras_controls(&mut def, &mut m).expect("controls");
        extras_startup(&mut def, &mut m, false).expect("startup");
        assert_eq!(
            extras_start_step(&mut def, &mut m),
            ExtrasDirective::KeepGoing
        );
        assert_eq!(
            extras_check_model(&mut def, &mut m),
            ExtrasDirective::KeepGoing
        );
        assert_eq!(how_many_extra_history_columns(&m), 0);
        assert_eq!(how_many_extra_profile_columns(&m), 0);
        assert_eq!(how_many_extra_history_header_items(&m), 0);
        assert_eq!(how_many_extra_profile_header_items(&m), 0);
        assert!(data_for_extra_history_columns(&m, &mut [], &mut []).is_ok());
        assert!(data_for_extra_profile_columns(&m, &mut [], &mut []).is_ok());
        assert!(
            data_for_extra_history_header_items(&m, &mut [], &mut []).is_ok()
        );
        assert!(
            data_for_extra_profile_header_items(&m, &mut [], &mut []).is_ok()
        );
        assert_eq!(
            extras_finish_step(&mut def, &mut m),
            ExtrasDirective::KeepGoing
        );
        extras_after_evolve(&mut def, &mut m).expect("after evolve");

        let mut term = super::super::star_work_run::tests::TerminatingExtras;
        let _ = extras_check_model(&mut term, &mut m);
        assert_eq!(
            m.aux.step_hist.termination_code.as_deref(),
            Some("extras_check_model")
        );
        let _ = extras_finish_step(&mut term, &mut m);
        assert_eq!(
            m.aux.step_hist.termination_code.as_deref(),
            Some("extras_finish_step")
        );

        let dir = std::env::temp_dir().join(format!(
            "spyres_testhub_smoke_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let yml = dir.join("testhub.yml");
        let mut state = TesthubState::default();
        test_suite_startup(&m, &mut state, false, &yml).expect("startup");
        state.extras_names[0] = String::from("custom_metric");
        state.extras_vals[0] = 3.25;
        let counters = TesthubCounters {
            total_steps_finished: 5,
            total_step_retries: 1,
            total_step_redos: 0,
            total_num_solver_calls_made: 6,
            total_num_solver_calls_converged: 5,
        };
        test_suite_after_evolve(&m, &mut state, &counters, &yml)
            .expect("after evolve");
        let content = fs::read_to_string(&yml).expect("read testhub.yml");
        assert!(content.contains("log_rel_run_E_err:"));
        assert!(content.contains("extra_testhub_names:"));
        assert!(content.contains("custom_metric"));
        let _ = fs::remove_dir_all(&dir);
    }

    struct StubGyreRunner {
        modes: Vec<GyreModeSummary>,
    }

    impl GyreInMesaRunner for StubGyreRunner {
        fn init(&mut self, _inlist_path: &str) -> Result<(), StarError> {
            Ok(())
        }

        fn set_constant(&mut self, _name: &str, _value: f64) {}

        fn set_constant_str(&mut self, _name: &str, _value: &str) {}

        fn set_model(
            &mut self,
            _global_data: &[f64],
            _point_data: &[Vec<f64>],
            _schema: i32,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn get_modes(
            &mut self,
            _mode_l: i32,
            cb: &mut dyn FnMut(&GyreModeSummary) -> Result<(), StarError>,
        ) -> Result<(), StarError> {
            for md in &self.modes {
                cb(md)?;
            }
            Ok(())
        }
    }

    #[test]
    fn gyre_in_mesa_extras_finish_and_velocities_smoke() {
        let mut m = mini_model(4);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.x_integer_ctrl[0] = 10;
            ctl_mut.x_integer_ctrl[1] = 2;
            ctl_mut.x_logical_ctrl[1] = true;
            ctl_mut.x_ctrl[5] = 0.5;
        }).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "spyres_gyre_inc_smoke_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).expect("mkdir");

        let mut runner = StubGyreRunner {
            modes: vec![GyreModeSummary {
                n_pg: 1,
                freq_hz: 1.0e-4,
                growth_per_s: 1.0e-6,
                grid_x: vec![0.1, 0.4, 0.7, 1.0],
                xi_r: vec![(0.1, 0.0), (0.3, 0.0), (0.6, 0.0), (1.0, 0.0)],
                xi_h: vec![(0.0, 0.0); 4],
                dw_dx: vec![0.0; 4],
            }],
        };

        let mut buffers = GyreExtrasBuffers::default();
        assert_eq!(
            gyre_in_mesa_extras_finish_step(
                &m,
                &mut buffers,
                &mut runner,
                &dir
            )
            .expect("finish_step"),
            ExtrasDirective::KeepGoing
        );
        assert_eq!(buffers.ixtra3_array[0], 1);
        assert_eq!(buffers.ixtra1_array[0], 1);
        assert!(dir.join("eigfunc.10.1.dat").is_file());

        gyre_in_mesa_extras_set_velocities(
            &mut m,
            false,
            ".",
            &mut runner,
            &dir,
        )
        .expect("set_velocities");
        let iu = m.layout.i_u.expect("i_u");
        assert!((m.xh[iu] - 0.5e5).abs() < 1.0e-6);
        assert!(dir.join("gyre.data").is_file());
        assert!(dir.join("eigfunc.1.dat").is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
