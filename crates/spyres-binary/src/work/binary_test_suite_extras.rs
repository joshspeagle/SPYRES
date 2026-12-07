// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/job/binary_test_suite_extras.inc`
//! (`test_suite_testhub_start`, `test_suite_testhub_end`,
//! `write_testhub_extras`, `test_suite_startup`, `test_suite_after_evolve`).

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use spyres_autodiff::f_max_mesa;
use spyres_math::safe_log10;
use spyres_star::pulse::write::fortran_1pe;
use spyres_star::{StarError, StarModel};

use crate::system::system::BinarySystem;

/// Maximum user-defined `testhub_extras` entries matching upstream
/// `NUM_TESTHUB_EXTRAS` (`binary/job/binary_test_suite_extras_def.inc`).
pub const NUM_TESTHUB_EXTRAS: usize = 10;

/// Per-star step/solver counter snapshot fields written to `testhub.yml` when
/// supplied alongside [`BinarySystem`] (`binary_test_suite_extras.inc:52-74`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StarTesthubCounters {
    /// Completed stellar evolutionary steps (`total_steps_finished`).
    pub total_steps_finished: usize,
    /// Cumulative stellar step retries (`total_step_retries`).
    pub total_step_retries: usize,
    /// Cumulative stellar step redos (`total_step_redos`).
    pub total_step_redos: usize,
    /// Cumulative converged Henyey solver calls (`total_num_solver_calls_converged`).
    pub total_num_solver_calls_converged: usize,
}

/// Persistent `test_suite_testhub` state across startup and post-evolve
/// (`binary/job/binary_test_suite_extras_def.inc` +
/// `binary/job/binary_test_suite_extras.inc`).
#[derive(Debug, Clone)]
pub struct BinaryTesthubState {
    /// Wall-clock start instant (`test_suite_time0`).
    pub start_instant: Option<Instant>,
    /// Elapsed runtime in minutes (`test_suite_runtime`).
    pub test_suite_runtime_minutes: f64,
    /// Whether the stage started from a photo restart (`test_suite_restart_flag`).
    pub test_suite_restart_flag: bool,
    /// Custom `testhub` metric names (`testhub_extras_names`).
    pub testhub_extras_names: [String; NUM_TESTHUB_EXTRAS],
    /// Custom `testhub` metric values (`testhub_extras_vals`).
    pub testhub_extras_vals: [f64; NUM_TESTHUB_EXTRAS],
    /// Optional per-star counters for `[star1, star2]`.
    pub star_counters: [StarTesthubCounters; 2],
}

impl Default for BinaryTesthubState {
    fn default() -> Self {
        Self {
            start_instant: None,
            test_suite_runtime_minutes: 0.0,
            test_suite_restart_flag: false,
            testhub_extras_names: std::array::from_fn(|_| String::new()),
            testhub_extras_vals: [0.0; NUM_TESTHUB_EXTRAS],
            star_counters: [StarTesthubCounters::default(); 2],
        }
    }
}

/// Ensures `testhub.yml` exists (opened in append mode and closed immediately)
/// (`test_suite_testhub_start`,
/// `binary/job/binary_test_suite_extras.inc:1-13`).
///
/// # Errors
/// Returns [`StarError::IoError`] if opening `testhub.yml` fails.
pub fn test_suite_testhub_start(
    _sys: &BinarySystem,
    testhub_path: &Path,
) -> Result<(), StarError> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(testhub_path)
        .map_err(|e| {
            StarError::IoError(format!(
                "test_suite_testhub_start failed opening {}: {e}",
                testhub_path.display()
            ))
        })?;
    Ok(())
}

/// Formats `extra_testhub_names` and `extra_testhub_vals` YAML sections
/// (`write_testhub_extras`, `binary/job/binary_test_suite_extras.inc:84-101`).
#[must_use]
pub fn write_testhub_extras(state: &BinaryTesthubState) -> String {
    let mut out = String::new();
    for i in 0..NUM_TESTHUB_EXTRAS {
        let name = state.testhub_extras_names[i].trim();
        if name.is_empty() {
            break;
        }
        if i == 0 {
            let _ = writeln!(out, "{:6}extra_testhub_names:", "");
        }
        let _ = writeln!(out, "{:12}- '{name}'", "");
    }
    for i in 0..NUM_TESTHUB_EXTRAS {
        let name = state.testhub_extras_names[i].trim();
        if name.is_empty() {
            break;
        }
        if i == 0 {
            let _ = writeln!(out, "{:6}extra_testhub_vals:", "");
        }
        let _ = writeln!(
            out,
            "{:12}- {}",
            "",
            fortran_1pe(state.testhub_extras_vals[i], 26, 16, None)
        );
    }
    out
}

/// Formats and appends the binary `testhub.yml` report block
/// (`test_suite_testhub_end`, `binary/job/binary_test_suite_extras.inc:16-81`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `star 1` is absent or appending to
/// `testhub.yml` fails.
pub fn test_suite_testhub_end(
    sys: &BinarySystem,
    state: &BinaryTesthubState,
    testhub_path: &Path,
) -> Result<(), StarError> {
    let s1: &StarModel = sys.star_ref(1).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "test_suite_testhub_end requires star 1",
        ))
    })?;
    let val1 = if s1.aux.step_hist.total_energy_end == 0.0 {
        -99.0
    } else {
        safe_log10(
            (s1.aux.cumulative_energy_error
                / s1.aux.step_hist.total_energy_end)
                .abs(),
        )
    };
    let val2 = if sys.controls.evolve_both_stars {
        if let Some(s2) = sys.star_ref(2) {
            if s2.aux.step_hist.total_energy_end == 0.0 {
                -99.0
            } else {
                safe_log10(
                    (s2.aux.cumulative_energy_error
                        / s2.aux.step_hist.total_energy_end)
                        .abs(),
                )
            }
        } else {
            -99.0
        }
    } else {
        -99.0
    };

    let c1 = state.star_counters[0];
    let c2 = state.star_counters[1];
    let (
        steps,
        retries,
        redos,
        solver_calls_made,
        solver_calls_failed,
        solver_iterations,
    ) = if sys.controls.evolve_both_stars {
        let s2_calls =
            sys.star_ref(2).map_or(0, |s2| s2.total_num_solver_calls);
        let s2_iters = sys
            .star_ref(2)
            .map_or(0, |s2| s2.total_num_solver_iterations);
        (
            c1.total_steps_finished.max(c2.total_steps_finished),
            c1.total_step_retries + c2.total_step_retries,
            c1.total_step_redos + c2.total_step_redos,
            s1.total_num_solver_calls + s2_calls,
            s1.total_num_solver_calls
                .saturating_sub(c1.total_num_solver_calls_converged)
                + s2_calls.saturating_sub(c2.total_num_solver_calls_converged),
            s1.total_num_solver_iterations + s2_iters,
        )
    } else {
        (
            c1.total_steps_finished,
            c1.total_step_retries,
            c1.total_step_redos,
            s1.total_num_solver_calls,
            s1.total_num_solver_calls
                .saturating_sub(c1.total_num_solver_calls_converged),
            s1.total_num_solver_iterations,
        )
    };

    let mut block = String::new();
    let _ = writeln!(
        block,
        "{:6}runtime_minutes: {:6.2}",
        "", state.test_suite_runtime_minutes
    );
    let _ = writeln!(block, "{:6}model_number: {:12}", "", s1.model_number);
    let _ = writeln!(
        block,
        "{:6}star_age: {}",
        "",
        fortran_1pe(s1.star_age, 26, 16, None)
    );
    let _ = writeln!(block, "{:6}num_retries: {:12}", "", s1.num_retries);
    let _ = writeln!(
        block,
        "{:6}log_rel_run_E_err: {:26.16}",
        "",
        f_max_mesa(val1, val2)
    );
    let _ = writeln!(block, "{:6}steps: {:12}", "", steps);
    let _ = writeln!(block, "{:6}retries: {:12}", "", retries);
    let _ = writeln!(block, "{:6}redos: {:12}", "", redos);
    let _ =
        writeln!(block, "{:6}solver_calls_made: {:12}", "", solver_calls_made);
    let _ = writeln!(
        block,
        "{:6}solver_calls_failed: {:12}",
        "", solver_calls_failed
    );
    let _ =
        writeln!(block, "{:6}solver_iterations: {:12}", "", solver_iterations);
    block.push_str(&write_testhub_extras(state));

    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(testhub_path)
        .map_err(|e| {
            StarError::IoError(format!(
                "test_suite_testhub_end failed opening {}: {e}",
                testhub_path.display()
            ))
        })?;
    f.write_all(block.as_bytes()).map_err(|e| {
        StarError::IoError(format!("test_suite_testhub_end write failed: {e}"))
    })
}

/// Records start timestamp, clears `testhub_extras_*`, and touches
/// `testhub.yml` when `!restart`
/// (`test_suite_startup`, `binary/job/binary_test_suite_extras.inc:104-115`).
///
/// # Errors
/// Propagates I/O errors from [`test_suite_testhub_start`].
pub fn test_suite_startup(
    sys: &BinarySystem,
    state: &mut BinaryTesthubState,
    restart: bool,
    testhub_path: &Path,
) -> Result<(), StarError> {
    state.start_instant = Some(Instant::now());
    state.test_suite_restart_flag = restart;
    if !restart {
        test_suite_testhub_start(sys, testhub_path)?;
    }
    for slot in &mut state.testhub_extras_names {
        slot.clear();
    }
    state.testhub_extras_vals.fill(0.0);
    Ok(())
}

/// Computes elapsed runtime and appends the `testhub.yml` footer when
/// `!restart`
/// (`test_suite_after_evolve`,
/// `binary/job/binary_test_suite_extras.inc:118-131`).
///
/// # Errors
/// Propagates I/O or validation errors from [`test_suite_testhub_end`].
pub fn test_suite_after_evolve(
    sys: &BinarySystem,
    state: &mut BinaryTesthubState,
    testhub_path: &Path,
) -> Result<(), StarError> {
    if !state.test_suite_restart_flag {
        let elapsed_min = state
            .start_instant
            .map_or(0.0, |t0| t0.elapsed().as_secs_f64() / 60.0);
        state.test_suite_runtime_minutes = elapsed_min;
        test_suite_testhub_end(sys, state, testhub_path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        test_suite_after_evolve, test_suite_startup, test_suite_testhub_end,
        test_suite_testhub_start, write_testhub_extras, BinaryTesthubState,
    };
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_binary_test_suite_extras_testhub() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);
        let tmp = std::env::temp_dir().join("spyres_binary_testhub_smoke.yml");
        let _ = std::fs::remove_file(&tmp);

        let mut state = BinaryTesthubState::default();
        test_suite_startup(&sys, &mut state, false, &tmp).unwrap();
        test_suite_testhub_start(&sys, &tmp).unwrap();
        state.testhub_extras_names[0] = String::from("final_period");
        state.testhub_extras_vals[0] = 3.25;
        let yaml_extra = write_testhub_extras(&state);
        assert!(yaml_extra.contains("final_period"));
        test_suite_testhub_end(&sys, &state, &tmp).unwrap();
        test_suite_after_evolve(&sys, &mut state, &tmp).unwrap();

        let body = std::fs::read_to_string(&tmp).unwrap();
        assert!(body.contains("log_rel_run_E_err:"));
        assert!(body.contains("extra_testhub_vals:"));
        let _ = std::fs::remove_file(&tmp);
    }
}
