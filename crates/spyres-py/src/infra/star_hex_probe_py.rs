// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex test-suite probe for `star` (`#1887`; Refs `#140`).

use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{DAYYER, SECYER};
use spyres_math::{math_init, with_numerics_mode, NumericsMode};
use spyres_star::io::history::{
    evaluate_star_history_row_with_ctx, parse_star_history_columns,
};
use spyres_star::io::report::{
    center_avg_x_by_name, resolve_iso_slot, safe_log10, surface_avg_x_by_name,
    StepReportContext,
};
use spyres_star::state::case_staging::TempCaseStaging;
use spyres_star::{
    run_test_suite_case_with_extras, ExtrasDirective, InlistLoadOptions,
    StarError, StarExtras, StarLogsOptions, StarModel,
};

/// Ordered `SUMMARY_COLUMNS` matching `crates/spyres-star/src/io/terminal.rs`
/// (`output_terminal_summary`, `star/private/do_one_utils.f90:249-441`).
const SUMMARY_COLUMNS: [&str; 28] = [
    "log_max_T",
    "Teff",
    "log_LH",
    "lg_Lnuc_tot",
    "star_mass",
    "H_rich",
    "N_cntr",
    "eta_cntr",
    "time_step",
    "log_center_T",
    "log_R",
    "log_LHe",
    "lg_Lneu",
    "lg_Mdot",
    "He_core",
    "He_cntr",
    "O_cntr",
    "gam_cntr",
    "star_age",
    "log_center_Rho",
    "log_L",
    "log_LZ",
    "lg_Lphoto",
    "lg_Dsurf",
    "CO_core",
    "C_cntr",
    "Ne_cntr",
    "Si_cntr",
];

fn eval_scaled_time_and_age(
    model: &StarModel,
    raw_age: f64,
    raw_dt: f64,
) -> (f64, f64) {
    let o = &model.controls.output;
    let mut age = raw_age;
    match o.terminal_show_age_units.trim_end() {
        "seconds" | "secs" => age *= SECYER,
        "days" => age *= DAYYER,
        _ => {}
    }
    let mut time_step = raw_dt;
    match o.terminal_show_timestep_units.trim_end() {
        "seconds" | "secs" => time_step *= SECYER,
        "days" => time_step *= DAYYER,
        _ => {}
    }
    if o.terminal_show_log_age {
        age = safe_log10(age);
    }
    if o.terminal_show_log_dt {
        time_step = safe_log10(time_step);
    }
    (age, time_step)
}

fn append_terminal_summary_values(
    model: &StarModel,
    out: &mut Vec<f64>,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "star_test_suite_values: model has no zones",
        )));
    }
    let ctx = StepReportContext::compute_checked(model)?;
    let list = SUMMARY_COLUMNS.join("\n");
    let specs = parse_star_history_columns(&list, None, model)?;
    let cells = evaluate_star_history_row_with_ctx(model, &specs, &ctx)?;
    let f = |name: &str| -> f64 {
        let idx = SUMMARY_COLUMNS.iter().position(|n| *n == name).unwrap_or(0);
        cells[idx].1.as_f64()
    };

    let (age, time_step) =
        eval_scaled_time_and_age(model, f("star_age"), f("time_step"));
    let v = if model.controls.u_flag {
        model.u[0]
    } else if model.controls.v_flag {
        model.v[0]
    } else {
        0.0
    };
    let vsurf_div_csound = v / model.csound[0];
    let surface_he3 = surface_avg_x_by_name(model, "he3");
    let surface_he4 = surface_avg_x_by_name(model, "he4");
    let center_h1 = center_avg_x_by_name(model, "h1")?;
    let surface_h1 = surface_avg_x_by_name(model, "h1");

    // Line 1 (`star/private/do_one_utils.f90:340-352`, 10 values).
    out.extend_from_slice(&[
        f("log_max_T"),
        model.teff,
        f("log_LH"),
        f("lg_Lnuc_tot"),
        f("star_mass"),
        f("H_rich"),
        center_h1,
        f("N_cntr"),
        surface_he3 + surface_he4,
        model.eta[nz - 1],
    ]);

    // Line 2 (`star/private/do_one_utils.f90:370-382`, 11 values).
    let mut tmp2 = f_max_mesa(
        0.0,
        f_min_mesa(1.0, 1.0 - (surface_h1 + surface_he3 + surface_he4)),
    );
    if model.controls.initial_z < 1.0e-5 {
        tmp2 = safe_log10(tmp2);
    }
    out.extend_from_slice(&[
        time_step,
        f("log_center_T"),
        f("log_R"),
        f("log_LHe"),
        f("lg_Lneu"),
        f("lg_Mdot"),
        f("He_core"),
        f("He_cntr"),
        f("O_cntr"),
        tmp2,
        model.gam[nz - 1],
    ]);

    // Line 3 (`star/private/do_one_utils.f90:416-428`, 11 values).
    let has_si28 =
        resolve_iso_slot(model, "si28").is_ok_and(|(_, slot)| slot.is_some());
    let tmp3 = if has_si28 {
        f("Si_cntr")
    } else {
        let center_he3 = center_avg_x_by_name(model, "he3")?;
        let center_he4 = center_avg_x_by_name(model, "he4")?;
        1.0 - (center_h1 + center_he3 + center_he4)
    };
    out.extend_from_slice(&[
        age,
        f("log_center_Rho"),
        f("log_L"),
        f("log_LZ"),
        f("lg_Lphoto"),
        f("lg_Dsurf"),
        f("CO_core"),
        f("C_cntr"),
        f("Ne_cntr"),
        tmp3,
        vsurf_div_csound,
    ]);
    Ok(())
}

struct TerminalHexRecorder {
    values: Vec<f64>,
}

impl TerminalHexRecorder {
    fn new() -> Self {
        Self {
            values: Vec::with_capacity(386),
        }
    }
}

impl StarExtras for TerminalHexRecorder {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        // Record `compare_to_target` values before the step summary on stop
        // (`star/private/do_one_utils.f90:1445`).
        if model.aux.step_hist.termination_code.as_deref() == Some("max_age")
            && model.controls.max_age > 0.0
            && model.star_age >= model.controls.max_age
        {
            self.values
                .extend_from_slice(&[model.star_age, model.controls.max_age]);
        }
        let ti = model.controls.output.terminal_interval;
        if usize::try_from(ti)
            .is_ok_and(|n| n > 0 && model.model_number.is_multiple_of(n))
        {
            if let Err(err) =
                append_terminal_summary_values(model, &mut self.values)
            {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        // Final terminal summary emitted at termination (`after_evolve_loop`).
        append_terminal_summary_values(model, &mut self.values)
    }
}

/// Runs MESA `star/test` in `NumericsMode::Strict` and returns the 386 raw
/// IEEE-754 `f64` console outputs (`do_one_utils.f90:352,382,428,1445`,
/// `#1887`; Refs `#140`).
#[pyfunction]
pub fn star_test_suite_values(
    py: Python<'_>,
    mesa_test_inputs_dir: &str,
) -> PyResult<Vec<f64>> {
    let case_dir = Path::new(mesa_test_inputs_dir).join("star/test");
    py.detach(move || {
        with_numerics_mode(
            NumericsMode::Strict,
            || -> Result<Vec<f64>, String> {
                math_init();
                let staging = TempCaseStaging::new_temp_copy(&case_dir)
                    .map_err(|e| e.to_string())?;
                let hist_path = staging.staged_dir.join("_probe_history.data");
                let logs_opts =
                    StarLogsOptions::from_target(&hist_path, false, true, false);
                let mut recorder = TerminalHexRecorder::new();
                run_test_suite_case_with_extras(
                    &staging.staged_dir,
                    true,
                    None,
                    false,
                    logs_opts,
                    InlistLoadOptions::default(),
                    &mut recorder,
                )
                .map_err(|e| format!("star/test hex probe failed: {e}"))?;
                Ok(recorder.values)
            },
        )
    })
    .map_err(PyValueError::new_err)
}

/// Registers Level-2 exact-hex test-suite probe bindings for `star`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(star_test_suite_values, m)?)?;
    Ok(())
}
