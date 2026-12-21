// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-astero` `&astero_search_controls` parsing and
//! optimization drivers (Nelder-Mead simplex, Powell BOBYQA quadratic trust
//! region, and Cartesian parameter scans).

use std::path::Path;

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use spyres_astero::{
    parse_astero_search_controls_with_options, scan_cartesian_grid,
    try_bobyqa_minimize, try_simplex_minimize_with_options,
};
use spyres_star::{InlistLoadOptions, StarError};

use crate::star::star_helpers_py::to_py_err;

fn call_py_objective_res(
    py: Python<'_>,
    objective: &Bound<'_, PyAny>,
    x: &[f64],
    err_slot: &mut Option<PyErr>,
) -> Result<f64, StarError> {
    if err_slot.is_some() {
        return Err(StarError::InvalidInput("callback failed".to_owned()));
    }
    let arg = PyArray1::from_slice(py, x);
    match objective.call1((arg,)).and_then(|res| res.extract::<f64>()) {
        Ok(val) => Ok(val),
        Err(err) => {
            *err_slot = Some(err);
            Err(StarError::InvalidInput("callback failed".to_owned()))
        }
    }
}

fn call_py_objective(
    py: Python<'_>,
    objective: &Bound<'_, PyAny>,
    x: &[f64],
    err_slot: &mut Option<PyErr>,
) -> f64 {
    call_py_objective_res(py, objective, x, err_slot).unwrap_or(1.0e99)
}

fn validate_bounds_inputs(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    context: &str,
) -> PyResult<()> {
    if x_first.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{context} requires at least one parameter"
        )));
    }
    if x_first.len() != x_lower.len() || x_first.len() != x_upper.len() {
        return Err(PyValueError::new_err(format!(
            "{context}: x_first ({}), x_lower ({}), and x_upper ({}) must have equal length",
            x_first.len(),
            x_lower.len(),
            x_upper.len()
        )));
    }
    for i in 0..x_first.len() {
        if !x_first[i].is_finite()
            || !x_lower[i].is_finite()
            || !x_upper[i].is_finite()
            || x_lower[i] > x_upper[i]
        {
            return Err(PyValueError::new_err(format!(
                "{context}: invalid or inverted bounds at index {i}"
            )));
        }
    }
    Ok(())
}

fn optimizer_result_dict<'py>(
    py: Python<'py>,
    x_best: Vec<f64>,
    f_best: f64,
    num_evals: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("x_best", PyArray1::from_vec(py, x_best))?;
    d.set_item("f_best", f_best)?;
    d.set_item("num_evals", num_evals)?;
    Ok(d)
}
/// Parses `&astero_search_controls` in `case_dir` into a dictionary
/// (`astero/private/astero_run_support.f90:70-155`).
#[pyfunction]
#[pyo3(signature = (case_dir, allow_unsupported_controls=false))]
pub fn astero_parse_search_controls<'py>(
    py: Python<'py>,
    case_dir: &str,
    allow_unsupported_controls: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let ctrl = parse_astero_search_controls_with_options(
        Path::new(case_dir),
        load_opts,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("oscillation_code", ctrl.oscillation_code)?;
    d.set_item("delta_nu", ctrl.delta_nu)?;
    d.set_item("nu_max", ctrl.nu_max)?;
    d.set_item("correction_scheme", ctrl.correction_scheme)?;
    d.set_item("correction_b", ctrl.correction_b)?;
    d.set_item("correction_factor", ctrl.correction_factor)?;
    d.set_item("nu_lower_factor", ctrl.nu_lower_factor)?;
    d.set_item("nu_upper_factor", ctrl.nu_upper_factor)?;
    d.set_item("iscan_factor", ctrl.iscan_factor.to_vec())?;
    d.set_item("nl", ctrl.nl.to_vec())?;
    d.set_item("freq_target", ctrl.freq_target.to_vec())?;
    d.set_item("freq_sigma", ctrl.freq_sigma.to_vec())?;
    d.set_item("l0_n_obs", ctrl.l0_n_obs)?;
    d.set_item("add_atmosphere", ctrl.add_atmosphere)?;
    d.set_item("keep_surface_point", ctrl.keep_surface_point)?;
    d.set_item("add_center_point", ctrl.add_center_point)?;
    d.set_item("do_redistribute_mesh", ctrl.do_redistribute_mesh)?;
    Ok(d)
}
/// Minimizes `objective(x_vec) -> float` via Nelder-Mead (`mod_simplex.f90`).
#[pyfunction]
pub fn astero_nelder_mead_minimize<'py>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    x_first: Vec<f64>,
    x_lower: Vec<f64>,
    x_upper: Vec<f64>,
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
) -> PyResult<Bound<'py, PyDict>> {
    validate_bounds_inputs(
        &x_first,
        &x_lower,
        &x_upper,
        "astero_nelder_mead_minimize",
    )?;
    let mut cb_err: Option<PyErr> = None;
    let res = try_simplex_minimize_with_options(
        &x_first,
        &x_lower,
        &x_upper,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        true,
        false,
        107_461_921,
        |x| call_py_objective_res(py, objective, x, &mut cb_err),
    );
    if let Some(err) = cb_err {
        return Err(err);
    }
    let (x_best, f_best, evals) =
        res.map_err(|e| PyValueError::new_err(e.to_string()))?;
    optimizer_result_dict(py, x_best, f_best, evals)
}

/// Minimizes `objective(x_vec) -> float` via Powell's quadratic trust-region.
#[pyfunction]
pub fn astero_powell_quadratic_minimize<'py>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    x_first: Vec<f64>,
    x_lower: Vec<f64>,
    x_upper: Vec<f64>,
    max_evals: usize,
    rhobeg: f64,
    rhoend: f64,
) -> PyResult<Bound<'py, PyDict>> {
    validate_bounds_inputs(
        &x_first,
        &x_lower,
        &x_upper,
        "astero_powell_quadratic_minimize",
    )?;
    if !rhobeg.is_finite()
        || rhobeg <= 0.0
        || !rhoend.is_finite()
        || rhoend <= 0.0
    {
        return Err(PyValueError::new_err(
            "rhobeg and rhoend must be finite and strictly positive",
        ));
    }
    let mut cb_err: Option<PyErr> = None;
    let res = try_bobyqa_minimize(
        &x_first,
        &x_lower,
        &x_upper,
        max_evals,
        rhobeg,
        rhoend,
        |x| call_py_objective_res(py, objective, x, &mut cb_err),
    );
    if let Some(err) = cb_err {
        return Err(err);
    }
    let (x_best, f_best, evals) =
        res.map_err(|e| PyValueError::new_err(e.to_string()))?;
    optimizer_result_dict(py, x_best, f_best, evals)
}

/// Scans a Cartesian parameter grid using `objective(x_vec) -> float`.
#[pyfunction]
pub fn astero_scan_cartesian_grid<'py>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    x_lower: Vec<f64>,
    x_upper: Vec<f64>,
    x_delta: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if x_lower.is_empty() {
        return Err(PyValueError::new_err(
            "astero_scan_cartesian_grid requires at least one parameter",
        ));
    }
    if x_lower.len() != x_upper.len() || x_lower.len() != x_delta.len() {
        return Err(PyValueError::new_err(
            "x_lower, x_upper, and x_delta must have equal length",
        ));
    }
    for i in 0..x_lower.len() {
        if !x_lower[i].is_finite()
            || !x_upper[i].is_finite()
            || !x_delta[i].is_finite()
            || x_lower[i] > x_upper[i]
            || (x_upper[i] > x_lower[i] && x_delta[i] <= 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "invalid scan grid bounds or step at index {i}"
            )));
        }
    }
    let mut cb_err: Option<PyErr> = None;
    let (x_best, f_best, _, all_vals) =
        scan_cartesian_grid(&x_lower, &x_upper, &x_delta, |x| {
            call_py_objective(py, objective, x, &mut cb_err)
        });
    if let Some(err) = cb_err {
        return Err(err);
    }
    let d = optimizer_result_dict(py, x_best, f_best, all_vals.len())?;
    d.set_item("all_values", PyArray1::from_vec(py, all_vals))?;
    Ok(d)
}

/// Registers `astero` search-control parser and optimizer bindings on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(astero_parse_search_controls, m)?)?;
    m.add_function(wrap_pyfunction!(astero_nelder_mead_minimize, m)?)?;
    m.add_function(wrap_pyfunction!(astero_powell_quadratic_minimize, m)?)?;
    m.add_function(wrap_pyfunction!(astero_scan_cartesian_grid, m)?)?;
    Ok(())
}
