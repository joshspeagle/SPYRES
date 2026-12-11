// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-star` stellar pulsation grid builders, pulse
//! file exporters (`GYRE`, `FGONG`, `OSC`, `GSM`, `SAIO`, `CAFEIN`, `GR1D`),
//! `GYRE`/`ADIPLS` mode solvers, and `STELLA` radiation-hydrodynamics export.

use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_star::{
    build_pulse_points, eval_center_parabolic, export_cafein, export_fgong,
    export_gsm, export_gyre, export_osc, export_stella_pair, parse_stella_abn,
    parse_stella_hyd,
    run_stella_from_hyd_abn, solve_adipls_fgong_modes, solve_gyre_mesa_modes,
    FeII5169EtaTable, StellaExportOptions,
};

use crate::star::star_py::PyStarModel;

/// Parabolically extrapolates $v(r)$ to $r = 0$ (`pulse_utils.f90`).
#[pyfunction]
pub fn star_eval_center_parabolic(
    r_inner: f64,
    r_outer: f64,
    v_inner: f64,
    v_outer: f64,
) -> f64 {
    eval_center_parabolic(r_inner, r_outer, v_inner, v_outer)
}

/// Builds the center-to-surface pulsation structure array `(n_pts, 26)`
/// containing physical variables and Dziembowski variables $(V, V_g, A_*, U,
/// c_1)$.
#[pyfunction]
#[pyo3(signature = (
    model,
    add_center_point = true,
    add_double_points = false,
    grad_mu_threshold = 1.0e99
))]
pub fn star_build_pulse_points<'py>(
    py: Python<'py>,
    model: &PyStarModel,
    add_center_point: bool,
    add_double_points: bool,
    grad_mu_threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pts = py.detach(|| {
        build_pulse_points(
            &model.inner,
            add_center_point,
            add_double_points,
            grad_mu_threshold,
        )
    });
    let rows: Vec<Vec<f64>> = pts
        .into_iter()
        .map(|p| {
            vec![
                p.r, p.m, p.lum, p.p, p.t, p.rho, p.grad_t, p.n2, p.gamma1,
                p.grad_ad, p.delta, p.kap, p.kap_t, p.kap_rho, p.eps, p.eps_t,
                p.eps_rho, p.omega, p.x_h1, p.x_he4, p.z_metal, p.v_dziem,
                p.v_g, p.a_star, p.u_dziem, p.c_1,
            ]
        })
        .collect();
    if rows.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 26], false));
    }
    Ok(PyArray2::from_vec2(py, &rows)?)
}

/// Exports `model` as `GYRE` text (`star_export_pulse_data`,
/// `star/private/pulse.f90:43-86`).
#[pyfunction]
#[pyo3(signature = (model, add_center_point = true, keep_surface_point = false, add_atmosphere = false))]
pub fn star_export_gyre(
    py: Python<'_>,
    model: &PyStarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> PyResult<String> {
    py.detach(|| {
        export_gyre(
            &model.inner,
            add_center_point,
            keep_surface_point,
            add_atmosphere,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Exports `model` as `FGONG` text (`star_export_pulse_data`,
/// `star/private/pulse.f90:43-86`).
#[pyfunction]
#[pyo3(signature = (model, add_center_point = true, keep_surface_point = false, add_atmosphere = false))]
pub fn star_export_fgong(
    py: Python<'_>,
    model: &PyStarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> PyResult<String> {
    py.detach(|| {
        export_fgong(
            &model.inner,
            add_center_point,
            keep_surface_point,
            add_atmosphere,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Exports `model` as `OSC` text (`star_export_pulse_data`,
/// `star/private/pulse.f90:43-86`).
#[pyfunction]
#[pyo3(signature = (model, add_center_point = true, keep_surface_point = false, add_atmosphere = false))]
pub fn star_export_osc(
    py: Python<'_>,
    model: &PyStarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> PyResult<String> {
    py.detach(|| {
        export_osc(
            &model.inner,
            add_center_point,
            keep_surface_point,
            add_atmosphere,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Exports `model` in `GYRE` `GSM` v110 binary/HDF-compatible format (`pulse_gsm.f90`).
#[pyfunction]
#[pyo3(signature = (model, add_center_point = true))]
pub fn star_export_gsm(
    py: Python<'_>,
    model: &PyStarModel,
    add_center_point: bool,
) -> Vec<u8> {
    py.detach(|| export_gsm(&model.inner, add_center_point).into_bytes())
}

/// Exports `model` in `SAIO` ASCII format (`get_saio_data` and
/// `write_saio_data`, `star/private/pulse_saio.f90`). Raises where upstream
/// reads the unset `kap` (`pulse_saio.f90:246`; #169).
#[pyfunction]
#[pyo3(signature = (model, keep_surface_point = false, add_atmosphere = false))]
pub fn star_export_saio(
    py: Python<'_>,
    model: &PyStarModel,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> PyResult<String> {
    py.detach(|| {
        spyres_star::pulse::saio::export_saio_strict(
            &model.inner,
            keep_surface_point,
            add_atmosphere,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Exports `model` in `CAFEIN` ASCII format (`pulse_cafein.f90`).
#[pyfunction]
#[pyo3(signature = (model, add_center_point = true))]
pub fn star_export_cafein(
    py: Python<'_>,
    model: &PyStarModel,
    add_center_point: bool,
) -> String {
    py.detach(|| export_cafein(&model.inner, add_center_point, true, false))
}

/// Exports `model` in `GR1D` ASCII format (`star/private/pulse_gr1d.f90`).
/// Raises where upstream reads `point_data(8:20, :)` out of bounds
/// (`star/private/pulse.f90:174-175`; #169).
#[pyfunction]
pub fn star_export_gr1d(py: Python<'_>, model: &PyStarModel) -> PyResult<String> {
    py.detach(|| spyres_star::pulse::gr1d::export_gr1d_strict(&model.inner))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `export_pulse_data` text (`star/private/pulse.f90:43-86`) for the formats
/// `gyre`, `fgong` and `osc`.
#[pyfunction]
#[pyo3(signature = (model, format, add_center_point = true, keep_surface_point = false, add_atmosphere = false))]
pub fn star_export_pulse_by_format(
    py: Python<'_>,
    model: &PyStarModel,
    format: &str,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> PyResult<String> {
    py.detach(|| {
        spyres_star::pulse::pulse::export_pulse_data_text(
            &model.inner,
            format,
            add_center_point,
            keep_surface_point,
            add_atmosphere,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Solves the 4th-order BVP on a `GYRE` MESA-format model string.
#[pyfunction]
#[pyo3(signature = (mesa_str, l, omega_min, omega_max, n_scan = 200, _nonadiabatic = true))]
#[allow(clippy::type_complexity)]
pub fn star_solve_gyre_mesa_modes(
    py: Python<'_>,
    mesa_str: &str,
    l: usize,
    omega_min: f64,
    omega_max: f64,
    n_scan: usize,
    _nonadiabatic: bool,
) -> Vec<(usize, i32, i32, i32, f64, f64, f64, f64, f64)> {
    py.detach(|| {
        solve_gyre_mesa_modes(mesa_str, l, omega_min, omega_max, n_scan)
            .into_iter()
            .map(|m| {
                (
                    m.l,
                    m.n_p,
                    m.n_g,
                    m.n_pg,
                    m.omega,
                    m.omega_int,
                    m.freq_uhz,
                    m.e_norm,
                    m.omega_imag,
                )
            })
            .collect()
    })
}

/// Solves the 4th-order `ADIPLS` BVP on an `FGONG` model string.
#[pyfunction]
#[pyo3(signature = (fgong_str, l, freq_min_uhz, freq_max_uhz, n_scan = 500))]
#[allow(clippy::type_complexity)]
pub fn star_solve_adipls_fgong_modes(
    py: Python<'_>,
    fgong_str: &str,
    l: usize,
    freq_min_uhz: f64,
    freq_max_uhz: f64,
    n_scan: usize,
) -> Vec<(usize, i32, i32, i32, f64, f64, f64, f64)> {
    py.detach(|| {
        solve_adipls_fgong_modes(
            fgong_str,
            l,
            freq_min_uhz,
            freq_max_uhz,
            n_scan,
        )
        .into_iter()
        .map(|m| {
            (
                m.l,
                m.n_p,
                m.n_g,
                m.n_pg,
                m.freq_uhz,
                m.freq_var_uhz,
                m.e_adipls,
                m.e_norm,
            )
        })
        .collect()
    })
}

/// Exports `model` as a `STELLA` `(hyd_str, abn_str)` pair (`stella_io.f90`).
#[pyfunction]
pub fn star_export_stella_pair(
    py: Python<'_>,
    model: &PyStarModel,
) -> (String, String) {
    py.detach(|| {
        export_stella_pair(&model.inner, &StellaExportOptions::default())
    })
}

/// Runs the `STELLA` radiation-hydrodynamics light-curve and Sobolev `Fe II` 5169
/// line-velocity evaluation on `.hyd`, `.abn`, and `FeII_5169_eta.dat` strings.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn star_run_stella_from_hyd_abn(
    py: Python<'_>,
    hyd_str: &str,
    abn_str: &str,
    eta_str: &str,
    times_days: Vec<f64>,
) -> (Vec<(f64, f64)>, Vec<(f64, f64, f64, f64)>) {
    py.detach(|| {
        let hyd = parse_stella_hyd(hyd_str);
        let abn = parse_stella_abn(abn_str);
        let eta = FeII5169EtaTable::parse(eta_str);
        let (lbol, vel) =
            run_stella_from_hyd_abn(&hyd, &abn, &eta, &times_days);
        let v_rows = vel
            .into_iter()
            .map(|r| {
                (
                    r.t_post_max_days,
                    r.v_tau_lo_km_s,
                    r.v_tau_med_km_s,
                    r.v_tau_hi_km_s,
                )
            })
            .collect();
        (lbol, v_rows)
    })
}

/// Registers pulsation structure and exporter bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(star_eval_center_parabolic, m)?)?;
    m.add_function(wrap_pyfunction!(star_build_pulse_points, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_gyre, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_fgong, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_osc, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_gsm, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_saio, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_cafein, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_gr1d, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_pulse_by_format, m)?)?;
    m.add_function(wrap_pyfunction!(star_solve_gyre_mesa_modes, m)?)?;
    m.add_function(wrap_pyfunction!(star_solve_adipls_fgong_modes, m)?)?;
    m.add_function(wrap_pyfunction!(star_export_stella_pair, m)?)?;
    m.add_function(wrap_pyfunction!(star_run_stella_from_hyd_abn, m)?)?;
    Ok(())
}
