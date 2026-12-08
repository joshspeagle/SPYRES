// SPDX-License-Identifier: GPL-3.0-or-later
//! Tier B (`interp_2d`) `PyO3` bindings for 2D bicubic and piecewise-monotonic
//! surface interpolation.
//!
//! Exposes contiguous `float64` NumPy array bindings for:
//! - `interp_mkbicub_db`: PSPLINE / MESA 2D bicubic spline coefficient builder.
//! - `interp_evbicub_db`: scalar 6-component bicubic spline evaluator
//!   `[f, df_dx, df_dy, d2f_dx2, d2f_dy2, d2f_dxdy]`.
//! - `interp_evbicub_batch`: multi-zone batch bicubic spline evaluator with
//!   persistent 4-thread `rayon` parallelism.
//! - `interp_mkbipm_db` and `interp_evbipm_db`: 2D Steffen (1990)
//!   piecewise-monotonic cubic setup and evaluation.
//!
//! # Grid Layout and Boundary Conditions
//! Grid values `z_flat` have length `nx * ny` in row-major `(nx, ny)` order
//! (`z[ix * ny + iy] = f(x[ix], y[iy])`). Boundary condition codes `ibc*`
//! follow upstream PSPLINE / MESA (`-1..=7`, with `0` = not-a-knot default).

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_interp2d::BicubicBc;

use crate::eval_batch_2d;
use crate::physics::interp_1d_py::slice_to_coeffs4;

/// Clamps finite queries onto `(x_grid, y_grid)` and evaluates a pre-validated
/// uniform 2D bicubic spline grid via `spyres_interp2d`.
#[inline]
fn eval_bicub_prevalidated(
    x_query: f64,
    y_query: f64,
    x_grid: &[f64],
    y_grid: &[f64],
    coeffs: &[[f64; 4]],
) -> [f64; 6] {
    let xq = if x_query.is_finite() {
        x_query.clamp(x_grid[0], x_grid[x_grid.len() - 1])
    } else {
        x_query
    };
    let yq = if y_query.is_finite() {
        y_query.clamp(y_grid[0], y_grid[y_grid.len() - 1])
    } else {
        y_query
    };
    let ev = spyres_interp2d::interp_evbicub_db(
        xq, yq, x_grid, y_grid, true, true, coeffs,
    )
    .expect("valid prevalidated uniform bicubic grid and finite query");
    [
        ev.f,
        ev.df_dx,
        ev.df_dy,
        ev.d2f_dx2,
        ev.d2f_dy2,
        ev.d2f_dxdy,
    ]
}

/// Constructs 2D bicubic spline coefficients `(nx, ny, 4)` and spacing flags
/// `(ilinx, iliny)`.
///
/// Matches upstream MESA `interp_2d_lib_db::interp_mkbicub_db`.
///
/// # Arguments
/// - `x`, `y`: strictly ascending 1D knot arrays of length `nx` and `ny`.
/// - `z_flat`: flattened `(nx, ny)` function values of length `nx * ny`.
/// - `ibcxmin`, `bcxmin`: lower `x` BC code (`-1..=7`) and values `(ny,)`.
/// - `ibcxmax`, `bcxmax`: upper `x` BC code (`-1..=7`) and values `(ny,)`.
/// - `ibcymin`, `bcymin`: lower `y` BC code (`-1..=7`) and values `(nx,)`.
/// - `ibcymax`, `bcymax`: upper `y` BC code (`-1..=7`) and values `(nx,)`.
#[pyfunction]
fn interp_mkbicub_db<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z_flat: PyReadonlyArray1<'py, f64>,
    ibcxmin: i32,
    bcxmin: PyReadonlyArray1<'py, f64>,
    ibcxmax: i32,
    bcxmax: PyReadonlyArray1<'py, f64>,
    ibcymin: i32,
    bcymin: PyReadonlyArray1<'py, f64>,
    ibcymax: i32,
    bcymax: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, bool, bool)> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be C-contiguous"))?;
    let zs = z_flat
        .as_slice()
        .map_err(|_| PyValueError::new_err("z must be C-contiguous"))?;
    let bxmin = bcxmin
        .as_slice()
        .map_err(|_| PyValueError::new_err("bcxmin must be C-contiguous"))?;
    let bxmax = bcxmax
        .as_slice()
        .map_err(|_| PyValueError::new_err("bcxmax must be C-contiguous"))?;
    let bymin = bcymin
        .as_slice()
        .map_err(|_| PyValueError::new_err("bcymin must be C-contiguous"))?;
    let bymax = bcymax
        .as_slice()
        .map_err(|_| PyValueError::new_err("bcymax must be C-contiguous"))?;
    let c_xmin = BicubicBc::from_code(ibcxmin)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let c_xmax = BicubicBc::from_code(ibcxmax)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let c_ymin = BicubicBc::from_code(ibcymin)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let c_ymax = BicubicBc::from_code(ibcymax)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (coeffs, ilinx, iliny) = spyres_interp2d::interp_mkbicub_db(
        xs, ys, zs, c_xmin, bxmin, c_xmax, bxmax, c_ymin, bymin, c_ymax, bymax,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (nx, ny) = (xs.len(), ys.len());
    let arr =
        PyArray1::from_slice(py, coeffs.as_flattened()).reshape([nx, ny, 4])?;
    Ok((arr, ilinx, iliny))
}

/// Evaluates a 2D bicubic spline at scalar `(xget, yget)`.
///
/// Returns the 6-element array `[f, df_dx, df_dy, d2f_dx2, d2f_dy2, d2f_dxdy]`
/// matching upstream MESA `interp_2d_lib_db::interp_evbicub_db` with
/// `ict = [1, 1, 1, 1, 1, 1]`.
#[pyfunction]
fn interp_evbicub_db(
    xget: f64,
    yget: f64,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    ilinx: bool,
    iliny: bool,
    coeffs_flat: PyReadonlyArray1<'_, f64>,
) -> PyResult<[f64; 6]> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be C-contiguous"))?;
    let cf = coeffs_flat
        .as_slice()
        .map_err(|_| PyValueError::new_err("coeffs must be C-contiguous"))?;
    let coeffs = slice_to_coeffs4(cf)?;
    let ev = spyres_interp2d::interp_evbicub_db(
        xget, yget, xs, ys, ilinx, iliny, coeffs,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok([
        ev.f,
        ev.df_dx,
        ev.df_dy,
        ev.d2f_dx2,
        ev.d2f_dy2,
        ev.d2f_dxdy,
    ])
}

/// Evaluates a 2D bicubic spline over 1D query arrays `x_q, y_q` of shape
/// `(nz,)`.
///
/// Uses `eval_bicub_prevalidated` to amortize grid monotonicity checks and
/// dispatches across the persistent 4-thread `rayon` worker pool when
/// `parallel=True` and `nz >= 64`. Returns a 2D `(nz, 6)` array.
#[pyfunction]
#[pyo3(signature = (x_q, y_q, x, y, coeffs_flat, parallel=false))]
fn interp_evbicub_batch<'py>(
    py: Python<'py>,
    x_q: PyReadonlyArray1<'py, f64>,
    y_q: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    coeffs_flat: PyReadonlyArray1<'py, f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xq = x_q
        .as_slice()
        .map_err(|_| PyValueError::new_err("x_q must be C-contiguous"))?;
    let yq = y_q
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_q must be C-contiguous"))?;
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be C-contiguous"))?;
    let cf = coeffs_flat
        .as_slice()
        .map_err(|_| PyValueError::new_err("coeffs must be C-contiguous"))?;
    // Validate query length agreement, minimum 4x4 grid dimensions, strict
    // ascending grid spacing, and exact `(nx, ny, 4)` coefficient table size
    // before dispatching to `eval_bicub_prevalidated`.
    if xq.len() != yq.len() {
        return Err(PyValueError::new_err("x_q and y_q length mismatch"));
    }
    if xs.len() < 4 || ys.len() < 4 {
        return Err(PyValueError::new_err(
            "interp_evbicub_batch requires nx >= 4 and ny >= 4",
        ));
    }
    let (ilinx, _) = spyres_interp2d::exact::bicub_db::splinck_db(
        xs,
        i32::try_from(xs.len())
            .map_err(|_| PyValueError::new_err("x too long"))?,
        1.0e-3,
    );
    let (iliny, _) = spyres_interp2d::exact::bicub_db::splinck_db(
        ys,
        i32::try_from(ys.len())
            .map_err(|_| PyValueError::new_err("y too long"))?,
        1.0e-3,
    );
    let (ilinx, iliny) = (ilinx == 1, iliny == 1);
    let coeffs = slice_to_coeffs4(cf)?;
    if coeffs.len() != xs.len().saturating_mul(ys.len()) {
        return Err(PyValueError::new_err(
            "coeffs_flat length must equal nx * ny * 4",
        ));
    }
    for (&qx, &qy) in xq.iter().zip(yq) {
        spyres_interp2d::interp_evbicub_db(
            qx, qy, xs, ys, ilinx, iliny, coeffs,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    let (xqv, yqv, xsv, ysv, cfv) = (
        xq.to_vec(),
        yq.to_vec(),
        xs.to_vec(),
        ys.to_vec(),
        coeffs.to_vec(),
    );
    if ilinx && iliny {
        eval_batch_2d(py, xqv.len(), parallel, 64, move |k| {
            eval_bicub_prevalidated(xqv[k], yqv[k], &xsv, &ysv, &cfv)
        })
    } else {
        eval_batch_2d(py, xqv.len(), parallel, 64, move |k| {
            match spyres_interp2d::interp_evbicub_db(
                xqv[k], yqv[k], &xsv, &ysv, ilinx, iliny, &cfv,
            ) {
                Ok(v) => {
                    [v.f, v.df_dx, v.df_dy, v.d2f_dx2, v.d2f_dy2, v.d2f_dxdy]
                }
                Err(_) => [f64::NAN; 6],
            }
        })
    }
}

/// Constructs 2D piecewise-monotonic cubic spline coefficients `(nx, ny, 4)`.
///
/// Matches upstream MESA `interp_2d_lib_db::interp_mkbipm_db` by fitting 1D
/// Steffen (1990) monotonic splines along `x` at every `y` slice.
#[pyfunction]
fn interp_mkbipm_db<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z_flat: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be C-contiguous"))?;
    let zs = z_flat
        .as_slice()
        .map_err(|_| PyValueError::new_err("z must be C-contiguous"))?;
    let coeffs = spyres_interp2d::interp_mkbipm_db(xs, ys, zs)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (nx, ny) = (xs.len(), ys.len());
    PyArray1::from_slice(py, coeffs.as_flattened()).reshape([nx, ny, 4])
}

/// Evaluates a 2D piecewise-monotonic cubic spline at `(xget, yget)`.
///
/// Matches upstream MESA `interp_2d_lib_db::interp_evbipm_db` by evaluating
/// four bracketing `x`-splines and performing a 4-point Steffen (1990)
/// interpolation along `y`.
#[pyfunction]
fn interp_evbipm_db(
    xget: f64,
    yget: f64,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    coeffs_flat: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let xs = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let ys = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be C-contiguous"))?;
    let cf = coeffs_flat
        .as_slice()
        .map_err(|_| PyValueError::new_err("coeffs must be C-contiguous"))?;
    let coeffs = slice_to_coeffs4(cf)?;
    spyres_interp2d::interp_evbipm_db(xget, yget, xs, ys, coeffs)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Registers Tier B `interp_2d` functions on `m`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interp_mkbicub_db, m)?)?;
    m.add_function(wrap_pyfunction!(interp_evbicub_db, m)?)?;
    m.add_function(wrap_pyfunction!(interp_evbicub_batch, m)?)?;
    m.add_function(wrap_pyfunction!(interp_mkbipm_db, m)?)?;
    m.add_function(wrap_pyfunction!(interp_evbipm_db, m)?)?;
    Ok(())
}
