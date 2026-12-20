// SPDX-License-Identifier: GPL-3.0-or-later
//! Tier B/C `PyO3` bindings for `spyres-net` (nuclear reaction networks,
//! analytical Jacobians, `approx21`, and stiff one-zone burners).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use spyres_chem::NuclideCatalog;
use spyres_eos::{EosConfig, HelmTable};
use spyres_net::{
    builtin_net_files, burn_1_zone, burn_1_zone_const_density,
    burn_1_zone_const_p, eval_net_with_work, net_get, require_defined,
    with_thread_local_work, Burn1ZoneInput, BurnConstDensityInput,
    BurnConstPInput, NetError, NetGeneralInfo, Quad, NUM_RVS,
};
use spyres_num::RosenbrockVariant;
use spyres_rates::ScreeningMode;

fn to_py_err(e: NetError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn cached_net(name: &str) -> PyResult<Arc<NetGeneralInfo>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<NetGeneralInfo>>>> =
        OnceLock::new();
    let map_mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex.lock().map_err(|e| {
        PyRuntimeError::new_err(format!("net cache mutex poisoned: {e}"))
    })?;
    if let Some(g) = map.get(name) {
        return Ok(Arc::clone(g));
    }
    let g = Arc::new(NetGeneralInfo::from_name(name).map_err(to_py_err)?);
    map.insert(name.to_string(), Arc::clone(&g));
    Ok(g)
}

fn parse_screening(mode: &str) -> PyResult<ScreeningMode> {
    match mode.to_ascii_lowercase().as_str() {
        "no_screening" | "none" | "off" => Ok(ScreeningMode::NoScreening),
        "extended" | "classic" | "default" => Ok(ScreeningMode::Extended),
        "salpeter" => Ok(ScreeningMode::Salpeter),
        "chugunov" => Ok(ScreeningMode::Chugunov),
        other => Err(PyValueError::new_err(format!(
            "unknown screening_mode: {other}"
        ))),
    }
}

fn parse_rosenbrock_solver(name: &str) -> PyResult<RosenbrockVariant> {
    match name.to_ascii_lowercase().as_str() {
        "rodas4" | "rodas4_solver" | "default" => Ok(RosenbrockVariant::Rodas4),
        "rodasp" | "rodasp_solver" => Ok(RosenbrockVariant::Rodasp),
        "ros3p" | "ros3p_solver" => Ok(RosenbrockVariant::Ros3p),
        "ros3pl" | "ros3pl_solver" => Ok(RosenbrockVariant::Ros3pl),
        other => Err(PyValueError::new_err(format!(
            "unknown Rosenbrock solver: {other}"
        ))),
    }
}

/// Lists all built-in `.net` nuclear network definition filenames.
#[pyfunction]
pub fn net_list_networks() -> Vec<String> {
    let mut names: Vec<String> = builtin_net_files()
        .keys()
        .map(|s| (*s).to_string())
        .collect();
    names.sort();
    names
}

/// Returns `(num_isos, num_reactions, chem_id, iso_names, reaction_names)` for a network.
#[pyfunction]
pub fn net_info(
    net_name: &str,
) -> PyResult<(usize, usize, Vec<usize>, Vec<String>, Vec<String>)> {
    let g = cached_net(net_name)?;
    let cat = NuclideCatalog::builtin_ref();
    let iso_names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&cid| {
            cat.get_by_id(cid)
                .map_or_else(|| format!("cid_{cid}"), |n| n.name.clone())
        })
        .collect();
    let rxn_names: Vec<String> =
        g.reactions.iter().map(|r| r.name.clone()).collect();
    Ok((
        g.num_isos,
        g.num_reactions,
        g.chem_id.clone(),
        iso_names,
        rxn_names,
    ))
}

/// Evaluates `net_get` at a single thermodynamic and composition state.
///
/// Returns `(eps_nuc, d_eps_nuc_drho, d_eps_nuc_dt, d_eps_nuc_dx, dxdt,
/// d_dxdt_drho, d_dxdt_dt, d_dxdt_dx, eps_nuc_categories, eps_neu_total,
/// rate_raw, rate_screened)`. An entry is `None` where upstream leaves the
/// output undefined: with `skip_jacobian` (`just_dxdt`), `d_eps_nuc_dx` and
/// the three `d_dxdt_*` arrays, plus `d_eps_nuc_drho` and `d_eps_nuc_dt` for
/// `approx21` (`net/private/net_eval.f90:277, 384`; #1993).
#[pyfunction]
#[pyo3(signature = (
    net_name, x, temp, log_t, rho, log_rho, abar, zbar, z2bar, ye,
    eta=0.0, d_eta_dlnt=0.0, d_eta_dlnrho=0.0,
    rate_factors=None, weak_rate_factor=1.0,
    screening_mode="extended", skip_jacobian=false
))]
pub fn net_eval<'py>(
    py: Python<'py>,
    net_name: &str,
    x: PyReadonlyArray1<'py, f64>,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    rate_factors: Option<PyReadonlyArray1<'py, f64>>,
    weak_rate_factor: f64,
    screening_mode: &str,
    skip_jacobian: bool,
) -> PyResult<(
    f64,
    Option<f64>,
    Option<f64>,
    Option<Bound<'py, PyArray1<f64>>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let g = cached_net(net_name)?;
    let x_slice = x.as_slice()?;
    let sc = parse_screening(screening_mode)?;
    let rf_vec = match rate_factors {
        Some(rf) => rf.as_slice()?.to_vec(),
        None => vec![1.0; g.num_reactions],
    };
    let res = net_get(
        &g,
        skip_jacobian,
        x_slice,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dlnt,
        d_eta_dlnrho,
        &rf_vec,
        weak_rate_factor,
        sc,
    )
    .map_err(to_py_err)?;
    let s = g.num_isos;
    // `net_get` never runs `rates_only` or `symbolic`, so these are always
    // set (`net/private/net_eval.f90:204, 250`); a `None` is an error.
    let eps_nuc = require_defined(res.eps_nuc, "eps_nuc").map_err(to_py_err)?;
    let dxdt = require_defined(res.dxdt, "dxdt").map_err(to_py_err)?;
    let cats = require_defined(res.eps_nuc_categories, "eps_nuc_categories")
        .map_err(to_py_err)?;
    let eps_neu_total = require_defined(res.eps_neu_total, "eps_neu_total")
        .map_err(to_py_err)?;
    let d_dxdt_dx = match res.d_dxdt_dx {
        Some(v) => Some(PyArray1::from_vec(py, v).reshape([s, s])?),
        None => None,
    };
    Ok((
        eps_nuc,
        res.d_eps_nuc_drho,
        res.d_eps_nuc_dt,
        res.d_eps_nuc_dx.map(|v| PyArray1::from_vec(py, v)),
        PyArray1::from_vec(py, dxdt),
        res.d_dxdt_drho.map(|v| PyArray1::from_vec(py, v)),
        res.d_dxdt_dt.map(|v| PyArray1::from_vec(py, v)),
        d_dxdt_dx,
        PyArray1::from_slice(py, &cats),
        eps_neu_total,
        PyArray1::from_vec(py, res.rate_raw),
        PyArray1::from_vec(py, res.rate_screened),
    ))
}

/// Integrates a one-zone burn at constant or prescribed $(T(t), \rho(t))$ (`burn_1_zone`).
#[pyfunction]
#[pyo3(signature = (
    net_name, t_start, t_end, starting_x, times, log10_ts, log10_rhos, etas,
    rate_factors=None, weak_rate_factor=1.0, screening_mode="extended",
    stptry_in=0.0, max_steps=10000, eps=1.0e-8, odescal=1.0e-12
))]
pub fn net_burn_1_zone<'py>(
    py: Python<'py>,
    net_name: &str,
    t_start: f64,
    t_end: f64,
    starting_x: PyReadonlyArray1<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
    log10_ts: PyReadonlyArray1<'py, f64>,
    log10_rhos: PyReadonlyArray1<'py, f64>,
    etas: PyReadonlyArray1<'py, f64>,
    rate_factors: Option<PyReadonlyArray1<'py, f64>>,
    weak_rate_factor: f64,
    screening_mode: &str,
    stptry_in: f64,
    max_steps: usize,
    eps: f64,
    odescal: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let g = cached_net(net_name)?;
    let sc = parse_screening(screening_mode)?;
    let rf_vec = match rate_factors {
        Some(rf) => rf.as_slice()?.to_vec(),
        None => vec![1.0; g.num_reactions],
    };
    let input = Burn1ZoneInput {
        t_start,
        t_end,
        starting_x: starting_x.as_slice()?,
        times: times.as_slice()?,
        log10_ts: log10_ts.as_slice()?,
        log10_rhos: log10_rhos.as_slice()?,
        etas: etas.as_slice()?,
        dxdt_source_term: None,
        rate_factors: &rf_vec,
        weak_rate_factor,
        reaction_qs: &[],
        reaction_neu_qs: &[],
        screening_mode: sc,
        stptry_in,
        max_steps,
        eps,
        odescal,
    };
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let out = burn_1_zone(&g, ht, &eos_cfg, &input).map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, out.ending_x),
        PyArray1::from_slice(py, &out.eps_nuc_categories),
        out.avg_eps_nuc,
        out.eps_neu_total,
        out.nfcn,
        out.njac,
        out.nstep,
        out.naccpt,
        out.nrejct,
    ))
}

/// Integrates a constant-density variable-temperature one-zone burn
/// (`burn_1_zone_const_density`).
#[pyfunction]
#[pyo3(signature = (
    net_name, t_start, t_end, starting_x, starting_log10_t, log10_rho,
    rate_factors=None, weak_rate_factor=1.0, screening_mode="extended",
    stptry_in=0.0, max_steps=10000, eps=1.0e-5, odescal=1.0e-5
))]
pub fn net_burn_1_zone_const_density<'py>(
    py: Python<'py>,
    net_name: &str,
    t_start: f64,
    t_end: f64,
    starting_x: PyReadonlyArray1<'py, f64>,
    starting_log10_t: f64,
    log10_rho: f64,
    rate_factors: Option<PyReadonlyArray1<'py, f64>>,
    weak_rate_factor: f64,
    screening_mode: &str,
    stptry_in: f64,
    max_steps: usize,
    eps: f64,
    odescal: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    f64,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let g = cached_net(net_name)?;
    let sc = parse_screening(screening_mode)?;
    let rf_vec = match rate_factors {
        Some(rf) => rf.as_slice()?.to_vec(),
        None => vec![1.0; g.num_reactions],
    };
    let input = BurnConstDensityInput {
        t_start,
        t_end,
        starting_x: starting_x.as_slice()?,
        starting_log10_t,
        log10_rho,
        rate_factors: &rf_vec,
        weak_rate_factor,
        screening_mode: sc,
        stptry_in,
        max_steps,
        eps,
        odescal,
    };
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let out = burn_1_zone_const_density(&g, ht, &eos_cfg, &input)
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, out.ending_x),
        out.ending_log10_t,
        PyArray1::from_slice(py, &out.eps_nuc_categories),
        out.avg_eps_nuc,
        out.eps_neu_total,
        out.nfcn,
        out.njac,
        out.nstep,
        out.naccpt,
        out.nrejct,
    ))
}

/// Integrates a constant-pressure one-zone burn (`burn_1_zone_const_p`).
#[pyfunction]
#[pyo3(signature = (
    net_name, starting_temp, starting_x, t_end, pressure,
    solver="rodas4", clip=false, rate_factors=None, weak_rate_factor=1.0,
    screening_mode="extended", h0=1.0e-6, max_step_size=1.0,
    max_steps=1000, rtol=1.0e-7, atol=1.0e-8, x_min=-1.0e-10
))]
pub fn net_burn_1_zone_const_p<'py>(
    py: Python<'py>,
    net_name: &str,
    starting_temp: f64,
    starting_x: PyReadonlyArray1<'py, f64>,
    t_end: f64,
    pressure: f64,
    solver: &str,
    clip: bool,
    rate_factors: Option<PyReadonlyArray1<'py, f64>>,
    weak_rate_factor: f64,
    screening_mode: &str,
    h0: f64,
    max_step_size: f64,
    max_steps: usize,
    rtol: f64,
    atol: f64,
    x_min: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    f64,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let g = cached_net(net_name)?;
    let sc = parse_screening(screening_mode)?;
    let ros = parse_rosenbrock_solver(solver)?;
    let rf_vec = match rate_factors {
        Some(rf) => rf.as_slice()?.to_vec(),
        None => vec![1.0; g.num_reactions],
    };
    let input = BurnConstPInput {
        solver: ros,
        starting_temp,
        starting_x: starting_x.as_slice()?,
        clip,
        t_end,
        pressure,
        rate_factors: &rf_vec,
        weak_rate_factor,
        reaction_qs: &[],
        reaction_neu_qs: &[],
        screening_mode: sc,
        h0,
        max_step_size,
        max_steps,
        rtol,
        atol,
        x_min,
    };
    let ht = HelmTable::builtin()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let eos_cfg = EosConfig::default();
    let out =
        burn_1_zone_const_p(&g, ht, &eos_cfg, &input).map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, out.ending_x),
        out.ending_temp,
        out.ending_rho,
        out.ending_lns,
        out.initial_rho,
        out.initial_lns,
        out.nfcn,
        out.njac,
        out.nstep,
        out.naccpt,
        out.nrejct,
    ))
}

/// Evaluates `eval_net_with_work` across `n_zones` zones, returning an
/// `(n_zones, 4)` array `[log10_eps_nuc, eps_nuc, d_eps_dt, d_eps_drho]`.
#[pyfunction]
#[pyo3(signature = (
    net_name, x, temps, log_ts, rhos, log_rhos, abar, zbar, z2bar, ye,
    eta=0.0, d_eta_dlnt=0.0, d_eta_dlnrho=0.0,
    weak_rate_factor=1.0, screening_mode="extended",
    skip_jacobian=false, parallel=true
))]
pub fn net_eval_zones<'py>(
    py: Python<'py>,
    net_name: &str,
    x: PyReadonlyArray1<'py, f64>,
    temps: PyReadonlyArray1<'py, f64>,
    log_ts: PyReadonlyArray1<'py, f64>,
    rhos: PyReadonlyArray1<'py, f64>,
    log_rhos: PyReadonlyArray1<'py, f64>,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    weak_rate_factor: f64,
    screening_mode: &str,
    skip_jacobian: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let g = cached_net(net_name)?;
    let sc = parse_screening(screening_mode)?;
    let x_v = x.as_slice()?.to_vec();
    let t_v = temps.as_slice()?.to_vec();
    let lt_v = log_ts.as_slice()?.to_vec();
    let r_v = rhos.as_slice()?.to_vec();
    let lr_v = log_rhos.as_slice()?.to_vec();
    let nz = t_v.len();
    if lt_v.len() != nz || r_v.len() != nz || lr_v.len() != nz {
        return Err(PyValueError::new_err(
            "temps, log_ts, rhos, and log_rhos must have equal length",
        ));
    }
    if x_v.len() != g.num_isos {
        return Err(PyValueError::new_err(
            "x must have length equal to num_isos",
        ));
    }
    let rf_vec = vec![1.0_f64; g.num_reactions];
    let out_arr =
        crate::eval_batch_2d::<4, _>(py, nz, parallel, 8, move |k| {
            let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 32];
            let mut heap_dydt = Vec::new();
            let dydt: &mut [[Quad; NUM_RVS]] = if g.num_isos <= 32 {
                &mut stack_dydt[..g.num_isos]
            } else {
                heap_dydt.resize(g.num_isos, [Quad::ZERO; NUM_RVS]);
                &mut heap_dydt[..]
            };
            match with_thread_local_work(&g, |w| {
                eval_net_with_work(
                    &g,
                    w,
                    dydt,
                    skip_jacobian,
                    &x_v,
                    t_v[k],
                    lt_v[k],
                    r_v[k],
                    lr_v[k],
                    abar,
                    zbar,
                    z2bar,
                    ye,
                    eta,
                    d_eta_dlnt,
                    d_eta_dlnrho,
                    &rf_vec,
                    weak_rate_factor,
                    sc,
                    false,
                    false,
                )
            }) {
                Ok((eps, Some(deps_dt), Some(deps_dr), _)) => {
                    [spyres_math::safe_log10(eps), eps, deps_dt, deps_dr]
                }
                // An error, or derivatives upstream leaves unset after an
                // approx21 `skip_jacobian` call (#1993): raised below.
                _ => [f64::NAN; 4],
            }
        })?;
    if out_arr.readonly().as_slice()?.iter().any(|v| v.is_nan()) {
        return Err(PyValueError::new_err("net_eval_zones failed"));
    }
    Ok(out_arr)
}

/// Registers `spyres-net` functions on the `spyres._rust` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(net_list_networks, m)?)?;
    m.add_function(wrap_pyfunction!(net_info, m)?)?;
    m.add_function(wrap_pyfunction!(net_eval, m)?)?;
    m.add_function(wrap_pyfunction!(net_eval_zones, m)?)?;
    m.add_function(wrap_pyfunction!(net_burn_1_zone, m)?)?;
    m.add_function(wrap_pyfunction!(net_burn_1_zone_const_density, m)?)?;
    m.add_function(wrap_pyfunction!(net_burn_1_zone_const_p, m)?)?;
    Ok(())
}
