// SPDX-License-Identifier: GPL-3.0-or-later
//! Python bridges for the per-cell microphysics hooks of a star extras
//! object: `other_screening(sc, z1, z2, a1, a2)` (`other_screening_interface`,
//! `rates/public/rates_def.f90:756-768`) and `other_kap_get(call)`
//! (`other_kap_get_interface`, called at
//! `star/private/kap_support.f90:481-487`).
//!
//! Both run once per cell (and per screened pair) inside the parallel
//! microphysics loops, so they receive small argument objects rather than a
//! star snapshot.

use std::sync::Arc;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString};
use spyres_kap::KapConfig;
use spyres_rates::{
    OtherRateGet, OtherScreening, RatesError, ScreenEval, ScreenInfo, TFactors,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHook, OtherKapGetResult, SetOpMonoFactorsArgs,
    SetOpMonoFactorsHook,
};
use spyres_star::{NetGeneralInfo, StarError, StarModel};

use crate::star::extras_snapshot_scalars_py::{
    set_star_control_scalars, set_user_controls,
};

fn py_err_string(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map_or_else(|_| err.to_string(), |s| s.to_string_lossy().into_owned())
}

/// `type (Screen_Info)` (`rates/public/rates_def.f90:722-752`) as passed to a
/// Python `other_screening`: read-only attributes with upstream's field
/// names (`logT` as `log_t`, `logRho` as `log_rho`).
#[pyclass(name = "ScreenInfo", frozen)]
pub(crate) struct PyScreenInfo {
    sc: ScreenInfo,
}

macro_rules! screen_info_getters {
    ($($field:ident),+ $(,)?) => {
        #[pymethods]
        impl PyScreenInfo {
            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.sc.$field
                }
            )+
        }
    };
}

screen_info_getters!(
    temp, den, log_t, log_rho, zbar, abar, z2bar, zbar13, z1pt58bar, ytot, rr,
    tempi, dtempi, deni, pp, dppdt, dppdd, qlam0z, qlam0zdt, qlam0zdd, taufac,
    taufacdt, xni, dxnidd, aa, daadt, daadd, ntot, a_e,
);

/// Calls the extras object's `other_screening(sc, z1, z2, a1, a2)`, which
/// returns `(screen, dscreendt, dscreendd)`; a raised exception is upstream's
/// non-zero `ierr`.
pub(crate) struct PyOtherScreeningHook {
    pub(crate) py_obj: Arc<Py<PyAny>>,
}

impl OtherScreening for PyOtherScreeningHook {
    /// Each call attaches to the interpreter; calls from the parallel cell
    /// loop would only queue on the GIL.
    fn parallel_safe(&self) -> bool {
        false
    }

    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Python::attach(|py| {
            (|| -> PyResult<ScreenEval> {
                let info = Py::new(py, PyScreenInfo { sc: *sc })?;
                let (scor, dscor_dt, dscor_dd): (f64, f64, f64) = self
                    .py_obj
                    .bind(py)
                    .call_method1("other_screening", (info, z1, z2, a1, a2))?
                    .extract()?;
                Ok(ScreenEval {
                    scor,
                    dscor_dt,
                    dscor_dd,
                })
            })()
            .map_err(|e| {
                RatesError::InvalidOption(format!(
                    "other_screening: {}",
                    py_err_string(py, &e)
                ))
            })
        })
    }
}

/// Calls the extras object's `other_rate_get(ir, name, temp, raw_rate)`
/// (`other_rate_get_interface`, `rates/public/rates_def.f90:786-797`), which
/// returns the revised unscreened rate; a raised exception is upstream's
/// non-zero `ierr`. `ir` is the 1-based reaction id, `name` its
/// `reaction_name(ir)`, `temp` in K; the `T_Factors` argument is not passed.
pub(crate) struct PyOtherRateGetHook {
    pub(crate) py_obj: Arc<Py<PyAny>>,
}

impl OtherRateGet for PyOtherRateGetHook {
    fn other_rate_get(
        &self,
        ir: usize,
        name: &str,
        temp: f64,
        _tf: &TFactors,
        raw_rate: &mut f64,
    ) -> Result<(), RatesError> {
        Python::attach(|py| {
            (|| -> PyResult<f64> {
                self.py_obj
                    .bind(py)
                    .call_method1(
                        "other_rate_get",
                        (ir, name, temp, *raw_rate),
                    )?
                    .extract()
            })()
            .map(|v| *raw_rate = v)
            .map_err(|e| {
                RatesError::InvalidOption(format!(
                    "other_rate_get: {}",
                    py_err_string(py, &e)
                ))
            })
        })
    }
}

/// The arguments of one `other_kap_get` call, as passed to a Python hook:
/// read-only attributes with upstream's names, plus `kap_get(...)`, which
/// evaluates `kap_get` (`kap/public/kap_lib.f90:161-235`) with the star's
/// opacity settings (`s% kap_handle`), species and the given state.
#[pyclass(name = "KapGetCall", frozen)]
pub(crate) struct PyKapGetCall {
    kap_config: KapConfig,
    k: usize,
    chem_id: Vec<usize>,
    xa: Vec<f64>,
    log10_rho: f64,
    log10_t: f64,
    lnfree_e: f64,
    d_lnfree_e_dlnrho: f64,
    d_lnfree_e_dlnt: f64,
    eta: f64,
    d_eta_dlnrho: f64,
    d_eta_dlnt: f64,
    surface: Option<SurfaceCellState>,
}

/// Star values at cell 1 that an `other_kap_get` hook may read for the
/// surface cell (`s% u_flag`, `s% solver_iter`, `s% xh(s% i_u, 1)`,
/// `s% xh_start(s% i_u, 1)`, `s% r(1)`, `s% r_start(1)`, `s% cgrav(1)`,
/// `s% m(1)`, `s% X(1)`).
#[derive(Clone, Copy)]
struct SurfaceCellState {
    u_flag: bool,
    solver_iter: usize,
    xh_u_1: Option<f64>,
    xh_start_u_1: Option<f64>,
    r_1: f64,
    r_start_1: Option<f64>,
    cgrav_1: f64,
    m_1: f64,
    x_1: f64,
}

impl SurfaceCellState {
    fn from_model(model: &spyres_star::StarModel) -> Option<Self> {
        if model.nz == 0 {
            return None;
        }
        // Cell 1 is the first row of the zone-major `xh`.
        let col =
            |xs: &[f64]| model.layout.i_u.and_then(|i| xs.get(i).copied());
        Some(Self {
            u_flag: model.controls.u_flag,
            solver_iter: model.aux.solver_iter,
            xh_u_1: col(&model.xh),
            xh_start_u_1: col(&model.xh_start),
            r_1: model.r[0],
            // `r_start(1)` is reset at the start of the step
            // (`star/private/star_utils.f90:1569`) and set to `r(1)` by the
            // first `set_vars` of the step (`hydro_vars.f90:744`), when `r(1)`
            // is still `exp(lnR(1))` of the start-of-step `lnR`, so it is
            // `exp(lnR_start(1))`; `None` before any start of step.
            r_start_1: model.ln_r_start.first().map(|&l| spyres_math::exp(l)),
            cgrav_1: model.cgrav[0],
            m_1: model.m[0],
            x_1: model.xh_mass[0],
        })
    }
}

type KapGetTuple = (Vec<f64>, f64, f64, f64, Vec<f64>);

#[pymethods]
impl PyKapGetCall {
    /// Cell number, 1-based (`0` when not for a cell).
    #[getter]
    const fn k(&self) -> usize {
        self.k
    }
    /// For the surface cell (`k == 1`), a dict of the star values at cell 1
    /// (`u_flag`, `solver_iter`, `xh_u_1`, `xh_start_u_1`, `r_1`,
    /// `r_start_1`, `cgrav_1`, `m_1`, `x_1`; the `xh_*` entries are `None`
    /// without `u_flag`); `None` for other cells.
    #[getter]
    fn surface<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(sc) = self.surface else {
            return Ok(None);
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("u_flag", sc.u_flag)?;
        d.set_item("solver_iter", sc.solver_iter)?;
        d.set_item("xh_u_1", sc.xh_u_1)?;
        d.set_item("xh_start_u_1", sc.xh_start_u_1)?;
        d.set_item("r_1", sc.r_1)?;
        d.set_item("r_start_1", sc.r_start_1)?;
        d.set_item("cgrav_1", sc.cgrav_1)?;
        d.set_item("m_1", sc.m_1)?;
        d.set_item("x_1", sc.x_1)?;
        Ok(Some(d))
    }
    /// Number of species in the net.
    #[getter]
    fn species(&self) -> usize {
        self.chem_id.len()
    }
    /// Mass fractions of the cell (`species` entries).
    #[getter]
    fn xa(&self) -> Vec<f64> {
        self.xa.clone()
    }
    /// $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$.
    #[getter]
    const fn log10_rho(&self) -> f64 {
        self.log10_rho
    }
    /// $\log_{10}(T / \mathrm{K})$.
    #[getter]
    const fn log10_t(&self) -> f64 {
        self.log10_t
    }
    /// $\ln$ free electrons per nucleon.
    #[getter]
    const fn lnfree_e(&self) -> f64 {
        self.lnfree_e
    }
    /// $\partial \ln f_e / \partial \ln \rho$ at constant $T$.
    #[getter]
    const fn d_lnfree_e_dlnrho(&self) -> f64 {
        self.d_lnfree_e_dlnrho
    }
    /// $\partial \ln f_e / \partial \ln T$ at constant $\rho$.
    #[getter]
    const fn d_lnfree_e_dlnt(&self) -> f64 {
        self.d_lnfree_e_dlnt
    }
    /// Electron degeneracy parameter $\eta$.
    #[getter]
    const fn eta(&self) -> f64 {
        self.eta
    }
    /// $\partial \eta / \partial \ln \rho$ at constant $T$.
    #[getter]
    const fn d_eta_dlnrho(&self) -> f64 {
        self.d_eta_dlnrho
    }
    /// $\partial \eta / \partial \ln T$ at constant $\rho$.
    #[getter]
    const fn d_eta_dlnt(&self) -> f64 {
        self.d_eta_dlnt
    }

    /// `kap_get` at the given state with this star's opacity settings and
    /// species. Returns `(kap_fracs, kap, dlnkap_dlnrho, dlnkap_dlnt,
    /// dlnkap_dxa)`.
    #[allow(clippy::too_many_arguments)]
    fn kap_get(
        &self,
        xa: Vec<f64>,
        log10_rho: f64,
        log10_t: f64,
        lnfree_e: f64,
        d_lnfree_e_dlnrho: f64,
        d_lnfree_e_dlnt: f64,
        eta: f64,
        d_eta_dlnrho: f64,
        d_eta_dlnt: f64,
    ) -> PyResult<KapGetTuple> {
        let out = spyres_kap::kap_get(
            &self.kap_config,
            &self.chem_id,
            &xa,
            log10_rho,
            log10_t,
            lnfree_e,
            d_lnfree_e_dlnrho,
            d_lnfree_e_dlnt,
            eta,
            d_eta_dlnrho,
            d_eta_dlnt,
        )
        .map_err(|e| PyValueError::new_err(format!("kap_get: {e}")))?;
        // `kap_lib.f90:232-233`: composition derivatives not implemented.
        let dlnkap_dxa = vec![0.0; xa.len()];
        Ok((
            out.kap_fracs.to_vec(),
            out.kap,
            out.dlnkap_dln_rho,
            out.dlnkap_dln_t,
            dlnkap_dxa,
        ))
    }
}

/// Calls the extras object's `other_kap_get(call)`, which returns
/// `(kap_fracs, kap, dlnkap_dlnrho, dlnkap_dlnt, dlnkap_dxa)`; a raised
/// exception is upstream's non-zero `ierr`.
pub(crate) struct PyOtherKapGetHook {
    pub(crate) py_obj: Arc<Py<PyAny>>,
}

impl OtherKapGetHook for PyOtherKapGetHook {
    /// As for [`PyOtherScreeningHook`]: calls run one at a time.
    fn parallel_safe(&self) -> bool {
        false
    }

    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        Python::attach(|py| {
            (|| -> PyResult<OtherKapGetResult> {
                let call = Py::new(
                    py,
                    PyKapGetCall {
                        kap_config: args.kap_config.clone(),
                        k: args.k,
                        chem_id: args.chem_id.to_vec(),
                        xa: args.xa.to_vec(),
                        log10_rho: args.log10_rho,
                        log10_t: args.log10_t,
                        lnfree_e: args.lnfree_e,
                        d_lnfree_e_dlnrho: args.d_lnfree_e_dlnrho,
                        d_lnfree_e_dlnt: args.d_lnfree_e_dlnt,
                        eta: args.eta,
                        d_eta_dlnrho: args.d_eta_dlnrho,
                        d_eta_dlnt: args.d_eta_dlnt,
                        surface: if args.k == 1 {
                            SurfaceCellState::from_model(args.model)
                        } else {
                            None
                        },
                    },
                )?;
                let (fracs, kap, dlnkap_dlnrho, dlnkap_dlnt, dlnkap_dxa): KapGetTuple =
                    self.py_obj
                        .bind(py)
                        .call_method1("other_kap_get", (call,))?
                        .extract()?;
                let kap_fracs: [f64; spyres_kap::NUM_KAP_FRACS] =
                    fracs.try_into().map_err(|v: Vec<f64>| {
                        PyValueError::new_err(format!(
                            "kap_fracs has {} entries, expected {}",
                            v.len(),
                            spyres_kap::NUM_KAP_FRACS
                        ))
                    })?;
                Ok(OtherKapGetResult {
                    kap_fracs,
                    kap,
                    dlnkap_dlnrho,
                    dlnkap_dlnt,
                    dlnkap_dxa,
                })
            })()
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "other_kap_get: {}",
                    py_err_string(py, &e)
                ))
            })
        })
    }
}

/// Calls the extras object's `set_op_mono_factors(state)`
/// (`s% set_op_mono_factors`, `star/private/net.f90:676-683`), which returns
/// `op_mono_factors(1:species)`. `state` holds `species`, `chem_names`,
/// `net_iso_<name>` (1-based, for each species of the net) and `x_ctrl`; a
/// raised exception is upstream's non-zero `ierr`.
pub(crate) struct PySetOpMonoFactorsHook {
    pub(crate) py_obj: Arc<Py<PyAny>>,
}

impl SetOpMonoFactorsHook for PySetOpMonoFactorsHook {
    fn set_op_mono_factors(
        &self,
        args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError> {
        Python::attach(|py| {
            (|| -> PyResult<Vec<f64>> {
                let state = pyo3::types::PyDict::new(py);
                state.set_item("species", args.chem_id.len())?;
                state.set_item("chem_names", args.names.to_vec())?;
                for (i, name) in args.names.iter().enumerate() {
                    state.set_item(format!("net_iso_{name}"), i + 1)?;
                }
                state.set_item("x_ctrl", args.x_ctrl.to_vec())?;
                self.py_obj
                    .bind(py)
                    .call_method1("set_op_mono_factors", (state,))?
                    .extract()
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "set_op_mono_factors: {}",
                    py_err_string(py, &e)
                ))
            })
        })
    }
}

fn build_set_rate_factors_snapshot<'py>(
    py: Python<'py>,
    model: &StarModel,
    net_info: &NetGeneralInfo,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let snap = PyDict::new(py);
    snap.set_item("case_dir", case_dir)?;
    set_star_control_scalars(&snap, model)?;
    set_user_controls(&snap, &model.controls)?;
    snap.set_item("model_number", model.model_number)?;
    snap.set_item("star_age", model.star_age)?;
    snap.set_item("mstar", model.mstar)?;
    snap.set_item("nz", model.nz)?;
    snap.set_item("species", model.species)?;
    snap.set_item("net_name", model.job.net_name.trim_end())?;
    snap.set_item("new_net_name", model.job.new_net_name.trim_end())?;
    snap.set_item("change_net", model.job.change_net)?;
    snap.set_item("change_initial_net", model.job.change_initial_net)?;
    snap.set_item(
        "num_special_rate_factors",
        model.job.num_special_rate_factors,
    )?;
    snap.set_item(
        "reaction_for_special_factor",
        PyList::new(py, &model.job.reaction_for_special_factor)?,
    )?;
    snap.set_item(
        "special_rate_factor",
        PyList::new(py, &model.job.special_rate_factor)?,
    )?;
    let chem_names: Vec<&str> = model
        .iso_names
        .iter()
        .take(model.species.min(model.iso_names.len()))
        .map(String::as_str)
        .collect();
    snap.set_item("chem_names", PyList::new(py, &chem_names)?)?;
    let net_iso = PyDict::new(py);
    for (j, name) in chem_names.iter().enumerate() {
        net_iso.set_item(*name, j + 1)?;
        snap.set_item(format!("net_iso_{name}"), j + 1)?;
    }
    snap.set_item("net_iso", net_iso)?;
    let reaction_names: Vec<&str> =
        net_info.reactions.iter().map(|r| r.name.as_str()).collect();
    snap.set_item("num_reactions", net_info.num_reactions)?;
    snap.set_item("reaction_names", PyList::new(py, &reaction_names)?)?;
    let rxn_ptr = PyDict::new(py);
    for (idx, name) in reaction_names.iter().enumerate() {
        rxn_ptr.set_item(*name, idx + 1)?;
    }
    snap.set_item("net_reaction_by_name", rxn_ptr)?;
    let cur_factors = match &model.aux.rate_factors {
        Some((def, f))
            if *def == model.net_definition
                && f.len() == net_info.num_reactions =>
        {
            f.clone()
        }
        _ => vec![1.0_f64; net_info.num_reactions],
    };
    snap.set_item("rate_factors", PyList::new(py, &cur_factors)?)?;
    Ok(snap)
}

fn accepts_two_positional_args(
    py: Python<'_>,
    meth: &Bound<'_, PyAny>,
) -> bool {
    let Ok(inspect) = py.import("inspect") else {
        return false;
    };
    let Ok(sig) = inspect.call_method1("signature", (meth,)) else {
        return false;
    };
    let Ok(params) = sig.getattr("parameters") else {
        return false;
    };
    let Ok(vals) = params.call_method0("values") else {
        return false;
    };
    let Ok(iter) = vals.try_iter() else {
        return false;
    };
    let mut pos_count = 0_usize;
    for item in iter.flatten() {
        let Ok(kind_obj) = item.getattr("kind") else {
            continue;
        };
        let Ok(kind_name) =
            kind_obj.getattr("name").and_then(|n| n.extract::<String>())
        else {
            continue;
        };
        if kind_name == "VAR_POSITIONAL" {
            return true;
        }
        if matches!(
            kind_name.as_str(),
            "POSITIONAL_ONLY" | "POSITIONAL_OR_KEYWORD"
        ) {
            pos_count += 1;
            if pos_count >= 2 {
                return true;
            }
        }
    }
    false
}

fn parse_py_rate_factors(
    res: &Bound<'_, PyAny>,
    net_info: &NetGeneralInfo,
) -> PyResult<Vec<f64>> {
    let n = net_info.num_reactions;
    if let Ok(d) = res.cast::<PyDict>() {
        let mut factors = vec![1.0_f64; n];
        for (k_obj, v_obj) in d.iter() {
            let name: String = k_obj.extract().map_err(|_| {
                PyValueError::new_err("reaction key must be a str")
            })?;
            let trimmed = name.trim();
            let Some(idx1) = net_info.reaction_index_by_name(trimmed) else {
                return Err(PyValueError::new_err(format!(
                    "unknown reaction '{trimmed}' for network '{}'",
                    net_info.net_filename
                )));
            };
            if v_obj.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "rate factor for '{trimmed}' must be float, got bool"
                )));
            }
            let fac: f64 = v_obj.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "rate factor for '{trimmed}' must be finite float"
                ))
            })?;
            if !fac.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "rate factor for '{trimmed}' is non-finite ({fac})"
                )));
            }
            factors[idx1 - 1] = fac;
        }
        return Ok(factors);
    }
    if res.is_none()
        || res.is_instance_of::<PyString>()
        || res.is_instance_of::<PyBytes>()
        || res.is_instance_of::<PyBool>()
    {
        return Err(PyValueError::new_err(format!(
            "expected length-{n} sequence or {{reaction: factor}} dict, got {}",
            res.get_type().name()?
        )));
    }
    let factors = if let Ok(arr) = res.extract::<PyReadonlyArray1<'_, f64>>() {
        arr.as_slice()?.to_vec()
    } else if let Ok(iter) = res.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let item = item?;
            if item.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(
                    "rate factor entries must be float, got bool",
                ));
            }
            let fac: f64 = item.extract()?;
            out.push(fac);
        }
        out
    } else {
        return Err(PyValueError::new_err(format!(
            "expected length-{n} sequence or {{reaction: factor}} dict, got {}",
            res.get_type().name()?
        )));
    };
    if factors.len() != n {
        return Err(PyValueError::new_err(format!(
            "expected {n} rate factors for network '{}', got {}",
            net_info.net_filename,
            factors.len()
        )));
    }
    for (idx, &fac) in factors.iter().enumerate() {
        if !fac.is_finite() {
            return Err(PyValueError::new_err(format!(
                "rate factor at index {idx} is non-finite ({fac})"
            )));
        }
    }
    Ok(factors)
}

pub(crate) fn call_py_set_rate_factors(
    py_obj: &Bound<'_, PyAny>,
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    case_dir: &str,
) -> Result<(), StarError> {
    let py = py_obj.py();
    (|| -> PyResult<()> {
        let snap =
            build_set_rate_factors_snapshot(py, model, net_info, case_dir)?;
        let meth = py_obj.getattr("set_rate_factors")?;
        let res = if accepts_two_positional_args(py, &meth) {
            let reaction_names: Vec<&str> =
                net_info.reactions.iter().map(|r| r.name.as_str()).collect();
            meth.call1((snap, PyList::new(py, &reaction_names)?))?
        } else {
            meth.call1((snap,))?
        };
        let factors = parse_py_rate_factors(&res, net_info)?;
        model.aux.rate_factors = Some((model.net_definition, factors));
        Ok(())
    })()
    .map_err(|e| {
        StarError::InvalidInput(format!(
            "set_rate_factors: {}",
            py_err_string(py, &e)
        ))
    })
}
