// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` trait adapters bridging Python `other_*` physics and mesh hooks into
//! `spyres_star` (`StarModelHook`, `OtherSurfacePtHook`,
//! `OtherOvershootingSchemeHook`, `OtherMeshFunctionsHook`, etc.) (`#148`).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use spyres_star::inlist::runner::ExtrasDirective;
use spyres_star::mix::overshoot::{
    eval_conv_bdy_hp, eval_over_bdy_params, OverBdyAnchorCache,
};
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHook, OtherAsteroFreqCorrArgs,
    OtherAsteroFreqCorrHook, OtherAsteroFreqCorrOut, OtherBeforeStructBurnMix,
    OtherDiffusionCoefficientsArgs, OtherDiffusionCoefficientsHook,
    OtherDiffusionFactorHook, OtherDiffusionHook, OtherEpsGravHook,
    OtherOvershootingSchemeHook, OtherSurfacePtHook, StarModelHook,
};
use spyres_star::state::star_ad::{StarAdOrder1, NUM_STAR_AD_VARS};
use spyres_star::{
    OtherMeshDeltaCoeffFactorHook, OtherMeshFunctionColumn,
    OtherMeshFunctionsHook, StarError, StarModel, SurfPt,
};

use super::extras_adapter_setup_py::{format_py_err, PyAdapterState};
use super::extras_directives_py::parse_star_directive;
use super::extras_snapshot_arrays_py::build_star_snapshot;
use super::extras_updates_py::apply_alpha_mlt_py_value;
use crate::star::star_helpers_py::to_py_err;

/// Callable attached to `other_overshooting_scheme` snapshots so Python hooks
/// can evaluate `eval_over_bdy_params(i_bdy, f0)` directly via
/// `OverBdyAnchorCache` for arbitrary tapered `f0` values.
#[pyclass]
struct PyOverBdyEvaluator {
    anchor: OverBdyAnchorCache,
}

#[pymethods]
impl PyOverBdyEvaluator {
    fn __call__(
        &self,
        i_bdy: usize,
        f0: f64,
    ) -> PyResult<(usize, f64, f64, f64)> {
        if i_bdy != self.anchor.boundary_index() {
            return Err(PyValueError::new_err(format!(
                "eval_over_bdy_params called for boundary {i_bdy} != active boundary {}",
                self.anchor.boundary_index()
            )));
        }
        self.anchor.eval_at(f0).map_err(to_py_err)
    }
}

pub(super) struct PyOtherOvershootingSchemeHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherOvershootingSchemeHook for PyOtherOvershootingSchemeHook {
    fn eval_overshooting(
        &self,
        model: &StarModel,
        i: usize,
        j: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, StarError> {
        self.state.take_pending_star_err()?;
        let anchor = OverBdyAnchorCache::from_model(model, i)?;
        let n_bdy = model.aux.mixing.conv_bdy_loc.len();
        let set_f0 = model
            .controls
            .mix_wind
            .overshoot_sets
            .get(j)
            .map_or(0.0, |s| s.f0);
        let mut conv_bdy_hp = Vec::with_capacity(n_bdy);
        let mut over_bdy_k = Vec::with_capacity(n_bdy);
        let mut over_bdy_r = Vec::with_capacity(n_bdy);
        let mut over_bdy_d = Vec::with_capacity(n_bdy);
        let mut over_bdy_vc = Vec::with_capacity(n_bdy);
        for b in 0..n_bdy {
            let hp = if b == i {
                anchor.hp_cb()
            } else {
                eval_conv_bdy_hp(model, b).unwrap_or(0.0)
            };
            let (k_ob, r_ob, d_ob, vc_ob) = if b == i {
                anchor.eval_at(set_f0)?
            } else {
                eval_over_bdy_params(model, b, set_f0)
                    .unwrap_or((0, 0.0, 0.0, 0.0))
            };
            conv_bdy_hp.push(hp);
            over_bdy_k.push(k_ob);
            over_bdy_r.push(r_ob);
            over_bdy_d.push(d_ob);
            over_bdy_vc.push(vc_ob);
        }

        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let call_res =
                (|| -> PyResult<Option<(isize, isize, Vec<f64>, Vec<f64>)>> {
                    let snap =
                        build_star_snapshot(py, model, &case_dir, false)?;
                    snap.set_item(
                        "conv_bdy_hp",
                        PyList::new(py, &conv_bdy_hp)?,
                    )?;
                    snap.set_item("over_bdy_k", PyList::new(py, &over_bdy_k)?)?;
                    snap.set_item("over_bdy_r", PyList::new(py, &over_bdy_r)?)?;
                    snap.set_item("over_bdy_d", PyList::new(py, &over_bdy_d)?)?;
                    snap.set_item(
                        "over_bdy_vc",
                        PyList::new(py, &over_bdy_vc)?,
                    )?;
                    let eval_fn = Py::new(py, PyOverBdyEvaluator { anchor })?;
                    snap.set_item("eval_over_bdy_params", eval_fn)?;
                    let res = self.py_obj.bind(py).call_method1(
                        "other_overshooting_scheme",
                        (snap, i, j),
                    )?;
                    if res.is_none() {
                        return Ok(None);
                    }
                    Ok(Some(res.extract()?))
                })()
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_overshooting_scheme: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let Some((ka, kb, d_vec, vc_vec)) = call_res else {
                return Ok(None);
            };
            if ka < 0 || kb < 0 {
                return Err(StarError::InvalidInput(format!(
                    "other_overshooting_scheme returned negative index bounds (k_a={ka}, k_b={kb})"
                )));
            }
            if d_vec.len() != nz || vc_vec.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_overshooting_scheme returned arrays len ({}, {}) != nz={nz}",
                    d_vec.len(),
                    vc_vec.len()
                )));
            }
            d_out[..nz].copy_from_slice(&d_vec);
            vc_out[..nz].copy_from_slice(&vc_vec);
            Ok(Some((ka as usize, kb as usize)))
        })
    }
}

/// `other_before_struct_burn_mix(id, dt, res)` forwarded to the handler's
/// `other_before_struct_burn_mix(star, dt)`
/// (`star/private/struct_burn_mix.f90:64-67`). Its result is a directive
/// like an `extras_start_step` result, with `ops` and `continue_with`
/// (see [`crate::star::extras_ops_py`]); `relax_to_star_cut` is not available inside
/// the solve.
pub(super) struct PyOtherBeforeStructBurnMixHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherBeforeStructBurnMix for PyOtherBeforeStructBurnMixHook {
    fn call(
        &self,
        model: &mut StarModel,
        dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        let mut name = String::from("other_before_struct_burn_mix");
        loop {
            let (dir, req) = Python::attach(|py| {
                let wrap = |e: &PyErr| {
                    StarError::InvalidInput(format!(
                        "{name}: {}",
                        format_py_err(py, e)
                    ))
                };
                let snap = build_star_snapshot(py, model, &case_dir, false)
                    .map_err(|e| wrap(&e))?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1(name.as_str(), (snap, dt))
                    .map_err(|e| wrap(&e))?;
                let req = crate::star::extras_ops_py::extract_ops_request(
                    &res,
                    &name,
                    self.py_obj.bind(py),
                )
                .map_err(|e| wrap(&e))?;
                let dir = parse_star_directive(
                    &res,
                    "other_before_struct_burn_mix",
                    false,
                    model,
                )
                .map_err(|e| wrap(&e))?;
                Ok::<_, StarError>((dir, req))
            })?;
            let Some(req) = req else {
                return Ok(dir);
            };
            let case_path = self.state.staged_dir_path().ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "{name}: no staged case directory to resolve op file \
                     names against"
                ))
            })?;
            let logs_dir = self.state.logs_dir_path();
            let run = self.state.ops_run(&case_path, logs_dir.as_deref());
            crate::star::extras_ops_py::run_star_ops(
                req.ops, model, &run, &name, None,
            )?;
            match req.continue_with {
                Some(next) => name = next,
                None => return Ok(dir),
            }
        }
    }
}

pub(super) struct PyOtherCgravHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl StarModelHook for PyOtherCgravHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_cgrav", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_cgrav: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            if let Ok(vals) = res.extract::<Vec<f64>>() {
                if vals.len() != model.nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_cgrav returned {} values for nz = {}",
                        vals.len(),
                        model.nz
                    )));
                }
                model.cgrav = vals;
            } else {
                let scalar = res.extract::<f64>().map_err(|e| {
                    StarError::InvalidInput(format_py_err(py, &e))
                })?;
                model.cgrav.fill(scalar);
            }
            Ok(())
        })
    }
}

/// `other_alpha_mlt` returns `ierr` to `set_hydro_vars`
/// (`star/private/hydro_vars.f90:572-579`), so Python errors fail the
/// evaluation here.
/// `other_opacity_factor(id, ierr)` sets `s% extra_opacity_factor(1:nz)`
/// (`star/private/micro.f90:152-156`). The Python hook returns `nz` values,
/// one scalar for every zone, or `None` to leave the array as it is.
pub(super) struct PyOtherOpacityFactorHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl StarModelHook for PyOtherOpacityFactorHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_opacity_factor", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_opacity_factor: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            let nz = model.nz;
            model.aux.extra_opacity_factor.resize(nz, 0.0);
            if let Ok(vals) = res.extract::<Vec<f64>>() {
                if vals.len() != nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_opacity_factor returned {} values for nz = {nz}",
                        vals.len()
                    )));
                }
                model.aux.extra_opacity_factor[..nz].copy_from_slice(&vals);
            } else {
                let scalar = res.extract::<f64>().map_err(|e| {
                    StarError::InvalidInput(format_py_err(py, &e))
                })?;
                model.aux.extra_opacity_factor[..nz].fill(scalar);
            }
            Ok(())
        })
    }
}

pub(super) struct PyOtherAlphaMltHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl StarModelHook for PyOtherAlphaMltHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_alpha_mlt", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            apply_alpha_mlt_py_value(model, &res, "other_alpha_mlt", true)
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_alpha_mlt: {}",
                        format_py_err(py, &e)
                    ))
                })
        })
    }
}

/// `other_surface_PT` returns `ierr` to `set_Teff_info_for_eqns`
/// (`star/private/hydro_vars.f90:435-440`), so Python errors fail the
/// evaluation here. The Python method `other_surface_pt(state,
/// skip_partials)` returns a dict with the ten outputs of
/// `other_surface_PT_interface` (`star_data/public/star_data_def.inc:964-975`):
/// `lnT_surf`, `dlnT_dL`, `dlnT_dlnR`, `dlnT_dlnM`, `dlnT_dlnkap`, `lnP_surf`,
/// `dlnP_dL`, `dlnP_dlnR`, `dlnP_dlnM`, `dlnP_dlnkap`. A missing key is an
/// error: upstream's outputs are `intent(out)` and have no default.
pub(super) struct PyOtherSurfacePtHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherSurfacePtHook for PyOtherSurfacePtHook {
    fn eval(
        &self,
        model: &StarModel,
        skip_partials: bool,
    ) -> Result<SurfPt, StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let err = |e: &PyErr| {
                StarError::InvalidInput(format!(
                    "other_surface_PT: {}",
                    format_py_err(py, e)
                ))
            };
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| err(&e))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_surface_pt", (snap, skip_partials))
                .map_err(|e| err(&e))?;
            let d = res.cast::<PyDict>().map_err(|_| {
                StarError::InvalidInput(String::from(
                    "other_surface_PT: hook must return a dict",
                ))
            })?;
            let get = |key: &str| -> Result<f64, StarError> {
                let Some(v) = d.get_item(key).map_err(|e| err(&e))? else {
                    return Err(StarError::InvalidInput(format!(
                        "other_surface_PT: missing '{key}'"
                    )));
                };
                v.extract::<f64>().map_err(|e| err(&e))
            };
            Ok(SurfPt {
                ln_t: get("lnT_surf")?,
                dlnt_dl: get("dlnT_dL")?,
                dlnt_dlnr: get("dlnT_dlnR")?,
                dlnt_dlnm: get("dlnT_dlnM")?,
                dlnt_dlnkap: get("dlnT_dlnkap")?,
                ln_p: get("lnP_surf")?,
                dlnp_dl: get("dlnP_dL")?,
                dlnp_dlnr: get("dlnP_dlnR")?,
                dlnp_dlnm: get("dlnP_dlnM")?,
                dlnp_dlnkap: get("dlnP_dlnkap")?,
            })
        })
    }
}

pub(super) struct PyOtherAdjustMltGradtFractionHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherAdjustMltGradtFractionHook for PyOtherAdjustMltGradtFractionHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_adjust_mlt_gradt_fraction", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_adjust_mlt_gradt_fraction: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            let vals: Vec<f64> = res.extract().map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradt_fraction: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if vals.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_adjust_mlt_gradt_fraction returned {} values for nz = {nz}",
                    vals.len()
                )));
            }
            model.aux.mixing.adjust_mlt_gradt_fraction[..nz]
                .copy_from_slice(&vals);
            Ok(())
        })
    }
}

pub(super) struct PyOtherMeshDeltaCoeffFactorHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherMeshDeltaCoeffFactorHook for PyOtherMeshDeltaCoeffFactorHook {
    fn eval_mesh_delta_coeff_factor(
        &self,
        model: &StarModel,
        mesh_delta_coeff_factor: &mut [f64],
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let current =
                PyList::new(py, mesh_delta_coeff_factor.iter().copied())
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_mesh_delta_coeff_factor", (snap, current))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_delta_coeff_factor: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(());
            }
            let vals: Vec<f64> = res.extract().map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_mesh_delta_coeff_factor: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if vals.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_mesh_delta_coeff_factor returned {} values for nz = {nz}",
                    vals.len()
                )));
            }
            if !vals.iter().all(|v| v.is_finite()) {
                return Err(StarError::InvalidInput(String::from(
                    "other_mesh_delta_coeff_factor returned non-finite factor",
                )));
            }
            mesh_delta_coeff_factor[..nz].copy_from_slice(&vals);
            Ok(())
        })
    }
}

pub(super) struct PyOtherMeshFunctionsHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherMeshFunctionsHook for PyOtherMeshFunctionsHook {
    fn eval_other_mesh_functions(
        &self,
        model: &StarModel,
    ) -> Result<Vec<OtherMeshFunctionColumn>, StarError> {
        self.state.take_pending_star_err()?;
        let nz = model.nz;
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_mesh_functions", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_functions: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(Vec::new());
            }
            let cols: Vec<(String, bool, Vec<f64>)> =
                res.extract().map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_mesh_functions: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let mut out = Vec::with_capacity(cols.len());
            for (name, is_xa_function, vals) in cols {
                if vals.len() != nz {
                    return Err(StarError::InvalidInput(format!(
                        "other_mesh_functions column '{name}' has len {} != nz = {nz}",
                        vals.len()
                    )));
                }
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(StarError::InvalidInput(format!(
                        "other_mesh_functions column '{name}' contains non-finite values"
                    )));
                }
                out.push(OtherMeshFunctionColumn {
                    name,
                    is_xa_function,
                    vals,
                });
            }
            Ok(out)
        })
    }
}

fn extract_finite_f64(val: &Bound<'_, PyAny>, ctx: &str) -> PyResult<f64> {
    if val.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: expected finite float, got bool"
        )));
    }
    let v: f64 = val.extract().map_err(|_| {
        PyValueError::new_err(format!("{ctx}: expected finite float"))
    })?;
    if !v.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: expected finite float, got {v}"
        )));
    }
    Ok(v)
}

fn extract_finite_f64_vec(
    val: &Bound<'_, PyAny>,
    expected_len: usize,
    ctx: &str,
) -> PyResult<Vec<f64>> {
    if val.is_instance_of::<PyDict>() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: expected sequence of {expected_len} finite floats, got dict"
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for (idx, item) in val.try_iter()?.enumerate() {
        out.push(extract_finite_f64(&item?, &format!("{ctx}[{idx}]"))?);
    }
    if out.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{ctx}: expected {expected_len} values, got {}",
            out.len()
        )));
    }
    Ok(out)
}

fn reject_unknown_keys(
    d: &Bound<'_, PyDict>,
    allowed: &[&str],
    ctx: &str,
) -> PyResult<()> {
    for (k_obj, _) in d.iter() {
        let key: String = k_obj.extract().map_err(|_| {
            PyValueError::new_err(format!("{ctx}: dict keys must be str"))
        })?;
        if !allowed.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{ctx}: unexpected key '{key}'"
            )));
        }
    }
    Ok(())
}

fn req_finite_f64(
    d: &Bound<'_, PyDict>,
    key: &str,
    ctx: &str,
) -> PyResult<f64> {
    let Some(v) = d.get_item(key)? else {
        return Err(PyValueError::new_err(format!(
            "{ctx}: missing required key '{key}'"
        )));
    };
    extract_finite_f64(&v, &format!("{ctx}.{key}"))
}

/// Bridges Python `other_astero_freq_corr(model, args)` to
/// [`OtherAsteroFreqCorrHook`].
pub(super) struct PyOtherAsteroFreqCorrHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherAsteroFreqCorrHook for PyOtherAsteroFreqCorrHook {
    fn call(
        &self,
        args: &OtherAsteroFreqCorrArgs<'_>,
    ) -> Result<OtherAsteroFreqCorrOut, StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        let n_modes = args.model_freqs.len();
        Python::attach(|py| {
            (|| -> PyResult<OtherAsteroFreqCorrOut> {
                let snap =
                    build_star_snapshot(py, args.model, &case_dir, false)?;
                let py_args = PyDict::new(py);
                py_args.set_item("radial_only", args.radial_only)?;
                py_args.set_item(
                    "model_freqs",
                    PyList::new(py, args.model_freqs)?,
                )?;
                py_args.set_item(
                    "model_inertias",
                    PyList::new(py, args.model_inertias)?,
                )?;
                py_args.set_item(
                    "freq_target",
                    PyList::new(py, args.freq_target)?,
                )?;
                py_args.set_item(
                    "freq_sigma",
                    PyList::new(py, args.freq_sigma)?,
                )?;
                py_args.set_item("dnu_obs", args.dnu_obs)?;
                py_args.set_item("numax_obs", args.numax_obs)?;
                py_args.set_item("nu_max_uhz", args.nu_max_uhz)?;
                py_args.set_item("delta_nu_uhz", args.delta_nu_uhz)?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1("other_astero_freq_corr", (snap, py_args))?;
                let d = res.cast::<PyDict>().map_err(|_| {
                    PyValueError::new_err(
                        "expected dict with corrected, a_div_r, correction_r, \
                         surf_coef1, surf_coef2, delta_nu_uhz",
                    )
                })?;
                reject_unknown_keys(
                    d,
                    &[
                        "corrected",
                        "a_div_r",
                        "correction_r",
                        "surf_coef1",
                        "surf_coef2",
                        "delta_nu_uhz",
                    ],
                    "other_astero_freq_corr",
                )?;
                let Some(corr_obj) = d.get_item("corrected")? else {
                    return Err(PyValueError::new_err(
                        "missing required key 'corrected'",
                    ));
                };
                let corrected = extract_finite_f64_vec(
                    &corr_obj,
                    n_modes,
                    "other_astero_freq_corr.corrected",
                )?;
                Ok(OtherAsteroFreqCorrOut {
                    corrected,
                    a_div_r: req_finite_f64(
                        d,
                        "a_div_r",
                        "other_astero_freq_corr",
                    )?,
                    correction_r: req_finite_f64(
                        d,
                        "correction_r",
                        "other_astero_freq_corr",
                    )?,
                    surf_coef1: req_finite_f64(
                        d,
                        "surf_coef1",
                        "other_astero_freq_corr",
                    )?,
                    surf_coef2: req_finite_f64(
                        d,
                        "surf_coef2",
                        "other_astero_freq_corr",
                    )?,
                    delta_nu_uhz: req_finite_f64(
                        d,
                        "delta_nu_uhz",
                        "other_astero_freq_corr",
                    )?,
                })
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_astero_freq_corr: {}",
                    format_py_err(py, &e)
                ))
            })
        })
    }
}

/// Bridges Python `other_diffusion(model, dt)` to [`OtherDiffusionHook`].
pub(super) struct PyOtherDiffusionHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherDiffusionHook for PyOtherDiffusionHook {
    fn call(&self, model: &mut StarModel, dt: f64) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        let expected = model.nz * model.species;
        Python::attach(|py| {
            let edv = (|| -> PyResult<Option<Vec<f64>>> {
                let snap = build_star_snapshot(py, model, &case_dir, false)?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1("other_diffusion", (snap, dt))?;
                if res.is_none() {
                    return Ok(None);
                }
                let d = res.cast::<PyDict>().map_err(|_| {
                    PyValueError::new_err(
                        "expected None or dict with optional key 'edv'",
                    )
                })?;
                reject_unknown_keys(d, &["edv"], "other_diffusion")?;
                match d.get_item("edv")? {
                    Some(v) => Ok(Some(extract_finite_f64_vec(
                        &v,
                        expected,
                        "other_diffusion.edv",
                    )?)),
                    None => Ok(None),
                }
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_diffusion: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if let Some(vals) = edv {
                model.aux.edv.resize(expected, 0.0);
                model.aux.edv[..expected].copy_from_slice(&vals);
            }
            Ok(())
        })
    }
}

/// Bridges Python `other_diffusion_coefficients(args, state)` to
/// [`OtherDiffusionCoefficientsHook`]. Because the Rust trait method returns
/// `()`, Python exceptions and invalid return values are recorded into
/// `PyAdapterState` via `record_py_err`.
pub(super) struct PyOtherDiffusionCoefficientsHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherDiffusionCoefficientsHook for PyOtherDiffusionCoefficientsHook {
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        args: &OtherDiffusionCoefficientsArgs<'_>,
        d_diff: &mut [f64],
        k_diff: &mut [f64],
        z_diff: &mut [f64],
        z_diff1: &mut [f64],
        z_diff2: &mut [f64],
        ath: &mut [f64],
    ) {
        Python::attach(|py| {
            let res = (|| -> PyResult<()> {
                let py_args = PyDict::new(py);
                py_args.set_item("k", args.k)?;
                py_args.set_item("nc", args.nc)?;
                py_args.set_item("m", args.m)?;
                py_args.set_item("rho", args.rho)?;
                py_args.set_item("t", args.t)?;
                py_args.set_item("a", PyList::new(py, args.a)?)?;
                py_args.set_item("x", PyList::new(py, args.x)?)?;
                py_args.set_item("z", PyList::new(py, args.z)?)?;
                py_args.set_item("c", PyList::new(py, args.c)?)?;
                py_args.set_item("charge", PyList::new(py, args.charge)?)?;
                py_args.set_item("na", PyList::new(py, args.na)?)?;

                let py_state = PyDict::new(py);
                py_state.set_item("d_diff", PyList::new(py, &*d_diff)?)?;
                py_state.set_item("k_diff", PyList::new(py, &*k_diff)?)?;
                py_state.set_item("z_diff", PyList::new(py, &*z_diff)?)?;
                py_state.set_item("z_diff1", PyList::new(py, &*z_diff1)?)?;
                py_state.set_item("z_diff2", PyList::new(py, &*z_diff2)?)?;
                py_state.set_item("ath", PyList::new(py, &*ath)?)?;

                let out = self.py_obj.bind(py).call_method1(
                    "other_diffusion_coefficients",
                    (py_args, py_state),
                )?;
                if out.is_none() {
                    return Ok(());
                }
                let d = out.cast::<PyDict>().map_err(|_| {
                    PyValueError::new_err(
                        "expected None or dict of Burgers coefficient arrays",
                    )
                })?;
                let keys =
                    ["d_diff", "k_diff", "z_diff", "z_diff1", "z_diff2", "ath"];
                reject_unknown_keys(d, &keys, "other_diffusion_coefficients")?;
                let bufs: [(&str, &mut [f64]); 6] = [
                    ("d_diff", d_diff),
                    ("k_diff", k_diff),
                    ("z_diff", z_diff),
                    ("z_diff1", z_diff1),
                    ("z_diff2", z_diff2),
                    ("ath", ath),
                ];
                let mut parsed: Vec<(usize, Vec<f64>)> = Vec::new();
                for (idx, (name, buf)) in bufs.iter().enumerate() {
                    if let Some(val) = d.get_item(*name)? {
                        let vals = extract_finite_f64_vec(
                            &val,
                            buf.len(),
                            &format!("other_diffusion_coefficients.{name}"),
                        )?;
                        parsed.push((idx, vals));
                    }
                }
                let mut_bufs = bufs;
                for (idx, vals) in parsed {
                    mut_bufs[idx].1.copy_from_slice(&vals);
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.state.record_py_err(
                    "other_diffusion_coefficients",
                    format_py_err(py, &e),
                );
            }
        });
    }
}

/// Bridges Python `other_diffusion_factor(model, current)` to
/// [`OtherDiffusionFactorHook`].
pub(super) struct PyOtherDiffusionFactorHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherDiffusionFactorHook for PyOtherDiffusionFactorHook {
    fn call(
        &self,
        model: &StarModel,
        extra_diffusion_factor: &mut [f64],
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let case_dir = self.state.staged_dir_string();
        let expected = extra_diffusion_factor.len();
        Python::attach(|py| {
            let vals = (|| -> PyResult<Option<Vec<f64>>> {
                let snap = build_star_snapshot(py, model, &case_dir, false)?;
                let current =
                    PyList::new(py, extra_diffusion_factor.iter().copied())?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1("other_diffusion_factor", (snap, current))?;
                if res.is_none() {
                    return Ok(None);
                }
                Ok(Some(extract_finite_f64_vec(
                    &res,
                    expected,
                    "other_diffusion_factor",
                )?))
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_diffusion_factor: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if let Some(v) = vals {
                extra_diffusion_factor.copy_from_slice(&v);
            }
            Ok(())
        })
    }
}

/// Bridges Python `other_eps_grav(model, k, dt)` to [`OtherEpsGravHook`].
pub(super) struct PyOtherEpsGravHook {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) state: Arc<PyAdapterState>,
}

impl OtherEpsGravHook for PyOtherEpsGravHook {
    fn call(
        &self,
        model: &mut StarModel,
        k: usize,
        dt: f64,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if k >= model.eps_grav_ad.len() {
            return Err(StarError::InvalidInput(format!(
                "other_eps_grav: cell index {k} out of range (len={})",
                model.eps_grav_ad.len()
            )));
        }
        let case_dir = self.state.staged_dir_string();
        let cur_val = model.eps_grav_ad[k].val;
        Python::attach(|py| {
            let update = (|| -> PyResult<Option<StarAdOrder1>> {
                let snap = build_star_snapshot(py, model, &case_dir, false)?;
                snap.set_item("eps_grav_ad_k", cur_val)?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1("other_eps_grav", (snap, k, dt))?;
                if res.is_none() {
                    return Ok(None);
                }
                if let Ok(d) = res.cast::<PyDict>() {
                    reject_unknown_keys(d, &["val", "d1"], "other_eps_grav")?;
                    let val = req_finite_f64(d, "val", "other_eps_grav")?;
                    let mut ad = StarAdOrder1::constant(val);
                    if let Some(d1_obj) = d.get_item("d1")? {
                        let d1 = extract_finite_f64_vec(
                            &d1_obj,
                            NUM_STAR_AD_VARS,
                            "other_eps_grav.d1",
                        )?;
                        ad.d1.copy_from_slice(&d1);
                    }
                    return Ok(Some(ad));
                }
                let val = extract_finite_f64(&res, "other_eps_grav")?;
                Ok(Some(StarAdOrder1::constant(val)))
            })()
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_eps_grav: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if let Some(ad) = update {
                model.eps_grav_ad[k] = ad;
            }
            Ok(())
        })
    }
}
