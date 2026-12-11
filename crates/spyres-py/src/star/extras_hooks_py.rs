// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` trait adapters bridging Python `other_*` physics and mesh hooks into
//! `spyres_star` (`StarModelHook`, `OtherSurfacePtHook`,
//! `OtherOvershootingSchemeHook`, `OtherMeshFunctionsHook`, etc.) (`#148`).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use spyres_star::inlist::runner::ExtrasDirective;
use spyres_star::mix::overshoot::{
    eval_conv_bdy_hp, eval_over_bdy_params, OverBdyAnchorCache,
};
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHook, OtherBeforeStructBurnMix,
    OtherOvershootingSchemeHook, OtherSurfacePtHook, StarModelHook,
};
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
