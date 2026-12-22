// SPDX-License-Identifier: GPL-3.0-or-later
//! [`StarExtras`] trait implementation for [`PyStarExtrasAdapter`] (`#148`).

use std::path::Path;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use spyres_star::inlist::runner::{
    install_star_aux_hooks, ExtrasDirective, RspBuildOutcome, StarExtras,
};
use spyres_star::mesh::remove_surface_cut::remove_surface_at_cell_k;
use spyres_star::micro::other_hooks::{
    OtherKapGetHandle, OtherKapGetOpMonoHandle, OtherNetDerivsHandle,
    OtherNetGetHandle, OtherRateGetHandle, OtherScreeningHandle,
    SetOpMonoFactorsHandle,
};
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHandle, OtherAsteroFreqCorrHandle,
    OtherBeforeStructBurnMixHandle, OtherDiffusionCoefficientsHandle,
    OtherDiffusionFactorHandle, OtherDiffusionHandle, OtherEpsGravHandle,
    OtherOvershootingSchemeHandle, OtherSurfacePtHandle, StarModelHookHandle,
};
use spyres_star::{
    export_gyre, InlistBundle, OtherMeshDeltaCoeffFactorHandle,
    OtherMeshFunctionsHandle, RspChemCache, StarError, StarModel,
};

use super::extras_adapter_setup_py::{
    format_py_err, lock_unpoisoned, PyStarExtrasAdapter,
};
use super::extras_directives_py::{
    parse_adjust_mdot_result, parse_timestep_limit_result,
    surface_cut_directive,
};
use super::extras_hooks_py::{
    PyOtherAdjustMltGradtFractionHook, PyOtherAlphaMltHook,
    PyOtherAsteroFreqCorrHook, PyOtherBeforeStructBurnMixHook,
    PyOtherCgravHook, PyOtherDiffusionCoefficientsHook,
    PyOtherDiffusionFactorHook, PyOtherDiffusionHook, PyOtherEpsGravHook,
    PyOtherMeshDeltaCoeffFactorHook, PyOtherMeshFunctionsHook,
    PyOtherOpacityFactorHook, PyOtherOvershootingSchemeHook,
    PyOtherSurfacePtHook,
};
use super::extras_micro_hooks_py::{
    PyOtherKapGetHook, PyOtherKapGetOpMonoHook, PyOtherNetDerivsHook,
    PyOtherNetGetHook, PyOtherRateGetHook, PyOtherScreeningHook,
    PySetOpMonoFactorsHook,
};
use super::extras_rsp_py::PyRspBuildContext;
use super::extras_snapshot_arrays_py::{
    build_star_snapshot, build_star_snapshot_for_photo_read,
};
use super::extras_snapshot_scalars_py::{
    build_pre_load_snapshot, eval_need_to_save_profiles_now, PreLoadStarState,
};
use super::extras_updates_py::{
    apply_rsp_linear_analysis_result, apply_star_updates,
};
use crate::star::star_py::PyStarModel;

impl StarExtras for PyStarExtrasAdapter {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.state.set_staged_case_dir(case_dir);
    }

    fn set_profile_output(&mut self, enabled: bool) {
        self.state
            .skip_profile_writes
            .store(!enabled, std::sync::atomic::Ordering::Relaxed);
    }

    fn set_logs_dir(&mut self, logs_dir: Option<&Path>) {
        *lock_unpoisoned(&self.state.logs_dir) =
            logs_dir.map(Path::to_path_buf);
    }

    fn set_output_dir(&mut self, output_dir: Option<&Path>) {
        self.state.set_output_dir(output_dir);
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        install_star_aux_hooks(self, model);
        if self.has_other_mesh_delta_coeff_factor {
            model.aux.other_mesh_delta_coeff_factor =
                Some(OtherMeshDeltaCoeffFactorHandle(Arc::new(
                    PyOtherMeshDeltaCoeffFactorHook {
                        py_obj: Arc::clone(&self.py_obj),
                        state: Arc::clone(&self.state),
                    },
                )));
        }
        if self.has_other_mesh_functions {
            model.aux.other_mesh_functions = Some(OtherMeshFunctionsHandle(
                Arc::new(PyOtherMeshFunctionsHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                }),
            ));
        }
        if !self.has_controls {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            // Upstream calls `extras_controls` before the model is loaded
            // (`star/job/run_star_support.f90:430-459`), so the hook sees the
            // controls only; SPYRES raises `KeyError` for model state rather
            // than returning allocation-time defaults.
            let snap = build_pre_load_snapshot(py, model, &case_dir)
                .and_then(|snap| self.add_model_handle(py, snap, model))
                .and_then(|snap| {
                    Py::new(py, PreLoadStarState { d: snap.unbind() })
                })
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("extras_controls", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "extras_controls: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if let Ok(d) = res.cast::<PyDict>() {
                apply_star_updates(model, d, "extras:extras_controls")
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            } else if !res.is_none() {
                return Err(StarError::InvalidInput(String::from(
                    "extras_controls: hook must return None or a dict of updates",
                )));
            }
            Ok(())
        })
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_startup {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        let ops_req = Python::attach(
            |py| -> Result<
                Option<crate::star::extras_ops_py::OpsRequest>,
                StarError,
            > {
                let snap = build_star_snapshot(py, model, &case_dir, false)
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
                let res = self
                    .py_obj
                    .bind(py)
                    .call_method1("extras_startup", (snap, restart))
                    .map_err(|e| {
                        StarError::InvalidInput(format!(
                            "extras_startup: {}",
                            format_py_err(py, &e)
                        ))
                    })?;
                let req = crate::star::extras_ops_py::extract_ops_request(
                    &res,
                    "extras_startup",
                    self.py_obj.bind(py),
                )
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
                if let Some(req) = req {
                    if req.continue_with.is_some() {
                        return Err(StarError::InvalidInput(String::from(
                            "extras_startup: 'continue_with' is not supported",
                        )));
                    }
                    if let Ok(d) = res.cast::<PyDict>() {
                        for k in d.keys() {
                            let key: String = k.extract().map_err(|e| {
                                StarError::InvalidInput(format_py_err(py, &e))
                            })?;
                            if key != "ops" {
                                return Err(StarError::InvalidInput(format!(
                                    "extras_startup: unknown key '{key}' alongside 'ops'"
                                )));
                            }
                        }
                    }
                    return Ok(Some(req));
                }
                if let Ok(d) = res.cast::<PyDict>() {
                    apply_star_updates(model, d, "extras:extras_startup")
                        .map_err(|e| {
                            StarError::InvalidInput(format_py_err(py, &e))
                        })?;
                } else if !res.is_none() {
                    return Err(StarError::InvalidInput(String::from(
                        "extras_startup: hook must return None, a dict of updates, or {'ops': [...]}",
                    )));
                }
                Ok(None)
            },
        )?;
        if let Some(req) = ops_req {
            let Some(case_path) = self.state.staged_dir_path() else {
                return Err(StarError::InvalidInput(String::from(
                    "extras_startup: no staged case directory to resolve op \
                     file names against",
                )));
            };
            let logs_dir = self.state.logs_dir_path();
            let state = Arc::clone(&self.state);
            let run = state.ops_run(&case_path, logs_dir.as_deref());
            crate::star::extras_ops_py::run_star_ops(
                req.ops,
                model,
                &run,
                "extras_startup",
                Some(self),
            )?;
        }
        Ok(())
    }

    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_star::NetGeneralInfo,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_set_rate_factors {
            return spyres_star::micro::net::set_rate_factors(model, net_info);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            crate::star::extras_micro_hooks_py::call_py_set_rate_factors(
                self.py_obj.bind(py),
                model,
                net_info,
                &case_dir,
            )
        })
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.call_directive_hook(
            self.has_start_step,
            "extras_start_step",
            "extras_start_step",
            model,
        )
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.call_directive_hook(
            self.has_check_model,
            "extras_check_model",
            "extras_check_model",
            model,
        )
    }

    fn other_timestep_limit(
        &mut self,
        model: &mut StarModel,
        skip_hard_limit: bool,
        dt: f64,
    ) -> (ExtrasDirective, f64) {
        if let Some(msg) = self.state.take_pending_msg() {
            return (ExtrasDirective::Error(msg), 0.0);
        }
        if !self.has_other_timestep_limit {
            return (ExtrasDirective::KeepGoing, 0.0);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| {
                    s.set_item(
                        "need_to_save_profiles_now",
                        eval_need_to_save_profiles_now(model, true),
                    )?;
                    self.add_model_handle(py, s, model)
                }) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        ExtrasDirective::Error(format!(
                            "other_timestep_limit: {}",
                            format_py_err(py, &e)
                        )),
                        0.0,
                    );
                }
            };
            match self.py_obj.bind(py).call_method1(
                "other_timestep_limit",
                (snap, skip_hard_limit, dt),
            ) {
                Ok(res) => parse_timestep_limit_result(&res, model)
                    .unwrap_or_else(|e| {
                        (
                            ExtrasDirective::Error(format!(
                                "other_timestep_limit: {}",
                                format_py_err(py, &e)
                            )),
                            0.0,
                        )
                    }),
                Err(e) => (
                    ExtrasDirective::Error(format!(
                        "other_timestep_limit: {}",
                        format_py_err(py, &e)
                    )),
                    0.0,
                ),
            }
        })
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let (dir, cut) = self.call_directive_hook_with_ops(
            self.has_finish_step,
            "extras_finish_step",
            "extras_finish_step",
            model,
        );
        match (dir, cut) {
            (dir @ ExtrasDirective::Error(_), _) | (dir, None) => dir,
            (dir, Some(k_remove)) => {
                // The hook called `star_remove_surface_at_cell_k(id, k, ierr)`
                // (`star/public/star_lib.f90`, `do_remove_surface_at_cell_k`,
                // `star/private/remove_shells.f90:729-740`) before it
                // returned, so the removal runs here, before the runner
                // writes the step's history (`star_finish_step` follows
                // `extras_finish_step` in `after_step_loop`,
                // `star/job/run_star_support.f90:733-744`).
                let search_dir = self.state.staged_dir_path();
                let result = remove_surface_at_cell_k(
                    model,
                    k_remove,
                    search_dir.as_deref(),
                    self,
                );
                surface_cut_directive(dir, k_remove, result)
            }
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_after_evolve {
            return Ok(());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, true)
                .and_then(|s| self.add_model_handle(py, s, model))
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            self.py_obj
                .bind(py)
                .call_method1("extras_after_evolve", (snap,))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "extras_after_evolve: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            Ok(())
        })
    }

    fn other_wind(
        &self,
        model: &StarModel,
        l: f64,
        ms: f64,
        r: f64,
        t: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_wind {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_wind", (snap, l, ms, r, t))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_wind: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(None);
            }
            res.extract::<f64>().map(Some).map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_wind: {}",
                    format_py_err(py, &e)
                ))
            })
        })
    }

    fn other_adjust_mdot(
        &mut self,
        model: &mut StarModel,
        current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_adjust_mdot {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        let pre_mdot_bits = model.mstar_dot.to_bits();
        let pre_acc_j_bits =
            model.controls.mix_wind.accreted_material_j.to_bits();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_adjust_mdot", (&snap, current_mdot))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_adjust_mdot: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            parse_adjust_mdot_result(
                &res,
                &snap,
                model,
                current_mdot,
                (pre_mdot_bits, pre_acc_j_bits),
            )
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_adjust_mdot: {}",
                    format_py_err(py, &e)
                ))
            })
        })
    }

    fn other_torque(&self, model: &StarModel) -> Option<Vec<f64>> {
        self.call_vec_hook(self.has_other_torque, "other_torque", model)
    }

    fn apply_other_torque(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        if self.has_other_torque
            && self.other_torque_calls_star_surface_omega_crit
        {
            // The extras' upstream `other_torque` calls
            // `star_surface_omega_crit` before reading `s% v_rot_avg_surf`
            // and `s% omega_avg_surf`; that call stores fresh averages
            // (`star/public/star_lib.f90:2348`), which later readers in the
            // step (`other_timestep_limit`, history) then see.
            let _ = spyres_star::io::report::star_surface_omega_crit(m);
        }
        if let Some(jdot) = self.other_torque(m) {
            if jdot.len() != m.nz {
                return Err(StarError::InvalidInput(format!(
                    "other_torque returned {} values for nz = {}",
                    jdot.len(),
                    m.nz
                )));
            }
            m.aux.extra_jdot.resize(m.nz, 0.0);
            m.aux.extra_jdot[..m.nz].copy_from_slice(&jdot);
        }
        Ok(())
    }

    fn other_energy(&self, model: &StarModel) -> Option<Vec<f64>> {
        self.call_vec_hook(self.has_other_energy, "other_energy", model)
    }

    fn other_build_initial_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<bool, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_build_initial_model {
            return Ok(false);
        }
        Python::attach(|py| {
            // The hook builds on the star `model_builder` set up
            // (`star/private/create_initial_model.f90:89-92`). The context
            // carries it and gives it back; a model the hook returns is the
            // star it built.
            let placeholder = StarModel::new(
                0,
                Vec::new(),
                (*model.job).clone(),
                (*model.controls).clone(),
            );
            let star = std::mem::replace(model, placeholder);
            let ctx = PyRspBuildContext::from_bundle(bundle).with_star(star);
            let py_ctx = Py::new(py, ctx)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let called = self.py_obj.bind(py).call_method1(
                "other_build_initial_model",
                (py_ctx.clone_ref(py),),
            );
            if let Some(star) = py_ctx.borrow(py).take_star() {
                *model = star;
            }
            let res = called.map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_build_initial_model: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if res.is_none() {
                return Ok(false);
            }
            let pm = res.extract::<PyRef<'_, PyStarModel>>().map_err(|e| {
                StarError::InvalidInput(format_py_err(py, &PyErr::from(e)))
            })?;
            *model = pm.inner.clone();
            Ok(true)
        })
    }

    fn other_rsp_build_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_rsp_build_model {
            return Ok(None);
        }
        Python::attach(|py| {
            // The hook works on the star `build_rsp_model` set up
            // (`star/private/rsp.f90:110-111`), which comes back afterwards
            // with every change the hook made, including on failure.
            let placeholder = StarModel::new(
                0,
                Vec::new(),
                (*model.job).clone(),
                (*model.controls).clone(),
            );
            let star = std::mem::replace(model, placeholder);
            let ctx = PyRspBuildContext::from_bundle_with_output_dir(
                bundle,
                self.state.output_dir_path(),
            )
            .with_star(star);
            let py_ctx = Py::new(py, ctx)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let called = self
                .py_obj
                .bind(py)
                .call_method1("other_rsp_build_model", (py_ctx.clone_ref(py),));
            if let Some(star) = py_ctx.borrow(py).take_star() {
                *model = star;
            }
            let res = called.map_err(|e| {
                StarError::InvalidInput(format!(
                    "other_rsp_build_model: {}",
                    format_py_err(py, &e)
                ))
            })?;
            if res.is_none() {
                return Ok(None);
            }
            if let Ok(tup) = res.cast::<PyTuple>() {
                if tup.len() != 2 {
                    return Err(StarError::InvalidInput(
                        "expected 2-tuple from other_rsp_build_model"
                            .to_string(),
                    ));
                }
                let tag: String =
                    tup.get_item(0).and_then(|v| v.extract()).map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
                let msg: String =
                    tup.get_item(1).and_then(|v| v.extract()).map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
                // The hook's message is diagnostic only; the code is the
                // hook's name, as for `parse_star_directive`.
                return match tag.as_str() {
                    "terminate" => {
                        eprintln!("other_rsp_build_model: {msg}");
                        println!(" failed in other_rsp_build_model");
                        Ok(Some(RspBuildOutcome::Terminate(String::from(
                            "other_rsp_build_model",
                        ))))
                    }
                    "error" => Err(StarError::InvalidInput(msg)),
                    _ => Err(StarError::InvalidInput(format!(
                        "unsupported other_rsp_build_model tuple tag '{tag}'"
                    ))),
                };
            }
            if let Ok(code) = res.extract::<String>() {
                if code != "terminate" {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognised directive '{code}' returned by \
                         other_rsp_build_model"
                    )));
                }
                println!(" failed in other_rsp_build_model");
                return Ok(Some(RspBuildOutcome::Terminate(String::from(
                    "other_rsp_build_model",
                ))));
            }
            if let Ok(code) = res.extract::<i64>() {
                // The hook's `ierr`: zero leaves the built star to
                // `build_rsp_model` (`star/private/rsp.f90:111-115`).
                if code == 0 {
                    return Ok(Some(RspBuildOutcome::Built));
                }
                println!(" failed in other_rsp_build_model");
                return Ok(Some(RspBuildOutcome::Terminate(String::from(
                    "other_rsp_build_model",
                ))));
            }
            Err(StarError::InvalidInput(String::from(
                "other_rsp_build_model must return an ierr integer, \
                 'terminate', or a ('terminate'|'error', message) tuple; \
                 it builds on the star it is given",
            )))
        })
    }

    fn other_rsp_linear_analysis(
        &mut self,
        model: &mut StarModel,
        _chem: &RspChemCache,
        log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_rsp_linear_analysis {
            return Ok(false);
        }
        let case_dir = self.state.staged_dir_string();
        // `star_get_pulse_data(s%id, 'GYRE', .FALSE., .FALSE., .FALSE., ...)`
        // (`star/test_suite/rsp_gyre/src/run_star_extras.f90:112-116`).
        let gyre_str = export_gyre(model, false, false, false)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let log_dir_opt = log_dir.map(|p| p.to_string_lossy().into_owned());
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| self.add_model_handle(py, s, model))
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            snap.set_item(
                "mode_for_setting_periodlin",
                model.controls.rsp.mode_for_setting_periodlin,
            )
            .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1(
                    "other_rsp_linear_analysis",
                    (snap, gyre_str, case_dir, log_dir_opt),
                )
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_rsp_linear_analysis: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                return Ok(false);
            }
            if let Ok(handled) = res.extract::<bool>() {
                return Ok(handled);
            }
            let d = res.cast::<PyDict>().map_err(|e| {
                StarError::InvalidInput(format_py_err(py, &PyErr::from(e)))
            })?;
            apply_rsp_linear_analysis_result(d, model)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
        })
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        if !self.has_extra_history_columns {
            return Ok(Vec::new());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let to_err = |e: &PyErr| {
                StarError::InvalidInput(format!(
                    "extra_history_columns: {}",
                    format_py_err(py, e)
                ))
            };
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| to_err(&e))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("extra_history_columns", (snap,))
                .map_err(|e| to_err(&e))?;
            res.extract::<Vec<(String, f64)>>().map_err(|e| to_err(&e))
        })
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_profile_columns,
            "extra_profile_columns",
            model,
            |res| res.extract::<Vec<(String, Vec<f64>)>>(),
        )
    }

    fn extra_info(
        &self,
        model: &StarModel,
    ) -> Result<(Vec<i32>, Vec<f64>), StarError> {
        let ints = self.call_star_snapshot_extract(
            self.has_extra_iwork,
            "extra_iwork",
            model,
            |res| res.extract::<Vec<i32>>(),
        )?;
        let dbls = self.call_star_snapshot_extract(
            self.has_extra_work,
            "extra_work",
            model,
            |res| res.extract::<Vec<f64>>(),
        )?;
        Ok((ints, dbls))
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        self.call_star_snapshot_extract(
            self.has_other_photo_write,
            "other_photo_write",
            model,
            |res| res.extract::<Vec<Vec<u8>>>(),
        )
    }

    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_photo_read {
            if records.is_empty() {
                return Ok(());
            }
            return Err(StarError::InvalidInput(String::from(
                "photo holds other_photo_write records and extras provides no \
                 other_photo_read handler (star/private/photo_in.f90:284-288)",
            )));
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap =
                build_star_snapshot_for_photo_read(py, model, &case_dir, false)
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            let py_recs =
                PyList::new(py, records.iter().map(|r| PyBytes::new(py, r)))
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1("other_photo_read", (snap, py_recs))
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_photo_read: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if let Ok(d) = res.cast::<PyDict>() {
                apply_star_updates(model, d, "extras:other_photo_read")
                    .map_err(|e| {
                        StarError::InvalidInput(format_py_err(py, &e))
                    })?;
            } else if !res.is_none() {
                return Err(StarError::InvalidInput(String::from(
                    "other_photo_read: hook must return None or a dict of updates",
                )));
            }
            Ok(())
        })
    }

    fn supports_photo_xtra(&self) -> bool {
        self.supports_photo_xtra
    }

    fn extra_history_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_history_header_items,
            "extra_history_header_items",
            model,
            |res| res.extract::<Vec<(String, f64)>>(),
        )
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.call_star_snapshot_extract(
            self.has_extra_profile_header_items,
            "extra_profile_header_items",
            model,
            |res| res.extract::<Vec<(String, f64)>>(),
        )
    }

    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        self.has_other_overshooting_scheme.then(|| {
            OtherOvershootingSchemeHandle::new(PyOtherOvershootingSchemeHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<OtherAdjustMltGradtFractionHandle> {
        self.has_other_adjust_mlt_gradt_fraction.then(|| {
            OtherAdjustMltGradtFractionHandle::new(
                PyOtherAdjustMltGradtFractionHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                },
            )
        })
    }

    fn other_cgrav_handle(&self) -> Option<StarModelHookHandle> {
        self.has_other_cgrav.then(|| {
            StarModelHookHandle::new(PyOtherCgravHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<OtherBeforeStructBurnMixHandle> {
        self.has_other_before_struct_burn_mix.then(|| {
            OtherBeforeStructBurnMixHandle::new(
                PyOtherBeforeStructBurnMixHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                },
            )
        })
    }

    fn other_opacity_factor_handle(&self) -> Option<StarModelHookHandle> {
        self.has_other_opacity_factor.then(|| {
            StarModelHookHandle::new(PyOtherOpacityFactorHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        self.has_other_alpha_mlt.then(|| {
            StarModelHookHandle::new(PyOtherAlphaMltHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_screening_handle(&self) -> Option<OtherScreeningHandle> {
        self.has_other_screening.then(|| {
            OtherScreeningHandle::new(PyOtherScreeningHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_rate_get_handle(&self) -> Option<OtherRateGetHandle> {
        self.has_other_rate_get.then(|| {
            OtherRateGetHandle::new(PyOtherRateGetHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_kap_get_handle(&self) -> Option<OtherKapGetHandle> {
        self.has_other_kap_get.then(|| {
            OtherKapGetHandle::new(PyOtherKapGetHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn set_op_mono_factors_handle(&self) -> Option<SetOpMonoFactorsHandle> {
        self.has_set_op_mono_factors.then(|| {
            SetOpMonoFactorsHandle::new(PySetOpMonoFactorsHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_surface_pt_handle(&self) -> Option<OtherSurfacePtHandle> {
        self.has_other_surface_pt.then(|| {
            OtherSurfacePtHandle::new(PyOtherSurfacePtHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_astero_freq_corr_handle(
        &self,
    ) -> Option<OtherAsteroFreqCorrHandle> {
        self.has_other_astero_freq_corr.then(|| {
            OtherAsteroFreqCorrHandle::new(PyOtherAsteroFreqCorrHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_diffusion_handle(&self) -> Option<OtherDiffusionHandle> {
        self.has_other_diffusion.then(|| {
            OtherDiffusionHandle::new(PyOtherDiffusionHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_diffusion_coefficients_handle(
        &self,
    ) -> Option<OtherDiffusionCoefficientsHandle> {
        self.has_other_diffusion_coefficients.then(|| {
            OtherDiffusionCoefficientsHandle::new(
                PyOtherDiffusionCoefficientsHook {
                    py_obj: Arc::clone(&self.py_obj),
                    state: Arc::clone(&self.state),
                },
            )
        })
    }

    fn other_diffusion_factor_handle(
        &self,
    ) -> Option<OtherDiffusionFactorHandle> {
        self.has_other_diffusion_factor.then(|| {
            OtherDiffusionFactorHandle::new(PyOtherDiffusionFactorHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_eps_grav_handle(&self) -> Option<OtherEpsGravHandle> {
        self.has_other_eps_grav.then(|| {
            OtherEpsGravHandle::new(PyOtherEpsGravHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_kap_get_op_mono_handle(&self) -> Option<OtherKapGetOpMonoHandle> {
        self.has_other_kap_get_op_mono.then(|| {
            OtherKapGetOpMonoHandle::new(PyOtherKapGetOpMonoHook {
                py_obj: Arc::clone(&self.py_obj),
                state: Arc::clone(&self.state),
            })
        })
    }

    fn other_net_derivs_handle(&self) -> Option<OtherNetDerivsHandle> {
        self.has_other_net_derivs.then(|| {
            OtherNetDerivsHandle::new(PyOtherNetDerivsHook {
                py_obj: Arc::clone(&self.py_obj),
            })
        })
    }

    fn other_net_get_handle(&self) -> Option<OtherNetGetHandle> {
        self.has_other_net_get.then(|| {
            OtherNetGetHandle::new(PyOtherNetGetHook {
                py_obj: Arc::clone(&self.py_obj),
                has_other_screening: self.has_other_screening,
            })
        })
    }
}
