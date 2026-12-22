// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared adapter state (`PyAdapterState`), [`PyStarExtrasAdapter`] setup and
//! snapshot dispatch helpers, and `run_with_star_extras` (`#148`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::{PyAttributeError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use spyres_star::inlist::runner::{
    DefaultStarExtras, ExtrasDirective, StarExtras,
};
use spyres_star::{StarError, StarModel};

use super::extras_directives_py::{
    extract_surface_cut_request, parse_star_directive,
};
use super::extras_ops_py::OpsRequest;
use super::extras_snapshot_arrays_py::build_star_snapshot;
use super::extras_snapshot_scalars_py::eval_need_to_save_profiles_now;
use crate::star::star_helpers_py::to_py_err;

pub(crate) fn format_py_err(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map_or_else(|_| err.to_string(), |s| s.to_string_lossy().into_owned())
}

pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn attr_present(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    let py = obj.py();
    match obj.getattr(name) {
        Ok(_) => Ok(true),
        Err(err) if err.is_instance_of::<PyAttributeError>(py) => Ok(false),
        Err(err) => Err(err),
    }
}

/// Returns `true` when hook `name` is active on `handler`.
///
/// For instances of `spyres.extras.{AsteroExtras,BinaryExtras,StarExtras}`
/// (checked with `AsteroExtras` before `StarExtras` because `AsteroExtras`
/// inherits `StarExtras`), a hook declared on the matching base class is
/// active only when overridden on the subclass or present in
/// `handler.__dict__`. Non-subclass duck-typed objects and side-channel
/// attributes absent from the base class keep `getattr` presence semantics.
///
/// # Errors
/// Returns [`PyErr`] if attribute inspection raises an exception other than
/// `AttributeError`.
pub(crate) fn hook_is_active(
    handler: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<bool> {
    let py = handler.py();
    let modules = py.import("sys")?.getattr("modules")?;
    let base_cls = match modules.cast::<PyDict>()?.get_item("spyres.extras")? {
        Some(extras_mod) => {
            let mut matched = None;
            for cls_name in ["AsteroExtras", "BinaryExtras", "StarExtras"] {
                if let Ok(cls) = extras_mod.getattr(cls_name) {
                    if handler.is_instance(&cls)? {
                        matched = Some(cls);
                        break;
                    }
                }
            }
            matched
        }
        None => None,
    };
    let Some(base_cls) = base_cls else {
        return attr_present(handler, name);
    };
    let base_attr = match base_cls.getattr(name) {
        Ok(attr) => attr,
        Err(err) if err.is_instance_of::<PyAttributeError>(py) => {
            return attr_present(handler, name);
        }
        Err(err) => return Err(err),
    };
    if let Ok(inst_dict) = handler.getattr("__dict__") {
        if let Ok(d) = inst_dict.cast::<PyDict>() {
            if d.contains(name)? {
                return Ok(true);
            }
        }
    }
    match handler.get_type().getattr(name) {
        Ok(cls_attr) => Ok(!cls_attr.is(&base_attr)),
        Err(err) if err.is_instance_of::<PyAttributeError>(py) => Ok(false),
        Err(err) => Err(err),
    }
}

#[derive(Default)]
pub(crate) struct PyAdapterState {
    staged_case_dir: Mutex<Option<(PathBuf, String)>>,
    output_dir: Mutex<Option<PathBuf>>,
    pending_err: Mutex<Option<String>>,
    /// The run writes no radial profiles, so `write_profile` ops are
    /// skipped ([`StarExtras::set_profile_output`]).
    pub(super) skip_profile_writes: std::sync::atomic::AtomicBool,
    /// The stage's logs directory ([`StarExtras::set_logs_dir`]).
    pub(super) logs_dir: Mutex<Option<PathBuf>>,
}

impl PyAdapterState {
    pub(crate) fn set_staged_case_dir(&self, case_dir: &Path) {
        let s = case_dir.to_string_lossy().into_owned();
        *lock_unpoisoned(&self.staged_case_dir) =
            Some((case_dir.to_path_buf(), s));
    }

    pub(super) fn set_output_dir(&self, output_dir: Option<&Path>) {
        *lock_unpoisoned(&self.output_dir) = output_dir.map(Path::to_path_buf);
    }

    pub(super) fn logs_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.logs_dir).clone()
    }

    pub(super) fn ops_run<'a>(
        &self,
        case_dir: &'a Path,
        logs_dir: Option<&'a Path>,
    ) -> crate::star::extras_ops_py::OpsRun<'a> {
        crate::star::extras_ops_py::OpsRun {
            case_dir,
            logs_dir,
            write_profiles: !self
                .skip_profile_writes
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    pub(super) fn output_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.output_dir).clone()
    }

    pub(crate) fn staged_dir_path(&self) -> Option<PathBuf> {
        lock_unpoisoned(&self.staged_case_dir)
            .as_ref()
            .map(|(p, _)| p.clone())
    }

    pub(crate) fn staged_dir_string(&self) -> String {
        lock_unpoisoned(&self.staged_case_dir)
            .as_ref()
            .map_or_else(String::new, |(_, s)| s.clone())
    }

    pub(crate) fn record_py_err(&self, context: &str, err: String) {
        let mut slot = lock_unpoisoned(&self.pending_err);
        if slot.is_none() {
            *slot = Some(format!("{context}: {err}"));
        }
    }

    pub(crate) fn take_pending_msg(&self) -> Option<String> {
        lock_unpoisoned(&self.pending_err).take()
    }

    pub(crate) fn take_pending_py_err(&self) -> PyResult<()> {
        if let Some(msg) = self.take_pending_msg() {
            return Err(PyRuntimeError::new_err(msg));
        }
        Ok(())
    }

    pub(crate) fn take_pending_star_err(&self) -> Result<(), StarError> {
        if let Some(msg) = self.take_pending_msg() {
            return Err(StarError::InvalidInput(msg));
        }
        Ok(())
    }
}
/// Thread-safe adapter forwarding [`StarExtras`] trait callbacks into a Python
/// test-side extras object while avoiding per-step whole-model clones (`#148`).
#[allow(clippy::struct_excessive_bools)]
pub struct PyStarExtrasAdapter {
    pub(super) py_obj: Arc<Py<PyAny>>,
    pub(super) has_controls: bool,
    pub(super) has_startup: bool,
    pub(super) has_set_rate_factors: bool,
    pub(super) has_start_step: bool,
    pub(super) has_check_model: bool,
    pub(super) has_other_timestep_limit: bool,
    pub(super) has_finish_step: bool,
    pub(super) has_after_evolve: bool,
    pub(super) has_other_cgrav: bool,
    pub(super) has_other_alpha_mlt: bool,
    pub(super) has_other_opacity_factor: bool,
    pub(super) has_other_before_struct_burn_mix: bool,
    pub(super) has_other_screening: bool,
    pub(super) has_other_rate_get: bool,
    pub(super) has_other_kap_get: bool,
    pub(super) has_set_op_mono_factors: bool,
    pub(super) has_other_surface_pt: bool,
    pub(super) has_other_astero_freq_corr: bool,
    pub(super) has_other_diffusion: bool,
    pub(super) has_other_diffusion_coefficients: bool,
    pub(super) has_other_diffusion_factor: bool,
    pub(super) has_other_eps_grav: bool,
    pub(super) has_other_kap_get_op_mono: bool,
    pub(super) has_other_net_derivs: bool,
    pub(super) has_other_net_get: bool,
    pub(super) has_other_wind: bool,
    pub(super) has_other_adjust_mdot: bool,
    pub(super) has_other_torque: bool,
    /// The extras object sets `other_torque_calls_star_surface_omega_crit =
    /// True`: its upstream `other_torque` opens with a call to
    /// `star_surface_omega_crit` (`star/public/star_lib.f90:2338-2350`),
    /// which refreshes the stored surface rotation averages on the model
    /// before the hook reads them.
    pub(super) other_torque_calls_star_surface_omega_crit: bool,
    pub(super) has_other_energy: bool,
    pub(super) has_other_overshooting_scheme: bool,
    pub(super) has_other_adjust_mlt_gradt_fraction: bool,
    pub(super) has_other_mesh_delta_coeff_factor: bool,
    pub(super) has_other_mesh_functions: bool,
    pub(super) has_other_build_initial_model: bool,
    pub(super) has_other_rsp_build_model: bool,
    pub(super) has_other_rsp_linear_analysis: bool,
    pub(super) has_extra_history_columns: bool,
    pub(super) has_extra_profile_columns: bool,
    pub(super) has_other_photo_write: bool,
    pub(super) has_other_photo_read: bool,
    pub(super) supports_photo_xtra: bool,
    pub(super) has_extra_iwork: bool,
    pub(super) has_extra_work: bool,
    pub(super) has_extra_history_header_items: bool,
    pub(super) has_extra_profile_header_items: bool,
    /// The extras object sets `wants_star_model = True`: every snapshot
    /// then carries a `star_model` handle (a copy of the model).
    pub(super) wants_star_model: bool,
    pub(super) state: Arc<PyAdapterState>,
}

impl PyStarExtrasAdapter {
    /// Wraps a Python star extras object, caching available hook flags under the GIL.
    ///
    /// # Errors
    /// Returns [`PyErr`] if attribute inspection fails.
    #[allow(clippy::too_many_lines)]
    pub fn new(py: Python<'_>, obj: Py<PyAny>) -> PyResult<Self> {
        let b = obj.bind(py);
        Ok(Self {
            has_controls: hook_is_active(b, "extras_controls")?,
            has_startup: hook_is_active(b, "extras_startup")?,
            has_set_rate_factors: hook_is_active(b, "set_rate_factors")?,
            has_start_step: hook_is_active(b, "extras_start_step")?,
            has_check_model: hook_is_active(b, "extras_check_model")?,
            has_other_timestep_limit: hook_is_active(
                b,
                "other_timestep_limit",
            )?,
            has_finish_step: hook_is_active(b, "extras_finish_step")?,
            has_after_evolve: hook_is_active(b, "extras_after_evolve")?,
            has_other_cgrav: hook_is_active(b, "other_cgrav")?,
            has_other_alpha_mlt: hook_is_active(b, "other_alpha_mlt")?,
            has_other_opacity_factor: hook_is_active(
                b,
                "other_opacity_factor",
            )?,
            has_other_before_struct_burn_mix: hook_is_active(
                b,
                "other_before_struct_burn_mix",
            )?,
            has_other_screening: hook_is_active(b, "other_screening")?,
            has_other_rate_get: hook_is_active(b, "other_rate_get")?,
            has_other_kap_get: hook_is_active(b, "other_kap_get")?,
            has_set_op_mono_factors: hook_is_active(b, "set_op_mono_factors")?,
            has_other_surface_pt: hook_is_active(b, "other_surface_pt")?,
            has_other_astero_freq_corr: hook_is_active(
                b,
                "other_astero_freq_corr",
            )?,
            has_other_diffusion: hook_is_active(b, "other_diffusion")?,
            has_other_diffusion_coefficients: hook_is_active(
                b,
                "other_diffusion_coefficients",
            )?,
            has_other_diffusion_factor: hook_is_active(
                b,
                "other_diffusion_factor",
            )?,
            has_other_eps_grav: hook_is_active(b, "other_eps_grav")?,
            has_other_kap_get_op_mono: hook_is_active(
                b,
                "other_kap_get_op_mono",
            )?,
            has_other_net_derivs: hook_is_active(b, "other_net_derivs")?,
            has_other_net_get: hook_is_active(b, "other_net_get")?,
            has_other_wind: hook_is_active(b, "other_wind")?,
            has_other_adjust_mdot: hook_is_active(b, "other_adjust_mdot")?,
            has_other_torque: hook_is_active(b, "other_torque")?,
            other_torque_calls_star_surface_omega_crit: hook_is_active(
                b,
                "other_torque_calls_star_surface_omega_crit",
            )? && b
                .getattr("other_torque_calls_star_surface_omega_crit")?
                .is_truthy()?,
            has_other_energy: hook_is_active(b, "other_energy")?,
            has_other_overshooting_scheme: hook_is_active(
                b,
                "other_overshooting_scheme",
            )?,
            has_other_adjust_mlt_gradt_fraction: hook_is_active(
                b,
                "other_adjust_mlt_gradt_fraction",
            )?,
            has_other_mesh_delta_coeff_factor: hook_is_active(
                b,
                "other_mesh_delta_coeff_factor",
            )?,
            has_other_mesh_functions: hook_is_active(
                b,
                "other_mesh_functions",
            )?,
            has_other_build_initial_model: hook_is_active(
                b,
                "other_build_initial_model",
            )?,
            has_other_rsp_build_model: hook_is_active(
                b,
                "other_rsp_build_model",
            )?,
            has_other_rsp_linear_analysis: hook_is_active(
                b,
                "other_rsp_linear_analysis",
            )?,
            has_extra_history_columns: hook_is_active(
                b,
                "extra_history_columns",
            )?,
            has_extra_profile_columns: hook_is_active(
                b,
                "extra_profile_columns",
            )?,
            has_other_photo_write: hook_is_active(b, "other_photo_write")?,
            has_other_photo_read: hook_is_active(b, "other_photo_read")?,
            supports_photo_xtra: b
                .getattr("supports_photo_xtra")
                .and_then(|v| v.is_truthy())
                .unwrap_or(false),
            has_extra_iwork: hook_is_active(b, "extra_iwork")?,
            has_extra_work: hook_is_active(b, "extra_work")?,
            has_extra_history_header_items: hook_is_active(
                b,
                "extra_history_header_items",
            )?,
            has_extra_profile_header_items: hook_is_active(
                b,
                "extra_profile_header_items",
            )?,
            wants_star_model: hook_is_active(b, "wants_star_model")?
                && b.getattr("wants_star_model")?.is_truthy()?,
            py_obj: Arc::new(obj),
            state: Arc::new(PyAdapterState::default()),
        })
    }

    /// Consumes any deferred error raised in non-`Result` [`StarExtras`] hooks.
    ///
    /// # Errors
    /// Returns [`PyRuntimeError`] if any callback previously raised a Python exception.
    pub fn take_pending_py_err(&self) -> PyResult<()> {
        self.state.take_pending_py_err()
    }

    pub(super) fn add_model_handle<'py>(
        &self,
        py: Python<'py>,
        snap: Bound<'py, PyDict>,
        model: &StarModel,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.wants_star_model {
            snap.set_item(
                "star_model",
                Py::new(
                    py,
                    crate::binary_astero::astero_gyre_py::PyStarModelHandle::new(model),
                )?,
            )?;
        }
        Ok(snap)
    }

    pub(super) fn call_directive_hook(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> ExtrasDirective {
        self.call_directive_hook_with_ops(
            enabled,
            method,
            default_terminate,
            model,
        )
        .0
    }

    /// Calls a directive hook, runs the `star_lib` calls its result lists
    /// in `ops` and, while it names a `continue_with` method, calls that
    /// method with a fresh snapshot and runs its ops in turn (see
    /// [`crate::star::extras_ops_py`]). Returns the last call's directive and any
    /// surface-cut request, which may not be combined with ops.
    pub(super) fn call_directive_hook_with_ops(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> (ExtrasDirective, Option<usize>) {
        let mut name = method.to_string();
        let mut enabled = enabled;
        loop {
            let (dir, cut, req) = self.call_directive_hook_with_requests(
                enabled,
                &name,
                method,
                default_terminate,
                model,
            );
            let Some(req) = req else {
                return (dir, cut);
            };
            if matches!(dir, ExtrasDirective::Error(_)) {
                return (dir, None);
            }
            if cut.is_some() {
                return (
                    ExtrasDirective::Error(format!(
                        "{name}: a result with ops may not also request a \
                         surface cut; use a relax_to_star_cut op"
                    )),
                    None,
                );
            }
            let Some(case_dir) = self.state.staged_dir_path() else {
                return (
                    ExtrasDirective::Error(format!(
                        "{name}: no staged case directory to resolve op file \
                         names against"
                    )),
                    None,
                );
            };
            let logs_dir = self.state.logs_dir_path();
            let state = Arc::clone(&self.state);
            let run = state.ops_run(&case_dir, logs_dir.as_deref());
            if let Err(e) = crate::star::extras_ops_py::run_star_ops(
                req.ops,
                model,
                &run,
                &name,
                Some(self),
            ) {
                return (ExtrasDirective::Error(e.to_string()), None);
            }
            match req.continue_with {
                Some(next) => {
                    name = next;
                    enabled = true;
                }
                None => return (dir, None),
            }
        }
    }

    /// Calls a directive hook and also returns the 1-based cell of a
    /// `star_remove_surface_at_cell_k` request in its result (see
    /// [`extract_surface_cut_request`]). The removal itself is left to the
    /// caller, which owns the `&mut self` that the relaxes need as extras.
    pub(super) fn call_directive_hook_with_requests(
        &self,
        enabled: bool,
        method: &str,
        hook: &str,
        default_terminate: &str,
        model: &mut StarModel,
    ) -> (ExtrasDirective, Option<usize>, Option<OpsRequest>) {
        if let Some(msg) = self.state.take_pending_msg() {
            return (ExtrasDirective::Error(msg), None, None);
        }
        if !enabled {
            return (ExtrasDirective::KeepGoing, None, None);
        }
        let case_dir = self.state.staged_dir_string();
        let in_post_solve_checks =
            matches!(hook, "extras_check_model" | "extras_finish_step");
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false)
                .and_then(|s| {
                    if in_post_solve_checks {
                        s.set_item(
                            "need_to_save_profiles_now",
                            eval_need_to_save_profiles_now(model, true),
                        )?;
                    }
                    self.add_model_handle(py, s, model)
                }) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        ExtrasDirective::Error(format!(
                            "{method}: {}",
                            format_py_err(py, &e)
                        )),
                        None,
                        None,
                    );
                }
            };
            let as_error = |e: &PyErr| {
                (
                    ExtrasDirective::Error(format!(
                        "{method}: {}",
                        format_py_err(py, e)
                    )),
                    None,
                    None,
                )
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) => {
                    let req =
                        match crate::star::extras_ops_py::extract_ops_request(
                            &res,
                            method,
                            self.py_obj.bind(py),
                        ) {
                            Ok(req) => req,
                            Err(e) => return as_error(&e),
                        };
                    let cut = match extract_surface_cut_request(&res, hook) {
                        Ok(cut) => cut,
                        Err(e) => return as_error(&e),
                    };
                    match parse_star_directive(
                        &res,
                        default_terminate,
                        true,
                        model,
                    ) {
                        Ok(dir) => (dir, cut, req),
                        Err(e) => as_error(&e),
                    }
                }
                Err(e) => as_error(&e),
            }
        })
    }

    pub(super) fn call_vec_hook(
        &self,
        enabled: bool,
        method: &str,
        model: &StarModel,
    ) -> Option<Vec<f64>> {
        if !enabled {
            return None;
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_star_snapshot(py, model, &case_dir, false) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(method, format_py_err(py, &e));
                    return None;
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) if res.is_none() => None,
                Ok(res) => match res.extract::<Vec<f64>>() {
                    Ok(v) => Some(v),
                    Err(e) => {
                        self.state.record_py_err(method, format_py_err(py, &e));
                        None
                    }
                },
                Err(e) => {
                    self.state.record_py_err(method, format_py_err(py, &e));
                    None
                }
            }
        })
    }

    pub(super) fn call_star_snapshot_extract<T, F>(
        &self,
        enabled: bool,
        method: &str,
        model: &StarModel,
        extract: F,
    ) -> Result<Vec<T>, StarError>
    where
        F: FnOnce(&Bound<'_, PyAny>) -> PyResult<Vec<T>>,
    {
        if !enabled {
            return Ok(Vec::new());
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, model, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res =
                self.py_obj.bind(py).call_method1(method, (snap,)).map_err(
                    |e| StarError::InvalidInput(format_py_err(py, &e)),
                )?;
            if res.is_none() {
                return Ok(Vec::new());
            }
            extract(&res)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
        })
    }
}
/// Runs `run` with the extras object adapted as [`StarExtras`].
///
/// The run proceeds with the GIL released: every adapter hook attaches to
/// Python itself, and the per-cell hooks (`other_screening`,
/// `other_kap_get`) are called from the parallel microphysics loops, whose
/// worker threads could not attach while this thread held the GIL.
pub(crate) fn run_with_star_extras<T, F>(
    py: Python<'_>,
    extras: Option<Py<PyAny>>,
    run: F,
) -> PyResult<T>
where
    F: FnOnce(&mut dyn StarExtras) -> Result<T, StarError> + Send,
    T: Send,
{
    let Some(obj) = extras else {
        let mut default = DefaultStarExtras;
        return run(&mut default).map_err(to_py_err);
    };
    let mut adapter = PyStarExtrasAdapter::new(py, obj)?;
    match py.detach(|| run(&mut adapter)) {
        Ok(val) => {
            adapter.take_pending_py_err()?;
            Ok(val)
        }
        Err(err) => {
            adapter.take_pending_py_err()?;
            Err(to_py_err(err))
        }
    }
}
