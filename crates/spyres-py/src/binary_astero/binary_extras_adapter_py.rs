// SPDX-License-Identifier: GPL-3.0-or-later
//! Thread-safe [`BinaryExtras`] callback adapter and `run_with_binary_extras`
//! for Python test-side binary extras (`#148`).

use std::path::Path;

use pyo3::prelude::*;
use spyres_binary::system::photo_mesa_build::BinaryXtra;
use spyres_binary::{
    BinaryExtras, BinaryExtrasAction, BinarySystem, DefaultBinaryExtras,
};
use spyres_const::{CLIGHT, CRAD, LSUN, PI};
use spyres_star::{cached_photosphere_info, StarError, StarModel};

use super::binary_extras_snapshot_py::{
    build_binary_snapshot, parse_binary_action,
};
use crate::star::extras_adapter_setup_py::{
    format_py_err, hook_is_active, PyAdapterState,
};
use crate::star::extras_snapshot_arrays_py::build_star_snapshot;
use crate::star::star_helpers_py::to_py_err;

/// Thread-safe adapter forwarding [`BinaryExtras`] callbacks into a Python
/// test-side extras object while keeping per-step calls clone-free (`#148`).
#[allow(clippy::struct_excessive_bools)]
pub struct PyBinaryExtrasAdapter {
    py_obj: Py<PyAny>,
    startup_method: Option<&'static str>,
    start_step_method: Option<&'static str>,
    after_evolve_method: Option<&'static str>,
    has_other_wind_msun_yr: bool,
    has_check_model: bool,
    has_finish_step: bool,
    has_extra_binary_history_columns: bool,
    has_extra_star_history_columns: bool,
    has_binary_xtra: bool,
    has_set_binary_xtra: bool,
    state: PyAdapterState,
}

impl PyBinaryExtrasAdapter {
    /// Wraps a Python binary extras object, caching available hook flags under the GIL.
    ///
    /// # Errors
    /// Returns [`PyErr`] if attribute inspection fails.
    pub fn new(py: Python<'_>, obj: Py<PyAny>) -> PyResult<Self> {
        let b = obj.bind(py);
        let startup_method = if hook_is_active(b, "extras_binary_startup")? {
            Some("extras_binary_startup")
        } else if hook_is_active(b, "startup")? {
            Some("startup")
        } else {
            None
        };
        let start_step_method =
            if hook_is_active(b, "extras_binary_start_step")? {
                Some("extras_binary_start_step")
            } else if hook_is_active(b, "start_step")? {
                Some("start_step")
            } else {
                None
            };
        let after_evolve_method =
            if hook_is_active(b, "extras_binary_after_evolve")? {
                Some("extras_binary_after_evolve")
            } else if hook_is_active(b, "after_evolve")? {
                Some("after_evolve")
            } else {
                None
            };
        let has_binary_xtra = hook_is_active(b, "binary_xtra")?;
        let has_set_binary_xtra = hook_is_active(b, "set_binary_xtra")?;
        if has_binary_xtra && !has_set_binary_xtra {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "binary extras object defines `binary_xtra` without \
                 `set_binary_xtra`; redo/retry cannot restore binary \
                 xtra_old state (binary/private/binary_evolve.f90:638-640)",
            ));
        }
        Ok(Self {
            startup_method,
            start_step_method,
            after_evolve_method,
            has_other_wind_msun_yr: hook_is_active(b, "other_wind_msun_yr")?,
            has_check_model: hook_is_active(b, "check_model")?,
            has_finish_step: hook_is_active(b, "finish_step")?,
            has_extra_binary_history_columns: hook_is_active(
                b,
                "extra_binary_history_columns",
            )?,
            has_extra_star_history_columns: hook_is_active(
                b,
                "extra_star_history_columns",
            )?,
            has_binary_xtra,
            has_set_binary_xtra,
            py_obj: obj,
            state: PyAdapterState::default(),
        })
    }

    /// Consumes any deferred error raised in non-`Result` [`BinaryExtras`] hooks.
    ///
    /// # Errors
    /// Returns [`PyRuntimeError`] if any callback previously raised a Python exception.
    pub fn take_pending_py_err(&self) -> PyResult<()> {
        self.state.take_pending_py_err()
    }

    fn call_action_hook(
        &mut self,
        enabled: bool,
        method: &str,
        default_terminate: &str,
        bin: &mut BinarySystem,
    ) -> BinaryExtrasAction {
        if let Some(msg) = self.state.take_pending_msg() {
            return BinaryExtrasAction::Error(msg);
        }
        if !enabled {
            return BinaryExtrasAction::KeepGoing;
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    return BinaryExtrasAction::Error(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ));
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap,)) {
                Ok(res) => parse_binary_action(&res, default_terminate, bin)
                    .unwrap_or_else(|e| {
                        BinaryExtrasAction::Error(format!(
                            "{method}: {}",
                            format_py_err(py, &e)
                        ))
                    }),
                Err(e) => BinaryExtrasAction::Error(format!(
                    "{method}: {}",
                    format_py_err(py, &e)
                )),
            }
        })
    }
}

impl BinaryExtras for PyBinaryExtrasAdapter {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.state.set_staged_case_dir(case_dir);
    }

    fn startup(
        &mut self,
        bin: &mut BinarySystem,
        restart: bool,
    ) -> BinaryExtrasAction {
        if let Some(msg) = self.state.take_pending_msg() {
            return BinaryExtrasAction::Error(msg);
        }
        let Some(method) = self.startup_method else {
            return BinaryExtrasAction::KeepGoing;
        };
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    return BinaryExtrasAction::Error(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ));
                }
            };
            match self.py_obj.bind(py).call_method1(method, (snap, restart)) {
                Ok(res) => {
                    parse_binary_action(&res, "extras_binary_startup", bin)
                        .unwrap_or_else(|e| {
                            BinaryExtrasAction::Error(format!(
                                "{method}: {}",
                                format_py_err(py, &e)
                            ))
                        })
                }
                Err(e) => BinaryExtrasAction::Error(format!(
                    "{method}: {}",
                    format_py_err(py, &e)
                )),
            }
        })
    }

    fn start_step(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<BinaryExtrasAction, StarError> {
        self.state.take_pending_star_err()?;
        let Some(method) = self.start_step_method else {
            return Ok(BinaryExtrasAction::KeepGoing);
        };
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap =
                build_binary_snapshot(py, bin, &case_dir).map_err(|e| {
                    StarError::InvalidInput(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            let res =
                self.py_obj.bind(py).call_method1(method, (snap,)).map_err(
                    |e| {
                        StarError::InvalidInput(format!(
                            "{method}: {}",
                            format_py_err(py, &e)
                        ))
                    },
                )?;
            parse_binary_action(&res, "extras_binary_start_step", bin).map_err(
                |e| {
                    StarError::InvalidInput(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ))
                },
            )
        })
    }

    fn after_evolve(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        self.state.take_pending_star_err()?;
        let Some(method) = self.after_evolve_method else {
            return Ok(());
        };
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_binary_snapshot(py, bin, &case_dir)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            self.py_obj
                .bind(py)
                .call_method1(method, (snap,))
                .map(|_| ())
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "{method}: {}",
                        format_py_err(py, &e)
                    ))
                })
        })
    }

    fn other_wind_msun_yr(
        &mut self,
        star: &StarModel,
        star_idx: usize,
        ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        let l1 = cached_photosphere_info(star)?.l_lsun * LSUN;
        let m1 = star.mstar;
        let t1 = star.teff;
        let r1 = (l1 / (PI * CRAD * CLIGHT * t1 * t1 * t1 * t1)).sqrt();
        self.other_wind_msun_yr_with_surface(
            star,
            star_idx,
            ignore_rlof_flag,
            l1,
            m1,
            r1,
            t1,
        )
    }

    fn other_wind_msun_yr_with_surface(
        &mut self,
        star: &StarModel,
        star_idx: usize,
        ignore_rlof_flag: bool,
        l1: f64,
        m1: f64,
        r1: f64,
        t1: f64,
    ) -> Result<Option<f64>, StarError> {
        self.state.take_pending_star_err()?;
        if !self.has_other_wind_msun_yr {
            return Ok(None);
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = build_star_snapshot(py, star, &case_dir, false)
                .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))?;
            let res = self
                .py_obj
                .bind(py)
                .call_method1(
                    "other_wind_msun_yr",
                    (snap, star_idx, ignore_rlof_flag, l1, m1, r1, t1),
                )
                .map_err(|e| {
                    StarError::InvalidInput(format!(
                        "other_wind_msun_yr: {}",
                        format_py_err(py, &e)
                    ))
                })?;
            if res.is_none() {
                Ok(None)
            } else {
                res.extract::<f64>()
                    .map(Some)
                    .map_err(|e| StarError::InvalidInput(format_py_err(py, &e)))
            }
        })
    }

    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.call_action_hook(
            self.has_check_model,
            "check_model",
            "extras_binary_check_model",
            bin,
        )
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.call_action_hook(
            self.has_finish_step,
            "finish_step",
            "extras_binary_finish_step",
            bin,
        )
    }

    fn extra_binary_history_columns(
        &self,
        bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        if !self.has_extra_binary_history_columns {
            return Vec::new();
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(
                        "extra_binary_history_columns",
                        format_py_err(py, &e),
                    );
                    return Vec::new();
                }
            };
            match self
                .py_obj
                .bind(py)
                .call_method1("extra_binary_history_columns", (snap,))
            {
                Ok(res) => {
                    res.extract::<Vec<(String, f64)>>().unwrap_or_else(|e| {
                        self.state.record_py_err(
                            "extra_binary_history_columns",
                            format_py_err(py, &e),
                        );
                        Vec::new()
                    })
                }
                Err(e) => {
                    self.state.record_py_err(
                        "extra_binary_history_columns",
                        format_py_err(py, &e),
                    );
                    Vec::new()
                }
            }
        })
    }

    /// Calls the Python `binary_xtra()`, which returns three lists of
    /// `(index, value)` pairs, indices counted from 1 as upstream's: the set
    /// entries of `ixtra`, `xtra` and `lxtra`.
    fn binary_xtra(&self) -> BinaryXtra {
        let mut out = BinaryXtra::default();
        if !self.has_binary_xtra {
            return out;
        }
        Python::attach(|py| {
            type Sparse = (
                Vec<(usize, i32)>,
                Vec<(usize, f64)>,
                Vec<(usize, bool)>,
            );
            let got = self
                .py_obj
                .bind(py)
                .call_method0("binary_xtra")
                .and_then(|r| r.extract::<Sparse>());
            let (ix, x, lx) = match got {
                Ok(v) => v,
                Err(e) => {
                    self.state
                        .record_py_err("binary_xtra", format_py_err(py, &e));
                    return;
                }
            };
            let n = out.xtra.len();
            let bad = ix
                .iter()
                .map(|e| e.0)
                .chain(x.iter().map(|e| e.0))
                .chain(lx.iter().map(|e| e.0))
                .find(|&i| i == 0 || i > n);
            if let Some(i) = bad {
                self.state.record_py_err(
                    "binary_xtra",
                    format!("index {i} outside 1..={n}"),
                );
                return;
            }
            for (i, v) in ix {
                out.ixtra[i - 1] = v;
            }
            for (i, v) in x {
                out.xtra[i - 1] = v;
            }
            for (i, v) in lx {
                out.lxtra[i - 1] = v;
            }
        });
        out
    }

    fn supports_set_binary_xtra(&self) -> bool {
        self.has_set_binary_xtra
    }

    /// Calls Python `set_binary_xtra(ixtra, xtra, lxtra)` with the 30-element
    /// `*_old` arrays (`binary/private/binary_evolve.f90:638-640`).
    fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
        if !self.has_set_binary_xtra {
            if self.has_binary_xtra {
                self.state.record_py_err(
                    "set_binary_xtra",
                    String::from(
                        "binary extras object defines `binary_xtra` without \
                         `set_binary_xtra` \
                         (binary/private/binary_evolve.f90:638-640)",
                    ),
                );
            }
            return;
        }
        Python::attach(|py| {
            if let Err(e) = self.py_obj.bind(py).call_method1(
                "set_binary_xtra",
                (
                    xtra.ixtra.as_slice(),
                    xtra.xtra.as_slice(),
                    xtra.lxtra.as_slice(),
                ),
            ) {
                self.state
                    .record_py_err("set_binary_xtra", format_py_err(py, &e));
            }
        });
    }

    fn extra_star_history_columns(
        &self,
        bin: &BinarySystem,
        star_idx: usize,
    ) -> Vec<(String, f64)> {
        if !self.has_extra_star_history_columns {
            return Vec::new();
        }
        let case_dir = self.state.staged_dir_string();
        Python::attach(|py| {
            let snap = match build_binary_snapshot(py, bin, &case_dir) {
                Ok(s) => s,
                Err(e) => {
                    self.state.record_py_err(
                        "extra_star_history_columns",
                        format_py_err(py, &e),
                    );
                    return Vec::new();
                }
            };
            match self
                .py_obj
                .bind(py)
                .call_method1("extra_star_history_columns", (snap, star_idx))
            {
                Ok(res) => {
                    res.extract::<Vec<(String, f64)>>().unwrap_or_else(|e| {
                        self.state.record_py_err(
                            "extra_star_history_columns",
                            format_py_err(py, &e),
                        );
                        Vec::new()
                    })
                }
                Err(e) => {
                    self.state.record_py_err(
                        "extra_star_history_columns",
                        format_py_err(py, &e),
                    );
                    Vec::new()
                }
            }
        })
    }
}
pub(crate) fn run_with_binary_extras<T, F>(
    py: Python<'_>,
    extras: Option<Py<PyAny>>,
    run: F,
) -> PyResult<T>
where
    F: FnOnce(&mut dyn BinaryExtras) -> Result<T, StarError>,
{
    let Some(obj) = extras else {
        let mut default = DefaultBinaryExtras;
        return run(&mut default).map_err(to_py_err);
    };
    let mut adapter = PyBinaryExtrasAdapter::new(py, obj)?;
    match run(&mut adapter) {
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
