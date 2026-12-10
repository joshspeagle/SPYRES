// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` `PyRspBuildContext` wrapper and full `GYRE` mode eigensolver helpers
//! for test-side `RSP` and `GYRE` extras (`#148`).

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECDAY, SECYER};
use spyres_eos::{eos_dt_get, HelmTable, I_LN_PGAS};
use spyres_star::rsp::build::do1_rsp_build;
use spyres_star::{
    get_or_load_net, parse_gyre_mesa_model, solve_bvp_eigenmodes,
    InertiaNormKind, InlistBundle, OuterBoundKind, StarModel,
};

use crate::star::star_helpers_py::to_py_err;
use crate::star::star_py::PyStarModel;

/// Context passed into Python `other_rsp_build_model` hooks so test suites can
/// build static `RSP` envelopes and run linear `LINA` instability scans using
/// parsed inlist controls without embedding case logic in Rust (`#148`).
#[pyclass(module = "spyres._rust")]
pub struct PyRspBuildContext {
    bundle: InlistBundle,
    output_dir: Option<PathBuf>,
    /// The star `build_rsp_model` set up and passes to
    /// `other_rsp_build_model` (`star/private/rsp.f90:110-111`), on which
    /// [`Self::eval_lina`] runs `star_do1_rsp_build`; `None` outside that
    /// hook.
    star: std::sync::Mutex<Option<StarModel>>,
}

impl PyRspBuildContext {
    /// Constructs a [`PyRspBuildContext`] from an already-loaded
    /// [`InlistBundle`].
    #[must_use]
    pub fn from_bundle(bundle: &InlistBundle) -> Self {
        Self::from_bundle_with_output_dir(bundle, None)
    }

    /// Constructs a [`PyRspBuildContext`] from an already-loaded
    /// [`InlistBundle`] and optional run output directory.
    #[must_use]
    pub fn from_bundle_with_output_dir(
        bundle: &InlistBundle,
        output_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            bundle: bundle.clone(),
            output_dir,
            star: std::sync::Mutex::new(None),
        }
    }

    /// Hands the star `build_rsp_model` set up to this context for the
    /// `other_rsp_build_model` hook.
    #[must_use]
    pub fn with_star(self, star: StarModel) -> Self {
        Self {
            star: std::sync::Mutex::new(Some(star)),
            ..self
        }
    }

    /// Takes the star back after the hook.
    pub fn take_star(&self) -> Option<StarModel> {
        self.star.lock().ok().and_then(|mut g| g.take())
    }

    /// The network an `other_build_initial_model` hook builds with when it
    /// names none. `model_builder` calls `do_micro_change_net(s,
    /// s% initial_model_new_net_name)` before `build_initial_model` when
    /// `initial_model_change_net` is set, and otherwise `set_net` on
    /// `s% net_name = s% default_net_name` (`star/private/init.f90:933,
    /// 950-960`; the flag is `change_net .or. change_initial_net`,
    /// `star/job/run_star_support.f90:1695`). An empty `new_net_name` under
    /// `change_net` is passed on as upstream does and fails to load.
    fn build_net_name(&self) -> &str {
        let job = &self.bundle.job;
        if job.change_net || job.change_initial_net {
            job.new_net_name.trim()
        } else {
            "basic.net"
        }
    }
}

#[pymethods]
impl PyRspBuildContext {
    /// Staged case directory path for the active stage.
    #[getter]
    pub fn case_dir(&self) -> String {
        self.bundle.case_dir.to_string_lossy().into_owned()
    }

    /// Output directory path for auxiliary `RSP` outputs, falling back to
    /// `case_dir` when no separate output directory was configured.
    #[getter]
    pub fn output_dir(&self) -> String {
        self.output_dir
            .as_deref()
            .unwrap_or(self.bundle.case_dir.as_path())
            .to_string_lossy()
            .into_owned()
    }

    /// Alias for [`Self::output_dir`].
    #[getter]
    pub fn work_dir(&self) -> String {
        self.output_dir()
    }

    /// Envelope total mass (`RSP_mass`, $M_\odot$).
    #[getter]
    pub const fn rsp_mass(&self) -> f64 {
        self.bundle.controls.rsp_mass
    }

    /// Envelope hydrogen mass fraction (`RSP_X`).
    #[getter]
    pub const fn rsp_x(&self) -> f64 {
        self.bundle.controls.rsp_x
    }

    /// Envelope metallicity mass fraction (`RSP_Z`).
    #[getter]
    pub const fn rsp_z(&self) -> f64 {
        self.bundle.controls.rsp_z
    }

    /// Turbulent convective mixing-length parameter `RSP_alfam`.
    #[getter]
    pub const fn rsp_alfam(&self) -> f64 {
        self.bundle.controls.rsp.alfam
    }

    /// Eddy-viscosity parameter `RSP_alfap`.
    #[getter]
    pub const fn rsp_alfap(&self) -> f64 {
        self.bundle.controls.rsp.alfap
    }

    /// Turbulent-flux parameter `RSP_alfat`.
    #[getter]
    pub const fn rsp_alfat(&self) -> f64 {
        self.bundle.controls.rsp.alfat
    }

    /// Radiative-damping parameter `RSP_gammar`.
    #[getter]
    pub const fn rsp_gammar(&self) -> f64 {
        self.bundle.controls.rsp.gammar
    }

    /// Floating-point user control array `x_ctrl`.
    #[getter]
    pub fn x_ctrl(&self) -> Vec<f64> {
        self.bundle.controls.x_ctrl.clone()
    }

    /// Integer user control array `x_integer_ctrl`.
    #[getter]
    pub fn x_integer_ctrl(&self) -> Vec<i64> {
        self.bundle.controls.x_integer_ctrl.clone()
    }

    /// Logical user control array `x_logical_ctrl`.
    #[getter]
    pub fn x_logical_ctrl(&self) -> Vec<bool> {
        self.bundle.controls.x_logical_ctrl.clone()
    }

    /// String user control array `x_character_ctrl`.
    #[getter]
    pub fn x_character_ctrl(&self) -> Vec<String> {
        self.bundle.controls.x_character_ctrl.clone()
    }

    /// Sets `s% RSP_Teff`, `s% RSP_L` and `s% RSP_nmodes` on the hook's star
    /// and runs `star_do1_rsp_build(s, ierr)` on it
    /// (`star/private/rsp.f90:39-67`), as
    /// `star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:157,
    /// 166-167, 195` do, returning `rsp_LINA_periods` (days) and
    /// `rsp_LINA_growth_rates` for the `n_modes` modes. The assignments stay
    /// on the star, and so do the random draws of a failed build
    /// (`:196-200`).
    #[pyo3(signature = (teff_k, l_lsun, n_modes = 3))]
    pub fn eval_lina(
        &self,
        py: Python<'_>,
        teff_k: f64,
        l_lsun: f64,
        n_modes: usize,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let log_dir = self
            .bundle
            .case_dir
            .join(self.bundle.controls.output.log_directory.trim());
        let mut guard = self.star.lock().map_err(|_| {
            PyRuntimeError::new_err("RSP build star lock poisoned")
        })?;
        let star = guard.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err(
                "eval_lina runs star_do1_rsp_build on the star passed to \
                 other_rsp_build_model; there is none here",
            )
        })?;
        star.controls.rsp_teff = teff_k;
        star.controls.rsp_l = l_lsun;
        star.controls.rsp.nmodes = n_modes;
        py.detach(|| do1_rsp_build(star, Some(&log_dir)))
            .map_err(to_py_err)?;
        let lina = star
            .aux
            .rsp
            .build
            .as_ref()
            .and_then(|b| b.lina.as_ref())
            .ok_or_else(|| {
                PyValueError::new_err("do_LINA returned no linear mode output")
            })?;
        let periods_days: Vec<f64> =
            lina.periods_sec.iter().map(|&p| p / SECDAY).collect();
        Ok((periods_days, lina.growth_rates.clone()))
    }

    /// Default initial reaction network name (`"basic.net"`).
    #[getter]
    pub const fn default_net_name(&self) -> &'static str {
        "basic.net"
    }

    /// Resolves `(chem_id, iso_names, net_iso)` for `net_name` (default: the
    /// network the build runs with, `new_net_name` under `change_net`,
    /// otherwise `"basic.net"`).
    #[pyo3(signature = (net_name = None))]
    pub fn net_info<'py>(
        &self,
        py: Python<'py>,
        net_name: Option<&str>,
    ) -> PyResult<(Vec<usize>, Vec<String>, Bound<'py, PyDict>)> {
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        let (iso_names, net_iso_map) = resolve_net_iso_names(&net.chem_id);
        let d = PyDict::new(py);
        for (iso, idx) in net_iso_map {
            d.set_item(iso, idx)?;
        }
        Ok((net.chem_id.clone(), iso_names, d))
    }

    /// Evaluates the staged bundle's `eosDT_get` cascade at `(rho, temp, xa)`.
    #[pyo3(signature = (rho, temp, xa, net_name = None))]
    pub fn eos_dt_get<'py>(
        &self,
        py: Python<'py>,
        rho: f64,
        temp: f64,
        xa: Vec<f64>,
        net_name: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        if xa.len() != net.chem_id.len() {
            return Err(PyValueError::new_err(format!(
                "xa length {} != network species {}",
                xa.len(),
                net.chem_id.len()
            )));
        }
        let ht = HelmTable::builtin()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = eos_dt_get(
            ht,
            rho,
            temp,
            &net.chem_id,
            &xa,
            &self.bundle.eos_config,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        let ln_pgas = out.res[I_LN_PGAS];
        d.set_item("ln_pgas", ln_pgas)?;
        d.set_item("pgas", spyres_math::exp(ln_pgas))?;
        d.set_item("res", out.res.to_vec())?;
        d.set_item("d_dlnd", out.d_dlnd.to_vec())?;
        d.set_item("d_dlnt", out.d_dln_t.to_vec())?;
        Ok(d)
    }

    /// Constructs and initializes a custom [`PyStarModel`] for
    /// `other_build_initial_model` hooks from profile arrays `(lnd, ln_t,
    /// ln_r, lum, dq, xa)` and boundary scalars.
    #[pyo3(signature = (
        lnd,
        ln_t,
        ln_r,
        lum,
        dq,
        xa,
        m_center = 0.0,
        r_center = 0.0,
        l_center = 0.0,
        v_center = 0.0,
        mstar = None,
        xmstar = None,
        dt_next = None,
        net_name = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn build_star_model(
        &self,
        lnd: Vec<f64>,
        ln_t: Vec<f64>,
        ln_r: Vec<f64>,
        lum: Vec<f64>,
        dq: Vec<f64>,
        xa: &Bound<'_, PyAny>,
        m_center: f64,
        r_center: f64,
        l_center: f64,
        v_center: f64,
        mstar: Option<f64>,
        xmstar: Option<f64>,
        dt_next: Option<f64>,
        net_name: Option<&str>,
    ) -> PyResult<PyStarModel> {
        let nz = lnd.len();
        if nz < 2 {
            return Err(PyValueError::new_err(
                "build_star_model requires nz >= 2",
            ));
        }
        for (label, len) in [
            ("ln_t", ln_t.len()),
            ("ln_r", ln_r.len()),
            ("lum", lum.len()),
            ("dq", dq.len()),
        ] {
            if len != nz {
                return Err(PyValueError::new_err(format!(
                    "{label} length {len} != nz {nz}"
                )));
            }
        }
        let name = net_name.unwrap_or(self.build_net_name());
        let net = get_or_load_net(name, Some(&self.bundle.case_dir))
            .map_err(to_py_err)?;
        let ns = net.chem_id.len();
        let xa_flat = extract_xa_flat(xa, nz, ns)?;

        let mut controls = self.bundle.controls.clone();
        if controls.initial_y < 0.0 {
            controls.initial_y =
                (0.24 + 2.0 * controls.initial_z).clamp(0.0, 1.0);
        }
        controls.v_flag = false;
        controls.u_flag = false;
        controls.rotation_flag = false;

        let mut job = self.bundle.job.clone();
        job.net_name.clone_from(&net.net_filename);

        let mut model = StarModel::new(nz, net.chem_id.clone(), job, controls);
        model.eos_config = self.bundle.eos_config;
        model.kap_config = self.bundle.kap_config.clone();
        model.m_center = m_center;
        model.r_center = r_center;
        model.l_center = l_center;
        model.v_center = v_center;
        let resolved_mstar =
            mstar.unwrap_or(model.controls.initial_mass * M_SUN);
        let resolved_xmstar = xmstar.unwrap_or(resolved_mstar - m_center);
        model.mstar = resolved_mstar;
        model.xmstar = resolved_xmstar;
        model.mstar_start = resolved_mstar;
        model.mstar_old = resolved_mstar;
        model.lnd = lnd;
        model.ln_t = ln_t;
        model.ln_r = ln_r;
        model.lum = lum;
        model.dq = dq;
        model.xa = xa_flat;
        model.model_number = 0;
        model.star_age = 0.0;
        let mut resolved_dt = dt_next.unwrap_or(1.0e-5 * SECYER);
        if model.controls.max_years_for_timestep > 0.0 {
            resolved_dt =
                resolved_dt.min(SECYER * model.controls.max_years_for_timestep);
        }
        (model.dt, model.dt_next, model.dt_old) =
            (resolved_dt, resolved_dt, 0.0);
        model.finish_init_model().map_err(to_py_err)?;
        Ok(PyStarModel { inner: model })
    }
}

fn resolve_net_iso_names(
    chem_id: &[usize],
) -> (Vec<String>, Vec<(String, usize)>) {
    let catalog = NuclideCatalog::builtin_ref();
    let mut iso_names = Vec::with_capacity(chem_id.len());
    let mut net_iso = Vec::with_capacity(chem_id.len());
    for (j, &cid) in chem_id.iter().enumerate() {
        let name = catalog
            .get_by_id(cid)
            .map_or_else(|| format!("iso_{cid}"), |n| n.name.clone());
        net_iso.push((name.to_ascii_lowercase(), j));
        iso_names.push(name);
    }
    (iso_names, net_iso)
}

fn extract_xa_flat(
    xa: &Bound<'_, PyAny>,
    nz: usize,
    species: usize,
) -> PyResult<Vec<f64>> {
    if let Ok(rows) = xa.extract::<Vec<Vec<f64>>>() {
        if rows.len() != nz {
            return Err(PyValueError::new_err(format!(
                "xa row count {} != nz {nz}",
                rows.len()
            )));
        }
        let mut flat = Vec::with_capacity(nz * species);
        for (k, row) in rows.iter().enumerate() {
            if row.len() != species {
                return Err(PyValueError::new_err(format!(
                    "xa[{k}] length {} != species {species}",
                    row.len()
                )));
            }
            flat.extend_from_slice(row);
        }
        return Ok(flat);
    }
    let flat: Vec<f64> = xa.extract()?;
    if flat.len() != nz * species {
        return Err(PyValueError::new_err(format!(
            "xa flat length {} != nz * species ({})",
            flat.len(),
            nz * species
        )));
    }
    Ok(flat)
}

/// Solves adiabatic `GYRE` MESA modes and returns eigenfunction radial profiles:
/// `(l, n_p, n_g, n_pg, freq_uhz, x_grid, xi_r)` per solved eigenmode.
#[pyfunction]
#[pyo3(signature = (gyre_content, l = 0, omega_min = 0.5, omega_max = 12.0, n_freq = 400))]
#[allow(clippy::type_complexity)]
pub fn star_solve_gyre_mesa_modes_full(
    py: Python<'_>,
    gyre_content: &str,
    l: usize,
    omega_min: f64,
    omega_max: f64,
    n_freq: usize,
) -> PyResult<Vec<(usize, i32, i32, i32, f64, Py<PyList>, Vec<f64>)>> {
    let (x_grid, raw_modes) = py.detach(|| {
        let bvp = parse_gyre_mesa_model(gyre_content);
        let x_grid: Vec<f64> = bvp.pts.iter().map(|pt| pt.x).collect();
        let n = n_freq.max(2);
        let grid: Vec<f64> = (0..n)
            .map(|i| {
                omega_min
                    + (omega_max - omega_min) * (i as f64) / ((n - 1) as f64)
            })
            .collect();
        let modes = solve_bvp_eigenmodes(
            &bvp,
            l,
            &grid,
            OuterBoundKind::Vacuum,
            InertiaNormKind::Both,
        );
        let solved: Vec<(usize, i32, i32, i32, f64, Vec<f64>)> = modes
            .into_iter()
            .map(|m| {
                let xi_r: Vec<f64> = x_grid
                    .iter()
                    .zip(m.y.iter())
                    .map(|(&x, y)| {
                        let scale = match m.l {
                            0 if x == 0.0 => 0.0,
                            0 => 1.0 / x,
                            1 => 1.0,
                            _ => spyres_math::powi_f90(x, (m.l as i32) - 1),
                        };
                        scale * y[0]
                    })
                    .collect();
                (m.l, m.n_p, m.n_g, m.n_pg, m.freq_uhz, xi_r)
            })
            .collect();
        (x_grid, solved)
    });
    let shared_x_grid = PyList::new(py, &x_grid)?.unbind();
    Ok(raw_modes
        .into_iter()
        .map(|(m_l, n_p, n_g, n_pg, freq_uhz, xi_r)| {
            (
                m_l,
                n_p,
                n_g,
                n_pg,
                freq_uhz,
                shared_x_grid.clone_ref(py),
                xi_r,
            )
        })
        .collect())
}

/// Registers `PyRspBuildContext` and `star_solve_gyre_mesa_modes_full` on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRspBuildContext>()?;
    m.add_function(wrap_pyfunction!(star_solve_gyre_mesa_modes_full, m)?)?;
    Ok(())
}
