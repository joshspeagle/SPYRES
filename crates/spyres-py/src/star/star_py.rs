// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres-star` (`RustStarModel`, ZAMS/pre-MS builders,
//! `.mod`/`.photo` I/O, parallel zone/face microphysics evaluation, coupled 1D
//! Henyey solver, convective boundary overshooting, stellar winds, adaptive
//! remeshing, H211 timestep control, and the evolution driver).

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spyres_star::{
    do_adjust_mesh, eval_dxdt_mix, extract_history_row,
    finish_load_model_standalone_for, format_history_row,
    format_profile_string_checked, interp_q, load_photo_bytes,
    pick_next_timestep, read_mod_str_with_dir, set_hydro_vars,
    solve_composition_diffusion, solve_henyey_step, try_write_photo_bytes,
    write_mod_string, yrs_for_init_timestep, MeshFunctionConfig, StarControls,
    StarJobControls, StarModel,
};

use crate::star::star_helpers_py::{
    report_to_tuple, to_py_err, EvolveStepTuple, HenyeyEquationsPyTuple,
    HistoryTuple, SolverReportTuple,
};

/// Python-exposed wrapper around [`spyres_star::StarModel`].
#[pyclass(name = "RustStarModel")]
#[derive(Clone)]
pub struct PyStarModel {
    /// Inner canonical Rust stellar model.
    pub inner: StarModel,
}

macro_rules! impl_py_star_model {
    (
        scalars: [ $( $sget:ident : $sty:ty ),+ $(,)? ],
        arrays: [ $( $aget:ident ),+ $(,)? ]
    ) => {
        #[pymethods]
        impl PyStarModel {
            /// Loads a ZAMS stellar model from the built-in catalog.
            #[staticmethod]
            #[pyo3(signature = (
                initial_mass=1.0, initial_z=0.02, initial_y=-1.0,
                eval_hydro=false
            ))]
            pub fn from_zams(
                initial_mass: f64,
                initial_z: f64,
                initial_y: f64,
                eval_hydro: bool,
            ) -> PyResult<Self> {
                Self::build_zams(initial_mass, initial_z, initial_y, eval_hydro)
            }

            /// Constructs an $n = 1.5$ pre-main-sequence polytrope model.
            #[staticmethod]
            #[pyo3(signature = (
                initial_mass=1.0, initial_z=0.02, initial_y=-1.0,
                t_c=3.0e5, d_log10_p=0.0, eval_hydro=false
            ))]
            pub fn from_pre_ms(
                initial_mass: f64,
                initial_z: f64,
                initial_y: f64,
                t_c: f64,
                d_log10_p: f64,
                eval_hydro: bool,
            ) -> PyResult<Self> {
                Self::build_pre_ms(
                    initial_mass,
                    initial_z,
                    initial_y,
                    t_c,
                    d_log10_p,
                    eval_hydro,
                )
            }

            /// Parses an ASCII `.mod` model string and optionally runs
            /// `finish_load_model` (`restart=false`). When `search_dir` is
            /// given, the model's network name is resolved there first (a
            /// case directory's own `.net` files), then in the built-in
            /// network bundle (`net/private/net_initialize.f90:286-302`). When
            /// `zbase` is supplied, it overrides the upstream `&kap` `-1.0`
            /// default.
            #[staticmethod]
            #[pyo3(signature = (
                text, search_dir=None, eval_hydro=false, zbase=None
            ))]
            pub fn from_mod_str(
                text: &str,
                search_dir: Option<&str>,
                eval_hydro: bool,
                zbase: Option<f64>,
            ) -> PyResult<Self> {
                let mut c = StarControls::default();
                if let Some(zb) = zbase {
                    c.zbase = zb;
                }
                let mut inner = read_mod_str_with_dir(
                    text,
                    c,
                    StarJobControls::default(),
                    search_dir.map(std::path::Path::new),
                )
                .map_err(to_py_err)?;
                if eval_hydro {
                    finish_load_model_standalone_for(&mut inner, false)
                        .map_err(to_py_err)?;
                }
                Ok(Self { inner })
            }

            /// Base metallicity $Z_{\mathrm{base}}$ from `&kap` (`-1.0` default).
            #[getter]
            pub fn zbase(&self) -> f64 {
                self.inner.kap_config.zbase
            }

            /// Restores a [`PyStarModel`] from binary `.photo` bytes
            /// (including serialized `controls` and `job`).
            ///
            /// With `eval_hydro=false` (default), preserves the decoded
            /// snapshot flags and state verbatim for bit-exact continuation.
            /// With `eval_hydro=true`, applies MESA restart semantics
            /// (`doing_first_model_of_run = false`,
            /// `doing_first_model_after_restart = true`,
            /// `finish_load_model(..., restart=true)`, and the
            /// `max_years_for_timestep` cap on `dt_next`,
            /// `star/private/init.f90:899-912`).
            #[staticmethod]
            #[pyo3(signature = (bytes, eval_hydro=false))]
            pub fn from_photo_bytes(
                bytes: &[u8],
                eval_hydro: bool,
            ) -> PyResult<Self> {
                let mut inner = load_photo_bytes(bytes).map_err(to_py_err)?;
                if eval_hydro {
                    finish_load_model_standalone_for(&mut inner, true)
                        .map_err(to_py_err)?;
                }
                Ok(Self { inner })
            }

            /// Serializes the model into an ASCII `.mod` string.
            pub fn to_mod_str(&self) -> PyResult<String> {
                write_mod_string(&self.inner).map_err(to_py_err)
            }

            /// Serializes the model into binary `.photo` checkpoint bytes.
            pub fn to_photo_bytes<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Bound<'py, PyBytes>> {
                let bytes =
                    try_write_photo_bytes(&self.inner).map_err(to_py_err)?;
                Ok(PyBytes::new(py, &bytes))
            }

            /// Returns an independent copy of the full model state, including
            /// the start-of-step, solver and mixing state that
            /// `set_primary_state` does not reset.
            #[must_use]
            pub fn copy(&self) -> Self {
                self.clone()
            }

            /// Evaluates zone and face microphysics (`set_hydro_vars`).
            #[pyo3(signature = (skip_net=false, skip_net_jacobian=false))]
            pub fn eval_hydro_vars(
                &mut self,
                py: Python<'_>,
                skip_net: bool,
                skip_net_jacobian: bool,
            ) -> PyResult<()> {
                let inner = &mut self.inner;
                py.detach(|| set_hydro_vars(inner, skip_net, skip_net_jacobian))
                    .map_err(to_py_err)
            }

            /// Sets and returns `teff` from the photosphere, as `set_phot_info`
            /// (`star/private/star_utils.f90:1094-1125`). `set_hydro_vars`
            /// does not set `teff`; upstream sets it in `do_report`
            /// (`star/private/report.f90:327`), which ends every model load
            /// (`star/private/read_model.f90:198`).
            pub fn set_phot_info(&mut self) -> f64 {
                spyres_star::io::report::set_phot_info(&mut self.inner)
            }

            /// Replaces primary state arrays and updates staggered geometry.
            pub fn set_primary_state(
                &mut self,
                lnd: PyReadonlyArray1<'_, f64>,
                ln_t: PyReadonlyArray1<'_, f64>,
                ln_r: PyReadonlyArray1<'_, f64>,
                lum: PyReadonlyArray1<'_, f64>,
                dq: PyReadonlyArray1<'_, f64>,
                xa: PyReadonlyArray2<'_, f64>,
            ) -> PyResult<()> {
                self.do_set_primary_state(lnd, ln_t, ln_r, lum, dq, xa)
            }

            /// Sets the current and proposed next timestep $\Delta t$ in seconds.
            #[setter]
            pub fn set_dt(&mut self, dt: f64) {
                self.inner.dt = dt;
                self.inner.dt_next = dt;
            }

            /// Whether the MLT evaluation may set `mlt_vc`
            /// (`s% okay_to_set_mlt_vc`). A new star starts with `.false.`
            /// (`star/private/init.f90:541`).
            #[getter]
            pub const fn okay_to_set_mlt_vc(&self) -> bool {
                self.inner.aux.okay_to_set_mlt_vc
            }

            /// Sets `s% okay_to_set_mlt_vc`; `finish_load_model` sets it
            /// `.true.` for a model without saved `mlt_vc`
            /// (`star/private/read_model.f90:157-159`).
            #[setter]
            pub fn set_okay_to_set_mlt_vc(&mut self, okay: bool) {
                self.inner.aux.okay_to_set_mlt_vc = okay;
            }

            /// Count of full `set_vars` evaluations (`s% num_setvars`).
            #[getter]
            pub const fn num_setvars(&self) -> i64 {
                self.inner.run_counters.num_setvars
            }

            /// Whether stellar rotation (`s% rotation_flag`) is enabled.
            #[getter]
            pub fn rotation_flag(&self) -> bool {
                self.inner.controls.rotation_flag
            }

            /// Sets `s% rotation_flag` on the model's star controls.
            #[setter]
            pub fn set_rotation_flag(&mut self, enabled: bool) -> PyResult<()> {
                self.inner
                    .override_controls_with(
                        "spyres_py:set_rotation_flag",
                        "Python StarModel.rotation_flag setter",
                        |c| {
                            c.rotation_flag = enabled;
                        },
                    )
                    .map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(e.to_string())
                    })?;
                Ok(())
            }

            /// Sets `mesh_delta_coeff` and `varcontrol_target` on `controls`.
            #[pyo3(signature = (
                mesh_delta_coeff=1.0, varcontrol_target=1.0e-3
            ))]
            pub fn set_evolve_controls(
                &mut self,
                mesh_delta_coeff: f64,
                varcontrol_target: f64,
            ) -> PyResult<()> {
                self.inner
                    .override_controls_with(
                        "spyres_py:set_evolve_controls",
                        "Python StarModel.set_evolve_controls",
                        |c| {
                            c.mesh_delta_coeff = mesh_delta_coeff;
                            c.varcontrol_target = varcontrol_target;
                        },
                    )
                    .map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(e.to_string())
                    })?;
                Ok(())
            }

            /// Apply an audited `CFG-RTW-002` explicit override to a control.
            #[pyo3(signature = (namelist, key, value, *, actor, reason, subscript=None))]
            pub fn override_control(
                &mut self,
                namelist: &str,
                key: &str,
                value: &Bound<'_, PyAny>,
                actor: &str,
                reason: &str,
                subscript: Option<&str>,
            ) -> PyResult<()> {
                let pv = crate::star::provenance_py::extract_provenance_value(value)?;
                self.inner
                    .override_control(namelist, key, subscript, &pv, actor, reason)
                    .map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(e.to_string())
                    })
            }

            /// Return a read-only list of recorded provenance write events.
            pub fn provenance_write_log<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
                let logs = crate::star::provenance_py::star_model_logs(&self.inner);
                crate::star::provenance_py::logs_to_py_list(py, &logs)
            }

            /// Export a deterministic `spyres-run-record/1` JSON string.
            #[pyo3(signature = (stage_id="stage_1"))]
            pub fn run_record_json(&self, stage_id: &str) -> String {
                let logs = crate::star::provenance_py::star_model_logs(&self.inner);
                crate::star::provenance_py::build_run_record_json(
                    "star",
                    stage_id,
                    &logs,
                )
            }

            /// Snapshots current state arrays as start-of-step `*_start` values.
            pub fn save_start_values(&mut self) -> PyResult<()> {
                self.inner.save_start_values().map_err(to_py_err)
            }

            /// Records the start-of-step energy integrals, including
            /// `total_internal_energy_old`, as the step driver does after
            /// `set_mdot` (`star/private/evolve.f90:427-453`). Standalone
            /// `eval_equations` and `solve_henyey` callers must call it
            /// first: the energy equation's scale reads that total.
            pub fn record_start_of_step_energy_integrals(&mut self) {
                spyres_star::record_start_of_step_energy_integrals(
                    &mut self.inner,
                );
            }

            /// Snapshots current state arrays as previous-step `*_old` values.
            pub fn save_old_values(&mut self) {
                self.inner.save_old_values();
            }

            /// Evaluates the coupled 1D Henyey residual vector and scaled
            /// block-tridiagonal Jacobian `(equ, lblk, dblk, ublk, x_scale)`.
            #[pyo3(signature = (include_chem=false))]
            pub fn eval_equations<'py>(
                &mut self,
                py: Python<'py>,
                include_chem: bool,
            ) -> PyResult<HenyeyEquationsPyTuple<'py>> {
                self.do_eval_equations(py, include_chem)
            }

            /// Executes a damped Newton-Raphson Henyey step.
            #[pyo3(signature = (include_chem=false, use_bcyclic=true))]
            pub fn solve_henyey(
                &mut self,
                py: Python<'_>,
                include_chem: bool,
                use_bcyclic: bool,
            ) -> PyResult<SolverReportTuple> {
                // MESA has only the `bcyclic` linear solver
                // (`star/private/star_solver.f90:1015-1066`).
                if !use_bcyclic {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "use_bcyclic = False: MESA 26.4.1 has no block-Thomas \
                         solver path",
                    ));
                }
                let inner = &mut self.inner;
                let rep = py
                    .detach(|| solve_henyey_step(inner, include_chem))
                    .map_err(to_py_err)?;
                Ok(report_to_tuple(rep))
            }

            /// Surface $\ln P_{\mathrm{surf}}$ from atmosphere BC.
            #[getter]
            pub const fn ln_peos_surf(&self) -> f64 {
                self.inner.ln_peos_surf_ad.val
            }

            /// Surface $\ln T_{\mathrm{surf}}$ from atmosphere BC.
            #[getter]
            pub const fn ln_t_surf(&self) -> f64 {
                self.inner.ln_t_surf_ad.val
            }

            /// Active isotope names.
            #[getter]
            pub fn iso_names(&self) -> Vec<String> {
                self.inner.iso_names.clone()
            }

            /// Active 1-based `chem_id` indices.
            #[getter]
            pub fn chem_id(&self) -> Vec<usize> {
                self.inner.chem_id.clone()
            }

            /// Cell species mass fractions `(nz, species)`.
            #[getter]
            pub fn xa<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Bound<'py, PyArray2<f64>>> {
                PyArray1::from_slice(py, &self.inner.xa)
                    .reshape([self.inner.nz, self.inner.species])
            }

            /// Cell gravitational energy rate $\epsilon_{\mathrm{grav}}$.
            #[getter]
            pub fn eps_grav<'py>(
                &self,
                py: Python<'py>,
            ) -> Bound<'py, PyArray1<f64>> {
                let vals: Vec<f64> =
                    self.inner.eps_grav_ad.iter().map(|a| a.val).collect();
                PyArray1::from_vec(py, vals)
            }

            /// Cell nuclear abundance rate $\dot{X}_{j,k}$ `(nz, species)`.
            #[getter]
            pub fn dxdt_nuc<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Bound<'py, PyArray2<f64>>> {
                PyArray1::from_slice(py, &self.inner.dxdt_nuc)
                    .reshape([self.inner.nz, self.inner.species])
            }

            /// Face integer mixing classification codes (`0 = NoMixing`, etc.).
            #[getter]
            pub fn mixing_type<'py>(
                &self,
                py: Python<'py>,
            ) -> Bound<'py, PyArray1<i32>> {
                let codes: Vec<i32> =
                    self.inner.mixing_type.iter().map(|m| m.code()).collect();
                PyArray1::from_vec(py, codes)
            }

            /// Cleans mixing glitches, locates convective boundaries, applies
            /// overshooting, and updates `sig`, returning `num_conv_boundaries`.
            #[pyo3(signature = (
                dt, overshoot_f=0.0, overshoot_f0=0.004, scheme="exponential"
            ))]
            pub fn update_mixing(
                &mut self,
                dt: f64,
                overshoot_f: f64,
                overshoot_f0: f64,
                scheme: &str,
            ) -> PyResult<usize> {
                self.do_update_mixing(dt, overshoot_f, overshoot_f0, scheme)
            }

            /// Explicit mass-conserving diffusive species mixing rate.
            pub fn eval_dxdt_mix<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Bound<'py, PyArray2<f64>>> {
                PyArray1::from_vec(py, eval_dxdt_mix(&self.inner))
                    .reshape([self.inner.nz, self.inner.species])
            }

            /// Implicit backward-Euler species diffusion over `dt` (s).
            pub fn solve_diffusion(&mut self, dt: f64) {
                solve_composition_diffusion(&mut self.inner, dt);
            }

            /// Tridiagonal rotational angular momentum diffusion (`do_solve_omega_mix`).
            pub fn run_omega_mix(
                &mut self,
                dt: f64,
                omega: PyReadonlyArray1<'_, f64>,
                nu_omega: PyReadonlyArray1<'_, f64>,
            ) -> PyResult<()> {
                self.do_run_omega_mix(dt, omega, nu_omega)
            }

            /// Executes `do_struct_burn_mix` (coupled or operator-split).
            #[pyo3(signature = (
                dt, op_split_burn=false, use_bcyclic=true,
                overshoot_f=0.0, overshoot_f0=0.004
            ))]
            pub fn step_struct_burn_mix(
                &mut self,
                py: Python<'_>,
                dt: f64,
                op_split_burn: bool,
                use_bcyclic: bool,
                overshoot_f: f64,
                overshoot_f0: f64,
            ) -> PyResult<SolverReportTuple> {
                self.do_step_struct_burn_mix(
                    py,
                    dt,
                    op_split_burn,
                    use_bcyclic,
                    overshoot_f,
                    overshoot_f0,
                )
            }

            /// Evaluates wind mass loss and applies `do_adjust_mass`.
            #[pyo3(signature = (scheme="Dutch", eta=1.0, dt=0.0))]
            pub fn apply_wind_and_adjust_mass(
                &mut self,
                scheme: &str,
                eta: f64,
                dt: f64,
            ) -> PyResult<f64> {
                self.do_apply_wind(scheme, eta, dt)
            }

            /// Applies an explicit mass change `delta_m` (`g`) via `do_adjust_mass`.
            #[pyo3(signature = (delta_m, q_k_a=0.99, q_k_b=0.95))]
            pub fn adjust_mass(
                &mut self,
                delta_m: f64,
                q_k_a: f64,
                q_k_b: f64,
            ) -> PyResult<()> {
                self.do_adjust_mass_py(delta_m, q_k_a, q_k_b)
            }

            /// Executes adaptive remeshing (`do_adjust_mesh`).
            pub fn adjust_mesh(&mut self) -> PyResult<(usize, usize)> {
                let cfg = MeshFunctionConfig::from_controls(&self.inner.controls);
                do_adjust_mesh(&mut self.inner, &cfg).map_err(to_py_err)
            }

            /// Computes `(dt_next, varcontrol, dt_limit_ratio)` via H211 filter.
            #[pyo3(signature = (
                max_timestep_factor=1.2, min_timestep_factor=0.5
            ))]
            pub fn pick_next_timestep(
                &mut self,
                max_timestep_factor: f64,
                min_timestep_factor: f64,
            ) -> PyResult<(f64, f64, f64)> {
                let r = pick_next_timestep(
                    &mut self.inner,
                    max_timestep_factor,
                    min_timestep_factor,
                )
                .map_err(to_py_err)?;
                Ok((r.dt_next, r.varcontrol, r.dt_limit_ratio))
            }

            /// Executes a single evolutionary step (`star_evolve_step`).
            #[pyo3(signature = (
                do_remesh=false, op_split_burn=false, use_bcyclic=true
            ))]
            pub fn evolve_step(
                &mut self,
                py: Python<'_>,
                do_remesh: bool,
                op_split_burn: bool,
                use_bcyclic: bool,
            ) -> PyResult<EvolveStepTuple> {
                self.do_evolve_step(py, do_remesh, op_split_burn, use_bcyclic)
            }

            /// Evolves the model for up to `max_steps` steps (`star_evolve`).
            #[pyo3(signature = (
                max_steps, do_remesh=false, op_split_burn=false,
                use_bcyclic=true, max_age=None
            ))]
            pub fn evolve(
                &mut self,
                py: Python<'_>,
                max_steps: usize,
                do_remesh: bool,
                op_split_burn: bool,
                use_bcyclic: bool,
                max_age: Option<f64>,
            ) -> PyResult<Vec<EvolveStepTuple>> {
                self.do_evolve(
                    py,
                    max_steps,
                    do_remesh,
                    op_split_burn,
                    use_bcyclic,
                    max_age,
                )
            }

            /// Extracts `(int_counts, float_metrics)` for `history.data`.
            pub fn history_tuple(&self) -> PyResult<HistoryTuple> {
                self.do_history_tuple()
            }

            /// Formats a fixed-width MESA `history.data` row string.
            pub fn to_history_line(&self) -> PyResult<String> {
                let row =
                    extract_history_row(&self.inner).map_err(to_py_err)?;
                Ok(format_history_row(&row))
            }

            /// Formats a radial MESA `profile.data` table string.
            pub fn to_profile_str(&self) -> PyResult<String> {
                format_profile_string_checked(&self.inner).map_err(to_py_err)
            }

            $(
                #[doc = concat!("Returns scalar `", stringify!($sget), "`.")]
                #[getter]
                pub const fn $sget(&self) -> $sty {
                    self.inner.$sget
                }
            )+

            $(
                #[doc = concat!("Returns 1D array `", stringify!($aget), "`.")]
                #[getter]
                pub fn $aget<'py>(
                    &self,
                    py: Python<'py>,
                ) -> Bound<'py, PyArray1<f64>> {
                    PyArray1::from_slice(py, &self.inner.$aget)
                }
            )+
        }
    };
}

impl_py_star_model!(
    scalars: [
        nz: usize, species: usize, model_number: usize, star_age: f64,
        dt: f64, dt_next: f64, dt_old: f64, mstar: f64, teff: f64,
        r_center: f64, l_center: f64, m_center: f64, v_center: f64,
        total_num_solver_iterations: usize, total_num_solver_calls: usize,
        num_retries: usize, num_redos: usize,
        micro_cache_hits: usize, micro_cache_misses: usize
    ],
    arrays: [
        lnd, lnd_start, ln_t, ln_r, ln_r_start, lum, dq, q, xq, m, dm, dm_bar,
        r, rmid, grav, rho, t, xh_mass, yhe_mass, pgas, prad, peos, peos_start,
        ln_peos, energy, energy_start, entropy, grada, cp, cv, chi_rho, chi_t,
        gamma1, eta, mu, csound, opacity, tau, non_nuc_neu, non_nuc_neu_start,
        eps_nuc, eps_mdot, gradt, gradr, gradl, scale_height, mlt_vc, mlt_d,
        mlt_cdc, d_mix, conv_vel, sig, omega, j_rot, brunt_b, brunt_n2
    ]
);

/// Computes the initial ZAMS timestep in years (`yrs_for_init_timestep`).
#[pyfunction]
pub fn star_yrs_for_init_timestep(m_msun: f64) -> f64 {
    yrs_for_init_timestep(m_msun)
}

/// Interpolates profile `v1` from Lagrangian grid `dq1` onto `dq2` (`interp_q`).
#[pyfunction]
pub fn star_interp_q<'py>(
    py: Python<'py>,
    dq1: PyReadonlyArray1<'py, f64>,
    v1: PyReadonlyArray1<'py, f64>,
    dq2: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = interp_q(dq1.as_slice()?, v1.as_slice()?, dq2.as_slice()?)
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Registers `spyres-star` classes and functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStarModel>()?;
    m.add_function(wrap_pyfunction!(star_yrs_for_init_timestep, m)?)?;
    m.add_function(wrap_pyfunction!(star_interp_q, m)?)?;
    Ok(())
}
