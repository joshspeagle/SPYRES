// SPDX-License-Identifier: GPL-3.0-or-later
//! Internal implementation helpers for [`crate::star::star_py::PyStarModel`].
//!
//! Separates the multi-step marshalling, validation, and GIL-releasing logic
//! for ZAMS/pre-MS initialization, primary state synchronization, block
//! Jacobian reshaping, mixing/overshooting updates, stellar winds, and
//! history extraction from the `#[pymethods]` dispatch table in
//! [`crate::star::star_py`].

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::{
    apply_overshoot_configs, build_pre_ms_model, clean_mixing_glitches,
    compute_convection_sigmas, do_adjust_mass, do_solve_omega_mix,
    do_struct_burn_mix, eval_henyey_equations, extract_history_row,
    finish_load_model_standalone, load_zams_model,
    locate_convection_boundaries, set_mdot, set_rotation_info,
    set_start_of_step_info, star_evolve, star_evolve_step, use_xh_to_update_i_rot_and_j_rot, EvolveStepReport,
    HenyeySolverReport, OmegaMixOutcome, OvershootConfig, OvershootScheme,
    StarControls, StarError, StarJobControls, StartOfStepCall, WindScheme,
};

use crate::star::star_py::PyStarModel;

/// Return tuple for `eval_equations` (`(equ, lblk, dblk, ublk, x_scale)`).
pub type HenyeyEquationsPyTuple<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
);

/// Return tuple for `solve_henyey` and `step_struct_burn_mix`.
pub type SolverReportTuple = (bool, usize, f64, f64, f64, f64);

/// Return tuple for `evolve_step` and `evolve`.
pub type EvolveStepTuple =
    (usize, f64, f64, f64, usize, usize, usize, usize, f64, bool);

/// Return tuple for `history_tuple`.
pub type HistoryTuple = ((usize, usize, usize, usize), [f64; 13]);

/// Maps [`StarError`] to Python `ValueError`.
pub fn to_py_err(e: StarError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Converts [`HenyeySolverReport`] to a Python tuple.
pub const fn report_to_tuple(r: HenyeySolverReport) -> SolverReportTuple {
    (
        r.converged,
        r.iterations,
        r.residual_norm,
        r.max_residual,
        r.correction_norm,
        r.max_correction,
    )
}

/// Converts [`EvolveStepReport`] to a Python tuple.
pub const fn evolve_to_tuple(r: EvolveStepReport) -> EvolveStepTuple {
    (
        r.model_number,
        r.star_age,
        r.dt,
        r.dt_next,
        r.iterations,
        r.retries,
        r.num_splits,
        r.num_merges,
        r.varcontrol,
        r.converged,
    )
}

/// Builds top and bottom [`OvershootConfig`] entries when `f > 0`.
pub fn build_overshoot_configs(
    f: f64,
    f0: f64,
    scheme: &str,
) -> PyResult<Vec<OvershootConfig>> {
    if !f.is_finite() || !f0.is_finite() {
        return Err(PyValueError::new_err(
            "overshoot_f and overshoot_f0 must be finite",
        ));
    }
    if f <= 0.0 {
        return Ok(Vec::new());
    }
    let s = if scheme.eq_ignore_ascii_case("step") {
        OvershootScheme::Step
    } else if scheme.eq_ignore_ascii_case("exponential") {
        OvershootScheme::Exponential
    } else {
        return Err(PyValueError::new_err(format!(
            "unknown overshoot scheme {scheme:?}; expected 'exponential' or 'step'"
        )));
    };
    let d = OvershootConfig {
        scheme: s,
        f,
        f0,
        ..OvershootConfig::default()
    };
    Ok(vec![
        OvershootConfig {
            top_conv_bdy: true,
            ..d
        },
        OvershootConfig {
            top_conv_bdy: false,
            ..d
        },
    ])
}

/// Parses a wind prescription string into [`WindScheme`].
pub fn parse_wind_scheme(scheme: &str) -> PyResult<WindScheme> {
    WindScheme::parse_name(scheme).ok_or_else(|| {
        PyValueError::new_err(format!("unknown wind scheme: {scheme}"))
    })
}

impl PyStarModel {
    /// Helper for `PyStarModel::from_zams`.
    pub(crate) fn build_zams(
        initial_mass: f64,
        initial_z: f64,
        initial_y: f64,
        eval_hydro: bool,
    ) -> PyResult<Self> {
        let c = StarControls {
            initial_mass,
            initial_z,
            initial_y,
            zbase: initial_z,
            ..StarControls::default()
        };
        let mut inner = load_zams_model(c, StarJobControls::default())
            .map_err(to_py_err)?;
        // Run `model_builder`'s `finish_load_model` sequence once
        // (`star/private/init.f90:821, 1008-1017, 1042-1046`,
        // `star/private/read_model.f90:69-205`) rather than embedding it in
        // `load_zams_model`, so the job path does not run `set_vars` twice.
        if eval_hydro {
            finish_load_model_standalone(&mut inner).map_err(to_py_err)?;
        }
        Ok(Self { inner })
    }

    /// Helper for `PyStarModel::from_pre_ms`.
    pub(crate) fn build_pre_ms(
        initial_mass: f64,
        initial_z: f64,
        initial_y: f64,
        t_c: f64,
        d_log10_p: f64,
        eval_hydro: bool,
    ) -> PyResult<Self> {
        let c = StarControls {
            initial_mass,
            initial_z,
            initial_y,
            zbase: initial_z,
            ..StarControls::default()
        };
        let j = StarJobControls {
            create_pre_ms_model: true,
            pre_ms_t_c: t_c,
            pre_ms_d_log10_p: d_log10_p,
            ..StarJobControls::default()
        };
        let mut inner = build_pre_ms_model(c, j).map_err(to_py_err)?;
        // Run `model_builder`'s `finish_load_model` sequence once
        // (`star/private/init.f90:1001, 1042-1046`,
        // `star/private/read_model.f90:69-205`) rather than in
        // `build_pre_ms_model`, matching `job_init`.
        if eval_hydro {
            finish_load_model_standalone(&mut inner).map_err(to_py_err)?;
        }
        Ok(Self { inner })
    }

    /// Helper for `PyStarModel::set_primary_state`.
    pub(crate) fn do_set_primary_state(
        &mut self,
        lnd: PyReadonlyArray1<'_, f64>,
        ln_t: PyReadonlyArray1<'_, f64>,
        ln_r: PyReadonlyArray1<'_, f64>,
        lum: PyReadonlyArray1<'_, f64>,
        dq: PyReadonlyArray1<'_, f64>,
        xa: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        let (lnd_s, lnt_s, lnr_s, lum_s, dq_s, xa_s) = (
            lnd.as_slice()?,
            ln_t.as_slice()?,
            ln_r.as_slice()?,
            lum.as_slice()?,
            dq.as_slice()?,
            xa.as_slice()?,
        );
        let (nz, sp) = (lnd_s.len(), self.inner.species);
        if nz < 2 {
            return Err(PyValueError::new_err(format!(
                "set_primary_state requires nz >= 2, got {nz}"
            )));
        }
        if lnt_s.len() != nz
            || lnr_s.len() != nz
            || lum_s.len() != nz
            || dq_s.len() != nz
            || xa_s.len() != nz * sp
        {
            return Err(PyValueError::new_err(
                "mismatched array lengths in set_primary_state",
            ));
        }
        if nz != self.inner.nz {
            self.inner.resize_zones(nz);
            // A zone-count change replaces the previous mesh's cells, so mark
            // `set_basic_vars` start latches unset
            // (`star/private/star_utils.f90:1568-1582`,
            // `star/private/hydro_vars.f90:720-744`) rather than retaining
            // truncated outer-zone values across a resample.
            self.inner.aux.rho_start.fill(-1.0e99);
            self.inner.aux.r_start.fill(-1.0e99);
            self.inner.aux.rmid_start.fill(-1.0e99);
            self.inner.aux.csound_start.fill(-1.0e99);
        }
        self.inner.lnd.copy_from_slice(lnd_s);
        self.inner.ln_t.copy_from_slice(lnt_s);
        self.inner.ln_r.copy_from_slice(lnr_s);
        self.inner.lum.copy_from_slice(lum_s);
        self.inner.dq.copy_from_slice(dq_s);
        self.inner.xa.copy_from_slice(xa_s);
        self.inner.sync_mesh_and_pack().map_err(to_py_err)
    }

    /// Helper for `PyStarModel::eval_equations`.
    pub(crate) fn do_eval_equations<'py>(
        &mut self,
        py: Python<'py>,
        include_chem: bool,
    ) -> PyResult<HenyeyEquationsPyTuple<'py>> {
        let inner = &mut self.inner;
        let sys = py
            .detach(|| eval_henyey_equations(inner, include_chem))
            .map_err(to_py_err)?;
        let (nz, nv) = (sys.nz, sys.nvar);
        Ok((
            PyArray1::from_vec(py, sys.equ).reshape([nz, nv])?,
            PyArray1::from_vec(py, sys.lblk).reshape([nz, nv, nv])?,
            PyArray1::from_vec(py, sys.dblk).reshape([nz, nv, nv])?,
            PyArray1::from_vec(py, sys.ublk).reshape([nz, nv, nv])?,
            PyArray1::from_vec(py, sys.x_scale).reshape([nz, nv])?,
        ))
    }

    /// Helper for `PyStarModel::update_mixing`.
    pub(crate) fn do_update_mixing(
        &mut self,
        dt: f64,
        overshoot_f: f64,
        overshoot_f0: f64,
        scheme: &str,
    ) -> PyResult<usize> {
        clean_mixing_glitches(&mut self.inner, 1.0, 0.1);
        let n_bdy =
            locate_convection_boundaries(&mut self.inner).map_err(to_py_err)?;
        let cfgs = build_overshoot_configs(overshoot_f, overshoot_f0, scheme)?;
        if !cfgs.is_empty() {
            apply_overshoot_configs(&mut self.inner, &cfgs)
                .map_err(to_py_err)?;
        }
        compute_convection_sigmas(&mut self.inner, dt, 1.0, 1.0e10)
            .map_err(to_py_err)?;
        Ok(n_bdy)
    }

    /// Helper for `PyStarModel::run_omega_mix`.
    pub(crate) fn do_run_omega_mix(
        &mut self,
        dt: f64,
        omega: PyReadonlyArray1<'_, f64>,
        nu_omega: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        if !self.inner.controls.rotation_flag {
            return Err(PyValueError::new_err(
                "run_omega_mix requires rotation_flag = true (upstream calls \
                 do_solve_omega_mix only with rotation enabled)",
            ));
        }
        let (w_s, nu_s) = (omega.as_slice()?, nu_omega.as_slice()?);
        let nz = self.inner.nz;
        if w_s.len() != nz || nu_s.len() != nz {
            return Err(PyValueError::new_err(
                "omega and nu_omega must have length nz",
            ));
        }
        self.inner.omega.copy_from_slice(w_s);
        // `j_rot` and Roche `i_rot` (`set1_i_rot`) are initialized via the
        // upstream rotation sequence before invoking `do_solve_omega_mix`
        // (`star/private/hydro_rotation.f90:382-397`, `:537-586`).
        use_xh_to_update_i_rot_and_j_rot(&mut self.inner);
        set_rotation_info(&mut self.inner, false);
        self.inner.aux.am_nu_omega.resize(nz, 0.0);
        self.inner.aux.am_nu_omega[..nz].copy_from_slice(nu_s);
        self.inner.aux.am_nu_j.resize(nz, 0.0);
        self.inner.aux.am_nu_j[..nz].fill(0.0);
        match do_solve_omega_mix(&mut self.inner, dt).map_err(to_py_err)? {
            OmegaMixOutcome::KeepGoing => Ok(()),
            OmegaMixOutcome::Retry(msg) | OmegaMixOutcome::Terminate(msg) => {
                Err(PyValueError::new_err(msg))
            }
        }
    }

    /// Helper for `PyStarModel::step_struct_burn_mix`.
    pub(crate) fn do_step_struct_burn_mix(
        &mut self,
        py: Python<'_>,
        dt: f64,
        op_split_burn: bool,
        use_bcyclic: bool,
        overshoot_f: f64,
        overshoot_f0: f64,
    ) -> PyResult<SolverReportTuple> {
        let cfgs =
            build_overshoot_configs(overshoot_f, overshoot_f0, "exponential")?;
        let inner = &mut self.inner;
        let rep = py
            .detach(|| {
                do_struct_burn_mix(inner, dt, op_split_burn, use_bcyclic, &cfgs)
            })
            .map_err(to_py_err)?;
        Ok(report_to_tuple(rep))
    }

    /// Helper for `PyStarModel::apply_wind_and_adjust_mass`.
    pub(crate) fn do_apply_wind(
        &mut self,
        scheme: &str,
        eta: f64,
        dt: f64,
    ) -> PyResult<f64> {
        let ws = parse_wind_scheme(scheme)?;
        if matches!(ws, WindScheme::None) {
            self.inner.mstar_dot = 0.0;
            return Ok(0.0);
        }
        if self.inner.photosphere.is_none()
            || self.inner.aux.step_hist.prev_ledd.is_none()
            || self.inner.aux.step_hist.starting_t_center.is_none()
        {
            set_start_of_step_info(
                &mut self.inner,
                StartOfStepCall::BeforeDoMesh,
            )
            .map_err(to_py_err)?;
        }
        let saved_controls = (*self.inner.controls).clone();
        self.inner
            .override_controls_with(
                "spyres_py:isolated_wind",
                "isolated wind helper evaluation",
                |c| {
                    configure_isolated_wind_controls(c, ws, eta);
                },
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut extras = DefaultStarExtras;
        let res = set_mdot(&mut self.inner, &mut extras);
        self.inner
            .override_controls_with(
                "spyres_py:isolated_wind",
                "restore controls after isolated wind evaluation",
                |c| {
                    *c = saved_controls;
                },
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mdot = res.map_err(to_py_err)?;
        if dt > 0.0 && mdot != 0.0 {
            do_adjust_mass(&mut self.inner, mdot * dt, None, 0.99, 0.95)
                .map_err(to_py_err)?;
        }
        Ok(mdot)
    }

    /// Helper for `PyStarModel::adjust_mass`.
    pub(crate) fn do_adjust_mass_py(
        &mut self,
        delta_m: f64,
        q_k_a: f64,
        q_k_b: f64,
    ) -> PyResult<()> {
        do_adjust_mass(&mut self.inner, delta_m, None, q_k_a, q_k_b)
            .map_err(to_py_err)
    }

    /// Helper for `PyStarModel::evolve_step`.
    pub(crate) fn do_evolve_step(
        &mut self,
        py: Python<'_>,
        do_remesh: bool,
        op_split_burn: bool,
        use_bcyclic: bool,
    ) -> PyResult<EvolveStepTuple> {
        let inner = &mut self.inner;
        let r = py
            .detach(|| {
                star_evolve_step(inner, do_remesh, op_split_burn, use_bcyclic)
            })
            .map_err(to_py_err)?;
        Ok(evolve_to_tuple(r))
    }

    /// Helper for `PyStarModel::evolve`.
    pub(crate) fn do_evolve(
        &mut self,
        py: Python<'_>,
        max_steps: usize,
        do_remesh: bool,
        op_split_burn: bool,
        use_bcyclic: bool,
        max_age: Option<f64>,
    ) -> PyResult<Vec<EvolveStepTuple>> {
        let inner = &mut self.inner;
        if let Some(lim) = max_age {
            inner
                .override_controls_with(
                    "spyres_py:evolve",
                    "max_age argument",
                    |c| {
                        c.max_age = lim;
                    },
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        let reps = py
            .detach(|| {
                star_evolve(
                    inner,
                    max_steps,
                    do_remesh,
                    op_split_burn,
                    use_bcyclic,
                )
            })
            .map_err(to_py_err)?;
        Ok(reps.into_iter().map(evolve_to_tuple).collect())
    }

    /// Helper for `PyStarModel::history_tuple`.
    pub(crate) fn do_history_tuple(&self) -> PyResult<HistoryTuple> {
        let h = extract_history_row(&self.inner).map_err(to_py_err)?;
        Ok((
            (
                h.model_number,
                h.num_zones,
                h.num_retries,
                h.total_num_solver_iterations,
            ),
            [
                h.star_age,
                h.star_mass,
                h.log_dt,
                h.log_lh,
                h.log_l,
                h.log_teff,
                h.log_r,
                h.log_g,
                h.log_center_t,
                h.log_center_rho,
                h.center_h1,
                h.center_he4,
                h.he_core_mass,
            ],
        ))
    }
}

fn configure_isolated_wind_controls(
    c: &mut StarControls,
    ws: WindScheme,
    eta: f64,
) {
    let scheme_name = match ws {
        WindScheme::None => "",
        WindScheme::Other => "other",
        WindScheme::Reimers => "Reimers",
        WindScheme::Blocker => "Blocker",
        WindScheme::Vink => "Vink",
        WindScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        WindScheme::DeJager => "de Jager",
        WindScheme::VanLoon => "van Loon",
        WindScheme::Bjorklund => "Bjorklund",
        WindScheme::Dutch => "Dutch",
    };
    c.cool_wind_rgb_scheme = String::from(scheme_name);
    c.cool_wind_agb_scheme = String::from(scheme_name);
    c.mix_wind.hot_wind_scheme = String::from(scheme_name);
    c.mix_wind.dutch_wind_lowt_scheme = String::from("de Jager");
    c.reimers_scaling_factor =
        if ws == WindScheme::Reimers { eta } else { 0.0 };
    c.blocker_scaling_factor =
        if ws == WindScheme::Blocker { eta } else { 0.0 };
    c.vink_scaling_factor = if ws == WindScheme::Vink { eta } else { 0.0 };
    c.dutch_scaling_factor = if ws == WindScheme::Dutch { eta } else { 0.0 };
    c.mix_wind.nieuwenhuijzen_scaling_factor =
        if ws == WindScheme::Nieuwenhuijzen { eta } else { 0.0 };
    c.mix_wind.de_jager_scaling_factor =
        if ws == WindScheme::DeJager { eta } else { 0.0 };
    c.mix_wind.van_loon_scaling_factor =
        if ws == WindScheme::VanLoon { eta } else { 0.0 };
    c.mix_wind.bjorklund_scaling_factor =
        if ws == WindScheme::Bjorklund { eta } else { 0.0 };
    c.mass_change = 0.0;
    c.super_eddington_scaling_factor = 0.0;
    c.mix_wind.rlo_scaling_factor = 0.0;
    c.mix_wind.rlo_wind_base_mdot = 0.0;
    c.mix_wind.mass_change_full_on_dt = 0.0;
    c.mix_wind.mass_change_full_off_dt = 0.0;
    c.mix_wind.no_wind_if_no_rotation = false;
    c.mix_wind.min_wind = 0.0;
    c.mix_wind.max_wind = 0.0;
    c.mix_wind.wind_h_envelope_limit = 0.0;
    c.mix_wind.wind_h_he_envelope_limit = 0.0;
    c.mix_wind.wind_he_layer_limit = 0.0;
    c.mix_wind.max_t_center_for_any_mass_loss = 1.0e99;
    c.mix_wind.max_t_center_for_full_mass_loss = 1.0e99;
    c.mix_wind.mdot_omega_power = 0.0;
    c.use_other_wind = false;
    c.use_other_adjust_mdot = false;
}
