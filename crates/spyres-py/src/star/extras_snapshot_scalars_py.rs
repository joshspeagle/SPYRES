// SPDX-License-Identifier: GPL-3.0-or-later
//! Read-only scalar `star_info` snapshot builders (`PreLoadStarState`,
//! controls, center/surface/photosphere scalars, report items, and profile
//! cadence evaluation) for test-side extras (`#148`).

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use spyres_const::{LN10, SECYER};
use spyres_star::io::report::surface_avg_x_slot;
use spyres_star::{
    cached_photosphere_info, center_avg_x_by_name, center_value,
    compute_core_masses, eval_conv_and_mx_summary,
    eval_core_infall_and_rebound_cms, safe_log10, AtmTTauOpacity,
    AtmTTauRelation, StarControls, StarModel,
};

use crate::star::star_helpers_py::to_py_err;

pub(crate) fn set_user_controls(
    d: &Bound<'_, PyDict>,
    controls: &StarControls,
) -> PyResult<()> {
    let py = d.py();
    d.set_item("x_ctrl", PyList::new(py, &controls.x_ctrl)?)?;
    d.set_item("x_integer_ctrl", PyList::new(py, &controls.x_integer_ctrl)?)?;
    d.set_item("x_logical_ctrl", PyList::new(py, &controls.x_logical_ctrl)?)?;
    d.set_item(
        "x_character_ctrl",
        PyList::new(py, &controls.x_character_ctrl)?,
    )?;
    Ok(())
}

/// Surface-cell mass fraction `s% xa(net_iso(i<iso>), 1)`, or `None` when the
/// isotope is not in the net or the model has no cells. Callers leave the
/// snapshot key out in that case so a hook that reads it raises instead of
/// seeing a substituted value.
pub(crate) fn surface_iso_frac(
    model: &StarModel,
    iso_name: &str,
) -> Option<f64> {
    if model.nz == 0 {
        return None;
    }
    model
        .iso_names
        .iter()
        .position(|name| name.eq_ignore_ascii_case(iso_name))
        .and_then(|j| model.cell_xa(0).get(j).copied())
}

/// 0-based indices into `eps_nuc_categories` matching
/// `spyres_chem::CATEGORY_NAME` (`ipp`, `cno`, `tri_alpha`, and `c12_c12`).
pub(super) const CATEGORY_PP: usize = 0;
pub(super) const CATEGORY_CNO: usize = 1;
pub(super) const CATEGORY_3ALF: usize = 2;
const CATEGORY_ICC: usize = 16;

/// Signed $\log_{10}$ matching `star/private/profile_getval.f90:475-477`
/// (`p_net_nuclear_energy`) and `spyres_star::io::profile::signed_log`.
#[inline]
pub(super) fn signed_log(val: f64) -> f64 {
    let sgn = if val.is_sign_negative() { -1.0 } else { 1.0 };
    sgn * spyres_math::log10(val.abs().max(1.0))
}

/// Canonical upstream MESA string for [`AtmTTauRelation`].
const fn atm_t_tau_relation_name(rel: AtmTTauRelation) -> &'static str {
    match rel {
        AtmTTauRelation::Eddington => "Eddington",
        AtmTTauRelation::SolarHopf => "solar_Hopf",
        AtmTTauRelation::KrishnaSwamy => "Krishna_Swamy",
        AtmTTauRelation::TrampedachSolar => "Trampedach_solar",
    }
}

/// Parses an upstream MESA `atm_T_tau_relation` string, raising `ValueError`
/// on unrecognized names (`inlist_populate.rs:504-511`).
pub(super) fn parse_atm_t_tau_relation(raw: &str) -> PyResult<AtmTTauRelation> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "eddington" => Ok(AtmTTauRelation::Eddington),
        "solar_hopf" => Ok(AtmTTauRelation::SolarHopf),
        "krishna_swamy" => Ok(AtmTTauRelation::KrishnaSwamy),
        "trampedach_solar" => Ok(AtmTTauRelation::TrampedachSolar),
        other => Err(PyValueError::new_err(format!(
            "unrecognized atm_t_tau_relation '{other}'"
        ))),
    }
}

/// Canonical upstream MESA string for [`AtmTTauOpacity`].
const fn atm_t_tau_opacity_name(op: AtmTTauOpacity) -> &'static str {
    match op {
        AtmTTauOpacity::Fixed => "fixed",
        AtmTTauOpacity::Iterated => "iterated",
        AtmTTauOpacity::Varying => "varying",
    }
}

/// Parses an upstream MESA `atm_T_tau_opacity` string, raising `ValueError`
/// on unrecognized names.
pub(super) fn parse_atm_t_tau_opacity(raw: &str) -> PyResult<AtmTTauOpacity> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fixed" => Ok(AtmTTauOpacity::Fixed),
        "iterated" => Ok(AtmTTauOpacity::Iterated),
        "varying" => Ok(AtmTTauOpacity::Varying),
        other => Err(PyValueError::new_err(format!(
            "unrecognized atm_t_tau_opacity '{other}'"
        ))),
    }
}

/// The `extras_controls` state: the case directory, the controls and the
/// `x_*` user controls. Upstream calls `extras_controls` before the model is
/// loaded (`star/job/run_star_support.f90:430-459`).
pub(super) fn build_pre_load_snapshot<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("case_dir", case_dir)?;
    set_star_control_scalars(&d, model)?;
    set_user_controls(&d, &model.controls)?;
    Ok(d)
}

/// Read-only state handed to `extras_controls`. Upstream runs
/// `extras_controls` after `star_setup` has read the controls and before
/// `do_load1_star` loads the model (`star/job/run_star_support.f90:430-459`),
/// so no loaded model state exists yet. SPYRES exposes the controls only
/// and raises `KeyError` for any other key, instead of returning the
/// allocation-time defaults upstream's `star_info` would hold.
#[pyclass(module = "spyres._rust")]
pub struct PreLoadStarState {
    pub(super) d: Py<PyDict>,
}

#[pymethods]
impl PreLoadStarState {
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match self.d.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "'{key}' is not set when extras_controls runs: upstream calls \
                 extras_controls before the model is loaded \
                 (star/job/run_star_support.f90:430-459)"
            ))),
        }
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.d.bind(py).contains(key)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match self.d.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    fn keys(&self, py: Python<'_>) -> Py<PyList> {
        self.d.bind(py).keys().unbind()
    }
}

/// The `s% add_center_point_to_pulse_data` and
/// `s% add_atmosphere_to_pulse_data` controls that extras pass to
/// `star_export_pulse_data` (`star/private/pulse.f90:43-86`).
fn set_pulse_data_controls(
    d: &Bound<'_, PyDict>,
    c: &StarControls,
) -> PyResult<()> {
    d.set_item(
        "add_center_point_to_pulse_data",
        c.add_center_point_to_pulse_data,
    )?;
    d.set_item(
        "add_atmosphere_to_pulse_data",
        c.add_atmosphere_to_pulse_data,
    )
}

pub(super) fn set_star_control_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let c = &model.controls;
    d.set_item("rsp_flag", c.rsp_flag)?;
    d.set_item("u_flag", c.u_flag)?;
    d.set_item("v_flag", c.v_flag)?;
    d.set_item("drag_coefficient", c.drag_coefficient)?;
    d.set_item("min_q_for_drag", c.min_q_for_drag)?;
    d.set_item("rotation_flag", c.rotation_flag)?;
    d.set_item(
        "create_pre_main_sequence_model",
        model.job.create_pre_ms_model,
    )?;
    d.set_item(
        "atm_t_tau_relation",
        atm_t_tau_relation_name(c.atm_t_tau_relation),
    )?;
    d.set_item(
        "atm_t_tau_opacity",
        atm_t_tau_opacity_name(c.atm_t_tau_opacity),
    )?;
    set_pulse_data_controls(d, c)?;
    d.set_item("log_l_upper_limit", c.log_l_upper_limit.unwrap_or(1.0e99))?;
    d.set_item("teff_lower_limit", c.teff_lower_limit.unwrap_or(-1.0e99))?;
    d.set_item("max_age", c.max_age)?;
    d.set_item("max_years_for_timestep", c.max_years_for_timestep)?;
    d.set_item(
        "reduction_factor_for_max_timestep",
        c.ts_stop.reduction_factor_for_max_timestep,
    )?;
    d.set_item("mixing_length_alpha", c.mixing_length_alpha)?;
    d.set_item("accretion_h1", c.accretion_h1)?;
    d.set_item("reimers_scaling_factor", c.reimers_scaling_factor)?;
    d.set_item("blocker_scaling_factor", c.blocker_scaling_factor)?;
    d.set_item("do_element_diffusion", c.do_element_diffusion)?;
    d.set_item("op_mono_data_path", c.op_mono.op_mono_data_path.trim_end())?;
    d.set_item("mass_change", c.mass_change)?;
    d.set_item("initial_mass", c.initial_mass)?;
    d.set_item("max_timestep", c.ts_stop.max_timestep)?;
    d.set_item("time_delta_coeff", c.ts_stop.time_delta_coeff)?;
    d.set_item(
        "delta_lgrho_cntr_hard_limit",
        c.ts_stop.delta_lgrho_cntr_hard_limit,
    )?;
    d.set_item(
        "dt_div_min_dr_div_cs_limit",
        c.ts_stop.dt_div_min_dr_div_cs_limit,
    )?;
    d.set_item("fe_core_infall_limit", c.fe_core_infall_limit)?;
    d.set_item(
        "use_other_timestep_limit",
        c.ts_stop.use_other_timestep_limit,
    )?;
    d.set_item("use_other_eval_fp_ft", false)?;
    d.set_item("center_avg_value_dq", c.output.center_avg_value_dq)?;
    d.set_item(
        "he_core_boundary_h1_fraction",
        c.ts_stop.he_core_boundary_h1_fraction,
    )?;
    d.set_item("zbase", c.zbase)?;
    d.set_item("use_other_cgrav", c.use_other_cgrav)?;
    d.set_item("use_other_alpha_mlt", c.use_other_alpha_mlt)?;
    d.set_item("use_other_opacity_factor", c.use_other_opacity_factor)?;
    d.set_item(
        "use_other_before_struct_burn_mix",
        c.use_other_before_struct_burn_mix,
    )?;
    d.set_item("use_other_wind", c.use_other_wind)?;
    d.set_item("use_other_adjust_mdot", c.use_other_adjust_mdot)?;
    d.set_item(
        "use_accreted_material_j",
        c.mix_wind.use_accreted_material_j,
    )?;
    d.set_item("accreted_material_j", c.mix_wind.accreted_material_j)?;
    d.set_item("use_other_torque", c.use_other_torque)?;
    d.set_item("use_other_torque_implicit", c.use_other_torque_implicit)?;
    d.set_item("use_other_energy", c.use_other_energy)?;
    d.set_item("use_other_kap", c.use_other_kap)?;
    d.set_item("use_other_screening", c.use_other_screening)?;
    d.set_item("use_other_rate_get", c.use_other_rate_get)?;
    d.set_item("use_other_pressure", c.use_other_pressure)?;
    d.set_item("use_other_surface_pt", c.use_other_surface_pt)?;
    d.set_item(
        "use_other_overshooting_scheme",
        c.use_other_overshooting_scheme,
    )?;
    d.set_item(
        "use_other_mesh_functions",
        c.mix_wind.use_other_mesh_functions,
    )?;
    d.set_item(
        "use_other_mesh_delta_coeff_factor",
        c.mix_wind.use_other_mesh_delta_coeff_factor,
    )?;
    // Upstream `controls.defaults` sets `use_other_remove_surface = .false.`,
    // and `StarControls` does not yet wire `other_remove_surface` (`#153`).
    d.set_item("use_other_remove_surface", false)?;
    d.set_item("min_d_mix", c.min_d_mix)?;
    d.set_item("overshoot_d_min", c.mix_wind.overshoot_d_min)?;
    set_star_overshoot_control_scalars(d, model)
}

pub(super) fn set_star_overshoot_control_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let py = d.py();
    let sets = &model.controls.mix_wind.overshoot_sets;
    d.set_item("overshoot_f", PyList::new(py, sets.iter().map(|s| s.f))?)?;
    d.set_item("overshoot_f0", PyList::new(py, sets.iter().map(|s| s.f0))?)?;
    d.set_item("overshoot_d0", PyList::new(py, sets.iter().map(|s| s.d0))?)?;
    d.set_item(
        "overshoot_delta0",
        PyList::new(py, sets.iter().map(|s| s.delta0))?,
    )?;
    d.set_item(
        "overshoot_mass_full_on",
        PyList::new(py, sets.iter().map(|s| s.mass_full_on))?,
    )?;
    d.set_item(
        "overshoot_mass_full_off",
        PyList::new(py, sets.iter().map(|s| s.mass_full_off))?,
    )?;
    Ok(())
}

/// `s% total_angular_momentum_old`: the value `new_generation` stored
/// (`star/private/evolve_support.f90:93`), which is on the mesh before
/// `do_mesh` (`star/private/evolve.f90:1773, 1884`). Before the first
/// `new_generation` it is rebuilt from the `*_old` arrays.
#[allow(clippy::manual_midpoint)]
pub(super) fn eval_total_angular_momentum_old(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag {
        return 0.0;
    }
    if let Some(j_old) = model.aux.step_hist.total_angular_momentum_old {
        return j_old;
    }
    let nz_old = model.dq_old.len();
    let xmstar_old = if model.xmstar_old > 0.0 {
        model.xmstar_old
    } else {
        (model.mstar_old - model.m_center_old).max(0.0)
    };
    if nz_old == 0 || xmstar_old == 0.0 || model.aux.j_rot_old.len() < nz_old {
        return 0.0;
    }
    let is_rsp = model.controls.rsp_flag || model.controls.rsp2_flag;
    (0..nz_old)
        .map(|k| {
            let dm_k = model.dq_old[k] * xmstar_old;
            let dm_bar_k = if k == 0 {
                0.5 * dm_k
            } else if k + 1 == nz_old && !is_rsp {
                let half_prev = 0.5 * (model.dq_old[nz_old - 2] * xmstar_old);
                half_prev + dm_k
            } else {
                let dm_prev = model.dq_old[k - 1] * xmstar_old;
                0.5 * (dm_prev + dm_k)
            };
            dm_bar_k * model.aux.j_rot_old[k]
        })
        .sum()
}

pub(super) fn set_star_center_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    for (key, iso) in [
        ("center_h1", "h1"),
        ("center_he4", "he4"),
        ("center_c12", "c12"),
    ] {
        d.set_item(key, center_avg_x_by_name(model, iso).map_err(to_py_err)?)?;
    }
    Ok(())
}

pub(super) fn set_star_report_scalars(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    set_star_report_scalars_with_options(py, d, model, false)
}

pub(super) fn set_star_report_scalars_with_options(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
    allow_empty_phot: bool,
) -> PyResult<()> {
    let nz = model.nz;
    let cores = compute_core_masses(model);
    let (fe_core_infall, _, _) =
        eval_core_infall_and_rebound_cms(model, &cores);
    let powers =
        spyres_star::state::core_boundaries::compute_power_categories(model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    // During `finish_load_model`'s initial `set_vars` (`doing_finish_load_model`),
    // `do_report` -> `set_phot_info` (`read_model.f90:198`) has not run yet, so
    // `set_vars` hooks (`other_cgrav`, `other_alpha_mlt`) omit `l_phot` and
    // `photosphere_r` (`KeyError` if accessed). During `other_photo_read`
    // (`read_star_photo`, `photo_in.f90:282-290`), `finish_restart` has
    // likewise not run `set_phot_info` yet (`allow_empty_phot`); everywhere else
    // `PyValueError` propagates unconditionally if the cache is empty.
    let phot = if model.aux.doing_finish_load_model {
        None
    } else {
        match cached_photosphere_info(model) {
            Ok(info) => Some(info),
            Err(_) if allow_empty_phot && model.photosphere.is_none() => None,
            Err(e) => return Err(PyValueError::new_err(e.to_string())),
        }
    };
    let mix = eval_conv_and_mx_summary(model);
    let surf_rot = model.aux.surf_avg_rot;

    set_star_center_scalars(d, model)?;
    d.set_item("he_core_mass", cores.he_core_mass)?;
    d.set_item("co_core_mass", cores.co_core_mass)?;
    d.set_item("one_core_mass", cores.one_core_mass)?;
    d.set_item("fe_core_mass", cores.fe_core_mass)?;
    d.set_item("fe_core_infall", fe_core_infall)?;
    d.set_item("he_core_omega", cores.he_bdy.omega)?;
    d.set_item("power_nuc_burn", powers.power_nuc_burn)?;
    d.set_item("power_h_burn", powers.power_h_burn)?;
    d.set_item("power_he_burn", powers.power_he_burn)?;
    d.set_item("power_z_burn", powers.power_z_burn)?;
    d.set_item("power_photo", powers.power_photo)?;
    d.set_item("power_neutrinos", powers.power_neutrinos)?;
    d.set_item("l_by_category_icc", powers.l_by_category_lsun[CATEGORY_ICC])?;
    d.set_item(
        "l_by_category",
        PyArray1::from_slice(py, &powers.l_by_category_lsun),
    )?;
    if let Some(phot) = phot {
        d.set_item("l_phot", phot.l_lsun)?;
        d.set_item("photosphere_r", phot.r_rsun)?;
    }
    d.set_item("mass_conv_core", mix.mass_conv_core)?;
    d.set_item("conv_mx1_top", mix.conv_mx_q[0])?;
    d.set_item("conv_mx1_bot", mix.conv_mx_q[1])?;
    d.set_item("w_div_w_crit_avg_surf", surf_rot.w_div_w_crit)?;
    d.set_item("omega_avg_surf", surf_rot.omega)?;
    d.set_item("v_rot_avg_surf", surf_rot.v_rot_cm_s)?;
    for (key, arr, div_ln10) in [
        ("log_center_temperature", &model.ln_t[..], true),
        ("log_center_density", &model.lnd[..], true),
        ("center_omega", &model.omega[..], false),
    ] {
        let v = center_value(model, arr).map_err(to_py_err)?;
        d.set_item(key, if div_ln10 { v / LN10 } else { v })?;
    }
    d.set_item("log_dt", safe_log10(model.dt / SECYER))?;
    d.set_item("log_l", safe_log10(model.surface_l_lsun()))?;
    d.set_item("log_teff", safe_log10(model.teff))?;
    d.set_item("log_r", safe_log10(model.surface_r_rsun()))?;

    let total_j: f64 = if model.controls.rotation_flag {
        model
            .dm_bar
            .iter()
            .take(nz)
            .zip(model.j_rot.iter().take(nz))
            .map(|(&dm, &j)| dm * j)
            .sum()
    } else {
        0.0
    };
    d.set_item("total_angular_momentum", total_j)?;
    d.set_item(
        "total_angular_momentum_old",
        eval_total_angular_momentum_old(model),
    )?;

    set_star_isotope_report_scalars(py, d, model)
}

pub(super) fn set_star_isotope_report_scalars(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let net_iso = PyDict::new(py);
    let mut has_h1 = false;
    let mut has_he3 = false;
    let mut has_he4 = false;
    for (j, name) in model.iso_names.iter().enumerate() {
        let iso_lower = name.to_ascii_lowercase();
        let slot_1based = j + 1;
        match iso_lower.as_str() {
            "h1" => has_h1 = true,
            "he3" => has_he3 = true,
            "he4" => has_he4 = true,
            _ => {}
        }
        net_iso.set_item(&iso_lower, slot_1based)?;
        d.set_item(format!("net_iso_{iso_lower}"), slot_1based)?;
        if nz > 0 {
            d.set_item(
                format!("surface_{iso_lower}"),
                surface_avg_x_slot(model, Some(j)),
            )?;
        }
    }
    if nz > 0 {
        // Upstream `get_star_report_data` sets `surface_h1`, `surface_he3`,
        // and `surface_he4` unconditionally via `surface_avg_x` (returning
        // `0.0` when absent from net; `star/private/report.f90:260-264`).
        if !has_h1 {
            d.set_item("net_iso_h1", 0_usize)?;
            d.set_item("surface_h1", surface_avg_x_slot(model, None))?;
        }
        if !has_he3 {
            d.set_item("surface_he3", surface_avg_x_slot(model, None))?;
        }
        if !has_he4 {
            d.set_item("surface_he4", surface_avg_x_slot(model, None))?;
        }
    }
    d.set_item("net_iso", net_iso)?;
    Ok(())
}
/// Evaluates `need_to_save_profiles_now` matching upstream `do_one_check_model`
/// (`star/private/do_one_utils.f90:1524-1535`), which clears at `finish_step`
/// (`star/private/evolve.f90:2318-2366`) after `extras_finish_step`
/// (`star/job/run_star_support.f90:733-744`).
pub(super) fn eval_need_to_save_profiles_now(
    model: &StarModel,
    in_post_solve_checks: bool,
) -> bool {
    if !in_post_solve_checks || !model.controls.output.write_profiles_flag {
        return false;
    }
    let o = &model.controls.output;
    let mnum = model.model_number;
    let is_terminating = model.aux.step_hist.termination_code.is_some();
    let is_first_step = model.doing_first_model_of_run;
    let match_prof_model =
        o.profile_model >= 0 && (mnum as isize) == o.profile_model;
    is_terminating
        || match_prof_model
        || (o.profile_interval > 0
            && (is_first_step || mnum.is_multiple_of(o.profile_interval)))
}

/// Registers `PreLoadStarState` on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreLoadStarState>()?;
    Ok(())
}
