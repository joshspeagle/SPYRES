// SPDX-License-Identifier: GPL-3.0-or-later
//! Python dictionary -> `StarModel` mutation bridge and
//! `star_apply_extras_updates` export (`#148`, `#231`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use spyres_star::controls::star_job::StarJobControls;
use spyres_star::controls::StarControls;
use spyres_star::StarModel;

use super::extras_snapshot_scalars_py::{
    parse_atm_t_tau_opacity, parse_atm_t_tau_relation,
};
use crate::star::star_py::PyStarModel;

fn copy_prefix_slice<T: Clone>(dst: &mut [T], src: &[T]) {
    let n = src.len().min(dst.len());
    dst[..n].clone_from_slice(&src[..n]);
}

fn apply_profile_extra_update(
    model: &mut StarModel,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let parse_slot = |k_obj: &Bound<'_, PyAny>, ctx: &str| -> PyResult<usize> {
        if k_obj.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "{ctx} slot key must be int, got bool"
            )));
        }
        k_obj.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{ctx} slot key must be a 1-based integer"
            ))
        })
    };
    match key {
        "profile_extra" => {
            let d = val.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err(
                    "profile_extra update must be a dict mapping 1-based slot int to sequence of floats",
                )
            })?;
            for (k_obj, v_obj) in d.iter() {
                let slot = parse_slot(&k_obj, "profile_extra")?;
                if v_obj.is_instance_of::<PyDict>() {
                    return Err(PyValueError::new_err(
                        "profile_extra slot values must be a sequence of finite floats",
                    ));
                }
                let mut vals = Vec::with_capacity(model.nz);
                for item in v_obj.try_iter()? {
                    let item = item?;
                    if item.is_instance_of::<PyBool>() {
                        return Err(PyValueError::new_err(
                            "profile_extra values must be finite floats, got bool",
                        ));
                    }
                    let f: f64 = item.extract()?;
                    if !f.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "profile_extra slot {slot} contains non-finite value {f}"
                        )));
                    }
                    vals.push(f);
                }
                model
                    .set_profile_extra(slot, vals)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
        }
        "profile_extra_name" => {
            let d = val.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err(
                    "profile_extra_name update must be a dict mapping 1-based slot int to str",
                )
            })?;
            for (k_obj, v_obj) in d.iter() {
                let slot = parse_slot(&k_obj, "profile_extra_name")?;
                let name: String = v_obj.extract()?;
                model
                    .set_profile_extra_name(slot, name)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_user_ctrl_update(
    model: &mut StarModel,
    controls: &mut StarControls,
    controls_dirty: &mut bool,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if apply_profile_extra_update(model, key, val)? {
        return Ok(true);
    }
    match key {
        "x_ctrl" => {
            let xs: Vec<f64> = val.extract()?;
            copy_prefix_slice(&mut controls.x_ctrl, &xs);
            *controls_dirty = true;
        }
        "x_integer_ctrl" => {
            let xs: Vec<i64> = val.extract()?;
            copy_prefix_slice(&mut controls.x_integer_ctrl, &xs);
            *controls_dirty = true;
        }
        "x_logical_ctrl" => {
            let xs: Vec<bool> = val.extract()?;
            copy_prefix_slice(&mut controls.x_logical_ctrl, &xs);
            *controls_dirty = true;
        }
        "x_character_ctrl" => {
            let xs: Vec<String> = val.extract()?;
            copy_prefix_slice(&mut controls.x_character_ctrl, &xs);
            *controls_dirty = true;
        }
        "ixtra" => {
            let xs: Vec<i32> = val.extract()?;
            copy_prefix_slice(&mut model.aux.step_hist.ixtra, &xs);
        }
        "xtra" => {
            let xs: Vec<f64> = val.extract()?;
            copy_prefix_slice(&mut model.aux.step_hist.xtra, &xs);
        }
        "lxtra" => {
            let xs: Vec<bool> = val.extract()?;
            copy_prefix_slice(&mut model.aux.step_hist.lxtra, &xs);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_overshoot_slot_0_update(
    controls: &mut StarControls,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let sub = val.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("overshoot_slot_0 update must be a dict")
    })?;
    let slot = &mut controls.mix_wind.overshoot_sets[0];
    for (sub_k, sub_v) in sub.iter() {
        let field_name: String = sub_k.extract()?;
        match field_name.as_str() {
            "scheme" => slot.scheme = sub_v.extract::<String>()?,
            "zone_type" => slot.zone_type = sub_v.extract::<String>()?,
            "zone_loc" => slot.zone_loc = sub_v.extract::<String>()?,
            "bdy_loc" => slot.bdy_loc = sub_v.extract::<String>()?,
            "f" => slot.f = sub_v.extract::<f64>()?,
            "f0" => slot.f0 = sub_v.extract::<f64>()?,
            "d0" => slot.d0 = sub_v.extract::<f64>()?,
            "delta0" => slot.delta0 = sub_v.extract::<f64>()?,
            bad => {
                return Err(PyValueError::new_err(format!(
                    "unsupported overshoot_slot_0 field '{bad}'"
                )));
            }
        }
    }
    Ok(())
}

fn apply_star_job_or_overshoot_update(
    model: &mut StarModel,
    controls: &mut StarControls,
    controls_dirty: &mut bool,
    job: &mut StarJobControls,
    job_dirty: &mut bool,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "dt" => model.dt = val.extract::<f64>()?,
        "timestep_hold" => {
            model.aux.step_hist.timestep_hold = val.extract::<i64>()?;
        }
        "max_years_for_timestep" => {
            controls.max_years_for_timestep = val.extract::<f64>()?;
            *controls_dirty = true;
        }
        "job_new_mass" => {
            job.new_mass = val.extract::<f64>()?;
            *job_dirty = true;
        }
        "job_relax_initial_mass" => {
            job.relax_initial_mass = val.extract::<bool>()?;
            *job_dirty = true;
        }
        "job_set_uniform_initial_composition" => {
            job.set_uniform_initial_composition = val.extract::<bool>()?;
            *job_dirty = true;
        }
        "job_initial_h1" => {
            job.initial_h1 = val.extract::<f64>()?;
            *job_dirty = true;
        }
        "job_initial_h2" => {
            job.initial_h2 = val.extract::<f64>()?;
            *job_dirty = true;
        }
        "job_initial_he3" => {
            job.initial_he3 = val.extract::<f64>()?;
            *job_dirty = true;
        }
        "job_initial_he4" => {
            job.initial_he4 = val.extract::<f64>()?;
            *job_dirty = true;
        }
        "overshoot_slot_0" => {
            apply_overshoot_slot_0_update(controls, val)?;
            *controls_dirty = true;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn apply_star_updates(
    model: &mut StarModel,
    updates: &Bound<'_, PyDict>,
    actor: &str,
) -> PyResult<()> {
    let mut center_changed = false;
    let mut v_flag_changed = false;
    // Apply `v_flag` first so velocity layout updates match upstream
    // (`star_set_v_flag` before scalar edits in `extras_start_step`).
    if let Some(val) = updates.get_item("v_flag")? {
        let flag = val.extract::<bool>()?;
        if model.controls.v_flag != flag {
            model
                .set_v_flag(flag)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            v_flag_changed = true;
        }
    }
    let mut controls_next = (*model.controls).clone();
    let mut job_next = (*model.job).clone();
    let mut controls_dirty = false;
    let mut job_dirty = false;
    for (key_obj, val) in updates.iter() {
        let key: String = key_obj.extract()?;
        if apply_user_ctrl_update(
            model,
            &mut controls_next,
            &mut controls_dirty,
            &key,
            &val,
        )? || apply_star_job_or_overshoot_update(
            model,
            &mut controls_next,
            &mut controls_dirty,
            &mut job_next,
            &mut job_dirty,
            &key,
            &val,
        )? {
            continue;
        }
        match key.as_str() {
            "dt_next" => model.dt_next = val.extract::<f64>()?,
            "atm_t_tau_relation" => {
                let raw: String = val.extract()?;
                controls_next.atm_t_tau_relation =
                    parse_atm_t_tau_relation(&raw)?;
                controls_dirty = true;
            }
            "atm_t_tau_opacity" => {
                let raw: String = val.extract()?;
                controls_next.atm_t_tau_opacity =
                    parse_atm_t_tau_opacity(&raw)?;
                controls_dirty = true;
            }
            "use_other_timestep_limit" => {
                controls_next.ts_stop.use_other_timestep_limit =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_mesh_delta_coeff_factor" => {
                controls_next.mix_wind.use_other_mesh_delta_coeff_factor =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_mesh_functions" => {
                controls_next.mix_wind.use_other_mesh_functions =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_overshooting_scheme" => {
                controls_next.use_other_overshooting_scheme =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_kap" => {
                controls_next.use_other_kap = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_screening" => {
                controls_next.use_other_screening = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_rate_get" => {
                controls_next.use_other_rate_get = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_pressure" => {
                controls_next.use_other_pressure = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_surface_pt" => {
                controls_next.use_other_surface_pt = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_alpha_mlt" => {
                controls_next.use_other_alpha_mlt = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_opacity_factor" => {
                controls_next.use_other_opacity_factor =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_before_struct_burn_mix" => {
                controls_next.use_other_before_struct_burn_mix =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_other_wind" => {
                controls_next.use_other_wind = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_fixed_vsurf_outer_bc" => {
                controls_next.use_fixed_vsurf_outer_bc =
                    val.extract::<bool>()?;
                controls_dirty = true;
            }
            "use_momentum_outer_bc" => {
                controls_next.use_momentum_outer_bc = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "fixed_vsurf" => {
                controls_next.fixed_vsurf = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "profile_interval" => {
                controls_next.output.profile_interval = val.extract()?;
                controls_dirty = true;
            }
            "photo_interval" => {
                controls_next.output.photo_interval = val.extract()?;
                controls_dirty = true;
            }
            "max_center_cell_dq" => {
                controls_next.mix_wind.max_center_cell_dq =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_nuc_limit" => {
                controls_next.ts_stop.delta_lgl_nuc_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_nuc_hard_limit" => {
                controls_next.ts_stop.delta_lgl_nuc_hard_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_power_photo_limit" => {
                controls_next.ts_stop.delta_lgl_power_photo_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_power_photo_hard_limit" => {
                controls_next.ts_stop.delta_lgl_power_photo_hard_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgrho_cntr_hard_limit" => {
                controls_next.ts_stop.delta_lgrho_cntr_hard_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "cumulative_energy_error" => {
                model.aux.cumulative_energy_error = val.extract::<f64>()?;
            }
            "cumulative_extra_heating" => {
                model.aux.step_hist.cumulative_extra_heating =
                    val.extract::<f64>()?;
            }
            "was_in_implicit_wind_limit" => {
                model.aux.step_hist.was_in_implicit_wind_limit =
                    val.extract::<bool>()?;
            }
            "generations" => model.generations = val.extract()?,
            "xh_u" => apply_xh_u_update(model, &val)?,
            "reimers_scaling_factor" => {
                controls_next.reimers_scaling_factor = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "blocker_scaling_factor" => {
                controls_next.blocker_scaling_factor = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "do_element_diffusion" => {
                controls_next.do_element_diffusion = val.extract::<bool>()?;
                controls_dirty = true;
            }
            "mass_change" => {
                controls_next.mass_change = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "mixing_length_alpha" => {
                controls_next.mixing_length_alpha = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "alpha_mlt" => {
                apply_alpha_mlt_py_value(model, &val, "alpha_mlt", false)?;
            }
            "tau_factor" => {
                controls_next.tau_factor = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "max_timestep" => {
                controls_next.ts_stop.max_timestep = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_limit" => {
                controls_next.ts_stop.delta_lgl_limit = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "delta_lgl_hard_limit" => {
                controls_next.ts_stop.delta_lgl_hard_limit =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "v_center" => model.v_center = val.extract::<f64>()?,
            // `s% xa(1:species,1:nz)` rewritten by a `run_star_extras`
            // routine (`ccsn_IIp`'s `set_nico_mass` and
            // `smooth_xa_by_boxcar_mass`); `do_boxcar_mixing` sets
            // `need_to_setvars` (`star/private/star_utils.f90:2025`).
            // Upstream's `set_nico_mass` alone does not; setting it here for
            // both is harmless, as `do_step_part1` sets it at the start of
            // every step anyway (`star/private/evolve.f90:319`).
            "xa" => {
                let rows: Vec<Vec<f64>> = val.extract()?;
                let (nz, ns) = (model.nz, model.species);
                if rows.len() != nz || rows.iter().any(|r| r.len() != ns) {
                    return Err(PyValueError::new_err(format!(
                        "xa update must be (nz, species) = ({nz}, {ns})"
                    )));
                }
                for (k, row) in rows.iter().enumerate() {
                    model.xa[k * ns..(k + 1) * ns].copy_from_slice(row);
                }
                model.aux.need_to_setvars = true;
            }
            "rti_c" => {
                controls_next.rti_c = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "rti_log_max_boost" => {
                controls_next.rti_log_max_boost = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "rti_m_full_boost" => {
                controls_next.rti_m_full_boost = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "rti_m_no_boost" => {
                controls_next.rti_m_no_boost = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "dedt_rti_diffusion_factor" => {
                controls_next.dedt_rti_diffusion_factor =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "composition_rti_diffusion_factor" => {
                controls_next.composition_rti_diffusion_factor =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "initial_mass" => {
                controls_next.initial_mass = val.extract::<f64>()?;
                controls_dirty = true;
            }
            "log_l_upper_limit" => {
                controls_next.log_l_upper_limit =
                    val.extract::<Option<f64>>()?;
                controls_dirty = true;
            }
            "teff_lower_limit" => {
                controls_next.teff_lower_limit =
                    val.extract::<Option<f64>>()?;
                controls_dirty = true;
            }
            "accreted_material_j" => {
                controls_next.mix_wind.accreted_material_j =
                    val.extract::<f64>()?;
                controls_dirty = true;
            }
            "mstar_dot" => model.mstar_dot = val.extract::<f64>()?,
            "v_flag" => {}
            "m_center" => {
                model.m_center = val.extract::<f64>()?;
                center_changed = true;
            }
            "xmstar" => {
                model.xmstar = val.extract::<f64>()?;
                center_changed = true;
            }
            "l_center" => {
                model.l_center = val.extract::<f64>()?;
                center_changed = true;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported star extras update key '{other}'"
                )));
            }
        }
    }
    if controls_dirty {
        model.apply_extras_controls_diff(actor, |c| {
            *c = controls_next;
        });
    }
    if job_dirty {
        model.apply_extras_job_diff(actor, |j| {
            *j = job_next;
        });
    }
    if center_changed || v_flag_changed {
        model.aux.need_to_setvars = true;
    }
    Ok(())
}

/// Writes `s% xh(s% i_u, :)` and `s% u` together (the hook writes both,
/// or relies on the next `unpack_xh`; `StarModel` keeps them separately).
fn apply_xh_u_update(
    model: &mut StarModel,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let vals: Vec<f64> = val.extract()?;
    let Some(i_u) = model.layout.i_u else {
        return Err(PyValueError::new_err(
            "xh_u update needs u_flag (no i_u variable)",
        ));
    };
    let nz = model.nz;
    if vals.len() != nz {
        return Err(PyValueError::new_err(format!(
            "xh_u update has {} values for nz = {nz}",
            vals.len()
        )));
    }
    let nvar = model.layout.nvar_hydro;
    for (k, &v) in vals.iter().enumerate() {
        model.xh[k * nvar + i_u] = v;
        model.u[k] = v;
    }
    Ok(())
}

pub(super) fn apply_alpha_mlt_py_value(
    model: &mut StarModel,
    val: &Bound<'_, PyAny>,
    context: &str,
    update_scalar_control: bool,
) -> PyResult<()> {
    if val.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{context} expected float or float sequence, got bool"
        )));
    }
    if let Ok(alpha) = val.extract::<f64>() {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{context} received non-finite scalar alpha_mlt"
            )));
        }
        if update_scalar_control {
            model.apply_extras_controls_diff("extras:other_alpha_mlt", |c| {
                c.mixing_length_alpha = alpha;
            });
        }
        model.aux.mixing.alpha_mlt.resize(model.nz, alpha);
        model.aux.mixing.alpha_mlt.fill(alpha);
        return Ok(());
    }
    let vals: Vec<f64> = val.extract()?;
    if vals.len() != model.nz {
        return Err(PyValueError::new_err(format!(
            "{context} returned {} values for nz = {}",
            vals.len(),
            model.nz
        )));
    }
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{context} returned non-finite alpha_mlt value"
        )));
    }
    model.aux.mixing.alpha_mlt = vals;
    Ok(())
}

fn extract_rsp_vec3(
    d: &Bound<'_, PyDict>,
    key: &str,
    dst: &mut [f64; 3],
) -> PyResult<()> {
    if let Some(obj) = d.get_item(key)? {
        let vals: Vec<f64> = obj.extract()?;
        for (slot, val) in dst.iter_mut().zip(vals) {
            *slot = val;
        }
    }
    Ok(())
}

pub(super) fn apply_rsp_linear_analysis_result(
    d: &Bound<'_, PyDict>,
    model: &mut StarModel,
) -> PyResult<bool> {
    let handled = d
        .get_item("handled")?
        .map_or(Ok(true), |v| v.extract::<bool>())?;
    if !handled {
        return Ok(false);
    }
    if let Some(v_obj) = d.get_item("v")? {
        let v_vec: Vec<f64> = v_obj.extract()?;
        if v_vec.len() != model.nz {
            return Err(PyValueError::new_err(format!(
                "other_rsp_linear_analysis returned v len {} != nz {}",
                v_vec.len(),
                model.nz
            )));
        }
        model.v = v_vec;
        if let Some(i_v) = model.layout.i_v {
            let nv = model.layout.nvar_hydro;
            for k in 0..model.nz {
                model.xh[k * nv + i_v] = model.v[k];
            }
        }
    }
    if let Some(vc) = d.get_item("v_center")? {
        model.v_center = vc.extract::<f64>()?;
    }
    if let Some(p) = d.get_item("rsp_period")? {
        let period_sec = p.extract::<f64>()?;
        model.aux.rsp.period = period_sec;
        model.aux.rsp.period_lin = period_sec;
    }
    extract_rsp_vec3(d, "lina_periods", &mut model.aux.rsp.lina_periods)?;
    extract_rsp_vec3(
        d,
        "lina_growth_rates",
        &mut model.aux.rsp.lina_growth_rates,
    )?;
    model.aux.rsp.have_set_velocities = true;
    Ok(true)
}
/// Applies a general MESA star extras update dictionary onto a [`PyStarModel`]
/// in place (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyValueError`] when `updates` contains an unrecognized key or an
/// invalid control value (such as an unknown `atm_t_tau_relation` string).
#[pyfunction]
#[pyo3(signature = (model, updates, actor = "extras:star_apply_extras_updates"))]
pub fn star_apply_extras_updates(
    mut model: PyRefMut<'_, PyStarModel>,
    updates: &Bound<'_, PyDict>,
    actor: &str,
) -> PyResult<()> {
    apply_star_updates(&mut model.inner, updates, actor)
}

/// Registers `star_apply_extras_updates` on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(star_apply_extras_updates, m)?)?;
    Ok(())
}
