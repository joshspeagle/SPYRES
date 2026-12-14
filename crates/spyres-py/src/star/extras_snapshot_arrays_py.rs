// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial/composition NumPy `star_info` snapshot assembly and
//! `star_extras_snapshot` export for test-side extras (`#148`, `#231`).

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use spyres_const::{M_SUN, SECYER};
use spyres_eos::{
    I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_IDEAL,
    I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE,
};
use spyres_star::io::report::eval_shock_info;
use spyres_star::{safe_log10, StarModel};

use super::extras_snapshot_scalars_py::{
    set_star_control_scalars, set_star_report_scalars,
    set_star_report_scalars_with_options, set_user_controls, signed_log,
    surface_iso_frac, CATEGORY_3ALF, CATEGORY_CNO, CATEGORY_PP,
};
use crate::star::star_py::PyStarModel;

fn set_star_eos_frac_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 || model.eos_res.len() < nz {
        return Ok(());
    }
    let mut opal = Vec::with_capacity(nz);
    let mut helm = Vec::with_capacity(nz);
    let mut skye = Vec::with_capacity(nz);
    let mut pc = Vec::with_capacity(nz);
    let mut free_eos = Vec::with_capacity(nz);
    let mut cms = Vec::with_capacity(nz);
    let mut ideal = Vec::with_capacity(nz);
    for row in &model.eos_res[..nz] {
        opal.push(row[I_FRAC_OPAL_SCVH]);
        helm.push(row[I_FRAC_HELM]);
        skye.push(row[I_FRAC_SKYE]);
        pc.push(row[I_FRAC_PC]);
        free_eos.push(row[I_FRAC_FREE_EOS]);
        cms.push(row[I_FRAC_CMS]);
        ideal.push(row[I_FRAC_IDEAL]);
    }
    d.set_item("eos_frac_opal_scvh", PyArray1::from_vec(py, opal))?;
    d.set_item("eos_frac_helm", PyArray1::from_vec(py, helm))?;
    d.set_item("eos_frac_skye", PyArray1::from_vec(py, skye))?;
    d.set_item("eos_frac_pc", PyArray1::from_vec(py, pc))?;
    d.set_item("eos_frac_free_eos", PyArray1::from_vec(py, free_eos))?;
    d.set_item("eos_frac_cms", PyArray1::from_vec(py, cms))?;
    d.set_item("eos_frac_ideal", PyArray1::from_vec(py, ideal))?;
    Ok(())
}

fn set_star_species_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let ns = model.species;
    if nz == 0
        || ns == 0
        || model.xa.len() < nz * ns
        || model.iso_names.len() < ns
    {
        return Ok(());
    }
    let mut cols: Vec<Vec<f64>> =
        (0..ns).map(|_| Vec::with_capacity(nz)).collect();
    for k in 0..nz {
        let row = &model.xa[k * ns..(k + 1) * ns];
        for (col, &val) in cols.iter_mut().zip(row.iter()) {
            col.push(val);
        }
    }
    for (name, col) in model.iso_names.iter().take(ns).zip(cols) {
        let key = format!("xa_{}", name.to_ascii_lowercase());
        d.set_item(key, PyArray1::from_vec(py, col))?;
    }
    d.set_item(
        "xa",
        PyArray1::from_slice(py, &model.xa[..nz * ns]).reshape([nz, ns])?,
    )?;
    Ok(())
}

fn set_star_f64_prefix(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    nz: usize,
    key: &str,
    slice: &[f64],
) -> PyResult<()> {
    if slice.len() >= nz {
        d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
    }
    Ok(())
}

fn set_star_energy_and_start_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    set_star_f64_prefix(py, d, nz, "energy_start", &model.energy_start)?;
    set_star_f64_prefix(py, d, nz, "cv", &model.cv)?;
    set_star_f64_prefix(py, d, nz, "cv_start", &model.aux.cv_start)?;
    set_star_f64_prefix(py, d, nz, "de_drho_start", &model.aux.de_drho_start)?;
    set_star_f64_prefix(py, d, nz, "ergs_error", &model.aux.ergs_error)?;
    set_star_f64_prefix(py, d, nz, "dvdt_drag", &model.aux.dvdt_drag)?;
    set_star_f64_prefix(
        py,
        d,
        nz,
        "fdotv_drag_energy",
        &model.aux.fdotv_drag_energy,
    )?;
    set_star_f64_prefix(py, d, nz, "lnt_start", &model.ln_t_start)?;
    if model.ln_t_start.len() >= nz {
        let t_start: Vec<f64> = model.ln_t_start[..nz]
            .iter()
            .map(|&v| spyres_math::exp(v))
            .collect();
        d.set_item("t_start", PyArray1::from_vec(py, t_start))?;
    }
    if model.lnd_start.len() >= nz {
        let rho_start: Vec<f64> = model.lnd_start[..nz]
            .iter()
            .map(|&v| spyres_math::exp(v))
            .collect();
        d.set_item("rho_start", PyArray1::from_vec(py, rho_start))?;
    }
    // Upstream reads `s% dxh_lnT(k) = s% solver_dx(i_lnT, k)` and
    // `s% dxh_lnd(k) = s% solver_dx(i_lnd, k)`
    // (`star/private/solver_support.f90:1142, 1328`, zeroed in `unpack_xh`
    // at `star/private/hydro_vars.f90:301, 307`); reconstructing
    // `ln_t - ln_t_start` / `lnd - lnd_start` drops the low bits of
    // `solver_dx` (`crates/spyres-star/src/solver_support.rs:375, 506`).
    set_star_f64_prefix(py, d, nz, "dxh_lnt", &model.aux.dxh_lnt)?;
    set_star_f64_prefix(py, d, nz, "dxh_lnd", &model.aux.dxh_lnd)?;
    if model.eos_res.len() >= nz {
        let de_drho: Vec<f64> = model.eos_res[..nz]
            .iter()
            .map(|row| row[I_DE_DRHO])
            .collect();
        d.set_item("de_drho", PyArray1::from_vec(py, de_drho))?;
    }
    Ok(())
}

fn set_star_aux_radial_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    let set_f64_or_zeros = |key: &str, slice: &[f64]| -> PyResult<()> {
        if slice.len() >= nz {
            d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
        } else {
            d.set_item(key, PyArray1::from_vec(py, vec![0.0_f64; nz]))?;
        }
        Ok(())
    };
    set_f64_or_zeros("alpha_mlt", &model.aux.mixing.alpha_mlt)?;
    if model.aux.burn_num_iters.len() >= nz {
        let iters: Vec<i64> = model.aux.burn_num_iters[..nz]
            .iter()
            .map(|&n| n as i64)
            .collect();
        d.set_item("burn_num_iters", PyArray1::from_vec(py, iters))?;
    } else {
        d.set_item("burn_num_iters", PyArray1::from_vec(py, vec![0_i64; nz]))?;
    }
    set_f64_or_zeros("d_es", &model.aux.rotmix.d_es)?;
    set_f64_or_zeros("d_st", &model.aux.rotmix.d_st)?;
    set_f64_or_zeros("nu_st", &model.aux.rotmix.nu_st)?;
    set_f64_or_zeros("e_field", &model.aux.e_field)?;
    set_f64_or_zeros(
        "g_field_element_diffusion",
        &model.aux.g_field_element_diffusion,
    )?;
    if model.aux.eps_nuc_categories.len() >= nz {
        let mut eps_pp = Vec::with_capacity(nz);
        let mut eps_cno = Vec::with_capacity(nz);
        let mut eps_3alf = Vec::with_capacity(nz);
        for row in &model.aux.eps_nuc_categories[..nz] {
            eps_pp.push(row[CATEGORY_PP]);
            eps_cno.push(row[CATEGORY_CNO]);
            eps_3alf.push(row[CATEGORY_3ALF]);
        }
        d.set_item("eps_nuc_ipp", PyArray1::from_vec(py, eps_pp))?;
        d.set_item("eps_nuc_icno", PyArray1::from_vec(py, eps_cno))?;
        d.set_item("eps_nuc_i3alf", PyArray1::from_vec(py, eps_3alf))?;
    }
    Ok(())
}

fn set_star_radial_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    let set_f64 = |key: &str, slice: &[f64]| -> PyResult<()> {
        if slice.len() >= nz {
            d.set_item(key, PyArray1::from_slice(py, &slice[..nz]))?;
        }
        Ok(())
    };
    set_f64("r", &model.r)?;
    set_f64("m", &model.m)?;
    // `s% X` (`star/private/micro.f90:322`, `basic_composition_info`).
    set_f64("x", &model.xh_mass)?;
    // `s% Y` (`star/private/micro.f90:322`).
    set_f64("y", &model.yhe_mass)?;
    set_f64("q", &model.q)?;
    set_f64("dq", &model.dq)?;
    set_f64("dm", &model.dm)?;
    set_f64("dm_bar", &model.dm_bar)?;
    set_f64("t", &model.t)?;
    set_f64("rho", &model.rho)?;
    set_f64("lnd", &model.lnd)?;
    set_f64("lnt", &model.ln_t)?;
    set_f64("peos", &model.peos)?;
    set_f64("ln_peos", &model.ln_peos)?;
    set_f64("pgas", &model.pgas)?;
    set_f64("prad", &model.prad)?;
    set_f64("energy", &model.energy)?;
    set_f64("entropy", &model.entropy)?;
    set_f64("cp", &model.cp)?;
    set_f64("csound", &model.csound)?;
    set_f64("gamma1", &model.gamma1)?;
    set_f64("grada", &model.grada)?;
    set_f64("gradr", &model.gradr)?;
    set_f64("gradt", &model.gradt)?;
    set_f64("abar", &model.abar)?;
    set_f64("zbar", &model.zbar)?;
    set_f64("mu", &model.mu)?;
    set_f64("opacity", &model.opacity)?;
    set_f64("d_opacity_dlnd", &model.d_opacity_dlnd)?;
    set_f64("d_opacity_dlnt", &model.d_opacity_dlnt)?;
    set_f64("tau", &model.tau)?;
    set_f64("v", &model.v)?;
    set_f64("u", &model.u)?;
    set_f64("l", &model.lum)?;
    // `s% xh(s% i_u, :)`, which upstream hooks read beside `s% u`.
    if let Some(i_u) = model.layout.i_u {
        let nvar = model.layout.nvar_hydro;
        if model.xh.len() >= nz * nvar {
            let col: Vec<f64> =
                (0..nz).map(|k| model.xh[k * nvar + i_u]).collect();
            d.set_item("xh_u", PyArray1::from_slice(py, &col))?;
        }
    }
    set_f64("cgrav", &model.cgrav)?;
    set_f64("grav", &model.grav)?;
    set_f64("omega", &model.omega)?;
    set_f64("j_rot", &model.j_rot)?;
    set_f64("d_mix", &model.d_mix)?;
    set_f64(
        "adjust_mlt_gradt_fraction",
        &model.aux.mixing.adjust_mlt_gradt_fraction,
    )?;
    set_f64("conv_vel", &model.conv_vel)?;
    set_f64("mlt_vc", &model.mlt_vc)?;
    set_f64("eps_nuc", &model.eps_nuc)?;
    set_f64("non_nuc_neu", &model.non_nuc_neu)?;
    set_f64(
        "brunt_n2_composition_term",
        &model.aux.brunt_n2_composition_term,
    )?;
    set_f64("w_div_w_crit_roche", &model.aux.w_div_wc)?;

    if model.eps_nuc.len() >= nz && model.non_nuc_neu.len() >= nz {
        let net_nuc: Vec<f64> = (0..nz)
            .map(|k| signed_log(model.eps_nuc[k] - model.non_nuc_neu[k]))
            .collect();
        d.set_item("net_nuclear_energy", PyArray1::from_vec(py, net_nuc))?;
    }
    if model.mixing_type.len() >= nz {
        let mix_codes: Vec<i32> = model.mixing_type[..nz]
            .iter()
            .map(|&mt| mt as i32)
            .collect();
        d.set_item("mixing_type", PyArray1::from_vec(py, mix_codes))?;
    }
    set_star_aux_radial_arrays(py, d, model)?;
    set_star_energy_and_start_arrays(py, d, model)?;
    set_star_eos_frac_arrays(py, d, model)?;
    set_star_species_arrays(py, d, model)?;
    Ok(())
}
/// Step state and controls an extras routine reads between `star_lib`
/// calls: energy accounting, the implicit-wind flag, the solver iteration,
/// `max_center_cell_dq` and the `&star_job` rotation-relax settings.
fn set_star_step_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    d.set_item(
        "cumulative_extra_heating",
        model.aux.step_hist.cumulative_extra_heating,
    )?;
    d.set_item(
        "was_in_implicit_wind_limit",
        model.aux.step_hist.was_in_implicit_wind_limit,
    )?;
    d.set_item("solver_iter", model.aux.solver_iter)?;
    d.set_item(
        "max_center_cell_dq",
        model.controls.mix_wind.max_center_cell_dq,
    )?;
    d.set_item("change_rotation_flag", model.job.change_rotation_flag)?;
    d.set_item("new_rotation_flag", model.job.new_rotation_flag)?;
    d.set_item(
        "new_omega_div_omega_crit",
        model.job.new_omega_div_omega_crit,
    )?;
    d.set_item(
        "num_steps_to_relax_rotation",
        model.job.num_steps_to_relax_rotation,
    )?;
    Ok(())
}

pub(crate) fn build_star_snapshot<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
    include_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    build_star_snapshot_impl(py, model, case_dir, include_history, false)
}

pub(crate) fn build_star_snapshot_for_photo_read<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
    include_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    build_star_snapshot_impl(py, model, case_dir, include_history, true)
}

fn build_star_snapshot_impl<'py>(
    py: Python<'py>,
    model: &StarModel,
    case_dir: &str,
    include_history: bool,
    allow_empty_phot: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let surface_l = model.surface_l_lsun();
    d.set_item("model_number", model.model_number)?;
    d.set_item("star_age", model.star_age)?;
    d.set_item("star_age_old", model.star_age_old)?;
    d.set_item("time", model.time_sec)?;
    d.set_item("dt", model.dt)?;
    d.set_item("dt_next", model.dt_next)?;
    d.set_item("mstar", model.mstar)?;
    d.set_item("m_center", model.m_center)?;
    d.set_item("xmstar", model.xmstar)?;
    d.set_item("l_center", model.l_center)?;
    d.set_item("num_conv_boundaries", model.aux.mixing.conv_bdy_loc.len())?;
    d.set_item(
        "conv_bdy_loc",
        PyList::new(py, &model.aux.mixing.conv_bdy_loc)?,
    )?;
    d.set_item(
        "top_conv_bdy",
        PyList::new(py, &model.aux.mixing.top_conv_bdy)?,
    )?;
    d.set_item("generations", model.generations)?;
    d.set_item("num_retries", model.num_retries)?;
    d.set_item(
        "num_rotation_solver_steps",
        model.aux.step_hist.num_rotation_solver_steps,
    )?;
    d.set_item("star_mass", model.mstar / M_SUN)?;
    d.set_item("mstar_dot", model.mstar_dot)?;
    d.set_item("mstar_dot_old", model.aux.step_hist.mstar_dot_old)?;
    d.set_item("star_mdot", model.mstar_dot / (M_SUN / SECYER))?;
    d.set_item("teff", model.teff)?;
    d.set_item("surface_l_lsun", surface_l)?;
    d.set_item("log_surface_luminosity", safe_log10(surface_l))?;
    d.set_item("surface_r_rsun", model.surface_r_rsun())?;
    d.set_item("total_energy", model.aux.total_energy)?;
    d.set_item("total_energy_end", model.aux.step_hist.total_energy_end)?;
    d.set_item("cumulative_energy_error", model.aux.cumulative_energy_error)?;
    set_star_step_scalars(&d, model)?;
    d.set_item("nz", model.nz)?;
    d.set_item("species", model.species)?;
    d.set_item("case_dir", case_dir)?;
    set_star_control_scalars(&d, model)?;
    set_user_controls(&d, &model.controls)?;
    set_star_center_and_rti_scalars(&d, model)?;
    d.set_item("need_to_save_profiles_now", false)?;
    if model.controls.rsp_flag {
        d.set_item("rsp_num_periods", model.aux.rsp.num_periods)?;
        d.set_item("rsp_period", model.aux.rsp.period)?;
        d.set_item("rsp_period_lin", model.aux.rsp.period_lin)?;
        d.set_item("rsp_grekm", model.aux.rsp.grekm)?;
        d.set_item("rsp_grekm_avg_abs", model.aux.rsp.grekm_avg_abs)?;
        d.set_item("rsp_delta_r", model.aux.rsp.delta_r)?;
        d.set_item("rsp_delta_mag", model.aux.rsp.delta_mag)?;
        d.set_item(
            "rsp_lina_periods",
            PyList::new(py, model.aux.rsp.lina_periods)?,
        )?;
        d.set_item(
            "rsp_lina_growth_rates",
            PyList::new(py, model.aux.rsp.lina_growth_rates)?,
        )?;
        d.set_item("rsp_mass", model.controls.rsp_mass)?;
        d.set_item("rsp_l", model.controls.rsp_l)?;
        d.set_item("rsp_teff", model.controls.rsp_teff)?;
        d.set_item("rsp_nmodes", model.controls.rsp.nmodes)?;
        // `s% Lc(1:nz)`, read by the `sign_Lc` extra profile column
        // (`star/test_suite/rsp_Cepheid/src/run_star_extras.f90:210-216`).
        d.set_item("rsp_lc", PyList::new(py, &model.aux.rsp.lc_rsp)?)?;
    }
    if !model.controls.rsp_flag || include_history {
        if allow_empty_phot {
            set_star_report_scalars_with_options(py, &d, model, true)?;
        } else {
            set_star_report_scalars(py, &d, model)?;
        }
        set_star_radial_arrays(py, &d, model)?;
    }
    if model.controls.use_other_wind && model.nz > 0 {
        if let Some(x) = surface_iso_frac(model, "h1") {
            d.set_item("surface_h1", x)?;
        }
        if let Some(y) = surface_iso_frac(model, "he4") {
            d.set_item("surface_he4", y)?;
        }
    }
    set_star_photo_xtra_arrays(py, &d, model)?;
    Ok(d)
}

fn set_star_photo_xtra_arrays(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    if let Some(rp) = model.aux.restart_photo.as_ref() {
        d.set_item("extra_iwork", PyList::new(py, &rp.extra_info.0)?)?;
        d.set_item("extra_work", PyList::new(py, &rp.extra_info.1)?)?;
        d.set_item("ixtra", PyList::new(py, &rp.ixtra)?)?;
        d.set_item("xtra", PyList::new(py, &rp.xtra)?)?;
        d.set_item("lxtra", PyList::new(py, &rp.lxtra)?)?;
    } else {
        let n = spyres_star::io::photo_mesa::STAR_NUM_XTRA_VALS;
        d.set_item("extra_iwork", PyList::empty(py))?;
        d.set_item("extra_work", PyList::empty(py))?;
        d.set_item("ixtra", PyList::new(py, vec![0_i32; n])?)?;
        d.set_item("xtra", PyList::new(py, vec![0.0_f64; n])?)?;
        d.set_item("lxtra", PyList::new(py, vec![false; n])?)?;
    }
    Ok(())
}

/// Center boundary, shock, `RTI` and EOS-limit scalars that a
/// `run_star_extras` reads from `star_info`: `s% v_center`, `s% R_center`,
/// `s% center_R_lower_limit` (upstream default `-1`,
/// `star/defaults/controls.defaults:1784`, when the inlist leaves it unset),
/// `s% shock_mass` in $M_\odot$ (`get_shock_info`,
/// `star/private/star_utils.f90:1328-1485`, which `do_report` calls before
/// `extras_finish_step`), `s% RTI_flag`, `s% RTI_C`,
/// `s% total_mass_for_inject_extra_ergs_sec`,
/// `s% eos_rq% logRho_min_OPAL_SCVH_limit` and the 1-based `s% i_lnd`.
fn set_star_center_and_rti_scalars(
    d: &Bound<'_, PyDict>,
    model: &StarModel,
) -> PyResult<()> {
    let c = &model.controls;
    d.set_item("v_center", model.v_center)?;
    d.set_item("r_center", model.r_center)?;
    d.set_item(
        "center_r_lower_limit",
        c.center_r_lower_limit.unwrap_or(-1.0),
    )?;
    d.set_item("shock_mass", eval_shock_info(model).mass_msun)?;
    d.set_item("rti_flag", c.rti_flag)?;
    d.set_item("rti_c", c.rti_c)?;
    d.set_item(
        "total_mass_for_inject_extra_ergs_sec",
        c.mix_wind.total_mass_for_inject_extra_ergs_sec,
    )?;
    d.set_item(
        "logrho_min_opal_scvh_limit",
        model.eos_config.opal_scvh.log_rho_min_opal_scvh_limit,
    )?;
    d.set_item("i_lnd", model.layout.i_lnd + 1)?;
    Ok(())
}
/// Builds the general MESA `star_info` extras snapshot dictionary for a
/// [`PyStarModel`] without running a full trace (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyErr`] if Python dictionary or NumPy array construction fails.
#[pyfunction]
#[pyo3(signature = (model, case_dir = "", include_history = true))]
pub fn star_extras_snapshot<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyStarModel>,
    case_dir: &str,
    include_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    build_star_snapshot(py, &model.inner, case_dir, include_history)
}

/// Registers `star_extras_snapshot` on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(star_extras_snapshot, m)?)?;
    Ok(())
}
