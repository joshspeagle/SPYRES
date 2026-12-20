// SPDX-License-Identifier: GPL-3.0-or-later
//! Face-centered temperature gradient transport equations (`do1_temperature_eqn`,
//! `do1_dlnT_dm_eqn`, `do1_gradT_eqn`, `do1_alt_dlnT_dm_eqn`, and
//! `set_RSP_Lsurf_BC`) with 3-cell stencil [`StarAdOrder1`] automatic
//! differentiation (`star/private/hydro_temperature.f90` and `hydro_eqns.f90`).
//!
//! Implements full line-by-line fidelity with upstream `hydro_temperature.f90`:
//! - **Standard quasi-hydrostatic $d\ln T / dm$ equation (`do1_dlnT_dm_eqn`,
//!   `hydro_temperature.f90:240-310, 412-434`)**:
//!   $$\left(\frac{d\ln P}{dm}\right)_{\mathrm{QHSE},k} = -\frac{f_{P,\mathrm{rot},k}\,G_k m_{\mathrm{grav},k}}{4\pi r_k^4 P_{\mathrm{point},k}},$$
//!   including rotational distortion $f_{P,\mathrm{rot},k}$ (`rotation_flag && use_gravity_rotation_correction`),
//!   time-centered pressure $\theta_P$, and MLT turbulent pressure $P_{\mathrm{turb,MLT}}$.
//! - **Direct $\nabla_T$ contrast equation (`do1_gradT_eqn`,
//!   `hydro_temperature.f90:53-112`)** when
//!   `use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn` is enabled:
//!   $$\mathrm{equ}_k = \nabla_{T,\mathrm{MLT},k}\,\Delta\ln P_k - \Delta\ln T_k.$$
//! - **Radiation-pressure gradient equation with Levermore-Pomraning (1981)
//!   flux limiter (`do1_alt_dlnT_dm_eqn`, `hydro_temperature.f90:115-238`)**
//!   when `use_dprad_dm_form_of_t_gradient_eqn` is enabled.
//! - **RSP surface Stefan-Boltzmann luminosity boundary condition
//!   (`set_RSP_Lsurf_BC`, `hydro_eqns.f90:961-983`)** when
//!   `use_rsp_l_eqn_outer_bc` is enabled.

use spyres_autodiff::f_max_mesa;
use spyres_const::{MixingType, CLIGHT, CRAD, FOUR_PI, LN10};
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::hydro::eqns::HenyeySystem;
use crate::hydro::momentum::{
    expected_hse_grav_and_area, get_area_info_opt_time_center, wrap_peos_00,
    wrap_peos_m1,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LNR_00, I_LNT_00, I_LNT_M1, I_L_00,
};

/// Evaluates `gfortran`'s `maxval(s% L_start(1:s% nz))` lowering
/// (`hydro_temperature.o:0x15e3-0x1655, 0x1f39`): scans for the first element
/// satisfying `v >= -inf` (skipping leading `NaN`s via `comisd -inf, v; jb`)
/// or returns `NaN` if all elements are `NaN`, then folds the tail with
/// `maxsd %xmm0(=acc), %xmm1(=elem)` (`f_max_mesa(elem, acc)`).
#[must_use]
fn maxval_mesa_f64(vals: &[f64]) -> f64 {
    let Some(first_idx) = vals.iter().position(|&v| v >= f64::NEG_INFINITY)
    else {
        // `star/private/hydro_temperature.f90:369` (`maxval(s% L_start(1:s% nz))`):
        // `hydro_temperature.o:0x1f39` loads `.LC20` (`.rodata.cst8+0x18` = `0x7FF8000000000000`).
        return f64::from_bits(0x7FF8_0000_0000_0000);
    };
    let mut acc = vals[first_idx];
    for &v in &vals[first_idx + 1..] {
        acc = f_max_mesa(v, acc);
    }
    acc
}

/// Returns fatal [`StarError::InvalidInput`] if `stop_for_bad_nums` is enabled,
/// or retriable [`StarError::MicrophysicsError`] otherwise.
fn bad_temp_num_error(
    model: &StarModel,
    site: &str,
    detail: String,
) -> StarError {
    if model.controls.stop_for_bad_nums {
        crate::solver::support::fatal_bad_num_error(site, detail)
    } else {
        StarError::MicrophysicsError(format!("{site}: {detail}"))
    }
}

/// Evaluates `kappa_face`, `area`, and `T^4` at `(k - 1, k)` for
/// `do1_alt_dlnT_dm_eqn` (`star/private/hydro_temperature.f90:62-97`).
fn alt_dlnt_dm_kap_area_t4(
    model: &StarModel,
    k: usize,
) -> (StarAdOrder1, StarAdOrder1, StarAdOrder1, StarAdOrder1) {
    let r_k = StarAdOrder1::variable(model.ln_r[k], I_LNR_00).exp();
    let area = FOUR_PI * (r_k * r_k);
    let mut kap_f = model.interp_cell_ad_to_face(
        &model.opacity,
        &model.d_opacity_dlnd,
        &model.d_opacity_dlnt,
        k,
    );
    if kap_f.val < model.controls.min_kap_for_dprad_dm_eqn {
        kap_f = StarAdOrder1::constant(model.controls.min_kap_for_dprad_dm_eqn);
    }
    let t_00 = StarAdOrder1::variable(model.ln_t[k], I_LNT_00).exp();
    let t_m1 = StarAdOrder1::variable(model.ln_t[k - 1], I_LNT_M1).exp();
    (area, kap_f, t_00.pow4(), t_m1.pow4())
}

/// Evaluates the Levermore & Pomraning (1981) flux limiter `(R, lambda)` for
/// `do1_alt_dlnT_dm_eqn` (`star/private/hydro_temperature.f90:99-105`).
fn alt_dlnt_dm_flux_limiter_ad(
    dm_bar: f64,
    area: StarAdOrder1,
    kap_f: StarAdOrder1,
    t4_00: StarAdOrder1,
    t4_m1: StarAdOrder1,
) -> (StarAdOrder1, StarAdOrder1) {
    let flx_r = (area * (t4_m1 - t4_00).abs() / dm_bar)
        / (kap_f * 0.5 * (t4_m1 + t4_00));
    let flx_lambda = (6.0 + 3.0 * flx_r) / (6.0 + (3.0 + flx_r) * flx_r);
    (flx_r, flx_lambda)
}

/// Evaluates the scalar `(flux_limit_R(k), flux_limit_lambda(k))` values used
/// by `do1_alt_dlnT_dm_eqn` at face `k >= 1`
/// (`star/private/hydro_temperature.f90:99-105`).
#[must_use]
pub fn eval_alt_dlnt_dm_flux_limiter(
    model: &StarModel,
    k: usize,
) -> (f64, f64) {
    let (area, kap_f, t4_00, t4_m1) = alt_dlnt_dm_kap_area_t4(model, k);
    let (flx_r, flx_lambda) =
        alt_dlnt_dm_flux_limiter_ad(model.dm_bar[k], area, kap_f, t4_00, t4_m1);
    (flx_r.val, flx_lambda.val)
}

/// Evaluates the RSP outer Stefan-Boltzmann luminosity boundary condition at
/// `k = 0` (`set_RSP_Lsurf_BC` in `star/private/hydro_temperature.f90:318-388`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `lum_start` is shorter than `nz` or
/// `stop_for_bad_nums` aborts on a non-finite residual/partial, or
/// [`StarError::MicrophysicsError`] when `store_partials` flags a non-finite
/// active partial.
pub fn try_set_rsp_lsurf_bc(
    model: &StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if model.nz == 0 {
        return Ok(());
    }
    if model.lum_start.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "set_RSP_Lsurf_BC: lum_start len {} < nz {}",
            model.lum_start.len(),
            model.nz
        )));
    }
    let (area_ad, _) = get_area_info_opt_time_center(model, 0);
    let lum_0 = StarAdOrder1::variable(model.lum[0], I_L_00);
    let t_0 = StarAdOrder1::variable(model.ln_t[0], I_LNT_00).exp();
    // `rhs_ad = s%RSP2_Lsurf_factor * area_ad * clight * (crad * pow4(T_surf))`
    // (`hydro_temperature.f90:348-370`).
    let rhs_ad = model.controls.rsp2.lsurf_factor
        * area_ad
        * CLIGHT
        * (CRAD * t_0.pow4());
    let resid_ad = lum_0 - rhs_ad;
    // `scale = maxval(s% L_start(1:s% nz))` (`hydro_temperature.o:0x15e3-0x1655`,
    // `#1148`).
    let scale = maxval_mesa_f64(&model.lum_start[..model.nz]);
    let resid = resid_ad / scale;
    // `hydro_temperature.f90:378-385` -> `star_utils.f90:1680`: `store_partials`
    // unconditionally resets `ierr = 0` after the `resid%val` warning, so only
    // non-finite active partials return an error (`ierr = -1` / `stop_for_bad_nums`).
    sys.save_eqn_residual_checked(
        model,
        0,
        model.layout.i_equ_l,
        &resid,
        "set_RSP_Lsurf_BC",
    )
}

/// Evaluates the RSP outer Stefan-Boltzmann luminosity boundary condition at
/// `k = 0` (`set_RSP_Lsurf_BC` in `star/private/hydro_temperature.f90:318-388`).
pub fn set_rsp_lsurf_bc(model: &StarModel, sys: &mut HenyeySystem) {
    try_set_rsp_lsurf_bc(model, sys).expect("set_rsp_lsurf_bc");
}

/// Evaluates the direct $\nabla_T$ temperature equation at interior face `k >= 1`
/// (`do1_gradT_eqn` in `star/private/hydro_temperature.f90:158-204`).
fn try_do1_gradt_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    let lnt_00 = StarAdOrder1::variable(model.ln_t[k], I_LNT_00);
    let lnt_m1 = StarAdOrder1::variable(model.ln_t[k - 1], I_LNT_M1);
    let dln_t = lnt_m1 - lnt_00;
    let dln_p = model.ln_peos_ad[k - 1].shift_m1() - model.ln_peos_ad[k];

    let resid = model.gradt_ad[k] * dln_p - dln_t;
    if is_bad(resid.val) {
        sys.equ[k * sys.nvar + model.layout.i_equ_l] = resid.val;
        return Err(bad_temp_num_error(
            model,
            "do1_gradT_eqn",
            format!(
                "bad residual ({}) at face {k} (hydro_temperature.f90:186-190)",
                resid.val
            ),
        ));
    }
    sys.save_eqn_residual_checked(
        model,
        k,
        model.layout.i_equ_l,
        &resid,
        "do1_gradT_eqn",
    )
}

/// Evaluates the radiation-pressure gradient temperature equation with optional
/// Levermore & Pomraning (1981) flux limiting at interior face `k >= 1`
/// (`do1_alt_dlnT_dm_eqn` in `star/private/hydro_temperature.f90:37-155`).
pub fn try_do1_alt_dlnt_dm_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    let e_start = model.energy_start[k];
    let rho_start = spyres_math::exp(model.lnd_start[k]);
    let scale = e_start * rho_start;
    let dm_bar = model.dm_bar[k];

    let lum_k = StarAdOrder1::variable(model.lum[k], I_L_00);
    let (area, kap_f, t4_00, t4_m1) = alt_dlnt_dm_kap_area_t4(model, k);
    let area2 = area * area;

    let lrad_ad = if model.ln_t[k] / LN10
        <= model.controls.mix_wind.max_logt_for_mlt
        && model.mixing_type[k] == MixingType::ConvectiveMixing
        && model.gradr[k] > 0.0
        && (model.gradr[k] - model.gradt[k]).abs()
            > model.gradr[k].abs() * 1.0e-5
    {
        lum_k * model.gradt_ad[k] / model.gradr_ad[k]
    } else {
        lum_k
    };

    let mut d_p_rad_expected = -(dm_bar * kap_f * lrad_ad) / (CLIGHT * area2);

    let prad_00 = (CRAD / 3.0) * t4_00;
    let prad_m1 = (CRAD / 3.0) * t4_m1;
    let d_p_rad_actual = prad_m1 - prad_00;

    if model.controls.use_flux_limiting_with_dprad_dm_form {
        let (_, flx_lambda) =
            alt_dlnt_dm_flux_limiter_ad(dm_bar, area, kap_f, t4_00, t4_m1);
        d_p_rad_expected = d_p_rad_expected / flx_lambda;
    }

    let resid = (d_p_rad_expected - d_p_rad_actual) / scale;
    // Write `s% equ(i_equL, k) = resid%val` before the `stop_for_bad_nums`
    // abort check (`star/private/hydro_temperature.f90:131-138`).
    sys.equ[k * sys.nvar + model.layout.i_equ_l] = resid.val;
    if is_bad(resid.val) {
        // `write(*,2) 'resid%val', k, resid%val` (`include/formats`:
        // `(a55,i12,99(1pd26.16))`), not gated by `report_ierr`.
        println!(
            "{}{:>12}{}",
            spyres_kap::op_mono::fortran_write::a55("resid%val"),
            k + 1,
            spyres_kap::op_mono::fortran_write::d26_16(resid.val)
        );
    }
    if is_bad(resid.val) && model.controls.stop_for_bad_nums {
        return Err(crate::solver::support::fatal_bad_num_error(
            "do1_alt_dlnT_dm_eqn",
            format!(
                "bad residual ({}) at face {k} (hydro_temperature.f90:133-138)",
                resid.val
            ),
        ));
    }
    sys.save_eqn_residual_checked(
        model,
        k,
        model.layout.i_equ_l,
        &resid,
        "do1_alt_dlnT_dm_eqn",
    )
}

/// `(flux_limit_R(k), flux_limit_lambda(k))` as the temperature equation at
/// face `k` stores them, or `None` where it does not: `do1_alt_dlnT_dm_eqn`
/// sets both to zero and, with `use_flux_limiting_with_dPrad_dm_form`,
/// to the limiter's values (`star/private/hydro_temperature.f90:111-123`).
/// It is the equation [`try_do1_temperature_eqn`] evaluates at an interior
/// face when `use_dPrad_dm_form_of_T_gradient_eqn` is set and
/// `use_gradT_actual_vs_gradT_MLT_for_T_gradient_eqn` is not.
#[must_use]
pub fn alt_dlnt_dm_flux_limit_record(
    model: &StarModel,
    k: usize,
) -> Option<(f64, f64)> {
    let c = &model.controls;
    if k == 0
        || c.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn
        || !c.use_dprad_dm_form_of_t_gradient_eqn
    {
        return None;
    }
    Some(if c.use_flux_limiting_with_dprad_dm_form {
        eval_alt_dlnt_dm_flux_limiter(model, k)
    } else {
        (0.0, 0.0)
    })
}

/// Stores [`alt_dlnt_dm_flux_limit_record`] in `aux.flux_limit_r` and
/// `aux.flux_limit_lambda` at face `k`, where the temperature equation
/// stores them: before its residual can fail
/// (`star/private/hydro_temperature.f90:111-127`). Call it before
/// [`try_do1_temperature_eqn`].
pub fn store_flux_limit_record(model: &mut StarModel, k: usize) {
    if let Some((r, lambda)) = alt_dlnt_dm_flux_limit_record(model, k) {
        let nz = model.nz;
        for v in [
            &mut model.aux.flux_limit_r,
            &mut model.aux.flux_limit_lambda,
        ] {
            if v.len() != nz {
                v.resize(nz, 0.0);
            }
        }
        model.aux.flux_limit_r[k] = r;
        model.aux.flux_limit_lambda[k] = lambda;
    }
}

/// Fallible variant of [`do1_temperature_eqn`] returning [`StarError`] on
/// non-finite residuals or `dlnPdm_qhse` (`hydro_temperature.f90:186,294,446`).
///
/// # Errors
/// Returns [`StarError`] when `set_RSP_Lsurf_BC`, `do1_gradT_eqn`,
/// `do1_alt_dlnT_dm_eqn`, `eval_dlnPdm_qhse`, or `do1_dlnT_dm_eqn` encounters a
/// non-finite residual or invalid `lum_start`.
pub fn try_do1_temperature_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if k == 0 {
        if model.controls.use_rsp_l_eqn_outer_bc {
            try_set_rsp_lsurf_bc(model, sys)?;
        }
        return Ok(());
    }
    if model
        .controls
        .use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn
    {
        return try_do1_gradt_eqn(model, k, sys);
    }
    if model.controls.use_dprad_dm_form_of_t_gradient_eqn {
        return try_do1_alt_dlnt_dm_eqn(model, k, sys);
    }

    // `do1_dlnT_dm_eqn` (`star/private/hydro_temperature.f90:277-296`).
    let (dlnp_dm, _p_point) = eval_dlnpdm_qhse(model, k)?;

    let grad_t = model.gradt_ad[k];
    let dln_t_dm = dlnp_dm * grad_t;

    let t_m1 =
        StarAdOrder1::from_dlnd_dlnt_m1(model.t[k - 1], 0.0, model.t[k - 1]);
    let t_00 = StarAdOrder1::from_dlnd_dlnt_00(model.t[k], 0.0, model.t[k]);
    let d_t = t_m1 - t_00;
    let alfa = model.dm[k - 1] / (model.dm[k - 1] + model.dm[k]);
    let t_point = alfa * t_00 + (1.0 - alfa) * t_m1;
    let ln_t_diff = d_t / t_point;
    let delm = (model.dm[k] + model.dm[k - 1]) / 2.0;

    let resid = delm * dln_t_dm - ln_t_diff;
    if is_bad(resid.val) {
        sys.equ[k * sys.nvar + model.layout.i_equ_l] = resid.val;
        return Err(bad_temp_num_error(
            model,
            "do1_dlnT_dm_eqn",
            format!(
                "bad residual ({}) at face {k} (hydro_temperature.f90:294-298)",
                resid.val
            ),
        ));
    }
    sys.save_eqn_residual_checked(
        model,
        k,
        model.layout.i_equ_l,
        &resid,
        "do1_dlnT_dm_eqn",
    )
}

/// Interior temperature transport equation at face `k`
/// (`do1_temperature_eqn`, `do1_dlnT_dm_eqn`, `do1_gradT_eqn`, and
/// `do1_alt_dlnT_dm_eqn` in `star/private/hydro_temperature.f90:36-310`).
pub fn do1_temperature_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) {
    try_do1_temperature_eqn(model, k, sys).expect("do1_temperature_eqn");
}

/// `eval_dlnPdm_qhse` (`star/private/hydro_temperature.f90:391-458`) at
/// interior face `k >= 1`: returns `(dlnPdm_qhse, Ppoint)`.
///
/// The MLT turbulent-pressure terms are added only under the dev control
/// `include_mlt_Pturb_in_thermodynamic_gradients`
/// (`star/defaults/controls_dev.defaults:212`, default `.false.`), which
/// `SPYRES` does not accept, so they are always zero here.
pub fn eval_dlnpdm_qhse(
    model: &StarModel,
    k: usize,
) -> Result<(StarAdOrder1, StarAdOrder1), StarError> {
    let (grav, area) = expected_hse_grav_and_area(model, k);
    let using_tc = model.controls.using_velocity_time_centering;

    let mut p00 = wrap_peos_00(model, k);
    if using_tc {
        p00 = 0.5 * (p00 + model.peos_start[k]);
    }
    let mut pm1 = wrap_peos_m1(model, k);
    if using_tc {
        pm1 = 0.5 * (pm1 + model.peos_start[k - 1]);
    }
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    let p_point = alfa * p00 + (1.0 - alfa) * pm1;
    let dlnp_dm = grav / (area * p_point);
    if is_bad(dlnp_dm.val) {
        return Err(bad_temp_num_error(
            model,
            "eval_dlnPdm_qhse",
            format!(
                "non-finite dlnPdm ({}) at face {k} (hydro_temperature.f90:446-459)",
                dlnp_dm.val
            ),
        ));
    }
    Ok((dlnp_dm, p_point))
}
