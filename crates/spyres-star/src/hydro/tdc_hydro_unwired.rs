// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired TDC density-form eddy-viscosity helpers (`star/private/tdc_hydro.f90:491-576`)
//! and two-zone TDC pulsation remeshing (`star/private/tdc_hydro_support.f90:37-499`)
//! corresponding to MESA `26.4.1`.

use spyres_autodiff::{f_max_mesa, AutoDiffRealStarOrder1};
use spyres_const::{FOUR_THIRDS_PI, LN10, PI4};
use spyres_eos::{eos_dt_get_t, I_ETA, I_LN_FREE_E, WHICH_OTHER_LOG_PTOT};
use spyres_interp1d::interpolate_vector_pm;
use spyres_kap::get_kap_results;
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::hydro::brunt_surf::get_surf_pt;
use crate::hydro::vars::{set_hydro_vars_with_skips, SetHydroVarsSkips};
use crate::io::report::set_phot_info;
use crate::micro::micro::builtin_helm_table;
use crate::micro::op_mono::check_get_kap_op_mono;
use crate::rsp::eos_kap::{effective_opacity_factor, RspChemCache};
use crate::solver::auto_diff_unwired::{
    shift_m1_33, wrap_dxh_lnd, wrap_u_face_00, wrap_u_face_p1, I33_LND_00,
    I33_LND_M1, I33_LNR_00, I33_LNR_P1, I33_V_00, I33_V_P1,
};
use crate::state::model::StarModel;

/// Unwired `&controls` parameters read by `remesh_for_TDC_pulsations`
/// (`star/private/tdc_hydro_support.f90:38-42, 167, 196-197, 207`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdcRemeshControls {
    /// Target zone count (`TDC_hydro_nz`, default `150`).
    pub tdc_hydro_nz: usize,
    /// Uniform outer zone count (`TDC_hydro_nz_outer`, default `40`).
    pub tdc_hydro_nz_outer: usize,
    /// Anchor temperature in K (`TDC_hydro_T_anchor`, default `11_000.0`).
    pub tdc_hydro_t_anchor: f64,
    /// Outer cell `dq(1)` factor (`TDC_hydro_dq_1_factor`, default `2.0`).
    pub tdc_hydro_dq_1_factor: f64,
    /// Use logarithmic mass zoning in the core region
    /// (`remesh_for_TDC_pulsations_log_core_zoning`).
    pub log_core_zoning: bool,
    /// Use mass-weighted face interpolation in `set_Hp_face2`
    /// (`TDC_hydro_use_mass_interp_face_values`).
    pub use_mass_interp_face_values: bool,
}

impl Default for TdcRemeshControls {
    fn default() -> Self {
        Self {
            tdc_hydro_nz: 150,
            tdc_hydro_nz_outer: 40,
            tdc_hydro_t_anchor: 11.0e3,
            tdc_hydro_dq_1_factor: 2.0,
            log_core_zoning: false,
            use_mass_interp_face_values: false,
        }
    }
}

impl TdcRemeshControls {
    /// The `&controls` values `remesh_for_TDC_pulsations` reads from the
    /// star (`star/private/tdc_hydro_support.f90:55, 167-169, 196-197, 207`,
    /// and `TDC_hydro_use_mass_interp_face_values` in `set_Hp_face2`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] for a negative `TDC_hydro_nz` or
    /// `TDC_hydro_nz_outer`, which upstream would use as an array bound.
    pub fn from_controls(
        c: &crate::controls::StarControls,
    ) -> Result<Self, StarError> {
        let count = |v: i64, name: &str| {
            usize::try_from(v).map_err(|_| {
                StarError::InvalidInput(format!(
                    "remesh_for_TDC_pulsations: {name} = {v} is negative \
                     (star/private/tdc_hydro_support.f90:55, 196)"
                ))
            })
        };
        Ok(Self {
            tdc_hydro_nz: count(c.misc.tdc_hydro_nz, "TDC_hydro_nz")?,
            tdc_hydro_nz_outer: count(
                c.misc.tdc_hydro_nz_outer,
                "TDC_hydro_nz_outer",
            )?,
            tdc_hydro_t_anchor: c.misc.tdc_hydro_t_anchor,
            tdc_hydro_dq_1_factor: c.misc.tdc_hydro_dq_1_factor,
            log_core_zoning: c.misc.remesh_for_tdc_pulsations_log_core_zoning,
            use_mass_interp_face_values: c
                .tdc_hydro_use_mass_interp_face_values,
        })
    }
}

#[inline]
fn wrap_r_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let mut out = AutoDiffRealStarOrder1::constant(model.r[k]);
    out.d1[I33_LNR_00] = model.r[k];
    out
}

#[inline]
fn wrap_r_p1_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let mut out = AutoDiffRealStarOrder1::constant(model.r[k + 1]);
        out.d1[I33_LNR_P1] = model.r[k + 1];
        out
    } else {
        AutoDiffRealStarOrder1::constant(model.r_center)
    }
}

#[inline]
fn wrap_d_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let mut out = AutoDiffRealStarOrder1::constant(model.rho[k]);
    out.d1[I33_LND_00] = model.rho[k];
    out
}

#[inline]
fn wrap_d_m1_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let mut out = AutoDiffRealStarOrder1::constant(model.rho[k - 1]);
        out.d1[I33_LND_M1] = model.rho[k - 1];
        out
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

#[inline]
fn wrap_v_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if model.controls.u_flag {
        return wrap_u_face_00(model, k);
    }
    let mut out = AutoDiffRealStarOrder1::constant(model.v[k]);
    out.d1[I33_V_00] = 1.0;
    out
}

#[inline]
fn wrap_v_p1_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if model.controls.u_flag {
        return wrap_u_face_p1(model, k);
    }
    if k + 1 < model.nz {
        let mut out = AutoDiffRealStarOrder1::constant(model.v[k + 1]);
        out.d1[I33_V_P1] = 1.0;
        out
    } else {
        AutoDiffRealStarOrder1::constant(model.v_center)
    }
}

#[inline]
fn wrap_u_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let mut out = AutoDiffRealStarOrder1::constant(model.u[k]);
    out.d1[I33_V_00] = 1.0;
    out
}

#[inline]
fn get_rho_face_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k == 0 {
        return wrap_d_00_33(model, k);
    }
    let (alfa, beta) = model.interior_face_weights(k);
    alfa * wrap_d_00_33(model, k) + beta * wrap_d_m1_33(model, k)
}

#[inline]
fn tdc_alfa_beta_face_weights(
    model: &StarModel,
    k: usize,
    use_mass_interp_face_values: bool,
) -> Result<(f64, f64), StarError> {
    if k == 0 {
        return Err(StarError::InvalidInput(String::from(
            "bad k==1 for get_TDC_alfa_beta_face_weights \
             (star/private/tdc_hydro.f90:96)",
        )));
    }
    if use_mass_interp_face_values {
        model.get_face_weights(k)
    } else {
        Ok((0.5, 0.5))
    }
}

fn wrap_otc_r_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let r_tc = wrap_r_00_33(model, k);
    if model.controls.using_velocity_time_centering {
        (r_tc + model.aux.r_start[k]) * 0.5
    } else {
        r_tc
    }
}

fn wrap_otc_v_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if model.controls.v_flag {
        let mut out = AutoDiffRealStarOrder1::constant(model.v[k]);
        out.d1[I33_V_00] = 1.0;
        if model.controls.using_velocity_time_centering {
            (out + model.v_start[k]) * 0.5
        } else {
            out
        }
    } else if model.controls.u_flag {
        let mut out = wrap_u_face_00(model, k);
        if model.controls.using_velocity_time_centering {
            out = (out + model.aux.u_face_start[k]) * 0.5;
        }
        out
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

fn rho_form_d_v_div_r_face_impl(
    model: &StarModel,
    k: usize,
    use_mass_interp_face_values: bool,
    time_center: bool,
) -> Result<AutoDiffRealStarOrder1, StarError> {
    let r_face = if time_center {
        wrap_otc_r_00_33(model, k)
    } else {
        wrap_r_00_33(model, k)
    };
    let rho_face = get_rho_face_33(model, k);
    let v_face = if time_center {
        wrap_otc_v_00_33(model, k)
    } else {
        wrap_v_00_33(model, k)
    };
    let (dm_bar, dlnrho_dt) = if k >= 1 {
        let dm_bar = 0.5 * (model.dm[k] + model.dm[k - 1]);
        let (alfa, beta) =
            tdc_alfa_beta_face_weights(model, k, use_mass_interp_face_values)?;
        let dlnrho_dt = (alfa * wrap_dxh_lnd(model, k)
            + beta * shift_m1_33(&wrap_dxh_lnd(model, k - 1)))
            / model.dt;
        (dm_bar, dlnrho_dt)
    } else {
        let dm_bar = 0.5 * model.dm[0];
        let dlnrho_dt = (0.5 * wrap_dxh_lnd(model, 0)) / model.dt;
        (dm_bar, dlnrho_dt)
    };
    Ok((-dm_bar / (PI4 * rho_face))
        * (dlnrho_dt / r_face.pow3() + (3.0 * v_face) / r_face.pow4()))
}

/// Computes cell-centered density form of $r\,\partial(v/r)/\partial m$
/// (`compute_rho_form_of_d_v_div_r` in `star/private/tdc_hydro.f90:491-518`).
#[must_use]
pub fn compute_rho_form_of_d_v_div_r(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    let r_cell = (wrap_r_00_33(model, k) + wrap_r_p1_33(model, k)) * 0.5;
    let rho_cell = wrap_d_00_33(model, k);
    let v_cell = if model.controls.u_flag {
        wrap_u_00_33(model, k)
    } else {
        (wrap_v_00_33(model, k) + wrap_v_p1_33(model, k)) * 0.5
    };
    let dlnrho_dt = wrap_dxh_lnd(model, k) / model.dt;
    let dm_cell = model.dm[k];
    (-dm_cell / (PI4 * rho_cell))
        * (dlnrho_dt / r_cell.pow3() + (3.0 * v_cell) / r_cell.pow4())
}

/// Computes face-centered density form of $r\,\partial(v/r)/\partial m$
/// (`compute_rho_form_of_d_v_div_r_face` in `star/private/tdc_hydro.f90:520-547`).
///
/// # Errors
/// Returns [`StarError`] only if face-weight resolution fails.
pub fn compute_rho_form_of_d_v_div_r_face(
    model: &StarModel,
    k: usize,
    use_mass_interp_face_values: bool,
) -> Result<AutoDiffRealStarOrder1, StarError> {
    rho_form_d_v_div_r_face_impl(model, k, use_mass_interp_face_values, false)
}

/// Computes optionally time-centered face density form of $r\,\partial(v/r)/\partial m$
/// (`compute_rho_form_of_d_v_div_r_face_opt_time_center` in
/// `star/private/tdc_hydro.f90:549-576`).
///
/// # Errors
/// Returns [`StarError`] only if face-weight resolution fails.
pub fn compute_rho_form_of_d_v_div_r_face_opt_time_center(
    model: &StarModel,
    k: usize,
    use_mass_interp_face_values: bool,
) -> Result<AutoDiffRealStarOrder1, StarError> {
    rho_form_d_v_div_r_face_impl(model, k, use_mass_interp_face_values, true)
}

/// Unpacks `xh` and updates hydro/EOS/kap/gravity variables before remeshing
/// (`remesh_for_TDC_pulsations::setvars2` in
/// `star/private/tdc_hydro_support.f90:95-122`).
///
/// # Errors
/// Returns [`StarError`] if `try_unpack_xh` or `set_hydro_vars_with_skips` fails.
pub fn setvars2(model: &mut StarModel) -> Result<(), StarError> {
    model.try_unpack_xh()?;
    set_hydro_vars_with_skips(
        model,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )
}

/// Evaluates surface boundary pressure and temperature $(P_{\mathrm{surf}}, T_{\mathrm{surf}})$
/// (`remesh_for_TDC_pulsations::get_PT_surf2` in
/// `star/private/tdc_hydro_support.f90:124-151`).
///
/// # Errors
/// Returns [`StarError`] if `get_surf_pt` fails.
pub fn get_pt_surf2(model: &mut StarModel) -> Result<(f64, f64), StarError> {
    let teff = set_phot_info(model);
    get_surf_pt(model, teff)?;
    Ok((
        spyres_math::exp(model.surf_pt.ln_p),
        spyres_math::exp(model.surf_pt.ln_t),
    ))
}

/// Builds old exterior mass coordinates `(xm_old, xm_mid_old)` on `nz_old`
/// (`remesh_for_TDC_pulsations::set_xm_old2` in
/// `star/private/tdc_hydro_support.f90:153-162`).
#[must_use]
pub fn set_xm_old2(model: &StarModel, nz_old: usize) -> (Vec<f64>, Vec<f64>) {
    let mut xm_old = vec![0.0; nz_old + 1];
    for k in 1..nz_old {
        xm_old[k] = xm_old[k - 1] + model.dm[k - 1];
    }
    xm_old[nz_old] = model.xmstar;
    let mut xm_mid_old = vec![0.0; nz_old];
    for k in 0..nz_old {
        xm_mid_old[k] = xm_old[k] + 0.5 * model.dm[k];
    }
    (xm_old, xm_mid_old)
}

/// Finds exterior mass coordinate `xm_anchor` where `lnT >= ln(T_anchor)`
/// (`remesh_for_TDC_pulsations::find_xm_anchor2` in
/// `star/private/tdc_hydro_support.f90:164-188`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `T_anchor <= T_surf` or
/// `xm_anchor` is non-positive / non-finite.
pub fn find_xm_anchor2(
    model: &StarModel,
    nz_old: usize,
    xm_old: &[f64],
    t_anchor: f64,
) -> Result<f64, StarError> {
    let nvar = model.layout.nvar_hydro;
    let i_lnt = model.layout.i_lnt;
    let ln_t_anchor = spyres_math::log(t_anchor);
    if ln_t_anchor <= model.xh[i_lnt] {
        return Err(StarError::InvalidInput(format!(
            "find_xm_anchor2: T_anchor ({t_anchor}) <= T_surf ({})",
            spyres_math::exp(model.xh[i_lnt])
        )));
    }
    let mut xm_anchor = xm_old[nz_old - 1];
    for k in 1..nz_old {
        let lnt_00 = model.xh[k * nvar + i_lnt];
        if lnt_00 >= ln_t_anchor {
            let xmm1 = xm_old[k - 1];
            let xm00 = xm_old[k];
            let lnt_m1 = model.xh[(k - 1) * nvar + i_lnt];
            xm_anchor = xmm1
                + (xm00 - xmm1) * (ln_t_anchor - lnt_m1) / (lnt_00 - lnt_m1);
            if is_bad(xm_anchor) || xm_anchor <= 0.0 {
                return Err(StarError::InvalidInput(format!(
                    "find_xm_anchor2: bad xm_anchor={xm_anchor} at zone {k}"
                )));
            }
            return Ok(xm_anchor);
        }
    }
    Ok(xm_anchor)
}

/// Constructs new outer uniform + inner power-law/log mass grid and populates
/// `dm`, `m`, `dq`, `q`, and `dm_bar`, returning `(xm, xm_mid)`
/// (`remesh_for_TDC_pulsations::set_xm_new2` in
/// `star/private/tdc_hydro_support.f90:190-294`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if zone counts are degenerate or
/// log-zoning encounters a non-finite logarithm.
pub fn set_xm_new2(
    model: &mut StarModel,
    xm_anchor: f64,
    ctrl: &TdcRemeshControls,
) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    let nz = model.nz;
    let nz_outer = ctrl.tdc_hydro_nz_outer;
    let dq_1_factor = ctrl.tdc_hydro_dq_1_factor;
    if nz < 2 || nz_outer == 0 || nz_outer >= nz {
        return Err(StarError::InvalidInput(format!(
            "set_xm_new2: invalid zone counts nz={nz}, nz_outer={nz_outer}"
        )));
    }
    let dxm_outer = xm_anchor / ((nz_outer as f64) - 1.0 + dq_1_factor);
    let mut xm = vec![0.0; nz + 1];
    xm[0] = 0.0;
    xm[1] = dxm_outer * dq_1_factor;
    model.dm[0] = xm[1];
    for k in 2..=nz_outer {
        xm[k] = xm[k - 1] + dxm_outer;
        model.dm[k - 1] = dxm_outer;
    }

    if ctrl.log_core_zoning {
        let mut lnx = spyres_math::log(xm[nz_outer]);
        if is_bad(lnx) {
            return Err(StarError::InvalidInput(format!(
                "set_xm_new2: bad lnx={lnx} at xm({})={}",
                nz_outer + 1,
                xm[nz_outer]
            )));
        }
        let dlnx =
            (spyres_math::log(model.xmstar) - lnx) / ((nz - nz_outer) as f64);
        for k in (nz_outer + 1)..nz {
            lnx += dlnx;
            xm[k] = spyres_math::exp(lnx);
            model.dm[k - 1] = xm[k] - xm[k - 1];
        }
        model.dm[nz - 1] = model.xmstar - xm[nz - 1];
        xm[nz] = model.xmstar;
        for k in nz_outer..nz {
            model.dm[k] = xm[k + 1] - xm[k];
        }
    } else {
        let n_inner = nz - nz_outer;
        let rem_mass = model.xmstar - xm[nz_outer];
        let base_dm = dxm_outer;
        // Upstream initializes `H_low = 1.001` and `H_high = 1.40` without
        // `d0` suffix (`star/private/tdc_hydro_support.f90:217-218`).
        let mut h_low = f64::from(1.001_f32);
        let mut h_high = f64::from(1.40_f32);
        let exp_inner = (n_inner - 1) as i32;
        let f_bound = |h: f64| -> f64 {
            base_dm
                * (h * (1.0 - spyres_math::powi_f90(h, exp_inner)) / (1.0 - h))
                - rem_mass
        };
        let mut f_low = f_bound(h_low);
        let mut h_mid = 0.0;
        for _ in 0..1000 {
            h_mid = 0.5 * (h_low + h_high);
            let f_mid = f_bound(h_mid);
            if f_mid.abs() < 1.0e-12 * rem_mass {
                break;
            }
            if f_low * f_mid <= 0.0 {
                h_high = h_mid;
            } else {
                h_low = h_mid;
                f_low = f_mid;
            }
        }
        let h = h_mid;
        model.dm[nz_outer] = base_dm;
        xm[nz_outer + 1] = xm[nz_outer] + model.dm[nz_outer];
        for k in (nz_outer + 1)..(nz - 1) {
            model.dm[k] =
                spyres_math::powi_f90(h, (k - nz_outer) as i32) * base_dm;
            xm[k + 1] = xm[k] + model.dm[k];
        }
        model.dm[nz - 1] = model.xmstar - xm[nz - 1];
        xm[nz] = model.xmstar;
    }

    let mut xm_mid = vec![0.0; nz];
    for k in 0..(nz - 1) {
        xm_mid[k] = 0.5 * (xm[k] + xm[k + 1]);
    }
    xm_mid[nz - 1] = 0.5 * (xm[nz - 1] + model.xmstar);

    model.m[0] = model.mstar;
    model.q[0] = 1.0;
    model.dq[0] = model.dm[0] / model.xmstar;
    for k in 1..nz {
        model.m[k] = model.m[k - 1] - model.dm[k - 1];
        model.dq[k] = model.dm[k] / model.xmstar;
        model.q[k] = model.q[k - 1] - model.dq[k - 1];
    }
    model.set_dm_bar();
    Ok((xm, xm_mid))
}

/// Interpolates face variable `i` from `old_xh` onto new `xm` with inner
/// boundary `cntr_val` (`remesh_for_TDC_pulsations::interpolate1_face_val2` in
/// `star/private/tdc_hydro_support.f90:296-308`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if piecewise-monotonic
/// interpolation fails.
pub fn interpolate1_face_val2(
    model: &mut StarModel,
    old_xh: &[f64],
    nz_old: usize,
    nvar_old: usize,
    xm_old: &[f64],
    xm: &[f64],
    i: usize,
    cntr_val: f64,
) -> Result<(), StarError> {
    let mut v_old = Vec::with_capacity(nz_old + 1);
    for k in 0..nz_old {
        v_old.push(old_xh[k * nvar_old + i]);
    }
    v_old.push(cntr_val);
    let v_new = interpolate_vector_pm(xm_old, &v_old, xm).map_err(|e| {
        StarError::MicrophysicsError(format!(
            "interpolate1_face_val2 (remesh_for_RSP2): {e}"
        ))
    })?;
    let nvar = model.layout.nvar_hydro;
    for k in 0..model.nz {
        model.xh[k * nvar + i] = v_new[k];
    }
    Ok(())
}

/// Unpacks `lnR` into `ln_r`/`r` and checks strict inward decrease
/// (`remesh_for_TDC_pulsations::check_new_lnR2` in
/// `star/private/tdc_hydro_support.f90:310-326`).
///
/// # Errors
/// Returns [`StarError::ConvergenceFailure`] on non-monotonic radii.
pub fn check_new_lnr2(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let i_lnr = model.layout.i_lnr;
    for k in 0..nz {
        model.ln_r[k] = model.xh[k * nvar + i_lnr];
        model.r[k] = spyres_math::exp(model.ln_r[k]);
    }
    for k in 0..nz.saturating_sub(1) {
        if model.r[k] <= model.r[k + 1] {
            return Err(StarError::ConvergenceFailure(format!(
                "check_new_lnR2: non-monotonic r at zone {k}: {} <= {}",
                model.r[k],
                model.r[k + 1]
            )));
        }
    }
    if nz > 0 && model.r[nz - 1] <= model.r_center {
        return Err(StarError::ConvergenceFailure(format!(
            "check_new_lnR2: r(nz) <= r_center ({} <= {})",
            model.r[nz - 1],
            model.r_center
        )));
    }
    Ok(())
}

/// Recomputes shell density `rho`, `lnd`, and `xh[i_lnd]` from shell mass and
/// spherical volume (`remesh_for_TDC_pulsations::set_new_lnd2` in
/// `star/private/tdc_hydro_support.f90:328-347`).
///
/// # Errors
/// Returns [`StarError::ConvergenceFailure`] if $\ln\rho$ is non-finite.
pub fn set_new_lnd2(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let i_lnd = model.layout.i_lnd;
    for k in 0..nz {
        let r3_00 = spyres_math::pow3(model.r[k]);
        let r3_p1 = if k + 1 < nz {
            spyres_math::pow3(model.r[k + 1])
        } else {
            spyres_math::pow3(model.r_center)
        };
        let vol = FOUR_THIRDS_PI * (r3_00 - r3_p1);
        model.rho[k] = model.dm[k] / vol;
        model.lnd[k] = spyres_math::log(model.rho[k]);
        model.xh[k * nvar + i_lnd] = model.lnd[k];
        if is_bad(model.lnd[k]) {
            return Err(StarError::ConvergenceFailure(format!(
                "set_new_lnd2: bad lnd={} at zone {k}",
                model.lnd[k]
            )));
        }
    }
    Ok(())
}

/// Interpolates cell-centered hydro variable `i` from `old_xh` onto `xm_mid`
/// (`remesh_for_TDC_pulsations::interpolate1_cell_val2` in
/// `star/private/tdc_hydro_support.f90:349-359`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if piecewise-monotonic
/// interpolation fails.
pub fn interpolate1_cell_val2(
    model: &mut StarModel,
    old_xh: &[f64],
    nz_old: usize,
    nvar_old: usize,
    xm_mid_old: &[f64],
    xm_mid: &[f64],
    i: usize,
) -> Result<(), StarError> {
    let v_old: Vec<f64> =
        (0..nz_old).map(|k| old_xh[k * nvar_old + i]).collect();
    let v_new =
        interpolate_vector_pm(xm_mid_old, &v_old, xm_mid).map_err(|e| {
            StarError::MicrophysicsError(format!(
                "interpolate1_cell_val2 (remesh_for_RSP2): {e}"
            ))
        })?;
    let nvar = model.layout.nvar_hydro;
    for k in 0..model.nz {
        model.xh[k * nvar + i] = v_new[k];
    }
    Ok(())
}

/// Interpolates mass fraction of species `j` from `old_xa` onto `xm_mid`
/// (`remesh_for_TDC_pulsations::interpolate1_xa2` in
/// `star/private/tdc_hydro_support.f90:361-371`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if piecewise-monotonic
/// interpolation fails.
pub fn interpolate1_xa2(
    model: &mut StarModel,
    old_xa: &[f64],
    nz_old: usize,
    species: usize,
    xm_mid_old: &[f64],
    xm_mid: &[f64],
    j: usize,
) -> Result<(), StarError> {
    let v_old: Vec<f64> =
        (0..nz_old).map(|k| old_xa[k * species + j]).collect();
    let v_new =
        interpolate_vector_pm(xm_mid_old, &v_old, xm_mid).map_err(|e| {
            StarError::MicrophysicsError(format!(
                "interpolate1_xa2 (remesh_for_RSP2): {e}"
            ))
        })?;
    for k in 0..model.nz {
        model.xa[k * species + j] = v_new[k];
    }
    Ok(())
}

/// Rescales cell mass fractions `xa(:, k)` so each zone sums to `1`
/// (`remesh_for_TDC_pulsations::rescale_xa2` in
/// `star/private/tdc_hydro_support.f90:373-382`).
pub fn rescale_xa2(model: &mut StarModel) {
    let species = model.species;
    for k in 0..model.nz {
        let row = &mut model.xa[k * species..(k + 1) * species];
        let sum_xa: f64 = row.iter().sum();
        for x in row {
            *x /= sum_xa;
        }
    }
}

fn eval_cell0_kap(
    model: &StarModel,
    log_rho: f64,
    log_t: f64,
    lnfree_e: f64,
    d_lnfree_e_dlnd: f64,
    d_lnfree_e_dlnt: f64,
    eta: f64,
    d_eta_dlnd: f64,
    d_eta_dlnt: f64,
) -> Result<f64, StarError> {
    let chem = RspChemCache::from_model_zone0(model)?;
    let kap_raw = if model.controls.use_simple_es_for_kap {
        0.2 * (1.0 + chem.x)
    } else {
        check_get_kap_op_mono(&model.controls.op_mono, 0, log_t)?;
        if model.controls.use_other_kap {
            return Err(StarError::InvalidInput(String::from(
                "use_other_kap = .true.: other_kap_get is not ported \
                 (star/private/tdc_hydro_support.f90:449)",
            )));
        }
        get_kap_results(
            &model.kap_config,
            model.zbar[0],
            chem.x,
            chem.z,
            chem.xc,
            chem.xn,
            chem.xo,
            chem.xne,
            log_rho,
            log_t,
            lnfree_e,
            d_lnfree_e_dlnd,
            d_lnfree_e_dlnt,
            eta,
            d_eta_dlnd,
            d_eta_dlnt,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "revise_lnT_for_QHSE2 get_kap failed: {e}"
            ))
        })?
        .kap
    };
    let mut kap = kap_raw * effective_opacity_factor(&model.controls, log_t);
    if model.controls.opacity_max > 0.0 && kap > model.controls.opacity_max {
        kap = model.controls.opacity_max;
    }
    if model.controls.opacity_min > 0.0 && kap < model.controls.opacity_min {
        kap = model.controls.opacity_min;
    }
    Ok(kap)
}

/// Revises cell $\ln T_k$ inward for quasi-hydrostatic equilibrium given `p_surf`
/// (`remesh_for_TDC_pulsations::revise_lnT_for_QHSE2` in
/// `star/private/tdc_hydro_support.f90:384-475`).
///
/// Reproduces the upstream MESA `26.4.1` quirk (`#169`, `#1303`) at line 417
/// that stores `lnPeos(k) = logP / ln10`.
///
/// # Errors
/// Returns [`StarError`] if EOS inversion (`solve_eos_given_DP`), cell-1
/// opacity, or surface PT evaluation fails.
pub fn revise_lnt_for_qhse2(
    model: &mut StarModel,
    p_surf: f64,
) -> Result<(), StarError> {
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let i_lnt = model.layout.i_lnt;
    let i_lnr = model.layout.i_lnr;
    let mut p_m1 = p_surf;
    for k in 0..nz {
        model.ln_t[k] = model.xh[k * nvar + i_lnt];
        model.ln_r[k] = model.xh[k * nvar + i_lnr];
        model.r[k] = spyres_math::exp(model.ln_r[k]);
    }
    let ht = builtin_helm_table()?;
    for k in 0..nz {
        let dm_face = if k + 1 < nz {
            model.dm_bar[k]
        } else {
            0.5 * (model.dm[k - 1] + model.dm[k])
        };
        let p_00 = p_m1
            + model.cgrav[k] * model.m[k] * dm_face
                / (PI4 * spyres_math::pow4(model.r[k]));
        let log_p = spyres_math::log10(p_00);
        // Upstream MESA 26.4.1 stores `logP / ln10` instead of `logP * ln10`
        // (`star/private/tdc_hydro_support.f90:417`; `#169`, `#1303`).
        model.ln_peos[k] = log_p / LN10;
        model.peos[k] = p_00;
        let log_rho = model.lnd[k] / LN10;
        let log_t_guess = model.ln_t[k] / LN10;
        let log_t_tol = 1.0e-11;
        let log_p_tol = 1.0e-11;
        let inv = eos_dt_get_t(
            ht,
            &model.chem_id,
            model.cell_xa(k),
            log_rho,
            WHICH_OTHER_LOG_PTOT,
            log_p,
            log_t_guess,
            log_t_tol,
            log_p_tol,
            100,
            &model.eos_config,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "revise_lnT_for_QHSE2 solve_eos_given_DP failed at zone {k}: {e}"
            ))
        })?;
        let log_t = inv.log10_result;
        model.ln_t[k] = log_t * LN10;
        model.xh[k * nvar + i_lnt] = model.ln_t[k];
        p_m1 = p_00;
        if k == 0 {
            let kap = eval_cell0_kap(
                model,
                log_rho,
                log_t,
                inv.eos.res[I_LN_FREE_E],
                inv.eos.d_dlnd[I_LN_FREE_E],
                inv.eos.d_dln_t[I_LN_FREE_E],
                inv.eos.res[I_ETA],
                inv.eos.d_dlnd[I_ETA],
                inv.eos.d_dln_t[I_ETA],
            )?;
            model.opacity[0] = kap;
            let _surf = get_pt_surf2(model)?;
        }
    }
    Ok(())
}

/// Evaluates `Hp_face(k)` after remeshing
/// (`remesh_for_TDC_pulsations::set_Hp_face2` in
/// `star/private/tdc_hydro_support.f90:477-497`).
///
/// # Errors
/// Returns [`StarError`] if face-weight evaluation fails.
pub fn set_hp_face2(
    model: &mut StarModel,
    k: usize,
    use_mass_interp_face_values: bool,
) -> Result<(), StarError> {
    let _ = use_mass_interp_face_values;
    let r_00 = model.r[k];
    // `star/private/star_utils.f90:4033`: `auto_diff` `operator(/)(real, ad)`
    // computes `(cgrav * m_grav) * (1.0 / (r * r))`.
    let grav = (model.cgrav[k] * model.m_grav[k]) * (1.0 / (r_00 * r_00));
    let hp = if k == 0 {
        model.peos[0] / (grav * model.rho[0])
    } else {
        let (alfa, beta) = model.get_face_weights(k)?;
        let peos_face = beta * model.peos[k - 1] + alfa * model.peos[k];
        let rho_face = beta * model.rho[k - 1] + alfa * model.rho[k];
        peos_face / (grav * rho_face)
    };
    model.aux.rsp.hp_face[k] = hp;
    Ok(())
}

/// Remeshes `model` onto the two-region TDC pulsation mass grid and revises
/// $\ln T_k$ for quasi-hydrostatic equilibrium
/// (`remesh_for_TDC_pulsations` in `star/private/tdc_hydro_support.f90:37-499`).
///
/// # Errors
/// Returns [`StarError`] if `TDC_hydro_nz > nz`, surface BC or anchor lookup
/// fails, interpolation fails, radii become non-monotonic, or QHSE inversion
/// fails.
pub fn remesh_for_tdc_pulsations(
    model: &mut StarModel,
    ctrl: &TdcRemeshControls,
) -> Result<(), StarError> {
    let nz_old = model.nz;
    let nz = ctrl.tdc_hydro_nz;
    if nz == nz_old {
        return Ok(());
    }
    if nz > nz_old {
        return Err(StarError::InvalidInput(format!(
            "remesh_for_TDC_pulsations cannot increase nz ({nz} > {nz_old})"
        )));
    }
    setvars2(model)?;
    let _ = set_phot_info(model);
    let (p_surf, _t_surf) = get_pt_surf2(model)?;
    let (xm_old, xm_mid_old) = set_xm_old2(model, nz_old);
    let xm_anchor =
        find_xm_anchor2(model, nz_old, &xm_old, ctrl.tdc_hydro_t_anchor)?;

    let old_xh = model.xh.clone();
    let old_xa = model.xa.clone();
    let nvar_old = model.layout.nvar_hydro;
    let species = model.species;

    let mut next = model.clone();
    next.resize_zones(nz);
    let (xm, xm_mid) = set_xm_new2(&mut next, xm_anchor, ctrl)?;
    let i_lnr = next.layout.i_lnr;
    let i_lum = next.layout.i_lum;
    let i_lnt = next.layout.i_lnt;
    let i_v = next.layout.i_v;
    // `tdc_hydro_support.o`: `maxsd 0x48(%rbx), %xmm0` with `dst = 1.0`.
    let ln_r_center = spyres_math::log(f_max_mesa(1.0, next.r_center));
    let l_center = next.l_center;
    let v_center = next.v_center;

    interpolate1_face_val2(
        &mut next,
        &old_xh,
        nz_old,
        nvar_old,
        &xm_old,
        &xm,
        i_lnr,
        ln_r_center,
    )?;
    check_new_lnr2(&mut next)?;
    interpolate1_face_val2(
        &mut next, &old_xh, nz_old, nvar_old, &xm_old, &xm, i_lum, l_center,
    )?;
    if let Some(iv) = i_v {
        interpolate1_face_val2(
            &mut next, &old_xh, nz_old, nvar_old, &xm_old, &xm, iv, v_center,
        )?;
    }
    set_new_lnd2(&mut next)?;
    interpolate1_cell_val2(
        &mut next,
        &old_xh,
        nz_old,
        nvar_old,
        &xm_mid_old,
        &xm_mid,
        i_lnt,
    )?;
    for j in 0..species {
        interpolate1_xa2(
            &mut next,
            &old_xa,
            nz_old,
            species,
            &xm_mid_old,
            &xm_mid,
            j,
        )?;
    }
    rescale_xa2(&mut next);
    revise_lnt_for_qhse2(&mut next, p_surf)?;
    for k in 0..nz {
        set_hp_face2(&mut next, k, ctrl.use_mass_interp_face_values)?;
    }
    *model = next;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::state::star_ad::{StarAdExt, StarAdOrder1};

    fn sample_remesh_model(nz: usize) -> StarModel {
        let mut model = StarModel::new(
            nz,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.use_simple_es_for_kap = true;
        }).unwrap();
        model.chem_id = vec![1];
        model.mstar = 2.0e33;
        model.m_center = 0.0;
        model.xmstar = model.mstar;
        model.r_center = 1.0e8;
        model.l_center = 0.0;
        model.dt = 100.0;
        model.aux.resize(nz, 1);
        model.aux.rsp.resize(nz);
        let nvar = model.layout.nvar_hydro;
        let i_lnd = model.layout.i_lnd;
        let i_lnt = model.layout.i_lnt;
        let i_lnr = model.layout.i_lnr;
        let i_lum = model.layout.i_lum;
        for k in 0..nz {
            let frac_out = (k as f64) / (nz as f64);
            model.dm[k] = model.xmstar / (nz as f64);
            model.dq[k] = 1.0 / (nz as f64);
            model.q[k] = 1.0 - frac_out;
            model.m[k] = model.q[k] * model.xmstar;
            model.m_grav[k] = model.m[k];
            model.cgrav[k] = 6.67430e-8;
            model.r[k] = 5.0e11 * (1.0 - 0.8 * frac_out);
            model.ln_r[k] = spyres_math::log(model.r[k]);
            model.aux.r_start[k] = 0.99 * model.r[k];
            model.t[k] = 5.0e3 + 2.0e4 * frac_out;
            model.ln_t[k] = spyres_math::log(model.t[k]);
            model.rho[k] = 1.0e-7 + 1.0e-4 * frac_out;
            model.lnd[k] = spyres_math::log(model.rho[k]);
            model.peos[k] = 1.0e4 + 1.0e8 * frac_out;
            model.ln_peos[k] = spyres_math::log(model.peos[k]);
            model.opacity[k] = 0.34;
            model.zbar[k] = 1.0;
            model.abar[k] = 1.0;
            model.lum[k] = 1.0e34;
            model.v[k] = 1.0e3;
            model.v_start[k] = 0.9e3;
            model.u[k] = 1.0e3;
            model.u_start[k] = 0.9e3;
            model.aux.dxh_lnd[k] = 0.01;
            model.aux.u_face_ad[k] =
                StarAdOrder1::from_dlnd_dlnt_00(1.0e3, 0.1, 0.2);
            model.aux.u_face_start[k] = 0.9e3;
            model.xa[k] = 1.0;
            model.xh[k * nvar + i_lnd] = model.lnd[k];
            model.xh[k * nvar + i_lnt] = model.ln_t[k];
            model.xh[k * nvar + i_lnr] = model.ln_r[k];
            model.xh[k * nvar + i_lum] = model.lum[k];
        }
        model.set_xqs().expect("set_xqs");
        model.set_dm_bar();
        model
    }

    #[test]
    fn test_rho_form_d_v_div_r_variants() {
        let mut model = sample_remesh_model(4);
        let c = compute_rho_form_of_d_v_div_r(&model, 1);
        assert!(c.val.is_finite());
        assert!(c.d1[I33_V_00] != 0.0);

        let f0 = compute_rho_form_of_d_v_div_r_face(&model, 0, false).unwrap();
        let f1 = compute_rho_form_of_d_v_div_r_face(&model, 1, true).unwrap();
        assert!(f0.val.is_finite() && f1.val.is_finite());

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.using_velocity_time_centering = true;
        }).unwrap();
        let otc = compute_rho_form_of_d_v_div_r_face_opt_time_center(
            &model, 1, false,
        )
        .unwrap();
        assert!(otc.val.is_finite());

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.u_flag = true;
        }).unwrap();
        let uc = compute_rho_form_of_d_v_div_r(&model, 1);
        let uotc =
            compute_rho_form_of_d_v_div_r_face_opt_time_center(&model, 1, true)
                .unwrap();
        assert!(uc.val.is_finite() && uotc.val.is_finite());
    }

    #[test]
    fn test_tdc_remesh_helpers_and_full_remesh() {
        let mut model = sample_remesh_model(12);
        let (xm_old, xm_mid_old) = set_xm_old2(&model, 12);
        assert_eq!(xm_old.len(), 13);
        assert_eq!(xm_mid_old.len(), 12);

        let xm_anchor = find_xm_anchor2(&model, 12, &xm_old, 11.0e3).unwrap();
        assert!(xm_anchor > 0.0 && xm_anchor < model.xmstar);

        let ctrl = TdcRemeshControls {
            tdc_hydro_nz: 8,
            tdc_hydro_nz_outer: 4,
            tdc_hydro_t_anchor: 11.0e3,
            tdc_hydro_dq_1_factor: 2.0,
            log_core_zoning: false,
            use_mass_interp_face_values: false,
        };

        let mut next = model.clone();
        next.resize_zones(8);
        let (xm, xm_mid) = set_xm_new2(&mut next, xm_anchor, &ctrl).unwrap();
        assert_eq!(xm.len(), 9);
        assert_eq!(xm_mid.len(), 8);
        assert!((next.dq.iter().take(8).sum::<f64>() - 1.0).abs() < 1e-12);

        let ctrl_log = TdcRemeshControls {
            log_core_zoning: true,
            ..ctrl
        };
        let mut next_log = model.clone();
        next_log.resize_zones(8);
        set_xm_new2(&mut next_log, xm_anchor, &ctrl_log).unwrap();
        assert!((next_log.dq.iter().take(8).sum::<f64>() - 1.0).abs() < 1e-12);

        model.xa.fill(2.0);
        rescale_xa2(&mut model);
        assert!((model.xa[0] - 1.0).abs() < 1e-14);

        let mut model_remesh = sample_remesh_model(12);
        remesh_for_tdc_pulsations(&mut model_remesh, &ctrl).unwrap();
        assert_eq!(model_remesh.nz, 8);
        assert!(model_remesh
            .aux
            .rsp
            .hp_face
            .iter()
            .all(|v| v.is_finite() && *v > 0.0));
        // Upstream bug #1303 check: `lnPeos[k]` equals `log10(Peos[k]) / LN10`.
        assert!(
            (model_remesh.ln_peos[0]
                - spyres_math::log10(model_remesh.peos[0]) / LN10)
                .abs()
                < 1e-13
        );
    }
}
