// SPDX-License-Identifier: GPL-3.0-or-later
//! TDC eddy-viscosity terms for `v_flag` and `u_flag` hydrodynamics
//! (`star/private/tdc_hydro.f90`): the face eddy-viscosity energy divided by
//! the convective velocity `Chi/w` (`compute_Chi_div_w_face`), the turbulent
//! dissipation `Eq/w` (`compute_tdc_Eq_div_w_face`), the turbulent viscous
//! accelerations `Uq` (`compute_tdc_Uq_face` for `v_flag`,
//! `compute_tdc_Uq_dm_cell` for `u_flag`), and `set_viscosity_vars_TDC`.
//!
//! Faces and cells use 0-based `k` here; upstream's 1-based `k` is `k + 1`.
//!
//! `TDC_use_density_form_for_eddy_viscosity` selects the density forms of
//! `d(v/r)/dr` (`tdc_hydro.f90:179-185,252-258,326-331,491-576`),
//! `TDC_alpha_M_use_explicit_mlt_vc_in_momentum_equation` the start-of-step
//! `mlt_vc_old` for `w` (`tdc_hydro.f90:189-203,282-288,339-345,415-428`),
//! `TDC_hydro_use_mass_interp_face_values` the face weights of
//! `get_TDC_alfa_beta_face_weights`, and `use_rsp_form_of_scale_height` the
//! RSP form of the face scale height (`star/private/star_utils.f90:4001-4004,
//! 4028-4030`).

use spyres_const::{PI, SQRT_2_DIV_3};
use spyres_turb::MltOption;

use crate::controls::StarError;
use crate::hydro::momentum::{
    wrap_d_00, wrap_d_m1, wrap_peos_00, wrap_peos_m1,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LNR_00, I_LNR_M1, I_LNR_P1, I_V_00,
    I_V_M1, I_V_P1,
};
use spyres_utils::nan::UNSET_LOCAL_REAL_64;

/// Switches `s% MLT_option` at the start of a step's first try: with
/// `steps_before_use_TDC > 0` outside a relax, `do_step_part1` sets it to
/// `TDC` once `model_number >= steps_before_use_TDC` and to `Cox` before
/// (`star/private/evolve.f90:390-396`). Callers run it after
/// `prepare_for_new_step` and before `prepare_for_new_try` advances
/// `model_number`. The value persists, as upstream's does: a relax keeps the
/// last value set (and `relax.f90:3995-3996` turns `TDC` into `Cox` for its
/// duration), and at load the inlist value is in force.
pub(crate) fn set_mlt_option_for_new_step(model: &mut StarModel) {
    if !model.aux.doing_relax && model.controls.steps_before_use_tdc > 0 {
        let next_mlt = if (model.model_number as isize)
            >= model.controls.steps_before_use_tdc
        {
            MltOption::Tdc
        } else {
            MltOption::Cox
        };
        model.with_internal_controls_diff(
            "evolve:MLT_option:l390",
            "star/private/evolve.f90:390-396",
            |c| c.mlt_option = next_mlt,
        );
    }
}

/// `r_start` must cover every zone whenever the velocity time-centred
/// wrappers read `s% r_start(k)`; a missing or short array has no upstream
/// value. Checked by [`set_viscosity_vars_tdc`], which `set_hydro_vars` runs
/// under the same conditions as every TDC term of the equations and before
/// `do1_mlt_2` (`star/private/hydro_vars.f90:602-610`).
fn check_r_start(model: &StarModel) -> Result<(), StarError> {
    if time_centered(model) && model.aux.r_start.len() < model.nz {
        return Err(StarError::MicrophysicsError(format!(
            "TDC velocity time centring needs r_start for every zone \
             (`star/private/auto_diff_support.f90:1121-1152`), but \
             r_start has {} entries for nz = {}",
            model.aux.r_start.len(),
            model.nz
        )));
    }
    Ok(())
}

/// Upstream's `k > s% nz - s% TDC_num_innermost_cells_forced_nonturbulent`
/// (`star/private/tdc_hydro.f90:174,256,321,368,404`, `real(dp)` comparison)
/// for 0-based `k`.
fn in_forced_inner(model: &StarModel, k: usize) -> bool {
    ((k + 1) as f64)
        > (model.nz as f64)
            - model
                .controls
                .mix_wind
                .tdc_num_innermost_cells_forced_nonturbulent
}

/// Upstream's `k <= s% TDC_num_outermost_cells_forced_nonturbulent`
/// (`star/private/tdc_hydro.f90:173,367,403`, `real(dp)` comparison) for
/// 0-based `k`.
fn in_forced_outer(model: &StarModel, k: usize) -> bool {
    ((k + 1) as f64)
        <= model
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent
}

/// `ALFAM_ALFA` (`star/private/tdc_hydro.f90:166-171,249-254`).
fn alfam_alfa(model: &StarModel) -> f64 {
    if model.controls.mlt_option == MltOption::Tdc && !model.controls.rsp2_flag
    {
        model.controls.tdc_alpha_m * model.controls.mixing_length_alpha
    } else {
        0.0
    }
}

/// `velocity time centering` as the `wrap_opt_time_center_*` wrappers test
/// it (`s% using_velocity_time_centering`,
/// `star/private/auto_diff_support.f90:1121-1256`).
fn time_centered(model: &StarModel) -> bool {
    model.controls.using_velocity_time_centering
}

/// `s% r_start(k)`; [`check_r_start`] guarantees `k < r_start.len()`.
fn r_start(model: &StarModel, k: usize) -> f64 {
    model.aux.r_start[k]
}

/// `wrap_r_m1` (`star/private/auto_diff_support.f90:911-920`).
pub fn wrap_r_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out = StarAdOrder1::ZERO;
    if k > 0 {
        out.val = model.r[k - 1];
        out.d1[I_LNR_M1] = model.r[k - 1];
    }
    out
}

/// `wrap_r_00` (`star/private/auto_diff_support.f90:922-929`).
pub fn wrap_r_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out = StarAdOrder1::ZERO;
    out.val = model.r[k];
    out.d1[I_LNR_00] = model.r[k];
    out
}

/// `wrap_r_p1` (`star/private/auto_diff_support.f90:931-942`).
pub fn wrap_r_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out = StarAdOrder1::ZERO;
    if k + 1 < model.nz {
        out.val = model.r[k + 1];
        out.d1[I_LNR_P1] = model.r[k + 1];
    } else {
        out.val = model.r_center;
    }
    out
}

/// `wrap_v_00` (`star/private/auto_diff_support.f90:1090-1101`): returns
/// `wrap_u_face_00` when `u_flag` is set, otherwise `v(k)`.
pub fn wrap_v_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    if model.controls.u_flag {
        return model.aux.u_face_ad[k];
    }
    StarAdOrder1::variable(model.v[k], I_V_00)
}

/// `wrap_v_m1` (`star/private/auto_diff_support.f90:1075-1088`): returns
/// `wrap_u_face_m1` when `u_flag` is set, otherwise `v(k - 1)`.
pub fn wrap_v_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if model.controls.u_flag {
        return if k > 0 {
            model.aux.u_face_ad[k - 1].shift_m1()
        } else {
            StarAdOrder1::ZERO
        };
    }
    if k > 0 {
        StarAdOrder1::variable(model.v[k - 1], I_V_M1)
    } else {
        StarAdOrder1::ZERO
    }
}

/// `wrap_v_p1` (`star/private/auto_diff_support.f90:1103-1119`): returns
/// `wrap_u_face_p1` when `u_flag` is set, otherwise `v(k + 1)` or `v_center`.
pub fn wrap_v_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if model.controls.u_flag {
        return if k + 1 < model.nz {
            model.aux.u_face_ad[k + 1].shift_p1()
        } else {
            StarAdOrder1::ZERO
        };
    }
    if k + 1 < model.nz {
        StarAdOrder1::variable(model.v[k + 1], I_V_P1)
    } else {
        StarAdOrder1::constant(model.v_center)
    }
}

/// `wrap_u_00` (`star/private/auto_diff_support.f90:1215-1222`).
pub fn wrap_u_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::variable(model.u[k], I_V_00)
}

/// `wrap_u_m1` (`star/private/auto_diff_support.f90:1204-1213`).
pub fn wrap_u_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k > 0 {
        StarAdOrder1::variable(model.u[k - 1], I_V_M1)
    } else {
        StarAdOrder1::ZERO
    }
}

/// `wrap_opt_time_center_r_m1` (`auto_diff_support.f90:1121-1129`).
pub fn otc_r_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r_tc = wrap_r_m1(model, k);
    if time_centered(model) && k > 0 {
        0.5 * (r_tc + r_start(model, k - 1))
    } else {
        r_tc
    }
}

/// `wrap_opt_time_center_r_00` (`auto_diff_support.f90:1131-1138`).
pub fn otc_r_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r_tc = wrap_r_00(model, k);
    if time_centered(model) {
        0.5 * (r_tc + r_start(model, k))
    } else {
        r_tc
    }
}

/// `wrap_opt_time_center_r_p1` (`auto_diff_support.f90:1140-1152`).
pub fn otc_r_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r_tc = wrap_r_p1(model, k);
    if !time_centered(model) {
        r_tc
    } else if k + 1 < model.nz {
        0.5 * (r_tc + r_start(model, k + 1))
    } else {
        0.5 * (r_tc + model.r_center)
    }
}

/// `wrap_opt_time_center_v_m1` (`auto_diff_support.f90:1154-1169`).
pub fn otc_v_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    let v_tc = wrap_v_m1(model, k);
    if time_centered(model) {
        let start = if model.controls.v_flag {
            model.v_start[k - 1]
        } else {
            model.aux.u_face_start[k - 1]
        };
        0.5 * (v_tc + start)
    } else {
        v_tc
    }
}

/// `wrap_opt_time_center_v_00` (`auto_diff_support.f90:1171-1185`).
pub fn otc_v_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let v_tc = wrap_v_00(model, k);
    if time_centered(model) {
        let start = if model.controls.v_flag {
            model.v_start[k]
        } else {
            model.aux.u_face_start[k]
        };
        0.5 * (v_tc + start)
    } else {
        v_tc
    }
}

/// `wrap_opt_time_center_v_p1` (`auto_diff_support.f90:1187-1202`):
/// zero at the innermost cell, not `v_center`.
pub fn otc_v_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k + 1 == model.nz {
        return StarAdOrder1::ZERO;
    }
    let v_tc = wrap_v_p1(model, k);
    if time_centered(model) {
        let start = if model.controls.v_flag {
            model.v_start[k + 1]
        } else {
            model.aux.u_face_start[k + 1]
        };
        0.5 * (v_tc + start)
    } else {
        v_tc
    }
}

/// `wrap_opt_time_center_u_m1` (`auto_diff_support.f90:1238-1247`).
pub fn otc_u_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    let v_tc = wrap_u_m1(model, k);
    if time_centered(model) {
        0.5 * (v_tc + model.u_start[k - 1])
    } else {
        v_tc
    }
}

/// `wrap_opt_time_center_u_00` (`auto_diff_support.f90:1249-1256`).
pub fn otc_u_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let v_tc = wrap_u_00(model, k);
    if time_centered(model) {
        0.5 * (v_tc + model.u_start[k])
    } else {
        v_tc
    }
}

/// `get_TDC_alfa_beta_face_weights` (`star/private/tdc_hydro.f90:91-104`):
/// `face_value = alfa*cell_value(k) + beta*cell_value(k-1)`. With
/// `TDC_hydro_use_mass_interp_face_values`,
/// `alfa = dq(k-1)/(dq(k-1) + dq(k))` and `beta = 1 - alfa`; otherwise
/// `alfa = beta = 0.5`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] at the surface face, where upstream
/// stops with `mesa_error` (`:96`).
pub fn get_tdc_alfa_beta_face_weights(
    model: &StarModel,
    k: usize,
) -> Result<(f64, f64), StarError> {
    if k == 0 {
        return Err(StarError::InvalidInput(String::from(
            "bad k==1 for get_TDC_alfa_beta_face_weights (star/private/tdc_hydro.f90:96)",
        )));
    }
    Ok(tdc_face_weights(model, k))
}

/// The `k >= 2` (1-based) branches of `get_TDC_alfa_beta_face_weights`
/// (`star/private/tdc_hydro.f90:97-103`); `k` must be at least 1.
fn tdc_face_weights(model: &StarModel, k: usize) -> (f64, f64) {
    if model.controls.tdc_hydro_use_mass_interp_face_values {
        let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
        (alfa, 1.0 - alfa)
    } else {
        (0.5, 0.5)
    }
}

/// `get_rho_face` (`star/private/star_utils.f90:3785-3796`).
fn get_rho_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return wrap_d_00(model, k);
    }
    let (alfa, beta) = model.interior_face_weights(k);
    alfa * wrap_d_00(model, k) + beta * wrap_d_m1(model, k)
}

/// `get_Peos_face` (`star/private/star_utils.f90:3846-3857`).
fn get_peos_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return wrap_peos_00(model, k);
    }
    let (alfa, beta) = model.interior_face_weights(k);
    alfa * wrap_peos_00(model, k) + beta * wrap_peos_m1(model, k)
}

/// `get_scale_height_face` (`star/private/star_utils.f90:3993-4018`).
///
/// With `use_rsp_form_of_scale_height` and `alt_scale_height_flag` together,
/// upstream reads the `auto_diff` locals `P` and `rho`, which the RSP branch
/// leaves unset (undefined, #169). `do1_mlt_2` returns an explicit error for
/// that combination on every face before any TDC term is evaluated
/// (`get_scale_height_face` runs ahead of every early return,
/// `star/private/turb_info.f90:120-122`), and so does
/// [`set_viscosity_vars_tdc`]. No value is formed for the unset locals
/// here either: the public TDC functions that reach this return the same
/// error (#1606, #1989).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] with `use_rsp_form_of_scale_height`,
/// `alt_scale_height_flag` and `k >= 1`.
pub(crate) fn get_scale_height_face(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let g = model.cgrav[k];
    let grav = g * model.m_grav[k] / wrap_r_00(model, k).pow2();
    let use_rsp = model.controls.use_rsp_form_of_scale_height && k > 0;
    let (mut scale_height, p_rho) = if use_rsp {
        // `:4001-4004`.
        let (alfa, beta) = model.interior_face_weights(k);
        (
            (alfa * wrap_peos_00(model, k) / wrap_d_00(model, k)
                + beta * wrap_peos_m1(model, k) / wrap_d_m1(model, k))
                / grav,
            None,
        )
    } else {
        let p = get_peos_face(model, k);
        let rho = get_rho_face(model, k);
        (p / (grav * rho), Some((p, rho)))
    };
    if model.controls.mix_wind.alt_scale_height_flag {
        let Some((p, rho)) = p_rho else {
            return Err(StarError::InvalidInput(String::from(
                "get_scale_height_face: alt_scale_height_flag with \
                 use_rsp_form_of_scale_height reads the unset locals P and \
                 rho (star/private/star_utils.f90:4004, 4012; #169, #1989)",
            )));
        };
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2.val < scale_height.val {
            scale_height = scale_height2;
        }
    }
    Ok(scale_height)
}

/// `wrap_Hp_cell` (`star/private/tdc_hydro.f90:107-118`), which is all of
/// `Hp_cell_for_Chi` (`:120-148` returns before its other branch). Upstream
/// tests `k+1 < s% nz` with 1-based `k`, so the cell next to the innermost
/// has no `p1` term; that is reproduced.
/// Cell-centered scale height `Hp_cell` (`wrap_Hp_cell` in `star/private/tdc_hydro.f90:366-380`).
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn wrap_hp_cell(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let hp0 = get_scale_height_face(model, k)?;
    let hp1 = if k + 2 < model.nz {
        get_scale_height_face(model, k + 1)?.shift_p1()
    } else {
        StarAdOrder1::ZERO
    };
    Ok(0.5 * (hp0 + hp1))
}

/// `compute_d_v_div_r` for `v_flag` (`star/private/tdc_hydro.f90:449-473`).
pub fn compute_d_v_div_r(model: &StarModel, k: usize) -> StarAdOrder1 {
    let v_00 = wrap_v_00(model, k);
    let v_p1 = wrap_v_p1(model, k);
    let r_00 = wrap_r_00(model, k);
    let mut r_p1 = wrap_r_p1(model, k);
    if r_p1.val == 0.0 {
        r_p1 = StarAdOrder1::constant(1.0);
    }
    v_00 / r_00 - v_p1 / r_p1
}

/// `compute_d_v_div_r_face` (`star/private/tdc_hydro.f90:578-616`).
pub fn compute_d_v_div_r_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    let (v_00, v_m1, mut r_00, mut r_m1) = if model.controls.v_flag {
        (
            0.5 * (wrap_v_00(model, k) + wrap_v_p1(model, k)),
            0.5 * (wrap_v_00(model, k) + wrap_v_m1(model, k)),
            0.5 * (wrap_r_00(model, k) + wrap_r_p1(model, k)),
            0.5 * (wrap_r_00(model, k) + wrap_r_m1(model, k)),
        )
    } else {
        (
            wrap_u_00(model, k),
            wrap_u_m1(model, k),
            wrap_r_00(model, k),
            wrap_r_m1(model, k),
        )
    };
    if r_00.val == 0.0 {
        r_00 = StarAdOrder1::constant(1.0);
    }
    if r_m1.val == 0.0 {
        r_m1 = StarAdOrder1::constant(1.0);
    }
    v_m1 / r_m1 - v_00 / r_00
}

/// `compute_d_v_div_r_opt_time_center_face`
/// (`star/private/tdc_hydro.f90:618-656`).
pub fn compute_d_v_div_r_opt_time_center_face(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    let (v_00, v_m1, mut r_00, mut r_m1) = if model.controls.v_flag {
        (
            0.5 * (otc_v_00(model, k) + otc_v_p1(model, k)),
            0.5 * (otc_v_00(model, k) + otc_v_m1(model, k)),
            0.5 * (otc_r_00(model, k) + otc_r_p1(model, k)),
            0.5 * (otc_r_00(model, k) + otc_r_m1(model, k)),
        )
    } else {
        (
            otc_u_00(model, k),
            otc_u_m1(model, k),
            otc_r_00(model, k),
            otc_r_m1(model, k),
        )
    };
    if r_00.val == 0.0 {
        r_00 = StarAdOrder1::constant(1.0);
    }
    if r_m1.val == 0.0 {
        r_m1 = StarAdOrder1::constant(1.0);
    }
    v_m1 / r_m1 - v_00 / r_00
}

/// `s% okay_to_set_mlt_vc .and.
/// s% TDC_alpha_M_use_explicit_mlt_vc_in_momentum_equation`
/// (`star/private/tdc_hydro.f90:189-190,282-283,339-340,415-416`).
fn explicit_mlt_vc(model: &StarModel) -> bool {
    model.aux.okay_to_set_mlt_vc
        && model
            .controls
            .tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation
}

/// `w_00` at face `k`: `mlt_vc_old(k)/sqrt_2_div_3` with the explicit
/// option, else `mlt_vc_ad(k)/sqrt_2_div_3`
/// (`star/private/tdc_hydro.f90:282-288,339-345,415-420`).
fn w_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    if explicit_mlt_vc(model) {
        StarAdOrder1::constant(model.aux.mlt_vc_old[k] / SQRT_2_DIV_3)
    } else {
        model.mlt_vc_ad[k] / SQRT_2_DIV_3
    }
}

/// `0.5*(dm(k) + dm(k-1))`, or `0.5*dm(k)` at the surface face
/// (`star/private/tdc_hydro.f90:261-265,333-337`).
fn dmbar(model: &StarModel, k: usize) -> f64 {
    if k >= 1 {
        0.5 * (model.dm[k] + model.dm[k - 1])
    } else {
        0.5 * model.dm[k]
    }
}

/// `wrap_dxh_lnd` (`star/private/auto_diff_support.f90:350-357`).
fn wrap_dxh_lnd(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::variable(model.aux.dxh_lnd[k], I_LND_00)
}

/// `compute_rho_form_of_d_v_div_r` (`star/private/tdc_hydro.f90:491-518`):
/// `-dm/(4 pi rho)*(dlnrho/dt/r^3 + 3 v/r^4)` in cell `k`, $\mathrm{s^{-1}}$.
#[must_use]
pub fn compute_rho_form_of_d_v_div_r(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    let r_cell = 0.5 * (wrap_r_00(model, k) + wrap_r_p1(model, k));
    let rho_cell = wrap_d_00(model, k);
    let v_cell = if model.controls.u_flag {
        wrap_u_00(model, k)
    } else {
        0.5 * (wrap_v_00(model, k) + wrap_v_p1(model, k))
    };
    let dlnrho_dt = wrap_dxh_lnd(model, k) / model.dt;
    let dm_cell = model.dm[k];
    -(dm_cell / (4.0 * PI * rho_cell)
        * (dlnrho_dt / r_cell.pow3() + 3.0 * v_cell / r_cell.pow4()))
}

/// The face density forms (`star/private/tdc_hydro.f90:520-576`): the plain
/// one, or with `time_center` the `wrap_opt_time_center` radius and
/// velocity.
fn rho_form_of_d_v_div_r_face(
    model: &StarModel,
    k: usize,
    time_center: bool,
) -> StarAdOrder1 {
    let r_face = if time_center {
        otc_r_00(model, k)
    } else {
        wrap_r_00(model, k)
    };
    let rho_face = get_rho_face(model, k);
    let v_face = if time_center {
        otc_v_00(model, k)
    } else {
        wrap_v_00(model, k)
    };
    let (dm_bar, dlnrho_dt) = if k >= 1 {
        // `get_TDC_alfa_beta_face_weights` at `k >= 2` (1-based).
        let (alfa, beta) = tdc_face_weights(model, k);
        (
            0.5 * (model.dm[k] + model.dm[k - 1]),
            (alfa * wrap_dxh_lnd(model, k)
                + beta * wrap_dxh_lnd(model, k - 1).shift_m1())
                / model.dt,
        )
    } else {
        (0.5 * model.dm[k], 0.5 * wrap_dxh_lnd(model, k) / model.dt)
    };
    -(dm_bar / (4.0 * PI * rho_face)
        * (dlnrho_dt / r_face.pow3() + 3.0 * v_face / r_face.pow4()))
}

/// `compute_rho_form_of_d_v_div_r_face` (`star/private/tdc_hydro.f90:520-547`).
#[must_use]
pub fn compute_rho_form_of_d_v_div_r_face(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    rho_form_of_d_v_div_r_face(model, k, false)
}

/// `compute_rho_form_of_d_v_div_r_face_opt_time_center`
/// (`star/private/tdc_hydro.f90:549-576`).
#[must_use]
pub fn compute_rho_form_of_d_v_div_r_face_opt_time_center(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    rho_form_of_d_v_div_r_face(model, k, true)
}

/// `compute_Chi_cell` (`star/private/tdc_hydro.f90:150-231`): cell
/// eddy-viscosity energy in $\mathrm{erg}$. Upstream stores nothing here.
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_chi_cell(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let alfam_alfa = alfam_alfa(model);
    if alfam_alfa == 0.0
        || in_forced_outer(model, k)
        || in_forced_inner(model, k)
    {
        return Ok(StarAdOrder1::ZERO);
    }
    let hp_cell = wrap_hp_cell(model, k)?;
    let d_v_div_r = if model.controls.tdc_use_density_form_for_eddy_viscosity {
        compute_rho_form_of_d_v_div_r(model, k)
    } else {
        compute_d_v_div_r(model, k)
    };
    // `:189-203`.
    let w_00 = match (k + 1 < model.nz, explicit_mlt_vc(model)) {
        (true, true) => StarAdOrder1::constant(
            0.5 * (model.aux.mlt_vc_old[k] + model.aux.mlt_vc_old[k + 1])
                / SQRT_2_DIV_3,
        ),
        (true, false) => {
            0.5 * (model.mlt_vc_ad[k] + model.mlt_vc_ad[k + 1].shift_p1())
                / SQRT_2_DIV_3
        }
        (false, true) => {
            StarAdOrder1::constant(0.5 * model.aux.mlt_vc_old[k] / SQRT_2_DIV_3)
        }
        (false, false) => 0.5 * model.mlt_vc_ad[k] / SQRT_2_DIV_3,
    };
    let d_00 = wrap_d_00(model, k);
    let f = (16.0 / 3.0) * PI * alfam_alfa / model.dm[k];
    let rho2 = d_00.pow2();
    let r_00 = wrap_r_00(model, k);
    let r_p1 = wrap_r_p1(model, k);
    let r6_cell = 0.5 * (r_00.pow6() + r_p1.pow6());
    Ok(f * rho2 * r6_cell * d_v_div_r * hp_cell * w_00)
}

/// `compute_Chi_div_w_face` (`star/private/tdc_hydro.f90:234-309`): face
/// eddy-viscosity energy divided by the convective velocity,
/// $\mathrm{erg\,s\,cm^{-1}}$. Also returns `Chi_face*w_00`, which upstream
/// stores in `s% Chi_ad(k)` (and its value in `s% Chi(k)`).
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_chi_div_w_face(
    model: &StarModel,
    k: usize,
) -> Result<(StarAdOrder1, StarAdOrder1), StarError> {
    let alfam_alfa = alfam_alfa(model);
    let chi_face = if alfam_alfa == 0.0 || in_forced_inner(model, k) {
        StarAdOrder1::ZERO
    } else {
        let hp_face = get_scale_height_face(model, k)?;
        let d_v_div_r =
            if model.controls.tdc_use_density_form_for_eddy_viscosity {
                rho_form_of_d_v_div_r_face(model, k, false)
            } else {
                compute_d_v_div_r_face(model, k)
            };
        let dmbar = dmbar(model, k);
        let d_00 = get_rho_face(model, k);
        let f = (16.0 / 3.0) * PI * alfam_alfa / dmbar;
        let rho2 = d_00.pow2();
        let r6_face = wrap_r_00(model, k).pow6();
        f * rho2 * r6_face * d_v_div_r * hp_face
    };
    let chi_out = chi_face * w_face(model, k);
    Ok((chi_face, chi_out))
}

/// `compute_tdc_Eq_div_w_face` (`star/private/tdc_hydro.f90:311-355`):
/// turbulent dissipation divided by the convective velocity at face `k`,
/// $\mathrm{erg\,g^{-1}\,s^{-1}}\,(\mathrm{cm^{-1}\,s})$. Also returns
/// `Eq_face*w_00`, which upstream stores in `s% Eq_ad(k)` (and its value
/// in `s% Eq(k)`) for output.
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_tdc_eq_div_w_face(
    model: &StarModel,
    k: usize,
) -> Result<(StarAdOrder1, StarAdOrder1), StarError> {
    let (eq_face, eq_out, _) = compute_tdc_eq_div_w_face_with_chi(model, k)?;
    Ok((eq_face, eq_out))
}

/// [`compute_tdc_eq_div_w_face`], also returning the `Chi_face*w_00` that
/// its `compute_Chi_div_w_face` call stores in `s% Chi_ad(k)`
/// (`star/private/tdc_hydro.f90:324, 290-291`); `None` when the zero branch
/// (`:320-322`) skips that call.
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_tdc_eq_div_w_face_with_chi(
    model: &StarModel,
    k: usize,
) -> Result<(StarAdOrder1, StarAdOrder1, Option<StarAdOrder1>), StarError> {
    let (eq_face, chi_out) = if model.controls.mixing_length_alpha == 0.0
        || in_forced_inner(model, k)
    {
        (StarAdOrder1::ZERO, None)
    } else {
        let (chi_face, chi_out) = compute_chi_div_w_face(model, k)?;
        let d_v_div_r =
            if model.controls.tdc_use_density_form_for_eddy_viscosity {
                rho_form_of_d_v_div_r_face(model, k, true)
            } else {
                compute_d_v_div_r_opt_time_center_face(model, k)
            };
        let dmbar = dmbar(model, k);
        (4.0 * PI * chi_face * d_v_div_r / dmbar, Some(chi_out))
    };
    let eq_out = eq_face * w_face(model, k);
    Ok((eq_face, eq_out, chi_out))
}

/// `compute_tdc_Uq_face` for `v_flag` (`star/private/tdc_hydro.f90:358-392`):
/// turbulent viscous acceleration at face `k`, $\mathrm{cm\,s^{-2}}$.
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_tdc_uq_face(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if model.controls.mixing_length_alpha == 0.0
        || in_forced_outer(model, k)
        || in_forced_inner(model, k)
    {
        return Ok(StarAdOrder1::ZERO);
    }
    let r_00 = otc_r_00(model, k);
    let chi_00 = compute_chi_cell(model, k)?;
    let chi_m1 = if k > 0 {
        compute_chi_cell(model, k - 1)?.shift_m1()
    } else {
        StarAdOrder1::ZERO
    };
    Ok(4.0 * PI * (chi_m1 - chi_00) / (r_00 * model.dm_bar[k]))
}

/// `compute_tdc_Uq_dm_cell` for `u_flag` (`star/private/tdc_hydro.f90:395-445`):
/// `Uq*dm` in cell `k`, a force in dyn; the momentum equation divides by
/// `dm` (`star/private/hydro_riemann.f90:127-136`).
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn compute_tdc_uq_dm_cell(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if model.controls.mixing_length_alpha == 0.0
        || in_forced_outer(model, k)
        || in_forced_inner(model, k)
    {
        return Ok(StarAdOrder1::ZERO);
    }
    let r_00 = otc_r_00(model, k);
    let r_p1 = otc_r_p1(model, k);
    let r_cell = 0.5 * (r_00 + r_p1);
    let w_00 = w_face(model, k);
    let chi_00 = compute_chi_div_w_face(model, k)?.0 * w_00;
    let chi_p1 = if k + 1 < model.nz {
        // `:424-429`.
        let w_p1 = if explicit_mlt_vc(model) {
            StarAdOrder1::constant(model.aux.mlt_vc_old[k + 1] / SQRT_2_DIV_3)
        } else {
            model.mlt_vc_ad[k + 1].shift_p1() / SQRT_2_DIV_3
        };
        compute_chi_div_w_face(model, k + 1)?.0.shift_p1() * w_p1
    } else {
        StarAdOrder1::ZERO
    };
    Ok(4.0 * PI * (chi_00 - chi_p1) / r_cell)
}

/// `Eq_ad` of the energy equation's TDC branch
/// (`star/private/hydro_energy.f90:268-277`):
/// `0.5*(Eq_div_w(k)*mlt_vc_ad(k) + shift_p1(Eq_div_w(k+1))*shift_p1(mlt_vc_ad(k+1)))/sqrt_2_div_3`,
/// with only the first term at the innermost cell.
///
/// # Errors
/// As `get_scale_height_face`: [`StarError::InvalidInput`] with
/// `use_rsp_form_of_scale_height` and `alt_scale_height_flag` (#1989).
pub fn tdc_energy_eq_ad(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let eq_00 = compute_tdc_eq_div_w_face(model, k)?.0;
    Ok(if k + 1 < model.nz {
        let eq_p1 = compute_tdc_eq_div_w_face(model, k + 1)?.0.shift_p1();
        0.5 * (eq_00 * model.mlt_vc_ad[k]
            + eq_p1 * model.mlt_vc_ad[k + 1].shift_p1())
            / SQRT_2_DIV_3
    } else {
        0.5 * eq_00 * model.mlt_vc_ad[k] / SQRT_2_DIV_3
    })
}

/// `get_scale_height_face_val` (`star/private/star_utils.f90:4021-4046`).
/// The RSP branch (`:4027-4029`) leaves the real locals `P` and `rho`
/// unset; `-finit-real=snan` gives them `7FF4000000000000` (#1491), so
/// with `alt_scale_height_flag` the `scale_height2 < scale_height` test is
/// false and the RSP value stands.
fn get_scale_height_face_val(model: &StarModel, k: usize) -> f64 {
    let g = model.cgrav[k];
    let grav = g * model.m_grav[k] / wrap_r_00(model, k).pow2();
    let use_rsp = model.controls.use_rsp_form_of_scale_height && k > 0;
    let (mut scale_height, p, rho) = if use_rsp {
        let (alfa, beta) = model.interior_face_weights(k);
        let unset = f64::from_bits(UNSET_LOCAL_REAL_64);
        (
            (alfa * (model.peos[k] / model.rho[k])
                + beta * (model.peos[k - 1] / model.rho[k - 1]))
                / grav.val,
            unset,
            unset,
        )
    } else {
        let p = get_peos_face(model, k).val;
        let rho = get_rho_face(model, k).val;
        (p / (grav.val * rho), p, rho)
    };
    if model.controls.mix_wind.alt_scale_height_flag {
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2 < scale_height {
            scale_height = scale_height2;
        }
    }
    scale_height
}

/// `set_viscosity_vars_TDC` (`star/private/tdc_hydro.f90:40-89`), called
/// from `set_hydro_vars` when `TDC_alpha_M > 0`, `MLT_option = 'TDC'` and
/// neither `RSP2_flag` nor `RSP_flag` (`star/private/hydro_vars.f90:602-610`).
///
/// It fills `Hp_face` where it is not positive, and the output arrays
/// `Chi`, `Chi_ad`, `Eq`, `Eq_ad` and `Uq`. The equations do not read them
/// for TDC (they call the `compute_*` routines directly).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] for a short `mlt_vc_ad` or
/// `r_start`, and [`StarError::InvalidInput`] for
/// `use_rsp_form_of_scale_height` with `alt_scale_height_flag` (#169).
pub fn set_viscosity_vars_tdc(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.rsp.resize(nz);
    if model.aux.eq_ad.len() != nz {
        model.aux.eq_ad.resize(nz, StarAdOrder1::ZERO);
    }
    if !(model.controls.v_flag || model.controls.u_flag) {
        if model.aux.chi_ad.len() != nz {
            model.aux.chi_ad.resize(nz, StarAdOrder1::ZERO);
        }
        for k in 0..nz {
            model.aux.rsp.eq_rsp[k] = 0.0;
            model.aux.eq_ad[k] = StarAdOrder1::ZERO;
            model.aux.chi_ad[k] = StarAdOrder1::ZERO;
            model.aux.rsp.chi_rsp[k] = 0.0;
            model.aux.rsp.uq_rsp[k] = 0.0;
        }
        return Ok(());
    }
    if model.mlt_vc_ad.len() != nz {
        return Err(StarError::MicrophysicsError(format!(
            "set_viscosity_vars_TDC: mlt_vc_ad has {} entries for nz = {nz}",
            model.mlt_vc_ad.len()
        )));
    }
    check_r_start(model)?;
    if model.controls.use_rsp_form_of_scale_height
        && model.controls.mix_wind.alt_scale_height_flag
    {
        // `compute_Chi_div_w_face` calls `get_scale_height_face`, which then
        // reads unset `auto_diff` locals (`star/private/star_utils.f90:
        // 4009-4016`; undefined, #169).
        return Err(StarError::InvalidInput(String::from(
            "set_viscosity_vars_TDC: alt_scale_height_flag with \
             use_rsp_form_of_scale_height reads unset P and rho in \
             get_scale_height_face (star/private/star_utils.f90:4009-4016; #169, #1989)",
        )));
    }
    if model.aux.chi_ad.len() != nz {
        model.aux.chi_ad.resize(nz, StarAdOrder1::ZERO);
    }
    for k in 0..nz {
        if model.aux.rsp.hp_face[k] <= 0.0 {
            model.aux.rsp.hp_face[k] = get_scale_height_face_val(model, k);
        }
    }
    for k in 0..nz {
        // `:75-76`: `compute_Chi_div_w_face` then `compute_tdc_Eq_div_w_face`
        // (which calls it again) each store `Chi(k)` and `Chi_ad(k)`.
        let (_, chi_out) = compute_chi_div_w_face(model, k)?;
        model.aux.rsp.chi_rsp[k] = chi_out.val;
        model.aux.chi_ad[k] = chi_out;
        let (_, eq_out, chi_eq) = compute_tdc_eq_div_w_face_with_chi(model, k)?;
        if let Some(c) = chi_eq {
            model.aux.rsp.chi_rsp[k] = c.val;
            model.aux.chi_ad[k] = c;
        }
        model.aux.rsp.eq_rsp[k] = eq_out.val;
        model.aux.eq_ad[k] = eq_out;
        if model.controls.v_flag {
            model.aux.rsp.uq_rsp[k] = compute_tdc_uq_face(model, k)?.val;
        } else if model.controls.u_flag {
            model.aux.rsp.uq_rsp[k] =
                compute_tdc_uq_dm_cell(model, k)?.val / model.dm[k];
        }
    }
    Ok(())
}
