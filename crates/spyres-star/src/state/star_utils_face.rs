// SPDX-License-Identifier: GPL-3.0-or-later
//! Face interpolation routines of `star/private/star_utils.f90:2046-2060`
//! and `:3785-4089`: mass-weighted face values of cell quantities, as
//! `auto_diff_real_star_order1` ([`StarAdOrder1`]) or as plain values.
//!
//! Face `k` (0-based, upstream's `k - 1`) lies between cell `k - 1` and cell
//! `k`; face 0 is the surface, where each routine returns the cell-0 value.
//! Elsewhere `face = alfa*cell(k) + beta*cell(k-1)` with the weights of
//! [`get_face_weights`].
//!
//! The `wrap_*` helpers here are the `auto_diff_support.f90` wrappers the
//! routines call, with the lanes of [`StarAdOrder1`].

use spyres_const::{CLIGHT, CRAD, LN10, PI};
use spyres_eos::{I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1, I_GRAD_AD};

use crate::controls::StarError;
use crate::hydro::momentum::{
    wrap_d_00, wrap_d_m1, wrap_peos_00, wrap_peos_m1,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_LNR_00, I_L_00};

/// `get_face_weights` (`star/private/star_utils.f90:4063-4071`):
/// `alfa = dq(k-1)/(dq(k-1) + dq(k))`, `beta = 1 - alfa`, so that
/// `face_value(k) = alfa*cell_value(k) + beta*cell_value(k-1)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the surface face `k = 0`, where
/// upstream stops with `mesa_error('bad k==1 for get_face_weights')`
/// (`star_utils.f90:4068`).
pub fn get_face_weights(
    model: &StarModel,
    k: usize,
) -> Result<(f64, f64), StarError> {
    if k == 0 {
        return Err(StarError::InvalidInput(String::from(
            "bad k==1 for get_face_weights (star/private/star_utils.f90:4068)",
        )));
    }
    // `star/private/star_utils.f90:4069-4070` (`star_utils.o:0x1c62` `addsd dq(k-1), dq(k)`):
    // x86 arithmetic NaN -> `0xFFF8000000000000`.
    let alfa = spyres_math::f_div_mesa(
        model.dq[k - 1],
        spyres_math::f_add_mesa(model.dq[k], model.dq[k - 1]),
    );
    let beta = spyres_math::f_sub_mesa(1.0, alfa);
    Ok((alfa, beta))
}

/// Weights for a face `k >= 1`; every caller below handles `k = 0` first.
fn interior_weights(model: &StarModel, k: usize) -> (f64, f64) {
    // `star/private/star_utils.f90:4069-4070` (`star_utils.o:0x1c62` `addsd dq(k-1), dq(k)`):
    // x86 arithmetic NaN -> `0xFFF8000000000000`.
    let alfa = spyres_math::f_div_mesa(
        model.dq[k - 1],
        spyres_math::f_add_mesa(model.dq[k], model.dq[k - 1]),
    );
    (alfa, spyres_math::f_sub_mesa(1.0, alfa))
}

/// `get_face_values` (`star/private/star_utils.f90:2046-2060`): simple
/// interpolation by mass of `v_mid` (`len >= nz`) to the faces, written into
/// `v_face(0..nz)`: `v_face(1) = v_mid(1)` and
/// `v_face(k) = (v_mid(k)*dq(k-1) + v_mid(k-1)*dq(k))/(dq(k-1) + dq(k))`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `v_mid` or `v_face` is shorter
/// than `nz` (a read or write past the array upstream, `#169`). Upstream sets
/// `ierr = 0` and has no other failure.
pub fn get_face_values(
    model: &StarModel,
    v_mid: &[f64],
    v_face: &mut [f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        // `v_face(1) = v_mid(1)` still runs (`star_utils.f90:2055`).
        if v_mid.is_empty() || v_face.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "get_face_values: v_mid(1) or v_face(1) is outside the \
                 array (#169)",
            )));
        }
        v_face[0] = v_mid[0];
        return Ok(());
    }
    if v_mid.len() < nz || v_face.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "get_face_values: v_mid (len {}) or v_face (len {}) is shorter \
             than nz = {nz} (#169)",
            v_mid.len(),
            v_face.len()
        )));
    }
    v_face[0] = v_mid[0];
    for k in 1..nz {
        let dq_sum = model.dq[k - 1] + model.dq[k];
        v_face[k] =
            (v_mid[k] * model.dq[k - 1] + v_mid[k - 1] * model.dq[k]) / dq_sum;
    }
    Ok(())
}

/// `wrap_T_00` (`star/private/auto_diff_support.f90:197-204`).
fn wrap_t_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_00(model.t[k], 0.0, model.t[k])
}

/// `wrap_T_m1` (`star/private/auto_diff_support.f90:186-195`), `k >= 1`.
fn wrap_t_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_m1(model.t[k - 1], 0.0, model.t[k - 1])
}

/// `wrap_d_00_start` (`star/private/auto_diff_support.f90:299-306`).
fn wrap_d_00_start(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r = model.aux.rho_start[k];
    StarAdOrder1::from_dlnd_dlnt_00(r, r, 0.0)
}

/// `wrap_d_m1_start` (`star/private/auto_diff_support.f90:288-297`), `k >= 1`.
fn wrap_d_m1_start(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r = model.aux.rho_start[k - 1];
    StarAdOrder1::from_dlnd_dlnt_m1(r, r, 0.0)
}

/// `wrap_kap_00` / `wrap_kap_m1`
/// (`star/private/auto_diff_support.f90:448-468`).
fn wrap_kap(model: &StarModel, j: usize, m1: bool) -> StarAdOrder1 {
    let (v, dd, dt) = (
        model.opacity[j],
        model.d_opacity_dlnd[j],
        model.d_opacity_dlnt[j],
    );
    if m1 {
        StarAdOrder1::from_dlnd_dlnt_m1(v, dd, dt)
    } else {
        StarAdOrder1::from_dlnd_dlnt_00(v, dd, dt)
    }
}

/// `wrap_e_00` / `wrap_e_m1` (`star/private/auto_diff_support.f90:516-536`):
/// partials `dE_dRho_for_partials*rho` and `Cv_for_partials*T`.
fn wrap_e(model: &StarModel, j: usize, m1: bool) -> StarAdOrder1 {
    let v = model.energy[j];
    let dd = model.aux.de_drho_for_partials[j] * model.rho[j];
    let dt = model.aux.cv_for_partials[j] * model.t[j];
    if m1 {
        StarAdOrder1::from_dlnd_dlnt_m1(v, dd, dt)
    } else {
        StarAdOrder1::from_dlnd_dlnt_00(v, dd, dt)
    }
}

/// `wrap_<eos>_00` / `wrap_<eos>_m1` for an EOS basic result with value
/// array `val` and partial slot `slot` (`Cp`, `ChiRho`, `ChiT`, `grad_ad`,
/// `gamma1`; `star/private/auto_diff_support.f90:618-788`):
/// partials `d_eos_dlnd(slot,j)` and `d_eos_dlnT(slot,j)`.
fn wrap_eos(
    model: &StarModel,
    val: &[f64],
    slot: usize,
    j: usize,
    m1: bool,
) -> StarAdOrder1 {
    let (v, dd, dt) =
        (val[j], model.eos_d_dlnd[j][slot], model.eos_d_dlnt[j][slot]);
    if m1 {
        StarAdOrder1::from_dlnd_dlnt_m1(v, dd, dt)
    } else {
        StarAdOrder1::from_dlnd_dlnt_00(v, dd, dt)
    }
}

/// `wrap_r_00` (`star/private/auto_diff_support.f90:922-929`).
fn wrap_r_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let mut out = StarAdOrder1::constant(model.r[k]);
    out.d1[I_LNR_00] = model.r[k];
    out
}

/// `alfa*x_00 + beta*x_m1` at face `k`, or `x_00` at the surface face.
fn face_of(
    model: &StarModel,
    k: usize,
    x_00: StarAdOrder1,
    x_m1: impl FnOnce() -> StarAdOrder1,
) -> StarAdOrder1 {
    if k == 0 {
        return x_00;
    }
    let (alfa, beta) = interior_weights(model, k);
    alfa * x_00 + beta * x_m1()
}

/// `get_rho_face` (`star/private/star_utils.f90:3785-3796`).
#[must_use]
pub fn get_rho_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_d_00(model, k), || wrap_d_m1(model, k))
}

/// `get_rho_face_val` (`star/private/star_utils.f90:3799-3808`).
#[must_use]
pub fn get_rho_face_val(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return model.rho[0];
    }
    let (alfa, beta) = interior_weights(model, k);
    alfa * model.rho[k] + beta * model.rho[k - 1]
}

/// `get_rho_start_face` (`star/private/star_utils.f90:3811-3821`).
#[must_use]
pub fn get_rho_start_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_d_00_start(model, k), || {
        wrap_d_m1_start(model, k)
    })
}

/// `get_T_face` (`star/private/star_utils.f90:3824-3835`).
#[must_use]
pub fn get_t_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_t_00(model, k), || wrap_t_m1(model, k))
}

/// `get_Prad_face` (`star/private/star_utils.f90:3838-3843`):
/// `crad*pow4(get_T_face(s,k))/3d0`.
#[must_use]
pub fn get_prad_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    CRAD * get_t_face(model, k).pow4() / 3.0
}

/// `get_Peos_face` (`star/private/star_utils.f90:3846-3856`).
#[must_use]
pub fn get_peos_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_peos_00(model, k), || wrap_peos_m1(model, k))
}

/// `get_Peos_face_val` (`star/private/star_utils.f90:3859-3869`).
#[must_use]
pub fn get_peos_face_val(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return model.peos[k];
    }
    let (alfa, beta) = interior_weights(model, k);
    alfa * model.peos[k] + beta * model.peos[k - 1]
}

/// `get_e_face` (`star/private/star_utils.f90:3872-3882`): specific internal
/// energy on face `k`.
#[must_use]
pub fn get_e_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_e(model, k, false), || {
        wrap_e(model, k - 1, true)
    })
}

/// `get_Cp_face` (`star/private/star_utils.f90:3885-3896`).
#[must_use]
pub fn get_cp_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_eos(model, &model.cp, I_CP, k, false), || {
        wrap_eos(model, &model.cp, I_CP, k - 1, true)
    })
}

/// `get_ChiRho_face` (`star/private/star_utils.f90:3899-3910`).
#[must_use]
pub fn get_chi_rho_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(
        model,
        k,
        wrap_eos(model, &model.chi_rho, I_CHI_RHO, k, false),
        || wrap_eos(model, &model.chi_rho, I_CHI_RHO, k - 1, true),
    )
}

/// `get_ChiT_face` (`star/private/star_utils.f90:3913-3924`).
#[must_use]
pub fn get_chi_t_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(
        model,
        k,
        wrap_eos(model, &model.chi_t, I_CHI_T, k, false),
        || wrap_eos(model, &model.chi_t, I_CHI_T, k - 1, true),
    )
}

/// `get_kap_face` (`star/private/star_utils.f90:3927-3938`).
#[must_use]
pub fn get_kap_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    face_of(model, k, wrap_kap(model, k, false), || {
        wrap_kap(model, k - 1, true)
    })
}

/// `get_grada_face` (`star/private/star_utils.f90:3941-3960`): the face
/// adiabatic gradient, corrected for the MLT turbulent pressure
/// `mlt_Pturb_factor*mlt_vc_old(k)**2*rho_face/3` when `have_mlt_vc`,
/// `okay_to_set_mlt_vc`, `include_mlt_Pturb_in_thermodynamic_gradients` and
/// `mlt_Pturb_factor > 0`.
#[must_use]
pub fn get_grada_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    // `P = get_Peos_face(s,k)` (`star_utils.f90:3946`).
    let p = get_peos_face(model, k);
    if k == 0 {
        return wrap_eos(model, &model.grada, I_GRAD_AD, k, false);
    }
    let (alfa, beta) = interior_weights(model, k);
    let mut grada_face = alfa
        * wrap_eos(model, &model.grada, I_GRAD_AD, k, false)
        + beta * wrap_eos(model, &model.grada, I_GRAD_AD, k - 1, true);
    let c = &model.controls;
    if model.aux.have_mlt_vc
        && model.aux.okay_to_set_mlt_vc
        && c.include_mlt_pturb_in_thermodynamic_gradients
        && c.mlt_pturb_factor > 0.0
    {
        // `star_utils.f90:3954-3958`.
        let gamma1_face = alfa
            * wrap_eos(model, &model.gamma1, I_GAMMA1, k, false)
            + beta * wrap_eos(model, &model.gamma1, I_GAMMA1, k - 1, true);
        let vc = model.aux.mlt_vc_old[k];
        let mlt_pturb_ad =
            c.mlt_pturb_factor * (vc * vc) * get_rho_face(model, k) / 3.0;
        let alpha = mlt_pturb_ad / (p * gamma1_face);
        grada_face = grada_face * (p + mlt_pturb_ad) / (p * (1.0 + alpha));
    }
    grada_face
}

/// `get_gradr_face` (`star/private/star_utils.f90:3963-3990`):
/// `P*opacity*L/(16 pi clight m_grav G Prad)` at face `k`, with `L`
/// time-centered when `include_mlt_in_velocity_time_centering`.
#[must_use]
pub fn get_gradr_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    let c = &model.controls;
    let p = get_peos_face(model, k);
    let opacity = get_kap_face(model, k);
    let l_00 = StarAdOrder1::variable(model.lum[k], I_L_00);
    let l = if c.include_mlt_in_velocity_time_centering {
        // `star_utils.f90:3974-3983`. `r = wrap_opt_time_center_r_00(s,k)`
        // is assigned and never read.
        let l_theta = if c.using_velocity_time_centering
            && c.include_l_in_velocity_time_centering
            && model.ln_t[k] / LN10
                <= c.max_logt_for_include_p_and_l_in_velocity_time_centering
        {
            c.l_theta_for_velocity_time_centering
        } else {
            1.0
        };
        l_theta * l_00 + (1.0 - l_theta) * model.lum_start[k]
    } else {
        l_00
    };
    let pr = get_prad_face(model, k);
    p * opacity * l
        / (16.0 * PI * CLIGHT * model.m_grav[k] * model.cgrav[k] * pr)
}

/// `get_scale_height_face` (`star/private/star_utils.f90:3993-4018`): the
/// pressure scale height at face `k` assuming hydrostatic equilibrium, with
/// the Eggleton alternative `sqrt(P/G)/rho` when it is smaller and
/// `alt_scale_height_flag` is set.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] with `use_rsp_form_of_scale_height`,
/// `alt_scale_height_flag` and `k >= 1`: the RSP form leaves the
/// `auto_diff_real_star_order1` locals `P` and `rho` unset, and the
/// alternative reads them (`star_utils.f90:4004, 4012`). `-finit-real=snan`
/// does not initialise derived-type components, so there is no defined value
/// (`#169`, `#1491`).
pub fn get_scale_height_face(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let g = model.cgrav[k];
    let grav = g * model.m_grav[k] / wrap_r_00(model, k).pow2();
    let rsp_form = model.controls.use_rsp_form_of_scale_height && k > 0;
    let (mut scale_height, p, rho) = if rsp_form {
        let (alfa, beta) = interior_weights(model, k);
        let sh = (alfa * wrap_peos_00(model, k) / wrap_d_00(model, k)
            + beta * wrap_peos_m1(model, k) / wrap_d_m1(model, k))
            / grav;
        (sh, None, None)
    } else {
        let p = get_peos_face(model, k);
        let rho = get_rho_face(model, k);
        (p / (grav * rho), Some(p), Some(rho))
    };
    if model.controls.mix_wind.alt_scale_height_flag {
        let (Some(p), Some(rho)) = (p, rho) else {
            return Err(StarError::InvalidInput(String::from(
                "get_scale_height_face: alt_scale_height_flag with \
                 use_rsp_form_of_scale_height reads the unset locals P and \
                 rho (star/private/star_utils.f90:4004, 4012; #169, #1989)",
            )));
        };
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2 < scale_height {
            scale_height = scale_height2;
        }
    }
    Ok(scale_height)
}

/// Signalling NaN that `-finit-real=snan` gives the unset `real(dp)` locals
/// `P` and `rho` of `get_scale_height_face_val`: the object loads one
/// constant into both on the RSP-form path
/// (`__star_utils_MOD_get_scale_height_face_val+0x1c6`, `#1491`).
const SNAN_LOCAL: u64 = 0x7FF4_0000_0000_0000;

/// `get_scale_height_face_val` (`star/private/star_utils.f90:4021-4046`).
///
/// On the RSP-form path (`use_rsp_form_of_scale_height`, `k >= 1`) the
/// locals `P` and `rho` keep their `-finit-real=snan` value, so the
/// alternative `sqrt(P/G)/rho` is NaN and the object's `minsd` keeps
/// `scale_height` (`+0x18b`).
#[must_use]
pub fn get_scale_height_face_val(model: &StarModel, k: usize) -> f64 {
    let g = model.cgrav[k];
    let r = model.r[k];
    let grav = g * model.m_grav[k] / (r * r);
    let (mut scale_height, p, rho) =
        if model.controls.use_rsp_form_of_scale_height && k > 0 {
            let (alfa, beta) = interior_weights(model, k);
            let sh = (alfa * (model.peos[k] / model.rho[k])
                + beta * (model.peos[k - 1] / model.rho[k - 1]))
                / grav;
            let snan = f64::from_bits(SNAN_LOCAL);
            (sh, snan, snan)
        } else {
            let p = get_peos_face(model, k).val;
            let rho = get_rho_face(model, k).val;
            (p / (grav * rho), p, rho)
        };
    if model.controls.mix_wind.alt_scale_height_flag {
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2 < scale_height {
            scale_height = scale_height2;
        }
    }
    scale_height
}

/// `get_QQ_cell` (`star/private/star_utils.f90:4049-4060`):
/// `chiT/(rho*T*chiRho)` in cell `k`.
#[must_use]
pub fn get_qq_cell(model: &StarModel, k: usize) -> StarAdOrder1 {
    let t_00 = wrap_t_00(model, k);
    let d_00 = wrap_d_00(model, k);
    let chi_t_00 = wrap_eos(model, &model.chi_t, I_CHI_T, k, false);
    let chi_rho_00 = wrap_eos(model, &model.chi_rho, I_CHI_RHO, k, false);
    chi_t_00 / (d_00 * t_00 * chi_rho_00)
}

/// `safe_div_val` (`star/private/star_utils.f90:4074-4089`): `x/y`, or 0
/// when `abs(y) < lim`; `lim` defaults to `1d-20`.
#[must_use]
pub fn safe_div_val(x: f64, y: f64, lim: Option<f64>) -> f64 {
    let limit = lim.unwrap_or(1.0e-20);
    if y.abs() < limit {
        0.0
    } else {
        x / y
    }
}
