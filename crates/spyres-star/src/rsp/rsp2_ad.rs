// SPDX-License-Identifier: GPL-3.0-or-later
//! 24-slot 3-cell stencil [`StarAdOrder1`] automatic differentiation for
//! coupled `RSP2` hydrodynamic variables and Henyey equations: `set_RSP2_vars`,
//! the `compute_*` routines, `do1_rsp2_L_eqn`, `do1_rsp2_Hp_eqn`,
//! `do1_turbulent_energy_eqn` and `set_etrb_start_vars`
//! (`star/private/hydro_rsp2.f90:53-1180`), and `calc_Ptrb_ad_tw`
//! (`star/private/star_utils.f90:3317-3367`).
//!
//! Upstream keeps the face and cell `*_ad` arrays (`Y_face_ad`, `PII_ad`,
//! `Chi_ad`, `COUPL_ad`, `Lr_ad`, `Lc_ad`, `Lt_ad`) on the star between
//! `set_RSP2_vars` (run by `set_hydro_vars`) and the equations. Here they
//! live in `Rsp2AdWork`, which `set_rsp2_vars` rebuilds from the same
//! model state when the equations are assembled, so the values are the
//! same. `Eq_ad` and `Uq_ad` are kept on the model (`model.aux.eq_ad`,
//! `model.aux.uq_ad`), where the energy and momentum equations read them.
//!
//! The turbulent velocity `w(k)` is stored as `et_rsp = w^2`; `wrap_w`
//! recovers `w = sqrt(w^2)`, which is exact for $2^{-511} \le w \le 2^{511}$.

use spyres_const::{BOLTZ_SIGMA, CLIGHT, CRAD, PI, PI4, SQRT_2_DIV_3};
use spyres_eos::{I_CHI_RHO, I_CHI_T, I_CP, I_GRAD_AD};

use crate::controls::StarError;
use crate::hydro::eqns::HenyeySystem;
use crate::hydro::momentum::{
    wrap_d_00, wrap_d_m1, wrap_peos_00, wrap_peos_m1,
};
use crate::hydro::tdc_hydro::{
    compute_d_v_div_r, otc_r_00, otc_r_p1, wrap_r_00, wrap_r_p1, wrap_v_00,
    wrap_v_p1,
};
use crate::rsp::rsp2::{
    flux_limiter_function, X_ALFAC, X_ALFAP, X_ALFAS, X_CEDE, X_GAMMAR,
};
use crate::rsp::rsp2_eqns::{
    get_rsp2_alfa_beta_face_weights, get_scale_height_face_val,
    hp_face_for_rsp2_eqn, rsp2_nonturbulent_cell, rsp2_nz_div_ibotom_cells,
    rsp_nz_div_ibotom_cells,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_HP_00, I_HP_P1, I_LNT_00, I_LNT_M1, I_L_00,
    I_W_00, I_W_M1,
};

/// Evaluates `gfortran`'s `maxval(s% L_start(1:s% nz))` lowering
/// (`hydro_rsp2.o:0x7c17-0x7c94`): skips leading `-huge`/`NaN` elements, then
/// folds with `maxsd %xmm0(=acc), %xmm1(=elem)` (`f_max_mesa(elem, acc)`).
#[must_use]
pub(super) fn maxval_mesa_f64(vals: &[f64]) -> f64 {
    let Some(first_idx) = vals.iter().position(|&v| v >= f64::NEG_INFINITY)
    else {
        return f64::NAN;
    };
    let mut acc = vals[first_idx];
    for &v in &vals[first_idx + 1..] {
        acc = spyres_autodiff::f_max_mesa(v, acc);
    }
    acc
}

/// `s% w(k)` from the `w^2` store.
#[inline]
fn w_val(model: &StarModel, k: usize) -> f64 {
    model.aux.rsp.et_rsp[k].sqrt()
}

/// `wrap_w_00` (`star/private/auto_diff_support.f90:370-377`), and
/// `wrap_w_m1` (`:359-368`) through `slot = I_W_M1` with `k` the cell index.
/// Upstream sets the `i_w` partial to `1d0` unconditionally (`:366, :376`).
#[inline]
pub(crate) fn wrap_w(model: &StarModel, k: usize, slot: usize) -> StarAdOrder1 {
    StarAdOrder1::variable(w_val(model, k), slot)
}

/// `wrap_w_00` (`star/private/auto_diff_support.f90:370-377`).
#[must_use]
#[inline]
pub fn wrap_w_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    wrap_w(model, k, I_W_00)
}

/// `wrap_w_m1` (`star/private/auto_diff_support.f90:359-368`): zero at the
/// surface face.
#[must_use]
#[inline]
pub fn wrap_w_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        StarAdOrder1::ZERO
    } else {
        wrap_w(model, k - 1, I_W_M1)
    }
}

/// `wrap_Hp_00` (`star/private/auto_diff_support.f90:1281-1288`).
/// Upstream sets the `i_Hp_00` partial to `1d0` unconditionally (`:1286`).
#[must_use]
#[inline]
pub fn wrap_hp_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::variable(model.aux.rsp.hp_face[k], I_HP_00)
}

/// `wrap_Hp_p1` (`star/private/auto_diff_support.f90:1290-1299`): zero at
/// the innermost cell.
#[must_use]
#[inline]
pub fn wrap_hp_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k + 1 >= model.nz {
        return StarAdOrder1::ZERO;
    }
    StarAdOrder1::variable(model.aux.rsp.hp_face[k + 1], I_HP_P1)
}

/// `wrap_Hp_cell` (`star/private/hydro_rsp2.f90:670-675`):
/// `0.5d0*(wrap_Hp_00 + wrap_Hp_p1)`, so the innermost cell gets half its
/// face value because `wrap_Hp_p1` is zero there.
#[inline]
pub(crate) fn wrap_hp_cell(model: &StarModel, k: usize) -> StarAdOrder1 {
    0.5 * (wrap_hp_00(model, k) + wrap_hp_p1(model, k))
}

/// `Hp_cell_for_Chi` (`star/private/hydro_rsp2.f90:678-706`): returns
/// `wrap_Hp_cell` at `:688-689`; the lines after that `return` never run.
#[inline]
fn hp_cell_for_chi(model: &StarModel, k: usize) -> StarAdOrder1 {
    wrap_hp_cell(model, k)
}

/// `wrap_T_00` (`star/private/auto_diff_support.f90:197-204`).
#[inline]
fn wrap_t_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let t = model.t[k];
    let mut out = StarAdOrder1::constant(t);
    out.d1[I_LNT_00] = t;
    out
}

/// `wrap_T_m1` (`star/private/auto_diff_support.f90:186-195`).
#[inline]
fn wrap_t_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    let t = model.t[k - 1];
    let mut out = StarAdOrder1::constant(t);
    out.d1[I_LNT_M1] = t;
    out
}

/// `wrap_lnT_00` (`star/private/auto_diff_support.f90`).
#[inline]
fn wrap_lnt_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::variable(model.ln_t[k], I_LNT_00)
}

/// `wrap_lnT_m1` (`star/private/auto_diff_support.f90`): zero at `k == 1`.
#[inline]
fn wrap_lnt_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        StarAdOrder1::ZERO
    } else {
        StarAdOrder1::variable(model.ln_t[k - 1], I_LNT_M1)
    }
}

/// `wrap_lnPeos_00` (`star/private/auto_diff_support.f90:596-604`): value
/// `lnPeos(k)` with the `chiRho_for_partials`/`chiT_for_partials` partials
/// that `ln_peos_ad` carries.
#[inline]
fn wrap_lnpeos_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let lp = &model.ln_peos_ad[k];
    StarAdOrder1::from_dlnd_dlnt_00(
        model.ln_peos[k],
        lp.d1[crate::state::star_ad::I_LND_00],
        lp.d1[I_LNT_00],
    )
}

/// `wrap_lnPeos_m1` (`star/private/auto_diff_support.f90:584-594`).
#[inline]
fn wrap_lnpeos_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    let lp = &model.ln_peos_ad[k - 1];
    StarAdOrder1::from_dlnd_dlnt_m1(
        model.ln_peos[k - 1],
        lp.d1[crate::state::star_ad::I_LND_00],
        lp.d1[I_LNT_00],
    )
}

/// `wrap_<eos>_00` for an EOS result `val = eos(k)` with partials
/// `d_eos_dlnd(i,k)`, `d_eos_dlnT(i,k)` (`star/private/auto_diff_support.f90`).
#[inline]
fn wrap_eos_00(
    model: &StarModel,
    k: usize,
    val: f64,
    i: usize,
) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_00(
        val,
        model.eos_d_dlnd[k][i],
        model.eos_d_dlnt[k][i],
    )
}

/// `wrap_<eos>_m1` body for cell `k - 1` with `k > 1` (1-based): value
/// `eos(k-1)` and partials `d_eos_dlnd(i,k-1)`, `d_eos_dlnT(i,k-1)` in the
/// `_m1` lanes. The `k > 1` test is in each wrapper, before `eos(k-1)` is
/// read, as upstream.
#[inline]
fn wrap_eos_m1_body(
    model: &StarModel,
    k: usize,
    val: f64,
    i: usize,
) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_m1(
        val,
        model.eos_d_dlnd[k - 1][i],
        model.eos_d_dlnt[k - 1][i],
    )
}

/// `wrap_ChiRho_m1` (`star/private/auto_diff_support.f90:618-629`): zero at
/// the surface cell.
#[must_use]
#[inline]
pub fn wrap_chi_rho_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    wrap_eos_m1_body(model, k, model.chi_rho[k - 1], I_CHI_RHO)
}

/// `wrap_ChiT_m1` (`star/private/auto_diff_support.f90:655-666`): zero at
/// the surface cell.
#[must_use]
#[inline]
pub fn wrap_chi_t_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    wrap_eos_m1_body(model, k, model.chi_t[k - 1], I_CHI_T)
}

/// `wrap_grad_ad_m1` (`star/private/auto_diff_support.f90:729-740`): zero
/// at the surface cell.
#[must_use]
#[inline]
pub fn wrap_grad_ad_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    wrap_eos_m1_body(model, k, model.grada[k - 1], I_GRAD_AD)
}

fn wrap_cp_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    wrap_eos_00(model, k, model.cp[k], I_CP)
}

/// `wrap_Cp_m1` (`star/private/auto_diff_support.f90:692-703`): zero at the
/// surface cell.
#[must_use]
pub fn wrap_cp_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    wrap_eos_m1_body(model, k, model.cp[k - 1], I_CP)
}

/// `wrap_kap_00` (`star/private/auto_diff_support.f90:460-468`).
fn wrap_kap_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_00(
        model.opacity[k],
        model.d_opacity_dlnd[k],
        model.d_opacity_dlnt[k],
    )
}

/// `wrap_kap_m1` (`star/private/auto_diff_support.f90:449-458`).
fn wrap_kap_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_m1(
        model.opacity[k - 1],
        model.d_opacity_dlnd[k - 1],
        model.d_opacity_dlnt[k - 1],
    )
}

/// `wrap_e_m1` (`star/private/auto_diff_support.f90:516-526`).
fn wrap_e_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    crate::hydro::energy::wrap_e_cell_00(model, k - 1).shift_m1()
}

/// `wrap_opt_time_center_v_00` (`star/private/auto_diff_support.f90:1171-1185`).
fn otc_v_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let tc = model.controls.using_velocity_time_centering;
    if model.controls.v_flag {
        let v_tc = wrap_v_00(model, k);
        if tc {
            0.5 * (v_tc + model.v_start[k])
        } else {
            v_tc
        }
    } else if model.controls.u_flag {
        let v_tc = model.aux.u_face_ad[k];
        if tc {
            0.5 * (v_tc + model.aux.u_face_start[k])
        } else {
            v_tc
        }
    } else {
        StarAdOrder1::ZERO
    }
}

/// `wrap_opt_time_center_v_p1` (`star/private/auto_diff_support.f90:1187-1202`):
/// zero at the innermost cell.
fn otc_v_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k + 1 == model.nz {
        return StarAdOrder1::ZERO;
    }
    let tc = model.controls.using_velocity_time_centering;
    if model.controls.v_flag {
        let v_tc = wrap_v_p1(model, k);
        if tc {
            0.5 * (v_tc + model.v_start[k + 1])
        } else {
            v_tc
        }
    } else if model.controls.u_flag {
        let v_tc = model.aux.u_face_ad[k + 1].shift_p1();
        if tc {
            0.5 * (v_tc + model.aux.u_face_start[k + 1])
        } else {
            v_tc
        }
    } else {
        StarAdOrder1::ZERO
    }
}

/// `compute_d_v_div_r_opt_time_center` (`star/private/hydro_rsp2.f90:653-667`).
fn compute_d_v_div_r_opt_time_center(
    model: &StarModel,
    k: usize,
) -> StarAdOrder1 {
    let v_00 = otc_v_00(model, k);
    let v_p1 = otc_v_p1(model, k);
    let r_00 = otc_r_00(model, k);
    let mut r_p1 = otc_r_p1(model, k);
    if r_p1.val == 0.0 {
        r_p1 = StarAdOrder1::constant(1.0);
    }
    v_00 / r_00 - v_p1 / r_p1
}

/// Reads a start-of-step array entry that upstream allocates with the model.
fn start_entry(vals: &[f64], k: usize, name: &str) -> Result<f64, StarError> {
    vals.get(k).copied().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "RSP2: start-of-step array {name} has no entry for cell {k}"
        ))
    })
}

/// `calc_Ptrb_ad_tw` (`star/private/star_utils.f90:3317-3367`) for cell `k`
/// in its own stencil, with its `is_bad(Ptrb)` `mesa_error` (`:3351-3356`)
/// as an error. `Ptrb = (RSP2_alfap*x_ALFAP*etrb*rho)*etrb` with
/// `etrb = w^2` and the start value `RSP2_alfap*etrb_start*rho_start` (no
/// `x_ALFAP`) are upstream's own expressions.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the `is_bad(Ptrb)` stop or a
/// missing `w_start`/`rho_start` entry.
pub(crate) fn calc_ptrb_ad_tw(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    let c = &model.controls;
    let nz = model.nz;
    // `k > s% nz - int(s% nz/s% RSP_nz_div_IBOTOM)` reads the `RSP`
    // control (`star_utils.f90:3334`).
    let ibotom = rsp_nz_div_ibotom_cells(model)?;
    let k1 = (k + 1) as i64;
    if c.rsp2.alfap == 0.0
        || c.mixing_length_alpha == 0.0
        || k < c.rsp2.num_outermost_cells_forced_nonturbulent
        || k1 > nz as i64 - ibotom
    {
        return Ok(StarAdOrder1::ZERO);
    }
    let rho = wrap_d_00(model, k);
    let etrb = wrap_w_00(model, k).pow2();
    let ptrb_div_etrb = c.rsp2.alfap * X_ALFAP * etrb * rho;
    let mut ptrb = ptrb_div_etrb * etrb;
    let time_center = c.using_velocity_time_centering
        && c.include_p_in_velocity_time_centering;
    if time_center {
        let w_s = start_entry(&model.aux.rsp.w_start, k, "w_start")?;
        let rho_s = start_entry(&model.aux.rho_start, k, "rho_start")?;
        let ptrb_start = c.rsp2.alfap * spyres_math::pow2(w_s) * rho_s;
        let p_theta = c.p_theta_for_velocity_time_centering;
        ptrb = p_theta * ptrb + (1.0 - p_theta) * ptrb_start;
    }
    if !ptrb.val.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "calc_Ptrb_tw: bad Ptrb {} at cell {k} (star/private/star_utils.f90:3351-3356)",
            ptrb.val
        )));
    }
    Ok(ptrb)
}

/// `calc_Ptrb_ad_tw` for the pressure callers outside this module, which
/// gate on `RSP2_flag` as upstream does (`star/private/star_utils.f90:3418`,
/// `hydro_energy.f90:733`). With `shift_m1` the cell-`k` result moves into
/// the `m1` slots (`shift_m1(Ptrb)`).
///
/// The `is_bad(Ptrb)` stop and an invalid `RSP_nz_div_IBOTOM` are returned
/// as errors only through `do1_turbulent_energy_eqn` and
/// `set_rsp2_vars`; here such a cell yields a non-finite value.
#[must_use]
pub fn eval_rsp2_ptrb_cell_ad(
    model: &StarModel,
    k: usize,
    shift_m1: bool,
) -> StarAdOrder1 {
    if !model.controls.rsp2_flag {
        return StarAdOrder1::ZERO;
    }
    let ptrb = calc_ptrb_ad_tw(model, k)
        .unwrap_or_else(|_| StarAdOrder1::constant(f64::NAN));
    if shift_m1 {
        ptrb.shift_m1()
    } else {
        ptrb
    }
}

/// Evaluates `Hp_face_for_rsp2_eqn` (`star/private/hydro_rsp2.f90:226-281`)
/// with 24-slot partials.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for upstream's `alt_scale_height_flag`
/// stop (`:268-269`).
pub fn eval_rsp2_hp_face_ad(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    hp_face_for_rsp2_eqn(model, k)
}

/// Face and cell `RSP2` auto-diff arrays kept on the star by upstream
/// (`Y_face_ad`, `PII_ad`, `Chi_ad`, `COUPL_ad`, `Lr_ad`, `Lc_ad`, `Lt_ad`).
pub(crate) struct Rsp2AdWork {
    pub(crate) y_face: Vec<StarAdOrder1>,
    pub(crate) pii: Vec<StarAdOrder1>,
    pub(crate) chi: Vec<StarAdOrder1>,
    pub(crate) coupl: Vec<StarAdOrder1>,
    pub(crate) lr: Vec<StarAdOrder1>,
    pub(crate) lc: Vec<StarAdOrder1>,
    pub(crate) lt: Vec<StarAdOrder1>,
}

impl Rsp2AdWork {
    fn new(nz: usize) -> Self {
        let z = vec![StarAdOrder1::ZERO; nz];
        Self {
            y_face: z.clone(),
            pii: z.clone(),
            chi: z.clone(),
            coupl: z.clone(),
            lr: z.clone(),
            lc: z.clone(),
            lt: z,
        }
    }
}

/// `compute_Y_face` (`star/private/hydro_rsp2.f90:428-535`).
fn compute_y_face(
    model: &mut StarModel,
    work: &mut Rsp2AdWork,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if k == 0 || model.controls.mixing_length_alpha == 0.0 {
        model.aux.rsp.y_face_rsp[k] = 0.0;
        work.y_face[k] = StarAdOrder1::ZERO;
        return Ok(StarAdOrder1::ZERO);
    }
    let m: &StarModel = model;
    let (alfa, beta) = get_rsp2_alfa_beta_face_weights(m, k)?;
    let y_face = if m.controls.rsp2.use_rsp_eqn_for_y_face {
        let dm_bar = m.dm_bar[k];
        let hp_face = wrap_hp_00(m, k);
        let r_00 = wrap_r_00(m, k);
        let d_00 = wrap_d_00(m, k);
        let peos_00 = wrap_peos_00(m, k);
        let cp_00 = wrap_cp_00(m, k);
        let t_00 = wrap_t_00(m, k);
        let chi_t_00 = wrap_eos_00(m, k, m.chi_t[k], I_CHI_T);
        let chi_rho_00 = wrap_eos_00(m, k, m.chi_rho[k], I_CHI_RHO);
        let qq_00 = chi_t_00 / (d_00 * t_00 * chi_rho_00);
        let lnt_00 = wrap_lnt_00(m, k);

        let d_m1 = wrap_d_m1(m, k);
        let peos_m1 = wrap_peos_m1(m, k);
        let cp_m1 = wrap_cp_m1(m, k);
        let t_m1 = wrap_t_m1(m, k);
        let chi_t_m1 = wrap_chi_t_m1(m, k);
        let chi_rho_m1 = wrap_chi_rho_m1(m, k);
        let qq_m1 = chi_t_m1 / (d_m1 * t_m1 * chi_rho_m1);
        let lnt_m1 = wrap_lnt_m1(m, k);
        let qq_div_cp_face = alfa * qq_00 / cp_00 + beta * qq_m1 / cp_m1;
        let y1 = qq_div_cp_face * (peos_m1 - peos_00) - (lnt_m1 - lnt_00);
        let y2 = PI4 * r_00.pow2() * hp_face * 2.0
            / (1.0 / d_00 + 1.0 / d_m1)
            / dm_bar;
        y1 * y2
    } else {
        let grad_ad_00 = wrap_eos_00(m, k, m.grada[k], I_GRAD_AD);
        let grad_ad_m1 = wrap_grad_ad_m1(m, k);
        let grad_ad_face = alfa * grad_ad_00 + beta * grad_ad_m1;
        let dlnt = wrap_lnt_m1(m, k) - wrap_lnt_00(m, k);
        let dlnp = wrap_lnpeos_m1(m, k) - wrap_lnpeos_00(m, k);
        let dlnt_dlnp = dlnt / dlnp;
        let mut alt_y_face = if !dlnt_dlnp.val.is_finite() {
            StarAdOrder1::ZERO
        } else if m.controls.use_ledoux_criterion
            && m.controls.calculate_brunt_b
        {
            // `gradL = grada + gradL_composition_term` (`:521-523`).
            dlnt_dlnp - (grad_ad_face + m.aux.mixing.gradl_composition_term[k])
        } else {
            dlnt_dlnp - grad_ad_face
        };
        if !alt_y_face.val.is_finite() {
            alt_y_face = StarAdOrder1::ZERO;
        }
        alt_y_face
    };
    work.y_face[k] = y_face;
    model.aux.rsp.y_face_rsp[k] = y_face.val;
    Ok(y_face)
}

/// `compute_PII_face` (`star/private/hydro_rsp2.f90:538-600`). `T_face` is
/// averaged from `Cp`, as upstream writes at `:567` (deferred `#178`).
fn compute_pii_face(
    model: &mut StarModel,
    work: &mut Rsp2AdWork,
    k: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    if k == 0 || model.controls.mixing_length_alpha == 0.0 || k + 1 == nz {
        model.aux.rsp.pii_rsp[k] = 0.0;
        work.pii[k] = StarAdOrder1::ZERO;
        return Ok(());
    }
    let m: &StarModel = model;
    let y_face = work.y_face[k];
    let cp_00 = wrap_cp_00(m, k);
    let cp_m1 = wrap_cp_m1(m, k);
    let (alfa, beta) = get_rsp2_alfa_beta_face_weights(m, k)?;
    let cp_face = alfa * cp_00 + beta * cp_m1;
    let t_face = alfa * cp_00 + beta * cp_m1;
    let rho_face = alfa * wrap_d_00(m, k) + beta * wrap_d_m1(m, k);
    let peos_face = alfa * wrap_peos_00(m, k) + beta * wrap_peos_m1(m, k);
    let e_face = alfa * crate::hydro::energy::wrap_e_cell_00(m, k)
        + beta * wrap_e_m1(m, k);
    let h_face = e_face + peos_face / rho_face;
    let alfas_alfa = X_ALFAS * m.controls.mixing_length_alpha;
    let pii_face = alfas_alfa * cp_face * y_face;

    let mut scale = StarAdOrder1::constant(1.0);
    if y_face.val > 0.0 && m.controls.rsp2.use_tdc_enthalpy_flux_limiter {
        let x =
            (cp_face * t_face / h_face) * alfas_alfa * y_face / SQRT_2_DIV_3;
        let fl = flux_limiter_function(x);
        scale = if x.val.abs() >= 0.95 {
            fl / x
        } else {
            StarAdOrder1::constant(1.0)
        };
    }
    model.aux.rsp.pii_rsp[k] = pii_face.val * scale.val;
    work.pii[k] = pii_face * scale;
    Ok(())
}

/// `compute_Chi_cell` (`star/private/hydro_rsp2.f90:709-749`).
fn compute_chi_cell(
    model: &mut StarModel,
    work: &mut Rsp2AdWork,
    k: usize,
    ibotom: i64,
) {
    let m: &StarModel = model;
    let alfam_alfa = m.controls.rsp2.alfam * m.controls.mixing_length_alpha;
    let n_outer = m.controls.rsp2.num_outermost_cells_forced_nonturbulent;
    let chi = if alfam_alfa == 0.0
        || k < n_outer
        || (k + 1) as i64 > m.nz as i64 - ibotom
    {
        StarAdOrder1::ZERO
    } else {
        let hp_cell = hp_cell_for_chi(m, k);
        let d_v_div_r = compute_d_v_div_r(m, k);
        let w_00 = wrap_w_00(m, k);
        let d_00 = wrap_d_00(m, k);
        let f = (16.0 / 3.0) * PI * alfam_alfa / m.dm[k];
        let rho2 = d_00.pow2();
        let r_00 = wrap_r_00(m, k);
        let r_p1 = wrap_r_p1(m, k);
        let r6_cell = 0.5 * (r_00.pow6() + r_p1.pow6());
        f * rho2 * r6_cell * d_v_div_r * hp_cell * w_00
    };
    model.aux.rsp.chi_rsp[k] = chi.val;
    work.chi[k] = chi;
}

/// `compute_Eq_cell` (`star/private/hydro_rsp2.f90:752-774`).
fn compute_eq_cell(
    model: &mut StarModel,
    work: &Rsp2AdWork,
    k: usize,
    ibotom: i64,
) {
    let m: &StarModel = model;
    let eq = if rsp2_nonturbulent_cell(m, k, ibotom) {
        StarAdOrder1::ZERO
    } else {
        let chi_cell = work.chi[k];
        let d_v_div_r = compute_d_v_div_r_opt_time_center(m, k);
        PI4 * chi_cell * d_v_div_r / m.dm[k]
    };
    model.aux.rsp.eq_rsp[k] = eq.val;
    model.aux.eq_ad[k] = eq;
}

/// `compute_Uq_face` (`star/private/hydro_rsp2.f90:777-809`): eddy-viscous
/// acceleration at face `k` from the cell `Chi_ad`. Upstream evaluates it
/// from the momentum and Riemann equations; here it fills `model.aux.uq_ad`
/// once `Chi_ad` is final, which gives the same values.
fn compute_uq_face(
    model: &mut StarModel,
    chi: &[StarAdOrder1],
    k: usize,
    ibotom: i64,
) -> StarAdOrder1 {
    let m: &StarModel = model;
    let uq = if rsp2_nonturbulent_cell(m, k, ibotom) {
        StarAdOrder1::ZERO
    } else {
        let r_00 = otc_r_00(m, k);
        let chi_00 = chi[k];
        let chi_m1 = if k > 0 {
            chi[k - 1].shift_m1()
        } else {
            StarAdOrder1::ZERO
        };
        PI4 * (chi_m1 - chi_00) / (r_00 * m.dm_bar[k])
    };
    model.aux.rsp.uq_rsp[k] = uq.val;
    uq
}

/// `compute_Source` (`star/private/hydro_rsp2.f90:812-866`).
fn compute_source(
    model: &mut StarModel,
    work: &Rsp2AdWork,
    k: usize,
) -> StarAdOrder1 {
    let m: &StarModel = model;
    let w_00 = wrap_w_00(m, k);
    let t_00 = wrap_t_00(m, k);
    let d_00 = wrap_d_00(m, k);
    let peos_00 = wrap_peos_00(m, k);
    let cp_00 = wrap_cp_00(m, k);
    let chi_t_00 = wrap_eos_00(m, k, m.chi_t[k], I_CHI_T);
    let chi_rho_00 = wrap_eos_00(m, k, m.chi_rho[k], I_CHI_RHO);
    let qq_00 = chi_t_00 / (d_00 * t_00 * chi_rho_00);
    let hp_face_00 = wrap_hp_00(m, k);
    let pii_face_00 = work.pii[k];
    let pii_div_hp_cell = if k + 1 == m.nz {
        pii_face_00 / hp_face_00
    } else {
        let hp_face_p1 = wrap_hp_p1(m, k);
        let pii_face_p1 = work.pii[k + 1].shift_p1();
        0.5 * (pii_face_00 / hp_face_00 + pii_face_p1 / hp_face_p1)
    };
    let p_qq_div_cp = peos_00 * qq_00 / cp_00;
    let source = (w_00 + m.controls.rsp2.source_seed)
        * pii_div_hp_cell
        * t_00
        * p_qq_div_cp;
    model.aux.rsp.source_rsp[k] = source.val;
    source
}

/// `compute_D` (`star/private/hydro_rsp2.f90:869-892`).
fn compute_d(model: &mut StarModel, k: usize) -> StarAdOrder1 {
    let m: &StarModel = model;
    let alpha = m.controls.mixing_length_alpha;
    let d = if alpha == 0.0 {
        StarAdOrder1::ZERO
    } else {
        let hp_cell = wrap_hp_cell(m, k);
        let w_00 = wrap_w_00(m, k);
        let dw3 =
            w_00.pow3() - spyres_math::pow3(m.controls.rsp2.w_min_for_damping);
        (m.controls.rsp2.alfad * X_CEDE / alpha) * dw3 / hp_cell
    };
    model.aux.rsp.damp_rsp[k] = d.val;
    d
}

/// `compute_Dr` (`star/private/hydro_rsp2.f90:895-926`). `get_etrb(s,k)`
/// is the real value `pow2(w(k))`, without partials.
fn compute_dr(model: &mut StarModel, k: usize) -> StarAdOrder1 {
    let m: &StarModel = model;
    let alpha = m.controls.mixing_length_alpha;
    let gammar = m.controls.rsp2.alfar * X_GAMMAR;
    if gammar == 0.0 {
        model.aux.rsp.dampr_rsp[k] = 0.0;
        return StarAdOrder1::ZERO;
    }
    let t_00 = wrap_t_00(m, k);
    let d_00 = wrap_d_00(m, k);
    let cp_00 = wrap_cp_00(m, k);
    let kap_00 = wrap_kap_00(m, k);
    let hp_cell = wrap_hp_cell(m, k);
    let pom = 4.0 * BOLTZ_SIGMA * spyres_math::pow2(gammar / alpha);
    let pom2 = t_00.pow3() / (d_00.pow2() * cp_00 * kap_00);
    let etrb = spyres_math::pow2(w_val(m, k));
    let dr = etrb * pom * pom2 / hp_cell.pow2();
    model.aux.rsp.dampr_rsp[k] = dr.val;
    dr
}

/// `compute_C` (`star/private/hydro_rsp2.f90:929-957`).
fn compute_c(
    model: &mut StarModel,
    work: &mut Rsp2AdWork,
    k: usize,
    ibotom: i64,
) {
    if rsp2_nonturbulent_cell(model, k, ibotom) {
        let rsp = &mut model.aux.rsp;
        rsp.source_rsp[k] = 0.0;
        rsp.damp_rsp[k] = 0.0;
        rsp.dampr_rsp[k] = 0.0;
        rsp.coupl_rsp[k] = 0.0;
        work.coupl[k] = StarAdOrder1::ZERO;
        return;
    }
    let source = compute_source(model, work, k);
    let d = compute_d(model, k);
    let dr = compute_dr(model, k);
    let c = source - d - dr;
    model.aux.rsp.coupl_rsp[k] = c.val;
    work.coupl[k] = c;
}

/// `compute_Lr` (`star/private/hydro_rsp2.f90:1003-1056`). Upstream stores
/// the value in `s% Lr(k)`, which has no store here.
fn compute_lr(model: &StarModel, k: usize) -> StarAdOrder1 {
    let c = &model.controls.rsp2;
    let r_00 = wrap_r_00(model, k);
    let area = PI4 * r_00.pow2();
    let t_00 = wrap_t_00(model, k);
    let t400 = t_00.pow4();
    if k == 0 {
        let erad = CRAD * t400;
        return c.lsurf_factor * area * CLIGHT * erad;
    }
    let t_m1 = wrap_t_m1(model, k);
    let t4m1 = t_m1.pow4();
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    let kap_00 = wrap_kap_00(model, k);
    let kap_m1 = wrap_kap_m1(model, k);
    let kap_face = alfa * kap_00 + (1.0 - alfa) * kap_m1;
    let mut diff_t4_div_kap = (t4m1 - t400) / kap_face;
    if c.use_stellingwerf_lr {
        let bw = (t4m1 / t400).ln();
        if bw.val.abs() > 1.0e-20 {
            let bk = (kap_m1 / kap_00).ln();
            if (1.0 - bk.val / bw.val).abs() > 1.0e-15
                && (bw.val - bk.val).abs() > 1.0e-15
            {
                diff_t4_div_kap =
                    (t4m1 / kap_m1 - t400 / kap_00) / (1.0 - bk / bw);
            }
        }
    }
    -(CRAD * CLIGHT / 3.0 * diff_t4_div_kap * area.pow2() / model.dm_bar[k])
}

/// `compute_Lc` and `compute_Lc_terms` (`star/private/hydro_rsp2.f90:1059-1115`).
fn compute_lc(
    model: &mut StarModel,
    work: &Rsp2AdWork,
    k: usize,
    ibotom: i64,
) -> Result<StarAdOrder1, StarError> {
    let m: &StarModel = model;
    let lc = if rsp2_nonturbulent_cell(m, k, ibotom) {
        StarAdOrder1::ZERO
    } else {
        let r_00 = wrap_r_00(m, k);
        let area = PI4 * r_00.pow2();
        let t_m1 = wrap_t_m1(m, k);
        let t_00 = wrap_t_00(m, k);
        let d_m1 = wrap_d_m1(m, k);
        let d_00 = wrap_d_00(m, k);
        let w_m1 = wrap_w_m1(m, k);
        let w_00 = wrap_w_00(m, k);
        let (alfa, beta) = get_rsp2_alfa_beta_face_weights(m, k)?;
        let t_rho_face = alfa * t_00 * d_00 + beta * t_m1 * d_m1;
        let pii_face = work.pii[k];
        let w_face = alfa * w_00 + beta * w_m1;
        let lc_div_w_face = area * (X_ALFAC / X_ALFAS) * t_rho_face * pii_face;
        w_face * lc_div_w_face
    };
    model.aux.rsp.lc_rsp[k] = lc.val;
    Ok(lc)
}

/// `compute_Lt` (`star/private/hydro_rsp2.f90:1118-1160`). At `k == 1` it
/// reaches `get_RSP2_alfa_beta_face_weights`, which stops (`:417`).
fn compute_lt(
    model: &mut StarModel,
    k: usize,
    ibotom: i64,
) -> Result<StarAdOrder1, StarError> {
    let m: &StarModel = model;
    let alpha_alpha_t = m.controls.mixing_length_alpha * m.controls.rsp2.alfat;
    let n_outer = m.controls.rsp2.num_outermost_cells_forced_nonturbulent;
    if alpha_alpha_t == 0.0
        || k < n_outer
        || (k + 1) as i64 > m.nz as i64 - ibotom
    {
        model.aux.rsp.lt_rsp[k] = 0.0;
        return Ok(StarAdOrder1::ZERO);
    }
    let r_00 = wrap_r_00(m, k);
    let area2 = (PI4 * r_00.pow2()).pow2();
    let d_m1 = wrap_d_m1(m, k);
    let d_00 = wrap_d_00(m, k);
    let (alfa, beta) = get_rsp2_alfa_beta_face_weights(m, k)?;
    let rho2_face = alfa * d_00.pow2() + beta * d_m1.pow2();
    let w_m1 = wrap_w_m1(m, k);
    let w_00 = wrap_w_00(m, k);
    let w_face = alfa * w_00 + beta * w_m1;
    let etrb_m1 = w_m1.pow2();
    let etrb_00 = w_00.pow2();
    let hp_face = wrap_hp_00(m, k);
    let lt = -(alpha_alpha_t
        * area2
        * rho2_face
        * hp_face
        * w_face
        * (etrb_m1 - etrb_00)
        / m.dm_bar[k]);
    model.aux.rsp.lt_rsp[k] = lt.val;
    Ok(lt)
}

/// `compute_L_face` and `compute_L_terms` (`star/private/hydro_rsp2.f90:960-1000`).
fn compute_l_terms(
    model: &mut StarModel,
    work: &mut Rsp2AdWork,
    k: usize,
    ibotom: i64,
) -> Result<(), StarError> {
    let lr = compute_lr(model, k);
    // `s% Lr(k) = Lr%val` (`:1024, 1055`), kept as the flux `Lr/area`.
    let area = PI4 * wrap_r_00(model, k).pow2();
    model.aux.rsp.fr_rsp[k] = (lr / area).val;
    let (lc, lt) = if k == 0 {
        (StarAdOrder1::ZERO, StarAdOrder1::ZERO)
    } else {
        let lc = compute_lc(model, work, k, ibotom)?;
        let lt = compute_lt(model, k, ibotom)?;
        (lc, lt)
    };
    work.lr[k] = lr;
    work.lc[k] = lc;
    work.lt[k] = lt;
    Ok(())
}

/// `set_RSP2_vars` (`star/private/hydro_rsp2.f90:53-111`), returning the
/// face and cell auto-diff arrays upstream keeps on the star. Also fills
/// `model.aux.uq_ad` from the final `Chi_ad` (`compute_Uq_face`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] where upstream stops or reads out of
/// bounds: a zero `RSP2_nz_div_IBOTOM` (integer division by zero), an
/// `RSP_nz_div_IBOTOM` for which `int(nz/RSP_nz_div_IBOTOM)` is undefined,
/// or forced-nonturbulent ranges that index outside `1..nz` in the zeroing
/// loops (`:95-110`).
pub(crate) fn set_rsp2_vars(
    model: &mut StarModel,
) -> Result<Rsp2AdWork, StarError> {
    let nz = model.nz;
    model.aux.rsp.resize(nz);
    if model.aux.eq_ad.len() != nz {
        model.aux.eq_ad.resize(nz, StarAdOrder1::ZERO);
    }
    if model.aux.uq_ad.len() != nz {
        model.aux.uq_ad.resize(nz, StarAdOrder1::ZERO);
    }
    let ibotom = rsp2_nz_div_ibotom_cells(model)?;
    // `calc_Ptrb_ad_tw` reads `RSP_nz_div_IBOTOM` in the same evaluation.
    rsp_nz_div_ibotom_cells(model)?;
    let mut work = Rsp2AdWork::new(nz);

    for k in 0..nz {
        // `Hp_face(k) <= 0 means it needs to be set` (`:63-67`).
        if model.aux.rsp.hp_face[k] <= 0.0 {
            let hp = get_scale_height_face_val(model, k);
            model.aux.rsp.hp_face[k] = hp;
            if let Some(i_hp) = model.layout.i_hp {
                model.xh[k * model.layout.nvar_hydro + i_hp] = hp;
            }
        }
        compute_y_face(model, &mut work, k)?;
        compute_pii_face(model, &mut work, k)?;
    }
    for k in 0..nz {
        compute_chi_cell(model, &mut work, k, ibotom);
        compute_eq_cell(model, &work, k, ibotom);
        compute_c(model, &mut work, k, ibotom);
        compute_l_terms(model, &mut work, k, ibotom)?;
    }

    let n_outer = model.controls.rsp2.num_outermost_cells_forced_nonturbulent;
    if n_outer > nz {
        return Err(StarError::InvalidInput(format!(
            "set_RSP2_vars: RSP2_num_outermost_cells_forced_nonturbulent ({n_outer}) > nz ({nz}) indexes past the arrays (star/private/hydro_rsp2.f90:95-102)"
        )));
    }
    let k_inner_1based = nz as i64 + 1 - ibotom;
    if k_inner_1based < 1 {
        return Err(StarError::InvalidInput(format!(
            "set_RSP2_vars: int(nz/RSP2_nz_div_IBOTOM) = {ibotom} > nz ({nz}) indexes before cell 1 (star/private/hydro_rsp2.f90:103-110)"
        )));
    }
    let inner = (k_inner_1based - 1) as usize..nz;
    for k in (0..n_outer).chain(inner) {
        let rsp = &mut model.aux.rsp;
        rsp.eq_rsp[k] = 0.0;
        model.aux.eq_ad[k] = StarAdOrder1::ZERO;
        rsp.chi_rsp[k] = 0.0;
        work.chi[k] = StarAdOrder1::ZERO;
        rsp.coupl_rsp[k] = 0.0;
        work.coupl[k] = StarAdOrder1::ZERO;
        rsp.lc_rsp[k] = 0.0;
        work.lc[k] = StarAdOrder1::ZERO;
        rsp.lt_rsp[k] = 0.0;
        work.lt[k] = StarAdOrder1::ZERO;
    }

    let chi = work.chi.clone();
    for k in 0..nz {
        let uq = compute_uq_face(model, &chi, k, ibotom);
        model.aux.uq_ad[k] = uq;
    }
    Ok(work)
}

/// Evaluates all `RSP2` cell and face AD variables (`Eq_ad`, `Uq_ad`, and
/// `model.aux.rsp.*`) during `set_hydro_vars` (`set_RSP2_vars`,
/// `star/private/hydro_rsp2.f90:53-111`).
///
/// # Errors
/// As `set_rsp2_vars`.
pub fn update_rsp2_vars_ad(model: &mut StarModel) -> Result<(), StarError> {
    set_rsp2_vars(model).map(|_| ())
}

/// `do1_rsp2_L_eqn` (`star/private/hydro_rsp2.f90:114-159`) residual at
/// face `k`.
fn do1_rsp2_l_eqn(
    model: &StarModel,
    work: &Rsp2AdWork,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if !model.controls.rsp2_flag {
        return Err(StarError::InvalidInput(String::from(
            "do1_rsp2_L_eqn: RSP2_flag is false (ierr = -1, star/private/hydro_rsp2.f90:127-130)",
        )));
    }
    let l_expected = work.lr[k] + work.lc[k] + work.lt[k];
    let l_actual = StarAdOrder1::variable(model.lum[k], I_L_00);
    let l_start_max = maxval_mesa_f64(&model.lum_start[..model.nz]);
    let scale = 1.0 / l_start_max;
    if !scale.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "do1_rsp2_L_eqn: bad scale {scale} at face {k} (star/private/hydro_rsp2.f90:139-142)"
        )));
    }
    Ok((l_expected - l_actual) * scale)
}

/// `do1_rsp2_Hp_eqn` (`star/private/hydro_rsp2.f90:162-211`) residual at
/// face `k`. `Hp_start = s% Hp_face_start(k)` there has no reader.
fn do1_rsp2_hp_eqn(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if !model.controls.rsp2_flag {
        return Err(StarError::InvalidInput(String::from(
            "do1_rsp2_Hp_eqn: RSP2_flag is false (ierr = -1, star/private/hydro_rsp2.f90:175-178)",
        )));
    }
    let hp_expected = hp_face_for_rsp2_eqn(model, k)?;
    let hp_actual = wrap_hp_00(model, k);
    let resid = (hp_expected - hp_actual) / hp_expected.max(hp_actual);
    if resid.val > 1.0e3 {
        return Err(StarError::InvalidInput(format!(
            "do1_rsp2_Hp_eqn: residual {} > 1d3 at face {k}, Hp_expected {}, Hp_actual {} (star/private/hydro_rsp2.f90:193-200)",
            resid.val, hp_expected.val, hp_actual.val
        )));
    }
    Ok(resid)
}

/// `do1_turbulent_energy_eqn` (`star/private/hydro_rsp2.f90:284-409`) with
/// its `setup_*` subroutines, residual at cell `k`. The `esum_ad`
/// accurate sum is assigned from an ordinary auto-diff expression, so the
/// sum is the ordinary one.
fn do1_turbulent_energy_eqn(
    model: &StarModel,
    work: &Rsp2AdWork,
    k: usize,
    ibotom: i64,
) -> Result<StarAdOrder1, StarError> {
    let c = &model.controls;
    let w_00 = wrap_w_00(model, k);
    let non_turbulent_cell = rsp2_nonturbulent_cell(model, k, ibotom);
    if !c.rsp2_flag {
        let w_s = start_entry(&model.aux.rsp.w_start, k, "w_start")?;
        return Ok(w_00 - w_s);
    }
    if non_turbulent_cell {
        return Ok(w_00 / model.csound[k]);
    }
    // `setup_d_turbulent_energy` (`:353-357`).
    let w_s = start_entry(&model.aux.rsp.w_start, k, "w_start")?;
    let d_turbulent_energy_ad = w_00.pow2() - spyres_math::pow2(w_s);
    // `setup_Ptrb_dV_ad` (`:360-369`).
    let ptrb_ad = calc_ptrb_ad_tw(model, k)?;
    let d_00 = wrap_d_00(model, k);
    let rho_s = start_entry(&model.aux.rho_start, k, "rho_start")?;
    let dv_ad = 1.0 / d_00 - 1.0 / rho_s;
    let ptrb_dv_ad = ptrb_ad * dv_ad;
    // `setup_dt_dLt_dm_ad` (`:371-391`).
    let l_theta = if c.using_velocity_time_centering
        && c.include_l_in_velocity_time_centering
    {
        c.l_theta_for_velocity_time_centering
    } else {
        1.0
    };
    let lt_s0 = start_entry(&model.aux.rsp.lt_start, k, "Lt_start")?;
    let lt_00 = l_theta * work.lt[k] + (1.0 - l_theta) * lt_s0;
    let lt_p1 = if k + 1 == model.nz {
        StarAdOrder1::ZERO
    } else {
        let lt_s1 = start_entry(&model.aux.rsp.lt_start, k + 1, "Lt_start")?;
        l_theta * work.lt[k + 1].shift_p1() + (1.0 - l_theta) * lt_s1
    };
    let dt_dlt_dm_ad = (lt_00 - lt_p1) * model.dt / model.dm[k];
    // `setup_dt_C_ad` and `setup_dt_Eq_ad` (`:393-407`).
    let dt_c_ad = model.dt * work.coupl[k];
    let dt_eq_ad = model.dt * model.aux.eq_ad[k];
    let scal = crate::hydro::energy::set_energy_eqn_scal(model, k)?;
    let esum_ad =
        d_turbulent_energy_ad + ptrb_dv_ad + dt_dlt_dm_ad - dt_c_ad - dt_eq_ad;
    Ok(esum_ad * scal / model.dt)
}

/// Assembles `do1_turbulent_energy_eqn`, `do1_rsp2_Hp_eqn` and
/// `do1_rsp2_L_eqn` into `sys` for all zones `0..nz`, as `eval_equ_for_solver`
/// dispatches them (`star/private/hydro_eqns.f90:236-257`): the `w` and
/// `Hp` equations when `i_detrb_dt` is present, the `L` equation when
/// `RSP2_flag` and `(k > 1 .or. RSP2_use_L_eqn_at_surface)`.
///
/// # Errors
/// Returns the first error of the equation routines, of
/// `set_rsp2_vars`, or of `set_energy_eqn_scal`.
pub fn eval_and_save_rsp2_eqns(
    model: &mut StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    let work = set_rsp2_vars(model)?;
    let ibotom = rsp2_nz_div_ibotom_cells(model)?;
    let nz = model.nz;
    let m: &StarModel = model;
    for k in 0..nz {
        if let Some(i_etrb) = m.layout.i_turbulent_energy {
            let resid_w = do1_turbulent_energy_eqn(m, &work, k, ibotom)?;
            sys.save_eqn_residual(&m.layout, k, i_etrb, &resid_w);
            if let Some(i_equ_hp) = m.layout.i_equ_hp {
                let resid_hp = do1_rsp2_hp_eqn(m, k)?;
                sys.save_eqn_residual(&m.layout, k, i_equ_hp, &resid_hp);
            }
        }
        if m.controls.rsp2_flag
            && (k > 0 || m.controls.rsp2.use_l_eqn_at_surface)
        {
            let resid_l = do1_rsp2_l_eqn(m, &work, k)?;
            sys.save_eqn_residual(&m.layout, k, m.layout.i_equ_l, &resid_l);
        }
    }
    Ok(())
}

/// Residual values of the three `RSP2` equations for all zones, from the
/// same routines as [`eval_and_save_rsp2_eqns`] (zero where an equation is
/// not evaluated).
///
/// # Errors
/// As [`eval_and_save_rsp2_eqns`].
pub(crate) fn rsp2_equation_residuals(
    model: &mut StarModel,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), StarError> {
    let work = set_rsp2_vars(model)?;
    let ibotom = rsp2_nz_div_ibotom_cells(model)?;
    let nz = model.nz;
    let m: &StarModel = model;
    let mut equ_l = vec![0.0; nz];
    let mut equ_hp = vec![0.0; nz];
    let mut equ_etrb = vec![0.0; nz];
    for k in 0..nz {
        equ_etrb[k] = do1_turbulent_energy_eqn(m, &work, k, ibotom)?.val;
        equ_hp[k] = do1_rsp2_hp_eqn(m, k)?.val;
        if k > 0 || m.controls.rsp2.use_l_eqn_at_surface {
            equ_l[k] = do1_rsp2_l_eqn(m, &work, k)?.val;
        }
    }
    Ok((equ_l, equ_hp, equ_etrb))
}

/// `set_etrb_start_vars` (`star/private/hydro_rsp2.f90:1163-1180`), called
/// from `save_start_values` with `RSP2_flag`
/// (`star/private/struct_burn_mix.f90:332-334`). `Y_face_start` and
/// `Hp_face_start` have no reader upstream and no store here; their
/// `compute_Y_face` and `compute_Lt` side effects (`Y_face`, `Lt`) are kept.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] where `compute_Lt` reaches the
/// `k == 1` stop of `get_RSP2_alfa_beta_face_weights` (`:417`), which
/// happens at the surface cell when `mixing_length_alpha*RSP2_alfat /= 0`
/// and `RSP2_num_outermost_cells_forced_nonturbulent == 0`.
pub fn set_etrb_start_vars(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.rsp.resize(nz);
    let ibotom = rsp2_nz_div_ibotom_cells(model)?;
    let mut work = Rsp2AdWork::new(nz);
    for k in 0..nz {
        compute_y_face(model, &mut work, k)?;
        let lt = compute_lt(model, k, ibotom)?;
        model.aux.rsp.lt_start[k] = lt.val;
        model.aux.rsp.w_start[k] = w_val(model, k);
    }
    Ok(())
}
