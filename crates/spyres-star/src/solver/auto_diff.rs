// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired 33-variable automatic-differentiation cell and face wrappers
//! corresponding to `star/private/auto_diff_support.f90` at MESA `26.4.1`.
//!
//! Covers the 79 remaining `auto_diff_support` routines not yet wired into live
//! equation assembly, using [`spyres_autodiff::AutoDiffRealStarOrder1`]
//! (all 11 upstream variable families $\times$ 3 stencil slots = 33 partials;
//! `star_data/public/star_data_def.inc:255-288`).

use spyres_autodiff::{AutoDiffRealStarOrder1, STAR_ORDER1_VARS};
use spyres_eos::{
    I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1, I_GRAD_AD, I_LATENT_DDLNRHO,
    I_LATENT_DDLNT,
};

use crate::controls::StarError;
use crate::hydro::rotation::wrap_fp_rot_00;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    self, StarAdOrder1, I_LND_00 as I24_LND_00, I_LNT_00 as I24_LNT_00,
};

/// 0-based `AutoDiffRealStarOrder1` index for $\ln\rho_{k-1}$ (`i_lnd_m1 = 1`).
pub const I33_LND_M1: usize = 0;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln\rho_k$ (`i_lnd_00 = 2`).
pub const I33_LND_00: usize = 1;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln\rho_{k+1}$ (`i_lnd_p1 = 3`).
pub const I33_LND_P1: usize = 2;

/// 0-based `AutoDiffRealStarOrder1` index for $\ln T_{k-1}$ (`i_lnT_m1 = 4`).
pub const I33_LNT_M1: usize = 3;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln T_k$ (`i_lnT_00 = 5`).
pub const I33_LNT_00: usize = 4;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln T_{k+1}$ (`i_lnT_p1 = 6`).
pub const I33_LNT_P1: usize = 5;

/// 0-based `AutoDiffRealStarOrder1` index for $w_{k-1}$ (`i_w_m1 = 7`).
pub const I33_W_M1: usize = 6;
/// 0-based `AutoDiffRealStarOrder1` index for $w_k$ (`i_w_00 = 8`).
pub const I33_W_00: usize = 7;
/// 0-based `AutoDiffRealStarOrder1` index for $w_{k+1}$ (`i_w_p1 = 9`).
pub const I33_W_P1: usize = 8;

/// 0-based `AutoDiffRealStarOrder1` index for $\ln R_{k-1}$ (`i_lnR_m1 = 10`).
pub const I33_LNR_M1: usize = 9;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln R_k$ (`i_lnR_00 = 11`).
pub const I33_LNR_00: usize = 10;
/// 0-based `AutoDiffRealStarOrder1` index for $\ln R_{k+1}$ (`i_lnR_p1 = 12`).
pub const I33_LNR_P1: usize = 11;

/// 0-based `AutoDiffRealStarOrder1` index for $v_{k-1}$ or $u_{k-1}$ (`i_v_m1 = 13`).
pub const I33_V_M1: usize = 12;
/// 0-based `AutoDiffRealStarOrder1` index for $v_k$ or $u_k$ (`i_v_00 = 14`).
pub const I33_V_00: usize = 13;
/// 0-based `AutoDiffRealStarOrder1` index for $v_{k+1}$ or $u_{k+1}$ (`i_v_p1 = 15`).
pub const I33_V_P1: usize = 14;

/// 0-based `AutoDiffRealStarOrder1` index for $L_{k-1}$ (`i_L_m1 = 16`).
pub const I33_L_M1: usize = 15;
/// 0-based `AutoDiffRealStarOrder1` index for $L_k$ (`i_L_00 = 17`).
pub const I33_L_00: usize = 16;
/// 0-based `AutoDiffRealStarOrder1` index for $L_{k+1}$ (`i_L_p1 = 18`).
pub const I33_L_P1: usize = 17;

/// 0-based `AutoDiffRealStarOrder1` index for $H_{P,k-1}$ (`i_Hp_m1 = 19`).
pub const I33_HP_M1: usize = 18;
/// 0-based `AutoDiffRealStarOrder1` index for $H_{P,k}$ (`i_Hp_00 = 20`).
pub const I33_HP_00: usize = 19;
/// 0-based `AutoDiffRealStarOrder1` index for $H_{P,k+1}$ (`i_Hp_p1 = 21`).
pub const I33_HP_P1: usize = 20;

/// 0-based `AutoDiffRealStarOrder1` index for $(\omega/\omega_{\mathrm{crit}})_{k-1}$ (`i_w_div_wc_m1 = 22`).
pub const I33_W_DIV_WC_M1: usize = 21;
/// 0-based `AutoDiffRealStarOrder1` index for $(\omega/\omega_{\mathrm{crit}})_k$ (`i_w_div_wc_00 = 23`).
pub const I33_W_DIV_WC_00: usize = 22;
/// 0-based `AutoDiffRealStarOrder1` index for $(\omega/\omega_{\mathrm{crit}})_{k+1}$ (`i_w_div_wc_p1 = 24`).
pub const I33_W_DIV_WC_P1: usize = 23;

/// 0-based `AutoDiffRealStarOrder1` index for $j_{\mathrm{rot},k-1}$ (`i_jrot_m1 = 25`).
pub const I33_JROT_M1: usize = 24;
/// 0-based `AutoDiffRealStarOrder1` index for $j_{\mathrm{rot},k}$ (`i_jrot_00 = 26`).
pub const I33_JROT_00: usize = 25;
/// 0-based `AutoDiffRealStarOrder1` index for $j_{\mathrm{rot},k+1}$ (`i_jrot_p1 = 27`).
pub const I33_JROT_P1: usize = 26;

/// 0-based `AutoDiffRealStarOrder1` index for `xtra1` at $k-1$ (`i_xtra1_m1 = 28`).
pub const I33_XTRA1_M1: usize = 27;
/// 0-based `AutoDiffRealStarOrder1` index for `xtra1` at $k$ (`i_xtra1_00 = 29`).
pub const I33_XTRA1_00: usize = 28;
/// 0-based `AutoDiffRealStarOrder1` index for `xtra1` at $k+1$ (`i_xtra1_p1 = 30`).
pub const I33_XTRA1_P1: usize = 29;

/// 0-based `AutoDiffRealStarOrder1` index for `xtra2` at $k-1$ (`i_xtra2_m1 = 31`).
pub const I33_XTRA2_M1: usize = 30;
/// 0-based `AutoDiffRealStarOrder1` index for `xtra2` at $k$ (`i_xtra2_00 = 32`).
pub const I33_XTRA2_00: usize = 31;
/// 0-based `AutoDiffRealStarOrder1` index for `xtra2` at $k+1$ (`i_xtra2_p1 = 33`).
pub const I33_XTRA2_P1: usize = 32;

/// Unpacked value and all 33 first-order stencil derivatives returned by
/// [`unwrap`] (`star/private/auto_diff_support.f90:57-113`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnwrappedStarAd {
    /// Primal scalar value `var%val`.
    pub val: f64,
    /// Derivative wrt $\ln\rho_{k-1}$.
    pub dlnd_m1: f64,
    /// Derivative wrt $\ln\rho_k$.
    pub dlnd_00: f64,
    /// Derivative wrt $\ln\rho_{k+1}$.
    pub dlnd_p1: f64,
    /// Derivative wrt $\ln T_{k-1}$.
    pub dln_t_m1: f64,
    /// Derivative wrt $\ln T_k$.
    pub dln_t_00: f64,
    /// Derivative wrt $\ln T_{k+1}$.
    pub dln_t_p1: f64,
    /// Derivative wrt $w_{k-1}$.
    pub dw_m1: f64,
    /// Derivative wrt $w_k$.
    pub dw_00: f64,
    /// Derivative wrt $w_{k+1}$.
    pub dw_p1: f64,
    /// Derivative wrt $\ln R_{k-1}$.
    pub dln_r_m1: f64,
    /// Derivative wrt $\ln R_k$.
    pub dln_r_00: f64,
    /// Derivative wrt $\ln R_{k+1}$.
    pub dln_r_p1: f64,
    /// Derivative wrt $v_{k-1}$.
    pub dv_m1: f64,
    /// Derivative wrt $v_k$.
    pub dv_00: f64,
    /// Derivative wrt $v_{k+1}$.
    pub dv_p1: f64,
    /// Derivative wrt $L_{k-1}$.
    pub d_l_m1: f64,
    /// Derivative wrt $L_k$.
    pub d_l_00: f64,
    /// Derivative wrt $L_{k+1}$.
    pub d_l_p1: f64,
    /// Derivative wrt $H_{P,k-1}$.
    pub d_hp_m1: f64,
    /// Derivative wrt $H_{P,k}$.
    pub d_hp_00: f64,
    /// Derivative wrt $H_{P,k+1}$.
    pub d_hp_p1: f64,
    /// Derivative wrt $(\omega/\omega_{\mathrm{crit}})_{k-1}$.
    pub dw_div_wc_m1: f64,
    /// Derivative wrt $(\omega/\omega_{\mathrm{crit}})_k$.
    pub dw_div_wc_00: f64,
    /// Derivative wrt $(\omega/\omega_{\mathrm{crit}})_{k+1}$.
    pub dw_div_wc_p1: f64,
    /// Derivative wrt $j_{\mathrm{rot},k-1}$.
    pub djrot_m1: f64,
    /// Derivative wrt $j_{\mathrm{rot},k}$.
    pub djrot_00: f64,
    /// Derivative wrt $j_{\mathrm{rot},k+1}$.
    pub djrot_p1: f64,
    /// Derivative wrt `xtra1` at $k-1$.
    pub dxtra1_m1: f64,
    /// Derivative wrt `xtra1` at $k$.
    pub dxtra1_00: f64,
    /// Derivative wrt `xtra1` at $k+1$.
    pub dxtra1_p1: f64,
    /// Derivative wrt `xtra2` at $k-1$.
    pub dxtra2_m1: f64,
    /// Derivative wrt `xtra2` at $k$.
    pub dxtra2_00: f64,
    /// Derivative wrt `xtra2` at $k+1$.
    pub dxtra2_p1: f64,
}

/// Converts a 27-slot [`StarAdOrder1`] (whose family ordering in
/// `crates/spyres-star/src/state/star_ad.rs` differs from MESA's 33-slot layout)
/// into upstream 33-slot [`AutoDiffRealStarOrder1`].
#[must_use]
pub fn star24_to_star33(ad: &StarAdOrder1) -> AutoDiffRealStarOrder1 {
    let mut d1 = [0.0; STAR_ORDER1_VARS];
    d1[I33_LND_M1] = ad.d1[star_ad::I_LND_M1];
    d1[I33_LND_00] = ad.d1[star_ad::I_LND_00];
    d1[I33_LND_P1] = ad.d1[star_ad::I_LND_P1];
    d1[I33_LNT_M1] = ad.d1[star_ad::I_LNT_M1];
    d1[I33_LNT_00] = ad.d1[star_ad::I_LNT_00];
    d1[I33_LNT_P1] = ad.d1[star_ad::I_LNT_P1];
    d1[I33_W_M1] = ad.d1[star_ad::I_W_M1];
    d1[I33_W_00] = ad.d1[star_ad::I_W_00];
    d1[I33_W_P1] = ad.d1[star_ad::I_W_P1];
    d1[I33_LNR_M1] = ad.d1[star_ad::I_LNR_M1];
    d1[I33_LNR_00] = ad.d1[star_ad::I_LNR_00];
    d1[I33_LNR_P1] = ad.d1[star_ad::I_LNR_P1];
    d1[I33_V_M1] = ad.d1[star_ad::I_V_M1];
    d1[I33_V_00] = ad.d1[star_ad::I_V_00];
    d1[I33_V_P1] = ad.d1[star_ad::I_V_P1];
    d1[I33_L_M1] = ad.d1[star_ad::I_L_M1];
    d1[I33_L_00] = ad.d1[star_ad::I_L_00];
    d1[I33_L_P1] = ad.d1[star_ad::I_L_P1];
    d1[I33_HP_M1] = ad.d1[star_ad::I_HP_M1];
    d1[I33_HP_00] = ad.d1[star_ad::I_HP_00];
    d1[I33_HP_P1] = ad.d1[star_ad::I_HP_P1];
    d1[I33_W_DIV_WC_M1] = ad.d1[star_ad::I_W_DIV_WC_M1];
    d1[I33_W_DIV_WC_00] = ad.d1[star_ad::I_W_DIV_WC_00];
    d1[I33_W_DIV_WC_P1] = ad.d1[star_ad::I_W_DIV_WC_P1];
    d1[I33_JROT_M1] = ad.d1[star_ad::I_JROT_M1];
    d1[I33_JROT_00] = ad.d1[star_ad::I_JROT_00];
    d1[I33_JROT_P1] = ad.d1[star_ad::I_JROT_P1];
    AutoDiffRealStarOrder1::new(ad.val, d1)
}

/// Shifts a 33-slot stencil from cell $k$ to $k+1$
/// (`shift_p1` in `star/private/auto_diff_support.f90:35-44`).
#[must_use]
#[inline]
pub fn shift_p1_33(val_00: &AutoDiffRealStarOrder1) -> AutoDiffRealStarOrder1 {
    let mut d1 = [0.0; STAR_ORDER1_VARS];
    for j in (0..STAR_ORDER1_VARS).step_by(3) {
        d1[j + 2] = val_00.d1[j + 1];
        d1[j + 1] = val_00.d1[j];
    }
    AutoDiffRealStarOrder1::new(val_00.val, d1)
}

/// Shifts a 33-slot stencil from cell $k$ to $k-1$
/// (`shift_m1` in `star/private/auto_diff_support.f90:46-55`).
#[must_use]
#[inline]
pub fn shift_m1_33(val_00: &AutoDiffRealStarOrder1) -> AutoDiffRealStarOrder1 {
    let mut d1 = [0.0; STAR_ORDER1_VARS];
    for j in (0..STAR_ORDER1_VARS).step_by(3) {
        d1[j] = val_00.d1[j + 1];
        d1[j + 1] = val_00.d1[j + 2];
    }
    AutoDiffRealStarOrder1::new(val_00.val, d1)
}

/// Unpacks `var%val` and all 33 stencil derivatives from an
/// [`AutoDiffRealStarOrder1`] (`unwrap` in `star/private/auto_diff_support.f90:57-113`).
#[must_use]
pub fn unwrap(var: &AutoDiffRealStarOrder1) -> UnwrappedStarAd {
    let d = &var.d1;
    UnwrappedStarAd {
        val: var.val,
        dlnd_m1: d[I33_LND_M1],
        dlnd_00: d[I33_LND_00],
        dlnd_p1: d[I33_LND_P1],
        dln_t_m1: d[I33_LNT_M1],
        dln_t_00: d[I33_LNT_00],
        dln_t_p1: d[I33_LNT_P1],
        dw_m1: d[I33_W_M1],
        dw_00: d[I33_W_00],
        dw_p1: d[I33_W_P1],
        dln_r_m1: d[I33_LNR_M1],
        dln_r_00: d[I33_LNR_00],
        dln_r_p1: d[I33_LNR_P1],
        dv_m1: d[I33_V_M1],
        dv_00: d[I33_V_00],
        dv_p1: d[I33_V_P1],
        d_l_m1: d[I33_L_M1],
        d_l_00: d[I33_L_00],
        d_l_p1: d[I33_L_P1],
        d_hp_m1: d[I33_HP_M1],
        d_hp_00: d[I33_HP_00],
        d_hp_p1: d[I33_HP_P1],
        dw_div_wc_m1: d[I33_W_DIV_WC_M1],
        dw_div_wc_00: d[I33_W_DIV_WC_00],
        dw_div_wc_p1: d[I33_W_DIV_WC_P1],
        djrot_m1: d[I33_JROT_M1],
        djrot_00: d[I33_JROT_00],
        djrot_p1: d[I33_JROT_P1],
        dxtra1_m1: d[I33_XTRA1_M1],
        dxtra1_00: d[I33_XTRA1_00],
        dxtra1_p1: d[I33_XTRA1_P1],
        dxtra2_m1: d[I33_XTRA2_M1],
        dxtra2_00: d[I33_XTRA2_00],
        dxtra2_p1: d[I33_XTRA2_P1],
    }
}

#[inline]
fn wrap_single(val: f64, slot: usize, deriv: f64) -> AutoDiffRealStarOrder1 {
    let mut out = AutoDiffRealStarOrder1::constant(val);
    out.d1[slot] = deriv;
    out
}

#[inline]
fn wrap_eos_pair(
    val: f64,
    lnd_slot: usize,
    dlnd: f64,
    lnt_slot: usize,
    dlnt: f64,
) -> AutoDiffRealStarOrder1 {
    let mut out = AutoDiffRealStarOrder1::constant(val);
    out.d1[lnd_slot] = dlnd;
    out.d1[lnt_slot] = dlnt;
    out
}

#[inline]
fn w_cell(model: &StarModel, k: usize) -> f64 {
    model.aux.rsp.w[k]
}

/// Wraps $T_{k-1}$ wrt $\ln T_{k-1}$
/// (`wrap_T_m1` in `star/private/auto_diff_support.f90:186-195`).
#[must_use]
pub fn wrap_t_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let t = model.t[k - 1];
        wrap_single(t, I33_LNT_M1, t)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $T_k$ wrt $\ln T_k$
/// (`wrap_T_00` in `star/private/auto_diff_support.f90:197-204`).
#[must_use]
pub fn wrap_t_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let t = model.t[k];
    wrap_single(t, I33_LNT_00, t)
}

/// Wraps $T_{k+1}$ wrt $\ln T_{k+1}$
/// (`wrap_T_p1` in `star/private/auto_diff_support.f90:206-215`).
#[must_use]
pub fn wrap_t_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let t = model.t[k + 1];
        wrap_single(t, I33_LNT_P1, t)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln T_{k-1}$ wrt $\ln T_{k-1}$
/// (`wrap_lnT_m1` in `star/private/auto_diff_support.f90:217-226`).
#[must_use]
pub fn wrap_lnt_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.ln_t[k - 1], I33_LNT_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln T_k$ wrt $\ln T_k$
/// (`wrap_lnT_00` in `star/private/auto_diff_support.f90:228-235`).
#[must_use]
pub fn wrap_lnt_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.ln_t[k], I33_LNT_00, 1.0)
}

/// Wraps $\ln T_{k+1}$ wrt $\ln T_{k+1}$
/// (`wrap_lnT_p1` in `star/private/auto_diff_support.f90:237-246`).
#[must_use]
pub fn wrap_lnt_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.ln_t[k + 1], I33_LNT_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\Delta \ln T_k = \ln T_k - \ln T_{\mathrm{start},k}$ wrt $\ln T_k$
/// (`wrap_dxh_lnT` in `star/private/auto_diff_support.f90:248-255`).
#[must_use]
pub fn wrap_dxh_lnt(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.aux.dxh_lnt[k], I33_LNT_00, 1.0)
}

/// Wraps $\rho_{k+1}$ wrt $\ln\rho_{k+1}$
/// (`wrap_d_p1` in `star/private/auto_diff_support.f90:277-286`).
#[must_use]
pub fn wrap_d_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let d = model.rho[k + 1];
        wrap_single(d, I33_LND_P1, d)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\rho_{\mathrm{start},k-1}$ wrt $\ln\rho_{k-1}$
/// (`wrap_d_m1_start` in `star/private/auto_diff_support.f90:288-297`).
#[must_use]
pub fn wrap_d_m1_start(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let d = model.aux.rho_start[k - 1];
        wrap_single(d, I33_LND_M1, d)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\rho_{\mathrm{start},k}$ wrt $\ln\rho_k$
/// (`wrap_d_00_start` in `star/private/auto_diff_support.f90:299-306`).
#[must_use]
pub fn wrap_d_00_start(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let d = model.aux.rho_start[k];
    wrap_single(d, I33_LND_00, d)
}

/// Wraps $\rho_{\mathrm{start},k+1}$ wrt $\ln\rho_{k+1}$
/// (`wrap_d_p1_start` in `star/private/auto_diff_support.f90:308-317`).
#[must_use]
pub fn wrap_d_p1_start(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let d = model.aux.rho_start[k + 1];
        wrap_single(d, I33_LND_P1, d)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln\rho_{k-1}$ wrt $\ln\rho_{k-1}$
/// (`wrap_lnd_m1` in `star/private/auto_diff_support.f90:319-328`).
#[must_use]
pub fn wrap_lnd_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.lnd[k - 1], I33_LND_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln\rho_k$ wrt $\ln\rho_k$
/// (`wrap_lnd_00` in `star/private/auto_diff_support.f90:330-337`).
#[must_use]
pub fn wrap_lnd_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.lnd[k], I33_LND_00, 1.0)
}

/// Wraps $\ln\rho_{k+1}$ wrt $\ln\rho_{k+1}$
/// (`wrap_lnd_p1` in `star/private/auto_diff_support.f90:339-348`).
#[must_use]
pub fn wrap_lnd_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.lnd[k + 1], I33_LND_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\Delta\ln\rho_k = \ln\rho_k - \ln\rho_{\mathrm{start},k}$ wrt $\ln\rho_k$
/// (`wrap_dxh_lnd` in `star/private/auto_diff_support.f90:350-357`).
#[must_use]
pub fn wrap_dxh_lnd(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.aux.dxh_lnd[k], I33_LND_00, 1.0)
}

fn wrap_w_m1_ad(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(w_cell(model, k - 1), I33_W_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

fn wrap_w_00_ad(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(w_cell(model, k), I33_W_00, 1.0)
}

/// Wraps $w_{k+1}$ wrt $w_{k+1}$
/// (`wrap_w_p1` in `star/private/auto_diff_support.f90:379-388`).
#[must_use]
pub fn wrap_w_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(w_cell(model, k + 1), I33_W_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Returns $e_{\mathrm{trb,start},k} = w_{\mathrm{start},k}^2$
/// (`get_etrb_start` in `star/private/auto_diff_support.f90:396-400`).
#[must_use]
pub fn get_etrb_start(model: &StarModel, k: usize) -> f64 {
    spyres_math::pow2(model.aux.rsp.w_start[k])
}

/// Returns convective velocity scale $w_k$
/// (`get_w` in `star/private/auto_diff_support.f90:415-419`).
#[must_use]
pub fn get_w(model: &StarModel, k: usize) -> f64 {
    w_cell(model, k)
}

/// Returns start-of-step convective velocity scale $w_{\mathrm{start},k}$
/// (`get_w_start` in `star/private/auto_diff_support.f90:421-425`).
#[must_use]
pub fn get_w_start(model: &StarModel, k: usize) -> f64 {
    model.aux.rsp.w_start[k]
}

/// Wraps $e_{\mathrm{trb},k-1} = w_{k-1}^2$
/// (`wrap_etrb_m1` in `star/private/auto_diff_support.f90:427-432`).
#[must_use]
pub fn wrap_etrb_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_w_m1_ad(model, k).pow2()
}

/// Wraps $e_{\mathrm{trb},k} = w_k^2$
/// (`wrap_etrb_00` in `star/private/auto_diff_support.f90:434-439`).
#[must_use]
pub fn wrap_etrb_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_w_00_ad(model, k).pow2()
}

/// Wraps $e_{\mathrm{trb},k+1} = w_{k+1}^2$
/// (`wrap_etrb_p1` in `star/private/auto_diff_support.f90:441-446`).
#[must_use]
pub fn wrap_etrb_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_w_p1(model, k).pow2()
}

/// Wraps $\kappa_{k-1}$ wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_kap_m1` in `star/private/auto_diff_support.f90:448-458`).
#[must_use]
pub fn wrap_kap_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_eos_pair(
            model.opacity[k - 1],
            I33_LND_M1,
            model.d_opacity_dlnd[k - 1],
            I33_LNT_M1,
            model.d_opacity_dlnt[k - 1],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\kappa_k$ wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_kap_00` in `star/private/auto_diff_support.f90:460-468`).
#[must_use]
pub fn wrap_kap_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_eos_pair(
        model.opacity[k],
        I33_LND_00,
        model.d_opacity_dlnd[k],
        I33_LNT_00,
        model.d_opacity_dlnt[k],
    )
}

/// Wraps $\kappa_{k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_kap_p1` in `star/private/auto_diff_support.f90:470-480`).
///
/// Reproduces the upstream MESA `26.4.1` quirk (`#169`, `#1302`) that divides
/// `d_opacity_dlnd(k+1)` by `rho(k+1)` when populating the `i_lnd_p1` slot.
#[must_use]
pub fn wrap_kap_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_pair(
            model.opacity[k + 1],
            I33_LND_P1,
            model.d_opacity_dlnd[k + 1] / model.rho[k + 1],
            I33_LNT_P1,
            model.d_opacity_dlnt[k + 1],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific entropy $s_{k-1}$ wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_s_m1` in `star/private/auto_diff_support.f90:482-492`).
#[must_use]
pub fn wrap_s_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let s = model.entropy[k - 1];
        wrap_eos_pair(
            s,
            I33_LND_M1,
            model.ln_s_ad[k - 1].d1[I24_LND_00] * s,
            I33_LNT_M1,
            model.ln_s_ad[k - 1].d1[I24_LNT_00] * s,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific entropy $s_k$ wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_s_00` in `star/private/auto_diff_support.f90:494-502`).
#[must_use]
pub fn wrap_s_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let s = model.entropy[k];
    wrap_eos_pair(
        s,
        I33_LND_00,
        model.ln_s_ad[k].d1[I24_LND_00] * s,
        I33_LNT_00,
        model.ln_s_ad[k].d1[I24_LNT_00] * s,
    )
}

/// Wraps specific entropy $s_{k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_s_p1` in `star/private/auto_diff_support.f90:504-514`).
#[must_use]
pub fn wrap_s_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let s = model.entropy[k + 1];
        wrap_eos_pair(
            s,
            I33_LND_P1,
            model.ln_s_ad[k + 1].d1[I24_LND_00] * s,
            I33_LNT_P1,
            model.ln_s_ad[k + 1].d1[I24_LNT_00] * s,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific internal energy $e_{k-1}$ wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_e_m1` in `star/private/auto_diff_support.f90:516-526`).
#[must_use]
pub fn wrap_e_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let e = model.energy[k - 1];
        wrap_eos_pair(
            e,
            I33_LND_M1,
            model.ln_e_ad[k - 1].d1[I24_LND_00] * e,
            I33_LNT_M1,
            model.ln_e_ad[k - 1].d1[I24_LNT_00] * e,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific internal energy $e_{k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_e_p1` in `star/private/auto_diff_support.f90:538-548`).
#[must_use]
pub fn wrap_e_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let e = model.energy[k + 1];
        wrap_eos_pair(
            e,
            I33_LND_P1,
            model.ln_e_ad[k + 1].d1[I24_LND_00] * e,
            I33_LNT_P1,
            model.ln_e_ad[k + 1].d1[I24_LNT_00] * e,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $P_{\mathrm{eos},k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_Peos_p1` in `star/private/auto_diff_support.f90:572-582`).
#[must_use]
pub fn wrap_peos_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let p = model.peos[k + 1];
        let lp = &model.ln_peos_ad[k + 1];
        wrap_eos_pair(
            p,
            I33_LND_P1,
            p * lp.d1[I24_LND_00],
            I33_LNT_P1,
            p * lp.d1[I24_LNT_00],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln P_{\mathrm{eos},k-1}$ wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_lnPeos_m1` in `star/private/auto_diff_support.f90:584-594`).
#[must_use]
pub fn wrap_lnpeos_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        let lp = &model.ln_peos_ad[k - 1];
        wrap_eos_pair(
            model.ln_peos[k - 1],
            I33_LND_M1,
            lp.d1[I24_LND_00],
            I33_LNT_M1,
            lp.d1[I24_LNT_00],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln P_{\mathrm{eos},k}$ wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_lnPeos_00` in `star/private/auto_diff_support.f90:596-604`).
#[must_use]
pub fn wrap_lnpeos_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let lp = &model.ln_peos_ad[k];
    wrap_eos_pair(
        model.ln_peos[k],
        I33_LND_00,
        lp.d1[I24_LND_00],
        I33_LNT_00,
        lp.d1[I24_LNT_00],
    )
}

/// Wraps $\ln P_{\mathrm{eos},k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_lnPeos_p1` in `star/private/auto_diff_support.f90:606-616`).
#[must_use]
pub fn wrap_lnpeos_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        let lp = &model.ln_peos_ad[k + 1];
        wrap_eos_pair(
            model.ln_peos[k + 1],
            I33_LND_P1,
            lp.d1[I24_LND_00],
            I33_LNT_P1,
            lp.d1[I24_LNT_00],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

fn wrap_eos_slot_p1(
    model: &StarModel,
    k: usize,
    val: f64,
    eos_slot: usize,
) -> AutoDiffRealStarOrder1 {
    wrap_eos_pair(
        val,
        I33_LND_P1,
        model.eos_d_dlnd[k + 1][eos_slot],
        I33_LNT_P1,
        model.eos_d_dlnt[k + 1][eos_slot],
    )
}

/// Wraps $\chi_{\rho,k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_ChiRho_p1` in `star/private/auto_diff_support.f90:642-653`).
#[must_use]
pub fn wrap_chi_rho_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(model, k, model.chi_rho[k + 1], I_CHI_RHO)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\chi_{T,k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_ChiT_p1` in `star/private/auto_diff_support.f90:679-690`).
#[must_use]
pub fn wrap_chi_t_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(model, k, model.chi_t[k + 1], I_CHI_T)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $c_{P,k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_Cp_p1` in `star/private/auto_diff_support.f90:716-727`).
#[must_use]
pub fn wrap_cp_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(model, k, model.cp[k + 1], I_CP)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\nabla_{\mathrm{ad},k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_grad_ad_p1` in `star/private/auto_diff_support.f90:753-764`).
#[must_use]
pub fn wrap_grad_ad_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(model, k, model.grada[k + 1], I_GRAD_AD)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\Gamma_{1,k-1}$ wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_gamma1_m1` in `star/private/auto_diff_support.f90:766-777`).
#[must_use]
pub fn wrap_gamma1_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_eos_pair(
            model.gamma1[k - 1],
            I33_LND_M1,
            model.eos_d_dlnd[k - 1][I_GAMMA1],
            I33_LNT_M1,
            model.eos_d_dlnt[k - 1][I_GAMMA1],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\Gamma_{1,k}$ wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_gamma1_00` in `star/private/auto_diff_support.f90:779-788`).
#[must_use]
pub fn wrap_gamma1_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_eos_pair(
        model.gamma1[k],
        I33_LND_00,
        model.eos_d_dlnd[k][I_GAMMA1],
        I33_LNT_00,
        model.eos_d_dlnt[k][I_GAMMA1],
    )
}

/// Wraps $\Gamma_{1,k+1}$ wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_gamma1_p1` in `star/private/auto_diff_support.f90:790-801`).
#[must_use]
pub fn wrap_gamma1_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(model, k, model.gamma1[k + 1], I_GAMMA1)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `latent_ddlnT(k-1)` wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_latent_ddlnT_m1` in `star/private/auto_diff_support.f90:803-814`).
#[must_use]
pub fn wrap_latent_ddlnt_m1(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_eos_pair(
            model.aux.latent_ddlnt[k - 1],
            I33_LND_M1,
            model.eos_d_dlnd[k - 1][I_LATENT_DDLNT],
            I33_LNT_M1,
            model.eos_d_dlnt[k - 1][I_LATENT_DDLNT],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `latent_ddlnT(k)` wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_latent_ddlnT_00` in `star/private/auto_diff_support.f90:816-825`).
#[must_use]
pub fn wrap_latent_ddlnt_00(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    wrap_eos_pair(
        model.aux.latent_ddlnt[k],
        I33_LND_00,
        model.eos_d_dlnd[k][I_LATENT_DDLNT],
        I33_LNT_00,
        model.eos_d_dlnt[k][I_LATENT_DDLNT],
    )
}

/// Wraps `latent_ddlnT(k+1)` wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_latent_ddlnT_p1` in `star/private/auto_diff_support.f90:827-838`).
#[must_use]
pub fn wrap_latent_ddlnt_p1(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(
            model,
            k,
            model.aux.latent_ddlnt[k + 1],
            I_LATENT_DDLNT,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `latent_ddlnRho(k-1)` wrt $(\ln\rho_{k-1}, \ln T_{k-1})$
/// (`wrap_latent_ddlnRho_m1` in `star/private/auto_diff_support.f90:840-851`).
#[must_use]
pub fn wrap_latent_ddlnrho_m1(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_eos_pair(
            model.aux.latent_ddlnrho[k - 1],
            I33_LND_M1,
            model.eos_d_dlnd[k - 1][I_LATENT_DDLNRHO],
            I33_LNT_M1,
            model.eos_d_dlnt[k - 1][I_LATENT_DDLNRHO],
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `latent_ddlnRho(k)` wrt $(\ln\rho_k, \ln T_k)$
/// (`wrap_latent_ddlnRho_00` in `star/private/auto_diff_support.f90:853-862`).
#[must_use]
pub fn wrap_latent_ddlnrho_00(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    wrap_eos_pair(
        model.aux.latent_ddlnrho[k],
        I33_LND_00,
        model.eos_d_dlnd[k][I_LATENT_DDLNRHO],
        I33_LNT_00,
        model.eos_d_dlnt[k][I_LATENT_DDLNRHO],
    )
}

/// Wraps `latent_ddlnRho(k+1)` wrt $(\ln\rho_{k+1}, \ln T_{k+1})$
/// (`wrap_latent_ddlnRho_p1` in `star/private/auto_diff_support.f90:864-875`).
#[must_use]
pub fn wrap_latent_ddlnrho_p1(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_eos_slot_p1(
            model,
            k,
            model.aux.latent_ddlnrho[k + 1],
            I_LATENT_DDLNRHO,
        )
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps luminosity $L_{k-1}$ wrt $L_{k-1}$
/// (`wrap_L_m1` in `star/private/auto_diff_support.f90:877-886`).
#[must_use]
pub fn wrap_l_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.lum[k - 1], I33_L_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps luminosity $L_k$ wrt $L_k$
/// (`wrap_L_00` in `star/private/auto_diff_support.f90:888-895`).
#[must_use]
pub fn wrap_l_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.lum[k], I33_L_00, 1.0)
}

/// Wraps luminosity $L_{k+1}$ wrt $L_{k+1}$ (or constant `L_center` at the center)
/// (`wrap_L_p1` in `star/private/auto_diff_support.f90:897-909`).
#[must_use]
pub fn wrap_l_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.lum[k + 1], I33_L_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::constant(model.l_center)
    }
}

fn wrap_r_00_33(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    let r = model.r[k];
    wrap_single(r, I33_LNR_00, r)
}

/// Wraps $\ln R_{k-1}$ wrt $\ln R_{k-1}$
/// (`wrap_lnR_m1` in `star/private/auto_diff_support.f90:944-953`).
#[must_use]
pub fn wrap_lnr_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.ln_r[k - 1], I33_LNR_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\ln R_k$ wrt $\ln R_k$
/// (`wrap_lnR_00` in `star/private/auto_diff_support.f90:955-962`).
#[must_use]
pub fn wrap_lnr_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.ln_r[k], I33_LNR_00, 1.0)
}

/// Wraps $\ln R_{k+1}$ wrt $\ln R_{k+1}$, or constant $\ln(\max(1, r_{\mathrm{center}}))$
/// at the center (`wrap_lnR_p1` in `star/private/auto_diff_support.f90:964-975`).
#[must_use]
pub fn wrap_lnr_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.ln_r[k + 1], I33_LNR_P1, 1.0)
    } else {
        // `auto_diff_support.o`: `maxsd .LC0(%rip), %xmm0` (`dst = r_center`).
        AutoDiffRealStarOrder1::constant(spyres_math::log(
            spyres_autodiff::f_max_mesa(model.r_center, 1.0),
        ))
    }
}

/// Wraps $\Delta\ln R_k = \ln R_k - \ln R_{\mathrm{start},k}$ wrt $\ln R_k$
/// (`wrap_dxh_lnR` in `star/private/auto_diff_support.f90:977-984`).
#[must_use]
pub fn wrap_dxh_lnr(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.aux.dxh_lnr[k], I33_LNR_00, 1.0)
}

/// Wraps $\Delta v_{\mathrm{face},k}$ (dispatching to [`wrap_dxh_u_face`] when
/// `u_flag` is set) (`wrap_dxh_v_face` in `star/private/auto_diff_support.f90:986-997`).
///
/// # Errors
/// As [`wrap_dxh_u_face`].
pub fn wrap_dxh_v_face(
    model: &StarModel,
    k: usize,
) -> Result<AutoDiffRealStarOrder1, StarError> {
    if model.controls.u_flag {
        return wrap_dxh_u_face(model, k);
    }
    Ok(wrap_single(model.aux.dxh_v[k], I33_V_00, 1.0))
}

/// Mass-weighted face interpolation weights $(\alpha_k, \beta_k)$ with
/// `face_value(k) = alfa*cell_value(k) + beta*cell_value(k-1)`
/// (`get_face_weights_ad_support` in
/// `star/private/auto_diff_support.f90:1020-1028`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the surface face `k == 1`, where
/// upstream calls `mesa_error` (`:1025`).
pub fn get_face_weights_ad_support(
    model: &StarModel,
    k: usize,
) -> Result<(f64, f64), StarError> {
    if k == 0 {
        return Err(StarError::InvalidInput(String::from(
            "bad k==1 for get_face_weights (star/private/auto_diff_support.f90:1025)",
        )));
    }
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    let beta = 1.0 - alfa;
    Ok((alfa, beta))
}

/// Wraps face effective gravity $g_{\mathrm{eff},k} = [f_{P,\mathrm{rot},k}] G m_{\mathrm{grav},k} / r^2$
/// (`wrap_geff_face` in `star/private/auto_diff_support.f90:1000-1018`).
#[must_use]
pub fn wrap_geff_face(
    model: &StarModel,
    k: usize,
    include_mlt_in_velocity_time_centering: bool,
) -> AutoDiffRealStarOrder1 {
    let r2 = if include_mlt_in_velocity_time_centering {
        let mut r_tc = wrap_r_00_33(model, k);
        if model.controls.using_velocity_time_centering {
            r_tc = (r_tc + model.aux.r_start[k]) * 0.5;
        }
        r_tc.pow2()
    } else {
        wrap_r_00_33(model, k).pow2()
    };
    let gm = model.cgrav[k] * model.m_grav[k];
    if model.controls.rotation_flag
        && model.controls.use_gravity_rotation_correction
    {
        let fp_rot = star24_to_star33(&wrap_fp_rot_00(model, k));
        (fp_rot * gm) / r2
    } else {
        AutoDiffRealStarOrder1::constant(gm) / r2
    }
}

/// Wraps mass-weighted face velocity increment $\Delta u_{\mathrm{face},k}$ wrt
/// $(u_{k-1}, u_k)$ (`wrap_dxh_u_face` in `star/private/auto_diff_support.f90:1030-1049`).
///
/// # Errors
/// As [`get_face_weights_ad_support`] (unreachable: `k > 1` on that path).
pub fn wrap_dxh_u_face(
    model: &StarModel,
    k: usize,
) -> Result<AutoDiffRealStarOrder1, StarError> {
    let mut out = AutoDiffRealStarOrder1::zero();
    if k == 0 {
        out.val = model.aux.dxh_u[0];
        out.d1[I33_V_00] = 1.0;
    } else {
        let (alpha, beta) = get_face_weights_ad_support(model, k)?;
        out.val = alpha * model.aux.dxh_u[k] + beta * model.aux.dxh_u[k - 1];
        out.d1[I33_V_00] = alpha;
        out.d1[I33_V_M1] = beta;
    }
    Ok(out)
}

/// Wraps shifted contact face velocity $u_{\mathrm{face},k-1}$ into the cell-$k$
/// stencil (`wrap_u_face_m1` in `star/private/auto_diff_support.f90:1052-1058`).
#[must_use]
pub fn wrap_u_face_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        shift_m1_33(&star24_to_star33(&model.aux.u_face_ad[k - 1]))
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps contact face velocity $u_{\mathrm{face},k}$ in the cell-$k$ stencil
/// (`wrap_u_face_00` in `star/private/auto_diff_support.f90:1060-1065`).
#[must_use]
pub fn wrap_u_face_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    star24_to_star33(&model.aux.u_face_ad[k])
}

/// Wraps shifted contact face velocity $u_{\mathrm{face},k+1}$ into the cell-$k$
/// stencil (`wrap_u_face_p1` in `star/private/auto_diff_support.f90:1067-1073`).
#[must_use]
pub fn wrap_u_face_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        shift_p1_33(&star24_to_star33(&model.aux.u_face_ad[k + 1]))
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps cell velocity $u_{k+1}$ wrt $u_{k+1}$ (zero at $k = nz - 1$)
/// (`wrap_u_p1` in `star/private/auto_diff_support.f90:1224-1236`).
#[must_use]
pub fn wrap_u_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.u[k + 1], I33_V_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps optionally time-centered cell velocity $u_{k+1}$
/// (`wrap_opt_time_center_u_p1` in `star/private/auto_diff_support.f90:1258-1267`).
#[must_use]
pub fn wrap_opt_time_center_u_p1(
    model: &StarModel,
    k: usize,
) -> AutoDiffRealStarOrder1 {
    if k + 1 == model.nz {
        return AutoDiffRealStarOrder1::zero();
    }
    let v_tc = wrap_u_p1(model, k);
    if model.controls.using_velocity_time_centering {
        (v_tc + model.u_start[k + 1]) * 0.5
    } else {
        v_tc
    }
}

/// Wraps pressure scale height $H_{P,k-1}$ wrt $H_{P,k-1}$
/// (`wrap_Hp_m1` in `star/private/auto_diff_support.f90:1270-1279`).
#[must_use]
pub fn wrap_hp_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.aux.rsp.hp_face[k - 1], I33_HP_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $(\omega/\omega_{\mathrm{crit}})_{k-1}$ wrt itself
/// (`wrap_w_div_wc_m1` in `star/private/auto_diff_support.f90:1302-1311`).
#[must_use]
pub fn wrap_w_div_wc_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.aux.w_div_wc[k - 1], I33_W_DIV_WC_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $(\omega/\omega_{\mathrm{crit}})_k$ wrt itself
/// (`wrap_w_div_wc_00` in `star/private/auto_diff_support.f90:1313-1320`).
#[must_use]
pub fn wrap_w_div_wc_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.aux.w_div_wc[k], I33_W_DIV_WC_00, 1.0)
}

/// Wraps $(\omega/\omega_{\mathrm{crit}})_{k+1}$ wrt itself
/// (`wrap_w_div_wc_p1` in `star/private/auto_diff_support.f90:1322-1331`).
#[must_use]
pub fn wrap_w_div_wc_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.aux.w_div_wc[k + 1], I33_W_DIV_WC_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific angular momentum $j_{\mathrm{rot},k-1}$ wrt $j_{\mathrm{rot},k-1}$
/// (`wrap_jrot_m1` in `star/private/auto_diff_support.f90:1334-1343`).
#[must_use]
pub fn wrap_jrot_m1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(model.j_rot[k - 1], I33_JROT_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps specific angular momentum $j_{\mathrm{rot},k}$ wrt $j_{\mathrm{rot},k}$
/// (`wrap_jrot_00` in `star/private/auto_diff_support.f90:1345-1352`).
#[must_use]
pub fn wrap_jrot_00(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    wrap_single(model.j_rot[k], I33_JROT_00, 1.0)
}

/// Wraps specific angular momentum $j_{\mathrm{rot},k+1}$ wrt $j_{\mathrm{rot},k+1}$
/// (`wrap_jrot_p1` in `star/private/auto_diff_support.f90:1354-1363`).
#[must_use]
pub fn wrap_jrot_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(model.j_rot[k + 1], I33_JROT_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

fn i_rot_ad_at(
    model: &StarModel,
    k: usize,
    i_rot_ad: Option<&[AutoDiffRealStarOrder1]>,
) -> AutoDiffRealStarOrder1 {
    if let Some(arr) = i_rot_ad {
        arr[k]
    } else {
        wrap_single(model.aux.i_rot[k], I33_LNR_00, model.aux.d_i_rot_dlnr[k])
    }
}

/// Wraps $\Omega_{k-1} = j_{\mathrm{rot},k-1} / i_{\mathrm{rot},k-1}$
/// (`wrap_omega_m1` in `star/private/auto_diff_support.f90:1366-1375`).
#[must_use]
pub fn wrap_omega_m1(
    model: &StarModel,
    k: usize,
    i_rot_ad: Option<&[AutoDiffRealStarOrder1]>,
) -> AutoDiffRealStarOrder1 {
    let jrot_m1 = wrap_jrot_m1(model, k);
    if k > 0 {
        jrot_m1 / shift_m1_33(&i_rot_ad_at(model, k - 1, i_rot_ad))
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps $\Omega_k = j_{\mathrm{rot},k} / i_{\mathrm{rot},k}$
/// (`wrap_omega_00` in `star/private/auto_diff_support.f90:1377-1383`).
#[must_use]
pub fn wrap_omega_00(
    model: &StarModel,
    k: usize,
    i_rot_ad: Option<&[AutoDiffRealStarOrder1]>,
) -> AutoDiffRealStarOrder1 {
    wrap_jrot_00(model, k) / i_rot_ad_at(model, k, i_rot_ad)
}

/// Wraps $\Omega_{k+1} = j_{\mathrm{rot},k+1} / i_{\mathrm{rot},k+1}$
/// (`wrap_omega_p1` in `star/private/auto_diff_support.f90:1385-1394`).
#[must_use]
pub fn wrap_omega_p1(
    model: &StarModel,
    k: usize,
    i_rot_ad: Option<&[AutoDiffRealStarOrder1]>,
) -> AutoDiffRealStarOrder1 {
    let jrot_p1 = wrap_jrot_p1(model, k);
    if k + 1 < model.nz {
        jrot_p1 / shift_p1_33(&i_rot_ad_at(model, k + 1, i_rot_ad))
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `xtra1` seed derivative at $k-1$
/// (`wrap_xtra1_m1` in `star/private/auto_diff_support.f90:1397-1406`).
#[must_use]
pub fn wrap_xtra1_m1(k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(0.0, I33_XTRA1_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `xtra1` seed derivative at $k$
/// (`wrap_xtra1_00` in `star/private/auto_diff_support.f90:1408-1415`).
#[must_use]
pub fn wrap_xtra1_00() -> AutoDiffRealStarOrder1 {
    wrap_single(0.0, I33_XTRA1_00, 1.0)
}

/// Wraps `xtra1` seed derivative at $k+1$
/// (`wrap_xtra1_p1` in `star/private/auto_diff_support.f90:1417-1426`).
#[must_use]
pub fn wrap_xtra1_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(0.0, I33_XTRA1_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `xtra2` seed derivative at $k-1$
/// (`wrap_xtra2_m1` in `star/private/auto_diff_support.f90:1429-1438`).
#[must_use]
pub fn wrap_xtra2_m1(k: usize) -> AutoDiffRealStarOrder1 {
    if k > 0 {
        wrap_single(0.0, I33_XTRA2_M1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

/// Wraps `xtra2` seed derivative at $k$
/// (`wrap_xtra2_00` in `star/private/auto_diff_support.f90:1440-1447`).
#[must_use]
pub fn wrap_xtra2_00() -> AutoDiffRealStarOrder1 {
    wrap_single(0.0, I33_XTRA2_00, 1.0)
}

/// Wraps `xtra2` seed derivative at $k+1$
/// (`wrap_xtra2_p1` in `star/private/auto_diff_support.f90:1449-1458`).
#[must_use]
pub fn wrap_xtra2_p1(model: &StarModel, k: usize) -> AutoDiffRealStarOrder1 {
    if k + 1 < model.nz {
        wrap_single(0.0, I33_XTRA2_P1, 1.0)
    } else {
        AutoDiffRealStarOrder1::zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::state::star_ad::StarAdExt;

    fn sample_model(nz: usize) -> StarModel {
        let mut model = StarModel::new(
            nz,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.aux.resize(nz, 1);
        model.aux.rsp.resize(nz);
        model.l_center = 123.0;
        model.r_center = 1.0e8;
        for k in 0..nz {
            let kf = k as f64;
            model.t[k] = 1.0e5 * (kf + 1.0);
            model.ln_t[k] = spyres_math::log(model.t[k]);
            model.rho[k] = 1.0e-3 * (kf + 1.0);
            model.lnd[k] = spyres_math::log(model.rho[k]);
            model.aux.rho_start[k] = 0.9 * model.rho[k];
            model.aux.dxh_lnt[k] = 0.01 * (kf + 1.0);
            model.aux.dxh_lnd[k] = -0.02 * (kf + 1.0);
            model.aux.dxh_lnr[k] = 0.03 * (kf + 1.0);
            model.aux.dxh_v[k] = 10.0 * (kf + 1.0);
            model.aux.dxh_u[k] = -5.0 * (kf + 1.0);
            model.dq[k] = 1.0 / (nz as f64);
            model.aux.rsp.w[k] = 100.0 * (kf + 1.0);
            model.aux.rsp.w_start[k] = 90.0 * (kf + 1.0);
            model.aux.rsp.hp_face[k] = 1.0e9 * (kf + 1.0);
            model.opacity[k] = 0.4 + 0.1 * kf;
            model.d_opacity_dlnd[k] = 0.2 * (kf + 1.0);
            model.d_opacity_dlnt[k] = -0.3 * (kf + 1.0);
            model.entropy[k] = 1.0e8 * (kf + 1.0);
            model.ln_s_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
                spyres_math::log(model.entropy[k]),
                -0.1,
                0.5,
            );
            model.energy[k] = 1.0e14 * (kf + 1.0);
            model.ln_e_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
                spyres_math::log(model.energy[k]),
                0.2,
                0.8,
            );
            model.peos[k] = 1.0e6 * (kf + 1.0);
            model.ln_peos[k] = spyres_math::log(model.peos[k]);
            model.ln_peos_ad[k] =
                StarAdOrder1::from_dlnd_dlnt_00(model.ln_peos[k], 1.1, 2.2);
            model.chi_rho[k] = 1.1;
            model.chi_t[k] = 2.2;
            model.cp[k] = 3.3e8;
            model.grada[k] = 0.4;
            model.gamma1[k] = 5.0 / 3.0;
            model.aux.latent_ddlnt[k] = 0.05 * (kf + 1.0);
            model.aux.latent_ddlnrho[k] = -0.04 * (kf + 1.0);
            for slot in [
                I_CHI_RHO,
                I_CHI_T,
                I_CP,
                I_GRAD_AD,
                I_GAMMA1,
                I_LATENT_DDLNT,
                I_LATENT_DDLNRHO,
            ] {
                model.eos_d_dlnd[k][slot] = 0.11 * ((slot + 1) as f64);
                model.eos_d_dlnt[k][slot] = -0.22 * ((slot + 1) as f64);
            }
            model.lum[k] = 1.0e33 * (kf + 1.0);
            model.r[k] = 1.0e11 / (kf + 1.0);
            model.ln_r[k] = spyres_math::log(model.r[k]);
            model.aux.r_start[k] = 0.99 * model.r[k];
            model.u[k] = 200.0 * (kf + 1.0);
            model.u_start[k] = 150.0 * (kf + 1.0);
            model.aux.u_face_ad[k] =
                StarAdOrder1::from_dlnd_dlnt_00(50.0 * (kf + 1.0), 0.01, 0.02);
            model.cgrav[k] = 6.67e-8;
            model.m_grav[k] = 2.0e33;
            model.aux.fp_rot[k] = 0.95;
            model.aux.w_div_wc[k] = 0.1 * (kf + 1.0);
            model.j_rot[k] = 1.0e18 * (kf + 1.0);
            model.aux.i_rot[k] = 1.0e22 * (kf + 1.0);
            model.aux.d_i_rot_dlnr[k] = 2.0 * model.aux.i_rot[k];
        }
        model
    }

    #[test]
    fn test_unwrap_and_shifts() {
        let mut d1 = [0.0; STAR_ORDER1_VARS];
        for (i, item) in d1.iter_mut().enumerate() {
            *item = (i + 1) as f64;
        }
        let ad = AutoDiffRealStarOrder1::new(42.5, d1);
        let u = unwrap(&ad);
        assert_eq!(u.val, 42.5);
        assert_eq!(u.dlnd_m1, 1.0);
        assert_eq!(u.dxtra2_p1, 33.0);
        assert_eq!(shift_p1_33(&ad).d1[I33_LND_P1], 2.0);
        assert_eq!(shift_m1_33(&ad).d1[I33_LND_M1], 2.0);
    }

    #[test]
    fn test_all_unwired_wrappers_interior_and_boundary() {
        let mut model = sample_model(3);
        let k = 1;

        assert_eq!(wrap_t_m1(&model, 0).val, 0.0);
        assert_eq!(wrap_t_00(&model, k).d1[I33_LNT_00], model.t[k]);
        assert_eq!(wrap_t_p1(&model, 2).val, 0.0);
        assert_eq!(wrap_lnt_m1(&model, k).d1[I33_LNT_M1], 1.0);
        assert_eq!(wrap_lnt_00(&model, k).d1[I33_LNT_00], 1.0);
        assert_eq!(wrap_lnt_p1(&model, k).d1[I33_LNT_P1], 1.0);
        assert_eq!(wrap_dxh_lnt(&model, k).val, model.aux.dxh_lnt[k]);

        assert_eq!(wrap_d_p1(&model, k).d1[I33_LND_P1], model.rho[k + 1]);
        assert_eq!(wrap_d_m1_start(&model, k).val, model.aux.rho_start[k - 1]);
        assert_eq!(wrap_d_00_start(&model, k).val, model.aux.rho_start[k]);
        assert_eq!(wrap_d_p1_start(&model, k).val, model.aux.rho_start[k + 1]);
        assert_eq!(wrap_lnd_m1(&model, k).d1[I33_LND_M1], 1.0);
        assert_eq!(wrap_lnd_00(&model, k).d1[I33_LND_00], 1.0);
        assert_eq!(wrap_lnd_p1(&model, k).d1[I33_LND_P1], 1.0);
        assert_eq!(wrap_dxh_lnd(&model, k).val, model.aux.dxh_lnd[k]);

        assert_eq!(wrap_w_p1(&model, k).d1[I33_W_P1], 1.0);
        assert!((get_w(&model, k) - 200.0).abs() < 1e-12);
        assert_eq!(get_w_start(&model, k), 180.0);
        assert_eq!(get_etrb_start(&model, k), 180.0 * 180.0);
        assert!((wrap_etrb_m1(&model, k).d1[I33_W_M1] - 200.0).abs() < 1e-12);
        assert!((wrap_etrb_00(&model, k).d1[I33_W_00] - 400.0).abs() < 1e-12);
        assert!((wrap_etrb_p1(&model, k).d1[I33_W_P1] - 600.0).abs() < 1e-12);

        assert_eq!(
            wrap_kap_m1(&model, k).d1[I33_LND_M1],
            model.d_opacity_dlnd[0]
        );
        assert_eq!(
            wrap_kap_00(&model, k).d1[I33_LNT_00],
            model.d_opacity_dlnt[1]
        );
        assert_eq!(
            wrap_kap_p1(&model, k).d1[I33_LND_P1],
            model.d_opacity_dlnd[2] / model.rho[2]
        );

        assert!(wrap_s_m1(&model, k).val > 0.0);
        assert!(wrap_s_00(&model, k).d1[I33_LNT_00] > 0.0);
        assert!(wrap_s_p1(&model, k).d1[I33_LND_P1] < 0.0);
        assert!(wrap_e_m1(&model, k).val > 0.0);
        assert!(wrap_e_p1(&model, k).d1[I33_LNT_P1] > 0.0);

        assert_eq!(wrap_peos_p1(&model, k).val, model.peos[2]);
        assert_eq!(wrap_lnpeos_m1(&model, k).d1[I33_LND_M1], 1.1);
        assert_eq!(wrap_lnpeos_00(&model, k).d1[I33_LNT_00], 2.2);
        assert_eq!(wrap_lnpeos_p1(&model, k).val, model.ln_peos[2]);

        assert!(wrap_chi_rho_p1(&model, k).d1[I33_LND_P1] > 0.0);
        assert!(wrap_chi_t_p1(&model, k).d1[I33_LNT_P1] < 0.0);
        assert_eq!(wrap_cp_p1(&model, k).val, model.cp[2]);
        assert_eq!(wrap_grad_ad_p1(&model, k).val, model.grada[2]);
        assert!(wrap_gamma1_m1(&model, k).val > 1.0);
        assert!(wrap_gamma1_00(&model, k).val > 1.0);
        assert!(wrap_gamma1_p1(&model, k).val > 1.0);
        assert_eq!(
            wrap_latent_ddlnt_m1(&model, k).val,
            model.aux.latent_ddlnt[0]
        );
        assert_eq!(
            wrap_latent_ddlnt_00(&model, k).val,
            model.aux.latent_ddlnt[1]
        );
        assert_eq!(
            wrap_latent_ddlnt_p1(&model, k).val,
            model.aux.latent_ddlnt[2]
        );
        assert_eq!(
            wrap_latent_ddlnrho_m1(&model, k).val,
            model.aux.latent_ddlnrho[0]
        );
        assert_eq!(
            wrap_latent_ddlnrho_00(&model, k).val,
            model.aux.latent_ddlnrho[1]
        );
        assert_eq!(
            wrap_latent_ddlnrho_p1(&model, k).val,
            model.aux.latent_ddlnrho[2]
        );

        assert_eq!(wrap_l_m1(&model, k).d1[I33_L_M1], 1.0);
        assert_eq!(wrap_l_00(&model, k).d1[I33_L_00], 1.0);
        assert_eq!(wrap_l_p1(&model, 2).val, model.l_center);
        assert_eq!(wrap_lnr_m1(&model, k).d1[I33_LNR_M1], 1.0);
        assert_eq!(wrap_lnr_00(&model, k).d1[I33_LNR_00], 1.0);
        assert_eq!(wrap_lnr_p1(&model, 2).d1[I33_LNR_P1], 0.0);
        model.r_center = f64::NAN;
        assert_eq!(wrap_lnr_p1(&model, 2).val, 0.0);
        model.r_center = 1.0e8;
        assert_eq!(wrap_dxh_lnr(&model, k).val, model.aux.dxh_lnr[k]);

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.u_flag = false;
        }).unwrap();
        assert_eq!(wrap_dxh_v_face(&model, k).unwrap().d1[I33_V_00], 1.0);
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.u_flag = true;
        }).unwrap();
        assert_eq!(wrap_dxh_v_face(&model, k).unwrap().d1[I33_V_M1], 0.5);
        assert_eq!(wrap_dxh_u_face(&model, 0).unwrap().d1[I33_V_00], 1.0);
        assert!(get_face_weights_ad_support(&model, 0).is_err());

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rotation_flag = true;
            ctl_mut.use_gravity_rotation_correction = true;
        }).unwrap();
        let geff = wrap_geff_face(&model, k, false);
        assert!(geff.val > 0.0 && geff.d1[I33_LNR_00] < 0.0);

        assert_eq!(wrap_u_face_m1(&model, k).d1[I33_LND_M1], 0.01);
        assert_eq!(wrap_u_face_00(&model, k).d1[I33_LNT_00], 0.02);
        assert_eq!(wrap_u_face_p1(&model, k).d1[I33_LND_P1], 0.01);
        assert_eq!(wrap_u_p1(&model, k).d1[I33_V_P1], 1.0);
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.using_velocity_time_centering = true;
        }).unwrap();
        assert_eq!(wrap_opt_time_center_u_p1(&model, k).d1[I33_V_P1], 0.5);
        assert_eq!(wrap_hp_m1(&model, k).val, model.aux.rsp.hp_face[0]);

        assert_eq!(wrap_w_div_wc_m1(&model, k).d1[I33_W_DIV_WC_M1], 1.0);
        assert_eq!(wrap_w_div_wc_00(&model, k).d1[I33_W_DIV_WC_00], 1.0);
        assert_eq!(wrap_w_div_wc_p1(&model, k).d1[I33_W_DIV_WC_P1], 1.0);
        assert_eq!(wrap_jrot_m1(&model, k).d1[I33_JROT_M1], 1.0);
        assert_eq!(wrap_jrot_00(&model, k).d1[I33_JROT_00], 1.0);
        assert_eq!(wrap_jrot_p1(&model, k).d1[I33_JROT_P1], 1.0);

        assert!(wrap_omega_m1(&model, k, None).d1[I33_LNR_M1] < 0.0);
        assert!(wrap_omega_00(&model, k, None).d1[I33_JROT_00] > 0.0);
        assert!(wrap_omega_p1(&model, k, None).d1[I33_LNR_P1] < 0.0);

        assert_eq!(wrap_xtra1_m1(k).d1[I33_XTRA1_M1], 1.0);
        assert_eq!(wrap_xtra1_00().d1[I33_XTRA1_00], 1.0);
        assert_eq!(wrap_xtra1_p1(&model, k).d1[I33_XTRA1_P1], 1.0);
        assert_eq!(wrap_xtra2_m1(k).d1[I33_XTRA2_M1], 1.0);
        assert_eq!(wrap_xtra2_00().d1[I33_XTRA2_00], 1.0);
        assert_eq!(wrap_xtra2_p1(&model, k).d1[I33_XTRA2_P1], 1.0);
    }
}
