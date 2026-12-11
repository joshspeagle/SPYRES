// SPDX-License-Identifier: GPL-3.0-or-later
//! Three-cell stencil forward-mode automatic differentiation type
//! [`StarAdOrder1`] (`auto_diff_real_star_order1` in
//! `star/private/auto_diff_support.f90`).
//!
//! Tracks first-order directional derivatives of any cell-centered or
//! face-centered stellar structure quantity with respect to the primary
//! hydrodynamic variables across the 3-cell stencil $(k-1, k, k+1)$:
//! - `_m1`: outer neighbor cell $k-1$
//! - `_00`: current cell $k$
//! - `_p1`: inner neighbor cell $k+1$

use spyres_autodiff::DualOrder1;

/// Number of directional derivative slots in [`StarAdOrder1`] (9 hydro variable
/// families $\times$ 3 stencil cells `m1`, `00`, `p1`).
pub const NUM_STAR_AD_VARS: usize = 27;

/// MESA `d1Array` lane (1-based, `star_data/public/star_data_def.inc:255-288`)
/// of each [`StarAdOrder1`] slot: `lnd`, `lnT`, `lnR`, `L`, `v`, `w_div_wc`,
/// `w`, `Hp`, `jrot`. MESA's `xtra1` and `xtra2` lanes (6 of its 33) have no
/// slot here; no upstream equation unpacks them
/// (`star/private/star_utils.f90:1648-1658`).
pub const MESA_LANE: [usize; NUM_STAR_AD_VARS] = [
    1, 2, 3, 4, 5, 6, 10, 11, 12, 16, 17, 18, 13, 14, 15, 22, 23, 24, 7, 8, 9,
    19, 20, 21, 25, 26, 27,
];

/// Directional derivative slot for $\ln\rho_{k-1}$ (`i_lnd_m1`).
pub const I_LND_M1: usize = 0;
/// Directional derivative slot for $\ln\rho_k$ (`i_lnd_00`).
pub const I_LND_00: usize = 1;
/// Directional derivative slot for $\ln\rho_{k+1}$ (`i_lnd_p1`).
pub const I_LND_P1: usize = 2;

/// Directional derivative slot for $\ln T_{k-1}$ (`i_lnT_m1`).
pub const I_LNT_M1: usize = 3;
/// Directional derivative slot for $\ln T_k$ (`i_lnT_00`).
pub const I_LNT_00: usize = 4;
/// Directional derivative slot for $\ln T_{k+1}$ (`i_lnT_p1`).
pub const I_LNT_P1: usize = 5;

/// Directional derivative slot for $\ln R_{k-1}$ (`i_lnR_m1`).
pub const I_LNR_M1: usize = 6;
/// Directional derivative slot for $\ln R_k$ (`i_lnR_00`).
pub const I_LNR_00: usize = 7;
/// Directional derivative slot for $\ln R_{k+1}$ (`i_lnR_p1`).
pub const I_LNR_P1: usize = 8;

/// Directional derivative slot for $L_{k-1}$ (`i_L_m1`).
pub const I_L_M1: usize = 9;
/// Directional derivative slot for $L_k$ (`i_L_00`).
pub const I_L_00: usize = 10;
/// Directional derivative slot for $L_{k+1}$ (`i_L_p1`).
pub const I_L_P1: usize = 11;

/// Directional derivative slot for $v_{k-1}$ or $u_{k-1}$ (`i_v_m1`).
pub const I_V_M1: usize = 12;
/// Directional derivative slot for $v_k$ or $u_k$ (`i_v_00`).
pub const I_V_00: usize = 13;
/// Directional derivative slot for $v_{k+1}$ or $u_{k+1}$ (`i_v_p1`).
pub const I_V_P1: usize = 14;

/// Directional derivative slot for $(\omega/\omega_{\mathrm{crit}})_{k-1}$
/// (`i_w_div_wc_m1`, `star_data/public/star_data_def.inc:276`).
pub const I_W_DIV_WC_M1: usize = 15;
/// Directional derivative slot for $(\omega/\omega_{\mathrm{crit}})_k$
/// (`i_w_div_wc_00`, `star_data/public/star_data_def.inc:277`).
pub const I_W_DIV_WC_00: usize = 16;
/// Directional derivative slot for $(\omega/\omega_{\mathrm{crit}})_{k+1}$
/// (`i_w_div_wc_p1`, `star_data/public/star_data_def.inc:278`).
pub const I_W_DIV_WC_P1: usize = 17;

/// Directional derivative slot for turbulent velocity $w_{k-1}$ (`i_w_m1`).
pub const I_W_M1: usize = 18;
/// Directional derivative slot for turbulent velocity $w_k$ (`i_w_00`).
pub const I_W_00: usize = 19;
/// Directional derivative slot for turbulent velocity $w_{k+1}$ (`i_w_p1`).
pub const I_W_P1: usize = 20;

/// Directional derivative slot for pressure scale height $H_{P,k-1}$ (`i_Hp_m1`).
pub const I_HP_M1: usize = 21;
/// Directional derivative slot for pressure scale height $H_{P,k}$ (`i_Hp_00`).
pub const I_HP_00: usize = 22;
/// Directional derivative slot for pressure scale height $H_{P,k+1}$ (`i_Hp_p1`).
pub const I_HP_P1: usize = 23;

/// Directional derivative slot for $j_{\mathrm{rot},k-1}$
/// (`i_jrot_m1`, `star_data/public/star_data_def.inc:279`).
pub const I_JROT_M1: usize = 24;
/// Directional derivative slot for $j_{\mathrm{rot},k}$
/// (`i_jrot_00`, `star_data/public/star_data_def.inc:280`).
pub const I_JROT_00: usize = 25;
/// Directional derivative slot for $j_{\mathrm{rot},k+1}$
/// (`i_jrot_p1`, `star_data/public/star_data_def.inc:281`).
pub const I_JROT_P1: usize = 26;

/// First-order 3-cell stencil automatic differentiation scalar
/// (`auto_diff_real_star_order1` in MESA `star`), backed by [`DualOrder1<27>`].
pub type StarAdOrder1 = DualOrder1<NUM_STAR_AD_VARS>;

/// Three-cell stencil helper constructors and shift operations for
/// [`StarAdOrder1`].
pub trait StarAdExt: Sized {
    /// Zero constant (`val = 0.0`, `d1 = [0.0; 27]`).
    const ZERO: Self;
    /// Unit constant (`val = 1.0`, `d1 = [0.0; 27]`).
    const ONE: Self;

    /// Creates a seeded variable with `d1[slot] = 1.0` and all other partials
    /// equal to zero.
    #[must_use]
    fn variable(val: f64, slot: usize) -> Self;

    /// Creates a cell-$k$ thermodynamic quantity with known partials wrt
    /// $(\ln\rho_k, \ln T_k)$.
    #[must_use]
    fn from_dlnd_dlnt_00(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self;

    /// Creates a cell-$(k-1)$ thermodynamic quantity with known partials wrt
    /// $(\ln\rho_{k-1}, \ln T_{k-1})$.
    #[must_use]
    fn from_dlnd_dlnt_m1(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self;

    /// Creates a cell-$(k+1)$ thermodynamic quantity with known partials wrt
    /// $(\ln\rho_{k+1}, \ln T_{k+1})$.
    #[must_use]
    fn from_dlnd_dlnt_p1(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self;

    /// Shifts a quantity evaluated in cell $(k-1)$'s frame into cell $k$'s
    /// stencil (`shift_m1` in `star/private/auto_diff_support.f90:46-55`).
    #[must_use]
    fn shift_m1(&self) -> Self;

    /// Shifts a quantity evaluated in cell $(k+1)$'s frame into cell $k$'s
    /// stencil (`shift_p1` in `auto_diff_support.f90:35`).
    #[must_use]
    fn shift_p1(&self) -> Self;

    /// Cube root $x^{1/3}$.
    #[must_use]
    fn cbrt(self) -> Self;
}

impl StarAdExt for StarAdOrder1 {
    const ZERO: Self = Self::constant(0.0);
    const ONE: Self = Self::constant(1.0);

    #[inline]
    fn variable(val: f64, slot: usize) -> Self {
        Self::independent(val, slot)
    }

    #[inline]
    fn from_dlnd_dlnt_00(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self {
        let mut d1 = [0.0; NUM_STAR_AD_VARS];
        d1[I_LND_00] = d_dlnd;
        d1[I_LNT_00] = d_dlnt;
        Self { val, d1 }
    }

    #[inline]
    fn from_dlnd_dlnt_m1(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self {
        let mut d1 = [0.0; NUM_STAR_AD_VARS];
        d1[I_LND_M1] = d_dlnd;
        d1[I_LNT_M1] = d_dlnt;
        Self { val, d1 }
    }

    #[inline]
    fn from_dlnd_dlnt_p1(val: f64, d_dlnd: f64, d_dlnt: f64) -> Self {
        let mut d1 = [0.0; NUM_STAR_AD_VARS];
        d1[I_LND_P1] = d_dlnd;
        d1[I_LNT_P1] = d_dlnt;
        Self { val, d1 }
    }

    #[inline]
    fn shift_m1(&self) -> Self {
        let mut d1 = [0.0; NUM_STAR_AD_VARS];
        for grp in 0..NUM_STAR_AD_VARS / 3 {
            let b = 3 * grp;
            d1[b] = self.d1[b + 1];
            d1[b + 1] = self.d1[b + 2];
            d1[b + 2] = 0.0;
        }
        Self { val: self.val, d1 }
    }

    #[inline]
    fn shift_p1(&self) -> Self {
        let mut d1 = [0.0; NUM_STAR_AD_VARS];
        for grp in 0..NUM_STAR_AD_VARS / 3 {
            let b = 3 * grp;
            d1[b] = 0.0;
            d1[b + 1] = self.d1[b];
            d1[b + 2] = self.d1[b + 1];
        }
        Self { val: self.val, d1 }
    }

    #[inline]
    fn cbrt(self) -> Self {
        let c = if self.val < 0.0 {
            -spyres_math::pow(-self.val, 1.0 / 3.0)
        } else {
            spyres_math::pow(self.val, 1.0 / 3.0)
        };
        let dc = if c == 0.0 { 0.0 } else { 1.0 / (3.0 * c * c) };
        self.make_unary_operator(c, dc)
    }
}

/// `wrap` (`star/private/auto_diff_support.f90:115-180`): builds an
/// [`StarAdOrder1`] from a value and its stencil partials, each lane set
/// from the argument of the same name. MESA's `xtra1` and `xtra2` lanes
/// have no slot here (see [`MESA_LANE`]), so `u.dxtra*` are not stored.
#[must_use]
pub fn wrap(u: &crate::solver::auto_diff_unwired::UnwrappedStarAd) -> StarAdOrder1 {
    let mut var = StarAdOrder1::constant(u.val);
    var.d1[I_LND_M1] = u.dlnd_m1;
    var.d1[I_LND_00] = u.dlnd_00;
    var.d1[I_LND_P1] = u.dlnd_p1;
    var.d1[I_LNT_M1] = u.dln_t_m1;
    var.d1[I_LNT_00] = u.dln_t_00;
    var.d1[I_LNT_P1] = u.dln_t_p1;
    var.d1[I_W_M1] = u.dw_m1;
    var.d1[I_W_00] = u.dw_00;
    var.d1[I_W_P1] = u.dw_p1;
    var.d1[I_LNR_M1] = u.dln_r_m1;
    var.d1[I_LNR_00] = u.dln_r_00;
    var.d1[I_LNR_P1] = u.dln_r_p1;
    var.d1[I_V_M1] = u.dv_m1;
    var.d1[I_V_00] = u.dv_00;
    var.d1[I_V_P1] = u.dv_p1;
    var.d1[I_L_M1] = u.d_l_m1;
    var.d1[I_L_00] = u.d_l_00;
    var.d1[I_L_P1] = u.d_l_p1;
    var.d1[I_HP_M1] = u.d_hp_m1;
    var.d1[I_HP_00] = u.d_hp_00;
    var.d1[I_HP_P1] = u.d_hp_p1;
    var.d1[I_W_DIV_WC_M1] = u.dw_div_wc_m1;
    var.d1[I_W_DIV_WC_00] = u.dw_div_wc_00;
    var.d1[I_W_DIV_WC_P1] = u.dw_div_wc_p1;
    var.d1[I_JROT_M1] = u.djrot_m1;
    var.d1[I_JROT_00] = u.djrot_00;
    var.d1[I_JROT_P1] = u.djrot_p1;
    var
}
