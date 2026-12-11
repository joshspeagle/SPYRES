// SPDX-License-Identifier: GPL-3.0-or-later
//! Time-dependent Radial Stellar Pulsation (`RSP2`) turbulent convection
//! kernels and stationary quadratic pre-solver (`star/private/hydro_rsp2.f90`
//! and `star/private/rsp2_solve.f90`, resolving Issue #5).
//!
//! # Physical Formulation
//! Implements the Kuhfuss (1986) and Smolec & Moskalik (2008) 1-equation
//! non-local time-dependent turbulent convection model adopted in MESA V
//! (Paxton et al. 2019). The primary turbulent variable is the specific
//! turbulent velocity $w_k = \sqrt{e_{t,k}}$ ($\mathrm{cm\,s^{-1}}$), governed
//! by:
//! $$\frac{\mathrm{d}e_{t,k}}{\mathrm{d}t} +
//!   \frac{\partial L_{t,k}}{\partial m} =
//!   S_k + E_{q,\mathrm{cell},k} - D_k - D_{r,k} +
//!   \frac{P_{\mathrm{trb},k}}{\rho_k}
//!   \frac{\mathrm{d}\ln\rho_k}{\mathrm{d}t},$$
//! where $P_{\mathrm{trb},k} = \frac{2}{3}\alpha_p \rho_k w_k^2$ is the
//! turbulent pressure, $S_k$ is buoyant convective driving,
//! $D_k = (\alpha_d x_{\mathrm{cede}} / \alpha)(w_k^3 - w_{\min}^3) / H_{p,k}$
//! is the Kolmogorov cascade sink,
//! $D_{r,k} = 4\sigma_{\mathrm{SB}}(x_{\gamma_r}\gamma_r/\alpha)^2
//! T_k^3 w_k^2 / (\rho_k^2 C_{P,k} \kappa_k H_{p,k}^2)$ is radiative cooling of
//! eddies, and $E_{q,\mathrm{cell},k} = 4\pi \mathrm{X}_k \Delta(u/r)_k /
//! \Delta m_k$ is eddy-viscous shear heating.

use spyres_const::{
    BOLTZ_SIGMA, CLIGHT, CRAD, PI, PI4, SQRT_2_DIV_3, TWO_THIRDS,
};

use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Geometric constant $x_{\alpha_p} = \frac{2}{3}$ for isotropic turbulent
/// pressure (`star/private/hydro_rsp2.f90`).
pub const X_ALFAP: f64 = TWO_THIRDS;

/// Kuhfuss (1986) buoyant source prefactor $x_{\alpha_s} = \frac{1}{2}\sqrt{2/3}$.
pub const X_ALFAS: f64 = 0.5 * SQRT_2_DIV_3;

/// Kuhfuss (1986) convective enthalpy flux prefactor
/// $x_{\alpha_c} = \frac{1}{2}\sqrt{2/3}$.
pub const X_ALFAC: f64 = 0.5 * SQRT_2_DIV_3;

/// Kuhfuss (1986) Kolmogorov turbulent dissipation prefactor
/// $x_{\mathrm{cede}} = \frac{8}{3}\sqrt{2/3}$.
pub const X_CEDE: f64 = (8.0 / 3.0) * SQRT_2_DIV_3;

/// Kuhfuss (1986) radiative eddy cooling prefactor $x_{\gamma_r} = 2\sqrt{3}$.
pub const X_GAMMAR: f64 = 3.464_101_615_137_754_4;

/// Dimensionless `RSP2` turbulent convection control parameters
/// (`star/defaults/controls_dev.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rsp2Config {
    /// Mixing-length scale parameter $\alpha$ ($\Lambda = \alpha H_p$).
    pub alfa: f64,
    /// Turbulent pressure multiplier $\alpha_p$.
    pub alfap: f64,
    /// Buoyant driving multiplier $\alpha_s$.
    pub alfas: f64,
    /// Convective enthalpy flux multiplier $\alpha_c$.
    pub alfac: f64,
    /// Turbulent dissipation sink multiplier $\alpha_d$.
    pub alfad: f64,
    /// Eddy-viscosity multiplier $\alpha_m$.
    pub alfam: f64,
    /// Non-local turbulent kinetic flux multiplier $\alpha_t$.
    pub alfat: f64,
    /// Radiative eddy-cooling multiplier $\gamma_r$ (`RSP2_alfar`).
    pub gammar: f64,
    /// Optional low-$w^2$ floor (`0.0` in upstream `compute_Chi_cell`).
    pub min_w2_for_turbulence: f64,
    /// Minimum turbulent velocity threshold $w_{\min}$ for Kolmogorov damping (`RSP2_w_min_for_damping`).
    pub w_min_for_damping: f64,
}

impl Default for Rsp2Config {
    fn default() -> Self {
        Self {
            alfa: 1.5,
            alfap: 1.0,
            alfas: 1.0,
            alfac: 1.0,
            alfad: 1.0,
            alfam: 0.25,
            alfat: 0.01,
            gammar: 1.0,
            min_w2_for_turbulence: 0.0,
            w_min_for_damping: 0.0,
        }
    }
}

/// Cell-centered `RSP2` turbulent pressure, eddy viscosity, sources, and sinks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rsp2ZoneResult {
    /// Turbulent pressure $P_{\mathrm{trb},k} = \frac{2}{3}\alpha_p \rho_k w_k^2$
    /// ($\mathrm{dyn\,cm^{-2}}$).
    pub p_turb: f64,
    /// Eddy viscosity energy $\mathrm{X}_{\mathrm{cell},k}$ ($\mathrm{erg}$,
    /// `compute_Chi_cell` in `star/private/hydro_rsp2.f90:717-757`).
    pub chi_turb: f64,
    /// Viscous shear heating $E_{q,\mathrm{cell},k} = 4\pi \mathrm{X}_k
    /// \Delta(u/r)_k / \Delta m_k$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eq_visc: f64,
    /// Buoyant convective source $S_k$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub source_s: f64,
    /// Kolmogorov cascade dissipation sink $D_k$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub sink_d: f64,
    /// Radiative eddy-cooling sink $D_{r,k}$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub sink_dr: f64,
    /// Net local turbulent energy rate
    /// $S_k + E_{q,\mathrm{cell},k} - D_k - D_{r,k} + P_{\mathrm{trb},k}
    /// (\mathrm{d}\ln\rho_k/\mathrm{d}t)/\rho_k$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub de_t_dt: f64,
}

/// Face-centered `RSP2` scale height, superadiabaticity, convective enthalpy
/// factor $\Pi_k$, and radiative/convective/turbulent luminosities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rsp2FaceResult {
    /// Face pressure scale height $H_{p,\mathrm{face},k}$ ($\mathrm{cm}$).
    pub hp_face: f64,
    /// Face superadiabatic gradient $Y_{\mathrm{face},k}$ (dimensionless).
    pub y_face: f64,
    /// Face convective transport factor $\Pi_{\mathrm{face},k}$
    /// ($\mathrm{erg\,g^{-1}\,K^{-1}}$, `compute_PII_face` in `star/private/hydro_rsp2.f90:546-608`).
    pub pi_face: f64,
    /// Radiative luminosity $L_{r,k}$ ($\mathrm{erg\,s^{-1}}$).
    pub l_r: f64,
    /// Convective enthalpy luminosity $L_{c,k}$ ($\mathrm{erg\,s^{-1}}$).
    pub l_c: f64,
    /// Turbulent kinetic energy luminosity $L_{t,k}$ ($\mathrm{erg\,s^{-1}}$).
    pub l_t: f64,
}

/// `flux_limiter_function` (`star/private/hydro_rsp2.f90:602-634`): quintic
/// $C^2$ smootherstep enthalpy flux limiter on an auto-diff argument, with
/// upstream's region tests on `X%val` and its auto-diff arithmetic.
#[must_use]
pub fn flux_limiter_function(x: StarAdOrder1) -> StarAdOrder1 {
    const X0: f64 = 0.95;
    const X1: f64 = 1.0;
    if x.val < X0 {
        x
    } else if x.val >= X1 {
        StarAdOrder1::constant(1.0)
    } else {
        let s = (x - X0) / (X1 - X0);
        let p = s.pow3() * (10.0 + s * (-15.0 + 6.0 * s));
        x + (1.0 - x) * p
    }
}

/// [`flux_limiter_function`] of a scalar `x`, returning `(FL, dFL/dX)` from
/// the auto-diff evaluation.
#[must_use]
pub fn rsp2_flux_limiter(x: f64) -> (f64, f64) {
    let fl = flux_limiter_function(StarAdOrder1::variable(x, 0));
    (fl.val, fl.d1[0])
}

/// Scalar face eddy-viscous acceleration
/// $U_{q,\mathrm{face},k} = 4\pi (\mathrm{X}_{k-1} - \mathrm{X}_k) / (r_k \overline{\Delta m}_k)$
/// ($\mathrm{cm\,s^{-2}}$). The port of `compute_Uq_face`
/// (`star/private/hydro_rsp2.f90:777-809`), with upstream's auto-diff
/// arithmetic, is the one in `rsp2_ad::set_rsp2_vars`.
#[must_use]
#[inline]
pub fn compute_rsp2_uq_face(
    chi_outer: f64,
    chi_inner: f64,
    r_face: f64,
    dm_bar: f64,
) -> f64 {
    let denom = r_face * dm_bar;
    PI4 * (chi_outer - chi_inner) / denom
}

pub(crate) fn rsp2_rate_coeffs(
    t: f64,
    rho_s: f64,
    p: f64,
    cp: f64,
    grad_ad: f64,
    delta: f64,
    kappa: f64,
    hp_s: f64,
    grad_t: f64,
    cfg: &Rsp2Config,
) -> (f64, f64, f64) {
    let y_super = grad_t - grad_ad;
    let a_cell = t * p * delta / (rho_s * hp_s);
    let c_s = X_ALFAS * cfg.alfa * cfg.alfas * a_cell * y_super;
    let c_d = if cfg.alfa > 0.0 {
        (X_CEDE * cfg.alfad / cfg.alfa) / hp_s
    } else {
        0.0
    };
    let pom = if cfg.alfa > 0.0 && cfg.gammar != 0.0 {
        4.0 * BOLTZ_SIGMA * spyres_math::pow2(X_GAMMAR * cfg.gammar / cfg.alfa)
    } else {
        0.0
    };
    let pom2 = spyres_math::pow3(t) / (rho_s * rho_s * cp * kappa);
    let c_dr = pom * pom2 / (hp_s * hp_s);
    (c_s, c_d, c_dr)
}

/// Evaluates the cell-centered `RSP2` turbulent pressure, eddy viscosity
/// (`compute_Chi_cell`), viscous heating (`compute_Eq_cell`), buoyant source
/// $S_k$, dissipation sink $D_k$, and radiative cooling sink $D_{r,k}$
/// (`star/private/hydro_rsp2.f90:717-934`).
#[must_use]
pub fn eval_rsp2_zone(
    w: f64,
    t: f64,
    rho: f64,
    p: f64,
    cp: f64,
    grad_ad: f64,
    delta: f64,
    kappa: f64,
    hp_cell: f64,
    grad_t: f64,
    r_outer: f64,
    r_inner: f64,
    u_outer: f64,
    u_inner: f64,
    dm: f64,
    dlnd_dt: f64,
    cfg: &Rsp2Config,
) -> Rsp2ZoneResult {
    let w_pos = w;
    let w2 = w_pos * w_pos;
    let rho_s = rho;
    let hp_s = hp_cell;
    let dm_s = dm;

    let p_turb = X_ALFAP * cfg.alfap * rho_s * w2;

    let f_eddy =
        if cfg.min_w2_for_turbulence > 0.0 && w2 < cfg.min_w2_for_turbulence {
            w2 / cfg.min_w2_for_turbulence
        } else {
            1.0
        };
    let u_over_r_out = if r_outer == 0.0 {
        0.0
    } else {
        u_outer / r_outer
    };
    let u_over_r_in = if r_inner == 0.0 {
        0.0
    } else {
        u_inner / r_inner
    };
    let du_over_r = u_over_r_out - u_over_r_in;
    let r6_cell =
        0.5 * (spyres_math::pow6(r_outer) + spyres_math::pow6(r_inner));
    let f_chi = f_eddy * (16.0 / 3.0) * PI * (cfg.alfam * cfg.alfa) / dm_s;
    let chi_turb =
        f_chi * spyres_math::pow2(rho_s) * r6_cell * du_over_r * hp_s * w_pos;
    let eq_visc = PI4 * chi_turb * du_over_r / dm_s;

    let (c_s, c_d, c_dr) = rsp2_rate_coeffs(
        t, rho_s, p, cp, grad_ad, delta, kappa, hp_s, grad_t, cfg,
    );
    let source_s = c_s * w_pos;
    let sink_d = c_d * (w2 * w_pos - spyres_math::pow3(cfg.w_min_for_damping));
    let sink_dr = c_dr * w2;

    let pdv_turb = p_turb * dlnd_dt / rho_s;
    let de_t_dt = source_s + eq_visc - sink_d - sink_dr + pdv_turb;

    Rsp2ZoneResult {
        p_turb,
        chi_turb,
        eq_visc,
        source_s,
        sink_d,
        sink_dr,
        de_t_dt,
    }
}

/// Evaluates the face-centered `RSP2` scale height $H_{p,\mathrm{face},k}$,
/// superadiabaticity $Y_{\mathrm{face},k}$, convective transport factor
/// $\Pi_{\mathrm{face},k}$, radiative luminosity $L_{r,k}$, convective
/// luminosity $L_{c,k}$, and turbulent kinetic energy luminosity $L_{t,k}$
/// (`star/private/hydro_rsp2.f90:230-285, 436-608, 1015-1172`).
#[must_use]
pub fn eval_rsp2_face(
    r_face: f64,
    m_grav_face: f64,
    cgrav_face: f64,
    p_face: f64,
    rho_face: f64,
    t_face: f64,
    cp_face: f64,
    grad_ad_face: f64,
    kappa_face: f64,
    w_inner: f64,
    w_outer: f64,
    t4_inner: f64,
    t4_outer: f64,
    lnp_inner: f64,
    lnp_outer: f64,
    chi_face: f64,
    du_over_r_face: f64,
    dm_bar: f64,
    cfg: &Rsp2Config,
) -> Rsp2FaceResult {
    let _ = (chi_face, du_over_r_face);
    let r2 = r_face * r_face;
    let area = PI4 * r2;
    let rho_s = rho_face;
    let gm = cgrav_face * m_grav_face;
    let hp_face = r2 * p_face / (rho_s * gm);

    let dm_s = dm_bar;
    let dlnp_dm = (lnp_outer - lnp_inner) / dm_s;
    let dt4_dm = (t4_outer - t4_inner) / dm_s;
    let t4_face = spyres_math::pow4(t_face);
    let grad_face = if dlnp_dm == 0.0 {
        0.0
    } else {
        0.25 * (dt4_dm / t4_face) / dlnp_dm
    };
    let y_face = grad_face - grad_ad_face;

    let pi_face = X_ALFAS * cfg.alfa * cp_face * y_face;
    let l_r = -(area * area) * (CLIGHT * CRAD / (3.0 * kappa_face)) * dt4_dm;

    let w_face = 0.5 * (w_inner + w_outer);
    let l_c = area
        * (X_ALFAC / X_ALFAS)
        * cfg.alfac
        * (t_face * rho_s)
        * pi_face
        * w_face;

    let dw2_dm = (w_outer * w_outer - w_inner * w_inner) / dm_s;
    let l_t = -(area * area)
        * cfg.alfa
        * cfg.alfat
        * (rho_s * rho_s * hp_face * w_face)
        * dw2_dm;

    Rsp2FaceResult {
        hp_face,
        y_face,
        pi_face,
        l_r,
        l_c,
        l_t,
    }
}

/// Solves the stationary local `RSP2` turbulent balance
/// $S(w) - D(w) - D_r(w) = 0$ for the equilibrium turbulent velocity $w$
/// ($\mathrm{cm\,s^{-1}}$), matching `RSP2_adjust_vars_before_call_solver` in
/// `star/private/hydro_rsp2.f90:1183-1243`.
#[must_use]
pub fn solve_stationary_rsp2_w(
    t: f64,
    rho: f64,
    p: f64,
    cp: f64,
    grad_ad: f64,
    delta: f64,
    kappa: f64,
    hp_cell: f64,
    grad_t: f64,
    cfg: &Rsp2Config,
) -> f64 {
    if grad_t <= grad_ad || cfg.alfa <= 0.0 || cfg.alfad <= 0.0 {
        return 0.0;
    }
    let rho_s = rho;
    let hp_s = hp_cell;
    let (c_s, c_d, c_dr) = rsp2_rate_coeffs(
        t, rho_s, p, cp, grad_ad, delta, kappa, hp_s, grad_t, cfg,
    );
    let disc = c_dr * c_dr + 4.0 * c_d * c_s;
    if disc < 0.0 {
        return 0.0;
    }
    let soln = (-c_dr + disc.sqrt()) / (2.0 * c_d);
    if soln <= 0.0 {
        0.0
    } else {
        soln
    }
}
