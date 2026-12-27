// SPDX-License-Identifier: GPL-3.0-or-later
//! Time-dependent convection (TDC) at one face, and the optically thick
//! mixing-length theory (`'Cox'`) it starts from (`#2225`, P4).
//!
//! In the TDC model MESA uses (Jermyn et al. 2023, after Kuhfuss 1986) the
//! convective speed is not set by the local gradient alone: it relaxes
//! towards it over the step. The squared speed `A` obeys `dA/dt = xi0 +
//! xi1 A + xi2 A^2` (buoyant driving `xi0`, radiative and pressure damping
//! `xi1`, turbulent dissipation `xi2 < 0`), integrated exactly over the
//! step from the start value `A0`. The superadiabaticity `Y = gradT -
//! gradL` of the face is the root of the luminosity balance
//!
//! `Q(Y) = (L - L0 gradL) - L0 Y - c0 Af(Y_env) Y_env = 0`,
//!
//! with `L0 gradT` the radiative luminosity, `c0 Af Y_env` the convective
//! one carried by the end-of-step value `Af`, and `Y_env = Y Gamma / (1 +
//! Gamma)` for `Y > 0` (Cox's efficiency, `include_mlt_corr_to_TDC`).
//!
//! The physics and the branch structure are MESA `26.4.1`'s
//! (`turb/public/turb.f90:114-204` `set_TDC`, `turb/private/tdc.f90:50-216`
//! `get_TDC_solution`, `turb/private/tdc_support.f90` `compute_Q`,
//! `eval_xis`, `eval_Af`, and the `'Cox'` branch of `calc_MLT`,
//! `turb/private/mlt.f90:53-181`). The numerics are this engine's
//! (`#2225`, design decision of the P4 package):
//!
//! * every elementary function goes through the math policy of `R`;
//! * the root in `Z = ln|Y|` is found by a bracketed Newton iteration on
//!   values, with `dQ/dY` from one forward derivative, to `|Q| / scale <=
//!   1e-12` (MESA stops at `1e-8`, `tdc.f90:245`);
//! * the structure partials of the root come from the implicit function
//!   theorem, `dY/dx = -(dQ/dx) / (dQ/dY)`, in one derivative pass at the
//!   root, not by carrying them through every iterate;
//! * `tan` and `atan` of `eval_Af`'s trigonometric branch are replaced by
//!   the addition theorem, which needs `sin` and `cos` of one argument in
//!   `[0, pi)` only, evaluated here from their series (the policy has
//!   neither); `tanh` is formed from `exp`.
//!
//! The bracketing searches (`Q`, `dQ/dZ` and `Af` bisections) keep MESA's
//! tolerances, since they choose the branch and the bracket, not the
//! answer. Where this differs from MESA (each numerical, none physical):
//!
//! * the root to `1e-12` and its partials by the implicit function
//!   theorem, against MESA's partials carried through iterates stopped at
//!   `1e-8`;
//! * `eval_Af`'s trigonometric branch by the addition theorem, accurate
//!   where MESA's `tan(Jt4 + atan(y / J))` loses digits near its pole;
//! * Cox's `Gamma` polished by Newton's method on the cubic, where MESA's
//!   closed form cancels for small `B^3` (and can come out `-1e-16`,
//!   radiative, for a root of `1e-42`);
//! * Cox's speed cap applied to the whole number, partials included, where
//!   MESA caps the value and keeps the uncapped partials (`mlt.f90:151`);
//! * `Af_bisection_search`'s `Af` at its last midpoint
//!   (`tdc_support.f90:389-390`), never used by `get_TDC_solution`, is not
//!   formed.

use spyres_next_num::{MathPolicy, Real};

use crate::consts::{A_RAD, C_LIGHT, PI, SIGMA_SB};
use crate::dual::Dual;
use crate::mlt::{cubic_root, grad_t_and_y, ZetaForm};

/// MESA's `sqrt_2_div_3` (`const/public/const_def.f90`), the speed per
/// `sqrt(A)`.
pub const SQRT_2_DIV_3: f64 = 0.816_496_580_927_726;
/// `x_ALFAS = (1/2) sqrt(2/3)` (`tdc_support.f90`, `eval_xis`).
const X_ALFAS: f64 = 0.5 * SQRT_2_DIV_3;
/// `x_CEDE = (8/3) sqrt(2/3)`.
const X_CEDE: f64 = (8.0 / 3.0) * SQRT_2_DIV_3;
/// `x_ALFAP = 2/3`.
const X_ALFAP: f64 = 2.0 / 3.0;
/// Bracket of `Z = ln|Y|` (`turb.f90`, `lower_bound_Z`, `upper_bound_Z`).
pub const Z_BRACKET: (f64, f64) = (-100.0, 100.0);
/// Scaled residual `|Q| / scale` at which the root is accepted.
pub const RESIDUAL_TOL: f64 = 1e-12;
/// MESA's residual tolerance of the TDC root (`tdc.f90:245`): a root whose
/// bracket has collapsed to rounding is accepted at or below it (or below
/// [`MESA_CORRECTION_TOL`] in the Newton correction).
pub const MESA_RESIDUAL_TOL: f64 = 1e-8;
/// MESA's correction tolerance of the TDC root (`tdc.f90:244,308`): when a
/// collapsed bracket has residual above [`MESA_RESIDUAL_TOL`], it is still
/// accepted if `dQ/dZ` is finite and nonzero (`>= 1e-99`) and
/// `|Q / (dQ/dZ)| < MESA_CORRECTION_TOL`.
pub const MESA_CORRECTION_TOL: f64 = 1e-13;

/// TDC controls, MESA's names and defaults (`star/defaults/
/// controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcControls {
    /// `mixing_length_alpha`.
    pub alpha: f64,
    /// `TDC_alpha_D` (turbulent dissipation; default 1).
    pub alpha_d: f64,
    /// `TDC_alpha_R` (radiative damping; default 0).
    pub alpha_r: f64,
    /// `TDC_alpha_Pt` (pressure work; default 0).
    pub alpha_pt: f64,
    /// `TDC_alpha_C` (convective flux; default 1).
    pub alpha_c: f64,
    /// `TDC_alpha_S` (buoyant source; default 1).
    pub alpha_s: f64,
    /// `include_mlt_corr_to_TDC` (default true).
    pub include_mlt_corr: bool,
    /// `use_TDC_enthalpy_flux_limiter` (default false).
    pub use_flux_limiter: bool,
}

impl TdcControls {
    /// MESA's defaults with mixing length `alpha`.
    #[must_use]
    pub const fn mesa(alpha: f64) -> Self {
        Self {
            alpha,
            alpha_d: 1.0,
            alpha_r: 0.0,
            alpha_pt: 0.0,
            alpha_c: 1.0,
            alpha_s: 1.0,
            include_mlt_corr: true,
            use_flux_limiter: false,
        }
    }
}

/// The step-level inputs of a face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcStep {
    /// Step (s).
    pub dt: f64,
    /// Convective speed at the start of the step (cm s^-1).
    pub vc_start: f64,
    /// Luminosity scale of the residual test (erg s^-1).
    pub scale: f64,
    /// Speed cap (cm s^-1).
    pub max_conv_vel: f64,
    /// Take `Y = radY` wherever it is a root of `Q` with `Y < 0`
    /// ([`crate::tdc_hold`]); `false` is MESA's choice.
    pub prefer_rad: bool,
}

/// Face inputs (CGS), as MESA's `set_TDC` takes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcFace<R> {
    /// `chi_T`.
    pub chi_t: R,
    /// `chi_rho`.
    pub chi_rho: R,
    /// Radiative gradient.
    pub gradr: R,
    /// Radius (cm).
    pub r: R,
    /// Pressure (dyn cm^-2).
    pub p: R,
    /// Temperature (K).
    pub t: R,
    /// Density (g cm^-3).
    pub rho: R,
    /// Change of specific volume over the step (cm^3 g^-1).
    pub dv: R,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: R,
    /// Opacity (cm^2 g^-1).
    pub kap: R,
    /// Pressure scale height `P / (rho g)` (cm).
    pub hp: R,
    /// Ledoux gradient (`grada` under Schwarzschild).
    pub gradl: R,
    /// Adiabatic gradient.
    pub grada: R,
    /// `Eq_div_w` (cm s^-2; 0 without eddy viscosity).
    pub eq_div_w: R,
    /// Gravity (cm s^-2).
    pub grav: R,
    /// Specific internal energy (erg g^-1; read only by the flux limiter).
    pub energy: R,
    /// Mass inside the face (g).
    pub m: f64,
    /// Gravitational constant used for `L0`.
    pub cgrav: f64,
}

/// Which outcome of `get_TDC_solution` the face took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TdcPath {
    /// `Q(0) > 0`: root with `Y > 0` (`tdc.f90:96-100`).
    Positive,
    /// `Y < 0` with no start speed: `Y = radY` (`:104-106`).
    RadNoStartSpeed,
    /// `Af(Zlb) = 0`: `Y = radY` (`:111-113`).
    RadAfZero,
    /// `dQ/dZ` has a root `Z1` with `Q(Z1) < 0`: `Y = radY` (`:131-133`).
    RadBelowExtremum,
    /// Root in `[Zlb, Z1]` (`:137`).
    RootBelowExtremum,
    /// Root in `[Z1, Z0]` after `[Zlb, Z1]` failed (`:142-146`).
    RootAboveExtremum,
    /// No extremum, `Q(Z0) > 0`: root in `[Zlb, Z0]` (`:152-154`).
    RootNoExtremum,
    /// No extremum, `Q(Z0) <= 0`: `Y = radY` (`:156-158`).
    RadNoExtremum,
    /// The face is held radiative ([`crate::tdc_hold`]) and `Y = radY` is
    /// a root of `Q` (`Af(radY) = 0`): `Y = radY` whatever other roots
    /// exist.
    HeldRadiative,
}

impl TdcPath {
    /// Every path, for coverage counts.
    pub const ALL: [Self; 9] = [
        Self::Positive,
        Self::RadNoStartSpeed,
        Self::RadAfZero,
        Self::RadBelowExtremum,
        Self::RootBelowExtremum,
        Self::RootAboveExtremum,
        Self::RootNoExtremum,
        Self::RadNoExtremum,
        Self::HeldRadiative,
    ];
}

/// Why TDC gave no result. The caller decides what follows (MESA fails the
/// step, `star/private/turb_support.f90:337-340`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TdcError {
    /// `alpha == 0` or `dt <= 0` (`tdc.f90:65-67`).
    BadCall,
    /// `Q` has one sign at both ends of a root bracket.
    NoBracket,
    /// The root iteration did not converge in its budget.
    NotConverged,
    /// `Af = 0` at an end of the `dQ/dZ` search (a `mesa_error` upstream,
    /// `tdc_support.f90`).
    AfZeroInSlopeSearch,
    /// A non-finite `Q` inside a root solve, a non-finite residual scale or
    /// start-speed term, or a non-finite convective speed. MESA has no
    /// such check. Its dispatch is kept: a NaN `Q(0)` fails `Q(0) > 0` and
    /// takes the radiative branches, where `Y = radY` may be a NaN, as
    /// MESA returns it (it then reaches `gradT`).
    NonFinite,
}

/// The root solve's record, where one ran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootInfo {
    /// Newton and bisection steps after the coarse bracket.
    pub iters: usize,
    /// `|Q| / scale` at the accepted root.
    pub residual: f64,
    /// `dQ/dY` at the root (erg s^-1).
    pub dq_dy: f64,
    /// Accepted because the bracket collapsed to rounding with `residual`
    /// above [`RESIDUAL_TOL`], either at or below [`MESA_RESIDUAL_TOL`]
    /// (`tdc.f90:245`) or with finite nonzero `dQ/dZ` (`>= 1e-99`) and
    /// `|Q / (dQ/dZ)| < MESA_CORRECTION_TOL` (`tdc.f90:244,297-308`).
    pub collapsed: bool,
    /// `d v_c / dY` at the root (cm s^-1).
    pub dvc_dy: f64,
}

/// Result at a face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcOut<R> {
    /// `gradT = Y + gradL`.
    pub grad_t: R,
    /// `Y = gradT - gradL`.
    pub y: R,
    /// Convective speed (cm s^-1).
    pub v_c: R,
    /// Mixing coefficient `v_c H_P alpha / 3` (cm^2 s^-1).
    pub d_mix: R,
    /// Convective mixing (`v_c > 0`).
    pub convective: bool,
    /// The outcome taken.
    pub path: TdcPath,
    /// The root solve, where one ran.
    pub root: Option<RootInfo>,
}

/// The kernel signature the structure takes TDC through, so that a
/// reference kernel can stand in for a comparison run.
pub type TdcKernel<R> =
    fn(&TdcControls, &TdcStep, &TdcFace<R>) -> Result<TdcOut<R>, TdcError>;

/// Outputs of [`cox`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoxOut<R> {
    /// Efficiency `Gamma` (`-1d99` where radiative, as MESA sets it).
    pub gamma: R,
    /// `Gamma / (1 + Gamma)`, the factor TDC applies to `Y > 0`; 1 where
    /// `gradr <= gradL` (MESA sets `Gamma = -1d99` there, `mlt.f90`).
    pub corr: R,
    /// `gradT`.
    pub grad_t: R,
    /// `Y = gradT - gradL`.
    pub y: R,
    /// Convective speed (cm s^-1).
    pub v_c: R,
    /// Mixing coefficient (cm^2 s^-1).
    pub d_mix: R,
    /// Convective mixing (`Y > 0`).
    pub convective: bool,
}

/// MESA's optically thick mixing-length theory (`calc_MLT` with
/// `MLT_option = 'Cox'`, which `'TDC'` shares) at a face, with mixing
/// length `lambda` (cm). Outputs start from the no-mixing state MESA's
/// caller sets (`star/private/turb_support.f90:282-288`).
#[must_use]
pub fn cox<R: Real>(
    f: &TdcFace<R>,
    alpha: f64,
    lambda: R,
    max_conv_vel: f64,
    form: ZetaForm,
) -> CoxOut<R> {
    let c = R::cst;
    let mut out = CoxOut {
        gamma: c(-1e99),
        corr: c(1.0),
        grad_t: f.gradr,
        y: f.gradr - f.gradl,
        v_c: c(0.0),
        d_mix: c(0.0),
        convective: false,
    };
    // Radiative where `gradr > gradL` fails (NaN included), with
    // `Zeta = 0` (`mlt.f90:72`, `:156-163`): `gradT = gradr` and `Y =
    // gradr - gradL`, as `out` starts.
    if f.gradr.val() > f.gradl.val() {
        let q = f.chi_t / f.chi_rho;
        let a0 = c(9.0 / 4.0);
        let k_conv = f.cp
            * f.grav
            * lambda
            * lambda
            * f.rho
            * (q * f.rho / (c(2.0) * f.p)).sqrt()
            / c(9.0);
        let k_rad =
            c(4.0 / 3.0 * A_RAD * C_LIGHT) * f.t * f.t * f.t / (f.kap * f.rho);
        let a = k_conv / k_rad;
        let b3 = a * a / a0 * (f.gradr - f.gradl);
        // `B^3 = 0` gives the root 0; an overflowed or undefined `B^3`
        // passes through as MESA's closed form passes it (`Gamma = inf` or
        // NaN), and the caller checks finiteness.
        let d = a0 * b3;
        let gamma = if d.val().is_finite() && d.val() > 0.0 {
            cubic_root(a0, d)
        } else {
            d
        };
        out.gamma = gamma;
        out.corr = gamma / (c(1.0) + gamma);
        if gamma.val() <= 0.0 {
            return out;
        }
        let mut v_c =
            c(alpha) * (q * f.p / (c(8.0) * f.rho)).sqrt() * gamma / a;
        if v_c.val() > max_conv_vel {
            v_c = c(max_conv_vel);
        }
        out.v_c = v_c;
        out.d_mix = v_c * lambda / c(3.0);
        let Some((grad_t, y)) =
            grad_t_and_y(form, (gamma, d, b3), f.gradr, f.gradl)
        else {
            return out;
        };
        out.grad_t = grad_t;
        out.y = y;
    } else {
        // `Zeta = 0`: MESA's `(1 - 0) gradr + 0 gradL` (bits kept).
        out.grad_t = c(1.0) * f.gradr + c(0.0) * f.gradl;
        out.y = out.grad_t - f.gradl;
    }
    out.convective = out.y.val() > 0.0;
    out
}

/// The terms of the luminosity balance and of the speed equation (MESA's
/// `tdc_info`, with `Gamma / (1 + Gamma)` in place of `Gamma`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcTerms<R> {
    /// `A0 = v_start / sqrt(2/3)` (cm^2 s^-2).
    pub a0: R,
    /// `c0`: convective luminosity per `Af Y` (erg s^-1 / (cm^2 s^-2)).
    pub c0: R,
    /// Luminosity from `gradr` (erg s^-1).
    pub l: R,
    /// `L0`: radiative luminosity per unit gradient (erg s^-1).
    pub l0: R,
    /// Ledoux gradient.
    pub gradl: R,
    /// Adiabatic gradient.
    pub grada: R,
    /// Temperature (K).
    pub t: R,
    /// Density (g cm^-3).
    pub rho: R,
    /// Change of specific volume over the step (cm^3 g^-1).
    pub dv: R,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: R,
    /// Opacity (cm^2 g^-1).
    pub kap: R,
    /// Pressure scale height (cm).
    pub hp: R,
    /// `Gamma / (1 + Gamma)` from [`cox`].
    pub corr: R,
    /// `Eq_div_w` (cm s^-2).
    pub eq_div_w: R,
    /// Specific enthalpy `e + P / rho` (erg g^-1).
    pub h: R,
}

impl<R: Real> TdcTerms<R> {
    /// The same terms as values with one forward derivative slot.
    fn values(&self) -> TdcTerms<Dual<R::Policy, 1>> {
        let v = |x: R| Dual::<R::Policy, 1>::new(x.val(), [0.0]);
        TdcTerms {
            a0: v(self.a0),
            c0: v(self.c0),
            l: v(self.l),
            l0: v(self.l0),
            gradl: v(self.gradl),
            grada: v(self.grada),
            t: v(self.t),
            rho: v(self.rho),
            dv: v(self.dv),
            cp: v(self.cp),
            kap: v(self.kap),
            hp: v(self.hp),
            corr: v(self.corr),
            eq_div_w: v(self.eq_div_w),
            h: v(self.h),
        }
    }
}

/// MESA's `safe_tanh` (`tdc_support.f90`), formed from `exp`; a series below
/// `|x| = 0.05`, where `1 - e^(-2x)` would cancel.
pub fn safe_tanh<R: Real>(x: R) -> R {
    let c = R::cst;
    let v = x.val();
    if v > 50.0 {
        return c(1.0);
    }
    if v < -50.0 {
        return c(-1.0);
    }
    if v.abs() < 0.05 {
        // x - x^3/3 + 2x^5/15 - 17x^7/315 + 62x^9/2835 - 1382x^11/155925;
        // the next term is below 2e-17 x here.
        let x2 = x * x;
        let p = c(-1382.0 / 155_925.0);
        let p = p * x2 + c(62.0 / 2835.0);
        let p = p * x2 + c(-17.0 / 315.0);
        let p = p * x2 + c(2.0 / 15.0);
        let p = p * x2 + c(-1.0 / 3.0);
        return x * (p * x2 + c(1.0));
    }
    // `1 - 2e / (1 + e)` keeps the last bit below 1 that `(1 - e) / (1 +
    // e)` rounds away.
    let s = if v < 0.0 { -1.0 } else { 1.0 };
    let e = (c(-2.0 * s) * x).exp();
    c(s) * (c(1.0) - c(2.0) * e / (c(1.0) + e))
}

/// `sin x` and `cos x` for `x` in `[0, pi)`: reduction by `pi/2` in two
/// parts, then the Taylor series to degree 17 and 18 on `|r| <= pi/4`
/// (truncation below `1e-19`).
fn sin_cos<R: Real>(x: R) -> (R, R) {
    const PIO2_HI: f64 = std::f64::consts::FRAC_PI_2;
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    // (-1)^n / (2n+1)! and (-1)^n / (2n)!, n = 0..=8 and 0..=9.
    const SIN_C: [f64; 9] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
    ];
    const COS_C: [f64; 10] = [
        1.0,
        -1.0 / 2.0,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        -1.0 / 87_178_291_200.0,
        1.0 / 20_922_789_888_000.0,
        -1.0 / 6_402_373_705_728_000.0,
    ];
    let c = R::cst;
    let k = (x.val() / PIO2_HI).round();
    let r = x - c(k * PIO2_HI) - c(k * PIO2_LO);
    let r2 = r * r;
    let s = SIN_C.iter().rev().fold(c(0.0), |acc, &a| acc * r2 + c(a)) * r;
    let co = COS_C.iter().rev().fold(c(0.0), |acc, &a| acc * r2 + c(a));
    if k < 0.5 {
        (s, co)
    } else if k < 1.5 {
        (co, -s)
    } else {
        (-s, -co)
    }
}

/// The flux limiter of Wuchterl & Feuchtinger (1998) as MESA writes it
/// (`tdc_support.f90`, `flux_limiter_function`).
fn flux_limiter<R: Real>(x: R) -> R {
    let c = R::cst;
    if x.val() < 0.95 {
        x
    } else if x.val() >= 1.0 {
        c(1.0)
    } else {
        let s = (x - c(0.95)) / c(0.05);
        let p = s * s * s * (c(10.0) + s * (c(-15.0) + c(6.0) * s));
        x + (c(1.0) - x) * p
    }
}

/// `eval_xis` (`tdc_support.f90`): `xi0, xi1, xi2` at superadiabaticity `y`.
#[must_use]
pub fn eval_xis<R: Real>(
    k: &TdcControls,
    dt: f64,
    i: &TdcTerms<R>,
    y: R,
) -> [R; 3] {
    let c = R::cst;
    let mut scale = c(1.0);
    if y.val() > 0.0 && k.use_flux_limiter {
        let x = i.cp * i.t / i.h * c(k.alpha * k.alpha_s * X_ALFAS) * y
            / c(SQRT_2_DIV_3);
        if x.val().abs() >= 0.95 {
            scale = flux_limiter(x) / x;
        }
    }
    let s0 = c(k.alpha_s * X_ALFAS * k.alpha) * i.cp * i.t / i.hp * i.grada;
    let xi0 = s0 * scale * y + i.eq_div_w;
    let d0 = c(k.alpha_d * X_CEDE / k.alpha) / i.hp;
    let gr = c(k.alpha_r * 2.0 * 3.0_f64.sqrt() / k.alpha) / i.hp;
    let dr0 = c(4.0 * SIGMA_SB) * gr * gr * i.t * i.t * i.t
        / (i.rho * i.rho * i.cp * i.kap);
    let pt = c(k.alpha_pt * X_ALFAP) * i.rho * i.dv / c(dt);
    [xi0, -(dr0 + pt), -d0]
}

/// `eval_Af` (`tdc_support.f90`): `A` at the end of the step from `a0`,
/// exact for `dA/dt = xi0 + xi1 A + xi2 A^2`.
#[must_use]
pub fn eval_af<R: Real>(dt: f64, a0: R, [xi0, xi1, xi2]: [R; 3]) -> R {
    let c = R::cst;
    let j2 = xi1 * xi1 - c(4.0) * xi0 * xi2;
    if j2.val() > 0.0 {
        let j = j2.sqrt();
        let x = c(0.25 * dt) * j;
        let th = safe_tanh(x);
        let num = th * (c(2.0) * xi0 + a0 * xi1) + a0 * j;
        let af = num / (th * (xi1 + c(2.0) * a0 * xi2) - j);
        if af.val() < 0.0 {
            -af
        } else {
            af
        }
    } else if j2.val() < 0.0 {
        // MESA: `Af = (-xi1 + J tan(J dt/4 + atan(tu))) / (2 xi2)` with
        // `tu = (xi1 + 2 a0 xi2) / J` while `J dt/4` is below the first zero
        // of `Af`, else 0. Here `dA/dt < 0`, so `Af` falls through zero
        // before the tangent's pole; with `s, co` of `J dt/4` the phase is
        // still before the zero exactly when `co - s tu > 0` and `s + co tu
        // < (xi1/J)(co - s tu)`, and the zero comes before a phase of `pi`
        // (MESA's `root` lies in `[0, pi)`).
        let j = (-j2).sqrt();
        let jt4 = c(0.25 * dt) * j;
        if jt4.val() >= PI {
            return c(0.0);
        }
        let tu = (xi1 + c(2.0) * a0 * xi2) / j;
        let (s, co) = sin_cos(jt4);
        let den = co - s * tu;
        let num = s + co * tu;
        if den.val() > 0.0 && num.val() < (xi1 / j * den).val() {
            (j * num / den - xi1) / (c(2.0) * xi2)
        } else {
            c(0.0)
        }
    } else {
        a0
    }
}

/// `compute_Q` (`tdc_support.f90`): `Q` and `Af` at `y`.
#[must_use]
pub fn compute_q<R: Real>(
    k: &TdcControls,
    dt: f64,
    i: &TdcTerms<R>,
    y: R,
) -> (R, R) {
    let y_env = if y.val() > 0.0 && k.include_mlt_corr {
        y * i.corr
    } else {
        y
    };
    let af = eval_af(dt, i.a0, eval_xis(k, dt, i, y_env));
    let q = (i.l - i.l0 * i.gradl) - i.l0 * y - i.c0 * af * y_env;
    (q, af)
}

type D1<P> = Dual<P, 1>;

/// `Y = +-exp(z)`, and `Q`, `dQ/dZ`, `Af`, `Y` and `dAf/dY` there.
fn q_at<P: MathPolicy>(
    k: &TdcControls,
    dt: f64,
    i: &TdcTerms<D1<P>>,
    positive: bool,
    z: f64,
) -> (f64, f64, f64, f64, f64) {
    let e = D1::<P>::new(z, [0.0]).exp().v;
    let y = if positive { e } else { -e };
    let (q, af) = compute_q(k, dt, i, D1::<P>::new(y, [1.0]));
    (q.v, q.d[0] * y, af.v, y, af.d[0])
}

/// The root of `Q` in `[lo, hi]` of `Z`: MESA's coarse bisection to a
/// width below 1 (`Q_bisection_search`), then Newton steps kept inside the
/// bracket, to `|Q| / scale <= RESIDUAL_TOL` or until the bracket is a few
/// ulp wide.
fn root<P: MathPolicy>(
    k: &TdcControls,
    dt: f64,
    scale: f64,
    i: &TdcTerms<D1<P>>,
    positive: bool,
    (mut lo, mut hi): (f64, f64),
) -> Result<(f64, RootInfo), TdcError> {
    let qf = |z: f64| q_at(k, dt, i, positive, z);
    let mut q_lo = qf(lo).0;
    if q_lo * qf(hi).0 > 0.0 {
        return Err(TdcError::NoBracket);
    }
    for _ in 0..30 {
        if hi - lo < 1.0 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let q = qf(mid).0;
        if (q > 0.0) == (q_lo > 0.0) {
            lo = mid;
            q_lo = q;
        } else {
            hi = mid;
        }
    }
    let mut z = 0.5 * (lo + hi);
    for iters in 1..=200 {
        let (q, dqdz, _, y, daf) = qf(z);
        if !q.is_finite() {
            return Err(TdcError::NonFinite);
        }
        let mut info = RootInfo {
            iters,
            residual: q.abs() / scale,
            dq_dy: dqdz / y,
            dvc_dy: SQRT_2_DIV_3 * daf,
            collapsed: false,
        };
        if info.residual <= RESIDUAL_TOL {
            return Ok((z, info));
        }
        if (q > 0.0) == (q_lo > 0.0) {
            lo = z;
            q_lo = q;
        } else {
            hi = z;
        }
        if hi - lo <= 4.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0) {
            // Match `tdc.f90:245,297-308`: accept a collapsed bracket if the
            // residual meets MESA's limit, or else if `dQ/dZ` is finite and
            // nonzero and `|Q / (dQ/dZ)| < 1e-13`; keep the error for jumps
            // with large residuals and for degenerate derivatives.
            let small_correction = dqdz.is_finite() && dqdz.abs() >= 1e-99 && {
                let corr = q / dqdz;
                corr.is_finite() && corr.abs() < MESA_CORRECTION_TOL
            };
            if info.residual > MESA_RESIDUAL_TOL && !small_correction {
                return Err(TdcError::NotConverged);
            }
            info.collapsed = true;
            return Ok((z, info));
        }
        let zn = z - q / dqdz;
        z = if zn.is_finite() && zn > lo && zn < hi {
            zn
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(TdcError::NotConverged)
}

/// MESA's bisection of `dQ/dZ` on `Y < 0` (`dQdZ_bisection_search`,
/// tolerance `1e-4`, 50 steps): a `Z` where the slope changes sign.
fn slope_root<P: MathPolicy>(
    k: &TdcControls,
    dt: f64,
    i: &TdcTerms<D1<P>>,
    (mut lo, mut hi): (f64, f64),
) -> Result<Option<f64>, TdcError> {
    let sl = |z: f64| {
        let (_, dqdz, af, _, _) = q_at(k, dt, i, false, z);
        (dqdz, af)
    };
    let (mut d_lo, af_lo) = sl(lo);
    let (mut d_hi, af_hi) = sl(hi);
    if af_lo == 0.0 || af_hi == 0.0 {
        return Err(TdcError::AfZeroInSlopeSearch);
    }
    if d_lo * d_hi > 0.0 {
        return Ok(None);
    }
    let mut z = 0.5 * (lo + hi);
    for _ in 0..50 {
        z = 0.5 * (lo + hi);
        let d = sl(z).0;
        if (d > 0.0 && d_hi > 0.0) || (d < 0.0 && d_hi < 0.0) {
            hi = z;
            d_hi = d;
        } else if (d > 0.0 && d_lo > 0.0) || (d < 0.0 && d_lo < 0.0) {
            lo = z;
            d_lo = d;
        }
        if hi - lo < 1e-4 {
            return Ok(Some(0.5 * (lo + hi)));
        }
    }
    Ok(Some(z))
}

/// MESA's bisection for the largest `Z` with `Af > 0` on `Y < 0`
/// (`Af_bisection_search`, tolerance `1e-4`, 50 steps), given
/// `Af(lo) > 0 >= Af(hi)`.
fn af_edge<P: MathPolicy>(
    k: &TdcControls,
    dt: f64,
    i: &TdcTerms<D1<P>>,
    (mut lo, mut hi): (f64, f64),
) -> f64 {
    let mut z = 0.5 * (lo + hi);
    for _ in 0..50 {
        z = 0.5 * (lo + hi);
        if q_at(k, dt, i, false, z).2 > 0.0 {
            lo = z;
        } else {
            hi = z;
        }
        if hi - lo < 1e-4 {
            return lo;
        }
    }
    z
}

/// The solution of `get_TDC_solution` (`tdc.f90:50-216`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdcSolution<R> {
    /// `Y = gradT - gradL`.
    pub y: R,
    /// Convective speed `sqrt(2/3) Af(Y)` before the cap (cm s^-1).
    pub v_c: R,
    /// The outcome taken.
    pub path: TdcPath,
    /// The root solve, where one ran.
    pub root: Option<RootInfo>,
}

/// MESA's `get_TDC_solution` for the terms `i`, step `dt` (s), residual
/// scale `scale` (erg s^-1) and bracket `(zlb, zub)` of `Z = ln|Y|`.
///
/// # Errors
///
/// [`TdcError`] where MESA's solve returns `ierr` or stops.
pub fn get_tdc_solution<R: Real>(
    k: &TdcControls,
    dt: f64,
    scale: f64,
    i: &TdcTerms<R>,
    (zlb, zub): (f64, f64),
) -> Result<TdcSolution<R>, TdcError> {
    if k.alpha == 0.0 || dt <= 0.0 {
        return Err(TdcError::BadCall);
    }
    if !(scale.is_finite() && i.a0.val().is_finite()) {
        return Err(TdcError::NonFinite);
    }
    let c = R::cst;
    let v = i.values();
    let at = |z: f64| q_at(k, dt, &v, false, z);
    let positive = compute_q(k, dt, &v, D1::new(0.0, [0.0])).0.v > 0.0;
    let solve = |lo: f64, hi: f64| root(k, dt, scale, &v, positive, (lo, hi));
    let (path, found) = if positive {
        (TdcPath::Positive, Some(solve(zlb, zub)?))
    } else if v.a0.v < 1e-10 {
        (TdcPath::RadNoStartSpeed, None)
    } else if at(zlb).2 == 0.0 {
        (TdcPath::RadAfZero, None)
    } else {
        let z0 = if at(zub).2 > 0.0 {
            zub
        } else {
            af_edge(k, dt, &v, (zlb, zub))
        };
        match slope_root(k, dt, &v, (zlb, z0))? {
            Some(z1) if at(z1).0 < 0.0 => (TdcPath::RadBelowExtremum, None),
            Some(z1) => match solve(zlb, z1) {
                Ok(r) => (TdcPath::RootBelowExtremum, Some(r)),
                Err(_) => (TdcPath::RootAboveExtremum, Some(solve(z1, z0)?)),
            },
            None if at(z0).0 > 0.0 => {
                (TdcPath::RootNoExtremum, Some(solve(zlb, z0)?))
            }
            None => (TdcPath::RadNoExtremum, None),
        }
    };
    // The root's partials by the implicit function theorem: `Q` with the
    // structure partials at the fixed root value gives `dQ/dx`.
    let (y, root_info) = match found {
        None => ((i.l - i.l0 * i.gradl) / i.l0, None),
        Some((z, info)) => {
            let e = D1::<R::Policy>::new(z, [0.0]).exp().v;
            let yv = if positive { e } else { -e };
            let qx = compute_q(k, dt, i, c(yv)).0;
            (c(yv) - (qx - c(qx.val())) / c(info.dq_dy), Some(info))
        }
    };
    let v_c = c(SQRT_2_DIV_3) * compute_q(k, dt, i, y).1;
    if !v_c.val().is_finite() {
        return Err(TdcError::NonFinite);
    }
    Ok(TdcSolution {
        y,
        v_c,
        path,
        root: root_info,
    })
}

/// The terms of [`TdcTerms`] at a face (`set_TDC`, `turb.f90:138-170`).
#[must_use]
pub fn tdc_terms<R: Real>(
    k: &TdcControls,
    s: &TdcStep,
    f: &TdcFace<R>,
) -> TdcTerms<R> {
    let c = R::cst;
    let t4 = f.t * f.t * f.t * f.t;
    TdcTerms {
        a0: c(s.vc_start / SQRT_2_DIV_3),
        c0: c(k.alpha_c * k.alpha * 0.5 * SQRT_2_DIV_3 * 4.0 * PI)
            * f.rho
            * f.t
            * f.cp
            * f.r
            * f.r,
        l: c(64.0 * PI * SIGMA_SB) * t4 * f.grav * f.r * f.r * f.gradr
            / (c(3.0) * f.p * f.kap),
        l0: c(16.0 * PI * A_RAD * C_LIGHT / 3.0 * f.cgrav * f.m) * t4
            / (f.p * f.kap),
        gradl: f.gradl,
        grada: f.grada,
        t: f.t,
        rho: f.rho,
        dv: f.dv,
        cp: f.cp,
        kap: f.kap,
        hp: f.hp,
        // `corr` is `Gamma / (1 + Gamma)`, which `form` does not touch.
        corr: cox(f, k.alpha, c(k.alpha) * f.hp, 1e99, ZetaForm::Identity).corr,
        eq_div_w: f.eq_div_w,
        h: f.energy + f.p / f.rho,
    }
}

/// The radiative root of a held face ([`TdcStep::prefer_rad`],
/// [`crate::tdc_hold`]): `Y = radY` with no speed, where `Q(0) <= 0`, the
/// face has a start speed and `Af(radY) = 0`, so that `Y = radY` is a
/// root of `Q`; `None` otherwise (MESA's choice follows).
///
/// Departure from MESA (#2225): MESA takes the convective root wherever
/// one exists (`tdc.f90:115-146`); a held face takes `Y = radY` instead.
fn held_radiative<R: Real>(
    k: &TdcControls,
    s: &TdcStep,
    i: &TdcTerms<R>,
) -> Option<TdcSolution<R>> {
    if !s.prefer_rad || s.dt <= 0.0 || i.a0.val() < 1e-10 {
        return None;
    }
    let v = i.values();
    if compute_q(k, s.dt, &v, D1::new(0.0, [0.0])).0.v > 0.0 {
        return None;
    }
    let y = (i.l - i.l0 * i.gradl) / i.l0;
    let (_, af) = compute_q(k, s.dt, i, y);
    #[allow(clippy::float_cmp)]
    let root = af.val() == 0.0;
    root.then(|| TdcSolution {
        y,
        v_c: R::cst(SQRT_2_DIV_3) * af,
        path: TdcPath::HeldRadiative,
        root: None,
    })
}

/// TDC at one face: MESA's `set_TDC` (`turb.f90:114-204`) with the
/// numerics of the module documentation. Its signature is [`TdcKernel`].
///
/// # Errors
///
/// [`TdcError`] where MESA's solve returns `ierr` or stops.
pub fn tdc<R: Real>(
    k: &TdcControls,
    s: &TdcStep,
    f: &TdcFace<R>,
) -> Result<TdcOut<R>, TdcError> {
    let c = R::cst;
    let i = tdc_terms(k, s, f);
    let sol = match held_radiative(k, s, &i) {
        Some(sol) => sol,
        None => get_tdc_solution(k, s.dt, s.scale, &i, Z_BRACKET)?,
    };
    let (mut y, mut v_c) = (sol.y, sol.v_c);
    if v_c.val() > s.max_conv_vel {
        // `turb.f90:179-187`.
        v_c = c(s.max_conv_vel);
        let lc = i.c0 * c(SQRT_2_DIV_3 * s.max_conv_vel);
        let lc = if k.include_mlt_corr { lc * i.corr } else { lc };
        y = (i.l - i.l0 * i.gradl) / (i.l0 + lc);
    }
    Ok(TdcOut {
        grad_t: y + f.gradl,
        y,
        v_c,
        d_mix: v_c * f.hp * c(k.alpha / 3.0),
        convective: v_c.val() > 0.0,
        path: sol.path,
        root: sol.root,
    })
}

#[cfg(test)]
mod tests {
    use spyres_next_num::Exact;

    use super::*;

    fn linear_terms(l: f64, l0: f64) -> TdcTerms<D1<Exact>> {
        let c = D1::<Exact>::cst;
        TdcTerms {
            a0: c(0.0),
            c0: c(0.0),
            l: c(l),
            l0: c(l0),
            gradl: c(0.0),
            grada: c(0.3),
            t: c(1.0e5),
            rho: c(1.0e-3),
            dv: c(0.0),
            cp: c(1.0e8),
            kap: c(1.0),
            hp: c(1.0e9),
            corr: c(1.0),
            eq_div_w: c(0.0),
            h: c(1.0e13),
        }
    }

    /// A face of 7M_prems_to_AGB (model 53, dt 2.046e6 s, mixing-length
    /// alpha 1.73) where `Q` has three negative roots: `Y = radY` with
    /// `Af = 0`, a middle root, and the coasting root near `Y = 0` that
    /// MESA takes (the engine's terms there, `#2225`).
    fn bistable_face() -> (TdcControls, f64, TdcTerms<D1<Exact>>) {
        let c = D1::<Exact>::cst;
        let terms = TdcTerms {
            a0: c(9.221503275020375e3),
            c0: c(3.418392362289259e35),
            l: c(5.6624134843023704e35),
            l0: c(1.5399092776730007e36),
            gradl: c(3.683730153539152e-1),
            grada: c(3.683730153539152e-1),
            t: c(6.679538475971165e5),
            rho: c(1.6690686990573477e-4),
            dv: c(0.0),
            cp: c(4.4332043227131504e8),
            kap: c(1.0301199098784952e0),
            hp: c(2.226651110291116e12),
            corr: c(1.0),
            eq_div_w: c(0.0),
            h: c(9.643295742562663e13),
        };
        (TdcControls::mesa(1.73), 2.0462090858994706e6, terms)
    }

    fn step(dt: f64, terms: &TdcTerms<D1<Exact>>, prefer_rad: bool) -> TdcStep {
        TdcStep {
            dt,
            vc_start: terms.a0.v * SQRT_2_DIV_3,
            scale: terms.l.v,
            max_conv_vel: 1e99,
            prefer_rad,
        }
    }

    /// Sign changes of `Q` over `Y` in `[-1, -1e-12]` on a log grid.
    fn negative_roots(
        k: &TdcControls,
        dt: f64,
        t: &TdcTerms<D1<Exact>>,
    ) -> usize {
        let q = |y: f64| compute_q(k, dt, t, D1::<Exact>::cst(y)).0.v;
        let n = 4000;
        (0..n)
            .filter(|&j| {
                let y = |j: i32| {
                    -(-27.631_021_115_928_547 * f64::from(j) / f64::from(n))
                        .exp()
                };
                let j = j as i32;
                (q(y(j)) > 0.0) != (q(y(j + 1)) > 0.0)
            })
            .count()
    }

    #[test]
    fn a_held_face_takes_the_radiative_root_where_it_is_one_of_three_roots() {
        let (k, dt, t) = bistable_face();
        assert_eq!(negative_roots(&k, dt, &t), 3);
        let mesa = get_tdc_solution(&k, dt, t.l.v, &t, Z_BRACKET).unwrap();
        assert_eq!(mesa.path, TdcPath::RootBelowExtremum);
        assert!(
            mesa.y.v > -1e-6 && mesa.v_c.v > 1e3,
            "MESA coasts: {mesa:?}"
        );
        assert!(held_radiative(&k, &step(dt, &t, false), &t).is_none());
        let held = held_radiative(&k, &step(dt, &t, true), &t).unwrap();
        let rady = (t.l - t.l0 * t.gradl) / t.l0;
        assert_eq!(held.path, TdcPath::HeldRadiative);
        assert_eq!(held.y.v.to_bits(), rady.v.to_bits());
        assert_eq!(held.v_c.v, 0.0);
        let q = compute_q(&k, dt, &t, held.y).0.v;
        assert!(
            q.abs() / t.l.v < 1e-12,
            "radY is a root: Q/L = {}",
            q / t.l.v
        );
    }

    #[test]
    fn a_held_face_keeps_mesa_choice_where_the_radiative_root_is_not_a_root() {
        // A step too short for the convection to die: Af(radY) > 0.
        let (k, dt, t) = bistable_face();
        let short = dt * 1e-3;
        let af = compute_q(&k, short, &t, (t.l - t.l0 * t.gradl) / t.l0).1.v;
        assert!(af > 0.0);
        assert!(held_radiative(&k, &step(short, &t, true), &t).is_none());
        // Q(0) > 0: the positive root, whatever the hold.
        let mut hot = t;
        hot.l = hot.l * D1::<Exact>::cst(1.01);
        assert!(compute_q(&k, dt, &hot, D1::<Exact>::cst(0.0)).0.v > 0.0);
        assert!(held_radiative(&k, &step(dt, &hot, true), &hot).is_none());
    }

    fn linear_controls() -> TdcControls {
        let mut k = TdcControls::mesa(2.0);
        k.include_mlt_corr = false;
        k
    }

    #[test]
    fn collapsed_bracket_with_small_correction_is_accepted() {
        let k = linear_controls();
        // Bracket collapses on iteration 1 at z_mid = -0.5 * eps, where
        // exp(-0.5 * eps) = 1 - 0.5 * eps so q = eps > 0, residual > 1e-8,
        // and |Q / (dQ/dZ)| ~ 0.5 * eps < 1e-13.
        let terms = linear_terms(2.0, 2.0);
        let scale = 1.0e-10;
        let (lo, hi) = (-2.0 * f64::EPSILON, f64::EPSILON);
        let z_mid = 0.5 * (lo + hi);
        let (q, dqdz, _, _, _) = q_at(&k, 1.0, &terms, true, z_mid);
        assert!(q.abs() / scale > MESA_RESIDUAL_TOL);
        assert!(dqdz.is_finite() && dqdz.abs() >= 1.0e-99);
        assert!((q / dqdz).abs() < MESA_CORRECTION_TOL);
        let (z, info) = root(&k, 1.0, scale, &terms, true, (lo, hi))
            .expect("small correction at collapsed bracket should accept");
        assert_eq!(z, z_mid);
        assert!(info.collapsed);
        assert!(info.residual > MESA_RESIDUAL_TOL);
    }

    #[test]
    fn collapsed_bracket_with_small_residual_and_large_correction_is_accepted()
    {
        let k = linear_controls();
        // At Z ~ 500, 4 * eps * Z ~ 4.44e-13 > MESA_CORRECTION_TOL. With
        // scale = l * 1e-4, residual ~ 1.39e-9 is in (RESIDUAL_TOL, 1e-8], so
        // the residual rule accepts even though |Q / (dQ/dZ)| >= 1e-13.
        let z0 = 500.0;
        let step = f64::EPSILON * z0;
        let lo = z0;
        let hi = z0 + 3.0 * step;
        let z_mid = 0.5 * (lo + hi);
        let z_star = z0 + 2.75 * step;
        let l = z_star.exp();
        let terms = linear_terms(l, 1.0);
        let scale = l * 1.0e-4;
        let (q, dqdz, _, _, _) = q_at(&k, 1.0, &terms, true, z_mid);
        let residual = q.abs() / scale;
        assert!(residual > RESIDUAL_TOL && residual <= MESA_RESIDUAL_TOL);
        assert!((q / dqdz).abs() >= MESA_CORRECTION_TOL);
        let (_, info) = root(&k, 1.0, scale, &terms, true, (lo, hi))
            .expect("residual <= MESA_RESIDUAL_TOL should accept");
        assert!(info.collapsed);
        assert!(info.residual > RESIDUAL_TOL);
        assert!(info.residual <= MESA_RESIDUAL_TOL);
    }

    #[test]
    fn collapsed_bracket_with_large_residual_and_large_correction_is_rejected()
    {
        let k = linear_controls();
        // Same collapsed bracket with residual > MESA_RESIDUAL_TOL and
        // |Q / (dQ/dZ)| >= 1e-13 must still fail.
        let z0 = 500.0;
        let step = f64::EPSILON * z0;
        let lo = z0;
        let hi = z0 + 3.0 * step;
        let z_mid = 0.5 * (lo + hi);
        let z_star = z0 + 2.75 * step;
        let l = z_star.exp();
        let terms = linear_terms(l, 1.0);
        let scale = l * 1.0e-6;
        let (q, dqdz, _, _, _) = q_at(&k, 1.0, &terms, true, z_mid);
        let residual = q.abs() / scale;
        assert!(residual > MESA_RESIDUAL_TOL);
        assert!((q / dqdz).abs() >= MESA_CORRECTION_TOL);
        assert_eq!(
            root(&k, 1.0, scale, &terms, true, (lo, hi)),
            Err(TdcError::NotConverged)
        );
    }

    #[test]
    fn collapsed_bracket_with_degenerate_derivative_is_rejected() {
        let k = linear_controls();
        // Same collapsed bracket as the accepted case, scaled by 2^-400 so
        // residual > MESA_RESIDUAL_TOL and |dQ/dZ| < 1e-99 rejects per
        // `tdc.f90:297`.
        let s = 2.0_f64.powi(-400);
        let terms = linear_terms(2.0 * s, 2.0 * s);
        let scale = 1.0e-10 * s;
        let (lo, hi) = (-2.0 * f64::EPSILON, f64::EPSILON);
        let z_mid = 0.5 * (lo + hi);
        let (q, dqdz, _, _, _) = q_at(&k, 1.0, &terms, true, z_mid);
        assert!(q.abs() / scale > MESA_RESIDUAL_TOL);
        assert!(dqdz.abs() < 1.0e-99);
        assert!((q / dqdz).abs() < MESA_CORRECTION_TOL);
        assert_eq!(
            root(&k, 1.0, scale, &terms, true, (lo, hi)),
            Err(TdcError::NotConverged)
        );
    }
}
