// SPDX-License-Identifier: GPL-3.0-or-later
//! Convection: the Schwarzschild or Ledoux criterion with mixing-length
//! theory.
//!
//! At a face, `grad_rad = 3 kappa L P / (16 pi a c G m T^4)` and the
//! neutral gradient is `grad_L = grad_ad + B`, with the composition term
//! `B = grad_mu / delta` for the Ledoux criterion (`grad_mu = dln mu /
//! dln P`; `phi = 1` for an ideal gas with radiation) and `B = 0` for the
//! Schwarzschild criterion. Where `grad_rad <= grad_L` the face is
//! radiative and `grad_T = grad_rad`.
//! Elsewhere the temperature gradient follows the local mixing-length
//! theory in the form of Kippenhahn, Weigert and Weiss (2012, ch. 7): with
//! pressure scale height `H_P = P / (rho g)`, mixing length
//! `l = alpha H_P`,
//!
//! `U = 3 a c T^3 / (c_P rho^2 kappa l^2) * sqrt(8 H_P / (g delta))`,
//! `W = grad_rad - grad_L`,
//!
//! and `zeta = xi - U >= 0` the positive root of the cubic
//! `zeta^3 + (8U/9) (zeta^2 + 2 U zeta - W) = 0`. Then
//! `grad_T = grad_L + zeta^2 + 2 U zeta` (the local theory with `grad_L`
//! in place of `grad_ad`, a simplification that matters only where `B`
//! is not zero, at the edges of convective regions), the convective velocity is
//! `v_c = l zeta sqrt(g delta / (8 H_P))` and the mixing diffusion
//! coefficient is `D = v_c l / 3` (cm^2 s^-1).
//!
//! The cubic is solved in `f64` by Newton iteration, which converges
//! monotonically from the upper bound `min((8 U W / 9)^(1/3), W / (2 U))`
//! because the cubic is increasing and convex for `zeta >= 0`; one further
//! Newton correction in the carrier gives the exact implicit-function
//! partials (`d zeta = -dh / h'` at the root).

use spyres_next_num::{MathPolicy, Real};

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G};

/// Which instability criterion decides where a face is convective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    /// `grad_rad > grad_ad`.
    Schwarzschild,
    /// `grad_rad > grad_ad + grad_mu / delta`.
    Ledoux,
}

/// Convection settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Convection {
    /// Mixing-length parameter `alpha` (dimensionless).
    pub alpha: f64,
    /// Instability criterion.
    pub criterion: Criterion,
}

impl Convection {
    /// The composition term `B` at a face from the `ln mu` and `ln P` of
    /// the cells outside (`out`) and inside (`inn`) it and the face
    /// `delta`; zero for the Schwarzschild criterion.
    #[must_use]
    #[allow(clippy::float_cmp)] // equal composition is an exact condition
    pub fn b_term<R: Real>(
        &self,
        ln_mu_out: f64,
        ln_mu_in: f64,
        ln_p_out: R,
        ln_p_in: R,
        delta: R,
    ) -> R {
        match self.criterion {
            Criterion::Schwarzschild => R::cst(0.0),
            // Equal composition gives B = 0 exactly, also where the two
            // cells have equal pressure (the halves of a just-split cell).
            Criterion::Ledoux if ln_mu_out == ln_mu_in => R::cst(0.0),
            Criterion::Ledoux => {
                R::cst(ln_mu_out - ln_mu_in) / (ln_p_out - ln_p_in) / delta
            }
        }
    }
}

/// Inputs of the convection kernel at one face (CGS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceIn<R> {
    /// Temperature (K).
    pub t: R,
    /// Density (g cm^-3).
    pub rho: R,
    /// Pressure (dyn cm^-2).
    pub p: R,
    /// Opacity (cm^2 g^-1).
    pub kap: R,
    /// Specific heat at constant pressure (erg g^-1 K^-1).
    pub cp: R,
    /// Adiabatic gradient (dimensionless).
    pub grad_ad: R,
    /// `delta = chi_T / chi_rho` (dimensionless).
    pub delta: R,
    /// Composition term `B` of the Ledoux criterion (zero for
    /// Schwarzschild; see [`Convection::b_term`]).
    pub b_ledoux: R,
    /// Mass inside the face (g); a constant.
    pub m: f64,
    /// Radius of the face (cm).
    pub r: R,
    /// Luminosity through the face (erg s^-1).
    pub lum: R,
}

/// Outputs of the convection kernel at one face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceOut<R> {
    /// Radiative gradient (dimensionless).
    pub grad_rad: R,
    /// Actual temperature gradient `dln T / dln P` (dimensionless).
    pub grad_t: R,
    /// Mixing diffusion coefficient (cm^2 s^-1); zero where radiative.
    pub d_mix: R,
    /// Discriminant `grad_rad - grad_L`; positive where convective.
    pub y_conv: R,
}

/// Positive root of `zeta^3 + b zeta^2 + c zeta - d = 0` with
/// `b = 8U/9`, `c = 16 U^2 / 9`, `d = 8 U W / 9`, all positive.
fn zeta_root<P: MathPolicy>(u: f64, w: f64) -> f64 {
    let b = 8.0 * u / 9.0;
    let c = 16.0 * u * u / 9.0;
    let d = b * w;
    let mut z = P::pow(d, 1.0 / 3.0).min(w / (2.0 * u));
    for _ in 0..200 {
        let h = ((z + b) * z + c) * z - d;
        let dh = (3.0 * z + 2.0 * b) * z + c;
        let step = h / dh;
        z -= step;
        if step.abs() <= 1e-15 * z.abs() {
            break;
        }
    }
    z
}

/// Evaluates convection at one face with mixing-length parameter `alpha`.
#[must_use]
pub fn mlt<R: Real>(f: &FaceIn<R>, alpha: f64) -> FaceOut<R> {
    let c = R::cst;
    let g = c(G * f.m) / (f.r * f.r);
    let t2 = f.t * f.t;
    let grad_rad = c(3.0 / (4.0 * FOUR_PI * A_RAD * C_LIGHT * G * f.m))
        * f.kap
        * f.lum
        * f.p
        / (t2 * t2);
    let grad_l = f.grad_ad + f.b_ledoux;
    let y = grad_rad - grad_l;
    let conv = grad_l.lt(grad_rad);
    let h_p = f.p / (f.rho * g);
    let ell = c(alpha) * h_p;
    let u = c(3.0 * A_RAD * C_LIGHT) * t2 * f.t
        / (f.cp * f.rho * f.rho * f.kap * ell * ell)
        * (c(8.0) * h_p / (g * f.delta)).sqrt();
    // Positive stand-in for W on radiative faces, so both branches are
    // finite; the select below discards it.
    let w = R::select(conv, y, c(1e-30));
    let z0 = c(zeta_root::<R::Policy>(u.val(), w.val()));
    let b = c(8.0 / 9.0) * u;
    let h = ((z0 + b) * z0 + c(2.0) * b * u) * z0 - b * w;
    let dh = (c(3.0) * z0 + c(2.0) * b) * z0 + c(2.0) * b * u;
    let z = z0 - h / dh;
    let grad_conv = grad_l + z * z + c(2.0) * u * z;
    let v_c = ell * z * (g * f.delta / (c(8.0) * h_p)).sqrt();
    FaceOut {
        grad_rad,
        grad_t: R::select(conv, grad_conv, grad_rad),
        d_mix: R::select(conv, v_c * ell / c(3.0), c(0.0)),
        y_conv: y,
    }
}
