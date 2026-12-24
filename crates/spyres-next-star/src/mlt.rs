// SPDX-License-Identifier: GPL-3.0-or-later
//! Convection: the Schwarzschild criterion with local mixing-length theory
//! in the form of Henyey, Vardya & Bodenheimer (1965), which allows
//! radiative losses of optically thin convective elements.
//!
//! At a face, `grad_rad = 3 kappa L P / (16 pi a c G m T^4)`. The face is
//! convective where `grad_rad > grad_L` with `grad_L = grad_ad`
//! (Schwarzschild; MESA's default `use_Ledoux_criterion = .false.`).
//!
//! With mixing length `Lambda = alpha H_P`, optical thickness of an element
//! `omega = Lambda rho kappa` and `q = chi_T / chi_rho`, the efficiency
//! parameters are (Henyey et al. 1965, with their `y` and the velocity
//! parameter `nu`; MESA defaults `y = 1/3`, `nu = 8`)
//!
//! `g = 1 + 1 / (y omega^2)`,
//! `a0 = (3/16) (1/2) (8/y) / g` (`9/4` for an optically thick element),
//! `A = 4 c_P sqrt(P q rho / nu) alpha omega g / ((8/y) a c T^3)`,
//!
//! and the convective efficiency `Gamma` is the positive root of
//! `a0 Gamma^3 + Gamma^2 + Gamma - a0 B^3 = 0`, `B^3 = (A^2/a0)(grad_rad -
//! grad_L)`, solved in closed form. Then `zeta = min(Gamma^3 / B^3, 1)`,
//! `grad_T = (1 - zeta) grad_rad + zeta grad_L`, the convective velocity is
//! `v_c = alpha sqrt(q P / (8 rho)) Gamma / A` and the mixing coefficient
//! `D = v_c Lambda / 3`.
//!
//! The pressure scale height is `H_P = min(P / (rho g), sqrt(P / G) / rho)`
//! (MESA's default `alt_scale_height_flag = .true.`, which caps `H_P` near
//! the centre where `g -> 0`).
//!
//! These are the equations MESA's `calc_MLT` solves for
//! `MLT_option = 'Henyey'` (`turb/private/mlt.f90`); this file is written
//! from the equations, not translated. The kernel branches on values
//! (convective or not), which is fine for the dual-number Jacobian but not
//! vectorisable; `P-KERN` owns that.

use spyres_next_num::Real;

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI, G};

/// Henyey parameter `y` (MESA default `Henyey_MLT_y_param`).
pub const HENYEY_Y: f64 = 1.0 / 3.0;
/// Henyey parameter `nu` (MESA default `Henyey_MLT_nu_param`).
pub const HENYEY_NU: f64 = 8.0;

/// Which instability criterion decides where a face is convective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    /// `grad_rad > grad_ad`.
    Schwarzschild,
}

/// Convection settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Convection {
    /// Mixing-length parameter `alpha` (dimensionless).
    pub alpha: f64,
    /// Instability criterion.
    pub criterion: Criterion,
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
    /// Convective velocity (cm s^-1); zero where radiative.
    pub v_c: R,
    /// Mixing diffusion coefficient (cm^2 s^-1); zero where radiative.
    pub d_mix: R,
    /// Pressure scale height (cm).
    pub h_p: R,
}

/// Evaluates convection at one face with mixing-length parameter `alpha`.
#[must_use]
pub fn mlt<R: Real>(f: &FaceIn<R>, alpha: f64) -> FaceOut<R> {
    let c = R::cst;
    let g = c(G * f.m) / (f.r * f.r);
    let t2 = f.t * f.t;
    let t3 = t2 * f.t;
    let grad_rad = c(3.0 / (4.0 * FOUR_PI * A_RAD * C_LIGHT * G * f.m))
        * f.kap
        * f.lum
        * f.p
        / (t2 * t2);
    let grad_l = f.grad_ad;
    let h1 = f.p / (f.rho * g);
    let h2 = (f.p / c(G)).sqrt() / f.rho;
    let h_p = if h2.val() < h1.val() { h2 } else { h1 };
    let radiative = FaceOut {
        grad_rad,
        grad_t: grad_rad,
        v_c: c(0.0),
        d_mix: c(0.0),
        h_p,
    };
    if grad_rad.val() <= grad_l.val() {
        return radiative;
    }
    let lam = c(alpha) * h_p;
    let q = f.delta;
    let omega = lam * f.rho * f.kap;
    let (ff1, ff2, ff3, ff4) =
        (1.0 / HENYEY_NU, 0.5, 8.0 / HENYEY_Y, 1.0 / HENYEY_Y);
    let gw = c(ff4) / (omega * omega) + c(1.0);
    let a0 = c(3.0 / 16.0 * ff2 * ff3) / gw;
    let a = c(4.0)
        * f.cp
        * (c(ff1) * f.p * q * f.rho).sqrt()
        * c(alpha)
        * omega
        * gw
        / (c(ff3 * A_RAD * C_LIGHT) * t3);
    let b3 = a * a / a0 * (grad_rad - grad_l);
    let gamma = cubic_root(a0, a0 * b3);
    if gamma.val() <= 0.0 || !gamma.val().is_finite() {
        return radiative;
    }
    let mut zeta = gamma * gamma * gamma / b3;
    if !zeta.val().is_finite() {
        return radiative;
    }
    if zeta.val() > 1.0 {
        zeta = c(1.0);
    }
    let grad_t = (c(1.0) - zeta) * grad_rad + zeta * grad_l;
    let v_c = c(alpha) * (q * f.p / (c(8.0) * f.rho)).sqrt() * gamma / a;
    FaceOut {
        grad_rad,
        grad_t,
        v_c,
        d_mix: v_c * lam / c(3.0),
        h_p,
    }
}

/// Positive real root of `a0 x^3 + x^2 + x - d = 0` (`a0, d > 0`), by
/// Cardano's formula in the form that stays real for every `a0 > 0`.
fn cubic_root<R: Real>(a0: R, d: R) -> R {
    let c = R::cst;
    let t = c(3.0) * a0 - c(1.0);
    let f = c(9.0) * a0 - c(2.0) + c(27.0) * a0 * a0 * d;
    let disc = f * f + c(4.0) * t * t * t;
    let f0 = if disc.val() > 0.0 { disc.sqrt() } else { f };
    let s = f + f0;
    let two13 = 1.259_921_049_894_873_2_f64; // 2^(1/3)
    let cardano = if s.val() > 0.0 {
        let f1 = s.pow(c(1.0 / 3.0));
        (c(two13 * two13) * f1 - c(2.0 * two13) * t / f1 - c(2.0))
            / (c(6.0) * a0)
    } else {
        c(f64::NAN)
    };
    // The closed form cancels badly when `d` is small (`x ~ d`); polish
    // with Newton's method on `g(x) = a0 x^3 + x^2 + x - d`, which is
    // increasing and convex for `x > 0`. `min(d, (d / a0)^(1/3))` bounds the
    // root from above, from where Newton converges monotonically.
    let upper = if d.val() < (d / a0).pow(c(1.0 / 3.0)).val() {
        d
    } else {
        (d / a0).pow(c(1.0 / 3.0))
    };
    let mut x = if cardano.val().is_finite()
        && cardano.val() > 0.0
        && cardano.val() <= upper.val()
    {
        cardano
    } else {
        upper
    };
    for _ in 0..6 {
        let g = ((a0 * x + c(1.0)) * x + c(1.0)) * x - d;
        let dg = (c(3.0) * a0 * x + c(2.0)) * x + c(1.0);
        x = x - g / dg;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::cubic_root;
    use spyres_next_num::{Exact, Plain, Real};

    #[test]
    fn cubic_root_solves_the_efficiency_cubic() {
        for &a0 in &[0.01, 0.3, 9.0 / 4.0, 40.0] {
            for &d in &[1e-6, 0.5, 3.0, 1e6] {
                let x =
                    cubic_root(Plain::<Exact>::new(a0), Plain::new(d)).val();
                let r = a0 * x * x * x + x * x + x - d;
                assert!(x > 0.0);
                assert!(r.abs() <= 1e-9 * d.max(1.0), "a0={a0} d={d} r={r}");
            }
        }
    }
}
