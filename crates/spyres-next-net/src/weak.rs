// SPDX-License-Identifier: GPL-3.0-or-later
//! Free-nucleon capture rates with their temperature derivative (#2228).
//!
//! MESA's `approx21_weak_rates` (`net/private/net_approx21.f90:302-316`)
//! sets `d rate/dT = d rate/drho = 0` for `rpen` and `rnep`, and discards
//! the derivatives that `eval_ni56_ec_rate` and `eval_co56_ec_rate` return
//! (lines 322-345). The `Consistent` semantics need them: this module
//! evaluates the `ecapnuc` formula (`rates/private/ratelib.f90`, as
//! transcribed in the frozen `spyres_rates::ecapnuc`) with a forward dual
//! number. The rates depend on `T` directly and through the electron
//! degeneracy `eta` the equation of state gives (MESA passes `s% eta(k)`,
//! `star/private/net.f90:249`, to `eval_ecapnuc_rate`,
//! `net/private/net_approx21.f90:302`), and on `rho` only through `eta`.
//! Values are the same operations in the same order as the frozen
//! transcription.

use spyres_const::{CLIGHT, KERG, LN2, ME, PI2};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Value and derivative with respect to `T`.
#[derive(Debug, Clone, Copy)]
struct D(f64, f64);

impl Add for D {
    type Output = D;
    fn add(self, o: D) -> D {
        D(self.0 + o.0, self.1 + o.1)
    }
}
impl Sub for D {
    type Output = D;
    fn sub(self, o: D) -> D {
        D(self.0 - o.0, self.1 - o.1)
    }
}
impl Mul for D {
    type Output = D;
    fn mul(self, o: D) -> D {
        D(self.0 * o.0, self.1 * o.0 + self.0 * o.1)
    }
}
impl Mul<D> for f64 {
    type Output = D;
    fn mul(self, o: D) -> D {
        D(self * o.0, self * o.1)
    }
}
impl Div<f64> for D {
    type Output = D;
    fn div(self, o: f64) -> D {
        D(self.0 / o, self.1 / o)
    }
}
impl Neg for D {
    type Output = D;
    fn neg(self) -> D {
        D(-self.0, -self.1)
    }
}
fn c(x: f64) -> D {
    D(x, 0.0)
}

/// `[rpen, d rpen/dT, d rpen/drho]` and the same for `rnep` (s^-1,
/// s^-1 K^-1, s^-1 cm^3 g^-1) at degeneracy `eta = [eta, d eta/d ln rho,
/// d eta/d ln T]` (the equation of state's, #2205). The derivatives are
/// total: they include the change of `eta` with `T` and `rho`. With
/// `d eta/d ln rho = 0` the `rho` derivative is exactly `0`.
#[must_use]
pub fn ecapnuc_rates(
    eta: [f64; 3],
    temp: f64,
    rho: f64,
) -> ([f64; 3], [f64; 3]) {
    let [eta0, eta_r, eta_t] = eta;
    let (p, n) = ecapnuc_dual(D(eta0, eta_t / temp), 1.0, temp, rho);
    let (pr, nr) = if eta_r == 0.0 {
        (0.0, 0.0)
    } else {
        // `d rate / d eta` at fixed `T`, times `d eta / d rho`.
        let (pe, ne) = ecapnuc_dual(D(eta0, 1.0), 0.0, temp, rho);
        (pe.1 * eta_r / rho, ne.1 * eta_r / rho)
    };
    ([p.0, p.1, pr], [n.0, n.1, nr])
}

/// The rates with one forward derivative: `etakep` carries its own, and
/// `T` the seed `t_seed` (1 for a `T` derivative, 0 to hold `T`).
/// The rates of [`ecapnuc_rates`] alone, the same bits, with partials of
/// no meaning (zero): the values of the dual arithmetic do not read the
/// derivative parts.
#[must_use]
pub fn ecapnuc_values(eta0: f64, temp: f64, rho: f64) -> ([f64; 3], [f64; 3]) {
    let (p, n) = ecapnuc_dual(D(eta0, 0.0), 0.0, temp, rho);
    ([p.0, 0.0, 0.0], [n.0, 0.0, 0.0])
}

#[allow(clippy::many_single_char_names)]
fn ecapnuc_dual(etakep: D, t_seed: f64, temp: f64, rho: f64) -> (D, D) {
    const C2ME: f64 = ME * CLIGHT * CLIGHT;
    const K_DIV_C2ME: f64 = KERG / C2ME;
    const CMK5: f64 =
        K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME * K_DIV_C2ME;
    const QN1: f64 = -2.071_644_6e-6;
    const QN2: f64 = 2.071_644_6e-6;
    const FT: f64 = 1_083.926_9;
    let t9 = temp * 1.0e-9;
    if t9 < 1.0e-3 || rho < 1.0e-9 || etakep.0 < -50.0 {
        return (c(0.0), c(0.0));
    }
    let t = D(temp, t_seed);
    // a / (KERG * T) with its T derivative, in the frozen operation order
    // (`a / KERG / temp`).
    let over_kt = |a: f64| {
        let v = a / KERG / temp;
        D(v, -v / temp * t_seed)
    };
    let branch = |qn: f64, etael: D, etaef: D| -> D {
        let t5 = t * t * t * t * t;
        let zetan = over_kt(qn);
        let eta = etaef - etael;
        let big = eta.0 > 6.8e2;
        let exeta = if big {
            c(0.0)
        } else {
            let e = spyres_math::exp(eta.0);
            D(e, e * eta.1)
        };
        let etael2 = etael * etael;
        let etael3 = etael2 * etael;
        let etael4 = etael3 * etael;
        let zetan2 = zetan * zetan;
        let f0 = if big {
            eta
        } else {
            D(spyres_math::log1p(exeta.0), exeta.1 / (1.0 + exeta.0))
        };
        let f1l = exeta;
        let f2l = 2.0 * f1l;
        let f3l = 6.0 * f1l;
        let f4l = 24.0 * f1l;
        let (f1g, f2g, f3g, f4g) = if eta.0 > 0.0 {
            let em = spyres_math::exp(-eta.0);
            let exmeta = D(em, -em * eta.1);
            let eta2 = eta * eta;
            let eta3 = eta2 * eta;
            let eta4 = eta3 * eta;
            (
                0.5 * eta2 + c(2.0) - exmeta,
                eta3 / 3.0 + 4.0 * eta + 2.0 * exmeta,
                0.25 * eta4 + (0.5 * PI2) * eta2 + c(12.0) - 6.0 * exmeta,
                0.2 * eta4 * eta
                    + (2.0 * PI2 / 3.0) * eta3
                    + 48.0 * eta
                    + 24.0 * exmeta,
            )
        } else {
            (c(0.0), c(0.0), c(0.0), c(0.0))
        };
        let fac3 = 2.0 * zetan + 4.0 * etael;
        let fac2 = 6.0 * etael2 + 6.0 * etael * zetan + zetan2;
        let fac1 = 4.0 * etael3 + 6.0 * etael2 * zetan + 2.0 * etael * zetan2;
        let fac0 = etael4 + 2.0 * zetan * etael3 + etael2 * zetan2;
        let rie = if eta.0 > 0.0 {
            f4g + fac3 * f3g + fac2 * f2g + fac1 * f1g + fac0 * f0
        } else {
            f4l + fac3 * f3l + fac2 * f2l + fac1 * f1l + fac0 * f0
        };
        (LN2 * CMK5) * t5 * rie / FT
    };
    let etaef = etakep + over_kt(C2ME);
    let rpen = branch(QN1, over_kt(QN2), etaef);
    let rnep = branch(QN2, over_kt(C2ME), -etaef);
    (rpen, rnep)
}

#[cfg(test)]
mod tests {
    use super::ecapnuc_rates;

    #[test]
    fn capture_rates_match_the_frozen_values_and_finite_differences() {
        for &(t, rho, eta) in &[
            (3e9, 1e8, 0.0),
            (6e9, 1e9, 0.0),
            (1.5e9, 1e7, 0.0),
            (5e9, 1e9, 2.0),
            (8e9, 1e9, -3.0),
        ] {
            let (rp, rn, _, _) = spyres_rates::eval_ecapnuc_rate(eta, t, rho);
            let (a, b) = ecapnuc_rates([eta, 0.0, 0.0], t, rho);
            assert!(
                (a[0] - rp).abs() <= 2e-15 * rp.abs(),
                "rpen {} vs {rp}",
                a[0]
            );
            assert!(
                (b[0] - rn).abs() <= 2e-15 * rn.abs(),
                "rnep {} vs {rn}",
                b[0]
            );
            let h = 1e-4 * t;
            let fd = |f: &dyn Fn(f64) -> f64| {
                let d1 = (f(t + h) - f(t - h)) / (2.0 * h);
                let d2 = (f(t + h / 2.0) - f(t - h / 2.0)) / h;
                (4.0 * d2 - d1) / 3.0
            };
            let dp = fd(&|tt| ecapnuc_rates([eta, 0.0, 0.0], tt, rho).0[0]);
            let dn = fd(&|tt| ecapnuc_rates([eta, 0.0, 0.0], tt, rho).1[0]);
            assert!(
                (a[1] - dp).abs() <= 1e-8 * dp.abs(),
                "d rpen/dT {} vs {dp}",
                a[1]
            );
            assert!(
                (b[1] - dn).abs() <= 1e-8 * dn.abs(),
                "d rnep/dT {} vs {dn}",
                b[1]
            );
            assert!(a[2] == 0.0 && b[2] == 0.0, "rho derivative at fixed eta");
        }
    }

    #[test]
    fn capture_rate_derivatives_include_the_change_of_eta_with_t_and_rho() {
        // `eta(T, rho) = eta0 + et ln(T/T0) + er ln(rho/rho0)`.
        for &(t0, r0, eta0, et, er) in &[
            (3e9, 1e8, 0.5, -1.3, 0.7),
            (5e9, 1e9, 2.0, -1.0, 0.6),
            (8e9, 1e9, -3.0, -0.4, 0.2),
        ] {
            let at = |t: f64, r: f64| {
                let e = eta0
                    + et * spyres_math::log(t / t0)
                    + er * spyres_math::log(r / r0);
                ecapnuc_rates([e, er, et], t, r)
            };
            let (a, b) = at(t0, r0);
            let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
                let h = 1e-4 * x;
                let d1 = (f(x + h) - f(x - h)) / (2.0 * h);
                let d2 = (f(x + h / 2.0) - f(x - h / 2.0)) / h;
                (4.0 * d2 - d1) / 3.0
            };
            let checks = [
                (a[1], rich(&|t| at(t, r0).0[0], t0), "d rpen/dT"),
                (b[1], rich(&|t| at(t, r0).1[0], t0), "d rnep/dT"),
                (a[2], rich(&|r| at(t0, r).0[0], r0), "d rpen/drho"),
                (b[2], rich(&|r| at(t0, r).1[0], r0), "d rnep/drho"),
            ];
            for (v, fd, what) in checks {
                assert!(
                    (v - fd).abs() <= 1e-7 * fd.abs(),
                    "{what} {v} vs {fd} at T {t0:e} eta {eta0}"
                );
            }
        }
    }
}
