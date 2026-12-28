// SPDX-License-Identifier: GPL-3.0-or-later
//! The equations at one point and the flow of matter through a piece.
//!
//! Units are cgs. `u = (m/M)^(2/3)`, `w = ln(r / m^(1/3))`, and `l` is
//! `L/m` in solar units (3.828e33 / 1.988409870698051e33 erg/g/s).

use crate::num::Num;
use crate::rules::{Rules, NG, NS, RATE};
use spyres_next_num::{Exact, MathPolicy};
use std::f64::consts::PI;

/// Gravitational constant.
pub const G: f64 = 6.67430e-8;
/// Solar mass (g).
pub const MSUN: f64 = 1.988_409_870_698_051e33;
/// Solar luminosity (erg/s).
pub const LSUN: f64 = 3.828e33;
/// Speed of light.
pub const C: f64 = 2.997_924_58e10;
/// Stefan-Boltzmann constant.
pub const SIG: f64 = 5.670_374_419e-5;
/// Radiation constant.
pub const ARAD: f64 = 4.0 * SIG / C;
/// Unit of `l` (erg/g/s).
pub const LS: f64 = LSUN / MSUN;

/// How a point carries heat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Heat {
    /// Radiation only.
    Radiative,
    /// Convection where the radiative gradient exceeds the adiabatic one.
    Schwarzschild,
    /// As above, with this composition gradient (`d ln rho / dX . dX/du`)
    /// holding it back.
    Ledoux(f64),
}

/// Gradients per unit `ln P`.
#[derive(Debug, Clone, Copy)]
pub struct Slopes<N> {
    /// `du/d ln P`.
    pub du: N,
    /// `d ln T/d ln P`.
    pub dt: N,
    /// `dw/d ln P`.
    pub dw: N,
    /// `d ln m/d ln P`.
    pub dm: N,
    /// Radiative less adiabatic gradient.
    pub excess: N,
}

/// Constants of one star that the point equations need.
#[derive(Debug, Clone, Copy)]
pub struct Body {
    /// Mass (g).
    pub mass: f64,
    /// Mixing length in pressure scale heights.
    pub alpha: f64,
    m13: f64,
    m23: f64,
}

impl Body {
    /// A star of `mass` grams with mixing length `alpha`.
    #[must_use]
    pub fn new(mass: f64, alpha: f64) -> Self {
        let m13 = Exact::pow(mass, 1.0 / 3.0);
        Self {
            mass,
            alpha,
            m13,
            m23: m13 * m13,
        }
    }

    /// Mass to the power one third (g^(1/3)).
    #[must_use]
    pub fn m13(&self) -> f64 {
        self.m13
    }

    /// Gradients at a point. `q` holds `ln rho, grad_ad, cp, chi_rho,
    /// chi_T, ln kappa`; `y` holds `ln P, ln T, u, w, l`.
    pub fn slopes<N: Num>(&self, q: &[N], y: [N; 5], heat: Heat) -> Slopes<N> {
        let [ln_p, ln_t, u, w, l] = y;
        let c = N::c;
        let (p, t, kap, e) = (ln_p.exp(), ln_t.exp(), q[5].exp(), w.exp());
        let (e2, vol) = (e * e, (-q[0]).exp());
        let k0 = p * c(1.0 / (G * self.m23));
        let ek = e2 * e2 * k0;
        let du = ek * c(-8.0 * PI / 3.0);
        let dm = ek * c(-4.0 * PI) / u;
        let dw = -(k0 * e / u) * (vol - e2 * e * c(4.0 * PI / 3.0));
        let t2 = t * t;
        let rad =
            kap * l * p / (t2 * t2) * c(3.0 * LS / (16.0 * PI * ARAD * C * G));
        let excess = rad - q[1];
        let mixed = match heat {
            Heat::Radiative => false,
            Heat::Schwarzschild => excess.v() > 0.0,
            Heat::Ledoux(b) => excess.v() > b * du.v() * q[3].v() / q[4].v(),
        };
        let dt = if mixed {
            let g = u.sqrt() * c(G * self.m13) / e2;
            let hp = p * vol / g;
            let lm = hp * c(self.alpha);
            let leak = t2 * t * vol * vol * c(3.0 * ARAD * C)
                / (q[2] * kap * lm * lm)
                * (c(8.0) * hp * q[3] / (g * q[4])).sqrt();
            q[1] + superadiabatic(excess, leak)
        } else {
            rad
        };
        Slopes {
            du,
            dt,
            dw,
            dm,
            excess,
        }
    }
}

/// `grad - grad_ad` of mixing-length convection for the radiative excess
/// `w` and the radiative leak `a` (Boehm-Vitense's cubic, with
/// `z = y + a`, `y^3 + (8a/9)(y^2 + 2ay - w) = 0`, result `y (y + 2a)`).
fn superadiabatic<N: Num>(w: N, a: N) -> N {
    let (wv, av) = (w.v(), a.v());
    if wv <= 0.0 {
        return N::c(0.0);
    }
    let k = 8.0 * av / 9.0;
    // y <= cbrt(k w) and y (y + 2a) <= w
    let mut y =
        Exact::pow(k * wv, 1.0 / 3.0).min(wv / ((wv + av * av).sqrt() + av));
    let slope = |y: f64| 3.0 * y * y + k * (2.0 * y + 2.0 * av);
    for _ in 0..60 {
        let f = y * y * y + k * (y * y + 2.0 * av * y - wv);
        let s = slope(y);
        if s == 0.0 {
            break;
        }
        let next = (y - f / s).max(0.0);
        let done = (next - y).abs() <= 1.0e-15 * y;
        y = next;
        if done {
            break;
        }
    }
    // one more Newton round with the partials of w and a
    let (yc, kn) = (N::c(y), a * N::c(8.0 / 9.0));
    let two_a = a + a;
    let f = yc * yc * yc + kn * (yc * yc + two_a * yc - w);
    let yn = yc - f / N::c(slope(y).max(1.0e-300));
    yn * (yn + two_a)
}

/// Geometry of one piece over a step: where its points lie, the mass each
/// stands for, and the flow of matter through it as its ends move.
#[derive(Debug, Clone)]
pub struct Flow<N> {
    /// `u` at the points, per stage.
    pub u: [[N; NG]; NS],
    /// Mass of each point (units of the star's mass), per stage.
    pub mass: [[N; NG]; NS],
    /// Net inflow at point `i` from the abundance at point `j`.
    pub own: [[[N; NG]; NG]; NS],
    /// Net inflow at each point from the abundance passing the left end.
    pub left: [[N; NG]; NS],
    /// The same for the right end.
    pub right: [[N; NG]; NS],
    /// Movement of the right end, positive outward.
    pub gain_right: [f64; NS],
}

/// The part of a step's start that [`flow`] needs.
#[derive(Debug, Clone, Copy)]
pub struct Before {
    /// Ends of the piece (in `u`).
    pub ends: [f64; 2],
    /// `u` at the points.
    pub u: [f64; NG],
    /// Mass of each point.
    pub mass: [f64; NG],
    /// Upstream values between the points instead of the polynomial, for
    /// pieces where hydrogen nearly vanishes.
    pub upstream: bool,
}

/// Mass each point of the piece `[a, b]` stands for; the sum is exact.
pub fn shares<N: Num>(r: &Rules, a: N, b: N) -> [N; NG] {
    let u = r.c.map(|c| a + (b - a) * N::c(c));
    split(r, u.map(pow15), pow15(a), pow15(b))
}

fn pow15<N: Num>(v: N) -> N {
    v * v.sqrt()
}

fn dot<N: Num>(w: &[f64; NG], v: &[N; NG]) -> N {
    v[0] * N::c(w[0]) + v[1] * N::c(w[1]) + v[2] * N::c(w[2])
}

fn split<N: Num>(r: &Rules, f: [N; NG], fl: N, fr: N) -> [N; NG] {
    let (jl, jr) = (fl - dot(&r.e0, &f), fr - dot(&r.e1, &f));
    let mut o = f;
    for (i, x) in o.iter_mut().enumerate() {
        *x = dot(&r.dm[i], &f) * N::c(r.b[i]) + jr * N::c(r.e1[i])
            - jl * N::c(r.e0[i]);
    }
    o
}

/// Flow through a piece whose ends lie at `a`, `b` at the stages.
pub fn flow<N: Num>(r: &Rules, a: [N; NS], b: [N; NS], o: &Before) -> Flow<N> {
    let zero = N::c(0.0);
    let u: [[N; NG]; NS] =
        [0, 1].map(|s| r.c.map(|c| a[s] + (b[s] - a[s]) * N::c(c)));
    let mass =
        [0, 1].map(|s| split(r, u[s].map(pow15), pow15(a[s]), pow15(b[s])));
    let rate = |s: usize, v: [N; NS], v0: f64| {
        (v[0] - N::c(v0)) * N::c(RATE[s][0])
            + (v[1] - N::c(v0)) * N::c(RATE[s][1])
    };
    let mut out = Flow {
        u,
        mass,
        own: [[[zero; NG]; NG]; NS],
        left: [[zero; NG]; NS],
        right: [[zero; NG]; NS],
        gain_right: [0.0; NS],
    };
    let (e0, e1) = ends(r, o.upstream);
    for s in 0..NS {
        let gl = rate(s, a.map(pow15), pow15(o.ends[0]));
        let gr = rate(s, b.map(pow15), pow15(o.ends[1]));
        out.gain_right[s] = gr.v();
        let own = &mut out.own[s];
        if o.upstream {
            let mut g = gl;
            for i in 0..NG - 1 {
                g = g + rate(s, [mass[0][i], mass[1][i]], o.mass[i]);
                let j = if g.v() > 0.0 { i + 1 } else { i };
                own[i][j] = own[i][j] + g;
                own[i + 1][j] = own[i + 1][j] - g;
            }
            out.left[s][0] = -gl;
            out.right[s][NG - 1] = gr;
        } else {
            for i in 0..NG {
                for j in 0..NG {
                    let g = rate(
                        s,
                        [pow15(u[0][j]), pow15(u[1][j])],
                        pow15(o.u[j]),
                    );
                    own[i][j] = g * N::c(
                        r.b[i] * r.dm[i][j] - r.e1[i] * r.e1[j]
                            + r.e0[i] * r.e0[j],
                    );
                }
                out.left[s][i] = gl * N::c(-r.e0[i]);
                out.right[s][i] = gr * N::c(r.e1[i]);
            }
        }
        // what leaves carries the piece's own end value
        for i in 0..NG {
            for j in 0..NG {
                if gl.v() >= 0.0 {
                    own[i][j] = own[i][j] + out.left[s][i] * N::c(e0[j]);
                }
                if gr.v() <= 0.0 {
                    own[i][j] = own[i][j] + out.right[s][i] * N::c(e1[j]);
                }
            }
        }
        if gl.v() >= 0.0 {
            out.left[s] = [zero; NG];
        }
        if gr.v() <= 0.0 {
            out.right[s] = [zero; NG];
        }
    }
    out
}

/// Weights that give a piece's abundance at its two ends.
#[must_use]
pub fn ends(r: &Rules, upstream: bool) -> ([f64; NG], [f64; NG]) {
    if upstream {
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    } else {
        (r.e0, r.e1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::Dual;

    #[test]
    fn uniform_matter_stays_uniform_when_the_ends_move() {
        let r = Rules::default();
        for upstream in [false, true] {
            let ends = [0.20, 0.25];
            let o = Before {
                ends,
                u: r.c.map(|c| 0.20 + 0.05 * c),
                mass: shares(&r, 0.20, 0.25),
                upstream,
            };
            let f = flow(&r, [0.202, 0.207], [0.249, 0.246], &o);
            for s in 0..NS {
                for i in 0..NG {
                    let change: f64 = (0..NS)
                        .map(|t| RATE[s][t] * (f.mass[t][i] - o.mass[i]))
                        .sum();
                    let fed = f.own[s][i].iter().sum::<f64>()
                        + f.left[s][i]
                        + f.right[s][i];
                    assert!((change - fed).abs() < 1e-15);
                }
            }
        }
    }

    #[test]
    fn convection_without_leak_is_adiabatic_and_with_full_leak_radiative() {
        assert!(superadiabatic(0.3, 1e-12) < 1e-7);
        assert!((superadiabatic(0.3, 1e6) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn convection_driven_by_composition_alone_is_adiabatic() {
        assert_eq!(superadiabatic(-0.2, 0.1), 0.0);
    }

    #[test]
    fn partials_of_the_convective_excess_match_differences() {
        let (w, a) = (0.31, 0.07);
        let d = superadiabatic(Dual::var(w, 0), Dual::var(a, 1)).d;
        let h = 1e-6;
        let dw = superadiabatic(w + h, a) - superadiabatic(w - h, a);
        let da = superadiabatic(w, a + h) - superadiabatic(w, a - h);
        assert!((d[0] - dw / (2.0 * h)).abs() < 1e-8);
        assert!((d[1] - da / (2.0 * h)).abs() < 1e-8);
    }
}
