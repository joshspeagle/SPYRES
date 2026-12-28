// SPDX-License-Identifier: GPL-3.0-or-later
//! A gas in closed form and small stars made of it, so that the point
//! equations and the driver can be tested without tables.

use crate::march::{March, Outcome, Piece, Settings, Shared, Values};
use crate::physics::{Physics, NX};
use crate::round::{Kind, Site};
use crate::rules::{Rules, NG};
use crate::star::{shares, Body, Heat, ARAD, C, G, LS, MSUN};
use spyres_next_net::provider::ZoneNet;
use spyres_next_num::{Exact, MathPolicy};
use std::f64::consts::PI;

/// Atomic masses.
pub const MASS: [f64; NX] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];
const CHARGE: [f64; NX] = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];
const RGAS: f64 = 8.314_462_618e7;
/// Heat of burning hydrogen to helium (erg/g).
const Q: f64 = 6.4e18;

/// Fully ionised ideal gas with `grad_ad = 1/2`, electron scattering, and
/// hydrogen burning `X (gentle + steep)`: `gentle` grows as `T` above
/// `cold`, `steep` as `rho T^12`.
#[derive(Debug, Clone, Copy)]
pub struct Gas {
    /// `gentle` per `T` (erg/g/s/K).
    pub gentle: f64,
    /// `steep` at `rho = 1`, `T = hot` (erg/g/s).
    pub steep: f64,
    /// `ln` of the temperature below which `gentle` dies out.
    pub ln_cold: f64,
    /// `ln` of the scale of `steep`.
    pub ln_hot: f64,
}

/// `1 / mu`.
fn particles(x: &[f64]) -> f64 {
    (0..NX).map(|i| x[i] * (1.0 + CHARGE[i]) / MASS[i]).sum()
}

pub fn ln_rho(ln_p: f64, ln_t: f64, x: &[f64]) -> f64 {
    ln_p - ln_t - Exact::ln(RGAS * particles(x))
}

/// `ln P, grad_ad, cp, chi_rho, chi_T, ln kappa, e`.
pub fn seven(ln_rho: f64, ln_t: f64, x: &[f64]) -> [f64; 7] {
    let r = RGAS * particles(x);
    let rt = r * Exact::exp(ln_t);
    let kap = 0.2 * (1.0 + x[0]);
    let p = ln_rho + Exact::ln(rt);
    [p, 0.5, 2.0 * r, 1.0, 1.0, Exact::ln(kap), rt]
}

impl Gas {
    #[allow(clippy::unused_self)]
    pub fn gas(&self, ln_rho: f64, ln_t: f64, x: &[f64], out: &mut [f64]) {
        let v = seven(ln_rho, ln_t, x);
        out[..27].fill(0.0);
        out[..3].copy_from_slice(&[v[0], 1.0, 1.0]);
        out[3..6].copy_from_slice(&[v[6], 0.0, v[6]]);
        out[9] = v[1];
        out[12] = v[2];
        out[15] = 1.0;
        out[18] = 1.0;
        out[21] = 2.0;
        out[24] = Exact::exp(v[5]);
    }

    /// Heat per gram of hydrogen, with slopes in `ln rho`, `ln T`.
    fn heat(&self, ln_rho: f64, ln_t: f64) -> [f64; 3] {
        let z = Exact::exp(8.0 * (self.ln_cold - ln_t));
        let a = self.gentle * Exact::exp(ln_t) / (1.0 + z);
        let b = self.steep * Exact::exp(ln_rho + 12.0 * (ln_t - self.ln_hot));
        [a + b, b, a * (1.0 + 8.0 * z / (1.0 + z)) + 12.0 * b]
    }

    pub fn burn(
        &self,
        ln_rho: f64,
        ln_t: f64,
        x: &[f64],
        zn: &mut ZoneNet,
        out: &mut [f64],
    ) {
        let u = self.heat(ln_rho, ln_t);
        out[27..].fill(0.0);
        for (i, u) in u.iter().enumerate() {
            out[27 + i] = u * x[0];
            out[33 + i] = -u * x[0] / Q;
            out[39 + i] = u * x[0] / Q;
        }
        zn.d_eps_dy = vec![0.0; NX];
        zn.d_eps_dy[0] = u[0] * MASS[0];
        zn.jac = vec![0.0; NX * NX];
        zn.jac[0] = -u[0] / Q;
        zn.jac[2] = u[0] / Q * MASS[0] / MASS[2];
    }
}

/// The polytrope `n = 3`: `xi, theta, -xi^2 theta'` outward to the surface.
fn polytrope(n: f64) -> Vec<[f64; 3]> {
    let h = 1.0e-3;
    let d = |x: f64, y: [f64; 2]| {
        let t = y[0].max(0.0);
        [-y[1] / (x * x), x * x * Exact::pow(t, n)]
    };
    let x0: f64 = 1.0e-3;
    let mut y = [1.0 - x0 * x0 / 6.0, x0 * x0 * x0 / 3.0];
    let mut x = x0;
    let mut o = vec![[0.0, 1.0, 0.0]];
    while y[0] > 1.0e-4 {
        o.push([x, y[0], y[1]]);
        let on = |k: [f64; 2], s: f64| [y[0] + s * k[0], y[1] + s * k[1]];
        let a = d(x, y);
        let b = d(x + 0.5 * h, on(a, 0.5 * h));
        let c = d(x + 0.5 * h, on(b, 0.5 * h));
        let e = d(x + h, on(c, h));
        for v in 0..2 {
            y[v] += h / 6.0 * (a[v] + 2.0 * b[v] + 2.0 * c[v] + e[v]);
        }
        x += h;
    }
    o
}

/// Pieces, shared numbers and `u` of the junction.
type Start = (Vec<Piece>, Shared, f64);

const STAR: f64 = 2.0 * MSUN;
const MIX: [f64; NX] = [0.7, 0.0, 0.28, 0.005, 0.0, 0.015, 0.0, 0.0];

/// A uniform star close to rest with central temperature `tc`: gas whose
/// burning carries its luminosity, a share `steep` of the heat at the centre
/// coming from the steep law; pieces from the polytrope `n = 3`.
fn young(tc: f64, steep: f64, layers: usize) -> (Gas, Body, Start) {
    const OUTER: usize = 8;
    let table = polytrope(3.0);
    let end = table[table.len() - 1];
    let (xi1, m1) = (end[0], end[2]);
    let body = Body::new(STAR, 2.0);
    let r = RGAS * particles(&MIX);
    // T_c = G M / (4 R r) * xi1 / m1 for n = 3
    let radius = G * STAR / (4.0 * r * tc) * xi1 / m1;
    let a = radius / xi1;
    let rho = STAR / (4.0 * PI * a * a * a * m1);
    let pc = rho * r * tc;
    let kap = 0.2 * (1.0 + MIX[0]);
    // the constant luminosity per gram of Eddington's model
    let lm = 0.25 * 16.0 * PI * ARAD * C * G * (tc * tc) * (tc * tc)
        / (3.0 * kap * pc);
    let mut gas = Gas {
        gentle: 1.0,
        steep: 0.0,
        ln_cold: Exact::ln(0.3 * tc),
        ln_hot: Exact::ln(tc),
    };
    // both parts give their share of `lm` at the wanted ratio at the centre
    let mut sum = [0.0; 2];
    for w in table.windows(2) {
        let (t, dm) =
            (f64::midpoint(w[0][1], w[1][1]), (w[1][2] - w[0][2]) / m1);
        let ln_t = Exact::ln(t * tc);
        sum[0] += gas.heat(0.0, ln_t)[0] * dm;
        sum[1] += Exact::pow(t, 15.0) * dm;
    }
    let g0 = gas.heat(0.0, Exact::ln(tc))[0];
    let k = steep / (1.0 - steep);
    gas.gentle = lm / MIX[0] / (sum[0] + k * g0 * sum[1]);
    gas.steep = k * g0 * gas.gentle / rho;
    let us: Vec<f64> = table
        .iter()
        .map(|v| Exact::pow(v[2] / m1, 2.0 / 3.0))
        .collect();
    let at = |u: f64, c: usize| {
        let i = us.partition_point(|v| *v <= u).clamp(1, us.len() - 1);
        let f = (u - us[i - 1]) / (us[i] - us[i - 1]);
        table[i - 1][c] + f * (table[i][c] - table[i - 1][c])
    };
    let place = |u: f64| -> [f64; 4] {
        let th = at(u, 1);
        let w = if u < 1.0e-3 {
            Exact::ln(3.0 / (4.0 * PI * rho)) / 3.0
        } else {
            Exact::ln(a * at(u, 0) / (u.sqrt() * body.m13()))
        };
        [
            Exact::ln(pc) + 4.0 * Exact::ln(th),
            Exact::ln(tc * th),
            w,
            lm / LS,
        ]
    };
    let junction = Exact::pow(0.95, 2.0 / 3.0);
    let c = Rules::default().c;
    let num = |n: usize| f64::from(u32::try_from(n).unwrap_or(0));
    let mut pieces = Vec::new();
    let mut add = |kind, span: [f64; 2], f: &dyn Fn(f64) -> [f64; 4]| {
        let on = |t: f64| f(span[0] + t * (span[1] - span[0]));
        let now = Values {
            ends: [on(0.0), on(1.0)],
            sites: std::array::from_fn::<_, NG, _>(|i| Site {
                y: on(c[i]),
                x: MIX,
            }),
        };
        pieces.push(Piece {
            kind,
            span,
            pinned: false,
            now,
            rate: Values::default(),
        });
    };
    for k in 0..layers {
        let e = |k: usize| junction * num(k) / num(layers);
        add(Kind::Layered, [e(k), e(k + 1)], &place);
    }
    // near the surface u = 1 and T^4 goes as P
    let p0 = place(junction)[0];
    let ps = Exact::ln(2.0 / 3.0 * G * STAR / (radius * radius * kap));
    let outer = |f: f64| {
        let p = p0 + f * (ps - p0);
        let th = Exact::exp(0.25 * (p - Exact::ln(pc)));
        let i = table.partition_point(|v| v[1] > th).min(table.len() - 1);
        let u = us[i];
        let w = Exact::ln(a * table[i][0] / (u.sqrt() * body.m13()));
        [u, Exact::ln(tc * th), w, lm / LS]
    };
    for k in 0..OUTER {
        let e = |k: usize| num(k) / num(OUTER);
        add(Kind::Outer, [e(k), e(k + 1)], &outer);
    }
    let shared = Shared {
        surface: ps,
        base: junction,
        env: MIX,
        edge: 0.0,
        core: [0.0; NX],
    };
    (gas, body, (pieces, shared, junction))
}

fn begin(phys: &Physics, body: Body, star: Start) -> March<'_> {
    let (pieces, shared, junction) = star;
    let set = Settings::default();
    let mut m =
        March::new(phys, body, set, 0.0, 0.0, pieces, shared, junction, 8)
            .expect("a start in closed form");
    m.settle().expect("a star at rest");
    m
}

/// Runge-Kutta steps of the point equations in `ln P` from `y`, which holds
/// `ln T, u, w`, for a gas of `ln rho(ln P)` and the other inputs `q`.
fn integrate(
    body: &Body,
    heat: Heat,
    q: impl Fn(f64, f64) -> [f64; 6],
    l: f64,
    from: (f64, [f64; 3]),
    to: f64,
    n: u32,
) -> [f64; 3] {
    let (mut p, mut y) = from;
    let h = (to - p) / f64::from(n);
    let d = |p: f64, y: [f64; 3]| {
        let g = body.slopes(&q(p, y[0]), [p, y[0], y[1], y[2], l], heat);
        [g.dt, g.du, g.dw]
    };
    for _ in 0..n {
        let on = |k: [f64; 3], s: f64| std::array::from_fn(|v| y[v] + s * k[v]);
        let a = d(p, y);
        let b = d(p + 0.5 * h, on(a, 0.5 * h));
        let c = d(p + 0.5 * h, on(b, 0.5 * h));
        let e = d(p + h, on(c, h));
        for v in 0..3 {
            y[v] += h / 6.0 * (a[v] + 2.0 * b[v] + 2.0 * c[v] + e[v]);
        }
        p += h;
    }
    y
}

/// `P = K rho^2`: `rho` goes as `sin x / x`, the mass as `sin x - x cos x`.
#[test]
fn point_equations_follow_the_closed_form_polytrope() {
    let body = Body::new(STAR, 2.0);
    let (pi, rs) = (PI, 1.0e11_f64);
    let a = rs / pi;
    let rho_c = STAR / (4.0 * pi * a * a * a * pi);
    let p_c = 2.0 * pi * G * a * a * rho_c * rho_c;
    // at 30 and 150 degrees the sine is 1/2 and the cosine +-sqrt(3)/2
    let at = |x: f64, cos: f64| {
        let sin = 0.5;
        let m = (sin - x * cos) / pi;
        let u = Exact::pow(m, 2.0 / 3.0);
        let w = Exact::ln(a * x) - Exact::ln(m * STAR) / 3.0;
        (Exact::ln(p_c) + 2.0 * Exact::ln(sin / x), [0.0, u, w])
    };
    let q = |p: f64, _: f64| {
        let r = Exact::ln(rho_c) + 0.5 * (p - Exact::ln(p_c));
        [r, 0.5, 1.0, 1.0, 1.0, 0.0]
    };
    let ((p0, y0), (p1, y1)) = (
        at(pi / 6.0, 0.75_f64.sqrt()),
        at(5.0 * pi / 6.0, -0.75_f64.sqrt()),
    );
    let y = integrate(&body, Heat::Radiative, q, 0.0, (p0, y0), p1, 4000);
    assert!((y[1] / y1[1] - 1.0).abs() < 1.0e-10, "u {} {}", y[1], y1[1]);
    assert!((y[2] - y1[2]).abs() < 1.0e-10, "w {} {}", y[2], y1[2]);
}

/// Constant opacity and light: `T^4 - T0^4 = 3 kappa l (P - P0) /
/// (4 pi a c G)`.
#[test]
fn a_radiative_layer_of_constant_opacity_follows_its_closed_form() {
    let body = Body::new(STAR, 2.0);
    let (kap, l, t0) = (0.34, 20.0, 1.0e6_f64);
    let (p0, p1) = (1.0e12_f64, 1.0e15_f64);
    // a layer this thin in mass has no other gradient
    let q = |_: f64, _: f64| [0.0, 0.4, 1.0, 1.0, 1.0, Exact::ln(kap)];
    let y0 = [Exact::ln(t0), 1.0, Exact::ln(1.0e-1)];
    let (a, b) = (Exact::ln(p0), Exact::ln(p1));
    let y = integrate(&body, Heat::Radiative, q, l, (a, y0), b, 4000);
    let k = 3.0 * kap * l * LS / (4.0 * PI * ARAD * C * G);
    let t4 = (t0 * t0) * (t0 * t0) + k * (p1 - p0);
    assert!((4.0 * y[0] - Exact::ln(t4)).abs() < 1.0e-10);
}

/// Sum over the star of `f(point, u) dm`, as a share of its mass.
fn over(m: &March, f: impl Fn(&Site, f64, Kind) -> f64) -> f64 {
    let r = Rules::default();
    let part = |u: f64| u * u.sqrt();
    let w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
    let mut o = 0.0;
    for p in &m.pieces {
        let e = if p.kind == Kind::Core {
            m.shared.edge
        } else {
            1.0
        };
        for i in 0..NG {
            let s = &p.now.sites[i];
            let (u, dm) = if p.kind == Kind::Outer {
                // outer pieces lie on ln P; their mass is what u spans
                let (a, b) = (p.now.ends[0][0], p.now.ends[1][0]);
                (s.y[0], w[i] * (part(b) - part(a)))
            } else {
                let [a, b] = p.span.map(|v| v * e);
                (a + (b - a) * r.c[i], shares(&r, a, b)[i])
            };
            o += dm * f(s, u, p.kind);
        }
    }
    o
}

/// Rest means `3 int P/rho dm = int G m / r dm + 4 pi R^3 P_s`, whatever the
/// gas; and the star shines what it burns.
/// Returns by how much each statement fails, as a share.
fn balance(layers: usize) -> [f64; 2] {
    let (gas, body, star) = young(2.0e7, 0.2, layers);
    let phys = Physics::toy(gas);
    let m = begin(&phys, body, star);
    let heat = RGAS * particles(&MIX);
    let inner = |k: Kind| k != Kind::Outer;
    let thermal = over(&m, |s, _, k| {
        if inner(k) {
            3.0 * heat * Exact::exp(s.y[1])
        } else {
            0.0
        }
    });
    let bound = over(&m, |s, u, k| {
        if inner(k) {
            G * body.m13() * body.m13() * u * Exact::exp(-s.y[2])
        } else {
            0.0
        }
    });
    // the theorem for the sphere inside the junction
    let end = m.pieces.iter().rfind(|p| inner(p.kind));
    let y = end.expect("inner pieces").now.ends[1];
    let r = Exact::exp(y[2]) * body.m13() * Exact::pow(0.95, 1.0 / 3.0);
    let push = 4.0 * PI * r * r * r * Exact::exp(y[0]) / STAR;
    let rest = (thermal - bound - push) / bound;
    let made = over(&m, |s, _, k| {
        if inner(k) {
            let lr = ln_rho(s.y[0], s.y[1], &s.x);
            // four nuclei and four electrons become one and two: at fixed
            // P and T that frees the enthalpy 2 R T of 5/4 mol per gram
            let fewer = 2.0 * 1.25 * RGAS * Exact::exp(s.y[1]) / Q;
            gas.heat(lr, s.y[1])[0] * s.x[0] * (1.0 + fewer) / LS
        } else {
            0.0
        }
    });
    [rest, made / (0.95 * y[3]) - 1.0]
}

#[test]
fn a_star_at_rest_obeys_the_virial_theorem_and_shines_what_it_burns() {
    let (few, many) = (balance(24), balance(48));
    for (a, b) in few.iter().zip(many) {
        assert!(a.abs() < 1.0e-6 && b.abs() < 0.3 * a.abs(), "{a:e} {b:e}");
    }
}

/// Everything a mixed core does, in a star that starts without one: the
/// steep part of the burning grows as the centre warms.
#[test]
fn a_core_is_born_turns_and_dies_where_the_state_says_so() {
    let (gas, body, star) = young(2.0e7, 0.2, 24);
    let phys = Physics::toy(gas);
    let mut m = begin(&phys, body, star);
    let h0 = m.total(0);
    // radiative less adiabatic gradient at the centre and the core's edge
    let excess = |y: [f64; 4], x: &[f64; NX]| {
        let k = 0.2 * (1.0 + x[0]);
        let t2 = Exact::exp(2.0 * y[1]);
        3.0 * k * y[3] * LS * Exact::exp(y[0])
            / (16.0 * PI * ARAD * C * G * t2 * t2)
            - 0.5
    };
    let (mut born, mut turned, mut dead) = (None, None, None);
    let mut most = 0.0_f64;
    for _ in 0..80 {
        let was = m.cores();
        let told = m.advance().expect("the tables cover the star");
        let core = m.shared.edge * m.shared.edge.sqrt();
        let first = m.pieces[0].now;
        let x = first.sites[0].x[0];
        match told {
            Outcome::Again("core edge moves in: strip added") => {
                turned = turned.or(Some(x));
            }
            Outcome::Kept(_) => {
                let here = excess(first.ends[0], &first.sites[0].x);
                if was == 0 && m.cores() == 0 && born.is_none() {
                    // a core too small to be followed is left out, but the
                    // first piece is never unstable to its end
                    let end = excess(first.ends[1], &first.sites[2].x);
                    assert!(end < 0.0, "unstable by {end} without a core");
                }
                if was == 0 && m.cores() > 0 {
                    assert!(born.is_none(), "a second core");
                    assert!(here > 0.0, "a core in a stable centre");
                    born = Some(x);
                }
                if was > 0 && m.cores() > 0 {
                    let y = m.pieces[was].now.ends[0];
                    let off = excess(y, &m.shared.core);
                    assert!(off.abs() < 1.0e-6, "edge off by {off}");
                }
                if was > 0 && m.cores() == 0 {
                    dead = Some(x);
                }
                most = most.max(core);
                let lost = (m.total(0) - h0) / m.tally.burnt - 1.0;
                assert!(lost.abs() < 1.0e-9, "hydrogen off by {lost:e}");
            }
            _ => {}
        }
        if x < 1.0e-4 {
            break;
        }
    }
    let (b, t, d) = (
        born.expect("no core was born"),
        turned.expect("the core never turned"),
        dead.expect("the core never died"),
    );
    assert!(0.7 > b && b >= t && t > d && d > 0.0, "{b} {t} {d}");
    assert!(m.pieces[0].now.sites[0].x[0] < 1.0e-4);
    assert!(most > 0.01, "largest core {most}");
}
