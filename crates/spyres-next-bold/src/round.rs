// SPDX-License-Identifier: GPL-3.0-or-later
//! One Newton round on the whole star over a step, all stages together.
//!
//! The star is a chain of pieces, each with three Gauss points. Inside a
//! piece the species are eliminated first, then the structure; only the
//! values at the knots are left. The knots are then eliminated outward,
//! bordered by the few numbers the whole star shares: the surface pressure,
//! the pressure where the outer coordinate takes over, the base of the
//! mixed envelope and the envelope's composition. A mixed core has an edge
//! and a composition of its own; the core's pieces carry them outward, and
//! they are eliminated with the core's outer knot.
//!
//! Orders of unknowns, with `s` the stage, `i` the point and `a` the place
//! in [`ACTIVE`]: structure `12 s + 4 i + v`, species `15 s + 5 i + a`,
//! knots `4 s + v` then passing abundances `8 + 5 s + a`, border `uf` (2),
//! envelope abundances `2 + 5 s + a`, surface pressure (2), junction
//! pressure (2), then the core's edge (2) and abundances `2 + 5 s + a`.
//! Inside the core the slots of the passing abundances hold the burning
//! summed from the centre.

use crate::dense::Elim;
use crate::num::{Dual, Num, ND};
use crate::physics::{Physics, Point, Scratch, ACTIVE, NX, PASSIVE};
use crate::rules::{Rules, NG, NS, RATE};
use crate::star::{ends, flow, Before, Body, Flow, Heat, C, G, LS, SIG};
use spyres_next_num::{Exact, MathPolicy};
use std::f64::consts::PI;

mod solve;

const NA: usize = ACTIVE.len();
const NSTR: usize = NS * NG * 4;
const NSP: usize = NS * NG * NA;
const NY: usize = NS * 4;
const NPASS: usize = NS * NA;
const NB: usize = 16;
/// Places in a row: left knot, right knot, border, core.
const ROW: usize = 64;
const R_Y: usize = 18;
const R_P: usize = 26;
const B_UF: usize = 36;
const B_X: usize = 38;
const B_XS: usize = 48;
const B_XC: usize = 50;
const C_UF: usize = 52;
const C_X: usize = 54;
/// Optical depth of the surface point.
const TAU: f64 = 2.0 / 3.0;

/// What a piece is made of and how it is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// Part of the mixed core, with ends as fractions of its edge;
    /// coordinate `u`.
    Core,
    /// Its own composition; coordinate `u`.
    Layered,
    /// Part of the mixed envelope between its base and the junction, with
    /// ends as fractions of that range; coordinate `u`.
    Mixed,
    /// Uniform matter outside the junction, with ends as fractions of the
    /// range of `ln P`; coordinate `ln P`.
    Outer,
}

/// Fields at one point: `y` is `ln P` (`u` in outer pieces), `ln T`, `w`,
/// `l`; `x` the abundances, used in layered pieces only.
#[derive(Debug, Clone, Copy, Default)]
pub struct Site {
    /// Structure.
    pub y: [f64; 4],
    /// Mass fractions.
    pub x: [f64; NX],
}

/// The unknowns of a step at its stages.
#[derive(Debug, Clone)]
pub struct Fields {
    /// Structure at the knots, per stage. The knot at the junction holds
    /// `ln P`; every knot outside it holds `u`.
    pub knots: Vec<[[f64; 4]; NS]>,
    /// Points of each piece, per stage.
    pub sites: Vec<[[Site; NG]; NS]>,
    /// `ln P` at the surface.
    pub surface: [f64; NS],
    /// `u` at the base of the mixed envelope.
    pub base: [f64; NS],
    /// Abundances of the envelope.
    pub env: [[f64; NX]; NS],
    /// `u` at the edge of the mixed core.
    pub edge: [f64; NS],
    /// Abundances of the core.
    pub core: [[f64; NX]; NS],
}

/// The star at the start of a step and where its pieces go during it.
#[derive(Debug, Clone)]
pub struct Step {
    /// Length (s).
    pub h: f64,
    /// Length in the heat equation; infinite for a star at rest.
    pub h_heat: f64,
    /// Kind of each piece: core, layered, mixed, outer.
    pub kind: Vec<Kind>,
    /// Ends of each piece at the start, as `u` or as the kind's fraction.
    pub ends0: Vec<[f64; 2]>,
    /// The same at the stages.
    pub ends: Vec<[[f64; 2]; NS]>,
    /// Pieces that use plain upstream flow.
    pub upstream: Vec<bool>,
    /// Coordinate-free start fields at the points: `ln P`, `ln T`, `u`.
    pub start: Vec<[[f64; 3]; NG]>,
    /// Abundances at the points at the start.
    pub start_x: Vec<[[f64; NX]; NG]>,
    /// Base of the envelope at the start.
    pub base0: f64,
    /// Envelope abundances at the start.
    pub env0: [f64; NX],
    /// Edge of the core at the start.
    pub edge0: f64,
    /// Core abundances at the start.
    pub core0: [f64; NX],
    /// `u` of the junction.
    pub junction: f64,
    /// Whether the last layered piece is a strip left by a base moving out,
    /// which may thin by at most four fifths in one round.
    pub strip: bool,
    /// The same for the first layered piece and an edge moving in.
    pub core_strip: bool,
}

/// Physics at every point of the star, kept from round to round.
#[derive(Debug, Clone)]
pub struct Tables {
    /// Per piece, stage and point.
    pub sites: Vec<[[Point; NG]; NS]>,
    /// Centre, base, surface, core edge, per stage.
    pub special: [[Point; 4]; NS],
}

/// Largest changes of a round: `ln T`, `w`, `l` over its largest value,
/// `ln P`, abundance, surface `ln P`, base or core edge.
pub type Changes = [f64; 7];

/// Everything the step's solve keeps between rounds.
#[derive(Debug)]
pub struct Solver<'a> {
    phys: &'a Physics,
    body: Body,
    rules: Rules,
    step: &'a Step,
    n_core: usize,
    n_lag: usize,
    n_in: usize,
    before: Vec<Before>,
    mass0: Vec<[f64; NG]>,
    fixed: Vec<Option<Flow<f64>>>,
    /// Physics at the points.
    pub tables: Tables,
    /// Calls and buffers.
    pub scratch: Scratch,
    factors: Option<Factors>,
    /// Whether the next round reads new composition slopes. They enter the
    /// residual through the energy of mixing, so the last rounds need them
    /// fresh.
    pub renew_slopes: bool,
    /// Time spent so far (s): tables, matrix and its elimination, residual
    /// with correction and update.
    pub seconds: [f64; 3],
}

/// Slopes of a piece's species residual in its ends, see `end_slopes`.
type EndSlopes = [[[[f64; 4]; NX]; NG]; NS];
/// Species residual of a piece, `[stage][point][species]`.
type SpeciesMisfit = [[[f64; NX]; NG]; NS];

#[derive(Debug)]
struct Factors {
    pieces: Vec<PieceFactor>,
    centre: Vec<[f64; NSTR + NSP]>,
    last: Elim,
}

/// Elimination of one piece. Columns `cols` are places in the row
/// `[left knot 18 | right knot 18 | border 16 | core 12]`.
#[derive(Debug, Default)]
struct PieceFactor {
    cols: Vec<usize>,
    species: Option<SpeciesFactor>,
    structure: Elim,
    /// `-d structure / d cols`, `NSTR x cols`.
    zs: Vec<f64>,
    /// Stages in which matter passes the right knot from the piece outside.
    from_right: [bool; NS],
    /// Elimination of the columns `out`; the columns `stay` follow them.
    knot: Elim,
    out: Vec<usize>,
    stay: Vec<usize>,
}

#[derive(Debug)]
struct SpeciesFactor {
    lu: Elim,
    /// `-dx/d(ln P, ln T)` at the six points, `NSP x 12`.
    kp: Vec<f64>,
    /// `-dx/d cols` with the structure eliminated, `NSP x cols`.
    zx: Vec<f64>,
    /// Slopes of the structure rows in the species of the same point.
    slope: [[[[f64; NA]; 4]; NG]; NS],
}

/// Matrix parts of one point.
struct SiteSlopes {
    f: [Dual; 4],
    fx: [[f64; NA]; 4],
    /// Heat equation in the rates of `ln P`, `ln T`, `u`.
    dot: [f64; 3],
    /// The same in the rates of the envelope's active abundances.
    dot_x: [f64; NA],
    /// Contraction heat over [`LS`] and its slopes, for the centre row.
    eg: Dual,
    eg_x: [f64; NA],
    eg_dot: [f64; 3],
    eg_dot_x: [f64; NA],
}

const fn ist(s: usize, i: usize, v: usize) -> usize {
    12 * s + 4 * i + v
}
const fn isp(s: usize, i: usize, a: usize) -> usize {
    15 * s + 5 * i + a
}
/// Place of the point variables (`ln P, ln T, u, w, l`) in `Site::y`.
const INNER: [usize; 4] = [0, 1, 3, 4];
const OUTER: [usize; 4] = [2, 1, 3, 4];

/// Species direction (hydrogen or metal) of an active species.
const fn direction(a: usize) -> Option<usize> {
    match a {
        0 => Some(0),
        1 => None,
        _ => Some(1),
    }
}

/// A piece's geometry at the stages.
struct Place {
    /// Coordinate at the points.
    z: [[f64; NG]; NS],
    /// Length.
    d: [f64; NS],
    /// Sensitivity of the coordinate and the length to two border numbers.
    dz: [[f64; NG]; 2],
    dd: [f64; 2],
    border: [Option<usize>; 2],
}

impl<'a> Solver<'a> {
    /// Prepares a step from its predicted fields. `tables` may carry
    /// densities and composition slopes from the last step.
    ///
    /// # Errors
    /// When a table does not cover a starting point.
    pub fn new(
        phys: &'a Physics,
        body: Body,
        step: &'a Step,
        tables: Tables,
    ) -> Result<Self, String> {
        let rules = Rules::default();
        let count = |k: Kind| step.kind.iter().filter(|x| **x == k).count();
        let n_core = count(Kind::Core);
        let n_lag = n_core + count(Kind::Layered);
        let n_in = n_lag + count(Kind::Mixed);
        let mixed = n_in > n_lag;
        let mut before = Vec::with_capacity(n_lag);
        let mut mass0 = Vec::with_capacity(n_lag);
        let mut fixed = Vec::with_capacity(n_lag);
        for k in 0..n_lag {
            let first = k == n_core && n_core > 0;
            let e = step.ends0[k];
            let mass = crate::star::shares(&rules, e[0], e[1]);
            let o = Before {
                ends: e,
                u: step.start[k].map(|p| p[2]),
                mass,
                upstream: step.upstream[k],
            };
            fixed.push(if k < n_core || first || (mixed && k + 1 == n_lag) {
                None
            } else {
                let e = step.ends[k];
                Some(flow(&rules, [e[0][0], e[1][0]], [e[0][1], e[1][1]], &o))
            });
            before.push(o);
            mass0.push(mass);
        }
        Ok(Self {
            phys,
            body,
            rules,
            step,
            n_core,
            n_lag,
            n_in,
            before,
            mass0,
            fixed,
            tables,
            scratch: phys.scratch()?,
            factors: None,
            renew_slopes: true,
            seconds: [0.0; 3],
        })
    }

    fn mixed(&self) -> bool {
        self.n_in > self.n_lag
    }

    fn has_core(&self) -> bool {
        self.n_core > 0
    }

    /// Whether the left end of piece `k` is the core's edge.
    fn at_edge(&self, k: usize) -> bool {
        self.has_core() && k == self.n_core
    }

    /// Whether the right end of piece `k` is the envelope's base.
    fn at_base(&self, k: usize) -> bool {
        self.mixed() && k + 1 == self.n_lag
    }

    /// Abundances of a uniform piece.
    fn uniform<'f>(&self, k: usize, s: usize, f: &'f Fields) -> &'f [f64; NX] {
        if self.step.kind[k] == Kind::Core {
            &f.core[s]
        } else {
            &f.env[s]
        }
    }

    fn place(&self, k: usize, f: &Fields) -> Place {
        let mut p = Place {
            z: [[0.0; NG]; NS],
            d: [0.0; NS],
            dz: [[0.0; NG]; 2],
            dd: [0.0; 2],
            border: [None; 2],
        };
        let c = self.rules.c;
        for s in 0..NS {
            let [lo, hi] = self.step.ends[k][s];
            let (a, b) = match self.step.kind[k] {
                Kind::Core => (lo * f.edge[s], hi * f.edge[s]),
                Kind::Layered => (
                    if self.at_edge(k) { f.edge[s] } else { lo },
                    if self.at_base(k) { f.base[s] } else { hi },
                ),
                Kind::Mixed => {
                    let w = self.step.junction - f.base[s];
                    (f.base[s] + lo * w, f.base[s] + hi * w)
                }
                Kind::Outer => {
                    let xc = f.knots[self.n_in][s][0];
                    let w = f.surface[s] - xc;
                    (xc + lo * w, xc + hi * w)
                }
            };
            p.d[s] = b - a;
            p.z[s] = c.map(|c| a + (b - a) * c);
        }
        // the fractions of mixed and outer pieces do not change in a step
        let [lo, hi] = self.step.ends[k][0];
        match self.step.kind[k] {
            Kind::Core => {
                p.border[0] = Some(C_UF);
                p.dz[0] = c.map(|c| lo + (hi - lo) * c);
                p.dd[0] = hi - lo;
            }
            Kind::Layered => {
                if self.at_base(k) {
                    p.border[0] = Some(B_UF);
                    p.dz[0] = c;
                    p.dd[0] = 1.0;
                }
                if self.at_edge(k) {
                    p.border[1] = Some(C_UF);
                    p.dz[1] = c.map(|c| 1.0 - c);
                    p.dd[1] = -1.0;
                }
            }
            Kind::Mixed => {
                p.border[0] = Some(B_UF);
                p.dz[0] = c.map(|c| 1.0 - lo - (hi - lo) * c);
                p.dd[0] = lo - hi;
            }
            Kind::Outer => {
                p.border = [Some(B_XS), Some(B_XC)];
                p.dz[0] = c.map(|c| lo + (hi - lo) * c);
                p.dz[1] = p.dz[0].map(|z| 1.0 - z);
                p.dd = [hi - lo, lo - hi];
            }
        }
        p
    }

    /// Reads the tables at the present fields.
    ///
    /// # Errors
    /// When a table does not cover a point.
    pub fn read(&mut self, f: &Fields, slopes: bool) -> Result<(), String> {
        for k in 0..self.step.kind.len() {
            let kind = self.step.kind[k];
            let pl = self.place(k, f);
            for s in 0..NS {
                for i in 0..NG {
                    let site = &f.sites[k][s][i];
                    let (p, x) = match kind {
                        Kind::Layered => (site.y[0], &site.x),
                        Kind::Outer => (pl.z[s][i], &f.env[s]),
                        _ => (site.y[0], self.uniform(k, s, f)),
                    };
                    self.phys.point(
                        p,
                        site.y[1],
                        x,
                        slopes,
                        &mut self.scratch,
                        &mut self.tables.sites[k][s][i],
                    )?;
                }
            }
        }
        for s in 0..NS {
            let mut xc = [0.0; NX];
            for (v, x) in xc.iter_mut().enumerate() {
                *x = (0..NG)
                    .map(|i| self.rules.e0[i] * f.sites[0][s][i].x[v])
                    .sum();
            }
            if self.has_core() {
                xc = f.core[s];
            }
            let ye = f.knots[self.n_core][s];
            let y0 = f.knots[0][s];
            let yb = f.knots[self.n_lag][s];
            let t = f.knots[f.knots.len() - 1][s][1];
            for (j, (p, t, x)) in [
                (y0[0], y0[1], &xc),
                (yb[0], yb[1], &f.env[s]),
                (f.surface[s], t, &f.env[s]),
                (ye[0], ye[1], &f.core[s]),
            ]
            .into_iter()
            .enumerate()
            {
                if (j == 1 && !self.mixed()) || (j == 3 && !self.has_core()) {
                    continue;
                }
                self.phys.point(
                    p,
                    t,
                    x,
                    slopes,
                    &mut self.scratch,
                    &mut self.tables.special[s][j],
                )?;
            }
        }
        Ok(())
    }

    /// The right sides of the four structure equations at a point, per unit
    /// of the piece's coordinate, and the contraction heat over [`LS`].
    #[allow(clippy::too_many_arguments)]
    fn site<N: Num>(
        &self,
        k: usize,
        q: &[N; 7],
        eps: N,
        y: [N; 5],
        rate: [f64; 3],
        mix: N,
        heat: Heat,
    ) -> ([N; 4], N, [N; 3]) {
        let g = self.body.slopes(&q[..6], y, heat);
        let sl = -(N::c(rate[2]) / g.du);
        let ct = q[2] * y[1].exp() * N::c(1.0 / LS);
        let eg = -(ct
            * (N::c(rate[1]) + sl * g.dt - q[1] * (N::c(rate[0]) + sl)))
            - mix;
        let l = eps * N::c(1.0 / LS) + eg - y[4];
        let e_u = ct * (g.dt - q[1]) / g.du;
        let dots = [ct * q[1], -ct, e_u];
        let f = if self.step.kind[k] == Kind::Outer {
            [g.du, g.dt, g.dw, l * g.dm]
        } else {
            let v = N::c(1.0) / g.du;
            [v, g.dt * v, g.dw * v, l * g.dm * v]
        };
        (f, eg, dots)
    }

    /// Point variables, their time rates and the mode of heat transport.
    fn local(
        &self,
        k: usize,
        s: usize,
        i: usize,
        f: &Fields,
        pl: &Place,
    ) -> ([f64; 5], [f64; 3], Heat) {
        let outer = self.step.kind[k] == Kind::Outer;
        let var = |t: usize| {
            let y = f.sites[k][t][i].y;
            if outer {
                [pl.z[t][i], y[1], y[0]]
            } else {
                [y[0], y[1], pl.z[t][i]]
            }
        };
        let st = self.step.start[k][i];
        let mut rate = [0.0; 3];
        for t in 0..NS {
            let v = var(t);
            for (r, (a, b)) in rate.iter_mut().zip(v.iter().zip(st)) {
                *r += RATE[s][t] * (a - b) / self.step.h_heat;
            }
        }
        let v = var(s);
        let y = f.sites[k][s][i].y;
        let heat = if self.step.kind[k] != Kind::Layered {
            Heat::Schwarzschild
        } else if self.mixed() {
            Heat::Radiative
        } else {
            let q = &self.tables.sites[k][s][i];
            let r = [q.q_h[0], 0.0, 0.0, q.q_z[0], q.q_z[0], q.q_z[0]];
            let mut b = 0.0;
            for j in 0..NG {
                let x = &f.sites[k][s][j].x;
                let m: f64 = r
                    .iter()
                    .chain([&r[3], &r[3]])
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum();
                b += self.rules.dm[i][j] * m;
            }
            Heat::Ledoux(b / pl.d[s])
        };
        ([v[0], v[1], v[2], y[2], y[3]], rate, heat)
    }

    /// Energy released by composition change, over [`LS`]: value, slopes in
    /// `ln P, ln T` and in the active species.
    fn mixing(
        &self,
        k: usize,
        s: usize,
        i: usize,
        f: &Fields,
        ln_p: f64,
    ) -> (f64, [f64; 2], [f64; NA], [f64; NX]) {
        let pt = &self.tables.sites[k][s][i];
        let e = match self.step.kind[k] {
            Kind::Outer => [0.0; NX],
            _ => pt.mixing_energy(Exact::exp(ln_p - pt.q[0])).map(|v| v / LS),
        };
        let mut v = 0.0;
        let mut pt_ = [0.0; 2];
        let mut xs = [0.0; NA];
        match self.step.kind[k] {
            Kind::Layered => {
                for (n, e) in e.iter().enumerate() {
                    v += e * pt.rate[n];
                    for (o, r) in pt_.iter_mut().zip(pt.rate_pt[n]) {
                        *o += e * r;
                    }
                    for (o, r) in xs.iter_mut().zip(pt.rate_x[n]) {
                        *o += e * r;
                    }
                }
            }
            Kind::Core | Kind::Mixed => {
                let x0 = if self.step.kind[k] == Kind::Core {
                    &self.step.core0
                } else {
                    &self.step.env0
                };
                for (n, e) in e.iter().enumerate() {
                    for t in 0..NS {
                        let x = self.uniform(k, t, f)[n];
                        v += e * RATE[s][t] * (x - x0[n]) / self.step.h_heat;
                    }
                }
            }
            Kind::Outer => {}
        }
        (v, pt_, xs, e)
    }

    fn site_value(
        &self,
        k: usize,
        s: usize,
        i: usize,
        f: &Fields,
        pl: &Place,
    ) -> ([f64; 4], f64) {
        let pt = &self.tables.sites[k][s][i];
        let (y, rate, heat) = self.local(k, s, i, f, pl);
        let (mix, _, _, _) = self.mixing(k, s, i, f, y[0]);
        let (v, eg, _) = self.site(k, &pt.q, pt.eps, y, rate, mix, heat);
        (v, eg)
    }

    fn site_slopes(
        &self,
        k: usize,
        s: usize,
        i: usize,
        f: &Fields,
        pl: &Place,
    ) -> SiteSlopes {
        let pt = &self.tables.sites[k][s][i];
        let (y, rate, heat) = self.local(k, s, i, f, pl);
        let (mix, mix_pt, mix_x, e) = self.mixing(k, s, i, f, y[0]);
        let mut q = [Dual::c(0.0); 7];
        for (j, q) in q.iter_mut().enumerate() {
            q.v = pt.q[j];
            q.d = [pt.q_p[j], pt.q_t[j], 0.0, 0.0, 0.0, pt.q_h[j], pt.q_z[j]];
        }
        let two = |v: f64, d: [f64; 2]| {
            let mut o = Dual::c(v);
            o.d[..2].copy_from_slice(&d);
            o
        };
        let yd = [0, 1, 2, 3, 4].map(|j| Dual::var(y[j], j));
        let (v, eg, dots) = self.site(
            k,
            &q,
            two(pt.eps, pt.eps_pt),
            yd,
            rate,
            two(mix, mix_pt),
            heat,
        );
        // the heat equation's factor on heat (per LS)
        let g = self.body.slopes(&pt.q[..6], y, heat);
        let kl = if self.step.kind[k] == Kind::Outer {
            g.dm
        } else {
            g.dm / g.du
        };
        let mut o = SiteSlopes {
            f: v,
            fx: [[0.0; NA]; 4],
            dot: dots.map(|d| d.v * kl),
            dot_x: [0.0; NA],
            eg,
            eg_x: [0.0; NA],
            eg_dot: dots.map(|d| d.v),
            eg_dot_x: [0.0; NA],
        };
        for a in 0..NA {
            if let Some(d) = direction(a) {
                for c in 0..4 {
                    o.fx[c][a] = v[c].d[5 + d];
                }
                o.eg_x[a] = eg.d[5 + d];
            }
            o.eg_x[a] -= mix_x[a];
            o.fx[3][a] += kl * (pt.eps_x[a] / LS - mix_x[a]);
            if matches!(self.step.kind[k], Kind::Core | Kind::Mixed) {
                o.eg_dot_x[a] = -e[ACTIVE[a]];
                o.dot_x[a] = -e[ACTIVE[a]] * kl;
            }
        }
        o
    }

    fn piece_flow(&self, k: usize, f: &Fields) -> Flow<f64> {
        self.fixed[k].clone().unwrap_or_else(|| {
            let (a, b) = self.moving_ends(k, f);
            flow(&self.rules, a, b, &self.before[k])
        })
    }

    /// Ends of layered piece `k` at the stages.
    fn moving_ends(&self, k: usize, f: &Fields) -> ([f64; NS], [f64; NS]) {
        let e = self.step.ends[k];
        (
            if self.at_edge(k) {
                f.edge
            } else {
                [e[0][0], e[1][0]]
            },
            if self.at_base(k) {
                f.base
            } else {
                [e[0][1], e[1][1]]
            },
        )
    }

    /// Abundance passing the left and right end of layered piece `k`.
    fn passing(&self, k: usize, s: usize, f: &Fields) -> [[f64; NX]; 2] {
        let own = |j: usize, right: bool| {
            let w = ends(&self.rules, self.step.upstream[j]);
            let w = if right { w.1 } else { w.0 };
            let mut o = [0.0; NX];
            for (site, w) in f.sites[j][s].iter().zip(w) {
                for (o, x) in o.iter_mut().zip(site.x) {
                    *o += w * x;
                }
            }
            o
        };
        [
            if self.at_edge(k) {
                f.core[s]
            } else if k > 0 {
                own(k - 1, true)
            } else {
                [0.0; NX]
            },
            if k + 1 < self.n_lag {
                own(k + 1, false)
            } else {
                f.env[s]
            },
        ]
    }

    /// Species residual of a layered piece, `[s][i][species]`.
    fn species_residual(
        &self,
        k: usize,
        f: &Fields,
        fl: &Flow<f64>,
    ) -> SpeciesMisfit {
        let mut r = [[[0.0; NX]; NG]; NS];
        for s in 0..NS {
            let [xl, xr] = self.passing(k, s, f);
            for i in 0..NG {
                let m = fl.mass[s][i];
                let rate = &self.tables.sites[k][s][i].rate;
                for v in 0..NX {
                    let mut a = -fl.left[s][i] * xl[v] - fl.right[s][i] * xr[v];
                    let was = self.mass0[k][i] * self.step.start_x[k][i][v];
                    for t in 0..NS {
                        a += RATE[s][t]
                            * (fl.mass[t][i] * f.sites[k][t][i].x[v] - was);
                    }
                    for j in 0..NG {
                        a -= fl.own[s][i][j] * f.sites[k][s][j].x[v];
                    }
                    r[s][i][v] = a / m - self.step.h * rate[v];
                }
            }
        }
        r
    }

    /// Transport matrix of one species in a layered piece, `6 x 6` over
    /// `3 s + i`.
    fn transport(fl: &Flow<f64>) -> [[f64; NS * NG]; NS * NG] {
        let mut m = [[0.0; NS * NG]; NS * NG];
        for s in 0..NS {
            for i in 0..NG {
                let row = &mut m[NG * s + i];
                for t in 0..NS {
                    row[NG * t + i] +=
                        RATE[s][t] * fl.mass[t][i] / fl.mass[s][i];
                }
                for j in 0..NG {
                    row[NG * s + j] -= fl.own[s][i][j] / fl.mass[s][i];
                }
            }
        }
        m
    }

    /// Slopes of the species residual of layered piece `k` in the ends that
    /// are unknown, `[s][i][species][base at both stages, edge at both]`,
    /// rates apart. `None` when both ends are given.
    fn end_slopes(&self, k: usize, f: &Fields) -> Option<EndSlopes> {
        if !self.at_base(k) && !self.at_edge(k) {
            return None;
        }
        let (a, b) = self.moving_ends(k, f);
        let end = |v: [f64; NS], free: bool, at: usize| {
            [0, 1].map(|s| {
                if free {
                    Dual::var(v[s], at + s)
                } else {
                    Dual::c(v[s])
                }
            })
        };
        let a = end(a, self.at_edge(k), 2);
        let b = end(b, self.at_base(k), 0);
        let fl = flow(&self.rules, a, b, &self.before[k]);
        let mut o = [[[[0.0; 4]; NX]; NG]; NS];
        for s in 0..NS {
            let [xl, xr] = self.passing(k, s, f);
            for i in 0..NG {
                for v in 0..NX {
                    let was = self.mass0[k][i] * self.step.start_x[k][i][v];
                    let mut a = -(fl.left[s][i] * Dual::c(xl[v]))
                        - fl.right[s][i] * Dual::c(xr[v]);
                    for t in 0..NS {
                        a = a
                            + (fl.mass[t][i] * Dual::c(f.sites[k][t][i].x[v])
                                - Dual::c(was))
                                * Dual::c(RATE[s][t]);
                    }
                    for j in 0..NG {
                        a = a - fl.own[s][i][j]
                            * Dual::c(f.sites[k][s][j].x[v]);
                    }
                    let q = a / fl.mass[s][i];
                    o[s][i][v] = [q.d[0], q.d[1], q.d[2], q.d[3]];
                }
            }
        }
        Some(o)
    }

    /// Structure at knot `k` as the piece outside it reads it.
    fn left(&self, k: usize, f: &Fields, s: usize) -> [f64; 4] {
        let mut y = f.knots[k][s];
        if k == self.n_in {
            y[0] = self.step.junction;
        }
        y
    }

    /// Residual of the structure equations of a piece in the form
    /// `ainv (Y - y_left) - d f`, and the misfit of its right knot.
    fn structure_residual(
        &self,
        k: usize,
        f: &Fields,
        pl: &Place,
    ) -> ([f64; NSTR], [f64; NY]) {
        let r = &self.rules;
        let mut o = [0.0; NSTR];
        let mut end = [0.0; NY];
        for s in 0..NS {
            let yl = self.left(k, f, s);
            let yr = f.knots[k + 1][s];
            for j in 0..NG {
                let (v, _) = self.site_value(k, s, j, f, pl);
                for c in 0..4 {
                    let a: f64 = (0..NG)
                        .map(|i| r.ainv[j][i] * (f.sites[k][s][i].y[c] - yl[c]))
                        .sum();
                    o[ist(s, j, c)] = a - pl.d[s] * v[c];
                }
            }
            for c in 0..4 {
                let a: f64 = (0..NG)
                    .map(|i| r.beta[i] * (f.sites[k][s][i].y[c] - yl[c]))
                    .sum();
                end[4 * s + c] = yl[c] + a - yr[c];
            }
        }
        (o, end)
    }

    /// Structure matrix of a piece and, for layered ones, the slopes of its
    /// rows in the species.
    #[allow(clippy::type_complexity)]
    fn structure_matrix(
        &self,
        k: usize,
        f: &Fields,
        pl: &Place,
        cols: &[usize],
    ) -> (
        Vec<f64>,
        Vec<f64>,
        [[[[f64; NA]; 4]; NG]; NS],
        Vec<SiteSlopes>,
    ) {
        let nc = cols.len();
        let outer = self.step.kind[k] == Kind::Outer;
        let (var, coord) = if outer { (OUTER, 0) } else { (INNER, 2) };
        let at = |b: usize| cols.iter().position(|c| *c == b);
        let border = pl.border.map(|b| b.map(|b| at(b).zip(at(b + 1))));
        let (first_dot, coord_dot) = if outer { (2, 0) } else { (0, 2) };
        let mut m = vec![0.0; NSTR * NSTR];
        let mut c_ = vec![0.0; NSTR * nc];
        let mut slope = [[[[0.0; NA]; 4]; NG]; NS];
        let mut sites = Vec::with_capacity(NS * NG);
        let h = self.step.h_heat;
        for s in 0..NS {
            let d = pl.d[s];
            for j in 0..NG {
                let g = self.site_slopes(k, s, j, f, pl);
                for c in 0..4 {
                    let row = ist(s, j, c);
                    let mr = &mut m[row * NSTR..(row + 1) * NSTR];
                    let cr = &mut c_[row * nc..(row + 1) * nc];
                    for i in 0..NG {
                        let a = self.rules.ainv[j][i];
                        mr[ist(s, i, c)] += a;
                        cr[4 * s + c] -= a;
                    }
                    for (v, n) in var.into_iter().enumerate() {
                        mr[ist(s, j, v)] -= d * g.f[c].d[n];
                    }
                    if c == 3 {
                        for t in 0..NS {
                            let q = d * RATE[s][t] / h;
                            mr[ist(t, j, 0)] -= q * g.dot[first_dot];
                            mr[ist(t, j, 1)] -= q * g.dot[1];
                        }
                    }
                    for (n, b) in border.iter().enumerate() {
                        let Some(Some((b0, b1))) = b else { continue };
                        let b = [*b0, *b1];
                        cr[b[s]] -= pl.dd[n] * g.f[c].v
                            + d * g.f[c].d[coord] * pl.dz[n][j];
                        if c == 3 {
                            for t in 0..NS {
                                cr[b[t]] -= d * RATE[s][t] / h
                                    * g.dot[coord_dot]
                                    * pl.dz[n][j];
                            }
                        }
                    }
                    if self.step.kind[k] == Kind::Layered {
                        for a in 0..NA {
                            slope[s][j][c][a] = -d * g.fx[c][a];
                        }
                    } else if let Some(b) =
                        at(if self.step.kind[k] == Kind::Core {
                            C_X
                        } else {
                            B_X
                        })
                    {
                        for a in 0..NA {
                            cr[b + NA * s + a] -= d * g.fx[c][a];
                            if c == 3 {
                                for t in 0..NS {
                                    cr[b + NA * t + a] -=
                                        d * RATE[s][t] / h * g.dot_x[a];
                                }
                            }
                        }
                    }
                }
                sites.push(g);
            }
        }
        (m, c_, slope, sites)
    }

    /// Eliminates the species of a layered piece: gives `-dx/d(ln P, ln T)`
    /// and `-dx/d cols` before the structure is known.
    fn species_factor(
        &self,
        k: usize,
        f: &Fields,
        fl: &Flow<f64>,
        cols: &[usize],
    ) -> Option<(Elim, Vec<f64>, Vec<f64>)> {
        let nc = cols.len();
        let h = self.step.h;
        let tr = Self::transport(fl);
        let mut m = vec![0.0; NSP * NSP];
        let w = 12 + nc;
        let mut b = vec![0.0; NSP * w];
        let free = self.end_slopes(k, f);
        for s in 0..NS {
            for i in 0..NG {
                let pt = &self.tables.sites[k][s][i];
                for (a, &v) in ACTIVE.iter().enumerate() {
                    let r = isp(s, i, a);
                    for t in 0..NS {
                        for j in 0..NG {
                            m[r * NSP + isp(t, j, a)] =
                                tr[NG * s + i][NG * t + j];
                        }
                    }
                    for (e, d) in pt.rate_x[v].iter().enumerate() {
                        m[r * NSP + isp(s, i, e)] -= h * d;
                    }
                    let row = &mut b[r * w..(r + 1) * w];
                    row[2 * (NG * s + i)] = -h * pt.rate_pt[v][0];
                    row[2 * (NG * s + i) + 1] = -h * pt.rate_pt[v][1];
                    for (n, &c) in cols.iter().enumerate() {
                        row[12 + n] = if c == 8 + NA * s + a {
                            -fl.left[s][i] / fl.mass[s][i]
                        } else if c == 26 + NA * s + a {
                            -fl.right[s][i] / fl.mass[s][i]
                        } else if let (Some(q), B_UF | 37) = (&free, c) {
                            q[s][i][v][c - B_UF]
                        } else if let (Some(q), C_UF | 53) = (&free, c) {
                            q[s][i][v][2 + c - C_UF]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        let lu = Elim::new(m, NSP, NSP)?;
        lu.solve(&mut b, w);
        let mut kp = Vec::with_capacity(NSP * 12);
        let mut kc = Vec::with_capacity(NSP * nc);
        for r in b.chunks_exact(w) {
            kp.extend_from_slice(&r[..12]);
            kc.extend_from_slice(&r[12..]);
        }
        Some((lu, kp, kc))
    }

    /// Border and knot columns piece `k` depends on.
    fn columns(&self, k: usize, fl: Option<&Flow<f64>>) -> Vec<usize> {
        let mut c: Vec<usize> = (0..NY).collect();
        if let Some(fl) = fl {
            for (o, side) in [(8, &fl.left), (26, &fl.right)] {
                for (s, v) in side.iter().enumerate() {
                    if v.iter().any(|x| *x != 0.0) {
                        c.extend((0..NA).map(|a| o + NA * s + a));
                    }
                }
            }
        }
        match self.step.kind[k] {
            Kind::Core => c.extend(C_UF..C_X + NPASS),
            Kind::Layered => {
                if self.at_base(k) {
                    c.extend(B_UF..B_UF + NS);
                }
                if self.at_edge(k) {
                    c.extend(C_UF..C_UF + NS);
                }
            }
            Kind::Mixed => c.extend(B_UF..B_X + NPASS),
            Kind::Outer => c.extend(B_X..B_XC + NS),
        }
        c
    }
}

/// `a -= b c` for row-major `a (n x m)`, `b (n x k)`, `c (k x m)`.
fn sub_mul(a: &mut [f64], b: &[f64], c: &[f64], k: usize, m: usize) {
    for (ra, rb) in a.chunks_exact_mut(m).zip(b.chunks_exact(k)) {
        for (f, rc) in rb.iter().zip(c.chunks_exact(m)) {
            if *f != 0.0 {
                for (x, y) in ra.iter_mut().zip(rc) {
                    *x -= f * y;
                }
            }
        }
    }
}
