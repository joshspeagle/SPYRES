// SPDX-License-Identifier: GPL-3.0-or-later
//! Elimination along the chain of knots, back-substitution and the update.

use super::{
    direction, ends, isp, ist, sub_mul, Changes, Dual, Exact, Factors, Fields,
    Flow, Heat, Kind, MathPolicy, Num, PieceFactor, Place, SiteSlopes, Solver,
    SpeciesFactor, SpeciesMisfit, ACTIVE, B_UF, B_X, B_XC, B_XS, C, C_UF, C_X,
    G, INNER, LS, NA, NB, ND, NG, NPASS, NS, NSP, NSTR, NX, NY, PASSIVE, PI,
    RATE, ROW, R_P, R_Y, SIG, TAU,
};
use crate::dense::Elim;
use crate::star::shares;
use std::time::Instant;

/// Corrections to all unknowns.
struct Move {
    knots: Vec<[f64; NY]>,
    structure: Vec<[f64; NSTR]>,
    /// Active, then passive species, `[s][i][species]`.
    x: Vec<[[[f64; NX]; NG]; NS]>,
    border: [f64; NB],
    env: [[f64; NX]; NS],
    edge: [f64; NS],
    core: [[f64; NX]; NS],
}

/// Result of one round.
#[derive(Debug, Clone, Copy)]
pub struct Round {
    /// Largest relative changes before damping.
    pub changes: Changes,
    /// Fraction of the correction applied.
    pub damping: f64,
    /// Whether the base of the envelope or the core's edge was held back.
    pub held: bool,
}

impl Round {
    /// The largest change of all.
    #[must_use]
    pub fn largest(&self) -> f64 {
        self.changes.iter().fold(0.0, |a: f64, b| a.max(*b))
    }
}

/// Balance of one species in a mixed zone at both stages, with its slopes.
struct Balance {
    value: [f64; NS],
    /// In the zone's abundance at each stage.
    own: [[f64; NS]; NS],
    /// In the abundance passing the zone's end.
    pass: [f64; NS],
    /// In the zone's end at each stage.
    end: [[f64; NS]; NS],
}

impl Solver<'_> {
    fn balance(
        &self,
        core: bool,
        v: usize,
        f: &Fields,
        pass: [f64; NS],
    ) -> Balance {
        let (mass, slope, u0, u, x0, x) = if core {
            (0.0, 1.0, self.step.edge0, f.edge, &self.step.core0, &f.core)
        } else {
            (1.0, -1.0, self.step.base0, f.base, &self.step.env0, &f.env)
        };
        let x0 = x0[v];
        let x = x.map(|x| x[v]);
        let mass = |u: f64| mass + slope * u * u.sqrt();
        let (m0, m) = (mass(u0), u.map(mass));
        let du = u.map(|u| slope * 1.5 * u.sqrt());
        let mut o = Balance {
            value: [0.0; NS],
            own: [[0.0; NS]; NS],
            pass: [0.0; NS],
            end: [[0.0; NS]; NS],
        };
        for s in 0..NS {
            // a growing zone takes what lies beyond its end, a shrinking one
            // leaves its own
            let grows: f64 = (0..NS).map(|t| RATE[s][t] * (m[t] - m0)).sum();
            let (takes, leaves) =
                (grows.max(0.0) / m[s], grows.min(0.0) / m[s]);
            let crossing = if grows < 0.0 { x[s] } else { pass[s] };
            let mut e = -leaves * x[s] - takes * pass[s];
            for t in 0..NS {
                e += RATE[s][t] / m[s] * (m[t] * x[t] - m0 * x0);
                o.own[s][t] = RATE[s][t] * m[t] / m[s];
                o.end[s][t] = RATE[s][t] * du[t] * (x[t] - crossing) / m[s];
            }
            o.own[s][s] -= leaves;
            o.pass[s] = -takes;
            o.end[s][s] -= e * du[s] / m[s];
            o.value[s] = e;
        }
        o
    }

    /// Burning over the step at the stages, averaged over the core pieces
    /// `ks` with their share of the core's mass.
    fn burnt(&self, ks: std::ops::Range<usize>, v: usize) -> [f64; NS] {
        let mut o = [0.0; NS];
        for k in ks {
            let w = self.core_weights(k);
            for (s, o) in o.iter_mut().enumerate() {
                for i in 0..NG {
                    *o += w[i] * self.tables.sites[k][s][i].rate[v];
                }
            }
        }
        o
    }

    /// Share of the core's mass at the points of core piece `k`, times the
    /// step.
    fn core_weights(&self, k: usize) -> [f64; NG] {
        let [a, b] = self.step.ends0[k];
        shares(&self.rules, a, b).map(|w| w * self.step.h)
    }

    /// Radiative less adiabatic gradient at the envelope's base or the
    /// core's edge, in the mixed zone's own matter, with partials.
    fn edge(&self, core: bool, s: usize, f: &Fields) -> Dual {
        let (j, k, u) = if core {
            (3, self.n_core, f.edge[s])
        } else {
            (1, self.n_lag, f.base[s])
        };
        let pt = &self.tables.special[s][j];
        let y = f.knots[k][s];
        let mut q = [Dual::c(0.0); 6];
        for (j, q) in q.iter_mut().enumerate() {
            q.v = pt.q[j];
            q.d = [pt.q_p[j], pt.q_t[j], 0.0, 0.0, 0.0, pt.q_h[j], pt.q_z[j]];
        }
        let v = [y[0], y[1], u, y[2], y[3]];
        let v = [0, 1, 2, 3, 4].map(|j| Dual::var(v[j], j));
        self.body.slopes(&q, v, Heat::Radiative).excess
    }

    /// The two centre rows of each stage in `(structure, species)` of the
    /// first piece; the slopes in the knot itself and in the core are
    /// returned apart, as a row.
    fn centre_rows(
        &self,
        sites: &[SiteSlopes],
    ) -> (Vec<[f64; NSTR + NSP]>, Vec<[f64; ROW]>) {
        let mut inner = Vec::new();
        let mut knot = Vec::new();
        for s in 0..NS {
            let pt = &self.tables.special[s][0];
            let mut a = [0.0; NSTR + NSP];
            let mut y = [0.0; ROW];
            y[4 * s] = pt.q_p[0] / 3.0;
            y[4 * s + 1] = pt.q_t[0] / 3.0;
            y[4 * s + 2] = 1.0;
            let mut b = [0.0; NSTR + NSP];
            let mut z = [0.0; ROW];
            z[4 * s] = -pt.eps_pt[0] / LS;
            z[4 * s + 1] = -pt.eps_pt[1] / LS;
            z[4 * s + 3] = 1.0;
            for e in 0..NA {
                let lr =
                    direction(e).map_or(0.0, |d| [pt.q_h[0], pt.q_z[0]][d]);
                if self.has_core() {
                    y[C_X + NA * s + e] = lr / 3.0;
                    z[C_X + NA * s + e] =
                        -pt.eps_x[e] / LS - sites[NG * s].eg_x[e];
                    for t in 0..NS {
                        z[C_X + NA * t + e] -= sites[NG * s].eg_dot_x[e]
                            * RATE[s][t]
                            / self.step.h_heat;
                    }
                    continue;
                }
                for i in 0..NG {
                    let w = self.rules.e0[i];
                    a[NSTR + isp(s, i, e)] = w * lr / 3.0;
                    b[NSTR + isp(s, i, e)] = -w * pt.eps_x[e] / LS;
                }
                b[NSTR + isp(s, 0, e)] -= sites[NG * s].eg_x[e];
            }
            let g = &sites[NG * s];
            for (v, n) in INNER.into_iter().enumerate() {
                b[ist(s, 0, v)] -= g.eg.d[n];
            }
            if self.has_core() {
                // the first point moves with the edge
                let dz = self.step.ends0[0][1] * self.rules.c[0];
                z[C_UF + s] -= g.eg.d[2] * dz;
                for t in 0..NS {
                    z[C_UF + t] -=
                        g.eg_dot[2] * RATE[s][t] / self.step.h_heat * dz;
                }
            }
            for t in 0..NS {
                for v in 0..2 {
                    b[ist(t, 0, v)] -=
                        g.eg_dot[v] * RATE[s][t] / self.step.h_heat;
                }
            }
            inner.extend([a, b]);
            knot.extend([y, z]);
        }
        (inner, knot)
    }

    fn centre_residual(&self, f: &Fields, pl: &Place) -> [f64; 4] {
        let mut o = [0.0; 4];
        for s in 0..NS {
            let y = f.knots[0][s];
            let pt = &self.tables.special[s][0];
            o[2 * s] = y[2] - (Exact::ln(3.0 / (4.0 * PI)) - pt.q[0]) / 3.0;
            o[2 * s + 1] =
                y[3] - pt.eps / LS - self.site_value(0, s, 0, f, pl).1;
        }
        o
    }

    /// Surface rows over `[knot 8 | border 16]` and their residuals.
    fn surface_rows(&self, f: &Fields) -> ([[f64; NY + NB]; 6], [f64; 6]) {
        let mut a = [[0.0; NY + NB]; 6];
        let mut r = [0.0; 6];
        let Some(end) = f.knots.last() else {
            return (a, r);
        };
        let body = &self.body;
        for s in 0..NS {
            let y = end[s];
            let pt = &self.tables.special[s][2];
            let (k, kap) = (pt.q[5], Exact::exp(pt.q[5]));
            let r2 = 2.0 * y[2] + 2.0 * Exact::ln(body.m13());
            let l = y[3].max(1.0e-9 / LS);
            let y0 = 4 * s;
            let bx = |a: usize| NY + B_X - B_UF + NA * s + a;
            r[3 * s] = y[0] - 1.0;
            a[3 * s][y0] = 1.0;
            r[3 * s + 1] = Exact::ln(l * LS * body.mass / (4.0 * PI * SIG))
                - r2
                - 4.0 * y[1];
            a[3 * s + 1][y0 + 1] = -4.0;
            a[3 * s + 1][y0 + 2] = -2.0;
            a[3 * s + 1][y0 + 3] = 1.0 / l;
            let z = kap * y[3] * LS / (TAU * 6.0 * PI * C * G);
            let z1 = z / (1.0 + z);
            r[3 * s + 2] = f.surface[s]
                - (Exact::ln(TAU * G * body.mass * (1.0 + z)) - r2 - k);
            let dk = 1.0 - z1;
            let row = &mut a[3 * s + 2];
            row[NY + B_XS - B_UF + s] = 1.0 + dk * pt.q_p[5];
            row[y0 + 1] = dk * pt.q_t[5];
            row[y0 + 2] = 2.0;
            row[y0 + 3] = -z1 / y[3];
            for e in 0..NA {
                if let Some(d) = direction(e) {
                    row[bx(e)] = dk * [pt.q_h[5], pt.q_z[5]][d];
                }
            }
        }
        (a, r)
    }

    /// Builds and eliminates the matrix at the present fields and tables.
    fn factor(&self, f: &Fields) -> Option<Factors> {
        let n = self.step.kind.len();
        let beta: f64 = self.rules.beta.iter().sum();
        let mut pieces: Vec<PieceFactor> = Vec::with_capacity(n);
        let mut centre = Vec::new();
        let mut held: Vec<[f64; ROW]> = Vec::new();
        for k in 0..n {
            let layered = self.step.kind[k] == Kind::Layered;
            let last = k + 1 == self.n_lag;
            let pl = self.place(k, f);
            let fl = layered.then(|| self.piece_flow(k, f));
            let cols = self.columns(k, fl.as_ref());
            let nc = cols.len();
            let (mut m, mut c, slope, sites) =
                self.structure_matrix(k, f, &pl, &cols);
            let mut species = None;
            if let Some(fl) = &fl {
                let (lu, kp, mut kc) = self.species_factor(k, f, fl, &cols)?;
                for s in 0..NS {
                    for j in 0..NG {
                        for v in 0..4 {
                            let r = ist(s, j, v);
                            for a in 0..NA {
                                let g = slope[s][j][v][a];
                                if g == 0.0 {
                                    continue;
                                }
                                let x = isp(s, j, a);
                                for q in 0..12 {
                                    m[r * NSTR + 4 * (q / 2) + q % 2] -=
                                        g * kp[x * 12 + q];
                                }
                                for (o, z) in c[r * nc..(r + 1) * nc]
                                    .iter_mut()
                                    .zip(&kc[x * nc..])
                                {
                                    *o -= g * z;
                                }
                            }
                        }
                    }
                }
                let lu_s = Elim::new(m, NSTR, NSTR)?;
                lu_s.solve(&mut c, nc);
                let mut pt = Vec::with_capacity(12 * nc);
                for q in 0..12 {
                    let r = 4 * (q / 2) + q % 2;
                    pt.extend_from_slice(&c[r * nc..(r + 1) * nc]);
                }
                sub_mul(&mut kc, &kp, &pt, 12, nc);
                species = Some((
                    SpeciesFactor {
                        lu,
                        kp,
                        zx: kc,
                        slope,
                    },
                    lu_s,
                ));
                m = Vec::new();
            }
            let (species, structure) = if let Some((a, b)) = species {
                (Some(a), b)
            } else {
                let lu = Elim::new(m, NSTR, NSTR)?;
                lu.solve(&mut c, nc);
                (None, lu)
            };
            let zs = c;
            // rows over [left knot | right knot | border]
            let mut rows: Vec<[f64; ROW]> = Vec::with_capacity(36);
            let from_right = if k + 1 == self.n_core {
                self.edge_moves_out(f)
            } else {
                fl.as_ref()
                    .map_or([false; NS], |fl| fl.gain_right.map(|g| g > 0.0))
            };
            if k == 0 {
                for p in 0..NPASS {
                    let mut r = [0.0; ROW];
                    r[8 + p] = 1.0;
                    rows.push(r);
                }
                let (inner, knot) = self.centre_rows(&sites);
                let zx = species.as_ref().map_or(&[][..], |s| &s.zx[..]);
                for (a, y) in inner.iter().zip(knot) {
                    let mut r = y;
                    for (q, z) in a
                        .iter()
                        .zip(zs.chunks_exact(nc).chain(zx.chunks_exact(nc)))
                    {
                        for (c, z) in cols.iter().zip(z) {
                            r[*c] -= q * z;
                        }
                    }
                    rows.push(r);
                }
                centre = inner;
            }
            for s in 0..NS {
                for v in 0..4 {
                    let mut r = [0.0; ROW];
                    let q = 4 * s + v;
                    r[R_Y + q] = 1.0;
                    r[q] = beta - 1.0;
                    for i in 0..NG {
                        let z = &zs[ist(s, i, v) * nc..];
                        for (c, z) in cols.iter().zip(z) {
                            r[*c] += self.rules.beta[i] * z;
                        }
                    }
                    if k + 1 == self.n_in && v == 0 {
                        r[B_XC + s] = r[R_Y + q];
                        r[R_Y + q] = 0.0;
                    }
                    rows.push(r);
                }
            }
            if let Some(sp) = &species {
                let e = ends(&self.rules, self.step.upstream[k]);
                let mut pass = |at: usize, s: usize, w: &[f64; NG]| {
                    for a in 0..NA {
                        let mut r = [0.0; ROW];
                        r[at + NA * s + a] = 1.0;
                        for (i, w) in w.iter().enumerate() {
                            let z = &sp.zx[isp(s, i, a) * nc..];
                            for (c, z) in cols.iter().zip(z) {
                                r[*c] += w * z;
                            }
                        }
                        rows.push(r);
                    }
                };
                for s in 0..NS {
                    if k > 0 && pieces[k - 1].from_right[s] {
                        pass(8, s, &e.0);
                    }
                    if !from_right[s] {
                        pass(R_P, s, &e.1);
                    }
                }
            }
            if k < self.n_core {
                self.core_rows(k, f, from_right, &cols, &zs, &mut rows);
            }
            if last {
                self.base_rows(f, from_right, &mut rows);
            }
            if k + 1 == self.n_in {
                for s in 0..NS {
                    let mut r = [0.0; ROW];
                    r[R_Y + 4 * s] = 1.0;
                    rows.push(r);
                }
            }
            let mut out: Vec<usize> =
                (0..if k <= self.n_lag { 18 } else { 8 }).collect();
            let right = if k < self.n_lag { 18 } else { 8 };
            let mut stay: Vec<usize> = (R_Y..R_Y + right).collect();
            if k < self.n_core {
                stay.extend(C_UF..ROW);
            } else if self.at_edge(k) {
                out.extend(C_UF..ROW);
            }
            if last || k >= self.n_lag {
                stay.extend(B_UF..C_UF);
            }
            let w = out.len() + stay.len();
            let mut a = Vec::with_capacity(w * (held.len() + rows.len()));
            for r in held.iter().chain(&rows) {
                a.extend(out.iter().chain(&stay).map(|c| r[*c]));
            }
            let knot = Elim::new(a, w, out.len())?;
            held.clear();
            for r in knot.a[out.len() * w..].chunks_exact(w) {
                // the right knot is the next piece's left one
                let mut h = [0.0; ROW];
                for (c, v) in stay.iter().zip(&r[out.len()..]) {
                    h[if *c < B_UF { c - R_Y } else { *c }] = *v;
                }
                held.push(h);
            }
            pieces.push(PieceFactor {
                cols,
                species,
                structure,
                zs,
                from_right,
                knot,
                out,
                stay,
            });
        }
        let mut end = Vec::with_capacity((NY + NB) * (NY + NB));
        for r in &held {
            end.extend_from_slice(&r[..NY]);
            end.extend_from_slice(&r[B_UF..C_UF]);
        }
        for r in self.surface_rows(f).0 {
            end.extend_from_slice(&r);
        }
        debug_assert_eq!(end.len(), (NY + NB) * (NY + NB));
        let last = Elim::new(end, NY + NB, NY + NB)?;
        Some(Factors {
            pieces,
            centre,
            last,
        })
    }

    fn edge_moves_out(&self, f: &Fields) -> [bool; NS] {
        let m = |u: f64| u * u.sqrt();
        [0, 1].map(|s| {
            (0..NS)
                .map(|t| RATE[s][t] * (m(f.edge[t]) - m(self.step.edge0)))
                .sum::<f64>()
                > 0.0
        })
    }

    /// Rows of core piece `k` beyond its structure. Inside the core they add
    /// its burning to the running sum in the slots of the right knot; the
    /// last piece closes the core's balance and fixes the edge and what
    /// passes it.
    fn core_rows(
        &self,
        k: usize,
        f: &Fields,
        from_right: [bool; NS],
        cols: &[usize],
        zs: &[f64],
        rows: &mut Vec<[f64; ROW]>,
    ) {
        let last = k + 1 == self.n_core;
        let w = self.core_weights(k);
        let nc = cols.len();
        let pass = [0, 1].map(|s| self.beyond(true, s, f));
        for (a, &v) in ACTIVE.iter().enumerate() {
            let b = last
                .then(|| self.balance(true, v, f, [pass[0][v], pass[1][v]]));
            for s in 0..NS {
                let mut r = [0.0; ROW];
                r[8 + NA * s + a] = -1.0;
                for i in 0..NG {
                    let pt = &self.tables.sites[k][s][i];
                    for q in 0..2 {
                        let z = &zs[ist(s, i, q) * nc..];
                        for (c, z) in cols.iter().zip(z) {
                            r[*c] += w[i] * pt.rate_pt[v][q] * z;
                        }
                    }
                    for (e, x) in pt.rate_x[v].iter().enumerate() {
                        r[C_X + NA * s + e] -= w[i] * x;
                    }
                }
                if let Some(b) = &b {
                    r[R_P + NA * s + a] = b.pass[s];
                    for t in 0..NS {
                        r[C_X + NA * t + a] += b.own[s][t];
                        r[C_UF + t] += b.end[s][t];
                    }
                } else {
                    r[R_P + NA * s + a] = 1.0;
                }
                rows.push(r);
            }
        }
        if last {
            for s in 0..NS {
                rows.push(self.edge_row(true, s, f));
                if !from_right[s] {
                    for a in 0..NA {
                        let mut r = [0.0; ROW];
                        r[R_P + NA * s + a] = 1.0;
                        r[C_X + NA * s + a] = -1.0;
                        rows.push(r);
                    }
                }
            }
        }
    }

    /// Neutrality at the edge of a mixed zone.
    fn edge_row(&self, core: bool, s: usize, f: &Fields) -> [f64; ROW] {
        let (u, x) = if core { (C_UF, C_X) } else { (B_UF, B_X) };
        let e = self.edge(core, s, f);
        let mut r = [0.0; ROW];
        for (v, n) in INNER.into_iter().enumerate() {
            r[R_Y + 4 * s + v] = e.d[n];
        }
        r[u + s] = e.d[2];
        for a in 0..NA {
            if let Some(d) = direction(a) {
                r[x + NA * s + a] = e.d[ND - 2 + d];
            }
        }
        r
    }

    /// Rows that fix the base of the envelope, its composition and what
    /// passes the base, in the knot at the base.
    fn base_rows(
        &self,
        f: &Fields,
        from_right: [bool; NS],
        rows: &mut Vec<[f64; ROW]>,
    ) {
        for s in 0..NS {
            if from_right[s] {
                for a in 0..NA {
                    let mut r = [0.0; ROW];
                    r[R_P + NA * s + a] = 1.0;
                    r[B_X + NA * s + a] = -1.0;
                    rows.push(r);
                }
            }
        }
        if !self.mixed() {
            for b in B_UF..B_XS {
                let mut r = [0.0; ROW];
                r[b] = 1.0;
                rows.push(r);
            }
            return;
        }
        for s in 0..NS {
            rows.push(self.edge_row(false, s, f));
        }
        let pass = [0, 1].map(|s| self.beyond(false, s, f));
        for (a, &v) in ACTIVE.iter().enumerate() {
            let b = self.balance(false, v, f, [pass[0][v], pass[1][v]]);
            for s in 0..NS {
                let mut r = [0.0; ROW];
                r[R_P + NA * s + a] = b.pass[s];
                for t in 0..NS {
                    r[B_X + NA * t + a] = b.own[s][t];
                    r[B_UF + t] = b.end[s][t];
                }
                rows.push(r);
            }
        }
    }

    /// Abundances of the layered matter next to a mixed zone.
    fn beyond(&self, core: bool, s: usize, f: &Fields) -> [f64; NX] {
        let k = if core { self.n_core } else { self.n_lag - 1 };
        let w = ends(&self.rules, self.step.upstream[k]);
        let w = if core { w.0 } else { w.1 };
        let mut o = [0.0; NX];
        for (site, w) in f.sites[k][s].iter().zip(w) {
            for (o, x) in o.iter_mut().zip(site.x) {
                *o += w * x;
            }
        }
        o
    }

    /// Residuals at the present fields through the stored factors.
    fn correction(&self, f: &Fields, fac: &Factors) -> Option<Move> {
        let n = self.step.kind.len();
        let mut hats: Vec<([f64; NSTR], [f64; NSP])> = Vec::with_capacity(n);
        let mut rest = Vec::with_capacity(self.n_lag);
        let mut tops: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut held: Vec<f64> = Vec::new();
        for (k, p) in fac.pieces.iter().enumerate() {
            let pl = self.place(k, f);
            let (r, end) = self.structure_residual(k, f, &pl);
            let mut sh = r.map(|v| -v);
            let mut xh = [0.0; NSP];
            if let Some(sp) = &p.species {
                let fl = self.piece_flow(k, f);
                let r = self.species_residual(k, f, &fl);
                for s in 0..NS {
                    for i in 0..NG {
                        for (a, &v) in ACTIVE.iter().enumerate() {
                            xh[isp(s, i, a)] = -r[s][i][v];
                        }
                    }
                }
                rest.push((r, fl));
                sp.lu.solve(&mut xh, 1);
                for s in 0..NS {
                    for j in 0..NG {
                        for v in 0..4 {
                            for a in 0..NA {
                                sh[ist(s, j, v)] -=
                                    sp.slope[s][j][v][a] * xh[isp(s, j, a)];
                            }
                        }
                    }
                }
                p.structure.solve(&mut sh, 1);
                for (x, kp) in xh.iter_mut().zip(sp.kp.as_chunks::<12>().0) {
                    for (q, kp) in kp.iter().enumerate() {
                        *x -= kp * sh[4 * (q / 2) + q % 2];
                    }
                }
            } else {
                p.structure.solve(&mut sh, 1);
            }
            let mut b = std::mem::take(&mut held);
            if k == 0 {
                b.extend([0.0; NPASS]);
                let r = self.centre_residual(f, &pl);
                for (a, r) in fac.centre.iter().zip(r) {
                    let d: f64 = a
                        .iter()
                        .zip(sh.iter().chain(&xh))
                        .map(|(a, b)| a * b)
                        .sum();
                    b.push(-r - d);
                }
            }
            for s in 0..NS {
                for v in 0..4 {
                    let d: f64 = (0..NG)
                        .map(|i| self.rules.beta[i] * sh[ist(s, i, v)])
                        .sum();
                    b.push(end[4 * s + v] + d);
                }
            }
            if p.species.is_some() {
                let e = ends(&self.rules, self.step.upstream[k]);
                let mut pass = |s: usize, w: &[f64; NG]| {
                    for a in 0..NA {
                        b.push((0..NG).map(|i| w[i] * xh[isp(s, i, a)]).sum());
                    }
                };
                for s in 0..NS {
                    if k > 0 && fac.pieces[k - 1].from_right[s] {
                        pass(s, &e.0);
                    }
                    if !p.from_right[s] {
                        pass(s, &e.1);
                    }
                }
            }
            if k < self.n_core {
                self.core_misfit(k, f, p, &sh, &mut b);
            }
            if k + 1 == self.n_lag {
                for s in 0..NS {
                    if p.from_right[s] {
                        b.extend([0.0; NA]);
                    }
                }
                if self.mixed() {
                    b.extend([0, 1].map(|s| -self.edge(false, s, f).v));
                    let q = [0, 1].map(|s| self.beyond(false, s, f));
                    for &v in &ACTIVE {
                        let e = self.balance(false, v, f, [q[0][v], q[1][v]]);
                        b.extend(e.value.map(|e| -e));
                    }
                } else {
                    b.extend([0.0; B_XS - B_UF]);
                }
            }
            if k + 1 == self.n_in {
                b.extend([0.0; NS]);
            }
            p.knot.forward(&mut b, 1);
            held.extend_from_slice(&b[p.out.len()..]);
            b.truncate(p.out.len());
            tops.push(b);
            hats.push((sh, xh));
        }
        held.extend(self.surface_rows(f).1.map(|r| -r));
        fac.last.solve(&mut held, 1);
        let mut row = [0.0; ROW];
        row[..NY].copy_from_slice(&held[..NY]);
        row[B_UF..C_UF].copy_from_slice(&held[NY..]);
        let blank = [[[0.0; NX]; NG]; NS];
        let mut o = Move {
            knots: vec![[0.0; NY]; n + 1],
            structure: vec![[0.0; NSTR]; n],
            x: vec![blank; n],
            border: [0.0; NB],
            env: [[0.0; NX]; NS],
            edge: [0.0; NS],
            core: [[0.0; NX]; NS],
        };
        o.border.copy_from_slice(&row[B_UF..C_UF]);
        o.knots[n].copy_from_slice(&row[..NY]);
        for (k, p) in fac.pieces.iter().enumerate().rev() {
            row.copy_within(..R_Y, R_Y);
            let mut left = std::mem::take(&mut tops[k]);
            let (w, q) = (p.knot.cols, p.out.len());
            for (l, a) in left.iter_mut().zip(p.knot.a.chunks(w)) {
                for (a, c) in a[q..].iter().zip(&p.stay) {
                    *l -= a * row[*c];
                }
            }
            p.knot.back(&mut left, 1);
            row[..R_Y].fill(0.0);
            for (c, v) in p.out.iter().zip(&left) {
                row[*c] = *v;
            }
            let nc = p.cols.len();
            let c: Vec<f64> = p.cols.iter().map(|c| row[*c]).collect();
            let less = |h: f64, z: &[f64]| {
                h - z.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>()
            };
            let (sh, xh) = &hats[k];
            for ((d, h), z) in
                o.structure[k].iter_mut().zip(sh).zip(p.zs.chunks_exact(nc))
            {
                *d = less(*h, z);
            }
            if let Some(sp) = &p.species {
                for (q, z) in sp.zx.chunks_exact(nc).enumerate() {
                    o.x[k][q / 15][q % 15 / 5][ACTIVE[q % 5]] = less(xh[q], z);
                }
            }
            o.knots[k].copy_from_slice(&row[..NY]);
        }
        for s in 0..NS {
            o.knots[self.n_in][4 * s] = row[B_XC + s];
            o.edge[s] = row[C_UF + s];
            for (a, &v) in ACTIVE.iter().enumerate() {
                o.env[s][v] = row[B_X + NA * s + a];
                o.core[s][v] = row[C_X + NA * s + a];
            }
        }
        self.passive(f, fac, &rest, &mut o)?;
        Some(o)
    }

    /// Misfits of `core_rows`.
    fn core_misfit(
        &self,
        k: usize,
        f: &Fields,
        p: &PieceFactor,
        sh: &[f64; NSTR],
        b: &mut Vec<f64>,
    ) {
        let last = k + 1 == self.n_core;
        let w = self.core_weights(k);
        let pass = [0, 1].map(|s| self.beyond(true, s, f));
        for &v in &ACTIVE {
            let e = if last {
                let e = self.balance(true, v, f, [pass[0][v], pass[1][v]]);
                let q = self.burnt(0..self.n_core, v);
                [0, 1].map(|s| q[s] - e.value[s])
            } else {
                [0.0; NS]
            };
            for s in 0..NS {
                let mut d = e[s];
                for i in 0..NG {
                    let r = &self.tables.sites[k][s][i].rate_pt[v];
                    d += w[i]
                        * (r[0] * sh[ist(s, i, 0)] + r[1] * sh[ist(s, i, 1)]);
                }
                b.push(d);
            }
        }
        if last {
            for s in 0..NS {
                b.push(-self.edge(true, s, f).v);
                if !p.from_right[s] {
                    b.extend([0.0; NA]);
                }
            }
        }
    }

    /// Corrections of the species no other equation reads. They share one
    /// transport matrix per piece, so one small chain serves all three.
    fn passive(
        &self,
        f: &Fields,
        fac: &Factors,
        rest: &[(SpeciesMisfit, Flow<f64>)],
        o: &mut Move,
    ) -> Option<()> {
        const M: usize = PASSIVE.len();
        const W: usize = 4 + M;
        let h = self.step.h;
        let ends_moved = [o.border[0], o.border[1], o.edge[0], o.edge[1]];
        let mut held: Vec<f64> = Vec::new();
        let mut done = Vec::with_capacity(self.n_lag);
        if self.has_core() {
            self.passive_core(f, fac, o, &mut held);
        }
        for (k, (r, fl)) in (self.n_core..).zip(rest) {
            let free = self.end_slopes(k, f);
            let t = Self::transport(fl);
            let lu = Elim::new(t.concat(), NS * NG, NS * NG)?;
            // columns: left passing (2), right passing (2), right sides
            let mut b = vec![0.0; NS * NG * W];
            for s in 0..NS {
                for i in 0..NG {
                    let row = &mut b[(NG * s + i) * W..][..W];
                    row[s] = fl.left[s][i] / fl.mass[s][i];
                    row[2 + s] = fl.right[s][i] / fl.mass[s][i];
                    let pt = &self.tables.sites[k][s][i];
                    for (n, &v) in PASSIVE.iter().enumerate() {
                        let mut a = pt.rate_pt[v][0]
                            * o.structure[k][ist(s, i, 0)]
                            + pt.rate_pt[v][1] * o.structure[k][ist(s, i, 1)];
                        for (x, &e) in pt.rate_x[v].iter().zip(&ACTIVE) {
                            a += x * o.x[k][s][i][e];
                        }
                        row[4 + n] = h * a - r[s][i][v];
                        if let Some(q) = &free {
                            for (q, d) in q[s][i][v].iter().zip(ends_moved) {
                                row[4 + n] -= q * d;
                            }
                        }
                    }
                }
            }
            lu.solve(&mut b, W);
            let mut a = std::mem::take(&mut held);
            // the first piece also closes the core: two more columns in front
            let first = k == self.n_core && self.has_core();
            if k == 0 {
                for s in 0..NS {
                    let mut r = [0.0; W];
                    r[s] = 1.0;
                    a.extend(r);
                }
            }
            let e = ends(&self.rules, self.step.upstream[k]);
            let mut pass = |at: usize, s: usize, w: &[f64; NG]| {
                let mut r = [0.0; W];
                for (i, w) in w.iter().enumerate() {
                    for (q, r) in r.iter_mut().enumerate() {
                        let v = w * b[(NG * s + i) * W + q];
                        *r += if q < 4 { -v } else { v };
                    }
                }
                r[at + s] += 1.0;
                if first {
                    a.extend([0.0; NS]);
                }
                a.extend(r);
            };
            for s in 0..NS {
                if k > 0 && fac.pieces[k - 1].from_right[s] {
                    pass(0, s, &e.0);
                }
                if !fac.pieces[k].from_right[s] {
                    pass(2, s, &e.1);
                }
            }
            let q = if first { NS } else { 0 };
            let lu = Elim::new(a, W + q, NS + q)?;
            for r in lu.a[(NS + q) * (W + q)..].chunks_exact(W + q) {
                held.extend_from_slice(&r[q + 2..q + 4]);
                held.extend([0.0; 2]);
                held.extend_from_slice(&r[q + 4..]);
            }
            done.push((b, lu));
        }
        // what passes the last knot, then the envelope
        let row = |a: [f64; 4], b: [f64; M]| [&a[..], &b[..]].concat();
        let mut a = std::mem::take(&mut held);
        let pass = [0, 1].map(|s| self.beyond(false, s, f));
        let bal = PASSIVE
            .map(|v| self.balance(false, v, f, [pass[0][v], pass[1][v]]));
        for s in 0..NS {
            let mut r = [0.0; 4];
            if fac.pieces[self.n_lag - 1].from_right[s] {
                r[s] = 1.0;
                r[2 + s] = -1.0;
                a.extend(row(r, [0.0; M]));
            }
            let mut r = [0.0; 4];
            if self.mixed() {
                r[s] = bal[0].pass[s];
                r[2..].copy_from_slice(&bal[0].own[s]);
                let b = [0, 1, 2].map(|n| {
                    let b = &bal[n];
                    -b.value[s]
                        - b.end[s][0] * ends_moved[0]
                        - b.end[s][1] * ends_moved[1]
                });
                a.extend(row(r, b));
            } else {
                r[2 + s] = 1.0;
                a.extend(row(r, [0.0; M]));
            }
        }
        let lu = Elim::new(a, W, 4)?;
        let back = |lu: &Elim, right: &[f64]| {
            let (q, w) = (lu.q, lu.cols);
            let mut x = Vec::with_capacity(q * M);
            for r in lu.a.chunks_exact(w).take(q) {
                for n in 0..M {
                    let known: f64 = if right.is_empty() {
                        0.0
                    } else {
                        r[q] * right[n] + r[q + 1] * right[M + n]
                    };
                    x.push(r[w - M + n] - known);
                }
            }
            lu.back(&mut x, M);
            x
        };
        let x = back(&lu, &[]);
        for (n, &v) in PASSIVE.iter().enumerate() {
            for s in 0..NS {
                o.env[s][v] = x[(2 + s) * M + n];
            }
        }
        let mut right = x[..2 * M].to_vec();
        for (j, (b, lu)) in done.iter().enumerate().rev() {
            let k = self.n_core + j;
            let mut left = back(lu, &right);
            if k == self.n_core && self.has_core() {
                for (q, d) in left.drain(..NS * M).enumerate() {
                    o.core[q / M][PASSIVE[q % M]] = d;
                }
            }
            for (q, r) in b.as_chunks::<W>().0.iter().enumerate() {
                for (n, &v) in PASSIVE.iter().enumerate() {
                    o.x[k][q / NG][q % NG][v] = r[4 + n]
                        + r[0] * left[n]
                        + r[1] * left[M + n]
                        + r[2] * right[n]
                        + r[3] * right[M + n];
                }
            }
            right = left;
        }
        Some(())
    }

    /// Rows of the passive species in the core and at its edge, over `[core 2
    /// | left passing 2 | right passing 2 | right sides]`.
    fn passive_core(
        &self,
        f: &Fields,
        fac: &Factors,
        o: &Move,
        rows: &mut Vec<f64>,
    ) {
        const M: usize = PASSIVE.len();
        let pass = [0, 1].map(|s| self.beyond(true, s, f));
        let moves_out = fac.pieces[self.n_core - 1].from_right;
        let bal =
            PASSIVE.map(|v| self.balance(true, v, f, [pass[0][v], pass[1][v]]));
        let burnt = PASSIVE.map(|v| self.burnt(0..self.n_core, v));
        for s in 0..NS {
            if !moves_out[s] {
                let mut r = [0.0; 6 + M];
                r[s] = -1.0;
                r[2 + s] = 1.0;
                rows.extend(r);
            }
            let mut r = [0.0; 6 + M];
            r[..2].copy_from_slice(&bal[0].own[s]);
            r[2 + s] = bal[0].pass[s];
            for (n, &v) in PASSIVE.iter().enumerate() {
                let b = &bal[n];
                let mut d = burnt[n][s]
                    - b.value[s]
                    - b.end[s][0] * o.edge[0]
                    - b.end[s][1] * o.edge[1];
                for k in 0..self.n_core {
                    let w = self.core_weights(k);
                    for i in 0..NG {
                        let pt = &self.tables.sites[k][s][i];
                        let mut a = 0.0;
                        for q in 0..2 {
                            a +=
                                pt.rate_pt[v][q] * o.structure[k][ist(s, i, q)];
                        }
                        for (x, &e) in pt.rate_x[v].iter().zip(&ACTIVE) {
                            a += x * o.core[s][e];
                        }
                        d += w[i] * a;
                    }
                }
                r[6 + n] = d;
            }
            rows.extend(r);
        }
    }

    /// One Newton round on `f`: tables, matrix (unless `reuse`), correction
    /// and damped update.
    ///
    /// # Errors
    /// When a table does not cover a point or the matrix is singular.
    pub fn round(
        &mut self,
        f: &mut Fields,
        reuse: bool,
    ) -> Result<Round, String> {
        let fac = if reuse { self.factors.take() } else { None };
        let clock = Instant::now();
        let renew = self.renew_slopes;
        self.read(f, renew)?;
        let t1 = clock.elapsed().as_secs_f64();
        let fac = match fac {
            Some(v) => v,
            None => self.factor(f).ok_or("singular matrix")?,
        };
        let t2 = clock.elapsed().as_secs_f64();
        let m = self.correction(f, &fac).ok_or("singular transport")?;
        self.factors = Some(fac);
        let r = self.apply(f, &m);
        let t3 = clock.elapsed().as_secs_f64();
        for (o, t) in self.seconds.iter_mut().zip([t1, t2 - t1, t3 - t2]) {
            *o += t;
        }
        r
    }

    fn apply(&mut self, f: &mut Fields, m: &Move) -> Result<Round, String> {
        let mut e: Changes = [0.0; 7];
        let mut lmax = 0.0_f64;
        let mut up = |i: usize, v: f64| {
            // a NaN must not be lost in a maximum
            e[i] = if v.is_finite() {
                e[i].max(v.abs())
            } else {
                f64::INFINITY
            };
        };
        let inner = |k: usize| self.step.kind[k] != Kind::Outer;
        for (k, d) in m.knots.iter().enumerate() {
            for (q, v) in d.iter().enumerate() {
                match q % 4 {
                    0 if k <= self.n_in => up(3, *v),
                    0 => {}
                    c => up(c - 1, *v),
                }
                if q % 4 == 3 {
                    lmax = lmax.max(f.knots[k][q / 4][3].abs());
                }
            }
        }
        for (k, d) in m.structure.iter().enumerate() {
            for (q, v) in d.iter().enumerate() {
                match q % 4 {
                    0 if inner(k) => up(3, *v),
                    0 => {}
                    c => up(c - 1, *v),
                }
            }
        }
        let zones = m.env.iter().chain(&m.core);
        for v in m.x.iter().flatten().flatten().chain(zones).flatten() {
            up(4, *v);
        }
        for s in 0..NS {
            up(5, m.border[B_XS - B_UF + s]);
            up(6, m.border[s] / f.base[s]);
            if self.has_core() {
                up(6, m.edge[s] / f.edge[s]);
            }
        }
        e[2] /= lmax;
        if e.iter().any(|v| !v.is_finite()) {
            return Err("correction is not finite".into());
        }
        let cap = [0.3, 0.3, 0.5, 0.6, 0.1, 0.6, 0.3];
        let damping =
            e.iter().zip(cap).fold(1.0, |a: f64, (e, c)| a.min(c / e));
        let lam = damping;
        let mut held = false;
        for s in 0..NS {
            let mut d = m.border[s];
            if self.step.strip {
                let width = f.base[s] - self.step.ends[self.n_lag - 1][s][0];
                let low = -0.8 * width.max(0.0) / lam;
                held |= d < low;
                d = d.max(low);
            }
            f.base[s] += lam * d;
            let mut d = m.edge[s];
            if self.step.core_strip {
                let width = self.step.ends[self.n_core][s][1] - f.edge[s];
                let high = 0.8 * width.max(0.0) / lam;
                held |= d > high;
                d = d.min(high);
            }
            f.edge[s] += lam * d;
            for (x, d) in f.core[s].iter_mut().zip(m.core[s]) {
                *x += lam * d;
            }
            f.surface[s] += lam * m.border[B_XS - B_UF + s];
            for (x, d) in f.env[s].iter_mut().zip(m.env[s]) {
                *x += lam * d;
            }
        }
        for (k, d) in m.knots.iter().enumerate() {
            for (q, v) in d.iter().enumerate() {
                f.knots[k][q / 4][q % 4] += lam * v;
            }
        }
        for k in 0..m.structure.len() {
            for s in 0..NS {
                for i in 0..NG {
                    let site = &mut f.sites[k][s][i];
                    let d = &m.structure[k][ist(s, i, 0)..][..4];
                    for (y, d) in site.y.iter_mut().zip(d) {
                        *y += lam * d;
                    }
                    let dx = if self.step.kind[k] == Kind::Core {
                        m.core[s]
                    } else if k < self.n_lag {
                        for (x, d) in site.x.iter_mut().zip(m.x[k][s][i]) {
                            *x += lam * d;
                        }
                        m.x[k][s][i]
                    } else {
                        m.env[s]
                    };
                    // the density follows its own partials to the new place
                    let dp = if inner(k) {
                        d[0]
                    } else {
                        let [lo, hi] = self.step.ends[k][s];
                        let z = lo + (hi - lo) * self.rules.c[i];
                        m.border[B_XC - B_UF + s] * (1.0 - z)
                            + m.border[B_XS - B_UF + s] * z
                    };
                    self.tables.sites[k][s][i].follow(lam, dp, d[1], &dx);
                }
            }
        }
        let n = m.knots.len() - 1;
        for s in 0..NS {
            let mut xc = [0.0; NX];
            for (site, w) in m.x[0][s].iter().zip(self.rules.e0) {
                for (o, x) in xc.iter_mut().zip(site) {
                    *o += w * x;
                }
            }
            if self.has_core() {
                xc = m.core[s];
            }
            let (c, b) = (&m.knots[0], &m.knots[self.n_lag]);
            let e = &m.knots[self.n_core];
            let t = &mut self.tables.special[s];
            t[0].follow(lam, c[4 * s], c[4 * s + 1], &xc);
            t[1].follow(lam, b[4 * s], b[4 * s + 1], &m.env[s]);
            t[3].follow(lam, e[4 * s], e[4 * s + 1], &m.core[s]);
            t[2].follow(
                lam,
                m.border[B_XS - B_UF + s],
                m.knots[n][4 * s + 1],
                &m.env[s],
            );
        }
        Ok(Round {
            changes: e,
            damping,
            held,
        })
    }
}
