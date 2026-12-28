// SPDX-License-Identifier: GPL-3.0-or-later
//! One step: prediction, solve, checks, and what the envelope's base does.

use super::{
    shares, Exact, Fields, Kind, March, MathPolicy, Outcome, Shared, Site,
    Solved, Solver, Step, Tables, Values, LS, NG, NS, NX, RATE, STAGE,
};

/// Change of a round below which the composition slopes are read for the
/// last time in a step.
const NEAR: f64 = 1.0e-2;

/// An abundance further below zero than this fails its step. Small negative
/// values are allowed: three points a piece cannot follow a front steeper
/// than the piece without passing zero, and cutting them off would make
/// matter out of nothing. The tables read them as zero and go on linearly.
const LEAST_ABUNDANCE: f64 = 1.0e-4;

impl March<'_> {
    fn prepare(&self) -> (Step, Vec<f64>) {
        let (a0, n) = (self.cores(), self.layered());
        let kn = self.next_knots();
        let ends: Vec<[[f64; 2]; NS]> = self
            .pieces
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let [a, b] = p.span;
                if k < a0 || k >= n {
                    return [[a, b]; NS];
                }
                let k = k - a0;
                STAGE.map(|c| [a + (kn[k] - a) * c, b + (kn[k + 1] - b) * c])
            })
            .collect();
        let least: Vec<f64> = self.pieces[..n]
            .iter()
            .map(|p| p.now.sites.iter().fold(f64::MAX, |a, s| a.min(s.x[0])))
            .collect();
        let foot = self.set.foot * self.shared.env[0];
        let upstream = (0..self.pieces.len())
            .map(|k| {
                let near = k.max(a0 + 1) - 1..(k + 2).min(n);
                (a0..n).contains(&k) && least[near].iter().any(|h| *h < foot)
            })
            .collect();
        let step = Step {
            h: self.h,
            h_heat: if self.still { f64::INFINITY } else { self.h },
            kind: self.pieces.iter().map(|p| p.kind).collect(),
            ends0: self.pieces.iter().map(|p| p.span).collect(),
            ends,
            upstream,
            start: self.pieces.iter().map(|p| self.start(p)).collect(),
            start_x: self
                .pieces
                .iter()
                .map(|p| std::array::from_fn(|i| p.now.sites[i].x))
                .collect(),
            base0: self.shared.base,
            env0: self.shared.env,
            edge0: self.shared.edge,
            core0: self.shared.core,
            junction: self.junction,
            strip: self.strip,
            core_strip: self.core_strip,
        };
        (step, kn)
    }

    /// Fields at the stages, carried on at the last step's rates.
    fn predict(&self) -> Fields {
        let mixed = self.mixed();
        let nin = self.inner();
        let n = self.pieces.len();
        let mut f = Fields {
            knots: vec![[[0.0; 4]; NS]; n + 1],
            sites: vec![Default::default(); n],
            surface: [0.0; NS],
            base: [self.shared.base; NS],
            env: [self.shared.env; NS],
            edge: [self.shared.edge; NS],
            core: [self.shared.core; NS],
        };
        for (s, c) in STAGE.into_iter().enumerate() {
            let g = self
                .shared
                .zip(&self.shared_rate, |a, r| a + c * self.h * r);
            f.surface[s] = g.surface;
            f.edge[s] = g.edge.max(0.5 * self.shared.edge);
            for (x, (v, x0)) in f.core[s]
                .iter_mut()
                .zip(g.core.into_iter().zip(self.shared.core))
            {
                *x = v.max(0.3 * x0);
            }
            if mixed {
                f.base[s] = g.base;
                f.env[s] = g.env;
            }
            for (k, p) in self.pieces.iter().enumerate() {
                let v = p.now.zip(&p.rate, |a, r| a + c * self.h * r);
                if k != nin {
                    f.knots[k][s] = v.ends[0];
                }
                if k + 1 == nin || k + 1 == n {
                    f.knots[k + 1][s] = v.ends[1];
                }
                for i in 0..NG {
                    let mut q = v.sites[i];
                    for (x, x0) in q.x.iter_mut().zip(p.now.sites[i].x) {
                        *x = x.max(x0.min(0.3 * x0));
                    }
                    f.sites[k][s][i] = q;
                }
            }
        }
        if let Some((h, seed, at)) = &self.seed {
            if *at == self.tally.steps {
                self.reseed(*h, seed, &mut f);
            }
        }
        f
    }

    /// Starts from the solve that had no strip yet, read at this step's
    /// stage times; the strip begins uniform. A strip of the envelope is the
    /// last layered piece, one of the core the first.
    fn reseed(&self, h: f64, seed: &Fields, f: &mut Fields) {
        let core = seed.sites.len() + 1 == self.pieces.len()
            && self.core_strip
            && self.pieces[self.cores()].span[0]
                >= self.pieces[self.cores()].span[1];
        let strip = if core {
            self.cores()
        } else {
            self.layered() - 1
        };
        // the knot that is new, and the one it copies
        let (fresh, same) = if core {
            (strip + 1, strip)
        } else {
            (strip, strip + 1)
        };
        let nin = self.inner();
        let nodes = [0.0, STAGE[0], STAGE[1]];
        let was = |k: usize, new: usize| if k < new { k } else { k - 1 };
        let now = &self.shared;
        let mut most = 0.0_f64;
        for (s, c) in STAGE.into_iter().enumerate() {
            let t = c * self.h / h;
            let w: [f64; 3] = std::array::from_fn(|j| {
                (0..3)
                    .filter(|k| *k != j)
                    .map(|k| (t - nodes[k]) / (nodes[j] - nodes[k]))
                    .product()
            });
            let mix = |a: f64, b: f64, c: f64| w[0] * a + w[1] * b + w[2] * c;
            f.surface[s] = mix(now.surface, seed.surface[0], seed.surface[1]);
            f.base[s] = mix(now.base, seed.base[0], seed.base[1]);
            f.edge[s] = mix(now.edge, seed.edge[0], seed.edge[1]);
            let (v, v0, sign) = if core {
                (&mut f.edge[s], now.edge, -1.0)
            } else {
                (&mut f.base[s], now.base, 1.0)
            };
            most = most.max(sign * (*v - v0));
            *v = v0 + sign * most.max(c * 1e-7 * v0);
            for v in 0..NX {
                f.env[s][v] = mix(now.env[v], seed.env[0][v], seed.env[1][v]);
                f.core[s][v] =
                    mix(now.core[v], seed.core[0][v], seed.core[1][v]);
            }
            for k in (0..=self.pieces.len()).filter(|k| *k != fresh) {
                let y0 = if k == nin || k == self.pieces.len() {
                    self.pieces[k - 1].now.ends[1]
                } else {
                    self.pieces[k].now.ends[0]
                };
                let q = &seed.knots[was(k, fresh)];
                f.knots[k][s] =
                    std::array::from_fn(|v| mix(y0[v], q[0][v], q[1][v]));
            }
            for k in (0..self.pieces.len()).filter(|k| *k != strip) {
                for i in 0..NG {
                    let a = &self.pieces[k].now.sites[i];
                    let q = &seed.sites[was(k, strip)];
                    f.sites[k][s][i] = Site {
                        y: std::array::from_fn(|v| {
                            mix(a.y[v], q[0][i].y[v], q[1][i].y[v])
                        }),
                        x: std::array::from_fn(|v| {
                            mix(a.x[v], q[0][i].x[v], q[1][i].x[v])
                        }),
                    };
                }
            }
            let y = f.knots[same][s];
            f.knots[fresh][s] = y;
            let x = if core { f.core[s] } else { f.env[s] };
            f.sites[strip][s] = [Site { y, x }; NG];
        }
    }

    fn solve(&mut self) -> Result<(Solved, Vec<f64>), String> {
        let (step, kn) = self.prepare();
        let mut f = self.predict();
        let n = step.kind.len();
        let nin = self.inner();
        let mut t = Tables {
            sites: vec![Default::default(); n],
            special: Default::default(),
        };
        for s in 0..NS {
            for k in 0..n {
                for i in 0..NG {
                    let q = &f.sites[k][s][i];
                    let p = if step.kind[k] == Kind::Outer {
                        let [lo, hi] = step.ends[k][s];
                        let xc = f.knots[nin][s][0];
                        xc + (lo + (hi - lo) * self.rules.c[i])
                            * (f.surface[s] - xc)
                    } else {
                        q.y[0]
                    };
                    t.sites[k][s][i] = self.recall(p, q.y[1], &q.x);
                }
            }
            let y = f.knots[0][s];
            t.special[s][0] = self.recall(y[0], y[1], &f.sites[0][s][0].x);
            let y = f.knots[self.layered()][s];
            t.special[s][1] = self.recall(y[0], y[1], &f.env[s]);
            let y = f.knots[n][s];
            t.special[s][2] = self.recall(f.surface[s], y[1], &f.env[s]);
            if self.cores() > 0 {
                let y = f.knots[self.cores()][s];
                t.special[s][3] = self.recall(y[0], y[1], &f.core[s]);
            }
        }
        let mut s = Solver::new(self.phys, self.body, &step, t)?;
        // new composition slopes at the start and again close to the end
        let mut late = false;
        let mut out = Err("no convergence".to_string());
        let (mut good, mut last) = (false, f64::INFINITY);
        for _ in 0..self.set.rounds {
            let used = good;
            let near = last < NEAR;
            s.renew_slopes = self.set.slopes_every_round
                || last.is_infinite()
                || (near && !late);
            late |= near;
            self.tally.rounds[usize::from(used)] += 1;
            match s.round(&mut f, used) {
                Err(e) => {
                    out = Err(e);
                    break;
                }
                Ok(r) => {
                    let e = r.largest();
                    let full = r.damping >= 1.0 && !r.held;
                    good =
                        full && e < self.set.reuse && (!used || e < 0.3 * last);
                    last = e;
                    if full && e < self.set.tolerance && late {
                        out = Ok(());
                        break;
                    }
                }
            }
        }
        for (a, b) in self.tally.seconds.iter_mut().zip(s.seconds) {
            *a += b;
        }
        self.tally.calls[0] += s.scratch.full_calls;
        self.tally.calls[1] += s.scratch.slope_calls;
        let tables = s.tables;
        out?;
        let mut burnt = 0.0;
        for k in 0..self.layered() {
            for (s, w) in [0.75, 0.25].into_iter().enumerate() {
                let [a, b] = self.ends_at(k, s, &step.ends, &f);
                let m = shares(&self.rules, a, b);
                for i in 0..NG {
                    burnt += self.h * w * m[i] * tables.sites[k][s][i].rate[0];
                }
            }
        }
        let ends = step.ends;
        Ok((
            Solved {
                fields: f,
                tables,
                ends,
                burnt,
            },
            kn,
        ))
    }

    /// Ends of a core or layered piece at stage `s` of a solve.
    fn ends_at(
        &self,
        k: usize,
        s: usize,
        ends: &[[[f64; 2]; NS]],
        f: &Fields,
    ) -> [f64; 2] {
        let [mut a, mut b] = ends[k][s];
        let first = self.cores();
        if k < first {
            return [a * f.edge[s], b * f.edge[s]];
        }
        if first > 0 && k == first {
            a = f.edge[s];
        }
        if self.mixed() && k + 1 == self.layered() {
            b = f.base[s];
        }
        [a, b]
    }

    /// Largest change over the step: of the surface luminosity, and of
    /// `ln P`, `ln T` and half the hydrogen at the points, each counted as
    /// the smaller of the change in the moving piece and at a fixed place.
    fn change(&self, s: &Solved) -> f64 {
        let f = &s.fields;
        let e = NS - 1;
        let p = self.profile();
        let n = self.layered();
        let end = self.pieces.len();
        let l0 = self.pieces[end - 1].now.ends[1][3];
        let mut o = Exact::ln(f.knots[end][e][3] / l0).abs();
        if self.cores() > 0 {
            // the core's hydrogen has limits of its own
            let x = self.shared.core[0];
            let d = (f.core[e][0] - x).abs() * self.set.change;
            let [most, share] = self.set.core_change;
            o = o.max(d / most).max(d / (share * x));
            let part = |u: f64| u * u.sqrt();
            let m = part(self.shared.edge);
            let d = (part(f.edge[e]) - m).abs() * self.set.change;
            let [share, floor] = self.set.core_resize;
            o = o.max(d / (share * (m + floor)));
        }
        for k in 0..n {
            let [a, b] = self.ends_at(k, e, &s.ends, f);
            let core = k < self.cores();
            for i in 0..NG {
                let u = a + (b - a) * self.rules.c[i];
                let (q, was) =
                    (&f.sites[k][e][i], &self.pieces[k].now.sites[i]);
                let j = p.u.partition_point(|v| *v <= u);
                let at = |get: &dyn Fn(usize) -> f64| {
                    if j == 0 {
                        get(0)
                    } else if j == p.u.len() {
                        get(j - 1)
                    } else {
                        let t = (u - p.u[j - 1]) / (p.u[j] - p.u[j - 1]);
                        get(j - 1) + t * (get(j) - get(j - 1))
                    }
                };
                for v in 0..2 {
                    let d = (q.y[v] - was.y[v])
                        .abs()
                        .min((q.y[v] - at(&|j| p.y[j][v])).abs());
                    o = o.max(d);
                }
                if core {
                    continue;
                }
                let d = (q.x[0] - was.x[0])
                    .abs()
                    .min((q.x[0] - at(&|j| p.h[j])).abs());
                o = o.max(0.5 * d);
            }
        }
        o
    }

    /// Finds the star at rest with the composition it has: no heat from
    /// contraction, no burning of matter, the edge of the core where it is
    /// neutral. Counts as a step. The first step after it is set by the fuel
    /// left.
    ///
    /// # Errors
    /// When there is no such star near the start.
    pub fn settle(&mut self) -> Result<(), String> {
        const ROUNDS: usize = 60;
        let rounds = std::mem::replace(&mut self.set.rounds, ROUNDS);
        self.still = true;
        self.h = 1.0;
        self.h_last = 1.0;
        let age = self.age;
        for _ in 0..3 {
            // each solve places the pieces better for the next
            let solved = self.solve();
            let (s, kn) = match solved {
                Ok(v) => v,
                Err(e) => return Err(format!("no star at rest: {e}")),
            };
            self.keep(&s, &kn);
            self.age = age;
            let none = |_: f64, _: f64| 0.0;
            for p in &mut self.pieces {
                p.rate = p.rate.zip(&p.rate, none);
            }
            self.shared_rate = self.shared_rate.zip(&self.shared_rate, none);
            let outer = self.pieces.len() - self.inner();
            self.place_outer(0.5, outer)?;
            self.wanted = [Vec::new(), self.wanted_knots()];
            self.rebalance()?;
        }
        self.still = false;
        self.set.rounds = rounds;
        self.tally.burnt = 0.0;
        let part = |u: f64| u * u.sqrt();
        let e = self.pieces[self.pieces.len() - 1].now.ends[1];
        let fuel = if self.cores() > 0 {
            part(self.shared.edge) * self.shared.core[0]
        } else {
            self.total(0)
        };
        // heat of hydrogen burning, erg/g
        self.h = 0.002 * fuel * 6.4e18 / (e[3] * LS);
        self.h_last = self.h;
        Ok(())
    }

    /// Tries one step.
    ///
    /// # Errors
    /// When the outer layers cannot be placed after a kept step.
    pub fn advance(&mut self) -> Result<Outcome, String> {
        let fail = |m: &mut Self, e: String| {
            m.tally.failed += 1;
            m.h /= 3.0;
            Ok(Outcome::Failed(e))
        };
        let (s, kn) = match self.solve() {
            Ok(v) => v,
            Err(e) => return fail(self, e),
        };
        if let Some(why) = self.zone_events(&s)? {
            return match why {
                Ok(why) => Ok(Outcome::Again(why)),
                Err(e) => fail(self, e),
            };
        }
        let ch = self.change(&s);
        if ch > 3.0 * self.set.change {
            return fail(self, format!("change {ch:.2} too large"));
        }
        let low = s.lowest_abundance();
        if low < -LEAST_ABUNDANCE {
            return fail(self, format!("abundance {low:.1e} below zero"));
        }
        if self.mixed() && s.fields.base.iter().any(|b| *b >= self.junction) {
            return Err("the base of the envelope passed the junction, which \
                        this solver cannot move"
                .into());
        }
        self.keep(&s, &kn);
        let edge = self.shared.edge;
        if self.cores() > 0 {
            if self.shared.core[0] < self.set.core_end
                || edge * edge.sqrt() < self.set.core_least[0]
            {
                self.end_core();
            }
        } else {
            self.start_core(&s)?;
            if self.cores() == 0 && !self.mixed() {
                self.start_envelope(&s)?;
            }
        }
        let outer = self.pieces.len() - self.inner();
        self.place_outer(0.5, outer)?;
        let born = |s: &(f64, Fields, usize)| s.2 + 1 == self.tally.steps;
        if self.seed.as_ref().is_some_and(born) {
            // a new strip changes the scales of the measure at once, which
            // is no motion to carry on
            self.renew_wanted();
        } else {
            self.wanted[0] = std::mem::take(&mut self.wanted[1]);
            self.wanted[1] = self.wanted_knots();
        }
        self.free_pins();
        self.rebalance()?;
        self.h_last = self.h;
        self.lengths.push(self.h);
        if self.lengths.len() > 6 {
            self.lengths.remove(0);
        }
        // where change speeds up, the next step should see it coming
        let speed = ch / self.h;
        let ahead = (self.speed / speed).clamp(0.5, 1.0);
        self.speed = speed;
        self.h *= (self.set.change / ch * ahead).clamp(0.3, 3.0);
        if let Some(h) = self.resume.take() {
            // a step cut short at a turn says nothing about the next one
            self.h = self.h.max(0.7 * h);
        }
        Ok(Outcome::Kept(ch))
    }

    fn keep(&mut self, s: &Solved, kn: &[f64]) {
        let e = NS - 1;
        let f = &s.fields;
        let (h, nin, n) = (self.h, self.inner(), self.layered());
        let (mixed, first) = (self.mixed(), self.cores());
        let rate = RATE[e];
        let mut pool = Vec::with_capacity(self.pieces.len() * NG);
        for k in 0..self.pieces.len() {
            let get = |s: usize| {
                let mut a = f.knots[k][s];
                if k == nin {
                    a[0] = self.junction;
                }
                Values {
                    ends: [a, f.knots[k + 1][s]],
                    sites: f.sites[k][s],
                }
            };
            let mut v = [get(0), get(1)];
            if k < first || k >= n {
                for (s, v) in v.iter_mut().enumerate() {
                    for q in &mut v.sites {
                        q.x = if k < first { f.core[s] } else { f.env[s] };
                    }
                }
            }
            let p = &mut self.pieces[k];
            let d0 = v[0].zip(&p.now, |a, b| rate[0] * (a - b) / h);
            let d1 = v[1].zip(&p.now, |a, b| rate[1] * (a - b) / h);
            p.rate = d0.zip(&d1, |a, b| a + b);
            p.now = v[1];
            if (first..n).contains(&k) {
                p.span = [kn[k - first], kn[k - first + 1]];
            }
        }
        let g = |s: usize| Shared {
            surface: f.surface[s],
            base: f.base[s],
            env: f.env[s],
            edge: f.edge[s],
            core: f.core[s],
        };
        let was = self.shared;
        let d0 = g(0).zip(&was, |a, b| rate[0] * (a - b) / h);
        let d1 = g(1).zip(&was, |a, b| rate[1] * (a - b) / h);
        self.shared_rate = d0.zip(&d1, |a, b| a + b);
        self.shared = g(1);
        if mixed {
            self.pieces[n - 1].span[1] = self.shared.base;
        }
        if first > 0 {
            self.pieces[first].span[0] = self.shared.edge;
            // a core that grows again will leave a new knot at its next turn
            self.core_strip &= self.shared.edge < was.edge;
        }
        for (k, p) in self.pieces.iter().enumerate() {
            for ((z, q), t) in self
                .start(p)
                .iter()
                .zip(&p.now.sites)
                .zip(&s.tables.sites[k][e])
            {
                pool.push((z[0], z[1], q.x, t.clone()));
            }
        }
        self.pool = pool;
        self.age += h;
        self.tally.steps += 1;
        self.tally.burnt += s.burnt;
    }
}
