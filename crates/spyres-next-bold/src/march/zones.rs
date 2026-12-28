// SPDX-License-Identifier: GPL-3.0-or-later
//! What the ends of the mixed zones do between steps, and the pieces that
//! are added, joined and moved for it.

use super::{
    ends, even, f64_of, interp, shares, through_all, through_points, Elim,
    Heat, Kind, March, Piece, Range, Site, Solved, Values, NG, NS, NX, STAGE,
};

/// Gauss rule with four points on `[0, 1]`: places and weights.
const G4: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.173_927_422_568_726_9),
    (0.330_009_478_207_571_9, 0.326_072_577_431_273_1),
    (0.669_990_521_792_428_1, 0.326_072_577_431_273_1),
    (0.930_568_155_797_026_3, 0.173_927_422_568_726_9),
];

impl March<'_> {
    /// Looks for what the ends of the mixed zones did in a solve: `None`
    /// when the step can stand, a reason to take it again after a change to
    /// the pieces, or a failure.
    #[allow(clippy::type_complexity)]
    pub(super) fn zone_events(
        &mut self,
        s: &Solved,
    ) -> Result<Option<Result<&'static str, String>>, String> {
        let n = self.layered();
        let first = self.cores();
        let base = s.fields.base;
        if first > 0 {
            let edge = s.fields.edge;
            let e0 = self.shared.edge;
            let right = &s.ends[first];
            if edge[0].max(edge[1]) >= right[0][1].min(right[1][1]) {
                let g = self.segments();
                let [a, b] = self.pieces[first].span;
                // a growing core takes a last piece before a pinned knot,
                // and a thin one anywhere
                let grows = e0 < edge[0] && edge[0] < edge[1];
                if grows
                    && first + 1 < n
                    && (b - a < 0.2 * e0 || (g.len() > 1 && g[0].len() == 1))
                {
                    self.tally.redone += 1;
                    self.absorb_strip();
                    return Ok(Some(Ok("the core regrows over its strip")));
                }
                return Ok(Some(Err("core edge passed a knot".into())));
            }
            if let (false, Some(t)) = (
                self.core_strip,
                withdraws(-e0, edge.map(|e| -e), SMALL * e0),
            ) {
                self.tally.redone += 1;
                if t < 1.0 && self.tally.steps > 0 {
                    self.resume = self.resume.or(Some(self.h));
                    self.h *= t;
                    return Ok(Some(Ok("core edge turns in the step")));
                }
                self.add_core_strip((edge[1] - e0) / self.h);
                self.seed = Some((self.h, s.fields.clone(), self.tally.steps));
                return Ok(Some(Ok("core edge moves in: strip added")));
            }
        }
        if self.mixed() {
            let low = base[0].min(base[1]);
            let alone = self.segments().last().is_some_and(|g| g.len() == 1);
            if self.strip && alone && low <= self.pieces[n - 1].span[0] {
                self.tally.redone += 1;
                self.merge(n - 2)?;
                self.strip = false;
                self.renew_wanted();
                return Ok(Some(Ok("base sinks through its strip")));
            }
            if low <= s.ends[n - 1][0][0].max(s.ends[n - 1][1][0]) {
                return Ok(Some(Err("base passed a knot".into())));
            }
            let b0 = self.shared.base;
            if let (false, Some(t)) =
                (self.strip, withdraws(b0, base, SMALL * b0))
            {
                self.tally.redone += 1;
                if t < 1.0 {
                    self.resume = self.resume.or(Some(self.h));
                    self.h *= t;
                    return Ok(Some(Ok("base turns in the step")));
                }
                self.add_strip((base[1] - b0) / self.h);
                self.seed = Some((self.h, s.fields.clone(), self.tally.steps));
                return Ok(Some(Ok("strip added")));
            }
        }
        Ok(None)
    }

    /// The envelope begins to withdraw: a piece of no width yet between its
    /// deepest reach, from now on a fixed knot, and its base.
    fn add_strip(&mut self, rate: f64) {
        let n = self.layered();
        let next = self.pieces[n];
        let fill = |v: &Values, x: [f64; NX]| {
            let y = v.ends[0];
            Values {
                ends: [y; 2],
                sites: [Site { y, x }; NG],
            }
        };
        let base = self.shared.base;
        self.pieces.insert(
            n,
            Piece {
                kind: Kind::Layered,
                span: [base; 2],
                pinned: true,
                now: fill(&next.now, self.shared.env),
                rate: fill(&next.rate, self.shared_rate.env),
            },
        );
        self.strip = true;
        self.shared_rate.base = rate.max(1e-6 * base / self.h);
        self.renew_wanted();
    }

    /// The core begins to withdraw: its farthest reach becomes a pinned
    /// knot, with a piece of no width yet between it and the edge.
    fn add_core_strip(&mut self, rate: f64) {
        let k = self.cores();
        let next = self.pieces[k];
        let fill = |v: &Values, x: [f64; NX]| {
            let y = v.ends[0];
            Values {
                ends: [y; 2],
                sites: [Site { y, x }; NG],
            }
        };
        let edge = self.shared.edge;
        self.pieces[k].pinned = true;
        self.pieces.insert(
            k,
            Piece {
                kind: Kind::Layered,
                span: [edge; 2],
                pinned: false,
                now: fill(&next.now, self.shared.core),
                rate: fill(&next.rate, self.shared_rate.core),
            },
        );
        self.core_strip = true;
        self.shared_rate.edge = rate.min(-1e-6 * edge / self.h);
        self.renew_wanted();
    }

    /// The core grows over all it had left behind: that piece joins the
    /// core, every species keeping its mass.
    fn absorb_strip(&mut self) {
        let k = self.cores();
        let p = self.pieces.remove(k);
        let part = |u: f64| u * u.sqrt();
        let (m0, m1) = (part(self.shared.edge), part(p.span[1]));
        for v in 0..NX {
            self.shared.core[v] =
                (m0 * self.shared.core[v] + self.held(&p, v)) / m1;
        }
        self.shared.edge = p.span[1];
        self.shared_rate.edge = 0.0;
        let last = &mut self.pieces[k - 1];
        last.now.ends[1] = p.now.ends[1];
        last.rate.ends[1] = p.rate.ends[1];
        let x = self.shared.core;
        for p in &mut self.pieces[..k] {
            for q in &mut p.now.sites {
                q.x = x;
            }
        }
        if self.pieces[k].pinned {
            self.pieces[k].pinned = false;
            self.core_strip = false;
        }
        self.renew_wanted();
    }

    /// Hydrogen in the core is gone: its pieces become ordinary matter.
    pub(super) fn end_core(&mut self) {
        let k = self.cores();
        let edge = self.shared.edge;
        for p in &mut self.pieces[..k] {
            p.kind = Kind::Layered;
            p.span = p.span.map(|v| v * edge);
        }
        self.pieces[k - 1].span[1] = edge;
        self.pieces[k].span[0] = edge;
        self.shared.edge = 0.0;
        self.shared.core = [0.0; NX];
        self.shared_rate.edge = 0.0;
        self.shared_rate.core = [0.0; NX];
        self.core_strip = false;
        self.renew_wanted();
    }

    /// Where the matter from the centre outward has become unstable while
    /// it still holds hydrogen, those pieces become a mixed core, out to
    /// where their mixture is neutral.
    ///
    /// # Errors
    /// When the tables cannot be read.
    pub(super) fn start_core(&mut self, s: &Solved) -> Result<(), String> {
        const PIECES: usize = 4;
        // hydrogen below this feeds no convection
        const GONE: f64 = 1.0e-6;
        let e = NS - 1;
        let excess = |k: usize, i: usize| {
            let p = &self.pieces[k];
            let t = &s.tables.sites[k][e][i];
            let u = p.span[0] + (p.span[1] - p.span[0]) * self.rules.c[i];
            let y = p.now.sites[i].y;
            let y = [y[0], y[1], u, y[2], y[3]];
            self.body.slopes(&t.q[..6], y, Heat::Radiative).excess
        };
        let left = self.pieces[0].now.sites[0].x[0];
        if left < GONE && excess(0, 0) > 0.0 {
            return Err("the centre convects without hydrogen: helium burns \
                        there, and this solver has no helium cores"
                .into());
        }
        if left < 10.0 * self.set.core_end {
            return Ok(());
        }
        let unstable = |k: usize| (0..NG).all(|i| excess(k, i) > 0.0);
        // not into matter of another composition
        let stop = self.segments()[0].end.min(self.layered() - 1);
        let mut n = (0..stop).take_while(|k| unstable(*k)).count();
        if n == 0 {
            return Ok(());
        }
        let mixture = |m: &Self, n: usize| -> [f64; NX] {
            let edge = m.pieces[n - 1].span[1];
            std::array::from_fn(|v| {
                m.pieces[..n].iter().map(|p| m.held(p, v)).sum::<f64>()
                    / (edge * edge.sqrt())
            })
        };
        // on into the pieces that are unstable in part, or once mixed
        while n < stop {
            let x = mixture(self, n);
            let share = self.neutral(n, &x)?;
            if share < 0.95 {
                if share > 0.05 {
                    self.cut(n, share);
                    n += 1;
                }
                break;
            }
            n += 1;
        }
        let edge = self.pieces[n - 1].span[1];
        if edge * edge.sqrt() < self.set.core_least[1] {
            return Ok(());
        }
        while n < PIECES {
            let wide = |k: &usize| {
                let [a, b] = self.pieces[*k].span;
                b - a
            };
            let k = (0..n).max_by(|a, b| wide(a).total_cmp(&wide(b)));
            self.cut(k.unwrap_or(0), 0.5);
            n += 1;
        }
        let x = mixture(self, n);
        for p in &mut self.pieces[..n] {
            p.kind = Kind::Core;
            p.span = p.span.map(|u| u / edge);
            for q in &mut p.now.sites {
                q.x = x;
            }
        }
        self.pieces[n - 1].span[1] = 1.0;
        self.shared.core = x;
        self.shared.edge = edge;
        self.shared_rate.core = [0.0; NX];
        self.shared_rate.edge = 0.0;
        self.core_strip = false;
        self.renew_wanted();
        Ok(())
    }

    /// Share of layered piece `k`, from its left end, over which matter of
    /// composition `x` would be unstable there.
    fn neutral(&mut self, k: usize, x: &[f64; NX]) -> Result<f64, String> {
        const FINE: usize = 20;
        let p = self.pieces[k];
        let [a, b] = p.span;
        let mut last = (0.0, 0.0);
        for j in 0..=FINE {
            let t = f64_of(j) / f64_of(FINE);
            let y = p.now.structure(&through_all(&self.rules, t));
            let mut pt = self.recall(y[0], y[1], x);
            self.phys
                .gas_point(y[0], y[1], x, &mut self.scratch, &mut pt)?;
            let y = [y[0], y[1], a + (b - a) * t, y[2], y[3]];
            let d = self.body.slopes(&pt.q[..6], y, Heat::Radiative).excess;
            if d <= 0.0 {
                let (t0, d0) = last;
                let on = if j == 0 { 0.0 } else { d0 / (d0 - d) };
                return Ok(t0 + (t - t0) * on);
            }
            last = (t, d);
        }
        Ok(1.0)
    }

    /// Lets a pinned knot go when the composition no longer jumps there.
    pub(super) fn free_pins(&mut self) {
        const JUMP: f64 = 5.0e-3;
        let (first, n) = (self.cores(), self.layered());
        for k in first + 1..n {
            let (a, b) = (&self.pieces[k - 1], &self.pieces[k]);
            let wide = |p: &Piece| p.span[1] - p.span[0] > 1.0e-3;
            if !b.pinned || !wide(a) || !wide(b) {
                continue;
            }
            let (left, right) = ends(&self.rules, false);
            let jump = (0..NX)
                .map(|v| {
                    let at = |p: &Piece, w: [f64; NG]| -> f64 {
                        (0..NG).map(|i| w[i] * p.now.sites[i].x[v]).sum()
                    };
                    (at(a, right) - at(b, left)).abs()
                })
                .fold(0.0, f64::max);
            if jump < JUMP {
                self.pieces[k].pinned = false;
                self.renew_wanted();
            }
        }
    }

    /// Moves a piece from the segment that needs its pieces least to the one
    /// that needs more.
    pub(super) fn rebalance(&mut self) -> Result<(), String> {
        const WORTH: f64 = 1.5;
        for _ in 0..2 {
            let seg = self.segments();
            if seg.len() < 2 {
                return Ok(());
            }
            let [u, cu] = self.measure();
            let load = |k: usize| {
                let [a, b] = self.pieces[k].span;
                interp(b, &u, &cu) - interp(a, &u, &cu)
            };
            let mean = |g: &Range<usize>, n: usize| {
                g.clone().map(load).sum::<f64>() / f64_of(n)
            };
            // the halves must stay wide against what a growing mixed zone
            // takes in a step; behind one that withdraws they only widen
            let step = self.h_last.max(self.h)
                * self.shared_rate.edge.max(-self.shared_rate.base).max(0.0);
            let wide = |k: usize| {
                let [a, b] = self.pieces[k].span;
                b - a > (3.0 * step).max(2.0e-3)
            };
            let full = seg
                .iter()
                .filter(|g| (*g).clone().any(wide))
                .max_by(|a, b| mean(a, a.len()).total_cmp(&mean(b, b.len())));
            let idle = seg.iter().filter(|g| g.len() > 2).min_by(|a, b| {
                mean(a, a.len() - 1).total_cmp(&mean(b, b.len() - 1))
            });
            let (Some(full), Some(idle)) = (full, idle) else {
                return Ok(());
            };
            if full == idle
                || mean(full, full.len()) < WORTH * mean(idle, idle.len() - 1)
            {
                return Ok(());
            }
            let of = |a: &usize, b: &usize| load(*a).total_cmp(&load(*b));
            let Some(cut) = full.clone().filter(|k| wide(*k)).max_by(of) else {
                return Ok(());
            };
            let Some(join) = (idle.start..idle.end - 1).min_by(|a, b| {
                (load(*a) + load(a + 1)).total_cmp(&(load(*b) + load(b + 1)))
            }) else {
                return Ok(());
            };
            self.merge(join)?;
            self.cut(if cut > join { cut - 1 } else { cut }, 0.5);
            self.tally.moved += 1;
            self.renew_wanted();
        }
        Ok(())
    }

    /// Cuts layered piece `k` at this share of its width; the fields are
    /// only read anew, and every species keeps its mass.
    fn cut(&mut self, k: usize, share: f64) {
        let p = self.pieces[k];
        let r = &self.rules;
        let [a, b] = p.span;
        let mut new: [Piece; 2] = std::array::from_fn(|j| {
            let at = |t: f64| {
                if j == 0 {
                    share * t
                } else {
                    share + (1.0 - share) * t
                }
            };
            let half = |v: &Values| Values {
                ends: [0.0, 1.0].map(|t| v.structure(&through_all(r, at(t)))),
                sites: r.c.map(|c| Site {
                    y: v.structure(&through_all(r, at(c))),
                    x: v.mixture(&through_points(r, at(c))),
                }),
            };
            Piece {
                kind: Kind::Layered,
                span: [0.0, 1.0].map(|t| a + (b - a) * at(t)),
                pinned: j == 0 && p.pinned,
                now: half(&p.now),
                rate: half(&p.rate),
            }
        });
        new[1].span[1] = b;
        new[0].now.ends[0] = p.now.ends[0];
        new[1].now.ends[1] = p.now.ends[1];
        let part = |u: f64| u * u.sqrt();
        for v in 0..NX {
            let miss = self.held(&p, v)
                - self.held(&new[0], v)
                - self.held(&new[1], v);
            let d = miss / (part(b) - part(a));
            for q in new.iter_mut().flat_map(|p| &mut p.now.sites) {
                q.x[v] += d;
            }
        }
        self.pieces.splice(k..=k, new);
    }

    /// Joins layered pieces `k` and `k + 1`, every species keeping its mass.
    fn merge(&mut self, k: usize) -> Result<(), String> {
        let r = &self.rules;
        let (p, q) = (self.pieces[k], self.pieces[k + 1]);
        let ([a, b], c) = (p.span, q.span[1]);
        let read = |x: f64, rate: bool| {
            let get = |p: &Piece| if rate { p.rate } else { p.now };
            if x <= b {
                get(&p).structure(&through_all(r, (x - a) / (b - a)))
            } else {
                get(&q).structure(&through_all(r, (x - b) / (c - b)))
            }
        };
        // least squares over mass, sampled at Gauss points of both parts
        let mut m = vec![0.0; NG * NG];
        let mut rhs = vec![0.0; NG * 2 * NX];
        for (o, lo, hi) in [(&p, a, b), (&q, b, c)] {
            for (g, w) in G4 {
                let z = lo + (hi - lo) * g;
                let w = w * (hi - lo) * z.sqrt();
                let bn = through_points(r, (z - a) / (c - a));
                let wo = through_points(r, g);
                let v = [o.now.mixture(&wo), o.rate.mixture(&wo)];
                for i in 0..NG {
                    for j in 0..NG {
                        m[i * NG + j] += w * bn[i] * bn[j];
                    }
                    for (n, x) in v.iter().flatten().enumerate() {
                        rhs[i * 2 * NX + n] += w * bn[i] * x;
                    }
                }
            }
        }
        Elim::new(m, NG, NG)
            .ok_or("strip projection")?
            .solve(&mut rhs, 2 * NX);
        let (m0, m1) = (shares(r, a, b), shares(r, b, c));
        let m = shares(r, a, c);
        let all: f64 = m.iter().sum();
        let mut x = [[[0.0; NX]; NG]; 2];
        for (i, row) in rhs.as_chunks::<{ 2 * NX }>().0.iter().enumerate() {
            x[0][i].copy_from_slice(&row[..NX]);
            x[1][i].copy_from_slice(&row[NX..]);
        }
        for v in 0..NX {
            let mut miss = 0.0;
            for i in 0..NG {
                miss += m0[i] * p.now.sites[i].x[v]
                    + m1[i] * q.now.sites[i].x[v]
                    - m[i] * x[0][i][v];
            }
            for x in &mut x[0] {
                x[v] += miss / all;
            }
        }
        let made = |rate: bool| Values {
            ends: [read(a, rate), read(c, rate)],
            sites: std::array::from_fn(|i| Site {
                y: read(a + (c - a) * r.c[i], rate),
                x: x[usize::from(rate)][i],
            }),
        };
        self.pieces[k] = Piece {
            kind: Kind::Layered,
            span: [a, c],
            pinned: p.pinned,
            now: made(false),
            rate: made(true),
        };
        self.pieces.remove(k + 1);
        Ok(())
    }

    /// Gives the mixed envelope its own pieces once its base lies clearly
    /// inside the junction.
    pub(super) fn start_envelope(&mut self, s: &Solved) -> Result<(), String> {
        const GAP: f64 = 0.012;
        const FINE: usize = 60;
        let n = self.layered();
        let reach = (0..n).any(|k| {
            let i = NG - 1;
            let t = &s.tables.sites[k][NS - 1][i];
            let z = self.start(&self.pieces[k])[i];
            let y = self.pieces[k].now.sites[i].y;
            let y = [y[0], y[1], z[2], y[2], y[3]];
            self.body.slopes(&t.q[..6], y, Heat::Radiative).excess > 0.0
        });
        if !reach {
            return Ok(());
        }
        let x = self.pieces[n - 1].now.sites[NG - 1].x;
        // from the junction inward to the first stable place
        let mut outer: Option<(f64, f64)> = None;
        let mut found = None;
        'search: for p in self.pieces[..n].iter().rev() {
            let [a, b] = p.span;
            for j in (0..FINE).rev() {
                let t = (f64_of(j) + 0.5) / f64_of(FINE);
                let u = a + (b - a) * t;
                if u <= 0.5 * self.junction {
                    break 'search;
                }
                let y = p.now.structure(&through_all(&self.rules, t));
                let mut pt = self.recall(y[0], y[1], &x);
                self.phys.gas_point(
                    y[0],
                    y[1],
                    &x,
                    &mut self.scratch,
                    &mut pt,
                )?;
                let d = self
                    .body
                    .slopes(
                        &pt.q[..6],
                        [y[0], y[1], u, y[2], y[3]],
                        Heat::Radiative,
                    )
                    .excess;
                if d < 0.0 {
                    found = outer.map(|(v, e)| u + (v - u) * d / (d - e));
                    break 'search;
                }
                outer = Some((u, d));
            }
        }
        let Some(base) = found else { return Ok(()) };
        if self.junction - base < GAP {
            return Ok(());
        }
        let old = self.pieces[..n].to_vec();
        let mut k = old.partition_point(|p| p.span[1] < base);
        let [a, b] = old[k].span;
        let mut left = old[k].span[0];
        let totals: Vec<f64> = (0..NX).map(|v| self.total(v)).collect();
        if base - a < 0.1 * (b - a) && k > 0 {
            k -= 1;
            left = old[k].span[0];
        }
        // the piece that ends at the base may reach over into the next one,
        // as its species polynomial then does
        let span = [left, old[k].span[1]];
        let read = |u: f64, rate: bool| {
            let j = old.partition_point(|p| p.span[1] <= u).min(n - 1);
            let [a, b] = old[j].span;
            let v = if rate { &old[j].rate } else { &old[j].now };
            v.structure(&through_all(&self.rules, (u - a) / (b - a)))
        };
        let r = &self.rules;
        let make = |a: f64, b: f64, x: [[f64; NX]; NG], rate: bool| Values {
            ends: [read(a, rate), read(b, rate)],
            sites: std::array::from_fn(|i| Site {
                y: read(a + (b - a) * r.c[i], rate),
                x: x[i],
            }),
        };
        let xk: [[f64; NX]; NG] = std::array::from_fn(|i| {
            let t = (base - left) / (span[1] - left) * r.c[i];
            old[k].now.mixture(&through_points(r, t))
        });
        let dk = std::array::from_fn(|i| old[k].rate.sites[i].x);
        let mk = shares(r, left, base);
        let rest = 1.0 - base * base.sqrt();
        let mut env = [0.0; NX];
        for (v, e) in env.iter_mut().enumerate() {
            let mut m = totals[v];
            for p in &old[..k] {
                let w = shares(r, p.span[0], p.span[1]);
                m -= (0..NG).map(|i| w[i] * p.now.sites[i].x[v]).sum::<f64>();
            }
            m -= (0..NG).map(|i| mk[i] * xk[i][v]).sum::<f64>();
            *e = m / rest;
            if (*e - x[v]).abs() > 0.01 {
                return Err("envelope composition jumps at its start".into());
            }
        }
        let mut new = vec![Piece {
            kind: Kind::Layered,
            span: [left, base],
            pinned: old[k].pinned,
            now: make(left, base, xk, false),
            rate: make(left, base, dk, true),
        }];
        let m = self.set.mixed_pieces;
        let at: Vec<f64> = even(m).collect();
        for w in at.windows(2) {
            let u = [w[0], w[1]].map(|f| base + (self.junction - base) * f);
            new.push(Piece {
                kind: Kind::Mixed,
                span: [w[0], w[1]],
                pinned: false,
                now: make(u[0], u[1], [env; NG], false),
                rate: make(u[0], u[1], [[0.0; NX]; NG], true),
            });
        }
        // both sides of the junction keep the very same values
        let e = new.len() - 1;
        new[e].now.ends[1] = old[n - 1].now.ends[1];
        new[e].rate.ends[1] = old[n - 1].rate.ends[1];
        self.pieces.splice(k..n, new);
        for p in &mut self.pieces {
            if p.kind == Kind::Outer {
                for q in &mut p.now.sites {
                    q.x = env;
                }
            }
        }
        self.shared.base = base;
        self.shared.env = env;
        self.shared_rate.base = 0.0;
        self.shared_rate.env = [0.0; NX];
        Ok(())
    }
}

/// Withdrawal of a mixed zone's end, as a share of its place, that needs no
/// piece of its own.
const SMALL: f64 = 1.0e-4;

/// Whether a mixed zone withdraws by more than `small` in a step. `v0` and
/// `v` are the place of its end at the start and the stages, growing as the
/// zone withdraws. The answer is the share of the step to take: one where
/// the zone withdraws from the start; where it still grows at first, up to
/// just past the turn, so that the next step starts with a withdrawal.
fn withdraws(v0: f64, v: [f64; NS], small: f64) -> Option<f64> {
    let (d0, d1) = (v[0] - v0, v[1] - v0);
    // d = p t + q t^2 through (1/3, d0) and (1, d1)
    let c = STAGE[0];
    let q = (d1 - d0 / c) / (1.0 - c);
    let p = d1 - q;
    if p >= 0.0 {
        return (d0.max(d1) > small).then_some(1.0);
    }
    let turn = -p / (2.0 * q);
    if q <= 0.0 || turn >= 1.0 || q * (1.0 - turn) * (1.0 - turn) <= small {
        return None;
    }
    Some((turn + (0.5 * small / q).sqrt()).min(0.95))
}

#[cfg(test)]
mod tests {
    use super::withdraws;

    #[test]
    fn a_step_ends_just_past_the_turn_of_a_parabola() {
        let v = |t: f64| (t - 0.4) * (t - 0.4);
        let t = withdraws(v(0.0), [v(1.0 / 3.0), v(1.0)], 2.0e-4);
        assert!((t.unwrap_or(0.0) - 0.41).abs() < 1e-12);
    }

    #[test]
    fn a_zone_that_withdraws_from_the_start_keeps_its_step() {
        assert_eq!(withdraws(1.0, [1.1, 1.3], 1e-4), Some(1.0));
    }

    #[test]
    fn a_growing_zone_does_not_withdraw() {
        assert_eq!(withdraws(1.0, [0.9, 0.7], 1e-4), None);
    }
}
