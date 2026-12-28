// SPDX-License-Identifier: GPL-3.0-or-later
//! Steps through time: where the pieces go, how long a step is, and the
//! birth and end of the mixed envelope's own pieces.

use crate::dense::Elim;
use crate::physics::{Physics, Point, Scratch, NX};
use crate::round::{Fields, Kind, Site, Solver, Step, Tables};
use crate::rules::{Rules, NG, NS, RATE, STAGE};
use crate::star::{ends, shares, Body, Heat, LS};
use spyres_next_num::{Exact, MathPolicy};
use std::ops::Range;

mod advance;
mod zones;

/// Seconds in a year.
pub const YEAR: f64 = 3.15576e7;
/// Samples per piece when the pieces are placed.
const DENSE: usize = 40;

/// Values of one piece: left end, right end and points. Also used for
/// their rates per second.
#[derive(Debug, Clone, Copy, Default)]
pub struct Values {
    /// Structure at the left and right end.
    pub ends: [[f64; 4]; 2],
    /// Structure and abundances at the points.
    pub sites: [Site; NG],
}

/// One piece of a star at rest.
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    /// Kind.
    pub kind: Kind,
    /// Ends, as `u` or as the kind's fraction.
    pub span: [f64; 2],
    /// Whether the left end stays at its mass: a place where a mixed zone
    /// reached farthest and the composition jumps or bends.
    pub pinned: bool,
    /// Fields.
    pub now: Values,
    /// Their rates over the last step.
    pub rate: Values,
}

/// The numbers the whole star shares.
#[derive(Debug, Clone, Copy, Default)]
pub struct Shared {
    /// `ln P` at the surface.
    pub surface: f64,
    /// `u` at the base of the mixed envelope.
    pub base: f64,
    /// Abundances of the envelope.
    pub env: [f64; NX],
    /// `u` at the edge of the mixed core, zero without one.
    pub edge: f64,
    /// Abundances of the core.
    pub core: [f64; NX],
}

/// Settings of a run.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Wanted largest change per step.
    pub change: f64,
    /// A matrix is reused below this change.
    pub reuse: f64,
    /// Weights of hydrogen, luminosity, `ln P`, `ln T`, `w` and `u` in the
    /// placement of the pieces.
    pub weights: [f64; 6],
    /// Pieces carry plain upstream flow where hydrogen lies below this
    /// fraction of its envelope value.
    pub foot: f64,
    /// A solve ends with the round whose largest change lies below this; the
    /// error left is much smaller, as the rounds converge fast.
    pub tolerance: f64,
    /// Newton rounds before a step is given up.
    pub rounds: usize,
    /// Largest change of the core's hydrogen per step, and the largest
    /// share of what is left of it.
    pub core_change: [f64; 2],
    /// Largest change of the core's mass per step, as a share of its mass
    /// and this mass together.
    pub core_resize: [f64; 2],
    /// The mixed core ends when its hydrogen falls below this.
    pub core_end: f64,
    /// Share of the star's mass below which a mixed core ends, and above
    /// which one begins.
    pub core_least: [f64; 2],
    /// Pieces of the mixed envelope below the junction.
    pub mixed_pieces: usize,
    /// Composition slopes are read in every round, or twice a step: at its
    /// start and near convergence.
    pub slopes_every_round: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            change: 0.1,
            reuse: 0.0,
            weights: [1.5, 1.0, 1.0, 0.7, 0.7, 0.5],
            foot: 0.05,
            tolerance: 1.0e-8,
            rounds: 16,
            core_change: [0.04, 0.35],
            core_resize: [0.3, 0.02],
            core_end: 6.0e-4,
            core_least: [2.0e-3, 3.0e-3],
            mixed_pieces: 4,
            slopes_every_round: true,
        }
    }
}

/// Counts and balances of a run.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tally {
    /// Steps kept.
    pub steps: usize,
    /// Rounds with a new matrix, and with a reused one, over all solves.
    pub rounds: [usize; 2],
    /// Solves that failed.
    pub failed: usize,
    /// Solves thrown away because the envelope's base turned.
    pub redone: usize,
    /// Pieces moved from one part of the star to another.
    pub moved: u32,
    /// Point calls: all tables, composition slopes.
    pub calls: [usize; 2],
    /// Seconds: tables, matrix, rest of the rounds.
    pub seconds: [f64; 3],
    /// Hydrogen burnt so far (units of the star's mass, negative).
    pub burnt: f64,
}

/// A star on its way.
#[derive(Debug)]
pub struct March<'a> {
    phys: &'a Physics,
    /// Mass and mixing length.
    pub body: Body,
    rules: Rules,
    /// Settings.
    pub set: Settings,
    /// Age (s).
    pub age: f64,
    /// Next step (s).
    pub h: f64,
    h_last: f64,
    /// Pieces from the centre outward.
    pub pieces: Vec<Piece>,
    /// Shared numbers.
    pub shared: Shared,
    shared_rate: Shared,
    junction: f64,
    strip: bool,
    /// Solving for a star at rest.
    still: bool,
    /// Step length to go back to after a step that ends at a turn.
    resume: Option<f64>,
    /// Change per second in the last step.
    speed: f64,
    /// Whether the core's edge has left a pinned knot behind.
    core_strip: bool,
    wanted: [Vec<f64>; 2],
    /// Solve that showed the base moving out: its length, fields, and the
    /// number of steps kept then.
    seed: Option<(f64, Fields, usize)>,
    /// The last six steps (s).
    lengths: Vec<f64>,
    pool: Vec<(f64, f64, [f64; NX], Point)>,
    centre: Vec<Point>,
    scratch: Scratch,
    /// Counts.
    pub tally: Tally,
}

/// A solved step before it is accepted.
struct Solved {
    fields: Fields,
    tables: Tables,
    ends: Vec<[[f64; 2]; NS]>,
    burnt: f64,
}

impl Solved {
    /// Lowest abundance at any point of either stage.
    fn lowest_abundance(&self) -> f64 {
        let x = self.fields.sites.iter().flatten().flatten();
        x.flat_map(|q| q.x).fold(f64::INFINITY, f64::min)
    }
}

/// What came of one attempt.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The step was kept; largest change.
    Kept(f64),
    /// The solve showed that the base turns; the step is taken again.
    Again(&'static str),
    /// The step failed and is tried shorter.
    Failed(String),
}

fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let i = xs.partition_point(|v| *v <= x);
    if i == 0 {
        return ys[0];
    }
    if i == xs.len() {
        return ys[i - 1];
    }
    let t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
    ys[i - 1] + t * (ys[i] - ys[i - 1])
}

fn even(n: usize) -> impl Iterator<Item = f64> {
    (0..=n).map(move |i| f64_of(i) / f64_of(n))
}

/// A count as a number; counts here are far below `u32::MAX`.
fn f64_of(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Weights of the values at `[0, points, 1]` for the polynomial through
/// them at `t`.
fn through_all(r: &Rules, t: f64) -> [f64; 5] {
    let z = [0.0, r.c[0], r.c[1], r.c[2], 1.0];
    std::array::from_fn(|j| {
        (0..5)
            .filter(|k| *k != j)
            .map(|k| (t - z[k]) / (z[j] - z[k]))
            .product()
    })
}

/// The same for the values at the points only.
fn through_points(r: &Rules, t: f64) -> [f64; NG] {
    std::array::from_fn(|j| {
        (0..NG)
            .filter(|k| *k != j)
            .map(|k| (t - r.c[k]) / (r.c[j] - r.c[k]))
            .product()
    })
}

impl Values {
    fn structure(&self, w: &[f64; 5]) -> [f64; 4] {
        std::array::from_fn(|v| {
            w[0] * self.ends[0][v]
                + (0..NG).map(|i| w[i + 1] * self.sites[i].y[v]).sum::<f64>()
                + w[4] * self.ends[1][v]
        })
    }
    fn mixture(&self, w: &[f64; NG]) -> [f64; NX] {
        std::array::from_fn(|v| {
            (0..NG).map(|i| w[i] * self.sites[i].x[v]).sum()
        })
    }
    fn zip(&self, o: &Self, f: impl Fn(f64, f64) -> f64) -> Self {
        let mut r = *self;
        for (a, b) in r.ends.iter_mut().flatten().zip(o.ends.iter().flatten()) {
            *a = f(*a, *b);
        }
        for (a, b) in r.sites.iter_mut().zip(&o.sites) {
            for (a, b) in a.y.iter_mut().zip(b.y) {
                *a = f(*a, b);
            }
            for (a, b) in a.x.iter_mut().zip(b.x) {
                *a = f(*a, b);
            }
        }
        r
    }
}

impl Shared {
    fn zip(&self, o: &Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            surface: f(self.surface, o.surface),
            base: f(self.base, o.base),
            env: std::array::from_fn(|i| f(self.env[i], o.env[i])),
            edge: f(self.edge, o.edge),
            core: std::array::from_fn(|i| f(self.core[i], o.core[i])),
        }
    }
}

/// Dense samples of the inner star.
struct Profile {
    u: Vec<f64>,
    y: Vec<[f64; 4]>,
    h: Vec<f64>,
}

impl<'a> March<'a> {
    /// A run from `pieces` at rest or with rates, first step `h`.
    ///
    /// # Errors
    /// When the outer layers cannot be read.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        phys: &'a Physics,
        body: Body,
        set: Settings,
        age: f64,
        h: f64,
        pieces: Vec<Piece>,
        shared: Shared,
        junction: f64,
        outer: usize,
    ) -> Result<Self, String> {
        let mut m = Self {
            phys,
            body,
            rules: Rules::default(),
            set,
            age,
            h,
            h_last: h,
            pieces,
            shared,
            shared_rate: Shared::default(),
            junction,
            strip: false,
            still: false,
            resume: None,
            speed: f64::INFINITY,
            core_strip: false,
            wanted: [Vec::new(), Vec::new()],
            seed: None,
            lengths: Vec::new(),
            pool: Vec::new(),
            centre: vec![Point::default(); 3],
            scratch: phys.scratch()?,
            tally: Tally::default(),
        };
        m.first_pool()?;
        m.place_outer(0.3, outer)?;
        m.place_outer(0.5, outer)?;
        m.wanted[1] = m.wanted_knots();
        Ok(m)
    }

    /// Number of core pieces.
    #[must_use]
    pub fn cores(&self) -> usize {
        self.pieces.iter().filter(|p| p.kind == Kind::Core).count()
    }

    /// End of the layered pieces, which follow the core's.
    fn layered(&self) -> usize {
        self.pieces
            .iter()
            .filter(|p| p.kind <= Kind::Layered)
            .count()
    }

    fn inner(&self) -> usize {
        self.pieces.iter().filter(|p| p.kind != Kind::Outer).count()
    }

    /// Whether the envelope has its own pieces.
    #[must_use]
    pub fn mixed(&self) -> bool {
        self.inner() > self.layered()
    }

    fn junction_pressure(&self) -> f64 {
        self.pieces[self.inner() - 1].now.ends[1][0]
    }

    /// Ends in `u` (inner) or `ln P` (outer).
    fn span(&self, p: &Piece) -> [f64; 2] {
        let (a, w) = match p.kind {
            Kind::Core => (0.0, self.shared.edge),
            Kind::Layered => return p.span,
            Kind::Mixed => (self.shared.base, self.junction - self.shared.base),
            Kind::Outer => {
                let x = self.junction_pressure();
                (x, self.shared.surface - x)
            }
        };
        p.span.map(|v| a + v * w)
    }

    /// `ln P, ln T, u` at the points.
    fn start(&self, p: &Piece) -> [[f64; 3]; NG] {
        let [a, b] = self.span(p);
        std::array::from_fn(|i| {
            let (z, y) = (a + (b - a) * self.rules.c[i], p.now.sites[i].y);
            if p.kind == Kind::Outer {
                [z, y[1], y[0]]
            } else {
                [y[0], y[1], z]
            }
        })
    }

    /// Densities at the points, by inversion; only at the start of a run.
    fn first_pool(&mut self) -> Result<(), String> {
        let mut pool = Vec::new();
        for p in &self.pieces {
            for (z, s) in self.start(p).iter().zip(&p.now.sites) {
                let x = s.x;
                let c = x.map(|v| v.max(1e-30));
                let g = self.phys.ln_rho_guess(z[0], z[1], &c);
                let mut pt = Point {
                    ln_rho: self.phys.ln_rho_of_p(z[0], z[1], &c, g)?,
                    ..Point::default()
                };
                self.phys.point(
                    z[0],
                    z[1],
                    &x,
                    true,
                    &mut self.scratch,
                    &mut pt,
                )?;
                pool.push((z[0], z[1], x, pt));
            }
        }
        self.centre = vec![
            pool[0].3.clone(),
            pool[0].3.clone(),
            pool[pool.len() - 1].3.clone(),
        ];
        self.pool = pool;
        Ok(())
    }

    /// Tables' memory for a point: that of the nearest known one, its
    /// density carried over by first-order slopes.
    fn recall(&self, p: f64, t: f64, x: &[f64; NX]) -> Point {
        let i = self.pool.partition_point(|q| q.0 > p);
        let i = match (i.checked_sub(1), self.pool.get(i)) {
            (Some(j), Some(b)) => {
                if (self.pool[j].0 - p).abs() < (b.0 - p).abs() {
                    j
                } else {
                    i
                }
            }
            (Some(j), None) => j,
            _ => 0,
        };
        let (p0, t0, x0, pt) = &self.pool[i];
        let mut o = pt.clone();
        let dx = std::array::from_fn(|v| x[v] - x0[v]);
        o.follow(1.0, p - p0, t - t0, &dx);
        o
    }

    fn profile(&self) -> Profile {
        let n = self.inner() * DENSE;
        let mut o = Profile {
            u: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            h: Vec::with_capacity(n),
        };
        let w: Vec<_> = (0..DENSE)
            .map(|i| {
                let t = (f64_of(i) + 0.5) / f64_of(DENSE);
                (
                    t,
                    through_all(&self.rules, t),
                    through_points(&self.rules, t),
                )
            })
            .collect();
        for p in &self.pieces[..self.inner()] {
            let [a, b] = self.span(p);
            for (t, w, wx) in &w {
                o.u.push(a + (b - a) * t);
                o.y.push(p.now.structure(w));
                o.h.push((0..NG).map(|i| wx[i] * p.now.sites[i].x[0]).sum());
            }
        }
        o
    }

    /// Ends of the region of the layered pieces.
    fn reach(&self) -> [f64; 2] {
        let top = if self.mixed() {
            self.shared.base
        } else {
            self.junction
        };
        [self.shared.edge, top]
    }

    /// Layered pieces between pinned knots.
    fn segments(&self) -> Vec<Range<usize>> {
        let (a, b) = (self.cores(), self.layered());
        let mut o = Vec::new();
        let mut from = a;
        for k in a + 1..b {
            if self.pieces[k].pinned {
                o.push(from..k);
                from = k;
            }
        }
        o.push(from..b);
        o
    }

    /// Places and the measure of resolution summed up to them, over the
    /// region of the layered pieces.
    fn measure(&self) -> [Vec<f64>; 2] {
        let [low, top] = self.reach();
        let f = self.profile();
        let from = f.u.partition_point(|u| *u < low);
        let r = from..f.u.partition_point(|u| *u < top);
        let (u, y, h) = (&f.u[r.clone()], &f.y[r.clone()], &f.h[r]);
        let n = u.len();
        let lum: Vec<f64> =
            (0..n).map(|i| y[i][3] * u[i] * u[i].sqrt()).collect();
        let most =
            |v: &mut dyn Iterator<Item = f64>| v.fold(f64::MIN, f64::max);
        let (hm, lm) = (
            most(&mut h.iter().copied()).max(1e-9),
            most(&mut lum.iter().copied()),
        );
        let range = |c: usize| {
            let v = || y.iter().map(|y| y[c]);
            most(&mut v()) + most(&mut v().map(|v| -v))
        };
        let (rp, rt, rw) = (range(0), range(1), range(2));
        let wt = self.set.weights;
        // what jumps at a pinned knot needs no resolving
        let pins: Vec<f64> = self
            .pieces
            .iter()
            .filter(|p| p.pinned)
            .map(|p| p.span[0])
            .collect();
        let mut cu = vec![0.0];
        for i in 1..n {
            let d = |c: usize| (y[i][c] - y[i - 1][c]).abs();
            let jump = pins.iter().any(|p| u[i - 1] < *p && *p <= u[i]);
            let m = if jump {
                0.0
            } else {
                wt[0] * (h[i] - h[i - 1]).abs() / hm
                    + wt[1] * (lum[i] - lum[i - 1]).abs() / lm
                    + wt[2] * d(0) / rp
                    + wt[3] * d(1) / rt
                    + wt[4] * d(2) / rw
                    + wt[5] * (u[i] - u[i - 1]) / (top - low)
            };
            cu.push(cu[i - 1] + m);
        }
        [u.to_vec(), cu]
    }

    /// Knots of the layered pieces that share the measure equally within
    /// each segment.
    fn wanted_knots(&self) -> Vec<f64> {
        let [u, cu] = self.measure();
        let [low, top] = self.reach();
        let mut o = vec![low];
        let last = self.layered();
        for g in self.segments() {
            let a = o[o.len() - 1];
            let b = if g.end == last {
                top
            } else {
                self.pieces[g.end].span[0]
            };
            let (ma, mb) = (interp(a, &u, &cu), interp(b, &u, &cu));
            let mut kn: Vec<f64> = even(g.len())
                .map(|t| interp(ma + t * (mb - ma), &cu, &u))
                .collect();
            kn[0] = a;
            kn[g.len()] = b;
            // a segment just born has no width to share out
            if kn.windows(2).any(|w| w[1] <= w[0]) {
                kn = even(g.len()).map(|t| a + t * (b - a)).collect();
            } else {
                kn = between(&smooth(&kn, 3), a, b);
            }
            o.extend_from_slice(&kn[1..]);
        }
        o
    }

    /// Wanted knots anew after pieces were added or taken away; the shift
    /// predicted for the next step is read off at the new places.
    fn renew_wanted(&mut self) {
        let [w0, w1] = &self.wanted;
        let went: Vec<f64> = if w0.len() == w1.len() {
            w1.iter().zip(w0).map(|(a, b)| a - b).collect()
        } else {
            vec![0.0; w1.len()]
        };
        let new = self.wanted_knots();
        self.wanted[0] = if went.is_empty() {
            Vec::new()
        } else {
            new.iter().map(|u| u - interp(*u, w1, &went)).collect()
        };
        self.wanted[1] = new;
    }

    /// Places the outer pieces anew at equal shares of `ln P`, `ln T`, `u`,
    /// `ln kappa` and the temperature gradient. The fields are only read at
    /// other places, not changed.
    fn place_outer(&mut self, relax: f64, count: usize) -> Result<(), String> {
        const SUB: usize = 10;
        let n = self.inner();
        let old = self.pieces[n..].to_vec();
        let mut ed: Vec<f64> = old.iter().map(|p| p.span[0]).collect();
        ed.push(1.0);
        let r = &self.rules;
        let read = |x: f64, rate: bool| {
            let k = ed.partition_point(|v| *v <= x).clamp(1, old.len()) - 1;
            let t = (x - ed[k]) / (ed[k + 1] - ed[k]);
            let v = if rate { &old[k].rate } else { &old[k].now };
            v.structure(&through_all(r, t))
        };
        let xc = self.junction_pressure();
        let w = self.shared.surface - xc;
        let mut xf = Vec::with_capacity(old.len() * SUB + 1);
        for k in 0..old.len() {
            xf.extend(
                even(SUB).take(SUB).map(|t| ed[k] + t * (ed[k + 1] - ed[k])),
            );
        }
        xf.push(1.0);
        let mut v: Vec<[f64; 5]> = Vec::with_capacity(xf.len());
        let mut last: Option<Point> = None;
        let mut at = [0.0; 2];
        for &x in &xf {
            let (p, y) = (xc + x * w, read(x, false));
            let mut pt = match last.take() {
                Some(mut q) => {
                    q.follow(1.0, p - at[0], y[1] - at[1], &[0.0; NX]);
                    q
                }
                None => self.recall(p, y[1], &self.shared.env),
            };
            self.phys.gas_point(
                p,
                y[1],
                &self.shared.env,
                &mut self.scratch,
                &mut pt,
            )?;
            let g = self.body.slopes(
                &pt.q[..6],
                [p, y[1], y[0], y[2], y[3]],
                Heat::Schwarzschild,
            );
            v.push([p, y[1], y[0], pt.q[5], g.dt.min(3.0)]);
            at = [p, y[1]];
            last = Some(pt);
        }
        let weight = [1.0, 1.0, 0.5, 1.0, 1.5];
        let mut mon = vec![0.0; xf.len() - 1];
        for (c, wt) in weight.into_iter().enumerate() {
            let d: Vec<f64> =
                v.windows(2).map(|q| (q[1][c] - q[0][c]).abs()).collect();
            let all = d.iter().sum::<f64>().max(1e-12);
            for (m, d) in mon.iter_mut().zip(d) {
                *m += wt * d / all;
            }
        }
        let mut cu = vec![0.0];
        for m in mon {
            cu.push(cu[cu.len() - 1] + m);
        }
        let all = cu[cu.len() - 1];
        let new: Vec<f64> =
            even(count).map(|t| interp(t * all, &cu, &xf)).collect();
        let new = accumulate(&smooth(&new, 1), 1.0);
        let grid: Vec<f64> = even(old.len()).collect();
        let kn: Vec<f64> = even(count)
            .zip(&new)
            .map(|(t, v)| {
                let o = interp(t, &grid, &ed);
                o + relax * (v - o)
            })
            .collect();
        let x = (self.shared.env, old[old.len() - 1].rate.sites[NG - 1].x);
        let made: Vec<Piece> = (0..count)
            .map(|k| {
                let (a, b) =
                    (kn[k], if k + 1 == count { 1.0 } else { kn[k + 1] });
                let get = |rate: bool, x: [f64; NX]| Values {
                    ends: [read(a, rate), read(b, rate)],
                    sites: r.c.map(|c| Site {
                        y: read(a + (b - a) * c, rate),
                        x,
                    }),
                };
                Piece {
                    kind: Kind::Outer,
                    span: [a, b],
                    pinned: false,
                    now: get(false, x.0),
                    rate: get(true, x.1),
                }
            })
            .collect();
        self.pieces.truncate(n);
        self.pieces.extend(made);
        Ok(())
    }

    /// Mass of species `v` in the star (units of its mass).
    #[must_use]
    pub fn total(&self, v: usize) -> f64 {
        let part = |u: f64| u * u.sqrt();
        let mut m = part(self.shared.edge) * self.shared.core[v];
        for p in &self.pieces[self.cores()..self.layered()] {
            m += self.held(p, v);
        }
        m + (1.0 - part(self.reach()[1])) * self.shared.env[v]
    }

    /// Mass of species `v` in a layered piece.
    fn held(&self, p: &Piece, v: usize) -> f64 {
        let w = shares(&self.rules, p.span[0], p.span[1]);
        (0..NG).map(|i| w[i] * p.now.sites[i].x[v]).sum()
    }

    /// Ends of the layered pieces at the end of a step of length `h`.
    fn next_knots(&self) -> Vec<f64> {
        let (a, b) = (self.cores(), self.layered());
        let n = b - a;
        let mut relax = (0.2 + 0.05 * f64_of(self.tally.steps)).min(0.6);
        if !self.lengths.is_empty() {
            relax *= (self.h / median(&self.lengths)).min(1.0);
        }
        let mut kn: Vec<f64> =
            self.pieces[a..b].iter().map(|p| p.span[0]).collect();
        kn.push(self.pieces[b - 1].span[1]);
        let q = (self.h / self.h_last).clamp(0.0, 3.0);
        let [w0, w1] = &self.wanted;
        let mut k1: Vec<f64> = (0..=n)
            .map(|i| {
                let went = if w0.len() == w1.len() {
                    q * (w1[i] - w0[i])
                } else {
                    0.0
                };
                kn[i] + relax * (w1[i] - kn[i]) + went
            })
            .collect();
        let [low, top] = self.reach();
        k1[0] = low + self.h * self.shared_rate.edge;
        k1[n] = top;
        if self.mixed() {
            k1[n] += self.h * self.shared_rate.base;
        }
        let mut o = vec![k1[0]];
        for g in self.segments() {
            let g = g.start - a..g.end - a;
            let end = if g.end == n { k1[n] } else { kn[g.end] };
            k1[g.end] = end;
            // no piece much narrower than now or than wanted
            let w: Vec<f64> = g
                .clone()
                .map(|i| {
                    let least = (kn[i + 1] - kn[i]).min(w1[i + 1] - w1[i]);
                    (k1[i + 1] - k1[i]).max(0.35 * least)
                })
                .collect();
            let from = o[o.len() - 1];
            if w.iter().sum::<f64>() > 0.0 {
                o.extend_from_slice(&between(&w, from, end)[1..]);
            } else {
                o.extend(
                    even(g.len()).skip(1).map(|t| from + t * (end - from)),
                );
            }
        }
        o
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    f64::midpoint(v[n / 2], v[(n - 1) / 2])
}

/// Widths between knots with their logarithms smoothed `times` times.
fn smooth(kn: &[f64], times: usize) -> Vec<f64> {
    let mut w: Vec<f64> =
        kn.windows(2).map(|k| Exact::ln(k[1] - k[0])).collect();
    for _ in 0..times {
        let o = w.clone();
        for i in 1..w.len().max(1) - 1 {
            w[i] = 0.25 * o[i - 1] + 0.5 * o[i] + 0.25 * o[i + 1];
        }
    }
    w.into_iter().map(Exact::exp).collect()
}

/// Knots from `a` to `b` whose distances go as `w`.
fn between(w: &[f64], a: f64, b: f64) -> Vec<f64> {
    let mut o = accumulate(w, 1.0);
    for v in &mut o {
        *v = a + *v * (b - a);
    }
    let n = o.len() - 1;
    o[n] = b;
    o
}

/// Knots from 0 to `top` whose distances go as `w`.
fn accumulate(w: &[f64], top: f64) -> Vec<f64> {
    let all: f64 = w.iter().sum();
    let mut o = vec![0.0];
    let mut c = 0.0;
    for v in w {
        c += v;
        o.push(c * top / all);
    }
    o
}
