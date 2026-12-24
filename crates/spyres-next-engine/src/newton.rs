// SPDX-License-Identifier: GPL-3.0-or-later
//! The nonlinear solve of one implicit stage (prototype `P-NEWTON`).
//!
//! [`Newton`] is the component the recipe names. Its reference
//! implementation, [`ModularNewton`], is the loop every arm shares; the
//! choices that `P-NEWTON` compares are its three policies:
//! [`Termination`] (when to stop, tied to the time-error tolerance),
//! [`ReusePolicy`] (when to refresh the Jacobian and factorization) and
//! [`Globalization`] (trust region, composition projection,
//! pseudo-transient continuation).

use std::ops::Range;

use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, WorkEvent,
};

use crate::budget::{weighted_max, weighted_rms, ErrorSource, EstimatorTerm};
use crate::error::SolveError;
use crate::recipe::Component;
use crate::state::Layout;

/// The zones an evaluation refreshes and re-assembles.
///
/// The common core will choose a subset per iterate (a dirty-zone policy,
/// prototype `P-NEWTON`); the toy star and the no-op recipe refresh every
/// zone. Zones that need work are often scattered (a burning shell,
/// convective edges, ionisation zones), so a set may hold several ranges.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ZoneSet {
    /// Every zone.
    #[default]
    All,
    /// The zones `start..end`.
    Range(Range<usize>),
    /// The union of several ranges, in any order; overlapping and adjacent
    /// ranges are merged.
    Ranges(Vec<Range<usize>>),
}

impl ZoneSet {
    /// Writes the set into `out` as sorted, disjoint, non-adjacent,
    /// non-empty ranges over a system of `n_zones` zones (ranges past the end
    /// are cut at `n_zones`).
    pub fn ranges_into(&self, n_zones: usize, out: &mut Vec<Range<usize>>) {
        out.clear();
        match self {
            Self::All => out.push(0..n_zones),
            Self::Range(r) => out.push(r.clone()),
            Self::Ranges(rs) => out.extend(rs.iter().cloned()),
        }
        normalize(out, n_zones, 0);
    }
}

/// Cuts each range to `0..n_zones`, widens it by `halo` zones on each
/// side, drops empty ones, sorts them and merges overlapping or adjacent
/// ones, in place.
pub fn normalize(ranges: &mut Vec<Range<usize>>, n_zones: usize, halo: usize) {
    for r in ranges.iter_mut() {
        let end = r.end.min(n_zones);
        let start = r.start.min(end);
        *r = if start < end {
            start.saturating_sub(halo)..(end + halo).min(n_zones)
        } else {
            0..0
        };
    }
    ranges.retain(|r| !r.is_empty());
    ranges.sort_unstable_by_key(|r| r.start);
    let mut merged = 0;
    for i in 0..ranges.len() {
        if merged > 0 && ranges[i].start <= ranges[merged - 1].end {
            ranges[merged - 1].end = ranges[merged - 1].end.max(ranges[i].end);
        } else {
            ranges[merged] = ranges[i].clone();
            merged += 1;
        }
    }
    ranges.truncate(merged);
}

/// The nonlinear system `F(x) = 0` of one stage, as Newton sees it.
///
/// `x` and `f` have length `n_zones * layout().block_size()`, zone-major.
pub trait NonlinearSystem {
    /// Unknown layout.
    fn layout(&self) -> &Layout;

    /// Number of zones.
    fn n_zones(&self) -> usize;

    /// Evaluates the residual at `x` into `f` and, when `jac` is given, the
    /// Jacobian into `jac`, in one pass: microphysics are refreshed once
    /// for both.
    ///
    /// Only the rows of the zones in `zones` are rewritten (residual
    /// entries and the three Jacobian blocks of each such zone); the rows
    /// of every other zone keep what `f` and `jac` held, so the caller owns
    /// persistent storage and a partial evaluation updates it in place.
    /// With [`ZoneSet::All`] every row is rewritten.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] when microphysics or a contributor fails.
    fn evaluate(
        &mut self,
        x: &[f64],
        zones: &ZoneSet,
        f: &mut [f64],
        jac: Option<&mut BlockTridiagonal>,
        work: &mut CostCounters,
    ) -> Result<(), SolveError>;

    /// Error-norm weights at `x` (one per unknown, zero on padding): the
    /// time integrator's weights, so Newton and time errors share a norm.
    fn weights(&self, x: &[f64], w: &mut [f64]);

    /// Starts a solve from iterate `x`: sets every eliminated unknown from
    /// its link row ([`crate::assembly::RowContributor::init_eliminated`]).
    /// The default has none.
    fn begin_solve(&mut self, x: &[f64]) {
        let _ = x;
    }

    /// Condenses the eliminated link rows into `rhs` (`-F` on entry), with
    /// `jac` the matrix being factored. The default has none.
    fn condense(&mut self, x: &[f64], jac: &BlockTridiagonal, rhs: &mut [f64]) {
        let _ = (x, jac, rhs);
    }

    /// Updates the eliminated unknowns for the correction `dx` computed at
    /// `x` and limited to `step_fraction` of the full step. Called before
    /// `dx` is added to `x`. The default has none.
    fn recover(&mut self, x: &[f64], dx: &[f64], step_fraction: f64) {
        let _ = (x, dx, step_fraction);
    }

    /// Rounding floor of each residual entry at `x` (dimensionless, in the
    /// residual's units): the change of the row when every stored unknown
    /// moves by its rounding error. The default is the representation
    /// floor of `jac` ([`representation_floor`]); a system with eliminated
    /// unknowns corrects it for them.
    fn residual_floor(
        &self,
        x: &[f64],
        jac: &BlockTridiagonal,
        floor: &mut [f64],
    ) {
        representation_floor(self.layout(), x, jac, floor);
    }
}

/// Unit roundoff of `f64`, `2^-53`.
pub const UNIT_ROUNDOFF: f64 = 1.0 / 9_007_199_254_740_992.0;

/// The representation floor of the residual: `floor_i = 2^-53 sum_j |J_ij|
/// |x_j|` over the stencil of row `i` (the largest change of `F_i` when
/// every unknown is rounded to the nearest `f64`, to first order). Padding
/// rows get zero.
pub fn representation_floor(
    layout: &Layout,
    x: &[f64],
    jac: &BlockTridiagonal,
    floor: &mut [f64],
) {
    let nb = layout.block_size();
    let nv = layout.n_vars();
    let nz = jac.n_zones();
    floor.fill(0.0);
    for k in 0..nz {
        for i in 0..nv {
            let mut s = 0.0;
            for j in 0..nv {
                let idx = jac.index(k, i, j);
                s += jac.diag[idx].abs() * x[k * nb + j].abs();
                if k > 0 {
                    s += jac.lower[idx].abs() * x[(k - 1) * nb + j].abs();
                }
                if k + 1 < nz {
                    s += jac.upper[idx].abs() * x[(k + 1) * nb + j].abs();
                }
            }
            floor[k * nb + i] = UNIT_ROUNDOFF * s;
        }
    }
}

/// Residual sizes of one iteration, for a residual-based [`Termination`];
/// computed only when the termination asks ([`Termination::wants_residual`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualRecord {
    /// Largest `|F_i|` over the real rows, at the iterate the correction
    /// was computed from.
    pub max: f64,
    /// Mean `|F_i|` over the real rows (MESA's residual norm).
    pub mean: f64,
    /// Zone of the largest `|F_i|`.
    pub max_zone: usize,
    /// Rounding floor of the row with the largest `|F_i|`.
    pub floor_at_max: f64,
    /// Largest `|F_i|` among the rows whose `|F_i|` exceeds twice their
    /// rounding floor (zero when none does).
    pub max_above_floor: f64,
    /// Mean of `max(|F_i| - 2 floor_i, 0)` over the real rows.
    pub mean_above_floor: f64,
    /// Largest rounding floor of any row.
    pub max_floor: f64,
}

/// What one Newton iteration did, for the policies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IterationRecord {
    /// Iteration number, from 1.
    pub iteration: u32,
    /// Weighted RMS norm of the applied correction over the real unknowns
    /// ([`weighted_rms`], dimensionless).
    pub correction_norm: f64,
    /// Ratio of this correction norm to the previous one, from the second
    /// iteration on.
    pub contraction: Option<f64>,
    /// Fraction of the full correction applied by the globalization.
    pub step_fraction: f64,
    /// The zone with the largest weighted correction `|dx_i w_i|`
    /// ([`crate::budget::weighted_max`]).
    pub max_zone: usize,
    /// That largest weighted correction (dimensionless).
    pub max_correction: f64,
    /// Residual sizes, when the termination asks for them.
    pub residual: Option<ResidualRecord>,
}

/// Verdict of a termination test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Iterate again.
    Continue,
    /// The remaining error is within tolerance.
    Converged,
    /// The iteration is diverging.
    Diverged,
}

/// When Newton stops (prototype `P-NEWTON`: remaining-error test with
/// `kappa * tol`, MESA's schedule as the attribution arm).
pub trait Termination {
    /// Judges the iteration just made against tolerance `tol`
    /// (dimensionless, the Newton share of the error budget).
    fn check(&mut self, record: &IterationRecord, tol: f64) -> Verdict;

    /// Estimate of the error left at termination (dimensionless).
    fn remaining_error(&self) -> f64;

    /// Whether [`IterationRecord::residual`] is needed (its floor costs one
    /// pass over the matrix per iteration). Default `false`.
    fn wants_residual(&self) -> bool {
        false
    }
}

/// When the Jacobian and factorization are refreshed (prototypes `P-NEWTON`
/// and `P-LIN`: chord iterations, reuse across stages and steps).
pub trait ReusePolicy {
    /// Whether to assemble and factor before the next iteration. `last` is
    /// `None` at the start of a solve; `have_factor` says whether a
    /// factorization from an earlier solve is held.
    fn refresh(
        &mut self,
        last: Option<&IterationRecord>,
        have_factor: bool,
    ) -> bool;

    /// The zones to evaluate before the next iteration (the dirty-zone
    /// policy). Rows of other zones keep their values from the last
    /// evaluation. `last` is `None` at the start of a solve, where the
    /// engine evaluates every zone whatever this returns. The default
    /// evaluates every zone.
    fn zones(
        &mut self,
        _last: Option<&IterationRecord>,
        _n_zones: usize,
    ) -> ZoneSet {
        ZoneSet::All
    }
}

/// Limits a correction before it is applied (prototype `P-NEWTON`: per-zone
/// trust region on `ln T` and `ln rho`, composition projection).
pub trait Globalization {
    /// Scales or projects `dx` in place given iterate `x`; returns the
    /// fraction of the full correction kept (in `(0, 1]`), for the record.
    fn limit(&mut self, layout: &Layout, x: &[f64], dx: &mut [f64]) -> f64;
}

/// Result of a converged solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonOutcome {
    /// Iterations taken.
    pub iterations: u32,
    /// The error left by stopping, for the budget.
    pub error: EstimatorTerm,
}

/// A nonlinear solver over linear solver `L` (prototype `P-NEWTON`).
///
/// Contract: on success `x` holds the converged iterate; on failure `x` is
/// unspecified and the caller restarts from its own copy. The solver
/// counts iterations, residuals and Jacobians; the linear solver counts
/// its own work. It never loosens `tol` to report convergence. Its
/// residual, weight and matrix storage persists across solves, so a solve
/// on an unchanged shape allocates nothing.
pub trait Newton<L: BlockTridiagonalSolver>: Component {
    /// Solves `system` from the initial iterate in `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on non-convergence, divergence, non-finite
    /// values, or a failed linear solve.
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut L,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError>;

    /// Drops any held factorization (called after a remesh changes the
    /// system's shape).
    fn invalidate(&mut self);
}

/// The shared Newton loop, parameterised by its three policies.
#[derive(Debug)]
pub struct ModularNewton<L: BlockTridiagonalSolver, T, U, G> {
    /// Stopping policy.
    pub termination: T,
    /// Jacobian and factorization reuse policy.
    pub reuse: U,
    /// Correction limiter.
    pub globalization: G,
    /// Iteration limit.
    pub max_iterations: u32,
    factor: Option<L::Factor>,
    /// Persistent storage: residual, correction, weights and matrix. The
    /// residual keeps every zone's rows across iterations, so a partial
    /// evaluation ([`ReusePolicy::zones`]) updates it in place.
    f: Vec<f64>,
    dx: Vec<f64>,
    w: Vec<f64>,
    floor: Vec<f64>,
    jac: BlockTridiagonal,
}

impl<L: BlockTridiagonalSolver, T, U, G> ModularNewton<L, T, U, G> {
    /// A solver with no factorization held.
    pub fn new(
        termination: T,
        reuse: U,
        globalization: G,
        max_iterations: u32,
    ) -> Self {
        Self {
            termination,
            reuse,
            globalization,
            max_iterations,
            factor: None,
            f: Vec::new(),
            dx: Vec::new(),
            w: Vec::new(),
            floor: Vec::new(),
            jac: BlockTridiagonal::zeros(0, 0),
        }
    }

    /// Whether a factorization is held (for tests of the reuse policy).
    pub const fn holds_factor(&self) -> bool {
        self.factor.is_some()
    }
}

impl<L, T, U, G> Component for ModularNewton<L, T, U, G>
where
    L: BlockTridiagonalSolver,
{
    fn name(&self) -> &'static str {
        "modular-newton"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Newton]
    }
}

/// Factors `jac` into the held factorization, or into a new one; a
/// failure drops the held one, since a failed `factor_into` leaves it
/// unspecified.
fn refactor<L: BlockTridiagonalSolver>(
    linear: &mut L,
    jac: &BlockTridiagonal,
    factor: &mut Option<L::Factor>,
    work: &mut CostCounters,
) -> Result<(), SolveError> {
    let done = match factor {
        Some(held) => linear.factor_into(jac, held, work),
        None => linear.factor(jac, work).map(|v| *factor = Some(v)),
    };
    done.map_err(|e| {
        *factor = None;
        e.into()
    })
}

/// The residual sizes of `f` at `x` against the rounding floor that
/// `system` computes into `floor` from `jac`, over the real rows.
fn residual_record<S: NonlinearSystem>(
    system: &S,
    x: &[f64],
    jac: &BlockTridiagonal,
    f: &[f64],
    floor: &mut Vec<f64>,
) -> ResidualRecord {
    floor.resize(f.len(), 0.0);
    system.residual_floor(x, jac, floor);
    let layout = system.layout();
    let nb = layout.block_size().max(1);
    let nv = layout.n_vars();
    let mut r = ResidualRecord {
        max: 0.0,
        mean: 0.0,
        max_zone: 0,
        floor_at_max: 0.0,
        max_above_floor: 0.0,
        mean_above_floor: 0.0,
        max_floor: 0.0,
    };
    let (mut sum, mut sum_above, mut count) = (0.0, 0.0, 0_u64);
    for (i, (v, fl)) in f.iter().zip(floor.iter()).enumerate() {
        if i % nb >= nv {
            continue;
        }
        let a = v.abs();
        count += 1;
        sum += a;
        sum_above += (a - 2.0 * fl).max(0.0);
        if a > r.max {
            r.max = a;
            r.max_zone = i / nb;
            r.floor_at_max = *fl;
        }
        if a > 2.0 * fl && a > r.max_above_floor {
            r.max_above_floor = a;
        }
        r.max_floor = r.max_floor.max(*fl);
    }
    #[allow(clippy::cast_precision_loss)]
    let c = count.max(1) as f64;
    r.mean = sum / c;
    r.mean_above_floor = sum_above / c;
    r
}

fn first_non_finite(v: &[f64], block: usize) -> Option<usize> {
    v.iter()
        .position(|e| !e.is_finite())
        .map(|i| i / block.max(1))
}

impl<L, T, U, G> Newton<L> for ModularNewton<L, T, U, G>
where
    L: BlockTridiagonalSolver,
    T: Termination,
    U: ReusePolicy,
    G: Globalization,
{
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut L,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError> {
        let nz = system.n_zones();
        let block = system.layout().block_size();
        let n = nz * block;
        if x.len() != n {
            return Err(SolveError::Shape {
                expected: n,
                got: x.len(),
            });
        }
        self.f.resize(n, 0.0);
        self.dx.resize(n, 0.0);
        self.w.resize(n, 0.0);
        if (self.jac.n_zones(), self.jac.n_vars()) != (nz, block) {
            self.jac.reshape(nz, block);
            self.factor = None;
        }
        let Self {
            termination,
            reuse,
            globalization,
            max_iterations,
            factor,
            f,
            dx,
            w,
            floor,
            jac,
        } = self;
        system.begin_solve(x);
        let mut last: Option<IterationRecord> = None;
        for iteration in 1..=*max_iterations {
            work.record(WorkEvent::Iteration, 1);
            work.record(WorkEvent::ZoneIterations, nz as u64);
            let refresh = factor.is_none()
                || reuse.refresh(last.as_ref(), factor.is_some());
            let zones = match last.as_ref() {
                None => ZoneSet::All,
                Some(record) => reuse.zones(Some(record), nz),
            };
            system.evaluate(
                x,
                &zones,
                f,
                refresh.then_some(&mut *jac),
                work,
            )?;
            work.record(WorkEvent::Residual, 1);
            if let Some(zone) = first_non_finite(f, block) {
                return Err(SolveError::NonFinite { zone });
            }
            if refresh {
                work.record(WorkEvent::Jacobian, 1);
                refactor(linear, jac, factor, work)?;
            }
            let held = factor.as_ref().ok_or(SolveError::NotConverged {
                iterations: iteration,
            })?;
            let residual = termination
                .wants_residual()
                .then(|| residual_record(&*system, x, jac, f, floor));
            dx.iter_mut().zip(f.iter()).for_each(|(d, v)| *d = -*v);
            system.condense(x, jac, dx);
            linear.solve(held, dx, work)?;
            let step_fraction = globalization.limit(system.layout(), x, dx);
            system.recover(x, dx, step_fraction);
            for (xi, di) in x.iter_mut().zip(dx.iter()) {
                *xi += di;
            }
            system.weights(x, w);
            let norm = weighted_rms(system.layout(), dx, w);
            let (max_zone, max_correction) =
                weighted_max(system.layout(), dx, w);
            let record = IterationRecord {
                iteration,
                correction_norm: norm,
                contraction: last.map(|l| norm / l.correction_norm),
                step_fraction,
                max_zone,
                max_correction,
                residual,
            };
            match termination.check(&record, tol) {
                Verdict::Converged => {
                    return Ok(NewtonOutcome {
                        iterations: iteration,
                        error: EstimatorTerm {
                            source: ErrorSource::Newton,
                            value: termination.remaining_error(),
                        },
                    })
                }
                Verdict::Diverged => {
                    return Err(SolveError::Diverged { iteration })
                }
                Verdict::Continue => last = Some(record),
            }
        }
        Err(SolveError::NotConverged {
            iterations: *max_iterations,
        })
    }

    fn invalidate(&mut self) {
        self.factor = None;
    }
}

#[cfg(test)]
mod tests {
    use super::{normalize, ZoneSet};

    #[test]
    fn zone_ranges_are_cut_sorted_and_merged_with_their_halos() {
        let mut out = Vec::new();
        let set = ZoneSet::Ranges(vec![7..9, 2..3, 3..4, 5..5, 12..20]);
        set.ranges_into(10, &mut out);
        // 2..3 and 3..4 are adjacent and merge; 5..5 is empty; 12..20 is
        // past the end.
        assert_eq!(out, vec![2..4, 7..9]);
        // Halos of one zone: 1..5 and 6..10 merge only if they touch.
        normalize(&mut out, 10, 1);
        assert_eq!(out, vec![1..5, 6..10]);
        normalize(&mut out, 10, 1);
        assert_eq!(out, vec![0..10]);
        ZoneSet::All.ranges_into(3, &mut out);
        assert_eq!(out, vec![0..3]);
    }
}
