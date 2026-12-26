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
use crate::error::{MicroError, SolveError};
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
    /// At the first iteration of a solve that started from a trusted
    /// prediction ([`Newton::predicted`]), the weighted RMS norm of the
    /// prediction's displacement from the start of the step, in the same
    /// norm as `correction_norm`; `None` otherwise. Its ratio to the first
    /// correction lets a termination estimate a contraction after one
    /// iteration (`#2225`).
    pub prediction: Option<f64>,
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

    /// Tells the next solve that its initial iterate is a prediction that
    /// moved the unknowns by `displacement` (weighted RMS norm), or that
    /// there is no trusted prediction (`None`: first step, after a remesh
    /// or in a retry). Consumed by the next solve; the default ignores it.
    fn predicted(&mut self, _displacement: Option<f64>) {}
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
    jac: BlockTridiagonal,
    /// The prediction displacement for the next solve.
    prediction: Option<f64>,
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
            jac: BlockTridiagonal::zeros(0, 0),
            prediction: None,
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

fn first_non_finite(v: &[f64], block: usize) -> Option<usize> {
    v.iter()
        .position(|e| !e.is_finite())
        .map(|i| i / block.max(1))
}

/// A provider's oracle failure while evaluating an iterate is a failed
/// try ([`SolveError::Evaluation`]); other errors pass unchanged.
fn at_iterate(e: SolveError, iteration: u32) -> SolveError {
    match e {
        SolveError::Micro(source @ MicroError::Oracle { .. }) => {
            SolveError::Evaluation { iteration, source }
        }
        other => other,
    }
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
            jac,
            prediction,
        } = self;
        let mut last: Option<IterationRecord> = None;
        let prediction = prediction.take();
        for iteration in 1..=*max_iterations {
            work.record(WorkEvent::Iteration, 1);
            work.record(WorkEvent::ZoneIterations, nz as u64);
            let refresh = factor.is_none()
                || reuse.refresh(last.as_ref(), factor.is_some());
            let zones = match last.as_ref() {
                None => ZoneSet::All,
                Some(record) => reuse.zones(Some(record), nz),
            };
            system
                .evaluate(x, &zones, f, refresh.then_some(&mut *jac), work)
                .map_err(|e| at_iterate(e, iteration))?;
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
            print_worst_rows(system.layout(), f, iteration, nz);
            for (d, v) in dx.iter_mut().zip(f.iter()) {
                *d = -*v;
            }
            linear.solve(held, dx, work)?;
            let step_fraction = globalization.limit(system.layout(), x, dx);
            for (xi, di) in x.iter_mut().zip(dx.iter()) {
                *xi += di;
            }
            system.weights(x, w);
            let norm = weighted_rms(system.layout(), dx, w);
            let (max_zone, max_correction) =
                weighted_max(system.layout(), dx, w);
            print_largest_correction(
                system.layout(),
                dx,
                w,
                (iteration, norm, step_fraction),
            );
            let record = IterationRecord {
                iteration,
                correction_norm: norm,
                contraction: last.map(|l| norm / l.correction_norm),
                step_fraction,
                max_zone,
                max_correction,
                prediction: if iteration == 1 { prediction } else { None },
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

    fn predicted(&mut self, displacement: Option<f64>) {
        self.prediction = displacement;
    }
}

/// Lab diagnostic `STAR_NEWTON_ROWS=1` (`#2222`): print to standard error,
/// at every iteration, the four largest residual rows (unknown slot of the
/// row and zone) and the largest weighted correction. Off unless set.
fn trace_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("STAR_NEWTON_ROWS").is_ok_and(|v| v == "1")
    })
}

/// [`trace_rows`]: the RMS and the four largest `|f|` over the real rows.
fn print_worst_rows(layout: &Layout, f: &[f64], iteration: u32, nz: usize) {
    if !trace_rows() {
        return;
    }
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let mut v: Vec<(f64, usize)> = f
        .iter()
        .enumerate()
        .filter(|(r, _)| r % nb < nv)
        .map(|(r, x)| (x.abs(), r))
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    #[allow(clippy::cast_precision_loss)]
    let rms = (v.iter().map(|a| a.0 * a.0).sum::<f64>()
        / v.len().max(1) as f64)
        .sqrt();
    let top: Vec<String> = v
        .iter()
        .take(4)
        .map(|(x, r)| {
            format!("{:?}@{}={x:.3e}", layout.classes()[r % nb], r / nb)
        })
        .collect();
    eprintln!(
        "newton-rows it {iteration} nz {nz} rms {rms:.3e} top {}",
        top.join(" ")
    );
}

/// [`trace_rows`]: the correction's norm, the globalization's fraction
/// and the largest weighted entry `|dx_i w_i|` with its slot and zone.
fn print_largest_correction(
    layout: &Layout,
    dx: &[f64],
    w: &[f64],
    (iteration, norm, fraction): (u32, f64, f64),
) {
    if !trace_rows() {
        return;
    }
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let mut best = (0.0_f64, 0usize);
    for (r, (a, b)) in dx.iter().zip(w).enumerate() {
        if r % nb < nv && (a * b).abs() > best.0 {
            best = ((a * b).abs(), r);
        }
    }
    eprintln!(
        "newton-dx it {iteration} norm {norm:.3e} frac {fraction:.3e} max {:?}@{}={:.3e}",
        layout.classes()[best.1 % nb],
        best.1 / nb,
        best.0
    );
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
