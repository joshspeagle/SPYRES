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

    /// The low parts of the iterate (one per unknown), where Newton keeps
    /// the rounding error of each update `x + dx` (`#2225`): `x + low` is
    /// the iterate to about twice `f64` precision, so a correction below
    /// half an ulp of `x` still reaches the rows that read it. `x` itself
    /// takes the rounded sums, exactly as without low parts. The system
    /// zeroes them where a solve starts. `None` (the default): no low
    /// parts.
    fn low_parts(&mut self) -> Option<&mut [f64]> {
        None
    }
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
    /// Recoverable iterate evaluation back-offs performed during this solve.
    pub eval_backoffs: u64,
}

/// When [`ModularNewton`] retries a recoverable evaluation failure at a
/// shortened iterate (`0.1 * dx`, then `0.01 * dx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvalBackoff {
    /// Never back off a failed iterate evaluation.
    Off,
    /// Back off only on retries of the run's first accepted step
    /// (`retrying && work.steps == 0`).
    #[default]
    FirstModelRetry,
    /// Back off on any retry (`retrying`).
    EveryRetry,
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

    /// Supplies the retry and first-model context for the next solve's
    /// evaluation back-off policy. Consumed by the next solve; the default
    /// ignores it.
    fn eval_backoff_context(&mut self, _retrying: bool, _first_model: bool) {}

    /// Returns and clears the count of evaluation back-offs performed during
    /// the last solve (including solves that returned `Err`).
    fn take_eval_backoffs(&mut self) -> u64 {
        0
    }
}

/// Knuth's two-sum: the rounded sum `s = fl(a + b)` and its exact
/// rounding error `e`, so that `a + b = s + e` exactly (Knuth, TAOCP vol. 2,
/// section 4.2.2, theorem B).
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `x += dx`; with low parts, the rounded sum goes to `x` and its exact
/// rounding error to the low part, so `x + lo` takes the step exactly.
fn take_step(x: &mut [f64], dx: &[f64], lo: Option<&mut [f64]>) {
    match lo {
        Some(lo) => {
            for ((xi, &di), li) in x.iter_mut().zip(dx).zip(lo.iter_mut()) {
                let (sum, err) = two_sum(*xi, di);
                *xi = sum;
                *li += err;
            }
        }
        None => {
            for (xi, di) in x.iter_mut().zip(dx) {
                *xi += di;
            }
        }
    }
}

/// `x = x_prev + frac dx`, the evaluation back-off; with low parts they go
/// back to `lo_prev` and take the rounding of the shortened step.
fn back_off(
    x: &mut [f64],
    (x_prev, lo_prev): (&[f64], &[f64]),
    dx: &[f64],
    frac: f64,
    lo: Option<&mut [f64]>,
) {
    match lo {
        Some(lo) => {
            let prev = x_prev.iter().zip(lo_prev);
            for (((xi, li), (&xp, &lp)), &di) in
                x.iter_mut().zip(lo.iter_mut()).zip(prev).zip(dx)
            {
                let (sum, err) = two_sum(xp, frac * di);
                *xi = sum;
                *li = lp + err;
            }
        }
        None => {
            for ((xi, &xp), &di) in x.iter_mut().zip(x_prev).zip(dx) {
                *xi = xp + frac * di;
            }
        }
    }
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
    /// Evaluation back-off policy for recoverable iterate failures.
    pub eval_backoff: EvalBackoff,
    factor: Option<L::Factor>,
    /// Persistent storage: residual, correction, weights and matrix. The
    /// residual keeps every zone's rows across iterations, so a partial
    /// evaluation ([`ReusePolicy::zones`]) updates it in place.
    f: Vec<f64>,
    dx: Vec<f64>,
    w: Vec<f64>,
    x_prev: Vec<f64>,
    /// The low parts at `x_prev` ([`NonlinearSystem::low_parts`]).
    lo_prev: Vec<f64>,
    jac: BlockTridiagonal,
    /// The prediction displacement for the next solve.
    prediction: Option<f64>,
    /// Retry / first-model flags consumed by the next solve.
    retry_ctx: Option<(bool, bool)>,
    /// Evaluation back-offs performed during the last solve.
    last_eval_backoffs: u64,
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
            eval_backoff: EvalBackoff::FirstModelRetry,
            factor: None,
            f: Vec::new(),
            dx: Vec::new(),
            w: Vec::new(),
            x_prev: Vec::new(),
            lo_prev: Vec::new(),
            jac: BlockTridiagonal::zeros(0, 0),
            prediction: None,
            retry_ctx: None,
            last_eval_backoffs: 0,
        }
    }

    /// Sets the iterate evaluation back-off policy.
    #[must_use]
    pub const fn with_eval_backoff(mut self, mode: EvalBackoff) -> Self {
        self.eval_backoff = mode;
        self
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
            eval_backoff,
            factor,
            f,
            dx,
            w,
            x_prev,
            lo_prev,
            jac,
            prediction,
            retry_ctx,
            last_eval_backoffs,
        } = self;
        *last_eval_backoffs = 0;
        let (retrying, first_model) =
            retry_ctx.take().unwrap_or((false, false));
        let can_backoff = match *eval_backoff {
            EvalBackoff::Off => false,
            EvalBackoff::FirstModelRetry => retrying && first_model,
            EvalBackoff::EveryRetry => retrying,
        };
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
            if let Err(e) = system.evaluate(
                x,
                &zones,
                f,
                refresh.then_some(&mut *jac),
                work,
            ) {
                let mut err = at_iterate(e, iteration);
                if can_backoff && iteration > 1 && err.is_recoverable() {
                    let mut recovered = false;
                    for factor_step in [0.1_f64, 0.01_f64] {
                        let lo = system.low_parts().filter(|l| l.len() == n);
                        back_off(x, (x_prev, lo_prev), dx, factor_step, lo);
                        *last_eval_backoffs += 1;
                        match system.evaluate(
                            x,
                            &zones,
                            f,
                            refresh.then_some(&mut *jac),
                            work,
                        ) {
                            Ok(()) => {
                                recovered = true;
                                break;
                            }
                            Err(e2) => {
                                err = at_iterate(e2, iteration);
                                if !err.is_recoverable() {
                                    return Err(err);
                                }
                            }
                        }
                    }
                    if !recovered {
                        return Err(err);
                    }
                } else {
                    return Err(err);
                }
            }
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
            if can_backoff {
                x_prev.clear();
                x_prev.extend_from_slice(x);
                lo_prev.clear();
                if let Some(lo) = system.low_parts() {
                    lo_prev.extend_from_slice(lo);
                }
            }
            take_step(x, dx, system.low_parts().filter(|l| l.len() == n));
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
                        eval_backoffs: *last_eval_backoffs,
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

    fn eval_backoff_context(&mut self, retrying: bool, first_model: bool) {
        self.retry_ctx = Some((retrying, first_model));
    }

    fn take_eval_backoffs(&mut self) -> u64 {
        std::mem::take(&mut self.last_eval_backoffs)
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
    use super::{
        normalize, EvalBackoff, Globalization, IterationRecord, ModularNewton,
        Newton, NonlinearSystem, ReusePolicy, Termination, Verdict, ZoneSet,
    };
    use crate::error::{LinearError, MicroError, SolveError};
    use crate::state::{Layout, LayoutBuilder, StructVar, VarClass};
    use spyres_next_num::{
        BlockTridiagonal, BlockTridiagonalSolver, CostCounters,
    };

    #[derive(Debug)]
    struct ScalarSolver;

    impl BlockTridiagonalSolver for ScalarSolver {
        type Factor = f64;

        fn block_size(&self, n_vars: usize) -> usize {
            n_vars
        }

        fn factor(
            &mut self,
            a: &BlockTridiagonal,
            _work: &mut CostCounters,
        ) -> Result<Self::Factor, LinearError> {
            Ok(a.diag[0])
        }

        fn factor_into(
            &mut self,
            a: &BlockTridiagonal,
            factor: &mut Self::Factor,
            _work: &mut CostCounters,
        ) -> Result<(), LinearError> {
            *factor = a.diag[0];
            Ok(())
        }

        fn solve(
            &mut self,
            factor: &Self::Factor,
            rhs: &mut [f64],
            _work: &mut CostCounters,
        ) -> Result<(), LinearError> {
            rhs[0] /= *factor;
            Ok(())
        }
    }

    struct TolStop(f64);
    impl Termination for TolStop {
        fn check(&mut self, record: &IterationRecord, tol: f64) -> Verdict {
            self.0 = record.correction_norm;
            if record.correction_norm <= tol {
                Verdict::Converged
            } else {
                Verdict::Continue
            }
        }

        fn remaining_error(&self) -> f64 {
            self.0
        }
    }

    struct Always;
    impl ReusePolicy for Always {
        fn refresh(
            &mut self,
            _last: Option<&IterationRecord>,
            _have_factor: bool,
        ) -> bool {
            true
        }
    }

    struct NoLimit;
    impl Globalization for NoLimit {
        fn limit(
            &mut self,
            _layout: &Layout,
            _x: &[f64],
            _dx: &mut [f64],
        ) -> f64 {
            1.0
        }
    }

    /// 1-zone system `F(x) = x - 1.0` whose domain is `x >= x_min`; outside
    /// it returns `domain_err`. At `x0 = 2.0`, `J = 0.5` on the first call so
    /// the full step gives `dx = -2.0` (landing at `0.0`), while `0.1*dx`
    /// lands at `1.8` and `0.01*dx` lands at `1.98`.
    struct OvershootSystem {
        layout: Layout,
        x_min: f64,
        root: f64,
        domain_err: fn() -> SolveError,
        converge_slope: f64,
        calls: u32,
    }

    impl OvershootSystem {
        fn new(
            x_min: f64,
            root: f64,
            converge_slope: f64,
            domain_err: fn() -> SolveError,
        ) -> Self {
            let mut b = LayoutBuilder::default();
            b.push(VarClass::Structure(StructVar::LnT)).expect("push");
            let layout = b.build(|n| n);
            Self {
                layout,
                x_min,
                root,
                domain_err,
                converge_slope,
                calls: 0,
            }
        }
    }

    impl NonlinearSystem for OvershootSystem {
        fn layout(&self) -> &Layout {
            &self.layout
        }

        fn n_zones(&self) -> usize {
            1
        }

        fn evaluate(
            &mut self,
            x: &[f64],
            _zones: &ZoneSet,
            f: &mut [f64],
            jac: Option<&mut BlockTridiagonal>,
            _work: &mut CostCounters,
        ) -> Result<(), SolveError> {
            self.calls += 1;
            if x[0] < self.x_min {
                return Err((self.domain_err)());
            }
            f[0] = x[0] - self.root;
            if let Some(j) = jac {
                j.diag[0] = if self.calls == 1 {
                    self.converge_slope
                } else {
                    1.0
                };
            }
            Ok(())
        }

        fn weights(&self, _x: &[f64], w: &mut [f64]) {
            w[0] = 1.0;
        }
    }

    fn out_of_domain() -> SolveError {
        SolveError::Micro(MicroError::OutOfDomain {
            provider: "test",
            zone: 0,
        })
    }

    fn unsupported() -> SolveError {
        SolveError::Micro(MicroError::Unsupported {
            provider: "test",
            what: "fatal",
        })
    }

    fn make_solver(
        mode: EvalBackoff,
    ) -> ModularNewton<ScalarSolver, TolStop, Always, NoLimit> {
        ModularNewton::new(TolStop(0.0), Always, NoLimit, 10)
            .with_eval_backoff(mode)
    }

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

    #[test]
    fn eval_backoff_modes_and_tenth_step_recovery() {
        // x_min = 0.5: full step lands at 0.0 (fails), 0.1*dx lands at 1.8.
        let run = |mode, retrying, first_model| {
            let mut n = make_solver(mode);
            n.eval_backoff_context(retrying, first_model);
            let mut sys = OvershootSystem::new(0.5, 1.0, 0.5, out_of_domain);
            let mut x = vec![2.0];
            let mut w = CostCounters::default();
            let res =
                n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-10, &mut w);
            (res, x[0], n.take_eval_backoffs())
        };

        assert!(run(EvalBackoff::Off, true, true).0.is_err());
        assert!(run(EvalBackoff::FirstModelRetry, false, true).0.is_err());
        assert!(run(EvalBackoff::FirstModelRetry, true, false).0.is_err());

        let (ok1, x1, b1) = run(EvalBackoff::FirstModelRetry, true, true);
        let o1 = ok1.expect("FirstModelRetry recovers on (true, true)");
        assert!(b1 >= 1 && o1.eval_backoffs == b1);
        assert!((x1 - 1.0).abs() <= 1e-10);

        let (ok2, x2, b2) = run(EvalBackoff::EveryRetry, true, false);
        let o2 = ok2.expect("EveryRetry recovers on (true, false)");
        assert!(b2 >= 1 && o2.eval_backoffs == b2);
        assert!((x2 - 1.0).abs() <= 1e-10);
    }

    #[test]
    fn eval_backoff_tries_hundredth_then_fails_and_skips_unrecoverable() {
        // root = 1.95, x0 = 2.0, slope = 0.025 -> dx = -2.0.
        // x_min = 1.9: full -> 0.0 (fail), 0.1*dx -> 1.8 (fail),
        // 0.01*dx -> 1.98 (ok) -> next step lands at root 1.95 (ok).
        let mut n = make_solver(EvalBackoff::EveryRetry);
        n.eval_backoff_context(true, false);
        let mut sys = OvershootSystem::new(1.9, 1.95, 0.025, out_of_domain);
        let mut x = vec![2.0];
        let mut w = CostCounters::default();
        let out = n
            .solve(&mut sys, &mut ScalarSolver, &mut x, 1e-10, &mut w)
            .expect("0.01*dx recovers");
        assert_eq!(out.eval_backoffs, 2);
        assert_eq!(n.take_eval_backoffs(), 2);
        assert!((x[0] - 1.95).abs() <= 1e-10);

        // x_min = 1.99: even 0.01*dx (1.98) fails -> Err, count == 2.
        let mut n2 = make_solver(EvalBackoff::EveryRetry);
        n2.eval_backoff_context(true, false);
        let mut sys2 = OvershootSystem::new(1.99, 1.95, 0.025, out_of_domain);
        let mut x2 = vec![2.0];
        let mut w2 = CostCounters::default();
        assert!(n2
            .solve(&mut sys2, &mut ScalarSolver, &mut x2, 1e-10, &mut w2)
            .is_err());
        assert_eq!(n2.take_eval_backoffs(), 2);

        // Unrecoverable error never triggers backoff.
        let mut n3 = make_solver(EvalBackoff::EveryRetry);
        n3.eval_backoff_context(true, false);
        let mut sys3 = OvershootSystem::new(0.5, 1.0, 0.5, unsupported);
        let mut x3 = vec![2.0];
        let mut w3 = CostCounters::default();
        assert!(matches!(
            n3.solve(&mut sys3, &mut ScalarSolver, &mut x3, 1e-10, &mut w3),
            Err(SolveError::Micro(MicroError::Unsupported { .. }))
        ));
        assert_eq!(n3.take_eval_backoffs(), 0);
    }

    #[test]
    fn unchanged_path_is_bit_identical_across_modes() {
        let mut results = Vec::new();
        for mode in [
            EvalBackoff::Off,
            EvalBackoff::FirstModelRetry,
            EvalBackoff::EveryRetry,
        ] {
            let mut n = make_solver(mode);
            n.eval_backoff_context(true, true);
            let mut sys = OvershootSystem::new(-10.0, 1.0, 0.5, out_of_domain);
            let mut x = vec![2.0];
            let mut w = CostCounters::default();
            let out = n
                .solve(&mut sys, &mut ScalarSolver, &mut x, 1e-10, &mut w)
                .expect("converges");
            assert_eq!(out.eval_backoffs, 0);
            assert_eq!(n.take_eval_backoffs(), 0);
            results.push((x[0].to_bits(), out.iterations, w));
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[1], results[2]);
    }
}
