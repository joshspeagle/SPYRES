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

    /// Clears what the system keeps from one evaluation of a solve to the
    /// next, before a second attempt from the same start
    /// ([`ModularNewton::with_second_attempt`]). The default keeps nothing.
    fn restart(&mut self) {}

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

    /// Whether [`NonlinearSystem::jacobian_rest`] has a part beyond the
    /// three blocks that [`NonlinearSystem::evaluate`] fills. Default
    /// `false` so Newton skips allocating a buffer and calling
    /// `jacobian_rest` when no such part is active.
    fn has_jacobian_rest(&self) -> bool {
        false
    }

    /// Writes into `out` the product with `v` (both one per unknown) of what
    /// the Jacobian holds beyond the three blocks that
    /// [`NonlinearSystem::evaluate`] fills, and returns `true`. Newton then
    /// solves with both parts ([`crate::krylov::gmres`]). `false` (the
    /// default): the blocks are the whole Jacobian, `out` is not written.
    fn jacobian_rest(&self, _v: &[f64], _out: &mut [f64]) -> bool {
        false
    }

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

    /// Informs the reuse policy whether the upcoming solve is a subsequent
    /// structure sweep within the same try (`structure_solves > 0`).
    fn set_subsequent_sweep(&mut self, _subsequent_sweep: bool) {}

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

    /// Returns and clears the second attempts made and how many converged
    /// ([`ModularNewton::with_second_attempt`]); the default has none.
    fn take_second_attempts(&mut self) -> (u64, u64) {
        (0, 0)
    }

    /// Returns and clears the count of evaluation back-offs performed during
    /// the last solve (including solves that returned `Err`).
    fn take_eval_backoffs(&mut self) -> u64 {
        0
    }

    /// Tells the next solve whether a later structure pass exists in the
    /// current try. Consumed by the next solve; the default ignores it.
    fn solve_context(&mut self, _has_later_structure: bool) {}

    /// Tells the solver whether the upcoming solve is a subsequent structure
    /// sweep within the same try (`structure_solves > 0`).
    fn set_subsequent_sweep(&mut self, _subsequent_sweep: bool) {}

    /// Whether the most recent `solve` exited via first-pass early stop
    /// rather than full-tolerance convergence.
    fn last_stopped_early(&self) -> bool {
        false
    }
}

/// Predicted-correction limit for stopping the first structure pass early
/// when a later structure pass follows in the same try.
const EARLY_FIRST_PASS_TOL: f64 = 1.0e-3;

/// Largest correction norm allowed for first-pass early stopping after the
/// first iteration.
const EARLY_FIRST_PASS_MAX_CORR: f64 = 0.1;

/// A scaled residual above 1 means the equations are not met even roughly,
/// so it is a natural line and not a tuned one.
const EARLY_FIRST_PASS_MAX_RMS: f64 = 1.0;

/// Consecutive worsening transitions (`step_fraction` strictly falling and
/// residual RMS strictly rising) that abort a failing solve immediately.
const WORSENING_STREAK_LIMIT: u32 = 3;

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
    /// Residual backtracking ([`ModularNewton::with_backtrack`]).
    backtrack: Option<f64>,
    /// Iterations of the last solve whose step was shortened by it.
    last_backtracks: u64,
    /// Growth limit of the second attempt
    /// ([`ModularNewton::with_second_attempt`]).
    second_attempt: Option<f64>,
    /// Second attempts made and how many converged, since last taken.
    second_attempts: (u64, u64),
    /// Whether the running solve is a second attempt, which gives up on a
    /// stall ([`STALL_WINDOW`]).
    in_second_attempt: bool,
    /// When `true` (default), enables first-pass early stop at
    /// [`EARLY_FIRST_PASS_TOL`].
    early_first_pass: bool,
    /// When `true` (default), enables Rule-1 worsening-streak abort.
    rule1_abort: bool,
    /// Whether the next solve has a later structure pass in the same try.
    ctx_has_later_structure: bool,
    /// Set by `solve_once` when Rule 1 aborts so the second attempt at the
    /// same step is skipped.
    skip_second_attempt: bool,
    /// Set by `solve_once` when returning via first-pass early stop.
    last_stopped_early: bool,
}

/// A second attempt ([`ModularNewton::with_second_attempt`]) gives up once
/// the smallest residual RMS so far is above [`STALL_FACTOR`] times the
/// smallest RMS of `STALL_WINDOW` iterations earlier (`#2382`). A cost
/// limit, not a physics choice: it rests on the residual curves of 29
/// second attempts in seven runs, 5 of them rescues. The window keeps every
/// rescue, including one whose best residual stood still for six
/// iterations before it converged (a window of 8 loses it), and ends most
/// failures, whose residual stands still from the second iteration.
const STALL_WINDOW: usize = 12;
/// See [`STALL_WINDOW`].
const STALL_FACTOR: f64 = 0.9;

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
            backtrack: None,
            last_backtracks: 0,
            second_attempt: None,
            second_attempts: (0, 0),
            in_second_attempt: false,
            early_first_pass: false,
            rule1_abort: false,
            ctx_has_later_structure: false,
            skip_second_attempt: false,
            last_stopped_early: false,
        }
    }

    /// Enables or disables both first-pass early stopping and Rule-1
    /// worsening abort. Call [`Self::with_rule1_abort`] after this to set
    /// Rule 1 independently.
    #[must_use]
    pub const fn with_early_first_pass(mut self, enabled: bool) -> Self {
        self.early_first_pass = enabled;
        self.rule1_abort = enabled;
        self
    }

    /// Enables or disables Rule-1 worsening-streak abort independently.
    #[must_use]
    pub const fn with_rule1_abort(mut self, enabled: bool) -> Self {
        self.rule1_abort = enabled;
        self
    }

    /// Sets the iterate evaluation back-off policy.
    #[must_use]
    pub const fn with_eval_backoff(mut self, mode: EvalBackoff) -> Self {
        self.eval_backoff = mode;
        self
    }

    /// Residual backtracking with growth limit `g`: after an iteration
    /// whose residual RMS (over the real rows) exceeds `g` times the
    /// previous iterate's, the correction is halved, up to six times, with
    /// residual-only evaluations over every zone, keeping the first trial
    /// under the limit or else the trial with the smallest RMS; the
    /// Jacobian is then formed at the kept iterate (`#2382`). `None`: off.
    #[must_use]
    pub const fn with_backtrack(mut self, g: Option<f64>) -> Self {
        self.backtrack = g;
        self
    }

    /// A second attempt with backtracking: when a solve without
    /// backtracking fails with a recoverable error, the same system is
    /// solved again from the same initial iterate (and low parts), with a
    /// fresh Jacobian and residual backtracking at growth limit `g`
    /// ([`ModularNewton::with_backtrack`]), before the failure is returned
    /// (`#2382`). A solve that converges at the first attempt is unchanged
    /// bit for bit. `None`: off.
    #[must_use]
    pub const fn with_second_attempt(mut self, g: Option<f64>) -> Self {
        self.second_attempt = g;
        self
    }

    /// Iterations of the last solve whose step the backtracking shortened.
    pub const fn last_backtracks(&self) -> u64 {
        self.last_backtracks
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

/// Completes the correction `dx = -T^-1 f` of the held blocks to that of
/// the whole Jacobian, where the system has a part beyond the blocks
/// ([`NonlinearSystem::jacobian_rest`]); leaves `dx` alone otherwise.
fn solve_with_rest<S: NonlinearSystem, L: BlockTridiagonalSolver>(
    system: &S,
    linear: &mut L,
    held: &L::Factor,
    (x, dx): (&[f64], &mut [f64]),
    w: &mut [f64],
    iteration: u32,
    work: &mut CostCounters,
) -> Result<(), SolveError> {
    if !system.has_jacobian_rest() {
        return Ok(());
    }
    let mut out = vec![0.0; dx.len()];
    system.weights(x, w);
    let scale: Vec<f64> =
        w.iter().map(|v| if *v > 0.0 { *v } else { 1.0 }).collect();
    crate::krylov::gmres(dx, &scale, iteration, |v| {
        if system.jacobian_rest(v, &mut out) {
            v.copy_from_slice(&out);
            linear.solve(held, v, work)?;
        } else {
            v.fill(0.0);
        }
        Ok(())
    })?;
    Ok(())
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

impl<L, T, U, G> ModularNewton<L, T, U, G>
where
    L: BlockTridiagonalSolver,
    T: Termination,
    U: ReusePolicy,
    G: Globalization,
{
    /// One attempt of [`Newton::solve`].
    #[allow(clippy::too_many_lines)]
    fn solve_once<S: NonlinearSystem>(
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
            backtrack,
            last_backtracks,
            second_attempt: _,
            second_attempts: _,
            in_second_attempt,
            early_first_pass,
            rule1_abort,
            ctx_has_later_structure,
            skip_second_attempt,
            last_stopped_early,
        } = self;
        let mut best: Vec<f64> = Vec::new();
        *last_eval_backoffs = 0;
        *last_backtracks = 0;
        *skip_second_attempt = false;
        *last_stopped_early = false;
        let has_later_structure = *ctx_has_later_structure;
        *ctx_has_later_structure = false;
        let mut prev_frac: Option<f64> = None;
        let mut prev_rms: Option<f64> = None;
        let mut worsening_streak: u32 = 0;
        let (retrying, first_model) =
            retry_ctx.take().unwrap_or((false, false));
        let can_backoff = match *eval_backoff {
            EvalBackoff::Off => false,
            EvalBackoff::FirstModelRetry => retrying && first_model,
            EvalBackoff::EveryRetry => retrying,
        };
        let mut last: Option<IterationRecord> = None;
        let mut last_rms: Option<f64> = None;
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
            if let (Some(grow), Some(prev)) = (*backtrack, last_rms) {
                if iteration > 1 {
                    let acted = halve_while_growing(
                        system,
                        (x, x_prev, lo_prev, dx),
                        (&mut *f, &mut *work),
                        (grow * prev, iteration),
                    )?;
                    if acted {
                        *last_backtracks += 1;
                    }
                    if acted && refresh {
                        // The Jacobian at the kept iterate.
                        system
                            .evaluate(
                                x,
                                &ZoneSet::All,
                                f,
                                Some(&mut *jac),
                                work,
                            )
                            .map_err(|e| at_iterate(e, iteration))?;
                    }
                }
            }
            let rms_now =
                if backtrack.is_some() || *rule1_abort || *early_first_pass {
                    Some(rms_rows(system.layout(), f))
                } else {
                    None
                };
            if backtrack.is_some() {
                let rms = rms_now.expect("computed above");
                last_rms = Some(rms);
                if *in_second_attempt {
                    let b = best.last().map_or(rms, |p| p.min(rms));
                    best.push(b);
                    let n = best.len();
                    if n > STALL_WINDOW
                        && b > STALL_FACTOR * best[n - 1 - STALL_WINDOW]
                    {
                        let detail = worst_residual(
                            system.layout(),
                            f,
                            (
                                iteration,
                                last.map_or(0, |r| r.max_zone),
                                last.map_or(f64::NAN, |r| r.max_correction),
                            ),
                            "stall",
                        );
                        return Err(SolveError::NotConverged {
                            iterations: iteration,
                            detail,
                        });
                    }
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
                detail: None,
            })?;
            print_worst_rows(system.layout(), f, iteration, nz);
            for (d, v) in dx.iter_mut().zip(f.iter()) {
                *d = -*v;
            }
            linear.solve(held, dx, work)?;
            solve_with_rest(system, linear, held, (x, dx), w, iteration, work)?;
            let step_fraction = globalization.limit(system.layout(), x, dx);
            if *rule1_abort {
                if let Some(rms) = rms_now {
                    if step_fraction.is_finite() && rms.is_finite() {
                        if let (Some(pf), Some(pr)) = (prev_frac, prev_rms) {
                            if step_fraction < pf && rms > pr {
                                worsening_streak += 1;
                            } else {
                                worsening_streak = 0;
                            }
                        }
                        prev_frac = Some(step_fraction);
                        prev_rms = Some(rms);
                        if worsening_streak >= WORSENING_STREAK_LIMIT {
                            if trace_rows() || backtrack_trace() {
                                eprintln!(
                                    "newton-worsening-abort it {iteration} \
                                     frac {step_fraction:.3e} rms {rms:.3e} \
                                     streak {worsening_streak}"
                                );
                            }
                            let detail = worst_residual(
                                system.layout(),
                                f,
                                (
                                    iteration,
                                    last.map_or(0, |r| r.max_zone),
                                    last.map_or(f64::NAN, |r| r.max_correction),
                                ),
                                "worsening",
                            );
                            *skip_second_attempt = true;
                            return Err(SolveError::NotConverged {
                                iterations: iteration,
                                detail,
                            });
                        }
                    } else {
                        worsening_streak = 0;
                        prev_frac = None;
                        prev_rms = None;
                    }
                }
            }
            if can_backoff || backtrack.is_some() {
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
                    let detail = worst_residual(
                        system.layout(),
                        f,
                        (iteration, max_zone, max_correction),
                        "diverged",
                    );
                    return Err(SolveError::Diverged { iteration, detail });
                }
                Verdict::Continue => {
                    if *early_first_pass
                        && !*in_second_attempt
                        && has_later_structure
                        && should_stop_first_pass_early(
                            &record,
                            rms_now.expect("computed above"),
                        )
                    {
                        *last_stopped_early = true;
                        return Ok(NewtonOutcome {
                            iterations: iteration,
                            error: EstimatorTerm::zero(ErrorSource::Newton),
                            eval_backoffs: *last_eval_backoffs,
                        });
                    }
                    last = Some(record);
                }
            }
        }
        let detail = worst_residual(
            system.layout(),
            f,
            (
                *max_iterations,
                last.map_or(0, |r| r.max_zone),
                last.map_or(f64::NAN, |r| r.max_correction),
            ),
            "no_conv",
        );
        Err(SolveError::NotConverged {
            iterations: *max_iterations,
            detail,
        })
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
        let second = match (self.second_attempt, self.backtrack) {
            (Some(g), None) => Some(g),
            _ => None,
        };
        let Some(g) = second else {
            return self.solve_once(system, linear, x, tol, work);
        };
        let (prediction, retry_ctx, ctx_later) = (
            self.prediction,
            self.retry_ctx,
            self.ctx_has_later_structure,
        );
        let x0 = x.to_vec();
        let lo0 = system.low_parts().map(|l| l.to_vec());
        let first = self.solve_once(system, linear, x, tol, work);
        if self.skip_second_attempt {
            return first;
        }
        let e = match first {
            Err(e) if e.is_recoverable() => e,
            other => return other,
        };
        let backoffs = self.last_eval_backoffs;
        x.copy_from_slice(&x0);
        if let (Some(lo), Some(lo0)) = (system.low_parts(), lo0.as_deref()) {
            if lo.len() == lo0.len() {
                lo.copy_from_slice(lo0);
            }
        }
        system.restart();
        self.prediction = prediction;
        self.retry_ctx = retry_ctx;
        self.ctx_has_later_structure = ctx_later;
        self.factor = None;
        self.backtrack = Some(g);
        self.in_second_attempt = true;
        self.second_attempts.0 += 1;
        let again = self.solve_once(system, linear, x, tol, work);
        self.backtrack = None;
        self.in_second_attempt = false;
        self.last_eval_backoffs += backoffs;
        if backtrack_trace() {
            eprintln!(
                "newton-second-attempt first {e} -> {}",
                if again.is_ok() { "converged" } else { "failed" }
            );
        }
        match again {
            Ok(out) => {
                self.second_attempts.1 += 1;
                Ok(out)
            }
            // The failure of the plain solve is the one reported.
            Err(_) => Err(e),
        }
    }

    fn take_second_attempts(&mut self) -> (u64, u64) {
        std::mem::take(&mut self.second_attempts)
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

    fn solve_context(&mut self, has_later_structure: bool) {
        self.ctx_has_later_structure = has_later_structure;
    }

    fn set_subsequent_sweep(&mut self, subsequent_sweep: bool) {
        self.reuse.set_subsequent_sweep(subsequent_sweep);
    }

    fn last_stopped_early(&self) -> bool {
        self.last_stopped_early
    }
}

/// First-pass early-stop predicate: requires `step_fraction == 1.0`, finite
/// `norm <= 0.1`, finite `residual_rms <= 1.0`, and finite predicted next
/// correction `<= 1.0e-3`. Any non-finite `norm`, `residual_rms`, contraction
/// `q`, or prediction refuses early stop.
fn should_stop_first_pass_early(
    rec: &IterationRecord,
    residual_rms: f64,
) -> bool {
    let c = rec.correction_norm;
    if rec.step_fraction != 1.0
        || !c.is_finite()
        || c > EARLY_FIRST_PASS_MAX_CORR
        || !residual_rms.is_finite()
        || residual_rms > EARLY_FIRST_PASS_MAX_RMS
    {
        return false;
    }
    let pred = if rec.iteration == 1 {
        Some(c)
    } else {
        match rec.contraction {
            Some(q) if !q.is_finite() => None,
            Some(q) if q < 0.5 => Some((10.0 * c * q * q).min(c)),
            _ => Some(c),
        }
    };
    pred.is_some_and(|p| p.is_finite() && p <= EARLY_FIRST_PASS_TOL)
}

/// [`ModularNewton::with_backtrack`]: while the residual RMS of the new
/// iterate exceeds `limit`, halve the last correction from `x_prev` (up to
/// six times), evaluating the residual alone over every zone. If no trial
/// comes under `limit`, the trial with the smallest RMS is kept. Returns
/// whether it ran; `f` then holds the residual at the kept iterate (every
/// zone) and the caller forms the Jacobian there if it needs one.
fn halve_while_growing<S: NonlinearSystem>(
    system: &mut S,
    (x, x_prev, lo_prev, dx): (&mut [f64], &[f64], &[f64], &[f64]),
    (f, work): (&mut [f64], &mut CostCounters),
    (limit, iteration): (f64, u32),
) -> Result<bool, SolveError> {
    let len = x.len();
    let full = rms_rows(system.layout(), f);
    if full <= limit {
        return Ok(false);
    }
    let (mut best, mut best_frac) = (full, 1.0_f64);
    let mut frac = 1.0_f64;
    let mut halvings = 0;
    while halvings < 6 {
        frac *= 0.5;
        halvings += 1;
        let lo = system.low_parts().filter(|l| l.len() == len);
        back_off(x, (x_prev, lo_prev), dx, frac, lo);
        work.record(WorkEvent::Residual, 1);
        let rms = match system.evaluate(x, &ZoneSet::All, f, None, work) {
            Ok(()) => rms_rows(system.layout(), f),
            Err(e) => {
                let e = at_iterate(e, iteration);
                if !e.is_recoverable() {
                    return Err(e);
                }
                f64::INFINITY
            }
        };
        if rms < best {
            (best, best_frac) = (rms, frac);
        }
        if rms <= limit {
            break;
        }
    }
    #[allow(clippy::float_cmp)]
    if frac != best_frac {
        let lo = system.low_parts().filter(|l| l.len() == len);
        back_off(x, (x_prev, lo_prev), dx, best_frac, lo);
        work.record(WorkEvent::Residual, 1);
        system
            .evaluate(x, &ZoneSet::All, f, None, work)
            .map_err(|e| at_iterate(e, iteration))?;
    }
    if backtrack_trace() {
        eprintln!(
            "newton-backtrack it {iteration} halvings {halvings} kept {best_frac:e} rms {best:.3e} full {full:.3e} limit {limit:.3e}"
        );
    }
    Ok(true)
}

/// Lab diagnostic `STAR_NEWTON_BACKTRACK_TRACE`: print each backtrack.
fn backtrack_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("STAR_NEWTON_BACKTRACK_TRACE").is_some()
    })
}

fn rms_rows(layout: &Layout, f: &[f64]) -> f64 {
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let (mut s, mut m) = (0.0, 0usize);
    for (r, x) in f.iter().enumerate() {
        if r % nb < nv {
            s += x * x;
            m += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let v = (s / m.max(1) as f64).sqrt();
    v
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

/// Formats the single largest residual entry and correction metadata on Newton
/// failure (`Diverged` / `NotConverged`) for inclusion in [`SolveError`]. Zero
/// effect and zero cost on converging solves.
fn worst_residual(
    layout: &Layout,
    f: &[f64],
    (iteration, max_zone, max_correction): (u32, usize, f64),
    tag: &str,
) -> Option<String> {
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let mut worst: Option<(usize, f64)> = None;
    for (r, &v) in f.iter().enumerate() {
        if r % nb >= nv {
            continue;
        }
        let better = match worst {
            None => true,
            Some((_, prev)) => v.abs() > prev.abs() || v.is_nan(),
        };
        if better {
            worst = Some((r, v));
            if v.is_nan() {
                break;
            }
        }
    }
    worst.map(|(r, v)| {
        let eq = layout.classes()[r % nb];
        let cell = r / nb;
        format!(
            "newton-fail ({tag}): it={iteration} max_zone={max_zone} \
             max_corr={max_correction:.3e} worst_res={v:+.3e} eq={eq:?} \
             cell={cell}"
        )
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
        normalize, should_stop_first_pass_early, EvalBackoff, Globalization,
        IterationRecord, ModularNewton, Newton, NonlinearSystem, ReusePolicy,
        Termination, Verdict, ZoneSet,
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

    /// 1-zone system `F(x) = res(x)` with Jacobian `jac(x)`, counting
    /// residual-only and residual-plus-Jacobian evaluations.
    struct Scalar {
        layout: Layout,
        res: fn(f64) -> f64,
        jac: fn(f64) -> f64,
        residual_only: u32,
        with_jacobian: u32,
    }

    impl Scalar {
        fn new(res: fn(f64) -> f64, jac: fn(f64) -> f64) -> Self {
            let mut b = LayoutBuilder::default();
            b.push(VarClass::Structure(StructVar::LnT)).expect("push");
            Self {
                layout: b.build(|n| n),
                res,
                jac,
                residual_only: 0,
                with_jacobian: 0,
            }
        }
    }

    impl NonlinearSystem for Scalar {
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
            f[0] = (self.res)(x[0]);
            match jac {
                Some(j) => {
                    self.with_jacobian += 1;
                    j.diag[0] = (self.jac)(x[0]);
                }
                None => self.residual_only += 1,
            }
            Ok(())
        }

        fn weights(&self, _x: &[f64], w: &mut [f64]) {
            w[0] = 1.0;
        }
    }

    /// `x^3 - 2 x - 2` (real root near `1.7693`): Newton from `1/2` falls
    /// into the cycle `0, -1, 0, ...` (`F = -2, J = -2`, then `F = -1,
    /// J = 1`; superattracting, since `F'' = 0` at `0`), whose residual
    /// doubles at every return to `0`.
    fn cubic(x: f64) -> f64 {
        x * x * x - 2.0 * x - 2.0
    }

    fn cubic_jac(x: f64) -> f64 {
        3.0 * x * x - 2.0
    }

    #[test]
    fn newton_falls_into_a_two_cycle_without_backtracking() {
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40);
        let mut sys = Scalar::new(cubic, cubic_jac);
        let mut x = vec![0.5];
        let mut w = CostCounters::default();
        let out = n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w);
        assert!(matches!(out, Err(SolveError::NotConverged { .. })));
        assert!(
            x[0].abs() <= 1e-12 || (x[0] + 1.0).abs() <= 1e-12,
            "on the cycle: {}",
            x[0]
        );
        assert_eq!(n.last_backtracks(), 0);
    }

    /// `x^3 - x - 3` (real root near `1.6717`): plain Newton from `0`
    /// wanders for more than 40 iterations; with backtracking at growth
    /// limit 2 it converges in 8.
    fn cubic_b(x: f64) -> f64 {
        x * x * x - x - 3.0
    }

    fn cubic_b_jac(x: f64) -> f64 {
        3.0 * x * x - 1.0
    }

    #[test]
    fn second_attempt_with_backtracking_rescues_the_failed_plain_solve() {
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40)
            .with_second_attempt(Some(2.0));
        let mut sys = Scalar::new(cubic_b, cubic_b_jac);
        let mut x = vec![0.0];
        let mut w = CostCounters::default();
        n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w)
            .expect("the second attempt converges");
        assert!(cubic_b(x[0]).abs() <= 1e-12 && x[0] > 1.67 && x[0] < 1.68);
        assert_eq!(n.take_second_attempts(), (1, 1));
        assert_eq!(n.take_second_attempts(), (0, 0));
    }

    #[test]
    fn second_attempt_gives_up_a_rescue_that_wanders_longer_than_the_window() {
        // The cubic's backtracked path from 1/2 holds its residual near 0.9
        // for twelve iterations before it escapes (see the standing
        // backtrack test above): the stall rule ends the second attempt
        // first, the price of stopping stalled solves early.
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40)
            .with_second_attempt(Some(2.0));
        let mut sys = Scalar::new(cubic, cubic_jac);
        let mut x = vec![0.5];
        let mut w = CostCounters::default();
        let out = n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w);
        assert!(matches!(out, Err(SolveError::NotConverged { .. })));
        assert_eq!(n.take_second_attempts(), (1, 0));
    }

    /// A residual that no step changes: Newton never converges and the
    /// residual never grows.
    fn flat(_x: f64) -> f64 {
        1.0
    }

    fn flat_jac(_x: f64) -> f64 {
        1.0
    }

    #[test]
    fn second_attempt_gives_up_when_its_best_residual_stalls() {
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40)
            .with_second_attempt(Some(2.0));
        let mut sys = Scalar::new(flat, flat_jac);
        let mut x = vec![0.0];
        let mut w = CostCounters::default();
        let out = n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w);
        // The plain solve's failure is the one returned, with worst residual.
        assert!(matches!(
            out,
            Err(SolveError::NotConverged { iterations: 40, .. })
        ));
        let msg = out.unwrap_err().to_string();
        assert!(
            msg.contains("newton-fail (no_conv):") && msg.contains("cell=0"),
            "{msg}"
        );
        assert_eq!(n.take_second_attempts(), (1, 0));
        // 40 plain iterations, then the second attempt stops at iteration
        // STALL_WINDOW + 1, when its best residual has not fallen below
        // 0.9 times that of STALL_WINDOW iterations before.
        assert_eq!(sys.with_jacobian as usize, 40 + super::STALL_WINDOW + 1);
    }

    #[test]
    fn second_attempt_leaves_a_converging_solve_bit_identical() {
        let solve = |second: Option<f64>| {
            let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40)
                .with_second_attempt(second);
            let mut sys = Scalar::new(cubic, cubic_jac);
            // From 3 Newton converges to the real root without a cycle.
            let mut x = vec![3.0];
            let mut w = CostCounters::default();
            n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w)
                .expect("converges at once");
            (
                x[0].to_bits(),
                sys.residual_only,
                sys.with_jacobian,
                n.take_second_attempts(),
            )
        };
        let (plain, with) = (solve(None), solve(Some(2.0)));
        assert_eq!(plain, with);
        assert_eq!(with.3, (0, 0));
    }

    #[test]
    fn backtracking_with_growth_two_leaves_the_cycle_and_converges() {
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 40)
            .with_backtrack(Some(2.0));
        let mut sys = Scalar::new(cubic, cubic_jac);
        let mut x = vec![0.5];
        let mut w = CostCounters::default();
        n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w)
            .expect("converges once the cycle is broken");
        assert!(cubic(x[0]).abs() <= 1e-12, "root: {}", x[0]);
        assert!(x[0] > 1.76 && x[0] < 1.78);
        assert!(n.last_backtracks() >= 1);
        // The trials evaluate the residual alone.
        assert!(sys.residual_only >= 1);
    }

    /// `1 + 10 (x - 1/2)^2` with the fixed slope `-3.5`: from `0` the full
    /// step goes to `1` (`F = 3.5`); no halving comes under a limit of
    /// `0.35`, and the smallest residual among the trials is at `1/2`.
    fn dip(x: f64) -> f64 {
        1.0 + 10.0 * (x - 0.5) * (x - 0.5)
    }

    fn dip_jac(_x: f64) -> f64 {
        -3.5
    }

    #[test]
    fn backtracking_keeps_the_best_trial_when_none_comes_under_the_limit() {
        let mut n = ModularNewton::new(TolStop(0.0), Always, NoLimit, 2)
            .with_backtrack(Some(0.1));
        let mut sys = Scalar::new(dip, dip_jac);
        let mut x = vec![0.0];
        let mut w = CostCounters::default();
        let out = n.solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w);
        assert!(matches!(out, Err(SolveError::NotConverged { .. })));
        // Iteration 2 keeps x = 1/2 (F = 1) and steps by 1/3.5 from there;
        // the last trial (1/64) would have given another point.
        assert_eq!(x[0], 0.5 + 1.0 / 3.5);
        assert_eq!(n.last_backtracks(), 1);
        // Six halvings and the re-evaluation at the kept trial.
        assert_eq!(sys.residual_only, 7);
    }

    fn rec(
        iteration: u32,
        correction_norm: f64,
        contraction: Option<f64>,
        step_fraction: f64,
    ) -> IterationRecord {
        IterationRecord {
            iteration,
            correction_norm,
            contraction,
            step_fraction,
            max_zone: 0,
            max_correction: correction_norm,
            prediction: None,
        }
    }

    /// Quadratic test system with exact Jacobian: `f(x) = x^2 - 1`.
    struct QuadRoot;

    impl NonlinearSystem for QuadRoot {
        fn n_zones(&self) -> usize {
            1
        }
        fn layout(&self) -> &Layout {
            static L: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
            L.get_or_init(|| {
                let mut b = LayoutBuilder::default();
                b.push(VarClass::Structure(StructVar::LnT)).expect("push");
                b.build(|n| n)
            })
        }
        fn evaluate(
            &mut self,
            x: &[f64],
            _zones: &ZoneSet,
            f: &mut [f64],
            jac: Option<&mut BlockTridiagonal>,
            _work: &mut CostCounters,
        ) -> Result<(), SolveError> {
            f[0] = x[0] * x[0] - 1.0;
            if let Some(j) = jac {
                j.diag[0] = 2.0 * x[0];
            }
            Ok(())
        }
        fn weights(&self, _x: &[f64], w: &mut [f64]) {
            w[0] = 1.0;
        }
    }

    /// Drives prescribed `(step_fraction, rms)` sequences for Rule-1 tests.
    struct SequenceLimiter(Vec<f64>, usize);

    impl Globalization for SequenceLimiter {
        fn limit(
            &mut self,
            _layout: &Layout,
            _x: &[f64],
            dx: &mut [f64],
        ) -> f64 {
            let f = self.0[self.1.min(self.0.len() - 1)];
            self.1 += 1;
            dx[0] *= f;
            f
        }
    }

    struct SequenceRms {
        rms: Vec<f64>,
        idx: usize,
    }

    impl NonlinearSystem for SequenceRms {
        fn n_zones(&self) -> usize {
            1
        }
        fn layout(&self) -> &Layout {
            static L: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
            L.get_or_init(|| {
                let mut b = LayoutBuilder::default();
                b.push(VarClass::Structure(StructVar::LnT)).expect("push");
                b.build(|n| n)
            })
        }
        fn evaluate(
            &mut self,
            _x: &[f64],
            _zones: &ZoneSet,
            f: &mut [f64],
            jac: Option<&mut BlockTridiagonal>,
            _work: &mut CostCounters,
        ) -> Result<(), SolveError> {
            f[0] = self.rms[self.idx.min(self.rms.len() - 1)];
            self.idx += 1;
            if let Some(j) = jac {
                j.diag[0] = 1.0;
            }
            Ok(())
        }
        fn weights(&self, _x: &[f64], w: &mut [f64]) {
            w[0] = 1.0;
        }
    }

    #[test]
    fn pass1_does_not_stop_early_when_predicted_correction_exceeds_limit() {
        assert!(!should_stop_first_pass_early(
            &rec(1, 2.0e-3, None, 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 5.0e-2, Some(0.4), 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 2.0e-3, Some(0.6), 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 0.2, Some(0.01), 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 1.0e-4, Some(0.01), 0.5),
            0.0
        ));
    }

    #[test]
    fn pass1_does_not_stop_early_when_prediction_is_non_finite() {
        assert!(!should_stop_first_pass_early(
            &rec(1, f64::NAN, None, 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(1, f64::INFINITY, None, 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 1.0e-4, Some(f64::NAN), 1.0),
            0.0
        ));
        assert!(!should_stop_first_pass_early(
            &rec(2, 1.0e-4, Some(f64::INFINITY), 1.0),
            0.0
        ));
    }

    #[test]
    fn pass1_early_stop_allows_residual_rms_at_one() {
        assert!(should_stop_first_pass_early(
            &rec(1, 5.0e-4, None, 1.0),
            1.0
        ));
    }

    #[test]
    fn pass1_early_stop_refuses_residual_rms_above_one_or_non_finite() {
        assert!(!should_stop_first_pass_early(
            &rec(1, 5.0e-4, None, 1.0),
            1.0001
        ));
        assert!(!should_stop_first_pass_early(
            &rec(1, 5.0e-4, None, 1.0),
            f64::NAN
        ));
        assert!(!should_stop_first_pass_early(
            &rec(1, 5.0e-4, None, 1.0),
            f64::INFINITY
        ));
    }

    #[test]
    fn pass1_stops_early_within_limit_and_zeros_newton_term() {
        assert!(should_stop_first_pass_early(
            &rec(1, 5.0e-4, None, 1.0),
            0.0
        ));
        assert!(should_stop_first_pass_early(
            &rec(2, 1.6e-2, Some(0.05), 1.0),
            0.0
        ));
        let mut n = ModularNewton::new(TolStop(1e-12), Always, NoLimit, 20)
            .with_early_first_pass(true);
        n.solve_context(true);
        let mut x = vec![1.2];
        let mut w = CostCounters::default();
        let out = n
            .solve(&mut QuadRoot, &mut ScalarSolver, &mut x, 1e-12, &mut w)
            .expect("stops early");
        assert_eq!(out.error.value, 0.0);
        assert!(n.last_stopped_early());
        assert!(out.iterations < 4, "got {} iters", out.iterations);
    }

    #[test]
    fn rule1_aborts_after_three_rounds_of_falling_fraction_and_rising_rms_and_skips_second_attempt(
    ) {
        let fracs = vec![0.8, 0.4, 0.2, 0.1, 0.05, 0.02];
        let rms = vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let mut n = ModularNewton::new(
            TolStop(0.0),
            Always,
            SequenceLimiter(fracs, 0),
            20,
        )
        .with_second_attempt(Some(2.0))
        .with_early_first_pass(true);
        let mut sys = SequenceRms { rms, idx: 0 };
        let mut x = vec![0.0];
        let mut w = CostCounters::default();
        let err = n
            .solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w)
            .expect_err("Rule 1 aborts");
        assert!(matches!(
            err,
            SolveError::NotConverged { iterations: 4, .. }
        ));
        let msg = err.to_string();
        assert!(
            msg.contains("newton-fail (worsening):")
                && msg.contains("max_zone=0")
                && msg.contains("max_corr=")
                && !msg.contains("max_corr=NaN"),
            "{msg}"
        );
        assert_eq!(n.take_second_attempts(), (0, 0));
    }

    #[test]
    fn rule1_does_not_abort_when_fraction_or_rms_recovers() {
        // Streak reaches 2 then resets when rms falls at iteration 4.
        let fracs = vec![0.8, 0.4, 0.2, 0.1, 0.05, 0.02];
        let rms = vec![1.0, 2.0, 4.0, 3.0, 6.0, 12.0];
        let mut n = ModularNewton::new(
            TolStop(0.0),
            Always,
            SequenceLimiter(fracs, 0),
            6,
        )
        .with_early_first_pass(true);
        let mut sys = SequenceRms { rms, idx: 0 };
        let mut x = vec![0.0];
        let mut w = CostCounters::default();
        let err = n
            .solve(&mut sys, &mut ScalarSolver, &mut x, 1e-12, &mut w)
            .expect_err("runs full iteration limit");
        assert!(matches!(
            err,
            SolveError::NotConverged { iterations: 6, .. }
        ));
    }

    #[test]
    fn early_first_pass_disabled_matches_plain_solve_bit_for_bit() {
        let mut n = ModularNewton::new(TolStop(1e-10), Always, NoLimit, 20)
            .with_early_first_pass(false);
        n.solve_context(true);
        let mut x = vec![1.5];
        let mut w = CostCounters::default();
        let out = n
            .solve(&mut QuadRoot, &mut ScalarSolver, &mut x, 1e-10, &mut w)
            .expect("converges");

        let mut n_ref = ModularNewton::new(TolStop(1e-10), Always, NoLimit, 20);
        let mut x_ref = vec![1.5];
        let mut w_ref = CostCounters::default();
        let out_ref = n_ref
            .solve(
                &mut QuadRoot,
                &mut ScalarSolver,
                &mut x_ref,
                1e-10,
                &mut w_ref,
            )
            .expect("converges");
        assert_eq!(out, out_ref);
        assert!(!n.last_stopped_early());
        assert_eq!(x[0].to_bits(), x_ref[0].to_bits());
    }

    #[test]
    fn reuse_on_subsequent_sweep_reuses_held_factor_on_iter1_and_refreshes_on_iter2(
    ) {
        use crate::noop::ReuseOnSubsequentSweep;

        struct CountingScalar;
        impl BlockTridiagonalSolver for CountingScalar {
            type Factor = f64;
            fn block_size(&self, n_vars: usize) -> usize {
                ScalarSolver.block_size(n_vars)
            }
            fn factor(
                &mut self,
                a: &BlockTridiagonal,
                work: &mut CostCounters,
            ) -> Result<Self::Factor, LinearError> {
                work.record(super::WorkEvent::Factorization, 1);
                ScalarSolver.factor(a, work)
            }
            fn factor_into(
                &mut self,
                a: &BlockTridiagonal,
                factor: &mut Self::Factor,
                work: &mut CostCounters,
            ) -> Result<(), LinearError> {
                work.record(super::WorkEvent::Factorization, 1);
                ScalarSolver.factor_into(a, factor, work)
            }
            fn solve(
                &mut self,
                factor: &Self::Factor,
                rhs: &mut [f64],
                work: &mut CostCounters,
            ) -> Result<(), LinearError> {
                ScalarSolver.solve(factor, rhs, work)
            }
        }

        // Solve 1 (sweep 1): builds Jacobian and factorizes.
        let mut n = ModularNewton::new(
            TolStop(1e-10),
            ReuseOnSubsequentSweep::new(true),
            NoLimit,
            20,
        );
        n.set_subsequent_sweep(false);
        let mut x = vec![2.0];
        let mut w1 = CostCounters::default();
        n.solve(&mut QuadRoot, &mut CountingScalar, &mut x, 1e-10, &mut w1)
            .expect("sweep 1 converges");
        assert!(w1.jacobians > 0);
        assert!(w1.factorizations > 0);

        // Solve 2 (sweep 2, tiny perturbation near root): iteration 1 reuses
        // held factor (0 new Jacobians / 0 new factorizations) and converges.
        n.set_subsequent_sweep(true);
        x[0] += 1e-11;
        let mut w2 = CostCounters::default();
        let out2 = n
            .solve(&mut QuadRoot, &mut CountingScalar, &mut x, 1e-10, &mut w2)
            .expect("sweep 2 chord converges");
        assert_eq!(out2.iterations, 1);
        assert_eq!(w2.jacobians, 0);
        assert_eq!(w2.factorizations, 0);

        // Solve 3 (sweep 2, large perturbation): iteration 1 reuses held factor
        // without assembling a Jacobian; iteration >= 2 refreshes Jacobian.
        n.set_subsequent_sweep(true);
        x[0] = 2.0;
        let mut w3 = CostCounters::default();
        let out3 = n
            .solve(&mut QuadRoot, &mut CountingScalar, &mut x, 1e-10, &mut w3)
            .expect("sweep 2 refresh converges");
        assert!(out3.iterations >= 2);
        assert!(w3.jacobians >= 1);
        assert!(w3.jacobians < u64::from(out3.iterations));
        assert!((x[0] - 1.0).abs() <= 1e-10);
    }
}
