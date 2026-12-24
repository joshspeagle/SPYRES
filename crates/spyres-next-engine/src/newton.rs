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

use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, WorkEvent,
};

use crate::budget::{ErrorSource, EstimatorTerm};
use crate::error::SolveError;
use crate::recipe::Component;
use crate::state::Layout;

/// The nonlinear system `F(x) = 0` of one stage, as Newton sees it.
///
/// `x` and `f` have length `n_zones * layout().block_size()`, zone-major.
pub trait NonlinearSystem {
    /// Unknown layout.
    fn layout(&self) -> &Layout;

    /// Number of zones.
    fn n_zones(&self) -> usize;

    /// Evaluates the residual at `x` into `f`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] when microphysics or a contributor fails.
    fn residual(
        &mut self,
        x: &[f64],
        f: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), SolveError>;

    /// Assembles the Jacobian at `x` into `jac`.
    ///
    /// # Errors
    ///
    /// As for [`NonlinearSystem::residual`].
    fn jacobian(
        &mut self,
        x: &[f64],
        jac: &mut BlockTridiagonal,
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
    /// Weighted RMS norm of the applied correction (dimensionless).
    pub correction_norm: f64,
    /// Ratio of this correction norm to the previous one, from the second
    /// iteration on.
    pub contraction: Option<f64>,
    /// Fraction of the full correction applied by the globalization.
    pub step_fraction: f64,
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
/// its own work. It never loosens `tol` to report convergence.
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
        }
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

fn first_non_finite(v: &[f64], block: usize) -> Option<usize> {
    v.iter()
        .position(|e| !e.is_finite())
        .map(|i| i / block.max(1))
}

fn wrms(v: &[f64], w: &[f64]) -> f64 {
    let n = v.len().max(1);
    let s: f64 = v.iter().zip(w).map(|(a, b)| (a * b) * (a * b)).sum();
    #[allow(clippy::cast_precision_loss)] // vector lengths stay far below 2^53
    let mean = s / n as f64;
    mean.sqrt()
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
        let (mut f, mut w) = (vec![0.0; n], vec![0.0; n]);
        let mut jac = BlockTridiagonal::zeros(nz, block);
        let mut last: Option<IterationRecord> = None;
        for iteration in 1..=self.max_iterations {
            work.record(WorkEvent::Iteration, 1);
            work.record(WorkEvent::ZoneIterations, nz as u64);
            system.residual(x, &mut f, work)?;
            work.record(WorkEvent::Residual, 1);
            if let Some(zone) = first_non_finite(&f, block) {
                return Err(SolveError::NonFinite { zone });
            }
            if self.factor.is_none()
                || self.reuse.refresh(last.as_ref(), self.factor.is_some())
            {
                jac.clear();
                system.jacobian(x, &mut jac, work)?;
                work.record(WorkEvent::Jacobian, 1);
                self.factor = Some(linear.factor(&jac, work)?);
            }
            let factor =
                self.factor.as_ref().ok_or(SolveError::NotConverged {
                    iterations: iteration,
                })?;
            for v in &mut f {
                *v = -*v;
            }
            linear.solve(factor, &mut f, work)?;
            let step_fraction =
                self.globalization.limit(system.layout(), x, &mut f);
            for (xi, di) in x.iter_mut().zip(&f) {
                *xi += di;
            }
            system.weights(x, &mut w);
            let norm = wrms(&f, &w);
            let record = IterationRecord {
                iteration,
                correction_norm: norm,
                contraction: last.map(|l| norm / l.correction_norm),
                step_fraction,
            };
            match self.termination.check(&record, tol) {
                Verdict::Converged => {
                    return Ok(NewtonOutcome {
                        iterations: iteration,
                        error: EstimatorTerm {
                            source: ErrorSource::Newton,
                            value: self.termination.remaining_error(),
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
            iterations: self.max_iterations,
        })
    }

    fn invalidate(&mut self) {
        self.factor = None;
    }
}
