// SPDX-License-Identifier: GPL-3.0-or-later
//! Numerical kernels for the clean-slate `spyres` engine (`v0.3.0`, `#2205`).
//!
//! The engine's run time factors as
//! `zones x steps x tries x iterations x cost per zone-iteration`
//! (`docs/design/spyres-engine-v030.md`). Every component that changes one
//! of those factors (linear solver, Newton termination, time-step control,
//! mesh) sits behind a trait here, so prototypes can be swapped through a
//! static recipe and compared on the same counters.
//!
//! This crate is a lab skeleton (`I0.1`, `#2211`): it holds the cost
//! counters and the component traits that later packages implement.

#![forbid(unsafe_code)]

/// Work counters for one run, matching the cost model's factors.
///
/// All counts are totals over the run. `zone_iterations` is the sum over
/// every Newton iteration of the number of zones it touched, so that
/// `zone_iterations / iterations` is the mean mesh size seen by the solver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostCounters {
    /// Accepted time steps.
    pub steps: u64,
    /// Attempted steps, including retries and redos (`tries >= steps`).
    pub tries: u64,
    /// Newton iterations over all tries.
    pub iterations: u64,
    /// Sum over Newton iterations of the zone count at that iteration.
    pub zone_iterations: u64,
    /// Jacobian assemblies (may be fewer than `iterations` with chord reuse).
    pub jacobians: u64,
    /// Linear factorizations.
    pub factorizations: u64,
}

impl CostCounters {
    /// Mean tries per accepted step, or `None` before the first step.
    #[must_use]
    pub fn tries_per_step(&self) -> Option<f64> {
        ratio(self.tries, self.steps)
    }

    /// Mean Newton iterations per try, or `None` before the first try.
    #[must_use]
    pub fn iterations_per_try(&self) -> Option<f64> {
        ratio(self.iterations, self.tries)
    }

    /// Adds another run segment's counters to these.
    pub fn accumulate(&mut self, other: &Self) {
        self.steps += other.steps;
        self.tries += other.tries;
        self.iterations += other.iterations;
        self.zone_iterations += other.zone_iterations;
        self.jacobians += other.jacobians;
        self.factorizations += other.factorizations;
    }
}

#[allow(clippy::cast_precision_loss)] // counts stay far below 2^53
fn ratio(num: u64, den: u64) -> Option<f64> {
    (den > 0).then(|| num as f64 / den as f64)
}

/// A solver for the block-tridiagonal systems of one Newton iteration.
///
/// The matrix has `n_zones` diagonal blocks of size `n_vars x n_vars`;
/// `rhs` and the solution have length `n_zones * n_vars`, zone-major.
pub trait BlockTridiagonalSolver {
    /// Error returned when the system cannot be solved.
    type Error: std::error::Error;

    /// Factors the matrix and solves for `rhs` in place.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` when the factorization is singular or the
    /// inputs have inconsistent shapes.
    fn factor_and_solve(&mut self, rhs: &mut [f64]) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::CostCounters;

    #[test]
    fn ratios_are_none_before_any_work_and_exact_after() {
        let mut c = CostCounters::default();
        assert_eq!(c.tries_per_step(), None);
        c.accumulate(&CostCounters {
            steps: 4,
            tries: 6,
            iterations: 30,
            zone_iterations: 30_000,
            jacobians: 30,
            factorizations: 30,
        });
        assert_eq!(c.tries_per_step(), Some(1.5));
        assert_eq!(c.iterations_per_try(), Some(5.0));
    }
}
