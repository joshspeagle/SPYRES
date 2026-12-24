// SPDX-License-Identifier: GPL-3.0-or-later
//! Work counters for the cost model (`I0.4`, `#2205`).
//!
//! Every component receives `&mut CostCounters` and counts the work it does
//! itself: the engine counts steps and tries, the Newton solver counts
//! iterations, the linear solver counts factorizations and solves, and a
//! microphysics provider counts the zones it actually evaluated (a cache
//! hit is not an evaluation). Counting at the place where the work happens
//! keeps the counts honest when a component is swapped.

/// One kind of work, for [`CostCounters::record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkEvent {
    /// An accepted time step.
    Step,
    /// An attempted step (accepted, rejected or retried).
    Try,
    /// A Newton iteration.
    Iteration,
    /// Zones touched by one Newton iteration (count is the zone number).
    ZoneIterations,
    /// A residual evaluation (full, chord or line-search trial).
    Residual,
    /// A Jacobian assembly.
    Jacobian,
    /// A linear factorization.
    Factorization,
    /// A linear solve with an existing factorization.
    Solve,
    /// Zones evaluated by a microphysics provider (count is the zone number).
    ProviderZones,
    /// Substeps of a per-zone burn integration, summed over zones.
    BurnSubsteps,
}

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
    /// Residual evaluations, including chord and line-search trials.
    pub residuals: u64,
    /// Jacobian assemblies (may be fewer than `iterations` with chord reuse).
    pub jacobians: u64,
    /// Linear factorizations.
    pub factorizations: u64,
    /// Linear solves (back substitutions), one or more per factorization.
    pub solves: u64,
    /// Zones evaluated by microphysics providers, summed over providers.
    pub provider_zones: u64,
    /// Burn integrator substeps, summed over zones.
    pub burn_substeps: u64,
}

impl CostCounters {
    /// Adds `count` units of `event`.
    pub fn record(&mut self, event: WorkEvent, count: u64) {
        let slot = match event {
            WorkEvent::Step => &mut self.steps,
            WorkEvent::Try => &mut self.tries,
            WorkEvent::Iteration => &mut self.iterations,
            WorkEvent::ZoneIterations => &mut self.zone_iterations,
            WorkEvent::Residual => &mut self.residuals,
            WorkEvent::Jacobian => &mut self.jacobians,
            WorkEvent::Factorization => &mut self.factorizations,
            WorkEvent::Solve => &mut self.solves,
            WorkEvent::ProviderZones => &mut self.provider_zones,
            WorkEvent::BurnSubsteps => &mut self.burn_substeps,
        };
        *slot += count;
    }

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
        self.residuals += other.residuals;
        self.jacobians += other.jacobians;
        self.factorizations += other.factorizations;
        self.solves += other.solves;
        self.provider_zones += other.provider_zones;
        self.burn_substeps += other.burn_substeps;
    }
}

#[allow(clippy::cast_precision_loss)] // counts stay far below 2^53
fn ratio(num: u64, den: u64) -> Option<f64> {
    (den > 0).then(|| num as f64 / den as f64)
}

#[cfg(test)]
mod tests {
    use super::{CostCounters, WorkEvent};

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
            ..CostCounters::default()
        });
        assert_eq!(c.tries_per_step(), Some(1.5));
        assert_eq!(c.iterations_per_try(), Some(5.0));
    }

    #[test]
    fn record_adds_to_the_matching_counter_only() {
        let mut c = CostCounters::default();
        c.record(WorkEvent::ProviderZones, 800);
        c.record(WorkEvent::Solve, 2);
        assert_eq!(
            c,
            CostCounters {
                provider_zones: 800,
                solves: 2,
                ..CostCounters::default()
            }
        );
    }
}
