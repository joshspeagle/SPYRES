// SPDX-License-Identifier: GPL-3.0-or-later
//! Time integration, step-size control and event location (prototype
//! `P-TIME`).
//!
//! The integrator turns one step into implicit stages and estimates the
//! local time error; the controller turns the error budget's assessment
//! into the next step size. MESA's time-step limits remain as rails that
//! cap the controller, never as the controller itself.

use crate::budget::{Assessment, EstimatorTerm};
use crate::error::SolveError;
use crate::recipe::Component;
use crate::state::{Layout, State};

/// Largest number of history points a stage may reference.
pub const MAX_HISTORY: usize = 4;

/// Discretisation of the time derivative at one implicit stage.
///
/// At a stage ending at `t_n + end * dt` with unknowns `x`, a component
/// writes the time derivative of a quantity `y` as
///
/// `dy/dt = (y(x) - sum_j beta[j] * y(history[j])) / (alpha * dt)`
///
/// and the rate terms as `(1 - theta) * rate(x) + theta * rate(x_n)`.
/// Backward Euler is `end = 1, alpha = 1, beta = [1], theta = 0`; the
/// trapezoidal stage of TR-BDF2 has `theta = 1/2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageCoefficients {
    /// Stage end as a fraction of the step (dimensionless, in `(0, 1]`).
    pub end: f64,
    /// Scale of the time difference (dimensionless).
    pub alpha: f64,
    /// Weights of the history points; entries past `n_history` are zero.
    pub beta: [f64; MAX_HISTORY],
    /// Number of history points used.
    pub n_history: usize,
    /// Weight of the start-of-step rate (dimensionless).
    pub theta: f64,
}

impl StageCoefficients {
    /// Backward Euler over the whole step.
    #[must_use]
    pub const fn backward_euler() -> Self {
        Self {
            end: 1.0,
            alpha: 1.0,
            beta: [1.0, 0.0, 0.0, 0.0],
            n_history: 1,
            theta: 0.0,
        }
    }
}

/// A time integrator (prototype `P-TIME`: `BeEmbedded`, `TrBdf2`, and
/// `MesaLike` for the attribution arm).
///
/// Contract: stages are solved in order, each by one Newton solve; the
/// estimate is the weighted RMS local error of the step (dimensionless,
/// [`crate::budget::ErrorSource::Time`]).
pub trait Integrator: Component {
    /// Number of implicit stages per step.
    fn n_stages(&self) -> usize;

    /// Coefficients of stage `i` (`i < n_stages()`).
    fn stage(&self, i: usize) -> StageCoefficients;

    /// Order of the error estimate's leading term (for the controller).
    fn order(&self) -> u32;

    /// Error-norm weights at iterate `x` (one per unknown, zero on
    /// padding). Newton termination and the time estimate share this norm.
    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]);

    /// Estimates the local time error from the stage results.
    ///
    /// `history[0]` is the unknown vector at the start of the structure
    /// solve and `history[i + 1]` the
    /// result of stage `i`; `weights` are the error-norm weights at the end
    /// of the step (one per unknown, zero on padding).
    fn estimate(
        &self,
        history: &[Vec<f64>],
        weights: &[f64],
        dt: f64,
    ) -> EstimatorTerm;
}

/// One hard cap on the time step.
#[derive(Debug, Clone, PartialEq)]
pub struct RailLimit {
    /// The control the cap comes from (a MESA control name or an engine
    /// limit), for the run record.
    pub control: String,
    /// The cap (s).
    pub max_dt: f64,
}

/// Hard limits that cap the controller.
#[derive(Debug, Clone, PartialEq)]
pub struct Rails {
    /// Smallest step before the run fails (s).
    pub min_dt: f64,
    /// Largest step (s).
    pub max_dt: f64,
    /// Largest ratio of one step to the previous accepted step.
    pub max_growth: f64,
    /// Further caps computed for this step.
    pub limits: Vec<RailLimit>,
}

impl Rails {
    /// Caps a proposed step `dt` after a step of length `prev` (s).
    #[must_use]
    pub fn clamp(&self, dt: f64, prev: f64) -> f64 {
        self.limits
            .iter()
            .map(|l| l.max_dt)
            .fold(dt.min(self.max_dt).min(prev * self.max_growth), f64::min)
    }
}

/// The controller's verdict on a try.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepDecision {
    /// Keep the try; attempt `next_dt` (s) next.
    Accept {
        /// Next step (s), already capped by the rails.
        next_dt: f64,
    },
    /// Discard the try and retry with `retry_dt` (s).
    Reject {
        /// Retry step (s).
        retry_dt: f64,
    },
}

/// A step-size controller (prototype `P-TIME`: `Pi`, `MesaRails`).
///
/// Contract: decisions depend only on the arguments and the controller's
/// own history; every proposed step is capped by `rails`. A retry after a
/// solver failure uses the failure, not a fixed factor, when it can.
pub trait Controller: Component {
    /// Decides on a completed try of length `dt` (s).
    fn decide(
        &mut self,
        dt: f64,
        assessment: &Assessment,
        order: u32,
        rails: &Rails,
    ) -> StepDecision;

    /// Proposes a retry step (s) after a failed solve.
    fn on_failure(
        &mut self,
        dt: f64,
        failure: &SolveError,
        rails: &Rails,
    ) -> f64;
}

/// An event found inside a step.
#[derive(Debug, Clone, PartialEq)]
pub struct EventHit {
    /// Where the event lies, as a fraction of the step (in `(0, 1)`).
    pub fraction: f64,
    /// Event name for the run record.
    pub name: &'static str,
}

/// Locates events (a threshold crossing, a stage end, a front reaching a
/// zone) inside an accepted try, so the step can be shortened to land on
/// them (prototype `P-TIME`).
pub trait EventLocator: Component {
    /// Returns the earliest event strictly inside the step from `start` to
    /// `end`, if any.
    fn locate(&mut self, start: &State, end: &State) -> Option<EventHit>;
}

#[cfg(test)]
mod tests {
    use super::{RailLimit, Rails};

    #[test]
    fn rails_cap_by_growth_maximum_and_each_limit() {
        let rails = Rails {
            min_dt: 1.0,
            max_dt: 1e10,
            max_growth: 1.2,
            limits: vec![RailLimit {
                control: "delta_lg_XH_cntr_limit".to_owned(),
                max_dt: 50.0,
            }],
        };
        assert_eq!(rails.clamp(1e3, 100.0), 50.0);
        assert_eq!(rails.clamp(1e3, 10.0), 12.0);
    }
}
