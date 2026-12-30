// SPDX-License-Identifier: GPL-3.0-or-later
//! Error types. The engine fails loudly: no component substitutes a default
//! value, clamps a state or falls back to another model without returning
//! an error or recording the fallback where the confidence report sees it.

use std::fmt;

pub use spyres_next_num::LinearError;

use crate::budget::ErrorSource;
use crate::dial::Fidelity;

/// Failure of a microphysics provider on a zone batch.
#[derive(Debug, Clone, PartialEq)]
pub enum MicroError {
    /// The inputs of zone `zone` lie outside the provider's domain.
    OutOfDomain {
        /// Provider name.
        provider: &'static str,
        /// Global zone index.
        zone: usize,
    },
    /// A shadow comparison exceeded its pinned bound.
    ShadowDivergence {
        /// Provider name of the primary.
        provider: &'static str,
        /// Largest relative difference over the batch.
        max_rel_diff: f64,
        /// The bound pinned before the run.
        bound: f64,
    },
    /// The provider does not implement what the call asked for (for
    /// example burn sensitivities or a partial it does not compute).
    Unsupported {
        /// Provider name.
        provider: &'static str,
        /// What was asked for.
        what: &'static str,
    },
    /// The provider received inputs of inconsistent lengths.
    Shape {
        /// Provider name.
        provider: &'static str,
    },
    /// An oracle (frozen-engine) call reported an error.
    Oracle {
        /// Provider name.
        provider: &'static str,
        /// The oracle's own message.
        message: String,
    },
}

impl fmt::Display for MicroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfDomain { provider, zone } => {
                write!(f, "{provider}: zone {zone} outside the provider domain")
            }
            Self::ShadowDivergence {
                provider,
                max_rel_diff,
                bound,
            } => write!(
                f,
                "{provider}: shadow difference {max_rel_diff:e} exceeds bound {bound:e}"
            ),
            Self::Unsupported { provider, what } => {
                write!(f, "{provider}: {what} is not supported")
            }
            Self::Shape { provider } => {
                write!(f, "{provider}: inconsistent batch lengths")
            }
            Self::Oracle { provider, message } => {
                write!(f, "{provider}: oracle error: {message}")
            }
        }
    }
}

impl std::error::Error for MicroError {}

/// Failure of a nonlinear (Newton) solve. The step controller decides what
/// to do with it; the solver itself never retries with looser tolerances.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveError {
    /// The linear solver failed.
    Linear(LinearError),
    /// A residual evaluation failed in a microphysics provider.
    Micro(MicroError),
    /// No convergence within the iteration limit.
    NotConverged {
        /// Iterations taken.
        iterations: u32,
        /// Optional worst-residual summary from the final iterate.
        detail: Option<String>,
    },
    /// The iteration diverged (contraction estimate above 1).
    Diverged {
        /// Iteration at which divergence was detected.
        iteration: u32,
        /// Optional worst-residual summary at divergence.
        detail: Option<String>,
    },
    /// A provider failed to evaluate a Newton iterate or the solved state
    /// of a try, for example an equation-of-state lookup outside every
    /// table at a diverged iterate. Recoverable, as in MESA: an error from
    /// the equations at a solver iterate (`star/private/solver_support.f90`
    /// lines 112-118 and 131-137) is a convergence failure
    /// (`star_solver.f90` lines 266-271, and 818-831 with 444-449 in the
    /// line search), and the step is retried (`struct_burn_mix.f90` lines
    /// 577-590). A failure to
    /// evaluate the accepted start state, outside the solve, still stops
    /// the run.
    Evaluation {
        /// Newton iteration whose iterate failed (1 is the starting
        /// guess; 0 the refresh of the solved trial state after the
        /// solve).
        iteration: u32,
        /// The provider's failure.
        source: MicroError,
    },
    /// A residual or correction entry was not finite.
    NonFinite {
        /// Zone index of the first non-finite entry.
        zone: usize,
    },
    /// A vector had the wrong length for the layout.
    Shape {
        /// Required length.
        expected: usize,
        /// Length received.
        got: usize,
    },
    /// The burn-row consistency guard exhausted its allowed sweeps without
    /// converging within tolerance (retried at half step).
    BurnRowNotConverged {
        /// Worst zone index (0-based, surface-first).
        zone: usize,
        /// Worst relative gap residual at failure.
        residual: f64,
        /// Optional diagnostic summary (shares, relative error, sweeps).
        detail: Option<String>,
    },
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Linear(e) => write!(f, "linear solve: {e}"),
            Self::Micro(e) => write!(f, "residual: {e}"),
            Self::NotConverged {
                iterations,
                detail: Some(d),
            } => {
                write!(f, "no convergence after {iterations} iterations ({d})")
            }
            Self::NotConverged {
                iterations,
                detail: None,
            } => {
                write!(f, "no convergence after {iterations} iterations")
            }
            Self::Diverged {
                iteration,
                detail: Some(d),
            } => {
                write!(f, "diverged at iteration {iteration} ({d})")
            }
            Self::Diverged {
                iteration,
                detail: None,
            } => {
                write!(f, "diverged at iteration {iteration}")
            }
            Self::Evaluation { iteration, source } => {
                write!(f, "residual at iteration {iteration}: {source}")
            }
            Self::NonFinite { zone } => {
                write!(f, "non-finite entry at zone {zone}")
            }
            Self::Shape { expected, got } => {
                write!(f, "length {got} where {expected} was required")
            }
            Self::BurnRowNotConverged {
                zone,
                residual,
                detail: Some(d),
            } => {
                write!(
                    f,
                    "burn-row not converged at zone {zone} \
                     (residual {residual:.3e}): {d}"
                )
            }
            Self::BurnRowNotConverged {
                zone,
                residual,
                detail: None,
            } => {
                write!(
                    f,
                    "burn-row not converged at zone {zone} \
                     (residual {residual:.3e})"
                )
            }
        }
    }
}

impl std::error::Error for SolveError {}

impl SolveError {
    /// Whether a shorter step may cure this failure, so the engine retries
    /// the step (RFC §7, failures).
    ///
    /// Recoverable: no convergence, divergence, a non-finite residual or
    /// correction, a singular or non-finite factorization, a microphysics
    /// input out of domain at a Newton iterate, and a provider failure at a
    /// Newton iterate ([`SolveError::Evaluation`]). Everything else is a
    /// defect that a shorter step cannot cure and stops the run: a shadow
    /// divergence, an unsupported request, an oracle error outside the
    /// Newton iterates, a shape mismatch and an unsupported block size.
    #[must_use]
    pub const fn is_recoverable(&self) -> bool {
        match self {
            Self::NotConverged { .. }
            | Self::Diverged { .. }
            | Self::BurnRowNotConverged { .. }
            | Self::Evaluation { .. }
            | Self::NonFinite { .. }
            | Self::Linear(
                LinearError::Singular { .. } | LinearError::NonFinite { .. },
            )
            | Self::Micro(MicroError::OutOfDomain { .. }) => true,
            Self::Linear(
                LinearError::Shape { .. }
                | LinearError::UnsupportedBlockSize { .. },
            )
            | Self::Micro(
                MicroError::ShadowDivergence { .. }
                | MicroError::Unsupported { .. }
                | MicroError::Shape { .. }
                | MicroError::Oracle { .. },
            )
            | Self::Shape { .. } => false,
        }
    }
}

/// Why the engine shortened a step and tried again; the last one is kept
/// in [`EngineError::TooManyTries`] and [`EngineError::TimeStepTooSmall`].
#[derive(Debug, Clone, PartialEq)]
pub enum RetryCause {
    /// A recoverable solve failure ([`SolveError::is_recoverable`]).
    Solve(SolveError),
    /// The controller rejected the try on the error budget.
    Budget {
        /// The source with the largest ratio among those the controller
        /// decided on.
        limiting: Option<crate::budget::ErrorSource>,
        /// That ratio.
        ratio: f64,
    },
    /// An event lies inside the step; the retry lands on it.
    Event {
        /// Event name.
        name: &'static str,
    },
    /// A step hook rejected the try.
    Hook {
        /// Which hook (`start_step` or `check_model`).
        hook: &'static str,
        /// The step multiplier it asked for.
        dt_factor: f64,
    },
    /// A hard step-size limit rejected the try
    /// ([`crate::time::LimitVerdict::Retry`]).
    Limit {
        /// The control whose hard limit was exceeded.
        control: &'static str,
        /// The step multiplier it asked for.
        dt_factor: f64,
    },
}

impl fmt::Display for RetryCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Solve(e) => write!(f, "solve failure: {e}"),
            Self::Budget { limiting, ratio } => {
                write!(f, "error budget ratio {ratio:e} ({limiting:?})")
            }
            Self::Event { name } => write!(f, "event {name} inside the step"),
            Self::Hook { hook, dt_factor } => {
                write!(f, "{hook} rejected the try (factor {dt_factor})")
            }
            Self::Limit { control, dt_factor } => {
                write!(f, "hard limit {control} (factor {dt_factor})")
            }
        }
    }
}

impl From<LinearError> for SolveError {
    fn from(e: LinearError) -> Self {
        Self::Linear(e)
    }
}

impl From<MicroError> for SolveError {
    fn from(e: MicroError) -> Self {
        Self::Micro(e)
    }
}

/// A run configuration the engine refuses to start with.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigError {
    /// A component's model approximation is not allowed at the requested
    /// fidelity (for example a reduced network at `full`).
    Fidelity {
        /// Component name.
        component: &'static str,
        /// Highest fidelity at which the component may run.
        allowed: Fidelity,
        /// Fidelity the run asked for.
        requested: Fidelity,
    },
    /// A setting value outside its allowed set.
    InvalidSetting {
        /// Setting name.
        name: &'static str,
        /// Value received.
        value: String,
    },
    /// The initial state is inconsistent (array lengths, non-positive
    /// masses, non-finite values).
    InvalidState(String),
    /// The error-budget shares do not sum to one.
    Budget(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fidelity {
                component,
                allowed,
                requested,
            } => write!(
                f,
                "{component} runs at fidelity {allowed} or below, run asked for {requested}"
            ),
            Self::InvalidSetting { name, value } => {
                write!(f, "invalid value {value:?} for {name}")
            }
            Self::InvalidState(m) => write!(f, "invalid state: {m}"),
            Self::Budget(m) => write!(f, "invalid error budget: {m}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Any failure of an engine step or of engine construction.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    /// Refused configuration.
    Config(ConfigError),
    /// Microphysics failure outside a Newton solve.
    Micro(MicroError),
    /// Nonlinear solve failure that the controller could not recover.
    Solve(SolveError),
    /// The step was retried `tries` times without acceptance.
    TooManyTries {
        /// Tries made.
        tries: u32,
        /// Last time step attempted (s).
        dt: f64,
        /// Why the last try was not accepted.
        last_cause: Option<RetryCause>,
    },
    /// A step was planned below the minimum rail, or a try at or below it
    /// failed.
    TimeStepTooSmall {
        /// The planned step, or the step of the try that failed (s).
        dt: f64,
        /// Minimum allowed (s).
        min_dt: f64,
        /// Why the last try was not accepted.
        last_cause: Option<RetryCause>,
    },
    /// A component proposed a step that is not positive and finite (a NaN
    /// from the controller, for example), or a hook asked for a step
    /// multiplier outside `(0, 1)`.
    InvalidStep {
        /// The value proposed (a step in s, or a multiplier).
        value: f64,
        /// Who proposed it.
        from: &'static str,
    },
    /// A source of order `q > 0` stalled (cutting the step stopped
    /// reducing it) and its budget ratio in the try that would be accepted
    /// is above [`crate::budget::STALL_RATIO_LIMIT`] or not finite. Fatal:
    /// neither a retry nor a shorter step would cure it.
    StallOverLimit {
        /// The stalled source.
        source: ErrorSource,
        /// Its budget ratio in the try that would be accepted.
        ratio: f64,
        /// The limit ([`crate::budget::STALL_RATIO_LIMIT`]).
        limit: f64,
        /// Model number the step would have produced.
        model_number: u64,
        /// Step (s) and estimate of the source (dimensionless) of every try
        /// of the step, in order.
        tries: Vec<(f64, f64)>,
    },
    /// A component reported an error of its own.
    Component {
        /// Component name.
        component: &'static str,
        /// Message.
        message: String,
    },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "configuration: {e}"),
            Self::Micro(e) => write!(f, "microphysics: {e}"),
            Self::Solve(e) => write!(f, "solve: {e}"),
            Self::TooManyTries {
                tries,
                dt,
                last_cause,
            } => {
                write!(
                    f,
                    "step not accepted after {tries} tries (last dt {dt:e} s)"
                )?;
                write_cause(f, last_cause.as_ref())
            }
            Self::TimeStepTooSmall {
                dt,
                min_dt,
                last_cause,
            } => {
                write!(
                    f,
                    "time step {dt:e} s not above the minimum {min_dt:e} s"
                )?;
                write_cause(f, last_cause.as_ref())
            }
            Self::InvalidStep { value, from } => {
                write!(f, "{from} proposed the invalid step value {value}")
            }
            Self::StallOverLimit {
                source,
                ratio,
                limit,
                model_number,
                tries,
            } => {
                write!(
                    f,
                    "the {source:?} error stalled at model {model_number} \
                     with budget ratio {ratio} above the limit {limit}; \
                     tries (dt s, estimate):"
                )?;
                for (dt, e) in tries {
                    write!(f, " ({dt:e}, {e:e})")?;
                }
                Ok(())
            }
            Self::Component { component, message } => {
                write!(f, "{component}: {message}")
            }
        }
    }
}

fn write_cause(
    f: &mut fmt::Formatter<'_>,
    cause: Option<&RetryCause>,
) -> fmt::Result {
    cause.map_or(Ok(()), |c| write!(f, "; last cause: {c}"))
}

impl std::error::Error for EngineError {}

impl From<ConfigError> for EngineError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<MicroError> for EngineError {
    fn from(e: MicroError) -> Self {
        Self::Micro(e)
    }
}

impl From<SolveError> for EngineError {
    fn from(e: SolveError) -> Self {
        Self::Solve(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burn_row_not_converged_is_recoverable_and_describes_zone_and_residual() {
        let e = SolveError::BurnRowNotConverged {
            zone: 12,
            residual: 3.45e-2,
            detail: Some("share=1.0e-1 sweeps=8".to_owned()),
        };
        assert!(e.is_recoverable());
        let s = e.to_string();
        assert!(s.contains("burn-row not converged at zone 12"), "{s}");
        assert!(s.contains("3.450e-2"), "{s}");
        assert!(s.contains("share=1.0e-1 sweeps=8"), "{s}");
        assert!(!s.contains("outside the provider domain"), "{s}");
    }
}
