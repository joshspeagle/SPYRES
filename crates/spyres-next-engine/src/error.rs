// SPDX-License-Identifier: GPL-3.0-or-later
//! Error types. The engine fails loudly: no component substitutes a default
//! value, clamps a state or falls back to another model without returning
//! an error or recording the fallback where the confidence report sees it.

use std::fmt;

pub use spyres_next_num::LinearError;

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
    },
    /// The iteration diverged (contraction estimate above 1).
    Diverged {
        /// Iteration at which divergence was detected.
        iteration: u32,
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
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Linear(e) => write!(f, "linear solve: {e}"),
            Self::Micro(e) => write!(f, "residual: {e}"),
            Self::NotConverged { iterations } => {
                write!(f, "no convergence after {iterations} iterations")
            }
            Self::Diverged { iteration } => {
                write!(f, "diverged at iteration {iteration}")
            }
            Self::NonFinite { zone } => {
                write!(f, "non-finite entry at zone {zone}")
            }
            Self::Shape { expected, got } => {
                write!(f, "length {got} where {expected} was required")
            }
        }
    }
}

impl std::error::Error for SolveError {}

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
    },
    /// The controller asked for a time step below the minimum rail.
    TimeStepTooSmall {
        /// Time step requested (s).
        dt: f64,
        /// Minimum allowed (s).
        min_dt: f64,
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
            Self::TooManyTries { tries, dt } => {
                write!(
                    f,
                    "step not accepted after {tries} tries (last dt {dt:e} s)"
                )
            }
            Self::TimeStepTooSmall { dt, min_dt } => {
                write!(f, "time step {dt:e} s below minimum {min_dt:e} s")
            }
            Self::Component { component, message } => {
                write!(f, "{component}: {message}")
            }
        }
    }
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
