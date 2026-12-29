// SPDX-License-Identifier: GPL-3.0-or-later
//! Operator splitting (prototype `P-SPLIT`).
//!
//! A step is a sequence of operator stages. The monolithic sequence is a
//! single structure solve with every coupled process inside Newton; Strang
//! splitting wraps the structure solve in two half-steps of the split
//! operators. Correctors (SDC, coupled sets) belong to the operators that
//! need them ([`crate::transport::Corrector`]).

use crate::budget::EstimatorTerm;
use crate::recipe::Component;

/// An operator applied in one stage of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitOp {
    /// The implicit structure solve (with every coupled process).
    Structure,
    /// The split transport operator ([`crate::transport::Transport`]).
    Transport,
    /// The split burn operator ([`crate::burn::BurnCoupling`]).
    Burn,
    /// Mass gain or loss in the outer layers over the stage
    /// ([`crate::mesh::Mesh::change_mass`]), at the external rate when one
    /// is set ([`crate::Engine::set_mass_rate`]) and otherwise at the mesh's
    /// own ([`crate::mesh::Mesh::mass_rate`]).
    MassChange,
    /// Convective premixing of the trial before the try's other stages
    /// ([`crate::transport::Transport::premix`]); a recipe without
    /// premixing leaves the stage out of its sequence.
    Premix,
}

/// One stage of the split sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitStage {
    /// The operator.
    pub op: SplitOp,
    /// Its share of the step (dimensionless, in `(0, 1]`).
    pub fraction: f64,
}

/// Reason an adaptive splitting pass did not accept and requested a
/// `0.5 * dt` retry (or reported a poisoned internal lock).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveRetryReason {
    /// Total pass cap exhausted while the splitting error remained above limit.
    PassLimit,
    /// Splitting error failed to contract by the required factor between passes.
    Contraction,
    /// Splitting error estimate was `NaN` or infinite.
    NonFiniteError,
    /// Configured splitting limit was non-finite or `<= 0`.
    InvalidLimit,
    /// Internal adaptive-splitting lock was poisoned (fatal).
    Poisoned,
}

impl AdaptiveRetryReason {
    /// Control name reported on [`crate::error::RetryCause::Limit`].
    #[must_use]
    pub const fn control(self) -> &'static str {
        match self {
            Self::PassLimit => "adaptive_split_pass_limit",
            Self::Contraction => "adaptive_split_pass_contraction",
            Self::NonFiniteError => "adaptive_split_nonfinite_error",
            Self::InvalidLimit => "adaptive_split_invalid_limit",
            Self::Poisoned => "adaptive_split_poisoned",
        }
    }
}

/// The splitting scheme (prototype `P-SPLIT`: Lie, Strang, Strang with SDC,
/// monolithic).
///
/// Contract: the sequence holds exactly one [`SplitOp::Structure`] stage;
/// the fractions of each operator sum to one. `estimate` reports the
/// splitting error of the last step ([`crate::budget::ErrorSource::Split`]).
pub trait Splitting: Component {
    /// The stage sequence of one step.
    fn stages(&self) -> &[SplitStage];

    /// Splitting-error estimate of the last step.
    fn estimate(&self) -> EstimatorTerm;

    /// Resets per-try adaptive-contraction pass state at the start of an
    /// attempt.
    fn reset_adaptive_pass(&self) {}

    /// Evaluates whether to run an extra `(Transport, Structure)` corrector
    /// pass after `pass` structure solves against split-error tolerance
    /// `limit`. Returns `Ok(true)` to take another pass, `Ok(false)` to
    /// accept the attempt's pass count, or `Err(reason)` to retry at `0.5x dt`
    /// (or fail fatally on [`AdaptiveRetryReason::Poisoned`]).
    ///
    /// # Errors
    /// Returns an [`AdaptiveRetryReason`] when contraction fails, the pass cap
    /// is exhausted, an input is non-finite/invalid, or internal state is
    /// poisoned.
    fn adaptive_pass(
        &self,
        _pass: usize,
        _limit: f64,
    ) -> Result<bool, AdaptiveRetryReason> {
        Ok(false)
    }
}
