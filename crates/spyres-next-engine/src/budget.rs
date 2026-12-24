// SPDX-License-Identifier: GPL-3.0-or-later
//! One error budget for every source of numerical error, and the per-phase
//! confidence report (`docs/design/spyres-engine-v030.md` §3.2).
//!
//! Each component that introduces error registers its sources and returns
//! one [`EstimatorTerm`] per source per try. The budget gives each source a
//! share of the total tolerance `eps(accuracy) = base * accuracy`; the step
//! controller sees only [`ErrorBudget::assess`]. Because the shares sum to
//! one, keeping every source within its share keeps the sum of the
//! estimates within the total, whichever recipe runs.
//!
//! Prototypes: `P-TIME` (time estimator, controller use), `P-NEWTON`
//! (Newton termination share), `P-SPLIT` and `P-DIFF` (split and lag
//! shares), `P-MESH` (remap and mesh shares), `P-KERN` (cache share).

use crate::dial::Accuracy;
use crate::error::ConfigError;

/// A source of numerical error with its own estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ErrorSource {
    /// Local time-integration error (embedded estimate).
    Time,
    /// Error left by terminating Newton early.
    Newton,
    /// Inner solves (convection root, EOS inversions, atmosphere).
    InnerSolve,
    /// Operator-splitting error.
    Split,
    /// Lagged (explicitly frozen) terms.
    Lag,
    /// Per-zone burn integration.
    Burn,
    /// Lossy microphysics caches.
    Cache,
    /// Conservative remap after remeshing.
    Remap,
    /// Spatial truncation (mesh resolution).
    Mesh,
}

impl ErrorSource {
    /// Every source, in budget order.
    pub const ALL: [Self; 9] = [
        Self::Time,
        Self::Newton,
        Self::InnerSolve,
        Self::Split,
        Self::Lag,
        Self::Burn,
        Self::Cache,
        Self::Remap,
        Self::Mesh,
    ];

    const fn slot(self) -> usize {
        self as usize
    }
}

/// One estimate of one source's error over one try.
///
/// `value` is a weighted root-mean-square relative error (dimensionless),
/// with the weights of the time integrator's error norm, so estimates from
/// different sources are comparable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimatorTerm {
    /// The source estimated.
    pub source: ErrorSource,
    /// Estimated error (dimensionless).
    pub value: f64,
}

impl EstimatorTerm {
    /// A term reporting zero error from `source`.
    #[must_use]
    pub const fn zero(source: ErrorSource) -> Self {
        Self { source, value: 0.0 }
    }
}

/// The result of checking a try's estimates against the budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Assessment {
    /// Largest ratio of a source's estimate to its tolerance; the try is
    /// within budget when this is at most one.
    pub ratio: f64,
    /// The source with the largest ratio, or `None` when no term was given.
    pub limiting: Option<ErrorSource>,
}

/// The error budget: a total tolerance and each source's share of it.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorBudget {
    base: f64,
    accuracy: Accuracy,
    shares: [f64; 9],
}

impl ErrorBudget {
    /// A budget with total tolerance `base * accuracy.factor()` and the given
    /// shares. Sources not listed get share zero, and an estimate from such
    /// a source is a configuration error caught at assessment.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Budget`] when `base` is not positive and
    /// finite, a share is negative, or the shares do not sum to one within
    /// `1e-12`.
    pub fn new(
        base: f64,
        accuracy: Accuracy,
        shares: &[(ErrorSource, f64)],
    ) -> Result<Self, ConfigError> {
        if !(base.is_finite() && base > 0.0) {
            return Err(ConfigError::Budget(format!("base tolerance {base}")));
        }
        let mut s = [0.0; 9];
        for &(src, share) in shares {
            if !(share.is_finite() && share >= 0.0) {
                return Err(ConfigError::Budget(format!(
                    "{src:?} share {share}"
                )));
            }
            s[src.slot()] += share;
        }
        let total: f64 = s.iter().sum();
        if (total - 1.0).abs() > 1e-12 {
            return Err(ConfigError::Budget(format!("shares sum to {total}")));
        }
        Ok(Self {
            base,
            accuracy,
            shares: s,
        })
    }

    /// Total tolerance `eps(accuracy)` (dimensionless).
    #[must_use]
    pub fn total(&self) -> f64 {
        self.base * self.accuracy.factor()
    }

    /// The accuracy dial setting.
    #[must_use]
    pub const fn accuracy(&self) -> Accuracy {
        self.accuracy
    }

    /// Tolerance of one source (dimensionless); zero for an unregistered
    /// source.
    #[must_use]
    pub fn tolerance(&self, source: ErrorSource) -> f64 {
        self.total() * self.shares[source.slot()]
    }

    /// Checks a try's estimates against the budget.
    ///
    /// A non-zero estimate from a source with zero share gives an infinite
    /// ratio: an unregistered error source rejects the try rather than being
    /// ignored.
    #[must_use]
    pub fn assess(&self, terms: &[EstimatorTerm]) -> Assessment {
        let mut best = Assessment {
            ratio: 0.0,
            limiting: None,
        };
        for t in terms {
            let tol = self.tolerance(t.source);
            let r = if t.value == 0.0 {
                0.0
            } else if tol > 0.0 {
                t.value / tol
            } else {
                f64::INFINITY
            };
            if best.limiting.is_none() || r > best.ratio || r.is_nan() {
                best = Assessment {
                    ratio: r,
                    limiting: Some(t.source),
                };
            }
        }
        best
    }
}

/// Confidence flag for one evolutionary phase of a coarse run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// The phase is expected to lie within band.
    High,
    /// The phase may leave the band; rerun finer to trust it.
    Low,
}

/// One phase's entry in the confidence report.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseRecord {
    /// Phase label from the event segmentation (for example a burning stage).
    pub label: String,
    /// First model number of the phase.
    pub first_model: u64,
    /// Last model number of the phase.
    pub last_model: u64,
    /// Largest budget ratio over accepted steps in the phase.
    pub max_ratio: f64,
    /// The flag.
    pub confidence: Confidence,
    /// Model approximations active in the phase (names of components at
    /// fidelity below `full`); empty at `full`.
    pub approximations: Vec<&'static str>,
    /// Zone evaluations that fell back from an approximation or a native
    /// provider to the full model or oracle.
    pub fallbacks: u64,
}

/// The per-phase confidence report written with every run.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConfidenceReport {
    /// Phases in time order.
    pub phases: Vec<PhaseRecord>,
}

#[cfg(test)]
mod tests {
    use super::{ErrorBudget, ErrorSource, EstimatorTerm};
    use crate::dial::Accuracy;

    #[test]
    fn budget_scales_with_accuracy_and_names_the_limiting_source() {
        let b = ErrorBudget::new(
            1e-4,
            Accuracy::Two,
            &[(ErrorSource::Time, 0.75), (ErrorSource::Newton, 0.25)],
        )
        .unwrap();
        assert_eq!(b.total(), 2e-4);
        assert_eq!(b.tolerance(ErrorSource::Newton), 5e-5);
        let a = b.assess(&[
            EstimatorTerm {
                source: ErrorSource::Time,
                value: 1.5e-4,
            },
            EstimatorTerm {
                source: ErrorSource::Newton,
                value: 1e-4,
            },
        ]);
        assert_eq!(a.limiting, Some(ErrorSource::Newton));
        assert_eq!(a.ratio, 2.0);
    }

    #[test]
    fn unregistered_source_with_nonzero_error_rejects() {
        let b =
            ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Time, 1.0)])
                .unwrap();
        let a = b.assess(&[EstimatorTerm {
            source: ErrorSource::Cache,
            value: 1e-9,
        }]);
        assert!(a.ratio.is_infinite());
        assert!(ErrorBudget::new(
            1e-4,
            Accuracy::One,
            &[(ErrorSource::Time, 0.5)]
        )
        .is_err());
    }
}
