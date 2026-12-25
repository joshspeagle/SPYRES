// SPDX-License-Identifier: GPL-3.0-or-later
//! One error budget for every source of numerical error, and the per-phase
//! confidence report (`docs/design/spyres-engine-v030.md` §3.2).
//!
//! Each component that introduces error registers its sources and returns
//! [`EstimatorTerm`]s per try. The budget gives each source a share of the
//! total tolerance `eps(accuracy) = base * accuracy`; the step controller
//! sees only [`ErrorBudget::assess`]. Terms of one source in one try (one
//! Newton term per stage, for example) are **summed** before they are
//! compared with the share. Because the shares sum to one, keeping every
//! source within its share keeps the sum of the estimates within the total,
//! whichever recipe runs.
//!
//! **What the budget bounds.** It bounds the *estimates of one try*: the
//! local error each estimator reports for the step being judged. It does
//! not bound the global error of a run, which accumulates over steps and
//! depends on how errors propagate; that is measured against the science
//! targets on resolution ladders, never inferred from the budget.
//!
//! **Order in dt and remedy.** Every source states how its error scales
//! with the step ([`ErrorSource::dt_order`]) and what cures it
//! ([`ErrorSource::remedy`]). A source of order `0` (Newton termination,
//! inner solves, caches, remap, mesh) does not shrink when the step is cut,
//! so it never causes a cut: the engine leaves it out of the controller's
//! decision and records an excess at acceptance ([`BudgetExcess`]).
//!
//! **One norm.** Every estimate that is a norm of a per-unknown vector
//! uses [`weighted_rms`], with the time integrator's weights, over the real
//! unknowns of the layout (padding excluded).
//!
//! Prototypes: `P-TIME` (time estimator, controller use), `P-NEWTON`
//! (Newton termination share), `P-SPLIT` and `P-DIFF` (split and lag
//! shares), `P-MESH` (remap and mesh shares), `P-KERN` (cache share).

use crate::dial::Accuracy;
use crate::error::ConfigError;
use crate::state::Layout;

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
    /// Change of the state over the step (MESA's `varcontrol`, the mean
    /// weighted change of the structure unknowns). Not an error estimate:
    /// it contains changes that do not shrink with the step (a start model
    /// settling, the heat of instantaneous mixing), so it is a limit on the
    /// next step only ([`ErrorSource::is_limit`]): outside the budget's
    /// verdict, never a rejection, never a stall (`#2226`).
    Change,
}

impl ErrorSource {
    /// Every source, in budget order.
    pub const ALL: [Self; 10] = [
        Self::Time,
        Self::Newton,
        Self::InnerSolve,
        Self::Split,
        Self::Lag,
        Self::Burn,
        Self::Cache,
        Self::Remap,
        Self::Mesh,
        Self::Change,
    ];

    /// Whether this source is a limit on the next step and not an error:
    /// a finite ratio is reported but left out of [`Assessment::ratio`]
    /// and [`Assessment::limiting`], of rejections and of the stall rule,
    /// and the controller turns it into a bound on the next step
    /// ([`crate::time::Controller::limit`]); a non-finite ratio enters the
    /// verdict like an error's, so it is refused, never a bound.
    #[must_use]
    pub const fn is_limit(self) -> bool {
        matches!(self, Self::Change)
    }

    pub(crate) const fn slot(self) -> usize {
        self as usize
    }

    /// The lowest order in the step `dt` at which this source's error
    /// shrinks when the step is cut: `1` for time integration, splitting,
    /// lagged terms and burn integration (for [`ErrorSource::Time`] the
    /// integrator's own order applies), `0` for sources that do not depend
    /// on the step (Newton termination, inner solves, caches, the remap,
    /// mesh resolution). A source of order `0` never causes a step cut.
    #[must_use]
    pub const fn dt_order(self) -> u32 {
        match self {
            Self::Time
            | Self::Split
            | Self::Lag
            | Self::Burn
            | Self::Change => 1,
            Self::Newton
            | Self::InnerSolve
            | Self::Cache
            | Self::Remap
            | Self::Mesh => 0,
        }
    }

    /// What cures an excess of this source.
    #[must_use]
    pub const fn remedy(self) -> Remedy {
        match self {
            Self::Time
            | Self::Split
            | Self::Lag
            | Self::Burn
            | Self::Change => Remedy::ShorterStep,
            Self::Newton | Self::InnerSolve => Remedy::TighterSolve,
            Self::Cache => Remedy::Refresh,
            Self::Mesh => Remedy::Remesh,
            Self::Remap => Remedy::RecordAndContinue,
        }
    }
}

/// What cures an error source's excess over its share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remedy {
    /// A shorter step (the controller cuts it).
    ShorterStep,
    /// A tighter tolerance of the Newton or inner solve.
    TighterSolve,
    /// Re-evaluating cached microphysics exactly.
    Refresh,
    /// A finer mesh.
    Remesh,
    /// Nothing within the step: the excess is recorded and the run goes
    /// on (the remap, which runs before the tries).
    RecordAndContinue,
}

/// Weighted root-mean-square norm of `v` with weights `w`, over the real
/// unknowns of `layout` (padding rows are excluded from the sum and the
/// count): `sqrt(sum (v_i w_i)^2 / (n_zones * n_vars))`. Both vectors have
/// length `n_zones * layout.block_size()`; dimensionless when `w` is the
/// inverse scale of `v`.
#[must_use]
pub fn weighted_rms(layout: &Layout, v: &[f64], w: &[f64]) -> f64 {
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let mut s = 0.0;
    for (r, (a, b)) in v.iter().zip(w).enumerate() {
        if r % nb < nv {
            s += (a * b) * (a * b);
        }
    }
    let n = (v.len() / nb * nv).max(1);
    #[allow(clippy::cast_precision_loss)] // vector lengths stay far below 2^53
    let mean = s / n as f64;
    mean.sqrt()
}

/// The zone and value of the largest weighted entry `|v_i w_i|` over the
/// real unknowns of `layout` (the per-zone maximum behind
/// [`weighted_rms`]); zone `0` and `0` for an empty vector. A NaN entry is
/// reported as the maximum.
#[must_use]
pub fn weighted_max(layout: &Layout, v: &[f64], w: &[f64]) -> (usize, f64) {
    let (nv, nb) = (layout.n_vars(), layout.block_size().max(1));
    let mut best = (0, 0.0_f64);
    for (r, (a, b)) in v.iter().zip(w).enumerate() {
        let e = (a * b).abs();
        if r % nb < nv && (e > best.1 || (e.is_nan() && !best.1.is_nan())) {
            best = (r / nb, e);
        }
    }
    best
}

/// Number of error sources.
pub const N_SOURCES: usize = ErrorSource::ALL.len();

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
    /// Largest ratio of a source's estimate to its tolerance among the
    /// sources decided on; the try is within budget when this is at most
    /// one.
    pub ratio: f64,
    /// The source with the largest ratio, or `None` when no term was given.
    pub limiting: Option<ErrorSource>,
    /// Every source's ratio, indexed in [`ErrorSource::ALL`] order: the sum
    /// of that source's terms over its tolerance, zero for a source without
    /// terms.
    pub ratios: [f64; N_SOURCES],
}

impl Assessment {
    /// The ratio of one source (zero when it gave no term).
    #[must_use]
    pub const fn ratio_of(&self, source: ErrorSource) -> f64 {
        self.ratios[source.slot()]
    }
}

/// The error budget: a total tolerance and each source's share of it.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorBudget {
    base: f64,
    accuracy: Accuracy,
    shares: [f64; N_SOURCES],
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
        let mut s = [0.0; N_SOURCES];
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
    /// source. A limit source ([`ErrorSource::is_limit`]) keeps its share
    /// in the normalisation, so that every other source's tolerance is
    /// the same number it was when the limit counted as an error
    /// (`#2226`); it is still outside the budget's verdict.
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
        self.assess_where(terms, |_| true)
    }

    /// As [`ErrorBudget::assess`], with the sources for which `counts` is
    /// false left out of the ratio and the limiting source (their ratios
    /// are still reported in [`Assessment::ratios`]). The engine leaves out
    /// sources of order `0` in the step and sources its stall rule has
    /// recorded as a model approximation.
    #[must_use]
    pub fn assess_where(
        &self,
        terms: &[EstimatorTerm],
        counts: impl Fn(ErrorSource) -> bool,
    ) -> Assessment {
        let mut sums = [0.0; N_SOURCES];
        let mut order: Vec<ErrorSource> = Vec::with_capacity(N_SOURCES);
        for t in terms {
            if !order.contains(&t.source) {
                order.push(t.source);
            }
            sums[t.source.slot()] += t.value;
        }
        let mut best = Assessment {
            ratio: 0.0,
            limiting: None,
            ratios: [0.0; N_SOURCES],
        };
        for source in order {
            let (value, tol) = (sums[source.slot()], self.tolerance(source));
            let r = if value == 0.0 {
                0.0
            } else if tol > 0.0 {
                value / tol
            } else {
                f64::INFINITY
            };
            best.ratios[source.slot()] = r;
            // A limit source stays out of the verdict while it measures
            // something; a non-finite ratio (a NaN estimate, or a value
            // with no share) enters it as any error's would, so the
            // controller refuses it as before (`#2226`).
            if (source.is_limit() && r.is_finite()) || !counts(source) {
                continue;
            }
            if best.limiting.is_none() || r > best.ratio || r.is_nan() {
                best.ratio = r;
                best.limiting = Some(source);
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

/// The largest budget ratio a stalled source may have in an accepted step.
///
/// A source of order `q > 0` that stops shrinking with the step (the
/// engine's stall rule) is accepted and recorded as a
/// [`ModelApproximation`] while its ratio in the accepted try is at most
/// this value, that is while its estimate is at most ten times its share of
/// the budget. Above it, or when the estimate is not finite, the run stops
/// with [`crate::EngineError::StallOverLimit`]: the error is no longer a
/// small approximation the confidence report can carry. A fixed engine
/// constant, not a setting (decided by the project lead, `#2220`); every
/// [`ConfidenceReport`] records the value it was produced under.
pub const STALL_RATIO_LIMIT: f64 = 10.0;

/// A step accepted with an error that shortening the step did not reduce,
/// recorded as a model approximation (the engine's stall rule).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelApproximation {
    /// Model number of the accepted step.
    pub model_number: u64,
    /// The error source left out of the step decision.
    pub source: ErrorSource,
    /// That source's budget ratio in the accepted try (above one, at most
    /// [`STALL_RATIO_LIMIT`]).
    pub ratio: f64,
    /// Step of the earlier, longer try (s).
    pub dt_before: f64,
    /// That try's estimate of the source (dimensionless).
    pub estimate_before: f64,
    /// Step of the try that showed the stall (s).
    pub dt_after: f64,
    /// That try's estimate of the source (dimensionless).
    pub estimate_after: f64,
}

/// A step accepted with a source of order `0` in the step over its share
/// (see [`ErrorSource::dt_order`]): the excess did not cut the step and is
/// recorded with the source's remedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetExcess {
    /// Model number of the accepted step.
    pub model_number: u64,
    /// The source over its share.
    pub source: ErrorSource,
    /// Its budget ratio (above one).
    pub ratio: f64,
    /// What would cure it.
    pub remedy: Remedy,
}

/// The per-phase confidence report written with every run.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfidenceReport {
    /// Phases in time order.
    pub phases: Vec<PhaseRecord>,
    /// Every step accepted with an error recorded as a model
    /// approximation, in step order.
    pub approximations: Vec<ModelApproximation>,
    /// Every step accepted with a source of order `0` over its share, in
    /// step order.
    pub excesses: Vec<BudgetExcess>,
    /// The stall limit the run was held to ([`STALL_RATIO_LIMIT`]).
    pub stall_ratio_limit: f64,
}

impl Default for ConfidenceReport {
    /// An empty report under [`STALL_RATIO_LIMIT`].
    fn default() -> Self {
        Self {
            phases: Vec::new(),
            approximations: Vec::new(),
            excesses: Vec::new(),
            stall_ratio_limit: STALL_RATIO_LIMIT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        weighted_max, weighted_rms, ErrorBudget, ErrorSource, EstimatorTerm,
    };
    use crate::dial::Accuracy;
    use crate::state::{LayoutBuilder, StructVar, VarClass};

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
        // 1.5e-4 over the rounded tolerance 2e-4 * 0.75.
        assert!((a.ratio_of(ErrorSource::Time) - 1.0).abs() < 1e-15);
        assert_eq!(a.ratio_of(ErrorSource::Newton), 2.0);
        assert_eq!(a.ratio_of(ErrorSource::Burn), 0.0);
    }

    #[test]
    fn excluding_a_source_keeps_its_ratio_but_not_its_vote() {
        let b = ErrorBudget::new(
            1.0,
            Accuracy::One,
            &[(ErrorSource::Time, 0.5), (ErrorSource::Split, 0.5)],
        )
        .unwrap();
        let terms = [
            EstimatorTerm {
                source: ErrorSource::Split,
                value: 2.0,
            },
            EstimatorTerm {
                source: ErrorSource::Time,
                value: 0.25,
            },
        ];
        let a = b.assess_where(&terms, |s| s != ErrorSource::Split);
        assert_eq!((a.ratio, a.limiting), (0.5, Some(ErrorSource::Time)));
        assert_eq!(a.ratio_of(ErrorSource::Split), 4.0);
        assert_eq!(b.assess(&terms).limiting, Some(ErrorSource::Split));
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

    #[test]
    fn terms_of_one_source_are_summed_before_the_share() {
        let b = ErrorBudget::new(
            1.0,
            Accuracy::One,
            &[(ErrorSource::Time, 0.5), (ErrorSource::Newton, 0.5)],
        )
        .unwrap();
        let newton = |value| EstimatorTerm {
            source: ErrorSource::Newton,
            value,
        };
        // Two stages each at 0.3 of a 0.5 share: 1.2 in sum, not 0.6.
        let a = b.assess(&[newton(0.25), newton(0.35)]);
        assert_eq!(a.ratio_of(ErrorSource::Newton), 1.2);
        assert_eq!(a.limiting, Some(ErrorSource::Newton));
    }

    #[test]
    fn the_norm_ignores_padding_rows() {
        let mut lb = LayoutBuilder::default();
        lb.push(VarClass::Structure(StructVar::LnT)).unwrap();
        lb.push(VarClass::Structure(StructVar::LnRho)).unwrap();
        let padded = lb.build(|_| 4);
        // Two zones of two real unknowns and two padding rows; padding
        // entries are non-zero here to show they are not read.
        let v = [3.0, 4.0, 9.0, 9.0, 0.0, 0.0, 9.0, 9.0];
        let w = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        // sqrt((9 + 16) / 4) = 2.5.
        assert_eq!(weighted_rms(&padded, &v, &w), 2.5);
    }

    #[test]
    fn weighted_max_finds_the_zone_of_the_largest_entry_and_skips_padding() {
        let mut lb = LayoutBuilder::default();
        lb.push(VarClass::Structure(StructVar::LnT)).unwrap();
        let layout = lb.build(|_| 2);
        // Zone-major, block 2: zone 1's real entry 3 * 2 is the largest;
        // the padding entry 100 of zone 2 is ignored.
        let v = [1.0, 0.0, 3.0, 0.0, 2.0, 100.0];
        let w = [1.0, 1.0, 2.0, 1.0, 1.0, 1.0];
        assert_eq!(weighted_max(&layout, &v, &w), (1, 6.0));
    }

    #[test]
    fn only_sources_that_shrink_with_the_step_have_an_order() {
        for s in ErrorSource::ALL {
            let shrinks = matches!(
                s,
                ErrorSource::Time
                    | ErrorSource::Split
                    | ErrorSource::Lag
                    | ErrorSource::Burn
                    // Shrinks in smooth evolution; a limit, not an error.
                    | ErrorSource::Change
            );
            assert_eq!(s.dt_order() > 0, shrinks, "{s:?}");
            assert_eq!(
                s.remedy() == super::Remedy::ShorterStep,
                shrinks,
                "{s:?}"
            );
        }
    }
}
