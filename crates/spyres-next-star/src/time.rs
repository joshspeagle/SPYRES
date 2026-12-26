// SPDX-License-Identifier: GPL-3.0-or-later
//! Time stepping of the toy baseline: backward Euler with MESA-style
//! change limits, a MESA-style controller, Newton policies and Lie
//! splitting.
//!
//! The "estimates" here are not error estimates but MESA's step-size
//! heuristics expressed in the engine's budget: the time estimate is the
//! mean weighted absolute change of the structure unknowns over the step
//! (in the spirit of MESA's `varcontrol`), the burn estimate is the largest relative abundance
//! change ([`crate::burn`]), and the Newton estimate is the error left at
//! termination. The recipe sets each source's tolerance to its MESA-style
//! target times a resolution coefficient (see [`crate::recipe`]).

use spyres_next_engine::budget::{Assessment, ErrorSource, EstimatorTerm};
use spyres_next_engine::error::SolveError;
use spyres_next_engine::newton::{
    Globalization, IterationRecord, Termination, Verdict,
};
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{Layout, StructVar, VarClass};
use spyres_next_engine::time::{
    Controller, Integrator, PastStep, Rails, StageCoefficients, StepDecision,
};
use spyres_next_engine::Component;

/// Floor of the luminosity weight, as a fraction of the largest `|L|`.
const L_FLOOR: f64 = 1e-3;

/// The last try `(x0, x1, h)` and the previous accepted step `(dx, h)`.
type LteMemory = (Option<(Vec<f64>, Vec<f64>, f64)>, Option<(Vec<f64>, f64)>);

/// Block size and structure-variable offsets the diagnostic names were
/// built for.
type NamesKey = (usize, [Option<usize>; 4]);

/// Backward Euler whose time estimate follows MESA's `varcontrol`: the
/// mean over all unknowns of the weighted absolute change over the step,
/// with weight 1 on `ln rho`, `ln T`, `ln r` (so a change is a relative
/// change) and `1 / max(|L_k|, 1e-3 max|L|)` on `L`.
///
/// A mean of absolute values (an L1 norm) and not an RMS: when a convective
/// boundary engulfs one cell of different composition, that cell's
/// structure jumps by a few percent whatever the step, and an RMS lets that
/// one cell drive the step to zero, while the mean weighs it by its share
/// of the unknowns.
///
/// Optionally (`lte`), the time estimate is instead an estimate of the
/// local error of the backward Euler step: half the second difference of
/// the weighted unknowns, `|dx_n - (h_n / h_{n-1}) dx_{n-1}| h_n / (h_n +
/// h_{n-1})` (`dx` the change over a step, `h` the step), averaged over the
/// unknowns like the change measure. Backward Euler's error per step is
/// `h^2 x'' / 2`, which this approximates with the previous accepted step;
/// the first step, with no previous step, uses the change measure.
#[derive(Debug, Default)]
pub struct BeVarcontrol {
    /// Local-error estimate instead of the change measure.
    pub lte: bool,
    /// The last estimate's `(x0, x1, h)` and the previous accepted step's
    /// `(dx, h)`.
    memory: std::sync::Mutex<LteMemory>,
    /// With `lte`, no time estimate on a step without a previous one.
    pub first_step_free: bool,
    /// Variable names by position in a block, for diagnostics, with the
    /// block size and structure offsets they were built for.
    names: std::sync::Mutex<(NamesKey, Vec<&'static str>)>,
    /// Start each solve from a linear extrapolation of the two most recent
    /// accepted states (`#2225`).
    pub predict: bool,
}

impl BeVarcontrol {
    /// Records the cell and variable of the largest contribution and the
    /// share of the estimate outside the 5 and 20 largest contributions.
    fn mask_edge(mut c: Vec<f64>, _len: usize, nb: usize) -> Vec<f64> {
        let nb = nb.max(1);
        for (r, v) in c.iter_mut().enumerate() {
            if crate::diag::excluded(r / nb) {
                *v = 0.0;
            }
        }
        c
    }

    fn record(&self, c: &[f64]) {
        if !crate::diag::enabled() {
            return;
        }
        let Ok(names) = self.names.lock() else {
            return;
        };
        let nb = names.1.len().max(1);
        let (top, [rest5, rest20]) = crate::diag::concentration(c, [5, 20]);
        crate::diag::set(
            "time",
            format!(
                "cell {} {} outside_top5 {:.3} outside_top20 {:.3}",
                top / nb,
                names.1.get(top % nb).copied().unwrap_or("?"),
                rest5,
                rest20
            ),
        );
    }
}

impl Clone for BeVarcontrol {
    fn clone(&self) -> Self {
        let mut c = Self::new(self.lte);
        c.predict = self.predict;
        c
    }
}

impl BeVarcontrol {
    /// The change measure (`lte = false`) or the local-error estimate.
    #[must_use]
    pub fn new(lte: bool) -> Self {
        Self {
            lte,
            memory: std::sync::Mutex::new((None, None)),
            names: std::sync::Mutex::new(((0, [None; 4]), Vec::new())),
            first_step_free: lte,
            predict: false,
        }
    }
}

impl Component for BeVarcontrol {
    fn name(&self) -> &'static str {
        "backward-euler-varcontrol"
    }

    /// The local-error memory is per zone of the old mesh: dropped, so the
    /// next estimate is a first step's (`#2222`).
    fn on_remesh(&mut self) {
        if let Ok(mut m) = self.memory.lock() {
            *m = (None, None);
        }
    }

    /// The local-error memory: a tag then the last estimate's `x0`, `x1`
    /// and `h`; a tag then the previous accepted step's `dx` and `h`
    /// ([`crate::snap`] encoding). Both are absent without `lte`.
    fn snapshot(&self) -> Vec<f64> {
        let (last, prev) = self
            .memory
            .lock()
            .map_or_else(|_| Default::default(), |m| m.clone());
        let mut w = crate::snap::Writer::default();
        w.tag(last.is_some());
        if let Some((x0, x1, h)) = &last {
            w.vec(x0).vec(x1).num(*h);
        }
        w.tag(prev.is_some());
        if let Some((dx, h)) = &prev {
            w.vec(dx).num(*h);
        }
        w.0
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        let mut r = crate::snap::Reader::new(data);
        let last = if r.tag()? {
            Some((r.vec()?, r.vec()?, r.num()?))
        } else {
            None
        };
        let prev = if r.tag()? {
            Some((r.vec()?, r.num()?))
        } else {
            None
        };
        r.finish()?;
        *self.memory.lock().map_err(|_| "poisoned memory")? = (last, prev);
        Ok(())
    }

    /// The local-error estimate is a time error; the change measure is a
    /// limit on the next step ([`ErrorSource::Change`], `#2226`).
    fn error_sources(&self) -> &'static [ErrorSource] {
        if self.lte {
            &[ErrorSource::Time]
        } else {
            &[ErrorSource::Change]
        }
    }
}

impl Integrator for BeVarcontrol {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn predictor_depth(&self) -> usize {
        if self.predict {
            2
        } else {
            0
        }
    }

    /// `x += (dt / dt_0) (x_0 - x_1)`, with `x_0` the most recent accepted
    /// state (reached by a step `dt_0`) and `x_1` the one before: the last
    /// step's change, scaled to `dt`, added to the solve's start `x`
    /// whatever it is (a stage before the structure solve may have moved
    /// it from `x_0`). Nothing moves without two accepted states on the
    /// current mesh.
    fn predict(&self, past: &[PastStep], dt: f64, x: &mut [f64]) {
        let (Some(p0), Some(p1)) = (past.first(), past.get(1)) else {
            return;
        };
        if p0.x.len() != x.len() || p1.x.len() != x.len() {
            return;
        }
        if p0.dt.is_nan() || p0.dt <= 0.0 {
            return;
        }
        let r = dt / p0.dt;
        for ((xi, a), b) in x.iter_mut().zip(&p0.x).zip(&p1.x) {
            *xi += r * (a - b);
        }
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        const VARS: [StructVar; 4] = [
            StructVar::LnRho,
            StructVar::LnT,
            StructVar::LnR,
            StructVar::Lum,
        ];
        let nb = layout.block_size();
        let key = (nb, VARS.map(|v| layout.offset(VarClass::Structure(v))));
        if let Ok(mut names) = self.names.lock() {
            if names.0 != key {
                names.1 = (0..nb)
                    .map(|i| {
                        VARS.iter()
                            .zip(key.1)
                            .find(|(_, o)| *o == Some(i))
                            .map_or("x", |(v, _)| match v {
                                StructVar::LnRho => "lnRho",
                                StructVar::LnT => "lnT",
                                StructVar::LnR => "lnR",
                                _ => "L",
                            })
                    })
                    .collect();
                names.0 = key;
            }
        }
        let lum = layout.offset(VarClass::Structure(StructVar::Lum));
        let nv = layout.n_vars();
        let l_max = lum.map_or(0.0, |o| {
            x.iter()
                .skip(o)
                .step_by(nb)
                .fold(0.0_f64, |a, v| a.max(v.abs()))
        });
        for (r, wi) in w.iter_mut().enumerate() {
            let i = r % nb;
            *wi = if i >= nv {
                0.0
            } else if Some(i) == lum {
                1.0 / x[r].abs().max(L_FLOOR * l_max).max(f64::MIN_POSITIVE)
            } else {
                1.0
            };
        }
    }

    fn estimate(
        &self,
        history: &[Vec<f64>],
        weights: &[f64],
        dt: f64,
    ) -> EstimatorTerm {
        let (x0, x1) = (&history[0], &history[history.len() - 1]);
        let n = weights.iter().filter(|w| **w != 0.0).count().max(1);
        if self.lte {
            if let Ok(mut mem) = self.memory.lock() {
                let same = |a: &[f64], b: &[f64]| {
                    a.len() == b.len()
                        && a.iter().zip(b).zip(weights).all(|((p, q), w)| {
                            *w == 0.0 || p.to_bits() == q.to_bits()
                        })
                };
                // A new step starts from the end of the last estimate's try:
                // that try was accepted.
                let accepted = mem.0.as_ref().and_then(|(a, b, h)| {
                    (same(b, x0) && !same(a, x0)).then(|| {
                        (
                            b.iter()
                                .zip(a)
                                .map(|(p, q)| p - q)
                                .collect::<Vec<_>>(),
                            *h,
                        )
                    })
                });
                if let Some(acc) = accepted {
                    mem.1 = Some(acc);
                }
                // Reuse the buffers of the last estimate.
                match &mut mem.0 {
                    Some((a, b, h))
                        if a.len() == x0.len() && b.len() == x1.len() =>
                    {
                        a.copy_from_slice(x0);
                        b.copy_from_slice(x1);
                        *h = dt;
                    }
                    last => *last = Some((x0.clone(), x1.clone(), dt)),
                }
                if let Some((dx_prev, h_prev)) = &mem.1 {
                    if dx_prev.len() == x0.len() && *h_prev > 0.0 {
                        let r = dt / h_prev;
                        let c: Vec<f64> = (0..x0.len())
                            .map(|i| {
                                ((x1[i] - x0[i]) - r * dx_prev[i]).abs()
                                    * weights[i]
                            })
                            .collect();
                        let c = Self::mask_edge(
                            c,
                            weights.len(),
                            self.names.lock().map(|n| n.1.len()).unwrap_or(1),
                        );
                        self.record(&c);
                        let s: f64 = c.iter().sum();
                        #[allow(clippy::cast_precision_loss)]
                        let value = s / n as f64 * dt / (dt + h_prev);
                        return EstimatorTerm {
                            source: ErrorSource::Time,
                            value,
                        };
                    }
                }
                // No previous accepted step: no information on the error
                // (the change measure is not an error and cut the first
                // step 16-fold); the rails bound the next step.
                if self.first_step_free {
                    crate::diag::set("time", "first step: no estimate".into());
                    return EstimatorTerm {
                        source: ErrorSource::Time,
                        value: 0.0,
                    };
                }
            }
        }
        let c: Vec<f64> = x0
            .iter()
            .zip(x1)
            .zip(weights)
            .map(|((a, b), w)| ((b - a) * w).abs())
            .collect();
        let c = Self::mask_edge(
            c,
            weights.len(),
            self.names.lock().map(|n| n.1.len()).unwrap_or(1),
        );
        self.record(&c);
        let s: f64 = c.iter().sum();
        #[allow(clippy::cast_precision_loss)] // unknown counts stay below 2^53
        let value = s / n as f64;
        // The change measure is not a time error (`#2226`).
        EstimatorTerm {
            source: if self.lte {
                ErrorSource::Time
            } else {
                ErrorSource::Change
            },
            value,
        }
    }
}

/// MESA-style step control: accept a try whose largest budget ratio is at
/// most `reject_above`, and propose `dt * min(max_factor, safety / ratio)`
/// for the next step (the rails then cap growth and size); otherwise
/// retry with `dt * max(min_factor, safety / ratio)`. A failed solve is
/// retried at `dt * retry_factor`.
///
/// The default `reject_above` is infinite: as in MESA with its default
/// controls (the `*_hard_limit` controls off), the change limits only set
/// the next step and never reject a converged one. The change caused by a
/// convective boundary engulfing a cell of different composition does not
/// shrink with the step, so a finite rejection threshold can drive the
/// step to zero there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MesaController {
    /// Largest accepted budget ratio (infinite: never reject).
    pub reject_above: f64,
    /// Safety factor on the proposed step.
    pub safety: f64,
    /// Largest step multiplier.
    pub max_factor: f64,
    /// Smallest step multiplier on a rejection.
    pub min_factor: f64,
    /// Step multiplier after a failed solve.
    pub retry_factor: f64,
    /// Exponent on `safety / ratio`: `1` for change limits, `1/2` for a
    /// first-order method's local error (`~ dt^2`).
    pub exponent: f64,
}

impl Default for MesaController {
    fn default() -> Self {
        Self {
            reject_above: f64::INFINITY,
            safety: 0.9,
            max_factor: 2.0,
            min_factor: 0.2,
            retry_factor: 0.5,
            exponent: 1.0,
        }
    }
}

impl Component for MesaController {
    fn name(&self) -> &'static str {
        "mesa-style-controller"
    }
}

impl Controller for MesaController {
    fn decide(
        &mut self,
        dt: f64,
        a: &Assessment,
        _order: u32,
        _rails: &Rails,
    ) -> StepDecision {
        // LAB (arm B): exponent 0 leaves the step to the rails; a ratio
        // over `reject_above` is a veto. A non-finite ratio is refused
        // whatever the veto: an infinite veto means "do not judge finite
        // ratios", not "accept overflow" (`#2226`; the head accepted an
        // infinite ratio under an infinite veto).
        #[allow(clippy::float_cmp)]
        if self.exponent == 0.0 {
            if !a.ratio.is_finite() || a.ratio > self.reject_above {
                let f = if a.ratio.is_finite() {
                    (self.safety / a.ratio).max(self.min_factor)
                } else {
                    self.min_factor
                };
                return StepDecision::Reject { retry_dt: dt * f };
            }
            return StepDecision::Accept { next_dt: f64::MAX };
        }
        let factor = if a.ratio > 0.0 {
            <spyres_next_num::Exact as spyres_next_num::MathPolicy>::pow(
                self.safety / a.ratio,
                self.exponent,
            )
        } else {
            self.max_factor
        };
        if a.ratio.is_nan() || a.ratio > self.reject_above {
            let f = if a.ratio.is_finite() {
                factor.max(self.min_factor)
            } else {
                self.min_factor
            };
            StepDecision::Reject { retry_dt: dt * f }
        } else {
            StepDecision::Accept {
                next_dt: dt * factor.min(self.max_factor),
            }
        }
    }

    /// The change measure's bound on the next step: the accepted branch of
    /// [`Controller::decide`] for that ratio alone, so that the bound and
    /// the budget's own proposal together give the step the joint ratio
    /// gave when the change measure counted as an error (`#2226`); none
    /// with exponent `0` (MESA's limits set the step). A NaN ratio gives
    /// a NaN bound, never `max_factor` (the engine refuses it).
    fn limit(&self, dt: f64, ratio: f64) -> f64 {
        if ratio.is_nan() {
            return f64::NAN;
        }
        #[allow(clippy::float_cmp)]
        if self.exponent == 0.0 {
            return f64::MAX;
        }
        let factor = if ratio > 0.0 {
            <spyres_next_num::Exact as spyres_next_num::MathPolicy>::pow(
                self.safety / ratio,
                self.exponent,
            )
        } else {
            self.max_factor
        };
        dt * factor.min(self.max_factor)
    }

    fn on_failure(
        &mut self,
        dt: f64,
        _failure: &SolveError,
        _rails: &Rails,
    ) -> f64 {
        dt * self.retry_factor
    }
}

/// Newton termination on the estimated remaining error: with correction
/// norm `c` and contraction `q` (ratio to the previous norm), the error
/// left is `c q / (1 - q)` once `q < 0.9`, and `c` before that. Stops when
/// it is at most [`RemainingError::STOP_FRACTION`] of the tolerance;
/// reports divergence when the correction grows by more than a factor 2 at
/// the third iteration or later (from iteration
/// [`crate::sticky::GROWTH_TEST_FROM_WHEN_LATCHING`] while MESA's
/// `make_gradr_sticky_in_solver_iters` rule holds, [`RemainingError::latch`]),
/// or is not finite.
///
/// Stopping well inside the tolerance keeps the Newton term of the budget
/// at a ratio of at most 0.1, so it never sets the step: the controller
/// sees only the largest ratio, and a solver term sitting near 1 would hold
/// the step fixed however small the change limits are.
#[derive(Debug, Clone, Default)]
pub struct RemainingError {
    remaining: f64,
    /// Whether the latch rule holds in the current solve
    /// ([`crate::sticky::GradrSticky::active_flag`]); `None` (no latch)
    /// keeps the growth test from the third iteration.
    pub latch: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// At the first iteration of a solve started from a trusted
    /// prediction, take the ratio of the correction to the prediction's
    /// displacement as the contraction when below 0.5, so a solve can stop
    /// after one iteration (`#2225`,
    /// [`spyres_next_engine::newton::IterationRecord::prediction`]).
    pub use_prediction: bool,
}

impl RemainingError {
    /// Fraction of the Newton tolerance at which iteration stops.
    pub const STOP_FRACTION: f64 = 0.1;

    /// The rule, reading the prediction's displacement when
    /// `use_prediction` is set.
    #[must_use]
    pub fn with_prediction(use_prediction: bool) -> Self {
        Self {
            remaining: 0.0,
            latch: None,
            use_prediction,
        }
    }

    /// The rule, deferring the growth test while the latch rule read
    /// through `latch` holds ([`RemainingError::latch`]).
    #[must_use]
    pub fn with_latch(
        self,
        latch: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            latch: Some(latch),
            ..self
        }
    }
}

impl Termination for RemainingError {
    fn check(&mut self, rec: &IterationRecord, tol: f64) -> Verdict {
        let c = rec.correction_norm;
        // Lab diagnostic (`#2222`): the first correction of each solve.
        if rec.iteration == 1 && std::env::var("STAR_NEWTON_DEBUG").is_ok() {
            eprintln!(
                "newton-first: correction {c:.3e} max {:.3e} zone {} tol {tol:.3e}",
                rec.max_correction, rec.max_zone
            );
        }
        if !c.is_finite() {
            return Verdict::Diverged;
        }
        let q = rec.contraction.unwrap_or_else(|| {
            rec.prediction
                .filter(|_| self.use_prediction)
                .map(|d| c / d)
                .filter(|q| *q < 0.5)
                .unwrap_or(1.0)
        });
        let latching = self
            .latch
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed));
        let growth_from = if latching {
            crate::sticky::GROWTH_TEST_FROM_WHEN_LATCHING
        } else {
            3
        };
        if rec.iteration >= growth_from && q > 2.0 {
            return Verdict::Diverged;
        }
        self.remaining = if q < 0.9 { c * q / (1.0 - q) } else { c };
        if self.remaining <= Self::STOP_FRACTION * tol {
            Verdict::Converged
        } else {
            Verdict::Continue
        }
    }

    fn remaining_error(&self) -> f64 {
        self.remaining
    }
}

/// Trust region on the logarithmic unknowns: scales the whole correction
/// so that no `ln rho`, `ln T` or `ln r` changes by more than `max_dln`
/// in one iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrustRegion {
    /// Largest change of a logarithmic unknown per iteration.
    pub max_dln: f64,
}

impl Default for TrustRegion {
    fn default() -> Self {
        Self { max_dln: 0.5 }
    }
}

impl Globalization for TrustRegion {
    fn limit(&mut self, layout: &Layout, _x: &[f64], dx: &mut [f64]) -> f64 {
        let nb = layout.block_size();
        let logs: Vec<usize> =
            [StructVar::LnRho, StructVar::LnT, StructVar::LnR]
                .iter()
                .filter_map(|v| layout.offset(VarClass::Structure(*v)))
                .collect();
        let big = dx
            .iter()
            .enumerate()
            .filter(|(r, _)| logs.contains(&(r % nb)))
            .fold(0.0_f64, |a, (_, d)| a.max(d.abs()));
        if big <= self.max_dln {
            return 1.0;
        }
        let f = self.max_dln / big;
        for d in dx.iter_mut() {
            *d *= f;
        }
        f
    }
}

/// Lie splitting: burn, then mixing, then the structure solve, each over
/// the whole step.
#[derive(Debug, Clone)]
pub struct LieSplitting(
    Vec<SplitStage>,
    Option<std::sync::Arc<std::sync::Mutex<f64>>>,
);

impl Default for LieSplitting {
    fn default() -> Self {
        Self::new(false, None)
    }
}

impl LieSplitting {
    /// Burn, transport, structure; with `mass_change`, a mass-change stage
    /// first (winds at the start-of-step rate); with a `corrector` error
    /// cell, a second transport and structure pass (the composition solved
    /// again at the solved `rho`, `T`), whose composition change is the
    /// splitting estimate.
    #[must_use]
    pub fn new(
        mass_change: bool,
        corrector: Option<std::sync::Arc<std::sync::Mutex<f64>>>,
    ) -> Self {
        let st = |op| SplitStage { op, fraction: 1.0 };
        let mut v = Vec::with_capacity(4);
        if mass_change {
            v.push(st(SplitOp::MassChange));
        }
        v.extend([
            st(SplitOp::Burn),
            st(SplitOp::Transport),
            st(SplitOp::Structure),
        ]);
        if corrector.is_some() {
            v.extend([st(SplitOp::Transport), st(SplitOp::Structure)]);
        }
        Self(v, corrector)
    }

    /// As [`LieSplitting::new`] with `passes - 1` corrector passes in all
    /// (lab probe of the composition-structure coupling, `#2222`).
    #[must_use]
    pub fn with_passes(
        mass_change: bool,
        corrector: Option<std::sync::Arc<std::sync::Mutex<f64>>>,
        passes: usize,
    ) -> Self {
        let mut s = Self::new(mass_change, corrector);
        if s.1.is_some() {
            let st = |op| SplitStage { op, fraction: 1.0 };
            for _ in 2..passes {
                s.0.extend([st(SplitOp::Transport), st(SplitOp::Structure)]);
            }
        }
        s
    }
}

impl Component for LieSplitting {
    fn name(&self) -> &'static str {
        "lie-burn-mix-structure"
    }
}

impl Splitting for LieSplitting {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        self.1
            .as_ref()
            .map_or(EstimatorTerm::zero(ErrorSource::Split), |c| {
                EstimatorTerm {
                    source: ErrorSource::Split,
                    value: c.lock().map_or(0.0, |v| *v),
                }
            })
    }
}

/// The provider named by the response corrector's rejection of a try
/// ([`crate::compose::Composer::after_structure`], `#2226`).
pub const RESPONSE_REJECT: &str = "response corrector move";

/// The response corrector's bound on the next step (s), written by the
/// composition solve after the first structure stage of each try and read
/// once by [`StarController`] (`#2226`): a bound on the accepted step's
/// successor, and the retry step after the corrector rejected the try.
/// Clones share one slot; equality compares the held values.
#[derive(Debug, Clone, Default)]
pub struct StepHint(std::sync::Arc<std::sync::Mutex<Option<f64>>>);

impl StepHint {
    /// Replaces the held bound.
    pub fn set(&self, h: Option<f64>) {
        if let Ok(mut g) = self.0.lock() {
            *g = h;
        }
    }

    /// Takes the held bound, leaving none.
    #[must_use]
    pub fn take(&self) -> Option<f64> {
        self.0.lock().ok().and_then(|mut g| g.take())
    }

    fn peek(&self) -> Option<f64> {
        self.0.lock().ok().and_then(|g| *g)
    }
}

impl PartialEq for StepHint {
    fn eq(&self, other: &Self) -> bool {
        self.peek().map(f64::to_bits) == other.peek().map(f64::to_bits)
    }
}

/// A controller that takes its steps from a schedule (for example the
/// frozen engine's steps, to compare at equal `dt`), and after the
/// schedule ends behaves as `fallback`. It accepts every scheduled try and
/// halves the step on a solve failure.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StarController {
    /// Steps still to take (s), next first; empty for error control.
    pub schedule: std::collections::VecDeque<f64>,
    /// Controller used once the schedule is empty.
    pub fallback: MesaController,
    /// Steps taken from the schedule so far.
    pub scheduled_taken: u64,
    /// The response corrector's step bound (`#2226`): after the schedule
    /// it bounds the next step; a try the corrector rejected retries at
    /// the bound, kept within `[0.1, retry_factor] dt`.
    pub hint: StepHint,
}

impl Component for StarController {
    fn name(&self) -> &'static str {
        "star-controller (schedule, then error control)"
    }

    /// The schedule position: steps taken from the schedule, then the
    /// steps still to take ([`crate::snap`] encoding).
    fn snapshot(&self) -> Vec<f64> {
        let mut w = crate::snap::Writer::default();
        let rest: Vec<f64> = self.schedule.iter().copied().collect();
        #[allow(clippy::cast_possible_truncation)]
        w.count(self.scheduled_taken as usize).vec(&rest);
        w.0
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        let mut r = crate::snap::Reader::new(data);
        let taken = r.count()? as u64;
        let rest = r.vec()?;
        r.finish()?;
        self.scheduled_taken = taken;
        self.schedule = rest.into();
        Ok(())
    }
}

impl Controller for StarController {
    fn decide(
        &mut self,
        dt: f64,
        a: &Assessment,
        order: u32,
        rails: &Rails,
    ) -> StepDecision {
        let hint = self.hint.take();
        if self.schedule.is_empty() {
            return match self.fallback.decide(dt, a, order, rails) {
                StepDecision::Accept { next_dt } => StepDecision::Accept {
                    next_dt: hint.map_or(next_dt, |h| next_dt.min(h)),
                },
                reject @ StepDecision::Reject { .. } => reject,
            };
        }
        // `dt` was the scheduled step: accept and move to the next one.
        StepDecision::Accept {
            next_dt: self.schedule.get(1).copied().unwrap_or(dt),
        }
    }

    /// The fallback's bound; none while a schedule sets the step.
    fn limit(&self, dt: f64, ratio: f64) -> f64 {
        if self.schedule.is_empty() {
            self.fallback.limit(dt, ratio)
        } else {
            f64::MAX
        }
    }

    fn accepted(&mut self, _dt: f64, _a: &Assessment) {
        if self.schedule.pop_front().is_some() {
            self.scheduled_taken += 1;
        }
    }

    fn on_failure(
        &mut self,
        dt: f64,
        failure: &SolveError,
        rails: &Rails,
    ) -> f64 {
        let hint = self.hint.take();
        if let (
            SolveError::Micro(
                spyres_next_engine::error::MicroError::OutOfDomain {
                    provider: RESPONSE_REJECT,
                    ..
                },
            ),
            Some(h),
        ) = (failure, hint)
        {
            return h.clamp(0.1 * dt, dt * self.fallback.retry_factor);
        }
        self.fallback.on_failure(dt, failure, rails)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_num::{Exact, MathPolicy};

    /// A correction that grows threefold at each iteration from norm 1e-3
    /// (no prediction).
    fn growing(iteration: u32) -> IterationRecord {
        IterationRecord {
            iteration,
            correction_norm: 1e-3
                * 3f64.powi(i32::try_from(iteration).unwrap()),
            contraction: (iteration > 1).then_some(3.0),
            step_fraction: 1.0,
            max_zone: 0,
            max_correction: 0.0,
            prediction: None,
        }
    }

    /// `#2222`: without the latch, or with the latch rule off in the solve,
    /// a correction growing by more than 2 is divergence from the third
    /// iteration; while the rule holds the test waits until iteration
    /// `GROWTH_TEST_FROM_WHEN_LATCHING` (7), so the latch can act first.
    #[test]
    fn growth_test_waits_for_the_latch_only_while_the_latch_rule_holds() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let first_divergence = |mut t: RemainingError| {
            (1..=25).find(|&i| t.check(&growing(i), 1e-6) == Verdict::Diverged)
        };
        assert_eq!(first_divergence(RemainingError::default()), Some(3));
        let off = Arc::new(AtomicBool::new(false));
        assert_eq!(
            first_divergence(RemainingError::default().with_latch(off)),
            Some(3)
        );
        let on = Arc::new(AtomicBool::new(true));
        assert_eq!(
            first_divergence(RemainingError::default().with_latch(on)),
            Some(crate::sticky::GROWTH_TEST_FROM_WHEN_LATCHING)
        );
        assert_eq!(crate::sticky::GROWTH_TEST_FROM_WHEN_LATCHING, 7);
    }

    /// `#2226`: under MESA's limits (exponent 0) a non-finite budget ratio
    /// is refused whatever the veto, an infinite veto included (the head
    /// accepted an infinite ratio there), and a finite one is not judged.
    #[test]
    fn a_non_finite_ratio_is_refused_under_mesa_limits_even_with_an_infinite_veto(
    ) {
        let rails = Rails {
            min_dt: 0.0,
            max_dt: f64::MAX,
            max_growth: f64::MAX,
            limits: Vec::new(),
        };
        let assess = |r: f64| Assessment {
            ratio: r,
            limiting: Some(ErrorSource::Burn),
            ratios: [0.0; spyres_next_engine::budget::N_SOURCES],
        };
        let mut c = MesaController {
            exponent: 0.0,
            reject_above: f64::INFINITY,
            ..MesaController::default()
        };
        let dt = 3.7e13;
        for r in [f64::INFINITY, f64::NAN] {
            match c.decide(dt, &assess(r), 1, &rails) {
                StepDecision::Reject { retry_dt } => {
                    assert_eq!(retry_dt, dt * c.min_factor, "{r}");
                }
                StepDecision::Accept { .. } => panic!("{r} accepted"),
            }
        }
        assert!(matches!(
            c.decide(dt, &assess(1e300), 1, &rails),
            StepDecision::Accept { next_dt }
                if next_dt.to_bits() == f64::MAX.to_bits()
        ));
    }

    /// `#2226`: the response corrector's step bound caps the next step
    /// after an accepted try, a try it rejected retries at the bound kept
    /// within `[0.1, retry_factor] dt`, another failure ignores it, and
    /// each bound is read once.
    #[test]
    fn the_response_bound_caps_the_next_step_and_sets_the_retry_once() {
        let rails = Rails {
            min_dt: 0.0,
            max_dt: f64::MAX,
            max_growth: f64::MAX,
            limits: Vec::new(),
        };
        let a = Assessment {
            ratio: 0.5,
            limiting: None,
            ratios: [0.0; spyres_next_engine::budget::N_SOURCES],
        };
        let hint = StepHint::default();
        let mut c = StarController {
            fallback: MesaController {
                exponent: 0.0,
                retry_factor: 0.75,
                ..MesaController::default()
            },
            hint: hint.clone(),
            ..StarController::default()
        };
        let next = |c: &mut StarController| match c.decide(1e4, &a, 1, &rails) {
            StepDecision::Accept { next_dt } => next_dt,
            StepDecision::Reject { .. } => unreachable!("ratio 0.5"),
        };
        hint.set(Some(2.5e3));
        assert_eq!(next(&mut c), 2.5e3);
        assert_eq!(next(&mut c), f64::MAX, "read once");
        let reject = SolveError::Micro(
            spyres_next_engine::error::MicroError::OutOfDomain {
                provider: RESPONSE_REJECT,
                zone: 0,
            },
        );
        for (h, retry) in [(2.5e3, 2.5e3), (1.0, 1e3), (9e3, 7.5e3)] {
            hint.set(Some(h));
            assert_eq!(c.on_failure(1e4, &reject, &rails), retry, "{h}");
        }
        assert_eq!(c.on_failure(1e4, &reject, &rails), 7.5e3, "no bound");
        hint.set(Some(2.5e3));
        let other = SolveError::Micro(
            spyres_next_engine::error::MicroError::OutOfDomain {
                provider: "eos",
                zone: 3,
            },
        );
        assert_eq!(c.on_failure(1e4, &other, &rails), 7.5e3);
        assert_eq!(hint.take(), None, "taken by the failure");
    }

    /// `#2226`: the change measure as a limit gives, together with the
    /// budget's own proposal, bit for bit the next step the joint ratio
    /// gave when it counted as an error (exponent 1, the change-measure
    /// controller), and no bound under MESA's limits (exponent 0).
    #[test]
    fn the_change_limit_and_the_budget_step_give_the_old_joint_step() {
        let rails = Rails {
            min_dt: 0.0,
            max_dt: f64::MAX,
            max_growth: f64::MAX,
            limits: Vec::new(),
        };
        let assess = |r: f64| Assessment {
            ratio: r,
            limiting: None,
            ratios: [0.0; spyres_next_engine::budget::N_SOURCES],
        };
        let mut c = MesaController::default();
        let dt = 3.7e13;
        for (rb, rc) in
            [(0.3, 0.9), (0.9, 0.3), (0.0, 1.7), (2.5, 0.0), (0.01, 0.02)]
        {
            let joint = match c.decide(dt, &assess(f64::max(rb, rc)), 1, &rails)
            {
                StepDecision::Accept { next_dt } => next_dt,
                StepDecision::Reject { .. } => unreachable!("never rejects"),
            };
            let budget = match c.decide(dt, &assess(rb), 1, &rails) {
                StepDecision::Accept { next_dt } => next_dt,
                StepDecision::Reject { .. } => unreachable!("never rejects"),
            };
            let split = budget.min(c.limit(dt, rc));
            assert_eq!(joint.to_bits(), split.to_bits(), "{rb} {rc}");
        }
        // A NaN change measure is never a growth by `max_factor`; an
        // infinite one gives a zero step, which the engine refuses.
        assert!(c.limit(dt, f64::NAN).is_nan());
        assert_eq!(c.limit(dt, f64::INFINITY), 0.0);
        c.exponent = 0.0;
        assert_eq!(c.limit(dt, 50.0), f64::MAX);
        assert!(c.limit(dt, f64::NAN).is_nan());
    }

    fn past(x0: &[f64], dt0: f64, x1: &[f64]) -> Vec<PastStep> {
        vec![
            PastStep {
                dt: dt0,
                x: x0.to_vec(),
            },
            PastStep {
                dt: f64::NAN,
                x: x1.to_vec(),
            },
        ]
    }

    #[test]
    fn a_solve_start_moved_by_an_earlier_stage_still_gets_the_last_steps_change(
    ) {
        // The last step changed the unknowns by (1, -2) in dt0 = 2; a step
        // of 3 adds 1.5 times that to the solve's start, also when a stage
        // before the solve moved the start away from the last state.
        let i = BeVarcontrol::new(false);
        let p = past(&[10.0, 20.0], 2.0, &[9.0, 22.0]);
        let mut same = vec![10.0, 20.0];
        i.predict(&p, 3.0, &mut same);
        assert_eq!(same, vec![11.5, 17.0]);
        let mut moved = vec![10.5, 19.0];
        i.predict(&p, 3.0, &mut moved);
        assert_eq!(moved, vec![12.0, 16.0]);
        // One accepted state only: nothing to extrapolate.
        let mut lone = vec![10.0, 20.0];
        i.predict(&p[..1], 3.0, &mut lone);
        assert_eq!(lone, vec![10.0, 20.0]);
    }

    #[test]
    fn the_prediction_error_of_a_smooth_state_is_second_order_in_the_step() {
        // u(t) = exp(c t) per unknown, one rate c each: the linear
        // extrapolation from t - h and t to t + h misses by O(h^2), so
        // halving h divides the error by 4.
        let u = |t: f64| -> Vec<f64> {
            [0.5, -0.8, 1.1, 1.4]
                .iter()
                .map(|c| <Exact as MathPolicy>::exp(c * t))
                .collect()
        };
        let i = BeVarcontrol::new(false);
        let error = |h: f64| -> f64 {
            let (t0, t1) = (1.0, 1.0 - h);
            let p = past(&u(t0), h, &u(t1));
            let mut x = u(t0);
            i.predict(&p, h, &mut x);
            x.iter()
                .zip(u(t0 + h))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        for h in [0.04, 0.02, 0.01] {
            let ratio = error(h) / error(h / 2.0);
            assert!(
                (3.7..=4.3).contains(&ratio),
                "h {h}: error ratio {ratio}, not second order"
            );
        }
    }
}
