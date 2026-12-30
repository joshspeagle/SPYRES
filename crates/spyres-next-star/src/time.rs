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
        // MESA's `eval_varcontrol` leaves the cell velocity out
        // (`timestep.f90:2321-2329`).
        let u = layout.offset(VarClass::Structure(StructVar::CellVel));
        let nv = layout.n_vars();
        let l_max = lum.map_or(0.0, |o| {
            x.iter()
                .skip(o)
                .step_by(nb)
                .fold(0.0_f64, |a, v| a.max(v.abs()))
        });
        for (r, wi) in w.iter_mut().enumerate() {
            let i = r % nb;
            *wi = if i >= nv || Some(i) == u {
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
/// reports divergence only when the correction is not finite. A correction
/// that grows is iterated on up to the solver's iteration limit, as in
/// MESA, whose jump limits are off at their defaults
/// (`corr_norm_jump_limit = 1d99`, `max_corr_jump_limit = 1d12`,
/// `controls.defaults:8927-8957`, `star_solver.f90:543-553`) and whose
/// solve rejects a try only after `solver_max_tries_before_reject = 25`
/// iterations (`star_solver.f90:283-297`). A test that stopped a solve
/// whose correction grew by more than 2 from the third iteration killed
/// solves that converge: a convective boundary that moves one face per
/// iteration makes the correction jump each time a face changes class
/// (`#2222`).
///
/// Stopping well inside the tolerance keeps the Newton term of the budget
/// at a ratio of at most 0.1, so it never sets the step: the controller
/// sees only the largest ratio, and a solver term sitting near 1 would hold
/// the step fixed however small the change limits are.
#[derive(Debug, Clone, Default)]
pub struct RemainingError {
    remaining: f64,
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
            use_prediction,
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
    std::sync::Arc<std::sync::Mutex<Option<f64>>>,
    Option<crate::safeguards::Safeguards>,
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
        Self(
            v,
            corrector,
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            None,
        )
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

impl LieSplitting {
    /// Attaches shared safeguard counters for adaptive extra-pass reporting.
    #[must_use]
    pub fn with_adaptive_safeguards(
        mut self,
        safeguards: crate::safeguards::Safeguards,
    ) -> Self {
        self.3 = Some(safeguards);
        self
    }

    /// With `on`, a premix stage after the mass-change stage (first when
    /// there is none), before the try's other stages (`#2225`); without
    /// it, the sequence unchanged.
    #[must_use]
    pub fn with_premix(mut self, on: bool) -> Self {
        if on {
            let at = usize::from(
                self.0.first().is_some_and(|s| s.op == SplitOp::MassChange),
            );
            self.0.insert(
                at,
                SplitStage {
                    op: SplitOp::Premix,
                    fraction: 1.0,
                },
            );
        }
        self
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

    fn reset_adaptive_pass(&self) {
        let mut p = self
            .2
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *p = None;
    }

    fn adaptive_pass(
        &self,
        pass: usize,
        limit: f64,
    ) -> Result<bool, spyres_next_engine::split::AdaptiveRetryReason> {
        let Some(slot) = &self.1 else {
            return Ok(false);
        };
        let e_new = *slot.lock().map_err(|_| {
            spyres_next_engine::split::AdaptiveRetryReason::Poisoned
        })?;
        let mut prev = self.2.lock().map_err(|_| {
            spyres_next_engine::split::AdaptiveRetryReason::Poisoned
        })?;
        match crate::compose::adaptive_pass_decision(pass, *prev, e_new, limit)
        {
            crate::compose::AdaptivePassAction::Accept => Ok(false),
            crate::compose::AdaptivePassAction::TakeExtraPass => {
                *prev = Some(e_new);
                if let Some(sg) = &self.3 {
                    sg.record(|s| s.adaptive_extra_passes += 1);
                }
                Ok(true)
            }
            crate::compose::AdaptivePassAction::RetryHalfDt { reason } => {
                if let Some(sg) = &self.3 {
                    sg.record(|s| s.adaptive_gave_up += 1);
                }
                Err(reason)
            }
        }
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
/// ([`crate::compose::Composer::after_structure`], `#2226`). The rejection
/// travels as a recoverable out-of-domain error so that the driver cuts
/// the step; the text says that it is the step's error estimate, not a
/// domain failure (zone 0 carries no meaning).
pub const RESPONSE_REJECT: &str =
    "response corrector error estimate above its limit (step-size rejection)";

/// The provider named when the `STAR_BURN_ROW=compose` consistency guard
/// exhausts its allowed sweeps without matching `e_s` to `e_c` within
/// tolerance: retries the step at half length (`0.5 * dt`).
pub const BURN_ROW_RETRY: &str =
    "burn-row consistency guard not converged (half-step retry)";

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

/// Accepted steps after a cut by the response corrector during which the
/// regrowth stays below 0.9 of the size that failed ([`Regrowth`]).
pub const REGROW_MEMORY: u32 = 5;

/// The predicted estimate a regrowth step may reach, as a fraction of the
/// corrector's limit ([`Regrowth`]).
pub const REGROW_PREDICTED_FRACTION: f64 = 0.8;

/// Accepted steps without a rejection after which a recovery lapses
/// ([`Regrowth`]).
pub const REGROW_LAPSE: u32 = 20;

/// The fraction of the limit a retry after a second rejection in a row
/// aims at ([`Regrowth::rejected`]).
pub const RETRY_AIM_FRACTION: f64 = 0.5;

/// What [`Regrowth`] holds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RegrowState {
    /// The size to regrow to (s): the first try the corrector rejected in
    /// this recovery.
    pub target: Option<f64>,
    /// The last rejected try's step (s) and estimate.
    pub failed: Option<(f64, f64)>,
    /// Accepted steps left under `0.9` of the failed size.
    pub memory: u32,
    /// The bound on the next step (s), from the last judged try.
    pub cap: Option<f64>,
    /// The power of `dt` the bound used (lab diagnostic).
    pub power: f64,
    /// The last try was rejected and no step has been accepted since.
    pub retry: bool,
    /// Accepted steps since the last rejection.
    pub quiet: u32,
    /// The power the last consecutive rejection measured (lab diagnostic).
    pub retry_power: f64,
}

/// Regrowth after a cut by the response corrector's step control
/// (`#2226`, departure from MESA's `max_timestep_factor`). A rejected try
/// sets the size to regrow to. Each later try the corrector passes bounds
/// the next step by the regrowth factor, that size, and the estimate
/// predicted at the new step, `est (dt_new / dt)^p <= 0.8 limit`, with
/// `p = 2` or the power measured between the rejected try and this one
/// when steeper; for [`REGROW_MEMORY`] accepted steps after a rejection
/// also by `0.9` of the size that failed. MESA's limits take this bound in
/// place of their growth factor
/// ([`crate::mesa_limits::MesaLimits::with_regrowth`]), never below it;
/// the controller ends the recovery once an accepted step reaches the
/// size. Clones share one slot.
#[derive(Debug, Clone, Default)]
pub struct Regrowth(std::sync::Arc<std::sync::Mutex<RegrowState>>);

impl Regrowth {
    /// A copy of the held state.
    #[must_use]
    pub fn state(&self) -> RegrowState {
        self.0.lock().map_or_default(|g| *g)
    }

    /// The size to regrow to (s), if a cut is being recovered.
    #[must_use]
    pub fn target(&self) -> Option<f64> {
        self.state().target
    }

    /// The bound on the next step (s) while a cut is being recovered.
    #[must_use]
    pub fn cap(&self) -> Option<f64> {
        let s = self.state();
        s.target.and(s.cap)
    }

    fn with(&self, f: impl FnOnce(&mut RegrowState)) {
        if let Ok(mut g) = self.0.lock() {
            f(&mut g);
        }
    }

    /// The corrector rejected a try of step `dt` (s) with estimate `est`
    /// against `limit`. The first rejection of a step sets the size to
    /// regrow to (the size before this cut). A second rejection in a row
    /// measures the power of `dt` between the two tries and returns the
    /// retry: where that power puts the estimate at
    /// [`RETRY_AIM_FRACTION`] of the limit when the cut lowered the
    /// estimate at least in proportion (a rate), else a tenth of the step
    /// (a jump: the estimate hardly depends on the step, so one large cut
    /// in place of a search). `None` leaves the corrector's own retry.
    #[must_use]
    pub fn rejected(&self, dt: f64, est: f64, limit: f64) -> Option<f64> {
        use spyres_next_num::MathPolicy;
        type X = spyres_next_num::Exact;
        let mut out = None;
        self.with(|s| {
            if s.retry {
                if let Some((dp, ep)) = s.failed {
                    if dp > 1.01 * dt && ep > 0.0 && est > 0.0 {
                        let p = X::ln(ep / est) / X::ln(dp / dt);
                        s.retry_power = p;
                        out = Some(if p >= 1.0 {
                            dt * X::pow(
                                RETRY_AIM_FRACTION * limit / est,
                                1.0 / p,
                            )
                        } else {
                            0.1 * dt
                        });
                    }
                }
            } else {
                s.target = Some(dt);
            }
            s.failed = Some((dt, est));
            s.memory = REGROW_MEMORY;
            s.cap = None;
            s.retry = true;
            s.quiet = 0;
        });
        out
    }

    /// The corrector passed a try of step `dt` (s) with estimate `est`
    /// against `limit`; sets the bound on the next step for growth up to
    /// `factor` per step.
    pub fn judged(&self, dt: f64, est: f64, limit: f64, factor: f64) {
        use spyres_next_num::MathPolicy;
        type X = spyres_next_num::Exact;
        self.with(|s| {
            let Some(target) = s.target else {
                return;
            };
            let mut p = 2.0f64;
            if let Some((df, ef)) = s.failed {
                if df > 1.01 * dt && ef > est && est > 0.0 {
                    p = p.max(X::ln(ef / est) / X::ln(df / dt));
                }
            }
            let predicted = if est > 0.0 {
                dt * X::pow(REGROW_PREDICTED_FRACTION * limit / est, 1.0 / p)
            } else {
                f64::MAX
            };
            let mut cap = (factor * dt).min(target).min(predicted);
            if let (true, Some((df, _))) = (s.memory > 0, s.failed) {
                cap = cap.min(0.9 * df);
            }
            s.cap = Some(cap);
            s.power = p;
        });
    }

    /// A step of `dt` (s) was accepted.
    fn accepted(&self, dt: f64) {
        self.with(|s| {
            s.memory = s.memory.saturating_sub(1);
            s.retry = false;
            s.quiet += 1;
            if s.target.is_some_and(|t| dt >= t) || s.quiet >= REGROW_LAPSE {
                *s = RegrowState::default();
            }
        });
    }
}

impl PartialEq for Regrowth {
    fn eq(&self, other: &Self) -> bool {
        self.state() == other.state()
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
    /// Regrowth after a cut by the response corrector (`#2226`): `None`
    /// (default) keeps MESA's growth; with `Some`, a try the corrector
    /// rejected sets the size to regrow to.
    pub regrowth: Option<Regrowth>,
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

    fn accepted(&mut self, dt: f64, _a: &Assessment) {
        if let Some(r) = &self.regrowth {
            r.accepted(dt);
        }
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
        if let SolveError::Micro(
            spyres_next_engine::error::MicroError::OutOfDomain {
                provider: BURN_ROW_RETRY,
                ..
            },
        ) = failure
        {
            return 0.5 * dt;
        }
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

    /// `#2222`: a growing correction is not divergence (MESA's jump
    /// limits are off at their defaults); a non-finite one is.
    #[test]
    fn a_growing_correction_is_iterated_on_and_a_non_finite_one_diverges() {
        let mut t = RemainingError::default();
        assert!(
            (1..=25).all(|i| t.check(&growing(i), 1e-6) == Verdict::Continue)
        );
        let mut bad = growing(4);
        bad.correction_norm = f64::NAN;
        assert_eq!(t.check(&bad, 1e-6), Verdict::Diverged);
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
        let burn_retry = SolveError::Micro(
            spyres_next_engine::error::MicroError::OutOfDomain {
                provider: BURN_ROW_RETRY,
                zone: 3,
            },
        );
        assert_eq!(c.on_failure(1e4, &burn_retry, &rails), 5.0e3);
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

    /// `#2226` (departure): a rejected try sets the size to regrow to (the
    /// first of the recovery); a passed try bounds the next step by the
    /// estimate predicted with the power measured against the rejected
    /// try when it is steeper than 2; an accepted step at the size ends
    /// the recovery.
    #[test]
    fn regrowth_bounds_the_next_step_by_the_predicted_estimate() {
        use spyres_next_num::MathPolicy;
        type X = spyres_next_num::Exact;
        let a = Assessment {
            ratio: 0.5,
            limiting: None,
            ratios: [0.0; spyres_next_engine::budget::N_SOURCES],
        };
        let regrowth = Regrowth::default();
        let mut c = StarController {
            regrowth: Some(regrowth.clone()),
            ..StarController::default()
        };
        regrowth.judged(5e2, 2e-5, 1e-4, 2.0);
        assert_eq!(regrowth.cap(), None, "no recovery, no bound");
        assert_eq!(regrowth.rejected(1e4, 4e-4, 1e-4), None, "first cut");
        let jump = regrowth.rejected(1e3, 2e-4, 1e-4);
        assert_eq!(jump, Some(1e2), "a jump: one cut to a tenth");
        assert_eq!(regrowth.target(), Some(1e4), "the size before the cut");
        regrowth.judged(5e2, 2e-5, 1e-4, 2.0);
        let p = X::ln(2e-4 / 2e-5) / X::ln(1e3 / 5e2);
        assert!(p > 2.0, "the measured power is steeper");
        let predicted = 5e2 * X::pow(0.8 * 1e-4 / 2e-5, 1.0 / p);
        assert!(
            predicted < 0.9 * 1e3,
            "below 0.9 of the rejected try (and so below growth by 2)"
        );
        assert_eq!(regrowth.cap().map(f64::to_bits), Some(predicted.to_bits()));
        c.accepted(5e2, &a);
        assert_eq!(regrowth.state().memory, REGROW_MEMORY - 1);
        regrowth.judged(5e2, 1e-9, 1e-4, 2.0);
        assert_eq!(regrowth.cap(), Some(0.9 * 1e3), "the failed size holds");
        c.accepted(1e4, &a);
        assert_eq!(
            regrowth.state(),
            RegrowState::default(),
            "back at the size"
        );
        // A rate: the retry aims at half the limit with the measured power.
        let rate = Regrowth::default();
        assert_eq!(rate.rejected(1e4, 4e-2, 1e-4), None);
        let p = X::ln(4e-2 / 2e-4) / X::ln(1e4 / 1e3);
        let aim = 1e3 * X::pow(0.5 * 1e-4 / 2e-4, 1.0 / p);
        assert_eq!(
            rate.rejected(1e3, 2e-4, 1e-4).map(f64::to_bits),
            Some(aim.to_bits())
        );
        // A recovery lapses after enough quiet steps below its size.
        for _ in 0..REGROW_LAPSE {
            rate.accepted(1.0);
        }
        assert_eq!(rate.state(), RegrowState::default(), "lapsed");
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
