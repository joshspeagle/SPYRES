// SPDX-License-Identifier: GPL-3.0-or-later
//! Probes of fewer physics evaluations per step (`#2225`), run through the
//! engine on the toy star.
//!
//! [`EvalRecipe`] is the toy recipe with three probe points: an equation
//! of state wrapped in a zone counter ([`Counting`]), a choice of
//! integrator (the toy's, or [`Predicting`], which starts each solve from
//! a linear extrapolation of the last two accepted steps), a choice of
//! splitting order ([`Order`]), and a globalization wrapper
//! ([`Recording`]) that logs, per Newton iteration, which zones' corrections
//! are already below a threshold (the zones a zone-selective Newton would
//! not re-evaluate at the next iteration).
#![forbid(unsafe_code)]

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::error::{ConfigError, EngineError};
use spyres_next_engine::micro::{BatchKey, Provider, ProviderKind};
use spyres_next_engine::newton::{
    Globalization, IterationRecord, ModularNewton, Termination, Verdict,
};
use spyres_next_engine::noop::{AlwaysRefresh, NoEvents, NoLimits};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::state::{Layout, StructVar, VarClass};
use spyres_next_engine::time::{Integrator, PastStep, StageCoefficients};
use spyres_next_engine::transport::{Transport, TransportMode};
use spyres_next_engine::{Component, Components, EngineSettings, Recipe};
use spyres_next_num::{CostCounters, MathPolicy};
use spyres_next_toy::atm::ZeroNeutrino;
use spyres_next_toy::burn::SplitBurn;
use spyres_next_toy::eos::ToyEos;
use spyres_next_toy::linear::BlockThomas;
use spyres_next_toy::mesh::SplitMerge;
use spyres_next_toy::mixing::ConvectiveMixing;
use spyres_next_toy::opacity::ToyOpacity;
use spyres_next_toy::physics::ToyStructure;
use spyres_next_toy::time::{
    BeVarcontrol, MesaController, RemainingError, TrustRegion,
};
use spyres_next_toy::ToyConfig;

/// A provider that counts the zones it evaluates (the inner provider's own
/// `provider_zones` count) and its calls.
#[derive(Debug, Clone, Default)]
pub struct Counting<T> {
    /// The wrapped provider.
    pub inner: T,
    /// Zones evaluated.
    pub zones: Arc<AtomicU64>,
    /// Batch calls.
    pub calls: Arc<AtomicU64>,
}

impl<P: MathPolicy, T: Provider<P>> Provider<P> for Counting<T> {
    type Input = T::Input;
    type Output = T::Output;
    type Hints = T::Hints;

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }

    fn eval_batch(
        &self,
        key: BatchKey,
        input: &Self::Input,
        out: &mut Self::Output,
        hints: &mut Self::Hints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let before = work.provider_zones;
        let r = self.inner.eval_batch(key, input, out, hints, work);
        self.zones
            .fetch_add(work.provider_zones - before, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        r
    }
}

/// The toy integrator with a starting guess extrapolated linearly from the
/// two most recent accepted states, scaled by the step ratio.
///
/// It records its displacement for [`OneStep`] in the shared
/// [`OneInfo`], or nothing when it did not predict (first step, remesh,
/// retry), so the one-iteration rule falls back to two iterations.
#[derive(Debug, Clone, Default)]
pub struct Predicting(pub OneInfo);

/// State shared by [`Predicting`], [`Recording`] and [`OneStep`] within
/// one solve.
#[derive(Debug, Clone, Default)]
pub struct OneShared {
    /// The predictor's displacement of this solve, until the first
    /// correction consumes it.
    pub pred_dx: Option<Vec<f64>>,
    /// Scaled norms of the predictor displacement and of the first
    /// correction, set at the first correction.
    pub d_c1: Option<(f64, f64)>,
    /// Fingerprint of the last prediction's base (first entry bits and
    /// `dt` of the most recent accepted state), to detect a retry.
    pub last_base: Option<(u64, u64)>,
}

/// Handle on [`OneShared`].
pub type OneInfo = Arc<Mutex<OneShared>>;

/// Scaled largest change: `|d ln rho|`, `|d ln T|`, `|d ln r|` and
/// `|dL| / max|L|`, as in [`Recording`].
fn scaled_max(layout: &Layout, x: &[f64], dx: &[f64]) -> f64 {
    let nb = layout.block_size().max(1);
    let nz = x.len() / nb;
    let l = layout.offset(VarClass::Structure(StructVar::Lum));
    let lmax = l.map_or(1.0, |l| {
        (0..nz)
            .fold(0.0_f64, |m, k| m.max(x[k * nb + l].abs()))
            .max(1e-300)
    });
    (0..nz * nb).fold(0.0_f64, |m, j| {
        let d = dx[j].abs();
        m.max(if Some(j % nb) == l { d / lmax } else { d })
    })
}

impl Component for Predicting {
    fn name(&self) -> &'static str {
        "be-varcontrol-linear-predictor"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        BeVarcontrol.error_sources()
    }
}

impl Integrator for Predicting {
    fn n_stages(&self) -> usize {
        BeVarcontrol.n_stages()
    }

    fn stage(&self, i: usize) -> StageCoefficients {
        BeVarcontrol.stage(i)
    }

    fn order(&self) -> u32 {
        BeVarcontrol.order()
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BeVarcontrol.weights(layout, x, w);
    }

    fn estimate(
        &self,
        history: &[Vec<f64>],
        weights: &[f64],
        dt: f64,
    ) -> EstimatorTerm {
        BeVarcontrol.estimate(history, weights, dt)
    }

    fn predictor_depth(&self) -> usize {
        2
    }

    /// `x += (dt / dt_0) (x_0 - x_1)` where `x_0` is the most recent
    /// accepted state (reached by a step `dt_0`) and `x_1` the one before;
    /// when the most recent entry is not the solve's start (it differs from
    /// `x` in the structure unknowns), it plays the part of `x_1`.
    fn predict(&self, past: &[PastStep], dt: f64, x: &mut [f64]) {
        let start = x.to_vec();
        Self::predict_into(past, dt, x);
        if let Ok(mut sh) = self.0.lock() {
            let base = past.first().and_then(|p| {
                p.x.first().map(|v| (v.to_bits(), p.dt.to_bits()))
            });
            let retry = base.is_some() && base == sh.last_base;
            sh.last_base = base;
            let moved = x
                .iter()
                .zip(&start)
                .any(|(a, b)| a.to_bits() != b.to_bits());
            sh.pred_dx = (moved && !retry)
                .then(|| x.iter().zip(&start).map(|(a, b)| a - b).collect());
        }
    }
}

impl Predicting {
    fn predict_into(past: &[PastStep], dt: f64, x: &mut [f64]) {
        let (Some(p0), p1) = (past.first(), past.get(1)) else {
            return;
        };
        if p0.x.len() != x.len() {
            return;
        }
        let same =
            p0.x.iter()
                .zip(x.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let (prev, dt_prev) = if same {
            match p1 {
                Some(p) if p.x.len() == x.len() => (&p.x, p0.dt),
                _ => return,
            }
        } else {
            (&p0.x, p0.dt)
        };
        if dt_prev <= 0.0 {
            return;
        }
        let r = dt / dt_prev;
        for (xi, pi) in x.iter_mut().zip(prev.iter()) {
            *xi += r * (*xi - *pi);
        }
    }
}

/// Splitting order.
#[derive(Debug, Clone)]
pub struct Order(pub [SplitStage; 3]);

impl Order {
    /// Burn, mixing, structure (the toy's order).
    #[must_use]
    pub const fn burn_first() -> Self {
        Self::of([SplitOp::Burn, SplitOp::Transport, SplitOp::Structure])
    }

    /// Mixing, burn, structure: mixing sees the start-of-step state, whose
    /// microphysics the last step's end evaluation already holds.
    #[must_use]
    pub const fn transport_first() -> Self {
        Self::of([SplitOp::Transport, SplitOp::Burn, SplitOp::Structure])
    }

    const fn of(ops: [SplitOp; 3]) -> Self {
        Self([
            SplitStage {
                op: ops[0],
                fraction: 1.0,
            },
            SplitStage {
                op: ops[1],
                fraction: 1.0,
            },
            SplitStage {
                op: ops[2],
                fraction: 1.0,
            },
        ])
    }
}

impl Component for Order {
    fn name(&self) -> &'static str {
        "lie-ordered"
    }
}

impl Splitting for Order {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

/// Per-iteration record of settled zones.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Settled {
    /// Newton iteration (filled by [`Logged`]).
    pub iteration: u32,
    /// Zones.
    pub zones: usize,
    /// Zones whose largest scaled correction, and their neighbours', are
    /// below `0.1 tol` and `tol` (`tol` = [`Recording::tol`]).
    pub below: [usize; 2],
}

/// The shared log of [`Recording`] and [`Logged`].
pub type SettleLog = Arc<Mutex<Vec<Settled>>>;

/// A globalization wrapper that records, after limiting, which zones have
/// settled. A zone's scaled correction is the largest of `|d ln rho|`,
/// `|d ln T|`, `|d ln r|` and `|dL| / max|L|`.
#[derive(Debug, Clone)]
pub struct Recording<G> {
    /// The wrapped globalization.
    pub inner: G,
    /// Shared with [`Predicting`] and [`OneStep`].
    pub one: OneInfo,
    /// Threshold scale (the Newton tolerance).
    pub tol: f64,
    /// The log.
    pub log: SettleLog,
}

impl<G: Globalization> Globalization for Recording<G> {
    fn limit(&mut self, layout: &Layout, x: &[f64], dx: &mut [f64]) -> f64 {
        let f = self.inner.limit(layout, x, dx);
        if let Ok(mut sh) = self.one.lock() {
            sh.d_c1 = sh.pred_dx.take().and_then(|p| {
                (p.len() == dx.len()).then(|| {
                    (scaled_max(layout, x, &p), scaled_max(layout, x, dx))
                })
            });
        }
        let nb = layout.block_size();
        let nz = x.len() / nb.max(1);
        let l = layout.offset(VarClass::Structure(StructVar::Lum));
        let lmax = l.map_or(1.0, |l| {
            (0..nz)
                .fold(0.0_f64, |m, k| m.max(x[k * nb + l].abs()))
                .max(1e-300)
        });
        let zc: Vec<f64> = (0..nz)
            .map(|k| {
                (0..layout.n_vars()).fold(0.0_f64, |m, i| {
                    let d = dx[k * nb + i].abs();
                    m.max(if Some(i) == l { d / lmax } else { d })
                })
            })
            .collect();
        let mut below = [0usize; 2];
        for k in 0..nz {
            let lo = k.saturating_sub(1);
            let hi = (k + 2).min(nz);
            let m = zc[lo..hi].iter().fold(0.0_f64, |a, b| a.max(*b));
            if m < 0.1 * self.tol {
                below[0] += 1;
            }
            if m < self.tol {
                below[1] += 1;
            }
        }
        if let Ok(mut log) = self.log.lock() {
            log.push(Settled {
                iteration: 0,
                zones: nz,
                below,
            });
        }
        f
    }
}

/// The toy's termination, tagging the last [`Settled`] record with the
/// iteration number.
#[derive(Debug, Clone)]
pub struct Logged {
    /// The rule.
    pub inner: RemainingError,
    /// The log shared with [`Recording`].
    pub log: SettleLog,
}

impl Termination for Logged {
    fn check(&mut self, rec: &IterationRecord, tol: f64) -> Verdict {
        if let Ok(mut log) = self.log.lock() {
            if let Some(s) = log.last_mut() {
                s.iteration = rec.iteration;
            }
        }
        self.inner.check(rec, tol)
    }

    fn remaining_error(&self) -> f64 {
        self.inner.remaining_error()
    }
}

/// What [`OneStep`] does with its estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OneMode {
    /// The prediction is hidden from the termination: two iterations unless
    /// the first correction alone is within the stop fraction.
    #[default]
    Off,
    /// The engine's rule: the toy termination reads the prediction and
    /// may accept after one iteration.
    Act,
    /// Records the estimate, then iterates once more to measure the true
    /// remaining error (the answer is the two-iteration one).
    Shadow,
}

/// Per one-iteration acceptance: the estimated remaining error and, in
/// shadow mode, the next correction norm (the error actually left).
pub type OneStats = Arc<Mutex<Vec<(f64, f64)>>>;

/// Per solve, the prediction displacement its first iteration saw.
pub type PredictionLog = Arc<Mutex<Vec<Option<f64>>>>;

/// A termination that can accept after one iteration, taking the ratio of
/// the first correction to the predictor's displacement as the contraction
/// `q`; the remaining error is `c q / (1 - q)` as in the toy rule. Without
/// a trustworthy prediction (none, first step, remesh, retry) or with
/// `q >= 0.5` it defers to the toy rule, which needs two iterations
/// unless the first correction alone is within the stop fraction.
#[derive(Debug, Clone)]
pub struct OneStep {
    /// The toy rule (with the settle log).
    pub inner: Logged,
    /// Shared with [`Predicting`] and [`Recording`].
    pub one: OneInfo,
    /// What to do with the estimate.
    pub mode: OneMode,
    /// Acceptance records.
    pub stats: OneStats,
    /// First-iteration predictions.
    pub log: PredictionLog,
    pending: Option<f64>,
}

impl OneStep {
    /// The rule in `mode`.
    #[must_use]
    pub fn new(
        inner: Logged,
        one: OneInfo,
        mode: OneMode,
        stats: OneStats,
        log: PredictionLog,
    ) -> Self {
        Self {
            inner,
            one,
            mode,
            stats,
            log,
            pending: None,
        }
    }
}

impl Termination for OneStep {
    fn check(&mut self, rec: &IterationRecord, tol: f64) -> Verdict {
        if rec.iteration == 1 {
            if let Ok(mut log) = self.log.lock() {
                log.push(rec.prediction);
            }
        }
        if let Some(est) = self.pending.take() {
            if let Ok(mut st) = self.stats.lock() {
                st.push((est, rec.correction_norm));
            }
        }
        let stripped = IterationRecord {
            prediction: None,
            ..*rec
        };
        match self.mode {
            OneMode::Off => self.inner.check(&stripped, tol),
            OneMode::Act => {
                // The engine's rule (the toy termination reads the
                // prediction); log the one-iteration acceptances the rule
                // without a prediction would not have made.
                let verdict = self.inner.check(rec, tol);
                let plain =
                    rec.correction_norm <= RemainingError::STOP_FRACTION * tol;
                if rec.iteration == 1
                    && rec.prediction.is_some()
                    && verdict == Verdict::Converged
                    && !plain
                {
                    if let Ok(mut st) = self.stats.lock() {
                        st.push((self.inner.remaining_error(), f64::NAN));
                    }
                }
                verdict
            }
            OneMode::Shadow => {
                // Iterate as without a prediction; where the engine's rule
                // would have stopped after one iteration, record its
                // estimate and the next correction (the error left).
                let verdict = self.inner.check(&stripped, tol);
                if rec.iteration == 1 && verdict == Verdict::Continue {
                    if let Some(d) = rec.prediction {
                        let q = rec.correction_norm / d;
                        let est = rec.correction_norm * q / (1.0 - q);
                        if q < 0.5 && est <= RemainingError::STOP_FRACTION * tol
                        {
                            self.pending = Some(est);
                        }
                    }
                }
                verdict
            }
        }
    }

    fn remaining_error(&self) -> f64 {
        self.inner.remaining_error()
    }
}

/// The toy mixing with the engine's eager refresh before it (the engine's
/// behaviour before `#2225`: it declares that it reads the shared
/// microphysics, which it does not).
#[derive(Debug, Clone)]
pub struct Eager(pub ConvectiveMixing);

impl Component for Eager {
    fn name(&self) -> &'static str {
        "toy-convective-mixing-eager"
    }
}

impl<P: MathPolicy> RowContributor<P> for Eager {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for Eager {
    fn mode(&self) -> TransportMode {
        Transport::<P>::mode(&self.0)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Transport::<P>::split_step(
            &mut self.0,
            state,
            derived,
            products,
            dt,
            work,
        )
    }

    fn estimate(&self) -> EstimatorTerm {
        Transport::<P>::estimate(&self.0)
    }

    fn write_products(&self, out: &mut StepProducts) {
        Transport::<P>::write_products(&self.0, out);
    }
}

/// Newton solver of [`EvalRecipe`].
pub type EvalNewton =
    ModularNewton<BlockThomas, OneStep, AlwaysRefresh, Recording<TrustRegion>>;

/// The toy recipe with the probe points, over integrator `I` and
/// transport `T`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalRecipe<I = BeVarcontrol, T = ConvectiveMixing>(
    PhantomData<(I, T)>,
);

impl<P: MathPolicy, I: Integrator, T: Transport<P>> Recipe<P>
    for EvalRecipe<I, T>
{
    const NAME: &'static str = "toy-eval-2225";
    type Eos = Counting<ToyEos>;
    type Opacity = ToyOpacity;
    type Neutrino = ZeroNeutrino;
    type Physics = ToyStructure;
    type Mesh = SplitMerge;
    type Integrator = I;
    type Controller = MesaController;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = BlockThomas;
    type Newton = EvalNewton;
    type Splitting = Order;
    type Burn = SplitBurn;
    type Transport = T;
}

/// Probe handles of one run.
#[derive(Debug, Clone, Default)]
pub struct Probes {
    /// EOS zones evaluated.
    pub eos_zones: Arc<AtomicU64>,
    /// EOS batch calls.
    pub eos_calls: Arc<AtomicU64>,
    /// Settled-zone log.
    pub settle: SettleLog,
    /// Shared one-iteration state (give the same handle to [`Predicting`]).
    pub one: OneInfo,
    /// One-iteration rule mode.
    pub one_mode: OneMode,
    /// One-iteration acceptance records.
    pub one_stats: OneStats,
    /// First-iteration predictions, per solve.
    pub predictions: PredictionLog,
}

/// The components of a probe arm.
#[must_use]
pub fn components<P: MathPolicy, I: Integrator, T: Transport<P>>(
    cfg: &ToyConfig,
    integrator: I,
    transport: T,
    order: Order,
    probes: &Probes,
) -> Components<P, EvalRecipe<I, T>> {
    let tol = cfg.dt_coeff * cfg.newton_target;
    Components {
        eos: Counting {
            inner: ToyEos,
            zones: Arc::clone(&probes.eos_zones),
            calls: Arc::clone(&probes.eos_calls),
        },
        opacity: ToyOpacity,
        neutrino: ZeroNeutrino,
        physics: ToyStructure::new(cfg.conv),
        mesh: SplitMerge::new(cfg.mesh, cfg.conv),
        integrator,
        controller: MesaController::default(),
        limits: NoLimits,
        events: NoEvents,
        linear: BlockThomas,
        newton: ModularNewton::new(
            OneStep::new(
                Logged {
                    inner: RemainingError::default(),
                    log: Arc::clone(&probes.settle),
                },
                Arc::clone(&probes.one),
                probes.one_mode,
                Arc::clone(&probes.one_stats),
                Arc::clone(&probes.predictions),
            ),
            AlwaysRefresh,
            Recording {
                inner: TrustRegion::default(),
                one: Arc::clone(&probes.one),
                tol,
                log: Arc::clone(&probes.settle),
            },
            cfg.max_newton_iterations,
        ),
        splitting: order,
        burn: SplitBurn::new(false, cfg.x_floor),
        transport,
    }
}

/// The toy's engine settings with a cache share of target `cache` added
/// (every other source keeps its tolerance).
///
/// # Errors
///
/// As [`ToyConfig::engine_settings`].
pub fn settings_with_cache(
    cfg: &ToyConfig,
    cache: f64,
) -> Result<EngineSettings, ConfigError> {
    let mut s = cfg.engine_settings()?;
    if cache > 0.0 {
        let add = cfg.dt_coeff * cache;
        let base = s.base_tolerance + add;
        for (_, share) in &mut s.shares {
            *share *= s.base_tolerance / base;
        }
        s.shares.push((ErrorSource::Cache, add / base));
        s.base_tolerance = base;
    }
    Ok(s)
}
