// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for adaptive `(Transport, Structure)` splitting:
//! 1. Verifies an adaptive `2 -> 3` pass step matches a fixed `3`-pass step
//!    bit-for-bit in accepted state, work counters, budget assessment, and
//!    `next_dt`, while running `end_try`, `finish_try`, `limits`, and
//!    `check_model` exactly once per try (zero double-counting).
//! 2. Verifies repeated `AdaptiveRetryReason::Contraction` retries terminate
//!    at `max_tries` (`EngineError::TooManyTries`) or `min_dt`
//!    (`EngineError::TimeStepTooSmall`).

use std::cell::RefCell;
use std::rc::Rc;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::budget::{
    Assessment, ErrorSource, EstimatorTerm, STALL_RATIO_LIMIT,
};
use spyres_next_engine::dial::SpeedPreset;
use spyres_next_engine::error::{
    ConfigError, EngineError, RetryCause, SolveError,
};
use spyres_next_engine::extras::{Extras, HookAction, StepView};
use spyres_next_engine::micro::{Cached, EosOut, KapOut, NeuOut};
use spyres_next_engine::newton::ModularNewton;
use spyres_next_engine::noop::{
    initial_state, settings, AlwaysRefresh, BackwardEuler, DiagonalSolver,
    FixedMesh, FullStep, NoBurn, NoEvents, Noop, NoopNewton, OneIteration, NZ,
};
use spyres_next_engine::physics::{declare_hydrostatic, OwnedFields, Physics};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::split::{
    AdaptiveRetryReason, SplitOp, SplitStage, Splitting,
};
use spyres_next_engine::state::{Derived, LayoutBuilder, State};
use spyres_next_engine::time::{
    Controller, RailLimit, Rails, StepDecision, TimestepLimits,
};
use spyres_next_engine::transport::{Corrector, Transport, TransportMode};
use spyres_next_engine::{Component, Components, Engine, Recipe, StepOutcome};
use spyres_next_num::{BlockTridiagonal, CostCounters, Exact};

const HEAT_RATE: f64 = 1.0e-3;
const TRANSPORT_STEP: f64 = 1.0e-4;
const HIGH_SPLIT_ERR: f64 = 1.0;
const LOW_SPLIT_ERR: f64 = 1.0e-6;

#[derive(Debug, Default)]
struct Counts {
    split_steps: usize,
    structure_solves: usize,
    end_try_calls: usize,
    finish_try_calls: usize,
    limits_calls: usize,
    check_model_calls: usize,
    adaptive_calls: usize,
    last_limits_ln_t0: Option<f64>,
    last_hook_ln_t0: Option<f64>,
}

#[derive(Debug)]
struct CountingPhysics(Rc<RefCell<Counts>>);

impl Component for CountingPhysics {
    fn name(&self) -> &'static str {
        "counting-physics"
    }
}

impl RowContributor<Exact> for CountingPhysics {
    type Scratch = ();

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let (nv, nb) = (ctx.layout.n_vars(), ctx.layout.block_size());
        for k in ctx.zones.clone() {
            for i in 0..nv {
                let r = k * nb + i;
                let heat = if i == 1 { HEAT_RATE * ctx.dt } else { 0.0 };
                f[r] += x[r] - ctx.history[0][r] - heat;
            }
        }
        Ok(())
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        jac: &mut BlockTridiagonal,
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        for k in ctx.zones.clone() {
            for i in 0..ctx.layout.n_vars() {
                let idx = jac.index(k, i, i);
                jac.diag[idx] += 1.0;
            }
        }
        Ok(())
    }
}

impl Physics<Exact> for CountingPhysics {
    fn prepare(
        &mut self,
        _: &State,
        _: &Derived,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.0.borrow_mut().structure_solves = 0;
        Ok(())
    }

    fn finish_try(
        &mut self,
        _start: &State,
        _trial: &State,
        _derived: &Derived,
        _dt: f64,
        _fields: &mut OwnedFields<'_>,
    ) -> Result<(), EngineError> {
        self.0.borrow_mut().finish_try_calls += 1;
        Ok(())
    }
}

#[derive(Debug)]
struct CountingTransport(Rc<RefCell<Counts>>);

impl Component for CountingTransport {
    fn name(&self) -> &'static str {
        "counting-transport"
    }
}

impl RowContributor<Exact> for CountingTransport {
    type Scratch = ();

    fn declare(&self, _layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        Ok(())
    }

    fn residual<E: Extras>(
        &self,
        _ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        _f: &mut [f64],
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        Ok(())
    }

    fn jacobian<E: Extras>(
        &self,
        _ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        _jac: &mut BlockTridiagonal,
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        Ok(())
    }
}

impl Transport<Exact> for CountingTransport {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn reads_derived(&self) -> bool {
        false
    }

    fn split_step(
        &mut self,
        state: &mut State,
        _derived: &Derived,
        _products: &StepProducts,
        dt: f64,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.0.borrow_mut().split_steps += 1;
        for v in &mut state.ln_t {
            *v += TRANSPORT_STEP * dt;
        }
        Ok(())
    }

    fn end_try(
        &mut self,
        _trial: &mut State,
        _dt: f64,
    ) -> Result<(), EngineError> {
        self.0.borrow_mut().end_try_calls += 1;
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Lag)
    }
}

#[derive(Debug)]
struct CountingLimits(Rc<RefCell<Counts>>);

impl Component for CountingLimits {
    fn name(&self) -> &'static str {
        "counting-limits"
    }
}

impl TimestepLimits<Exact> for CountingLimits {
    fn limits(
        &mut self,
        _start: &State,
        end: &State,
        _dt: f64,
        _caps: &mut Vec<RailLimit>,
    ) {
        let mut c = self.0.borrow_mut();
        c.limits_calls += 1;
        c.last_limits_ln_t0 = Some(end.ln_t[0]);
    }
}

#[derive(Debug)]
struct CountingExtras(Rc<RefCell<Counts>>);

impl Extras for CountingExtras {
    fn has_extra_heat(&self) -> bool {
        false
    }

    fn check_model(&mut self, view: &StepView<'_>) -> HookAction {
        let mut c = self.0.borrow_mut();
        c.check_model_calls += 1;
        c.last_hook_ln_t0 = Some(view.state.ln_t[0]);
        HookAction::Continue
    }
}

#[derive(Debug)]
struct HalveOnce {
    rejected: bool,
}

impl Component for HalveOnce {
    fn name(&self) -> &'static str {
        "halve-once"
    }
}

impl Controller for HalveOnce {
    fn decide(
        &mut self,
        dt: f64,
        _assessment: &Assessment,
        _order: u32,
        _rails: &Rails,
    ) -> StepDecision {
        if !self.rejected {
            self.rejected = true;
            StepDecision::Reject { retry_dt: 0.5 * dt }
        } else {
            StepDecision::Accept { next_dt: dt }
        }
    }

    fn on_failure(
        &mut self,
        dt: f64,
        _err: &SolveError,
        _rails: &Rails,
    ) -> f64 {
        0.5 * dt
    }

    fn accepted(&mut self, _dt: f64, _assessment: &Assessment) {}
}

#[derive(Debug, Clone, Copy)]
enum SplitMode {
    FixedThreePasses,
    AdaptiveTwoToThree,
    AlwaysContractionRetry,
}

#[derive(Debug)]
struct ProbeSplitting {
    stages: Vec<SplitStage>,
    mode: SplitMode,
    counts: Rc<RefCell<Counts>>,
}

impl ProbeSplitting {
    fn new(
        passes: usize,
        mode: SplitMode,
        counts: Rc<RefCell<Counts>>,
    ) -> Self {
        let mut stages = Vec::with_capacity(2 * passes);
        for _ in 0..passes {
            stages.push(SplitStage {
                op: SplitOp::Transport,
                fraction: 1.0,
            });
            stages.push(SplitStage {
                op: SplitOp::Structure,
                fraction: 1.0,
            });
        }
        Self {
            stages,
            mode,
            counts,
        }
    }
}

impl Component for ProbeSplitting {
    fn name(&self) -> &'static str {
        "probe-splitting"
    }
}

impl Splitting for ProbeSplitting {
    fn stages(&self) -> &[SplitStage] {
        &self.stages
    }

    fn estimate(&self) -> EstimatorTerm {
        let c = self.counts.borrow();
        let val = match self.mode {
            SplitMode::FixedThreePasses => {
                if c.split_steps <= 3 {
                    HIGH_SPLIT_ERR
                } else {
                    LOW_SPLIT_ERR
                }
            }
            SplitMode::AdaptiveTwoToThree => {
                // Passes 1..=2 of try 1 (steps 1..=2) and try 2 (steps 3..=4)
                // report HIGH_SPLIT_ERR; extra pass 3 (step 5) drops below
                // limit so adaptive matches fixed 3 passes identically.
                if c.split_steps < 5 {
                    HIGH_SPLIT_ERR
                } else {
                    LOW_SPLIT_ERR
                }
            }
            SplitMode::AlwaysContractionRetry => HIGH_SPLIT_ERR,
        };
        EstimatorTerm {
            source: ErrorSource::Split,
            value: val,
        }
    }

    fn adaptive_pass(
        &self,
        pass: usize,
        limit: f64,
    ) -> Result<bool, AdaptiveRetryReason> {
        let mut c = self.counts.borrow_mut();
        c.adaptive_calls += 1;
        drop(c);
        match self.mode {
            SplitMode::FixedThreePasses => Ok(false),
            SplitMode::AdaptiveTwoToThree => {
                if self.estimate().value > limit && pass < 3 {
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            SplitMode::AlwaysContractionRetry => {
                Err(AdaptiveRetryReason::Contraction)
            }
        }
    }
}

#[derive(Debug)]
struct ProbeRecipe;

impl Recipe<Exact> for ProbeRecipe {
    const NAME: &'static str = "adaptive-split-probe";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = CountingPhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = HalveOnce;
    type Limits = CountingLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = NoopNewton;
    type Splitting = ProbeSplitting;
    type Burn = NoBurn;
    type Transport = CountingTransport;
}

fn build_engine(
    passes: usize,
    mode: SplitMode,
    dt: f64,
    min_dt: f64,
    max_tries: u32,
) -> (
    Engine<Exact, ProbeRecipe, CountingExtras>,
    Rc<RefCell<Counts>>,
) {
    let counts = Rc::new(RefCell::new(Counts::default()));
    let c = Components {
        eos: Cached::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: CountingPhysics(Rc::clone(&counts)),
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: HalveOnce { rejected: false },
        limits: CountingLimits(Rc::clone(&counts)),
        events: NoEvents,
        linear: DiagonalSolver,
        newton: ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10),
        splitting: ProbeSplitting::new(passes, mode, Rc::clone(&counts)),
        burn: NoBurn::default(),
        transport: CountingTransport(Rc::clone(&counts)),
    };
    let mut start = initial_state();
    start.dt = dt;
    let mut cfg = settings(
        SpeedPreset::Full,
        vec![
            (ErrorSource::Time, 0.6),
            (ErrorSource::Newton, 0.2),
            (ErrorSource::Split, 0.2),
        ],
    );
    cfg.rails.min_dt = min_dt;
    cfg.max_tries = max_tries;
    let eng = Engine::new(c, CountingExtras(Rc::clone(&counts)), start, cfg)
        .expect("probe engine builds");
    (eng, counts)
}

#[test]
fn adaptive_split_matches_fixed_pass_count_without_double_counting() {
    let (mut adaptive, c_ad) =
        build_engine(2, SplitMode::AdaptiveTwoToThree, 2.0, 1.0e-6, 12);
    let (mut fixed, c_fx) =
        build_engine(3, SplitMode::FixedThreePasses, 2.0, 1.0e-6, 12);

    let out_ad = adaptive.step().expect("adaptive step succeeds");
    let out_fx = fixed.step().expect("fixed step succeeds");

    let (dt_ad, next_ad, a_ad) = match out_ad {
        StepOutcome::Accepted {
            dt,
            next_dt,
            assessment,
        } => (dt, next_dt, assessment),
        other => panic!("expected Accepted, got {other:?}"),
    };
    let (dt_fx, next_fx, a_fx) = match out_fx {
        StepOutcome::Accepted {
            dt,
            next_dt,
            assessment,
        } => (dt, next_dt, assessment),
        other => panic!("expected Accepted, got {other:?}"),
    };

    assert_eq!(dt_ad.to_bits(), dt_fx.to_bits());
    assert_eq!(next_ad.to_bits(), next_fx.to_bits());
    assert_eq!(a_ad.limiting, a_fx.limiting);
    assert_eq!(a_ad.ratio.to_bits(), a_fx.ratio.to_bits());
    for (r_a, r_f) in a_ad.ratios.iter().zip(&a_fx.ratios) {
        assert_eq!(r_a.to_bits(), r_f.to_bits());
    }
    assert!(a_ad.ratio_of(ErrorSource::Split) <= STALL_RATIO_LIMIT);

    // State bit-identical across all zones.
    assert_eq!(adaptive.state().model_number, fixed.state().model_number);
    assert_eq!(adaptive.state().age.to_bits(), fixed.state().age.to_bits());
    assert_eq!(adaptive.state().dt.to_bits(), fixed.state().dt.to_bits());
    for k in 0..NZ {
        assert_eq!(
            adaptive.state().ln_t[k].to_bits(),
            fixed.state().ln_t[k].to_bits(),
            "zone {k} ln_t mismatch"
        );
    }

    // Accepted-try work counters match identically (no double-counted
    // solves or evals).
    assert_eq!(
        adaptive.work().since(adaptive.wasted_work()),
        fixed.work().since(fixed.wasted_work())
    );

    // Hooks ran strictly once per try (2 tries total for end_try/finish_try/
    // limits; 1 accepted try for check_model), and saw the refined state.
    let ca = c_ad.borrow();
    let cf = c_fx.borrow();
    assert_eq!(ca.adaptive_calls, 2, "must take 1 extra pass then accept");
    assert_eq!(ca.split_steps, 5, "try1: 2 passes, try2: 3 passes");
    assert_eq!(cf.split_steps, 6, "try1: 3 passes, try2: 3 passes");
    assert_eq!(ca.end_try_calls, 2);
    assert_eq!(cf.end_try_calls, 2);
    assert_eq!(ca.finish_try_calls, 2);
    assert_eq!(cf.finish_try_calls, 2);
    assert_eq!(ca.limits_calls, 2);
    assert_eq!(cf.limits_calls, 2);
    assert_eq!(ca.check_model_calls, 1);
    assert_eq!(cf.check_model_calls, 1);
    assert_eq!(
        ca.last_limits_ln_t0.unwrap().to_bits(),
        adaptive.state().ln_t[0].to_bits()
    );
    assert_eq!(
        ca.last_hook_ln_t0.unwrap().to_bits(),
        adaptive.state().ln_t[0].to_bits()
    );
}

#[test]
fn adaptive_split_contraction_retry_terminates_at_max_tries_and_min_dt() {
    let (mut by_tries, _) =
        build_engine(2, SplitMode::AlwaysContractionRetry, 2.0, 1.0e-12, 4);
    match by_tries.step() {
        Err(EngineError::TooManyTries { last_cause, .. }) => {
            assert_eq!(
                last_cause,
                Some(RetryCause::Limit {
                    control: "adaptive_split_pass_contraction",
                    dt_factor: 0.5,
                })
            );
        }
        other => panic!("expected TooManyTries, got {other:?}"),
    }

    let (mut by_min_dt, _) =
        build_engine(2, SplitMode::AlwaysContractionRetry, 2.0, 0.6, 20);
    match by_min_dt.step() {
        Err(EngineError::TimeStepTooSmall { last_cause, .. }) => {
            assert_eq!(
                last_cause,
                Some(RetryCause::Limit {
                    control: "adaptive_split_pass_contraction",
                    dt_factor: 0.5,
                })
            );
        }
        other => panic!("expected TimeStepTooSmall, got {other:?}"),
    }
}
