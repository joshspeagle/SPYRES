// SPDX-License-Identifier: GPL-3.0-or-later
//! The no-op recipe ([`spyres_next_engine::noop`]): one trivial
//! implementation of every component trait, wired through `Recipe` and
//! driven by `Engine`, so the interfaces are shown to compose end to end
//! under both math policies (`I0.10`, `#2220`).
//!
//! The physics is the identity (`F(x) = x - x_start`), so every step leaves
//! the state unchanged apart from age and model number, and the work
//! counters have exact expected values.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;

use spyres_next_engine::assembly::AssemblyCtx;
use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{
    Assessment, ErrorBudget, ErrorSource, EstimatorTerm, Remedy,
    STALL_RATIO_LIMIT,
};
use spyres_next_engine::burn::{BurnCoupling, BurnRegime};
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::engine::{
    EngineSettings, Prepared, TryResult, TryVerdict,
};
use spyres_next_engine::error::{
    ConfigError, EngineError, LinearError, MicroError, RetryCause, SolveError,
};
use spyres_next_engine::extras::{Extras, HookAction, NoExtras, StepView};
use spyres_next_engine::mesh::{redistribute_mass, MassRate, Mesh, MeshPlan};
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, Eos, EosOut, KapOut, NeuOut, Provider, ProviderKind,
    Shadow, ThermoBatch,
};
use spyres_next_engine::newton::{
    IterationRecord, ModularNewton, Newton, NewtonOutcome, NonlinearSystem,
    ReusePolicy, Termination, Verdict as NewtonVerdict, ZoneSet,
};
use spyres_next_engine::noop::{
    components, initial_state, settings, shares, AlwaysRefresh, BackwardEuler,
    DiagonalSolver, FixedMesh, FullStep, IdentityPhysics, KeepStep, NoBurn,
    NoEvents, NoLimits, NoTransport, Noop, NoopNewton, NoopRecipe,
    OneIteration, DT, NZ,
};
use spyres_next_engine::physics::{declare_hydrostatic, Physics};
use spyres_next_engine::products::{
    BoundaryKind, ConvectiveBoundary, MixingType, StepProducts,
};
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{
    Derived, Layout, LayoutBuilder, RemapPolicy, SpeciesMajor, State,
    StructVar, VarClass, ZoneField,
};
use spyres_next_engine::time::{
    Controller, EventHit, EventLocator, Integrator, PastStep, Rails,
    StageCoefficients, StepDecision,
};
use spyres_next_engine::transport::{Corrector, Transport, TransportMode};
use spyres_next_engine::{Component, Components, Engine, Recipe, StepOutcome};
use spyres_next_num::BlockTridiagonal;
use spyres_next_num::{CostCounters, Exact, Fast, MathPolicy, WorkEvent};

/// An opacity provider returning a constant (cm^2 g^-1), for the shadow
/// test.
#[derive(Debug)]
struct ConstKap(f64);

impl<P: MathPolicy> Provider<P> for ConstKap {
    type Input = ThermoBatch;
    type Output = KapOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "const-kap"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut KapOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        out.resize(input.len());
        out.kap.val.fill(self.0);
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}

fn engine<P: MathPolicy, E: Extras>(
    rejections: u32,
    extras: E,
) -> Engine<P, NoopRecipe, E> {
    spyres_next_engine::noop::engine(rejections, extras)
        .expect("the no-op recipe builds")
}

// ---------------------------------------------------------------- tests

#[test]
fn noop_recipe_composes_and_steps_with_exact_counters() {
    let mut e = engine::<Exact, _>(0, NoExtras);
    assert_eq!(e.layout().n_vars(), 4);
    for _ in 0..3 {
        let out = e.step().unwrap();
        assert!(matches!(out, StepOutcome::Accepted { dt, .. } if dt == DT));
    }
    let s = e.state();
    let mut expected = initial_state();
    expected.age = 3.0 * DT;
    expected.model_number = 3;
    assert_eq!(*s, expected);
    // Per try: one Newton iteration whose residual and Jacobian are
    // evaluated in one pass (one refresh of three providers over NZ zones),
    // plus the end-of-try refresh; plus the initial refresh at
    // construction.
    let refreshes = 1 + 3 * 2;
    assert_eq!(
        *e.work(),
        CostCounters {
            steps: 3,
            tries: 3,
            iterations: 3,
            zone_iterations: 3 * NZ as u64,
            residuals: 3,
            jacobians: 3,
            factorizations: 3,
            solves: 3,
            provider_zones: refreshes * 3 * NZ as u64,
            burn_substeps: 0,
        }
    );
    assert_eq!(*e.wasted_work(), CostCounters::default());
    assert_eq!(e.work().wasted_fraction(e.wasted_work()), Some(0.0));
}

#[test]
fn a_rejected_try_is_counted_as_wasted_work_with_its_exact_cost() {
    let mut e = engine::<Exact, _>(1, NoExtras);
    for _ in 0..3 {
        assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
    }
    // Four tries, of which the first was rejected by the controller. A try
    // costs one Newton iteration over NZ zones with one residual, Jacobian,
    // factorization and solve, and two provider refreshes (the iterate's
    // single evaluation, the end of the try) of three providers over NZ
    // zones.
    let nz = NZ as u64;
    assert_eq!((e.work().tries, e.work().steps), (4, 3));
    assert_eq!(
        *e.wasted_work(),
        CostCounters {
            steps: 0,
            tries: 1,
            iterations: 1,
            zone_iterations: nz,
            residuals: 1,
            jacobians: 1,
            factorizations: 1,
            solves: 1,
            provider_zones: 2 * 3 * nz,
            burn_substeps: 0,
        }
    );
    assert_eq!(e.work().wasted_fraction(e.wasted_work()), Some(0.25));
}

#[test]
fn the_same_recipe_type_checks_and_runs_under_the_fast_policy() {
    let mut e = engine::<Fast, _>(0, NoExtras);
    assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
}

#[test]
fn controller_rejection_retries_with_a_shorter_step_from_the_accepted_state() {
    let mut e = engine::<Exact, _>(1, NoExtras);
    match e.step().unwrap() {
        StepOutcome::Accepted { dt, .. } => assert_eq!(dt, 0.5 * DT),
        other @ StepOutcome::Terminated { .. } => {
            panic!("unexpected {other:?}")
        }
    }
    assert_eq!((e.work().tries, e.work().steps), (2, 1));
    assert_eq!(e.state().age, 0.5 * DT);
}

#[test]
fn a_model_approximation_is_refused_at_full_fidelity_and_allowed_below() {
    let refused = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Reduced),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Balanced, shares()),
    );
    assert!(matches!(
        refused,
        Err(EngineError::Config(ConfigError::Fidelity {
            component: "no-transport",
            ..
        }))
    ));
    let allowed = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Reduced),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Approximate, shares()),
    );
    assert!(allowed.is_ok());
}

#[test]
fn an_error_source_without_a_budget_share_is_refused() {
    let r = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Full),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, vec![(ErrorSource::Newton, 1.0)]),
    );
    assert!(matches!(
        r,
        Err(EngineError::Config(ConfigError::Budget(_)))
    ));
}

#[test]
fn check_model_hook_terminates_after_accepting_the_step() {
    struct StopAtSecond(u32);
    impl Extras for StopAtSecond {
        fn check_model(&mut self, _: &StepView<'_>) -> HookAction {
            self.0 += 1;
            if self.0 == 2 {
                HookAction::Terminate {
                    reason: "second step".to_owned(),
                }
            } else {
                HookAction::Continue
            }
        }
    }
    let mut e = engine::<Exact, _>(0, StopAtSecond(0));
    assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
    assert!(matches!(e.step(), Ok(StepOutcome::Terminated { .. })));
    assert_eq!(e.state().model_number, 2);
}

#[test]
fn shadow_passes_agreeing_providers_and_fails_loudly_on_divergence() {
    let batch = one_species_batch(3);
    let mut work = CostCounters::default();
    let mut out = KapOut::default();
    let key = BatchKey::new(0, 0);

    let agree = Shadow::new(ConstKap(0.34), ConstKap(0.34), 1, 1e-12);
    Provider::<Fast>::eval_batch(
        &agree,
        key,
        &batch,
        &mut out,
        &mut ((), ()),
        &mut work,
    )
    .unwrap();
    assert_eq!(out.kap.val, [0.34; 3]);
    assert_eq!(Provider::<Fast>::kind(&agree), ProviderKind::Shadow);

    let differ = Shadow::new(ConstKap(0.34), ConstKap(0.35), 1, 1e-3);
    let e = Provider::<Exact>::eval_batch(
        &differ,
        key,
        &batch,
        &mut out,
        &mut ((), ()),
        &mut work,
    );
    assert!(matches!(e, Err(MicroError::ShadowDivergence { .. })));
    assert_eq!(work.provider_zones, 12);
}

#[test]
fn shadow_samples_by_model_and_chunk_never_by_call_count() {
    // Period 2: batch (n, c) is checked when n + c is even. The verdict for
    // a key is the same however often, and in whatever order, it is asked.
    let batch = one_species_batch(2);
    let differ = Shadow::new(ConstKap(0.34), ConstKap(0.35), 2, 1e-3);
    let mut work = CostCounters::default();
    let mut run = |model: u64, chunk: u32| {
        Provider::<Exact>::eval_batch(
            &differ,
            BatchKey::new(model, chunk),
            &batch,
            &mut KapOut::default(),
            &mut ((), ()),
            &mut work,
        )
        .is_ok()
    };
    let verdicts: Vec<bool> =
        [(1, 0), (1, 0), (2, 0), (1, 1), (3, 0), (1, 0), (2, 1)]
            .into_iter()
            .map(|(n, c)| run(n, c))
            .collect();
    assert_eq!(verdicts, [true, true, false, false, true, true, true]);
    // Seven primary evaluations and two sampled oracle evaluations, of two
    // zones each.
    assert_eq!(work.provider_zones, (7 + 2) * 2);
}

// ------------------------------------------------- recipes for driver tests

fn one_species_batch(n: usize) -> ThermoBatch {
    let mut b = ThermoBatch {
        ln_rho: vec![0.0; n],
        ln_t: vec![16.0; n],
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x: SpeciesMajor::zeros(1, n),
        ..ThermoBatch::default()
    };
    b.x.species_mut(0).fill(1.0);
    b
}

/// An EOS that echoes its input: `ln_p = ln T` (other fields zero), so the
/// derived data show which state they were computed from.
#[derive(Debug, Default)]
struct EchoEos;

impl<P: MathPolicy> Provider<P> for EchoEos {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "echo-eos"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        out.resize(input.len());
        out.ln_p.val.copy_from_slice(&input.ln_t);
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}

/// How the test transport's splitting estimate depends on its step.
#[derive(Debug, Clone, Copy)]
enum SplitModel {
    /// No splitting error.
    None,
    /// `ratio * (dt / DT)` times the splitting tolerance: first order.
    FirstOrder(f64),
    /// `ratio` times the splitting tolerance at every step: a jump.
    Jump(f64),
}

/// Splitting tolerance of [`split_shares`] at accuracy 1 (base `1e-4`).
const SPLIT_TOL: f64 = 1e-4 * 0.4;

/// A split transport that fails when the derived data it receives do not
/// belong to the state it receives, and reports a splitting estimate.
#[derive(Debug)]
struct CheckingTransport {
    split: SplitModel,
    last: f64,
    /// Call (from 1) that fails with a recoverable solve error, as the
    /// composition solve's rejection does; 0 never.
    fail_at: u32,
    calls: u32,
}

impl CheckingTransport {
    fn new(split: SplitModel) -> Self {
        Self {
            split,
            last: 0.0,
            fail_at: 0,
            calls: 0,
        }
    }

    /// Fails its `n`-th call with a recoverable solve error.
    fn failing_at(n: u32) -> Self {
        Self {
            fail_at: n,
            ..Self::new(SplitModel::None)
        }
    }
}

impl Component for CheckingTransport {
    fn name(&self) -> &'static str {
        "checking-transport"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        match self.split {
            SplitModel::None => &[],
            _ => &[ErrorSource::Split],
        }
    }
}

impl<P: MathPolicy> RowContributor<P> for CheckingTransport {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for CheckingTransport {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        _: &StepProducts,
        dt: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        if derived.eos.ln_p.val != state.ln_t {
            return Err(EngineError::Component {
                component: "checking-transport",
                message: "derived data of another state".to_owned(),
            });
        }
        self.calls += 1;
        if self.calls == self.fail_at {
            return Err(EngineError::Solve(SolveError::Diverged {
                iteration: 1,
                detail: None,
            }));
        }
        self.last = match self.split {
            SplitModel::None => 0.0,
            SplitModel::FirstOrder(r) => r * (dt / DT) * SPLIT_TOL,
            SplitModel::Jump(r) => r * SPLIT_TOL,
        };
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm {
            source: ErrorSource::Split,
            value: self.last,
        }
    }
}

/// A split burn that raises `ln T` of every zone by `heat`, or by
/// `heat * dt / DT` when `scaled`.
#[derive(Debug, Default)]
struct HeatBurn {
    heat: f64,
    scaled: bool,
    regimes: Vec<BurnRegime>,
}

impl Component for HeatBurn {
    fn name(&self) -> &'static str {
        "heat-burn"
    }
}

impl<P: MathPolicy> RowContributor<P> for HeatBurn {
    type Scratch = ();
}

impl<P: MathPolicy> BurnCoupling<P> for HeatBurn {
    fn prepare(&mut self, s: &State, _: &Derived) -> Result<(), EngineError> {
        self.regimes = vec![BurnRegime::Split; s.n_zones()];
        Ok(())
    }

    fn regimes(&self) -> &[BurnRegime] {
        &self.regimes
    }

    fn split_step(
        &mut self,
        state: &mut State,
        _: &StepProducts,
        dt: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let heat = if self.scaled {
            self.heat * dt / DT
        } else {
            self.heat
        };
        for t in &mut state.ln_t {
            *t += heat;
        }
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Burn)
    }
}

/// A fixed stage sequence.
#[derive(Debug)]
struct Stages(Vec<SplitStage>);

impl Stages {
    fn of(ops: &[SplitOp]) -> Self {
        Self(
            ops.iter()
                .map(|&op| SplitStage { op, fraction: 1.0 })
                .collect(),
        )
    }
}

impl Component for Stages {
    fn name(&self) -> &'static str {
        "stages"
    }
}

impl Splitting for Stages {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

/// Backward Euler whose time estimate is `ratio * (dt / DT)` times the
/// time tolerance of [`split_shares`]: first order in the step.
#[derive(Debug)]
struct ScaledTime(f64);

impl Component for ScaledTime {
    fn name(&self) -> &'static str {
        "scaled-time"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }
}

impl Integrator for ScaledTime {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BackwardEuler.weights(layout, x, w);
    }

    fn estimate(&self, _: &[Vec<f64>], _: &[f64], dt: f64) -> EstimatorTerm {
        EstimatorTerm {
            source: ErrorSource::Time,
            value: self.0 * (dt / DT) * SPLIT_TOL,
        }
    }
}

/// Finds an event at absolute age `at` (s) and records the start age and
/// step of every call.
#[derive(Debug)]
struct EventAt {
    at: f64,
    seen: Rc<RefCell<Vec<(f64, f64)>>>,
}

impl Component for EventAt {
    fn name(&self) -> &'static str {
        "event-at"
    }
}

impl EventLocator for EventAt {
    fn locate(
        &mut self,
        start: &State,
        end: &State,
        age: f64,
        dt: f64,
    ) -> Option<EventHit> {
        assert_eq!((start.age, end.age), (age, age), "end age not advanced");
        self.seen.borrow_mut().push((age, dt));
        let fraction = (self.at - age) / dt;
        (fraction > 0.0 && fraction < 1.0).then_some(EventHit {
            fraction,
            name: "age",
        })
    }
}

/// A recipe of no-op components with a chosen EOS, integrator, event
/// locator, splitting, burn and transport.
#[derive(Debug)]
struct Custom<Eo, In, Ev, Sp, Bu, Tr, Nw = NoopNewton>(
    PhantomData<(Eo, In, Ev, Sp, Bu, Tr, Nw)>,
);

impl<P, Eo, In, Ev, Sp, Bu, Tr, Nw> Recipe<P>
    for Custom<Eo, In, Ev, Sp, Bu, Tr, Nw>
where
    P: MathPolicy,
    Eo: Eos<P>,
    In: Integrator,
    Ev: EventLocator,
    Sp: Splitting,
    Bu: BurnCoupling<P>,
    Tr: Transport<P>,
    Nw: Newton<DiagonalSolver> + std::fmt::Debug,
{
    const NAME: &'static str = "custom";
    type Eos = Eo;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = IdentityPhysics;
    type Mesh = FixedMesh;
    type Integrator = In;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = Ev;
    type Linear = DiagonalSolver;
    type Newton = Nw;
    type Splitting = Sp;
    type Burn = Bu;
    type Transport = Tr;
}

type CustomComponents<P, Eo, In, Ev, Sp, Bu, Tr> =
    Components<P, Custom<Eo, In, Ev, Sp, Bu, Tr>>;

#[allow(clippy::too_many_arguments)]
fn custom<P, Eo, In, Ev, Sp, Bu, Tr>(
    eos: Eo,
    integrator: In,
    events: Ev,
    splitting: Sp,
    burn: Bu,
    transport: Tr,
    rejections: u32,
) -> CustomComponents<P, Eo, In, Ev, Sp, Bu, Tr>
where
    P: MathPolicy,
    Eo: Eos<P>,
    In: Integrator,
    Ev: EventLocator,
    Sp: Splitting,
    Bu: BurnCoupling<P>,
    Tr: Transport<P>,
{
    Components {
        eos,
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: IdentityPhysics,
        mesh: FixedMesh,
        integrator,
        controller: KeepStep::new(rejections),
        limits: NoLimits,
        events,
        linear: DiagonalSolver,
        newton: ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10),
        splitting,
        burn,
        transport,
    }
}

/// Shares with a splitting share: time 0.4, Newton 0.2, split 0.4.
fn split_shares() -> Vec<(ErrorSource, f64)> {
    vec![
        (ErrorSource::Time, 0.4),
        (ErrorSource::Newton, 0.2),
        (ErrorSource::Split, 0.4),
    ]
}

fn run_engine<R: Recipe<Exact>>(
    c: Components<Exact, R>,
    shares: Vec<(ErrorSource, f64)>,
) -> Engine<Exact, R, NoExtras> {
    Engine::new(
        c,
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, shares),
    )
    .expect("the test recipe builds")
}

fn accepted_dt(out: StepOutcome) -> f64 {
    match out {
        StepOutcome::Accepted { dt, .. } => dt,
        other @ StepOutcome::Terminated { .. } => {
            panic!("unexpected {other:?}")
        }
    }
}

// ------------------------------------------------------ driver tests

#[test]
fn a_retry_after_a_rejected_try_never_hands_transport_stale_microphysics() {
    // Stages: transport, a burn that heats every zone, structure. The first
    // try is rejected after its burn heated the trial and the end of the try
    // refreshed the derived data for that heated state. The retry starts
    // from the reset trial; transport must receive data for that state,
    // not for the abandoned one.
    let ops = [SplitOp::Transport, SplitOp::Burn, SplitOp::Structure];
    let mut e = run_engine(
        custom::<Exact, _, _, _, _, _, _>(
            EchoEos,
            BackwardEuler,
            NoEvents,
            Stages::of(&ops),
            HeatBurn {
                heat: 1.0,
                ..HeatBurn::default()
            },
            CheckingTransport::new(SplitModel::None),
            1,
        ),
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    assert_eq!(e.state().ln_t, vec![17.0; NZ]);
    // Shared refreshes of three providers over NZ zones: one at
    // construction; per try one at the Newton iterate (residual and
    // Jacobian in one pass) and one at the end of the try (the solve
    // changed the trial). The retry's transport reads the data the step
    // started with, put back after the rejection, as the first try's
    // transport reads the construction refresh.
    let refreshes = 1 + 2 + 2;
    assert_eq!(e.work().provider_zones, refreshes * 3 * NZ as u64);
}

/// The engine of [`retry_engine`].
type RetryEngine<Nw> = Engine<
    Exact,
    Custom<
        EchoEos,
        BackwardEuler,
        NoEvents,
        Stages,
        HeatBurn,
        CheckingTransport,
        Nw,
    >,
    NoExtras,
>;

/// A custom engine with Newton `newton`, stages `ops`, a burn that heats
/// in proportion to the step and `transport`, rejecting `rejections`
/// tries by the controller.
fn retry_engine<Nw: Newton<DiagonalSolver> + std::fmt::Debug>(
    newton: Nw,
    ops: &[SplitOp],
    transport: CheckingTransport,
    rejections: u32,
) -> RetryEngine<Nw> {
    let c = custom::<Exact, _, _, _, _, _, _>(
        EchoEos,
        BackwardEuler,
        NoEvents,
        Stages::of(ops),
        HeatBurn {
            heat: 1.0,
            scaled: true,
            ..HeatBurn::default()
        },
        transport,
        rejections,
    );
    let c = Components {
        eos: c.eos,
        opacity: c.opacity,
        neutrino: c.neutrino,
        physics: c.physics,
        mesh: c.mesh,
        integrator: c.integrator,
        controller: c.controller,
        limits: c.limits,
        events: c.events,
        linear: c.linear,
        newton,
        splitting: c.splitting,
        burn: c.burn,
        transport: c.transport,
    };
    Engine::new(
        c,
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, shares()),
    )
    .expect("the test recipe builds")
}

#[test]
fn a_retry_after_a_failed_structure_solve_starts_like_a_retry_after_a_rejection(
) {
    // Stages: transport, a burn that heats in proportion to the step,
    // structure. The first try's structure solve refreshes the microphysics
    // at its heated iterate and then fails. The retry (half the step) must
    // invalidate them like any other retry: its transport must see data of
    // the reset state, and the step must end with the bits of a step whose
    // first try the controller rejected.
    let ops = [SplitOp::Transport, SplitOp::Burn, SplitOp::Structure];
    let mut failed = retry_engine(
        EvalThenFail::new(1),
        &ops,
        CheckingTransport::new(SplitModel::None),
        0,
    );
    let mut rejected = retry_engine(
        EvalThenFail::new(0),
        &ops,
        CheckingTransport::new(SplitModel::None),
        1,
    );
    assert_eq!(accepted_dt(failed.step().unwrap()), 0.5 * DT);
    assert_eq!(accepted_dt(rejected.step().unwrap()), 0.5 * DT);
    assert_eq!(failed.retries().solve, 1);
    assert_eq!(failed.state(), rejected.state());
}

#[test]
fn a_retry_after_a_composition_rejection_starts_like_a_retry_after_a_rejection()
{
    // Stages: transport, the heating burn, transport again, structure. The
    // second transport of the first try (after the burn, with microphysics
    // refreshed for the heated state) fails as the composition solve does
    // when MESA's limits reject an iterate. The retry's first transport
    // must see data of the reset state.
    let ops = [
        SplitOp::Transport,
        SplitOp::Burn,
        SplitOp::Transport,
        SplitOp::Structure,
    ];
    let mut failed = retry_engine(
        EvalThenFail::new(0),
        &ops,
        CheckingTransport::failing_at(2),
        0,
    );
    let mut rejected = retry_engine(
        EvalThenFail::new(0),
        &ops,
        CheckingTransport::new(SplitModel::None),
        1,
    );
    assert_eq!(accepted_dt(failed.step().unwrap()), 0.5 * DT);
    assert_eq!(accepted_dt(rejected.step().unwrap()), 0.5 * DT);
    assert_eq!(failed.retries().solve, 1);
    assert_eq!(failed.state(), rejected.state());
}

#[test]
fn a_split_stage_that_changes_the_state_refreshes_microphysics_for_the_next() {
    // Stages: the heating burn, then transport. Transport must see data for
    // the heated state, not for the state at the start of the try.
    let ops = [SplitOp::Burn, SplitOp::Transport, SplitOp::Structure];
    let mut e = run_engine(
        custom::<Exact, _, _, _, _, _, _>(
            EchoEos,
            BackwardEuler,
            NoEvents,
            Stages::of(&ops),
            HeatBurn {
                heat: 1.0,
                ..HeatBurn::default()
            },
            CheckingTransport::new(SplitModel::None),
            0,
        ),
        shares(),
    );
    for _ in 0..2 {
        assert_eq!(accepted_dt(e.step().unwrap()), DT);
    }
    assert_eq!(e.state().ln_t, vec![18.0; NZ]);
}

#[test]
fn the_event_locator_receives_the_start_age_and_step_and_the_step_lands_on_it()
{
    // An event at a quarter of the first step: the first try is cut to land
    // on it, and the shortened try ends exactly there (fraction 1, not
    // inside the step), so it is accepted.
    let seen = Rc::new(RefCell::new(Vec::new()));
    let mut e = run_engine(
        custom::<Exact, _, _, _, _, _, _>(
            Noop::<EosOut>::default(),
            BackwardEuler,
            EventAt {
                at: 0.25 * DT,
                seen: Rc::clone(&seen),
            },
            Stages::of(&[SplitOp::Structure]),
            HeatBurn::default(),
            CheckingTransport::new(SplitModel::None),
            0,
        ),
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.25 * DT);
    assert_eq!(e.state().age, 0.25 * DT);
    assert_eq!(*seen.borrow(), [(0.0, DT), (0.0, 0.25 * DT)]);
    // The next step starts at the event age.
    let _ = e.step().unwrap();
    assert_eq!(seen.borrow()[2].0, 0.25 * DT);
}

fn split_engine(
    split: SplitModel,
    time_ratio: f64,
) -> Engine<
    Exact,
    Custom<EchoEos, ScaledTime, NoEvents, Stages, HeatBurn, CheckingTransport>,
    NoExtras,
> {
    let ops = [SplitOp::Transport, SplitOp::Structure];
    run_engine(
        custom(
            EchoEos,
            ScaledTime(time_ratio),
            NoEvents,
            Stages::of(&ops),
            HeatBurn::default(),
            CheckingTransport::new(split),
            0,
        ),
        split_shares(),
    )
}

#[test]
fn a_splitting_error_that_converges_with_the_step_keeps_cutting_it() {
    // Ratio 3.6 at DT, 1.8 at DT/2 (above the stall threshold 3.6 *
    // sqrt(1/2) = 2.55, so converging), 0.9 at DT/4: accepted at DT/4
    // without a model approximation.
    let mut e = split_engine(SplitModel::FirstOrder(3.6), 0.0);
    assert_eq!(accepted_dt(e.step().unwrap()), 0.25 * DT);
    assert_eq!(e.work().tries, 3);
    assert_eq!(e.confidence().approximations, []);
}

#[test]
fn a_splitting_error_that_does_not_shrink_is_recorded_and_stops_the_cuts() {
    // Ratio 3.6 at every step: rejected at DT, stalled at DT/2 (3.6 > 2.55),
    // accepted there and recorded as a model approximation.
    let mut e = split_engine(SplitModel::Jump(3.6), 0.0);
    let out = e.step().unwrap();
    let StepOutcome::Accepted { dt, assessment, .. } = out else {
        panic!("unexpected {out:?}")
    };
    assert_eq!(dt, 0.5 * DT);
    assert_eq!(e.work().tries, 2);
    // The accepted assessment still reports the splitting error.
    assert_eq!(assessment.limiting, Some(ErrorSource::Split));
    let rec = e.confidence().approximations.as_slice();
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].model_number, 1);
    assert_eq!(rec[0].source, ErrorSource::Split);
    assert_eq!((rec[0].dt_before, rec[0].dt_after), (DT, 0.5 * DT));
    assert!((rec[0].ratio - 3.6).abs() < 1e-12);
}

#[test]
fn a_stalled_splitting_error_never_hides_an_error_from_another_source() {
    // The splitting error stalls at DT/2, but the time error (3.6 * dt/DT
    // in ratio) still exceeds its share there and keeps cutting the step
    // until DT/4.
    let mut e = split_engine(SplitModel::Jump(3.6), 3.6);
    assert_eq!(accepted_dt(e.step().unwrap()), 0.25 * DT);
    assert_eq!(e.work().tries, 3);
    assert_eq!(e.confidence().approximations.len(), 1);
}

#[test]
fn a_stall_at_ratio_three_is_accepted_and_recorded_under_the_limit() {
    let mut e = split_engine(SplitModel::Jump(3.0), 0.0);
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    let rec = e.confidence().approximations.as_slice();
    assert_eq!(rec.len(), 1);
    assert!((rec[0].ratio - 3.0).abs() < 1e-12);
    assert_eq!(e.confidence().stall_ratio_limit, STALL_RATIO_LIMIT);
    assert_eq!(STALL_RATIO_LIMIT, 10.0);
}

#[test]
fn a_stall_at_ratio_eleven_stops_the_run_naming_source_ratio_and_tries() {
    let mut e = split_engine(SplitModel::Jump(11.0), 0.0);
    let err = e.step().unwrap_err();
    let EngineError::StallOverLimit {
        source,
        ratio,
        limit,
        model_number,
        ref tries,
    } = err
    else {
        panic!("unexpected {err:?}")
    };
    assert_eq!(source, ErrorSource::Split);
    assert!((ratio - 11.0).abs() < 1e-9);
    assert_eq!(limit, STALL_RATIO_LIMIT);
    assert_eq!(model_number, 1);
    // Rejected at DT, stalled at DT/2, where the run stops: no third try.
    assert_eq!(tries.len(), 2);
    assert_eq!((tries[0].0, tries[1].0), (DT, 0.5 * DT));
    for (_, est) in tries {
        assert!((est / (11.0 * SPLIT_TOL) - 1.0).abs() < 1e-12);
    }
    assert_eq!(e.work().tries, 2);
    assert_eq!(e.confidence().approximations, []);
    assert_eq!(e.state().model_number, 0);
    let text = err.to_string();
    assert!(text.contains("Split") && text.contains("above the limit 10"));
}

#[test]
fn a_large_splitting_error_that_still_shrinks_is_retried_as_usual() {
    // Ratio 12, 6, 3, 1.5, 0.75 at DT / 2^k: above the limit at first but
    // converging at first order, so cut until accepted at DT/16.
    let mut e = split_engine(SplitModel::FirstOrder(12.0), 0.0);
    assert_eq!(accepted_dt(e.step().unwrap()), DT / 16.0);
    assert_eq!(e.work().tries, 5);
    assert_eq!(e.confidence().approximations, []);
}

// ------------------------------------------- recipes for failure and reuse

/// A mesh that remeshes onto the same cells before every step and reports
/// a remap estimate of `ratio` times the remap tolerance of
/// [`remap_shares`].
#[derive(Debug)]
struct CopyMesh(f64);

/// Remap tolerance of [`remap_shares`] at accuracy 1 (base `1e-4`).
const REMAP_TOL: f64 = 1e-4 * 0.4;

impl Component for CopyMesh {
    fn name(&self) -> &'static str {
        "copy-mesh"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Remap]
    }
}

impl<P: MathPolicy> RowContributor<P> for CopyMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for CopyMesh {
    fn plan(
        &mut self,
        s: &State,
        _: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        Ok(Some(MeshPlan { dm: s.dm.clone() }))
    }

    fn remap(
        &mut self,
        _: &MeshPlan,
        from: &State,
        to: &mut State,
        _: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        to.clone_from(from);
        Ok(EstimatorTerm {
            source: ErrorSource::Remap,
            value: self.0 * REMAP_TOL,
        })
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }
}

/// Shares with a remap share: time 0.4, Newton 0.2, remap 0.4.
fn remap_shares() -> Vec<(ErrorSource, f64)> {
    vec![
        (ErrorSource::Time, 0.4),
        (ErrorSource::Newton, 0.2),
        (ErrorSource::Remap, 0.4),
    ]
}

/// Newton that fails its first `failures` solves with `error`, then solves
/// as the no-op Newton does.
#[derive(Debug)]
struct FailingNewton {
    failures: u32,
    error: SolveError,
    inner: NoopNewton,
}

impl FailingNewton {
    fn new(failures: u32, error: SolveError) -> Self {
        Self {
            failures,
            error,
            inner: ModularNewton::new(
                OneIteration,
                AlwaysRefresh,
                FullStep,
                10,
            ),
        }
    }
}

impl Component for FailingNewton {
    fn name(&self) -> &'static str {
        "failing-newton"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Newton]
    }
}

impl Newton<DiagonalSolver> for FailingNewton {
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut DiagonalSolver,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError> {
        if self.failures > 0 {
            self.failures -= 1;
            return Err(self.error.clone());
        }
        self.inner.solve(system, linear, x, tol, work)
    }

    fn invalidate(&mut self) {
        Newton::<DiagonalSolver>::invalidate(&mut self.inner);
    }
}

/// Newton that evaluates the system once and then fails its first
/// `failures` solves with a recoverable divergence, as a structure solve
/// that fails after the microphysics were refreshed at its iterate; then
/// solves as the no-op Newton does.
#[derive(Debug)]
struct EvalThenFail {
    failures: u32,
    inner: NoopNewton,
}

impl EvalThenFail {
    fn new(failures: u32) -> Self {
        Self {
            failures,
            inner: ModularNewton::new(
                OneIteration,
                AlwaysRefresh,
                FullStep,
                10,
            ),
        }
    }
}

impl Component for EvalThenFail {
    fn name(&self) -> &'static str {
        "eval-then-fail-newton"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Newton]
    }
}

impl Newton<DiagonalSolver> for EvalThenFail {
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut DiagonalSolver,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError> {
        if self.failures > 0 {
            self.failures -= 1;
            let mut f = vec![0.0; x.len()];
            system.evaluate(x, &ZoneSet::All, &mut f, None, work)?;
            return Err(SolveError::Diverged {
                iteration: 1,
                detail: None,
            });
        }
        self.inner.solve(system, linear, x, tol, work)
    }

    fn invalidate(&mut self) {
        Newton::<DiagonalSolver>::invalidate(&mut self.inner);
    }
}

/// Per structure solve: the unknowns it starts from, those it ends with
/// and the prediction displacement it was handed.
type Solves = Rc<RefCell<Vec<(Vec<f64>, Vec<f64>, Option<f64>)>>>;

/// Newton that records, for each solve, the unknowns it starts from, the
/// unknowns it ends with and the prediction displacement it was handed,
/// then solves as the no-op Newton does.
#[derive(Debug)]
struct RecordingNewton {
    seen: Solves,
    pending: Option<f64>,
    inner: NoopNewton,
}

impl Component for RecordingNewton {
    fn name(&self) -> &'static str {
        "recording-newton"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Newton]
    }
}

impl Newton<DiagonalSolver> for RecordingNewton {
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut DiagonalSolver,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError> {
        let entry = x.to_vec();
        let out = self.inner.solve(system, linear, x, tol, work);
        self.seen
            .borrow_mut()
            .push((entry, x.to_vec(), self.pending.take()));
        out
    }

    fn invalidate(&mut self) {
        Newton::<DiagonalSolver>::invalidate(&mut self.inner);
    }

    fn predicted(&mut self, displacement: Option<f64>) {
        self.pending = displacement;
    }
}

/// Backward Euler whose prediction moves every unknown by `shift`.
#[derive(Debug)]
struct ShiftingPrediction {
    shift: f64,
}

impl Component for ShiftingPrediction {
    fn name(&self) -> &'static str {
        "shifting-prediction"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }
}

impl Integrator for ShiftingPrediction {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BackwardEuler.weights(layout, x, w);
    }

    fn estimate(&self, _: &[Vec<f64>], _: &[f64], _: f64) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Time)
    }

    fn predictor_depth(&self) -> usize {
        1
    }

    fn predict(&self, _: &[PastStep], _: f64, x: &mut [f64]) {
        for v in x {
            *v += self.shift;
        }
    }
}

/// The recipe of the two-pass prediction test.
type Recorded = Custom<
    Noop<EosOut>,
    ShiftingPrediction,
    NoEvents,
    Stages,
    NoBurn,
    NoTransport,
    RecordingNewton,
>;

#[test]
fn a_second_structure_solve_of_a_try_starts_from_the_first_solves_solution() {
    // Two structure solves per try (a corrector pass). The first starts
    // from the prediction (the start moved by the shift); the second must
    // start from the first one's solution bit for bit, unpredicted, with
    // no one-iteration estimate. The second step is checked: the first
    // has no accepted past to predict from.
    let seen = Rc::new(RefCell::new(Vec::new()));
    let c = custom::<Exact, _, _, _, _, _, _>(
        Noop::<EosOut>::default(),
        ShiftingPrediction { shift: 0.25 },
        NoEvents,
        Stages::of(&[SplitOp::Structure, SplitOp::Structure]),
        NoBurn::default(),
        NoTransport::new(Fidelity::Full),
        0,
    );
    let c: Components<Exact, Recorded> = Components {
        eos: c.eos,
        opacity: c.opacity,
        neutrino: c.neutrino,
        physics: c.physics,
        mesh: c.mesh,
        integrator: c.integrator,
        controller: c.controller,
        limits: c.limits,
        events: c.events,
        linear: c.linear,
        newton: RecordingNewton {
            seen: Rc::clone(&seen),
            pending: None,
            inner: noop_newton(),
        },
        splitting: c.splitting,
        burn: c.burn,
        transport: c.transport,
    };
    let mut e = Engine::new(
        c,
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, shares()),
    )
    .expect("the test recipe builds");
    e.step().expect("first step");
    let start = {
        let s = e.state();
        let mut x = vec![0.0; s.n_zones() * e.layout().block_size()];
        e.layout().gather(s, &mut x).expect("gather");
        x
    };
    seen.borrow_mut().clear();
    e.step().expect("second step");
    let seen = seen.borrow();
    assert_eq!(seen.len(), 2, "two structure solves");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let shifted: Vec<f64> = start.iter().map(|v| v + 0.25).collect();
    assert_eq!(bits(&seen[0].0), bits(&shifted), "first solve: predicted");
    assert_eq!(bits(&seen[1].0), bits(&seen[0].1), "second solve: pass 1");
    assert_eq!(seen[1].2, None, "no one-iteration estimate in pass 2");
}

/// Refreshes the Jacobian only when no factorization is held.
#[derive(Debug, Default)]
struct KeepFactor;

impl ReusePolicy for KeepFactor {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        false
    }
}

/// Accepts every try at its own step, recording the steps it was told
/// were accepted.
#[derive(Debug)]
struct Recording(Rc<RefCell<Vec<f64>>>);

impl Component for Recording {
    fn name(&self) -> &'static str {
        "recording"
    }
}

impl Controller for Recording {
    fn decide(
        &mut self,
        dt: f64,
        _: &Assessment,
        _: u32,
        _: &Rails,
    ) -> StepDecision {
        StepDecision::Accept { next_dt: dt }
    }

    fn on_failure(&mut self, dt: f64, _: &SolveError, _: &Rails) -> f64 {
        dt * 0.5
    }

    fn accepted(&mut self, dt: f64, _: &Assessment) {
        self.0.borrow_mut().push(dt);
    }
}

/// Proposes a NaN step.
#[derive(Debug)]
struct NanController;

impl Component for NanController {
    fn name(&self) -> &'static str {
        "nan-controller"
    }
}

impl Controller for NanController {
    fn decide(
        &mut self,
        _: f64,
        _: &Assessment,
        _: u32,
        _: &Rails,
    ) -> StepDecision {
        StepDecision::Accept { next_dt: f64::NAN }
    }

    fn on_failure(&mut self, _: f64, _: &SolveError, _: &Rails) -> f64 {
        f64::NAN
    }
}

/// An EOS echoing `ln T` into `ln_p` that reports zones with `ln T` above
/// `max_ln_t` as out of domain.
#[derive(Debug)]
struct DomainEcho {
    max_ln_t: f64,
}

impl<P: MathPolicy> Provider<P> for DomainEcho {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "domain-echo"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        if let Some(i) = input.ln_t.iter().position(|t| *t > self.max_ln_t) {
            return Err(MicroError::OutOfDomain {
                provider: "domain-echo",
                zone: input.first_zone + i,
            });
        }
        out.resize(input.len());
        out.ln_p.val.copy_from_slice(&input.ln_t);
        Ok(())
    }
}

/// An EOS echoing `ln T` into `ln_p` whose lookup fails (an oracle error,
/// as a table that does not cover the input) for `ln T` above `max_ln_t`.
#[derive(Debug)]
struct OracleEcho {
    max_ln_t: f64,
}

impl<P: MathPolicy> Provider<P> for OracleEcho {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "oracle-echo"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        if let Some(t) = input.ln_t.iter().find(|t| **t > self.max_ln_t) {
            return Err(MicroError::Oracle {
                provider: "oracle-echo",
                message: format!("no table covers ln T = {t}"),
            });
        }
        out.resize(input.len());
        out.ln_p.val.copy_from_slice(&input.ln_t);
        Ok(())
    }
}

/// An EOS echoing `min(ln T, cap)`: it agrees with [`EchoEos`] below the
/// cap, so a shadow pair of the two diverges only above it.
#[derive(Debug)]
struct CappedEcho(f64);

impl<P: MathPolicy> Provider<P> for CappedEcho {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "capped-echo"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        out.resize(input.len());
        for (p, t) in out.ln_p.val.iter_mut().zip(&input.ln_t) {
            *p = t.min(self.0);
        }
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}

/// A recipe of no-op components with a chosen EOS, mesh, controller,
/// Newton, splitting and burn.
#[derive(Debug)]
struct Parts<Eo, Me, Ct, Nw, Sp, Bu>(PhantomData<(Eo, Me, Ct, Nw, Sp, Bu)>);

impl<P, Eo, Me, Ct, Nw, Sp, Bu> Recipe<P> for Parts<Eo, Me, Ct, Nw, Sp, Bu>
where
    P: MathPolicy,
    Eo: Eos<P>,
    Me: Mesh<P>,
    Ct: Controller,
    Nw: Newton<DiagonalSolver>,
    Sp: Splitting,
    Bu: BurnCoupling<P>,
{
    const NAME: &'static str = "parts";
    type Eos = Eo;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = IdentityPhysics;
    type Mesh = Me;
    type Integrator = BackwardEuler;
    type Controller = Ct;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = Nw;
    type Splitting = Sp;
    type Burn = Bu;
    type Transport = NoTransport;
}

type PartsEngine<Eo, Me, Ct, Nw, Sp, Bu, X> =
    Engine<Exact, Parts<Eo, Me, Ct, Nw, Sp, Bu>, X>;

/// [`try_parts`]'s result.
type PartsResult<Eo, Me, Ct, Nw, Sp, Bu, X> =
    Result<PartsEngine<Eo, Me, Ct, Nw, Sp, Bu, X>, EngineError>;

#[allow(clippy::too_many_arguments)]
fn parts<Eo, Me, Ct, Nw, Sp, Bu, X>(
    eos: Eo,
    mesh: Me,
    controller: Ct,
    newton: Nw,
    splitting: Sp,
    burn: Bu,
    extras: X,
    shares: Vec<(ErrorSource, f64)>,
) -> PartsEngine<Eo, Me, Ct, Nw, Sp, Bu, X>
where
    Eo: Eos<Exact>,
    Me: Mesh<Exact>,
    Ct: Controller,
    Nw: Newton<DiagonalSolver>,
    Sp: Splitting,
    Bu: BurnCoupling<Exact>,
    X: Extras,
{
    try_parts(
        eos, mesh, controller, newton, splitting, burn, extras, shares,
    )
    .expect("the test recipe builds")
}

#[allow(clippy::too_many_arguments)]
fn try_parts<Eo, Me, Ct, Nw, Sp, Bu, X>(
    eos: Eo,
    mesh: Me,
    controller: Ct,
    newton: Nw,
    splitting: Sp,
    burn: Bu,
    extras: X,
    shares: Vec<(ErrorSource, f64)>,
) -> PartsResult<Eo, Me, Ct, Nw, Sp, Bu, X>
where
    Eo: Eos<Exact>,
    Me: Mesh<Exact>,
    Ct: Controller,
    Nw: Newton<DiagonalSolver>,
    Sp: Splitting,
    Bu: BurnCoupling<Exact>,
    X: Extras,
{
    try_parts_at(
        eos,
        mesh,
        controller,
        newton,
        splitting,
        burn,
        extras,
        initial_state(),
        settings(SpeedPreset::Full, shares),
    )
}

/// As [`try_parts`] from `state` with `settings`.
#[allow(clippy::too_many_arguments)]
fn try_parts_at<Eo, Me, Ct, Nw, Sp, Bu, X>(
    eos: Eo,
    mesh: Me,
    controller: Ct,
    newton: Nw,
    splitting: Sp,
    burn: Bu,
    extras: X,
    state: State,
    settings: EngineSettings,
) -> PartsResult<Eo, Me, Ct, Nw, Sp, Bu, X>
where
    Eo: Eos<Exact>,
    Me: Mesh<Exact>,
    Ct: Controller,
    Nw: Newton<DiagonalSolver>,
    Sp: Splitting,
    Bu: BurnCoupling<Exact>,
    X: Extras,
{
    Engine::new(
        Components {
            eos,
            opacity: Noop::default(),
            neutrino: Noop::default(),
            physics: IdentityPhysics,
            mesh,
            integrator: BackwardEuler,
            controller,
            limits: NoLimits,
            events: NoEvents,
            linear: DiagonalSolver,
            newton,
            splitting,
            burn,
            transport: NoTransport::new(Fidelity::Full),
        },
        extras,
        state,
        settings,
    )
}

fn noop_newton() -> NoopNewton {
    ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10)
}

fn structure_only() -> Stages {
    Stages::of(&[SplitOp::Structure])
}

/// Rejects the first `n` tries at `check_model` with factor `factor`.
struct RejectFirst {
    n: u32,
    factor: f64,
}

impl Extras for RejectFirst {
    fn check_model(&mut self, _: &StepView<'_>) -> HookAction {
        if self.n == 0 {
            return HookAction::Continue;
        }
        self.n -= 1;
        HookAction::Reject {
            dt_factor: self.factor,
        }
    }
}

// ------------------------------------------- failure, reuse and order tests

#[test]
fn a_remap_estimate_above_its_share_never_walks_the_step_to_the_minimum() {
    // The remap runs once before the tries, so its estimate is the same
    // for every try: three times its share. As a source of order 0 it does
    // not cut the step; the step is accepted at once and the excess is
    // recorded with its remedy.
    let mut e = parts(
        Noop::<EosOut>::default(),
        CopyMesh(3.0),
        KeepStep::new(0),
        noop_newton(),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        remap_shares(),
    );
    let out = e.step().unwrap();
    let StepOutcome::Accepted { dt, assessment, .. } = out else {
        panic!("unexpected {out:?}")
    };
    assert_eq!((dt, e.work().tries), (DT, 1));
    assert!((assessment.ratio_of(ErrorSource::Remap) - 3.0).abs() < 1e-12);
    let rec = e.confidence().excesses.as_slice();
    assert_eq!(rec.len(), 1);
    assert_eq!(
        (rec[0].model_number, rec[0].source, rec[0].remedy),
        (1, ErrorSource::Remap, Remedy::RecordAndContinue)
    );
}

#[test]
fn a_recoverable_solve_failure_is_retried_with_the_failure_step() {
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        FailingNewton::new(
            1,
            SolveError::NotConverged {
                iterations: 10,
                detail: None,
            },
        ),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    assert_eq!((e.work().tries, e.wasted_work().tries), (2, 1));
    // The rolled-back try is kept with its step and cause until the next
    // step is prepared.
    assert_eq!(
        e.step_rejections(),
        &[(
            DT,
            RetryCause::Solve(SolveError::NotConverged {
                iterations: 10,
                detail: None,
            })
        )]
    );
    let _ = accepted_dt(e.step().unwrap());
    assert!(e.step_rejections().is_empty(), "cleared by the next step");
}

#[test]
fn a_defect_in_the_solve_stops_the_run_without_a_retry() {
    let shape = SolveError::Linear(LinearError::Shape {
        expected: 4,
        got: 3,
    });
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        FailingNewton::new(1, shape.clone()),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    assert_eq!(e.step(), Err(EngineError::Solve(shape)));
    assert_eq!(e.work().tries, 1);
}

#[test]
fn solve_failures_beyond_max_tries_still_cut_the_step_until_it_converges() {
    // Seven failures, more than `max_tries` (5): each halves the step, the
    // eighth try converges and is accepted (`#2226`).
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        FailingNewton::new(
            7,
            SolveError::NotConverged {
                iterations: 10,
                detail: None,
            },
        ),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), DT / 128.0);
    assert_eq!(e.retries().solve, 7);
    assert_eq!(e.retries().total(), 7);
    assert_eq!((e.work().tries, e.wasted_work().tries), (8, 7));
}

#[test]
fn solve_failures_stop_only_at_the_minimum_step_with_the_last_cause() {
    // A solve that never converges: the step halves from DT = 3.15e7 s
    // until a try at or below `min_dt` = 1 s fails (MESA's retry test,
    // evolve.f90:2240): the 26th, at DT / 2^25 = 0.94 s.
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        FailingNewton::new(
            99,
            SolveError::Diverged {
                iteration: 3,
                detail: None,
            },
        ),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    match e.step() {
        Err(EngineError::TimeStepTooSmall {
            last_cause: Some(RetryCause::Solve(SolveError::Diverged { .. })),
            ..
        }) => {}
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(e.retries().solve, 26);
}

/// Failures of a solve that never converges, from a first step `dt0`
/// halved until a try at or below `min_dt` fails: the tries above it and
/// that one.
fn failures_to_minimum(dt0: f64, min_dt: f64) -> u64 {
    let (mut dt, mut n) = (dt0, 1);
    while dt > min_dt {
        dt *= 0.5;
        n += 1;
    }
    n
}

/// A never-converging solve from a step `dt0` with the rails' minimum
/// `min_dt`: the step of the try that failed last and the failures.
fn never_converging(dt0: f64, min_dt: f64) -> (f64, u64) {
    let mut state = initial_state();
    state.dt = dt0;
    let mut cfg = settings(SpeedPreset::Full, shares());
    cfg.rails.min_dt = min_dt;
    let mut e = try_parts_at(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        FailingNewton::new(
            u32::MAX,
            SolveError::Diverged {
                iteration: 3,
                detail: None,
            },
        ),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        state,
        cfg,
    )
    .expect("the test recipe builds");
    match e.step() {
        Err(EngineError::TimeStepTooSmall {
            dt,
            min_dt: m,
            last_cause: Some(RetryCause::Solve(SolveError::Diverged { .. })),
        }) => {
            assert_eq!(m.to_bits(), min_dt.to_bits());
            (dt, e.retries().solve)
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn a_failing_solve_stops_at_the_minimum_of_the_settings_not_at_one_second() {
    // A case's min_timestep_limit of 1e-3 s: the run goes on below 1 s and
    // stops at the first failed try at or below 1e-3 s.
    let (dt, failures) = never_converging(DT, 1e-3);
    assert!(dt <= 1e-3 && dt > 5e-4, "{dt:e}");
    assert_eq!(failures, failures_to_minimum(DT, 1e-3));
}

#[test]
fn failed_solves_from_1e6_s_to_1e_minus_20_s_end_after_88_halvings() {
    // Failed solves do not count towards max_tries (5), so only the
    // minimum ends them: 1e6 s halved 87 times is 6.5e-21 s.
    let (dt, failures) = never_converging(1e6, 1e-20);
    assert!(dt <= 1e-20 && dt > 5e-21, "{dt:e}");
    assert_eq!(failures, failures_to_minimum(1e6, 1e-20));
    assert_eq!(failures, 88);
}

#[test]
fn a_step_planned_below_the_minimum_stops_before_it_is_tried() {
    // MESA's test on the next step (evolve.f90:1845): the accepted
    // state's step is below the minimum.
    let mut state = initial_state();
    state.dt = 0.5;
    let mut e = try_parts_at(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        state,
        settings(SpeedPreset::Full, shares()),
    )
    .expect("the test recipe builds");
    match e.step() {
        Err(EngineError::TimeStepTooSmall {
            dt,
            last_cause: None,
            ..
        }) => assert_eq!(dt.to_bits(), 0.5_f64.to_bits()),
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(e.work().tries, 0);
}

#[test]
fn a_shadow_divergence_inside_newton_stops_the_run() {
    // Primary and oracle agree at the initial ln T = 16 and differ above
    // 16.5; the burn heats to 17 before the structure solve, whose first
    // evaluation finds the divergence. A shorter step cannot cure it.
    let mut e = parts(
        Shadow::new(EchoEos, CappedEcho(16.5), 1, 1e-6),
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        HeatBurn {
            heat: 1.0,
            ..HeatBurn::default()
        },
        NoExtras,
        shares(),
    );
    assert!(matches!(
        e.step(),
        Err(EngineError::Solve(SolveError::Micro(
            MicroError::ShadowDivergence { .. }
        )))
    ));
    assert_eq!(e.work().tries, 1);
}

#[test]
fn an_input_out_of_domain_in_newton_is_retried_and_counted() {
    // The burn heats by dt / DT: ln T = 17 at DT is out of the EOS domain
    // (above 16.6), 16.5 at DT/2 is inside.
    let mut e = parts(
        DomainEcho { max_ln_t: 16.6 },
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        HeatBurn {
            heat: 1.0,
            scaled: true,
            ..HeatBurn::default()
        },
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    let miss = e.out_of_domain();
    assert_eq!(miss.len(), 1);
    assert_eq!(
        (miss[0].provider, miss[0].zone, miss[0].count),
        ("domain-echo", 0, 1)
    );
}

#[test]
fn an_eos_failure_at_a_newton_iterate_is_retried_and_counted_as_evaluation() {
    // The burn heats by dt / DT: no EOS table covers ln T = 17 at DT
    // (above 16.6), 16.5 at DT/2 is covered.
    let mut e = parts(
        OracleEcho { max_ln_t: 16.6 },
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        HeatBurn {
            heat: 1.0,
            scaled: true,
            ..HeatBurn::default()
        },
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    let r = e.retries();
    assert_eq!((r.evaluation, r.solve, r.total()), (1, 0, 1));
    assert_eq!((e.work().tries, e.wasted_work().tries), (2, 1));
}

#[test]
fn an_eos_failure_at_every_try_stops_at_the_minimum_step_with_its_message() {
    // The burn heats by 1 whatever the step: every try fails its EOS
    // lookup, the step halves until a try at or below `min_dt` fails (the
    // 26th) and the run stops naming the provider's failure.
    let mut e = parts(
        OracleEcho { max_ln_t: 16.6 },
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        HeatBurn {
            heat: 1.0,
            ..HeatBurn::default()
        },
        NoExtras,
        shares(),
    );
    let err = e.step().unwrap_err();
    let text = err.to_string();
    match err {
        EngineError::TimeStepTooSmall {
            last_cause:
                Some(RetryCause::Solve(SolveError::Evaluation {
                    iteration: 1,
                    source: MicroError::Oracle { provider, .. },
                })),
            ..
        } => assert_eq!(provider, "oracle-echo"),
        other => panic!("unexpected {other:?}"),
    }
    assert!(text.contains("no table covers ln T = 17"), "{text}");
    assert_eq!(e.retries().evaluation, 26);
}

#[test]
fn an_eos_failure_at_the_accepted_start_state_stops_the_engine() {
    // No table covers the start state's ln T = 16: the engine cannot
    // evaluate the state it starts from, and no shorter step can cure it.
    let built = try_parts(
        OracleEcho { max_ln_t: 15.0 },
        FixedMesh,
        KeepStep::new(0),
        noop_newton(),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    match built {
        Err(EngineError::Micro(MicroError::Oracle { provider, .. })) => {
            assert_eq!(provider, "oracle-echo");
        }
        other => panic!("unexpected {:?}", other.err()),
    }
}

#[test]
fn a_held_factorization_is_reused_across_steps() {
    let newton = || ModularNewton::new(OneIteration, KeepFactor, FullStep, 10);
    let mut kept = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(0),
        newton(),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    for _ in 0..3 {
        assert_eq!(accepted_dt(kept.step().unwrap()), DT);
    }
    let w = kept.work();
    assert_eq!((w.residuals, w.jacobians, w.factorizations), (3, 1, 1));
}

#[test]
fn a_retry_starts_from_the_accepted_state_not_the_abandoned_trial() {
    // The burn heats the trial by 1 in every try. The first try is
    // rejected; a retry from the abandoned trial would end at 18.
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        KeepStep::new(1),
        noop_newton(),
        Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        HeatBurn {
            heat: 1.0,
            ..HeatBurn::default()
        },
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    assert_eq!(e.state().ln_t, vec![17.0; NZ]);
    assert_eq!(e.state().age, 0.5 * DT);
}

#[test]
fn a_hook_rejection_retries_before_the_controller_records_an_acceptance() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        Recording(Rc::clone(&seen)),
        noop_newton(),
        structure_only(),
        NoBurn::default(),
        RejectFirst { n: 1, factor: 0.25 },
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.25 * DT);
    assert_eq!(e.work().tries, 2);
    // The controller proposed acceptance of the first try too, but only
    // the step really taken is recorded.
    assert_eq!(*seen.borrow(), [0.25 * DT]);
}

#[test]
fn a_hook_factor_outside_zero_one_or_a_nan_step_stops_the_run() {
    for factor in [0.0, 1.0, 1.5, f64::NAN] {
        let mut e = parts(
            Noop::<EosOut>::default(),
            FixedMesh,
            KeepStep::new(0),
            noop_newton(),
            structure_only(),
            NoBurn::default(),
            RejectFirst { n: 1, factor },
            shares(),
        );
        assert!(matches!(
            e.step(),
            Err(EngineError::InvalidStep {
                from: "check_model",
                ..
            })
        ));
    }
    let mut e = parts(
        Noop::<EosOut>::default(),
        FixedMesh,
        NanController,
        noop_newton(),
        structure_only(),
        NoBurn::default(),
        NoExtras,
        shares(),
    );
    assert!(matches!(
        e.step(),
        Err(EngineError::InvalidStep {
            from: "nan-controller",
            ..
        })
    ));
}

/// Reports an event at half the step on the first call, then one just
/// below the end of the (shortened) step, as rounding of the retry step
/// can make a locator do.
#[derive(Debug, Default)]
struct EventNearEnd(u32);

impl Component for EventNearEnd {
    fn name(&self) -> &'static str {
        "event-near-end"
    }
}

impl EventLocator for EventNearEnd {
    fn locate(
        &mut self,
        _: &State,
        _: &State,
        _: f64,
        _: f64,
    ) -> Option<EventHit> {
        self.0 += 1;
        Some(EventHit {
            fraction: if self.0 == 1 { 0.5 } else { 1.0 - 1e-12 },
            name: "near-end",
        })
    }
}

#[test]
fn an_event_within_the_landing_tolerance_of_the_step_end_has_landed() {
    let mut e = run_engine(
        custom::<Exact, _, _, _, _, _, _>(
            Noop::<EosOut>::default(),
            BackwardEuler,
            EventNearEnd::default(),
            structure_only(),
            HeatBurn::default(),
            CheckingTransport::new(SplitModel::None),
            0,
        ),
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    assert_eq!(e.work().tries, 2);
}

// ------------------------------------------- second round, part 2 (#2220)

/// What a [`Probe`] integrator saw.
#[derive(Debug, Default)]
struct ProbeLog {
    accepts: u32,
    rejects: u32,
    /// `(past.len(), past[0].dt)` at every predictor call.
    predicted: Vec<(usize, f64)>,
}

/// Backward Euler that counts accepts and rejects, keeps the accept count
/// as its snapshot, and records predictor calls with history `depth`.
#[derive(Debug)]
struct Probe {
    depth: usize,
    log: Rc<RefCell<ProbeLog>>,
    /// When set, the predictor raises the first unknown of this zone by 1.
    nudge: Option<usize>,
}

impl Component for Probe {
    fn name(&self) -> &'static str {
        "probe"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }

    fn on_accept(&mut self, _: &State) {
        self.log.borrow_mut().accepts += 1;
    }

    fn on_reject(&mut self) {
        self.log.borrow_mut().rejects += 1;
    }

    fn snapshot(&self) -> Vec<f64> {
        vec![f64::from(self.log.borrow().accepts)]
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        match data {
            [a] => {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let a = *a as u32;
                self.log.borrow_mut().accepts = a;
                Ok(())
            }
            _ => Err("one value expected".to_owned()),
        }
    }
}

impl Integrator for Probe {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BackwardEuler.weights(layout, x, w);
    }

    fn estimate(&self, h: &[Vec<f64>], w: &[f64], dt: f64) -> EstimatorTerm {
        BackwardEuler.estimate(h, w, dt)
    }

    fn predictor_depth(&self) -> usize {
        self.depth
    }

    fn predict(&self, past: &[PastStep], _: f64, x: &mut [f64]) {
        self.log
            .borrow_mut()
            .predicted
            .push((past.len(), past[0].dt));
        if let Some(k) = self.nudge {
            x[k * (x.len() / NZ)] += 1.0;
        }
    }
}

/// A split transport that writes a mixing coefficient per face, or one
/// entry too few when `short`.
#[derive(Debug, Default)]
struct MixingTransport {
    nz: usize,
    short: bool,
}

impl Component for MixingTransport {
    fn name(&self) -> &'static str {
        "mixing-transport"
    }
}

impl<P: MathPolicy> RowContributor<P> for MixingTransport {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for MixingTransport {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        _: &Derived,
        _: &StepProducts,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.nz = state.n_zones();
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }

    fn write_products(&self, out: &mut StepProducts) {
        let n = if self.short { self.nz - 1 } else { self.nz };
        out.d_mix.resize(n, 1e3);
        out.mix_type.resize(n, MixingType::Convection);
        out.boundaries.push(ConvectiveBoundary {
            m: 1e33,
            kind: BoundaryKind::Top,
        });
    }
}

/// The copy mesh, carrying the predictor's history unchanged.
#[derive(Debug)]
struct CarryingMesh(CopyMesh);

impl Component for CarryingMesh {
    fn name(&self) -> &'static str {
        "carrying-mesh"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Remap]
    }
}

impl<P: MathPolicy> RowContributor<P> for CarryingMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for CarryingMesh {
    fn plan(
        &mut self,
        s: &State,
        b: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        Mesh::<P>::plan(&mut self.0, s, b)
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        Mesh::<P>::remap(&mut self.0, plan, from, to, work)
    }

    fn estimate(&self) -> EstimatorTerm {
        Mesh::<P>::estimate(&self.0)
    }

    fn remap_vector(
        &self,
        _: &MeshPlan,
        _: &Layout,
        from: &[f64],
    ) -> Result<Option<Vec<f64>>, EngineError> {
        Ok(Some(from.to_vec()))
    }
}

/// A recipe with the integrator, mesh, transport and splitting chosen.
#[allow(clippy::type_complexity)]
struct Lab<In, Me, Tr, Sp, Nw = NoopNewton, Ph = IdentityPhysics, Bu = NoBurn>(
    PhantomData<(In, Me, Tr, Sp, Nw, Ph, Bu)>,
);

impl<In, Me, Tr, Sp, Nw, Ph, Bu> Recipe<Exact>
    for Lab<In, Me, Tr, Sp, Nw, Ph, Bu>
where
    In: Integrator,
    Me: Mesh<Exact>,
    Tr: Transport<Exact>,
    Sp: Splitting,
    Nw: Newton<DiagonalSolver>,
    Ph: Physics<Exact>,
    Bu: BurnCoupling<Exact>,
{
    const NAME: &'static str = "lab";
    type Eos = Noop<EosOut>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = Ph;
    type Mesh = Me;
    type Integrator = In;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = Nw;
    type Splitting = Sp;
    type Burn = Bu;
    type Transport = Tr;
}

#[allow(clippy::too_many_arguments)]
fn lab<In, Me, Tr, Sp, X>(
    integrator: In,
    mesh: Me,
    transport: Tr,
    splitting: Sp,
    rejections: u32,
    extras: X,
    shares: Vec<(ErrorSource, f64)>,
) -> Engine<Exact, Lab<In, Me, Tr, Sp>, X>
where
    In: Integrator,
    Me: Mesh<Exact>,
    Tr: Transport<Exact>,
    Sp: Splitting,
    X: Extras,
{
    lab_with(
        noop_newton(),
        integrator,
        mesh,
        transport,
        splitting,
        rejections,
        extras,
        shares,
    )
}

#[allow(clippy::too_many_arguments)]
fn lab_with<In, Me, Tr, Sp, Nw, X>(
    newton: Nw,
    integrator: In,
    mesh: Me,
    transport: Tr,
    splitting: Sp,
    rejections: u32,
    extras: X,
    shares: Vec<(ErrorSource, f64)>,
) -> Engine<Exact, Lab<In, Me, Tr, Sp, Nw>, X>
where
    In: Integrator,
    Me: Mesh<Exact>,
    Tr: Transport<Exact>,
    Sp: Splitting,
    Nw: Newton<DiagonalSolver>,
    X: Extras,
{
    Engine::new(
        Components {
            eos: Noop::default(),
            opacity: Noop::default(),
            neutrino: Noop::default(),
            physics: IdentityPhysics,
            mesh,
            integrator,
            controller: KeepStep::new(rejections),
            limits: NoLimits,
            events: NoEvents,
            linear: DiagonalSolver,
            newton,
            splitting,
            burn: NoBurn::default(),
            transport,
        },
        extras,
        initial_state(),
        settings(SpeedPreset::Full, shares),
    )
    .expect("the lab recipe builds")
}

fn probe(depth: usize) -> (Probe, Rc<RefCell<ProbeLog>>) {
    let log = Rc::new(RefCell::new(ProbeLog::default()));
    (
        Probe {
            depth,
            log: Rc::clone(&log),
            nudge: None,
        },
        log,
    )
}

#[test]
fn components_hear_of_accepts_and_rejects_and_a_snapshot_restores_them() {
    let (integrator, log) = probe(0);
    let mut e = lab(
        integrator,
        FixedMesh,
        NoTransport::new(Fidelity::Full),
        structure_only(),
        1,
        NoExtras,
        shares(),
    );
    assert_eq!(accepted_dt(e.step().unwrap()), 0.5 * DT);
    assert_eq!((log.borrow().accepts, log.borrow().rejects), (1, 1));
    let snap = e.snapshot();
    assert_eq!(snap.components[2], ("probe", vec![1.0]));
    e.step().unwrap();
    e.step().unwrap();
    assert_eq!(log.borrow().accepts, 3);
    e.restore(&snap).unwrap();
    assert_eq!(log.borrow().accepts, 1);
    assert_eq!(e.state(), &snap.state);
    // A snapshot of another recipe is refused.
    let mut other = snap.clone();
    other.components[2].0 = "other";
    assert!(e.restore(&other).is_err());
}

#[test]
fn a_driver_stepping_by_parts_matches_step_and_may_roll_back_an_accepted_try() {
    let mut whole = engine::<Exact, _>(0, NoExtras);
    whole.step().unwrap();
    // The same step through the parts.
    let mut parts_e = engine::<Exact, _>(0, NoExtras);
    let Prepared::Ready(mut plan) = parts_e.prepare_step().unwrap() else {
        panic!("terminated")
    };
    let TryResult::Finished(terms) = parts_e.try_step(&mut plan).unwrap()
    else {
        panic!("retry")
    };
    let TryVerdict::Accept(a) = parts_e.assess_try(&mut plan, &terms).unwrap()
    else {
        panic!("rejected")
    };
    parts_e.commit(plan, a).unwrap();
    assert_eq!(parts_e.state(), whole.state());
    assert_eq!(parts_e.work(), whole.work());
    // A driver that rolls back a try the engine accepted: the accepted
    // state is untouched and the retry takes the driver's step.
    let mut driven = engine::<Exact, _>(0, NoExtras);
    let Prepared::Ready(mut plan) = driven.prepare_step().unwrap() else {
        panic!("terminated")
    };
    let TryResult::Finished(terms) = driven.try_step(&mut plan).unwrap() else {
        panic!("retry")
    };
    assert!(matches!(
        driven.assess_try(&mut plan, &terms).unwrap(),
        TryVerdict::Accept(_)
    ));
    let cause = RetryCause::Hook {
        hook: "driver",
        dt_factor: 0.25,
    };
    driven.roll_back(&mut plan, 0.25 * DT, cause).unwrap();
    assert_eq!(driven.state().age, 0.0);
    assert_eq!((plan.dt(), plan.tries()), (0.25 * DT, 1));
    assert_eq!(driven.wasted_work().tries, 1);
    let TryResult::Finished(terms) = driven.try_step(&mut plan).unwrap() else {
        panic!("retry")
    };
    let TryVerdict::Accept(a) = driven.assess_try(&mut plan, &terms).unwrap()
    else {
        panic!("rejected")
    };
    driven.commit(plan, a).unwrap();
    assert_eq!(driven.state().age, 0.25 * DT);
}

#[test]
fn mixing_products_reach_hooks_and_the_driver_and_a_short_list_is_refused() {
    struct SeeProducts(Rc<RefCell<Vec<usize>>>);
    impl Extras for SeeProducts {
        fn check_model(&mut self, view: &StepView<'_>) -> HookAction {
            self.0.borrow_mut().push(view.products.d_mix.len());
            HookAction::Continue
        }
    }
    let seen = Rc::new(RefCell::new(Vec::new()));
    let stages = || Stages::of(&[SplitOp::Transport, SplitOp::Structure]);
    let mut e = lab(
        BackwardEuler,
        FixedMesh,
        MixingTransport::default(),
        stages(),
        0,
        SeeProducts(Rc::clone(&seen)),
        shares(),
    );
    e.step().unwrap();
    assert_eq!(*seen.borrow(), vec![NZ]);
    let p = e.products();
    assert_eq!((p.d_mix.len(), p.mix_type[0]), (NZ, MixingType::Convection));
    assert_eq!(p.boundaries.len(), 1);
    assert_eq!(p.eps_split_burn, Vec::<f64>::new());
    let mut short = lab(
        BackwardEuler,
        FixedMesh,
        MixingTransport {
            short: true,
            ..MixingTransport::default()
        },
        stages(),
        0,
        NoExtras,
        shares(),
    );
    assert!(matches!(
        short.step(),
        Err(EngineError::Component {
            component: "products",
            ..
        })
    ));
}

#[test]
fn an_external_mass_rate_drives_the_stage_and_needs_a_mass_change_stage() {
    let rate = MassRate {
        mdot: 1e20,
        accreted_x: vec![1.0],
        accreted_j: 0.0,
    };
    let mut without = engine::<Exact, _>(0, NoExtras);
    assert!(without.set_mass_rate(Some(rate.clone())).is_err());
    let mut e = lab(
        BackwardEuler,
        FixedMesh,
        NoTransport::new(Fidelity::Full),
        Stages::of(&[SplitOp::MassChange, SplitOp::Structure]),
        0,
        NoExtras,
        shares(),
    );
    let m0: f64 = e.state().dm.iter().sum();
    e.set_mass_rate(Some(rate)).unwrap();
    e.step().unwrap();
    let m1: f64 = e.state().dm.iter().sum();
    assert!((m1 - (m0 + 1e20 * DT)).abs() <= 4.0 * f64::EPSILON * m1);
    let bad = MassRate {
        mdot: 1.0,
        accreted_x: vec![0.5],
        accreted_j: 0.0,
    };
    assert!(e.set_mass_rate(Some(bad)).is_err());
}

#[test]
fn a_predictor_sees_the_last_accepted_states_and_loses_them_on_a_remesh() {
    // Depth 2 on a fixed mesh: no history at step 1, then 1, then 2.
    let (integrator, log) = probe(2);
    let mut e = lab(
        integrator,
        FixedMesh,
        NoTransport::new(Fidelity::Full),
        structure_only(),
        0,
        NoExtras,
        shares(),
    );
    for _ in 0..4 {
        e.step().unwrap();
    }
    assert_eq!(log.borrow().predicted, vec![(1, DT), (2, DT), (2, DT)]);
    // A remesh that cannot carry the history drops it before every step.
    let (integrator, log) = probe(2);
    let mut dropped = lab(
        integrator,
        CopyMesh(0.0),
        NoTransport::new(Fidelity::Full),
        structure_only(),
        0,
        NoExtras,
        remap_shares(),
    );
    for _ in 0..3 {
        dropped.step().unwrap();
    }
    assert_eq!(log.borrow().predicted, Vec::new());
    // One that carries it keeps it.
    let (integrator, log) = probe(2);
    let mut carried = lab(
        integrator,
        CarryingMesh(CopyMesh(0.0)),
        NoTransport::new(Fidelity::Full),
        structure_only(),
        0,
        NoExtras,
        remap_shares(),
    );
    for _ in 0..3 {
        carried.step().unwrap();
    }
    assert_eq!(log.borrow().predicted, vec![(1, DT), (2, DT)]);
}

/// Converges at the second iteration and records every iteration.
#[derive(Debug)]
struct TwoIterations(Rc<RefCell<Vec<IterationRecord>>>);

impl Termination for TwoIterations {
    fn check(&mut self, record: &IterationRecord, _: f64) -> NewtonVerdict {
        self.0.borrow_mut().push(*record);
        if record.iteration >= 2 {
            NewtonVerdict::Converged
        } else {
            NewtonVerdict::Continue
        }
    }

    fn remaining_error(&self) -> f64 {
        0.0
    }
}

/// Refreshes every iteration and re-evaluates only zone 0 after the first.
#[derive(Debug)]
struct DirtyZoneZero;

impl ReusePolicy for DirtyZoneZero {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        true
    }

    fn zones(&mut self, _: Option<&IterationRecord>, _: usize) -> ZoneSet {
        ZoneSet::Range(0..1)
    }
}

#[test]
fn a_dirty_zone_policy_evaluates_fewer_zones_and_records_the_largest_correction(
) {
    // The predictor moves zone 3 by 1 from the second step on, so the
    // first Newton correction of that step is largest in zone 3.
    fn run<U: ReusePolicy + std::fmt::Debug>(
        reuse: U,
    ) -> (CostCounters, Vec<IterationRecord>) {
        let records = Rc::new(RefCell::new(Vec::new()));
        let newton = ModularNewton::new(
            TwoIterations(Rc::clone(&records)),
            reuse,
            FullStep,
            10,
        );
        let (mut integrator, _) = probe(1);
        integrator.nudge = Some(3);
        let mut e = lab_with(
            newton,
            integrator,
            FixedMesh,
            NoTransport::new(Fidelity::Full),
            structure_only(),
            0,
            NoExtras,
            shares(),
        );
        e.step().unwrap();
        e.step().unwrap();
        let r = records.borrow().clone();
        (*e.work(), r)
    }
    let (full, records) = run(AlwaysRefresh);
    let (dirty, dirty_records) = run(DirtyZoneZero);
    // Each second iteration refreshes zones 0 and 1 (zone 0 and its
    // stencil) instead of all NZ, for three providers, in two steps.
    assert_eq!(
        full.provider_zones - dirty.provider_zones,
        2 * 3 * (NZ as u64 - 2)
    );
    assert_eq!(records.len(), 4);
    assert_eq!(records[0].max_correction, 0.0);
    assert_eq!(records[2].max_zone, 3);
    assert!(records[2].max_correction > 0.0);
    assert_eq!(records[2], dirty_records[2]);
}

#[test]
fn a_held_factorization_is_dropped_by_every_remesh_also_at_an_equal_zone_count()
{
    // A remesh that keeps the count still moves zones (a split and a merge
    // shift the zones between them by one index), so the factorization is
    // refreshed after each one; this mesh remeshes before every step.
    let newton = ModularNewton::new(OneIteration, KeepFactor, FullStep, 10);
    let mut e = parts(
        Noop::<EosOut>::default(),
        CopyMesh(0.0),
        KeepStep::new(0),
        newton,
        structure_only(),
        NoBurn::default(),
        NoExtras,
        remap_shares(),
    );
    for _ in 0..3 {
        assert_eq!(accepted_dt(e.step().unwrap()), DT);
    }
    assert_eq!(e.work().factorizations, 3);
}

// ------------------------------------------------ third round (#2220)

/// A star of `nz` cells, surface first, with cell masses growing inward
/// by 10% per cell from `1e25` g, a hydrogen fraction falling inward from
/// 0.7 to 0.3 (a gradient across the outer region), `j_rot` and two
/// component fields.
fn layered_star(nz: usize) -> State {
    let mut x = SpeciesMajor::zeros(2, nz);
    for k in 0..nz {
        #[allow(clippy::cast_precision_loss)]
        let h = 0.7 - 0.4 * (k as f64) / ((nz - 1) as f64);
        x.set(0, k, h);
        x.set(1, k, 1.0 - h);
    }
    #[allow(clippy::cast_precision_loss)]
    let ramp = |a: f64, b: f64| -> Vec<f64> {
        (0..nz).map(|k| a + b * k as f64).collect()
    };
    let st = State {
        dm: (0..nz)
            .scan(1e25 / 1.1, |m, _| {
                *m *= 1.1;
                Some(*m)
            })
            .collect(),
        ln_rho: ramp(-10.0, 0.05),
        ln_t: ramp(9.0, 0.03),
        ln_r: ramp(25.0, -0.01),
        lum: vec![3.8e33; nz],
        j_rot: Some(ramp(1e17, -1e14)),
        x,
        fields: vec![
            ZoneField {
                name: "tracer",
                owner: "test",
                policy: RemapPolicy::Conserved,
                values: ramp(1.0, 0.5),
            },
            ZoneField {
                name: "lagged_speed",
                owner: "test",
                policy: RemapPolicy::Lagged,
                values: ramp(1e5, 1e3),
            },
        ],
        dt: DT,
        ..State::default()
    };
    st.validate().unwrap();
    st
}

/// Mass, hydrogen mass, angular momentum and tracer content.
fn contents(st: &State) -> [f64; 4] {
    let n = st.n_zones();
    let jr = st.j_rot.as_ref().unwrap();
    let tr = &st.fields[0].values;
    [
        st.dm.iter().sum(),
        (0..n).map(|k| st.x.get(0, k) * st.dm[k]).sum(),
        (0..n).map(|k| jr[k] * st.dm[k]).sum(),
        (0..n).map(|k| tr[k] * st.dm[k]).sum(),
    ]
}

fn within_round_off(got: f64, want: f64, scale: f64) -> bool {
    (got - want).abs() <= 64.0 * f64::EPSILON * scale.abs()
}

#[test]
fn a_wind_removing_fifty_outer_cells_conserves_everything_to_round_off() {
    let nz = 200;
    let mut star = layered_star(nz);
    let before = contents(&star);
    let old = star.clone();
    // The loss equals the 50 outer cells, so the material removed is
    // exactly theirs.
    let loss: f64 = star.dm[..50].iter().sum();
    let removed = [
        loss,
        (0..50).map(|k| old.x.get(0, k) * old.dm[k]).sum::<f64>(),
        (0..50)
            .map(|k| old.j_rot.as_ref().unwrap()[k] * old.dm[k])
            .sum::<f64>(),
        (0..50)
            .map(|k| old.fields[0].values[k] * old.dm[k])
            .sum::<f64>(),
    ];
    let rate = MassRate {
        mdot: 0.0,
        accreted_x: vec![1.0, 0.0],
        accreted_j: 0.0,
    };
    redistribute_mass(&mut star, -loss, &rate).unwrap();
    star.validate().unwrap();
    assert_eq!(star.n_zones(), nz);
    let after = contents(&star);
    for i in 0..4 {
        assert!(
            within_round_off(after[i], before[i] - removed[i], before[i]),
            "content {i}: {} vs {}",
            after[i],
            before[i] - removed[i]
        );
    }
    // The gradient survives: hydrogen still falls monotonically inward,
    // within the old range, and the interior below the region is
    // untouched bit for bit.
    let h: Vec<f64> = (0..nz).map(|k| star.x.get(0, k)).collect();
    // (Cells inside one old cell take the same average up to rounding.)
    let ulps = |v: f64| 4.0 * f64::EPSILON * v;
    for (k, w) in h.windows(2).enumerate() {
        assert!(w[0] >= w[1] - ulps(w[1]), "zone {k}: {} < {}", w[0], w[1]);
    }
    assert!(h
        .iter()
        .all(|v| (0.3 - ulps(0.3)..=0.7 + ulps(0.7)).contains(v)));
    let kb = (0..nz)
        .rev()
        .find(|&k| star.dm[k].to_bits() != old.dm[k].to_bits())
        .unwrap()
        + 1;
    assert!(kb > 50 && kb < nz, "region of {kb} cells");
    for k in kb..nz {
        assert_eq!(star.dm[k].to_bits(), old.dm[k].to_bits());
        assert_eq!(star.x.get(0, k).to_bits(), old.x.get(0, k).to_bits());
        assert_eq!(star.ln_t[k].to_bits(), old.ln_t[k].to_bits());
    }
    // Lagged values are taken, never blended.
    assert!(star.fields[1]
        .values
        .iter()
        .all(|v| old.fields[1].values.contains(v)));
}

#[test]
fn accretion_of_a_thousand_outer_cells_mixes_in_the_accreted_material() {
    let nz = 200;
    let mut star = layered_star(nz);
    let before = contents(&star);
    let old = star.clone();
    let gain = 1000.0 * star.dm[0];
    let rate = MassRate {
        mdot: 0.0,
        accreted_x: vec![0.1, 0.9],
        accreted_j: 3e17,
    };
    let term = redistribute_mass(&mut star, gain, &rate).unwrap();
    star.validate().unwrap();
    let after = contents(&star);
    let tracer_outer = old.fields[0].values[0];
    let want = [
        before[0] + gain,
        before[1] + 0.1 * gain,
        before[2] + 3e17 * gain,
        before[3] + tracer_outer * gain,
    ];
    for i in 0..4 {
        assert!(within_round_off(after[i], want[i], want[i]), "content {i}");
    }
    // The surface is now accreted material; fractions stay in range.
    assert!((star.x.get(0, 0) - 0.1).abs() < 1e-12);
    assert!((0..nz).all(|k| {
        let h = star.x.get(0, k);
        let slack = 4.0 * f64::EPSILON;
        (0.1 - slack..=0.7 + slack).contains(&h)
            && (h + star.x.get(1, k) - 1.0).abs() < 1e-14
    }));
    assert_eq!(term.source, ErrorSource::Remap);
    assert!(term.value.is_finite() && term.value >= 0.0);
}

#[test]
fn a_loss_of_the_whole_star_or_a_non_finite_change_is_refused() {
    let mut star = layered_star(20);
    let total: f64 = star.dm.iter().sum();
    let rate = MassRate {
        mdot: 0.0,
        accreted_x: vec![1.0, 0.0],
        accreted_j: 0.0,
    };
    let old = star.clone();
    assert!(redistribute_mass(&mut star, -total, &rate).is_err());
    assert!(redistribute_mass(&mut star, f64::NAN, &rate).is_err());
    assert_eq!(star, old);
    // Almost all of it is fine: the whole star becomes the region.
    redistribute_mass(&mut star, -0.9 * total, &rate).unwrap();
    let left: f64 = star.dm.iter().sum();
    assert!(within_round_off(left, 0.1 * total, total));
}

/// A split burn that releases `q * (k + 1)` erg/g in cell `k` and records
/// it as split-burn energy, leaving the state unchanged.
#[derive(Debug, Default)]
struct EnergyBurn {
    q: f64,
    nz: usize,
}

impl Component for EnergyBurn {
    fn name(&self) -> &'static str {
        "energy-burn"
    }
}

impl<P: MathPolicy> RowContributor<P> for EnergyBurn {
    type Scratch = ();
}

impl<P: MathPolicy> BurnCoupling<P> for EnergyBurn {
    fn prepare(&mut self, _: &State, _: &Derived) -> Result<(), EngineError> {
        Ok(())
    }

    fn regimes(&self) -> &[BurnRegime] {
        &[]
    }

    fn split_step(
        &mut self,
        state: &mut State,
        _: &StepProducts,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.nz = state.n_zones();
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Burn)
    }

    fn write_products(&self, out: &mut StepProducts) {
        #[allow(clippy::cast_precision_loss)]
        out.eps_split_burn
            .extend((0..self.nz).map(|k| self.q * (k + 1) as f64));
    }
}

/// Identity rows, except that the `ln_t` slot holds a specific energy
/// (erg/g) that rises by the split-burn energy of the try:
/// `F = x - (x_start + eps_split_burn)`. Records the length of the
/// products it saw in `prepare_structure`.
#[derive(Debug, Default)]
struct HeatedPhysics {
    seen: Rc<RefCell<Vec<usize>>>,
}

impl Component for HeatedPhysics {
    fn name(&self) -> &'static str {
        "heated-physics"
    }
}

impl<P: MathPolicy> RowContributor<P> for HeatedPhysics {
    type Scratch = ();

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn prepare_structure(
        &mut self,
        _: &State,
        _: &State,
        products: &StepProducts,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.seen.borrow_mut().push(products.eps_split_burn.len());
        Ok(())
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        (): &mut (),
        _: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let (nv, nb) = (ctx.layout.n_vars(), ctx.layout.block_size());
        let it = ctx
            .layout
            .classes()
            .iter()
            .position(|c| *c == VarClass::Structure(StructVar::LnT))
            .unwrap();
        for k in ctx.zones.clone() {
            for i in 0..nv {
                let r = k * nb + i;
                let heat = if i == it {
                    ctx.products.eps_split_burn.get(k).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                f[r] += x[r] - (ctx.history[0][r] + heat);
            }
        }
        Ok(())
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _: &[f64],
        jac: &mut BlockTridiagonal,
        (): &mut (),
        _: &mut CostCounters,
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

impl<P: MathPolicy> Physics<P> for HeatedPhysics {
    fn prepare(
        &mut self,
        _: &State,
        _: &Derived,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }
}

type HeatedComponents = Components<
    Exact,
    Lab<
        BackwardEuler,
        FixedMesh,
        NoTransport,
        Stages,
        NoopNewton,
        HeatedPhysics,
        EnergyBurn,
    >,
>;

#[test]
fn split_burn_energy_reaches_the_structure_equations_and_total_energy_is_kept()
{
    let seen = Rc::new(RefCell::new(Vec::new()));
    let q = 1e12;
    let c: HeatedComponents = Components {
        eos: Noop::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: HeatedPhysics {
            seen: Rc::clone(&seen),
        },
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: KeepStep::new(0),
        limits: NoLimits,
        events: NoEvents,
        linear: DiagonalSolver,
        newton: noop_newton(),
        splitting: Stages::of(&[SplitOp::Burn, SplitOp::Structure]),
        burn: EnergyBurn { q, nz: 0 },
        transport: NoTransport::new(Fidelity::Full),
    };
    let mut e = run_engine(c, shares());
    let energy = |st: &State| -> f64 {
        st.dm.iter().zip(&st.ln_t).map(|(m, u)| m * u).sum()
    };
    let e0 = energy(e.state());
    e.step().unwrap();
    e.step().unwrap();
    let released: f64 = e
        .state()
        .dm
        .iter()
        .enumerate()
        .map(|(k, m)| {
            #[allow(clippy::cast_precision_loss)]
            let eps = q * (k + 1) as f64;
            m * eps
        })
        .sum::<f64>()
        * 2.0;
    let e2 = energy(e.state());
    assert!(
        within_round_off(e2 - e0, released, e2),
        "{} vs {released}",
        e2 - e0
    );
    // The structure saw the burn's products of the same try, never an
    // earlier try's: one entry per zone in each of the two steps.
    assert_eq!(*seen.borrow(), vec![NZ, NZ]);
    assert_eq!(e.products().eps_split_burn.len(), NZ);
}

/// Splits the outer cell in two when the model number is in `grow`, and
/// carries the predictor history by repeating the outer zone's block.
#[derive(Debug)]
struct GrowMesh {
    grow: std::ops::Range<u64>,
}

impl Component for GrowMesh {
    fn name(&self) -> &'static str {
        "grow-mesh"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Remap]
    }
}

impl<P: MathPolicy> RowContributor<P> for GrowMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for GrowMesh {
    fn plan(
        &mut self,
        s: &State,
        _: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        if !self.grow.contains(&s.model_number) {
            return Ok(None);
        }
        let mut dm = vec![0.5 * s.dm[0], 0.5 * s.dm[0]];
        dm.extend_from_slice(&s.dm[1..]);
        Ok(Some(MeshPlan { dm }))
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        _: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        let dup = |v: &[f64]| {
            let mut out = vec![v[0]];
            out.extend_from_slice(v);
            out
        };
        let n = from.n_zones() + 1;
        let mut x = SpeciesMajor::zeros(from.x.n_species(), n);
        for s in 0..from.x.n_species() {
            x.species_mut(s).copy_from_slice(&dup(from.x.species(s)));
        }
        *to = State {
            dm: plan.dm.clone(),
            ln_rho: dup(&from.ln_rho),
            ln_t: dup(&from.ln_t),
            ln_r: dup(&from.ln_r),
            lum: dup(&from.lum),
            x,
            ..from.clone()
        };
        Ok(EstimatorTerm::zero(ErrorSource::Remap))
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }

    fn remap_vector(
        &self,
        _: &MeshPlan,
        layout: &Layout,
        from: &[f64],
    ) -> Result<Option<Vec<f64>>, EngineError> {
        let nb = layout.block_size();
        let mut out = from[..nb].to_vec();
        out.extend_from_slice(from);
        Ok(Some(out))
    }
}

/// Backward Euler with a depth-2 predictor that records, per call, the
/// history length, the steps and the bits of every history entry, and
/// keeps its call count as its snapshot.
#[derive(Debug, Default)]
struct Recorder {
    calls: u32,
    log: Rc<RefCell<Vec<Vec<u64>>>>,
    /// Accepts only a count of zero on restore (to poison an engine).
    fussy: bool,
}

impl Component for Recorder {
    fn name(&self) -> &'static str {
        "recorder"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }

    fn on_accept(&mut self, _: &State) {
        self.calls += 1;
    }

    fn snapshot(&self) -> Vec<f64> {
        vec![f64::from(self.calls)]
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        match data {
            [c] if c.fract() == 0.0
                && *c >= 0.0
                && (!self.fussy || *c == 0.0) =>
            {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let c = *c as u32;
                self.calls = c;
                Ok(())
            }
            _ => Err("one count expected".to_owned()),
        }
    }
}

impl Integrator for Recorder {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BackwardEuler.weights(layout, x, w);
    }

    fn estimate(&self, h: &[Vec<f64>], w: &[f64], dt: f64) -> EstimatorTerm {
        BackwardEuler.estimate(h, w, dt)
    }

    fn predictor_depth(&self) -> usize {
        2
    }

    fn predict(&self, past: &[PastStep], dt: f64, _: &mut [f64]) {
        let mut entry =
            vec![past.len() as u64, dt.to_bits(), u64::from(self.calls)];
        for p in past {
            entry.push(p.dt.to_bits());
            entry.extend(p.x.iter().map(|v| v.to_bits()));
        }
        self.log.borrow_mut().push(entry);
    }
}

type RestartEngine =
    Engine<Exact, Lab<Recorder, GrowMesh, NoTransport, Stages>, NoExtras>;

/// An engine whose mesh grows by one cell at models 4, 5 and 6.
fn restart_engine() -> (RestartEngine, Rc<RefCell<Vec<Vec<u64>>>>) {
    let log = Rc::new(RefCell::new(Vec::new()));
    let e = lab(
        Recorder {
            calls: 0,
            log: Rc::clone(&log),
            fussy: false,
        },
        GrowMesh { grow: 4..7 },
        NoTransport::new(Fidelity::Full),
        Stages::of(&[SplitOp::Structure]),
        0,
        NoExtras,
        remap_shares(),
    );
    (e, log)
}

/// Per step: the state's bits, the next step and the work done in it.
fn record_steps<R: Recipe<Exact>>(
    e: &mut Engine<Exact, R, NoExtras>,
    n: usize,
) -> Vec<(State, u64, CostCounters)> {
    (0..n)
        .map(|_| {
            let before = *e.work();
            e.step().unwrap();
            (
                e.state().clone(),
                e.state().dt.to_bits(),
                e.work().since(&before),
            )
        })
        .collect()
}

#[test]
fn a_restart_from_a_snapshot_continues_bit_for_bit_with_a_predictor() {
    const N: usize = 4;
    let (mut whole, whole_log) = restart_engine();
    let reference = record_steps(&mut whole, 2 * N);
    // N steps, then a snapshot restored into a fresh engine.
    let (mut first, _) = restart_engine();
    record_steps(&mut first, N);
    let snap = first.snapshot();
    assert_eq!(snap.past.len(), 2);
    let (mut fresh, fresh_log) = restart_engine();
    fresh.restore(&snap).unwrap();
    let resumed = record_steps(&mut fresh, N);
    assert_eq!(resumed, reference[N..]);
    assert_eq!(*fresh_log.borrow(), whole_log.borrow()[N - 1..]);
    // Into an engine that has moved on by three cells and three steps.
    let (mut moved, moved_log) = restart_engine();
    record_steps(&mut moved, N + 3);
    assert_eq!(moved.state().n_zones(), NZ + 3);
    moved_log.borrow_mut().clear();
    moved.restore(&snap).unwrap();
    assert_eq!(moved.state().n_zones(), NZ);
    let again = record_steps(&mut moved, N);
    assert_eq!(again, reference[N..]);
    assert_eq!(*moved_log.borrow(), whole_log.borrow()[N - 1..]);
}

#[test]
fn a_refused_restore_leaves_the_engine_as_it_was() {
    let (mut e, _) = restart_engine();
    record_steps(&mut e, 2);
    let (mut twin, _) = restart_engine();
    record_steps(&mut twin, 2);
    let mut bad = e.snapshot();
    bad.state.age = 123.0;
    // The recorder (third) accepts its data; the controller (fourth)
    // keeps nothing and refuses data, after the recorder was restored.
    bad.components[2].1 = vec![99.0];
    bad.components[3].1 = vec![1.0];
    assert!(e.restore(&bad).is_err());
    assert_eq!(e.snapshot(), twin.snapshot());
    assert_eq!(record_steps(&mut e, 3), record_steps(&mut twin, 3));
}

type ReuseNewton =
    ModularNewton<DiagonalSolver, OneIteration, KeepFactor, FullStep>;
type ReuseEngine = Engine<
    Exact,
    Lab<Recorder, FixedMesh, NoTransport, Stages, ReuseNewton>,
    NoExtras,
>;

/// A recipe whose Newton solver keeps one factorization across steps.
fn reuse_engine() -> ReuseEngine {
    lab_with(
        ModularNewton::new(OneIteration, KeepFactor, FullStep, 10),
        Recorder::default(),
        FixedMesh,
        NoTransport::new(Fidelity::Full),
        Stages::of(&[SplitOp::Structure]),
        0,
        NoExtras,
        shares(),
    )
}

#[test]
fn a_photo_drops_a_reused_factorization_so_a_restart_continues_bit_for_bit() {
    const N: usize = 3;
    // Uninterrupted, with a photo after N steps.
    let mut whole = reuse_engine();
    let mut reference = record_steps(&mut whole, N);
    let snap = whole.snapshot();
    reference.extend(record_steps(&mut whole, N));
    // Restarted from that photo in a fresh engine.
    let mut fresh = reuse_engine();
    fresh.restore(&snap).unwrap();
    assert_eq!(record_steps(&mut fresh, N), reference[N..]);
    // The photo cost one factorization at the next step, then the factor is
    // reused again; without a photo it is reused throughout (the cadence
    // is part of the trajectory).
    let factors = |r: &[(State, u64, CostCounters)]| -> Vec<u64> {
        r.iter().map(|s| s.2.factorizations).collect()
    };
    assert_eq!(factors(&reference), [1, 0, 0, 1, 0, 0]);
    let mut plain = reuse_engine();
    assert_eq!(
        factors(&record_steps(&mut plain, 2 * N)),
        [1, 0, 0, 0, 0, 0]
    );
    // A refused restore has no side effect: the held factor survives it.
    let mut bad = reuse_engine().snapshot();
    bad.components[3].1 = vec![1.0];
    assert!(plain.restore(&bad).is_err());
    assert_eq!(factors(&record_steps(&mut plain, 1)), [0]);
}

#[test]
fn a_restore_that_cannot_be_undone_poisons_the_engine_until_one_succeeds() {
    let mut e = lab(
        Recorder {
            fussy: true,
            ..Recorder::default()
        },
        FixedMesh,
        NoTransport::new(Fidelity::Full),
        Stages::of(&[SplitOp::Structure]),
        0,
        NoExtras,
        shares(),
    );
    let fresh = e.snapshot();
    record_steps(&mut e, 2);
    let mut bad = e.snapshot();
    // The recorder accepts a count of zero, the controller refuses data,
    // and putting the engine's own snapshot back fails because the
    // recorder refuses its own count of two.
    bad.components[2].1 = vec![0.0];
    bad.components[3].1 = vec![1.0];
    let err = e.restore(&bad).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::Component {
                component: "keep-step",
                ..
            }
        ),
        "{err:?}"
    );
    let refused = e.step().unwrap_err();
    let EngineError::Component {
        component,
        ref message,
    } = refused
    else {
        panic!("unexpected {refused:?}")
    };
    assert_eq!(component, "engine");
    assert!(message.contains("could not be undone"), "{message}");
    assert!(e.step().is_err());
    // A restore that succeeds defines the engine again.
    e.restore(&fresh).unwrap();
    assert_eq!(e.state().model_number, 0);
    e.step().unwrap();
    assert_eq!(e.state().model_number, 1);
}

// ------------------------------------- the change measure is a limit only

/// The source the change measure reports under (`#2226`).
const CHANGE: ErrorSource = ErrorSource::Change;

/// An integrator whose estimate does not shrink with the step, as the
/// change measure on a start model settling or an instantaneous mixing
/// jump: ratio `self.0` at every step, reported under [`CHANGE`].
#[derive(Debug)]
struct ConstantChange(f64);

impl Component for ConstantChange {
    fn name(&self) -> &'static str {
        "constant-change"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[CHANGE]
    }
}

impl Integrator for ConstantChange {
    fn n_stages(&self) -> usize {
        1
    }

    fn stage(&self, _: usize) -> StageCoefficients {
        StageCoefficients::backward_euler()
    }

    fn order(&self) -> u32 {
        1
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        BackwardEuler.weights(layout, x, w);
    }

    fn estimate(&self, _: &[Vec<f64>], _: &[f64], _: f64) -> EstimatorTerm {
        EstimatorTerm {
            source: CHANGE,
            value: self.0 * SPLIT_TOL,
        }
    }
}

#[test]
fn a_change_ratio_above_ten_on_a_step_retried_for_splitting_does_not_stop_the_run(
) {
    // Change ratio 11 at every step (it never falls); the splitting error
    // (3.6, 1.8, 0.9 at DT / 2^k) retries the step twice. When the change
    // measure counted as a time error, the second try recorded it as
    // stalled above the limit 10 and the run stopped (StallOverLimit); as
    // a limit it neither rejects nor stalls, so the step is accepted at
    // DT/4 with no model approximation.
    let mut e = run_engine(
        custom::<Exact, _, _, _, _, _, _>(
            EchoEos,
            ConstantChange(11.0),
            NoEvents,
            Stages::of(&[SplitOp::Transport, SplitOp::Structure]),
            HeatBurn::default(),
            CheckingTransport::new(SplitModel::FirstOrder(3.6)),
            0,
        ),
        vec![
            (CHANGE, 0.4),
            (ErrorSource::Newton, 0.2),
            (ErrorSource::Split, 0.4),
        ],
    );
    let out = e.step().expect("the change measure never ends a run");
    let StepOutcome::Accepted { dt, assessment, .. } = out else {
        panic!("unexpected {out:?}")
    };
    assert_eq!(dt, 0.25 * DT);
    assert_eq!(e.work().tries, 3);
    assert_eq!(e.confidence().approximations, []);
    // Reported, but outside the budget's verdict.
    assert!((assessment.ratio_of(CHANGE) - 11.0).abs() < 1e-12);
    assert_ne!(assessment.limiting, Some(CHANGE));
    assert!(assessment.ratio <= 1.0);
}

#[test]
fn every_other_source_keeps_its_tolerance_when_the_change_measure_leaves_the_verdict(
) {
    // The star recipe's budget: base = sum of the targets, share = target
    // / sum, with the change measure's target first. Relabelling that
    // share from Time to Change leaves the base and every other share
    // untouched, so every other tolerance is bit for bit the same.
    let (change, burn, newton, cache, split) = (1e-3, 0.02, 1e-4, 1e-4, 1e-3);
    let sum = change + burn + newton + split + cache;
    let shares = |first: ErrorSource| {
        vec![
            (first, change / sum),
            (ErrorSource::Burn, burn / sum),
            (ErrorSource::Newton, newton / sum),
            (ErrorSource::Cache, cache / sum),
            (ErrorSource::Split, split / sum),
        ]
    };
    let acc = SpeedPreset::Full.dials().accuracy;
    let old = ErrorBudget::new(sum, acc, &shares(ErrorSource::Time)).unwrap();
    let new = ErrorBudget::new(sum, acc, &shares(CHANGE)).unwrap();
    for src in ErrorSource::ALL {
        if src == ErrorSource::Time || src == CHANGE {
            continue;
        }
        assert_eq!(old.tolerance(src).to_bits(), new.tolerance(src).to_bits());
    }
    assert_eq!(
        old.tolerance(ErrorSource::Time).to_bits(),
        new.tolerance(CHANGE).to_bits()
    );
    // Time is left empty: not estimated.
    assert_eq!(new.tolerance(ErrorSource::Time), 0.0);
}

#[test]
fn a_non_finite_change_measure_is_refused_as_a_non_finite_time_error_was() {
    // A NaN estimate, or one under a source with no share (ratio
    // infinite), is not a measurement: it enters the verdict as an error's
    // ratio did when the change measure counted as a time error, so every
    // try is rejected and the step fails naming the source, never a stall
    // and never a silent bound (`#2226`).
    for value in [f64::NAN, f64::INFINITY] {
        let mut e = run_engine(
            custom::<Exact, _, _, _, _, _, _>(
                EchoEos,
                ConstantChange(value),
                NoEvents,
                Stages::of(&[SplitOp::Transport, SplitOp::Structure]),
                HeatBurn::default(),
                CheckingTransport::new(SplitModel::None),
                0,
            ),
            vec![
                (CHANGE, 0.4),
                (ErrorSource::Newton, 0.2),
                (ErrorSource::Split, 0.4),
            ],
        );
        let err = e.step().unwrap_err();
        let EngineError::TooManyTries {
            last_cause: Some(RetryCause::Budget { limiting, ratio }),
            ..
        } = err
        else {
            panic!("unexpected {err:?} for {value}")
        };
        assert_eq!(limiting, Some(CHANGE), "{value}");
        assert!(!ratio.is_finite(), "{value}");
        assert_eq!(e.confidence().approximations, []);
        assert_eq!(e.state().model_number, 0);
    }
}
