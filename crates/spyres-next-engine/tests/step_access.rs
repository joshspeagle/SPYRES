// SPDX-License-Identifier: GPL-3.0-or-later
//! Step-level read access, lower-only step caps, and `redo` on [`Engine`].

use std::cell::RefCell;
use std::rc::Rc;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::budget::{Assessment, ErrorSource, EstimatorTerm};
use spyres_next_engine::burn::{BurnCoupling, BurnRegime};
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::engine::{
    Acceptance, Prepared, StepPlan, TryResult, TryVerdict,
};
use spyres_next_engine::error::{ConfigError, EngineError, SolveError};
use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::mesh::{Mesh, MeshPlan};
use spyres_next_engine::micro::{Cached, EosOut, KapOut, NeuOut};
use spyres_next_engine::newton::{Newton, NewtonOutcome, NonlinearSystem};
use spyres_next_engine::noop::{
    components, initial_state, settings, shares, BackwardEuler, DiagonalSolver,
    FixedMesh, IdentityPhysics, KeepStep, Monolithic, NoBurn, NoEvents,
    NoLimits, NoTransport, Noop, NoopNewton, DT, NZ,
};
use spyres_next_engine::physics::{OwnedFields, Physics};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::split::{SplitStage, Splitting};
use spyres_next_engine::state::{Derived, Layout, LayoutBuilder, State};
use spyres_next_engine::time::{
    Controller, EventHit, EventLocator, Integrator, LimitVerdict, RailLimit,
    Rails, StageCoefficients, StepDecision, TimestepLimits,
};
use spyres_next_engine::transport::{Transport, TransportMode};
use spyres_next_engine::{Component, Components, Engine, Recipe, StepOutcome};
use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, Exact, MathPolicy,
};

/// Records component names receiving `on_reject`, and optionally tracks
/// invalidations for Newton.
#[derive(Debug, Default)]
struct SpyLog {
    rejects: Vec<&'static str>,
    invalidations: u64,
    finish_calls: u64,
}

#[derive(Debug)]
struct Spy<T> {
    inner: T,
    tag: &'static str,
    log: Rc<RefCell<SpyLog>>,
}

impl<T> Spy<T> {
    fn new(inner: T, tag: &'static str, log: &Rc<RefCell<SpyLog>>) -> Self {
        Self {
            inner,
            tag,
            log: Rc::clone(log),
        }
    }
}

impl<T: Component> Component for Spy<T> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn max_fidelity(&self) -> spyres_next_engine::dial::Fidelity {
        self.inner.max_fidelity()
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        self.inner.error_sources()
    }

    fn on_accept(&mut self, accepted: &State) {
        self.inner.on_accept(accepted);
    }

    fn on_remesh(&mut self) {
        self.inner.on_remesh();
    }

    fn on_reject(&mut self) {
        self.log.borrow_mut().rejects.push(self.tag);
        self.inner.on_reject();
    }

    fn snapshot(&self) -> Vec<f64> {
        self.inner.snapshot()
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        self.inner.restore(data)
    }
}

impl<P: MathPolicy, T: RowContributor<P>> RowContributor<P> for Spy<T> {
    type Scratch = T::Scratch;

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        self.inner.declare(layout)
    }

    fn prepare_structure(
        &mut self,
        start: &State,
        trial: &State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.inner
            .prepare_structure(start, trial, products, dt, work)
    }

    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.inner.prepare_iterate(ctx, scratch, work)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.inner.residual(ctx, x, f, scratch, work)
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        jac: &mut BlockTridiagonal,
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.inner.jacobian(ctx, x, jac, scratch, work)
    }
}

impl<P: MathPolicy, T: Physics<P>> Physics<P> for Spy<T> {
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.inner.prepare(state, derived, work)
    }

    fn finish_try(
        &mut self,
        start: &State,
        trial: &State,
        derived: &Derived,
        dt: f64,
        fields: &mut OwnedFields<'_>,
    ) -> Result<(), EngineError> {
        self.log.borrow_mut().finish_calls += 1;
        let v = vec![dt; trial.n_zones()];
        fields.set(
            "trial_dt",
            spyres_next_engine::state::RemapPolicy::Lagged,
            v,
        )?;
        self.inner.finish_try(start, trial, derived, dt, fields)
    }
}

impl<P: MathPolicy, T: Mesh<P>> Mesh<P> for Spy<T> {
    fn plan(
        &mut self,
        state: &State,
        budget: &spyres_next_engine::budget::ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        self.inner.plan(state, budget)
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        old: &State,
        new: &mut State,
        work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        self.inner.remap(plan, old, new, work)
    }

    fn estimate(&self) -> EstimatorTerm {
        self.inner.estimate()
    }
}

impl<T: Integrator> Integrator for Spy<T> {
    fn order(&self) -> u32 {
        self.inner.order()
    }

    fn n_stages(&self) -> usize {
        self.inner.n_stages()
    }

    fn stage(&self, i: usize) -> StageCoefficients {
        self.inner.stage(i)
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        self.inner.weights(layout, x, w);
    }

    fn estimate(
        &self,
        history: &[Vec<f64>],
        w: &[f64],
        dt: f64,
    ) -> EstimatorTerm {
        self.inner.estimate(history, w, dt)
    }
}

impl<T: Controller> Controller for Spy<T> {
    fn decide(
        &mut self,
        dt: f64,
        assessment: &Assessment,
        order: u32,
        rails: &Rails,
    ) -> StepDecision {
        self.inner.decide(dt, assessment, order, rails)
    }

    fn accepted(&mut self, dt: f64, assessment: &Assessment) {
        self.inner.accepted(dt, assessment);
    }

    fn on_failure(&mut self, dt: f64, err: &SolveError, rails: &Rails) -> f64 {
        self.inner.on_failure(dt, err, rails)
    }
}

impl<P: MathPolicy, T: TimestepLimits<P>> TimestepLimits<P> for Spy<T> {
    fn limits(
        &mut self,
        start: &State,
        end: &State,
        dt: f64,
        caps: &mut Vec<RailLimit>,
    ) {
        self.inner.limits(start, end, dt, caps);
    }

    fn verdict(&mut self) -> LimitVerdict {
        self.inner.verdict()
    }
}

impl<T: EventLocator> EventLocator for Spy<T> {
    fn locate(
        &mut self,
        start: &State,
        end: &State,
        age: f64,
        dt: f64,
    ) -> Option<EventHit> {
        self.inner.locate(start, end, age, dt)
    }
}

impl<L: BlockTridiagonalSolver, T: Newton<L>> Newton<L> for Spy<T> {
    fn solve<S: NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut L,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<NewtonOutcome, SolveError> {
        self.inner.solve(system, linear, x, tol, work)
    }

    fn invalidate(&mut self) {
        self.log.borrow_mut().invalidations += 1;
        self.inner.invalidate();
    }

    fn predicted(&mut self, displacement: Option<f64>) {
        self.inner.predicted(displacement);
    }
}

impl<T: Splitting> Splitting for Spy<T> {
    fn stages(&self) -> &[SplitStage] {
        self.inner.stages()
    }

    fn estimate(&self) -> EstimatorTerm {
        self.inner.estimate()
    }
}

impl<P: MathPolicy, T: BurnCoupling<P>> BurnCoupling<P> for Spy<T> {
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
    ) -> Result<(), EngineError> {
        self.inner.prepare(state, derived)
    }

    fn regimes(&self) -> &[BurnRegime] {
        self.inner.regimes()
    }

    fn split_step(
        &mut self,
        state: &mut State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.inner.split_step(state, products, dt, work)
    }

    fn estimate(&self) -> EstimatorTerm {
        self.inner.estimate()
    }
}

impl<P: MathPolicy, T: Transport<P>> Transport<P> for Spy<T> {
    fn mode(&self) -> TransportMode {
        self.inner.mode()
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.inner.split_step(state, derived, products, dt, work)
    }

    fn estimate(&self) -> EstimatorTerm {
        self.inner.estimate()
    }
}

struct SpyRecipe;

impl Recipe<Exact> for SpyRecipe {
    const NAME: &'static str = "spy";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = Spy<IdentityPhysics>;
    type Mesh = Spy<FixedMesh>;
    type Integrator = Spy<BackwardEuler>;
    type Controller = Spy<KeepStep>;
    type Limits = Spy<NoLimits>;
    type Events = Spy<NoEvents>;
    type Linear = DiagonalSolver;
    type Newton = Spy<NoopNewton>;
    type Splitting = Spy<Monolithic>;
    type Burn = Spy<NoBurn>;
    type Transport = Spy<NoTransport>;
}

const ALL_TAGS: [&str; 10] = [
    "physics",
    "mesh",
    "integrator",
    "controller",
    "limits",
    "events",
    "newton",
    "splitting",
    "burn",
    "transport",
];

fn spy_engine(
    dt: f64,
) -> (Engine<Exact, SpyRecipe, NoExtras>, Rc<RefCell<SpyLog>>) {
    let log = Rc::new(RefCell::new(SpyLog::default()));
    let base = components::<Exact>(0, Fidelity::Full);
    let c = Components {
        eos: base.eos,
        opacity: base.opacity,
        neutrino: base.neutrino,
        physics: Spy::new(base.physics, "physics", &log),
        mesh: Spy::new(base.mesh, "mesh", &log),
        integrator: Spy::new(base.integrator, "integrator", &log),
        controller: Spy::new(base.controller, "controller", &log),
        limits: Spy::new(base.limits, "limits", &log),
        events: Spy::new(base.events, "events", &log),
        linear: base.linear,
        newton: Spy::new(base.newton, "newton", &log),
        splitting: Spy::new(base.splitting, "splitting", &log),
        burn: Spy::new(base.burn, "burn", &log),
        transport: Spy::new(base.transport, "transport", &log),
    };
    let mut start = initial_state();
    start.dt = dt;
    let e =
        Engine::new(c, NoExtras, start, settings(SpeedPreset::Full, shares()))
            .expect("spy engine builds");
    (e, log)
}

fn state_bits(s: &State) -> Vec<u64> {
    let mut out = Vec::new();
    for v in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        out.extend(v.iter().map(|x| x.to_bits()));
    }
    for sp in 0..s.x.n_species() {
        out.extend(s.x.species(sp).iter().map(|x| x.to_bits()));
    }
    out.push(s.age.to_bits());
    out.push(s.dt.to_bits());
    out.push(s.model_number);
    for f in &s.fields {
        out.extend(f.values.iter().map(|x| x.to_bits()));
    }
    out
}

fn ready(p: Prepared) -> StepPlan {
    match p {
        Prepared::Ready(plan) => plan,
        Prepared::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn finished(r: TryResult) -> Vec<EstimatorTerm> {
    match r {
        TryResult::Finished(terms) => terms,
        TryResult::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

fn accepted(v: TryVerdict) -> Acceptance {
    match v {
        TryVerdict::Accept(a) => a,
        TryVerdict::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

#[test]
fn trial_state_and_trial_derived_reflect_finished_try() {
    let (mut e, _) = spy_engine(DT);
    let mut plan = ready(e.prepare_step().unwrap());
    let _terms = finished(e.try_step(&mut plan).unwrap());
    assert_eq!(e.trial_state().n_zones(), NZ);
    assert!(e.trial_derived().is_current(NZ));
    assert_eq!(e.trial_state().field("trial_dt").unwrap().values, [DT; NZ]);
    assert!(e.state().field("trial_dt").is_none());
}

#[test]
fn acceptance_next_dt_caps_lower_only_and_rejects_bad_values() {
    let (mut e, _) = spy_engine(DT);
    let mut plan = ready(e.prepare_step().unwrap());
    let terms = finished(e.try_step(&mut plan).unwrap());
    let mut acc = accepted(e.assess_try(&mut plan, &terms).unwrap());
    let original = acc.next_dt();
    assert_eq!(original, DT);

    // Larger cap does not raise next_dt.
    acc.cap_next_dt(original * 4.0).unwrap();
    assert_eq!(acc.next_dt().to_bits(), original.to_bits());

    // Invalid caps are rejected without mutating next_dt.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            acc.cap_next_dt(bad),
            Err(EngineError::InvalidStep { .. })
        ));
        assert_eq!(acc.next_dt().to_bits(), original.to_bits());
    }

    // Smaller cap lowers next_dt and commit propagates it.
    let capped = original * 0.5;
    acc.cap_next_dt(capped).unwrap();
    assert_eq!(acc.next_dt().to_bits(), capped.to_bits());
    match e.commit(plan, acc).unwrap() {
        StepOutcome::Accepted { dt, next_dt, .. } => {
            assert_eq!(dt.to_bits(), original.to_bits());
            assert_eq!(next_dt.to_bits(), capped.to_bits());
        }
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
    assert_eq!(e.state().dt.to_bits(), capped.to_bits());
}

#[test]
fn prepare_step_at_most_and_lower_plan_dt_match_direct_step_and_enforce_guards()
{
    let cap = DT * 0.25;
    let mut direct_set = settings(SpeedPreset::Full, shares());
    let min_dt = direct_set.rails.min_dt;
    direct_set.rails.min_dt = min_dt.min(cap * 0.1);

    let (mut e_direct, _) = spy_engine(cap);
    let (mut e_at_most, _) = spy_engine(DT);
    let (mut e_lowered, _) = spy_engine(DT);

    // Direct step at `cap`.
    let mut p_direct = ready(e_direct.prepare_step().unwrap());
    let t_direct = finished(e_direct.try_step(&mut p_direct).unwrap());
    let a_direct =
        accepted(e_direct.assess_try(&mut p_direct, &t_direct).unwrap());
    e_direct.commit(p_direct, a_direct).unwrap();

    // prepare_step_at_most(cap).
    let mut p_at_most = ready(e_at_most.prepare_step_at_most(cap).unwrap());
    assert!(!p_at_most.redo_enabled());
    assert_eq!(p_at_most.dt().to_bits(), cap.to_bits());
    let t_at_most = finished(e_at_most.try_step(&mut p_at_most).unwrap());
    let a_at_most =
        accepted(e_at_most.assess_try(&mut p_at_most, &t_at_most).unwrap());
    e_at_most.commit(p_at_most, a_at_most).unwrap();

    // prepare_step + lower_plan_dt(cap) (larger cap first never raises).
    let mut p_lowered = ready(e_lowered.prepare_step().unwrap());
    assert!(!p_lowered.redo_enabled());
    e_lowered.lower_plan_dt(&mut p_lowered, DT * 5.0).unwrap();
    assert_eq!(p_lowered.dt().to_bits(), DT.to_bits());
    e_lowered.lower_plan_dt(&mut p_lowered, cap).unwrap();
    assert_eq!(p_lowered.dt().to_bits(), cap.to_bits());
    let t_lowered = finished(e_lowered.try_step(&mut p_lowered).unwrap());
    let a_lowered =
        accepted(e_lowered.assess_try(&mut p_lowered, &t_lowered).unwrap());
    e_lowered.commit(p_lowered, a_lowered).unwrap();

    assert_eq!(state_bits(e_at_most.state()), state_bits(e_direct.state()));
    assert_eq!(state_bits(e_lowered.state()), state_bits(e_direct.state()));

    // Bad caps rejected.
    let (mut e_err, _) = spy_engine(DT);
    for bad in [0.0, -DT, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            e_err.prepare_step_at_most(bad),
            Err(EngineError::InvalidStep { .. })
        ));
    }
    assert!(matches!(
        e_err.prepare_step_at_most(min_dt * 0.5),
        Err(EngineError::TimeStepTooSmall { .. })
    ));
    let mut plan = ready(e_err.prepare_step().unwrap());
    assert!(!plan.redo_enabled());
    for bad in [0.0, -DT, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            e_err.lower_plan_dt(&mut plan, bad),
            Err(EngineError::InvalidStep { .. })
        ));
    }
    assert!(matches!(
        e_err.lower_plan_dt(&mut plan, min_dt * 0.5),
        Err(EngineError::TimeStepTooSmall { .. })
    ));
    e_err.enable_redo(&mut plan).unwrap();
    assert!(plan.redo_enabled());
    // Refused after try_step.
    let _ = finished(e_err.try_step(&mut plan).unwrap());
    assert!(matches!(
        e_err.lower_plan_dt(&mut plan, cap),
        Err(EngineError::Component { .. })
    ));
    assert!(matches!(
        e_err.enable_redo(&mut plan),
        Err(EngineError::Component { .. })
    ));
    // Refused after redo.
    e_err.redo(&mut plan, 2).unwrap();
    assert!(matches!(
        e_err.lower_plan_dt(&mut plan, cap),
        Err(EngineError::Component { .. })
    ));
    assert!(matches!(
        e_err.enable_redo(&mut plan),
        Err(EngineError::Component { .. })
    ));
}

#[test]
fn redo_requires_enable_redo_and_fails_without_mutation() {
    let (mut e, log) = spy_engine(DT);
    let mut plan = ready(e.prepare_step().unwrap());
    assert!(!plan.redo_enabled());
    let _ = finished(e.try_step(&mut plan).unwrap());
    assert!(matches!(
        e.redo(&mut plan, 1),
        Err(EngineError::Component {
            component: "engine",
            ..
        })
    ));
    assert_eq!(e.redos(), 0);
    assert_eq!(plan.redos(), 0);
    assert_eq!(e.wasted_work().tries, 0);
    assert_eq!(log.borrow().rejects, [] as [&str; 0]);
    assert_eq!(log.borrow().invalidations, 0);
    // Enabling redo after try_step is also refused.
    assert!(matches!(
        e.enable_redo(&mut plan),
        Err(EngineError::Component {
            component: "engine",
            ..
        })
    ));
    assert!(!plan.redo_enabled());
}

#[test]
fn redo_is_bit_identical_calls_on_reject_tracks_counters_and_enforces_limit() {
    let (mut e_ref, _) = spy_engine(DT);
    let (mut e_redo, log) = spy_engine(DT);

    // Reference: single try and commit.
    let mut p_ref = ready(e_ref.prepare_step().unwrap());
    let t_ref = finished(e_ref.try_step(&mut p_ref).unwrap());
    let a_ref = accepted(e_ref.assess_try(&mut p_ref, &t_ref).unwrap());
    e_ref.commit(p_ref, a_ref).unwrap();

    // Redo path: enable_redo (idempotent) -> try -> redo -> try -> commit.
    let mut p_redo = ready(e_redo.prepare_step().unwrap());
    assert!(!p_redo.redo_enabled());
    e_redo.enable_redo(&mut p_redo).unwrap();
    assert!(p_redo.redo_enabled());
    e_redo.enable_redo(&mut p_redo).unwrap();
    assert!(p_redo.redo_enabled());
    let _ = finished(e_redo.try_step(&mut p_redo).unwrap());
    let work_after_first = e_redo.work().tries;
    assert_eq!(work_after_first, 1);
    assert_eq!(e_redo.wasted_work().tries, 0);

    e_redo.redo(&mut p_redo, 1).unwrap();
    assert_eq!(p_redo.redos(), 1);
    assert_eq!(e_redo.redos(), 1);
    assert_eq!(p_redo.tries(), 0);
    assert_eq!(p_redo.retried(), 0);
    assert_eq!(e_redo.retries().total(), 0);
    assert_eq!(p_redo.dt().to_bits(), DT.to_bits());
    assert_eq!(e_redo.wasted_work().tries, 1);
    assert_eq!(log.borrow().rejects.as_slice(), &ALL_TAGS);
    assert_eq!(log.borrow().invalidations, 1);

    let t_redo = finished(e_redo.try_step(&mut p_redo).unwrap());
    let a_redo = accepted(e_redo.assess_try(&mut p_redo, &t_redo).unwrap());
    e_redo.commit(p_redo, a_redo).unwrap();

    assert_eq!(state_bits(e_redo.state()), state_bits(e_ref.state()));
    assert_eq!(log.borrow().finish_calls, 2);

    // max_redos = 0 fails on the first redo.
    let (mut e0, _) = spy_engine(DT);
    let mut p0 = ready(e0.prepare_step().unwrap());
    e0.enable_redo(&mut p0).unwrap();
    let _ = finished(e0.try_step(&mut p0).unwrap());
    assert!(matches!(
        e0.redo(&mut p0, 0),
        Err(EngineError::TooManyTries { tries: 0, .. })
    ));

    // max_redos = 1 succeeds on the first redo and fails on the second.
    let (mut e1, _) = spy_engine(DT);
    let mut p1 = ready(e1.prepare_step().unwrap());
    e1.enable_redo(&mut p1).unwrap();
    let _ = finished(e1.try_step(&mut p1).unwrap());
    e1.redo(&mut p1, 1).unwrap();
    let _ = finished(e1.try_step(&mut p1).unwrap());
    assert!(matches!(
        e1.redo(&mut p1, 1),
        Err(EngineError::TooManyTries { tries: 1, .. })
    ));
}
