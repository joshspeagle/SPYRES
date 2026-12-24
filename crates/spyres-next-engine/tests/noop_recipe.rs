// SPDX-License-Identifier: GPL-3.0-or-later
//! A no-op recipe: one trivial implementation of every component trait,
//! wired through `Recipe` and driven by `Engine`, so the interfaces are
//! shown to compose end to end under both math policies (`I0.10`, `#2220`).
//!
//! The physics is the identity (`F(x) = x - x_start`), so every step leaves
//! the state unchanged apart from age and model number, and the work
//! counters have exact expected values.

use std::marker::PhantomData;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::budget::{
    Assessment, ErrorBudget, ErrorSource, EstimatorTerm,
};
use spyres_next_engine::burn::{BurnCoupling, BurnRegime};
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::error::{
    ConfigError, EngineError, MicroError, SolveError,
};
use spyres_next_engine::extras::{Extras, HookAction, NoExtras, StepView};
use spyres_next_engine::mesh::{Mesh, MeshPlan};
use spyres_next_engine::micro::{
    BatchOutput, Cached, EosOut, KapOut, NeuOut, Provider, ProviderKind,
    Shadow, ThermoBatch,
};
use spyres_next_engine::newton::{
    Globalization, IterationRecord, ModularNewton, ReusePolicy, Termination,
    Verdict,
};
use spyres_next_engine::physics::{declare_hydrostatic, Physics};
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{
    Derived, Layout, LayoutBuilder, SpeciesMajor, State,
};
use spyres_next_engine::time::{
    Controller, EventHit, EventLocator, Integrator, Rails, StageCoefficients,
    StepDecision,
};
use spyres_next_engine::transport::{Corrector, Transport, TransportMode};
use spyres_next_engine::{
    Component, Components, Engine, EngineSettings, Nuclide, Recipe, StepOutcome,
};
use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, Exact, Fast,
    LinearError, MathPolicy, WorkEvent,
};

// ---------------------------------------------------------------- providers

/// Fills every output entry with zero and counts the zones.
#[derive(Debug, Default)]
struct Noop<O>(PhantomData<fn() -> O>);

impl<P: MathPolicy, O: BatchOutput> Provider<P> for Noop<O> {
    type Input = ThermoBatch;
    type Output = O;
    type Hints = ();

    fn name(&self) -> &'static str {
        "noop"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        input: &ThermoBatch,
        out: &mut O,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check("noop")?;
        out.resize(input.len());
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}

/// An opacity provider returning a constant (cm^2 g^-1).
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

// ---------------------------------------------------------------- physics

/// Hydrostatic unknowns with identity rows: `F(x) = x - x_start`.
#[derive(Debug, Default)]
struct IdentityPhysics;

impl Component for IdentityPhysics {
    fn name(&self) -> &'static str {
        "identity-physics"
    }
}

impl RowContributor for IdentityPhysics {
    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let (nv, nb) = (ctx.layout.n_vars(), ctx.layout.block_size());
        for k in 0..ctx.trial.n_zones() {
            for i in 0..nv {
                let r = k * nb + i;
                f[r] += x[r] - ctx.history[0][r];
            }
        }
        Ok(())
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        jac: &mut BlockTridiagonal,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        for k in 0..jac.n_zones() {
            for i in 0..ctx.layout.n_vars() {
                let idx = jac.index(k, i, i);
                jac.diag[idx] += 1.0;
            }
        }
        Ok(())
    }
}

impl<P: MathPolicy> Physics<P> for IdentityPhysics {
    fn prepare(
        &mut self,
        _: &State,
        _: &Derived,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }
}

// ---------------------------------------------------------------- mesh

#[derive(Debug, Default)]
struct FixedMesh;

impl Component for FixedMesh {
    fn name(&self) -> &'static str {
        "fixed-mesh"
    }
}

impl RowContributor for FixedMesh {}

impl Mesh for FixedMesh {
    fn plan(
        &mut self,
        _: &State,
        _: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        Ok(None)
    }

    fn remap(
        &mut self,
        _: &MeshPlan,
        _: &State,
        _: &mut State,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Err(EngineError::Component {
            component: "fixed-mesh",
            message: "never plans a remesh".to_owned(),
        })
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }
}

// ---------------------------------------------------------------- time

#[derive(Debug, Default)]
struct BackwardEuler;

impl Component for BackwardEuler {
    fn name(&self) -> &'static str {
        "backward-euler"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }
}

impl Integrator for BackwardEuler {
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
        let (nv, nb) = (layout.n_vars(), layout.block_size());
        for (r, (wi, xi)) in w.iter_mut().zip(x).enumerate() {
            *wi = if r % nb < nv {
                1.0 / xi.abs().max(1.0)
            } else {
                0.0
            };
        }
    }

    fn estimate(&self, _: &[Vec<f64>], _: &[f64], _: f64) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Time)
    }
}

/// Keeps the step, but rejects the first `rejections` tries.
#[derive(Debug, Default)]
struct KeepStep {
    rejections: u32,
}

impl Component for KeepStep {
    fn name(&self) -> &'static str {
        "keep-step"
    }
}

impl Controller for KeepStep {
    fn decide(
        &mut self,
        dt: f64,
        a: &Assessment,
        _: u32,
        _: &Rails,
    ) -> StepDecision {
        if self.rejections > 0 || a.ratio > 1.0 {
            self.rejections = self.rejections.saturating_sub(1);
            StepDecision::Reject { retry_dt: dt * 0.5 }
        } else {
            StepDecision::Accept { next_dt: dt }
        }
    }

    fn on_failure(&mut self, dt: f64, _: &SolveError, _: &Rails) -> f64 {
        dt * 0.5
    }
}

#[derive(Debug, Default)]
struct NoEvents;

impl Component for NoEvents {
    fn name(&self) -> &'static str {
        "no-events"
    }
}

impl EventLocator for NoEvents {
    fn locate(&mut self, _: &State, _: &State) -> Option<EventHit> {
        None
    }
}

// ---------------------------------------------------------------- solvers

/// Inverts the diagonal of each diagonal block (exact for the identity
/// physics, not a general solver).
#[derive(Debug, Default)]
struct DiagonalSolver;

impl BlockTridiagonalSolver for DiagonalSolver {
    type Factor = Vec<f64>;

    fn factor(
        &mut self,
        m: &BlockTridiagonal,
        work: &mut CostCounters,
    ) -> Result<Vec<f64>, LinearError> {
        work.record(WorkEvent::Factorization, 1);
        let nv = m.n_vars();
        let mut inv = Vec::with_capacity(m.system_len());
        for k in 0..m.n_zones() {
            for i in 0..nv {
                let d = m.diag[m.index(k, i, i)];
                if d == 0.0 {
                    return Err(LinearError::Singular { zone: k });
                }
                inv.push(1.0 / d);
            }
        }
        Ok(inv)
    }

    fn solve(
        &mut self,
        inv: &Vec<f64>,
        rhs: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), LinearError> {
        work.record(WorkEvent::Solve, 1);
        if inv.len() != rhs.len() {
            return Err(LinearError::Shape {
                expected: inv.len(),
                got: rhs.len(),
            });
        }
        for (r, i) in rhs.iter_mut().zip(inv) {
            *r *= i;
        }
        Ok(())
    }
}

/// Converged after one iteration.
#[derive(Debug, Default)]
struct OneIteration;

impl Termination for OneIteration {
    fn check(&mut self, _: &IterationRecord, _: f64) -> Verdict {
        Verdict::Converged
    }

    fn remaining_error(&self) -> f64 {
        0.0
    }
}

#[derive(Debug, Default)]
struct AlwaysRefresh;

impl ReusePolicy for AlwaysRefresh {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        true
    }
}

#[derive(Debug, Default)]
struct FullStep;

impl Globalization for FullStep {
    fn limit(&mut self, _: &Layout, _: &[f64], _: &mut [f64]) -> f64 {
        1.0
    }
}

// ---------------------------------------------------------------- operators

#[derive(Debug)]
struct Monolithic([SplitStage; 1]);

impl Default for Monolithic {
    fn default() -> Self {
        Self([SplitStage {
            op: SplitOp::Structure,
            fraction: 1.0,
        }])
    }
}

impl Component for Monolithic {
    fn name(&self) -> &'static str {
        "monolithic"
    }
}

impl Splitting for Monolithic {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

#[derive(Debug, Default)]
struct NoBurn(Vec<BurnRegime>);

impl Component for NoBurn {
    fn name(&self) -> &'static str {
        "no-burn"
    }
}

impl RowContributor for NoBurn {}

impl<P: MathPolicy> BurnCoupling<P> for NoBurn {
    fn prepare(
        &mut self,
        state: &State,
        _: &Derived,
    ) -> Result<(), EngineError> {
        self.0 = vec![BurnRegime::Inert; state.n_zones()];
        Ok(())
    }

    fn regimes(&self) -> &[BurnRegime] {
        &self.0
    }

    fn split_step(
        &mut self,
        _: &mut State,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Burn)
    }
}

/// Split transport that does nothing, declaring a configurable fidelity.
#[derive(Debug, Default)]
struct NoTransport {
    fidelity: Fidelity,
}

impl Component for NoTransport {
    fn name(&self) -> &'static str {
        "no-transport"
    }

    fn max_fidelity(&self) -> Fidelity {
        self.fidelity
    }
}

impl RowContributor for NoTransport {}

impl<P: MathPolicy> Transport<P> for NoTransport {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn split_step(
        &mut self,
        _: &mut State,
        _: &Derived,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Lag)
    }
}

// ---------------------------------------------------------------- recipe

type NoopNewton =
    ModularNewton<DiagonalSolver, OneIteration, AlwaysRefresh, FullStep>;

struct NoopRecipe;

impl<P: MathPolicy> Recipe<P> for NoopRecipe {
    const NAME: &'static str = "noop";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = IdentityPhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = KeepStep;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = NoopNewton;
    type Splitting = Monolithic;
    type Burn = NoBurn;
    type Transport = NoTransport;
}

fn components<P: MathPolicy>(
    rejections: u32,
    transport: Fidelity,
) -> Components<P, NoopRecipe> {
    Components {
        eos: Cached::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: IdentityPhysics,
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: KeepStep { rejections },
        events: NoEvents,
        linear: DiagonalSolver,
        newton: ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10),
        splitting: Monolithic::default(),
        burn: NoBurn::default(),
        transport: NoTransport {
            fidelity: transport,
        },
    }
}

const NZ: usize = 5;
const DT: f64 = 3.15e7; // s

fn initial_state() -> State {
    let mut x = SpeciesMajor::zeros(1, NZ);
    x.species_mut(0).fill(1.0);
    State {
        dm: vec![2e32; NZ],
        ln_rho: vec![0.0; NZ],
        ln_t: vec![16.0; NZ],
        ln_r: vec![24.0; NZ],
        lum: vec![3.8e33; NZ],
        x,
        dt: DT,
        ..State::default()
    }
}

fn settings(
    preset: SpeedPreset,
    shares: Vec<(ErrorSource, f64)>,
) -> EngineSettings {
    EngineSettings {
        dials: preset.dials(),
        base_tolerance: 1e-4,
        shares,
        rails: Rails {
            min_dt: 1.0,
            max_dt: 1e17,
            max_growth: 1.2,
            limits: Vec::new(),
        },
        max_tries: 5,
        species: vec![Nuclide { a: 1.0, z: 1.0 }],
    }
}

fn shares() -> Vec<(ErrorSource, f64)> {
    vec![(ErrorSource::Time, 0.8), (ErrorSource::Newton, 0.2)]
}

fn engine<P: MathPolicy, E: Extras>(
    rejections: u32,
    extras: E,
) -> Engine<P, NoopRecipe, E> {
    Engine::new(
        components(rejections, Fidelity::Full),
        extras,
        initial_state(),
        settings(SpeedPreset::Full, shares()),
    )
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
    // Per try: one Newton iteration with one residual and one Jacobian (each
    // refreshing three providers over NZ zones), plus the end-of-try
    // refresh; plus the initial refresh at construction.
    let refreshes = 1 + 3 * 3;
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
        settings(SpeedPreset::Fast, shares()),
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
    let batch = {
        let mut b = ThermoBatch {
            ln_rho: vec![0.0; 3],
            ln_t: vec![16.0; 3],
            abar: vec![1.0; 3],
            zbar: vec![1.0; 3],
            x: SpeciesMajor::zeros(1, 3),
            ..ThermoBatch::default()
        };
        b.x.species_mut(0).fill(1.0);
        b
    };
    let mut work = CostCounters::default();
    let mut out = KapOut::default();

    let agree = Shadow::new(ConstKap(0.34), ConstKap(0.34), 1, 1e-12);
    Provider::<Fast>::eval_batch(
        &agree,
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
        &batch,
        &mut out,
        &mut ((), ()),
        &mut work,
    );
    assert!(matches!(e, Err(MicroError::ShadowDivergence { .. })));
    assert_eq!(work.provider_zones, 12);
}
