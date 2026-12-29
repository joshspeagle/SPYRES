// SPDX-License-Identifier: GPL-3.0-or-later
//! A no-op recipe: one trivial implementation of every component trait,
//! wired through [`Recipe`] and driven by [`Engine`] (`I0.10`, `#2220`).
//!
//! The physics is the identity (`F(x) = x - x_start`), so every step leaves
//! the state unchanged apart from age and model number, and the work
//! counters have exact expected values. It serves the interface tests
//! (`tests/noop_recipe.rs`) and the lab timing harness (`I0.4`, `#2214`),
//! which times it in process as a smoke test of the counters. It is not a
//! stellar model.

use std::marker::PhantomData;

use crate::assembly::{AssemblyCtx, RowContributor};
use crate::budget::{Assessment, ErrorBudget, ErrorSource, EstimatorTerm};
use crate::burn::{BurnCoupling, BurnRegime};
use crate::dial::{Fidelity, SpeedPreset};
use crate::error::{ConfigError, EngineError, MicroError, SolveError};
use crate::extras::Extras;
use crate::mesh::{Mesh, MeshPlan};
use crate::micro::{
    BatchKey, BatchOutput, Cached, EosOut, KapOut, NeuOut, Provider,
    ProviderKind, ThermoBatch,
};
use crate::newton::{
    Globalization, IterationRecord, ModularNewton, ReusePolicy, Termination,
    Verdict,
};
use crate::physics::{declare_hydrostatic, Physics};
use crate::products::StepProducts;
use crate::split::{SplitOp, SplitStage, Splitting};
use crate::state::{Derived, Layout, LayoutBuilder, SpeciesMajor, State};
use crate::time::{
    Controller, EventHit, EventLocator, Integrator, RailLimit, Rails,
    StageCoefficients, StepDecision, TimestepLimits,
};
use crate::transport::{Corrector, Transport, TransportMode};
use crate::{Component, Components, Engine, EngineSettings, Nuclide, Recipe};
use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, LinearError,
    MathPolicy, WorkEvent,
};

// ---------------------------------------------------------------- providers

/// Fills every output entry with zero and counts the zones.
#[derive(Debug, Default)]
pub struct Noop<O>(PhantomData<fn() -> O>);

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
        _key: BatchKey,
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

// ---------------------------------------------------------------- physics

/// Hydrostatic unknowns with identity rows: `F(x) = x - x_start`.
#[derive(Debug, Default)]
pub struct IdentityPhysics;

impl Component for IdentityPhysics {
    fn name(&self) -> &'static str {
        "identity-physics"
    }
}

impl<P: MathPolicy> RowContributor<P> for IdentityPhysics {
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

/// A mesh that never changes.
#[derive(Debug, Default)]
pub struct FixedMesh;

impl Component for FixedMesh {
    fn name(&self) -> &'static str {
        "fixed-mesh"
    }
}

impl<P: MathPolicy> RowContributor<P> for FixedMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for FixedMesh {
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
    ) -> Result<EstimatorTerm, EngineError> {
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

/// Backward Euler with a zero time-error estimate.
#[derive(Debug, Default)]
pub struct BackwardEuler;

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

/// Keeps the step, but rejects the first `rejections` tries and any try
/// whose budget ratio is above 1 or NaN (`#2226`: a NaN estimate is not a
/// pass).
#[derive(Debug, Default)]
pub struct KeepStep {
    rejections: u32,
}

impl KeepStep {
    /// A controller that rejects the first `rejections` tries.
    #[must_use]
    pub const fn new(rejections: u32) -> Self {
        Self { rejections }
    }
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
        if self.rejections > 0 || a.ratio > 1.0 || a.ratio.is_nan() {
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

/// Step-size limits that add no cap.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoLimits;

impl Component for NoLimits {
    fn name(&self) -> &'static str {
        "no-limits"
    }
}

impl<P: MathPolicy> TimestepLimits<P> for NoLimits {
    fn limits(&mut self, _: &State, _: &State, _: f64, _: &mut Vec<RailLimit>) {
    }
}

/// An event locator that finds no events.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoEvents;

impl Component for NoEvents {
    fn name(&self) -> &'static str {
        "no-events"
    }
}

impl EventLocator for NoEvents {
    fn locate(
        &mut self,
        _: &State,
        _: &State,
        _: f64,
        _: f64,
    ) -> Option<EventHit> {
        None
    }
}

// ---------------------------------------------------------------- solvers

/// Inverts the diagonal of each diagonal block (exact for the identity
/// physics, not a general solver).
#[derive(Debug, Default)]
pub struct DiagonalSolver;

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
pub struct OneIteration;

impl Termination for OneIteration {
    fn check(&mut self, _: &IterationRecord, _: f64) -> Verdict {
        Verdict::Converged
    }

    fn remaining_error(&self) -> f64 {
        0.0
    }
}

/// Refreshes the Jacobian at every iteration.
#[derive(Debug, Default)]
pub struct AlwaysRefresh;

impl ReusePolicy for AlwaysRefresh {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        true
    }
}

/// When `enabled`, reuses the held factorization on iteration 1 of a
/// subsequent structure sweep within the same try (`structure_solves > 0`),
/// and refreshes the Jacobian and factorization on iteration 2+ (or on sweep 1
/// / when `enabled` is `false`, matching [`AlwaysRefresh`] bit for bit).
#[derive(Debug, Clone, Copy, Default)]
pub struct ReuseOnSubsequentSweep {
    enabled: bool,
    subsequent_sweep: bool,
}

impl ReuseOnSubsequentSweep {
    /// Creates a policy that reuses sweep 1's factorization on iteration 1 of
    /// subsequent sweeps when `enabled` is `true`.
    #[must_use]
    pub const fn new(enabled: bool) -> Self {
        Self {
            enabled,
            subsequent_sweep: false,
        }
    }
}

impl ReusePolicy for ReuseOnSubsequentSweep {
    fn set_subsequent_sweep(&mut self, subsequent_sweep: bool) {
        self.subsequent_sweep = subsequent_sweep;
    }

    fn refresh(
        &mut self,
        last: Option<&IterationRecord>,
        have_factor: bool,
    ) -> bool {
        !(self.enabled
            && self.subsequent_sweep
            && last.is_none()
            && have_factor)
    }
}

/// Takes the full Newton correction.
#[derive(Debug, Default)]
pub struct FullStep;

impl Globalization for FullStep {
    fn limit(&mut self, _: &Layout, _: &[f64], _: &mut [f64]) -> f64 {
        1.0
    }
}

// ---------------------------------------------------------------- operators

/// One structure stage over the whole step (no splitting).
#[derive(Debug)]
pub struct Monolithic([SplitStage; 1]);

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

/// Every zone inert; the burn split step does nothing.
#[derive(Debug, Default)]
pub struct NoBurn(Vec<BurnRegime>);

impl Component for NoBurn {
    fn name(&self) -> &'static str {
        "no-burn"
    }
}

impl<P: MathPolicy> RowContributor<P> for NoBurn {
    type Scratch = ();
}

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
        _: &StepProducts,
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
pub struct NoTransport {
    fidelity: Fidelity,
}

impl NoTransport {
    /// No transport, declaring fidelity `fidelity`.
    #[must_use]
    pub const fn new(fidelity: Fidelity) -> Self {
        Self { fidelity }
    }
}

impl Component for NoTransport {
    fn name(&self) -> &'static str {
        "no-transport"
    }

    fn max_fidelity(&self) -> Fidelity {
        self.fidelity
    }
}

impl<P: MathPolicy> RowContributor<P> for NoTransport {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for NoTransport {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn split_step(
        &mut self,
        _: &mut State,
        _: &Derived,
        _: &StepProducts,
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

/// Newton with the diagonal solver, one iteration and full steps.
pub type NoopNewton =
    ModularNewton<DiagonalSolver, OneIteration, AlwaysRefresh, FullStep>;

/// The recipe wiring the no-op components.
#[derive(Debug)]
pub struct NoopRecipe;

impl<P: MathPolicy> Recipe<P> for NoopRecipe {
    const NAME: &'static str = "noop";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = IdentityPhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = NoopNewton;
    type Splitting = Monolithic;
    type Burn = NoBurn;
    type Transport = NoTransport;
}

/// The no-op components; the controller rejects the first `rejections`
/// tries and the transport declares fidelity `transport`.
#[must_use]
pub fn components<P: MathPolicy>(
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
        limits: NoLimits,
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

/// Zones of [`initial_state`].
pub const NZ: usize = 5;
/// Time step of [`initial_state`] (s).
pub const DT: f64 = 3.15e7;

/// A uniform pure-hydrogen state of [`NZ`] zones with step [`DT`].
#[must_use]
pub fn initial_state() -> State {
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

/// Engine settings at `preset` with budget shares `shares`.
#[must_use]
pub fn settings(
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

/// Budget shares for the sources the no-op recipe declares.
#[must_use]
pub fn shares() -> Vec<(ErrorSource, f64)> {
    vec![(ErrorSource::Time, 0.8), (ErrorSource::Newton, 0.2)]
}

/// The no-op engine at full fidelity, rejecting the first `rejections`
/// tries.
///
/// # Errors
///
/// Returns the [`EngineError`] of [`Engine::new`]; none is expected for
/// these settings.
pub fn engine<P: MathPolicy, E: Extras>(
    rejections: u32,
    extras: E,
) -> Result<Engine<P, NoopRecipe, E>, EngineError> {
    Engine::new(
        components(rejections, Fidelity::Full),
        extras,
        initial_state(),
        settings(SpeedPreset::Full, shares()),
    )
}
