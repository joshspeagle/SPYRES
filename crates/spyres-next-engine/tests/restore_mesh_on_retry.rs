// SPDX-License-Identifier: GPL-3.0-or-later
//! `Engine::set_restore_mesh_on_retry`: restoring the pre-remesh mesh on retry
//! while keeping the halved step size and retry accounting (MESA
//! `restore_mesh_on_retry`, `evolve.f90:2192`).

use std::cell::RefCell;
use std::rc::Rc;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::error::{ConfigError, EngineError, SolveError};
use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::mesh::{Mesh, MeshPlan};
use spyres_next_engine::micro::{Cached, EosOut, KapOut, NeuOut};
use spyres_next_engine::noop::{
    components, initial_state, settings, BackwardEuler, DiagonalSolver,
    IdentityPhysics, KeepStep, Monolithic, NoBurn, NoEvents, NoLimits,
    NoTransport, Noop, NoopNewton, DT, NZ,
};
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, LayoutBuilder, SpeciesMajor, State};
use spyres_next_engine::{Component, Components, Engine, Recipe, StepOutcome};
use spyres_next_num::{BlockTridiagonal, CostCounters, Exact, MathPolicy};

#[derive(Debug, Default)]
struct Trace {
    prepare_zones: Vec<usize>,
    tries: Vec<(usize, f64)>,
    reject_count: usize,
    reject_flag_after_rollback: bool,
}

#[derive(Debug)]
struct SplitOnceMesh {
    split_done: bool,
}

impl SplitOnceMesh {
    const fn new() -> Self {
        Self { split_done: false }
    }
}

impl Component for SplitOnceMesh {
    fn name(&self) -> &'static str {
        "split-once-mesh"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Remap]
    }
}

impl<P: MathPolicy> RowContributor<P> for SplitOnceMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for SplitOnceMesh {
    fn plan(
        &mut self,
        state: &State,
        _budget: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        if self.split_done {
            return Ok(None);
        }
        self.split_done = true;
        let mut dm = Vec::with_capacity(state.n_zones() + 1);
        dm.push(state.dm[0] * 0.5);
        dm.push(state.dm[0] * 0.5);
        dm.extend_from_slice(&state.dm[1..]);
        Ok(Some(MeshPlan { dm }))
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        let nz = plan.dm.len();
        let mut x = SpeciesMajor::zeros(from.x.n_species(), nz);
        for s in 0..from.x.n_species() {
            let dst = x.species_mut(s);
            dst[0] = from.x.get(s, 0);
            dst[1] = from.x.get(s, 0);
            for k in 1..from.n_zones() {
                dst[k + 1] = from.x.get(s, k);
            }
        }
        let dup_first = |src: &[f64]| {
            let mut out = Vec::with_capacity(nz);
            out.push(src[0]);
            out.push(src[0]);
            out.extend_from_slice(&src[1..]);
            out
        };
        to.clone_from(from);
        to.dm.clone_from(&plan.dm);
        to.ln_rho = dup_first(&from.ln_rho);
        to.ln_t = dup_first(&from.ln_t);
        to.ln_r = dup_first(&from.ln_r);
        to.lum = dup_first(&from.lum);
        to.x = x;
        Ok(EstimatorTerm::zero(ErrorSource::Remap))
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }
}

#[derive(Debug)]
struct TracePhysics {
    inner: IdentityPhysics,
    trace: Rc<RefCell<Trace>>,
    rejected: bool,
}

impl TracePhysics {
    fn new(inner: IdentityPhysics, trace: &Rc<RefCell<Trace>>) -> Self {
        Self {
            inner,
            trace: Rc::clone(trace),
            rejected: false,
        }
    }
}

impl Component for TracePhysics {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn on_reject(&mut self) {
        self.rejected = true;
        self.trace.borrow_mut().reject_count += 1;
    }

    fn snapshot(&self) -> Vec<f64> {
        vec![f64::from(u8::from(self.rejected))]
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        if let Some(&v) = data.first() {
            self.rejected = v != 0.0;
        }
        Ok(())
    }
}

impl RowContributor<Exact> for TracePhysics {
    type Scratch = ();

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        <IdentityPhysics as RowContributor<Exact>>::declare(&self.inner, layout)
    }

    fn prepare_structure(
        &mut self,
        start: &State,
        trial: &State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        {
            let mut t = self.trace.borrow_mut();
            t.tries.push((start.n_zones(), dt));
            if t.tries.len() == 2 {
                t.reject_flag_after_rollback = self.rejected;
            }
        }
        <IdentityPhysics as RowContributor<Exact>>::prepare_structure(
            &mut self.inner,
            start,
            trial,
            products,
            dt,
            work,
        )
    }

    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut (),
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        <IdentityPhysics as RowContributor<Exact>>::prepare_iterate(
            &self.inner,
            ctx,
            scratch,
            work,
        )
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        scratch: &mut (),
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        <IdentityPhysics as RowContributor<Exact>>::residual(
            &self.inner,
            ctx,
            x,
            f,
            scratch,
            work,
        )
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        jac: &mut BlockTridiagonal,
        scratch: &mut (),
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        <IdentityPhysics as RowContributor<Exact>>::jacobian(
            &self.inner,
            ctx,
            x,
            jac,
            scratch,
            work,
        )
    }
}

impl Physics<Exact> for TracePhysics {
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.trace.borrow_mut().prepare_zones.push(state.n_zones());
        <IdentityPhysics as Physics<Exact>>::prepare(
            &mut self.inner,
            state,
            derived,
            work,
        )
    }
}

struct RemeshRetryRecipe;

impl Recipe<Exact> for RemeshRetryRecipe {
    const NAME: &'static str = "remesh-retry";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = TracePhysics;
    type Mesh = SplitOnceMesh;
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

fn build_engine(
    restore_mesh_on_retry: bool,
) -> (
    Engine<Exact, RemeshRetryRecipe, NoExtras>,
    Rc<RefCell<Trace>>,
) {
    let trace = Rc::new(RefCell::new(Trace::default()));
    let base = components::<Exact>(1, Fidelity::Full);
    let c = Components {
        eos: base.eos,
        opacity: base.opacity,
        neutrino: base.neutrino,
        physics: TracePhysics::new(base.physics, &trace),
        mesh: SplitOnceMesh::new(),
        integrator: base.integrator,
        controller: base.controller,
        limits: base.limits,
        events: base.events,
        linear: base.linear,
        newton: base.newton,
        splitting: base.splitting,
        burn: base.burn,
        transport: base.transport,
    };
    let shares = vec![
        (ErrorSource::Time, 0.7),
        (ErrorSource::Newton, 0.2),
        (ErrorSource::Remap, 0.1),
    ];
    let mut engine = Engine::new(
        c,
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, shares),
    )
    .expect("remesh-retry engine builds");
    engine.set_restore_mesh_on_retry(restore_mesh_on_retry);
    (engine, trace)
}

#[test]
fn retry_after_remesh_restores_pre_remesh_mesh_when_enabled() {
    let (mut engine, trace) = build_engine(true);
    let outcome = engine.step().expect("step succeeds after one retry");
    assert!(matches!(outcome, StepOutcome::Accepted { .. }));
    assert_eq!(engine.retries().total(), 1);
    assert_eq!(engine.state().n_zones(), NZ);
    assert!(engine.remeshed_start().is_none());

    let t = trace.borrow();
    assert_eq!(t.prepare_zones, vec![NZ + 1, NZ]);
    assert_eq!(t.tries, vec![(NZ + 1, DT), (NZ, DT * 0.5)]);
    assert_eq!(t.reject_count, 1);
    assert!(t.reject_flag_after_rollback);
}

#[test]
fn retry_after_remesh_keeps_remeshed_mesh_when_disabled() {
    let (mut engine, trace) = build_engine(false);
    let outcome = engine.step().expect("step succeeds after one retry");
    assert!(matches!(outcome, StepOutcome::Accepted { .. }));
    assert_eq!(engine.retries().total(), 1);
    assert_eq!(engine.state().n_zones(), NZ + 1);
    assert!(engine.remeshed_start().is_some());

    let t = trace.borrow();
    assert_eq!(t.prepare_zones, vec![NZ + 1]);
    assert_eq!(t.tries, vec![(NZ + 1, DT), (NZ + 1, DT * 0.5)]);
    assert_eq!(t.reject_count, 1);
    assert!(t.reject_flag_after_rollback);
}
