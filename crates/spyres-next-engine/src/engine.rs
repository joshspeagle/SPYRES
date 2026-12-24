// SPDX-License-Identifier: GPL-3.0-or-later
//! The step driver: one generic engine over a recipe, extras and a math
//! policy.
//!
//! This is the skeleton every prototype plugs into (`I0.11` builds the toy
//! star on it). Data flow of one step:
//!
//! 1. start-of-step hook;
//! 2. mesh plan and conservative remap, if the mesh asks;
//! 3. per-step preparation: physics (regime tags, boundaries, lagged
//!    terms) and burn regimes;
//! 4. tries, each from a fresh copy of the accepted state: the split
//!    sequence runs transport and burn half-steps and the structure solve,
//!    which runs one Newton solve per integrator stage over the system
//!    assembled from every row contributor, with microphysics refreshed at
//!    each iterate;
//! 5. the error budget assesses every estimate of the try; the controller
//!    accepts or rejects; an event inside the step shortens it; the
//!    check-model hook may reject or terminate;
//! 6. acceptance swaps the double buffer.

use std::marker::PhantomData;

use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, MathPolicy,
    WorkEvent,
};

use crate::assembly::{AssemblyCtx, RowContributor};
use crate::budget::{Assessment, ErrorBudget, ErrorSource, EstimatorTerm};
use crate::burn::BurnCoupling;
use crate::dial::Dials;
use crate::error::{ConfigError, EngineError, MicroError, SolveError};
use crate::extras::{Extras, HookAction, StepView};
use crate::mesh::Mesh;
use crate::micro::{Provider, ThermoBatch};
use crate::newton::{Newton, NonlinearSystem};
use crate::physics::Physics;
use crate::recipe::{Components, Recipe};
use crate::split::{SplitOp, Splitting};
use crate::state::{Derived, DoubleBuffer, Layout, LayoutBuilder, State};
use crate::time::{
    Controller, EventLocator, Integrator, Rails, StageCoefficients,
    StepDecision,
};
use crate::transport::{Transport, TransportMode};

/// Mass and charge numbers of one species, in state order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nuclide {
    /// Mass number `A` (dimensionless).
    pub a: f64,
    /// Charge number `Z` (dimensionless).
    pub z: f64,
}

/// Engine-level settings, resolved from the configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSettings {
    /// Accuracy and fidelity.
    pub dials: Dials,
    /// Total tolerance at accuracy `1` (dimensionless).
    pub base_tolerance: f64,
    /// Each error source's share of the total.
    pub shares: Vec<(ErrorSource, f64)>,
    /// Time-step rails.
    pub rails: Rails,
    /// Tries per step before the run fails.
    pub max_tries: u32,
    /// Species of the network, in composition order.
    pub species: Vec<Nuclide>,
}

/// Result of one call to [`Engine::step`].
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    /// A step was accepted.
    Accepted {
        /// Step taken (s).
        dt: f64,
        /// Step to attempt next (s).
        next_dt: f64,
        /// The budget assessment of the accepted try.
        assessment: Assessment,
    },
    /// A hook ended the run (after accepting the step, if one was taken).
    Terminated {
        /// The hook's reason.
        reason: String,
    },
}

struct MicroScratch<P: MathPolicy, R: Recipe<P>> {
    batch: ThermoBatch,
    eos: <R::Eos as Provider<P>>::Hints,
    opacity: <R::Opacity as Provider<P>>::Hints,
    neutrino: <R::Neutrino as Provider<P>>::Hints,
}

impl<P: MathPolicy, R: Recipe<P>> MicroScratch<P, R> {
    fn new() -> Self {
        Self {
            batch: ThermoBatch::default(),
            eos: Default::default(),
            opacity: Default::default(),
            neutrino: Default::default(),
        }
    }
}

struct Micro<'a, P: MathPolicy, R: Recipe<P>> {
    eos: &'a R::Eos,
    opacity: &'a R::Opacity,
    neutrino: &'a R::Neutrino,
    species: &'a [Nuclide],
}

impl<P: MathPolicy, R: Recipe<P>> Micro<'_, P, R> {
    /// Evaluates the shared providers on `state` into `derived`. The whole
    /// star is one batch for now; chunked and fused passes are an open
    /// question of the RFC.
    fn refresh(
        &self,
        scratch: &mut MicroScratch<P, R>,
        state: &State,
        derived: &mut Derived,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let nz = state.n_zones();
        let b = &mut scratch.batch;
        b.first_zone = 0;
        b.ln_rho.clone_from(&state.ln_rho);
        b.ln_t.clone_from(&state.ln_t);
        b.x.clone_from(&state.x);
        b.abar.resize(nz, 0.0);
        b.zbar.resize(nz, 0.0);
        for k in 0..nz {
            let (mut inv_a, mut z_over_a) = (0.0, 0.0);
            for (s, n) in self.species.iter().enumerate() {
                let x = state.x.get(s, k);
                inv_a += x / n.a;
                z_over_a += x * n.z / n.a;
            }
            if inv_a.is_nan() || inv_a <= 0.0 {
                return Err(MicroError::OutOfDomain {
                    provider: "composition",
                    zone: k,
                });
            }
            b.abar[k] = 1.0 / inv_a;
            b.zbar[k] = z_over_a / inv_a;
        }
        self.eos
            .eval_batch(b, &mut derived.eos, &mut scratch.eos, work)?;
        self.opacity.eval_batch(
            b,
            &mut derived.kap,
            &mut scratch.opacity,
            work,
        )?;
        self.neutrino.eval_batch(
            b,
            &mut derived.neu,
            &mut scratch.neutrino,
            work,
        )?;
        derived.versions.0.resize(nz, 0);
        for k in 0..nz {
            derived.versions.bump(k);
        }
        Ok(())
    }
}

/// The nonlinear system of one integrator stage, assembled from the
/// recipe's row contributors.
struct StageSystem<'a, P: MathPolicy, R: Recipe<P>, E: Extras> {
    layout: &'a Layout,
    start: &'a State,
    trial: &'a mut State,
    derived: &'a mut Derived,
    micro: Micro<'a, P, R>,
    scratch: &'a mut MicroScratch<P, R>,
    physics: &'a R::Physics,
    mesh: &'a R::Mesh,
    burn: &'a R::Burn,
    transport: Option<&'a R::Transport>,
    integrator: &'a R::Integrator,
    stage: &'a StageCoefficients,
    history: &'a [Vec<f64>],
    dt: f64,
    extras: &'a E,
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> StageSystem<'_, P, R, E> {
    fn at_iterate(
        &mut self,
        x: &[f64],
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.layout
            .scatter(x, self.trial)
            .map_err(|_| SolveError::Shape {
                expected: self.trial.n_zones() * self.layout.block_size(),
                got: x.len(),
            })?;
        self.micro
            .refresh(self.scratch, self.trial, self.derived, work)?;
        Ok(())
    }

    fn ctx(&self) -> AssemblyCtx<'_, E> {
        AssemblyCtx {
            layout: self.layout,
            start: self.start,
            trial: self.trial,
            derived: self.derived,
            stage: self.stage,
            history: self.history,
            dt: self.dt,
            extras: self.extras,
        }
    }
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> NonlinearSystem
    for StageSystem<'_, P, R, E>
{
    fn layout(&self) -> &Layout {
        self.layout
    }

    fn n_zones(&self) -> usize {
        self.trial.n_zones()
    }

    fn residual(
        &mut self,
        x: &[f64],
        f: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.at_iterate(x, work)?;
        f.fill(0.0);
        let ctx = self.ctx();
        self.physics.residual(&ctx, x, f, work)?;
        if let Some(t) = self.transport {
            t.residual(&ctx, x, f, work)?;
        }
        self.mesh.residual(&ctx, x, f, work)?;
        self.burn.residual(&ctx, x, f, work)
    }

    fn jacobian(
        &mut self,
        x: &[f64],
        jac: &mut BlockTridiagonal,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.at_iterate(x, work)?;
        let ctx = self.ctx();
        self.physics.jacobian(&ctx, x, jac, work)?;
        if let Some(t) = self.transport {
            t.jacobian(&ctx, x, jac, work)?;
        }
        self.mesh.jacobian(&ctx, x, jac, work)?;
        self.burn.jacobian(&ctx, x, jac, work)?;
        // Identity rows on padding keep the padded system non-singular.
        let (nv, nb) = (self.layout.n_vars(), self.layout.block_size());
        for k in 0..jac.n_zones() {
            for i in nv..nb {
                let idx = jac.index(k, i, i);
                jac.diag[idx] = 1.0;
            }
        }
        Ok(())
    }

    fn weights(&self, x: &[f64], w: &mut [f64]) {
        self.integrator.weights(self.layout, x, w);
    }
}

/// The `spyres` engine for recipe `R`, extras `E` and math policy `P`.
pub struct Engine<P: MathPolicy, R: Recipe<P>, E: Extras> {
    components: Components<P, R>,
    extras: E,
    state: DoubleBuffer<State>,
    derived: Derived,
    scratch: MicroScratch<P, R>,
    layout: Layout,
    budget: ErrorBudget,
    rails: Rails,
    dials: Dials,
    species: Vec<Nuclide>,
    max_tries: u32,
    work: CostCounters,
    wasted: CostCounters,
    _policy: PhantomData<P>,
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> Engine<P, R, E> {
    /// Builds an engine, refusing configurations it cannot honour.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] when the state is invalid, a
    /// component may not run at the requested fidelity, a component's error
    /// source has no budget share, the species list does not match the
    /// state, or the layout cannot be built; [`EngineError::Micro`] when the
    /// initial microphysics evaluation fails.
    pub fn new(
        components: Components<P, R>,
        extras: E,
        initial: State,
        settings: EngineSettings,
    ) -> Result<Self, EngineError> {
        initial.validate()?;
        if settings.species.len() != initial.x.n_species() {
            return Err(ConfigError::InvalidState(format!(
                "{} species named for {} in the state",
                settings.species.len(),
                initial.x.n_species()
            ))
            .into());
        }
        let budget = ErrorBudget::new(
            settings.base_tolerance,
            settings.dials.accuracy,
            &settings.shares,
        )?;
        for (name, allowed, sources) in components.inventory() {
            if settings.dials.fidelity > allowed {
                return Err(ConfigError::Fidelity {
                    component: name,
                    allowed,
                    requested: settings.dials.fidelity,
                }
                .into());
            }
            if let Some(s) =
                sources.iter().find(|s| budget.tolerance(**s) <= 0.0)
            {
                return Err(ConfigError::Budget(format!(
                    "{name} estimates {s:?}, which has no share"
                ))
                .into());
            }
        }
        let layout = Self::build_layout(&components)?;
        let mut probe = vec![0.0; initial.n_zones() * layout.block_size()];
        layout.gather(&initial, &mut probe)?;
        let mut engine = Self {
            components,
            extras,
            state: DoubleBuffer::new(initial),
            derived: Derived::default(),
            scratch: MicroScratch::new(),
            layout,
            budget,
            rails: settings.rails,
            dials: settings.dials,
            species: settings.species,
            max_tries: settings.max_tries,
            work: CostCounters::default(),
            wasted: CostCounters::default(),
            _policy: PhantomData,
        };
        engine.refresh_current()?;
        Ok(engine)
    }

    fn build_layout(c: &Components<P, R>) -> Result<Layout, ConfigError> {
        let mut b = LayoutBuilder::default();
        c.physics.declare(&mut b)?;
        if c.transport.mode() == TransportMode::InNewton {
            c.transport.declare(&mut b)?;
        }
        c.mesh.declare(&mut b)?;
        c.burn.declare(&mut b)?;
        Ok(b.build(|n| c.linear.block_size(n)))
    }

    fn refresh_current(&mut self) -> Result<(), MicroError> {
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        micro.refresh(
            &mut self.scratch,
            self.state.current(),
            &mut self.derived,
            &mut self.work,
        )
    }

    fn refresh_trial(&mut self) -> Result<(), MicroError> {
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        micro.refresh(
            &mut self.scratch,
            self.state.trial(),
            &mut self.derived,
            &mut self.work,
        )
    }

    /// The accepted state.
    pub fn state(&self) -> &State {
        self.state.current()
    }

    /// Work counters so far.
    pub const fn work(&self) -> &CostCounters {
        &self.work
    }

    /// The part of [`Engine::work`] done in tries that were not accepted
    /// (rejected by the controller, event locator or a hook, or ended by a
    /// failed solve). Work lost to an unrecoverable error is not included.
    /// See [`CostCounters::wasted_fraction`].
    pub const fn wasted_work(&self) -> &CostCounters {
        &self.wasted
    }

    /// The dials this engine runs at.
    pub const fn dials(&self) -> Dials {
        self.dials
    }

    /// The unknown layout built from the recipe.
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Takes one step.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a component fails outside a recoverable
    /// solve, the step size falls below the minimum rail, or no try is
    /// accepted within the try limit.
    pub fn step(&mut self) -> Result<StepOutcome, EngineError> {
        let mut dt = self.state.current().dt;
        let view = StepView {
            state: self.state.current(),
            derived: &self.derived,
            dt,
        };
        match self.extras.start_step(&view) {
            HookAction::Continue => {}
            HookAction::Reject { dt_factor } => dt *= dt_factor,
            HookAction::Terminate { reason } => {
                return Ok(StepOutcome::Terminated { reason })
            }
        }
        self.remesh_if_needed()?;
        let c = &mut self.components;
        c.physics.prepare(
            self.state.current(),
            &self.derived,
            &mut self.work,
        )?;
        c.burn.prepare(self.state.current(), &self.derived)?;
        for _ in 0..self.max_tries {
            let mark = self.work;
            self.work.record(WorkEvent::Try, 1);
            self.state.reset_trial();
            match self.attempt(dt) {
                Ok(terms) => match self.judge(dt, &terms) {
                    Judgement::Accept(outcome) => return Ok(outcome),
                    Judgement::Retry(next) => {
                        self.wasted.accumulate(&self.work.since(&mark));
                        dt = next;
                    }
                },
                Err(EngineError::Solve(e)) => {
                    self.wasted.accumulate(&self.work.since(&mark));
                    dt = self.components.controller.on_failure(
                        dt,
                        &e,
                        &self.rails,
                    );
                }
                Err(e) => return Err(e),
            }
            if dt < self.rails.min_dt {
                return Err(EngineError::TimeStepTooSmall {
                    dt,
                    min_dt: self.rails.min_dt,
                });
            }
        }
        Err(EngineError::TooManyTries {
            tries: self.max_tries,
            dt,
        })
    }

    fn remesh_if_needed(&mut self) -> Result<(), EngineError> {
        let c = &mut self.components;
        if let Some(plan) = c.mesh.plan(self.state.current(), &self.budget)? {
            let (cur, trial) = self.state.split();
            c.mesh.remap(&plan, cur, trial, &mut self.work)?;
            trial.validate()?;
            self.state.accept();
            c.newton.invalidate();
            self.refresh_current()?;
        }
        Ok(())
    }

    /// Runs the split sequence of one try and collects its estimates.
    fn attempt(&mut self, dt: f64) -> Result<Vec<EstimatorTerm>, EngineError> {
        let mut terms = Vec::new();
        let stages = self.components.splitting.stages().to_vec();
        for stage in stages {
            let h = stage.fraction * dt;
            match stage.op {
                SplitOp::Transport => {
                    let (_, trial) = self.state.split();
                    self.components.transport.split_step(
                        trial,
                        &self.derived,
                        h,
                        &mut self.work,
                    )?;
                }
                SplitOp::Burn => {
                    let (_, trial) = self.state.split();
                    self.components.burn.split_step(
                        trial,
                        h,
                        &mut self.work,
                    )?;
                }
                SplitOp::Structure => self.structure_solve(h, &mut terms)?,
            }
        }
        let c = &self.components;
        terms.extend([
            c.splitting.estimate(),
            c.transport.estimate(),
            c.burn.estimate(),
            c.mesh.estimate(),
        ]);
        self.refresh_trial()?;
        Ok(terms)
    }

    /// One Newton solve per integrator stage over the assembled system.
    fn structure_solve(
        &mut self,
        dt: f64,
        terms: &mut Vec<EstimatorTerm>,
    ) -> Result<(), EngineError> {
        let Self {
            components,
            state,
            derived,
            scratch,
            layout,
            budget,
            extras,
            species,
            work,
            ..
        } = self;
        let Components {
            eos,
            opacity,
            neutrino,
            physics,
            mesh,
            integrator,
            linear,
            newton,
            burn,
            transport,
            ..
        } = components;
        let (layout, budget, extras, species) =
            (&*layout, &*budget, &*extras, &species[..]);
        let (physics, mesh, burn, integrator) =
            (&*physics, &*mesh, &*burn, &*integrator);
        let (start, trial) = state.split();
        let n = trial.n_zones() * layout.block_size();
        let mut history = Vec::with_capacity(integrator.n_stages() + 1);
        let mut x = vec![0.0; n];
        layout.gather(trial, &mut x)?;
        history.push(x.clone());
        let coupled_transport = (transport.mode() == TransportMode::InNewton)
            .then_some(&*transport);
        for i in 0..integrator.n_stages() {
            let stage = integrator.stage(i);
            let outcome = {
                let mut system = StageSystem::<P, R, E> {
                    layout,
                    start,
                    trial: &mut *trial,
                    derived: &mut *derived,
                    micro: Micro {
                        eos: &*eos,
                        opacity: &*opacity,
                        neutrino: &*neutrino,
                        species,
                    },
                    scratch: &mut *scratch,
                    physics,
                    mesh,
                    burn,
                    transport: coupled_transport,
                    integrator,
                    stage: &stage,
                    history: &history,
                    dt,
                    extras,
                };
                newton.solve(
                    &mut system,
                    linear,
                    &mut x,
                    budget.tolerance(ErrorSource::Newton),
                    work,
                )?
            };
            terms.push(outcome.error);
            history.push(x.clone());
        }
        layout.scatter(&x, trial)?;
        let mut w = vec![0.0; n];
        integrator.weights(layout, &x, &mut w);
        terms.push(integrator.estimate(&history, &w, dt));
        Ok(())
    }

    /// Applies the budget, controller, event locator and check-model hook
    /// to a completed try.
    fn judge(&mut self, dt: f64, terms: &[EstimatorTerm]) -> Judgement {
        let assessment = self.budget.assess(terms);
        let c = &mut self.components;
        let order = c.integrator.order();
        let next_dt =
            match c.controller.decide(dt, &assessment, order, &self.rails) {
                StepDecision::Accept { next_dt } => next_dt,
                StepDecision::Reject { retry_dt } => {
                    return Judgement::Retry(retry_dt)
                }
            };
        if let Some(hit) =
            c.events.locate(self.state.current(), self.state.trial())
        {
            if hit.fraction > 0.0 && hit.fraction < 1.0 {
                return Judgement::Retry(dt * hit.fraction);
            }
        }
        let view = StepView {
            state: self.state.trial(),
            derived: &self.derived,
            dt,
        };
        let terminate = match self.extras.check_model(&view) {
            HookAction::Continue => None,
            HookAction::Reject { dt_factor } => {
                return Judgement::Retry(dt * dt_factor)
            }
            HookAction::Terminate { reason } => Some(reason),
        };
        let next_dt = self.rails.clamp(next_dt, dt);
        let (_, trial) = self.state.split();
        trial.age += dt;
        trial.dt = next_dt;
        trial.model_number += 1;
        self.state.accept();
        self.work.record(WorkEvent::Step, 1);
        Judgement::Accept(match terminate {
            Some(reason) => StepOutcome::Terminated { reason },
            None => StepOutcome::Accepted {
                dt,
                next_dt,
                assessment,
            },
        })
    }
}

enum Judgement {
    Accept(StepOutcome),
    Retry(f64),
}
