// SPDX-License-Identifier: GPL-3.0-or-later
//! The static recipe: one implementation per component, chosen at compile
//! time.
//!
//! A bake-off between two methods is two recipe types that differ in one
//! associated type; the engine, the counters and the error budget are the
//! same code for both. A recipe is generic over the math policy, so one
//! recipe definition yields both the `exact` and the `fast` engine.

use spyres_next_num::{BlockTridiagonalSolver, MathPolicy};

use crate::budget::ErrorSource;
use crate::burn::BurnCoupling;
use crate::dial::Fidelity;
use crate::mesh::Mesh;
use crate::micro::{Eos, Neutrino, Opacity, Provider};
use crate::newton::Newton;
use crate::physics::Physics;
use crate::split::Splitting;
use crate::state::State;
use crate::time::{Controller, EventLocator, Integrator, TimestepLimits};
use crate::transport::Transport;

/// What every component tells the engine about itself.
pub trait Component {
    /// Name recorded in the run record and in errors.
    fn name(&self) -> &'static str;

    /// Highest fidelity this implementation may run at. A model
    /// approximation returns `Reduced` or `Low`, and the engine refuses to
    /// start when the run's fidelity is higher.
    fn max_fidelity(&self) -> Fidelity {
        Fidelity::Full
    }

    /// The error sources this component estimates. The engine refuses to
    /// start when one of them has no share in the error budget.
    fn error_sources(&self) -> &'static [ErrorSource] {
        &[]
    }

    /// Called after the engine commits an accepted step, with the new
    /// accepted state, for a component that keeps history between steps
    /// (a predictor, a controller's error history, a lagged field). The
    /// default does nothing.
    fn on_accept(&mut self, _accepted: &State) {}

    /// Called after a remesh changed the number or the identity of the
    /// zones, before the step's preparation: a component that keeps
    /// per-zone memory between steps drops it or remaps it here. The
    /// engine itself refreshes the shared microphysics on the new mesh,
    /// drops the held factorization and remaps its past solutions
    /// ([`crate::mesh::Mesh::remap_vector`]). A mass change keeps the zones
    /// and does not call this. The default does nothing.
    fn on_remesh(&mut self) {}

    /// Called after the engine rolls back a try that was not accepted, so a
    /// component that changed its own state during the try can return to
    /// where the step began. The default does nothing.
    fn on_reject(&mut self) {}

    /// Called when the driver abandons a try to run the same step again
    /// with the same length ([`crate::engine::Engine::repeat_try`], MESA's
    /// `prepare_to_redo`). A redo is not a rejection: a component whose
    /// [`Component::on_reject`] also records that a retry happened (such as
    /// a retry hold on the step limits) keeps only the clean-up here. The
    /// default is [`Component::on_reject`].
    fn on_redo(&mut self) {
        self.on_reject();
    }

    /// The component's internal state between steps, for a checkpoint
    /// (restart photo), as plain numbers the component documents. The
    /// default, for a component that keeps none, is empty.
    fn snapshot(&self) -> Vec<f64> {
        Vec::new()
    }

    /// Restores what [`Component::snapshot`] returned.
    ///
    /// # Errors
    ///
    /// Returns a message when `data` is not a snapshot of this component.
    /// The default accepts only the empty snapshot.
    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        if data.is_empty() {
            Ok(())
        } else {
            Err(format!("{} keeps no snapshot", self.name()))
        }
    }
}

/// A recipe: the component types of one engine configuration, in one flat
/// list of fourteen slots (RFC Q10: no sub-recipes until the bake-offs show
/// which slots change together).
///
/// The shared microphysics providers (EOS, opacity, neutrinos) are named
/// here because several components read them; providers used by one
/// component only (rates and network for burning, atmosphere for the
/// surface, diffusion coefficients for transport) are type parameters of
/// that component.
pub trait Recipe<P: MathPolicy> {
    /// Recipe name for the run record and the experiment ledger.
    const NAME: &'static str;

    /// Equation of state.
    type Eos: Eos<P>;
    /// Opacity.
    type Opacity: Opacity<P>;
    /// Neutrino losses.
    type Neutrino: Neutrino<P>;
    /// Structure equations.
    type Physics: Physics<P>;
    /// Mesh strategy.
    type Mesh: Mesh<P>;
    /// Time integrator.
    type Integrator: Integrator;
    /// Step-size controller.
    type Controller: Controller;
    /// Step-size limits that are not error estimates (RFC Q7).
    type Limits: TimestepLimits<P>;
    /// Event locator.
    type Events: EventLocator;
    /// Linear solver.
    type Linear: BlockTridiagonalSolver;
    /// Nonlinear solver.
    type Newton: Newton<Self::Linear>;
    /// Operator-splitting scheme.
    type Splitting: Splitting;
    /// Burn coupling.
    type Burn: BurnCoupling<P>;
    /// Transport.
    type Transport: Transport<P>;
}

/// One value of each component type of recipe `R`.
#[derive(Debug)]
pub struct Components<P: MathPolicy, R: Recipe<P>> {
    /// Equation of state.
    pub eos: R::Eos,
    /// Opacity.
    pub opacity: R::Opacity,
    /// Neutrino losses.
    pub neutrino: R::Neutrino,
    /// Structure equations.
    pub physics: R::Physics,
    /// Mesh strategy.
    pub mesh: R::Mesh,
    /// Time integrator.
    pub integrator: R::Integrator,
    /// Step-size controller.
    pub controller: R::Controller,
    /// Step-size limits.
    pub limits: R::Limits,
    /// Event locator.
    pub events: R::Events,
    /// Linear solver.
    pub linear: R::Linear,
    /// Nonlinear solver.
    pub newton: R::Newton,
    /// Operator-splitting scheme.
    pub splitting: R::Splitting,
    /// Burn coupling.
    pub burn: R::Burn,
    /// Transport.
    pub transport: R::Transport,
}

impl<P: MathPolicy, R: Recipe<P>> Components<P, R> {
    /// Name, highest fidelity and error sources of every component, for
    /// validation and the run record.
    pub fn inventory(
        &self,
    ) -> Vec<(&'static str, Fidelity, &'static [ErrorSource])> {
        let c =
            |x: &dyn Component| (x.name(), x.max_fidelity(), x.error_sources());
        let p = |name: &'static str, f: Fidelity| (name, f, &[][..]);
        vec![
            p(
                Provider::<P>::name(&self.eos),
                Provider::<P>::max_fidelity(&self.eos),
            ),
            p(
                Provider::<P>::name(&self.opacity),
                Provider::<P>::max_fidelity(&self.opacity),
            ),
            p(
                Provider::<P>::name(&self.neutrino),
                Provider::<P>::max_fidelity(&self.neutrino),
            ),
            c(&self.physics),
            c(&self.mesh),
            c(&self.integrator),
            c(&self.controller),
            c(&self.limits),
            c(&self.events),
            c(&self.newton),
            c(&self.splitting),
            c(&self.burn),
            c(&self.transport),
        ]
    }
}
