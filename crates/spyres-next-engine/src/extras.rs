// SPDX-License-Identifier: GPL-3.0-or-later
//! User extras: the `v0.2.0` extras contract (`#2002`) as the `spyres`
//! engine calls it, with static dispatch.
//!
//! Three hook classes: per-zone pure hooks called inside the residual
//! (generic over the scalar so they can supply derivatives), step hooks
//! that return an action, and declared writes applied between steps.
//! Undeclared writes are impossible because hooks receive only read-only
//! views.

use spyres_next_num::Real;

use crate::kernel::ZoneSample;
use crate::state::{Derived, State};

/// What a step hook asks the engine to do.
#[derive(Debug, Clone, PartialEq)]
pub enum HookAction {
    /// Carry on.
    Continue,
    /// Reject the try and retry with the step multiplied by `dt_factor`
    /// (in `(0, 1)`).
    Reject {
        /// Step multiplier.
        dt_factor: f64,
    },
    /// Stop the run after this step, with a reason for the run record.
    Terminate {
        /// Termination reason.
        reason: String,
    },
}

/// Read-only view given to step hooks.
#[derive(Debug, Clone, Copy)]
pub struct StepView<'a> {
    /// The state (start of step for `start_step`, trial for `check_model`).
    pub state: &'a State,
    /// Shared microphysics of that state.
    pub derived: &'a Derived,
    /// Shared products of the last try (empty at `start_step` of a step
    /// whose previous try wrote none).
    pub products: &'a crate::products::StepProducts,
    /// The step being attempted (s).
    pub dt: f64,
}

/// A state field a hook writes between steps, named as in the `v0.2.0`
/// fields table; each declared write is recorded in the run record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredWrite {
    /// Field name.
    pub field: &'static str,
}

/// User extras. Every hook has a default that does nothing.
pub trait Extras {
    /// Extra specific heating (erg g^-1 s^-1) in a zone, evaluated inside
    /// the residual. `None` means no extra heating. A hook that is not
    /// smooth in the unknowns should return a lagged value; the physics
    /// component then registers it as a lagged term.
    fn extra_heat<R: Real>(&self, zone: &ZoneSample<R>) -> Option<R> {
        let _ = zone;
        None
    }

    /// Whether [`Extras::extra_heat`] can return a value. `false` promises
    /// it always returns `None`, so the rows can be assembled without the
    /// extras, on the thread pool (`#2225`).
    fn has_extra_heat(&self) -> bool {
        true
    }

    /// Called once before each step.
    fn start_step(&mut self, view: &StepView<'_>) -> HookAction {
        let _ = view;
        HookAction::Continue
    }

    /// Called on each try that the controller would accept.
    fn check_model(&mut self, view: &StepView<'_>) -> HookAction {
        let _ = view;
        HookAction::Continue
    }

    /// Fields this extras set writes between steps.
    fn declared_writes(&self) -> &[DeclaredWrite] {
        &[]
    }
}

/// No extras.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoExtras;

impl Extras for NoExtras {
    fn has_extra_heat(&self) -> bool {
        false
    }
}
