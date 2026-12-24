// SPDX-License-Identifier: GPL-3.0-or-later
//! The mesh component (prototype `P-MESH`).
//!
//! Three arms share this interface: remesh on demand (plan and remap only
//! when a mesh-function defect exceeds its threshold), a mesh that moves
//! between steps, and mesh equations inside the Newton solve (declared
//! through [`RowContributor`]).

use spyres_next_num::CostCounters;

use crate::assembly::RowContributor;
use crate::budget::{ErrorBudget, EstimatorTerm};
use crate::error::EngineError;
use crate::recipe::Component;
use crate::state::State;

/// A new mesh: target cell masses, surface first.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshPlan {
    /// Cell masses of the new mesh (g); they sum to the old total mass.
    pub dm: Vec<f64>,
}

/// A mesh strategy (prototype `P-MESH`: `RemeshOnDemand`,
/// `MovingBetweenSteps`, `InNewton`).
///
/// Contract: `remap` conserves total mass, the mass of every species,
/// total energy and angular momentum to round-off, and is monotone (no new
/// extrema in conserved cell averages). It writes a complete state.
/// `estimate` reports the remap and spatial truncation error of the last
/// step ([`crate::budget::ErrorSource::Remap`] or `Mesh`).
pub trait Mesh: Component + RowContributor {
    /// Decides before a step whether to remesh, and to what.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when no valid mesh can be planned.
    fn plan(
        &mut self,
        state: &State,
        budget: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError>;

    /// Remaps `from` onto `plan`, writing the result into `to`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the remap fails (for example an EOS
    /// inversion for temperature).
    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        work: &mut CostCounters,
    ) -> Result<(), EngineError>;

    /// Error estimate of the last step.
    fn estimate(&self) -> EstimatorTerm;
}
