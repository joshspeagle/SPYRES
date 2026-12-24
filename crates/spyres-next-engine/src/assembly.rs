// SPDX-License-Identifier: GPL-3.0-or-later
//! Assembly of the global Newton system from component contributions.
//!
//! The residual and Jacobian of one implicit stage are sums of
//! contributions: structure and energy rows from the physics component,
//! transport rows when transport is coupled, mesh rows when the mesh is
//! solved inside Newton, and burning rows in coupled zones. Each component
//! implements [`RowContributor`] and adds its terms; the engine zeroes the
//! system, refreshes microphysics at the iterate, and calls every
//! contributor in recipe order. Which derivative carrier a component uses
//! to form its Jacobian blocks is internal to it (`P-KERN` decides).

use spyres_next_num::{BlockTridiagonal, CostCounters};

use crate::error::{ConfigError, SolveError};
use crate::extras::Extras;
use crate::state::{Derived, Layout, LayoutBuilder, State};
use crate::time::StageCoefficients;

/// Read-only context of one residual or Jacobian evaluation.
#[derive(Debug)]
pub struct AssemblyCtx<'a, E: Extras> {
    /// Unknown layout; `x`, `f` and the Jacobian follow it.
    pub layout: &'a Layout,
    /// The state at the start of the step (`t_n`), for time differences.
    pub start: &'a State,
    /// The trial state at the current iterate (already scattered from `x`).
    pub trial: &'a State,
    /// Shared microphysics at the current iterate.
    pub derived: &'a Derived,
    /// Time-discretisation coefficients of this stage.
    pub stage: &'a StageCoefficients,
    /// Unknown vectors of earlier stage points: `history[0]` is the start
    /// of the structure solve, then each completed stage of this step.
    pub history: &'a [Vec<f64>],
    /// Step length of the structure solve (s).
    pub dt: f64,
    /// User extras, for per-zone hooks evaluated inside the residual.
    pub extras: &'a E,
}

/// A component that adds unknowns and rows to the global Newton system.
///
/// Contract:
/// - `declare` adds the unknown classes the component owns (none by
///   default); the layout's rows for a class are the equations for it;
/// - `residual` and `jacobian` **add** into `f` and `jac` (the engine
///   zeroes them first), at the rows of any class: composition rows, for
///   example, receive mixing terms from transport and burning terms from
///   the burn coupling;
/// - residual rows are scaled so that a unit change is comparable to the
///   integrator's weighted error norm; the scaling is part of the
///   component's documentation;
/// - both are deterministic for every thread count under `exact`.
///
/// The defaults contribute nothing, so a component that works outside the
/// Newton solve (a split operator, remesh-on-demand) needs no code here.
pub trait RowContributor {
    /// Declares the unknown classes this component owns.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when a class is already taken.
    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        let _ = layout;
        Ok(())
    }

    /// Adds this component's residual terms at iterate `x` into `f`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] for non-finite terms or failed inner solves.
    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _ = (ctx, x, f, work);
        Ok(())
    }

    /// Adds this component's Jacobian terms at iterate `x` into `jac`.
    ///
    /// # Errors
    ///
    /// As for [`RowContributor::residual`].
    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        jac: &mut BlockTridiagonal,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _ = (ctx, x, jac, work);
        Ok(())
    }
}
