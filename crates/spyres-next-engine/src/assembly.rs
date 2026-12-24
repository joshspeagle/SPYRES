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
//!
//! The engine evaluates the residual and the Jacobian of an iterate in one
//! pass: it refreshes microphysics once, calls every contributor's
//! [`RowContributor::prepare_iterate`] once, then the residual and, when
//! the Newton solver asks for one, the Jacobian. Each call covers the zone
//! range in [`AssemblyCtx::zones`]; rows outside it are left as they are.
//!
//! Each contributor names a scratch type that the engine owns and hands to
//! every call, so the zone loops allocate nothing per call. When the common core evaluates fixed-size zone chunks in
//! parallel (RFC Q4), each worker owns one scratch value; the signatures
//! do not change.

use std::ops::Range;

use spyres_next_num::{BlockTridiagonal, CostCounters, MathPolicy};

use crate::error::{ConfigError, EngineError, SolveError};
use crate::extras::Extras;
use crate::products::StepProducts;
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
    /// The products the try's split stages have written so far
    /// ([`StepProducts`]).
    pub products: &'a StepProducts,
    /// The zones whose rows this evaluation writes. A contributor adds
    /// rows only for zones in this range; it may read any zone (its
    /// stencil neighbours), whose state and microphysics are current.
    pub zones: Range<usize>,
    /// This contributor's eliminated unknowns at the current iterate
    /// ([`RowContributor::eliminated_per_zone`] per zone, zone-major; empty
    /// when it has none).
    pub eliminated: &'a [f64],
}

/// A component that adds unknowns and rows to the global Newton system,
/// under math policy `P`.
///
/// Contract:
/// - `declare` adds the unknown classes the component owns (none by
///   default); the layout's rows for a class are the equations for it;
/// - `prepare_structure` runs once per try, after the split stages that
///   precede the structure solve and before it, and computes what stays
///   fixed during that solve (start-of-step quantities re-evaluated with
///   the composition the split stages left, cell masses, stencil weights);
/// - `prepare_iterate` runs once per evaluation of an iterate, before
///   `residual` and `jacobian` at that iterate, and fills the scratch with
///   what both need (a network evaluation, for example), so it is computed
///   once even when the Jacobian is assembled;
/// - `residual` and `jacobian` **add** into `f` and `jac` (the engine
///   zeroes the rows of [`AssemblyCtx::zones`] first), at the rows of any
///   class and only for zones in that range: composition rows, for
///   example, receive mixing terms from transport and burning terms from
///   the burn coupling;
/// - `scratch` is caller-owned working storage of the component's own
///   type; its contents on entry are whatever the last call left, and
///   results never depend on them;
/// - residual rows are scaled so that a unit change is comparable to the
///   integrator's weighted error norm; the scaling is part of the
///   component's documentation;
/// - all are deterministic for every thread count under `exact`.
///
/// The defaults contribute nothing, so a component that works outside the
/// Newton solve (a split operator, remesh-on-demand) needs no code here
/// beyond `type Scratch = ();`.
///
/// **Eliminated unknowns** (`#2224`). A contributor may carry per-zone
/// unknowns `y` that live only inside one Newton solve, each tied to the
/// layout's unknowns by a linear link row `C_k(x, y) = g_k(x) - y_k = 0`
/// that is eliminated by static condensation, so the matrix keeps the
/// layout's block size. The contributor writes its rows in terms of `y`
/// (read from [`AssemblyCtx::eliminated`]) and assembles the *condensed*
/// Jacobian, `dF/dx + (dF/dy)(dg/dx)`. The Newton loop then calls
/// [`init_eliminated`](RowContributor::init_eliminated) at the start of
/// every solve (`y = g(x)`), [`condense`](RowContributor::condense) on the
/// right-hand side before each linear solve (`rhs -= (dF/dy) C`), and
/// [`recover`](RowContributor::recover) after the correction is limited
/// (`y += (dg/dx) dx + s C`, with `s` the step fraction kept). Nothing is
/// stored in [`State`]: a try, a stage, a retry and a restart all start
/// from `y = g(x)`, and a remesh never sees `y`. The use that motivates it
/// is luminosity carried as per-cell increments, whose energy row would
/// otherwise be limited by the rounding of the face luminosity.
pub trait RowContributor<P: MathPolicy> {
    /// Working storage the engine owns and passes to every residual and
    /// Jacobian call (`()` when none is needed).
    type Scratch: Default + Send;

    /// Declares the unknown classes this component owns.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when a class is already taken.
    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        let _ = layout;
        Ok(())
    }

    /// Per-try preparation before the structure solve: `start` is the
    /// state at the start of the step, `trial` the state the split stages
    /// left (the solve's starting point), `dt` the solve's step (s).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a fixed quantity cannot be computed.
    fn prepare_structure(
        &mut self,
        start: &State,
        trial: &State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let _ = (start, trial, products, dt, work);
        Ok(())
    }

    /// Per-iterate preparation shared by the residual and the Jacobian at
    /// the iterate in `ctx`: fills `scratch`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] when a provider the contributor calls fails.
    fn prepare_iterate<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _ = (ctx, scratch, work);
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
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _ = (ctx, x, f, scratch, work);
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
        scratch: &mut Self::Scratch,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let _ = (ctx, x, jac, scratch, work);
        Ok(())
    }

    /// Eliminated unknowns per zone (none by default).
    fn eliminated_per_zone(&self) -> usize {
        0
    }

    /// Sets the eliminated unknowns `y` (length `n_zones *
    /// eliminated_per_zone()`) from iterate `x`, so that every link row
    /// holds: `y = g(x)`.
    fn init_eliminated(
        &self,
        layout: &Layout,
        start: &State,
        x: &[f64],
        y: &mut [f64],
    ) {
        let _ = (layout, start, x, y);
    }

    /// Condenses the link rows into the right-hand side `rhs` (which holds
    /// `-F` on entry): `rhs -= (dF/dy) C(x, y)`, using `jac`, the matrix
    /// that is factored for this solve.
    fn condense(
        &self,
        layout: &Layout,
        start: &State,
        x: &[f64],
        y: &[f64],
        jac: &BlockTridiagonal,
        rhs: &mut [f64],
    ) {
        let _ = (layout, start, x, y, jac, rhs);
    }

    /// Recovers the eliminated unknowns' correction from the applied
    /// correction `dx` of the layout's unknowns (already limited by the
    /// globalization, which kept `step_fraction` of the full step), at the
    /// iterate `x` the correction was computed from: `y += (dg/dx) dx +
    /// step_fraction C(x, y)`.
    fn recover(
        &self,
        layout: &Layout,
        start: &State,
        x: &[f64],
        dx: &[f64],
        step_fraction: f64,
        y: &mut [f64],
    ) {
        let _ = (layout, start, x, dx, step_fraction, y);
    }

    /// Adjusts the rounding floor of the residual rows (`floor`, computed by
    /// the engine from the condensed Jacobian as `2^-53 sum_j |J_ij| |x_j|`)
    /// for the columns whose dependence really runs through `y`: the share
    /// of those entries is replaced by `2^-53 |dF/dy| |y|` and the rounding
    /// of the contributor's own evaluation of that term.
    fn adjust_floor(
        &self,
        layout: &Layout,
        start: &State,
        x: &[f64],
        y: &[f64],
        jac: &BlockTridiagonal,
        floor: &mut [f64],
    ) {
        let _ = (layout, start, x, y, jac, floor);
    }
}
