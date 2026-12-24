// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure physics: hydrostatic or momentum, radius, energy and
//! luminosity rows, convection (including time-dependent convection),
//! convective boundaries located inside a cell, winds and the surface
//! boundary condition.
//!
//! Owner: the common core v0 (lane L1); `P-KERN` supplies the convection
//! face kernel and the row assembly carrier.

use spyres_next_num::{CostCounters, MathPolicy};

use crate::assembly::RowContributor;
use crate::error::{ConfigError, EngineError};
use crate::recipe::Component;
use crate::state::{Derived, LayoutBuilder, State, StructVar, VarClass};

/// The structure equations of a recipe.
///
/// Contract: declares the structure unknowns it solves for and adds their
/// rows; `prepare` runs once per step before the first try and computes
/// everything held fixed over the step (regime tags, convective-boundary
/// locations, lagged non-local quantities with their lag indicators). It
/// reads microphysics only from [`Derived`] (shared providers) or from
/// providers it owns (atmosphere).
pub trait Physics<P: MathPolicy>: Component + RowContributor<P> {
    /// Per-step preparation.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a boundary or lagged quantity cannot be
    /// computed.
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
        work: &mut CostCounters,
    ) -> Result<(), EngineError>;
}

/// Declares the four hydrostatic structure unknowns (`ln rho`, `ln T`,
/// `ln r`, `L`), for physics components that solve the hydrostatic system.
///
/// # Errors
///
/// Returns [`ConfigError`] when another component already declared one.
pub fn declare_hydrostatic(
    layout: &mut LayoutBuilder,
) -> Result<(), ConfigError> {
    for v in [
        StructVar::LnRho,
        StructVar::LnT,
        StructVar::LnR,
        StructVar::Lum,
    ] {
        layout.push(VarClass::Structure(v))?;
    }
    Ok(())
}
