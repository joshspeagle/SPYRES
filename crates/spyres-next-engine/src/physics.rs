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
use crate::state::{
    Derived, LayoutBuilder, RemapPolicy, State, StructVar, VarClass, ZoneField,
};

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

    /// End of a try: called once per try, after the last pass of the
    /// split sequence (so after any corrector pass) and after the trial's
    /// microphysics is refreshed, before the try is assessed. `start` is
    /// the step's start state, `trial` the solved trial, `derived` its
    /// microphysics and `dt` the step (s).
    ///
    /// Contract (`#2225`): the hook may write only auxiliary per-zone
    /// fields the physics owns, through `fields`. These are the trial's
    /// fields, moved out for the call: `trial.fields` is empty while the
    /// hook runs, so read any field through [`OwnedFields::get`], never
    /// through `trial.fields`. It cannot change
    /// an unknown, the composition, `dt` or anything else `derived` is
    /// computed from: `trial` is shared, and [`OwnedFields`] refuses a
    /// field another component owns. Nothing in [`Derived`], in the try's
    /// estimator terms or in the assessment may read a field written here,
    /// since all of them are computed before the hook; anything that ever
    /// must would need `derived` recomputed after it. During the try the
    /// trial's fields hold the start state's values (a retry resets the
    /// trial to the start state), so a rejected try leaves no trace and an
    /// accepted one carries what the hook wrote into the next step. The
    /// default writes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a field cannot be computed (a
    /// recoverable [`crate::error::SolveError`] retries the step) or the
    /// hook breaks the field rules ([`OwnedFields::set`]).
    fn finish_try(
        &mut self,
        _start: &State,
        _trial: &State,
        _derived: &Derived,
        _dt: f64,
        _fields: &mut OwnedFields<'_>,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// Face velocities of the solved trial, for physics that eliminates
    /// them from the unknowns (`#2225`: the star's velocities, given by
    /// MESA's radius equation from `ln r`): called once per try, before
    /// [`Physics::finish_try`], on a trial whose `vel` still holds the
    /// start state's values. `Some` replaces `trial.vel`; nothing in
    /// [`Derived`] reads it. A retry resets the trial to the start state,
    /// so a rejected try leaves no trace. `ln_r_low` holds, per zone, the
    /// low part of the last structure solve's `ln r`
    /// ([`crate::newton::NonlinearSystem::low_parts`]; empty without one),
    /// so the change of `ln r` over the step is known beyond the rounding
    /// of the trial's value. The default (`None`) leaves the velocities as they are.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the velocities cannot be formed.
    fn end_velocities(
        &self,
        _start: &State,
        _trial: &State,
        _ln_r_low: &[f64],
        _dt: f64,
    ) -> Result<Option<Vec<f64>>, EngineError> {
        Ok(None)
    }
}

/// The trial's per-zone fields as [`Physics::finish_try`] may change them:
/// read any, write only those of `owner` (the physics' component name),
/// one value per zone.
#[derive(Debug)]
pub struct OwnedFields<'a> {
    owner: &'static str,
    n_zones: usize,
    fields: &'a mut Vec<ZoneField>,
}

impl<'a> OwnedFields<'a> {
    /// The fields `fields` of a state with `n_zones` zones, writable by
    /// `owner`.
    pub fn new(
        owner: &'static str,
        n_zones: usize,
        fields: &'a mut Vec<ZoneField>,
    ) -> Self {
        Self {
            owner,
            n_zones,
            fields,
        }
    }

    /// The field named `name`, if the trial has it (its start-of-step
    /// values until [`Self::set`] replaces them).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ZoneField> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Replaces, or adds, the field `name` of this owner with `values`
    /// and remap policy `policy`.
    ///
    /// # Errors
    ///
    /// [`EngineError::Component`], which stops the run, when the field
    /// exists with another owner or another policy, or `values` is not
    /// one value per zone.
    pub fn set(
        &mut self,
        name: &'static str,
        policy: RemapPolicy,
        values: Vec<f64>,
    ) -> Result<(), EngineError> {
        let fail = |message: String| EngineError::Component {
            component: self.owner,
            message,
        };
        if values.len() != self.n_zones {
            return Err(fail(format!(
                "finish_try: field {name} has {} values for {} zones",
                values.len(),
                self.n_zones
            )));
        }
        match self.fields.iter_mut().find(|f| f.name == name) {
            Some(f) if f.owner != self.owner => Err(fail(format!(
                "finish_try: field {name} belongs to {}",
                f.owner
            ))),
            Some(f) if f.policy != policy => Err(fail(format!(
                "finish_try: field {name} has policy {:?}, not {policy:?}",
                f.policy
            ))),
            Some(f) => {
                f.values = values;
                Ok(())
            }
            None => {
                self.fields.push(ZoneField {
                    name,
                    owner: self.owner,
                    policy,
                    values,
                });
                Ok(())
            }
        }
    }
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
