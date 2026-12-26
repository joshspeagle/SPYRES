// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `other_alpha_mlt` (`#2225`): a mixing-length parameter per face.
//!
//! MESA fills `alpha_mlt(1:nz) = mixing_length_alpha` and calls the hook
//! when it sets the mixing information on a try's start state
//! (`star/private/hydro_vars.f90:571-573`), after the remesh and after the
//! mass change of that try (`evolve.f90:569-632`); a retry with a shorter
//! step loses less mass, so its start state, and the rule's view, differ.
//! In the solver iterations the array is held (`skip_mixing_info`,
//! `solver_support.f90:835`). `alpha_mlt(k)` is read at face `k`, the outer
//! face of cell `k`: by the mixing-length theory, TDC, and the overshoot
//! scale-height limit (`overshoot_utils.f90:219`, which compares with
//! `alpha_mlt(k)` but divides by `mixing_length_alpha`).
//!
//! Here the rule ([`crate::hooks::AlphaRule`], checked by
//! [`crate::hooks::alpha_per_face`]) is evaluated on the step's start state
//! when the structure prepares the step, and again by the mesh on each
//! try's state right after the try's mass change, before the burn, the
//! mixing and the structure solve read it. The [`AlphaSlot`] shares the
//! result between the three components. Without a rule nothing is
//! evaluated and the scalar [`crate::mlt::Convection::alpha`] is read as
//! before.

use std::sync::{Arc, Mutex};

use spyres_next_engine::state::State;

use crate::hooks::{alpha_per_face, AlphaRule, AlphaView};
use crate::species::Species;

/// A rule and the per-face alpha it gave on the current try's start state,
/// shared by the mesh and the structure (which form it) and the mixing
/// and the structure (which read it).
#[derive(Clone)]
pub struct AlphaSlot {
    rule: AlphaRule,
    species: Arc<Species>,
    mixing_length_alpha: f64,
    faces: Arc<Mutex<Vec<f64>>>,
}

impl std::fmt::Debug for AlphaSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AlphaSlot")
    }
}

impl AlphaSlot {
    /// A slot for `rule` over states of `species`, with
    /// `mixing_length_alpha` at every face the rule leaves alone; nothing
    /// is formed yet.
    #[must_use]
    pub fn new(
        rule: AlphaRule,
        species: Arc<Species>,
        mixing_length_alpha: f64,
    ) -> Self {
        Self {
            rule,
            species,
            mixing_length_alpha,
            faces: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Evaluates the rule on a try's start `state` and holds the result
    /// (`mixing_length_alpha` at every face when the rule gives nothing).
    ///
    /// # Errors
    /// The rule's error, or a result [`alpha_per_face`] refuses.
    pub fn form(&self, state: &State) -> Result<(), String> {
        let v = alpha_per_face(
            &self.rule,
            &AlphaView {
                state,
                species: &self.species,
                mixing_length_alpha: self.mixing_length_alpha,
            },
        )?
        .unwrap_or_else(|| vec![self.mixing_length_alpha; state.n_zones()]);
        *self
            .faces
            .lock()
            .map_err(|_| "alpha slot: poisoned lock".to_owned())? = v;
        Ok(())
    }

    /// The per-face alpha formed for the current try.
    ///
    /// # Errors
    /// When none was formed for `nz` cells.
    pub fn held(&self, nz: usize) -> Result<Vec<f64>, String> {
        let g = self
            .faces
            .lock()
            .map_err(|_| "alpha slot: poisoned lock".to_owned())?;
        if g.len() == nz {
            Ok(g.clone())
        } else {
            Err(format!(
                "alpha slot: no per-face alpha for {nz} cells this try \
                 (formed when the step is prepared and after each mass \
                 change)"
            ))
        }
    }
}

/// Gives `rule` to the components that form and read the per-face alpha:
/// the structure (forms it when it prepares a step, reads it when it
/// prepares a solve), the mesh (forms it after each try's mass change)
/// and the mixing (reads it), over states of `species` with
/// `mixing_length_alpha` where the rule gives nothing.
pub fn install(
    comps: &mut spyres_next_engine::Components<
        spyres_next_num::Exact,
        crate::StarRecipe,
    >,
    rule: AlphaRule,
    species: Arc<Species>,
    mixing_length_alpha: f64,
) {
    let slot = AlphaSlot::new(rule, species, mixing_length_alpha);
    comps.mesh.alpha_slot = Some(slot.clone());
    comps.physics.alpha_slot = Some(slot.clone());
    comps.transport.alpha_slot = Some(slot);
}
