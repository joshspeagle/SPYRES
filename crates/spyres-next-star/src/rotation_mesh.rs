// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `omega_function` mesh function (`#2225`, rotation wiring):
//! `omega_function_weight * log10(max(1e-99, |omega(k)|))` per point
//! (`star/private/mesh_functions.f90:257-260`), on while rotation is on
//! and `omega_function_weight > 0` (`:84, 168`). MESA lists it after
//! `gam_function` and before `convective_bdy`; the functions between
//! `T_function` and it are off at their default weights.

use spyres_autodiff::f_max_mesa;
use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::rotation::{enclosed_masses, MeshRotation, RotationInfo};

/// The mesh function's values (`nz`, surface first), or `None` when it is
/// off. `omega` is MESA's `s% omega`: `j_rot / i_rot`, with `w` and
/// `i_rot` formed from `j_rot` on the state's radii and enclosed masses
/// (`set_i_rot`, `set_omega`, `hydro_rotation.f90:360-397`), as the end
/// of the last step left them (`struct_burn_mix.f90:239-240`).
///
/// # Errors
/// Rotation on with a state that carries no `j_rot`.
pub fn omega_function(
    state: &State,
    rot: Option<&MeshRotation>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(rot) = rot else {
        return Ok(None);
    };
    let weight = rot.omega_function_weight;
    if weight.is_nan() || weight <= 0.0 {
        return Ok(None);
    }
    let j_rot = state.j_rot.as_deref().ok_or_else(|| {
        "omega mesh function: rotation is on but the state carries no j_rot"
            .to_owned()
    })?;
    let r: Vec<f64> = state.ln_r.iter().map(|&l| Exact::exp(l)).collect();
    let info = RotationInfo::form::<Exact>(
        &r,
        &enclosed_masses(state),
        j_rot,
        crate::consts::G,
        &rot.structure.controls,
    );
    Ok(Some(
        info.omega
            .iter()
            .map(|&w| weight * Exact::log10(f_max_mesa(1e-99, w.abs())))
            .collect(),
    ))
}
