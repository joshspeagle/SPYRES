// SPDX-License-Identifier: GPL-3.0-or-later
//! Thin wrappers over the `hydro_rotation` and `rotation_mix` ports: shell
//! `j_rot`-preserving distortion refresh and rotational mixing
//! augmentation of `d_mix`.

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Recomputes `(w_div_wc, i_rot, omega, fp_rot, ft_rot)` preserving shell
/// `j_rot` (`set_rotation_info` in `star/private/hydro_rotation.f90:537-586`).
pub fn conserve_shell_j_rot_and_distortion(model: &mut StarModel) {
    if !model.controls.rotation_flag || model.nz == 0 {
        return;
    }
    crate::hydro::rotation::set_rotation_info(model, false);
}

/// Augments `model.d_mix` with Heger et al. (2000) and Spruit (2002) diffusivities.
///
/// # Errors
/// Propagates `update_rotation_mixing_info` errors.
pub fn augment_d_mix_with_rotation(
    model: &mut StarModel,
) -> Result<(), StarError> {
    crate::rotation::mix::augment_d_mix_with_rotation(model)
}
