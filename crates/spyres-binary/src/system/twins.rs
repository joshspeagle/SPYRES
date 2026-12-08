// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/private/binary_utils.f90:84-103`
//! (`set_model_twins_flag`).

use spyres_star::StarError;

use crate::system::system::BinarySystem;

/// Sets `model_twins_flag` on `flag_storage`; when enabled, forces
/// `ignore_rlof_flag = true` and `point_mass_i = 2`
/// (`binary/private/binary_utils.f90:84-103`).
///
/// # Errors
/// Propagates [`StarError`] from [`BinarySystem::set_point_mass_i`] if star 2
/// cannot be switched to a point mass.
pub fn set_model_twins_flag(
    sys: &mut BinarySystem,
    model_twins_flag: bool,
    flag_storage: &mut bool,
) -> Result<(), StarError> {
    sys.set_model_twins_flag(model_twins_flag)?;
    *flag_storage = sys.model_twins_flag;
    Ok(())
}

impl BinarySystem {
    /// Sets `model_twins_flag`; when enabled, forces `ignore_rlof_flag = true`
    /// and `point_mass_i = 2` (`binary/private/binary_utils.f90:84-103`).
    ///
    /// # Errors
    /// Propagates [`StarError`] from [`BinarySystem::set_point_mass_i`] if star 2
    /// cannot be switched to a point mass.
    pub fn set_model_twins_flag(
        &mut self,
        model_twins_flag: bool,
    ) -> Result<(), StarError> {
        self.model_twins_flag = model_twins_flag;
        // also need to set ignore_rlof_flag to true (`binary_utils.f90:97-102`)
        if model_twins_flag {
            self.set_ignore_rlof_flag(true);
            self.set_point_mass_i(2)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::set_model_twins_flag;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_set_model_twins_flag() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let mut acc = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut acc);
        let mut sys = BinarySystem::new_two_stars(donor, acc, 5.0, 0.0);
        let mut twins = false;
        set_model_twins_flag(&mut sys, true, &mut twins).unwrap();
        assert!(twins);
        assert!(sys.ignore_rlof_flag);
        assert_eq!(sys.point_mass_i, 2);
    }
}
