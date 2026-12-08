// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_accreted_material_j.f90`.

use crate::system::system::BinarySystem;

/// Default null hook zeroing accretion mode and specific angular momentum ratio
/// (`binary/other/mod_other_accreted_material_j.f90:29-44`).
pub fn null_other_accreted_material_j(
    _sys: &mut BinarySystem,
    accretion_mode: &mut i32,
    acc_am_div_kep_am: &mut f64,
) {
    *accretion_mode = 0;
    *acc_am_div_kep_am = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::null_other_accreted_material_j;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_accreted_material_j() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let mut sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);
        let (mut mode, mut ratio) = (2, 1.5);
        null_other_accreted_material_j(&mut sys, &mut mode, &mut ratio);
        assert_eq!(mode, 0);
        assert_eq!(ratio, 0.0);
    }
}
