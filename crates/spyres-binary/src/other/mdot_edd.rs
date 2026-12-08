// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_mdot_edd.f90`.

use crate::system::system::BinarySystem;

/// Default null hook zeroing `mdot_edd` and `mdot_edd_eta`
/// (`binary/other/mod_other_mdot_edd.f90:29-45`).
pub fn null_other_mdot_edd(
    _sys: &mut BinarySystem,
    mdot_edd: &mut f64,
    mdot_edd_eta: &mut f64,
) {
    *mdot_edd = 0.0;
    *mdot_edd_eta = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::null_other_mdot_edd;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_mdot_edd() {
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
        let (mut mdot_edd, mut eta) = (1.0e18, 0.1);
        null_other_mdot_edd(&mut sys, &mut mdot_edd, &mut eta);
        assert_eq!(mdot_edd, 0.0);
        assert_eq!(eta, 0.0);
    }
}
