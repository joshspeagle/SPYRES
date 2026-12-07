// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_rlo_mdot.f90`.

use crate::system::system::BinarySystem;

/// Default null hook zeroing RLO mass-transfer rate `mdot`
/// (`binary/other/mod_other_rlo_mdot.f90:29-43`).
pub fn null_other_rlo_mdot(_sys: &mut BinarySystem, mdot: &mut f64) {
    *mdot = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::null_other_rlo_mdot;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_rlo_mdot() {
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
        let mut mdot = -1.0e17;
        null_other_rlo_mdot(&mut sys, &mut mdot);
        assert_eq!(mdot, 0.0);
    }
}
