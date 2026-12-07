// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_adjust_mdots.f90`.

use crate::system::system::{BinaryCompanion, BinarySystem};

/// Default null hook zeroing mass-transfer, wind-transfer, Eddington, and
/// component `mstar_dot` rates
/// (`binary/other/mod_other_adjust_mdots.f90:29-59`).
pub fn null_other_adjust_mdots(
    sys: &mut BinarySystem,
    fixed_xfer_fraction: &mut f64,
) {
    *fixed_xfer_fraction = 0.0;
    sys.last_mdot.mdot_edd = 0.0;
    sys.last_mdot.mdot_edd_eta = 0.0;
    sys.last_mdot.mdot_wind_transfer = [0.0, 0.0];
    sys.last_mdot.wind_xfer_fraction = [0.0, 0.0];
    sys.donor.mstar_dot = 0.0;
    if sys.point_mass_i == 0 {
        let acc_idx = usize::from(sys.donor_i == 1);
        sys.last_mdot.component_mdot[acc_idx] = 0.0;
    } else if let BinaryCompanion::Star(ref mut acc) = sys.companion {
        acc.mstar_dot = 0.0;
    }
    sys.last_mdot.accretion_luminosity = 0.0;
    sys.last_mdot.mdot_system_transfer = [0.0, 0.0];
    sys.last_mdot.mdot_system_cct = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::null_other_adjust_mdots;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_adjust_mdots() {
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
        sys.donor.mstar_dot = -1.0;
        sys.last_mdot.mdot_edd = 5.0;
        let mut xfer = 0.5;
        null_other_adjust_mdots(&mut sys, &mut xfer);
        assert_eq!(xfer, 0.0);
        assert_eq!(sys.donor.mstar_dot, 0.0);
        assert_eq!(sys.last_mdot.mdot_edd, 0.0);
    }
}
