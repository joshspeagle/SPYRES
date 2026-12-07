// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_binary_edot.f90`.

use crate::system::system::BinarySystem;

/// Default null hook zeroing `edot_tidal`
/// (`binary/other/mod_other_binary_edot.f90:31-44`).
pub fn null_other_edot_tidal(sys: &mut BinarySystem) {
    sys.last_edot.edot_tidal = 0.0;
}

/// Default null hook zeroing `edot_enhance`
/// (`binary/other/mod_other_binary_edot.f90:46-58`).
pub fn null_other_edot_enhance(sys: &mut BinarySystem) {
    sys.last_edot.edot_enhance = 0.0;
}

/// Default null hook zeroing `extra_edot`
/// (`binary/other/mod_other_binary_edot.f90:60-72`).
pub fn null_other_extra_edot(sys: &mut BinarySystem) {
    sys.last_edot.extra_edot = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        null_other_edot_enhance, null_other_edot_tidal, null_other_extra_edot,
    };
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_binary_edot() {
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
        sys.last_edot.edot_tidal = 1.0;
        sys.last_edot.edot_enhance = 2.0;
        sys.last_edot.extra_edot = 3.0;
        null_other_edot_tidal(&mut sys);
        null_other_edot_enhance(&mut sys);
        null_other_extra_edot(&mut sys);
        assert_eq!(sys.last_edot.edot_tidal, 0.0);
        assert_eq!(sys.last_edot.edot_enhance, 0.0);
        assert_eq!(sys.last_edot.extra_edot, 0.0);
    }
}
