// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_binary_jdot.f90`.

use crate::system::system::BinarySystem;

/// Default null hook zeroing `jdot_mb`
/// (`binary/other/mod_other_binary_jdot.f90:32-44`).
pub fn null_other_jdot_mb(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_mb = 0.0;
}

/// Default null hook zeroing `jdot_gr`
/// (`binary/other/mod_other_binary_jdot.f90:46-58`).
pub fn null_other_jdot_gr(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_gr = 0.0;
}

/// Default null hook zeroing `jdot_ml`
/// (`binary/other/mod_other_binary_jdot.f90:60-72`).
pub fn null_other_jdot_ml(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_ml = 0.0;
}

/// Default null hook zeroing `extra_jdot`
/// (`binary/other/mod_other_binary_jdot.f90:74-86`).
pub fn null_other_extra_jdot(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_extra = 0.0;
}

/// Default null hook zeroing `jdot_ls`
/// (`binary/other/mod_other_binary_jdot.f90:88-100`).
pub fn null_other_jdot_ls(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_ls = 0.0;
}

/// Default null hook zeroing `jdot_missing_wind`
/// (`binary/other/mod_other_binary_jdot.f90:102-114`).
pub fn null_other_jdot_missing_wind(sys: &mut BinarySystem) {
    sys.last_jdot.jdot_missing_wind = 0.0;
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        null_other_extra_jdot, null_other_jdot_gr, null_other_jdot_ls,
        null_other_jdot_mb, null_other_jdot_missing_wind, null_other_jdot_ml,
    };
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_binary_jdot() {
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
        sys.last_jdot.jdot_mb = 1.0;
        sys.last_jdot.jdot_gr = 1.0;
        sys.last_jdot.jdot_ml = 1.0;
        sys.last_jdot.jdot_extra = 1.0;
        sys.last_jdot.jdot_ls = 1.0;
        sys.last_jdot.jdot_missing_wind = 1.0;
        null_other_jdot_mb(&mut sys);
        null_other_jdot_gr(&mut sys);
        null_other_jdot_ml(&mut sys);
        null_other_extra_jdot(&mut sys);
        null_other_jdot_ls(&mut sys);
        null_other_jdot_missing_wind(&mut sys);
        assert_eq!(sys.last_jdot.jdot_mb, 0.0);
        assert_eq!(sys.last_jdot.jdot_gr, 0.0);
        assert_eq!(sys.last_jdot.jdot_ml, 0.0);
        assert_eq!(sys.last_jdot.jdot_extra, 0.0);
        assert_eq!(sys.last_jdot.jdot_ls, 0.0);
        assert_eq!(sys.last_jdot.jdot_missing_wind, 0.0);
    }
}
