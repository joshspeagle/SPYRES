// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_binary_wind_transfer.f90`.

use spyres_star::StarError;

use crate::system::system::BinarySystem;

/// Default null hook zeroing `wind_xfer_fraction(s_i)` for star index `s_i` (`1` or `2`)
/// (`binary/other/mod_other_binary_wind_transfer.f90:29-41`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `s_i` is not `1` or `2`
/// (`#169` array bounds on fixed 2-element `wind_xfer_fraction(1:2)`).
pub fn null_other_binary_wind_transfer(
    sys: &mut BinarySystem,
    s_i: usize,
) -> Result<(), StarError> {
    if !(1..=2).contains(&s_i) {
        return Err(StarError::InvalidInput(format!(
            "null_other_binary_wind_transfer: s_i must be 1 or 2, got {s_i}"
        )));
    }
    sys.last_mdot.wind_xfer_fraction[s_i - 1] = 0.0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::null_other_binary_wind_transfer;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_binary_wind_transfer() {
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
        sys.last_mdot.wind_xfer_fraction = [0.25, 0.5];
        null_other_binary_wind_transfer(&mut sys, 1).unwrap();
        assert_eq!(sys.last_mdot.wind_xfer_fraction, [0.0, 0.5]);
        assert!(null_other_binary_wind_transfer(&mut sys, 3).is_err());
    }
}
