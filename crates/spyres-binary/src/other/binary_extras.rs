// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of remaining `binary/other/mod_other_binary_extras.f90`
//! hooks (`null_extras_binary_start_step`,
//! `null_how_many_extra_binary_history_header_items`,
//! `null_data_for_extra_binary_history_header_items`).

use crate::step::extras::BinaryExtrasAction;
use crate::system::system::BinarySystem;

/// Default null start-step hook returning `KeepGoing`
/// (`binary/other/mod_other_binary_extras.f90:47-61`).
#[must_use]
pub fn null_extras_binary_start_step(
    _sys: &mut BinarySystem,
) -> BinaryExtrasAction {
    BinaryExtrasAction::KeepGoing
}

/// Default null header item count hook returning `0`
/// (`binary/other/mod_other_binary_extras.f90:147-151`).
#[must_use]
pub fn null_how_many_extra_binary_history_header_items(
    _sys: &BinarySystem,
) -> usize {
    0
}

/// Default null extra binary history header item writer returning empty
/// (`binary/other/mod_other_binary_extras.f90:153-168`).
#[must_use]
pub fn null_data_for_extra_binary_history_header_items(
    _sys: &BinarySystem,
) -> Vec<(String, f64)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        null_data_for_extra_binary_history_header_items,
        null_extras_binary_start_step,
        null_how_many_extra_binary_history_header_items,
    };
    use crate::step::extras::BinaryExtrasAction;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_binary_extras_remaining() {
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
        assert_eq!(
            null_extras_binary_start_step(&mut sys),
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(null_how_many_extra_binary_history_header_items(&sys), 0);
        assert_eq!(
            null_data_for_extra_binary_history_header_items(&sys),
            Vec::new()
        );
    }
}
