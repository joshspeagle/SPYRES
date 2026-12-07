// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_binary_ce.f90`.

use crate::step::extras::BinaryExtrasAction;
use crate::system::system::BinarySystem;

/// Default null common-envelope init hook
/// (`binary/other/mod_other_binary_ce.f90:29-44`).
pub fn null_other_ce_init(_sys: &mut BinarySystem, _restart: bool) -> String {
    String::from("WARNING: using null_other_CE_init")
}

/// Default null common-envelope RLO mass-transfer rate (`-1d-99`)
/// (`binary/other/mod_other_binary_ce.f90:46-62`).
#[must_use]
pub fn null_other_ce_rlo_mdot(_sys: &mut BinarySystem) -> (f64, &'static str) {
    (-1.0e-99, "WARNING: using null_other_CE_rlo_mdot")
}

/// Default null common-envelope step evolution hook returning `KeepGoing`
/// (`binary/other/mod_other_binary_ce.f90:64-79`).
#[must_use]
pub fn null_other_ce_binary_evolve_step(
    _sys: &mut BinarySystem,
) -> (BinaryExtrasAction, &'static str) {
    (
        BinaryExtrasAction::KeepGoing,
        "WARNING: using null_other_CE_binary_evolve_step",
    )
}

/// Default null common-envelope finish-step hook returning `KeepGoing`
/// (`binary/other/mod_other_binary_ce.f90:81-95`, preserving upstream's
/// `"WARNING: using null_other_CE_binary_check_model"` warning string at `:87`).
#[must_use]
pub fn null_other_ce_binary_finish_step(
    _sys: &mut BinarySystem,
) -> (BinaryExtrasAction, &'static str) {
    (
        BinaryExtrasAction::KeepGoing,
        "WARNING: using null_other_CE_binary_check_model",
    )
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        null_other_ce_binary_evolve_step, null_other_ce_binary_finish_step,
        null_other_ce_init, null_other_ce_rlo_mdot,
    };
    use crate::step::extras::BinaryExtrasAction;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_binary_ce() {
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
        assert!(
            null_other_ce_init(&mut sys, false).contains("null_other_CE_init")
        );
        let (mdot, _) = null_other_ce_rlo_mdot(&mut sys);
        assert_eq!(mdot, -1.0e-99);
        assert_eq!(
            null_other_ce_binary_evolve_step(&mut sys).0,
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(
            null_other_ce_binary_finish_step(&mut sys),
            (
                BinaryExtrasAction::KeepGoing,
                "WARNING: using null_other_CE_binary_check_model"
            )
        );
    }
}
