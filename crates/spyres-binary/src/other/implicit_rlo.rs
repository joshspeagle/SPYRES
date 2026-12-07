// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_implicit_rlo.f90`.

use crate::step::extras::BinaryExtrasAction;
use crate::system::system::BinarySystem;

/// Default null hook zeroing `new_mdot` and returning `KeepGoing`
/// (`binary/other/mod_other_implicit_rlo.f90:32-49`).
pub fn null_other_check_implicit_rlo(
    _sys: &mut BinarySystem,
    new_mdot: &mut f64,
) -> (BinaryExtrasAction, &'static str) {
    *new_mdot = 0.0;
    (
        BinaryExtrasAction::KeepGoing,
        "WARNING: using null_other_check_implicit_rlo",
    )
}

/// Default null hook zeroing `function_to_solve` and clearing `use_sum`
/// (`binary/other/mod_other_implicit_rlo.f90:51-69`).
///
/// Upstream leaves `intent(out) :: detached` unset at `:66-68` (`#169`), so
/// `detached` is left untouched here rather than inventing a fallback value.
pub fn null_other_implicit_function_to_solve(
    _sys: &mut BinarySystem,
    function_to_solve: &mut f64,
    use_sum: &mut bool,
    _detached: &mut Option<bool>,
) -> &'static str {
    *function_to_solve = 0.0;
    *use_sum = false;
    "WARNING: using null_other_implicit_function_to_solve"
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        null_other_check_implicit_rlo, null_other_implicit_function_to_solve,
    };
    use crate::step::extras::BinaryExtrasAction;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_null_other_implicit_rlo() {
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
        let mut new_mdot = 1.0;
        let (act, _) = null_other_check_implicit_rlo(&mut sys, &mut new_mdot);
        assert_eq!(act, BinaryExtrasAction::KeepGoing);
        assert_eq!(new_mdot, 0.0);

        let mut f = 4.0;
        let mut use_sum = true;
        let mut detached = None;
        let msg = null_other_implicit_function_to_solve(
            &mut sys,
            &mut f,
            &mut use_sum,
            &mut detached,
        );
        assert!(msg.contains("null_other_implicit_function_to_solve"));
        assert_eq!(f, 0.0);
        assert!(!use_sum);
        assert_eq!(detached, None);
    }
}
