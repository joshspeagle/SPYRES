// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/work/src/run_binary_extras.f90` (all 10
//! template extras routines).

use spyres_star::StarError;

use crate::step::extras::{BinaryExtras, BinaryExtrasAction};
use crate::system::system::BinarySystem;

/// Default template implementation of `run_binary_extras`
/// (`binary/work/src/run_binary_extras.f90`).
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkBinaryExtras;

/// Wires template binary extras hooks and clears `warn_binary_extra`
/// (`binary/work/src/run_binary_extras.f90:34-64`).
///
/// # Errors
/// Propagates hook registration errors if any.
pub fn extras_binary_controls(
    _sys: &mut BinarySystem,
    warn_binary_extra: &mut bool,
) -> Result<(), StarError> {
    *warn_binary_extra = false;
    Ok(())
}

/// Template `how_many_extra_binary_history_header_items` returning `0`
/// (`binary/work/src/run_binary_extras.f90:66-70`).
#[must_use]
pub fn how_many_extra_binary_history_header_items(
    _sys: &BinarySystem,
) -> usize {
    0
}

/// Template `data_for_extra_binary_history_header_items` returning empty
/// (`binary/work/src/run_binary_extras.f90:72-85`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_binary_history_header_items(
    _sys: &BinarySystem,
) -> Result<Vec<(String, f64)>, StarError> {
    Ok(Vec::new())
}

/// Template `how_many_extra_binary_history_columns` returning `0`
/// (`binary/work/src/run_binary_extras.f90:87-91`).
#[must_use]
pub fn how_many_extra_binary_history_columns(_sys: &BinarySystem) -> usize {
    0
}

/// Template `data_for_extra_binary_history_columns` returning empty
/// (`binary/work/src/run_binary_extras.f90:93-107`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_binary_history_columns(
    _sys: &BinarySystem,
) -> Result<Vec<(String, f64)>, StarError> {
    Ok(Vec::new())
}

/// Template `extras_binary_startup` returning `KeepGoing`
/// (`binary/work/src/run_binary_extras.f90:109-121`).
///
/// # Errors
/// Returns `Ok(BinaryExtrasAction::KeepGoing)` in the default template.
pub fn extras_binary_startup(
    _sys: &mut BinarySystem,
    _restart: bool,
) -> Result<BinaryExtrasAction, StarError> {
    Ok(BinaryExtrasAction::KeepGoing)
}

/// Template `extras_binary_start_step` returning `KeepGoing`
/// (`binary/work/src/run_binary_extras.f90:123-134`).
///
/// # Errors
/// Returns `Ok(BinaryExtrasAction::KeepGoing)` in the default template.
pub fn extras_binary_start_step(
    _sys: &mut BinarySystem,
) -> Result<BinaryExtrasAction, StarError> {
    Ok(BinaryExtrasAction::KeepGoing)
}

/// Template `extras_binary_check_model` returning `KeepGoing`
/// (`binary/work/src/run_binary_extras.f90:137-147`).
#[must_use]
pub fn extras_binary_check_model(
    _sys: &mut BinarySystem,
) -> BinaryExtrasAction {
    BinaryExtrasAction::KeepGoing
}

/// Template `extras_binary_finish_step` returning `KeepGoing`
/// (`binary/work/src/run_binary_extras.f90:151-161`).
#[must_use]
pub fn extras_binary_finish_step(
    _sys: &mut BinarySystem,
) -> BinaryExtrasAction {
    BinaryExtrasAction::KeepGoing
}

/// Template `extras_binary_after_evolve` no-op
/// (`binary/work/src/run_binary_extras.f90:163-172`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn extras_binary_after_evolve(
    _sys: &mut BinarySystem,
) -> Result<(), StarError> {
    Ok(())
}

impl BinaryExtras for WorkBinaryExtras {
    fn startup(
        &mut self,
        bin: &mut BinarySystem,
        restart: bool,
    ) -> BinaryExtrasAction {
        match extras_binary_startup(bin, restart) {
            Ok(a) => a,
            Err(e) => BinaryExtrasAction::Error(e.to_string()),
        }
    }

    fn start_step(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<BinaryExtrasAction, StarError> {
        extras_binary_start_step(bin)
    }

    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        extras_binary_check_model(bin)
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        extras_binary_finish_step(bin)
    }

    fn after_evolve(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        extras_binary_after_evolve(bin)
    }

    fn extra_binary_history_columns(
        &self,
        bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        let _ = how_many_extra_binary_history_columns(bin);
        data_for_extra_binary_history_columns(bin).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        data_for_extra_binary_history_columns,
        data_for_extra_binary_history_header_items, extras_binary_after_evolve,
        extras_binary_check_model, extras_binary_controls,
        extras_binary_finish_step, extras_binary_start_step,
        extras_binary_startup, how_many_extra_binary_history_columns,
        how_many_extra_binary_history_header_items,
    };
    use crate::step::extras::BinaryExtrasAction;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_run_binary_extras_template() {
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
        let mut warn = true;
        extras_binary_controls(&mut sys, &mut warn).unwrap();
        assert!(!warn);
        assert_eq!(how_many_extra_binary_history_header_items(&sys), 0);
        assert_eq!(
            data_for_extra_binary_history_header_items(&sys).unwrap(),
            Vec::new()
        );
        assert_eq!(how_many_extra_binary_history_columns(&sys), 0);
        assert_eq!(
            data_for_extra_binary_history_columns(&sys).unwrap(),
            Vec::new()
        );
        assert_eq!(
            extras_binary_startup(&mut sys, false).unwrap(),
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(
            extras_binary_start_step(&mut sys).unwrap(),
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(
            extras_binary_check_model(&mut sys),
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(
            extras_binary_finish_step(&mut sys),
            BinaryExtrasAction::KeepGoing
        );
        extras_binary_after_evolve(&mut sys).unwrap();
    }
}
