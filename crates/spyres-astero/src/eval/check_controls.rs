// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `astero/private/astero_support.f90:35-52`
//! (`check_search_controls`).

use std::fmt::Write as _;

use spyres_star::controls::StarError;

use crate::inlist::controls::AsteroSearchControls;

/// Validates that observed `freq_target(l, i)` arrays are strictly ascending for
/// each spherical harmonic degree `l` in `0..=3`
/// (`astero/private/astero_support.f90:35-52`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any `nl[l]` exceeds
/// `freq_target[l].len()` (`#169` bounds check on dynamic `Vec` vs fixed
/// Fortran `max_nl` buffer) or if any consecutive pair satisfies
/// `freq_target[l][i] <= freq_target[l][i - 1]`.
pub fn check_search_controls(
    ctrl: &AsteroSearchControls,
) -> Result<(), StarError> {
    let mut err_msgs = String::new();
    let mut has_err = false;
    for l in 0..4 {
        let count = ctrl.nl[l];
        if count > ctrl.freq_target[l].len() {
            return Err(StarError::InvalidInput(format!(
                "check_search_controls: nl({l})={count} exceeds \
                 freq_target({l}) len {}",
                ctrl.freq_target[l].len()
            )));
        }
        for i in 1..count {
            if ctrl.freq_target[l][i] <= ctrl.freq_target[l][i - 1] {
                let _ = writeln!(
                    err_msgs,
                    "freq_target values out of order: l={l}, \
                     i1={i}, i2={}, f1={:.16e}, f2={:.16e}",
                    i + 1,
                    ctrl.freq_target[l][i - 1],
                    ctrl.freq_target[l][i]
                );
                has_err = true;
            }
        }
    }
    if has_err {
        return Err(StarError::InvalidInput(format!(
            "please put frequency values in ascending order\n{err_msgs}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_search_controls;
    use crate::inlist::controls::AsteroSearchControls;

    #[test]
    fn smoke_check_search_controls_accepts_ascending() {
        let ctrl = AsteroSearchControls {
            nl: [3, 2, 0, 0],
            freq_target: [
                vec![100.0, 200.0, 300.0],
                vec![150.0, 250.0],
                Vec::new(),
                Vec::new(),
            ],
            ..AsteroSearchControls::default()
        };
        assert!(check_search_controls(&ctrl).is_ok());
    }

    #[test]
    fn smoke_check_search_controls_rejects_non_ascending() {
        let ctrl = AsteroSearchControls {
            nl: [2, 0, 0, 0],
            freq_target: [
                vec![200.0, 200.0],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ],
            ..AsteroSearchControls::default()
        };
        let err = check_search_controls(&ctrl).unwrap_err();
        assert!(err
            .to_string()
            .contains("please put frequency values in ascending order"));
    }
}
