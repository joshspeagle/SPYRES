// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of
//! `binary/other/mod_other_tidal_deformation_switch_function.f90`.

use spyres_star::StarError;

/// Default null hook for `other_tidal_deformation_switch_function`
/// (`binary/other/mod_other_tidal_deformation_switch_function.f90:42-52`).
///
/// Always fails with `ierr = -1` without setting `f_switch`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] with upstream message
/// `'no implementation for other_tidal_deformation_function'`.
pub fn null_other_tidal_deformation_switch_function(
    _id: usize,
    _k: usize,
    _omega_in: f64,
) -> Result<f64, StarError> {
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_tidal_deformation_function",
    )))
}

#[cfg(test)]
mod tests {
    use super::null_other_tidal_deformation_switch_function;

    #[test]
    fn smoke_null_other_tidal_deformation_switch_function() {
        let err = null_other_tidal_deformation_switch_function(1, 1, 1.0e-5)
            .unwrap_err();
        assert!(err.to_string().contains(
            "no implementation for other_tidal_deformation_function"
        ));
    }
}
