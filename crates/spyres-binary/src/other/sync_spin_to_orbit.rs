// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_sync_spin_to_orbit.f90`.

use spyres_star::{StarError, StarModel};

/// Default null hook for `other_sync_spin_to_orbit`
/// (`binary/other/mod_other_sync_spin_to_orbit.f90:29-60`).
///
/// Reproduces the `extra_jdot(1:nz) = extra_jdot(1:nz) - 0d0` loop and
/// returns the upstream warning messages (including upstream `"Not tidal
/// torques are being included"` wording at `:59`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz > star.aux.extra_jdot.len()`
/// (`#169` bounds check preventing slice OOB).
#[allow(clippy::too_many_arguments)]
pub fn null_other_sync_spin_to_orbit(
    star: &mut StarModel,
    nz: usize,
    _osep: f64,
    _qratio: f64,
    _rl: f64,
    _dt_next: f64,
    _ftid: f64,
    _sync_type: &str,
    _sync_mode: &str,
) -> Result<[&'static str; 2], StarError> {
    if nz > star.aux.extra_jdot.len() {
        return Err(StarError::InvalidInput(format!(
            "null_other_sync_spin_to_orbit: nz ({nz}) > aux.extra_jdot.len() ({})",
            star.aux.extra_jdot.len()
        )));
    }
    for k in 0..nz {
        star.aux.extra_jdot[k] -= 0.0;
    }
    Ok([
        "Warning: no implementation for other_sync_spin_to_orbit",
        "Not tidal torques are being included",
    ])
}

#[cfg(test)]
mod tests {
    use spyres_star::{StarControls, StarJobControls, StarModel};

    use super::null_other_sync_spin_to_orbit;

    #[test]
    fn smoke_null_other_sync_spin_to_orbit() {
        let mut star = StarModel::new(
            2,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        star.aux.extra_jdot = vec![1.0, 2.0];
        let msgs = null_other_sync_spin_to_orbit(
            &mut star, 2, 1.0e12, 1.0, 5.0e11, 1.0e5, 1.0, "Hut_conv",
            "Uniform",
        )
        .unwrap();
        assert_eq!(msgs[1], "Not tidal torques are being included");
        assert_eq!(star.aux.extra_jdot, vec![1.0, 2.0]);
    }
}
