// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_tsync.f90`.

use spyres_star::StarModel;

/// Default null hook returning `t_sync = 1d99`
/// (`binary/other/mod_other_tsync.f90:29-58`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn null_other_tsync(
    _star: &StarModel,
    _sync_type: &str,
    _ftid: f64,
    _qratio: f64,
    _m: f64,
    _r_phot: f64,
    _osep: f64,
) -> f64 {
    1.0e99
}

#[cfg(test)]
mod tests {
    use spyres_star::{StarControls, StarJobControls, StarModel};

    use super::null_other_tsync;

    #[test]
    fn smoke_null_other_tsync() {
        let star = StarModel::new(
            0,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        assert_eq!(
            null_other_tsync(
                &star, "Hut_conv", 1.0, 1.0, 1.989e33, 6.96e10, 1.0e12
            ),
            1.0e99
        );
    }
}
