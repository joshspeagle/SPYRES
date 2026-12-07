// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/other/mod_other_e2.f90`.

use spyres_star::StarModel;

/// Default null hook returning sentinel `e2 = -1.0`
/// (`binary/other/mod_other_e2.f90:29-52`).
#[must_use]
pub fn null_other_e2(_star: &StarModel) -> f64 {
    -1.0
}

#[cfg(test)]
mod tests {
    use spyres_star::{StarControls, StarJobControls, StarModel};

    use super::null_other_e2;

    #[test]
    fn smoke_null_other_e2() {
        let star = StarModel::new(
            0,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        );
        assert_eq!(null_other_e2(&star), -1.0);
    }
}
