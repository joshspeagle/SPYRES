// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `eos/private/eoscms_eval.f90::eosCMS_init` (`:61-65`).

use crate::cms::CMS_NUM_XS;

/// Resets all `eosCMS_X_loaded(1:CMS_num_Xs)` flags to `false`
/// (`eos/private/eoscms_eval.f90:61-65`).
pub fn eos_cms_init(loaded: &mut [bool; CMS_NUM_XS]) {
    loaded.fill(false);
}

#[cfg(test)]
mod tests {
    use super::eos_cms_init;
    use crate::cms::CMS_NUM_XS;

    #[test]
    fn smoke_eos_cms_init() {
        let mut loaded = [true; CMS_NUM_XS];
        eos_cms_init(&mut loaded);
        assert_eq!(loaded, [false; CMS_NUM_XS]);
    }
}
