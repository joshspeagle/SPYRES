// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared test fixtures for `spyres-next-rsp` integration tests (kept outside
//! library crates so case defaults stay test-only).

#![allow(dead_code)]

use spyres_chem::NuclideCatalog;
use spyres_kap::{KapCoOption, KapLowTOption, KapOption};
use spyres_next_rsp::driver::RspRunner;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;

/// Isotope names of `o18_and_ne22.net` in MESA `26.4.1` order.
pub const O18_AND_NE22_ISOS: [&str; 10] = [
    "h1", "he3", "he4", "c12", "n14", "o16", "o18", "ne20", "ne22", "mg24",
];

/// Resolves the 1-based `chem_id` indices of `o18_and_ne22.net`.
pub fn cepheid_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    O18_AND_NE22_ISOS
        .iter()
        .map(|name| {
            cat.get_nuclide_index(name)
                .unwrap_or_else(|| panic!("isotope {name} missing"))
        })
        .collect()
}

/// Exact `rsp_Cepheid` parameter fixture built on top of
/// [`RspParams::mesa_defaults`].
pub fn cepheid_params() -> RspParams {
    RspParams {
        mass: 4.165,
        teff: 6050.0,
        lum: 1438.8,
        x: 0.73,
        z: 0.007,
        zbase: 0.007,
        initial_zfracs: 6,
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        ..RspParams::mesa_defaults()
    }
}

/// `RspMicro` fixture for `rsp_Cepheid`.
pub fn cepheid_micro() -> RspMicro {
    RspMicro::new(cepheid_chem_ids(), &cepheid_params()).expect("cepheid micro")
}

/// `RspRunner` fixture for `rsp_Cepheid`.
pub fn cepheid_runner() -> RspRunner {
    RspRunner::new(cepheid_params(), cepheid_micro()).expect("cepheid runner")
}
