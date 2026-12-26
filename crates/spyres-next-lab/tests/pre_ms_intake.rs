// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration checks for pre-MS intake on MESA's `make_zams`,
//! `make_zams_low_mass`, and `custom_colors` inlists (`#2205`).

use std::path::PathBuf;

use spyres_next_lab::intake::CaseConfig;

fn mesa_dir() -> Option<PathBuf> {
    let d = std::env::var_os("MESA_DIR").map(PathBuf::from)?;
    d.is_dir().then_some(d)
}

#[test]
fn pre_ms_cases_read_extra_eos_inlist_and_propagate_zbase() {
    let Some(mesa) = mesa_dir() else {
        assert!(
            std::env::var_os("SPYRES_REQUIRE_ZERO_SKIPS").is_none(),
            "MESA_DIR must be set when SPYRES_REQUIRE_ZERO_SKIPS is set"
        );
        return;
    };
    let cases = [
        ("make_zams", "inlist_zams_header", 4.0, 0.01, 0.01),
        (
            "make_zams_low_mass",
            "inlist_zams_header",
            0.085,
            0.014,
            0.014,
        ),
        ("custom_colors", "inlist_colors_header", 7.0, 0.02, 0.02),
    ];
    for (case, header, mass, z, zbase) in cases {
        let header_path = mesa.join("star/test_suite").join(case).join(header);
        let cfg = CaseConfig::read(&header_path, &mesa)
            .unwrap_or_else(|e| panic!("{case}: CaseConfig::read failed: {e}"));
        let req = cfg
            .pre_ms_start()
            .unwrap_or_else(|e| panic!("{case}: pre_ms_start failed: {e}"))
            .unwrap_or_else(|| panic!("{case}: expected pre_ms_start = Some"));
        assert_eq!(req.spec.initial_mass, mass, "{case} initial_mass");
        assert_eq!(req.spec.initial_z, z, "{case} initial_z");
        assert_eq!(req.spec.kap_cfg.zbase, zbase, "{case} kap_cfg.zbase");
    }
}
