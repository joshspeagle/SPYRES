// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `spyres-config/1` Option B binary intake (`#1827`).

#![forbid(unsafe_code)]

use std::fs;

use spyres_binary::inlist::config_intake::load_binary_config;
use spyres_binary::inlist::digest::{
    diff_binary_controls, digest_binary_controls,
};
use spyres_star::inlist::config_v1::ConfigLoadOptions;

#[test]
fn binary_config_loads_system_and_both_components_with_provenance() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_k3_binary_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let cfg_path = dir.join("spyres.toml");
    let text = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"

[run]
suite = "binary"
physics = "mesa-26.4.1"

[binary_job]
evolve_both_stars = true

[binary_controls]
m1 = 2.5
m2 = 1.8
initial_period_in_days = 3.25

[binary.star1.controls]
initial_mass = 2.5

[binary.star2.controls]
initial_mass = 1.8
"#;
    fs::write(&cfg_path, text).expect("write binary config");

    let bundle = load_binary_config(&cfg_path, &ConfigLoadOptions::default())
        .expect("load binary config");
    assert!(bundle.controls.evolve_both_stars);
    assert_eq!(bundle.controls.m1_msun.to_bits(), 2.5_f64.to_bits());
    assert_eq!(bundle.controls.m2_msun.to_bits(), 1.8_f64.to_bits());
    assert_eq!(
        bundle.controls.initial_period_in_days.to_bits(),
        3.25_f64.to_bits()
    );
    assert_eq!(
        bundle.star1.controls.initial_mass.to_bits(),
        2.5_f64.to_bits()
    );
    assert_eq!(
        bundle.star2.controls.initial_mass.to_bits(),
        1.8_f64.to_bits()
    );
    assert_ne!(bundle.controls.write_log().events(), []);
    assert_ne!(digest_binary_controls(&bundle.controls), "");
    assert_eq!(
        diff_binary_controls(&bundle.controls, &bundle.controls),
        [] as [(String, String, String); 0]
    );
    let _ = fs::remove_dir_all(&dir);
}
