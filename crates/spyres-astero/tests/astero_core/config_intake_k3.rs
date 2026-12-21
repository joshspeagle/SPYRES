// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `spyres-config/1` Option B astero intake (`#1827`).

#![forbid(unsafe_code)]

use std::fs;

use spyres_astero::inlist::config_intake::load_astero_config;
use spyres_astero::inlist::digest::{
    diff_astero_controls, digest_astero_controls,
};
use spyres_star::inlist::config_v1::ConfigLoadOptions;

#[test]
fn astero_config_loads_zero_based_subscripts_and_star_baseline() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_k3_astero_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let cfg_path = dir.join("spyres.toml");
    let text = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"

[run]
suite = "astero"
physics = "mesa-26.4.1"

[controls]
initial_mass = 1.1

[astero_search_controls]
delta_nu = 135.2
"nl(0)" = 2
"freq_target(0,1)" = 2100.5
"freq_target(0,2)" = 2235.7
"freq_sigma(0,1)" = 0.25
"#;
    fs::write(&cfg_path, text).expect("write astero config");

    let bundle = load_astero_config(&cfg_path, &ConfigLoadOptions::default())
        .expect("load astero config");
    assert_eq!(
        bundle.star.controls.initial_mass.to_bits(),
        1.1_f64.to_bits()
    );
    assert_eq!(
        bundle.astero_controls.delta_nu.to_bits(),
        135.2_f64.to_bits()
    );
    assert_eq!(bundle.astero_controls.nl[0], 2);
    assert_eq!(
        bundle.astero_controls.freq_target[0][0].to_bits(),
        2100.5_f64.to_bits()
    );
    assert_eq!(
        bundle.astero_controls.freq_target[0][1].to_bits(),
        2235.7_f64.to_bits()
    );
    assert_ne!(bundle.astero_controls.write_log().events(), []);
    assert_ne!(digest_astero_controls(&bundle.astero_controls), "");
    assert_eq!(
        diff_astero_controls(&bundle.astero_controls, &bundle.astero_controls,),
        [] as [(String, String, String); 0]
    );
    let _ = fs::remove_dir_all(&dir);
}
