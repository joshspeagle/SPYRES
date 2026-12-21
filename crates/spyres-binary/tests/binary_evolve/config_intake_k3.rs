// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `spyres-config/1` Option B binary intake (`#1827`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_binary::inlist::config_intake::load_binary_config;
use spyres_binary::inlist::digest::{
    diff_binary_controls, digest_binary_controls,
};
use spyres_star::inlist::config_v1::{ConfigLoadOptions, ConfigV1Error};

fn write_temp_config(tag: &str, text: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir()
        .join(format!("spyres_k3_binary_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let cfg_path = dir.join("spyres.toml");
    fs::write(&cfg_path, text).expect("write binary config");
    (dir, cfg_path)
}

#[test]
fn binary_config_loads_system_and_both_components_with_provenance() {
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
    let (dir, cfg_path) = write_temp_config("both", text);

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
    let star2 = bundle.star2.as_ref().expect("star2 present");
    assert_eq!(star2.controls.initial_mass.to_bits(), 1.8_f64.to_bits());
    assert_ne!(bundle.controls.write_log().events(), []);
    assert_ne!(digest_binary_controls(&bundle.controls), "");
    assert_eq!(
        diff_binary_controls(&bundle.controls, &bundle.controls),
        [] as [(String, String, String); 0]
    );
    let _ = fs::remove_dir_all(&dir);
}

fn binary_toml(binary_job: &str, body: &str) -> String {
    format!(
        "schema = \"spyres-config/1\"\nmesa_release = \"26.4.1\"\n\n\
         [run]\nsuite = \"binary\"\nphysics = \"mesa-26.4.1\"\n\n\
         [binary_job]\n{binary_job}\n\n{body}\n"
    )
}

#[test]
fn binary_config_missing_star1_is_error() {
    let cases = [
        (
            "miss_s1_both",
            "evolve_both_stars = true",
            "[binary.star2.controls]\ninitial_mass = 1.8",
        ),
        ("miss_s1_none", "evolve_both_stars = false", ""),
    ];
    for (tag, job, body) in cases {
        let (dir, cfg_path) = write_temp_config(tag, &binary_toml(job, body));
        let err = load_binary_config(&cfg_path, &ConfigLoadOptions::default())
            .expect_err("missing star1 must error");
        let _ = fs::remove_dir_all(&dir);
        match err {
            ConfigV1Error::Validation(msg) => {
                assert!(msg.contains("star1"), "{tag}: {msg}");
            }
            other => panic!("{tag}: expected Validation error, got {other:?}"),
        }
    }
}

#[test]
fn binary_config_missing_star2_follows_have_star_2_rule() {
    let star1 = "[binary.star1.controls]\ninitial_mass = 2.5";
    let err_cases = [
        ("miss_s2_both", "evolve_both_stars = true"),
        (
            "miss_s2_twins_false",
            "evolve_both_stars = true\n\
             change_initial_model_twins_flag = true\n\
             new_model_twins_flag = false",
        ),
    ];
    for (tag, job) in err_cases {
        let (dir, cfg_path) = write_temp_config(tag, &binary_toml(job, star1));
        let err = load_binary_config(&cfg_path, &ConfigLoadOptions::default())
            .expect_err("missing star2 with have_star_2 must error");
        let _ = fs::remove_dir_all(&dir);
        match err {
            ConfigV1Error::Validation(msg) => {
                assert!(msg.contains("star2"), "{tag}: {msg}");
                assert!(
                    msg.contains("run_binary_support.f90:152-160"),
                    "{tag}: {msg}"
                );
            }
            other => panic!("{tag}: expected Validation error, got {other:?}"),
        }
    }

    let ok_cases = [
        ("miss_s2_point_mass", "evolve_both_stars = false"),
        (
            "miss_s2_init_twins",
            "evolve_both_stars = true\n\
             change_initial_model_twins_flag = true\n\
             new_model_twins_flag = true",
        ),
        (
            "miss_s2_change_twins",
            "evolve_both_stars = true\n\
             change_model_twins_flag = true\n\
             new_model_twins_flag = true",
        ),
    ];
    for (tag, job) in ok_cases {
        let (dir, cfg_path) = write_temp_config(tag, &binary_toml(job, star1));
        let bundle =
            load_binary_config(&cfg_path, &ConfigLoadOptions::default())
                .unwrap_or_else(|e| panic!("{tag}: unexpected error: {e}"));
        let _ = fs::remove_dir_all(&dir);
        assert!(bundle.star2.is_none(), "{tag}: star2 must not be built");
    }
}

#[test]
fn binary_config_unknown_component_name_is_error() {
    for bad_name in ["star3", "star0", "donor"] {
        let body = format!(
            "[binary.star1.controls]\ninitial_mass = 2.5\n\n\
             [binary.{bad_name}.controls]\ninitial_mass = 1.0"
        );
        let (dir, cfg_path) = write_temp_config(
            &format!("bad_{bad_name}"),
            &binary_toml("evolve_both_stars = false", &body),
        );
        let err = load_binary_config(&cfg_path, &ConfigLoadOptions::default())
            .expect_err("unknown component name must error");
        let _ = fs::remove_dir_all(&dir);
        match err {
            ConfigV1Error::Validation(msg) => {
                assert!(msg.contains(bad_name), "{bad_name}: {msg}");
            }
            other => {
                panic!("{bad_name}: expected Validation error, got {other:?}")
            }
        }
    }
}
