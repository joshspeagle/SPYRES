// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and validation tests for `spyres-config/1` Option B star intake
//! (`#1827`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_schema::provenance::WriteKind;
use spyres_star::controls::digest::{
    diff_star_bundle_controls, digest_star_bundle_controls,
};
use spyres_star::inlist::config_intake::{
    load_star_config, load_star_config_for_audit,
};
use spyres_star::inlist::config_v1::{ConfigLoadOptions, ConfigV1Error};
use spyres_utils::sha256::compute_sha256_bytes;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_k3_star_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn star_config_loads_multi_stage_without_bleed_through_and_preserves_bits() {
    let dir = temp_dir("stages");
    let cfg_path = dir.join("spyres.toml");
    let text = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"

[run]
suite = "star"
physics = "mesa-26.4.1"
arithmetic = "strict"
backend = "rust"

[extras]
language = "none"

[controls]
initial_mass = 1.5
mesh_delta_coeff = 1.25
"overshoot_f(:)" = 0.0
"overshoot_f(1)" = 0.016

[colors]
# empty validated table

[[stages]]
name = "stage_1"
handoff = "fresh"

[stages.inputs]
initial_state = "pre_ms"

[stages.controls]
max_model_number = 50
"overshoot_f(1)" = 0.02

[[stages]]
name = "stage_2"
handoff = "saved_model"
input_model = "a.mod"
output_model = "b.mod"

[stages.controls]
max_model_number = 100
"#;
    fs::write(&cfg_path, text).expect("write config");
    let loaded = load_star_config(&cfg_path, &ConfigLoadOptions::default())
        .expect("load valid config");
    assert_eq!(loaded.stages.len(), 2);

    let s1 = &loaded.stages[0];
    let s2 = &loaded.stages[1];
    assert_eq!(s1.controls.max_model_number, Some(50));
    assert_eq!(s2.controls.max_model_number, Some(100));
    assert_eq!(s1.controls.initial_mass.to_bits(), 1.5_f64.to_bits());
    assert_eq!(s2.controls.initial_mass.to_bits(), 1.5_f64.to_bits());
    assert_eq!(
        s1.controls.mix_wind.overshoot_sets[0].f.to_bits(),
        0.02_f64.to_bits()
    );
    // Stage 1 override must NOT bleed into stage 2.
    assert_eq!(
        s2.controls.mix_wind.overshoot_sets[0].f.to_bits(),
        0.016_f64.to_bits()
    );
    assert!(s1.job.create_pre_ms_model);
    assert!(s2.bundle.sections.contains_key("colors"));
    assert!(s1
        .controls
        .write_log()
        .events()
        .iter()
        .any(|e| e.key == "initial_mass" && e.kind == WriteKind::StageDefault));
    assert!(s1
        .controls
        .write_log()
        .events()
        .iter()
        .any(|e| e.key == "max_model_number"
            && e.kind == WriteKind::InlistAssignment));

    let d1 = digest_star_bundle_controls(
        &s1.job,
        &s1.controls,
        &s1.eos_config,
        &s1.kap_config,
    );
    let d2 = digest_star_bundle_controls(
        &s2.job,
        &s2.controls,
        &s2.eos_config,
        &s2.kap_config,
    );
    assert_ne!(d1, d2);
    let diffs = diff_star_bundle_controls(
        &s1.job,
        &s1.controls,
        &s1.eos_config,
        &s1.kap_config,
        &s1.job,
        &s1.controls,
        &s1.eos_config,
        &s1.kap_config,
    );
    assert_eq!(diffs, [] as [(String, String, String); 0]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn star_config_rejects_unported_stub_unknown_keys_includes_and_bad_sha() {
    let dir = temp_dir("reject");
    let cfg_path = dir.join("spyres.toml");

    // 1. unported_fortran_stub fails closed on load_star_config
    let stub_cfg = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[extras]
language = "rust"
status = "unported_fortran_stub"
fortran_source = "src/run_star_extras.f90"
detected_hooks = ["other_wind"]
"#;
    fs::write(&cfg_path, stub_cfg).expect("write stub config");
    assert!(matches!(
        load_star_config(&cfg_path, &ConfigLoadOptions::default()),
        Err(ConfigV1Error::UnportedFortranExtras { .. })
    ));
    // Audit-only loader permits inspection for digest comparisons.
    assert!(load_star_config_for_audit(
        &cfg_path,
        &ConfigLoadOptions::default()
    )
    .is_ok());

    // 2. Unexpanded include directive fails closed.
    let inc_cfg = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[controls]
"read_extra_controls_inlist(1)" = true
"#;
    fs::write(&cfg_path, inc_cfg).expect("write inc config");
    assert!(matches!(
        load_star_config(&cfg_path, &ConfigLoadOptions::default()),
        Err(ConfigV1Error::Validation(_))
    ));

    // 3. Overlapping slices rejected.
    let slice_cfg = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[controls]
"overshoot_f(1:3)" = 0.01
"overshoot_f(2)" = 0.02
"#;
    fs::write(&cfg_path, slice_cfg).expect("write slice config");
    assert!(matches!(
        load_star_config(&cfg_path, &ConfigLoadOptions::default()),
        Err(ConfigV1Error::Validation(_))
    ));

    // 4. [inputs.sha256] mismatch rejected.
    fs::write(dir.join("m.mod"), b"payload").expect("write model");
    let bad_sha = compute_sha256_bytes(b"other");
    let sha_cfg = format!(
        r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[inputs]
initial_state = "model_file"
load_model = "m.mod"
[inputs.sha256]
load_model = "{bad_sha}"
"#
    );
    fs::write(&cfg_path, sha_cfg).expect("write sha config");
    assert!(matches!(
        load_star_config(&cfg_path, &ConfigLoadOptions::default()),
        Err(ConfigV1Error::Validation(_))
    ));

    // 5. Reserved handoff = "in_memory" rejected.
    let mem_cfg = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "s1"
handoff = "in_memory"
"#;
    fs::write(&cfg_path, mem_cfg).expect("write in_memory config");
    assert!(matches!(
        load_star_config(&cfg_path, &ConfigLoadOptions::default()),
        Err(ConfigV1Error::Validation(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn star_config_supports_multi_stars_block() {
    let dir = temp_dir("multistar");
    let cfg_path = dir.join("spyres.toml");
    let text = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[multi_stars.multi_stars_job]
num_stars = 2
"restart_names(1)" = "inlist1"
"restart_names(2)" = "inlist2"
[multi_stars.star1.controls]
initial_mass = 1.0
[multi_stars.star2.controls]
initial_mass = 2.0
"#;
    fs::write(&cfg_path, text).expect("write multi_stars config");
    let bundle = load_star_config(&cfg_path, &ConfigLoadOptions::default())
        .expect("load multi_stars config");
    let ms = bundle.multi_stars.expect("multi_stars present");
    assert_eq!(ms.stars.len(), 2);
    assert_eq!(
        ms.stars[0].controls.initial_mass.to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        ms.stars[1].controls.initial_mass.to_bits(),
        2.0_f64.to_bits()
    );
    let _ = fs::remove_dir_all(&dir);
}
