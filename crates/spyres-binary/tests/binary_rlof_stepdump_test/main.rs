// SPDX-License-Identifier: GPL-3.0-or-later
//! The step dump (`SPYRES_STEPDUMP`, `#372`) of the original binary RLOF
//! fixture's model 1 reproduces the instrumented MESA `26.4.1` tables
//! (`benchmarks/fortran_mesa/binary_rlof_fixture/instrumented/`): the donor's
//! `lnd lnT lnR L` at the first solver call bit for bit in all zones (the
//! `rho = dm/dV` finding of `#363`), and MESA's 82 solver calls of models 1
//! and 2 with the same `dt`, `residual_norm` and `max_residual` bit for bit
//! (`#358`, `#363`, `#342`, `#1943`). Model 2 is the `fr_hard = 1e-5` model of
//! `binary_evolve::binary_counters`, which MESA stops on
//! `max_number_retries`.
//!
//! The dump is read through its own records, so this also checks the record
//! writer against MESA. Composition is not compared: it still differs from
//! MESA by about 4e-13 relative after ZAMS interpolation (`#360`).
//!
//! This file holds a single test: the dump's settings are read from the
//! environment once per process.

#![forbid(unsafe_code)]
#[path = "../common/mod.rs"]
mod common;
use std::path::PathBuf;

use spyres_binary::DefaultBinaryExtras;
use spyres_const::SECYER;

/// Reads a reference table: rows of hex bit patterns after the `#` header
/// and the column-name line, each row as its tab-separated fields.
fn read_table(name: &str) -> Vec<Vec<String>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/binary_rlof_fixture/instrumented")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("missing MESA reference {}: {e}", path.display())
    });
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split('\t').map(str::to_string).collect())
        .collect()
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).expect("hex bit pattern")
}

#[test]
fn rlof_fixture_models_1_2_stepdump_matches_mesa_26_4_1() {
    let dump = std::env::temp_dir()
        .join(format!("spyres-rlof-stepdump-{}.txt", std::process::id()));
    let rates_cache = std::env::temp_dir()
        .join(format!("spyres-rlof-rates-cache-{}", std::process::id()));
    let _ = std::fs::remove_file(&dump);
    let _ = std::fs::remove_dir_all(&rates_cache);
    std::fs::create_dir_all(&rates_cache).expect("create test rates cache");
    std::env::set_var("SPYRES_RATES_CACHE", &rates_cache);
    std::env::set_var("SPYRES_STEPDUMP", &dump);
    std::env::set_var("SPYRES_STEPDUMP_STEPS", "2");

    let mut sys = common::build_rlof_binary_original();
    let (dt1, _) = sys
        .try_step_with_extras(1.0e3 * SECYER, &mut DefaultBinaryExtras)
        .expect("model 1");
    // The model-2 settings of `binary_counters.rs`
    // (`test_binary_original_fixture_matches_mesa_26_4_1_first_model`).
    sys.override_control("binary_controls", "fr_hard", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e-5), "test:binary_evolve", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_number_retries = 40;
    }).unwrap();
    let _ = sys
        .try_step_with_extras(dt1.max(1.0e4 * SECYER), &mut DefaultBinaryExtras)
        .expect_err("model 2 stops on max_number_retries");
    let text = std::fs::read_to_string(&dump).expect("step dump written");
    let _ = std::fs::remove_file(&dump);
    let _ = std::fs::remove_dir_all(&rates_cache);

    // Donor (star 1) records of models 1 and 2.
    let all: Vec<Vec<&str>> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|p| p.len() > 3 && p[1] == "1")
        .collect();
    let recs: Vec<Vec<&str>> =
        all.iter().filter(|p| p[2] == "1").cloned().collect();

    let mesa_state = read_table("first_call_state_26_4_1.tsv");
    let state: Vec<&Vec<&str>> =
        recs.iter().filter(|p| p[0] == "STATE").collect();
    assert_eq!(state.len(), mesa_state.len(), "zones in STATE records");
    let names = ["lnd", "lnT", "lnR", "L"];
    for (j, name) in names.iter().enumerate() {
        let diff: Vec<usize> = state
            .iter()
            .zip(&mesa_state)
            .filter(|(p, m)| hex(p[4 + j]) != hex(&m[1 + j]))
            .map(|(p, _)| p[3].parse().expect("zone"))
            .collect();
        assert!(
            diff.is_empty(),
            "{name} at the first call differs from MESA 26.4.1 in {} zones, \
             first at k = {:?}",
            diff.len(),
            diff.first()
        );
    }

    // `CALL id model dt residual_norm max_residual k j` against the table's
    // `call model dt residual_norm max_residual`.
    let mesa_calls = read_table("solver_calls_26_4_1.tsv");
    let calls: Vec<&Vec<&str>> =
        all.iter().filter(|p| p[0] == "CALL").collect();
    assert_eq!(
        calls.iter().filter(|p| p[2] == "1").count(),
        44,
        "MESA 26.4.1: 44 donor solver calls in model 1"
    );
    assert_eq!(
        calls.len(),
        mesa_calls.len(),
        "MESA 26.4.1: 82 solver calls"
    );
    for (i, (p, m)) in calls.iter().zip(&mesa_calls).enumerate() {
        assert_eq!(p[2], m[1], "model of solver call {}", i + 1);
        for (j, name) in
            ["dt", "residual_norm", "max_residual"].iter().enumerate()
        {
            assert_eq!(
                hex(p[3 + j]),
                hex(&m[2 + j]),
                "{name} of solver call {} (model {})",
                i + 1,
                m[1]
            );
        }
    }
}
