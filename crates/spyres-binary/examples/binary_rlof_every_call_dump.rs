// SPDX-License-Identifier: GPL-3.0-or-later
//! Writes the SPYRES side of the every-call comparison of the original binary
//! RLOF fixture (`benchmarks/fortran_mesa/binary_rlof_fixture/instrumented/`,
//! `#342`): a step dump with per-zone records at every donor solver call of
//! models 1 and 2, and the step trace that classifies each model-2 retry.
//!
//! A diagnostic, not a test (about 3 minutes, about 100 MB of output).
//!
//! Usage:
//! `cargo run --profile ci -p spyres-binary --example \
//!    binary_rlof_every_call_dump -- <empty output directory>`
//!
//! It writes `dump.txt` and `trace.jsonl` to the output directory.

#![forbid(unsafe_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use spyres_binary::DefaultBinaryExtras;
use spyres_const::SECYER;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!(
            "usage: binary_rlof_every_call_dump <empty output directory>"
        );
        std::process::exit(2);
    }
    let out = std::path::PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out).expect("create output directory");
    if std::fs::read_dir(&out)
        .expect("read output directory")
        .next()
        .is_some()
    {
        eprintln!("{} is not empty", out.display());
        std::process::exit(2);
    }
    // The step dump and step trace read these once per process, so they
    // are set before the first step.
    std::env::set_var("SPYRES_STEPDUMP", out.join("dump.txt"));
    std::env::set_var("SPYRES_STEPDUMP_STEPS", "2");
    std::env::set_var("SPYRES_STEPDUMP_EVERY_CALL", "1");
    std::env::set_var("SPYRES_STEP_TRACE", "0");
    std::env::set_var("SPYRES_STEP_TRACE_FILE", out.join("trace.jsonl"));

    // The model-2 settings of `binary_counters.rs`
    // (`test_binary_original_fixture_matches_mesa_26_4_1_first_model`).
    let mut sys = common::build_rlof_binary_original();
    let (dt1, _) = sys
        .try_step_with_extras(1.0e3 * SECYER, &mut DefaultBinaryExtras)
        .expect("model 1");
    sys.override_control(
        "binary_controls",
        "fr_hard",
        None,
        &spyres_schema::provenance::ProvenanceValue::float(1.0e-5),
        "example:binary_rlof_every_call_dump",
        "configure model 2 fr_hard",
    )
    .expect("override fr_hard");
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_number_retries = 40;
    }).unwrap();
    let dt2 = dt1.max(1.0e4 * SECYER);
    let err = sys
        .try_step_with_extras(dt2, &mut DefaultBinaryExtras)
        .expect_err("model 2 stops on max_number_retries");
    println!("model 2 stopped as MESA does: {err}");
    for name in ["dump.txt", "trace.jsonl"] {
        let len = std::fs::metadata(out.join(name)).map_or(0, |m| m.len());
        assert!(len > 0, "{name} is missing or empty");
    }
}
