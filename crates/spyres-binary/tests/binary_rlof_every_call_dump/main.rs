// SPDX-License-Identifier: GPL-3.0-or-later
//! Writes the SPYRES side of the every-call comparison of the original binary
//! RLOF fixture (`benchmarks/fortran_mesa/binary_rlof_fixture/instrumented/`,
//! `#342`): a step dump with per-zone records at every donor solver call of
//! models 1 and 2, and the step trace that classifies each model-2 retry.
//!
//! Ignored by default (about 3 minutes, about 100 MB of output). Run with
//! `SPYRES_RLOF_DUMP_DIR=<empty directory>` and `--ignored`; it writes
//! `dump.txt` and `trace.jsonl` there.
//!
//! This file holds a single test: the dump's settings are read from the
//! environment once per process.

#![forbid(unsafe_code)]
#[path = "../common/mod.rs"]
mod common;

use spyres_binary::DefaultBinaryExtras;
use spyres_const::SECYER;

#[test]
#[ignore = "writes about 100 MB; run on demand for the #342 comparison"]
fn rlof_fixture_every_call_dump_models_1_and_2() {
    let out = std::path::PathBuf::from(
        std::env::var("SPYRES_RLOF_DUMP_DIR")
            .expect("set SPYRES_RLOF_DUMP_DIR to an empty output directory"),
    );
    std::fs::create_dir_all(&out).expect("create output directory");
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
    sys.controls.fr_hard = 1.0e-5;
    sys.donor.controls.max_number_retries = 40;
    let dt2 = dt1.max(1.0e4 * SECYER);
    let _ = sys
        .try_step_with_extras(dt2, &mut DefaultBinaryExtras)
        .expect_err("model 2 stops on max_number_retries");
}
