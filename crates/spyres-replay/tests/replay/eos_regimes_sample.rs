// SPDX-License-Identifier: GPL-3.0-or-later
//! Replay of committed samples of MESA `26.4.1` site-6 EOS captures
//! covering `HELM`, `HELM+FreeEOS`, `FreeEOS`, `FreeEOS+Skye`, `Skye`,
//! cool `OPAL/SCVH`, and `OPAL/SCVH+FreeEOS` (`#1505`).
//!
//! Fixture under `tests/data/`:
//! - `eos_regimes_sample.replay`: `79` `EOS` records (`16` pure `HELM` from
//!   `star/carbon_kh`, `20` `HELM+FreeEOS` / `FreeEOS` / `FreeEOS+Skye` /
//!   `Skye` from `star/wd_c_core_ignition`, `16` cool `OPAL/SCVH` and
//!   `OPAL/SCVH+FreeEOS` from `star/irradiated_planet`, `12` from
//!   `star/make_env`, and `15` neutron-star carbon crust records from
//!   `star/ns_c`).

#![forbid(unsafe_code)]

use std::io::Cursor;

use spyres_eos::{EosConfig, EosError, EosEvalOutput};
use spyres_replay::eos::{eos_config_from_map, replay_eos_with_eval};
use spyres_replay::record::{FormatError, Record};
use spyres_replay::registry::{KernelHandler, ReplayRegistry};
use spyres_replay::spec::{ConfigMap, FamilySpec};
use spyres_replay::turb::Replayed;

const EOS_REGIMES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/eos_regimes_sample.replay"
));

#[derive(Default)]
struct TableIoHandler {
    cfg: Option<EosConfig>,
}

impl KernelHandler for TableIoHandler {
    fn configure(&mut self, cfg: &ConfigMap) -> Result<(), FormatError> {
        self.cfg = Some(eos_config_from_map(cfg)?);
        Ok(())
    }

    fn replay(
        &mut self,
        rec: &Record,
        _spec: &FamilySpec,
    ) -> Result<Replayed, FormatError> {
        let cfg = self.cfg.as_ref().expect("configured");
        replay_eos_with_eval(
            rec,
            cfg,
            |_, _, _, _, _, _, _| -> Result<Vec<EosEvalOutput>, EosError> {
                Err(EosError::TableIo {
                    context: "load1_eosdt_table",
                    detail: String::from("nonexistent table"),
                })
            },
        )
    }
}

fn replay(text: &str) -> spyres_replay::ReplaySummary {
    spyres_replay::replay(Cursor::new(text)).expect("sample replays")
}

#[test]
fn eos_regimes_sample_replays_bit_identically_across_configs_and_sites() {
    let expected_cases = [
        "star/carbon_kh",
        "star/wd_c_core_ignition",
        "star/irradiated_planet",
        "star/make_env",
        "star/ns_c",
    ];
    let lines: Vec<&str> = EOS_REGIMES.lines().collect();
    let cfg_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| line.starts_with("CONFIG EOS ").then_some(i))
        .collect();
    assert_eq!(cfg_indices.len(), expected_cases.len());
    for (idx, case_id) in cfg_indices.iter().zip(expected_cases) {
        assert!(*idx > 0);
        assert_eq!(lines[idx - 1], format!("# case: {case_id}"));
    }
    let expected_calls =
        lines.iter().filter(|line| line.starts_with("EOS ")).count();
    assert!(expected_calls > 0);

    let summary = replay(EOS_REGIMES);
    for prefix in [
        "mesa_version:",
        "compiler:",
        "mesa_sdk_version:",
        "omp_num_threads:",
        "inlist_sha256:",
        "sample:",
    ] {
        assert!(
            summary.header.iter().any(|h| h.starts_with(prefix)),
            "missing provenance header entry starting with {prefix}"
        );
    }
    let eos = &summary.families["EOS"];
    assert_eq!(eos.calls, expected_calls);
    assert_eq!(eos.identical, expected_calls, "{:?}", eos.first);
    assert!(eos.not_replayed.is_empty(), "{:?}", eos.not_replayed);
    assert!(summary.all_identical());
}

#[test]
fn toggled_use_free_eos_in_wd_c_core_ignition_changes_replay_results() {
    let toggled = EOS_REGIMES.replace("use_FreeEOS=T", "use_FreeEOS=F");
    assert_ne!(toggled, EOS_REGIMES);
    let summary = replay(&toggled);
    let eos = &summary.families["EOS"];
    assert!(
        eos.identical < eos.calls,
        "expected use_FreeEOS toggle to change EOS replay results"
    );
}

#[test]
fn mesa_nonzero_ierr_requires_eval_error_not_success_or_mismatch() {
    let first_eos_idx = EOS_REGIMES
        .lines()
        .position(|line| line.starts_with("EOS "))
        .expect("has EOS line");
    let mut lines: Vec<String> =
        EOS_REGIMES.lines().map(ToString::to_string).collect();
    let orig = lines[first_eos_idx].clone();

    // Force `out_ierr = -1` on a valid `ierr = 0` MESA row -> SPYRES Ok vs MESA -1 must report diff.
    let mut fields: Vec<String> =
        orig.split(' ').map(ToString::to_string).collect();
    fields[16] = String::from("-1");
    lines[first_eos_idx] = fields.join(" ");
    let summary_ok_vs_err = replay(&(lines.join("\n") + "\n"));
    let eos_mismatch = &summary_ok_vs_err.families["EOS"];
    assert_eq!(eos_mismatch.identical, eos_mismatch.calls - 1);

    // Force `logRho = -30.0` (below LOG_RHO_FLOOR = -25) with `out_ierr = -1` -> floor error matches.
    let mut floor_fields: Vec<String> =
        orig.split(' ').map(ToString::to_string).collect();
    floor_fields[9] = format!("{:016X}", (-30.0_f64).to_bits());
    floor_fields[16] = String::from("-1");
    lines[first_eos_idx] = floor_fields.join(" ");
    let summary_floor_match = replay(&(lines.join("\n") + "\n"));
    assert!(summary_floor_match.all_identical());

    // Force `logRho = -30.0` with `out_ierr = 0` -> floor error vs MESA 0 must report diff.
    floor_fields[16] = String::from("0");
    lines[first_eos_idx] = floor_fields.join(" ");
    let summary_floor_vs_ok = replay(&(lines.join("\n") + "\n"));
    assert_eq!(
        summary_floor_vs_ok.families["EOS"].identical,
        summary_floor_vs_ok.families["EOS"].calls - 1
    );

    // Non-'mesa' eosDT_file_prefix is rejected cleanly at CONFIG EOS validation.
    let bad_prefix = EOS_REGIMES.replace(
        "eosDT_file_prefix='mesa'",
        "eosDT_file_prefix='nonexistent'",
    );
    assert_ne!(bad_prefix, EOS_REGIMES);
    assert!(spyres_replay::replay(Cursor::new(bad_prefix)).is_err());

    // EosError::TableIo on an upstream out_ierr = -1 row must yield NotReplayed and !all_identical.
    let opal_case_line = EOS_REGIMES
        .lines()
        .position(|line| line == "# case: star/irradiated_planet")
        .expect("has irradiated_planet block");
    let opal_cfg_line =
        EOS_REGIMES.lines().nth(opal_case_line + 1).expect("cfg");
    let opal_eos_line = EOS_REGIMES
        .lines()
        .skip(opal_case_line + 2)
        .find(|line| line.starts_with("EOS "))
        .expect("has opal row");
    let mut opal_fields: Vec<String> =
        opal_eos_line.split(' ').map(ToString::to_string).collect();
    opal_fields[16] = String::from("-1");
    let mut header_and_schema: Vec<String> = EOS_REGIMES
        .lines()
        .take_while(|line| !line.starts_with("# case: star/"))
        .map(ToString::to_string)
        .collect();
    header_and_schema.push(String::from("# case: star/irradiated_planet"));
    header_and_schema.push(opal_cfg_line.to_string());
    header_and_schema.push(opal_fields.join(" "));
    let mini_capture = header_and_schema.join("\n") + "\n";

    let mut reg = ReplayRegistry::builtin();
    reg.register_kernel("EOS", Box::new(TableIoHandler::default()));
    let summary_table_io = reg
        .replay(Cursor::new(mini_capture))
        .expect("parses mini capture");
    let eos_io = &summary_table_io.families["EOS"];
    assert_eq!(eos_io.not_replayed.len(), 1);
    assert!(eos_io.not_replayed[0].contains("eos table I/O error"));
    assert!(!summary_table_io.all_identical());

    // EosError::TableIo on an upstream out_ierr = 0 row must report an ierr
    // departure (mismatch), never NotReplayed or identical.
    opal_fields[16] = String::from("0");
    *header_and_schema
        .last_mut()
        .expect("non-empty mini capture lines") = opal_fields.join(" ");
    let mini_capture_ok = header_and_schema.join("\n") + "\n";
    let mut reg_ok = ReplayRegistry::builtin();
    reg_ok.register_kernel("EOS", Box::new(TableIoHandler::default()));
    let summary_table_io_ok = reg_ok
        .replay(Cursor::new(mini_capture_ok))
        .expect("parses mini capture");
    let eos_io_ok = &summary_table_io_ok.families["EOS"];
    assert_eq!(eos_io_ok.calls, 1);
    assert_eq!(eos_io_ok.identical, 0);
    assert_eq!(eos_io_ok.not_replayed, Vec::<String>::new());
    assert!(!summary_table_io_ok.all_identical());
}
