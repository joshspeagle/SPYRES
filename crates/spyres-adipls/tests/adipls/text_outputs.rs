// SPDX-License-Identifier: GPL-3.0-or-later
//! The text files ADIPLS writes in the five MESA `26.4.1` astero cases
//! (`#171`): `ttt.adipls.prt` (unit 9 once `openfc` connects it, first call
//! only, since `istdpp` is `save`d), `fort.9` (unit 9 on later calls, after
//! label 90 closed it), `adipls.stdout` (the unit astero connects before
//! every call, `astero/private/adipls_support.f90:365-382`) and
//! `adipls-status.log`, and the short summaries `ttt.adipls.ssm` (unit 15,
//! first call) and `fort.15` (unit 15, later calls), whose word 7 is masked
//! in the reference: upstream writes an unset stack word there
//! (`benchmarks/fortran_mesa/adipls_ssm_word7`) and SPYRES writes `0`
//! (Deferred bug #1654).
//!
//! Each case replays every call of the `mesa_adipls_captures` bundle on a
//! fresh solver, connecting unit 29 to `adipls.stdout` before each call as
//! astero does, and compares the four files byte for byte with the files
//! of the MESA run committed in
//! `benchmarks/fortran_mesa/adipls_text_outputs/<case>/`
//! (recipe `benchmarks/fortran_mesa/recipes/adipls_text_outputs.toml`).

use std::path::{Path, PathBuf};

use spyres_adipls::{parse_adipls_pruned_in, AdiplsControlState, AdiplsSolver};

use crate::modes_parity::{
    build_controls, captures_root_or_not_run, read_all_call_rows,
    read_amdl_bin_strict, ADIPLS_PRUNED_IN,
};

const FILES: [&str; 4] = [
    "ttt.adipls.prt",
    "fort.9",
    "adipls.stdout",
    "adipls-status.log",
];

/// Unformatted short-summary files: 7-word records between 4-byte markers.
const SSM_FILES: [&str; 2] = ["ttt.adipls.ssm", "fort.15"];

/// Bytes of one `ssummm` or `ssmmod` record with its markers.
const SSM_RECORD: usize = 4 + 7 * 8 + 4;

/// Word 7 of every record of a short-summary file set to `0` (#1654).
fn mask_ssm_word7(bytes: &[u8]) -> Vec<u8> {
    assert_eq!(bytes.len() % SSM_RECORD, 0, "short-summary record length");
    let mut out = bytes.to_vec();
    for rec in out.chunks_mut(SSM_RECORD) {
        assert_eq!(&rec[..4], &56_u32.to_le_bytes(), "record marker");
        rec[4 + 48..4 + 56].fill(0);
    }
    out
}

/// `iounit_dev_null` of the MESA runs (`alloc_iounit`).
const STDOUT_UNIT: i32 = 29;

fn reference_dir(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/adipls_text_outputs")
        .join(case)
}

/// The first differing line of two texts, for the failure message.
fn first_difference(got: &[u8], want: &[u8]) -> String {
    let g: Vec<&[u8]> = got.split(|&b| b == b'\n').collect();
    let w: Vec<&[u8]> = want.split(|&b| b == b'\n').collect();
    for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
        if a != b {
            return format!(
                "line {}:\n  got  {:?}\n  want {:?}",
                i + 1,
                String::from_utf8_lossy(a),
                String::from_utf8_lossy(b)
            );
        }
    }
    format!("line counts differ: got {} want {}", g.len(), w.len())
}

/// Replays one case and returns the mismatching files.
fn replay_case(captures: &Path, case: &str) -> Vec<String> {
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN)
        .expect("parse ADIPLS_PRUNED_IN");
    let base = AdiplsControlState::from_input(&input);
    let dir = crate::io_dir();
    let tap_dir = captures.join(case).join("a0tap");
    {
        let solver = AdiplsSolver::new(input).with_io_dir(dir.clone());
        let mut cached = String::new();
        let mut model = None;
        for row in read_all_call_rows(&tap_dir.join("calls.tsv")) {
            if row.amdl_file != cached {
                model = Some(read_amdl_bin_strict(
                    &tap_dir.join(&row.amdl_file),
                    row.nn,
                ));
                cached.clone_from(&row.amdl_file);
            }
            let (data, x, aa) = model.as_ref().unwrap();
            solver
                .connect_stdout(STDOUT_UNIT, "adipls.stdout")
                .expect("connect adipls.stdout");
            solver
                .run_call(&build_controls(&base, &row), x, aa, *data)
                .unwrap_or_else(|e| {
                    panic!("{case} call {} failed: {e}", row.call_id)
                });
        }
    }
    let mut bad = Vec::new();
    for f in FILES {
        let want = std::fs::read(reference_dir(case).join(f))
            .unwrap_or_else(|e| panic!("reference {case}/{f}: {e}"));
        let got = std::fs::read(dir.join(f)).unwrap_or_default();
        if got != want {
            bad.push(format!("{case}/{f}: {}", first_difference(&got, &want)));
        }
    }
    for f in SSM_FILES {
        let want = std::fs::read(reference_dir(case).join(f))
            .unwrap_or_else(|e| panic!("reference {case}/{f}: {e}"));
        let got = std::fs::read(dir.join(f)).unwrap_or_default();
        if got != mask_ssm_word7(&want) {
            let at = got
                .iter()
                .zip(mask_ssm_word7(&want))
                .position(|(a, b)| *a != b);
            bad.push(format!(
                "{case}/{f}: {} bytes vs {}, first differing byte {at:?}",
                got.len(),
                want.len()
            ));
        }
    }
    bad
}

#[test]
fn test_adipls_text_and_ssm_outputs_of_five_astero_cases_match_mesa_bytes() {
    let Some(captures) = captures_root_or_not_run() else {
        return;
    };
    let mut bad = Vec::new();
    for case in [
        "astero_adipls",
        "surface_effects",
        "example_astero",
        "fast_simplex",
        "fast_scan_grid",
    ] {
        bad.extend(replay_case(&captures, case));
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
