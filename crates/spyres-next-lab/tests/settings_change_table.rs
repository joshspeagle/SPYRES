// SPDX-License-Identifier: GPL-3.0-or-later
//! Self-building table check tying every entry of
//! `receipt_coverage::{RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED}` to a row in
//! `tests/settings_change_manifest.tsv` synced to the W1+W2 behavioral change
//! sweep (895 deduplicated tested rows; 901 manifest entries in 1:1 bijection
//! with `receipt_coverage.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use spyres_next_lab::intake::receipt_coverage::{
    RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct ManifestRow {
    group: String,
    name: String,
    domain: String,
    status: String,
    case_name: String,
    n_steps: usize,
    reason: String,
    last_verdict: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ManifestCounts {
    passed: usize,
    pass_weak: usize,
    pass_label: usize,
    refused_by_name: usize,
    cannot_matter: usize,
    skipped: usize,
    fail_no_change: usize,
    fail_base_rc: usize,
    fail_rc: usize,
}

impl ManifestCounts {
    fn total(self) -> usize {
        self.passed
            + self.pass_weak
            + self.pass_label
            + self.refused_by_name
            + self.cannot_matter
            + self.skipped
            + self.fail_no_change
            + self.fail_base_rc
            + self.fail_rc
    }
}

fn parse_manifest(tsv: &str) -> Result<Vec<ManifestRow>, String> {
    let mut rows = Vec::new();
    let mut lines = tsv.lines();
    let header = lines
        .next()
        .ok_or_else(|| "settings_change_manifest.tsv is empty".to_owned())?;
    let expected_hdr = "group\tname\tdomain\tstatus\tcase_for_change_test\tn_steps\tcannot_matter_reason\tlast_verdict";
    if header != expected_hdr {
        return Err(format!(
            "unexpected header: got {header:?}, want {expected_hdr:?}"
        ));
    }
    for (idx, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 8 {
            return Err(format!(
                "row {}: expected 8 tab-separated columns, got {}",
                idx + 2,
                cols.len()
            ));
        }
        let n_steps = cols[5].parse::<usize>().map_err(|e| {
            format!(
                "row {} ({}.{}): bad n_steps {:?}: {e}",
                idx + 2,
                cols[0],
                cols[1],
                cols[5]
            )
        })?;
        rows.push(ManifestRow {
            group: cols[0].to_owned(),
            name: cols[1].to_owned(),
            domain: cols[2].to_owned(),
            status: cols[3].to_owned(),
            case_name: cols[4].to_owned(),
            n_steps,
            reason: cols[6].to_owned(),
            last_verdict: cols[7].to_owned(),
        });
    }
    Ok(rows)
}

fn verify_file_line(repo_root: &Path, text: &str) -> Result<(), String> {
    for tok in text.split_whitespace() {
        let trimmed =
            tok.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ';'));
        if let Some((rel, lstr)) = trimmed.split_once(':') {
            if (rel.starts_with("crates/") || rel.starts_with("src/"))
                && !rel.contains("..")
            {
                let line_no: usize = lstr.parse().map_err(|_| {
                    format!("invalid line number in reference {trimmed:?}")
                })?;
                let path = repo_root.join(rel);
                let body = std::fs::read_to_string(&path).map_err(|e| {
                    format!("cannot read referenced file {rel}: {e}")
                })?;
                let total = body.lines().count();
                if line_no == 0 || line_no > total {
                    return Err(format!(
                        "line reference {trimmed} out of bounds (1..={total})"
                    ));
                }
                return Ok(());
            }
        }
    }
    Err(format!(
        "cannot_matter reason lacks a workspace-relative file:line: {text:?}"
    ))
}

fn validate_manifest_against_controls(
    controls: &[(&str, &str)],
    rows: &[ManifestRow],
    repo_root: &Path,
) -> Result<ManifestCounts, String> {
    let mut manifest_map: BTreeMap<(&str, &str), &ManifestRow> =
        BTreeMap::new();
    for r in rows {
        let key = (r.group.as_str(), r.name.as_str());
        if manifest_map.insert(key, r).is_some() {
            return Err(format!(
                "duplicate manifest row for {}.{}",
                r.group, r.name
            ));
        }
    }
    let mut live_set: BTreeSet<(&str, &str)> = BTreeSet::new();
    for &(g, n) in controls {
        if !live_set.insert((g, n)) {
            return Err(format!("duplicate live control {g}.{n}"));
        }
        if !manifest_map.contains_key(&(g, n)) {
            return Err(format!(
                "missing settings_change_manifest.tsv row for {g}.{n}"
            ));
        }
    }
    for &(g, n) in manifest_map.keys() {
        if !live_set.contains(&(g, n)) {
            return Err(format!(
                "stale settings_change_manifest.tsv row not in receipt_coverage: {g}.{n}"
            ));
        }
    }

    let mut counts = ManifestCounts::default();
    for r in rows {
        if r.domain.is_empty() {
            return Err(format!("empty domain for {}.{}", r.group, r.name));
        }
        match r.status.as_str() {
            "passed" => {
                if r.case_name.is_empty()
                    || r.case_name == "-"
                    || r.n_steps == 0
                    || r.last_verdict != "PASS"
                {
                    return Err(format!(
                        "passed row {}.{} requires case, n_steps > 0, and last_verdict=PASS (got case={:?}, n_steps={}, last_verdict={:?})",
                        r.group, r.name, r.case_name, r.n_steps, r.last_verdict
                    ));
                }
                counts.passed += 1;
            }
            "pass_weak" => {
                if r.case_name.is_empty()
                    || r.case_name == "-"
                    || r.n_steps == 0
                    || r.last_verdict != "PASS_WEAK"
                {
                    return Err(format!(
                        "pass_weak row {}.{} requires case, n_steps > 0, and last_verdict=PASS_WEAK",
                        r.group, r.name
                    ));
                }
                counts.pass_weak += 1;
            }
            "pass_label" => {
                if r.case_name.is_empty()
                    || r.case_name == "-"
                    || r.n_steps == 0
                    || r.last_verdict != "PASS_LABEL"
                {
                    return Err(format!(
                        "pass_label row {}.{} requires case, n_steps > 0, and last_verdict=PASS_LABEL",
                        r.group, r.name
                    ));
                }
                counts.pass_label += 1;
            }
            "refused_by_name" => {
                if r.case_name.is_empty()
                    || r.case_name == "-"
                    || r.last_verdict != "REFUSED_BY_NAME"
                {
                    return Err(format!(
                        "refused_by_name row {}.{} requires case and last_verdict=REFUSED_BY_NAME (got case={:?}, last_verdict={:?})",
                        r.group, r.name, r.case_name, r.last_verdict
                    ));
                }
                counts.refused_by_name += 1;
            }
            "cannot_matter" => {
                verify_file_line(repo_root, &r.reason)
                    .map_err(|e| format!("{}.{}: {e}", r.group, r.name))?;
                counts.cannot_matter += 1;
            }
            "skipped" => {
                if r.last_verdict != "SKIPPED" {
                    return Err(format!(
                        "skipped row {}.{} requires last_verdict=SKIPPED",
                        r.group, r.name
                    ));
                }
                counts.skipped += 1;
            }
            "fail_no_change" => {
                if r.last_verdict != "FAIL_NO_CHANGE" {
                    return Err(format!(
                        "fail_no_change row {}.{} requires last_verdict=FAIL_NO_CHANGE",
                        r.group, r.name
                    ));
                }
                counts.fail_no_change += 1;
            }
            "fail_base_rc" => {
                if r.last_verdict != "FAIL_BASE_RC" {
                    return Err(format!(
                        "fail_base_rc row {}.{} requires last_verdict=FAIL_BASE_RC",
                        r.group, r.name
                    ));
                }
                counts.fail_base_rc += 1;
            }
            "fail_rc" => {
                if r.last_verdict != "FAIL_RC" {
                    return Err(format!(
                        "fail_rc row {}.{} requires last_verdict=FAIL_RC",
                        r.group, r.name
                    ));
                }
                counts.fail_rc += 1;
            }
            other => {
                return Err(format!(
                    "unknown status {other:?} for {}.{}",
                    r.group, r.name
                ));
            }
        }
    }
    Ok(counts)
}

fn load_repo_root_and_rows() -> (std::path::PathBuf, Vec<ManifestRow>) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root two levels above crate")
        .to_path_buf();
    let tsv_path = manifest_dir.join("tests/settings_change_manifest.tsv");
    let body = std::fs::read_to_string(&tsv_path).expect("read manifest TSV");
    let rows = parse_manifest(&body).expect("parse manifest TSV");
    (repo_root, rows)
}

#[test]
fn every_receipt_coverage_control_has_valid_change_manifest_row() {
    let (repo_root, rows) = load_repo_root_and_rows();
    let controls: Vec<(&str, &str)> = RECEIPTED_CONTROLS
        .iter()
        .map(|c| (c.group, c.name))
        .chain(UNRECEIPTED_HONOURED.iter().map(|c| (c.group, c.name)))
        .collect();
    let counts =
        validate_manifest_against_controls(&controls, &rows, &repo_root)
            .expect("manifest must be a 1:1 bijection with receipt_coverage");
    assert_eq!(counts.total(), controls.len());
    assert!(
        counts.passed >= 355,
        "expected >= 355 passed rows synced with W1+W2 tracker, got {}",
        counts.passed
    );
    assert!(
        counts.pass_weak >= 96,
        "expected >= 96 pass_weak rows synced with W1+W2 tracker, got {}",
        counts.pass_weak
    );
    assert!(
        counts.pass_label >= 4,
        "expected >= 4 pass_label rows synced with W1+W2 tracker, got {}",
        counts.pass_label
    );
    assert!(
        counts.refused_by_name >= 89,
        "expected >= 89 refused_by_name rows synced with W1+W2 tracker, got {}",
        counts.refused_by_name
    );
    assert!(
        counts.cannot_matter >= 15,
        "expected >= 15 cannot_matter rows with file:line, got {}",
        counts.cannot_matter
    );
}

#[test]
fn missing_control_from_manifest_fails_with_exact_name() {
    let (repo_root, rows) = load_repo_root_and_rows();
    let mut controls: Vec<(&str, &str)> = RECEIPTED_CONTROLS
        .iter()
        .map(|c| (c.group, c.name))
        .chain(UNRECEIPTED_HONOURED.iter().map(|c| (c.group, c.name)))
        .collect();
    controls.push(("controls", "fake_unlisted_control"));
    let err = validate_manifest_against_controls(&controls, &rows, &repo_root)
        .expect_err("fake control without manifest row must fail");
    assert!(
        err.contains("controls.fake_unlisted_control"),
        "error did not name missing control: {err}"
    );
}

#[test]
fn stale_manifest_row_fails_bijection_check() {
    let (repo_root, rows) = load_repo_root_and_rows();
    let mut controls: Vec<(&str, &str)> = RECEIPTED_CONTROLS
        .iter()
        .map(|c| (c.group, c.name))
        .chain(UNRECEIPTED_HONOURED.iter().map(|c| (c.group, c.name)))
        .collect();
    let dropped = controls.pop().expect("non-empty live control list");
    let err = validate_manifest_against_controls(&controls, &rows, &repo_root)
        .expect_err("stale manifest row not in live controls must fail");
    let needle = format!("{}.{}", dropped.0, dropped.1);
    assert!(
        err.contains(&needle),
        "error did not name stale control {needle}: {err}"
    );
}
