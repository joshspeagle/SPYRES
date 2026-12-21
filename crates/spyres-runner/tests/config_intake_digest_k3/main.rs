// SPDX-License-Identifier: GPL-3.0-or-later
//! Manifest structure check for the K3 config-intake harness (`#1827`).
//!
//! The Python-driven 106-case digest and live three-suite runner lives in
//! `examples/config_intake_k3.rs` and is invoked by
//! `tests/migrate/test_config_intake_k3.py`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

fn parse_manifest_cases(manifest_path: &Path) -> Vec<(String, String)> {
    let text = fs::read_to_string(manifest_path).expect("read case manifest");
    let mut out = Vec::new();
    let mut in_case = false;
    let mut suite: Option<String> = None;
    let mut case_name: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line == "[[cases]]" {
            if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
                out.push((s, c));
            }
            in_case = true;
            continue;
        }
        if line.starts_with('[') {
            if in_case {
                if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
                    out.push((s, c));
                }
                in_case = false;
            }
            continue;
        }
        if !in_case {
            continue;
        }
        if let Some(rest) = line.strip_prefix("suite =") {
            suite = Some(rest.trim().trim_matches('"').to_owned());
        } else if let Some(rest) = line.strip_prefix("case =") {
            case_name = Some(rest.trim().trim_matches('"').to_owned());
        }
    }
    if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
        out.push((s, c));
    }
    out
}

#[test]
fn k3_manifest_lists_106_cases_across_all_three_suites() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root");
    let manifest_path =
        repo_root.join("benchmarks/history_harness/case_manifest.toml");
    let cases = parse_manifest_cases(&manifest_path);
    assert_eq!(cases.len(), 106, "expected 106 manifest cases");
    let star = cases.iter().filter(|(s, _)| s == "star").count();
    let binary = cases.iter().filter(|(s, _)| s == "binary").count();
    let astero = cases.iter().filter(|(s, _)| s == "astero").count();
    assert_eq!(star, 90, "expected 90 star cases");
    assert_eq!(binary, 8, "expected 8 binary cases");
    assert_eq!(astero, 8, "expected 8 astero cases");
}
