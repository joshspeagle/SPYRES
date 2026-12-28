// SPDX-License-Identifier: GPL-3.0-or-later
//! Isolated integration test for `STAR_REPLACEMENTS_FILE` and
//! `STAR_REPLACEMENTS_DIR` so no parallel test binary mutates process env.

use std::fs;
use std::path::PathBuf;

use spyres_next_lab::intake::levels::{
    format_declaration_line, load_case_replacement_declaration,
};

#[test]
fn env_vars_select_explicit_file_and_dir_without_parallel_races() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-repl-env-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let case_dir = dir.join("star/test_suite/timing");
    let decl_dir = dir.join("decls/star");
    fs::create_dir_all(&case_dir).expect("create case dir");
    fs::create_dir_all(&decl_dir).expect("create decl dir");
    let header = case_dir.join("inlist_timing_header");
    let decl_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/history_harness/replacements/star/timing.toml");
    let copied_decl = decl_dir.join("timing.toml");
    fs::copy(&decl_path, &copied_decl).expect("copy timing.toml");

    // 1. Neither env var set -> None.
    std::env::remove_var("STAR_REPLACEMENTS_FILE");
    std::env::remove_var("STAR_REPLACEMENTS_DIR");
    assert!(load_case_replacement_declaration(&header)
        .expect("load none")
        .is_none());

    // 2. STAR_REPLACEMENTS_FILE set -> loads explicit file.
    std::env::set_var("STAR_REPLACEMENTS_FILE", &decl_path);
    let d_file = load_case_replacement_declaration(&header)
        .expect("load file")
        .expect("some file decl");
    let line = format_declaration_line(&d_file);
    assert!(line.contains("timing.toml"), "{line}");
    assert!(line.contains("entries)"), "{line}");
    std::env::remove_var("STAR_REPLACEMENTS_FILE");

    // 3. STAR_REPLACEMENTS_DIR set -> loads `<dir>/<suite>/<case>.toml`.
    std::env::set_var("STAR_REPLACEMENTS_DIR", dir.join("decls"));
    let d_dir = load_case_replacement_declaration(&header)
        .expect("load dir")
        .expect("some dir decl");
    assert_eq!(d_dir.entries, d_file.entries);
    std::env::remove_var("STAR_REPLACEMENTS_DIR");

    let _ = fs::remove_dir_all(&dir);
}
