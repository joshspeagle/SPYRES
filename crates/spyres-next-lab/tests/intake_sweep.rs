// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake levels and replacement sweep tests (`#2432` item 1b).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_next_lab::binary_run::{
    check_binary_intake, run_from_inlist_with_policy, BinaryRunOptions,
};
use spyres_next_lab::intake::levels::{
    find_replacements, format_override_declarations, judge_replacements,
    judge_replacements_for_header, scan_extra_groups, Policy, Severity,
    FINDING_DUPLICATE_SAME, FINDING_REPLACEMENT_LAYERED,
    FINDING_REPLACEMENT_SAME_FILE,
};
use spyres_next_lab::intake::{read, read_all};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres-intake-levels-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn same_file_different_values_is_error_and_later_line_wins() {
    let dir = temp_dir("same-file");
    let header = dir.join("inlist");
    fs::write(
        &header,
        "&star_job\n/\n&controls\n  mesh_logX_species(1) = 'h1'\n  mesh_logX_species(1) = 'he4'\n/\n",
    )
    .expect("write inlist");
    let types = read::member_types();
    let (entries, _) = read_all(&header, &types).expect("read_all");
    let findings = find_replacements(&entries);
    assert_eq!(findings.len(), 1);
    let f = &findings[0];
    assert_eq!(f.finding_id, FINDING_REPLACEMENT_SAME_FILE);
    assert_eq!(f.severity, Severity::Error);
    assert!(f.bypassable);
    assert!(f.same_file);
    assert_eq!(f.name, "mesh_logx_species(1)");
    assert_eq!(f.old_loc, "inlist:4");
    assert_eq!(f.new_loc, "inlist:5");
    assert_eq!(f.winner, "inlist:5");

    // Default strict policy rejects it.
    let (w, e) = judge_replacements(&findings, &Policy::default());
    assert!(w.is_empty());
    assert_eq!(e.len(), 1);
    assert!(e[0].contains(FINDING_REPLACEMENT_SAME_FILE), "{}", e[0]);

    // Accepting the specific CFG_* finding_id downgrades to WARNING.
    let mut accept_ids = BTreeSet::new();
    accept_ids.insert(FINDING_REPLACEMENT_SAME_FILE.to_owned());
    let (w, e) = judge_replacements(
        &findings,
        &Policy {
            accept_ids,
            live_dangerously: false,
        },
    );
    assert!(e.is_empty());
    assert_eq!(w.len(), 1);
    assert!(w[0].contains("WARNING"), "{}", w[0]);

    // live_dangerously also downgrades bypassable errors to WARNING.
    let (w, e) = judge_replacements(
        &findings,
        &Policy {
            accept_ids: BTreeSet::new(),
            live_dangerously: true,
        },
    );
    assert!(e.is_empty());
    assert_eq!(w.len(), 1);
    assert!(w[0].contains("live_dangerously"), "{}", w[0]);

    // Structured translator output emits [[declared_override]] TOML.
    let toml = format_override_declarations(&findings);
    assert!(toml.contains("[[declared_override]]"), "{toml}");
    assert!(toml.contains("winner = \"inlist:5\""), "{toml}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn layered_include_replacement_is_error_and_included_file_wins() {
    let dir = temp_dir("layered");
    let header = dir.join("inlist");
    let extra = dir.join("inlist_extra");
    fs::write(
        &header,
        "&star_job\n/\n&controls\n  mixing_length_alpha = 1.8d0\n  read_extra_controls_inlist(1) = .true.\n  extra_controls_inlist_name(1) = 'inlist_extra'\n/\n",
    )
    .expect("write header");
    fs::write(
        &extra,
        "&star_job\n/\n&controls\n  mixing_length_alpha = 2.0d0\n/\n",
    )
    .expect("write extra");
    let types = read::member_types();
    let (entries, _) = read_all(&header, &types).expect("read_all");
    let findings = find_replacements(&entries);
    assert_eq!(findings.len(), 1);
    let f = &findings[0];
    assert_eq!(f.finding_id, FINDING_REPLACEMENT_LAYERED);
    assert_eq!(f.severity, Severity::Error);
    assert!(!f.same_file);
    assert_eq!(f.old_loc, "inlist:4");
    assert_eq!(f.new_loc, "inlist_extra:4");
    assert_eq!(f.winner, "inlist_extra:4");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn equal_duplicate_value_is_note_not_error() {
    let dir = temp_dir("equal");
    let header = dir.join("inlist");
    fs::write(
        &header,
        "&star_job\n/\n&controls\n  mixing_length_alpha = 2\n  mixing_length_alpha = 2.0d0\n/\n",
    )
    .expect("write inlist");
    let types = read::member_types();
    let (entries, _) = read_all(&header, &types).expect("read_all");
    let findings = find_replacements(&entries);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].finding_id, FINDING_DUPLICATE_SAME);
    assert_eq!(findings[0].severity, Severity::Note);
    assert!(!findings[0].bypassable);
    let (w, e) = judge_replacements(&findings, &Policy::default());
    assert!(w.is_empty());
    assert!(e.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unknown_or_wrong_type_fails_before_policy_without_bypass() {
    let dir = temp_dir("hard-err");
    let header = dir.join("inlist");
    fs::write(
        &header,
        "&star_job\n/\n&controls\n  not_a_real_control = 1\n/\n",
    )
    .expect("write inlist");
    let types = read::member_types();
    assert!(read_all(&header, &types).is_err());

    fs::write(
        &header,
        "&star_job\n/\n&controls\n  mixing_length_alpha = 'oops'\n/\n",
    )
    .expect("write bad type");
    assert!(read_all(&header, &types).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_controls_same_file_replacement_detected() {
    let dir = temp_dir("binary-controls");
    let proj = dir.join("inlist_project");
    fs::write(
        &proj,
        "&binary_job\n/\n&binary_controls\n  roche_min_mdot = 1d-10\n  roche_min_mdot = 1d-12\n/\n",
    )
    .expect("write inlist_project");
    let findings = scan_extra_groups(&proj);
    assert_eq!(findings.len(), 1);
    let f = &findings[0];
    assert_eq!(f.finding_id, FINDING_REPLACEMENT_SAME_FILE);
    assert_eq!(f.severity, Severity::Error);
    assert_eq!(f.group, "binary_controls");
    assert_eq!(f.name, "roche_min_mdot");
    assert_eq!(f.old_loc, "inlist_project:4");
    assert_eq!(f.new_loc, "inlist_project:5");
    assert_eq!(f.winner, "inlist_project:5");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn extra_groups_distinguish_2d_and_slice_subscripts() {
    let dir = temp_dir("extra-subscripts");
    let ast = dir.join("inlist_astero_search_controls");
    fs::write(
        &ast,
        "&astero_search_controls\n  freq_target(0,1) = 799.7d0\n  freq_target(0,2) = 855.3d0\n  freq_target(1,:) = 0\n  freq_target(2,:) = 0\n  l0_n_obs(:) = -1\n  l0_n_obs(:) = -1\n/\n",
    )
    .expect("write astero inlist");
    let findings = scan_extra_groups(&ast);
    let errors: Vec<_> = findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .collect();
    assert!(
        errors.is_empty(),
        "unexpected replacement errors: {errors:?}"
    );
    let notes: Vec<_> = findings
        .iter()
        .filter(|f| f.severity == Severity::Note)
        .collect();
    assert_eq!(notes.len(), 1, "expected 1 equal-dup NOTE: {notes:?}");
    // `spyres_schema::namelist::emit_1d_slots` expands `l0_n_obs(:) = -1`
    // (single RHS slot, lower bound 1) to concrete subscript `Some("1")`.
    assert_eq!(notes[0].name, "l0_n_obs(1)");

    // Whitespace-equivalent 2D subscripts still match as replacements.
    fs::write(
        &ast,
        "&astero_search_controls\n  freq_target(0,1) = 799.7d0\n  freq_target(0, 1) = 800.0d0\n/\n",
    )
    .expect("write whitespace dup");
    let findings = scan_extra_groups(&ast);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].severity, Severity::Error);
    assert_eq!(findings[0].name, "freq_target(0,1)");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_run_stops_on_same_file_replacement_and_passes_with_acceptance() {
    let dir = temp_dir("binary-run-live");
    let proj = dir.join("inlist_project");
    let out = dir.join("out");
    fs::write(
        &proj,
        "&binary_job\n/\n&binary_controls\n  roche_min_mdot = 1d-10\n  roche_min_mdot = 1d-12\n/\n",
    )
    .expect("write inlist_project");
    let opts = BinaryRunOptions {
        inlist_project: Some(proj.clone()),
        inlist_mode: true,
        out_dir: out,
        ..BinaryRunOptions::default()
    };

    // Strict policy stops before step 1 citing CFG_REPLACEMENT_SAME_FILE and
    // roche_min_mdot.
    let err = run_from_inlist_with_policy(&opts, &Policy::default())
        .expect_err("expected strict policy refusal")
        .to_string();
    assert!(err.contains(FINDING_REPLACEMENT_SAME_FILE), "{err}");
    assert!(err.contains("roche_min_mdot"), "{err}");

    // Accepting CFG_REPLACEMENT_SAME_FILE passes intake with a WARNING.
    let mut accept_ids = BTreeSet::new();
    accept_ids.insert(FINDING_REPLACEMENT_SAME_FILE.to_owned());
    let policy = Policy {
        accept_ids,
        live_dangerously: false,
    };
    let warnings = check_binary_intake(&proj, &policy).expect("accepted");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("WARNING"), "{}", warnings[0]);
    assert!(warnings[0].contains("roche_min_mdot"), "{}", warnings[0]);
    if let Err(e) = run_from_inlist_with_policy(&opts, &policy) {
        let msg = e.to_string();
        assert!(
            !msg.contains(FINDING_REPLACEMENT_SAME_FILE),
            "should pass replacement check once accepted: {msg}"
        );
    }

    // Real binary/double_bh/inlist_project copied into a temp
    // `.../binary/test_suite/double_bh/` dir when MESA_DIR is available.
    if let Some(mesa_dir) = std::env::var_os("MESA_DIR").map(PathBuf::from) {
        let orig_dir = mesa_dir.join("binary/test_suite/double_bh");
        let dbh_case_dir = dir.join("binary/test_suite/double_bh");
        fs::create_dir_all(&dbh_case_dir).expect("create dbh temp dir");
        for ent in fs::read_dir(&orig_dir).expect("read dbh dir").flatten() {
            let p = ent.path();
            if p.is_file() {
                fs::copy(&p, dbh_case_dir.join(p.file_name().unwrap()))
                    .expect("copy dbh file");
            }
        }
        let dbh = dbh_case_dir.join("inlist_project");
        let dbh_opts = BinaryRunOptions {
            inlist_project: Some(dbh.clone()),
            inlist_mode: true,
            out_dir: dir.join("dbh_out"),
            mesa_dir: Some(mesa_dir),
            ..BinaryRunOptions::default()
        };
        let prev_file = std::env::var_os("STAR_REPLACEMENTS_FILE");
        let prev_dir = std::env::var_os("STAR_REPLACEMENTS_DIR");
        std::env::remove_var("STAR_REPLACEMENTS_FILE");
        std::env::remove_var("STAR_REPLACEMENTS_DIR");

        let err = run_from_inlist_with_policy(&dbh_opts, &Policy::default())
            .expect_err("undeclared double_bh copy must stop")
            .to_string();
        assert!(err.contains(FINDING_REPLACEMENT_SAME_FILE), "{err}");
        assert!(err.contains("spyres-lab declare-replacements"), "{err}");

        let decl_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "../../benchmarks/history_harness/replacements/binary/double_bh.toml",
        );
        std::env::set_var("STAR_REPLACEMENTS_FILE", &decl_path);
        let w = check_binary_intake(&dbh, &Policy::default())
            .expect("double_bh intake passes with STAR_REPLACEMENTS_FILE");
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("roche_min_mdot"), "{}", w[0]);
        assert!(w[0].contains("declared in"), "{}", w[0]);
        assert!(w[0].contains("double_bh.toml"), "{}", w[0]);
        if let Err(e) =
            run_from_inlist_with_policy(&dbh_opts, &Policy::default())
        {
            let msg = e.to_string();
            assert!(
                !msg.contains(FINDING_REPLACEMENT_SAME_FILE),
                "double_bh should pass replacement check with declaration: {msg}"
            );
        }

        match prev_file {
            Some(v) => std::env::set_var("STAR_REPLACEMENTS_FILE", v),
            None => std::env::remove_var("STAR_REPLACEMENTS_FILE"),
        }
        match prev_dir {
            Some(v) => std::env::set_var("STAR_REPLACEMENTS_DIR", v),
            None => std::env::remove_var("STAR_REPLACEMENTS_DIR"),
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

fn find_header_inlists(case_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(case_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "inlist"
            || name.starts_with("inlist_")
            || name == "inlist1"
            || name == "inlist2"
        {
            out.push(p);
        }
    }
    out.sort();
    out
}

#[test]
fn sweep_mesa_test_suite_replacements_with_real_reader() {
    let Some(mesa_dir) = std::env::var_os("MESA_DIR").map(PathBuf::from) else {
        eprintln!("MESA_DIR unset; skipping full test_suite replacement sweep");
        return;
    };
    let types = read::member_types();
    let mut same_file: BTreeMap<String, usize> = BTreeMap::new();
    let mut layered: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_findings: BTreeSet<(
        String,
        &'static str,
        String,
        String,
        String,
    )> = BTreeSet::new();
    let mut saw_1m_mesh_logx = false;
    let mut saw_double_bh_roche = false;
    let mut scanned_files = 0usize;
    let mut parse_errors = 0usize;

    for suite in ["star", "binary", "astero"] {
        let suite_dir = mesa_dir.join(suite).join("test_suite");
        let Ok(cases) = fs::read_dir(&suite_dir) else {
            continue;
        };
        let mut case_paths: Vec<PathBuf> = cases
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        case_paths.sort();
        for case_path in case_paths {
            let case_name = case_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?");
            let key = format!("{suite}/{case_name}");
            for header in find_header_inlists(&case_path) {
                scanned_files += 1;
                let mut file_findings = Vec::new();
                match read_all(&header, &types) {
                    Ok((entries, _)) => {
                        file_findings.extend(find_replacements(&entries));
                    }
                    Err(_) => {
                        parse_errors += 1;
                    }
                }
                file_findings.extend(scan_extra_groups(&header));
                for f in file_findings {
                    if f.severity != Severity::Error {
                        continue;
                    }
                    let dedup = (
                        key.clone(),
                        f.group,
                        f.name.clone(),
                        f.old_loc.clone(),
                        f.new_loc.clone(),
                    );
                    if !seen_findings.insert(dedup) {
                        continue;
                    }
                    if f.same_file {
                        *same_file.entry(key.clone()).or_default() += 1;
                        if f.old_loc == "inlist_to_end_agb:89"
                            && f.new_loc == "inlist_to_end_agb:93"
                            && f.name == "mesh_logx_species(1)"
                        {
                            saw_1m_mesh_logx = true;
                        }
                        if key == "binary/double_bh"
                            && f.group == "binary_controls"
                            && f.name == "roche_min_mdot"
                            && f.old_loc == "inlist_project:59"
                            && f.new_loc == "inlist_project:73"
                        {
                            saw_double_bh_roche = true;
                        }
                    } else {
                        *layered.entry(key.clone()).or_default() += 1;
                    }
                }
            }
        }
    }

    eprintln!(
        "real-reader sweep: scanned={scanned_files} parse_errors={parse_errors} \
         same_file_cases={} layered_cases={}",
        same_file.len(),
        layered.len()
    );
    for (k, n) in &same_file {
        eprintln!("  SAME_FILE {k}: {n}");
    }
    for (k, n) in &layered {
        eprintln!("  LAYERED   {k}: {n}");
    }
    assert!(
        saw_1m_mesh_logx,
        "expected real reader to catch inlist_to_end_agb:89->93 mesh_logx_species(1)"
    );
    assert!(
        saw_double_bh_roche,
        "expected scan_extra_groups to catch binary/double_bh inlist_project:59->73 roche_min_mdot"
    );

    // If generated declaration files exist under
    // `benchmarks/history_harness/replacements/`, verify every one matches
    // live findings with zero undeclared and zero stale entries.
    let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let decl_root = ws.join("benchmarks/history_harness/replacements");
    if decl_root.is_dir() {
        let mut checked = 0usize;
        for suite in ["star", "binary", "astero"] {
            let sdir = decl_root.join(suite);
            let Ok(rd) = fs::read_dir(&sdir) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("toml") {
                    continue;
                }
                let Some(case_name) = p.file_stem().and_then(|s| s.to_str())
                else {
                    continue;
                };
                let cdir =
                    mesa_dir.join(suite).join("test_suite").join(case_name);
                let text = fs::read_to_string(&p).expect("read decl");
                let decl =
                    spyres_next_lab::intake::levels::parse_replacement_declaration(
                        &text,
                        format!("{suite}/{case_name}.toml"),
                    )
                    .expect("parse decl");
                for h in find_header_inlists(&cdir) {
                    let hname =
                        h.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    let mut findings = Vec::new();
                    if let Ok((raw, _)) = read_all(&h, &types) {
                        findings.extend(find_replacements(&raw));
                    }
                    findings.extend(scan_extra_groups(&h));
                    let (_w, errs) =
                        spyres_next_lab::intake::levels::judge_replacements_for_header(
                            hname,
                            &findings,
                            &Policy::default(),
                            Some(&decl),
                        );
                    assert!(
                        errs.is_empty(),
                        "{suite}/{case_name} header {hname}: {}",
                        errs.join("\n")
                    );
                }
                checked += 1;
            }
        }
        eprintln!("verified {checked} replacement declaration file(s)");
    }
}

#[test]
fn replacement_declaration_roundtrip_and_stale_detection() {
    use spyres_next_lab::intake::levels::{
        format_replacement_declaration, judge_replacements_for_header,
        parse_replacement_declaration, DeclaredReplacement,
        FINDING_REPLACEMENT_STALE,
    };
    let dir = temp_dir("decl-roundtrip");
    let path = dir.join("inlist_case");
    fs::write(
        &path,
        "&star_job\n/\n&controls\n  photo_interval = 50\n  photo_interval = 10\n/\n",
    )
    .expect("write inlist");
    let types = read::member_types();
    let (raw, _) = read_all(&path, &types).expect("read_all");
    let findings = find_replacements(&raw);
    let entries: Vec<DeclaredReplacement> = findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .map(|f| DeclaredReplacement::from_finding("inlist_case", f))
        .collect();
    assert_eq!(entries.len(), 1);
    let toml = format_replacement_declaration(&entries);
    let decl = parse_replacement_declaration(
        &toml,
        "spyres_replacements.toml".to_owned(),
    )
    .expect("parse roundtrip");
    let (w, e) = judge_replacements_for_header(
        "inlist_case",
        &findings,
        &Policy::default(),
        Some(&decl),
    );
    assert!(e.is_empty(), "expected no errors: {e:?}");
    assert_eq!(w.len(), 1);
    assert!(w[0].contains("declared in spyres_replacements.toml"));

    // Stale entry with no live finding must ERROR with CFG_REPLACEMENT_STALE.
    let (_w2, e2) = judge_replacements_for_header(
        "inlist_case",
        &[],
        &Policy::default(),
        Some(&decl),
    );
    assert_eq!(e2.len(), 1);
    assert!(e2[0].contains(FINDING_REPLACEMENT_STALE), "{}", e2[0]);
    let _ = fs::remove_dir_all(&dir);
}
