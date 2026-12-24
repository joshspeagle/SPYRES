// SPDX-License-Identifier: GPL-3.0-or-later
//! Experiment-ledger tests (`#2212`): the dry-run demo, rejection of late
//! and tampered registrations, the cross-language fixture, and the
//! `spyres-lab ledger` commands.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{
    cost_map, parse_lines, summarize, ExitStatus, ExperimentSummary, Ledger,
    Named, Registration, Row, RunEnd, RunStart,
};
use spyres_next_lab::CostCounters;

/// Cross-language fixtures: the same scenario written by the Rust and the
/// Python writer. These are regression snapshots of our own writers, not
/// upstream references.
const RUST_FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/lab_ledger/rust_written.jsonl"
));
const PYTHON_FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/lab_ledger/python_written.jsonl"
));

/// A scratch file path unique to this test process and `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres-lab-ledger-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn demo_registration(experiment: &str, registered_at: &str) -> Registration {
    Registration {
        experiment: experiment.to_owned(),
        hypothesis:
            "Chord Newton cuts Jacobian assemblies by half at equal steps"
                .to_owned(),
        arms: vec![
            Named::new("baseline", "full Newton"),
            Named::new("chord", "chord Newton"),
        ],
        metrics: vec![
            Named::new("wall_s", "wall-clock seconds, lower is better"),
            Named::new("jacobians", "Jacobian assemblies, lower is better"),
        ],
        kill_criterion: "stop if steps grow by more than 5 percent".to_owned(),
        author: "lab-tests".to_owned(),
        registered_at: registered_at.to_owned(),
    }
}

fn summary_of(
    s: &spyres_next_lab::ledger::Summary,
    experiment: &str,
) -> ExperimentSummary {
    s.experiments
        .iter()
        .find(|e| e.experiment == experiment)
        .cloned()
        .unwrap()
}

#[test]
fn dry_run_counts_two_started_one_finished_one_without_result() {
    let path = scratch("dry_run.jsonl");
    let ledger = Ledger::new(&path);
    let reg =
        demo_registration("demo-chord", &spyres_next_lab::ledger::utc_now());
    let hash = ledger.register(&reg).unwrap();
    assert_eq!(hash, reg.hash());

    let recipe = Value::parse(r#"{"newton":"full","zones":800}"#).unwrap();
    let a = RunStart::begin("demo-chord", &hash, "baseline", recipe.clone());
    let b = RunStart::begin("demo-chord", &hash, "chord", recipe);
    assert_ne!(a.run, b.run);
    ledger.start_run(&a).unwrap();
    ledger.start_run(&b).unwrap();
    let mut metrics = BTreeMap::new();
    metrics.insert("wall_s".to_owned(), Value::Float(12.5));
    let cost = CostCounters {
        steps: 10,
        tries: 12,
        iterations: 40,
        zone_iterations: 32_000,
        jacobians: 40,
        factorizations: 40,
        ..CostCounters::default()
    };
    ledger
        .finish_run(&RunEnd::finish(
            &a,
            ExitStatus::Ok,
            Some(cost_map(&cost)),
            metrics,
        ))
        .unwrap();

    let s = ledger.summary().unwrap();
    assert_eq!(s.problems, vec![], "{}", s.render());
    assert_eq!(
        summary_of(&s, "demo-chord"),
        ExperimentSummary {
            experiment: "demo-chord".to_owned(),
            registered: true,
            started: 2,
            finished: 1,
            no_result: 1,
            invalid: 0,
        }
    );
    // A second registration of the same id is refused.
    assert!(ledger.register(&reg).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn run_before_its_registration_is_invalid_as_late_registration() {
    let path = scratch("late.jsonl");
    let ledger = Ledger::new(&path);
    let reg = demo_registration("late-exp", "2026-12-24T10:00:00.000000Z");
    let start = RunStart {
        experiment: "late-exp".to_owned(),
        registration_hash: reg.hash(),
        run: "run-late-1".to_owned(),
        arm: "baseline".to_owned(),
        started_at: "2026-12-24T11:00:00.000000Z".to_owned(),
        git_commit: None,
        recipe: Value::Null,
    };
    // The run is logged first and registered afterwards.
    ledger.start_run(&start).unwrap();
    ledger.register(&reg).unwrap();
    let s = ledger.summary().unwrap();
    let e = summary_of(&s, "late-exp");
    assert!(e.registered);
    assert_eq!((e.started, e.finished, e.invalid), (0, 0, 1));
    assert_eq!(s.problems.len(), 1);
    assert!(
        s.problems[0].message.contains("late registration"),
        "{}",
        s.render()
    );
    let _ = std::fs::remove_file(&path);

    // Registered earlier in the file but stamped after the run start.
    let late_stamp =
        demo_registration("late-exp", "2026-12-24T12:00:00.000000Z");
    let start = RunStart {
        registration_hash: late_stamp.hash(),
        ..start
    };
    let text = [
        Row::Registration {
            hash: late_stamp.hash(),
            registration: late_stamp,
        },
        Row::RunStarted(start),
    ]
    .iter()
    .map(|r| r.to_value("test").to_canonical().unwrap() + "\n")
    .collect::<String>();
    let s = summarize(&text);
    assert_eq!(summary_of(&s, "late-exp").invalid, 1);
    assert!(
        s.problems[0].message.contains("registration time is after"),
        "{}",
        s.render()
    );
}

#[test]
fn tampered_registration_and_mismatched_hash_are_rejected() {
    let reg = demo_registration("tamper", "2026-12-24T10:00:00.000000Z");
    let hash = reg.hash();
    let start = RunStart {
        experiment: "tamper".to_owned(),
        registration_hash: hash.clone(),
        run: "run-t-1".to_owned(),
        arm: "baseline".to_owned(),
        started_at: "2026-12-24T11:00:00.000000Z".to_owned(),
        git_commit: Some("abc123".to_owned()),
        recipe: Value::Null,
    };
    // Editing the kill criterion after hashing breaks the registration.
    let mut edited = reg.clone();
    edited.kill_criterion =
        "stop if steps grow by more than 50 percent".to_owned();
    let text = [
        Row::Registration {
            registration: edited,
            hash,
        },
        Row::RunStarted(start.clone()),
    ]
    .iter()
    .map(|r| r.to_value("test").to_canonical().unwrap() + "\n")
    .collect::<String>();
    let s = summarize(&text);
    let e = summary_of(&s, "tamper");
    assert!(!e.registered);
    assert_eq!(e.invalid, 1);
    assert_eq!(s.problems.len(), 2, "{}", s.render());

    // A run naming a different hash than the registration's.
    let other = RunStart {
        registration_hash: "0".repeat(64),
        ..start
    };
    let text = [
        Row::Registration {
            hash: reg.hash(),
            registration: reg,
        },
        Row::RunStarted(other),
    ]
    .iter()
    .map(|r| r.to_value("test").to_canonical().unwrap() + "\n")
    .collect::<String>();
    let s = summarize(&text);
    assert_eq!(s.problems[0].message, "registration hash mismatch");
}

/// The fixture scenario, built with fixed times and run ids. The Python
/// tests build the same rows (`tests/unit/test_lab_ledger.py`).
fn fixture_rows() -> Vec<Row> {
    let reg = Registration {
        experiment: "fixture-solver".to_owned(),
        hypothesis: "Block solver B needs fewer \"factorizations\" than A\n(Δt fixed, ≤ 5 % slower)".to_owned(),
        arms: vec![Named::new("A", "baseline solver"), Named::new("B", "reordered solver\tv2")],
        metrics: vec![
            Named::new("wall_s", "wall-clock seconds, lower is better"),
            Named::new("factorizations", "linear factorizations, lower is better"),
        ],
        kill_criterion: "stop if B is slower on 2 of 3 windows".to_owned(),
        author: "lab-fixture".to_owned(),
        registered_at: "2026-12-24T10:00:00.000000Z".to_owned(),
    };
    let hash = reg.hash();
    let recipe = Value::parse(
        r#"{"solver":"A","zones":800,"tolerances":[0.1,1e-05,0.0001,1e+16,1.5e+300,-0.0,123456789.125,9999999999999998.0],"flags":{"chord":false,"note":null}}"#,
    )
    .unwrap();
    let start = |run: &str, arm: &str, at: &str| RunStart {
        experiment: "fixture-solver".to_owned(),
        registration_hash: hash.clone(),
        run: run.to_owned(),
        arm: arm.to_owned(),
        started_at: at.to_owned(),
        git_commit: Some("ae91a95ca0000000000000000000000000000000".to_owned()),
        recipe: recipe.clone(),
    };
    let a = start("run-a", "A", "2026-12-24T10:05:00.000000Z");
    let b = start("run-b", "B", "2026-12-24T10:06:00.000000Z");
    let mut metrics = BTreeMap::new();
    metrics.insert("wall_s".to_owned(), Value::Float(12.5));
    metrics.insert("factorizations".to_owned(), Value::Int(40));
    let end = RunEnd {
        finished_at: "2026-12-24T10:07:30.250000Z".to_owned(),
        exit_status: ExitStatus::Ok,
        // An open map: `solves` is not a field of this crate's
        // `CostCounters`, and is accepted all the same.
        cost: Some(
            [
                ("steps", 10),
                ("tries", 12),
                ("iterations", 40),
                ("zone_iterations", 32_000),
                ("jacobians", 40),
                ("factorizations", 40),
                ("solves", 40),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
        ),
        metrics,
        ..RunEnd::finish(&a, ExitStatus::Ok, None, BTreeMap::new())
    };
    // A second experiment whose only run was logged before it was registered.
    let late = Registration {
        experiment: "fixture-late".to_owned(),
        registered_at: "2026-12-24T09:00:00.000000Z".to_owned(),
        ..reg.clone()
    };
    let late_run = RunStart {
        experiment: "fixture-late".to_owned(),
        registration_hash: late.hash(),
        run: "run-late".to_owned(),
        ..start("run-late", "A", "2026-12-24T10:08:00.000000Z")
    };
    vec![
        Row::Registration {
            registration: reg,
            hash,
        },
        Row::RunStarted(a),
        Row::RunStarted(b),
        Row::RunFinished(end),
        Row::RunStarted(late_run),
        Row::Registration {
            hash: late.hash(),
            registration: late,
        },
    ]
}

fn fixture_text(writer: &str) -> String {
    fixture_rows()
        .iter()
        .map(|r| r.to_value(writer).to_canonical().unwrap() + "\n")
        .collect()
}

fn check_fixture_summary(text: &str) {
    let s = summarize(text);
    assert_eq!(s.rows, 6);
    assert_eq!(
        s.experiments,
        vec![
            ExperimentSummary {
                experiment: "fixture-solver".to_owned(),
                registered: true,
                started: 2,
                finished: 1,
                no_result: 1,
                invalid: 0,
            },
            ExperimentSummary {
                experiment: "fixture-late".to_owned(),
                registered: true,
                started: 0,
                finished: 0,
                no_result: 0,
                invalid: 1,
            },
        ]
    );
    assert_eq!(s.problems.len(), 1);
    assert_eq!(s.problems[0].line, 5);
    assert_eq!(
        s.problems[0].message,
        "registration comes after the run start (late registration)"
    );
}

#[test]
fn rust_writer_reproduces_the_rust_fixture_byte_for_byte() {
    assert_eq!(fixture_text("spyres-next-lab"), RUST_FIXTURE);
    check_fixture_summary(RUST_FIXTURE);
}

#[test]
fn python_fixture_reads_identically_to_the_rust_rows() {
    check_fixture_summary(PYTHON_FIXTURE);
    let rust: Vec<Row> = fixture_rows();
    let python: Vec<Row> = parse_lines(PYTHON_FIXTURE)
        .into_iter()
        .map(|(_, r)| r.unwrap())
        .collect();
    assert_eq!(python, rust);
    // Re-serialized by Rust, the Python lines are unchanged.
    for (line, row) in PYTHON_FIXTURE.lines().zip(&python) {
        assert_eq!(
            row.to_value("spyres.lab.ledger").to_canonical().unwrap(),
            line
        );
    }
}

#[test]
fn ledger_append_writes_the_canonical_row_with_the_crate_writer_tag() {
    let path = scratch("append.jsonl");
    let ledger = Ledger::new(&path);
    let rows = fixture_rows();
    ledger.append(&rows[0]).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let tag = spyres_next_lab::ledger::writer_tag();
    assert_eq!(text, rows[0].to_value(&tag).to_canonical().unwrap() + "\n");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn malformed_and_unknown_rows_are_reported_with_line_numbers() {
    let good = fixture_text("t");
    let mut lines: Vec<&str> = good.lines().take(2).collect();
    lines.push("{not json");
    lines.push(
        r#"{"schema":"spyres-exp-ledger/1","kind":"run_started","writer":"t"}"#,
    );
    let s = summarize(&(lines.join("\n") + "\n"));
    let lines: Vec<usize> = s.problems.iter().map(|p| p.line).collect();
    assert_eq!(lines, vec![3, 4]);
    assert!(s
        .problems
        .iter()
        .all(|p| p.message.starts_with("malformed row")));
}

#[test]
fn cli_register_summary_and_validate_report_the_ledger() {
    let exe = env!("CARGO_BIN_EXE_spyres-lab");
    let path = scratch("cli.jsonl");
    let request = r#"{"experiment":"cli-exp","hypothesis":"h","arms":[{"name":"a","description":"d"}],
        "metrics":[{"name":"m","description":"d"}],"kill_criterion":"k","author":"lab-tests"}"#;
    let run = |args: &[&str]| {
        let out = Command::new(exe)
            .args(args)
            .arg("--ledger")
            .arg(&path)
            .output()
            .unwrap();
        (out.status.code(), String::from_utf8(out.stdout).unwrap())
    };
    let (code, out) = run(&["ledger", "register", request]);
    assert_eq!(code, Some(0), "{out}");
    assert!(out.starts_with("registered cli-exp"));
    let (code, _) = run(&["ledger", "register", request]);
    assert_eq!(code, Some(1));
    let (code, out) = run(&["ledger", "validate"]);
    assert_eq!(code, Some(0), "{out}");

    // A run of an unregistered experiment makes `validate` fail.
    let ledger = Ledger::new(&path);
    ledger
        .start_run(&RunStart::begin("ghost", &"0".repeat(64), "a", Value::Null))
        .unwrap();
    let (code, out) = run(&["ledger", "validate"]);
    assert_eq!(code, Some(1));
    assert!(
        out.contains("line 2: run of an unregistered experiment"),
        "{out}"
    );
    let (code, out) = run(&["ledger", "summary"]);
    assert_eq!(code, Some(0));
    assert!(out.contains("cli-exp"), "{out}");
    assert!(out.contains("ghost"), "{out}");
    let (code, _) = run(&["ledger", "bogus"]);
    assert_eq!(code, Some(2));
    let _ = std::fs::remove_file(&path);
}
