// SPDX-License-Identifier: GPL-3.0-or-later
//! The in-process timing command writes a valid run start and run end per
//! repeat under the standard registration (`I0.4`, `#2214`).

use std::path::PathBuf;

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{parse_lines, Ledger, Row};
use spyres_next_lab::timing::{ensure_registered, registration, EXPERIMENT};

/// A scratch file path unique to this test process and `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres-lab-timing-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn time_noop_writes_a_start_and_an_end_row_per_repeat_with_counters() {
    let ledger_path = scratch("time.jsonl");
    let json_path = scratch("time.json");
    let cmd = format!(
        "noop --steps 4 --rejections 1 --repeats 3 --ledger {} --json-out {}",
        ledger_path.display(),
        json_path.display()
    );
    assert_eq!(spyres_next_lab::time_cmd::run(&args(&cmd)), Ok(0));

    let ledger = Ledger::new(&ledger_path);
    let summary = ledger.summary().unwrap();
    assert!(summary.problems.is_empty(), "{:?}", summary.problems);
    let rows: Vec<Row> = parse_lines(&ledger.read_text().unwrap())
        .into_iter()
        .map(|(_, r)| r.unwrap())
        .collect();
    assert_eq!(rows.len(), 1 + 2 * 3);
    assert!(matches!(&rows[0], Row::Registration { .. }));
    for pair in rows[1..].chunks(2) {
        let (Row::RunStarted(s), Row::RunFinished(e)) = (&pair[0], &pair[1])
        else {
            panic!("expected start then end, got {pair:?}");
        };
        assert_eq!(s.run, e.run);
        let cost = e.cost.as_ref().unwrap();
        assert_eq!((cost["steps"], cost["tries"]), (4, 5));
        assert_eq!((cost["wasted_tries"], cost["wasted_steps"]), (1, 0));
        assert_eq!(e.metrics["wasted_work_fraction"], Value::Float(1.0 / 5.0));
        assert!(matches!(e.metrics["wall_s"], Value::Float(w) if w >= 0.0));
    }

    let record =
        Value::parse(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    let record = record.as_object().unwrap();
    assert_eq!(record["runs"].as_array().unwrap().len(), 3);
    assert!(record["wall_s"].as_object().unwrap().contains_key("cv"));

    // A second invocation reuses the registration rather than adding one.
    let cmd = format!(
        "noop --steps 1 --repeats 1 --ledger {}",
        ledger_path.display()
    );
    assert_eq!(spyres_next_lab::time_cmd::run(&args(&cmd)), Ok(0));
    let s = ledger.summary().unwrap();
    assert!(s.problems.is_empty(), "{:?}", s.problems);
    assert_eq!(s.rows, 1 + 2 * 4);
}

#[test]
fn a_ledger_holding_a_different_registration_of_the_experiment_is_refused() {
    let path = scratch("other.jsonl");
    let ledger = Ledger::new(&path);
    let mut other = registration("2026-12-24T00:00:00.000000Z");
    other.metrics.truncate(1);
    ledger.register(&other).unwrap();
    assert_eq!(other.experiment, EXPERIMENT);
    assert!(ensure_registered(&ledger).is_err());
}
