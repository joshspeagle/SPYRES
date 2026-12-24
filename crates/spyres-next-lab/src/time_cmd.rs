// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-lab time` command (`I0.4`, `#2214`).
//!
//! ```text
//! spyres-lab time noop [--steps N] [--rejections K] [--repeats R]
//!                      [--policy exact|fast] [--ledger PATH]
//!                      [--json-out PATH]
//! ```
//!
//! Times the no-op recipe ([`spyres_next_engine::noop`]) in process: each
//! repeat builds a fresh engine, takes `N` steps with the controller
//! rejecting the first `K` tries, and records wall time, counters (total
//! and wasted) and peak RSS through [`crate::timing`]. Every repeat writes
//! its ledger rows; the summary reports the mean, standard deviation and
//! coefficient of variation of wall time. The toy star (`I0.11`) will be a
//! second recipe here.

use std::collections::BTreeMap;
use std::path::PathBuf;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::{EngineError, StepOutcome};
use spyres_next_num::{CostCounters, Exact, Fast, MathPolicy};

use crate::json::Value;
use crate::ledger::{
    resolve_path, CostMap, ExitStatus, Ledger, RunEnd, RunStart,
};
use crate::timing::{ensure_registered, Spread, TimedRun, ARM, EXPERIMENT};

/// Usage text of the `time` command.
pub const USAGE: &str = "  spyres-lab time noop [--steps N] [--rejections K] \
[--repeats R] [--policy exact|fast] [--ledger PATH] [--json-out PATH]";

/// Options of one `time` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Options {
    steps: u64,
    rejections: u32,
    repeats: usize,
    policy: String,
    ledger: Option<PathBuf>,
    json_out: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut it = args.iter();
    match it.next().map(String::as_str) {
        Some("noop") => {}
        Some(other) => return Err(format!("unknown recipe `{other}`")),
        None => return Err("`time` needs a recipe (`noop`)".to_owned()),
    }
    let mut o = Options {
        steps: 1000,
        rejections: 0,
        repeats: 3,
        policy: "exact".to_owned(),
        ledger: None,
        json_out: None,
    };
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("`{flag}` needs a value"))
        };
        let bad = |e: std::num::ParseIntError| format!("`{flag}`: {e}");
        match flag.as_str() {
            "--steps" => o.steps = value()?.parse().map_err(bad)?,
            "--rejections" => o.rejections = value()?.parse().map_err(bad)?,
            "--repeats" => o.repeats = value()?.parse().map_err(bad)?,
            "--policy" => o.policy = value()?,
            "--ledger" => o.ledger = Some(PathBuf::from(value()?)),
            "--json-out" => o.json_out = Some(PathBuf::from(value()?)),
            _ => return Err(format!("unknown option `{flag}`")),
        }
    }
    if o.repeats == 0 || o.steps == 0 {
        return Err("`--steps` and `--repeats` must be positive".to_owned());
    }
    if o.policy != "exact" && o.policy != "fast" {
        return Err(format!("unknown policy `{}`", o.policy));
    }
    Ok(o)
}

/// Runs the no-op engine for `steps` steps; returns total and wasted work.
fn run_noop<P: MathPolicy>(
    steps: u64,
    rejections: u32,
) -> Result<(CostCounters, CostCounters), EngineError> {
    let mut e = spyres_next_engine::noop::engine::<P, _>(rejections, NoExtras)?;
    for _ in 0..steps {
        if let StepOutcome::Terminated { .. } = e.step()? {
            break;
        }
    }
    Ok((*e.work(), *e.wasted_work()))
}

/// Thread count the run is pinned to: `RAYON_NUM_THREADS` when set, else 1
/// (the `spyres` engine does not start threads of its own yet).
fn pinned_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

fn int(n: u64) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

fn cost_value(cost: &CostMap) -> Value {
    Value::Object(cost.iter().map(|(k, v)| (k.clone(), int(*v))).collect())
}

fn spread_value(s: Option<Spread>) -> Value {
    let Some(s) = s else { return Value::Null };
    let opt = |x: Option<f64>| x.map_or(Value::Null, Value::Float);
    Value::Object(BTreeMap::from([
        ("cv".to_owned(), opt(s.cv)),
        ("mean".to_owned(), Value::Float(s.mean)),
        ("n".to_owned(), int(u64::try_from(s.n).unwrap_or(u64::MAX))),
        ("sd".to_owned(), opt(s.sd)),
    ]))
}

/// Times one repeat between its ledger rows; returns the wall time (when
/// the run finished) and the run's entry for the timing record.
fn time_repeat(
    o: &Options,
    ledger: &Ledger,
    start: &RunStart,
    repeat: usize,
    threads: usize,
) -> Result<(Option<f64>, Value), String> {
    let io = |e: crate::ledger::LedgerError| {
        format!("{}: {e}", ledger.path().display())
    };
    ledger.start_run(start).map_err(io)?;
    let timed = if o.policy == "fast" {
        TimedRun::measure(|| run_noop::<Fast>(o.steps, o.rejections))
    } else {
        TimedRun::measure(|| run_noop::<Exact>(o.steps, o.rejections))
    };
    let mut entry =
        BTreeMap::from([("run".to_owned(), Value::from(start.run.as_str()))]);
    let (end, wall) = match &timed {
        Ok(t) => {
            println!(
                "repeat {repeat}: wall {:.6} s, {} steps, {} tries, \
                 wasted fraction {}, peak RSS {} KiB",
                t.wall_s,
                t.work.steps,
                t.work.tries,
                t.work
                    .wasted_fraction(&t.wasted)
                    .map_or("n/a".to_owned(), |f| format!("{f:.3e}")),
                t.peak_rss_kib.map_or("n/a".to_owned(), |k| k.to_string()),
            );
            entry.insert("cost".to_owned(), cost_value(&t.cost()));
            entry.insert(
                "metrics".to_owned(),
                Value::Object(t.metrics(repeat, threads)),
            );
            let end = RunEnd::finish(
                start,
                ExitStatus::Ok,
                Some(t.cost()),
                t.metrics(repeat, threads),
            );
            (end, Some(t.wall_s))
        }
        Err(e) => {
            eprintln!("spyres-lab: repeat {repeat} failed: {e}");
            let end = RunEnd::finish(
                start,
                ExitStatus::Failed,
                None,
                BTreeMap::new(),
            );
            (end, None)
        }
    };
    ledger.finish_run(&end).map_err(io)?;
    entry.insert(
        "exit_status".to_owned(),
        Value::from(end.exit_status.as_str()),
    );
    Ok((wall, Value::Object(entry)))
}

/// Runs `spyres-lab time <args>`; returns the process exit status (0 when
/// every repeat finished, 1 when one failed).
///
/// # Errors
///
/// Returns a message for usage errors and ledger or output I/O failures.
pub fn run(args: &[String]) -> Result<u8, String> {
    let o = parse(args).map_err(|e| format!("{e}\nusage:\n{USAGE}"))?;
    let ledger = Ledger::new(resolve_path(o.ledger.as_deref()));
    let hash = ensure_registered(&ledger)
        .map_err(|e| format!("{}: {e}", ledger.path().display()))?;
    let threads = pinned_threads();
    let recipe = Value::Object(BTreeMap::from([
        ("engine".to_owned(), Value::from("spyres")),
        ("policy".to_owned(), Value::from(o.policy.as_str())),
        ("recipe".to_owned(), Value::from("noop")),
        ("rejections".to_owned(), int(u64::from(o.rejections))),
        ("steps".to_owned(), int(o.steps)),
        (
            "threads".to_owned(),
            int(u64::try_from(threads).unwrap_or(1)),
        ),
    ]));
    let mut walls = Vec::new();
    let mut runs = Vec::new();
    for repeat in 0..o.repeats {
        let start = RunStart::begin(EXPERIMENT, &hash, ARM, recipe.clone());
        let (wall, entry) = time_repeat(&o, &ledger, &start, repeat, threads)?;
        walls.extend(wall);
        runs.push(entry);
    }
    let failed = walls.len() < o.repeats;
    let spread = Spread::of(&walls);
    if let Some(s) = spread {
        println!(
            "wall over {} repeats: mean {:.6} s, sd {}, cv {}",
            s.n,
            s.mean,
            s.sd.map_or("n/a".to_owned(), |x| format!("{x:.6} s")),
            s.cv.map_or("n/a".to_owned(), |x| format!("{:.2}%", 100.0 * x)),
        );
    }
    if let Some(path) = &o.json_out {
        let record = Value::Object(BTreeMap::from([
            ("arm".to_owned(), Value::from(ARM)),
            ("experiment".to_owned(), Value::from(EXPERIMENT)),
            (
                "ledger".to_owned(),
                Value::from(ledger.path().display().to_string()),
            ),
            ("recipe".to_owned(), recipe),
            ("registration_hash".to_owned(), Value::from(hash.as_str())),
            ("runs".to_owned(), Value::Array(runs)),
            ("schema".to_owned(), Value::from("spyres-lab-time/1")),
            ("wall_s".to_owned(), spread_value(spread)),
        ]));
        let text = record.to_canonical().map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n")
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(u8::from(failed))
}

#[cfg(test)]
mod tests {
    use super::{parse, run_noop};
    use spyres_next_num::Exact;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn options_parse_with_defaults_and_refuse_bad_input() {
        let o = parse(&args("noop")).unwrap();
        assert_eq!((o.steps, o.rejections, o.repeats), (1000, 0, 3));
        let o =
            parse(&args("noop --steps 7 --rejections 2 --repeats 1")).unwrap();
        assert_eq!((o.steps, o.rejections, o.repeats), (7, 2, 1));
        assert!(parse(&args("toy")).is_err());
        assert!(parse(&args("noop --repeats 0")).is_err());
        assert!(parse(&args("noop --policy fused")).is_err());
        assert!(parse(&args("noop --steps")).is_err());
    }

    #[test]
    fn noop_run_reports_exact_total_and_wasted_counters() {
        let (work, wasted) = run_noop::<Exact>(10, 2).unwrap();
        assert_eq!((work.steps, work.tries), (10, 12));
        assert_eq!((wasted.steps, wasted.tries), (0, 2));
        // One Newton iteration per try over the same zones, so two of the
        // twelve tries' zone-iterations were wasted.
        assert_eq!(work.wasted_fraction(&wasted), Some(2.0 / 12.0));
    }
}
