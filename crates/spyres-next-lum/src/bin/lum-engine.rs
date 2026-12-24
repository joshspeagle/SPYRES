// SPDX-License-Identifier: GPL-3.0-or-later
//! Engine runs of the `#2224` luminosity increment (experiment
//! `p-lum-2224-v2`). Every arm run writes a start row and an end row to
//! the experiment ledger.
//!
//! ```text
//! lum-engine evolve --ledger L --hash H --mass M --arms A,B,.. [--repeats R] [--out DIR]
//! lum-engine steps  --ledger L --hash H --mass M --arms A,B,.. [--samples N]
//! ```
//!
//! `evolve` relaxes the starting model once, then evolves it with every
//! arm to the end of the main sequence, `R` times in rotated arm order.
//! `steps` evolves the `face-corr` arm once, keeps `N` states spread over
//! the run, and takes one engine step from each with every arm.
#![allow(
    clippy::semicolon_if_nothing_returned,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{ExitStatus, Ledger, RunEnd, RunStart};
use spyres_next_lum::engexp::{
    arm, at_xc, evolve_arm, one_step, state_diff, ArmSpec, EvolveOut, Rule,
    SolveRec,
};
use spyres_next_num::Exact;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::ToyConfig;

const EXPERIMENT: &str = "p-lum-2224-v2";
const XCS: [f64; 5] = [0.6, 0.4, 0.2, 0.05, 0.01];

fn fv(x: f64) -> Value {
    if x.is_finite() {
        Value::Float(x)
    } else {
        Value::Null
    }
}

fn iv(x: u64) -> Value {
    Value::Int(i64::try_from(x).unwrap_or(i64::MAX))
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn median(v: &[f64]) -> f64 {
    let mut v: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[allow(clippy::cast_precision_loss)]
fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 {
        f64::NAN
    } else {
        a as f64 / b as f64
    }
}

struct Opts {
    cmd: String,
    ledger: PathBuf,
    hash: String,
    mass: f64,
    arms: Vec<ArmSpec>,
    repeats: usize,
    samples: usize,
    out: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        cmd: args.first().cloned().ok_or("no command")?,
        ledger: PathBuf::from("ledger.jsonl"),
        hash: String::new(),
        mass: 1.3,
        arms: Vec::new(),
        repeats: 1,
        samples: 20,
        out: None,
    };
    let mut i = 1;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args
            .get(i + 1)
            .cloned()
            .ok_or(format!("{key} needs a value"))?;
        match key {
            "--ledger" => o.ledger = PathBuf::from(val),
            "--hash" => o.hash = val,
            "--mass" => o.mass = val.parse().map_err(|e| format!("{e}"))?,
            "--arms" => {
                o.arms = val.split(',').map(arm).collect::<Result<_, _>>()?;
            }
            "--repeats" => {
                o.repeats = val.parse().map_err(|e| format!("{e}"))?
            }
            "--samples" => {
                o.samples = val.parse().map_err(|e| format!("{e}"))?
            }
            "--out" => o.out = Some(PathBuf::from(val)),
            _ => return Err(format!("unknown option {key}")),
        }
        i += 2;
    }
    if o.arms.is_empty() {
        return Err("--arms is required".into());
    }
    Ok(o)
}

fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .trim()
        .to_owned()
}

fn recipe(kind: &str, o: &Opts, a: &ArmSpec) -> Value {
    obj(vec![
        ("kind", Value::from(kind)),
        ("mass_msun", fv(o.mass)),
        ("form", Value::from(format!("{:?}", a.form))),
        ("energy_scale", Value::from(format!("{:?}", a.scale))),
        ("rule", Value::from(format!("{:?}", a.rule))),
        ("newton_target", a.newton_target.map_or(Value::Null, fv)),
        ("repeats", iv(o.repeats as u64)),
        ("loadavg_at_start", Value::from(load())),
    ])
}

/// Solve statistics: (mean iterations, stalled fraction, gold2 stall
/// fraction, largest final residual, median floor ratio of gold2-stalled
/// solves, fraction of those ratios in [0.05, 2]).
fn solve_stats(solves: &[SolveRec]) -> [f64; 6] {
    let n = solves.len();
    let iters: u64 = solves.iter().map(|s| u64::from(s.iterations)).sum();
    let stalled = solves
        .iter()
        .filter(|s| !s.converged || s.iterations >= 10)
        .count();
    let g2: Vec<&SolveRec> = solves
        .iter()
        .filter(|s| !s.met_gold2_tight(false))
        .collect();
    let fmax = solves
        .iter()
        .filter_map(|s| s.residuals.last())
        .fold(0.0_f64, |m, r| m.max(r.max));
    let ratios: Vec<f64> = g2
        .iter()
        .filter_map(|s| s.residuals.last())
        .map(|r| r.max / r.floor_at_max)
        .collect();
    let inside = ratios.iter().filter(|r| (0.05..=2.0).contains(*r)).count();
    #[allow(clippy::cast_precision_loss)]
    let mean = if n == 0 {
        f64::NAN
    } else {
        iters as f64 / n as f64
    };
    [
        mean,
        ratio(stalled, n),
        ratio(g2.len(), n),
        fmax,
        median(&ratios),
        ratio(inside, ratios.len()),
    ]
}

fn answers(e: &EvolveOut) -> Value {
    let mut m = BTreeMap::new();
    for xc in XCS {
        let h = &e.history;
        m.insert(
            format!("xc{xc}"),
            obj(vec![
                ("log_l", at_xc(h, xc, |r| r.log_l).map_or(Value::Null, fv)),
                (
                    "log_teff",
                    at_xc(h, xc, |r| r.log_teff).map_or(Value::Null, fv),
                ),
                (
                    "age_yr",
                    at_xc(h, xc, |r| r.star_age).map_or(Value::Null, fv),
                ),
            ]),
        );
    }
    if let Some(r) = e.history.last() {
        m.insert(
            "end".into(),
            obj(vec![
                ("age_yr", fv(r.star_age)),
                ("log_l", fv(r.log_l)),
                ("log_teff", fv(r.log_teff)),
                ("center_h1", fv(r.center_h1)),
                ("num_zones", iv(r.num_zones as u64)),
            ]),
        );
    }
    Value::Object(m)
}

fn write_history(dir: &PathBuf, mass: f64, name: &str, e: &EvolveOut) {
    let mut s = String::from(
        "model\tage_yr\tlog_dt_yr\tnum_zones\tlog_l\tlog_teff\tlog_r\tcenter_h1\n",
    );
    for r in &e.history {
        let _ = writeln!(
            s,
            "{}\t{:.17e}\t{:.17e}\t{}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}",
            r.model_number,
            r.star_age,
            r.log_dt,
            r.num_zones,
            r.log_l,
            r.log_teff,
            r.log_r,
            r.center_h1
        );
    }
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("hist_{mass}_{name}.tsv")), s);
}

fn cmd_evolve(o: &Opts) -> Result<(), String> {
    let ledger = Ledger::new(&o.ledger);
    let cfg = ToyConfig::baseline(o.mass);
    let t0 = std::time::Instant::now();
    let start = zams_model::<Exact>(&cfg).map_err(|e| e.to_string())?.state;
    println!(
        "mass {} start model: {} zones, relaxed in {:.1} s",
        o.mass,
        start.n_zones(),
        t0.elapsed().as_secs_f64()
    );
    let starts: Vec<RunStart> = o
        .arms
        .iter()
        .map(|a| {
            RunStart::begin(EXPERIMENT, &o.hash, a.name, recipe("evolve", o, a))
        })
        .collect();
    for st in &starts {
        ledger.start_run(st).map_err(|e| e.to_string())?;
    }
    let na = o.arms.len();
    let mut walls = vec![Vec::new(); na];
    let mut first: Vec<Option<EvolveOut>> = vec![None; na];
    for rep in 0..o.repeats {
        for j in 0..na {
            let i = (j + rep) % na;
            let a = &o.arms[i];
            let e = evolve_arm::<Exact>(&cfg, a, &start, 0);
            println!(
                "rep {rep} {:<17} steps {:>5} tries {:>5} iters {:>6} wall {:>7.2} s load {}{}",
                a.name,
                e.steps,
                e.work.tries,
                e.work.iterations,
                e.wall_s,
                load(),
                e.error.as_ref().map_or(String::new(), |m| format!(" FAILED: {m}"))
            );
            walls[i].push(e.wall_s);
            if first[i].is_none() {
                first[i] = Some(e);
            }
        }
    }
    for (i, a) in o.arms.iter().enumerate() {
        let Some(e) = first[i].take() else { continue };
        if let Some(dir) = &o.out {
            write_history(dir, o.mass, a.name, &e);
        }
        let st = solve_stats(&e.solves);
        let w = &walls[i];
        let wmin = w.iter().copied().fold(f64::INFINITY, f64::min);
        let wmax = w.iter().copied().fold(0.0_f64, f64::max);
        println!(
            "{:<17} solves {:>6} iters/solve {:.3} stalled {:.4} gold2-stall {:.4} final-resid-max {:.2e} floor-ratio median {:.3} in[0.05,2] {:.3} wall median {:.2} s [{:.2}, {:.2}]",
            a.name,
            e.solves.len(),
            st[0],
            st[1],
            st[2],
            st[3],
            st[4],
            st[5],
            median(w),
            wmin,
            wmax
        );
        let mut m = BTreeMap::new();
        m.insert("steps".to_owned(), iv(e.steps));
        m.insert("tries".to_owned(), iv(e.work.tries));
        m.insert("iters_total".to_owned(), iv(e.work.iterations));
        m.insert("iters_mean".to_owned(), fv(st[0]));
        m.insert("stalled_frac".to_owned(), fv(st[1]));
        m.insert("gold2_stall_frac".to_owned(), fv(st[2]));
        m.insert("final_resid_max".to_owned(), fv(st[3]));
        m.insert("floor_ratio_median".to_owned(), fv(st[4]));
        m.insert("wall_s".to_owned(), fv(median(w)));
        m.insert("answers".to_owned(), answers(&e));
        m.insert(
            "detail".to_owned(),
            obj(vec![
                ("solves", iv(e.solves.len() as u64)),
                ("floor_ratio_in_0p05_2", fv(st[5])),
                (
                    "wall_s_all",
                    Value::Array(w.iter().map(|x| fv(*x)).collect()),
                ),
                ("wall_s_min", fv(wmin)),
                ("wall_s_max", fv(wmax)),
                ("residual_evaluations", iv(e.work.residuals)),
                ("jacobians", iv(e.work.jacobians)),
                ("loadavg_at_end", Value::from(load())),
                ("error", e.error.clone().map_or(Value::Null, Value::from)),
            ]),
        );
        let status = if e.error.is_some() {
            ExitStatus::Failed
        } else {
            ExitStatus::Ok
        };
        ledger
            .finish_run(&RunEnd::finish(&starts[i], status, None, m))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cmd_steps(o: &Opts) -> Result<(), String> {
    let ledger = Ledger::new(&o.ledger);
    let cfg = ToyConfig::baseline(o.mass);
    let start = zams_model::<Exact>(&cfg).map_err(|e| e.to_string())?.state;
    let base = arm("face-corr")?;
    // A first pass to count steps, then keep `samples` spread states.
    let probe = evolve_arm::<Exact>(&cfg, &base, &start, 0);
    if let Some(m) = &probe.error {
        return Err(format!("face-corr evolution failed: {m}"));
    }
    let every = (probe.steps / o.samples as u64).max(1);
    let kept = evolve_arm::<Exact>(&cfg, &base, &start, every).kept;
    println!(
        "mass {}: {} face-corr steps, {} states kept every {every}",
        o.mass,
        probe.steps,
        kept.len()
    );
    let reference = arm("ref-tight")?;
    let starts: Vec<RunStart> = o
        .arms
        .iter()
        .map(|a| {
            RunStart::begin(
                EXPERIMENT,
                &o.hash,
                a.name,
                recipe("single-step", o, a),
            )
        })
        .collect();
    for st in &starts {
        ledger.start_run(st).map_err(|e| e.to_string())?;
    }
    let mut refs = Vec::new();
    for s in &kept {
        refs.push(one_step::<Exact>(&cfg, &reference, s));
    }
    // Per arm: worst difference to the reference, and to the face or
    // increment twin under the same rule.
    let mut results: Vec<Vec<Option<(State, f64, u64, Vec<SolveRec>)>>> =
        Vec::new();
    for a in &o.arms {
        let mut v = Vec::new();
        for s in &kept {
            v.push(one_step::<Exact>(&cfg, a, s).ok());
        }
        results.push(v);
    }
    for (i, a) in o.arms.iter().enumerate() {
        let mut worst = [0.0_f64; 4];
        let mut dt_mismatch = 0usize;
        let mut failed = 0usize;
        let mut solves = Vec::new();
        let mut rows = Vec::new();
        for (j, r) in results[i].iter().enumerate() {
            let (Some((st, dt, tries, sv)), Ok((rs, rdt, _, _))) =
                (r, &refs[j])
            else {
                failed += 1;
                continue;
            };
            solves.extend(sv.iter().cloned());
            if (dt - rdt).abs() > 0.0 || *tries != 1 {
                dt_mismatch += 1;
            }
            let d = state_diff(rs, st).unwrap_or([f64::NAN; 4]);
            for (w, x) in worst.iter_mut().zip(d) {
                *w = w.max(x);
            }
            rows.push(obj(vec![
                ("model", iv(kept[j].model_number)),
                ("dt_s", fv(*dt)),
                ("tries", iv(*tries)),
                ("d_ln_rho", fv(d[0])),
                ("d_ln_t", fv(d[1])),
                ("d_ln_r", fv(d[2])),
                ("d_l_rel", fv(d[3])),
            ]));
        }
        // Twin under the same rule (face <-> increment).
        let twin = o.arms.iter().position(|b| {
            b.rule == a.rule
                && b.newton_target == a.newton_target
                && b.form != a.form
                && b.scale == a.scale
        });
        let mut twin_worst = [f64::NAN; 4];
        if let Some(t) = twin {
            twin_worst = [0.0; 4];
            for j in 0..kept.len() {
                if let (Some(x), Some(y)) = (&results[i][j], &results[t][j]) {
                    if let Some(d) = state_diff(&x.0, &y.0) {
                        for (w, v) in twin_worst.iter_mut().zip(d) {
                            *w = w.max(v);
                        }
                    }
                }
            }
        }
        let st = solve_stats(&solves);
        println!(
            "{:<17} vs ref-tight: ln rho {:.2e} ln T {:.2e} ln r {:.2e} L/Lmax {:.2e}; vs twin {:?}; iters/solve {:.3} stalled {:.3} gold2-stall {:.3}; dt or try mismatches {dt_mismatch}, failures {failed}",
            a.name, worst[0], worst[1], worst[2], worst[3],
            twin_worst.map(|v| format!("{v:.2e}")),
            st[0], st[1], st[2]
        );
        let mut m = BTreeMap::new();
        m.insert("iters_mean".to_owned(), fv(st[0]));
        m.insert("stalled_frac".to_owned(), fv(st[1]));
        m.insert("gold2_stall_frac".to_owned(), fv(st[2]));
        m.insert("final_resid_max".to_owned(), fv(st[3]));
        m.insert("floor_ratio_median".to_owned(), fv(st[4]));
        m.insert(
            "answers".to_owned(),
            obj(vec![
                ("vs_ref_d_ln_rho", fv(worst[0])),
                ("vs_ref_d_ln_t", fv(worst[1])),
                ("vs_ref_d_ln_r", fv(worst[2])),
                ("vs_ref_d_l_rel", fv(worst[3])),
                ("vs_twin_d_ln_rho", fv(twin_worst[0])),
                ("vs_twin_d_ln_t", fv(twin_worst[1])),
                ("vs_twin_d_ln_r", fv(twin_worst[2])),
                ("vs_twin_d_l_rel", fv(twin_worst[3])),
                ("dt_or_try_mismatches", iv(dt_mismatch as u64)),
                ("failures", iv(failed as u64)),
            ]),
        );
        m.insert("detail".to_owned(), Value::Array(rows));
        ledger
            .finish_run(&RunEnd::finish(&starts[i], ExitStatus::Ok, None, m))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

use spyres_next_engine::state::State;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = parse(&args).and_then(|o| match o.cmd.as_str() {
        "evolve" => cmd_evolve(&o),
        "steps" => cmd_steps(&o),
        c => Err(format!("unknown command {c}")),
    });
    if let Err(e) = result {
        eprintln!("lum-engine: {e}");
        std::process::exit(1);
    }
    let _ = Rule::Correction;
}
