// SPDX-License-Identifier: GPL-3.0-or-later
//! Command line of the `#2224` luminosity prototype. Every run writes a
//! start row and an end row to the experiment ledger (`--ledger`).
//!
//! ```text
//! lum-exp capture --ledger L --hash H [--zones-out DIR] SNAPSHOT_DIR...
//! lum-exp lincost --ledger L --hash H [--rounds N --reps N] SNAPSHOT_DIR...
//! lum-exp frozen  --ledger L --hash H SNAPSHOT_DIR...
//! lum-exp toy     --ledger L --hash H --arm ARM [--mass M --every N --states N]
//! ```
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::semicolon_if_nothing_returned,
    clippy::type_complexity
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{ExitStatus, Ledger, RunEnd, RunStart};
use spyres_next_lum::capreplay::{self, column_bounds, Arm, System, NV};
use spyres_next_lum::lincost;
use spyres_next_lum::toyexp;

const EXPERIMENT: &str = "p-lum-2224-v1";

fn fv(x: f64) -> Value {
    if x.is_finite() {
        Value::Float(x)
    } else {
        Value::Null
    }
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Opts {
    ledger: PathBuf,
    hash: String,
    zones_out: Option<PathBuf>,
    rounds: usize,
    reps: usize,
    arm: String,
    mass: f64,
    every: u64,
    states: usize,
    dirs: Vec<PathBuf>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        ledger: PathBuf::from("ledger.jsonl"),
        hash: String::new(),
        zones_out: None,
        rounds: 9,
        reps: 15,
        arm: "baseline".into(),
        mass: 1.0,
        every: 10,
        states: 30,
        dirs: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let key = args[i].clone();
        let next = args.get(i + 1).cloned();
        let mut used = false;
        let mut val = || {
            used = true;
            next.clone().ok_or(format!("{key} needs a value"))
        };
        match key.as_str() {
            "--ledger" => o.ledger = PathBuf::from(val()?),
            "--hash" => o.hash = val()?,
            "--zones-out" => o.zones_out = Some(PathBuf::from(val()?)),
            "--rounds" => {
                o.rounds = val()?.parse().map_err(|e| format!("{e}"))?
            }
            "--reps" => o.reps = val()?.parse().map_err(|e| format!("{e}"))?,
            "--arm" => o.arm = val()?,
            "--mass" => o.mass = val()?.parse().map_err(|e| format!("{e}"))?,
            "--every" => {
                o.every = val()?.parse().map_err(|e| format!("{e}"))?
            }
            "--states" => {
                o.states = val()?.parse().map_err(|e| format!("{e}"))?
            }
            s => o.dirs.push(PathBuf::from(s)),
        }
        i += if used { 2 } else { 1 };
    }
    if o.hash.len() != 64 {
        return Err("--hash must be the 64-digit registration hash".into());
    }
    Ok(o)
}

fn label(dir: &Path) -> String {
    let c: Vec<_> = dir.components().rev().take(2).collect();
    c.iter()
        .rev()
        .map(|x| x.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn frac_le(v: &[f64], t: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let r = v.iter().filter(|x| **x <= t).count() as f64 / v.len() as f64;
    r
}

/// Captured-state replay: every arm on every snapshot directory.
#[allow(clippy::too_many_lines)]
fn cmd_capture(o: &Opts) -> Result<(), String> {
    let ledger = Ledger::new(&o.ledger);
    let mut systems = Vec::new();
    for d in &o.dirs {
        let sys = System::load(d, 1)?;
        let (exact, res) = sys.exact_solution()?;
        eprintln!(
            "{}: nz {} model {} dt {:.3e} s; a mismatch {:.1e}; exact-solution residual {:.1e}",
            label(d),
            sys.nz,
            sys.model,
            sys.dt,
            sys.a_mismatch,
            res
        );
        systems.push((label(d), d.clone(), sys, exact));
    }
    for arm in Arm::ALL {
        let start = RunStart::begin(
            EXPERIMENT,
            &o.hash,
            arm.name(),
            obj(vec![
                ("kind", "capture-replay structure-only".into()),
                (
                    "captures",
                    Value::Array(
                        systems
                            .iter()
                            .map(|s| Value::from(s.0.as_str()))
                            .collect(),
                    ),
                ),
                ("newton_iterations", Value::Int(8)),
                ("plateau_iterations", "3..=8".into()),
            ]),
        );
        ledger.start_run(&start).map_err(|e| e.to_string())?;
        let mut detail = BTreeMap::new();
        let (mut fmin, mut fbmin, mut fmax, mut omax) =
            (1.0_f64, 1.0_f64, 0.0_f64, 0.0_f64);
        let mut meds = Vec::new();
        for (name, _dir, sys, exact) in &systems {
            let r = capreplay::run_arm(sys, exact, arm, 8)?;
            let pe: Vec<f64> = r.plateau.iter().map(|p| p[sys.e]).collect();
            let po: Vec<f64> = r
                .plateau
                .iter()
                .map(|p| {
                    (0..NV)
                        .filter(|i| *i != sys.e)
                        .fold(0.0_f64, |a, i| a.max(p[i]))
                })
                .collect();
            let f9 = frac_le(&pe, 1e-9);
            let fb9 = frac_le(&r.bound, 1e-9);
            let mx = pe.iter().fold(0.0_f64, |a, b| a.max(*b));
            let om = po.iter().fold(0.0_f64, |a, b| a.max(*b));
            let mut pm = pe.clone();
            let md = median(&mut pm);
            let per_iter: Vec<Value> = r
                .history
                .iter()
                .map(|h| fv(h.iter().fold(0.0_f64, |a, z| a.max(z[sys.e]))))
                .collect();
            let f8 = frac_le(&pe, 1e-8);
            let bmax = r.bound.iter().fold(0.0_f64, |a, b| a.max(*b));
            println!(
                "{:<16} {:<34} frac<=1e-9 {:.4} (bound {:.4}) frac<=1e-8 {:.4} max {:.2e} median {:.2e} bound_max {:.2e} other_rows_max {:.2e} link {:.1e}",
                arm.name(), name, f9, fb9, f8, mx, md, bmax, om, r.link_max
            );
            fmin = fmin.min(f9);
            fbmin = fbmin.min(fb9);
            fmax = fmax.max(mx);
            omax = omax.max(om);
            meds.push(md);
            detail.insert(
                name.clone(),
                obj(vec![
                    ("frac_le_1e9", fv(f9)),
                    ("frac_le_1e9_bound", fv(fb9)),
                    ("frac_le_1e8", fv(f8)),
                    ("max", fv(mx)),
                    ("median", fv(md)),
                    ("bound_max", fv(bmax)),
                    ("other_rows_max", fv(om)),
                    ("link_max", fv(r.link_max)),
                    ("energy_max_by_iteration", Value::Array(per_iter)),
                ]),
            );
            if let Some(dir) = &o.zones_out {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let mut s = String::from("k\ta_scaled_D_EL\tplateau_E\tbound_E\tplateau_rows\tcolbound_E_lnd\tcolbound_E_lnT\tcolbound_E_lnR\tcolbound_E_L\tmaxcolbound_otherrows\n");
                for k in 0..sys.nz {
                    let cb = column_bounds(sys, k);
                    let other = (0..NV)
                        .filter(|i| *i != sys.e)
                        .flat_map(|i| cb[i].iter().copied())
                        .fold(0.0_f64, f64::max);
                    let _ = writeln!(
                        s,
                        "{k}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}",
                        sys.jdi[k][sys.e][sys.jl],
                        pe[k],
                        r.bound[k],
                        po[k],
                        cb[sys.e][0],
                        cb[sys.e][1],
                        cb[sys.e][2],
                        cb[sys.e][3],
                        other
                    );
                }
                let f = dir.join(format!(
                    "{}_{}.tsv",
                    name.replace('/', "__"),
                    arm.name()
                ));
                std::fs::write(f, s).map_err(|e| e.to_string())?;
            }
        }
        let mut metrics = BTreeMap::new();
        metrics.insert("floor_frac_le_1e9".to_owned(), fv(fmin));
        metrics.insert("floor_frac_le_1e9_bound".to_owned(), fv(fbmin));
        metrics.insert("floor_max".to_owned(), fv(fmax));
        metrics.insert("floor_median".to_owned(), fv(median(&mut meds)));
        metrics.insert("floor_other_max".to_owned(), fv(omax));
        metrics.insert("detail".to_owned(), Value::Object(detail));
        ledger
            .finish_run(&RunEnd::finish(&start, ExitStatus::Ok, None, metrics))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Linear-solve cost of the arms on captured matrices.
#[allow(clippy::too_many_lines)]
fn cmd_lincost(o: &Opts) -> Result<(), String> {
    let ledger = Ledger::new(&o.ledger);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let mut per_arm: BTreeMap<
        &str,
        (RunStart, BTreeMap<String, Value>, Vec<f64>),
    > = BTreeMap::new();
    for arm in ["baseline", "increment", "increment-block"] {
        let st = RunStart::begin(
            EXPERIMENT,
            &o.hash,
            arm,
            obj(vec![
                ("kind", "linear-solve cost on captured matrices".into()),
                ("rounds", Value::Int(i64::try_from(o.rounds).unwrap_or(0))),
                ("reps", Value::Int(i64::try_from(o.reps).unwrap_or(0))),
                ("loadavg_at_start", Value::from(load.trim())),
            ]),
        );
        ledger.start_run(&st).map_err(|e| e.to_string())?;
        per_arm.insert(arm, (st, BTreeMap::new(), Vec::new()));
    }
    for d in &o.dirs {
        let cap =
            spyres_next_capture::Capture::open(d).map_err(|e| e.to_string())?;
        let entry = cap
            .manifest
            .snapshots
            .iter()
            .find(|s| !s.jacobian_iterations.is_empty())
            .ok_or("no Jacobian")?;
        let snap = cap
            .snapshot(entry.star, entry.model, entry.call)
            .map_err(|e| e.to_string())?;
        let names = snap.names;
        let zones = snap.call.zones.as_ref().ok_or("no zones")?;
        let jac = snap
            .call
            .iteration(1)
            .and_then(|i| i.jacobian.as_ref())
            .ok_or("no jac")?;
        let nvar = names.variables.len();
        let width = names.nvar_hydro + names.species;
        let e = names
            .equations
            .iter()
            .position(|q| q == "dlnE_dt")
            .ok_or("no e")?;
        let jl = names
            .variables
            .iter()
            .position(|q| q == "L")
            .ok_or("no L")?;
        let l: Vec<f64> =
            (0..zones.nz).map(|k| zones.state[k * width + jl]).collect();
        let s4 = lincost::frozen_matrix(jac, NV, e, jl, &l, false);
        let s5 = lincost::frozen_matrix(jac, NV, e, jl, &l, true);
        let f12 = lincost::frozen_matrix(jac, nvar, e, jl, &l, false);
        let f13 = lincost::frozen_matrix(jac, nvar, e, jl, &l, true);
        let arms = vec![
            ("baseline-4".to_owned(), &s4, None),
            ("increment-4".to_owned(), &s4, Some((e, jl))),
            ("increment-block-5".to_owned(), &s5, None),
            (format!("baseline-{nvar}"), &f12, None),
            (format!("increment-{nvar}"), &f12, Some((e, jl))),
            (format!("increment-block-{}", nvar + 1), &f13, None),
        ];
        let t = lincost::time_arms(&arms, o.rounds, o.reps);
        let name = label(d);
        let growth = [
            lincost::inverse_growth(&s4),
            lincost::inverse_growth(&s5),
            lincost::inverse_growth(&f12),
            lincost::inverse_growth(&f13),
        ];
        println!("{name}: nz {} inverse growth s4 {:.3e} s5 {:.3e} full {:.3e} full+1 {:.3e}", zones.nz, growth[0], growth[1], growth[2], growth[3]);
        // Ratios per round against the baseline of the same block family.
        for (fam, base_i) in [("structure", 0_usize), ("full", 3)] {
            for (arm, off) in [
                ("baseline", 0_usize),
                ("increment", 1),
                ("increment-block", 2),
            ] {
                let a = &t[base_i + off];
                let b = &t[base_i];
                let mut ratios: Vec<f64> = a
                    .per_round
                    .iter()
                    .zip(&b.per_round)
                    .map(|(x, y)| x / y)
                    .collect();
                let mut abs = a.per_round.clone();
                let rmed = median(&mut ratios);
                let (rlo, rhi) = (ratios[0], ratios[ratios.len() - 1]);
                let amed = median(&mut abs);
                println!(
                    "  {fam:<9} {arm:<16} n {:>2}  {:.1} us/call  ratio {:.3} [{:.3}, {:.3}]",
                    a.n,
                    amed * 1e6,
                    rmed,
                    rlo,
                    rhi
                );
                let entry = per_arm.get_mut(arm).ok_or("arm")?;
                entry.1.insert(
                    format!("{name}:{fam}"),
                    obj(vec![
                        ("block", Value::Int(i64::try_from(a.n).unwrap_or(0))),
                        ("us_per_call_median", fv(amed * 1e6)),
                        ("ratio_median", fv(rmed)),
                        ("ratio_min", fv(rlo)),
                        ("ratio_max", fv(rhi)),
                    ]),
                );
                if fam == "full" {
                    entry.2.push(rmed);
                }
            }
        }
    }
    let load_end = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    for (_, (st, mut detail, mut ratios)) in per_arm {
        detail.insert("loadavg_at_end".into(), Value::from(load_end.trim()));
        let mut m = BTreeMap::new();
        m.insert("lin_time_ratio".to_owned(), fv(median(&mut ratios)));
        m.insert("detail".to_owned(), Value::Object(detail));
        ledger
            .finish_run(&RunEnd::finish(&st, ExitStatus::Ok, None, m))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Gold2 verdict of one iteration (`controls.defaults`: iterations 1-4 max
/// 1e-9 and norm 1e-11; 5-9 max 1e-8 and norm 1e-10; from 10 max 1e-5 and
/// norm 1e-8).
fn gold2_ok(iter: usize, norm: f64, max: f64) -> bool {
    let (tn, tm) = if iter < 5 {
        (1e-11, 1e-9)
    } else if iter < 10 {
        (1e-10, 1e-8)
    } else {
        (1e-8, 1e-5)
    };
    norm <= tn && max <= tm
}

/// Frozen-engine iterations and stalls from the captured `RESID` records.
fn cmd_frozen(o: &Opts) -> Result<(), String> {
    let ledger = Ledger::new(&o.ledger);
    let st = RunStart::begin(
        EXPERIMENT,
        &o.hash,
        "baseline",
        obj(vec![(
            "kind",
            "frozen-engine RESID records of the captures".into(),
        )]),
    );
    ledger.start_run(&st).map_err(|e| e.to_string())?;
    let mut detail = BTreeMap::new();
    let (mut all_iters, mut all_stall, mut all_n) = (0usize, 0usize, 0usize);
    for d in &o.dirs {
        let (rec, eq_e) = capreplay::frozen_resid(&d.join("stepdump.txt"))?;
        let (mut n, mut iters, mut stalled, mut energy_max) =
            (0usize, 0usize, 0usize, 0usize);
        let mut first_floor = Vec::new();
        let mut last_max = Vec::new();
        for v in rec.values() {
            n += 1;
            let last = v.last().map_or(0, |x| x.0);
            iters += last;
            // Stalled: no iteration before 10 met gold2.
            if !v.iter().any(|x| x.0 < 10 && gold2_ok(x.0, x.1, x.2)) {
                stalled += 1;
            }
            if v.last().is_some_and(|x| x.4 == eq_e) {
                energy_max += 1;
            }
            if let Some(x) = v.last() {
                last_max.push(x.2);
            }
            // First iteration whose max residual is within 3x of the final
            // plateau (the floor reached).
            if let Some(fin) = v.last().map(|x| x.2) {
                if let Some(x) = v.iter().find(|x| x.2 <= 3.0 * fin) {
                    #[allow(clippy::cast_precision_loss)]
                    first_floor.push(x.0 as f64);
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mean_it = iters as f64 / n.max(1) as f64;
        #[allow(clippy::cast_precision_loss)]
        let sf = stalled as f64 / n.max(1) as f64;
        let mfirst = median(&mut first_floor);
        let mlast = median(&mut last_max);
        println!(
            "{}: calls {n} mean iterations {mean_it:.2} stalled {stalled} ({sf:.3}); last-iteration max residual in energy row {energy_max}; median final max residual {mlast:.2e}; median first iteration at the plateau {mfirst}",
            label(d)
        );
        all_n += n;
        all_iters += iters;
        all_stall += stalled;
        detail.insert(
            label(d),
            obj(vec![
                ("calls", Value::Int(i64::try_from(n).unwrap_or(0))),
                ("iters_mean", fv(mean_it)),
                ("stalled", Value::Int(i64::try_from(stalled).unwrap_or(0))),
                (
                    "final_max_in_energy_row",
                    Value::Int(i64::try_from(energy_max).unwrap_or(0)),
                ),
                ("median_final_max_residual", fv(mlast)),
                ("median_first_plateau_iteration", fv(mfirst)),
            ]),
        );
    }
    let mut m = BTreeMap::new();
    #[allow(clippy::cast_precision_loss)]
    m.insert(
        "iters_mean".to_owned(),
        fv(all_iters as f64 / all_n.max(1) as f64),
    );
    #[allow(clippy::cast_precision_loss)]
    m.insert(
        "stalled_frac".to_owned(),
        fv(all_stall as f64 / all_n.max(1) as f64),
    );
    m.insert("detail".to_owned(), Value::Object(detail));
    ledger
        .finish_run(&RunEnd::finish(&st, ExitStatus::Ok, None, m))
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        eprintln!("usage: lum-exp capture|lincost|frozen|toy ...");
        std::process::exit(2);
    };
    let r = parse(&args[1..]).and_then(|o| match cmd.as_str() {
        "capture" => cmd_capture(&o),
        "lincost" => cmd_lincost(&o),
        "frozen" => cmd_frozen(&o),
        "toy" => toyexp::cmd_toy(
            &o.ledger, &o.hash, EXPERIMENT, &o.arm, o.mass, o.every, o.states,
        ),
        c => Err(format!("unknown command {c}")),
    });
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
