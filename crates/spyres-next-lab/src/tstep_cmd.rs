// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-lab tstep` command (prototype `P-TIME`, `#2226`).
//!
//! ```text
//! spyres-lab tstep --mass M --out DIR --ledger PATH --arms a,b,c,d
//!     [--dt-coeffs 2,1,0.5] [--tols 1e-3,3e-4] [--frozen-mesh]
//!     [--label TEXT] [--arm-name NAME]
//! ```
//!
//! Builds the starting model once, then runs the arms alternately over the
//! ladder index (`--dt-coeffs` for arm a, `--tols` for the others), each
//! run between its ledger rows under the registration of [`EXPERIMENT`]
//! (which must already be in the ledger). `--arm-name` books every run
//! under another registered arm (`ref`). Each run writes
//! `DIR/<arm>_<setting>/run.json` and `he4.txt`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use spyres_next_num::{CostCounters, Exact};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::run::HistoryRow;
use spyres_next_toy::tstep::{evolve_tstep, Arm, TstepConfig, TstepOutput};
use spyres_next_toy::{ToyConfig, ToyError};

use crate::json::Value;
use crate::ledger::{parse_lines, ExitStatus, Ledger, Row, RunEnd, RunStart};
use crate::timing::TimedRun;

/// Experiment id of the `P-TIME` registration.
pub const EXPERIMENT: &str = "p-time/second-order-steps-toy";

fn registration_hash(
    ledger: &Ledger,
    experiment: &str,
) -> Result<String, String> {
    let text = ledger.read_text().map_err(|e| e.to_string())?;
    for (_, row) in parse_lines(&text) {
        if let Ok(Row::Registration { registration, hash }) = row {
            if registration.experiment == experiment
                && registration.hash() == hash
            {
                return Ok(hash);
            }
        }
    }
    Err(format!(
        "no valid registration of {experiment} in the ledger"
    ))
}

/// Value at `c` of the quadratic through `(xs[i], ys[i])`.
fn quad(xs: [f64; 3], ys: [f64; 3], c: f64) -> f64 {
    let mut v = 0.0;
    for i in 0..3 {
        let mut l = 1.0;
        for j in 0..3 {
            if j != i {
                l *= (c - xs[j]) / (xs[i] - xs[j]);
            }
        }
        v += l * ys[i];
    }
    v
}

/// Clock observables: (age, log L, log Teff, core mass) at `X_c = 0.5`
/// and (age, log L, log Teff) at the TAMS.
fn observables(h: &[HistoryRow]) -> Option<[f64; 7]> {
    let i = h.iter().position(|r| r.center_h1 <= 0.5)?;
    if i == 0 || h.len() < 3 {
        return None;
    }
    let idx = if i + 1 < h.len() {
        [i - 1, i, i + 1]
    } else {
        [i - 2, i - 1, i]
    };
    let at = |f: &dyn Fn(&HistoryRow) -> f64,
              clk: &dyn Fn(&HistoryRow) -> f64,
              ix: [usize; 3],
              c: f64| {
        quad(ix.map(|k| clk(&h[k])), ix.map(|k| f(&h[k])), c)
    };
    let xc = |r: &HistoryRow| r.center_h1;
    let n = h.len();
    let tams = [n - 3, n - 2, n - 1];
    let lx = |r: &HistoryRow| r.center_h1.max(1e-300).log10();
    Some([
        at(&|r| r.star_age, &xc, idx, 0.5),
        at(&|r| r.log_l, &xc, idx, 0.5),
        at(&|r| r.log_teff, &xc, idx, 0.5),
        at(&|r| r.mass_conv_core, &xc, idx, 0.5),
        at(&|r| r.star_age, &lx, tams, -4.0),
        at(&|r| r.log_l, &lx, tams, -4.0),
        at(&|r| r.log_teff, &lx, tams, -4.0),
    ])
}

const OBS: [&str; 7] = [
    "age_xc05_yr",
    "logL_xc05",
    "logTeff_xc05",
    "mcc_xc05",
    "age_tams_yr",
    "logL_tams",
    "logTeff_tams",
];

fn loadavg() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(f64::NAN)
}

fn int(n: u64) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

struct Opts {
    mass: f64,
    out: PathBuf,
    ledger: PathBuf,
    arms: Vec<Arm>,
    dt_coeffs: Vec<f64>,
    tols: Vec<f64>,
    frozen: bool,
    label: String,
    experiment: String,
    arm_name: Option<String>,
    schwarzschild: bool,
    mesh_coeff: f64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        mass: f64::NAN,
        out: PathBuf::new(),
        ledger: PathBuf::new(),
        arms: Vec::new(),
        dt_coeffs: vec![1.0],
        tols: vec![1e-4],
        frozen: false,
        label: String::new(),
        experiment: EXPERIMENT.to_owned(),
        arm_name: None,
        schwarzschild: false,
        mesh_coeff: 1.0,
    };
    let mut it = args.iter();
    let list = |s: &str| -> Result<Vec<f64>, String> {
        s.split(',')
            .map(|v| v.parse::<f64>().map_err(|e| format!("{v}: {e}")))
            .collect()
    };
    while let Some(f) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{f} needs a value"));
        match f.as_str() {
            "--mass" => o.mass = val()?.parse().map_err(|e| format!("{e}"))?,
            "--out" => o.out = PathBuf::from(val()?),
            "--ledger" => o.ledger = PathBuf::from(val()?),
            "--arms" => {
                o.arms = val()?
                    .split(',')
                    .map(|a| Arm::parse(a).ok_or(format!("unknown arm {a}")))
                    .collect::<Result<_, _>>()?;
            }
            "--dt-coeffs" => o.dt_coeffs = list(&val()?)?,
            "--tols" => o.tols = list(&val()?)?,
            "--frozen-mesh" => o.frozen = true,
            "--schwarzschild" => o.schwarzschild = true,
            "--mesh-coeff" => {
                o.mesh_coeff = val()?.parse().map_err(|e| format!("{e}"))?
            }
            "--label" => o.label = val()?,
            "--experiment" => o.experiment = val()?,
            "--arm-name" => o.arm_name = Some(val()?),
            _ => return Err(format!("unknown option {f}")),
        }
    }
    if o.mass.is_nan() || o.out.as_os_str().is_empty() || o.arms.is_empty() {
        return Err("--mass, --out and --arms are required".to_owned());
    }
    Ok(o)
}

/// Runs `spyres-lab tstep <args>`.
///
/// # Errors
///
/// Returns a message for usage, ledger and I/O errors.
pub fn run(args: &[String]) -> Result<u8, String> {
    let o = parse(args)?;
    let ledger = Ledger::new(o.ledger.clone());
    let hash = registration_hash(&ledger, &o.experiment)?;
    let mut toy = ToyConfig::baseline(o.mass);
    toy.mesh.coeff = o.mesh_coeff;
    toy.stop_at_tams = true;
    if o.schwarzschild {
        toy.conv.criterion = spyres_next_toy::mlt::Criterion::Schwarzschild;
    }
    let t0 = std::time::Instant::now();
    let start = zams_model::<Exact>(&toy).map_err(|e| e.to_string())?;
    eprintln!(
        "start model {} Msun: {} zones, {:.1} s",
        o.mass,
        start.state.n_zones(),
        t0.elapsed().as_secs_f64()
    );
    let n = o.dt_coeffs.len().max(o.tols.len());
    let mut failures = 0u8;
    for i in 0..n {
        for &arm in &o.arms {
            let (setting, cfg) = if matches!(
                arm,
                Arm::MesaLimits
                    | Arm::A2CoupledLimits
                    | Arm::A3CoupledMidLimits
            ) {
                let Some(&c) = o.dt_coeffs.get(i) else {
                    continue;
                };
                (
                    format!("dt{c}"),
                    TstepConfig {
                        toy: toy.clone().with_resolution(o.mesh_coeff, c),
                        arm,
                        tol: 0.0,
                        frozen_mesh: o.frozen,
                    },
                )
            } else {
                let Some(&t) = o.tols.get(i) else { continue };
                (
                    format!("tol{t:e}"),
                    TstepConfig {
                        toy: toy.clone(),
                        arm,
                        tol: t,
                        frozen_mesh: o.frozen,
                    },
                )
            };
            let dir = o.out.join(format!("{}_{setting}", arm.name()));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let book = o.arm_name.clone().unwrap_or(arm.name().to_owned());
            let recipe = Value::Object(BTreeMap::from([
                ("arm".to_owned(), Value::from(arm.name())),
                ("mass_msun".to_owned(), Value::Float(o.mass)),
                ("setting".to_owned(), Value::from(setting.as_str())),
                ("frozen_mesh".to_owned(), Value::Bool(o.frozen)),
                (
                    "mesh_coeff".to_owned(),
                    Value::from(format!("{}", o.mesh_coeff).as_str()),
                ),
                ("label".to_owned(), Value::from(o.label.as_str())),
                (
                    "probe_env".to_owned(),
                    Value::from(
                        [
                            "PTIME_EDGE",
                            "PTIME_FIXED_DT_YR",
                            "PTIME_NO_MIX",
                            "PTIME_STRANG",
                            "PTIME_COUPLE",
                            "PTIME_COUPLE_COEF",
                            "PTIME_FIXED_RAMP",
                            "PTIME_DT_JITTER",
                        ]
                        .iter()
                        .filter_map(|k| {
                            std::env::var(k).ok().map(|v| format!("{k}={v}"))
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                        .as_str(),
                    ),
                ),
                (
                    "criterion".to_owned(),
                    Value::from(if o.schwarzschild {
                        "schwarzschild"
                    } else {
                        "ledoux"
                    }),
                ),
                ("threads".to_owned(), int(1)),
                ("policy".to_owned(), Value::from("exact")),
            ]));
            let rs = RunStart::begin(&o.experiment, &hash, &book, recipe);
            ledger.start_run(&rs).map_err(|e| e.to_string())?;
            let load = loadavg();
            let mut out: Option<TstepOutput> = None;
            let timed = TimedRun::measure(
                || -> Result<(CostCounters, CostCounters), ToyError> {
                    let r = evolve_tstep::<Exact>(&cfg, start.state.clone())?;
                    let w = (r.work, r.wasted);
                    out = Some(r);
                    Ok(w)
                },
            );
            let end = match (&timed, &out) {
                (Ok(t), Some(r)) => {
                    let mut m = BTreeMap::new();
                    m.insert("wall_s".to_owned(), Value::Float(t.wall_s));
                    m.insert("loadavg_1m".to_owned(), Value::Float(load));
                    let w = &r.work;
                    m.insert("steps".to_owned(), int(w.steps));
                    m.insert("tries".to_owned(), int(w.tries));
                    m.insert("newton_iterations".to_owned(), int(w.iterations));
                    m.insert(
                        "factorizations".to_owned(),
                        int(w.factorizations),
                    );
                    m.insert("solves".to_owned(), int(w.solves));
                    m.insert(
                        "provider_zones".to_owned(),
                        int(w.provider_zones),
                    );
                    m.insert("burn_substeps".to_owned(), int(w.burn_substeps));
                    let obs = observables(&r.history);
                    for (j, name) in OBS.iter().enumerate() {
                        m.insert(
                            (*name).to_owned(),
                            obs.map_or(Value::Null, |v| Value::Float(v[j])),
                        );
                    }
                    let prof = dir.join("he4.txt");
                    let mut s = String::new();
                    for v in &r.he4_tams {
                        let _ = writeln!(s, "{v:.17e}");
                    }
                    std::fs::write(&prof, s).map_err(|e| e.to_string())?;
                    m.insert(
                        "he4_profile_file".to_owned(),
                        Value::from(prof.display().to_string().as_str()),
                    );
                    m.insert(
                        "fallbacks".to_owned(),
                        Value::Object(BTreeMap::from([
                            ("burn".to_owned(), int(r.stats.burn_fallbacks)),
                            ("mix".to_owned(), int(r.stats.mix_fallbacks)),
                            ("clips".to_owned(), int(r.stats.clips)),
                        ])),
                    );
                    m.insert(
                        "approximations".to_owned(),
                        int(r.approximations as u64),
                    );
                    let mut js = String::from("{\n");
                    let _ = writeln!(js, "  \"run\": \"{}\",", rs.run);
                    let _ = writeln!(js, "  \"arm\": \"{}\",", arm.name());
                    let _ = writeln!(js, "  \"setting\": \"{setting}\",");
                    let _ = writeln!(js, "  \"wall_s\": {:e},", t.wall_s);
                    let _ = writeln!(js, "  \"loadavg\": {load},");
                    for (k, v) in [
                        ("steps", w.steps),
                        ("tries", w.tries),
                        ("iterations", w.iterations),
                        ("zone_iterations", w.zone_iterations),
                        ("residuals", w.residuals),
                        ("jacobians", w.jacobians),
                        ("factorizations", w.factorizations),
                        ("solves", w.solves),
                        ("provider_zones", w.provider_zones),
                        ("burn_substeps", w.burn_substeps),
                        ("wasted_tries", r.wasted.tries),
                        ("wasted_iterations", r.wasted.iterations),
                        ("burn_fallbacks", r.stats.burn_fallbacks),
                        ("mix_fallbacks", r.stats.mix_fallbacks),
                        ("clips", r.stats.clips),
                        ("approximations", r.approximations as u64),
                    ] {
                        let _ = writeln!(js, "  \"{k}\": {v},");
                    }
                    let fz = r.history.last().map_or(0, |h| h.num_zones);
                    let _ = writeln!(js, "  \"final_zones\": {fz},");
                    if let Some(v) = obs {
                        for (j, name) in OBS.iter().enumerate() {
                            let _ =
                                writeln!(js, "  \"{name}\": {:.17e},", v[j]);
                        }
                    }
                    let _ = writeln!(js, "  \"frozen_mesh\": {}", o.frozen);
                    js.push_str("}\n");
                    std::fs::write(dir.join("run.json"), js)
                        .map_err(|e| e.to_string())?;
                    let mut hs = String::new();
                    for h in &r.history {
                        let _ = writeln!(
                            hs,
                            "{} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {} {:.6e} {:.17e} {:.17e}",
                            h.model_number,
                            h.star_age,
                            h.center_h1,
                            h.log_l,
                            h.log_teff,
                            h.mass_conv_core,
                            h.log_cntr_t,
                            h.num_zones,
                            h.log_dt,
                            h.center_he3,
                            h.he_core_mass
                        );
                    }
                    std::fs::write(dir.join("hist.txt"), hs)
                        .map_err(|e| e.to_string())?;
                    eprintln!(
                        "{} {setting}: {} steps, {} iters, {:.2} s, age_tams {:.6e}",
                        arm.name(),
                        w.steps,
                        w.iterations,
                        t.wall_s,
                        obs.map_or(f64::NAN, |v| v[4])
                    );
                    if std::env::var("PTIME_PROF").is_ok() {
                        spyres_next_toy::tstep::PROF.with(|p| {
                            let p = p.replace([0.0; 6]);
                            eprintln!(
                                "prof: pass1 {:.3} s, pass2 {:.3} s, estimate {:.3} s, newton pass1 {} pass2 {}, calls {}",
                                p[0], p[1], p[2], p[3], p[4], p[5]
                            );
                        });
                    }
                    RunEnd::finish(&rs, ExitStatus::Ok, Some(t.cost()), m)
                }
                (Err(e), _) => {
                    eprintln!("{} {setting}: failed: {e}", arm.name());
                    let _ =
                        std::fs::write(dir.join("error.txt"), e.to_string());
                    failures = 1;
                    RunEnd::finish(
                        &rs,
                        ExitStatus::Failed,
                        None,
                        BTreeMap::new(),
                    )
                }
                (Ok(_), None) => unreachable!(),
            };
            ledger.finish_run(&end).map_err(|e| e.to_string())?;
        }
    }
    Ok(failures)
}
