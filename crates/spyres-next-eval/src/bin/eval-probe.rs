// A throwaway probe driver: one long main loop with short local names.
#![allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Toy probes of `#2225`: evaluations per zone-step and answers for each
//! arm, from one relaxed starting model to central hydrogen 1e-4.
//!
//! ```text
//! eval-probe MASS [ARM...]     arms: base pred tfirst pred-tfirst
//! ```

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{ExitStatus, Ledger, RunEnd, RunStart};
use std::time::Instant;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::time::Integrator;
use spyres_next_engine::transport::Transport;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_eval::{
    components, settings_with_cache, Eager, OneMode, Order, Predicting, Probes,
    Settled,
};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_toy::mixing::ConvectiveMixing;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::run::{HistoryRow, XC_TAMS};
use spyres_next_toy::time::BeVarcontrol;
use spyres_next_toy::ToyConfig;

struct Out {
    rows: Vec<HistoryRow>,
    work: CostCounters,
    zone_steps: u64,
    eos_zones: u64,
    eos_calls: u64,
    settle: Vec<Settled>,
    wall: f64,
    error: Option<String>,
    /// Reused-zone checks: zones checked, largest bound, and the largest
    /// error over bound of ln P (absolute), e and kappa (relative).
    reuse: (u64, f64, [f64; 3]),
}

/// Compares the microphysics the engine holds for `s` with a fresh
/// evaluation, in zones it kept with a bound; updates `acc`.
fn check_reuse(
    s: &spyres_next_engine::state::State,
    d: &spyres_next_engine::state::Derived,
    acc: &mut (u64, f64, [f64; 3]),
) {
    use spyres_next_engine::micro::{BatchKey, Provider};
    use spyres_next_engine::micro::{EosOut, KapOut};
    let b = spyres_next_toy::physics::thermo_batch(s);
    let mut w = CostCounters::default();
    let key = BatchKey::new(s.model_number, 0);
    let (mut eos, mut kap) = (EosOut::default(), KapOut::default());
    if Provider::<Exact>::eval_batch(
        &spyres_next_toy::eos::ToyEos,
        key,
        &b,
        &mut eos,
        &mut (),
        &mut w,
    )
    .is_err()
        || Provider::<Exact>::eval_batch(
            &spyres_next_toy::opacity::ToyOpacity,
            key,
            &b,
            &mut kap,
            &mut (),
            &mut w,
        )
        .is_err()
    {
        return;
    }
    for (k, bound) in d.extrapolated.iter().enumerate() {
        if *bound <= 0.0 || d.versions.0.get(k).copied().unwrap_or(0) == 0 {
            continue;
        }
        acc.0 += 1;
        acc.1 = acc.1.max(*bound);
        let errs = [
            (d.eos.ln_p.val[k] - eos.ln_p.val[k]).abs(),
            ((d.eos.e.val[k] - eos.e.val[k]) / eos.e.val[k]).abs(),
            ((d.kap.kap.val[k] - kap.kap.val[k]) / kap.kap.val[k]).abs(),
        ];
        // A rounding floor of 8 ulp of ln P on the bound (ln P is held
        // absolute, at |ln P| ~ 40 one ulp is 7e-15).
        let floor = 8.0 * f64::EPSILON * eos.ln_p.val[k].abs();
        for (i, (a, e)) in acc.2.iter_mut().zip(errs).enumerate() {
            let b = if i == 0 { bound + floor } else { *bound };
            *a = a.max(e / b);
        }
    }
}

fn run<I: Integrator, T: Transport<Exact>>(
    cfg: &ToyConfig,
    start: &spyres_next_engine::state::State,
    integrator: I,
    transport: T,
    order: Order,
    cache: f64,
    probes: Probes,
) -> Out {
    let t0 = Instant::now();
    let mut rows = Vec::new();
    let mut zone_steps = 0;
    let mut work = CostCounters::default();
    let mut reuse = (0_u64, 0.0_f64, [0.0_f64; 3]);
    let error = (|| -> Result<(), String> {
        let mut e = Engine::new(
            components::<Exact, I, T>(
                cfg, integrator, transport, order, &probes,
            ),
            NoExtras,
            start.clone(),
            settings_with_cache(cfg, cache).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        // The start-up evaluation is not a step's.
        probes.eos_zones.store(0, Ordering::Relaxed);
        probes.eos_calls.store(0, Ordering::Relaxed);
        loop {
            let dt = match e.step().map_err(|e| e.to_string())? {
                StepOutcome::Accepted { dt, .. } => dt,
                StepOutcome::Terminated { reason } => return Err(reason),
            };
            let s = e.state();
            if s.model_number % 5 == 0 {
                check_reuse(s, e.derived(), &mut reuse);
            }
            zone_steps += s.n_zones() as u64;
            work = *e.work();
            let row = HistoryRow::of::<Exact>(s, dt, cfg.conv)
                .map_err(|e| e.to_string())?;
            rows.push(row);
            if row.center_h1 <= XC_TAMS {
                return Ok(());
            }
            if s.model_number >= cfg.max_steps {
                return Err("step limit".into());
            }
        }
    })()
    .err();
    Out {
        rows,
        work,
        zone_steps,
        eos_zones: probes.eos_zones.load(Ordering::Relaxed),
        eos_calls: probes.eos_calls.load(Ordering::Relaxed),
        settle: probes
            .settle
            .lock()
            .map_or_else(|_| Vec::new(), |v| v.clone()),
        wall: t0.elapsed().as_secs_f64(),
        error,
        reuse,
    }
}

fn at_xc(rows: &[HistoryRow], xc: f64, f: impl Fn(&HistoryRow) -> f64) -> f64 {
    rows.windows(2)
        .find_map(|w| {
            let (a, b) = (w[0].center_h1, w[1].center_h1);
            (a >= xc && b <= xc && a > b).then(|| {
                let t = (a - xc) / (a - b);
                f(&w[0]) + t * (f(&w[1]) - f(&w[0]))
            })
        })
        .unwrap_or(f64::NAN)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mass: f64 = args.first().and_then(|m| m.parse().ok()).unwrap_or(1.3);
    let arms: Vec<String> = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        ["base", "pred", "tfirst", "pred-tfirst"]
            .map(String::from)
            .to_vec()
    };
    let cfg = ToyConfig::baseline(mass);
    let start = zams_model::<Exact>(&cfg).expect("start model").state;
    let mut base: Option<Vec<HistoryRow>> = None;
    for arm in &arms {
        // Ledger rows when EVAL_LEDGER and EVAL_HASH are set.
        let started =
            match (std::env::var("EVAL_LEDGER"), std::env::var("EVAL_HASH")) {
                (Ok(path), Ok(hash)) => {
                    let ledger = Ledger::new(path);
                    let load = std::fs::read_to_string("/proc/loadavg")
                        .unwrap_or_default();
                    let recipe = Value::Object(
                        [
                            ("mass_msun".to_owned(), Value::Float(mass)),
                            ("loadavg".to_owned(), Value::from(load.trim())),
                        ]
                        .into_iter()
                        .collect(),
                    );
                    let st = RunStart::begin(
                        &std::env::var("EVAL_EXP")
                            .unwrap_or_else(|_| "p-eval-2225-v1".to_owned()),
                        &hash,
                        arm,
                        recipe,
                    );
                    ledger.start_run(&st).ok().map(|()| (ledger, st))
                }
                _ => None,
            };
        let order = if arm.contains("tfirst") {
            Order::transport_first()
        } else {
            Order::burn_first()
        };
        // `<name>-cache<target>[-newton<target>]`.
        // Values contain '-' (1e-5), so a value runs to the next "-<tag>".
        let tag = |t: &str| -> Option<f64> {
            let rest = arm.split(t).nth(1)?;
            rest.split("-newton")
                .next()?
                .split("-cache")
                .next()?
                .split("-dt")
                .next()?
                .split("-one")
                .next()?
                .parse()
                .ok()
        };
        let cache = tag("cache").unwrap_or(0.0);
        let mut cfg = cfg.clone();
        if let Some(n) = tag("newton") {
            cfg.newton_target = n;
        }
        if let Some(c) = tag("-dt") {
            cfg.dt_coeff = c;
        }
        let mix = ConvectiveMixing::new(cfg.conv);
        let probes = Probes {
            one_mode: if arm.contains("-one-shadow") {
                OneMode::Shadow
            } else if arm.contains("-one") {
                OneMode::Act
            } else {
                OneMode::Off
            },
            ..Probes::default()
        };
        let pred = Predicting(Arc::clone(&probes.one));
        let stats = Arc::clone(&probes.one_stats);
        let o = match (
            arm.starts_with("pred"),
            arm.starts_with("full") || arm.starts_with("base"),
        ) {
            (_, true) => run(
                &cfg,
                &start,
                BeVarcontrol,
                Eager(mix),
                order,
                cache,
                probes,
            ),
            (true, false) => run(&cfg, &start, pred, mix, order, cache, probes),
            (false, false) => {
                run(&cfg, &start, BeVarcontrol, mix, order, cache, probes)
            }
        };
        let w = &o.work;
        let zs = o.zone_steps.max(1) as f64;
        let other = w.provider_zones as f64 - 3.0 * o.eos_zones as f64;
        // Settled zones after iteration 1 of solves that took a second
        // iteration, and after the last iteration of every solve.
        let mut it1 = [0.0_f64; 2];
        let mut n1 = 0.0;
        let mut last = [0.0_f64; 2];
        let mut nl = 0.0;
        for (i, s) in o.settle.iter().enumerate() {
            let next_is_new =
                o.settle.get(i + 1).is_none_or(|n| n.iteration == 1);
            let z = s.zones as f64;
            if s.iteration == 1 && !next_is_new {
                it1[0] += s.below[0] as f64 / z;
                it1[1] += s.below[1] as f64 / z;
                n1 += 1.0;
            }
            if next_is_new {
                last[0] += s.below[0] as f64 / z;
                last[1] += s.below[1] as f64 / z;
                nl += 1.0;
            }
        }
        println!(
            "{mass} {arm:<12} steps {:>5} tries {:>5} iters/try {:.3} | per zone-step: EOS {:.3} (calls/step {:.2}), other providers {:.3}, burn substeps {:.3} | settled after it 1 (<0.1tol, <tol): {:.3} {:.3}; after last: {:.3} {:.3} | wall {:.2} s{}",
            w.steps,
            w.tries,
            w.iterations as f64 / w.tries.max(1) as f64,
            o.eos_zones as f64 / zs,
            o.eos_calls as f64 / w.steps.max(1) as f64,
            other / zs,
            w.burn_substeps as f64 / zs,
            it1[0] / n1,
            it1[1] / n1,
            last[0] / nl,
            last[1] / nl,
            o.wall,
            o.error.as_ref().map_or(String::new(), |e| format!(" FAILED: {e}"))
        );
        println!(
            "    core: Mcc(Xc=0.6,0.4,0.2) {:.4} {:.4} {:.4} Msun; Xc=0.4 log Tc {:.5} He3c {:.4e}",
            at_xc(&o.rows, 0.6, |r| r.mass_conv_core),
            at_xc(&o.rows, 0.4, |r| r.mass_conv_core),
            at_xc(&o.rows, 0.2, |r| r.mass_conv_core),
            at_xc(&o.rows, 0.4, |r| r.log_cntr_t),
            at_xc(&o.rows, 0.4, |r| r.center_he3),
        );
        println!(
            "    observables: logL(Xc=0.2) {:.12} logTeff(Xc=0.2) {:.12} age(Xc=0.2) {:.12e} end age {:.12e}",
            at_xc(&o.rows, 0.2, |r| r.log_l),
            at_xc(&o.rows, 0.2, |r| r.log_teff),
            at_xc(&o.rows, 0.2, |r| r.star_age),
            o.rows.last().map_or(f64::NAN, |r| r.star_age)
        );
        if let Ok(st) = stats.lock() {
            if !st.is_empty() {
                let n = st.len();
                let mut ratio: Vec<f64> = st
                    .iter()
                    .filter(|(_, c)| c.is_finite())
                    .map(|(e, c)| c / e)
                    .collect();
                ratio.sort_by(f64::total_cmp);
                let q = |f: f64| {
                    ratio
                        .get(((ratio.len() as f64 - 1.0) * f) as usize)
                        .copied()
                        .unwrap_or(f64::NAN)
                };
                let tol = cfg.dt_coeff * cfg.newton_target;
                let over = st.iter().filter(|(_, c)| *c > 0.1 * tol).count();
                let over_tol = st.iter().filter(|(_, c)| *c > tol).count();
                println!(
                    "    one-iteration accepts {n} of {} tries; true/estimated remaining p50 {:.2} p90 {:.2} max {:.2}; true > 0.1 tol: {over}, > tol: {over_tol}",
                    o.work.tries, q(0.5), q(0.9), q(1.0)
                );
            }
        }
        if o.reuse.0 > 0 {
            println!(
                "    reused zones checked {}: largest bound {:.2e}; largest error/bound: ln P {:.2}, e {:.2}, kappa {:.2}",
                o.reuse.0, o.reuse.1, o.reuse.2[0], o.reuse.2[1], o.reuse.2[2]
            );
        }
        let mut m = BTreeMap::new();
        let fv = |x: f64| {
            if x.is_finite() {
                Value::Float(x)
            } else {
                Value::Null
            }
        };
        let iv = |x: u64| Value::Int(i64::try_from(x).unwrap_or(i64::MAX));
        m.insert("eos_per_zone_step".to_owned(), fv(o.eos_zones as f64 / zs));
        m.insert("steps".to_owned(), iv(w.steps));
        m.insert("tries".to_owned(), iv(w.tries));
        m.insert(
            "iters_per_try".to_owned(),
            fv(w.iterations as f64 / w.tries.max(1) as f64),
        );
        m.insert("wall_s".to_owned(), fv(o.wall));
        match &base {
            None => base = Some(o.rows.clone()),
            Some(b) => {
                let xcs = [0.6, 0.4, 0.2, 0.05, 0.01];
                let d = |f: &dyn Fn(&HistoryRow) -> f64, rel: bool| {
                    xcs.iter().fold(0.0_f64, |m, &x| {
                        let (p, q) = (at_xc(&o.rows, x, f), at_xc(b, x, f));
                        m.max(if rel {
                            (p - q).abs() / q
                        } else {
                            (p - q).abs()
                        })
                    })
                };
                let end = |r: &[HistoryRow]| {
                    r.last().map_or(f64::NAN, |r| r.star_age)
                };
                println!(
                    "    vs base at matched Xc: |dlogL| {:.2e} |dlogTeff| {:.2e} |dage|/age {:.2e}; end age {:.3e}",
                    d(&|r| r.log_l, false),
                    d(&|r| r.log_teff, false),
                    d(&|r| r.star_age, true),
                    (end(&o.rows) - end(b)).abs() / end(b)
                );
                m.insert("d_log_l".to_owned(), fv(d(&|r| r.log_l, false)));
                m.insert(
                    "d_log_teff".to_owned(),
                    fv(d(&|r| r.log_teff, false)),
                );
                m.insert("d_age_rel".to_owned(), fv(d(&|r| r.star_age, true)));
            }
        }
        if let Some((ledger, st)) = &started {
            let status = if o.error.is_some() {
                ExitStatus::Failed
            } else {
                ExitStatus::Ok
            };
            if let Err(e) =
                ledger.finish_run(&RunEnd::finish(st, status, None, m))
            {
                eprintln!("ledger: {e}");
            }
        }
    }
}
