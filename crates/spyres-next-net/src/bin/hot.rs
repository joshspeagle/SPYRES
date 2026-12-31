#![allow(
    clippy::cast_precision_loss,
    clippy::cloned_instead_of_copied,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::many_single_char_names
)]
//! Hot states (#2228): the frozen approx21 evaluation, its screening stage,
//! and the compiled screening plan in its place.
//!
//! Usage: `hot <capture_dir> <net> <every> <log10_t_min> <passes>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_net::{
    eval_net_with_work, screen_net, with_thread_local_work, NetGeneralInfo,
    Quad, NUM_RVS,
};
use spyres_next_net::math::{NetMath, PolyFast};
use spyres_next_net::screen_plan::ScreenPlan;
use spyres_next_net::states::load;
use spyres_next_num::Exact;
use spyres_rates::ScreeningMode;

struct In {
    y: Vec<f64>,
    raw: Vec<f64>,
    raw_t: Vec<f64>,
    raw_r: Vec<f64>,
    t: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    frozen_rs: Vec<f64>,
    frozen_rs_t: Vec<f64>,
    frozen_rs_r: Vec<f64>,
}

fn med(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    w.sort_by(f64::total_cmp);
    w[w.len() / 2]
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    let g = NetGeneralInfo::from_name(&a[2]).expect("net");
    let every: usize = a[3].parse().unwrap();
    let lt_min: f64 = a[4].parse().unwrap();
    let passes: usize = a[5].parse().unwrap();
    let zones = load(&dir, &g, every, lt_min * spyres_const::LN10);
    let rf = vec![1.0; g.num_reactions];
    let m = g.num_reactions;
    let plan_e = ScreenPlan::compile::<Exact>(&g).expect("plan");
    let plan_p = ScreenPlan::compile::<PolyFast>(&g).expect("plan");
    eprintln!(
        "zones={} reactions={} screened={} unique_pairs={} approx21={}",
        zones.len(),
        m,
        plan_e.n_screened,
        plan_e.pairs().len(),
        g.doing_approx21
    );

    // Inputs of the screening stage, taken from a frozen evaluation per zone.
    let frozen_eval = |z: &spyres_next_net::states::Zone| -> f64 {
        with_thread_local_work(&g, |w| {
            let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
            eval_net_with_work(
                &g,
                w,
                &mut dydt[..g.num_isos],
                false,
                &z.x,
                z.t,
                z.log_t,
                z.rho,
                z.log_rho,
                z.abar,
                z.zbar,
                z.z2bar,
                z.ye,
                0.0,
                0.0,
                0.0,
                &rf,
                1.0,
                ScreeningMode::Chugunov,
                g.use_3a_fl87,
                false,
            )
            .expect("frozen")
            .0
        })
    };
    let ins: Vec<In> = zones
        .iter()
        .map(|z| {
            frozen_eval(z);
            with_thread_local_work(&g, |w| {
                let (mut t, mut log_t) = (z.t, z.log_t);
                if log_t < spyres_net::RATTAB_TLO {
                    log_t = spyres_net::RATTAB_TLO;
                    t = spyres_net::RATTAB_TEMP_LO;
                }
                let mut i = In {
                    y: w.y.clone(),
                    raw: w.rate_raw[..m].to_vec(),
                    raw_t: w.rate_raw_dt[..m].to_vec(),
                    raw_r: w.rate_raw_drho[..m].to_vec(),
                    t,
                    log_t,
                    rho: z.rho,
                    log_rho: z.log_rho,
                    abar: z.abar,
                    zbar: z.zbar,
                    z2bar: z.z2bar,
                    frozen_rs: vec![0.0; m],
                    frozen_rs_t: vec![0.0; m],
                    frozen_rs_r: vec![0.0; m],
                };
                screen_net(
                    &g,
                    &i.y,
                    i.t,
                    i.rho,
                    i.log_t,
                    i.log_rho,
                    &i.raw,
                    &i.raw_t,
                    &i.raw_r,
                    &mut i.frozen_rs,
                    &mut i.frozen_rs_t,
                    &mut i.frozen_rs_r,
                    ScreeningMode::Chugunov,
                    i.zbar,
                    i.abar,
                    i.z2bar,
                )
                .expect("screen_net");
                // The stage reproduces the frozen evaluation's own screened rates.
                for k in 0..m {
                    assert!(
                        i.frozen_rs[k] == w.rate_screened[k]
                            || g.doing_approx21,
                        "stage mismatch"
                    );
                }
                i
            })
        })
        .collect();

    // Accuracy of the plan against frozen screen_net.
    for (label, exact) in [("new-exact", true), ("new-poly", false)] {
        let mut b = plan_e.buf();
        let (mut e0, mut e1, mut e2) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in &ins {
            if exact {
                plan_e
                    .apply::<Exact>(
                        &mut b,
                        (&i.raw, &i.raw_t, &i.raw_r),
                        &i.y,
                        i.t,
                        i.log_t,
                        i.rho,
                        i.abar,
                        i.zbar,
                    )
                    .unwrap();
            } else {
                plan_p
                    .apply::<PolyFast>(
                        &mut b,
                        (&i.raw, &i.raw_t, &i.raw_r),
                        &i.y,
                        i.t,
                        i.log_t,
                        i.rho,
                        i.abar,
                        i.zbar,
                    )
                    .unwrap();
            }
            for k in 0..m {
                let r = |x: f64, y: f64, s: f64| {
                    if x == y {
                        0.0
                    } else {
                        (x - y).abs() / s
                    }
                };
                if i.frozen_rs[k].abs() > 1e-250 {
                    e0 = e0.max(r(
                        b.rs[k],
                        i.frozen_rs[k],
                        i.frozen_rs[k].abs(),
                    ));
                    // partials relative to the rate's own scale per ln T, ln rho
                    e1 = e1.max(r(
                        b.rs_t[k],
                        i.frozen_rs_t[k],
                        i.frozen_rs[k].abs() / i.t,
                    ));
                    e2 = e2.max(r(
                        b.rs_r[k],
                        i.frozen_rs_r[k],
                        i.frozen_rs[k].abs() / i.rho,
                    ));
                }
            }
        }
        println!("[{label}] screened rate max rel err {e0:.2e}; d/dlnT {e1:.2e}; d/dlnrho {e2:.2e} (relative to the rate)");
    }

    // Timing: frozen whole evaluation; frozen screen stage; plan stages.
    let reps = 4;
    let mut tf_total = Vec::new();
    let mut tf_screen = Vec::new();
    let mut te = Vec::new();
    let mut tp = Vec::new();
    let (mut s1, mut s2, mut s3) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let mut be = plan_e.buf();
    let mut bp = plan_p.buf();
    let mut sink = 0.0;
    for pass in 0..passes {
        for k in 0..4 {
            match (k + pass) % 4 {
                0 => {
                    let t0 = Instant::now();
                    for z in &zones {
                        sink += frozen_eval(z);
                    }
                    tf_total.push(
                        t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64,
                    );
                }
                1 => {
                    let t0 = Instant::now();
                    for i in &ins {
                        for _ in 0..reps {
                            screen_net(
                                &g,
                                &i.y,
                                i.t,
                                i.rho,
                                i.log_t,
                                i.log_rho,
                                &i.raw,
                                &i.raw_t,
                                &i.raw_r,
                                &mut s1,
                                &mut s2,
                                &mut s3,
                                ScreeningMode::Chugunov,
                                i.zbar,
                                i.abar,
                                i.z2bar,
                            )
                            .unwrap();
                            sink += s1[0];
                        }
                    }
                    tf_screen.push(
                        t0.elapsed().as_secs_f64() * 1e6
                            / (zones.len() * reps) as f64,
                    );
                }
                2 => {
                    let t0 = Instant::now();
                    for i in &ins {
                        for _ in 0..reps {
                            plan_e
                                .apply::<Exact>(
                                    &mut be,
                                    (&i.raw, &i.raw_t, &i.raw_r),
                                    &i.y,
                                    i.t,
                                    i.log_t,
                                    i.rho,
                                    i.abar,
                                    i.zbar,
                                )
                                .unwrap();
                            sink += be.rs[0];
                        }
                    }
                    te.push(
                        t0.elapsed().as_secs_f64() * 1e6
                            / (zones.len() * reps) as f64,
                    );
                }
                _ => {
                    let t0 = Instant::now();
                    for i in &ins {
                        for _ in 0..reps {
                            plan_p
                                .apply::<PolyFast>(
                                    &mut bp,
                                    (&i.raw, &i.raw_t, &i.raw_r),
                                    &i.y,
                                    i.t,
                                    i.log_t,
                                    i.rho,
                                    i.abar,
                                    i.zbar,
                                )
                                .unwrap();
                            sink += bp.rs[0];
                        }
                    }
                    tp.push(
                        t0.elapsed().as_secs_f64() * 1e6
                            / (zones.len() * reps) as f64,
                    );
                }
            }
        }
    }
    std::hint::black_box(sink);
    let ft = med(&tf_total);
    let fs = med(&tf_screen);
    println!(
        "frozen whole eval   us/zone median {ft:.3} (min {:.3} max {:.3})",
        tf_total.iter().cloned().fold(f64::MAX, f64::min),
        tf_total.iter().cloned().fold(0.0, f64::max)
    );
    println!(
        "frozen screen stage us/zone median {fs:.3}  share of whole {:.1}%",
        100.0 * fs / ft
    );
    for (label, tv) in [("new-exact", &te), ("new-poly", &tp)] {
        let ns = med(tv);
        // composed per pass: total - frozen screen + new screen
        let sp: Vec<f64> = (0..passes)
            .map(|p| tf_total[p] / (tf_total[p] - tf_screen[p] + tv[p]))
            .collect();
        let ssp: Vec<f64> = (0..passes).map(|p| tf_screen[p] / tv[p]).collect();
        let mut s = sp.clone();
        s.sort_by(f64::total_cmp);
        println!("{label} screen stage us/zone median {ns:.3}; stage speedup median {:.2}; composed whole speedup median {:.2} (min {:.2} max {:.2})", med(&ssp), med(&sp), s[0], s[s.len() - 1]);
        let arm = if label == "new-exact" {
            "composed-a21"
        } else {
            "composed-a21"
        };
        if label == "new-poly" {
            println!("METRICS {arm} {{\"us_per_zone_median\":{:e},\"speedup_median\":{:e},\"speedup_min\":{:e},\"speedup_max\":{:e}}}", ft - fs + ns, med(&sp), s[0], s[s.len() - 1]);
        }
    }
    println!("METRICS frozen-a21 {{\"us_per_zone_median\":{ft:e}}}");
    let _ = <PolyFast as NetMath>::cbrt(8.0);
}
