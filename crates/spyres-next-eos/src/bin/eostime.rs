#![allow(
    clippy::cast_precision_loss,
    clippy::redundant_closure_for_method_calls
)]
//! Registered timing: frozen adapter path (F) against the new provider (N),
//! alternated, one thread (#2225, REPORT.md section 3).
//!
//! Usage: `RAYON_NUM_THREADS=1 eostime <capture_dir> <every> <pairs>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_eos::EosConfig;
use spyres_next_engine::micro::{BatchKey, EosOut, Provider};
use spyres_next_eos::oracle::{batch, frozen_eos_out};
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use spyres_next_num::CostCounters;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let pairs: usize = a[3].parse().unwrap();
    let cfg = EosConfig::default();
    let eos = FastEos::new(chem_id.clone()).unwrap();
    // One batch per captured call, as the engine evaluates a model.
    let mut batches = Vec::new();
    let mut start = 0;
    for i in 1..=zones.len() {
        if i == zones.len()
            || zones[i].model != zones[i - 1].model
            || zones[i].k == 0
        {
            batches.push(batch(&zones[start..i]));
            start = i;
        }
    }
    let n: usize = batches.iter().map(|b| b.len()).sum();
    let run_f = || {
        let t0 = Instant::now();
        let mut s = 0.0;
        for b in &batches {
            s += frozen_eos_out(&chem_id, &cfg, b).ln_p.val[0];
        }
        std::hint::black_box(s);
        t0.elapsed().as_secs_f64() * 1e6 / n as f64
    };
    let mut out = EosOut::default();
    let mut run_n = || {
        let t0 = Instant::now();
        let mut s = 0.0;
        for b in &batches {
            eos.eval_batch(
                BatchKey::default(),
                b,
                &mut out,
                &mut (),
                &mut CostCounters::default(),
            )
            .unwrap();
            s += out.ln_p.val[0];
        }
        std::hint::black_box(s);
        t0.elapsed().as_secs_f64() * 1e6 / n as f64
    };
    run_f();
    run_n();
    let (mut f, mut nn, mut r) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..pairs {
        let tf = run_f();
        let tn = run_n();
        f.push(tf);
        nn.push(tn);
        r.push(tf / tn);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0], v[v.len() - 1])
    };
    let (fm, fl, fh) = med(&mut f);
    let (nm, nl, nh) = med(&mut nn);
    let (rm, rl, rh) = med(&mut r);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!(
        "zones {n} in {} batches; pairs {pairs}; loadavg {}",
        batches.len(),
        load.trim()
    );
    println!("F {fm:.3} us/zone [{fl:.3}, {fh:.3}]; N {nm:.3} [{nl:.3}, {nh:.3}]; F/N median {rm:.2} [{rl:.2}, {rh:.2}]");
}
