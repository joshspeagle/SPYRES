#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::semicolon_if_nothing_returned,
    clippy::too_many_lines
)]
//! Registered timing: frozen `kap_get` per zone (F) against the new provider
//! (N), alternated (#2225, REPORT.md section 8). Each captured call is one
//! batch; with more than one thread both arms run in rayon chunks of 64.
//!
//! Usage: `RAYON_NUM_THREADS=<t> kaptime <capture dir> <every> <zbase> <pairs> [a09] [empty]`
use rayon::prelude::*;
use spyres_kap::{kap_get, KapConfig};
use spyres_next_eos::fast::opacity_inputs;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 64;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let zbase: f64 = a[3].parse().unwrap();
    let pairs: usize = a[4].parse().unwrap();
    let threads = rayon::current_num_threads();
    let mut cfg = KapConfig {
        zbase,
        ..KapConfig::default()
    };
    if a.get(5).map(String::as_str) == Some("a09") {
        cfg.kap_option = spyres_kap::KapOption::A09;
        cfg.kap_co_option = spyres_kap::KapCoOption::A09Co;
        cfg.kap_low_t_option = spyres_kap::KapLowTOption::LowTFa05A09p;
    }
    let eos = FastEos::new(chem_id.clone()).unwrap();
    let fk = FastKap::new(&cfg, &chem_id).unwrap();
    let ln10 = spyres_const::LN10;
    let inp: Vec<(Vec<f64>, Thermo)> = zones
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
            let (fe, eta) = opacity_inputs(&r);
            (
                z.x.clone(),
                Thermo {
                    log_rho: z.ln_rho / ln10,
                    log_t: z.ln_t / ln10,
                    lnfree_e: fe,
                    eta,
                },
            )
        })
        .collect();
    let mut batches = Vec::new();
    let mut start = 0;
    for i in 1..=zones.len() {
        if i == zones.len()
            || zones[i].model != zones[i - 1].model
            || zones[i].k == 0
        {
            batches.push(start..i);
            start = i;
        }
    }
    let n = inp.len();
    let mut out = vec![[0.0f64; 3]; n];
    let f_zone = |(x, t): &(Vec<f64>, Thermo), o: &mut [f64; 3]| {
        let r = kap_get(
            &cfg,
            &chem_id,
            x,
            t.log_rho,
            t.log_t,
            t.lnfree_e[0],
            t.lnfree_e[1],
            t.lnfree_e[2],
            t.eta[0],
            t.eta[1],
            t.eta[2],
        )
        .unwrap();
        *o = [r.kap, r.kap * r.dlnkap_dln_rho, r.kap * r.dlnkap_dln_t];
    };
    let n_zone = |(x, t): &(Vec<f64>, Thermo), o: &mut [f64; 3]| {
        let [k, dr, dt] = fk.eval_kap(x, t, &mut Routes::default()).unwrap();
        *o = [k, k * dr, k * dt];
    };
    let run = |which: u8, out: &mut Vec<[f64; 3]>| {
        let t0 = Instant::now();
        for b in &batches {
            let (i, o) = (&inp[b.clone()], &mut out[b.clone()]);
            if threads == 1 {
                for (z, oz) in i.iter().zip(o.iter_mut()) {
                    if which == 0 {
                        f_zone(z, oz)
                    } else {
                        n_zone(z, oz)
                    }
                }
            } else {
                i.par_chunks(CHUNK).zip(o.par_chunks_mut(CHUNK)).for_each(
                    |(ic, oc)| {
                        for (z, oz) in ic.iter().zip(oc.iter_mut()) {
                            if which == 0 {
                                f_zone(z, oz)
                            } else {
                                n_zone(z, oz)
                            }
                        }
                    },
                );
            }
        }
        std::hint::black_box(&out);
        t0.elapsed().as_secs_f64() * 1e6 / n as f64
    };
    if a.iter().any(|s| s == "empty") {
        // Wake-up cost: an empty region over the same batches and chunks.
        let mut v = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            for b in &batches {
                let o = &mut out[b.clone()];
                o.par_chunks_mut(CHUNK).for_each(|oc| {
                    std::hint::black_box(oc.len());
                });
            }
            v.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
        v.sort_by(f64::total_cmp);
        println!("{} threads {threads}: empty region over the same {} batches and chunks: median {:.3} us/zone (min {:.3}, max {:.3})", a[1], batches.len(), v[4], v[0], v[8]);
        return;
    }
    run(0, &mut out);
    run(1, &mut out);
    let mut r = Vec::new();
    for p in 0..pairs {
        let (f, g) = if p % 2 == 0 {
            let f = run(0, &mut out);
            (f, run(1, &mut out))
        } else {
            let g = run(1, &mut out);
            (run(0, &mut out), g)
        };
        println!("pair {p}: F {f:.3} N {g:.3} us/zone  ratio {:.3}", f / g);
        r.push((f, g, f / g));
    }
    let mut ratios: Vec<f64> = r.iter().map(|x| x.2).collect();
    ratios.sort_by(f64::total_cmp);
    let mut fs: Vec<f64> = r.iter().map(|x| x.0).collect();
    fs.sort_by(f64::total_cmp);
    let mut ns: Vec<f64> = r.iter().map(|x| x.1).collect();
    ns.sort_by(f64::total_cmp);
    let m = pairs / 2;
    println!(
        "{} threads {threads}, {n} zones, {} batches: median F {:.3} N {:.3} us/zone; ratio median {:.2} (min {:.2}, max {:.2})",
        a[1], batches.len(), fs[m], ns[m], ratios[m], ratios[0], ratios[pairs - 1]
    );
}
