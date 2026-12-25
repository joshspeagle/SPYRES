#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::similar_names
)]
//! Accuracy check of the new EOS against fresh frozen evaluations at
//! bit-identical inputs, and of its partials against finite differences
//! (#2225, registered mark items 2 and 3).
//!
//! Usage: `eoscheck <capture_dir> <every> <fd_every>`
use std::path::PathBuf;

use spyres_eos::EosConfig;
use spyres_next_engine::micro::{
    BatchKey, EosOut, Field, Provider, ThermoBatch,
};
use spyres_next_eos::oracle::{batch, frozen_eos_out};
use spyres_next_eos::zones::load;
use spyres_next_eos::{FastEos, Route};
use spyres_next_num::CostCounters;

fn fields(o: &EosOut) -> [(&'static str, &Field); 9] {
    [
        ("ln_p", &o.ln_p),
        ("e", &o.e),
        ("s", &o.s),
        ("grad_ad", &o.grad_ad),
        ("cp", &o.cp),
        ("gamma1", &o.gamma1),
        ("chi_rho", &o.chi_rho),
        ("chi_t", &o.chi_t),
        ("delta", &o.delta),
    ]
}

fn new_out(eos: &FastEos, b: &ThermoBatch) -> EosOut {
    let mut o = EosOut::default();
    eos.eval_batch(
        BatchKey::default(),
        b,
        &mut o,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    o
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let fd_every: usize = a[3].parse().unwrap();
    let cfg = EosConfig::default();
    let compiled = std::env::var("SKYE_COMPILED").map_or(true, |v| v != "0");
    let eos = FastEos::new(chem_id.clone())
        .unwrap()
        .with_compiled_skye(compiled);
    println!("compiled Skye (idea 5): {compiled}");
    let b = batch(&zones);
    let n = b.len();
    let routes = eos.eval_zones(&b).unwrap();
    let cnt = |r: Route| routes.iter().filter(|z| z.route == r).count();
    println!(
        "zones {n}: routes table {}, skye {}, skye blend {}, frozen {}",
        cnt(Route::Table),
        cnt(Route::Skye),
        cnt(Route::SkyeBlend),
        cnt(Route::Frozen)
    );
    let f = frozen_eos_out(&chem_id, &cfg, &b);
    let nn = new_out(&eos, &b);
    println!("values and partials against frozen (allowance 1e-12|v| for values, 1e-12(|d|+|v|) for partials); worst err/allowance and failures:");
    // One-ulp sensitivity S of the frozen arm (registered exception, idea 5).
    let ulp = |x: f64, up: bool| {
        if up {
            f64::from_bits(x.to_bits() + 1)
        } else {
            f64::from_bits(x.to_bits() - 1)
        }
    };
    let shifted_ulp = |which: u8, up: bool| {
        let mut c = b.clone();
        for k in 0..n {
            if which == 0 {
                c.ln_t[k] = ulp(c.ln_t[k], up);
            } else {
                c.ln_rho[k] = ulp(c.ln_rho[k], up);
            }
        }
        frozen_eos_out(&chem_id, &cfg, &c)
    };
    let sens: Vec<_> = if compiled {
        [(0, true), (0, false), (1, true), (1, false)]
            .iter()
            .map(|&(w, u)| shifted_ulp(w, u))
            .collect()
    } else {
        Vec::new()
    };
    let mut all_ok = true;
    for (fi, ((name, ff), (_, nf))) in
        fields(&f).iter().zip(fields(&nn).iter()).enumerate()
    {
        let mut exc = 0usize;
        let mut worst = [0.0_f64; 3];
        let mut fails = [0usize; 3];
        let mut bits = 0usize;
        for k in 0..n {
            let v = ff.val[k].abs();
            let parts = [
                (ff.val[k], nf.val[k], 1e-12 * v),
                (
                    ff.d_ln_rho[k],
                    nf.d_ln_rho[k],
                    1e-12 * (ff.d_ln_rho[k].abs() + v),
                ),
                (ff.d_ln_t[k], nf.d_ln_t[k], 1e-12 * (ff.d_ln_t[k].abs() + v)),
            ];
            let mut same = true;
            let on_compiled = compiled
                && matches!(routes[k].route, Route::Skye | Route::SkyeBlend);
            for (j, (x, y, al)) in parts.iter().enumerate() {
                same &= x.to_bits() == y.to_bits();
                let r = if x == y { 0.0 } else { (x - y).abs() / al };
                if !(r <= 1.0) && on_compiled {
                    let s_k = sens
                        .iter()
                        .map(|o| {
                            let g = fields(o)[fi].1;
                            let z = [g.val[k], g.d_ln_rho[k], g.d_ln_t[k]][j];
                            (z - x).abs()
                        })
                        .fold(0.0_f64, f64::max);
                    if (x - y).abs() <= 2.0 * s_k {
                        exc += 1;
                        continue;
                    }
                }
                worst[j] = worst[j].max(r);
                if !(r <= 1.0) {
                    fails[j] += 1;
                }
            }
            bits += usize::from(same);
        }
        all_ok &= fails.iter().all(|&c| c == 0);
        let skye_bits = (0..n)
            .filter(|&k| {
                routes[k].route == Route::Skye
                    && ff.val[k].to_bits() == nf.val[k].to_bits()
                    && ff.d_ln_rho[k].to_bits() == nf.d_ln_rho[k].to_bits()
                    && ff.d_ln_t[k].to_bits() == nf.d_ln_t[k].to_bits()
            })
            .count();
        print!("  [skye-route bit-identical {skye_bits}]");
        println!("  {name:8} value {:.2e} ({}), d_lnrho {:.2e} ({}), d_lnT {:.2e} ({}); bit-identical zones {bits}; zone-parts passing by the 2S exception {exc}", worst[0], fails[0], worst[1], fails[1], worst[2], fails[2]);
    }
    println!(
        "mark item 2 (values within bound): {}",
        if all_ok { "PASS" } else { "FAIL" }
    );

    // Finite differences on a subsample.
    let idx: Vec<usize> = (0..n).step_by(fd_every).collect();
    let sub: Vec<_> = idx.iter().map(|&i| zones[i].clone()).collect();
    let bs = batch(&sub);
    let m = bs.len();
    let shifted = |dr: f64, dt: f64| {
        let mut c = bs.clone();
        for k in 0..m {
            c.ln_rho[k] += dr;
            c.ln_t[k] += dt;
        }
        c
    };
    let h = 1e-6;
    let mut worse = 0usize;
    let mut worst_excess = 0.0_f64;
    let mut stats = Vec::new();
    for (dir, (dr, dt)) in [("ln_rho", (h, 0.0)), ("ln_T", (0.0, h))] {
        let np = new_out(&eos, &shifted(dr, dt));
        let nm = new_out(&eos, &shifted(-dr, -dt));
        let fp = frozen_eos_out(&chem_id, &cfg, &shifted(dr, dt));
        let fm = frozen_eos_out(&chem_id, &cfg, &shifted(-dr, -dt));
        let np2 = new_out(&eos, &shifted(dr / 2.0, dt / 2.0));
        let nm2 = new_out(&eos, &shifted(-dr / 2.0, -dt / 2.0));
        let n0 = new_out(&eos, &bs);
        let f0 = frozen_eos_out(&chem_id, &cfg, &bs);
        for fi in 0..9 {
            let (name, n0f) = fields(&n0)[fi];
            let f0f = fields(&f0)[fi].1;
            let (npf, nmf, fpf, fmf) = (
                fields(&np)[fi].1,
                fields(&nm)[fi].1,
                fields(&fp)[fi].1,
                fields(&fm)[fi].1,
            );
            let (np2f, nm2f) = (fields(&np2)[fi].1, fields(&nm2)[fi].1);
            let mut en = Vec::new();
            let mut ef = Vec::new();
            let mut halving = Vec::new();
            for k in 0..m {
                let (dn, df) = if dir == "ln_rho" {
                    (n0f.d_ln_rho[k], f0f.d_ln_rho[k])
                } else {
                    (n0f.d_ln_t[k], f0f.d_ln_t[k])
                };
                let scale = dn.abs() + n0f.val[k].abs();
                let fdn = (npf.val[k] - nmf.val[k]) / (2.0 * h);
                let fdn2 = (np2f.val[k] - nm2f.val[k]) / h;
                let fdf = (fpf.val[k] - fmf.val[k]) / (2.0 * h);
                let e_n = (dn - fdn).abs() / scale;
                let e_f = (df - fdf).abs() / (df.abs() + f0f.val[k].abs());
                halving.push((dn - fdn2).abs() / scale);
                if e_n > e_f + 1e-8 {
                    worse += 1;
                    worst_excess = worst_excess.max(e_n - e_f);
                }
                en.push(e_n);
                ef.push(e_f);
            }
            let q = |v: &mut Vec<f64>, p: f64| {
                v.sort_by(f64::total_cmp);
                v[((v.len() - 1) as f64 * p) as usize]
            };
            stats.push(format!("  {dir:6} {name:8} new FD err median {:.1e} max {:.1e} (h/2 max {:.1e}); frozen median {:.1e} max {:.1e}",
                q(&mut en.clone(), 0.5), q(&mut en, 1.0), q(&mut halving, 1.0), q(&mut ef.clone(), 0.5), q(&mut ef, 1.0)));
        }
    }
    println!("finite differences on {m} zones (h = 1e-6 in ln, relative to |d|+|v|):");
    for s in stats {
        println!("{s}");
    }
    println!("mark item 3 (new FD error <= frozen FD error + 1e-8): {} ({worse} zone-fields worse; worst excess {worst_excess:.1e})", if worse == 0 { "PASS" } else { "FAIL" });
}
