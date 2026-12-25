#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::semicolon_if_nothing_returned,
    clippy::too_many_lines
)]
//! Where the frozen opacity spends its time, per zone (#2225, probe).
//! Usage: `kapprof <capture dir> <every> [zbase] [a09]`
use spyres_chem::composition::get_composition_info;
use spyres_chem::NuclideCatalog;
use spyres_kap::blend::{
    get_kap_high_t_results, get_kap_low_t_results, get_kap_results_blend_t,
};
use spyres_kap::{kap_get, kap_get_elect_cond_opacity, KapConfig};
use spyres_next_eos::fast::opacity_inputs;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use std::path::PathBuf;
use std::time::Instant;

fn time(n: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    let mut v = Vec::new();
    let mut s = 0.0;
    for _ in 0..7 {
        let t0 = Instant::now();
        for i in 0..n {
            s += f(i);
        }
        v.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    std::hint::black_box(s);
    v.sort_by(f64::total_cmp);
    v[3]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let zbase: f64 = a.get(3).map_or(0.02, |s| s.parse().unwrap());
    let mut cfg = KapConfig {
        zbase,
        ..KapConfig::default()
    };
    if a.get(4).map(String::as_str) == Some("a09") {
        // The 12M case's controls (inlist_common, inlist_mass_Z_wind_rotation).
        cfg.kap_option = spyres_kap::KapOption::A09;
        cfg.kap_co_option = spyres_kap::KapCoOption::A09Co;
        cfg.kap_low_t_option = spyres_kap::KapLowTOption::LowTFa05A09p;
    }
    let eos = FastEos::new(chem_id.clone()).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let ln10 = spyres_const::LN10;
    struct Z {
        lr: f64,
        lt: f64,
        fe: [f64; 3],
        eta: [f64; 3],
        x: Vec<f64>,
        xh: f64,
        xz: f64,
        zbar: f64,
        xc: f64,
        xn: f64,
        xo: f64,
        xne: f64,
        aux: f64,
    }
    let zs: Vec<Z> = zones
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
            let (fe, eta) = opacity_inputs(&r);
            let c = get_composition_info(cat, &chem_id, &z.x, true).unwrap();
            let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
            for (&cid, &xi) in chem_id.iter().zip(&z.x) {
                match cat.get_by_id(cid).unwrap().z {
                    6 => xc += xi,
                    7 => xn += xi,
                    8 => xo += xi,
                    10 => xne += xi,
                    _ => {}
                }
            }
            Z {
                lr: z.ln_rho / ln10,
                lt: z.ln_t / ln10,
                fe,
                eta,
                x: z.x.clone(),
                xh: c.xh,
                xz: c.xz,
                zbar: c.zbar,
                xc,
                xn,
                xo,
                xne,
                aux: z.aux_opacity,
            }
        })
        .collect();
    // Keep the zones the frozen opacity accepts with these controls.
    let all = zs.len();
    let zs: Vec<Z> = zs
        .into_iter()
        .filter(|z| {
            kap_get(
                &cfg, &chem_id, &z.x, z.lr, z.lt, z.fe[0], z.fe[1], z.fe[2],
                z.eta[0], z.eta[1], z.eta[2],
            )
            .is_ok()
        })
        .collect();
    let n = zs.len();
    if n < all {
        println!("{} of {all} zones rejected by the frozen opacity with these controls", all - n);
    }
    let whole = time(n, |i| {
        let z = &zs[i];
        kap_get(
            &cfg, &chem_id, &z.x, z.lr, z.lt, z.fe[0], z.fe[1], z.fe[2],
            z.eta[0], z.eta[1], z.eta[2],
        )
        .unwrap()
        .kap
    });
    let comp = time(n, |i| {
        get_composition_info(cat, &chem_id, &zs[i].x, true)
            .unwrap()
            .xh
    });
    let rad = time(n, |i| {
        let z = &zs[i];
        get_kap_results_blend_t(
            &cfg, z.xh, z.xz, z.xc, z.xn, z.xo, z.xne, z.lr, z.lt,
        )
        .map_or(0.0, |r| r.3)
    });
    let cond = time(n, |i| {
        let z = &zs[i];
        kap_get_elect_cond_opacity(&cfg, z.zbar, z.lr, z.lt)
            .unwrap()
            .0
    });
    let pot = time(n, |i| {
        let z = &zs[i];
        spyres_kap::conduction::do_electron_conduction_potekhin(
            z.zbar, z.lr, z.lt,
        )
        .unwrap()
        .0
    });
    let bounds = time(n, |_| {
        let t = spyres_kap::loader::kap_tables().unwrap();
        t.compton_blend_bounds(&cfg).unwrap().0
            + t.temp_blend_bounds(&cfg).unwrap().0
    });
    let tabs = spyres_kap::loader::kap_tables().unwrap();
    let set = tabs
        .fixed_sets
        .iter()
        .find(|s| s.prefix == cfg.kap_option.prefix())
        .unwrap();
    let xt = &set.z_tables[0].x_tables[0];
    let one_tab = time(n, |i| {
        let z = &zs[i];
        spyres_kap::fixed::get_kap_for_log_rho_log_t(xt, z.lr, z.lt)
            .map_or(0.0, |r| r.0)
    });
    let tr = time(n, |i| {
        spyres_math::exp10(zs[i].lr) + spyres_math::log10(zs[i].lt)
    });
    println!("  conduction: Potekhin alone {pot:.3} (Blouin correction is the rest); blend-bound lookups {bounds:.3}; one (X,Z) table bicubic {one_tab:.3}; exp10 + log10 {tr:.3}");
    println!(
        "  Z tables {} X tables {}",
        set.z_tables.len(),
        set.z_tables[0].x_tables.len()
    );
    // How much conduction matters: kap_rad / kap_ec with Potekhin alone.
    let mut ratios: Vec<f64> = zs
        .iter()
        .filter_map(|z| {
            let r = get_kap_results_blend_t(
                &cfg, z.xh, z.xz, z.xc, z.xn, z.xo, z.xne, z.lr, z.lt,
            )
            .ok()?;
            let ec = spyres_kap::conduction::do_electron_conduction_potekhin(
                z.zbar, z.lr, z.lt,
            )
            .ok()?;
            Some(r.3 / ec.0)
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    let q = |f: f64| ratios[((ratios.len() - 1) as f64 * f) as usize];
    let below = |t: f64| ratios.iter().filter(|&&r| 3.0 * r < t).count();
    println!("  kap_rad/kap_ec(Potekhin): min {:.1e} median {:.1e} 90% {:.1e} max {:.1e}; zones with 3*ratio < 1e-14: {} of {}", q(0.0), q(0.5), q(0.9), q(1.0), below(1e-14), ratios.len());
    // Region counts and per-region costs.
    let (mut low, mut high, mut mid, mut t2, mut compton_only) =
        (0, 0, 0, 0, 0);
    for z in &zs {
        let Ok(r) = get_kap_results_blend_t(
            &cfg, z.xh, z.xz, z.xc, z.xn, z.xo, z.xne, z.lr, z.lt,
        ) else {
            compton_only += 1;
            continue;
        };
        if r.0 == 1.0 {
            low += 1
        } else if r.1 == 1.0 {
            high += 1
        } else {
            mid += 1
        }
        if r.2 > 0.0 {
            t2 += 1
        }
    }
    let hi_idx: Vec<usize> = (0..n).filter(|&i| zs[i].lt >= 3.88).collect();
    let lo_idx: Vec<usize> = (0..n).filter(|&i| zs[i].lt <= 3.80).collect();
    let high_t = if hi_idx.is_empty() {
        0.0
    } else {
        time(hi_idx.len(), |j| {
            let z = &zs[hi_idx[j]];
            get_kap_high_t_results(
                &cfg, z.xh, z.xz, z.xc, z.xn, z.xo, z.xne, z.lr, z.lt,
            )
            .map_or(0.0, |r| r.1)
        })
    };
    let low_t = if lo_idx.is_empty() {
        0.0
    } else {
        time(lo_idx.len(), |j| {
            let z = &zs[lo_idx[j]];
            get_kap_low_t_results(
                &cfg, z.xh, z.xz, z.xc, z.xn, z.xo, z.lr, z.lt,
            )
            .unwrap()
            .0
        })
    };
    // Agreement with MESA's own opacity in the capture (sanity only).
    let mut worst = 0.0_f64;
    for z in &zs {
        let k = kap_get(
            &cfg, &chem_id, &z.x, z.lr, z.lt, z.fe[0], z.fe[1], z.fe[2],
            z.eta[0], z.eta[1], z.eta[2],
        )
        .unwrap()
        .kap;
        worst = worst.max(((k - z.aux) / z.aux).abs());
    }
    println!("zones {n}; regions: low-T {low}, high-T {high}, T blend {mid}; Type 2 used {t2}; tables not reachable (Compton only) {compton_only}");
    println!("us/zone: kap_get {whole:.3}; composition {comp:.3}; radiative (blend_T) {rad:.3}; conduction {cond:.3}");
    println!("  high-T alone on {} zones {high_t:.3}; low-T alone on {} zones {low_t:.3}", hi_idx.len(), lo_idx.len());
    println!("  max |kap/kap_MESA - 1| = {worst:.2e} (zbase {zbase})");
    let mut bad: Vec<(f64, f64, f64)> = zs
        .iter()
        .map(|z| {
            let k = kap_get(
                &cfg, &chem_id, &z.x, z.lr, z.lt, z.fe[0], z.fe[1], z.fe[2],
                z.eta[0], z.eta[1], z.eta[2],
            )
            .unwrap()
            .kap;
            (((k - z.aux) / z.aux).abs(), z.lt, z.lr)
        })
        .filter(|b| b.0 > 1e-10)
        .collect();
    bad.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (tmin, tmax) = bad
        .iter()
        .fold((f64::MAX, f64::MIN), |a, b| (a.0.min(b.1), a.1.max(b.1)));
    println!("  zones off by > 1e-10: {} of {n}; logT range [{tmin:.2}, {tmax:.2}]; worst at logT {:.2} logRho {:.2}", bad.len(), bad.first().map_or(0.0, |b| b.1), bad.first().map_or(0.0, |b| b.2));
}
