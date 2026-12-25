#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]
//! Where the new opacity spends its time on direct-route zones (#2225, probe).
//! Usage: `kapparts <capture dir> <every> <zbase>`
use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_kap::fixed::get1_kap_fixed_metal_results;
use spyres_kap::KapConfig;
use spyres_next_eos::fast::opacity_inputs;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use spyres_next_kap::conduction::Conduction;
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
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
    let zbase: f64 = a[3].parse().unwrap();
    let cfg = KapConfig {
        zbase,
        ..KapConfig::default()
    };
    let eos = FastEos::new(chem_id.clone()).unwrap();
    let fk = FastKap::new(&cfg, &chem_id).unwrap();
    let props =
        SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &chem_id)
            .unwrap();
    let cond = Conduction::new().unwrap();
    let ln10 = spyres_const::LN10;
    let mut zs = Vec::new();
    for (i, z) in zones.iter().enumerate() {
        let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
        let (fe, eta) = opacity_inputs(&r);
        let th = Thermo {
            log_rho: z.ln_rho / ln10,
            log_t: z.ln_t / ln10,
            lnfree_e: fe,
            eta,
        };
        let mut r = Routes::default();
        fk.eval(&z.x, &th, &mut r).unwrap();
        if r.direct == 1 {
            let c = get_composition_info_from_props(&props, &z.x, true);
            zs.push((z.x.clone(), th, c.zbar, c.xh, c.xz));
        }
    }
    let n = zs.len();
    let whole = time(n, |i| {
        fk.eval(&zs[i].0, &zs[i].1, &mut Routes::default())
            .unwrap()
            .kap
    });
    let comp = time(n, |i| {
        get_composition_info_from_props(&props, &zs[i].0, true).zbar
    });
    let fixed = time(n, |i| {
        let z = &zs[i];
        get1_kap_fixed_metal_results(
            &cfg,
            "gs98",
            z.4,
            z.3,
            z.1.log_rho,
            z.1.log_t,
        )
        .unwrap()
        .0
    });
    let cnd = time(n, |i| {
        cond.eval(zs[i].2, zs[i].1.log_rho, zs[i].1.log_t)
            .unwrap()
            .0
    });
    let cndf = time(n, |i| {
        cond.eval_fast(zs[i].2, zs[i].1.log_rho, zs[i].1.log_t, None)
            .unwrap()
            .0
    });
    let cnd_nob = time(n, |i| {
        cond.eval_fast(3.5, zs[i].1.log_rho, zs[i].1.log_t, None)
            .unwrap()
            .0
    });
    let cnd_h = time(n, |i| {
        cond.eval_fast(1.0, zs[i].1.log_rho, zs[i].1.log_t, None)
            .unwrap()
            .0
    });
    println!("conduction fast without Blouin (zbar 3.5) {cnd_nob:.3}; H only (zbar 1) {cnd_h:.3}");
    let ph = time(n, |i| cond.probe_h(zs[i].1.log_rho, zs[i].1.log_t));
    let skipped = zs
        .iter()
        .filter(|z| cond.probe_h(z.1.log_rho, z.1.log_t) == 0.0)
        .count();
    println!("H correction alone {ph:.3} us; skipped on {skipped} of {n}");
    let ex = time(n, |i| spyres_math::exp(-zs[i].1.log_t));
    let l1p = time(n, |i| spyres_math::log1p(zs[i].1.log_t * 0.01));
    let l10 = time(n, |i| spyres_math::log10(zs[i].1.log_t));
    let e10 = time(n, |i| spyres_math::exp10(zs[i].1.log_t * 0.1));
    println!("conduction fast {cndf:.3}; exp {ex:.3} log1p {l1p:.3} log10 {l10:.3} exp10 {e10:.3}");
    let fc = time(n, |i| {
        fk.probe_fixed_combined(
            zs[i].4,
            zs[i].3,
            zs[i].1.log_rho,
            zs[i].1.log_t,
        )
    });
    let fr = time(n, |i| {
        fk.probe_front(&zs[i].0, zs[i].1.log_rho, zs[i].1.log_t)
    });
    println!("fixed combined {fc:.3}; composition+blend+type2 {fr:.3}");
    let el = time(n, |i| {
        let t = &zs[i].1;
        spyres_math::exp10(t.log_rho * 0.1) + spyres_math::log10(t.log_t)
    });
    println!(
        "{n} direct zones, us/zone: whole {whole:.3}; composition (full) {comp:.3}; fixed-metal (4 bicubics) {fixed:.3}; conduction {cnd:.3}; one exp10+log10 {el:.3}"
    );
}
