//! Lab profile (#2228): where one `eval_zone` call goes on captured
//! `basic.net` states, and how much of it repeats inside a composition
//! solve at fixed T and rho.
//!
//! Usage: `netprof <capture_dir> <every> <passes> [first-model-only]`
use std::path::PathBuf;
use std::time::Instant;

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_net::NetGeneralInfo;
use spyres_next_net::net::CompiledNet;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_net::states::load;
use spyres_next_num::{Exact, MathPolicy};

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    let every: usize = a[2].parse().unwrap();
    let passes: usize = a[3].parse().unwrap();
    let first_only = a.get(4).is_some_and(|s| s == "first");
    let g =
        std::sync::Arc::new(NetGeneralInfo::from_name("basic.net").unwrap());
    let mut zones = load(&dir, &g, every, 0.0);
    if first_only {
        let m0 = zones[0].model;
        zones.retain(|z| z.model == m0);
    }
    let n = zones.len();
    let net = CompiledNetwork::from_name("basic.net").unwrap();
    let cn = CompiledNet::compile_shared::<Exact>(g.clone()).unwrap();
    let props =
        SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &g.chem_id)
            .unwrap();
    let rf = vec![1.0; g.num_reactions];
    let mut ws = net.workspace();
    let mut cws = cn.workspace();
    let mut zn = ZoneNet::default();
    let names = [
        "eval_zone (what the star calls)",
        "  composition info (z2bar, ye)",
        "  exp(ln T), exp(ln rho)",
        "  net: molar setup",
        "  net: + raw rates",
        "  net: + screening plan",
        "  net: + reaction programs (rhs, Jacobian, eps)",
        "  net: + outputs (dX/dt, d/dX scaling)",
    ];
    if std::env::var("NETPROF_ONLY_CALL").is_ok() {
        // Profiling mode: eval_zone only.
        let mut sink = 0.0;
        for _ in 0..passes {
            for z in &zones {
                let ln_t = z.log_t * core::f64::consts::LN_10;
                let ln_rho = z.log_rho * core::f64::consts::LN_10;
                net.eval_zone::<Exact>(
                    &mut ws, &z.x, ln_rho, ln_t, z.abar, z.zbar, &mut zn,
                )
                .unwrap();
                sink += zn.eps_nuc;
            }
        }
        println!("{sink}");
        return;
    }
    let mut t = vec![Vec::new(); names.len()];
    let mut sink = 0.0;
    for _ in 0..passes {
        for (arm, tv) in t.iter_mut().enumerate() {
            let t0 = Instant::now();
            for z in &zones {
                let ln_t = z.log_t * core::f64::consts::LN_10;
                let ln_rho = z.log_rho * core::f64::consts::LN_10;
                match arm {
                    0 => {
                        net.eval_zone::<Exact>(
                            &mut ws, &z.x, ln_rho, ln_t, z.abar, z.zbar,
                            &mut zn,
                        )
                        .unwrap();
                        sink += zn.eps_nuc;
                    }
                    1 => {
                        let c =
                            get_composition_info_from_props(&props, &z.x, true);
                        sink += c.ye + c.z2bar;
                    }
                    2 => sink += Exact::exp(ln_t) + Exact::exp(ln_rho),
                    _ => {
                        cn.eval_prefix::<Exact>(
                            &mut cws,
                            &z.x,
                            z.t,
                            z.log_t,
                            z.rho,
                            z.log_rho,
                            z.abar,
                            z.zbar,
                            z.z2bar,
                            z.ye,
                            &rf,
                            (arm - 3) as u8,
                        )
                        .unwrap();
                        sink += cws.out.eps_nuc;
                    }
                }
            }
            tv.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
    }
    std::hint::black_box(sink);
    println!("zones {n} passes {passes} (us per zone, median over passes)");
    for (nm, tv) in names.iter().zip(&t) {
        println!("{nm:50} {:.3}", med(tv.clone()));
    }
    // Composition frozen bitwise over a step: dt |dY/dt| below half an ulp
    // of Y for every species (then abar, zbar, ye and Y are unchanged by
    // the burn; mixing aside).
    let mut frozen = 0usize;
    let mut hot = 0usize;
    for z in &zones {
        let ln_t = z.log_t * core::f64::consts::LN_10;
        let ln_rho = z.log_rho * core::f64::consts::LN_10;
        net.eval_zone::<Exact>(
            &mut ws, &z.x, ln_rho, ln_t, z.abar, z.zbar, &mut zn,
        )
        .unwrap();
        let all = zn.dydt.iter().zip(&z.x).zip(&props.a).all(|((d, x), aa)| {
            let y = x / aa;
            (z.dt * d).abs() < 0.5 * f64::EPSILON * y.abs()
                || (y == 0.0 && *d == 0.0)
        });
        if all {
            frozen += 1;
        }
        if z.log_t > 7.0 {
            hot += 1;
        }
    }
    // Screening pieces: zone plasma, the unique pairs, exp(h0).
    let pcs = cn.pair_consts().to_vec();
    let mut tz = Vec::new();
    let mut tp = Vec::new();
    let mut te = Vec::new();
    for _ in 0..passes {
        let t0 = Instant::now();
        for z in &zones {
            let zp = spyres_next_net::screen::ZonePlasma::new::<Exact>(
                z.t, z.rho, z.abar, z.zbar,
            );
            std::hint::black_box(&zp);
        }
        tz.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        let zps: Vec<_> = zones
            .iter()
            .map(|z| {
                spyres_next_net::screen::ZonePlasma::new::<Exact>(
                    z.t, z.rho, z.abar, z.zbar,
                )
            })
            .collect();
        let t0 = Instant::now();
        let mut h = Vec::with_capacity(n * pcs.len());
        for zp in &zps {
            for pc in &pcs {
                let ps =
                    spyres_next_net::screen::chugunov_pair::<Exact>(zp, pc);
                h.push(ps.h0);
            }
        }
        tp.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        let t0 = Instant::now();
        for v in &h {
            sink += Exact::exp(*v);
        }
        te.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    println!("screening pieces: zone plasma {:.3}, {} pairs {:.3}, exp(h0) x{} {:.3}",
        med(tz), pcs.len(), med(tp), pcs.len(), med(te));
    // Raw rates that depend on Ye.
    let z = &zones[zones.len() / 2];
    let nr = g.num_reactions;
    let (mut r1, mut r1t, mut r1r) =
        (vec![0.0; nr], vec![0.0; nr], vec![0.0; nr]);
    let (mut r2, mut r2t, mut r2r) =
        (vec![0.0; nr], vec![0.0; nr], vec![0.0; nr]);
    g.eval_raw_rates_from_tables(
        z.ye, z.log_t, z.t, z.rho, &rf, &mut r1, &mut r1t, &mut r1r,
    )
    .unwrap();
    g.eval_raw_rates_from_tables(
        z.ye * 0.9,
        z.log_t,
        z.t,
        z.rho,
        &rf,
        &mut r2,
        &mut r2t,
        &mut r2r,
    )
    .unwrap();
    let nye = r1.iter().zip(&r2).filter(|(a, b)| a != b).count();
    println!("raw rates that change with Ye: {nye} of {nr}; weak-library reactions used: {}", cn.needs_weak());
    std::hint::black_box(sink);
    println!(
        "zones whose burn changes no Y bit over the captured dt: {frozen} of {n}; log T > 7: {hot}"
    );
}
