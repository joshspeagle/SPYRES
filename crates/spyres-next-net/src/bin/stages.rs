#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
//! Times the frozen network evaluation and its public stages on captured states.
use std::path::PathBuf;
use std::time::Instant;

use spyres_net::{
    derivs::{get_derivs, set_molar_abundances},
    net_get, screen_net,
    weak_eval::get_weaklib_rates,
    with_thread_local_work, NetGeneralInfo, Quad, NUM_RVS,
};
use spyres_next_net::states::{load, Zone};
use spyres_rates::ScreeningMode;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    let net = &a[2];
    let every: usize = a.get(3).map_or(5, |s| s.parse().unwrap());
    let ln_t_min: f64 = a.get(4).map_or(0.0, |s| s.parse().unwrap());
    let passes: usize = a.get(5).map_or(5, |s| s.parse().unwrap());
    let g = NetGeneralInfo::from_name(net).expect("net");
    let zones = load(&dir, &g, every, ln_t_min);
    let rf = vec![1.0; g.num_reactions];
    println!(
        "zones={} net={} approx21={}",
        zones.len(),
        net,
        g.doing_approx21
    );
    // AUX check
    let mut worst: f64 = 0.0;
    for z in &zones {
        let r = full(&g, z, &rf);
        let e = r.eps_nuc.unwrap();
        if z.eps_aux.abs() > 1e-3 {
            worst = worst.max(((e - z.eps_aux) / z.eps_aux).abs());
        }
    }
    println!("max rel diff eps_nuc vs captured AUX (|eps|>1e-3): {worst:.3e}");
    let names = ["full net_get", "molar", "weak", "raw", "screen", "derivs"];
    let mut t = vec![Vec::new(); names.len()];
    for _ in 0..passes {
        for (arm, tv) in t.iter_mut().enumerate() {
            let mut sink = 0.0;
            let mut el = 0.0;
            for z in &zones {
                if arm >= 4 {
                    prep(&g, z, &rf);
                }
                let t0 = Instant::now();
                sink += stage(&g, z, &rf, arm);
                el += t0.elapsed().as_secs_f64();
            }
            let dt = el * 1e6 / zones.len() as f64;
            std::hint::black_box(sink);
            tv.push(dt);
        }
    }
    for (n, tv) in names.iter().zip(&t) {
        let mut v = tv.clone();
        v.sort_by(f64::total_cmp);
        println!(
            "{n:14} median {:.3} us/zone  min {:.3} max {:.3}",
            v[v.len() / 2],
            v[0],
            v[v.len() - 1]
        );
    }
}

fn full(g: &NetGeneralInfo, z: &Zone, rf: &[f64]) -> spyres_net::NetEvalResult {
    net_get(
        g,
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
        rf,
        1.0,
        ScreeningMode::Chugunov,
    )
    .expect("net_get")
}

fn prep(g: &NetGeneralInfo, z: &Zone, rf: &[f64]) {
    with_thread_local_work(g, |w| {
        let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
        spyres_net::eval_net_with_work(
            g,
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
            rf,
            1.0,
            ScreeningMode::Chugunov,
            g.use_3a_fl87,
            false,
        )
        .unwrap();
    });
}

fn stage(g: &NetGeneralInfo, z: &Zone, rf: &[f64], arm: usize) -> f64 {
    if arm == 0 {
        return full(g, z, rf).eps_nuc.unwrap();
    }
    with_thread_local_work(g, |w| {
        let n = g.num_reactions;
        match arm {
            1 => {
                set_molar_abundances(g, w, &z.x).unwrap();
                w.y[0]
            }
            2 => {
                if g.num_wk_reactions > 0 {
                    get_weaklib_rates(
                        g, w, z.t, z.log_t, z.rho, z.log_rho, z.ye, z.abar,
                        z.zbar, z.z2bar, 0.0, 0.0, 0.0, 1.0, false,
                    )
                    .unwrap();
                }
                0.0
            }
            3 => {
                let (a, b) = w.rate_raw.split_at_mut(0);
                let _ = a;
                let mut r = vec![0.0; n];
                let mut rt = vec![0.0; n];
                let mut rd = vec![0.0; n];
                g.eval_raw_rates_from_tables(
                    z.ye, z.log_t, z.t, z.rho, rf, &mut r, &mut rt, &mut rd,
                )
                .unwrap();
                b[0] = r[0];
                r[0]
            }
            4 => {
                let rr = w.rate_raw[..n].to_vec();
                let rt = w.rate_raw_dt[..n].to_vec();
                let rd = w.rate_raw_drho[..n].to_vec();
                let y = w.y.clone();
                let mut s = vec![0.0; n];
                let mut st = vec![0.0; n];
                let mut sd = vec![0.0; n];
                screen_net(
                    g,
                    &y,
                    z.t,
                    z.rho,
                    z.log_t,
                    z.log_rho,
                    &rr,
                    &rt,
                    &rd,
                    &mut s,
                    &mut st,
                    &mut sd,
                    ScreeningMode::Chugunov,
                    z.zbar,
                    z.abar,
                    z.z2bar,
                )
                .unwrap();
                s[0]
            }
            _ => {
                let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
                let mut eps = [Quad::ZERO; NUM_RVS];
                get_derivs(
                    g,
                    w,
                    &mut dydt[..g.num_isos],
                    &mut eps,
                    z.t,
                    z.rho,
                    z.abar,
                    z.zbar,
                    rf,
                    g.use_3a_fl87,
                    false,
                    false,
                )
                .unwrap();
                eps[0].to_f64()
            }
        }
    })
}
