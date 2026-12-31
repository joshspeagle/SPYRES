#![allow(
    clippy::cast_precision_loss,
    clippy::cloned_instead_of_copied,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity
)]
//! Probe (#2228): cost inside the frozen approx21 evaluation of the
//! weaklib call (`get_weaklib_rates`, whose results approx21 never reads)
//! and of the energy categories, timed standalone on captured zones.
//!
//! Usage: `a21parts <capture_dir> <net> <every> <passes>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_math::Quad;
use spyres_net::approx21_eps::{
    approx21_eval_ppii_fraction, try_approx21_eps_info,
};
use spyres_net::types::NUM_CATEGORIES;
use spyres_net::weak_eval::get_weaklib_rates;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NUM_RVS,
};
use spyres_next_net::a21net::A21Net;
use spyres_next_net::math::PolyFast;
use spyres_next_net::states::{load, Zone};
use spyres_rates::ScreeningMode;

fn frozen(g: &NetGeneralInfo, z: &Zone, rf: &[f64]) -> f64 {
    with_thread_local_work(g, |w| {
        let mut d = [[Quad::ZERO; NUM_RVS]; 32];
        eval_net_with_work(
            g,
            w,
            &mut d[..g.num_isos],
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
        .unwrap()
        .0
    })
}

fn med(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    w.sort_by(f64::total_cmp);
    w[w.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).unwrap();
    let every: usize = a[3].parse().unwrap();
    let passes: usize = a[4].parse().unwrap();
    let zones = load(&PathBuf::from(&a[1]), &g, every, 0.0);
    let rf = vec![1.0; g.num_reactions];
    frozen(&g, &zones[0], &rf);
    let idx = g.approx21_positions.read().unwrap().unwrap();
    let n = A21Net::compile::<PolyFast>(&g).unwrap();
    let mut ws = n.workspace();
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let aion: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    // Per zone: y, dydt, screened rates, fII (inputs of approx21_eps_info).
    let inp: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> = zones
        .iter()
        .map(|z| {
            n.eval::<PolyFast>(
                &mut ws, &z.x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye,
                [0.0; 3], &rf,
            )
            .unwrap();
            let y: Vec<f64> =
                z.x.iter()
                    .zip(&aion)
                    .map(|(x, a)| x.clamp(0.0, 1.0) / a)
                    .collect();
            let dydt: Vec<f64> =
                ws.dxdt.iter().zip(&aion).map(|(d, a)| d / a).collect();
            let rs = ws.rates().0.to_vec();
            let fii = approx21_eval_ppii_fraction(&idx, &y, &rs);
            (y, dydt, rs, fii)
        })
        .collect();
    let qs = spyres_net::approx21_qs::Approx21ReactionQs::from_caller_tables(
        &g,
        &[],
        &[],
    )
    .unwrap();
    let rfe = spyres_net::approx21_qs::get_qs_rfe56ec(&g).unwrap();
    let mut tk = Vec::new();
    let mut c24 = [0.0; 24];
    let nz = zones.len() as f64;
    let (mut tf, mut tw, mut tc, mut tn) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sink = 0.0;
    let mut cats = [0.0; NUM_CATEGORIES];
    for _ in 0..passes {
        let t0 = Instant::now();
        for z in &zones {
            sink += frozen(&g, z, &rf);
        }
        tf.push(t0.elapsed().as_secs_f64() * 1e6 / nz);
        let t0 = Instant::now();
        with_thread_local_work(&g, |w| {
            for z in &zones {
                get_weaklib_rates(
                    &g, w, z.t, z.log_t, z.rho, z.log_rho, z.ye, z.abar,
                    z.zbar, z.z2bar, 0.0, 0.0, 0.0, 1.0, false,
                )
                .unwrap();
            }
        });
        tw.push(t0.elapsed().as_secs_f64() * 1e6 / nz);
        for (flag, out) in [(true, &mut tc), (false, &mut tn)] {
            let t0 = Instant::now();
            for (z, (y, d, rs, fii)) in zones.iter().zip(&inp) {
                sink += try_approx21_eps_info(
                    &g, &idx, y, d, rs, *fii, z.t, flag, &mut cats,
                )
                .unwrap()
                .0;
            }
            out.push(t0.elapsed().as_secs_f64() * 1e6 / nz);
        }
        let t0 = Instant::now();
        for (z, (y, _, rs, fii)) in zones.iter().zip(&inp) {
            let ff = spyres_net::approx21_dydt::eval_fe56ec_fake_factor(
                g.fe56ec_fake_factor,
                g.min_t_for_fe56ec_fake_factor,
                z.t,
            );
            spyres_next_net::a21_cats::cats(
                &idx, &qs, y, rs, *fii, rfe.0, rfe.1, ff, &mut c24,
            );
            sink += c24[3];
        }
        tk.push(t0.elapsed().as_secs_f64() * 1e6 / nz);
    }
    std::hint::black_box((sink, cats, c24));
    println!("new categories (f64 port) {:.3} us/zone", med(&tk));
    let catc: Vec<f64> = tc.iter().zip(&tn).map(|(a, b)| a - b).collect();
    println!("zones={} passes={passes}", zones.len());
    println!(
        "frozen whole {:.2} us/zone (range {:.2}-{:.2})",
        med(&tf),
        tf.iter().cloned().fold(f64::INFINITY, f64::min),
        tf.iter().cloned().fold(0.0, f64::max)
    );
    println!(
        "get_weaklib_rates {:.3} us/zone (range {:.3}-{:.3})",
        med(&tw),
        tw.iter().cloned().fold(f64::INFINITY, f64::min),
        tw.iter().cloned().fold(0.0, f64::max)
    );
    println!("approx21_eps_info with categories {:.3}, without {:.3}; categories {:.3} us/zone (range {:.3}-{:.3})", med(&tc), med(&tn), med(&catc), catc.iter().cloned().fold(f64::INFINITY, f64::min), catc.iter().cloned().fold(0.0, f64::max));
}
