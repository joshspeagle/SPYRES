#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cloned_instead_of_copied,
    clippy::doc_markdown
)]
//! Probe (#2228): composed approx21 evaluation against the frozen one.
//!
//! Usage: `a21whole <capture_dir> <net> <every> <log10_t_min> <passes>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_math::Quad;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NetWorkOutputs,
    NUM_RVS,
};
use spyres_next_net::a21::{A21Balance, Semantics};
use spyres_next_net::a21net::{A21Net, A21Ws};
use spyres_next_net::math::{NetMath, PolyFast};
use spyres_next_net::states::{load, Zone};
use spyres_next_num::Exact;
use spyres_rates::ScreeningMode;

struct Frz {
    e: [f64; 4],
    dxdt: Vec<f64>,
    ddt: Vec<f64>,
    ddr: Vec<f64>,
    ddx: Vec<f64>,
    dex: Vec<f64>,
    cats: Vec<f64>,
}

fn frozen(g: &NetGeneralInfo, z: &Zone, rf: &[f64]) -> f64 {
    with_thread_local_work(g, |w| {
        let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
        eval_net_with_work(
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
        .expect("frozen")
        .0
    })
}

fn frozen_full(g: &NetGeneralInfo, z: &Zone, rf: &[f64]) -> Frz {
    with_thread_local_work(g, |w| {
        let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
        let r = eval_net_with_work(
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
        .expect("frozen");
        let NetWorkOutputs::DirectCgs {
            eps_nuc_categories,
            d_eps_nuc_dx,
            dxdt,
            d_dxdt_dt,
            d_dxdt_drho,
            d_dxdt_dx,
            ..
        } = w.outputs()
        else {
            panic!("molar")
        };
        Frz {
            e: [r.0, r.1.unwrap(), r.2.unwrap(), r.3],
            dxdt: dxdt.to_vec(),
            ddt: d_dxdt_dt.unwrap().to_vec(),
            ddr: d_dxdt_drho.unwrap().to_vec(),
            ddx: d_dxdt_dx.unwrap().to_vec(),
            dex: d_eps_nuc_dx.unwrap().to_vec(),
            cats: eps_nuc_categories.to_vec(),
        }
    })
}

fn run<P: NetMath>(n: &A21Net, ws: &mut A21Ws, z: &Zone, rf: &[f64]) {
    n.eval::<P>(
        ws, &z.x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3], rf,
    )
    .expect("composed");
}

fn med(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    w.sort_by(f64::total_cmp);
    w[w.len() / 2]
}

#[derive(Default)]
struct St(Vec<f64>);
impl St {
    fn push(&mut self, v: f64) {
        self.0.push(v);
    }
    fn s(&self) -> String {
        if self.0.is_empty() {
            return "n=0".into();
        }
        let mut w = self.0.clone();
        w.sort_by(f64::total_cmp);
        let q = |p: f64| w[((w.len() - 1) as f64 * p) as usize];
        format!(
            "n={} p50={:.1e} p99={:.1e} max={:.1e}",
            w.len(),
            q(0.5),
            q(0.99),
            w[w.len() - 1]
        )
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).expect("net");
    let every: usize = a[3].parse().unwrap();
    let lt_min: f64 = a[4].parse().unwrap();
    let passes: usize = a[5].parse().unwrap();
    let zones = load(
        &PathBuf::from(&a[1]),
        &g,
        every,
        lt_min * spyres_const::LN10,
    );
    let rf = vec![1.0; g.num_reactions];
    let ns = g.num_isos;
    frozen(&g, &zones[0], &rf); // sets the approx21 positions
    let ne = A21Net::compile_with::<Exact>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .expect("compile");
    let np = A21Net::compile_with::<PolyFast>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .expect("compile");
    let nc = A21Net::compile::<PolyFast>(&g).expect("compile");
    let mut ws = ne.workspace();
    eprintln!("zones={} fluxes={}", zones.len(), ne.prog.nflux);

    // Accuracy against the frozen evaluation.
    let mut st: Vec<St> = (0..12).map(|_| St::default()).collect();
    for z in &zones {
        let f = frozen_full(&g, z, &rf);
        run::<Exact>(&ne, &mut ws, z, &rf);
        let gross: f64 = f.dxdt.iter().fold(0.0, |m, v| m.max(v.abs()));
        let (gsp, ge) = ne.gross(&ws, z.t);
        let r = |a: f64, b: f64, s: f64| (a - b).abs() / s.max(1e-300);
        // eps where it matters
        if z.dt * f.e[0].abs() / (z.cp * z.t) >= 1e-12 {
            st[0].push(r(ws.eps_nuc, f.e[0], f.e[0].abs()));
            st[1].push(r(ws.d_eps_nuc_dt, f.e[1], f.e[1].abs()));
            st[2].push(r(ws.d_eps_nuc_drho, f.e[2], f.e[2].abs()));
            st[3].push(r(ws.eps_neu, f.e[3], f.e[3].abs()));
            st[9].push(r(ws.eps_nuc, f.e[0], ge));
            let cs = f.cats.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for c in 0..24 {
                st[11].push(r(ws.cats[c], f.cats[c], cs));
            }
        }
        for i in 0..ns {
            if z.dt * f.dxdt[i].abs() < 1e-12 {
                continue;
            }
            st[4].push(r(ws.dxdt[i], f.dxdt[i], gross));
            st[10].push(r(ws.dxdt[i], f.dxdt[i], gsp[i].max(f.dxdt[i].abs())));
            st[5].push(r(ws.d_dxdt_dt[i], f.ddt[i], f.ddt[i].abs()));
            st[6].push(r(ws.d_dxdt_drho[i], f.ddr[i], f.ddr[i].abs()));
            st[8].push(r(
                ws.d_eps_nuc_dx[i],
                f.dex[i],
                f.dex.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
            ));
        }
        let js = f.ddx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..ns * ns {
            st[7].push(r(ws.d_dxdt_dx[k], f.ddx[k], js));
        }
    }
    let names = [
        "eps_nuc",
        "d eps/dT",
        "d eps/drho",
        "eps_neu",
        "dX/dt (/max|dX/dt|)",
        "d dXdt/dT",
        "d dXdt/drho",
        "Jacobian (/max)",
        "d eps/dX (/max)",
        "eps_nuc (/gross)",
        "dX/dt (/gross)",
        "categories (/max)",
    ];
    println!("composed (exact, frozen semantics) vs frozen; eps cut dt|eps|/(Cp T) >= 1e-12, species cut dt|dX/dt| >= 1e-12:");
    for (k, nme) in names.iter().enumerate() {
        println!("  {nme:22} {}", st[k].s());
    }

    // Speed, rotating arms.
    let (mut tf, mut te, mut tp, mut tc) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sink = 0.0;
    for _ in 0..passes {
        let t0 = Instant::now();
        for z in &zones {
            sink += frozen(&g, z, &rf);
        }
        tf.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        let t0 = Instant::now();
        for z in &zones {
            run::<Exact>(&ne, &mut ws, z, &rf);
            sink += ws.eps_nuc;
        }
        te.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        let t0 = Instant::now();
        for z in &zones {
            run::<PolyFast>(&np, &mut ws, z, &rf);
            sink += ws.eps_nuc;
        }
        tp.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        let t0 = Instant::now();
        for z in &zones {
            run::<PolyFast>(&nc, &mut ws, z, &rf);
            sink += ws.eps_nuc;
        }
        tc.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
    }
    std::hint::black_box(sink);
    let sp = |t: &[f64]| -> (f64, f64, f64) {
        let s: Vec<f64> = tf.iter().zip(t).map(|(a, b)| a / b).collect();
        (
            med(&s),
            s.iter().cloned().fold(f64::INFINITY, f64::min),
            s.iter().cloned().fold(0.0, f64::max),
        )
    };
    let (se, se0, se1) = sp(&te);
    let (sq, sq0, sq1) = sp(&tp);
    let (sc, sc0, sc1) = sp(&tc);
    println!("speed: frozen whole {:.2} us/zone; composed exact {:.2} ({se:.2}x, {se0:.2} to {se1:.2}); composed poly {:.2} ({sq:.2}x, {sq0:.2} to {sq1:.2})", med(&tf), med(&te), med(&tp));
    println!("speed: consistent (flux-program Jacobian, poly) {:.2} ({sc:.2}x, {sc0:.2} to {sc1:.2})", med(&tc));
    println!("METRICS consistent-a21 {{\"us_per_zone_median\":{:e},\"speedup_median\":{sc:e},\"speedup_min\":{sc0:e},\"speedup_max\":{sc1:e}}}", med(&tc));
    println!("METRICS composed-a21 {{\"us_per_zone_median\":{:e},\"speedup_median\":{sq:e},\"speedup_min\":{sq0:e},\"speedup_max\":{sq1:e}}}", med(&tp));
    println!(
        "METRICS frozen-a21 {{\"us_per_zone_median\":{:e}}}",
        med(&tf)
    );
}
