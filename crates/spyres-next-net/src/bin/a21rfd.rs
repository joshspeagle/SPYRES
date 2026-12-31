#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
//! Probe (#2228): finite-difference check of each approx21 rate's `T` and
//! `rho` partial at one state. Usage: `a21rfd <log T> <log rho> <ye>`
use spyres_math::Quad;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NUM_RVS,
};
use spyres_next_net::a21net::A21Net;
use spyres_next_net::math::PolyFast;
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

fn main() {
    let a: Vec<f64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    let (lt, lr, ye) = (a[0], a[1], a[2]);
    let g = NetGeneralInfo::from_name("approx21.net").unwrap();
    let ns = g.num_isos;
    let x = vec![1.0 / ns as f64; ns];
    let rf = vec![1.0; g.num_reactions];
    with_thread_local_work(&g, |w| {
        let mut d = [[Quad::ZERO; NUM_RVS]; 32];
        eval_net_with_work(
            &g,
            w,
            &mut d[..ns],
            false,
            &x,
            1e8,
            8.0,
            1e4,
            4.0,
            20.0,
            10.0,
            100.0,
            0.5,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            ScreeningMode::Chugunov,
            false,
            false,
        )
        .unwrap();
    });
    let n = A21Net::compile::<PolyFast>(&g).unwrap();
    let mut ws = n.workspace();
    let ln10 = spyres_const::LN10;
    let mut ev = |dlt: f64, dlr: f64| {
        let (l1, l2) = (lt * ln10 + dlt, lr * ln10 + dlr);
        n.eval::<PolyFast>(
            &mut ws,
            &x,
            Exact::exp(l1),
            l1 / ln10,
            Exact::exp(l2),
            20.0,
            10.0,
            ye,
            [0.0; 3],
            &rf,
        )
        .unwrap();
        let (r, t, d) = ws.rates();
        (r.to_vec(), t.to_vec(), d.to_vec())
    };
    let (r0, t0, d0) = ev(0.0, 0.0);
    let h = 1e-4;
    let (rp, _, _) = ev(h, 0.0);
    let (rm, _, _) = ev(-h, 0.0);
    let (rp2, _, _) = ev(0.0, h);
    let (rm2, _, _) = ev(0.0, -h);
    let t = Exact::exp(lt * ln10);
    let rho = Exact::exp(lr * ln10);
    let names: Vec<String> = (0..r0.len())
        .map(|k| {
            g.reactions
                .get(k)
                .map_or(format!("extra{k}"), |r| r.name.clone())
        })
        .collect();
    for k in 0..r0.len() {
        let fdt = (rp[k] - rm[k]) / (2.0 * h);
        let fdr = (rp2[k] - rm2[k]) / (2.0 * h);
        let (at, ar) = (t0[k] * t, d0[k] * rho);
        let et = (at - fdt).abs() / at.abs().max(fdt.abs()).max(1e-300);
        let er = (ar - fdr).abs() / ar.abs().max(fdr.abs()).max(1e-300);
        if (et > 1e-6 || er > 1e-6) && r0[k] != 0.0 {
            println!("{k:3} {:28} r {:10.3e} dlnr/dlnT an {:10.3e} fd {:10.3e} ({et:.1e})  dlnr/dlnrho an {:10.3e} fd {:10.3e} ({er:.1e})", names[k], r0[k], at / r0[k], fdt / r0[k], ar / r0[k], fdr / r0[k]);
        }
    }
}
