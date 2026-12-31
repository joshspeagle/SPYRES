#![allow(
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]
//! Prototype harness (#2228): accuracy and timing of the compiled network
//! against the frozen `spyres-net` evaluation on captured states.
//!
//! Usage:
//!   `netproto check <capture_dir> <net> <every>`
//!   `netproto time  <capture_dir> <net> <every> <passes>`
//!   `netproto dump  <capture_dir> <net> <every> <out.tsv>`
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use spyres_net::{
    eval_net_with_work, net_get, with_thread_local_work, NetGeneralInfo, Quad,
    NUM_RVS,
};
use spyres_next_net::math::{NetMath, PolyFast};
use spyres_next_net::net::{CompiledNet, Workspace};
use spyres_next_net::states::{load, Zone};
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str();
    let dir = PathBuf::from(&a[2]);
    let g = NetGeneralInfo::from_name(&a[3]).expect("net");
    let every: usize = a[4].parse().unwrap();
    let zones = load(&dir, &g, every, 0.0);
    let rf = vec![1.0; g.num_reactions];
    if mode == "dump" {
        let plan =
            spyres_next_net::screen_plan::ScreenPlan::compile::<Exact>(&g)
                .expect("plan");
        dump(plan.pairs(), &zones, &a[5]);
        return;
    }
    let cn = CompiledNet::compile::<Exact>(&g).expect("compile");
    let cnp = CompiledNet::compile::<PolyFast>(&g).expect("compile");
    eprintln!(
        "zones={} species={} reactions={} screened={} unique_pairs={} needs_weak={} log_tcut_lo={} lim={}",
        zones.len(), cn.ni, cn.nr, cn.n_screened, cn.n_pairs, cn.needs_weak(), g.log_tcut_lo, g.log_tcut_lim
    );
    match mode {
        "check" => check(&g, &cn, &cnp, &zones, &rf),
        "time" => time(&g, &cn, &cnp, &zones, &rf, a[5].parse().unwrap()),
        "nstages" => nstages(&g, &cnp, &zones, &rf, a[5].parse().unwrap()),
        "fd" => fd(&g, &cn, &zones, &rf),
        "scan" => scan(&cn),
        _ => panic!("mode"),
    }
}

fn new_eval<P: NetMath>(
    cn: &CompiledNet,
    ws: &mut Workspace,
    z: &Zone,
    rf: &[f64],
) {
    cn.eval::<P>(
        ws, &z.x, z.t, z.log_t, z.rho, z.log_rho, z.abar, z.zbar, z.z2bar,
        z.ye, [0.0; 3], rf,
    )
    .expect("eval");
}

fn frozen_full(
    g: &NetGeneralInfo,
    z: &Zone,
    rf: &[f64],
) -> spyres_net::NetEvalResult {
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

#[derive(Default)]
struct Stats {
    v: Vec<f64>,
}
impl Stats {
    fn push(&mut self, x: f64) {
        self.v.push(x);
    }
    fn summary(&mut self) -> (usize, f64, f64, f64) {
        if self.v.is_empty() {
            return (0, 0.0, 0.0, 0.0);
        }
        self.v.sort_by(f64::total_cmp);
        let n = self.v.len();
        (n, self.v[n / 2], self.v[(n * 99) / 100], self.v[n - 1])
    }
    fn frac_gt(&self, t: f64) -> f64 {
        self.v.iter().filter(|&&x| x > t).count() as f64
            / self.v.len().max(1) as f64
    }
}

fn rel(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        ((a - b) / b).abs()
    }
}

#[allow(clippy::too_many_lines)]
fn check_one<P: NetMath>(
    label: &str,
    g: &NetGeneralInfo,
    cn: &CompiledNet,
    zones: &[Zone],
    rf: &[f64],
) -> String {
    let ni = cn.ni;
    let mut ws = cn.workspace();
    let (mut e_eps, mut e_sp, mut e_sp_val, mut all) = (
        Stats::default(),
        Stats::default(),
        Stats::default(),
        Stats::default(),
    );
    let (mut d_eps, mut d_sp, mut d_jac, mut d_epsx) = (
        Stats::default(),
        Stats::default(),
        Stats::default(),
        Stats::default(),
    );
    let mut d_tcut = Stats::default();
    let mut rs_err = Stats::default();
    let mut worst = (0.0, 0usize, 0usize, 0u64);
    for z in zones {
        let f = frozen_full(g, z, rf);
        new_eval::<P>(cn, &mut ws, z, rf);
        let o = &ws.out;
        let gross = cn.gross_flux(&ws);
        // screened rates
        for (i, (&a, &b)) in
            cn.screened(&ws).iter().zip(&f.rate_screened).enumerate()
        {
            if b.abs() > 1e-200 {
                let _ = i;
                rs_err.push(rel(a, b));
            }
        }
        let in_tcut = z.log_t > g.log_tcut_lo && z.log_t < g.log_tcut_lim;
        let eps_f = f.eps_nuc.unwrap();
        if z.dt * eps_f.abs() / (z.cp * z.t) >= 1e-12 {
            let e = rel(o.eps_nuc, eps_f);
            e_eps.push(e);
            all.push(e);
            let (a1, b1) = (o.d_eps_nuc_dt, f.d_eps_nuc_dt.unwrap());
            let (a2, b2) = (o.d_eps_nuc_drho, f.d_eps_nuc_drho.unwrap());
            let st = if in_tcut { &mut d_tcut } else { &mut d_eps };
            st.push(rel(a1, b1));
            st.push(rel(a2, b2));
            let dx = f.d_eps_nuc_dx.as_ref().unwrap();
            let m = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for j in 0..ni {
                if dx[j].abs() >= 1e-6 * m {
                    d_epsx.push(rel(o.d_eps_nuc_dx[j], dx[j]));
                }
            }
        }
        let dxdt = f.dxdt.as_ref().unwrap();
        let ddt = f.d_dxdt_dt.as_ref().unwrap();
        let ddr = f.d_dxdt_drho.as_ref().unwrap();
        let jac = f.d_dxdt_dx.as_ref().unwrap();
        for i in 0..ni {
            if z.dt * dxdt[i].abs() >= 1e-12 {
                let e =
                    (o.dxdt[i] - dxdt[i]).abs() / gross[i].max(dxdt[i].abs());
                if e > worst.0 {
                    worst = (e, i, z.k, z.model);
                }
                e_sp.push(e);
                all.push(e);
                if dxdt[i].abs() >= 1e-3 * gross[i] {
                    e_sp_val.push(rel(o.dxdt[i], dxdt[i]));
                }
                let st = if in_tcut { &mut d_tcut } else { &mut d_sp };
                let gt = gross[i];
                // derivative errors relative to the derivative of the gross flux scale
                st.push(
                    (o.d_dxdt_dt[i] - ddt[i]).abs()
                        / ddt[i].abs().max(1e-300).max(1e-3 * gt / z.t),
                );
                st.push(
                    (o.d_dxdt_drho[i] - ddr[i]).abs()
                        / ddr[i].abs().max(1e-300).max(1e-3 * gt / z.rho),
                );
                let m =
                    (0..ni).fold(0.0_f64, |m, j| m.max(jac[i * ni + j].abs()));
                for j in 0..ni {
                    if jac[i * ni + j].abs() >= 1e-6 * m {
                        d_jac.push(rel(
                            o.d_dxdt_dx[i * ni + j],
                            jac[i * ni + j],
                        ));
                    }
                }
            }
        }
    }
    let mut s = String::new();
    let (n, p50, p99, mx) = e_eps.summary();
    let _ = writeln!(s, "[{label}] eps_nuc rel err (cut dt|eps|/(Cp T)>=1e-12): n={n} p50={p50:.2e} p99={p99:.2e} max={mx:.2e}");
    let (n, p50, p99, mx) = e_sp.summary();
    let _ = writeln!(s, "[{label}] species |d dX/dt|/gross (cut dt|dX/dt|>=1e-12): n={n} p50={p50:.2e} p99={p99:.2e} max={mx:.2e}  worst at species {} zone {} model {}", worst.1, worst.2, worst.3);
    let (n, p50, p99, mx) = e_sp_val.summary();
    let _ = writeln!(s, "[{label}] species rel err where |dX/dt|>=1e-3 gross: n={n} p50={p50:.2e} p99={p99:.2e} max={mx:.2e}");
    let _ = writeln!(
        s,
        "[{label}] frac > 1e-8 {:.3e}  > 1e-10 {:.3e}  > 1e-12 {:.3e}",
        all.frac_gt(1e-8),
        all.frac_gt(1e-10),
        all.frac_gt(1e-12)
    );
    for (nm, st) in [
        ("d eps/dT,drho", &mut d_eps),
        ("d dXdt/dT,drho", &mut d_sp),
        ("jacobian", &mut d_jac),
        ("d eps/dX", &mut d_epsx),
        ("tcut-window derivs", &mut d_tcut),
        ("screened rates", &mut rs_err),
    ] {
        let (n, p50, p99, mx) = st.summary();
        let _ = writeln!(
            s,
            "[{label}] {nm}: n={n} p50={p50:.2e} p99={p99:.2e} max={mx:.2e}"
        );
    }
    let (_, _, _, eps_max) = e_eps.summary();
    let (_, _, _, sp_max) = e_sp.summary();
    let mut dall = Stats::default();
    for st in [&d_eps, &d_sp, &d_jac, &d_epsx] {
        for &v in &st.v {
            dall.push(v);
        }
    }
    let (_, _, dp99, _) = dall.summary();
    let _ = writeln!(
        s,
        "METRICS {label} {{\"eps_relerr_max\":{eps_max:e},\"species_relerr_max\":{sp_max:e},\"frac_gt_1e-8\":{:e},\"frac_gt_1e-10\":{:e},\"frac_gt_1e-12\":{:e},\"deriv_relerr_p99\":{dp99:e}}}",
        all.frac_gt(1e-8), all.frac_gt(1e-10), all.frac_gt(1e-12)
    );
    s
}

fn check(
    g: &NetGeneralInfo,
    cn: &CompiledNet,
    cnp: &CompiledNet,
    zones: &[Zone],
    rf: &[f64],
) {
    print!("{}", check_one::<Exact>("new-exact", g, cn, zones, rf));
    print!("{}", check_one::<PolyFast>("new-poly", g, cnp, zones, rf));
}

fn time(
    g: &NetGeneralInfo,
    cn: &CompiledNet,
    cnp: &CompiledNet,
    zones: &[Zone],
    rf: &[f64],
    passes: usize,
) {
    let mut ws = cn.workspace();
    let mut wsp = cnp.workspace();
    let names = ["frozen", "new-exact", "new-poly", "frozen-net_get"];
    let mut t = vec![Vec::new(); names.len()];
    for pass in 0..passes {
        // rotate the order each pass
        for k in 0..names.len() {
            let arm = (k + pass) % names.len();
            let t0 = Instant::now();
            let mut sink = 0.0;
            for z in zones {
                sink += match arm {
                    0 => with_thread_local_work(g, |w| {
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
                    }),
                    1 => {
                        new_eval::<Exact>(cn, &mut ws, z, rf);
                        ws.out.eps_nuc + ws.out.d_dxdt_dx[1]
                    }
                    2 => {
                        new_eval::<PolyFast>(cnp, &mut wsp, z, rf);
                        wsp.out.eps_nuc + wsp.out.d_dxdt_dx[1]
                    }
                    _ => frozen_full(g, z, rf).eps_nuc.unwrap(),
                };
            }
            std::hint::black_box(sink);
            t[arm].push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        }
    }
    let med = |v: &[f64]| {
        let mut w = v.to_vec();
        w.sort_by(f64::total_cmp);
        w[w.len() / 2]
    };
    for (n, tv) in names.iter().zip(&t) {
        let mut v = tv.clone();
        v.sort_by(f64::total_cmp);
        println!(
            "{n:15} us/zone median {:.3}  min {:.3}  max {:.3}",
            med(&v),
            v[0],
            v[v.len() - 1]
        );
    }
    for arm in [1, 2] {
        let sp: Vec<f64> =
            t[0].iter().zip(&t[arm]).map(|(a, b)| a / b).collect();
        let mut s = sp.clone();
        s.sort_by(f64::total_cmp);
        println!(
            "METRICS {} {{\"us_per_zone_median\":{:e},\"speedup_median\":{:e},\"speedup_min\":{:e},\"speedup_max\":{:e}}}",
            names[arm], med(&t[arm]), med(&s), s[0], s[s.len() - 1]
        );
    }
    println!("METRICS frozen {{\"us_per_zone_median\":{:e}}}", med(&t[0]));
}

/// Writes (T, rho, abar, zbar, z1, z2, frozen h0 and derivs, new h0 and derivs) per zone and pair.
fn dump(
    pairs: &[spyres_next_net::screen::PairConst],
    zones: &[Zone],
    out: &str,
) {
    use spyres_next_net::screen::{chugunov_pair, ZonePlasma};
    let mut s = String::new();
    let _ = writeln!(s, "T\trho\tabar\tzbar\tz1\tz2\th0_frozen\tdlnT_frozen\tdlnrho_frozen\th0_exact\tdlnT_exact\tdlnrho_exact\th0_poly\tdlnT_poly\tdlnrho_poly");
    for z in zones {
        let zp = ZonePlasma::new::<Exact>(z.t, z.rho, z.abar, z.zbar);
        let zpp = ZonePlasma::new::<PolyFast>(z.t, z.rho, z.abar, z.zbar);
        for pc in pairs {
            let f = spyres_rates::screen_chugunov(
                z.t, z.rho, z.zbar, z.abar, 0.0, pc.z1, 0.0, pc.z2,
            );
            let e = chugunov_pair::<Exact>(&zp, pc);
            let p = chugunov_pair::<PolyFast>(&zpp, pc);
            let h0f = spyres_math::log(f.scor);
            let _ = writeln!(
                s,
                "{:e}\t{:e}\t{:e}\t{:e}\t{}\t{}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}\t{:e}",
                z.t, z.rho, z.abar, z.zbar, pc.z1, pc.z2, h0f, f.dscor_dt / f.scor * z.t, f.dscor_dd / f.scor * z.rho, e.h0, e.dlnt, e.dlnrho, p.h0, p.dlnt, p.dlnrho
            );
        }
    }
    std::fs::write(out, s).expect("write");
}

/// Stage times of the new evaluation (PolyFast): raw tables, screening plan, whole.
fn nstages(
    g: &NetGeneralInfo,
    cnp: &CompiledNet,
    zones: &[Zone],
    rf: &[f64],
    passes: usize,
) {
    use spyres_next_net::screen_plan::ScreenPlan;
    let plan = ScreenPlan::compile::<PolyFast>(g).unwrap();
    let mut b = plan.buf();
    let n = g.num_reactions;
    let (mut r, mut rt, mut rr) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut ws = cnp.workspace();
    let mut tw = Vec::new();
    let mut traw = Vec::new();
    let mut tscr = Vec::new();
    let y = vec![0.1; g.num_isos];
    let mut sink = 0.0;
    for _ in 0..passes {
        let t0 = Instant::now();
        for z in zones {
            new_eval::<PolyFast>(cnp, &mut ws, z, rf);
            sink += ws.out.eps_nuc;
        }
        tw.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        let t0 = Instant::now();
        for z in zones {
            g.eval_raw_rates_from_tables(
                z.ye, z.log_t, z.t, z.rho, rf, &mut r, &mut rt, &mut rr,
            )
            .unwrap();
            sink += r[0];
        }
        traw.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
        let t0 = Instant::now();
        for z in zones {
            plan.apply::<PolyFast>(
                &mut b,
                (&r, &rt, &rr),
                &y,
                z.t,
                z.log_t,
                z.rho,
                z.abar,
                z.zbar,
            )
            .unwrap_or(());
            sink += b.rs[0];
        }
        tscr.push(t0.elapsed().as_secs_f64() * 1e6 / zones.len() as f64);
    }
    std::hint::black_box(sink);
    let med = |v: &[f64]| {
        let mut w = v.to_vec();
        w.sort_by(f64::total_cmp);
        w[w.len() / 2]
    };
    let (w, ra, sc) = (med(&tw), med(&traw), med(&tscr));
    println!("new-poly whole {w:.3} us/zone; raw tables {ra:.3} ({:.0}%); screening plan {sc:.3} ({:.0}%); rest (molar, programs, outputs) {:.3} ({:.0}%)", 100.0 * ra / w, 100.0 * sc / w, w - ra - sc, 100.0 * (w - ra - sc) / w);
}

/// Finite-difference consistency of the T and rho partials (Richardson, h = 1e-4 in ln).
fn fd(g: &NetGeneralInfo, cn: &CompiledNet, zones: &[Zone], rf: &[f64]) {
    let mut ws = cn.workspace();
    let ni = cn.ni;
    let lnf = |which: usize,
               z: &Zone,
               h: f64,
               out: &mut dyn FnMut(&Zone) -> Vec<f64>|
     -> Vec<f64> {
        let mut zz = z.clone();
        if which == 0 {
            let t = spyres_next_num::Exact::exp(spyres_math::log(z.t) + h);
            zz.t = t;
            zz.log_t = spyres_math::log(t) / spyres_const::LN10;
        } else {
            let r = spyres_next_num::Exact::exp(spyres_math::log(z.rho) + h);
            zz.rho = r;
            zz.log_rho = spyres_math::log(r) / spyres_const::LN10;
        }
        out(&zz)
    };
    // value vector: [eps, dxdt..., then analytic dT-derivs, drho-derivs]
    let mut newf = |z: &Zone| -> Vec<f64> {
        new_eval::<Exact>(cn, &mut ws, z, rf);
        let o = &ws.out;
        let mut v = vec![o.eps_nuc];
        v.extend_from_slice(&o.dxdt);
        v.push(o.d_eps_nuc_dt);
        v.extend_from_slice(&o.d_dxdt_dt);
        v.push(o.d_eps_nuc_drho);
        v.extend_from_slice(&o.d_dxdt_drho);
        v
    };
    let mut frzf = |z: &Zone| -> Vec<f64> {
        let f = frozen_full(g, z, rf);
        let mut v = vec![f.eps_nuc.unwrap()];
        v.extend_from_slice(f.dxdt.as_ref().unwrap());
        v.push(f.d_eps_nuc_dt.unwrap());
        v.extend_from_slice(f.d_dxdt_dt.as_ref().unwrap());
        v.push(f.d_eps_nuc_drho.unwrap());
        v.extend_from_slice(f.d_dxdt_drho.as_ref().unwrap());
        v
    };
    let nv = ni + 1;
    for (label, which_f) in [("new-exact", 0), ("frozen", 1)] {
        let mut st = [Stats::default(), Stats::default()];
        let mut per_k = vec![[0.0_f64; 2]; nv];
        for (n, z) in zones.iter().enumerate() {
            if n % 10 != 0 {
                continue;
            }
            let f: &mut dyn FnMut(&Zone) -> Vec<f64> =
                if which_f == 0 { &mut newf } else { &mut frzf };
            let v0 = f(z);
            if z.dt * v0[0].abs() / (z.cp * z.t) < 1e-12 {
                continue;
            }
            for which in 0..2 {
                let h = 1e-4;
                let p1 = lnf(which, z, h, f);
                let m1 = lnf(which, z, -h, f);
                let p2 = lnf(which, z, h / 2.0, f);
                let m2 = lnf(which, z, -h / 2.0, f);
                let x = if which == 0 { z.t } else { z.rho };
                for k in 0..nv {
                    let d1 = (p1[k] - m1[k]) / (2.0 * h);
                    let d2 = (p2[k] - m2[k]) / h;
                    let fdv = (4.0 * d2 - d1) / 3.0; // d f / d ln x
                    let an = v0[nv * (1 + which) + k] * x;
                    let scale = an.abs().max(v0[k].abs());
                    if k > 0 && z.dt * v0[k].abs() < 1e-12 {
                        continue;
                    }
                    let e = (an - fdv).abs() / scale.max(1e-300);
                    per_k[k][which] = per_k[k][which].max(e);
                    st[which].push(e);
                }
            }
        }
        println!("[{label}] worst FD inconsistency per output (index 0 = eps, k = species k-1): {:?}", per_k.iter().map(|v| format!("{:.1e}/{:.1e}", v[0], v[1])).collect::<Vec<_>>());
        for (which, nm) in [(0, "d/dlnT"), (1, "d/dlnrho")] {
            let (n, p50, p99, mx) = st[which].summary();
            println!("[{label}] FD consistency {nm} (|analytic - FD| / max(|df/dlnx|, |f|)): n={n} p50={p50:.2e} p99={p99:.2e} max={mx:.2e}");
        }
    }
}

/// Smoothness of the screening factor across the formula's branch points:
/// locate each branch point in T by bisection and compare both sides at
/// T_b (1 +- 1e-10).
fn scan(cn: &CompiledNet) {
    use spyres_const::{AMU, HBAR, KERG, PI4, QE};
    use spyres_next_net::screen::{chugunov_pair, ZonePlasma};
    let (abar, zbar) = (13.0, 6.5);
    let mut rows = Vec::new();
    for pc in cn.pair_consts() {
        let (z1, z2) = (pc.z1, pc.z2);
        for lr in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0] {
            let rho = Exact::pow(10.0, lr);
            let ntot = rho / (AMU * abar);
            let tp = HBAR
                * (PI4 * z1 * z2 * QE * QE * ntot / (abar * AMU)).sqrt()
                / KERG;
            let a_e = Exact::pow(3.0 / (PI4 * zbar * ntot), 1.0 / 3.0);
            let zc =
                0.5 * (Exact::pow(z1, 1.0 / 3.0) + Exact::pow(z2, 1.0 / 3.0));
            let tk = |t: f64| {
                let tn = t / tp;
                if tn > 0.2 {
                    t
                } else if tn <= 0.1 {
                    0.1 * tp
                } else {
                    let al = 0.5 * (1.0 - spyres_math::cospi((tn - 0.1) / 0.1));
                    (1.0 - al) * 0.1 * tp + al * 0.2 * tp
                }
            };
            let gam0 = |t: f64| z1 * z2 * QE * QE / (a_e * zc * tk(t) * KERG);
            let fr = |t: f64| {
                let f = spyres_rates::screen_chugunov(
                    t, rho, zbar, abar, 0.0, z1, 0.0, z2,
                );
                [
                    spyres_math::log(f.scor),
                    f.dscor_dt / f.scor * t,
                    f.dscor_dd / f.scor * rho,
                ]
            };
            let nw = |t: f64| {
                let s = chugunov_pair::<Exact>(
                    &ZonePlasma::new::<Exact>(t, rho, abar, zbar),
                    pc,
                );
                [s.h0, s.dlnt, s.dlnrho]
            };
            // bisection for g(T) = target on log T in [3, 11], g monotone
            let bis = |g: &dyn Fn(f64) -> f64, target: f64| -> Option<f64> {
                let (mut lo, mut hi) = (3.0_f64, 11.0_f64);
                let f = |lt: f64| g(Exact::pow(10.0, lt)) - target;
                let (flo, fhi) = (f(lo), f(hi));
                if flo.signum() == fhi.signum() {
                    return None;
                }
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if f(mid).signum() == flo.signum() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Some(Exact::pow(10.0, 0.5 * (lo + hi)))
            };
            let points: [(&str, Option<f64>); 5] = [
                ("tn=0.1", Some(0.1 * tp)),
                ("tn=0.2", Some(0.2 * tp)),
                ("gam=590", bis(&gam0, 590.0)),
                ("gam=600", bis(&gam0, 600.0)),
                (
                    "h0=300",
                    bis(
                        &|t| {
                            nw(t)[0].min(299.999_999)
                                + if nw(t)[0] >= 300.0 { 1.0 } else { 0.0 }
                        },
                        300.0,
                    ),
                ),
            ];
            for (name, tb) in points {
                let Some(tb) = tb else { continue };
                if !(1e3..1e11).contains(&tb) {
                    continue;
                }
                let (tm, tpl) = (tb * (1.0 - 1e-10), tb * (1.0 + 1e-10));
                for (who, f) in
                    [("new", &nw as &dyn Fn(f64) -> [f64; 3]), ("frozen", &fr)]
                {
                    let (a, b) = (f(tm), f(tpl));
                    let j: Vec<f64> = (0..3)
                        .map(|k| {
                            (b[k] - a[k]).abs()
                                / a[k].abs().max(b[k].abs()).max(1e-3)
                        })
                        .collect();
                    rows.push((name, who, z1, z2, lr, j[0], j[1], j[2], a));
                }
            }
        }
    }
    println!("branch-point jumps |f(Tb(1+1e-10)) - f(Tb(1-1e-10))| / max(|f|, 1e-3), abar 13, zbar 6.5:");
    let mut maxj: std::collections::BTreeMap<(&str, &str), [f64; 3]> =
        std::collections::BTreeMap::new();
    for (name, who, _z1, _z2, _lr, j0, j1, j2, _) in &rows {
        let e = maxj.entry((*name, *who)).or_insert([0.0; 3]);
        e[0] = e[0].max(*j0);
        e[1] = e[1].max(*j1);
        e[2] = e[2].max(*j2);
    }
    let mut overall: f64 = 0.0;
    for ((name, who), j) in &maxj {
        println!(
            "  {name:8} {who:6} h0 {:.2e}  dh0/dlnT {:.2e}  dh0/dlnrho {:.2e}",
            j[0], j[1], j[2]
        );
        if *who == "new" && *name != "h0=300" {
            overall = overall.max(j[0]).max(j[1]).max(j[2]);
        }
    }
    println!(
        "  (h0=300 points found: {})",
        rows.iter().filter(|r| r.0 == "h0=300").count() / 2
    );
    println!("METRICS new-exact {{\"branch_jump_max\":{overall:e}}}");
}
