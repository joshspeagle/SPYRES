#![allow(
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
//! Probe (#2228): energy from the abundance change over a step, with the
//! change as the stored unknown, in near-equilibrium approx21 zones.
//!
//! Usage: `a21edy <capture_dir> <net> <every> <gross_over_eps_min> <nzones>`
use std::path::PathBuf;

use spyres_const::{AVO, CLIGHT};
use spyres_math::Quad;
use spyres_net::NetGeneralInfo;
use spyres_next_net::a21::{A21Balance, A21Program};
use spyres_next_net::a21net::{A21Net, A21Ws};
use spyres_next_net::math::{NetMath, PolyFast};
use spyres_next_net::states::{load, Zone};
use spyres_next_num::Exact;

/// Dense LU solve with partial pivoting (row-major `a`, n x n).
fn solve(a: &mut [f64], b: &mut [f64], n: usize) {
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))
            .unwrap();
        if p != c {
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            b.swap(c, p);
        }
        let d = a[c * n + c];
        for i in c + 1..n {
            let f = a[i * n + c] / d;
            if f != 0.0 {
                for k in c..n {
                    a[i * n + k] -= f * a[c * n + k];
                }
                b[i] -= f * b[c];
            }
        }
    }
    for c in (0..n).rev() {
        let mut s = b[c];
        for k in c + 1..n {
            s -= a[c * n + k] * b[k];
        }
        b[c] = s / a[c * n + c];
    }
}

struct Burn {
    dx: Vec<f64>,
    iters: usize,
    resid: f64,
    eps_total_end: f64,
    ws: A21Ws,
}

/// Backward-Euler burn over `dt` at fixed T, rho, abar, zbar, ye, with the
/// increment `dX` as the unknown.
fn burn<P: NetMath>(n: &A21Net, z: &Zone, rf: &[f64]) -> Burn {
    let ns = z.x.len();
    let mut ws = n.workspace();
    let mut dx = vec![0.0; ns];
    let mut x = z.x.clone();
    let (mut iters, mut resid) = (0, f64::INFINITY);
    let (mut best, mut stall) = (f64::INFINITY, 0);
    for it in 0..60 {
        for i in 0..ns {
            x[i] = z.x[i] + dx[i];
        }
        n.eval::<P>(
            &mut ws, &x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3],
            rf,
        )
        .unwrap();
        let mut r: Vec<f64> =
            (0..ns).map(|i| -(dx[i] - z.dt * ws.dxdt[i])).collect();
        resid = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // Stop at the rounding floor: no 2-fold residual decrease in 3 tries.
        if resid < 0.5 * best {
            best = resid;
            stall = 0;
        } else {
            stall += 1;
            if stall >= 3 {
                break;
            }
        }
        let mut a = vec![0.0; ns * ns];
        for i in 0..ns {
            for j in 0..ns {
                a[i * ns + j] = -z.dt * ws.d_dxdt_dx[i * ns + j];
            }
            a[i * ns + i] += 1.0;
        }
        solve(&mut a, &mut r, ns);
        let step = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // Damp steps that would drive an abundance far negative.
        let mut lam: f64 = 1.0;
        for i in 0..ns {
            let xn = z.x[i] + dx[i] + r[i];
            if xn < -1e-12 && r[i] < 0.0 {
                lam = lam.min(0.9 * (z.x[i] + dx[i]).max(0.0) / -r[i]);
            }
        }
        for i in 0..ns {
            dx[i] += lam * r[i];
        }
        iters = it + 1;
        let _ = step;
    }
    for i in 0..ns {
        x[i] = z.x[i] + dx[i];
    }
    n.eval::<P>(
        &mut ws, &x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3], rf,
    )
    .unwrap();
    let eps_total_end = ws.eps_nuc + ws.eps_neu;
    Burn {
        dx,
        iters,
        resid,
        eps_total_end,
        ws,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).unwrap();
    let every: usize = a[3].parse().unwrap();
    let ratio_min: f64 = a[4].parse().unwrap();
    let nz: usize = a[5].parse().unwrap();
    let zones = load(&PathBuf::from(&a[1]), &g, every, 0.0);
    let rf = vec![1.0; g.num_reactions];
    let n = A21Net::compile::<Exact>(&g).unwrap();
    let prog = A21Program::compile(&g, A21Balance::Conserving).unwrap();
    let ns = g.num_isos;
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let aion: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    // q_i = -N_A c^2 (m_i - A_i m_ref), formed in Quad (erg/mol).
    let ihe4 = g
        .chem_id
        .iter()
        .position(|&c| cat.get_by_id(c).unwrap().name == "he4")
        .unwrap();
    let avo_c2 =
        Quad::from_f64(AVO) * Quad::from_f64(CLIGHT) * Quad::from_f64(CLIGHT);
    let mref = Quad::from_f64(g.mion[ihe4]) / Quad::from_f64(4.0);
    let qq: Vec<Quad> = (0..ns)
        .map(|i| {
            -avo_c2
                * (Quad::from_f64(g.mion[i]) - Quad::from_f64(aion[i]) * mref)
        })
        .collect();
    let q: Vec<f64> = qq.iter().map(|v| v.to_f64()).collect();
    // MESA's op-split form uses binding energies (get_Q, MeV).
    let bmev: Vec<f64> =
        g.chem_id.iter().map(|&c| cat.get_q(c).unwrap()).collect();

    // Population: near-equilibrium zones and how many MESA burns op-split.
    let mut ws = n.workspace();
    let mut cand: Vec<(f64, usize)> = Vec::new();
    let (mut ne, mut ne_hot, mut tot) = (0usize, 0usize, 0usize);
    for (k, z) in zones.iter().enumerate() {
        n.eval::<Exact>(
            &mut ws, &z.x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3],
            &rf,
        )
        .unwrap();
        let (_, ge) = n.gross(&ws, z.t);
        let eps_t = ws.eps_nuc + ws.eps_neu;
        tot += 1;
        let r = ge / eps_t.abs().max(1e-300);
        if r > 10.0 && z.dt * eps_t.abs() / (z.cp * z.t) >= 1e-12 {
            ne += 1;
            if z.t >= 1e9 {
                ne_hot += 1;
            }
        }
        if r > ratio_min {
            cand.push((r, k));
        }
    }
    println!("zones {tot}; near-equilibrium (gross > 10|eps|, energy matters) {ne}, of which T >= 1e9 (op-split burned in this case) {ne_hot}");
    cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Spread the picks over the ranking.
    let picks: Vec<usize> = (0..nz.min(cand.len()))
        .map(|i| cand[i * cand.len() / nz.min(cand.len()).max(1)].1)
        .collect();
    for &k in &picks {
        let z = &zones[k];
        let be = burn::<Exact>(&n, z, &rf);
        let bp = burn::<PolyFast>(&n, z, &rf);
        let dy: Vec<f64> = (0..ns).map(|i| be.dx[i] / aion[i]).collect();
        let yend: Vec<f64> = (0..ns)
            .map(|i| (z.x[i] + be.dx[i]).clamp(0.0, 1.0) / aion[i])
            .collect();
        let y0: Vec<f64> =
            (0..ns).map(|i| z.x[i].clamp(0.0, 1.0) / aion[i]).collect();
        // References at the same f64 state.
        let (rs, rs_t, rs_r) = be.ws.rates();
        let (_, _, _, eps_q, _, _) =
            prog.eval_quad(&yend, rs, rs_t, rs_r, z.t, &g.mion);
        let e_flux = z.dt * be.eps_total_end;
        let e_flux_ref = z.dt * eps_q;
        let e_inc: f64 = (0..ns).map(|i| q[i] * dy[i]).sum();
        let e_inc_ref = (0..ns)
            .fold(Quad::ZERO, |s, i| s + qq[i] * Quad::from_f64(dy[i]))
            .to_f64();
        let e_sub: f64 = (0..ns).map(|i| q[i] * (yend[i] - y0[i])).sum();
        let dyp: Vec<f64> = (0..ns).map(|i| bp.dx[i] / aion[i]).collect();
        let e_inc_p = (0..ns)
            .fold(Quad::ZERO, |s, i| s + qq[i] * Quad::from_f64(dyp[i]))
            .to_f64();
        let e_flux_p = z.dt * bp.eps_total_end;
        let sum_a_dy: f64 = (0..ns).map(|i| aion[i] * dy[i]).sum();
        let (_, ge) = n.gross(&be.ws, z.t);
        let content = (0..ns).fold(0.0, |s, i| s + (q[i] * yend[i]).abs());
        let e = e_inc_ref.abs();
        let failed = be.resid > 1e-6 || bp.resid > 1e-6;
        println!("\nzone model {} k {}: log T {:.3} log rho {:.3} dt {:.3e} s; start gross/|eps| {:.2e}; end gross*dt/|E| {:.2e}; content/|E| {:.2e}", z.model, z.k, z.log_t, z.log_rho, z.dt, cand.iter().find(|c| c.1 == k).unwrap().0, ge * z.dt / e, content / e);
        if failed {
            println!("  SOLVE FAILED (residual above 1e-6); numbers below not meaningful");
        }
        println!("  Newton (to the residual floor): exact {} iters, |R| {:.1e}; poly {} iters, |R| {:.1e}; eps*dt rounding scale 1e-16*gross*dt/A ~ {:.1e}; sum A dY = {:.1e} (vs max |dY| {:.1e})", be.iters, be.resid, bp.iters, bp.resid, 1e-16 * n.gross(&be.ws, z.t).0.iter().fold(0.0_f64, |m, v| m.max(*v)) * z.dt, sum_a_dy, dy.iter().fold(0.0_f64, |m, v| m.max(v.abs())));
        println!("  E (Quad sum of q dY) = {e_inc_ref:.6e} erg/g;  E_flux_ref = {e_flux_ref:.6e}");
        println!("  rounding of the formula at the same state:  E_flux {:.1e}   E_sub (Y_end - Y_0) {:.1e}   E_inc (stored dY) {:.1e}", (e_flux - e_flux_ref).abs() / e, (e_sub - e_inc_ref).abs() / e, (e_inc - e_inc_ref).abs() / e);
        let e_b: f64 =
            spyres_const::QCONV * (0..ns).map(|i| bmev[i] * dy[i]).sum::<f64>();
        println!("  binding-energy form (MESA burn_ergs, no n-p or electron mass terms) differs by {:.1e} of |E|", (e_b - e_inc_ref).abs() / e);
        println!(
            "  conservation |E_inc - E_flux_ref|/|E| {:.1e}",
            (e_inc_ref - e_flux_ref).abs() / e
        );
        println!(
            "  arm spread (exact vs poly solve):  E_inc {:.1e}   E_flux {:.1e}",
            (e_inc_ref - e_inc_p).abs() / e,
            (e_flux - e_flux_p).abs() / e
        );
    }
}
