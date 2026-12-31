#![allow(clippy::doc_markdown, clippy::similar_names, clippy::type_complexity)]
//! Probe (#2228): size of the frozen approx21 derivative omissions in the
//! structure Jacobian, per captured model, against the diagonal terms.
//!
//! Usage: `a21jac <capture_dir> <net>`
use std::collections::BTreeMap;
use std::path::PathBuf;

use spyres_net::NetGeneralInfo;
use spyres_next_net::a21::{A21Balance, Semantics};
use spyres_next_net::a21net::A21Net;
use spyres_next_net::states::load;
use spyres_next_num::Exact;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).unwrap();
    let zones = load(&PathBuf::from(&a[1]), &g, 1, 0.0);
    let rf = vec![1.0; g.num_reactions];
    let nc = A21Net::compile::<Exact>(&g).unwrap();
    let nf = A21Net::compile_with::<Exact>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let (mut wc, mut wf) = (nc.workspace(), nf.workspace());
    let ns = g.num_isos;
    // model -> [cool max (value, k, logT) x 4, hot max x 4]
    let mut per: BTreeMap<u64, [[(f64, usize, f64); 4]; 2]> = BTreeMap::new();
    for z in &zones {
        nc.eval::<Exact>(
            &mut wc, &z.x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3],
            &rf,
        )
        .unwrap();
        nf.eval::<Exact>(
            &mut wf, &z.x, z.t, z.log_t, z.rho, z.abar, z.zbar, z.ye, [0.0; 3],
            &rf,
        )
        .unwrap();
        // Dimensionless: change in the energy row per unit d ln T (or ln rho),
        // relative to the thermal term Cp T / dt; species rows relative to
        // the identity of (X_new - X_old)/dt.
        let m_t = z.dt * (wc.d_eps_nuc_dt - wf.d_eps_nuc_dt).abs() / z.cp;
        let m_r = z.dt * (wc.d_eps_nuc_drho - wf.d_eps_nuc_drho).abs() * z.rho
            / (z.cp * z.t);
        let mut m_x: f64 = 0.0;
        let mut m_xt: f64 = 0.0;
        for i in 0..ns {
            m_xt = m_xt
                .max(z.dt * (wc.d_dxdt_dt[i] - wf.d_dxdt_dt[i]).abs() * z.t);
            for j in 0..ns {
                let v = z.dt
                    * (wc.d_dxdt_dx[i * ns + j] - wf.d_dxdt_dx[i * ns + j])
                        .abs();
                if v > m_x && std::env::var("JACWHO").is_ok() && v > 1.0 {
                    eprintln!("model {} k {} logT {:.2}: entry d(dX_{i}/dt)/dX_{j} consistent {:e} frozen {:e} dt {:e}", z.model, z.k + 1, z.log_t, wc.d_dxdt_dx[i * ns + j], wf.d_dxdt_dx[i * ns + j], z.dt);
                }
                m_x = m_x.max(v);
            }
        }
        let e = per.entry(z.model).or_insert([[(0.0, 0, 0.0); 4]; 2]);
        let hot = usize::from(z.t >= 1e9);
        for (c, v) in [m_t, m_r, m_x, m_xt].into_iter().enumerate() {
            if v > e[hot][c].0 {
                e[hot][c] = (v, z.k + 1, z.log_t);
            }
        }
    }
    println!("max over zones of the omitted-derivative change, dimensionless (see source); k is 1-based");
    println!("model | T<1e9 (net derivatives enter the solve): deps/dlnT  deps/dlnrho  dXdot/dX  dXdot/dlnT | T>=1e9 (op-split; not in the solve): same");
    for (m, e) in &per {
        let f =
            |x: &(f64, usize, f64)| format!("{:.1e}@{}({:.2})", x.0, x.1, x.2);
        println!(
            "{m} | {} {} {} {} | {} {} {} {}",
            f(&e[0][0]),
            f(&e[0][1]),
            f(&e[0][2]),
            f(&e[0][3]),
            f(&e[1][0]),
            f(&e[1][1]),
            f(&e[1][2]),
            f(&e[1][3])
        );
    }
}
