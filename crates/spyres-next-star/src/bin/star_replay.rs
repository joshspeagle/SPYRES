// SPDX-License-Identifier: GPL-3.0-or-later
//! Milestone-1 check: load a captured start state, evaluate this recipe's
//! microphysics and residuals on it, and compare with the frozen engine's
//! captured microphysics (`AUX`) and residuals (`EQU`).
//!
//! Usage: `star_replay <snapshot dir> <model> [net] [zbase] [alpha]`.

use std::path::Path;

use spyres_next_capture::Capture;
use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{StructVar, VarClass};
use spyres_next_num::{CostCounters, Exact, MathPolicy, Real};
use spyres_next_star::mixing::face_profile;
use spyres_next_star::physics::StarStructure;
use spyres_next_star::run::Micro;
use spyres_next_star::StarConfig;

fn stats(name: &str, mine: &[f64], frozen: &[f64], skip: usize) {
    let mut worst = (0.0_f64, 0usize);
    let mut sum = 0.0;
    let mut n = 0;
    for k in skip..mine.len().min(frozen.len()) {
        let (a, b) = (mine[k], frozen[k]);
        let s = a.abs().max(b.abs());
        let r = if s > 0.0 { (a - b).abs() / s } else { 0.0 };
        if r > worst.0 {
            worst = (r, k);
        }
        sum += r;
        n += 1;
    }
    let k = worst.1;
    println!(
        "{name:>10}: max rel diff {:.3e} at zone {k} (mine {:.10e}, frozen {:.10e}); mean {:.3e}",
        worst.0,
        mine[k],
        frozen[k],
        sum / f64::from(n.max(1))
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let model: u64 = a[2].parse()?;
    let net = a.get(3).map_or("basic.net", String::as_str);
    let zbase: f64 = a.get(4).map_or(Ok(0.02), |s| s.parse())?;
    let alpha: f64 = a.get(5).map_or(Ok(1.89), |s| s.parse())?;
    let cfg = StarConfig::new(net, zbase, alpha);
    let cap = Capture::open(dir)?;
    let snap = cap.snapshot(1, model, 1)?;
    let state = match snap.state() {
        Ok(s) => s,
        Err(_) => {
            println!("(no start age in the capture; using 0)");
            snap.state_with_age(0.0)?
        }
    };
    let aux = snap.aux()?;
    let nz = state.n_zones();
    println!(
        "model {model}: nz {nz}, dt {:.6e} s, age {:.6e} s",
        state.dt, state.age
    );
    let micro = Micro::new(&cfg)?;
    let (d, net) = micro.evaluate(&state)?;
    let p: Vec<f64> = d.eos.ln_p.val.iter().map(|v| Exact::exp(*v)).collect();
    println!("-- cell microphysics vs frozen AUX (same frozen leaf code; expect rounding only)");
    stats("Peos", &p, &aux.p_eos, 0);
    stats("opacity", &d.kap.kap.val, &aux.opacity, 0);
    stats("eps_nuc", &net.eps_nuc.val, &aux.eps_nuc, 0);
    stats("chiRho", &d.eos.chi_rho.val, &aux.chi_rho, 0);
    stats("chiT", &d.eos.chi_t.val, &aux.chi_t, 0);
    stats("Cp", &d.eos.cp.val, &aux.cp, 0);
    stats("grada", &d.eos.grad_ad.val, &aux.grad_a, 0);
    println!("-- face convection (new Henyey MLT, face interpolation by mass) vs frozen");
    if cfg.conv.criterion != spyres_next_star::mlt::Criterion::Schwarzschild {
        return Err("star_replay compares Schwarzschild convection only".into());
    }
    let prof = face_profile::<Exact>(&state, &d, cfg.conv);
    let gr: Vec<f64> = prof.iter().map(|f| f.1.grad_rad.val()).collect();
    let gt: Vec<f64> = prof.iter().map(|f| f.1.grad_t.val()).collect();
    let vc: Vec<f64> = prof.iter().map(|f| f.1.v_c.val()).collect();
    stats("gradr", &gr, &aux.grad_r, 1);
    stats("gradT", &gt, &aux.grad_t, 1);
    let conv_m = (1..nz).filter(|&k| vc[k] > 0.0).count();
    let conv_f = (1..nz).filter(|&k| aux.mlt_vc[k] > 0.0).count();
    let disagree = (1..nz)
        .filter(|&k| (vc[k] > 0.0) != (aux.mlt_vc[k] > 0.0))
        .count();
    println!("  convective faces: mine {conv_m}, frozen {conv_f}, disagree {disagree}");
    stats("mlt_vc", &vc, &aux.mlt_vc, 1);
    // The innermost radiative/convective switch (convective core edge).
    if let Some(edge) = (1..nz).rev().find(|&k| aux.mlt_vc[k] == 0.0) {
        for k in edge.saturating_sub(2)..(edge + 3).min(nz) {
            println!(
                "    face {k}: gradr-grada mine {:+.4e} frozen {:+.4e}; vc mine {:.4e} frozen {:.4e}; D mine {:.4e}",
                gr[k] - prof[k].1.grad_t.val().min(f64::INFINITY) * 0.0 - d.eos.grad_ad.val[k],
                aux.grad_r[k] - aux.grad_a[k], vc[k], aux.mlt_vc[k], prof[k].1.d_mix.val()
            );
        }
    }
    // Residuals at the start state (trial = start) with the call's dt.
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &state, &d, &mut w)?;
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        &state,
        &state,
        &StepProducts::default(),
        state.dt,
        &mut w,
    )?;
    let rows =
        phys.rows_plain::<Exact, _>(&state, &d, &net, state.dt, &NoExtras)?;
    let layout = snap.layout(|n| n)?;
    let equ = snap.residual(&layout)?;
    let nb = layout.block_size();
    let off = |v| {
        layout
            .offset(VarClass::Structure(v))
            .expect("structure var")
    };
    let names = [
        ("hydro", StructVar::LnT, 0usize),
        ("tgrad", StructVar::LnRho, 1),
        ("radius", StructVar::LnR, 2),
        ("energy", StructVar::Lum, 3),
    ];
    println!("-- residual rows at the start state (mine converted to the frozen scaling; frozen EQU)");
    for (name, v, i) in names {
        let o = off(v);
        // Convert to the frozen scaling and sign: momentum and temperature
        // rows are the negatives of MESA's; MESA's energy row is
        // `(eps - dL/dm - ...) dt / e_start` (and 1e-6 times that at the
        // surface, `set_energy_eqn_scal`).
        let mine: Vec<f64> = rows
            .iter()
            .enumerate()
            .map(|(k, r)| match i {
                0 | 1 => -r[i],
                3 => {
                    let s = if k == 0 { 1e-6 } else { 1.0 };
                    -r[i] * phys.l_scale() / state.dm[k] * state.dt
                        / d.eos.e.val[k]
                        * s
                }
                _ => r[i],
            })
            .collect();
        let fz: Vec<f64> = (0..nz).map(|k| equ[k * nb + o]).collect();
        let rms = |x: &[f64]| {
            (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
        };
        let maxi = |x: &[f64]| {
            x.iter().enumerate().fold((0, 0.0_f64), |a, (k, v)| {
                if v.abs() > a.1 {
                    (k, v.abs())
                } else {
                    a
                }
            })
        };
        let (km, vm) = maxi(&mine);
        let (kf, vf) = maxi(&fz);
        println!(
            "{name:>8}: mine rms {:.3e} max {:.3e} @{km}; frozen rms {:.3e} max {:.3e} @{kf}",
            rms(&mine), vm, rms(&fz), vf
        );
        if i == 3 {
            // Outermost zone below which the energy rows agree to 1e-6.
            let edge = (0..nz).rev().find(|&k| {
                (mine[k] - fz[k]).abs() > 1e-6 * fz[k].abs().max(1e-12)
            });
            let bad = (0..nz)
                .filter(|&k| {
                    (mine[k] - fz[k]).abs() > 1e-6 * fz[k].abs().max(1e-12)
                })
                .count();
            let m = spyres_next_star::physics::face_masses(&state.dm);
            let q = edge.map_or(0.0, |k| m[k] / m[0]);
            println!("           energy rows agree to 1e-6 relative below zone {edge:?} (m/M = {q:.6}); {bad} zones differ");
        }
        for k in [1usize, 2, nz / 4, nz / 2, 3 * nz / 4, nz - 2, nz - 1] {
            println!(
                "           zone {k:4}: mine {:+.6e}  frozen {:+.6e}",
                mine[k], fz[k]
            );
        }
    }
    println!("l_scale {:.6e} erg/s", phys.l_scale());
    let lnuc: f64 = (0..nz).map(|k| state.dm[k] * net.eps_nuc.val[k]).sum();
    let lnuc_aux: f64 = (0..nz).map(|k| state.dm[k] * aux.eps_nuc[k]).sum();
    let lnu: f64 = (0..nz).map(|k| state.dm[k] * d.neu.eps_neu.val[k]).sum();
    let ls = spyres_next_star::consts::L_SUN;
    println!(
        "log10 sum(dm eps_nuc)/Lsun: mine {:.8} frozen-AUX {:.8}; log10 L_nu,thermal {:.4}; log10 L_surf {:.8}",
        Exact::log10(lnuc / ls), Exact::log10(lnuc_aux / ls), Exact::log10(lnu / ls), Exact::log10(state.lum[0] / ls)
    );
    Ok(())
}
