// SPDX-License-Identifier: GPL-3.0-or-later
//! Networks with paired forward/reverse REACLIB reactions (`#2205`): the
//! compiled evaluation agrees with the frozen `net_get`, which evaluates
//! each pair with `get_basic_*` or `get_general_*`
//! (`net/private/net_derivs.f90:117-163`), on hot states where the reverse
//! rates matter. `sagb_NeNa_MgAl.net` holds two (alpha, gamma) pairs,
//! `co_burn_extras.net` four and the triple-alpha `1 <-> 1` pair, and
//! `mesa_80.net` every kind. The frozen sums are in quadruple precision and
//! ours in `f64`, so a pair's net flux `b_f - b_r` differs by rounding of
//! the gross flux: the bound is `1e-13` of each species' gross flux (and of
//! the largest Jacobian entry, and of the gross energy).
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::{net_get, NetGeneralInfo, ReaclibKind};
use spyres_next_net::math::PolyFast;
use spyres_next_net::net::CompiledNet;
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

/// The bound, relative to the gross flux (see the module doc).
const BOUND: f64 = 1e-13;

/// Mass fractions over the network's species: equal shares with the
/// named species (where present) weighted up, normalised.
fn composition(g: &NetGeneralInfo, heavy: &[(&str, f64)]) -> Vec<f64> {
    let cat = NuclideCatalog::builtin_ref();
    let mut x: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&cid| {
            let name = &cat.get_by_id(cid).expect("nuclide").name;
            heavy
                .iter()
                .find(|(n, _)| n == name)
                .map_or(1e-3, |(_, w)| *w)
        })
        .collect();
    let s: f64 = x.iter().sum();
    for v in &mut x {
        *v /= s;
    }
    x
}

fn check(net: &str, heavy: &[(&str, f64)], lts: &[f64], lrs: &[f64]) {
    let def = NetGeneralInfo::from_name(net).expect("network");
    let pairs = (0..def.num_reactions)
        .filter(|&i| def.reaction_reaclib_kind[i] != ReaclibKind::Other)
        .count();
    assert!(pairs > 0, "{net}: no paired reactions");
    let cn = CompiledNet::compile::<PolyFast>(&def).expect("compile");
    let mut ws = cn.workspace();
    let xs = composition(&def, heavy);
    let ni = def.num_isos;
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &def.chem_id,
        &xs,
        true,
    )
    .unwrap();
    let rf = vec![1.0; def.num_reactions];
    let mut worst = [0.0_f64; 5];
    for &lt in lts {
        for &lr in lrs {
            let (temp, rho) = (Exact::pow(10.0, lt), Exact::pow(10.0, lr));
            let fro = net_get(
                &def,
                false,
                &xs,
                temp,
                lt,
                rho,
                lr,
                comp.abar,
                comp.zbar,
                comp.z2bar,
                comp.ye,
                0.0,
                0.0,
                0.0,
                &rf,
                1.0,
                ScreeningMode::Chugunov,
            )
            .unwrap();
            cn.eval::<PolyFast>(
                &mut ws, &xs, temp, lt, rho, lr, comp.abar, comp.zbar,
                comp.z2bar, comp.ye, [0.0; 3], &rf,
            )
            .unwrap();
            let gross = cn.gross_flux(&ws);
            let rel = |a: f64, b: f64, sc: f64| {
                (a - b).abs() / sc.max(b.abs()).max(f64::MIN_POSITIVE)
            };
            let fdx = fro.dxdt.unwrap();
            let (fdt, fdr) = (fro.d_dxdt_dt.unwrap(), fro.d_dxdt_drho.unwrap());
            let fjac = fro.d_dxdt_dx.unwrap();
            let fcats = fro.eps_nuc_categories.unwrap();
            let ge: f64 = fcats.iter().map(|c| c.abs()).sum();
            let jmax = fjac.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut err = [
                rel(ws.out.eps_nuc, fro.eps_nuc.unwrap(), ge),
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            for i in 0..ni {
                err[1] = err[1].max(rel(ws.out.dxdt[i], fdx[i], gross[i]));
                // The T and rho partials on the scale of the same flux:
                // the rates' logarithmic derivatives are of order ten.
                err[2] = err[2].max(rel(
                    ws.out.d_dxdt_dt[i] * temp,
                    fdt[i] * temp,
                    gross[i] * 1e2,
                ));
                err[3] = err[3].max(rel(
                    ws.out.d_dxdt_drho[i] * rho,
                    fdr[i] * rho,
                    gross[i] * 1e2,
                ));
            }
            for j in 0..ni * ni {
                err[4] = err[4].max(rel(ws.out.d_dxdt_dx[j], fjac[j], jmax));
            }
            for (w, v) in worst.iter_mut().zip(err) {
                *w = w.max(v);
            }
        }
    }
    println!(
        "{net} ({pairs} paired reactions, {ni} species): worst eps {:.1e}, dX/dt {:.1e}, d/dlnT {:.1e}, d/dlnrho {:.1e}, Jacobian {:.1e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
    for (q, v) in ["eps", "dX/dt", "d/dlnT", "d/dlnrho", "Jacobian"]
        .iter()
        .zip(worst)
    {
        assert!(v < BOUND, "{net}: {q} differs by {v:e}");
    }
}

#[test]
fn sagb_nena_mgal_net_with_paired_alpha_captures_matches_the_frozen_network() {
    check(
        "sagb_NeNa_MgAl.net",
        &[("o16", 0.5), ("ne20", 0.3), ("mg24", 0.1), ("he4", 0.01)],
        &[8.6, 9.0, 9.3, 9.5],
        &[5.0, 6.5, 8.0],
    );
}

#[test]
fn co_burn_extras_net_with_paired_alpha_captures_and_triple_alpha_matches_the_frozen_network(
) {
    check(
        "co_burn_extras.net",
        &[("c12", 0.4), ("o16", 0.5), ("he4", 0.02), ("ne20", 0.05)],
        &[8.2, 8.7, 9.2, 9.5],
        &[3.0, 5.0, 7.0],
    );
}

#[test]
fn mesa_80_net_with_every_paired_kind_matches_the_frozen_network() {
    check(
        "mesa_80.net",
        &[("si28", 0.4), ("s32", 0.2), ("o16", 0.1), ("he4", 0.01)],
        &[8.5, 9.0, 9.5],
        &[4.0, 6.0, 8.0],
    );
}
