// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle of the `approx21` network's weak rates at the equation of
//! state's degeneracy (`#2205`). MESA passes `s% eta(k)` with its `T` and
//! `rho` partials to the network (`star/private/net.f90:249`), and
//! `approx21_weak_rates` evaluates the free-nucleon captures `rpen`,
//! `rnep` at it (`net/private/net_approx21.f90:302`). On hot cells of the
//! 20M part-7 starting model, at the density and temperature of MESA's
//! first solver call, the compiled network with MESA's semantics and the
//! EOS `eta` is compared with the frozen `eval_net` given the same `eta`,
//! within the rounding bound of the `approx21` contract (`2e-14` of the
//! gross flux, `spyres-next-net/tests/a21_contract.rs`).
//!
//! Without `eta` the misses fall on free neutrons and protons, and on
//! He3 at the centre, all at abundances near the floor. At cell 1299
//! (`eta = -2.40`) `dX/dt` of `neut` and `prot` misses by 0.94 of a gross
//! flux of 1.7e-37 per second at `X = 1e-30`, equal and opposite, as the
//! weak captures alone give; at cell 1528 `prot` misses by 2.5e-3 at
//! `X = 3.4e-14`; at the centre He3 by 1.4e-3 at `X = 3.3e-30`.
//!
//! Inputs: `SPYRES_SPLIT_CAPTURE` (the capture directory) and
//! `SPYRES_SPLIT_MOD` (the `.mod` file, in the case's work directory).

use std::path::{Path, PathBuf};

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_eos::I_ETA;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NetWorkOutputs,
    Quad, NUM_RVS,
};
use spyres_next_eos::FastEos;
use spyres_next_net::a21::{A21Balance, Semantics};
use spyres_next_net::a21net::A21Net;
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::star_net_info;
use spyres_next_num::{Exact, MathPolicy as _};
use spyres_next_star::run::load_start_for;
use spyres_next_star::species::Species;
use spyres_rates::ScreeningMode;

const NET: &str = "approx21_cr60_plus_co56.net";
/// The case's special rates (`inlist_common:31-38`).
const SPECIAL: [(&str, &str); 2] = [
    ("r_c12_ag_o16", "c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
    ("r_he4_he4_he4_to_c12", "r_he4_he4_he4_to_c12_cf88.txt"),
];
/// The `approx21` contract's bound, relative to the gross flux.
const BOUND: f64 = 2e-14;

fn input(var: &str) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(var) {
        return Some(PathBuf::from(v));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(skip, "{var} unset (SPYRES_REQUIRE_ZERO_SKIPS=0 to skip)");
    println!("SKIPPED: {var} unset");
    None
}

fn network(dir: &Path) -> CompiledNetwork {
    let files: Vec<(String, String)> = SPECIAL
        .iter()
        .map(|(r, f)| ((*r).to_owned(), (*f).to_owned()))
        .collect();
    let mut net = CompiledNetwork::from_name_with_table_files(
        NET,
        &files,
        Some(dir),
        A21Balance::default(),
    )
    .unwrap();
    let factors: Vec<(String, f64)> =
        files.into_iter().map(|(r, _)| (r, 1.0)).collect();
    net.set_special_rate_factors(&factors).unwrap();
    net
}

/// One cell: mass fractions, `log10 T`, `log10 rho` and the EOS `eta`
/// with its partials `[eta, d/d ln rho, d/d ln T]`.
struct Cell {
    k: usize,
    x: Vec<f64>,
    lt: f64,
    lr: f64,
    eta: [f64; 3],
}

/// `eps_nuc`, `dX/dt` and `d(dX/dt)/dX` of the frozen evaluation.
fn frozen(
    g: &NetGeneralInfo,
    c: &Cell,
    rf: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &c.x,
        false,
    )
    .unwrap();
    let (t, rho) = (Exact::pow(10.0, c.lt), Exact::pow(10.0, c.lr));
    with_thread_local_work(g, |w| {
        let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
        let r = eval_net_with_work(
            g,
            w,
            &mut dydt[..g.num_isos],
            false,
            &c.x,
            t,
            c.lt,
            rho,
            c.lr,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            c.eta[0],
            c.eta[2],
            c.eta[1],
            rf,
            1.0,
            ScreeningMode::Chugunov,
            g.use_3a_fl87,
            false,
        )
        .expect("frozen");
        let NetWorkOutputs::DirectCgs {
            dxdt, d_dxdt_dx, ..
        } = w.outputs()
        else {
            panic!("molar outputs")
        };
        (r.0, dxdt.to_vec(), d_dxdt_dx.unwrap().to_vec())
    })
}

#[test]
fn approx21_weak_rates_at_the_eos_eta_match_the_frozen_network_at_hot_cells() {
    let (Some(cap), Some(modf)) =
        (input("SPYRES_SPLIT_CAPTURE"), input("SPYRES_SPLIT_MOD"))
    else {
        return;
    };
    let sp = Species::of_net_name(NET).unwrap();
    let call = load_start_for(&cap, 2099, &sp).unwrap();
    let net = network(modf.parent().unwrap());
    let g = star_net_info(&net, [-1.0, -1.0], 1e-7, 3e9);
    let rf = net.rate_factors().to_vec();
    let eos = FastEos::new(g.chem_id.clone()).unwrap();
    let (nz, ns) = (call.n_zones(), call.x.n_species());
    let ln10 = core::f64::consts::LN_10;
    let cell = |k: usize| {
        let x: Vec<f64> = (0..ns).map(|s| call.x.get(s, k)).collect();
        let z = eos.eval_zone(call.ln_rho[k], call.ln_t[k], &x, k).unwrap();
        Cell {
            k,
            lt: call.ln_t[k] / ln10,
            lr: call.ln_rho[k] / ln10,
            eta: [z.res[I_ETA], z.d_dlnd[I_ETA], z.d_dln_t[I_ETA]],
            x,
        }
    };
    // The centre (largest `eta`), the split-burned cells (T >= 1e9 K) of
    // smallest and of nearly zero `eta`, and the coolest cell above 3e9 K.
    let hot: Vec<Cell> = (0..nz)
        .filter(|&k| Exact::exp(call.ln_t[k]) >= 1e9)
        .map(cell)
        .collect();
    let lowest = |f: &dyn Fn(&Cell) -> f64| {
        hot.iter().min_by(|a, b| f(a).total_cmp(&f(b))).unwrap().k
    };
    let warm = (0..nz)
        .filter(|&k| Exact::exp(call.ln_t[k]) > 3e9)
        .min_by(|&a, &b| call.ln_t[a].total_cmp(&call.ln_t[b]))
        .unwrap();
    let picks = [
        nz - 1,
        lowest(&|c| c.eta[0]),
        lowest(&|c| c.eta[0].abs()),
        warm,
    ];
    let a21 = A21Net::compile_with::<Exact>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let mut ws = a21.workspace();
    let mut moved = 0;
    for &k in &picks {
        let c = cell(k);
        let (fe, fdx, fjac) = frozen(&g, &c, &rf);
        let comp = get_composition_info(
            NuclideCatalog::builtin_ref(),
            &g.chem_id,
            &c.x,
            false,
        )
        .unwrap();
        let (t, rho) = (Exact::pow(10.0, c.lt), Exact::pow(10.0, c.lr));
        let run = |ws: &mut _, eta| {
            a21.eval::<Exact>(
                ws, &c.x, t, c.lt, rho, comp.abar, comp.zbar, comp.ye, eta, &rf,
            )
            .unwrap();
        };
        run(&mut ws, [0.0; 3]);
        let dx_zero = ws.dxdt.clone();
        run(&mut ws, c.eta);
        moved += usize::from(
            dx_zero
                .iter()
                .zip(&ws.dxdt)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
        );
        let (gsp, ge) = a21.gross(&ws, t);
        let rel =
            |a: f64, b: f64, sc: f64| (a - b).abs() / sc.max(f64::MIN_POSITIVE);
        let jmax = fjac.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let e = [
            rel(ws.eps_nuc, fe, ge.max(fe.abs())),
            (0..ns)
                .map(|i| rel(ws.dxdt[i], fdx[i], gsp[i].max(fdx[i].abs())))
                .fold(0.0, f64::max),
            (0..ns * ns)
                .map(|j| rel(ws.d_dxdt_dx[j], fjac[j], jmax))
                .fold(0.0, f64::max),
        ];
        // What `eta = 0` (the earlier input) missed by, on the same scale.
        let zero = (0..ns)
            .map(|i| rel(dx_zero[i], fdx[i], gsp[i].max(fdx[i].abs())))
            .fold(0.0, f64::max);
        println!("cell {k}: with eta = 0, dX/dt differs by {zero:.1e}");
        for i in 0..ns {
            let r = rel(dx_zero[i], fdx[i], gsp[i].max(fdx[i].abs()));
            if r > 1e-3 {
                println!(
                    "cell {k}:   species {i}: eta=0 {:.3e} frozen {:.3e} gross {:.3e} x {:.3e} rel {r:.2e}",
                    dx_zero[i], fdx[i], gsp[i], c.x[i]
                );
            }
        }
        println!(
            "cell {k}: log T {:.4} log rho {:.4} eta {:.4} (d/dlnrho {:.3}, d/dlnT {:.3}); eps {:.1e} dX/dt {:.1e} Jacobian {:.1e}",
            c.lt, c.lr, c.eta[0], c.eta[1], c.eta[2], e[0], e[1], e[2]
        );
        for (q, v) in ["eps", "dX/dt", "Jacobian"].iter().zip(e) {
            assert!(v < BOUND, "cell {k}: {q} differs by {v:e}");
        }
    }
    assert_eq!(
        moved,
        picks.len(),
        "eta must change the rates at every cell"
    );
}
