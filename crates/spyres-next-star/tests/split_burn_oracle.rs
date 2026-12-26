// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact oracles of MESA's operator-split burn (`#2205`), on the 20M part-7
//! starting model (`standard_lgTmax.mod`, MESA's state at the start of its
//! first step) burned over that step (811 s) at fixed density and
//! temperature, in every cell with `T_start >= op_split_burn_min_T = 1e9 K`
//! (`inlist_to_cc:26`):
//! - the composition against what MESA hands its first solver call of the
//!   step (the capture `p1_states`, whose `start_state` is after the split
//!   burn), after MESA's `check1_chem` at solver entry;
//! - the composition and `burn_avg_epsnuc` against the frozen
//!   `op_split_burn_zones` called directly on the same model.
//!
//! Inputs: `SPYRES_SPLIT_CAPTURE` (the capture directory) and
//! `SPYRES_SPLIT_MOD` (the `.mod` file, in the case's work directory).

use std::path::{Path, PathBuf};

use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::{
    burn_cell, star_net_info, SplitBurnControls,
};
use spyres_next_num::{Exact, MathPolicy as _};
use spyres_next_star::init_mod::{load_mod_file, StartOverrides};
use spyres_next_star::run::load_start_for;
use spyres_next_star::species::Species;

const NET: &str = "approx21_cr60_plus_co56.net";
/// MESA's `dt` of model 2099 (the capture's `CALL` record, hex
/// `4089588E6A4CA338`).
const DT: f64 = 811.069_538_687_449_5;
/// `op_split_burn_min_T` (`inlist_to_cc:26`).
const MIN_T: f64 = 1e9;
/// `op_split_burn_eps`, `op_split_burn_odescal` (`inlist_common:348-349`),
/// `burn_steps_hard_limit` (`:347`).
const CTL: SplitBurnControls = SplitBurnControls {
    eps: 1e-5,
    odescal: 1e-5,
    max_steps: 250,
};
/// The case's special rates (`inlist_common:31-38`).
const SPECIAL: [(&str, &str); 2] = [
    ("r_c12_ag_o16", "c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
    ("r_he4_he4_he4_to_c12", "r_he4_he4_he4_to_c12_cf88.txt"),
];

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

/// The case's network, with its special rate tables read from the work
/// directory first, as MESA does.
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

/// MESA's `check1_chem` at the solver's first call
/// (`star/private/solver_support.f90:1421-1475`, `xa_clip_limit = 1d-99`).
fn check1_chem(x: &mut [f64]) {
    for v in x.iter_mut() {
        *v = 0.0_f64.max(1.0_f64.min(*v));
    }
    let sum: f64 = x.iter().sum();
    if (sum - 1.0).abs() > 1e-12 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
    for v in x.iter_mut() {
        if *v < 1e-99 {
            *v = 0.0;
        }
    }
}

#[test]
fn the_split_burn_of_the_starting_model_gives_the_composition_of_mesas_first_solver_call(
) {
    let (Some(cap), Some(modf)) =
        (input("SPYRES_SPLIT_CAPTURE"), input("SPYRES_SPLIT_MOD"))
    else {
        return;
    };
    let sp = Species::of_net_name(NET).unwrap();
    let start = load_mod_file(&modf, &sp, &StartOverrides::default())
        .unwrap()
        .state;
    let call = load_start_for(&cap, 2099, &sp).unwrap();
    let net = network(modf.parent().unwrap());
    // MESA's star defaults: no strong-rate cut, fake factor 1e-7 above
    // 3e9 K (`controls.defaults:6790, 6801, 8245-8246`).
    let g = star_net_info(&net, [-1.0, -1.0], 1e-7, 3e9);
    let (nz, ns) = (start.n_zones(), start.x.n_species());
    assert_eq!(call.n_zones(), nz);
    let (mut hot, mut exact, mut cool_differ) = (0, 0, 0);
    let mut worst = (0.0_f64, 0usize, 0usize);
    for k in 0..nz {
        let mesa = |s: usize| call.x.get(s, k).to_bits();
        if Exact::exp(start.ln_t[k]) < MIN_T {
            if (0..ns).any(|s| start.x.get(s, k).to_bits() != mesa(s)) {
                cool_differ += 1;
            }
            continue;
        }
        hot += 1;
        let x: Vec<f64> = (0..ns).map(|s| start.x.get(s, k)).collect();
        // MESA burns at the call's `lnd` (rho set to dm/dV before the
        // step, `evolve.f90:1854-1857`) and `lnT`
        // (`struct_burn_mix.f90:1083-1084`).
        let mut out = burn_cell(
            &g,
            net.rate_factors(),
            &x,
            call.ln_t[k],
            call.ln_rho[k],
            DT,
            &CTL,
        )
        .unwrap();
        check1_chem(&mut out.x_end);
        for s in 0..ns {
            let d = (out.x_end[s] - call.x.get(s, k)).abs();
            if d > worst.0 {
                worst = (d, k, s);
            }
        }
        exact +=
            usize::from((0..ns).all(|s| out.x_end[s].to_bits() == mesa(s)));
    }
    println!(
        "hot cells {hot}, bit-identical {exact}; worst |dX| {:.3e} at cell {} species {}; cool cells whose X differ {cool_differ}",
        worst.0, worst.1, worst.2
    );
    assert_eq!(hot, 506, "the hot cells of model 2099");
    assert_eq!(cool_differ, 0, "cool cells must not burn");
    assert_eq!(exact, hot, "every hot cell bit-identical to MESA");
}

#[test]
fn the_split_burn_gives_the_frozen_routines_composition_and_burn_avg_epsnuc() {
    use spyres_star::controls::star_job::StarJobControls;
    use spyres_star::controls::StarControls;
    let (Some(cap), Some(modf)) =
        (input("SPYRES_SPLIT_CAPTURE"), input("SPYRES_SPLIT_MOD"))
    else {
        return;
    };
    let sp = Species::of_net_name(NET).unwrap();
    let call = load_start_for(&cap, 2099, &sp).unwrap();
    let dir = modf.parent().unwrap();
    let text = std::fs::read_to_string(&modf).unwrap();
    let mut sc = StarControls::default();
    sc.zbase = 0.0142;
    sc.op_split_burn = true;
    sc.op_split_burn_min_t = MIN_T;
    sc.op_split_burn_eps = CTL.eps;
    sc.op_split_burn_odescal = CTL.odescal;
    sc.burn_steps_hard_limit = CTL.max_steps;
    let mut job = StarJobControls::default();
    NET.clone_into(&mut job.net_name);
    job.num_special_rate_factors = SPECIAL.len();
    job.reaction_for_special_factor =
        SPECIAL.iter().map(|(r, _)| (*r).to_owned()).collect();
    job.special_rate_factor = vec![1.0; SPECIAL.len()];
    job.filename_of_special_rate =
        SPECIAL.iter().map(|(_, f)| (*f).to_owned()).collect();
    let mut m = spyres_star::io::model_io::do_read_saved_model(
        &text,
        sc,
        job,
        Some(dir),
    )
    .unwrap();
    let (nz, ns) = (m.nz, m.species);
    m.lnd[..nz].copy_from_slice(&call.ln_rho);
    spyres_star::micro::micro::set_basic_vars(&mut m).unwrap();
    spyres_star::micro::micro::do_eos(&mut m).unwrap();
    m.ln_t_start = m.ln_t.clone();
    m.save_start_values().unwrap();
    let x0 = m.xa.clone();
    spyres_star::evolve::struct_burn_mix::op_split_burn_zones(&mut m, DT)
        .unwrap();
    let net = network(dir);
    let g = star_net_info(&net, [-1.0, -1.0], 1e-7, 3e9);
    let (mut hot, mut x_exact, mut eps_exact) = (0, 0, 0);
    for k in 0..nz {
        if Exact::exp(m.ln_t_start[k]) < MIN_T {
            continue;
        }
        hot += 1;
        let o = burn_cell(
            &g,
            net.rate_factors(),
            &x0[k * ns..(k + 1) * ns],
            m.ln_t[k],
            m.lnd[k],
            DT,
            &CTL,
        )
        .unwrap();
        let frozen = &m.xa[k * ns..(k + 1) * ns];
        x_exact += usize::from(
            o.x_end
                .iter()
                .zip(frozen)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
        eps_exact += usize::from(
            o.avg_eps_nuc.to_bits() == m.aux.burn_avg_epsnuc[k].to_bits(),
        );
        assert_eq!(o.accepted, m.aux.burn_num_iters[k], "cell {k}");
    }
    println!(
        "hot {hot}: X bit-identical {x_exact}, burn_avg_epsnuc bit-identical {eps_exact}"
    );
    assert_eq!(hot, 506);
    assert_eq!(x_exact, hot);
    assert_eq!(eps_exact, hot);
}
