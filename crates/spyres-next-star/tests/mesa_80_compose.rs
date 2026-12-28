// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke, coupled-burning, and mass-conservation tests for `mesa_80.net` in
//! `spyres_next_star::compose` (`#2205`, Q2 PR A).

use std::sync::Arc;

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::ZoneNet;
use spyres_next_net::split_burn::{
    burn_cell, star_net_info, SplitBurnControls,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::compose::{Composer, SIZES};
use spyres_next_star::physics::abar_zbar;
use spyres_next_star::species::StarNetwork;

/// Three cells at `T = 2.0e7 K`, `rho = 80.0 g cm^-3` with hydrogen
/// `0.70, 0.60, 0.50` (`he4 = 0.98 - h1`) and CNO set by name, matching
/// `crates/spyres-next-star/tests/species.rs`.
fn burning_cells(net: &StarNetwork) -> State {
    let sp = &net.species;
    let nz = 3;
    let mut x = SpeciesMajor::zeros(sp.n(), nz);
    for k in 0..nz {
        #[allow(clippy::cast_precision_loss)]
        let h = 0.70 - 0.10 * k as f64;
        x.set(sp.h1, k, h);
        x.set(sp.he4, k, 0.98 - h);
        for (name, v) in [("c12", 3e-3), ("n14", 1e-3), ("o16", 1.6e-2)] {
            let i = sp.index(name).expect("CNO species in the network");
            x.set(i, k, v);
        }
    }
    State {
        dm: vec![1e30; nz],
        ln_rho: vec![Exact::ln(80.0); nz],
        ln_t: vec![Exact::ln(2.0e7); nz],
        ln_r: vec![Exact::ln(1e10); nz],
        lum: vec![1e33; nz],
        x,
        dt: 1.0,
        ..State::default()
    }
}

fn attach_oracle_eos(net: &StarNetwork, net_name: &str) {
    let sp_eos = spyres_next_micro::species_of_net(net_name).expect("species");
    net.attach_eos(&spyres_next_micro::OracleEos::new(
        sp_eos.iter().map(|s| s.chem_id).collect(),
    ));
}

#[test]
fn compose_sizes_includes_mesa_80() {
    assert!(SIZES.contains(&80), "SIZES={SIZES:?}");
}

#[test]
fn mesa_80_coupled_burn_conserves_mass_and_burns_hydrogen() {
    let net_name = "mesa_80.net";
    let net = Arc::new(StarNetwork::from_name(net_name).expect("mesa_80.net"));
    let sp = &net.species;
    assert_eq!(sp.n(), 80);
    attach_oracle_eos(&net, net_name);

    let start = burning_cells(&net);
    let mut state = start.clone();
    let mix = 1.0e20;
    let dt = 3.0e13;
    let composer = Composer::new(Arc::clone(&net), 0.01);
    let mut work = CostCounters::default();
    let measure = composer
        .advance::<Exact>(&mut state, &[0.0, mix, mix, 0.0], dt, &mut work)
        .expect("mesa_80.net coupled burn");
    assert!(
        measure.is_finite() && measure > 0.0,
        "burn measure {measure}"
    );

    let spread = |st: &State| st.x.get(sp.h1, 0) - st.x.get(sp.h1, 2);
    assert!(
        spread(&state).abs() < 1.0e-2 * spread(&start),
        "mixing: h1 spread {:e} from {:e}",
        spread(&state),
        spread(&start)
    );
    for k in 0..3 {
        let vals: Vec<f64> = (0..sp.n()).map(|i| state.x.get(i, k)).collect();
        assert!(
            vals.iter().all(|v| v.is_finite() && *v >= 0.0),
            "cell {k}: invalid mass fraction"
        );
        let sum: f64 = vals.iter().sum();
        assert!((sum - 1.0).abs() <= 1.0e-12, "cell {k}: sum={sum:.17e}");
    }

    let mass = |st: &State, i: usize| -> f64 {
        (0..3).map(|k| st.dm[k] * st.x.get(i, k)).sum()
    };
    assert!(mass(&state, sp.h1) < mass(&start, sp.h1));
    assert!(mass(&state, sp.he4) > mass(&start, sp.he4));

    let x_vec: Vec<f64> = (0..sp.n()).map(|i| state.x.get(i, 0)).collect();
    let (abar, zbar) = abar_zbar(sp, &state.x, 0);
    let eta = net.eta_of(&state).expect("eta_of")[0];
    let mut ws = net.network().workspace();
    let mut out = ZoneNet::default();
    net.network()
        .eval_zone::<Exact>(
            &mut ws,
            &x_vec,
            state.ln_rho[0],
            state.ln_t[0],
            abar,
            zbar,
            eta,
            &mut out,
        )
        .expect("mesa_80.net eval_zone");
    assert!(
        out.eps_nuc.is_finite() && out.eps_nuc > 0.0,
        "eps_nuc={}",
        out.eps_nuc
    );
}

#[test]
fn mesa_80_hot_oxygen_silicon_single_zone_burn_conserves_mass() {
    let net_name = "mesa_80.net";
    let net = Arc::new(StarNetwork::from_name(net_name).expect("mesa_80.net"));
    let sp = &net.species;
    assert_eq!(sp.n(), 80);
    attach_oracle_eos(&net, net_name);

    let mut x = vec![0.0_f64; sp.n()];
    for (name, frac) in [
        ("o16", 0.50_f64),
        ("si28", 0.35),
        ("s32", 0.14),
        ("he4", 0.01),
    ] {
        let idx = sp
            .index(name)
            .unwrap_or_else(|| panic!("{name} missing from mesa_80.net"));
        x[idx] = frac;
    }

    let ln_rho = Exact::ln(1.0e6);
    let ln_t = Exact::ln(1.5e9);
    // Stiff one-zone ODE integrator MESA uses for `T >= 1e9 K` in
    // `split_burn_big_net` (`tests/split_burn_oracle.rs`).
    let g = star_net_info(net.network(), [-1.0, -1.0], 1.0e-7, 3.0e9);
    let ctl = SplitBurnControls {
        eps: 1.0e-12,
        odescal: 1.0e-12,
        max_steps: 500,
    };
    let out = burn_cell(
        &g,
        net.network().rate_factors(),
        &x,
        ln_t,
        ln_rho,
        1.0e-2,
        &ctl,
    )
    .expect("mesa_80.net hot O/Si single-zone split burn");

    assert_eq!(out.x_end.len(), 80);
    assert!(
        out.x_end.iter().all(|v| v.is_finite() && *v >= -1.0e-15),
        "invalid mass fraction in hot O/Si split burn"
    );
    let sum: f64 = out.x_end.iter().sum();
    assert!((sum - 1.0).abs() <= 1.0e-12, "sum={sum:.17e}");
    assert!(
        out.avg_eps_nuc.is_finite(),
        "avg_eps_nuc={}",
        out.avg_eps_nuc
    );
}
