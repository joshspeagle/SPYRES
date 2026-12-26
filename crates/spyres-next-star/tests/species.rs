// SPDX-License-Identifier: GPL-3.0-or-later
//! Species from the network (`#2228`): networks other than `basic.net`
//! either run the composition solve with every species found by name, or
//! are refused with an error that says why.

use std::sync::Arc;

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::compose::{Composer, SIZES};
use spyres_next_star::run::Micro;
use spyres_next_star::species::StarNetwork;
use spyres_next_star::StarConfig;

/// Three cells at `T = 2e7 K`, `rho = 80 g cm^-3` with hydrogen
/// `0.70, 0.60, 0.50` (helium-4 the rest of `0.98`) and the metals of
/// `net` set by name; species the recipe does not name start at zero.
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

/// The composition solve over `dt` (s) with mixing `mix` (g/s) across both
/// inner faces, on `net_name` with `n` species. With `mix = 1e20` (`mix
/// dt / dm = 3e3` at `dt = 3e13`) the three cells must end well mixed.
fn coupled_step_burns_hydrogen_found_by_name(
    net_name: &str,
    n: usize,
    mix: f64,
    dt: f64,
) {
    let net = Arc::new(StarNetwork::from_name(net_name).expect("network"));
    let sp = &net.species;
    assert_eq!(sp.n(), n);
    assert_eq!(sp.names()[sp.h1], "h1");
    assert_eq!(sp.names()[sp.he4], "he4");
    assert_eq!((sp.a()[sp.h1], sp.a()[sp.he4]), (1.0, 4.0));
    // `approx21` nets read the EOS degeneracy for their weak rates (#2205).
    let sp_eos = spyres_next_micro::species_of_net(net_name).expect("species");
    net.attach_eos(&spyres_next_micro::OracleEos::new(
        sp_eos.iter().map(|s| s.chem_id).collect(),
    ));
    let start = burning_cells(&net);
    let mut s = start.clone();
    let c = Composer::new(Arc::clone(&net), 0.01);
    let mut work = CostCounters::default();
    let measure = c
        .advance::<Exact>(&mut s, &[0.0, mix, mix, 0.0], dt, &mut work)
        .expect("composition solve");
    assert!(
        measure.is_finite() && measure > 0.0,
        "burn measure {measure}"
    );
    let spread = |st: &State| st.x.get(sp.h1, 0) - st.x.get(sp.h1, 2);
    assert!(
        mix * dt / 1e30 < 1.0 || spread(&s).abs() < 1e-2 * spread(&start),
        "mixing: h1 spread {:e} from {:e}",
        spread(&s),
        spread(&start)
    );
    for k in 0..3 {
        let x: Vec<f64> = (0..n).map(|i| s.x.get(i, k)).collect();
        assert!(x.iter().all(|v| *v >= 0.0), "cell {k}: {x:?}");
        assert!((x.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "cell {k}");
    }
    // Hydrogen burns to helium-4 over the step: the star mass of each.
    let mass = |st: &State, i: usize| -> f64 {
        (0..3).map(|k| st.dm[k] * st.x.get(i, k)).sum()
    };
    assert!(mass(&s, sp.h1) < mass(&start, sp.h1));
    assert!(mass(&s, sp.he4) > mass(&start, sp.he4));
}

#[test]
fn coupled_step_on_18_species_agb_net_burns_h1_at_its_own_index() {
    coupled_step_burns_hydrogen_found_by_name("agb.net", 18, 1e20, 3e13);
}

#[test]
fn coupled_step_on_22_species_approx21_cr60_burns_h1_at_its_own_index() {
    // The strong mixing of the 18-species case; it converges with the
    // he3(a,g) flux counted once in the He4 equation (the default, `#526`).
    coupled_step_burns_hydrogen_found_by_name(
        "approx21_cr60_plus_co56.net",
        22,
        1e20,
        3e13,
    );
}

#[test]
fn microphysics_for_a_23_species_network_is_refused_naming_the_sizes() {
    assert!(!SIZES.contains(&23));
    let cfg = StarConfig::new("cno_extras_o18_to_mg26.net", 0.02, 1.89);
    let e = Micro::new(&cfg).expect_err("23 species is not compiled");
    let msg = format!("{e:?}");
    assert!(
        msg.contains("23 species") && msg.contains("compiled"),
        "{msg}"
    );
}

#[test]
fn composer_refuses_a_state_with_another_species_count() {
    let net = Arc::new(StarNetwork::from_name("basic.net").expect("network"));
    let mut s = burning_cells(&net);
    s.x = SpeciesMajor::zeros(10, 3);
    let c = Composer::new(net, 0.01);
    let e = c
        .advance::<Exact>(&mut s, &[0.0; 4], 1e10, &mut CostCounters::default())
        .expect_err("10 species in the state, 8 in the network");
    assert!(format!("{e:?}").contains("10 species"), "{e:?}");
}

#[test]
fn the_star_sets_the_networks_strong_rate_cut_from_its_settings_with_mesas_default_off(
) {
    // MESA's star passes net_logTcut_lo/lim unconditionally
    // (star/private/net.f90:741); the defaults -1 turn the cut off.
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    assert_eq!(cfg.net_log_tcut, [-1.0, -1.0]);
    let micro = Micro::new(&cfg).expect("micro");
    assert_eq!(micro.net.log_tcut(), (-1.0, -1.0));
    assert_eq!(
        StarNetwork::from_name("basic.net").expect("net").log_tcut(),
        (-1.0, -1.0)
    );
    cfg.net_log_tcut = [6.0, 6.1];
    let micro = Micro::new(&cfg).expect("micro");
    assert_eq!(micro.net.log_tcut(), (6.0, 6.1));
}
