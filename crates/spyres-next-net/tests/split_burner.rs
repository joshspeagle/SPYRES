//! The compiled split burn ([`SplitBurner`], `#2205`) against the frozen
//! port of MESA's `burn_1_zone` ([`burn_cell`]) on the same cell: a carbon
//! burning cell on `sagb_NeNa_MgAl.net`, which reads no degeneracy, and a
//! silicon burning cell on `approx21_cr60_plus_co56.net`, whose weak rates
//! read it.
//!
//! Both burns integrate the same equations with the same integrator, so
//! at a tight tolerance (`eps = odescal = 1e-10`) they agree to the
//! integration error, bounded here by `1e-9` in every mass fraction and
//! `1e-6` relative in `burn_avg_epsnuc` (a tolerance of `1e-10` per step on
//! `Y` scaled by `max(Y, odescal)`, summed over at most a few thousand
//! steps). The degeneracy of the `approx21` cell follows its electron
//! fraction to first order between equation-of-state calls, an error of
//! order `(d eta/d ln Ye) (Delta ln Ye)^2 / 2` that the bound covers while
//! `|Delta ln Ye| <= 1e-2`.
use std::sync::Arc;

use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::{
    burn_cell, star_net_info, SplitBurnControls, SplitBurner,
};

const TIGHT: SplitBurnControls = SplitBurnControls {
    eps: 1e-10,
    odescal: 1e-10,
    max_steps: 20_000,
};

/// A run's controls: `op_split_burn_eps`, `op_split_burn_odescal` and
/// `burn_steps_hard_limit` of `20M_pre_ms_to_core_collapse`
/// (`inlist_common:347-349`).
const RUN: SplitBurnControls = SplitBurnControls {
    eps: 1e-5,
    odescal: 1e-5,
    max_steps: 250,
};

struct Cell {
    net: &'static str,
    ln_t: f64,
    ln_rho: f64,
    dt: f64,
    x: &'static [(&'static str, f64)],
}

/// A carbon burning cell (`T = 7.1e8 K`, `rho = 1.9e6 g cm^-3`) over one
/// step of `cburn_inward` (`2.7e9 s`).
const CARBON: Cell = Cell {
    net: "sagb_NeNa_MgAl.net",
    ln_t: 20.387_552_264_242_19,
    ln_rho: 14.435_549_305_573_137,
    dt: 2.704_026_136_334_970_5e9,
    x: &[
        ("c12", 0.26),
        ("o16", 0.65),
        ("ne20", 0.05),
        ("na23", 0.01),
        ("mg24", 0.03),
    ],
};

/// A silicon burning cell (`T = 3.3e9 K`, `rho = 6e7 g cm^-3`) over
/// `100 s`.
const SILICON: Cell = Cell {
    net: "approx21_cr60_plus_co56.net",
    ln_t: 21.917,
    ln_rho: 17.91,
    dt: 100.0,
    x: &[
        ("o16", 0.05),
        ("si28", 0.5),
        ("s32", 0.25),
        ("ar36", 0.05),
        ("ca40", 0.05),
        ("fe54", 0.05),
        ("ni56", 0.05),
    ],
};

fn setup(c: &Cell) -> (Arc<CompiledNetwork>, Vec<f64>) {
    let net = Arc::new(CompiledNetwork::from_name(c.net).unwrap());
    let mut x = vec![0.0; net.n_species()];
    for (name, v) in c.x {
        let i = net
            .species()
            .iter()
            .position(|s| s.name == *name)
            .unwrap_or_else(|| panic!("{name} not in {}", c.net));
        x[i] = *v;
    }
    (net, x)
}

/// Largest mass-fraction difference and relative `burn_avg_epsnuc`
/// difference of the burner (from `h0`) and the frozen burn.
fn compare(
    c: &Cell,
    ctl: &SplitBurnControls,
    h0: Option<f64>,
) -> (f64, f64, spyres_next_net::split_burn::BurnedCell) {
    let (net, x) = setup(c);
    let (lo, lim) = net.log_tcut();
    let (ff, min_t) = net.fe56ec();
    let g = star_net_info(&net, [lo, lim], ff, min_t);
    let frozen =
        burn_cell(&g, net.rate_factors(), &x, c.ln_t, c.ln_rho, c.dt, ctl)
            .unwrap();
    let burner = SplitBurner::new(Arc::clone(&net)).unwrap();
    let ours = burner.burn(&x, c.ln_t, c.ln_rho, c.dt, ctl, h0).unwrap();
    let dx = frozen
        .x_end
        .iter()
        .zip(&ours.cell.x_end)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let de = ((ours.cell.avg_eps_nuc - frozen.avg_eps_nuc)
        / frozen.avg_eps_nuc)
        .abs();
    println!(
        "{}: frozen steps {} eps {:e}; burner steps {} eps {:e} evals {:?} \
         eos {} max|dlnYe| {:e}; |dX| {dx:e} rel deps {de:e}",
        c.net,
        frozen.accepted,
        frozen.avg_eps_nuc,
        ours.cell.accepted,
        ours.cell.avg_eps_nuc,
        ours.evals,
        ours.eos_calls,
        ours.max_dln_ye,
    );
    (dx, de, ours)
}

#[test]
fn a_carbon_burning_cell_burns_as_the_frozen_burn_without_an_eos_call() {
    let (dx, de, o) = compare(&CARBON, &TIGHT, None);
    assert!(dx <= 1e-9 && de <= 1e-6, "|dX| {dx:e}, rel deps {de:e}");
    assert_eq!(o.eos_calls, 0, "the network reads no degeneracy");
}

#[test]
fn a_silicon_burning_cell_burns_as_the_frozen_burn_with_eta_following_ye() {
    let (dx, de, o) = compare(&SILICON, &TIGHT, None);
    assert!(dx <= 1e-9 && de <= 1e-6, "|dX| {dx:e}, rel deps {de:e}");
    assert!(o.eos_calls >= 1, "the weak rates read the degeneracy");
    assert!(o.max_dln_ye > 0.0, "the electron fraction changes");
}

#[test]
fn from_mesas_first_substep_the_burner_takes_the_frozen_burns_steps() {
    for c in [&CARBON, &SILICON] {
        let (net, x) = setup(c);
        let (lo, lim) = net.log_tcut();
        let (ff, min_t) = net.fe56ec();
        let g = star_net_info(&net, [lo, lim], ff, min_t);
        let frozen =
            burn_cell(&g, net.rate_factors(), &x, c.ln_t, c.ln_rho, c.dt, &RUN)
                .unwrap();
        let ours = SplitBurner::new(Arc::clone(&net))
            .unwrap()
            .burn(&x, c.ln_t, c.ln_rho, c.dt, &RUN, Some(1e-16))
            .unwrap();
        println!(
            "{}: steps frozen {} burner {}",
            c.net, frozen.accepted, ours.cell.accepted
        );
        assert_eq!(ours.cell.accepted, frozen.accepted, "{}", c.net);
    }
}
