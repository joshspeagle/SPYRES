// SPDX-License-Identifier: GPL-3.0-or-later
//! A wind loss far larger than the outer cells but tiny against the star
//! (the regime of a main-sequence wind on a stellar mesh, `#2222`).

use spyres_next_engine::mesh::{
    redistribute_mass, redistribute_mass_within, MassRate,
};
use spyres_next_engine::state::{SpeciesMajor, State};

/// Outer cells of `1e-12` of the star growing by 1.25 inward to a uniform
/// interior, uniform composition.
fn star() -> State {
    let total = 3e33;
    let mut dm = Vec::new();
    let mut d = 1e-12 * total;
    while d < 2e-3 * total {
        dm.push(d);
        d *= 1.25;
    }
    let outer: f64 = dm.iter().sum();
    let n_in = 500;
    #[allow(clippy::cast_precision_loss)]
    dm.extend(std::iter::repeat_n((total - outer) / n_in as f64, n_in));
    let nz = dm.len();
    let mut x = SpeciesMajor::zeros(2, nz);
    for k in 0..nz {
        x.set(0, k, 0.7);
        x.set(1, k, 0.3);
    }
    #[allow(clippy::cast_precision_loss)]
    let ramp = |a: f64, b: f64| -> Vec<f64> {
        (0..nz).map(|k| a + b * k as f64).collect()
    };
    let st = State {
        dm,
        ln_rho: ramp(-10.0, 0.02),
        ln_t: ramp(9.0, 0.01),
        ln_r: ramp(25.5, -0.003),
        lum: vec![2e34; nz],
        x,
        dt: 1e12,
        ..State::default()
    };
    st.validate().unwrap();
    st
}

fn largest_relative_cell_change(old: &State, new: &State) -> f64 {
    old.dm
        .iter()
        .zip(&new.dm)
        .map(|(a, b)| (b / a - 1.0).abs())
        .fold(0.0, f64::max)
}

fn loss_rate() -> MassRate {
    MassRate {
        mdot: 0.0,
        accreted_x: vec![0.7, 0.3],
        accreted_j: 0.0,
    }
}

#[test]
fn default_region_compresses_the_outer_cells_by_a_third_for_a_tiny_loss() {
    let old = star();
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    redistribute_mass(&mut st, -1e-8 * total, &loss_rate()).unwrap();
    let worst = largest_relative_cell_change(&old, &st);
    // This documents the behaviour that broke a real star's structure
    // solve: a loss of 1e-8 of the star changes some cell by over 30%.
    assert!(worst > 0.3, "largest relative cell change {worst}");
}

#[test]
fn a_factor_bound_near_one_keeps_every_cell_within_it_and_conserves_mass() {
    let old = star();
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    let loss = 1e-8 * total;
    redistribute_mass_within(&mut st, -loss, &loss_rate(), 1.001).unwrap();
    st.validate().unwrap();
    let worst = largest_relative_cell_change(&old, &st);
    assert!(
        worst <= 1e-3 + 1e-12,
        "largest relative cell change {worst}"
    );
    let after: f64 = st.dm.iter().sum();
    assert!(((total - loss) - after).abs() <= 64.0 * f64::EPSILON * total);
    // Uniform composition stays uniform.
    assert!((0..st.n_zones()).all(|k| (st.x.get(0, k) - 0.7).abs() <= 1e-14));
}

#[test]
fn a_factor_bound_not_above_one_is_an_error() {
    let mut st = star();
    assert!(redistribute_mass_within(&mut st, -1.0, &loss_rate(), 1.0).is_err());
}

#[test]
fn a_bounded_factor_still_gives_the_outer_cells_deep_temperatures() {
    // The remap is conservative by mass column from the region's base, so
    // after a loss the new outer cells hold material from an exterior mass
    // of about the loss: their starting `ln T` comes from far below. This
    // documents why a real star's structure solve still failed with the
    // bound (#2222); a homologous starting guess for `ln rho`, `ln T`, `r`
    // and `L` (relative position in the region) avoids it.
    let old = star();
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    redistribute_mass_within(&mut st, -1e-8 * total, &loss_rate(), 1.001)
        .unwrap();
    let jump = st.ln_t[0] - old.ln_t[0];
    assert!(jump > 0.3, "outer cell ln T moved by {jump}");
}
