// SPDX-License-Identifier: GPL-3.0-or-later
//! A wind loss far larger than the outer cells but tiny against the star
//! (the regime of a main-sequence wind on a stellar mesh, `#2222`).

use spyres_next_engine::mesh::{
    redistribute_mass, redistribute_mass_mapped, redistribute_mass_within,
    MassRate, StructureGuess,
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
fn a_bounded_factor_with_the_midpoint_guess_gives_the_outer_cells_deep_temperatures(
) {
    // The midpoint guess takes `ln T` from the material at each new cell's
    // mass midpoint, conservative by column from the region's base: after
    // a loss the outer cells sit at an exterior mass of about the loss, far
    // below their own. A real star's structure solve failed from this
    // starting guess (#2222).
    let old = star();
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    redistribute_mass_within(&mut st, -1e-8 * total, &loss_rate(), 1.001)
        .unwrap();
    let jump = st.ln_t[0] - old.ln_t[0];
    assert!(jump > 0.3, "outer cell ln T moved by {jump}");
}

#[test]
fn the_homologous_guess_keeps_each_cells_structure_and_remaps_its_material() {
    let mut old = star();
    // A composition gradient in the outer cells, so the remap is visible.
    for k in 0..40 {
        #[allow(clippy::cast_precision_loss)]
        let h = 0.7 - 0.01 * k as f64;
        old.x.set(0, k, h);
        old.x.set(1, k, 1.0 - h);
    }
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    let loss = 1e-8 * total;
    let (_, map) = redistribute_mass_mapped(
        &mut st,
        -loss,
        &loss_rate(),
        1.001,
        StructureGuess::Homologous,
    )
    .unwrap();
    st.validate().unwrap();
    assert_eq!(st.ln_t, old.ln_t);
    assert_eq!(st.ln_rho, old.ln_rho);
    assert_eq!(st.ln_r, old.ln_r);
    assert_eq!(st.lum, old.lum);
    // Composition is the conservative remap: hydrogen mass closes with the
    // material removed from the top of the column.
    let h_old: f64 = (0..old.n_zones())
        .map(|k| old.x.get(0, k) * old.dm[k])
        .sum();
    let h_new: f64 = (0..st.n_zones()).map(|k| st.x.get(0, k) * st.dm[k]).sum();
    let h_removed = removed_from_top(&old, loss, |k| old.x.get(0, k));
    assert!(
        ((h_old - h_removed) - h_new).abs() <= 64.0 * f64::EPSILON * h_old,
        "hydrogen {h_new} vs {}",
        h_old - h_removed
    );
    // The map's mass per new cell equals the new cell's mass.
    for k in 0..map.region {
        let m: f64 = map.pieces[map.starts[k]..map.starts[k + 1]]
            .iter()
            .map(|p| p.1)
            .sum();
        assert!((m - st.dm[k]).abs() <= 1e-12 * st.dm[k], "cell {k}");
    }
}

/// The integral of a specific quantity `q` over the top `loss` grams of
/// the old star.
fn removed_from_top(old: &State, loss: f64, q: impl Fn(usize) -> f64) -> f64 {
    let (mut left, mut acc) = (loss, 0.0);
    for (k, &m) in old.dm.iter().enumerate() {
        let take = left.min(m);
        acc += take * q(k);
        left -= take;
        if left <= 0.0 {
            break;
        }
    }
    acc
}

#[test]
fn start_of_step_energy_from_the_map_closes_the_energy_budget_of_a_loss() {
    // Internal energy before the loss = internal energy the remapped cells
    // start the step with + energy carried off by the lost material, to
    // round-off: the structure solve's eps_grav, which compares the end
    // of step energy with this start-of-step energy, then sees no energy
    // created or destroyed by the remap.
    let old = star();
    #[allow(clippy::cast_precision_loss)]
    let e_old: Vec<f64> = (0..old.n_zones())
        .map(|k| 1e12 * (1.0 + 0.05 * k as f64))
        .collect();
    let mut st = old.clone();
    let total: f64 = old.dm.iter().sum();
    let loss = 1e-8 * total;
    let (_, map) = redistribute_mass_mapped(
        &mut st,
        -loss,
        &loss_rate(),
        1.001,
        StructureGuess::Homologous,
    )
    .unwrap();
    let e_start = map.remap_specific(&e_old, f64::NAN);
    let before: f64 = e_old.iter().zip(&old.dm).map(|(e, m)| e * m).sum();
    let after: f64 = e_start.iter().zip(&st.dm).map(|(e, m)| e * m).sum();
    let carried = removed_from_top(&old, loss, |k| e_old[k]);
    assert!(
        (before - after - carried).abs() <= 64.0 * f64::EPSILON * before,
        "budget residual {:e} of {before:e}",
        before - after - carried
    );
    // The homologous guess alone would not close: it keeps each cell's
    // old specific energy while the cells hold other material.
    let homologous: f64 = e_old.iter().zip(&st.dm).map(|(e, m)| e * m).sum();
    assert!(
        (before - homologous - carried).abs()
            > 1e3 * 64.0 * f64::EPSILON * before
    );
}
