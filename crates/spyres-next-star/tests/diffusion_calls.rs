// SPDX-License-Identifier: GPL-3.0-or-later
//! The convective-core mix between element diffusion calls (`#2411`).

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_star::element_diffusion::transport::mix_convective_core;
use spyres_next_star::mlt::MixClass;

/// Ten cells, surface first, two species, the inner four classed
/// convective from face 6 in.
fn star() -> (State, Vec<MixClass>) {
    let nz = 10;
    let mut x = SpeciesMajor::zeros(2, nz);
    for k in 0..nz {
        #[allow(clippy::cast_precision_loss)]
        let h = 0.7 - 0.03 * k as f64;
        x.set(0, k, h);
        x.set(1, k, 1.0 - h);
    }
    #[allow(clippy::cast_precision_loss)]
    let dm = (0..nz).map(|k| 1e31 * (1.0 + 0.1 * k as f64)).collect();
    let mut class = vec![MixClass::None; nz];
    for c in &mut class[6..] {
        *c = MixClass::Convective;
    }
    (
        State {
            dm,
            x,
            ..State::default()
        },
        class,
    )
}

fn mass(s: &State, j: usize) -> f64 {
    s.dm.iter().zip(s.x.species(j)).map(|(m, x)| m * x).sum()
}

#[test]
fn the_core_takes_its_mass_weighted_mean_and_the_rest_is_untouched() {
    let (mut s, class) = star();
    let before = s.clone();
    mix_convective_core(&mut s, &class);
    for j in 0..2 {
        // The core: cells 5 to 9, below face 5, the innermost face not
        // classed convective.
        let core_mass: f64 = before.dm[5..].iter().sum();
        let mean = (5..10)
            .map(|k| before.dm[k] * before.x.get(j, k))
            .sum::<f64>()
            / core_mass;
        for k in 5..10 {
            assert_eq!(s.x.get(j, k).to_bits(), mean.to_bits(), "{j} {k}");
        }
        for k in 0..5 {
            assert_eq!(s.x.get(j, k).to_bits(), before.x.get(j, k).to_bits());
        }
        let rel = (mass(&s, j) - mass(&before, j)).abs() / mass(&before, j);
        assert!(rel < 1e-15, "species {j} mass change {rel:e}");
    }
}

#[test]
fn no_core_leaves_the_composition_untouched() {
    let (mut s, mut class) = star();
    class[9] = MixClass::None;
    let before = s.clone();
    mix_convective_core(&mut s, &class);
    for j in 0..2 {
        assert_eq!(s.x.species(j), before.x.species(j));
    }
}
