// SPDX-License-Identifier: GPL-3.0-or-later
//! The eight species of the toy network and composition helpers.
//!
//! Mass numbers are the integers `A`, so that every reaction of the toy
//! network conserves `sum_i A_i Y_i` exactly and mass fractions
//! `X_i = A_i Y_i` sum to one by construction (`Y_i` in mol g^-1, with the
//! atomic mass unit as the mass of one nucleon).

use spyres_next_engine::Nuclide;

/// Number of species.
pub const N_SPECIES: usize = 8;

/// Species index of hydrogen-1.
pub const H1: usize = 0;
/// Species index of helium-3.
pub const HE3: usize = 1;
/// Species index of helium-4.
pub const HE4: usize = 2;
/// Species index of carbon-12.
pub const C12: usize = 3;
/// Species index of nitrogen-14.
pub const N14: usize = 4;
/// Species index of oxygen-16.
pub const O16: usize = 5;
/// Species index of neon-20.
pub const NE20: usize = 6;
/// Species index of magnesium-24.
pub const MG24: usize = 7;

/// Species names in state order, as written in history columns.
pub const NAMES: [&str; N_SPECIES] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];

/// Mass numbers `A` (dimensionless).
pub const A: [f64; N_SPECIES] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];

/// Charge numbers `Z` (dimensionless).
pub const Z: [f64; N_SPECIES] = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];

/// The species as engine nuclides, in state order.
#[must_use]
pub fn nuclides() -> Vec<Nuclide> {
    A.iter().zip(Z).map(|(&a, z)| Nuclide { a, z }).collect()
}

/// `1 / mu` for a fully ionised mixture: `sum_i X_i (1 + Z_i) / A_i`
/// (dimensionless). `x` holds the eight mass fractions.
#[must_use]
pub fn inv_mu(x: &[f64; N_SPECIES]) -> f64 {
    let mut s = 0.0;
    for i in 0..N_SPECIES {
        s += x[i] * (1.0 + Z[i]) / A[i];
    }
    s
}

/// `1 / mu` from the engine's mean mass and charge numbers:
/// `(1 + zbar) / abar` (dimensionless).
#[must_use]
pub fn inv_mu_from_abar_zbar(abar: f64, zbar: f64) -> f64 {
    (1.0 + zbar) / abar
}

/// Metal mass fraction `Z = 1 - X(h1) - X(he3) - X(he4)` (dimensionless).
#[must_use]
pub fn metals(x: &[f64; N_SPECIES]) -> f64 {
    x[C12] + x[N14] + x[O16] + x[NE20] + x[MG24]
}

/// A homogeneous starting composition with hydrogen, helium-4 and metal
/// mass fractions `(x, y, z)`, `x + y + z = 1`; the metals are split as
/// C 0.18, N 0.06, O 0.50, Ne 0.16, Mg 0.10 (a rounded solar-like split)
/// and helium-3 starts at zero.
#[must_use]
pub fn initial_composition(x: f64, y: f64, z: f64) -> [f64; N_SPECIES] {
    let mut c = [0.0; N_SPECIES];
    c[H1] = x;
    c[HE4] = y;
    c[C12] = 0.18 * z;
    c[N14] = 0.06 * z;
    c[O16] = 0.50 * z;
    c[NE20] = 0.16 * z;
    c[MG24] = 0.10 * z;
    c
}

/// The composition `c` with all its carbon-12 turned into nitrogen-14 by
/// `c12 + 2 h1 -> n14`, conserving the mass number: the CN cycle run to
/// its equilibrium in the toy network, which has no carbon-12 in it.
/// The composition must hold the hydrogen this takes, `X_c12 / 6`.
///
/// Toy stars start CN-processed so the main sequence opens without the
/// carbon-12 burning transient. With the Schwarzschild criterion alone,
/// that transient makes a large short-lived convective core whose
/// recession leaves a step in composition, and the core that later grows
/// back engulfs the step one cell at a time: a structural jump per cell
/// that no step size resolves.
#[must_use]
pub fn cn_processed(c: &[f64; N_SPECIES]) -> [f64; N_SPECIES] {
    let mut out = *c;
    let y_c = c[C12] / A[C12];
    out[C12] = 0.0;
    out[N14] = c[N14] + y_c * A[N14];
    out[H1] = c[H1] - 2.0 * y_c * A[H1];
    out
}

#[cfg(test)]
mod tests {
    use super::{initial_composition, inv_mu, inv_mu_from_abar_zbar, A, Z};

    #[test]
    fn inverse_mean_molecular_weight_agrees_with_abar_and_zbar() {
        let x = initial_composition(0.7, 0.28, 0.02);
        let (mut inv_a, mut z_over_a) = (0.0, 0.0);
        for i in 0..8 {
            inv_a += x[i] / A[i];
            z_over_a += x[i] * Z[i] / A[i];
        }
        let (abar, zbar) = (1.0 / inv_a, z_over_a / inv_a);
        let a = inv_mu(&x);
        assert!((a - inv_mu_from_abar_zbar(abar, zbar)).abs() < 1e-15);
        assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // Pure ionised hydrogen has mu = 1/2.
        assert_eq!(inv_mu(&initial_composition(1.0, 0.0, 0.0)), 2.0);
    }
}
