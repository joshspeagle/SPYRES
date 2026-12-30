// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's non-radial adiabatic problem (`ad/*_m.fypp`): variable transforms
//! (`ad_trans_m`), oscillation equations (`ad_eqns_m`), boundary conditions
//! (`ad_bound_m`), match conditions (`ad_match_m`), difference equations
//! (`ad_diff_m`), and the BVP (`ad_bvp_m`).
//!
//! All `4 x 4` matrices are column-major (`a[(i-1) + 4*(j-1)]`).

mod bound;
mod bvp;
mod diff;
mod eqns;
mod trans;

pub use bound::AdBound;
pub use bvp::{ad_wave_hom, ad_wave_inhom, ad_wave_y, AdBvp};
pub use diff::{AdDiff, AdMatch};
pub use eqns::AdEqns;
pub use trans::{AdTrans, AdTransSet};

pub(super) const N_E: usize = 4;

pub(super) fn sq(x: f64) -> f64 {
    x * x
}

pub(super) fn ix(i: usize, j: usize) -> usize {
    (i - 1) + N_E * (j - 1)
}
