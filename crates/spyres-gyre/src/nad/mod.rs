// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's nonadiabatic problem (`nad/*_m.fypp`): variable transforms
//! (`nad_trans_m`), oscillation equations (`nad_eqns_m`), boundary
//! conditions (`nad_bound_m`), match conditions (`nad_match_m`), difference
//! equations (`nad_diff_m` over the complex collocation of
//! `diff/colloc_diff_m.fypp`), and the BVP (`nad_bvp_m` over `bvp_ct`).
//!
//! Complex expressions follow the Fortran parse with gfortran's semantics:
//! a real operand of a complex operation is widened to `(r, +0)` and the
//! full complex operation is kept (`crate::fcomplex`, checked against the
//! `-fdump-tree-optimized` output of GYRE's own build of these modules).
//! All `6 x 6` matrices are column-major (`a[(i-1) + 6*(j-1)]`).

mod bound;
mod bvp;
mod diff;
mod eqns;
mod trans;

pub use bound::NadBound;
pub use bvp::{nad_wave_hom, nad_wave_hom_st, nad_wave_inhom, NadBvp};
pub use diff::{NadDiff, NadMatch};
pub use eqns::NadEqns;
pub use trans::{NadTrans, NadTransSet};

use crate::context::StateC;
use crate::fcomplex::Cplx;

pub(super) const N_E: usize = 6;

/// `(r, +0)`: a real operand widened to complex.
pub(super) fn c(r: f64) -> Cplx {
    Cplx::from_real(r)
}

pub(super) fn state_c(omega: Cplx) -> StateC {
    StateC {
        omega,
        omega_r: omega.re,
    }
}

pub(super) fn ix(i: usize, j: usize) -> usize {
    (i - 1) + N_E * (j - 1)
}
