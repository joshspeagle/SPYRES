// SPDX-License-Identifier: GPL-3.0-or-later
//! From-scratch stellar evolution solver (`v0.3.0` lab, bold track).
//!
//! [`march`] carries a star from step to step: it finds the mixed core and
//! the mixed envelope, their birth, turns and end from the state, and places
//! the pieces. [`round`] solves one step, [`star`] holds the equations at a
//! point, and [`physics`] reads gas, opacity, burning and neutrino losses
//! through the new engine's kernels.
//!
//! # What it cannot do
//!
//! It evolves a single star of fixed mass from the start of hydrogen burning
//! up the giant branch. It has no helium cores, no convective shells between
//! core and envelope, no overshooting or semiconvection, no rotation, no
//! diffusion and no wind. Its network is `basic.net`. A centre that convects
//! after its hydrogen is gone, and an envelope whose base passes the fixed
//! junction at 95 % of the mass, end the run with an error.
//!
//! # What is approximate
//!
//! The energy set free by mixing and burning reads its composition slopes
//! along two directions only: hydrogen for helium-4, and one metal for every
//! metal; helium-3 has none. With all eight directions the time to equal
//! luminosity on the giant branch moved by at most 7e-7 %, measured at
//! 1.3 Msun only. Abundances may fall below zero by up to 1e-4 beside a
//! steep front; see `march/advance.rs`.
#![forbid(unsafe_code)]
// Assembly code in index notation: stage `s`, point `i` or `j`, species `a`,
// place `v`, as in the equations.
#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

pub mod dense;
pub mod march;
pub mod num;
pub mod physics;
pub mod round;
pub mod rules;
pub mod star;
#[cfg(test)]
mod toy;
