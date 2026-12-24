// SPDX-License-Identifier: GPL-3.0-or-later
//! Prototype for `#2224`: luminosity carried as per-cell increments so that
//! the Newton solver is not limited by the rounding of the face
//! luminosity in MESA's scaled energy residual.
//!
//! - [`dd`]: double-double reference arithmetic;
//! - [`capreplay`]: structure-only replay of captured frozen-engine calls,
//!   one replay per luminosity representation (the arms);
//! - [`lincost`]: linear-solve cost of the arms on captured matrices;
//! - [`toyexp`]: the arms in nonlinear structure solves of toy-star
//!   states, with MESA's energy-row scaling and gold2 tolerances.
//!
//! Library code holds no test-case names (`#148`); captures are named only
//! by the paths passed in at run time.

#![forbid(unsafe_code)]

pub mod capreplay;
pub mod dd;
pub mod engexp;
pub mod lincost;
pub mod toyexp;
