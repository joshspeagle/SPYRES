// SPDX-License-Identifier: GPL-3.0-or-later
//! Physical constants of the frozen engine (`spyres-const`, MESA `const_def`),
//! re-exported so that new-engine crates use the same values without a
//! frozen dependency of their own.

pub use spyres_const::{
    AMU, AVO, BOLTZM, BOLTZ_SIGMA, CLIGHT, CRAD, FOUR_PI, HBAR, LN10, LSUN, ME,
    MSUN, PI, QE, RSUN, SECYER, STANDARD_CGRAV,
};
