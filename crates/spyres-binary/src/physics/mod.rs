// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary orbital geometry, mass-transfer, wind, tidal, and disk physics
//! kernels.

pub mod ce;
pub mod disk;
pub mod edd_wind;
pub mod jdot_tides;
pub mod mdot;
pub mod mdot_implicit;
pub mod orbit;
pub mod roche_deformation;
