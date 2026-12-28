// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate nonlinear Radial Stellar Pulsation (`RSP`) engine (`#2407`).
//!
//! Provides parameter structs ([`params`]), homogeneous microphysics adapter
//! ([`micro`]) wrapping `spyres-next-eos` and `spyres-next-kap`, static
//! hydrostatic envelope builder ([`envelope`]), evolving state and zero-alloc
//! step workspace ([`state`]), linear non-adiabatic stability eigensolver
//! ([`lina`]), zone/face turbulence partials ([`hyd_turb`]), nonlinear `HYD`
//! equations and banded solver ([`hyd_eqns`], [`hyd`]), cycle/energy tracker
//! ([`stats`]), and high-level runner ([`driver`]).

#![forbid(unsafe_code)]

pub mod driver;
pub mod envelope;
pub mod hyd;
pub mod hyd_eqns;
pub mod hyd_turb;
pub mod lina;
pub mod micro;
pub mod mod_io;
pub mod params;
pub mod pulse_gyre;
pub mod state;
pub mod stats;
