// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate nonlinear Radial Stellar Pulsation (`RSP`) engine (`#2407`).
//!
//! Milestone 1 provides the parameter structs ([`params`]) and the
//! homogeneous-envelope microphysics adapter ([`micro`]) wrapping
//! `spyres-next-eos` and `spyres-next-kap`. Milestone 1b adds the static
//! hydrostatic envelope builder ([`envelope`]). Subsequent milestones add
//! linear non-adiabatic analysis (`lina`) and the nonlinear `HYD` timestepper.

#![forbid(unsafe_code)]

pub mod envelope;
pub mod micro;
pub mod params;
