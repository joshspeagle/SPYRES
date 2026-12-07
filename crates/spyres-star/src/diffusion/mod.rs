// SPDX-License-Identifier: GPL-3.0-or-later
//! Element diffusion, radiative levitation, Paquette collision integrals, and WD phase separation.

#[allow(clippy::module_inception)]
pub mod diffusion;
pub mod element;
pub mod paquette_coeffs;
pub mod phase_separation;
pub mod procs;
pub mod support;
pub mod unwired;
