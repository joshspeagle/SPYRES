// SPDX-License-Identifier: GPL-3.0-or-later
//! 1D structure equations, MLT/TDC convection, Brunt-Vaisala, Riemann hydrodynamics, and eps_grav.

pub mod brunt_surf;
pub mod cell_energy;
pub mod energy;
pub mod eps_grav;
pub mod eqns;
pub mod momentum;
pub mod riemann;
pub mod riemann_ad;
pub mod riemann_eqns;
pub mod rotation;
pub mod rti;
pub mod solver_support_unwired;
pub mod tdc_hydro;
pub mod tdc_hydro_unwired;
pub mod temperature;
pub mod vars;
pub mod work;
