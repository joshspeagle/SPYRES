// SPDX-License-Identifier: GPL-3.0-or-later
//! Initial model creation (pre-MS, ZAMS), &star_job loaders, and structural relaxations.

pub mod adjust_xyz_extra;
pub mod create_initial_model;
pub mod init_extra;
pub(crate) mod job_flags;
pub mod job_init;
pub(crate) mod load_model;
pub mod mesh_helpers_extra;
pub mod pre_ms;
pub mod relax;
pub mod relax_comp;
pub(crate) mod relax_driver;
pub mod relax_entropy;
pub mod relax_extra;
pub(crate) mod relax_mass_comp;
pub mod remove_shells_extra;
pub mod restart;
pub mod rn_parser;
pub mod run_star_support_extra;
pub mod set_flags_extra;
pub mod zams;

pub use job_init::start_run1_star;
