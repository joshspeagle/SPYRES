// SPDX-License-Identifier: GPL-3.0-or-later
//! Initial model creation (pre-MS, ZAMS), &star_job loaders, and structural relaxations.

pub mod create_initial_model;
pub mod init_extra;
pub mod job_init;
pub(crate) mod load_model;
pub mod pre_ms;
pub mod relax;
pub mod relax_comp;
pub(crate) mod relax_driver;
pub mod relax_entropy;
pub mod relax_extra;
pub(crate) mod relax_mass_comp;
pub mod rn_parser;
pub mod set_flags_extra;
pub mod zams;
