// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical StarModel state, rollback buffer, auxiliary hooks, AD variables, and staging.

pub mod aux_hooks;
pub mod case_staging;
pub mod core_boundaries;
pub mod hydro_state;
pub mod model;
pub(crate) mod multi_stars;
pub mod primary_state;
pub mod run_counters;
pub mod zone_rates;
pub mod star_ad;
pub mod star_job_inc;
pub mod star_lib;
pub mod star_lib_ext;
pub mod star_lib_history_ids;
pub mod star_lib_namelist;
pub mod star_lib_relax;
pub mod star_lib_remove_shells;
pub mod star_lib_tdc;
pub mod star_lib_xyz;
pub mod star_other_a;
pub mod star_other_b;
pub mod star_private_def;
pub mod star_utils;
pub mod star_utils_ext;
pub mod star_work_run;
