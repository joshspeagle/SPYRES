// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `binary_evolve` for `spyres-binary`.

#![forbid(unsafe_code)]

#[path = "../common/mod.rs"]
mod common;

mod binary_160_mesa_parity;
mod binary_530;
mod binary_burn_powers_retry;
mod binary_core_160;
mod binary_counters;
mod binary_determinism;
mod binary_driver_619;
mod binary_evolve_hist_160;
mod binary_logs_roundtrip;
mod binary_retry_mesh_restore;
mod binary_rlof_mesa_state;
mod checkpoint_child_process_restart;
mod cov3c_binary_coverage;
mod double_bh_x700_restart;
mod lifecycle_extras;
mod loud_controls;
mod pown_grouping_581;
mod star_plus_point_mass;
