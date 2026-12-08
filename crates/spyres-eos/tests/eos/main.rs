// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `eos` for `spyres-eos`.

#![forbid(unsafe_code)]

#[path = "../common/mod.rs"]
mod common;

mod blend_helm_161;
mod component_oracles;
mod dt_pt_golden;
mod dxa_partials;
mod eos_module_hex;
mod excor7_data_oracle;
mod full_tables;
mod full_tables_golden;
mod helm_core;
mod helm_regimes;
mod parity_1161_oracles;
mod parity_1254_oracles;
mod parity_1505_oracles;
mod parity_r2_oracles;
mod pc_core;
mod pc_skye_161;
mod pc_solid;
mod raw_slices_fit_finite;
mod skye_blend_570;
mod skye_inverse;
