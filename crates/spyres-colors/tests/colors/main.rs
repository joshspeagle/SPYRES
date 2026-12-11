// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `colors` for `spyres-colors`.

#![forbid(unsafe_code)]

/// A `mesa_dir` with no MESA tree under it: default `data/colors_data/...`
/// paths resolve to missing files, so the loaders read the MESA `26.4.1`
/// copies packaged with the crate.
pub const NO_MESA_TREE: &str = "/nonexistent-mesa-root";

mod colors_26_4_1_parity;
mod colors_hex;
mod colors_oracles;
mod colors_r2_oracles;
mod loader_oracles;
mod mesa_data_pins;
