// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` Round-2 `0`-ULP IEEE-754 hex oracle verification for `star__init` (`#1590`).

#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use spyres_math::Quad;

pub mod adjust_xyz_net;
pub mod init_models;
pub mod mass_utils_eps;
pub mod mesh_plan_func;
pub mod remove_shells;
pub mod set_flags_relax;

pub const STAR_INIT_R2_ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

pub fn from_hex_f64(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok.trim(), 16)
        .unwrap_or_else(|e| panic!("invalid f64 hex '{tok}': {e}"));
    f64::from_bits(bits)
}

pub fn from_hex_qp(tok: &str) -> Quad {
    let clean = tok.trim();
    assert_eq!(
        clean.len(),
        32,
        "expected 32 hex chars for binary128, got '{clean}'"
    );
    let bits = u128::from_str_radix(clean, 16)
        .unwrap_or_else(|e| panic!("invalid qp hex '{clean}': {e}"));
    Quad::from_bits(bits)
}

pub fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    STAR_INIT_R2_ORACLE
        .lines()
        .filter(|ln| !ln.is_empty() && !ln.starts_with('#'))
        .filter_map(|ln| {
            let cols: Vec<&'static str> = ln.split('\t').collect();
            if cols.first().copied() == Some(prefix) {
                Some(cols)
            } else {
                None
            }
        })
        .collect()
}
