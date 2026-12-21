// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone worked-example Rust extras translations for the ten RSP and
//! multi-star cases from `tests/case_extras/rsp_extras.py` (`#1834`).
//!
//! This crate lives in a standalone Cargo workspace under `examples/extras/`
//! so library crates under `crates/spyres-*` never contain test-case names or
//! depend on example handlers (`docs/design/rust-extras-loading.md`).

#![forbid(unsafe_code)]

pub mod rsp_check_2nd_crossing;
pub mod rsp_format;
pub mod rsp_gyre;
pub mod rsp_period_limit;
pub mod star;
pub mod twin_studies;

use spyres_star::StarExtras;

/// Canonical `(suite/case)` keys linked into [`dispatch_star_handler`].
pub const LINKED_STAR_HANDLERS: &[&str] = &[
    "star/rsp_BEP",
    "star/rsp_BLAP",
    "star/rsp_Cepheid",
    "star/rsp_Delta_Scuti",
    "star/rsp_RR_Lyrae",
    "star/rsp_Type_II_Cepheid",
    "star/rsp_check_2nd_crossing",
    "star/rsp_gyre",
    "star/rsp_save_and_load_file",
    "star/twin_studies",
];

/// Constructs the [`StarExtras`] implementation linked for `handler`.
///
/// Fails closed for any unknown handler name, returning an error listing all
/// keys in [`LINKED_STAR_HANDLERS`].
///
/// # Errors
/// Returns a descriptive error string when `handler` is not linked.
pub fn dispatch_star_handler(
    handler: &str,
) -> Result<Box<dyn StarExtras>, String> {
    match handler {
        "star/rsp_BEP" => Ok(Box::new(star::rsp_bep::extras())),
        "star/rsp_BLAP" => Ok(Box::new(star::rsp_blap::extras())),
        "star/rsp_Cepheid" => Ok(Box::new(star::rsp_cepheid::extras())),
        "star/rsp_Delta_Scuti" => Ok(Box::new(star::rsp_delta_scuti::extras())),
        "star/rsp_RR_Lyrae" => Ok(Box::new(star::rsp_rr_lyrae::extras())),
        "star/rsp_Type_II_Cepheid" => {
            Ok(Box::new(star::rsp_type_ii_cepheid::extras()))
        }
        "star/rsp_check_2nd_crossing" => {
            Ok(Box::new(star::rsp_check_2nd_crossing::extras()))
        }
        "star/rsp_gyre" => Ok(Box::new(star::rsp_gyre::extras())),
        "star/rsp_save_and_load_file" => {
            Ok(Box::new(star::rsp_save_and_load_file::extras()))
        }
        "star/twin_studies" => Ok(Box::new(star::twin_studies::extras())),
        other => Err(format!(
            "unknown Rust extras handler '{other}'; linked handlers: [{}]",
            LINKED_STAR_HANDLERS.join(", ")
        )),
    }
}
