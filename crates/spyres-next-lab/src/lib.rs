// SPDX-License-Identifier: GPL-3.0-or-later
//! Experiment driver for the clean-slate `spyres` engine (`v0.3.0`, `#2205`).
//!
//! Holds the experiment ledger (`I0.2`, `#2212`): [`ledger`] writes and
//! validates `spyres-exp-ledger/1` rows, using the canonical JSON of
//! [`json`] and the hash of [`sha256`]. The arm runners of the Phase 1
//! prototypes are added here later. Library code holds no test-case names
//! (`#148`); cases are named only in the recipes passed in at run time.

#![forbid(unsafe_code)]

pub mod json;
pub mod ledger;
pub mod sha256;

pub use spyres_next_num::CostCounters;

/// Version string recorded in every experiment-ledger row.
pub const LAB_VERSION: &str = env!("CARGO_PKG_VERSION");
