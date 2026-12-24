// SPDX-License-Identifier: GPL-3.0-or-later
//! Experiment driver for the clean-slate `spyres` engine (`v0.3.0`, `#2205`).
//!
//! Lab skeleton (`I0.1`, `#2211`). The experiment ledger (`I0.2`, `#2212`)
//! and the arm runners of the Phase 1 prototypes are added here. Library
//! code holds no test-case names (`#148`); cases are named only in the
//! recipes passed in at run time.

#![forbid(unsafe_code)]

pub use spyres_next_num::CostCounters;

/// Version string recorded in every experiment-ledger row.
pub const LAB_VERSION: &str = env!("CARGO_PKG_VERSION");
