// SPDX-License-Identifier: GPL-3.0-or-later
//! Experiment driver for the clean-slate `spyres` engine (`v0.3.0`, `#2205`).
//!
//! Holds the experiment ledger (`I0.2`, `#2212`): [`ledger`] writes and
//! validates `spyres-exp-ledger/1` rows, using the canonical JSON of
//! [`json`] and the hash of [`sha256`]. The timing harness (`I0.4`,
//! `#2214`) times in-process runs with counters and peak RSS ([`timing`])
//! behind the `spyres-lab time` command ([`time_cmd`]). The toy-star test
//! bed (`I0.11`, `#2221`) runs behind `spyres-lab toy` ([`toy_cmd`]). The
//! scoreboard ([`scoreboard_cmd`]) checks every manifest case through
//! [`intake`] unchanged. The case
//! intake (`#2225`, [`intake`]) reads a MESA case's inlists into the star's
//! settings for `star_run`. The arm runners of
//! the Phase 1 prototypes are added here later. Library code holds no test-case names
//! (`#148`); cases are named only in the recipes passed in at run time.

#![forbid(unsafe_code)]

pub mod binary_inlist;
pub mod binary_run;
pub mod colors_out;
pub mod intake;
pub mod json;
pub mod ledger;
pub mod multi_stars;
pub mod scoreboard_cmd;
pub mod sha256;
pub mod star_run;
pub mod time_cmd;
pub mod timing;
pub mod toy_cmd;

pub use spyres_next_num::CostCounters;

/// Version string recorded in every experiment-ledger row.
pub const LAB_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Engine build stamp (`<commit>[+<hash>]`, or `"unknown"` without `.git`).
pub const ENGINE_STAMP: &str = env!("SPYRES_ENGINE_STAMP");
