// SPDX-License-Identifier: GPL-3.0-or-later
//! Fast equation of state for the clean-slate spyres engine (#2225,
//! prototype). Borrowed from the frozen engine (labelled): the `eosDT`
//! blend and its tables (`spyres-eos`), used as the oracle and for every
//! zone the fast paths do not cover.
#![forbid(unsafe_code)]

pub mod fast;
pub mod helm_store;
pub mod oracle;
pub mod skye;
pub mod store;
pub mod table;
#[doc(hidden)]
pub mod zones;

pub use fast::{FastEos, Route, ZoneEos};
pub use skye::{SkyePhaseMode, DEFAULT_BLUR_DIVISOR};
