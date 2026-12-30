// SPDX-License-Identifier: GPL-3.0-or-later
//! Prototype fast screening and reaction-network kernels for the `spyres`
//! engine (v0.3.0 lab, `#2228`).

#![forbid(unsafe_code)]
// Prototype crate: pedantic lints relaxed as in the frozen `spyres-net`.
#![allow(
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::manual_midpoint,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::manual_clamp
)]

pub mod a21;
pub mod a21_cats;
pub mod a21_trace;
pub mod a21net;
pub mod a21sym;
pub mod burn_quad;
pub mod lu;
pub mod math;
pub mod net;
pub mod provider;
mod raw;
pub mod screen;
pub mod screen_plan;
pub mod split_burn;
pub mod states;
pub mod store;
pub mod weak;
pub mod weak_plan;

pub use spyres_rates::ScreeningMode;
