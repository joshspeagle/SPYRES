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

pub mod states;
pub mod math;
pub mod screen;
pub mod net;
pub mod screen_plan;
pub mod provider;
