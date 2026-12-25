// SPDX-License-Identifier: GPL-3.0-or-later
//! Fast Rosseland-mean opacity for the `spyres` engine (#2225 lab).
#![forbid(unsafe_code)]
pub mod bicubic;
pub mod conduction;
pub mod fast;
