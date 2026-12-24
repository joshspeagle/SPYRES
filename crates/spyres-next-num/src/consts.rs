// SPDX-License-Identifier: GPL-3.0-or-later
//! Mathematical constants of the `spyres` engine (`f64`, dimensionless).
//!
//! Engine crates take constants from here, not from `std::f64::consts`,
//! as the workspace routing rule asks of every library source. Each value
//! is written to more digits than `f64` holds, so it rounds to the nearest
//! `f64` (the same bits as the standard library's constant;
//! `tests/consts.rs` checks this). Writing the digits out is the point of
//! this module, so the two lints against approximate and over-precise
//! literals are allowed here only.

#![allow(clippy::approx_constant, clippy::excessive_precision)]

/// `pi`.
pub const PI: f64 =
    3.141_592_653_589_793_238_462_643_383_279_502_884_197_169_399_375_1;
/// `ln 2`.
pub const LN_2: f64 =
    0.693_147_180_559_945_309_417_232_121_458_176_568_075_500_134_360_3;
/// `ln 10`.
pub const LN_10: f64 =
    2.302_585_092_994_045_684_017_991_454_684_364_207_601_101_488_628_8;
