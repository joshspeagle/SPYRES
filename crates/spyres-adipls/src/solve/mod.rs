// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS shooting, iteration, matching,
//! mode-order classification, and frequency-scanning routines (`#171`,
//! Package A2a):
//!
//! - [`shtint`] (`adipls/adipack.c/adipls/shtint.c.d.f`)
//! - [`sigint`] (`adipls/adipack.c/adipls/sigint.n.d.f`)
//! - [`mchcff`], [`mchcf1`] (`adipls/adipack.c/adipls/mchcff.d.f`)
//! - [`mchsol`] (`adipls/adipack.c/adipls/mchsol.n.d.f`)
//! - [`stevft`] (`adipls/adipack.c/adipls/stevft.n.d.f`)
//! - [`rsnfit`] (`adipls/adipack.c/adipls/rsnfit.n.d.f`)
//! - [`order`] (`adipls/adipack.c/adipls/order.d.f`) and [`takata`]
//!   (`adipls/adipack.c/adipls/takata.d.f`)
//! - [`signew`] (`adipls/adipack.c/adipls/signew.n.d.f`) and [`signw_pg`]
//!   (`adipls/adipack.c/adipls/sigscn.c.d.f`)
//! - [`sigitr`] (`adipls/adipack.c/adipls/sigitr.n.d.f`)
//! - [`sigitc`] (`adipls/adipack.c/adipls/sigitc.c.d.f`)
//! - [`sigsol`] (`adipls/adipack.c/adipls/sigsol.c.d.f`)
//! - [`sigscn`] (`adipls/adipack.c/adipls/sigscn.c.d.f`)
//! - [`setlog`] (`adipls/adipack.c/adipls/adipls.c.d.f:2095-2205`)

mod iterate;
mod match_fit;
mod order;
mod shoot;
mod sigscn;
mod sigsol;

pub use iterate::{setlog, sigitc, sigitr, signew, signw_pg};
pub use match_fit::{mchcf1, mchcff, mchsol, rsnfit, stevft};
pub(crate) use order::order_print;
pub use order::{order, takata, takata_with_state, OrderState, TAKATA_NNMAX};
pub use shoot::{shtint, sigint};
pub use sigscn::sigscn;
pub use sigsol::{sigsol, SigsolState};
