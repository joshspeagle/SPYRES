// SPDX-License-Identifier: GPL-3.0-or-later
//! Numerical kernels for the clean-slate `spyres` engine (`v0.3.0`, `#2205`).
//!
//! The engine's run time factors as
//! `zones x steps x tries x iterations x cost per zone-iteration`
//! (`docs/design/spyres-engine-v030.md`). This crate holds the pieces that
//! every component shares and that know nothing about stellar physics:
//!
//! - [`policy`]: the arithmetic axis (`exact` or `fast`) as zero-sized
//!   [`MathPolicy`] types, the only route to elementary functions;
//! - [`real`]: the [`Real`] scalar trait that kernels are written against,
//!   with the value-type and derivative-carrier axes;
//! - [`linear`]: the block-tridiagonal matrix layout and the
//!   [`BlockTridiagonalSolver`] trait (prototype `P-LIN`);
//! - [`consts`]: mathematical constants, the engine's route to `pi` and
//!   the logarithms of 2 and 10;
//! - [`counters`]: the work counters ([`CostCounters`]) that every
//!   component feeds, so prototypes are compared on the same cost model.
//!
//! The interfaces are specified in `docs/design/spyres-engine-interfaces.md`
//! (`I0.10`, `#2220`). Changes to them go through that RFC.

#![forbid(unsafe_code)]

pub mod consts;
pub mod counters;
pub mod dd;
pub mod linear;
pub mod policy;
pub mod poly;
pub mod real;
pub mod roots;

pub use counters::{CostCounters, WorkEvent};
pub use linear::{BlockTridiagonal, BlockTridiagonalSolver, LinearError};
pub use policy::{
    with_policy, Arithmetic, Exact, Fast, MathPolicy, WithPolicy,
};
pub use real::{Accumulator, Carrier, Plain, Real};
