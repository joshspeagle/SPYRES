// SPDX-License-Identifier: GPL-3.0-or-later
//! Toy-star test bed for the clean-slate `spyres` engine (`v0.3.0`,
//! `I0.11`, `#2221`).
//!
//! A cheap, fully controlled star on which the Phase 1 prototypes (linear
//! solver, Newton termination, time-step control, mesh, burning, splitting,
//! diffusion) can measure convergence order and cost before the engine
//! sees real microphysics. Everything is analytic and written against the
//! `I0.10` interfaces (`docs/design/spyres-engine-interfaces.md`):
//!
//! | Module | Contents | Engine trait |
//! | :-- | :-- | :-- |
//! | [`eos`] | ideal gas plus radiation | `Eos` provider |
//! | [`opacity`] | Kramers plus electron scattering | `Opacity` provider |
//! | [`network`] | pp, CNO, triple-alpha and alpha captures on 8 species; backward-Euler burn | `Network` provider, `BurnIntegrator` |
//! | [`atm`] | grey Eddington boundary; zero neutrino losses | `Atmosphere`, `Neutrino` providers |
//! | [`mlt`] | Schwarzschild criterion with mixing-length theory | kernel |
//! | [`physics`] | Lagrangian hydrostatic structure rows | `Physics`, `RowContributor` |
//! | [`burn`], [`mixing`] | split burning and convective mixing | `BurnCoupling`, `Transport` |
//! | [`mesh`] | split/merge every step with conservative remap | `Mesh` |
//! | [`time`] | backward Euler with MESA-style limits, controller, Newton policies, Lie splitting | `Integrator`, `Controller`, `Termination`, `Globalization`, `Splitting` |
//! | [`linear`] | block Thomas LU | `BlockTridiagonalSolver` |
//! | [`recipe`] | the toy baseline recipe and its settings | `Recipe` |
//! | [`model`], [`run`] | starting model, evolution to TAMS plus 10%, history output | |
//!
//! Units are CGS throughout ([`consts`]); kernels are generic over the
//! engine's `Real` scalar, so the same code gives values and, with the
//! dual number of [`dual`], exact partial derivatives. Elementary functions
//! go through the math policy only. The crate lives apart from
//! `spyres-next-engine` so the engine carries no test-bed physics, and
//! apart from `spyres-next-lab` so engine-level tests can use the toy star
//! without the lab's ledger and command line.

#![forbid(unsafe_code)]
// Physics kernels use the textbook symbols (`P`, `T`, `r`, `m`, `g`, ...).
#![allow(clippy::many_single_char_names)]
// Face and cell averages are written `0.5 * (a + b)` as in the documented
// discretisation; `f64::midpoint` rounds differently for some inputs.
#![allow(clippy::manual_midpoint)]

pub mod atm;
pub mod burn;
pub mod consts;
pub mod couple;
mod dense;
pub mod dual;
pub mod edge;
pub mod eos;
pub mod error;
pub mod linear;
pub mod mesh;
pub mod mixing;
pub mod mlt;
pub mod model;
pub mod network;
pub mod opacity;
pub mod physics;
pub mod profile;
pub mod recipe;
pub mod run;
pub mod species;
pub mod time;
pub mod tstep;

pub use error::ToyError;
pub use recipe::{ToyConfig, ToyRecipe};
pub use run::{evolve, RunOutput};
