// SPDX-License-Identifier: GPL-3.0-or-later
//! The first real star on the clean-slate `spyres` engine (`v0.3.0` lab,
//! `#2222`).
//!
//! A main-sequence star evolved from a captured frozen-engine model with
//! oracle microphysics and new-engine numerics, written against the
//! engine interfaces (`docs/design/spyres-engine-interfaces.md`). The
//! crate began as a copy of the toy star (`spyres-next-toy`) with its
//! analytic physics replaced.
//!
//! | Module | Contents | Engine trait | Status |
//! | :-- | :-- | :-- | :-- |
//! | microphysics | frozen EOS, opacity, neutrinos (`spyres-next-micro`) | `Eos`, `Opacity`, `Neutrino` | borrowed (oracle) |
//! | [`network`] | compiled `basic.net` (`spyres-next-net`, `#2228`), backward-Euler split burn | `BurnIntegrator` | rates borrowed; integration new |
//! | [`atm`] | grey Eddington `T(tau)` with fixed opacity at the centre of cell 0 | - | new; MESA `T_tau`/`Eddington`/`fixed` equivalent |
//! | [`mlt`] | Henyey mixing-length theory, Schwarzschild criterion | kernel | new |
//! | [`physics`] | Lagrangian hydrostatic structure rows, total-energy form | `Physics`, `RowContributor` | new |
//! | [`burn`], [`mixing`] | split burning and convective mixing (no `D` floor by default) | `BurnCoupling`, `Transport` | new |
//! | mesh | none: the starting mesh is kept (`FixedMesh`) | `Mesh` | **missing** |
//! | [`time`] | backward Euler, MESA-like varcontrol controller or a dt schedule, Newton policies, Lie splitting | `Integrator`, `Controller`, ... | new |
//! | winds | none | - | **missing** (MESA runs Reimers, about 1e-12 Msun/yr here) |
//! | [`run`] | evolution from a captured start state, history output | | |
//! | [`snap`] | plain-number encoding of component memory for restart snapshots | `Component::snapshot` | new |

#![forbid(unsafe_code)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::manual_midpoint)]

pub mod atm;
pub mod block_solve;
pub mod burn;
pub mod compose;
pub mod consts;
mod dense;
pub mod diag;
pub mod dual;
pub mod error;
pub mod linear;
pub mod mesa_limits;
pub mod mixing;
pub mod mlt;
pub mod network;
pub mod physics;
pub mod recipe;
pub mod refine;
pub mod remesh;
pub mod rowmicro;
pub mod run;
pub mod safeguards;
pub mod snap;
pub mod species;
pub mod time;
pub mod wind_mesh;
pub mod xa_limits;

pub use error::ToyError as StarError;
pub use recipe::{StarConfig, StarRecipe};

/// What this recipe leaves out or simplifies, written into every run's
/// output.
pub const MISSING: &[&str] = &[
    "mesh: no remeshing unless StarConfig::remesh (MESA remeshes every step); the remesher uses MESA's mesh functions without the burning-gradient reduction of delta, the smoothing of delta, the convective-boundary merge block (a composition-difference block instead) or the centre and surface cell limits",
    "winds: Reimers when enabled (reimers_eta > 0), lost from a thick outer layer of fixed composition by rescaling its cells (wind_mesh), no mass-change term in eps_grav",
    "composition: burn and mixing coupled implicitly, then the structure (Lie split); MESA couples all in one Newton",
    "burn: backward Euler at rho, T extrapolated linearly from the previous step (start-of-step on the first); eps_nuc in the structure solve at the iterate",
    "mixing: diffusion D = D_MLT implicit, split; no overshoot, no D floor (MESA defaults)",
    "surface: grey Eddington at the centre of cell 0; MESA applies T_tau at the face plus a half-cell correction",
    "energy: cell-centred P dV (the start-energy source is written on its own line)",
    "network: 8-species basic.net only (species constants fixed in species.rs)",
];
