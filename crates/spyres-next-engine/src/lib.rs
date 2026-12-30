// SPDX-License-Identifier: GPL-3.0-or-later
//! Recipe, component interfaces and step driver of the clean-slate `spyres`
//! engine (`v0.3.0`, `#2205`).
//!
//! The engine is generic over a **recipe** ([`recipe::Recipe`]: one
//! implementation per component), a set of user **extras**
//! ([`extras::Extras`]) and a **math policy**
//! ([`spyres_next_num::MathPolicy`]), all statically dispatched. Comparing
//! two methods is a recipe change, never a rewrite.
//!
//! | Module | Component | Phase 1 prototype |
//! | :-- | :-- | :-- |
//! | [`state`] | state, layout, double buffer | core v0, `I0.9` |
//! | [`micro`] | microphysics providers | `P-KERN`, `P-BURN`, `P-DIFF` |
//! | [`kernel`] | pure per-zone kernels | `P-KERN` |
//! | [`physics`] | structure equations | core v0, `P-KERN` |
//! | [`assembly`] | Newton-system assembly | core v0 |
//! | [`newton`] | nonlinear solver | `P-NEWTON` (with `P-LIN` reuse) |
//! | [`time`] | integrator, controller, step-size limits, events | `P-TIME` |
//! | [`mesh`] | mesh strategy | `P-MESH` |
//! | [`split`] | operator splitting | `P-SPLIT` |
//! | [`burn`] | burn regimes and coupling | `P-BURN`, `P-GPU` |
//! | [`transport`] | mixing, diffusion, rotation | `P-SPLIT`, `P-DIFF` |
//! | [`products`] | mixing, boundaries and burn energy shared between components | `P-SPLIT`, `P-MESH` |
//! | [`dial`], [`budget`] | speed preset, error budget, confidence | `P-TIME`, `#2207` |
//! | [`extras`] | user hooks | core v0 (`#2002`) |
//! | [`engine`] | the step driver | `I0.11` |
//! | [`noop`] | the no-op reference recipe (tests, lab timing smoke) | `I0.10`, `I0.4` |
//!
//! The linear solver trait lives in `spyres-next-num`
//! ([`spyres_next_num::BlockTridiagonalSolver`], `P-LIN`). The interfaces are
//! specified in `docs/design/spyres-engine-interfaces.md` (`I0.10`,
//! `#2220`); changes go through that RFC.

#![forbid(unsafe_code)]

pub mod assembly;
pub mod budget;
pub mod burn;
pub mod dial;
pub mod engine;
pub mod error;
pub mod extras;
pub mod kernel;
pub mod krylov;
pub mod mesh;
pub mod micro;
pub mod newton;
pub mod noop;
pub mod physics;
pub mod products;
pub mod recipe;
pub mod split;
pub mod state;
pub mod time;
pub mod timers;
pub mod transport;

pub use engine::{Engine, EngineSettings, Nuclide, RemeshRefresh, StepOutcome};
pub use error::EngineError;
pub use newton::EvalBackoff;
pub use recipe::{Component, Components, Recipe};
