// SPDX-License-Identifier: GPL-3.0-or-later
//! Loader of frozen-engine captures for the clean-slate `spyres` engine
//! (`v0.3.0` lab, `I0.9`, `#2219`).
//!
//! A capture is a local snapshot directory written by
//! `python -m spyres.lab.capture`: the files the frozen `mesa-26.4.1`
//! engine emitted through its existing diagnostic switches (mainly the
//! solver step dump), a history file, and a `manifest.toml` in the
//! `spyres-capture/1` format (`docs/design/capture-v1.md`). This crate reads
//! one back into the new engine's types so that prototypes can replay real
//! frozen-engine steps:
//!
//! - [`manifest`] parses and validates the manifest, and [`sha256`] checks
//!   every listed file against its recorded hash before anything is read;
//! - [`stepdump`] parses the step-dump record layout (`STATE`, `DM`, `AUX`,
//!   `EQU`, the solver scalar records and the `XTRA JAC_*` Jacobian
//!   records) into frozen-ordered arrays;
//! - [`mapping`] maps the frozen variable slots, zone order and block
//!   storage onto [`spyres_next_engine::state::State`],
//!   [`spyres_next_engine::state::Layout`] and
//!   [`spyres_next_num::BlockTridiagonal`], explicitly and by name;
//! - [`capture`] ties the three together for one snapshot directory.
//!
//! The crate depends on the frozen engine only through the documented file
//! formats: it reimplements the readers instead of linking the frozen
//! crates, which would pull the whole frozen star build into the lab. It
//! holds no test-case names (`#148`); cases are named only in the recipe
//! file and in the manifests of local snapshots.

#![forbid(unsafe_code)]

pub mod capture;
pub mod error;
pub mod manifest;
pub mod mapping;
pub mod sha256;
pub mod stepdump;

pub use capture::Capture;
pub use error::CaptureError;
pub use manifest::Manifest;
pub use mapping::{FrozenVar, VarMap};
pub use stepdump::StepDump;

/// Schema identifier of the snapshot manifest.
pub const SCHEMA: &str = "spyres-capture/1";
