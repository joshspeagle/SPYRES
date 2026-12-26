// SPDX-License-Identifier: GPL-3.0-or-later
//! Errors of toy-star runs. Every failure is reported; nothing is retried
//! with relaxed settings.

use std::fmt;

use spyres_next_engine::error::{ConfigError, EngineError, MicroError};

/// Failure of a toy-star run.
#[derive(Debug)]
pub enum ToyError {
    /// The engine failed (solver, microphysics, configuration).
    Engine(EngineError),
    /// The starting model could not be built.
    Model(String),
    /// The run took more accepted steps than allowed.
    MaxSteps {
        /// The step limit.
        limit: u64,
        /// Age reached (yr).
        age_yr: f64,
    },
    /// Writing outputs failed.
    Io(std::io::Error),
    /// A case hook ([`crate::hooks::StarHooks`]) met a branch it does not
    /// reproduce.
    Hook(String),
}

impl fmt::Display for ToyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(e) => write!(f, "engine: {e}"),
            Self::Model(m) => write!(f, "starting model: {m}"),
            Self::MaxSteps { limit, age_yr } => {
                write!(f, "step limit {limit} reached at age {age_yr:e} yr")
            }
            Self::Io(e) => write!(f, "output: {e}"),
            Self::Hook(m) => write!(f, "case hook: {m}"),
        }
    }
}

impl std::error::Error for ToyError {}

impl From<EngineError> for ToyError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

impl From<ConfigError> for ToyError {
    fn from(e: ConfigError) -> Self {
        Self::Engine(e.into())
    }
}

impl From<MicroError> for ToyError {
    fn from(e: MicroError) -> Self {
        Self::Engine(e.into())
    }
}

impl From<std::io::Error> for ToyError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
