// SPDX-License-Identifier: GPL-3.0-or-later
//! Errors of the capture loader. Every malformed, missing or inconsistent
//! input is an error; nothing is defaulted or skipped silently.

use std::fmt;

use spyres_next_engine::error::ConfigError;

/// Failure to read, verify, parse or map a capture.
#[derive(Debug)]
pub enum CaptureError {
    /// A file could not be read.
    Io {
        /// Path as given.
        path: String,
        /// The operating system's message.
        message: String,
    },
    /// The manifest is not valid `spyres-capture/1`.
    Manifest(String),
    /// A listed file does not match its recorded size or SHA-256.
    HashMismatch {
        /// Path relative to the snapshot directory.
        path: String,
        /// Recorded digest.
        expected: String,
        /// Digest of the file on disk.
        actual: String,
    },
    /// A step-dump line does not match the documented record layout.
    Parse {
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// The capture has no record of the requested quantity.
    Missing(String),
    /// A frozen solver variable has no counterpart in the new state.
    UnsupportedVariable(String),
    /// Lengths or layouts disagree.
    Shape(String),
    /// The new engine rejected the loaded state or layout.
    Config(ConfigError),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "{path}: {message}"),
            Self::Manifest(m) => write!(f, "invalid capture manifest: {m}"),
            Self::HashMismatch {
                path,
                expected,
                actual,
            } => write!(
                f,
                "{path}: SHA-256 {actual} does not match recorded {expected}"
            ),
            Self::Parse { line, message } => {
                write!(f, "step dump line {line}: {message}")
            }
            Self::Missing(m) => write!(f, "not in the capture: {m}"),
            Self::UnsupportedVariable(v) => write!(
                f,
                "frozen solver variable {v:?} has no counterpart in State"
            ),
            Self::Shape(m) => write!(f, "shape mismatch: {m}"),
            Self::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CaptureError {}

impl From<ConfigError> for CaptureError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}
