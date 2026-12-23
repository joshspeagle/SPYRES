// SPDX-License-Identifier: GPL-3.0-or-later
//! Error type for `spyres-stella` (`#172`).

use std::fmt;

/// Errors returned by STELLA S1a (`eve2`) parsing, EOS, opacity, and I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StellaError {
    /// Input file or parameter parsing failed.
    Parse(String),
    /// Iteration failed to converge (upstream `STOP`).
    Convergence(String),
    /// Ion-fraction sum deviated beyond `epsurs` (upstream `STOP`).
    SumCheck(String),
    /// Requested branch or mode is outside the S1a scope.
    Unsupported(String),
    /// Invalid or unknown `StradIO` mode (`stradio.f:276-278`).
    UnknownStradIoMode(String),
    /// Unformatted record buffer ended early or failed length checks.
    Io(String),
    /// Hard failure raised by NAG `P01ABF` / `P01ABZ` (`p01abf.f`, `p01abz.f`).
    NagFailure {
        /// Originating NAG/Harwell routine name (for example `"M28Y12"`).
        routine: &'static str,
        /// Non-zero error code (`IFAIL` / `IERROR`).
        code: i32,
    },
}

impl fmt::Display for StellaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(msg) => write!(f, "stella parse error: {msg}"),
            Self::Convergence(msg) => {
                write!(f, "stella convergence error: {msg}")
            }
            Self::SumCheck(msg) => write!(f, "stella sum check error: {msg}"),
            Self::Unsupported(msg) => write!(f, "stella unsupported: {msg}"),
            Self::UnknownStradIoMode(mode) => {
                write!(f, "Unknown mode: {mode}")
            }
            Self::Io(msg) => write!(f, "stella io error: {msg}"),
            Self::NagFailure { routine, code } => {
                write!(f, "NAG hard failure in {routine}: IFAIL = {code}")
            }
        }
    }
}

impl std::error::Error for StellaError {}
