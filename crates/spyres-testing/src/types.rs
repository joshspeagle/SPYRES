// SPDX-License-Identifier: GPL-3.0-or-later
//! Data structures and error types for golden baseline parsing and parity checks.

use std::fmt;

/// Single numeric record parsed from a MESA `test_output` file.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldenRecord {
    /// 1-based line number in the source golden file.
    pub line_number: usize,
    /// Active section header preceding this record (empty if none).
    pub section: String,
    /// Text label preceding the integer indices and floating-point values.
    pub label: String,
    /// Integer indices preceding the floating-point values on the line.
    pub indices: Vec<i64>,
    /// Parsed IEEE-754 binary64 (`f64`) reference values.
    pub values: Vec<f64>,
}

/// Summary metrics from comparing two slices of [`GoldenRecord`] entries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoldenComparisonSummary {
    /// Total number of [`GoldenRecord`] entries compared.
    pub num_records: usize,
    /// Total number of scalar `f64` values compared across all records.
    pub num_values: usize,
    /// Maximum elementwise absolute error `|actual - expected|`.
    pub max_abs_error: f64,
    /// Maximum elementwise relative error
    /// `|actual - expected| / max(|expected|, atol)`.
    pub max_rel_error: f64,
}

/// Error returned when parsing or comparing golden baseline records.
#[derive(Clone, Debug, PartialEq)]
pub enum GoldenError {
    /// A token could not be parsed as a finite Fortran `f64` value.
    InvalidFloatToken {
        /// Raw string token that failed parsing.
        token: String,
    },
    /// An I/O error occurred while reading a golden file from disk.
    IoError {
        /// Human-readable error description.
        message: String,
    },
    /// Two value slices or record lists failed the numerical parity check.
    ParityMismatch {
        /// Detailed diagnostic message pinpointing the failing record/value.
        message: String,
    },
}

impl fmt::Display for GoldenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFloatToken { token } => {
                write!(f, "invalid or non-finite Fortran float: {token:?}")
            }
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::ParityMismatch { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for GoldenError {}

impl From<spyres_utils::FortranFloatError> for GoldenError {
    fn from(err: spyres_utils::FortranFloatError) -> Self {
        Self::InvalidFloatToken { token: err.token }
    }
}
