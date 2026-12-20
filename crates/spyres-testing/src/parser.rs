// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran floating-point token and MESA `test_output` golden file parser.

use std::fs;
use std::path::Path;

pub use spyres_utils::{
    is_fortran_float_token, is_integer_token, parse_fortran_float,
};

use crate::types::{GoldenError, GoldenRecord};

/// Parse the text of a MESA `<pkg>/test/test_output` file into records.
///
/// # Errors
/// Returns [`GoldenError`] if a floating-point token is non-finite.
///
/// # Examples
/// ```
/// use spyres_testing::parse_golden_text;
///
/// let sample = " test1 T\n  f(2, 1)  8.2630874248383526D-04\n";
/// let records = parse_golden_text(sample).unwrap();
/// assert_eq!(records.len(), 1);
/// assert_eq!(records[0].section, "test1 T");
/// assert_eq!(records[0].label, "f(2, 1)");
/// ```
pub fn parse_golden_text(text: &str) -> Result<Vec<GoldenRecord>, GoldenError> {
    let records = spyres_utils::parse_output_text(text)?;
    Ok(records
        .into_iter()
        .map(|rec| GoldenRecord {
            line_number: rec.line_number,
            section: rec.section,
            label: rec.label,
            indices: rec.indices,
            values: rec.values,
        })
        .collect())
}

/// Read and parse a MESA `<pkg>/test/test_output` file from disk.
///
/// # Errors
/// Returns [`GoldenError::IoError`] if the file cannot be read, or
/// [`GoldenError::InvalidFloatToken`] on non-finite numeric tokens.
pub fn parse_golden_file(
    path: &Path,
) -> Result<Vec<GoldenRecord>, GoldenError> {
    let content =
        fs::read_to_string(path).map_err(|err| GoldenError::IoError {
            message: format!("{}: {err}", path.display()),
        })?;
    parse_golden_text(&content)
}

/// Stack uniform-width [`GoldenRecord`] rows into a `Vec<Vec<f64>>`.
///
/// # Errors
/// Returns [`GoldenError::ParityMismatch`] if `records` is empty or records
/// have differing column counts.
pub fn extract_golden_table(
    records: &[GoldenRecord],
) -> Result<Vec<Vec<f64>>, GoldenError> {
    let Some(first) = records.first() else {
        return Err(GoldenError::ParityMismatch {
            message: "cannot stack an empty GoldenRecord slice".to_owned(),
        });
    };
    let n_cols = first.values.len();
    let mut table = Vec::with_capacity(records.len());
    for rec in records {
        if rec.values.len() != n_cols {
            return Err(GoldenError::ParityMismatch {
                message: format!(
                    "inconsistent column count at line {}: \
                     expected {n_cols}, got {}",
                    rec.line_number,
                    rec.values.len()
                ),
            });
        }
        table.push(rec.values.clone());
    }
    Ok(table)
}
