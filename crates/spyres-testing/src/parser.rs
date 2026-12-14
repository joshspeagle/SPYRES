// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran floating-point token and MESA `test_output` golden file parser.

use std::fs;
use std::path::Path;

use spyres_utils::fortran_parse::classify_float_token;
pub use spyres_utils::{
    is_fortran_float_token, is_integer_token, parse_fortran_float,
};

use crate::types::{GoldenError, GoldenRecord};

/// Return whether a trimmed line consists solely of separator characters.
fn is_separator_line(trimmed: &str) -> bool {
    !trimmed.is_empty()
        && trimmed
            .bytes()
            .all(|b| matches!(b, b' ' | b'\t' | b'-' | b'=' | b'#' | b'*'))
}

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
    let mut records = Vec::new();
    let mut current_section = String::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_number = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || is_separator_line(trimmed) {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let mut float_values = Vec::new();
        let mut cursor = tokens.len();
        while cursor > 0 {
            let Some(res) = classify_float_token(tokens[cursor - 1]) else {
                break;
            };
            float_values.push(res?);
            cursor -= 1;
        }

        if float_values.is_empty() {
            trimmed.clone_into(&mut current_section);
            continue;
        }
        float_values.reverse();

        let mut int_indices = Vec::new();
        while cursor > 0 && is_integer_token(tokens[cursor - 1]) {
            if let Ok(parsed_int) = tokens[cursor - 1].parse::<i64>() {
                int_indices.push(parsed_int);
                cursor -= 1;
            } else {
                break;
            }
        }
        int_indices.reverse();

        records.push(GoldenRecord {
            line_number,
            section: current_section.clone(),
            label: tokens[..cursor].join(" "),
            indices: int_indices,
            values: float_values,
        });
    }

    Ok(records)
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
