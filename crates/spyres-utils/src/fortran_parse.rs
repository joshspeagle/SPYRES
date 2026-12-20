// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran floating-point and integer token parsing utilities.

use std::borrow::Cow;
use std::fmt;

/// Error returned when a token cannot be parsed as a finite Fortran `f64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FortranFloatError {
    /// Raw string token that failed parsing.
    pub token: String,
}

impl fmt::Display for FortranFloatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid or non-finite Fortran float: {:?}", self.token)
    }
}

impl std::error::Error for FortranFloatError {}

/// Return whether `token` is an integer token (`^[+-]?\d+$`).
#[must_use]
pub fn is_integer_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let start = usize::from(bytes[0] == b'+' || bytes[0] == b'-');
    start < bytes.len() && bytes[start..].iter().all(u8::is_ascii_digit)
}

/// Return whether `token` is a Fortran floating-point literal (not an integer).
///
/// # Examples
/// ```
/// use spyres_utils::is_fortran_float_token;
///
/// assert!(is_fortran_float_token("8.2630874248383526D-04"));
/// assert!(is_fortran_float_token("-1.5000000000000000-100"));
/// assert!(!is_fortran_float_token("42"));
/// ```
#[must_use]
pub fn is_fortran_float_token(token: &str) -> bool {
    matches!(classify_float_token(token), Some(Ok(_)))
}

/// Normalize Fortran `d`/`D` or bare 2- to 3-digit exponents into IEEE syntax.
fn normalize_fortran_token(trimmed: &str) -> Cow<'_, str> {
    let base: Cow<'_, str> = if trimmed.contains(['d', 'D']) {
        Cow::Owned(trimmed.replace(['d', 'D'], "e"))
    } else {
        Cow::Borrowed(trimmed)
    };

    if !base.contains(['e', 'E']) && base.contains('.') {
        if let Some(idx) = base.rfind(['+', '-']).filter(|&i| i > 0) {
            let exp = &base.as_bytes()[idx + 1..];
            if (2..=3).contains(&exp.len())
                && exp.iter().all(u8::is_ascii_digit)
            {
                return Cow::Owned(format!(
                    "{}e{}",
                    &base[..idx],
                    &base[idx..]
                ));
            }
        }
    }
    base
}

/// Return whether `trimmed` is a case-insensitive `NaN`, `Inf`, or `Infinity`.
fn is_nonfinite_literal(trimmed: &str) -> bool {
    let core = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    core.eq_ignore_ascii_case("nan")
        || core.eq_ignore_ascii_case("inf")
        || core.eq_ignore_ascii_case("infinity")
}

/// Classify `token` as non-float (`None`), valid `f64`, or non-finite error.
#[must_use]
pub fn classify_float_token(
    token: &str,
) -> Option<Result<f64, FortranFloatError>> {
    let trimmed = token.trim();
    if is_nonfinite_literal(trimmed) {
        return Some(Err(FortranFloatError {
            token: token.to_owned(),
        }));
    }
    let normalized = normalize_fortran_token(trimmed);
    if !normalized.contains(['.', 'e', 'E']) {
        return None;
    }
    let val = normalized.parse::<f64>().ok()?;
    if !val.is_finite() {
        return Some(Err(FortranFloatError {
            token: token.to_owned(),
        }));
    }
    Some(Ok(val))
}

/// Parse a Fortran or IEEE-754 floating-point string into a finite `f64`.
///
/// Supports standard `e`/`E` scientific notation, Fortran `d`/`D` double
/// exponents, and bare 2- or 3-digit signed Fortran exponents.
///
/// # Errors
/// Returns [`FortranFloatError`] if `token` cannot be parsed as a finite `f64`.
///
/// # Examples
/// ```
/// use spyres_utils::parse_fortran_float;
///
/// let val = parse_fortran_float("2.3025850929940455D+00").unwrap();
/// assert!((val - std::f64::consts::LN_10).abs() < 1e-15);
/// ```
pub fn parse_fortran_float(token: &str) -> Result<f64, FortranFloatError> {
    let normalized = normalize_fortran_token(token.trim());
    let value: f64 = normalized.parse().map_err(|_| FortranFloatError {
        token: token.to_owned(),
    })?;
    if !value.is_finite() {
        return Err(FortranFloatError {
            token: token.to_owned(),
        });
    }
    Ok(value)
}

/// Single numeric record parsed from a MESA `test_output` file.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputRecord {
    /// 1-based line number in the source file.
    pub line_number: usize,
    /// Active section header preceding this record (empty if none).
    pub section: String,
    /// Text label preceding the integer indices and floating-point values.
    pub label: String,
    /// Integer indices preceding the floating-point values on the line.
    pub indices: Vec<i64>,
    /// Parsed IEEE-754 binary64 (`f64`) values.
    pub values: Vec<f64>,
}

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
/// Returns [`FortranFloatError`] if a floating-point token is non-finite.
///
/// # Examples
/// ```
/// use spyres_utils::parse_output_text;
///
/// let sample = " test1 T\n  f(2, 1)  8.2630874248383526D-04\n";
/// let records = parse_output_text(sample).unwrap();
/// assert_eq!(records.len(), 1);
/// assert_eq!(records[0].section, "test1 T");
/// assert_eq!(records[0].label, "f(2, 1)");
/// ```
pub fn parse_output_text(
    text: &str,
) -> Result<Vec<OutputRecord>, FortranFloatError> {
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

        records.push(OutputRecord {
            line_number,
            section: current_section.clone(),
            label: tokens[..cursor].join(" "),
            indices: int_indices,
            values: float_values,
        });
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        classify_float_token, is_fortran_float_token, is_integer_token,
        parse_fortran_float, parse_output_text,
    };

    #[test]
    fn test_is_integer_token_accepts_signed_digits_only() {
        assert!(is_integer_token("42"));
        assert!(is_integer_token("+7"));
        assert!(is_integer_token("-102"));
        assert!(!is_integer_token(""));
        assert!(!is_integer_token("+"));
        assert!(!is_integer_token("-"));
        assert!(!is_integer_token("1.0"));
        assert!(!is_integer_token("1-100"));
        assert!(!is_integer_token(" 42"));
    }

    #[test]
    fn test_parse_fortran_float_handles_d_e_and_bare_exponents() {
        let pi = parse_fortran_float("3.1415926535897931E+00").unwrap();
        assert!((pi - std::f64::consts::PI).abs() < 1e-15);

        let d_val = parse_fortran_float("-8.2630874248383526D-04").unwrap();
        assert!((d_val - (-8.263_087_424_838_353e-4)).abs() < 1e-19);

        let bare3 = parse_fortran_float("1.2500000000000000-102").unwrap();
        assert!((bare3 - 1.25e-102).abs() < 1e-117);

        let bare2 = parse_fortran_float("-2.5+12").unwrap();
        assert_eq!(bare2, -2.5e12);

        assert!(is_fortran_float_token("8.2630874248383526D-04"));
        assert!(is_fortran_float_token("-1.5000000000000000-100"));
        assert!(!is_fortran_float_token("42"));
        assert!(!is_fortran_float_token("1-100"));
        assert!(!is_fortran_float_token("1.0D"));
        assert!(!is_fortran_float_token("NaN"));
        assert!(!is_fortran_float_token("Inf"));
        assert!(!is_fortran_float_token("1.0D+500"));

        assert!(classify_float_token("42").is_none());
        assert!(matches!(classify_float_token("NaN"), Some(Err(_))));
        assert!(matches!(classify_float_token("-infinity"), Some(Err(_))));
        assert!(matches!(classify_float_token("1.0D+500"), Some(Err(_))));

        assert!(parse_fortran_float("NaN").is_err());
        assert!(parse_fortran_float("Inf").is_err());
        assert!(parse_fortran_float("1.0e500").is_err());
        assert!(parse_fortran_float("").is_err());
        assert!(parse_fortran_float("   ").is_err());
    }

    #[test]
    fn test_parse_output_text_handles_sections_indices_and_separators() {
        let sample = "\
---
 test1 T
  f(2, 1)  3  4  8.2630874248383526D-04  -1.5+02
===
";
        let records = parse_output_text(sample).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].line_number, 3);
        assert_eq!(records[0].section, "test1 T");
        assert_eq!(records[0].label, "f(2, 1)");
        assert_eq!(records[0].indices, vec![3, 4]);
        assert!((records[0].values[0] - 8.263_087_424_838_353e-4).abs() < 1e-19);
        assert_eq!(records[0].values[1], -150.0);
        assert!(parse_output_text("bad NaN\n").is_err());
    }

    proptest! {
        #[test]
        fn prop_fortran_d_exponent_roundtrips(
            mantissa in -9.999_999_999_f64..9.999_999_999_f64,
            exponent in -200_i32..200_i32,
        ) {
            let formatted = format!("{mantissa:.14}D{exponent:+03}");
            let expected: f64 =
                format!("{mantissa:.14}e{exponent:+03}").parse().unwrap();
            let parsed = parse_fortran_float(&formatted).unwrap();
            prop_assert_eq!(parsed.to_bits(), expected.to_bits());
        }

        #[test]
        fn prop_fortran_bare_exponent_roundtrips(
            mantissa in -9.999_999_999_f64..9.999_999_999_f64,
            exponent in -200_i32..200_i32,
        ) {
            let formatted = format!("{mantissa:.14}{exponent:+03}");
            let expected: f64 =
                format!("{mantissa:.14}e{exponent:+03}").parse().unwrap();
            let parsed = parse_fortran_float(&formatted).unwrap();
            prop_assert_eq!(parsed.to_bits(), expected.to_bits());
        }
    }
}
