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

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        classify_float_token, is_fortran_float_token, is_integer_token,
        parse_fortran_float,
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
