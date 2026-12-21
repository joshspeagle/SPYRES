// SPDX-License-Identifier: GPL-3.0-or-later
//! GNU Fortran edit-descriptor and list-directed formatting helpers mirrored
//! from `tests/case_extras/rsp_extras.py` and `tests/case_extras/_helpers.py`.

/// Formats `val` as gfortran's `Dw.d` edit descriptor (`0.dddddD+dd`).
///
/// Matches `rsp_extras._fortran_d` and MESA's `-fno-sign-zero` convention:
/// zero of either sign is unsigned, three-digit exponents drop `'D'`, fields
/// one column short drop the leading zero, and wider outputs become `width`
/// asterisks.
#[must_use]
pub fn fortran_d(val: f64, width: usize, digits: usize) -> String {
    if val.is_nan() {
        return format!("{:>width$}", "NaN");
    }
    if val.is_infinite() {
        let tok = if val < 0.0 { "-Infinity" } else { "Infinity" };
        return if tok.len() <= width {
            format!("{tok:>width$}")
        } else {
            "*".repeat(width)
        };
    }
    let sign = if val < 0.0 && val != 0.0 { "-" } else { "" };
    let (mant, exp_i) = if val == 0.0 {
        ("0".repeat(digits), 0_i32)
    } else {
        let (mant_s, exp_i) = split_sci_abs(val, digits.saturating_sub(1));
        (mant_s, exp_i + 1)
    };
    let exp_sign = if exp_i < 0 { '-' } else { '+' };
    let abs_exp = exp_i.unsigned_abs();
    let exp_part = if abs_exp <= 99 {
        format!("D{exp_sign}{abs_exp:02}")
    } else if abs_exp <= 999 {
        format!("{exp_sign}{abs_exp:03}")
    } else {
        return "*".repeat(width);
    };
    let full = format!("{sign}0.{mant}{exp_part}");
    if full.len() <= width {
        return format!("{full:>width$}");
    }
    let short = format!("{sign}.{mant}{exp_part}");
    if short.len() <= width {
        return format!("{short:>width$}");
    }
    "*".repeat(width)
}

/// Formats `val` as GNU Fortran `Ew.d` output (`0.ddddE+dd`).
///
/// Matches `tests.case_extras._helpers.fortran_e`: zero is unsigned, exponents
/// of magnitude 100 to 999 omit `'E'`, non-finite values are `NaN`,
/// `Infinity`, or `-Infinity` right-justified, and overflowing fields are
/// `width` asterisks.
#[must_use]
pub fn fortran_e(val: f64, width: usize, digits: usize) -> String {
    if val.is_nan() {
        return format!("{:>width$}", "NaN");
    }
    if val.is_infinite() {
        let tok = if val < 0.0 { "-Infinity" } else { "Infinity" };
        return if tok.len() <= width {
            format!("{tok:>width$}")
        } else {
            "*".repeat(width)
        };
    }
    if val == 0.0 {
        let body = format!("0.{}E+00", "0".repeat(digits));
        return format!("{body:>width$}");
    }
    let sign = if val < 0.0 { "-" } else { "" };
    let (mut shifted_digits, exp_raw) =
        split_sci_abs(val, digits.saturating_sub(1));
    shifted_digits.truncate(digits);
    let exp_i = exp_raw + 1;
    let abs_exp = exp_i.unsigned_abs();
    let exp_sign = if exp_i < 0 { '-' } else { '+' };
    let exp_text = if abs_exp <= 99 {
        format!("E{exp_sign}{abs_exp:02}")
    } else if abs_exp <= 999 {
        format!("{exp_sign}{abs_exp:03}")
    } else {
        return "*".repeat(width);
    };
    let body = format!("{sign}0.{shifted_digits}{exp_text}");
    if body.len() <= width {
        format!("{body:>width$}")
    } else {
        "*".repeat(width)
    }
}

/// Formats `val` as Fortran `1pd<width>.<digits>` matching Python
/// `f"{val:{width}.{digits}E}".replace("E", "D")`.
#[must_use]
pub fn fmt_d(val: f64, width: usize, digits: usize) -> String {
    if val.is_nan() {
        return format!("{:>width$}", "nan");
    }
    if val.is_infinite() {
        let tok = if val < 0.0 { "-inf" } else { "inf" };
        return format!("{tok:>width$}");
    }
    let sign = if val.is_sign_negative() { "-" } else { "" };
    let sci = format!("{:.digits$E}", val.abs());
    let (mant_s, exp_s) = sci.split_once('E').unwrap_or((sci.as_str(), "0"));
    let exp_i = exp_s.parse::<i32>().unwrap_or(0);
    let exp_sign = if exp_i < 0 { '-' } else { '+' };
    let abs_exp = exp_i.unsigned_abs();
    let body = format!("{sign}{mant_s}D{exp_sign}{abs_exp:02}");
    format!("{body:>width$}")
}

/// Formats `val` as GNU Fortran list-directed `write(*,*)` `real(dp)`.
///
/// Mirrors `rsp_extras._fmt_list_real` (a leading separator blank plus a
/// 25-character `G25.17E3`-style field, 26 characters total, with
/// `-fno-sign-zero`).
#[must_use]
pub fn fmt_list_real(val: f64) -> String {
    if val.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if val.is_infinite() {
        let tok = if val < 0.0 { "-Infinity" } else { "Infinity" };
        return format!("{tok:>26}");
    }
    if val == 0.0 {
        let body = format!("0.{}", "0".repeat(16));
        return format!("{body:>21}     ");
    }
    let sign = if val < 0.0 { "-" } else { "" };
    let (digits, exp_i) = split_sci_abs(val, 16);
    if exp_i == -1 {
        let body = format!("{sign}0.{digits}");
        return format!("{body:>21}     ");
    }
    if (0..=16).contains(&exp_i) {
        let int_len = usize::try_from(exp_i + 1).unwrap_or(1);
        let (head, tail) = digits.split_at(int_len);
        let body = format!("{sign}{head}.{tail}");
        return format!("{body:>21}     ");
    }
    let exp_sign = if exp_i < 0 { '-' } else { '+' };
    let abs_exp = exp_i.unsigned_abs();
    let (lead, rest) = digits.split_at(1);
    let body = format!("{sign}{lead}.{rest}E{exp_sign}{abs_exp:03}");
    format!("{body:>26}")
}

/// Parses one token of a Fortran list-directed `read` into a real number.
///
/// Mirrors `rsp_extras._list_directed_real`: returns `Ok(Some(value))` for a
/// standard Fortran real literal (`E`/`e`/`D`/`d` exponent), `Ok(None)` for a
/// non-numeric identifier (equivalent to `iostat /= 0`), and `Err` for
/// unsupported list-directed syntax (`nan`/`inf`, repeat counts, quotes,
/// separators, or exponent without a letter).
///
/// # Errors
/// Returns a diagnostic string when `tok` uses unsupported list-directed
/// syntax.
pub fn list_directed_real(tok: &str) -> Result<Option<f64>, String> {
    if is_fortran_real(tok) {
        let normalized = tok.replace(['D', 'd'], "E");
        let parsed = normalized.parse::<f64>().map_err(|e| {
            format!("rsp_check_2nd_crossing: failed to parse real '{tok}': {e}")
        })?;
        return Ok(Some(parsed));
    }
    if is_fortran_name(tok) {
        let lower = tok.to_ascii_lowercase();
        if lower != "nan" && lower != "inf" && lower != "infinity" {
            return Ok(None);
        }
    }
    Err(format!(
        "rsp_check_2nd_crossing: list-directed token '{tok}' is not handled"
    ))
}

fn is_fortran_real(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let digits_before = consume_digits(bytes, &mut i);
    let mut digits_after = 0;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        digits_after = consume_digits(bytes, &mut i);
    }
    if digits_before == 0 && digits_after == 0 {
        return false;
    }
    if i < bytes.len() && matches!(bytes[i], b'E' | b'e' | b'D' | b'd') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        if consume_digits(bytes, &mut i) == 0 {
            return false;
        }
    }
    i == bytes.len()
}

fn is_fortran_name(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn split_sci_abs(val: f64, prec: usize) -> (String, i32) {
    let sci = format!("{:.prec$e}", val.abs());
    let (mant_s, exp_s) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let digits: String = mant_s.chars().filter(char::is_ascii_digit).collect();
    let exp_i = exp_s.parse::<i32>().unwrap_or(0);
    (digits, exp_i)
}

fn consume_digits(bytes: &[u8], pos: &mut usize) -> usize {
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    *pos - start
}
