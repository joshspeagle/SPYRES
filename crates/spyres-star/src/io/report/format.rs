// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-width MESA `26.4.1` ASCII log formatters and column-list include
//! parsing (`star/private/history.f90` and `star/defaults/controls.defaults`).

use std::fmt::Write as _;

/// Default column width for `star` `history.data` and `profileN.data`
/// (`(1pes40.16e3, 1x)`, `(i40, 1x)`, `(a40, 1x)` in `star/defaults/controls.defaults:275-295, 378-398`).
pub const STAR_LOG_COL_WIDTH: usize = 40;

/// Upstream MESA `26.4.1` version string written in `history.data`, `profileN.data`,
/// and `binary_history.data` headers (`data/version_number`).
pub const MESA_REF_VERSION_NUMBER: &str = "r26.4.1";

/// The provenance items every SPYRES log header writes after
/// `version_number`, in upstream order (`compiler`, `build`,
/// `MESA_SDK_version`, `math_backend`, `date`; `star/private/history.f90:381-385`,
/// `star/private/profile.f90`, `binary/private/binary_history.f90`,
/// `astero/private/astero_def.f90:1281-1286`). Upstream fills the first three
/// from the compiler and SDK (`get_compiler_version`,
/// `get_mesasdk_version`, `star_private_def.f90:542-543`); SPYRES names its
/// own build there. These items are provenance and the history comparison
/// excludes them.
#[must_use]
pub fn header_provenance() -> [(&'static str, &'static str); 5] {
    [
        ("compiler", "rustc"),
        ("build", "spyres"),
        ("MESA_SDK_version", "spyres-0.1"),
        ("math_backend", spyres_math::numerics_mode().as_str()),
        ("date", run_date()),
    ]
}

/// The run date `YYYYMMDD`, set once per process as upstream's
/// `call date_and_time(date=date)` in `stardata_init`
/// (`star/private/star_private_def.f90:544`, also
/// `binary/private/binary_private_def.f90:250`).
///
/// Upstream's `date_and_time` gives the local date; this is the UTC date,
/// which differs only within the host's UTC offset of midnight.
#[must_use]
pub fn run_date() -> &'static str {
    static DATE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DATE.get_or_init(|| {
        // A host clock before 1970 reads as 1970-01-01.
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let (y, m, d) = civil_from_days(secs / 86_400);
        format!("{y:04}{m:02}{d:02}")
    })
}

/// Proleptic Gregorian `(year, month, day)` of `days` since 1970-01-01
/// (H. Hinnant's `civil_from_days`, for non-negative day counts).
const fn civil_from_days(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    (y, m, d)
}


/// Appends an IEEE-754 `f64` formatted with Fortran `(1pes<width>.16e3, 1x)`
/// scientific notation (`controls.defaults:275, 378`; non-finite values map to
/// `-1e99` per `star/private/history.f90:1158` and
/// `binary/private/binary_history.f90:434`) directly into `out`.
pub fn write_mesa_dbl_width(out: &mut String, x: f64, width: usize) {
    let v = if x.is_finite() { x } else { -1.0e99 };
    write_fortran_1pes_e3(out, v, width);
}

/// Appends `x` exactly as gfortran writes it with `(1pes<width>.16e3, 1x)`
/// and no bad-value substitution (`do_extra_col` and `do_abundance_col`,
/// `star/private/profile.f90:778-798, 906-941`): a NaN of either sign is
/// `NaN` and infinities are `Infinity` and `-Infinity`, right-justified;
/// zero of either sign is `0.0000000000000000E+000` because MESA compiles
/// with `-fno-sign-zero`. Checked against the gfortran oracle in
/// `benchmarks/fortran_mesa/star_log_format_oracle`.
pub fn write_fortran_1pes_e3(out: &mut String, x: f64, width: usize) {
    if x.is_nan() {
        let _ = write!(out, "{:>width$} ", "NaN");
        return;
    }
    if x.is_infinite() {
        let t = if x > 0.0 { "Infinity" } else { "-Infinity" };
        let _ = write!(out, "{t:>width$} ");
        return;
    }
    let v = if x == 0.0 { 0.0 } else { x };
    let mut raw = String::with_capacity(28);
    let _ = write!(raw, "{v:.16E}");
    if let Some((mant, exp_s)) = raw.split_once('E') {
        let exp: i32 = exp_s.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        // `mant` + `E` + sign + 3-digit exponent => exact token length `mant.len() + 5`.
        let tok_len = mant.len() + 5;
        for _ in 0..width.saturating_sub(tok_len) {
            out.push(' ');
        }
        out.push_str(mant);
        out.push('E');
        out.push(sign);
        let _ = write!(out, "{:03} ", exp.unsigned_abs());
    } else {
        let _ = write!(out, "{raw:>width$} ");
    }
}

/// Formats an IEEE-754 `f64` using Fortran `(1pes<width>.16e3, 1x)` scientific
/// notation (`star/private/history.f90:1158` and `binary/private/binary_history.f90:434`).
#[must_use]
pub fn format_mesa_dbl_width(x: f64, width: usize) -> String {
    let mut out = String::with_capacity(width + 1);
    write_mesa_dbl_width(&mut out, x, width);
    out
}

/// Formats an `f64` in 40-character `star` log width (`STAR_LOG_COL_WIDTH`).
#[must_use]
#[inline]
pub fn format_mesa_dbl(x: f64) -> String {
    format_mesa_dbl_width(x, STAR_LOG_COL_WIDTH)
}

/// Appends a 64-bit integer using Fortran `(i<width>, 1x)` directly into `out`.
#[inline]
pub fn write_mesa_int_width(out: &mut String, v: i64, width: usize) {
    let _ = write!(out, "{v:>width$} ");
}

/// Formats a 64-bit integer using Fortran `(i<width>, 1x)`.
#[must_use]
#[inline]
pub fn format_mesa_int_width(v: i64, width: usize) -> String {
    format!("{v:>width$} ")
}

/// Formats a 64-bit integer in 40-character `star` log width (`STAR_LOG_COL_WIDTH`).
#[must_use]
#[inline]
pub fn format_mesa_int(v: i64) -> String {
    format_mesa_int_width(v, STAR_LOG_COL_WIDTH)
}

/// Appends an unquoted identifier/label using Fortran `(a<width>, 1x)` into `out`.
#[inline]
/// A value longer than `width` is cut to its leftmost `width` characters,
/// as gfortran's `Aw` output does (`star_log_format_oracle` rows `A041`,
/// `A052`).
pub fn write_mesa_txt_width(out: &mut String, s: &str, width: usize) {
    let t = s.trim();
    let t = t.char_indices().nth(width).map_or(t, |(i, _)| &t[..i]);
    let _ = write!(out, "{t:>width$} ");
}

/// Formats a double-quoted header string value using Fortran `(a<width>, 1x)`
/// (`write_string` in `star/private/history.f90:1189` and `binary_history.f90:492`).
#[must_use]
#[inline]
pub fn format_mesa_header_str_width(s: &str, width: usize) -> String {
    let quoted = format!("\"{}\"", s.trim());
    let mut out = String::with_capacity(width + 1);
    write_mesa_txt_width(&mut out, &quoted, width);
    out
}

/// Formats a double-quoted header string in 40-character `star` log width.
#[must_use]
#[inline]
pub fn format_mesa_header_str(s: &str) -> String {
    format_mesa_header_str_width(s, STAR_LOG_COL_WIDTH)
}

/// Emits the standard 6-line MESA ASCII header (`history.data`, `profileN.data`,
/// or `binary_history.data`) at column width `width`.
pub fn push_mesa_6line_header(
    out: &mut String,
    hdr_items: &[(&str, String)],
    col_names: &[&str],
    width: usize,
) {
    for idx in 1..=hdr_items.len() {
        write_mesa_int_width(out, idx as i64, width);
    }
    out.push('\n');
    for (name, _) in hdr_items {
        write_mesa_txt_width(out, name, width);
    }
    out.push('\n');
    for (_, formatted_val) in hdr_items {
        out.push_str(formatted_val);
    }
    out.push('\n');
    out.push('\n');
    for idx in 1..=col_names.len() {
        write_mesa_int_width(out, idx as i64, width);
    }
    out.push('\n');
    for name in col_names {
        write_mesa_txt_width(out, name, width);
    }
    out.push('\n');
}

/// Parses a single single- or double-quoted argument (e.g. after `include`),
/// returning `None` if quotes are missing or any non-whitespace trailing tokens
/// follow the closing quote.
#[must_use]
pub fn parse_quoted_include_arg(rest: &str) -> Option<&str> {
    let t = rest.trim();
    let bytes = t.as_bytes();
    if bytes.len() >= 2
        && bytes[0] == bytes[bytes.len() - 1]
        && (bytes[0] == b'\'' || bytes[0] == b'"')
    {
        let inner = &t[1..t.len() - 1];
        if !inner.bytes().any(|b| b == bytes[0]) {
            return Some(inner);
        }
    }
    None
}

#[cfg(test)]
mod provenance_tests {
    use super::civil_from_days;

    #[test]
    fn test_civil_from_days_matches_known_calendar_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(20_819), (2027, 1, 1));
        assert_eq!(civil_from_days(20_818), (2026, 12, 31));
    }
}
