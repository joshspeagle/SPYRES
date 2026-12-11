// SPDX-License-Identifier: GPL-3.0-or-later
//! gfortran list-directed output (`write(*,*)`) of default `REAL` and
//! `INTEGER` items, so that the messages the OP routines print can be compared
//! with MESA's output line for line (`#286`).
//!
//! Measured with the MESA SDK `x86_64-linux-26.6.1` gfortran 15.2.0: a record
//! starts with a blank; every numeric item is preceded by a blank separator;
//! a default `REAL` takes 16 columns, written as `F12.d` plus four blanks
//! with nine significant digits when $0.1 \le |x| < 10^9$ after rounding, and
//! as `1PE16.8E2` otherwise; a default `INTEGER` is right-justified in 11
//! columns. With `-fno-sign-zero` a negative zero prints without its sign.

/// One default-`REAL` item with its leading separator.
#[must_use]
pub fn real4(x: f32) -> String {
    if x.is_nan() {
        return format!(" {:>16}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!(" {s:>16}");
    }
    if x == 0.0 {
        return format!(" {:>12}    ", "0.00000000");
    }
    // Nine significant digits; the exponent after rounding decides the form.
    let sci = format!("{:.8e}", x.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    if (-1..=8).contains(&e) {
        let decimals = usize::try_from(8 - e).unwrap_or(0);
        let mut f = format!("{x:.decimals$}");
        if decimals == 0 {
            f.push('.');
        }
        format!(" {f:>12}    ")
    } else {
        let sign = if x < 0.0 { "-" } else { "" };
        let esign = if e < 0 { '-' } else { '+' };
        let num = format!("{sign}{mant}E{esign}{:02}", e.unsigned_abs());
        format!(" {num:>16}")
    }
}

/// One default-`INTEGER` item with its leading separator.
#[must_use]
pub fn int(i: i32) -> String {
    format!(" {i:>11}")
}

/// One `1PD26.16` item (MESA's `formats` include, e.g. format `2`:
/// `(a55,i12,99(1pd26.16))`): 17 significant digits, a `D` exponent of two
/// digits, or three digits without the letter when the exponent exceeds 99.
#[must_use]
pub fn d26_16(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!("{s:>26}");
    }
    let x = if x == 0.0 { 0.0 } else { x };
    let sci = format!("{x:.16e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    let sign = if e < 0 { '-' } else { '+' };
    let ea = e.unsigned_abs();
    let num = if ea > 99 {
        format!("{mant}{sign}{ea:03}")
    } else {
        format!("{mant}D{sign}{ea:02}")
    };
    format!("{num:>26}")
}

/// An `A55` item: right-justified in 55 columns.
#[must_use]
pub fn a55(s: &str) -> String {
    format!("{s:>55}")
}

/// An `Aw` item: right-justified in `w` columns, or its leftmost `w`
/// characters when it is longer, as gfortran writes a character item.
#[must_use]
pub fn a_w(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w {
        s.chars().take(w).collect()
    } else {
        format!("{s:>w$}")
    }
}

/// An `Iw` item: right-justified in `w` columns, or `w` asterisks when the
/// value needs more.
#[must_use]
pub fn i_w(i: i64, w: usize) -> String {
    let s = i.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

/// One `E20.10` item as the SDK gfortran writes it: `0.` and ten
/// significant digits, then `E` and a signed two-digit exponent, or a
/// signed three-digit exponent without the letter beyond 99; zero is
/// `0.0000000000E+00` and, with `-fno-sign-zero`, carries no sign.
#[must_use]
pub fn e20_10(x: f64) -> String {
    if let Some(s) = non_finite(x, 20) {
        return s;
    }
    if x == 0.0 {
        return format!("{:>20}", "0.0000000000E+00");
    }
    // `d.ddddddddd` is `0.dddddddddd` times ten: the exponent goes up by one.
    let sci = format!("{:.9e}", x.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse::<i32>().unwrap_or(0) + 1;
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let sign = if x < 0.0 { "-" } else { "" };
    let esign = if e < 0 { '-' } else { '+' };
    let ea = e.unsigned_abs();
    let num = if ea > 99 {
        format!("{sign}0.{digits}{esign}{ea:03}")
    } else {
        format!("{sign}0.{digits}E{esign}{ea:02}")
    };
    format!("{num:>20}")
}

/// One `F20.10` item as the SDK gfortran writes it: ten decimals with a
/// leading `0` before the point when the value is below one, twenty
/// asterisks when the number does not fit, and, with `-fno-sign-zero`, no
/// sign on a value that rounds to zero.
#[must_use]
pub fn f20_10(x: f64) -> String {
    if let Some(s) = non_finite(x, 20) {
        return s;
    }
    let mut s = format!("{:.10}", x.abs());
    let rounds_to_zero = s.chars().all(|c| c == '0' || c == '.');
    if x.is_sign_negative() && !rounds_to_zero {
        s.insert(0, '-');
    }
    if s.len() > 20 {
        "*".repeat(20)
    } else {
        format!("{s:>20}")
    }
}

/// gfortran's `NaN`, `Infinity` and `-Infinity` right-justified in `w`
/// columns (`w >= 9`).
fn non_finite(x: f64, w: usize) -> Option<String> {
    if x.is_nan() {
        Some(format!("{:>w$}", "NaN"))
    } else if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        Some(format!("{s:>w$}"))
    } else {
        None
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_fortran_write.rs"]
mod tests;
