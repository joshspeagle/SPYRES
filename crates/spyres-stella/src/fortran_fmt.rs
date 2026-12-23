#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::if_same_then_else,
    clippy::cast_possible_wrap
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal gfortran-matching formatted and list-directed output helpers for
//! STELLA S1c-3 (`xstella6_mesa`; `#172`).

use spyres_math::powi_f90;

/// Format an integer with Fortran edit descriptor `I<width>`.
///
/// Overflows fill the field with `'*'`, matching `begradsep.f:316` /
/// `begtt.f:313` (`NSTMAX CHANGED:******`).
#[must_use]
pub(crate) fn fmt_i(val: i32, width: usize) -> String {
    let s = val.to_string();
    if s.len() > width {
        "*".repeat(width)
    } else {
        format!("{s:>width$}")
    }
}

/// Format a logical with Fortran edit descriptor `L<width>`.
#[must_use]
pub(crate) fn fmt_l(val: bool, width: usize) -> String {
    let ch = if val { "T" } else { "F" };
    format!("{ch:>width$}")
}

/// Format a string with fixed Fortran edit descriptor `A<width>`, padded on
/// the right (leading-text convention used in `stella/strad/` headers).
#[must_use]
pub(crate) fn fmt_a(s: &str, width: usize) -> String {
    if s.len() >= width {
        s[..width].to_string()
    } else {
        let mut out = String::with_capacity(width);
        out.push_str(s);
        for _ in s.len()..width {
            out.push(' ');
        }
        out
    }
}

/// Format a string with fixed Fortran output edit descriptor `A<width>`,
/// right-justified with leading spaces when shorter than `width` and
/// truncating to the leftmost `width` characters when longer (F2018 13.7.4).
#[must_use]
pub(crate) fn fmt_a_right(s: &str, width: usize) -> String {
    let char_len = s.chars().count();
    if char_len >= width {
        s.chars().take(width).collect()
    } else {
        let mut out = String::with_capacity(s.len() + (width - char_len));
        for _ in char_len..width {
            out.push(' ');
        }
        out.push_str(s);
        out
    }
}

/// Format a floating-point number with Fortran edit descriptor
/// `<scale_p>P,F<width>.<d>`.
///
/// Matches gfortran trailing decimal point for `d == 0`, sign preservation on
/// `-0.0`, and `'*'` overflow fill.
#[must_use]
pub(crate) fn fmt_f(val: f64, width: usize, d: usize, scale_p: i32) -> String {
    if !val.is_finite() {
        let s = if val.is_nan() {
            "NaN"
        } else if val.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        };
        return if s.len() > width {
            "*".repeat(width)
        } else {
            format!("{s:>width$}")
        };
    }
    let scaled = if scale_p == 0 {
        val
    } else {
        val * powi_f90(10.0, scale_p)
    };
    let mut s = if d == 0 {
        format!("{scaled:.0}.")
    } else {
        format!("{scaled:.d$}")
    };
    // Avoid "-0.00" only? Wait: gfortran keeps '-' on negative zero.
    if s.len() > width {
        s = "*".repeat(width);
    } else if s.len() < width {
        let pad = width - s.len();
        let mut out = String::with_capacity(width);
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(&s);
        s = out;
    }
    s
}

/// Format a floating-point number with Fortran edit descriptor
/// `<scale_p>P,E<width>.<d>` (default exponent width `e = 2`).
#[must_use]
pub(crate) fn fmt_e(val: f64, width: usize, d: usize, scale_p: i32) -> String {
    fmt_e_case(val, width, d, scale_p, true)
}

/// Format a floating-point number with Fortran edit descriptor
/// `<scale_p>P,D<width>.<d>` (default exponent width `e = 2`, `'D'` marker).
#[must_use]
pub(crate) fn fmt_d(val: f64, width: usize, d: usize, scale_p: i32) -> String {
    fmt_e_with_char(val, width, d, scale_p, 'D')
}

/// Format a floating-point number with Fortran edit descriptor
/// `<scale_p>P,e<width>.<d>` or `E<width>.<d>` (default `e = 2`).
#[must_use]
pub(crate) fn fmt_e_case(
    val: f64,
    width: usize,
    d: usize,
    scale_p: i32,
    uppercase: bool,
) -> String {
    fmt_e_with_char(val, width, d, scale_p, if uppercase { 'E' } else { 'e' })
}

fn fmt_e_with_char(
    val: f64,
    width: usize,
    d: usize,
    scale_p: i32,
    e_char: char,
) -> String {
    if !val.is_finite() {
        let s = if val.is_nan() {
            "NaN"
        } else if val.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        };
        return if s.len() > width {
            "*".repeat(width)
        } else {
            format!("{s:>width$}")
        };
    }
    let neg = val.is_sign_negative();
    let abs_val = val.abs();

    let (mant_str, exp) = if abs_val == 0.0 {
        if scale_p > 0 {
            let frac_d = d.saturating_sub((scale_p - 1) as usize);
            let mut m = String::new();
            for _ in 0..scale_p {
                m.push('0');
            }
            m.push('.');
            for _ in 0..frac_d {
                m.push('0');
            }
            (m, 0_i32)
        } else if scale_p == 0 {
            let mut m = String::from("0.");
            for _ in 0..d {
                m.push('0');
            }
            (m, 0_i32)
        } else {
            let mut m = String::from("0.");
            for _ in 0..d {
                m.push('0');
            }
            (m, 0_i32)
        }
    } else if scale_p > 0 {
        // p digits before decimal, (d - p + 1) digits after decimal (total sig = d + 1).
        let sig = d + 1;
        let (digits, mut dec_exp) = round_sig_digits(abs_val, sig);
        // Value is 0.<digits> * 10^dec_exp; with scale_p digits before '.':
        // shift exponent by -scale_p.
        dec_exp -= scale_p;
        let split = (scale_p as usize).min(digits.len());
        let mut m = String::with_capacity(digits.len() + 2);
        m.push_str(&digits[..split]);
        m.push('.');
        m.push_str(&digits[split..]);
        (m, dec_exp)
    } else if scale_p == 0 {
        let (digits, dec_exp) = round_sig_digits(abs_val, d);
        let mut m = String::with_capacity(digits.len() + 2);
        m.push_str("0.");
        m.push_str(&digits);
        (m, dec_exp)
    } else {
        // Negative scale factor p < 0: |p| leading zeros after decimal point.
        let lead_zeros = (-scale_p) as usize;
        let sig = d.saturating_sub(lead_zeros);
        let (digits, dec_exp) = if sig == 0 {
            (String::new(), 0_i32)
        } else {
            let (dg, ex) = round_sig_digits(abs_val, sig);
            (dg, ex + lead_zeros as i32)
        };
        let mut m = String::with_capacity(d + 2);
        m.push_str("0.");
        for _ in 0..lead_zeros.min(d) {
            m.push('0');
        }
        m.push_str(&digits);
        (m, dec_exp)
    };

    let sign_str = if neg { "-" } else { "" };
    let exp_sign = if exp < 0 { '-' } else { '+' };
    let exp_abs = exp.unsigned_abs();
    let exp_str = if exp_abs < 100 {
        format!("{e_char}{exp_sign}{exp_abs:02}")
    } else {
        // Default e=2 drops 'E' for 3-digit exponents in gfortran.
        format!("{exp_sign}{exp_abs:03}")
    };
    let s = format!("{sign_str}{mant_str}{exp_str}");
    if s.len() > width {
        "*".repeat(width)
    } else {
        format!("{s:>width$}")
    }
}

/// Format a floating-point number with Fortran edit descriptor
/// `<scale_p>P,G<width>.<d>` (Fortran 2003+ semantics matching gfortran).
#[must_use]
pub(crate) fn fmt_g(val: f64, width: usize, d: usize, scale_p: i32) -> String {
    if !val.is_finite() {
        return fmt_e(val, width, d, scale_p);
    }
    if val == 0.0 {
        let frac = d.saturating_sub(1);
        let fw = width.saturating_sub(4);
        let mut s = fmt_f(val, fw, frac, 0);
        if s.len() == fw && width >= 4 {
            s.push_str("    ");
            return s;
        }
        return fmt_e(val, width, d, scale_p);
    }
    let abs_val = val.abs();
    let (_, dec_exp) = round_sig_digits(abs_val, d);
    // Fortran G: value rounds to 0.<d digits> * 10^dec_exp; F form iff 0 <= dec_exp <= d.
    if (0..=(d as i32)).contains(&dec_exp) && width >= 4 {
        let fw = width - 4;
        let frac = (d as i32 - dec_exp) as usize;
        let mut s = fmt_f(val, fw, frac, 0);
        s.push_str("    ");
        s
    } else {
        fmt_e(val, width, d, scale_p)
    }
}

/// Format a floating-point number using gfortran list-directed `WRITE(u, *)`.
///
/// Matches gfortran `real(kind=8)` output (25-character field plus leading
/// separator space = 26 chars): `F20.<17-dec_exp>` + 5 spaces when
/// `0 <= dec_exp <= 17` (fixed `0.xxx` or `xx.xxx`), else `1P,E25.16e3`.
#[must_use]
pub(crate) fn fmt_list_f64(val: f64) -> String {
    if val == 0.0 {
        return if val.is_sign_negative() {
            "  -0.0000000000000000     ".to_string()
        } else {
            "   0.0000000000000000     ".to_string()
        };
    }
    let neg = val.is_sign_negative();
    let abs_val = val.abs();
    let (digits, dec_exp) = round_sig_digits(abs_val, 17);
    let sign = if neg { "-" } else { "" };
    let field = if (0..=17).contains(&dec_exp) {
        let split = dec_exp as usize;
        let core = if split == 0 {
            format!("{sign}0.{digits}")
        } else {
            format!("{sign}{}.{}", &digits[..split], &digits[split..])
        };
        format!("{core:>20}     ")
    } else {
        // Scientific: 1 digit before decimal, 16 after, 3-digit exponent.
        let exp = dec_exp - 1;
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let exp_abs = exp.unsigned_abs();
        let core = format!(
            "{sign}{}.{}E{exp_sign}{exp_abs:03}",
            &digits[..1],
            &digits[1..]
        );
        format!("{core:>25}")
    };
    format!(" {field}")
}

/// Format an integer using gfortran list-directed `WRITE(u, *)` (`I12`).
#[must_use]
pub(crate) fn fmt_list_i32(val: i32) -> String {
    format!("{val:12}")
}

/// Round a positive finite `f64` to exactly `sig` decimal significant digits
/// using Rust's exact decimal conversion (round-half-to-even).
///
/// Returns `(digits, dec_exp)` where the rounded value equals
/// `0.<digits> * 10^dec_exp` and `digits.len() == sig` (leading digit `'1'..='9'`).
fn round_sig_digits(abs_val: f64, sig: usize) -> (String, i32) {
    debug_assert!(abs_val > 0.0 && abs_val.is_finite());
    if sig == 0 {
        return (String::new(), 0);
    }
    let prec = sig - 1;
    let raw = format!("{abs_val:.prec$e}");
    let (mant, exp_part) = raw
        .split_once('e')
        .expect("scientific formatting always contains 'e'");
    let exp: i32 = exp_part.parse().expect("valid exponent");
    let mut digits = String::with_capacity(sig);
    for b in mant.bytes() {
        if b.is_ascii_digit() {
            digits.push(b as char);
        }
    }
    debug_assert_eq!(digits.len(), sig);
    (digits, exp + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_descriptors_match_gfortran_samples() {
        assert_eq!(fmt_i(999_999_900, 6), "******");
        assert_eq!(fmt_i(5896, 6), "  5896");
        assert_eq!(fmt_f(11.73, 6, 3, 0), "11.730");
        assert_eq!(fmt_f(446.0, 8, 0, 0), "    446.");
        assert_eq!(fmt_e(17.5306, 15, 5, 1), "    1.75306E+01");
        assert_eq!(fmt_e(1.0e-8, 10, 2, 1), "  1.00E-08");
        assert_eq!(fmt_e(1.0, 12, 5, 0), " 0.10000E+01");
        assert_eq!(fmt_d(-1.4806e-2, 13, 4, 1), "  -1.4806D-02");
        assert_eq!(fmt_a_right("t-t0", 13), "         t-t0");
        assert_eq!(fmt_g(163.21, 12, 5, 1), "  163.21    ");
        assert_eq!(fmt_g(446.0, 12, 3, 1), "    446.    ");
        assert_eq!(fmt_g(1.0, 10, 3, 1), "  1.00    ");
        assert_eq!(fmt_g(0.1, 10, 3, 0), " 0.100    ");
        assert_eq!(fmt_l(true, 15), "              T");
        assert_eq!(fmt_f(-0.000_389_933_61, 15, 5, 1), "       -0.00390");
    }

    #[test]
    fn fmt_a_right_truncates_leftmost_chars_and_pads_left() {
        assert_eq!(fmt_a_right("t-t0", 13), "         t-t0");
        assert_eq!(fmt_a_right("abcdef", 6), "abcdef");
        assert_eq!(fmt_a_right("abcdefgh", 5), "abcde");
        assert_eq!(fmt_a_right("abc", 0), "");
        assert_eq!(fmt_a_right("αβγδε", 3), "αβγ");
        assert_eq!(fmt_a_right("αβ", 4), "  αβ");
    }
}
