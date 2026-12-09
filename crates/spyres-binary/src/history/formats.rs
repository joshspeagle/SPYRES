// SPDX-License-Identifier: GPL-3.0-or-later
//! The `history_dbl_format`, `history_int_format` and `history_txt_format`
//! edit descriptors of `binary_history.data`
//! (`binary/defaults/binary_controls.defaults:119-121`, read at
//! `binary/private/binary_history.f90:138-140`).
//!
//! The writes go through gfortran's formatted output. This module interprets
//! the descriptor forms those controls take, `(1pesW.DeE, 1x)` or
//! `(esW.DeE, 1x)` for reals, `(iW, 1x)` for integers and `(aW, 1x)` for
//! text, as gfortran writes them: right-justified in `W` columns, `W`
//! asterisks when the field does not fit, and no minus sign on zero (MESA
//! builds with `-fno-sign-zero`, `utils/makefile_header:132`).

use std::fmt::Write as _;

use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;

/// Parsed history edit descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryHistoryFormats {
    /// `ESw.dEe` width `w`.
    pub dbl_width: usize,
    /// `ESw.dEe` digits after the decimal point `d`.
    pub dbl_digits: usize,
    /// `ESw.dEe` exponent digits `e`.
    pub dbl_exp_digits: usize,
    /// `Iw` width.
    pub int_width: usize,
    /// `Aw` width.
    pub txt_width: usize,
}

impl Default for BinaryHistoryFormats {
    /// The defaults `(1pes32.16e3, 1x)`, `(i32, 1x)`, `(a32, 1x)`.
    fn default() -> Self {
        Self {
            dbl_width: 32,
            dbl_digits: 16,
            dbl_exp_digits: 3,
            int_width: 32,
            txt_width: 32,
        }
    }
}

fn descriptor_items(fmt: &str) -> Option<Vec<String>> {
    let compact: String = fmt
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    let inner = compact.strip_prefix('(')?.strip_suffix(')')?;
    let items: Vec<String> = inner.split(',').map(str::to_string).collect();
    // Every form ends with the `1x` separator.
    if items.len() == 2 && items[1] == "1x" {
        Some(items)
    } else {
        None
    }
}

fn parse_uint(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn unsupported(name: &str, fmt: &str) -> StarError {
    StarError::InvalidInput(format!(
        "{name} = '{fmt}': only the forms (1pesW.DeE, 1x), (iW, 1x) and \
         (aW, 1x) are interpreted (binary/private/binary_history.f90:138-140)"
    ))
}

impl BinaryHistoryFormats {
    /// Parses the three descriptors of `ctrl`.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] for a descriptor outside the forms above.
    pub fn from_controls(ctrl: &BinaryInlistControls) -> Result<Self, StarError> {
        let dbl = descriptor_items(&ctrl.history_dbl_format)
            .and_then(|it| {
                let d = it[0].strip_prefix("1p").unwrap_or(&it[0]);
                let d = d.strip_prefix("es")?;
                let (w, rest) = d.split_once('.')?;
                let (dd, e) = match rest.split_once('e') {
                    Some((dd, e)) => (dd, parse_uint(e)?),
                    None => (rest, 2),
                };
                Some((parse_uint(w)?, parse_uint(dd)?, e))
            })
            .ok_or_else(|| {
                unsupported("history_dbl_format", &ctrl.history_dbl_format)
            })?;
        let int_width = descriptor_items(&ctrl.history_int_format)
            .and_then(|it| parse_uint(it[0].strip_prefix('i')?))
            .ok_or_else(|| {
                unsupported("history_int_format", &ctrl.history_int_format)
            })?;
        let txt_width = descriptor_items(&ctrl.history_txt_format)
            .and_then(|it| parse_uint(it[0].strip_prefix('a')?))
            .ok_or_else(|| {
                unsupported("history_txt_format", &ctrl.history_txt_format)
            })?;
        Ok(Self {
            dbl_width: dbl.0,
            dbl_digits: dbl.1,
            dbl_exp_digits: dbl.2,
            int_width,
            txt_width,
        })
    }

    fn push_field(out: &mut String, token: &str, width: usize) {
        if token.len() > width {
            for _ in 0..width {
                out.push('*');
            }
        } else {
            let _ = write!(out, "{token:>width$}");
        }
        out.push(' ');
    }

    /// Writes `x` with the real descriptor and its `1x`.
    pub fn write_dbl(&self, out: &mut String, x: f64) {
        let token = if x.is_nan() {
            String::from("NaN")
        } else if x.is_infinite() {
            String::from(if x > 0.0 { "Infinity" } else { "-Infinity" })
        } else {
            let v = if x == 0.0 { 0.0 } else { x };
            let d = self.dbl_digits;
            let raw = format!("{v:.d$E}");
            match raw.split_once('E') {
                Some((mant, exp_s)) => {
                    let exp: i32 = exp_s.parse().unwrap_or(0);
                    let digits = exp.unsigned_abs().to_string();
                    if digits.len() > self.dbl_exp_digits {
                        "*".repeat(self.dbl_width + 1)
                    } else {
                        let sign = if exp < 0 { '-' } else { '+' };
                        format!(
                            "{mant}E{sign}{:0>w$}",
                            digits,
                            w = self.dbl_exp_digits
                        )
                    }
                }
                None => raw,
            }
        };
        Self::push_field(out, &token, self.dbl_width);
    }

    /// Writes `v` with the integer descriptor and its `1x`.
    pub fn write_int(&self, out: &mut String, v: i64) {
        Self::push_field(out, &v.to_string(), self.int_width);
    }

    /// Writes `s` with the text descriptor and its `1x`; an `A` field
    /// narrower than the text keeps its leftmost `w` characters.
    pub fn write_txt(&self, out: &mut String, s: &str) {
        let w = self.txt_width;
        let t: String = s.chars().take(w).collect();
        let _ = write!(out, "{t:>w$} ");
    }
}

#[cfg(test)]
mod tests {
    use super::BinaryHistoryFormats;
    use crate::inlist::controls::BinaryInlistControls;
    use spyres_star::format_mesa_dbl_width;

    #[test]
    fn default_descriptors_match_width_32_writer() {
        let f =
            BinaryHistoryFormats::from_controls(&BinaryInlistControls::default())
                .unwrap();
        assert_eq!(f, BinaryHistoryFormats::default());
        for x in [1.0, -2.5e-300, 6.02214076e23, 0.0, -0.0, 1.0e99] {
            let mut out = String::new();
            f.write_dbl(&mut out, x);
            assert_eq!(out, format_mesa_dbl_width(x, 32), "x = {x:e}");
        }
    }

    #[test]
    fn other_widths_digits_and_overflow_fields() {
        let ctrl = BinaryInlistControls {
            history_dbl_format: String::from("(1pes12.4e2, 1x)"),
            history_int_format: String::from("(i3, 1x)"),
            history_txt_format: String::from("(A5,1X)"),
            ..BinaryInlistControls::default()
        };
        let f = BinaryHistoryFormats::from_controls(&ctrl).unwrap();
        let mut out = String::new();
        f.write_dbl(&mut out, -1.23456e-7);
        f.write_dbl(&mut out, 1.0e150);
        f.write_int(&mut out, 1234);
        f.write_txt(&mut out, "abcdefg");
        assert_eq!(out, " -1.2346E-07 ************ *** abcde ");
    }

    #[test]
    fn uninterpreted_descriptor_is_an_error() {
        let ctrl = BinaryInlistControls {
            history_dbl_format: String::from("(f20.5, 1x)"),
            ..BinaryInlistControls::default()
        };
        assert!(BinaryHistoryFormats::from_controls(&ctrl).is_err());
    }
}
