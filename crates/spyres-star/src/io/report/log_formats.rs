// SPDX-License-Identifier: GPL-3.0-or-later
//! The edit descriptors of `history.data` and `profileN.data`:
//! `star_history_{dbl,int,txt}_format` (read at
//! `star/private/history.f90:93-95`) and `profile_{dbl,int,txt}_format`
//! (`star/private/profile.f90:390-392`), defaults `(1pes40.16e3, 1x)`,
//! `(i40, 1x)` and `(a40, 1x)` (`star/defaults/controls.defaults:275-295,
//! 378-398`).
//!
//! Each value is one `write(io, fmt=..., advance='no')`, so a line is a
//! single record that successive writes extend. The default descriptors are
//! written by the fixed-width writers of [`super::format`]; any other format
//! is interpreted by [`spyres_utils::fortran_format`], which follows
//! gfortran's formatted output.

use spyres_utils::fortran_format::{FortranFormat, FortranValue};

use super::format::{
    write_fortran_1pes_e3, write_mesa_int_width, write_mesa_txt_width,
    STAR_LOG_COL_WIDTH,
};
use crate::controls::{StarControls, StarError};

/// Upstream's default real descriptor (`controls.defaults:275, 378`).
const DEFAULT_DBL: &str = "(1pes40.16e3, 1x)";
/// Upstream's default integer descriptor (`controls.defaults:285, 388`).
const DEFAULT_INT: &str = "(i40, 1x)";
/// Upstream's default text descriptor (`controls.defaults:295, 398`).
const DEFAULT_TXT: &str = "(a40, 1x)";

/// The three edit descriptors of a star log file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StarLogFormats {
    /// The upstream defaults, written by the fixed-width writers.
    Default,
    /// User formats, interpreted as gfortran does.
    Custom {
        /// `*_dbl_format`.
        dbl: FortranFormat,
        /// `*_int_format`.
        int: FortranFormat,
        /// `*_txt_format`.
        txt: FortranFormat,
    },
}

/// A header item value: `write_string` quotes a text value, `write_integer`
/// and `write_val` write numbers (`star/private/history.f90:1189-1236`,
/// `star/private/profile.f90:727-775`).
#[derive(Debug, Clone, PartialEq)]
pub enum LogHeaderValue {
    /// Text, written as `'"' // trim(val) // '"'` with the text format.
    Str(String),
    /// Integer, written with the integer format.
    Int(i64),
    /// Real, written with the real format.
    Dbl(f64),
}

fn parse_checked(
    name: &str,
    fmt: &str,
    probe: FortranValue<'_>,
) -> Result<FortranFormat, StarError> {
    let parsed = FortranFormat::parse(fmt).map_err(|e| {
        StarError::InvalidInput(format!("{name} = '{fmt}': {e}"))
    })?;
    // A descriptor that cannot take the value type stops gfortran at the
    // first write upstream.
    parsed.write(&mut String::new(), probe).map_err(|e| {
        StarError::InvalidInput(format!("{name} = '{fmt}': {e}"))
    })?;
    Ok(parsed)
}

impl StarLogFormats {
    /// Parses the three formats, `names` naming the controls in errors.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] for a malformed format, an unsupported
    /// edit descriptor, or one that cannot write the value type (real,
    /// integer or text) the writer passes it.
    pub fn parse(
        names: [&str; 3],
        dbl: &str,
        int: &str,
        txt: &str,
    ) -> Result<Self, StarError> {
        if dbl == DEFAULT_DBL && int == DEFAULT_INT && txt == DEFAULT_TXT {
            return Ok(Self::Default);
        }
        Ok(Self::Custom {
            dbl: parse_checked(names[0], dbl, FortranValue::Real(1.0))?,
            int: parse_checked(names[1], int, FortranValue::Int(1))?,
            txt: parse_checked(names[2], txt, FortranValue::Str("x"))?,
        })
    }

    /// `star_history_{dbl,int,txt}_format` (`star/private/history.f90:93-95`).
    ///
    /// # Errors
    /// As [`Self::parse`].
    pub fn history(c: &StarControls) -> Result<Self, StarError> {
        let m = &c.misc;
        Self::parse(
            [
                "star_history_dbl_format",
                "star_history_int_format",
                "star_history_txt_format",
            ],
            m.star_history_dbl_format.trim_end(),
            m.star_history_int_format.trim_end(),
            m.star_history_txt_format.trim_end(),
        )
    }

    /// `profile_{dbl,int,txt}_format` (`star/private/profile.f90:390-392`).
    ///
    /// # Errors
    /// As [`Self::parse`].
    pub fn profile(c: &StarControls) -> Result<Self, StarError> {
        let m = &c.misc;
        Self::parse(
            [
                "profile_dbl_format",
                "profile_int_format",
                "profile_txt_format",
            ],
            m.profile_dbl_format.trim_end(),
            m.profile_int_format.trim_end(),
            m.profile_txt_format.trim_end(),
        )
    }

    /// `write(io, fmt=dbl_fmt, advance='no') x`, with no bad-value
    /// substitution (callers apply upstream's).
    pub fn dbl(&self, out: &mut String, x: f64) {
        match self {
            Self::Default => write_fortran_1pes_e3(out, x, STAR_LOG_COL_WIDTH),
            Self::Custom { dbl, .. } => {
                // Checked against a real by `parse`.
                let _ = dbl.write(out, FortranValue::Real(x));
            }
        }
    }

    /// `write(io, fmt=int_fmt, advance='no') v`.
    pub fn int(&self, out: &mut String, v: i64) {
        match self {
            Self::Default => write_mesa_int_width(out, v, STAR_LOG_COL_WIDTH),
            Self::Custom { int, .. } => {
                let _ = int.write(out, FortranValue::Int(v));
            }
        }
    }

    /// `write(io, fmt=txt_fmt, advance='no') trim(s)`.
    pub fn txt(&self, out: &mut String, s: &str) {
        match self {
            Self::Default => write_mesa_txt_width(out, s, STAR_LOG_COL_WIDTH),
            Self::Custom { txt, .. } => {
                let _ = txt.write(out, FortranValue::Str(s.trim_end()));
            }
        }
    }

    /// Writes a header item value (`write_string`, `write_integer`,
    /// `write_val`, `star/private/history.f90:1189-1236`).
    pub fn header_value(&self, out: &mut String, v: &LogHeaderValue) {
        match v {
            LogHeaderValue::Str(s) => {
                self.txt(out, &format!("\"{}\"", s.trim()));
            }
            LogHeaderValue::Int(i) => self.int(out, *i),
            LogHeaderValue::Dbl(x) => self.dbl(out, *x),
        }
    }

    /// The six header lines: item numbers, item names, item values, a blank
    /// line, column numbers and column names, each line one record ended by
    /// `write(io, *)` (`star/private/history.f90:378-405, 469-484`,
    /// `star/private/profile.f90:600-660`).
    pub fn push_header(
        &self,
        out: &mut String,
        items: &[(&str, LogHeaderValue)],
        col_names: &[&str],
    ) {
        for idx in 1..=items.len() {
            self.int(out, idx as i64);
        }
        out.push('\n');
        for (name, _) in items {
            self.txt(out, name);
        }
        out.push('\n');
        for (_, v) in items {
            self.header_value(out, v);
        }
        out.push('\n');
        out.push('\n');
        for idx in 1..=col_names.len() {
            self.int(out, idx as i64);
        }
        out.push('\n');
        for name in col_names {
            self.txt(out, name);
        }
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::{LogHeaderValue, StarLogFormats};
    use crate::io::report::format::{
        format_mesa_dbl, format_mesa_header_str, format_mesa_int,
        push_mesa_6line_header,
    };

    const NAMES: [&str; 3] = ["dbl", "int", "txt"];

    #[test]
    fn default_strings_select_the_fixed_width_writers() {
        let f = StarLogFormats::parse(
            NAMES,
            "(1pes40.16e3, 1x)",
            "(i40, 1x)",
            "(a40, 1x)",
        )
        .unwrap();
        assert_eq!(f, StarLogFormats::Default);
        let items = [
            ("version_number", LogHeaderValue::Str("r26.4.1".into())),
            ("model_number", LogHeaderValue::Int(7)),
            ("msun", LogHeaderValue::Dbl(1.9884e33)),
        ];
        let mut got = String::new();
        f.push_header(&mut got, &items, &["a", "b"]);
        let pre = [
            ("version_number", format_mesa_header_str("r26.4.1")),
            ("model_number", format_mesa_int(7)),
            ("msun", format_mesa_dbl(1.9884e33)),
        ];
        let mut want = String::new();
        push_mesa_6line_header(&mut want, &pre, &["a", "b"], 40);
        assert_eq!(got, want);
    }

    #[test]
    fn same_descriptors_written_differently_give_the_same_text() {
        let custom = StarLogFormats::parse(
            NAMES,
            "(1PES40.16E3,1X)",
            "(I40,1X)",
            "(A40,1X)",
        )
        .unwrap();
        assert!(matches!(custom, StarLogFormats::Custom { .. }));
        for x in [1.0, -2.5e-300, 6.02214076e23, 0.0, -0.0, 1.0e99] {
            let (mut a, mut b) = (String::new(), String::new());
            custom.dbl(&mut a, x);
            StarLogFormats::Default.dbl(&mut b, x);
            assert_eq!(a, b, "x = {x:e}");
        }
        let (mut a, mut b) = (String::new(), String::new());
        custom.int(&mut a, -42);
        custom.txt(&mut a, "star_age");
        StarLogFormats::Default.int(&mut b, -42);
        StarLogFormats::Default.txt(&mut b, "star_age");
        assert_eq!(a, b);
    }

    #[test]
    fn narrow_formats_and_type_mismatch() {
        let f = StarLogFormats::parse(
            NAMES,
            "(1pes12.4e2, 1x)",
            "(i3, 1x)",
            "(a5, 1x)",
        )
        .unwrap();
        let mut out = String::new();
        f.dbl(&mut out, -1.23456e-7);
        f.int(&mut out, 1234);
        f.txt(&mut out, "abcdefg");
        assert_eq!(out, " -1.2346E-07 *** abcde ");
        assert!(StarLogFormats::parse(
            NAMES,
            "(1pes40.16e3, 1x)",
            "(f10.3)",
            "(a40, 1x)"
        )
        .is_err());
    }
}
