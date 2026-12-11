// SPDX-License-Identifier: GPL-3.0-or-later
//! The `history_dbl_format`, `history_int_format` and `history_txt_format`
//! edit descriptors of `binary_history.data`
//! (`binary/defaults/binary_controls.defaults:119-121`, read at
//! `binary/private/binary_history.f90:138-140`).
//!
//! Each value is written with one `write(io, fmt=..., advance='no')`
//! (`binary/private/binary_history.f90:430-437, 452-491`); the format strings
//! are interpreted by [`spyres_utils::fortran_format`], which follows
//! gfortran's formatted output.

use spyres_star::StarError;
use spyres_utils::fortran_format::{
    FortranFormat, FortranRecord, FortranValue,
};

use crate::inlist::controls::BinaryInlistControls;

/// Text written so far plus the current record of a run of
/// `advance='no'` writes, ended by `write(io, *)` (a newline).
#[derive(Debug, Clone, Default)]
pub struct HistoryText {
    done: String,
    rec: FortranRecord,
}

impl HistoryText {
    /// Ends the current record (`write(io, *)`,
    /// `binary/private/binary_history.f90:322-324, 335`).
    pub fn end_line(&mut self) {
        self.done.push_str(&self.rec.text());
        self.done.push('\n');
        self.rec = FortranRecord::default();
    }

    /// The text written, with any unfinished record.
    #[must_use]
    pub fn finish(mut self) -> String {
        self.done.push_str(&self.rec.text());
        self.done
    }
}

/// Parsed history edit descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryHistoryFormats {
    dbl: FortranFormat,
    int: FortranFormat,
    txt: FortranFormat,
}

impl Default for BinaryHistoryFormats {
    /// The defaults `(1pes32.16e3, 1x)`, `(i32, 1x)`, `(a32, 1x)`.
    fn default() -> Self {
        Self::from_controls(&BinaryInlistControls::default())
            .expect("default binary history formats are valid")
    }
}

fn parse_checked(
    name: &str,
    fmt: &str,
    probe: FortranValue<'_>,
) -> Result<FortranFormat, StarError> {
    let parsed = FortranFormat::parse(fmt).map_err(|e| {
        StarError::InvalidInput(format!("{name} = '{fmt}': {e}"))
    })?;
    // The descriptor that receives the value decides whether gfortran can
    // write it; a mismatch is a runtime error upstream at the first write.
    parsed.write(&mut String::new(), probe).map_err(|e| {
        StarError::InvalidInput(format!("{name} = '{fmt}': {e}"))
    })?;
    Ok(parsed)
}

impl BinaryHistoryFormats {
    /// Parses the three format strings of `ctrl`.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] for a malformed format, an unsupported
    /// edit descriptor, or a descriptor that cannot write the value type
    /// (real, integer or text) the history writer passes it.
    pub fn from_controls(
        ctrl: &BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Ok(Self {
            dbl: parse_checked(
                "history_dbl_format",
                &ctrl.history_dbl_format,
                FortranValue::Real(1.0),
            )?,
            int: parse_checked(
                "history_int_format",
                &ctrl.history_int_format,
                FortranValue::Int(1),
            )?,
            txt: parse_checked(
                "history_txt_format",
                &ctrl.history_txt_format,
                FortranValue::Str("x"),
            )?,
        })
    }

    /// Writes `x` with `history_dbl_format`.
    pub fn write_dbl(&self, out: &mut HistoryText, x: f64) {
        self.dbl
            .write_record(&mut out.done, &mut out.rec, FortranValue::Real(x))
            .expect("format checked by from_controls");
    }

    /// Writes `v` with `history_int_format`.
    pub fn write_int(&self, out: &mut HistoryText, v: i64) {
        self.int
            .write_record(&mut out.done, &mut out.rec, FortranValue::Int(v))
            .expect("format checked by from_controls");
    }

    /// Writes `s` with `history_txt_format`.
    pub fn write_txt(&self, out: &mut HistoryText, s: &str) {
        self.txt
            .write_record(&mut out.done, &mut out.rec, FortranValue::Str(s))
            .expect("format checked by from_controls");
    }
}

#[cfg(test)]
mod tests {
    use super::{BinaryHistoryFormats, HistoryText};
    use crate::inlist::controls::BinaryInlistControls;
    use spyres_star::format_mesa_dbl_width;

    #[test]
    fn default_descriptors_match_width_32_writer() {
        let f = BinaryHistoryFormats::default();
        for x in [1.0, -2.5e-300, 6.02214076e23, 0.0, -0.0, 1.0e99] {
            let mut out = HistoryText::default();
            f.write_dbl(&mut out, x);
            assert_eq!(out.finish(), format_mesa_dbl_width(x, 32), "x = {x:e}");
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
        let mut out = HistoryText::default();
        f.write_dbl(&mut out, -1.23456e-7);
        f.write_dbl(&mut out, 1.0e150);
        f.write_int(&mut out, 1234);
        f.write_txt(&mut out, "abcdefg");
        assert_eq!(out.finish(), " -1.2346E-07 ************ *** abcde ");
    }

    #[test]
    fn f_format_and_type_mismatch() {
        let ctrl = BinaryInlistControls {
            history_dbl_format: String::from("(f20.5, 1x)"),
            ..BinaryInlistControls::default()
        };
        let f = BinaryHistoryFormats::from_controls(&ctrl).unwrap();
        let mut out = HistoryText::default();
        f.write_dbl(&mut out, 2.5);
        assert_eq!(out.finish(), format!("{:>20} ", "2.50000"));
        // A trailing `TL` leaves the position inside the record, so the next
        // value overwrites (gfortran record positioning).
        let tl = BinaryInlistControls {
            history_dbl_format: String::from("(f6.2, tl2)"),
            ..BinaryInlistControls::default()
        };
        let f = BinaryHistoryFormats::from_controls(&tl).unwrap();
        let mut out = HistoryText::default();
        f.write_dbl(&mut out, 1.0);
        f.write_dbl(&mut out, 2.0);
        out.end_line();
        assert_eq!(out.finish(), "  1.  2.00\n");
        let bad = BinaryInlistControls {
            history_int_format: String::from("(f10.3)"),
            ..BinaryInlistControls::default()
        };
        assert!(BinaryHistoryFormats::from_controls(&bad).is_err());
    }
}
