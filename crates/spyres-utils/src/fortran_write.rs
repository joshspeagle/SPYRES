// SPDX-License-Identifier: GPL-3.0-or-later
//! Whole Fortran `WRITE` statements, as gfortran writes them.
//!
//! [`FortranFormat::write_statement`] writes one formatted `WRITE` with
//! any number of items and returns the records it produces: items are taken
//! in order by the data edit descriptors; when the format ends with items
//! left, the record ends and processing reverts to the last top-level
//! parenthesized group (with its repeat count) or to the start of the
//! format; scale factor and sign mode carry over (Fortran 2018 13.4).
//! Processing stops at the first data edit descriptor or colon met with no
//! item left. Positioning by `X`, `TR` or `T` that no later character
//! follows does not lengthen the record.
//!
//! [`write_list_directed`] writes `write(unit, *) items` for default
//! `integer`, `double precision`, `character` and `logical` items: the
//! record starts with a blank; each item but a character item that follows
//! a character item is preceded by a blank; an integer is `I11`, a real is
//! `1PG25.17E3` with seventeen significant digits in either form, a logical
//! is `T` or `F`, and a character item is written as it is. gfortran writes
//! one record however long it gets.
//!
//! Both are checked row by row against gfortran output, with and without
//! `-fno-sign-zero`, in
//! `benchmarks/fortran_mesa/fortran_format_oracle/expected_write_*.txt`.

use std::fmt::Write as _;

use crate::fortran_format::{
    e_field, infnan_field, real_field, write_data, FortranFormat,
    FortranRecord, FortranValue, Op, RealKind,
};

impl FortranFormat {
    /// The records written by one formatted `WRITE` of `items` (advancing
    /// input/output), each without its record terminator.
    ///
    /// # Errors
    /// A message when an item's type does not match the data edit
    /// descriptor that receives it (gfortran stops the run), or when items
    /// remain and the format has no data edit descriptor to take them.
    pub fn write_statement(
        &self,
        items: &[FortranValue<'_>],
    ) -> Result<Vec<String>, String> {
        let has_data = self.ops.iter().any(is_data);
        if !items.is_empty() && !has_data {
            return Err(String::from(
                "Fortran format: items to write but no data edit descriptor",
            ));
        }
        let mut records = Vec::new();
        let mut rec = FortranRecord::default();
        let mut limit = 0_usize;
        let mut scale = 0_i64;
        let mut plus = false;
        let mut next = 0_usize;
        let mut idx = 0_usize;
        loop {
            let Some(op) = self.ops.get(idx) else {
                if next == items.len() {
                    break;
                }
                // Format reversion: the record ends and processing goes
                // back to the reversion point.
                records.push(rec.text());
                rec = FortranRecord::default();
                limit = 0;
                idx = self.revert;
                continue;
            };
            idx += 1;
            match op {
                Op::Scale(k) => scale = *k,
                Op::SignPlus(sp) => plus = *sp,
                Op::Blanks(n) => rec.pos += *n,
                Op::TabTo(n) => rec.pos = limit + n.saturating_sub(1),
                Op::TabLeft(n) => {
                    rec.pos = rec.pos.saturating_sub(*n).max(limit);
                }
                Op::Text(t) => rec.put(t),
                Op::NewRecord => {
                    records.push(rec.text());
                    rec = FortranRecord::default();
                    limit = 0;
                }
                Op::Colon => {
                    if next == items.len() {
                        break;
                    }
                }
                data => {
                    let Some(&v) = items.get(next) else {
                        break;
                    };
                    next += 1;
                    let mut field = String::new();
                    write_data(
                        &mut field,
                        data,
                        v,
                        scale,
                        plus,
                        self.sign_zero,
                    )?;
                    rec.put(&field);
                }
            }
        }
        records.push(rec.text());
        Ok(records)
    }
}

const fn is_data(op: &Op) -> bool {
    matches!(
        op,
        Op::Real { .. }
            | Op::Int { .. }
            | Op::Char(_)
            | Op::Logical(_)
            | Op::Bits { .. }
            | Op::DerivedType
    )
}

/// The record written by `write(unit, *) items`, without its terminator.
/// `sign_zero` is gfortran's default treatment of negative zero (`false`
/// under `-fno-sign-zero`).
///
/// # Errors
/// A message for an integer outside the default-kind (32-bit) range.
pub fn write_list_directed(
    items: &[FortranValue<'_>],
    sign_zero: bool,
) -> Result<String, String> {
    let mut out = String::from(" ");
    let mut prev_char: Option<bool> = None;
    for &item in items {
        let is_char = matches!(item, FortranValue::Str(_));
        if prev_char.is_some() && !(is_char && prev_char == Some(true)) {
            out.push(' ');
        }
        prev_char = Some(is_char);
        match item {
            FortranValue::Str(s) => out.push_str(s),
            FortranValue::Logical(b) => out.push(if b { 'T' } else { 'F' }),
            FortranValue::Int(i) => {
                let v = i32::try_from(i).map_err(|_| {
                    format!(
                        "list-directed write: {i} is outside default integer"
                    )
                })?;
                let _ = write!(out, "{v:>11}");
            }
            FortranValue::Real(x) => out.push_str(&list_real(x, sign_zero)?),
        }
    }
    Ok(out)
}

/// A `double precision` item of list-directed output: `G25.17E3`, whose
/// exponent form gfortran writes with one digit before the point and
/// sixteen after (`1PE25.16E3`).
fn list_real(x: f64, sign_zero: bool) -> Result<String, String> {
    if !x.is_finite() {
        return Ok(infnan_field(25, x, false));
    }
    let g = real_field(RealKind::G, 25, 17, Some(3), 0, false, sign_zero, x)?;
    if g.ends_with("     ") {
        return Ok(g);
    }
    e_field(RealKind::E, 25, 16, Some(3), 1, false, sign_zero, x)
}

#[cfg(test)]
mod tests {
    use super::write_list_directed;
    use crate::fortran_format::{FortranFormat, FortranValue};

    /// Rows of `gen_fortran_write_oracle.f90` built with gfortran's default
    /// (as ADIPLS is) and with `-fno-sign-zero` (as MESA's modules are).
    const SIGN_ZERO: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/fortran_format_oracle/",
        "expected_write_sign_zero.txt"
    ));
    const NO_SIGN_ZERO: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/fortran_format_oracle/",
        "expected_write_no_sign_zero.txt"
    ));

    include!("fortran_write_cases.rs");

    /// The oracle's cases: kind (`F` or `L`), index, records.
    fn cases(text: &str) -> Vec<(char, usize, Vec<String>)> {
        let mut out: Vec<(char, usize, Vec<String>)> = Vec::new();
        for line in text.lines() {
            if let Some(head) = line.strip_prefix("C ") {
                let mut f = head.split(' ');
                let kind = f.next().unwrap().chars().next().unwrap();
                let idx = f.next().unwrap().parse().unwrap();
                out.push((kind, idx, Vec::new()));
            } else {
                let body = line
                    .strip_prefix('|')
                    .and_then(|l| l.strip_suffix('|'))
                    .expect("record row");
                out.last_mut().unwrap().2.push(body.to_string());
            }
        }
        out
    }

    fn check(text: &str, sign_zero: bool) {
        let mut bad = Vec::new();
        let all = cases(text);
        assert_eq!(
            all.len(),
            FORMATTED.len() + LIST.len(),
            "oracle case count"
        );
        for (kind, idx, want) in all {
            let (label, got) = if kind == 'F' {
                let (fmt, items) = FORMATTED[idx - 1];
                let items = items();
                let got = FortranFormat::parse_statement(fmt)
                    .unwrap()
                    .with_sign_zero(sign_zero)
                    .write_statement(&items);
                (fmt.to_string(), got)
            } else {
                let items = LIST[idx - 1]();
                let got =
                    write_list_directed(&items, sign_zero).map(|r| vec![r]);
                (format!("list {idx}"), got)
            };
            match got {
                Ok(got) if got == want => {}
                other => bad.push(format!(
                    "{kind} {idx} {label}: got {other:?} want {want:?}"
                )),
            }
        }
        assert!(
            bad.is_empty(),
            "{} mismatches:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    #[test]
    fn every_write_statement_row_matches_gfortran_with_sign_zero() {
        check(SIGN_ZERO, true);
    }

    #[test]
    fn every_write_statement_row_matches_gfortran_with_no_sign_zero() {
        check(NO_SIGN_ZERO, false);
    }

    #[test]
    fn items_without_a_data_descriptor_and_wide_integers_are_errors() {
        let f = FortranFormat::parse_statement("(' x')").unwrap();
        assert!(f.write_statement(&[FortranValue::Int(1)]).is_err());
        assert!(
            write_list_directed(&[FortranValue::Int(1 << 40)], true).is_err()
        );
        assert!(FortranFormat::parse_statement("(3hab)").is_err());
    }
}
