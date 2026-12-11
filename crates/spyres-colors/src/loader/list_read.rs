// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran list-directed input of real values, as the `colors` loaders use it
//! (`read (unit, *, iostat=status) a, b` in `colors/private/colors_utils.f90`
//! and `read (token, *, iostat=ios) x` in `load_lookup_table`).
//!
//! Each READ starts at a new record and takes values from as many records
//! as it needs. Values are separated by blanks, a comma with optional blanks,
//! or the end of a record. A comma with no value before it is a null value
//! and leaves its item unchanged. `r*c` repeats `c` `r` times and `r*`
//! gives `r` nulls. A slash ends the READ and leaves the remaining items
//! unchanged. The rest of the last record read is skipped. These are the
//! rules of Fortran 2008 10.10.3, as gfortran (`libgfortran/io/list_read.c`)
//! applies them to real items.

use crate::types::ColorsError;

/// The `iostat` of one list-directed READ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadStatus {
    /// `iostat = 0`: every item was read, or the READ ended at a slash.
    Ok,
    /// `iostat < 0`: the file ended before every item was read.
    End,
    /// `iostat > 0`: a value is not a valid real.
    Error,
}

/// A sequential reader over the records (lines) of a formatted file.
pub(super) struct ListReader<'a> {
    records: Vec<&'a str>,
    next: usize,
}

impl<'a> ListReader<'a> {
    /// A reader positioned at record `start` (0-based) of `records`.
    pub(super) fn new(records: Vec<&'a str>, start: usize) -> Self {
        Self {
            records,
            next: start,
        }
    }

    /// One list-directed READ into `items`, which hold the variables'
    /// values before the READ and keep them for null or unread items.
    pub(super) fn read(&mut self, items: &mut [f64]) -> ReadStatus {
        let mut item = 0usize;
        // A value or null has just been taken, so a following comma is its
        // separator and not a null value. It carries across records.
        let mut after_value = false;
        loop {
            if item == items.len() {
                return ReadStatus::Ok;
            }
            let Some(&rec) = self.records.get(self.next) else {
                return ReadStatus::End;
            };
            self.next += 1;
            match read_record(rec, items, &mut item, &mut after_value) {
                RecordOutcome::NeedMore => {}
                RecordOutcome::Done => return ReadStatus::Ok,
                RecordOutcome::Error => return ReadStatus::Error,
            }
        }
    }
}

enum RecordOutcome {
    NeedMore,
    Done,
    Error,
}

fn is_blank(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\r'
}

fn read_record(
    rec: &str,
    items: &mut [f64],
    item: &mut usize,
    after_value: &mut bool,
) -> RecordOutcome {
    let b = rec.as_bytes();
    let mut i = 0usize;
    loop {
        while i < b.len() && is_blank(b[i]) {
            i += 1;
        }
        if i == b.len() {
            return RecordOutcome::NeedMore;
        }
        match b[i] {
            b'/' => return RecordOutcome::Done,
            b',' => {
                i += 1;
                if *after_value {
                    *after_value = false;
                } else {
                    *item += 1;
                    if *item == items.len() {
                        return RecordOutcome::Done;
                    }
                }
                continue;
            }
            _ => {}
        }
        let start = i;
        while i < b.len() && !is_blank(b[i]) && b[i] != b',' && b[i] != b'/' {
            i += 1;
        }
        let tok = &rec[start..i];
        let (count, value) = match split_repeat(tok) {
            Some((r, rest)) => (r, rest),
            None => (1, tok),
        };
        for _ in 0..count {
            if !value.is_empty() {
                let Some(v) = parse_real(value) else {
                    return RecordOutcome::Error;
                };
                items[*item] = v;
            }
            *item += 1;
            if *item == items.len() {
                return RecordOutcome::Done;
            }
        }
        *after_value = true;
    }
}

/// `r*c` or `r*`: the repeat count `r > 0` and the rest of the token.
fn split_repeat(tok: &str) -> Option<(usize, &str)> {
    let star = tok.find('*')?;
    let (r, rest) = tok.split_at(star);
    if r.is_empty() || !r.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let count: usize = r.parse().ok()?;
    (count > 0).then_some((count, &rest[1..]))
}

/// A real value as gfortran's list-directed `read_real` accepts it: an
/// optional sign, digits with an optional decimal point, and an optional
/// exponent `e`, `d` or `q` (either case) or a bare signed exponent; or
/// `inf`, `infinity` or `nan` (optionally `nan(...)`), in any case.
pub(super) fn parse_real(tok: &str) -> Option<f64> {
    let b = tok.as_bytes();
    let mut i = 0usize;
    let negative = match b.first() {
        Some(b'+') => {
            i = 1;
            false
        }
        Some(b'-') => {
            i = 1;
            true
        }
        _ => false,
    };
    let body = &tok[i..];
    let lower = body.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" {
        return Some(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if lower == "nan" || (lower.starts_with("nan(") && lower.ends_with(')')) {
        return Some(f64::NAN);
    }
    let mut mantissa = String::with_capacity(body.len() + 2);
    let mut digits = 0usize;
    let mut seen_point = false;
    let bb = body.as_bytes();
    let mut j = 0usize;
    while j < bb.len() {
        let c = bb[j];
        if c.is_ascii_digit() {
            digits += 1;
            mantissa.push(c as char);
        } else if c == b'.' && !seen_point {
            seen_point = true;
            mantissa.push('.');
        } else {
            break;
        }
        j += 1;
    }
    if digits == 0 {
        return None;
    }
    let mut exponent = String::new();
    if j < bb.len() {
        let mut k = j;
        if matches!(bb[k], b'e' | b'E' | b'd' | b'D' | b'q' | b'Q') {
            k += 1;
        } else if !matches!(bb[k], b'+' | b'-') {
            return None;
        }
        if k < bb.len() && matches!(bb[k], b'+' | b'-') {
            exponent.push(bb[k] as char);
            k += 1;
        }
        let exp_start = k;
        while k < bb.len() && bb[k].is_ascii_digit() {
            exponent.push(bb[k] as char);
            k += 1;
        }
        if k != bb.len() || k == exp_start {
            return None;
        }
    }
    let mut text = String::with_capacity(mantissa.len() + exponent.len() + 3);
    if negative {
        text.push('-');
    }
    if mantissa.starts_with('.') {
        text.push('0');
    }
    text.push_str(&mantissa);
    if mantissa.ends_with('.') {
        text.push('0');
    }
    if !exponent.is_empty() {
        text.push('e');
        text.push_str(&exponent);
    }
    text.parse::<f64>().ok()
}

/// The value MESA's `-finit-real=snan` build (`utils/makefile_header:132`)
/// gives an unset local real, such as the loaders' `temp_wave` and
/// `temp_flux` before their first READ (#1491).
pub(super) const FINIT_REAL_SNAN: f64 = f64::from_bits(0x7FF4_0000_0000_0000);

/// The loaders' data loop (`colors_utils.f90:153-160, 206-214, 448-454`):
/// list-directed READs of two reals from record `start` until a READ
/// fails, keeping each pair read.
///
/// Upstream stores the pairs into arrays allocated with `n_rows` entries.
/// Fewer pairs leave the tail of both arrays unset (an allocatable array
/// is not covered by `-finit-real`), and more would write past them, so
/// any count other than `n_rows` is an error here (#1288).
///
/// # Errors
/// [`ColorsError::InvalidData`] when the pairs read are not `n_rows`.
pub(super) fn read_pairs(
    records: Vec<&str>,
    start: usize,
    n_rows: usize,
    context: &'static str,
    label: &str,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let mut reader = ListReader::new(records, start);
    let mut v = [FINIT_REAL_SNAN, FINIT_REAL_SNAN];
    let mut xs = Vec::with_capacity(n_rows);
    let mut ys = Vec::with_capacity(n_rows);
    let status = loop {
        let s = reader.read(&mut v);
        if s != ReadStatus::Ok {
            break s;
        }
        xs.push(v[0]);
        ys.push(v[1]);
    };
    if xs.len() != n_rows {
        return Err(ColorsError::InvalidData {
            context,
            detail: format!(
                "'{label}': {} value pairs read for {n_rows} data records \
                 (the READ loop stopped with {status:?}), so upstream leaves \
                 entries {}..{n_rows} of its arrays unset (#1288)",
                xs.len(),
                xs.len() + 1
            ),
        });
    }
    Ok((xs, ys))
}

/// `read (token, *, iostat=ios) x` for one real (`load_lookup_table`,
/// `colors_utils.f90:301, 313, 325`): `Ok(Some(v))` when a value is read,
/// `Ok(None)` when the READ succeeds but leaves `x` unchanged (a null value
/// or a slash), and `Err(())` when `ios /= 0`.
#[allow(clippy::result_unit_err)]
pub(super) fn read_one_real(token: &str) -> Result<Option<f64>, ()> {
    const UNSET: u64 = 0x7FF4_DEAD_BEEF_0001;
    let mut v = [f64::from_bits(UNSET)];
    match ListReader::new(vec![token], 0).read(&mut v) {
        ReadStatus::Ok if v[0].to_bits() == UNSET => Ok(None),
        ReadStatus::Ok => Ok(Some(v[0])),
        ReadStatus::End | ReadStatus::Error => Err(()),
    }
}

/// The first `n` characters of `rec`, as a `character(len=n)` assignment
/// keeps them.
pub(super) fn truncate_chars(rec: &str, n: usize) -> &str {
    rec.char_indices().nth(n).map_or(rec, |(i, _)| &rec[..i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read2(text: &str, start: usize) -> Vec<(ReadStatus, [f64; 2])> {
        let mut r = ListReader::new(text.lines().collect(), start);
        let mut out = Vec::new();
        let mut v = [-1.0, -1.0];
        loop {
            let s = r.read(&mut v);
            out.push((s, v));
            if s != ReadStatus::Ok {
                return out;
            }
        }
    }

    #[test]
    fn list_read_spans_records_and_skips_record_tails() {
        let got = read2("1.0,2.0,9\n3\n\n4 extra\n5d0 6.5Q1", 0);
        assert_eq!(got[0], (ReadStatus::Ok, [1.0, 2.0]));
        assert_eq!(got[1], (ReadStatus::Ok, [3.0, 4.0]));
        assert_eq!(got[2], (ReadStatus::Ok, [5.0, 65.0]));
        assert_eq!(got[3].0, ReadStatus::End);
    }

    #[test]
    fn list_read_nulls_slash_and_repeats_keep_or_fill_items() {
        let got = read2(",7\n8 /\n2*3\n1+2,x", 0);
        assert_eq!(got[0], (ReadStatus::Ok, [-1.0, 7.0]));
        assert_eq!(got[1], (ReadStatus::Ok, [8.0, 7.0]));
        assert_eq!(got[2], (ReadStatus::Ok, [3.0, 3.0]));
        assert_eq!(got[3].0, ReadStatus::Error);
    }

    #[test]
    fn parse_real_accepts_fortran_forms_and_rejects_junk() {
        assert_eq!(parse_real("5."), Some(5.0));
        assert_eq!(parse_real("-.5e-1"), Some(-0.05));
        assert_eq!(parse_real("1.5-3"), Some(1.5e-3));
        assert_eq!(parse_real("-Infinity"), Some(f64::NEG_INFINITY));
        assert!(parse_real("NaN").is_some_and(f64::is_nan));
        for bad in ["", ".", "e5", "1.0x", "1e", "1..2", "\"1\""] {
            assert_eq!(parse_real(bad), None, "{bad}");
        }
    }
}
