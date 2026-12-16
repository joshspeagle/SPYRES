// SPDX-License-Identifier: GPL-3.0-or-later
//! Parser and schema validator for legacy MESA Fortran `&namelist` (`inlist`)
//! files.
//!
//! Extracts [`NamelistBlock`] and [`NamelistAssignment`] entries from Fortran
//! `&namelist ... /` and `&namelist ... &end` text, resolves Fortran array
//! sections, repeat counts, null items, and 0-based/1-based bounds to match GNU
//! Fortran `-std=f2008` list-directed namelist semantics (`#562`), and
//! validates every assigned parameter against a [`ControlDefault`] schema.

use std::collections::HashMap;
use std::path::Path;

use crate::defaults::{is_valid_identifier, read_file_text};
use crate::{
    parse_control_value, ControlDefault, ControlType, ControlValue, SchemaError,
};

/// Upper guard on a single `r*val` repeat count to prevent unbounded allocation.
const MAX_REPEAT_COUNT: usize = 100_000;

/// Single concrete `name[(subscript)] = value` assignment inside a Fortran
/// namelist.
#[derive(Clone, Debug, PartialEq)]
pub struct NamelistAssignment {
    /// Control parameter name as written in the `inlist`.
    pub name: String,
    /// Optional concrete subscript (e.g. `"1"` or `"0,2"`). `None` indicates an
    /// unsubscripted scalar or leading-element assignment.
    pub subscript: Option<String>,
    /// Parsed [`ControlValue`] on the right-hand side.
    pub value: ControlValue,
    /// 1-based line number in the `inlist` source.
    pub line_number: usize,
}

/// Parsed Fortran `&namelist ... /` (or `&end`) block from a MESA `inlist` file.
#[derive(Clone, Debug, PartialEq)]
pub struct NamelistBlock {
    /// Namelist group name without leading `&` (for example, `"eos"`).
    pub name: String,
    /// Ordered concrete assignments inside the block.
    pub assignments: Vec<NamelistAssignment>,
    /// Controls touched only with null/empty slots (e.g. `a = /` or `a = , 2`),
    /// stored as `(control_name, subscript_hint, line_number)` so validation
    /// still rejects unknown controls or subscripted scalars.
    pub null_assignments: Vec<(String, Option<String>, usize)>,
}

/// Returns MESA's Fortran lower bound for `(group, name, dim)` (0-based `dim`).
///
/// Only `nl`, `iscan_factor`, `freq_target`, and `freq_sigma` in
/// `&astero_search_controls` have a 0-based first dimension (`l = 0..3`,
/// `astero/public/astero_def.f90`); all other MESA controls are 1-based.
#[must_use]
pub fn default_mesa_lower_bound(group: &str, name: &str, dim: usize) -> isize {
    isize::from(!(group.eq_ignore_ascii_case("astero_search_controls")
        && dim == 0
        && matches!(
            name.to_ascii_lowercase().as_str(),
            "nl" | "iscan_factor" | "freq_target" | "freq_sigma"
        )))
}

#[derive(Clone, Debug)]
enum RhsSlot {
    Null,
    Value { value: ControlValue, repeated: bool },
}

#[derive(Clone, Copy, Debug)]
enum DimSpec {
    Point(isize),
    Triplet {
        start: isize,
        end: Option<isize>,
        stride: isize,
    },
}

impl DimSpec {
    fn capacity(self) -> Option<usize> {
        match self {
            Self::Point(_) => Some(1),
            Self::Triplet { start, end, stride } => end.map(|e| {
                let dist = start.abs_diff(e);
                let step = stride.unsigned_abs();
                (dist / step).saturating_add(1)
            }),
        }
    }

    fn index_at(self, offset: usize) -> Result<isize, SchemaError> {
        match self {
            Self::Point(i) => Ok(i),
            Self::Triplet { start, stride, .. } => {
                let step = isize::try_from(offset)
                    .ok()
                    .and_then(|o| o.checked_mul(stride))
                    .and_then(|d| start.checked_add(d));
                step.ok_or_else(|| SchemaError::ParseError {
                    line_number: 1,
                    message: String::from("array section index overflow"),
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockTerm {
    None,
    Slash,
    AmpEnd,
    BareAmp,
}

struct Scanner<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Scanner<'a> {
    const fn new(text: &'a str) -> Self {
        Self {
            text,
            bytes: text.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.advance();
            } else if b == b'!' {
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.advance();
                }
            } else {
                break;
            }
        }
    }

    fn skip_trailing_line(&mut self, term_line: usize) -> Result<(), SchemaError> {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r') {
                self.advance();
            } else if b == b'!' {
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.advance();
                }
                if self.peek() == Some(b'\n') {
                    self.advance();
                }
                return Ok(());
            } else if b == b'\n' {
                self.advance();
                return Ok(());
            } else {
                let rest = self.text[self.pos..]
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim();
                return Err(SchemaError::ParseError {
                    line_number: term_line,
                    message: format!(
                        "unexpected trailing tokens after block terminator: {rest:?}"
                    ),
                });
            }
        }
        Ok(())
    }

    fn scan_ident_at(&self, mut p: usize) -> Option<(usize, usize)> {
        let first = *self.bytes.get(p)?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        let start = p;
        p += 1;
        while let Some(&b) = self.bytes.get(p) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                p += 1;
            } else {
                break;
            }
        }
        Some((start, p))
    }

    fn skip_ws_and_comments_from(&self, mut p: usize) -> usize {
        while let Some(&b) = self.bytes.get(p) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                p += 1;
            } else if b == b'!' {
                while let Some(&c) = self.bytes.get(p) {
                    if c == b'\n' {
                        break;
                    }
                    p += 1;
                }
            } else {
                break;
            }
        }
        p
    }

    fn starts_with_assignment(&self) -> bool {
        let Some((_, mut p)) = self.scan_ident_at(self.pos) else {
            return false;
        };
        p = self.skip_ws_and_comments_from(p);
        if self.bytes.get(p) == Some(&b'(') {
            let mut depth = 1_usize;
            p += 1;
            while let Some(&b) = self.bytes.get(p) {
                p += 1;
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth != 0 {
                return false;
            }
            p = self.skip_ws_and_comments_from(p);
        }
        self.bytes.get(p) == Some(&b'=')
    }

    fn block_terminator(&self) -> BlockTerm {
        match self.peek() {
            Some(b'/') => BlockTerm::Slash,
            Some(b'&') => {
                let tail = self.bytes.get(self.pos + 1..self.pos + 4);
                let is_end = tail.is_some_and(|s| s.eq_ignore_ascii_case(b"end"));
                let boundary = self.bytes.get(self.pos + 4).copied().is_none_or(
                    |b| !(b.is_ascii_alphanumeric() || b == b'_'),
                );
                if is_end && boundary {
                    BlockTerm::AmpEnd
                } else {
                    BlockTerm::BareAmp
                }
            }
            _ => BlockTerm::None,
        }
    }

    fn scan_identifier(&mut self, err_msg: &str) -> Result<String, SchemaError> {
        let line_number = self.line;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance();
            } else {
                break;
            }
        }
        let ident = &self.text[start..self.pos];
        if !is_valid_identifier(ident) {
            return Err(SchemaError::ParseError {
                line_number,
                message: format!("{err_msg}: {ident:?}"),
            });
        }
        Ok(ident.to_owned())
    }

    fn scan_lhs(
        &mut self,
    ) -> Result<(String, Option<String>, usize), SchemaError> {
        let line_number = self.line;
        let name = self.scan_identifier("invalid control identifier")?;
        self.skip_ws_and_comments();
        let sub = if self.peek() == Some(b'(') {
            self.advance();
            let sub_start = self.pos;
            let mut found_close = false;
            let mut close_end = sub_start;
            while let Some(b) = self.peek() {
                if b == b')' {
                    close_end = self.pos;
                    self.advance();
                    found_close = true;
                    break;
                }
                if b == b'(' {
                    return Err(SchemaError::ParseError {
                        line_number,
                        message: format!(
                            "malformed nested subscript on '{name}'"
                        ),
                    });
                }
                self.advance();
            }
            if !found_close {
                return Err(SchemaError::ParseError {
                    line_number,
                    message: format!("unclosed subscript on '{name}'"),
                });
            }
            let raw = self.text[sub_start..close_end].trim();
            if raw.is_empty() {
                return Err(SchemaError::ParseError {
                    line_number,
                    message: format!("empty subscript '()' on '{name}'"),
                });
            }
            self.skip_ws_and_comments();
            Some(raw.to_owned())
        } else {
            None
        };
        if self.peek() != Some(b'=') {
            return Err(SchemaError::ParseError {
                line_number,
                message: format!("expected '=' after '{name}'"),
            });
        }
        self.advance();
        Ok((name, sub, line_number))
    }

    fn scan_quoted_literal(
        &mut self,
        start_line: usize,
    ) -> Result<&'a str, SchemaError> {
        let start = self.pos;
        let quote = self.advance().ok_or_else(|| SchemaError::ParseError {
            line_number: start_line,
            message: String::from("unexpected EOF before quoted string"),
        })?;
        while let Some(b) = self.advance() {
            if b == quote {
                if self.peek() == Some(quote) {
                    self.advance();
                } else {
                    return Ok(&self.text[start..self.pos]);
                }
            }
        }
        Err(SchemaError::ParseError {
            line_number: start_line,
            message: String::from("unterminated string literal"),
        })
    }

    fn scan_unquoted_literal(
        &mut self,
        start_line: usize,
    ) -> Result<&'a str, SchemaError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(
                b,
                b' ' | b'\t' | b'\r' | b'\n' | b',' | b'/' | b'!' | b'&' | b'='
                    | b'(' | b')'
            ) {
                break;
            }
            self.advance();
        }
        let tok = &self.text[start..self.pos];
        if tok.is_empty() {
            let bad = self.peek().map(char::from);
            return Err(SchemaError::ParseError {
                line_number: start_line,
                message: format!("unexpected token {bad:?} in namelist value"),
            });
        }
        Ok(tok)
    }

    fn scan_repeat_prefix(&self) -> Option<(usize, usize)> {
        let mut p = self.pos;
        while let Some(&b) = self.bytes.get(p) {
            if b.is_ascii_digit() {
                p += 1;
            } else {
                break;
            }
        }
        if p > self.pos && self.bytes.get(p) == Some(&b'*') {
            Some((self.pos, p))
        } else {
            None
        }
    }

    fn parse_rhs_slots(
        &mut self,
        group: &str,
    ) -> Result<Vec<RhsSlot>, SchemaError> {
        let mut slots = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                return Err(SchemaError::ParseError {
                    line_number: self.line,
                    message: format!("unclosed namelist '&{group}'"),
                });
            };
            match self.block_terminator() {
                BlockTerm::Slash | BlockTerm::AmpEnd => break,
                BlockTerm::BareAmp => {
                    return Err(SchemaError::ParseError {
                        line_number: self.line,
                        message: String::from(
                            "bare '&' outside quoted string inside namelist",
                        ),
                    });
                }
                BlockTerm::None => {}
            }
            if self.starts_with_assignment() {
                break;
            }
            if b == b',' {
                self.advance();
                slots.push(RhsSlot::Null);
                continue;
            }

            let atom_line = self.line;
            if let Some((d_start, d_end)) = self.scan_repeat_prefix() {
                let count = self.text[d_start..d_end]
                    .parse::<usize>()
                    .map_err(|_| SchemaError::ParseError {
                        line_number: atom_line,
                        message: String::from("repeat count overflow"),
                    })?;
                if count == 0 || count > MAX_REPEAT_COUNT {
                    return Err(SchemaError::ParseError {
                        line_number: atom_line,
                        message: format!(
                            "repeat count {count} out of range 1..={MAX_REPEAT_COUNT}"
                        ),
                    });
                }
                self.pos = d_end + 1;
                let ends_here = self.peek().is_none_or(|c| {
                    matches!(
                        c,
                        b' ' | b'\t' | b'\r' | b'\n' | b',' | b'/' | b'!' | b'&'
                    )
                });
                if ends_here {
                    slots.resize(slots.len() + count, RhsSlot::Null);
                } else {
                    let raw = if matches!(self.peek(), Some(b'\'' | b'"')) {
                        self.scan_quoted_literal(atom_line)?
                    } else {
                        self.scan_unquoted_literal(atom_line)?
                    };
                    let value = parse_control_value(raw, atom_line)?;
                    slots.resize(
                        slots.len() + count,
                        RhsSlot::Value {
                            value,
                            repeated: true,
                        },
                    );
                }
            } else {
                let raw = if matches!(b, b'\'' | b'"') {
                    self.scan_quoted_literal(atom_line)?
                } else {
                    self.scan_unquoted_literal(atom_line)?
                };
                let value = parse_control_value(raw, atom_line)?;
                slots.push(RhsSlot::Value {
                    value,
                    repeated: false,
                });
            }

            self.skip_ws_and_comments();
            if self.peek() == Some(b',') {
                self.advance();
            }
        }
        Ok(slots)
    }
}

fn parse_dim_spec(
    raw: &str,
    lb: isize,
    line_number: usize,
) -> Result<DimSpec, SchemaError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SchemaError::ParseError {
            line_number,
            message: String::from("empty dimension in subscript"),
        });
    }
    if !trimmed.contains(':') {
        let idx = trimmed.parse::<isize>().map_err(|_| SchemaError::ParseError {
            line_number,
            message: format!("invalid subscript index {trimmed:?}"),
        })?;
        return Ok(DimSpec::Point(idx));
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() > 3 {
        return Err(SchemaError::ParseError {
            line_number,
            message: format!("too many colons in array section {trimmed:?}"),
        });
    }
    let stride = if parts.len() == 3 {
        let st = parts[2].trim();
        if st.is_empty() {
            return Err(SchemaError::ParseError {
                line_number,
                message: format!("empty stride in array section {trimmed:?}"),
            });
        }
        st.parse::<isize>().map_err(|_| SchemaError::ParseError {
            line_number,
            message: format!("invalid stride in array section {trimmed:?}"),
        })?
    } else {
        1
    };
    if stride == 0 {
        return Err(SchemaError::ParseError {
            line_number,
            message: format!("zero stride in array section {trimmed:?}"),
        });
    }
    let start = if parts[0].trim().is_empty() {
        lb
    } else {
        parts[0]
            .trim()
            .parse::<isize>()
            .map_err(|_| SchemaError::ParseError {
                line_number,
                message: format!(
                    "invalid lower bound in array section {trimmed:?}"
                ),
            })?
    };
    let end = if parts[1].trim().is_empty() {
        if stride < 0 {
            Some(lb)
        } else {
            None
        }
    } else {
        Some(parts[1].trim().parse::<isize>().map_err(|_| {
            SchemaError::ParseError {
                line_number,
                message: format!(
                    "invalid upper bound in array section {trimmed:?}"
                ),
            }
        })?)
    };
    if let Some(e) = end {
        if (stride > 0 && e < start) || (stride < 0 && e > start) {
            return Err(SchemaError::ParseError {
                line_number,
                message: format!(
                    "inverted array section bounds {trimmed:?}"
                ),
            });
        }
    }
    Ok(DimSpec::Triplet { start, end, stride })
}

fn push_slot_for_sub(
    name: &str,
    sub_str: Option<String>,
    slot: RhsSlot,
    line_number: usize,
    assigns: &mut Vec<NamelistAssignment>,
    nulls: &mut Vec<(String, Option<String>, usize)>,
) {
    match slot {
        RhsSlot::Null => nulls.push((name.to_owned(), sub_str, line_number)),
        RhsSlot::Value { value, .. } => assigns.push(NamelistAssignment {
            name: name.to_owned(),
            subscript: sub_str,
            value,
            line_number,
        }),
    }
}

struct EmitDest<'a> {
    group: &'a str,
    name: &'a str,
    line_number: usize,
    lower_bounds: &'a dyn Fn(&str, &str, usize) -> isize,
    assigns: &'a mut Vec<NamelistAssignment>,
    nulls: &'a mut Vec<(String, Option<String>, usize)>,
}

fn check_section_capacity(
    name: &str,
    sub_raw: &str,
    cap: Option<usize>,
    len: usize,
    line_number: usize,
) -> Result<(), SchemaError> {
    if let Some(limit) = cap {
        if len > limit {
            return Err(SchemaError::ParseError {
                line_number,
                message: format!(
                    "too many values ({len}) for '{name}({sub_raw})' (capacity {limit})"
                ),
            });
        }
    }
    Ok(())
}

fn emit_1d_slots(
    dest: &mut EmitDest<'_>,
    sub_raw: &str,
    d0: DimSpec,
    slots: Vec<RhsSlot>,
) -> Result<(), SchemaError> {
    check_section_capacity(
        dest.name,
        sub_raw,
        d0.capacity(),
        slots.len(),
        dest.line_number,
    )?;
    let all_null = slots.iter().all(|s| matches!(s, RhsSlot::Null));
    if slots.is_empty() || all_null {
        let hint = d0.index_at(0)?.to_string();
        dest.nulls
            .push((dest.name.to_owned(), Some(hint), dest.line_number));
        return Ok(());
    }
    for (k, slot) in slots.into_iter().enumerate() {
        let idx = d0.index_at(k).map_err(|_| SchemaError::ParseError {
            line_number: dest.line_number,
            message: format!("index overflow in '{}({sub_raw})'", dest.name),
        })?;
        push_slot_for_sub(
            dest.name,
            Some(idx.to_string()),
            slot,
            dest.line_number,
            dest.assigns,
            dest.nulls,
        );
    }
    Ok(())
}

fn emit_2d_slots(
    dest: &mut EmitDest<'_>,
    sub_raw: &str,
    d0: DimSpec,
    d1: DimSpec,
    slots: Vec<RhsSlot>,
) -> Result<(), SchemaError> {
    let line_number = dest.line_number;
    let name = dest.name;
    let cap = match (d0, d1) {
        (DimSpec::Point(_), DimSpec::Point(_)) => Some(1),
        (DimSpec::Point(_), DimSpec::Triplet { .. }) => d1.capacity(),
        (DimSpec::Triplet { .. }, DimSpec::Point(_)) => d0.capacity(),
        (DimSpec::Triplet { .. }, DimSpec::Triplet { .. }) => {
            if let Some(r0) = d0.capacity() {
                d1.capacity().map(|c1| r0.saturating_mul(c1))
            } else if slots.len() <= 1 {
                None
            } else {
                return Err(SchemaError::ParseError {
                    line_number,
                    message: format!(
                        "2D array section '{name}({sub_raw})' with multiple values needs explicit upper bound on first dimension"
                    ),
                });
            }
        }
    };
    check_section_capacity(name, sub_raw, cap, slots.len(), line_number)?;

    let all_null = slots.iter().all(|s| matches!(s, RhsSlot::Null));
    if slots.is_empty() || all_null {
        let i0 = d0.index_at(0)?;
        let j0 = d1.index_at(0)?;
        dest.nulls
            .push((name.to_owned(), Some(format!("{i0},{j0}")), line_number));
        return Ok(());
    }
    for (k, slot) in slots.into_iter().enumerate() {
        let (i, j) = match (d0, d1) {
            (DimSpec::Point(i), DimSpec::Point(j)) => (i, j),
            (DimSpec::Point(i), DimSpec::Triplet { .. }) => {
                (i, d1.index_at(k)?)
            }
            (DimSpec::Triplet { .. }, DimSpec::Point(j)) => {
                (d0.index_at(k)?, j)
            }
            (DimSpec::Triplet { .. }, DimSpec::Triplet { .. }) => {
                let rows0 = d0.capacity().unwrap_or(1);
                (d0.index_at(k % rows0)?, d1.index_at(k / rows0)?)
            }
        };
        push_slot_for_sub(
            name,
            Some(format!("{i},{j}")),
            slot,
            line_number,
            dest.assigns,
            dest.nulls,
        );
    }
    Ok(())
}

fn emit_resolved_assignment(
    dest: &mut EmitDest<'_>,
    sub_opt: Option<&str>,
    slots: Vec<RhsSlot>,
) -> Result<(), SchemaError> {
    let lb0 = (dest.lower_bounds)(dest.group, dest.name, 0);
    let Some(sub_raw) = sub_opt else {
        let all_null = slots.iter().all(|s| matches!(s, RhsSlot::Null));
        if slots.is_empty() || all_null {
            dest.nulls
                .push((dest.name.to_owned(), None, dest.line_number));
            return Ok(());
        }
        if let [RhsSlot::Value {
            value,
            repeated: false,
        }] = slots.as_slice()
        {
            dest.assigns.push(NamelistAssignment {
                name: dest.name.to_owned(),
                subscript: None,
                value: value.clone(),
                line_number: dest.line_number,
            });
            return Ok(());
        }
        for (k, slot) in slots.into_iter().enumerate() {
            let idx =
                lb0.saturating_add(isize::try_from(k).unwrap_or(isize::MAX));
            push_slot_for_sub(
                dest.name,
                Some(idx.to_string()),
                slot,
                dest.line_number,
                dest.assigns,
                dest.nulls,
            );
        }
        return Ok(());
    };

    let raw_dims: Vec<&str> = sub_raw.split(',').collect();
    match raw_dims.as_slice() {
        [d0_raw] => {
            let d0 = parse_dim_spec(d0_raw, lb0, dest.line_number)?;
            emit_1d_slots(dest, sub_raw, d0, slots)
        }
        [d0_raw, d1_raw] => {
            let lb1 = (dest.lower_bounds)(dest.group, dest.name, 1);
            let d0 = parse_dim_spec(d0_raw, lb0, dest.line_number)?;
            let d1 = parse_dim_spec(d1_raw, lb1, dest.line_number)?;
            emit_2d_slots(dest, sub_raw, d0, d1, slots)
        }
        _ => Err(SchemaError::ParseError {
            line_number: dest.line_number,
            message: format!(
                "expected 1D or 2D subscript in '({sub_raw})', got {} dimensions",
                raw_dims.len()
            ),
        }),
    }
}

/// Parse one or more Fortran `&namelist ... /` (or `&end`) blocks from
/// `inlist` text using custom per-dimension array lower bounds.
///
/// # Errors
/// Returns [`SchemaError::ParseError`] on malformed namelist syntax, invalid
/// array sections, bare `&`, or section capacity overflows.
pub fn parse_namelist_text_with_lower_bounds(
    text: &str,
    lower_bounds: &dyn Fn(&str, &str, usize) -> isize,
) -> Result<Vec<NamelistBlock>, SchemaError> {
    let mut scanner = Scanner::new(text);
    let mut blocks = Vec::new();

    loop {
        scanner.skip_ws_and_comments();
        let Some(b) = scanner.peek() else {
            break;
        };
        let header_line = scanner.line;
        if b != b'&' {
            let rest = scanner.text[scanner.pos..]
                .lines()
                .next()
                .unwrap_or("")
                .trim();
            return Err(SchemaError::ParseError {
                line_number: header_line,
                message: format!("expected '&namelist' header: {rest:?}"),
            });
        }
        scanner.advance();
        let group = scanner.scan_identifier("invalid namelist name")?;
        if let Some(after) = scanner.peek() {
            if !matches!(
                after,
                b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'!' | b'&'
            ) {
                return Err(SchemaError::ParseError {
                    line_number: header_line,
                    message: format!("invalid namelist name after '&{group}'"),
                });
            }
        }

        let mut assigns = Vec::new();
        let mut nulls = Vec::new();
        loop {
            scanner.skip_ws_and_comments();
            let Some(_) = scanner.peek() else {
                return Err(SchemaError::ParseError {
                    line_number: scanner.line,
                    message: format!("unclosed namelist '&{group}'"),
                });
            };
            match scanner.block_terminator() {
                BlockTerm::Slash => {
                    let term_line = scanner.line;
                    scanner.advance();
                    scanner.skip_trailing_line(term_line)?;
                    break;
                }
                BlockTerm::AmpEnd => {
                    let term_line = scanner.line;
                    for _ in 0..4 {
                        scanner.advance();
                    }
                    scanner.skip_trailing_line(term_line)?;
                    break;
                }
                BlockTerm::BareAmp => {
                    return Err(SchemaError::ParseError {
                        line_number: scanner.line,
                        message: String::from(
                            "bare '&' outside quoted string inside namelist",
                        ),
                    });
                }
                BlockTerm::None => {}
            }
            let (name, sub_opt, line_number) = scanner.scan_lhs()?;
            let slots = scanner.parse_rhs_slots(&group)?;
            let mut dest = EmitDest {
                group: &group,
                name: &name,
                line_number,
                lower_bounds,
                assigns: &mut assigns,
                nulls: &mut nulls,
            };
            emit_resolved_assignment(&mut dest, sub_opt.as_deref(), slots)?;
        }

        blocks.push(NamelistBlock {
            name: group,
            assignments: assigns,
            null_assignments: nulls,
        });
    }

    Ok(blocks)
}

/// Parse one or more Fortran `&namelist ... /` (or `&end`) blocks from
/// `inlist` text using MESA `26.4.1` array lower bounds.
///
/// # Errors
/// Returns [`SchemaError::ParseError`] on malformed namelist syntax.
///
/// # Examples
/// ```
/// use spyres_schema::parse_namelist_text;
///
/// let blocks = parse_namelist_text("&eos\n  use_PC = .true.\n/\n").unwrap();
/// assert_eq!(blocks.len(), 1);
/// assert_eq!(blocks[0].name, "eos");
/// ```
pub fn parse_namelist_text(
    text: &str,
) -> Result<Vec<NamelistBlock>, SchemaError> {
    parse_namelist_text_with_lower_bounds(text, &default_mesa_lower_bound)
}

/// Read and parse a MESA Fortran `inlist` file from disk.
///
/// # Errors
/// Returns [`SchemaError`] on I/O failure or malformed namelist syntax.
pub fn parse_namelist_file(
    path: &Path,
) -> Result<Vec<NamelistBlock>, SchemaError> {
    parse_namelist_text(&read_file_text(path)?)
}

/// Validate a [`NamelistBlock`] against a [`ControlDefault`] slice.
///
/// # Errors
/// Returns [`SchemaError::UnknownControl`] or [`SchemaError::ValidationError`]
/// if an assignment references an unknown control, indexes a scalar, or
/// supplies an incompatible value type.
///
/// # Examples
/// ```
/// use spyres_schema::{
///     parse_defaults_text, parse_namelist_text, validate_namelist_block,
/// };
///
/// let schema = parse_defaults_text("  use_PC = .false.\n").unwrap();
/// let blocks = parse_namelist_text("&eos\n  use_PC = .true.\n/\n").unwrap();
/// assert!(validate_namelist_block(&blocks[0], &schema, false).is_ok());
/// ```
pub fn validate_namelist_block(
    block: &NamelistBlock,
    schema: &[ControlDefault],
    strict_numeric_types: bool,
) -> Result<(), SchemaError> {
    let by_name: HashMap<String, &ControlDefault> = schema
        .iter()
        .map(|c| (c.name.to_ascii_lowercase(), c))
        .collect();
    for (name, sub, line_number) in &block.null_assignments {
        let Some(&spec) = by_name.get(&name.to_ascii_lowercase()) else {
            return Err(SchemaError::UnknownControl {
                namelist: block.name.clone(),
                control: name.clone(),
                line_number: *line_number,
            });
        };
        if sub.is_some() && !spec.is_array {
            return Err(SchemaError::ValidationError {
                control: spec.name.clone(),
                line_number: *line_number,
                message: "scalar control cannot be indexed".to_owned(),
            });
        }
    }
    for assign in &block.assignments {
        let Some(&spec) = by_name.get(&assign.name.to_ascii_lowercase()) else {
            return Err(SchemaError::UnknownControl {
                namelist: block.name.clone(),
                control: assign.name.clone(),
                line_number: assign.line_number,
            });
        };
        if assign.subscript.is_some() && !spec.is_array {
            return Err(SchemaError::ValidationError {
                control: spec.name.clone(),
                line_number: assign.line_number,
                message: "scalar control cannot be indexed".to_owned(),
            });
        }
        let actual_t = assign.value.control_type();
        let expected_t = spec.control_type;
        let ok = actual_t == expected_t
            || (expected_t == ControlType::Float
                && actual_t == ControlType::Integer)
            || (!strict_numeric_types
                && expected_t == ControlType::Integer
                && actual_t == ControlType::Float);
        if !ok {
            return Err(SchemaError::ValidationError {
                control: spec.name.clone(),
                line_number: assign.line_number,
                message: format!("expected {expected_t:?}, got {actual_t:?}"),
            });
        }
    }
    Ok(())
}
