// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran formatted output of one value, as gfortran writes it.
//!
//! MESA writes history values one at a time with a user format string:
//! `write(io, fmt=dbl_fmt, advance='no') val`
//! (`binary/private/binary_history.f90:430-437`, and the star history writer
//! with `star_history_dbl_format` and its integer and text companions). The
//! format comes from an inlist, so any Fortran format a user writes there
//! has to be interpreted the way the MESA SDK's gfortran (libgfortran)
//! interprets it.
//!
//! Supported: the data edit descriptors `Ew.d[Ee]`, `ESw.d[Ee]`,
//! `ENw.d[Ee]`, `Dw.d`, `Fw.d`, `Gw.d[Ee]`, `Iw[.m]`, `Bw[.m]`, `Ow[.m]`,
//! `Zw[.m]` (on integers as 32-bit two's complement, on reals as the binary64
//! pattern), `A[w]` and `Lw`; the control edit descriptors `nX`, `Tn`,
//! `TLn`, `TRn`, `kP`, `SP`, `SS`, `S`, `BN`, `BZ`, `/` and `:`; character
//! string edit descriptors; repeat counts and nested parentheses. `DT` with
//! an intrinsic type raises gfortran's runtime error (a history value is
//! never of derived type). Output follows gfortran with MESA's
//! `-fno-sign-zero`
//! (`utils/makefile_header:132`): a zero value never shows a minus sign.
//! Decimal conversion is exact and rounds to nearest with ties to even.
//! The behaviour is checked row by row against gfortran output in
//! `benchmarks/fortran_mesa/fortran_format_oracle/`.
//!
//! One value per write: control edit descriptors before the first data edit
//! descriptor are processed, the value is written with that descriptor, and
//! processing continues to the next data edit descriptor or the end of the
//! format (Fortran 2018 13.4).
//!
//! Whole `WRITE` statements with several items, format reversion and
//! list-directed output are in [`crate::fortran_write`]. Hollerith `nH`
//! edit descriptors are read as character strings. By default a value that
//! prints as zero has no minus sign (`-fno-sign-zero`, as MESA compiles its
//! own modules); [`FortranFormat::with_sign_zero`] gives gfortran's default,
//! which ADIPLS is built with (`adipls/make/makefile_adipls`, `-std=legacy
//! -w` only).

// `w`, `d`, `e`, `m`, `k` are the Fortran names of the descriptor fields.
#![allow(clippy::many_single_char_names)]

/// A value written with a [`FortranFormat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FortranValue<'a> {
    /// `real(dp)`.
    Real(f64),
    /// `integer`.
    Int(i64),
    /// `character`.
    Str(&'a str),
    /// `logical`.
    Logical(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RealKind {
    E,
    Es,
    En,
    D,
    F,
    G,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Op {
    Real {
        kind: RealKind,
        w: usize,
        d: usize,
        e: Option<usize>,
    },
    Int {
        w: usize,
        m: usize,
    },
    Char(Option<usize>),
    Logical(usize),
    Blanks(usize),
    TabTo(usize),
    TabLeft(usize),
    Bits {
        radix: u32,
        w: usize,
        m: Option<usize>,
    },
    DerivedType,
    Scale(i64),
    SignPlus(bool),
    Text(String),
    NewRecord,
    Colon,
}

/// A parsed Fortran format specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FortranFormat {
    pub(crate) ops: Vec<Op>,
    /// Index in `ops` where format reversion restarts: the start of the
    /// last top-level parenthesized group with its repeat count, or 0
    /// (Fortran 2018 13.4 item 8).
    pub(crate) revert: usize,
    /// Whether a negative value that prints as zero keeps its minus sign
    /// (gfortran's default; MESA's own modules use `-fno-sign-zero`).
    pub(crate) sign_zero: bool,
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
    revert: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn uint(&mut self) -> Option<usize> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.i == start {
            return None;
        }
        std::str::from_utf8(&self.s[start..self.i])
            .ok()?
            .parse()
            .ok()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn err(&self, what: &str) -> String {
        format!(
            "Fortran format: {what} at position {} of '{}'",
            self.i + 1,
            String::from_utf8_lossy(self.s)
        )
    }

    /// Items up to the closing parenthesis of the current group.
    fn list(&mut self) -> Result<Vec<Op>, String> {
        let mut ops = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.err("missing ')'")),
                Some(b')') => {
                    self.i += 1;
                    return Ok(ops);
                }
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'/') => {
                    self.i += 1;
                    ops.push(Op::NewRecord);
                }
                Some(b':') => {
                    self.i += 1;
                    ops.push(Op::Colon);
                }
                Some(q @ (b'\'' | b'"')) => {
                    self.i += 1;
                    let mut text = Vec::new();
                    loop {
                        match self.peek() {
                            None => return Err(self.err("unterminated string")),
                            Some(c) if c == q => {
                                self.i += 1;
                                if self.peek() == Some(q) {
                                    self.i += 1;
                                    text.push(q);
                                } else {
                                    break;
                                }
                            }
                            Some(c) => {
                                self.i += 1;
                                text.push(c);
                            }
                        }
                    }
                    ops.push(Op::Text(String::from_utf8_lossy(&text).into()));
                }
                Some(_) => self.item(&mut ops)?,
            }
        }
    }

    fn item(&mut self, ops: &mut Vec<Op>) -> Result<(), String> {
        let neg = self.eat(b'-');
        if neg || self.eat(b'+') {
            let k = self.uint().ok_or_else(|| self.err("expected digits"))?;
            if !self.eat(b'p') {
                return Err(self.err("expected P after a signed number"));
            }
            let k = i64::try_from(k).map_err(|_| self.err("scale"))?;
            ops.push(Op::Scale(if neg { -k } else { k }));
            return Ok(());
        }
        let count = self.uint();
        if let Some(n) = count {
            if self.eat(b'p') {
                let k = i64::try_from(n).map_err(|_| self.err("scale"))?;
                ops.push(Op::Scale(k));
                return Ok(());
            }
            if self.eat(b'x') {
                ops.push(Op::Blanks(n));
                return Ok(());
            }
        }
        let rep = count.unwrap_or(1);
        if self.eat(b'(') {
            self.depth += 1;
            let inner = self.list()?;
            self.depth -= 1;
            if self.depth == 0 {
                self.revert = ops.len();
            }
            for _ in 0..rep {
                ops.extend(inner.iter().cloned());
            }
            return Ok(());
        }
        let op = self.descriptor(count.is_some())?;
        for _ in 0..rep {
            ops.push(op.clone());
        }
        Ok(())
    }

    /// `w.d[Ee]` after a real edit descriptor letter.
    fn real(&mut self, kind: RealKind) -> Result<Op, String> {
        let w = self.uint().ok_or_else(|| self.err("expected width"))?;
        if !self.eat(b'.') {
            return Err(self.err("expected '.d'"));
        }
        let d = self.uint().ok_or_else(|| self.err("expected digits"))?;
        let e = if kind != RealKind::D && kind != RealKind::F && self.eat(b'e')
        {
            Some(
                self.uint()
                    .ok_or_else(|| self.err("expected exponent width"))?,
            )
        } else {
            None
        };
        Ok(Op::Real { kind, w, d, e })
    }

    /// The rest of `DT['iotype'][(v-list)]` after `DT`.
    fn derived_type(&mut self) -> Result<Op, String> {
        if let Some(q @ (b'\'' | b'"')) = self.peek() {
            self.i += 1;
            while self.peek().is_some_and(|c| c != q) {
                self.i += 1;
            }
            if !self.eat(q) {
                return Err(self.err("unterminated string"));
            }
        }
        if self.eat(b'(') {
            while self.peek().is_some_and(|c| c != b')') {
                self.i += 1;
            }
            if !self.eat(b')') {
                return Err(self.err("missing ')'"));
            }
        }
        Ok(Op::DerivedType)
    }

    /// `Tn`, `TLn` or `TRn` after `T`.
    fn tab(&mut self) -> Result<Op, String> {
        let left = self.eat(b'l');
        let right = !left && self.eat(b'r');
        let n = self.uint().ok_or_else(|| self.err("expected n"))?;
        Ok(if left {
            Op::TabLeft(n)
        } else if right {
            Op::Blanks(n)
        } else {
            Op::TabTo(n)
        })
    }

    /// `w[.m]` after `B`, `O` or `Z`.
    fn bits(&mut self, radix: u32) -> Result<Op, String> {
        let w = self.uint().ok_or_else(|| self.err("expected width"))?;
        let m = if self.eat(b'.') {
            Some(self.uint().ok_or_else(|| self.err("expected digits"))?)
        } else {
            None
        };
        Ok(Op::Bits { radix, w, m })
    }

    fn descriptor(&mut self, had_count: bool) -> Result<Op, String> {
        let c = self.peek().ok_or_else(|| self.err("expected descriptor"))?;
        self.i += 1;
        match c {
            b'd' if self.eat(b't') => self.derived_type(),
            b't' if !had_count => self.tab(),
            b'b' if !had_count && (self.eat(b'n') || self.eat(b'z')) => {
                // Blank interpretation affects input only.
                Ok(Op::Blanks(0))
            }
            b'b' => self.bits(2),
            b'o' => self.bits(8),
            b'z' => self.bits(16),
            b'e' => {
                if self.eat(b's') {
                    self.real(RealKind::Es)
                } else if self.eat(b'n') {
                    self.real(RealKind::En)
                } else {
                    self.real(RealKind::E)
                }
            }
            b'd' => self.real(RealKind::D),
            b'f' => self.real(RealKind::F),
            b'g' => self.real(RealKind::G),
            b'i' => {
                let w =
                    self.uint().ok_or_else(|| self.err("expected width"))?;
                let m = if self.eat(b'.') {
                    self.uint().ok_or_else(|| self.err("expected digits"))?
                } else {
                    0
                };
                Ok(Op::Int { w, m })
            }
            b'a' => Ok(Op::Char(self.uint())),
            b'l' => Ok(Op::Logical(
                self.uint().ok_or_else(|| self.err("expected width"))?,
            )),
            b'x' if !had_count => Ok(Op::Blanks(1)),
            b's' if !had_count => {
                if self.eat(b'p') {
                    Ok(Op::SignPlus(true))
                } else {
                    let _ = self.eat(b's');
                    Ok(Op::SignPlus(false))
                }
            }
            _ => Err(self.err("unsupported edit descriptor")),
        }
    }
}

/// The format with blanks removed and letters lowered outside character
/// strings, and each Hollerith `nH` descriptor rewritten as the quoted
/// string of the `n` characters that follow it.
fn normalize(fmt: &str) -> Result<Vec<u8>, String> {
    let src: Vec<char> = fmt.trim().chars().collect();
    let mut buf = Vec::with_capacity(src.len());
    let mut i = 0;
    while i < src.len() {
        let c = src[i];
        if c == '\'' || c == '"' {
            // A character string, copied with its quotes.
            let mut j = i + 1;
            loop {
                match src.get(j) {
                    None => break,
                    Some(&d) if d == c => {
                        if src.get(j + 1) == Some(&c) {
                            j += 2;
                        } else {
                            break;
                        }
                    }
                    Some(_) => j += 1,
                }
            }
            let end = (j + 1).min(src.len());
            buf.extend(src[i..end].iter().collect::<String>().bytes());
            i = end;
            continue;
        }
        if c.is_ascii_digit()
            && matches!(buf.last(), None | Some(b'(' | b',' | b'/' | b':'))
        {
            // A count; Hollerith when an `h` follows the digits.
            let mut j = i;
            let mut n = 0_usize;
            while let Some(d) = src.get(j).and_then(|c| c.to_digit(10)) {
                n = n * 10 + d as usize;
                j += 1;
            }
            if matches!(src.get(j), Some('h' | 'H')) {
                let text: String = src.iter().skip(j + 1).take(n).collect();
                if text.chars().count() < n {
                    return Err(format!(
                        "Fortran format: Hollerith {n}H runs past the end of \
                         '{fmt}'"
                    ));
                }
                buf.push(b'\'');
                buf.extend(text.replace('\'', "''").bytes());
                buf.push(b'\'');
                i = j + 1 + n;
                continue;
            }
        }
        if !c.is_whitespace() {
            let mut tmp = [0_u8; 4];
            buf.extend(c.to_ascii_lowercase().encode_utf8(&mut tmp).bytes());
        }
        i += 1;
    }
    Ok(buf)
}

impl FortranFormat {
    /// Parses a format specification such as `(1pes32.16e3, 1x)`.
    ///
    /// # Errors
    /// A message for a malformed format, a format without a data edit
    /// descriptor, or an edit descriptor outside the supported set (see the
    /// module documentation).
    pub fn parse(fmt: &str) -> Result<Self, String> {
        Self::parse_with(fmt, true)
    }

    /// Parses the format of a whole `WRITE` statement, which may have no
    /// data edit descriptor when the statement has no items (for example
    /// `(//' x'/)`).
    ///
    /// # Errors
    /// As [`FortranFormat::parse`], except for the missing data edit
    /// descriptor.
    pub fn parse_statement(fmt: &str) -> Result<Self, String> {
        Self::parse_with(fmt, false)
    }

    /// The same format with gfortran's default treatment of negative
    /// zero (`sign_zero = true`): `-0.0`, and a negative value that rounds
    /// to zero, keep their minus sign.
    #[must_use]
    pub const fn with_sign_zero(mut self, sign_zero: bool) -> Self {
        self.sign_zero = sign_zero;
        self
    }

    fn parse_with(fmt: &str, require_data: bool) -> Result<Self, String> {
        let buf = normalize(fmt)?;
        let mut p = Parser {
            s: &buf,
            i: 0,
            depth: 0,
            revert: 0,
        };
        if !p.eat(b'(') {
            return Err(p.err("expected '('"));
        }
        let ops = p.list()?;
        if p.i != buf.len() {
            return Err(p.err("text after the closing ')'"));
        }
        if require_data
            && !ops.iter().any(|op| {
                matches!(
                    op,
                    Op::Real { .. }
                        | Op::Int { .. }
                        | Op::Char(_)
                        | Op::Logical(_)
                        | Op::Bits { .. }
                        | Op::DerivedType
                )
            })
        {
            return Err(p.err("no data edit descriptor"));
        }
        Ok(Self {
            ops,
            revert: p.revert,
            sign_zero: false,
        })
    }

    /// Appends the output of `write(unit, fmt, advance='no') value` to
    /// `out`, whose text after its last newline is the current record and
    /// whose end is the current position.
    ///
    /// # Errors
    /// As [`FortranFormat::write_record`].
    pub fn write(
        &self,
        out: &mut String,
        value: FortranValue<'_>,
    ) -> Result<(), String> {
        let start = out.rfind('\n').map_or(0, |i| i + 1);
        let mut rec = FortranRecord::from_text(&out[start..]);
        out.truncate(start);
        let r = self.write_record(out, &mut rec, value);
        out.push_str(&rec.text());
        r
    }

    /// Writes `value` into the current record `rec` as
    /// `write(unit, fmt, advance='no') value` does: positions are counted
    /// from where this write starts (the left tab limit), `T`, `TL`, `TR`
    /// and `X` move within the record, later characters overwrite earlier
    /// ones, and the record keeps its position for the next write.
    /// Records completed by `/` are appended to `done` with a newline.
    ///
    /// # Errors
    /// A message when the value's type does not match the data edit
    /// descriptor that receives it, or for `DT` with an intrinsic type, as
    /// gfortran raises at run time.
    pub fn write_record(
        &self,
        done: &mut String,
        rec: &mut FortranRecord,
        value: FortranValue<'_>,
    ) -> Result<(), String> {
        let mut scale = 0_i64;
        let mut plus = false;
        let mut pending = Some(value);
        let mut limit = rec.pos;
        for op in &self.ops {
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
                    rec.pad();
                    done.push_str(&rec.text());
                    done.push('\n');
                    *rec = FortranRecord::default();
                    limit = 0;
                }
                Op::Colon => {
                    if pending.is_none() {
                        break;
                    }
                }
                data => {
                    let Some(v) = pending.take() else {
                        break;
                    };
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
        rec.pad();
        Ok(())
    }
}

/// The record a sequence of `advance='no'` writes builds: its characters
/// and the current position (0-based).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FortranRecord {
    buf: Vec<char>,
    pub(crate) pos: usize,
}

impl FortranRecord {
    /// A record holding `text`, positioned at its end.
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        let buf: Vec<char> = text.chars().collect();
        let pos = buf.len();
        Self { buf, pos }
    }

    /// The record's characters.
    #[must_use]
    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    pub(crate) fn put(&mut self, s: &str) {
        for c in s.chars() {
            if self.pos < self.buf.len() {
                self.buf[self.pos] = c;
            } else {
                self.pad();
                self.buf.push(c);
            }
            self.pos += 1;
        }
    }

    /// Blank-fills up to the current position (gfortran writes the blanks a
    /// trailing `X`, `TR` or `T` moves over).
    fn pad(&mut self) {
        while self.buf.len() < self.pos {
            self.buf.push(' ');
        }
    }
}

/// libgfortran's runtime error for a `DT` edit descriptor that receives an
/// intrinsic-type item, which stops the MESA run
/// (`benchmarks/fortran_mesa/fortran_format_oracle/expected_dt_error.txt`).
const DT_INTRINSIC_ERROR: &str = "Fortran runtime error: Missing DTIO \
     procedure or intrinsic type passed for item 1 in formatted transfer";

fn type_error(op: &Op, v: FortranValue<'_>) -> String {
    format!("Fortran format: cannot write {v:?} with {op:?}")
}

pub(crate) fn write_data(
    out: &mut String,
    op: &Op,
    v: FortranValue<'_>,
    scale: i64,
    plus: bool,
    sign_zero: bool,
) -> Result<(), String> {
    match (op, v) {
        (Op::Real { kind, w, d, e }, FortranValue::Real(x)) => {
            out.push_str(&real_field(
                *kind, *w, *d, *e, scale, plus, sign_zero, x,
            )?);
        }
        (
            Op::Real {
                kind: RealKind::G,
                w,
                ..
            },
            FortranValue::Int(i),
        ) => {
            out.push_str(&int_field(*w, 0, plus, i));
        }
        (
            Op::Real {
                kind: RealKind::G,
                w,
                ..
            },
            FortranValue::Str(s),
        ) => {
            out.push_str(&char_field(Some(*w), s));
        }

        (Op::Bits { radix, w, m }, FortranValue::Int(i)) => {
            // Default `integer` is 32 bits; its two's complement pattern.
            let bits = i32::try_from(i).map_or_else(
                |_| u64::from_ne_bytes(i.to_ne_bytes()),
                |v| u64::from(u32::from_ne_bytes(v.to_ne_bytes())),
            );
            out.push_str(&bits_field(*radix, *w, *m, bits));
        }
        (Op::Bits { radix, w, m }, FortranValue::Real(x)) => {
            out.push_str(&bits_field(*radix, *w, *m, x.to_bits()));
        }
        (Op::DerivedType, _) => return Err(String::from(DT_INTRINSIC_ERROR)),
        (Op::Int { w, m }, FortranValue::Int(i)) => {
            out.push_str(&int_field(*w, *m, plus, i));
        }
        (Op::Char(w), FortranValue::Str(s)) => out.push_str(&char_field(*w, s)),
        (
            Op::Real {
                kind: RealKind::G,
                w,
                ..
            }
            | Op::Logical(w),
            FortranValue::Logical(b),
        ) => {
            out.push_str(&logical_field(*w, b));
        }
        _ => return Err(type_error(op, v)),
    }
    Ok(())
}

fn fit(s: String, w: usize) -> String {
    if w == 0 {
        s
    } else if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

fn int_field(w: usize, m: usize, plus: bool, v: i64) -> String {
    let mut digits = v.unsigned_abs().to_string();
    if digits.len() < m {
        digits = format!("{digits:0>m$}");
    }
    let sign = if v < 0 {
        "-"
    } else if plus {
        "+"
    } else {
        ""
    };
    fit(format!("{sign}{digits}"), w)
}

fn bits_field(radix: u32, w: usize, m: Option<usize>, bits: u64) -> String {
    let mut digits = match radix {
        2 => format!("{bits:b}"),
        8 => format!("{bits:o}"),
        _ => format!("{bits:X}"),
    };
    match m {
        Some(0) if bits == 0 => digits.clear(),
        Some(m) if digits.len() < m => digits = format!("{digits:0>m$}"),
        _ => {}
    }
    if w == 0 {
        digits
    } else if digits.len() > w {
        "*".repeat(w)
    } else {
        format!("{digits:>w$}")
    }
}

fn char_field(w: Option<usize>, s: &str) -> String {
    match w {
        None => s.to_string(),
        Some(w) => {
            let n = s.chars().count();
            if n >= w {
                s.chars().take(w).collect()
            } else {
                format!("{s:>w$}")
            }
        }
    }
}

fn logical_field(w: usize, b: bool) -> String {
    let c = if b { "T" } else { "F" };
    if w == 0 {
        c.to_string()
    } else {
        format!("{c:>w$}")
    }
}

/// Exact decimal digits of a finite positive `x`: value `0.d1 d2 ... x 10^exp`.
fn decimal(x: f64) -> (Vec<u8>, i64) {
    // Rust prints the exact binary value when given enough precision; 767
    // significant digits cover every binary64.
    let s = format!("{x:.767e}");
    let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i64 = exp.parse().unwrap_or(0);
    let mut digits: Vec<u8> = mant
        .bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| b - b'0')
        .collect();
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    (digits, exp + 1)
}

/// The first `n` digits of `digits`, rounded to nearest with ties to even.
/// The flag is set when rounding carried out of the first digit, in which
/// case the result is `1` followed by `n` zeros (so has `n + 1` digits).
fn round_digits(digits: &[u8], n: usize) -> (Vec<u8>, bool) {
    let mut kept: Vec<u8> =
        (0..n).map(|i| *digits.get(i).unwrap_or(&0)).collect();
    let next = *digits.get(n).unwrap_or(&0);
    let rest_nonzero = digits.iter().skip(n + 1).any(|&d| d != 0);
    let last_odd = n > 0 && kept[n - 1] % 2 == 1;
    let up = next > 5 || (next == 5 && (rest_nonzero || last_odd));
    if !up {
        return (kept, false);
    }
    for i in (0..n).rev() {
        if kept[i] == 9 {
            kept[i] = 0;
        } else {
            kept[i] += 1;
            return (kept, false);
        }
    }
    kept.insert(0, 1);
    (kept, true)
}

fn digit_str(d: &[u8]) -> String {
    d.iter().map(|&c| char::from(b'0' + c)).collect()
}

fn sign_str(neg: bool, plus: bool) -> &'static str {
    if neg {
        "-"
    } else if plus {
        "+"
    } else {
        ""
    }
}

pub(crate) fn infnan_field(w: usize, x: f64, plus: bool) -> String {
    if x.is_nan() {
        return if w == 0 {
            String::from("NaN")
        } else if w < 3 {
            "*".repeat(w)
        } else {
            format!("{:>w$}", "NaN")
        };
    }
    let neg = x < 0.0;
    let signed = neg || plus;
    let s = if w == 0 {
        format!("{}Inf", sign_str(neg, plus))
    } else if w < 3 || (signed && w < 4) {
        return "*".repeat(w);
    } else if w < 8 || (signed && w < 9) {
        format!("{}Inf", sign_str(neg, plus))
    } else {
        format!("{}Infinity", sign_str(neg, plus))
    };
    fit(s, w)
}

/// Fixed-point digits of `|x| * 10^scale` with `d` decimals: the integer
/// part (empty when zero) and the fraction.
fn fixed_parts(ax: f64, scale: i64, d: usize) -> (String, String) {
    if ax == 0.0 {
        return (String::new(), "0".repeat(d));
    }
    let (digits, exp) = decimal(ax);
    let int_len = exp + scale;
    let d_i = i64::try_from(d).unwrap_or(i64::MAX);
    let n = int_len + d_i;
    if n < 0 {
        return (String::new(), "0".repeat(d));
    }
    let (mut kept, carry) =
        round_digits(&digits, usize::try_from(n).unwrap_or(0));
    let int_len = if carry { int_len + 1 } else { int_len };
    if kept.iter().all(|&c| c == 0) {
        kept.clear();
    }
    let all = digit_str(&kept);
    if kept.is_empty() {
        return (String::new(), "0".repeat(d));
    }
    if int_len <= 0 {
        let zeros = usize::try_from(-int_len).unwrap_or(0);
        let frac = format!("{}{all}", "0".repeat(zeros));
        (String::new(), frac)
    } else {
        let k = usize::try_from(int_len).unwrap_or(0);
        let int = all[..k].trim_start_matches('0').to_string();
        (int, all[k..].to_string())
    }
}

fn f_field(
    w: usize,
    d: usize,
    scale: i64,
    plus: bool,
    sign_zero: bool,
    x: f64,
) -> String {
    let (int, frac) = fixed_parts(x.abs(), scale, d);
    // `-fno-sign-zero`: a value that prints as zero has no sign; without
    // it, every value with the sign bit set keeps its minus sign.
    let zero = int.is_empty() && frac.bytes().all(|c| c == b'0');
    let neg = if sign_zero {
        x.is_sign_negative()
    } else {
        x < 0.0 && !zero
    };
    let sign = sign_str(neg, plus);
    let body = format!("{int}.{frac}");
    if w == 0 {
        return format!("{sign}{body}");
    }
    if int.is_empty() {
        let with_zero = format!("{sign}0{body}");
        if with_zero.len() <= w {
            return format!("{with_zero:>w$}");
        }
    }
    fit(format!("{sign}{body}"), w)
}

fn exp_field(letter: char, x_exp: i64, e: Option<usize>) -> Option<String> {
    let sign = if x_exp < 0 { '-' } else { '+' };
    let mag = x_exp.unsigned_abs().to_string();
    match e {
        Some(e) => {
            if mag.len() > e {
                None
            } else {
                Some(format!("{letter}{sign}{mag:0>e$}"))
            }
        }
        None => {
            if mag.len() <= 2 {
                Some(format!("{letter}{sign}{mag:0>2}"))
            } else if mag.len() == 3 {
                Some(format!("{sign}{mag}"))
            } else {
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn e_field(
    kind: RealKind,
    w: usize,
    d: usize,
    e: Option<usize>,
    scale: i64,
    plus: bool,
    sign_zero: bool,
    x: f64,
) -> Result<String, String> {
    let ax = x.abs();
    let neg = if sign_zero {
        x.is_sign_negative()
    } else {
        x < 0.0 && x != 0.0
    };
    let d_i = i64::try_from(d).unwrap_or(i64::MAX);
    let letter = if kind == RealKind::D { 'D' } else { 'E' };
    let (digits, exp) = if ax == 0.0 { (vec![0], 0) } else { decimal(ax) };
    // Significant digits and the digits before the point.
    let (int_digits, sig, x_exp) = match kind {
        RealKind::Es => {
            let (kept, carry) = round_digits(&digits, d + 1);
            let exp = if ax == 0.0 {
                1
            } else if carry {
                exp + 1
            } else {
                exp
            };
            let kept = if carry { kept[..=d].to_vec() } else { kept };
            let s = digit_str(&kept);
            let mant = format!("{}.{}", &s[..1], &s[1..]);
            return Ok(finish_e(w, neg, plus, &mant, None, exp - 1, letter, e));
        }
        RealKind::En => {
            if ax == 0.0 {
                let mant = format!("0.{}", "0".repeat(d));
                return Ok(finish_e(w, neg, plus, &mant, None, 0, letter, e));
            }
            let sci = exp - 1;
            let x3 = sci.div_euclid(3) * 3;
            let int_d = usize::try_from(sci - x3 + 1).unwrap_or(1);
            let (kept, carry) = round_digits(&digits, d + int_d);
            let s = digit_str(&kept);
            if !carry {
                let mant = format!("{}.{}", &s[..int_d], &s[int_d..]);
                return Ok(finish_e(w, neg, plus, &mant, None, x3, letter, e));
            }
            if int_d < 3 {
                // Rounded up to the next power of ten inside the group.
                let mant = format!("{}.{}", &s[..=int_d], &s[int_d + 1..]);
                return Ok(finish_e(w, neg, plus, &mant, None, x3, letter, e));
            }
            let mant = format!("1.{}", "0".repeat(d));
            return Ok(finish_e(w, neg, plus, &mant, None, x3 + 3, letter, e));
        }
        _ => {
            if scale <= 0 {
                if -scale >= d_i {
                    return Err(format!(
                        "Fortran format: scale factor {scale} needs d > {}",
                        -scale
                    ));
                }
                (0_usize, usize::try_from(d_i + scale).unwrap_or(0), scale)
            } else {
                if scale >= d_i + 2 {
                    return Err(format!(
                        "Fortran format: scale factor {scale} needs d > {}",
                        scale - 2
                    ));
                }
                (usize::try_from(scale).unwrap_or(0), d + 1, scale)
            }
        }
    };
    let (kept, carry) = round_digits(&digits, sig);
    let exp = if ax == 0.0 {
        x_exp
    } else if carry {
        exp + 1
    } else {
        exp
    };
    let kept = if carry { kept[..sig].to_vec() } else { kept };
    let s = digit_str(&kept);
    if int_digits == 0 {
        let zeros = usize::try_from(-scale).unwrap_or(0);
        let mant = format!(".{}{s}", "0".repeat(zeros));
        Ok(finish_e(
            w,
            neg,
            plus,
            &mant,
            Some('0'),
            exp - x_exp,
            letter,
            e,
        ))
    } else {
        let mant = format!("{}.{}", &s[..int_digits], &s[int_digits..]);
        Ok(finish_e(w, neg, plus, &mant, None, exp - x_exp, letter, e))
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_e(
    w: usize,
    neg: bool,
    plus: bool,
    mant: &str,
    optional_lead: Option<char>,
    x_exp: i64,
    letter: char,
    e: Option<usize>,
) -> String {
    let Some(ef) = exp_field(letter, x_exp, e) else {
        return "*".repeat(w);
    };
    let sign = sign_str(neg, plus);
    if let Some(lead) = optional_lead {
        let full = format!("{sign}{lead}{mant}{ef}");
        if full.len() <= w {
            return format!("{full:>w$}");
        }
    }
    fit(format!("{sign}{mant}{ef}"), w)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn real_field(
    kind: RealKind,
    w: usize,
    d: usize,
    e: Option<usize>,
    scale: i64,
    plus: bool,
    sign_zero: bool,
    x: f64,
) -> Result<String, String> {
    if !x.is_finite() {
        return Ok(infnan_field(w, x, plus));
    }
    match kind {
        RealKind::F => Ok(f_field(w, d, scale, plus, sign_zero, x)),
        RealKind::G => {
            let n = e.map_or(4, |e| e + 2);
            let ax = x.abs();
            let f_decimals = if ax == 0.0 {
                Some(d.saturating_sub(1))
            } else {
                let (digits, exp) = decimal(ax);
                let (_, carry) = round_digits(&digits, d);
                let exp = if carry { exp + 1 } else { exp };
                let d_i = i64::try_from(d).unwrap_or(i64::MAX);
                (0..=d_i)
                    .contains(&exp)
                    .then(|| usize::try_from(d_i - exp).unwrap_or(0))
            };
            match f_decimals {
                Some(dd) if w > n => {
                    let f = f_field(w - n, dd, 0, plus, sign_zero, x);
                    Ok(format!("{f}{}", " ".repeat(n)))
                }
                _ => e_field(RealKind::E, w, d, e, scale, plus, sign_zero, x),
            }
        }
        _ => e_field(kind, w, d, e, scale, plus, sign_zero, x),
    }
}

/// Appends `x` formatted with `fmt` to `out`, as
/// [`FortranFormat::write`] with a real value.
///
/// # Errors
/// As [`FortranFormat::write`].
pub fn write_real(
    out: &mut String,
    fmt: &FortranFormat,
    x: f64,
) -> Result<(), String> {
    fmt.write(out, FortranValue::Real(x))
}

#[cfg(test)]
mod tests {
    use super::{FortranFormat, FortranRecord, FortranValue};

    /// Output of `gen_fortran_format_oracle.f90`, built with the MESA SDK
    /// gfortran and MESA's flags
    /// (`benchmarks/fortran_mesa/fortran_format_oracle/`).
    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/fortran_format_oracle/expected.txt"
    ));

    const RFMT: [&str; 37] = [
        "(1pes32.16e3, 1x)",
        "(1pes40.16e3, 1x)",
        "(es12.4)",
        "(es12.4e3)",
        "(es9.2)",
        "(e14.6)",
        "(e14.6e3)",
        "(1pe14.6)",
        "(-1pe14.6)",
        "(2pe14.6)",
        "(e10.4)",
        "(d18.10)",
        "(en14.4)",
        "(en14.4e3)",
        "(f12.4)",
        "(1pf12.4)",
        "(-2pf12.4)",
        "(f0.3)",
        "(f8.2)",
        "(f5.1)",
        "(g14.6)",
        "(g14.6e3)",
        "(1pg14.6)",
        "(g12.3)",
        "(3x,es10.2,2x)",
        "(\"v=\",es10.2)",
        "(2(1x,f8.3))",
        "(sp,es12.4)",
        "(es32.16e3)",
        "(1p,e12.4,1x)",
        "(z20)",
        "(z0)",
        "(o25)",
        "(b70)",
        "(t5,es12.4)",
        "(tr2,es12.4,tl6,\"#\")",
        "(es12.4,t20)",
    ];
    const IFMT: [&str; 21] = [
        "(i32, 1x)",
        "(i40, 1x)",
        "(i5)",
        "(i5.3)",
        "(i0)",
        "(i2)",
        "(g12.4)",
        "(sp,i6)",
        "(b12)",
        "(b12.10)",
        "(o5)",
        "(o6.4)",
        "(z4)",
        "(z6.5)",
        "(b0)",
        "(z0)",
        "(t3,i3)",
        "(tl4,i2)",
        "(i2,tr3)",
        "(t2,i2,t20)",
        "(z4.0)",
    ];
    const AFMT: [&str; 6] = [
        "(a32, 1x)",
        "(a40, 1x)",
        "(a3)",
        "(a)",
        "(2x,a8)",
        "(g10.3)",
    ];
    const LFMT: [&str; 3] = ["(l5)", "(l1)", "(1x,l2)"];
    const AVALS: [&str; 4] = ["model_number", "ab", "\"r26.4.1\"", ""];

    /// The row's tail: the value written with `fmt`, then `'|'` written
    /// with `(a)` into the same record, as the oracle program does.
    fn emulate(fmt: &str, v: FortranValue<'_>) -> String {
        let mut done = String::new();
        let mut rec = FortranRecord::default();
        FortranFormat::parse(fmt)
            .unwrap()
            .write_record(&mut done, &mut rec, v)
            .unwrap();
        FortranFormat::parse("(a)")
            .unwrap()
            .write_record(&mut done, &mut rec, FortranValue::Str("|"))
            .unwrap();
        done + &rec.text()
    }

    #[test]
    fn every_oracle_row_matches_gfortran() {
        let mut rows = 0;
        let mut bad = Vec::new();
        for line in ORACLE.lines() {
            let (head, expect) = line.split_once(" |").expect("row");
            let mut f = head.split(' ');
            let kind = f.next().unwrap();
            let j: usize = f.next().unwrap().parse().unwrap();
            let v = f.next().unwrap();
            let (fmt, got) = match kind {
                "R" => {
                    let x = f64::from_bits(u64::from_str_radix(v, 16).unwrap());
                    let fmt = RFMT[j - 1];
                    (fmt, emulate(fmt, FortranValue::Real(x)))
                }
                "I" => {
                    let fmt = IFMT[j - 1];
                    (fmt, emulate(fmt, FortranValue::Int(v.parse().unwrap())))
                }
                "A" => {
                    let fmt = AFMT[j - 1];
                    let s = AVALS[v.parse::<usize>().unwrap() - 1];
                    (fmt, emulate(fmt, FortranValue::Str(s)))
                }
                _ => {
                    let fmt = LFMT[j - 1];
                    (fmt, emulate(fmt, FortranValue::Logical(v == "1")))
                }
            };
            rows += 1;
            if got != expect {
                bad.push(format!(
                    "{kind} {fmt} {v}: got |{got} want |{expect}"
                ));
            }
        }
        assert_eq!(rows, 37 * 56 + 21 * 9 + 6 * 4 + 3 * 2);
        assert!(
            bad.is_empty(),
            "{} mismatches:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    #[test]
    fn type_mismatch_and_formats_without_data_descriptors_are_errors() {
        let f = FortranFormat::parse("(f10.3)").unwrap();
        assert!(f.write(&mut String::new(), FortranValue::Int(3)).is_err());
        assert!(FortranFormat::parse("(1x)").is_err());
        assert!(FortranFormat::parse("(q5)").is_err());
    }

    /// `DT` on a real, an integer and a string stops gfortran with the
    /// runtime error recorded in `expected_dt_error.txt`; the interpreter
    /// returns that line exactly.
    #[test]
    fn dt_on_an_intrinsic_type_is_gfortrans_runtime_error() {
        const DT_ORACLE: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/fortran_mesa/fortran_format_oracle/",
            "expected_dt_error.txt"
        ));
        let fmt = FortranFormat::parse("(dt'x'(1,2))").unwrap();
        let mut rows = 0;
        for line in DT_ORACLE.lines() {
            let (kind, want) = line.split_once(' ').expect("row");
            let v = match kind {
                "r" => FortranValue::Real(1.5),
                "i" => FortranValue::Int(3),
                "a" => FortranValue::Str("a"),
                other => panic!("unknown item kind {other}"),
            };
            let err = fmt.write(&mut String::new(), v).unwrap_err();
            assert_eq!(err, want, "item kind {kind}");
            rows += 1;
        }
        assert_eq!(rows, 3);
    }
}
