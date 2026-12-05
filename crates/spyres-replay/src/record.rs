// SPDX-License-Identifier: GPL-3.0-or-later
//! Capture-file format of the MESA record/replay overlay (`#552`).
//!
//! Record format:
//!
//! ```text
//! # <provenance header lines>
//! RUN
//! SCHEMA <family> <name>:<type> ...
//! CONFIG <family> <name>=<value> ...
//! <family> <field> <field> ...
//! ```
//!
//! Field types are `i` (integer), `l` (logical `T`/`F`), `s` (string without
//! blanks), `r` (`real(dp)` as its IEEE-754 binary64 bit pattern in
//! hexadecimal), `a` (`auto_diff_real_star_order1`: the value's bit pattern
//! followed by `/<lane>:<bits>` for every nonzero-bit `d1Array` lane, 1-based,
//! of [`STAR_AD_LANES`]), `v` (`real(dp)` vector, bit patterns joined by
//! commas), `iv` (`integer` vector joined by commas), and `sv` (sparse
//! `real(dp)` vector `<len>` or `<len>:<idx>=<bits>,...` with 1-based sorted
//! indices for every non-`+0.0` entry).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io::Write;

use spyres_autodiff::DualOrder1;

/// Number of `d1Array` lanes of MESA's `auto_diff_real_star_order1`
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:87`, the
/// `auto_diff_star_num_vars = i_xtra2_p1 = 33` slots of
/// `star_data/public/star_data_def.inc:255-288`).
pub const STAR_AD_LANES: usize = 33;

/// MESA's `auto_diff_real_star_order1` in MESA's own lane layout.
///
/// The `turb` kernels are generic over the lane count and treat every lane
/// alike, so replaying in MESA's 33-lane layout needs no mapping onto
/// `spyres-star`'s 24-lane `StarAdOrder1`.
pub type MesaAd = DualOrder1<STAR_AD_LANES>;

/// Error in a capture file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatError(pub String);

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "capture format error: {}", self.0)
    }
}

impl std::error::Error for FormatError {}

/// Field type of a schema entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    /// Integer (`i`).
    Int,
    /// Logical (`l`).
    Logical,
    /// String without blanks (`s`).
    Str,
    /// `real(dp)` bit pattern (`r`).
    Real,
    /// `auto_diff_real_star_order1` value and nonzero lanes (`a`).
    Ad,
    /// `real(dp)` vector, bit patterns joined by commas (`v`).
    Vec,
    /// Integer vector joined by commas (`iv`).
    IntVec,
    /// Sparse `real(dp)` vector (`sv`): `<len>` or `<len>:<idx>:<bits>,...`.
    SparseVec,
}

impl FieldType {
    /// Short schema type code (`i`, `l`, `s`, `r`, `a`, `v`, `iv`, `sv`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Int => "i",
            Self::Logical => "l",
            Self::Str => "s",
            Self::Real => "r",
            Self::Ad => "a",
            Self::Vec => "v",
            Self::IntVec => "iv",
            Self::SparseVec => "sv",
        }
    }

    /// Parses a schema type code.
    ///
    /// # Errors
    /// Returns [`FormatError`] when `code` is not a supported field type.
    pub fn parse(code: &str) -> Result<Self, FormatError> {
        match code {
            "i" => Ok(Self::Int),
            "l" => Ok(Self::Logical),
            "s" => Ok(Self::Str),
            "r" => Ok(Self::Real),
            "a" => Ok(Self::Ad),
            "v" => Ok(Self::Vec),
            "iv" => Ok(Self::IntVec),
            "sv" => Ok(Self::SparseVec),
            _ => Err(FormatError(format!("unknown field type `{code}`"))),
        }
    }
}

/// One decoded field value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Integer.
    Int(i64),
    /// Logical.
    Logical(bool),
    /// String.
    Str(String),
    /// Real, exact bits.
    Real(f64),
    /// Auto-diff value with all [`STAR_AD_LANES`] lanes, exact bits.
    Ad(Box<MesaAd>),
    /// Real vector, exact bits.
    Vec(Vec<f64>),
    /// Integer vector.
    IntVec(Vec<i64>),
    /// Sparse real vector: logical length and 1-based `(index, value)`
    /// entries for non-`+0.0` bits in ascending index order.
    SparseVec {
        /// Logical length of the dense vector.
        len: usize,
        /// Non-`+0.0` `(1-based index, value)` pairs sorted by index.
        entries: Vec<(usize, f64)>,
    },
    /// `NA`: the writer had no value for this field (any type).
    Missing,
}

impl Value {
    /// Matches `self` against `expected`, allowing [`Value::Missing`] for any
    /// declared type.
    #[must_use]
    pub fn matches_type(&self, expected: FieldType) -> bool {
        matches!(
            (self, expected),
            (Self::Missing, _)
                | (Self::Int(_), FieldType::Int)
                | (Self::Logical(_), FieldType::Logical)
                | (Self::Str(_), FieldType::Str)
                | (Self::Real(_), FieldType::Real)
                | (Self::Ad(_), FieldType::Ad)
                | (Self::Vec(_), FieldType::Vec)
                | (Self::IntVec(_), FieldType::IntVec)
                | (Self::SparseVec { .. }, FieldType::SparseVec)
        )
    }

    /// Serializes this value in capture-file token format.
    ///
    /// # Errors
    /// Returns [`FormatError`] if a string contains whitespace/is empty or a
    /// dense vector is empty (which cannot be represented as a single
    /// whitespace-separated token).
    pub fn encode(&self) -> Result<String, FormatError> {
        match self {
            Self::Missing => Ok(NOT_AVAILABLE.to_string()),
            Self::Int(v) => Ok(v.to_string()),
            Self::Logical(v) => Ok(if *v { "T" } else { "F" }.to_string()),
            Self::Str(s) => {
                if s.is_empty() || s.chars().any(char::is_whitespace) {
                    return Err(FormatError(format!(
                        "string field `{s}` must be non-empty without whitespace"
                    )));
                }
                Ok(s.clone())
            }
            Self::Real(v) => Ok(encode_real(*v)),
            Self::Ad(ad) => Ok(encode_ad(ad)),
            Self::Vec(vs) => {
                if vs.is_empty() {
                    return Err(FormatError(
                        "dense vector field cannot be empty".to_string(),
                    ));
                }
                Ok(encode_vec(vs))
            }
            Self::IntVec(vs) => {
                if vs.is_empty() {
                    return Err(FormatError(
                        "integer vector field cannot be empty".to_string(),
                    ));
                }
                Ok(encode_int_vec(vs))
            }
            Self::SparseVec { len, entries } => {
                for &(idx, _) in entries {
                    if idx == 0 || idx > *len {
                        return Err(FormatError(format!(
                            "sparse index {idx} out of range 1..={len}"
                        )));
                    }
                }
                Ok(encode_sparse_entries(*len, entries))
            }
        }
    }
}

/// Ordered field list of one record family, from its `SCHEMA` line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schema {
    /// Field names and types in record order.
    pub fields: Vec<(String, FieldType)>,
}

impl Schema {
    /// Parses the `<name>:<type>` tokens after `SCHEMA <family>`.
    ///
    /// # Errors
    /// Returns [`FormatError`] for a malformed token or unknown type.
    pub fn parse<'a>(
        tokens: impl Iterator<Item = &'a str>,
    ) -> Result<Self, FormatError> {
        let mut fields = Vec::new();
        for tok in tokens {
            let (name, code) = tok.split_once(':').ok_or_else(|| {
                FormatError(format!("schema token `{tok}` lacks a type"))
            })?;
            fields.push((name.to_string(), FieldType::parse(code)?));
        }
        Ok(Self { fields })
    }

    /// Formats this schema as `<name>:<type> ...`.
    #[must_use]
    pub fn format_fields(&self) -> String {
        self.fields
            .iter()
            .map(|(n, ty)| format!("{n}:{}", ty.code()))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Checks that this schema lists exactly `expected` (as written in the
    /// overlay patch), in order.
    ///
    /// # Errors
    /// Returns [`FormatError`] naming the first difference.
    pub fn check(
        &self,
        family: &str,
        expected: &str,
    ) -> Result<(), FormatError> {
        let want = Self::parse(expected.split_whitespace())?;
        if *self != want {
            return Err(FormatError(format!(
                "{family} schema in the capture differs from the one this \
                 replay tool implements:\n  capture: {:?}\n  expected: {:?}",
                self.fields, want.fields
            )));
        }
        Ok(())
    }
}

/// One record: its family and fields by name.
#[derive(Debug, Clone)]
pub struct Record {
    /// Record family (`TDC`, `MLT`, ...).
    pub family: String,
    /// 1-based line number in the capture file.
    pub line: usize,
    /// Index of the `RUN` block (process) the record belongs to, from 1.
    pub run: usize,
    values: HashMap<String, Value>,
}

/// Token written for a field the writer has no value for.
pub const NOT_AVAILABLE: &str = "NA";

/// Encodes a real as the overlay does (`Z16.16`: 16 upper-case hex digits).
#[must_use]
pub fn encode_real(x: f64) -> String {
    format!("{:016X}", x.to_bits())
}

/// Encodes an auto-diff value as the overlay does: the value's bits, then
/// `/<lane>:<bits>` for every lane (1-based) whose bits are not `+0.0`.
#[must_use]
pub fn encode_ad(x: &MesaAd) -> String {
    use std::fmt::Write as _;
    let mut s = encode_real(x.val);
    for (i, d) in x.d1.iter().enumerate() {
        if d.to_bits() != 0 {
            let _ = write!(s, "/{}:{:016X}", i + 1, d.to_bits());
        }
    }
    s
}

/// Encodes a real vector as the overlay does (`v`).
#[must_use]
pub fn encode_vec(x: &[f64]) -> String {
    x.iter()
        .map(|v| encode_real(*v))
        .collect::<Vec<_>>()
        .join(",")
}

/// Encodes an integer vector as the overlay does (`iv`).
#[must_use]
pub fn encode_int_vec(x: &[i64]) -> String {
    x.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Encodes a dense slice as a sparse vector (`sv`): `<len>` if all entries are
/// `+0.0`, else `<len>:<1-based idx>:<bits>,...` (preserving `-0.0`).
#[must_use]
pub fn encode_sparse_vec(x: &[f64]) -> String {
    let entries: Vec<(usize, f64)> = x
        .iter()
        .enumerate()
        .filter(|(_, v)| v.to_bits() != 0)
        .map(|(i, v)| (i + 1, *v))
        .collect();
    encode_sparse_entries(x.len(), &entries)
}

/// Encodes pre-filtered `(1-based index, value)` pairs as a sparse vector (`sv`).
#[must_use]
pub fn encode_sparse_entries(len: usize, entries: &[(usize, f64)]) -> String {
    use std::fmt::Write as _;
    let mut non_zero: BTreeMap<usize, f64> = BTreeMap::new();
    for &(idx, val) in entries {
        if val.to_bits() != 0 {
            non_zero.insert(idx, val);
        }
    }
    if non_zero.is_empty() {
        return len.to_string();
    }
    let mut s = format!("{len}:");
    for (pos, (idx, val)) in non_zero.iter().enumerate() {
        if pos > 0 {
            s.push(',');
        }
        let _ = write!(s, "{idx}:{}", encode_real(*val));
    }
    s
}

fn bits(tok: &str) -> Result<f64, FormatError> {
    u64::from_str_radix(tok, 16)
        .map(f64::from_bits)
        .map_err(|e| FormatError(format!("bad hex `{tok}`: {e}")))
}

fn parse_sparse_vec(
    line: usize,
    name: &str,
    tok: &str,
) -> Result<(usize, Vec<(usize, f64)>), FormatError> {
    let (len_str, rest) = match tok.split_once(':') {
        Some((l, r)) => (l, Some(r)),
        None => (tok, None),
    };
    let len: usize = len_str.parse().map_err(|e| {
        FormatError(format!("line {line}: {name}=`{tok}` bad length: {e}"))
    })?;
    let Some(items) = rest else {
        return Ok((len, Vec::new()));
    };
    if items.is_empty() {
        return Err(FormatError(format!(
            "line {line}: {name}=`{tok}` trailing `:` without entries"
        )));
    }
    let mut by_idx: BTreeMap<usize, f64> = BTreeMap::new();
    for item in items.split(',') {
        let (idx_str, hex) = item.split_once(':').ok_or_else(|| {
            FormatError(format!(
                "line {line}: {name} sparse entry `{item}` lacks `:`"
            ))
        })?;
        let idx: usize = idx_str.parse().map_err(|e| {
            FormatError(format!(
                "line {line}: {name} bad index `{idx_str}`: {e}"
            ))
        })?;
        if idx == 0 || idx > len {
            return Err(FormatError(format!(
                "line {line}: {name} index {idx} out of range 1..={len}"
            )));
        }
        let val = bits(hex)?;
        if by_idx.insert(idx, val).is_some() {
            return Err(FormatError(format!(
                "line {line}: {name} duplicate sparse index {idx}"
            )));
        }
    }
    Ok((len, by_idx.into_iter().collect()))
}

fn parse_ad(tok: &str) -> Result<MesaAd, FormatError> {
    let mut parts = tok.split('/');
    let val = bits(parts.next().unwrap_or(""))?;
    let mut d1 = [0.0_f64; STAR_AD_LANES];
    for lane in parts {
        let (idx, hex) = lane
            .split_once(':')
            .ok_or_else(|| FormatError(format!("bad lane `{lane}`")))?;
        let idx: usize = idx
            .parse()
            .map_err(|e| FormatError(format!("bad lane index `{idx}`: {e}")))?;
        if idx == 0 || idx > STAR_AD_LANES {
            return Err(FormatError(format!("lane {idx} out of range")));
        }
        d1[idx - 1] = bits(hex)?;
    }
    Ok(MesaAd::new(val, d1))
}

/// `(len, sorted (1-based index, value) pairs)` slice view of a sparse vector.
pub type SparseVecSlice<'a> = (usize, &'a [(usize, f64)]);

impl Record {
    /// Decodes the tokens after the family tag against `schema`.
    ///
    /// # Errors
    /// Returns [`FormatError`] on a field-count mismatch or a bad token.
    pub fn parse<'a>(
        family: &str,
        line: usize,
        run: usize,
        schema: &Schema,
        tokens: impl Iterator<Item = &'a str>,
    ) -> Result<Self, FormatError> {
        let toks: Vec<&str> = tokens.collect();
        if toks.len() != schema.fields.len() {
            return Err(FormatError(format!(
                "line {line}: {family} record has {} fields, schema {}",
                toks.len(),
                schema.fields.len()
            )));
        }
        let mut values = HashMap::with_capacity(toks.len());
        for (tok, (name, ty)) in toks.iter().zip(&schema.fields) {
            if *tok == NOT_AVAILABLE {
                values.insert(name.clone(), Value::Missing);
                continue;
            }
            let v = match ty {
                FieldType::Int => Value::Int(tok.parse().map_err(|e| {
                    FormatError(format!("line {line}: {name}=`{tok}`: {e}"))
                })?),
                FieldType::Logical => match *tok {
                    "T" => Value::Logical(true),
                    "F" => Value::Logical(false),
                    _ => {
                        return Err(FormatError(format!(
                            "line {line}: {name}=`{tok}` is not T or F"
                        )))
                    }
                },
                FieldType::Str => Value::Str((*tok).to_string()),
                FieldType::Real => Value::Real(bits(tok)?),
                FieldType::Ad => Value::Ad(Box::new(parse_ad(tok)?)),
                FieldType::Vec => Value::Vec(
                    tok.split(',').map(bits).collect::<Result<_, _>>()?,
                ),
                FieldType::IntVec => Value::IntVec(
                    tok.split(',')
                        .map(|s| {
                            s.parse::<i64>().map_err(|e| {
                                FormatError(format!(
                                    "line {line}: {name}=`{tok}`: {e}"
                                ))
                            })
                        })
                        .collect::<Result<_, _>>()?,
                ),
                FieldType::SparseVec => {
                    let (len, entries) = parse_sparse_vec(line, name, tok)?;
                    Value::SparseVec { len, entries }
                }
            };
            values.insert(name.clone(), v);
        }
        Ok(Self {
            family: family.to_string(),
            line,
            run,
            values,
        })
    }

    /// Field by name, if the schema has it.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&Value> {
        self.values.get(name)
    }

    fn get(&self, name: &str) -> Result<&Value, FormatError> {
        self.values.get(name).ok_or_else(|| {
            FormatError(format!("line {}: no field `{name}`", self.line))
        })
    }

    fn wrong(&self, name: &str, want: &str) -> FormatError {
        FormatError(format!("line {}: field `{name}` is not {want}", self.line))
    }

    /// Integer field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn int(&self, name: &str) -> Result<i64, FormatError> {
        match self.get(name)? {
            Value::Int(v) => Ok(*v),
            _ => Err(self.wrong(name, "an integer")),
        }
    }

    /// Logical field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn logical(&self, name: &str) -> Result<bool, FormatError> {
        match self.get(name)? {
            Value::Logical(v) => Ok(*v),
            _ => Err(self.wrong(name, "a logical")),
        }
    }

    /// String field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn str(&self, name: &str) -> Result<&str, FormatError> {
        match self.get(name)? {
            Value::Str(v) => Ok(v),
            _ => Err(self.wrong(name, "a string")),
        }
    }

    /// Real field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn real(&self, name: &str) -> Result<f64, FormatError> {
        match self.get(name)? {
            Value::Real(v) => Ok(*v),
            _ => Err(self.wrong(name, "a real")),
        }
    }

    /// Auto-diff field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn ad(&self, name: &str) -> Result<MesaAd, FormatError> {
        match self.get(name)? {
            Value::Ad(v) => Ok(**v),
            _ => Err(self.wrong(name, "an auto_diff value")),
        }
    }

    /// Dense real vector field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn vec(&self, name: &str) -> Result<&[f64], FormatError> {
        match self.get(name)? {
            Value::Vec(v) => Ok(v),
            _ => Err(self.wrong(name, "a real vector")),
        }
    }

    /// Integer vector field.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn int_vec(&self, name: &str) -> Result<&[i64], FormatError> {
        match self.get(name)? {
            Value::IntVec(v) => Ok(v),
            _ => Err(self.wrong(name, "an integer vector")),
        }
    }

    /// Sparse real vector field `(len, sorted (1-based index, value) pairs)`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if absent or of another type.
    pub fn sparse_vec(
        &self,
        name: &str,
    ) -> Result<SparseVecSlice<'_>, FormatError> {
        match self.get(name)? {
            Value::SparseVec { len, entries } => Ok((*len, entries)),
            _ => Err(self.wrong(name, "a sparse real vector")),
        }
    }

    /// Call context `site model solver_iter k` for reports.
    #[must_use]
    pub fn context(&self) -> String {
        self.context_for(&["site", "model", "solver_iter", "k"])
    }

    /// Call context using the supplied key field names for reports.
    #[must_use]
    pub fn context_for(&self, key_fields: &[&str]) -> String {
        let mut parts = Vec::with_capacity(key_fields.len() + 2);
        parts.push(self.family.clone());
        for &name in key_fields {
            let v = match self.value(name) {
                Some(Value::Int(i)) => i.to_string(),
                Some(Value::Str(s)) => s.clone(),
                Some(Value::Logical(b)) => {
                    if *b { "T" } else { "F" }.to_string()
                }
                _ => "?".to_string(),
            };
            parts.push(format!("{name}={v}"));
        }
        parts.push(format!("run={}", self.run));
        let line_s = format!("(line {})", self.line);
        let head = parts.remove(0);
        // Preserve canonical `FAM site=.. run=.. model=.. solver_iter=.. k=..`
        // when the first key is `site`, matching existing reports verbatim.
        if key_fields.first() == Some(&"site") {
            let run_tok = parts.pop().unwrap_or_default();
            let site_tok = parts.remove(0);
            let mut ordered = vec![head, site_tok, run_tok];
            ordered.extend(parts);
            ordered.push(line_s);
            return ordered.join(" ");
        }
        parts.insert(0, head);
        parts.push(line_s);
        parts.join(" ")
    }
}

/// Type-checked record line serializer against a [`Schema`].
pub struct RecordBuilder<'a> {
    family: &'a str,
    schema: &'a Schema,
    tokens: Vec<Option<String>>,
}

impl<'a> RecordBuilder<'a> {
    /// Creates an empty builder for `family` following `schema`.
    #[must_use]
    pub fn new(family: &'a str, schema: &'a Schema) -> Self {
        Self {
            family,
            schema,
            tokens: vec![None; schema.fields.len()],
        }
    }

    /// Sets field `name` to `value`, validating existence and [`FieldType`].
    ///
    /// # Errors
    /// Returns [`FormatError`] on an unknown field name, type mismatch, or
    /// unencodable value.
    pub fn set(
        &mut self,
        name: &str,
        value: &Value,
    ) -> Result<(), FormatError> {
        let idx = self
            .schema
            .fields
            .iter()
            .position(|(n, _)| n == name)
            .ok_or_else(|| {
                FormatError(format!(
                    "{}: no field `{name}` in schema",
                    self.family
                ))
            })?;
        let expected = self.schema.fields[idx].1;
        if !value.matches_type(expected) {
            return Err(FormatError(format!(
                "{}: field `{name}` expects {expected:?}",
                self.family
            )));
        }
        self.tokens[idx] = Some(value.encode()?);
        Ok(())
    }

    /// Formats the complete record line (`<family> <tok1> ...`).
    ///
    /// # Errors
    /// Returns [`FormatError`] if any schema field has not been populated.
    pub fn build(self) -> Result<String, FormatError> {
        let mut out = String::from(self.family);
        for (slot, (name, _)) in
            self.tokens.into_iter().zip(&self.schema.fields)
        {
            let tok = slot.ok_or_else(|| {
                FormatError(format!(
                    "{}: missing field `{name}` when building record",
                    self.family
                ))
            })?;
            out.push(' ');
            out.push_str(&tok);
        }
        Ok(out)
    }
}

/// Streaming writer of a capture file enforcing schema conformance.
pub struct CaptureWriter<W: Write> {
    writer: W,
    schemas: HashMap<String, Schema>,
}

impl<W: Write> CaptureWriter<W> {
    /// Wraps an arbitrary [`Write`] sink.
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            schemas: HashMap::new(),
        }
    }

    /// Writes a `# <line>` provenance header line.
    ///
    /// # Errors
    /// Returns [`FormatError`] on I/O failure.
    pub fn write_header(&mut self, line: &str) -> Result<(), FormatError> {
        writeln!(self.writer, "# {line}")
            .map_err(|e| FormatError(format!("write: {e}")))
    }

    /// Writes a `RUN` separator line.
    ///
    /// # Errors
    /// Returns [`FormatError`] on I/O failure.
    pub fn write_run(&mut self) -> Result<(), FormatError> {
        writeln!(self.writer, "RUN")
            .map_err(|e| FormatError(format!("write: {e}")))
    }

    /// Registers and writes a `SCHEMA <family> ...` line.
    ///
    /// # Errors
    /// Returns [`FormatError`] on I/O failure or if the same family is
    /// re-declared with a different schema.
    pub fn write_schema(
        &mut self,
        family: &str,
        schema: &Schema,
    ) -> Result<(), FormatError> {
        if let Some(prev) = self.schemas.get(family) {
            if prev != schema {
                return Err(FormatError(format!(
                    "{family}: cannot change schema inside capture"
                )));
            }
        } else {
            self.schemas.insert(family.to_string(), schema.clone());
        }
        writeln!(self.writer, "SCHEMA {family} {}", schema.format_fields())
            .map_err(|e| FormatError(format!("write: {e}")))
    }

    /// Writes a `CONFIG <family> <k=v> ...` line.
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed keys/values or I/O failure.
    pub fn write_config(
        &mut self,
        family: &str,
        entries: &[(&str, &str)],
    ) -> Result<(), FormatError> {
        write!(self.writer, "CONFIG {family}")
            .map_err(|e| FormatError(format!("write: {e}")))?;
        for &(k, v) in entries {
            if k.is_empty()
                || v.is_empty()
                || k.chars().any(char::is_whitespace)
                || v.chars().any(char::is_whitespace)
            {
                return Err(FormatError(format!(
                    "CONFIG {family}: invalid entry `{k}={v}`"
                )));
            }
            write!(self.writer, " {k}={v}")
                .map_err(|e| FormatError(format!("write: {e}")))?;
        }
        writeln!(self.writer).map_err(|e| FormatError(format!("write: {e}")))
    }

    /// Validates `values` against the previously written `SCHEMA <family>` and
    /// writes one record line.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `family` has no schema yet, any value fails
    /// type/completeness checks, or writing fails.
    pub fn write_record(
        &mut self,
        family: &str,
        values: &[(&str, &Value)],
    ) -> Result<(), FormatError> {
        let schema = self.schemas.get(family).ok_or_else(|| {
            FormatError(format!("cannot write `{family}` record before SCHEMA"))
        })?;
        let mut builder = RecordBuilder::new(family, schema);
        for &(name, val) in values {
            builder.set(name, val)?;
        }
        let line = builder.build()?;
        writeln!(self.writer, "{line}")
            .map_err(|e| FormatError(format!("write: {e}")))
    }

    /// Flushes and returns the underlying writer.
    ///
    /// # Errors
    /// Returns [`FormatError`] if flushing fails.
    pub fn into_inner(mut self) -> Result<W, FormatError> {
        self.writer
            .flush()
            .map_err(|e| FormatError(format!("flush: {e}")))?;
        Ok(self.writer)
    }
}

/// Streaming reader of a capture file.
///
/// Header (`#`) lines are kept in [`CaptureReader::header`]; `RUN` lines
/// advance the run index; `SCHEMA` lines define (or must repeat) a family's
/// field list; `CONFIG` lines replace a family's configuration
/// ([`CaptureReader::config`]); every other line is a record of a family
/// with a schema.
pub struct CaptureReader<R> {
    lines: std::io::Lines<R>,
    line_no: usize,
    run: usize,
    schemas: HashMap<String, Schema>,
    configs: HashMap<String, (usize, String)>,
    config_count: usize,
    /// Provenance header lines, without the leading `# `.
    pub header: Vec<String>,
}

impl<R: std::io::BufRead> CaptureReader<R> {
    /// Wraps a buffered reader.
    pub fn new(reader: R) -> Self {
        Self {
            lines: reader.lines(),
            line_no: 0,
            run: 0,
            schemas: HashMap::new(),
            configs: HashMap::new(),
            config_count: 0,
            header: Vec::new(),
        }
    }

    /// Latest `CONFIG <family>` line read so far: a sequence number that
    /// changes with every `CONFIG` line, and the entries after the family.
    #[must_use]
    pub fn config(&self, family: &str) -> Option<(usize, &str)> {
        self.configs.get(family).map(|(n, s)| (*n, s.as_str()))
    }

    /// Schema of `family`, once its `SCHEMA` line has been read.
    #[must_use]
    pub fn schema(&self, family: &str) -> Option<&Schema> {
        self.schemas.get(family)
    }

    /// Family names whose `SCHEMA` lines have been read so far.
    pub fn schema_families(&self) -> impl Iterator<Item = &str> + '_ {
        self.schemas.keys().map(String::as_str)
    }

    /// Family names whose `CONFIG` lines have been read so far.
    pub fn config_families(&self) -> impl Iterator<Item = &str> + '_ {
        self.configs.keys().map(String::as_str)
    }

    /// Returns the next record, or `None` at the end of the file.
    ///
    /// # Errors
    /// Returns [`FormatError`] on an I/O error, a record before its schema,
    /// a schema that changes between runs, or a malformed line.
    pub fn next_record(&mut self) -> Result<Option<Record>, FormatError> {
        for line in self.lines.by_ref() {
            self.line_no += 1;
            let line = line.map_err(|e| FormatError(format!("read: {e}")))?;
            if let Some(h) = line.strip_prefix('#') {
                self.header.push(h.trim().to_string());
                continue;
            }
            let mut toks = line.split_whitespace();
            let Some(tag) = toks.next() else { continue };
            match tag {
                "RUN" => self.run += 1,
                "CONFIG" => {
                    let family = toks.next().ok_or_else(|| {
                        FormatError(format!(
                            "line {}: bare CONFIG",
                            self.line_no
                        ))
                    })?;
                    self.config_count += 1;
                    let rest = toks.collect::<Vec<_>>().join(" ");
                    self.configs
                        .insert(family.to_string(), (self.config_count, rest));
                }
                "SCHEMA" => {
                    let family = toks.next().ok_or_else(|| {
                        FormatError(format!(
                            "line {}: bare SCHEMA",
                            self.line_no
                        ))
                    })?;
                    let schema = Schema::parse(toks)?;
                    if let Some(old) = self.schemas.get(family) {
                        if *old != schema {
                            return Err(FormatError(format!(
                                "line {}: {family} schema changed",
                                self.line_no
                            )));
                        }
                    } else {
                        self.schemas.insert(family.to_string(), schema);
                    }
                }
                family => {
                    let schema = self.schemas.get(family).ok_or_else(|| {
                        FormatError(format!(
                            "line {}: record `{family}` before its SCHEMA",
                            self.line_no
                        ))
                    })?;
                    return Record::parse(
                        family,
                        self.line_no,
                        self.run,
                        schema,
                        toks,
                    )
                    .map(Some);
                }
            }
        }
        Ok(None)
    }
}
