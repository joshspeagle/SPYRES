// SPDX-License-Identifier: GPL-3.0-or-later
//! Declarative probe specifications loaded from TOML or built-in definitions.
//!
//! Each probe family (`TDC`, `MLT`, `GETR`, `EOS`, or custom families in a
//! `probes.toml` manifest) declares its replay role ([`FamilyKind`]), call-key
//! fields for ordering and cross-run matching, optional element naming rules for
//! vector/sparse-vector fields ([`ElementLabels`]), and optional `CONFIG`
//! control schemas ([`ConfigSpec`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::record::{FieldType, FormatError, Schema};

/// Default key fields used to align calls and identify record context.
pub const DEFAULT_KEY_FIELDS: &[&str] = &["site", "model", "solver_iter", "k"];

/// How a captured record family participates in replay and comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyKind {
    /// Pure routine/kernel boundary whose inputs allow standalone replay.
    Kernel,
    /// Caller-assembly or star-state boundary compared across captures rather
    /// than replayed standalone.
    CompareOnly,
}

impl FamilyKind {
    /// Parses a family kind token (`"kernel"` or `"compare_only"`).
    ///
    /// # Errors
    /// Returns [`FormatError`] for any other string.
    pub fn parse(raw: &str) -> Result<Self, FormatError> {
        match raw {
            "kernel" => Ok(Self::Kernel),
            "compare_only" => Ok(Self::CompareOnly),
            _ => Err(FormatError(format!(
                "unknown family kind `{raw}` (expected `kernel` or \
                 `compare_only`)"
            ))),
        }
    }

    /// Canonical TOML string form.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::CompareOnly => "compare_only",
        }
    }
}

/// Role of a declared field within a record schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldRole {
    /// Alignment / context key (for example `site`, `model`, `solver_iter`, `k`).
    Key,
    /// Input supplied to the subroutine.
    Input,
    /// Output produced by the subroutine.
    Output,
}

impl FieldRole {
    /// Parses a field role (`"key"`, `"input"`, or `"output"`).
    ///
    /// # Errors
    /// Returns [`FormatError`] for any other string.
    pub fn parse(raw: &str) -> Result<Self, FormatError> {
        match raw {
            "key" => Ok(Self::Key),
            "input" => Ok(Self::Input),
            "output" => Ok(Self::Output),
            _ => Err(FormatError(format!(
                "unknown field role `{raw}` (expected `key`, `input`, or \
                 `output`)"
            ))),
        }
    }
}

/// One declarative schema field entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldSpec {
    /// Field identifier matching the capture `SCHEMA` token name.
    pub name: String,
    /// Encoded field representation.
    pub ty: FieldType,
    /// Logical role within the probe record.
    pub role: FieldRole,
}

/// Declarative naming scheme for elements of a vector or sparse-vector field.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ElementLabels {
    /// Default 1-based positional indexing: `field(1)`, `field(2)`, ...
    #[default]
    Indexed,
    /// Explicit per-index labels, falling back to 1-based indexing past the end.
    Named(Vec<String>),
    /// Interleaved 2D array layout `(group, index)`: e.g.
    /// `field(lnPgas, species 1)`.
    Grouped {
        /// Repeating inner-axis labels (fastest-varying index).
        groups: Vec<String>,
        /// Outer-axis category word (e.g. `"species"`).
        group_label: String,
    },
}

impl ElementLabels {
    /// Formats the report label of element `i` (0-based) of `field`.
    #[must_use]
    pub fn format(&self, field: &str, i: usize) -> String {
        match self {
            Self::Indexed => format!("{field}({})", i + 1),
            Self::Named(names) => names.get(i).map_or_else(
                || format!("{field}({})", i + 1),
                |n| format!("{field}({n})"),
            ),
            Self::Grouped {
                groups,
                group_label,
            } => {
                if groups.is_empty() {
                    return format!("{field}({})", i + 1);
                }
                let g = &groups[i % groups.len()];
                let idx = i / groups.len() + 1;
                if group_label.is_empty() {
                    format!("{field}({g}, {idx})")
                } else {
                    format!("{field}({g}, {group_label} {idx})")
                }
            }
        }
    }
}

/// One control field entry inside a `CONFIG <FAMILY>` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigFieldSpec {
    /// Control name (without array suffix).
    pub name: String,
    /// Control type (`Int`, `Logical`, `Str`, `Real`).
    pub ty: FieldType,
    /// Array length `N` when emitted as `name(1)..=name(N)`, or `None` for
    /// a scalar control.
    pub count: Option<usize>,
}

/// Declarative specification of a `CONFIG <FAMILY>` line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConfigSpec {
    /// Ordered scalar and array controls expected on the `CONFIG` line.
    pub fields: Vec<ConfigFieldSpec>,
}

impl ConfigSpec {
    /// All expanded control names (`name` for scalars, `name(1)..=name(N)` for
    /// arrays).
    #[must_use]
    pub fn expected_names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for f in &self.fields {
            match f.count {
                Some(n) => {
                    for i in 1..=n {
                        names.insert(format!("{}({i})", f.name));
                    }
                }
                None => {
                    names.insert(f.name.clone());
                }
            }
        }
        names
    }

    /// Declared field type for an expanded control name (stripping `(idx)`).
    #[must_use]
    pub fn field_type(&self, control: &str) -> Option<FieldType> {
        let base = control
            .split_once('(')
            .map_or(control, |(prefix, _)| prefix);
        self.fields
            .iter()
            .find(|f| f.name == base || f.name == control)
            .map(|f| f.ty)
    }

    /// Parses and validates `name=value` tokens of a `CONFIG <FAMILY>` line.
    ///
    /// When `self.fields` is non-empty, every declared scalar and array control
    /// must be present exactly once, unknown controls are rejected, and scalar
    /// syntax is checked against the declared type (`i`, `l`, `s`, `r`).
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed, duplicate, unknown, missing, or
    /// ill-typed controls.
    pub fn parse_tokens<'a>(
        &self,
        family: &str,
        tokens: impl Iterator<Item = &'a str>,
    ) -> Result<ConfigMap, FormatError> {
        let mut map = BTreeMap::new();
        for tok in tokens {
            let (name, value) = tok.split_once('=').ok_or_else(|| {
                FormatError(format!("CONFIG {family}: entry `{tok}` lacks `=`"))
            })?;
            if map.insert(name.to_string(), value.to_string()).is_some() {
                return Err(FormatError(format!(
                    "CONFIG {family}: control `{name}` given twice"
                )));
            }
        }
        if !self.fields.is_empty() {
            let expected = self.expected_names();
            if let Some(extra) = map.keys().find(|k| !expected.contains(*k)) {
                return Err(FormatError(format!(
                    "CONFIG {family}: unknown control `{extra}`"
                )));
            }
            if let Some(missing) =
                expected.iter().find(|k| !map.contains_key(*k))
            {
                return Err(FormatError(format!(
                    "CONFIG {family}: no control `{missing}`"
                )));
            }
        }
        let cfg = ConfigMap {
            family: family.to_string(),
            entries: map,
        };
        if !self.fields.is_empty() {
            for f in &self.fields {
                match f.count {
                    None => validate_config_entry(&cfg, &f.name, f.ty)?,
                    Some(n) => {
                        for i in 1..=n {
                            let key = format!("{}({i})", f.name);
                            validate_config_entry(&cfg, &key, f.ty)?;
                        }
                    }
                }
            }
        }
        Ok(cfg)
    }
}

fn validate_config_entry(
    cfg: &ConfigMap,
    name: &str,
    ty: FieldType,
) -> Result<(), FormatError> {
    match ty {
        FieldType::Int => {
            let _ = cfg.int(name)?;
        }
        FieldType::Logical => {
            let _ = cfg.logical(name)?;
        }
        FieldType::Str => {
            let _ = cfg.string(name)?;
        }
        FieldType::Real => {
            let _ = cfg.real(name)?;
        }
        _ => {}
    }
    Ok(())
}

/// Decoded `CONFIG <FAMILY>` key-value map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigMap {
    family: String,
    entries: BTreeMap<String, String>,
}

impl ConfigMap {
    /// Family name the configuration applies to.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Raw control map by control name.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<String, String> {
        &self.entries
    }

    /// Looks up raw token text for control `name`.
    ///
    /// # Errors
    /// Returns [`FormatError`] when `name` is absent.
    pub fn raw(&self, name: &str) -> Result<&str, FormatError> {
        self.entries.get(name).map(String::as_str).ok_or_else(|| {
            FormatError(format!("CONFIG {}: no control `{name}`", self.family))
        })
    }

    /// Decodes a hex IEEE-754 `f64` control.
    ///
    /// # Errors
    /// Returns [`FormatError`] when absent or invalid 64-bit hex.
    pub fn real(&self, name: &str) -> Result<f64, FormatError> {
        let tok = self.raw(name)?;
        u64::from_str_radix(tok, 16)
            .map(f64::from_bits)
            .map_err(|e| {
                FormatError(format!(
                    "CONFIG {}: {name}=`{tok}`: {e}",
                    self.family
                ))
            })
    }

    /// Decodes a Fortran logical (`T` or `F`) control.
    ///
    /// # Errors
    /// Returns [`FormatError`] when absent or neither `T` nor `F`.
    pub fn logical(&self, name: &str) -> Result<bool, FormatError> {
        match self.raw(name)? {
            "T" => Ok(true),
            "F" => Ok(false),
            tok => Err(FormatError(format!(
                "CONFIG {}: {name}=`{tok}` is not T or F",
                self.family
            ))),
        }
    }

    /// Decodes an integer control.
    ///
    /// # Errors
    /// Returns [`FormatError`] when absent or non-integer.
    pub fn int(&self, name: &str) -> Result<i64, FormatError> {
        let tok = self.raw(name)?;
        tok.parse().map_err(|e| {
            FormatError(format!("CONFIG {}: {name}=`{tok}`: {e}", self.family))
        })
    }

    /// Decodes a single-quoted string control (`'...'`, blanks encoded as `~`),
    /// trimmed.
    ///
    /// # Errors
    /// Returns [`FormatError`] when absent or missing surrounding quotes.
    pub fn string(&self, name: &str) -> Result<String, FormatError> {
        let tok = self.raw(name)?;
        let inner = tok
            .strip_prefix('\'')
            .and_then(|t| t.strip_suffix('\''))
            .ok_or_else(|| {
            FormatError(format!(
                "CONFIG {}: {name}=`{tok}` not quoted",
                self.family
            ))
        })?;
        Ok(inner.replace('~', " ").trim().to_string())
    }

    /// Builds a uniform error explaining an unsupported control value.
    #[must_use]
    pub fn unsupported(
        &self,
        name: &str,
        value: &str,
        why: &str,
    ) -> FormatError {
        FormatError(format!(
            "CONFIG {}: {name} = {value} is not replayable: {why}",
            self.family
        ))
    }
}

/// Declarative specification of one capture record family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilySpec {
    /// Family tag emitted after `SCHEMA`, `CONFIG`, or at record start.
    pub family: String,
    /// Replay classification.
    pub kind: FamilyKind,
    /// Earliest-divergence tie-break rank (`0` before `1`, e.g. `GETR` = `0`).
    pub rank: u8,
    /// Ordered call-key field names used for alignment and context lines.
    pub key_fields: Vec<String>,
    /// Ordered schema fields with roles.
    pub fields: Vec<FieldSpec>,
    /// Parsed [`Schema`] matching `fields`, when `fields` is non-empty.
    pub schema: Option<Schema>,
    /// Optional per-field element labels (keyed by bare field name without
    /// `out_` / `out ` prefix).
    pub element_labels: BTreeMap<String, ElementLabels>,
    /// Optional `CONFIG <FAMILY>` control schema.
    pub config: Option<ConfigSpec>,
}

impl FamilySpec {
    /// Builds a [`FamilySpec`] from a `SCHEMA` field list string
    /// (`"site:i ... out_x:r"`).
    ///
    /// When `explicit_outputs` is `None`, fields whose names start with
    /// `"out_"` take [`FieldRole::Output`]; otherwise fields listed in
    /// `explicit_outputs` do. Fields listed in `key_fields` take
    /// [`FieldRole::Key`].
    ///
    /// # Errors
    /// Returns [`FormatError`] when `schema_fields` cannot be parsed or an
    /// `explicit_outputs` / `key_fields` entry is missing from `schema_fields`.
    pub fn from_schema_str(
        family: impl Into<String>,
        kind: FamilyKind,
        rank: u8,
        schema_fields: &str,
        key_fields: Vec<String>,
        explicit_outputs: Option<&[String]>,
    ) -> Result<Self, FormatError> {
        let family = family.into();
        let toks: Vec<&str> = schema_fields.split_whitespace().collect();
        let schema = Schema::parse(toks.into_iter())?;
        let key_set: BTreeSet<&str> =
            key_fields.iter().map(String::as_str).collect();
        let out_set: Option<BTreeSet<&str>> =
            explicit_outputs.map(|o| o.iter().map(String::as_str).collect());

        for &k in &key_set {
            if !schema.fields.iter().any(|(n, _)| n == k) {
                return Err(FormatError(format!(
                    "probe {family}: key_field `{k}` absent from schema"
                )));
            }
        }
        if let Some(ref outs) = out_set {
            for &o in outs {
                if !schema.fields.iter().any(|(n, _)| n == o) {
                    return Err(FormatError(format!(
                        "probe {family}: output `{o}` absent from schema"
                    )));
                }
            }
        }

        let fields = schema
            .fields
            .iter()
            .map(|(name, ty)| {
                let is_out = out_set.as_ref().map_or_else(
                    || name.starts_with("out_"),
                    |outs| outs.contains(name.as_str()),
                );
                let role = if is_out {
                    FieldRole::Output
                } else if key_set.contains(name.as_str()) {
                    FieldRole::Key
                } else {
                    FieldRole::Input
                };
                FieldSpec {
                    name: name.clone(),
                    ty: *ty,
                    role,
                }
            })
            .collect();

        Ok(Self {
            family,
            kind,
            rank,
            key_fields,
            fields,
            schema: Some(schema),
            element_labels: BTreeMap::new(),
            config: None,
        })
    }

    /// Key field names as string slices.
    #[must_use]
    pub fn key_field_refs(&self) -> Vec<&str> {
        self.key_fields.iter().map(String::as_str).collect()
    }

    /// Formats the report label for element `i` (0-based) of vector or sparse
    /// vector `field` (preserving any `out_` / `out ` prefix on `field`).
    #[must_use]
    pub fn element_name(&self, field: &str, i: usize) -> String {
        let base = field
            .strip_prefix("out_")
            .or_else(|| field.strip_prefix("out "))
            .unwrap_or(field);
        self.element_labels.get(base).map_or_else(
            || format!("{field}({})", i + 1),
            |l| l.format(field, i),
        )
    }

    /// Declared output fields in schema order.
    pub fn output_fields(&self) -> impl Iterator<Item = &FieldSpec> {
        self.fields.iter().filter(|f| f.role == FieldRole::Output)
    }

    /// Declared input fields in schema order.
    pub fn input_fields(&self) -> impl Iterator<Item = &FieldSpec> {
        self.fields.iter().filter(|f| f.role == FieldRole::Input)
    }
}

/// Complete declarative probe manifest (built-in or loaded from `probes.toml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeManifest {
    /// Manifest format version (currently `1`).
    pub version: u32,
    /// Environment variable / Fortran overlay marker (default `"SPYRES_REPLAY"`).
    pub marker: String,
    /// Default call-key fields when a probe omits `key_fields`.
    pub default_key_fields: Vec<String>,
    /// Declared families keyed by uppercase family tag.
    pub families: BTreeMap<String, FamilySpec>,
}

impl Default for ProbeManifest {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeManifest {
    /// Empty manifest with standard defaults and no families.
    #[must_use]
    pub fn new() -> Self {
        Self {
            version: 1,
            marker: "SPYRES_REPLAY".to_string(),
            default_key_fields: DEFAULT_KEY_FIELDS
                .iter()
                .map(ToString::to_string)
                .collect(),
            families: BTreeMap::new(),
        }
    }

    /// Manifest containing the built-in MESA/SPYRES families
    /// (`TDC`, `MLT`, `GETR`, `EOS`, `KAP`, `KAP_EC`).
    #[must_use]
    pub fn builtin() -> Self {
        let mut m = Self::new();
        for spec in [
            crate::turb::tdc_spec(),
            crate::turb::mlt_spec(),
            crate::turb::getr_spec(),
            crate::eos::eos_spec(),
            crate::kap::kap_spec(),
            crate::kap::kap_ec_spec(),
        ] {
            m.insert(spec);
        }
        m
    }

    /// Inserts or replaces a family specification.
    pub fn insert(&mut self, spec: FamilySpec) {
        self.families.insert(spec.family.clone(), spec);
    }

    /// Looks up a family specification by tag.
    #[must_use]
    pub fn get(&self, family: &str) -> Option<&FamilySpec> {
        self.families.get(family)
    }

    /// Reads and parses a `probes.toml` file from disk.
    ///
    /// # Errors
    /// Returns [`FormatError`] on I/O failure or invalid manifest syntax.
    pub fn from_file(path: &Path) -> Result<Self, FormatError> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            FormatError(format!("read {}: {e}", path.display()))
        })?;
        Self::from_toml_str(&text)
    }

    /// Parses a `probes.toml` document from text.
    ///
    /// Unknown keys inside `[probes.fortran]` or top-level metadata used only by
    /// the Fortran patch generator are ignored cleanly.
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed TOML or invalid probe schema.
    pub fn from_toml_str(src: &str) -> Result<Self, FormatError> {
        let root = parse_toml_table(src)?;
        let mut manifest = Self::new();

        if let Some(v) = root.get("version") {
            let n = v.as_int("version")?;
            if n <= 0 {
                return Err(FormatError(format!(
                    "probes.toml: version must be positive, got {n}"
                )));
            }
            manifest.version = u32::try_from(n)
                .map_err(|_| FormatError("version overflow".into()))?;
        }
        if let Some(v) = root.get("marker") {
            manifest.marker = v.as_str("marker")?.to_string();
        }
        if let Some(v) = root.get("key_fields") {
            manifest.default_key_fields = v.as_str_list("key_fields")?;
        }

        if let Some(probes_val) = root.get("probes") {
            let probes = probes_val.as_array("probes")?;
            for (idx, item) in probes.iter().enumerate() {
                let tbl = item.as_table(&format!("probes[{idx}]"))?;
                let Some(spec) =
                    parse_probe_table(tbl, idx, &manifest.default_key_fields)?
                else {
                    continue;
                };
                if manifest.families.contains_key(&spec.family) {
                    return Err(FormatError(format!(
                        "probes.toml: duplicate family `{}`",
                        spec.family
                    )));
                }
                manifest.insert(spec);
            }
        }
        Ok(manifest)
    }
}

fn parse_probe_table(
    tbl: &BTreeMap<String, TomlVal>,
    idx: usize,
    default_keys: &[String],
) -> Result<Option<FamilySpec>, FormatError> {
    let ctx = format!("probes[{idx}]");
    let family = tbl
        .get("family")
        .ok_or_else(|| FormatError(format!("{ctx}: missing `family`")))?
        .as_str(&format!("{ctx}.family"))?
        .to_string();

    if let Some(en) = tbl.get("enabled") {
        if !en.as_bool(&format!("{family}.enabled"))? {
            return Ok(None);
        }
    }
    let kind = match tbl.get("kind") {
        Some(v) => FamilyKind::parse(v.as_str(&format!("{family}.kind"))?)?,
        None => FamilyKind::Kernel,
    };
    let default_rank = match kind {
        FamilyKind::CompareOnly => 0,
        FamilyKind::Kernel => 1,
    };
    let rank = match tbl.get("rank") {
        Some(v) => {
            let n = v.as_int(&format!("{family}.rank"))?;
            u8::try_from(n).map_err(|_| {
                FormatError(format!("{family}.rank `{n}` out of 0..=255"))
            })?
        }
        None => default_rank,
    };
    let key_fields = match tbl.get("key_fields") {
        Some(v) => v.as_str_list(&format!("{family}.key_fields"))?,
        None => default_keys.to_vec(),
    };
    let explicit_outputs = match tbl.get("outputs") {
        Some(v) => Some(v.as_str_list(&format!("{family}.outputs"))?),
        None => None,
    };

    let mut spec = if let Some(schema_val) = tbl.get("schema") {
        let schema_str = schema_val.as_str(&format!("{family}.schema"))?;
        FamilySpec::from_schema_str(
            family.clone(),
            kind,
            rank,
            schema_str,
            key_fields,
            explicit_outputs.as_deref(),
        )?
    } else if let Some(fields_val) = tbl.get("fields") {
        parse_structured_fields(
            &family,
            kind,
            rank,
            fields_val.as_array(&format!("{family}.fields"))?,
            key_fields,
            explicit_outputs.as_deref(),
        )?
    } else {
        return Err(FormatError(format!(
            "probe {family}: requires either `schema` or `fields`"
        )));
    };

    if let Some(el_val) = tbl.get("element_labels") {
        let el_tbl = el_val.as_table(&format!("{family}.element_labels"))?;
        for (field, def) in el_tbl {
            let parsed = parse_element_labels(
                def,
                &format!("{family}.element_labels.{field}"),
            )?;
            spec.element_labels.insert(field.clone(), parsed);
        }
    }

    if let Some(cfg_val) = tbl.get("config") {
        let cfg_tbl = cfg_val.as_table(&format!("{family}.config"))?;
        spec.config =
            Some(parse_config_spec(cfg_tbl, &format!("{family}.config"))?);
    }

    Ok(Some(spec))
}

fn parse_structured_fields(
    family: &str,
    kind: FamilyKind,
    rank: u8,
    arr: &[TomlVal],
    key_fields: Vec<String>,
    explicit_outputs: Option<&[String]>,
) -> Result<FamilySpec, FormatError> {
    let key_set: BTreeSet<&str> =
        key_fields.iter().map(String::as_str).collect();
    let out_set: Option<BTreeSet<&str>> =
        explicit_outputs.map(|o| o.iter().map(String::as_str).collect());
    let mut toks = Vec::with_capacity(arr.len());
    let mut fields = Vec::with_capacity(arr.len());

    for (i, item) in arr.iter().enumerate() {
        let ft = item.as_table(&format!("{family}.fields[{i}]"))?;
        let name = ft
            .get("name")
            .ok_or_else(|| {
                FormatError(format!("{family}.fields[{i}]: missing `name`"))
            })?
            .as_str(&format!("{family}.fields[{i}].name"))?
            .to_string();
        let code = ft
            .get("type")
            .ok_or_else(|| {
                FormatError(format!("{family}.fields[{i}]: missing `type`"))
            })?
            .as_str(&format!("{family}.fields[{i}].type"))?;
        let ty = FieldType::parse(code)?;
        let role = if let Some(r) = ft.get("role") {
            FieldRole::parse(r.as_str(&format!("{family}.fields[{i}].role"))?)?
        } else {
            let is_out = out_set.as_ref().map_or_else(
                || name.starts_with("out_"),
                |outs| outs.contains(name.as_str()),
            );
            if is_out {
                FieldRole::Output
            } else if key_set.contains(name.as_str()) {
                FieldRole::Key
            } else {
                FieldRole::Input
            }
        };
        toks.push(format!("{name}:{}", ty.code()));
        fields.push(FieldSpec { name, ty, role });
    }

    let schema = Schema::parse(toks.iter().map(String::as_str))?;
    for &k in &key_set {
        if !schema.fields.iter().any(|(n, _)| n == k) {
            return Err(FormatError(format!(
                "probe {family}: key_field `{k}` absent from fields"
            )));
        }
    }
    Ok(FamilySpec {
        family: family.to_string(),
        kind,
        rank,
        key_fields,
        fields,
        schema: Some(schema),
        element_labels: BTreeMap::new(),
        config: None,
    })
}

fn parse_element_labels(
    val: &TomlVal,
    ctx: &str,
) -> Result<ElementLabels, FormatError> {
    if let Ok(names) = val.as_str_list(ctx) {
        return Ok(ElementLabels::Named(names));
    }
    let tbl = val.as_table(ctx)?;
    let kind = tbl
        .get("kind")
        .ok_or_else(|| FormatError(format!("{ctx}: missing `kind`")))?
        .as_str(&format!("{ctx}.kind"))?;
    match kind {
        "indexed" => Ok(ElementLabels::Indexed),
        "named" => {
            let names = tbl
                .get("names")
                .ok_or_else(|| FormatError(format!("{ctx}: missing `names`")))?
                .as_str_list(&format!("{ctx}.names"))?;
            Ok(ElementLabels::Named(names))
        }
        "grouped" => {
            let groups = tbl
                .get("groups")
                .ok_or_else(|| FormatError(format!("{ctx}: missing `groups`")))?
                .as_str_list(&format!("{ctx}.groups"))?;
            let group_label = match tbl.get("group_label") {
                Some(v) => v.as_str(&format!("{ctx}.group_label"))?.to_string(),
                None => String::new(),
            };
            Ok(ElementLabels::Grouped {
                groups,
                group_label,
            })
        }
        _ => Err(FormatError(format!(
            "{ctx}: unknown element_labels kind `{kind}`"
        ))),
    }
}

fn parse_config_spec(
    tbl: &BTreeMap<String, TomlVal>,
    ctx: &str,
) -> Result<ConfigSpec, FormatError> {
    let mut fields = Vec::new();
    let Some(arr_val) = tbl.get("fields") else {
        return Ok(ConfigSpec { fields });
    };
    let arr = arr_val.as_array(&format!("{ctx}.fields"))?;
    for (i, item) in arr.iter().enumerate() {
        let fctx = format!("{ctx}.fields[{i}]");
        let ft = item.as_table(&fctx)?;
        let name = ft
            .get("name")
            .ok_or_else(|| FormatError(format!("{fctx}: missing `name`")))?
            .as_str(&format!("{fctx}.name"))?
            .to_string();
        let code = ft
            .get("type")
            .ok_or_else(|| FormatError(format!("{fctx}: missing `type`")))?
            .as_str(&format!("{fctx}.type"))?;
        let ty = FieldType::parse(code)?;
        let count = match ft.get("count") {
            Some(c) => {
                let n = c.as_int(&format!("{fctx}.count"))?;
                if n <= 0 {
                    return Err(FormatError(format!(
                        "{fctx}.count must be positive, got {n}"
                    )));
                }
                Some(usize::try_from(n).map_err(|_| {
                    FormatError(format!("{fctx}.count out of range"))
                })?)
            }
            None => None,
        };
        fields.push(ConfigFieldSpec { name, ty, count });
    }
    Ok(ConfigSpec { fields })
}

// ---------------------------------------------------------------------------
// Zero-dependency TOML subset parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum TomlVal {
    Str(String),
    Int(i64),
    Bool(bool),
    Array(Vec<TomlVal>),
    Table(BTreeMap<String, TomlVal>),
}

impl TomlVal {
    fn as_str(&self, ctx: &str) -> Result<&str, FormatError> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err(FormatError(format!(
                "probes.toml: `{ctx}` must be a string"
            ))),
        }
    }

    fn as_int(&self, ctx: &str) -> Result<i64, FormatError> {
        match self {
            Self::Int(n) => Ok(*n),
            _ => Err(FormatError(format!(
                "probes.toml: `{ctx}` must be an integer"
            ))),
        }
    }

    fn as_bool(&self, ctx: &str) -> Result<bool, FormatError> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(FormatError(format!(
                "probes.toml: `{ctx}` must be a boolean"
            ))),
        }
    }

    fn as_array(&self, ctx: &str) -> Result<&[TomlVal], FormatError> {
        match self {
            Self::Array(a) => Ok(a),
            _ => Err(FormatError(format!(
                "probes.toml: `{ctx}` must be an array"
            ))),
        }
    }

    fn as_table(
        &self,
        ctx: &str,
    ) -> Result<&BTreeMap<String, TomlVal>, FormatError> {
        match self {
            Self::Table(t) => Ok(t),
            _ => Err(FormatError(format!(
                "probes.toml: `{ctx}` must be a table"
            ))),
        }
    }

    fn as_str_list(&self, ctx: &str) -> Result<Vec<String>, FormatError> {
        self.as_array(ctx)?
            .iter()
            .enumerate()
            .map(|(i, v)| Ok(v.as_str(&format!("{ctx}[{i}]"))?.to_string()))
            .collect()
    }
}

fn parse_toml_table(
    src: &str,
) -> Result<BTreeMap<String, TomlVal>, FormatError> {
    let mut p = TomlParser::new(src);
    let mut root = BTreeMap::new();
    let mut current_path: Vec<String> = Vec::new();

    loop {
        p.skip_ws_and_comments();
        if p.eof() {
            break;
        }
        if p.peek() == Some('[') {
            p.pos += 1;
            let is_array = p.peek() == Some('[');
            if is_array {
                p.pos += 1;
            }
            let path = p.parse_key_path()?;
            p.skip_hspace();
            if is_array {
                if !p.rest().starts_with("]]") {
                    return Err(p.err("expected `]]`"));
                }
                p.pos += 2;
                ensure_array_table(&mut root, &path)?;
            } else {
                if p.peek() != Some(']') {
                    return Err(p.err("expected `]`"));
                }
                p.pos += 1;
                ensure_table(&mut root, &path)?;
            }
            p.skip_hspace();
            p.skip_comment();
            if !p.eof() && !p.consume_newline() {
                return Err(
                    p.err("unexpected trailing token after table header")
                );
            }
            current_path = path;
        } else {
            let key = p.parse_key_path()?;
            p.skip_hspace();
            if p.peek() != Some('=') {
                return Err(p.err("expected `=` after key"));
            }
            p.pos += 1;
            p.skip_hspace();
            let val = p.parse_value()?;
            p.skip_hspace();
            p.skip_comment();
            if !p.eof() && !p.consume_newline() {
                return Err(p.err("unexpected trailing token after value"));
            }
            let target = resolve_table_mut(&mut root, &current_path)?;
            insert_dotted(target, &key, val)?;
        }
    }

    Ok(root)
}

fn ensure_table(
    root: &mut BTreeMap<String, TomlVal>,
    path: &[String],
) -> Result<(), FormatError> {
    let _ = resolve_table_mut(root, path)?;
    Ok(())
}

fn ensure_array_table(
    root: &mut BTreeMap<String, TomlVal>,
    path: &[String],
) -> Result<(), FormatError> {
    let (last, parents) = path
        .split_last()
        .ok_or_else(|| FormatError("empty table path".into()))?;
    let parent = resolve_table_mut(root, parents)?;
    let entry = parent
        .entry(last.clone())
        .or_insert_with(|| TomlVal::Array(Vec::new()));
    match entry {
        TomlVal::Array(arr) => {
            arr.push(TomlVal::Table(BTreeMap::new()));
            Ok(())
        }
        _ => Err(FormatError(format!(
            "probes.toml: `{last}` is not an array"
        ))),
    }
}

fn resolve_table_mut<'a>(
    mut cur: &'a mut BTreeMap<String, TomlVal>,
    path: &[String],
) -> Result<&'a mut BTreeMap<String, TomlVal>, FormatError> {
    for seg in path {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| TomlVal::Table(BTreeMap::new()));
        cur = match entry {
            TomlVal::Table(t) => t,
            TomlVal::Array(arr) => match arr.last_mut() {
                Some(TomlVal::Table(t)) => t,
                _ => {
                    return Err(FormatError(format!(
                        "probes.toml: `{seg}` array has no table"
                    )))
                }
            },
            _ => {
                return Err(FormatError(format!(
                    "probes.toml: `{seg}` is not a table"
                )))
            }
        };
    }
    Ok(cur)
}

fn insert_dotted(
    cur: &mut BTreeMap<String, TomlVal>,
    path: &[String],
    val: TomlVal,
) -> Result<(), FormatError> {
    let (last, parents) = path
        .split_last()
        .ok_or_else(|| FormatError("empty key".into()))?;
    let target = resolve_table_mut(cur, parents)?;
    if target.insert(last.clone(), val).is_some() {
        return Err(FormatError(format!(
            "probes.toml: duplicate key `{}`",
            path.join(".")
        )));
    }
    Ok(())
}

struct TomlParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> TomlParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn line_no(&self) -> usize {
        self.src[..self.pos].bytes().filter(|&b| b == b'\n').count() + 1
    }

    fn err(&self, msg: &str) -> FormatError {
        FormatError(format!("probes.toml line {}: {msg}", self.line_no()))
    }

    fn skip_hspace(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t')) {
            self.pos += 1;
        }
    }

    fn skip_comment(&mut self) {
        if self.peek() == Some('#') {
            while let Some(c) = self.peek() {
                if c == '\n' {
                    break;
                }
                self.pos += c.len_utf8();
            }
        }
    }

    fn consume_newline(&mut self) -> bool {
        if self.rest().starts_with("\r\n") {
            self.pos += 2;
            true
        } else if self.peek() == Some('\n') {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while matches!(self.peek(), Some(' ' | '\t' | '\r' | '\n')) {
                self.pos += 1;
            }
            if self.peek() == Some('#') {
                self.skip_comment();
            } else {
                break;
            }
        }
    }

    fn parse_key_path(&mut self) -> Result<Vec<String>, FormatError> {
        let mut path = Vec::new();
        loop {
            self.skip_hspace();
            path.push(self.parse_single_key()?);
            self.skip_hspace();
            if self.peek() == Some('.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(path)
    }

    fn parse_single_key(&mut self) -> Result<String, FormatError> {
        match self.peek() {
            Some('"') => self.parse_basic_string(),
            Some('\'') => self.parse_literal_string(),
            _ => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(self.err("expected key"));
                }
                Ok(self.src[start..self.pos].to_string())
            }
        }
    }

    fn parse_value(&mut self) -> Result<TomlVal, FormatError> {
        if self.rest().starts_with("\"\"\"") {
            return Ok(TomlVal::Str(self.parse_multiline_basic_string()?));
        }
        if self.rest().starts_with("'''") {
            return Ok(TomlVal::Str(self.parse_multiline_literal_string()?));
        }
        match self.peek() {
            Some('"') => Ok(TomlVal::Str(self.parse_basic_string()?)),
            Some('\'') => Ok(TomlVal::Str(self.parse_literal_string()?)),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_inline_table(),
            Some('t' | 'f') => self.parse_bool(),
            Some(c) if c == '+' || c == '-' || c.is_ascii_digit() => {
                self.parse_int()
            }
            _ => Err(self.err("unexpected token in value")),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String, FormatError> {
        self.pos += 1;
        let mut out = String::new();
        while let Some(c) = self.peek() {
            if c == '"' {
                self.pos += 1;
                return Ok(out);
            }
            if c == '\n' {
                return Err(self.err("unterminated string"));
            }
            if c == '\\' {
                self.pos += 1;
                out.push(self.parse_escape()?);
            } else {
                out.push(c);
                self.pos += c.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, FormatError> {
        self.pos += 3;
        let _ = self.consume_newline();
        let mut out = String::new();
        while !self.eof() {
            if self.rest().starts_with("\"\"\"") {
                self.pos += 3;
                while self.peek() == Some('"') {
                    out.push('"');
                    self.pos += 1;
                }
                return Ok(out);
            }
            let c =
                self.peek().ok_or_else(|| self.err("unterminated string"))?;
            if c == '\\' {
                self.pos += 1;
                if matches!(self.peek(), Some(' ' | '\t' | '\r' | '\n')) {
                    while matches!(self.peek(), Some(' ' | '\t' | '\r' | '\n'))
                    {
                        self.pos += 1;
                    }
                } else {
                    out.push(self.parse_escape()?);
                }
            } else {
                out.push(c);
                self.pos += c.len_utf8();
            }
        }
        Err(self.err("unterminated multiline string"))
    }

    fn parse_literal_string(&mut self) -> Result<String, FormatError> {
        self.pos += 1;
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c == '\'' {
                let s = self.src[start..self.pos].to_string();
                self.pos += 1;
                return Ok(s);
            }
            if c == '\n' {
                return Err(self.err("unterminated literal string"));
            }
            self.pos += c.len_utf8();
        }
        Err(self.err("unterminated literal string"))
    }

    fn parse_multiline_literal_string(
        &mut self,
    ) -> Result<String, FormatError> {
        self.pos += 3;
        let _ = self.consume_newline();
        let start = self.pos;
        while !self.eof() {
            if self.rest().starts_with("'''") {
                let mut end = self.pos;
                self.pos += 3;
                while self.peek() == Some('\'') {
                    end += 1;
                    self.pos += 1;
                }
                return Ok(self.src[start..end].to_string());
            }
            let c =
                self.peek().ok_or_else(|| self.err("unterminated string"))?;
            self.pos += c.len_utf8();
        }
        Err(self.err("unterminated multiline literal string"))
    }

    fn parse_escape(&mut self) -> Result<char, FormatError> {
        let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
        self.pos += esc.len_utf8();
        match esc {
            '"' => Ok('"'),
            '\\' => Ok('\\'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            _ => Err(self.err(&format!("unsupported escape `\\{esc}`"))),
        }
    }

    fn parse_array(&mut self) -> Result<TomlVal, FormatError> {
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(']') {
                self.pos += 1;
                return Ok(TomlVal::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            if self.peek() == Some(',') {
                self.pos += 1;
            } else if self.peek() != Some(']') {
                return Err(self.err("expected `,` or `]` in array"));
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<TomlVal, FormatError> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some('}') {
                self.pos += 1;
                return Ok(TomlVal::Table(map));
            }
            let key = self.parse_key_path()?;
            self.skip_hspace();
            if self.peek() != Some('=') {
                return Err(self.err("expected `=` in inline table"));
            }
            self.pos += 1;
            self.skip_hspace();
            let val = self.parse_value()?;
            insert_dotted(&mut map, &key, val)?;
            self.skip_ws_and_comments();
            if self.peek() == Some(',') {
                self.pos += 1;
            } else if self.peek() != Some('}') {
                return Err(self.err("expected `,` or `}` in inline table"));
            }
        }
    }

    fn parse_bool(&mut self) -> Result<TomlVal, FormatError> {
        if self.rest().starts_with("true") {
            self.pos += 4;
            Ok(TomlVal::Bool(true))
        } else if self.rest().starts_with("false") {
            self.pos += 5;
            Ok(TomlVal::Bool(false))
        } else {
            Err(self.err("expected boolean"))
        }
    }

    fn parse_int(&mut self) -> Result<TomlVal, FormatError> {
        let start = self.pos;
        if matches!(self.peek(), Some('+' | '-')) {
            self.pos += 1;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == '_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let cleaned = self.src[start..self.pos].replace('_', "");
        let n: i64 = cleaned.parse().map_err(|e| {
            self.err(&format!("invalid integer `{cleaned}`: {e}"))
        })?;
        Ok(TomlVal::Int(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_declarative_toml_manifest_with_custom_probes() {
        let doc = r#"
version = 1
marker = "SPYRES_REPLAY"
key_fields = ["site", "model", "k"]

[[probes]]
family = "KAP"
kind = "kernel"
rank = 1
key_fields = ["model", "k"]
schema = "model:i k:i logRho:r logT:r xa:sv out_kap:r out_ierr:i"

  [probes.element_labels.res]
  kind = "named"
  names = ["lnPgas", "lnE"]

  [probes.config]
  fields = [
    { name = "Zbase", type = "r" },
    { name = "kap_ctrl", type = "r", count = 2 },
  ]

[[probes]]
family = "KAP_ARGS"
kind = "compare_only"
fields = [
  { name = "site", type = "i", role = "key" },
  { name = "model", type = "i", role = "key" },
  { name = "k", type = "i", role = "key" },
  { name = "logRho", type = "r" },
  { name = "out_kap", type = "r", role = "output" },
]
"#;
        let m = ProbeManifest::from_toml_str(doc).unwrap();
        assert_eq!(m.version, 1);
        assert_eq!(m.default_key_fields, vec!["site", "model", "k"]);
        let kap = m.get("KAP").unwrap();
        assert_eq!(kap.kind, FamilyKind::Kernel);
        assert_eq!(kap.rank, 1);
        assert_eq!(kap.key_fields, vec!["model", "k"]);
        assert_eq!(kap.output_fields().count(), 2);
        assert_eq!(kap.element_name("out_res", 1), "out_res(lnE)");
        let cfg = kap.config.as_ref().unwrap();
        let expected = cfg.expected_names();
        assert!(expected.contains("Zbase"));
        assert!(expected.contains("kap_ctrl(1)"));
        assert!(expected.contains("kap_ctrl(2)"));

        let args = m.get("KAP_ARGS").unwrap();
        assert_eq!(args.kind, FamilyKind::CompareOnly);
        assert_eq!(args.rank, 0);
        assert_eq!(args.output_fields().next().unwrap().name, "out_kap");
    }

    #[test]
    fn grouped_element_labels_match_eos_convention() {
        let mut spec = FamilySpec::from_schema_str(
            "EOS",
            FamilyKind::Kernel,
            1,
            "site:i model:i solver_iter:i k:i out_d_dxa:v",
            DEFAULT_KEY_FIELDS.iter().map(ToString::to_string).collect(),
            None,
        )
        .unwrap();
        spec.element_labels.insert(
            "d_dxa".into(),
            ElementLabels::Grouped {
                groups: vec!["lnPgas".into(), "lnE".into()],
                group_label: "species".into(),
            },
        );
        assert_eq!(spec.element_name("d_dxa", 0), "d_dxa(lnPgas, species 1)");
        assert_eq!(
            spec.element_name("out d_dxa", 1),
            "out d_dxa(lnE, species 1)"
        );
        assert_eq!(
            spec.element_name("out_d_dxa", 2),
            "out_d_dxa(lnPgas, species 2)"
        );
    }

    #[test]
    fn config_spec_validates_presence_duplicates_and_types() {
        let cfg_spec = ConfigSpec {
            fields: vec![
                ConfigFieldSpec {
                    name: "flag".into(),
                    ty: FieldType::Logical,
                    count: None,
                },
                ConfigFieldSpec {
                    name: "ctrl".into(),
                    ty: FieldType::Real,
                    count: Some(2),
                },
            ],
        };
        let ok = cfg_spec
            .parse_tokens(
                "KAP",
                "flag=T ctrl(1)=3FF0000000000000 ctrl(2)=0000000000000000"
                    .split_whitespace(),
            )
            .unwrap();
        assert!(ok.logical("flag").unwrap());
        assert_eq!(ok.real("ctrl(1)").unwrap(), 1.0);

        let err = cfg_spec
            .parse_tokens(
                "KAP",
                "flag=X ctrl(1)=3FF0000000000000 ctrl(2)=0000000000000000"
                    .split_whitespace(),
            )
            .unwrap_err();
        assert!(err.0.contains("not T or F"));
    }
}
