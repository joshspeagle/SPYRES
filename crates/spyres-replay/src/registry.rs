// SPDX-License-Identifier: GPL-3.0-or-later
//! Pluggable replay registry mapping capture families to kernel handlers.
//!
//! [`ReplayRegistry::builtin`] registers the built-in MESA/SPYRES families
//! (`TDC`, `MLT`, `GETR`, `EOS`). Callers can extend or override a registry
//! with external [`ProbeManifest`] definitions loaded from `probes.toml` and
//! register custom stateful, stateless, or declarative kernel handlers.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;

use crate::compare::CallDiff;
use crate::record::{CaptureReader, FormatError, Record, Value};
use crate::spec::{
    ConfigMap, ConfigSpec, FamilyKind, FamilySpec, ProbeManifest,
    DEFAULT_KEY_FIELDS,
};
use crate::turb::Replayed;
use crate::ReplaySummary;

/// Kernel execution and configuration hook for one captured record family.
pub trait KernelHandler {
    /// Applies a parsed `CONFIG <FAMILY>` line whenever one is introduced or
    /// refreshed in the capture stream.
    ///
    /// # Errors
    /// Returns [`FormatError`] when a configuration control is invalid or not
    /// replayable.
    fn configure(&mut self, cfg: &ConfigMap) -> Result<(), FormatError> {
        let _ = cfg;
        Ok(())
    }

    /// Replays one record of this family and compares outputs against MESA.
    ///
    /// # Errors
    /// Returns [`FormatError`] when a required field is missing, mistyped, or
    /// a precondition fails.
    fn replay(
        &mut self,
        rec: &Record,
        spec: &FamilySpec,
    ) -> Result<Replayed, FormatError>;
}

struct StatelessFn<F>(F);

impl<F> KernelHandler for StatelessFn<F>
where
    F: FnMut(&Record) -> Result<Replayed, FormatError>,
{
    fn replay(
        &mut self,
        rec: &Record,
        _spec: &FamilySpec,
    ) -> Result<Replayed, FormatError> {
        (self.0)(rec)
    }
}

struct DeclarativeFn<F>(F);

impl<F> KernelHandler for DeclarativeFn<F>
where
    F: FnMut(&Record) -> Result<BTreeMap<String, Value>, FormatError>,
{
    fn replay(
        &mut self,
        rec: &Record,
        spec: &FamilySpec,
    ) -> Result<Replayed, FormatError> {
        let outputs = (self.0)(rec)?;
        Ok(Replayed::Compared(compare_outputs(spec, rec, &outputs)?))
    }
}

/// Compares a kernel's computed output map against a captured [`Record`] using
/// the declarative output fields and [`ElementLabels`](crate::spec::ElementLabels)
/// in `spec`.
///
/// Output keys in `outputs` match `field.name` in `spec.output_fields()`, while
/// reported diff labels strip a leading `"out_"` prefix (matching built-in
/// families such as `TDC`, `MLT`, and `EOS`).
///
/// # Errors
/// Returns [`FormatError`] if any declared output field is absent from `rec` or
/// `outputs`.
pub fn compare_outputs(
    spec: &FamilySpec,
    rec: &Record,
    outputs: &BTreeMap<String, Value>,
) -> Result<CallDiff, FormatError> {
    let mut diff = CallDiff::default();
    let label_fn = |field: &str, i: usize| spec.element_name(field, i);
    for field in spec.output_fields() {
        let mesa_val = rec.value(&field.name).ok_or_else(|| {
            FormatError(format!(
                "line {}: {} record lacks output field `{}`",
                rec.line, spec.family, field.name
            ))
        })?;
        let spyres_val = outputs.get(&field.name).ok_or_else(|| {
            FormatError(format!(
                "line {}: {} handler omitted output `{}`",
                rec.line, spec.family, field.name
            ))
        })?;
        let display = field.name.strip_prefix("out_").unwrap_or(&field.name);
        diff.value(display, mesa_val, spyres_val, &label_fn);
    }
    Ok(diff)
}

/// Validation statistics for one family in a capture audit
/// ([`ReplayRegistry::check`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CheckFamilyStats {
    /// Classification in the active manifest, if declared.
    pub kind: Option<FamilyKind>,
    /// True when a Rust [`KernelHandler`] is registered for this family.
    pub has_handler: bool,
    /// True when a `SCHEMA <FAMILY>` line was seen in the capture.
    pub schema_present: bool,
    /// Number of `CONFIG <FAMILY>` transitions validated.
    pub config_count: usize,
    /// Number of data records validated.
    pub records: usize,
}

/// Result of checking a capture file's syntax, schemas, and `CONFIG` blocks
/// against a [`ReplayRegistry`] without invoking numerical kernels.
#[derive(Debug, Default)]
pub struct CheckSummary {
    /// Provenance header lines of the capture.
    pub header: Vec<String>,
    /// Per-family validation counts.
    pub families: BTreeMap<String, CheckFamilyStats>,
    /// Structural, schema, or configuration validation errors.
    pub issues: Vec<String>,
}

impl CheckSummary {
    /// True when zero validation issues were found.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }
}

/// Registry pairing a declarative [`ProbeManifest`] with executable kernel
/// handlers.
pub struct ReplayRegistry {
    manifest: ProbeManifest,
    handlers: BTreeMap<String, Box<dyn KernelHandler>>,
}

impl Default for ReplayRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplayRegistry {
    /// Empty registry with no probe specs or handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            manifest: ProbeManifest::new(),
            handlers: BTreeMap::new(),
        }
    }

    /// Registry populated with built-in MESA/SPYRES families
    /// (`TDC`, `MLT`, `GETR`, `EOS`, `KAP`, `KAP_EC`).
    #[must_use]
    pub fn builtin() -> Self {
        let mut reg = Self {
            manifest: ProbeManifest::builtin(),
            handlers: BTreeMap::new(),
        };
        crate::turb::register_builtin(&mut reg);
        crate::eos::register_builtin(&mut reg);
        crate::kap::register_builtin(&mut reg);
        reg
    }

    /// Active probe manifest.
    #[must_use]
    pub const fn manifest(&self) -> &ProbeManifest {
        &self.manifest
    }

    /// Merges every family specification from `manifest`, preserving any
    /// already-registered Rust handlers whose family names match.
    pub fn register_manifest(&mut self, manifest: ProbeManifest) {
        self.manifest.version = manifest.version;
        self.manifest.marker = manifest.marker;
        self.manifest.default_key_fields = manifest.default_key_fields;
        for (name, spec) in manifest.families {
            if spec.kind == FamilyKind::CompareOnly {
                self.handlers.remove(&name);
            }
            self.manifest.families.insert(name, spec);
        }
    }

    /// Registers or replaces a single [`FamilySpec`] in the manifest.
    pub fn register_spec(&mut self, spec: FamilySpec) {
        if spec.kind == FamilyKind::CompareOnly {
            self.handlers.remove(&spec.family);
        }
        self.manifest.insert(spec);
    }

    /// Registers a stateful [`KernelHandler`] for `family`.
    pub fn register_kernel(
        &mut self,
        family: impl Into<String>,
        handler: Box<dyn KernelHandler>,
    ) {
        self.handlers.insert(family.into(), handler);
    }

    /// Registers a stateless closure kernel along with its [`FamilySpec`].
    pub fn register_stateless_kernel<F>(&mut self, mut spec: FamilySpec, f: F)
    where
        F: FnMut(&Record) -> Result<Replayed, FormatError> + 'static,
    {
        spec.kind = FamilyKind::Kernel;
        let fam = spec.family.clone();
        self.manifest.insert(spec);
        self.handlers.insert(fam, Box::new(StatelessFn(f)));
    }

    /// Registers a purely declarative kernel that computes named output
    /// [`Value`] entries and delegates field-by-field comparison and element
    /// labelling to `spec`.
    pub fn register_declarative_kernel<F>(&mut self, mut spec: FamilySpec, f: F)
    where
        F: FnMut(&Record) -> Result<BTreeMap<String, Value>, FormatError>
            + 'static,
    {
        spec.kind = FamilyKind::Kernel;
        let fam = spec.family.clone();
        self.manifest.insert(spec);
        self.handlers.insert(fam, Box::new(DeclarativeFn(f)));
    }

    /// Marks `spec` as [`FamilyKind::CompareOnly`] and removes any handler.
    pub fn register_compare_only(&mut self, mut spec: FamilySpec) {
        spec.kind = FamilyKind::CompareOnly;
        self.handlers.remove(&spec.family);
        self.manifest.insert(spec);
    }

    /// True when `family` has a registered Rust [`KernelHandler`].
    #[must_use]
    pub fn has_handler(&self, family: &str) -> bool {
        self.handlers.contains_key(family)
    }

    /// Replays every record of a capture stream using the active manifest and
    /// registered handlers.
    ///
    /// Records whose family is declared [`FamilyKind::CompareOnly`] are tallied
    /// under `argument_records` / `argument_families`. Records whose family is
    /// declared [`FamilyKind::Kernel`] without a registered handler validate
    /// schema/config and increment `unimplemented_families`. Records of
    /// completely undeclared families are rejected with `no replay for record
    /// family ...`.
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed capture syntax, schema mismatch,
    /// invalid/missing `CONFIG`, handler failure, or an undeclared family.
    pub fn replay<R: BufRead>(
        &mut self,
        reader: R,
    ) -> Result<ReplaySummary, FormatError> {
        let mut cap = CaptureReader::new(reader);
        let mut summary = ReplaySummary::default();
        let mut checked: BTreeSet<String> = BTreeSet::new();
        let mut config_seq: BTreeMap<String, usize> = BTreeMap::new();
        let mut fallback_specs: BTreeMap<String, FamilySpec> = BTreeMap::new();

        while let Some(rec) = cap.next_record()? {
            let spec_opt = self.manifest.get(&rec.family).cloned();
            let has_handler = self.handlers.contains_key(&rec.family);
            if spec_opt.is_none() && !has_handler {
                return Err(FormatError(format!(
                    "line {}: no replay for record family `{}`",
                    rec.line, rec.family
                )));
            }

            if !checked.contains(&rec.family) {
                if let (Some(cap_schema), Some(ref spec)) =
                    (cap.schema(&rec.family), &spec_opt)
                {
                    if let Some(ref expected) = spec.schema {
                        cap_schema
                            .check(&rec.family, &expected.format_fields())?;
                    }
                }
                checked.insert(rec.family.clone());
            }

            let kind = spec_opt.as_ref().map_or(FamilyKind::Kernel, |s| s.kind);
            if kind == FamilyKind::CompareOnly {
                summary.argument_records += 1;
                *summary
                    .argument_families
                    .entry(rec.family.clone())
                    .or_default() += 1;
                continue;
            }

            // Validate required CONFIG lines for declared Kernel families even
            // when no Rust handler is registered yet.
            let cfg_spec = spec_opt.as_ref().and_then(|s| s.config.as_ref());
            let mut updated_cfg: Option<ConfigMap> = None;
            if let Some(cs) = cfg_spec {
                let (seq, line) = cap.config(&rec.family).ok_or_else(|| {
                    FormatError(format!(
                        "line {}: {} record before any CONFIG {} line",
                        rec.line, rec.family, rec.family
                    ))
                })?;
                if config_seq.get(&rec.family).copied() != Some(seq) {
                    let parsed =
                        cs.parse_tokens(&rec.family, line.split_whitespace())?;
                    config_seq.insert(rec.family.clone(), seq);
                    updated_cfg = Some(parsed);
                }
            } else if let Some((seq, line)) = cap.config(&rec.family) {
                if config_seq.get(&rec.family).copied() != Some(seq) {
                    let parsed = ConfigSpec::default()
                        .parse_tokens(&rec.family, line.split_whitespace())?;
                    config_seq.insert(rec.family.clone(), seq);
                    updated_cfg = Some(parsed);
                }
            }

            let Some(handler) = self.handlers.get_mut(&rec.family) else {
                *summary
                    .unimplemented_families
                    .entry(rec.family.clone())
                    .or_default() += 1;
                continue;
            };

            if let Some(ref cfg) = updated_cfg {
                handler.configure(cfg)?;
            }

            let spec_ref = match spec_opt {
                Some(ref s) => s,
                None => fallback_specs
                    .entry(rec.family.clone())
                    .or_insert_with(|| fallback_spec(&rec.family)),
            };
            let outcome = handler.replay(&rec, spec_ref)?;
            let key_refs = spec_ref.key_field_refs();
            let fam = summary.families.entry(rec.family.clone()).or_default();
            match outcome {
                Replayed::Compared(diff) => fam.add_for(&rec, diff, &key_refs),
                Replayed::NotReplayed(why) => {
                    fam.not_replayed
                        .push(format!("{}: {why}", rec.context_for(&key_refs)));
                }
            }
        }
        summary.header = cap.header;
        Ok(summary)
    }

    /// Audits a capture file's syntax, `SCHEMA` declarations, `CONFIG` lines,
    /// and record fields against the manifest without executing kernels.
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed record syntax or I/O errors.
    pub fn check<R: BufRead>(
        &self,
        reader: R,
    ) -> Result<CheckSummary, FormatError> {
        let mut cap = CaptureReader::new(reader);
        let mut summary = CheckSummary::default();
        let mut config_seq: BTreeMap<String, usize> = BTreeMap::new();
        let mut seen_schemas: BTreeSet<String> = BTreeSet::new();

        while let Some(rec) = cap.next_record()? {
            let fam = rec.family.clone();
            let spec_opt = self.manifest.get(&fam);
            let entry =
                summary.families.entry(fam.clone()).or_insert_with(|| {
                    CheckFamilyStats {
                        kind: spec_opt.map(|s| s.kind),
                        has_handler: self.handlers.contains_key(&fam),
                        schema_present: false,
                        config_count: 0,
                        records: 0,
                    }
                });
            entry.records += 1;

            if seen_schemas.insert(fam.clone()) {
                self.check_schema_for(&fam, &cap, &mut summary);
            }
            if let Some(spec) = spec_opt {
                if let Some(ref cfg_spec) = spec.config {
                    match cap.config(&fam) {
                        None => summary.issues.push(format!(
                            "line {}: {fam} record before any CONFIG {fam} line",
                            rec.line
                        )),
                        Some((seq, line))
                            if config_seq.get(&fam).copied() != Some(seq) =>
                        {
                            config_seq.insert(fam.clone(), seq);
                            if let Some(s) = summary.families.get_mut(&fam) {
                                s.config_count += 1;
                            }
                            if let Err(e) =
                                cfg_spec.parse_tokens(&fam, line.split_whitespace())
                            {
                                summary.issues.push(e.0);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Check any schemas/configs declared in captures with zero data records.
        let extra_schemas: Vec<String> = cap
            .schema_families()
            .filter(|f| !seen_schemas.contains(*f))
            .map(ToString::to_string)
            .collect();
        for fam in extra_schemas {
            let spec_opt = self.manifest.get(&fam);
            summary.families.entry(fam.clone()).or_insert_with(|| {
                CheckFamilyStats {
                    kind: spec_opt.map(|s| s.kind),
                    has_handler: self.handlers.contains_key(&fam),
                    schema_present: false,
                    config_count: 0,
                    records: 0,
                }
            });
            self.check_schema_for(&fam, &cap, &mut summary);
        }
        let extra_cfgs: Vec<String> =
            cap.config_families().map(ToString::to_string).collect();
        for fam in extra_cfgs {
            if let Some((seq, line)) = cap.config(&fam) {
                if config_seq.get(&fam).copied() != Some(seq) {
                    if let Some(spec) = self.manifest.get(&fam) {
                        if let Some(ref cfg_spec) = spec.config {
                            if let Some(s) = summary.families.get_mut(&fam) {
                                s.config_count += 1;
                            }
                            if let Err(e) = cfg_spec
                                .parse_tokens(&fam, line.split_whitespace())
                            {
                                summary.issues.push(e.0);
                            }
                        }
                    }
                }
            }
        }

        summary.header = cap.header;
        Ok(summary)
    }

    fn check_schema_for<R: BufRead>(
        &self,
        fam: &str,
        cap: &CaptureReader<R>,
        summary: &mut CheckSummary,
    ) {
        let Some(cap_schema) = cap.schema(fam) else {
            return;
        };
        if let Some(s) = summary.families.get_mut(fam) {
            s.schema_present = true;
        }
        let Some(spec) = self.manifest.get(fam) else {
            if !self.handlers.contains_key(fam) {
                summary
                    .issues
                    .push(format!("unknown record family `{fam}` in SCHEMA"));
            }
            return;
        };
        if let Some(ref expected) = spec.schema {
            if let Err(e) = cap_schema.check(fam, &expected.format_fields()) {
                summary.issues.push(e.0);
            }
        }
        for key in &spec.key_fields {
            if !cap_schema.fields.iter().any(|(n, _)| n == key) {
                summary.issues.push(format!(
                    "{fam} schema lacks declared key_field `{key}`"
                ));
            }
        }
    }
}

fn fallback_spec(family: &str) -> FamilySpec {
    FamilySpec {
        family: family.to_string(),
        kind: FamilyKind::Kernel,
        rank: 1,
        key_fields: DEFAULT_KEY_FIELDS
            .iter()
            .map(ToString::to_string)
            .collect(),
        fields: Vec::new(),
        schema: None,
        element_labels: BTreeMap::new(),
        config: None,
    }
}
