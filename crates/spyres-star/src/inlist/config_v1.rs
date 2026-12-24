// SPDX-License-Identifier: GPL-3.0-or-later
//! Strict `spyres-config/1` TOML parser, validator, and optional
//! `spyres-provenance/1` sidecar loader (`docs/design/config-schema-v1.md`,
//! `#1827`).
//!
//! Kept self-contained in `spyres-star::inlist::config_v1` prior to the
//! `V2-S5c` rebase so `crates/spyres-schema/src/lib.rs` stays untouched; the
//! module depends only on `std`, `toml_edit`, `spyres_schema`, and
//! `spyres_utils` for a mechanical move into `spyres-schema` if desired later.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_schema::provenance::{
    ProvenanceValue, SourceLocation, WriteEvent, WriteKind,
};
use spyres_schema::{
    is_include_key, upstream_section_keys, ControlValue, NamelistAssignment,
};
use spyres_utils::sha256::{compute_sha256_file, is_valid_sha256_hex};
use toml_edit::{DocumentMut, Item, Table, Value};

/// Exact schema tag accepted for `spyres-config/1` documents.
pub const CONFIG_SCHEMA_TAG: &str = "spyres-config/1";
/// Exact schema tag accepted for companion provenance sidecars.
pub const PROVENANCE_SCHEMA_TAG: &str = "spyres-provenance/1";
/// Exact pinned MESA release tag accepted in `v0.2.0`.
pub const MESA_RELEASE_TAG: &str = "26.4.1";

const STAR_NAMELIST_SECTIONS: &[&str] =
    &["star_job", "eos", "kap", "colors", "controls", "pgstar"];
const BINARY_NAMELIST_SECTIONS: &[&str] =
    &["binary_job", "binary_controls", "pgbinary"];
const ASTERO_NAMELIST_SECTIONS: &[&str] =
    &["astero_search_controls", "astero_pgstar_controls"];

/// Options controlling `spyres-config/1` loading and validation.
#[derive(Debug, Clone)]
pub struct ConfigLoadOptions {
    /// Base directory for resolving relative `[inputs]` paths. Defaults to
    /// the parent directory of the config file when `None`.
    pub inputs_base_dir: Option<PathBuf>,
    /// Whether `[inputs]` files must exist and match `[inputs.sha256]`.
    pub verify_input_files: bool,
    /// When `true`, allow known upstream MESA controls that SPYRES has not
    /// yet implemented (mirroring `InlistLoadOptions`).
    pub allow_unsupported_controls: bool,
    /// Optional explicit resolution-factor override captured by the runner.
    pub resolution_factor: Option<f64>,
    /// Audit-only bypass for inspecting resolved control structs of configs
    /// marked `extras.status = "unported_fortran_stub"`. Never set for
    /// simulation execution.
    #[doc(hidden)]
    pub audit_allow_unported_extras: bool,
}

impl Default for ConfigLoadOptions {
    fn default() -> Self {
        Self {
            inputs_base_dir: None,
            verify_input_files: true,
            allow_unsupported_controls: false,
            resolution_factor: None,
            audit_allow_unported_extras: false,
        }
    }
}

/// Structured error returned when parsing or validating `spyres-config/1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigV1Error {
    /// File I/O failure.
    Io(String),
    /// TOML syntax or schema contract violation.
    Validation(String),
    /// Refusal caused by `extras.status = "unported_fortran_stub"`.
    UnportedFortranExtras {
        /// Original Fortran source path recorded in `[extras]`.
        fortran_source: String,
        /// Hook names flagged by `spyres convert`.
        detected_hooks: Vec<String>,
        /// Suggested skeleton stub path if emitted.
        stub_path: String,
    },
}

impl std::fmt::Display for ConfigV1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(msg) | Self::Validation(msg) => f.write_str(msg),
            Self::UnportedFortranExtras {
                fortran_source,
                detected_hooks,
                stub_path,
            } => write!(
                f,
                "refusing to run config with unmigrated Fortran extras \
                 (fortran_source='{fortran_source}', \
                  detected_hooks=[{}], stub_path='{stub_path}'); \
                 implement the stub and remove extras.status (or set \
                 status='active') before running",
                detected_hooks.join(", ")
            ),
        }
    }
}

impl std::error::Error for ConfigV1Error {}

/// Pinned `[run]` execution metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunConfigV1 {
    /// Suite selector (`"star"`, `"binary"`, `"astero"`, `"rsp"`).
    pub suite: String,
    /// Physics pin (`"mesa-26.4.1"` in `v0.2.0`).
    pub physics: String,
    /// Arithmetic mode (`"strict"` or `"fast"`).
    pub arithmetic: String,
    /// Execution backend (`"rust"` in `v0.2.0`).
    pub backend: String,
    /// Optional worker thread cap (`>= 1`).
    pub threads: Option<usize>,
    /// Optional explicit RNG seed.
    pub seed: Option<u64>,
}

/// `[inputs]` initial-state and external-file declarations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputsConfigV1 {
    /// Mutually exclusive starting-state enum (`"zams"`, `"pre_ms"`, etc.).
    pub initial_state: Option<String>,
    /// Path for `initial_state = "model_file"`.
    pub load_model: Option<String>,
    /// Path for `initial_state = "photo_file"`.
    pub load_photo: Option<String>,
    /// Explicit restart photo path.
    pub restart_photo: Option<String>,
    /// Binary restart photo path.
    pub binary_photo: Option<String>,
    /// Uniform initial abundance file (`file_for_uniform_xa`).
    pub uniform_xa_file: Option<String>,
    /// Custom ZAMS table path (`zams_filename`).
    pub zams_file: Option<String>,
    /// Custom nuclear network file path.
    pub net_file: Option<String>,
    /// Custom `history_columns.list` path.
    pub history_columns_file: Option<String>,
    /// Custom `profile_columns.list` path.
    pub profile_columns_file: Option<String>,
    /// Custom `binary_history_columns.list` path.
    pub binary_history_columns_file: Option<String>,
    /// Optional expected SHA-256 digests keyed by `[inputs]` field name.
    pub sha256: BTreeMap<String, String>,
}

/// `[extras]` hook binding metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtrasConfigV1 {
    /// `"none"`, `"rust"`, or `"python"`.
    pub language: Option<String>,
    /// Optional handler identifier.
    pub handler: Option<String>,
    /// Optional status (`"active"` or `"unported_fortran_stub"`).
    pub status: Option<String>,
    /// Declared hook names.
    pub hooks: Vec<String>,
    /// Original Fortran extras source path (for stub refusals).
    pub fortran_source: Option<String>,
    /// SHA-256 of the original Fortran extras file.
    pub fortran_sha256: Option<String>,
    /// Detected custom hook names (for stub refusals).
    pub detected_hooks: Vec<String>,
    /// Skeleton stub path (for stub refusals).
    pub stub_path: Option<String>,
}

/// `[policy]` conflict-reporting and acknowledgement settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyConfigV1 {
    /// `"warn"` (default) or `"strict"`.
    pub mode: String,
    /// Suppress stderr warning banner only.
    pub quiet_warnings: bool,
    /// Print `CFG-RTW-003` internal writes to terminal.
    pub verbose_notes: bool,
    /// Fail strict mode on `CFG-RTW-003` notes.
    pub strict_notes: bool,
    /// Include unchanged `.defaults` keys in `run_record.json`.
    pub provenance_include_defaults: bool,
    /// Scoped warning acknowledgements (`<rule>` or `<rule>:<subject>`).
    pub acknowledge: Vec<String>,
}

impl Default for PolicyConfigV1 {
    fn default() -> Self {
        Self {
            mode: String::from("warn"),
            quiet_warnings: false,
            verbose_notes: false,
            strict_notes: false,
            provenance_include_defaults: false,
            acknowledge: Vec::new(),
        }
    }
}

/// Parsed assignment inside one namelist table of a `spyres-config/1` file.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigAssignment {
    /// Lowercase base control key (without subscript).
    pub name: String,
    /// Canonical subscript string (`None` for scalars, `Some("1")`,
    /// `Some("0,1")`, `Some(":")`, `Some("0:3")`, etc.).
    pub subscript: Option<String>,
    /// Exact typed TOML value converted to [`ControlValue`].
    pub value: ControlValue,
    /// Origin table label (for example, `"controls"`, `"stages[0].controls"`).
    pub origin_table: String,
    /// Whether this entry came from a top-level baseline inherited by a stage.
    pub inherited_default: bool,
}

/// Parsed and canonically ordered namelist section table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConfigSectionTable {
    /// Lowercase namelist group name.
    pub section: String,
    /// Assignments ordered: broadcast `(:)` first, non-overlapping explicit
    /// slices `lo:hi` second, explicit point indices and scalars last.
    pub assignments: Vec<ConfigAssignment>,
}

/// One star component table group (`[binary.star<k>.*]` or
/// `[multi_stars.star<k>.*]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StarComponentConfigV1 {
    /// Component key (`"star1"`, `"star2"`, etc.).
    pub name: String,
    /// Optional component-scoped `[...inputs]` table.
    pub inputs: Option<InputsConfigV1>,
    /// Per-namelist parsed tables (`star_job`, `eos`, `kap`, `colors`,
    /// `controls`, optional `pgstar`).
    pub sections: BTreeMap<String, ConfigSectionTable>,
}

/// `[multi_stars.*]` configuration block (Q5).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultiStarsConfigV1 {
    /// Parsed `[multi_stars.multi_stars_job]` assignments.
    pub multi_stars_job: ConfigSectionTable,
    /// Per-star component groups ordered by key (`star1`, `star2`, ...).
    pub stars: Vec<StarComponentConfigV1>,
}

/// One pre-stage file copy entry (`cp <src> <dst>`) executed before a stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePreCopyV1 {
    /// Source path relative to the staged case directory.
    pub src: String,
    /// Destination path relative to the staged case directory.
    pub dst: String,
}

/// One `[[stages]]` entry with resolved stage-local overrides.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageConfigV1 {
    /// Stage name (for example, `"stage_1"`).
    pub name: String,
    /// Whether the stage mirrors `MESA_SKIP_OPTIONAL=t`.
    pub optional: bool,
    /// Fallback model when an optional stage is skipped.
    pub fallback_model: Option<String>,
    /// Pre-stage file copies executed before running this stage.
    pub pre_copy: Vec<StagePreCopyV1>,
    /// Handoff mode (`"fresh"`, `"saved_model"`, `"saved_photo"`).
    pub handoff: String,
    /// Input model path for `"saved_model"` handoffs.
    pub input_model: Option<String>,
    /// Output model path produced by this stage.
    pub output_model: Option<String>,
    /// Input photo path for `"saved_photo"` handoffs.
    pub input_photo: Option<String>,
    /// Output photo path produced by this stage.
    pub output_photo: Option<String>,
    /// Logs directory name for this stage.
    pub logs_dir: Option<String>,
    /// Required termination code string override.
    pub required_termination_code: Option<String>,
    /// Optional stage-local `[stages.inputs]` table.
    pub inputs: Option<InputsConfigV1>,
    /// Optional stage-local `[stages.extras]` table.
    pub extras: Option<ExtrasConfigV1>,
    /// Stage-local namelist tables (merged over top-level baseline at intake).
    pub sections: BTreeMap<String, ConfigSectionTable>,
}

/// Origin record loaded from a companion `<config>.provenance.toml` sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarOrigin {
    /// Winning source file recorded by `spyres convert`.
    pub file: String,
    /// Winning 1-based line number recorded by `spyres convert`.
    pub line: Option<usize>,
    /// Include chain traversed to reach `file`.
    pub include_chain: Vec<String>,
    /// Original `WriteKind` string (`"InlistAssignment"`, etc.).
    pub kind: WriteKind,
}

/// Parsed companion `<config>.provenance.toml` sidecar.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProvenanceSidecarV1 {
    /// Path of the sidecar file on disk.
    pub path: PathBuf,
    /// Recorded `config_sha256` from the sidecar header.
    pub config_sha256: String,
    /// Lookup map keyed by `(stage, namelist, lowercase_key)`.
    pub entries: BTreeMap<(String, String, String), SidecarOrigin>,
}

/// Parsed and validated `spyres-config/1` document.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigV1 {
    /// Path of the loaded TOML file.
    pub path: PathBuf,
    /// Base directory for relative `[inputs]` paths.
    pub inputs_base_dir: PathBuf,
    /// Lowercase SHA-256 hex digest of the config file bytes.
    pub config_sha256: String,
    /// Pinned `[run]` metadata.
    pub run: RunConfigV1,
    /// Optional top-level `[inputs]`.
    pub inputs: InputsConfigV1,
    /// Optional top-level `[extras]`.
    pub extras: ExtrasConfigV1,
    /// Policy settings (defaults applied when `[policy]` is absent).
    pub policy: PolicyConfigV1,
    /// Top-level namelist baseline tables.
    pub sections: BTreeMap<String, ConfigSectionTable>,
    /// Ordered `[[stages]]` list (empty for single-implicit-stage configs).
    pub stages: Vec<StageConfigV1>,
    /// Optional `[binary.star1.*]` / `[binary.star2.*]` component tables.
    pub binary_stars: Vec<StarComponentConfigV1>,
    /// Optional `[multi_stars.*]` configuration block.
    pub multi_stars: Option<MultiStarsConfigV1>,
    /// Optional companion `<config>.provenance.toml` sidecar.
    pub sidecar: Option<ProvenanceSidecarV1>,
}

impl ConfigV1 {
    /// Loads, parses, and validates a `spyres-config/1` TOML file.
    ///
    /// # Errors
    /// Returns [`ConfigV1Error`] on I/O, TOML syntax, schema, subscript,
    /// input-digest, or `unported_fortran_stub` violations.
    pub fn load(
        path: &Path,
        options: &ConfigLoadOptions,
    ) -> Result<Self, ConfigV1Error> {
        let text = fs::read_to_string(path).map_err(|e| {
            ConfigV1Error::Io(format!(
                "failed to read config '{}': {e}",
                path.display()
            ))
        })?;
        let config_sha256 = compute_sha256_file(path).map_err(|e| {
            ConfigV1Error::Io(format!(
                "failed to hash config '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = options.inputs_base_dir.clone().unwrap_or_else(|| {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        });
        let mut cfg = parse_config_v1_str(
            &text,
            path,
            &base_dir,
            &config_sha256,
            options,
        )?;
        let sidecar_path = default_sidecar_path(path);
        if sidecar_path.is_file() {
            let sidecar = load_sidecar(&sidecar_path)?;
            if sidecar.config_sha256 != cfg.config_sha256
                && cfg.policy.mode == "strict"
            {
                return Err(ConfigV1Error::Validation(format!(
                    "provenance sidecar '{}' config_sha256 '{}' does not match \
                     config digest '{}'",
                    sidecar_path.display(),
                    sidecar.config_sha256,
                    cfg.config_sha256
                )));
            }
            cfg.sidecar = Some(sidecar);
        }
        Ok(cfg)
    }

    /// Resolves the effective namelist table for `section` in `stage_idx`,
    /// inheriting top-level baseline entries without bleed-through across
    /// stages.
    #[must_use]
    pub fn resolved_stage_section(
        &self,
        stage_idx: Option<usize>,
        section: &str,
    ) -> Option<ConfigSectionTable> {
        let base = self.sections.get(section);
        let over =
            stage_idx.and_then(|i| self.stages.get(i)?.sections.get(section));
        merge_section_tables(section, base, over)
    }

    /// Builds a [`WriteEvent`]-ready origin lookup from the sidecar or config
    /// file path.
    #[must_use]
    pub fn resolve_origin(
        &self,
        stage_name: &str,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        inherited_default: bool,
        origin_table: &str,
    ) -> (WriteKind, SourceLocation) {
        if let Some(sidecar) = &self.sidecar {
            let k_low = key.to_ascii_lowercase();
            let nl_low = namelist.to_ascii_lowercase();
            let qual = subscript
                .map_or_else(|| k_low.clone(), |sub| format!("{k_low}({sub})"));
            let found = sidecar
                .entries
                .get(&(stage_name.to_owned(), nl_low.clone(), qual.clone()))
                .or_else(|| {
                    sidecar.entries.get(&(
                        stage_name.to_owned(),
                        nl_low.clone(),
                        k_low.clone(),
                    ))
                })
                .or_else(|| {
                    sidecar.entries.get(&(String::new(), nl_low.clone(), qual))
                })
                .or_else(|| {
                    sidecar.entries.get(&(String::new(), nl_low.clone(), k_low))
                });
            if let Some(origin) = found {
                return (
                    origin.kind,
                    SourceLocation {
                        file: origin.file.clone(),
                        line: origin.line,
                        namelist: nl_low,
                        include_chain: origin.include_chain.clone(),
                    },
                );
            }
        }
        let kind = if inherited_default {
            WriteKind::StageDefault
        } else {
            WriteKind::InlistAssignment
        };
        let label = format!("{}:{origin_table}", self.path.display());
        (kind, SourceLocation::new(label, None, namelist))
    }

    /// Returns `true` when the provenance sidecar explicitly recorded an
    /// assignment for `(stage_name, namelist, key)`.
    #[must_use]
    pub fn sidecar_has_entry(
        &self,
        stage_name: &str,
        namelist: &str,
        key: &str,
    ) -> bool {
        let Some(sidecar) = &self.sidecar else {
            return false;
        };
        let k_low = key.to_ascii_lowercase();
        let nl_low = namelist.to_ascii_lowercase();
        sidecar.entries.contains_key(&(
            stage_name.to_owned(),
            nl_low.clone(),
            k_low.clone(),
        )) || sidecar
            .entries
            .contains_key(&(String::new(), nl_low, k_low))
    }

    /// Converts a [`ConfigAssignment`] into a [`NamelistAssignment`].
    #[must_use]
    pub fn to_namelist_assignment(a: &ConfigAssignment) -> NamelistAssignment {
        NamelistAssignment {
            name: a.name.clone(),
            subscript: a.subscript.clone(),
            value: a.value.clone(),
            line_number: 0,
        }
    }

    /// Builds a [`ProvenanceValue`] preserving exact IEEE-754 bits.
    #[must_use]
    pub fn control_to_provenance_value(v: &ControlValue) -> ProvenanceValue {
        ProvenanceValue::from(v)
    }

    /// Helper to attach an explicit synthetic [`WriteEvent`] check in tests.
    #[must_use]
    pub fn sidecar_entry_count(&self) -> usize {
        self.sidecar.as_ref().map_or(0, |s| s.entries.len())
    }
}

/// Returns `<stem>.provenance.toml` next to `config_path`.
#[must_use]
pub fn default_sidecar_path(config_path: &Path) -> PathBuf {
    let stem = config_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spyres");
    let parent = config_path.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{stem}.provenance.toml"))
}

fn parse_config_v1_str(
    text: &str,
    path: &Path,
    base_dir: &Path,
    config_sha256: &str,
    options: &ConfigLoadOptions,
) -> Result<ConfigV1, ConfigV1Error> {
    let doc: DocumentMut = text.parse().map_err(|e| {
        ConfigV1Error::Validation(format!(
            "invalid TOML in '{}': {e}",
            path.display()
        ))
    })?;
    let root = doc.as_table();

    let allowed_root: BTreeSet<&str> = [
        "schema",
        "mesa_release",
        "run",
        "inputs",
        "extras",
        "policy",
        "stages",
        "binary",
        "multi_stars",
        "star_job",
        "eos",
        "kap",
        "colors",
        "controls",
        "pgstar",
        "binary_job",
        "binary_controls",
        "pgbinary",
        "astero_search_controls",
        "astero_pgstar_controls",
    ]
    .into_iter()
    .collect();
    reject_unknown_keys("root", root, &allowed_root)?;

    let schema = require_str(root, "root", "schema")?;
    if schema != CONFIG_SCHEMA_TAG {
        return Err(ConfigV1Error::Validation(format!(
            "invalid config schema '{schema}' (expected '{CONFIG_SCHEMA_TAG}')"
        )));
    }
    let mesa_release = require_str(root, "root", "mesa_release")?;
    if mesa_release != MESA_RELEASE_TAG {
        return Err(ConfigV1Error::Validation(format!(
            "invalid mesa_release '{mesa_release}' (expected '{MESA_RELEASE_TAG}')"
        )));
    }

    let run = parse_run_table(require_table(root, "root", "run")?)?;
    let inputs = match root.get("inputs") {
        Some(item) => parse_inputs_table("inputs", as_table(item, "inputs")?)?,
        None => InputsConfigV1::default(),
    };
    let extras = match root.get("extras") {
        Some(item) => parse_extras_table("extras", as_table(item, "extras")?)?,
        None => ExtrasConfigV1::default(),
    };
    if extras.status.as_deref() == Some("unported_fortran_stub")
        && !options.audit_allow_unported_extras
    {
        return Err(ConfigV1Error::UnportedFortranExtras {
            fortran_source: extras
                .fortran_source
                .unwrap_or_else(|| String::from("unknown")),
            detected_hooks: extras.detected_hooks,
            stub_path: extras.stub_path.unwrap_or_default(),
        });
    }
    let policy = match root.get("policy") {
        Some(item) => parse_policy_table(as_table(item, "policy")?)?,
        None => PolicyConfigV1::default(),
    };

    let mut sections: BTreeMap<String, ConfigSectionTable> = BTreeMap::new();
    for sec in STAR_NAMELIST_SECTIONS
        .iter()
        .chain(BINARY_NAMELIST_SECTIONS.iter())
        .chain(ASTERO_NAMELIST_SECTIONS.iter())
    {
        if let Some(item) = root.get(sec) {
            validate_top_level_section_suite(&run.suite, sec)?;
            let tbl = as_table(item, sec)?;
            sections.insert(
                (*sec).to_owned(),
                parse_namelist_table(sec, sec, tbl, false)?,
            );
        }
    }

    let stages = match root.get("stages") {
        Some(item) => parse_stages(item, &run.suite, options)?,
        None => Vec::new(),
    };

    let binary_stars = match root.get("binary") {
        Some(item) => {
            if run.suite != "binary" {
                return Err(ConfigV1Error::Validation(format!(
                    "[binary] table is forbidden when run.suite = '{}'",
                    run.suite
                )));
            }
            let comps = parse_star_component_group(
                "binary",
                as_table(item, "binary")?,
                false,
            )?;
            for comp in &comps {
                if comp.name != "star1" && comp.name != "star2" {
                    return Err(ConfigV1Error::Validation(format!(
                        "unknown [binary] component '{}': \
                         expected 'star1' or 'star2'",
                        comp.name
                    )));
                }
            }
            comps
        }
        None => Vec::new(),
    };

    let multi_stars = match root.get("multi_stars") {
        Some(item) => {
            if run.suite != "star" {
                return Err(ConfigV1Error::Validation(format!(
                    "[multi_stars] table is forbidden when run.suite = '{}'",
                    run.suite
                )));
            }
            if sections.contains_key("star_job")
                || sections.contains_key("controls")
            {
                return Err(ConfigV1Error::Validation(String::from(
                    "[multi_stars] forbids duplicate top-level [star_job] or \
                     [controls] tables",
                )));
            }
            Some(parse_multi_stars_table(as_table(item, "multi_stars")?)?)
        }
        None => None,
    };

    if options.verify_input_files {
        verify_inputs_files("inputs", &inputs, base_dir)?;
        for (idx, st) in stages.iter().enumerate() {
            if let Some(st_in) = &st.inputs {
                verify_inputs_files(
                    &format!("stages[{idx}].inputs"),
                    st_in,
                    base_dir,
                )?;
            }
        }
        for comp in &binary_stars {
            if let Some(ci) = &comp.inputs {
                verify_inputs_files(
                    &format!("binary.{}.inputs", comp.name),
                    ci,
                    base_dir,
                )?;
            }
        }
        if let Some(ms) = &multi_stars {
            for comp in &ms.stars {
                if let Some(ci) = &comp.inputs {
                    verify_inputs_files(
                        &format!("multi_stars.{}.inputs", comp.name),
                        ci,
                        base_dir,
                    )?;
                }
            }
        }
    }

    Ok(ConfigV1 {
        path: path.to_path_buf(),
        inputs_base_dir: base_dir.to_path_buf(),
        config_sha256: config_sha256.to_owned(),
        run,
        inputs,
        extras,
        policy,
        sections,
        stages,
        binary_stars,
        multi_stars,
        sidecar: None,
    })
}

fn validate_top_level_section_suite(
    suite: &str,
    sec: &str,
) -> Result<(), ConfigV1Error> {
    let ok = match sec {
        "star_job" | "eos" | "kap" | "colors" | "controls" | "pgstar" => {
            matches!(suite, "star" | "rsp" | "astero")
        }
        "binary_job" | "binary_controls" | "pgbinary" => suite == "binary",
        "astero_search_controls" | "astero_pgstar_controls" => {
            suite == "astero"
        }
        _ => false,
    };
    if !ok {
        return Err(ConfigV1Error::Validation(format!(
            "section [{sec}] is forbidden when run.suite = '{suite}'"
        )));
    }
    Ok(())
}

fn parse_run_table(tbl: &Table) -> Result<RunConfigV1, ConfigV1Error> {
    let allowed: BTreeSet<&str> = [
        "suite",
        "physics",
        "arithmetic",
        "backend",
        "threads",
        "seed",
    ]
    .into_iter()
    .collect();
    reject_unknown_keys("run", tbl, &allowed)?;

    let suite = require_str(tbl, "run", "suite")?;
    if !matches!(suite.as_str(), "star" | "binary" | "astero" | "rsp") {
        return Err(ConfigV1Error::Validation(format!(
            "invalid run.suite '{suite}'"
        )));
    }
    let physics = require_str(tbl, "run", "physics")?;
    if physics != "mesa-26.4.1" {
        return Err(ConfigV1Error::Validation(format!(
            "invalid run.physics '{physics}' (expected 'mesa-26.4.1')"
        )));
    }
    let arithmetic = opt_str(tbl, "run", "arithmetic")?
        .unwrap_or_else(|| String::from("strict"));
    if !matches!(arithmetic.as_str(), "strict" | "fast") {
        return Err(ConfigV1Error::Validation(format!(
            "invalid run.arithmetic '{arithmetic}'"
        )));
    }
    let backend =
        opt_str(tbl, "run", "backend")?.unwrap_or_else(|| String::from("rust"));
    if backend != "rust" {
        return Err(ConfigV1Error::Validation(format!(
            "invalid run.backend '{backend}' (expected 'rust')"
        )));
    }
    let threads = match tbl.get("threads") {
        Some(item) => {
            let v = as_i64(item, "run.threads")?;
            if v < 1 {
                return Err(ConfigV1Error::Validation(format!(
                    "run.threads must be >= 1, got {v}"
                )));
            }
            Some(usize::try_from(v).map_err(|_| {
                ConfigV1Error::Validation(format!(
                    "run.threads overflows usize: {v}"
                ))
            })?)
        }
        None => None,
    };
    let seed = match tbl.get("seed") {
        Some(item) => {
            let v = as_i64(item, "run.seed")?;
            if v < 0 {
                return Err(ConfigV1Error::Validation(format!(
                    "run.seed must be non-negative, got {v}"
                )));
            }
            Some(u64::try_from(v).map_err(|_| {
                ConfigV1Error::Validation(format!(
                    "run.seed overflows u64: {v}"
                ))
            })?)
        }
        None => None,
    };
    Ok(RunConfigV1 {
        suite,
        physics,
        arithmetic,
        backend,
        threads,
        seed,
    })
}

fn parse_inputs_table(
    label: &str,
    tbl: &Table,
) -> Result<InputsConfigV1, ConfigV1Error> {
    let allowed: BTreeSet<&str> = [
        "initial_state",
        "load_model",
        "load_photo",
        "restart_photo",
        "binary_photo",
        "uniform_xa_file",
        "zams_file",
        "net_file",
        "history_columns_file",
        "profile_columns_file",
        "binary_history_columns_file",
        "sha256",
    ]
    .into_iter()
    .collect();
    reject_unknown_keys(label, tbl, &allowed)?;

    let initial_state = opt_str(tbl, label, "initial_state")?;
    if let Some(ref st) = initial_state {
        if !matches!(
            st.as_str(),
            "zams"
                | "pre_ms"
                | "initial_model"
                | "model_file"
                | "photo_file"
                | "rsp_model"
                | "rsp2_model"
                | "merger_model"
        ) {
            return Err(ConfigV1Error::Validation(format!(
                "invalid {label}.initial_state '{st}'"
            )));
        }
    }
    let mut sha256 = BTreeMap::new();
    if let Some(item) = tbl.get("sha256") {
        let sha_tbl = as_table(item, &format!("{label}.sha256"))?;
        for (k, v) in sha_tbl {
            let digest = as_str(v, &format!("{label}.sha256.{k}"))?;
            if !is_valid_sha256_hex(&digest) {
                return Err(ConfigV1Error::Validation(format!(
                    "invalid SHA-256 hex digest for {label}.sha256.{k}: '{digest}'"
                )));
            }
            sha256.insert(k.to_owned(), digest);
        }
    }
    Ok(InputsConfigV1 {
        initial_state,
        load_model: opt_str(tbl, label, "load_model")?,
        load_photo: opt_str(tbl, label, "load_photo")?,
        restart_photo: opt_str(tbl, label, "restart_photo")?,
        binary_photo: opt_str(tbl, label, "binary_photo")?,
        uniform_xa_file: opt_str(tbl, label, "uniform_xa_file")?,
        zams_file: opt_str(tbl, label, "zams_file")?,
        net_file: opt_str(tbl, label, "net_file")?,
        history_columns_file: opt_str(tbl, label, "history_columns_file")?,
        profile_columns_file: opt_str(tbl, label, "profile_columns_file")?,
        binary_history_columns_file: opt_str(
            tbl,
            label,
            "binary_history_columns_file",
        )?,
        sha256,
    })
}

fn verify_inputs_files(
    label: &str,
    inputs: &InputsConfigV1,
    base_dir: &Path,
) -> Result<(), ConfigV1Error> {
    let paths: [(&str, &Option<String>); 10] = [
        ("load_model", &inputs.load_model),
        ("load_photo", &inputs.load_photo),
        ("restart_photo", &inputs.restart_photo),
        ("binary_photo", &inputs.binary_photo),
        ("uniform_xa_file", &inputs.uniform_xa_file),
        ("zams_file", &inputs.zams_file),
        ("net_file", &inputs.net_file),
        ("history_columns_file", &inputs.history_columns_file),
        ("profile_columns_file", &inputs.profile_columns_file),
        (
            "binary_history_columns_file",
            &inputs.binary_history_columns_file,
        ),
    ];
    for (key, rel_opt) in paths {
        if let Some(expected_sha) = inputs.sha256.get(key) {
            let Some(rel) = rel_opt else {
                return Err(ConfigV1Error::Validation(format!(
                    "{label}.sha256.{key} has no corresponding {label}.{key} path"
                )));
            };
            let full = resolve_anchored_path(base_dir, rel);
            if !full.is_file() {
                return Err(ConfigV1Error::Io(format!(
                    "missing input file '{}' for {label}.{key}",
                    full.display()
                )));
            }
            let got = compute_sha256_file(&full).map_err(|e| {
                ConfigV1Error::Io(format!(
                    "failed hashing input file '{}': {e}",
                    full.display()
                ))
            })?;
            if got != *expected_sha {
                return Err(ConfigV1Error::Validation(format!(
                    "SHA-256 mismatch for {label}.{key} ('{}'): \
                     expected {expected_sha}, got {got}",
                    full.display()
                )));
            }
        }
    }
    Ok(())
}

fn resolve_anchored_path(base_dir: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn parse_extras_table(
    label: &str,
    tbl: &Table,
) -> Result<ExtrasConfigV1, ConfigV1Error> {
    let allowed: BTreeSet<&str> = [
        "language",
        "handler",
        "status",
        "hooks",
        "fortran_source",
        "fortran_sha256",
        "detected_hooks",
        "stub_path",
    ]
    .into_iter()
    .collect();
    reject_unknown_keys(label, tbl, &allowed)?;

    let language = opt_str(tbl, label, "language")?;
    if let Some(ref lang) = language {
        if !matches!(lang.as_str(), "none" | "rust" | "python") {
            return Err(ConfigV1Error::Validation(format!(
                "invalid {label}.language '{lang}'"
            )));
        }
    }
    let status = opt_str(tbl, label, "status")?;
    if let Some(ref st) = status {
        if !matches!(st.as_str(), "active" | "unported_fortran_stub") {
            return Err(ConfigV1Error::Validation(format!(
                "invalid {label}.status '{st}'"
            )));
        }
    }
    Ok(ExtrasConfigV1 {
        language,
        handler: opt_str(tbl, label, "handler")?,
        status,
        hooks: opt_str_vec(tbl, label, "hooks")?,
        fortran_source: opt_str(tbl, label, "fortran_source")?,
        fortran_sha256: opt_str(tbl, label, "fortran_sha256")?,
        detected_hooks: opt_str_vec(tbl, label, "detected_hooks")?,
        stub_path: opt_str(tbl, label, "stub_path")?,
    })
}

fn parse_policy_table(tbl: &Table) -> Result<PolicyConfigV1, ConfigV1Error> {
    let allowed: BTreeSet<&str> = [
        "mode",
        "quiet_warnings",
        "verbose_notes",
        "strict_notes",
        "provenance_include_defaults",
        "acknowledge",
    ]
    .into_iter()
    .collect();
    reject_unknown_keys("policy", tbl, &allowed)?;

    let mode =
        opt_str(tbl, "policy", "mode")?.unwrap_or_else(|| String::from("warn"));
    if !matches!(mode.as_str(), "warn" | "strict") {
        return Err(ConfigV1Error::Validation(format!(
            "invalid policy.mode '{mode}'"
        )));
    }
    let acknowledge = opt_str_vec(tbl, "policy", "acknowledge")?;
    for entry in &acknowledge {
        let trimmed = entry.trim();
        let rule = trimmed.split(':').next().unwrap_or("");
        if trimmed.is_empty()
            || trimmed == "*"
            || rule.ends_with('*')
            || matches!(
                rule,
                "CFG-OVR" | "CFG-INCON" | "CFG-STAGE" | "CFG-INERT" | "CFG-RTW"
            )
        {
            return Err(ConfigV1Error::Validation(format!(
                "blanket wildcard policy.acknowledge entry rejected: '{entry}'"
            )));
        }
    }
    Ok(PolicyConfigV1 {
        mode,
        quiet_warnings: opt_bool(tbl, "policy", "quiet_warnings")?
            .unwrap_or(false),
        verbose_notes: opt_bool(tbl, "policy", "verbose_notes")?
            .unwrap_or(false),
        strict_notes: opt_bool(tbl, "policy", "strict_notes")?.unwrap_or(false),
        provenance_include_defaults: opt_bool(
            tbl,
            "policy",
            "provenance_include_defaults",
        )?
        .unwrap_or(false),
        acknowledge,
    })
}

fn parse_stages(
    item: &Item,
    suite: &str,
    options: &ConfigLoadOptions,
) -> Result<Vec<StageConfigV1>, ConfigV1Error> {
    let arr = item.as_array_of_tables().ok_or_else(|| {
        ConfigV1Error::Validation(String::from(
            "[[stages]] must be an array of TOML tables",
        ))
    })?;
    let allowed: BTreeSet<&str> = [
        "name",
        "optional",
        "fallback_model",
        "handoff",
        "input_model",
        "output_model",
        "input_photo",
        "output_photo",
        "logs_dir",
        "pre_copy",
        "required_termination_code",
        "inputs",
        "extras",
        "star_job",
        "eos",
        "kap",
        "colors",
        "controls",
        "pgstar",
    ]
    .into_iter()
    .collect();
    let mut out = Vec::with_capacity(arr.len());
    for (idx, tbl) in arr.iter().enumerate() {
        let label = format!("stages[{idx}]");
        reject_unknown_keys(&label, tbl, &allowed)?;
        let name = require_str(tbl, &label, "name")?;
        let handoff = opt_str(tbl, &label, "handoff")?
            .unwrap_or_else(|| String::from("fresh"));
        if handoff == "in_memory" {
            return Err(ConfigV1Error::Validation(format!(
                "{label}.handoff = 'in_memory' is reserved for v0.3.0"
            )));
        }
        if !matches!(handoff.as_str(), "fresh" | "saved_model" | "saved_photo")
        {
            return Err(ConfigV1Error::Validation(format!(
                "invalid {label}.handoff '{handoff}'"
            )));
        }
        let inputs = match tbl.get("inputs") {
            Some(it) => Some(parse_inputs_table(
                &format!("{label}.inputs"),
                as_table(it, &format!("{label}.inputs"))?,
            )?),
            None => None,
        };
        let extras = match tbl.get("extras") {
            Some(it) => {
                let ex = parse_extras_table(
                    &format!("{label}.extras"),
                    as_table(it, &format!("{label}.extras"))?,
                )?;
                if ex.status.as_deref() == Some("unported_fortran_stub")
                    && !options.audit_allow_unported_extras
                {
                    return Err(ConfigV1Error::UnportedFortranExtras {
                        fortran_source: ex
                            .fortran_source
                            .unwrap_or_else(|| String::from("unknown")),
                        detected_hooks: ex.detected_hooks,
                        stub_path: ex.stub_path.unwrap_or_default(),
                    });
                }
                Some(ex)
            }
            None => None,
        };
        let mut sections = BTreeMap::new();
        for sec in STAR_NAMELIST_SECTIONS {
            if let Some(it) = tbl.get(sec) {
                validate_top_level_section_suite(suite, sec)?;
                let st_label = format!("{label}.{sec}");
                sections.insert(
                    (*sec).to_owned(),
                    parse_namelist_table(
                        &st_label,
                        sec,
                        as_table(it, &st_label)?,
                        false,
                    )?,
                );
            }
        }
        let pre_copy = match tbl.get("pre_copy") {
            Some(it) => parse_stage_pre_copy(&label, it)?,
            None => Vec::new(),
        };
        out.push(StageConfigV1 {
            name,
            optional: opt_bool(tbl, &label, "optional")?.unwrap_or(false),
            fallback_model: opt_str(tbl, &label, "fallback_model")?,
            pre_copy,
            handoff,
            input_model: opt_str(tbl, &label, "input_model")?,
            output_model: opt_str(tbl, &label, "output_model")?,
            input_photo: opt_str(tbl, &label, "input_photo")?,
            output_photo: opt_str(tbl, &label, "output_photo")?,
            logs_dir: opt_str(tbl, &label, "logs_dir")?,
            required_termination_code: opt_str(
                tbl,
                &label,
                "required_termination_code",
            )?,
            inputs,
            extras,
            sections,
        });
    }
    Ok(out)
}

fn parse_star_component_group(
    prefix: &str,
    tbl: &Table,
    allow_multi_stars_job: bool,
) -> Result<Vec<StarComponentConfigV1>, ConfigV1Error> {
    let allowed_comp: BTreeSet<&str> = [
        "inputs", "star_job", "eos", "kap", "colors", "controls", "pgstar",
    ]
    .into_iter()
    .collect();
    let mut out = Vec::new();
    for (comp_name, item) in tbl {
        if allow_multi_stars_job && comp_name == "multi_stars_job" {
            continue;
        }
        if !comp_name.starts_with("star")
            || comp_name.len() < 5
            || !comp_name[4..].chars().all(|c| c.is_ascii_digit())
        {
            return Err(ConfigV1Error::Validation(format!(
                "unexpected key '{comp_name}' inside [{prefix}]"
            )));
        }
        let comp_label = format!("{prefix}.{comp_name}");
        let comp_tbl = as_table(item, &comp_label)?;
        reject_unknown_keys(&comp_label, comp_tbl, &allowed_comp)?;
        let inputs = match comp_tbl.get("inputs") {
            Some(it) => Some(parse_inputs_table(
                &format!("{comp_label}.inputs"),
                as_table(it, &format!("{comp_label}.inputs"))?,
            )?),
            None => None,
        };
        let mut sections = BTreeMap::new();
        for sec in STAR_NAMELIST_SECTIONS {
            if let Some(it) = comp_tbl.get(sec) {
                let sl = format!("{comp_label}.{sec}");
                sections.insert(
                    (*sec).to_owned(),
                    parse_namelist_table(&sl, sec, as_table(it, &sl)?, false)?,
                );
            }
        }
        out.push(StarComponentConfigV1 {
            name: comp_name.to_owned(),
            inputs,
            sections,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn parse_multi_stars_table(
    tbl: &Table,
) -> Result<MultiStarsConfigV1, ConfigV1Error> {
    let multi_stars_job = match tbl.get("multi_stars_job") {
        Some(it) => parse_namelist_table(
            "multi_stars.multi_stars_job",
            "multi_stars_job",
            as_table(it, "multi_stars.multi_stars_job")?,
            false,
        )?,
        None => ConfigSectionTable {
            section: String::from("multi_stars_job"),
            assignments: Vec::new(),
        },
    };
    let stars = parse_star_component_group("multi_stars", tbl, true)?;
    Ok(MultiStarsConfigV1 {
        multi_stars_job,
        stars,
    })
}

/// Splits a canonical config key into `(lowercase_base, Option<subscript>)`
/// and validates subscript syntax per `docs/design/config-schema-v1.md` §3.2.
fn split_config_key(
    label: &str,
    raw_key: &str,
) -> Result<(String, Option<String>), ConfigV1Error> {
    if raw_key != raw_key.to_ascii_lowercase() {
        return Err(ConfigV1Error::Validation(format!(
            "key '{raw_key}' in [{label}] must be canonical lowercase"
        )));
    }
    if let Some(open) = raw_key.find('(') {
        if !raw_key.ends_with(')') {
            return Err(ConfigV1Error::Validation(format!(
                "malformed subscript key '{raw_key}' in [{label}]"
            )));
        }
        let base = &raw_key[..open];
        let inner = &raw_key[open + 1..raw_key.len() - 1];
        if base.is_empty()
            || !base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(ConfigV1Error::Validation(format!(
                "invalid base key '{raw_key}' in [{label}]"
            )));
        }
        if inner.is_empty() || inner.chars().any(char::is_whitespace) {
            return Err(ConfigV1Error::Validation(format!(
                "subscript key '{raw_key}' in [{label}] must be normalized \
                 without whitespace"
            )));
        }
        for dim in inner.split(',') {
            if dim == ":" {
                continue;
            }
            if let Some((lo_s, hi_s)) = dim.split_once(':') {
                if hi_s.contains(':') {
                    return Err(ConfigV1Error::Validation(format!(
                        "invalid slice '{dim}' in '{raw_key}' ([{label}])"
                    )));
                }
                let lo = lo_s.parse::<isize>().map_err(|_| {
                    ConfigV1Error::Validation(format!(
                        "invalid slice lower bound '{lo_s}' in '{raw_key}'"
                    ))
                })?;
                let hi = hi_s.parse::<isize>().map_err(|_| {
                    ConfigV1Error::Validation(format!(
                        "invalid slice upper bound '{hi_s}' in '{raw_key}'"
                    ))
                })?;
                if lo > hi {
                    return Err(ConfigV1Error::Validation(format!(
                        "reversed slice '{dim}' in '{raw_key}' ([{label}])"
                    )));
                }
            } else {
                dim.parse::<isize>().map_err(|_| {
                    ConfigV1Error::Validation(format!(
                        "invalid subscript index '{dim}' in '{raw_key}'"
                    ))
                })?;
            }
        }
        Ok((base.to_owned(), Some(inner.to_owned())))
    } else {
        if raw_key.is_empty()
            || !raw_key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(ConfigV1Error::Validation(format!(
                "invalid key '{raw_key}' in [{label}]"
            )));
        }
        Ok((raw_key.to_owned(), None))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DimRange {
    All,
    Span(isize, isize),
}

fn parse_dim_ranges(sub: &str) -> Vec<DimRange> {
    sub.split(',')
        .map(|dim| {
            if dim == ":" {
                DimRange::All
            } else if let Some((lo_s, hi_s)) = dim.split_once(':') {
                let lo = lo_s.parse::<isize>().unwrap_or(0);
                let hi = hi_s.parse::<isize>().unwrap_or(0);
                DimRange::Span(lo, hi)
            } else {
                let idx = dim.parse::<isize>().unwrap_or(0);
                DimRange::Span(idx, idx)
            }
        })
        .collect()
}

fn is_pure_broadcast(sub: &str) -> bool {
    sub.split(',').all(|d| d == ":")
}

fn is_slice(sub: &str) -> bool {
    !is_pure_broadcast(sub) && sub.contains(':')
}

fn ranges_overlap(a: &[DimRange], b: &[DimRange]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| match (*x, *y) {
        (DimRange::All, _) | (_, DimRange::All) => true,
        (DimRange::Span(a0, a1), DimRange::Span(b0, b1)) => {
            a0 <= b1 && b0 <= a1
        }
    })
}

fn parse_namelist_table(
    label: &str,
    section: &str,
    tbl: &Table,
    inherited_default: bool,
) -> Result<ConfigSectionTable, ConfigV1Error> {
    let known_keys = if section == "multi_stars_job" {
        None
    } else {
        upstream_section_keys(section)
    };
    let mut raw_entries: Vec<ConfigAssignment> = Vec::new();
    let mut explicit_slices: BTreeMap<String, Vec<(String, Vec<DimRange>)>> =
        BTreeMap::new();
    let mut point_subs: BTreeMap<String, Vec<(String, Vec<DimRange>)>> =
        BTreeMap::new();

    for (raw_key, item) in tbl {
        let (base, sub_opt) = split_config_key(label, raw_key)?;
        if section != "multi_stars_job" && is_include_key(section, &base) {
            return Err(ConfigV1Error::Validation(format!(
                "unexpanded include directive '{raw_key}' is forbidden in \
                 [{label}]"
            )));
        }
        if let Some(allowed) = known_keys {
            if !allowed.contains(base.as_str()) {
                return Err(ConfigV1Error::Validation(format!(
                    "unknown MESA 26.4.1 key '{base}' in [{label}]"
                )));
            }
        }
        let val = item_to_control_value(item, &format!("{label}.{raw_key}"))?;
        if let Some(ref sub) = sub_opt {
            let ranges = parse_dim_ranges(sub);
            if is_slice(sub) {
                explicit_slices
                    .entry(base.clone())
                    .or_default()
                    .push((sub.clone(), ranges));
            } else if !is_pure_broadcast(sub) {
                point_subs
                    .entry(base.clone())
                    .or_default()
                    .push((sub.clone(), ranges));
            }
        }
        raw_entries.push(ConfigAssignment {
            name: base,
            subscript: sub_opt,
            value: val,
            origin_table: label.to_owned(),
            inherited_default,
        });
    }

    // Reject overlapping explicit slices and slice+point collisions in the
    // same TOML table (broadcast `(:)` is always permitted and applied first).
    for (base, slices) in &explicit_slices {
        for i in 0..slices.len() {
            for j in (i + 1)..slices.len() {
                if ranges_overlap(&slices[i].1, &slices[j].1) {
                    return Err(ConfigV1Error::Validation(format!(
                        "overlapping slices '{base}({})' and '{base}({})' in \
                         [{label}]",
                        slices[i].0, slices[j].0
                    )));
                }
            }
            if let Some(pts) = point_subs.get(base) {
                for (psub, prange) in pts {
                    if ranges_overlap(&slices[i].1, prange) {
                        return Err(ConfigV1Error::Validation(format!(
                            "slice '{base}({})' overlaps explicit element \
                             '{base}({psub})' in [{label}]",
                            slices[i].0
                        )));
                    }
                }
            }
        }
    }

    Ok(ConfigSectionTable {
        section: section.to_owned(),
        assignments: order_section_assignments(raw_entries),
    })
}

fn order_section_assignments(
    mut entries: Vec<ConfigAssignment>,
) -> Vec<ConfigAssignment> {
    entries.sort_by(|a, b| {
        let rank_a = assignment_precedence(a.subscript.as_deref());
        let rank_b = assignment_precedence(b.subscript.as_deref());
        rank_a
            .cmp(&rank_b)
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.subscript.cmp(&b.subscript))
    });
    entries
}

fn assignment_precedence(sub: Option<&str>) -> u8 {
    match sub {
        Some(s) if is_pure_broadcast(s) => 0,
        Some(s) if is_slice(s) => 1,
        Some(_) => 2,
        None => 3,
    }
}

fn merge_section_tables(
    section: &str,
    base: Option<&ConfigSectionTable>,
    over: Option<&ConfigSectionTable>,
) -> Option<ConfigSectionTable> {
    if base.is_none() && over.is_none() {
        return None;
    }
    let mut merged: BTreeMap<(String, Option<String>), ConfigAssignment> =
        BTreeMap::new();
    if let Some(b) = base {
        for a in &b.assignments {
            let mut copy = a.clone();
            copy.inherited_default = over.is_some();
            merged.insert((copy.name.clone(), copy.subscript.clone()), copy);
        }
    }
    if let Some(o) = over {
        for a in &o.assignments {
            let mut copy = a.clone();
            copy.inherited_default = false;
            merged.insert((copy.name.clone(), copy.subscript.clone()), copy);
        }
    }
    Some(ConfigSectionTable {
        section: section.to_owned(),
        assignments: order_section_assignments(merged.into_values().collect()),
    })
}

fn load_sidecar(path: &Path) -> Result<ProvenanceSidecarV1, ConfigV1Error> {
    let text = fs::read_to_string(path).map_err(|e| {
        ConfigV1Error::Io(format!(
            "failed to read provenance sidecar '{}': {e}",
            path.display()
        ))
    })?;
    let doc: DocumentMut = text.parse().map_err(|e| {
        ConfigV1Error::Validation(format!(
            "invalid TOML in provenance sidecar '{}': {e}",
            path.display()
        ))
    })?;
    let root = doc.as_table();
    let schema = require_str(root, "provenance", "schema")?;
    if schema != PROVENANCE_SCHEMA_TAG {
        return Err(ConfigV1Error::Validation(format!(
            "invalid provenance schema '{schema}' (expected '{PROVENANCE_SCHEMA_TAG}')"
        )));
    }
    let config_sha256 = require_str(root, "provenance", "config_sha256")?;
    let mut entries = BTreeMap::new();
    if let Some(arr) = root.get("entries").and_then(Item::as_array_of_tables) {
        for tbl in arr {
            let stage = opt_str(tbl, "provenance.entries", "stage")?
                .unwrap_or_default();
            let namelist = require_str(tbl, "provenance.entries", "namelist")?
                .to_ascii_lowercase();
            let key = require_str(tbl, "provenance.entries", "key")?
                .to_ascii_lowercase();
            if let Some(hist) =
                tbl.get("history").and_then(Item::as_array_of_tables)
            {
                if let Some(last) = hist.iter().last() {
                    let kind_str = opt_str(last, "provenance.history", "kind")?
                        .unwrap_or_else(|| String::from("InlistAssignment"));
                    let kind = match kind_str.as_str() {
                        "MesaDefault" => WriteKind::MesaDefault,
                        "StageDefault" => WriteKind::StageDefault,
                        "StarJobAction" => WriteKind::StarJobAction,
                        "ExplicitOverride" => WriteKind::ExplicitOverride,
                        "ExtrasHook" => WriteKind::ExtrasHook,
                        "MesaInternalWrite" => WriteKind::MesaInternalWrite,
                        _ => WriteKind::InlistAssignment,
                    };
                    let file = opt_str(last, "provenance.history", "file")?
                        .unwrap_or_default();
                    let line = last
                        .get("line")
                        .and_then(Item::as_integer)
                        .and_then(|v| usize::try_from(v).ok());
                    let include_chain = opt_str_vec(
                        last,
                        "provenance.history",
                        "include_chain",
                    )?;
                    entries.insert(
                        (stage, namelist, key),
                        SidecarOrigin {
                            file,
                            line,
                            include_chain,
                            kind,
                        },
                    );
                }
            }
        }
    }
    Ok(ProvenanceSidecarV1 {
        path: path.to_path_buf(),
        config_sha256,
        entries,
    })
}

fn item_to_control_value(
    item: &Item,
    ctx: &str,
) -> Result<ControlValue, ConfigV1Error> {
    let val = item.as_value().ok_or_else(|| {
        ConfigV1Error::Validation(format!(
            "expected scalar TOML value at '{ctx}'"
        ))
    })?;
    match val {
        Value::Boolean(b) => Ok(ControlValue::Logical(*b.value())),
        Value::Integer(i) => Ok(ControlValue::Integer(*i.value())),
        Value::Float(f) => Ok(ControlValue::Float(*f.value())),
        Value::String(s) => Ok(ControlValue::String(s.value().clone())),
        other => Err(ConfigV1Error::Validation(format!(
            "invalid TOML value type {} at '{ctx}'",
            other.type_name()
        ))),
    }
}

fn reject_unknown_keys(
    label: &str,
    tbl: &Table,
    allowed: &BTreeSet<&str>,
) -> Result<(), ConfigV1Error> {
    for (k, _) in tbl {
        if !allowed.contains(k) {
            return Err(ConfigV1Error::Validation(format!(
                "unknown key '{k}' in [{label}]"
            )));
        }
    }
    Ok(())
}

fn as_table<'a>(
    item: &'a Item,
    label: &str,
) -> Result<&'a Table, ConfigV1Error> {
    item.as_table().ok_or_else(|| {
        ConfigV1Error::Validation(format!("expected TOML table for [{label}]"))
    })
}

fn require_table<'a>(
    tbl: &'a Table,
    parent: &str,
    key: &str,
) -> Result<&'a Table, ConfigV1Error> {
    let item = tbl.get(key).ok_or_else(|| {
        ConfigV1Error::Validation(format!(
            "missing required table [{key}] in [{parent}]"
        ))
    })?;
    as_table(item, key)
}

fn require_str(
    tbl: &Table,
    label: &str,
    key: &str,
) -> Result<String, ConfigV1Error> {
    opt_str(tbl, label, key)?.ok_or_else(|| {
        ConfigV1Error::Validation(format!(
            "missing required string key '{key}' in [{label}]"
        ))
    })
}

fn opt_str(
    tbl: &Table,
    label: &str,
    key: &str,
) -> Result<Option<String>, ConfigV1Error> {
    match tbl.get(key) {
        None => Ok(None),
        Some(item) => Ok(Some(as_str(item, &format!("{label}.{key}"))?)),
    }
}

fn as_str(item: &Item, ctx: &str) -> Result<String, ConfigV1Error> {
    item.as_str().map(str::to_owned).ok_or_else(|| {
        ConfigV1Error::Validation(format!("expected string at '{ctx}'"))
    })
}

fn opt_bool(
    tbl: &Table,
    label: &str,
    key: &str,
) -> Result<Option<bool>, ConfigV1Error> {
    match tbl.get(key) {
        None => Ok(None),
        Some(item) => item.as_bool().map(Some).ok_or_else(|| {
            ConfigV1Error::Validation(format!(
                "expected boolean at '{label}.{key}'"
            ))
        }),
    }
}

fn as_i64(item: &Item, ctx: &str) -> Result<i64, ConfigV1Error> {
    item.as_integer().ok_or_else(|| {
        ConfigV1Error::Validation(format!("expected integer at '{ctx}'"))
    })
}

fn parse_pre_copy_entry<'a, F>(
    entry_label: &str,
    keys: Vec<&str>,
    get: F,
) -> Result<StagePreCopyV1, ConfigV1Error>
where
    F: Fn(&str) -> Option<&'a Value>,
{
    for k in keys {
        if k != "src" && k != "dst" {
            return Err(ConfigV1Error::Validation(format!(
                "unknown key '{k}' in '{entry_label}' (allowed: src, dst)"
            )));
        }
    }
    let read_req = |field: &str| -> Result<String, ConfigV1Error> {
        let v = get(field).ok_or_else(|| {
            ConfigV1Error::Validation(format!(
                "missing required string '{entry_label}.{field}'"
            ))
        })?;
        let s = v.as_str().ok_or_else(|| {
            ConfigV1Error::Validation(format!(
                "expected string at '{entry_label}.{field}'"
            ))
        })?;
        if s.trim().is_empty() {
            return Err(ConfigV1Error::Validation(format!(
                "'{entry_label}.{field}' must be non-empty"
            )));
        }
        Ok(s.to_owned())
    };
    Ok(StagePreCopyV1 {
        src: read_req("src")?,
        dst: read_req("dst")?,
    })
}

fn parse_stage_pre_copy(
    label: &str,
    item: &Item,
) -> Result<Vec<StagePreCopyV1>, ConfigV1Error> {
    let ctx = format!("{label}.pre_copy");
    match item {
        Item::Value(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, elem) in arr.iter().enumerate() {
                let entry_label = format!("{ctx}[{idx}]");
                let tbl = elem.as_inline_table().ok_or_else(|| {
                    ConfigV1Error::Validation(format!(
                        "expected inline table at '{entry_label}'"
                    ))
                })?;
                let keys: Vec<&str> = tbl.iter().map(|(k, _)| k).collect();
                out.push(parse_pre_copy_entry(&entry_label, keys, |k| {
                    tbl.get(k)
                })?);
            }
            Ok(out)
        }
        Item::ArrayOfTables(aot) => {
            let mut out = Vec::with_capacity(aot.len());
            for (idx, tbl) in aot.iter().enumerate() {
                let entry_label = format!("{ctx}[{idx}]");
                let keys: Vec<&str> = tbl.iter().map(|(k, _)| k).collect();
                out.push(parse_pre_copy_entry(&entry_label, keys, |k| {
                    tbl.get(k).and_then(Item::as_value)
                })?);
            }
            Ok(out)
        }
        _ => Err(ConfigV1Error::Validation(format!(
            "expected array of {{src, dst}} tables at '{ctx}'"
        ))),
    }
}

fn opt_str_vec(
    tbl: &Table,
    label: &str,
    key: &str,
) -> Result<Vec<String>, ConfigV1Error> {
    let Some(item) = tbl.get(key) else {
        return Ok(Vec::new());
    };
    let arr = item.as_array().ok_or_else(|| {
        ConfigV1Error::Validation(format!(
            "expected array of strings at '{label}.{key}'"
        ))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let s = elem.as_str().ok_or_else(|| {
            ConfigV1Error::Validation(format!(
                "expected string element in '{label}.{key}'"
            ))
        })?;
        out.push(s.to_owned());
    }
    Ok(out)
}

/// Convenience helper marking an audit-only write event record from a
/// [`ConfigAssignment`].
#[must_use]
pub fn assignment_write_event(
    seq: u64,
    stage_id: &str,
    namelist: &str,
    assignment: &ConfigAssignment,
    kind: WriteKind,
    source: SourceLocation,
) -> WriteEvent {
    WriteEvent {
        seq,
        stage_id: stage_id.to_owned(),
        model_number: None,
        kind,
        namelist: namelist.to_ascii_lowercase(),
        key: assignment.name.clone(),
        subscript: assignment.subscript.clone(),
        old_value: None,
        value: ProvenanceValue::from(&assignment.value),
        source,
        reason: None,
        actor: Some(String::from("config_v1")),
        site_id: None,
        rolled_back: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inlist::config_intake::load_star_config;

    fn write_temp_config(tag: &str, body: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "spyres_config_v1_pre_copy_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spyres.toml");
        fs::write(&path, body).unwrap();
        (dir, path)
    }

    #[test]
    fn parse_stage_pre_copy_inline_and_aot_and_load_star_config() {
        let inline_body = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
handoff = "fresh"
pre_copy = [{ src = "standard_a.mod", dst = "a.mod" }, { src = "b.dat", dst = "c.dat" }]
"#;
        let (dir1, path1) = write_temp_config("inline", inline_body);
        let cfg1 = ConfigV1::load(&path1, &ConfigLoadOptions::default())
            .expect("inline pre_copy parses");
        let want = vec![
            StagePreCopyV1 {
                src: String::from("standard_a.mod"),
                dst: String::from("a.mod"),
            },
            StagePreCopyV1 {
                src: String::from("b.dat"),
                dst: String::from("c.dat"),
            },
        ];
        assert_eq!(cfg1.stages[0].pre_copy, want);
        let bundle = load_star_config(&path1, &ConfigLoadOptions::default())
            .expect("load_star_config threads pre_copy");
        assert_eq!(bundle.stages[0].pre_copy, want);
        let _ = fs::remove_dir_all(&dir1);

        let aot_body = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
handoff = "fresh"
[[stages.pre_copy]]
src = "standard_a.mod"
dst = "a.mod"
"#;
        let (dir2, path2) = write_temp_config("aot", aot_body);
        let cfg2 = ConfigV1::load(&path2, &ConfigLoadOptions::default())
            .expect("aot pre_copy parses");
        assert_eq!(cfg2.stages[0].pre_copy, want[..1]);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn parse_stage_pre_copy_rejects_invalid_entries() {
        let cases = [
            (
                "unknown_key",
                r#"pre_copy = [{ src = "a.mod", dst = "b.mod", extra = "z" }]"#,
                "unknown key 'extra'",
            ),
            (
                "missing_dst",
                r#"pre_copy = [{ src = "a.mod" }]"#,
                "missing required string",
            ),
            (
                "empty_src",
                r#"pre_copy = [{ src = "   ", dst = "b.mod" }]"#,
                "must be non-empty",
            ),
            (
                "non_table",
                r#"pre_copy = ["a.mod"]"#,
                "expected inline table",
            ),
        ];
        for (tag, line, needle) in cases {
            let body = format!(
                "schema = \"spyres-config/1\"\nmesa_release = \"26.4.1\"\n\
                 [run]\nsuite = \"star\"\nphysics = \"mesa-26.4.1\"\n\
                 [[stages]]\nname = \"stage_1\"\nhandoff = \"fresh\"\n{line}\n"
            );
            let (dir, path) = write_temp_config(tag, &body);
            let err = ConfigV1::load(&path, &ConfigLoadOptions::default())
                .expect_err("invalid pre_copy must fail validation");
            assert!(
                err.to_string().contains(needle),
                "{tag}: expected '{needle}' in '{err}'"
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
