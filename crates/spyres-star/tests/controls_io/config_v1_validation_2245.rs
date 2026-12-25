// SPDX-License-Identifier: GPL-3.0-or-later
//! `spyres-config/1` validation errors (`#1827`, `#2245`).
//!
//! Each case changes one item of a valid configuration and expects the
//! explicit error that `docs/design/config-schema-v1.md` requires for it:
//! the fixed `schema` and `mesa_release` tags, the `[run]` enums
//! (§`[run]`), the `[inputs]`, `[extras]` and `[policy]` enums and the
//! no-wildcard `acknowledge` rule (§`[policy]`), the suite-scoped tables,
//! canonical lowercase keys and subscript syntax (§3), and the companion
//! `spyres-provenance/1` sidecar linked by `config_sha256` (§Provenance).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use spyres_schema::provenance::WriteKind;
use spyres_star::inlist::config_v1::{
    ConfigLoadOptions, ConfigV1, ConfigV1Error,
};
use spyres_utils::sha256::{compute_sha256_bytes, compute_sha256_file};

const HEAD: &str = r#"schema = "spyres-config/1"
mesa_release = "26.4.1"
"#;

const RUN: &str = r#"
[run]
suite = "star"
physics = "mesa-26.4.1"
arithmetic = "strict"
backend = "rust"
"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("spyres_cfg2245_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn load_text(dir: &Path, text: &str) -> Result<ConfigV1, ConfigV1Error> {
    let path = dir.join("spyres.toml");
    fs::write(&path, text).expect("write config");
    ConfigV1::load(&path, &ConfigLoadOptions::default())
}

fn message(e: &ConfigV1Error) -> String {
    match e {
        ConfigV1Error::Validation(m) | ConfigV1Error::Io(m) => m.clone(),
        other @ ConfigV1Error::UnportedFortranExtras { .. } => {
            format!("{other:?}")
        }
    }
}

#[test]
fn config_v1_minimal_valid_star_config_loads() {
    let dir = TempDir::new("ok");
    let cfg = load_text(&dir.0, &format!("{HEAD}{RUN}"))
        .expect("minimal config loads");
    assert_eq!(cfg.sidecar_entry_count(), 0);
    assert!(!cfg.sidecar_has_entry("", "controls", "initial_mass"));
}

/// `(case, configuration text, expected error fragment)`.
#[allow(clippy::too_many_lines)]
fn invalid_cases() -> Vec<(&'static str, String, &'static str)> {
    let run_with = |extra: &str| format!("{HEAD}{RUN}{extra}");
    let run_field = |line: &str| {
        format!(
            "{HEAD}\n[run]\nsuite = \"star\"\nphysics = \"mesa-26.4.1\"\n{line}\n"
        )
    };
    vec![
        (
            "schema tag",
            format!("schema = \"spyres-config/2\"\nmesa_release = \"26.4.1\"\n{RUN}"),
            "invalid config schema 'spyres-config/2'",
        ),
        (
            "mesa release tag",
            format!("schema = \"spyres-config/1\"\nmesa_release = \"26.4.0\"\n{RUN}"),
            "invalid mesa_release '26.4.0'",
        ),
        ("toml syntax", format!("{HEAD}[run\n"), "invalid TOML"),
        ("missing run table", HEAD.to_string(), "missing required table [run]"),
        (
            "suite enum",
            format!("{HEAD}\n[run]\nsuite = \"planet\"\nphysics = \"mesa-26.4.1\"\n"),
            "invalid run.suite 'planet'",
        ),
        (
            "suite type",
            format!("{HEAD}\n[run]\nsuite = 3\nphysics = \"mesa-26.4.1\"\n"),
            "expected string",
        ),
        (
            "physics enum",
            format!("{HEAD}\n[run]\nsuite = \"star\"\nphysics = \"spyres\"\n"),
            "invalid run.physics 'spyres'",
        ),
        ("arithmetic enum", run_field("arithmetic = \"loose\""), "invalid run.arithmetic 'loose'"),
        ("backend enum", run_field("backend = \"jax\""), "invalid run.backend 'jax'"),
        ("threads below one", run_field("threads = 0"), "run.threads must be >= 1, got 0"),
        ("threads type", run_field("threads = \"4\""), "expected integer"),
        ("negative seed", run_field("seed = -1"), "run.seed must be non-negative, got -1"),
        ("unknown run key", run_field("speed = \"fast\""), "unknown key 'speed' in [run]"),
        (
            "binary table in star suite",
            run_with("\n[binary.binary_controls]\nm1 = 1.0\n"),
            "[binary] table is forbidden when run.suite = 'star'",
        ),
        (
            "controls table in binary suite",
            format!(
                "{HEAD}\n[run]\nsuite = \"binary\"\nphysics = \"mesa-26.4.1\"\n\n[controls]\ninitial_mass = 1.0\n"
            ),
            "section [controls] is forbidden when run.suite = 'binary'",
        ),
        (
            "multi_stars in binary suite",
            format!(
                "{HEAD}\n[run]\nsuite = \"binary\"\nphysics = \"mesa-26.4.1\"\n\n[multi_stars.multi_stars_job]\nnum_stars = 2\n"
            ),
            "[multi_stars] table is forbidden when run.suite = 'binary'",
        ),
        (
            "multi_stars with top-level controls",
            run_with(
                "\n[controls]\ninitial_mass = 1.0\n\n[multi_stars.multi_stars_job]\nnum_stars = 2\n",
            ),
            "[multi_stars] forbids duplicate top-level [star_job] or [controls] tables",
        ),
        (
            "initial_state enum",
            run_with("\n[inputs]\ninitial_state = \"bogus\"\n"),
            "invalid inputs.initial_state 'bogus'",
        ),
        (
            "malformed input digest",
            run_with(
                "\n[inputs]\ninitial_state = \"model_file\"\nload_model = \"m.mod\"\n[inputs.sha256]\nload_model = \"xyz\"\n",
            ),
            "invalid SHA-256 hex digest for inputs.sha256.load_model: 'xyz'",
        ),
        (
            "extras language enum",
            run_with("\n[extras]\nlanguage = \"fortran\"\n"),
            "invalid extras.language 'fortran'",
        ),
        (
            "extras status enum",
            run_with("\n[extras]\nlanguage = \"rust\"\nstatus = \"weird\"\n"),
            "invalid extras.status 'weird'",
        ),
        (
            "policy mode enum",
            run_with("\n[policy]\nmode = \"lenient\"\n"),
            "invalid policy.mode 'lenient'",
        ),
        (
            "policy bare star wildcard",
            run_with("\n[policy]\nacknowledge = [\"*\"]\n"),
            "blanket wildcard policy.acknowledge entry rejected: '*'",
        ),
        (
            "policy class wildcard",
            run_with("\n[policy]\nacknowledge = [\"CFG-*\"]\n"),
            "blanket wildcard policy.acknowledge entry rejected",
        ),
        (
            "policy bare class token",
            run_with("\n[policy]\nacknowledge = [\"CFG-OVR\"]\n"),
            "blanket wildcard policy.acknowledge entry rejected",
        ),
        (
            "policy boolean type",
            run_with("\n[policy]\nquiet_warnings = \"yes\"\n"),
            "expected boolean at 'policy.quiet_warnings'",
        ),
        (
            "policy unknown key",
            run_with("\n[policy]\nloudness = 3\n"),
            "unknown key 'loudness' in [policy]",
        ),
        (
            "stages not tables",
            format!("{HEAD}stages = 1\n{RUN}"),
            "[[stages]] must be an array of TOML tables",
        ),
        (
            "stage handoff enum",
            run_with("\n[[stages]]\nname = \"s1\"\nhandoff = \"teleport\"\n"),
            ".handoff 'teleport'",
        ),
        (
            "uppercase control key",
            run_with("\n[controls]\nInitial_Mass = 1.0\n"),
            "key 'Initial_Mass' in [controls] must be canonical lowercase",
        ),
        (
            "unclosed subscript",
            run_with("\n[controls]\n\"overshoot_f(1\" = 0.01\n"),
            "malformed subscript key 'overshoot_f(1' in [controls]",
        ),
        (
            "whitespace in subscript",
            run_with("\n[controls]\n\"overshoot_f( 1)\" = 0.01\n"),
            "must be normalized without whitespace",
        ),
        (
            "reversed slice",
            run_with("\n[controls]\n\"overshoot_f(3:1)\" = 0.01\n"),
            "reversed slice '3:1' in 'overshoot_f(3:1)' ([controls])",
        ),
        (
            "bad slice lower bound",
            run_with("\n[controls]\n\"overshoot_f(a:2)\" = 0.01\n"),
            "invalid slice lower bound 'a' in 'overshoot_f(a:2)'",
        ),
        (
            "bad slice upper bound",
            run_with("\n[controls]\n\"overshoot_f(1:b)\" = 0.01\n"),
            "invalid slice upper bound 'b' in 'overshoot_f(1:b)'",
        ),
        (
            "bad subscript index",
            run_with("\n[controls]\n\"overshoot_f(x)\" = 0.01\n"),
            "invalid subscript index 'x' in 'overshoot_f(x)'",
        ),
        (
            "unknown MESA key",
            run_with("\n[controls]\nnot_a_mesa_control = 1\n"),
            "unknown MESA 26.4.1 key 'not_a_mesa_control' in [controls]",
        ),
        (
            "array value for scalar control",
            run_with("\n[controls]\ninitial_mass = [1.0, 2.0]\n"),
            "initial_mass",
        ),
        (
            "unknown top-level key",
            run_with("\n[planets]\nx = 1\n"),
            "planets",
        ),
    ]
}

#[test]
fn config_v1_rejects_each_schema_violation_with_its_documented_error() {
    let dir = TempDir::new("bad");
    let mut failures = Vec::new();
    for (case, text, want) in invalid_cases() {
        match load_text(&dir.0, &text) {
            Ok(_) => failures.push(format!("{case}: loaded")),
            Err(e) => {
                let got = message(&e);
                if !got.contains(want) {
                    failures
                        .push(format!("{case}: got `{got}`, want `{want}`"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn config_v1_input_digest_without_path_or_file_is_an_error() {
    let dir = TempDir::new("inputs");
    let digest = compute_sha256_bytes(b"payload");
    let orphan = format!(
        "{HEAD}{RUN}\n[inputs]\ninitial_state = \"zams\"\n[inputs.sha256]\nload_model = \"{digest}\"\n"
    );
    let err = load_text(&dir.0, &orphan).expect_err("digest without a path");
    assert!(
        message(&err).contains(
            "inputs.sha256.load_model has no corresponding inputs.load_model path"
        ),
        "{err:?}"
    );
    let missing = format!(
        "{HEAD}{RUN}\n[inputs]\ninitial_state = \"model_file\"\nload_model = \"absent.mod\"\n[inputs.sha256]\nload_model = \"{digest}\"\n"
    );
    let err = load_text(&dir.0, &missing).expect_err("missing input file");
    assert!(
        matches!(&err, ConfigV1Error::Io(m) if m.contains("missing input file")
            && m.contains("inputs.load_model")),
        "{err:?}"
    );
}

#[test]
fn config_v1_missing_config_file_is_an_io_error() {
    let dir = TempDir::new("nofile");
    let err = ConfigV1::load(
        &dir.0.join("absent.toml"),
        &ConfigLoadOptions::default(),
    )
    .expect_err("absent file");
    assert!(
        matches!(&err, ConfigV1Error::Io(m) if m.starts_with("failed to read config")),
        "{err:?}"
    );
}

fn write_config_and_sidecar(
    dir: &Path,
    config: &str,
    sidecar: impl FnOnce(&str) -> String,
) -> PathBuf {
    let path = dir.join("spyres.toml");
    fs::write(&path, config).expect("write config");
    let sha = compute_sha256_file(&path).expect("hash config");
    fs::write(dir.join("spyres.provenance.toml"), sidecar(&sha))
        .expect("write sidecar");
    path
}

#[test]
fn config_v1_sidecar_entries_supply_origins_and_bad_sidecars_are_errors() {
    let dir = TempDir::new("sidecar");
    let config = format!(
        "{HEAD}{RUN}\n[policy]\nmode = \"strict\"\n\n[controls]\nmesh_delta_coeff = 0.5\n"
    );
    let path = write_config_and_sidecar(&dir.0, &config, |sha| {
        format!(
            r#"schema = "spyres-provenance/1"
config_file = "spyres.toml"
config_sha256 = "{sha}"

[[entries]]
stage = "start"
namelist = "controls"
key = "mesh_delta_coeff"

  [[entries.history]]
  kind = "InlistAssignment"
  file = "inlist_common"
  line = 88

  [[entries.history]]
  kind = "ExplicitOverride"
  file = "inlist_project"
  line = 31
  include_chain = ["inlist_project:12 -> read_extra_controls_inlist(1)"]

[[entries]]
namelist = "star_job"
key = "pgstar_flag"

  [[entries.history]]
  kind = "MesaDefault"
  file = "star_job.defaults"
"#
        )
    });
    let cfg = ConfigV1::load(&path, &ConfigLoadOptions::default())
        .expect("config with matching sidecar loads");
    assert_eq!(cfg.sidecar_entry_count(), 2);
    assert!(cfg.sidecar_has_entry("start", "CONTROLS", "Mesh_Delta_Coeff"));
    assert!(cfg.sidecar_has_entry("any_stage", "star_job", "pgstar_flag"));
    assert!(!cfg.sidecar_has_entry("start", "controls", "initial_mass"));
    // The last history entry is the effective origin.
    let (kind, loc) = cfg.resolve_origin(
        "start",
        "controls",
        "mesh_delta_coeff",
        None,
        false,
        "controls",
    );
    assert_eq!(kind, WriteKind::ExplicitOverride);
    assert_eq!(loc.file, "inlist_project");
    assert_eq!(loc.line, Some(31));
    assert_eq!(loc.namelist, "controls");
    assert_eq!(
        loc.include_chain,
        ["inlist_project:12 -> read_extra_controls_inlist(1)"]
    );
    // A stage-less entry applies to every stage.
    let (kind, loc) =
        cfg.resolve_origin("s2", "star_job", "pgstar_flag", None, true, "");
    assert_eq!(kind, WriteKind::MesaDefault);
    assert_eq!(loc.file, "star_job.defaults");
    assert_eq!(loc.line, None);

    // Under policy.mode = "strict" a sidecar of another config is refused.
    let stale = write_config_and_sidecar(&dir.0, &config, |_| {
        format!(
            "schema = \"spyres-provenance/1\"\nconfig_sha256 = \"{}\"\n",
            compute_sha256_bytes(b"another config")
        )
    });
    let err = ConfigV1::load(&stale, &ConfigLoadOptions::default())
        .expect_err("stale sidecar under strict policy");
    assert!(
        message(&err).contains("does not match config digest"),
        "{err:?}"
    );

    let wrong_schema = write_config_and_sidecar(&dir.0, &config, |sha| {
        format!("schema = \"spyres-provenance/0\"\nconfig_sha256 = \"{sha}\"\n")
    });
    let err = ConfigV1::load(&wrong_schema, &ConfigLoadOptions::default())
        .expect_err("wrong sidecar schema");
    assert!(
        message(&err)
            .contains("invalid provenance schema 'spyres-provenance/0'"),
        "{err:?}"
    );

    let broken = write_config_and_sidecar(&dir.0, &config, |_| {
        String::from("schema = [\n")
    });
    let err = ConfigV1::load(&broken, &ConfigLoadOptions::default())
        .expect_err("sidecar TOML syntax");
    assert!(
        message(&err).contains("invalid TOML in provenance sidecar"),
        "{err:?}"
    );
}
