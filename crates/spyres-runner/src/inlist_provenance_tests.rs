// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for direct-mode inlist load provenance and stage resets (`#2234`).

use std::collections::BTreeMap;
use std::fs;

use spyres_schema::run_record::JsonValue;
use spyres_star::inlist::config_intake::load_star_config;
use spyres_star::inlist::config_v1::ConfigLoadOptions;

use super::*;
use crate::provenance::{ProvenanceCollector, STAR_NAMELISTS};
use spyres_schema::provenance::WriteEvent;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_inlist_prov_{tag}_{}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, rel: &str, body: &str) {
        let path = self.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, body).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn log_of<'a>(
    logs: &'a [(String, ControlWriteLog)],
    namelist: &str,
) -> &'a ControlWriteLog {
    &logs.iter().find(|(n, _)| n == namelist).unwrap().1
}

#[test]
fn inlist_walk_records_lines_include_chain_and_skips_directives() {
    let tmp = TempDir::new("walk");
    tmp.write(
        "inlist",
        "&controls\n  read_extra_controls_inlist(1) = .true.\n  \
         extra_controls_inlist_name(1) = 'inlist_common'\n  \
         max_model_number = 10\n/\n",
    );
    tmp.write(
        "inlist_common",
        "&controls\n  mesh_delta_coeff = 0.8d0\n  max_model_number = 20\n/\n",
    );
    let logs =
        inlist_load_logs(&tmp.0, "inlist", "stage_1", &["controls"], None)
            .expect("walk succeeds");
    let evs = log_of(&logs, "controls").events();
    let got: Vec<(&str, Option<usize>, &str, Vec<String>)> = evs
        .iter()
        .map(|e| {
            (
                e.key.as_str(),
                e.source.line,
                e.source.file.as_str(),
                e.source.include_chain.clone(),
            )
        })
        .collect();
    let chain = vec![String::from("inlist:2 -> read_extra_controls_inlist(1)")];
    // A file's own assignments are read before its includes run, so the
    // included file's `max_model_number = 20` is the later write.
    assert_eq!(
        got,
        vec![
            ("max_model_number", Some(4), "inlist", Vec::new()),
            ("mesh_delta_coeff", Some(2), "inlist_common", chain.clone()),
            ("max_model_number", Some(3), "inlist_common", chain),
        ]
    );
    assert!(evs.iter().all(|e| e.kind == WriteKind::InlistAssignment
        && e.model_number.is_none()
        && e.actor.as_deref() == Some(INLIST_LOAD_ACTOR)));
}

#[test]
fn unsubscripted_array_assignment_is_named_by_its_first_element() {
    let tmp = TempDir::new("array_slot");
    tmp.write(
        "star/defaults/star_job.defaults",
        "      required_termination_code_string(:) = ''\n      \
         pgstar_flag = .false.\n",
    );
    tmp.write(
        "astero/defaults/astero_search.defaults",
        "      nl(:) = 0\n",
    );
    tmp.write(
        "inlist",
        "&star_job\n  required_termination_code_string = 'max_age'\n  \
         pgstar_flag = .true.\n  extras_lpar(2) = .true.\n  \
         extras_lpar = .false.\n/\n",
    );
    let mut defs = MesaDefaults::new(Some(tmp.0.clone()));
    let logs = inlist_load_logs(
        &tmp.0,
        "inlist",
        "stage_1",
        &["star_job"],
        Some(&mut defs),
    )
    .unwrap();
    let names: Vec<String> = log_of(&logs, "star_job")
        .events()
        .iter()
        .map(WriteEvent::qualified_key)
        .collect();
    // A declared array names its lower bound; an undeclared key written
    // with a subscript earlier in the walk names the lowest one written;
    // a scalar keeps its bare name.
    assert_eq!(
        names,
        [
            "star_job.required_termination_code_string(1)",
            "star_job.pgstar_flag",
            "star_job.extras_lpar(2)",
            "star_job.extras_lpar(2)",
        ]
    );
    assert!(defs.is_array("astero_search_controls", "nl"));
    assert!(!defs.is_array("star_job", "pgstar_flag"));
    assert_eq!(
        default_mesa_lower_bound("astero_search_controls", "nl", 0),
        0
    );
}

#[test]
fn inlist_walk_reads_only_the_requested_namelist() {
    let tmp = TempDir::new("sections");
    tmp.write(
        "inlist",
        "&star_job\n  read_extra_star_job_inlist(1) = .true.\n  \
         extra_star_job_inlist_name(1) = 'inlist_b'\n/\n\
         &eos\n/\n",
    );
    tmp.write(
        "inlist_b",
        "&star_job\n  pgstar_flag = .false.\n/\n&eos\n  use_FreeEOS = .false.\n/\n",
    );
    let logs = inlist_load_logs(
        &tmp.0,
        "inlist",
        "stage_1",
        &["star_job", "eos"],
        None,
    )
    .expect("walk succeeds");
    assert_eq!(log_of(&logs, "star_job").events().len(), 1);
    // `inlist_b` is reached only through `&star_job`, so its `&eos` block is
    // never read.
    assert_eq!(log_of(&logs, "eos").events().len(), 0);
}

#[test]
fn mesa_defaults_lookup_reads_scalars_arrays_and_dev_overrides() {
    let tmp = TempDir::new("defaults");
    tmp.write(
        "star/defaults/controls.defaults",
        "! doc\n      max_model_number = -1\n      x_ctrl(:) = 0d0\n      \
         x_ctrl(3) = 2d0\n",
    );
    tmp.write(
        "star/defaults/controls_dev.defaults",
        "      max_model_number = 7\n",
    );
    let mut defs = MesaDefaults::new(Some(tmp.0.clone()));
    let d = defs.lookup("controls", "MAX_MODEL_NUMBER", None).unwrap();
    assert!(matches!(d.value, ProvenanceValue::Int(7)));
    assert_eq!(d.file, "star/defaults/controls_dev.defaults");
    let x3 = defs.lookup("controls", "x_ctrl", Some("3")).unwrap();
    assert!(
        matches!(x3.value, ProvenanceValue::Float { value, .. } if value.to_bits() == 2.0_f64.to_bits())
    );
    let x1 = defs.lookup("controls", "x_ctrl", None).unwrap();
    assert!(
        matches!(x1.value, ProvenanceValue::Float { value, .. } if value.to_bits() == 0.0_f64.to_bits())
    );
    assert!(defs.lookup("controls", "no_such_key", None).is_err());
    assert!(MesaDefaults::new(None)
        .lookup("controls", "x", None)
        .is_err());
}

/// The per-namelist logs a stage's model carries before any load events:
/// the `__freeze_initial__` baseline, plus (when `runtime_write`) a runtime
/// `max_model_number` write like the one that exposed `#2234`.
fn model_logs(
    stage: &str,
    runtime_write: bool,
) -> Vec<(String, ControlWriteLog)> {
    STAR_NAMELISTS
        .iter()
        .map(|nl| {
            let suffix = if *nl == "star_job" { "job" } else { nl };
            let mut log = ControlWriteLog::new(stage);
            log.record_write(WriteRecord {
                kind: WriteKind::StageDefault,
                namelist: nl,
                key: "__freeze_initial__",
                subscript: None,
                old_value: None,
                value: ProvenanceValue::String(String::from("inlist")),
                model_number: None,
                source: SourceLocation::new("inlist", None, *nl),
                reason: Some("initial_freeze"),
                actor: Some("freeze_initial"),
                site_id: None,
            });
            if runtime_write && *nl == "controls" {
                log.record_write(WriteRecord {
                    kind: WriteKind::MesaInternalWrite,
                    namelist: nl,
                    key: "max_model_number",
                    subscript: None,
                    old_value: Some(ProvenanceValue::Int(1000)),
                    value: ProvenanceValue::Int(1234),
                    model_number: Some(3),
                    source: SourceLocation::new("unit test", None, *nl),
                    reason: None,
                    actor: None,
                    site_id: Some("test:site"),
                });
            }
            (format!("{stage}:{suffix}"), log)
        })
        .collect()
}

const STAGE_INLISTS: [(&str, &str); 3] = [
    (
        "inlist_zams",
        "&controls\n  read_extra_controls_inlist(1) = .true.\n  \
         extra_controls_inlist_name(1) = 'inlist_common'\n  \
         max_model_number = 1000\n  mesh_delta_coeff = 0.8d0\n/\n",
    ),
    (
        "inlist_he",
        "&controls\n  read_extra_controls_inlist(1) = .true.\n  \
         extra_controls_inlist_name(1) = 'inlist_common'\n  \
         max_model_number = 5000\n/\n",
    ),
    ("inlist_final", "&controls\n  max_model_number = 6000\n/\n"),
];

/// The `spyres-config/1` form of `STAGE_INLISTS`: each stage lists the
/// values its own inlist stack sets, as `spyres convert` writes them.
const STAGE_CONFIG: &str = r#"
schema = "spyres-config/1"
mesa_release = "26.4.1"
[run]
suite = "star"
physics = "mesa-26.4.1"
[[stages]]
name = "stage_1"
handoff = "fresh"
[stages.controls]
max_model_number = 1000
mesh_delta_coeff = 0.8
varcontrol_target = 1e-3
[[stages]]
name = "stage_2"
handoff = "fresh"
[stages.controls]
max_model_number = 5000
varcontrol_target = 1e-3
[[stages]]
name = "stage_3"
handoff = "fresh"
[stages.controls]
max_model_number = 6000
"#;

fn effective_values(
    collector: ProvenanceCollector,
) -> (BTreeMap<String, JsonValue>, Vec<JsonValue>) {
    let rec = collector.finish_suite("star", "synthetic");
    let eff = rec
        .provenance
        .iter()
        .map(|(k, e)| (k.clone(), e.effective_value.clone()))
        .collect();
    (eff, rec.errors)
}

#[test]
fn three_stage_direct_and_config_records_agree_on_effective_values() {
    let tmp = TempDir::new("three_stage");
    for (name, body) in STAGE_INLISTS {
        tmp.write(name, body);
    }
    tmp.write(
        "inlist_common",
        "&controls\n  varcontrol_target = 1d-3\n/\n",
    );
    tmp.write(
        "mesa/star/defaults/controls.defaults",
        "      max_model_number = -1\n      mesh_delta_coeff = 1d0\n      \
         varcontrol_target = 1d-4\n",
    );
    tmp.write("spyres.toml", STAGE_CONFIG);
    let defaults_root = tmp.0.join("mesa");

    let mut direct = ProvenanceCollector::with_defaults(MesaDefaults::new(
        Some(defaults_root.clone()),
    ));
    for (idx, (inlist, _)) in STAGE_INLISTS.iter().enumerate() {
        let stage = format!("stage_{}", idx + 1);
        let mut logs = model_logs(&stage, idx == 0);
        direct.add_inlist_load_events(
            &stage,
            &tmp.0,
            inlist,
            &STAR_NAMELISTS,
            "",
            &mut logs,
        );
        direct.push_stage(&stage, logs);
    }

    let bundle = load_star_config(
        &tmp.0.join("spyres.toml"),
        &ConfigLoadOptions::default(),
    )
    .expect("synthetic config loads");
    let mut config = ProvenanceCollector::with_defaults(MesaDefaults::new(
        Some(defaults_root),
    ));
    for (idx, st) in bundle.stages.iter().enumerate() {
        let stage = format!("stage_{}", idx + 1);
        let mut logs = model_logs(&stage, idx == 0);
        for (label, log) in &mut logs {
            let src = match label.rsplit(':').next().unwrap() {
                "controls" => st.controls.write_log(),
                "job" => st.job.write_log(),
                "eos" => st.eos_config.write_log(),
                _ => st.kap_config.write_log(),
            };
            log.prepend_events(src.events());
        }
        config.push_stage(&stage, logs);
    }

    let (d_eff, d_err) = effective_values(direct);
    let (c_eff, c_err) = effective_values(config);
    assert!(d_err.is_empty(), "{d_err:?}");
    assert!(c_err.is_empty(), "{c_err:?}");
    // Stage 3 ran with its own `max_model_number` (not the stage-1 runtime
    // value), and the stage-1 `mesh_delta_coeff` and stage-2
    // `varcontrol_target` returned to their `.defaults` values when stage 3
    // re-read the defaults.
    for eff in [&d_eff, &c_eff] {
        assert_eq!(eff["controls.max_model_number"], JsonValue::Int(6000));
        assert_eq!(
            eff["controls.mesh_delta_coeff"],
            JsonValue::FloatBits(1.0_f64.to_bits())
        );
        assert_eq!(
            eff["controls.varcontrol_target"],
            JsonValue::FloatBits(1.0e-4_f64.to_bits())
        );
    }
    let common: Vec<&String> =
        d_eff.keys().filter(|k| c_eff.contains_key(*k)).collect();
    assert!(common.len() >= 3, "{common:?}");
    for key in common {
        assert_eq!(d_eff[key], c_eff[key], "effective value of {key}");
    }
}

/// Adds a static inlist load of `controls.<key> = value` to stage logs.
fn load_control(
    logs: &mut [(String, ControlWriteLog)],
    key: &str,
    value: ProvenanceValue,
) {
    let (_, log) = logs
        .iter_mut()
        .find(|(label, _)| label.ends_with(":controls"))
        .unwrap();
    log.record_write(WriteRecord {
        kind: WriteKind::InlistAssignment,
        namelist: "controls",
        key,
        subscript: None,
        old_value: None,
        value,
        model_number: None,
        source: SourceLocation::new("inlist", Some(1), "controls"),
        reason: None,
        actor: Some(INLIST_LOAD_ACTOR),
        site_id: None,
    });
}

#[test]
fn stage_reset_errors_only_for_settings_keys_without_default() {
    let tmp = TempDir::new("reset_rules");
    tmp.write(
        "star/defaults/controls.defaults",
        "      dxdt_nuc_factor = 1\n",
    );
    let mut col = ProvenanceCollector::with_defaults(MesaDefaults::new(Some(
        tmp.0.clone(),
    )));
    // Stage 1 loads two controls and writes `max_model_number` (no default
    // here) only while running.
    let mut stage1 = model_logs("stage_1", true);
    load_control(&mut stage1, "mesh_delta_coeff", ProvenanceValue::float(0.8));
    load_control(&mut stage1, "dxdt_nuc_factor", ProvenanceValue::float(0.5));
    col.push_stage("stage_1", stage1);
    col.push_stage("stage_2", model_logs("stage_2", false));
    let (eff, errs) = effective_values(col);
    // A loaded control without a default is an error ...
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(
        format!("{:?}", errs[0]).contains("controls.mesh_delta_coeff"),
        "{errs:?}"
    );
    // ... a runtime-only key without one is engine state and is skipped ...
    assert_eq!(eff["controls.max_model_number"], JsonValue::Int(1234));
    // ... and the integer literal of a real control's default is a float.
    assert_eq!(
        eff["controls.dxdt_nuc_factor"],
        JsonValue::FloatBits(1.0_f64.to_bits())
    );
}

type Timeline = BTreeMap<(String, String), Vec<(Option<String>, String)>>;

/// Every assignment the walk records, per `(namelist, key)`, in read order.
fn walk_timeline(logs: &[(String, ControlWriteLog)]) -> Timeline {
    let mut out: Timeline = BTreeMap::new();
    for (nl, log) in logs {
        for ev in log.events() {
            out.entry((nl.clone(), ev.key.clone()))
                .or_default()
                .push((ev.subscript.clone(), format!("{:?}", ev.value)));
        }
    }
    out
}

/// The engine loader's chronological assignments, with the include
/// directives left out as the walk leaves them out.
fn engine_timeline(
    case_dir: &Path,
    entry: &str,
    namelists: &[&str],
) -> Option<Timeline> {
    let sections =
        InlistBundle::load_sections_in_case_dir(case_dir, entry).ok()?;
    let mut out = BTreeMap::new();
    for nl in namelists {
        let Some(sec) = sections.get(*nl) else {
            continue;
        };
        for key in sec.all_keys() {
            if is_include_key(nl, &key) {
                continue;
            }
            let seq: Vec<(Option<String>, String)> = sec
                .ordered_assignments(&key)
                .into_iter()
                .map(|(sub, v)| {
                    (
                        sub.map(str::to_owned),
                        format!("{:?}", ProvenanceValue::from(v)),
                    )
                })
                .collect();
            if !seq.is_empty() {
                out.insert(((*nl).to_owned(), key), seq);
            }
        }
    }
    Some(out)
}

#[test]
fn inlist_walk_matches_engine_loader() {
    let Some(root) = spyres_utils::require_mesa_test_input_path(
        "star/test_suite",
    )
    .and_then(|p| p.parent().and_then(Path::parent).map(Path::to_path_buf)) else {
        return;
    };
    let namelists = [
        "controls",
        "star_job",
        "eos",
        "kap",
        "binary_job",
        "binary_controls",
    ];
    let mut compared = 0_usize;
    for suite in ["star", "binary", "astero"] {
        let Ok(cases) = fs::read_dir(root.join(suite).join("test_suite"))
        else {
            continue;
        };
        for case in cases.flatten() {
            let case_dir = case.path();
            let Ok(files) = fs::read_dir(&case_dir) else {
                continue;
            };
            for f in files.flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if !name.starts_with("inlist") || !f.path().is_file() {
                    continue;
                }
                let Some(engine) =
                    engine_timeline(&case_dir, &name, &namelists)
                else {
                    continue;
                };
                let walk =
                    inlist_load_logs(&case_dir, &name, "s", &namelists, None)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{}: {name}: engine loads, walk fails: {e}",
                                case_dir.display()
                            )
                        });
                assert_eq!(
                    walk_timeline(&walk),
                    engine,
                    "{}: {name}",
                    case_dir.display()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 500, "compared only {compared} inlists");
}
