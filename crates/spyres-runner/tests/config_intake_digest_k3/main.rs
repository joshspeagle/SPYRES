// SPDX-License-Identifier: GPL-3.0-or-later
//! Dynamic 106-case bit-for-bit resolved-controls digest check (`#1827`).
//!
//! Reads `benchmarks/history_harness/case_manifest.toml` dynamically at
//! runtime so zero test-case names appear under `crates/spyres-*`.
//! Expects `MESA_DIR` and `SPYRES_K3_CONFIG_DIR` (populated by
//! `tests/migrate/test_config_intake_k3.py` via `spyres convert`).

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_astero::inlist::config_intake::load_astero_config_for_audit;
use spyres_astero::inlist::controls::AsteroSearchControls;
use spyres_astero::inlist::digest::{
    diff_astero_controls, digest_astero_controls,
};
use spyres_astero::inlist::parser::parse_astero_search_controls_with_options;
use spyres_astero::search::driver::AsteroCaseHooks;
use spyres_binary::inlist::config_intake::load_binary_config_for_audit;
use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::inlist::digest::{
    diff_binary_controls, digest_binary_controls,
};
use spyres_binary::step::extras::DefaultBinaryExtras;
use spyres_binary::step::session::BinaryLogsOptions;
use spyres_const::{MixingType, RSUN};
use spyres_runner::{
    run_astero_config_with_run_record,
    run_astero_test_suite_case_with_run_record,
    run_binary_config_with_run_record,
    run_binary_test_suite_case_with_run_record,
    run_star_config_with_run_record, run_test_suite_case_with_run_record,
    TempCaseStaging,
};
use spyres_star::controls::digest::{
    diff_star_bundle_controls, digest_star_bundle_controls,
};
use spyres_star::controls::StarError;
use spyres_star::init::rn_parser::{
    parse_rn_stages, parse_rn_stages_with_multi_stars, RnStage,
};
use spyres_star::inlist::config_intake::load_star_config_for_audit;
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{DefaultStarExtras, StarLogsOptions};
use spyres_star::io::report::surface_avg_x_slot;
use spyres_star::star_get_history_output;
use spyres_star::state::model::StarModel;
use spyres_utils::sha256::compute_sha256_bytes;

fn parse_manifest_cases(manifest_path: &Path) -> Vec<(String, String)> {
    let text = fs::read_to_string(manifest_path).expect("read case manifest");
    let mut out = Vec::new();
    let mut in_case = false;
    let mut suite: Option<String> = None;
    let mut case_name: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line == "[[cases]]" {
            if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
                out.push((s, c));
            }
            in_case = true;
            continue;
        }
        if line.starts_with('[') {
            if in_case {
                if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
                    out.push((s, c));
                }
                in_case = false;
            }
            continue;
        }
        if !in_case {
            continue;
        }
        if let Some(rest) = line.strip_prefix("suite =") {
            suite = Some(rest.trim().trim_matches('"').to_owned());
        } else if let Some(rest) = line.strip_prefix("case =") {
            case_name = Some(rest.trim().trim_matches('"').to_owned());
        }
    }
    if let (Some(s), Some(c)) = (suite.take(), case_name.take()) {
        out.push((s, c));
    }
    out
}

fn collect_star_inlists(case_dir: &Path) -> Vec<String> {
    if case_dir.join("rn").is_file() {
        if let Ok(stages) = parse_rn_stages(case_dir, false) {
            let names: Vec<String> = stages
                .into_iter()
                .filter_map(|st| match st {
                    RnStage::DoOne { inlist, .. } => Some(inlist),
                    RnStage::CopyCheckpoint { .. } => None,
                })
                .collect();
            if !names.is_empty() {
                return names;
            }
        }
    }
    vec![String::from("inlist")]
}

fn compare_star_pair(
    label: &str,
    direct: &InlistBundle,
    stage: &spyres_star::inlist::config_intake::StarConfigStage,
    mismatches: &mut Vec<String>,
) {
    let d_in = digest_star_bundle_controls(
        &direct.job,
        &direct.controls,
        &direct.eos_config,
        &direct.kap_config,
    );
    let d_cfg = digest_star_bundle_controls(
        &stage.job,
        &stage.controls,
        &stage.eos_config,
        &stage.kap_config,
    );
    if d_in != d_cfg {
        let diffs = diff_star_bundle_controls(
            &direct.job,
            &direct.controls,
            &direct.eos_config,
            &direct.kap_config,
            &stage.job,
            &stage.controls,
            &stage.eos_config,
            &stage.kap_config,
        );
        for (field, lv, rv) in diffs {
            mismatches
                .push(format!("{label}: {field} inlist={lv} config={rv}"));
        }
    }
}

fn check_star_case(
    suite: &str,
    case_name: &str,
    case_dir: &Path,
    cfg_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    inlist_opts: InlistLoadOptions,
    mismatches: &mut Vec<String>,
) -> usize {
    let loaded = match load_star_config_for_audit(cfg_path, cfg_opts) {
        Ok(v) => v,
        Err(e) => {
            mismatches.push(format!(
                "{suite}/{case_name}: load_star_config failed: {e}"
            ));
            return 0;
        }
    };
    let mut checked = 0usize;
    if let Some(ref ms) = loaded.multi_stars {
        let (_, maybe_job) = parse_rn_stages_with_multi_stars(case_dir, false)
            .unwrap_or_else(|e| {
                panic!(
                    "{suite}/{case_name} parse_rn_stages_with_multi_stars: {e}"
                )
            });
        let ms_job = maybe_job.unwrap_or_else(|| {
            panic!("{suite}/{case_name}: missing multi_stars_job in rn")
        });
        assert_eq!(
            ms_job.inlist_names.len(),
            ms.stars.len(),
            "{suite}/{case_name}: multi_stars count mismatch"
        );
        for (idx, star_stage) in ms.stars.iter().enumerate() {
            let inlist_name = &ms_job.inlist_names[idx];
            let direct = InlistBundle::from_file_in_case_dir_with_options(
                case_dir,
                inlist_name,
                inlist_opts,
            )
            .unwrap_or_else(|e| {
                panic!("{suite}/{case_name} {inlist_name}: {e}")
            });
            compare_star_pair(
                &format!("{suite}/{case_name}/{}", star_stage.name),
                &direct,
                star_stage,
                mismatches,
            );
            checked += 1;
        }
        return checked;
    }
    let inlists = collect_star_inlists(case_dir);
    if inlists.len() != loaded.stages.len() {
        mismatches.push(format!(
            "{suite}/{case_name}: stage count inlist={} config={}",
            inlists.len(),
            loaded.stages.len()
        ));
        return 0;
    }
    for (inlist_name, stage) in inlists.iter().zip(loaded.stages.iter()) {
        let direct = InlistBundle::from_file_in_case_dir_with_options(
            case_dir,
            inlist_name,
            inlist_opts,
        )
        .unwrap_or_else(|e| panic!("{suite}/{case_name} {inlist_name}: {e}"));
        compare_star_pair(
            &format!("{suite}/{case_name}/{}", stage.name),
            &direct,
            stage,
            mismatches,
        );
        checked += 1;
    }
    checked
}

fn check_binary_case(
    suite: &str,
    case_name: &str,
    case_dir: &Path,
    cfg_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    inlist_opts: InlistLoadOptions,
    mismatches: &mut Vec<String>,
) -> (usize, usize) {
    let loaded = match load_binary_config_for_audit(cfg_path, cfg_opts) {
        Ok(v) => v,
        Err(e) => {
            mismatches.push(format!(
                "{suite}/{case_name}: load_binary_config failed: {e}"
            ));
            return (0, 0);
        }
    };
    let direct_b =
        BinaryInlistControls::from_case_dir_with_options(case_dir, inlist_opts)
            .unwrap_or_else(|e| panic!("{suite}/{case_name} binary: {e}"));
    let db_in = digest_binary_controls(&direct_b);
    let db_cfg = digest_binary_controls(&loaded.controls);
    if db_in != db_cfg {
        for (field, lv, rv) in diff_binary_controls(&direct_b, &loaded.controls)
        {
            mismatches.push(format!(
                "{suite}/{case_name}/binary: {field} inlist={lv} config={rv}"
            ));
        }
    }
    let mut comp_checked = 0usize;
    for (comp_idx, stage) in
        [&loaded.star1, &loaded.star2].into_iter().enumerate()
    {
        let inlist_name = &direct_b.inlist_names[comp_idx];
        if InlistBundle::resolve_inlist_path(case_dir, inlist_name).is_none() {
            continue;
        }
        let direct_s = InlistBundle::from_file_in_case_dir_with_options(
            case_dir,
            inlist_name,
            inlist_opts,
        )
        .unwrap_or_else(|e| panic!("{suite}/{case_name} {inlist_name}: {e}"));
        compare_star_pair(
            &format!("{suite}/{case_name}/star{}", comp_idx + 1),
            &direct_s,
            stage,
            mismatches,
        );
        comp_checked += 1;
    }
    (1, comp_checked)
}

fn check_astero_case(
    suite: &str,
    case_name: &str,
    case_dir: &Path,
    cfg_path: &Path,
    cfg_opts: &ConfigLoadOptions,
    inlist_opts: InlistLoadOptions,
    mismatches: &mut Vec<String>,
) -> usize {
    let loaded = match load_astero_config_for_audit(cfg_path, cfg_opts) {
        Ok(v) => v,
        Err(e) => {
            mismatches.push(format!(
                "{suite}/{case_name}: load_astero_config failed: {e}"
            ));
            return 0;
        }
    };
    let direct_a =
        parse_astero_search_controls_with_options(case_dir, inlist_opts)
            .unwrap_or_else(|e| panic!("{suite}/{case_name} astero: {e}"));
    let da_in = digest_astero_controls(&direct_a);
    let da_cfg = digest_astero_controls(&loaded.astero_controls);
    if da_in != da_cfg {
        for (field, lv, rv) in
            diff_astero_controls(&direct_a, &loaded.astero_controls)
        {
            mismatches.push(format!(
                "{suite}/{case_name}/astero: {field} inlist={lv} config={rv}"
            ));
        }
    }
    let inlists = collect_star_inlists(case_dir);
    assert_eq!(
        inlists.len(),
        1,
        "{suite}/{case_name}: expected single star inlist in rn, got {inlists:?}"
    );
    let direct_s = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        &inlists[0],
        inlist_opts,
    )
    .unwrap_or_else(|e| panic!("{suite}/{case_name} {}: {e}", inlists[0]));
    compare_star_pair(
        &format!("{suite}/{case_name}/star"),
        &direct_s,
        &loaded.star,
        mismatches,
    );
    1
}

#[test]
fn k3_manifest_lists_106_cases_across_all_three_suites() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root");
    let manifest_path =
        repo_root.join("benchmarks/history_harness/case_manifest.toml");
    let cases = parse_manifest_cases(&manifest_path);
    assert_eq!(cases.len(), 106, "expected 106 manifest cases");
    let star = cases.iter().filter(|(s, _)| s == "star").count();
    let binary = cases.iter().filter(|(s, _)| s == "binary").count();
    let astero = cases.iter().filter(|(s, _)| s == "astero").count();
    assert_eq!(star, 90, "expected 90 star cases");
    assert_eq!(binary, 8, "expected 8 binary cases");
    assert_eq!(astero, 8, "expected 8 astero cases");
}

#[test]
#[ignore = "driven by tests/migrate/test_config_intake_k3.py with SPYRES_K3_CONFIG_DIR"]
fn k3_digest_matches_direct_inlist_across_all_106_manifest_cases() {
    let cfg_root = PathBuf::from(env::var_os("SPYRES_K3_CONFIG_DIR").expect(
        "SPYRES_K3_CONFIG_DIR must be set (run via tests/migrate/test_config_intake_k3.py)",
    ));
    let mesa_dir = PathBuf::from(
        env::var_os("MESA_DIR").expect("MESA_DIR must be set for K3 digest"),
    );
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root");
    let manifest_path =
        repo_root.join("benchmarks/history_harness/case_manifest.toml");
    let cases = parse_manifest_cases(&manifest_path);
    assert_eq!(cases.len(), 106, "expected 106 manifest cases");

    let inlist_opts = InlistLoadOptions {
        allow_unsupported_controls: true,
        resolution_factor: None,
    };
    let mut mismatches: Vec<String> = Vec::new();
    let mut star_stages_checked = 0usize;
    let mut binary_cases_checked = 0usize;
    let mut binary_components_checked = 0usize;
    let mut astero_cases_checked = 0usize;

    for (suite, case_name) in &cases {
        let case_dir = mesa_dir.join(suite).join("test_suite").join(case_name);
        let cfg_path = cfg_root
            .join(format!("{suite}__{case_name}"))
            .join("spyres.toml");
        let cfg_opts = ConfigLoadOptions {
            inputs_base_dir: Some(case_dir.clone()),
            verify_input_files: true,
            allow_unsupported_controls: true,
            resolution_factor: None,
            audit_allow_unported_extras: true,
        };

        match suite.as_str() {
            "star" => {
                star_stages_checked += check_star_case(
                    suite,
                    case_name,
                    &case_dir,
                    &cfg_path,
                    &cfg_opts,
                    inlist_opts,
                    &mut mismatches,
                );
            }
            "binary" => {
                let (b, c) = check_binary_case(
                    suite,
                    case_name,
                    &case_dir,
                    &cfg_path,
                    &cfg_opts,
                    inlist_opts,
                    &mut mismatches,
                );
                binary_cases_checked += b;
                binary_components_checked += c;
            }
            "astero" => {
                astero_cases_checked += check_astero_case(
                    suite,
                    case_name,
                    &case_dir,
                    &cfg_path,
                    &cfg_opts,
                    inlist_opts,
                    &mut mismatches,
                );
            }
            other => panic!("unexpected suite '{other}'"),
        }
    }

    eprintln!(
        "K3 digest summary: star_stages={star_stages_checked}, \
         binary_cases={binary_cases_checked}, \
         binary_components={binary_components_checked}, \
         astero_cases={astero_cases_checked}, mismatches={}",
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "found {} K3 digest mismatch(es):\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

fn find_history_file(out_root: &Path, filename: &str) -> PathBuf {
    let direct = out_root.join(filename);
    if direct.is_file() {
        return direct;
    }
    let logs = out_root.join("LOGS").join(filename);
    if logs.is_file() {
        return logs;
    }
    let tracks = out_root.join("tracks");
    if tracks.is_dir() {
        let mut candidates: Vec<PathBuf> = fs::read_dir(&tracks)
            .expect("read tracks dir")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(filename))
            })
            .collect();
        candidates.sort();
        if let Some(last) = candidates.pop() {
            return last;
        }
    }
    panic!("missing {filename} under {}", out_root.display());
}

fn assert_live_history_match(
    suite: &str,
    steps_inlist: usize,
    steps_config: usize,
    inlist_out: &Path,
    config_out: &Path,
    filename: &str,
) {
    assert_eq!(
        steps_inlist, steps_config,
        "{suite}: step count mismatch inlist={steps_inlist} config={steps_config}"
    );
    let in_path = find_history_file(inlist_out, filename);
    let cfg_path = find_history_file(config_out, filename);
    let in_bytes = fs::read(&in_path).expect("read inlist history");
    let cfg_bytes = fs::read(&cfg_path).expect("read config history");
    assert_ne!(in_bytes, Vec::<u8>::new(), "{suite}: empty history file");
    assert_eq!(
        in_bytes,
        cfg_bytes,
        "{suite}: history byte mismatch between {} and {}",
        in_path.display(),
        cfg_path.display()
    );
    let sha = compute_sha256_bytes(&cfg_bytes);
    eprintln!(
        "K3 live {suite}: steps={steps_config}, history_file={filename}, \
         history_bytes={}, sha256={sha}",
        cfg_bytes.len()
    );
}

fn live_star_check(
    out_root: &Path,
    max_steps: Option<usize>,
    inlist_opts: InlistLoadOptions,
) {
    let star_case =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_STAR_CASE_DIR").unwrap());
    let star_cfg =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_STAR_CONFIG").unwrap());
    let star_stub =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_STAR_STUB_CONFIG").unwrap());
    let star_stub_out = out_root.join("star_stub_out");
    let star_cfg_opts = ConfigLoadOptions {
        inputs_base_dir: Some(star_case.clone()),
        verify_input_files: true,
        allow_unsupported_controls: true,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let err = run_star_config_with_run_record(
        &star_stub,
        &star_cfg_opts,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&star_stub_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        &mut DefaultStarExtras,
    )
    .expect_err("star stub config must fail closed");
    assert!(err.to_string().contains("unmigrated"), "{err}");
    assert!(!star_stub_out.join("run_record.json").exists());

    let star_in_out = out_root.join("star_inlist");
    let star_cfg_out = out_root.join("star_config");
    let (s_rep_in, _s_rec_in) = run_test_suite_case_with_run_record(
        &star_case,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&star_in_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        inlist_opts,
        &mut DefaultStarExtras,
    )
    .expect("star direct inlist run");
    let (s_rep_cfg, _s_rec_cfg) = run_star_config_with_run_record(
        &star_cfg,
        &star_cfg_opts,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&star_cfg_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        &mut DefaultStarExtras,
    )
    .expect("star config run");
    assert_live_history_match(
        "star",
        s_rep_in.total_steps,
        s_rep_cfg.total_steps,
        &star_in_out,
        &star_cfg_out,
        "history.data",
    );
}

fn live_binary_check(
    out_root: &Path,
    max_steps: Option<usize>,
    inlist_opts: InlistLoadOptions,
) {
    let bin_case =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_BINARY_CASE_DIR").unwrap());
    let bin_cfg =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_BINARY_CONFIG").unwrap());
    let bin_stub = PathBuf::from(
        env::var_os("SPYRES_K3_LIVE_BINARY_STUB_CONFIG").unwrap(),
    );
    let bin_stub_out = out_root.join("binary_stub_out");
    let bin_stub_opts = ConfigLoadOptions {
        inputs_base_dir: Some(bin_case.clone()),
        verify_input_files: true,
        allow_unsupported_controls: true,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let err = run_binary_config_with_run_record(
        &bin_stub,
        &bin_stub_opts,
        max_steps,
        BinaryLogsOptions {
            output_root: Some(&bin_stub_out),
            explicit_binary_history_file: None,
            history_interval_override: Some(1),
            write_star_logs: false,
        },
        &mut DefaultBinaryExtras,
    )
    .expect_err("binary stub config must fail closed");
    assert!(err.to_string().contains("unmigrated"), "{err}");
    assert!(!bin_stub_out.join("run_record.json").exists());

    let bin_stage_in =
        TempCaseStaging::new_temp_copy(&bin_case).expect("stage binary inlist");
    let bin_stage_cfg =
        TempCaseStaging::new_temp_copy(&bin_case).expect("stage binary config");
    let bin_in_out = out_root.join("binary_inlist");
    let bin_cfg_out = out_root.join("binary_config");
    let (b_rep_in, _b_rec_in) = run_binary_test_suite_case_with_run_record(
        bin_stage_in.staged_dir.as_path(),
        max_steps,
        BinaryLogsOptions {
            output_root: Some(&bin_in_out),
            explicit_binary_history_file: None,
            history_interval_override: Some(1),
            write_star_logs: false,
        },
        inlist_opts,
        &mut DefaultBinaryExtras,
    )
    .expect("binary direct inlist run");
    let bin_cfg_opts = ConfigLoadOptions {
        inputs_base_dir: Some(bin_stage_cfg.staged_dir.clone()),
        verify_input_files: true,
        allow_unsupported_controls: true,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let (b_rep_cfg, _b_rec_cfg) = run_binary_config_with_run_record(
        &bin_cfg,
        &bin_cfg_opts,
        max_steps,
        BinaryLogsOptions {
            output_root: Some(&bin_cfg_out),
            explicit_binary_history_file: None,
            history_interval_override: Some(1),
            write_star_logs: false,
        },
        &mut DefaultBinaryExtras,
    )
    .expect("binary config run");
    assert_live_history_match(
        "binary",
        b_rep_in.total_steps,
        b_rep_cfg.total_steps,
        &bin_in_out,
        &bin_cfg_out,
        "binary_history.data",
    );
}

struct MinimalAsteroSetParam;

impl AsteroCaseHooks for MinimalAsteroSetParam {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        let (job, c) = (&mut bundle.job, &mut bundle.controls);
        match name {
            "initial_mass" => {
                job.new_mass = val;
                job.relax_initial_mass = true;
                c.initial_mass = val;
            }
            "initial_Y" => {
                job.initial_he3 = ctrl.y_frac_he3 * val;
                job.initial_he4 = val - job.initial_he3;
                job.set_uniform_initial_composition = true;
            }
            "initial_FeH" => {
                let z_div_x = ctrl.z_div_x_solar * spyres_math::exp10(val);
                let x = if ctrl.y_depends_on_z {
                    let cc = 1.0 + z_div_x * (1.0 + ctrl.dydz);
                    let x = (1.0 - ctrl.y0) / cc;
                    let y = (ctrl.y0 + z_div_x * (ctrl.dydz + ctrl.y0)) / cc;
                    job.initial_he3 = ctrl.y_frac_he3 * y;
                    job.initial_he4 = y - job.initial_he3;
                    x
                } else {
                    let y = job.initial_he3 / ctrl.y_frac_he3;
                    (1.0 - y) / (1.0 + z_div_x)
                };
                job.initial_h1 = x;
                job.initial_h2 = 0.0;
                job.set_uniform_initial_composition = true;
            }
            "alpha" => c.mixing_length_alpha = val,
            "f_ov" => {
                let ov = &mut c.mix_wind.overshoot_sets[0];
                let on = val > 0.0;
                let any = |b: bool| String::from(if b { "any" } else { "" });
                ov.scheme = String::from(if on { "exponential" } else { "" });
                (ov.zone_type, ov.zone_loc, ov.bdy_loc) =
                    (any(on), any(on), any(on));
                (ov.f, ov.f0) = if on {
                    (val, ctrl.f0_ov_div_f_ov * val)
                } else {
                    (0.0, 0.0)
                };
            }
            other => {
                return Err(StarError::InvalidInput(format!(
                    "unexpected set_param key '{other}'"
                )));
            }
        }
        Ok(())
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        let slot = |iso: &str| {
            model
                .iso_names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(iso))
        };
        let x = surface_avg_x_slot(model, slot("h1")).max(1.0e-10);
        let y = surface_avg_x_slot(model, slot("he3"))
            + surface_avg_x_slot(model, slot("he4"));
        let z = (1.0 - x - y).clamp(1.0e-99, 1.0);
        Ok(match name {
            "M_H" => spyres_math::log10(z / x / ctrl.z_div_x_solar),
            "surface_Z_div_X" => z / x,
            "surface_He" => y,
            "Rcz" => {
                let conv = MixingType::ConvectiveMixing;
                let found = (0..model.nz - 1).find(|&i| {
                    model.mixing_type[i + 1] != conv
                        && model.mixing_type[i] == conv
                        && model.r[i + 1] > 0.25 * RSUN
                        && model.r[i] < 0.9 * RSUN
                });
                let Some(i) = found else {
                    return Err(StarError::InvalidInput(String::from(
                        "set_constraint_value('Rcz'): val left unset",
                    )));
                };
                model.r[i] / RSUN
            }
            _ => star_get_history_output(model, name)?,
        })
    }
}

fn live_astero_check(
    out_root: &Path,
    max_steps: Option<usize>,
    inlist_opts: InlistLoadOptions,
) {
    let ast_case =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_ASTERO_CASE_DIR").unwrap());
    let ast_cfg =
        PathBuf::from(env::var_os("SPYRES_K3_LIVE_ASTERO_CONFIG").unwrap());
    let ast_stub = PathBuf::from(
        env::var_os("SPYRES_K3_LIVE_ASTERO_STUB_CONFIG").unwrap(),
    );
    let ast_stub_out = out_root.join("astero_stub_out");
    let ast_cfg_opts = ConfigLoadOptions {
        inputs_base_dir: Some(ast_case.clone()),
        verify_input_files: true,
        allow_unsupported_controls: true,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let err = run_astero_config_with_run_record(
        &ast_stub,
        &ast_cfg_opts,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&ast_stub_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        None,
        None,
    )
    .expect_err("astero stub config must fail closed");
    assert!(err.to_string().contains("unmigrated"), "{err}");
    assert!(!ast_stub_out.join("run_record.json").exists());

    let ast_in_out = out_root.join("astero_inlist");
    let ast_cfg_out = out_root.join("astero_config");
    let mut hooks_in = MinimalAsteroSetParam;
    let mut hooks_cfg = MinimalAsteroSetParam;
    let (a_rep_in, _a_rec_in) = run_astero_test_suite_case_with_run_record(
        &ast_case,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&ast_in_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        inlist_opts,
        Some(&mut hooks_in),
        None,
    )
    .expect("astero direct inlist run");
    let (a_rep_cfg, _a_rec_cfg) = run_astero_config_with_run_record(
        &ast_cfg,
        &ast_cfg_opts,
        true,
        max_steps,
        false,
        StarLogsOptions {
            output_root: Some(&ast_cfg_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
        },
        Some(&mut hooks_cfg),
        None,
    )
    .expect("astero config run");
    assert_live_history_match(
        "astero",
        a_rep_in.total_steps,
        a_rep_cfg.total_steps,
        &ast_in_out,
        &ast_cfg_out,
        "history.data",
    );
}

#[test]
#[ignore = "driven by tests/migrate/test_config_intake_k3.py with SPYRES_K3_LIVE_OUT_DIR"]
fn k3_live_three_suite_byte_identity_and_fail_closed() {
    let out_root = PathBuf::from(env::var_os("SPYRES_K3_LIVE_OUT_DIR").expect(
        "SPYRES_K3_LIVE_OUT_DIR must be set (run via tests/migrate/test_config_intake_k3.py)",
    ));
    fs::create_dir_all(&out_root).expect("create live out root");
    let max_steps = Some(2usize);
    let inlist_opts = InlistLoadOptions {
        allow_unsupported_controls: true,
        resolution_factor: None,
    };
    live_star_check(&out_root, max_steps, inlist_opts);
    live_binary_check(&out_root, max_steps, inlist_opts);
    live_astero_check(&out_root, max_steps, inlist_opts);
}
