// SPDX-License-Identifier: GPL-3.0-or-later
//! Load-time run records for the direct and `spyres-config/1` agreement
//! check (`#2234`).
//!
//! A run record holds the values each mode loads before any step (inlist
//! assignments and `.defaults` resets in a direct run, converted values in a
//! config run) and the writes the engine makes while running. The functions
//! here build the first part without evolving a star, through the same
//! provenance code the runners use, so a check can compare the two modes'
//! loaded keys and values for every test case in seconds.

use std::path::Path;

use spyres_astero::inlist::config_intake::load_astero_config;
use spyres_binary::inlist::config_intake::load_binary_config;
use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_schema::provenance::ControlWriteLog;
use spyres_schema::run_record::RunRecord;
use spyres_star::controls::StarError;
use spyres_star::init::rn_parser::{parse_rn_stages_with_multi_stars, RnStage};
use spyres_star::inlist::config_intake::{load_star_config, StarConfigStage};
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::InlistLoadOptions;

use crate::astero::{
    apply_mesa_dir_env_fallback, direct_astero_search_controls,
    ensure_entry_inlist_copied,
};
use crate::binary::add_binary_direct_load_events;
use crate::provenance::{ProvenanceCollector, STAR_NAMELISTS};
use crate::staging::TempCaseStaging;

/// Empty star logs of one stage, labelled as [`crate::collect_star_model_logs`]
/// labels a model's logs.
fn empty_star_logs(
    prefix: &str,
    stage_id: &str,
) -> Vec<(String, ControlWriteLog)> {
    ["controls", "job", "eos", "kap"]
        .iter()
        .map(|suffix| {
            (format!("{prefix}{suffix}"), ControlWriteLog::new(stage_id))
        })
        .collect()
}

/// The logs of a `spyres-config/1` star stage, labelled `<prefix><suffix>`
/// and, when `stage_id` is given, relabelled to it as
/// [`crate::collect_star_model_logs`] does.
fn config_stage_logs(
    stage: &StarConfigStage,
    prefix: &str,
    stage_id: Option<&str>,
) -> Vec<(String, ControlWriteLog)> {
    [
        ("controls", stage.controls.write_log()),
        ("job", stage.job.write_log()),
        ("eos", stage.eos_config.write_log()),
        ("kap", stage.kap_config.write_log()),
    ]
    .into_iter()
    .map(|(suffix, log)| {
        let mut log = log.clone();
        if let Some(id) = stage_id {
            log.set_stage_id(id);
        }
        (format!("{prefix}{suffix}"), log)
    })
    .collect()
}

/// Whether a binary run evolves a star companion, so its run record holds
/// `accretor:` logs (`have_star_2` in
/// `spyres_binary::step::session::run_binary_case_with_logs_and_record`).
const fn have_star_2(ctrl: &BinaryInlistControls) -> bool {
    ctrl.evolve_both_stars && !ctrl.model_twins_requested()
}

/// The load-time run record of a direct run of `case_dir`.
///
/// For `star`, `inlist` names the single `do_one` part to read (the
/// harness runs each part of a shared-`LOGS` case as its own run); without
/// it every `do_one` part and `multi_stars` star of `rn` is read, in the
/// order [`crate::run_star_case`] runs them (honouring `skip_optional`).
/// Stage-boundary resets are added
/// as in a real run.
///
/// # Errors
/// Returns [`StarError`] for an unknown suite, an unreadable `rn`, or
/// unreadable astero search controls. Inlist read failures are recorded in
/// the record's `errors`, as in a real run.
pub fn direct_static_run_record(
    suite: &str,
    case_dir: &Path,
    inlist: Option<&str>,
    skip_optional: bool,
    inlist_opts: InlistLoadOptions,
) -> Result<RunRecord, StarError> {
    let mut prov = ProvenanceCollector::new(case_dir);
    match suite {
        "star" => {
            let inlists: Vec<String> = if let Some(name) = inlist {
                vec![name.to_owned()]
            } else {
                let (stages, multi) =
                    parse_rn_stages_with_multi_stars(case_dir, skip_optional)?;
                let mut out = Vec::new();
                let mut idx = 0;
                while idx < stages.len() {
                    if let Some(job) =
                        multi.as_ref().filter(|j| j.first_stage == idx)
                    {
                        out.extend(job.inlist_names.iter().cloned());
                        idx += job.num_stars;
                        continue;
                    }
                    if let RnStage::DoOne { inlist, .. } = &stages[idx] {
                        out.push(inlist.clone());
                    }
                    idx += 1;
                }
                out
            };
            for (i, name) in inlists.iter().enumerate() {
                let stage_id = format!("stage_{}", i + 1);
                let logs = empty_star_logs(&format!("{stage_id}:"), &stage_id);
                prov.push_direct_star_logs(&stage_id, case_dir, name, logs);
            }
        }
        "binary" => {
            let mut logs = vec![(
                String::from("binary:controls"),
                ControlWriteLog::new("binary"),
            )];
            logs.extend(empty_star_logs("donor:", "stage_1"));
            let both = BinaryInlistControls::from_case_dir_with_options(
                case_dir,
                inlist_opts,
            )
            .is_ok_and(|b| have_star_2(&b));
            if both {
                logs.extend(empty_star_logs("accretor:", "stage_1"));
            }
            add_binary_direct_load_events(
                &mut prov,
                case_dir,
                inlist_opts,
                &mut logs,
            );
            prov.push_unstaged(logs);
        }
        "astero" => {
            // Stage as the runner does: an `rn`-only case gets its first
            // `do_one` inlist copied to `inlist`.
            let staging = TempCaseStaging::new_temp_copy(case_dir)?;
            let case_dir = staging.staged_dir.as_path();
            ensure_entry_inlist_copied(case_dir)?;
            let ctrl = direct_astero_search_controls(case_dir, inlist_opts)?;
            let mut logs = vec![(
                String::from("astero:search_controls"),
                ctrl.write_log().clone(),
            )];
            logs.extend(empty_star_logs("stage_1:", "stage_1"));
            prov.add_inlist_load_events(
                "stage_1",
                case_dir,
                "inlist",
                &STAR_NAMELISTS,
                "stage_1:",
                &mut logs,
            );
            prov.push_unstaged(logs);
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "unknown suite '{other}' (expected star, binary or astero)"
            )))
        }
    }
    Ok(prov.finish_suite(suite, &case_dir.to_string_lossy()))
}

/// The load-time run record of a `spyres-config/1` run of `config_path`: the
/// config intake's load events per stage, with stage-boundary resets for
/// multi-stage star configs as in [`crate::run_star_config`].
///
/// # Errors
/// Returns [`StarError`] for an unknown suite or a config that fails to load.
pub fn config_static_run_record(
    suite: &str,
    config_path: &Path,
    cfg_opts: &ConfigLoadOptions,
) -> Result<RunRecord, StarError> {
    let invalid =
        |e: &dyn std::fmt::Display| StarError::InvalidInput(e.to_string());
    let base = cfg_opts
        .inputs_base_dir
        .clone()
        .or_else(|| config_path.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    let mut prov = ProvenanceCollector::new(&base);
    match suite {
        "star" => {
            let bundle = load_star_config(config_path, cfg_opts)
                .map_err(|e| invalid(&e))?;
            let stages: Vec<&StarConfigStage> = match &bundle.multi_stars {
                Some(ms) => ms.stars.iter().collect(),
                None => bundle.stages.iter().collect(),
            };
            for (i, stage) in stages.into_iter().enumerate() {
                let stage_id = format!("stage_{}", i + 1);
                let logs = config_stage_logs(
                    stage,
                    &format!("{stage_id}:"),
                    Some(&stage_id),
                );
                prov.push_stage(&stage_id, logs);
            }
        }
        "binary" => {
            let bundle = load_binary_config(config_path, cfg_opts)
                .map_err(|e| invalid(&e))?;
            let mut logs = vec![(
                String::from("binary:controls"),
                bundle.controls.write_log().clone(),
            )];
            logs.extend(config_stage_logs(&bundle.star1, "donor:", None));
            // The run records the accretor only for a star companion
            // (`collect_binary_provenance_logs`); a point-mass companion's
            // `[binary.star2]` table is converted but never loaded.
            if let Some(s2) = bundle
                .star2
                .as_ref()
                .filter(|_| have_star_2(&bundle.controls))
            {
                logs.extend(config_stage_logs(s2, "accretor:", None));
            }
            prov.push_unstaged(logs);
        }
        "astero" => {
            let bundle = load_astero_config(config_path, cfg_opts)
                .map_err(|e| invalid(&e))?;
            let mut frozen_ctrl = bundle.astero_controls.clone();
            apply_mesa_dir_env_fallback(&mut frozen_ctrl)?;
            let mut logs = vec![(
                String::from("astero:search_controls"),
                frozen_ctrl.write_log().clone(),
            )];
            logs.extend(config_stage_logs(&bundle.star, "stage_1:", None));
            prov.push_unstaged(logs);
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "unknown suite '{other}' (expected star, binary or astero)"
            )))
        }
    }
    Ok(prov.finish_config(suite, config_path, ""))
}
