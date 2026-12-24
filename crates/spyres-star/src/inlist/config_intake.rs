// SPDX-License-Identifier: GPL-3.0-or-later
//! Option B `spyres-config/1` intake for single-star and multi-star runs
//! (`#1827`).
//!
//! Lowers validated `spyres-config/1` TOML tables into the identical
//! [`SectionControls`] -> [`InlistBundle::from_sections_in_case_dir`] path
//! used by Fortran inlists, then wraps resolved control structs in
//! [`FrozenControls<T>`] seeded with [`ControlWriteLog`] provenance from the
//! config file and optional `<config>.provenance.toml` sidecar.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use spyres_eos::EosConfig;
use spyres_kap::KapConfig;
use spyres_schema::provenance::{
    ControlWriteLog, FrozenControls, ProvenanceValue, WriteRecord,
};
use spyres_schema::{ControlValue, NamelistAssignment};

use crate::controls::{StarControls, StarJobControls};
use crate::inlist::config_v1::{
    ConfigAssignment, ConfigLoadOptions, ConfigSectionTable, ConfigV1,
    ConfigV1Error, InputsConfigV1, StagePreCopyV1, StarComponentConfigV1,
};
use crate::inlist::parser::{InlistBundle, InlistLoadOptions, SectionControls};

const STAR_INPUT_STATE_FLAGS: &[(&str, &str, Option<&str>)] = &[
    (
        "photo_file",
        "load_saved_photo",
        Some("load_photo_filename"),
    ),
    (
        "model_file",
        "load_saved_model",
        Some("load_model_filename"),
    ),
    ("rsp2_model", "create_rsp2_model", None),
    ("rsp_model", "create_rsp_model", None),
    ("merger_model", "create_merger_model", None),
    ("initial_model", "create_initial_model", None),
    ("pre_ms", "create_pre_main_sequence_model", None),
];

/// One resolved star execution stage carrying frozen controls and provenance.
#[derive(Debug, Clone)]
pub struct StarConfigStage {
    /// Stage identifier (`"stage_1"`, etc.).
    pub name: String,
    /// Whether this stage is optional (`MESA_SKIP_OPTIONAL`).
    pub optional: bool,
    /// Fallback model when an optional stage is skipped.
    pub fallback_model: Option<String>,
    /// Stage handoff (`"fresh"`, `"saved_model"`, `"saved_photo"`).
    pub handoff: String,
    /// Input model path for `"saved_model"` handoffs.
    pub input_model: Option<String>,
    /// Output model path produced by this stage.
    pub output_model: Option<String>,
    /// Optional logs directory name.
    pub logs_dir: Option<String>,
    /// Pre-stage file copies executed before running this stage.
    pub pre_copy: Vec<StagePreCopyV1>,
    /// Underlying [`InlistBundle`] (retains `[colors]` and raw sections).
    pub bundle: InlistBundle,
    /// Frozen `&star_job` controls with provenance log.
    pub job: FrozenControls<StarJobControls>,
    /// Frozen `&controls` struct with provenance log.
    pub controls: FrozenControls<StarControls>,
    /// Frozen `&eos` config with provenance log.
    pub eos_config: FrozenControls<EosConfig>,
    /// Frozen `&kap` config with provenance log.
    pub kap_config: FrozenControls<KapConfig>,
}

/// Resolved `[multi_stars.*]` run bundle (Q5).
#[derive(Debug, Clone)]
pub struct MultiStarConfigBundle {
    /// Raw `[multi_stars.multi_stars_job]` table.
    pub multi_stars_job: ConfigSectionTable,
    /// One resolved [`StarConfigStage`] per `[multi_stars.star<k>.*]` block.
    pub stars: Vec<StarConfigStage>,
}

impl MultiStarConfigBundle {
    /// Convert `[multi_stars.multi_stars_job]` into [`crate::init::rn_parser::MultiStarsJob`].
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] if `num_stars` or
    /// any typed field disagrees with the resolved star list.
    pub fn to_multi_stars_job(
        &self,
    ) -> Result<crate::init::rn_parser::MultiStarsJob, crate::controls::StarError>
    {
        let n = self.stars.len();
        let mut stopping_age = 1.0e99_f64;
        let mut stop_when_1st_finishes = true;
        let mut restart_flag = false;
        let mut restart_names = vec![String::from("undefined"); n];
        for assign in &self.multi_stars_job.assignments {
            match assign.name.as_str() {
                "num_stars" => {
                    if let ControlValue::Integer(v) = assign.value {
                        let expected = usize::try_from(v).map_err(|_| {
                            crate::controls::StarError::InvalidInput(format!(
                                "invalid multi_stars_job num_stars={v}"
                            ))
                        })?;
                        if expected != n {
                            return Err(
                                crate::controls::StarError::InvalidInput(
                                    format!(
                                        "multi_stars_job num_stars={expected} \
                                         does not match {n} star blocks"
                                    ),
                                ),
                            );
                        }
                    }
                }
                "stopping_age" => match assign.value {
                    ControlValue::Float(v) => stopping_age = v,
                    #[allow(clippy::cast_precision_loss)]
                    ControlValue::Integer(v) => stopping_age = v as f64,
                    _ => {}
                },
                "stop_when_1st_finishes" => {
                    if let ControlValue::Logical(v) = assign.value {
                        stop_when_1st_finishes = v;
                    }
                }
                "restart_flag" => {
                    if let ControlValue::Logical(v) = assign.value {
                        restart_flag = v;
                    }
                }
                "restart_names" => {
                    if let (Some(sub), ControlValue::String(val)) =
                        (assign.subscript.as_deref(), &assign.value)
                    {
                        if let Ok(idx) = sub.parse::<usize>() {
                            if idx >= 1 && idx <= n {
                                restart_names[idx - 1].clone_from(val);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(crate::init::rn_parser::MultiStarsJob {
            num_stars: n,
            inlist_names: self.stars.iter().map(|s| s.name.clone()).collect(),
            stopping_age,
            stop_when_1st_finishes,
            restart_flag,
            restart_names,
            first_stage: 0,
        })
    }
}

/// Resolved single-star or multi-star `spyres-config/1` bundle.
#[derive(Debug, Clone)]
pub struct StarConfigBundle {
    /// Validated source [`ConfigV1`] document.
    pub config: ConfigV1,
    /// Resolved stages (always at least one unless `multi_stars` is `Some`).
    pub stages: Vec<StarConfigStage>,
    /// Optional `[multi_stars.*]` bundle.
    pub multi_stars: Option<MultiStarConfigBundle>,
}

/// Loads a `spyres-config/1` file for `"star"` or `"rsp"` suites (strictly
/// failing closed on `extras.status = "unported_fortran_stub"`).
///
/// # Errors
/// Returns [`ConfigV1Error`] on parse, validation, input-digest, or
/// unmigrated-extras failures.
pub fn load_star_config(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<StarConfigBundle, ConfigV1Error> {
    if options.audit_allow_unported_extras {
        return Err(ConfigV1Error::Validation(String::from(
            "audit_allow_unported_extras is forbidden on load_star_config",
        )));
    }
    let cfg = ConfigV1::load(path, options)?;
    build_star_config_bundle(cfg, options)
}

/// Audit-only loader permitting `extras.status = "unported_fortran_stub"`
/// strictly for resolved-controls digest comparisons (`#1827`).
#[doc(hidden)]
pub fn load_star_config_for_audit(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<StarConfigBundle, ConfigV1Error> {
    let mut audit_opts = options.clone();
    audit_opts.audit_allow_unported_extras = true;
    let cfg = ConfigV1::load(path, &audit_opts)?;
    build_star_config_bundle(cfg, &audit_opts)
}

fn build_star_config_bundle(
    cfg: ConfigV1,
    options: &ConfigLoadOptions,
) -> Result<StarConfigBundle, ConfigV1Error> {
    if !matches!(cfg.run.suite.as_str(), "star" | "rsp") {
        return Err(ConfigV1Error::Validation(format!(
            "load_star_config expects run.suite = 'star' or 'rsp', got '{}'",
            cfg.run.suite
        )));
    }
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: options.allow_unsupported_controls,
        resolution_factor: options.resolution_factor,
    };

    if let Some(ref ms) = cfg.multi_stars {
        let mut stars = Vec::with_capacity(ms.stars.len());
        for comp in &ms.stars {
            stars.push(build_component_stage(&cfg, comp, load_opts)?);
        }
        let multi_stars = Some(MultiStarConfigBundle {
            multi_stars_job: ms.multi_stars_job.clone(),
            stars,
        });
        return Ok(StarConfigBundle {
            config: cfg,
            stages: Vec::new(),
            multi_stars,
        });
    }

    let mut stages = Vec::new();
    if cfg.stages.is_empty() {
        let mut sections = BTreeMap::new();
        for sec in ["star_job", "eos", "kap", "colors", "controls", "pgstar"] {
            if let Some(tbl) = cfg.resolved_stage_section(None, sec) {
                sections.insert(sec.to_owned(), tbl);
            }
        }
        stages.push(build_star_stage(
            &cfg,
            "stage_1",
            false,
            None,
            "fresh",
            None,
            None,
            None,
            Vec::new(),
            &cfg.inputs,
            &sections,
            load_opts,
        )?);
    } else {
        for (idx, st) in cfg.stages.iter().enumerate() {
            let mut sections = BTreeMap::new();
            for sec in
                ["star_job", "eos", "kap", "colors", "controls", "pgstar"]
            {
                if let Some(tbl) = cfg.resolved_stage_section(Some(idx), sec) {
                    sections.insert(sec.to_owned(), tbl);
                }
            }
            let eff_inputs = merge_inputs(&cfg.inputs, st.inputs.as_ref());
            stages.push(build_star_stage(
                &cfg,
                &st.name,
                st.optional,
                st.fallback_model.clone(),
                &st.handoff,
                st.input_model.clone(),
                st.output_model.clone(),
                st.logs_dir.clone(),
                st.pre_copy.clone(),
                &eff_inputs,
                &sections,
                load_opts,
            )?);
        }
    }

    Ok(StarConfigBundle {
        config: cfg,
        stages,
        multi_stars: None,
    })
}

/// Builds a resolved [`StarConfigStage`] for one star component block
/// (`[binary.star<k>.*]` or `[multi_stars.star<k>.*]`).
///
/// # Errors
/// Returns [`ConfigV1Error`] if `[inputs]` conflicts with explicit namelist
/// flags or if typed control population fails.
pub fn build_component_stage(
    cfg: &ConfigV1,
    comp: &StarComponentConfigV1,
    load_opts: InlistLoadOptions,
) -> Result<StarConfigStage, ConfigV1Error> {
    let eff_inputs = merge_inputs(&cfg.inputs, comp.inputs.as_ref());
    build_star_stage(
        cfg,
        &comp.name,
        false,
        None,
        "fresh",
        None,
        None,
        None,
        Vec::new(),
        &eff_inputs,
        &comp.sections,
        load_opts,
    )
}

fn merge_inputs(
    base: &InputsConfigV1,
    over: Option<&InputsConfigV1>,
) -> InputsConfigV1 {
    let Some(o) = over else {
        return base.clone();
    };
    let mut sha256 = base.sha256.clone();
    for (k, v) in &o.sha256 {
        sha256.insert(k.clone(), v.clone());
    }
    InputsConfigV1 {
        initial_state: o
            .initial_state
            .clone()
            .or_else(|| base.initial_state.clone()),
        load_model: o.load_model.clone().or_else(|| base.load_model.clone()),
        load_photo: o.load_photo.clone().or_else(|| base.load_photo.clone()),
        restart_photo: o
            .restart_photo
            .clone()
            .or_else(|| base.restart_photo.clone()),
        binary_photo: o
            .binary_photo
            .clone()
            .or_else(|| base.binary_photo.clone()),
        uniform_xa_file: o
            .uniform_xa_file
            .clone()
            .or_else(|| base.uniform_xa_file.clone()),
        zams_file: o.zams_file.clone().or_else(|| base.zams_file.clone()),
        net_file: o.net_file.clone().or_else(|| base.net_file.clone()),
        history_columns_file: o
            .history_columns_file
            .clone()
            .or_else(|| base.history_columns_file.clone()),
        profile_columns_file: o
            .profile_columns_file
            .clone()
            .or_else(|| base.profile_columns_file.clone()),
        binary_history_columns_file: o
            .binary_history_columns_file
            .clone()
            .or_else(|| base.binary_history_columns_file.clone()),
        sha256,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_star_stage(
    cfg: &ConfigV1,
    stage_name: &str,
    optional: bool,
    fallback_model: Option<String>,
    handoff: &str,
    input_model: Option<String>,
    output_model: Option<String>,
    logs_dir: Option<String>,
    pre_copy: Vec<StagePreCopyV1>,
    inputs: &InputsConfigV1,
    tables: &BTreeMap<String, ConfigSectionTable>,
    load_opts: InlistLoadOptions,
) -> Result<StarConfigStage, ConfigV1Error> {
    let mut raw_sections: HashMap<String, SectionControls> = HashMap::new();
    let mut job_log = ControlWriteLog::new(stage_name);
    let mut ctrl_log = ControlWriteLog::new(stage_name);
    let mut eos_log = ControlWriteLog::new(stage_name);
    let mut kap_log = ControlWriteLog::new(stage_name);

    for (sec_name, tbl) in tables {
        let mut sc = SectionControls::default();
        for assign in &tbl.assignments {
            sc.insert(&ConfigV1::to_namelist_assignment(assign));
            let target_log = match sec_name.as_str() {
                "star_job" => Some(&mut job_log),
                "controls" => Some(&mut ctrl_log),
                "eos" => Some(&mut eos_log),
                "kap" => Some(&mut kap_log),
                _ => None,
            };
            if let Some(log) = target_log {
                record_assignment(cfg, stage_name, sec_name, assign, log);
            }
        }
        raw_sections.insert(sec_name.clone(), sc);
    }

    inject_inputs_into_star_sections(
        cfg,
        stage_name,
        inputs,
        &mut raw_sections,
        &mut job_log,
        &mut ctrl_log,
    )?;

    let entry_label = format!("{}:{stage_name}", cfg.path.display());
    let bundle = InlistBundle::from_sections_in_case_dir(
        &cfg.inputs_base_dir,
        &entry_label,
        raw_sections,
        load_opts,
    )
    .map_err(|e| ConfigV1Error::Validation(e.to_string()))?;

    let job = FrozenControls::freeze(bundle.job.clone(), job_log);
    let controls = FrozenControls::freeze(bundle.controls.clone(), ctrl_log);
    let eos_config = FrozenControls::freeze(bundle.eos_config, eos_log);
    let kap_config = FrozenControls::freeze(bundle.kap_config.clone(), kap_log);

    Ok(StarConfigStage {
        name: stage_name.to_owned(),
        optional,
        fallback_model,
        handoff: handoff.to_owned(),
        input_model,
        output_model,
        logs_dir,
        pre_copy,
        bundle,
        job,
        controls,
        eos_config,
        kap_config,
    })
}

fn record_assignment(
    cfg: &ConfigV1,
    stage_name: &str,
    namelist: &str,
    assign: &ConfigAssignment,
    log: &mut ControlWriteLog,
) {
    let (kind, source) = cfg.resolve_origin(
        stage_name,
        namelist,
        &assign.name,
        assign.subscript.as_deref(),
        assign.inherited_default,
        &assign.origin_table,
    );
    log.record_write(WriteRecord {
        kind,
        namelist,
        key: &assign.name,
        subscript: assign.subscript.as_deref(),
        old_value: None,
        value: ProvenanceValue::from(&assign.value),
        model_number: None,
        source,
        reason: None,
        actor: Some("config_v1"),
        site_id: None,
    });
}

fn inject_inputs_into_star_sections(
    cfg: &ConfigV1,
    stage_name: &str,
    inputs: &InputsConfigV1,
    raw_sections: &mut HashMap<String, SectionControls>,
    job_log: &mut ControlWriteLog,
    ctrl_log: &mut ControlWriteLog,
) -> Result<(), ConfigV1Error> {
    if let Some(ref state) = inputs.initial_state {
        if let Some((_, flag_key, path_key)) = STAR_INPUT_STATE_FLAGS
            .iter()
            .find(|(st_name, _, _)| st_name == state)
        {
            if let Some(existing) = raw_sections
                .get("star_job")
                .and_then(|s| s.scalars.get(*flag_key))
            {
                if *existing != ControlValue::Logical(true) {
                    return Err(ConfigV1Error::Validation(format!(
                        "inputs.initial_state = '{state}' conflicts with \
                         star_job.{flag_key} = {existing:?}"
                    )));
                }
            } else {
                insert_synthetic(
                    cfg,
                    stage_name,
                    "star_job",
                    flag_key,
                    &ControlValue::Logical(true),
                    raw_sections,
                    job_log,
                );
            }
            if let Some(pk) = path_key {
                let val_opt = if *state == "photo_file" {
                    inputs.load_photo.as_ref()
                } else {
                    inputs.load_model.as_ref()
                };
                if let Some(p) = val_opt {
                    if let Some(existing) = raw_sections
                        .get("star_job")
                        .and_then(|s| s.scalars.get(*pk))
                    {
                        if *existing != ControlValue::String(p.clone()) {
                            return Err(ConfigV1Error::Validation(format!(
                                "inputs path '{p}' conflicts with \
                                 star_job.{pk} = {existing:?}"
                            )));
                        }
                    } else {
                        insert_synthetic(
                            cfg,
                            stage_name,
                            "star_job",
                            pk,
                            &ControlValue::String(p.clone()),
                            raw_sections,
                            job_log,
                        );
                    }
                }
            }
        }
        // Reject competing true startup flags in [star_job].
        if let Some(sj) = raw_sections.get("star_job") {
            for (other_state, other_flag, _) in STAR_INPUT_STATE_FLAGS {
                if other_state == state {
                    continue;
                }
                if sj.scalars.get(*other_flag)
                    == Some(&ControlValue::Logical(true))
                {
                    return Err(ConfigV1Error::Validation(format!(
                        "inputs.initial_state = '{state}' conflicts with \
                         star_job.{other_flag} = true"
                    )));
                }
            }
        }
    }

    if let Some(ref p) = inputs.uniform_xa_file {
        if !section_has_key(raw_sections, "star_job", "file_for_uniform_xa") {
            insert_synthetic(
                cfg,
                stage_name,
                "star_job",
                "file_for_uniform_xa",
                &ControlValue::String(p.clone()),
                raw_sections,
                job_log,
            );
        }
    }
    if let Some(ref p) = inputs.zams_file {
        if !section_has_key(raw_sections, "controls", "zams_filename") {
            insert_synthetic(
                cfg,
                stage_name,
                "controls",
                "zams_filename",
                &ControlValue::String(p.clone()),
                raw_sections,
                ctrl_log,
            );
        }
    }
    for (val_opt, key, conventional_name) in [
        (
            &inputs.history_columns_file,
            "history_columns_file",
            "history_columns.list",
        ),
        (
            &inputs.profile_columns_file,
            "profile_columns_file",
            "profile_columns.list",
        ),
    ] {
        let Some(p) = val_opt else {
            continue;
        };
        if section_has_key(raw_sections, "star_job", key)
            || section_has_key(raw_sections, "controls", key)
        {
            continue;
        }
        let sidecar_job = cfg.sidecar_has_entry(stage_name, "star_job", key);
        let sidecar_ctrl = cfg.sidecar_has_entry(stage_name, "controls", key);
        if sidecar_job || (!sidecar_ctrl && p != conventional_name) {
            insert_synthetic(
                cfg,
                stage_name,
                "star_job",
                key,
                &ControlValue::String(p.clone()),
                raw_sections,
                job_log,
            );
        } else if sidecar_ctrl {
            insert_synthetic(
                cfg,
                stage_name,
                "controls",
                key,
                &ControlValue::String(p.clone()),
                raw_sections,
                ctrl_log,
            );
        }
    }

    Ok(())
}

fn section_has_key(
    raw_sections: &HashMap<String, SectionControls>,
    sec: &str,
    key: &str,
) -> bool {
    raw_sections
        .get(sec)
        .is_some_and(|s| s.scalars.contains_key(key))
}

fn insert_synthetic(
    cfg: &ConfigV1,
    stage_name: &str,
    namelist: &str,
    key: &str,
    value: &ControlValue,
    raw_sections: &mut HashMap<String, SectionControls>,
    log: &mut ControlWriteLog,
) {
    let sc = raw_sections.entry(namelist.to_owned()).or_default();
    sc.insert(&NamelistAssignment {
        name: key.to_owned(),
        subscript: None,
        value: value.clone(),
        line_number: 0,
    });
    let (kind, source) =
        cfg.resolve_origin(stage_name, namelist, key, None, false, "inputs");
    log.record_write(WriteRecord {
        kind,
        namelist,
        key,
        subscript: None,
        old_value: None,
        value: ProvenanceValue::from(value),
        model_number: None,
        source,
        reason: None,
        actor: Some("config_v1:inputs"),
        site_id: None,
    });
}
