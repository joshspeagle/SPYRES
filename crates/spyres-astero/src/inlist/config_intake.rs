// SPDX-License-Identifier: GPL-3.0-or-later
//! Option B `spyres-config/1` intake for asteroseismic search runs (`#1827`).
//!
//! Lowers `[astero_search_controls]` and the shared star baseline tables into
//! [`FrozenAsteroControls`] and [`StarConfigStage`] with [`ControlWriteLog`]
//! provenance.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use spyres_schema::provenance::{
    ControlWriteLog, FrozenControls, ProvenanceValue, WriteRecord,
};
use spyres_schema::NamelistAssignment;
use spyres_star::inlist::config_intake::{
    build_component_stage, StarConfigStage,
};
use spyres_star::inlist::config_v1::{
    ConfigLoadOptions, ConfigV1, ConfigV1Error, StarComponentConfigV1,
};
use spyres_star::InlistLoadOptions;

use crate::inlist::overrides::FrozenAsteroControls;
use crate::inlist::parser::parse_astero_search_controls_from_assignments;

/// Resolved `astero` `spyres-config/1` bundle.
#[derive(Debug, Clone)]
pub struct AsteroConfigBundle {
    /// Validated source [`ConfigV1`] document.
    pub config: ConfigV1,
    /// Shared star baseline stage (`star_job`, `eos`, `kap`, `colors`,
    /// `controls`).
    pub star: StarConfigStage,
    /// Frozen `&astero_search_controls` struct with provenance log.
    pub astero_controls: FrozenAsteroControls,
}

/// Loads a `spyres-config/1` file for `run.suite = "astero"` (strictly failing
/// closed on `extras.status = "unported_fortran_stub"`).
///
/// # Errors
/// Returns [`ConfigV1Error`] on parse, validation, input-digest, or
/// unmigrated-extras failures.
pub fn load_astero_config(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<AsteroConfigBundle, ConfigV1Error> {
    if options.audit_allow_unported_extras {
        return Err(ConfigV1Error::Validation(String::from(
            "audit_allow_unported_extras is forbidden on load_astero_config",
        )));
    }
    let cfg = ConfigV1::load(path, options)?;
    build_astero_config_bundle(cfg, options)
}

/// Audit-only loader permitting `extras.status = "unported_fortran_stub"`
/// strictly for resolved-controls digest comparisons (`#1827`).
#[doc(hidden)]
pub fn load_astero_config_for_audit(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<AsteroConfigBundle, ConfigV1Error> {
    let mut audit_opts = options.clone();
    audit_opts.audit_allow_unported_extras = true;
    let cfg = ConfigV1::load(path, &audit_opts)?;
    build_astero_config_bundle(cfg, &audit_opts)
}

fn build_astero_config_bundle(
    cfg: ConfigV1,
    options: &ConfigLoadOptions,
) -> Result<AsteroConfigBundle, ConfigV1Error> {
    if cfg.run.suite != "astero" {
        return Err(ConfigV1Error::Validation(format!(
            "load_astero_config expects run.suite = 'astero', got '{}'",
            cfg.run.suite
        )));
    }
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: options.allow_unsupported_controls,
        resolution_factor: options.resolution_factor,
    };

    let mut star_sections = BTreeMap::new();
    for sec in ["star_job", "eos", "kap", "colors", "controls", "pgstar"] {
        if let Some(tbl) = cfg.sections.get(sec) {
            star_sections.insert(sec.to_owned(), tbl.clone());
        }
    }
    let star_comp = StarComponentConfigV1 {
        name: String::from("stage_1"),
        inputs: None,
        sections: star_sections,
    };
    let star = build_component_stage(&cfg, &star_comp, load_opts)?;
    let pgstar_active = star.job.pgstar_flag;

    let mut assigns: HashMap<String, Vec<NamelistAssignment>> = HashMap::new();
    let null_keys: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut ast_log = ControlWriteLog::new("astero");
    for sec in ["astero_search_controls", "astero_pgstar_controls"] {
        if let Some(tbl) = cfg.sections.get(sec) {
            let mut list = Vec::with_capacity(tbl.assignments.len());
            for assign in &tbl.assignments {
                list.push(ConfigV1::to_namelist_assignment(assign));
                if sec == "astero_search_controls" {
                    let (kind, source) = cfg.resolve_origin(
                        "astero",
                        sec,
                        &assign.name,
                        assign.subscript.as_deref(),
                        assign.inherited_default,
                        &assign.origin_table,
                    );
                    ast_log.record_write(WriteRecord {
                        kind,
                        namelist: sec,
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
            }
            assigns.insert(sec.to_owned(), list);
        }
    }

    let ast_ctrl = parse_astero_search_controls_from_assignments(
        assigns,
        null_keys,
        load_opts,
        pgstar_active,
    )
    .map_err(|e| ConfigV1Error::Validation(e.to_string()))?;

    Ok(AsteroConfigBundle {
        config: cfg,
        star,
        astero_controls: FrozenControls::freeze(ast_ctrl, ast_log),
    })
}
