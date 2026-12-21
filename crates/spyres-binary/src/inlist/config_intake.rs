// SPDX-License-Identifier: GPL-3.0-or-later
//! Option B `spyres-config/1` intake for coupled binary runs (`#1827`).
//!
//! Lowers `[binary_job]`, `[binary_controls]`, and
//! `[binary.star1.*]` / `[binary.star2.*]` into
//! [`FrozenControls<BinaryInlistControls>`] and per-component
//! [`StarConfigStage`] bundles with [`ControlWriteLog`] provenance.

use std::collections::HashMap;
use std::path::Path;

use spyres_schema::provenance::{
    ControlWriteLog, FrozenControls, ProvenanceValue, WriteRecord,
};
use spyres_schema::{ControlValue, NamelistAssignment};
use spyres_star::inlist::config_intake::{
    build_component_stage, StarConfigStage,
};
use spyres_star::inlist::config_v1::{
    ConfigLoadOptions, ConfigV1, ConfigV1Error,
};
use spyres_star::{InlistLoadOptions, SectionControls};

use crate::inlist::controls::BinaryInlistControls;

/// Resolved coupled binary `spyres-config/1` bundle.
#[derive(Debug, Clone)]
pub struct BinaryConfigBundle {
    /// Validated source [`ConfigV1`] document.
    pub config: ConfigV1,
    /// Frozen `&binary_job` + `&binary_controls` struct with write log.
    pub controls: FrozenControls<BinaryInlistControls>,
    /// Resolved component 1 star config stage.
    pub star1: StarConfigStage,
    /// Resolved component 2 star config stage (`None` when `[binary.star2]`
    /// is absent and `have_star_2` is false).
    pub star2: Option<StarConfigStage>,
}

/// Loads a `spyres-config/1` file for `run.suite = "binary"` (strictly failing
/// closed on `extras.status = "unported_fortran_stub"`).
///
/// # Errors
/// Returns [`ConfigV1Error`] on parse, validation, input-digest, or
/// unmigrated-extras failures.
pub fn load_binary_config(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<BinaryConfigBundle, ConfigV1Error> {
    if options.audit_allow_unported_extras {
        return Err(ConfigV1Error::Validation(String::from(
            "audit_allow_unported_extras is forbidden on load_binary_config",
        )));
    }
    let cfg = ConfigV1::load(path, options)?;
    build_binary_config_bundle(cfg, options)
}

/// Audit-only loader permitting `extras.status = "unported_fortran_stub"`
/// strictly for resolved-controls digest comparisons (`#1827`).
#[doc(hidden)]
pub fn load_binary_config_for_audit(
    path: &Path,
    options: &ConfigLoadOptions,
) -> Result<BinaryConfigBundle, ConfigV1Error> {
    let mut audit_opts = options.clone();
    audit_opts.audit_allow_unported_extras = true;
    let cfg = ConfigV1::load(path, &audit_opts)?;
    build_binary_config_bundle(cfg, &audit_opts)
}

fn build_binary_config_bundle(
    cfg: ConfigV1,
    options: &ConfigLoadOptions,
) -> Result<BinaryConfigBundle, ConfigV1Error> {
    if cfg.run.suite != "binary" {
        return Err(ConfigV1Error::Validation(format!(
            "load_binary_config expects run.suite = 'binary', got '{}'",
            cfg.run.suite
        )));
    }
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: options.allow_unsupported_controls,
        resolution_factor: options.resolution_factor,
    };

    let mut sections: HashMap<String, SectionControls> = HashMap::new();
    let mut log = ControlWriteLog::new("binary");
    for sec in ["binary_job", "binary_controls", "pgbinary"] {
        if let Some(tbl) = cfg.sections.get(sec) {
            let mut sc = SectionControls::default();
            for assign in &tbl.assignments {
                sc.insert(&ConfigV1::to_namelist_assignment(assign));
                let (kind, source) = cfg.resolve_origin(
                    "binary",
                    sec,
                    &assign.name,
                    assign.subscript.as_deref(),
                    assign.inherited_default,
                    &assign.origin_table,
                );
                log.record_write(WriteRecord {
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
            sections.insert(sec.to_owned(), sc);
        }
    }

    if let Some(ref p) = cfg.inputs.binary_history_columns_file {
        let has_key = sections.get("binary_job").is_some_and(|s| {
            s.scalars.contains_key("binary_history_columns_file")
        });
        if !has_key
            && (cfg.sidecar_has_entry(
                "binary",
                "binary_job",
                "binary_history_columns_file",
            ) || p != "binary_history_columns.list")
        {
            let sc = sections.entry(String::from("binary_job")).or_default();
            let val = ControlValue::String(p.clone());
            sc.insert(&NamelistAssignment {
                name: String::from("binary_history_columns_file"),
                subscript: None,
                value: val.clone(),
                line_number: 0,
            });
            let (kind, source) = cfg.resolve_origin(
                "binary",
                "binary_job",
                "binary_history_columns_file",
                None,
                false,
                "inputs",
            );
            log.record_write(WriteRecord {
                kind,
                namelist: "binary_job",
                key: "binary_history_columns_file",
                subscript: None,
                old_value: None,
                value: ProvenanceValue::from(&val),
                model_number: None,
                source,
                reason: None,
                actor: Some("config_v1:inputs"),
                site_id: None,
            });
        }
    }

    let bctrl = BinaryInlistControls::from_sections(&sections, load_opts)
        .map_err(|e| ConfigV1Error::Validation(e.to_string()))?;

    for comp in &cfg.binary_stars {
        if comp.name != "star1" && comp.name != "star2" {
            return Err(ConfigV1Error::Validation(format!(
                "unknown [binary] component '{}': expected 'star1' or 'star2'",
                comp.name
            )));
        }
    }

    // Upstream `binary/private/run_binary_support.f90:152-160`:
    // `have_star_1 = .true.` unconditionally;
    // `have_star_2 = evolve_both_stars && !((change_initial_model_twins_flag
    //   || change_model_twins_flag) && new_model_twins_flag)`.
    let have_star_2 = bctrl.evolve_both_stars && !bctrl.model_twins_requested();

    let s1_cfg = cfg
        .binary_stars
        .iter()
        .find(|c| c.name == "star1")
        .ok_or_else(|| {
            ConfigV1Error::Validation(String::from(
                "binary config missing required [binary.star1] component \
                 (binary/private/run_binary_support.f90:152-160 sets \
                 have_star_1 = .true. unconditionally)",
            ))
        })?;
    let star1 = build_component_stage(&cfg, s1_cfg, load_opts)?;
    let star2 = match cfg.binary_stars.iter().find(|c| c.name == "star2") {
        Some(s2_cfg) => Some(build_component_stage(&cfg, s2_cfg, load_opts)?),
        None if have_star_2 => {
            return Err(ConfigV1Error::Validation(String::from(
                "binary config missing required [binary.star2] component \
                 while have_star_2 is true \
                 (binary/private/run_binary_support.f90:152-160)",
            )));
        }
        None => None,
    };

    Ok(BinaryConfigBundle {
        config: cfg,
        controls: FrozenControls::freeze(bctrl, log),
        star1,
        star2,
    })
}
