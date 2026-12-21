// SPDX-License-Identifier: GPL-3.0-or-later
//! Frozen [`AsteroSearchControls`] alias and audited post-load override /
//! internal-write helpers (`#1815`).

use std::path::PathBuf;

use spyres_schema::provenance::{
    ControlWriteLog, FrozenControls, OverrideError, ProvenanceValue,
    SourceLocation, WriteKind, WriteRecord,
};

use crate::inlist::controls::AsteroSearchControls;

/// Read-only wrapper around [`AsteroSearchControls`] carrying a
/// [`ControlWriteLog`] (`Deref` only, zero `DerefMut`).
pub type FrozenAsteroControls = FrozenControls<AsteroSearchControls>;

fn require_no_subscript(
    key: &str,
    subscript: Option<&str>,
) -> Result<(), OverrideError> {
    if let Some(sub) = subscript {
        return Err(OverrideError::InvalidSubscript {
            namelist: String::from("astero_search_controls"),
            key: key.to_owned(),
            subscript: sub.to_owned(),
        });
    }
    Ok(())
}

fn expect_usize(key: &str, val: &ProvenanceValue) -> Result<usize, OverrideError> {
    match val {
        ProvenanceValue::Int(raw) => {
            usize::try_from(*raw).map_err(|_| OverrideError::ValidationFailed {
                message: format!(
                    "control 'astero_search_controls.{key}' requires \
                     non-negative int, got {raw}"
                ),
            })
        }
        other => Err(OverrideError::TypeMismatch {
            namelist: String::from("astero_search_controls"),
            key: key.to_owned(),
            expected: "int",
            got: other.type_name(),
        }),
    }
}

fn expect_f64(key: &str, val: &ProvenanceValue) -> Result<f64, OverrideError> {
    match val {
        ProvenanceValue::Float { value, .. } => Ok(*value),
        other => Err(OverrideError::TypeMismatch {
            namelist: String::from("astero_search_controls"),
            key: key.to_owned(),
            expected: "float",
            got: other.type_name(),
        }),
    }
}

fn expect_string(
    key: &str,
    val: &ProvenanceValue,
) -> Result<String, OverrideError> {
    match val {
        ProvenanceValue::String(s) => Ok(s.clone()),
        other => Err(OverrideError::TypeMismatch {
            namelist: String::from("astero_search_controls"),
            key: key.to_owned(),
            expected: "string",
            got: other.type_name(),
        }),
    }
}

fn dispatch_astero_field(
    ctrl: &mut AsteroSearchControls,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<ProvenanceValue, OverrideError> {
    require_no_subscript(key_l, subscript)?;
    match key_l {
        "mesa_dir" => {
            let old = ProvenanceValue::String(
                ctrl.mesa_dir
                    .as_ref()
                    .map_or_default(|p| p.to_string_lossy().into_owned()),
            );
            let next = expect_string(key_l, value)?;
            ctrl.mesa_dir = if next.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(next))
            };
            Ok(old)
        }
        "simplex_itermax" => {
            let old = ProvenanceValue::Int(
                i64::try_from(ctrl.simplex_itermax).unwrap_or(i64::MAX),
            );
            ctrl.simplex_itermax = expect_usize(key_l, value)?;
            Ok(old)
        }
        "simplex_fcn_calls_max" => {
            let old = ProvenanceValue::Int(
                i64::try_from(ctrl.simplex_fcn_calls_max).unwrap_or(i64::MAX),
            );
            ctrl.simplex_fcn_calls_max = expect_usize(key_l, value)?;
            Ok(old)
        }
        "newuoa_max_fcn_calls" => {
            let old = ProvenanceValue::Int(
                i64::try_from(ctrl.newuoa_max_fcn_calls).unwrap_or(i64::MAX),
            );
            ctrl.newuoa_max_fcn_calls = expect_usize(key_l, value)?;
            Ok(old)
        }
        "bobyqa_max_fcn_calls" => {
            let old = ProvenanceValue::Int(
                i64::try_from(ctrl.bobyqa_max_fcn_calls).unwrap_or(i64::MAX),
            );
            ctrl.bobyqa_max_fcn_calls = expect_usize(key_l, value)?;
            Ok(old)
        }
        "delta_nu" => {
            let old = ProvenanceValue::float(ctrl.delta_nu);
            ctrl.delta_nu = expect_f64(key_l, value)?;
            Ok(old)
        }
        "delta_nu_sigma" => {
            let old = ProvenanceValue::float(ctrl.delta_nu_sigma);
            ctrl.delta_nu_sigma = expect_f64(key_l, value)?;
            Ok(old)
        }
        "solar_nu_max" => {
            let old = ProvenanceValue::float(ctrl.solar_nu_max);
            ctrl.solar_nu_max = expect_f64(key_l, value)?;
            Ok(old)
        }
        "solar_delta_nu" => {
            let old = ProvenanceValue::float(ctrl.solar_delta_nu);
            ctrl.solar_delta_nu = expect_f64(key_l, value)?;
            Ok(old)
        }
        _ => Err(OverrideError::UnknownControl {
            namelist: String::from("astero_search_controls"),
            key: key_l.to_owned(),
        }),
    }
}

/// Applies an audited `CFG-RTW-002` explicit override to frozen
/// [`AsteroSearchControls`], failing closed before mutating state.
///
/// # Errors
/// Returns [`OverrideError`] on blank `actor`/`reason`, unknown namelist or
/// key, invalid subscript, or type mismatch.
pub fn override_astero_control(
    frozen: &mut FrozenAsteroControls,
    namelist: &str,
    key: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
    actor: &str,
    reason: &str,
) -> Result<(), OverrideError> {
    let nl_l = namelist.trim().to_ascii_lowercase();
    if nl_l != "astero_search_controls" {
        return Err(OverrideError::UnknownControl {
            namelist: nl_l,
            key: key.trim().to_ascii_lowercase(),
        });
    }
    let key_l = key.trim().to_ascii_lowercase();
    let old_val = {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let mut probe = frozen.get().clone();
        dispatch_astero_field(&mut probe, &key_l, subscript, value)?
    };
    let src = SourceLocation::new(actor, None, "astero_search_controls");
    frozen.apply_override(
        WriteRecord {
            kind: WriteKind::ExplicitOverride,
            namelist: "astero_search_controls",
            key: &key_l,
            subscript,
            old_value: Some(old_val),
            value: value.clone(),
            model_number: None,
            source: src,
            reason: Some(reason),
            actor: Some(actor),
            site_id: None,
        },
        |ctrl| {
            dispatch_astero_field(ctrl, &key_l, subscript, value).map(|_| ())
        },
    )
}

/// Applies an audited `CFG-RTW-002` `ExtrasHook` update to frozen
/// [`AsteroSearchControls`].
///
/// # Errors
/// Returns [`OverrideError`] on unknown key, invalid subscript, or type
/// mismatch before mutating state.
pub fn apply_astero_extras_control_write(
    frozen: &mut FrozenAsteroControls,
    key: &str,
    value: &ProvenanceValue,
    actor: &str,
) -> Result<(), OverrideError> {
    let key_l = key.trim().to_ascii_lowercase();
    let old_val = {
        let mut probe = frozen.get().clone();
        dispatch_astero_field(&mut probe, &key_l, None, value)?
    };
    let src = SourceLocation::new(actor, None, "astero_search_controls");
    frozen.apply_extras_write(
        WriteRecord {
            kind: WriteKind::ExtrasHook,
            namelist: "astero_search_controls",
            key: &key_l,
            subscript: None,
            old_value: Some(old_val),
            value: value.clone(),
            model_number: None,
            source: src,
            reason: None,
            actor: Some(actor),
            site_id: None,
        },
        |ctrl| {
            let _ = dispatch_astero_field(ctrl, &key_l, None, value);
        },
    );
    Ok(())
}

/// Records a bit-exact `f64` internal write to frozen
/// [`AsteroSearchControls`] whenever `old.to_bits() != new.to_bits()`.
pub(crate) fn sync_internal_astero_f64(
    frozen: &mut FrozenAsteroControls,
    site_id: &str,
    mesa_ref: &str,
    key: &str,
    new_val: f64,
    get: impl Fn(&AsteroSearchControls) -> f64,
    set: impl FnOnce(&mut AsteroSearchControls, f64),
) {
    let old_val = get(frozen.get());
    if old_val.to_bits() == new_val.to_bits() {
        return;
    }
    frozen.apply_internal_write(
        WriteRecord {
            kind: WriteKind::MesaInternalWrite,
            namelist: "astero_search_controls",
            key,
            subscript: None,
            old_value: Some(ProvenanceValue::float(old_val)),
            value: ProvenanceValue::float(new_val),
            model_number: None,
            source: SourceLocation::new(mesa_ref, None, "astero_search_controls"),
            reason: None,
            actor: None,
            site_id: Some(site_id),
        },
        |ctrl| set(ctrl, new_val),
    );
}

/// Records changed `l0_n_obs` slots with exact IEEE-754 bit comparison.
pub(crate) fn sync_internal_astero_l0_n_obs(
    frozen: &mut FrozenAsteroControls,
    new_vals: Vec<f64>,
) {
    let old_vals = frozen.get().l0_n_obs.clone();
    let max_len = old_vals.len().max(new_vals.len());
    let mut changed_any = false;
    for idx in 0..max_len {
        let old_v = old_vals.get(idx).copied();
        let new_v = new_vals.get(idx).copied();
        let same = match (old_v, new_v) {
            (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
            (None, None) => true,
            _ => false,
        };
        if same {
            continue;
        }
        changed_any = true;
        let sub = format!("{}", idx + 1);
        let site_id = if new_v.is_some_and(|v| v < 0.0) {
            "astero_support:l0_n_obs:l661"
        } else {
            "astero_support:l0_n_obs:l658"
        };
        frozen.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "astero_search_controls",
                key: "l0_n_obs",
                subscript: Some(&sub),
                old_value: old_v.map(ProvenanceValue::float),
                value: ProvenanceValue::float(new_v.unwrap_or(f64::NAN)),
                model_number: None,
                source: SourceLocation::new(
                    "astero/private/astero_support.f90:658,661-662",
                    None,
                    "astero_search_controls",
                ),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |_| {},
        );
    }
    if changed_any {
        let site_id = "astero_support:l0_n_obs:l658";
        // Write final slice verbatim while keeping per-slot events above.
        frozen.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "astero_search_controls",
                key: "l0_n_obs",
                subscript: None,
                old_value: Some(ProvenanceValue::Int(
                    i64::try_from(old_vals.len()).unwrap_or(i64::MAX),
                )),
                value: ProvenanceValue::Int(
                    i64::try_from(new_vals.len()).unwrap_or(i64::MAX),
                ),
                model_number: None,
                source: SourceLocation::new(
                    "astero/private/astero_support.f90:658,661-662",
                    None,
                    "astero_search_controls",
                ),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |ctrl| ctrl.l0_n_obs = new_vals,
        );
    }
}

#[cfg(test)]
mod tests {
    use spyres_schema::provenance::{OverrideError, ProvenanceValue, WriteKind};

    use super::*;

    #[test]
    fn override_astero_control_fails_closed_before_mutating() {
        let mut frozen = FrozenAsteroControls::freeze_default(
            AsteroSearchControls::default(),
            "stage_1",
        );
        let initial_iter = frozen.simplex_itermax;

        assert_eq!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "simplex_itermax",
                None,
                &ProvenanceValue::Int(3),
                "",
                "valid reason",
            ),
            Err(OverrideError::EmptyActor)
        );
        assert_eq!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "simplex_itermax",
                None,
                &ProvenanceValue::Int(3),
                "test:actor",
                "   ",
            ),
            Err(OverrideError::EmptyReason)
        );
        assert!(matches!(
            override_astero_control(
                &mut frozen,
                "controls",
                "simplex_itermax",
                None,
                &ProvenanceValue::Int(3),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "no_such_key",
                None,
                &ProvenanceValue::Int(3),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "simplex_itermax",
                Some("1"),
                &ProvenanceValue::Int(3),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::InvalidSubscript { .. })
        ));
        assert!(matches!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "simplex_itermax",
                None,
                &ProvenanceValue::Bool(true),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::TypeMismatch { .. })
        ));
        assert!(matches!(
            override_astero_control(
                &mut frozen,
                "astero_search_controls",
                "simplex_itermax",
                None,
                &ProvenanceValue::Int(-2),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::ValidationFailed { .. })
        ));

        assert_eq!(frozen.simplex_itermax, initial_iter);
        assert_eq!(frozen.write_log().events(), []);
    }

    #[test]
    fn override_extras_internal_bits_and_l0_n_obs_record_provenance() {
        let mut frozen = FrozenAsteroControls::freeze_default(
            AsteroSearchControls {
                delta_nu: -0.0,
                l0_n_obs: vec![1.0, -0.0],
                ..AsteroSearchControls::default()
            },
            "stage_1",
        );

        override_astero_control(
            &mut frozen,
            "astero_search_controls",
            "mesa_dir",
            None,
            &ProvenanceValue::String(String::from("sample_mesa")),
            "runner:mesa_dir_env",
            "environment fallback",
        )
        .expect("set mesa_dir");
        assert_eq!(
            frozen.mesa_dir.as_deref(),
            Some(std::path::Path::new("sample_mesa"))
        );
        override_astero_control(
            &mut frozen,
            "astero_search_controls",
            "mesa_dir",
            None,
            &ProvenanceValue::String(String::from("   ")),
            "test:clear",
            "clear mesa_dir",
        )
        .expect("clear mesa_dir");
        assert!(frozen.mesa_dir.is_none());

        apply_astero_extras_control_write(
            &mut frozen,
            "simplex_itermax",
            &ProvenanceValue::Int(4),
            "extras:astero_hook",
        )
        .expect("extras write");

        // Same `-0.0` bit pattern is skipped.
        sync_internal_astero_f64(
            &mut frozen,
            "astero_support:delta_nu:l641",
            "astero/private/astero_support.f90:641",
            "delta_nu",
            -0.0,
            |c| c.delta_nu,
            |c, v| c.delta_nu = v,
        );
        // `-0.0 -> +0.0` sign bit change is recorded.
        sync_internal_astero_f64(
            &mut frozen,
            "astero_support:delta_nu:l641",
            "astero/private/astero_support.f90:641",
            "delta_nu",
            0.0,
            |c| c.delta_nu,
            |c, v| c.delta_nu = v,
        );
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0003);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0004);
        sync_internal_astero_f64(
            &mut frozen,
            "astero_support:delta_nu:l641",
            "astero/private/astero_support.f90:641",
            "delta_nu",
            nan_a,
            |c| c.delta_nu,
            |c, v| c.delta_nu = v,
        );
        sync_internal_astero_f64(
            &mut frozen,
            "astero_support:delta_nu:l641",
            "astero/private/astero_support.f90:641",
            "delta_nu",
            nan_b,
            |c| c.delta_nu,
            |c, v| c.delta_nu = v,
        );

        sync_internal_astero_l0_n_obs(&mut frozen, vec![1.0, 0.0, -1.0]);
        assert_eq!(frozen.l0_n_obs.len(), 3);
        assert_eq!(frozen.l0_n_obs[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(frozen.l0_n_obs[2].to_bits(), (-1.0_f64).to_bits());

        let events = frozen.write_log().events();
        assert_eq!(events[0].kind, WriteKind::ExplicitOverride);
        assert_eq!(events[2].kind, WriteKind::ExtrasHook);
        assert_eq!(events[2].actor.as_deref(), Some("extras:astero_hook"));
        assert_eq!(events[3].kind, WriteKind::MesaInternalWrite);
        assert_eq!(events[3].old_value, Some(ProvenanceValue::float(-0.0)));
        assert_eq!(events[3].value, ProvenanceValue::float(0.0));
        assert_eq!(events[5].value, ProvenanceValue::float(nan_b));

        let slot2 = events
            .iter()
            .find(|e| e.key == "l0_n_obs" && e.subscript.as_deref() == Some("2"))
            .expect("slot 2 event");
        assert_eq!(slot2.site_id.as_deref(), Some("astero_support:l0_n_obs:l658"));
        assert_eq!(slot2.old_value, Some(ProvenanceValue::float(-0.0)));
        assert_eq!(slot2.value, ProvenanceValue::float(0.0));

        let slot3 = events
            .iter()
            .find(|e| e.key == "l0_n_obs" && e.subscript.as_deref() == Some("3"))
            .expect("slot 3 event");
        assert_eq!(slot3.site_id.as_deref(), Some("astero_support:l0_n_obs:l661"));
        assert_eq!(slot3.value, ProvenanceValue::float(-1.0));

        let notes = frozen.write_log().internal_write_notes();
        let dnu_note = notes
            .iter()
            .find(|n| n.site_id == "astero_support:delta_nu:l641")
            .expect("delta_nu note");
        assert_eq!(dnu_note.count, 3);
        assert_eq!(dnu_note.last_new_value, ProvenanceValue::float(nan_b));
    }
}
