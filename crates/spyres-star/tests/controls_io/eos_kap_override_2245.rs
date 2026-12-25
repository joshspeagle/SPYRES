// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-key `&eos` and `&kap` overrides (`StarModel::override_control`,
//! `CFG-RTW-002`) checked key by key against MESA `26.4.1`'s own
//! `eos/defaults/eos.defaults` and `kap/defaults/kap.defaults` (`#2245`).
//!
//! The keys come from the MESA files. For each one the override accepts:
//! writing MESA's default must record no change (SPYRES starts from MESA's
//! default), writing another value of the same type must record exactly one
//! write event under the MESA name with that value, a value of the wrong
//! type must return `TypeMismatch`, and out-of-range subscripts must return
//! `InvalidSubscript`.

#![forbid(unsafe_code)]

use spyres_schema::provenance::OverrideError;
use spyres_schema::provenance::ProvenanceValue;
use spyres_schema::{parse_defaults_file, ControlDefault, ControlValue};
use spyres_star::{StarControls, StarJobControls, StarModel};
use spyres_utils::require_mesa_test_input_path;

const ACTOR: &str = "test:eos_kap_override_2245";
const REASON: &str = "contract test";

/// Prefixes under which `override_control` files the members of the `&eos`
/// sub-configurations (`cms.`, `helm.`, ...).
const EOS_PREFIXES: [&str; 7] = [
    "",
    "cms.",
    "helm.",
    "pc.",
    "skye.",
    "free_eos.",
    "opal_scvh.",
];

/// The value MESA assigns for a `.defaults` entry. MESA compiles each
/// `.defaults` file into its source (`include 'eos.defaults'`,
/// `eos_ctrls_io.f90:361`), so a real literal without a `d` exponent or kind
/// suffix (`2.3`, `1e-4`) is a default-kind `real(4)` constant widened to
/// `real(dp)`, while `2.3d0` is exact in `real(dp)`.
pub(crate) fn fortran_default(
    d: &ControlDefault,
    file_lines: &[&str],
) -> ControlValue {
    let literal = file_lines
        .get(d.line_number.wrapping_sub(1))
        .and_then(|l| l.split('!').next())
        .and_then(|l| l.split_once('=').map(|(_, rhs)| rhs.trim()));
    let Some(lit) = literal else {
        return d.default_value.clone();
    };
    match &d.default_value {
        ControlValue::Float(x) => {
            let lower = lit.to_ascii_lowercase();
            if lower.contains('d') || lower.contains('_') {
                ControlValue::Float(*x)
            } else {
                let single: f32 = lower
                    .parse()
                    .unwrap_or_else(|e| panic!("{}: {lit}: {e}", d.name));
                ControlValue::Float(f64::from(single))
            }
        }
        other => other.clone(),
    }
}

fn new_model() -> StarModel {
    StarModel::new(
        2,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    )
}

fn to_provenance(v: &ControlValue) -> ProvenanceValue {
    match v {
        ControlValue::Logical(b) => ProvenanceValue::Bool(*b),
        ControlValue::Integer(i) => ProvenanceValue::Int(*i),
        ControlValue::Float(x) => ProvenanceValue::float(*x),
        ControlValue::String(s) => ProvenanceValue::String(s.clone()),
    }
}

/// A value of the same type that differs from `v`.
fn other_value(v: &ControlValue) -> ProvenanceValue {
    match v {
        ControlValue::Logical(b) => ProvenanceValue::Bool(!b),
        ControlValue::Integer(i) => ProvenanceValue::Int(i + 3),
        ControlValue::Float(x) => ProvenanceValue::float(x * 0.5 + 0.125),
        ControlValue::String(s) => ProvenanceValue::String(format!("{s}_x")),
    }
}

/// A value of another type than `v`.
fn wrong_type(v: &ControlValue) -> ProvenanceValue {
    match v {
        ControlValue::String(_) => ProvenanceValue::Bool(true),
        _ => ProvenanceValue::String(String::from("not_a_number")),
    }
}

fn events(m: &StarModel, nl: &str) -> usize {
    match nl {
        "eos" => m.eos_write_log().events().len(),
        _ => m.kap_write_log().events().len(),
    }
}

fn last_event(
    m: &StarModel,
    nl: &str,
) -> (String, Option<String>, ProvenanceValue) {
    let log = match nl {
        "eos" => m.eos_write_log(),
        _ => m.kap_write_log(),
    };
    let e = log.events().last().expect("an event");
    (e.key.clone(), e.subscript.clone(), e.value.clone())
}

fn same_value(a: &ProvenanceValue, b: &ProvenanceValue) -> bool {
    match (a, b) {
        (
            ProvenanceValue::Float { bits: x, .. },
            ProvenanceValue::Float { bits: y, .. },
        ) => x == y,
        _ => a == b,
    }
}

/// The SPYRES spelling of a MESA name where they differ: `logRho`, `logT`
/// and `logQ` are split (`log_rho`), and the `FreeEOS` tag is dropped from
/// the members of the `free_eos.` sub-configuration.
fn rust_spelling(name: &str) -> String {
    let mut s = name.replace("_freeeos", "").replace("freeeos_", "");
    for (mesa, rust) in
        [("logrho", "log_rho"), ("logt", "log_t"), ("logq", "log_q")]
    {
        s = s.replace(mesa, rust);
    }
    s
}

/// Outcome tally of one namelist.
#[derive(Default)]
struct Tally {
    compared: Vec<String>,
    not_accepted: Vec<String>,
    failures: Vec<String>,
}

/// Runs every check for one MESA control on a fresh model.
#[allow(clippy::too_many_lines)]
fn check_control(
    nl: &str,
    prefixes: &[&str],
    d: &ControlDefault,
    file_lines: &[&str],
    t: &mut Tally,
) {
    let name = d.name.to_ascii_lowercase();
    // Fortran converts an integer literal assigned to a real to that real;
    // the defaults parser types `0` as an integer, so the probe is tried as
    // written and then as a real.
    let mesa = fortran_default(d, file_lines);
    let mut defaults = vec![mesa.clone()];
    if let ControlValue::Integer(i) = mesa {
        #[allow(clippy::cast_precision_loss)]
        defaults.push(ControlValue::Float(i as f64));
    }
    let subs: Vec<Option<String>> = if d.is_array {
        vec![Some(String::from("1")), Some(String::from("2"))]
    } else {
        vec![None]
    };
    // The `cms.` and `helm.` members drop MESA's `CMS_` prefix and `_HELM`
    // suffix (`CMS_use_fixed_composition`, `coulomb_temp_cut_HELM`).
    let stripped = name
        .strip_prefix("cms_")
        .or_else(|| name.strip_suffix("_helm"))
        .unwrap_or(&name)
        .to_string();
    let spellings = [name.clone(), rust_spelling(&name), stripped];
    let keys: Vec<String> = prefixes
        .iter()
        .flat_map(|p| spellings.iter().map(move |n| format!("{p}{n}")))
        .collect();
    for key in keys {
        for default in &defaults {
            let mut m = new_model();
            let n0 = events(&m, nl);
            let res = m.override_control(
                nl,
                &key,
                subs[0].as_deref(),
                &to_provenance(default),
                ACTOR,
                REASON,
            );
            match res {
                Err(OverrideError::UnknownControl { .. }) => break,
                Err(OverrideError::TypeMismatch { .. }) => continue,
                Err(e) => {
                    t.failures.push(format!("{nl}:{key}: default write: {e}"));
                    return;
                }
                Ok(()) => {}
            }
            // MESA's default (after element overrides for arrays) must leave
            // the SPYRES default unchanged.
            let element_override = subs[0].as_deref().is_some_and(|s| {
                d.element_overrides.iter().any(|(sub, _)| sub == s)
            });
            if !element_override && events(&m, nl) != n0 {
                t.failures.push(format!(
                    "{nl}:{key}: writing MESA's default {default:?} recorded \
                     a change ({:?})",
                    last_event(&m, nl)
                ));
                return;
            }
            for sub in &subs {
                let v = other_value(default);
                let n1 = events(&m, nl);
                if let Err(e) = m.override_control(
                    nl,
                    &key,
                    sub.as_deref(),
                    &v,
                    ACTOR,
                    REASON,
                ) {
                    t.failures.push(format!("{nl}:{key}{sub:?}: {e}"));
                    return;
                }
                if events(&m, nl) != n1 + 1 {
                    t.failures.push(format!(
                        "{nl}:{key}{sub:?}: {} events for one change",
                        events(&m, nl) - n1
                    ));
                    return;
                }
                let (ekey, esub, eval) = last_event(&m, nl);
                let bare = key.rsplit('.').next().unwrap_or(&key);
                if ekey != bare
                    && !(bare == "use_freeeos" && ekey == "use_free_eos")
                {
                    t.failures.push(format!("{nl}:{key}: event key {ekey}"));
                }
                if esub.as_deref() != sub.as_deref() {
                    t.failures.push(format!(
                        "{nl}:{key}: event subscript {esub:?}, wrote {sub:?}"
                    ));
                }
                if !same_value(&eval, &v) {
                    t.failures.push(format!(
                        "{nl}:{key}: event value {eval:?}, wrote {v:?}"
                    ));
                }
            }
            let before = events(&m, nl);
            match m.override_control(
                nl,
                &key,
                subs[0].as_deref(),
                &wrong_type(default),
                ACTOR,
                REASON,
            ) {
                Err(OverrideError::TypeMismatch {
                    namelist, key: k, ..
                }) if namelist == nl && k == key => {}
                other => t
                    .failures
                    .push(format!("{nl}:{key}: wrong type gave {other:?}")),
            }
            let bad_subs: &[Option<&str>] = if d.is_array {
                &[None, Some("0"), Some("11"), Some("x")]
            } else {
                &[Some("1")]
            };
            for bad in bad_subs {
                match m.override_control(
                    nl,
                    &key,
                    *bad,
                    &to_provenance(default),
                    ACTOR,
                    REASON,
                ) {
                    Err(OverrideError::InvalidSubscript { .. }) => {}
                    other => t.failures.push(format!(
                        "{nl}:{key}: subscript {bad:?} gave {other:?}"
                    )),
                }
            }
            if events(&m, nl) != before {
                t.failures.push(format!(
                    "{nl}:{key}: a rejected write recorded an event"
                ));
            }
            t.compared.push(key);
            return;
        }
    }
    t.not_accepted.push(name);
}

fn run_namelist(nl: &str, rel: &str, prefixes: &[&str]) -> Option<Tally> {
    let path = require_mesa_test_input_path(rel)?;
    let defaults = parse_defaults_file(&path)
        .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let file_lines: Vec<&str> = text.lines().collect();
    let mut t = Tally::default();
    for d in &defaults {
        check_control(nl, prefixes, d, &file_lines, &mut t);
    }
    assert!(
        t.failures.is_empty(),
        "{} failures:\n{}",
        t.failures.len(),
        t.failures.join("\n")
    );
    eprintln!(
        "{nl}: {} MESA controls checked; {} not accepted by override_control: {:?}",
        t.compared.len(),
        t.not_accepted.len(),
        t.not_accepted
    );
    Some(t)
}

#[test]
fn eos_override_of_each_mesa_eos_control_matches_mesa_default_and_logs_one_event(
) {
    let Some(t) =
        run_namelist("eos", "eos/defaults/eos.defaults", &EOS_PREFIXES)
    else {
        return;
    };
    assert!(t.compared.len() >= 80, "only {} compared", t.compared.len());
}

#[test]
fn kap_override_of_each_mesa_kap_control_matches_mesa_default_and_logs_one_event(
) {
    let Some(t) = run_namelist("kap", "kap/defaults/kap.defaults", &[""])
    else {
        return;
    };
    assert!(t.compared.len() >= 18, "only {} compared", t.compared.len());
}
