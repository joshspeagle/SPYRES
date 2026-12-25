// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch `&eos` and `&kap` writes record one event per changed field, with
//! the write kind `docs/design/settings-contract.md` assigns to each source
//! (`CFG-RTW-001` `star_job` actions, `CFG-RTW-002` extras hooks, `CFG-RTW-003`
//! MESA internal writes), and an unchanged batch records nothing (`#2245`).

#![forbid(unsafe_code)]

use spyres_schema::provenance::{ProvenanceValue, WriteEvent, WriteKind};
use spyres_star::{StarControls, StarJobControls, StarModel};

fn new_model() -> StarModel {
    StarModel::new(
        2,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    )
}

fn last(events: &[WriteEvent]) -> &WriteEvent {
    events.last().expect("an event")
}

fn assert_event(
    e: &WriteEvent,
    kind: WriteKind,
    namelist: &str,
    key: &str,
    value: &ProvenanceValue,
) {
    assert_eq!(e.kind, kind, "{key}");
    assert_eq!(e.namelist, namelist, "{key}");
    assert_eq!(e.key, key);
    assert_eq!(&e.value, value, "{key}");
}

#[test]
fn eos_batch_writes_record_one_event_per_field_with_the_source_kind() {
    let mut m = new_model();
    let base = m.eos_write_log().events().len();
    let use_cms = !m.eos_config.use_cms;

    assert_eq!(m.apply_extras_eos_config_diff("test:extras", |_| {}), 0);
    assert_eq!(m.eos_write_log().events().len(), base);

    assert_eq!(
        m.apply_extras_eos_config_diff("test:extras", |c| c.use_cms = use_cms),
        1
    );
    let e = last(m.eos_write_log().events());
    assert_event(
        e,
        WriteKind::ExtrasHook,
        "eos",
        "use_cms",
        &ProvenanceValue::Bool(use_cms),
    );
    assert_eq!(e.actor.as_deref(), Some("test:extras"));
    assert_eq!(m.eos_config.use_cms, use_cms);

    assert_eq!(
        m.apply_star_job_eos_config_diff("test:star_job", |c| {
            c.helm_blend_width = 0.25;
            c.use_pc = !c.use_pc;
        }),
        2
    );
    let events = m.eos_write_log().events();
    let keys: Vec<&str> = events[events.len() - 2..]
        .iter()
        .map(|e| e.key.as_str())
        .collect();
    assert!(keys.contains(&"helm_blend_width") && keys.contains(&"use_pc"));
    assert!(events[events.len() - 2..]
        .iter()
        .all(|e| e.kind == WriteKind::StarJobAction));
    assert_eq!(m.eos_config.helm_blend_width.to_bits(), 0.25_f64.to_bits());

    let n = m.eos_write_log().events().len();
    let out = m.with_internal_eos_config_diff(
        "site:test",
        "eos/private/eos_ctrls_io.f90:1",
        |c| {
            c.linear_blend = !c.linear_blend;
            7
        },
    );
    assert_eq!(out, 7);
    assert_eq!(m.eos_write_log().events().len(), n + 1);
    let e = last(m.eos_write_log().events());
    assert_eq!(e.kind, WriteKind::MesaInternalWrite);
    assert_eq!(e.key, "linear_blend");
    assert_eq!(e.site_id.as_deref(), Some("site:test"));
    assert_eq!(e.source.file, "eos/private/eos_ctrls_io.f90:1");

    // An internal write that changes nothing records nothing.
    let n = m.eos_write_log().events().len();
    assert_eq!(m.with_internal_eos_config_diff("site:none", "x", |_| 3), 3);
    assert_eq!(m.eos_write_log().events().len(), n);
}

#[test]
fn kap_batch_writes_record_one_event_per_field_with_the_source_kind() {
    let mut m = new_model();
    let base = m.kap_write_log().events().len();

    assert_eq!(m.apply_extras_kap_config_diff("test:extras", |_| {}), 0);
    assert_eq!(m.kap_write_log().events().len(), base);

    assert_eq!(
        m.apply_extras_kap_config_diff("test:extras", |c| c.zbase = 0.03),
        1
    );
    assert_event(
        last(m.kap_write_log().events()),
        WriteKind::ExtrasHook,
        "kap",
        "zbase",
        &ProvenanceValue::float(0.03),
    );

    assert_eq!(
        m.apply_star_job_kap_config_diff("test:star_job", |c| {
            c.kap_ctrl[2] = 1.5;
        }),
        1
    );
    let e = last(m.kap_write_log().events());
    assert_eq!(e.kind, WriteKind::StarJobAction);
    assert_eq!(e.key, "kap_ctrl");
    // Array elements are reported with MESA's 1-based subscript.
    assert_eq!(e.subscript.as_deref(), Some("3"));
    assert_eq!(e.value, ProvenanceValue::float(1.5));

    let n = m.kap_write_log().events().len();
    let out = m.with_internal_kap_config_diff(
        "site:kap",
        "kap/private/kap_ctrls_io.f90:1",
        |c| {
            c.cubic_interpolation_in_z = !c.cubic_interpolation_in_z;
            "done"
        },
    );
    assert_eq!(out, "done");
    assert_eq!(m.kap_write_log().events().len(), n + 1);
    let e = last(m.kap_write_log().events());
    assert_eq!(e.kind, WriteKind::MesaInternalWrite);
    assert_eq!(e.key, "cubic_interpolation_in_z");
    assert_eq!(e.site_id.as_deref(), Some("site:kap"));

    let n = m.kap_write_log().events().len();
    assert_eq!(m.with_internal_kap_config_diff("site:none", "x", |_| 1), 1);
    assert_eq!(m.kap_write_log().events().len(), n);
}
