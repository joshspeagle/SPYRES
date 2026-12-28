// SPDX-License-Identifier: GPL-3.0-or-later
//! A case's hook declaration in the case intake (`#2225`): declared
//! `x_*ctrl` entries take the class of their use, outputs not written are
//! listed, undeclared set entries stay refused, and a declaration written
//! from another `run_star_extras.f90` is refused. On a real MESA `26.4.1`
//! case from the test-inputs bundle.

use std::path::PathBuf;

use spyres_next_lab::intake::{extras, CaseConfig, Class};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, OtherDecl, OtherUse,
};

fn header() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite/conv_core_cpm/inlist_conv_core_cpm_header")
}

/// SHA-256 of the case's `src/run_star_extras.f90` at MESA `26.4.1`.
const SHA: &str =
    "eaca8e274a87bf3e9a15b0d26a415c2544482c33f8a2b40548381facd7f14c66";

const BOTH: &[ControlDecl] = &[
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::OutputOnly(
            "end-of-run range check of mass_conv_core",
        ),
        reads: "run_star_extras.f90:93",
    },
    ControlDecl {
        name: "x_ctrl(2)",
        usage: ControlUse::OutputOnly(
            "end-of-run range check of mass_conv_core",
        ),
        reads: "run_star_extras.f90:94",
    },
];

fn class_of<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == name)
        .unwrap_or_else(|| panic!("no line {name}"))
        .class
}

fn class_of_extras(c: &CaseConfig) -> &Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.group == "extras" && l.name == extras::LINE)
        .expect("extras line")
        .class
}

fn case_header(case: &str, file: &str) -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite")
        .join(case)
        .join(file)
}

#[test]
fn without_a_declaration_the_set_x_ctrl_entries_are_refused() {
    let c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    assert!(c.report.refused_keys().contains("x_ctrl"));
    assert!(matches!(class_of(&c, "x_ctrl(1)"), Class::Refused { .. }));
}

#[test]
fn declared_output_only_entries_are_output_missing_and_listed() {
    let decl = Declaration {
        extras_sha256: SHA,
        controls: BOTH,
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &["end-of-run check message (run_star_extras.f90:98-107)"],
    };
    let mut c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    c.apply_declaration(&decl).unwrap();
    assert!(!c.report.refused_keys().contains("x_ctrl"));
    for n in ["x_ctrl(1)", "x_ctrl(2)"] {
        let Class::OutputMissing(why) = class_of(&c, n) else {
            panic!("{n}: {:?}", class_of(&c, n))
        };
        assert!(why.contains("run_star_extras.f90:9"), "{why}");
    }
    let listed: Vec<&Class> = c
        .report
        .lines
        .iter()
        .filter(|l| l.group == "extras" && l.name == "run_star_extras")
        .map(|l| &l.class)
        .collect();
    assert_eq!(listed.len(), 1);
    // The extras file itself is now covered by the declaration.
    assert!(matches!(class_of_extras(&c), Class::Honoured(_)));
    assert!(
        matches!(listed[0], Class::OutputMissing(w) if w.contains("98-107"))
    );
    assert!(c.report.summary().contains("output missing"));
}

#[test]
fn an_undeclared_set_entry_stays_refused() {
    let decl = Declaration {
        extras_sha256: SHA,
        controls: &BOTH[..1],
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    let mut c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    c.apply_declaration(&decl).unwrap();
    assert!(matches!(class_of(&c, "x_ctrl(1)"), Class::OutputMissing(_)));
    assert!(matches!(class_of(&c, "x_ctrl(2)"), Class::Refused { .. }));
}

#[test]
fn a_declaration_from_another_extras_file_is_refused() {
    let decl = Declaration {
        extras_sha256: "00",
        controls: BOTH,
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    let e = CaseConfig::from_inlists_hooked(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
        &[],
        false,
        Some(&decl),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("run_star_extras") && e.contains(SHA), "{e}");
}

#[test]
fn a_declaration_that_asks_for_a_redo_or_retry_is_refused() {
    let decl = Declaration {
        extras_sha256: SHA,
        controls: BOTH,
        redo_or_retry: &["src/run_star_extras.f90:1"],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    let e = CaseConfig::from_inlists_hooked(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
        &[],
        false,
        Some(&decl),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("redo or retry") && e.contains(":1"), "{e}");
}

#[test]
fn a_redo_that_the_hooks_reproduce_is_accepted() {
    let decl = Declaration {
        extras_sha256: SHA,
        controls: BOTH,
        redo_or_retry: &[],
        redo: &["src/run_star_extras.f90:1"],
        other_hooks: &[],
        not_written: &[],
    };
    let mut c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    c.apply_declaration(&decl).unwrap();
    assert!(!c.report.refused_keys().contains("run_star_extras"));
}

#[test]
fn entries_read_at_their_default_and_unread_entries_get_lines() {
    const WITH_DEFAULT: &[ControlDecl] = &[
        BOTH[0],
        BOTH[1],
        ControlDecl {
            name: "x_ctrl(9)",
            usage: ControlUse::Unread,
            reads: "",
        },
    ];
    let decl = Declaration {
        extras_sha256: SHA,
        controls: WITH_DEFAULT,
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    let mut c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    c.apply_declaration(&decl).unwrap();
    let l = c
        .report
        .lines
        .iter()
        .find(|l| l.name == "x_ctrl(9)")
        .unwrap();
    assert_eq!(l.source, "default");
    assert!(matches!(l.class, Class::Inert(_)));
}

#[test]
fn a_declaration_naming_an_engine_control_is_refused() {
    for name in [
        "atm_option",
        "x_ctrl",
        "x_ctrl(0)",
        "x_ctrl(a)",
        "xx_ctrl(1)",
    ] {
        let controls = [ControlDecl {
            name,
            usage: ControlUse::Unread,
            reads: "",
        }];
        // Leaked so the declaration's slice is 'static, as in case code.
        let controls: &'static [ControlDecl] = Box::leak(Box::new(controls));
        let decl = Declaration {
            extras_sha256: SHA,
            controls,
            redo_or_retry: &[],
            redo: &[],
            other_hooks: &[],
            not_written: &[],
        };
        let mut c = CaseConfig::read(
            &header(),
            &spyres_utils::resolve_mesa_test_inputs_dir(),
        )
        .unwrap();
        let before = c.report.lines.clone();
        let e = c.apply_declaration(&decl).unwrap_err().to_string();
        assert!(e.contains(name) && e.contains("not an x_ctrl"), "{e}");
        assert_eq!(c.report.lines, before, "{name}: the report changed");
    }
}

/// The extras gate: MESA's template extras are accepted with
/// `testhub.yml` listed as not written; any other extras file without a
/// declaration is refused under `run_star_extras`; a case directory
/// without a readable `src/run_star_extras.f90` is refused too.
#[test]
fn the_extras_gate_accepts_mesa_s_templates_and_refuses_the_rest() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmpl = CaseConfig::read(
        &case_header("1.3M_ms_high_Z", "inlist_1.3M_ms_high_Z_header"),
        &inputs,
    )
    .unwrap();
    assert!(matches!(class_of_extras(&tmpl), Class::Honoured(_)));
    assert!(!tmpl.report.refused_keys().contains(extras::KEY));
    assert!(tmpl.report.lines.iter().any(|l| l.name == "testhub.yml"
        && matches!(&l.class, Class::OutputMissing(w) if w.contains("test_suite_extras.inc"))));
    // conv_core_cpm's extras are not a template.
    let c = CaseConfig::read(&header(), &inputs).unwrap();
    let Class::Refused { key, why } = class_of_extras(&c) else {
        panic!("{:?}", class_of_extras(&c))
    };
    assert_eq!(key, extras::KEY);
    assert!(why.contains("not one of MESA's template"), "{why}");
    // With its declaration the case is not refused for its extras.
    let decl = Declaration {
        extras_sha256: SHA,
        controls: BOTH,
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    let mut ok = c.clone();
    ok.apply_declaration(&decl).unwrap();
    assert!(!ok.report.refused_keys().contains(extras::KEY));
    // Without it the refusal is judged like any other.
    let other: Vec<String> = c
        .report
        .refused_keys()
        .into_iter()
        .filter(|k| k != extras::KEY)
        .collect();
    let e = c.judge(&other).unwrap_err().to_string();
    assert!(e.contains("[run_star_extras]"), "{e}");
    let other_ok: Vec<String> = ok.report.refused_keys().into_iter().collect();
    assert!(ok.judge(&other_ok).is_ok());
}

#[test]
fn a_case_directory_without_extras_is_refused_not_taken_for_a_template() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_extras_gate_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let head = dir.join("head");
    std::fs::write(&head, "&star_job\n/\n&eos\n/\n&kap\n/\n&controls\n/\n")
        .unwrap();
    let c =
        CaseConfig::read(&head, &spyres_utils::resolve_mesa_test_inputs_dir());
    let _ = std::fs::remove_file(&head);
    let _ = std::fs::remove_dir(&dir);
    let c = c.unwrap();
    let Class::Refused { key, why } = class_of_extras(&c) else {
        panic!("{:?}", class_of_extras(&c))
    };
    assert_eq!(key, extras::KEY);
    assert!(why.contains("not assumed to be a template"), "{why}");
}

/// The digest of an extras file with case-local includes covers them:
/// `ns_h` includes its own `other_cgrav.inc`, so its digest is not the
/// hash of `run_star_extras.f90` alone.
#[test]
fn case_local_includes_are_part_of_the_digest() {
    let dir = case_header("ns_h", "x").parent().unwrap().to_path_buf();
    let f = extras::read_extras(&dir).unwrap();
    assert_eq!(f.local.len(), 1);
    assert!(f.local[0].ends_with("other_cgrav.inc"));
    let alone =
        spyres_next_lab::sha256::hex_digest(&std::fs::read(&f.main).unwrap());
    assert_ne!(f.digest, alone);
    let plain = extras::read_extras(header().parent().unwrap()).unwrap();
    assert_eq!(plain.local.len(), 0);
    assert_eq!(plain.digest, SHA);
}

/// Every template hash is the hash of some extras file of the bundle's
/// star test suite, and those files include no case-local file.
#[test]
fn every_template_hash_names_a_bundled_extras_file() {
    let suite =
        spyres_utils::resolve_mesa_test_inputs_dir().join("star/test_suite");
    let mut found = std::collections::BTreeSet::new();
    for e in std::fs::read_dir(&suite).unwrap().flatten() {
        if let Ok(f) = extras::read_extras(&e.path()) {
            if extras::TEMPLATE_SHA256.contains(&f.digest.as_str()) {
                assert_eq!(f.local.len(), 0);
                found.insert(f.digest);
            }
        }
    }
    assert_eq!(found.len(), extras::TEMPLATE_SHA256.len());
}

/// Both binary template hashes are hashes of star extras files of the
/// bundle's binary test suite.
#[test]
fn every_binary_template_hash_names_a_bundled_extras_file() {
    let suite =
        spyres_utils::resolve_mesa_test_inputs_dir().join("binary/test_suite");
    let mut found = std::collections::BTreeSet::new();
    for e in std::fs::read_dir(&suite).unwrap().flatten() {
        if let Ok(f) = extras::read_extras(&e.path()) {
            if extras::BINARY_TEMPLATE_SHA256.contains(&f.digest.as_str()) {
                assert_eq!(f.local.len(), 0);
                found.insert(f.digest);
            }
        }
    }
    assert_eq!(found.len(), extras::BINARY_TEMPLATE_SHA256.len());
}

/// `20M_z2m2_high_rotation`, whose inlist sets `use_other_alpha_mlt`.
fn rotation_case() -> CaseConfig {
    CaseConfig::read(
        &case_header(
            "20M_z2m2_high_rotation",
            "inlist_to_end_core_he_burn_header",
        ),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap()
}

/// A declaration of that case with `other` as its `use_other_*` part.
fn rotation_decl(other: &'static [OtherDecl]) -> Declaration {
    Declaration {
        extras_sha256:
            "b1096089f4aae91a18f85fa2fe8520976de3db3f22cfb6d3ef2bbd22f7f73d8c",
        controls: &[],
        redo_or_retry: &[],
        redo: &[],
        other_hooks: other,
        not_written: &[],
    }
}

#[test]
fn an_other_hook_the_extras_never_point_is_inert_the_alpha_hook_is_honoured_and_another_is_refused(
) {
    let c = rotation_case();
    assert!(c.report.refused_keys().contains("use_other_alpha_mlt"));
    let mut c = rotation_case();
    c.apply_declaration(&rotation_decl(&[OtherDecl {
        name: "use_other_alpha_mlt",
        usage: OtherUse::NotPointed("never pointed (test)"),
        reads: "star/other/other_alpha_mlt.f90:30-39",
    }]))
    .unwrap();
    assert!(!c.report.refused_keys().contains("use_other_alpha_mlt"));
    assert_eq!(
        class_of(&c, "use_other_alpha_mlt"),
        &Class::InertByCase("never pointed (test)".to_owned())
    );
    // The alpha rule is applied by the engine (`#2225`).
    let mut c = rotation_case();
    c.apply_declaration(&rotation_decl(&[OtherDecl {
        name: "use_other_alpha_mlt",
        usage: OtherUse::Hook("alpha_mlt"),
        reads: "src/run_star_extras.f90:63-93",
    }]))
    .unwrap();
    assert!(!c.report.refused_keys().contains("use_other_alpha_mlt"));
    let Class::Honoured(how) = class_of(&c, "use_other_alpha_mlt") else {
        panic!("{:?}", class_of(&c, "use_other_alpha_mlt"))
    };
    assert!(how.contains("alpha_mlt"), "{how}");
    // A hook the engine does not apply stays refused, by name.
    let mut c = rotation_case();
    c.apply_declaration(&rotation_decl(&[OtherDecl {
        name: "use_other_alpha_mlt",
        usage: OtherUse::Hook("some_other_method"),
        reads: "src/run_star_extras.f90:63-93",
    }]))
    .unwrap();
    let Class::Refused { key, why } = class_of(&c, "use_other_alpha_mlt")
    else {
        panic!("{:?}", class_of(&c, "use_other_alpha_mlt"))
    };
    assert_eq!(key, "use_other_alpha_mlt");
    assert!(why.contains("does not apply yet"), "{why}");
}

#[test]
fn an_other_hook_declaration_leaves_a_switch_the_part_does_not_turn_on_alone_and_refuses_a_name_not_use_other(
) {
    // The part does not set use_other_wind: nothing changes.
    let mut c = rotation_case();
    let before = c.report.lines.len();
    c.apply_declaration(&rotation_decl(&[OtherDecl {
        name: "use_other_wind",
        usage: OtherUse::NotPointed("never pointed (test)"),
        reads: "",
    }]))
    .unwrap();
    assert_eq!(c.report.lines.len(), before);
    assert!(!c.report.lines.iter().any(|l| l.name == "use_other_wind"
        && l.class == Class::InertByCase("never pointed (test)".to_owned())));
    let e = rotation_case()
        .apply_declaration(&rotation_decl(&[OtherDecl {
            name: "mixing_length_alpha",
            usage: OtherUse::NotPointed("never pointed (test)"),
            reads: "",
        }]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a use_other_* switch"), "{e}");
}

#[test]
fn a_refused_control_declaration_stays_refused_with_its_reason() {
    let mut c = CaseConfig::read(
        &header(),
        &spyres_utils::resolve_mesa_test_inputs_dir(),
    )
    .unwrap();
    const CONTROLS: &[ControlDecl] = &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Refused("unimplemented side effect"),
            reads: "src/run_star_extras.f90:93",
        },
        BOTH[1],
    ];
    let decl = Declaration {
        extras_sha256: SHA,
        controls: CONTROLS,
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
        not_written: &[],
    };
    c.apply_declaration(&decl).unwrap();
    let Class::Refused { key, why } = class_of(&c, "x_ctrl(1)") else {
        panic!("{:?}", class_of(&c, "x_ctrl(1)"))
    };
    assert_eq!(key, "x_ctrl(1)");
    assert!(why.contains("unimplemented side effect"), "{why}");
    assert!(why.contains("src/run_star_extras.f90:93"), "{why}");
    assert!(c.report.refused_keys().contains("x_ctrl(1)"));
    assert!(!c.report.refused_keys().contains("x_ctrl(2)"));
    assert!(!c.report.refused_keys().contains(extras::KEY));

    // JSON round-trip preserves "refused" and its reason.
    let json = format!(
        "[{{\"case\": \"conv_core_cpm\", \"extras_sha256\": \"{SHA}\", \
         \"controls\": [{{\"name\": \"x_ctrl(1)\", \"usage\": \"refused\", \
         \"hook_or_output\": \"unimplemented side effect\", \
         \"reads\": \"src/run_star_extras.f90:93\"}}], \
         \"other_hooks\": [], \"not_written\": [], \"redo_or_retry\": []}}]"
    );
    let parsed =
        spyres_next_lab::scoreboard_cmd::parse_declarations_json(&json)
            .unwrap();
    assert_eq!(
        parsed["conv_core_cpm"].controls[0].usage,
        spyres_next_lab::intake::OwnedControlUse::Refused(
            "unimplemented side effect".to_owned()
        )
    );
}
