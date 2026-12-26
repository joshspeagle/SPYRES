// SPDX-License-Identifier: GPL-3.0-or-later
//! A case's hook declaration in the case intake (`#2225`): declared
//! `x_*ctrl` entries take the class of their use, outputs not written are
//! listed, undeclared set entries stay refused, and a declaration written
//! from another `run_star_extras.f90` is refused. On a real MESA `26.4.1`
//! case from the test-inputs bundle.

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_star::hooks::{ControlDecl, ControlUse, Declaration};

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
        .filter(|l| l.group == "extras")
        .map(|l| &l.class)
        .collect();
    assert_eq!(listed.len(), 1);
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
