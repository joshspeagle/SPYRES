// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's starting values of array controls (`#2225`,
//! [`spyres_next_lab::intake::initial`]): the table against MESA's own
//! readers, and the value of elements that no defaults line names.

#![allow(clippy::float_cmp)]

use std::path::PathBuf;

use spyres_next_lab::intake::initial::{
    covers, whole_array_assignments, Init, START,
};
use spyres_next_lab::intake::read::Defaults;
use spyres_schema::ControlValue;

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn source(rel: &str) -> Option<String> {
    spyres_utils::require_mesa_test_input_path(rel)
        .map(|p| std::fs::read_to_string(p).expect("readable source"))
}

/// The right-hand side as [`Init`] writes it.
fn init_of(rhs: &str) -> Init {
    match rhs.to_ascii_lowercase().as_str() {
        "''" | "\"\"" => Init::Blank,
        ".false." => Init::False,
        "0" => Init::Zero,
        r => Init::Real(r.replace('d', "e").parse().expect("a real literal")),
    }
}

#[test]
fn the_start_table_is_every_whole_array_assignment_of_mesa_s_readers() {
    let mut found = Vec::new();
    for (group, rel, routine) in [
        (
            "controls",
            "star/private/ctrls_io.f90",
            "set_default_controls",
        ),
        (
            "star_job",
            "star/private/star_job_ctrls_io.f90",
            "set_default_star_job_controls",
        ),
    ] {
        let Some(text) = source(rel) else { return };
        let got = whole_array_assignments(&text, routine);
        assert!(!got.is_empty(), "{rel}: {routine} not found");
        for (name, rhs, line) in got {
            found.push((group, name, init_of(&rhs), line));
        }
    }
    let table: Vec<_> = START
        .iter()
        .map(|(g, n, v, l)| (*g, (*n).to_owned(), *v, *l))
        .collect();
    assert_eq!(found, table);
    // &eos and &kap set nothing before their defaults file.
    for (rel, routine) in [
        ("eos/private/eos_ctrls_io.f90", "set_default_controls"),
        ("kap/private/kap_ctrls_io.f90", "set_default_controls"),
    ] {
        let Some(text) = source(rel) else { return };
        assert!(
            text.to_ascii_lowercase()
                .contains(&format!("subroutine {routine}")),
            "{rel}: {routine} not found"
        );
        assert_eq!(whole_array_assignments(&text, routine), Vec::new());
    }
}

fn defaults() -> Defaults {
    Defaults::load(&inputs()).expect("MESA's defaults")
}

#[test]
fn slot_2_of_xa_function_param_is_mesa_s_starting_zero() {
    let d = defaults();
    let v = |k| d.value("controls", "xa_function_param", k);
    assert_eq!(v(1), Some(ControlValue::Float(1e-2)));
    assert_eq!(v(2), Some(ControlValue::Float(0.0)));
    assert_eq!(v(9), Some(ControlValue::Float(0.0)));
    // The mesh's logX arrays the same way (controls.defaults sets slot 1
    // with integer literals, which a real member reads as reals).
    #[allow(clippy::cast_precision_loss)]
    let m = |n, k| match d.value("controls", n, k) {
        Some(ControlValue::Float(x)) => x,
        Some(ControlValue::Integer(i)) => i as f64,
        other => panic!("{n}({k}) = {other:?}"),
    };
    assert_eq!(m("mesh_logx_min_for_extra", 1), -6.0);
    assert_eq!(m("mesh_logx_min_for_extra", 2), 0.0);
    assert_eq!(m("mesh_dlogx_dlogp_full_on", 1), 2.0);
    assert_eq!(m("mesh_dlogx_dlogp_full_on", 2), 0.0);
}

#[test]
fn slot_2_of_predictive_bdy_q_max_is_mesa_s_starting_one() {
    let d = defaults();
    let v = |k| d.value("controls", "predictive_bdy_q_max", k);
    assert_eq!(v(1), Some(ControlValue::Float(1.0)));
    assert_eq!(v(2), Some(ControlValue::Float(1.0)));
}

#[test]
fn arrays_whose_lines_name_every_element_keep_those_lines() {
    let d = defaults();
    // dX_limit_species(1), (2) and (3:) (controls.defaults:9905-9907).
    let v = |k| d.value("controls", "dx_limit_species", k);
    assert_eq!(v(2), Some(ControlValue::String("he4".into())));
    assert_eq!(v(5), Some(ControlValue::String(String::new())));
    // fgong_header(1:4), declared with four elements.
    assert_eq!(
        d.value("controls", "fgong_header", 2),
        Some(ControlValue::String("Created by MESAstar".into()))
    );
}

#[test]
fn coverage_reads_subscripts_ranges_and_comments() {
    let c = covers(
        "  a(1) = 1 ! a(:) = 2\n  b(:) = 0\n  c(1) = 0\n  c(2:) = 1\n  \
         d(1:3) = 'x!y'\n  e = 1\n",
    );
    assert!(!c["a"].all() && c["a"].listed.contains(&1));
    assert!(c["b"].all() && c["c"].all() && c["e"].all());
    assert!(!c["d"].all() && c["d"].first(3) && !c["d"].first(4));
}

#[test]
fn an_array_partly_named_by_its_defaults_without_a_starting_value_is_refused() {
    // A copy of MESA's defaults with one more partly named array.
    let root = std::env::temp_dir()
        .join(format!("spyres-initial-values-{}", std::process::id()));
    for rel in [
        "star/defaults/star_job.defaults",
        "star/defaults/star_job_dev.defaults",
        "star/defaults/controls.defaults",
        "star/defaults/controls_dev.defaults",
        "kap/defaults/kap.defaults",
        "eos/defaults/eos.defaults",
    ] {
        let to = root.join(rel);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        let mut text = std::fs::read_to_string(inputs().join(rel)).unwrap();
        if rel.ends_with("controls_dev.defaults") {
            text.push_str("\n      made_up_array(2) = 3\n");
        }
        std::fs::write(&to, text).unwrap();
    }
    let e = Defaults::load(&root).unwrap_err().to_string();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(e.contains("&controls made_up_array"), "{e}");
}
