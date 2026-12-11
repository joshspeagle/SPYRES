// SPDX-License-Identifier: GPL-3.0-or-later
//! Deferred bug `#705`: the extra-inlist include loop resets the include
//! slots in place, as MESA's `read_star_job_file`
//! (`star/private/star_job_ctrls_io.f90:597-607`) and `read_controls_file`
//! (`star/private/ctrls_io.f90:700-709`) do. A child inlist that sets slot
//! `j` overrides the parent's slot `j`, and the parent's later slots are
//! already reset when the child returns, so they are never read. The files
//! below are synthetic; the structure mirrors `star/twin_studies`
//! (`inlist_star1_header`: slot 1 names a file that itself reads an extra
//! inlist, slot 2 names `inlist_star1`, which MESA never reads).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_star::inlist::parser::InlistBundle;

struct TempCase {
    root: PathBuf,
}

impl TempCase {
    fn new(tag: &str, files: &[(&str, &str)]) -> Self {
        let root = std::env::temp_dir()
            .join(format!("spyres_star_705_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        for (name, body) in files {
            fs::write(root.join(name), body).expect("write inlist");
        }
        Self { root }
    }
}

impl Drop for TempCase {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn controls_value(case: &TempCase, entry: &str, key: &str) -> Option<f64> {
    let sections = InlistBundle::load_sections_in_case_dir(&case.root, entry)
        .expect("load sections");
    sections["controls"]
        .try_get_f64("controls", key)
        .expect("typed read")
}

#[test]
fn child_setting_a_slot_overrides_the_parents_slot_and_resets_it() {
    // parent: slot 1 -> child1, slot 2 -> child2. child1 sets slot 2 ->
    // child3. MESA reads parent, child1, child3; the parent's slot 2 was
    // reset by child1's loop, so child2 is never read.
    let case = TempCase::new(
        "override",
        &[
            (
                "parent",
                "&controls\n initial_mass = 1d0\n\
                 read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'child1'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'child2'\n/\n",
            ),
            (
                "child1",
                "&controls\n initial_mass = 2d0\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'child3'\n/\n",
            ),
            (
                "child2",
                "&controls\n initial_mass = 3d0\n marker_child2 = 1d0\n/\n",
            ),
            ("child3", "&controls\n initial_mass = 4d0\n/\n"),
        ],
    );
    assert_eq!(controls_value(&case, "parent", "initial_mass"), Some(4.0));
    assert_eq!(controls_value(&case, "parent", "marker_child2"), None);
}

#[test]
fn twin_studies_shape_never_reads_the_sibling_inlist() {
    // inlist_star1_header: slot 1 -> inlist_to_end_header, slot 2 ->
    // inlist_star1. inlist_to_end_header sets slot 1 -> inlist_to_end and
    // slot 2 -> inlist_mass, overriding the parent's slot 2: MESA reads
    // inlist_to_end_header, inlist_to_end and inlist_mass, never
    // inlist_star1.
    let case = TempCase::new(
        "twin",
        &[
            (
                "inlist_star1_header",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'inlist_to_end_header'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'inlist_star1'\n/\n",
            ),
            (
                "inlist_to_end_header",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'inlist_to_end'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'inlist_mass'\n/\n",
            ),
            ("inlist_to_end", "&controls\n initial_mass = 20d0\n/\n"),
            ("inlist_mass", "&controls\n initial_y = 0.28d0\n/\n"),
            ("inlist_star1", "&controls\n initial_mass = 99d0\n/\n"),
        ],
    );
    assert_eq!(
        controls_value(&case, "inlist_star1_header", "initial_mass"),
        Some(20.0)
    );
    assert_eq!(
        controls_value(&case, "inlist_star1_header", "initial_y"),
        Some(0.28)
    );
}

#[test]
fn a_file_named_twice_is_read_twice_as_in_mesa() {
    // parent: slot 1 -> common (x = 1), slot 2 -> mid (x = 2). mid sets slot
    // 1 -> common again, which MESA reads again (x = 1 last).
    let case = TempCase::new(
        "twice",
        &[
            (
                "parent",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'common'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'mid'\n/\n",
            ),
            ("common", "&controls\n marker_x = 1d0\n/\n"),
            (
                "mid",
                "&controls\n marker_x = 2d0\n\
                 read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'common'\n/\n",
            ),
        ],
    );
    assert_eq!(controls_value(&case, "parent", "marker_x"), Some(1.0));
}

#[test]
fn a_chain_of_independent_slots_is_read_in_slot_order() {
    // Plain case: slots 1..3 name three files that include nothing.
    let case = TempCase::new(
        "plain",
        &[
            (
                "parent",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'a'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'b'\n\
                 read_extra_controls_inlist(3) = .true.\n\
                 extra_controls_inlist_name(3) = 'c'\n/\n",
            ),
            ("a", "&controls\n marker_x = 1d0\n marker_a = 1d0\n/\n"),
            ("b", "&controls\n marker_x = 2d0\n marker_b = 1d0\n/\n"),
            ("c", "&controls\n marker_x = 3d0\n marker_c = 1d0\n/\n"),
        ],
    );
    assert_eq!(controls_value(&case, "parent", "marker_x"), Some(3.0));
    for k in ["marker_a", "marker_b", "marker_c"] {
        assert_eq!(controls_value(&case, "parent", k), Some(1.0), "{k}");
    }
}

#[test]
fn a_controls_file_that_includes_itself_stops_reading_silently_at_the_nesting_limit(
) {
    // `read_controls_file` returns `ierr` at level 10
    // (`star/private/ctrls_io.f90:665-669`) and `check_controls` resets it
    // (`:628-638`), so the values already stored are kept (#941).
    let case = TempCase::new(
        "cycle",
        &[(
            "loop",
            "&controls\n initial_mass = 3d0\n read_extra_controls_inlist(1) = .true.\n\
             extra_controls_inlist_name(1) = 'loop'\n/\n",
        )],
    );
    assert_eq!(controls_value(&case, "loop", "initial_mass"), Some(3.0));
}

#[test]
fn an_eos_file_that_includes_itself_fails_at_the_nesting_limit() {
    // `&eos` returns `ierr` to `set_kap_and_eos_handles`, which stops
    // (`eos/private/eos_ctrls_io.f90:297-301`, `star/private/init.f90:67-69`).
    let case = TempCase::new(
        "eos_cycle",
        &[(
            "loop",
            "&eos\n read_extra_eos_inlist(1) = .true.\n\
             extra_eos_inlist_name(1) = 'loop'\n/\n",
        )],
    );
    let err = InlistBundle::load_sections_in_case_dir(&case.root, "loop")
        .expect_err("eos cycle must fail");
    assert!(err.to_string().contains("too many levels"), "{err}");
}

fn f64_value(
    case: &TempCase,
    entry: &str,
    section: &str,
    key: &str,
) -> Option<f64> {
    let sections = InlistBundle::load_sections_in_case_dir(&case.root, entry)
        .expect("load sections");
    sections
        .get(section)
        .and_then(|s| s.try_get_f64(section, key).expect("typed read"))
}

#[test]
fn a_missing_extra_controls_inlist_keeps_stored_values_and_skips_later_slots() {
    // `Failed to open control namelist file` returns `ierr`
    // (`star/private/ctrls_io.f90:672-676`); the parent returns at `:706`
    // so slot 2 is never read, and `check_controls` resets `ierr`
    // (`:628-638`). The `&star_job` group of the same file is read by its
    // own reader and is unaffected (#941).
    let case = TempCase::new(
        "miss_ctrl",
        &[
            (
                "parent",
                "&star_job\n new_omega_div_omega_crit = 0.5d0\n/\n\
                 &controls\n initial_mass = 2d0\n\
                 read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'no_such_controls'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'child2'\n/\n",
            ),
            ("child2", "&controls\n initial_z = 0.03d0\n/\n"),
        ],
    );
    assert_eq!(controls_value(&case, "parent", "initial_mass"), Some(2.0));
    assert_eq!(controls_value(&case, "parent", "initial_z"), None);
    assert_eq!(
        f64_value(&case, "parent", "star_job", "new_omega_div_omega_crit"),
        Some(0.5)
    );
}

#[test]
fn a_missing_nested_controls_inlist_stops_every_enclosing_level() {
    // child1's failed include returns `ierr` through child1 to the parent,
    // which returns before its slot 2 (`star/private/ctrls_io.f90:705-706`).
    let case = TempCase::new(
        "miss_nested",
        &[
            (
                "parent",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'child1'\n\
                 read_extra_controls_inlist(2) = .true.\n\
                 extra_controls_inlist_name(2) = 'child2'\n/\n",
            ),
            (
                "child1",
                "&controls\n initial_mass = 4d0\n\
                 read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'gone'\n/\n",
            ),
            ("child2", "&controls\n initial_z = 0.03d0\n/\n"),
        ],
    );
    assert_eq!(controls_value(&case, "parent", "initial_mass"), Some(4.0));
    assert_eq!(controls_value(&case, "parent", "initial_z"), None);
}

#[test]
fn a_missing_extra_star_job_inlist_keeps_stored_values_and_skips_later_slots() {
    // `star/private/star_job_ctrls_io.f90:570-574, 605` and the reset in
    // `check_star_job_controls` (`:545-546, 1134-1138`) (#941).
    let case = TempCase::new(
        "miss_job",
        &[
            (
                "parent",
                "&star_job\n new_omega_div_omega_crit = 0.25d0\n\
                 read_extra_star_job_inlist(1) = .true.\n\
                 extra_star_job_inlist_name(1) = 'gone'\n\
                 read_extra_star_job_inlist(2) = .true.\n\
                 extra_star_job_inlist_name(2) = 'child2'\n/\n",
            ),
            ("child2", "&star_job\n new_omega = 1d-5\n/\n"),
        ],
    );
    assert_eq!(
        f64_value(&case, "parent", "star_job", "new_omega_div_omega_crit"),
        Some(0.25)
    );
    assert_eq!(f64_value(&case, "parent", "star_job", "new_omega"), None);
}

#[test]
fn a_missing_extra_eos_kap_or_colors_inlist_stops_the_run() {
    // Level > 1 open failures return `ierr`
    // (`eos/private/eos_ctrls_io.f90:305-311`,
    // `kap/private/kap_ctrls_io.f90:171`,
    // `colors/private/colors_ctrls_io.f90:96`), which stops in
    // `star/private/init.f90:67-69` (#941).
    for sec in ["eos", "kap", "colors"] {
        let body = format!(
            "&{sec}\n read_extra_{sec}_inlist(1) = .true.\n\
             extra_{sec}_inlist_name(1) = 'gone'\n/\n"
        );
        let case = TempCase::new(&format!("miss_{sec}"), &[("parent", &body)]);
        let err = InlistBundle::load_sections_in_case_dir(&case.root, "parent")
            .expect_err("missing extra eos/kap/colors inlist must fail");
        assert!(
            matches!(err, spyres_star::controls::StarError::IoError(_)),
            "{sec}: {err}"
        );
    }
}

#[test]
fn a_missing_top_level_inlist_leaves_every_namelist_at_its_defaults() {
    // `star/private/ctrls_io.f90:672-676, 694`,
    // `star/private/star_job_ctrls_io.f90:570-574` with the `ierr` resets,
    // and the level-1 default of `eos/private/eos_ctrls_io.f90:305-308`
    // (#941).
    let case = TempCase::new("miss_top", &[]);
    let bundle = InlistBundle::from_file_in_case_dir(&case.root, "inlist")
        .expect("missing top-level inlist runs on defaults");
    let defaults = spyres_star::controls::StarControls::default();
    assert_eq!(
        bundle.controls.initial_mass.to_bits(),
        defaults.initial_mass.to_bits()
    );
    assert!(bundle.sections.is_empty());
}

#[test]
fn an_extra_inlist_that_opens_but_does_not_parse_stops_the_run() {
    // The re-read without `iostat` raises the runtime error
    // (`star/private/ctrls_io.f90:687-689`).
    let case = TempCase::new(
        "bad_parse",
        &[
            (
                "parent",
                "&controls\n read_extra_controls_inlist(1) = .true.\n\
                 extra_controls_inlist_name(1) = 'broken'\n/\n",
            ),
            ("broken", "&controls\n initial_mass = = 1\n"),
        ],
    );
    assert!(
        InlistBundle::load_sections_in_case_dir(&case.root, "parent").is_err()
    );
}
