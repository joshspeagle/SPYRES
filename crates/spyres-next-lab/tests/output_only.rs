// SPDX-License-Identifier: GPL-3.0-or-later
//! Settings that act only on output or under a switch the case leaves off
//! (`#2225`, the 12M keys, patch A): `pulse_data_format`, the
//! `superad_reduction_*` limits and the convective time-scale cell limits.
//! Each is inert in `12M_pre_ms_to_core_collapse` and
//! `20M_pre_ms_to_core_collapse` (part `inlist_to_cc_header`); each switch
//! or use that makes it act is tested on its own.

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

const KEYS: &[&str] = &[
    "pulse_data_format",
    "superad_reduction_gamma_limit",
    "superad_reduction_diff_grads_limit",
    "max_x_for_conv_timescale",
    "max_q_for_conv_timescale",
];

fn class_of<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.name == name)
        .unwrap_or_else(|| panic!("{name} not in the report"))
        .class
}

#[test]
fn the_twelve_and_twenty_msun_cases_take_the_five_keys_as_inert() {
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        let refused = c.report.refused_keys();
        for k in KEYS {
            assert!(
                matches!(class_of(&c, k), Class::Inert(_)),
                "{case}: {k} is {:?}",
                class_of(&c, k)
            );
            assert!(!refused.contains(*k), "{case}: {k}");
        }
    }
}

/// A scratch case: `job` in `&star_job`, `controls` in `&controls`, an
/// extras file, and `files`.
struct Scratch(PathBuf, Vec<String>);

impl Scratch {
    fn new(
        tag: &str,
        job: &str,
        controls: &str,
        files: &[(&str, &str)],
    ) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_output_only_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let mut names = vec!["head".to_owned()];
        std::fs::write(
            dir.join("head"),
            format!(
                "&star_job\n{job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                 &controls\n{controls}/\n"
            ),
        )
        .unwrap();
        let extras = [(
            "src/run_star_extras.f90",
            "subroutine extras_check_model(id)\nend subroutine\n",
        )];
        for (f, t) in extras.iter().chain(files) {
            std::fs::write(dir.join(f), t).unwrap();
            names.push((*f).to_owned());
        }
        Self(dir, names)
    }
    fn read(&self) -> CaseConfig {
        CaseConfig::read(&self.0.join("head"), &inputs()).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in &self.1 {
            let _ = std::fs::remove_file(self.0.join(f));
        }
        let _ = std::fs::remove_dir(self.0.join("src"));
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn class(
    tag: &str,
    job: &str,
    controls: &str,
    files: &[(&str, &str)],
    key: &str,
) -> Class {
    let s = Scratch::new(tag, job, controls, files);
    class_of(&s.read(), key).clone()
}

#[test]
fn pulse_data_format_is_inert_unless_pulse_data_is_written() {
    let fmt = "  pulse_data_format = 'GYRE'\n";
    assert!(matches!(
        class("pulse_off", "", fmt, &[], "pulse_data_format"),
        Class::Inert(_)
    ));
    let with_profile =
        format!("{fmt}  write_pulse_data_with_profile = .true.\n");
    let c = class("pulse_profile", "", &with_profile, &[], "pulse_data_format");
    assert!(
        matches!(&c, Class::OutputMissing(w) if w.contains("write_pulse_data_with_profile")),
        "{c:?}"
    );
    let c = class(
        "pulse_terminate",
        "  save_pulse_data_when_terminate = .true.\n",
        fmt,
        &[],
        "pulse_data_format",
    );
    assert!(
        matches!(&c, Class::OutputMissing(w) if w.contains("save_pulse_data_when_terminate")),
        "{c:?}"
    );
    let c = class(
        "pulse_model",
        "  save_pulse_data_for_model_number = 300\n",
        fmt,
        &[],
        "pulse_data_format",
    );
    assert!(
        matches!(&c, Class::OutputMissing(w) if w.contains("save_pulse_data_for_model_number")),
        "{c:?}"
    );
}

#[test]
fn add_atmosphere_to_pulse_data_follows_pulse_write_switches() {
    let flag = "  add_atmosphere_to_pulse_data = .true.\n";
    assert!(matches!(
        class(
            "pulse_atm_off",
            "",
            flag,
            &[],
            "add_atmosphere_to_pulse_data"
        ),
        Class::Inert(_)
    ));
    let with_profile =
        format!("{flag}  write_pulse_data_with_profile = .true.\n");
    let c = class(
        "pulse_atm_profile",
        "",
        &with_profile,
        &[],
        "add_atmosphere_to_pulse_data",
    );
    assert!(
        matches!(&c, Class::OutputMissing(w) if w.contains("write_pulse_data_with_profile")),
        "{c:?}"
    );
}

#[test]
fn superad_limits_are_inert_only_while_superad_reduction_is_off() {
    let limits = "  superad_reduction_Gamma_limit = 0.3d0\n  \
                  superad_reduction_diff_grads_limit = 1d-2\n";
    for k in [
        "superad_reduction_gamma_limit",
        "superad_reduction_diff_grads_limit",
    ] {
        assert!(matches!(
            class("sr_off", "", limits, &[], k),
            Class::Inert(_)
        ));
        let on = format!("{limits}  use_superad_reduction = .true.\n");
        assert!(
            matches!(class("sr_on", "", &on, &[], k), Class::Refused { key, .. } if key == k),
            "{k}"
        );
    }
}

const CONV: &str =
    "  max_X_for_conv_timescale = 1d-6\n  max_q_for_conv_timescale = 0.2d0\n";

fn conv(tag: &str, job: &str, files: &[(&str, &str)]) -> Vec<Class> {
    let s = Scratch::new(tag, job, CONV, files);
    let c = s.read();
    ["max_x_for_conv_timescale", "max_q_for_conv_timescale"]
        .iter()
        .map(|k| class_of(&c, k).clone())
        .collect()
}

fn all_missing(v: &[Class], word: &str) -> bool {
    v.iter()
        .all(|c| matches!(c, Class::OutputMissing(w) if w.contains(word)))
}

#[test]
fn conv_timescale_limits_are_inert_without_a_column_or_an_extras_read() {
    // No history_columns.list: MESA's default list, which names none.
    assert!(conv("none", "", &[])
        .iter()
        .all(|c| matches!(c, Class::Inert(_))));
    let list = "! max_tau_conv in a comment\n  star_age\n  include ''\n";
    assert!(conv("comment", "", &[("history_columns.list", list)])
        .iter()
        .all(|c| matches!(c, Class::Inert(_))));
}

#[test]
fn a_listed_tau_conv_column_makes_the_limits_missing_output() {
    let list = "  star_age\n  log_max_tau_conv ! the slowest convection\n";
    let got = conv("listed", "", &[("history_columns.list", list)]);
    assert!(all_missing(&got, "log_max_tau_conv"), "{got:?}");
}

#[test]
fn a_tau_conv_column_in_an_included_file_counts() {
    let files = [
        ("history_columns.list", "  include 'more.list'\n"),
        ("more.list", "  dt_div_min_tau_conv\n"),
    ];
    let got = conv("included", "", &files);
    assert!(all_missing(&got, "dt_div_min_tau_conv"), "{got:?}");
}

#[test]
fn a_named_history_columns_file_is_the_one_read() {
    let files = [
        ("history_columns.list", "  star_age\n"),
        ("mine.list", "  min_tau_conv\n"),
    ];
    let job = "  history_columns_file = 'mine.list'\n";
    assert!(all_missing(&conv("named", job, &files), "min_tau_conv"));
    // A named file that is not there: not known, refused by name.
    let got = conv("named_gone", "  history_columns_file = 'gone.list'\n", &[]);
    assert!(
        matches!(&got[0], Class::Refused { key, .. } if key == "max_x_for_conv_timescale")
            && matches!(&got[1], Class::Refused { key, .. } if key == "max_q_for_conv_timescale"),
        "{got:?}"
    );
}

#[test]
fn extras_that_read_the_conv_time_scale_make_the_limits_missing_output() {
    let extras =
        "subroutine x(id)\n  t = s% max_conv_time_scale\nend subroutine\n";
    let got = conv("extras", "", &[("src/run_star_extras.f90", extras)]);
    assert!(all_missing(&got, "conv_time_scale"), "{got:?}");
}
