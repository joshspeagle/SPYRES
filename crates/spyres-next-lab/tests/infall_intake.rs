// SPDX-License-Identifier: GPL-3.0-or-later
//! `fe_core_infall_limit` and the settings of the value it tests at
//! intake (`#2225`, the 12M keys, patch D): the limit is a stop of the
//! engine's table, and `fe_core_infall_mass` and
//! `report_max_infall_inside_fe_core` set the report's controls. The value
//! is checked against the frozen engine and MESA in `spyres-next-star`'s
//! `fe_core_infall_oracle`.

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_star::stops::Quantity;

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn class_of<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.name == name)
        .unwrap_or_else(|| panic!("{name} not in the report"))
        .class
}

#[test]
fn the_core_collapse_cases_stop_on_iron_core_infall_at_their_limit() {
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        let class = class_of(&c, "fe_core_infall_limit");
        assert!(
            matches!(class, Class::Honoured(t) if t.contains("do_one_utils.f90:1101")),
            "{case}: {class:?}"
        );
        let cond = c
            .config
            .stops
            .conditions()
            .iter()
            .find(|k| k.quantity == Quantity::FeCoreInfall)
            .expect("the infall stop");
        assert_eq!(cond.limit, 1e7, "{case}");
        assert!(!c.report.refused_keys().contains("fe_core_infall_limit"));
        // Both settings of the value stay at MESA's defaults.
        assert_eq!(c.config.report.fe_core_infall_mass, 0.1);
        assert!(c.config.report.report_max_infall_inside_fe_core);
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, controls: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_infall_intake_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("head"),
            format!(
                "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                 &controls\n{controls}/\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("src/run_star_extras.f90"),
            "subroutine extras_check_model(id)\nend subroutine\n",
        )
        .unwrap();
        Self(dir)
    }
    fn read(&self) -> CaseConfig {
        CaseConfig::read(&self.0.join("head"), &inputs()).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in ["head", "src/run_star_extras.f90"] {
            let _ = std::fs::remove_file(self.0.join(f));
        }
        let _ = std::fs::remove_dir(self.0.join("src"));
        let _ = std::fs::remove_dir(&self.0);
    }
}

#[test]
fn the_infall_settings_set_the_report_and_are_not_taken_as_output() {
    let s = Scratch::new(
        "set",
        "  fe_core_infall_mass = 0.25d0\n  \
         report_max_infall_inside_fe_core = .false.\n",
    );
    let c = s.read();
    assert_eq!(c.config.report.fe_core_infall_mass, 0.25);
    assert!(!c.config.report.report_max_infall_inside_fe_core);
    for k in ["fe_core_infall_mass", "report_max_infall_inside_fe_core"] {
        assert!(
            matches!(class_of(&c, k), Class::Honoured(t) if t.contains("report.f90")),
            "{k}: {:?}",
            class_of(&c, k)
        );
    }
}
