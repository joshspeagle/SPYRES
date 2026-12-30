// SPDX-License-Identifier: GPL-3.0-or-later
//! The settings the allowed cases write at MESA's default with no reason
//! in the table (`#2225`, the silent settings) get the class of what MESA
//! does with them in the case (`intake::silent`).

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};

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
fn the_core_collapse_cases_leave_no_silent_setting() {
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        let silent: Vec<&str> = c
            .report
            .lines
            .iter()
            .filter(|l| l.source != "default" && l.class == Class::NotLookedAt)
            .map(|l| l.name.as_str())
            .collect();
        assert!(silent.is_empty(), "{case}: {silent:?}");
        assert!(matches!(
            class_of(&c, "calculate_brunt_b"),
            Class::Honoured(_)
        ));
        assert!(matches!(class_of(&c, "xa_scale"), Class::Shortcut(_)));
        for k in [
            "gradt_excess_f1",
            "d_dsi_factor",
            "d_omega_mixing_rate",
            "superad_reduction_limit",
        ] {
            assert!(
                matches!(class_of(&c, k), Class::AtDefault(_)),
                "{case} {k}"
            );
        }
        // MESA's second limit on the mixing coefficients is taken.
        for k in [
            "sig_min_factor_for_high_tcenter",
            "tcenter_min_for_sig_min_factor_full_on",
            "tcenter_max_for_sig_min_factor_full_off",
        ] {
            assert!(
                matches!(class_of(&c, k), Class::Honoured(_)),
                "{case} {k}"
            );
        }
        assert_eq!(
            c.config.sig_limit,
            spyres_next_star::sig_limit::SigLimit::default(),
            "{case}"
        );
        assert!(!c
            .config
            .not_reached
            .iter()
            .any(|g| g.control.contains("sig_min_factor")));
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, controls: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_silent_{tag}_{}", std::process::id()));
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
fn each_silent_setting_follows_the_switch_it_depends_on() {
    // Ledoux without B: now honoured (and not refused) on `calculate_brunt_b`.
    let s = Scratch::new(
        "brunt",
        "  use_Ledoux_criterion = .true.\n  calculate_Brunt_B = .false.\n",
    );
    let c = s.read();
    assert!(!c.report.refused_keys().contains("calculate_brunt_b"));
    assert!(matches!(
        class_of(&c, "calculate_brunt_b"),
        Class::Honoured(_)
    ));
    // gradT_excess_f1 is no longer explained by the switch once it is on.
    let s = Scratch::new(
        "excess",
        "  okay_to_reduce_gradT_excess = .true.\n  gradT_excess_f1 = 1d-4\n",
    );
    let c = s.read();
    assert!(!matches!(
        class_of(&c, "gradt_excess_f1"),
        Class::AtDefault(_)
    ));
    // The second sigma limit's settings reach the engine.
    let s = Scratch::new(
        "sig",
        "  sig_min_factor_for_high_Tcenter = 1d0\n  \
         Tcenter_max_for_sig_min_factor_full_off = 2.5d9\n  \
         delta_m_upper_for_sig_min_factor = 0.4d0\n",
    );
    let c = s.read();
    assert!(matches!(
        class_of(&c, "sig_min_factor_for_high_tcenter"),
        Class::Honoured(_)
    ));
    let l = c.config.sig_limit;
    assert_eq!((l.factor, l.full_off, l.delta_m_upper), (1.0, 2.5e9, 0.4));
    assert_eq!(l.full_on, 3.2e9);
    // A non-zero DSI factor is not explained away.
    let s = Scratch::new("dsi", "  D_DSI_factor = 1d0\n");
    let c = s.read();
    assert!(!matches!(class_of(&c, "d_dsi_factor"), Class::AtDefault(_)));
}
