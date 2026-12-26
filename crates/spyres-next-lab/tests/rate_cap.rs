// SPDX-License-Identifier: GPL-3.0-or-later
//! `max_safe_logT_for_rates` at intake (`#2225`, the 12M keys, patch C):
//! the case's value reaches the run's settings, and
//! `warn_rates_for_high_temp` only prints. The network side is checked
//! against the frozen tables and networks in `spyres-next-net`.

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, Class};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

#[test]
fn the_core_collapse_cases_set_the_rate_cap_to_ten_and_a_half() {
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        assert_eq!(c.config.max_safe_logt_for_rates, 10.5, "{case}");
        let class = |n: &str| {
            c.report
                .lines
                .iter()
                .find(|l| l.name == n)
                .map(|l| l.class.clone())
                .unwrap()
        };
        assert!(matches!(
            class("max_safe_logt_for_rates"),
            Class::Honoured(_)
        ));
        assert!(matches!(class("warn_rates_for_high_temp"), Class::Inert(_)));
        assert!(!c.report.refused_keys().contains("max_safe_logt_for_rates"));
    }
}

#[test]
fn a_case_at_the_default_keeps_the_rate_cap_at_ten() {
    let h =
        inputs().join("star/test_suite/c13_pocket/inlist_c13_pocket_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.config.max_safe_logt_for_rates, 10.0);
}
