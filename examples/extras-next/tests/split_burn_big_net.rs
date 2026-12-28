// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake and hook-declaration checks for `split_burn_big_net` (`#2205`, Q2
//! PR B) using `spyres_extras_next::HydrogenAlpha`.

use std::path::PathBuf;

use spyres_extras_next::{hooks_for, CaseValues, HydrogenAlpha};
use spyres_next_lab::intake::{extras, CaseConfig, Class};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn case_dir(case: &str) -> PathBuf {
    inputs().join("star/test_suite").join(case)
}

struct SplitBurnValues;

impl CaseValues for SplitBurnValues {
    fn value(&self, name: &str) -> Option<String> {
        match name {
            "x_ctrl(21)" => Some("3.0".into()),
            "x_ctrl(22)" => Some("1.5".into()),
            "x_ctrl(23)" => Some("0.5".into()),
            _ => None,
        }
    }
}

#[test]
fn split_burn_big_net_hook_declaration_clears_intake() {
    let hdr = case_dir("split_burn_big_net").join("inlist_big_net_header");
    let mut cfg = CaseConfig::read(&hdr, &inputs()).unwrap();
    assert!(cfg.report.refused_keys().contains(extras::KEY));

    let hooks = hooks_for("split_burn_big_net", &SplitBurnValues)
        .unwrap()
        .expect("split_burn_big_net hooks");
    assert!(hooks.alpha_mlt().is_some());
    assert_eq!(hooks.declaration().other_hooks.len(), 1);

    cfg.apply_declaration(hooks.declaration()).unwrap();
    let extras_class = &cfg
        .report
        .lines
        .iter()
        .find(|l| l.group == "extras" && l.name == extras::LINE)
        .expect("extras line")
        .class;
    assert!(
        matches!(extras_class, Class::Honoured(_)),
        "{extras_class:?}"
    );
    let refused = cfg.report.refused_keys();
    assert!(refused.is_empty(), "refused={refused:?}");
}

#[test]
fn split_burn_big_net_uses_hydrogen_alpha_rule() {
    let h = HydrogenAlpha::for_case("split_burn_big_net", [3.0, 1.5, 0.5])
        .expect("split_burn_big_net rule");
    assert_eq!(
        h.alpha(4, |k| [0.7, 0.5, 0.49, 0.0][k]),
        Some(vec![3.0, 3.0, 1.5, 1.5])
    );
}
