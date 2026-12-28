// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake and hook unit tests for `make_co_wd` part 2
//! (`inlist_to_end_he_core_burn_header`, `#2225`).

use std::path::PathBuf;

use spyres_extras_next::{
    c12_c12_luminosity_lsun, hooks_for, CaseValues, MakeCoWd, C12_C12_CATEGORY,
    C_BURN_LIMIT_LSUN,
};
use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_lab::intake::{extras, CaseConfig, Class};
use spyres_next_star::consts::L_SUN;

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn case_dir(case: &str) -> PathBuf {
    inputs().join("star/test_suite").join(case)
}

struct PartValues {
    part: &'static str,
    x1: Option<&'static str>,
}

impl CaseValues for PartValues {
    fn value(&self, name: &str) -> Option<String> {
        match name {
            "x_integer_ctrl(1)" => Some(self.part.into()),
            "x_ctrl(1)" => self.x1.map(Into::into),
            _ => None,
        }
    }
}

#[test]
fn make_co_wd_part2_declaration_clears_intake() {
    let hdr = case_dir("make_co_wd").join("inlist_to_end_he_core_burn_header");
    let mut cfg = CaseConfig::read(&hdr, &inputs()).unwrap();
    assert!(cfg.report.refused_keys().contains(extras::KEY));

    let hooks = hooks_for(
        "make_co_wd",
        &PartValues {
            part: "0",
            x1: None,
        },
    )
    .unwrap()
    .expect("make_co_wd hooks");
    assert!(hooks.declaration().other_hooks.is_empty());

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
    let hold_class = &cfg
        .report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == "neg_mass_fraction_hold")
        .expect("neg_mass_fraction_hold line")
        .class;
    assert!(matches!(hold_class, Class::Honoured(_)), "{hold_class:?}");
    let refused = cfg.report.refused_keys();
    assert!(refused.is_empty(), "refused={refused:?}");
}

#[test]
fn make_co_wd_c_burn_category_luminosity_and_part_guards() {
    let dm = [1.0_f64, 2.0_f64];
    let mut eps_cats = vec![0.0_f64; dm.len() * NUM_EPS_CATEGORIES];
    eps_cats[C12_C12_CATEGORY] = 0.5 * C_BURN_LIMIT_LSUN * L_SUN;
    eps_cats[NUM_EPS_CATEGORIES + C12_C12_CATEGORY] =
        0.5 * C_BURN_LIMIT_LSUN * L_SUN;
    let l_cc = c12_c12_luminosity_lsun(&dm, &eps_cats);
    assert!((l_cc - 1.5 * C_BURN_LIMIT_LSUN).abs() <= 1.0e-12 * l_cc);

    let p2 = MakeCoWd::from_values(&PartValues {
        part: "2",
        x1: Some("1e-3"),
    })
    .unwrap();
    assert_eq!(p2.part, 2);
    assert_eq!(p2.h_env_limit, Some(1.0e-3));
}

#[test]
fn make_co_wd_part3_co_core_honours_phase_stops() {
    let hdr = case_dir("make_co_wd").join("inlist_co_core_header");
    let mut cfg = CaseConfig::read(&hdr, &inputs()).unwrap();
    let hooks = hooks_for(
        "make_co_wd",
        &PartValues {
            part: "1",
            x1: None,
        },
    )
    .unwrap()
    .expect("make_co_wd hooks");
    cfg.apply_declaration(hooks.declaration()).unwrap();
    for name in [
        "stop_at_phase_tp_agb",
        "stop_at_phase_c_burn",
        "stop_at_phase_ne_burn",
        "stop_at_phase_o_burn",
    ] {
        let cls = &cfg
            .report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .unwrap_or_else(|| panic!("missing line for {name}"))
            .class;
        assert!(matches!(cls, Class::Honoured(_)), "{name}: {cls:?}");
    }
    assert!(cfg.config.stops.wants_burn_he_conv());
    #[allow(clippy::float_cmp)]
    {
        assert_eq!(cfg.config.mesa_controls.retry_hold, 0.0);
    }
    let refused = cfg.report.refused_keys();
    assert!(refused.is_empty(), "refused={refused:?}");
}
