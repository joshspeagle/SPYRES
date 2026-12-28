// SPDX-License-Identifier: GPL-3.0-or-later
//! The hydrogen-dependent mixing length of `12M_pre_ms_to_core_collapse`
//! and `20M_pre_ms_to_core_collapse` (`#2225`): `alpha_mlt_routine`
//! (`src/run_star_extras.f90:63-93`) cell by cell, its early return, and
//! the check every rule's result passes before the engine takes it.

#![allow(clippy::float_cmp)]

use spyres_extras_next::{hooks_for, CaseValues, HydrogenAlpha};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_star::hooks::{alpha_per_face, AlphaView, StarHooks};
use spyres_next_star::species::Species;

const CASE: &str = "12M_pre_ms_to_core_collapse";

fn species() -> Species {
    Species::new(
        vec!["h1".into(), "he4".into()],
        vec![1.0, 4.0],
        vec![1.0, 2.0],
    )
    .expect("species")
}

/// A state whose cells hold hydrogen `x_h1` (surface first).
fn state(x_h1: &[f64]) -> State {
    let nz = x_h1.len();
    let mut x = SpeciesMajor::zeros(2, nz);
    for (k, &h) in x_h1.iter().enumerate() {
        x.set(0, k, h);
        x.set(1, k, 1.0 - h);
    }
    State {
        dm: vec![1e30; nz],
        ln_rho: vec![0.0; nz],
        ln_t: vec![15.0; nz],
        ln_r: vec![25.0; nz],
        lum: vec![1e33; nz],
        x,
        ..State::default()
    }
}

/// The rule of the case with `x_ctrl(21..23)`, through `alpha_per_face`.
fn faces(x: [f64; 3], x_h1: &[f64]) -> Result<Option<Vec<f64>>, String> {
    let h = HydrogenAlpha::for_case(CASE, x).expect("the case has the rule");
    let rule = h.alpha_mlt().expect("a rule");
    let (st, sp) = (state(x_h1), species());
    alpha_per_face(
        &rule,
        &AlphaView {
            state: &st,
            species: &sp,
            mixing_length_alpha: 2.0,
        },
    )
}

#[test]
fn faces_whose_cell_holds_hydrogen_at_or_above_the_limit_take_alpha_h() {
    // The inlist's values (inlist_common:106-108); a cell exactly at the
    // limit takes alpha_H (`>=`, :85).
    let got = faces([3.0, 1.5, 0.5], &[0.7, 0.5, 0.4999, 0.0]).unwrap();
    assert_eq!(got, Some(vec![3.0, 3.0, 1.5, 1.5]));
}

#[test]
fn a_non_positive_alpha_leaves_mixing_length_alpha_as_upstream_returns_early() {
    assert_eq!(faces([0.0, 1.5, 0.5], &[0.7, 0.1]).unwrap(), None);
    assert_eq!(faces([3.0, -1.0, 0.5], &[0.7, 0.1]).unwrap(), None);
}

#[test]
fn a_rule_result_that_is_not_finite_and_positive_stops_the_step_by_cell() {
    // A NaN alpha_H passes upstream's early-return test and reaches the
    // cells at or above the limit.
    let e = faces([f64::NAN, 1.5, 0.5], &[0.1, 0.7]).unwrap_err();
    assert!(e.contains("at cell 1"), "{e}");
    assert!(e.contains("finite and positive"), "{e}");
}

struct Values;

impl CaseValues for Values {
    fn value(&self, name: &str) -> Option<String> {
        match name {
            "x_ctrl(21)" => Some("3e0".into()),
            "x_ctrl(22)" => Some("1.5e0".into()),
            "x_ctrl(23)" => Some("5d-1".into()),
            _ => None,
        }
    }
}

#[test]
fn both_cases_get_the_rule_from_their_x_ctrl_entries() {
    for case in [CASE, "20M_pre_ms_to_core_collapse"] {
        let h = hooks_for(case, &Values).unwrap().expect("hooks");
        assert!(h.alpha_mlt().is_some(), "{case}");
        let d = h.declaration();
        assert_eq!(d.other_hooks.len(), 1, "{case}");
    }
    let h = HydrogenAlpha::for_case(CASE, [3.0, 1.5, 0.5]).unwrap();
    let from_values = HydrogenAlpha::for_case(CASE, [3.0, 1.5, 5e-1]).unwrap();
    assert_eq!(h, from_values);
    assert!(HydrogenAlpha::for_case("c13_pocket", [1.0; 3]).is_none());
}

#[test]
fn ccsn_cases_clear_to_cc_intake_with_drag_honoured() {
    use spyres_next_lab::intake::{extras, CaseConfig, Class};
    struct Vals(&'static str);
    impl CaseValues for Vals {
        fn value(&self, name: &str) -> Option<String> {
            match name {
                "x_ctrl(21)" => Some(self.0.into()),
                "x_ctrl(22)" => Some("1.5".into()),
                "x_ctrl(23)" => Some("0.5".into()),
                _ => None,
            }
        }
    }
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    for (case, alpha_h) in
        [("zams_to_cc_80", "3.0"), ("make_pre_ccsn_13bvn", "2.0")]
    {
        let hdr = inputs
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let mut c = CaseConfig::read(&hdr, &inputs).unwrap();
        assert!(c.report.refused_keys().contains(extras::KEY), "{case}");
        let h = hooks_for(case, &Vals(alpha_h)).unwrap().expect(case);
        c.apply_declaration(h.declaration()).unwrap();
        assert!(
            c.config.drag_coefficient > 0.0,
            "{case}: drag_coefficient should be active"
        );
        for key in ["drag_coefficient", "min_q_for_drag"] {
            assert!(
                c.report
                    .lines
                    .iter()
                    .any(|l| l.name == key
                        && matches!(l.class, Class::Honoured(_))),
                "{case}: {key} should be Honoured"
            );
        }
        assert!(
            c.report.refused_keys().is_empty(),
            "{case}: unexpected refusals: {:?}",
            c.report.refused_keys()
        );
        if case == "make_pre_ccsn_13bvn" {
            for key in [
                "he_core_boundary_h1_fraction",
                "co_core_boundary_he4_fraction",
                "fe_core_boundary_si28_fraction",
            ] {
                assert!(
                    c.report.lines.iter().any(|l| l.name == key
                        && matches!(l.class, Class::Honoured(_))),
                    "{case}: {key} should be Honoured"
                );
            }
            assert!(
                (c.config.report.he_core_boundary_h1_fraction - 0.5).abs()
                    < 1.0e-12
            );
            assert!(
                (c.config.report.co_core_boundary_he4_fraction - 0.5).abs()
                    < 1.0e-12
            );
            assert!(
                (c.config.report.fe_core_boundary_si28_fraction - 0.5).abs()
                    < 1.0e-12
            );
        }
    }
}
