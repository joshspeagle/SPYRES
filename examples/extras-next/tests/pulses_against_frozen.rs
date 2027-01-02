// SPDX-License-Identifier: GPL-3.0-or-later
//! `c13_pocket`'s pulse stops against the frozen engine's handler of the
//! same upstream extras (`#2225`), used as an oracle only: the same
//! sequence of models goes to both, through every branch of the pulse
//! bookkeeping, and the decisions, termination texts and counters must
//! agree step by step.

// Test-side model construction only.
#![allow(
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use spyres_chem::NuclideCatalog;
use spyres_examples_extras::star_agb_hb::C13PocketStarExtras;
use spyres_extras_next::{C13Pocket, ONE_PULSE, THIRD_PULSE};
use spyres_next_engine::micro::{NetOut, NUM_EPS_CATEGORIES};
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_star::consts::{L_SUN, M_SUN};
use spyres_next_star::hooks::{
    EndView, FinishView, StarHooks, StartView, StepAction,
};
use spyres_next_star::physics::face_masses;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::run::HistoryRow;
use spyres_next_star::species::Species;
use spyres_star::{
    compute_core_masses, compute_power_categories, ExtrasDirective,
    StarControls, StarExtras, StarJobControls, StarModel,
};

const N: [&str; 5] = ["h1", "he4", "c12", "c13", "o16"];
const AA: [f64; 5] = [1.0, 4.0, 12.0, 13.0, 16.0];
const ZZ: [f64; 5] = [1.0, 2.0, 6.0, 6.0, 8.0];
const NZ: usize = 100;
/// The cell that burns (0-based, surface first).
const BURN: usize = 90;
/// `ipp`, `icno`, `i3alf` in the category arrays.
const PP: usize = 0;
const CNO: usize = 1;
const TRIPLE_ALPHA: usize = 2;

/// One step: hydrogen and helium burning powers (Lsun), the first cell
/// (0-based) of the hydrogen-free core, and whether a c13 peak above
/// 0.01 sits in the envelope (the two pgstar branches of the frozen
/// handler).
struct Step {
    l_h: f64,
    l_he: f64,
    core_top: usize,
    c13_peak: bool,
}

const fn st(l_h: f64, l_he: f64, core_top: usize, c13_peak: bool) -> Step {
    Step {
        l_h,
        l_he,
        core_top,
        c13_peak,
    }
}

/// Quiet, pulse 1 (with a step where both powers are zero, whose NaN
/// ratio does not end it), dredge-up after it, pulse 2, pulse 3, and a
/// pulse end with no helium burning at all (an infinite ratio).
const SEQUENCE: [Step; 11] = [
    st(1e4, 10.0, 60, false),
    st(1e3, 2e5, 60, false),
    st(0.0, 0.0, 60, true),
    st(1e3, 1e5, 60, true),
    st(5e4, 1e3, 60, false),
    st(5e4, 1e3, 61, false),
    st(1e3, 2e5, 59, true),
    st(5e4, 1e3, 59, false),
    st(1e3, 2e5, 58, false),
    st(2e4, 5e3, 58, false),
    st(1e3, 0.0, 58, true),
];

fn species() -> Species {
    Species::new(
        N.iter().map(|s| (*s).to_owned()).collect(),
        AA.to_vec(),
        ZZ.to_vec(),
    )
    .expect("species")
}

/// Our state and category powers of step `s`.
fn ours(s: &Step) -> (State, Vec<f64>) {
    let dm = vec![2.0 * M_SUN / NZ as f64; NZ];
    let mut x = SpeciesMajor::zeros(N.len(), NZ);
    for k in 0..NZ {
        let v = if k >= s.core_top {
            [0.0, 0.3, 0.4, 1e-5, 0.29999]
        } else if s.c13_peak && k == s.core_top - 1 {
            [0.6, 0.33, 0.005, 0.05, 0.015]
        } else {
            [0.7, 0.28, 0.01, 1e-5, 0.00999]
        };
        for (j, xv) in v.iter().enumerate() {
            x.set(j, k, *xv);
        }
    }
    let mut eps = vec![0.0; NUM_EPS_CATEGORIES * NZ];
    eps[BURN * NUM_EPS_CATEGORIES + PP] = 0.25 * s.l_h * L_SUN / dm[BURN];
    eps[BURN * NUM_EPS_CATEGORIES + CNO] = 0.75 * s.l_h * L_SUN / dm[BURN];
    eps[BURN * NUM_EPS_CATEGORIES + TRIPLE_ALPHA] = s.l_he * L_SUN / dm[BURN];
    let state = State {
        ln_rho: (0..NZ).map(|k| -8.0 + 0.2 * k as f64).collect(),
        ln_t: (0..NZ).map(|k| 9.0 + 0.1 * k as f64).collect(),
        ln_r: (0..NZ).map(|k| 30.0 - 0.1 * k as f64).collect(),
        lum: vec![1e37; NZ],
        x,
        dm,
        ..State::default()
    };
    (state, eps)
}

/// The frozen model of the same cells and powers.
fn frozen_fill(m: &mut StarModel, s: &State, eps: &[f64]) {
    let fm = face_masses(&s.dm);
    m.xmstar = fm[0];
    m.mstar = fm[0];
    m.aux
        .eps_nuc_categories
        .resize(NZ, [0.0; spyres_chem::NUM_CATEGORIES]);
    for k in 0..NZ {
        m.q[k] = fm[k] / fm[0];
        m.dq[k] = s.dm[k] / fm[0];
        m.dm[k] = s.dm[k];
        m.m[k] = fm[k];
        m.lnd[k] = s.ln_rho[k];
        m.rho[k] = s.ln_rho[k].exp();
        m.ln_t[k] = s.ln_t[k];
        for j in 0..N.len() {
            m.cell_xa_mut(k)[j] = s.x.get(j, k);
        }
        m.aux.eps_nuc_categories[k].copy_from_slice(
            &eps[k * NUM_EPS_CATEGORIES..][..NUM_EPS_CATEGORIES],
        );
    }
}

fn frozen_text(d: ExtrasDirective) -> Option<String> {
    match d {
        ExtrasDirective::KeepGoing => None,
        ExtrasDirective::Terminate(t) => Some(t),
        other => panic!("frozen handler returned {other:?}"),
    }
}

/// Runs part `part` through [`SEQUENCE`] on both sides; returns the
/// steps at which ours stopped, with the text.
fn run(part: i64) -> Vec<(usize, String)> {
    let sp = species();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = N
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut ctrl = StarControls {
        x_integer_ctrl: vec![0; 100],
        ..StarControls::default()
    };
    ctrl.x_integer_ctrl[0] = part;
    let mut m = StarModel::new(NZ, chem_id, StarJobControls::default(), ctrl);
    let mut theirs = C13PocketStarExtras::new();
    theirs
        .extras_startup(&mut m, false)
        .expect("frozen startup");
    let mut hook = C13Pocket::new(part);
    let (derived, net, row) =
        (Derived::default(), NetOut::default(), HistoryRow::default());
    let mut stops = Vec::new();
    for (i, s) in SEQUENCE.iter().enumerate() {
        let (state, eps) = ours(s);
        frozen_fill(&mut m, &state, &eps);
        let report = Report::new(&state, &sp, &eps, ReportControls::default());
        // The hook's inputs equal the frozen engine's to the bit.
        let p = compute_power_categories(&m).expect("frozen powers");
        assert_eq!(report.power_h_burn().unwrap(), p.power_h_burn, "{i}");
        assert_eq!(report.power_he_burn().unwrap(), p.power_he_burn, "{i}");
        assert_eq!(
            report.he_core_mass().unwrap(),
            compute_core_masses(&m).he_core_mass,
            "step {i}"
        );
        let view = FinishView {
            state: &state,
            species: &sp,
            derived: &derived,
            net: &net,
            row: &row,
            report: &report,
            pulse: None,
            gyre_aux: None,
            drag_energy_total: None,
        };
        let o = match hook.finish_step(&view, false).expect("hook") {
            StepAction::Continue => None,
            StepAction::Terminate(t) => Some(t),
        };
        let t = frozen_text(theirs.extras_finish_step(&mut m));
        assert_eq!(o, t, "part {part} step {i}");
        assert_eq!(hook.tp_count, i64::from(theirs.tp_count), "step {i}");
        assert_eq!(hook.in_lhe_peak, theirs.in_lhe_peak, "step {i}");
        if part == 2 {
            assert_eq!(
                hook.tp_with_3dup,
                i64::from(theirs.tp_with_3dup),
                "step {i}"
            );
            assert_eq!(hook.mcore_at_tp, theirs.mcore_at_tp, "step {i}");
            assert_eq!(
                hook.mcore_min_after_tp, theirs.mcore_min_after_tp,
                "step {i}"
            );
        }
        if let Some(t) = o {
            stops.push((i, t));
        }
    }
    stops
}

#[test]
fn part_4_stops_with_the_frozen_handler_when_the_first_pulse_ends() {
    let stops = run(4);
    // The pulse ends at step 4 (ratio 50); the condition holds from then
    // on, as upstream's does.
    assert_eq!(stops.first(), Some(&(4, ONE_PULSE.to_owned())), "{stops:?}");
}

#[test]
fn part_2_stops_with_the_frozen_handler_after_the_second_pulse_past_dredge_up()
{
    let stops = run(2);
    // Dredge-up after pulse 1 (step 5); pulse 3 starts at step 8 and
    // ends at step 10, where helium burning stops.
    assert_eq!(stops, vec![(10, THIRD_PULSE.to_owned())]);
}

#[test]
fn parts_1_and_3_never_stop() {
    for part in [1, 3] {
        assert_eq!(run(part), Vec::new(), "part {part}");
    }
}

/// A state for part 4's start and end: [`ours`] of a quiet step with
/// four thin surface cells (so `surface_avg_x` sums several, and stops
/// before the thick fifth), surface `c12` of `c12` rising inward, and
/// `c13` set in the cells `c13`.
fn pocket_state(c12: f64, c13: &[(usize, f64)]) -> State {
    let (mut s, _) = ours(&SEQUENCE[0]);
    for k in 0..4 {
        s.dm[k] = 2.0 * M_SUN * 3e-9;
        // Different in each thin cell, so the mean weighs them.
        s.x.set(2, k, c12 + 1e-4 * k as f64);
    }
    for &(k, v) in c13 {
        s.x.set(3, k, v);
    }
    s
}

/// Part 4's startup and end on both sides, with expected values
/// `x_ctrl`; returns our values and line, and the frozen engine's values
/// and verdict.
fn part_4_ending(x_ctrl: [f64; 4]) -> ([f64; 4], String, [f64; 4], bool, bool) {
    let sp = species();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = N
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut ctrl = StarControls {
        x_integer_ctrl: vec![0; 100],
        x_ctrl: vec![0.0; 100],
        ..StarControls::default()
    };
    ctrl.x_integer_ctrl[0] = 4;
    ctrl.x_ctrl[..4].copy_from_slice(&x_ctrl);
    let mut m = StarModel::new(NZ, chem_id, StarJobControls::default(), ctrl);
    let no_eps = vec![0.0; NUM_EPS_CATEGORIES * NZ];
    let start = pocket_state(0.01, &[]);
    // The peak sits twice (cells 70 and 75): the first is taken.
    let end = pocket_state(
        0.0103,
        &[(68, 4e-3), (69, 6e-3), (70, 0.05), (71, 0.02), (75, 0.05)],
    );
    let report_ctl = ReportControls::default();

    frozen_fill(&mut m, &start, &no_eps);
    let mut theirs = C13PocketStarExtras::new();
    theirs
        .extras_startup(&mut m, false)
        .expect("frozen startup");
    let mut hook = C13Pocket::new(4).with_expected(x_ctrl);
    let report = Report::new(&start, &sp, &[], report_ctl);
    hook.startup(&StartView {
        state: &start,
        species: &sp,
        report: &report,
    })
    .expect("startup");
    assert_eq!(hook.initial_surface_c12, theirs.initial_surface_c12);
    // The mean of the four thin cells, not the fifth's 0.01.
    assert!((hook.initial_surface_c12 - 0.01015).abs() < 1e-12);

    frozen_fill(&mut m, &end, &no_eps);
    theirs
        .extras_after_evolve(&mut m)
        .expect("frozen after_evolve");
    let report = Report::new(&end, &sp, &[], report_ctl);
    let end_res = hook.after_evolve(&EndView {
        state: &end,
        species: &sp,
        report: &report,
        stop: ONE_PULSE,
        brunt_n2_comp: None,
        end_diags: None,
    });
    let names = [
        "max_c13",
        "mass_max_c13",
        "pocket_mass_c13",
        "delta_surface_c12",
    ];
    let c13 = sp.index("c13").expect("c13");
    let ours = hook.pocket(
        |k| end.x.get(c13, k),
        report.q(),
        report.dq(),
        report.mstar(),
        report.surface_avg_x(sp.c12),
    );
    let (ours_ok, line) = match end_res {
        Ok(Some(e)) => {
            assert_eq!(
                e.values.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
                names
            );
            for i in 0..4 {
                assert_eq!(e.values[i].1.to_bits(), ours[i].to_bits());
            }
            (
                e.verdict == spyres_next_star::hooks::CheckVerdict::Passed,
                e.lines.join("\n"),
            )
        }
        Ok(None) => panic!("part 4 must report an ending"),
        Err(msg) => (false, msg),
    };
    let frozen: [f64; 4] =
        std::array::from_fn(|i| theirs.testhub_extras[names[i]]);
    (
        ours,
        line,
        frozen,
        theirs.within_tolerance.expect("frozen verdict"),
        ours_ok,
    )
}

#[test]
fn part_4_s_pocket_and_surface_c12_change_equal_the_frozen_handler_s() {
    let (ours, line, frozen, ok, ours_ok) =
        part_4_ending([0.05, 0.0, 0.0, 3e-4]);
    for i in 0..4 {
        assert_eq!(ours[i].to_bits(), frozen[i].to_bits(), "value {i}");
    }
    assert_eq!(ours[0], 0.05);
    // Cells 69, 70, 71 and 75 hold more than 5e-3, each 1/100 of 2 Msun.
    assert!((ours[2] - 0.08).abs() < 1e-12, "{}", ours[2]);
    assert!((ours[3] - 3e-4).abs() < 1e-12, "{}", ours[3]);
    // mass_max_c13 is off by far.
    assert!(!ok);
    assert!(!ours_ok);
    assert!(line.contains("bad value for mass_max_c13"), "{line}");
}

#[test]
fn part_4_s_check_passes_with_the_frozen_handler_when_every_value_is_close() {
    let (first, ..) = part_4_ending([0.0; 4]);
    let near = [first[0] + 5e-3, first[1] - 5e-3, first[2], first[3] + 5e-4];
    let (_, line, _, ok, ours_ok) = part_4_ending(near);
    assert!(ok);
    assert!(ours_ok);
    assert!(
        line.contains("all values are within tolerance")
            && line.contains("tol "),
        "{line}"
    );
}

#[test]
fn parts_other_than_4_report_nothing_at_the_end() {
    let sp = species();
    let s = pocket_state(0.01, &[]);
    let report = Report::new(&s, &sp, &[], ReportControls::default());
    for part in [0, 1, 2, 3] {
        let e = C13Pocket::new(part)
            .after_evolve(&EndView {
                state: &s,
                species: &sp,
                report: &report,
                stop: "",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .expect("after_evolve");
        assert_eq!(e, None, "part {part}");
    }
}
