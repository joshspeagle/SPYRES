// SPDX-License-Identifier: GPL-3.0-or-later
//! Case stops against the frozen engine's handlers of the same upstream
//! extras (`#2225`, hooks slice 2), used as an oracle only: the same model
//! is given to both, on both sides of every threshold, and the decisions
//! and termination texts must agree.

// Test-side model construction and oracle inputs only; the hooks under
// test take their logarithms from the report and `Exact`.
#![allow(
    clippy::disallowed_methods,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use spyres_chem::NuclideCatalog;
use spyres_examples_extras::star_wd_hooks::WdAicExtras;
use spyres_extras_next::{WdAic, WdAicCentre};
use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_star::hooks::{FinishView, StarHooks, StepAction};
use spyres_next_star::physics::face_masses;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::run::HistoryRow;
use spyres_next_star::species::Species;
use spyres_star::{
    ExtrasDirective, StarControls, StarExtras, StarJobControls, StarModel,
};

const LN10: f64 = std::f64::consts::LN_10;
const NAMES: [&str; 6] = ["h1", "he4", "o16", "ne20", "na24", "mg24"];
const A: [f64; 6] = [1.0, 4.0, 16.0, 20.0, 24.0, 24.0];
const Z: [f64; 6] = [1.0, 2.0, 8.0, 10.0, 11.0, 12.0];

/// A core of `nz` cells (surface first), cell masses growing inward by
/// `ratio`, whose central composition is (`ne20`, `na24`, `mg24`) with
/// the rest O16, an outer half of O16/Ne20, and central `log10 rho` and
/// `log10 T` (the profile falls outward from them).
fn core(nz: usize, ratio: f64, c: &WdAicCentre) -> State {
    let mut dm: Vec<f64> = (0..nz).map(|k| ratio.powi(k as i32)).collect();
    let tot: f64 = dm.iter().sum();
    for v in &mut dm {
        *v *= 1.3 * 1.989e33 / tot;
    }
    let mut x = SpeciesMajor::zeros(NAMES.len(), nz);
    for k in 0..nz {
        let inner = k >= nz / 2;
        let (ne, na, mg) = if inner {
            (c.ne20, c.na24, c.mg24)
        } else {
            (0.35, 0.0, 0.0)
        };
        let vals = [0.0, 0.0, 1.0 - ne - na - mg, ne, na, mg];
        for (j, v) in vals.iter().enumerate() {
            x.set(j, k, *v);
        }
    }
    let fall = |k: usize| 0.5 * (nz - 1 - k) as f64 / nz as f64;
    State {
        ln_rho: (0..nz)
            .map(|k| (c.log_rho_c - 4.0 * fall(k)) * LN10)
            .collect(),
        ln_t: (0..nz).map(|k| (c.log_t_c - fall(k)) * LN10).collect(),
        ln_r: vec![20.0; nz],
        lum: vec![1e30; nz],
        x,
        dm,
        ..State::default()
    }
}

fn species() -> Species {
    Species::new(
        NAMES.iter().map(|s| (*s).to_owned()).collect(),
        A.to_vec(),
        Z.to_vec(),
    )
    .expect("species")
}

/// The frozen engine's model of the same cells, part `part`.
fn frozen(s: &State, part: i64) -> StarModel {
    let nz = s.n_zones();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut ctrl = StarControls {
        x_integer_ctrl: vec![0; 100],
        ..StarControls::default()
    };
    ctrl.x_integer_ctrl[0] = part;
    let mut m = StarModel::new(nz, chem_id, StarJobControls::default(), ctrl);
    let fm = face_masses(&s.dm);
    m.xmstar = fm[0];
    m.mstar = fm[0];
    for k in 0..nz {
        m.q[k] = fm[k] / fm[0];
        m.dq[k] = s.dm[k] / fm[0];
        m.lnd[k] = s.ln_rho[k];
        m.ln_t[k] = s.ln_t[k];
        for j in 0..NAMES.len() {
            m.cell_xa_mut(k)[j] = s.x.get(j, k);
        }
    }
    m
}

fn frozen_text(d: ExtrasDirective) -> Option<String> {
    match d {
        ExtrasDirective::KeepGoing => None,
        ExtrasDirective::Terminate(t) => Some(t),
        other => panic!("frozen handler returned {other:?}"),
    }
}

fn ours(s: &State, part: i64) -> Option<String> {
    let sp = species();
    let eps =
        vec![0.0; spyres_next_engine::micro::NUM_EPS_CATEGORIES * s.n_zones()];
    let report = Report::new(s, &sp, &eps, ReportControls::default());
    let row = HistoryRow::default();
    let (derived, net) = (Derived::default(), NetOut::default());
    let view = FinishView {
        derived: &derived,
        net: &net,
        state: s,
        species: &sp,
        row: &row,
        report: &report,
        pulse: None,
        gyre_aux: None,
        drag_energy_total: None,
    };
    let mut hook = WdAic::new(part);
    match hook.check_model(&view).expect("hook") {
        StepAction::Continue => None,
        StepAction::Terminate(t) => Some(t),
    }
}

/// Each case sits just either side of one threshold of
/// `run_star_extras.f90:146-172`; `None` keeps going.
#[test]
fn wd_aic_agrees_with_the_frozen_handler_either_side_of_every_threshold() {
    let base = WdAicCentre {
        mg24: 0.001,
        na24: 0.001,
        ne20: 0.30,
        log_rho_c: 9.5,
        log_t_c: 8.5,
    };
    let cases = [
        // A=24 density gate, then the A=24 abundance limit.
        (
            WdAicCentre {
                mg24: 0.01,
                na24: 0.01,
                log_rho_c: 9.69,
                ..base
            },
            false,
        ),
        (
            WdAicCentre {
                mg24: 0.01,
                na24: 0.01,
                log_rho_c: 9.71,
                ..base
            },
            true,
        ),
        (
            WdAicCentre {
                mg24: 0.0045,
                na24: 0.0045,
                log_rho_c: 9.8,
                ..base
            },
            false,
        ),
        (
            WdAicCentre {
                mg24: 0.0055,
                na24: 0.0055,
                log_rho_c: 9.8,
                ..base
            },
            true,
        ),
        // Temperature limit, PASS and A=20 FAIL either side of 0.45 - 0.02.
        (
            WdAicCentre {
                log_t_c: 8.79,
                ..base
            },
            false,
        ),
        (
            WdAicCentre {
                log_t_c: 8.81,
                ..base
            },
            true,
        ),
        (
            WdAicCentre {
                log_t_c: 8.81,
                ne20: 0.425,
                ..base
            },
            true,
        ),
        (
            WdAicCentre {
                log_t_c: 8.81,
                ne20: 0.435,
                ..base
            },
            true,
        ),
        // Upper density limit.
        (
            WdAicCentre {
                log_rho_c: 9.99,
                ..base
            },
            false,
        ),
        (
            WdAicCentre {
                log_rho_c: 10.01,
                ..base
            },
            true,
        ),
    ];
    let mut texts = std::collections::BTreeSet::new();
    for (nz, ratio) in [(40, 1.0), (200, 0.97)] {
        for (c, stops) in &cases {
            let s = core(nz, ratio, c);
            let theirs = frozen_text(
                WdAicExtras::new().extras_check_model(&mut frozen(&s, 1)),
            );
            let mine = ours(&s, 1);
            assert_eq!(mine, theirs, "nz {nz} {c:?}");
            assert_eq!(mine.is_some(), *stops, "nz {nz} {c:?}");
            texts.extend(mine);
            // Outside the test part neither acts.
            assert_eq!(ours(&s, 0), None);
            assert_eq!(
                frozen_text(
                    WdAicExtras::new().extras_check_model(&mut frozen(&s, 0))
                ),
                None
            );
        }
    }
    // All four termination texts were reached.
    assert_eq!(texts.len(), 4, "{texts:?}");
}

/// The central means the hook tests are the frozen handler's
/// `center_avg_x` bit for bit, on a core whose centre is graded.
#[test]
fn wd_aic_central_means_match_the_frozen_center_avg_x() {
    let c = WdAicCentre {
        mg24: 0.004,
        na24: 0.002,
        ne20: 0.41,
        log_rho_c: 9.9,
        log_t_c: 8.6,
    };
    let mut s = core(300, 0.96, &c);
    let nz = s.n_zones();
    for k in nz - 20..nz {
        let f = (k + 1 - (nz - 20)) as f64 / 20.0;
        s.x.set(5, k, 0.004 * f);
        s.x.set(2, k, 1.0 - 0.41 - 0.002 - 0.004 * f);
    }
    let sp = species();
    let eps = vec![0.0; spyres_next_engine::micro::NUM_EPS_CATEGORIES * nz];
    let report = Report::new(&s, &sp, &eps, ReportControls::default());
    let row = HistoryRow::default();
    let (derived, net) = (Derived::default(), NetOut::default());
    let view = FinishView {
        derived: &derived,
        net: &net,
        state: &s,
        species: &sp,
        row: &row,
        report: &report,
        pulse: None,
        gyre_aux: None,
        drag_energy_total: None,
    };
    let got = WdAic::centre(&view).unwrap();
    let m = frozen(&s, 1);
    let dq = &m.dq[..nz];
    let cdq = m.controls.output.center_avg_value_dq;
    for (j, v) in [(3, got.ne20), (4, got.na24), (5, got.mg24)] {
        let xa: Vec<f64> = (0..nz).map(|k| s.x.get(j, k)).collect();
        let want =
            spyres_examples_extras::star_wd_hooks::center_avg_x(dq, &xa, cdq);
        assert_eq!(v.to_bits(), want.to_bits(), "{}", NAMES[j]);
    }
}

/// The inlist's edges (`inlist_cepheid_blue_loop:42-51`).
const EDGES: [f64; 8] = [3.76, 4.5, 3.83, 2.4, 3.65, 4.5, 3.77, 2.4];

/// `5M_cepheid_blue_loop` along a blue loop at `log L = 3.3`: red giant,
/// across the red edge, across the blue edge, back across the blue edge
/// (third crossing). Both handlers set the same flags at each point and
/// stop at the same point; points sit 0.003 dex from each edge, which at
/// `log L = 3.3` lie at `log T` 3.7186 (red) and 3.8000 (blue).
#[test]
fn cepheid_blue_loop_agrees_with_the_frozen_handler_along_a_loop() {
    use spyres_examples_extras::star_burn_flame::CepheidBlueLoopStarExtras;
    use spyres_extras_next::CepheidBlueLoop;
    let log_l = 3.3;
    let path = [3.66, 3.7156, 3.7216, 3.76, 3.797, 3.803, 3.82, 3.803, 3.797];
    let mut ctrl = StarControls {
        x_ctrl: vec![0.0; 100],
        ..StarControls::default()
    };
    ctrl.x_ctrl[1..9].copy_from_slice(&EDGES);
    let mut m = StarModel::new(4, Vec::new(), StarJobControls::default(), ctrl);
    let mut theirs = CepheidBlueLoopStarExtras::new();
    let mut ours = CepheidBlueLoop {
        edges: EDGES,
        crossed_red: false,
        crossed_blue: false,
    };
    let mut stops = Vec::new();
    for (i, &log_t) in path.iter().enumerate() {
        m.teff = 10f64.powf(log_t);
        m.lum[0] = 10f64.powf(log_l) * spyres_next_star::consts::L_SUN;
        let t = frozen_text(theirs.extras_check_model(&mut m)).is_some();
        // The hook's own inputs, as the frozen handler forms them.
        let o = ours.test(m.teff.log10(), m.surface_l_lsun().log10());
        assert_eq!(o, t, "point {i} log T {log_t}");
        if o {
            stops.push(i);
        }
    }
    // Stops only once back inside the blue edge after crossing it.
    assert_eq!(stops, vec![8]);
    assert!(ours.crossed_red && ours.crossed_blue);
}

/// `cburn_inward`: a CO core whose cells outside a flame hold
/// carbon-burning ash (ne20 > na23 > mg24, no he4), and the flame moves
/// inward step by step from 0.9 to 0.3 of the star's mass. The ignition
/// test agrees with
/// the frozen `has_ignited` cell by cell, and the hook stops on the same
/// step as the frozen handler, once the flame is inside half the ignition
/// mass.
#[test]
fn cburn_inward_agrees_with_the_frozen_handler_as_the_flame_moves_in() {
    use spyres_examples_extras::star_burn_flame::{
        has_ignited as frozen_ignited, CburnInwardStarExtras,
    };
    use spyres_extras_next::{has_ignited, CburnInward};
    const N: [&str; 7] = ["h1", "he4", "c12", "o16", "ne20", "na23", "mg24"];
    const AA: [f64; 7] = [1.0, 4.0, 12.0, 16.0, 20.0, 23.0, 24.0];
    const ZZ: [f64; 7] = [1.0, 2.0, 6.0, 8.0, 10.0, 11.0, 12.0];
    let nz = 120;
    let sp = Species::new(
        N.iter().map(|s| (*s).to_owned()).collect(),
        AA.to_vec(),
        ZZ.to_vec(),
    )
    .unwrap();
    let dm: Vec<f64> = vec![1.1 * 1.989e33 / nz as f64; nz];
    let fm = face_masses(&dm);
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<_> = N
        .iter()
        .map(|n| cat.get_nuclide_index(n).unwrap())
        .collect();
    let mut ctrl = StarControls {
        x_integer_ctrl: vec![0; 100],
        ..StarControls::default()
    };
    ctrl.x_integer_ctrl[0] = 2;
    let mut theirs = CburnInwardStarExtras::new();
    let mut fm_model =
        StarModel::new(nz, chem_id, StarJobControls::default(), ctrl);
    theirs.extras_startup(&mut fm_model, false).unwrap();
    let mut ours = CburnInward::new(2);
    let mut stops = Vec::new();
    for (step, q_flame) in [0.9, 0.8, 0.7, 0.6, 0.5, 0.42, 0.38, 0.3]
        .iter()
        .enumerate()
    {
        // He envelope outside q = 0.95; ash between it and the flame;
        // unburnt CO inside the flame.
        let mut x = SpeciesMajor::zeros(N.len(), nz);
        let mut eps = vec![0.0; nz];
        let mut neu = vec![0.0; nz];
        for k in 0..nz {
            let q = (fm[k] - 0.5 * dm[k]) / fm[0];
            let v = if q > 0.95 {
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            } else if q > *q_flame {
                [0.0, 0.0, 0.05, 0.55, 0.3, 0.06, 0.04]
            } else {
                [0.0, 0.0, 0.45, 0.53, 0.02, 0.0, 0.0]
            };
            for (j, xv) in v.iter().enumerate() {
                x.set(j, k, *xv);
            }
            // Net heating in the ash, cooling in front (the sign test).
            eps[k] = if q > *q_flame { 1e6 } else { 0.5 };
            neu[k] = if q > *q_flame { 1e3 } else { 2.0 + k as f64 };
        }
        let s = State {
            ln_rho: (0..nz).map(|k| 13.0 + 0.05 * k as f64).collect(),
            ln_t: vec![20.0; nz],
            ln_r: vec![20.0; nz],
            lum: vec![1e33; nz],
            x,
            dm: dm.clone(),
            ..State::default()
        };
        // The frozen model of the same cells.
        let m = &mut fm_model;
        m.xmstar = fm[0];
        m.mstar = fm[0];
        for k in 0..nz {
            m.q[k] = fm[k] / fm[0];
            m.dq[k] = dm[k] / fm[0];
            m.m[k] = fm[k];
            m.rho[k] = s.ln_rho[k].exp();
            m.eps_nuc[k] = eps[k];
            m.non_nuc_neu[k] = neu[k];
            for j in 0..N.len() {
                m.cell_xa_mut(k)[j] = s.x.get(j, k);
            }
        }
        let e = vec![0.0; spyres_next_engine::micro::NUM_EPS_CATEGORIES * nz];
        let report = Report::new(&s, &sp, &e, ReportControls::default());
        let co = report.co_core_mass().unwrap();
        for k in 0..nz {
            let o = has_ignited(co, fm[k], eps[k] - neu[k], |n| {
                sp.index(n).map(|j| s.x.get(j, k))
            })
            .unwrap();
            assert_eq!(
                o,
                frozen_ignited(m, k).unwrap(),
                "step {step} cell {k}"
            );
        }
        let t = frozen_text(theirs.extras_finish_step(m)).is_some();
        let rho: Vec<f64> = s.ln_rho.iter().map(|v| v.exp()).collect();
        let o = ours
            .step(&fm, &rho, co, |k| {
                has_ignited(co, fm[k], eps[k] - neu[k], |n| {
                    sp.index(n).map(|j| s.x.get(j, k))
                })
            })
            .unwrap();
        assert_eq!(o, t, "step {step} q_flame {q_flame}");
        if o {
            stops.push(step);
        }
    }
    // Ignition at q = 0.9; inside half of it from q = 0.42 on.
    assert!(ours.ign_mass > 0.0);
    assert_eq!(stops.first(), Some(&5), "{stops:?}");
}
