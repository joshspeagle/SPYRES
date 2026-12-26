// SPDX-License-Identifier: GPL-3.0-or-later
//! The history row's composition term formed only where the row reads it
//! (`#2225`): [`WindowedTerm`] gives the full term's bits on every face it
//! is asked about, for any order of asking, and the windowed row is the
//! full row bit for bit.

use std::sync::OnceLock;

use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::ledoux::Smoothing;
use spyres_next_star::ledoux_term::{composition_term, WindowedTerm};
use spyres_next_star::run::{HistoryRow, Micro};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn ledoux_config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.criterion = spyres_next_star::mlt::Criterion::Ledoux(
        spyres_next_star::mlt::LedouxMlt::default(),
    );
    cfg
}

/// A zero-age star with composition gradients of several strengths put
/// into it (hydrogen traded for helium), so the unsmoothed term has runs
/// above a threshold of many lengths: a long ramp, a weak ramp, an
/// alternating stretch of short runs and single steps.
fn graded() -> &'static (State, (Derived, NetOut), Micro) {
    static S: OnceLock<(State, (Derived, NetOut), Micro)> = OnceLock::new();
    S.get_or_init(|| {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1e6 * YEAR;
        let micro = Micro::new(&ledoux_config()).expect("microphysics");
        let (h, he) = (micro.net.species.h1, micro.net.species.he4);
        let nz = s.n_zones();
        let mut dx = vec![0.0_f64; nz];
        let mut acc = 0.0_f64;
        for (k, d) in dx.iter_mut().enumerate() {
            let f = k as f64 / nz as f64;
            // Per-cell steps in X: strong ramp, weak ramp, alternating
            // strong and zero, isolated single steps.
            let step = if (0.55..0.7).contains(&f) {
                4e-3
            } else if (0.3..0.4).contains(&f) {
                2e-4
            } else if (0.75..0.85).contains(&f) {
                if (k / 3) % 2 == 0 {
                    3e-3
                } else {
                    0.0
                }
            } else if (0.1..0.25).contains(&f) && k % 17 == 0 {
                5e-3
            } else {
                0.0
            };
            acc += step;
            *d = acc;
        }
        for k in 0..nz {
            let x = s.x.get(h, k);
            let take = dx[k].min(0.9 * x);
            s.x.set(h, k, x - take);
            s.x.set(he, k, s.x.get(he, k) + take);
        }
        let eval = micro.evaluate(&s).expect("evaluate");
        (s, eval, micro)
    })
}

/// Runs `[a, b]` (inclusive) of `|raw| >= threshold`.
fn runs(raw: &[f64], threshold: f64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (k, v) in raw.iter().enumerate() {
        match (v.abs() >= threshold, start) {
            (true, None) => start = Some(k),
            (false, Some(a)) => {
                out.push((a, k - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(a) = start {
        out.push((a, raw.len() - 1));
    }
    out
}

/// The smoothings checked: MESA's default (one run over the whole star),
/// none, and a threshold at the median of the nonzero `|B|` with the lab
/// cases' window of 10, which splits the star into runs of many lengths.
fn smoothings(raw: &[f64]) -> Vec<Smoothing> {
    let mut nonzero: Vec<f64> =
        raw.iter().map(|v| v.abs()).filter(|v| *v > 0.0).collect();
    nonzero.sort_by(f64::total_cmp);
    let median = nonzero[nonzero.len() / 2];
    vec![
        Smoothing::default(),
        Smoothing {
            num_cells: 0,
            threshold: 0.0,
        },
        Smoothing {
            num_cells: 10,
            threshold: median,
        },
    ]
}

fn eq_bits(a: f64, b: f64, what: &str) {
    assert_eq!(
        a.to_bits(),
        b.to_bits(),
        "{what}: windowed {a:e}, full {b:e}"
    );
}

#[test]
fn windowed_term_gives_the_full_terms_bits_on_every_face_in_any_order() {
    let (s, (d, _), micro) = graded();
    let eos = &micro.ledoux.as_ref().expect("ledoux").0;
    let nz = s.n_zones();
    let raw = composition_term::<Exact>(
        s,
        d,
        eos,
        Smoothing {
            num_cells: 0,
            threshold: 0.0,
        },
    )
    .expect("raw");
    for sm in smoothings(&raw) {
        let full = composition_term::<Exact>(s, d, eos, sm).expect("full");
        let rs = runs(&raw, sm.threshold);
        if sm.num_cells == 10 {
            // Not vacuous: runs longer than the window and runs shorter.
            let long = rs.iter().filter(|(a, b)| b - a > 20).count();
            let short = rs.iter().filter(|(a, b)| b - a < 20 && b > a).count();
            assert!(long >= 1 && short >= 3, "runs {rs:?}");
        }
        // Every face, centre outwards (a star convecting throughout, as
        // the core walk reads it), then surface inwards on a fresh term.
        let mut w = WindowedTerm::<Exact>::new(s, d, eos, sm);
        for k in (1..nz).rev() {
            let v = w.at_walking(k, true).expect("outward");
            eq_bits(v, full[k], &format!("{sm:?} outward face {k}"));
        }
        let mut w = WindowedTerm::<Exact>::new(s, d, eos, sm);
        for k in 1..nz {
            let v = w.at_walking(k, false).expect("inward");
            eq_bits(v, full[k], &format!("{sm:?} inward face {k}"));
        }
        // Faces asked one at a time, in a scattered order.
        let mut w = WindowedTerm::<Exact>::new(s, d, eos, sm);
        for i in 0..nz {
            let k = (i * 7919) % nz;
            eq_bits(w.at(k).expect("at"), full[k], &format!("{sm:?} at {k}"));
        }
        // Walks that stop inside a run, at its second face and at its
        // middle, from either side: only the walked faces, their windows
        // and one block are formed.
        for &(a, b) in rs.iter().filter(|(a, b)| b - a >= 4 && *a > 0) {
            for stop in [a + 1, (a + b) / 2, b - 1] {
                let mut w = WindowedTerm::<Exact>::new(s, d, eos, sm);
                for k in (stop..nz).rev() {
                    let v = w.at_walking(k, true).expect("core walk");
                    eq_bits(v, full[k], &format!("{sm:?} core walk {k}"));
                }
                let walked = (nz - stop) as u64;
                let bound = walked + sm.num_cells as u64 + 16;
                assert!(w.faces <= bound, "{} faces > {bound}", w.faces);
                let mut w = WindowedTerm::<Exact>::new(s, d, eos, sm);
                for k in 1..=stop {
                    let v = w.at_walking(k, false).expect("envelope walk");
                    eq_bits(v, full[k], &format!("{sm:?} env walk {k}"));
                }
                let bound = stop as u64 + sm.num_cells as u64 + 16;
                assert!(w.faces <= bound, "{} faces > {bound}", w.faces);
            }
        }
    }
}

fn row_of(
    s: &State,
    eval: &(Derived, NetOut),
    micro: &Micro,
    cfg: &StarConfig,
) -> (String, String, u64) {
    let glc = micro.composition_term(s, &eval.0).expect("term");
    let full = HistoryRow::of_evaluated(
        &micro.net.species,
        s,
        s.dt,
        eval,
        cfg.conv,
        &glc,
        3,
        1,
    );
    let (win, calls) = micro
        .history_row(s, s.dt, eval, cfg.conv, (3, 1), (true, true))
        .expect("windowed row");
    (format!("{win:?}"), format!("{full:?}"), calls)
}

#[test]
fn windowed_row_is_the_full_row_bit_for_bit() {
    let cfg = ledoux_config();
    let (s, eval, micro) = graded();
    let raw = composition_term::<Exact>(
        s,
        &eval.0,
        &micro.ledoux.as_ref().expect("ledoux").0,
        Smoothing {
            num_cells: 0,
            threshold: 0.0,
        },
    )
    .expect("raw");
    for sm in smoothings(&raw) {
        let mut m = micro.clone();
        m.ledoux.as_mut().expect("ledoux").1 = sm;
        let (win, full, calls) = row_of(s, eval, &m, &cfg);
        assert_eq!(win, full, "{sm:?}");
        assert!(calls > 0 || sm.num_cells == 0, "{sm:?}: no EOS calls");

        // Every face convects (the luminosity raised a thousandfold, so
        // grad_rad exceeds grad_L everywhere): both walks read every face.
        let mut hot = s.clone();
        for l in &mut hot.lum {
            *l *= 1e3;
        }
        let (win, full, _) = row_of(&hot, eval, &m, &cfg);
        assert_eq!(win, full, "{sm:?} convecting throughout");
        let core: f64 = hot.dm[1..].iter().rev().sum();
        let row = m
            .history_row(&hot, hot.dt, eval, cfg.conv, (3, 1), (true, true))
            .expect("row")
            .0;
        assert_eq!(
            row.mass_conv_core.to_bits(),
            (core / spyres_next_star::consts::M_SUN).to_bits(),
            "{sm:?}: not convecting throughout"
        );
    }
    // Under the Schwarzschild criterion there is no term to form.
    let mut m = micro.clone();
    m.ledoux = None;
    let (win, full, calls) = row_of(s, eval, &m, &cfg);
    assert_eq!(win, full);
    assert_eq!(calls, 0);
}

#[test]
fn a_skipped_walk_leaves_only_its_own_mass_unset() {
    // With the mixing table the core and envelope masses come from the
    // table: the row skips either walk with its composition term (both:
    // no term at all), and every other column is the full row's. On the star that convects throughout the
    // envelope walk still reads every face.
    let cfg = ledoux_config();
    let (s, eval, micro) = graded();
    let mut hot = s.clone();
    for l in &mut hot.lum {
        *l *= 1e3;
    }
    for st in [s, &hot] {
        let glc = micro.composition_term(st, &eval.0).expect("term");
        let mut full = HistoryRow::of_evaluated(
            &micro.net.species,
            st,
            st.dt,
            eval,
            cfg.conv,
            &glc,
            3,
            1,
        );
        let row = |walks| {
            micro
                .history_row(st, st.dt, eval, cfg.conv, (3, 1), walks)
                .expect("row")
        };
        let (with, calls_with) = row((true, true));
        let (no_core, calls_no_core) = row((false, true));
        let (no_env, calls_no_env) = row((true, false));
        let (neither, calls_neither) = row((false, false));
        assert!(no_core.mass_conv_core.is_nan());
        assert!(no_env.mass_conv_env.is_nan());
        assert!(calls_no_core <= calls_with && calls_no_env <= calls_with);
        assert_eq!(calls_neither, 0);
        assert_eq!(format!("{with:?}"), format!("{full:?}"));
        let core = full.mass_conv_core;
        full.mass_conv_core = f64::NAN;
        assert_eq!(format!("{no_core:?}"), format!("{full:?}"));
        full.mass_conv_env = f64::NAN;
        assert_eq!(format!("{neither:?}"), format!("{full:?}"));
        full.mass_conv_core = core;
        assert_eq!(format!("{no_env:?}"), format!("{full:?}"));
    }
}

#[test]
fn walked_convective_masses_are_marked_unset_while_the_state_rotates() {
    // The walks form their faces without the rotation's `grad_rad` factor
    // (`#2225`, S1b), so with `j_rot` on the state both walked masses are
    // written `NaN`, in the full row and the windowed one, and every other
    // column is the row of the state without rotation.
    let cfg = ledoux_config();
    let (s, eval, micro) = graded();
    let mut spun = s.clone();
    spun.j_rot = Some(vec![1e15; s.n_zones()]);
    let glc = micro.composition_term(s, &eval.0).expect("term");
    let full = |st: &State| {
        HistoryRow::of_evaluated(
            &micro.net.species,
            st,
            st.dt,
            eval,
            cfg.conv,
            &glc,
            3,
            1,
        )
    };
    let windowed = |st: &State| {
        micro
            .history_row(st, st.dt, eval, cfg.conv, (3, 1), (true, true))
            .expect("row")
            .0
    };
    for (plain, rot) in [(full(s), full(&spun)), (windowed(s), windowed(&spun))]
    {
        assert!(plain.mass_conv_core.is_finite());
        assert!(plain.mass_conv_env.is_finite());
        assert!(rot.mass_conv_core.is_nan() && rot.mass_conv_env.is_nan());
        let mut unmarked = rot;
        unmarked.mass_conv_core = plain.mass_conv_core;
        unmarked.mass_conv_env = plain.mass_conv_env;
        assert_eq!(format!("{unmarked:?}"), format!("{plain:?}"));
    }
}
