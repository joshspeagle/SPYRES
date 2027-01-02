// SPDX-License-Identifier: GPL-3.0-or-later
//! The second-order backward difference of the total-energy form
//! ([`TimeScheme::Bdf2`], `#2225`): the run's energy ledger.
//!
//! Under BDF2 a step's balance holds `a (E^{n+1} - E^n) - b (E^n -
//! E^{n-1}) = dt (sources - L - W_0)`, so the change of total energy over a
//! step is not the step's own fluxes: the ledger carries the recurrence
//! `L_n = (flux_n + b L_{n-1}) / a`. The oracle is the change of total
//! energy from the states alone (fresh EOS, MESA's cell potential energy),
//! summed over the run, against the recurrence summed over the run; a held
//! change that a remesh did not carry conservatively (planted here as a
//! scale on the remapped changes) shows as a gap between them.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{G, YEAR};
use spyres_next_star::physics::{
    bdf2_choice, bdf2_flip_share, bdf2_weights, face_masses, start_radii,
    start_radii_shaped, EnergyForm, TimeScheme, BDF2_FLIP_SHARE,
    BDF2_MAX_RATIO,
};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, Micro, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 12;

fn run(set: impl Fn(&mut StarConfig)) -> (StarConfig, Vec<State>, RunOutput) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.time_scheme = TimeScheme::Bdf2;
    cfg.row_micro = RowMicro::Fresh;
    cfg.mesh_smooth_planner = false;
    cfg.mesh_smooth_delta_scale = 1.0;
    cfg.mesh_smooth_target_ratio_cap = None;
    cfg.mix_carries_heat = false;
    set(&mut cfg);
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let mut states = vec![s.clone()];
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, st| {
        states.push(st.clone());
    })
    .expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    (cfg, states, out)
}

#[test]
fn bdf2_with_mix_carries_heat_is_refused() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.time_scheme = TimeScheme::Bdf2;
    assert!(cfg.mix_carries_heat);
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let err = evolve::<Exact>(&cfg, s, 0.0, 1, |_, _, _| {})
        .expect_err("bdf2 + mix_carries_heat must fail")
        .to_string();
    assert!(err.contains("Bdf2"), "{err}");
    assert!(err.contains("+1.314e-5"), "{err}");
}

/// Internal plus potential energy of `s` (erg).
fn total(micro: &Micro, s: &State) -> f64 {
    let (d, _) = micro.evaluate(s).expect("evaluate");
    let m = face_masses(&s.dm);
    let n = s.n_zones();
    (0..n)
        .map(|k| {
            let inner = if k + 1 < n {
                m[k + 1] / Exact::exp(s.ln_r[k + 1])
            } else {
                0.0
            };
            s.dm[k]
                * (d.eos.e.val[k]
                    - 0.5 * G * (m[k] / Exact::exp(s.ln_r[k]) + inner))
        })
        .sum()
}

/// Over the run: `(sum of the recurrence, sum of the states' changes,
/// energy radiated)` (erg), and the number of BDF2 steps.
fn ledger(out: &RunOutput) -> (f64, f64, f64, usize) {
    let (mut rec, mut act, mut rad, mut prev, mut n) = (0.0, 0.0, 0.0, 0.0, 0);
    for r in &out.steps {
        let l = r.ledger.expect("ledger");
        let ln = (l.flux_dt + l.b * prev) / l.a;
        rec += ln;
        act += l.actual;
        prev = ln;
        rad += r.dt * r.energy.expect("energy check").2;
        n += usize::from(l.b != 0.0);
    }
    (rec, act, rad, n)
}

#[test]
fn without_a_remesh_or_wind_the_states_total_energy_change_over_the_run_equals_the_recurrence(
) {
    let (cfg, st, out) = run(|c| c.remesh = false);
    let micro = Micro::new(&cfg).expect("micro");
    let (rec, act, rad, n) = ledger(&out);
    let states = total(&micro, &st[st.len() - 1]) - total(&micro, &st[0]);
    eprintln!(
        "bdf2 steps {n}; radiated {rad:.6e}; states {:+.3e} actual {:+.3e} recurrence {:+.3e} (of radiated)",
        states / rad,
        act / rad,
        rec / rad
    );
    assert!(
        n + 1 >= STEPS as usize,
        "BDF2 off on {} steps",
        STEPS as usize - n
    );
    assert!(
        (states - act).abs() < 1e-8 * rad,
        "states {states:e} vs actual {act:e}"
    );
    assert!(
        (rec - states).abs() < 1e-6 * rad,
        "recurrence {rec:e} vs states {states:e}"
    );
}

#[test]
fn with_remesh_and_wind_the_kept_materials_energy_change_over_the_run_equals_the_recurrence(
) {
    // Both ways of splitting a cell: children copying the parent, and
    // children with slopes (`#2225`).
    for slopes in [false, true] {
        let (_, _, out) = run(|c| {
            c.remesh = true;
            c.mesh_split_slopes = slopes;
            c.reimers_eta = 1e1;
            c.cool_wind_full_on_t = 1e9;
            // The history carried through every remesh is under test, so
            // no step takes the order choice (tested below).
            c.bdf_flip_share = 1.0;
        });
        let remeshed = out.steps.iter().filter(|r| r.remap.is_some()).count();
        let (rec, act, rad, n) = ledger(&out);
        eprintln!(
            "slopes {slopes}: bdf2 steps {n}, remeshed {remeshed}; actual {:+.3e} recurrence {:+.3e} gap {:+.3e} (of radiated)",
            act / rad,
            rec / rad,
            (rec - act) / rad
        );
        assert!(remeshed > 0, "no remesh: the check is empty");
        assert!(
            n + 1 >= STEPS as usize,
            "slopes {slopes}: BDF2 off on {} steps",
            STEPS as usize - n
        );
        assert!(
            (rec - act).abs() < 1e-6 * rad,
            "slopes {slopes}: recurrence {rec:e} vs states {act:e}"
        );
    }
}

#[test]
fn a_held_change_scaled_through_a_remesh_shows_as_a_gap_in_the_run_ledger() {
    // Both ways of splitting a cell (`#2225`).
    for slopes in [false, true] {
        let set = |f: f64| {
            move |c: &mut StarConfig| {
                c.remesh = true;
                c.mesh_split_slopes = slopes;
                c.bdf_history_fault = f;
                // The history carried through every remesh is under test,
                // so no step takes the order choice (tested below).
                c.bdf_flip_share = 1.0;
            }
        };
        let (_, _, clean) = run(set(0.0));
        let (_, _, bad) = run(set(1e-2));
        let gap = |o: &RunOutput| {
            let (rec, act, rad, _) = ledger(o);
            (rec - act).abs() / rad
        };
        let (g0, g1) = (gap(&clean), gap(&bad));
        eprintln!(
            "slopes {slopes}: gap of radiated: clean {g0:.3e}, planted {g1:.3e}"
        );
        // Measured: clean 2.1e-10, planted 1.0e-6 of the energy radiated
        // with children copying the parent; clean 2.6e-10, planted 1.2e-6
        // with slopes.
        assert!(
            g1 > 1e-7 && g1 > 1e3 * g0,
            "slopes {slopes}: planted fault hidden: {g1:e} vs {g0:e}"
        );
        assert!(g0 < 1e-8, "slopes {slopes}: clean ledger gap {g0:e}");
    }
}

/// The previous radii at a face that a split put inside an old cell
/// (`#2225`): by mass, `r^3` takes the face's share of the cell's mass;
/// shaped, its share of the volume of a state on the new faces, so that a
/// state on the new faces is carried onto itself. Faces on old faces keep
/// their radii.
#[test]
fn previous_radii_inside_a_split_cell_follow_the_shape_states_volume_fractions()
{
    // Old faces at 3 g and 1 g with radii 3 and 1 cm; a split adds a face
    // at 2 g, where a shape state on the new faces puts 2.5 cm.
    let (m_start, r_start) = ([3.0, 1.0], [3.0_f64, 1.0]);
    let ln_r_start = r_start.map(Exact::ln);
    let m = [3.0, 2.0, 1.0];
    let ln_shape = [3.0_f64, 2.5, 1.0].map(Exact::ln);
    let by_mass = start_radii(&m, &m_start, &ln_r_start);
    let shaped = start_radii_shaped(&m, &m_start, &ln_r_start, &ln_shape);
    // By mass: r^3 = 1 + (1/2) 26 = 14; shaped: f = (2.5^3 - 1) / 26, so
    // r^3 = 2.5^3.
    assert!((by_mass[1] - Exact::pow(14.0, 1.0 / 3.0)).abs() < 1e-15 * 3.0);
    assert!(
        (shaped[1] - 2.5).abs() < 4.0 * f64::EPSILON * 2.5,
        "shaped {}",
        shaped[1]
    );
    for k in [0, 2] {
        assert_eq!(shaped[k].to_bits(), by_mass[k].to_bits(), "face {k}");
    }
}

// The scheme of one try ([`bdf2_choice`]): the weights under BDF2, or the
// reason for backward Euler that the run counts (`#2225`). A retry is a
// try with the cut step; nothing about the rejection enters the choice.

const DT_PREV: f64 = 1e10;

#[test]
fn the_first_step_and_a_step_without_history_on_the_mesh_take_backward_euler_with_their_reason(
) {
    assert_eq!(bdf2_choice(Err("first step"), DT_PREV), Err("first step"));
    assert_eq!(
        bdf2_choice(Err("no history on this mesh"), 0.5 * DT_PREV),
        Err("no history on this mesh")
    );
}

#[test]
fn a_retry_below_the_ratio_cut_off_keeps_bdf2_with_the_weights_of_its_own_ratio(
) {
    // First try at w = 1.4 (BDF2), rejected; the retry at half the step.
    assert_eq!(
        bdf2_choice(Ok(DT_PREV), 1.4 * DT_PREV),
        Ok(bdf2_weights(1.4))
    );
    assert_eq!(
        bdf2_choice(Ok(DT_PREV), 0.7 * DT_PREV),
        Ok(bdf2_weights(0.7))
    );
    // A retry after a retry: a quarter of the first step.
    assert_eq!(
        bdf2_choice(Ok(DT_PREV), 0.35 * DT_PREV),
        Ok(bdf2_weights(0.35))
    );
}

#[test]
fn a_retry_above_the_ratio_cut_off_takes_backward_euler_until_a_retry_falls_below_it(
) {
    // First try at w = 4 and the retry at w = 2: both above the cut-off.
    assert_eq!(bdf2_choice(Ok(DT_PREV), 4.0 * DT_PREV), Err("step ratio"));
    assert_eq!(bdf2_choice(Ok(DT_PREV), 2.0 * DT_PREV), Err("step ratio"));
    // The retry after that, at w = 1: BDF2 again.
    assert_eq!(
        bdf2_choice(Ok(DT_PREV), 1.0 * DT_PREV),
        Ok(bdf2_weights(1.0))
    );
}

#[test]
fn the_ratio_cut_off_itself_keeps_bdf2_and_a_ratio_that_is_not_a_number_does_not(
) {
    assert_eq!(
        bdf2_choice(Ok(DT_PREV), BDF2_MAX_RATIO * DT_PREV),
        Ok(bdf2_weights(BDF2_MAX_RATIO))
    );
    assert_eq!(bdf2_choice(Ok(f64::NAN), DT_PREV), Err("step ratio"));
    // A step grown by exactly the limit passes for any step before it, also
    // where the quotient rounds to above the limit.
    let mut above = 0;
    for j in 0..1000 {
        let prev = DT_PREV * (1.0 + f64::from(j) * 1.234_567_89e-3);
        let dt = BDF2_MAX_RATIO * prev;
        above += u32::from(dt / prev > BDF2_MAX_RATIO);
        assert!(bdf2_choice(Ok(prev), dt).is_ok(), "{prev:e}");
    }
    assert!(above > 0, "no quotient rounds up: the case is not tested");
}

// The whole-step order choice ([`bdf2_flip_share`], `#2225`): backward
// Euler for a step whose carried change turns against the change before
// it in more than a share of `sum dm |de|`.

#[test]
fn the_flip_share_is_the_mass_weighted_share_of_the_change_in_cells_that_turn_sign(
) {
    // Cells of 3, 2 and 1 g (face masses 6, 3, 1 from the surface);
    // `dm |de|` = 3, 4, 3 of 10; cells 1 and 2 turn sign: 7 / 10.
    let m = [6.0, 3.0, 1.0];
    let s = bdf2_flip_share(&[1.0, -2.0, 3.0], &[1.0, 1.0, -1.0], &m);
    assert_eq!(s.to_bits(), (7.0_f64 / 10.0).to_bits());
    // A step ratio only scales the change before: the share stays.
    let s2 = bdf2_flip_share(&[1.0, -2.0, 3.0], &[2.5, 2.5, -2.5], &m);
    assert_eq!(s2.to_bits(), s.to_bits());
    // Same signs everywhere, a cell without change, or no change at all.
    assert_eq!(
        bdf2_flip_share(&[1.0, -2.0, 0.0], &[3.0, -1.0, -4.0], &m),
        0.0
    );
    assert_eq!(bdf2_flip_share(&[0.0; 3], &[1.0, -1.0, 1.0], &m), 0.0);
    assert!((0.0..1.0).contains(&BDF2_FLIP_SHARE));
}

/// Steps of `out` by scheme: (BDF2, backward Euler by the order choice,
/// backward Euler otherwise).
fn by_scheme(out: &RunOutput) -> (usize, usize, usize) {
    let (mut b2, mut flip, mut other) = (0, 0, 0);
    for r in &out.steps {
        match r.scheme {
            Some("bdf2") => b2 += 1,
            Some("sign flip") => flip += 1,
            _ => other += 1,
        }
    }
    (b2, flip, other)
}

#[test]
fn a_share_of_one_never_takes_the_order_choice_and_a_share_of_zero_takes_it_with_the_ledger_closed(
) {
    let wind = |c: &mut StarConfig, share: f64| {
        c.remesh = true;
        c.reimers_eta = 1e1;
        c.cool_wind_full_on_t = 1e9;
        c.bdf_flip_share = share;
    };
    let (_, _, never) = run(|c| wind(c, 1.0));
    let (b2, flip, other) = by_scheme(&never);
    eprintln!("share 1: bdf2 {b2} sign flip {flip} other {other}");
    assert_eq!(flip, 0, "share 1 took the order choice");
    let (_, _, always) = run(|c| wind(c, 0.0));
    let (b2, flip, other) = by_scheme(&always);
    let (rec, act, rad, _) = ledger(&always);
    eprintln!(
        "share 0: bdf2 {b2} sign flip {flip} other {other}; gap {:+.3e} (of radiated)",
        (rec - act) / rad
    );
    assert!(
        flip > 0,
        "share 0 never took the order choice: the check is empty"
    );
    assert!(
        (rec - act).abs() < 1e-6 * rad,
        "share 0: recurrence {rec:e} vs states {act:e}"
    );
}
