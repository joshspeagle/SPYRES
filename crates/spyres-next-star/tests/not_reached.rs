// SPDX-License-Identifier: GPL-3.0-or-later
//! A missing feature whose condition is met stops the run with an error on
//! that step (`#2225`, case intake class *not reached*); a condition not
//! met leaves the run as it was, bit for bit.

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::YEAR;
use spyres_next_star::not_reached::{NotReached, Reach};
use spyres_next_star::run::{evolve, HistoryRow, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 4;

fn run(cfg: &StarConfig) -> RunOutput {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    evolve::<Exact>(cfg, start, 0.0, STEPS, |_, _, _| {}).expect("run")
}

fn guard(reach: Reach) -> NotReached {
    NotReached {
        control: "teff_lower_limit".to_owned(),
        reach,
        lacks: "stop condition not implemented (P11)".to_owned(),
    }
}

/// Rows as text, which gives every bit of a number and, unlike `==`,
/// calls two NaN equal (the start row's `conv_mx` columns are NaN).
fn text(rows: &[HistoryRow]) -> String {
    format!("{rows:?}")
}

#[test]
fn a_condition_met_stops_the_run_on_that_step_and_one_never_met_changes_nothing(
) {
    let base = StarConfig::new("basic.net", 0.02, 1.89);
    let plain = run(&base);
    assert_eq!(plain.steps.len() as u64, STEPS);
    assert!(plain.not_reached.is_none());
    // Never met on the main sequence: the run is the same, bit for bit.
    let mut cfg = base.clone();
    cfg.not_reached = vec![guard(Reach::TeffAtMost(10.0))];
    let same = run(&cfg);
    assert!(same.not_reached.is_none());
    assert_eq!(text(&same.history), text(&plain.history));
    // Met once the star is older than the second step's age.
    let age = plain.history[2].star_age;
    cfg.not_reached = vec![guard(Reach::AgeAtLeast(age))];
    let stopped = run(&cfg);
    assert_eq!(stopped.steps.len(), 2, "{}", stopped.stop);
    assert_eq!(text(&stopped.history), text(&plain.history[..3]));
    assert_eq!(
        stopped.not_reached.as_ref().map(|g| g.control.as_str()),
        Some("teff_lower_limit")
    );
    assert!(stopped.stop.starts_with("not reached: teff_lower_limit"));
}

#[test]
fn each_test_is_mesa_s_comparison_on_the_row() {
    let plain = run(&StarConfig::new("basic.net", 0.02, 1.89));
    let r = plain.history[1];
    let teff = Exact::pow(10.0, r.log_teff);
    for (reach, met) in [
        (Reach::LogTeffAtMost(r.log_teff), true),
        (Reach::LogTeffAtLeast(r.log_teff + 1e-9), false),
        (Reach::TeffAtMost(teff * 1.001), true),
        (Reach::TeffAtLeast(teff * 1.001), false),
        (Reach::LogLAtMost(r.log_l), true),
        (Reach::MassAtMost(r.star_mass), true),
        (Reach::MassAtLeast(r.star_mass * 1.001), false),
        (Reach::AgeAtLeast(r.star_age), true),
        (
            Reach::CenterH1He4Below {
                h1: 0.01,
                he4: 1e-4,
            },
            false,
        ),
        (
            Reach::CenterH1He4Below {
                h1: r.center_h1 * 1.001,
                he4: r.center_he4 * 1.001,
            },
            true,
        ),
        (Reach::CenterLogTAbove(r.log_center_t - 1e-9), true),
        (Reach::CenterLogTAbove(r.log_center_t), false),
        (Reach::ZonesAbove(r.num_zones as f64 - 1.0), true),
        (Reach::ZonesAbove(r.num_zones as f64), false),
        // Conditions on cells never hold on the row alone.
        (Reach::MaxLogTAbove(0.0), false),
        (Reach::MaxAbarAbove(0.0), false),
    ] {
        assert_eq!(reach.met(&r), met, "{reach:?}");
    }
}

#[test]
fn a_condition_on_cells_stops_the_run_naming_the_cell_and_its_value() {
    let base = StarConfig::new("basic.net", 0.02, 1.89);
    let plain = run(&base);
    // The centre is the hottest cell of a main-sequence star.
    let lgt = plain.history[1].log_center_t;
    let mut cfg = base.clone();
    cfg.not_reached = vec![guard(Reach::MaxLogTAbove(lgt + 1.0))];
    let same = run(&cfg);
    assert!(same.not_reached.is_none());
    assert_eq!(text(&same.history), text(&plain.history));
    // Below the first step's central log T: met on that step, at the
    // centre or the first cell above the bound.
    cfg.not_reached = vec![guard(Reach::MaxLogTAbove(lgt - 1e-3))];
    let stopped = run(&cfg);
    assert_eq!(stopped.steps.len(), 1, "{}", stopped.stop);
    assert!(stopped.stop.contains(" at cell "), "{}", stopped.stop);
    // abar of H and He lies between 1 and 4.
    cfg.not_reached = vec![guard(Reach::MaxAbarAbove(4.0))];
    assert!(run(&cfg).not_reached.is_none());
    cfg.not_reached = vec![guard(Reach::MaxAbarAbove(1.0))];
    let stopped = run(&cfg);
    assert_eq!(stopped.steps.len(), 1, "{}", stopped.stop);
    assert!(stopped.stop.contains(" at cell 0 "), "{}", stopped.stop);
}
