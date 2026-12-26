// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_zams` from its own inlists (`#2225`): the pre-main-sequence build,
//! MESA's relaxes after it (`init.f90:1077-1110`), then the evolution to
//! `stop_near_zams` (`Lnuc_div_L_zams_limit = 0.9`). Where `Lnuc/L`
//! first reaches 0.9, interpolated in each run, log L, log Teff and log
//! Tc are within 0.01 dex of MESA `26.4.1`'s run and the age within 5 %.
//!
//! MESA's side is the frozen engine's own make_zams run: output of the
//! frozen engine that matches MESA's stored rows (every stored row is
//! bit-identical in it), kept for its rows between them, since the stored
//! run keeps only every fifth model. Each engine's last row lies where
//! its step lands past the limit (MESA 0.956, ours 0.940), so the runs
//! are compared at equal ratio.
//!
//! The marks are provisional, and the refined pair is their reason. With
//! `varcontrol_target`, `time_delta_coeff` and `mesh_delta_coeff` all
//! halved in both engines, ours minus MESA at `Lnuc/L = 0.9` is -0.0034
//! in log L, -0.0005 in log Teff, +0.0001 in log Tc and +0.3 % in age.
//! At the inlists' resolution it is +0.0031, +0.0008, +0.0007 and -1.1 %.
//! Refinement moves MESA's own log L there by +0.0093 and age by -2.4 %.

use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::Exact;
use spyres_next_star::init_prems::build_pre_ms_model;
use spyres_next_star::prems_relax::{relax_after_pre_ms, PreMsRelax};
use spyres_next_star::run::evolve;
use spyres_next_star::species::Species;

/// The frozen engine's make_zams rows near the stop
/// (`tests/data/make_zams_frozen_x1_rows.txt`, header there): each
/// `(age yr, log L, log Teff, log Tc, Lnuc/L)`, with
/// `Lnuc/L = 10^(log_Lnuc - log_L)`.
fn frozen_rows() -> Vec<[f64; 5]> {
    include_str!("data/make_zams_frozen_x1_rows.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l
                .split_whitespace()
                .map(|x| x.replace(['D', 'd'], "E").parse().expect("number"))
                .collect();
            [v[1], v[2], v[3], v[4], 10f64.powf(v[5] - v[2])]
        })
        .collect()
}

/// The first crossing of `Lnuc/L = ratio` going up, linear in the ratio
/// between the two rows around it: `(age, log L, log Teff, log Tc)`.
fn at_ratio(rows: &[[f64; 5]], ratio: f64) -> [f64; 4] {
    for w in rows.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a[4] < ratio && ratio <= b[4] {
            let f = (ratio - a[4]) / (b[4] - a[4]);
            return [0, 1, 2, 3].map(|j| a[j] + f * (b[j] - a[j]));
        }
    }
    panic!("Lnuc/L never crosses {ratio}");
}

#[test]
fn make_zams_reaches_mesas_zams_within_the_provisional_marks() {
    let mesa = frozen_rows();
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs.join("star/test_suite/make_zams/inlist_zams_header");
    let case = CaseConfig::from_inlists(&header, &inputs, &[]).expect("case");
    let req = case
        .pre_ms_start()
        .expect("pre-MS")
        .expect("a pre-MS start");
    let cfg = &case.config;
    let sp = Species::of_net_name(&cfg.net_name).expect("species");
    let built = build_pre_ms_model(&sp, &req.spec).expect("pre-MS build");
    let dt = built.dt_next.expect("dt_next");
    let mut spec = PreMsRelax::mesa(req.spec.initial_mass, dt);
    spec.relax_num_steps =
        u64::try_from(req.spec.pre_ms_relax_num_steps).expect("steps");
    if !req.spec.pre_ms_relax_to_start_radiative_core {
        spec.radiative_core = None;
    }
    let relaxed =
        relax_after_pre_ms::<Exact>(cfg, built.state, &spec).expect("relax");
    let run =
        evolve::<Exact>(cfg, relaxed.final_state, -1.0, 20_000, |_, _, _| {})
            .expect("evolve");
    assert!(run.stop.contains("stop_near_zams"), "{}", run.stop);
    // Compared at equal Lnuc/L, not at the stop: each engine's last row
    // falls where its step lands past the limit (MESA 0.956, ours 0.940).
    let ours: Vec<[f64; 5]> = run
        .history
        .iter()
        .map(|r| {
            let ratio = 10f64.powf(r.log_lnuc - r.log_l);
            [r.star_age, r.log_l, r.log_teff, r.log_center_t, ratio]
        })
        .collect();
    let limit = 0.9;
    let (o, m) = (at_ratio(&ours, limit), at_ratio(&mesa, limit));
    for (j, name) in [(1, "log L"), (2, "log Teff"), (3, "log Tc")] {
        println!(
            "{name} at Lnuc/L {limit}: ours {:.5}, MESA {:.5}",
            o[j], m[j]
        );
        assert!((o[j] - m[j]).abs() < 0.01, "{name} {} vs {}", o[j], m[j]);
    }
    println!(
        "age at Lnuc/L {limit}: ours {:.5e} yr, MESA {:.5e} yr",
        o[0], m[0]
    );
    assert!((o[0] / m[0] - 1.0).abs() < 0.05, "age {} vs {}", o[0], m[0]);
}
