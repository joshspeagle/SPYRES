// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_step_part1` recomputes `q`, `m`, `dm` and `dm_bar` from the current
//! `dq`, `M_center` and `xmstar` at the start of every try
//! (`star/private/evolve.f90:335-338`), before `prepare_for_new_step`'s
//! `rho = dm/dV` reset (`evolve.f90:1854-1857`). An `extras_start_step` may
//! change `M_center` and `xmstar` between steps
//! (`star/test_suite/tzo/src/run_star_extras.f90:121-122`).
//!
//! The expected values are upstream's formulas (`set_qs`, `set_m_and_dm`,
//! `set_dm_bar`, `star/private/star_utils.f90:635-666, 712-752`) evaluated
//! in the test from `dq` and `xmstar`; the step tests compare a step from the
//! changed model with a step from the same model refreshed beforehand.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]
// `set_dm_bar` evaluates `0.5*(dm(k-1) + dm(k))` (`star_utils.f90:658`), not
// `f64::midpoint`.
#![allow(clippy::manual_midpoint)]

use spyres_const::SECYER;
use spyres_star::evolve::evolve::{
    do_step_part1_set_qs_m_and_dm, star_evolve_step, star_evolve_step_part1,
};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls, StarModel,
};

fn load_1m_zams() -> StarModel {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// `q`, `m`, `dm`, `dm_bar` (each `len = nz`) from `dq`, `M_center` and
/// `xmstar` by upstream's formulas, on `set_qs`'s cumulative branch
/// (`star_utils.f90:729-737`), with `rsp_flag = RSP2_flag = .false.`.
fn upstream_q_m_dm_dm_bar(
    model: &StarModel,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = model.nz;
    let dq = &model.dq[..nz];
    let mut q = vec![0.0_f64; nz];
    q[0] = 1.0;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
        assert!(
            (0.0..=1.0).contains(&q[k]),
            "fixture must stay on set_qs's cumulative branch (k = {k})"
        );
    }
    let mut m = vec![0.0_f64; nz];
    let mut dm = vec![0.0_f64; nz];
    for k in 0..nz {
        m[k] = model.m_center + q[k] * model.xmstar;
        dm[k] = dq[k] * model.xmstar;
    }
    let mut dm_bar = vec![0.0_f64; nz];
    for k in 1..nz - 1 {
        dm_bar[k] = 0.5 * (dm[k - 1] + dm[k]);
    }
    dm_bar[0] = 0.5 * dm[0];
    dm_bar[nz - 1] = 0.5 * dm[nz - 2] + dm[nz - 1];
    (q, m, dm, dm_bar)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// As `tzo`'s `extras_start_step` does: move mass into the center and set
/// `xmstar = mstar - M_center`, leaving `dq`, `q`, `m`, `dm` stale.
fn accrete_onto_center(model: &mut StarModel, dm_center: f64) {
    model.m_center += dm_center;
    model.xmstar = model.mstar - model.m_center;
}

/// Grows the envelope by `factor` at fixed `M_center`, keeping
/// `mstar = M_center + xmstar`, with `dq`, `q`, `m`, `dm` left stale.
fn scale_envelope(model: &mut StarModel, factor: f64) {
    model.xmstar *= factor;
    model.mstar = model.m_center + model.xmstar;
}

#[test]
fn test_part1_start_recomputes_q_m_dm_dm_bar_from_changed_xmstar_and_keeps_m_grav(
) {
    let mut model = load_1m_zams();
    let nz = model.nz;
    let dm_center = 1.0e-4 * model.mstar;
    accrete_onto_center(&mut model, dm_center);
    // Mark `m_grav` so that a rewrite from `m` would show.
    for k in 0..nz {
        model.m_grav[k] = 0.5 * model.m[k];
    }
    let m_grav_before = bits(&model.m_grav[..nz]);
    let dq_before = bits(&model.dq[..nz]);
    let (q, m, dm, dm_bar) = upstream_q_m_dm_dm_bar(&model);
    assert_ne!(bits(&model.dm[..nz]), bits(&dm), "dm must start stale");

    do_step_part1_set_qs_m_and_dm(&mut model).expect("set_qs");

    assert_eq!(bits(&model.q[..nz]), bits(&q));
    assert_eq!(bits(&model.m[..nz]), bits(&m));
    assert_eq!(bits(&model.dm[..nz]), bits(&dm));
    assert_eq!(bits(&model.dm_bar[..nz]), bits(&dm_bar));
    assert_eq!(bits(&model.m_grav[..nz]), m_grav_before);
    assert_eq!(bits(&model.dq[..nz]), dq_before);
}

#[test]
fn test_part1_first_try_after_xmstar_change_resets_rho_from_new_dm() {
    let mut changed = load_1m_zams();
    changed.dt_next = 1.0e3 * SECYER;
    scale_envelope(&mut changed, 1.0 + 1.0e-4);
    let (q, m, dm, dm_bar) = upstream_q_m_dm_dm_bar(&changed);
    let mut refreshed = changed.clone();
    do_step_part1_set_qs_m_and_dm(&mut refreshed).expect("set_qs");
    assert_ne!(
        bits(&changed.dm),
        bits(&refreshed.dm),
        "dm must start stale"
    );

    let mut extras = DefaultStarExtras;
    star_evolve_step_part1(&mut changed, true, true, false, &mut extras)
        .expect("part1 from the changed model");
    star_evolve_step_part1(&mut refreshed, true, true, false, &mut extras)
        .expect("part1 from the refreshed model");

    let nz = changed.nz;
    assert_eq!(bits(&changed.q[..nz]), bits(&q));
    assert_eq!(bits(&changed.m[..nz]), bits(&m));
    assert_eq!(bits(&changed.dm[..nz]), bits(&dm));
    assert_eq!(bits(&changed.dm_bar[..nz]), bits(&dm_bar));
    // `rho = dm/dV` (`evolve.f90:1854-1857`) from the new `dm`.
    assert_eq!(bits(&changed.lnd), bits(&refreshed.lnd));
}

#[test]
fn test_single_star_step_after_xmstar_change_matches_step_from_refreshed_model()
{
    let mut changed = load_1m_zams();
    changed.dt_next = 1.0e3 * SECYER;
    scale_envelope(&mut changed, 1.0 + 1.0e-4);
    let mut refreshed = changed.clone();
    do_step_part1_set_qs_m_and_dm(&mut refreshed).expect("set_qs");

    let rep_changed =
        star_evolve_step(&mut changed, false, false, true).expect("step");
    let rep_refreshed =
        star_evolve_step(&mut refreshed, false, false, true).expect("step");

    assert_eq!(rep_changed.dt.to_bits(), rep_refreshed.dt.to_bits());
    assert_eq!(bits(&changed.lnd), bits(&refreshed.lnd));
    assert_eq!(bits(&changed.ln_t), bits(&refreshed.ln_t));
    assert_eq!(bits(&changed.ln_r), bits(&refreshed.ln_r));
    assert_eq!(bits(&changed.dm), bits(&refreshed.dm));
}
