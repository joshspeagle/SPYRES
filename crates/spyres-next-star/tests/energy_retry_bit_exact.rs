// SPDX-License-Identifier: GPL-3.0-or-later
//! A forced hard-limit retry on `rel_E_err` leaves no state outside
//! `Engine::snapshot()`: taking `dt0`, retrying at `dt0 * 0.5`, and
//! accepting yields the exact same accepted state, bit for bit, as
//! starting directly at `dt0 * 0.5` with no retry.

use spyres_const::SECYER;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::Exact;
use spyres_next_star::run::evolve;
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls,
};

fn zams_16m(dt: f64) -> State {
    let ctrl = StarControls {
        initial_mass: 16.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m = load_zams_model(ctrl, StarJobControls::default())
        .expect("16 Msun ZAMS");
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    let (nz, sp) = (m.nz, m.species);
    let names = Species::of_net_name("basic.net")
        .expect("basic.net")
        .names()
        .to_vec();
    let mut x = SpeciesMajor::zeros(names.len(), nz);
    for (s, name) in names.iter().enumerate() {
        assert_eq!(&m.iso_names[s], name, "species order");
        for k in 0..nz {
            x.set(s, k, m.xa[k * sp + s]);
        }
    }
    State {
        dm: m.dm[..nz].to_vec(),
        ln_rho: m.lnd[..nz].to_vec(),
        ln_t: m.ln_t[..nz].to_vec(),
        ln_r: m.ln_r[..nz].to_vec(),
        lum: m.lum[..nz].to_vec(),
        x,
        dt,
        ..State::default()
    }
}

fn base_cfg(hard_limit: f64) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_check = true;
    cfg.mesa_limits = true;
    cfg.mesa_controls.timestep_factor_for_retries = 0.5;
    cfg.mesa_controls.limit_for_rel_error_in_energy_conservation = 1e99;
    cfg.mesa_controls
        .hard_limit_for_rel_error_in_energy_conservation = hard_limit;
    cfg
}

fn assert_bits_eq(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: {x:+.17e} != {y:+.17e}"
        );
    }
}

#[test]
fn forced_hard_limit_energy_retry_matches_direct_half_step_bit_for_bit() {
    let dt0 = 1.0e5 * SECYER;
    let start_full = zams_16m(dt0);
    let mut start_half = start_full.clone();
    start_half.dt = dt0 * 0.5;

    let probe_full = evolve::<Exact>(
        &base_cfg(-1.0),
        start_full.clone(),
        0.0,
        1,
        |_, _, _| {},
    )
    .expect("probe full");
    let probe_half = evolve::<Exact>(
        &base_cfg(-1.0),
        start_half.clone(),
        0.0,
        1,
        |_, _, _| {},
    )
    .expect("probe half");

    let e_full = probe_full.steps[0]
        .energy
        .map(|e| {
            (e.1 * probe_full.steps[0].dt / probe_full.steps[0].total_energy)
                .abs()
        })
        .expect("full step energy");
    let e_half = probe_half.steps[0]
        .energy
        .map(|e| {
            (e.1 * probe_half.steps[0].dt / probe_half.steps[0].total_energy)
                .abs()
        })
        .expect("half step energy");
    let hard = 0.5 * (e_full + e_half);
    assert!(
        e_half < hard && hard < e_full,
        "expected e_half ({e_half:.3e}) < e_full ({e_full:.3e})"
    );

    let mut retried_state = None;
    let retried =
        evolve::<Exact>(&base_cfg(hard), start_full, 0.0, 1, |_, _, st| {
            retried_state = Some(st.clone())
        })
        .expect("retried run");
    assert_eq!(retried.energy_limit_retries, 1, "must trigger 1 retry");

    let mut direct_state = None;
    let direct =
        evolve::<Exact>(&base_cfg(hard), start_half, 0.0, 1, |_, _, st| {
            direct_state = Some(st.clone())
        })
        .expect("direct run");
    assert_eq!(
        direct.energy_limit_retries, 0,
        "direct half step must accept"
    );

    let rs = retried_state.expect("retried state");
    let ds = direct_state.expect("direct state");
    assert_eq!(rs.age.to_bits(), ds.age.to_bits(), "age");
    assert_eq!(rs.dt.to_bits(), ds.dt.to_bits(), "dt");
    assert_eq!(rs.model_number, ds.model_number, "model_number");
    assert_bits_eq("dm", &rs.dm, &ds.dm);
    assert_bits_eq("ln_rho", &rs.ln_rho, &ds.ln_rho);
    assert_bits_eq("ln_t", &rs.ln_t, &ds.ln_t);
    assert_bits_eq("ln_r", &rs.ln_r, &ds.ln_r);
    assert_bits_eq("lum", &rs.lum, &ds.lum);
    assert_eq!(rs.x.n_species(), ds.x.n_species(), "n_species");
    for s in 0..rs.x.n_species() {
        assert_bits_eq(&format!("x[{s}]"), rs.x.species(s), ds.x.species(s));
    }
}
