// SPDX-License-Identifier: GPL-3.0-or-later
//! The energy balance of steps with face velocities (`#2225`, velocity
//! slice 1).
//!
//! A toy ZAMS star is set moving: every face starts at `V r / R` with
//! `V = 1e6` cm/s. Over the first step of `1e6` yr the motion stops, and
//! the kinetic energy it releases is of order `1e-3` of the energy
//! radiated, far above the round-off the balances agree to. The oracle is the change
//! of total energy, internal plus MESA's cell potential plus kinetic
//! (`(v_k^2 + v_{k+1}^2) / 4` per gram, `star_utils.f90:2184-2221`), from
//! the two states alone, against `dt (sum dm eps - L_surf - W_0)`. The
//! engine's balance must equal it to round-off, as it does without
//! velocities, and the same oracle without the kinetic energy must miss
//! by the kinetic term.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{G, YEAR};
use spyres_next_star::physics::{
    face_masses, start_radii, surface_work, EnergyForm,
};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, Micro, RunOutput};
use spyres_next_star::velocity::kinetic_energy;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 4;

/// The run's first step (s), as the total-energy tests take it.
const DT: f64 = 1e6 * YEAR;

/// The surface speed of the start (cm s^-1).
const V_SURF: f64 = 1e6;

fn run(moving: bool) -> (StarConfig, Vec<State>, RunOutput) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.row_micro = RowMicro::Fresh;
    cfg.remesh = false;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = DT;
    if moving {
        let r_surf = Exact::exp(s.ln_r[0]);
        s.vel = Some(
            s.ln_r
                .iter()
                .map(|l| V_SURF * Exact::exp(*l) / r_surf)
                .collect(),
        );
    }
    let mut states = vec![s.clone()];
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, st| {
        states.push(st.clone());
    })
    .expect("run");
    assert_eq!(
        out.steps.len() as u64,
        STEPS,
        "moving {moving}: stopped early: {}",
        out.stop
    );
    (cfg, states, out)
}

/// Internal plus potential energy of `s` (erg).
fn thermal_and_potential(micro: &Micro, s: &State) -> f64 {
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

fn kinetic(s: &State) -> f64 {
    s.vel.as_deref().map_or(0.0, |v| kinetic_energy(&s.dm, v))
}

/// Per step, over `dt L`: the oracle with the kinetic energy, the engine's
/// balance, and the kinetic energy's change.
fn balances(
    cfg: &StarConfig,
    st: &[State],
    out: &RunOutput,
) -> Vec<(f64, f64, f64)> {
    let micro = Micro::new(cfg).expect("micro");
    out.steps
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let (a, b) = (&st[i], &st[i + 1]);
            let (d_a, _) = micro.evaluate(a).expect("evaluate start");
            let (d, net) = micro.evaluate(b).expect("evaluate");
            let sources: f64 = (0..b.n_zones())
                .map(|k| {
                    let neu = spyres_next_star::run::mean_eps_neu(
                        cfg.neu_mean,
                        d_a.neu.eps_neu.val[k],
                        d.neu.eps_neu.val[k],
                    );
                    b.dm[k] * (net.eps_nuc.val[k] - neu)
                })
                .sum();
            let r0 =
                start_radii(&face_masses(&b.dm), &face_masses(&a.dm), &a.ln_r);
            let w0 = surface_work(
                Exact::exp(d.eos.ln_p.val[0]),
                Exact::exp(b.ln_r[0]),
                r0[0],
                r.dt,
            );
            let l = b.lum[0];
            let d_kin = kinetic(b) - kinetic(a);
            let oracle = (thermal_and_potential(&micro, b)
                - thermal_and_potential(&micro, a)
                + d_kin
                - r.dt * (sources - l - w0))
                / (r.dt * l);
            let engine = r.energy.expect("checked").1 / l;
            (oracle, engine, d_kin / (r.dt * l))
        })
        .collect()
}

#[test]
fn a_moving_stars_balance_closes_with_the_kinetic_energy_as_a_still_one_does() {
    let mut worst = [0.0_f64; 2];
    let mut kin_min = f64::INFINITY;
    for (arm, moving) in [false, true].into_iter().enumerate() {
        let (cfg, st, out) = run(moving);
        for (i, (oracle, engine, d_kin)) in
            balances(&cfg, &st, &out).into_iter().enumerate()
        {
            eprintln!(
                "moving {moving} step {i}: oracle {oracle:+.3e} engine \
                 {engine:+.3e} difference {:+.3e}; kinetic change / (dt L) \
                 {d_kin:+.3e}",
                oracle - engine
            );
            worst[arm] = worst[arm].max((oracle - engine).abs());
            assert!(engine.abs() < 1e-6, "step {i}: engine balance {engine:e}");
            if moving && i == 0 {
                kin_min = kin_min.min(d_kin.abs());
            }
            let l = out.steps[i].ledger.expect("ledger");
            assert!(
                (l.pred - l.actual).abs()
                    < 1e-6 * out.steps[i].dt * st[i + 1].lum[0],
                "step {i}: ledger {:e} against {:e}",
                l.pred,
                l.actual
            );
        }
    }
    eprintln!(
        "largest |oracle - engine|: still {:e}, moving {:e}",
        worst[0], worst[1]
    );
    assert!(worst[0] < 1e-10, "still: {:e}", worst[0]);
    assert!(worst[1] < 1e-10, "moving: {:e}", worst[1]);
    // Without the kinetic energy the oracle and the engine would part by
    // the kinetic term, far beyond the round-off they agree to.
    assert!(
        kin_min > 1e6 * worst[1].max(1e-16),
        "kinetic term {kin_min:e}"
    );
}
