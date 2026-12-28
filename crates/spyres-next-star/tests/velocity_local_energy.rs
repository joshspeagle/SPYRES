// SPDX-License-Identifier: GPL-3.0-or-later
//! Face velocities in the local energy forms (`#2225`): MESA's `eps_grav`
//! form keeps no kinetic energy in its energy row (`hydro_energy.f90:
//! 102-104`; `dke_dt` is zero there, `:433-450`, and `dwork_dm` without
//! the gas pressure is zero at the defaults, `:657-763`), and the momentum
//! row alone carries the motion.
//!
//! A toy ZAMS star is set moving, as in `velocity_energy.rs`: every face
//! starts at `V r / R` with `V = 1e6` cm/s, and the motion stops over the
//! first step of `1e6` yr. The oracle, from the two states alone, is each
//! step's local balance `sum dm (eps - (e - e0) / dt - P (1/rho - 1/rho0)
//! / dt) - (L_surf - L_center)`, over `L_surf`: the engine's rows must
//! close it to the Newton tolerance, moving or still, and the same balance
//! with the kinetic energy's change must miss by that change.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::YEAR;
use spyres_next_star::physics::EnergyForm;
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, Micro, RunOutput};
use spyres_next_star::velocity::kinetic_energy;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 4;

/// The run's first step (s).
const DT: f64 = 1e6 * YEAR;

/// The surface speed of the start (cm s^-1).
const V_SURF: f64 = 1e6;

fn run(moving: bool) -> (StarConfig, Vec<State>, RunOutput) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::LocalWork;
    cfg.time_centered_local_work = false;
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

fn kinetic(s: &State) -> f64 {
    s.vel.as_deref().map_or(0.0, |v| kinetic_energy(&s.dm, v))
}

/// Per step: the local balance over `L_surf`, and the kinetic energy's
/// change over `dt L_surf`.
fn balances(
    cfg: &StarConfig,
    st: &[State],
    out: &RunOutput,
) -> Vec<(f64, f64)> {
    let micro = Micro::new(cfg).expect("micro");
    out.steps
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let (a, b) = (&st[i], &st[i + 1]);
            let (da, _) = micro.evaluate(a).expect("evaluate start");
            let (d, net) = micro.evaluate(b).expect("evaluate");
            let local: f64 = (0..b.n_zones())
                .map(|k| {
                    let (rho, rho0) =
                        (Exact::exp(b.ln_rho[k]), Exact::exp(a.ln_rho[k]));
                    let p = Exact::exp(d.eos.ln_p.val[k]);
                    b.dm[k]
                        * (net.eps_nuc.val[k]
                            - d.neu.eps_neu.val[k]
                            - (d.eos.e.val[k] - da.eos.e.val[k]) / r.dt
                            - p * (1.0 / rho - 1.0 / rho0) / r.dt)
                })
                .sum();
            let l = b.lum[0];
            let d_kin = kinetic(b) - kinetic(a);
            ((local - (l - b.inner.l)) / l, d_kin / (r.dt * l))
        })
        .collect()
}

#[test]
fn a_moving_stars_local_balance_closes_without_the_kinetic_energy() {
    let mut worst = 0.0_f64;
    let mut kin_min = f64::INFINITY;
    for moving in [false, true] {
        let (cfg, st, out) = run(moving);
        for (i, (local, d_kin)) in
            balances(&cfg, &st, &out).into_iter().enumerate()
        {
            eprintln!(
                "moving {moving} step {i}: local balance / L {local:+.3e}; \
                 kinetic change / (dt L) {d_kin:+.3e}"
            );
            worst = worst.max(local.abs());
            if moving && i == 0 {
                kin_min = kin_min.min(d_kin.abs());
            } else if !moving {
                assert!(d_kin == 0.0, "still star moved: {d_kin:e}");
            }
        }
    }
    eprintln!("largest |local balance| / L: {worst:e}, kinetic {kin_min:e}");
    assert!(worst < 1e-6, "local balance {worst:e}");
    // With the kinetic energy in the rows the balance would miss by it.
    assert!(kin_min > 1e3 * worst, "kinetic term {kin_min:e}");
}
