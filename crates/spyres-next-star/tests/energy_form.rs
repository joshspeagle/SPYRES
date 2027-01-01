// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `dedt` total-energy form of the energy equation (`#2225`,
//! [`EnergyForm::TotalEnergy`]).
//!
//! The oracle is the change of total energy over a step from the two
//! states alone: internal energy from a fresh EOS evaluation and MESA's cell
//! potential energy `-G (m_k/r_k + m_{k+1}/r_{k+1}) dm_k / 2`, against
//! `dt (sum dm eps - L_surf - W_0)` with the surface work `W_0`. The
//! engine's own balance (the sum of its luminosity rows, per-zone work
//! fluxes and potential differences) must give the same number to
//! round-off; both must be small next to the energy radiated.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{G, YEAR};
use spyres_next_star::physics::{
    face_masses, start_radii, surface_work, EnergyForm,
};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, Micro, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 6;

fn run(set: impl Fn(&mut StarConfig)) -> (StarConfig, Vec<State>, RunOutput) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.row_micro = RowMicro::Fresh;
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

/// Per step: `(E_end - E_start - dt (sources - L - W_0)) / (dt L)`, the
/// engine's own balance `error / L`, and the mass lost over the star's.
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
            let same_mesh = a.n_zones() == b.n_zones();
            let d_a =
                same_mesh.then(|| micro.evaluate(a).expect("evaluate start").0);
            let (d, net) = micro.evaluate(b).expect("evaluate");
            let sources: f64 = (0..b.n_zones())
                .map(|k| {
                    let neu = match &d_a {
                        Some(da) => spyres_next_star::run::mean_eps_neu(
                            cfg.neu_mean,
                            da.neu.eps_neu.val[k],
                            d.neu.eps_neu.val[k],
                        ),
                        None => d.neu.eps_neu.val[k],
                    };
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
            let oracle = (total(&micro, b)
                - total(&micro, a)
                - r.dt * (sources - l - w0))
                / (r.dt * l);
            let engine = r.energy.expect("checked").1 / l;
            let lost = (a.dm.iter().sum::<f64>() - b.dm.iter().sum::<f64>())
                / a.dm.iter().sum::<f64>();
            (oracle, engine, lost)
        })
        .collect()
}

#[test]
fn without_a_remesh_the_change_of_total_energy_equals_the_rows_balance_to_round_off(
) {
    let (cfg, st, out) = run(|c| c.remesh = false);
    for (i, (oracle, engine, _)) in
        balances(&cfg, &st, &out).into_iter().enumerate()
    {
        eprintln!("step {i}: oracle {oracle:+.3e} engine {engine:+.3e} difference {:+.3e}", oracle - engine);
        assert!(
            (oracle - engine).abs() < 1e-10,
            "step {i}: oracle {oracle:e} engine {engine:e}"
        );
        assert!(oracle.abs() < 1e-6, "step {i}: not conserved, {oracle:e}");
    }
}

#[test]
fn with_a_remesh_the_steps_balance_differs_from_the_states_by_the_remaps_total_energy_change(
) {
    let (cfg, st, out) = run(|c| c.remesh = true);
    let mut remeshed = 0;
    for (i, ((oracle, engine, _), r)) in balances(&cfg, &st, &out)
        .into_iter()
        .zip(&out.steps)
        .enumerate()
    {
        let l = st[i + 1].lum[0];
        let (de, dg) = r.remap.map_or((0.0, 0.0), |b| (b.d_e_int, b.d_e_grav));
        remeshed += usize::from(r.remap.is_some());
        let remap = (de + dg) / (r.dt * l);
        eprintln!(
            "step {i}: oracle {oracle:+.3e} engine {engine:+.3e}; remap dE_int/(dt L) {:+.3e} dE_grav(rows' form)/(dt L) {:+.3e}; oracle - engine - remap {:+.3e}",
            de / (r.dt * l), dg / (r.dt * l), oracle - engine - remap
        );
        assert!(engine.abs() < 1e-6, "step {i}: engine balance {engine:e}");
        // The states' total energy changes by the step's balance and the
        // remap's change of internal plus potential energy, which MESA's
        // correction (`do1_lnT`) keeps at round-off.
        assert!(
            (oracle - engine - remap).abs() < 1e-9,
            "step {i}: {oracle:e} - {engine:e} - {remap:e}"
        );
    }
    assert!(remeshed > 0, "no remesh: the check is empty");
}

#[test]
fn with_wind_the_change_of_total_energy_less_the_lost_materials_matches_the_rows_balance(
) {
    let (cfg, st, out) = run(|c| {
        c.remesh = false;
        c.reimers_eta = 1e1;
        c.cool_wind_full_on_t = 1e9;
    });
    let micro = Micro::new(&cfg).expect("micro");
    for (i, (oracle, engine, lost)) in
        balances(&cfg, &st, &out).into_iter().enumerate()
    {
        // Energy the lost material carried at the start: e of the outer cell
        // and -G M / R per gram.
        let a = &st[i];
        let (d, _) = micro.evaluate(a).expect("evaluate");
        let m0: f64 = a.dm.iter().sum();
        let carried =
            lost * m0 * (d.eos.e.val[0] - G * m0 / Exact::exp(a.ln_r[0]));
        let r = &out.steps[i];
        let l = st[i + 1].lum[0];
        let corrected = oracle + carried / (r.dt * l);
        eprintln!(
            "step {i}: lost {lost:.3e}; oracle {oracle:+.3e}, with the lost material's energy {corrected:+.3e}; engine {engine:+.3e}"
        );
        assert!(lost > 0.0, "no mass lost");
        // The lost material's energy (its e and -G M / R at the start)
        // accounts for at least 95% of the states' departure from the
        // rows' balance; what is left grows faster than the mass lost (3.6%
        // of it at this wind, 15% at 100 times the wind): the rescaled
        // cells' potential energy is a different quadrature of the kept
        // material than the start mesh's.
        assert!(
            (corrected - engine).abs() < 0.05 * (oracle - corrected).abs(),
            "step {i}: {corrected:e} vs {engine:e}"
        );
    }
}

/// Per remeshed step: the remap's change of internal plus potential
/// energy over the internal energy of its new cells, and the cells whose
/// correction the cap limited.
fn remap_totals(cap: f64) -> Vec<(f64, usize)> {
    let (_, _, out) = run(|c| {
        c.remesh = true;
        c.mesh_max_rel_delta_ie = cap;
    });
    out.steps
        .iter()
        .filter_map(|r| r.remap)
        .map(|b| ((b.d_e_int + b.d_e_grav) / b.e_changed, b.pe_clamped))
        .collect()
}

#[test]
fn the_remaps_potential_energy_correction_keeps_the_total_energy_where_its_cap_does_not_bind(
) {
    // MESA's `do1_lnT` (`mesh_adjust.f90:1430-1480`) with its default cap.
    let on = remap_totals(0.05);
    let off = remap_totals(0.0);
    assert!(!on.is_empty(), "no remesh: the check is empty");
    let mut checked = 0;
    for (i, ((tot, clamped), (tot0, _))) in on.iter().zip(&off).enumerate() {
        eprintln!(
            "remap {i}: total energy change / internal energy of the new cells: corrected {tot:+.3e} ({clamped} cells capped), internal energy alone {tot0:+.3e}"
        );
        if *clamped == 0 {
            assert!(tot.abs() < 1e-12, "remap {i}: {tot:e}");
            checked += 1;
        }
    }
    assert!(checked > 0, "the cap bound on every remap");
    // Not vacuous: without the correction the potential energy changes.
    assert!(
        off.iter().any(|(t, _)| t.abs() > 1e-6),
        "the remaps changed no potential energy"
    );
}
