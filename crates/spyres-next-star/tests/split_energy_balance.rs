// SPDX-License-Identifier: GPL-3.0-or-later
//! The energy check of a step with MESA's operator-split burn (`#2222`,
//! `#2437`): a cell burned alone heats at its `burn_avg_epsnuc`
//! (`evolve.f90:1222-1231`) and keeps its true held, remapped, or post-adjust
//! start energy — an intentional conservation departure from MESA's
//! `struct_burn_mix.f90:100-117, 302`. On a small state whose rows hold
//! exactly, the balance closes with the average heat and the true start
//! energy (independent of `e_burned`), and exposes the dropped
//! `e(X_burned) - e(X_start)` term and the instantaneous rate.

use spyres_next_engine::mesh::MassMap;
use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::run::{Micro, SplitHeat};
use spyres_next_star::StarConfig;

/// Cell mass (g), step (s), start energy (erg g^-1), non-nuclear
/// neutrino loss and network rate of the unburned cells (erg g^-1 s^-1).
const DM: f64 = 1e30;
const DT: f64 = 1e3;
const E0: f64 = 1e17;
const NU: f64 = 1e2;
const EPS: f64 = 1e3;
/// The burned cell: energy change of its composition in the burn at fixed
/// density and temperature (erg g^-1), its `burn_avg_epsnuc` and the
/// network's instantaneous rate at the end of the step (erg g^-1 s^-1).
const DELTA: f64 = 1e15;
const AVG: f64 = 1e12;
const INSTANT: f64 = -5e13;

/// Three cells, unchanged in density and radius over the step (no work),
/// with cell 1 burned alone; its energy at the end has risen by half its
/// net heating over the step, and the surface luminosity is the sum of
/// the sources, so every row of the step holds.
fn step() -> (State, Derived, Derived, NetOut, f64) {
    let e_end_1 = E0 + DELTA + 0.5 * (AVG - NU) * DT;
    let l0 = 2.0 * DM * (EPS - NU) + DM * 0.5 * (AVG - NU);
    let s = State {
        dm: vec![DM; 3],
        ln_rho: vec![2.0; 3],
        ln_t: vec![21.0; 3],
        ln_r: vec![22.0, 21.0, 20.0],
        lum: vec![l0, 0.5 * l0, 0.1 * l0],
        ..State::default()
    };
    let derived = |e: Vec<f64>| {
        let mut d = Derived::default();
        d.eos.e.val = e;
        d.eos.ln_p.val = vec![50.0; 3];
        d.neu.eps_neu.val = vec![NU; 3];
        d
    };
    let mut net = NetOut::default();
    net.eps_nuc.val = vec![EPS, INSTANT, EPS];
    (
        s,
        derived(vec![E0; 3]),
        derived(vec![E0, e_end_1, E0]),
        net,
        l0,
    )
}

#[test]
fn split_burn_balance_closes_with_true_start_energy_and_exposes_mesa_drop() {
    let micro = Micro::new(&StarConfig::new("basic.net", 0.02, 1.89))
        .expect("microphysics");
    *micro.neu_start_shared.lock().expect("lock") = vec![NU; 3];
    let (s, d_prev, d_cur_drop, net, l0) = step();
    let mut d_cur_conserved = d_cur_drop.clone();
    d_cur_conserved.eos.e.val[1] = E0 + 0.5 * (AVG - NU) * DT;
    let eval_drop = (d_cur_drop, net.clone());
    let eval_conserved = (d_cur_conserved, net);
    let balance = |eval: &(Derived, NetOut), split: Option<&SplitHeat>| {
        micro
            .energy_balance_with(
                &s, &d_prev, &s, eval, None, DT, false, None, None, split,
                &mut None,
            )
            .expect("balance")
            .1
    };
    let scale = DM * AVG;
    let burned = SplitHeat::new(
        vec![false, true, false],
        vec![0.0, AVG, 0.0],
        vec![E0, E0 + DELTA, E0],
    );
    let pre_burn_start = SplitHeat::new(
        vec![false, true, false],
        vec![0.0, AVG, 0.0],
        vec![E0; 3],
    );
    // True start energy closes regardless of `e_burned` (`#2437`).
    let closed = balance(&eval_conserved, Some(&burned));
    assert!(
        closed.abs() <= 1e-12 * scale,
        "average heat and true start: {closed:e} (L0 {l0:e})"
    );
    let closed_pre = balance(&eval_conserved, Some(&pre_burn_start));
    assert_eq!(closed.to_bits(), closed_pre.to_bits());
    let instantaneous = balance(&eval_conserved, None);
    assert!(
        instantaneous.abs() >= 0.1 * scale,
        "instantaneous rate: {instantaneous:e}"
    );
    // With the old MESA drop (+DELTA in e_end omitted from L0), the balance
    // exposes the exact DM * DELTA / DT energy discrepancy instead of hiding
    // it behind `e_burned`.
    let drop_err = balance(&eval_drop, Some(&burned));
    let drop_err_pre = balance(&eval_drop, Some(&pre_burn_start));
    assert_eq!(drop_err.to_bits(), drop_err_pre.to_bits());
    assert!(
        ((drop_err - DM * DELTA / DT) / (DM * DELTA / DT)).abs() <= 1e-9,
        "dropped composition energy must show up in balance: {drop_err:e}"
    );
}

#[test]
fn split_burn_keeps_remapped_start_energy_after_mass_change() {
    let micro = Micro::new(&StarConfig::new("basic.net", 0.02, 1.89))
        .expect("microphysics");
    *micro.neu_start_shared.lock().expect("lock") = vec![NU; 3];
    let sp = &micro.net.species;
    let mut x = SpeciesMajor::zeros(sp.n(), 3);
    for k in 0..3 {
        x.set(sp.h1, k, 1.0);
    }
    let e_prev = [E0 + 3.0e14, E0 - 1.0e14, E0];
    // Cell 0 receives half of old cell 0 and half of old cell 1:
    // remapped start energy is E0 + 1.0e14. Cell 1 holds old cell 1.
    let e0_mapped = 0.5 * e_prev[0] + 0.5 * e_prev[1];
    let e_end_0 = e0_mapped + 0.5 * (AVG - NU) * DT;
    let l0 = 2.0 * DM * (EPS - NU) + DM * 0.5 * (AVG - NU);
    let s = State {
        dm: vec![DM; 3],
        ln_rho: vec![2.0; 3],
        ln_t: vec![21.0; 3],
        ln_r: vec![22.0, 21.0, 20.0],
        lum: vec![l0, 0.5 * l0, 0.1 * l0],
        x,
        ..State::default()
    };
    let derived = |e: Vec<f64>| {
        let mut d = Derived::default();
        d.eos.e.val = e;
        d.eos.ln_p.val = vec![50.0; 3];
        d.neu.eps_neu.val = vec![NU; 3];
        d
    };
    let mut net = NetOut::default();
    net.eps_nuc.val = vec![INSTANT, EPS, EPS];
    let d_prev = derived(e_prev.to_vec());
    let eval = (derived(vec![e_end_0, e_prev[1], e_prev[2]]), net);
    let map = MassMap {
        region: 2,
        starts: vec![0, 2, 3],
        pieces: vec![(Some(0), 0.5 * DM), (Some(1), 0.5 * DM), (Some(1), DM)],
        mdot: 0.0,
    };
    let scale = DM * AVG;
    let burned = SplitHeat::new(
        vec![true, false, false],
        vec![AVG, 0.0, 0.0],
        vec![e0_mapped + DELTA, e_prev[1], e_prev[2]],
    );
    let closed = micro
        .energy_balance_with(
            &s,
            &d_prev,
            &s,
            &eval,
            Some(&map),
            DT,
            false,
            None,
            None,
            Some(&burned),
            &mut None,
        )
        .expect("balance")
        .1;
    assert!(
        closed.abs() <= 1e-12 * scale,
        "split cell must keep remapped start energy: {closed:e}"
    );
    let unburned_e = SplitHeat::new(
        vec![true, false, false],
        vec![AVG, 0.0, 0.0],
        e_prev.to_vec(),
    );
    let closed_same = micro
        .energy_balance_with(
            &s,
            &d_prev,
            &s,
            &eval,
            Some(&map),
            DT,
            false,
            None,
            None,
            Some(&unburned_e),
            &mut None,
        )
        .expect("balance")
        .1;
    assert_eq!(closed.to_bits(), closed_same.to_bits());
}

/// One cell burning hydrogen to helium at a density and temperature where
/// the gas is fully ionized, non-degenerate and nearly ideal (rho = 100 g
/// cm^-3, T = 3e7 K; radiation does not change with composition): the
/// energy change of the burn at fixed density and temperature that
/// [`Micro::split_heat`] takes from the EOS is that of the ideal gas,
/// `3/2 (k_B / m_u) T (1/mu_after - 1/mu_before)` with `1/mu = sum X_i
/// (1 + Z_i) / A_i`, to within the EOS's non-ideal terms (2%).
#[test]
fn split_heat_takes_the_ideal_gas_energy_change_of_a_hydrogen_to_helium_burn() {
    use spyres_next_engine::state::SpeciesMajor;
    use spyres_next_star::opsplit::SplitTry;
    let micro = Micro::new(&StarConfig::new("basic.net", 0.02, 1.89))
        .expect("microphysics");
    let sp = &micro.net.species;
    let (h1, he4) = (sp.h1, sp.he4);
    let c12 = sp.c12.expect("basic.net holds c12");
    let compose = |xh: f64, xhe: f64| {
        let mut x = SpeciesMajor::zeros(sp.n(), 1);
        x.set(h1, 0, xh);
        x.set(he4, 0, xhe);
        x.set(c12, 0, 1.0 - xh - xhe);
        x
    };
    let e_of = |x: SpeciesMajor| {
        let r = SplitTry {
            cells: vec![true],
            avg_eps: vec![0.0],
            x_burned: x,
            ln_rho: vec![Exact::ln(100.0)],
            ln_t: vec![Exact::ln(3e7)],
            ..SplitTry::default()
        };
        let h = micro.split_heat(&r, 1).expect("eos").expect("burned");
        h.e_burned_of(0)
    };
    let (before, after) = (compose(0.70, 0.28), compose(0.60, 0.38));
    let inv_mu = |xh: f64, xhe: f64| {
        xh * 2.0 + xhe * 3.0 / 4.0 + (1.0 - xh - xhe) * 7.0 / 12.0
    };
    // k_B / m_u (erg g^-1 K^-1), CODATA 2018 values as MESA's const_def.
    let k_over_mu = 1.380_649e-16 / 1.660_539_066_60e-24;
    let ideal =
        1.5 * k_over_mu * 3e7 * (inv_mu(0.60, 0.38) - inv_mu(0.70, 0.28));
    let eos = e_of(after) - e_of(before);
    assert!(
        ((eos - ideal) / ideal).abs() <= 0.02,
        "EOS {eos:e} against ideal gas {ideal:e} erg/g"
    );
}
