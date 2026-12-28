// SPDX-License-Identifier: GPL-3.0-or-later
//! The step's angular-momentum ledger (`#2225`, rotation slice B1): with
//! no transport, a rotating star's total angular momentum
//! ([`total_angular_momentum`], MESA's `sum dm_bar j_rot`) changes over a
//! step only by what the mass change takes out ([`JLedger`]), through the
//! remesh (`adjust_omega`) and the mass change (`do_adjust_mass` and
//! `adjust_J_lost`), to round-off: at most `nz` ulps of the total, the
//! rounding of a sum of `nz` positive terms regrouped.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::MassRate;
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{G, M_SUN, YEAR};
use spyres_next_star::rotation::{
    install, total_angular_momentum, JLedger, StructureRotation,
};
use spyres_next_star::rotation_mass::JLostControls;
use spyres_next_star::rotation_relax::uniform_j_rot;
use spyres_next_star::run::Micro;
use spyres_next_star::wind_mesh::WindMassRule;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// A remeshing engine on the toy 1 Msun ZAMS spinning uniformly at
/// `omega` (rad s^-1), with rotation installed and a step of `dt_yr`;
/// with `hollow`, the inner tenth of the cells becomes a solid centre
/// (`M_center`, `R_center`, `L_center`); the engine, its ledger and the
/// mesh's remesh count.
fn rotating(
    omega: f64,
    dt_yr: f64,
    hollow: bool,
) -> (StarEngine, JLedger, Arc<std::sync::atomic::AtomicU64>) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.external_mass_change = true;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.remesh = true;
    let rot = StructureRotation::default();
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
    let mut start: State = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * YEAR;
    if hollow {
        // The outer nine tenths of the cells; the rest becomes the centre,
        // with the mass, radius and luminosity of the face below them
        // (as `tests/hollow_centre.rs` cuts a star).
        let k = start.n_zones() * 9 / 10;
        let ns = start.x.n_species();
        let mut x = SpeciesMajor::zeros(ns, k);
        for sp in 0..ns {
            x.species_mut(sp).copy_from_slice(&start.x.species(sp)[..k]);
        }
        start = State {
            dm: start.dm[..k].to_vec(),
            ln_rho: start.ln_rho[..k].to_vec(),
            ln_t: start.ln_t[..k].to_vec(),
            ln_r: start.ln_r[..k].to_vec(),
            lum: start.lum[..k].to_vec(),
            x,
            inner: InnerBoundary {
                m: start.dm[k..].iter().sum::<f64>(),
                r: Exact::exp(start.ln_r[k]),
                l: start.lum[k],
            },
            fields: Vec::new(),
            ..start.clone()
        };
    }
    start.j_rot = Some(uniform_j_rot::<Exact>(&start, omega, G, &rot.controls));
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let ledger = install(&mut comps, rot, JLostControls::default());
    let generation = Arc::clone(&comps.mesh.generation);
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, ledger, generation)
}

#[test]
fn remesh_and_mass_loss_change_the_total_angular_momentum_only_by_what_the_wind_takes_to_round_off(
) {
    ledger_holds(false);
}

#[test]
fn with_a_solid_centre_the_ledger_holds_to_round_off_too() {
    ledger_holds(true);
}

fn ledger_holds(hollow: bool) {
    let (mut e, ledger, generation) = rotating(1e-5, 1e5, hollow);
    assert_eq!(e.state().inner.m > 0.0, hollow);
    // Loss: the accreted composition is not read, but must be valid.
    let accreted_x = (0..e.state().x.n_species())
        .map(|s| e.state().x.get(s, 0))
        .collect();
    e.set_mass_rate(Some(MassRate {
        mdot: -1e-8 * M_SUN / YEAR,
        accreted_x,
        accreted_j: 0.0,
    }))
    .expect("mass rate");
    let g0 = generation.load(Ordering::Acquire);
    for step in 1..=4 {
        let j0 = total_angular_momentum(e.state());
        assert!(
            matches!(e.step().expect("step"), StepOutcome::Accepted { .. }),
            "step {step}"
        );
        let lost = ledger.take_step();
        let j1 = total_angular_momentum(e.state());
        let nz = e.state().n_zones();
        let err = (j1 - (j0 - lost)) / j0;
        assert!(lost > 0.0, "step {step}: the wind took no angular momentum");
        assert!(
            err.abs() <= nz as f64 * f64::EPSILON,
            "step {step}: relative error {err:e} beyond {nz} ulps"
        );
    }
    assert!(
        generation.load(Ordering::Acquire) > g0,
        "no remesh in the steps"
    );
}
