// SPDX-License-Identifier: GPL-3.0-or-later
//! A star with MESA's cell velocity `u` (`u_flag`, `#2225`) restarted from
//! an engine snapshot continues bit for bit: the snapshot carries `u`, and
//! the restored engine takes the same steps as the one that ran on.

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::init_mod::{load_mod_file, StartOverrides};
use spyres_next_star::physics::{EnergyForm, Riemann};
use spyres_next_star::recipe::StartEnergy;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::{StarConfig, StarRecipe};

/// Amplitude of the start velocities (cm s^-1) and the step (s).
const AMP: f64 = 1e4;
const DT: f64 = 10.0;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.9);
    cfg.remesh = false;
    // Fixed steps: the test is about the restart, not the control.
    cfg.schedule = vec![DT; 4];
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.start_energy = StartEnergy::Held;
    cfg.u_flag = Some(true);
    cfg.riemann = Riemann {
        compression_bc: true,
        dprad_form: true,
        ..Riemann::MESA_DEFAULTS
    };
    cfg
}

/// `hse_riemann`'s start model (MESA's `removed.mod`: a 20 Msun envelope,
/// inert core cut out) with a small outward-and-inward velocity pattern
/// (cm s^-1), or `None` without `MESA_DIR`.
fn start() -> Option<State> {
    let dir = std::env::var_os("MESA_DIR")
        .map(|d| {
            std::path::PathBuf::from(d).join("star/test_suite/hse_riemann")
        })
        .filter(|p| p.is_dir());
    let Some(dir) = dir else {
        assert!(
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0"),
            "MESA_DIR unset: set it to the MESA test inputs, or \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        eprintln!("SKIPPED: MESA_DIR unset");
        return None;
    };
    let sp = Species::of_net_name("basic.net").expect("species");
    let mut s = load_mod_file(
        &dir.join("removed.mod"),
        &sp,
        &StartOverrides::default(),
    )
    .expect("removed.mod")
    .state;
    let nz = s.n_zones();
    s.u = Some(
        (0..nz)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let x = k as f64 / nz as f64;
                AMP * (x * 12.0).sin()
            })
            .collect(),
    );
    s.dt = DT;
    Some(s)
}

fn engine(start: State) -> StarEngine {
    let cfg = config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    e
}

fn step(e: &mut StarEngine) {
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_star_with_cell_velocities_restarted_from_a_snapshot_continues_bit_for_bit()
{
    let Some(s0) = start() else {
        return;
    };
    let mut run_on = engine(s0.clone());
    step(&mut run_on);
    step(&mut run_on);
    let snap = run_on.snapshot();
    assert!(snap.state.u.is_some(), "the snapshot carries u");
    step(&mut run_on);
    step(&mut run_on);

    let mut restarted = engine(s0);
    restarted.restore(&snap).expect("restore");
    step(&mut restarted);
    step(&mut restarted);

    let (a, b) = (run_on.state(), restarted.state());
    let ua = a.u.as_deref().expect("u kept");
    let ub = b.u.as_deref().expect("u kept");
    assert!(ua.iter().any(|v| *v != 0.0), "the star moves");
    assert_eq!(bits(ua), bits(ub), "u");
    assert_eq!(bits(&a.ln_r), bits(&b.ln_r), "ln r");
    assert_eq!(bits(&a.ln_rho), bits(&b.ln_rho), "ln rho");
    assert_eq!(bits(&a.ln_t), bits(&b.ln_t), "ln T");
    assert_eq!(bits(&a.lum), bits(&b.lum), "L");
    assert_eq!(a.age.to_bits(), b.age.to_bits(), "age");
}
