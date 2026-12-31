// SPDX-License-Identifier: GPL-3.0-or-later
//! A step of a rotating star whose try fails after the second half of the
//! angular-momentum transport ([`spyres_next_star::omega_step`]; the
//! lab's fault injection `RotationRun::retry_fault`) and is retried ends
//! bit for bit where a run that takes the retry's step from the start
//! ends: the failed try leaves nothing behind in `j_rot`, `omega`, the structure,
//! the composition or the held mixing information (`#2225`).

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::mlt::{Convection, Criterion, LedouxMlt};
use spyres_next_star::rotation::StructureRotation;
use spyres_next_star::rotation_mass::JLostControls;
use spyres_next_star::rotation_run::{RotationRun, UniformOmega};
use spyres_next_star::run::{evolve, RunOutput};
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn config(fault: u32) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv = Convection {
        alpha: 1.89,
        criterion: Criterion::Ledoux(LedouxMlt::default()),
        schwarzschild_small_d_limit: None,
        henyey_y: spyres_next_star::mlt::HENYEY_Y,
        henyey_nu: spyres_next_star::mlt::HENYEY_NU,
        option: spyres_next_star::mlt::MltOption::Henyey,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    };
    cfg.surface = Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::Fixed,
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    });
    cfg.rotation =
        Some((StructureRotation::default(), JLostControls::default()));
    let mut run = RotationRun {
        start: Some(UniformOmega::SurfaceV(10.0)),
        retry_fault: fault,
        ..RotationRun::default()
    };
    run.mix.d_sh_factor = 1.0;
    run.mix.d_es_factor = 1.0;
    run.mix.d_st_factor = 1.0;
    run.mix.am_d_mix_factor = 1.0 / 30.0;
    cfg.rotation_run = Some(run);
    cfg
}

fn start(cfg: &StarConfig, dt: f64) -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = dt;
    let (rot, _) = cfg.rotation.as_ref().expect("rotation");
    cfg.rotation_run
        .as_ref()
        .expect("run")
        .start_rotation(&mut s, &rot.controls)
        .expect("start rotation");
    s
}

fn one_step(fault: u32, dt: f64) -> RunOutput {
    let cfg = config(fault);
    let s = start(&cfg, dt);
    evolve::<Exact>(&cfg, s, 0.0, 1, |_, _, _| {}).expect("run")
}

fn state_bits(s: &State) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    for a in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        v.extend(a.iter().map(|x| x.to_bits()));
    }
    v.extend(
        s.j_rot
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|x| x.to_bits()),
    );
    for k in 0..s.n_zones() {
        for sp in 0..s.x.n_species() {
            v.push(s.x.get(sp, k).to_bits());
        }
    }
    v.extend([s.age.to_bits(), s.dt.to_bits()]);
    // MESA's `s% omega` formed on the final state (`j_rot / i_rot`).
    let cfg = config(0);
    let (rot, _) = cfg.rotation.as_ref().expect("rotation");
    let omega =
        spyres_next_star::rotation::state_omega::<Exact>(s, &rot.controls)
            .expect("omega");
    v.extend(omega.iter().map(|x| x.to_bits()));
    v
}

#[test]
fn a_try_failed_after_the_second_half_leaves_nothing_behind() {
    let dt0 = 1e6 * YEAR;
    let faulted = one_step(1, dt0);
    assert_eq!(faulted.steps.len(), 1, "one accepted step");
    let dt = faulted.steps[0].dt;
    assert!(
        dt < dt0,
        "the fault retried the step at a shorter dt ({dt:e})"
    );
    let direct = one_step(0, dt);
    assert_eq!(direct.steps.len(), 1, "one accepted step");
    assert_eq!(
        direct.steps[0].dt.to_bits(),
        dt.to_bits(),
        "the direct run takes the retry's step"
    );
    println!(
        "faulted retries {:?}, direct retries {:?}",
        faulted.retries, direct.retries
    );
    let (a, b) = (
        state_bits(&faulted.final_state),
        state_bits(&direct.final_state),
    );
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!((a.len(), differ), (b.len(), 0));
}

/// A hook with uniform viscosities `am_nu_omega = 1e8` cm^2 s^-1 held for
/// `s` over `dt`.
fn hook_for(
    s: &State,
    dt: f64,
) -> spyres_next_star::rotation_hook::RotationHook {
    let cfg = config(0);
    let micro = spyres_next_star::run::Micro::new(&cfg).expect("micro");
    let hook = spyres_next_star::rotation_hook::RotationHook::new(
        cfg.rotation_run.as_ref().expect("run"),
        micro.eos.fast().cloned().expect("fast EOS"),
        micro.net.clone(),
        cfg.kap.clone(),
        2.0 / 3.0,
    );
    let nz = s.n_zones();
    *hook.products.lock().expect("lock") =
        Some(spyres_next_star::rotation_hook::RotationProducts {
            key: (s.age.to_bits(), dt.to_bits()),
            am_nu_omega: vec![1e8; nz],
            am_nu_j: vec![0.0; nz],
            d_es: vec![0.0; nz],
            d_st: vec![0.0; nz],
            nu_st: vec![0.0; nz],
            d_mix: vec![0.0; nz],
            d_mix_rotation: vec![0.0; nz],
            opacity: None,
        });
    hook
}

fn j_bits(s: &State) -> Vec<u64> {
    s.j_rot
        .as_deref()
        .expect("j_rot")
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn the_first_half_runs_once_per_try_and_again_after_a_reset() {
    let cfg = config(0);
    let dt = 1e6 * YEAR;
    let mut s0 = start(&cfg, dt);
    // Differential rotation, so the transport moves j_rot.
    let nz = s0.n_zones();
    if let Some(j) = s0.j_rot.as_mut() {
        for (k, v) in j.iter_mut().enumerate() {
            *v *= 1.0 + 0.1 * k as f64 / nz as f64;
        }
    }
    let hook = hook_for(&s0, dt);
    let rot = StructureRotation::default();
    let mut a = s0.clone();
    hook.first_half::<Exact>(&mut a, &rot, dt)
        .expect("first half");
    assert!(j_bits(&a) != j_bits(&s0), "the first half moved j_rot");
    // A later pass of the try (the corrector's) finds the first half's
    // j_rot and takes no second one.
    let mut b = a.clone();
    hook.first_half::<Exact>(&mut b, &rot, dt)
        .expect("later pass");
    assert!(j_bits(&b) == j_bits(&a), "no second first half");
    // A trial reset to the start (a retry at the same step) takes it
    // again, with the same result.
    let mut c = s0.clone();
    hook.first_half::<Exact>(&mut c, &rot, dt)
        .expect("reset trial");
    assert!(j_bits(&c) == j_bits(&a), "the same first half again");
    // Any other j_rot in a pass of the same try is the assertion.
    let mut d = a.clone();
    if let Some(j) = d.j_rot.as_mut() {
        j[3] *= 1.0 + 1e-12;
    }
    let err = hook
        .first_half::<Exact>(&mut d, &rot, dt)
        .expect_err("a changed j_rot is refused");
    assert!(err.to_string().contains("first half"), "{err}");
}

#[test]
fn a_rotating_run_with_the_corrector_on_every_try_completes() {
    // With the corrector on every try, each try takes a second transport
    // pass; a second first half there would be refused.
    let mut cfg = config(0);
    cfg.corrector = spyres_next_star::recipe::CorrectorPass::HeldD;
    let s = start(&cfg, 1e6 * YEAR);
    let out = evolve::<Exact>(&cfg, s, 0.0, 3, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len(), 3);
}

#[test]
fn clear_try_drops_stale_products_and_first_half_for_same_age_and_dt() {
    let cfg = config(0);
    let dt = 1e6 * YEAR;
    let s0 = start(&cfg, dt);
    let hook = hook_for(&s0, dt);
    let rot = StructureRotation::default();
    let mut a = s0.clone();
    hook.first_half::<Exact>(&mut a, &rot, dt)
        .expect("first half");
    assert!(hook.products.lock().expect("products").is_some());
    assert!(hook.first_half.lock().expect("first_half").is_some());
    hook.clear_try();
    assert!(hook.products.lock().expect("products").is_none());
    assert!(hook.first_half.lock().expect("first_half").is_none());
}
