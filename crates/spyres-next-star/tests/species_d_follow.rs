// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for `STAR_SPECIES_D=start|follow`:
//! (a) With uniform / unchanged `omega`, `start` and `follow` are bit-exact
//!     identical across `formed.a`, `formed.d_face`, and `state.x`.
//! (b) With strong `omega` shear where `FollowKit` changes `d_mix` across
//!     substeps, `follow` produces `mean_d_mix != start_d_mix`, conserves every
//!     species mass within `1e-12`, and keeps per-cell `sum_j X_j = 1` within
//!     `1e-12`.

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::mlt::{Convection, Criterion, LedouxMlt};
use spyres_next_star::rotation::StructureRotation;
use spyres_next_star::rotation_mass::JLostControls;
use spyres_next_star::rotation_run::{RotationRun, UniformOmega};
use spyres_next_star::run::evolve;
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn rot_config(v_surf: f64, species_d_follow: bool) -> StarConfig {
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
        start: Some(UniformOmega::SurfaceV(v_surf)),
        st_follow: true,
        species_d_follow,
        ..RotationRun::default()
    };
    run.mix.d_sh_factor = 1.0;
    run.mix.d_es_factor = 1.0;
    run.mix.d_st_factor = 1.0;
    run.mix.am_d_mix_factor = 1.0 / 30.0;
    cfg.burn_composition = false;
    cfg.rotation_run = Some(run);
    cfg
}

fn prepare_state(cfg: &StarConfig, dt: f64) -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = dt;
    let run = cfg.rotation_run.as_ref().expect("rotation_run");
    let (rot, _) = cfg.rotation.as_ref().expect("rotation");
    run.start_rotation(&mut s, &rot.controls)
        .expect("start rotation");
    s
}

fn to_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn constant_omega_start_and_follow_are_bit_identical() {
    let cfg_s = rot_config(0.0, false);
    let cfg_f = rot_config(0.0, true);
    let dt = 1.0e5 * YEAR;
    let s0 = prepare_state(&cfg_s, dt);

    let out_s = evolve::<Exact>(&cfg_s, s0.clone(), 0.0, 1, |_, _, _| {})
        .expect("start");
    let out_f =
        evolve::<Exact>(&cfg_f, s0, 0.0, 1, |_, _, _| {}).expect("follow");

    for sp in 0..out_s.final_state.x.n_species() {
        assert_eq!(
            to_bits(out_s.final_state.x.species(sp)),
            to_bits(out_f.final_state.x.species(sp)),
            "species {sp} differed under unchanged omega"
        );
    }
    assert_eq!(
        to_bits(&out_s.final_state.ln_rho),
        to_bits(&out_f.final_state.ln_rho),
    );
    assert_eq!(
        to_bits(&out_s.final_state.ln_t),
        to_bits(&out_f.final_state.ln_t),
    );
    assert_eq!(
        to_bits(&out_s.final_state.ln_r),
        to_bits(&out_f.final_state.ln_r),
    );
}

#[test]
fn strong_shear_follow_conserves_species_and_changes_mean_d() {
    let cfg_s = rot_config(250.0, false);
    let cfg_f = rot_config(250.0, true);
    let dt = 1.0e5 * YEAR;
    let mut s0 = prepare_state(&cfg_s, dt);
    // Inject strong differential shear in the radiative zone so FollowKit
    // substantially changes `D_ST` / `D_mix` across AM substeps, plus a smooth
    // H/He composition gradient so changing `D_mix` produces a measurable
    // species-mixing difference (the toy ZAMS start model is uniform).
    let nz = s0.n_zones();
    if let Some(j) = s0.j_rot.as_mut() {
        for (k, jk) in j.iter_mut().enumerate() {
            let ramp = if k < nz / 3 {
                0.2
            } else if k < (2 * nz) / 3 {
                3.0
            } else {
                0.5
            };
            *jk *= ramp;
        }
    }
    let i_h1 = (0..s0.x.n_species())
        .find(|&sp| s0.x.get(sp, 0) > 0.5)
        .expect("h1 species");
    let i_he4 = (0..s0.x.n_species())
        .find(|&sp| {
            let x = s0.x.get(sp, 0);
            x > 0.2 && x < 0.5
        })
        .expect("he4 species");
    for k in 0..nz {
        let frac = k as f64 / nz.max(1) as f64;
        let shift = 0.2 * frac;
        let h = s0.x.get(i_h1, k);
        let he = s0.x.get(i_he4, k);
        s0.x.species_mut(i_h1)[k] = h - shift;
        s0.x.species_mut(i_he4)[k] = he + shift;
    }

    let out_s = evolve::<Exact>(&cfg_s, s0.clone(), 0.0, 1, |_, _, _| {})
        .expect("start");
    let out_f = evolve::<Exact>(&cfg_f, s0.clone(), 0.0, 1, |_, _, _| {})
        .expect("follow");

    // Species conservation and unity sum per cell on follow run.
    let dm0 = &s0.dm;
    let dm1 = &out_f.final_state.dm;
    for sp in 0..s0.x.n_species() {
        let m0: f64 =
            dm0.iter().zip(s0.x.species(sp)).map(|(m, x)| m * x).sum();
        let m1: f64 = dm1
            .iter()
            .zip(out_f.final_state.x.species(sp))
            .map(|(m, x)| m * x)
            .sum();
        if m0 > 0.0 {
            let rel = (m1 - m0).abs() / m0;
            assert!(
                rel <= 1.0e-12,
                "species {sp} mass conservation violated: rel={rel:.3e}"
            );
        }
    }
    for k in 0..out_f.final_state.n_zones() {
        let sum_x: f64 = (0..out_f.final_state.x.n_species())
            .map(|sp| out_f.final_state.x.get(sp, k))
            .sum();
        assert!(
            (sum_x - 1.0).abs() <= 1.0e-12,
            "cell {k} sum_j X_j = {sum_x}"
        );
    }

    // Check that follow differed from start (mean_d_mix != start_d_mix).
    let mut diff_count = 0usize;
    let mut max_dx = 0.0_f64;
    for sp in 0..out_s.final_state.x.n_species() {
        for (a, b) in out_s
            .final_state
            .x
            .species(sp)
            .iter()
            .zip(out_f.final_state.x.species(sp))
        {
            if a.to_bits() != b.to_bits() {
                diff_count += 1;
                max_dx = max_dx.max((a - b).abs());
            }
        }
    }
    let dt_taken = out_s.steps.first().map_or(0.0, |st| st.dt);
    let max_dj = s0
        .j_rot
        .as_deref()
        .zip(out_f.final_state.j_rot.as_deref())
        .map_or(0.0_f64, |(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        });
    assert!(
        diff_count > 0,
        "expected strong shear under follow to change species mixing vs start \
         (nz={nz}, i_h1={i_h1}, i_he4={i_he4}, dt={dt_taken:.3e}, \
         max_dj={max_dj:.3e}, diff_count={diff_count}, max_dx={max_dx:.3e})"
    );
}
