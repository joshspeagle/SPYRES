// SPDX-License-Identifier: GPL-3.0-or-later
//! Core AD, ZAMS, model I/O, Jacobian, and photosphere unit tests.

use crate::*;
use spyres_const::{MixingType, M_SUN, SECYER};

#[test]
fn test_star_ad_order1_shifts_and_chain_rule_match_analytic_derivatives() {
    let lnd_00 = StarAdOrder1::variable(2.0, I_LND_00);
    let lnt_00 = StarAdOrder1::variable(16.0, I_LNT_00);
    let f_cell = (lnd_00 * 1.5 + lnt_00 * 0.5).exp();
    let expected_val = spyres_math::exp(2.0_f64 * 1.5 + 16.0 * 0.5);
    assert!((f_cell.val - expected_val).abs() <= 1.0e-12 * expected_val);
    assert!(
        (f_cell.d1[I_LND_00] - 1.5 * expected_val).abs()
            <= 1.0e-12 * expected_val
    );
    assert!(
        (f_cell.d1[I_LNT_00] - 0.5 * expected_val).abs()
            <= 1.0e-12 * expected_val
    );

    let shifted_m1 = f_cell.shift_m1();
    assert_eq!(shifted_m1.d1[I_LND_M1], f_cell.d1[I_LND_00]);
    assert_eq!(shifted_m1.d1[I_LNT_M1], f_cell.d1[I_LNT_00]);
    assert_eq!(shifted_m1.d1[I_LND_00], 0.0);

    let shifted_p1 = f_cell.shift_p1();
    assert_eq!(shifted_p1.d1[I_LND_P1], f_cell.d1[I_LND_00]);
    assert_eq!(shifted_p1.d1[I_LNT_P1], f_cell.d1[I_LNT_00]);
    assert_eq!(shifted_p1.d1[I_LND_00], 0.0);
}

#[test]
fn test_zams_4msun_star_test_interpolation_and_initial_timestep() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();

    let yrs = yrs_for_init_timestep(4.0);
    assert!((yrs - 3125.0).abs() <= 1.0e-12);

    let model = load_zams_model(controls, job).expect("load 4 Msun ZAMS model");
    assert_eq!(model.nz, 2464);
    assert_eq!(model.species, 8);
    assert!((model.mstar - 4.0 * M_SUN).abs() <= 1.0e-12 * model.mstar);
    // `model_builder` leaves `dt = 0` and sets `dt_next` from
    // `yrs_for_init_timestep` (`star/private/init.f90:896, 1015-1017`).
    assert_eq!(model.dt.to_bits(), 0.0_f64.to_bits());
    assert!((model.dt_next - 3125.0 * SECYER).abs() <= 1.0e-12 * model.dt_next);
    assert!((model.q[0] - 1.0).abs() <= 1.0e-15);

    let dq_sum: f64 = model.dq.iter().sum();
    assert!((dq_sum - 1.0).abs() <= 1.0e-14);
    for k in [0, model.nz / 2, model.nz - 1] {
        let xa_sum: f64 = model.cell_xa(k).iter().sum();
        assert!((xa_sum - 1.0).abs() <= 1.0e-14);
    }
}

#[test]
fn test_mod_and_photo_roundtrip_preserve_state() {
    let controls = StarControls {
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let model = load_zams_model(controls.clone(), job.clone())
        .expect("load 1 Msun ZAMS");

    let mod_text = write_mod_string(&model).expect("write .mod");
    let model_from_mod = read_mod_str(&mod_text, controls.clone(), job.clone())
        .expect("read .mod");
    assert_eq!(model_from_mod.nz, model.nz);
    assert_eq!(model_from_mod.species, model.species);
    for k in [0, model.nz / 2, model.nz - 1] {
        assert!((model_from_mod.lnd[k] - model.lnd[k]).abs() <= 1.0e-14);
        assert!((model_from_mod.ln_t[k] - model.ln_t[k]).abs() <= 1.0e-14);
        assert!((model_from_mod.ln_r[k] - model.ln_r[k]).abs() <= 1.0e-14);
        assert!(
            (model_from_mod.lum[k] - model.lum[k]).abs()
                <= 1.0e-14 * model.lum[k].abs().max(1.0)
        );
    }

    let photo_bytes = write_photo_bytes(&model);
    let model_from_photo =
        read_photo_bytes(&photo_bytes, controls, job).expect("read .photo");
    assert_eq!(model_from_photo.lnd, model.lnd);
    assert_eq!(model_from_photo.ln_t, model.ln_t);
    assert_eq!(model_from_photo.ln_r, model.ln_r);
    assert_eq!(model_from_photo.lum, model.lum);
    assert_eq!(model_from_photo.dq, model.dq);
    assert_eq!(model_from_photo.xa, model.xa);
}

#[test]
fn test_set_hydro_vars_on_4msun_zams_model_populates_convective_core() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");

    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    let k_center = model.nz - 1;
    assert!(model.peos[k_center] > 1.0e16);
    assert!(model.t[k_center] > 2.0e7);
    assert!(model.eps_nuc[k_center] > 100.0);
    // `set_vars` does not evaluate the surface BC; the equations do
    // (`star/private/hydro_eqns.f90:838`).
    crate::hydro::brunt_surf::eval_surf_bc(&mut model).expect("surface BC");
    assert!(model.teff > 1.0e4 && model.teff < 2.5e4);
    assert!(model.ln_peos_surf_ad.val.is_finite());
    assert!(model.ln_t_surf_ad.val.is_finite());

    let n_conv_core = (model.nz - 200..model.nz)
        .filter(|&k| model.mixing_type[k] == MixingType::ConvectiveMixing)
        .count();
    assert!(n_conv_core > 50);
}

#[test]
fn test_build_pre_ms_model_1msun_converges_to_convective_polytrope() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.04,
        ..StarJobControls::default()
    };

    let mut model =
        build_pre_ms_model(controls, job).expect("build 1 Msun pre-MS");
    assert!(model.nz > 50);
    set_hydro_vars(&mut model, true, true).expect("set_hydro_vars on pre-MS");
    assert!(model.t[model.nz - 1] > 2.5e5);
    assert!(model.peos[model.nz - 1] > model.peos[0]);
}

#[test]
fn test_henyey_jacobian_blocks_match_central_finite_differences() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");
    model.dt = 1.0;
    set_hydro_vars(&mut model, false, false).expect("init hydro vars");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let eps = 1.0e-7;
    for include_chem in [false, true] {
        let sys = eval_henyey_equations(&mut model, include_chem)
            .expect("eval equations");
        let nvar = sys.nvar;
        let blk_sz = nvar * nvar;
        let check_blk = |blk: &[f64],
                         sys_p: &HenyeySystem,
                         sys_m: &HenyeySystem,
                         k_eq: usize,
                         i_equ: usize,
                         j_var: usize,
                         j_ref: Option<(usize, f64)>,
                         name: &str| {
            // Columns are derivatives with respect to `x / x_scale`; a step
            // of `eps * scale_j` on `e_j - e_ref` gives
            // `blk_j - (scale_j / scale_ref) * blk_ref`.
            let idx_eq = k_eq * nvar + i_equ;
            let fd = (sys_p.equ[idx_eq] - sys_m.equ[idx_eq]) / (2.0 * eps);
            let mut ad = blk[k_eq * blk_sz + i_equ * nvar + j_var];
            if let Some((j_ref, ratio)) = j_ref {
                ad -= ratio * blk[k_eq * blk_sz + i_equ * nvar + j_ref];
            }
            let tol = 5.0e-5 * ad.abs().max(fd.abs()).max(1.0);
            assert!(
                (ad - fd).abs() <= tol,
                "{name} mismatch (chem={include_chem}) at k={k_eq}, \
                 equ={i_equ}, var={j_var}: ad={ad}, fd={fd}"
            );
        };

        let nvar_hydro = model.layout.nvar_hydro;
        let k_list = if include_chem {
            vec![model.nz - 2]
        } else {
            vec![0, model.nz / 2, model.nz - 1]
        };
        for k_var in k_list {
            // `set_basic_vars` clamps `xa` to [0, 1] and renormalizes when
            // |sum - 1| > 1e-12 (`star/private/hydro_vars.f90:746-754`), so a
            // lone `xa` perturbation of this size would be rescaled. Chemistry
            // columns are therefore perturbed along `e_j - e_ref` (sum
            // preserved) and compared with `ad_j - ad_ref`, where `ref` is the
            // most abundant isotope of the zone.
            let j_ref = (nvar_hydro..nvar).max_by(|&a, &b| {
                model.xa[k_var * model.species + a - nvar_hydro].total_cmp(
                    &model.xa[k_var * model.species + b - nvar_hydro],
                )
            });
            for j_var in 0..nvar {
                let j_ref = if j_var < nvar_hydro { None } else { j_ref };
                if j_ref == Some(j_var) {
                    continue;
                }
                let scale = sys.x_scale[k_var * nvar + j_var];
                let ref_pair =
                    j_ref.map(|r| (r, scale / sys.x_scale[k_var * nvar + r]));
                let delta = eps * scale;
                // A negative step on an isotope with `xa < delta` would be
                // clamped to 0 by `set_basic_vars`, so those columns cannot
                // be checked by central differences.
                if j_var >= nvar_hydro
                    && model.xa[k_var * model.species + j_var - nvar_hydro]
                        < 10.0 * delta
                {
                    continue;
                }

                let perturb = |sign: f64| -> HenyeySystem {
                    let mut m = model.clone();
                    if j_var < nvar_hydro {
                        m.xh[k_var * nvar_hydro + j_var] += sign * delta;
                        m.unpack_xh();
                        m.set_m_grav_and_grav().expect("set_m_grav_and_grav");
                    } else {
                        let j_iso = j_var - nvar_hydro;
                        m.xa[k_var * m.species + j_iso] += sign * delta;
                        if let Some(j_ref) = j_ref {
                            m.xa[k_var * m.species + j_ref - nvar_hydro] -=
                                sign * delta;
                        }
                    }
                    eval_henyey_equations(&mut m, include_chem)
                        .expect("perturbed eval")
                };
                let sys_p = perturb(1.0);
                let sys_m = perturb(-1.0);

                let i_start = if j_var < nvar_hydro { 0 } else { nvar_hydro };
                for i_equ in i_start..nvar {
                    check_blk(
                        &sys.dblk, &sys_p, &sys_m, k_var, i_equ, j_var,
                        ref_pair, "dblk",
                    );
                    if k_var + 1 < model.nz {
                        check_blk(
                            &sys.lblk,
                            &sys_p,
                            &sys_m,
                            k_var + 1,
                            i_equ,
                            j_var,
                            ref_pair,
                            "lblk",
                        );
                    }
                    if k_var > 0 {
                        check_blk(
                            &sys.ublk,
                            &sys_p,
                            &sys_m,
                            k_var - 1,
                            i_equ,
                            j_var,
                            ref_pair,
                            "ublk",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_do1_energy_eqn_time_centers_non_nuc_neu() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 100.0;
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let k = model.nz - 1;
    let x_scale = compute_x_scale(&model, false);
    let mut sys_base =
        HenyeySystem::new(model.nz, model.layout.nvar_hydro, x_scale.clone());
    do1_energy_eqn(&model, k, false, &mut sys_base).expect("energy eqn");

    let delta_neu = 1.0e4_f64;
    let mut model_trial = model.clone();
    model_trial.non_nuc_neu[k] += delta_neu;
    let mut sys_trial =
        HenyeySystem::new(model.nz, model.layout.nvar_hydro, x_scale);
    do1_energy_eqn(&model_trial, k, false, &mut sys_trial).expect("energy eqn");

    let i_equ = model.layout.i_dlne_dt;
    let idx = k * model.layout.nvar_hydro + i_equ;
    let scal = model.dt / model.energy_start[k].max(1.0);
    let expected_diff = -0.5 * delta_neu * scal;
    let actual_diff = sys_trial.equ[idx] - sys_base.equ[idx];
    assert!(
        (actual_diff - expected_diff).abs() <= 1.0e-12 * expected_diff.abs(),
        "expected time-centered 0.5*delta_neu shift {expected_diff}, got {actual_diff}"
    );
}

#[test]
fn test_tdc_mlt_vc_old_preserved_across_pre_step_remesh_and_mod_roundtrip() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        mesh_delta_coeff: 2.5,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, false, false, true).expect("step 1");
    assert!(model.aux.have_mlt_vc);

    let vc_after_step1 = model.mlt_vc.clone();
    let xq_after_step1 = model.xq.clone();
    assert!(vc_after_step1.iter().any(|&v| v > 0.0));

    // 1. Active remesh (`ns1 + nm1 > 0`) interpolates face `mlt_vc` onto new `xq`
    // without prematurely stepping TDC before `save_old_values()`.
    model.aux.okay_to_set_mlt_vc = false;
    model.controls.okay_to_remesh = true;
    model.controls.mesh_delta_coeff = 2.5;
    let dt1 = model.dt;
    let (ns1, nm1, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt1)
            .expect("active remesh");
    assert!(ns1 + nm1 > 0);
    assert_ne!(model.nz, xq_after_step1.len());
    // 2. Converge mesh adaptation, then verify a 0-split/0-merge pre-step call
    // runs `set_hydro_vars` while `okay_to_set_mlt_vc == false` and leaves
    // `model.mlt_vc` byte-identical.
    for _ in 0..8 {
        let (s, m, _) =
            crate::evolve::support::remesh_star_before_step(&mut model, dt1)
                .expect("converge remesh");
        if s + m == 0 {
            break;
        }
    }
    let vc_settled = model.mlt_vc.clone();
    let (ns0, nm0, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt1)
            .expect("no-op remesh on already-adapted mesh");
    assert_eq!((ns0, nm0), (0, 0));
    assert_eq!(
        model.mlt_vc, vc_settled,
        "set_hydro_vars inside remesh_star_before_step must not overwrite mlt_vc"
    );
    model.save_old_values();
    assert_eq!(model.aux.mlt_vc_old, model.mlt_vc);
    assert!(model.aux.mlt_vc_old.iter().any(|&v| v > 0.0));

    // Radiative .mod roundtrip with mlt_vc == 0 still preserves have_mlt_vc = true.
    model.mlt_vc.fill(0.0);
    model.aux.have_mlt_vc = true;
    let mod_txt = write_mod_string(&model).expect("write radiative .mod");
    let reloaded =
        read_mod_str(&mod_txt, model.controls.clone(), model.job.clone())
            .expect("read radiative .mod");
    assert!(reloaded.aux.have_mlt_vc);
}

/// `prepare_for_new_step` calls `set_phot_info` after `set_vars_if_needed`
/// (`star/private/evolve.f90:1891-1893`), and `new_generation` then stores
/// that `Teff` as `Teff_old` (`star/private/evolve_support.f90:94`), which
/// the `delta_lgTeff` and `delta_HR` timestep limits read
/// (`star/private/timestep.f90:1270-1271, 1998-2000`). `set_vars` does not
/// set `Teff`, so a stale value before the step must not reach `Teff_old`.
#[test]
fn test_teff_old_is_the_prepare_for_new_step_photosphere_teff() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, false, false, true).expect("first step");
    // `L(1)` and `r(1)` do not change before `new_generation` without a
    // remesh, and `tau_factor = 1` puts the photosphere at the surface.
    assert!(model.controls.tau_factor >= 1.0);
    let expected =
        crate::io::report::eval_photosphere_info(&model).black_body_t;
    model.teff = -1.0;
    let rep =
        star_evolve_step(&mut model, false, false, true).expect("second step");
    assert!(rep.converged);
    assert_eq!(
        model.aux.step_hist.teff_old.to_bits(),
        expected.to_bits(),
        "Teff_old {} vs prepare_for_new_step Teff {expected}",
        model.aux.step_hist.teff_old
    );
}

/// `cached_photosphere_info` errors when `model.photosphere` is unset,
/// `set_phot_info` populates `model.photosphere`, mutating radii later (as in
/// `do_adjust_mass`) without calling `set_phot_info` leaves
/// `cached_photosphere_info` at the cached snapshot while
/// `eval_photosphere_info` reflects the live mesh
/// (`star/private/star_utils.f90:1094-1125`), and `PrimaryStateBuffer` restores
/// `model.teff` without restoring `model.photosphere` (`evolve_support.f90:147-240`).
#[test]
fn test_cached_photosphere_info_tracks_last_set_phot_info_and_buffer() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    assert!(model.photosphere.is_none());
    assert!(matches!(
        crate::io::report::cached_photosphere_info(&model),
        Err(crate::controls::StarError::InvalidInput(_))
    ));

    let teff = crate::io::report::set_phot_info(&mut model);
    let snap = crate::io::report::cached_photosphere_info(&model)
        .expect("cached photosphere after set_phot_info");
    assert_eq!(model.teff.to_bits(), teff.to_bits());
    assert_eq!(snap.black_body_t.to_bits(), teff.to_bits());

    let buf = PrimaryStateBuffer::from_model(&model);
    model.r[0] *= 0.99;
    model.ln_r[0] = spyres_math::log(model.r[0]);
    let cached_after = crate::io::report::cached_photosphere_info(&model)
        .expect("cached photosphere stays at snapshot");
    let live_after = crate::io::report::eval_photosphere_info(&model);
    assert_eq!(cached_after.r_rsun.to_bits(), snap.r_rsun.to_bits());
    assert_ne!(cached_after.r_rsun.to_bits(), live_after.r_rsun.to_bits());

    // Simulate a subsequent `set_phot_info` before retry rollback:
    // `PrimaryStateBuffer` restores `teff` (`evolve_support.f90:167`), while
    // `photosphere` remains at the last `set_phot_info` snapshot.
    let updated_teff = crate::io::report::set_phot_info(&mut model);
    assert_ne!(updated_teff.to_bits(), teff.to_bits());
    buf.restore_into(&mut model).expect("restore_into");
    assert_eq!(model.teff.to_bits(), teff.to_bits());
    assert_eq!(
        crate::io::report::cached_photosphere_info(&model)
            .expect("photosphere survives PrimaryStateBuffer restore")
            .r_rsun
            .to_bits(),
        live_after.r_rsun.to_bits()
    );

    model.photosphere = None;
    buf.restore_into(&mut model)
        .expect("restore_into when None");
    assert!(matches!(
        crate::io::report::cached_photosphere_info(&model),
        Err(crate::controls::StarError::InvalidInput(_))
    ));
}

#[test]
fn test_pulse_gyre_saio_and_step_report_photosphere_paths() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");

    assert!(crate::pulse::gyre_data::GyreDataInput::from_model(&model).is_err());
    let mut strict_model = model.clone();
    strict_model.nz = 1;
    strict_model.controls.tau_factor = 1.0;
    assert!(matches!(
        crate::pulse::saio::get_saio_data_strict(
            &strict_model,
            false,
            false,
        ),
        Err(crate::pulse::write::PulseWriteError::Upstream(msg))
            if msg.contains("photosphere")
    ));
    assert!(matches!(
        crate::pulse::saio::export_saio(&model, true, false),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        crate::pulse::exporters::export_pulse_by_format(&model, "saio", true),
        Err(StarError::InvalidInput(_))
    ));

    model.controls.tau_factor = 1.0;
    crate::io::report::set_phot_info(&mut model);
    crate::io::report::set_phot_info(&mut strict_model);
    let cached = crate::io::report::cached_photosphere_info(&model)
        .expect("cached photosphere");
    let saio_before = crate::pulse::saio::export_saio(&model, true, false)
        .expect("export_saio");

    // Shift live photospheric radius via `tau_factor < 1` without mutating interior
    // mesh arrays read by `export_saio` (on `nz == 1`, shift `strict_model.r[0]`).
    model.controls.tau_factor = 0.01;
    strict_model.r[0] *= 2.0;
    let live = crate::io::report::eval_photosphere_info(&model);
    assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());

    let gyre_in = crate::pulse::gyre_data::GyreDataInput::from_model(&model)
        .expect("GyreDataInput");
    assert_eq!(gyre_in.photosphere_r.to_bits(), cached.r_rsun.to_bits());
    let (saio_global, _) =
        crate::pulse::saio::get_saio_data_strict(&strict_model, false, false)
            .expect("get_saio_data_strict");
    assert_eq!(
        saio_global[2].to_bits(),
        spyres_math::log10(cached.r_rsun).to_bits()
    );
    assert_eq!(
        crate::pulse::saio::export_saio(&model, true, false)
            .expect("cached export_saio"),
        saio_before
    );
    // `StepReportContext::compute` (`report.f90:327`) calls `set_phot_info` live.
    let rep_ctx = crate::io::report::StepReportContext::compute(&model)
        .expect("StepReportContext::compute");
    assert_eq!(rep_ctx.phot.r_rsun.to_bits(), live.r_rsun.to_bits());
    assert_ne!(rep_ctx.phot.r_rsun.to_bits(), cached.r_rsun.to_bits());
}
