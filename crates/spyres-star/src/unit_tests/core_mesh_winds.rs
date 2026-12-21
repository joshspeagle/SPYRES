// SPDX-License-Identifier: GPL-3.0-or-later
//! Core convective-boundary, remesh, wind, and rotation-refresh unit tests.

use crate::*;
use spyres_const::{MixingType, M_SUN, SECYER};

#[test]
fn test_convective_boundaries_overshoot_diffusion_and_winds_conserve_mass() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls::default();
    let mut model = load_zams_model(controls, job).expect("load 4 Msun");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    clean_mixing_glitches(&mut model, 1.0, 0.1);
    let n_bdy = locate_convection_boundaries(&mut model)
        .expect("locate_convection_boundaries");
    assert_eq!(model.aux.mixing.cz_bdy_dq.len(), model.nz);
    assert_eq!(n_bdy, 5);

    let ov_cfg = OvershootConfig::default();
    crate::mix::overshoot::apply_overshoot_configs(&mut model, &[ov_cfg])
        .expect("apply_overshoot_configs");
    let n_ov = model
        .mixing_type
        .iter()
        .filter(|&&m| m == MixingType::OvershootMixing)
        .count();
    assert!(n_ov > 0);

    compute_convection_sigmas(&mut model, 1.0e8, 1.0, 1.0e10).unwrap();
    let dxdt_mix = eval_dxdt_mix(&model);
    for j in 0..model.species {
        let net_mass_rate: f64 = (0..model.nz)
            .map(|k| model.dm[k] * dxdt_mix[k * model.species + j])
            .sum();
        let scale: f64 = (0..model.nz)
            .map(|k| (model.dm[k] * dxdt_mix[k * model.species + j]).abs())
            .sum::<f64>()
            .max(1.0);
        assert!(net_mass_rate.abs() <= 1.0e-12 * scale);
    }

    // Missing photosphere / start-of-step info fails explicitly (`set_mdot`
    // calls `do_set_mdot`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.hot_wind_scheme = String::from("Dutch");
        ctl_mut.cool_wind_rgb_scheme = String::from("Dutch");
        ctl_mut.cool_wind_agb_scheme = String::from("Dutch");
        ctl_mut.dutch_scaling_factor = 1.0;
    }).unwrap();
    model.photosphere = None;
    let err = set_mdot(&mut model, &mut crate::inlist::runner::DefaultStarExtras)
        .unwrap_err();
    assert!(
        matches!(err, StarError::InvalidInput(_)),
        "expected InvalidInput when photosphere unset, got {err}"
    );

    crate::evolve::support::set_start_of_step_info(
        &mut model,
        crate::evolve::support::StartOfStepCall::BeforeDoMesh,
    )
    .expect("set_start_of_step_info");
    let mdot =
        set_mdot(&mut model, &mut crate::inlist::runner::DefaultStarExtras)
            .expect("set_mdot with Dutch wind");
    assert!(mdot < 0.0);
    assert_eq!(mdot.to_bits(), model.mstar_dot.to_bits());

    struct FixedAdjustMdotExtras(f64);
    impl crate::inlist::runner::StarExtras for FixedAdjustMdotExtras {
        fn other_adjust_mdot(
            &mut self,
            _model: &mut StarModel,
            pre_hook_mdot: f64,
        ) -> Result<Option<f64>, StarError> {
            Ok(Some(self.0 * pre_hook_mdot))
        }
    }
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_adjust_mdot = true;
    }).unwrap();
    let adjusted = set_mdot(&mut model, &mut FixedAdjustMdotExtras(2.0))
        .expect("set_mdot with other_adjust_mdot");
    assert_eq!(adjusted.to_bits(), (2.0 * mdot).to_bits());
    assert_eq!(model.mstar_dot.to_bits(), (2.0 * mdot).to_bits());
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_adjust_mdot = false;
    }).unwrap();

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.hot_wind_full_on_t = 7_000.0;
        ctl_mut.cool_wind_full_on_t = 8_000.0;
    }).unwrap();
    let err = set_mdot(&mut model, &mut crate::inlist::runner::DefaultStarExtras)
        .unwrap_err();
    assert!(
        matches!(err, StarError::MicrophysicsError(_)),
        "expected MicrophysicsError for inverted wind T bounds, got {err}"
    );
    let delta_m = -1.0e-6 * M_SUN;
    do_adjust_mass(&mut model, delta_m, None, 0.99, 0.95)
        .expect("do_adjust_mass");
    let dq_sum: f64 = model.dq.iter().sum();
    assert!((dq_sum - 1.0).abs() <= 1.0e-14);
}

#[test]
fn test_remesh_timestep_evolve_and_history_preserve_invariants() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        mesh_delta_coeff: 0.5,
        varcontrol_target: 1.0e-3,
        max_model_number: Some(3),
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.15,
        ..StarJobControls::default()
    };
    let mut model = build_pre_ms_model(controls, job).expect("build pre-MS");
    model.dt = 10.0 * SECYER;
    model.dt_next = model.dt;
    set_hydro_vars(&mut model, false, false).expect("init hydro");

    let mass_h1_before: f64 = (0..model.nz)
        .map(|k| model.dm[k] * model.xa[k * model.species])
        .sum();
    let (n_splits, _n_merges) =
        do_adjust_mesh(&mut model, &MeshFunctionConfig::default())
            .expect("do_adjust_mesh");
    assert!(n_splits > 0);
    let mass_h1_after: f64 = (0..model.nz)
        .map(|k| model.dm[k] * model.xa[k * model.species])
        .sum();
    assert!((mass_h1_after - mass_h1_before).abs() <= 1.0e-12 * mass_h1_before);

    let reports =
        star_evolve(&mut model, 5, false, false, true).expect("star_evolve");
    // A new pre-MS model starts at model_number 0 (`star/private/init.f90:676`,
    // #359), so reaching `max_model_number = 3` takes three steps.
    assert_eq!(reports.len(), 3);
    assert_eq!(model.model_number, 3);
    assert!(model.star_age > 0.0);

    let h_row = extract_history_row(&model).expect("extract_history_row");
    assert_eq!(h_row.model_number, 3);
    let h_str = format_history_row(&h_row);
    assert!(h_str.contains('3'));
    let prof_str = format_profile_string(&model);
    assert!(prof_str.contains("photosphere_L"));
}

#[test]
fn test_default_star_controls_zbase_sentinel_and_wind_surface_z_fallback() {
    assert_eq!(StarControls::default().zbase, -1.0);

    let mut m_uninit =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS with default controls");
    assert_eq!(m_uninit.kap_config.zbase, -1.0);
    let err = set_hydro_vars(&mut m_uninit, true, true)
        .expect_err("Type 2 opacities must reject default zbase = -1.0");
    assert!(format!("{err}").contains("zbase"));

    // With Type 2 off and kap_config.zbase = -1.0, hot winds use surface 1-X-Y
    // rather than solar Z = 0.02 (`star/private/winds.f90:336-341`).
    let mut m_lowz = load_zams_model(
        StarControls {
            initial_mass: 20.0,
            hot_wind_full_on_t: 1.0e4,
            cool_wind_full_on_t: 9.0e3,
            vink_scaling_factor: 1.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("20 Msun ZAMS");
    m_lowz.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.hot_wind_scheme = String::from("Vink");
    }).unwrap();
    m_lowz.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_type2_opacities = false;
        ctl_mut.use_zbase_for_type1 = false;
    }).unwrap();
    for k in 0..m_lowz.nz {
        let row = m_lowz.cell_xa_mut(k);
        row.fill(0.0);
        row[0] = 0.758; // h1
        row[2] = 0.240; // he4 -> surface Z = 0.002 (0.1 Z_solar)
        row[3] = 0.002; // c12
    }
    m_lowz.finish_init_model().expect("finish_init_model");
    set_hydro_vars(&mut m_lowz, true, true).expect("Type 1 hydro_vars");
    // `finish_load_model` ends in `do_report`, whose `set_phot_info` sets
    // `Teff` (`star/private/report.f90:327`); `set_vars` does not.
    crate::io::report::set_phot_info(&mut m_lowz);
    // `set_start_of_step_info` sets `prev_Ledd` and `starting_T_center`
    // before any `set_mdot` (`star/private/evolve.f90:1784-1787`).
    m_lowz.aux.step_hist.prev_ledd =
        Some(crate::io::report::eval_ledd_erg_s(&m_lowz));
    m_lowz.aux.step_hist.starting_t_center = Some(m_lowz.t[m_lowz.nz - 1]);
    let mut m_solarz = m_lowz.clone();
    m_solarz.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.zbase = 0.02;
    }).unwrap();

    let mdot_lowz =
        crate::winds::driver::do_set_mdot(&mut m_lowz).expect("mdot lowz");
    let mdot_solarz =
        crate::winds::driver::do_set_mdot(&mut m_solarz).expect("mdot solarz");
    assert!(mdot_lowz < 0.0 && mdot_solarz < 0.0);
    assert!(
        mdot_lowz.abs() < 0.5 * mdot_solarz.abs(),
        "surface Z=0.002 Vink wind ({mdot_lowz:e}) must be weaker than Zbase=0.02 ({mdot_solarz:e})"
    );
}

#[test]
fn test_do_set_mdot_with_extras_requires_cache_and_reads_cached_photosphere() {
    struct CaptureWindExtras(std::cell::Cell<Option<f64>>);
    impl crate::inlist::runner::StarExtras for CaptureWindExtras {
        fn other_wind(
            &self,
            _model: &StarModel,
            l: f64,
            _m: f64,
            _r: f64,
            _t: f64,
        ) -> Result<Option<f64>, StarError> {
            self.0.set(Some(l));
            Ok(Some(1.0e-7))
        }
    }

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
    // `set_start_of_step_info` sets `prev_Ledd` and `starting_T_center`
    // before any `set_mdot` (`star/private/evolve.f90:1784-1787`).
    model.aux.step_hist.prev_ledd =
        Some(crate::io::report::eval_ledd_erg_s(&model));
    model.aux.step_hist.starting_t_center = Some(model.t[model.nz - 1]);
    let extras = CaptureWindExtras(std::cell::Cell::new(None));

    let err =
        crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
            .expect_err("unset photosphere cache must fail");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m.contains("photosphere cache is empty"))
    );

    // `star/private/winds.f90:81-84,345` + `report.f90:327`: reads cached `L_phot`.
    crate::io::report::set_phot_info(&mut model);
    let cached = crate::io::report::cached_photosphere_info(&model)
        .expect("cached photosphere");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_wind = true;
        ctl_mut.mix_wind.hot_wind_scheme = String::from("other");
        ctl_mut.cool_wind_rgb_scheme = String::from("other");
        ctl_mut.cool_wind_agb_scheme = String::from("other");
    }).unwrap();
    let expected_l = cached.l_lsun * spyres_const::L_SUN;
    let mdot_before =
        crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
            .expect("cached other_wind mdot");
    assert_eq!(extras.0.get().map(f64::to_bits), Some(expected_l.to_bits()));

    model.lum[0] *= 4.0;
    let live = crate::io::report::eval_photosphere_info(&model);
    assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());
    extras.0.set(None);
    let mdot_after =
        crate::winds::driver::do_set_mdot_with_extras(&mut model, &extras)
            .expect("cached mdot ignores mutated lum[0]");
    assert_eq!(mdot_after.to_bits(), mdot_before.to_bits());
    assert_eq!(extras.0.get().map(f64::to_bits), Some(expected_l.to_bits()));

    // `winds.f90:81-84` uses `s% mstar` and `s% Teff` without synthetic
    // fallbacks: setting `mstar = 0.0` or `teff = 0.0` fails loudly.
    let mut bad_m = model.clone();
    bad_m.mstar = 0.0;
    assert!(matches!(
        crate::winds::driver::do_set_mdot_with_extras(&mut bad_m, &extras),
        Err(StarError::InvalidInput(_))
    ));
    let mut bad_t = model;
    bad_t.teff = 0.0;
    assert!(matches!(
        crate::winds::driver::do_set_mdot_with_extras(&mut bad_t, &extras),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_mdot_redo_iwind_uses_live_get_phot_info_l() {
    struct CaptureWindExtras(std::cell::Cell<Option<f64>>);
    impl crate::inlist::runner::StarExtras for CaptureWindExtras {
        fn other_wind(
            &self,
            _model: &StarModel,
            l: f64,
            _m: f64,
            _r: f64,
            _t: f64,
        ) -> Result<Option<f64>, StarError> {
            self.0.set(Some(l));
            Ok(Some(1.0e-7))
        }
    }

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
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
        ctl_mut.mix_wind.max_mdot_redo_cnt = 1;
        ctl_mut.max_tries_for_implicit_wind = 1;
        ctl_mut.iwind_tolerance = 1.0e-3;
        ctl_mut.iwind_lambda = 0.5;
        ctl_mut.use_other_wind = true;
        ctl_mut.mix_wind.hot_wind_scheme = String::from("other");
        ctl_mut.cool_wind_rgb_scheme = String::from("other");
        ctl_mut.cool_wind_agb_scheme = String::from("other");
    }).unwrap();
    model.mstar_dot = -2.0e-7 * M_SUN / SECYER;
    // `set_start_of_step_info` sets `prev_Ledd` and `starting_T_center`
    // before any `set_mdot` (`star/private/evolve.f90:1784-1787`).
    model.aux.step_hist.prev_ledd =
        Some(crate::io::report::eval_ledd_erg_s(&model));
    model.aux.step_hist.starting_t_center = Some(model.t[model.nz - 1]);

    // With empty cache, `select_mdot_action` (`evolve.f90:800-801`) still runs
    // and passes live `get_phot_info(..., ph_L, ...)`.
    let mut extras = CaptureWindExtras(std::cell::Cell::new(None));
    let live0 = crate::io::report::eval_photosphere_info(&model);
    let mut st0 = crate::winds::mdot_redo::MdotRedoState::setup(&mut model);
    assert!(matches!(
        st0.select_action_with_extras(&mut model, SECYER, &mut extras)
            .expect("iwind without cache"),
        crate::winds::mdot_redo::SelectMdotAction::RedoWithMdot(_)
    ));
    assert_eq!(
        extras.0.get().map(f64::to_bits),
        Some(live0.l_erg.to_bits())
    );

    // With stale cached `photosphere`, end-of-step `iwind` still reads live `lum[0]`.
    crate::io::report::set_phot_info(&mut model);
    model.lum[0] *= 4.0;
    let live_shifted = crate::io::report::eval_photosphere_info(&model);
    assert_ne!(live_shifted.l_erg.to_bits(), live0.l_erg.to_bits());
    extras.0.set(None);
    model.mstar_dot = -2.0e-7 * M_SUN / SECYER;
    let mut st1 = crate::winds::mdot_redo::MdotRedoState::setup(&mut model);
    assert!(matches!(
        st1.select_action_with_extras(&mut model, SECYER, &mut extras)
            .expect("iwind ignores stale cache"),
        crate::winds::mdot_redo::SelectMdotAction::RedoWithMdot(_)
    ));
    assert_eq!(
        extras.0.get().map(f64::to_bits),
        Some(live_shifted.l_erg.to_bits())
    );
}

/// Inside a mass-losing rotating step with `premix_omega = .true.`, `other_torque`
/// at `premix_omega` runs after `do_adjust_mass` and before any solver
/// `set_Teff_info_for_eqns` call (`star/private/evolve.f90:590-627`).
/// `cached_photosphere_info` therefore retains the pre-`do_adjust_mass`
/// photospheric radius set in `set_start_of_step_info` (`:409`, `report.f90:327`),
/// rather than the shifted live `r(1)/Rsun`.
#[test]
fn test_premix_omega_other_torque_reads_cached_pre_adjust_mass_photosphere() {
    struct TorqueRecorder {
        calls: std::cell::RefCell<Vec<(f64, f64)>>,
    }
    impl crate::inlist::runner::StarExtras for TorqueRecorder {
        fn other_torque(&self, model: &StarModel) -> Option<Vec<f64>> {
            let cached = crate::io::report::cached_photosphere_info(model)
                .expect("cached photosphere")
                .r_rsun;
            let live = crate::io::report::eval_photosphere_info(model).r_rsun;
            self.calls.borrow_mut().push((cached, live));
            Some(vec![0.0; model.nz])
        }
    }

    let mut controls = StarControls {
        initial_mass: 15.0,
        initial_z: 0.02,
        zbase: 0.02,
        mass_change: -1.0e-5,
        rotation_flag: true,
        d_omega_flag: true,
        use_other_torque: true,
        ..StarControls::default()
    };
    controls.mix_wind.premix_omega = true;

    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("15 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    crate::init::relax::apply_uniform_rotation(&mut model, 1.0e-5);
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    let init_r = crate::io::report::set_phot_info(&mut model);
    assert!(init_r > 0.0);
    let expected_pre_step_r =
        crate::io::report::cached_photosphere_info(&model)
            .expect("cached photosphere")
            .r_rsun;
    model.save_old_values();
    model.save_start_values().expect("save_start_values");

    let mut recorder = TorqueRecorder {
        calls: std::cell::RefCell::new(Vec::new()),
    };
    let rep = crate::evolve::evolve::star_evolve_step_with_extras(
        &mut model,
        false,
        false,
        true,
        &mut recorder,
    )
    .expect("step converges");
    assert!(rep.converged);
    let calls = recorder.calls.borrow();
    assert!(
        calls.len() >= 2,
        "expected premix and post-Henyey other_torque calls"
    );
    let (premix_cached_r, premix_live_r) = calls[0];
    assert_ne!(
        premix_cached_r.to_bits(),
        premix_live_r.to_bits(),
        "do_adjust_mass must shift live surface radius relative to cached"
    );
    assert_eq!(
        premix_cached_r.to_bits(),
        expected_pre_step_r.to_bits(),
        "premix_omega other_torque must see pre-do_adjust_mass photosphere_r"
    );
}

/// With `okay_to_remesh` and not the first model of the run, upstream calls
/// `set_start_of_step_info(s, 'before do_mesh')` (`star/private/evolve.f90:
/// 1882-1885`), whose `set_gradT_excess_alpha` (`evolve.f90:1790-1793`)
/// smooths against the previous `gradT_excess_alpha_old`; `new_generation`
/// then stores that result as `gradT_excess_alpha_old`
/// (`evolve_support.f90:104`), and the try's `set_start_of_step_info`
/// (`evolve.f90:409`) smooths once more.
///
/// The controls `gradT_excess_lambda1 = 0` and `gradT_excess_beta1 = 1d3`
/// put every model in the `lambda >= lambda1`, `beta <= beta1` branch, so
/// the unsmoothed alpha is 1 (`turb_info.f90:472-474`). With
/// `gradT_excess_age_fraction = f = 0.5` and no `gradT_excess_max_change`,
/// each call gives `alpha = (1 - f) + f*alpha_old` from the stored
/// `alpha_old`, not from the current alpha (`turb_info.f90:501-504`).
/// Starting from `alpha = 0`, `alpha_old = 0.5`: step A, before `do_mesh`
/// `0.5 + 0.5*0.5 = 0.75`, stored as `alpha_old`, then
/// `0.5 + 0.5*0.75 = 0.875`; step B, before `do_mesh`
/// `0.5 + 0.5*0.75 = 0.875`, stored as `alpha_old`, then
/// `0.5 + 0.5*0.875 = 0.9375`. All values are exact in binary. Without the
/// `before do_mesh` call `new_generation` would store the alpha of the
/// previous try, so step A would give `alpha_old = 0` and `alpha = 0.5`.
#[test]
fn test_gradt_excess_alpha_old_takes_before_do_mesh_alpha_over_two_steps() {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    star_evolve_step(&mut model, true, false, true).expect("first step");
    assert_eq!(model.generations, 2);
    assert!(!model.doing_first_model_of_run);

    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            let mw = &mut ctl_mut.mix_wind;
            mw.okay_to_reduce_gradt_excess = true;
            mw.gradt_excess_max_center_h1 = 1.0;
            mw.gradt_excess_min_center_he4 = 0.0;
            mw.gradt_excess_lambda1 = 0.0;
            mw.gradt_excess_beta1 = 1.0e3;
            mw.gradt_excess_age_fraction = 0.5;
            mw.gradt_excess_max_change = -1.0;
        })
        .unwrap();
    model.aux.mixing.gradt_excess_alpha = 0.0;
    model.aux.mixing.gradt_excess_alpha_old = 0.5;

    for (step, (want_old, want_alpha)) in
        [(0.75_f64, 0.875_f64), (0.875, 0.9375)]
            .into_iter()
            .enumerate()
    {
        let rep = star_evolve_step(&mut model, true, false, true)
            .unwrap_or_else(|e| panic!("step {step}: {e}"));
        // A retry restarts the smoothing from a different `alpha_old`
        // (`evolve_support.rs`, `apply_step_pre_physics_with_extras`).
        assert_eq!(rep.retries, 0, "step {step} must not retry");
        assert_eq!(
            model.aux.mixing.gradt_excess_alpha_old.to_bits(),
            want_old.to_bits(),
            "step {step}: alpha_old"
        );
        assert_eq!(
            model.aux.mixing.gradt_excess_alpha.to_bits(),
            want_alpha.to_bits(),
            "step {step}: alpha"
        );
    }
}

/// `set_start_of_step_info(s, 'before do_mesh')` (`star/private/evolve.f90:
/// 1757-1800, 1884`) stores `total_angular_momentum` on the mesh before
/// `do_mesh` (`:1773`), and `new_generation` copies that value into
/// `total_angular_momentum_old` (`evolve_support.f90:93`); the same call
/// zeroes `edv` (`:1771`) and stores `starting_T_center` and `prev_Ledd`
/// (`:1784, 1787`). It leaves `power_he_burn` alone: `do_report` does not
/// call `set_power_info` (`report.f90:139-732`), so `power_he_burn_old`
/// (read by the `delta_lgL_He_limit` check, `timestep.f90:1046`) keeps the
/// end-of-step value of the previous step (`evolve.f90:715`).
///
/// In a run the end-of-step `total_angular_momentum` (`evolve.f90:717`)
/// holds the same value on the same mesh; the test clears it so that only
/// the `before do_mesh` call can supply the pre-remesh value. Without that
/// call `new_generation` would store the total on the remeshed mesh, which
/// differs because the remesh conserves J only to `1d-2`
/// (`adjust_mesh.f90:497-498`).
#[test]
fn test_before_do_mesh_start_of_step_info_sets_total_angular_momentum_old_from_pre_remesh_mesh(
) {
    let controls = StarControls {
        initial_mass: 4.0,
        initial_z: 0.02,
        zbase: 0.02,
        rotation_flag: true,
        okay_to_remesh: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("4 Msun ZAMS");
    let denom = f64::from(u32::try_from(model.nz - 1).expect("nz"));
    for (k, om) in model.omega.iter_mut().enumerate() {
        let frac = f64::from(u32::try_from(k).expect("k")) / denom;
        // The scale only has to make the remesh change the total J, which
        // the precondition below checks: with 1.2e-4 the remap conserved it
        // to the bit once the step's rotation refreshes followed upstream
        // (issue #782), so 1.21e-4 is used.
        *om = 1.21e-4 * (1.0 + 1.5 * frac);
    }
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    let rep =
        star_evolve_step(&mut model, true, false, true).expect("first step");
    assert_eq!(rep.retries, 0, "first step must not retry");
    assert!(!model.doing_first_model_of_run);

    let j_pre = crate::hydro::rotation::total_angular_momentum(&model);
    assert!(j_pre > 0.0);
    let t_center_pre = model.t[model.nz - 1];
    let power_he_burn_pre = model.aux.step_hist.power_he_burn;
    model.aux.step_hist.total_angular_momentum = None;
    model.aux.step_hist.starting_t_center = None;
    model.aux.step_hist.prev_ledd = None;
    model.aux.edv.resize(model.nz * model.species, 1.0);
    model.aux.edv.fill(1.0);

    // Finer mesh so `do_mesh` splits cells.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mesh_delta_coeff = 0.5;
    }).unwrap();
    let dt_prev = model.dt;
    let (ns, nm, _) =
        crate::evolve::support::remesh_star_before_step(&mut model, dt_prev)
            .expect("remesh");
    assert!(ns + nm > 0, "the remesh must change the mesh");
    let j_post = crate::hydro::rotation::total_angular_momentum(&model);
    assert_ne!(
        j_post.to_bits(),
        j_pre.to_bits(),
        "precondition: the remesh changes the total angular momentum"
    );

    let sh = &model.aux.step_hist;
    assert_eq!(
        sh.total_angular_momentum.map(f64::to_bits),
        Some(j_pre.to_bits())
    );
    assert_eq!(
        sh.starting_t_center.map(f64::to_bits),
        Some(t_center_pre.to_bits())
    );
    assert!(sh.prev_ledd.is_some_and(|l| l > 0.0));
    assert!(model.aux.edv.iter().all(|&v| v == 0.0));
    assert_eq!(sh.power_he_burn.to_bits(), power_he_burn_pre.to_bits());

    model.save_old_values();
    let sh = &model.aux.step_hist;
    assert_eq!(
        sh.total_angular_momentum_old.map(f64::to_bits),
        Some(j_pre.to_bits()),
        "new_generation must copy the before-do_mesh total"
    );
    assert_eq!(sh.power_he_burn_old.to_bits(), power_he_burn_pre.to_bits());
}

#[test]
fn test_adjust_mass_interpolates_d_omega_am_nu_rot_and_updates_r_start() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 2.0,
            initial_z: 0.02,
            zbase: 0.02,
            rotation_flag: true,
            d_omega_flag: true,
            am_nu_rot_flag: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 2 Msun ZAMS");
    let nz = model.nz;
    model.omega.fill(1.0e-5);
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.aux.rotmix.d_omega = (0..nz)
        .map(|k| 1.0e8 + 1.0e6 * f64::from(u32::try_from(k).expect("k")))
        .collect();
    model.aux.am_nu_rot = (0..nz)
        .map(|k| 2.0e8 + 2.0e6 * f64::from(u32::try_from(k).expect("k")))
        .collect();
    let old_d_omega = model.aux.rotmix.d_omega.clone();
    let old_am_nu = model.aux.am_nu_rot.clone();

    crate::mesh::adjust_mass::do_adjust_mass(
        &mut model,
        -1.0e-3 * spyres_const::M_SUN,
        None,
        0.998,
        0.995,
    )
    .expect("do_adjust_mass with d_omega and am_nu_rot");

    assert_ne!(
        model.aux.rotmix.d_omega[1].to_bits(),
        old_d_omega[1].to_bits()
    );
    assert_ne!(model.aux.am_nu_rot[1].to_bits(), old_am_nu[1].to_bits());
    assert!(model.aux.rotmix.d_omega.iter().all(|v| v.is_finite()));
    assert!(model.aux.am_nu_rot.iter().all(|v| v.is_finite()));
    assert_eq!(model.aux.r_start.len(), nz);
    assert!(model.aux.r_start[0] > 0.0);
}

#[test]
fn test_remesh_failure_is_retry_only_for_clean_up_fractions_else_terminate() {
    use crate::state::aux_hooks::ResultReason;
    let controls = StarControls {
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    // `remesh = retry` after `clean_up_fractions` fails
    // (`star/private/adjust_mesh.f90:109-116`).
    let clean_up = StarError::MicrophysicsError(format!(
        "{}: bad xa",
        crate::mesh::remap::CLEAN_UP_FRACTIONS_REMESH_FAILED
    ));
    let e = crate::evolve::support::do_mesh_failure(&mut model, clean_up);
    assert!(e.is_retriable(), "{e:?}");
    assert_eq!(
        model.aux.step_hist.result_reason,
        ResultReason::AdjustMeshFailed
    );
    // Any other failure sets `t_adjust_mesh_failed` and terminates
    // (`adjust_mesh.f90:181-418`).
    let other = StarError::ConvergenceFailure(String::from("mesh plan"));
    let e = crate::evolve::support::do_mesh_failure(&mut model, other);
    assert!(
        matches!(&e, StarError::Terminated { reason, .. }
            if reason.starts_with("adjust_mesh_failed")),
        "{e:?}"
    );
    // An error that stops the run upstream passes through.
    let fatal = StarError::InvalidInput(String::from("mesa_error"));
    let e = crate::evolve::support::do_mesh_failure(&mut model, fatal);
    assert!(matches!(e, StarError::InvalidInput(_)), "{e:?}");
}

#[test]
fn test_prepare_for_new_step_failure_terminates_with_nonzero_ierr_and_no_code()
{
    use crate::state::aux_hooks::ResultReason;
    let controls = StarControls {
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    // `failed(str)` of `prepare_for_new_step` returns `terminate` with
    // `result_reason = nonzero_ierr` (`star/private/evolve.f90:1946-1956`).
    let e = crate::evolve::support::prepare_for_new_step_failed(
        &mut model,
        "set_vars_if_needed ierr",
        StarError::MicrophysicsError(String::from("eos")),
    );
    assert!(
        matches!(&e, StarError::Terminated { reason, .. } if reason.is_empty()),
        "{e:?}"
    );
    assert_eq!(model.aux.step_hist.result_reason, ResultReason::NonzeroIerr);
}

fn load_prepared_4msun_zams() -> StarModel {
    let mut zams = load_zams_model(
        StarControls {
            initial_mass: 4.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 4 Msun ZAMS");
    set_hydro_vars(&mut zams, false, false).expect("set_hydro_vars");
    crate::io::report::set_phot_info(&mut zams);
    crate::evolve::support::set_start_of_step_info(
        &mut zams,
        crate::evolve::support::StartOfStepCall::BeforeDoMesh,
    )
    .expect("set_start_of_step_info");
    zams
}

#[test]
fn set_mdot_all_eight_schemes_on_zams_match_eval_scheme_rate_with_zbase() {
    use crate::winds::winds::eval_scheme_rate;
    use spyres_const::{CLIGHT, CRAD, PI};

    let zams = load_prepared_4msun_zams();
    let l1 = zams.lum[0];
    let m1 = zams.mstar;
    let t1 = zams.teff;
    let r1 = (l1 / (PI * CRAD * CLIGHT * (t1 * t1 * t1 * t1))).sqrt();
    let x_s = zams.xh_mass[0];
    let y_s = zams.yhe_mass[0];
    let z_s = zams.kap_config.zbase;
    assert_eq!(z_s, 0.02);

    for (name, ws) in [
        ("Reimers", WindScheme::Reimers),
        ("Blocker", WindScheme::Blocker),
        ("Vink", WindScheme::Vink),
        ("Nieuwenhuijzen", WindScheme::Nieuwenhuijzen),
        ("de Jager", WindScheme::DeJager),
        ("van Loon", WindScheme::VanLoon),
        ("Dutch", WindScheme::Dutch),
        ("Bjorklund", WindScheme::Bjorklund),
    ] {
        let mut model = zams.clone();
        model
            .override_controls_with("test", "test setup", |c| {
                c.cool_wind_rgb_scheme = String::from(name);
                c.cool_wind_agb_scheme = String::from(name);
                c.mix_wind.hot_wind_scheme = String::from(name);
                c.mix_wind.dutch_wind_lowt_scheme = String::from("de Jager");
                c.reimers_scaling_factor = if ws == WindScheme::Reimers {
                    1.0
                } else {
                    0.0
                };
                c.blocker_scaling_factor = if ws == WindScheme::Blocker {
                    1.0
                } else {
                    0.0
                };
                c.vink_scaling_factor = if ws == WindScheme::Vink {
                    1.0
                } else {
                    0.0
                };
                c.dutch_scaling_factor = if ws == WindScheme::Dutch {
                    1.0
                } else {
                    0.0
                };
                c.mix_wind.nieuwenhuijzen_scaling_factor =
                    if ws == WindScheme::Nieuwenhuijzen {
                        1.0
                    } else {
                        0.0
                    };
                c.mix_wind.de_jager_scaling_factor =
                    if ws == WindScheme::DeJager { 1.0 } else { 0.0 };
                c.mix_wind.van_loon_scaling_factor =
                    if ws == WindScheme::VanLoon { 1.0 } else { 0.0 };
                c.mix_wind.bjorklund_scaling_factor =
                    if ws == WindScheme::Bjorklund {
                        1.0
                    } else {
                        0.0
                    };
                c.mass_change = 0.0;
                c.super_eddington_scaling_factor = 0.0;
                c.mix_wind.rlo_scaling_factor = 0.0;
                c.mix_wind.rlo_wind_base_mdot = 0.0;
                c.mix_wind.mass_change_full_on_dt = 0.0;
                c.mix_wind.mass_change_full_off_dt = 0.0;
                c.mix_wind.no_wind_if_no_rotation = false;
                c.mix_wind.min_wind = 0.0;
                c.mix_wind.max_wind = 0.0;
                c.mix_wind.wind_h_envelope_limit = 0.0;
                c.mix_wind.wind_h_he_envelope_limit = 0.0;
                c.mix_wind.wind_he_layer_limit = 0.0;
                c.mix_wind.max_t_center_for_any_mass_loss = 1.0e99;
                c.mix_wind.max_t_center_for_full_mass_loss = 1.0e99;
                c.mix_wind.mdot_omega_power = 0.0;
            })
            .unwrap();

        let mdot_rust =
            set_mdot(&mut model, &mut crate::inlist::runner::DefaultStarExtras)
                .expect("set_mdot");
        let w_rust = -mdot_rust * SECYER / M_SUN;
        let w_ref = eval_scheme_rate(
            ws,
            DutchLowTScheme::DeJager,
            l1,
            m1,
            r1,
            t1,
            x_s,
            y_s,
            z_s,
            model.cgrav[0],
            1.0,
        );
        let rel = (w_rust - w_ref).abs() / w_ref.abs().max(1.0e-30);
        assert!(
            rel <= 1.0e-11,
            "wind scheme {name}: rust={w_rust}, ref={w_ref}, rel={rel}"
        );
    }
}

#[test]
fn do_solve_omega_mix_on_zams_conserves_j_tot_and_matches_spherical_i_rot() {
    let mut rot = load_prepared_4msun_zams();
    let nz = rot.nz;
    rot.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    let omega_init: Vec<f64> = (0..nz)
        .map(|k| {
            let kf = f64::from(u32::try_from(k).unwrap_or(0));
            let denom = f64::from(u32::try_from(nz.saturating_sub(1).max(1)).unwrap_or(1));
            1.0e-5 + 4.0e-5 * kf / denom
        })
        .collect();
    rot.omega.copy_from_slice(&omega_init);
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut rot);
    crate::hydro::rotation::set_rotation_info(&mut rot, false);
    rot.aux.am_nu_omega.resize(nz, 0.0);
    rot.aux.am_nu_omega[..nz].fill(1.0e12);
    rot.aux.am_nu_j.resize(nz, 0.0);
    rot.aux.am_nu_j[..nz].fill(0.0);
    assert_eq!(
        crate::rotation::omega_mix::do_solve_omega_mix(&mut rot, 1.0e7)
            .expect("do_solve_omega_mix"),
        crate::rotation::omega_mix::OmegaMixOutcome::KeepGoing,
    );
    let mut j_tot_before = 0.0;
    let mut j_tot_after = 0.0;
    for k in 0..nz {
        let i_rot_upstream = rot.j_rot[k] / rot.omega[k];
        let i_sph = (2.0 / 3.0) * rot.r[k] * rot.r[k];
        assert!(
            (i_rot_upstream - i_sph).abs() <= 1.0e-2 * i_sph,
            "zone {k}: i_rot_upstream={i_rot_upstream}, i_sph={i_sph}"
        );
        j_tot_before += rot.dm_bar[k] * i_rot_upstream * omega_init[k];
        j_tot_after += rot.dm_bar[k] * rot.j_rot[k];
    }
    assert!(
        (j_tot_after - j_tot_before).abs() <= 1.0e-12 * j_tot_before.abs(),
        "J_tot conservation failed: before={j_tot_before}, after={j_tot_after}"
    );
}
