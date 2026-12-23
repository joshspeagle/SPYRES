// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream Fortran MESA (release `26.4.1`, commit
//! `c8c202662922a22b3efefa824473ad615c623afd`) parity tests for
//! nonlinear `RSP` `HYD` time integration (`star/private/rsp_step.f90` &
//! `star/private/rsp.f90`), multi-cycle period/amplitude detection, `GYRE`
//! pulse export + `other_rsp_linear_analysis` velocity kick (`rsp_gyre`),
//! lossless `.mod` save/load continuation, and bit-identical `.photo`
//! restart parity (`#5`, `#141`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_eos::EosConfig;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_star::inlist::runner::StarExtras;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::{
    do_brunt_b, do_brunt_n2, do_rsp_build_model, export_gyre, read_mod_str,
    rsp_setup_model, star_evolve_step, star_evolve_step_with_extras,
    verify_photo_restart_parity, write_mod_string, ExtrasDirective,
    StarControls, StarError, StarJobControls, StarModel,
};

fn golden_rsp_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("tests")
        .join("fixtures")
        .join("golden")
        .join("rsp")
}

fn a09_kap_config(zbase: f64) -> KapConfig {
    KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase,
        ..Default::default()
    }
}

fn base_rsp_job() -> StarJobControls {
    StarJobControls {
        create_rsp_model: true,
        initial_zfracs: 6,
        set_initial_age: true,
        initial_age: 0.0,
        set_initial_model_number: true,
        initial_model_number: 0,
        set_initial_cumulative_energy_error: true,
        new_cumulative_energy_error: 0.0,
        ..Default::default()
    }
}

struct GoldenStep1Case {
    fname: &'static str,
    configure: fn(&mut StarControls),
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_rsp_hyd_step1_matches_all_7_mesa_26_4_1_reference_models() {
    let gdir = golden_rsp_dir();
    let cases = [
        GoldenStep1Case {
            fname: "rsp_cepheid_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 4.165;
                c.rsp_teff = 6050.0;
                c.rsp_l = 1438.8;
                c.rsp_x = 0.73;
                c.rsp_z = 0.007;
            },
        },
        GoldenStep1Case {
            fname: "rsp_cepheid_6M_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 6.0;
                c.rsp_teff = 4892.0;
                c.rsp_l = 4660.0;
                c.rsp_x = 0.73;
                c.rsp_z = 0.003;
            },
        },
        GoldenStep1Case {
            fname: "rsp_RR_Lyrae_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 0.65;
                c.rsp_teff = 6500.0;
                c.rsp_l = 60.0;
                c.rsp_x = 0.75;
                c.rsp_z = 0.0004;
            },
        },
        GoldenStep1Case {
            fname: "rsp_BEP_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 0.26;
                c.rsp_teff = 6968.0;
                c.rsp_l = 33.0;
                c.rsp_x = 0.70;
                c.rsp_z = 0.01;
            },
        },
        GoldenStep1Case {
            fname: "rsp_BLAP_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 0.36;
                c.rsp_teff = 26_000.0;
                c.rsp_l = 320.0;
                c.rsp_x = 0.70;
                c.rsp_z = 0.05;
                c.rsp.t_anchor = 2.0e5;
                c.rsp.alfam = 0.15;
                c.rsp.alfat = 0.01;
                c.rsp.use_prad_for_psurf = true;
                c.rsp.kick_vsurf_km_per_sec = 0.5;
            },
        },
        GoldenStep1Case {
            fname: "rsp_Delta_Scuti_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 2.0;
                c.rsp_teff = 6900.0;
                c.rsp_l = 30.0;
                c.rsp_x = 0.70;
                c.rsp_z = 0.02;
                c.rsp.alfam = 0.25;
                c.rsp.alfa = 1.2;
                c.rsp.kick_vsurf_km_per_sec = 3.0;
                c.rsp.fraction_1st_overtone = 0.5;
            },
        },
        GoldenStep1Case {
            fname: "rsp_Type_II_Cepheid_step1_26_4_1.mod",
            configure: |c| {
                c.rsp_mass = 0.55;
                c.rsp_teff = 6410.0;
                c.rsp_l = 136.0;
                c.rsp_x = 0.76;
                c.rsp_z = 0.0001;
                c.rsp.do_check_omega = false;
                c.rsp.alfam = 0.05;
                c.rsp_target_steps_per_cycle = 1200;
                c.rsp.kick_vsurf_km_per_sec = 4.5;
                c.rsp.nz = 200;
                c.rsp.nz_outer = 60;
                c.rsp.t_anchor = 11.0e3;
            },
        },
    ];

    for case in &cases {
        let fname = case.fname;
        let raw = fs::read_to_string(gdir.join(fname))
            .unwrap_or_else(|e| panic!("read {fname}: {e}"));
        assert!(
            raw.contains("'r26.4.1'"),
            "{fname}: expected MESA version_number 'r26.4.1' in header"
        );
        let golden = read_mod_str(
            &raw,
            StarControls::default(),
            StarJobControls::default(),
        )
        .unwrap_or_else(|e| panic!("parse {fname}: {e}"));

        let mut ctrl = StarControls::default();
        (case.configure)(&mut ctrl);
        ctrl.zbase = ctrl.rsp_z;
        let kap = a09_kap_config(ctrl.rsp_z);
        let (mut model, _) = do_rsp_build_model(
            ctrl,
            base_rsp_job(),
            EosConfig::default(),
            kap,
            None,
        )
        .unwrap_or_else(|e| panic!("build {fname}: {e}"));

        let rep = star_evolve_step(&mut model, false, true, true)
            .unwrap_or_else(|e| panic!("step 1 {fname}: {e}"));
        assert!(rep.converged && rep.model_number == 1);

        let rel_age =
            (model.star_age - golden.star_age).abs() / golden.star_age;
        let rel_dt = (model.dt - golden.dt).abs() / golden.dt;
        let rel_teff = (model.teff - golden.teff).abs() / golden.teff;
        let rel_etot = (model.aux.total_energy - golden.aux.total_energy).abs()
            / golden.aux.total_energy.abs();
        let rel_run_e =
            (model.aux.cumulative_energy_error / model.aux.total_energy).abs();

        let mut err_rho = 0.0_f64;
        let mut err_temp = 0.0_f64;
        let mut err_rad = 0.0_f64;
        let mut max_rel_erad = 0.0_f64;
        let mut max_rel_fr = 0.0_f64;
        let mut max_rel_l = 0.0_f64;
        let mut max_rel_v = 0.0_f64;
        let v_scale = golden.v[0].abs().max(1.0);
        let l_scale = golden.l_center.abs().max(1.0);
        for k in 0..model.nz {
            err_rho = err_rho.max((model.lnd[k] - golden.lnd[k]).abs());
            err_temp = err_temp.max((model.ln_t[k] - golden.ln_t[k]).abs());
            err_rad = err_rad.max((model.ln_r[k] - golden.ln_r[k]).abs());
            max_rel_erad = max_rel_erad.max(
                (model.aux.rsp.erad_rsp[k] - golden.aux.rsp.erad_rsp[k]).abs()
                    / golden.aux.rsp.erad_rsp[k].abs().max(1.0),
            );
            max_rel_fr = max_rel_fr.max(
                (model.aux.rsp.fr_rsp[k] - golden.aux.rsp.fr_rsp[k]).abs()
                    / golden.aux.rsp.fr_rsp[k].abs().max(1.0),
            );
            max_rel_l =
                max_rel_l.max((model.lum[k] - golden.lum[k]).abs() / l_scale);
            max_rel_v =
                max_rel_v.max((model.v[k] - golden.v[k]).abs() / v_scale);
        }

        eprintln!(
            "{fname}: iters={} age={rel_age:.3e} dt={rel_dt:.3e} teff={rel_teff:.3e} etot={rel_etot:.3e} relE={rel_run_e:.3e} lnd={err_rho:.3e} lnt={err_temp:.3e} lnr={err_rad:.3e} erad={max_rel_erad:.3e} fr={max_rel_fr:.3e} L={max_rel_l:.3e} v={max_rel_v:.3e}",
            rep.iterations
        );

        assert!(rel_age < 1.0e-7, "{fname}: rel_age={rel_age:.3e}");
        assert!(rel_dt < 1.0e-7, "{fname}: rel_dt={rel_dt:.3e}");
        assert!(rel_teff < 1.0e-6, "{fname}: rel_teff={rel_teff:.3e}");
        assert!(rel_etot < 1.0e-7, "{fname}: rel_etot={rel_etot:.3e}");
        assert!(rel_run_e < 1.0e-10, "{fname}: rel_run_e={rel_run_e:.3e}");
        assert!(err_rho < 1.0e-7, "{fname}: err_rho={err_rho:.3e}");
        assert!(err_temp < 1.0e-7, "{fname}: err_temp={err_temp:.3e}");
        assert!(err_rad < 1.0e-8, "{fname}: err_rad={err_rad:.3e}");
        assert!(
            max_rel_erad < 1.0e-7,
            "{fname}: max_rel_erad={max_rel_erad:.3e}"
        );
        assert!(max_rel_fr < 1.0e-6, "{fname}: max_rel_fr={max_rel_fr:.3e}");
        assert!(max_rel_l < 1.0e-6, "{fname}: max_rel_l={max_rel_l:.3e}");
        assert!(max_rel_v < 1.0e-7, "{fname}: max_rel_v={max_rel_v:.3e}");
    }
}

#[test]
fn test_rsp_hyd_multicycle_period_save_load_and_photo_restart_parity() {
    let mut ctrl = StarControls {
        rsp_mass: 0.36,
        rsp_teff: 26_000.0,
        rsp_l: 320.0,
        rsp_x: 0.70,
        rsp_z: 0.05,
        zbase: 0.05,
        rsp_target_steps_per_cycle: 150,
        ..StarControls::default()
    };
    ctrl.rsp.t_anchor = 2.0e5;
    ctrl.rsp.alfam = 0.15;
    ctrl.rsp.alfat = 0.01;
    ctrl.rsp.use_prad_for_psurf = true;
    ctrl.rsp.kick_vsurf_km_per_sec = 5.0;
    ctrl.rsp.nz = 80;
    ctrl.rsp.nz_outer = 24;

    let kap = a09_kap_config(ctrl.rsp_z);
    let (mut model, lina_opt) = do_rsp_build_model(
        ctrl.clone(),
        base_rsp_job(),
        EosConfig::default(),
        kap.clone(),
        None,
    )
    .expect("build BLAP");
    let f0_sec = lina_opt.expect("LINA").periods_sec[0];

    for _ in 0..650 {
        star_evolve_step(&mut model, false, true, true).expect("HYD step");
        if model.aux.rsp.num_periods >= 1 {
            break;
        }
    }
    assert!(
        model.aux.rsp.num_periods >= 1,
        "expected >= 1 nonlinear cycle, got {}",
        model.aux.rsp.num_periods
    );
    let rel_p = (model.aux.rsp.period - f0_sec).abs() / f0_sec;
    assert!(rel_p < 0.05, "nonlinear vs LINA period rel_p={rel_p:.4e}");
    assert!(model.aux.rsp.delta_r > 0.0);
    assert!(model.aux.rsp.delta_mag > 0.0);
    let rel_e =
        (model.aux.cumulative_energy_error / model.aux.total_energy).abs();
    assert!(rel_e < 1.0e-4, "rel_e={rel_e:.3e}");

    let (c1, c2) =
        verify_photo_restart_parity(&model, 3, &spyres_star::DefaultStarExtras)
            .expect("photo restart parity");
    assert_eq!(c1, c2);

    let mod_txt = write_mod_string(&model).expect("write .mod");
    let mut loaded_ctrl = ctrl;
    loaded_ctrl.rsp.initial_dt_factor = 1.0;
    let mut loaded =
        read_mod_str(&mod_txt, loaded_ctrl, StarJobControls::default())
            .expect("read .mod");
    loaded.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
    loaded.restore_controls_snapshot("stage_1", "test_setup", None, None, None, Some(kap));
    rsp_setup_model(&mut loaded, false, false).expect("rsp_setup_model loaded");
    let rep_loaded = star_evolve_step(&mut loaded, false, true, true)
        .expect("step after .mod load");
    assert!(rep_loaded.converged);
}

struct TestGyreRspExtras;

impl StarExtras for TestGyreRspExtras {
    fn other_rsp_linear_analysis(
        &mut self,
        model: &mut StarModel,
        chem: &RspChemCache,
        log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        let nzn = model.nz;
        if model.aux.mixing.gradt_sub_grada.len() != nzn {
            model.aux.mixing.resize(nzn);
        }
        for k0 in 0..nzn {
            model.aux.mixing.gradt_sub_grada[k0] = model.aux.rsp.y_face_rsp[k0];
            if k0 > 0 {
                model.gradt[k0] = model.aux.rsp.y_face_rsp[k0]
                    + f64::midpoint(model.grada[k0 - 1], model.grada[k0]);
            }
            model.abar[k0] = chem.abar;
            model.zbar[k0] = chem.zbar;
            for j in 0..model.species.min(chem.xa.len()) {
                model.xa[k0 * model.species + j] = chem.xa[j];
            }
        }
        if nzn >= 2 {
            model.gradt[0] = model.gradt[1];
        }
        model.override_controls_with("test:rsp_hyd_step", "test setup", |__cfg| {
            __cfg.calculate_brunt_n2 = true;
        }).unwrap();
        do_brunt_b(model)?;
        do_brunt_n2(model)?;

        // `star/test_suite/rsp_gyre/src/run_star_extras.f90:112-116`.
        let gyre_txt = gyre_text(model)?;
        assert!(gyre_txt.contains("101") || gyre_txt.contains("120"));
        if let Some(dir) = log_dir {
            fs::write(dir.join("gyre.data"), &gyre_txt).map_err(|e| {
                StarError::IoError(format!(
                    "failed writing {}: {e}",
                    dir.join("gyre.data").display()
                ))
            })?;
        }
        // Apply a homologous fundamental-mode radial kick and LINA period
        // (real GYRE eigenmodes run via `spyres-gyre::GyreMesa`).
        let period_sec = 3.978_609 * 86_400.0;
        model.aux.rsp.lina_periods[0] = period_sec;
        model.aux.rsp.period = period_sec;
        let velkm = model
            .controls
            .x_ctrl
            .get(5)
            .copied()
            .filter(|&v| v != 0.0)
            .unwrap_or(model.controls.rsp.kick_vsurf_km_per_sec);
        let r_surf = model.r[0].max(1.0e-30);
        if velkm != 0.0 {
            let v_surf_cgs = 1.0e5 * velkm;
            for k0 in 0..nzn {
                model.v[k0] = v_surf_cgs * (model.r[k0] / r_surf);
            }
        }
        model.v_center = 0.0;
        model.aux.rsp.have_set_velocities = true;
        Ok(true)
    }
}

#[test]
fn test_rsp_gyre_export_and_other_linear_kick_hyd_steps_conserve_energy() {
    let mut ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        ..StarControls::default()
    };
    ctrl.rsp.use_other_rsp_linear_analysis = true;
    ctrl.x_ctrl[5] = 0.1;

    let kap = a09_kap_config(ctrl.rsp_z);
    let (mut model, lina_opt) = do_rsp_build_model(
        ctrl,
        base_rsp_job(),
        EosConfig::default(),
        kap,
        None,
    )
    .expect("build rsp_gyre");
    assert!(lina_opt.is_none());
    assert!(!model.aux.rsp.have_set_velocities);

    let mut extras = TestGyreRspExtras;
    for _ in 0..3 {
        let rep = star_evolve_step_with_extras(
            &mut model,
            false,
            true,
            true,
            &mut extras,
        )
        .expect("rsp_gyre step");
        assert!(rep.converged);
    }
    assert!(model.aux.rsp.have_set_velocities);
    assert!(model.v[0].abs() > 1.0e3, "v[0]={}", model.v[0]);
    let rel_e =
        (model.aux.cumulative_energy_error / model.aux.total_energy).abs();
    assert!(rel_e < 1.0e-6, "rsp_gyre rel_e={rel_e:.3e}");
}

/// `star_get_pulse_data(s%id, 'GYRE', .FALSE., .FALSE., .FALSE., ...)` as
/// text (`star/test_suite/rsp_gyre/src/run_star_extras.f90:112-120`).
fn gyre_text(model: &StarModel) -> Result<String, StarError> {
    export_gyre(model, false, false, false)
        .map_err(|e| StarError::InvalidInput(e.to_string()))
}

struct RecordingRspFirstModelExtras {
    check_model_saw_first: Vec<bool>,
}

impl StarExtras for RecordingRspFirstModelExtras {
    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.check_model_saw_first.push(m.doing_first_model_of_run);
        ExtrasDirective::KeepGoing
    }
}

#[test]
fn test_rsp_step1_keeps_doing_first_model_of_run_for_extras_check_model() {
    // Upstream `evolve.f90:2366` clears `doing_first_model_of_run` in
    // `finish_step` after `extras_check_model`, so step 1 `check_model` sees
    // `doing_first_model_of_run = true` (`#974`, `#1013`, `do_one_utils.f90:1527`).
    let ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        ..StarControls::default()
    };
    let kap = a09_kap_config(ctrl.rsp_z);
    let (mut model, _) = do_rsp_build_model(
        ctrl,
        base_rsp_job(),
        EosConfig::default(),
        kap,
        None,
    )
    .expect("build rsp model");
    model.doing_first_model_of_run = true;

    let mut extras = RecordingRspFirstModelExtras {
        check_model_saw_first: Vec::new(),
    };
    let rep1 = star_evolve_step_with_extras(
        &mut model,
        false,
        true,
        true,
        &mut extras,
    )
    .expect("rsp step 1");
    assert!(rep1.converged);
    assert_eq!(extras.check_model_saw_first, vec![true]);
    assert!(!model.doing_first_model_of_run);

    let rep2 = star_evolve_step_with_extras(
        &mut model,
        false,
        true,
        true,
        &mut extras,
    )
    .expect("rsp step 2");
    assert!(rep2.converged);
    assert_eq!(extras.check_model_saw_first, vec![true, false]);
    assert!(!model.doing_first_model_of_run);
}

#[test]
fn test_gather_pulse_statistics_updates_grekm_and_grekm_avg_abs() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.grekm_avg_abs_frac_new = 0.1;
    ctrl.rsp.min_max_r_for_periods = 0.0;
    ctrl.rsp.min_deltar_for_periods = 0.0;
    ctrl.rsp.min_period_div_periodlin = 0.0;
    let mut model = StarModel::new(
        1,
        vec![1],
        StarJobControls::default(),
        ctrl,
    );
    let dc = spyres_star::rsp::def::RspDerivedConsts::from_config(
        &model.controls.rsp,
        model.nz,
    );
    model.model_number = 5;
    model.r[0] = 2.0 * dc.sunr;
    model.v[0] = -1.0e5;
    model.csound[0] = 1.0e6;
    model.lum[0] = 100.0 * dc.sunl;
    model.aux.rsp.have_set_velocities = true;
    model.aux.rsp.first = 1;
    model.aux.rsp.ull = 1.0e5;
    model.aux.rsp.te_start = 100.0;
    model.aux.rsp.time_sec = 200.0;
    model.aux.rsp.tt1 = 0.0;
    model.aux.rsp.rmin = 1.0;
    model.aux.rsp.rmax = 2.0;
    model.aux.rsp.lmin = 50.0;
    model.aux.rsp.lmax = 100.0;
    model.aux.rsp.num_periods = 1;
    model.aux.rsp.ekmax = 3.0;
    model.aux.rsp.ekmaxl = 1.0;
    model.aux.rsp.ekmin = 0.5;
    model.aux.rsp.grekm_avg_abs = 0.2;

    spyres_star::rsp::stats::gather_pulse_statistics(&mut model, &dc)
        .expect("gather_pulse_statistics");
    let expected_grekm: f64 = (3.0 - 1.0) / (3.0 + 1.0) * 2.0;
    let expected_avg: f64 = 0.1 * expected_grekm.abs() + 0.9 * 0.2;
    assert_eq!(model.aux.rsp.num_periods, 2);
    assert_eq!(model.aux.rsp.grekm.to_bits(), expected_grekm.to_bits());
    assert_eq!(model.aux.rsp.grekm_avg_abs.to_bits(), expected_avg.to_bits());
}

#[test]
fn test_rsp_do1_step_computes_min_rad_diff_time() {
    use spyres_const::CLIGHT;

    let mut ctrl = StarControls {
        rsp_mass: 2.0,
        rsp_teff: 6900.0,
        rsp_l: 30.0,
        rsp_x: 0.70,
        rsp_z: 0.02,
        zbase: 0.02,
        ..Default::default()
    };
    ctrl.rsp.alfam = 0.25;
    ctrl.rsp.alfa = 1.2;
    ctrl.rsp.kick_vsurf_km_per_sec = 3.0;
    ctrl.rsp.fraction_1st_overtone = 0.5;
    ctrl.rsp.max_dt_times_min_rad_diff_time = 1.0;

    let (mut model, _) = do_rsp_build_model(
        ctrl,
        base_rsp_job(),
        EosConfig::default(),
        a09_kap_config(0.02),
        None,
    )
    .expect("build delta scuti");
    let rep = star_evolve_step(&mut model, false, true, true)
        .expect("step 1 with rad diff time");
    assert!(rep.converged);

    let nz = model.nz;
    let mut expected_min_dt = 1.0e99_f64;
    let mut expected_k_min_dt = -1_i64;
    for k0 in 0..nz {
        let mfp = model.v[k0] / model.opacity[k0];
        let diff = CLIGHT * mfp / 3.0;
        let dr = if k0 + 1 < nz {
            model.r[k0] - model.r[k0 + 1]
        } else {
            model.r[k0] - model.r_center
        };
        let dt_cell = dr * dr / diff * (1.0 + model.pgas[k0] / model.prad[k0]);
        if dt_cell < expected_min_dt {
            expected_min_dt = dt_cell;
            expected_k_min_dt = i64::try_from(k0 + 1).expect("k fits i64");
        }
    }
    let nz_i64 = i64::try_from(nz).expect("nz fits i64");
    let expected_i =
        i32::try_from(nz_i64 - expected_k_min_dt + 1).expect("i fits i32");
    // `copy_results` (`rsp/grid.rs:525-526`) round-trips `model.r[k]` through
    // `exp(log(r[k]))` after `do1_step` computes `min_rad_diff_time`, shifting
    // thin-shell `dr` by ~1 ULP in `r` (~1.3e-10 relative in `dr^2`).
    let rel_diff = (model.aux.rsp.min_rad_diff_time - expected_min_dt).abs()
        / expected_min_dt.abs();
    assert!(
        rel_diff <= 1.0e-9,
        "min_rad_diff_time got={} expected={expected_min_dt} rel_diff={rel_diff:.3e}",
        model.aux.rsp.min_rad_diff_time
    );
    assert_eq!(model.aux.rsp.i_min_rad_diff_time, expected_i);
    assert!((1..=i32::try_from(nz).expect("nz fits i32")).contains(&expected_i));
}

#[test]
fn test_rsp_hyd_retry_restores_start_vars_and_halves_dt() {
    use spyres_star::rsp::def::RspDerivedConsts;
    use spyres_star::rsp::eqns::RspHydBand;
    use spyres_star::rsp::hyd::hyd;
    use spyres_star::rsp::hyd_work::RspHydWork;

    let mut ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        max_number_retries: 0,
        ..Default::default()
    };
    ctrl.rsp.max_iters_per_try = 2;
    ctrl.rsp.max_retries_per_step = 2;
    ctrl.rsp.tol_max_corr = 1.0e-30;

    let (mut model, _) = do_rsp_build_model(
        ctrl,
        base_rsp_job(),
        EosConfig::default(),
        a09_kap_config(0.007),
        None,
    )
    .expect("build cepheid");
    let dt0 = model.dt;
    let r_center0 = model.r_center;
    let t0 = model.t.clone();
    let r0 = model.r.clone();
    let v0 = model.v.clone();
    let pgas0 = model.pgas.clone();
    let chem = model.aux.rsp.chem.clone().expect("chem");
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, model.nz);
    let mut wk = RspHydWork::from_model(&model);
    let mut band = RspHydBand::new(model.nz);

    let err = hyd(&mut model, &chem, &dc, &mut wk, &mut band)
        .expect_err("tight tol forces retry");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m.contains("num_retries > max_number_retries")),
        "{err:?}"
    );
    assert_eq!(model.dt.to_bits(), (dt0 / 2.0).to_bits());
    assert_eq!(model.r_center.to_bits(), r_center0.to_bits());
    for k in 0..model.nz {
        assert_eq!(model.t[k].to_bits(), t0[k].to_bits());
        assert_eq!(model.r[k].to_bits(), r0[k].to_bits());
        assert_eq!(model.v[k].to_bits(), v0[k].to_bits());
        assert_eq!(model.pgas[k].to_bits(), pgas0[k].to_bits());
        assert_eq!(model.lum[k].to_bits(), model.lum_start[k].to_bits());
    }
}

#[test]
fn rsp_one_step_other_linear_unset_calls_null_hook() {
    let mut ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        ..StarControls::default()
    };
    ctrl.rsp.use_other_rsp_linear_analysis = true;
    let kap = a09_kap_config(ctrl.rsp_z);
    let (mut model, _) = do_rsp_build_model(
        ctrl,
        base_rsp_job(),
        EosConfig::default(),
        kap,
        None,
    )
    .expect("build rsp model");
    let mut extras = spyres_star::inlist::runner::DefaultStarExtras;
    let err = spyres_star::rsp::driver::rsp_one_step_with_extras(
        &mut model,
        None,
        &mut extras,
    )
    .expect_err("unset other_rsp_linear_analysis calls null hook");
    assert!(
        err.to_string()
            .contains("no implementation for other_rsp_linear_analysis"),
        "{err}"
    );
}
