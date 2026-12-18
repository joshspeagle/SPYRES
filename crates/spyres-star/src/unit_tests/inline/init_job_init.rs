// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/job_init.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};

fn shell(controls: StarControls) -> StarModel {
    StarModel::new(0, Vec::new(), StarJobControls::default(), controls)
}

#[test]
fn cgrav_alpha_mlt_and_screening_flags_without_hooks_are_accepted() {
    let mut s = shell(StarControls {
        use_other_cgrav: true,
        use_other_alpha_mlt: true,
        use_other_screening: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut s, false)
        .expect("upstream's behaviour without a case hook is reproduced");
    assert!(s.controls.use_other_cgrav);
    assert!(s.controls.use_other_alpha_mlt);
    assert!(s.controls.use_other_screening);
}

#[test]
fn use_other_kap_without_hook_strict_error_cites_null_other_kap_get() {
    let mut s = shell(StarControls {
        use_other_kap: true,
        ..StarControls::default()
    });
    let err = reject_hook_flags_without_handler(&mut s, false)
        .expect_err("null_other_kap_get sets ierr = -1");
    let msg = err.to_string();
    assert!(msg.contains("null_other_kap_get"), "{msg}");
    assert!(msg.contains("star/other/other_kap.f90:70-71"), "{msg}");
    // The harness reruns a `#147` rejection as a diagnostic run only
    // when it reads this text (`is_unsupported_controls_rejection`).
    assert!(msg.contains("unsupported control(s) (1)"), "{msg}");
    assert!(s.controls.use_other_kap);
}

#[test]
fn use_other_kap_without_hook_is_cleared_in_a_diagnostic_run() {
    let mut s = shell(StarControls {
        use_other_kap: true,
        use_other_screening: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut s, true)
        .expect("diagnostic run continues");
    assert!(!s.controls.use_other_kap);
    assert!(s.controls.use_other_screening);
}

fn dispatch_bundle(case_dir: std::path::PathBuf) -> InlistBundle {
    InlistBundle {
        case_dir,
        entry_inlist: String::new(),
        job: StarJobControls::default(),
        controls: StarControls::default(),
        eos_config: spyres_eos::EosConfig::default(),
        kap_config: spyres_kap::KapConfig::default(),
        validation_report: spyres_schema::ControlValidationReport::default(),
        sections: std::collections::HashMap::new(),
        allow_unsupported_controls: false,
    }
}

fn empty_case_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_load1_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp case dir");
    dir
}

#[test]
fn load_saved_model_with_pre_ms_or_initial_model_is_an_error() {
    // `star/job/run_star_support.f90:1635-1645`.
    let mut b = dispatch_bundle(empty_case_dir("saved"));
    b.job.load_saved_model = true;
    b.job.create_pre_ms_model = true;
    let msg = check_load1_star_dispatch(&b).unwrap_err().to_string();
    assert!(msg.contains("create_pre_main_sequence_model"), "{msg}");
    b.job.create_pre_ms_model = false;
    b.job.create_initial_model = true;
    let msg = check_load1_star_dispatch(&b).unwrap_err().to_string();
    assert!(msg.contains("create_initial_model"), "{msg}");
    // `load_saved_model` is taken ahead of `create_RSP_model` and
    // `create_RSP2_model` without an error (`:1629-1676`).
    b.job.create_initial_model = false;
    b.job.create_rsp_model = true;
    b.controls.rsp2.create_rsp2_model = true;
    check_load1_star_dispatch(&b).expect("load_saved_model route");
}

#[test]
fn pre_ms_with_initial_model_is_an_error() {
    // `star/job/run_star_support.f90:1655-1659`.
    let mut b = dispatch_bundle(empty_case_dir("prems"));
    b.job.create_pre_ms_model = true;
    b.job.create_initial_model = true;
    let msg = check_load1_star_dispatch(&b).unwrap_err().to_string();
    assert!(msg.contains("create_initial_model"), "{msg}");
}

#[test]
fn create_rsp2_model_without_create_rsp_model_is_an_error() {
    // `model_builder` stops with `need to add build_rsp2_model`
    // (`star/private/init.f90:1026-1029`).
    let mut b = dispatch_bundle(empty_case_dir("rsp2"));
    b.controls.rsp2.create_rsp2_model = true;
    let msg = check_load1_star_dispatch(&b).unwrap_err().to_string();
    assert!(msg.contains("build_rsp2_model"), "{msg}");
    // `create_RSP_model` comes first (`run_star_support.f90:1669-1676`).
    b.job.create_rsp_model = true;
    check_load1_star_dispatch(&b).expect("create_RSP_model route");
}

#[test]
fn restart_photo_in_case_dir_takes_the_restart_route() {
    // `doing_a_restart` finds `restart_photo` and `do_load1_star` reads it
    // with `load_restart_photo` before any other route
    // (`star/job/run_star_support.f90:433-442, 1620-1622`,
    // `star/private/init.f90:839-846`); a file that is not a photo fails
    // in `read_star_photo` (`star/private/photo_in.f90:57-58`).
    let dir = empty_case_dir("restart");
    let photo = dir.join("restart_photo");
    std::fs::write(&photo, b"x").expect("write photo");
    let b = dispatch_bundle(dir.clone());
    check_load1_star_dispatch(&b).expect("restart is not a dispatch error");
    let res = init_or_update_model_from_bundle_outcome(
        &b,
        None,
        &mut crate::inlist::runner::DefaultStarExtras,
    );
    std::fs::remove_file(&photo).expect("remove photo");
    let Err(e) = res else {
        panic!("a malformed restart_photo must fail");
    };
    assert!(e.to_string().contains("read_star_photo"), "{e}");
}

#[test]
fn restart_file_is_restart_photo_or_a_file_in_photo_directory() {
    // `star/job/run_star_support.f90:433-436`.
    use crate::init::restart::restart_file_name;
    assert_eq!(
        restart_file_name("restart_photo  ", "photos"),
        "restart_photo"
    );
    assert_eq!(restart_file_name("x084", "photos "), "photos/x084");
}

#[test]
fn new_star_starts_with_upstream_set_starting_star_data_values() {
    // `star/private/init.f90:372, 541, 708, 722, 734, 761`.
    let s = shell(StarControls::default());
    assert_eq!(s.dt.to_bits(), 0.0_f64.to_bits());
    assert_eq!(s.dt_next.to_bits(), 0.0_f64.to_bits());
    assert_eq!(s.dt_old.to_bits(), 0.0_f64.to_bits());
    assert_eq!(s.teff.to_bits(), (-1.0_f64).to_bits());
    assert_eq!(s.aux.step_hist.phase_of_evolution, 0);
    assert_eq!(s.aux.step_hist.save_profiles_model_priority, 0);
    assert!(!s.aux.okay_to_set_mlt_vc);
    assert_eq!(s.tau_base.to_bits(), (2.0_f64 / 3.0).to_bits());
}

#[test]
fn model_builder_tail_caps_dt_next_and_sets_energy_and_phase() {
    // `star/private/init.f90:1042-1075`: `finish_load_model`, the
    // `max_years_for_timestep` cap (`init.o:0x8f0`), `set_phase_of_evolution`
    // and the total-energy integrals.
    let cap_yrs = 10.0;
    let mut m = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            max_years_for_timestep: cap_yrs,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let dt_next_in = m.dt_next;
    m.aux.extra_heat.fill(1.0);
    model_builder_tail(
        &mut m,
        false,
        false,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("model_builder tail");
    assert_eq!(m.dt.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        m.dt_next.to_bits(),
        spyres_math::f_min_mesa(SECYER * cap_yrs, dt_next_in).to_bits()
    );
    assert!(m.aux.extra_heat.iter().all(|&x| x.to_bits() == 0));
    assert!(m.aux.okay_to_set_mlt_vc);
    assert!(m.teff > 0.0);
    assert!(m.aux.step_hist.phase_of_evolution != 0);
    let (_, (_, _, _, _, _, e_tot)) =
        crate::evolve::support::eval_delta_m_total_energy_integrals(
            &m, 0, m.nz, m.mstar, false,
        );
    assert_eq!(m.aux.total_energy.to_bits(), e_tot.to_bits());
}

/// A `weaklib_blend_hi_Z` other than the `rates_def` value stops: upstream
/// writes the integer through `1pd26.16`, a gfortran runtime error
/// (`star/job/run_star_support.f90:2038`, #1710). The `rates_def` defaults
/// leave the process-wide blend settings as they are.
#[test]
fn weaklib_blend_hi_z_change_is_the_gfortran_format_error() {
    let job = StarJobControls {
        weaklib_blend_hi_z: 30,
        ..StarJobControls::default()
    };
    let err = set_job_weaklib_blend(&job).expect_err("format 1 integer");
    assert!(err.to_string().contains("#1710"), "{err}");
    set_job_weaklib_blend(&StarJobControls::default())
        .expect("rates_def defaults");
    assert_eq!(
        spyres_rates::weaklib_blend(),
        spyres_rates::WeaklibBlendControls::default()
    );
}

#[test]
fn start_run1_star_respects_okay_to_restart_for_restart_photo() {
    use crate::controls::{AtmOption, AtmTTauOpacity, AtmTTauRelation};
    use crate::init::restart::RESTART_PHOTO_NAME;
    use crate::init::zams::load_zams_model;
    use crate::inlist::parser::InlistBundle;
    use crate::inlist::runner::DefaultStarExtras;
    use crate::io::photo_mesa_build::{
        mesa_star_photo_bytes, MesaPhotoContext,
    };
    use crate::io::report::set_phot_info;
    use crate::state::star_lib::star_write_model;

    let tmp_dir = std::env::temp_dir().join(format!(
        "spyres_start_run1_star_restart_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    let controls = StarControls {
        zbase: 0.02,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut seed =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut seed, false, true).expect("set_hydro_vars");
    set_phot_info(&mut seed);
    seed.model_number = 10;
    star_write_model(&seed, &tmp_dir.join("seed.mod")).expect("write seed.mod");

    let mut photo_model = seed;
    photo_model.model_number = 42;
    photo_model.star_age = 1234.5;
    photo_model.time_sec = 1234.5 * SECYER;
    photo_model.aux.step_hist.astero_using_revised_max_yr_dt = true;
    photo_model.aux.step_hist.astero_revised_max_yr_dt = 77.5;
    let photo_bytes = mesa_star_photo_bytes(
        &photo_model,
        &MesaPhotoContext::default(),
        RESTART_PHOTO_NAME,
    )
    .expect("encode mesa photo bytes");
    std::fs::write(tmp_dir.join(RESTART_PHOTO_NAME), photo_bytes)
        .expect("write restart_photo");

    std::fs::write(
        tmp_dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'seed.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file_in_case_dir(&tmp_dir, "inlist")
        .expect("parse inlist bundle");

    let mut extras = DefaultStarExtras;
    let m_restart =
        start_run1_star(&bundle, &mut extras, true, RESTART_PHOTO_NAME)
            .expect("okay_to_restart = true");
    assert!(m_restart.aux.restart_photo.is_some());
    assert_eq!(m_restart.model_number, 42);
    assert!((m_restart.star_age - 1234.5).abs() <= 1.0e-12);
    assert!(m_restart.aux.step_hist.astero_using_revised_max_yr_dt);
    assert!(
        (m_restart.aux.step_hist.astero_revised_max_yr_dt - 77.5).abs()
            <= 1.0e-12
    );

    let m_fresh =
        start_run1_star(&bundle, &mut extras, false, RESTART_PHOTO_NAME)
            .expect("okay_to_restart = false");
    assert!(m_fresh.aux.restart_photo.is_none());
    assert_eq!(m_fresh.model_number, 10);
    assert!(m_fresh.doing_first_model_of_run);
    assert!(!m_fresh.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(m_fresh.aux.step_hist.astero_revised_max_yr_dt, 0.0);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn check_fpe_checks_env_value_matches_gfortran_len1_semantics() {
    assert!(check_fpe_checks_env_value(Some("1")).is_err());
    for ok_val in [
        None,
        Some(""),
        Some("0"),
        Some("10"),
        Some("1 "),
        Some(" 1"),
    ] {
        check_fpe_checks_env_value(ok_val)
            .unwrap_or_else(|e| panic!("unexpected error for {ok_val:?}: {e}"));
    }
}

#[test]
fn reject_hook_flags_without_handler_respects_rotation_flag_and_am_mixing_noop()
{
    // Upstream `null_other_am_mixing` (`init.f90:604`) sets `ierr = 0`, so
    // `use_other_am_mixing` without a handler is accepted as a no-op.
    let mut am_only = shell(StarControls {
        rotation_flag: true,
        use_other_am_mixing: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut am_only, false)
        .expect("use_other_am_mixing without hook is upstream no-op");
    assert!(am_only.controls.use_other_am_mixing);

    // `null_other_eval_i_rot` and `null_other_eval_fp_ft` are only called when
    // `rotation_flag = .true.`, so `rotation_flag = .false.` leaves both valid.
    let mut non_rot = shell(StarControls {
        rotation_flag: false,
        use_other_eval_i_rot: true,
        use_other_eval_fp_ft: true,
        ..StarControls::default()
    });
    reject_hook_flags_without_handler(&mut non_rot, false).expect(
        "rotation hooks without handler are allowed when rotation_flag=false",
    );
    crate::hydro::rotation::require_rotation_hooks(&non_rot)
        .expect("require_rotation_hooks allows rotation_flag=false");
    assert!(non_rot.controls.use_other_eval_i_rot);
    assert!(non_rot.controls.use_other_eval_fp_ft);

    // When `rotation_flag = .true.` without installed hooks, both flags fail
    // loudly with `#1921` in strict mode and are cleared in diagnostic mode.
    let cases: [(&str, fn(&StarControls) -> bool); 2] = [
        ("use_other_eval_i_rot", |c| c.use_other_eval_i_rot),
        ("use_other_eval_fp_ft", |c| c.use_other_eval_fp_ft),
    ];
    for (flag, clear_check) in cases {
        let mut s = shell(StarControls {
            rotation_flag: true,
            ..StarControls::default()
        });
        match flag {
            "use_other_eval_i_rot" => s.controls.use_other_eval_i_rot = true,
            "use_other_eval_fp_ft" => s.controls.use_other_eval_fp_ft = true,
            _ => unreachable!(),
        }
        let err = reject_hook_flags_without_handler(&mut s, false)
            .expect_err("strict run must reject missing rotating handler");
        assert!(
            err.to_string().contains(flag) && err.to_string().contains("#1921"),
            "{err}"
        );
        assert!(clear_check(&s.controls));

        let req_err = crate::hydro::rotation::require_rotation_hooks(&s)
            .expect_err(
                "require_rotation_hooks must reject missing rotating handler",
            );
        assert!(
            req_err.to_string().contains(flag)
                && req_err.to_string().contains("#1921"),
            "{req_err}"
        );

        reject_hook_flags_without_handler(&mut s, true)
            .expect("diagnostic mode clears missing handler flag");
        assert!(!clear_check(&s.controls));
    }
}

#[test]
fn install_and_carry_extras_hooks_preserve_rotation_and_am_mixing_hooks() {
    use crate::inlist::runner::{install_star_aux_hooks, StarExtras};
    use crate::state::aux_hooks::{
        OtherEvalFpFtHandle, OtherEvalFpFtHook, OtherEvalFpFtOut,
        OtherEvalIRotHandle, OtherEvalIRotHook, StarModelHook,
        StarModelHookHandle,
    };
    use crate::state::star_ad::{StarAdExt, StarAdOrder1};

    struct NoopModelHook;
    impl StarModelHook for NoopModelHook {
        fn apply(&self, _model: &mut StarModel) -> Result<(), StarError> {
            Ok(())
        }
    }
    struct NoopEvalIRot;
    impl OtherEvalIRotHook for NoopEvalIRot {
        fn call(
            &self,
            _model: &StarModel,
            _k: usize,
            _r: f64,
            _w: f64,
        ) -> StarAdOrder1 {
            StarAdOrder1::ZERO
        }
    }
    struct NoopEvalFpFt;
    impl OtherEvalFpFtHook for NoopEvalFpFt {
        fn call(
            &self,
            _model: &StarModel,
            _k: usize,
            _xm: f64,
            _r: f64,
            _rho: f64,
            _aw: f64,
            _r_polar: f64,
            _r_equatorial: f64,
        ) -> Result<OtherEvalFpFtOut, StarError> {
            Ok(OtherEvalFpFtOut {
                fp: StarAdOrder1::ZERO,
                ft: StarAdOrder1::ZERO,
                r_polar: 0.0,
                r_equatorial: 0.0,
            })
        }
    }
    struct WiredExtras;
    impl StarExtras for WiredExtras {
        fn other_eval_i_rot_handle(&self) -> Option<OtherEvalIRotHandle> {
            Some(OtherEvalIRotHandle::new(NoopEvalIRot))
        }
        fn other_eval_fp_ft_handle(&self) -> Option<OtherEvalFpFtHandle> {
            Some(OtherEvalFpFtHandle::new(NoopEvalFpFt))
        }
        fn other_am_mixing_handle(&self) -> Option<StarModelHookHandle> {
            Some(StarModelHookHandle::new(NoopModelHook))
        }
    }

    let mut src = shell(StarControls {
        rotation_flag: true,
        use_other_eval_i_rot: true,
        use_other_eval_fp_ft: true,
        use_other_am_mixing: true,
        ..StarControls::default()
    });
    let extras = WiredExtras;
    install_star_aux_hooks(&extras, &mut src);
    reject_hook_flags_without_handler(&mut src, false)
        .expect("installed rotation/am_mixing handles satisfy validation");
    crate::hydro::rotation::require_rotation_hooks(&src)
        .expect("installed rotation handles satisfy require_rotation_hooks");

    let mut dst = shell(StarControls::default());
    carry_extras_hooks(&src.aux, &mut dst);
    assert!(dst.aux.other_eval_i_rot.is_some());
    assert!(dst.aux.other_eval_fp_ft.is_some());
    assert!(dst.aux.other_am_mixing.is_some());
}

fn standalone_zams_and_job_models(
    initial_mass: f64,
    initial_z: f64,
) -> (StarModel, StarModel) {
    let controls = StarControls {
        initial_mass,
        initial_z,
        zbase: initial_z,
        ..StarControls::default()
    };
    let mut zams = crate::init::zams::load_zams_model(
        controls.clone(),
        StarJobControls::default(),
    )
    .expect("load_zams_model");
    crate::init::load_model::finish_load_model_standalone(&mut zams)
        .expect("finish_load_model_standalone");

    let mut bundle = dispatch_bundle(empty_case_dir("zams_mlt_vc"));
    bundle.controls = controls;
    bundle.kap_config.zbase = initial_z;
    let job_model = init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("init_or_update_model_from_bundle");
    (zams, job_model)
}

#[test]
fn finish_load_model_standalone_zams_4msun_matches_job_path_mlt_vc() {
    let (zams, job_model) = standalone_zams_and_job_models(4.0, 0.02);
    let nz = zams.nz;
    assert_eq!(nz, job_model.nz);
    assert!(zams.mlt_vc[..nz].iter().any(|&v| v > 0.0));
    for k in 0..nz {
        assert_eq!(
            zams.mlt_vc[k].to_bits(),
            job_model.mlt_vc[k].to_bits(),
            "4 Msun ZAMS mlt_vc mismatch at zone {k}: standalone={} job={}",
            zams.mlt_vc[k],
            job_model.mlt_vc[k]
        );
    }
}

#[test]
fn finish_load_model_standalone_zams_1msun_matches_job_path_mlt_vc() {
    let (zams, job_model) = standalone_zams_and_job_models(1.0, 0.02);
    let nz = zams.nz;
    assert_eq!(nz, job_model.nz);
    assert!(zams.mlt_vc[..nz].iter().any(|&v| v > 0.0));
    for k in 0..nz {
        assert_eq!(
            zams.mlt_vc[k].to_bits(),
            job_model.mlt_vc[k].to_bits(),
            "1 Msun ZAMS mlt_vc mismatch at zone {k}: standalone={} job={}",
            zams.mlt_vc[k],
            job_model.mlt_vc[k]
        );
    }
}

#[test]
fn finish_load_model_standalone_zams_runs_set_vars_once() {
    let (zams, job_model) = standalone_zams_and_job_models(4.0, 0.02);
    assert_eq!(zams.run_counters.num_setvars, 1);
    assert_eq!(
        zams.run_counters.num_setvars,
        job_model.run_counters.num_setvars
    );
    assert!(zams.aux.okay_to_set_mlt_vc);
    assert!(!zams.aux.doing_finish_load_model);
    assert!(zams.teff > 0.0);
}

#[test]
fn finish_load_model_standalone_pre_ms_matches_job_path_mlt_vc() {
    let initial_z = 0.02;
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z,
        zbase: initial_z,
        ..StarControls::default()
    };
    let standalone_job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_t_c: 3.0e5,
        pre_ms_d_log10_p: 0.0,
        ..StarJobControls::default()
    };
    let mut pre_ms = crate::init::pre_ms::build_pre_ms_model(
        controls.clone(),
        standalone_job.clone(),
    )
    .expect("build_pre_ms_model");
    crate::init::load_model::finish_load_model_standalone(&mut pre_ms)
        .expect("finish_load_model_standalone");

    let mut bundle = dispatch_bundle(empty_case_dir("pre_ms_mlt_vc"));
    bundle.controls = controls;
    bundle.kap_config.zbase = initial_z;
    bundle.job = StarJobControls {
        pre_ms_relax_num_steps: 0,
        pre_ms_relax_to_start_radiative_core: false,
        ..standalone_job
    };
    let job_model = init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("init_or_update_model_from_bundle pre_ms");

    assert_eq!(pre_ms.run_counters.num_setvars, 1);
    assert_eq!(
        pre_ms.run_counters.num_setvars,
        job_model.run_counters.num_setvars
    );
    assert!(pre_ms.aux.okay_to_set_mlt_vc);
    let nz = pre_ms.nz;
    assert_eq!(nz, job_model.nz);
    assert!(pre_ms.mlt_vc[..nz].iter().any(|&v| v > 0.0));
    for k in 0..nz {
        assert_eq!(
            pre_ms.mlt_vc[k].to_bits(),
            job_model.mlt_vc[k].to_bits(),
            "1 Msun pre-MS mlt_vc mismatch at zone {k}: standalone={} job={}",
            pre_ms.mlt_vc[k],
            job_model.mlt_vc[k]
        );
    }
}
