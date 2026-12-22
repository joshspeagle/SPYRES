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
        resolution_factor: None,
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
            "use_other_eval_i_rot" => s
                .override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.use_other_eval_i_rot = true;
                })
                .unwrap(),
            "use_other_eval_fp_ft" => s
                .override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.use_other_eval_fp_ft = true;
                })
                .unwrap(),
            _ => unreachable!(),
        };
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

struct TestTempDir(std::path::PathBuf);

impl TestTempDir {
    fn new(tag: &str) -> Self {
        let dir = empty_case_dir(tag);
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const BASIC_NET_SPECIES: usize = 8;

#[derive(Debug, Clone, PartialEq)]
struct RateFactorCallRecord {
    species: usize,
    chem_id_empty: bool,
    iso_names_empty: bool,
    nz: usize,
    mstar: f64,
    xmstar: f64,
    m_center: f64,
    job_net_name: String,
    num_isos: usize,
    num_reactions: usize,
    xtra_0: f64,
    ixtra_0: i32,
    lxtra_0: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct InitialModelHookSaw {
    species: usize,
    chem_id_empty: bool,
    iso_names_empty: bool,
    mstar: f64,
    xmstar: f64,
    m_center: f64,
    factors: Option<Vec<f64>>,
}

#[derive(Default)]
struct RateFactorRouteProbe {
    records: Vec<RateFactorCallRecord>,
    factor_scale: f64,
    set_x_ctrl_0: Option<f64>,
    set_alpha: Option<f64>,
    set_pgstar_flag: Option<bool>,
    initial_model_hook_saw: Option<InitialModelHookSaw>,
    rsp_hook_saw: Option<usize>,
}

impl RateFactorRouteProbe {
    fn new(factor_scale: f64) -> Self {
        Self {
            factor_scale,
            ..Self::default()
        }
    }
}

impl crate::inlist::runner::StarExtras for RateFactorRouteProbe {
    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_net::NetGeneralInfo,
    ) -> Result<(), StarError> {
        self.records.push(RateFactorCallRecord {
            species: model.species,
            chem_id_empty: model.chem_id.is_empty(),
            iso_names_empty: model.iso_names.is_empty(),
            nz: model.nz,
            mstar: model.mstar,
            xmstar: model.xmstar,
            m_center: model.m_center,
            job_net_name: model.job.net_name.trim_end().to_string(),
            num_isos: net_info.num_isos,
            num_reactions: net_info.num_reactions,
            xtra_0: model.aux.step_hist.xtra[0],
            ixtra_0: model.aux.step_hist.ixtra[0],
            lxtra_0: model.aux.step_hist.lxtra[0],
        });
        model.aux.rate_factors = Some((
            model.net_definition,
            vec![self.factor_scale; net_info.num_reactions],
        ));
        if let Some(x0) = self.set_x_ctrl_0 {
            if model.controls.x_ctrl.is_empty() {
                model.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.x_ctrl.push(x0);
                }).unwrap();
            } else {
                model.override_controls_with("test", "test setup", |ctl_mut| {
                    ctl_mut.x_ctrl[0] = x0;
                }).unwrap();
            }
        }
        if let Some(alpha) = self.set_alpha {
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.mixing_length_alpha = alpha;
            }).unwrap();
        }
        if let Some(pgstar) = self.set_pgstar_flag {
            model.override_job_with("test", "test setup", |ctl_mut| {
                ctl_mut.pgstar_flag = pgstar;
            }).unwrap();
        }
        Ok(())
    }

    fn other_build_initial_model(
        &mut self,
        model: &mut StarModel,
        _bundle: &InlistBundle,
    ) -> Result<bool, StarError> {
        self.initial_model_hook_saw = Some(InitialModelHookSaw {
            species: model.species,
            chem_id_empty: model.chem_id.is_empty(),
            iso_names_empty: model.iso_names.is_empty(),
            mstar: model.mstar,
            xmstar: model.xmstar,
            m_center: model.m_center,
            factors: model.aux.rate_factors.as_ref().map(|(_, f)| f.clone()),
        });
        let mut built = crate::init::zams::load_zams_model(
            model.controls.get().clone(),
            model.job.get().clone(),
        )?;
        built.net_definition = model.net_definition;
        built.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(*model.eos_config.get()), None);
        built.restore_controls_snapshot("stage_1", "test_setup", None, None, None, Some(model.kap_config.get().clone()));
        built.aux.rate_factors = model.aux.rate_factors.clone();
        built.aux.net_search_dir = model.aux.net_search_dir.clone();
        built.rates_run = model.rates_run.clone();
        built
            .override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.x_ctrl = model.controls.x_ctrl.clone();
                ctl_mut.mixing_length_alpha =
                    model.controls.mixing_length_alpha;
            })
            .unwrap();
        built.controls_namelist = model.controls_namelist.clone();
        *model = built;
        Ok(true)
    }

    fn other_rsp_build_model(
        &mut self,
        model: &mut StarModel,
        _bundle: &InlistBundle,
    ) -> Result<Option<crate::inlist::runner::RspBuildOutcome>, StarError> {
        self.rsp_hook_saw = Some(model.species);
        Ok(Some(crate::inlist::runner::RspBuildOutcome::Terminate(
            String::from("r9_rsp_probe"),
        )))
    }
}

fn runnable_bundle(case_dir: std::path::PathBuf) -> InlistBundle {
    let mut bundle = dispatch_bundle(case_dir);
    bundle.controls.zbase = 0.02;
    bundle.kap_config.zbase = 0.02;
    bundle
}

fn expected_net_dims(net_name: &str) -> (usize, usize) {
    let g = spyres_net::NetGeneralInfo::from_name(net_name)
        .expect("load expected net");
    (g.num_isos, g.num_reactions)
}

fn write_zams_saved_mod(dir: &std::path::Path, filename: &str) -> StarModel {
    let zams = crate::init::zams::load_zams_model(
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("builtin zams");
    let mod_text =
        crate::io::model_io::write_mod_string(&zams).expect("write mod");
    std::fs::write(dir.join(filename), mod_text).expect("write mod file");
    zams
}

fn saved_mod_bundle(
    dir: &std::path::Path,
    filename: &str,
    ref_model: &StarModel,
) -> InlistBundle {
    let mut bundle = runnable_bundle(dir.to_path_buf());
    bundle.controls.initial_mass = ref_model.controls.initial_mass;
    bundle.controls.initial_z = ref_model.controls.initial_z;
    bundle.job.load_saved_model = true;
    bundle.job.saved_model_name = String::from(filename);
    bundle
}

#[test]
fn model_builder_zams_call1_sees_zero_species_empty_chem_and_full_xmstar() {
    let dir = TestTempDir::new("r9_zams_c1");
    let bundle = runnable_bundle(dir.path().to_path_buf());
    let mut probe = RateFactorRouteProbe::new(2.75);
    init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("zams init");
    assert_eq!(probe.records.len(), 2);
    let r0 = &probe.records[0];
    assert_eq!(r0.species, 0);
    assert!(r0.chem_id_empty);
    assert!(r0.iso_names_empty);
    assert_eq!(r0.nz, 0);
    assert_eq!(r0.xmstar.to_bits(), r0.mstar.to_bits());
    assert_eq!(r0.m_center.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn model_builder_zams_call2_sees_basic_net_species_and_chem_names() {
    let dir = TestTempDir::new("r9_zams_c2");
    let bundle = runnable_bundle(dir.path().to_path_buf());
    let (exp_isos, exp_rxns) = expected_net_dims("basic.net");
    assert_eq!(exp_isos, BASIC_NET_SPECIES);
    let mut probe = RateFactorRouteProbe::new(2.75);
    init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("zams init");
    let r1 = &probe.records[1];
    assert_eq!(r1.species, BASIC_NET_SPECIES);
    assert_eq!(r1.num_isos, BASIC_NET_SPECIES);
    assert_eq!(r1.num_reactions, exp_rxns);
    assert!(!r1.chem_id_empty);
    assert!(!r1.iso_names_empty);
    assert_eq!(r1.nz, 0);
}

#[test]
fn model_builder_zams_persists_hook_rate_factors_controls_and_job_edits() {
    let dir = TestTempDir::new("r9_zams_persist");
    let bundle = runnable_bundle(dir.path().to_path_buf());
    let (_, exp_rxns) = expected_net_dims("basic.net");
    let mut probe = RateFactorRouteProbe::new(2.75);
    probe.set_x_ctrl_0 = Some(19.5);
    probe.set_alpha = Some(2.35);
    probe.set_pgstar_flag = Some(true);
    let model = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("zams init");
    let (def, factors) = model
        .aux
        .rate_factors
        .as_ref()
        .expect("rate_factors stored");
    assert_eq!(*def, model.net_definition);
    assert_eq!(factors, &vec![2.75; exp_rxns]);
    assert_eq!(model.controls.x_ctrl[0].to_bits(), 19.5_f64.to_bits());
    assert_eq!(
        model.controls.mixing_length_alpha.to_bits(),
        2.35_f64.to_bits()
    );
    assert!(model.job.pgstar_flag);
}

#[test]
fn model_builder_pre_ms_call1_sees_zero_species_and_zero_xmstar_and_call2_populated(
) {
    let dir = TestTempDir::new("r9_prems");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_pre_ms_model = true;
    bundle.job.pre_ms_relax_num_steps = 0;
    let mut probe = RateFactorRouteProbe::new(4.5);
    init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("pre_ms init");
    assert_eq!(probe.records.len(), 2);
    let r0 = &probe.records[0];
    assert_eq!(r0.species, 0);
    assert!(r0.chem_id_empty);
    assert_eq!(r0.nz, 0);
    assert_eq!(r0.xmstar.to_bits(), 0.0_f64.to_bits());
    assert_eq!(r0.m_center.to_bits(), r0.mstar.to_bits());
    let r1 = &probe.records[1];
    assert_eq!(r1.species, BASIC_NET_SPECIES);
    assert!(!r1.chem_id_empty);
}

#[test]
fn model_builder_pre_ms_missing_h1_net_fails_after_first_set_rate_factors_call()
{
    let dir = TestTempDir::new("r9_prems_noh1");
    std::fs::write(dir.path().join("no_h1.net"), "add_iso(he4)\n")
        .expect("write no_h1.net");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_pre_ms_model = true;
    bundle.job.change_net = true;
    bundle.job.new_net_name = String::from("no_h1.net");
    let mut probe = RateFactorRouteProbe::new(1.0);
    let err = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect_err("missing h1 must fail at net h1/he4 check");
    assert!(err.to_string().contains("both h1 and he4"), "{err}");
    assert_eq!(probe.records.len(), 1);
    assert_eq!(probe.records[0].species, 0);
    assert!(probe.records[0].chem_id_empty);
}

#[test]
fn model_builder_pre_ms_change_net_sets_job_net_name_before_call1() {
    let dir = TestTempDir::new("r9_prems_chgnet");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_pre_ms_model = true;
    bundle.job.change_initial_net = true;
    bundle.job.new_net_name = String::from("o18_and_ne22.net");
    bundle.job.pre_ms_relax_num_steps = 0;
    let mut probe = RateFactorRouteProbe::new(1.0);
    init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("pre_ms change_initial_net init");
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].job_net_name, "o18_and_ne22.net");
}

#[test]
fn model_builder_pre_ms_stock_hook_invalid_special_factor_fails_in_set_net_before_build(
) {
    let dir = TestTempDir::new("r9_prems_stock_badfac");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_pre_ms_model = true;
    bundle.job.num_special_rate_factors = 1;
    bundle.job.reaction_for_special_factor[0] =
        String::from("no_such_reaction_xyz");
    bundle.job.special_rate_factor[0] = 2.5;
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect_err("unknown reaction_for_special_factor must fail in set_net");
    let msg = err.to_string();
    assert!(
        msg.contains("reaction_for_special_factor not found"),
        "{msg}"
    );
}

#[test]
fn model_builder_create_initial_model_runs_set_net_with_zero_xmstar() {
    let dir = TestTempDir::new("r9_init_model");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.controls.initial_mass = 1.65e30 / spyres_const::MSUN;
    bundle.controls.initial_z = 1.0e-4;
    bundle.controls.zbase = 1.0e-4;
    bundle.controls.initial_y = 0.28;
    bundle.kap_config.zbase = 1.0e-4;
    bundle.job.create_initial_model = true;
    bundle.job.mass_in_gm_for_create_initial_model = 1.65e30;
    bundle.job.radius_in_cm_for_create_initial_model = 6.0e10;
    bundle.job.center_log_p_1st_try_for_create_initial_model = 10.9;
    bundle.job.entropy_1st_try_for_create_initial_model = 11.5;
    bundle.job.initial_model_eps = 0.05;
    bundle.job.initial_model_relax_num_steps = 0;
    let mut probe = RateFactorRouteProbe::new(3.5);
    let model = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("create_initial_model init");
    let (_, exp_rxns) = expected_net_dims("basic.net");
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].species, 0);
    assert_eq!(probe.records[0].xmstar.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        probe.records[0].m_center.to_bits(),
        probe.records[0].mstar.to_bits()
    );
    assert_eq!(probe.records[1].species, BASIC_NET_SPECIES);
    let (_, factors) = model.aux.rate_factors.as_ref().expect("rate_factors");
    assert_eq!(factors, &vec![3.5; exp_rxns]);
}

#[test]
fn model_builder_other_build_initial_model_sees_populated_net_and_zero_xmstar_after_set_net(
) {
    let dir = TestTempDir::new("r9_other_init");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_initial_model = true;
    bundle.job.use_other_build_initial_model = true;
    bundle.job.initial_model_relax_num_steps = 0;
    let (_, exp_rxns) = expected_net_dims("basic.net");
    let mut probe = RateFactorRouteProbe::new(3.125);
    probe.set_x_ctrl_0 = Some(7.5);
    let model = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("other_build_initial_model init");
    assert_eq!(probe.records.len(), 2);
    let saw = probe
        .initial_model_hook_saw
        .as_ref()
        .expect("other_build_initial_model called");
    assert_eq!(saw.species, BASIC_NET_SPECIES);
    assert!(!saw.chem_id_empty);
    assert!(!saw.iso_names_empty);
    assert_eq!(saw.xmstar.to_bits(), 0.0_f64.to_bits());
    assert_eq!(saw.m_center.to_bits(), saw.mstar.to_bits());
    assert_eq!(saw.factors.as_ref(), Some(&vec![3.125; exp_rxns]));
    assert_eq!(model.controls.x_ctrl[0].to_bits(), 7.5_f64.to_bits());
}

#[test]
fn model_builder_load_saved_model_call1_sees_header_species_and_empty_chem_names(
) {
    let dir = TestTempDir::new("r9_saved_mod_c1");
    let zams = write_zams_saved_mod(dir.path(), "saved.mod");
    let bundle = saved_mod_bundle(dir.path(), "saved.mod", &zams);
    let mut probe = RateFactorRouteProbe::new(5.5);
    init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("load_saved_model init");
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].species, zams.species);
    assert!(probe.records[0].chem_id_empty);
    assert!(probe.records[0].iso_names_empty);
    assert_eq!(probe.records[0].nz, 0);
    assert_eq!(probe.records[1].species, zams.species);
    assert!(!probe.records[1].chem_id_empty);
}

#[test]
fn model_builder_load_saved_model_persists_non_x_ctrl_and_job_edits_from_hook()
{
    let dir = TestTempDir::new("r9_saved_mod_edits");
    let zams = write_zams_saved_mod(dir.path(), "saved.mod");
    let bundle = saved_mod_bundle(dir.path(), "saved.mod", &zams);
    let mut probe = RateFactorRouteProbe::new(5.5);
    probe.set_x_ctrl_0 = Some(42.5);
    probe.set_alpha = Some(2.45);
    probe.set_pgstar_flag = Some(true);
    let model = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("load_saved_model init");
    assert_eq!(model.controls.x_ctrl[0].to_bits(), 42.5_f64.to_bits());
    assert_eq!(
        model.controls.mixing_length_alpha.to_bits(),
        2.45_f64.to_bits()
    );
    assert!(model.job.pgstar_flag);
}

#[test]
fn model_builder_carried_over_stage_uses_new_stage_special_rate_factors() {
    let dir = TestTempDir::new("r9_carry_factors");
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    let mut stage1 = runnable_bundle(dir.path().to_path_buf());
    stage1.job.num_special_rate_factors = 1;
    stage1.job.reaction_for_special_factor[0] = String::from("rpp_to_he3");
    stage1.job.special_rate_factor[0] = 2.5;
    let prev = init_or_update_model_from_bundle(&stage1, None, &mut extras)
        .expect("stage1 zams");

    let mut stage2 = runnable_bundle(dir.path().to_path_buf());
    stage2.controls.initial_mass = prev.controls.initial_mass;
    stage2.controls.initial_z = prev.controls.initial_z;
    stage2.job.num_special_rate_factors = 1;
    stage2.job.reaction_for_special_factor[0] = String::from("rpp_to_he3");
    stage2.job.special_rate_factor[0] = 7.25;
    let next =
        init_or_update_model_from_bundle(&stage2, Some(prev), &mut extras)
            .expect("stage2 carried over");
    let g = spyres_net::NetGeneralInfo::from_name("basic.net")
        .expect("load basic.net");
    let rxn_idx = g
        .reaction_index_by_name("rpp_to_he3")
        .expect("rpp_to_he3 index")
        - 1;
    let (_, factors) =
        next.aux.rate_factors.as_ref().expect("stage2 rate_factors");
    assert_eq!(factors[rxn_idx].to_bits(), 7.25_f64.to_bits());
}

#[test]
fn model_builder_carried_over_stage_preserves_prev_xtra_and_hook_control_job_edits(
) {
    let dir = TestTempDir::new("r9_carry_xtra_edits");
    let mut stage1 = runnable_bundle(dir.path().to_path_buf());
    let mut stock = crate::inlist::runner::DefaultStarExtras;
    let mut prev = init_or_update_model_from_bundle(&stage1, None, &mut stock)
        .expect("stage1 zams");
    prev.aux.step_hist.xtra[0] = 9.5;
    prev.aux.step_hist.ixtra[0] = 17;
    prev.aux.step_hist.lxtra[0] = true;

    let mut stage2 = runnable_bundle(dir.path().to_path_buf());
    stage2.controls.initial_mass = prev.controls.initial_mass;
    stage2.controls.initial_z = prev.controls.initial_z;
    let mut probe = RateFactorRouteProbe::new(6.0);
    probe.set_alpha = Some(2.65);
    probe.set_pgstar_flag = Some(true);
    let next =
        init_or_update_model_from_bundle(&stage2, Some(prev), &mut probe)
            .expect("stage2 carried over");
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].xtra_0.to_bits(), 9.5_f64.to_bits());
    assert_eq!(probe.records[0].ixtra_0, 17);
    assert!(probe.records[0].lxtra_0);
    assert_eq!(next.aux.step_hist.xtra[0].to_bits(), 9.5_f64.to_bits());
    assert_eq!(next.aux.step_hist.ixtra[0], 17);
    assert!(next.aux.step_hist.lxtra[0]);
    assert_eq!(
        next.controls.mixing_length_alpha.to_bits(),
        2.65_f64.to_bits()
    );
    assert!(next.job.pgstar_flag);
    let _ = &mut stage1;
}

#[test]
fn model_builder_create_merger_model_runs_set_net_on_star1_with_header_species()
{
    let dir = TestTempDir::new("r9_merger_star1");
    let zams = write_zams_saved_mod(dir.path(), "s1.mod");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.controls.initial_mass = zams.controls.initial_mass;
    bundle.controls.initial_z = zams.controls.initial_z;
    bundle.job.misc.create_merger_model = true;
    bundle.job.misc.saved_model_for_merger_1 = String::from("s1.mod");
    bundle.job.misc.saved_model_for_merger_2 = String::from("missing_s2.mod");
    let mut probe = RateFactorRouteProbe::new(2.0);
    let err = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect_err("missing star 2 mod fails after star 1 load");
    let _ = err;
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].species, zams.species);
    assert!(probe.records[0].chem_id_empty);
    assert_eq!(probe.records[1].species, zams.species);
    assert!(!probe.records[1].chem_id_empty);
}

#[test]
fn model_builder_create_rsp_model_call1_sees_rsp_nz_and_zero_xmstar_before_hook(
) {
    let dir = TestTempDir::new("r9_rsp");
    let mut bundle = runnable_bundle(dir.path().to_path_buf());
    bundle.job.create_rsp_model = true;
    bundle.controls.rsp.use_other_rsp_build_model = true;
    let expected_nz = bundle.controls.rsp.nz;
    let (exp_o18_isos, _) = expected_net_dims("o18_and_ne22.net");
    let mut probe = RateFactorRouteProbe::new(6.25);
    let outcome =
        init_or_update_model_from_bundle_outcome(&bundle, None, &mut probe)
            .expect("rsp build outcome");
    assert!(
        matches!(outcome, InitModelOutcome::Terminate(ref s) if s == "r9_rsp_probe")
    );
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].species, 0);
    assert!(probe.records[0].chem_id_empty);
    assert_eq!(probe.records[0].nz, expected_nz);
    assert_eq!(probe.records[0].xmstar.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        probe.records[0].m_center.to_bits(),
        probe.records[0].mstar.to_bits()
    );
    assert_eq!(probe.records[1].species, exp_o18_isos);
    assert_eq!(probe.rsp_hook_saw, Some(exp_o18_isos));
}

#[test]
fn model_builder_load_rsp_saved_model_calls_set_rate_factors_twice() {
    let dir = TestTempDir::new("r9_load_rsp_mod");
    let src_mod = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/rsp/rsp_Delta_Scuti_cycle0.mod");
    std::fs::copy(&src_mod, dir.path().join("rsp.mod")).expect("copy rsp.mod");
    let inlist_path = dir.path().join("inlist");
    std::fs::write(
        &inlist_path,
        "&star_job\n\
         load_saved_model = .true.\n\
         load_model_filename = 'rsp.mod'\n\
         set_initial_dt = .true.\n\
         seconds_for_initial_dt = 160.0d0\n\
         /\n\
         &eos\n/\n\
         &kap\n\
         Zbase = 0.02d0\n\
         /\n\
         &controls\n\
         RSP_mass = 2.0\n\
         RSP_Teff = 6900\n\
         RSP_L = 30\n\
         RSP_X = 0.70\n\
         RSP_Z = 0.02\n\
         RSP_alfa = 1.2d0\n\
         RSP_alfam = 0.25d0\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("load inlist");
    let (exp_isos, _) = expected_net_dims("o18_and_ne22.net");
    let mut probe = RateFactorRouteProbe::new(5.0);
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("load rsp.mod");
    assert!(loaded.controls.rsp_flag);
    assert_eq!(probe.records.len(), 2);
    assert_eq!(probe.records[0].species, exp_isos);
    assert!(probe.records[0].chem_id_empty);
    assert_eq!(probe.records[1].species, exp_isos);
    assert!(!probe.records[1].chem_id_empty);
}

#[test]
fn model_builder_non_rsp_et_rsp_mod_calls_set_rate_factors_twice_not_four() {
    let dir = TestTempDir::new("r9_non_rsp_et_rsp");
    let mut rsp_m = crate::init::zams::load_zams_model(
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("builtin zams");
    rsp_m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    rsp_m.aux.rsp.et_rsp = vec![1.0e10; rsp_m.nz];
    rsp_m.aux.rsp.erad_rsp = vec![1.0e10; rsp_m.nz];
    rsp_m.aux.rsp.fr_rsp = vec![0.0; rsp_m.nz];
    let mod_text =
        crate::io::model_io::write_mod_string(&rsp_m).expect("write rsp mod");
    // Clear `BIT_FOR_RSP` by replacing the header `file_type` line so
    // `file_type_opt` is `Some(0)` while `et_RSP` stays in the column list:
    // `rsp/driver.rs` peek must skip the net hook (`0` calls) and leave
    // `job_init.rs` to run it `2` times instead of `4`.
    let mut patched: String = mod_text
        .lines()
        .map(|line| {
            if line.contains("-- model for mesa/star") {
                String::from("             0 -- model for mesa/star.")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    patched.push('\n');
    assert!(patched.contains("0 -- model for mesa/star"));
    std::fs::write(dir.path().join("non_rsp.mod"), patched)
        .expect("write non_rsp.mod");
    let bundle = saved_mod_bundle(dir.path(), "non_rsp.mod", &rsp_m);
    let mut probe = RateFactorRouteProbe::new(5.0);
    let loaded = init_or_update_model_from_bundle(&bundle, None, &mut probe)
        .expect("load non_rsp.mod");
    assert!(!loaded.controls.rsp_flag);
    assert_eq!(probe.records.len(), 2);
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
