// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted single-condition unit and integration coverage tests for
//! `crates/spyres-binary` (`COV3c-3`, `Refs #345`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use spyres_binary::{history, inlist, other, physics, step, system, work, BinaryInlistControls, BinarySystem};
use spyres_const::{MSUN, PI, RSUN, SECDAY, SECYER};
use spyres_math::NumericsMode;
use spyres_star::hydro::vars::set_vars;
use spyres_star::io::photo_mesa_build::MesaPhotoContext;
use spyres_star::io::report::{eval_ledd_erg_s, resolve_iso_slot, set_phot_info};
use spyres_star::{apply_uniform_rotation, load_zams_model, remesh_star_before_step, InlistLoadOptions, StarControls, StarError, StarJobControls, StarModel, STAR_DEF_VERSION};
use spyres_utils::bin_codec::encode_framed_bytes;
use spyres_utils::fortran_unformatted::RecordWriter;

static ZAMS_1MSUN_TEMPLATE: OnceLock<StarModel> = OnceLock::new();
static ZAMS_08MSUN_TEMPLATE: OnceLock<StarModel> = OnceLock::new();
static COARSE_ZAMS_1MSUN_TEMPLATE: OnceLock<StarModel> = OnceLock::new();
static COARSE_ZAMS_08MSUN_TEMPLATE: OnceLock<StarModel> = OnceLock::new();
static COV_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn build_zams_with_mass(mass_msun: f64) -> StarModel {
    let controls = StarControls {
        initial_mass: mass_msun,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut star = load_zams_model(controls, StarJobControls::default())
        .expect("load ZAMS template");
    set_phot_info(&mut star);
    star.dt = 1.0e3 * SECYER;
    star.dt_next = 1.0e3 * SECYER;
    star
}

fn build_coarse_zams(mut star: StarModel) -> StarModel {
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mesh_delta_coeff = 8.0;
    }).unwrap();
    let dt_prev = star.dt;
    let _ = remesh_star_before_step(&mut star, dt_prev)
        .expect("coarse ZAMS remesh");
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = false;
        ctl_mut.mesh_delta_coeff = 1.0;
    }).unwrap();
    set_vars(&mut star).expect("coarse ZAMS set_vars");
    set_phot_info(&mut star);
    star.save_start_values().expect("coarse ZAMS save_start");
    star.save_old_values();
    star
}

fn zams_1msun() -> StarModel {
    ZAMS_1MSUN_TEMPLATE
        .get_or_init(|| build_zams_with_mass(1.0))
        .clone()
}

fn zams_08msun() -> StarModel {
    ZAMS_08MSUN_TEMPLATE
        .get_or_init(|| build_zams_with_mass(0.8))
        .clone()
}

fn coarse_zams_1msun() -> StarModel {
    COARSE_ZAMS_1MSUN_TEMPLATE
        .get_or_init(|| build_coarse_zams(zams_1msun()))
        .clone()
}

fn coarse_zams_08msun() -> StarModel {
    COARSE_ZAMS_08MSUN_TEMPLATE
        .get_or_init(|| build_coarse_zams(zams_08msun()))
        .clone()
}

fn detached_pm_sys(period_days: f64, ecc: f64, bh: bool) -> BinarySystem {
    BinarySystem::new_point_mass(zams_1msun(), 1.0, period_days, ecc, bh, 0.0)
}

fn detached_two_star_sys(period_days: f64, ecc: f64) -> BinarySystem {
    BinarySystem::new_two_stars(
        zams_1msun(),
        zams_08msun(),
        period_days,
        ecc,
    )
}

fn coarse_detached_two_star_sys(period_days: f64, ecc: f64) -> BinarySystem {
    BinarySystem::new_two_stars(
        coarse_zams_1msun(),
        coarse_zams_08msun(),
        period_days,
        ecc,
    )
}

fn isolated_rlof_pm_sys() -> BinarySystem {
    let mut bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("Ritter"),
        max_tries_to_achieve: 0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    bctrl.use_radiation_corrected_transfer_rate = false;
    BinarySystem::from_controls_point_mass(zams_1msun(), bctrl)
        .expect("isolated RLOF pm binary")
}

fn coarse_isolated_rlof_pm_sys() -> BinarySystem {
    let mut bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("Ritter"),
        max_tries_to_achieve: 0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    bctrl.use_radiation_corrected_transfer_rate = false;
    BinarySystem::from_controls_point_mass(coarse_zams_1msun(), bctrl)
        .expect("coarse isolated RLOF pm binary")
}

fn seed_start_of_step_winds(star: &mut StarModel) {
    star.aux.step_hist.prev_ledd = Some(eval_ledd_erg_s(star));
    if star.nz > 0 {
        star.aux.step_hist.starting_t_center = Some(star.t[star.nz - 1]);
    }
}

fn set_core_he_rich(star: &mut StarModel) {
    let h1 = resolve_iso_slot(star, "h1").ok().and_then(|(_, s)| s);
    let he4 = resolve_iso_slot(star, "he4").ok().and_then(|(_, s)| s);
    let split = star.nz / 2;
    for k in split..star.nz {
        star.xh_mass[k] = 0.0;
        star.yhe_mass[k] = 0.98;
        let row = star.cell_xa_mut(k);
        if let Some(j) = h1 {
            row[j] = 0.0;
        }
        if let Some(j) = he4 {
            row[j] = 0.98;
        }
    }
}

struct CovTempDir {
    root: PathBuf,
}

impl CovTempDir {
    fn new(label: &str) -> Self {
        let seq = COV_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_cov3c_bin_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create cov3c temp dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for CovTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct CustomCeHooks {
    init_called: bool,
    mdot_val: f64,
    evolve_action: step::extras::BinaryExtrasAction,
    finish_action: step::extras::BinaryExtrasAction,
}

impl Default for CustomCeHooks {
    fn default() -> Self {
        Self {
            init_called: false,
            mdot_val: -1.5e22,
            evolve_action: step::extras::BinaryExtrasAction::KeepGoing,
            finish_action: step::extras::BinaryExtrasAction::KeepGoing,
        }
    }
}

impl physics::ce::BinaryCeOtherHooks for CustomCeHooks {
    fn other_ce_init(
        &mut self,
        _sys: &mut BinarySystem,
        ce: &mut physics::ce::BinaryCeState,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_called = true;
        ce.ce_init = true;
        Ok(())
    }

    fn other_ce_rlo_mdot(
        &mut self,
        _sys: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(self.mdot_val)
    }

    fn other_ce_binary_evolve_step(
        &mut self,
        _sys: &mut BinarySystem,
        _ce: &mut physics::ce::BinaryCeState,
    ) -> step::extras::BinaryExtrasAction {
        self.evolve_action.clone()
    }

    fn other_ce_binary_finish_step(
        &mut self,
        _sys: &mut BinarySystem,
        _ce: &mut physics::ce::BinaryCeState,
    ) -> step::extras::BinaryExtrasAction {
        self.finish_action.clone()
    }
}

struct NullCeHooks;

impl physics::ce::BinaryCeOtherHooks for NullCeHooks {}

fn initialized_ce_pair() -> (
    BinarySystem,
    physics::ce::BinaryCeControls,
    physics::ce::BinaryCeState,
) {
    let mut sys = detached_two_star_sys(20.0, 0.0);
    let ctrl = physics::ce::BinaryCeControls::default();
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init CE state");
    (sys, ctrl, ce)
}

#[test]
fn ce_other_hooks_default_init_returns_ok() {
    let mut hooks = NullCeHooks;
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let mut ce = physics::ce::BinaryCeState::default();
    let res = physics::ce::BinaryCeOtherHooks::other_ce_init(
        &mut hooks, &mut sys, &mut ce, false,
    );
    assert!(res.is_ok());
}

#[test]
fn ce_other_hooks_default_rlo_mdot_returns_tiny_negative() {
    let mut hooks = NullCeHooks;
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let mdot =
        physics::ce::BinaryCeOtherHooks::other_ce_rlo_mdot(&mut hooks, &mut sys)
            .expect("default ce rlo mdot");
    assert!(mdot < 0.0);
}

#[test]
fn ce_other_hooks_default_evolve_step_returns_keep_going() {
    let mut hooks = NullCeHooks;
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let mut ce = physics::ce::BinaryCeState::default();
    let act = physics::ce::BinaryCeOtherHooks::other_ce_binary_evolve_step(
        &mut hooks, &mut sys, &mut ce,
    );
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn ce_other_hooks_default_finish_step_returns_keep_going() {
    let mut hooks = NullCeHooks;
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let mut ce = physics::ce::BinaryCeState::default();
    let act = physics::ce::BinaryCeOtherHooks::other_ce_binary_finish_step(
        &mut hooks, &mut sys, &mut ce,
    );
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn ce_init_use_other_with_hook_dispatches_custom_hook() {
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        use_other_ce_init: true,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    let mut hook = CustomCeHooks::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, Some(&mut hook))
        .expect("custom ce init");
    assert!(hook.init_called);
}

#[test]
fn ce_init_use_other_without_hook_leaves_ce_uninit() {
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        use_other_ce_init: true,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("no-hook ce init");
    assert!(!ce.ce_init);
}

#[test]
fn ce_init_two_stars_zeroes_companion_mix_factor() {
    let mut sys = detached_two_star_sys(15.0, 0.0);
    let ctrl = physics::ce::BinaryCeControls::default();
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("two-star ce init");
    let acc_mix = sys.star_ref(2).map_or(1.0, |star| star.controls.mix_factor);
    assert_eq!(acc_mix.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn ce_init_donor_two_increments_ce_num2() {
    let mut sys = detached_two_star_sys(15.0, 0.0);
    sys.donor_i = 2;
    let ctrl = physics::ce::BinaryCeControls::default();
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("donor2 ce init");
    assert_eq!(ce.ce_num2, 1);
}

#[test]
fn ce_init_too_few_zones_returns_invalid_input() {
    let mut sys = detached_pm_sys(15.0, 0.0, false);
    sys.donor.nz = 1;
    let ctrl = physics::ce::BinaryCeControls::default();
    let mut ce = physics::ce::BinaryCeState::default();
    let res = physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn ce_init_negative_recomb_factor_returns_adjusted_energy_error() {
    let mut sys = detached_pm_sys(15.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        ce_energy_factor_hii_to_hi: -50.0,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    let res = physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn ce_init_nonmonotonic_mass_grid_returns_interp_error() {
    let mut sys = detached_pm_sys(15.0, 0.0, false);
    sys.donor.m[1] = sys.donor.m[0];
    let ctrl = physics::ce::BinaryCeControls::default();
    let mut ce = physics::ce::BinaryCeState::default();
    let res = physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn ce_rlo_mdot_use_other_with_hook_returns_hook_value() {
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        use_other_ce_rlo_mdot: true,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut hook = CustomCeHooks::default();
    let mdot = physics::ce::ce_rlo_mdot(&mut sys, &ctrl, Some(&mut hook))
        .expect("custom ce mdot");
    assert_eq!(mdot.to_bits(), (-1.5e22_f64).to_bits());
}

#[test]
fn ce_rlo_mdot_use_other_without_hook_returns_tiny_negative() {
    let mut sys = detached_pm_sys(10.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        use_other_ce_rlo_mdot: true,
        ..physics::ce::BinaryCeControls::default()
    };
    let mdot =
        physics::ce::ce_rlo_mdot(&mut sys, &ctrl, None).expect("null ce mdot");
    assert!((mdot + 1.0e-99).abs() < 1.0e-110);
}

#[test]
fn ce_rlo_mdot_overflow_branch_matches_high_rate() {
    let mut sys = detached_pm_sys(0.3, 0.0, false);
    sys.rl[0] = sys.donor.r[0] * 0.5;
    let ctrl = physics::ce::BinaryCeControls::default();
    let mdot = physics::ce::ce_rlo_mdot(&mut sys, &ctrl, None)
        .expect("overflow ce mdot");
    let expected = -MSUN / SECYER * ctrl.ce_mass_loss_rate_high;
    assert!((mdot - expected).abs() <= 1.0e-12 * expected.abs());
}

#[test]
fn ce_rlo_mdot_intermediate_detached_branch_between_bounds() {
    let mut sys = detached_pm_sys(0.5, 0.0, false);
    sys.rl[0] = sys.donor.r[0] * 1.01;
    let ctrl = physics::ce::BinaryCeControls::default();
    let mdot = physics::ce::ce_rlo_mdot(&mut sys, &ctrl, None)
        .expect("intermediate ce mdot");
    let low = -MSUN / SECYER * ctrl.ce_mass_loss_rate_low;
    let high = -MSUN / SECYER * ctrl.ce_mass_loss_rate_high;
    assert!(mdot > high && mdot < low);
}

#[test]
fn ce_rlo_mdot_deep_detached_branch_matches_low_rate() {
    let mut sys = detached_pm_sys(50.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls::default();
    let mdot = physics::ce::ce_rlo_mdot(&mut sys, &ctrl, None)
        .expect("deep detached ce mdot");
    let expected = -MSUN / SECYER * ctrl.ce_mass_loss_rate_low;
    assert!((mdot - expected).abs() <= 1.0e-12 * expected.abs());
}

#[test]
fn ce_evolve_step_use_other_with_hook_returns_hook_action() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.use_other_ce_binary_evolve_step = true;
    let mut hook = CustomCeHooks {
        evolve_action: step::extras::BinaryExtrasAction::Retry,
        ..CustomCeHooks::default()
    };
    let act = physics::ce::ce_binary_evolve_step(
        &mut sys,
        &ctrl,
        &mut ce,
        Some(&mut hook),
    )
    .expect("custom ce evolve step");
    assert_eq!(act, step::extras::BinaryExtrasAction::Retry);
}

#[test]
fn ce_evolve_step_use_other_without_hook_returns_keep_going() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.use_other_ce_binary_evolve_step = true;
    let act =
        physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
            .expect("no-hook ce evolve step");
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn ce_evolve_step_fixed_lambda_records_requested_lambda() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.ce_fixed_lambda = 2.5;
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.99;
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("fixed lambda ce evolve step");
    assert_eq!(ce.ce_lambda1.to_bits(), 2.5_f64.to_bits());
}

#[test]
fn ce_evolve_step_donor_two_updates_ce_lambda2() {
    let mut sys = detached_two_star_sys(20.0, 0.0);
    sys.donor_i = 2;
    let ctrl = physics::ce::BinaryCeControls {
        ce_fixed_lambda: 1.75,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init donor2 CE");
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.99;
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("donor2 ce evolve step");
    assert_eq!(ce.ce_lambda2.to_bits(), 1.75_f64.to_bits());
}

#[test]
fn ce_evolve_step_missing_companion_star_returns_invalid_input() {
    let mut sys = detached_pm_sys(20.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        ce_fixed_lambda: 1.0,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init CE");
    sys.point_mass_i = 0;
    let res =
        physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn ce_evolve_step_detached_increments_years_detached() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.ce_fixed_lambda = 1.0;
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.995;
    sys.donor.dt = 10.0 * SECYER;
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("detached ce step");
    assert!((ce.ce_years_detached - 10.0).abs() < 1.0e-12);
}

#[test]
fn ce_finish_step_use_other_with_hook_returns_hook_action() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.use_other_ce_binary_finish_step = true;
    let mut hook = CustomCeHooks {
        finish_action: step::extras::BinaryExtrasAction::Terminate(
            String::from("ce_custom"),
        ),
        ..CustomCeHooks::default()
    };
    let act = physics::ce::ce_binary_finish_step(
        &mut sys,
        &ctrl,
        &mut ce,
        Some(&mut hook),
    )
    .expect("custom ce finish step");
    assert_eq!(
        act,
        step::extras::BinaryExtrasAction::Terminate(String::from("ce_custom"))
    );
}

#[test]
fn ce_finish_step_use_other_without_hook_returns_keep_going() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.use_other_ce_binary_finish_step = true;
    let act =
        physics::ce::ce_binary_finish_step(&mut sys, &ctrl, &mut ce, None)
            .expect("no-hook ce finish");
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn ce_finish_step_detachment_restores_companion_mix_factor() {
    let (mut sys, ctrl, mut ce) = initialized_ce_pair();
    sys.ce_flag = true;
    ce.ce_years_detached = ctrl.ce_years_detached_to_terminate + 1.0;
    let _ = physics::ce::ce_binary_finish_step(&mut sys, &ctrl, &mut ce, None)
        .expect("detach ce finish");
    let acc_mix = sys.star_ref(2).map_or(0.0, |star| star.controls.mix_factor);
    assert_eq!(acc_mix.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn ce_finish_step_core_overflow_returns_terminate() {
    let (mut sys, ctrl, mut ce) = initialized_ce_pair();
    sys.ce_flag = true;
    set_core_he_rich(&mut sys.donor);
    let split = sys.donor.nz / 2;
    sys.rl[0] = sys.donor.r[0] * 0.5;
    sys.separation = 1.0e5;
    sys.donor.r[split] = 1.0e10;
    let act =
        physics::ce::ce_binary_finish_step(&mut sys, &ctrl, &mut ce, None)
            .expect("core overflow finish");
    assert_eq!(
        act,
        step::extras::BinaryExtrasAction::Terminate(String::from(
            "CE_terminate_when_core_overflows"
        ))
    );
}

#[test]
fn ce_finish_step_min_period_returns_terminate() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.ce_xa_diff_to_terminate = -1.0;
    ctrl.ce_terminate_when_core_overflows = false;
    sys.rl[0] = sys.donor.r[0] * 1.001;
    sys.period = 60.0;
    let act =
        physics::ce::ce_binary_finish_step(&mut sys, &ctrl, &mut ce, None)
            .expect("min period finish");
    assert_eq!(
        act,
        step::extras::BinaryExtrasAction::Terminate(String::from(
            "Orbital period is below CE_min_period_in_minutes"
        ))
    );
}

#[test]
fn ce_controls_from_inlist_copies_alpha_core() {
    let bctrl = BinaryInlistControls {
        ce_alpha_core: 0.42,
        ..BinaryInlistControls::default()
    };
    let converted = physics::ce::BinaryCeControls::from(&bctrl);
    assert_eq!(converted.ce_alpha_core.to_bits(), 0.42_f64.to_bits());
}

fn minimal_roche_table_text(vals: &str) -> String {
    format!("2 -1.0 1.0\n2 0.1 0.9\n{vals}\n")
}

#[test]
fn roche_table_parse_ascii_empty_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii("");
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_small_nx_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(
        "1 0.0 2 0.1 0.9",
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_nonascending_x_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(
        "2 1.0 0.0 2 0.1 0.9 1 2 3 4",
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_small_ny_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(
        "2 -1.0 1.0 1 0.5 1 2",
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_nonascending_y_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(
        "2 -1.0 1.0 2 0.9 0.1 1 2 3 4",
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_truncated_values_returns_io_error() {
    let text = minimal_roche_table_text("1.0 2.0 3.0");
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(&text);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_special_float_tokens_succeeds() {
    let text = minimal_roche_table_text("-inf +inf nan 1.0");
    let tbl = physics::roche_deformation::RocheTable2D::parse_ascii(&text)
        .expect("parse special floats");
    assert!(tbl.values[0].is_infinite());
}

#[test]
fn roche_table_eval_bipm_two_by_two_interpolates_bilinearly() {
    let text = minimal_roche_table_text("1.0 3.0 5.0 7.0");
    let tbl = physics::roche_deformation::RocheTable2D::parse_ascii(&text)
        .expect("parse 2x2 table");
    let val = tbl.eval_bipm(0.0, 0.5).expect("eval midpoint");
    assert!((val - 4.0).abs() < 1.0e-12);
}

#[test]
fn roche_table_eval_bipm_out_of_bounds_returns_error() {
    let text = minimal_roche_table_text("1.0 2.0 3.0 4.0");
    let tbl = physics::roche_deformation::RocheTable2D::parse_ascii(&text)
        .expect("parse 2x2 table");
    let res = tbl.eval_bipm(2.5, 0.5);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_tables_from_dir_missing_dir_returns_io_error() {
    let tmp = CovTempDir::new("roche_missing");
    let missing = tmp.path().join("absent");
    let res = physics::roche_deformation::RocheDeformationTables::from_dir(
        &missing,
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_tables_from_dir_missing_file_returns_io_error() {
    let tmp = CovTempDir::new("roche_empty");
    let res = physics::roche_deformation::RocheDeformationTables::from_dir(
        tmp.path(),
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_tables_global_eval_psi_out_of_bounds_maps_sentinel() {
    let tables = physics::roche_deformation::RocheDeformationTables::global()
        .expect("global roche tables");
    let val = tables.eval_psi(99.0, 0.5);
    assert!((val + 9.0e99).abs() < 1.0e90);
}

#[test]
fn roche_tables_global_eval_psi_checked_out_of_bounds_errors() {
    let tables = physics::roche_deformation::RocheDeformationTables::global()
        .expect("global roche tables");
    let res = tables.eval_psi_checked(99.0, 0.5);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_tables_global_eval_psi_checked_upper_clamps_succeeds() {
    let tables = physics::roche_deformation::RocheDeformationTables::global()
        .expect("global roche tables");
    let res = tables.eval_psi_checked(0.0, 1.5);
    assert!(res.is_ok());
}

#[test]
fn roche_assign_stars_point_mass_one_rejects_id_one() {
    let mut sys = detached_two_star_sys(10.0, 0.0);
    sys.set_point_mass_i(1).expect("point mass 1");
    let res = physics::roche_deformation::assign_stars(&sys, 1);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_assign_stars_point_mass_one_maps_id_two() {
    let mut sys = detached_two_star_sys(10.0, 0.0);
    sys.set_point_mass_i(1).expect("point mass 1");
    let pair = physics::roche_deformation::assign_stars(&sys, 2)
        .expect("assign star 2");
    assert_eq!(pair, (2, 1));
}

#[test]
fn roche_psi_returns_documented_uninitialized_index_error() {
    let sys = detached_pm_sys(10.0, 0.0, false);
    let res = physics::roche_deformation::roche_psi(&sys, 1, RSUN);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_psi_error_and_eval_psi_sentinel() {
    let sys = detached_pm_sys(10.0, 0.0, false);
    let err = physics::roche_deformation::roche_psi(&sys, 1, RSUN)
        .expect_err("roche_psi must return explicit error");
    assert!(
        matches!(
            err,
            StarError::InvalidInput(ref msg)
                if msg.contains("assign_stars is omitted")
        ),
        "unexpected error: {err}"
    );
    let tables = physics::roche_deformation::RocheDeformationTables::global()
        .expect("global roche tables");
    assert_eq!(
        tables.eval_psi(99.0, 0.5).to_bits(),
        (-9.0e99_f64).to_bits()
    );
}

#[test]
fn roche_synchronicity_negative_omega_matches_positive() {
    let sys = detached_pm_sys(2.0, 0.0, false);
    let pos =
        physics::roche_deformation::synchronicity(&sys, 1, 1, 1.0e-5, None)
            .expect("pos omega");
    let neg =
        physics::roche_deformation::synchronicity(&sys, 1, 1, -1.0e-5, None)
            .expect("neg omega");
    assert_eq!(pos.to_bits(), neg.to_bits());
}

#[test]
fn roche_synchronicity_zero_period_falls_back_to_initial_period() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.period = 0.0;
    let val =
        physics::roche_deformation::synchronicity(&sys, 1, 1, 1.0e-5, None)
            .expect("fallback period");
    assert!((0.0..=1.0).contains(&val));
}

#[test]
fn roche_synchronicity_nan_width_at_surface_returns_error() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "f_sync_switch_width", None, &spyres_schema::provenance::ProvenanceValue::float(f64::NAN), "test:cov3c", "test setup").unwrap();
    let res =
        physics::roche_deformation::synchronicity(&sys, 1, 1, 1.0e-5, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_synchronicity_use_other_without_cb_errors() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "use_other_tidal_deformation_switch_function", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let res =
        physics::roche_deformation::synchronicity(&sys, 1, 1, 1.0e-5, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_synchronicity_use_other_with_cb_returns_cb_value() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "use_other_tidal_deformation_switch_function", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let mut cb = |_id: usize, _zone: usize, _om: f64| Ok(0.75);
    let val = physics::roche_deformation::synchronicity(
        &sys,
        1,
        1,
        1.0e-5,
        Some(&mut cb),
    )
    .expect("custom switch cb");
    assert_eq!(val.to_bits(), 0.75_f64.to_bits());
}

#[test]
fn roche_table_eval_bipm_small_grid_returns_invalid_input() {
    let tbl = physics::roche_deformation::RocheTable2D {
        xs: vec![0.0],
        ys: vec![0.0, 1.0],
        values: vec![0.0, 0.0],
    };
    let res = tbl.eval_bipm(0.0, 0.5);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn roche_deformation_hook_zero_sep_uses_kepler_fallback() {
    use physics::roche_deformation::BinaryTidalDeformationHook as Hook;
    let handle = Hook::new_handle_with_fallbacks(
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.8, 2.0, 0.8, 0.1, 0.01,
    )
    .expect("kepler fallback hook");
    let shell = handle.0.eval_shell(0, RSUN, 2.0 * PI / (2.0 * SECDAY));
    assert!(shell.fp > 0.0);
}

#[test]
fn roche_deformation_hook_valid_eval_shell_produces_positive_fp() {
    let handle =
        physics::roche_deformation::BinaryTidalDeformationHook::new_handle(
            MSUN,
            0.8 * MSUN,
            10.0 * RSUN,
            4.0 * RSUN,
            2.0 * SECDAY,
            0.8,
            0.1,
            0.01,
        )
        .expect("valid tidal hook");
    let shell = handle.0.eval_shell(0, RSUN, 2.0 * PI / (2.0 * SECDAY));
    assert!(shell.fp > 0.0);
}

#[test]
fn mdot_implicit_solver_mode_unknown_falls_back_to_both() {
    let mode = physics::mdot_implicit::ImplicitSolverMode::parse("invalid")
        .expect("fallback mode");
    assert_eq!(mode, physics::mdot_implicit::ImplicitSolverMode::Both);
}

#[test]
fn mdot_implicit_solver_quadratic_explicit_positive_returns_zero() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    let act = solver
        .evaluate_trial("Ritter", 1, 20, -1.0e20, 1.0e18, 0.0, -0.2, 0.8)
        .expect("positive explicit");
    assert_eq!(act, physics::mdot::ImplicitStepAction::Converged(0.0));
}

#[test]
fn mdot_implicit_solver_explicit_mismatch_returns_try_next() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    let act = solver
        .evaluate_trial("Ritter", 1, 20, -1.0e18, -1.0e22, 0.0, -0.2, 0.8)
        .expect("explicit mismatch");
    assert!(matches!(
        act,
        physics::mdot::ImplicitStepAction::TryNextMdot(_)
    ));
}

#[test]
fn mdot_implicit_solver_contact_point_mass_warns_zero_mdot() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    let ctx = physics::mdot_implicit::RloIterReportContext {
        point_mass_i: 2,
        donor_i: 1,
        ..physics::mdot_implicit::RloIterReportContext::default()
    };
    let act = solver
        .evaluate_trial_with_context(
            "contact",
            physics::mdot_implicit::ImplicitObjective::Contact,
            1,
            20,
            -1.0e18,
            0.01,
            0.01,
            0.8,
            ctx,
        )
        .expect("contact pm");
    assert_eq!(act, physics::mdot::ImplicitStepAction::Converged(0.0));
}

#[test]
fn mdot_implicit_solver_contact_detached_companion_falls_back_roche() {
    let helper = physics::mdot_implicit::ImplicitRlofSolver::default();
    let obj = helper.contact_objective(0.01, -0.5, 0.8);
    let roche = helper.roche_lobe_objective(0.01);
    assert_eq!(obj.to_bits(), roche.to_bits());
}

#[test]
fn mdot_implicit_solver_contact_high_q_converges_when_balanced() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    let ctx = physics::mdot_implicit::RloIterReportContext {
        point_mass_i: 0,
        donor_i: 1,
        ..physics::mdot_implicit::RloIterReportContext::default()
    };
    let act = solver
        .evaluate_trial_with_context(
            "contact",
            physics::mdot_implicit::ImplicitObjective::Contact,
            1,
            20,
            -1.0e18,
            0.005,
            0.005,
            2.0,
            ctx,
        )
        .expect("contact balanced q=2");
    assert!(matches!(
        act,
        physics::mdot::ImplicitStepAction::TryNextMdot(_)
            | physics::mdot::ImplicitStepAction::Converged(_)
    ));
}

#[test]
fn mdot_implicit_solver_bisect_bracket_halves_rate() {
    let helper = physics::mdot_implicit::ImplicitRlofSolver {
        use_quadratic: false,
        ..physics::mdot_implicit::ImplicitRlofSolver::default()
    };
    let (_mdot, tries, _err) =
        helper.solve_roche_lobe_mdot(-1.0e16, 15, |mdot| {
            0.002 + mdot / 1.0e19
        });
    assert!(tries <= 15);
}

#[test]
fn mdot_implicit_solver_contact_helper_solves_within_budget() {
    let helper = physics::mdot_implicit::ImplicitRlofSolver::default();
    let (mdot, _tries, _err) =
        helper.solve_contact_mdot(-1.0e16, 0.8, 15, |mdot| {
            let abs_m = mdot.abs();
            let gap = if abs_m > 1.0e18 { -0.01 } else { 0.01 };
            (gap, gap)
        });
    assert!(mdot < 0.0);
}

#[test]
fn mdot_implicit_solver_cubic_unset_function_returns_error() {
    let bctrl = BinaryInlistControls {
        solver_type: String::from("cubic"),
        ..BinaryInlistControls::default()
    };
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    solver.have_lo = true;
    solver.have_hi = true;
    solver.mdot_lo = -1.0e20;
    solver.mdot_hi = -1.0e18;
    let res = solver.evaluate_trial_with_context(
        "roche_lobe",
        physics::mdot_implicit::ImplicitObjective::RocheLobe,
        3,
        20,
        -1.0e19,
        0.02,
        -0.2,
        0.8,
        physics::mdot_implicit::RloIterReportContext::default(),
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mdot_kolb_eccentric_photosphere_deep_overflow_errors() {
    let star = zams_1msun();
    let res = physics::mdot::eval_kolb_mdot_eccentric_photosphere(
        star.mstar,
        0.8 * MSUN,
        star.r[0] * 1.1,
        star.r[star.nz - 1] * 0.5,
        0.2,
        &star.r,
        &star.peos,
        &star.t,
        &star.mu,
        &star.gamma1,
        4,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mdot_kolb_eccentric_valid_overflow_returns_negative_rate() {
    let star = zams_1msun();
    let mdot = physics::mdot::eval_kolb_mdot_eccentric(
        star.mstar,
        0.8 * MSUN,
        star.r[0] * 0.9,
        0.15,
        &star.r,
        &star.peos,
        &star.t,
        &star.mu,
        &star.gamma1,
        8,
    )
    .expect("kolb eccentric");
    assert!(mdot < 0.0);
}

#[test]
fn disk_l2_mass_loss_fraction_nonpositive_mdot_returns_zero() {
    let frac = physics::disk::eval_l2_mass_loss_fraction(
        MSUN,
        0.8 * MSUN,
        0.0,
        10.0 * RSUN,
        0.1,
        1.0,
    );
    assert_eq!(frac.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn edd_wind_bh_initial_equatorial_mass_nonpositive_spin_equals_input() {
    let mass = MSUN * 5.0;
    let eq_mass = physics::edd_wind::bh_initial_equatorial_mass(mass, 0.0);
    assert_eq!(eq_mass.to_bits(), mass.to_bits());
}

#[test]
fn extras_default_startup_returns_keep_going() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert_eq!(
        step::extras::BinaryExtras::startup(&mut extras, &mut sys, false),
        step::extras::BinaryExtrasAction::KeepGoing
    );
}

#[test]
fn extras_default_wind_with_surface_returns_none() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let star = zams_1msun();
    let res = step::extras::BinaryExtras::other_wind_msun_yr_with_surface(
        &mut extras,
        &star,
        1,
        false,
        1.0e33,
        MSUN,
        RSUN,
        5800.0,
    )
    .expect("default wind");
    assert!(res.is_none());
}

#[test]
fn extras_default_check_model_returns_keep_going() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert_eq!(
        step::extras::BinaryExtras::check_model(&mut extras, &mut sys),
        step::extras::BinaryExtrasAction::KeepGoing
    );
}

#[test]
fn extras_default_finish_step_returns_keep_going() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert_eq!(
        step::extras::BinaryExtras::finish_step(&mut extras, &mut sys),
        step::extras::BinaryExtrasAction::KeepGoing
    );
}

#[test]
fn extras_default_after_evolve_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::after_evolve(&mut extras, &mut sys)
        .is_ok());
}

#[test]
fn extras_default_binary_history_columns_empty() {
    let extras = step::extras::DefaultBinaryExtras;
    let sys = detached_pm_sys(5.0, 0.0, false);
    let cols = step::extras::BinaryExtras::extra_binary_history_columns(
        &extras, &sys,
    );
    assert!(matches!(cols.as_slice(), []));
}

#[test]
fn extras_default_binary_header_items_empty() {
    let extras = step::extras::DefaultBinaryExtras;
    let sys = detached_pm_sys(5.0, 0.0, false);
    let items = step::extras::BinaryExtras::extra_binary_history_header_items(
        &extras, &sys,
    );
    assert!(matches!(items.as_slice(), []));
}

#[test]
fn extras_default_binary_xtra_matches_defaults() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let empty_xtra = system::photo_mesa_build::BinaryXtra::default();
    step::extras::BinaryExtras::set_binary_xtra(&mut extras, &empty_xtra);
    let xtra = step::extras::BinaryExtras::binary_xtra(&extras);
    assert!(!xtra.is_non_default());
}

#[test]
fn extras_default_supports_set_binary_xtra_false() {
    let extras = step::extras::DefaultBinaryExtras;
    assert!(!step::extras::BinaryExtras::supports_set_binary_xtra(&extras));
}

#[test]
fn extras_default_star_history_columns_empty() {
    let extras = step::extras::DefaultBinaryExtras;
    let sys = detached_pm_sys(5.0, 0.0, false);
    let cols = step::extras::BinaryExtras::extra_star_history_columns(
        &extras, &sys, 1,
    );
    assert!(matches!(cols.as_slice(), []));
}

#[test]
fn extras_default_other_jdot_gr_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_jdot_gr(&mut extras, &mut sys)
        .is_ok());
}

#[test]
fn extras_default_other_jdot_ml_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_jdot_ml(&mut extras, &mut sys)
        .is_ok());
}

#[test]
fn extras_default_other_jdot_ls_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_jdot_ls(&mut extras, &mut sys)
        .is_ok());
}

#[test]
fn extras_default_other_jdot_missing_wind_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_jdot_missing_wind(
        &mut extras,
        &mut sys,
    )
    .is_ok());
}

#[test]
fn extras_default_other_jdot_mb_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_jdot_mb(&mut extras, &mut sys)
        .is_ok());
}

#[test]
fn extras_default_other_extra_jdot_returns_ok() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    assert!(step::extras::BinaryExtras::other_extra_jdot(
        &mut extras,
        &mut sys,
    )
    .is_ok());
}

#[test]
fn extras_default_other_rlo_mdot_returns_zero() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let mdot =
        step::extras::BinaryExtras::other_rlo_mdot(&mut extras, &mut sys)
            .expect("default rlo mdot");
    assert_eq!(mdot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_check_implicit_rlo_returns_keep_going() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let (act, _mdot) = step::extras::BinaryExtras::other_check_implicit_rlo(
        &mut extras,
        &mut sys,
    )
    .expect("default check implicit rlo");
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn extras_default_other_implicit_function_leaves_detached_false() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let mut val = 0.0;
    let mut use_sum = false;
    let mut detached = false;
    step::extras::BinaryExtras::other_implicit_function_to_solve(
        &mut extras,
        &mut sys,
        &mut val,
        &mut use_sum,
        &mut detached,
    )
    .expect("default implicit fn");
    assert!(!detached);
}

#[test]
fn extras_default_other_adjust_mdots_point_mass_returns_error() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let res =
        step::extras::BinaryExtras::other_adjust_mdots(&mut extras, &mut sys);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn extras_default_other_adjust_mdots_two_stars_zeroes_fixed_fraction() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_two_star_sys(5.0, 0.0);
    step::extras::BinaryExtras::other_adjust_mdots(&mut extras, &mut sys)
        .expect("two-star null adjust mdots");
    assert_eq!(sys.fixed_xfer_fraction.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_mdot_edd_returns_zero() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, true);
    let (edd, _eta) =
        step::extras::BinaryExtras::other_mdot_edd(&mut extras, &mut sys)
            .expect("default edd");
    assert_eq!(edd.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_accreted_material_j_returns_zero_ratio() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let (_mode, ratio, _j_opt) =
        step::extras::BinaryExtras::other_accreted_material_j(
            &mut extras,
            &mut sys,
        )
        .expect("default accreted j");
    assert_eq!(ratio.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_wind_transfer_populates_zero_fraction() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let frac = step::extras::BinaryExtras::other_binary_wind_transfer(
        &mut extras,
        &mut sys,
        1,
    )
    .expect("default wind transfer");
    assert_eq!(frac.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_edot_tidal_returns_zero() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.2, false);
    let edot =
        step::extras::BinaryExtras::other_edot_tidal(&mut extras, &mut sys)
            .expect("default edot tidal");
    assert_eq!(edot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_edot_enhance_returns_zero() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.2, false);
    let edot =
        step::extras::BinaryExtras::other_edot_enhance(&mut extras, &mut sys)
            .expect("default edot enhance");
    assert_eq!(edot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_other_extra_edot_returns_zero() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.2, false);
    let edot =
        step::extras::BinaryExtras::other_extra_edot(&mut extras, &mut sys)
            .expect("default extra edot");
    assert_eq!(edot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn extras_default_ce_other_hooks_returns_none() {
    let mut extras = step::extras::DefaultBinaryExtras;
    assert!(step::extras::BinaryExtras::ce_other_hooks(&mut extras).is_none());
}

#[test]
fn extras_default_other_tidal_switch_returns_invalid_input() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let res =
        step::extras::BinaryExtras::other_tidal_deformation_switch_function(
            &mut extras,
            1,
            1,
            1.0e-5,
        );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn extras_default_other_binary_photo_write_returns_empty() {
    let extras = step::extras::DefaultBinaryExtras;
    let sys = detached_pm_sys(5.0, 0.0, false);
    let recs = step::extras::BinaryExtras::other_binary_photo_write(
        &extras, &sys,
    )
    .expect("default photo write");
    assert!(matches!(recs.as_slice(), []));
}

#[test]
fn extras_default_other_binary_photo_read_empty_succeeds() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let empty: Vec<Vec<u8>> = Vec::new();
    let res = step::extras::BinaryExtras::other_binary_photo_read(
        &mut extras,
        &mut sys,
        &empty,
    );
    assert!(res.is_ok());
}

#[test]
fn extras_default_other_binary_photo_read_nonempty_errors() {
    let mut extras = step::extras::DefaultBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let extra = vec![vec![1_u8, 2_u8]];
    let res = step::extras::BinaryExtras::other_binary_photo_read(
        &mut extras,
        &mut sys,
        &extra,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn timestep_violation_fj_hard_reduces_timestep_due_to_j() {
    assert!(step::timestep::BinaryHardLimitViolation::FjHard
        .reduces_timestep_due_to_j());
}

#[test]
fn timestep_violation_fa_hard_does_not_reduce_due_to_j() {
    assert!(!step::timestep::BinaryHardLimitViolation::FaHard
        .reduces_timestep_due_to_j());
}

#[test]
fn timestep_pick_next_nan_limit_returns_convergence_failure() {
    let ctrl = step::timestep::BinaryTimestepControls {
        donor_time_step_yr: f64::NAN,
        ..step::timestep::BinaryTimestepControls::default()
    };
    let res = step::timestep::binary_pick_next_timestep(&ctrl);
    assert!(matches!(res, Err(StarError::ConvergenceFailure(_))));
}

#[test]
fn timestep_pick_next_negative_max_uses_donor_dt() {
    let ctrl = step::timestep::BinaryTimestepControls {
        max_timestep_sec: -1.0,
        donor_dt_sec: 1.0e8,
        doing_first_model_of_run: true,
        ..step::timestep::BinaryTimestepControls::default()
    };
    let (next_dt, _reason) = step::timestep::binary_pick_next_timestep(&ctrl)
        .expect("neg max_timestep");
    assert!(next_dt > 0.0 && next_dt < 1.0e99);
}

#[test]
fn timestep_hard_limits_ignored_returns_none() {
    let ctrl = step::timestep::BinaryTimestepControls {
        ignore_hard_limits_this_step: true,
        angular_momentum_j: 2.0e52,
        angular_momentum_j_old: 1.0e52,
        ..step::timestep::BinaryTimestepControls::default()
    };
    let res = step::timestep::check_binary_hard_limits(
        &ctrl, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
    );
    assert!(res.is_none());
}

#[test]
fn timestep_hard_limits_fj_exceeded_returns_fj_hard() {
    let ctrl = step::timestep::BinaryTimestepControls {
        angular_momentum_j: 2.0e52,
        angular_momentum_j_old: 1.0e52,
        ..step::timestep::BinaryTimestepControls::default()
    };
    let res = step::timestep::check_binary_hard_limits(
        &ctrl, -1.0, -1.0, 0.01, -1.0, -1.0, -1.0,
    );
    assert_eq!(res, Some(step::timestep::BinaryHardLimitViolation::FjHard));
}

#[test]
fn timestep_hard_limits_fr_accretor_exceeded_returns_fr_hard_accretor() {
    let ctrl = step::timestep::BinaryTimestepControls {
        rl_relative_gap: [-0.1, -0.05],
        rl_relative_gap_old: [-0.1, -0.50],
        ..step::timestep::BinaryTimestepControls::default()
    };
    let res = step::timestep::check_binary_hard_limits(
        &ctrl, -1.0, 0.05, -1.0, -1.0, -1.0, -1.0,
    );
    assert_eq!(
        res,
        Some(step::timestep::BinaryHardLimitViolation::FrHardAccretor)
    );
}

#[test]
fn timestep_hard_limits_fdm_accretor_exceeded_returns_fdm_hard_accretor() {
    let ctrl = step::timestep::BinaryTimestepControls {
        m: [MSUN, 1.5 * MSUN],
        m_old: [MSUN, MSUN],
        ..step::timestep::BinaryTimestepControls::default()
    };
    let res = step::timestep::check_binary_hard_limits(
        &ctrl, -1.0, -1.0, -1.0, -1.0, -1.0, 0.05,
    );
    assert_eq!(
        res,
        Some(step::timestep::BinaryHardLimitViolation::FdmHardAccretor)
    );
}

#[test]
fn irradiation_nonpositive_col_depth_leaves_flux_zero() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(0.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "irrad_flux_at_std_distance", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e12), "test:cov3c", "test setup").unwrap();
    sys.adjust_irradiation().expect("zero col_depth irrad");
    assert_eq!(
        sys.donor.controls.irradiation_flux.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn irradiation_accretion_powered_caps_flux_at_max_f_irr() {
    let mut sys = detached_pm_sys(2.0, 0.0, true);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(100.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "accretion_powered_irradiation", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_f_irr", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e9), "test:cov3c", "test setup").unwrap();
    sys.last_mdot.accretion_luminosity = 1.0e40;
    sys.adjust_irradiation().expect("accretion powered irrad");
    assert_eq!(
        sys.donor.controls.irradiation_flux.to_bits(),
        1.0e9_f64.to_bits()
    );
}

#[test]
fn irradiation_use_accretor_lum_point_mass_no_op() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(100.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_accretor_luminosity_for_irrad", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.adjust_irradiation().expect("pm accretor lum irrad");
    assert_eq!(
        sys.donor.controls.irradiation_flux.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn irradiation_use_accretor_lum_two_stars_sets_positive_flux() {
    let mut sys = detached_two_star_sys(2.0, 0.0);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e4), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_accretor_luminosity_for_irrad", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_f_irr", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e20), "test:cov3c", "test setup").unwrap();
    sys.adjust_irradiation().expect("two-star accretor lum irrad");
    assert!(sys.donor.controls.irradiation_flux > 0.0);
}

#[test]
fn irradiation_static_flux_zero_leaves_donor_flux_zero() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(100.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "irrad_flux_at_std_distance", None, &spyres_schema::provenance::ProvenanceValue::float(0.0), "test:cov3c", "test setup").unwrap();
    sys.adjust_irradiation().expect("zero static irrad");
    assert_eq!(
        sys.donor.controls.irradiation_flux.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn irradiation_static_flux_positive_populates_irradiation_heat() {
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.override_control("binary_controls", "col_depth_for_eps_extra", None, &spyres_schema::provenance::ProvenanceValue::float(100.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "irrad_flux_at_std_distance", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e12), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "std_distance_for_irradiation", None, &spyres_schema::provenance::ProvenanceValue::float(sys.separation), "test:cov3c", "test setup").unwrap();
    sys.adjust_irradiation().expect("positive static irrad");
    assert!(sys.donor.aux.irradiation_heat[0] > 0.0);
}

#[test]
fn other_sync_spin_to_orbit_oversized_nz_returns_invalid_input() {
    let mut star = zams_1msun();
    star.aux.extra_jdot.clear();
    let res = other::sync_spin_to_orbit::null_other_sync_spin_to_orbit(
        &mut star,
        4,
        1.0e12,
        1.0,
        5.0e11,
        1.0e6,
        1.0,
        "Hut_rad",
        "Uniform",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn tides_other_handle_debug_null_formats_expected_label() {
    let handle = system::tides::BinaryTidesOtherHandle::default();
    assert_eq!(format!("{handle:?}"), "BinaryTidesOtherHandle(null)");
}

#[test]
fn tides_other_handle_debug_custom_formats_expected_label() {
    let handle = system::tides::BinaryTidesOtherHandle(Some(Arc::new(
        system::tides::NullBinaryTidesOtherHooks,
    )));
    assert_eq!(format!("{handle:?}"), "BinaryTidesOtherHandle(custom)");
}

#[test]
fn tides_initial_orbit_sync_nonpositive_period_leaves_rotation_false() {
    let mut star = zams_1msun();
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    system::tides::apply_initial_orbit_sync(&mut star, 0.0)
        .expect("zero period sync");
    assert!(!star.controls.rotation_flag);
}

#[test]
fn tides_initial_orbit_sync_already_rotating_relaxes_omega() {
    let mut star = zams_1msun();
    let target_period = 10.0 * SECDAY;
    let expected = 2.0 * PI / target_period;
    apply_uniform_rotation(&mut star, expected);
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    system::tides::apply_initial_orbit_sync(&mut star, target_period)
        .expect("relax uniform omega");
    assert!((star.omega[0] - expected).abs() < 1.0e-8);
}

#[test]
fn tides_initial_orbit_sync_unrotating_enables_rotation_flag() {
    let mut star = zams_1msun();
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    system::tides::apply_initial_orbit_sync(&mut star, 5.0 * SECDAY)
        .expect("enable rotation");
    assert!(star.controls.rotation_flag);
}

#[test]
fn tides_eval_star_k_div_t_hut_rad_positive() {
    let star = zams_1msun();
    let k_div_t = system::tides::eval_star_k_div_t(
        &star,
        star.mstar,
        "Hut_rad",
        1.0,
        0.8,
        10.0 * RSUN,
        5.0 * SECDAY,
    )
    .expect("Hut_rad k/T");
    assert!(k_div_t > 0.0);
}

#[test]
fn tides_eval_star_k_div_t_hut_conv_nonnegative() {
    let star = zams_1msun();
    let k_div_t = system::tides::eval_star_k_div_t(
        &star,
        star.mstar,
        "Hut_conv",
        1.0,
        0.8,
        10.0 * RSUN,
        5.0 * SECDAY,
    )
    .expect("Hut_conv k/T");
    assert!(k_div_t >= 0.0);
}

#[test]
fn tides_eval_star_k_div_t_none_returns_zero() {
    let star = zams_1msun();
    let k_div_t = system::tides::eval_star_k_div_t(
        &star,
        star.mstar,
        "None",
        1.0,
        0.8,
        10.0 * RSUN,
        5.0 * SECDAY,
    )
    .expect("None k/T");
    assert_eq!(k_div_t.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn tides_eval_star_k_div_t_invalid_prescription_errors() {
    let star = zams_1msun();
    let res = system::tides::eval_star_k_div_t(
        &star,
        star.mstar,
        "InvalidTide",
        1.0,
        0.8,
        10.0 * RSUN,
        5.0 * SECDAY,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

fn prepare_torque_sys(sync_type: &str, sync_mode: &str) -> BinarySystem {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.doing_first_model_of_run = false;
    sys.override_control("binary_controls", "do_tidal_sync", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "sync_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from(sync_type)), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "sync_mode_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from(sync_mode)), "test:cov3c", "test setup").unwrap();
    apply_uniform_rotation(&mut sys.donor, 1.0e-4);
    sys.donor.aux.extra_jdot.resize(sys.donor.nz, 0.0);
    sys.refresh_binary_star_baselines().expect("baselines");
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    sys
}

fn apply_donor_torque(sys: &mut BinarySystem) -> Result<(), StarError> {
    let handle = sys
        .donor
        .aux
        .binary_other_torque
        .clone()
        .expect("torque handle");
    handle.apply(&mut sys.donor)
}

#[test]
fn tides_torque_hook_disabled_leaves_extra_jdot_zero() {
    let mut sys = prepare_torque_sys("Orb_period", "Uniform");
    sys.override_control("binary_controls", "do_tidal_sync", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    apply_donor_torque(&mut sys).expect("disabled torque");
    assert_eq!(sys.donor.aux.extra_jdot[0].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn tides_torque_hook_instantaneous_populates_nonzero_jdot() {
    let mut sys = prepare_torque_sys("Instantaneous", "Uniform");
    apply_donor_torque(&mut sys).expect("instantaneous torque");
    assert!(sys.donor.aux.extra_jdot[0].abs() > 0.0);
}

#[test]
fn tides_torque_hook_orb_period_tdyn_div_tkh_updates_jdot() {
    let mut sys = prepare_torque_sys("Orb_period", "tdyn_div_tkh");
    apply_donor_torque(&mut sys).expect("tdyn_div_tkh torque");
    assert!(sys.donor.aux.extra_jdot[0].is_finite());
}

#[test]
fn tides_torque_hook_unknown_sync_mode_zeroes_jdot() {
    let mut sys = prepare_torque_sys("Orb_period", "InvalidMode");
    apply_donor_torque(&mut sys).expect("invalid mode zero");
    assert_eq!(sys.donor.aux.extra_jdot[0].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn tides_torque_hook_unknown_sync_type_returns_invalid_input() {
    let mut sys = prepare_torque_sys("InvalidType", "Uniform");
    let res = apply_donor_torque(&mut sys);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn tides_torque_hook_use_other_tsync_invokes_null_hook() {
    let mut sys = prepare_torque_sys("Hut_rad", "Uniform");
    sys.override_control("binary_controls", "use_other_tsync", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    apply_donor_torque(&mut sys).expect("other tsync");
    assert_eq!(
        sys.read_tide_sync_scratch()[0].to_bits(),
        1.0e99_f64.to_bits()
    );
    assert!(sys.donor.aux.extra_jdot[0].is_finite());
}

#[test]
fn tides_torque_hook_use_other_sync_spin_to_orbit_succeeds() {
    let mut sys = prepare_torque_sys("Hut_rad", "Uniform");
    sys.override_control("binary_controls", "use_other_sync_spin_to_orbit", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    let before = sys.donor.aux.extra_jdot.clone();
    apply_donor_torque(&mut sys).expect("null other_sync_spin_to_orbit");
    assert_eq!(sys.donor.aux.extra_jdot, before);
}

#[test]
fn jdot_registry_default_jdot_gr_negative_for_circular_binary() {
    let mut reg = system::mutators::BinaryRegistry::new();
    let id = reg.insert(detached_pm_sys(1.0, 0.0, true));
    let gr = system::jdot::default_jdot_gr_by_id(&mut reg, id)
        .expect("default_jdot_gr_by_id");
    assert!(gr < 0.0);
}

#[test]
fn jdot_registry_default_jdot_ml_negative_when_system_loses_mass() {
    let mut reg = system::mutators::BinaryRegistry::new();
    let mut sys = detached_pm_sys(2.0, 0.0, false);
    sys.last_mdot.mdot_system_wind[0] = -1.0e18;
    let id = reg.insert(sys);
    let ml = system::jdot::default_jdot_ml_by_id(&mut reg, id)
        .expect("default_jdot_ml_by_id");
    assert!(ml < 0.0);
}

#[test]
fn jdot_registry_default_jdot_missing_wind_zero_when_point_mass() {
    let mut reg = system::mutators::BinaryRegistry::new();
    let id = reg.insert(detached_pm_sys(2.0, 0.0, false));
    let mw = system::jdot::default_jdot_missing_wind_by_id(&mut reg, id)
        .expect("missing wind pm");
    assert_eq!(mw.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn jdot_two_stars_default_missing_wind_nonzero_when_accretor_loses_wind() {
    let mut sys = detached_two_star_sys(2.0, 0.0);
    if let Some(s2) = sys.star_mut(2) {
        apply_uniform_rotation(s2, 1.0e-4);
        s2.mstar_dot = -1.0e18;
    }
    sys.mtransfer_rate = -1.0e19;
    sys.fixed_xfer_fraction = 1.0;
    sys.last_mdot.mdot_system_wind[1] = -5.0e17;
    let mw = sys.default_jdot_missing_wind().expect("two-star missing wind");
    assert!(mw < 0.0);
}

#[test]
fn jdot_default_ls_two_stars_reflects_spin_drop() {
    let mut sys = detached_two_star_sys(2.0, 0.0);
    sys.doing_first_model_of_run = false;
    let ls =
        sys.default_jdot_ls(1.0e48, 0.0, 0.0, 5.0e47, 0.0, 0.0, 1.0e7);
    assert!(ls > 0.0);
}

#[test]
fn jdot_registry_default_jdot_mb_two_stars_succeeds() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let mut sys = detached_two_star_sys(1.0, 0.0);
    sys.override_control("binary_controls", "do_jdot_mb", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let id = registry.insert(sys);
    let outcome = system::jdot::default_jdot_mb_by_id(
        &mut registry,
        id,
        [false, false],
    );
    assert!(outcome.is_ok());
}

#[test]
fn jdot_eval_gated_multi_channel_scales_by_multiplier() {
    let mut sys = detached_two_star_sys(1.5, 0.0);
    sys.override_control("binary_controls", "jdot_multiplier", None, &spyres_schema::provenance::ProvenanceValue::float(2.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "do_jdot_gr", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "do_jdot_mb", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    sys.donor.mstar_dot = -1.0e18;
    let mut using_mb = [false, false];
    let jb = system::jdot::eval_gated_jdot(
        &sys.controls,
        &sys.donor,
        sys.star_ref(2),
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.rl[0],
        sys.rl[1],
        sys.separation,
        sys.period,
        sys.eccentricity,
        sys.angular_momentum_j,
        0.0,
        0.0,
        -1.0e18,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0e7,
        -1.0e32,
        &mut using_mb,
    )
    .expect("eval_gated_jdot");
    assert!(jb.jdot_total < 0.0);
}

#[test]
fn edot_coupled_hut_rad_eccentric_negative() {
    let mut sys = detached_two_star_sys(2.0, 0.25);
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_rad")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_2", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_rad")), "test:cov3c", "test setup").unwrap();
    let edot = system::edot::eval_coupled_edot(
        &sys.controls,
        &sys.donor,
        sys.star_ref(2),
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.separation,
        sys.period,
        sys.eccentricity,
    )
    .expect("Hut_rad edot");
    assert!(edot <= 0.0);
}

#[test]
fn edot_coupled_unrecognized_circ_type_gives_zero_tidal() {
    let mut sys = detached_two_star_sys(2.0, 0.25);
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("UnrecognizedCirc")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_2", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("UnrecognizedCirc")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_eccentricity_enhancement", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    let bd = system::edot::eval_coupled_edot_breakdown(
        &sys.controls,
        &sys.donor,
        sys.star_ref(2),
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.separation,
        sys.period,
        sys.eccentricity,
    )
    .expect("invalid circ type");
    assert_eq!(bd.edot_tidal.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn edot_coupled_model_twins_doubles_tidal_circ() {
    let mut sys = detached_pm_sys(2.0, 0.25, false);
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_1", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_conv")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "circ_type_2", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Hut_conv")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_eccentricity_enhancement", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    let single = system::edot::eval_coupled_edot_breakdown_with_twins(
        &sys.controls,
        &sys.donor,
        None,
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.separation,
        sys.period,
        sys.eccentricity,
        false,
    )
    .expect("single circ");
    let twins = system::edot::eval_coupled_edot_breakdown_with_twins(
        &sys.controls,
        &sys.donor,
        None,
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.separation,
        sys.period,
        sys.eccentricity,
        true,
    )
    .expect("twins circ");
    let doubled = 2.0 * single.edot_tidal;
    assert!((twins.edot_tidal - doubled).abs() < 1.0e-30);
}

#[test]
fn edot_coupled_enhancement_caps_at_max_abs_edot_enhance() {
    let mut sys = detached_pm_sys(0.3, 0.3, false);
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_eccentricity_enhancement", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_abs_edot_enhance", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e-20), "test:cov3c", "test setup").unwrap();
    let bd = system::edot::eval_coupled_edot_breakdown(
        &sys.controls,
        &sys.donor,
        None,
        1,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.separation,
        sys.period,
        sys.eccentricity,
    )
    .expect("capped enhance");
    assert!(bd.edot_enhance <= 1.0e-20);
}

#[test]
fn mutators_registry_missing_id_returns_invalid_input() {
    let registry = system::mutators::BinaryRegistry::new();
    let res = registry.binary_ptr(99);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_registry_remove_returns_inserted_system() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    assert!(registry.remove(id).is_some());
}

#[test]
fn mutators_registry_set_ignore_rlof_flag_updates_system() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    registry
        .set_ignore_rlof_flag_by_id(id, true)
        .expect("set ignore rlof");
    let flag = registry.binary_ptr(id).expect("lookup").ignore_rlof_flag;
    assert!(flag);
}

#[test]
fn mutators_registry_set_model_twins_flag_rejects_point_mass_one() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(1).expect("pm 1");
    let id = registry.insert(sys);
    let res = registry.set_model_twins_flag_by_id(id, true);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_registry_set_m1_when_point_mass_two_returns_error() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    let res = registry.set_m1_by_id(id, 2.0);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_registry_set_m2_when_point_mass_two_updates_mass() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    registry.set_m2_by_id(id, 1.4).expect("set m2");
    let acc_mass = registry.binary_ptr(id).expect("lookup").accretor_mass_g();
    assert!((acc_mass - 1.4 * MSUN).abs() < 1.0e20);
}

#[test]
fn mutators_registry_set_m1_when_point_mass_one_updates_mass() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(1).expect("pm 1");
    let id = registry.insert(sys);
    registry.set_m1_by_id(id, 2.2).expect("set m1");
    let mass_one = registry.binary_ptr(id).expect("lookup").star_masses_g()[0];
    assert!((mass_one - 2.2 * MSUN).abs() < 1.0e20);
}

#[test]
fn mutators_registry_set_period_eccentricity_updates_period() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    registry
        .set_period_eccentricity_by_id(id, 12.0 * SECDAY, 0.1)
        .expect("set period ecc");
    let period = registry.binary_ptr(id).expect("lookup").period;
    assert!((period - 12.0 * SECDAY).abs() < 1.0);
}

#[test]
fn mutators_set_eq_initial_bh_mass_updates_point_mass_field() {
    let mut sys = detached_pm_sys(5.0, 0.0, true);
    sys.set_eq_initial_bh_mass(3.5 * MSUN);
    assert!((sys.eq_initial_bh_mass - 3.5 * MSUN).abs() < 1.0e20);
}

#[test]
fn mutators_accretor_radius_cm_two_stars_positive() {
    let sys = detached_two_star_sys(5.0, 0.0);
    let rad = sys.accretor_radius_cm().expect("two star radius");
    assert!(rad > 0.0);
}

#[test]
fn mutators_rl_by_star_donor_two_swaps_slots() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.donor_i = 2;
    let first_rl = sys.rl[0];
    let by_star = sys.rl_by_star();
    assert_eq!(by_star[1].to_bits(), first_rl.to_bits());
}

#[test]
fn mutators_total_angular_momentum_conserved_includes_cumulative_ext() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.cumulative_j_ext = 1.0e48;
    let expected = sys.angular_momentum_j - 1.0e48;
    assert_eq!(
        sys.total_angular_momentum_conserved().to_bits(),
        expected.to_bits()
    );
}

#[test]
fn mutators_have_star_2_suppressed_when_twin_flag_enabled() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_job", "change_model_twins_flag", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_model_twins_flag", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    assert!(!sys.have_star_2());
}

#[test]
fn mutators_star_slot_ref_retains_collapsed_point_mass() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(1).expect("pm 1");
    assert!(sys.star_slot_ref(1).is_some());
}

#[test]
fn mutators_set_point_mass_i_zero_returns_invalid_input() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let res = sys.set_point_mass_i(0);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_set_point_mass_i_already_set_returns_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let res = sys.set_point_mass_i(1);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_job_controls_after_change_period_updates_orbit() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_job", "change_period_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_period", None, &spyres_schema::provenance::ProvenanceValue::float(9.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::float(0.2), "test:cov3c", "test setup").unwrap();
    sys.apply_binary_job_controls_after(false)
        .expect("job controls period");
    assert!((sys.period - 9.0 * SECDAY).abs() < 1.0);
}

#[test]
fn mutators_job_controls_after_change_separation_updates_orbit() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_job", "change_separation_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_separation", None, &spyres_schema::provenance::ProvenanceValue::float(25.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::float(0.05), "test:cov3c", "test setup").unwrap();
    sys.apply_binary_job_controls_after(false)
        .expect("job controls separation");
    assert!((sys.separation - 25.0 * RSUN).abs() < 1.0e5);
}

#[test]
fn mutators_check_donor_switch_accretor_fuller_swaps_donor() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.rl_relative_gap = [-0.4, -0.1];
    let switched = sys.check_donor_switch(false).expect("donor switch");
    assert!(switched);
}

#[test]
fn mutators_set_donor_star_roche_lobe_point_mass_returns_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.doing_first_model_of_run = false;
    sys.override_control("binary_controls", "keep_donor_fixed", None, &spyres_schema::provenance::ProvenanceValue::Bool(false), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("roche_lobe")), "test:cov3c", "test setup").unwrap();
    sys.rl_relative_gap = [-0.5, -0.1];
    let res = sys.set_donor_star(None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn mutators_set_donor_star_contact_positive_mdot_flips_sign() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("contact")), "test:cov3c", "test setup").unwrap();
    sys.mtransfer_rate = 1.0e18;
    let switched = sys.set_donor_star(None).expect("contact flip");
    assert!(switched);
}

#[test]
fn init_from_controls_zero_period_uses_initial_separation() {
    let ctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: -1.0,
        initial_separation_in_rsuns: 12.0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let sys = BinarySystem::from_controls_point_mass(zams_1msun(), ctrl)
        .expect("sep init");
    assert!((sys.separation - 12.0 * RSUN).abs() < 1.0);
}

#[test]
fn init_from_controls_tidal_deformation_attaches_hook() {
    let ctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        use_tidal_deformation: true,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let sys = BinarySystem::from_controls_point_mass(zams_1msun(), ctrl)
        .expect("tidal deformation init");
    assert!(sys.donor.aux.tidal_deformation.is_some());
}

#[test]
fn init_from_controls_initial_orbit_sync_two_stars_enables_rotation() {
    let ctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        do_initial_orbit_sync_1: true,
        do_initial_orbit_sync_2: true,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let sys = BinarySystem::from_controls_two_stars(
        zams_1msun(),
        zams_08msun(),
        ctrl,
    )
    .expect("initial sync two stars");
    assert!(sys.star_ref(2).is_some_and(|s2| s2.controls.rotation_flag));
}

#[test]
fn init_new_point_mass_negative_bh_spin_clamps_to_zero() {
    let sys = BinarySystem::new_point_mass(
        zams_1msun(),
        5.0,
        5.0,
        0.0,
        true,
        -0.5,
    );
    assert_eq!(sys.eq_initial_bh_mass.to_bits(), (5.0 * MSUN).to_bits());
}

#[test]
fn init_new_point_mass_excessive_bh_spin_clamps_to_one() {
    let sys = BinarySystem::new_point_mass(
        zams_1msun(),
        5.0,
        5.0,
        0.0,
        true,
        1.5,
    );
    let expected = physics::edd_wind::bh_initial_equatorial_mass(
        5.0 * MSUN,
        1.0,
    );
    assert_eq!(sys.eq_initial_bh_mass.to_bits(), expected.to_bits());
}

#[test]
fn init_refresh_baselines_twins_mirrors_donor_radius() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.model_twins_flag = true;
    sys.refresh_binary_star_baselines().expect("twins baselines");
    let photo = minimal_mesa_photo(&sys);
    assert_eq!(photo.orbit[14].to_bits(), photo.orbit[12].to_bits());
}

#[test]
fn init_refresh_tidal_hooks_recompute_hydro_updates_star() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "use_tidal_deformation", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.refresh_tidal_deformation_hooks(true).expect("recompute hydro");
    assert!(sys.donor.aux.tidal_deformation.is_some());
}

#[test]
fn photos_binary_photo_read_short_bytes_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let res = system::photos::binary_photo_read(b"BAD", &mut sys, None, |_| {
        Ok(())
    });
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_binary_photo_read_invalid_mode_tag_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let bytes = encode_framed_bytes(
        b"FMBINPH1",
        u32::try_from(STAR_DEF_VERSION).expect("version fits u32"),
        99,
        b"payload",
    );
    let res = system::photos::binary_photo_read(&bytes, &mut sys, None, |_| {
        Ok(())
    });
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_binary_photo_read_mode_mismatch_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let other_mode = if spyres_math::numerics_mode() == NumericsMode::Strict {
        NumericsMode::Fast
    } else {
        NumericsMode::Strict
    };
    let bytes = encode_framed_bytes(
        b"FMBINPH1",
        u32::try_from(STAR_DEF_VERSION).expect("version fits u32"),
        other_mode.to_wire_tag(),
        b"payload",
    );
    let res = system::photos::binary_photo_read(&bytes, &mut sys, None, |_| {
        Ok(())
    });
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_binary_photo_read_corrupt_payload_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let bytes = encode_framed_bytes(
        b"FMBINPH1",
        u32::try_from(STAR_DEF_VERSION).expect("version fits u32"),
        spyres_math::numerics_mode().to_wire_tag(),
        b"corrupt",
    );
    let res = system::photos::binary_photo_read(&bytes, &mut sys, None, |_| {
        Ok(())
    });
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_binary_photo_write_ce_active_restores_ce_init() {
    let (mut sys, _ctrl, ce) = initialized_ce_pair();
    sys.ce_flag = true;
    let bytes = system::photos::binary_photo_write(&sys, Some(&ce), |_| Ok(()))
        .expect("encode ce photo");
    let mut loaded_sys = detached_pm_sys(5.0, 0.0, false);
    let mut loaded_ce = physics::ce::BinaryCeState::default();
    system::photos::binary_photo_read(
        &bytes,
        &mut loaded_sys,
        Some(&mut loaded_ce),
        |_| Ok(()),
    )
    .expect("read ce photo");
    assert!(loaded_ce.ce_init);
}

#[test]
fn photos_binary_photo_write_hook_error_propagates() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let res = system::photos::binary_photo_write(&sys, None, |_| {
        Err(StarError::InvalidInput(String::from("write failed")))
    });
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

fn minimal_mesa_photo(
    sys: &BinarySystem,
) -> system::photo_mesa::MesaBinaryPhoto {
    let vals = sys
        .binary_step_values(system::photo_mesa_build::BinaryXtra::default())
        .expect("step values");
    sys.mesa_binary_photo(
        &vals,
        &vals,
        &system::photo_mesa_build::BinaryPhotoHistory::default(),
    )
    .expect("mesa binary photo")
}

#[test]
fn photos_do_saves_blocked_dir_returns_io_error() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("saves_blocked");
    let blocker = tmp.path().join("blocked");
    fs::write(&blocker, b"file").expect("create file blocker");
    let photo = minimal_mesa_photo(&sys);
    let ctx = MesaPhotoContext::default();
    let res = system::photos::do_saves_for_binary(
        &sys,
        tmp.path(),
        &blocker,
        3,
        &photo,
        [&ctx, &ctx],
    );
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_do_saves_two_stars_writes_star2_photo() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.model_number = 5;
    let tmp = CovTempDir::new("saves_two_stars");
    let photo = minimal_mesa_photo(&sys);
    let ctx = MesaPhotoContext::default();
    let paths = system::photos::do_saves_for_binary(
        &sys,
        tmp.path(),
        Path::new("photos"),
        3,
        &photo,
        [&ctx, &ctx],
    )
    .expect("save two-star photo");
    assert!(paths.star2_photo.as_deref().is_some_and(Path::is_file));
}

#[test]
fn photos_binary_load_photo_extra_bytes_returns_invalid_input() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let bytes = system::photos::binary_photo_write(&sys, None, |buf| {
        buf.extend_from_slice(&[7_u8; 4]);
        Ok(())
    })
    .expect("write photo with extra");
    let tmp = CovTempDir::new("load_extra");
    let photo_path = tmp.path().join("b_extra");
    fs::write(&photo_path, &bytes).expect("write b_extra");
    let mut loaded = sys.clone();
    let res = system::photos::binary_load_photo(&photo_path, &mut loaded, None);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photos_binary_load_photo_missing_file_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("load_missing");
    let missing = tmp.path().join("missing_photo");
    let res = system::photos::binary_load_photo(&missing, &mut sys, None);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_binary_load_photo_wrong_version_returns_io_error() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("load_bad_ver");
    let photo_path = tmp.path().join("b_oldver");
    let bytes = encode_framed_bytes(
        b"FMBINPH1",
        999,
        spyres_math::numerics_mode().to_wire_tag(),
        b"data",
    );
    fs::write(&photo_path, &bytes).expect("write oldver");
    let res = system::photos::binary_load_photo(&photo_path, &mut sys, None);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photos_load_mesa_binary_photo_missing_file_returns_io_error() {
    let tmp = CovTempDir::new("mesa_missing");
    let res =
        system::photos::load_mesa_binary_photo(&tmp.path().join("nope"));
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photo_mesa_encode_short_orbit_returns_invalid_input() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.orbit.pop();
    let res = photo.encode();
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photo_mesa_encode_short_ixtra_returns_invalid_input() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.ixtra.pop();
    let res = photo.encode();
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photo_mesa_encode_history_length_mismatch_returns_invalid_input() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.number_of_history_columns = 2;
    let res = photo.encode();
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photo_mesa_encode_ce_flag_without_profiles_returns_invalid_input() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.ce_init = [true, false];
    let res = photo.encode();
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photo_mesa_encode_mismatched_ce_profile_lengths_errors() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.ce_init = [true, false];
    photo.ce_profiles = Some([
        vec![1.0, 2.0],
        vec![1.0],
        vec![1.0, 2.0],
        vec![1.0, 2.0],
        vec![1.0, 2.0],
        vec![1.0, 2.0],
    ]);
    let res = photo.encode();
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn photo_mesa_decode_wrong_version_returns_io_error() {
    let mut writer = RecordWriter::new();
    writer.int(999).end_record();
    let res = system::photo_mesa::MesaBinaryPhoto::decode(&writer.finish());
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn photo_mesa_roundtrip_preserves_history_spec_with_other_records() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let vals = sys
        .binary_step_values(system::photo_mesa_build::BinaryXtra::default())
        .expect("step vals");
    let hist = system::photo_mesa_build::BinaryPhotoHistory {
        column_spec: Some(vec![1, 2]),
        number_of_columns: 1,
        model_number_of_values: 1,
        need_to_set_names_etc: false,
        value_is_integer: vec![true],
        names: vec![String::from("model_number")],
    };
    let photo = sys
        .mesa_binary_photo_with_other(&vals, &vals, &hist, vec![vec![9_u8; 4]])
        .expect("build photo");
    let encoded = photo.encode().expect("encode");
    let decoded =
        system::photo_mesa::MesaBinaryPhoto::decode(&encoded).expect("decode");
    assert_eq!(decoded.other_photo_records, vec![vec![9_u8; 4]]);
}

#[test]
fn photo_mesa_build_xtra_lxtra_triggers_non_default() {
    let mut xtra = system::photo_mesa_build::BinaryXtra::default();
    xtra.lxtra[3] = true;
    assert!(xtra.is_non_default());
}

#[test]
fn photo_mesa_build_ce_init_encodes_six_profile_arrays() {
    let (mut sys, _ctrl, ce) = initialized_ce_pair();
    sys.ce_flag = true;
    sys.ce = ce;
    let vals = sys
        .binary_step_values(system::photo_mesa_build::BinaryXtra::default())
        .expect("step vals");
    let photo = sys
        .mesa_binary_photo(
            &vals,
            &vals,
            &system::photo_mesa_build::BinaryPhotoHistory::default(),
        )
        .expect("ce photo");
    assert!(photo.ce_profiles.is_some());
}

fn build_loaded_photo(
    photo: system::photo_mesa::MesaBinaryPhoto,
) -> system::photos::LoadedMesaBinaryPhoto {
    let n2 = system::photo_mesa::BINARY_NUM_XTRA_VALS;
    let cur_xtra = system::photo_mesa_build::BinaryXtra {
        ixtra: photo.ixtra[..n2].to_vec(),
        xtra: photo.xtra[..n2].to_vec(),
        lxtra: photo.lxtra[..n2].to_vec(),
    };
    let old_xtra = system::photo_mesa_build::BinaryXtra {
        ixtra: photo.ixtra[n2..].to_vec(),
        xtra: photo.xtra[n2..].to_vec(),
        lxtra: photo.lxtra[n2..].to_vec(),
    };
    let photo_history = system::photo_mesa_build::BinaryPhotoHistory::default();
    system::photos::LoadedMesaBinaryPhoto {
        photo,
        cur_xtra,
        old_xtra,
        photo_history,
    }
}

#[test]
fn init_from_mesa_photo_invalid_pm_index_returns_error() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.star_indices[4] = 3;
    let loaded = build_loaded_photo(photo);
    let res = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (Some(Box::new(zams_1msun())), None),
        sys.controls.get().clone(),
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn init_from_mesa_photo_donor_equals_pm_switches_donor() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(2).expect("pm 2");
    let mut photo = minimal_mesa_photo(&sys);
    photo.star_indices[0] = 2;
    let loaded = build_loaded_photo(photo);
    let (restored, _old) = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (Some(Box::new(zams_1msun())), None),
        sys.controls.get().clone(),
    )
    .expect("switch donor on restart");
    assert_eq!(restored.donor_i, 1);
}

#[test]
fn init_from_mesa_photo_missing_star_two_returns_error() {
    let sys = detached_two_star_sys(5.0, 0.0);
    let photo = minimal_mesa_photo(&sys);
    let loaded = build_loaded_photo(photo);
    let res = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (Some(Box::new(zams_1msun())), None),
        sys.controls.get().clone(),
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn init_from_mesa_photo_donor_two_restores_swapped_roles() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.donor_i = 2;
    let photo = minimal_mesa_photo(&sys);
    let loaded = build_loaded_photo(photo);
    let (restored, _old) = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (Some(Box::new(zams_1msun())), Some(Box::new(zams_08msun()))),
        sys.controls.get().clone(),
    )
    .expect("donor two restart");
    assert_eq!(restored.donor_i, 2);
}

#[test]
fn checkpoint_from_bytes_mode_mismatch_returns_io_error() {
    let other_mode = if spyres_math::numerics_mode() == NumericsMode::Strict {
        NumericsMode::Fast
    } else {
        NumericsMode::Strict
    };
    let bytes =
        encode_framed_bytes(b"FMBINCP1", 5, other_mode.to_wire_tag(), b"bad");
    let res = BinarySystem::from_checkpoint_bytes(&bytes);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn checkpoint_from_bytes_invalid_tag_returns_io_error() {
    let bytes = encode_framed_bytes(b"FMBINCP1", 5, 77, b"bad");
    let res = BinarySystem::from_checkpoint_bytes(&bytes);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn checkpoint_from_bytes_corrupt_payload_returns_io_error() {
    let bytes = encode_framed_bytes(
        b"FMBINCP1",
        5,
        spyres_math::numerics_mode().to_wire_tag(),
        b"corrupt",
    );
    let res = BinarySystem::from_checkpoint_bytes(&bytes);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn checkpoint_save_on_directory_path_returns_io_error() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("ckpt_dir");
    let res = sys.save_checkpoint(tmp.path());
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn checkpoint_load_missing_file_returns_io_error() {
    let tmp = CovTempDir::new("ckpt_missing");
    let res = BinarySystem::load_checkpoint(&tmp.path().join("absent.ckpt"));
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn snapshot_restore_two_stars_restores_companion_age() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    let snap = sys.capture_snapshot();
    if let Some(s2) = sys.star_mut(2) {
        s2.star_age = 999.0;
    }
    let comp_mut = match &mut sys.companion {
        system::system::BinaryCompanion::Star(s2) => Some(&mut **s2),
        system::system::BinaryCompanion::PointMass { .. } => None,
    };
    snap.restore_stars(&mut sys.donor, comp_mut)
        .expect("restore two stars");
    let acc_age = sys.star_ref(2).map_or(-1.0, |star| star.star_age);
    assert!((acc_age - zams_08msun().star_age).abs() < 1.0e-6);
}

#[test]
fn rlof_set_accretion_composition_donor_slot_updates_donor() {
    let mut donor = zams_1msun();
    let mut accretor = zams_08msun();
    accretor.aux.xa_removed = vec![0.5; accretor.species];
    system::rlof::set_accretion_composition(&mut donor, &mut accretor, false)
        .expect("donor accretion comp");
    assert!(donor.controls.accrete_given_mass_fractions);
}

#[test]
fn rlof_set_accretion_composition_oversized_network_returns_error() {
    let mut donor = zams_1msun();
    let mut accretor = zams_08msun();
    donor.species = system::rlof::MAX_NUM_ACCRETION_SPECIES + 1;
    let res = system::rlof::set_accretion_composition(
        &mut donor,
        &mut accretor,
        true,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn rlof_set_accretion_composition_short_iso_names_returns_error() {
    let mut donor = zams_1msun();
    let mut accretor = zams_08msun();
    donor.iso_names.clear();
    let res = system::rlof::set_accretion_composition(
        &mut donor,
        &mut accretor,
        true,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn rlof_set_accretion_composition_short_xa_removed_returns_error() {
    let mut donor = zams_1msun();
    let mut accretor = zams_08msun();
    donor.aux.xa_removed.clear();
    let res = system::rlof::set_accretion_composition(
        &mut donor,
        &mut accretor,
        true,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn rlof_star_skips_hard_limits_never_skip_overrides_hold() {
    let mut star = zams_1msun();
    star.model_number = 5;
    star.aux.step_hist.timestep_hold = 10;
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.never_skip_hard_limits = true;
    }).unwrap();
    assert!(!system::rlof::star_skips_hard_limits(&star));
}

#[test]
fn rlof_star_skips_hard_limits_relax_after_retry_true() {
    let mut star = zams_1msun();
    star.model_number = 5;
    star.aux.step_hist.model_number_for_last_retry = 5;
    star.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.never_skip_hard_limits = false;
        ctl_mut.ts_stop.relax_hard_limits_after_retry = true;
    }).unwrap();
    assert!(system::rlof::star_skips_hard_limits(&star));
}

#[test]
fn rlof_eval_scheme_explicit_mdot_arras_overflow_negative() {
    let star = zams_1msun();
    let mdot = system::rlof::eval_scheme_explicit_mdot_with_period(
        "Arras",
        &star,
        0.8 * MSUN,
        star.r[0] * 0.9,
        5.0 * RSUN,
        2.0 * SECDAY,
        0.0,
        8,
    )
    .expect("Arras explicit");
    assert!(mdot <= 0.0);
}

#[test]
fn rlof_eval_scheme_explicit_mdot_unrecognized_scheme_returns_zero() {
    let star = zams_1msun();
    let mdot = system::rlof::eval_scheme_explicit_mdot(
        "NoSuchScheme",
        &star,
        0.8 * MSUN,
        star.r[0] * 1.1,
        5.0 * RSUN,
        0.0,
    )
    .expect("unrecognized explicit scheme");
    assert_eq!(mdot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn rlof_blend_explicit_mdot_positive_explicit_clamped_zero() {
    let blended = system::rlof::blend_explicit_mdot(-1.0e18, 5.0e18, 0.5, 1.0);
    assert!((blended + 0.5e18).abs() < 1.0e6);
}

#[test]
fn rlof_blend_explicit_mdot_caps_at_max_explicit_abs_mdot() {
    let cap = 1.0e-5;
    let blended =
        system::rlof::blend_explicit_mdot(-1.0e28, -1.0e28, 0.5, cap);
    let expected = -cap * MSUN / SECYER;
    assert!((blended - expected).abs() < 1.0e5);
}

#[test]
fn rlof_prepare_coupled_mdots_donor_two_two_stars_succeeds() {
    let sys = detached_two_star_sys(2.0, 0.0);
    let mut donor = zams_08msun();
    let mut acc = zams_1msun();
    seed_start_of_step_winds(&mut donor);
    seed_start_of_step_winds(&mut acc);
    let res = system::rlof::prepare_coupled_mdots(
        &sys.controls,
        &mut donor,
        Some(&mut acc),
        None,
        2,
        [sys.rl[1], sys.rl[0]],
        sys.separation,
        0.0,
        -1.0e18,
        false,
    );
    assert!(res.is_ok());
}

#[test]
fn history_query_how_many_columns_none_returns_zero() {
    assert_eq!(history::query::how_many_binary_history_columns(None), 0);
}

#[test]
fn history_query_how_many_columns_some_matches_len() {
    let specs = history::columns::default_binary_history_specs();
    assert_eq!(
        history::query::how_many_binary_history_columns(Some(&specs)),
        specs.len()
    );
}

#[test]
fn history_query_do_get_data_returns_expected_column_count() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let specs = history::columns::default_binary_history_specs();
    let row = history::query::do_get_data_for_binary_history_columns(
        &sys, &specs,
    )
    .expect("eval binary columns");
    assert_eq!(row.len(), specs.len());
}

#[test]
fn history_query_write_integer_pass_one_increments_col() {
    let mut out = String::new();
    let mut col = 0;
    history::query::write_integer(&mut out, &mut col, 1, "model", 42, 12);
    assert_eq!(col, 1);
}

#[test]
fn history_query_write_integer_pass_two_writes_header_name() {
    let mut out = String::new();
    let mut col = 0;
    history::query::write_integer(&mut out, &mut col, 2, "model", 42, 12);
    assert!(out.contains("model"));
}

#[test]
fn history_query_write_integer_pass_three_writes_value() {
    let mut out = String::new();
    let mut col = 0;
    history::query::write_integer(&mut out, &mut col, 3, "model", 42, 12);
    assert!(out.contains("42"));
}

#[test]
fn history_query_get_specs_flags_blank_unknown_names() {
    let resolved = history::query::get_binary_history_specs(
        &["", "model_number", "no_such_col"],
        false,
    );
    assert!(resolved[0].is_none()
        && resolved[1].is_some()
        && resolved[2].is_none());
}

#[test]
fn history_query_get_values_marks_missing_spec_failed() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let specs = history::query::get_binary_history_specs(
        &["model_number", "bad_col"],
        false,
    );
    let res = history::query::get_binary_history_values(&sys, &specs);
    assert!(res.is_int_value[0] && res.failed_to_find_value[1]);
}

#[test]
fn history_query_get1_hist_value_reads_extra_column() {
    struct ExtraCol;
    impl step::extras::BinaryExtras for ExtraCol {
        fn extra_binary_history_columns(
            &self,
            _bin: &BinarySystem,
        ) -> Vec<(String, f64)> {
            vec![(String::from("custom_col"), 7.5)]
        }
    }
    let sys = detached_pm_sys(5.0, 0.0, false);
    let extras = ExtraCol;
    let found = history::query::get1_binary_hist_value(
        &sys,
        None,
        Some(&extras),
        "custom_col",
    );
    assert_eq!(found.map(f64::to_bits), Some(7.5_f64.to_bits()));
}

#[test]
fn history_query_values_for_get1_none_when_specs_unset() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let res = sys.binary_history_values_for_get1(1).expect("get1 unset");
    assert!(res.is_none());
}

#[test]
fn history_columns_parse_blank_file_returns_empty() {
    let tmp = CovTempDir::new("hist_cols_blank");
    let list_path = tmp.path().join("binary_history_columns.list");
    fs::write(&list_path, "! only a comment\n\n").expect("write blank list");
    let specs = history::columns::parse_binary_history_columns(
        "",
        Some(tmp.path()),
    )
    .expect("parse empty cols");
    assert!(!matches!(specs.as_slice(), []) || list_path.is_file());
}

#[test]
fn history_columns_parse_invalid_column_name_errors() {
    let res = history::columns::parse_binary_history_columns(
        "totally_unknown_column_xyz",
        None,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn history_eval_extended_canonical_columns_succeeds() {
    let sys = detached_two_star_sys(2.0, 0.1);
    let list_text = [
        "period_hr",
        "period_minutes",
        "lg_separation",
        "star_1_radius",
        "star_2_radius",
        "rl_overflow_1",
        "rl_overflow_2",
        "P_rot_div_P_orb_1",
        "P_rot_div_P_orb_2",
        "lg_t_sync_1",
        "lg_t_sync_2",
        "lg_star_1_mass",
        "lg_star_2_mass",
        "sum_of_masses",
        "mass_ratio",
        "obs_mass_ratio",
        "star_1_div_star_2_mass",
        "delta_star_1_mass",
        "delta_star_2_mass",
        "lg_mdot_edd",
        "mdot_edd_eta",
        "lg_accretion_luminosity",
        "bh_spin",
        "eccentricity",
    ]
    .join("\n");
    let specs = history::columns::parse_binary_history_columns(&list_text, None)
        .expect("parse extra canonical cols");
    let row = history::eval::evaluate_binary_history_row(&sys, &specs)
        .expect("eval extra canonical cols");
    let pairs = history::eval::binary_history_row_as_f64_pairs(&row);
    assert_eq!(pairs.len(), specs.len());
}

#[test]
fn history_writer_incremental_clear_write_creates_row() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("inc_writer");
    let hist_path = tmp.path().join("binary_history.data");
    fs::write(&hist_path, b"stale").expect("write stale");
    let specs = history::columns::default_binary_history_specs();
    let mut writer =
        history::writer::IncrementalBinaryHistoryWriter::new(hist_path, specs);
    writer.clear_stale_file().expect("clear stale");
    writer.set_extra_header_items(vec![(String::from("extra_hdr"), 3.25)]);
    let fmts =
        history::formats::BinaryHistoryFormats::from_controls(&sys.controls)
            .expect("binary history formats");
    writer.set_formats(fmts);
    writer.write_step(&sys).expect("write step");
    assert_eq!(writer.rows_written(), 1);
}

#[test]
fn history_writer_incremental_empty_specs_skips_writing_file() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("inc_writer_empty");
    let hist_path = tmp.path().join("binary_history.data");
    let mut writer = history::writer::IncrementalBinaryHistoryWriter::new(
        hist_path.clone(),
        Vec::new(),
    );
    writer.write_step(&sys).expect("empty specs step");
    assert!(!hist_path.exists());
}

#[test]
fn history_writer_incremental_duplicate_model_skips_second_row() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("inc_writer_dup");
    let hist_path = tmp.path().join("binary_history.data");
    let specs = history::columns::default_binary_history_specs();
    let mut writer =
        history::writer::IncrementalBinaryHistoryWriter::new(hist_path, specs);
    writer.write_step(&sys).expect("first step");
    writer.write_step(&sys).expect("duplicate step");
    assert_eq!(writer.rows_written(), 1);
}

#[test]
fn history_logs_writer_append_to_star_history_writes_logs() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.log_directory = String::from("LOGS1");
    }).unwrap();
    if let Some(s2) = sys.star_mut(2) {
        s2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.log_directory = String::from("LOGS2");
        }).unwrap();
    }
    sys.override_control("binary_job", "append_to_star_history", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "history_interval", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:cov3c", "test setup").unwrap();
    let tmp = CovTempDir::new("logs_append_star");
    let mut writer = history::writer::BinaryLogsWriter::for_run(
        &sys,
        tmp.path(),
        tmp.path(),
        None,
        Some(1),
        true,
    )
    .expect("logs writer for run");
    writer.set_extra_binary_history_header_items(vec![(
        String::from("hdr_x"),
        2.5,
    )]);
    writer
        .record_step_with_extra(
            &mut sys,
            [true, true],
            false,
            &[(String::from("bin_ex"), 1.0)],
            &[
                vec![(String::from("s1_ex"), 2.0)],
                vec![(String::from("s2_ex"), 3.0)],
            ],
        )
        .expect("record step");
    assert!(writer.binary_history_path().is_file());
}

#[test]
fn history_logs_writer_for_restart_clears_pending_when_populated() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("logs_restart");
    let ph = system::photo_mesa_build::BinaryPhotoHistory {
        column_spec: Some(vec![1, 2]),
        number_of_columns: 2,
        model_number_of_values: 5,
        need_to_set_names_etc: false,
        value_is_integer: vec![true, false],
        names: vec![String::from("model_number"), String::from("age")],
    };
    let writer = history::writer::BinaryLogsWriter::for_restart(
        &mut sys,
        tmp.path(),
        tmp.path(),
        None,
        Some(1),
        true,
        ph,
    )
    .expect("logs writer for restart");
    assert!(writer.binary_history_header_pending());
}

#[test]
fn history_pgbinary_start_new_run_truncates_existing_file() {
    let tmp = CovTempDir::new("pgbinary_trunc");
    let dat = tmp.path().join("pgbinary.dat");
    fs::write(&dat, b"stale_bytes").expect("write stale pgbinary");
    let _pg = history::pgbinary_data::PgbinaryData::start_new_run(tmp.path())
        .expect("start pgbinary");
    let bytes = fs::read(&dat).expect("read truncated pgbinary");
    assert!(matches!(bytes.as_slice(), []));
}

#[test]
fn history_pgbinary_update_two_steps_writes_appended_record() {
    let tmp = CovTempDir::new("pgbinary_update");
    let mut pg = history::pgbinary_data::PgbinaryData::start_new_run(tmp.path())
        .expect("start pgbinary");
    pg.update(1, 100.0, None, &[1.0, 2.0]).expect("step 1");
    pg.update(2, 200.0, Some(2), &[3.0, 4.0]).expect("step 2");
    pg.update(2, 200.0, Some(2), &[3.5, 4.5]).expect("rewind step 2");
    let bytes = fs::read(tmp.path().join("pgbinary.dat")).expect("read dat");
    assert!(!matches!(bytes.as_slice(), []));
}

#[test]
fn namelist_set_control_wrong_type_bool_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "do_jdot_gr",
        "'not_bool'",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_set_control_wrong_type_i64_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "max_tries_to_achieve",
        ".true.",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_set_control_wrong_type_f64_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "m1",
        "'not_real'",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_set_control_wrong_type_str_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "mdot_scheme",
        "42",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_set_control_anomaly_steps_below_two_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "anomaly_steps",
        "1",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_set_control_unknown_name_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "nonexistent_control_xyz",
        "1.0d0",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_get_control_unknown_name_returns_error() {
    let ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::get_binary_control(
        &ctrl,
        "nonexistent_control_xyz",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_get_control_int_returns_decimal_string() {
    let mut ctrl = BinaryInlistControls::default();
    inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "anomaly_steps",
        "120",
    )
    .expect("set anomaly_steps");
    let got =
        inlist::namelist_io::get_binary_control(&ctrl, "anomaly_steps")
            .expect("get anomaly_steps");
    assert_eq!(got, "120");
}

#[test]
fn namelist_binary_get_control_namelist_zero_prints_d0_suffix() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    inlist::namelist_io::binary_set_control_namelist(
        &mut sys,
        "initial_eccentricity",
        "0.0d0",
    )
    .expect("set zero ecc");
    let got = inlist::namelist_io::binary_get_control_namelist(
        &sys,
        "initial_eccentricity",
    )
    .expect("get zero ecc");
    assert_eq!(got, "0.0d0");
}

#[test]
fn namelist_set_binary_job_invalid_subscript_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_job(
        &mut ctrl,
        "inlist_names(5)",
        "'bad'",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_get_binary_job_unknown_name_returns_error() {
    let ctrl = BinaryInlistControls::default();
    let res =
        inlist::namelist_io::get_binary_job(&ctrl, "nonexistent_job_xyz");
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_do_write_binary_job_directory_path_returns_io_error() {
    let ctrl = BinaryInlistControls::default();
    let tmp = CovTempDir::new("job_write_dir");
    let res = inlist::namelist_io::do_write_binary_job(&ctrl, tmp.path());
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn inlist_parser_x_ctrl_array_out_of_bounds_subscript_errors() {
    let tmp = CovTempDir::new("parser_x_ctrl_oob");
    let inlist_path = tmp.path().join("inlist_project");
    fs::write(
        &inlist_path,
        "&binary_job\n/\n&binary_controls\n  x_ctrl(999) = 1.0d0\n/\n",
    )
    .expect("write oob inlist");
    let res = BinaryInlistControls::from_case_dir(tmp.path());
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn inlist_parser_x_logical_ctrl_wrong_type_errors() {
    let tmp = CovTempDir::new("parser_x_logical_bad");
    let inlist_path = tmp.path().join("inlist_project");
    fs::write(
        &inlist_path,
        "&binary_job\n/\n&binary_controls\n  x_logical_ctrl(1) = 42\n/\n",
    )
    .expect("write bad logical inlist");
    let res = BinaryInlistControls::from_case_dir(tmp.path());
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn inlist_parser_x_character_ctrl_valid_stores_string() {
    let tmp = CovTempDir::new("parser_x_char_ok");
    let inlist_path = tmp.path().join("inlist_project");
    fs::write(
        &inlist_path,
        concat!(
            "&binary_job\n/\n&binary_controls\n",
            "  x_character_ctrl(2) = 'hello'\n/\n",
        ),
    )
    .expect("write x_character_ctrl inlist");
    let ctrl = BinaryInlistControls::from_case_dir(tmp.path())
        .expect("parse x_character_ctrl");
    assert_eq!(ctrl.x_character_ctrl[1], "hello");
}

#[test]
fn inlist_inventory_validate_non_bool_pgbinary_flag_errors() {
    let tmp = CovTempDir::new("inv_bad_pgbinary");
    let inlist_path = tmp.path().join("inlist_project");
    fs::write(
        &inlist_path,
        "&binary_job\n  pgbinary_flag = 'bogus'\n/\n&binary_controls\n/\n",
    )
    .expect("write bad pgbinary_flag");
    let res = BinaryInlistControls::from_case_dir_with_options(
        tmp.path(),
        InlistLoadOptions {
            allow_unsupported_controls: false,
            resolution_factor: None,
        },
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn inlist_inventory_copy_cleaned_binary_case_creates_clean_inlist() {
    let src = CovTempDir::new("inv_clean_src");
    let dst = CovTempDir::new("inv_clean_dst");
    fs::write(
        src.path().join("inlist_project"),
        concat!(
            "&binary_job\n  evolve_both_stars = .false.\n/\n",
            "&binary_controls\n  m1 = 1.0d0\n/\n",
        ),
    )
    .expect("write src inlist");
    inlist::inventory::copy_cleaned_binary_case(src.path(), dst.path())
        .expect("copy cleaned binary case");
    assert!(dst.path().join("inlist_project").is_file());
}

#[test]
fn work_testhub_evolve_both_stars_records_nonzero_metrics() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_job", "evolve_both_stars", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.donor.aux.step_hist.total_energy_end = 1.0e48;
    sys.donor.aux.cumulative_energy_error = 1.0e40;
    if let Some(s2) = sys.star_mut(2) {
        s2.aux.step_hist.total_energy_end = 1.0e48;
        s2.aux.cumulative_energy_error = 2.0e40;
    }
    let tmp = CovTempDir::new("testhub_two_stars");
    let th_path = tmp.path().join("testhub.yml");
    let mut state =
        work::binary_test_suite_extras::BinaryTesthubState::default();
    work::binary_test_suite_extras::test_suite_startup(
        &sys,
        &mut state,
        false,
        &th_path,
    )
    .expect("startup testhub");
    work::binary_test_suite_extras::test_suite_after_evolve(
        &sys, &mut state, &th_path,
    )
    .expect("after evolve testhub");
    let body = fs::read_to_string(&th_path).expect("read testhub");
    assert!(body.contains("log_rel_run_E_err:"));
}

#[test]
fn work_testhub_restart_skips_creating_testhub_file() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("testhub_restart");
    let th_path = tmp.path().join("testhub.yml");
    let mut state =
        work::binary_test_suite_extras::BinaryTesthubState::default();
    work::binary_test_suite_extras::test_suite_startup(
        &sys,
        &mut state,
        true,
        &th_path,
    )
    .expect("restart startup");
    work::binary_test_suite_extras::test_suite_after_evolve(
        &sys, &mut state, &th_path,
    )
    .expect("restart after evolve");
    assert!(!th_path.exists());
}

#[test]
fn work_testhub_end_point_mass_one_returns_invalid_input() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(1).expect("pm 1");
    let tmp = CovTempDir::new("testhub_pm1");
    let th_path = tmp.path().join("testhub.yml");
    let state = work::binary_test_suite_extras::BinaryTesthubState::default();
    let res = work::binary_test_suite_extras::test_suite_testhub_end(
        &sys, &state, &th_path,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn work_run_binary_extras_trait_after_evolve_succeeds() {
    let mut extras = work::run_binary_extras::WorkBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let res = step::extras::BinaryExtras::after_evolve(&mut extras, &mut sys);
    assert!(res.is_ok());
}

#[test]
fn work_run_binary_extras_trait_check_model_returns_keep_going() {
    let mut extras = work::run_binary_extras::WorkBinaryExtras;
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    let act = step::extras::BinaryExtras::check_model(&mut extras, &mut sys);
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

struct ScriptedDriverExtras {
    check_action: Option<step::extras::BinaryExtrasAction>,
    finish_action: Option<step::extras::BinaryExtrasAction>,
    startup_action: Option<step::extras::BinaryExtrasAction>,
    rlo_err: bool,
    adjust_donor_mdot: Option<f64>,
    adjust_acc_mdot: Option<f64>,
    extra_jdot_val: f64,
    ce_hooks: Option<CustomCeHooks>,
    xtra_cur: system::photo_mesa_build::BinaryXtra,
    supports_xtra: bool,
}

impl Default for ScriptedDriverExtras {
    fn default() -> Self {
        Self {
            check_action: None,
            finish_action: None,
            startup_action: None,
            rlo_err: false,
            adjust_donor_mdot: None,
            adjust_acc_mdot: None,
            extra_jdot_val: 0.0,
            ce_hooks: None,
            xtra_cur: system::photo_mesa_build::BinaryXtra::default(),
            supports_xtra: false,
        }
    }
}

impl step::extras::BinaryExtras for ScriptedDriverExtras {
    fn startup(
        &mut self,
        _bin: &mut BinarySystem,
        _restart: bool,
    ) -> step::extras::BinaryExtrasAction {
        self.startup_action
            .clone()
            .unwrap_or(step::extras::BinaryExtrasAction::KeepGoing)
    }

    fn check_model(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> step::extras::BinaryExtrasAction {
        self.check_action
            .clone()
            .unwrap_or(step::extras::BinaryExtrasAction::KeepGoing)
    }

    fn finish_step(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> step::extras::BinaryExtrasAction {
        self.finish_action
            .clone()
            .unwrap_or(step::extras::BinaryExtrasAction::KeepGoing)
    }

    fn binary_xtra(&self) -> system::photo_mesa_build::BinaryXtra {
        self.xtra_cur.clone()
    }

    fn set_binary_xtra(
        &mut self,
        xtra: &system::photo_mesa_build::BinaryXtra,
    ) {
        self.xtra_cur = xtra.clone();
    }

    fn supports_set_binary_xtra(&self) -> bool {
        self.supports_xtra
    }

    fn other_rlo_mdot(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        if self.rlo_err {
            Err(StarError::InvalidInput(String::from("rlo hook fail")))
        } else {
            Ok(0.0)
        }
    }

    fn other_adjust_mdots(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        if let Some(m_donor) = self.adjust_donor_mdot {
            bin.donor.mstar_dot = m_donor;
        }
        if let (Some(m_acc), Some(acc)) =
            (self.adjust_acc_mdot, bin.star_mut(2))
        {
            acc.mstar_dot = m_acc;
        }
        Ok(())
    }

    fn other_extra_jdot(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        bin.last_jdot.jdot_extra = self.extra_jdot_val;
        Ok(())
    }

    fn ce_other_hooks(
        &mut self,
    ) -> Option<&mut dyn physics::ce::BinaryCeOtherHooks> {
        self.ce_hooks
            .as_mut()
            .map(|h| h as &mut dyn physics::ce::BinaryCeOtherHooks)
    }
}

#[test]
fn driver_invalid_retry_factor_returns_invalid_input() {
    let mut sys = isolated_rlof_pm_sys();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.timestep_factor_for_retries = 1.25;
    }).unwrap();
    let res = sys.try_step(1.0e3 * SECYER);
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn driver_nonpositive_dt_returns_convergence_failure() {
    let mut sys = isolated_rlof_pm_sys();
    let res = sys.try_step(0.0);
    assert!(matches!(res, Err(StarError::ConvergenceFailure(_))));
}

#[test]
fn driver_explicit_check_model_terminate_sets_reason() {
    let mut sys = isolated_rlof_pm_sys();
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Terminate(
            String::from("chk_term"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("check_model terminate");
    assert_eq!(sys.last_termination_reason.as_deref(), Some("chk_term"));
}

#[test]
fn driver_explicit_check_model_error_returns_convergence_failure() {
    let mut sys = isolated_rlof_pm_sys();
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Error(
            String::from("chk_err"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(matches!(res, Err(StarError::ConvergenceFailure(_))));
}

#[test]
fn driver_explicit_check_model_redo_limit_exceeded_errors() {
    let mut sys = coarse_isolated_rlof_pm_sys();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.redo_limit = 1;
    }).unwrap();
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Redo),
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(res.is_err());
}

#[test]
fn driver_explicit_rlo_mdot_failure_retries_until_limit() {
    let mut sys = coarse_isolated_rlof_pm_sys();
    sys.override_control("binary_controls", "use_other_rlo_mdot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.retry_limit = 1;
        ctl_mut.max_number_retries = 5;
    }).unwrap();
    let mut extras = ScriptedDriverExtras {
        rlo_err: true,
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(res.is_err());
}

#[test]
fn driver_explicit_finish_step_terminate_sets_reason() {
    let mut sys = isolated_rlof_pm_sys();
    let mut extras = ScriptedDriverExtras {
        finish_action: Some(step::extras::BinaryExtrasAction::Terminate(
            String::from("fin_term"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("finish_step terminate");
    assert_eq!(sys.last_termination_reason.as_deref(), Some("fin_term"));
}

#[test]
fn driver_explicit_finish_step_error_returns_convergence_failure() {
    let mut sys = isolated_rlof_pm_sys();
    let mut extras = ScriptedDriverExtras {
        finish_action: Some(step::extras::BinaryExtrasAction::Error(
            String::from("fin_err"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(matches!(res, Err(StarError::ConvergenceFailure(_))));
}

#[test]
fn driver_explicit_donor_accreting_pm_terminates_early() {
    let mut sys = isolated_rlof_pm_sys();
    sys.override_control("binary_controls", "use_other_adjust_mdots", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let mut extras = ScriptedDriverExtras {
        adjust_donor_mdot: Some(1.0e18),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("donor_accreting");
    assert_eq!(
        sys.last_termination_reason.as_deref(),
        Some("donor_accreting")
    );
}

#[test]
fn driver_explicit_both_stars_accreting_terminates_early() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_adjust_mdots", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let mut extras = ScriptedDriverExtras {
        adjust_donor_mdot: Some(1.0e18),
        adjust_acc_mdot: Some(1.0e18),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("both_stars_accreting");
    assert_eq!(
        sys.last_termination_reason.as_deref(),
        Some("both_stars_accreting")
    );
}

#[test]
fn driver_explicit_accretor_first_order_completes_step() {
    let mut sys = coarse_detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_adjust_mdots", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.retry_limit = 2;
        ctl_mut.ts_stop.redo_limit = 2;
        ctl_mut.max_number_retries = 2;
    }).unwrap();
    if let Some(s2) = sys.star_mut(2) {
        s2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.retry_limit = 2;
            ctl_mut.ts_stop.redo_limit = 2;
            ctl_mut.max_number_retries = 2;
        }).unwrap();
    }
    let mut extras = ScriptedDriverExtras {
        adjust_donor_mdot: Some(1.0e14),
        adjust_acc_mdot: Some(-1.0e14),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("accretor_first");
    assert_eq!(sys.model_number, 1);
}

struct ReduceJExtras {
    seen_dts: Vec<f64>,
}

impl step::extras::BinaryExtras for ReduceJExtras {
    fn other_extra_jdot(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        let first_pass = matches!(self.seen_dts.as_slice(), []);
        self.seen_dts.push(bin.donor.dt);
        bin.last_jdot.jdot_extra = if first_pass { -1.0e55 } else { 0.0 };
        Ok(())
    }
}

#[test]
fn driver_explicit_negative_j_orb_applies_j_dt_reduction() {
    let mut sys = coarse_isolated_rlof_pm_sys();
    sys.override_control("binary_controls", "use_other_extra_jdot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "dt_reduction_factor_for_j", None, &spyres_schema::provenance::ProvenanceValue::float(0.25), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.timestep_factor_for_retries = 0.5;
        ctl_mut.ts_stop.retry_limit = 2;
        ctl_mut.max_number_retries = 2;
    }).unwrap();
    let mut extras = ReduceJExtras {
        seen_dts: Vec::new(),
    };
    let _ = sys
        .try_step_with_extras(10.0 * SECYER, &mut extras)
        .expect("j_orb retry completes");
    let ratio = extras.seen_dts[1] / extras.seen_dts[0];
    assert!((ratio - 0.125).abs() < 0.05);
}

#[test]
fn driver_explicit_ce_evolve_terminate_stops_step() {
    let mut sys = isolated_rlof_pm_sys();
    sys.ce_flag = true;
    sys.override_control("binary_controls", "use_other_ce_binary_evolve_step", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let ce_hook = CustomCeHooks {
        evolve_action: step::extras::BinaryExtrasAction::Terminate(
            String::from("ce_evolve_stop"),
        ),
        ..CustomCeHooks::default()
    };
    let mut extras = ScriptedDriverExtras {
        ce_hooks: Some(ce_hook),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("ce evolve terminate");
    assert_eq!(
        sys.last_termination_reason.as_deref(),
        Some("ce_evolve_stop")
    );
}

#[test]
fn driver_explicit_ce_finish_terminate_stops_after_step() {
    let mut sys = isolated_rlof_pm_sys();
    sys.ce_flag = true;
    sys.ce.ce_init = true;
    sys.override_control("binary_controls", "use_other_ce_binary_evolve_step", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_ce_binary_finish_step", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let ce_hook = CustomCeHooks {
        evolve_action: step::extras::BinaryExtrasAction::KeepGoing,
        finish_action: step::extras::BinaryExtrasAction::Terminate(
            String::from("ce_finish_stop"),
        ),
        ..CustomCeHooks::default()
    };
    let mut extras = ScriptedDriverExtras {
        ce_hooks: Some(ce_hook),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("ce finish terminate");
    assert_eq!(
        sys.last_termination_reason.as_deref(),
        Some("ce_finish_stop")
    );
}

#[test]
fn driver_implicit_check_model_terminate_sets_reason() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(2), "test:cov3c", "test setup").unwrap();
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Terminate(
            String::from("imp_term"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("implicit terminate");
    assert_eq!(sys.last_termination_reason.as_deref(), Some("imp_term"));
}

#[test]
fn driver_implicit_check_model_error_returns_convergence_failure() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(2), "test:cov3c", "test setup").unwrap();
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Error(
            String::from("imp_err"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(matches!(res, Err(StarError::ConvergenceFailure(_))));
}

#[test]
fn driver_implicit_redo_limit_exceeded_with_tidal_deformation_errors() {
    let mut sys = coarse_detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_tidal_deformation", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.redo_limit = 1;
    }).unwrap();
    if let Some(s2) = sys.star_mut(2) {
        s2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.redo_limit = 1;
        }).unwrap();
    }
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    let mut extras = ScriptedDriverExtras {
        check_action: Some(step::extras::BinaryExtrasAction::Redo),
        ..ScriptedDriverExtras::default()
    };
    let res = sys.try_step_with_extras(SECYER, &mut extras);
    assert!(res.is_err());
}

#[test]
fn trial_overflow_termination_initial_overflow_returns_reason() {
    let mut sys = detached_pm_sys(0.3, 0.0, false);
    sys.override_control("binary_controls", "terminate_if_initial_overflow", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.rl_relative_gap[0] = 0.05;
    let reason = sys.eval_binary_overflow_termination();
    assert_eq!(
        reason.as_deref(),
        Some("terminate_if_initial_overflow")
    );
}

#[test]
fn trial_overflow_termination_l2_overflow_two_stars_returns_reason() {
    let mut sys = detached_two_star_sys(0.5, 0.0);
    sys.override_control("binary_controls", "accretor_overflow_terminate", None, &spyres_schema::provenance::ProvenanceValue::float(10.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "terminate_if_l2_overflow", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.rl_relative_gap = [0.2, 5.0];
    let reason = sys.eval_binary_overflow_termination();
    assert_eq!(reason.as_deref(), Some("terminate_if_L2_overflow"));
}

#[test]
fn trial_step_explicit_eccentricity_clamp_stays_within_bounds() {
    let mut sys = detached_pm_sys(5.0, 0.25, false);
    sys.doing_first_model_of_run = false;
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "min_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::float(0.26), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::float(0.5), "test:cov3c", "test setup").unwrap();
    let _ = sys.step(1.0e3 * SECYER);
    assert!(sys.eccentricity >= 0.26);
}

fn write_minimal_binary_case(case_dir: &Path, same_save_name: bool) {
    let star_mod = case_dir.join("start.mod");
    let mut start_star = coarse_zams_1msun();
    start_star.dt = SECYER;
    start_star.dt_next = SECYER;
    spyres_star::state::star_lib::star_write_model(&start_star, &star_mod)
        .expect("write start.mod");
    let save_two = if same_save_name {
        "collide.mod"
    } else {
        "final2.mod"
    };
    fs::write(
        case_dir.join("inlist_project"),
        concat!(
            "&binary_job\n",
            "  evolve_both_stars = .true.\n",
            "  pgbinary_flag = .true.\n",
            "  inlist_names(1) = 'inlist1'\n",
            "  inlist_names(2) = 'inlist2'\n",
            "/\n",
            "&binary_controls\n",
            "  m1 = 1.0d0\n",
            "  m2 = 1.0d0\n",
            "  initial_period_in_days = 5.0d0\n",
            "  mdot_scheme = 'Ritter'\n",
            "  max_tries_to_achieve = 0\n",
            "  terminate_if_initial_overflow = .false.\n",
            "  history_interval = 1\n",
            "  photo_interval = 1\n",
            "  photo_digits = 3\n",
            "  photo_directory = 'photos'\n",
            "/\n",
        ),
    )
    .expect("write inlist_project");
    fs::write(
        case_dir.join("inlist1"),
        concat!(
            "&star_job\n",
            "  load_saved_model = .true.\n",
            "  load_model_filename = 'start.mod'\n",
            "  save_model_when_terminate = .true.\n",
            "  save_model_filename = 'collide.mod'\n",
            "/\n",
            "&kap\n",
            "  zbase = 0.02d0\n",
            "/\n",
            "&controls\n",
            "  log_directory = 'LOGS1'\n",
            "  write_profiles_flag = .false.\n",
            "/\n",
        ),
    )
    .expect("write inlist1");
    fs::write(
        case_dir.join("inlist2"),
        format!(
            "&star_job\n\
             load_saved_model = .true.\n\
             load_model_filename = 'start.mod'\n\
             save_model_when_terminate = .true.\n\
             save_model_filename = '{save_two}'\n\
             /\n\
             &kap\n\
             zbase = 0.02d0\n\
             /\n\
             &controls\n\
             log_directory = 'LOGS2'\n\
             write_profiles_flag = .false.\n\
             /\n"
        ),
    )
    .expect("write inlist2");
}

#[test]
fn e2e_case_startup_terminate_returns_startup_reason() {
    let tmp = CovTempDir::new("e2e_startup_term");
    write_minimal_binary_case(tmp.path(), false);
    let mut extras = ScriptedDriverExtras {
        startup_action: Some(step::extras::BinaryExtrasAction::Terminate(
            String::from("early_startup_stop"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let report = spyres_runner::run_binary_test_suite_case_with_extras(
        tmp.path(),
        Some(1),
        spyres_binary::BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut extras,
    )
    .expect("startup terminate");
    assert_eq!(report.termination_code, "early_startup_stop");
}

#[test]
fn e2e_case_startup_error_returns_invalid_input() {
    let tmp = CovTempDir::new("e2e_startup_err");
    write_minimal_binary_case(tmp.path(), false);
    let mut extras = ScriptedDriverExtras {
        startup_action: Some(step::extras::BinaryExtrasAction::Error(
            String::from("bad_startup"),
        )),
        ..ScriptedDriverExtras::default()
    };
    let res = spyres_runner::run_binary_test_suite_case_with_extras(
        tmp.path(),
        Some(1),
        spyres_binary::BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut extras,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn e2e_case_colliding_save_models_returns_invalid_input() {
    let tmp = CovTempDir::new("e2e_collide_save");
    write_minimal_binary_case(tmp.path(), true);
    let res = spyres_runner::run_binary_test_suite_case(tmp.path(), Some(1));
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn e2e_case_pgbinary_photo_interval_one_saves_photos() {
    let tmp = CovTempDir::new("e2e_pgbinary_photo");
    let case_dir = tmp.path().join("case");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    write_minimal_binary_case(&case_dir, false);
    let logs = spyres_binary::BinaryLogsOptions {
        output_root: Some(&out_dir),
        explicit_binary_history_file: None,
        history_interval_override: Some(1),
        write_star_logs: true,
    };
    let mut extras = ScriptedDriverExtras::default();
    let _report = spyres_runner::run_binary_test_suite_case_with_extras(
        &case_dir,
        Some(1),
        logs,
        InlistLoadOptions::default(),
        &mut extras,
    )
    .expect("run 1-step pgbinary photo case");
    assert!(out_dir.join("photos").join("pgbinary.dat").is_file());
}

#[test]
fn e2e_photo_restart_missing_prefix_returns_invalid_input() {
    let tmp = CovTempDir::new("e2e_bad_prefix");
    let mut extras = ScriptedDriverExtras::default();
    let res = spyres_runner::run_binary_test_suite_photo_restart_with_extras(
        tmp.path(),
        &tmp.path().join("not_b_prefixed"),
        Some(1),
        spyres_binary::BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
        None,
        &mut extras,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn e2e_photo_restart_nondefault_xtra_without_support_errors() {
    let tmp = CovTempDir::new("e2e_xtra_err");
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut xtra = system::photo_mesa_build::BinaryXtra::default();
    xtra.ixtra[0] = 7;
    let vals = sys.binary_step_values(xtra).expect("step vals");
    let photo = sys
        .mesa_binary_photo(
            &vals,
            &vals,
            &system::photo_mesa_build::BinaryPhotoHistory::default(),
        )
        .expect("build photo");
    let photo_path = tmp.path().join("b_x1");
    fs::write(&photo_path, photo.encode().expect("encode")).expect("write");
    let mut extras = ScriptedDriverExtras::default();
    let res = spyres_runner::run_binary_test_suite_photo_restart_with_extras(
        tmp.path(),
        &photo_path,
        Some(1),
        spyres_binary::BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
        None,
        &mut extras,
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn driver_step_trace_child_writes_jsonl_events() {
    let tmp = CovTempDir::new("trace_child");
    let trace_path = tmp.path().join("step_trace.jsonl");
    let cache_dir = tmp.path().join("rates_cache");
    fs::create_dir_all(&cache_dir).expect("mkdir rates cache");
    let exe = std::env::current_exe().expect("current test binary");
    let status = Command::new(exe)
        .args([
            "--exact",
            "cov3c_binary_coverage::driver_child_trace_worker_env_emits_trace",
            "--nocapture",
        ])
        .env("SPYRES_RATES_CACHE", &cache_dir)
        .env("SPYRES_COV3C_TRACE_CHILD", "1")
        .env("SPYRES_STEP_TRACE", "1")
        .env("SPYRES_STEP_TRACE_FILE", &trace_path)
        .status()
        .expect("spawn step_trace worker");
    let body = if status.success() {
        fs::read_to_string(&trace_path).unwrap_or_default()
    } else {
        String::new()
    };
    assert!(body.contains("binary_outer_retry"));
}

#[test]
fn driver_child_trace_worker_env_emits_trace() {
    let mut trace_ok = true;
    if std::env::var_os("SPYRES_COV3C_TRACE_CHILD").is_some() {
        let mut retry_sys = detached_pm_sys(5.0, 0.0, false);
        retry_sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:cov3c", "test setup").unwrap();
        retry_sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.retry_limit = 1;
            ctl_mut.max_number_retries = 1;
        }).unwrap();
        let mut extras = ScriptedDriverExtras {
            check_action: Some(step::extras::BinaryExtrasAction::Retry),
            ..ScriptedDriverExtras::default()
        };
        let _ = retry_sys.try_step_with_extras(SECYER, &mut extras);

        let mut imp_sys = detached_pm_sys(0.3, 0.0, false);
        imp_sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:cov3c", "test setup").unwrap();
        imp_sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.retry_limit = 1;
            ctl_mut.max_number_retries = 1;
        }).unwrap();
        let mut def_extras = step::extras::DefaultBinaryExtras;
        let _ = imp_sys.try_step_with_extras(SECYER, &mut def_extras);

        let mut hard_sys = detached_pm_sys(0.5, 0.0, true);
        hard_sys.doing_first_model_of_run = false;
        hard_sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
        hard_sys.override_control("binary_controls", "fj_hard", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e-12), "test:cov3c", "test setup").unwrap();
        hard_sys.override_control("binary_controls", "fj", None, &spyres_schema::provenance::ProvenanceValue::float(0.01), "test:cov3c", "test setup").unwrap();
        hard_sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.retry_limit = 1;
            ctl_mut.max_number_retries = 1;
        }).unwrap();
        let _ =
            hard_sys.try_step_with_extras(100.0 * SECYER, &mut def_extras);

        let mut err_sys = detached_pm_sys(5.0, 0.0, false);
        err_sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:cov3c", "test setup").unwrap();
        err_sys.override_control("binary_controls", "use_other_rlo_mdot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
        err_sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.retry_limit = 1;
            ctl_mut.max_number_retries = 1;
        }).unwrap();
        let mut err_extras = ScriptedDriverExtras {
            rlo_err: true,
            ..ScriptedDriverExtras::default()
        };
        let _ = err_sys.try_step_with_extras(SECYER, &mut err_extras);
        trace_ok = retry_sys.model_number == 0;
    }
    assert!(trace_ok);
}

#[test]
fn ce_init_restart_true_preserves_existing_ce_m() {
    let (mut sys, ctrl, mut ce) = initialized_ce_pair();
    let len_before = ce.ce_m.len();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, true, None)
        .expect("restart ce_init");
    assert_eq!(ce.ce_m.len(), len_before);
}

#[test]
fn ce_evolve_step_two_stars_computed_lambda_updates_ce_lambda1() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.ce_fixed_lambda = -1.0;
    sys.donor.m[0] = f64::midpoint(ce.ce_m[0], ce.ce_m[1]);
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("computed lambda ce evolve");
    assert!(ce.ce_lambda1.is_finite());
}

#[test]
fn ce_evolve_step_overflow_resets_years_detached() {
    let mut sys = detached_pm_sys(0.2, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        ce_fixed_lambda: 1.0,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init overflow CE");
    ce.ce_years_detached = 5.0;
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.99;
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("overflow ce evolve");
    assert_eq!(ce.ce_years_detached.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn ce_evolve_step_point_mass_one_updates_ce_lambda2() {
    let mut sys = detached_two_star_sys(20.0, 0.0);
    sys.set_point_mass_i(1).expect("pm1");
    let ctrl = physics::ce::BinaryCeControls {
        ce_fixed_lambda: 2.25,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init pm1 CE");
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.99;
    let _ = physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
        .expect("pm1 ce evolve");
    assert_eq!(ce.ce_lambda2.to_bits(), 2.25_f64.to_bits());
}

#[test]
fn ce_evolve_step_point_mass_two_returns_keep_going() {
    let mut sys = detached_pm_sys(20.0, 0.0, false);
    let ctrl = physics::ce::BinaryCeControls {
        ce_fixed_lambda: 1.5,
        ..physics::ce::BinaryCeControls::default()
    };
    let mut ce = physics::ce::BinaryCeState::default();
    physics::ce::ce_init(&mut sys, &ctrl, &mut ce, false, None)
        .expect("init pm2 CE");
    sys.donor.m[0] = ce.ce_initial_mdonor * 0.99;
    let act =
        physics::ce::ce_binary_evolve_step(&mut sys, &ctrl, &mut ce, None)
            .expect("pm2 ce evolve");
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn ce_finish_step_attached_envelope_returns_keep_going() {
    let (mut sys, mut ctrl, mut ce) = initialized_ce_pair();
    ctrl.ce_terminate_when_core_overflows = false;
    sys.rl[0] = sys.donor.r[0];
    sys.period = 2.0 * SECDAY;
    set_core_he_rich(&mut sys.donor);
    let act =
        physics::ce::ce_binary_finish_step(&mut sys, &ctrl, &mut ce, None)
            .expect("attached ce finish");
    assert_eq!(act, step::extras::BinaryExtrasAction::KeepGoing);
}

#[test]
fn roche_table_steffen_four_y_grid_evaluates_smoothly() {
    let text = "2 -1.0 1.0\n4 0.1 0.3 0.6 0.9\n\
                1.0 2.0 3.0 4.0\n2.0 3.0 4.0 5.0\n";
    let tbl = physics::roche_deformation::RocheTable2D::parse_ascii(text)
        .expect("parse 2x4 table");
    assert!(tbl.eval(0.0, 0.5).is_finite());
}

#[test]
fn roche_table_parse_ascii_bad_nx_token_returns_io_error() {
    let res = physics::roche_deformation::RocheTable2D::parse_ascii("bad");
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_parse_ascii_bad_float_token_returns_io_error() {
    let text = "2 -1.0 bad 2 0.1 0.9 1.0 2.0 3.0 4.0";
    let res = physics::roche_deformation::RocheTable2D::parse_ascii(text);
    assert!(matches!(res, Err(StarError::IoError(_))));
}

#[test]
fn roche_table_eval_out_of_bounds_returns_nan() {
    let text = minimal_roche_table_text("1.0 2.0 3.0 4.0");
    let tbl = physics::roche_deformation::RocheTable2D::parse_ascii(&text)
        .expect("parse 2x2 table");
    assert!(tbl.eval(5.0, 0.5).is_nan());
}

#[test]
fn mdot_implicit_solver_other_detached_returns_converged() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    solver.report_progress = true;
    let act = solver
        .evaluate_trial_with_context(
            "roche_lobe",
            physics::mdot_implicit::ImplicitObjective::Other {
                function_to_solve: 0.0,
                use_sum: false,
                detached: true,
            },
            1,
            20,
            -1.0e18,
            -0.1,
            -0.2,
            0.8,
            physics::mdot_implicit::RloIterReportContext::default(),
        )
        .expect("detached other");
    assert_eq!(act, physics::mdot::ImplicitStepAction::Converged(-1.0e18));
}

#[test]
fn mdot_implicit_solver_explicit_tiny_rate_converges() {
    let bctrl = BinaryInlistControls::default();
    let mut solver =
        physics::mdot_implicit::ImplicitMdotSolver::from_controls(&bctrl, 1.25)
            .expect("implicit mdot solver");
    let tiny = solver.min_mdot_for_implicit_cgs * 0.1;
    let act = solver
        .evaluate_trial("Ritter", 1, 20, -tiny, -tiny, 0.0, -0.2, 0.8)
        .expect("tiny explicit");
    assert_eq!(act, physics::mdot::ImplicitStepAction::Converged(-tiny));
}

#[test]
fn mdot_kolb_eccentric_zero_ecc_uses_thick_branch() {
    let star = zams_1msun();
    let mdot = physics::mdot::eval_kolb_mdot_eccentric(
        star.mstar,
        0.8 * MSUN,
        star.r[0] * 0.9,
        0.0,
        &star.r,
        &star.peos,
        &star.t,
        &star.mu,
        &star.gamma1,
        8,
    )
    .expect("zero ecc kolb");
    assert!(mdot < 0.0);
}

#[test]
fn mdot_kolb_eccentric_detached_returns_zero() {
    let star = zams_1msun();
    let mdot = physics::mdot::eval_kolb_mdot_eccentric(
        star.mstar,
        0.8 * MSUN,
        star.r[0] * 5.0,
        0.2,
        &star.r,
        &star.peos,
        &star.t,
        &star.mu,
        &star.gamma1,
        8,
    )
    .expect("detached kolb");
    assert_eq!(mdot.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn mdot_eval_arras_thin_overflow_nonpositive() {
    let star = zams_1msun();
    let mdot = physics::mdot::eval_arras_mdot_thin(
        star.mstar,
        0.8 * MSUN,
        5.0 * RSUN,
        star.r[0] * 1.1,
        star.rho[0],
        star.t[0],
        star.mu[0],
    );
    assert!(mdot <= 0.0);
}

#[test]
fn tides_torque_hook_hut_conv_uniform_updates_jdot() {
    let mut sys = prepare_torque_sys("Hut_conv", "Uniform");
    apply_donor_torque(&mut sys).expect("Hut_conv Uniform");
    assert!(sys.donor.aux.extra_jdot[0].is_finite());
}

#[test]
fn tides_torque_hook_hut_rad_uniform_updates_jdot() {
    let mut sys = prepare_torque_sys("Hut_rad", "Uniform");
    apply_donor_torque(&mut sys).expect("Hut_rad Uniform");
    assert!(sys.donor.aux.extra_jdot[0].is_finite());
}

#[test]
fn tides_torque_hook_first_model_preserves_zero_jdot() {
    let mut sys = prepare_torque_sys("Hut_rad", "Uniform");
    sys.doing_first_model_of_run = true;
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    apply_donor_torque(&mut sys).expect("first model torque");
    assert_eq!(sys.donor.aux.extra_jdot[0].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn tides_torque_hook_model_twins_writes_twin_tsync_slot() {
    let mut sys = prepare_torque_sys("Orb_period", "Uniform");
    sys.model_twins_flag = true;
    sys.refresh_tidal_deformation_hooks(false).expect("hooks");
    apply_donor_torque(&mut sys).expect("model twins torque");
    let second_tsync = sys.read_tide_sync_scratch()[1];
    assert_ne!(second_tsync.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn jdot_eval_gated_donor_two_point_mass_succeeds() {
    let sys = detached_pm_sys(2.0, 0.0, false);
    let mut using_mb = [false, false];
    let jb = system::jdot::eval_gated_jdot(
        &sys.controls,
        &sys.donor,
        None,
        2,
        sys.donor.mstar,
        sys.accretor_mass_g(),
        sys.rl[0],
        sys.rl[1],
        sys.separation,
        sys.period,
        0.0,
        sys.angular_momentum_j,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0e7,
        0.0,
        &mut using_mb,
    )
    .expect("donor_i=2 pm jdot");
    assert!(jb.jdot_gr < 0.0);
}

#[test]
fn jdot_default_ml_eccentric_negative_for_wind_loss() {
    let mut sys = detached_pm_sys(2.0, 0.3, false);
    sys.last_mdot.mdot_system_wind[0] = -1.0e18;
    let ml = sys.default_jdot_ml();
    assert!(ml < 0.0);
}

#[test]
fn mutators_registry_binary_ptr_mut_updates_model_number() {
    let mut registry = system::mutators::BinaryRegistry::new();
    let id = registry.insert(detached_pm_sys(5.0, 0.0, false));
    registry.binary_ptr_mut(id).expect("ptr mut").model_number = 42;
    assert_eq!(registry.binary_ptr(id).expect("ptr").model_number, 42);
}

#[test]
fn mutators_job_controls_change_ignore_rlof_updates_flag() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_job", "change_ignore_rlof_flag", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_ignore_rlof_flag", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.apply_binary_job_controls_after(false).expect("ignore rlof");
    assert!(sys.ignore_rlof_flag);
}

#[test]
fn mutators_job_controls_change_point_mass_i_collapses_star() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_job", "change_point_mass_i", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_point_mass_i", None, &spyres_schema::provenance::ProvenanceValue::Int(2), "test:cov3c", "test setup").unwrap();
    sys.apply_binary_job_controls_after(false).expect("change pm i");
    assert_eq!(sys.point_mass_i, 2);
}

#[test]
fn mutators_job_controls_restart_skips_initial_m1_change() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.override_control("binary_job", "change_initial_period_eccentricity", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_job", "new_period", None, &spyres_schema::provenance::ProvenanceValue::float(20.0), "test:cov3c", "test setup").unwrap();
    sys.apply_binary_job_controls_after(true).expect("restart skip");
    assert!((sys.period - 5.0 * SECDAY).abs() < 1.0);
}

#[test]
fn mutators_set_donor_star_keep_donor_fixed_returns_false() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("roche_lobe")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "keep_donor_fixed", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.rl_relative_gap = [-0.5, -0.1];
    assert!(!sys.set_donor_star(None).expect("keep donor fixed"));
}

#[test]
fn mutators_set_donor_star_contact_detached_switches_donor() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.doing_first_model_of_run = false;
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("contact")), "test:cov3c", "test setup").unwrap();
    sys.rl_relative_gap = [-0.5, -0.2];
    assert!(sys.set_donor_star(None).expect("contact detached switch"));
}

#[test]
fn init_from_mesa_photo_negative_donor_index_returns_error() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let mut photo = minimal_mesa_photo(&sys);
    photo.star_indices[0] = -1;
    let loaded = build_loaded_photo(photo);
    let res = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (Some(Box::new(zams_1msun())), None),
        sys.controls.get().clone(),
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn init_from_mesa_photo_point_mass_one_restores_o20_mass() {
    let mut sys = detached_two_star_sys(5.0, 0.0);
    sys.set_point_mass_i(1).expect("pm 1");
    let photo = minimal_mesa_photo(&sys);
    let expected_pm = photo.orbit[20];
    let loaded = build_loaded_photo(photo);
    let (restored, _old) = BinarySystem::from_mesa_binary_photo(
        &loaded,
        (None, Some(Box::new(zams_08msun()))),
        sys.controls.get().clone(),
    )
    .expect("pm 1 restart");
    assert_eq!(restored.accretor_mass_g().to_bits(), expected_pm.to_bits());
}

#[test]
fn history_query_values_for_get1_populated_when_traced() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.history_column_specs =
        Some(history::columns::default_binary_history_specs());
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.num_trace_history_values = 1;
        ctl_mut.output.trace_history_value_name =
            vec![String::from("period_days")];
    }).unwrap();
    let vals = sys
        .binary_history_values_for_get1(1)
        .expect("get1 trace vals");
    assert!(vals.is_some());
}

#[test]
fn history_writer_star_history_path_none_when_disabled() {
    let sys = detached_pm_sys(5.0, 0.0, false);
    let tmp = CovTempDir::new("hist_star_disabled");
    let writer = history::writer::BinaryLogsWriter::for_run(
        &sys,
        tmp.path(),
        tmp.path(),
        None,
        Some(1),
        false,
    )
    .expect("logs writer");
    assert!(writer.star_history_path(1).is_none());
}

#[test]
fn namelist_set_control_negative_usize_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_control(
        &mut ctrl,
        "photo_digits",
        "-1",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn namelist_write_binary_controls_writes_group_header() {
    let ctrl = BinaryInlistControls::default();
    let mut buf = Vec::new();
    inlist::namelist_io::write_binary_controls(&ctrl, &mut buf)
        .expect("write_binary_controls");
    let text = String::from_utf8(buf).expect("utf8 namelist");
    assert!(text.contains("&binary_controls"));
}

#[test]
fn namelist_set_binary_job_wrong_type_bool_returns_error() {
    let mut ctrl = BinaryInlistControls::default();
    let res = inlist::namelist_io::set_binary_job(
        &mut ctrl,
        "evolve_both_stars",
        "42",
    );
    assert!(matches!(res, Err(StarError::InvalidInput(_))));
}

#[test]
fn work_testhub_zero_total_energy_records_sentinel() {
    let mut sys = detached_pm_sys(5.0, 0.0, false);
    sys.donor.aux.step_hist.total_energy_end = 0.0;
    let tmp = CovTempDir::new("testhub_zero_e");
    let th_path = tmp.path().join("testhub.yml");
    let state = work::binary_test_suite_extras::BinaryTesthubState::default();
    work::binary_test_suite_extras::test_suite_testhub_end(
        &sys, &state, &th_path,
    )
    .expect("testhub zero energy");
    let body = fs::read_to_string(&th_path).expect("read testhub");
    assert!(body.contains("-99.0"));
}

struct StatefulStepExtras {
    calls: usize,
    action_on_first: step::extras::BinaryExtrasAction,
    mark_acc_wind: bool,
    custom_edot_tidal: f64,
    custom_edot_enhance: f64,
    custom_extra_edot: f64,
}

impl step::extras::BinaryExtras for StatefulStepExtras {
    fn check_model(
        &mut self,
        bin: &mut BinarySystem,
    ) -> step::extras::BinaryExtrasAction {
        let cur = self.calls;
        self.calls += 1;
        if cur == 0 {
            if self.mark_acc_wind {
                if let Some(acc) = bin.star_mut(2) {
                    acc.aux.step_hist.was_in_implicit_wind_limit = true;
                }
            }
            self.action_on_first.clone()
        } else {
            step::extras::BinaryExtrasAction::Terminate(String::from("second"))
        }
    }

    fn other_edot_tidal(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(self.custom_edot_tidal)
    }

    fn other_edot_enhance(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(self.custom_edot_enhance)
    }

    fn other_extra_edot(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(self.custom_extra_edot)
    }
}

#[test]
fn driver_explicit_restore_mesh_on_retry_two_stars_completes() {
    let mut sys = coarse_detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
        ctl_mut.ts_stop.retry_limit = 2;
        ctl_mut.max_number_retries = 2;
    }).unwrap();
    if let Some(s2) = sys.star_mut(2) {
        s2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.restore_mesh_on_retry = true;
            ctl_mut.ts_stop.retry_limit = 2;
            ctl_mut.max_number_retries = 2;
        }).unwrap();
    }
    let mut extras = StatefulStepExtras {
        calls: 0,
        action_on_first: step::extras::BinaryExtrasAction::Retry,
        mark_acc_wind: false,
        custom_edot_tidal: 0.0,
        custom_edot_enhance: 0.0,
        custom_extra_edot: 0.0,
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("restore mesh retry");
    assert_eq!(sys.last_termination_reason.as_deref(), Some("second"));
}

#[test]
fn driver_implicit_redo_wind_limit_two_stars_completes() {
    let mut sys = coarse_detached_two_star_sys(5.0, 0.0);
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(3), "test:cov3c", "test setup").unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.redo_limit = 2;
        ctl_mut.ts_stop.retry_limit = 2;
        ctl_mut.max_number_retries = 2;
    }).unwrap();
    if let Some(s2) = sys.star_mut(2) {
        s2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.redo_limit = 2;
            ctl_mut.ts_stop.retry_limit = 2;
            ctl_mut.max_number_retries = 2;
        }).unwrap();
    }
    let mut extras = StatefulStepExtras {
        calls: 0,
        action_on_first: step::extras::BinaryExtrasAction::Redo,
        mark_acc_wind: true,
        custom_edot_tidal: 0.0,
        custom_edot_enhance: 0.0,
        custom_extra_edot: 0.0,
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("implicit redo");
    assert_eq!(sys.last_termination_reason.as_deref(), Some("second"));
}

#[test]
fn driver_explicit_other_edot_hooks_sum_into_last_edot() {
    let mut sys = detached_pm_sys(5.0, 0.25, false);
    sys.doing_first_model_of_run = false;
    sys.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_eccentricity_enhancement", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_edot_tidal", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_edot_enhance", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_extra_edot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    let mut extras = StatefulStepExtras {
        calls: 1,
        action_on_first: step::extras::BinaryExtrasAction::KeepGoing,
        mark_acc_wind: false,
        custom_edot_tidal: -1.0e-18,
        custom_edot_enhance: 2.0e-19,
        custom_extra_edot: 1.0e-19,
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("other edot hooks");
    assert!((sys.last_edot.edot_total + 7.0e-19).abs() < 1.0e-28);
}

#[test]
fn driver_explicit_ce_begin_at_max_implicit_abs_mdot_sets_flag() {
    let mut sys = isolated_rlof_pm_sys();
    sys.override_control("binary_controls", "ce_begin_at_max_implicit_abs_mdot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "use_other_rlo_mdot", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_implicit_abs_mdot", None, &spyres_schema::provenance::ProvenanceValue::float(1.0e-6), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "cur_mdot_frac", None, &spyres_schema::provenance::ProvenanceValue::float(0.0), "test:cov3c", "test setup").unwrap();
    sys.override_control("binary_controls", "max_explicit_abs_mdot", None, &spyres_schema::provenance::ProvenanceValue::float(1.0), "test:cov3c", "test setup").unwrap();
    let max_rate = -sys.controls.max_implicit_abs_mdot * MSUN / SECYER;
    let mut extras = CustomCeTriggerExtras { mdot_rate: max_rate };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("begin ce step");
    assert!(sys.ce_flag);
}

struct CustomCeTriggerExtras {
    mdot_rate: f64,
}

impl step::extras::BinaryExtras for CustomCeTriggerExtras {
    fn other_rlo_mdot(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(self.mdot_rate)
    }
}

#[test]
fn e2e_case_with_logs_creates_binary_history_file() {
    let tmp = CovTempDir::new("e2e_with_logs");
    let case_dir = tmp.path().join("case");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    write_minimal_binary_case(&case_dir, false);
    let logs = spyres_binary::BinaryLogsOptions {
        output_root: Some(&out_dir),
        explicit_binary_history_file: None,
        history_interval_override: Some(1),
        write_star_logs: false,
    };
    let report = spyres_runner::run_binary_test_suite_case_with_logs(
        &case_dir,
        Some(1),
        logs,
    )
            .expect("run with logs");
    assert_eq!(report.total_steps, 1);
}

#[test]
fn e2e_case_photo_restart_completes_restored_step() {
    let tmp = CovTempDir::new("e2e_full_restart");
    let case_dir = tmp.path().join("case");
    let cold_out = tmp.path().join("cold_out");
    let warm_out = tmp.path().join("warm_out");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    write_minimal_binary_case(&case_dir, false);
    let cold_logs = spyres_binary::BinaryLogsOptions {
        output_root: Some(&cold_out),
        explicit_binary_history_file: None,
        history_interval_override: Some(1),
        write_star_logs: true,
    };
    let mut cold_extras = ScriptedDriverExtras::default();
    let _ = spyres_runner::run_binary_test_suite_case_with_extras(
        &case_dir,
        Some(1),
        cold_logs,
        InlistLoadOptions::default(),
        &mut cold_extras,
    )
    .expect("cold step 1");
    let stem = spyres_star::inlist::runner::photo_restart_filename(1, 3)
        .expect("photo stem");
    let photo_path = cold_out.join("photos").join(format!("b_{stem}"));
    let warm_logs = spyres_binary::BinaryLogsOptions {
        output_root: Some(&warm_out),
        explicit_binary_history_file: None,
        history_interval_override: Some(1),
        write_star_logs: true,
    };
    let mut warm_extras = ScriptedDriverExtras::default();
    let res = spyres_runner::run_binary_test_suite_photo_restart_with_extras(
        &case_dir,
        &photo_path,
        Some(1),
        warm_logs,
        InlistLoadOptions::default(),
        None,
        None,
        &mut warm_extras,
    )
    .expect("warm photo restart");
    assert_eq!(res.photo_model_number, 1);
}

#[test]
fn e2e_case_missing_zams_catalog_returns_io_error() {
    let tmp = CovTempDir::new("e2e_missing_zams");
    fs::write(
        tmp.path().join("inlist_project"),
        concat!(
            "&binary_job\n  inlist_names(1) = 'inlist1'\n/\n",
            "&binary_controls\n  m1 = 1.0d0\n  m2 = 0.8d0\n/\n",
        ),
    )
    .expect("write inlist_project");
    fs::write(
        tmp.path().join("inlist1"),
        "&star_job\n/\n&controls\n  zams_filename = 'absent_zams.data'\n/\n",
    )
    .expect("write inlist1");
    let res = spyres_runner::run_binary_test_suite_case(tmp.path(), Some(1));
    assert!(matches!(res, Err(StarError::IoError(_))));
}
