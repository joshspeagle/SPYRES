// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `controls/job_rotation.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};

fn zams() -> StarModel {
    crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS")
}

#[test]
fn test_adjust_tau_factor_to_surf_density_sets_rho1_over_base() {
    let mut m = zams();
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.adjust_tau_factor_to_surf_density = true;
        ctl_mut.base_for_adjust_tau_factor_to_surf_density = 1.0e-9;
    }).unwrap();
    adjust_tau_factor(&mut m);
    assert_eq!(
        m.controls.tau_factor.to_bits(),
        (m.rho[0] / 1.0e-9).to_bits()
    );
}

#[test]
fn test_relax_tau_factor_steps_by_dlogtau_and_clamps_at_target() {
    let mut m = zams();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 1.0;
    }).unwrap();
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.relax_to_this_tau_factor = 100.0;
        ctl_mut.dlogtau_factor = 0.5;
    }).unwrap();
    relax_tau_factor(&mut m);
    assert_eq!(
        m.controls.tau_factor.to_bits(),
        exp10(safe_log10(1.0) + 0.5).to_bits()
    );
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.dlogtau_factor = 10.0;
    }).unwrap();
    relax_tau_factor(&mut m);
    assert_eq!(m.controls.tau_factor, 100.0);
}

#[test]
fn test_near_zams_relax_with_zero_target_leaves_rotation_off() {
    // `near_zams_relax_omega_div_omega_crit .and.
    // new_omega_div_omega_crit /= 0d0` (`run_star_support.f90:1040-1041`).
    let mut m = zams();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.near_zams_relax_omega_div_omega_crit = true;
        ctl_mut.new_omega_div_omega_crit = 0.0;
    }).unwrap();
    let mut ex = crate::inlist::runner::DefaultStarExtras;
    do_rotation_near_zams(&mut m, &mut ex).expect("no-op");
    assert!(!m.controls.rotation_flag);
}

#[test]
fn test_set_near_zams_omega_steps_switches_rotation_on_and_sets_limit() {
    let mut m = zams();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    m.model_number = 7;
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.set_near_zams_omega_steps = 3;
        ctl_mut.new_omega = 1.0e-5;
    }).unwrap();
    let mut ex = crate::inlist::runner::DefaultStarExtras;
    do_rotation_near_zams(&mut m, &mut ex).expect("set limit");
    assert!(m.controls.rotation_flag);
    assert!(m.job.new_rotation_flag);
    assert_eq!(m.job.set_omega_step_limit, 9);
    assert!(m.omega.iter().all(|&w| w == 0.0));
    do_rotation(&mut m).expect("do_rotation within limit");
    let ok = m.omega.iter().all(|&w| (w - 1.0e-5).abs() <= 1.0e-19);
    assert!(
        ok,
        "do_rotation sets the uniform new_omega within the limit"
    );
}

#[test]
fn test_after_step_rotation_and_tau_propagates_short_power_array_error() {
    let mut m = zams();
    m.aux.eps_nuc_categories.truncate(m.nz - 1);
    let mut ex = crate::inlist::runner::DefaultStarExtras;
    let err = after_step_rotation_and_tau(&mut m, &mut ex)
        .expect_err("short eps_nuc_categories must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_do_rotation_surface_v_requires_cached_photosphere() {
    let mut m = zams();
    m.photosphere = None;
    m.model_number = 1;
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.set_surf_rotation_v_step_limit = 5;
        ctl_mut.new_surface_rotation_v = 50.0;
    }).unwrap();
    let err = do_rotation(&mut m)
        .expect_err("do_rotation without photosphere cache must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_after_he_and_c_burn_thresholds() {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let c12 = cat.get_nuclide_index("c12").expect("c12");
    let mut m = StarModel::new(
        2,
        vec![h1, he4, c12],
        StarJobControls::default(),
        StarControls::default(),
    );
    // Center cell (k = 1) still has H1 above SMALL (1e-4).
    m.xa = vec![0.7, 0.28, 0.02, 0.01, 0.5, 0.49];
    assert!(!after_he_burn(&m, 0.1));
    assert!(!after_c_burn(&m, 0.1));

    // H1 depleted, He4 depleted, C12 above limit -> after_he_burn true, after_c_burn false.
    m.xa = vec![0.7, 0.28, 0.02, 0.0, 5.0e-5, 0.5];
    assert!(after_he_burn(&m, 1.0e-4));
    assert!(!after_c_burn(&m, 0.1));

    // All three depleted below limits -> both true.
    m.xa = vec![0.7, 0.28, 0.02, 0.0, 5.0e-5, 0.01];
    assert!(after_he_burn(&m, 1.0e-4));
    assert!(after_c_burn(&m, 0.05));
}
