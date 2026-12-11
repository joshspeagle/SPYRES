// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `step/e2e.rs`.

use super::*;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_cumulative_energy_error_hooks_do_not_overwrite_old() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    s1.star_age = 10.0;
    s1.model_number = 3;
    s1.job
        .set_cumulative_energy_error_each_step_if_age_less_than = 100.0;
    s1.job.set_cumulative_energy_error_at_step = 3;
    s1.job.new_cumulative_energy_error = -4.5e31;

    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    // `prep_and_settle_binary_star` resets energy-accounting state at init.
    bin.donor.aux.cumulative_energy_error = 1.0e30;
    bin.donor.aux.step_hist.cumulative_energy_error_old = 2.0e30;
    let changed = before_step_loop_for_stars(&mut bin, Path::new("."))
        .expect("before_step_loop_for_stars");
    assert!(!changed);
    assert_eq!(bin.donor.aux.cumulative_energy_error, -4.5e31);
    assert_eq!(bin.donor.aux.step_hist.cumulative_energy_error_old, 2.0e30);

    bin.donor.aux.cumulative_energy_error = 3.0e30;
    after_step_loop_for_stars(&mut bin);
    assert_eq!(bin.donor.aux.cumulative_energy_error, -4.5e31);
    assert_eq!(bin.donor.aux.step_hist.cumulative_energy_error_old, 2.0e30);
}

#[test]
fn test_remove_fallback_at_each_step_in_binary_runs_star_remove_fallback() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls {
            remove_fallback_at_each_step: true,
            ..StarJobControls::default()
        },
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let nz = s1.nz;
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    // `star_remove_fallback` (`star/job/run_star_support.f90:596-599`) with
    // neither `u_flag` nor `v_flag` removes nothing
    // (`star/private/remove_shells.f90:285-291`).
    let changed = before_step_loop_for_stars(&mut bin, Path::new("."))
        .expect("binary remove_fallback");
    assert!(!changed);
    assert_eq!(bin.donor.nz, nz);
}
