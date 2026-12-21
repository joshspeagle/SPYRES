// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `state/star_utils.rs`.

use crate::controls::StarError;
use crate::controls::{StarControls, StarJobControls};
use crate::state::model::StarModel;
use crate::state::star_utils::*;
use spyres_const::FOUR_THIRDS_PI;

fn uniform_shells(rho0: f64) -> StarModel {
    let mut model = StarModel::new(
        3,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.r_center = 0.5;
    let r = [4.0_f64, 2.0, 1.0];
    let inner = [2.0_f64, 1.0, 0.5];
    model.ln_r = r.iter().map(|&x| spyres_math::log(x)).collect();
    model.dm = r
        .iter()
        .zip(inner)
        .map(|(&ro, ri)| rho0 * FOUR_THIRDS_PI * (ro * ro * ro - ri * ri * ri))
        .collect();
    model.lnd = vec![0.0; 3];
    // `use_xh_to_set_rho_to_dm_div_dV` reads `lnR` from `xh`
    // (`star/private/star_utils.f90:619`).
    model.pack_xh();
    model
}

#[test]
fn uniform_density_shells_recover_ln_rho0_to_round_off() {
    let rho0 = 1.4_f64;
    let mut model = uniform_shells(rho0);
    use_xh_to_set_rho_to_dm_div_dv(&mut model).expect("rho > 0");
    let expected = spyres_math::log(rho0);
    for (k, lnd) in model.lnd.iter().enumerate() {
        assert!(
            (lnd - expected).abs() <= 1.0e-14,
            "cell {k}: lnd = {lnd}, expected ln(rho0) = {expected}"
        );
    }
}

#[test]
fn non_positive_rho_stops_at_first_cell_from_centre_leaving_outer_cells() {
    let mut model = uniform_shells(3.0);
    model.dm[1] = -1.0;
    let err = use_xh_to_set_rho_to_dm_div_dv(&mut model)
        .expect_err("negative dm gives rho <= 0");
    assert_eq!(err.k, 1);
    assert!(err.rho < 0.0);
    // Upstream walks k = nz..1: the innermost cell is already updated,
    // the failing and outer cells are not.
    assert!((model.lnd[2] - spyres_math::log(3.0)).abs() <= 1.0e-14);
    assert_eq!(model.lnd[1], 0.0);
    assert_eq!(model.lnd[0], 0.0);
}

#[test]
fn new_step_reset_respects_control_u_flag_and_rsp_flag() {
    for setup in [
        |m: &mut StarModel| {
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.set_rho_to_dm_div_dv = false;
            })
            .unwrap();
        },
        |m: &mut StarModel| {
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.u_flag = true;
            })
            .unwrap();
        },
        |m: &mut StarModel| {
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.rsp_flag = true;
            })
            .unwrap();
        },
    ] {
        let mut model = uniform_shells(2.0);
        setup(&mut model);
        set_rho_to_dm_div_dv_for_new_step(&mut model).expect("skipped");
        assert_eq!(model.lnd, vec![0.0; 3]);
    }
    let mut model = uniform_shells(2.0);
    assert!(
        model.controls.set_rho_to_dm_div_dv,
        "MESA default is .true."
    );
    set_rho_to_dm_div_dv_for_new_step(&mut model).expect("rho > 0");
    assert!(model.lnd.iter().all(|&v| v != 0.0));
}

#[test]
fn new_step_reset_failure_terminates_with_nonzero_ierr() {
    let mut model = uniform_shells(1.0);
    model.dm[2] = 0.0;
    let err = set_rho_to_dm_div_dv_for_new_step(&mut model)
        .expect_err("rho = 0 terminates");
    assert!(
        matches!(&err, StarError::Terminated { reason, .. }
            if reason.starts_with("nonzero_ierr")),
        "got {err:?}"
    );
}
