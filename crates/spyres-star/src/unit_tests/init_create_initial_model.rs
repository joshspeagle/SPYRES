// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `init/create_initial_model.rs`.

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::create_initial_model::*;
use crate::state::model::StarModel;
use spyres_eos::EosConfig;
use spyres_kap::KapConfig;

fn build_with(job: StarJobControls) -> Result<StarModel, StarError> {
    build_initial_model(
        StarControls::default(),
        job,
        EosConfig::default(),
        KapConfig::default(),
    )
}

#[test]
fn test_nonpositive_mass_fails_like_upstream_ierr() {
    let job = StarJobControls {
        create_initial_model: true,
        radius_in_cm_for_create_initial_model: 1.0e10,
        ..StarJobControls::default()
    };
    let err = build_with(job).unwrap_err().to_string();
    assert!(err.contains("must set mass_in_gm_for_create_initial_model"));
}

#[test]
fn test_nonpositive_radius_fails_like_upstream_ierr() {
    let job = StarJobControls {
        create_initial_model: true,
        mass_in_gm_for_create_initial_model: 1.0e30,
        ..StarJobControls::default()
    };
    let err = build_with(job).unwrap_err().to_string();
    assert!(err.contains("must set radius_in_cm_for_create_initial_model"));
}

#[test]
fn test_zero_max_tries_fails_before_any_integration() {
    let job = StarJobControls {
        create_initial_model: true,
        mass_in_gm_for_create_initial_model: 1.0e30,
        radius_in_cm_for_create_initial_model: 1.0e10,
        max_tries_for_create_initial_model: 0,
        ..StarJobControls::default()
    };
    let err = build_with(job).unwrap_err().to_string();
    assert!(err.contains("failed to converge in allowed number of tries 0"));
}

#[test]
fn test_create_initial_and_pre_ms_reject_more_than_four_hydro_vars() {
    let controls = StarControls {
        rsp2_flag: true,
        zbase: 0.02,
        ..StarControls::default()
    };
    let job_init = StarJobControls {
        create_initial_model: true,
        mass_in_gm_for_create_initial_model: 1.0e30,
        radius_in_cm_for_create_initial_model: 1.0e10,
        ..StarJobControls::default()
    };
    let err_init = build_initial_model(
        controls.clone(),
        job_init,
        EosConfig::default(),
        KapConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err_init.contains("basic 4 vars"));

    let job_prems = StarJobControls {
        create_pre_ms_model: true,
        ..StarJobControls::default()
    };
    let err_prems =
        crate::init::pre_ms::build_pre_ms_model(controls, job_prems)
            .unwrap_err()
            .to_string();
    assert!(err_prems.contains("basic 4 vars"));
}
