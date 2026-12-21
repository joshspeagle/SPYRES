// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `rsp/driver.rs` (`#[cfg(test)] #[path]`).

use super::set_rsp_xyz_from_surface;
use crate::controls::{StarControls, StarJobControls};
use crate::micro::micro::get_or_load_net;
use crate::rsp::eos_kap::compute_standard_metals_xa;
use crate::state::model::StarModel;

#[test]
fn test_set_rsp_xyz_from_surface_matches_upstream_get_xyz() {
    use spyres_chem::NuclideCatalog;

    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        1,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl.clone(),
    );
    let xa =
        compute_standard_metals_xa(&net.chem_id, 0.73, 0.007, -1.0, 6, true)
            .expect("xa");
    model.xa.copy_from_slice(&xa);

    // Transcription check of `rsp.f90:259` calling `get_XYZ`
    // (`star/private/star_utils.f90:2029-2043`), summing H and He isotopes
    // and computing `Z = clamp(1 - (X + Y), 0, 1)`.
    let catalog = NuclideCatalog::builtin_ref();
    let idx = |name: &str| {
        net.chem_id
            .iter()
            .position(|&cid| {
                catalog.get_by_id(cid).is_some_and(|i| i.name == name)
            })
            .expect(name)
    };
    let expected_x = xa[idx("h1")].clamp(0.0, 1.0);
    let expected_y = (xa[idx("he3")] + xa[idx("he4")]).clamp(0.0, 1.0);
    let expected_z = (1.0 - (expected_x + expected_y)).clamp(0.0, 1.0);
    set_rsp_xyz_from_surface(&mut model).expect("set_rsp_xyz");
    assert_eq!(model.controls.rsp_x.to_bits(), expected_x.to_bits());
    assert_eq!(model.controls.rsp_z.to_bits(), expected_z.to_bits());
    assert_ne!(model.controls.rsp_z.to_bits(), 0.007_f64.to_bits());

    let mut empty = StarModel::new(
        0,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl,
    );
    assert!(matches!(
        set_rsp_xyz_from_surface(&mut empty),
        Err(crate::StarError::InvalidInput(_))
    ));
}

#[test]
fn test_set_rsp_xyz_from_surface_nan_uses_mesa_max_min_operand_order() {
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        1,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl,
    );
    let mut xa =
        compute_standard_metals_xa(&net.chem_id, 0.73, 0.007, -1.0, 6, true)
            .expect("xa");
    // `star_utils.f90:2037-2042`: `max(0d0, X)` then `min(1d0, ...)` turns NaN to 0.0.
    xa.fill(f64::NAN);
    model.xa.copy_from_slice(&xa);
    set_rsp_xyz_from_surface(&mut model).expect("set_rsp_xyz NaN");
    assert_eq!(model.controls.rsp_x.to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.controls.rsp_z.to_bits(), 1.0_f64.to_bits());
}

fn small_rsp_model(nz: usize, ctrl: StarControls) -> StarModel {
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    StarModel::new(nz, net.chem_id.clone(), StarJobControls::default(), ctrl)
}

/// `star/private/rsp.f90:239-250`: `RSP_use_atm_grey_with_kap_for_Psurf`
/// with `atm_T_tau_opacity = 'fixed'` (the default) is a `mesa_error`,
/// raised before the restart branch.
#[test]
fn rsp_setup_rejects_atm_grey_psurf_without_iterated_eddington_t_tau() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    ctrl.rsp.use_atm_grey_with_kap_for_psurf = true;
    ctrl.atm_t_tau_opacity = crate::controls::AtmTTauOpacity::Fixed;
    let mut model = small_rsp_model(4, ctrl);
    let err = super::rsp_setup_model(&mut model, false, true)
        .expect_err("rsp_setup_part1 must stop");
    assert!(matches!(err, crate::StarError::InvalidInput(ref m)
        if m.contains("RSP_use_atm_grey_with_kap_for_Psurf")));
}

/// `star/private/rsp.f90:674-679`: when `dt` exceeds
/// `rsp_min_dr_div_cs*RSP_max_dt_times_min_dr_div_cs` and
/// `stop_for_bad_nums`, `do1_step` stops before calling `HYD`.
#[test]
fn do1_step_stops_on_dr_div_cs_limit_with_stop_for_bad_nums() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    ctrl.rsp_target_steps_per_cycle = 600;
    let mut model = small_rsp_model(4, ctrl);
    model.aux.rsp.period = 6.0e5;
    model.dt = 1.0e3;
    model.aux.rsp.min_dr_div_cs = 1.0e-3;
    let dc = crate::rsp::def::RspDerivedConsts::from_config(
        &model.controls.rsp,
        model.nz,
    );
    let chem = crate::rsp::eos_kap::RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )
    .expect("chem");
    let err = super::do1_step(&mut model, &chem, &dc, None)
        .expect_err("do1_step must stop");
    assert!(matches!(err, crate::StarError::InvalidInput(ref m)
        if m.contains("stop_for_bad_nums")));
}

/// `star/private/rsp.f90:654-661`: a NaN target `dt` (here from
/// `RSP_target_steps_per_cycle = 0` and `rsp_period = 0`, giving `0/0`) is a
/// `mesa_error`; the port divides without a guard.
#[test]
fn do1_step_stops_on_bad_target_dt() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    ctrl.rsp_target_steps_per_cycle = 0;
    let mut model = small_rsp_model(4, ctrl);
    model.aux.rsp.period = 0.0;
    model.dt = f64::NAN;
    let dc = crate::rsp::def::RspDerivedConsts::from_config(
        &model.controls.rsp,
        model.nz,
    );
    let chem = crate::rsp::eos_kap::RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )
    .expect("chem");
    let err = super::do1_step(&mut model, &chem, &dc, None)
        .expect_err("do1_step must stop");
    assert!(matches!(err, crate::StarError::InvalidInput(ref m)
        if m.contains("do1_step 1: bad dt")));
}

/// Every RSP evaluation reads the module composition that
/// `init_for_rsp_eos_and_kap` set (`star/private/rsp_def.f90:36-46`); a step
/// on a model where it never ran fails loudly instead of rebuilding it from
/// the controls.
#[test]
fn rsp_one_step_without_module_composition_is_an_error() {
    let mut model = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    assert!(model.aux.rsp.chem.is_none());
    let err = super::rsp_one_step(&mut model, None)
        .expect_err("no module composition");
    assert!(
        matches!(err, crate::StarError::InvalidInput(ref m) if m.contains("init_for_rsp_eos_and_kap")),
        "{err:?}"
    );
}

/// On photo restart, `set_vars` fills `s% csound_face` using
/// `face_value_alfa_beta` weights (`micro.f90:94-100`) before
/// `finish_rsp_photo_in` restores `photo_csound` into `s% csound` without
/// overwriting `s% csound_face`, so `do_report` (`report.f90:316`) divides
/// by `set_vars`'s `alfa/beta`-weighted `csound_face` rather than `0.5` or
/// `photo_csound` (`rsp/driver.rs:357-378`).
#[test]
fn rsp_restart_v_div_csound_uses_set_vars_alfa_beta_csound_face_weights() {
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            rsp_flag: true,
            v_flag: true,
            rsp_x: 0.70,
            rsp_z: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    let nz = model.nz;
    assert!(nz >= 4);
    model.aux.rsp.chem = Some(
        crate::rsp::eos_kap::RspChemCache::from_controls(
            &model.chem_id,
            &model.job,
            &model.controls,
        )
        .expect("chem"),
    );
    model.aux.rsp.rsp_tau_factor = model.controls.tau_factor;
    model.v = vec![1.0e5; nz];

    // Give `photo` csound distinct from `set_vars`'s csound so restoring
    // `photo` after `set_vars` measurably differs from `set_vars` csound.
    for c in &mut model.csound {
        *c *= 2.0;
    }
    let photo_csound = model.csound.clone();

    super::rsp_finish_load_model(&mut model, false, true)
        .expect("rsp_finish_load_model restart");

    // `model.csound` was restored from the photo (`photo_csound`), whereas
    // `v_div_csound` used `set_vars`'s `alfa/beta`-weighted `csound_face`.
    assert_eq!(model.csound[1].to_bits(), photo_csound[1].to_bits());

    // Recompute the exact `set_vars` csound independently to verify both the
    // `alfa/beta` face weighting and that `0.5` midpoint differs.
    let mut set_vars_model = model.clone();
    super::finish_load_model_rsp_set_vars(&mut set_vars_model)
        .expect("set_vars");
    let sv_cs = &set_vars_model.csound;
    let alfa_beta_face_1 = set_vars_model.face_value_alfa_beta(sv_cs, 1);
    let half_face_1 = 0.5 * (sv_cs[1] + sv_cs[0]);
    assert_ne!(alfa_beta_face_1.to_bits(), half_face_1.to_bits());
    assert_eq!(
        model.aux.v_div_csound[1].to_bits(),
        (model.v[1] / alfa_beta_face_1).to_bits()
    );
}
