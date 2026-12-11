// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for [`calc_prad`], [`calc_hp_face`], [`check_omega`],
//! [`zero_boundaries`], and [`do1_specific_volume`]
//! (`star/private/rsp_step.f90:757-782, 1151-1211, 1532-1575, 2063-2134`).

use super::*;
use crate::controls::{StarControls, StarJobControls};
use crate::rsp::def::F_EDD_ISOTROPIC;

#[test]
fn test_calc_hp_face_left_to_right_associativity_under_prad_cancellation() {
    let nz = 2;
    let mut model = StarModel::new(
        nz,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mut wk = RspHydWork::from_model(&model);
    let v0 = 1.37e5 * (1.0 + 0.37 * 1.0);
    let v1 = 1.37e5 * (1.0 + 0.37 * 3.0);
    let pgas0 = 1.0e7 * (1.0 + 0.13 * 1.0);
    let pgas1 = 1.0e7 * (1.0 + 0.13 * 3.0);
    model.r = vec![5.0e11, 4.6e11];
    model.m = vec![2.0e33, 1.999e33];
    model.cgrav = vec![6.67430e-8, 6.67430e-8];
    model.aux.rsp.vol_rsp = vec![v0, v1];
    model.aux.rsp.f_edd_rsp = vec![F_EDD_ISOTROPIC, F_EDD_ISOTROPIC];
    model.pgas = vec![pgas0, pgas1];
    model.aux.rsp.erad_rsp = vec![
        3.0 * (1.0e7 + 1.37e5 * 1.0) * v0,
        3.0 * (1.0e7 + 1.37e5 * 3.0) * v1,
    ];
    wk.d_pg_dvol = vec![0.0, -1.25 * pgas1 / v1, -1.25 * pgas0 / v0, 0.0];

    calc_prad(&mut model, &mut wk, 1);
    calc_prad(&mut model, &mut wk, 2);
    calc_hp_face(&mut model, &mut wk, 1);
    calc_hp_face(&mut model, &mut wk, 2);

    // Interior face `i = 1` (`k0 = 1`, `ko = 0`) and surface face `i = 2` (`k0 = 0`).
    let pom_int = model.r[1] * model.r[1] / (2.0 * model.cgrav[1] * model.m[1]);
    let expected_00 = pom_int
        * (model.aux.rsp.vol_rsp[1] * (wk.d_pg_dvol[1] + wk.d_pr_dvol[1])
            + model.pgas[1]
            + model.prad[1]);
    let expected_out = pom_int
        * (model.aux.rsp.vol_rsp[0] * (wk.d_pg_dvol[2] + wk.d_pr_dvol[2])
            + model.pgas[0]
            + model.prad[0]);
    let preadded_00 = pom_int
        * (model.aux.rsp.vol_rsp[1] * (wk.d_pg_dvol[1] + wk.d_pr_dvol[1])
            + (model.pgas[1] + model.prad[1]));
    let preadded_out = pom_int
        * (model.aux.rsp.vol_rsp[0] * (wk.d_pg_dvol[2] + wk.d_pr_dvol[2])
            + (model.pgas[0] + model.prad[0]));

    assert_eq!(wk.dhp_dvol_00[1].to_bits(), expected_00.to_bits());
    assert_eq!(wk.dhp_dvol_out[1].to_bits(), expected_out.to_bits());
    assert_ne!(
        expected_00.to_bits(),
        preadded_00.to_bits(),
        "test inputs must distinguish left-to-right + pgas + prad from +(pgas+prad)"
    );
    assert_ne!(
        expected_out.to_bits(),
        preadded_out.to_bits(),
        "test inputs must distinguish out-cell left-to-right associativity"
    );

    let pom_surf = model.r[0] * model.r[0] / (model.cgrav[0] * model.m[0]);
    let expected_surf = pom_surf
        * (model.aux.rsp.vol_rsp[0] * (wk.d_pg_dvol[2] + wk.d_pr_dvol[2])
            + model.pgas[0]
            + model.prad[0]);
    assert_eq!(wk.dhp_dvol_00[2].to_bits(), expected_surf.to_bits());
    assert_eq!(wk.dhp_dvol_out[2].to_bits(), 0.0_f64.to_bits());
}

fn rsp_two_zone_model(
    nz_div_ibotom: f64,
) -> (StarModel, RspDerivedConsts, RspHydWork) {
    use crate::rsp::config::RspConfig;
    let nz = 2;
    let ctrl = StarControls {
        rsp: RspConfig {
            nz,
            alfa: 1.5,
            efl0: 1.0e2,
            nz_div_ibotom,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let model =
        StarModel::new(nz, Vec::new(), StarJobControls::default(), ctrl);
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nz);
    let wk = RspHydWork::from_model(&model);
    (model, dc, wk)
}

#[test]
fn test_check_omega_ibotom_zero_errors_only_after_w_above_efl0_return() {
    // `check_omega` (`star/private/rsp_step.f90:1538-1549`): with
    // `IBOTOM == 0`, `I = 1` returns at `:1541` when `w > EFL0`, and
    // otherwise reads `PII(NZN+1)`, `Hp_face(NZN+1)` (`#169`).
    let (mut model, dc, mut wk) = rsp_two_zone_model(30.0);
    assert_eq!(dc.ibotom, 0);
    wk.w[1] = 2.0 * dc.efl0;
    check_omega(&mut model, &dc, &mut wk, 1).expect("w > EFL0 returns");
    assert_eq!(wk.w[1].to_bits(), (2.0 * dc.efl0).to_bits());
    wk.w[1] = 0.5 * dc.efl0;
    let e = check_omega(&mut model, &dc, &mut wk, 1)
        .expect_err("IBOTOM == 0 reads past the arrays");
    assert!(matches!(e, StarError::InvalidInput(ref m) if m.contains("#169")));
    // `I = NZN` is outside `I < NZN` and does nothing.
    check_omega(&mut model, &dc, &mut wk, 2).expect("I = NZN");
}

#[test]
fn test_zero_boundaries_errors_when_ibotom_exceeds_nzn() {
    // `zero_boundaries` (`star/private/rsp_step.f90:2066-2068`) writes cell
    // `k = NZN+1-I <= 0` once `IBOTOM > NZN` (`IBOTOM = NZN/0.5 = 4`).
    let (mut model, dc, mut wk) = rsp_two_zone_model(0.5);
    assert_eq!(dc.ibotom, 4);
    let e =
        zero_boundaries(&mut model, &dc, &mut wk).expect_err("IBOTOM > NZN");
    assert!(matches!(e, StarError::InvalidInput(ref m) if m.contains("#169")));

    let (mut model, dc, mut wk) = rsp_two_zone_model(1.0);
    assert_eq!(dc.ibotom, 2);
    model.aux.rsp.chi_rsp = vec![1.0, 2.0];
    zero_boundaries(&mut model, &dc, &mut wk).expect("IBOTOM == NZN");
    assert_eq!(model.aux.rsp.chi_rsp, vec![0.0, 0.0]);
}

#[test]
fn test_do1_specific_volume_nonpositive_vol_is_fatal_mesa_error() {
    // `do1_specific_volume` (`star/private/rsp_step.f90:768-780`) stores
    // `Vol(k)` and stops with `mesa_error` when `Vol <= 0`.
    let (mut model, dc, mut wk) = rsp_two_zone_model(30.0);
    model.dm = vec![1.0e28, 1.0e28];
    model.r = vec![2.0e10, 1.0e10];
    model.r_center = 1.5e10;
    let e = do1_specific_volume(&mut model, &dc, &mut wk, 1)
        .expect_err("r(NZN) < R_center gives Vol < 0");
    assert!(
        matches!(e, StarError::InvalidInput(ref m) if m.contains("mesa_error"))
    );
    assert!(!e.is_retriable());
    assert!(model.aux.rsp.vol_rsp[1] < 0.0);
    assert_eq!(wk.dvol_dr_in[1].to_bits(), 0.0_f64.to_bits());
}
