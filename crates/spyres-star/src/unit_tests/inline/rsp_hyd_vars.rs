// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for [`calc_prad`] and [`calc_hp_face`]
//! (`star/private/rsp_step.f90:1151-1211`).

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
