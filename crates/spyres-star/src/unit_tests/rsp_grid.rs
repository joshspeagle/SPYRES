// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/grid.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use crate::rsp::grid::copy_from_xh_to_rsp;
use crate::state::model::StarModel;

#[test]
fn test_copy_from_xh_to_rsp_updates_rmid_vol_and_prad() {
    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.nz = 2;
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.r_center = 1.0e11;
    model.ln_r =
        vec![spyres_math::log(1.2e11_f64), spyres_math::log(1.1e11_f64)];
    model.ln_t = vec![spyres_math::log(6.0e3_f64), spyres_math::log(8.0e3_f64)];
    model.lnd = vec![(-18.0_f64), (-17.0_f64)];
    model.dm = vec![1.0e28, 2.0e28];
    model.aux.rsp.erad_rsp = vec![1.0e12, 2.0e12];
    // Transcription check (`star/private/rsp_def.f90:594-619`): `et_rsp`
    // stays bit-identical as loaded without `sqrt(et)^2` round-trip.
    model.aux.rsp.et_rsp = vec![0.0, 2.0];
    model.rmid = vec![0.0, 0.0];
    model.prad = vec![0.0, 0.0];

    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    copy_from_xh_to_rsp(&mut model, &dc).expect("copy_from_xh_to_rsp");

    assert_eq!(model.aux.rsp.et_rsp[1].to_bits(), 2.0_f64.to_bits());
    assert_eq!(
        model.rmid[0].to_bits(),
        (0.5 * (model.r[0] + model.r[1])).to_bits()
    );
    assert_eq!(
        model.rmid[1].to_bits(),
        (0.5 * (model.r[1] + model.r_center)).to_bits()
    );
    assert_eq!(
        model.prad[0].to_bits(),
        (F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[0]
            / model.aux.rsp.vol_rsp[0])
            .to_bits()
    );
    assert_eq!(
        model.prad[1].to_bits(),
        (F_EDD_ISOTROPIC * model.aux.rsp.erad_rsp[1]
            / model.aux.rsp.vol_rsp[1])
            .to_bits()
    );
}

#[test]
fn test_finish_after_build_model_and_copy_results_match_unguarded_upstream() {
    use crate::rsp::grid::{
        copy_results, finish_after_build_model, set_star_vars_rsp,
    };

    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.nz = 2;
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.t = vec![6.0e3, 0.0];
    model.r = vec![1.2e11, 1.1e11];
    model.r_center = 1.0e11;
    model.dm = vec![1.0e28, 1.0e28];
    model.aux.rsp.vol_rsp = vec![1.0e5, 0.0];
    model.aux.rsp.f_edd_rsp = vec![F_EDD_ISOTROPIC, F_EDD_ISOTROPIC];

    finish_after_build_model(&mut model);
    assert!(model.prad[0].is_finite() && model.prad[0] > 0.0);
    // `star/private/rsp_def.f90:447`: divides by Vol(k) unconditionally (0/0 -> NaN).
    assert!(model.prad[1].is_nan());

    model.rho = vec![1.0e-6, 1.0e-6];
    model.aux.rsp.et_rsp = vec![-1.0, 4.0];
    model.aux.rsp.fr_rsp = vec![1.0e5, 1.0e5];
    model.aux.rsp.erad_rsp = vec![1.0e10, 1.0e10];
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    copy_results(&mut model, &dc);
    // `star/private/rsp_def.f90:799`: `sqrt(-1.0)` propagates NaN without clamping.
    assert!(model.aux.rsp.et_rsp[0].is_nan());
    assert_eq!(model.aux.rsp.et_rsp[1].to_bits(), 4.0_f64.to_bits());

    // `star/private/rsp_def.f90:524-527`: divides `dm / sum_dm` without
    // guard; the NaN `Vol(1)` then stops in `mesa_error` (`:559-562`).
    model.dq = vec![0.5, 0.5];
    model.xmstar = 1.0;
    model.dm = vec![0.0, 0.0];
    let err = set_star_vars_rsp(&mut model, &dc)
        .expect_err("NaN Vol stops in mesa_error");
    assert!(err.to_string().contains("set_star_vars"), "{err}");
    assert_eq!(model.xmstar.to_bits(), 0.0_f64.to_bits());
    assert!(model.dq[0].is_nan());
}
