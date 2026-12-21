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
    assert_eq!(model.prad[1].to_bits(), 0xFFF8_0000_0000_0000);

    model.rho = vec![1.0e-6, 1.0e-6];
    model.aux.rsp.et_rsp = vec![-1.0, 4.0];
    model.aux.rsp.fr_rsp = vec![1.0e5, 1.0e5];
    model.aux.rsp.erad_rsp = vec![1.0e10, 1.0e10];
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    copy_results(&mut model, &dc).expect("copy_results");
    // `star/private/rsp_def.f90:799`: `sqrt(-1.0)` propagates NaN without clamping.
    assert_eq!(model.aux.rsp.et_rsp[0].to_bits(), 0xFFF8_0000_0000_0000);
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
    assert_eq!(model.dq[0].to_bits(), 0xFFF8_0000_0000_0000);
}

/// `copy_results` reads `gradT(2)` for `gradT(1)` (`star/private/rsp_def.f90:814`);
/// with fewer than two zones that read is past the array upstream (#169), so
/// the port stops with an explicit error.
#[test]
fn copy_results_with_one_zone_returns_error_for_out_of_range_gradt_read() {
    use crate::rsp::grid::copy_results;
    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.nz = 1;
    let mut model =
        StarModel::new(1, vec![1], StarJobControls::default(), ctrl);
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 1);
    let err = copy_results(&mut model, &dc).expect_err("NZN < 2");
    assert!(err.to_string().contains("rsp_def.f90:814"), "{err}");
}

/// `copy_results` leaves `gradT_sub_grada` alone: upstream sets it only in
/// the `other_rsp_linear_analysis` branch (`star/private/rsp.f90:444`).
#[test]
fn copy_results_leaves_gradt_sub_grada_untouched() {
    use crate::rsp::grid::copy_results;
    let mut ctrl = StarControls {
        rsp_flag: true,
        ..StarControls::default()
    };
    ctrl.rsp.nz = 2;
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.rho = vec![1.0e-6, 1.0e-6];
    model.aux.rsp.et_rsp = vec![1.0, 4.0];
    model.aux.rsp.erad_rsp = vec![1.0e10, 1.0e10];
    model.aux.rsp.vol_rsp = vec![1.0e6, 1.0e6];
    model.aux.mixing.gradt_sub_grada = vec![-7.0, -9.0];
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    copy_results(&mut model, &dc).expect("copy_results");
    assert_eq!(
        model.aux.mixing.gradt_sub_grada[0].to_bits(),
        (-7.0_f64).to_bits()
    );
    assert_eq!(
        model.aux.mixing.gradt_sub_grada[1].to_bits(),
        (-9.0_f64).to_bits()
    );
    assert_eq!(model.gradt[0].to_bits(), model.gradt[1].to_bits());
}

/// `set_micro_vars` fills `extra_opacity_factor(1:nz)` with `opacity_factor`
/// unless `use_other_opacity_factor` calls the hook
/// (`star/private/micro.f90:152-156`); the hook's values are what `eval1_kap`
/// then reads for a cell (`star/private/rsp_eval_eos_and_kap.f90:662-666`).
#[test]
fn extra_opacity_factor_is_opacity_factor_unless_other_opacity_factor_hook_runs(
) {
    use crate::micro::micro::set_extra_opacity_factor;
    use crate::state::aux_hooks::{StarModelHook, StarModelHookHandle};

    struct ZoneIndexFactor;
    impl StarModelHook for ZoneIndexFactor {
        fn apply(
            &self,
            model: &mut StarModel,
        ) -> Result<(), crate::controls::StarError> {
            for (k, f) in model.aux.extra_opacity_factor.iter_mut().enumerate()
            {
                *f = 2.0 + k as f64;
            }
            Ok(())
        }
    }

    let ctrl = StarControls {
        opacity_factor: 1.25,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(3, vec![1], StarJobControls::default(), ctrl);
    model.aux.other_opacity_factor =
        Some(StarModelHookHandle::new(ZoneIndexFactor));
    set_extra_opacity_factor(&mut model).expect("default fill");
    assert_eq!(model.aux.extra_opacity_factor, vec![1.25; 3]);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_opacity_factor = true;
    }).unwrap();
    set_extra_opacity_factor(&mut model).expect("hook");
    assert_eq!(model.aux.extra_opacity_factor, vec![2.0, 3.0, 4.0]);

    // Upstream's default hook (`star/other/other_opacity_factor.f90:30-39`)
    // when the case installs none.
    model.aux.other_opacity_factor = None;
    set_extra_opacity_factor(&mut model).expect("default hook");
    assert_eq!(model.aux.extra_opacity_factor, vec![1.25; 3]);
}
