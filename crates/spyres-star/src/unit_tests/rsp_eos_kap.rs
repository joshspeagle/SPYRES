// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/eos_kap.rs`.

use crate::rsp::eos_kap::compute_standard_metals_xa;
use spyres_const::CRAD;

#[test]
fn initial_he3_equal_to_initial_y_is_an_error_as_upstream() {
    // rsp_eval_eos_and_kap.f90:80 requires initial_he3 < initial_y.
    let (x, z) = (0.7, 0.02);
    let y = 1.0 - (x + z);
    let err = compute_standard_metals_xa(&[0], x, z, y, 6, false)
        .expect_err("initial_he3 == initial_y");
    assert!(err.to_string().contains(">= initial_y"), "{err}");
}

#[test]
fn store_eos_cell_updates_mu_entropy_and_left_to_right_prad() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::micro::micro::get_or_load_net;
    use crate::rsp::eos_kap::{eval_mesa_eos_and_kap, RspChemCache};
    use crate::state::model::StarModel;
    use spyres_eos::{I_CV, I_GAMMA3, I_LN_S, I_MU};

    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let job = StarJobControls {
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(1, net.chem_id.clone(), job, ctrl);
    model.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.zbase = 0.007;
    }).unwrap();
    let chem =
        RspChemCache::from_controls(&net.chem_id, &model.job, &model.controls)
            .expect("chem");
    model.xa.copy_from_slice(&chem.xa);

    // `rsp_eval_eos_and_kap.f90:218-219` round-trips `T` via `store_T_in_xh`
    // (`star_utils.f90:541`, `log(T)`) and `get_T_and_lnT_from_xh` (`:498`,
    // `exp(lnT)`), then `store_eos_for_cell` (`micro.f90:453,464`) computes
    // `crad * T*T*T*T / 3d0` left-to-right from `s% T(k)`.
    let t_in = 10_031.5_f64;
    let vol = 1.0 / 3.5e-8_f64;
    let k = 0_usize;
    model.mu[k] = -1.0;
    model.ln_s[k] = -1.0;
    model.entropy[k] = -1.0;

    eval_mesa_eos_and_kap(&mut model, &chem, Some(k), t_in, vol)
        .expect("eval_mesa_eos_and_kap");

    let t_st = spyres_math::exp(spyres_math::log(t_in));
    let expected_prad = ((((CRAD * t_st) * t_st) * t_st) * t_st) / 3.0;
    let pow4_prad = CRAD * spyres_math::powi_f90(t_st, 4) / 3.0;
    assert_eq!(model.t[k].to_bits(), t_st.to_bits());
    assert_eq!(model.prad[k].to_bits(), expected_prad.to_bits());
    assert_ne!(model.prad[k].to_bits(), pow4_prad.to_bits());
    assert_eq!(
        model.peos[k].to_bits(),
        (model.prad[k] + model.pgas[k]).to_bits()
    );
    assert_eq!(model.mu[k].to_bits(), model.eos_res[k][I_MU].to_bits());
    assert_eq!(model.ln_s[k].to_bits(), model.eos_res[k][I_LN_S].to_bits());
    assert_eq!(
        model.entropy[k].to_bits(),
        spyres_math::exp(model.ln_s[k]).to_bits()
    );
    assert_eq!(model.cv[k].to_bits(), model.eos_res[k][I_CV].to_bits());
    assert_eq!(
        model.gamma3[k].to_bits(),
        model.eos_res[k][I_GAMMA3].to_bits()
    );
}

#[test]
fn compute_standard_metals_xa_nan_matches_mesa_min_max_operand_order() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::micro::micro::get_or_load_net;
    use crate::rsp::eos_kap::{eval1_mesa_eos_and_kap, RspChemCache};
    use crate::state::model::StarModel;
    use spyres_chem::NuclideCatalog;

    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let catalog = NuclideCatalog::builtin_ref();
    let idx = |name: &str| {
        net.chem_id
            .iter()
            .position(|&cid| {
                catalog.get_by_id(cid).is_some_and(|i| i.name == name)
            })
            .expect(name)
    };

    // `f_max_mesa(f_min_mesa(1.0, NaN), 0.0) == 0.0` sets initial_x = 0.0.
    let xa_nan_x =
        compute_standard_metals_xa(&net.chem_id, f64::NAN, 0.02, -1.0, 6, true)
            .expect("NaN rsp_x falls back to 0.0");
    assert_eq!(xa_nan_x[idx("h1")].to_bits(), 0.0_f64.to_bits());
    assert!(
        ((xa_nan_x[idx("he3")] + xa_nan_x[idx("he4")]) - 0.98).abs() < 1.0e-14
    );
    assert!((xa_nan_x.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);

    // `f_max_mesa(f_min_mesa(1.0, NaN), 0.0) == 0.0` sets initial_z = 0.0.
    let xa_nan_z =
        compute_standard_metals_xa(&net.chem_id, 0.70, f64::NAN, -1.0, 6, true)
            .expect("NaN rsp_z falls back to 0.0");
    assert_eq!(xa_nan_z[idx("h1")].to_bits(), 0.70_f64.to_bits());
    assert!(
        ((xa_nan_z[idx("he3")] + xa_nan_z[idx("he4")]) - 0.30).abs() < 1.0e-14
    );

    // Non-cell `eval1_mesa_eos_and_kap` computes `csnd` without panic/clamping.
    let mut model = StarModel::new(
        1,
        net.chem_id.clone(),
        StarJobControls {
            initial_zfracs: 6,
            ..StarJobControls::default()
        },
        StarControls {
            rsp_flag: true,
            rsp_x: 0.70,
            rsp_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
    );
    model.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.zbase = 0.02;
    }).unwrap();
    let chem =
        RspChemCache::from_controls(&net.chem_id, &model.job, &model.controls)
            .expect("chem");
    let out = eval1_mesa_eos_and_kap(
        &mut model,
        &chem,
        None,
        true,
        1.0e4,
        1.0 / 1.0e-7,
    )
    .expect("non-cell eval1_mesa_eos_and_kap");
    assert!(out.csnd > 0.0 && out.csnd.is_finite());
}
