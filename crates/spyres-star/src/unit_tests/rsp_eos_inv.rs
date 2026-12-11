// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/eos_inv.rs`.

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::zams::load_zams_model;
use crate::rsp::eos_inv::get_surf_p_t_kap;
use crate::rsp::eos_kap::RspChemCache;

/// `get_surf_P_T_kap` passes its unassigned `intent(out)` `Teff` to the
/// atmosphere (`star/private/rsp_eval_eos_and_kap.f90:817-822`): undefined
/// upstream, so the port returns an explicit error (`#169`).
#[test]
fn get_surf_p_t_kap_errors_on_undefined_upstream_teff() {
    let model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let chem = RspChemCache::from_model_zone0(&model).expect("chem cache");
    let r0 = spyres_math::exp(model.ln_r[0]);
    let err = get_surf_p_t_kap(
        &model,
        &chem,
        model.mstar,
        r0,
        model.lum[0],
        2.0 / 3.0,
        1.0e-2,
    )
    .expect_err("undefined Teff must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err}");
    assert!(err.to_string().contains("undefined Teff"), "{err}");
}

#[test]
fn test_eos_inv_updates_vol_rsp_and_roundtrips_t_rho() {
    use crate::rsp::eos_inv::{
        eval1_gamma_pt_get_rho, eval1_mesa_rho_given_pt, eval1_mesa_t_given_dp,
        set_rho_for_new_pgas, set_t_for_new_energy, set_t_for_new_pgas,
    };

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let chem = RspChemCache::from_model_zone0(&model).expect("chem cache");
    let k = 0_usize;
    let p_tot = model.pgas[k] + model.prad[k];
    let t0 = model.t[k];
    let rho0 = model.rho[k];

    let rho_guess = eval1_gamma_pt_get_rho(&chem, p_tot, t0)
        .expect("eval1_gamma_pt_get_rho");
    let rho_inv = eval1_mesa_rho_given_pt(&model, &chem, p_tot, t0, rho_guess)
        .expect("eval1_mesa_rho_given_pt");
    assert!((rho_inv - rho0).abs() / rho0 < 1.0e-9);

    let t_inv =
        eval1_mesa_t_given_dp(&model, &chem, 1.0 / rho_inv, p_tot, t0 * 1.01)
            .expect("eval1_mesa_t_given_dp");
    assert!((t_inv - t0).abs() / t0 < 1.0e-9);

    // `star/private/rsp_eval_eos_and_kap.f90:889`: sets Vol(k) = 1 / rho(k).
    model.aux.rsp.vol_rsp[k] = -1.0;
    set_rho_for_new_pgas(&mut model, &chem, k).expect("set_rho_for_new_pgas");
    assert_eq!(
        model.aux.rsp.vol_rsp[k].to_bits(),
        (1.0 / model.rho[k]).to_bits()
    );

    model.t[k] = t0 * 1.01;
    set_t_for_new_pgas(&mut model, &chem, k).expect("set_t_for_new_pgas");
    assert!((model.t[k] - t0).abs() / t0 < 1.0e-9);

    model.t[k] = t0 * 0.99;
    set_t_for_new_energy(&mut model, &chem, k, 1.0e-11, 1.0e-11)
        .expect("set_t_for_new_energy");
    assert!((model.t[k] - t0).abs() / t0 < 1.0e-9);
}
