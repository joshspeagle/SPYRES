// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `rsp/hyd.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn test_stepdump_rsp_stats_matches_surface_to_center_negated_scan() {
    // Two shells: k=1 -> i=2 (indices 7..=11), k=2 -> i=1 (indices 2..=6).
    let nz = 2_usize;
    let mut hr = vec![0.0_f64; 1 + NV * nz + 1];
    hr[2] = 3.0; // k=2, j=1 (equ_T)
    hr[6] = -4.0; // k=2, j=5 (equ_r)
    hr[9] = -12.0; // k=1, j=3 (equ_erad) -> largest abs after negation (+12.0)

    let (norm_neg, max_neg, max_k, max_j) = stepdump_rsp_stats(nz, &hr, true);
    let expected_norm = ((9.0_f64 + 16.0 + 144.0) / 10.0).sqrt();
    assert_eq!(norm_neg.to_bits(), expected_norm.to_bits());
    assert_eq!(max_neg.to_bits(), 12.0_f64.to_bits());
    assert_eq!((max_k, max_j), (1, 3));

    let (norm_pos, max_pos, max_k2, max_j2) =
        stepdump_rsp_stats(nz, &hr, false);
    assert_eq!(norm_pos.to_bits(), expected_norm.to_bits());
    assert_eq!(max_pos.to_bits(), (-12.0_f64).to_bits());
    assert_eq!((max_k2, max_j2), (1, 3));
}

#[test]
fn test_stepdump_rsp_stats_handles_zero_vector_with_sentinel_argmax() {
    let hr = vec![0.0_f64; 1 + NV * 2 + 1];
    let (norm, max_v, max_k, max_j) = stepdump_rsp_stats(2, &hr, true);
    assert_eq!(norm.to_bits(), 0.0_f64.to_bits());
    assert_eq!(max_v.to_bits(), 0.0_f64.to_bits());
    assert_eq!((max_k, max_j), (-1, -1));
}

#[test]
fn test_apply_corrections_track_dump_preserves_returns_and_state_bit_for_bit() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::rsp::config::RspConfig;

    let nz = 4_usize;
    let cfg = RspConfig {
        alfa: 1.5,
        efl0: 1.0e2,
        nz_div_ibotom: 0.0,
        ..RspConfig::default()
    };
    let dc = RspDerivedConsts::from_config(&cfg, nz);

    let mut model = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dt = 100.0;
    model.r_center = 1.0e10;
    model.t = vec![4.0e4, 3.0e4, 2.0e4, 1.0e4];
    model.ln_t = model.t.iter().map(|&t| spyres_math::log(t)).collect();
    model.r = vec![4.0e11, 3.0e11, 2.0e11, 1.5e11];
    model.v = vec![1.0e5, -2.0e5, 0.5e5, -0.25e5];
    model.aux.rsp.r_start_rsp = vec![3.99e11, 2.99e11, 1.99e11, 1.49e11];
    model.aux.rsp.v_start_rsp = vec![0.9e5, -1.8e5, 0.4e5, -0.2e5];
    model.aux.rsp.erad_rsp = vec![4.0e3, 3.0e3, 2.0e3, 1.0e3];
    model.aux.rsp.fr_rsp = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    // Zone k0=3 stays <= 1e-2 * efl0; k0=0..=2 start above threshold.
    model.aux.rsp.et_rsp = vec![4.0e8, 2.25e8, 1.0e8, 0.25];
    let wk_init = RspHydWork::from_model(&model);

    let mut band = RspHydBand::new(nz);
    for i in 1..=nz {
        let k0 = nz - i;
        let (it, iw, ie, il, ir) = RspHydBand::row_indices(i);
        band.hr[it] = 1.0e2 * (i as f64);
        band.hr[ie] = -5.0 * (i as f64);
        band.hr[il] = 2.5e8 * (i as f64);
        band.hr[ir] = 1.0e8 * ((k0 + 1) as f64);
        // Force i=2 (k0=2) negative w update to trigger rng reseed branch.
        band.hr[iw] = if i == 2 { -5.0e4 } else { 5.0e2 };
    }

    let mut model_off = model.clone();
    let mut wk_off = wk_init.clone();
    let (dxxt_off, dxxc_off, stats_off) =
        apply_corrections(&mut model_off, &dc, &mut wk_off, &band, 0.3, false);
    assert!(stats_off.is_none());

    let mut model_on = model;
    let mut wk_on = wk_init;
    let (dxxt_on, dxxc_on, stats_on) =
        apply_corrections(&mut model_on, &dc, &mut wk_on, &band, 0.3, true);
    assert!(stats_on.is_some());

    assert_eq!(dxxt_on.to_bits(), dxxt_off.to_bits());
    assert_eq!(dxxc_on.to_bits(), dxxc_off.to_bits());
    for k in 0..nz {
        assert_eq!(model_on.t[k].to_bits(), model_off.t[k].to_bits());
        assert_eq!(model_on.ln_t[k].to_bits(), model_off.ln_t[k].to_bits());
        assert_eq!(model_on.r[k].to_bits(), model_off.r[k].to_bits());
        assert_eq!(model_on.v[k].to_bits(), model_off.v[k].to_bits());
        assert_eq!(
            model_on.aux.rsp.erad_rsp[k].to_bits(),
            model_off.aux.rsp.erad_rsp[k].to_bits()
        );
        assert_eq!(
            model_on.aux.rsp.et_rsp[k].to_bits(),
            model_off.aux.rsp.et_rsp[k].to_bits()
        );
        assert_eq!(
            model_on.aux.rsp.fr_rsp[k].to_bits(),
            model_off.aux.rsp.fr_rsp[k].to_bits()
        );
        assert_eq!(wk_on.w[k].to_bits(), wk_off.w[k].to_bits());
    }
    assert_eq!(
        model_on.aux.rsp.rng.next_f64().to_bits(),
        model_off.aux.rsp.rng.next_f64().to_bits()
    );
}

#[test]
fn test_hyd_f_max_mesa_and_compressing_innermost_cell_error() {
    use crate::controls::{StarControls, StarError, StarJobControls};
    use crate::rsp::config::RspConfig;
    use crate::rsp::hyd_turb::{calc_chi, calc_eq, calc_source_sink};

    let ctrl = StarControls {
        v_flag: true,
        tau_factor: 1.0,
        rsp: RspConfig {
            nz: 2,
            nz_div_ibotom: 30.0,
            use_prad_for_psurf: false,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.r = vec![2.0e10, 1.0e10];
    model.r_center = 0.0;
    model.v = vec![1.0e5, 1.0e5];
    model.v_center = 2.0e5;
    model.lum = vec![0.25, 1.0];
    model.l_center = 0.5;
    model.dt = 2000.0;

    assert_eq!(get_phot_l_and_r(&model).0.to_bits(), 1.0_f64.to_bits());
    model.lum[0] = -0.0;
    assert_eq!(get_phot_l_and_r(&model).0.to_bits(), 1.0_f64.to_bits());
    model.lum[0] = f64::NAN;
    assert!(get_phot_l_and_r(&model).0.is_nan());
    model.lum[0] = 10.0;
    model.controls.tau_factor = 0.1;
    model.tau_base = 1.0;
    model.l_center = f64::NAN;
    model.nz = 1;
    assert!(get_phot_l_and_r(&model).0.is_nan());
    model.nz = 2;
    model.controls.tau_factor = 1.0;

    // `set_1st_iter_r_using_v_start` (`rsp_step.o:0x114ca, 0x114ac`):
    // `eh1 = NaN` in `f_max_mesa(eh1, f_max_mesa(1.0 / ehjt, 1.0))` keeps `src`.
    model.aux.rsp.r_start_rsp = vec![2.0e10, 1.0e10];
    model.aux.rsp.v_start_rsp = vec![-1.6e9, f64::NAN];
    model.v_center = 0.0;
    model.dt = 10.0;
    set_1st_iter_r_using_v_start(&mut model);
    assert_eq!(
        model.r[0].to_bits(),
        (2.0e10_f64 + 10.0 * (-1.6e9)).to_bits()
    );
    assert!(model.r[1].is_nan());

    let mut model3 = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        model.controls.clone(),
    );
    model3.r = vec![3.0e10, 2.0e10, 1.0e10];
    model3.r_center = 0.0;
    model3.v_center = 0.0;
    model3.dt = 10.0;
    model3.aux.rsp.resize(3);
    model3.aux.rsp.r_start_rsp = vec![3.0e10, 2.0e10, 1.0e10];
    model3.aux.rsp.v_start_rsp = vec![-1.6e9, 0.0, f64::NAN];
    set_1st_iter_r_using_v_start(&mut model3);
    assert_eq!(
        model3.r[0].to_bits(),
        (3.0e10_f64 + 5.0 * (-1.6e9)).to_bits()
    );

    // `hyd` compressing innermost cell fails instead of clamping `model.dt`.
    model.r = vec![2.0e10, 1.0e10];
    model.v = vec![1.0e5, 1.0e5];
    model.v_center = 2.0e5;
    model.dt = 2000.0;
    model.t = vec![1.0e5, 2.0e5];
    model.ln_t = vec![spyres_math::log(1.0e5), spyres_math::log(2.0e5)];
    model.rho = vec![1.0e-5, 2.0e-5];
    model.lnd = vec![spyres_math::log(1.0e-5), spyres_math::log(2.0e-5)];
    model.dm = vec![1.0e28, 1.0e28];
    model.dm_bar = vec![5.0e27, 1.0e28];
    model.m = vec![1.0e33, 1.0e33 - 1.0e28];
    model.m_grav = model.m.clone();
    model.m_center = model.m[1] - model.dm[1];
    model.peos = vec![1.0e12, 2.0e12];
    model.pgas = model.peos.clone();
    model.prad = vec![1.0e9, 2.0e9];
    model.aux.rsp.erad_rsp = vec![1.0e12, 1.0e12];
    model.aux.rsp.fr_rsp = vec![1.0e10, 1.0e10];
    model.aux.rsp.et_rsp = vec![1.0e8, 1.0e8];
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, 2);
    let mut wk = RspHydWork::from_model(&model);
    let mut band = RspHydBand::new(2);
    let chem = RspChemCache::from_xa(&[1], vec![1.0]).expect("chem");
    let err = hyd(&mut model, &chem, &dc, &mut wk, &mut band)
        .expect_err("compressing innermost cell must error");
    assert!(matches!(
        err,
        StarError::ConvergenceFailure(ref msg)
            if msg.contains("compressing innermost cell")
    ));
    assert_eq!(model.dt.to_bits(), 2000.0_f64.to_bits());

    // `apply_corrections` `f_max_mesa(wk.w[k0], 1e-99)` (`rsp_step.o:0x12375`)
    // and `#169` `ibotom == 0` guard in `hyd_turb`.
    wk.w[0] = -0.0;
    wk.w[1] = 1.0e5;
    model.aux.rsp.erad_rsp = vec![1.0e12, 1.0e12];
    model.aux.rsp.fr_rsp = vec![1.0e10, 1.0e10];
    model.aux.rsp.v_start_rsp = model.v.clone();
    model.aux.rsp.r_start_rsp = model.r.clone();
    band.hr.fill(0.0);
    let (_, _, stats) =
        apply_corrections(&mut model, &dc, &mut wk, &band, 0.3, true);
    assert!(stats.is_some());
    assert_eq!(dc.ibotom, 0);
    calc_chi(&mut model, &dc, &mut wk, 1);
    calc_eq(&mut model, &dc, &mut wk, 1);
    calc_source_sink(&mut model, &dc, &mut wk, 1);
    assert_eq!(model.aux.rsp.chi_rsp[1], 0.0);
    assert_eq!(model.aux.rsp.eq_rsp[1], 0.0);
    assert_eq!(model.aux.rsp.coupl_rsp[1], 0.0);
}

#[test]
fn test_rsp2_nan_propagation_maxval_and_time_center_boundary() {
    use spyres_autodiff::f_max_mesa;

    use crate::controls::{StarControls, StarJobControls};
    use crate::rsp::rsp2::{
        compute_rsp2_uq_face, eval_rsp2_face, eval_rsp2_zone,
        solve_stationary_rsp2_w, Rsp2Config,
    };
    use crate::rsp::rsp2_ad::{
        build_rsp2_ad_work, eval_rsp2_hp_face_ad, maxval_mesa_f64,
    };
    use crate::rsp::rsp2_eqns::{
        eval_rsp2_hp_face_zone, eval_rsp2_profile_equations,
    };
    use crate::rsp::rsp2_remesh::remesh_for_rsp2;
    use crate::state::star_ad::StarAdOrder1;

    // `rsp2` unclamped IEEE `NaN` propagation.
    let cfg = Rsp2Config::default();
    assert!(compute_rsp2_uq_face(1.0, f64::NAN, 5.0e10, 1.0e28).is_nan());
    let z_nan = eval_rsp2_zone(
        f64::NAN,
        1.0e4,
        1.0e-5,
        1.0e10,
        1.0e8,
        0.4,
        1.0,
        1.0,
        1.0e8,
        0.5,
        5.1e10,
        5.0e10,
        0.0,
        0.0,
        1.0e28,
        0.0,
        &cfg,
    );
    assert!(z_nan.chi_turb.is_nan() && z_nan.source_s.is_nan());
    let f_nan = eval_rsp2_face(
        5.0e10,
        1.0e-5,
        1.0e4,
        1.0e10,
        6.67e-8,
        1.0e33,
        0.4,
        1.0e8,
        f64::NAN,
        1.0e5,
        1.0e5,
        1.0e16,
        1.1e16,
        23.0,
        23.1,
        0.0,
        0.0,
        1.0e28,
        &cfg,
    );
    assert!(f_nan.l_r.is_nan());
    assert!(solve_stationary_rsp2_w(
        1.0e4,
        1.0e-5,
        1.0e10,
        1.0e8,
        0.4,
        1.0,
        1.0,
        1.0e8,
        f64::NAN,
        &cfg
    )
    .is_nan());

    // `maxval_mesa_f64` (`hydro_rsp2.o:0x7c17-0x7c94`).
    assert_eq!(maxval_mesa_f64(&[f64::NAN, -5.0, f64::NAN, -2.0]), -2.0);
    assert!(maxval_mesa_f64(&[f64::NAN, f64::NAN]).is_nan());
    assert_eq!(maxval_mesa_f64(&[0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        maxval_mesa_f64(&[-0.0, 0.0]).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(f_max_mesa(1.0, -0.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(f_max_mesa(0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert!(f_max_mesa(1.0, f64::NAN).is_nan());

    // `rsp2_ad` & `rsp2_eqns`: `dlnp == 0` no HSE fallback, `StarAdOrder1::max`,
    // `wrap_opt_time_center_v_p1` at center, and `NaN` scale propagation.
    let mut ctrl = StarControls {
        v_flag: true,
        rsp2_flag: true,
        mixing_length_alpha: 1.5,
        using_velocity_time_centering: true,
        ..StarControls::default()
    };
    ctrl.rsp2.assume_hse = false;
    ctrl.rsp2.num_outermost_cells_forced_nonturbulent = 0;
    ctrl.rsp2.nz_div_ibotom = 0.0;
    let mut model =
        StarModel::new(3, Vec::new(), StarJobControls::default(), ctrl);
    model.dm = vec![1.0e28; 3];
    model.dm_bar = vec![0.5e28, 1.0e28, 1.0e28];
    model.m = vec![1.0e33, 9.9e32, 9.8e32];
    model.r = vec![7.0e10, 6.0e10, 5.0e10];
    model.ln_r = model.r.iter().map(|&r| spyres_math::log(r)).collect();
    model.ln_r_start = model.ln_r.clone();
    model.r_center = 0.0;
    model.v = vec![1.0e4, 2.0e4, 3.0e4];
    model.v_start = model.v.clone();
    model.v_center = 9.0e5;
    model.t = vec![1.0e5, 2.0e5, 3.0e5];
    model.ln_t = model.t.iter().map(|&t| spyres_math::log(t)).collect();
    model.rho = vec![1.0e-5, 2.0e-5, 3.0e-5];
    model.lnd = model.rho.iter().map(|&d| spyres_math::log(d)).collect();
    model.lnd_start = model.lnd.clone();
    model.peos = vec![1.0e11, 1.0e11, 1.0e11];
    model.ln_peos = vec![spyres_math::log(1.0e11); 3];
    model.ln_peos_ad = model
        .ln_peos
        .iter()
        .map(|&v| StarAdOrder1::constant(v))
        .collect();
    model.cp = vec![1.0e8; 3];
    model.chi_t = vec![1.0; 3];
    model.chi_rho = vec![1.0; 3];
    model.grada = vec![0.4; 3];
    model.opacity = vec![1.0; 3];
    model.csound = vec![1.0e6; 3];
    model.energy = vec![1.0e12; 3];
    model.energy_start = model.energy.clone();
    model.cgrav = vec![6.67430e-8; 3];
    model.dt = 10.0;
    model.aux.rsp.resize(3);
    model.aux.rsp.et_rsp = vec![1.0e10; 3];
    model.aux.rsp.w_start = vec![1.0e5; 3];
    model.aux.rsp.hp_face = vec![1.0e9; 3];
    model.lum = vec![1.0e35; 3];
    model.lum_start = vec![0.0; 3];

    assert!(!eval_rsp2_hp_face_ad(&model, 1).val.is_finite());
    assert!(!eval_rsp2_hp_face_zone(&model, 1).is_finite());

    let wk_vc = build_rsp2_ad_work(&mut model);
    let eq_vc_nz = model.aux.eq_ad[2].val;
    // `compute_d_v_div_r` (`star/private/hydro_rsp2.f90:648`) uses
    // `r_p1 = 1` with `v_p1 = v_center`, while `wrap_opt_time_center_v_p1`
    // (`star/private/auto_diff_support.f90:1192`) uses `v_tc_p1 = 0`.
    let r2 = model.r[2];
    let hp_cell = model.aux.rsp.hp_face[2];
    let f_chi = (16.0 / 3.0)
        * PI
        * (model.controls.rsp2.alfam * model.controls.mixing_length_alpha)
        / model.dm[2];
    let r2_3 = r2 * r2 * r2;
    let r6 = (r2_3 * r2_3 + 0.0) * 0.5;
    let dv_div_r = model.v[2] / r2 - model.v_center / 1.0;
    let dv_div_r_tc = model.v[2] / r2;
    let d2 = model.rho[2];
    let expected_chi = d2
        * d2
        * r6
        * dv_div_r
        * hp_cell
        * model.aux.rsp.et_rsp[2].sqrt()
        * f_chi;
    let expected_eq =
        expected_chi * dv_div_r_tc * (spyres_const::PI4 / model.dm[2]);
    assert!((eq_vc_nz - expected_eq).abs() <= 1.0e-15 * expected_eq.abs());
    model.v_center = 0.0;
    let _ = build_rsp2_ad_work(&mut model);
    assert_ne!(eq_vc_nz.to_bits(), model.aux.eq_ad[2].val.to_bits());
    assert!(wk_vc.lt[0].val.is_finite());

    let res = eval_rsp2_profile_equations(&mut model);
    assert!(res.equ_l.iter().all(|x| x.is_nan()));
    assert!(res.equ_etrb.iter().all(|x| x.is_nan()));

    model.r_center = f64::NAN;
    let _ = build_rsp2_ad_work(&mut model);
    assert!(model.aux.eq_ad[2].val.is_nan());
    assert!(remesh_for_rsp2(&mut model).is_err());
}
