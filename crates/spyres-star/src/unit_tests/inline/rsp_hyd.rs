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
fn test_apply_corrections_returns_signed_xxt_xxc_at_last_running_max_cell() {
    // `apply_corrections` (`star/private/rsp_step.f90:1036-1080`) returns the
    // signed `XXT = DX(IT)/T(k)` and `XXC = DX(IW)/max(1d-99, w(k))` at the
    // cell that last raised `DXXT`/`DXXC`; `HYD` tests `abs()` of them
    // (`:305-306, 312`).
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
    model.r = vec![4.0e11, 3.0e11, 2.0e11, 1.5e11];
    model.v = vec![1.0e5, -2.0e5, 0.5e5, -0.25e5];
    model.aux.rsp.r_start_rsp = vec![3.99e11, 2.99e11, 1.99e11, 1.49e11];
    model.aux.rsp.v_start_rsp = vec![0.9e5, -1.8e5, 0.4e5, -0.2e5];
    model.aux.rsp.erad_rsp = vec![4.0e3, 3.0e3, 2.0e3, 1.0e3];
    model.aux.rsp.fr_rsp = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    model.aux.rsp.et_rsp = vec![4.0e8, 2.25e8, 1.0e8, 0.25];
    let mut wk = RspHydWork::from_model(&model);

    let mut band = RspHydBand::new(nz);
    for i in 1..=nz {
        let k0 = nz - i;
        let (it, iw, ie, il, ir) = RspHydBand::row_indices(i);
        // Negative temperature corrections so the signed `XXT` is negative.
        band.hr[it] = -1.0e2 * (i as f64);
        band.hr[ie] = -5.0 * (i as f64);
        band.hr[il] = 2.5e8 * (i as f64);
        band.hr[ir] = 1.0e8 * ((k0 + 1) as f64);
        band.hr[iw] = if i == 2 { -5.0e4 } else { 5.0e2 };
    }
    let dx = band.hr.clone();
    let c = apply_corrections(&mut model, &dc, &mut wk, &band, 0.3)
        .expect("apply_corrections");

    let kt = usize::try_from(c.kt_max).expect("kT_max");
    let (it, _, _, _, _) = RspHydBand::row_indices(nz + 1 - kt);
    assert_eq!(c.xxt.to_bits(), (dx[it] / model.t[kt - 1]).to_bits());
    assert!(c.xxt < 0.0);
    for i in 1..=nz {
        let (it_i, _, _, _, _) = RspHydBand::row_indices(i);
        assert!((dx[it_i] / model.t[nz - i]).abs() <= c.xxt.abs());
    }
    let kw = usize::try_from(c.kw_max).expect("kW_max");
    let (_, iw, _, _, _) = RspHydBand::row_indices(nz + 1 - kw);
    assert_eq!(
        c.xxc.to_bits(),
        (dx[iw] / f_max_mesa(wk.w[kw - 1], 1.0e-99)).to_bits()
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
    model.lum[0] = f64::from_bits(0x7FF8_0000_0000_0000);
    assert_eq!(get_phot_l_and_r(&model).0.to_bits(), 0x7FF8_0000_0000_0000);
    model.lum[0] = 10.0;
    model.controls.tau_factor = 0.1;
    model.tau_base = 1.0;
    model.l_center = f64::from_bits(0x7FF8_0000_0000_0000);
    model.nz = 1;
    assert_eq!(get_phot_l_and_r(&model).0.to_bits(), 0x7FF8_0000_0000_0000);
    model.nz = 2;
    model.controls.tau_factor = 1.0;

    // `set_1st_iter_r_using_v_start` (`rsp_step.o:0x114ca, 0x114ac`):
    // `eh1 = NaN` in `f_max_mesa(eh1, f_max_mesa(1.0 / ehjt, 1.0))` keeps `src`.
    model.aux.rsp.r_start_rsp = vec![2.0e10, 1.0e10];
    model.aux.rsp.v_start_rsp =
        vec![-1.6e9, f64::from_bits(0x7FF8_0000_0000_0000)];
    model.v_center = 0.0;
    model.dt = 10.0;
    set_1st_iter_r_using_v_start(&mut model);
    assert_eq!(
        model.r[0].to_bits(),
        (2.0e10_f64 + 10.0 * (-1.6e9)).to_bits()
    );
    assert_eq!(model.r[1].to_bits(), 0x7FF8_0000_0000_0000);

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
    // `HYD` zeroes `s% solver_test_partials_k` on entry (`rsp_step.f90:221`)
    // and only restores it on convergence (`:300`), so the `mesa_error` at
    // `:268` leaves it at `0`.
    model.controls.solver_test_partials_k = 5;
    let err = hyd(&mut model, &chem, &dc, &mut wk, &mut band)
        .expect_err("compressing innermost cell must error");
    assert!(matches!(
        err,
        StarError::InvalidInput(ref msg)
            if msg.contains("compressing innermost cell")
    ));
    assert!(!err.is_retriable());
    assert_eq!(model.dt.to_bits(), 2000.0_f64.to_bits());
    assert_eq!(model.controls.solver_test_partials_k, 0);

    // `apply_corrections` `f_max_mesa(wk.w[k0], 1e-99)` (`rsp_step.o:0x12375`)
    // and the `#169` `IBOTOM == 0` out-of-bounds read at `I = 1` in
    // `calc_Chi`, `calc_Eq`, and `calc_source_sink`.
    wk.w[0] = -0.0;
    wk.w[1] = 1.0e5;
    model.aux.rsp.erad_rsp = vec![1.0e12, 1.0e12];
    model.aux.rsp.fr_rsp = vec![1.0e10, 1.0e10];
    model.aux.rsp.v_start_rsp = model.v.clone();
    model.aux.rsp.r_start_rsp = model.r.clone();
    band.hr.fill(0.0);
    let c = apply_corrections(&mut model, &dc, &mut wk, &band, 0.3)
        .expect("apply_corrections");
    assert_eq!(c.xxc.to_bits(), 0.0_f64.to_bits());
    assert_eq!(dc.ibotom, 0);
    for res in [
        calc_chi(&mut model, &dc, &mut wk, 1),
        calc_eq(&mut model, &dc, &mut wk, 1),
        calc_source_sink(&mut model, &dc, &mut wk, 1),
    ] {
        let e = res.expect_err("IBOTOM == 0 at I = 1 reads past the arrays");
        assert!(
            matches!(e, StarError::InvalidInput(ref m) if m.contains("#169"))
        );
    }
    // `I = NZN` takes the zero branch without reading past the arrays.
    calc_chi(&mut model, &dc, &mut wk, 2).expect("I = NZN");
    calc_eq(&mut model, &dc, &mut wk, 2).expect("I = NZN");
    calc_source_sink(&mut model, &dc, &mut wk, 2).expect("I = NZN");
    assert_eq!(model.aux.rsp.chi_rsp[0], 0.0);
    assert_eq!(model.aux.rsp.eq_rsp[0], 0.0);
    assert_eq!(model.aux.rsp.coupl_rsp[0], 0.0);
}

#[test]
fn test_calculate_energies_ignores_rsp2_flag_and_uses_egas_plus_erad() {
    // `calculate_energies` (`star/private/rsp_step.f90:549-560`) has no
    // `RSP2_flag` branch: `ETHE` sums `(egas + erad)*dm` and
    // `total_radiation` uses `WTR, WTR1`.
    use crate::controls::{StarControls, StarJobControls};
    let nz = 2;
    let ctrl = StarControls {
        rsp2_flag: true,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nz, vec![1], StarJobControls::default(), ctrl);
    model.r = vec![2.0e10, 1.0e10];
    model.m = vec![2.0e33, 1.9e33];
    model.dm = vec![1.0e32, 1.9e33];
    model.dt = 10.0;
    model.l_center = 3.0;
    model.lum = vec![5.0, 4.0];
    model.lum_start = vec![7.0, 6.0];
    model.energy = vec![1.0e99, 1.0e99];
    model.aux.rsp.egas_rsp = vec![2.0e12, 3.0e12];
    model.aux.rsp.erad_rsp = vec![5.0e11, 7.0e11];
    model.aux.rsp.et_rsp = vec![0.0, 0.0];
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nz);
    let wk = RspHydWork::from_model(&model);
    let rad = calculate_energies(&mut model, &dc, &wk);
    let ethe =
        0.0 + (3.0e12_f64 + 7.0e11) * 1.9e33 + (2.0e12_f64 + 5.0e11) * 1.0e32;
    assert_eq!(model.aux.rsp.ethe.to_bits(), ethe.to_bits());
    let expected_rad = 10.0 * (3.0 - (dc.wtr * 5.0 + dc.wtr1 * 7.0));
    assert_eq!(rad.to_bits(), expected_rad.to_bits());
}

#[test]
fn test_rsp2_nan_propagation_maxval_and_time_center_boundary() {
    use spyres_autodiff::f_max_mesa;

    use crate::rsp::rsp2::{
        compute_rsp2_uq_face, eval_rsp2_face, eval_rsp2_zone,
        solve_stationary_rsp2_w, Rsp2Config,
    };
    use crate::rsp::rsp2_ad::maxval_mesa_f64;

    // `rsp2` unclamped IEEE `NaN` propagation.
    let cfg = Rsp2Config::default();
    let qnan = f64::from_bits(0x7FF8_0000_0000_0000);
    assert_eq!(
        compute_rsp2_uq_face(1.0, qnan, 5.0e10, 1.0e28).to_bits(),
        0x7FF8_0000_0000_0000
    );
    let z_nan = eval_rsp2_zone(
        qnan,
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
    assert_eq!(z_nan.chi_turb.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(z_nan.source_s.to_bits(), 0x7FF8_0000_0000_0000);
    let f_nan = eval_rsp2_face(
        5.0e10,
        1.0e-5,
        1.0e4,
        1.0e10,
        6.67e-8,
        1.0e33,
        0.4,
        1.0e8,
        qnan,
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
    assert_eq!(f_nan.l_r.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(
        solve_stationary_rsp2_w(
            1.0e4,
            1.0e-5,
            1.0e10,
            1.0e8,
            0.4,
            1.0,
            1.0,
            1.0e8,
            qnan,
            &cfg
        )
        .to_bits(),
        0x7FF8_0000_0000_0000
    );

    // `maxval_mesa_f64` (`hydro_rsp2.o:0x7c17-0x7c94`).
    assert_eq!(maxval_mesa_f64(&[qnan, -5.0, qnan, -2.0]), -2.0);
    assert_eq!(maxval_mesa_f64(&[qnan, qnan]).to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(maxval_mesa_f64(&[0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        maxval_mesa_f64(&[-0.0, 0.0]).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(f_max_mesa(1.0, -0.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(f_max_mesa(0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(f_max_mesa(1.0, qnan).to_bits(), 0x7FF8_0000_0000_0000);

    // The `RSP2` engine routines are tested in `rsp/rsp2_eqns.rs`.
}
