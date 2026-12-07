// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `eval/surface_corr.rs`.

use crate::eval::scaling::{DELTA_NU_SUN, NU_MAX_SUN};
use spyres_math::pow;
use spyres_star::controls::StarError;

use crate::eval::surface_corr::*;

#[test]
fn eval_combined_corr_matches_mesa_oracle_bit_exact() {
    // 4 radial modes with `correction_factor = 1.0`.
    let obs4 = [1998.5, 2132.1, 2264.8, 2396.2];
    let sig4 = [0.15, 0.20, 0.18, 0.25];
    let mod4 = [2000.0, 2135.0, 2270.0, 2405.0];
    let ine4 = [1.0e-7, 8.0e-8, 6.0e-8, 5.0e-8];
    let (corr4, a3_4, a1_4) =
        eval_combined_corr(&obs4, &sig4, &mod4, &ine4, 1.0);
    assert_eq!(a3_4.to_bits(), 0xBC88_AD09_2FB9_7D10);
    assert_eq!(a1_4.to_bits(), 0x3F3A_2A2B_4A86_4020);
    let expected_corr4: [u64; 4] = [
        0x409F_3A49_75AB_6799,
        0x40A0_A842_AF9D_5F25,
        0x40A1_B12C_2561_5F0D,
        0x40A2_B8D2_6ECE_08A8,
    ];
    for (got, want) in corr4.iter().zip(expected_corr4) {
        assert_eq!(got.to_bits(), want);
    }

    // 5 mixed-degree modes with `correction_factor = 0.75`.
    let obs5 = [1911.10, 2045.80, 2179.95, 1976.55, 2111.73];
    let sig5 = [0.17, 0.21, 0.19, 0.23, 0.26];
    let mod5 = [1912.34, 2048.19, 2183.77, 1978.41, 2114.62];
    let ine5 = [1.13e-7, 8.72e-8, 6.45e-8, 9.91e-8, 7.34e-8];
    let (corr5, a3_5, a1_5) =
        eval_combined_corr(&obs5, &sig5, &mod5, &ine5, 0.75);
    assert_eq!(a3_5.to_bits(), 0xBC7E_E11A_9D24_5260);
    assert_eq!(a1_5.to_bits(), 0x3F12_2337_7915_4380);
    let expected_corr5: [u64; 5] = [
        0x409D_DD59_01E8_240D,
        0x409F_FA01_385A_E5D8,
        0x40A1_09CA_492F_2448,
        0x409E_E46B_89C9_BDED,
        0x40A0_80BB_A9F5_54D5,
    ];
    for (got, want) in corr5.iter().zip(expected_corr5) {
        assert_eq!(got.to_bits(), want);
    }
}

#[test]
fn eval_combined_corr_preserves_unclamped_singular_ieee() {
    // Empty input gives `0.0 / 0.0 -> NaN`.
    let (empty_corr, empty_a3, empty_a1) =
        eval_combined_corr(&[], &[], &[], &[], 1.0);
    assert_eq!(empty_corr, [] as [f64; 0]);
    assert!(empty_a3.is_nan() && empty_a1.is_nan());

    // Single mode or identical columns yield exact zero determinant -> non-finite.
    let (sing_corr, sing_a3, sing_a1) =
        eval_combined_corr(&[1024.25], &[0.5], &[1024.0], &[0.5], 1.0);
    assert!(!sing_a3.is_finite() && !sing_a1.is_finite());
    assert!(!sing_corr[0].is_finite());

    // Zero sigma / zero inertia is not clamped to 1e-30.
    let (z_corr, z_a3, z_a1) = eval_combined_corr(
        &[1999.0, 2134.0],
        &[0.0, 0.2],
        &[2000.0, 2135.0],
        &[1.0e-7, 8.0e-8],
        1.0,
    );
    assert!(!z_a3.is_finite() || !z_a1.is_finite());
    assert!(z_corr.iter().any(|v| !v.is_finite()));
}

#[test]
fn eval_kjeldsen_corr_matches_mesa_oracle_and_left_assoc_order() {
    // Observed l=0 targets from `example_astero/inlist_astero_search_controls:72-86`
    // and `correction_b = 4.25` (`:326`), with uniform -1.75 uHz shift so both
    // `correction_r` and negative `a_div_r` are exercised and `(b * avg_mod) / avg_obs`
    // differs from `b * (avg_mod / avg_obs)` by 1 ULP (`astero/private/astero_support.f90:209`).
    // Expected hex bits are pinned from `benchmarks/fortran_mesa/astero_surface_ratios_oracle/expected.txt`.
    const ORACLE_DNU_MOD: u64 = 0x404C_23BB_BBBB_BBBA;
    const ORACLE_KJELDSEN_R: u64 = 0x3FF0_0929_C5B7_6712;
    const ORACLE_KJELDSEN_A_DIV_R: u64 = 0xBFDC_5824_E586_E9D8;
    let l0_obs = [
        799.70, 855.30, 909.92, 965.16, 1021.81, 1078.97, 1135.32, 1192.12,
        1250.12,
    ];
    let l0_mod: Vec<f64> = l0_obs.iter().map(|&f| f - 1.75).collect();
    let l0_in = [1.0e-7; 9];
    let b = 4.25;
    let delta_nu = 56.28;
    let nu_max = 1010.0;
    let (_, a_div_r, r_scale) = eval_kjeldsen_corr(
        &l0_obs,
        &l0_mod,
        &l0_in,
        &[],
        delta_nu,
        &l0_mod,
        &l0_in,
        nu_max,
        b,
        1.0,
    );
    assert_eq!(r_scale.to_bits(), ORACLE_KJELDSEN_R);
    assert_eq!(a_div_r.to_bits(), ORACLE_KJELDSEN_A_DIV_R);

    // Verify alternative parenthesization `b * (avg_mod / avg_obs)` differs from upstream.
    let avg_obs = l0_obs.iter().fold(0.0, |acc, &x| acc + x) / 9.0;
    let avg_mod = l0_mod.iter().fold(0.0, |acc, &x| acc + x) / 9.0;
    let dnu_mod = f64::from_bits(ORACLE_DNU_MOD);
    let alt_r_grouped =
        (b - 1.0) / (b * (avg_mod / avg_obs) - dnu_mod / delta_nu);
    assert_ne!(r_scale.to_bits(), alt_r_grouped.to_bits());
}

#[test]
fn kjeldsen_minus_one_sentinels_and_nonpos_r_regression_snapshot() {
    // Self-derived regression snapshot (`#145`): verifies upstream
    // `-1.0` sentinel returns (`extras_support.f90:78-79`,
    // `astero_support.f90:182-183,193,206`), preserved `r <= 0` (`:210`),
    // unclamped `nu_max <= 0` shift (`:744`), and explicit error when
    // `norders < nl(0)` (`:660-663`, `#169`).
    let obs = [1000.0, 1100.0];
    let mod_f = [1001.0, 1102.0];
    let ine = [1.0e-7, 1.0e-7];
    let ord = [10.0, 11.0];

    for (o, m, dnu, nmax, cf) in [
        (&[][..], &[][..], 100.0, 1050.0, 1.0),
        (&obs[..], &mod_f[..], 100.0, 1050.0, 0.0),
        (&obs[..], &mod_f[..], 0.0, 1050.0, 1.0),
        (&obs[..], &mod_f[..], 100.0, 0.0, 1.0),
        (&[-1.0, -2.0][..], &mod_f[..], 100.0, 1050.0, 1.0),
        (&obs[..1], &mod_f[..1], 100.0, 1050.0, 1.0),
    ] {
        let (corr, adr, cr) = eval_kjeldsen_corr(
            o,
            m,
            &ine[..m.len()],
            &ord[..m.len()],
            dnu,
            m,
            &ine[..m.len()],
            nmax,
            4.25,
            cf,
        );
        assert_eq!(adr, -1.0);
        assert_eq!(cr, -1.0);
        if nmax == 0.0 && cf > 0.0 && !m.is_empty() {
            // `astero_support.f90:744` does not guard `nu_max <= 0`.
            assert_eq!(corr[0], f64::NEG_INFINITY);
        }
    }

    // Tightly clustered `obs` yields `norders < nl(0)` -> explicit error.
    let err_short = eval_kjeldsen_params_with_solar(
        &[1000.0, 1010.0, 1020.0],
        &[1001.0, 1011.0, 1021.0],
        &[],
        100.0,
        1050.0,
        4.25,
        1.0,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )
    .expect_err("norders < nl(0) must error");
    assert!(
        matches!(err_short, StarError::InvalidInput(ref m) if m.contains("#169"))
    );

    let neg_r_mod = [100.0, 700.0];
    let (corr_neg, adr_neg, cr_neg) = eval_kjeldsen_corr(
        &obs, &neg_r_mod, &ine, &ord, 100.0, &neg_r_mod, &ine, 1050.0, 4.25,
        1.0,
    );
    let dnu_m = 600.0_f64;
    let avg_obs = 1050.0_f64;
    let avg_mod = 400.0_f64;
    let want_r = (4.25 - 1.0) / (4.25 * avg_mod / avg_obs - dnu_m / 100.0);
    assert!(want_r < 0.0);
    assert_eq!(adr_neg, -1.0);
    assert_eq!(cr_neg.to_bits(), want_r.to_bits());
    assert_eq!(
        corr_neg[0].to_bits(),
        (100.0 - pow(100.0 / 1050.0, 4.25)).to_bits()
    );
    let (dnu_opt, _, _) = eval_kjeldsen_params_with_solar(
        &obs,
        &neg_r_mod,
        &ord,
        100.0,
        1050.0,
        4.25,
        1.0,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )
    .expect("neg r params");
    assert_eq!(dnu_opt, Some(dnu_m));
}

#[test]
fn test_estimate_l0_n_obs_matches_mesa_init_obs_data_orders() {
    assert_eq!(estimate_l0_n_obs(&[], 135.0), [] as [f64; 0]);
    let got = estimate_l0_n_obs(&[1890.0, 2025.0, 2160.0], 135.0);
    assert_eq!(got, vec![14.0, 15.0, 16.0]);
}

#[test]
fn astero_lib_kjeldsen_radial_and_l0_inertia_helpers_match_fortran() {
    let l0_f = [1000.0, 1100.0, 1200.0];
    let l0_i = [2.0e-8, 4.0e-8, 8.0e-8];
    let alfa = (1025.0 - 1000.0) / (1100.0 - 1000.0);
    let beta = 1.0 - alfa;
    let want = alfa * l0_i[1] + beta * l0_i[0];
    assert_eq!(
        astero_interpolate_l0_inertia(1025.0, &l0_f, &l0_i).to_bits(),
        want.to_bits()
    );

    let l0_obs = [-1.0, 1100.0, 1200.0];
    let mut corr = vec![-999.0; 3];
    astero_get_kjeldsen_radial_freq_corr(
        -2.5, 4.9, 1150.0, 1.0, true, &l0_obs, &l0_f, &mut corr, &l0_i,
    );
    assert_eq!(corr[0], -999.0);
    let expected1 = 1100.0 + (-2.5) * pow(1100.0 / 1150.0, 4.9);
    assert_eq!(corr[1].to_bits(), expected1.to_bits());
}

#[test]
fn pr_b3_surface_corr_helpers_ratios_and_unclamped_singular_paths() {
    use crate::eval::ratios_chi2::{
        eval_astero_chi2, eval_frequency_ratios_r02_with_dnu, AsteroChi2Weights,
    };
    use crate::inlist::controls::AsteroSearchControls;

    // 1. `power_law` & `sonoi` analytical derivatives match dual evaluations.
    let (pv, pda, pdb) = power_law(2500.0, 3090.0, -3.5e-3, 4.5);
    let r = 2500.0 / 3090.0;
    assert_eq!(pv.to_bits(), (-3.5e-3 * pow(r, 4.5)).to_bits());
    assert!((pda - pow(r, 4.5)).abs() < 1.0e-15);
    assert!((pdb - pv * spyres_math::log(r)).abs() < 1.0e-15);

    let (sv, sda, sdb) = sonoi(2500.0, 3090.0, -4.0e-3, 7.0);
    let rb = pow(r, 7.0);
    let want_sv = -4.0e-3 * 3090.0 * (1.0 - 1.0 / (1.0 + rb));
    assert!((sv - want_sv).abs() < 1.0e-12);
    assert!(sda > 0.0 && sdb.is_finite());

    // 2. Unclamped singular cubic, power_law, and sonoi yield `NaN` parameters
    // (`astero_support.f90:865-905, 1086-1091, 1215-1220`).
    let (cc, a3) = eval_cubic_corr(
        &[2000.0, 2100.0],
        &[0.1, 0.1],
        &[0.0, 0.0],
        &[1.0e-7, 1.0e-7],
        1.0,
    );
    assert!(a3.is_nan() && cc.iter().all(|v| v.is_nan()));
    let (_, pa, pb) = eval_power_law_corr(
        &[2000.0, 2000.0],
        &[0.1, 0.1],
        &[2000.0, 2000.0],
        &[1.0e-7, 1.0e-7],
        &[2000.0, 2000.0],
        &[1.0e-7, 1.0e-7],
        2000.0,
        1.0,
    );
    assert_eq!(pa.to_bits(), (-5.25_f64).to_bits());
    assert_eq!(pb.to_bits(), 5.37_f64.to_bits());
    let (_, sa, sb) = eval_sonoi_corr(
        &[2000.0, 2000.0],
        &[0.1, 0.1],
        &[2000.0, 2000.0],
        &[1.0e-7, 1.0e-7],
        &[2000.0, 2000.0],
        &[1.0e-7, 1.0e-7],
        2000.0,
        1.0,
    );
    assert_eq!(sa.to_bits(), (-3.59e-3_f64).to_bits());
    assert_eq!(sb.to_bits(), 11.26_f64.to_bits());

    // 3. `get_kjeldsen_nonradial_freq_corr` skips negative `l_obs`.
    let l_obs = [-1.0, 2070.0];
    let l_freq = [2005.0, 2072.0];
    let mut l_corr = [-99.0; 2];
    get_kjeldsen_nonradial_freq_corr(
        -2.5,
        4.5,
        2500.0,
        1.0,
        true,
        &l_obs,
        &l_freq,
        &mut l_corr,
        &[1.2e-7, 1.0e-7],
        &[2000.0, 2135.0],
        &[1.0e-7, 1.0e-7],
    );
    assert_eq!(l_corr[0], -99.0);
    assert!(l_corr[1] != l_freq[1] && l_corr[1].is_finite());

    // 4. `init_obs_data`: rejects `delta_nu <= 0` when `l0_n_obs` absent,
    // computes weighted OLS `delta_nu`/`delta_nu_sigma` when `l0_n_obs` supplied,
    // and estimates `l0_n_obs` when `delta_nu > 0`.
    let mut ctrl = AsteroSearchControls {
        correction_scheme: String::from("kjeldsen"),
        correction_b: 4.5,
        delta_nu: 0.0,
        delta_nu_sigma: 0.0,
        nu_max: 2100.0,
        nl: [3, 0, 0, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.freq_target[0] = vec![1965.0, 2100.0, 2235.0];
    ctrl.freq_sigma[0] = vec![0.1; 3];
    let missing_dnu = init_obs_data(&ctrl)
        .expect_err("missing delta_nu without l0_n_obs must error");
    assert!(matches!(missing_dnu, StarError::InvalidInput(_)));

    ctrl.l0_n_obs = vec![14.0, 15.0, 16.0];
    let wls_out = init_obs_data(&ctrl).expect("init_obs_data WLS delta_nu");
    assert!((wls_out.avg_nu_obs - 2100.0).abs() < 1.0e-12);
    assert!((wls_out.avg_radial_n - 15.0).abs() < 1.0e-12);
    assert!((wls_out.delta_nu - 135.0).abs() < 1.0e-12);
    assert!(wls_out.delta_nu_sigma > 0.0 && wls_out.delta_nu_sigma.is_finite());

    ctrl.l0_n_obs.clear();
    ctrl.delta_nu = 135.0;
    let est_out = init_obs_data(&ctrl).expect("init_obs_data estimate orders");
    assert_eq!(est_out.l0_n_obs.len(), 3);
    assert!((est_out.avg_nu_obs - 2100.0).abs() < 1.0e-12);

    // 5. Unclamped `dnu1` in `r02` and unclamped `chi2_seismo_fraction` in `eval_astero_chi2`.
    let (r02_zero, _, _) = eval_frequency_ratios_r02_with_dnu(
        &[2000.0, 2135.0],
        &[0.1, 0.1],
        &[2070.0, 2070.0],
        &[0.1, 0.1],
        &[1995.0, 2130.0],
        &[0.1, 0.1],
        0,
        0,
        135.0,
    );
    assert!(r02_zero[0].is_infinite() && r02_zero[0] > 0.0);

    let (r02_nan, _, _) = eval_frequency_ratios_r02_with_dnu(
        &[2000.0, 2135.0],
        &[0.1, 0.1],
        &[2070.0, 2070.0],
        &[0.1, 0.1],
        &[1995.0, 2135.0],
        &[0.1, 0.1],
        0,
        0,
        135.0,
    );
    assert!(r02_nan[0].is_nan());

    let w = AsteroChi2Weights {
        chi2_seismo_fraction: 1.5,
        chi2_seismo_r_010_fraction: -0.2,
        chi2_seismo_r_02_fraction: 2.0,
        chi2_seismo_delta_nu_fraction: -1.0,
        chi2_seismo_nu_max_fraction: 2.0,
        ..AsteroChi2Weights::default()
    };
    let (chi2, c_seis, c_spec, _, _, _) = eval_astero_chi2(
        &w,
        &[2000.0],
        &[1.0],
        &[2001.0],
        &[],
        &[],
        &[],
        &[0.1],
        &[0.1],
        &[0.2],
        0.0,
        0.0,
        0.0,
        2500.0,
        10.0,
        2510.0,
        &[5777.0],
        &[10.0],
        &[5787.0],
    );
    assert_eq!(chi2.to_bits(), (1.5 * c_seis - 0.5 * c_spec).to_bits());
}
