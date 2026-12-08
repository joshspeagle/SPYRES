// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `search/best_report.rs`.

#[test]
fn format_show_best_report_matches_mesa_0pe_and_r02_indexing() {
    use crate::eval::sample::AsteroSampleResult;
    use crate::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};
    use crate::search::best_report::*;
    use spyres_star::StarError;

    // Inputs verbatim from MESA 26.4.1 v4
    // `astero/test_suite/fast_simplex/outputs/simplex_results.data:7`
    // (`sample=1`, `model_number=290`, 17-digit IEEE binary64 round-trip),
    // paired with expected formatted lines verbatim from
    // `astero/test_suite/fast_simplex/outputs/sample_0001.data:2-3,6-9,33-37,44,46`.
    let mut ctrl = AsteroSearchControls::default();
    ctrl.weights.chi2_seismo_fraction = 0.667;
    ctrl.nl = [1, 0, 0, 0];
    ctrl.freq_target[0] = vec![f64::from_bits(0x40A9_2E33_3333_3333)];
    ctrl.freq_sigma[0] = vec![f64::from_bits(0x3FC9_9999_9999_999A)];
    ctrl.constraint_names[0] = String::from("Teff");
    ctrl.indexed_constraints[0].include = true;
    ctrl.indexed_constraints[0].target = 5650.0;
    ctrl.indexed_constraints[0].sigma = 65.0;

    let mut s = AsteroSampleResult {
        sample_number: 1,
        params: ctrl.first_params(),
        model_number: 290,
        age_yr: f64::from_bits(0x41B6_40F0_178A_B68B),
        teff: f64::from_bits(0x40B5_E902_D45B_FF43),
        logg: 4.5,
        log_l: -0.1,
        log_r: 0.0,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        delta_nu_uhz: f64::from_bits(0x4063_A119_7320_2016),
        nu_max_uhz: f64::from_bits(0x40AC_2281_048F_1D58),
        a_div_r: 0.0,
        correction_r: 0.0,
        chi2: f64::from_bits(0x3FB4_8FA4_C192_3934),
        chi2_seismo: f64::from_bits(0x3FA7_1576_295D_14CC),
        chi2_spectro: f64::from_bits(0x3FC3_5033_903D_AA3B),
        chi2_radial: 0.0,
        chi2_r010: 0.0,
        chi2_r02: 0.0,
        model_freqs: [
            vec![f64::from_bits(0x40A9_2E3B_E9C5_1389)],
            vec![],
            vec![],
            vec![],
        ],
        model_freqs_corr: [
            vec![f64::from_bits(0x40A9_2E3B_E9C5_1389)],
            vec![],
            vec![],
            vec![],
        ],
        model_inertias: [
            vec![f64::from_bits(0x3E44_A61A_CAA6_B5CB)],
            vec![],
            vec![],
            vec![],
        ],
        model_orders: [vec![20], vec![], vec![], vec![]],
        surf_coef1: 0.0,
        surf_coef2: 0.0,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: vec![],
        obs_r01_sigmas: vec![],
        model_r01: vec![],
        obs_r10: vec![],
        obs_r10_sigmas: vec![],
        model_r10: vec![],
        obs_r02: vec![],
        obs_r02_sigmas: vec![],
        model_r02: vec![],
        model_freqs_alt_up: Default::default(),
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up: Default::default(),
        model_orders_alt_up: Default::default(),
        model_freqs_alt_down: Default::default(),
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down: Default::default(),
        model_orders_alt_down: Default::default(),
        op_code: None,
        freq_corr_applied: false,
    };
    s.constraint_values[0] = f64::from_bits(0x40B5_E902_D45B_FF43);
    let report = format_show_best_report(&ctrl, &s).expect("show_best");
    // Verbatim lines from `fast_simplex/outputs/sample_0001.data:3,9,33,34,36,44`:
    assert!(report.contains(
        "          20    0.7240220677E-02     3223.1170178973     3223.1170178973     3223.1000000000        0.2000000000       -8.0170340738"
    ), "unexpected l=0 line in:\n{report}");
    assert!(report.contains(
        "                           Teff chi2term        0.3976553346"
    ));
    assert!(report.contains(
        "                                delta_nu      157.0343566539"
    ));
    assert!(report.contains(
        "                                  nu_max     3601.2519879077"
    ));
    assert!(report.contains(
        "                                 a_div_r    0.0000000000E+00"
    ));
    assert!(report.contains(
        "                                     age    3.7335451954E+08"
    ));

    // Verify `show_best_r02_ratios_info` indexes `i = 1..nl(0)` directly
    // (`astero_def.f90:1411-1417`) using full-precision inputs from MESA 26.4.1
    // `fast_from_file/outputs/from_file_results.data:7` (`l0_order_1=20`,
    // `l0_obs_1`, `r02_obs_1`, `r02_obs_sigmas_1`, `r02_1`) and verbatim fields
    // from `fast_from_file/outputs/sample_0001.data:28`.
    ctrl.weights.chi2_seismo_r_02_fraction = 0.5;
    ctrl.nl[0] = 2;
    ctrl.freq_target[0] =
        vec![f64::from_bits(0x40A9_2E04_B5DC_C63F), 3373.5686];
    ctrl.freq_sigma[0] = vec![f64::from_bits(0x3FC9_9999_9999_999A), 0.2];
    s.model_orders[0] = vec![20, 21];
    s.model_freqs[0] = vec![3222.8971524571, 3373.4900906227];
    s.model_freqs_corr[0] = s.model_freqs[0].clone();
    s.model_inertias[0] = vec![1.0e-8, 1.0e-8];
    s.ratios_n = 1;
    s.ratios_l0_first = 1;
    s.obs_r02 = vec![f64::from_bits(0x3FB8_21D7_325E_449F), f64::NAN];
    s.obs_r02_sigmas = vec![f64::from_bits(0x3F5E_D435_2790_0017), 0.0];
    s.model_r02 = vec![f64::from_bits(0x3FB7_C720_2B56_5FEA), f64::NAN];

    let r02_report = format_show_best_report(&ctrl, &s).expect("show_best r02");
    let r02_section =
        r02_report.split("r02 l=0 n").nth(1).expect("r02 section");
    assert!(
        r02_section.contains("          20 ")
            && r02_section.contains("        0.0942663668        0.0018816489     3223.0092000000"),
        "expected MESA v4 fast_from_file/outputs/sample_0001.data:28 row in:\n{r02_section}"
    );

    // Negative sigma is not treated as 0 (`astero_def.f90:1412`: `sig == 0d0`).
    let mut neg_sig_sample = s.clone();
    neg_sig_sample.obs_r02_sigmas[1] = -0.5;
    neg_sig_sample.obs_r02[1] = 0.05;
    neg_sig_sample.model_r02[1] = 0.04;
    let neg_sig_report = format_show_best_report(&ctrl, &neg_sig_sample)
        .expect("show_best neg sig");
    assert!(
        neg_sig_report.contains("          21 "),
        "expected negative sigma row to be printed per sig == 0d0:\n{neg_sig_report}"
    );

    // Length mismatch errors instead of silent truncation (`astero_def.f90:1410`).
    let mut short_ratios = s.clone();
    short_ratios.model_r02.pop();
    let err = format_show_best_report_with_ratios(&ctrl, &s, &short_ratios)
        .expect_err("r02 length mismatch must error");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // Upstream `eval1` calls `show_best` without `set_current_from_best`
    // (`astero_run_support.f90:250-253`, `extras_support.f90:746`), so
    // `r02` in `sample_0001.data:28` prints the last evaluated model ratio
    // while `from_file_results.data:7` stores `best_ratios_r02`.
    let mut ratios_sample = s.clone();
    ratios_sample.model_r02[0] = 0.0928424423;
    let split_report =
        format_show_best_report_with_ratios(&ctrl, &s, &ratios_sample)
            .expect("split show_best");
    let split_r02 = split_report
        .split("r02 l=0 n")
        .nth(1)
        .expect("split r02 section");
    assert!(
        split_r02.contains("        0.0928424423        0.0942663668        0.0018816489     3223.0092000000")
            && !split_r02.contains("0.0928821665"),
        "expected split report to read r02 from module ratios source in:\n{split_r02}"
    );

    // `show_best_r010_ratios_info` still writes its headers when `ratios_n == 0`
    // and `show_best` uses exact equality `chi2_seismo_fraction == 1.0`
    // (`astero_def.f90:1380-1391,1476-1485`).
    ctrl.weights.chi2_seismo_r_010_fraction = 0.25;
    ctrl.weights.chi2_seismo_r_02_fraction = 0.0;
    ctrl.weights.chi2_seismo_fraction = 1.0;
    s.ratios_n = 0;
    let empty_r010 = format_show_best_report(&ctrl, &s).expect("r010 header");
    assert!(
        empty_r010.contains("r01 l=0 n") || empty_r010.contains("   r01 l=0 n")
    );
    assert!(empty_r010.contains("chi^2 seismo"));
    assert!(!empty_r010.contains("chi^2 combined"));
}
