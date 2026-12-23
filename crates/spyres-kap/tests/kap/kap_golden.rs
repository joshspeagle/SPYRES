// SPDX-License-Identifier: GPL-3.0-or-later
//! Golden parity and analytical derivative tests for `spyres-kap`.

#![allow(clippy::excessive_precision, clippy::similar_names)]

use spyres_kap::loader::kap_tables;
use spyres_kap::{
    aesopus_get, compton_opacity, do_electron_conduction,
    do_electron_conduction_potekhin, get1_kap_co_results,
    get1_kap_fixed_metal_results, get_kap_results, kap_get_zones, kapcn_get,
    KapCoOption, KapConfig, KapLowTOption, KapOption, I_FRAC_COMPTON,
    I_FRAC_HIGH_T, I_FRAC_LOW_T, I_FRAC_TYPE2,
};

fn assert_rel_close(actual: f64, expected: f64, rtol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0e-30);
    assert!(
        diff <= rtol * scale,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, rel_err={:.3e} > rtol={rtol:.1e}",
        diff / scale
    );
}

#[test]
fn test_kap_fixed_metals_matches_fortran_golden_test_1() {
    let cfg = KapConfig {
        zbase: 0.0,
        use_type2_opacities: false,
        ..KapConfig::default()
    };
    let log_t = 6.0_f64;
    let log_rho = -6.0_f64;
    let z = 1.800_000_000_000_001_6e-2_f64;
    let zbar = 1.101_885_743_409_164_7_f64;
    let x = 0.7_f64;
    let lnfree_e = -1.696_507_362_237_710_5e-1_f64;

    let out = get_kap_results(
        &cfg, zbar, x, z, 0.0, 0.0, 0.0, 0.0, log_rho, log_t, lnfree_e, 0.0,
        0.0, -10.0, 0.0, 0.0,
    )
    .expect("Test 1 evaluation failed");

    assert_rel_close(
        out.log10_kap,
        -4.424_000_000_011_061e-1,
        1.0e-12,
        "Test 1 log10kap",
    );
    assert_rel_close(
        out.dlnkap_dln_rho,
        2.281_674_219_017_579e-2,
        1.0e-11,
        "Test 1 dlnkap_dlnRho",
    );
    assert_rel_close(
        out.dlnkap_dln_t,
        3.538_705_857_187_698e-2,
        1.0e-11,
        "Test 1 dlnkap_dlnT",
    );
    assert_rel_close(
        out.kap,
        3.610_771_450_994_333_4e-1,
        1.0e-12,
        "Test 1 kap",
    );
    assert!((out.kap_fracs[I_FRAC_TYPE2] - 0.0).abs() <= 1.0e-15);
    assert!((out.kap_fracs[I_FRAC_HIGH_T] - 1.0).abs() <= 1.0e-15);
}

#[test]
fn test_kap_co_enhanced_matches_fortran_golden_test_2() {
    let cfg = KapConfig {
        zbase: 0.018,
        kap_co_option: KapCoOption::Gn93Co,
        use_type2_opacities: true,
        ..KapConfig::default()
    };
    let log_t = 6.0_f64;
    let log_rho = -6.0_f64;
    let z = 5.800_000_000_000_005e-2_f64;
    let zbar = 2.074_131_706_506_234_f64;
    let x = 0.0_f64;
    let xc = 2.411_961_6e-2_f64;
    let xn = 9.567_36e-4_f64;
    let xo = 2.768_316_4e-2_f64;
    let xne = 1.776_024e-3_f64;
    let lnfree_e = -6.969_230_350_735_236e-1_f64;

    let out = get_kap_results(
        &cfg, zbar, x, z, xc, xn, xo, xne, log_rho, log_t, lnfree_e, 0.0, 0.0,
        -10.0, 0.0, 0.0,
    )
    .expect("Test 2 evaluation failed");

    assert_rel_close(
        out.log10_kap,
        -6.641_677_699_836_668e-1,
        1.0e-12,
        "Test 2 log10kap",
    );
    assert_rel_close(
        out.dlnkap_dln_rho,
        3.648_862_649_703_165_5e-2,
        1.0e-11,
        "Test 2 dlnkap_dlnRho",
    );
    assert_rel_close(
        out.dlnkap_dln_t,
        -1.908_154_874_225_351e-2,
        1.0e-11,
        "Test 2 dlnkap_dlnT",
    );
    assert_rel_close(
        out.kap,
        2.166_866_872_338_855_7e-1,
        1.0e-12,
        "Test 2 kap",
    );
    assert!((out.kap_fracs[I_FRAC_TYPE2] - 1.0).abs() <= 1.0e-15);
}

#[test]
fn test_kap_aesopus_matches_fortran_golden_test_4() {
    let cfg = KapConfig {
        zbase: 0.014,
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::Aesopus,
        cubic_interpolation_in_x: false,
        cubic_interpolation_in_z: false,
        include_electron_conduction: true,
        use_zbase_for_type1: true,
        use_type2_opacities: true,
        ..KapConfig::default()
    };
    let log_t = 3.557_150_454_626_023_5_f64;
    let log_rho = -8.249_643_069_901_467_f64;
    let z = 2.007_412_071_348_735_3e-2_f64;
    let zbar = 1.100_719_782_401_773_2_f64;
    let x = 6.788_866_252_318_019e-1_f64;
    let xc = 2.996_845_870_980_643_2e-3_f64;
    let xn = 1.527_090_014_563_059_1e-3_f64;
    let xo = 9.337_626_324_051_438e-3_f64;
    let lnfree_e = -9.210_342_466_630_861_f64;

    let out = get_kap_results(
        &cfg, zbar, x, z, xc, xn, xo, 0.0, log_rho, log_t, lnfree_e, 0.0, 0.0,
        -20.0, 0.0, 0.0,
    )
    .expect("Test 4 evaluation failed");

    // In NumericsMode::Strict, AESOPUS matches upstream `interp_evbicub_db` /
    // `fvbicub_db` (`bicub_db.f:1371-1575`), whose omitted `implicit none`
    // evaluates local basis scalars in `f32` precision (verified at 0 ULP in
    // `kap_module_hex_test`).
    assert_rel_close(
        out.log10_kap,
        -2.523_381_870_188_199,
        1.0e-12,
        "Test 4 log10kap",
    );
    assert_rel_close(
        out.dlnkap_dln_rho,
        5.728_409_917_973_51e-1,
        1.0e-12,
        "Test 4 dlnkap_dlnRho",
    );
    assert_rel_close(
        out.dlnkap_dln_t,
        8.462_557_917_457_387,
        1.0e-12,
        "Test 4 dlnkap_dlnT",
    );
    assert_rel_close(
        out.kap,
        2.996_526_548_625_922_3e-3,
        1.0e-12,
        "Test 4 kap",
    );
    assert!((out.kap_fracs[I_FRAC_LOW_T] - 1.0).abs() <= 1.0e-15);
    assert!((out.kap_fracs[I_FRAC_TYPE2] - 0.0).abs() <= 1.0e-15);
}

#[test]
fn test_kap_conduction_and_compton_derivatives_match_finite_differences() {
    let cfg = KapConfig::default();
    for &zbar in &[1.0_f64, 1.5, 2.0, 2.5, 6.0, 26.0] {
        let log_rho = 5.2_f64;
        let log_t = 7.8_f64;
        let (kap, dln_dr, dln_dt) =
            do_electron_conduction(&cfg, zbar, log_rho, log_t)
                .expect("conduction failed");
        assert!(kap > 0.0 && kap.is_finite());

        let eps = 1.0e-6;
        let (kr_p, _, _) =
            do_electron_conduction(&cfg, zbar, log_rho + eps, log_t)
                .expect("fd +rho");
        let (kr_m, _, _) =
            do_electron_conduction(&cfg, zbar, log_rho - eps, log_t)
                .expect("fd -rho");
        let fd_rho =
            (spyres_math::log10(kr_p) - spyres_math::log10(kr_m)) / (2.0 * eps);
        assert_rel_close(dln_dr, fd_rho, 1.0e-6, "conduction dlnkap_dlnRho");

        let (kt_p, _, _) =
            do_electron_conduction(&cfg, zbar, log_rho, log_t + eps)
                .expect("fd +t");
        let (kt_m, _, _) =
            do_electron_conduction(&cfg, zbar, log_rho, log_t - eps)
                .expect("fd -t");
        let fd_t =
            (spyres_math::log10(kt_p) - spyres_math::log10(kt_m)) / (2.0 * eps);
        assert_rel_close(dln_dt, fd_t, 1.0e-6, "conduction dlnkap_dlnT");

        let (kp, _, _) = do_electron_conduction_potekhin(zbar, log_rho, log_t)
            .expect("potekhin");
        assert!(kp > 0.0);
    }

    // Compton opacity finite-difference check
    let rho = 10.0_f64;
    let t = 3.0e8_f64;
    let lnfree_e = -0.15_f64;
    let d_lnfree_dr = 0.02_f64;
    let d_lnfree_dt = 0.05_f64;
    let eta = 1.2_f64;
    let d_eta_dr = 0.65_f64;
    let d_eta_dt = -0.95_f64;
    let (kc, dlnkc_dr, dlnkc_dt) = compton_opacity(
        rho,
        t,
        lnfree_e,
        d_lnfree_dr,
        d_lnfree_dt,
        eta,
        d_eta_dr,
        d_eta_dt,
    );
    let eps = 1.0e-6;
    let (kc_rp, _, _) = compton_opacity(
        rho * (1.0 + eps),
        t,
        lnfree_e + d_lnfree_dr * eps,
        d_lnfree_dr,
        d_lnfree_dt,
        eta + d_eta_dr * eps,
        d_eta_dr,
        d_eta_dt,
    );
    let (kc_rm, _, _) = compton_opacity(
        rho * (1.0 - eps),
        t,
        lnfree_e - d_lnfree_dr * eps,
        d_lnfree_dr,
        d_lnfree_dt,
        eta - d_eta_dr * eps,
        d_eta_dr,
        d_eta_dt,
    );
    let fd_dr =
        (spyres_math::log(kc_rp) - spyres_math::log(kc_rm)) / (2.0 * eps);
    assert_rel_close(dlnkc_dr, fd_dr, 1.0e-6, "compton dlnkap_dlnRho");

    let (kc_tp, _, _) = compton_opacity(
        rho,
        t * (1.0 + eps),
        lnfree_e + d_lnfree_dt * eps,
        d_lnfree_dr,
        d_lnfree_dt,
        eta + d_eta_dt * eps,
        d_eta_dr,
        d_eta_dt,
    );
    let (kc_tm, _, _) = compton_opacity(
        rho,
        t * (1.0 - eps),
        lnfree_e - d_lnfree_dt * eps,
        d_lnfree_dr,
        d_lnfree_dt,
        eta - d_eta_dt * eps,
        d_eta_dr,
        d_eta_dt,
    );
    let fd_dt =
        (spyres_math::log(kc_tp) - spyres_math::log(kc_tm)) / (2.0 * eps);
    assert_rel_close(dlnkc_dt, fd_dt, 1.0e-6, "compton dlnkap_dlnT");
    assert!(kc > 0.0);
}

#[test]
fn test_kapcn_and_multi_zone_batch_evaluation() {
    let (kap_cn, dln_dr, dln_dt) = kapcn_get(0.02, 0.70, 1.0, 1.0, -10.2, 3.6)
        .expect("kapCN evaluation failed");
    assert_rel_close(
        kap_cn,
        spyres_math::exp10(-3.361),
        1.0e-12,
        "kapCN exact knot",
    );
    assert!(dln_dr.is_finite() && dln_dt.is_finite());

    let cfg = KapConfig {
        zbase: 0.02,
        ..KapConfig::default()
    };
    let zbar = [1.101_885_743_409_164_7, 1.2, 1.5];
    let x = [0.7, 0.7, 0.7];
    let z = [0.018, 0.02, 0.02];
    let zeros = [0.0; 3];
    let log_rho = [-6.0, -4.0, 2.0];
    let log_t = [6.0, 3.84, 8.5];
    let lnfree_e = [-0.17, -2.0, -0.15];
    let eta = [-10.0, -12.0, -3.0];

    let outs = kap_get_zones(
        &cfg, &zbar, &x, &z, &zeros, &zeros, &zeros, &zeros, &log_rho, &log_t,
        &lnfree_e, &zeros, &zeros, &eta, &zeros, &zeros,
    )
    .expect("kap_get_zones failed");
    assert_eq!(outs.len(), 3);
    // Zone 1 is inside the lowT-highT blend [3.80, 3.88]
    assert!(
        outs[1].kap_fracs[I_FRAC_LOW_T] > 0.0
            && outs[1].kap_fracs[I_FRAC_HIGH_T] > 0.0
    );
    // Zone 2 is inside the Compton blend [8.19, 8.69]
    assert!(
        outs[2].kap_fracs[I_FRAC_COMPTON] > 0.0
            && outs[2].kap_fracs[I_FRAC_COMPTON] < 1.0
    );
}

fn count_fixed_slices(prefix: &str) -> usize {
    kap_tables()
        .expect("kap_tables failed")
        .fixed_sets
        .iter()
        .find(|s| s.prefix == prefix)
        .unwrap_or_else(|| panic!("missing fixed set {prefix}"))
        .z_tables
        .iter()
        .map(|zt| {
            zt.x_tables
                .iter()
                .filter(|xt| xt.raw_grid.is_some())
                .count()
        })
        .sum()
}

#[test]
fn test_kap_full_tables_all_slices_loaded_and_distinct() {
    let tables = kap_tables().expect("kap_tables failed");
    if tables.fixed_sets.len() < 8 {
        assert!(
            !spyres_utils::require_zero_skips_enabled(),
            "kap_full bundle missing (got {} fixed sets < 8; run \
             `spyres data fetch` or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally)",
            tables.fixed_sets.len()
        );
        for (expected, min_slices) in
            [("gs98", 48), ("lowT_fa05_gs98", 28), ("a09", 16)]
        {
            assert!(count_fixed_slices(expected) >= min_slices);
        }
        return;
    }
    for expected in [
        "gs98",
        "gn93",
        "a09",
        "OP_gs98",
        "OP_a09_nans_removed_by_hand",
        "lowT_fa05_gs98",
        "lowT_fa05_gn93",
        "lowT_fa05_a09p",
    ] {
        assert_eq!(count_fixed_slices(expected), 126);
    }
    let f11 = tables
        .fixed_sets
        .iter()
        .find(|s| s.prefix == "lowT_Freedman11")
        .expect("missing lowT_Freedman11");
    assert_eq!(f11.z_tables.len(), 7);

    for expected_co in ["gn93_co", "gs98_co", "a09_co"] {
        let set = tables
            .co_sets
            .iter()
            .find(|s| s.prefix == expected_co)
            .unwrap_or_else(|| panic!("missing CO set {expected_co}"));
        let x_cnt: usize = set
            .z_tables
            .iter()
            .map(|zt| zt.x_tables.iter().filter(|xt| xt.present).count())
            .sum();
        assert_eq!(x_cnt, 40, "{expected_co} must have all 40 (Z, X) tables");
        for zt in &set.z_tables {
            for xt in &zt.x_tables {
                assert!(xt.co_tables.iter().all(|sub| sub.raw_grid.is_some()));
            }
        }
    }

    let aes_slices: usize = tables
        .aesopus
        .ts
        .iter()
        .map(|zset| zset.slices.iter().filter(|s| s.raw_f32.is_some()).count())
        .sum();
    assert_eq!(aes_slices, 14_625, "AESOPUS must have all 14,625 slices");
    assert_eq!(tables.kap_cn.z_sets.len(), 14);

    let cfg = KapConfig::default();
    let (lk_gs98, _, _) =
        get1_kap_fixed_metal_results(&cfg, "gs98", 0.015, 0.65, -4.5, 5.8)
            .unwrap();
    let (lk_gn93, _, _) =
        get1_kap_fixed_metal_results(&cfg, "gn93", 0.015, 0.65, -4.5, 5.8)
            .unwrap();
    let (lk_op, _, _) =
        get1_kap_fixed_metal_results(&cfg, "OP_gs98", 0.015, 0.65, -4.5, 5.8)
            .unwrap();
    assert!((lk_gs98 - lk_gn93).abs() > 1.0e-5, "gn93 != gs98");
    assert!((lk_gs98 - lk_op).abs() > 1.0e-4, "OP_gs98 != gs98");

    let cfg_gn93_co = KapConfig {
        kap_co_option: KapCoOption::Gn93Co,
        ..KapConfig::default()
    };
    let cfg_gs98_co = KapConfig {
        kap_co_option: KapCoOption::Gs98Co,
        ..KapConfig::default()
    };
    let (co1, _, _) =
        get1_kap_co_results(&cfg_gn93_co, 0.004, 0.10, 0.15, 0.25, -4.0, 6.2)
            .unwrap();
    let (co2, _, _) =
        get1_kap_co_results(&cfg_gs98_co, 0.004, 0.10, 0.15, 0.25, -4.0, 6.2)
            .unwrap();
    assert!((co1 - co2).abs() > 1.0e-5, "gs98_co != gn93_co");

    let (aes1, _, _) =
        aesopus_get(0.0001, 0.50, 1.0e-5, 5.0e-6, 3.0e-5, -9.0, 3.45).unwrap();
    let (aes2, _, _) =
        aesopus_get(0.0300, 0.75, 8.0e-3, 2.0e-3, 1.2e-2, -9.0, 3.45).unwrap();
    assert!((aes1 - aes2).abs() / aes1 > 1.0e-2, "distinct AESOPUS Z/X");
}

#[test]
fn test_kap_co_table_header_zfracs_match_upstream_26_4_1() {
    let tables = kap_tables().expect("kap_tables failed");
    for opt in [KapCoOption::Gn93Co, KapCoOption::Gs98Co, KapCoOption::A09Co] {
        let prefix = opt.prefix();
        let set = tables
            .co_sets
            .iter()
            .find(|s| s.prefix == prefix)
            .unwrap_or_else(|| panic!("missing CO set {prefix}"));
        let z0 = set.z_tables.first().expect("non-empty z_tables");
        let (fc, fn_, fo, fne) = opt.ref_zfracs();
        assert_rel_close(z0.zfrac_c, fc, 1.0e-12, "zfrac_c");
        assert_rel_close(z0.zfrac_n, fn_, 1.0e-12, "zfrac_n");
        assert_rel_close(z0.zfrac_o, fo, 1.0e-12, "zfrac_o");
        assert_rel_close(z0.zfrac_ne, fne, 1.0e-12, "zfrac_ne");
    }
}

#[test]
fn test_op_a09_compton_blend_bounds_match_mesa_26_4_1() {
    // Reference values emitted by compiled MESA 26.4.1 (`r26.4.1`, MESA SDK
    // `x86_64-linux-26.6.1`, `GCC 15.2.0`, `CRMATH`) via `Get_kap_Results`
    // (`kap/private/load_kap.f90:65-70`, `kap/private/kap_eval.f90:287-318`,
    // `#161`).
    let tables = kap_tables().expect("kap_tables");
    let cfg_op_a09 = KapConfig {
        zbase: 0.014,
        kap_option: KapOption::OpA09,
        use_type2_opacities: false,
        ..KapConfig::default()
    };
    let (lt_c_hi, lr_c_lo) =
        tables.compton_blend_bounds(&cfg_op_a09).expect("bounds");
    assert_rel_close(lt_c_hi, 7.99, 1.0e-14, "OP_a09 logT_Compton_blend_hi");
    assert_rel_close(lr_c_lo, -7.99, 1.0e-14, "OP_a09 logR_Compton_blend_lo");

    let out_775 = get_kap_results(
        &cfg_op_a09,
        1.1,
        0.70,
        0.014,
        0.0,
        0.0,
        0.0,
        0.0,
        -2.0,
        7.75,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
    )
    .expect("OP_a09 at logT=7.75");
    assert_rel_close(
        out_775.kap,
        3.024_289_201_006_790_7e-1,
        1.0e-12,
        "OP_a09 7.75 kap",
    );
    assert_rel_close(
        out_775.dlnkap_dln_rho,
        -9.871_252_150_096_227e-4,
        1.0e-11,
        "OP_a09 7.75 dlnkap_dlnRho",
    );
    assert_rel_close(
        out_775.dlnkap_dln_t,
        -1.742_298_293_406_443e-1,
        1.0e-11,
        "OP_a09 7.75 dlnkap_dlnT",
    );
    assert_rel_close(
        out_775.kap_fracs[I_FRAC_HIGH_T],
        4.625_399_808_000_008e-1,
        1.0e-12,
        "OP_a09 7.75 frac_highT",
    );
    assert_rel_close(
        out_775.kap_fracs[I_FRAC_COMPTON],
        5.374_600_191_999_992e-1,
        1.0e-12,
        "OP_a09 7.75 frac_Compton",
    );

    let out_820 = get_kap_results(
        &cfg_op_a09,
        1.1,
        0.70,
        0.014,
        0.0,
        0.0,
        0.0,
        0.0,
        -2.0,
        8.20,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
    )
    .expect("OP_a09 at logT=8.20 above table logT_max=8.00");
    assert_rel_close(
        out_820.kap,
        2.484_889_761_354_873e-1,
        1.0e-12,
        "OP_a09 8.20 kap",
    );
    assert_rel_close(
        out_820.dlnkap_dln_rho,
        -1.357_601_112_171_816e-9,
        1.0e-10,
        "OP_a09 8.20 dlnkap_dlnRho",
    );
    assert_rel_close(
        out_820.dlnkap_dln_t,
        -2.343_481_768_674_828e-1,
        1.0e-12,
        "OP_a09 8.20 dlnkap_dlnT",
    );
    assert_eq!(out_820.kap_fracs[I_FRAC_COMPTON], 1.0);
    assert_eq!(out_820.kap_fracs[I_FRAC_HIGH_T], 0.0);
}

#[test]
fn test_gn93_low_t_blend_bounds_and_aesopus_validation_match_mesa_26_4_1() {
    let tables = kap_tables().expect("kap_tables");
    let cfg_gn93 = KapConfig {
        zbase: 0.02,
        kap_option: KapOption::Gn93,
        kap_low_t_option: KapLowTOption::LowTFa05Gn93,
        kap_blend_log_t_lower_bdy: 3.80,
        kap_blend_log_t_upper_bdy: 4.20,
        use_type2_opacities: false,
        ..KapConfig::default()
    };
    let (ht_min, lt_max) =
        tables.temp_blend_bounds(&cfg_gn93).expect("temp bounds");
    assert_rel_close(ht_min, 3.75, 1.0e-14, "gn93 highT_logT_min");
    assert_rel_close(lt_max, 4.10, 1.0e-14, "lowT_fa05_gn93 lowT_logT_max");

    let out_395 = get_kap_results(
        &cfg_gn93, 1.1, 0.70, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.95, -0.17, 0.0,
        0.0, -10.0, 0.0, 0.0,
    )
    .expect("gn93 + lowT_fa05_gn93 at logT=3.95");
    assert_rel_close(
        out_395.kap,
        3.840_006_733_209_830e1,
        1.0e-12,
        "gn93 lowT 3.95 kap",
    );
    assert_rel_close(
        out_395.dlnkap_dln_rho,
        3.599_235_419_588_555e-1,
        1.0e-11,
        "gn93 lowT 3.95 dlnkap_dlnRho",
    );
    assert_rel_close(
        out_395.dlnkap_dln_t,
        9.113_479_970_882_450,
        1.0e-11,
        "gn93 lowT 3.95 dlnkap_dlnT",
    );
    assert_rel_close(
        out_395.kap_fracs[I_FRAC_LOW_T],
        0.5,
        1.0e-13,
        "gn93 lowT 3.95 frac_lowT",
    );
    assert_rel_close(
        out_395.kap_fracs[I_FRAC_HIGH_T],
        0.5,
        1.0e-13,
        "gn93 lowT 3.95 frac_highT",
    );

    let cfg_bad_aes = KapConfig {
        zbase: 0.02,
        kap_low_t_option: KapLowTOption::Aesopus,
        aesopus_filename: String::from("AESOPUS_NONEXISTENT_TEST.h5"),
        ..KapConfig::default()
    };
    let err = get_kap_results(
        &cfg_bad_aes,
        1.1,
        0.70,
        0.02,
        0.0,
        0.0,
        0.0,
        0.0,
        -8.0,
        3.5,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
    )
    .expect_err("missing AESOPUS_filename must fail loudly");
    assert!(err.to_string().contains("AESOPUS_NONEXISTENT_TEST.h5"));
}

#[test]
fn test_aesopus_hdf5_loader_reads_rcrb_table_and_evaluates_opacities() {
    let Some(h5_path) = spyres_utils::require_mesa_test_input_path(
        "star/test_suite/R_CrB_star/AESOPUS_GS98_RCrB.h5",
    ) else {
        return;
    };
    let ka = spyres_kap::load_aesopus_hdf5_file(&h5_path)
        .expect("load AESOPUS_GS98_RCrB.h5");
    assert_eq!(ka.zs.len(), 4);
    assert_eq!(ka.log_rs.len(), 19);
    assert_eq!(ka.log_ts.len(), 67);
    assert_rel_close(ka.zs[0], 0.0006, 1.0e-6, "RCrB Zs[0]");
    assert_rel_close(ka.zs[2], 0.006, 1.0e-6, "RCrB Zs[2]");
    assert_rel_close(ka.zs[3], 0.02, 1.0e-6, "RCrB Zs[3]");
    assert_rel_close(ka.log_ts[0], 3.20, 1.0e-5, "RCrB logTs[0]");
    assert_rel_close(ka.log_ts[66], 4.50, 1.0e-5, "RCrB logTs[66]");
    assert_eq!(ka.ts[0].xs.len(), 1);
    assert_eq!(ka.ts[0].xs[0], 0.0);

    let cfg_rcrb = KapConfig {
        zbase: 0.006,
        use_type2_opacities: true,
        kap_low_t_option: KapLowTOption::Aesopus,
        aesopus_filename: h5_path.to_string_lossy().into_owned(),
        kap_blend_log_t_lower_bdy: 4.1,
        kap_blend_log_t_upper_bdy: 4.2,
        ..KapConfig::default()
    };
    let (_, low_t_max) = kap_tables()
        .expect("kap tables")
        .temp_blend_bounds(&cfg_rcrb)
        .expect("temp_blend_bounds");
    assert_rel_close(low_t_max, 4.50, 1.0e-5, "RCrB low_t_max");

    let out_rcrb = get_kap_results(
        &cfg_rcrb, 2.3, 0.0, 0.097, 0.081, 0.0042, 0.010, 0.0006, -8.5, 3.78,
        -0.7, 0.0, 0.0, -10.0, 0.0, 0.0,
    )
    .expect("eval AESOPUS_GS98_RCrB.h5");
    assert!(out_rcrb.kap.is_finite() && out_rcrb.kap > 0.0);
    assert!(out_rcrb.dlnkap_dln_rho.is_finite());
    assert!(out_rcrb.dlnkap_dln_t.is_finite());
    assert_rel_close(
        out_rcrb.kap_fracs[I_FRAC_LOW_T],
        1.0,
        1.0e-12,
        "RCrB lowT frac",
    );

    // Verify custom GS98 RCrB table gives distinct opacity from bundled AGSS09
    let cfg_agss = KapConfig {
        aesopus_filename: String::from("AESOPUS_AGSS09.h5"),
        ..cfg_rcrb
    };
    let out_agss = get_kap_results(
        &cfg_agss, 2.3, 0.0, 0.097, 0.081, 0.0042, 0.010, 0.0006, -8.5, 3.78,
        -0.7, 0.0, 0.0, -10.0, 0.0, 0.0,
    )
    .expect("eval bundled AESOPUS_AGSS09.h5");
    assert!(
        ((out_rcrb.kap - out_agss.kap) / out_agss.kap).abs() > 1.0e-3,
        "RCrB ({}) should differ from AGSS09 ({})",
        out_rcrb.kap,
        out_agss.kap
    );
}

#[test]
#[ignore = "#2190: needs raw MESA data/kap_data/AESOPUS_AGSS09.h5 (kap_full ships compiled kap_tables_full.bin only)"]
fn test_aesopus_hdf5_loader_matches_bundled_agss09_bit_for_bit() {
    let mesa_h5 = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("data")
        .join("kap_data")
        .join("AESOPUS_AGSS09.h5");
    assert!(
        mesa_h5.is_file(),
        "missing full MESA file `{}` (set MESA_DIR to a full MESA tree)",
        mesa_h5.display()
    );
    let parsed = spyres_kap::load_aesopus_hdf5_file(&mesa_h5)
        .expect("parse AESOPUS_AGSS09.h5");
    let bundled = &kap_tables().expect("kap tables").aesopus;

    assert_eq!(parsed.zsun.to_bits(), bundled.zsun.to_bits());
    assert_eq!(parsed.fco_ref.to_bits(), bundled.fco_ref.to_bits());
    assert_eq!(parsed.fc_ref.to_bits(), bundled.fc_ref.to_bits());
    assert_eq!(parsed.fn_ref.to_bits(), bundled.fn_ref.to_bits());
    assert_eq!(parsed.zs, bundled.zs);
    assert_eq!(parsed.log_rs, bundled.log_rs);
    assert_eq!(parsed.log_ts, bundled.log_ts);
    assert_eq!(parsed.ts.len(), bundled.ts.len());
    for (iz, (p_ts, b_ts)) in parsed.ts.iter().zip(&bundled.ts).enumerate() {
        assert_eq!(p_ts.xs, b_ts.xs, "Z[{iz}] xs mismatch");
        assert_eq!(p_ts.fcos, b_ts.fcos, "Z[{iz}] fcos mismatch");
        assert_eq!(p_ts.fcs, b_ts.fcs, "Z[{iz}] fcs mismatch");
        assert_eq!(p_ts.fns, b_ts.fns, "Z[{iz}] fns mismatch");
        assert_eq!(p_ts.slices.len(), b_ts.slices.len());
        for (is, (ps, bs)) in p_ts.slices.iter().zip(&b_ts.slices).enumerate() {
            let pr = ps.raw_f32.as_ref().expect("parsed slice");
            let br = bs.raw_f32.as_ref().expect("bundled slice");
            assert_eq!(pr.len(), br.len(), "Z[{iz}] slice[{is}] len mismatch");
            for (k, (&pv, &bv)) in pr.iter().zip(br).enumerate() {
                assert_eq!(
                    pv.to_bits(),
                    bv.to_bits(),
                    "Z[{iz}] slice[{is}][{k}] bit mismatch: {pv} != {bv}"
                );
            }
        }
    }
}
