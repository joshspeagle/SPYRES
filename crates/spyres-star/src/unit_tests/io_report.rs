// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/report/mod.rs`.

use crate::controls::StarError;
use crate::controls::{StarControls, StarJobControls};
use crate::io::report::*;
use crate::state::model::StarModel;
use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, AVO, KERG, M_SUN, PI, SECYER};

fn make_center_test_model(dq: Vec<f64>, target: f64) -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let cid_h1 = cat.get_nuclide_index("h1").expect("h1");
    let cid_he4 = cat.get_nuclide_index("he4").expect("he4");
    let nz = dq.len();
    let mut model = StarModel::new(
        nz,
        vec![cid_h1, cid_he4],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dq = dq;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.center_avg_value_dq = target;
    }).unwrap();
    model
}

fn make_conv_core_test_model() -> StarModel {
    let mut model = make_center_test_model(vec![0.5, 0.3, 0.2], 1.0e-8);
    // Every zone convective: a recomputation from the end-of-step state
    // would find a convective core of the whole star.
    model.mixing_type = vec![MixingType::ConvectiveMixing; 3];
    model.xmstar = M_SUN;
    model.mstar = M_SUN;
    model.m_center = 0.0;
    model.q = vec![1.0, 0.5, 0.2];
    model.m = vec![M_SUN, 0.5 * M_SUN, 0.2 * M_SUN];
    model
}

#[test]
fn test_mass_conv_core_is_zero_before_mixing_info_is_set() {
    // `init.f90:719-721`: `n_conv_regions = 0` until the first
    // `set_cz_bdy_mass`, so `set_mass_conv_core` finds no region.
    let model = make_conv_core_test_model();
    assert_eq!(model.aux.mixing.cz_bot_mass, [] as [f64; 0]);
    let summary = eval_conv_and_mx_summary(&model);
    assert_eq!(summary.mass_conv_core.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn test_mass_conv_core_reads_the_stored_conv_regions() {
    // `report.f90:456-475` reads the stored `cz_bot_mass`/`cz_top_mass`,
    // whatever the current mixing types say.
    let mut model = make_conv_core_test_model();
    model.aux.mixing.cz_bot_mass = vec![0.0];
    model.aux.mixing.cz_top_mass = vec![0.3 * M_SUN];
    let summary = eval_conv_and_mx_summary(&model);
    assert_eq!(summary.mass_conv_core.to_bits(), 0.3_f64.to_bits());
}

#[test]
#[should_panic(expected = "one entry per convective region")]
fn test_mass_conv_core_rejects_mismatched_conv_region_arrays() {
    let mut model = make_conv_core_test_model();
    model.aux.mixing.cz_bot_mass = vec![0.0, 0.5 * M_SUN];
    model.aux.mixing.cz_top_mass = vec![0.3 * M_SUN];
    let _ = eval_conv_and_mx_summary(&model);
}

#[test]
fn test_center_value_by_exact_partial_and_full_star_interpolation() {
    let model = make_center_test_model(vec![0.5, 0.3, 0.2], 0.35);
    let p = [10.0_f64, 20.0, 30.0];
    // Center cell k=2 adds 30*0.2 = 6; remaining 0.15 of k=1 adds
    // 20*0.15 = 3.
    let got = center_value(&model, &p).expect("exact partial interpolation");
    let expected: f64 = (30.0 * 0.2 + (20.0 * 0.3) * (0.35 - 0.2) / 0.3) / 0.35;
    assert_eq!(got.to_bits(), expected.to_bits());

    // `target > sum(dq)` averages all zones divided by `sum_dq = 1.0`.
    let full = make_center_test_model(vec![0.5, 0.3, 0.2], 2.0);
    let got_full = center_value(&full, &p).expect("full star");
    assert_eq!(
        got_full.to_bits(),
        (30.0_f64 * 0.2 + 20.0 * 0.3 + 10.0 * 0.5).to_bits()
    );
}

fn make_zero_nu_max_phot() -> PhotosphereInfo {
    PhotosphereInfo {
        r_cm: 0.0,
        l_erg: 0.0,
        r_rsun: 0.0,
        m_msun: 0.0,
        v_cm_s: 0.0,
        l_lsun: 0.0,
        t_phot: 5772.0,
        black_body_t: 5772.0,
        csound: 0.0,
        opacity: 0.0,
        logg: -99.0,
        column_density: None,
        cell_k_1based: 1,
    }
}

// Analytical oracle hand-derived from MESA 26.4.1
// `star/private/star_utils.f90:919-957` and `star/private/report.f90:353-363`.
#[test]
fn test_eval_astero_delta_pg_defaults_to_traditional_even_with_zero_nu_max() {
    let mut model = make_center_test_model(vec![0.4, 0.3, 0.3], 1.0e-8);
    assert!(model.controls.output.delta_pg_traditional);
    assert_eq!(
        model.controls.output.delta_pg_mode_freq.to_bits(),
        0.0_f64.to_bits()
    );
    model.r = vec![3.5e10, 2.5e10, 1.5e10];
    model.rmid = vec![3.0e10, 2.0e10, 1.0e10];
    model.brunt_n2 = vec![1.0e-5, 4.0e-6, -1.0e-6];
    model.csound = vec![1.0e6, 2.0e6, 3.0e6];
    let phot = make_zero_nu_max_phot();
    let (_, _, nu_max, dpg) = eval_astero_report_scalars(&model, &phot);
    assert_eq!(nu_max.to_bits(), 0.0_f64.to_bits());
    let expected_int = 4.0e-6_f64.sqrt() * (3.0e10 - 2.0e10) / 2.5e10;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(dpg.to_bits(), expected.to_bits());
    assert_eq!(
        get_delta_pg_traditional(&model).to_bits(),
        expected.to_bits()
    );

    // Zone k=2 NaN is ignored; turning off `calculate_brunt_n2` returns 0.
    model.brunt_n2[2] = f64::NAN;
    assert_eq!(
        eval_astero_report_scalars(&model, &phot).3.to_bits(),
        expected.to_bits()
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = false;
    }).unwrap();
    assert_eq!(
        eval_astero_report_scalars(&model, &phot).3.to_bits(),
        0.0_f64.to_bits()
    );
}

// Analytical oracle hand-derived from MESA 26.4.1
// `star/private/star_utils.f90:960-1021` and `star/private/report.f90:353-363`.
#[test]
fn test_eval_astero_delta_pg_bildsten2012_uses_mode_freq_override() {
    let mut model = make_center_test_model(vec![0.5, 0.25, 0.25], 1.0e-8);
    model.r = vec![3.5e10, 2.5e10, 1.5e10];
    model.rmid = vec![3.0e10, 2.0e10, 1.0e10];
    model.csound = vec![1.0e7, 1.0e7, 1.0e7];
    // sl2(k=1) = 2 * 1e14 / 6.25e20 = 3.2e-7 rad^2/s^2,
    // sl2(k=2) = 2 * 1e14 / 2.25e20 = 8.8889e-7 rad^2/s^2.
    // At nu = 0 uHz, omega2 = 0 integrates both k=1 and k=2.
    // At mode freq 50 uHz, omega2 = (2*pi*5e-5)^2 ~ 9.87e-8 < sl2, so k=2
    // (N2 = 5e-8 < omega2) enters the evanescent zone instead of g-cavity.
    model.brunt_n2 = vec![1.0e-6, 1.0e-6, 5.0e-8];
    let phot = make_zero_nu_max_phot();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.delta_pg_traditional = false;
    }).unwrap();
    let dr1 = 3.0e10_f64 - 2.0e10;
    let dr2 = 2.0e10_f64 - 1.0e10;
    let expected_int_0 =
        1.0e-6_f64.sqrt() * dr1 / 2.5e10 + 5.0e-8_f64.sqrt() * dr2 / 1.5e10;
    let expected_0 = 2.0_f64.sqrt() * PI * PI / expected_int_0;
    let got_0 = eval_astero_report_scalars(&model, &phot).3;
    assert_eq!(got_0.to_bits(), expected_0.to_bits());

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.delta_pg_mode_freq = 50.0;
    }).unwrap();
    let got_50 = eval_astero_report_scalars(&model, &phot).3;
    let expected_int_50 = 1.0e-6_f64.sqrt() * dr1 / 2.5e10;
    let expected_50 = 2.0_f64.sqrt() * PI * PI / expected_int_50;
    assert_eq!(got_50.to_bits(), expected_50.to_bits());
    assert_ne!(got_50.to_bits(), got_0.to_bits());
}

#[test]
fn test_center_value_by_matches_upstream_degenerate_ieee754_cases() {
    let p = [10.0_f64, 20.0];

    // 1. `target == 0.0` with positive `dq` yields `0.0 / 0.0 = NaN`.
    let m_zero_tgt = make_center_test_model(vec![0.5, 0.5], 0.0);
    assert_eq!(
        center_value(&m_zero_tgt, &p).unwrap().to_bits(),
        0xFFF8_0000_0000_0000
    );

    // 2. `target < 0.0` with positive center `dq` yields `p[nz - 1]`.
    let m_neg_tgt = make_center_test_model(vec![0.5, 0.5], -1.0e-3);
    let got_neg = center_value(&m_neg_tgt, &p).expect("negative target");
    let expected_neg: f64 = ((20.0 * 0.5) * (-1.0e-3) / 0.5) / (-1.0e-3);
    assert_eq!(got_neg.to_bits(), expected_neg.to_bits());

    // 3. `target < 0.0` with `dq[nz - 1] == 0.0` yields `NaN`.
    let m_neg_zero_dq = make_center_test_model(vec![0.5, 0.0], -1.0e-3);
    assert_eq!(
        center_value(&m_neg_zero_dq, &p).unwrap().to_bits(),
        0xFFF8_0000_0000_0000
    );

    // 4. All-zero `dq` with `target > 0.0` yields `0.0 / 0.0 = NaN`.
    let m_all_zero = make_center_test_model(vec![0.0, 0.0], 1.0e-8);
    assert_eq!(
        center_value(&m_all_zero, &p).unwrap().to_bits(),
        0xFFF8_0000_0000_0000
    );

    // 5. `nz == 0` with empty `dq` and `p` yields `0.0 / 0.0 = NaN`.
    let m_empty = make_center_test_model(Vec::new(), 1.0e-8);
    assert_eq!(
        center_value(&m_empty, &[]).unwrap().to_bits(),
        0xFFF8_0000_0000_0000
    );
}

#[test]
fn test_center_value_and_avg_x_reject_mismatches_and_unknown_nuclide() {
    let model = make_center_test_model(vec![0.5, 0.5], 1.0e-8);
    assert!(matches!(
        center_value_by(&model, 1, |k| k as f64),
        Err(StarError::InvalidInput(_))
    ));
    // A longer array is read only over `nz` cells, as upstream's `p(:)`.
    assert!(center_value_by(&model, 3, |k| k as f64).is_ok());
    assert!(matches!(
        center_value(&model, &[1.0]),
        Err(StarError::InvalidInput(_))
    ));

    let mut bad_dq = model.clone();
    bad_dq.dq.pop();
    assert!(matches!(
        center_value(&bad_dq, &[1.0, 2.0]),
        Err(StarError::InvalidInput(_))
    ));

    assert!(matches!(
        center_avg_x_slot(&model, Some(model.species)),
        Err(StarError::InvalidInput(_))
    ));

    let mut bad_xa = model.clone();
    bad_xa.xa.pop();
    assert!(matches!(
        center_avg_x_slot(&bad_xa, Some(0)),
        Err(StarError::InvalidInput(_))
    ));

    assert!(matches!(
        center_avg_x_by_name(&model, "not_a_nuclide"),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_center_avg_x_returns_zero_only_when_valid_nuclide_absent() {
    let mut model = make_center_test_model(vec![0.5, 0.3, 0.2], 0.35);
    // Set `h1` = [0.7, 0.4, 0.1], `he4` = [0.28, 0.58, 0.88].
    model.xa = vec![0.7, 0.28, 0.4, 0.58, 0.1, 0.88];

    assert_eq!(center_avg_x_slot(&model, None).unwrap(), 0.0);
    assert_eq!(center_avg_x_by_name(&model, "si28").unwrap(), 0.0);

    let expected_h1: f64 =
        (0.1 * 0.2 + (0.4 * 0.3) * (0.35 - 0.2) / 0.3) / 0.35;
    let got_h1 = center_avg_x_by_name(&model, "h1").expect("h1");
    assert_eq!(got_h1.to_bits(), expected_h1.to_bits());
}
#[test]
fn test_mixing_regions_stop_at_max_num_mixing_regions() {
    // `get_mixing_regions` exits at `n == max_num_mixing_regions` (100,
    // `star_data_def.inc:359`; `report.f90:1412`): a region beyond the
    // hundredth from the surface is never ranked, however large.
    let n_small = 100;
    let nz = 2 * n_small + 51;
    let mut dq = vec![1.0e-6; 2 * n_small];
    dq.extend(vec![0.99 / 51.0; 51]);
    let mut model = make_center_test_model(dq.clone(), 1.0e-8);
    let mut types = Vec::with_capacity(nz);
    for _ in 0..n_small {
        types.push(MixingType::ConvectiveMixing);
        types.push(MixingType::NoMixing);
    }
    types.extend(vec![MixingType::ConvectiveMixing; 51]);
    model.mixing_type = types;
    let mut q = Vec::with_capacity(nz);
    let mut acc = 1.0;
    for &d in &dq {
        q.push(acc);
        acc -= d;
    }
    model.q = q;
    model.xmstar = M_SUN;
    model.mstar = M_SUN;
    model.m = model.q.iter().map(|x| x * M_SUN).collect();
    let summary = eval_conv_and_mx_summary(&model);
    let (top, bot) = summary.largest_conv_top_bot.expect("a region");
    assert!(
        bot < 2 * n_small,
        "the deep region past the 100th was ranked: ({top}, {bot})"
    );
}

#[test]
fn test_rsp_eval_epsnuc_zones_measured_zero_and_errors_when_unmeasured() {
    let mut model = make_conv_core_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    let measured = eval_epsnuc_zones_checked(&model)
        .expect("active RSP with nz > 0 should match measured +0.0");
    assert!(measured.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));

    model.aux.burn_zone_mass_non_rsp_computed = true;
    assert!(matches!(
        eval_epsnuc_zones_checked(&model),
        Err(StarError::InvalidInput(_))
    ));

    model.aux.burn_zone_mass_non_rsp_computed = false;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2.change_rsp_flag = true;
        ctl_mut.rsp2.new_rsp_flag = true;
    }).unwrap();
    assert!(matches!(
        eval_epsnuc_zones_checked(&model),
        Err(StarError::InvalidInput(_))
    ));

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2.change_rsp_flag = false;
    }).unwrap();
    model.nz = 0;
    assert!(matches!(
        eval_epsnuc_zones_checked(&model),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_center_omega_div_omega_crit_matches_upstream_mul_div_order() {
    // Compiled MESA `26.4.1` Fortran oracle
    // (`benchmarks/fortran_mesa/center_omega_oracle/gen_center_omega_oracle.f90`
    // and `expected.txt`, matching `star/private/report.f90:573-592`):
    // uses `dp` from `const_def` with hard-coded `wc = 3.0_dp` (it does
    // not evaluate `omega_crit` or `get_Lrad_div_Ledd`) to verify
    // `dx = dq(k) * omega(k) / wc` mul-div evaluation order, the
    // `sum_dq >= target_dq` accumulation loop, and `min(1d0, sum_x/sum_dq)`,
    // yielding `0x3feb_6db6_db6d_b6dd` (whereas `(omega(k) / wc) * dq(k)`
    // yields `0x3feb_6db6_db6d_b6dc`, 1 ULP lower). In the Rust test model,
    // constant `t` makes `get_lrad_div_ledd == 0.0`, `w_div_wc == 0.0`
    // gives `rmid == 1.0`, and `cgrav * m_grav == 9.0` yields `wc == 3.0`.
    const FORTRAN_MUL_DIV_BITS: u64 = 0x3feb_6db6_db6d_b6dd;

    let mut model = make_center_test_model(vec![0.5, 0.3, 0.2], 0.35);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    model.r = vec![1.0; 3];
    model.r_center = 1.0;
    model.rmid = vec![1.0; 3];
    model.m_grav = vec![9.0; 3];
    model.cgrav = vec![1.0; 3];
    model.t = vec![1.0e5; 3];
    model.dm_bar = vec![1.0; 3];
    model.aux.w_div_wc = vec![0.0; 3];
    // `set_rotation_info` stores `r_equatorial = r` at `w_div_wc = 0`
    // (`star/private/hydro_rotation.f90:556-562`), which `omega_crit` reads.
    model.aux.r_equatorial = vec![1.0; 3];
    model.omega = vec![1.0, 2.0, 3.0];

    let got = eval_center_omega_div_omega_crit(&model)
        .expect("eval_center_omega_div_omega_crit");
    assert_eq!(got.to_bits(), FORTRAN_MUL_DIV_BITS);

    // Hand-derivable exact edge cases: zero omega -> +0.0, omega > wc
    // clamps at 1.0 (`min(1d0, sum_x/sum_dq)`), disabled rotation -> +0.0,
    // `sum_dq == 0` -> `NaN.min(1.0) == 1.0` (`min(1d0, 0/0)` in gfortran),
    // and `nz == 0` mirrors `report.f90:192-199, 573-592` (`1.0` when
    // `rotation_flag`, `0.0` when disabled).
    model.omega = vec![0.0; 3];
    assert_eq!(
        eval_center_omega_div_omega_crit(&model)
            .expect("zero omega")
            .to_bits(),
        0.0_f64.to_bits()
    );

    model.omega = vec![1.0e6; 3];
    assert_eq!(
        eval_center_omega_div_omega_crit(&model)
            .expect("clamped")
            .to_bits(),
        1.0_f64.to_bits()
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.center_avg_value_dq = 0.0;
    }).unwrap();
    assert_eq!(
        eval_center_omega_div_omega_crit(&model)
            .expect("sum_dq == 0")
            .to_bits(),
        1.0_f64.to_bits()
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.center_avg_value_dq = 0.35;
    }).unwrap();

    let mut empty_model = make_center_test_model(Vec::new(), 0.35);
    empty_model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    assert_eq!(
        eval_center_omega_div_omega_crit(&empty_model)
            .expect("nz == 0 rotating")
            .to_bits(),
        1.0_f64.to_bits()
    );
    empty_model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    assert_eq!(
        eval_center_omega_div_omega_crit(&empty_model)
            .expect("nz == 0 non-rotating")
            .to_bits(),
        0.0_f64.to_bits()
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    assert_eq!(
        eval_center_omega_div_omega_crit(&model)
            .expect("rotation off")
            .to_bits(),
        0.0_f64.to_bits()
    );

    // `dq` length mismatch propagates `InvalidInput`.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    model.dq.pop();
    assert!(matches!(
        eval_center_omega_div_omega_crit(&model),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_eval_conv_time_scale_zone_matches_left_to_right_upstream_order() {
    // 1. Hand-derivable exact binary case (`star/private/star_utils.f90:3700-3727`):
    //    g = 2.0, rho = 0.5, Peos = 1.0, chiT = 1.0, chiRho = 0.5,
    //    brunt_B = 0.25, grada = 0.25, dlnT = 0 -> f = 4.0, brunt_N2 = 2.0,
    //    tau_conv = 1 / sqrt(2).
    let mut model = make_center_test_model(vec![0.5, 0.5], 1.0e-8);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_b = true;
    }).unwrap();
    model.grav = vec![2.0, 2.0];
    model.rho = vec![0.5, 0.5];
    model.peos = vec![1.0, 1.0];
    model.chi_t = vec![1.0, 1.0];
    model.chi_rho = vec![0.5, 0.5];
    model.brunt_b = vec![0.25, 0.25];
    model.grada = vec![0.25, 0.25];
    model.ln_peos = vec![0.0, 0.0];
    model.ln_t = vec![0.0, 0.0];
    assert_eq!(
        eval_conv_time_scale_zone(&model, 1).to_bits(),
        (1.0_f64 / 2.0_f64.sqrt()).to_bits()
    );

    // 2. Compiled MESA `26.4.1` Fortran oracle
    //    (`benchmarks/fortran_mesa/conv_time_scale_oracle/gen_conv_time_scale_oracle.f90`,
    //    `star/private/star_utils.f90:3717`):
    //    `f = pow2(grav)*rho_face/Peos_face*chiT_face/chiRho_face`
    //    evaluated left-to-right at (g=3, rho=0.3, P=1.7, chiT=2.9, chiRho=2.3,
    //    brunt_B=0.25, grada=0.25, dlnT=0) yields
    //    `tau = 0x3FEF_FAC4_6506_2AF5` (`9.9936122638004454E-01`), whereas
    //    pairwise grouping `(g*g)*(rho/P)*(chiT/chiRho)` differs by 1 ULP.
    model.grav = vec![3.0, 3.0];
    model.rho = vec![0.3, 0.3];
    model.peos = vec![1.7, 1.7];
    model.chi_t = vec![2.9, 2.9];
    model.chi_rho = vec![2.3, 2.3];

    let got_tau = eval_conv_time_scale_zone(&model, 1);
    assert_eq!(got_tau.to_bits(), 0x3FEF_FAC4_6506_2AF5_u64);

    let f_grouped = (3.0_f64 * 3.0) * (0.3 / 1.7) * (2.9 / 2.3);
    let grouped_tau = 1.0_f64 / (f_grouped * 0.5).abs().sqrt();
    assert_ne!(got_tau.to_bits(), grouped_tau.to_bits());

    // `k_in = 0` clamps to face 1 (`k = max(2, k_in)` in 1-based Fortran).
    assert_eq!(
        eval_conv_time_scale_zone(&model, 0).to_bits(),
        got_tau.to_bits()
    );

    // `brunt_B = 0` yields `0.0`, and `calculate_Brunt_B = false` yields
    // sentinel `(min = 0.0, max = 1e99)`.
    model.brunt_b[1] = 0.0;
    assert_eq!(
        eval_conv_time_scale_zone(&model, 1).to_bits(),
        0.0_f64.to_bits()
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_b = false;
    }).unwrap();
    let (min_tc, max_tc) = eval_conv_time_scales(&model);
    assert_eq!(min_tc.to_bits(), 0.0_f64.to_bits());
    assert_eq!(max_tc.to_bits(), 1.0e99_f64.to_bits());
}

#[test]
fn test_do_report_summaries_matches_report_and_preserves_cgs_solver_path() {
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    crate::init::load_model::finish_load_model(
        &mut model,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("finish_load_model");
    for k in 0..model.nz {
        let expected = spyres_math::exp(model.ln_s[k]) / (AVO * KERG);
        assert_eq!(model.entropy[k].to_bits(), expected.to_bits(), "{k}");
        let dr = if k + 1 == model.nz {
            model.r[k] - model.r_center
        } else {
            model.r[k] - model.r[k + 1]
        };
        assert_eq!(
            model.aux.dr_div_csound[k].to_bits(),
            (dr / model.csound[k]).to_bits(),
            "{k}"
        );
    }

    // Subsequent `set_hydro_vars` repopulates CGS `exp(lnS)` for solver
    // `eval_eps_grav_lns_cell`; `do_report_summaries` restores k_B/baryon.
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    assert!(model.entropy[0] > 1.0e6);
    do_report_summaries(&mut model).expect("do_report_summaries");
    assert!(model.entropy[0] < 1.0e4);
}

#[test]
fn test_do_report_summaries_errors_on_non_finite_and_short_arrays() {
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    model.ln_s[0] = f64::NAN;
    assert!(matches!(
        do_report_summaries(&mut model),
        Err(StarError::MicrophysicsError(_))
    ));

    // In `strict` (`exp_rd`), finite overflow rounds down to `f64::MAX`,
    // while `f64::INFINITY` preserves `+inf` across both math backends.
    model.ln_s[0] = f64::INFINITY;
    assert!(matches!(
        do_report_summaries(&mut model),
        Err(StarError::MicrophysicsError(_))
    ));

    model.ln_s[0] = 20.0;
    model.entropy.pop();
    assert!(matches!(
        do_report_summaries(&mut model),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_lns_eps_grav_need_to_setvars_matches_mesa_solver_iter_0_and_1() {
    use crate::evolve::support::{
        record_start_of_step_energy_integrals, set_start_of_step_info,
        StartOfStepCall,
    };
    use crate::hydro::eps_grav::eval_eps_grav_lns_cell;
    use crate::hydro::eqns::{eval_henyey_equations_into, HenyeySystem};
    use crate::mesh::adjust_mass::do_adjust_mass_step;
    use crate::solver::support::set_vars_for_solver;

    let setup = |mdot: f64| -> (StarModel, usize) {
        let mut m = crate::init::zams::load_zams_model(
            StarControls {
                zbase: 0.02,
                energy_eqn_option: crate::controls::EnergyEqnOption::EpsGrav,
                eps_grav_factor: 1.0,
                gamma_ln_s_eps_grav_full_on: 150.0,
                gamma_ln_s_eps_grav_full_off: 120.0,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams");
        m.dt = 1.0e8;
        m.mstar_dot = mdot;
        m.aux.need_to_setvars = true;
        m.save_start_values().expect("save_start_values");
        let k = m.nz / 2;
        (m, k)
    };

    // Path A (mdot == 0): `set_start_of_step_info` runs `set_vars`
    // (`need_to_setvars = false`) then `do_report_entropy` (`k_B/baryon`),
    // `do_adjust_mass_step` keeps `need_to_setvars == false`, so
    // `solver_iter == 0` skips `set_vars` (`solver_support.f90:108-118`,
    // `eps_grav.f90:226`) and `solver_iter == 1` restores CGS (`micro`).
    let (mut m0, k) = setup(0.0);
    set_start_of_step_info(&mut m0, StartOfStepCall::AfterPrepareForNewTry)
        .expect("start_of_step");
    assert!(!m0.aux.need_to_setvars);
    let s_kerg_expected = eval_cell_entropy_kerg(&m0, k);
    assert_eq!(m0.entropy[k].to_bits(), s_kerg_expected.to_bits());
    let dt = m0.dt;
    do_adjust_mass_step(&mut m0, dt).expect("zero mdot");
    assert!(!m0.aux.need_to_setvars);
    record_start_of_step_energy_integrals(&mut m0);

    m0.aux.eos_frac_pc[k] = 1.0;
    m0.gam_start[k] = 200.0;
    m0.aux.solver_iter = 0;
    m0.aux.doing_struct_burn_mix = true;
    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    eval_henyey_equations_into(&mut m0, false, &mut sys).expect("iter 0 equ");
    assert!(m0.aux.need_to_setvars);
    assert_eq!(m0.entropy[k].to_bits(), s_kerg_expected.to_bits());
    let eg_iter0 = eval_eps_grav_lns_cell(&m0, k).val;
    assert_eq!(m0.eps_grav_ad[k].val.to_bits(), eg_iter0.to_bits());

    let xh_start = m0.xh.clone();
    let mut solver_dx = vec![0.0_f64; m0.nz * m0.layout.nvar_hydro];
    m0.aux.solver_iter = 1;
    set_vars_for_solver(&mut m0, false, &xh_start, &mut solver_dx)
        .expect("set_vars_for_solver");
    eval_henyey_equations_into(&mut m0, false, &mut sys).expect("iter 1 equ");
    let s_cgs_expected = spyres_math::exp(m0.ln_s[k]);
    assert!((m0.entropy[k] - s_cgs_expected).abs() <= 1.0e-12 * s_cgs_expected);
    assert!(m0.entropy[k] > 1.0e6);
    let eg_iter1 = eval_eps_grav_lns_cell(&m0, k).val;
    assert_eq!(m0.eps_grav_ad[k].val.to_bits(), eg_iter1.to_bits());
    assert!((eg_iter1 - eg_iter0).abs() > 0.0);

    // Path B (mdot != 0): `do_adjust_mass_step` sets `need_to_setvars` so
    // `solver_iter == 0` runs `set_hydro_vars` and restores CGS directly.
    let (mut m1, k1) = setup(-1.0e-9 * M_SUN / SECYER);
    set_start_of_step_info(&mut m1, StartOfStepCall::AfterPrepareForNewTry)
        .expect("start_of_step");
    assert!(m1.entropy[k1] < 1.0e4);
    let dt1 = m1.dt;
    do_adjust_mass_step(&mut m1, dt1).expect("nonzero mdot");
    assert!(m1.aux.need_to_setvars);
    record_start_of_step_energy_integrals(&mut m1);
    m1.aux.eos_frac_pc[k1] = 1.0;
    m1.gam_start[k1] = 200.0;
    m1.aux.solver_iter = 0;
    m1.aux.doing_struct_burn_mix = true;
    eval_henyey_equations_into(&mut m1, false, &mut sys)
        .expect("iter 0 equ nonzero mdot");
    assert!(m1.entropy[k1] > 1.0e6);
}

#[test]
fn test_step_report_context_compute_propagates_short_array_errors() {
    let mut model = StarModel::new(
        2,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dq = vec![0.5, 0.5];
    model.r = vec![2.0, 1.0];
    model.lum = vec![1.0, 1.0];
    model.m = vec![1.0, 0.5];
    assert!(StepReportContext::compute(&model).is_ok());
    assert!(StepReportContext::compute_checked(&model).is_ok());

    let mut short_cat = model.clone();
    short_cat.aux.eps_nuc_categories.truncate(1);
    assert!(matches!(
        StepReportContext::compute(&short_cat),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        StepReportContext::compute_checked(&short_cat),
        Err(StarError::InvalidInput(_))
    ));

    let mut short_dq = model;
    short_dq.dq.truncate(1);
    assert!(matches!(
        StepReportContext::compute(&short_dq),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_eval_csound_at_and_rsp_csound_face_match_upstream_expressions() {
    // Transcription check of upstream `eval_csound`
    // (`star/private/star_utils.f90:368-381`, `sqrt(gamma1*Peos/rho)`
    // with `ierr = -1` on `cs2 < 0` and no `rho <= 0` guard) and `RSP`
    // internal face midpoint `0.5 * (cs(k) + cs(k-1))`
    // (`star/private/rsp_def.f90:850-854`) on synthetic inputs; hosted E2E
    // runs verify MESA 26.4.1 trajectories.
    let mut model = make_center_test_model(vec![0.1, 0.3, 0.6], 0.5);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    model.gamma1[0] = 1.45;
    model.peos[0] = 2_150.0;
    model.rho[0] = 3.5e-8;
    // Distinct stale `csound[0]` proves `eval_csound_at` reads `(gamma1, Peos, rho)`.
    model.csound = vec![1.0e5, 1.37e6, 1.21e6];

    let expected_cs_eval =
        (model.gamma1[0] * model.peos[0] / model.rho[0]).sqrt();
    let expected_cs_face2 = 0.5 * (model.csound[2] + model.csound[1]);
    assert_eq!(
        eval_csound_at(&model, 0).expect("eval_csound_at").to_bits(),
        expected_cs_eval.to_bits()
    );
    assert_eq!(csound_face_at(&model, 0).to_bits(), 1.0e5_f64.to_bits());
    assert_eq!(
        csound_face_at(&model, 2).to_bits(),
        expected_cs_face2.to_bits()
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = false;
    }).unwrap();
    let expected_alfa_beta = model.face_value_alfa_beta(&model.csound, 2);
    assert_eq!(
        csound_face_at(&model, 2).to_bits(),
        expected_alfa_beta.to_bits()
    );
    assert_ne!(expected_cs_face2.to_bits(), expected_alfa_beta.to_bits());

    // `cs2 < 0` returns `Err` (`ierr = -1`); `NaN` (`0/0`) passes through `sqrt`.
    model.peos[0] = -1.0;
    assert!(matches!(
        eval_csound_at(&model, 0),
        Err(StarError::InvalidInput(_))
    ));
    model.peos[0] = 0.0;
    model.rho[0] = 0.0;
    assert_eq!(
        eval_csound_at(&model, 0)
            .expect("NaN passes through")
            .to_bits(),
        0xFFF8_0000_0000_0000
    );
    assert!(matches!(
        eval_csound_at(&model, 3),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_set_mass_conv_core_does_not_clamp_negative_gap_dq_limit_and_eps_burn_smoke(
) {
    let mut model = make_conv_core_test_model();
    model.aux.mixing.cz_bot_mass = vec![0.2 * M_SUN];
    model.aux.mixing.cz_top_mass = vec![0.4 * M_SUN];
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.conv_core_gap_dq_limit = 0.0;
    }).unwrap();
    let sum_zero = eval_conv_and_mx_summary(&model);
    assert!((sum_zero.mass_conv_core - 0.4).abs() < 1.0e-12);
    assert_eq!(
        sum_zero.mass_semiconv_core.to_bits(),
        set_mass_semiconv_core(sum_zero.mass_conv_core).to_bits()
    );

    // Upstream `report.f90:461` (`dm_limit = conv_core_gap_dq_limit * xmstar`)
    // does not clamp negative limits to 0 (#789).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.conv_core_gap_dq_limit = -0.05;
    }).unwrap();
    let sum_neg = eval_conv_and_mx_summary(&model);
    assert_eq!(sum_neg.mass_conv_core.to_bits(), 0.0_f64.to_bits());

    // `set_power_info::center_value_eps_burn` matches `center_value_by`.
    model.aux.eps_nuc_categories = vec![[0.0; spyres_chem::NUM_CATEGORIES]; 3];
    model.aux.eps_nuc_categories[2][0] = 123.0;
    model.aux.eps_nuc_categories[1][0] = 50.0;
    let ce0 = center_value_eps_burn(&model, 0).expect("center_value_eps_burn");
    assert!((ce0 - 123.0).abs() < 1.0e-12);
    assert_eq!(get_mixing_regions(&model).len(), 1);
}

/// `count_regions`, `remove_region` and `region_top`
/// (`star/private/history.f90:753-853`) on a hand-built 6-cell type array
/// (surface first): regions from the centre are `[4..5]=7`, `[2..3]=3`,
/// `[0..1]=1` (0-based), with `q` tops `q[4] = 0.2`, `q[2] = 0.5`, and 1.
#[test]
fn test_history_region_helpers_follow_upstream_scan_from_centre() {
    use crate::io::report::summaries::{
        count_regions, region_top_0based, remove_region,
    };
    let q = [1.0, 0.8, 0.5, 0.4, 0.2, 0.1];
    let types = [1, 1, 3, 3, 7, 7];
    // Region thicknesses in q: 0.2 (centre), 0.3, 0.5; thinnest = centre.
    assert_eq!(count_regions(&q, &types), (3, 4, 5));
    assert_eq!(region_top_0based(&types, 1), Some(4));
    assert_eq!(region_top_0based(&types, 2), Some(2));
    assert_eq!(region_top_0based(&types, 3), Some(0));
    assert_eq!(region_top_0based(&types, 4), None);
    // `min_ktop > 1` merges with the region above (`:818-819`).
    let mut t = types;
    remove_region(&mut t, 4, 5);
    assert_eq!(t, [1, 1, 3, 3, 3, 3]);
    // `min_ktop == 1` and `min_kbot < nz` merges with the one below.
    let mut t = types;
    remove_region(&mut t, 0, 1);
    assert_eq!(t, [3, 3, 3, 3, 7, 7]);
    // The whole star as one region: upstream prints and leaves it.
    let mut t = [5, 5, 5];
    remove_region(&mut t, 0, 2);
    assert_eq!(t, [5, 5, 5]);
}

/// `set_burn_types` (`star/private/history.f90:621-624`): `b_type =
/// int(sign(1, val) * max(0, 1 + safe_log10(|val|)))`; `val = 0` and
/// `|val| < 0.1` give 0, `val = -1e3` gives -4, `val = 5e5` gives 6.
/// `interpolate_burn_bdy_q` at `k <= 0` is `-1` and at `k = 1` is `q(1)`.
#[test]
fn test_set_burn_types_and_burn_bdy_follow_upstream_formula() {
    use crate::io::report::summaries::{
        interpolate_burn_bdy_q, interpolate_burn_bdy_r, set_burn_types,
    };
    let mut model = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.q = vec![1.0, 0.75, 0.5, 0.25];
    model.dq = vec![0.25; 4];
    model.r = vec![4.0, 3.0, 2.0, 1.0];
    model.rmid = vec![3.5, 2.5, 1.5, 0.5];
    model.eps_nuc = vec![0.0, 0.05, -1.0e3, 5.0e5];
    model.non_nuc_neu = vec![0.0; 4];
    assert_eq!(set_burn_types(&model, 240_000), vec![0, 0, -4, 6]);
    assert_eq!(
        interpolate_burn_bdy_q(&model, -1).to_bits(),
        (-1.0f64).to_bits()
    );
    assert_eq!(
        interpolate_burn_bdy_q(&model, 1).to_bits(),
        1.0f64.to_bits()
    );
    assert_eq!(
        interpolate_burn_bdy_r(&model, 1).to_bits(),
        1.0f64.to_bits()
    );
    // `k = 2`: eps1 = 0.05, eps0 = 0 -> bv = 0, eps = 1; d0 = -1, d1 = -0.95,
    // d0*d1 >= 0 so the value is `q(2)` and `r(2)/r(1)`.
    assert_eq!(
        interpolate_burn_bdy_q(&model, 2).to_bits(),
        0.75f64.to_bits()
    );
    assert_eq!(
        interpolate_burn_bdy_r(&model, 2).to_bits(),
        0.75f64.to_bits()
    );
}

/// Every row of the gfortran oracle for the default star history and profile
/// column formats (`benchmarks/fortran_mesa/star_log_format_oracle`):
/// `(1pes40.16e3, 1x)` through [`write_fortran_1pes_e3`] (and, for finite
/// values, [`write_mesa_dbl_width`]), `(i40, 1x)` through
/// [`write_mesa_int_width`], and `(a40, 1x)` through [`write_mesa_txt_width`].
#[test]
fn test_star_log_formats_match_gfortran_for_every_oracle_row() {
    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/star_log_format_oracle/expected.txt"
    ));
    let strs = [
        "model_number",
        "a",
        "1234567890123456789012345678901234567890",
        "12345678901234567890123456789012345678901",
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "\"r26.4.1\"",
    ];
    let (mut nd, mut ni, mut na) = (0, 0, 0);
    for line in ORACLE.lines() {
        let (key, field) = line.split_at(line.len() - 41);
        let key = key.strip_suffix(' ').expect("key separator");
        let mut got = String::new();
        match &key[..1] {
            "D" => {
                let bits = u64::from_str_radix(&key[1..], 16).expect("hex");
                let x = f64::from_bits(bits);
                write_fortran_1pes_e3(&mut got, x, 40);
                if x.is_finite() {
                    let mut via = String::new();
                    write_mesa_dbl_width(&mut via, x, 40);
                    assert_eq!(via, field, "dbl {key}");
                }
                nd += 1;
            }
            "I" => {
                let v: i64 = key[1..].parse().expect("int");
                write_mesa_int_width(&mut got, v, 40);
                ni += 1;
            }
            "A" => {
                let n: usize = key[1..].parse().expect("len");
                assert_eq!(strs[na].len(), n);
                write_mesa_txt_width(&mut got, strs[na], 40);
                na += 1;
            }
            other => panic!("unknown oracle row kind {other}"),
        }
        assert_eq!(got, field, "row {key}");
    }
    assert_eq!((nd, ni, na), (46, 7, 6), "every oracle row consumed");
}

/// `profile.f90:541` (`center_eta = s% center_degeneracy`) and
/// `profile_getval.f90:981-984` (`v_div_csound = s% v_div_csound(k)`) read
/// the values stored by the last `do_report` (`report.f90:177, 316`), so a
/// subsequent `set_vars` without a new `do_report` (as in
/// `profile_starting_model`, `run_star_support.f90:482-486`) updates `eta`
/// and `csound` while leaving `center_eta` and `v_div_csound` at the
/// `do_report` snapshot (`#1727`).
#[test]
fn test_profile_reads_do_report_center_eta_and_v_div_csound_across_set_vars() {
    use crate::io::log_reader::read_mesa_log_str;
    use crate::io::profile::{
        format_star_profile_text, parse_star_profile_columns,
    };

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            v_flag: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    model.v = vec![1.0e5; model.nz];
    crate::init::load_model::finish_load_model(
        &mut model,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
    .expect("finish_load_model");

    let reported_eta = model
        .aux
        .center_degeneracy
        .expect("center_degeneracy set by do_report");
    let reported_vdc0 = model.aux.v_div_csound[0];
    assert_eq!(
        reported_eta.to_bits(),
        center_value(&model, &model.eta).expect("eta").to_bits()
    );
    assert_eq!(
        reported_vdc0.to_bits(),
        (model.v[0] / csound_face_at(&model, 0)).to_bits()
    );

    // Mutate `eta` and `csound` as a post-`do_report` `star_set_vars` would,
    // without calling `do_report` again.
    let updated_eta = model.eta[model.nz - 1] + 0.25;
    let updated_cs0 = model.csound[0] * 1.1;
    for e in &mut model.eta {
        *e += 0.25;
    }
    model.csound[0] = updated_cs0;

    let specs =
        parse_star_profile_columns("zone\ncsound\neta\nv_div_csound\n", None)
            .expect("specs");
    let tbl = read_mesa_log_str(&format_star_profile_text(&model, &specs))
        .expect("parse profile");
    let got_center_eta = match tbl
        .header
        .iter()
        .find(|(k, _)| k == "center_eta")
        .map(|(_, v)| v)
    {
        Some(crate::io::log_reader::MesaHeaderValue::Float(v)) => *v,
        other => panic!("unexpected center_eta header: {other:?}"),
    };
    let got_vdc0 = tbl.column("v_div_csound").expect("v_div_csound")[0];
    let got_cs0 = tbl.column("csound").expect("csound")[0];
    let got_eta_c = tbl.column("eta").expect("eta")[model.nz - 1];

    assert_eq!(got_center_eta.to_bits(), reported_eta.to_bits());
    assert_eq!(got_vdc0.to_bits(), reported_vdc0.to_bits());
    assert_eq!(got_cs0.to_bits(), updated_cs0.to_bits());
    assert_eq!(got_eta_c.to_bits(), updated_eta.to_bits());
}

#[test]
fn test_unset_report_fields_alloc_resize_and_fail_loud_readers() {
    use crate::evolve::termination::do_check_limits;
    use crate::io::history::{
        evaluate_star_history_row, parse_star_history_columns,
    };
    use crate::io::profile::{
        format_star_profile_text_checked, parse_star_profile_columns,
    };
    use crate::io::rsp_map::{format_rsp_map_rows, parse_rsp_map_columns};
    use crate::state::hydro_state::MESA_ALLOC_SNAN;

    // 1. Default (`fill_arrays_with_nans = false`,
    //    `zero_when_allocate = false`):
    //    `center_degeneracy` is `None`, `v_div_csound` / `dr_div_csound` start
    //    empty, and `resize_zones` / `aux.resize` never zero-fill them.
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    assert!(model.aux.center_degeneracy.is_none());
    assert_eq!(model.aux.v_div_csound, [] as [f64; 0]);
    assert_eq!(model.aux.dr_div_csound, [] as [f64; 0]);

    let nz0 = model.nz;
    model.aux.resize(nz0 + 4, model.species);
    assert_eq!(model.aux.v_div_csound, [] as [f64; 0]);
    assert_eq!(model.aux.dr_div_csound, [] as [f64; 0]);
    model.resize_zones(nz0 + 8);
    assert_eq!(model.aux.v_div_csound, [] as [f64; 0]);
    assert_eq!(model.aux.dr_div_csound, [] as [f64; 0]);
    model.resize_zones(nz0);
    assert_eq!(model.aux.v_div_csound, [] as [f64; 0]);
    assert_eq!(model.aux.dr_div_csound, [] as [f64; 0]);

    // Pre-`do_report` reads must fail loudly with `StarError::InvalidInput`.
    let zone_only = parse_star_profile_columns("zone\n", None).expect("zone");
    assert!(matches!(
        format_star_profile_text_checked(&model, &zone_only),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("center_eta")
    ));
    let hspecs =
        parse_star_history_columns("center_degeneracy\n", None, &model)
            .expect("history spec");
    assert!(matches!(
        evaluate_star_history_row(&model, &hspecs),
        Err(StarError::InvalidInput(ref msg))
            if msg.contains("center_degeneracy")
    ));
    assert!(matches!(
        do_check_limits(&mut model, None, false),
        Err(StarError::InvalidInput(ref msg))
            if msg.contains("center_degeneracy")
    ));

    // Populate `center_degeneracy` only so profile body/prefix errors surface.
    model.aux.center_degeneracy = Some(0.0);
    let vdc_specs =
        parse_star_profile_columns("zone\nv_div_csound\n", None).expect("vdc");
    assert!(matches!(
        format_star_profile_text_checked(&model, &vdc_specs),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("v_div_csound")
    ));
    let ac_specs = parse_star_profile_columns("zone\nacoustic_radius\n", None)
        .expect("ac_r");
    assert!(matches!(
        format_star_profile_text_checked(&model, &ac_specs),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("dr_div_csound")
    ));
    let ac_d_specs = parse_star_profile_columns("zone\nacoustic_depth\n", None)
        .expect("ac_d");
    assert!(matches!(
        format_star_profile_text_checked(&model, &ac_d_specs),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("dr_div_csound")
    ));
    let (_, rsp_cols) =
        parse_rsp_map_columns("v_div_csound\n", "map.list", &[])
            .expect("rsp map cols");
    assert!(matches!(
        format_rsp_map_rows(&model, &rsp_cols, &[], 1, 1, 0.0),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("v_div_csound")
    ));

    // 2. `fill_arrays_with_NaNs` (`alloc.f90:753, 761, 1756, 1785`):
    //    `init_report_zone_arrays` / `resize_report_zone_arrays` fills with
    //    `MESA_ALLOC_SNAN` when enabled, and readers reject NaN
    //    pre-`do_report`.
    let mut nan_model = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    nan_model.aux.init_report_zone_arrays(4, true, false);
    assert_eq!(nan_model.aux.v_div_csound.len(), 4);
    assert_eq!(nan_model.aux.dr_div_csound.len(), 4);
    assert!(nan_model
        .aux
        .v_div_csound
        .iter()
        .all(|v| v.to_bits() == MESA_ALLOC_SNAN.to_bits()));
    assert!(nan_model
        .aux
        .dr_div_csound
        .iter()
        .all(|v| v.to_bits() == MESA_ALLOC_SNAN.to_bits()));
    nan_model.aux.resize_report_zone_arrays(6, true, false);
    assert_eq!(nan_model.aux.v_div_csound.len(), 6);
    assert!(nan_model
        .aux
        .v_div_csound
        .iter()
        .all(|v| v.to_bits() == MESA_ALLOC_SNAN.to_bits()));

    // Check NaN reads fail loudly with `InvalidInput`.
    let mut nan_zams = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    nan_zams.aux.center_degeneracy = Some(0.0);
    nan_zams.aux.v_div_csound = vec![MESA_ALLOC_SNAN; nan_zams.nz];
    nan_zams.aux.dr_div_csound = vec![MESA_ALLOC_SNAN; nan_zams.nz];
    assert!(matches!(
        format_star_profile_text_checked(&nan_zams, &vdc_specs),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("v_div_csound")
    ));
    assert!(matches!(
        format_star_profile_text_checked(&nan_zams, &ac_specs),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("dr_div_csound")
    ));
    assert!(matches!(
        format_rsp_map_rows(&nan_zams, &rsp_cols, &[], 1, 1, 0.0),
        Err(StarError::InvalidInput(ref msg)) if msg.contains("v_div_csound")
    ));

    // 3. `zero_when_allocate` (`alloc.f90:1758, 1788`): allocates zeros.
    let mut zero_ctrl = StarControls::default();
    zero_ctrl.mix_wind.zero_when_allocate = true;
    let mut zero_model =
        StarModel::new(3, vec![1], StarJobControls::default(), zero_ctrl);
    assert_eq!(zero_model.aux.v_div_csound, vec![0.0; 3]);
    assert_eq!(zero_model.aux.dr_div_csound, vec![0.0; 3]);
    zero_model.resize_zones(5);
    assert_eq!(zero_model.aux.v_div_csound, vec![0.0; 5]);
    assert_eq!(zero_model.aux.dr_div_csound, vec![0.0; 5]);
}

#[test]
fn test_termination_and_history_read_stored_center_degeneracy() {
    use crate::evolve::termination::{do_check_limits, LimitCheckOutcome};
    use crate::io::history::{
        evaluate_star_history_row, parse_star_history_columns, MesaCellValue,
    };

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    do_report_summaries(&mut model).expect("do_report_summaries");
    let stored = model
        .aux
        .center_degeneracy
        .expect("stored center_degeneracy");

    // Mutate `eta` well past `eta_center_limit` without running `do_report`:
    // both history `center_degeneracy` and `do_check_limits` must read the
    // stored `center_degeneracy`, not recompute from `model.eta`.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.eta_center_limit = Some(stored + 1.0);
    }).unwrap();
    for e in &mut model.eta {
        *e += 10.0;
    }
    let hspecs =
        parse_star_history_columns("center_degeneracy\n", None, &model)
            .expect("history spec");
    let row = evaluate_star_history_row(&model, &hspecs).expect("row");
    let got = match row[0].1 {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(i) => panic!("unexpected int: {i}"),
    };
    assert_eq!(got.to_bits(), stored.to_bits());
    assert!(matches!(
        do_check_limits(&mut model, None, false).expect("check limits"),
        LimitCheckOutcome::KeepGoing
    ));

    // Conversely, lower `eta` below the limit while keeping stored
    // `center_degeneracy >= limit`.
    model.aux.center_degeneracy = Some(stored + 2.0);
    for e in &mut model.eta {
        *e = -5.0;
    }
    let out = do_check_limits(&mut model, None, false).expect("terminate");
    assert!(matches!(
        out,
        LimitCheckOutcome::Terminate { ref code, .. }
            if code == "eta_center_limit"
    ));
}

#[test]
fn test_profile_and_history_read_stored_time_step_yr() {
    use crate::io::history::{
        evaluate_star_history_row, parse_star_history_columns, MesaCellValue,
    };
    use crate::io::profile::{
        format_star_profile_text_checked, parse_star_profile_columns,
    };

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    model.dt = 100.0 * spyres_const::SECYER;
    do_report_summaries(&mut model).expect("do_report_summaries");
    assert_eq!(model.aux.time_step_yr.to_bits(), 100.0_f64.to_bits());

    // Mutate `dt` as `ppisn`'s `extras_start_step` does before writing a
    // prehydro/postrelax profile without calling `do_report`: `profile.data`
    // (`time_step`) and `history.data` (`time_step`, `log_dt`, `log_dt_sec`,
    // `time_step_days`, `log_dt_days`) still read stored `time_step_yr`,
    // while `time_step_sec` reads live `model.dt`.
    model.dt = 100.0;
    let pspecs = parse_star_profile_columns("zone\n", None).expect("zone");
    let ptext =
        format_star_profile_text_checked(&model, &pspecs).expect("profile");
    let header_vals: Vec<&str> = ptext
        .lines()
        .nth(2)
        .expect("hdr")
        .split_whitespace()
        .collect();
    let header_names: Vec<&str> = ptext
        .lines()
        .nth(1)
        .expect("hdr")
        .split_whitespace()
        .collect();
    let idx = header_names
        .iter()
        .position(|&n| n == "time_step")
        .expect("time_step header");
    let prof_ts: f64 = header_vals[idx].parse().expect("parse float");
    assert!((prof_ts - 100.0).abs() <= 1.0e-13);

    let hspecs = parse_star_history_columns(
        "time_step\nlog_dt\ntime_step_sec\nlog_dt_sec\ntime_step_days\nlog_dt_days\n",
        None,
        &model,
    )
    .expect("history spec");
    let row = evaluate_star_history_row(&model, &hspecs).expect("row");
    let f = |i: usize| match row[i].1 {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(k) => panic!("unexpected int: {k}"),
    };
    assert_eq!(f(0).to_bits(), 100.0_f64.to_bits());
    assert_eq!(f(1).to_bits(), 2.0_f64.to_bits());
    assert_eq!(f(2).to_bits(), 100.0_f64.to_bits());
    assert!(
        (f(3) - spyres_math::log10(100.0 * spyres_const::SECYER)).abs()
            <= 1.0e-14
    );
    assert!(
        (f(4) - (100.0 * spyres_const::SECYER / 60.0 / 60.0 / 24.0)).abs()
            <= 1.0e-12
    );
}

#[test]
fn test_do_report_summaries_single_loop_error_order() {
    let mut base = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            v_flag: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    base.v = vec![1.0e5; base.nz];

    // Zone 0: `entropy` is checked before `dr_div_csound` and `v`.
    let mut m = base.clone();
    m.ln_s[0] = f64::NAN;
    m.csound[0] = 0.0;
    m.v[0] = f64::NAN;
    let err = do_report_summaries(&mut m).expect_err("entropy fails first");
    assert!(
        matches!(
            err,
            StarError::MicrophysicsError(ref s)
                if s.contains("entropy") && s.contains("zone 1")
        ),
        "{err:?}"
    );

    // Zone 0: `dr_div_csound` precedes `v` / `v_div_csound` at zone 0 AND
    // precedes `entropy` at zone 1 (`do k=1,nz` single loop).
    let mut m = base.clone();
    m.csound[0] = 0.0;
    m.v[0] = f64::NAN;
    m.ln_s[1] = f64::NAN;
    let err = do_report_summaries(&mut m).expect_err("dr_div_csound fails");
    assert!(
        matches!(
            err,
            StarError::MicrophysicsError(ref s)
                if s.contains("dr_div_csound") && s.contains("zone 1")
        ),
        "{err:?}"
    );

    // Zone 0: `v` precedes `v_div_csound` and zone 1 `entropy`.
    let mut m = base.clone();
    m.v[0] = f64::NAN;
    m.ln_s[1] = f64::NAN;
    let err = do_report_summaries(&mut m).expect_err("v fails");
    assert!(
        matches!(
            err,
            StarError::MicrophysicsError(ref s)
                if s.contains("report: v not finite") && s.contains("zone 1")
        ),
        "{err:?}"
    );

    // Zone 0: finite `dr_div_csound` and finite `v`, non-finite
    // `v / csound_face` (`v_div_csound` fails before zone 2 `entropy`).
    let mut m = base.clone();
    m.r[0] = m.r[1] + 1.0e50;
    m.csound[0] = 1.0e-100;
    m.v[0] = 1.0e250;
    m.ln_s[1] = f64::NAN;
    let err = do_report_summaries(&mut m).expect_err("v_div_csound fails");
    assert!(
        matches!(
            err,
            StarError::MicrophysicsError(ref s)
                if s.contains("v_div_csound") && s.contains("zone 1")
        ),
        "{err:?}"
    );

    // Valid zone 0 advances to zone 1 (`dr_div_csound` fails before `v[1]`).
    let mut m = base;
    m.csound[1] = 0.0;
    m.v[1] = f64::NAN;
    let err = do_report_summaries(&mut m).expect_err("zone 2 dr_div_csound");
    assert!(
        matches!(
            err,
            StarError::MicrophysicsError(ref s)
                if s.contains("dr_div_csound") && s.contains("zone 2")
        ),
        "{err:?}"
    );
}
