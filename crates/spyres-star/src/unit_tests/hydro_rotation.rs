// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `hydro/rotation.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::hydro::rotation::{
    eval_fp_ft, eval_i_rot, get1_am_sig, get_rotation_sigmas,
    w_div_w_roche_jrot, w_div_w_roche_omega,
};
use crate::state::model::StarModel;
use spyres_const::{M_SUN, R_SUN, STANDARD_CGRAV, TWO_THIRDS};

#[test]
fn test_w_div_w_roche_zero_inputs_return_exact_zero() {
    assert_eq!(
        w_div_w_roche_jrot(
            R_SUN,
            M_SUN,
            0.0,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.0
    );
    assert_eq!(
        w_div_w_roche_omega(
            R_SUN,
            M_SUN,
            0.0,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.0
    );
}

#[test]
fn test_w_div_w_roche_bisection_matches_independent_upstream_formulas() {
    let j_06 = 1.349_317_070_741_989_9e18;
    let w_j = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        j_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert!(
        (w_j - 0.6).abs() <= 5.0e-7,
        "w_div_w_roche_jrot expected 0.6 within bisection tol 5e-7, got {w_j:.16e}"
    );
    // Sign symmetry for negative jrot below cap (`hydro_rotation.f90:175-177`).
    let w_j_neg = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        -j_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert_eq!(w_j_neg, -w_j);

    let om_06 = 3.437_423_581_036_710_3e-4;
    let w_om = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        om_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert!(
        (w_om - 0.6).abs() <= 5.0e-7,
        "w_div_w_roche_omega expected 0.6 within bisection tol 5e-7, got {w_om:.16e}"
    );
    let w_om_neg = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        -om_06,
        STANDARD_CGRAV,
        0.89,
        0.90,
        false,
    );
    assert_eq!(w_om_neg, -w_om);
}

#[test]
fn test_w_div_w_roche_hard_cap_and_sigmoid_asymptote_match_upstream() {
    // Hard cap when `w_div_wc_flag = false` returns exact `max_w`.
    assert_eq!(
        w_div_w_roche_jrot(
            R_SUN,
            M_SUN,
            1.0e22,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.89
    );
    assert_eq!(
        w_div_w_roche_omega(
            R_SUN,
            M_SUN,
            1.0e-1,
            STANDARD_CGRAV,
            0.89,
            0.90,
            false
        ),
        0.89
    );

    // Smooth sigmoid cap when `w_div_wc_flag = true` approaches `max_w2 = 0.90`.
    let w_sig_j = w_div_w_roche_jrot(
        R_SUN,
        M_SUN,
        1.0e22,
        STANDARD_CGRAV,
        0.89,
        0.90,
        true,
    );
    assert!(
        (w_sig_j - 0.90).abs() <= 1.0e-6,
        "sigmoid jrot asymptote expected 0.90, got {w_sig_j:.16e}"
    );
    let w_sig_om = w_div_w_roche_omega(
        R_SUN,
        M_SUN,
        1.0e-1,
        STANDARD_CGRAV,
        0.89,
        0.90,
        true,
    );
    assert!(
        (w_sig_om - 0.90).abs() <= 1.0e-6,
        "sigmoid omega asymptote expected 0.90, got {w_sig_om:.16e}"
    );
}

#[test]
fn test_eval_i_rot_closed_forms_and_paxton_2019_polynomial() {
    assert_eq!(eval_i_rot(R_SUN, 0.6, true), TWO_THIRDS * R_SUN * R_SUN);
    assert_eq!(eval_i_rot(R_SUN, 0.0, false), TWO_THIRDS * (R_SUN * R_SUN));

    let expected_06 = 3.921_503_060_173_274e21;
    let got_06 = eval_i_rot(R_SUN, 0.6, false);
    let rel = (got_06 - expected_06).abs() / expected_06;
    assert!(
        rel < 1.0e-14,
        "eval_i_rot(R_SUN, 0.6) mismatch: got {got_06:.16e}, expected {expected_06:.16e}"
    );
}

#[test]
fn test_eval_fp_ft_and_am_sig_match_objdump_nan_operand_order() {
    let r = R_SUN;
    let (_, _, r_polar, r_equatorial) =
        eval_fp_ft(r, f64::from_bits(0x7FF8_0000_0000_0000));
    assert_eq!(
        r_equatorial.to_bits(),
        0x7FF8_0000_0000_0000,
        "eval_fp_ft r_equatorial must return NaN when src=r*re_factor is NaN (hydro_rotation.o:0x1333)"
    );
    assert_eq!(
        r_polar.to_bits(),
        r.to_bits(),
        "eval_fp_ft r_polar must select src=r over NaN dst (hydro_rotation.o:0x134b)"
    );

    let mut m = StarModel::new(
        2,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.xmstar = 1.0;
    m.r = vec![2.0, 1.0];
    m.rho = vec![1.0, 1.0];
    m.dm = vec![1.0, 1.0];
    m.dq = vec![0.5, 0.5];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.am_sig_term_limit = 1.0e20;
    }).unwrap();

    // `am_nu[k]` is `dst` at `0xb0d` (`max(0, NaN)` = 0), whereas `0.0` is `dst`
    // at `0xb11` (`max(0, am_nu(k+1))`), so `NaN` in `am_nu[1]` propagates!
    let mut am_sig_nan_k = vec![0.0; 2];
    get1_am_sig(&m, 0, 2, &[f64::NAN, 2.0], &mut am_sig_nan_k, 1.0);
    assert_eq!(
        am_sig_nan_k[0].to_bits(),
        0.0_f64.to_bits(),
        "hydro_rotation.o:0xb0d replaces NaN am_nu[0] with 0.0"
    );
    let mut am_sig_nan_kp1 = vec![0.0; 2];
    get1_am_sig(
        &m,
        0,
        2,
        &[2.0, f64::from_bits(0x7FF8_0000_0000_0000)],
        &mut am_sig_nan_kp1,
        1.0,
    );
    assert_eq!(
        am_sig_nan_kp1[0].to_bits(),
        0x7FF8_0000_0000_0000,
        "hydro_rotation.o:0xb11 keeps src=am_nu[1]=NaN when dst=0.0"
    );

    // `dmbar`: `dq[k]` is `dst` (`0xc38: minsd (%rcx), %xmm0` with `src=dq[k+1]`).
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.am_sig_term_limit = 1.0;
    }).unwrap();
    m.dq = vec![f64::NAN, 0.5];
    let mut am_sig_clamp = vec![0.0; 2];
    get1_am_sig(&m, 0, 2, &[1.0e10, 1.0e10], &mut am_sig_clamp, 1.0);
    assert_eq!(am_sig_clamp[0].to_bits(), 0.5_f64.to_bits());

    m.dq = vec![0.5, f64::NAN];
    let mut am_sig_noclamp = vec![0.0; 2];
    get1_am_sig(&m, 0, 2, &[1.0e10, 1.0e10], &mut am_sig_noclamp, 1.0);
    assert!(am_sig_noclamp[0] > 1.0);

    // `get_rotation_sigmas` (`0x3191: maxsd 0.0, am_sig-am_sig_j`) selects `0.0`.
    m.dq = vec![0.5, 0.5];
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.am_sig_term_limit = 1.0e20;
    }).unwrap();
    m.aux.am_nu_j = vec![1.0, 1.0];
    m.aux.am_nu_omega = vec![1.0, f64::NAN];
    get_rotation_sigmas(&mut m, 0, 2, 1.0);
    assert_eq!(m.aux.am_sig_omega[0].to_bits(), 0.0_f64.to_bits());
}
