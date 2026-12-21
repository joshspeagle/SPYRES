// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `solver/henyey.rs`.

use crate::solver::henyey::next_line_search_alam;

#[test]
fn test_first_backtrack_minimises_quadratic_model() {
    // tmplam = -(-2) / (2 * (1.5 - 1 + 2)) = 2 / 5.
    let alam = next_line_search_alam(true, -2.0, 1.5, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 2.0 / 5.0);
}

#[test]
fn test_first_backtrack_is_floored_at_alam_factor_times_alam() {
    // tmplam = 2 / (2 * (10 - 1 + 2)) = 1/11 < 0.2 * alam = 0.2.
    let alam =
        next_line_search_alam(true, -2.0, 10.0, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 0.2);
}

#[test]
fn test_first_backtrack_has_no_upper_cap() {
    // tmplam = 2 / (2 * (-0.5 - 1 + 2)) = 2; upstream caps only the
    // cubic branch (`star_solver.f90:926`).
    let alam =
        next_line_search_alam(true, -2.0, -0.5, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, 2.0);
}

#[test]
fn test_first_backtrack_with_infinite_tmplam_propagates_like_upstream() {
    // f - fold - slope = -1 - 1 + 2 = 0, so tmplam = 2 / 0 = +inf.
    // Upstream has no finite-value guard (`star_solver.f90:870-931`),
    // so `alam = max(+inf, 0.2, min_corr_coeff) = +inf`.
    let alam =
        next_line_search_alam(true, -2.0, -1.0, 1.0, 0.0, 1.0, 0.0, 1e-3);
    assert_eq!(alam, f64::INFINITY);
}

#[test]
fn test_cubic_backtrack_returns_alam_factor_times_alam() {
    // The cubic minimiser is 0.1408... (a2 > 0 branch), capped at
    // 0.2 * alam = 0.1 by line 926 and floored at 0.2 * alam by line 931.
    let alam =
        next_line_search_alam(false, -1.0, 1.2, 1.0, 1.5, 0.5, 1.0, 1e-3);
    assert_eq!(alam, 0.5 * 0.2);
}

#[test]
fn test_backtrack_is_floored_at_min_corr_coeff() {
    let alam = next_line_search_alam(false, -1.0, 1.2, 1.0, 1.5, 0.5, 1.0, 0.3);
    assert_eq!(alam, 0.3);
}

fn zams_1msun() -> crate::state::model::StarModel {
    crate::init::zams::load_zams_model(
        crate::controls::StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..crate::controls::StarControls::default()
        },
        crate::controls::star_job::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS")
}

#[test]
fn test_sizequ_all_zero_residuals_give_zero_location() {
    // `k_max = j_max = 0` when no residual exceeds 0
    // (`star/private/solver_support.f90:199-203, 230-234`).
    let mut m = zams_1msun();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_burn = false;
        ctl_mut.do_mix = false;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let equ = vec![0.0; m.nz * nvar];
    let sq = crate::solver::norms::sizequ(&m, nvar, &equ).expect("sizequ");
    assert_eq!((sq.k_max, sq.j_max, sq.ierr), (0, 0, 0));
    assert_eq!(sq.equ_norm, 0.0);
}

#[test]
fn test_sizequ_bad_residual_with_burn_returns_ierr_1_even_with_stop_for_bad_nums(
) {
    // `do_burn .or. do_mix`: `ierr = 1` and return, no `mesa_error`
    // (`star/private/solver_support.f90:227-230`).
    let mut m = zams_1msun();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_burn = true;
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro + m.species;
    let mut equ = vec![1.0e-3; m.nz * nvar];
    equ[nvar + 1] = f64::NAN;
    let sq = crate::solver::norms::sizequ(&m, nvar, &equ).expect("no stop");
    assert_eq!(sq.ierr, 1);
}

#[test]
fn test_sizequ_bad_sum_without_burn_is_ierr_minus_1_or_a_stop() {
    // `ierr = -1`, and `mesa_error` with `stop_for_bad_nums`
    // (`star/private/solver_support.f90:250-262`).
    let mut m = zams_1msun();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_burn = false;
        ctl_mut.do_mix = false;
        ctl_mut.stop_for_bad_nums = false;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let mut equ = vec![1.0e-3; m.nz * nvar];
    equ[2 * nvar] = f64::INFINITY;
    let sq = crate::solver::norms::sizequ(&m, nvar, &equ).expect("ierr");
    assert_eq!(sq.ierr, -1);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    assert!(crate::solver::norms::sizequ(&m, nvar, &equ).is_err());
}

#[test]
fn test_size_b_ignores_bad_numbers_in_skipped_variables() {
    // `sizeB` skips `L` when `include_L_in_correction_limits` is false, so a
    // bad `L` correction is never checked (`star/private/solver_support.f90:342-350, 405-412`).
    let mut m = zams_1msun();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_burn = false;
        ctl_mut.do_mix = false;
        ctl_mut.include_l_in_correction_limits = false;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let mut b = vec![1.0e-4; m.nz * nvar];
    b[m.layout.i_lum] = f64::NAN;
    let mut tracker = crate::solver::norms::FlailingTracker::default();
    let sb =
        crate::solver::norms::size_b(&mut m, nvar, &b, &[], 1.0, &mut tracker)
            .expect("size_b");
    assert_eq!(sb.ierr, 0);
    assert!(sb.correction_norm.is_finite());
}

#[test]
fn test_size_b_max_correction_keeps_its_sign() {
    // `max_correction = B(j,k)*correction_weight(j,k)`
    // (`star/private/solver_support.f90:446-451`).
    let mut m = zams_1msun();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_burn = false;
        ctl_mut.do_mix = false;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let mut b = vec![1.0e-4; m.nz * nvar];
    let j = m.layout.i_lnd;
    b[3 * nvar + j] = -0.5;
    let mut tracker = crate::solver::norms::FlailingTracker::default();
    let sb =
        crate::solver::norms::size_b(&mut m, nvar, &b, &[], 1.0, &mut tracker)
            .expect("size_b");
    assert_eq!(sb.max_correction, -0.5);
    assert_eq!((sb.max_zone, sb.max_var), (4, j + 1));
}

#[test]
fn test_trace_solver_damping_line_uses_formats_4() {
    // `write(*,4)` with `(a55,3i12,99(1pd26.16))`
    // (`star/private/solver_support.f90:705-709`, `include/formats`).
    let mut m = zams_1msun();
    m.model_number = 12;
    m.aux.solver_iter = 3;
    let line =
        crate::solver::support::trace_solver_damping_line(&m, 1, 7, 0.25);
    assert_eq!(line.len(), 55 + 3 * 12 + 26);
    assert!(line[..55]
        .trim_start()
        .starts_with("solver damping to avoid negative mass fractions: "));
    assert_eq!(&line[55..91], "           7          12           3");
    assert_eq!(line[91..].trim_start(), "2.5000000000000000D-01");
}
