// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `solver/progress.rs` (`#[cfg(test)] #[path]`).
//!
//! The expected strings were written by the MESA SDK `x86_64-linux-26.6.1`
//! `gfortran` 15.2.0 with MESA's `-fno-sign-zero -finit-real=snan`
//! (`utils/makefile_header:132`), from a probe that executes the same
//! `write` statements as `star/private/star_solver.f90`.

use super::*;
use crate::solver::norms::fortran_infnan;

#[test]
fn test_format_111_matches_gfortran_write_msg_line() {
    let line = format_111(&Fmt111 {
        model_number: 12,
        iter: 3,
        coeff: 0.5,
        residual_norm: 1.2345e-7,
        max_resid_str: " max resid lnd",
        max_resid_k: 17,
        max_residual: -0.5,
        resid_mix: "01x?2",
        correction_norm: 0.0,
        max_corr_str: " max resid lnd",
        max_corr_k: 0,
        max_correction: -0.0,
        corr_mix: "01x?2",
        msg: "okay!",
    });
    assert_eq!(
        line,
        "    12  3  coeff 0.5000 avg resid  0.123E-06       max resid lnd    \
         17 -0.50000E+00 mix type 01x?2 avg corr  0.000E+00     max resid \
         lnd     0  0.00000E+00 mix type 01x?2  okay!"
    );
}

#[test]
fn test_list_directed_lines_match_gfortran() {
    assert_eq!(
        list_text_nonfinite("adjust_correction: eval_f(nvar,nz,equ)", f64::NAN),
        " adjust_correction: eval_f(nvar,nz,equ)                       NaN"
    );
    assert_eq!(
        list_text_nonfinite(
            "adjust_correction: eval_f(nvar,nz,equ)",
            f64::INFINITY
        ),
        " adjust_correction: eval_f(nvar,nz,equ)                  Infinity"
    );
    assert_eq!(
        list_text_int("solver failure: sizequ returned ierr", -1),
        " solver failure: sizequ returned ierr          -1"
    );
    assert_eq!(
        list_text_int("first model is slow to converge: num tries", 70),
        " first model is slow to converge: num tries          70"
    );
}

#[test]
fn test_nonfinite_edit_widths_match_gfortran() {
    // `fw.1` for w = 2..10: +Inf, -Inf, NaN.
    let expected = [
        ("**", "**", "**"),
        ("Inf", "***", "NaN"),
        (" Inf", "-Inf", " NaN"),
        ("  Inf", " -Inf", "  NaN"),
        ("   Inf", "  -Inf", "   NaN"),
        ("    Inf", "   -Inf", "    NaN"),
        ("Infinity", "    -Inf", "     NaN"),
        (" Infinity", "-Infinity", "      NaN"),
        ("  Infinity", " -Infinity", "       NaN"),
    ];
    for (w, (p, n, q)) in (2..=10).zip(expected) {
        assert_eq!(fortran_infnan(f64::INFINITY, w).as_deref(), Some(p));
        assert_eq!(fortran_infnan(f64::NEG_INFINITY, w).as_deref(), Some(n));
        assert_eq!(fortran_infnan(f64::NAN, w).as_deref(), Some(q));
    }
    assert_eq!(fortran_e(-0.0, 10, 3), " 0.000E+00");
    assert_eq!(fortran_e(1.5e123, 13, 5), "  0.15000+124");
    assert_eq!(fortran_f(f64::INFINITY, 7, 4), "    Inf");
}

#[test]
fn test_give_up_lines_use_format_2() {
    let lines = give_up_lines(
        7, false, false, 2.0, 1.0, 0.5, 1.0, 3.0, 1.0, 0.1, 1.0, 0.5,
    );
    assert_eq!(lines.len(), 2);
    assert_eq!(
        lines[0],
        fmt2("residual_norm > tol_residual_norm", 7, &[2.0, 1.0])
    );
    assert_eq!(
        lines[1],
        fmt2(
            "correction_norm > tol_correction_norm*coeff",
            7,
            &[3.0, 0.5, 0.5]
        )
    );
    assert_eq!(lines[0].len(), 55 + 12 + 2 * 26);
}

#[test]
fn test_mix_type_str_formats_window_and_rejects_negative() {
    use spyres_const::MixingType;

    use crate::controls::{StarControls, StarJobControls};

    let mut model = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.mixing_type = vec![
        MixingType::NoMixing,
        MixingType::ConvectiveMixing,
        MixingType::PhaseSeparationMixing,
    ];
    assert_eq!(mix_type_str(&model, 1).expect("k=1 window"), "xx01?");
    assert_eq!(mix_type_str(&model, 3).expect("k=3 window"), "01?xx");

    model.mixing_type[1] = MixingType::Crystallized;
    let err = mix_type_str(&model, 2).expect_err("negative mixing type");
    assert!(
        matches!(err, StarError::InvalidInput(ref msg) if msg.contains("#169"))
    );
}
