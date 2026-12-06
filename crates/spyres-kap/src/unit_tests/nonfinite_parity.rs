use std::path::Path;

use crate::loader::fit_kap_spline;
use crate::loader_ascii::{pack_log_kap_i16, parse_f64_str, parse_f64_tok_raw};
use crate::loader_parse::parse_kap_tables;
use crate::spline::{fit_bicubic_not_a_knot, fit_bicubic_zero_first_deriv};
use crate::types::KapError;
use spyres_utils::is_bad;

#[test]
fn test_fit_kap_spline_post_fit_zeroing_vs_non_check_tables() {
    let log_rs = [-8.0_f64, -7.0, -6.0, -5.0];
    let log_ts = [3.5_f64, 4.0, 4.5, 5.0];
    let mut vals = vec![-1.0_f64; 16];
    // Inject IEEE NaN at (j_t = 1, i_r = 2), stored row-major `j_t * nx + i_r`.
    vals[6] = f64::NAN;

    // Fixed / Type 2 CO path: run `mkspline_1d` on raw IEEE values FIRST, then
    // zero `is_bad` across all 4 slots (`Check_Interpolation_Data`,
    // `load_kap.f90:650-671`, `load_co_kap.f90:782-803`).
    let (coeffs_checked, _, _) =
        fit_kap_spline(&log_rs, &log_ts, &vals, "test fixed", true)
            .expect("checked kap spline succeeds");
    assert!(coeffs_checked.iter().flatten().all(|c| !is_bad(*c)));
    // Vertex `(i_r = 2, j_t = 1)` -> flat idx `2 * 4 + 1 = 9`: all 4 slots `0.0`.
    assert_eq!(coeffs_checked[2 * 4 + 1], [0.0; 4]);
    // Because tridiagonal `mkspline_1d` propagated `NaN` BEFORE zeroing, the
    // mixed derivative `f_xxyy` at `(0, 0)` became `NaN` -> `0.0` (rather than
    // a finite nonzero neighbor derivative from pre-zeroing).
    assert_eq!(coeffs_checked[0][3], 0.0);
    // Also verify finite spline overflow (`1e305`) zeroes post-fit.
    let mut ovf = vec![0.0_f64; 16];
    ovf[0] = 1.0e305;
    ovf[1] = -1.0e305;
    let (coeffs_ovf, _, _) =
        fit_kap_spline(&log_rs, &log_ts, &ovf, "test ovf", true)
            .expect("overflowed fixed kap spline succeeds");
    assert!(coeffs_ovf.iter().flatten().all(|c| !is_bad(*c)));

    // AESOPUS / kapCN / Potekhin paths have NO `Check_Interpolation_Data`:
    // non-finite values propagate cleanly into spline coefficients unzeroed.
    let (coeffs_unchecked, _, _) =
        fit_kap_spline(&log_rs, &log_ts, &vals, "test aesopus/kapcn", false)
            .expect("unchecked kap spline succeeds");
    assert!(coeffs_unchecked[2 * 4 + 1][0].is_nan());
    assert!(coeffs_unchecked[0][3].is_nan());

    let (coeffs_nak, _, _) =
        fit_bicubic_not_a_knot(&log_rs, &log_ts, &vals).expect("not-a-knot");
    assert!(coeffs_nak[2 * 4 + 1][0].is_nan());

    let (coeffs_pot, _, _) =
        fit_bicubic_zero_first_deriv(&log_rs, &log_ts, &vals)
            .expect("zero-first-deriv");
    assert!(coeffs_pot[6][0].is_nan());
}

#[test]
fn test_kap_ascii_and_aesopus_f32_non_finite_rules() {
    let p = Path::new("synthetic_kap.data");
    for tok in ["NaN", "Inf", "-Inf", "Infinity", "1.0D-3"] {
        let mut it = std::iter::once(tok);
        let parsed = parse_f64_tok_raw(&mut it, p, "log_kap")
            .unwrap_or_else(|e| panic!("tok '{tok}' must parse: {e}"));
        if tok == "1.0D-3" {
            assert!((parsed - 1.0e-3).abs() < 1.0e-18);
        } else {
            assert!(is_bad(parsed), "tok '{tok}' must parse as non-finite");
        }
    }

    // `FMKAP001` `i16` quantization and grid/header parsers retain #43 errors.
    assert!(matches!(
        pack_log_kap_i16(f64::NAN, p, "log_kap"),
        Err(KapError::TableIo(_))
    ));
    assert!(matches!(
        pack_log_kap_i16(f64::INFINITY, p, "log_kap"),
        Err(KapError::TableIo(_))
    ));
    assert!(matches!(
        parse_f64_str("NaN", p, "logR"),
        Err(KapError::TableIo(_))
    ));

    // `parse_kap_tables` accepts non-finite IEEE `f32` in AESOPUS slice (`f32_vec`).
    let mut buf = Vec::new();
    buf.extend_from_slice(b"FMKAP001");
    buf.extend_from_slice(&0_u32.to_le_bytes()); // num_fixed
    buf.extend_from_slice(&0_u32.to_le_bytes()); // num_co
    for v in [0.0134_f64, 0.0, 0.0, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // AESOPUS grids: 2 logRs, 2 logTs, 1 Z
    buf.extend_from_slice(&2_u32.to_le_bytes());
    buf.extend_from_slice(&2_u32.to_le_bytes());
    buf.extend_from_slice(&1_u32.to_le_bytes());
    for v in [-8.0_f64, -7.0, 3.2, 3.3, 0.0134] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // One AESOPUS z set: 1 x, 1 fco, 1 fc, 1 fn, z_present = 1, 1 slice present
    for n in [1_u32, 1, 1, 1] {
        buf.extend_from_slice(&n.to_le_bytes());
    }
    for v in [0.7_f64, 0.0, 0.0, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.push(1_u8); // z_present
    buf.push(1_u8); // sp
    for v in [0.1_f32, f32::NAN, f32::INFINITY, -0.2_f32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // kapCN grid (0, 0, 0)
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());

    let parsed = parse_kap_tables(&buf)
        .expect("FMKAP001 AESOPUS f32 slice allows IEEE NaN/Inf");
    let slice_vals = parsed.aesopus.ts[0].slices[0]
        .raw_f32
        .as_ref()
        .expect("aesopus f32 slice");
    assert!(slice_vals[1].is_nan());
    assert_eq!(slice_vals[2], f32::INFINITY);
}
