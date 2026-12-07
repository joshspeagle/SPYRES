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

    // `FMKAP001` `i16` quantization rejects out-of-range/non-finite `log_kap` as
    // a SPYRES storage-container limit (`#1241`), while `parse_f64_str` and
    // `parse_f64_tok_raw` accept IEEE `NaN`/`Inf` in grids/headers matching upstream.
    let err_nan_pack = pack_log_kap_i16(f64::NAN, p, "log_kap")
        .expect_err("i16 container cannot pack NaN");
    assert!(
        err_nan_pack.to_string().contains("#1241")
            && err_nan_pack.to_string().contains("container"),
        "got: {err_nan_pack}"
    );
    let err_inf_pack = pack_log_kap_i16(f64::INFINITY, p, "log_kap")
        .expect_err("i16 container cannot pack Inf");
    assert!(
        err_inf_pack.to_string().contains("#1241"),
        "got: {err_inf_pack}"
    );
    assert!(parse_f64_str("NaN", p, "logR")
        .expect("NaN logR header parses")
        .is_nan());
    assert_eq!(
        parse_f64_str("Inf", p, "logT").expect("Inf logT header parses"),
        f64::INFINITY
    );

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

    // `check_grid_uniform` accepts IEEE `NaN`/`Inf` axes matching `bicub_db.f:3086-3093`;
    // `locate_log` (`kap_eval_support.f90:51-52`, `#1266`) accepts `log_min_in = -Inf` /
    // `log_max_in = +Inf` and endpoint `NaN` when `maxsd`/`minsd` clamps to finite bounds,
    // while guarding `int(NaN)` index derivation (`#169`, `#1242`) and `is_bad(log0/log1)` (`:125`).
    let nan_axis = [-8.0_f64, f64::NAN, -6.0, -5.0];
    let (c_axis_nan, _, _) =
        fit_bicubic_not_a_knot(&nan_axis, &[-3.0, -2.0, -1.0, 0.0], &[1.0; 16])
            .expect("fit_bicubic accepts NaN axis matching splinck_db");
    assert!(c_axis_nan[0][1].is_nan());
    assert_eq!(
        crate::spline::locate_log(
            f64::NEG_INFINITY,
            f64::INFINITY,
            true,
            &[-8.0, -7.0, -6.0, -5.0],
            -6.5,
            true,
        )
        .expect("locate_log -Inf/+Inf ili=true (#1266)"),
        (1, -6.5, -7.0, -6.0)
    );
    assert_eq!(
        crate::spline::locate_log_r(
            f64::NEG_INFINITY,
            f64::INFINITY,
            false,
            &[-8.0, -7.0, -6.0, -5.0],
            -6.5,
            true,
        )
        .expect("locate_log_r -Inf/+Inf ili=false (#1266)"),
        (1, -6.5, -7.0, -6.0)
    );
    assert_eq!(
        crate::spline::locate_log_t(
            -8.0,
            -5.0,
            true,
            &[f64::NAN, -7.0, -6.0, -5.0],
            -6.5,
            true,
        )
        .expect("locate_log_t nan first endpoint clamped via maxsd"),
        (1, -6.5, -7.0, -6.0)
    );
    assert!(matches!(
        crate::spline::locate_log(
            f64::NAN,
            -5.0,
            true,
            &[-8.0, -7.0, -6.0, -5.0],
            -6.5,
            true
        ),
        Err(KapError::OutOfBounds(_))
    ));
    assert!(matches!(
        crate::spline::locate_log(
            -8.0,
            f64::NAN,
            true,
            &[-8.0, -7.0, -6.0, -5.0],
            -6.5,
            true
        ),
        Err(KapError::OutOfBounds(_))
    ));
    assert_eq!(
        crate::spline::locate_log(
            -8.0,
            -5.0,
            true,
            &[-8.0, -7.0, -6.0, f64::NAN],
            -6.5,
            true,
        )
        .expect("locate_log nan last endpoint clamped via minsd"),
        (1, -6.5, -7.0, -6.0)
    );
    assert!(matches!(
        crate::spline::locate_log(-8.0, -5.0, true, &nan_axis, -6.5, true,),
        Err(KapError::NumericalFailure(_))
    ));
    assert!(matches!(
        crate::spline::locate_log(
            -8.0,
            f64::NEG_INFINITY,
            false,
            &[-8.0, -7.0, -6.0, -5.0],
            -6.5,
            false
        ),
        Err(KapError::OutOfBounds(_))
    ));
    // `kap_eval_support.o:0x5e,0x7e`: `maxsd log_min_in, logs[0]` and
    // `minsd log_max_in, logs[n-1]` preserve the `src` signed-zero bit on `±0.0` ties.
    let (_, clipped_nzero, _, _) = crate::spline::locate_log(
        -0.0,
        1.0,
        false,
        &[0.0, 0.5, 1.0],
        -0.5,
        true,
    )
    .expect("locate_log -0.0 tie");
    assert_eq!(clipped_nzero.to_bits(), (-0.0_f64).to_bits());
    let (_, clipped_pzero, _, _) = crate::spline::locate_log(
        0.0,
        1.0,
        false,
        &[-0.0, 0.5, 1.0],
        -0.5,
        true,
    )
    .expect("locate_log +0.0 tie");
    assert_eq!(clipped_pzero.to_bits(), 0.0_f64.to_bits());
    let (_, clipped_max_pzero, _, _) = crate::spline::locate_log(
        -1.0,
        0.0,
        false,
        &[-1.0, -0.5, -0.0],
        0.5,
        true,
    )
    .expect("locate_log upper +0.0 tie");
    assert_eq!(clipped_max_pzero.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn test_potekhin_log_zs_loads_unvalidated_and_errors_only_without_bracket() {
    use crate::conduction::{eval_potekhin_with_table, parse_condtabl_str};
    use std::fmt::Write as _;

    let build_condtabl = |zs: &[f64; 15]| -> String {
        let mut s = String::from("synthetic condtabl.data\n");
        for &z in zs {
            let _ = write!(s, "{z}");
            for jt in 0..29 {
                let _ = write!(s, " {}", 3.0 + 0.25 * f64::from(jt));
            }
            s.push('\n');
            for ir in 0..71 {
                let _ = write!(s, "{}", -6.0 + 0.25 * f64::from(ir));
                for _jt in 0..29 {
                    s.push_str(" 1.0");
                }
                s.push('\n');
            }
        }
        s
    };

    // Interior `NaN` in `log_zs` loads without `#43` error (`condint.f90:87-94`)
    // and fails only when evaluation falls into the unbracketed `NaN` region (`:194-207`).
    let mut zs_nan = [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        f64::NAN,
        9.0,
        10.0,
        12.0,
        14.0,
        20.0,
        30.0,
        60.0,
    ];
    let tbl_nan = parse_condtabl_str(&build_condtabl(&zs_nan))
        .expect("condtabl with NaN Z loads matching condint.f90:87-94");
    assert!(eval_potekhin_with_table(&tbl_nan, 2.5, 0.0, 6.0).is_ok());
    assert!(matches!(
        eval_potekhin_with_table(&tbl_nan, 8.0, 0.0, 6.0),
        Err(KapError::NumericalFailure("zlog lookup failed"))
    ));

    // Inverted endpoints (`zs[0] > zs[14]`) must not panic on clamp and clamp cleanly at edge.
    zs_nan.reverse();
    zs_nan[7] = 8.0;
    let tbl_rev = parse_condtabl_str(&build_condtabl(&zs_nan))
        .expect("non-ascending Z loads without load error");
    assert!(eval_potekhin_with_table(&tbl_rev, 2.0, 0.0, 6.0).is_ok());

    // `condint.o:0x302,0x345-0x349` operand order (`f_max_mesa(f_min_mesa(inner, log_zs[14]), log_zs[0])`):
    // with `zs[14] = NaN`, `f_min_mesa(inner, NaN)` returns `NaN`, then `f_max_mesa(NaN, log_zs[0])`
    // returns `log_zs[0]` and succeeds cleanly (reversed `dst`/`src` order would return `Err`).
    let mut zs_hi_nan = [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        12.0,
        14.0,
        20.0,
        30.0,
        f64::NAN,
    ];
    let tbl_hi_nan = parse_condtabl_str(&build_condtabl(&zs_hi_nan))
        .expect("condtabl with NaN zs[14] loads");
    let out_hi_nan = eval_potekhin_with_table(&tbl_hi_nan, 3.0, 0.0, 6.0)
        .expect("NaN log_zs[14] still clamps to log_zs[0] per condint.o:0x349");
    let out_lo_edge = eval_potekhin_with_table(&tbl_hi_nan, 1.0, 0.0, 6.0)
        .expect("slice 0 edge");
    assert_eq!(out_hi_nan.0.to_bits(), out_lo_edge.0.to_bits());
    // Whereas `zs[0] = NaN` makes `f_max_mesa(inner, NaN) = NaN`, failing lookup.
    zs_hi_nan[14] = 60.0;
    zs_hi_nan[0] = f64::NAN;
    let tbl_lo_nan = parse_condtabl_str(&build_condtabl(&zs_hi_nan))
        .expect("condtabl with NaN zs[0] loads");
    assert!(matches!(
        eval_potekhin_with_table(&tbl_lo_nan, 3.0, 0.0, 6.0),
        Err(KapError::NumericalFailure("zlog lookup failed"))
    ));

    // Real `potekhin_table()`: `zbar = NaN, -Inf, -0.0, +0.0` clamp via `maxsd .LC6(1e-30)`
    // (`condint.o:0x302`) to `1.0e-30`, while `+Inf` clamps to `log_zs[14]` matching `1.0e300`.
    let ref_min =
        crate::conduction::do_electron_conduction_potekhin(1.0e-30, 0.0, 6.0)
            .expect("potekhin 1e-30");
    for z_lo in [f64::NAN, f64::NEG_INFINITY, -0.0, 0.0] {
        let got =
            crate::conduction::do_electron_conduction_potekhin(z_lo, 0.0, 6.0)
                .unwrap_or_else(|e| panic!("zbar={z_lo} failed: {e}"));
        assert_eq!(got.0.to_bits(), ref_min.0.to_bits(), "kap zbar={z_lo}");
        assert_eq!(got.1.to_bits(), ref_min.1.to_bits(), "dlnd zbar={z_lo}");
        assert_eq!(got.2.to_bits(), ref_min.2.to_bits(), "dlnt zbar={z_lo}");
    }
    let ref_max =
        crate::conduction::do_electron_conduction_potekhin(1.0e300, 0.0, 6.0)
            .expect("potekhin 1e300");
    let got_pinf = crate::conduction::do_electron_conduction_potekhin(
        f64::INFINITY,
        0.0,
        6.0,
    )
    .expect("potekhin +Inf");
    assert_eq!(got_pinf.0.to_bits(), ref_max.0.to_bits());
    assert_eq!(got_pinf.1.to_bits(), ref_max.1.to_bits());
    assert_eq!(got_pinf.2.to_bits(), ref_max.2.to_bits());
}
