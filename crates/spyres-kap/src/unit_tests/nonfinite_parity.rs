use std::path::Path;

use crate::loader::{fit_kap_spline, RawKapGrid};
use crate::loader_ascii::{
    build_full_kap_tables_bytes, encode_raw_kap_grid, kap_source_relpaths,
    load_or_build_kap_tables_in, parse_f64_str, parse_f64_tok_raw,
    try_pack_log_kap_i16,
};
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

    // `try_pack_log_kap_i16` selects `i16` only when bit-exact (so `+0.0` packs
    // while `-0.0` keeps its sign bit in `RawF64`); `encode_raw_kap_grid`
    // promotes non-finite, `-0.0`, out-of-range, and >3-decimal grids (`#1241`).
    assert_eq!(try_pack_log_kap_i16(-1.234), Some(-1234));
    assert_eq!(try_pack_log_kap_i16(0.0), Some(0));
    assert_eq!(try_pack_log_kap_i16(-0.0), None);
    assert_eq!(try_pack_log_kap_i16(f64::NAN), None);
    assert_eq!(try_pack_log_kap_i16(f64::INFINITY), None);
    assert_eq!(try_pack_log_kap_i16(f64::NEG_INFINITY), None);
    assert_eq!(try_pack_log_kap_i16(40.0), None);
    assert_eq!(try_pack_log_kap_i16(-40.0), None);
    assert_eq!(try_pack_log_kap_i16(-1.23456), None);
    assert!(matches!(
        encode_raw_kap_grid(vec![-1.234, 0.500, 0.0]),
        RawKapGrid::ScaledI16(_)
    ));
    assert!(matches!(
        encode_raw_kap_grid(vec![-1.234, -0.0]),
        RawKapGrid::RawF64(_)
    ));
    assert!(matches!(
        encode_raw_kap_grid(vec![-1.234, f64::NAN]),
        RawKapGrid::RawF64(_)
    ));
    assert!(matches!(
        encode_raw_kap_grid(vec![-1.234, 45.0]),
        RawKapGrid::RawF64(_)
    ));
    assert!(matches!(
        encode_raw_kap_grid(vec![-1.234, -1.23456]),
        RawKapGrid::RawF64(_)
    ));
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

fn build_synthetic_v1_kap_dir(
    root: &Path,
) -> (std::path::PathBuf, std::path::PathBuf, String) {
    use std::fmt::Write as _;
    use std::fs;

    let _ = fs::remove_dir_all(root);
    let kap_dir = root.join("kap_data");
    fs::create_dir_all(&kap_dir).expect("mkdir kap_data");

    let fcn = "\
Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3
0.04000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.02000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.01000      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00800      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00600      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00500      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00400      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00300      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00200      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00100      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00030      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00010      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00003      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
0.00001      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0      1.0
";
    fs::write(kap_dir.join("kR_Z_fCN.data"), fcn).expect("write fCN");

    let base_fixed = "\
form version X Z num_logRs logR_min logR_max num_logTs logT_min logT_max

1 38 0.70 0.02 4 -8.0 -5.0 4 3.5 5.0

logT logR =
 -8.0 -7.0 -6.0 -5.0
3.50 -1.200 -0.900 -0.600 -0.300
4.00 -1.100 -0.800 -0.500 -0.200
4.50 -1.000 -0.700 -0.400 -0.100
5.00 -0.900 -0.600 -0.300  0.000
";
    let base_co = "\
header1
header2
1 38 1 0.70 0.02 0.17 0.05 0.48 0.10 4 -8.0 -5.0 4 3.75 5.25
num_dXC_gt_dXO
0
table_summary
1 1 0.00 0.00

logT  logR =
  -8.0 -7.0 -6.0 -5.0
3.75 -0.500 -0.400 -0.300 -0.200
4.25 -0.400 -0.300 -0.200 -0.100
4.75 -0.300 -0.200 -0.100  0.000
5.25 -0.200 -0.100  0.000  0.100
";
    let mut base_cn_block = String::from("log T -7.000 -6.000 -5.000 -4.000\n");
    for j in 0..18_u32 {
        let lt = 3.20 + 0.05 * f64::from(j);
        let _ = writeln!(base_cn_block, "{lt:5.3} -2.100 -1.900 -1.700 -1.500");
    }
    base_cn_block.push('\n');
    let base_cn = base_cn_block.repeat(63);

    for rel in kap_source_relpaths(&kap_dir).expect("relpaths") {
        if rel == "kR_Z_fCN.data" {
            continue;
        }
        let body = if rel.starts_with("kR_Z") {
            base_cn.as_str()
        } else if rel.contains("_co_") {
            base_co
        } else {
            base_fixed
        };
        fs::write(kap_dir.join(rel), body).expect("write kap data");
    }

    let mut aes = Vec::new();
    for v in [0.0134_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    for n in [4_u32, 4, 1] {
        aes.extend_from_slice(&n.to_le_bytes());
    }
    for v in [-8.0_f64, -7.0, -6.0, -5.0, 3.2, 3.3, 3.4, 3.5, 0.02] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    for n in [1_u32, 1, 1, 1] {
        aes.extend_from_slice(&n.to_le_bytes());
    }
    for v in [0.7_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    aes.push(1_u8);
    aes.push(1_u8);
    for _ in 0..16 {
        aes.extend_from_slice(&(-2.0_f32).to_le_bytes());
    }
    let aes_path = kap_dir.join("aesopus_section.bin");
    fs::write(&aes_path, aes).expect("write aes");
    (kap_dir, aes_path, base_cn_block)
}

#[test]
fn test_fmkap002_lossless_and_fmkap001_compat_round_trip() {
    use std::fmt::Write as _;
    use std::fs;

    let root = std::env::temp_dir()
        .join(format!("spyres_kap_fmkap002_{}", std::process::id()));
    let (kap_dir, aes_path, base_cn_block) = build_synthetic_v1_kap_dir(&root);

    // 1. All i16-exact inputs emit compact FMKAP001 preserving existing format.
    let bytes_v1 =
        build_full_kap_tables_bytes(&kap_dir, &aes_path).expect("build v1");
    assert_eq!(&bytes_v1[..8], b"FMKAP001");
    let tbl_v1 = parse_kap_tables(&bytes_v1).expect("parse v1");
    let gs98_v1 = &tbl_v1
        .fixed_sets
        .iter()
        .find(|s| s.prefix == "gs98")
        .unwrap()
        .z_tables[7]
        .x_tables[4];
    assert!(gs98_v1.raw_grid.as_ref().and_then(|g| g.as_i16()).is_some());

    // 2. Inject non-finite, out-of-i16-range, and >3-decimal values across fixed, CO, kapCN.
    let v2_fixed = "\
form version X Z num_logRs logR_min logR_max num_logTs logT_min logT_max

1 38 0.70 0.02 4 -8.0 -5.0 4 3.5 5.0

logT logR =
 -8.0 -7.0 -6.0 -5.0
3.50 -1.200 NaN -Inf -0.300
4.00 -1.100 1.0D305 -1.23456 -0.200
4.50 -1.000 -0.700 -0.400 -0.100
5.00 -0.900 -0.600 -0.300  0.000
";
    fs::write(kap_dir.join("gs98_z0.02_x0.7.data"), v2_fixed)
        .expect("write v2 fixed");

    let v2_co = "\
header1
header2
1 38 1 0.70 0.02 0.17 0.05 0.48 0.10 4 -8.0 -5.0 4 3.75 5.25
num_dXC_gt_dXO
0
table_summary
1 1 0.00 0.00

logT  logR =
  -8.0 -7.0 -6.0 -5.0
3.75 -0.500 NaN +Inf -0.200
4.25 -0.400 123.4567 -0.200 -0.100
4.75 -0.300 -0.200 -0.100  0.000
5.25 -0.200 -0.100  0.000  0.100
";
    fs::write(kap_dir.join("gn93_co_z0.02_x0.7.data"), v2_co)
        .expect("write v2 CO");

    let mut v2_cn = String::from(
        "log T -7.000 -6.000 -5.000 -4.000\n\
         3.200    NaN    Inf 50.000 -1.500\n",
    );
    for j in 1..18_u32 {
        let lt = 3.20 + 0.05 * f64::from(j);
        let _ = writeln!(v2_cn, "{lt:5.3} -2.100 -1.900 -1.700 -1.500");
    }
    v2_cn.push('\n');
    v2_cn.push_str(&base_cn_block.repeat(62));
    fs::write(kap_dir.join("kR_Z1E-5.data"), v2_cn).expect("write v2 kapCN");

    let bytes_v2 =
        build_full_kap_tables_bytes(&kap_dir, &aes_path).expect("build v2");
    assert_eq!(&bytes_v2[..8], b"FMKAP002");

    let empty_bundle = root.join("empty_bundle");
    fs::create_dir_all(&empty_bundle).expect("mkdir empty");
    let cache_dir = root.join("cache").join("v2");
    let tbl_cached_1 = load_or_build_kap_tables_in(
        &empty_bundle,
        Some(&kap_dir),
        Some(&cache_dir),
    )
    .expect("populate FMKAP002 FMCENV01 cache");
    let tbl_cached_2 = load_or_build_kap_tables_in(
        &empty_bundle,
        Some(&kap_dir),
        Some(&cache_dir),
    )
    .expect("reload FMKAP002 from FMCENV01 cache");

    for tbl in [&tbl_cached_1, &tbl_cached_2] {
        // Fixed (z=0.02 idx=7, x=0.7 idx=5) stored as RawF64; sibling slice stays ScaledI16
        let gs98_set =
            tbl.fixed_sets.iter().find(|s| s.prefix == "gs98").unwrap();
        let fx = &gs98_set.z_tables[7].x_tables[5];
        assert!((fx.x - 0.7).abs() < 1e-12 && (fx.z - 0.02).abs() < 1e-12);
        let fx_f64 = fx
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_f64())
            .expect("fixed v2 RawF64");
        assert!(fx_f64[1].is_nan());
        assert_eq!(fx_f64[2], f64::NEG_INFINITY);
        assert_eq!(fx_f64[5], 1.0e305);
        assert_eq!(fx_f64[6], -1.23456);
        let (sp_fx, _, _) =
            fx.spline_data().expect("fixed Check_Interpolation_Data");
        assert!(sp_fx.iter().flatten().all(|c| !is_bad(*c)));
        let (exp_fx, _, _) =
            fit_kap_spline(&fx.log_rs, &fx.log_ts, fx_f64, "exp fx", true)
                .unwrap();
        for (a, b) in sp_fx.iter().flatten().zip(exp_fx.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(gs98_set.z_tables[7].x_tables[0]
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_i16())
            .is_some());

        // CO (gn93_co z=0.02 idx=4, x=0.7 idx=4)
        let co_set =
            tbl.co_sets.iter().find(|s| s.prefix == "gn93_co").unwrap();
        let co_x = &co_set.z_tables[4].x_tables[4];
        assert!((co_x.x - 0.7).abs() < 1e-12 && (co_x.z - 0.02).abs() < 1e-12);
        let co_f64 = co_x.co_tables[0]
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_f64())
            .expect("CO v2 RawF64");
        assert!(co_f64[1].is_nan());
        assert_eq!(co_f64[2], f64::INFINITY);
        assert_eq!(co_f64[5], 123.4567);
        let (sp_co, _, _) = co_x.co_tables[0]
            .spline_data(&co_x.log_rs, &co_x.log_ts)
            .expect("CO Check_Interpolation_Data");
        assert!(sp_co.iter().flatten().all(|c| !is_bad(*c)));

        // kapCN Z=1e-5 (idx 0 after reverse): subgrid 0 RawF64 unzeroed; subgrid 1 ScaledI16
        let cn0 = &tbl.kap_cn.z_sets[0];
        assert!((cn0.z - 1.0e-5).abs() < 1e-12);
        let cn0_f64 =
            cn0.raw_grids[0].as_f64().expect("kapCN subgrid 0 RawF64");
        assert!(cn0_f64[0].is_nan());
        assert_eq!(cn0_f64[1], f64::INFINITY);
        assert_eq!(cn0_f64[2], 50.0);
        let (sp_cn, _, _) = cn0
            .spline_data(0, &tbl.kap_cn.log_rs, &tbl.kap_cn.log_ts)
            .expect("kapCN unzeroed spline");
        let (exp_cn, _, _) = fit_kap_spline(
            &tbl.kap_cn.log_rs,
            &tbl.kap_cn.log_ts,
            cn0_f64,
            "exp cn",
            false,
        )
        .unwrap();
        for (a, b) in sp_cn.iter().flatten().zip(exp_cn.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(sp_cn[0][0].is_nan(), "kapCN does not zero NaN post-fit");
        assert!(cn0.raw_grids[1].as_i16().is_some());
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_negative_zero_roundtrips_bit_identically_across_fixed_co_and_kapcn() {
    use std::fmt::Write as _;
    use std::fs;

    let root = std::env::temp_dir()
        .join(format!("spyres_kap_neg_zero_{}", std::process::id()));
    let (kap_dir, aes_path, base_cn_block) = build_synthetic_v1_kap_dir(&root);

    let neg0_fixed = "\
form version X Z num_logRs logR_min logR_max num_logTs logT_min logT_max

1 38 0.70 0.02 4 -8.0 -5.0 4 3.5 5.0

logT logR =
 -8.0 -7.0 -6.0 -5.0
3.50 -1.200 -0.000 -0.600 -0.300
4.00 -1.100 -0.800 -0.500 -0.200
4.50 -1.000 -0.700 -0.400 -0.100
5.00 -0.900 -0.600 -0.300  0.000
";
    fs::write(kap_dir.join("gs98_z0.02_x0.7.data"), neg0_fixed)
        .expect("write neg0 fixed");

    let neg0_co = "\
header1
header2
1 38 1 0.70 0.02 0.17 0.05 0.48 0.10 4 -8.0 -5.0 4 3.75 5.25
num_dXC_gt_dXO
0
table_summary
1 1 0.00 0.00

logT  logR =
  -8.0 -7.0 -6.0 -5.0
3.75 -0.500 -0.000 -0.300 -0.200
4.25 -0.400 -0.300 -0.200 -0.100
4.75 -0.300 -0.200 -0.100  0.000
5.25 -0.200 -0.100  0.000  0.100
";
    fs::write(kap_dir.join("gn93_co_z0.02_x0.7.data"), neg0_co)
        .expect("write neg0 CO");

    let mut neg0_cn = String::from(
        "log T -7.000 -6.000 -5.000 -4.000\n\
         3.200 -0.000 -1.900 -1.700 -1.500\n",
    );
    for j in 1..18_u32 {
        let lt = 3.20 + 0.05 * f64::from(j);
        let _ = writeln!(neg0_cn, "{lt:5.3} -2.100 -1.900 -1.700 -1.500");
    }
    neg0_cn.push('\n');
    neg0_cn.push_str(&base_cn_block.repeat(62));
    fs::write(kap_dir.join("kR_Z1E-5.data"), neg0_cn)
        .expect("write neg0 kapCN");

    let bytes =
        build_full_kap_tables_bytes(&kap_dir, &aes_path).expect("build neg0");
    assert_eq!(&bytes[..8], b"FMKAP002");
    let tbl_direct = parse_kap_tables(&bytes).expect("parse direct neg0");

    let empty_bundle = root.join("empty_bundle");
    fs::create_dir_all(&empty_bundle).expect("mkdir empty");
    let cache_dir = root.join("cache").join("v2");
    let tbl_pop = load_or_build_kap_tables_in(
        &empty_bundle,
        Some(&kap_dir),
        Some(&cache_dir),
    )
    .expect("populate neg0 cache");
    let tbl_rel = load_or_build_kap_tables_in(
        &empty_bundle,
        Some(&kap_dir),
        Some(&cache_dir),
    )
    .expect("reload neg0 cache");

    let neg0_bits = (-0.0_f64).to_bits();
    let pos0_bits = 0.0_f64.to_bits();
    for tbl in [&tbl_direct, &tbl_pop, &tbl_rel] {
        let gs98 = tbl.fixed_sets.iter().find(|s| s.prefix == "gs98").unwrap();
        let fx = &gs98.z_tables[7].x_tables[5];
        let fx_f64 = fx
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_f64())
            .expect("fixed -0.0 promoted to RawF64");
        assert_eq!(fx_f64[1].to_bits(), neg0_bits);
        assert_eq!(fx_f64[15].to_bits(), pos0_bits);
        assert!(gs98.z_tables[7].x_tables[0]
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_i16())
            .is_some());

        let co = tbl.co_sets.iter().find(|s| s.prefix == "gn93_co").unwrap();
        let co_f64 = co.z_tables[4].x_tables[4].co_tables[0]
            .raw_grid
            .as_ref()
            .and_then(|g| g.as_f64())
            .expect("CO -0.0 promoted to RawF64");
        assert_eq!(co_f64[1].to_bits(), neg0_bits);
        assert_eq!(co_f64[11].to_bits(), pos0_bits);

        let cn0 = &tbl.kap_cn.z_sets[0];
        let cn0_f64 = cn0.raw_grids[0]
            .as_f64()
            .expect("kapCN -0.0 promoted to RawF64");
        assert_eq!(cn0_f64[0].to_bits(), neg0_bits);
        assert!(cn0.raw_grids[1].as_i16().is_some());
    }

    let _ = fs::remove_dir_all(&root);
}
