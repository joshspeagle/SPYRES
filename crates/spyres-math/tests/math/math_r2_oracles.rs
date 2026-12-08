// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`0`-ULP) MESA `26.4.1` oracle suite for `spyres-math` (`#1555`,
//! `#1541`), verified against
//! `benchmarks/fortran_mesa/math_r2_oracles/mesa_26_4_1_math_r2_oracles.tsv`.

use spyres_math::{
    double_to_str, exp10, math_init, pow, pow2, pow3, pow4, pow5, pow6, pow7,
    pow8, powi, powm1, pre_z, safe_log, safe_log10, safe_sqrt, str_to_double,
    str_to_vector, Quad, MAX_PRECOMP_INTS,
};

const ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/math_r2_oracles/\
     mesa_26_4_1_math_r2_oracles.tsv"
);

fn parse_hex64(s: &str) -> u64 {
    u64::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("bad hex64 `{s}`: {e}"))
}

fn parse_hex128(s: &str) -> u128 {
    u128::from_str_radix(s, 16)
        .unwrap_or_else(|e| panic!("bad hex128 `{s}`: {e}"))
}

fn strip_pipe(s: &str) -> &str {
    s.strip_prefix('|')
        .and_then(|t| t.strip_suffix('|'))
        .unwrap_or_else(|| panic!("expected |...| token, got `{s}`"))
}

fn data_rows() -> Vec<Vec<&'static str>> {
    ORACLE_TSV
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| line.split('\t').collect())
        .collect()
}

/// Documented NaN rule (`#165` Item 14):
/// - Identical 64-bit IEEE-754 patterns always pass.
/// - Otherwise, non-NaN expected outputs fail, and expected NaN outputs require
///   an IEEE-754 quiet NaN (`actual.is_nan()` with quiet bit `0x0008_...` set).
#[inline]
fn bits_match_with_nan_rule(actual_bits: u64, expected_bits: u64) -> bool {
    if actual_bits == expected_bits {
        return true;
    }
    let expected_val = f64::from_bits(expected_bits);
    if expected_val.is_nan() {
        let actual_val = f64::from_bits(actual_bits);
        actual_val.is_nan() && (actual_bits & 0x0008_0000_0000_0000) != 0
    } else {
        false
    }
}

fn check_crmath_and_pown(rows: &[Vec<&str>]) -> usize {
    math_init();
    let mut consumed = 0_usize;
    for (idx, cols) in rows.iter().enumerate() {
        let row_no = idx + 1;
        match cols[0] {
            "SAFE_SQRT" | "SAFE_LOG" | "SAFE_LOG10" | "EXP10" | "POWM1"
            | "POW2" | "POW3" | "POW4" | "POW5" | "POW6" | "POW7" | "POW8" => {
                assert_eq!(cols.len(), 3, "row {row_no} width");
                let x = f64::from_bits(parse_hex64(cols[1]));
                let want = parse_hex64(cols[2]);
                let got = match cols[0] {
                    "SAFE_SQRT" => safe_sqrt(x),
                    "SAFE_LOG" => safe_log(x),
                    "SAFE_LOG10" => safe_log10(x),
                    "EXP10" => exp10(x),
                    "POWM1" => powm1(x),
                    "POW2" => pow2(x),
                    "POW3" => pow3(x),
                    "POW4" => pow4(x),
                    "POW5" => pow5(x),
                    "POW6" => pow6(x),
                    "POW7" => pow7(x),
                    "POW8" => pow8(x),
                    _ => unreachable!(),
                };
                assert!(
                    bits_match_with_nan_rule(got.to_bits(), want),
                    "row {row_no} ({} x={}): got {:#018x}, want {:#018x}",
                    cols[0],
                    cols[1],
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            "POW_R" => {
                assert_eq!(cols.len(), 4, "row {row_no} POW_R width");
                let x = f64::from_bits(parse_hex64(cols[1]));
                let y = f64::from_bits(parse_hex64(cols[2]));
                let want = parse_hex64(cols[3]);
                let got = pow(x, y);
                assert!(
                    bits_match_with_nan_rule(got.to_bits(), want),
                    "row {row_no} POW_R ({}, {}): got {:#018x}, want {:#018x}",
                    cols[1],
                    cols[2],
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            "POW_I" => {
                assert_eq!(cols.len(), 4, "row {row_no} POW_I width");
                let x = f64::from_bits(parse_hex64(cols[1]));
                let iy: i32 = cols[2]
                    .parse()
                    .unwrap_or_else(|e| panic!("row {row_no} iy: {e}"));
                let want = parse_hex64(cols[3]);
                let got = powi(x, iy);
                assert!(
                    bits_match_with_nan_rule(got.to_bits(), want),
                    "row {row_no} POW_I ({}, {}): got {:#018x}, want {:#018x}",
                    cols[1],
                    iy,
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            _ => {}
        }
    }
    assert!(consumed > 0, "no CRMATH/math_pown oracle rows checked");
    consumed
}

fn check_pre_z_table(rows: &[Vec<&str>]) -> usize {
    math_init();
    let mut consumed = 0_usize;
    let mut z_seen = 0_usize;
    for (idx, cols) in rows.iter().enumerate() {
        if cols[0] != "PRE_Z" {
            continue;
        }
        let row_no = idx + 1;
        assert_eq!(cols.len(), 35, "row {row_no} PRE_Z width");
        let z: usize = cols[1]
            .parse()
            .unwrap_or_else(|e| panic!("row {row_no} z: {e}"));
        let p = pre_z(z);
        let got: [f64; 33] = [
            p.z2, p.z3, p.z4, p.z5, p.z6, p.z7, p.z8, p.z1_3, p.z2_3, p.z4_3,
            p.z5_3, p.z7_3, p.zm1_3, p.zm2_3, p.zm4_3, p.zm5_3, p.zm7_3,
            p.z7_6, p.z1_5, p.z2_5, p.z3_5, p.z4_5, p.z1_2, p.z3_2, p.zm1_2,
            p.zm1_4, p.zm3_2, p.logz, p.sqlogz, p.logz_3_2, p.z0p475,
            p.zp1_3_2, p.zm0p267,
        ];
        for (field_idx, val) in got.into_iter().enumerate() {
            let want = parse_hex64(cols[2 + field_idx]);
            assert!(
                bits_match_with_nan_rule(val.to_bits(), want),
                "PRE_Z z={z} field[{field_idx}]: got {:#018x}, want {:#018x}",
                val.to_bits(),
                want
            );
        }
        z_seen += 1;
        consumed += 1;
    }
    assert_eq!(z_seen, MAX_PRECOMP_INTS, "expected all 1000 PRE_Z rows");
    consumed
}

fn check_math_io(rows: &[Vec<&str>]) -> usize {
    let mut consumed = 0_usize;
    for (idx, cols) in rows.iter().enumerate() {
        let row_no = idx + 1;
        match cols[0] {
            "MATH_IO_FMT" => {
                assert_eq!(cols.len(), 3, "row {row_no} MATH_IO_FMT width");
                let x = f64::from_bits(parse_hex64(cols[1]));
                let want = strip_pipe(cols[2]);
                let got = double_to_str(x);
                assert_eq!(
                    got.as_str(),
                    want,
                    "row {row_no} MATH_IO_FMT x={}: got {got:?}, want {want:?}",
                    cols[1]
                );
                consumed += 1;
            }
            "MATH_IO_DBL" => {
                assert_eq!(cols.len(), 4, "row {row_no} MATH_IO_DBL width");
                let tok = strip_pipe(cols[1]);
                let ok: u8 = cols[2]
                    .parse()
                    .unwrap_or_else(|e| panic!("row {row_no} ok: {e}"));
                let want = parse_hex64(cols[3]);
                let res = str_to_double(tok);
                if ok == 1 {
                    let got = res.unwrap_or_else(|e| {
                        panic!("row {row_no} str_to_double({tok:?}) err: {e}")
                    });
                    assert!(
                        bits_match_with_nan_rule(got.to_bits(), want),
                        "row {row_no} MATH_IO_DBL {tok:?}: got {:#018x}, want {:#018x}",
                        got.to_bits(),
                        want
                    );
                } else {
                    assert!(
                        res.is_err(),
                        "row {row_no} MATH_IO_DBL {tok:?} unexpectedly parsed: {res:?}"
                    );
                }
                consumed += 1;
            }
            "MATH_IO_VEC" => {
                assert!(cols.len() >= 4, "row {row_no} MATH_IO_VEC width");
                let line = strip_pipe(cols[1]);
                let ok: u8 = cols[2]
                    .parse()
                    .unwrap_or_else(|e| panic!("row {row_no} ok: {e}"));
                let n: usize = cols[3]
                    .parse()
                    .unwrap_or_else(|e| panic!("row {row_no} n: {e}"));
                let res = str_to_vector(line);
                if ok == 1 {
                    let got = res.unwrap_or_else(|e| {
                        panic!("row {row_no} str_to_vector({line:?}) err: {e}")
                    });
                    assert_eq!(got.len(), n, "row {row_no} len mismatch");
                    assert_eq!(cols.len(), 4 + n, "row {row_no} col count");
                    for (k, v) in got.iter().enumerate() {
                        let want = parse_hex64(cols[4 + k]);
                        assert!(
                            bits_match_with_nan_rule(v.to_bits(), want),
                            "row {row_no} MATH_IO_VEC[{k}] {line:?}: got {:#018x}, want {:#018x}",
                            v.to_bits(),
                            want
                        );
                    }
                } else {
                    assert!(
                        res.is_err(),
                        "row {row_no} MATH_IO_VEC {line:?} unexpectedly parsed: {res:?}"
                    );
                }
                consumed += 1;
            }
            _ => {}
        }
    }
    assert!(consumed > 0, "no MATH_IO rows checked");
    consumed
}

fn check_quad_bin_and_unary(rows: &[Vec<&str>]) -> usize {
    let mut consumed = 0_usize;
    for (idx, cols) in rows.iter().enumerate() {
        let row_no = idx + 1;
        match cols[0] {
            "QUAD_BIN" => {
                assert_eq!(cols.len(), 7, "row {row_no} QUAD_BIN width");
                let a = Quad::from_bits(parse_hex128(cols[1]));
                let b = Quad::from_bits(parse_hex128(cols[2]));
                let want = [
                    parse_hex128(cols[3]),
                    parse_hex128(cols[4]),
                    parse_hex128(cols[5]),
                    parse_hex128(cols[6]),
                ];
                let got = [a + b, a - b, a * b, a / b];
                let names = ["+", "-", "*", "/"];
                for k in 0..4 {
                    assert_eq!(
                        got[k].to_bits(),
                        want[k],
                        "row {row_no} QUAD {} ({}, {}): got {:#034x}, want {:#034x}",
                        names[k],
                        cols[1],
                        cols[2],
                        got[k].to_bits(),
                        want[k]
                    );
                }
                consumed += 1;
            }
            "QUAD_UNARY" => {
                assert_eq!(cols.len(), 4, "row {row_no} QUAD_UNARY width");
                let a = Quad::from_bits(parse_hex128(cols[1]));
                let want_neg = parse_hex128(cols[2]);
                let want_abs = parse_hex128(cols[3]);
                assert_eq!(
                    (-a).to_bits(),
                    want_neg,
                    "row {row_no} QUAD neg ({}): got {:#034x}, want {:#034x}",
                    cols[1],
                    (-a).to_bits(),
                    want_neg
                );
                assert_eq!(
                    a.abs().to_bits(),
                    want_abs,
                    "row {row_no} QUAD abs ({}): got {:#034x}, want {:#034x}",
                    cols[1],
                    a.abs().to_bits(),
                    want_abs
                );
                consumed += 1;
            }
            _ => {}
        }
    }
    assert!(consumed > 0, "no QUAD_BIN/QUAD_UNARY rows checked");
    consumed
}

fn check_quad_conv_and_powi(rows: &[Vec<&str>]) -> usize {
    let mut consumed = 0_usize;
    for (idx, cols) in rows.iter().enumerate() {
        let row_no = idx + 1;
        match cols[0] {
            "QUAD_POWI" => {
                assert_eq!(cols.len(), 4, "row {row_no} QUAD_POWI width");
                let a = Quad::from_bits(parse_hex128(cols[1]));
                let n: i32 = cols[2]
                    .parse()
                    .unwrap_or_else(|e| panic!("row {row_no} n: {e}"));
                let want = parse_hex128(cols[3]);
                let got = a.powi_f90(n);
                assert_eq!(
                    got.to_bits(),
                    want,
                    "row {row_no} QUAD powi ({}, {}): got {:#034x}, want {:#034x}",
                    cols[1],
                    n,
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            "QUAD_D2Q" => {
                assert_eq!(cols.len(), 3, "row {row_no} QUAD_D2Q width");
                let xd = f64::from_bits(parse_hex64(cols[1]));
                let want = parse_hex128(cols[2]);
                let got = Quad::from_f64(xd);
                assert_eq!(
                    got.to_bits(),
                    want,
                    "row {row_no} QUAD_D2Q ({}): got {:#034x}, want {:#034x}",
                    cols[1],
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            "QUAD_Q2D" => {
                assert_eq!(cols.len(), 3, "row {row_no} QUAD_Q2D width");
                let q = Quad::from_bits(parse_hex128(cols[1]));
                let want = parse_hex64(cols[2]);
                let got = q.to_f64();
                assert!(
                    bits_match_with_nan_rule(got.to_bits(), want),
                    "row {row_no} QUAD_Q2D ({}): got {:#018x}, want {:#018x}",
                    cols[1],
                    got.to_bits(),
                    want
                );
                consumed += 1;
            }
            _ => {}
        }
    }
    assert!(consumed > 0, "no QUAD conversion/powi rows checked");
    consumed
}

#[test]
fn test_math_r2_oracles_crmath_and_pown_exact() {
    let rows = data_rows();
    let _ = check_crmath_and_pown(&rows);
}

#[test]
fn test_math_r2_oracles_pre_z_table_exact() {
    let rows = data_rows();
    let _ = check_pre_z_table(&rows);
}

#[test]
fn test_math_r2_oracles_math_io_exact() {
    let rows = data_rows();
    let _ = check_math_io(&rows);
}

#[test]
fn test_math_r2_oracles_quad_soft_fp_exact() {
    let rows = data_rows();
    let _ = check_quad_bin_and_unary(&rows);
    let _ = check_quad_conv_and_powi(&rows);
}

#[test]
fn test_math_r2_oracles_all_tsv_rows_consumed() {
    assert!(ORACLE_TSV.contains("# mesa_version: r26.4.1"));
    assert!(ORACLE_TSV.contains(
        "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd"
    ));
    assert!(ORACLE_TSV.contains("# math_backend: CRMATH"));
    let rows = data_rows();
    let consumed = check_crmath_and_pown(&rows)
        + check_pre_z_table(&rows)
        + check_math_io(&rows)
        + check_quad_bin_and_unary(&rows)
        + check_quad_conv_and_powi(&rows);
    assert_eq!(
        consumed,
        rows.len(),
        "every data row in mesa_26_4_1_math_r2_oracles.tsv must be verified"
    );
}
