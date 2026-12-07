// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` NaN, signed-zero and infinity rows for
//! `find0_quadratic`, `find_max_quadratic`, `dfridr` and
//! `safe_root_with_guess` (`benchmarks/fortran_mesa/num_lib_nan_oracles/`,
//! driver linked against MESA's built `libnum`).
//!
//! Each of these routines contains a Fortran `min`/`max` whose operand order
//! is a property of the compiled object and is visible only when an operand is
//! NaN (or a tie of signed zeros). Every row is read and every output is
//! compared as its IEEE-754 word.

use spyres_num::num_lib_port::{dfridr, find0_quadratic};
use spyres_num::{find_max_quadratic, safe_root_with_guess, NumError};

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/num_lib_nan_oracles/mesa_26_4_1_num_lib_nan.hex"
));

fn w(h: &str) -> u64 {
    u64::from_str_radix(h, 16).expect("hex word")
}

fn f(h: &str) -> f64 {
    f64::from_bits(w(h))
}

/// Records `got` against MESA's word `want` (hexadecimal text); a difference
/// is pushed to `diffs` as `(row key, MESA bits, Rust bits)`.
fn check(
    diffs: &mut Vec<(String, String, String)>,
    key: String,
    got: f64,
    want: &str,
) {
    let g = format!("{:016X}", got.to_bits());
    if g != want {
        diffs.push((key, want.to_owned(), g));
    }
}

/// Rows whose only difference from MESA is the sign or payload of an
/// arithmetic NaN: `(row.field, MESA bits, Rust bits)`. The NaN a `+`, `-`,
/// `*` or `/` makes from two NaN operands depends on the machine operand order
/// of that instruction on x86, which Rust does not fix. This list must equal
/// the set of differing rows exactly, so fixing a site (a `f_*_mesa` helper
/// per operation, from the object) makes the test fail until the entry is
/// removed. Tracked by the NaN-propagation parity issue.
const KNOWN_NAN_BIT_DIFFS: &[(&str, &str, &str)] = &[
    ("M nan_x1.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_y1.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_x2.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_y2.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_x3.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_y3.xmax", "7FF8000000000000", "FFF8000000000000"),
    (
        "M zero_x2_negzer.ymax",
        "7FF8000000000000",
        "FFF8000000000000",
    ),
    (
        "M negzero_x2_x3.ymax",
        "7FF8000000000000",
        "FFF8000000000000",
    ),
    ("M all_x_zero.xmax", "FFF8000000000000", "7FF8000000000000"),
    ("M ninf_x1.xmax", "FFF8000000000000", "7FF8000000000000"),
    ("M inf_y2.ymax", "7FF8000000000000", "FFF8000000000000"),
    ("M inf_y1_y3.xmax", "FFF8000000000000", "7FF8000000000000"),
    ("M same_x.xmax", "FFF8000000000000", "7FF8000000000000"),
    ("M two_nan.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M nan_x1_x3.xmax", "7FF8000000000000", "FFF8000000000000"),
    ("M tie_y.ymax", "7FF8000000000000", "FFF8000000000000"),
];

const QNAN: f64 = f64::from_bits(0x7FF8_0000_0000_0000);

/// `func` of the driver's `dfridr` rows: `d + 0.5 d^3`, NaN below a step.
fn dfunc(d: f64, nan_below: f64) -> f64 {
    if d.abs() < nan_below {
        QNAN
    } else {
        d + 0.5 * d * d * d
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn num_lib_nan_rows_match_mesa_26_4_1_bit_for_bit() {
    let mut diffs: Vec<(String, String, String)> = Vec::new();
    let mut counts = [0_usize; 4];
    let mut fcalls: Vec<[u64; 3]> = Vec::new();
    for line in ORACLE.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        let Some(&kind) = t.first() else { continue };
        match kind {
            k if k.starts_with('#') => {
                if let Some(v) = line.strip_prefix("# MESA version:") {
                    assert_eq!(v.trim(), "r26.4.1", "oracle MESA version");
                }
            }
            "Q" => {
                let a: Vec<f64> = t[2..8].iter().map(|h| f(h)).collect();
                let (x, ierr) =
                    find0_quadratic(a[0], a[1], a[2], a[3], a[4], a[5]);
                check(&mut diffs, format!("Q {}.x", t[1]), x, t[8]);
                assert_eq!(ierr.to_string(), t[9], "Q {} ierr", t[1]);
                counts[0] += 1;
            }
            "M" => {
                let a: Vec<f64> = t[2..8].iter().map(|h| f(h)).collect();
                let (xm, ym, ierr) =
                    find_max_quadratic(a[0], a[1], a[2], a[3], a[4], a[5]);
                check(&mut diffs, format!("M {}.xmax", t[1]), xm, t[8]);
                check(&mut diffs, format!("M {}.ymax", t[1]), ym, t[9]);
                assert_eq!(ierr.to_string(), t[10], "M {} ierr", t[1]);
                counts[1] += 1;
            }
            "D" => {
                let (hx, below) = (f(t[2]), f(t[3]));
                let (r, err) = dfridr(hx, &mut |d| dfunc(d, below));
                check(&mut diffs, format!("D {}.result", t[1]), r, t[4]);
                check(&mut diffs, format!("D {}.err", t[1]), err, t[5]);
                counts[2] += 1;
            }
            "F" => fcalls.push([w(t[1]), w(t[2]), w(t[3])]),
            "S" => {
                let (x_guess, step, tol_x, tol_y) =
                    (f(t[2]), f(t[3]), f(t[4]), f(t[5]));
                let mode: i32 = t[6].parse().expect("mode");
                let mut ncall = 0_usize;
                let res = safe_root_with_guess(
                    |x| {
                        ncall += 1;
                        let rec = fcalls.get(ncall - 1).unwrap_or_else(|| {
                            panic!("S {}: extra call {ncall}", t[1])
                        });
                        assert_eq!(
                            x.to_bits(),
                            rec[0],
                            "S {}: x of call {ncall}",
                            t[1]
                        );
                        if ncall > 60 {
                            return Err(NumError::InvalidParameter(
                                "driver stops after 60 calls",
                            ));
                        }
                        let mut y = x * x - 2.0;
                        let mut dydx = 2.0 * x;
                        match mode {
                            2 => dydx = QNAN,
                            3 if ncall == 2 => dydx = QNAN,
                            4 if ncall == 2 => y = QNAN,
                            5 if ncall == 1 => y = QNAN,
                            _ => {}
                        }
                        assert_eq!(y.to_bits(), rec[1], "S {} y", t[1]);
                        assert_eq!(dydx.to_bits(), rec[2], "S {} dydx", t[1]);
                        Ok((y, dydx))
                    },
                    x_guess,
                    step,
                    None,
                    None,
                    None,
                    None,
                    3,
                    20,
                    tol_x,
                    tol_y,
                );
                let ierr: i32 = t[8].parse().expect("ierr");
                assert_eq!(ncall.to_string(), t[9], "S {} calls", t[1]);
                assert_eq!(ncall, fcalls.len(), "S {} F rows read", t[1]);
                match res {
                    Ok((x, _)) => {
                        assert_eq!(ierr, 0, "S {} ierr", t[1]);
                        check(
                            &mut diffs,
                            format!("S {}.result", t[1]),
                            x,
                            t[7],
                        );
                    }
                    Err(_) => assert_ne!(ierr, 0, "S {} ierr", t[1]),
                }
                fcalls.clear();
                counts[3] += 1;
            }
            other => panic!("unexpected oracle row kind {other}"),
        }
    }
    assert!(fcalls.is_empty(), "F rows without an S row");
    assert_eq!(counts, [24, 24, 6, 13], "rows per routine");
    let got: Vec<(&str, &str, &str)> = diffs
        .iter()
        .map(|(k, m, r)| (k.as_str(), m.as_str(), r.as_str()))
        .collect();
    assert_eq!(
        got, KNOWN_NAN_BIT_DIFFS,
        "rows that differ from MESA's bits"
    );
}
