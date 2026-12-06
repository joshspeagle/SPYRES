// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `band_multiply_xa` oracle runs
//! (`benchmarks/fortran_mesa/band_multiply_xa_oracles/`, driver linked against
//! MESA's compiled `libmtx.a`, Issue `#1138`).

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use std::hint::black_box;

use spyres_mtx::band_multiply_xa;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/band_multiply_xa_oracles/\
     mesa_26_4_1_band_multiply_xa.hex"
));

struct OracleCase {
    name: String,
    n: usize,
    kl: usize,
    ku: usize,
    ldab: usize,
    ab: Vec<f64>,
    x: Vec<f64>,
    expected_b_bits: Vec<u64>,
}

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

fn parse_oracle_cases() -> Vec<OracleCase> {
    let mut cases = Vec::new();
    let mut cur: Option<OracleCase> = None;
    let mut expected_row = 0_usize;

    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "CASE" => {
                assert!(cur.is_none(), "missing B before {}", parts[1]);
                assert_eq!(
                    parts.len(),
                    6,
                    "CASE header length for {}",
                    parts[1]
                );
                let n: usize = parts[2].parse().expect("n");
                let kl: usize = parts[3].parse().expect("kl");
                let ku: usize = parts[4].parse().expect("ku");
                let ldab: usize = parts[5].parse().expect("ldab");
                cur = Some(OracleCase {
                    name: parts[1].to_owned(),
                    n,
                    kl,
                    ku,
                    ldab,
                    ab: Vec::with_capacity(ldab * n),
                    x: Vec::with_capacity(n),
                    expected_b_bits: Vec::with_capacity(n),
                });
                expected_row = 0;
            }
            "AB_ROW" => {
                let c = cur.as_mut().expect("AB_ROW outside CASE");
                assert!(c.n > 0, "unexpected AB_ROW when n == 0 in {}", c.name);
                let row: usize = parts[1].parse().expect("row index");
                assert_eq!(row, expected_row, "row order in {}", c.name);
                assert_eq!(
                    parts.len(),
                    2 + c.n,
                    "AB_ROW column count in {}",
                    c.name
                );
                for hex in &parts[2..] {
                    c.ab.push(f64::from_bits(parse_hex(hex)));
                }
                expected_row += 1;
            }
            "X" => {
                let c = cur.as_mut().expect("X outside CASE");
                assert_eq!(parts.len(), 1 + c.n, "X length in {}", c.name);
                for hex in &parts[1..] {
                    c.x.push(f64::from_bits(parse_hex(hex)));
                }
            }
            "B" => {
                let mut c = cur.take().expect("B outside CASE");
                if c.n > 0 {
                    assert_eq!(
                        expected_row, c.ldab,
                        "row count mismatch in {}",
                        c.name
                    );
                }
                assert_eq!(parts.len(), 1 + c.n, "B length in {}", c.name);
                for hex in &parts[1..] {
                    c.expected_b_bits.push(parse_hex(hex));
                }
                cases.push(c);
            }
            other => panic!("unexpected record {other}"),
        }
    }
    assert!(cur.is_none(), "unterminated CASE");
    assert_eq!(cases.len(), 13, "expected 13 oracle cases");
    cases
}

#[test]
fn band_multiply_xa_matches_mesa_26_4_1_oracles_zero_ulp() {
    let cases = parse_oracle_cases();
    for c in &cases {
        let mut b = vec![f64::from_bits(0x7FF8_0000_0000_0001); c.n];
        band_multiply_xa(
            black_box(c.n),
            black_box(c.kl),
            black_box(c.ku),
            black_box(&c.ab),
            black_box(c.ldab),
            black_box(&c.x),
            &mut b,
        )
        .unwrap_or_else(|e| {
            panic!("band_multiply_xa failed on {}: {e}", c.name)
        });

        assert_eq!(b.len(), c.expected_b_bits.len());
        for (j, (&got, &exp_bits)) in
            b.iter().zip(&c.expected_b_bits).enumerate()
        {
            let want = f64::from_bits(exp_bits);
            if want.is_nan() {
                assert!(
                    got.is_nan(),
                    "expected NaN on {}[{j}], got {got:?} ({:#018x})",
                    c.name,
                    got.to_bits()
                );
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    got.to_bits(),
                    exp_bits,
                    "NaN bit mismatch on {}[{j}]: got={:#018x} want={:#018x}",
                    c.name,
                    got.to_bits(),
                    exp_bits
                );
            } else {
                assert_eq!(
                    got.to_bits(),
                    exp_bits,
                    "bit mismatch on {}[{j}]: got={:#018x} want={:#018x}",
                    c.name,
                    got.to_bits(),
                    exp_bits
                );
            }
        }
    }
}
