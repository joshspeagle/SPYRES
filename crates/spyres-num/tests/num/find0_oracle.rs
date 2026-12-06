// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `find0` oracle runs
//! (`benchmarks/fortran_mesa/find0_oracles/`, driver linked against MESA's
//! compiled `libnum.a`).

use spyres_num::find0;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/find0_oracles/mesa_26_4_1_find0.hex"
));

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

struct OracleCase {
    name: String,
    xx1: f64,
    yy1: f64,
    xx2: f64,
    yy2: f64,
    expected_bits: u64,
}

fn parse_oracle_cases() -> Vec<OracleCase> {
    let mut cases = Vec::new();
    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "CASE", "unexpected record {}", parts[0]);
        assert_eq!(parts.len(), 7, "CASE header length for {}", parts[1]);
        cases.push(OracleCase {
            name: parts[1].to_owned(),
            xx1: f64::from_bits(parse_hex(parts[2])),
            yy1: f64::from_bits(parse_hex(parts[3])),
            xx2: f64::from_bits(parse_hex(parts[4])),
            yy2: f64::from_bits(parse_hex(parts[5])),
            expected_bits: parse_hex(parts[6]),
        });
    }
    assert_eq!(cases.len(), 53, "expected 53 oracle cases");
    cases
}

#[test]
fn find0_matches_mesa_26_4_1_oracles_bit_identical() {
    let cases = parse_oracle_cases();
    for c in &cases {
        let actual = find0(c.xx1, c.yy1, c.xx2, c.yy2);
        assert_eq!(
            actual.to_bits(),
            c.expected_bits,
            "find0 mismatch on {}: got {:016X} ({actual:e}), want {:016X} ({:e})",
            c.name,
            actual.to_bits(),
            c.expected_bits,
            f64::from_bits(c.expected_bits)
        );
    }
}
