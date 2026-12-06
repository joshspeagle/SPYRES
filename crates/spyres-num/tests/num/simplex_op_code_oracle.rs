// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact replay of MESA `26.4.1` `simplex_op_code` oracle runs
//! (`benchmarks/fortran_mesa/simplex_op_code_oracles/`, driver linked against
//! MESA's compiled `libnum.a`).

use spyres_num::SimplexOp;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/simplex_op_code_oracles/\
     mesa_26_4_1_simplex_op_code.hex"
));

struct OracleCase {
    name: String,
    input: String,
    expected_op_code: i32,
    expected_ierr: i32,
}

fn decode_hex_bytes(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    assert!(
        hex.len().is_multiple_of(2),
        "odd hex byte string length: {hex}"
    );
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex byte"))
        .collect()
}

fn parse_oracle_cases() -> Vec<OracleCase> {
    let mut cases = Vec::new();
    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "CASE", "unexpected oracle record: {line}");
        assert_eq!(parts.len(), 6, "malformed CASE row: {line}");
        let name = parts[1].to_owned();
        let expected_len: usize = parts[2].parse().expect("byte length");
        let bytes = decode_hex_bytes(parts[3]);
        assert_eq!(
            bytes.len(),
            expected_len,
            "byte length mismatch for {name}"
        );
        let input = String::from_utf8(bytes).unwrap_or_else(|e| {
            panic!("non-UTF-8 oracle input in {name}: {e}")
        });
        let expected_op_code: i32 = parts[4].parse().expect("op_code");
        let expected_ierr: i32 = parts[5].parse().expect("ierr");
        cases.push(OracleCase {
            name,
            input,
            expected_op_code,
            expected_ierr,
        });
    }
    assert_eq!(cases.len(), 55, "expected 55 simplex_op_code oracle cases");
    cases
}

fn assert_bits_eq(
    case_name: &str,
    actual_op_code: i32,
    actual_ierr: i32,
    expected_op_code: i32,
    expected_ierr: i32,
) {
    assert_eq!(
        actual_op_code, expected_op_code,
        "simplex_op_code mismatch on {case_name}: got {actual_op_code}, \
         want {expected_op_code}"
    );
    assert_eq!(
        actual_ierr, expected_ierr,
        "simplex_op_code ierr mismatch on {case_name}: got {actual_ierr}, \
         want {expected_ierr}"
    );
}

#[test]
fn simplex_op_code_matches_mesa_26_4_1_oracles_exact() {
    let cases = parse_oracle_cases();
    for c in &cases {
        let (actual_op_code, actual_ierr) =
            match SimplexOp::from_info_str(&c.input) {
                Some(op) => (i32::from(op as u8), 0_i32),
                None => (-1_i32, -1_i32),
            };
        assert_bits_eq(
            &c.name,
            actual_op_code,
            actual_ierr,
            c.expected_op_code,
            c.expected_ierr,
        );
    }
}
