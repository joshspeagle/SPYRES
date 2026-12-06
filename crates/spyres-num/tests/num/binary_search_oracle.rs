// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `binary_search` oracle runs
//! (`benchmarks/fortran_mesa/binary_search_oracles/`, driver linked against
//! MESA's compiled `libnum.a`).

use spyres_num::{binary_search, binary_search_1based};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/binary_search_oracles/mesa_26_4_1_binary_search.hex"
));

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

struct OracleCase {
    name: String,
    n: usize,
    hint: isize,
    val_bits: u64,
    val: f64,
    expected_loc: isize,
    vec_bits: Vec<u64>,
    vec: Vec<f64>,
}

fn parse_oracle_cases() -> Vec<OracleCase> {
    let mut cases: Vec<OracleCase> = Vec::new();
    let mut cur: Option<OracleCase> = None;

    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "CASE" => {
                assert!(cur.is_none(), "missing VEC before {}", parts[1]);
                assert_eq!(
                    parts.len(),
                    6,
                    "CASE header length for {}",
                    parts[1]
                );
                let val_bits = parse_hex(parts[4]);
                cur = Some(OracleCase {
                    name: parts[1].to_owned(),
                    n: parts[2].parse().expect("n"),
                    hint: parts[3].parse().expect("hint"),
                    val_bits,
                    val: f64::from_bits(val_bits),
                    expected_loc: parts[5].parse().expect("loc"),
                    vec_bits: Vec::new(),
                    vec: Vec::new(),
                });
            }
            "VEC" => {
                let mut c = cur.take().expect("VEC outside CASE");
                if parts.len() == 2 && parts[1] == "NONE" {
                    assert_eq!(c.n, 0, "VEC NONE with nonzero n in {}", c.name);
                } else {
                    assert_eq!(
                        parts.len(),
                        c.n + 1,
                        "VEC length mismatch in {}",
                        c.name
                    );
                    for word in &parts[1..] {
                        let bits = parse_hex(word);
                        c.vec_bits.push(bits);
                        c.vec.push(f64::from_bits(bits));
                    }
                }
                cases.push(c);
            }
            other => panic!("unexpected record {other}"),
        }
    }
    assert!(cur.is_none(), "unterminated CASE");
    assert_eq!(cases.len(), 80, "expected 80 oracle cases");
    cases
}

#[test]
fn binary_search_matches_mesa_26_4_1_oracles_exact() {
    let cases = parse_oracle_cases();
    for c in &cases {
        assert_eq!(
            c.val.to_bits(),
            c.val_bits,
            "val bits mismatch in {}",
            c.name
        );
        let loc = binary_search_1based(&c.vec, c.val, c.hint);
        assert_eq!(
            loc, c.expected_loc,
            "binary_search_1based mismatch on {}: got {loc}, want {}",
            c.name, c.expected_loc
        );

        let hint_0 = if c.hint > 0 {
            Some(usize::try_from(c.hint - 1).expect("positive hint"))
        } else {
            None
        };
        let expected_0 = if c.expected_loc > 0 {
            Some(usize::try_from(c.expected_loc - 1).expect("positive loc"))
        } else {
            None
        };
        let idx = binary_search(&c.vec, c.val, hint_0);
        assert_eq!(
            idx, expected_0,
            "binary_search mismatch on {}: got {idx:?}, want {expected_0:?}",
            c.name
        );
        if let Some(k) = idx {
            assert_eq!(
                c.vec[k].to_bits(),
                c.vec_bits[k],
                "matched knot bits mismatch in {}",
                c.name
            );
        }
    }
}
