// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `neu_get` cutoff and validation
//! oracle runs (`benchmarks/fortran_mesa/neu_get_oracles/`, driver linked
//! against MESA's compiled `libneu.a`, `#1153`).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::collections::BTreeMap;

use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_neu::{neu_get, NeuError, NeuFlags};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/neu_get_oracles/mesa_26_4_1_neu_get.hex"
));

const ARG_NOT_PROVIDED_BITS: u64 = 0xD4B0_7582_3B6C_498A;

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word.trim(), 16).expect("16-char hex word")
}

fn opt_from_bits(bits: u64) -> Option<f64> {
    if bits == ARG_NOT_PROVIDED_BITS {
        None
    } else {
        Some(f64::from_bits(bits))
    }
}

fn decode_flags(mask: &str) -> NeuFlags {
    let b = mask.trim().as_bytes();
    assert_eq!(b.len(), 5, "expected 5-char L/F flags mask, got {mask:?}");
    NeuFlags {
        pair: b[0] == b'T',
        plas: b[1] == b'T',
        phot: b[2] == b'T',
        brem: b[3] == b'T',
        reco: b[4] == b'T',
    }
}

struct NeuGetOracleCase {
    label: String,
    t: Option<f64>,
    log10_t: Option<f64>,
    rho: Option<f64>,
    log10_rho: Option<f64>,
    abar: f64,
    zbar: f64,
    log10_tlim: f64,
    flags: NeuFlags,
    expected_info: i32,
    loss_bits: [u64; 5],
    sources_bits: [[u64; 5]; 5],
}

fn parse_oracle_cases() -> Vec<NeuGetOracleCase> {
    let mut cases: Vec<NeuGetOracleCase> = Vec::new();
    let mut cur: Option<NeuGetOracleCase> = None;
    let mut saw_loss = false;
    let mut src_count = 0usize;

    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "CASE" => {
                assert!(cur.is_none(), "unterminated CASE before {}", parts[1]);
                assert_eq!(parts.len(), 11, "CASE line len for {}", parts[1]);
                cur = Some(NeuGetOracleCase {
                    label: parts[1].to_owned(),
                    t: opt_from_bits(parse_hex(parts[2])),
                    log10_t: opt_from_bits(parse_hex(parts[3])),
                    rho: opt_from_bits(parse_hex(parts[4])),
                    log10_rho: opt_from_bits(parse_hex(parts[5])),
                    abar: f64::from_bits(parse_hex(parts[6])),
                    zbar: f64::from_bits(parse_hex(parts[7])),
                    log10_tlim: f64::from_bits(parse_hex(parts[8])),
                    flags: decode_flags(parts[9]),
                    expected_info: parts[10].parse().expect("info int"),
                    loss_bits: [0; 5],
                    sources_bits: [[0; 5]; 5],
                });
                saw_loss = false;
                src_count = 0;
            }
            "LOSS" => {
                let c = cur.as_mut().expect("LOSS outside CASE");
                assert!(!saw_loss, "duplicate LOSS in {}", c.label);
                assert_eq!(parts.len(), 6, "LOSS len in {}", c.label);
                for i in 0..5 {
                    c.loss_bits[i] = parse_hex(parts[1 + i]);
                }
                saw_loss = true;
            }
            "SRC" => {
                let c = cur.as_mut().expect("SRC outside CASE");
                assert!(saw_loss, "SRC before LOSS in {}", c.label);
                assert_eq!(parts.len(), 7, "SRC len in {}", c.label);
                let ch_idx: usize = parts[1].parse().expect("channel index");
                assert!(
                    (1..=5).contains(&ch_idx),
                    "invalid channel {ch_idx} in {}",
                    c.label
                );
                assert_eq!(
                    ch_idx,
                    src_count + 1,
                    "channel order in {}",
                    c.label
                );
                for d in 0..5 {
                    c.sources_bits[ch_idx - 1][d] = parse_hex(parts[2 + d]);
                }
                src_count += 1;
                if src_count == 5 {
                    cases.push(cur.take().expect("cur CASE"));
                }
            }
            other => panic!("unexpected oracle record {other:?}"),
        }
    }
    assert!(cur.is_none(), "unterminated trailing CASE");
    assert_eq!(cases.len(), 56, "expected 56 neu_get oracle cases");
    cases
}

fn assert_bits_or_nan_match(
    label: &str,
    field: &str,
    got: f64,
    expected_bits: u64,
) {
    let got_bits = got.to_bits();
    let expected = f64::from_bits(expected_bits);
    if expected.is_nan() {
        assert!(
            got.is_nan(),
            "{label} {field}: expected NaN (0x{expected_bits:016X}), got {got} (0x{got_bits:016X})"
        );
    } else {
        let ulp = if got_bits == expected_bits {
            0_u64
        } else if got == 0.0 && expected == 0.0 {
            // Preserve signed zero bit check for strict parity.
            u64::MAX
        } else if (got_bits >> 63) != (expected_bits >> 63) {
            u64::MAX
        } else {
            got_bits.abs_diff(expected_bits)
        };
        assert_eq!(
            ulp, 0,
            "{label} {field}: got 0x{got_bits:016X} ({got:.17e}) != expected 0x{expected_bits:016X} ({expected:.17e})"
        );
    }
}

fn assert_result_matches_case(
    label: &str,
    res: &spyres_neu::NeuResult,
    ref_case: &NeuGetOracleCase,
) {
    for (d, &val) in res.loss.iter().enumerate() {
        assert_bits_or_nan_match(
            label,
            &format!("loss[{d}]"),
            val,
            ref_case.loss_bits[d],
        );
    }
    for c in 0..5 {
        for d in 0..5 {
            assert_bits_or_nan_match(
                label,
                &format!("sources[{c}][{d}]"),
                res.sources[c][d],
                ref_case.sources_bits[c][d],
            );
        }
    }
}

#[test]
fn test_neu_get_mesa_26_4_1_cutoff_and_validation_oracles_zero_ulp() {
    assert!(ORACLE_HEX.contains("# MESA version: r26.4.1"));
    assert!(ORACLE_HEX.contains("# MESA SDK: x86_64-linux-26.6.1"));
    assert!(ORACLE_HEX.contains("# math backend: CRMATH"));

    let cases = parse_oracle_cases();
    let by_label: BTreeMap<&str, &NeuGetOracleCase> =
        cases.iter().map(|c| (c.label.as_str(), c)).collect();
    let ref_explicit = by_label["ref_explicit_8_5"];
    assert_eq!(ref_explicit.expected_info, 0);

    with_numerics_mode(NumericsMode::Strict, || {
        for c in &cases {
            let res = neu_get(
                c.t,
                c.log10_t,
                c.rho,
                c.log10_rho,
                c.abar,
                c.zbar,
                c.log10_tlim,
                c.flags,
            );

            // Option A (#1153): upstream `mod_neu.f90:240,266` checks the
            // `intent(in)` dummies `T`/`Rho` (`-9d99` when omitted), so
            // `libneu.a` returns `info = -1` on `omitted_T_valid_logT_8` and
            // `omitted_Rho_valid_logRho_5`. SPYRES preserves `Option<f64>`
            // reconstruction via `exp10` and must match `ref_explicit_8_5`
            // at 0 ULP.
            if matches!(
                c.label.as_str(),
                "omitted_T_valid_logT_8" | "omitted_Rho_valid_logRho_5"
            ) {
                assert_eq!(
                    c.expected_info, -1,
                    "expected upstream arg_not_provided -1 on {}",
                    c.label
                );
                let out = res.unwrap_or_else(|e| {
                    panic!("Option A failed on {}: {e}", c.label)
                });
                assert_result_matches_case(&c.label, &out, ref_explicit);
                continue;
            }

            match c.expected_info {
                0 => {
                    let out = res.unwrap_or_else(|e| {
                        panic!("expected Ok (info=0) on {}, got {e}", c.label)
                    });
                    assert_result_matches_case(&c.label, &out, c);
                }
                -2 => {
                    assert_eq!(
                        res,
                        Err(NeuError::MissingTemperature),
                        "expected MissingTemperature (info=-2) on {}",
                        c.label
                    );
                }
                -3 => {
                    assert_eq!(
                        res,
                        Err(NeuError::MissingDensity),
                        "expected MissingDensity (info=-3) on {}",
                        c.label
                    );
                }
                -1 => {
                    assert!(
                        matches!(res, Err(NeuError::InvalidInput(_))),
                        "expected InvalidInput (info=-1) on {}, got {res:?}",
                        c.label
                    );
                }
                other => {
                    panic!("unexpected expected_info={other} in {}", c.label)
                }
            }
        }
    });
}

#[test]
fn test_neu_get_oracles_bundle_records_mesa_26_4_1_provenance_and_hygiene() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/neu_get_oracles");
    let forbidden = [
        concat!("/", "home/"),
        concat!("/", "tmp/"),
        concat!("/", "mnt/"),
        concat!(".", "venvs"),
        concat!("file", "://"),
        "\u{2014}",
    ];
    for rel in [
        "Makefile",
        "README.md",
        "neu_get_oracle.f90",
        "mesa_26_4_1_neu_get.hex",
    ] {
        let path = dir.join(rel);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        for tok in forbidden {
            assert!(
                !text.contains(tok),
                "forbidden token {tok:?} in {}",
                path.display()
            );
        }
    }
}
