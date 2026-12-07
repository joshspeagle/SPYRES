// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` ADIPLS `kiner` oracle runs
//! (`benchmarks/fortran_mesa/adipls_kiner_oracles/`, driver linked against
//! MESA's compiled `libadipls.a`; `#1175`) and `#169` / `#1191`
//! explicit-error checks for `vinta` / `lir` early exits.

use std::hint::black_box;

use spyres_adipls::{kiner, vinta, AdiplsError, AmdlAa};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/adipls_kiner_oracles/mesa_26_4_1_adipls_kiner.hex"
));

fn parse_bits(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex bits")
}

fn parse_f64_hex(word: &str) -> f64 {
    f64::from_bits(parse_bits(word))
}

fn assert_kiner_invalid_model(
    label: &str,
    x: &[f64],
    iekinr: i32,
    expected_substr: &str,
) {
    let nn = x.len();
    let iy = 8_usize;
    let mut y = vec![0.0_f64; nn * iy];
    for idx in 0..nn {
        let idx_f = f64::from(u32::try_from(idx).expect("small nn"));
        y[idx * iy] = 0.25_f64 + 0.1_f64 * idx_f;
        y[idx * iy + 1] = -0.15_f64 * (idx_f + 1.0_f64);
    }
    let mut aa = AmdlAa::new_unset(nn);
    aa.set_row(1, vec![1.5_f64; nn]).expect("set row 1");
    aa.set_row(5, vec![2.5_f64; nn]).expect("set row 5");
    aa.set_row(10, vec![1.2_f64; nn]).expect("set row 10");

    let err = kiner(x, &y, &aa, 2.0_f64, iy, nn, 0, iekinr, 1.0e-19_f64)
        .expect_err(&format!("{label}: expected Err(InvalidModel)"));
    match err {
        AdiplsError::InvalidModel { message } => {
            assert!(
                message.contains("#1191")
                    && message.contains("#169")
                    && message.contains(expected_substr),
                "{label}: unexpected InvalidModel message: {message}"
            );
        }
        other => panic!("{label}: expected InvalidModel, got {other:?}"),
    }
}

#[test]
fn kiner_matches_libadipls_bit_for_bit() {
    let mut case_count = 0_usize;

    for (line_no, raw) in ORACLE_HEX.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            cols[0],
            "CASE",
            "expected CASE token at line {}: {line}",
            line_no + 1
        );
        let label = cols[1];
        let nn: usize = cols[2].parse().expect("nn");
        let iplneq: i32 = cols[3].parse().expect("iplneq");
        let iekinr: i32 = cols[4].parse().expect("iekinr");
        let expected_len = 8 + 6 * nn;
        assert_eq!(
            cols.len(),
            expected_len,
            "CASE {label} token count mismatch at line {}",
            line_no + 1
        );

        let el = parse_f64_hex(cols[5]);
        let eprufl = parse_f64_hex(cols[6]);
        let want_ekin_bits = parse_bits(cols[7]);

        let off_x = 8;
        let off_y_rad = off_x + nn;
        let off_y_horiz = off_y_rad + nn;
        let off_aa1 = off_y_horiz + nn;
        let off_aa5 = off_aa1 + nn;
        let off_aa10 = off_aa5 + nn;

        let x: Vec<f64> = cols[off_x..off_y_rad]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();
        let y_rad: Vec<f64> = cols[off_y_rad..off_y_horiz]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();
        let y_horiz: Vec<f64> = cols[off_y_horiz..off_aa1]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();
        let aa1: Vec<f64> = cols[off_aa1..off_aa5]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();
        let aa5: Vec<f64> = cols[off_aa5..off_aa10]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();
        let aa10: Vec<f64> = cols[off_aa10..expected_len]
            .iter()
            .map(|w| parse_f64_hex(w))
            .collect();

        let iy = 8_usize;
        let mut y = vec![0.0_f64; nn * iy];
        for idx in 0..nn {
            y[idx * iy] = y_rad[idx];
            y[idx * iy + 1] = y_horiz[idx];
        }

        let mut aa = AmdlAa::new_unset(nn);
        aa.set_row(1, aa1).expect("set aa row 1");
        aa.set_row(5, aa5).expect("set aa row 5");
        aa.set_row(10, aa10).expect("set aa row 10");

        let got = black_box(
            kiner(&x, &y, &aa, el, iy, nn, iplneq, iekinr, eprufl)
                .unwrap_or_else(|err| {
                    panic!("CASE {label} returned err: {err:?}")
                }),
        );
        assert_eq!(
            got.ekin.to_bits(),
            want_ekin_bits,
            "CASE {label} ekin mismatch: got {:016X}, want {want_ekin_bits:016X}",
            got.ekin.to_bits()
        );
        case_count += 1;
    }

    assert_eq!(
        case_count, 16,
        "unexpected ADIPLS kiner oracle record count"
    );
}

#[test]
fn kiner_rejects_uninit_and_stale_common_ub_paths() {
    assert_kiner_invalid_model("nn1_iekinr1", &[1.0_f64], 1, "lir inter=-1");
    assert_kiner_invalid_model(
        "nn2_equal_x_iekinr1",
        &[1.0_f64, 1.0_f64],
        1,
        "lir inter=-1",
    );
    assert_kiner_invalid_model(
        "nn5_vinta_r_zero",
        &[0.0_f64, 0.25_f64, 0.5_f64, 0.75_f64, 0.0_f64],
        0,
        "vinta early exit",
    );
    assert_kiner_invalid_model(
        "nn5_odd_non_monotonic",
        &[0.0_f64, 0.4_f64, 0.2_f64, 0.7_f64, 1.0_f64],
        0,
        "vinta early exit",
    );
    assert_kiner_invalid_model(
        "nn4_even_tail_non_monotonic",
        &[0.0_f64, 0.3_f64, 0.8_f64, 0.6_f64],
        0,
        "vinta early exit",
    );
    assert_kiner_invalid_model(
        "nn4_even_repeated_adjacent_x",
        &[0.0_f64, 0.3_f64, 0.3_f64, 1.0_f64],
        0,
        "vinta early exit",
    );
    assert_kiner_invalid_model(
        "nn5_decreasing_non_monotonic",
        &[1.0_f64, 0.6_f64, 0.8_f64, 0.2_f64, 0.0_f64],
        0,
        "vinta early exit",
    );
}

#[test]
fn vinta_public_signature_and_early_exit_preserved() {
    type VintaFn = fn(&[f64], &[f64], &mut [f64], usize, usize, usize);
    let vinta_fn: VintaFn = vinta;

    let x_valid = [0.0_f64, 0.5_f64, 1.0_f64];
    let a_valid = [0.0_f64, 0.25_f64, 1.0_f64];
    let mut y_valid = [0.0_f64; 3];
    vinta_fn(&x_valid, &a_valid, &mut y_valid, 3, 1, 1);
    assert!((y_valid[2] - (1.0_f64 / 3.0_f64)).abs() <= 1.0e-15_f64);

    let x_nonmono = [0.0_f64, 0.4_f64, 0.2_f64, 0.7_f64, 1.0_f64];
    let a_ones = [1.0_f64; 5];
    let sentinel = -999.25_f64;
    let mut y_early = [0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, sentinel];
    vinta_fn(&x_nonmono, &a_ones, &mut y_early, 5, 1, 1);
    assert_eq!(y_early[4].to_bits(), sentinel.to_bits());
}

#[test]
fn kiner_with_empty_mesh_returns_explicit_error() {
    // `kiner.n.d.f:74,80` read an unset `y1` and `wrk(2,0)` at nn = 0.
    let aa = AmdlAa::new_unset(0);
    let err = kiner(&[], &[], &aa, 2.0_f64, 8, 0, 0, 0, 1.0e-19_f64)
        .expect_err("nn = 0 must be an explicit error");
    match err {
        AdiplsError::Solver { message, .. } => {
            assert!(message.contains("#1483"), "{message}");
        }
        other => panic!("expected Solver, got {other:?}"),
    }
}
