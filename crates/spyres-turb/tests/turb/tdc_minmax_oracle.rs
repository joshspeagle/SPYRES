// SPDX-License-Identifier: GPL-3.0-or-later
//! @test-kind: oracle
//! Bit-for-bit replay of MESA `26.4.1` `auto_diff_real_tdc` `max`/`min` oracle
//! runs (`benchmarks/fortran_mesa/autodiff_tdc_minmax_oracles/`, driver linked
//! against MESA's compiled `libauto_diff.a`; `#1148`, `#1176`, `#1181`).

#![allow(clippy::similar_names)]

use std::hint::black_box;

use spyres_turb::tdc_dual::AutoDiffRealTdc;
use spyres_turb::tdc_gen;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/autodiff_tdc_minmax_oracles/mesa_26_4_1_autodiff_tdc_minmax.hex"
));

const N_VARS: usize = 33;
const N_DERIV: usize = 1 + 2 * N_VARS;

/// The integer operand the driver records as a `real(dp)`.
#[allow(clippy::cast_possible_truncation)]
fn small_int(x: f64) -> i32 {
    assert!(x.fract() == 0.0 && x.abs() < 1.0e6, "{x}");
    x as i32
}

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

fn seed_tdc(val: f64, is_x: bool) -> AutoDiffRealTdc<N_VARS> {
    let mut d1_array = [0.0_f64; N_VARS];
    let mut d1val1_d1_array = [0.0_f64; N_VARS];
    for idx in 0..N_VARS {
        let idx_f = f64::from(u32::try_from(idx).expect("N_VARS fits u32"));
        if is_x {
            d1_array[idx] = 1.7_f64 + 0.1_f64 * idx_f;
            d1val1_d1_array[idx] = -0.37_f64 + 0.05_f64 * idx_f;
        } else {
            d1_array[idx] = -2.3_f64 - 0.1_f64 * idx_f;
            d1val1_d1_array[idx] = 0.63_f64 - 0.05_f64 * idx_f;
        }
    }
    AutoDiffRealTdc {
        val,
        d1val1: if is_x { 1.7_f64 } else { -2.3_f64 },
        d1_array,
        d1val1_d1_array,
    }
}

fn eval_tdc(op: &str, a: f64, b: f64) -> (f64, Vec<f64>) {
    let x = black_box(seed_tdc(a, true));
    let y = black_box(seed_tdc(b, false));
    let a = black_box(a);
    let b = black_box(b);
    let res = match op {
        "max_self" => x.max(y),
        "max_self_real" => x.max_scalar(b),
        "max_real_self" => AutoDiffRealTdc::max_real_self(a, y),
        "min_self" => x.min(y),
        "min_self_real" => x.min_scalar(b),
        "min_real_self" => AutoDiffRealTdc::min_real_self(a, y),
        "max_self_int" => tdc_gen::max_self_int(x, small_int(b)),
        "max_int_self" => tdc_gen::max_int_self(small_int(a), y),
        "min_self_int" => tdc_gen::min_self_int(x, small_int(b)),
        "min_int_self" => tdc_gen::min_int_self(small_int(a), y),
        other => panic!("unknown op {other}"),
    };
    let mut derivs = Vec::with_capacity(N_DERIV);
    derivs.push(res.d1val1);
    derivs.extend_from_slice(&res.d1_array);
    derivs.extend_from_slice(&res.d1val1_d1_array);
    (res.val, derivs)
}

#[test]
fn test_tdc_minmax_matches_mesa_26_4_1_libauto_diff_bit_for_bit() {
    assert_eq!(size_of::<AutoDiffRealTdc<N_VARS>>(), 544);
    let mut count = 0_usize;
    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "CASE", "unexpected record: {line}");
        assert_eq!(parts[1], "tdc", "unexpected type: {}", parts[1]);
        let op = parts[2];
        let pair = parts[3];
        let a = f64::from_bits(parse_hex(parts[4]));
        let b = f64::from_bits(parse_hex(parts[5]));
        let nd: usize = parts[6].parse().expect("nd");
        assert_eq!(nd, N_DERIV, "{op} {pair}");
        let exp_val_bits = parse_hex(parts[7]);
        let exp_d_bits: Vec<u64> =
            parts[8..].iter().map(|s| parse_hex(s)).collect();
        assert_eq!(exp_d_bits.len(), nd, "{op} {pair}");

        let (got_val, got_d) = eval_tdc(op, a, b);
        assert_eq!(
            got_val.to_bits(),
            exp_val_bits,
            "val mismatch on tdc|{op}|{pair}: got=0x{:016X} exp=0x{exp_val_bits:016X}",
            got_val.to_bits(),
        );
        assert_eq!(got_d.len(), nd);
        for (k, (&g, &eb)) in got_d.iter().zip(&exp_d_bits).enumerate() {
            assert_eq!(
                g.to_bits(),
                eb,
                "deriv[{k}] mismatch on tdc|{op}|{pair}: got=0x{:016X} exp=0x{eb:016X}",
                g.to_bits(),
            );
        }
        count += 1;
    }
    assert_eq!(count, 170, "expected 10 ops x 17 pairs = 170 cases");
}

#[test]
fn test_adjacent_commutative_tdc_pairs_do_not_cse_in_release_builds() {
    // Non-black_box regression test ensuring `f_max_mesa` / `f_min_mesa` preserve
    // operand order on (-0.0, +0.0) and (2.0, qNaN) without LLVM CSE.
    let neg_zero = seed_tdc(-0.0, true);
    let pos_zero = seed_tdc(0.0, false);
    let mx1 = neg_zero.max(pos_zero);
    let mx2 = pos_zero.max(neg_zero);
    assert_eq!(mx1.val.to_bits(), 0x0000_0000_0000_0000);
    assert_eq!(mx2.val.to_bits(), 0x8000_0000_0000_0000);

    let mn_z1 = neg_zero.min(pos_zero);
    let mn_z2 = pos_zero.min(neg_zero);
    assert_eq!(mn_z1.val.to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(mn_z2.val.to_bits(), 0x0000_0000_0000_0000);

    let two = seed_tdc(2.0, true);
    let qnan = seed_tdc(f64::from_bits(0x7FF8_0000_0000_0001), false);
    let mn1 = qnan.min(two);
    let mn2 = two.min(qnan);
    // `auto_diff_real_tdc` min swaps minsd operands: dst=y.val, src=x.val -> returns lhs.
    assert_eq!(mn1.val.to_bits(), 0x7FF8_0000_0000_0001);
    assert_eq!(mn2.val.to_bits(), 2.0_f64.to_bits());
}
