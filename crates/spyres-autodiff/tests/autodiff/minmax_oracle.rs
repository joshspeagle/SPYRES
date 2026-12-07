// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `auto_diff` `max`/`min` oracle runs
//! (`benchmarks/fortran_mesa/autodiff_minmax_oracles/`, driver linked against
//! MESA's compiled `libauto_diff.a`; `#1148`, `#1176`).

#![allow(clippy::similar_names)]

use std::hint::black_box;

use spyres_autodiff::{
    AutoDiffReal1VarOrder1, AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder2,
    AutoDiffReal2VarOrder3, AutoDiffReal4VarOrder1, AutoDiffRealStarOrder1,
    DualOrder1,
};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/autodiff_minmax_oracles/mesa_26_4_1_autodiff_minmax.hex"
));

/// The integer operand the driver records as a `real(dp)`.
#[allow(clippy::cast_possible_truncation)]
fn small_int(x: f64) -> i32 {
    assert!(x.fract() == 0.0 && x.abs() < 1.0e6, "{x}");
    x as i32
}

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

fn seed_order1<const N: usize>(val: f64, is_x: bool) -> DualOrder1<N> {
    let mut d1 = [0.0_f64; N];
    for (idx, slot) in d1.iter_mut().enumerate() {
        let idx_f = f64::from(u32::try_from(idx).expect("N fits u32"));
        *slot = if is_x {
            1.7_f64 + 0.1_f64 * idx_f
        } else {
            -2.3_f64 - 0.1_f64 * idx_f
        };
    }
    DualOrder1 { val, d1 }
}

fn eval_order1<const N: usize>(op: &str, a: f64, b: f64) -> (f64, Vec<f64>) {
    let x = black_box(seed_order1::<N>(a, true));
    let y = black_box(seed_order1::<N>(b, false));
    let a = black_box(a);
    let b = black_box(b);
    let out = match op {
        "max_self" => x.max(y),
        "max_self_real" => x.max_scalar(b),
        "max_real_self" => DualOrder1::max_real_self(a, y),
        "min_self" => x.min(y),
        "min_self_real" => x.min_scalar(b),
        "min_real_self" => DualOrder1::min_real_self(a, y),
        "max_self_int" => x.max_self_int(small_int(b)),
        "max_int_self" => DualOrder1::max_int_self(small_int(a), y),
        "min_self_int" => x.min_self_int(small_int(b)),
        "min_int_self" => DualOrder1::min_int_self(small_int(a), y),
        other => panic!("unknown op {other}"),
    };
    (out.val, out.d1.to_vec())
}

fn seed_o2(val: f64, is_x: bool) -> AutoDiffReal2VarOrder2 {
    if is_x {
        AutoDiffReal2VarOrder2 {
            val,
            d1val1: 1.7,
            d1val2: -0.5,
            d2val1: 0.25,
            d1val1_d1val2: -0.75,
            d2val2: 1.1,
        }
    } else {
        AutoDiffReal2VarOrder2 {
            val,
            d1val1: -2.3,
            d1val2: 0.8,
            d2val1: -0.4,
            d1val1_d1val2: 0.65,
            d2val2: -1.25,
        }
    }
}

fn eval_o2(op: &str, a: f64, b: f64) -> (f64, Vec<f64>) {
    let x = black_box(seed_o2(a, true));
    let y = black_box(seed_o2(b, false));
    let a = black_box(a);
    let b = black_box(b);
    let res = match op {
        "max_self" => x.max(y),
        "max_self_real" => x.max_scalar(b),
        "max_real_self" => AutoDiffReal2VarOrder2::max_real_self(a, y),
        "min_self" => x.min(y),
        "min_self_real" => x.min_scalar(b),
        "min_real_self" => AutoDiffReal2VarOrder2::min_real_self(a, y),
        "max_self_int" => x.max_self_int(small_int(b)),
        "max_int_self" => AutoDiffReal2VarOrder2::max_int_self(small_int(a), y),
        "min_self_int" => x.min_self_int(small_int(b)),
        "min_int_self" => AutoDiffReal2VarOrder2::min_int_self(small_int(a), y),
        other => panic!("unknown op {other}"),
    };
    (
        res.val,
        vec![
            res.d1val1,
            res.d1val2,
            res.d2val1,
            res.d1val1_d1val2,
            res.d2val2,
        ],
    )
}

fn seed_o3(val: f64, is_x: bool) -> AutoDiffReal2VarOrder3 {
    if is_x {
        AutoDiffReal2VarOrder3 {
            val,
            d1val1: 1.7,
            d1val2: -0.5,
            d2val1: 0.25,
            d1val1_d1val2: -0.75,
            d2val2: 1.1,
            d3val1: 0.15,
            d2val1_d1val2: -0.35,
            d1val1_d2val2: 0.55,
            d3val2: -0.95,
        }
    } else {
        AutoDiffReal2VarOrder3 {
            val,
            d1val1: -2.3,
            d1val2: 0.8,
            d2val1: -0.4,
            d1val1_d1val2: 0.65,
            d2val2: -1.25,
            d3val1: -0.25,
            d2val1_d1val2: 0.45,
            d1val1_d2val2: -0.65,
            d3val2: 0.85,
        }
    }
}

fn eval_o3(op: &str, a: f64, b: f64) -> (f64, Vec<f64>) {
    let x = black_box(seed_o3(a, true));
    let y = black_box(seed_o3(b, false));
    let a = black_box(a);
    let b = black_box(b);
    let res = match op {
        "max_self" => x.max(y),
        "max_self_real" => x.max_scalar(b),
        "max_real_self" => AutoDiffReal2VarOrder3::max_real_self(a, y),
        "min_self" => x.min(y),
        "min_self_real" => x.min_scalar(b),
        "min_real_self" => AutoDiffReal2VarOrder3::min_real_self(a, y),
        "max_self_int" => x.max_self_int(small_int(b)),
        "max_int_self" => AutoDiffReal2VarOrder3::max_int_self(small_int(a), y),
        "min_self_int" => x.min_self_int(small_int(b)),
        "min_int_self" => AutoDiffReal2VarOrder3::min_int_self(small_int(a), y),
        other => panic!("unknown op {other}"),
    };
    (
        res.val,
        vec![
            res.d1val1,
            res.d1val2,
            res.d2val1,
            res.d1val1_d1val2,
            res.d2val2,
            res.d3val1,
            res.d2val1_d1val2,
            res.d1val1_d2val2,
            res.d3val2,
        ],
    )
}

#[test]
fn test_autodiff_max_min_matches_mesa_26_4_1_libauto_diff_bit_for_bit() {
    let mut count = 0_usize;
    for raw in ORACLE_HEX.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "CASE", "unexpected record: {line}");
        let ty = parts[1];
        let op = parts[2];
        let pair = parts[3];
        let a = f64::from_bits(parse_hex(parts[4]));
        let b = f64::from_bits(parse_hex(parts[5]));
        let nd: usize = parts[6].parse().expect("nd");
        let exp_val_bits = parse_hex(parts[7]);
        let exp_d_bits: Vec<u64> =
            parts[8..].iter().map(|s| parse_hex(s)).collect();
        assert_eq!(exp_d_bits.len(), nd, "{ty} {op} {pair}");

        let (got_val, got_d) = match ty {
            "1var_o1" => {
                assert_eq!(size_of::<AutoDiffReal1VarOrder1>(), 16);
                eval_order1::<1>(op, a, b)
            }
            "2var_o1" => {
                assert_eq!(size_of::<AutoDiffReal2VarOrder1>(), 24);
                eval_order1::<2>(op, a, b)
            }
            "4var_o1" => {
                assert_eq!(size_of::<AutoDiffReal4VarOrder1>(), 40);
                eval_order1::<4>(op, a, b)
            }
            "15var_o1" => {
                assert_eq!(size_of::<DualOrder1<15>>(), 128);
                eval_order1::<15>(op, a, b)
            }
            "star_o1" => {
                assert_eq!(size_of::<AutoDiffRealStarOrder1>(), 272);
                eval_order1::<33>(op, a, b)
            }
            "2var_o2" => eval_o2(op, a, b),
            "2var_o3" => eval_o3(op, a, b),
            other => panic!("unknown type {other}"),
        };

        assert_eq!(
            got_val.to_bits(),
            exp_val_bits,
            "val mismatch on {ty}|{op}|{pair}: got=0x{:016X} exp=0x{:016X}",
            got_val.to_bits(),
            exp_val_bits
        );
        assert_eq!(got_d.len(), nd);
        for (k, (&g, &eb)) in got_d.iter().zip(&exp_d_bits).enumerate() {
            assert_eq!(
                g.to_bits(),
                eb,
                "deriv[{k}] mismatch on {ty}|{op}|{pair}: got=0x{:016X} exp=0x{eb:016X}",
                g.to_bits(),
            );
        }
        count += 1;
    }
    assert_eq!(
        count, 910,
        "expected 7 types x 6 ops x 13 pairs = 546 cases"
    );
}

#[test]
fn test_adjacent_commutative_pairs_do_not_cse_in_release_builds() {
    // Non-black_box regression test ensuring `f_max_mesa` / `f_min_mesa` preserve
    // operand order on (-0.0, +0.0) and (2.0, qNaN) without LLVM CSE.
    let neg_zero = AutoDiffReal1VarOrder1::new(-0.0, [1.0]);
    let pos_zero = AutoDiffReal1VarOrder1::new(0.0, [2.0]);
    let m1 = neg_zero.max(pos_zero);
    let m2 = pos_zero.max(neg_zero);
    assert_eq!(m1.val.to_bits(), 0x0000_0000_0000_0000);
    assert_eq!(m2.val.to_bits(), 0x8000_0000_0000_0000);

    let x2 = AutoDiffReal2VarOrder2::var1(2.0);
    let qnan =
        AutoDiffReal2VarOrder2::var2(f64::from_bits(0x7FF8_0000_0000_0001));
    let mn1 = qnan.min(x2);
    let mn2 = x2.min(qnan);
    // 2var_order2 min swaps minsd operands: dst=y.val, src=x.val -> returns lhs!
    assert_eq!(mn1.val.to_bits(), 0x7FF8_0000_0000_0001);
    assert_eq!(mn2.val.to_bits(), 2.0_f64.to_bits());
}

#[test]
fn test_f_add_mesa_preserves_dst_nan_sign_and_signed_zero_semantics() {
    use spyres_autodiff::f_add_mesa;

    let neg_qnan = f64::from_bits(0xFFF8_0000_0000_0000);
    let pos_qnan = f64::from_bits(0x7FF8_0000_0000_0000);
    let tagged_qnan = f64::from_bits(0x7FF8_0000_0000_0042);

    // Dual-NaN pairs preserve `dst` sign and payload bit-for-bit.
    assert_eq!(f_add_mesa(neg_qnan, pos_qnan).to_bits(), neg_qnan.to_bits());
    assert_eq!(f_add_mesa(pos_qnan, neg_qnan).to_bits(), pos_qnan.to_bits());
    assert_eq!(
        f_add_mesa(tagged_qnan, neg_qnan).to_bits(),
        tagged_qnan.to_bits()
    );

    // Single-NaN and finite/signed-zero cases match IEEE-754 `dst + src`.
    assert_eq!(f_add_mesa(1.5, neg_qnan).to_bits(), neg_qnan.to_bits());
    assert_eq!(f_add_mesa(neg_qnan, 2.5).to_bits(), neg_qnan.to_bits());
    assert_eq!(f_add_mesa(-0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(f_add_mesa(0.0, -0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(f_add_mesa(1.25, -3.5).to_bits(), (-2.25_f64).to_bits());
}
