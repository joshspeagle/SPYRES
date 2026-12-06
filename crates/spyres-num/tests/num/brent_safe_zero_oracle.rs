// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` `brent_safe_zero` oracle runs
//! (`benchmarks/fortran_mesa/brent_oracles/`, driver linked against MESA's
//! compiled `libnum.a`).

use spyres_num::{brent_safe_zero, eval_brent_safe_zero};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/brent_oracles/mesa_26_4_1_brent_safe_zero.hex"
));

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

struct OracleCase {
    name: String,
    a: f64,
    b: f64,
    eps: f64,
    t: f64,
    epsy: f64,
    fa: f64,
    fb: f64,
    calls: Vec<(u64, u64)>,
    expected_ierr: i32,
    root_bits: u64,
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
                assert!(cur.is_none(), "missing ROOT before {}", parts[1]);
                assert_eq!(parts.len(), 9, "CASE header length for {}", parts[1]);
                cur = Some(OracleCase {
                    name: parts[1].to_owned(),
                    a: f64::from_bits(parse_hex(parts[2])),
                    b: f64::from_bits(parse_hex(parts[3])),
                    eps: f64::from_bits(parse_hex(parts[4])),
                    t: f64::from_bits(parse_hex(parts[5])),
                    epsy: f64::from_bits(parse_hex(parts[6])),
                    fa: f64::from_bits(parse_hex(parts[7])),
                    fb: f64::from_bits(parse_hex(parts[8])),
                    calls: Vec::new(),
                    expected_ierr: -1,
                    root_bits: 0,
                });
            }
            "CALL" => {
                let c = cur.as_mut().expect("CALL outside CASE");
                assert_eq!(parts.len(), 4, "CALL line in {}", c.name);
                let idx: usize = parts[1].parse().expect("call index");
                assert_eq!(idx, c.calls.len() + 1, "call order in {}", c.name);
                c.calls.push((parse_hex(parts[2]), parse_hex(parts[3])));
            }
            "ROOT" => {
                let mut c = cur.take().expect("ROOT outside CASE");
                assert_eq!(parts.len(), 4, "ROOT line in {}", c.name);
                let ncalls: usize = parts[1].parse().expect("ncalls");
                assert_eq!(ncalls, c.calls.len(), "call count in {}", c.name);
                c.expected_ierr = parts[2].parse().expect("ierr");
                c.root_bits = parse_hex(parts[3]);
                cases.push(c);
            }
            other => panic!("unexpected record {other}"),
        }
    }
    assert!(cur.is_none(), "unterminated CASE");
    assert_eq!(cases.len(), 10, "expected 10 oracle cases");
    cases
}

fn eval_case(name: &str, call_number: usize, x: f64) -> f64 {
    match name {
        "sin_root" => x - 3.0 * spyres_math::sin(1.0 - x),
        "cubic_root" => x * x * x - 2.0,
        "same_sign_pos" => x * x + 1.0,
        "same_sign_neg" => -(x * x + 1.0),
        "both_zero" | "fa_neg_zero" | "fb_neg_zero" => x,
        "nan_mid_eval" => {
            if call_number == 1 {
                f64::from_bits(0x7FF8_0000_0000_0000)
            } else {
                x - 0.3
            }
        }
        "inf_endpoint" => x - 0.25,
        "over_200_iters" => {
            if x < 0.0 {
                -1.0
            } else {
                1.0
            }
        }
        _ => panic!("unknown oracle case {name}"),
    }
}

fn run_and_assert_eval(c: &OracleCase) {
    let mut eval_calls: Vec<(u64, u64)> = Vec::new();
    let (eroot, _) = eval_brent_safe_zero(
        c.a,
        c.b,
        c.eps,
        c.t,
        c.epsy,
        |x| {
            let y = eval_case(&c.name, eval_calls.len() + 1, x);
            eval_calls.push((x.to_bits(), y.to_bits()));
            Ok(y)
        },
        c.fa,
        c.fb,
    )
    .unwrap_or_else(|e| panic!("eval_brent_safe_zero failed on {}: {e}", c.name));
    assert_eq!(eval_calls, c.calls, "eval_brent_safe_zero calls mismatch on {}", c.name);
    assert_eq!(
        eroot.to_bits(),
        c.root_bits,
        "eval_brent_safe_zero root mismatch on {}: got {:016X}, want {:016X}",
        c.name,
        eroot.to_bits(),
        c.root_bits
    );
}

fn run_and_assert_brent(c: &OracleCase, max_iter: usize) {
    let mut brent_calls: Vec<(u64, u64)> = Vec::new();
    let (root, fb) = brent_safe_zero(
        c.a,
        c.b,
        c.eps,
        c.t,
        c.epsy,
        |x| {
            let y = eval_case(&c.name, brent_calls.len() + 1, x);
            brent_calls.push((x.to_bits(), y.to_bits()));
            Ok(y)
        },
        Some(c.fa),
        Some(c.fb),
        max_iter,
    )
    .unwrap_or_else(|e| panic!("{} (max_iter={max_iter}) failed: {e}", c.name));
    assert_eq!(brent_calls, c.calls, "{} (max_iter={max_iter}) calls", c.name);
    assert_eq!(
        root.to_bits(),
        c.root_bits,
        "{} (max_iter={max_iter}) root {:016X} != {:016X}",
        c.name,
        root.to_bits(),
        c.root_bits
    );
    if matches!(c.name.as_str(), "fa_neg_zero" | "fb_neg_zero") {
        assert_eq!(fb.to_bits(), (-0.0_f64).to_bits(), "{} fb sign bit", c.name);
    }
}

#[test]
fn brent_safe_zero_and_eval_match_mesa_26_4_1_oracles_bit_identical() {
    let cases = parse_oracle_cases();
    for c in &cases {
        assert_eq!(c.expected_ierr, 0, "unexpected ierr in {}", c.name);
        run_and_assert_eval(c);
        for max_iter in [0_usize, 1, 200] {
            run_and_assert_brent(c, max_iter);
        }
    }
}

#[test]
fn brent_safe_zero_without_endpoint_cache_matches_mesa_oracle() {
    let cases = parse_oracle_cases();
    for c in cases
        .iter()
        .filter(|c| matches!(c.name.as_str(), "sin_root" | "cubic_root"))
    {
        let mut no_cache_calls: Vec<(u64, u64)> = Vec::new();
        let (root, _) = brent_safe_zero(
            c.a,
            c.b,
            c.eps,
            c.t,
            c.epsy,
            |x| {
                let n = no_cache_calls.len();
                let y = eval_case(&c.name, n + 1, x);
                no_cache_calls.push((x.to_bits(), y.to_bits()));
                Ok(y)
            },
            None,
            None,
            1,
        )
        .unwrap_or_else(|e| panic!("df=None failed on {}: {e}", c.name));
        assert_eq!(root.to_bits(), c.root_bits, "df=None root {}", c.name);
        assert_eq!(no_cache_calls.len(), c.calls.len() + 2);
        assert_eq!(&no_cache_calls[2..], &c.calls[..]);
    }
}
