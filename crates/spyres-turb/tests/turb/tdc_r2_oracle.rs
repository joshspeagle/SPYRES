// SPDX-License-Identifier: GPL-3.0-or-later
//! @test-kind: oracle
//! Bit-for-bit (`to_bits()`, zero ULP tolerance) replay of MESA `26.4.1`
//! `auto_diff_real_tdc_module` Round-2 grid oracles (`#1523`).

#![allow(
    clippy::similar_names,
    clippy::struct_field_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::fmt::Write;
use std::hint::black_box;
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_turb::tdc_dual::AutoDiffRealTdc;
use spyres_turb::{tdc_gen, TurbScalar};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/auto_diff_r2_oracles/mesa_26_4_1_auto_diff_tdc_r2_oracles.tsv"
));

const N_VARS: usize = 33;

struct MuParam {
    z_val: f64,
    z_d1x: f64,
    z_d2x: f64,
}

struct MbParam {
    z_val: f64,
    z_d1x: f64,
    z_d1y: f64,
    z_d2x: f64,
    z_d1xy: f64,
    z_d2y: f64,
}

type TdcOpRow<'a> = (usize, &'a str, usize, Option<usize>, Vec<u64>);

struct ParsedTdc<'a> {
    rgrid: Vec<f64>,
    igrid: Vec<i32>,
    muparam: Vec<MuParam>,
    mbparam: Vec<MbParam>,
    binpairs: Vec<(usize, usize)>,
    seeds: Vec<AutoDiffRealTdc<N_VARS>>,
    ops: Vec<TdcOpRow<'a>>,
    cmps: Vec<(usize, &'a str, &'a str)>,
}

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("valid Z16.16 hex")
}

fn parse_f64_hex(word: &str) -> f64 {
    f64::from_bits(parse_hex(word))
}

fn seed_from_bits(bits: &[u64]) -> AutoDiffRealTdc<N_VARS> {
    assert_eq!(bits.len(), 68);
    let mut d1_array = [0.0_f64; N_VARS];
    let mut d1val1_d1_array = [0.0_f64; N_VARS];
    for (idx, dst) in d1_array.iter_mut().enumerate() {
        *dst = f64::from_bits(bits[2 + idx]);
    }
    for (idx, dst) in d1val1_d1_array.iter_mut().enumerate() {
        *dst = f64::from_bits(bits[2 + N_VARS + idx]);
    }
    AutoDiffRealTdc {
        val: f64::from_bits(bits[0]),
        d1val1: f64::from_bits(bits[1]),
        d1_array,
        d1val1_d1_array,
    }
}

fn pack_tdc(d: &AutoDiffRealTdc<N_VARS>) -> Vec<f64> {
    let mut out = Vec::with_capacity(68);
    out.push(d.val);
    out.push(d.d1val1);
    out.extend_from_slice(&d.d1_array);
    out.extend_from_slice(&d.d1val1_d1_array);
    out
}

fn parse_tsv(text: &str) -> ParsedTdc<'_> {
    let mut saw_ver = false;
    let mut saw_commit = false;
    let mut saw_crmath = false;

    let mut rgrid = Vec::new();
    let mut igrid = Vec::new();
    let mut muparam = Vec::new();
    let mut mbparam = Vec::new();
    let mut binpairs = Vec::new();
    let mut seeds = Vec::new();
    let mut ops = Vec::new();
    let mut cmps = Vec::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if line == "# mesa_version_number=r26.4.1" {
                saw_ver = true;
            } else if line
                == "# mesa_git_commit=c8c202662922a22b3efefa824473ad615c623afd"
            {
                saw_commit = true;
            } else if line == "# math_backend=CRMATH" {
                saw_crmath = true;
            }
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "RGRID" => rgrid.push(parse_f64_hex(cols[2])),
            "IGRID" => igrid.push(cols[2].parse::<i32>().expect("i32")),
            "MUPARAM" => muparam.push(MuParam {
                z_val: parse_f64_hex(cols[2]),
                z_d1x: parse_f64_hex(cols[3]),
                z_d2x: parse_f64_hex(cols[4]),
            }),
            "MBPARAM" => mbparam.push(MbParam {
                z_val: parse_f64_hex(cols[2]),
                z_d1x: parse_f64_hex(cols[3]),
                z_d1y: parse_f64_hex(cols[4]),
                z_d2x: parse_f64_hex(cols[5]),
                z_d1xy: parse_f64_hex(cols[6]),
                z_d2y: parse_f64_hex(cols[7]),
            }),
            "BINPAIRS" => binpairs.push((
                cols[2].parse::<usize>().expect("sx"),
                cols[3].parse::<usize>().expect("sy"),
            )),
            "REPAIRS" | "INPAIRS" => {}
            "SEED" => {
                assert_eq!(cols[1], "tdc");
                let vals: Vec<u64> =
                    cols[3..].iter().map(|s| parse_hex(s)).collect();
                seeds.push(seed_from_bits(&vals));
            }
            "OP" => {
                assert_eq!(cols[1], "tdc");
                let a: usize = cols[3].parse().expect("arg_a");
                let b: Option<usize> = if cols[4] == "-" {
                    None
                } else {
                    Some(cols[4].parse().expect("arg_b"))
                };
                let vals: Vec<u64> =
                    cols[5..].iter().map(|s| parse_hex(s)).collect();
                ops.push((line_no + 1, cols[2], a, b, vals));
            }
            "CMP" => {
                assert_eq!(cols[1], "tdc");
                cmps.push((line_no + 1, cols[2], cols[3]));
            }
            other => panic!("unexpected tag {other:?} on line {}", line_no + 1),
        }
    }

    assert!(
        saw_ver && saw_commit && saw_crmath,
        "missing MESA 26.4.1 header"
    );
    assert!(!ops.is_empty() && !cmps.is_empty());
    ParsedTdc {
        rgrid,
        igrid,
        muparam,
        mbparam,
        binpairs,
        seeds,
        ops,
        cmps,
    }
}

#[derive(Default)]
struct TdcReport {
    total: usize,
    by_op: std::collections::BTreeMap<String, Vec<String>>,
}

impl TdcReport {
    fn check(
        &mut self,
        line: usize,
        op: &str,
        a: usize,
        b: Option<usize>,
        got: &AutoDiffRealTdc<N_VARS>,
        expected_bits: &[u64],
    ) {
        let vals = pack_tdc(got);
        assert_eq!(vals.len(), expected_bits.len());
        for (lane, (&g, &exp)) in vals.iter().zip(expected_bits).enumerate() {
            let gb = g.to_bits();
            if gb != exp {
                self.total += 1;
                let entry = self.by_op.entry(op.to_string()).or_default();
                if entry.len() < 4 {
                    entry.push(format!(
                        "L{line} a={a} b={b:?} lane={lane} got={gb:#018x}({g:e}) exp={exp:#018x}({:e})",
                        f64::from_bits(exp)
                    ));
                }
            }
        }
    }
}

#[test]
fn mesa_26_4_1_auto_diff_tdc_r2_bit_exact_oracle() {
    let data = parse_tsv(ORACLE_TSV);
    let mut rep = TdcReport::default();
    let mut consumed = 0usize;

    for &(line, op, a, b, ref expected_bits) in &data.ops {
        consumed += 1;
        let x = black_box(data.seeds[a]);
        let res = match op {
            "unary_minus" => {
                let d = x.neg();
                rep.check(line, op, a, b, &d, expected_bits);
                tdc_gen::unary_minus_self(x)
            }
            "abs" => {
                rep.check(line, op, a, b, &x.abs(), expected_bits);
                tdc_gen::abs_self(x)
            }
            "sqrt" => {
                rep.check(line, op, a, b, &x.sqrt(), expected_bits);
                tdc_gen::sqrt_self(x)
            }
            "safe_sqrt" => tdc_gen::safe_sqrt_self(x),
            "sign" => tdc_gen::sign_self(x),
            "exp" => {
                rep.check(line, op, a, b, &x.exp(), expected_bits);
                tdc_gen::exp_self(x)
            }
            "expm1" => tdc_gen::expm1_self(x),
            "exp10" => tdc_gen::exp10_self(x),
            "powm1" => tdc_gen::powm1_self(x),
            "log" => {
                rep.check(line, op, a, b, &x.log(), expected_bits);
                tdc_gen::log_self(x)
            }
            "safe_log" => tdc_gen::safe_log_self(x),
            "log1p" => tdc_gen::log1p_self(x),
            "log10" => tdc_gen::log10_self(x),
            "safe_log10" => tdc_gen::safe_log10_self(x),
            "log2" => tdc_gen::log2_self(x),
            "sin" => tdc_gen::sin_self(x),
            "cos" => tdc_gen::cos_self(x),
            "tan" => {
                rep.check(line, op, a, b, &x.tan(), expected_bits);
                tdc_gen::tan_self(x)
            }
            "sinpi" => tdc_gen::sinpi_self(x),
            "cospi" => tdc_gen::cospi_self(x),
            "tanpi" => tdc_gen::tanpi_self(x),
            "sinh" => tdc_gen::sinh_self(x),
            "cosh" => tdc_gen::cosh_self(x),
            "tanh" => {
                rep.check(line, op, a, b, &x.tanh(), expected_bits);
                tdc_gen::tanh_self(x)
            }
            "asin" => tdc_gen::asin_self(x),
            "acos" => tdc_gen::acos_self(x),
            "atan" => {
                rep.check(line, op, a, b, &x.atan(), expected_bits);
                tdc_gen::atan_self(x)
            }
            "asinpi" => tdc_gen::asinpi_self(x),
            "acospi" => tdc_gen::acospi_self(x),
            "atanpi" => tdc_gen::atanpi_self(x),
            "asinh" => tdc_gen::asinh_self(x),
            "acosh" => tdc_gen::acosh_self(x),
            "atanh" => tdc_gen::atanh_self(x),
            "pow2" => {
                rep.check(line, op, a, b, &x.pow2(), expected_bits);
                tdc_gen::pow2_self(x)
            }
            "pow3" => {
                rep.check(line, op, a, b, &x.pow3(), expected_bits);
                tdc_gen::pow3_self(x)
            }
            "pow4" => {
                rep.check(line, op, a, b, &x.pow4(), expected_bits);
                tdc_gen::pow4_self(x)
            }
            "pow5" => tdc_gen::pow5_self(x),
            "pow6" => tdc_gen::pow6_self(x),
            "pow7" => tdc_gen::pow7_self(x),
            "pow8" => tdc_gen::pow8_self(x),
            "make_unop" => {
                let p = &data.muparam[b.expect("param")];
                tdc_gen::make_unary_operator(x, p.z_val, p.z_d1x, p.z_d2x)
            }
            "differentiate_1" => {
                rep.check(line, op, a, b, &x.differentiate_1(), expected_bits);
                tdc_gen::differentiate_auto_diff_real_tdc_1(x)
            }
            "add" => {
                let y = black_box(data.seeds[b.expect("y")]);
                rep.check(line, op, a, b, &x.add(y), expected_bits);
                tdc_gen::add_self(x, y)
            }
            "sub" => {
                let y = black_box(data.seeds[b.expect("y")]);
                rep.check(line, op, a, b, &x.sub(y), expected_bits);
                tdc_gen::sub_self(x, y)
            }
            "mul" => {
                let y = black_box(data.seeds[b.expect("y")]);
                rep.check(line, op, a, b, &x.mul(y), expected_bits);
                tdc_gen::mul_self(x, y)
            }
            "div" => {
                let y = black_box(data.seeds[b.expect("y")]);
                rep.check(line, op, a, b, &x.div(y), expected_bits);
                tdc_gen::div_self(x, y)
            }
            "pow" => tdc_gen::pow_self(x, black_box(data.seeds[b.expect("y")])),
            "max" => x.max(black_box(data.seeds[b.expect("y")])),
            "min" => x.min(black_box(data.seeds[b.expect("y")])),
            "dim" => tdc_gen::dim_self(x, black_box(data.seeds[b.expect("y")])),
            "make_binop" => {
                let (sx, sy) = data.binpairs[a];
                let p = &data.mbparam[b.expect("param")];
                tdc_gen::make_binary_operator(
                    black_box(data.seeds[sx]),
                    black_box(data.seeds[sy]),
                    p.z_val,
                    p.z_d1x,
                    p.z_d1y,
                    p.z_d2x,
                    p.z_d1xy,
                    p.z_d2y,
                )
            }
            "add_self_real" => {
                tdc_gen::add_self_real(x, black_box(data.rgrid[b.expect("ir")]))
            }
            "add_real_self" => tdc_gen::add_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "sub_self_real" => {
                tdc_gen::sub_self_real(x, black_box(data.rgrid[b.expect("ir")]))
            }
            "sub_real_self" => tdc_gen::sub_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "mul_self_real" => {
                tdc_gen::mul_self_real(x, black_box(data.rgrid[b.expect("ir")]))
            }
            "mul_real_self" => tdc_gen::mul_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "div_self_real" => {
                let r = black_box(data.rgrid[b.expect("ir")]);
                rep.check(line, op, a, b, &x.div_real(r), expected_bits);
                tdc_gen::div_self_real(x, r)
            }
            "div_real_self" => tdc_gen::div_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "pow_self_real" => {
                let r = black_box(data.rgrid[b.expect("ir")]);
                rep.check(line, op, a, b, &x.powf(r), expected_bits);
                tdc_gen::pow_self_real(x, r)
            }
            "pow_real_self" => tdc_gen::pow_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "max_self_real" => {
                x.max_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "max_real_self" => AutoDiffRealTdc::max_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "min_self_real" => {
                x.min_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "min_real_self" => AutoDiffRealTdc::min_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "dim_self_real" => {
                tdc_gen::dim_self_real(x, black_box(data.rgrid[b.expect("ir")]))
            }
            "dim_real_self" => tdc_gen::dim_real_self(
                black_box(data.rgrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "add_self_int" => {
                tdc_gen::add_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "add_int_self" => tdc_gen::add_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "sub_self_int" => {
                tdc_gen::sub_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "sub_int_self" => tdc_gen::sub_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "mul_self_int" => {
                tdc_gen::mul_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "mul_int_self" => tdc_gen::mul_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "div_self_int" => {
                tdc_gen::div_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "div_int_self" => tdc_gen::div_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "pow_self_int" => {
                tdc_gen::pow_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "pow_int_self" => tdc_gen::pow_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "max_self_int" => {
                tdc_gen::max_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "max_int_self" => tdc_gen::max_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "min_self_int" => {
                tdc_gen::min_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "min_int_self" => tdc_gen::min_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "dim_self_int" => {
                tdc_gen::dim_self_int(x, black_box(data.igrid[b.expect("ii")]))
            }
            "dim_int_self" => tdc_gen::dim_int_self(
                black_box(data.igrid[a]),
                black_box(data.seeds[b.expect("x")]),
            ),
            "assign_from_self" => {
                let mut z = black_box(*data.seeds.last().expect("dirty"));
                z.assign_from_self(x);
                z
            }
            "assign_from_real_dp" => {
                let mut z = black_box(*data.seeds.last().expect("dirty"));
                z.assign_from_real_dp(black_box(data.rgrid[a]));
                z
            }
            "assign_from_int" => {
                let mut z = black_box(*data.seeds.last().expect("dirty"));
                z.assign_from_int(black_box(data.igrid[a]));
                z
            }
            other => panic!("unexpected tdc op {other:?}"),
        };
        rep.check(line, op, a, b, &res, expected_bits);
    }

    for &(line, op, bits) in &data.cmps {
        consumed += 1;
        let mut got = String::with_capacity(bits.len());
        match op {
            "equal_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.equal_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "equal_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.equal_self_real_dp(r) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "equal_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(
                            if AutoDiffRealTdc::equal_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "equal_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.equal_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "equal_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::equal_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "neq_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.neq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "neq_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.neq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "neq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::neq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "neq_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.neq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "neq_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::neq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "greater_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.greater_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "greater_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.greater_self_real_dp(r) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "greater_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(
                            if AutoDiffRealTdc::greater_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "greater_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.greater_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "greater_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::greater_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "less_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.less_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "less_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.less_self_real_dp(r) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "less_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(
                            if AutoDiffRealTdc::less_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "less_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.less_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "less_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::less_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "leq_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.leq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "leq_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.leq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "leq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::leq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "leq_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.leq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "leq_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::leq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "geq_self" => {
                for &x in &data.seeds {
                    for &y in &data.seeds {
                        got.push(if x.geq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "geq_self_real" => {
                for &x in &data.seeds {
                    for &r in &data.rgrid {
                        got.push(if x.geq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "geq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::geq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "geq_self_int" => {
                for &x in &data.seeds {
                    for &k in &data.igrid {
                        got.push(if x.geq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "geq_int_self" => {
                for &k in &data.igrid {
                    for &x in &data.seeds {
                        got.push(if AutoDiffRealTdc::geq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            other => panic!("unexpected tdc cmp {other:?}"),
        }
        if got != bits {
            let pos = got
                .bytes()
                .zip(bits.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            rep.total += 1;
            rep.by_op
                .entry(op.to_string())
                .or_default()
                .push(format!("L{line} cmp diff at {pos}"));
        }
    }

    let expected_total = data.ops.len() + data.cmps.len();
    assert_eq!(
        consumed, expected_total,
        "every tdc TSV row must be consumed ({consumed} != {expected_total})"
    );
    if rep.total > 0 {
        let mut msg = format!(
            "total tdc bit mismatches: {} across {} ops:\n",
            rep.total,
            rep.by_op.len()
        );
        for (k, vs) in &rep.by_op {
            let _ = writeln!(msg, "  {k}: {}", vs.join(" | "));
        }
        panic!("{msg}");
    }
}
