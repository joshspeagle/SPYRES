// SPDX-License-Identifier: GPL-3.0-or-later
//! @test-kind: oracle
//! Bit-for-bit (`to_bits()`, zero ULP tolerance) replay of MESA `26.4.1`
//! `auto_diff` Round-2 grid oracles across all 7 `spyres-autodiff` types
//! (`1var_order1`, `2var_order1`, `4var_order1`, `15var_order1`, `star_order1`,
//! `2var_order2`, `2var_order3`) and `support_functions` (`#1523`).

#![allow(
    clippy::similar_names,
    clippy::struct_field_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::HashMap;
use std::fmt::Write;
use std::hint::black_box;
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_autodiff::{
    heaviside, int_int_pow, int_real_pow, log_int, max_int_real, max_real_int,
    min_int_real, min_real_int, order2_gen, order3_gen, sgn,
    AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3, DualOrder1,
    ZeroToNegativePower,
};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/auto_diff_r2_oracles/mesa_26_4_1_auto_diff_r2_oracles.tsv"
));

struct MuParam {
    z_val: f64,
    z_d1x: f64,
    z_d2x: f64,
    z_d3x: f64,
}

struct MbParam {
    z_val: f64,
    z_d1x: f64,
    z_d1y: f64,
    z_d2x: f64,
    z_d1xy: f64,
    z_d2y: f64,
    z_d3x: f64,
    z_d2xy: f64,
    z_d1xy2: f64,
    z_d3y: f64,
}

type OpRow<'a> = (usize, &'a str, &'a str, usize, Option<usize>, Vec<u64>);

struct ParsedOracles<'a> {
    rgrid: Vec<f64>,
    igrid: Vec<i32>,
    muparam: Vec<MuParam>,
    mbparam: Vec<MbParam>,
    binpairs: Vec<(usize, usize)>,
    seeds: HashMap<&'a str, Vec<Vec<u64>>>,
    ops: Vec<OpRow<'a>>,
    cmps: Vec<(usize, &'a str, &'a str, &'a str)>,
    sups: Vec<(usize, &'a str, &'a str, &'a str, u64)>,
}

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("valid Z16.16 hex")
}

fn parse_f64_hex(word: &str) -> f64 {
    f64::from_bits(parse_hex(word))
}

fn parse_oracle_tsv(text: &str) -> ParsedOracles<'_> {
    let mut saw_ver = false;
    let mut saw_commit = false;
    let mut saw_crmath = false;

    let mut rgrid = Vec::new();
    let mut igrid = Vec::new();
    let mut muparam = Vec::new();
    let mut mbparam = Vec::new();
    let mut binpairs = Vec::new();
    let mut seeds: HashMap<&str, Vec<Vec<u64>>> = HashMap::new();
    let mut ops = Vec::new();
    let mut cmps = Vec::new();
    let mut sups = Vec::new();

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
            "RGRID" => {
                assert_eq!(cols.len(), 3, "line {}", line_no + 1);
                rgrid.push(parse_f64_hex(cols[2]));
            }
            "IGRID" => {
                assert_eq!(cols.len(), 3, "line {}", line_no + 1);
                igrid.push(cols[2].parse::<i32>().expect("i32"));
            }
            "MUPARAM" => {
                assert_eq!(cols.len(), 6, "line {}", line_no + 1);
                muparam.push(MuParam {
                    z_val: parse_f64_hex(cols[2]),
                    z_d1x: parse_f64_hex(cols[3]),
                    z_d2x: parse_f64_hex(cols[4]),
                    z_d3x: parse_f64_hex(cols[5]),
                });
            }
            "MBPARAM" => {
                assert_eq!(cols.len(), 12, "line {}", line_no + 1);
                mbparam.push(MbParam {
                    z_val: parse_f64_hex(cols[2]),
                    z_d1x: parse_f64_hex(cols[3]),
                    z_d1y: parse_f64_hex(cols[4]),
                    z_d2x: parse_f64_hex(cols[5]),
                    z_d1xy: parse_f64_hex(cols[6]),
                    z_d2y: parse_f64_hex(cols[7]),
                    z_d3x: parse_f64_hex(cols[8]),
                    z_d2xy: parse_f64_hex(cols[9]),
                    z_d1xy2: parse_f64_hex(cols[10]),
                    z_d3y: parse_f64_hex(cols[11]),
                });
            }
            "BINPAIRS" => {
                assert_eq!(cols.len(), 4, "line {}", line_no + 1);
                binpairs.push((
                    cols[2].parse::<usize>().expect("sx"),
                    cols[3].parse::<usize>().expect("sy"),
                ));
            }
            "REPAIRS" | "INPAIRS" => {
                assert_eq!(cols.len(), 4, "line {}", line_no + 1);
            }
            "SEED" => {
                let idx: usize = cols[2].parse().expect("seed_id");
                let vals: Vec<u64> =
                    cols[3..].iter().map(|s| parse_hex(s)).collect();
                let list = seeds.entry(cols[1]).or_default();
                assert_eq!(list.len(), idx);
                list.push(vals);
            }
            "OP" => {
                let a: usize = cols[3].parse().expect("arg_a");
                let b: Option<usize> = if cols[4] == "-" {
                    None
                } else {
                    Some(cols[4].parse().expect("arg_b"))
                };
                let vals: Vec<u64> =
                    cols[5..].iter().map(|s| parse_hex(s)).collect();
                ops.push((line_no + 1, cols[1], cols[2], a, b, vals));
            }
            "CMP" => {
                assert_eq!(cols.len(), 4, "line {}", line_no + 1);
                cmps.push((line_no + 1, cols[1], cols[2], cols[3]));
            }
            "SUP" => {
                assert_eq!(cols.len(), 5, "line {}", line_no + 1);
                sups.push((
                    line_no + 1,
                    cols[1],
                    cols[2],
                    cols[3],
                    parse_hex(cols[4]),
                ));
            }
            other => panic!(
                "unexpected record tag {other:?} on line {}",
                line_no + 1
            ),
        }
    }

    assert!(
        saw_ver && saw_commit && saw_crmath,
        "missing MESA 26.4.1 header"
    );
    assert!(!ops.is_empty() && !cmps.is_empty() && !sups.is_empty());

    ParsedOracles {
        rgrid,
        igrid,
        muparam,
        mbparam,
        binpairs,
        seeds,
        ops,
        cmps,
        sups,
    }
}

#[derive(Default)]
struct MismatchReport {
    total: usize,
    by_op: std::collections::BTreeMap<String, Vec<String>>,
}

impl MismatchReport {
    fn check_vec(
        &mut self,
        line: usize,
        ty: &str,
        op: &str,
        a: usize,
        b: Option<usize>,
        got: &[f64],
        expected_bits: &[u64],
    ) {
        assert_eq!(
            got.len(),
            expected_bits.len(),
            "lane count mismatch at line {line} ({ty}::{op})"
        );
        for (lane, (&g, &exp_bits)) in got.iter().zip(expected_bits).enumerate()
        {
            let got_bits = g.to_bits();
            if got_bits != exp_bits {
                self.total += 1;
                let entry =
                    self.by_op.entry(format!("{ty}::{op}")).or_default();
                if entry.len() < 4 {
                    entry.push(format!(
                        "L{line} a={a} b={b:?} lane={lane} got={got_bits:#018x}({g:e}) exp={exp_bits:#018x}({:e})",
                        f64::from_bits(exp_bits)
                    ));
                }
            }
        }
    }

    fn record_msg(&mut self, ty: &str, op: &str, msg: String) {
        self.total += 1;
        let entry = self.by_op.entry(format!("{ty}::{op}")).or_default();
        if entry.len() < 4 {
            entry.push(msg);
        }
    }

    fn assert_empty(&self) {
        if self.total > 0 {
            let mut msg = format!(
                "total bit mismatches: {} across {} ops:\n",
                self.total,
                self.by_op.len()
            );
            for (k, vs) in &self.by_op {
                let _ = writeln!(msg, "  {k}: {}", vs.join(" | "));
            }
            panic!("{msg}");
        }
    }
}

fn seed_dual1<const N: usize>(bits: &[u64]) -> DualOrder1<N> {
    assert_eq!(bits.len(), 1 + N);
    let mut d1 = [0.0_f64; N];
    for (dst, &b) in d1.iter_mut().zip(&bits[1..]) {
        *dst = f64::from_bits(b);
    }
    DualOrder1::new(f64::from_bits(bits[0]), d1)
}

fn pack_dual1<const N: usize>(d: DualOrder1<N>) -> Vec<f64> {
    let mut out = Vec::with_capacity(1 + N);
    out.push(d.val);
    out.extend_from_slice(&d.d1);
    out
}

fn seed_order2(bits: &[u64]) -> AutoDiffReal2VarOrder2 {
    assert_eq!(bits.len(), 6);
    AutoDiffReal2VarOrder2 {
        val: f64::from_bits(bits[0]),
        d1val1: f64::from_bits(bits[1]),
        d1val2: f64::from_bits(bits[2]),
        d2val1: f64::from_bits(bits[3]),
        d1val1_d1val2: f64::from_bits(bits[4]),
        d2val2: f64::from_bits(bits[5]),
    }
}

fn pack_order2(d: AutoDiffReal2VarOrder2) -> Vec<f64> {
    vec![
        d.val,
        d.d1val1,
        d.d1val2,
        d.d2val1,
        d.d1val1_d1val2,
        d.d2val2,
    ]
}

fn seed_order3(bits: &[u64]) -> AutoDiffReal2VarOrder3 {
    assert_eq!(bits.len(), 10);
    AutoDiffReal2VarOrder3 {
        val: f64::from_bits(bits[0]),
        d1val1: f64::from_bits(bits[1]),
        d1val2: f64::from_bits(bits[2]),
        d2val1: f64::from_bits(bits[3]),
        d1val1_d1val2: f64::from_bits(bits[4]),
        d2val2: f64::from_bits(bits[5]),
        d3val1: f64::from_bits(bits[6]),
        d2val1_d1val2: f64::from_bits(bits[7]),
        d1val1_d2val2: f64::from_bits(bits[8]),
        d3val2: f64::from_bits(bits[9]),
    }
}

fn pack_order3(d: AutoDiffReal2VarOrder3) -> Vec<f64> {
    vec![
        d.val,
        d.d1val1,
        d.d1val2,
        d.d2val1,
        d.d1val1_d1val2,
        d.d2val2,
        d.d3val1,
        d.d2val1_d1val2,
        d.d1val1_d2val2,
        d.d3val2,
    ]
}

fn verify_support(data: &ParsedOracles<'_>, rep: &mut MismatchReport) -> usize {
    let mut consumed = 0usize;
    for &(line, op, arg_a, arg_b, exp_bits) in &data.sups {
        let got = match op {
            "sgn" => {
                let ir: usize = arg_a.parse().expect("ir");
                black_box(sgn(black_box(data.rgrid[ir])))
            }
            "Heaviside" => {
                let ir: usize = arg_a.parse().expect("ir");
                black_box(heaviside(black_box(data.rgrid[ir])))
            }
            "log_int" => {
                let x: i32 = arg_a.parse().expect("i32");
                black_box(log_int(black_box(x)))
            }
            "int_real_pow" => {
                let x: i32 = arg_a.parse().expect("i32");
                let ir: usize = arg_b.parse().expect("ir");
                black_box(int_real_pow(black_box(x), black_box(data.rgrid[ir])))
            }
            "int_int_pow" => {
                let x: i32 = arg_a.parse().expect("x");
                let y: i32 = arg_b.parse().expect("y");
                black_box(
                    int_int_pow(black_box(x), black_box(y))
                        .expect("valid i**i"),
                )
            }
            "max_int_real" => {
                let x: i32 = arg_a.parse().expect("x");
                let ir: usize = arg_b.parse().expect("ir");
                black_box(max_int_real(black_box(x), black_box(data.rgrid[ir])))
            }
            "min_int_real" => {
                let x: i32 = arg_a.parse().expect("x");
                let ir: usize = arg_b.parse().expect("ir");
                black_box(min_int_real(black_box(x), black_box(data.rgrid[ir])))
            }
            "max_real_int" => {
                let ir: usize = arg_a.parse().expect("ir");
                let y: i32 = arg_b.parse().expect("y");
                black_box(max_real_int(black_box(data.rgrid[ir]), black_box(y)))
            }
            "min_real_int" => {
                let ir: usize = arg_a.parse().expect("ir");
                let y: i32 = arg_b.parse().expect("y");
                black_box(min_real_int(black_box(data.rgrid[ir]), black_box(y)))
            }
            other => panic!("unexpected support op {other:?}"),
        };
        rep.check_vec(line, "support", op, 0, None, &[got], &[exp_bits]);
        consumed += 1;
    }
    assert_eq!(int_int_pow(0, -1), Err(ZeroToNegativePower));
    assert_eq!(int_int_pow(0, i32::MIN), Err(ZeroToNegativePower));
    consumed
}

fn verify_order1<const N: usize>(
    data: &ParsedOracles<'_>,
    tag: &str,
    rep: &mut MismatchReport,
) -> usize {
    let seeds: Vec<DualOrder1<N>> = data.seeds[tag]
        .iter()
        .map(|bits| seed_dual1::<N>(bits))
        .collect();
    let mut consumed = 0usize;

    for &(line, ty, op, a, b, ref expected_bits) in &data.ops {
        if ty != tag {
            continue;
        }
        consumed += 1;
        let x = black_box(seeds[a]);
        let res = match op {
            "unary_minus" => x.neg(),
            "abs" => DualOrder1::abs(x),
            "sqrt" => DualOrder1::sqrt(x),
            "safe_sqrt" => DualOrder1::safe_sqrt(x),
            "sign" => DualOrder1::sign(x),
            "exp" => DualOrder1::exp(x),
            "expm1" => DualOrder1::expm1(x),
            "exp10" => DualOrder1::exp10(x),
            "powm1" => DualOrder1::powm1(x),
            "log" => DualOrder1::log(x),
            "safe_log" => DualOrder1::safe_log(x),
            "log1p" => DualOrder1::log1p(x),
            "log10" => DualOrder1::log10(x),
            "safe_log10" => DualOrder1::safe_log10(x),
            "log2" => DualOrder1::log2(x),
            "sin" => DualOrder1::sin(x),
            "cos" => DualOrder1::cos(x),
            "tan" => DualOrder1::tan(x),
            "sinpi" => DualOrder1::sinpi(x),
            "cospi" => DualOrder1::cospi(x),
            "tanpi" => DualOrder1::tanpi(x),
            "sinh" => DualOrder1::sinh(x),
            "cosh" => DualOrder1::cosh(x),
            "tanh" => DualOrder1::tanh(x),
            "asin" => DualOrder1::asin(x),
            "acos" => DualOrder1::acos(x),
            "atan" => DualOrder1::atan(x),
            "asinpi" => DualOrder1::asinpi(x),
            "acospi" => DualOrder1::acospi(x),
            "atanpi" => DualOrder1::atanpi(x),
            "asinh" => DualOrder1::asinh(x),
            "acosh" => DualOrder1::acosh(x),
            "atanh" => DualOrder1::atanh(x),
            "pow2" => DualOrder1::pow2(x),
            "pow3" => DualOrder1::pow3(x),
            "pow4" => DualOrder1::pow4(x),
            "pow5" => DualOrder1::pow5(x),
            "pow6" => DualOrder1::pow6(x),
            "pow7" => DualOrder1::pow7(x),
            "pow8" => DualOrder1::pow8(x),
            "make_unop" => {
                let p = &data.muparam[b.expect("param")];
                x.make_unary_operator(p.z_val, p.z_d1x)
            }
            "differentiate_1" => x.differentiate(1),
            "differentiate_2" => x.differentiate(2),
            "differentiate_3" => x.differentiate(3),
            "differentiate_4" => x.differentiate(4),
            "add" => x.add(black_box(seeds[b.expect("y")])),
            "sub" => x.sub(black_box(seeds[b.expect("y")])),
            "mul" => x.mul(black_box(seeds[b.expect("y")])),
            "div" => x.div(black_box(seeds[b.expect("y")])),
            "pow" => x.pow(black_box(seeds[b.expect("y")])),
            "max" => x.max(black_box(seeds[b.expect("y")])),
            "min" => x.min(black_box(seeds[b.expect("y")])),
            "dim" => x.dim(black_box(seeds[b.expect("y")])),
            "make_binop" => {
                let (sx, sy) = data.binpairs[a];
                let p = &data.mbparam[b.expect("param")];
                black_box(seeds[sx]).make_binary_operator(
                    black_box(seeds[sy]),
                    p.z_val,
                    p.z_d1x,
                    p.z_d1y,
                )
            }
            "add_self_real" => x.add(black_box(data.rgrid[b.expect("ir")])),
            "add_real_self" => {
                let r = black_box(data.rgrid[a]);
                let sx = black_box(seeds[b.expect("x")]);
                let d = DualOrder1::add_real_self(r, sx);
                assert_eq!(d.val.to_bits(), r.add(sx).val.to_bits());
                d
            }
            "sub_self_real" => x.sub(black_box(data.rgrid[b.expect("ir")])),
            "sub_real_self" => {
                let r = black_box(data.rgrid[a]);
                let sx = black_box(seeds[b.expect("x")]);
                let d = DualOrder1::sub_real_self(r, sx);
                assert_eq!(d.val.to_bits(), r.sub(sx).val.to_bits());
                d
            }
            "mul_self_real" => x.mul(black_box(data.rgrid[b.expect("ir")])),
            "mul_real_self" => {
                let r = black_box(data.rgrid[a]);
                let sx = black_box(seeds[b.expect("x")]);
                let d = DualOrder1::mul_real_self(r, sx);
                assert_eq!(d.val.to_bits(), r.mul(sx).val.to_bits());
                d
            }
            "div_self_real" => x.div(black_box(data.rgrid[b.expect("ir")])),
            "div_real_self" => {
                let r = black_box(data.rgrid[a]);
                let sx = black_box(seeds[b.expect("x")]);
                let d = DualOrder1::div_real_self(r, sx);
                assert_eq!(d.val.to_bits(), r.div(sx).val.to_bits());
                d
            }
            "pow_self_real" => x.powf(black_box(data.rgrid[b.expect("ir")])),
            "pow_real_self" => {
                black_box(seeds[b.expect("x")]).rpow(black_box(data.rgrid[a]))
            }
            "max_self_real" => {
                x.max_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "max_real_self" => DualOrder1::max_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_real" => {
                x.min_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "min_real_self" => DualOrder1::min_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_real" => {
                x.dim_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "dim_real_self" => DualOrder1::dim_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "add_self_int" => {
                x.add_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "add_int_self" => DualOrder1::add_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "sub_self_int" => {
                x.sub_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "sub_int_self" => DualOrder1::sub_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "mul_self_int" => {
                x.mul_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "mul_int_self" => DualOrder1::mul_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "div_self_int" => {
                x.div_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "div_int_self" => DualOrder1::div_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "pow_self_int" => {
                let k = black_box(data.igrid[b.expect("ii")]);
                let p_int = x.pow_self_int(k);
                let p_powi = x.powi(k);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_dual1(p_powi),
                    expected_bits,
                );
                p_int
            }
            "pow_int_self" => DualOrder1::pow_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "max_self_int" => {
                x.max_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "max_int_self" => DualOrder1::max_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_int" => {
                x.min_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "min_int_self" => DualOrder1::min_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_int" => {
                x.dim_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "dim_int_self" => DualOrder1::dim_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "assign_from_self" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_self(x);
                z
            }
            "assign_from_real_dp" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_real_dp(black_box(data.rgrid[a]));
                z
            }
            "assign_from_int" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_int(black_box(data.igrid[a]));
                z
            }
            other => panic!("unexpected order1 op {other:?}"),
        };
        rep.check_vec(line, ty, op, a, b, &pack_dual1(res), expected_bits);
    }

    for &(line, ty, op, bits) in &data.cmps {
        if ty != tag {
            continue;
        }
        consumed += 1;
        let mut got = String::with_capacity(bits.len());
        match op {
            "equal_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x.eq(&y);
                        assert_eq!(b, x.equal_self(&y), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x.eq(&r);
                        assert_eq!(b, x.equal_self_real_dp(r), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        let b = DualOrder1::equal_real_dp_self(r, &x);
                        assert_eq!(b, x.eq(&r), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.equal_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "equal_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::equal_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "neq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        got.push(if x.neq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "neq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        got.push(if x.neq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "neq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::neq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "neq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.neq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "neq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::neq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "greater_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x > y;
                        assert_eq!(
                            b,
                            x.partial_cmp(&y)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x > r;
                        assert_eq!(
                            b,
                            x.partial_cmp(&r)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::greater_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "greater_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.greater_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "greater_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::greater_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "less_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x < y;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &y)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x < r;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &r)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::less_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "less_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.less_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "less_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::less_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "leq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x <= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x <= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::leq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "leq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.leq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "leq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::leq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "geq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x >= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x >= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::geq_real_dp_self(r, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            "geq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.geq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "geq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(if DualOrder1::geq_int_self(k, &x) {
                            '1'
                        } else {
                            '0'
                        });
                    }
                }
            }
            other => panic!("unexpected cmp {other:?}"),
        }
        if got != bits {
            let pos = got
                .bytes()
                .zip(bits.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            rep.record_msg(ty, op, format!("L{line} cmp diff at idx {pos}"));
        }
    }

    consumed
}

fn verify_order2(data: &ParsedOracles<'_>, rep: &mut MismatchReport) -> usize {
    let seeds: Vec<AutoDiffReal2VarOrder2> = data.seeds["2var_o2"]
        .iter()
        .map(|bits| seed_order2(bits))
        .collect();
    let mut consumed = 0usize;

    for &(line, ty, op, a, b, ref expected_bits) in &data.ops {
        if ty != "2var_o2" {
            continue;
        }
        consumed += 1;
        let x = black_box(seeds[a]);
        let res = match op {
            "unary_minus" => {
                let via_ops = Neg::neg(x);
                let via_gen = order2_gen::unary_minus_self(x);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(via_ops),
                    expected_bits,
                );
                via_gen
            }
            "abs" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.abs()),
                    expected_bits,
                );
                order2_gen::abs_self(x)
            }
            "sqrt" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.sqrt()),
                    expected_bits,
                );
                order2_gen::sqrt_self(x)
            }
            "safe_sqrt" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.safe_sqrt()),
                    expected_bits,
                );
                order2_gen::safe_sqrt_self(x)
            }
            "sign" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.sign()),
                    expected_bits,
                );
                order2_gen::sign_self(x)
            }
            "exp" => order2_gen::exp_self(x),
            "expm1" => order2_gen::expm1_self(x),
            "exp10" => order2_gen::exp10_self(x),
            "powm1" => order2_gen::powm1_self(x),
            "log" => order2_gen::log_self(x),
            "safe_log" => order2_gen::safe_log_self(x),
            "log1p" => order2_gen::log1p_self(x),
            "log10" => order2_gen::log10_self(x),
            "safe_log10" => order2_gen::safe_log10_self(x),
            "log2" => order2_gen::log2_self(x),
            "sin" => order2_gen::sin_self(x),
            "cos" => order2_gen::cos_self(x),
            "tan" => order2_gen::tan_self(x),
            "sinpi" => order2_gen::sinpi_self(x),
            "cospi" => order2_gen::cospi_self(x),
            "tanpi" => order2_gen::tanpi_self(x),
            "sinh" => order2_gen::sinh_self(x),
            "cosh" => order2_gen::cosh_self(x),
            "tanh" => order2_gen::tanh_self(x),
            "asin" => order2_gen::asin_self(x),
            "acos" => order2_gen::acos_self(x),
            "atan" => order2_gen::atan_self(x),
            "asinpi" => order2_gen::asinpi_self(x),
            "acospi" => order2_gen::acospi_self(x),
            "atanpi" => order2_gen::atanpi_self(x),
            "asinh" => order2_gen::asinh_self(x),
            "acosh" => order2_gen::acosh_self(x),
            "atanh" => order2_gen::atanh_self(x),
            "pow2" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.pow2()),
                    expected_bits,
                );
                order2_gen::pow2_self(x)
            }
            "pow3" => order2_gen::pow3_self(x),
            "pow4" => order2_gen::pow4_self(x),
            "pow5" => order2_gen::pow5_self(x),
            "pow6" => order2_gen::pow6_self(x),
            "pow7" => order2_gen::pow7_self(x),
            "pow8" => order2_gen::pow8_self(x),
            "make_unop" => {
                let p = &data.muparam[b.expect("param")];
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(
                        x.make_unary_operator(p.z_val, p.z_d1x, p.z_d2x),
                    ),
                    expected_bits,
                );
                order2_gen::make_unary_operator(x, p.z_val, p.z_d1x, p.z_d2x)
            }
            "differentiate_1" => x.differentiate_1(),
            "differentiate_2" => x.differentiate_2(),
            "add" => {
                let y = black_box(seeds[b.expect("y")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(Add::add(x, y)),
                    expected_bits,
                );
                order2_gen::add_self(x, y)
            }
            "sub" => order2_gen::sub_self(x, black_box(seeds[b.expect("y")])),
            "mul" => order2_gen::mul_self(x, black_box(seeds[b.expect("y")])),
            "div" => order2_gen::div_self(x, black_box(seeds[b.expect("y")])),
            "pow" => {
                let y = black_box(seeds[b.expect("y")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.pow(y)),
                    expected_bits,
                );
                order2_gen::pow_self(x, y)
            }
            "max" => x.max(black_box(seeds[b.expect("y")])),
            "min" => x.min(black_box(seeds[b.expect("y")])),
            "dim" => order2_gen::dim_self(x, black_box(seeds[b.expect("y")])),
            "make_binop" => {
                let (sx, sy) = data.binpairs[a];
                let p = &data.mbparam[b.expect("param")];
                order2_gen::make_binary_operator(
                    black_box(seeds[sx]),
                    black_box(seeds[sy]),
                    p.z_val,
                    p.z_d1x,
                    p.z_d1y,
                    p.z_d2x,
                    p.z_d1xy,
                    p.z_d2y,
                )
            }
            "add_self_real" => order2_gen::add_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "add_real_self" => order2_gen::add_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "sub_self_real" => order2_gen::sub_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "sub_real_self" => order2_gen::sub_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "mul_self_real" => order2_gen::mul_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "mul_real_self" => order2_gen::mul_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "div_self_real" => order2_gen::div_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "div_real_self" => order2_gen::div_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "pow_self_real" => {
                let r = black_box(data.rgrid[b.expect("ir")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.powf(r)),
                    expected_bits,
                );
                order2_gen::pow_self_real(x, r)
            }
            "pow_real_self" => order2_gen::pow_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "max_self_real" => {
                x.max_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "max_real_self" => AutoDiffReal2VarOrder2::max_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_real" => {
                x.min_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "min_real_self" => AutoDiffReal2VarOrder2::min_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_real" => order2_gen::dim_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "dim_real_self" => order2_gen::dim_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "add_self_int" => {
                x.add_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "add_int_self" => AutoDiffReal2VarOrder2::add_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "sub_self_int" => {
                x.sub_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "sub_int_self" => AutoDiffReal2VarOrder2::sub_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "mul_self_int" => {
                x.mul_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "mul_int_self" => AutoDiffReal2VarOrder2::mul_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "div_self_int" => {
                x.div_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "div_int_self" => AutoDiffReal2VarOrder2::div_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "pow_self_int" => {
                let k = black_box(data.igrid[b.expect("ii")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order2(x.powi(k)),
                    expected_bits,
                );
                x.pow_self_int(k)
            }
            "pow_int_self" => AutoDiffReal2VarOrder2::pow_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "max_self_int" => {
                x.max_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "max_int_self" => AutoDiffReal2VarOrder2::max_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_int" => {
                x.min_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "min_int_self" => AutoDiffReal2VarOrder2::min_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_int" => {
                x.dim_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "dim_int_self" => AutoDiffReal2VarOrder2::dim_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "assign_from_self" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_self(x);
                z
            }
            "assign_from_real_dp" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_real_dp(black_box(data.rgrid[a]));
                z
            }
            "assign_from_int" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_int(black_box(data.igrid[a]));
                z
            }
            other => panic!("unexpected order2 op {other:?}"),
        };
        rep.check_vec(line, ty, op, a, b, &pack_order2(res), expected_bits);
    }

    for &(line, ty, op, bits) in &data.cmps {
        if ty != "2var_o2" {
            continue;
        }
        consumed += 1;
        let mut got = String::with_capacity(bits.len());
        match op {
            "equal_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x.eq(&y);
                        assert_eq!(b, x.equal_self(&y), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x.eq(&r);
                        assert_eq!(b, x.equal_self_real_dp(r), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::equal_real_dp_self(r, &x)
                            {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "equal_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.equal_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "equal_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::equal_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "neq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        got.push(if x.neq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "neq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        got.push(if x.neq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "neq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::neq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "neq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.neq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "neq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::neq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "greater_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x > y;
                        assert_eq!(
                            b,
                            x.partial_cmp(&y)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x > r;
                        assert_eq!(
                            b,
                            x.partial_cmp(&r)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::greater_real_dp_self(
                                r, &x,
                            ) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "greater_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.greater_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "greater_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::greater_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "less_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x < y;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &y)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x < r;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &r)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::less_real_dp_self(r, &x)
                            {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "less_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.less_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "less_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::less_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "leq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x <= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x <= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::leq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "leq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.leq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "leq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::leq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "geq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x >= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x >= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::geq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "geq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.geq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "geq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder2::geq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            other => panic!("unexpected cmp {other:?}"),
        }
        if got != bits {
            let pos = got
                .bytes()
                .zip(bits.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            rep.record_msg(ty, op, format!("L{line} cmp diff at idx {pos}"));
        }
    }

    consumed
}

fn verify_order3(data: &ParsedOracles<'_>, rep: &mut MismatchReport) -> usize {
    let seeds: Vec<AutoDiffReal2VarOrder3> = data.seeds["2var_o3"]
        .iter()
        .map(|bits| seed_order3(bits))
        .collect();
    let mut consumed = 0usize;

    for &(line, ty, op, a, b, ref expected_bits) in &data.ops {
        if ty != "2var_o3" {
            continue;
        }
        consumed += 1;
        let x = black_box(seeds[a]);
        let res = match op {
            "unary_minus" => {
                let via_ops = Neg::neg(x);
                let via_gen = order3_gen::unary_minus_self(x);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(via_ops),
                    expected_bits,
                );
                via_gen
            }
            "abs" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.abs()),
                    expected_bits,
                );
                order3_gen::abs_self(x)
            }
            "sqrt" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.sqrt()),
                    expected_bits,
                );
                order3_gen::sqrt_self(x)
            }
            "safe_sqrt" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.safe_sqrt()),
                    expected_bits,
                );
                order3_gen::safe_sqrt_self(x)
            }
            "sign" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.sign()),
                    expected_bits,
                );
                order3_gen::sign_self(x)
            }
            "exp" => order3_gen::exp_self(x),
            "expm1" => order3_gen::expm1_self(x),
            "exp10" => order3_gen::exp10_self(x),
            "powm1" => order3_gen::powm1_self(x),
            "log" => order3_gen::log_self(x),
            "safe_log" => order3_gen::safe_log_self(x),
            "log1p" => order3_gen::log1p_self(x),
            "log10" => order3_gen::log10_self(x),
            "safe_log10" => order3_gen::safe_log10_self(x),
            "log2" => order3_gen::log2_self(x),
            "sin" => order3_gen::sin_self(x),
            "cos" => order3_gen::cos_self(x),
            "tan" => order3_gen::tan_self(x),
            "sinpi" => order3_gen::sinpi_self(x),
            "cospi" => order3_gen::cospi_self(x),
            "tanpi" => order3_gen::tanpi_self(x),
            "sinh" => order3_gen::sinh_self(x),
            "cosh" => order3_gen::cosh_self(x),
            "tanh" => order3_gen::tanh_self(x),
            "asin" => order3_gen::asin_self(x),
            "acos" => order3_gen::acos_self(x),
            "atan" => order3_gen::atan_self(x),
            "asinpi" => order3_gen::asinpi_self(x),
            "acospi" => order3_gen::acospi_self(x),
            "atanpi" => order3_gen::atanpi_self(x),
            "asinh" => order3_gen::asinh_self(x),
            "acosh" => order3_gen::acosh_self(x),
            "atanh" => order3_gen::atanh_self(x),
            "pow2" => {
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.pow2()),
                    expected_bits,
                );
                order3_gen::pow2_self(x)
            }
            "pow3" => order3_gen::pow3_self(x),
            "pow4" => order3_gen::pow4_self(x),
            "pow5" => order3_gen::pow5_self(x),
            "pow6" => order3_gen::pow6_self(x),
            "pow7" => order3_gen::pow7_self(x),
            "pow8" => order3_gen::pow8_self(x),
            "make_unop" => {
                let p = &data.muparam[b.expect("param")];
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.make_unary_operator(
                        p.z_val, p.z_d1x, p.z_d2x, p.z_d3x,
                    )),
                    expected_bits,
                );
                order3_gen::make_unary_operator(
                    x, p.z_val, p.z_d1x, p.z_d2x, p.z_d3x,
                )
            }
            "differentiate_1" => x.differentiate_1(),
            "differentiate_2" => x.differentiate_2(),
            "add" => {
                let y = black_box(seeds[b.expect("y")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(Add::add(x, y)),
                    expected_bits,
                );
                order3_gen::add_self(x, y)
            }
            "sub" => order3_gen::sub_self(x, black_box(seeds[b.expect("y")])),
            "mul" => order3_gen::mul_self(x, black_box(seeds[b.expect("y")])),
            "div" => order3_gen::div_self(x, black_box(seeds[b.expect("y")])),
            "pow" => {
                let y = black_box(seeds[b.expect("y")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.pow(y)),
                    expected_bits,
                );
                order3_gen::pow_self(x, y)
            }
            "max" => x.max(black_box(seeds[b.expect("y")])),
            "min" => x.min(black_box(seeds[b.expect("y")])),
            "dim" => order3_gen::dim_self(x, black_box(seeds[b.expect("y")])),
            "make_binop" => {
                let (sx, sy) = data.binpairs[a];
                let p = &data.mbparam[b.expect("param")];
                order3_gen::make_binary_operator(
                    black_box(seeds[sx]),
                    black_box(seeds[sy]),
                    p.z_val,
                    p.z_d1x,
                    p.z_d1y,
                    p.z_d2x,
                    p.z_d1xy,
                    p.z_d2y,
                    p.z_d3x,
                    p.z_d2xy,
                    p.z_d1xy2,
                    p.z_d3y,
                )
            }
            "add_self_real" => order3_gen::add_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "add_real_self" => order3_gen::add_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "sub_self_real" => order3_gen::sub_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "sub_real_self" => order3_gen::sub_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "mul_self_real" => order3_gen::mul_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "mul_real_self" => order3_gen::mul_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "div_self_real" => order3_gen::div_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "div_real_self" => order3_gen::div_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "pow_self_real" => {
                let r = black_box(data.rgrid[b.expect("ir")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.powf(r)),
                    expected_bits,
                );
                order3_gen::pow_self_real(x, r)
            }
            "pow_real_self" => order3_gen::pow_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "max_self_real" => {
                x.max_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "max_real_self" => AutoDiffReal2VarOrder3::max_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_real" => {
                x.min_scalar(black_box(data.rgrid[b.expect("ir")]))
            }
            "min_real_self" => AutoDiffReal2VarOrder3::min_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_real" => order3_gen::dim_self_real(
                x,
                black_box(data.rgrid[b.expect("ir")]),
            ),
            "dim_real_self" => order3_gen::dim_real_self(
                black_box(data.rgrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "add_self_int" => {
                x.add_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "add_int_self" => AutoDiffReal2VarOrder3::add_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "sub_self_int" => {
                x.sub_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "sub_int_self" => AutoDiffReal2VarOrder3::sub_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "mul_self_int" => {
                x.mul_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "mul_int_self" => AutoDiffReal2VarOrder3::mul_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "div_self_int" => {
                x.div_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "div_int_self" => AutoDiffReal2VarOrder3::div_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "pow_self_int" => {
                let k = black_box(data.igrid[b.expect("ii")]);
                rep.check_vec(
                    line,
                    ty,
                    op,
                    a,
                    b,
                    &pack_order3(x.powi(k)),
                    expected_bits,
                );
                x.pow_self_int(k)
            }
            "pow_int_self" => AutoDiffReal2VarOrder3::pow_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "max_self_int" => {
                x.max_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "max_int_self" => AutoDiffReal2VarOrder3::max_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "min_self_int" => {
                x.min_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "min_int_self" => AutoDiffReal2VarOrder3::min_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "dim_self_int" => {
                x.dim_self_int(black_box(data.igrid[b.expect("ii")]))
            }
            "dim_int_self" => AutoDiffReal2VarOrder3::dim_int_self(
                black_box(data.igrid[a]),
                black_box(seeds[b.expect("x")]),
            ),
            "assign_from_self" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_self(x);
                z
            }
            "assign_from_real_dp" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_real_dp(black_box(data.rgrid[a]));
                z
            }
            "assign_from_int" => {
                let mut z = black_box(*seeds.last().expect("dirty"));
                z.assign_from_int(black_box(data.igrid[a]));
                z
            }
            other => panic!("unexpected order3 op {other:?}"),
        };
        rep.check_vec(line, ty, op, a, b, &pack_order3(res), expected_bits);
    }

    for &(line, ty, op, bits) in &data.cmps {
        if ty != "2var_o3" {
            continue;
        }
        consumed += 1;
        let mut got = String::with_capacity(bits.len());
        match op {
            "equal_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x.eq(&y);
                        assert_eq!(b, x.equal_self(&y), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x.eq(&r);
                        assert_eq!(b, x.equal_self_real_dp(r), "line {line}");
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "equal_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::equal_real_dp_self(r, &x)
                            {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "equal_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.equal_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "equal_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::equal_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "neq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        got.push(if x.neq_self(&y) { '1' } else { '0' });
                    }
                }
            }
            "neq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        got.push(if x.neq_self_real_dp(r) { '1' } else { '0' });
                    }
                }
            }
            "neq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::neq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "neq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.neq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "neq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::neq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "greater_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x > y;
                        assert_eq!(
                            b,
                            x.partial_cmp(&y)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x > r;
                        assert_eq!(
                            b,
                            x.partial_cmp(&r)
                                == Some(std::cmp::Ordering::Greater)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "greater_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::greater_real_dp_self(
                                r, &x,
                            ) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "greater_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.greater_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "greater_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::greater_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "less_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x < y;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &y)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x < r;
                        assert_eq!(
                            b,
                            PartialOrd::partial_cmp(&x, &r)
                                == Some(std::cmp::Ordering::Less)
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "less_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::less_real_dp_self(r, &x)
                            {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "less_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.less_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "less_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::less_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "leq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x <= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x <= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Less
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "leq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::leq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "leq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.leq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "leq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::leq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "geq_self" => {
                for &x in &seeds {
                    for &y in &seeds {
                        let b = x >= y;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &y),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_self_real" => {
                for &x in &seeds {
                    for &r in &data.rgrid {
                        let b = x >= r;
                        assert_eq!(
                            b,
                            matches!(
                                PartialOrd::partial_cmp(&x, &r),
                                Some(
                                    std::cmp::Ordering::Greater
                                        | std::cmp::Ordering::Equal
                                )
                            )
                        );
                        got.push(if b { '1' } else { '0' });
                    }
                }
            }
            "geq_real_self" => {
                for &r in &data.rgrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::geq_real_dp_self(r, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            "geq_self_int" => {
                for &x in &seeds {
                    for &k in &data.igrid {
                        got.push(if x.geq_self_int(k) { '1' } else { '0' });
                    }
                }
            }
            "geq_int_self" => {
                for &k in &data.igrid {
                    for &x in &seeds {
                        got.push(
                            if AutoDiffReal2VarOrder3::geq_int_self(k, &x) {
                                '1'
                            } else {
                                '0'
                            },
                        );
                    }
                }
            }
            other => panic!("unexpected cmp {other:?}"),
        }
        if got != bits {
            let pos = got
                .bytes()
                .zip(bits.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            rep.record_msg(ty, op, format!("L{line} cmp diff at idx {pos}"));
        }
    }

    consumed
}

#[test]
fn mesa_26_4_1_auto_diff_r2_bit_exact_oracle() {
    let data = parse_oracle_tsv(ORACLE_TSV);
    let mut rep = MismatchReport::default();
    let mut consumed = 0usize;
    consumed += verify_support(&data, &mut rep);
    consumed += verify_order1::<1>(&data, "1var_o1", &mut rep);
    consumed += verify_order1::<2>(&data, "2var_o1", &mut rep);
    consumed += verify_order1::<4>(&data, "4var_o1", &mut rep);
    consumed += verify_order1::<15>(&data, "15var_o1", &mut rep);
    consumed += verify_order1::<33>(&data, "star_o1", &mut rep);
    consumed += verify_order2(&data, &mut rep);
    consumed += verify_order3(&data, &mut rep);

    let expected_total = data.sups.len() + data.ops.len() + data.cmps.len();
    assert_eq!(
        consumed, expected_total,
        "every TSV oracle row must be consumed ({consumed} != {expected_total})"
    );
    rep.assert_empty();
}
