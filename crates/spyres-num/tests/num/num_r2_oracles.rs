// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`to_bits()`, zero tolerance) Round-2-A oracle parity suite for
//! `spyres-num` against compiled MESA `26.4.1` `libnum.a`
//! (`benchmarks/fortran_mesa/num_r2_oracles/mesa_26_4_1_num_r2_oracles.tsv`).

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]

use std::collections::VecDeque;
use std::ops::{Add, Div, Mul, Sub};

use spyres_autodiff::AutoDiffRealStarOrder1;
use spyres_math::{
    exp, f_div_mesa, f_mul_mesa, f_sub_mesa, with_numerics_mode, NumericsMode,
    Quad,
};
use spyres_mtx::SparseFormat;
use spyres_num::accurate_sum::{
    add_accurate_real_num_rev, mult_real_acc, neumaier_sum_qp,
    num_greater_than_acc, num_less_than_acc, set_num_accurate_real,
    AccurateReal,
};
use spyres_num::accurate_sum_order1::{neumaier_sum, AccurateAdr};
use spyres_num::dense_output::{cdopri, contd8, contro3, contro4};
use spyres_num::mod_bobyqa::{
    altmov, bobyqa_port, bobyqa_workspace_len, bobyqb, do_bobyqa, prelim,
    rescue, trsbox, Layout as BobyqaLayout,
};
use spyres_num::mod_dc_decsol::{
    decomc, decomr, decsol_done, decsolc_done, estrad, slvrad, slvrod,
    BlockArgs, Decsolc, Decsolcs, Decsols, EstradScalars, HairerDims,
    SparseArgs,
};
use spyres_num::mod_dop853::{do_dop853, dp86co, Dp86Params, InterpY};
use spyres_num::mod_dopri5::{contd5, do_dopri5, dopcor, DopcorParams};
use spyres_num::mod_newton::{
    default_bdomain, default_force_another_iter, default_inspect_b,
    default_set_primaries, default_set_secondaries, default_size_b,
    default_size_equ, default_xdomain, do_newton, do_newton_wrapper,
    get_newton_work_sizes, newton_work_sizes, Decsol, DecsolBlk, NewtonArgs,
    NewtonProcs, WrapperArgs, LAPACK,
};
use spyres_num::mod_random::r8_uniform_01;
use spyres_num::mod_rosenbrock::{
    calculate_work_sizes, do_rodas, do_rodas3, do_rodas4, do_rodasp, do_ros2,
    do_ros3p, do_ros3pl, do_rose2, isolve, rodas3, rodas4, rodasp, ros2, ros3p,
    ros3pl, roscor, rose2, RodasBlk, RodasSetup, RosArrays, RosParams,
    RosProcs, RosStats,
};
use spyres_num::mod_simplex::{
    do_simplex, nm_simplex_entry, simplex_info_str, SimplexSetup,
};
use spyres_num::newuoa::{biglag, newuob, trsapp, Layout as NewuoaLayout};
use spyres_num::num_def::{
    BANDED_MATRIX_TYPE, BLOCK_TRIDIAG_DBLE_MATRIX_TYPE, I_NUM_JACOBIANS,
    I_NUM_SOLVES, R_TOL_MAX_RESIDUAL, R_TOL_RESIDUAL_NORM, SQUARE_MATRIX_TYPE,
};
use spyres_num::num_lib_port::{
    i4_uniform, integrate as port_integrate, linear_interp, perm_uniform,
    simp38, two_piece_linear_coeffs,
};
use spyres_num::qsort::{sortp_dp, sortp_string, sortp_string_index};
use spyres_num::root::{do_safe_root, safe_root, safe_root_with_guess};
use spyres_num::ros_coeffs::{
    rodas3_coeffs, rodas4_coeffs, rodasp_coeffs, ros2_coeffs, ros3p_coeffs,
    ros3pl_coeffs, rose2_coeffs,
};
use spyres_num::search::{binary_search_sg, qsort_index, qsort_string_index};
use spyres_num::solout_root::{do_solout_brackets, do_solout_root};
use spyres_num::NumError;

const TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/num_r2_oracles/mesa_26_4_1_num_r2_oracles.tsv"
);

#[derive(Clone, Debug)]
struct Row {
    section: String,
    case_id: String,
    payload: String,
}

struct OracleFeed {
    rows: VecDeque<Row>,
    consumed: usize,
}

impl OracleFeed {
    fn parse() -> Self {
        let mut rows = VecDeque::new();
        let mut declared_count: Option<usize> = None;
        for (idx, raw) in TSV.lines().enumerate() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# record_count=") {
                declared_count = Some(
                    rest.trim()
                        .parse::<usize>()
                        .expect("invalid # record_count"),
                );
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let mut parts = line.splitn(3, '\t');
            let section = parts
                .next()
                .unwrap_or_else(|| panic!("line {}: missing section", idx + 1));
            let case_id = parts
                .next()
                .unwrap_or_else(|| panic!("line {}: missing case_id", idx + 1));
            let payload = parts.next().unwrap_or("");
            rows.push_back(Row {
                section: section.to_owned(),
                case_id: case_id.to_owned(),
                payload: payload.to_owned(),
            });
        }
        assert_eq!(
            declared_count,
            Some(rows.len()),
            "TSV # record_count mismatch"
        );
        Self { rows, consumed: 0 }
    }

    fn parse_sections(sections: &[&str]) -> Self {
        let mut all = Self::parse();
        let rows = all
            .rows
            .drain(..)
            .filter(|r| sections.contains(&r.section.as_str()))
            .collect();
        Self { rows, consumed: 0 }
    }

    fn next(&mut self, section: &str, case_id: &str) -> Vec<String> {
        let row = self.rows.pop_front().unwrap_or_else(|| {
            panic!("TSV exhausted expecting {section}/{case_id}")
        });
        assert_eq!(
            (row.section.as_str(), row.case_id.as_str()),
            (section, case_id),
            "row order mismatch at consumed={}",
            self.consumed
        );
        self.consumed += 1;
        row.payload.split_whitespace().map(str::to_owned).collect()
    }

    fn next_raw(&mut self, section: &str, case_id: &str) -> String {
        let row = self.rows.pop_front().unwrap_or_else(|| {
            panic!("TSV exhausted expecting {section}/{case_id}")
        });
        assert_eq!(
            (row.section.as_str(), row.case_id.as_str()),
            (section, case_id),
            "row order mismatch at consumed={}",
            self.consumed
        );
        self.consumed += 1;
        row.payload
    }

    fn assert_exhausted(self) {
        assert!(
            self.rows.is_empty(),
            "{} unconsumed TSV rows remaining, first={:?}",
            self.rows.len(),
            self.rows.front()
        );
    }
}

fn hex64(s: &str) -> u64 {
    assert_eq!(s.len(), 16, "expected 16-char hex64, got {s:?}");
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("hex64 {s}: {e}"))
}

fn hex32(s: &str) -> u32 {
    assert_eq!(s.len(), 8, "expected 8-char hex32, got {s:?}");
    u32::from_str_radix(s, 16).unwrap_or_else(|e| panic!("hex32 {s}: {e}"))
}

fn hex128(s: &str) -> u128 {
    assert_eq!(s.len(), 32, "expected 32-char hex128, got {s:?}");
    u128::from_str_radix(s, 16).unwrap_or_else(|e| panic!("hex128 {s}: {e}"))
}

fn quad_from_hex(s: &str) -> Quad {
    Quad::from_bits(hex128(s))
}

fn f64_from_hex(s: &str) -> f64 {
    f64::from_bits(hex64(s))
}

fn f32_from_hex(s: &str) -> f32 {
    f32::from_bits(hex32(s))
}

fn parse_i32(s: &str) -> i32 {
    s.parse::<i32>().unwrap_or_else(|e| panic!("i32 {s}: {e}"))
}

fn adr_from_tokens(toks: &[String]) -> AutoDiffRealStarOrder1 {
    assert!(toks.len() >= 34);
    let val = f64_from_hex(&toks[0]);
    let mut d1 = [0.0_f64; 33];
    for (k, slot) in d1.iter_mut().enumerate() {
        *slot = f64_from_hex(&toks[1 + k]);
    }
    let mut adr = AutoDiffRealStarOrder1::constant(val);
    adr.d1 = d1;
    adr
}

#[allow(clippy::large_types_passed_by_value)]
fn assert_adr_bits(actual: AutoDiffRealStarOrder1, toks: &[String], ctx: &str) {
    assert!(toks.len() >= 34);
    assert_eq!(
        actual.val.to_bits(),
        hex64(&toks[0]),
        "{ctx} val: got {:016X} want {}",
        actual.val.to_bits(),
        toks[0]
    );
    for (k, &d) in actual.d1.iter().enumerate() {
        assert_eq!(
            d.to_bits(),
            hex64(&toks[1 + k]),
            "{ctx} d1[{k}]: got {:016X} want {}",
            d.to_bits(),
            toks[1 + k]
        );
    }
}

fn g_det(i: i32) -> f64 {
    f64::from((37 * i + 11).rem_euclid(101)) / 101.0 - 0.5
}

fn verify_acc_sum(feed: &mut OracleFeed) {
    let qself = feed.next("QUAD_SELF", "endian");
    assert_eq!(Quad::from(1.0_f64).to_bits(), hex128(&qself[0]));
    assert_eq!(Quad::from(-2.5_f64).to_bits(), hex128(&qself[1]));
    assert_eq!(Quad::from(0.0_f64).to_bits(), hex128(&qself[2]));
    assert_eq!(Quad::from(-0.0_f64).to_bits(), hex128(&qself[3]));

    for i in 1..=5 {
        let base = feed.next("ACC_SUM", &format!("base_{i}"));
        let a1 = AccurateReal {
            sum: quad_from_hex(&base[0]),
            compensator: quad_from_hex(&base[1]),
        };
        let a2 = AccurateReal {
            sum: quad_from_hex(&base[2]),
            compensator: quad_from_hex(&base[3]),
        };
        let qn = quad_from_hex(&base[4]);

        let r_from = AccurateReal::from_quad(qn);
        assert_eq!(r_from.sum.to_bits(), hex128(&base[5]), "base_{i} r.sum");
        assert_eq!(
            r_from.compensator.to_bits(),
            hex128(&base[6]),
            "base_{i} r.comp"
        );
        assert_eq!(
            set_num_accurate_real(a1).to_bits(),
            hex128(&base[7]),
            "base_{i} set_num"
        );
        assert_eq!(
            AccurateReal::value(a1).to_bits(),
            hex128(&base[8]),
            "base_{i} val"
        );

        let nt = feed.next("ACC_SUM", &format!("neumaier_{i}"));
        let mut s = a1.sum;
        let mut c = a1.compensator;
        neumaier_sum_qp(&mut s, &mut c, qn);
        assert_eq!(s.to_bits(), hex128(&nt[3]), "neumaier_{i} sum");
        assert_eq!(c.to_bits(), hex128(&nt[4]), "neumaier_{i} comp");

        let add_aa = feed.next("ACC_SUM", &format!("add_aa_{i}"));
        let r = a1.add(a2);
        assert_eq!(r.sum.to_bits(), hex128(&add_aa[4]), "add_aa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&add_aa[5]),
            "add_aa_{i} comp"
        );

        let add_aq = feed.next("ACC_SUM", &format!("add_aq_{i}"));
        let r = a1.add(qn);
        assert_eq!(r.sum.to_bits(), hex128(&add_aq[3]), "add_aq_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&add_aq[4]),
            "add_aq_{i} comp"
        );

        let add_qa = feed.next("ACC_SUM", &format!("add_qa_{i}"));
        let r = add_accurate_real_num_rev(qn, a1);
        assert_eq!(r.sum.to_bits(), hex128(&add_qa[3]), "add_qa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&add_qa[4]),
            "add_qa_{i} comp"
        );

        let sub_aa = feed.next("ACC_SUM", &format!("sub_aa_{i}"));
        let r = a1.sub(a2);
        assert_eq!(r.sum.to_bits(), hex128(&sub_aa[4]), "sub_aa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&sub_aa[5]),
            "sub_aa_{i} comp"
        );

        let sub_aq = feed.next("ACC_SUM", &format!("sub_aq_{i}"));
        let r = a1.sub(qn);
        assert_eq!(r.sum.to_bits(), hex128(&sub_aq[3]), "sub_aq_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&sub_aq[4]),
            "sub_aq_{i} comp"
        );

        let sub_qa = feed.next("ACC_SUM", &format!("sub_qa_{i}"));
        let r = AccurateReal::rsub(a1, qn);
        assert_eq!(r.sum.to_bits(), hex128(&sub_qa[3]), "sub_qa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&sub_qa[4]),
            "sub_qa_{i} comp"
        );

        let mul_aa = feed.next("ACC_SUM", &format!("mul_aa_{i}"));
        let r = a1.mul(a2);
        assert_eq!(r.sum.to_bits(), hex128(&mul_aa[4]), "mul_aa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&mul_aa[5]),
            "mul_aa_{i} comp"
        );

        let mul_aq = feed.next("ACC_SUM", &format!("mul_aq_{i}"));
        let r = a1.mul(qn);
        assert_eq!(r.sum.to_bits(), hex128(&mul_aq[3]), "mul_aq_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&mul_aq[4]),
            "mul_aq_{i} comp"
        );

        let mul_qa = feed.next("ACC_SUM", &format!("mul_qa_{i}"));
        let r = mult_real_acc(qn, a1);
        assert_eq!(r.sum.to_bits(), hex128(&mul_qa[3]), "mul_qa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&mul_qa[4]),
            "mul_qa_{i} comp"
        );

        let div_aa = feed.next("ACC_SUM", &format!("div_aa_{i}"));
        let r = a1.div(a2);
        assert_eq!(r.sum.to_bits(), hex128(&div_aa[4]), "div_aa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&div_aa[5]),
            "div_aa_{i} comp"
        );

        let div_aq = feed.next("ACC_SUM", &format!("div_aq_{i}"));
        let r = a1.div(qn);
        assert_eq!(r.sum.to_bits(), hex128(&div_aq[3]), "div_aq_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&div_aq[4]),
            "div_aq_{i} comp"
        );

        let div_qa = feed.next("ACC_SUM", &format!("div_qa_{i}"));
        let r = AccurateReal::rdiv(a1, qn);
        assert_eq!(r.sum.to_bits(), hex128(&div_qa[3]), "div_qa_{i} sum");
        assert_eq!(
            r.compensator.to_bits(),
            hex128(&div_qa[4]),
            "div_qa_{i} comp"
        );

        let cmp = feed.next("ACC_SUM", &format!("cmp_flags_{i}"));
        assert_eq!(AccurateReal::lt(a1, qn), cmp[3] == "1", "cmp lt {i}");
        assert_eq!(num_less_than_acc(qn, a1), cmp[4] == "1", "cmp num_lt {i}");
        assert_eq!(AccurateReal::gt(a1, qn), cmp[5] == "1", "cmp gt {i}");
        assert_eq!(
            num_greater_than_acc(qn, a1),
            cmp[6] == "1",
            "cmp num_gt {i}"
        );
    }
}

fn verify_acc_adr(feed: &mut OracleFeed) {
    for i in 1..=4 {
        let base = feed.next("ACC_ADR", &format!("in_set_val_{i}"));
        let d1 = adr_from_tokens(&base[0..34]);
        let d2 = adr_from_tokens(&base[34..68]);
        let d3 = adr_from_tokens(&base[68..102]);
        let d4 = adr_from_tokens(&base[102..136]);
        let rdp = f64_from_hex(&base[136]);
        let a1 = AccurateAdr {
            sum: d1,
            compensator: d2,
        };
        let a2 = AccurateAdr {
            sum: d3,
            compensator: d4,
        };

        let r_set = AccurateAdr::set_acc_adr(d3);
        assert_adr_bits(r_set.sum, &base[137..171], "set_acc_adr sum");
        assert_adr_bits(r_set.compensator, &base[171..205], "set_acc_adr comp");
        assert_adr_bits(
            AccurateAdr::set_adr_acc(a1),
            &base[205..239],
            "set_adr_acc",
        );
        assert_adr_bits(AccurateAdr::value(a1), &base[239..273], "value");

        let nt = feed.next("ACC_ADR", &format!("neumaier_{i}"));
        let mut s = d1;
        let mut c = d2;
        neumaier_sum(&mut s, &mut c, d3);
        assert_adr_bits(s, &nt[0..34], "neumaier sum");
        assert_adr_bits(c, &nt[34..68], "neumaier comp");

        let add_aa = feed.next("ACC_ADR", &format!("add_aa_{i}"));
        let r = a1.add(a2);
        assert_adr_bits(r.sum, &add_aa[0..34], "add_aa sum");
        assert_adr_bits(r.compensator, &add_aa[34..68], "add_aa comp");

        let add_ad = feed.next("ACC_ADR", &format!("add_ad_{i}"));
        let r = a1.add(d3);
        assert_adr_bits(r.sum, &add_ad[0..34], "add_ad sum");
        assert_adr_bits(r.compensator, &add_ad[34..68], "add_ad comp");

        let add_da = feed.next("ACC_ADR", &format!("add_da_{i}"));
        let r = AccurateAdr::add_adr_acc(a1, d3);
        assert_adr_bits(r.sum, &add_da[0..34], "add_da sum");
        assert_adr_bits(r.compensator, &add_da[34..68], "add_da comp");

        let sub_aa = feed.next("ACC_ADR", &format!("sub_aa_{i}"));
        let r = a1.sub(a2);
        assert_adr_bits(r.sum, &sub_aa[0..34], "sub_aa sum");
        assert_adr_bits(r.compensator, &sub_aa[34..68], "sub_aa comp");

        let sub_ad = feed.next("ACC_ADR", &format!("sub_ad_{i}"));
        let r = a1.sub(d3);
        assert_adr_bits(r.sum, &sub_ad[0..34], "sub_ad sum");
        assert_adr_bits(r.compensator, &sub_ad[34..68], "sub_ad comp");

        let sub_da = feed.next("ACC_ADR", &format!("sub_da_{i}"));
        let r = AccurateAdr::sub_adr_acc(a1, d3);
        assert_adr_bits(r.sum, &sub_da[0..34], "sub_da sum");
        assert_adr_bits(r.compensator, &sub_da[34..68], "sub_da comp");

        let mul_aa = feed.next("ACC_ADR", &format!("mul_aa_{i}"));
        let r = a1.mul(a2);
        assert_adr_bits(r.sum, &mul_aa[0..34], "mul_aa sum");
        assert_adr_bits(r.compensator, &mul_aa[34..68], "mul_aa comp");

        let mul_ad = feed.next("ACC_ADR", &format!("mul_ad_{i}"));
        let r = a1.mul(d3);
        assert_adr_bits(r.sum, &mul_ad[0..34], "mul_ad sum");
        assert_adr_bits(r.compensator, &mul_ad[34..68], "mul_ad comp");

        let mul_da = feed.next("ACC_ADR", &format!("mul_da_{i}"));
        let r = AccurateAdr::mult_adr_acc(a1, d3);
        assert_adr_bits(r.sum, &mul_da[0..34], "mul_da sum");
        assert_adr_bits(r.compensator, &mul_da[34..68], "mul_da comp");

        let mul_ar = feed.next("ACC_ADR", &format!("mul_ar_{i}"));
        let r = AccurateAdr::mult_acc_rdp(a1, rdp);
        assert_adr_bits(r.sum, &mul_ar[0..34], "mul_ar sum");
        assert_adr_bits(r.compensator, &mul_ar[34..68], "mul_ar comp");

        let mul_ra = feed.next("ACC_ADR", &format!("mul_ra_{i}"));
        let r = AccurateAdr::mult_rdp_acc(a1, rdp);
        assert_adr_bits(r.sum, &mul_ra[0..34], "mul_ra sum");
        assert_adr_bits(r.compensator, &mul_ra[34..68], "mul_ra comp");

        let div_aa = feed.next("ACC_ADR", &format!("div_aa_{i}"));
        let r = a1.div(a2);
        assert_adr_bits(r.sum, &div_aa[0..34], "div_aa sum");
        assert_adr_bits(r.compensator, &div_aa[34..68], "div_aa comp");

        let div_ad = feed.next("ACC_ADR", &format!("div_ad_{i}"));
        let r = a1.div(d3);
        assert_adr_bits(r.sum, &div_ad[0..34], "div_ad sum");
        assert_adr_bits(r.compensator, &div_ad[34..68], "div_ad comp");

        let div_da = feed.next("ACC_ADR", &format!("div_da_{i}"));
        let r = AccurateAdr::div_adr_acc(a1, d3);
        assert_adr_bits(r.sum, &div_da[0..34], "div_da sum");
        assert_adr_bits(r.compensator, &div_da[34..68], "div_da comp");

        let div_ar = feed.next("ACC_ADR", &format!("div_ar_{i}"));
        let r = a1.div(rdp);
        assert_adr_bits(r.sum, &div_ar[0..34], "div_ar sum");
        assert_adr_bits(r.compensator, &div_ar[34..68], "div_ar comp");

        let div_ra = feed.next("ACC_ADR", &format!("div_ra_{i}"));
        let r = AccurateAdr::div_rdp_acc(a1, rdp);
        assert_adr_bits(r.sum, &div_ra[0..34], "div_ra sum");
        assert_adr_bits(r.compensator, &div_ra[34..68], "div_ra comp");

        let cmp = feed.next("ACC_ADR", &format!("cmp_{i}"));
        assert_eq!(AccurateAdr::acc_less_than_adr(a1, d3), cmp[0] == "1");
        assert_eq!(AccurateAdr::num_less_than_acc(a1, d3), cmp[1] == "1");
        assert_eq!(AccurateAdr::acc_greater_than_adr(a1, d3), cmp[2] == "1");
        assert_eq!(AccurateAdr::num_greater_than_acc(a1, d3), cmp[3] == "1");
    }
}

fn verify_search_qsort_rand_interp(feed: &mut OracleFeed) {
    let vec_inc = [
        -2.5_f32, -0.0_f32, 0.5_f32, 1.5_f32, 1.5_f32, 4.0_f32, 10.0_f32,
    ];
    let vec_dec = [
        10.0_f32, 4.0_f32, 1.5_f32, 1.5_f32, 0.5_f32, -0.0_f32, -2.5_f32,
    ];
    for i in 1..=10 {
        for j in 1..=5 {
            let ri = feed.next("BS_SG", &format!("inc_{i} {j}"));
            let val = f32_from_hex(&ri[0]);
            let hint = parse_i32(&ri[1]) as isize;
            let want = parse_i32(&ri[2]) as isize;
            assert_eq!(
                binary_search_sg(&vec_inc, val, hint),
                want,
                "bs_sg inc_{i}_{j}"
            );

            let rd = feed.next("BS_SG", &format!("dec_{i} {j}"));
            let val_d = f32_from_hex(&rd[0]);
            let hint_d = parse_i32(&rd[1]) as isize;
            let want_d = parse_i32(&rd[2]) as isize;
            assert_eq!(
                binary_search_sg(&vec_dec, val_d, hint_d),
                want_d,
                "bs_sg dec_{i}_{j}"
            );
        }
    }
    let rn1 = feed.next("BS_SG", "n1");
    assert_eq!(
        binary_search_sg(&vec_inc[..1], f32_from_hex(&rn1[0]), 1),
        parse_i32(&rn1[1]) as isize
    );
    let rn0 = feed.next("BS_SG", "n0");
    assert_eq!(
        binary_search_sg(&[], f32_from_hex(&rn0[0]), 0),
        parse_i32(&rn0[1]) as isize
    );

    let strs = [
        "zeta  ", "alpha ", "alpha ", "Zeta  ", "beta  ", "b     ", "0     ",
        "gamma ",
    ];
    let r_ss = feed.next("QSORT", "sortp_string_8");
    let mut idx8 = [0_i32; 8];
    sortp_string(8, &mut idx8, &strs);
    let want8: Vec<i32> = r_ss.iter().map(|s| parse_i32(s)).collect();
    assert_eq!(idx8.as_slice(), want8.as_slice());

    let si = [8_i32, 1, 5, 2, 3, 7, 4, 6, 1, 2, 5, 8, 6, 3];
    let r_ssi = feed.next("QSORT", "sortp_string_index_14");
    let mut idx14 = [0_i32; 14];
    sortp_string_index(14, &mut idx14, &si, &strs);
    let want14: Vec<i32> = r_ssi.iter().map(|s| parse_i32(s)).collect();
    assert_eq!(idx14.as_slice(), want14.as_slice());

    let r_qsi = feed.next("QSORT", "qsort_string_index_14");
    let mut idx14_q = [0_i32; 14];
    qsort_string_index(&mut idx14_q, 14, &si, &strs);
    let want14_q: Vec<i32> = r_qsi.iter().map(|s| parse_i32(s)).collect();
    assert_eq!(idx14_q.as_slice(), want14_q.as_slice());

    let r_sdp = feed.next("QSORT", "sortp_dp_15");
    let vals_dp: Vec<f64> =
        r_sdp[..15].iter().map(|s| f64_from_hex(s)).collect();
    let want15: Vec<i32> = r_sdp[15..30].iter().map(|s| parse_i32(s)).collect();
    let mut idx15 = [0_i32; 15];
    sortp_dp(15, &mut idx15, &vals_dp);
    assert_eq!(idx15.as_slice(), want15.as_slice());

    let r_qdp = feed.next("QSORT", "qsort_15");
    let want15_q: Vec<i32> = r_qdp.iter().map(|s| parse_i32(s)).collect();
    let idx15_q: Vec<i32> = qsort_index(&vals_dp)
        .into_iter()
        .map(|i| (i + 1) as i32)
        .collect();
    assert_eq!(idx15_q, want15_q);

    for i in 1..=3 {
        let rr = feed.next("RAND", &format!("r8_{i}"));
        let mut s = parse_i32(&rr[0]);
        let r8v = r8_uniform_01(&mut s).unwrap();
        assert_eq!(s, parse_i32(&rr[1]));
        assert_eq!(r8v.to_bits(), hex64(&rr[2]));

        let ri4 = feed.next("RAND", &format!("i4_{i}"));
        let mut s = parse_i32(&ri4[0]);
        let i4v = i4_uniform(-5, 17, &mut s).unwrap();
        assert_eq!(i4v, parse_i32(&ri4[1]));
        assert_eq!(s, parse_i32(&ri4[2]));

        let rp = feed.next("RAND", &format!("perm_{i}"));
        let mut s = parse_i32(&rp[0]);
        let mut perm = [0_i32; 7];
        perm_uniform(7, 1, &mut s, &mut perm).unwrap();
        assert_eq!(s, parse_i32(&rp[1]));
        let wantp: Vec<i32> = rp[2..9].iter().map(|v| parse_i32(v)).collect();
        assert_eq!(perm.as_slice(), wantp.as_slice());
    }

    for i in 1..=6 {
        let rl = feed.next("LINTERP", &format!("grid_{i}"));
        let x0 = f64_from_hex(&rl[0]);
        let y0 = f64_from_hex(&rl[1]);
        let x1 = f64_from_hex(&rl[2]);
        let y1 = f64_from_hex(&rl[3]);
        let x2 = f64_from_hex(&rl[4]);
        let got = linear_interp(x0, y0, x1, y1, x2);
        assert_eq!(got.to_bits(), hex64(&rl[5]), "linterp grid_{i}");
    }
    let req = feed.next("LINTERP", "equal_x");
    let got = linear_interp(
        f64_from_hex(&req[0]),
        f64_from_hex(&req[1]),
        f64_from_hex(&req[2]),
        f64_from_hex(&req[3]),
        f64_from_hex(&req[4]),
    );
    assert_eq!(got.to_bits(), hex64(&req[5]));

    for i in 1..=10 {
        let rt = feed.next("TWOPC", &format!("c_{i}"));
        let x = f64_from_hex(&rt[0]);
        let x0 = f64_from_hex(&rt[1]);
        let x1 = f64_from_hex(&rt[2]);
        let x2 = f64_from_hex(&rt[3]);
        let res = two_piece_linear_coeffs(x, x0, x1, x2);
        if i == 9 {
            // Non-monotonic knots (`ierr = -1`): upstream leaves `intent(out)`
            // weights unset (retaining caller stack); assert error status only.
            let ((_, _, _), ierr) = res.unwrap();
            assert_eq!(ierr, parse_i32(&rt[7]), "twopc c_9 ierr");
            assert_eq!(ierr, -1);
        } else if i == 10 {
            // NaN x: upstream leaves weights unspecified; spyres-num guards (#696/#169).
            assert!(matches!(res, Err(NumError::NonFiniteValue(_))));
        } else {
            let ((a0, a1, a2), ierr) = res.unwrap();
            assert_eq!(ierr, parse_i32(&rt[7]), "twopc c_{i} ierr");
            assert_eq!(a0.to_bits(), hex64(&rt[4]), "twopc c_{i} a0");
            assert_eq!(a1.to_bits(), hex64(&rt[5]), "twopc c_{i} a1");
            assert_eq!(a2.to_bits(), hex64(&rt[6]), "twopc c_{i} a2");
        }
    }
}

fn int_poly(x: f64, args: &[f64], ierr: &mut i32) -> f64 {
    let mode = args[0] as i32;
    *ierr = 0;
    if mode == 1 {
        args[1] * x * x * x + args[2] * x + args[3]
    } else if mode == 2 {
        spyres_math::sin(args[1] * x) + 0.25 * x * x
    } else if mode == 3 {
        x * x * x - 0.5 * x
    } else if mode == 4 {
        args[1]
    } else {
        *ierr = -3;
        0.0
    }
}

fn verify_intg_dense(feed: &mut OracleFeed) {
    let mut r = feed.next("INTG", "simp38_poly");
    let mut ierr = 0;
    let mut f = int_poly;
    let res = simp38(&mut f, 0.0, 2.0, &[1.0, 2.0, -3.0, 1.5], &mut ierr);
    assert_eq!(ierr, parse_i32(&r[1]));
    assert_eq!(res.to_bits(), hex64(&r[0]));

    r = feed.next("INTG", "integrator_sin");
    ierr = 0;
    let res = spyres_num::num_lib_port::integrator(
        &mut f,
        0.0,
        3.141592653589793,
        &[2.0, 3.0, 0.0, 0.0],
        1.0e-10,
        1.0e-10,
        12,
        &mut ierr,
    );
    assert_eq!(ierr, parse_i32(&r[1]));
    assert_eq!(res.to_bits(), hex64(&r[0]));

    r = feed.next("INTG", "integrate_sin");
    ierr = 0;
    let res = port_integrate(
        &mut f,
        0.0,
        3.141592653589793,
        &[2.0, 3.0, 0.0, 0.0],
        1.0e-10,
        1.0e-10,
        12,
        &mut ierr,
    );
    assert_eq!(ierr, parse_i32(&r[1]));
    assert_eq!(res.to_bits(), hex64(&r[0]));

    r = feed.next("INTG", "integrator_zero_val1");
    ierr = 0;
    let res = spyres_num::num_lib_port::integrator(
        &mut f,
        -1.0,
        1.0,
        &[3.0, 0.0, 0.0, 0.0],
        1.0e-8,
        1.0e-8,
        8,
        &mut ierr,
    );
    assert_eq!(ierr, parse_i32(&r[1]));
    assert_eq!(res.to_bits(), hex64(&r[0]));

    r = feed.next("INTG", "simp38_nan");
    ierr = 0;
    let res = simp38(&mut f, 0.0, 1.0, &[4.0, f64::NAN, 0.0, 0.0], &mut ierr);
    assert_eq!(ierr, parse_i32(&r[1]));
    assert_eq!(res.to_bits(), hex64(&r[0]));

    r = feed.next("INTG", "integrator_bad_bounds");
    ierr = 0;
    let _ = spyres_num::num_lib_port::integrator(
        &mut f,
        2.0,
        1.0,
        &[1.0, 1.0, 0.0, 0.0],
        1.0e-8,
        1.0e-8,
        4,
        &mut ierr,
    );
    assert_eq!(ierr, parse_i32(&r[0]));

    let rc = feed.next("DENSE", "cdopri");
    let cd = cdopri();
    let got_cd = [
        cd.c[0], cd.c[1], cd.c[2], cd.c[3], cd.e[0], cd.e[1], cd.e[2], cd.e[3],
        cd.e[4], cd.e[5], cd.a21, cd.a3[0], cd.a3[1], cd.a4[0], cd.a4[1],
        cd.a4[2], cd.a5[0], cd.a5[1], cd.a5[2], cd.a5[3], cd.a6[0], cd.a6[1],
        cd.a6[2], cd.a6[3], cd.a6[4], cd.a7[0], cd.a7[1], cd.a7[2], cd.a7[3],
        cd.a7[4], cd.d[0], cd.d[1], cd.d[2], cd.d[3], cd.d[4], cd.d[5],
    ];
    for (idx, val) in got_cd.iter().enumerate() {
        assert_eq!(val.to_bits(), hex64(&rc[idx]), "cdopri[{idx}]");
    }

    let mut rwork = vec![0.0_f64; 128];
    for i in 1..=12 {
        rwork[i - 1] = g_det(i as i32 + 10);
    }
    rwork[10] = 1.5;
    rwork[11] = 0.25;
    let mut iwork = [2_i32, 3, 3];
    let r = feed.next("DENSE", "contd5_dup");
    let (v, ie) = contd5(3, 1.35, &rwork[..12], &iwork);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    iwork = [2, 2, 5];
    let r = feed.next("DENSE", "contd5_5");
    let (v, ie) = contd5(5, 1.35, &rwork[..12], &iwork);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    let r = feed.next("DENSE", "contd5_miss");
    let (v, ie) = contd5(99, 1.35, &rwork[..12], &iwork);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    for i in 1..=20 {
        rwork[i - 1] = g_det(i as i32 + 50);
    }
    rwork[16] = 1.5;
    rwork[17] = 0.25;
    iwork = [2, 2, 2];
    let r = feed.next("DENSE", "contd8_dup");
    let (v, ie) = contd8(2, 1.35, &rwork[..20], &iwork);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    let r = feed.next("DENSE", "contd8_miss");
    let (v, ie) = contd8(99, 1.35, &rwork[..20], &iwork);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    for i in 1..=15 {
        rwork[i - 1] = g_det(i as i32 + 90);
    }
    rwork[0] = 2.0;
    rwork[1] = 0.4;
    let iwork1 = [2_i32, 2, 2];
    let r = feed.next("DENSE", "contro3_ok");
    let (v, ie) = contro3(2, 1.75, &rwork, &iwork1);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    let r = feed.next("DENSE", "contro3_oob");
    let (v, ie) = contro3(5, 1.75, &rwork, &iwork1);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    let r = feed.next("DENSE", "contro4_ok");
    let (v, ie) = contro4(2, 1.75, &rwork, &iwork1);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));

    let r = feed.next("DENSE", "contro4_oob");
    let (v, ie) = contro4(5, 1.75, &rwork, &iwork1);
    assert_eq!(ie, parse_i32(&r[1]));
    assert_eq!(v.to_bits(), hex64(&r[0]));
}

fn verify_root_solout(feed: &mut OracleFeed) {
    let epsx = 1.0e-12;
    let epsy = 1.0e-12;
    let imax = 80;
    let newt_imax = 10;

    let fn1 = |x: f64| Ok((x * x - 2.0, 2.0 * x));
    let r = feed.next("ROOT", "safe_root_sq2");
    let (xr, _yr) =
        safe_root(fn1, 0.0, 3.0, -2.0, 7.0, imax, epsx, epsy).unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("ROOT", "do_safe_root_sq2");
    let (xr, _yr) =
        do_safe_root(fn1, 1.4, 0.0, 3.0, -2.0, 7.0, imax, epsx, epsy).unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("ROOT", "srwg_cubic_no_br");
    let fn2 = |x: f64| Ok((x * x * x - 2.0 * x - 5.0, 0.0));
    let (xr, _yr) = safe_root_with_guess(
        fn2, 2.5, 0.5, None, None, None, None, newt_imax, imax, epsx, epsy,
    )
    .unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("ROOT", "do_srwg_exp_br");
    let fn3 = |x: f64| {
        let ex = exp(x);
        Ok((ex - 3.0, ex))
    };
    let (xr, _yr) = safe_root_with_guess(
        fn3,
        0.5,
        0.3,
        Some(0.0),
        Some(2.0),
        Some(-2.0),
        Some(exp(2.0) - 3.0),
        newt_imax,
        imax,
        epsx,
        epsy,
    )
    .unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let rwork_y = [-2.0_f64, 0.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0];
    let iwork_y = [1_i32, 0, 0, 0];
    let sr_fn = |x: f64| {
        let v = rwork_y[0] + rwork_y[1] * x + rwork_y[2] * x * x;
        let _ = iwork_y[0];
        Ok((v - 1.0, 2.0 * x))
    };

    let r = feed.next("SOLOUT_ROOT", "do_br_pos");
    let ((x1, x3), (y1, y3)) = do_solout_brackets(1.0, 0.4, sr_fn, 20).unwrap();
    assert_eq!(0, parse_i32(&r[4]));
    assert_eq!(x1.to_bits(), hex64(&r[0]));
    assert_eq!(x3.to_bits(), hex64(&r[1]));
    assert_eq!(y1.to_bits(), hex64(&r[2]));
    assert_eq!(y3.to_bits(), hex64(&r[3]));

    let r = feed.next("SOLOUT_ROOT", "do_br_neg");
    let ((x1n, x3n), (y1n, y3n)) =
        do_solout_brackets(1.0, -0.4, sr_fn, 20).unwrap();
    assert_eq!(0, parse_i32(&r[4]));
    assert_eq!(x1n.to_bits(), hex64(&r[0]));
    assert_eq!(x3n.to_bits(), hex64(&r[1]));
    assert_eq!(y1n.to_bits(), hex64(&r[2]));
    assert_eq!(y3n.to_bits(), hex64(&r[3]));

    let r = feed.next("SOLOUT_ROOT", "do_solout_root_sq3");
    let xr =
        do_solout_root(sr_fn, -9.0e99, 0.5, 3.0, -2.75, 6.0, imax, epsx, epsy)
            .unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("SOLOUT_ROOT", "do_solout_root_ig_noderiv");
    let sr_nd = |x: f64| {
        let v = rwork_y[0] + rwork_y[1] * x + rwork_y[2] * x * x;
        Ok((v - 1.0, 0.0))
    };
    let xr = do_solout_root(sr_nd, 1.7, 0.5, 3.0, -2.75, 6.0, imax, epsx, epsy)
        .unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("SOLOUT_ROOT", "do_solout_root_exp");
    let sr_exp = |x: f64| Ok((exp(0.5 * x) - 2.0, 0.0));
    let xr = do_solout_root(
        sr_exp,
        -9.0e99,
        0.0,
        3.0,
        -1.0,
        exp(1.5) - 2.0,
        imax,
        epsx,
        epsy,
    )
    .unwrap();
    assert_eq!(0, parse_i32(&r[1]));
    assert_eq!(xr.to_bits(), hex64(&r[0]));

    let r = feed.next("SOLOUT_ROOT", "do_br_ierr");
    let err_fn = |_x: f64| Err(NumError::ConvergenceFailed("fake_interp_y -2"));
    assert!(do_solout_brackets(1.0, 0.2, err_fn, 10).is_err());
    assert_eq!(-2, parse_i32(&r[0]));
}

fn eval_ode_fcn(
    mode: i32,
    rpar1: f64,
    rpar2: f64,
    x: f64,
    y: &[f64],
    f: &mut [f64],
) -> i32 {
    if mode == 1 {
        f[0] = -rpar1 * y[0] + rpar2 * spyres_math::cos(x);
    } else if mode == 2 {
        let mu = rpar1;
        f[0] = y[1];
        f[1] = ((1.0 - y[0] * y[0]) * y[1] - y[0]) / mu;
    } else if mode == 3 {
        f[0] = -2.0 * y[0] + 0.5 * y[1] + 0.1 * spyres_math::sin(x);
        f[1] = 0.5 * y[0] - 3.0 * y[1] + 0.5 * y[2];
        f[2] = 0.5 * y[1] - 1.5 * y[2] + 0.05 * y[0] * y[0];
    } else if mode == 4 {
        for slot in f.iter_mut() {
            *slot = 0.0;
        }
        return -1;
    } else if mode == 6 {
        f[0] = -y[0] + 0.2 * y[1];
        f[1] = 0.3 * y[0] - 2.0 * y[1] + 0.1 * y[2];
        f[2] = 0.1 * y[1] - 1.5 * y[2] + 0.25 * y[3];
        f[3] = 0.2 * y[2] - 0.8 * y[3];
    } else {
        f[0] = y[1];
        f[1] = -rpar1 * y[0] - rpar2 * y[1];
    }
    0
}

fn verify_ode_explicit(feed: &mut OracleFeed) {
    type InterpYFn<'a> = &'a dyn Fn(i32, f64, &[f64], &[i32]) -> (f64, i32);
    let mut y = [1.0_f64, -0.5, 0.25];
    let rtol = [1.0e-6, 1.0e-7, 1.0e-8];
    let atol = [1.0e-8, 1.0e-9, 1.0e-10];
    let mut f0 = [0.0; 3];
    let mut f1 = [0.0; 3];
    let mut y1 = [0.0; 3];
    let mut fcn3 = |_n: usize, x: f64, _h: f64, y: &[f64], f: &mut [f64]| {
        eval_ode_fcn(3, 1.0, 0.25, x, y, f)
    };
    fcn3(3, 0.0, 0.0, &y, &mut f0);

    let r = feed.next("ODE_HINIT", "hinit5_vec");
    let (h5, e5) = spyres_num::mod_dopri5::hinit(
        3, &mut fcn3, 0.0, &y, 1.0, &f0, &mut f1, &mut y1, 5, 0.5, &atol,
        &rtol, 1,
    );
    assert_eq!(e5, parse_i32(&r[1]));
    assert_eq!(h5.to_bits(), hex64(&r[0]));

    let r = feed.next("ODE_HINIT", "hinit8_neg");
    let (h8, e8) = spyres_num::mod_dop853::hinit(
        3,
        &mut fcn3,
        0.0,
        &y,
        1.0,
        -1.0,
        &f0,
        &mut f1,
        &mut y1,
        8,
        1.0,
        &atol[..1],
        &rtol[..1],
        0,
    );
    assert_eq!(e8, parse_i32(&r[1]));
    assert_eq!(h8.to_bits(), hex64(&r[0]));

    let r = feed.next("ODE_HINIT", "hinit5_zero");
    y = [0.0; 3];
    f0 = [0.0; 3];
    let (hz, ez) = spyres_num::mod_dopri5::hinit(
        3,
        &mut fcn3,
        0.0,
        &y,
        1.0,
        &f0,
        &mut f1,
        &mut y1,
        5,
        1.0,
        &atol[..1],
        &rtol[..1],
        0,
    );
    assert_eq!(ez, parse_i32(&r[1]));
    assert_eq!(hz.to_bits(), hex64(&r[0]));

    for c in 1..=6 {
        let mut work = vec![0.0_f64; 160];
        let mut iwork = vec![0_i32; 160];
        let mut solout_count = 0_i32;
        let mut solout_interp = 0.0_f64;
        let mut x = 0.0_f64;
        let mut h = 0.0_f64;
        let mut hmax = 0.0_f64;
        let mut nmax = 0_i32;
        let xend;
        let itol;
        let iout;
        let mut ipar4 = 0_i32;
        let mut rpar1 = 1.0_f64;
        let rpar2 = 0.25_f64;
        let mut mode = 3_i32;
        if c == 1 {
            xend = 1.5;
            itol = 0;
            iout = 1;
            iwork[4] = 2;
            iwork[20] = 1;
            iwork[21] = 3;
        } else if c == 2 {
            xend = 1.0;
            itol = 1;
            iout = 2;
            work[0] = 1.0e-15;
            work[1] = 0.85;
            work[2] = 0.3;
            work[3] = 8.0;
            work[4] = 0.04;
            hmax = 0.2;
            h = 0.05;
            nmax = 500;
            iwork[3] = 200;
            iwork[4] = 3;
            iwork[20] = 1;
            iwork[21] = 2;
            iwork[22] = 3;
        } else if c == 3 {
            x = 1.0;
            xend = 0.0;
            itol = 0;
            iout = 2;
            iwork[4] = 1;
            iwork[20] = 2;
            ipar4 = 3;
        } else if c == 4 {
            xend = 2.0;
            rpar1 = 1.0e-4;
            mode = 2;
            itol = 0;
            iout = 0;
            iwork[3] = 1;
        } else if c == 5 {
            xend = 10.0;
            itol = 0;
            iout = 0;
            nmax = 2;
        } else {
            xend = 0.5;
            itol = 0;
            iout = 2;
            ipar4 = -2;
            iwork[4] = 1;
            iwork[20] = 1;
        }

        let mut make_solout = |nr: i32,
                               xold: f64,
                               xc: f64,
                               _n: usize,
                               y: &mut [f64],
                               rw: &mut [f64],
                               iw: &mut [i32],
                               interp_y: InterpYFn<'_>,
                               irtrn: &mut i32| {
            *irtrn = 0;
            solout_count += 1;
            solout_interp = if nr > 1 {
                #[allow(clippy::manual_midpoint)]
                let x_mid = 0.5 * (xold + xc);
                interp_y(1, x_mid, rw, iw).0
            } else {
                y[0]
            };
            if ipar4 > 0 && nr >= ipar4 {
                *irtrn = -1;
            } else if ipar4 == -2 && nr == 2 {
                y[0] *= 0.99;
                *irtrn = 2;
            }
        };
        let mut fcn =
            |_n: usize, xv: f64, _hv: f64, yv: &[f64], fv: &mut [f64]| {
                eval_ode_fcn(mode, rpar1, rpar2, xv, yv, fv)
            };

        let r5 = feed.next("DOPRI5", &format!("case_{c}"));
        if c == 4 {
            let mut y2 = [2.0, 0.0];
            let lw = 8 * 2 + 5 * 2 + 21;
            let liw = 2 + 21;
            let idid = spyres_num::mod_dopri5::dopri5(
                2,
                &mut fcn,
                &mut x,
                &mut y2,
                xend,
                &mut h,
                hmax,
                nmax,
                &rtol[..1],
                &atol[..1],
                itol,
                &mut make_solout,
                iout,
                &mut work[..lw],
                &mut iwork[..liw],
                0,
            )
            .unwrap();
            assert_eq!(idid, parse_i32(&r5[0]), "dopri5 case_4 idid");
            assert_eq!(
                iwork[16..20],
                [
                    parse_i32(&r5[1]),
                    parse_i32(&r5[2]),
                    parse_i32(&r5[3]),
                    parse_i32(&r5[4])
                ]
            );
            assert_eq!(x.to_bits(), hex64(&r5[5]));
            assert_eq!(y2[0].to_bits(), hex64(&r5[6]));
            assert_eq!(y2[1].to_bits(), hex64(&r5[7]));
            assert_eq!(work[6].to_bits(), hex64(&r5[8]));
        } else {
            let mut y3 = [1.0, -0.5, 0.25];
            let lw = 8 * 3 + 5 * 3 + 23;
            let liw = 3 + 21;
            // Issue #1404 safety check: upstream `lwork = 8*n + 5*nrd + 21 = 60`
            // for `n = 3, nrd = 3` writes `work(61..62)` during dense setup
            // (`mod_dopri5.f:179`); Rust rejects the undersized slice explicitly.
            if c == 2 {
                let mut x_short = x;
                let mut y_short = y3;
                let mut h_short = h;
                let mut work_short = work.clone();
                let mut iwork_short = iwork.clone();
                assert!(matches!(
                    do_dopri5(
                        3,
                        &mut fcn,
                        &mut x_short,
                        &mut y_short,
                        xend,
                        &mut h_short,
                        hmax,
                        nmax,
                        &rtol,
                        &atol,
                        itol,
                        &mut make_solout,
                        iout,
                        &mut work_short[..60],
                        &mut iwork_short[..liw],
                        0,
                    ),
                    Err(NumError::InvalidParameter(_))
                ));
            }
            let idid = do_dopri5(
                3,
                &mut fcn,
                &mut x,
                &mut y3,
                xend,
                &mut h,
                hmax,
                nmax,
                &rtol,
                &atol,
                itol,
                &mut make_solout,
                iout,
                &mut work[..lw],
                &mut iwork[..liw],
                0,
            )
            .unwrap();
            assert_eq!(idid, parse_i32(&r5[0]), "dopri5 case_{c} idid");
            assert_eq!(solout_count, parse_i32(&r5[1]), "dopri5 case_{c} cnt");
            assert_eq!(
                iwork[16..20],
                [
                    parse_i32(&r5[2]),
                    parse_i32(&r5[3]),
                    parse_i32(&r5[4]),
                    parse_i32(&r5[5])
                ]
            );
            assert_eq!(x.to_bits(), hex64(&r5[6]));
            assert_eq!(y3[0].to_bits(), hex64(&r5[7]));
            assert_eq!(y3[1].to_bits(), hex64(&r5[8]));
            assert_eq!(y3[2].to_bits(), hex64(&r5[9]));
            assert_eq!(work[6].to_bits(), hex64(&r5[10]));
            assert_eq!(solout_interp.to_bits(), hex64(&r5[11]));
        }

        // DOP853 case c
        work.fill(0.0);
        iwork.fill(0);
        x = if c == 3 { 1.0 } else { 0.0 };
        h = if c == 2 { 0.05 } else { 0.0 };
        solout_count = 0;
        solout_interp = 0.0;
        if c == 1 {
            iwork[4] = 2;
            iwork[20] = 1;
            iwork[21] = 3;
        } else if c == 2 {
            work[0] = 1.0e-15;
            work[1] = 0.85;
            work[2] = 0.3;
            work[3] = 8.0;
            work[4] = 0.04;
            iwork[3] = 200;
            iwork[4] = 3;
            iwork[20] = 1;
            iwork[21] = 2;
            iwork[22] = 3;
        } else if c == 3 || c == 6 {
            iwork[4] = 1;
            iwork[20] = if c == 3 { 2 } else { 1 };
        } else if c == 4 {
            iwork[3] = 1;
        }
        let mut make_solout8 =
            |nr: i32,
             xold: f64,
             xc: f64,
             _n: usize,
             y: &mut [f64],
             rw: &mut [f64],
             iw: &mut [i32],
             interp_y: InterpYFn<'_>,
             irtrn: &mut i32| {
                *irtrn = 0;
                solout_count += 1;
                solout_interp = if nr > 1 {
                    #[allow(clippy::manual_midpoint)]
                    let x_mid = 0.5 * (xold + xc);
                    interp_y(1, x_mid, rw, iw).0
                } else {
                    y[0]
                };
                if ipar4 > 0 && nr >= ipar4 {
                    *irtrn = -1;
                } else if ipar4 == -2 && nr == 2 {
                    y[0] *= 0.99;
                    *irtrn = 2;
                }
            };
        let r8 = feed.next("DOP853", &format!("case_{c}"));
        if c == 4 {
            let mut y2 = [2.0, 0.0];
            let lw = 11 * 2 + 8 * 2 + 21;
            let liw = 2 + 21;
            let idid = spyres_num::mod_dop853::dop853(
                2,
                &mut fcn,
                &mut x,
                &mut y2,
                xend,
                &mut h,
                hmax,
                nmax,
                &rtol[..1],
                &atol[..1],
                itol,
                &mut make_solout8,
                iout,
                &mut work[..lw],
                &mut iwork[..liw],
                0,
            )
            .unwrap();
            assert_eq!(idid, parse_i32(&r8[0]));
            assert_eq!(
                iwork[16..20],
                [
                    parse_i32(&r8[1]),
                    parse_i32(&r8[2]),
                    parse_i32(&r8[3]),
                    parse_i32(&r8[4])
                ]
            );
            assert_eq!(x.to_bits(), hex64(&r8[5]));
            assert_eq!(y2[0].to_bits(), hex64(&r8[6]));
            assert_eq!(y2[1].to_bits(), hex64(&r8[7]));
            assert_eq!(work[6].to_bits(), hex64(&r8[8]));
        } else {
            let mut y3 = [1.0, -0.5, 0.25];
            let lw = 11 * 3 + 8 * 3 + 21;
            let liw = 3 + 21;
            let idid = do_dop853(
                3,
                &mut fcn,
                &mut x,
                &mut y3,
                xend,
                &mut h,
                hmax,
                nmax,
                &rtol,
                &atol,
                itol,
                &mut make_solout8,
                iout,
                &mut work[..lw],
                &mut iwork[..liw],
                0,
            )
            .unwrap();
            assert_eq!(idid, parse_i32(&r8[0]), "dop853 case_{c} idid");
            assert_eq!(solout_count, parse_i32(&r8[1]), "dop853 case_{c} cnt");
            assert_eq!(
                iwork[16..20],
                [
                    parse_i32(&r8[2]),
                    parse_i32(&r8[3]),
                    parse_i32(&r8[4]),
                    parse_i32(&r8[5])
                ]
            );
            assert_eq!(x.to_bits(), hex64(&r8[6]));
            assert_eq!(y3[0].to_bits(), hex64(&r8[7]));
            assert_eq!(y3[1].to_bits(), hex64(&r8[8]));
            assert_eq!(y3[2].to_bits(), hex64(&r8[9]));
            assert_eq!(work[6].to_bits(), hex64(&r8[10]));
            assert_eq!(solout_interp.to_bits(), hex64(&r8[11]));
        }
    }

    // Direct dopcor and dp86co
    let mut fcn3_direct =
        |_n: usize, xv: f64, _hv: f64, yv: &[f64], fv: &mut [f64]| {
            eval_ode_fcn(3, 1.0, 0.25, xv, yv, fv)
        };
    let mut noop_solout = |_: i32,
                           _: f64,
                           _: f64,
                           _: usize,
                           _: &mut [f64],
                           _: &mut [f64],
                           _: &mut [i32],
                           _: InterpYFn<'_>,
                           irtrn: &mut i32| {
        *irtrn = 0;
    };
    let mut x = 0.0;
    let mut y = [1.0, -0.5, 0.25];
    let mut h = 0.05;
    let icomp = [1, 2, 3];
    let mut rwork = [0.0; 40];
    let (mut y1, mut k1, mut k2, mut k3, mut k4, mut k5, mut k6, mut ysti) = (
        [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3],
        [0.0; 3],
    );
    let mut stats = [0_i32; 4];
    let dp5 = DopcorParams {
        nmax: 1000,
        uround: 2.3e-16,
        nstiff: 100,
        safe: 0.9,
        beta: 0.04,
        fac1: 0.2,
        fac2: 10.0,
    };
    let r = feed.next("DOPCOR", "direct_3d");
    let idid = dopcor(
        3,
        &mut fcn3_direct,
        &mut x,
        &mut y,
        0.4,
        0.2,
        &mut h,
        &rtol,
        &atol,
        1,
        0,
        &mut noop_solout,
        1,
        &dp5,
        [
            &mut y1, &mut k1, &mut k2, &mut k3, &mut k4, &mut k5, &mut k6,
            &mut ysti,
        ],
        &mut rwork[..3 + 5 * 3],
        &icomp,
        3,
        &mut stats,
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&r[0]));
    assert_eq!(
        stats,
        [
            parse_i32(&r[1]),
            parse_i32(&r[2]),
            parse_i32(&r[3]),
            parse_i32(&r[4])
        ]
    );
    assert_eq!(x.to_bits(), hex64(&r[5]));
    assert_eq!(h.to_bits(), hex64(&r[6]));
    assert_eq!(y[0].to_bits(), hex64(&r[7]));
    assert_eq!(y[1].to_bits(), hex64(&r[8]));
    assert_eq!(y[2].to_bits(), hex64(&r[9]));

    x = 0.0;
    y = [1.0, -0.5, 0.25];
    h = 0.05;
    rwork.fill(0.0);
    let (mut k7, mut k8, mut k9, mut k10) =
        ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
    let (mut nfcn, mut nstep, mut naccpt, mut nrejct) =
        (0_i32, 0_i32, 0_i32, 0_i32);
    let dp8 = Dp86Params {
        nmax: 1000,
        uround: 2.3e-16,
        nstiff: 100,
        safe: 0.9,
        beta: 0.0,
        fac1: 0.333,
        fac2: 6.0,
    };
    let r = feed.next("DP86CO", "direct_3d");
    let idid = dp86co(
        3,
        &mut fcn3_direct,
        &mut x,
        &mut y,
        0.4,
        0.2,
        &mut h,
        &rtol,
        &atol,
        1,
        0,
        &mut noop_solout,
        1,
        &dp8,
        [
            &mut k1, &mut k2, &mut k3, &mut k4, &mut k5, &mut k6, &mut k7,
            &mut k8, &mut k9, &mut k10,
        ],
        &mut y1,
        &mut rwork[..3 + 8 * 3],
        &icomp,
        3,
        (&mut nfcn, &mut nstep, &mut naccpt, &mut nrejct),
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&r[0]));
    assert_eq!(
        [nfcn, nstep, naccpt, nrejct],
        [
            parse_i32(&r[1]),
            parse_i32(&r[2]),
            parse_i32(&r[3]),
            parse_i32(&r[4])
        ]
    );
    assert_eq!(x.to_bits(), hex64(&r[5]));
    assert_eq!(h.to_bits(), hex64(&r[6]));
    assert_eq!(y[0].to_bits(), hex64(&r[7]));
    assert_eq!(y[1].to_bits(), hex64(&r[8]));
    assert_eq!(y[2].to_bits(), hex64(&r[9]));
}

#[derive(Clone)]
struct MockSolvers {
    isparse: i32,
    rpar_decsol: Vec<f64>,
}

impl Default for MockSolvers {
    fn default() -> Self {
        Self {
            isparse: 0,
            rpar_decsol: vec![0.0; 64],
        }
    }
}

impl Decsol for MockSolvers {
    fn decsol(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        a: &mut [f64],
        ml: usize,
        mu: usize,
        b: &mut [f64],
        ip: &mut [i32],
    ) -> i32 {
        if iop == 2 {
            return 0;
        }
        if ml == n {
            if iop == 0 {
                for k in 1..=n {
                    ip[k - 1] = k as i32;
                }
                for k in 1..n {
                    let mut p_row = k;
                    let mut piv = a[(k - 1) + (k - 1) * ndim].abs();
                    for i in k + 1..=n {
                        if a[(i - 1) + (k - 1) * ndim].abs() > piv {
                            piv = a[(i - 1) + (k - 1) * ndim].abs();
                            p_row = i;
                        }
                    }
                    ip[k - 1] = p_row as i32;
                    if p_row != k {
                        for j in k..=n {
                            a.swap(
                                (k - 1) + (j - 1) * ndim,
                                (p_row - 1) + (j - 1) * ndim,
                            );
                        }
                    }
                    let piv = a[(k - 1) + (k - 1) * ndim];
                    if piv == 0.0 {
                        return k as i32;
                    }
                    for i in k + 1..=n {
                        let mult = f_div_mesa(a[(i - 1) + (k - 1) * ndim], piv);
                        a[(i - 1) + (k - 1) * ndim] = mult;
                        for j in k + 1..=n {
                            a[(i - 1) + (j - 1) * ndim] = f_sub_mesa(
                                a[(i - 1) + (j - 1) * ndim],
                                f_mul_mesa(a[(k - 1) + (j - 1) * ndim], mult),
                            );
                        }
                    }
                }
                if a[(n - 1) + (n - 1) * ndim] == 0.0 {
                    return n as i32;
                }
            } else if iop == 1 {
                for k in 1..n {
                    let p_row = ip[k - 1] as usize;
                    if p_row != k {
                        b.swap(k - 1, p_row - 1);
                    }
                    for i in k + 1..=n {
                        b[i - 1] = f_sub_mesa(
                            b[i - 1],
                            f_mul_mesa(a[(i - 1) + (k - 1) * ndim], b[k - 1]),
                        );
                    }
                }
                for i in (1..=n).rev() {
                    let mut tmp = b[i - 1];
                    for j in i + 1..=n {
                        tmp = f_sub_mesa(
                            tmp,
                            f_mul_mesa(a[(i - 1) + (j - 1) * ndim], b[j - 1]),
                        );
                    }
                    b[i - 1] = f_div_mesa(tmp, a[(i - 1) + (i - 1) * ndim]);
                }
            }
        } else {
            let diag_row = ml + mu + 1;
            if iop == 0 {
                ip[..n].fill(0);
                for k in 1..n {
                    let piv = a[(diag_row - 1) + (k - 1) * ndim];
                    if piv == 0.0 {
                        return k as i32;
                    }
                    for i in k + 1..=n.min(k + ml) {
                        let mult = f_div_mesa(
                            a[(diag_row + i - k - 1) + (k - 1) * ndim],
                            piv,
                        );
                        a[(diag_row + i - k - 1) + (k - 1) * ndim] = mult;
                        for j in k + 1..=n.min(k + mu) {
                            a[(diag_row + i - j - 1) + (j - 1) * ndim] =
                                f_sub_mesa(
                                    a[(diag_row + i - j - 1) + (j - 1) * ndim],
                                    f_mul_mesa(
                                        a[(diag_row + k - j - 1)
                                            + (j - 1) * ndim],
                                        mult,
                                    ),
                                );
                        }
                    }
                }
            } else if iop == 1 {
                for k in 1..n {
                    for i in k + 1..=n.min(k + ml) {
                        b[i - 1] = f_sub_mesa(
                            b[i - 1],
                            f_mul_mesa(
                                a[(diag_row + i - k - 1) + (k - 1) * ndim],
                                b[k - 1],
                            ),
                        );
                    }
                }
                for i in (1..=n).rev() {
                    let mut tmp = b[i - 1];
                    for j in i + 1..=n.min(i + mu) {
                        tmp = f_sub_mesa(
                            tmp,
                            f_mul_mesa(
                                a[(diag_row + i - j - 1) + (j - 1) * ndim],
                                b[j - 1],
                            ),
                        );
                    }
                    b[i - 1] =
                        f_div_mesa(tmp, a[(diag_row - 1) + (i - 1) * ndim]);
                }
            }
        }
        0
    }
}

impl Decsols for MockSolvers {
    fn decsols(
        &mut self,
        iop: i32,
        n: usize,
        nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sa: &mut [f64],
        b: &mut [f64],
    ) -> i32 {
        if iop == 2 {
            return 0;
        }
        if n == 2 && nzmax == 4 {
            let mut m = [0.0_f64; 4];
            if self.isparse == 1 {
                for i in 1..=2 {
                    for k in ia[i - 1]..ia[i] {
                        m[(i - 1) + (ja[k - 1] - 1) * 2] = sa[k - 1];
                    }
                }
            } else {
                for col in 1..=2 {
                    for k in ia[col - 1]..ia[col] {
                        m[(ja[k - 1] - 1) + (col - 1) * 2] = sa[k - 1];
                    }
                }
            }
            if iop == 0 {
                let det = m[0] * m[3] - m[1] * m[2];
                self.rpar_decsol[..4].copy_from_slice(&m);
                self.rpar_decsol[4] = det;
                if det == 0.0 {
                    return 1;
                }
            } else if iop == 1 {
                let rhs = [b[0], b[1]];
                let det = self.rpar_decsol[4];
                b[0] = (rhs[0] * self.rpar_decsol[3]
                    - rhs[1] * self.rpar_decsol[2])
                    / det;
                b[1] = (self.rpar_decsol[0] * rhs[1]
                    - self.rpar_decsol[1] * rhs[0])
                    / det;
            }
        } else if iop == 0 {
            for i in 1..=n {
                self.rpar_decsol[i - 1] = 0.0;
                for k in ia[i - 1]..ia[i] {
                    if ja[k - 1] == i {
                        self.rpar_decsol[i - 1] = sa[k - 1];
                        break;
                    }
                }
            }
        } else if iop == 1 {
            for i in 0..n {
                b[i] = f_div_mesa(b[i], self.rpar_decsol[i]);
            }
        }
        0
    }
}

impl Decsolc for MockSolvers {
    fn decsolc(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        ar: &mut [f64],
        ai: &mut [f64],
        ml: usize,
        mu: usize,
        br: &mut [f64],
        bi: &mut [f64],
        ip: &mut [i32],
    ) -> i32 {
        if iop == 2 {
            return 0;
        }
        let dr = ml + mu + 1;
        let idx = |r: usize, c: usize| (r - 1) + ndim * (c - 1);
        if ml == n {
            if iop == 0 {
                for k in 1..=n {
                    ip[k - 1] = k as i32;
                    let pr = ar[idx(k, k)];
                    let pi = ai[idx(k, k)];
                    let den = pr * pr + pi * pi;
                    if den == 0.0 {
                        return k as i32;
                    }
                    for i in k + 1..=n {
                        let mr =
                            (ar[idx(i, k)] * pr + ai[idx(i, k)] * pi) / den;
                        let mi =
                            (ai[idx(i, k)] * pr - ar[idx(i, k)] * pi) / den;
                        ar[idx(i, k)] = mr;
                        ai[idx(i, k)] = mi;
                        for j in k + 1..=n {
                            let tr = mr * ar[idx(k, j)] - mi * ai[idx(k, j)];
                            let ti = mr * ai[idx(k, j)] + mi * ar[idx(k, j)];
                            ar[idx(i, j)] -= tr;
                            ai[idx(i, j)] -= ti;
                        }
                    }
                }
            } else if iop == 1 {
                for k in 1..n {
                    for i in k + 1..=n {
                        let tr = ar[idx(i, k)] * br[k - 1]
                            - ai[idx(i, k)] * bi[k - 1];
                        let ti = ar[idx(i, k)] * bi[k - 1]
                            + ai[idx(i, k)] * br[k - 1];
                        br[i - 1] -= tr;
                        bi[i - 1] -= ti;
                    }
                }
                for i in (1..=n).rev() {
                    let mut tr = br[i - 1];
                    let mut ti = bi[i - 1];
                    for j in i + 1..=n {
                        tr -= ar[idx(i, j)] * br[j - 1]
                            - ai[idx(i, j)] * bi[j - 1];
                        ti -= ar[idx(i, j)] * bi[j - 1]
                            + ai[idx(i, j)] * br[j - 1];
                    }
                    let pr = ar[idx(i, i)];
                    let pi = ai[idx(i, i)];
                    let den = pr * pr + pi * pi;
                    br[i - 1] = (tr * pr + ti * pi) / den;
                    bi[i - 1] = (ti * pr - tr * pi) / den;
                }
            }
        } else if iop == 0 {
            for k in 1..n {
                let pr = ar[idx(dr, k)];
                let pi = ai[idx(dr, k)];
                let den = pr * pr + pi * pi;
                if den == 0.0 {
                    return k as i32;
                }
                for i in k + 1..=n.min(k + ml) {
                    let mr = (ar[idx(dr + i - k, k)] * pr
                        + ai[idx(dr + i - k, k)] * pi)
                        / den;
                    let mi = (ai[idx(dr + i - k, k)] * pr
                        - ar[idx(dr + i - k, k)] * pi)
                        / den;
                    ar[idx(dr + i - k, k)] = mr;
                    ai[idx(dr + i - k, k)] = mi;
                    for j in k + 1..=n.min(k + mu) {
                        let tr = mr * ar[idx(dr + k - j, j)]
                            - mi * ai[idx(dr + k - j, j)];
                        let ti = mr * ai[idx(dr + k - j, j)]
                            + mi * ar[idx(dr + k - j, j)];
                        ar[idx(dr + i - j, j)] -= tr;
                        ai[idx(dr + i - j, j)] -= ti;
                    }
                }
            }
        } else if iop == 1 {
            for k in 1..n {
                for i in k + 1..=n.min(k + ml) {
                    let tr = ar[idx(dr + i - k, k)] * br[k - 1]
                        - ai[idx(dr + i - k, k)] * bi[k - 1];
                    let ti = ar[idx(dr + i - k, k)] * bi[k - 1]
                        + ai[idx(dr + i - k, k)] * br[k - 1];
                    br[i - 1] -= tr;
                    bi[i - 1] -= ti;
                }
            }
            for i in (1..=n).rev() {
                let mut tr = br[i - 1];
                let mut ti = bi[i - 1];
                for j in i + 1..=n.min(i + mu) {
                    tr -= ar[idx(dr + i - j, j)] * br[j - 1]
                        - ai[idx(dr + i - j, j)] * bi[j - 1];
                    ti -= ar[idx(dr + i - j, j)] * bi[j - 1]
                        + ai[idx(dr + i - j, j)] * br[j - 1];
                }
                let pr = ar[idx(dr, i)];
                let pi = ai[idx(dr, i)];
                let den = pr * pr + pi * pi;
                br[i - 1] = (tr * pr + ti * pi) / den;
                bi[i - 1] = (ti * pr - tr * pi) / den;
            }
        }
        0
    }
}

impl Decsolcs for MockSolvers {
    fn decsolcs(
        &mut self,
        iop: i32,
        n: usize,
        _nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sar: &mut [f64],
        sai: &mut [f64],
        br: &mut [f64],
        bi: &mut [f64],
    ) -> i32 {
        if iop == 2 {
            return 0;
        }
        if iop == 0 {
            for i in 1..=n {
                self.rpar_decsol[2 * (i - 1)] = 0.0;
                self.rpar_decsol[2 * (i - 1) + 1] = 0.0;
                for k in ia[i - 1]..ia[i] {
                    if ja[k - 1] == i {
                        self.rpar_decsol[2 * (i - 1)] = sar[k - 1];
                        self.rpar_decsol[2 * (i - 1) + 1] = sai[k - 1];
                        break;
                    }
                }
            }
        } else if iop == 1 {
            for i in 0..n {
                let pr = self.rpar_decsol[2 * i];
                let pi = self.rpar_decsol[2 * i + 1];
                let den = pr * pr + pi * pi;
                if den == 0.0 {
                    return (i + 1) as i32;
                }
                let xr = (br[i] * pr + bi[i] * pi) / den;
                let xi = (bi[i] * pr - br[i] * pi) / den;
                br[i] = xr;
                bi[i] = xi;
            }
        }
        0
    }
}

impl DecsolBlk for MockSolvers {
    fn decsolblk(
        &mut self,
        iop: i32,
        _caller_id: i32,
        nvar: usize,
        nz: usize,
        lblk: &mut [f64],
        dblk: &mut [f64],
        ublk: &mut [f64],
        brhs: &mut [f64],
        ipiv: &mut [i32],
    ) -> i32 {
        if iop == 2 {
            return 0;
        }
        let n = nvar * nz;
        let mut a = vec![0.0_f64; n * n];
        for z in 0..nz {
            let off = nvar * z;
            for j in 0..nvar {
                for i in 0..nvar {
                    let b_idx = i + nvar * (j + nvar * z);
                    a[(off + i) + n * (off + j)] = dblk[b_idx];
                    if z > 0 {
                        a[(off + i) + n * (off - nvar + j)] = lblk[b_idx];
                    }
                    if z + 1 < nz {
                        a[(off + i) + n * (off + nvar + j)] = ublk[b_idx];
                    }
                }
            }
        }
        if iop == 0 {
            self.rpar_decsol[..n * n].copy_from_slice(&a);
            ipiv[..n].fill(0);
            return 0;
        }
        a.copy_from_slice(&self.rpar_decsol[..n * n]);
        let mut xv = brhs[..n].to_vec();
        for k in 0..n - 1 {
            let piv = a[k + n * k];
            if piv == 0.0 {
                return (k + 1) as i32;
            }
            for i in k + 1..n {
                let mult = a[i + n * k] / piv;
                for j in k + 1..n {
                    a[i + n * j] -= mult * a[k + n * j];
                }
                xv[i] -= mult * xv[k];
            }
        }
        if a[(n - 1) + n * (n - 1)] == 0.0 {
            return n as i32;
        }
        for i in (0..n).rev() {
            let mut tmp = xv[i];
            for j in i + 1..n {
                tmp -= a[i + n * j] * xv[j];
            }
            xv[i] = tmp / a[i + n * i];
        }
        brhs[..n].copy_from_slice(&xv);
        0
    }
}

struct OdeProcs {
    mode: i32,
    rpar1: f64,
    rpar2: f64,
    banded: bool,
    isparse: i32,
    track_solout: bool,
    solout_count: i32,
    solout_interp: f64,
}

impl RosProcs for OdeProcs {
    fn fcn(
        &mut self,
        _n: usize,
        x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        eval_ode_fcn(self.mode, self.rpar1, self.rpar2, x, y, f)
    }

    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _caller_id: i32,
        _nvar: usize,
        nz: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        for k in 0..nz {
            f[2 * k] = -1.2 * y[2 * k] + 0.3 * y[2 * k + 1];
            f[2 * k + 1] = 0.4 * y[2 * k] - 1.5 * y[2 * k + 1];
            if k > 0 {
                f[2 * k] += 0.1 * y[2 * (k - 1)];
            }
            if k + 1 < nz {
                f[2 * k + 1] += 0.15 * y[2 * (k + 1) + 1];
            }
        }
        0
    }

    fn jac(
        &mut self,
        n: usize,
        x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        ldfy: usize,
    ) -> i32 {
        let ierr = eval_ode_fcn(self.mode, self.rpar1, self.rpar2, x, y, f);
        if ierr != 0 {
            return ierr;
        }
        dfdy[..ldfy * n].fill(0.0);
        if self.mode == 1 {
            dfdy[0] = -self.rpar1;
        } else if self.mode == 2 {
            let mu = self.rpar1;
            dfdy[0] = 0.0;
            dfdy[ldfy] = 1.0;
            dfdy[1] = (-2.0 * y[0] * y[1] - 1.0) / mu;
            dfdy[1 + ldfy] = (1.0 - y[0] * y[0]) / mu;
        } else if self.mode == 6 && self.banded {
            dfdy[1] = -1.0;
            dfdy[2] = 0.3;
            dfdy[ldfy] = 0.2;
            dfdy[1 + ldfy] = -2.0;
            dfdy[2 + ldfy] = 0.1;
            dfdy[2 * ldfy] = 0.1;
            dfdy[1 + 2 * ldfy] = -1.5;
            dfdy[2 + 2 * ldfy] = 0.2;
            dfdy[3 * ldfy] = 0.25;
            dfdy[1 + 3 * ldfy] = -0.8;
        } else if self.mode == 6 {
            dfdy[0] = -1.0;
            dfdy[ldfy] = 0.2;
            dfdy[1] = 0.3;
            dfdy[1 + ldfy] = -2.0;
            dfdy[1 + 2 * ldfy] = 0.1;
            dfdy[2 + ldfy] = 0.1;
            dfdy[2 + 2 * ldfy] = -1.5;
            dfdy[2 + 3 * ldfy] = 0.25;
            dfdy[3 + 2 * ldfy] = 0.2;
            dfdy[3 + 3 * ldfy] = -0.8;
        }
        0
    }

    fn jac_blk_dble(
        &mut self,
        n: usize,
        caller_id: i32,
        nvar: usize,
        nz: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        lblk: &mut [f64],
        dblk: &mut [f64],
        ublk: &mut [f64],
    ) -> i32 {
        let ierr = self.fcn_blk_dble(n, caller_id, nvar, nz, x, h, y, f);
        if ierr != 0 {
            return ierr;
        }
        lblk.fill(0.0);
        dblk.fill(0.0);
        ublk.fill(0.0);
        for k in 0..nz {
            let base = nvar * nvar * k;
            dblk[base] = -1.2;
            dblk[base + 1] = 0.4;
            dblk[base + 2] = 0.3;
            dblk[base + 3] = -1.5;
            if k > 0 {
                lblk[base] = 0.1;
            }
            if k + 1 < nz {
                ublk[base + 3] = 0.15;
            }
        }
        0
    }

    fn sjac(
        &mut self,
        _n: usize,
        x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
        _nzmax: usize,
        ia: &mut [usize],
        ja: &mut [usize],
        values: &mut [f64],
    ) -> i32 {
        let ierr = eval_ode_fcn(self.mode, self.rpar1, self.rpar2, x, y, f);
        if ierr != 0 {
            return ierr;
        }
        let mu = self.rpar1;
        ia[0] = 1;
        ia[1] = 3;
        ia[2] = 5;
        if self.isparse == 1 {
            ja[0] = 1;
            values[0] = 0.0;
            ja[1] = 2;
            values[1] = 1.0;
            ja[2] = 1;
            values[2] = (-2.0 * y[0] * y[1] - 1.0) / mu;
            ja[3] = 2;
            values[3] = (1.0 - y[0] * y[0]) / mu;
        } else {
            ja[0] = 1;
            values[0] = 0.0;
            ja[1] = 2;
            values[1] = (-2.0 * y[0] * y[1] - 1.0) / mu;
            ja[2] = 1;
            values[2] = 1.0;
            ja[3] = 2;
            values[3] = (1.0 - y[0] * y[0]) / mu;
        }
        0
    }

    fn dfx(&mut self, n: usize, x: f64, _y: &[f64], fx: &mut [f64]) -> i32 {
        if self.mode == 1 {
            fx[0] = -self.rpar2 * spyres_math::sin(x);
        } else if self.mode == 3 {
            fx[0] = 0.1 * spyres_math::cos(x);
            fx[1] = 0.0;
            fx[2] = 0.0;
        } else {
            fx[..n].fill(0.0);
        }
        0
    }

    fn mas(&mut self, n: usize, am: &mut [f64], lmas: usize) {
        am[..lmas * n].fill(0.0);
        if lmas == 1 {
            for i in 0..n {
                am[i] = 1.0 + 0.1 * ((i + 1) as f64);
            }
        } else {
            am[0] = 1.5;
            if n >= 2 {
                am[1] = 0.2;
                am[lmas] = -0.1;
                am[1 + lmas] = 2.0;
            }
        }
    }

    fn solout(
        &mut self,
        nr: i32,
        xold: f64,
        x: f64,
        _n: usize,
        y: &mut [f64],
        rwork: &mut [f64],
        iwork: &mut [i32],
        interp_y: InterpY<'_>,
        irtrn: &mut i32,
    ) {
        *irtrn = 0;
        if !self.track_solout {
            return;
        }
        self.solout_count += 1;
        self.solout_interp = if nr > 1 {
            #[allow(clippy::manual_midpoint)]
            let x_mid = 0.5 * (xold + x);
            interp_y(1, x_mid, rwork, iwork).0
        } else {
            y[0]
        };
    }
}

fn empty_blk(buf: &mut [f64]) -> RodasBlk<'_> {
    let (a, r) = buf.split_at_mut(0);
    let (b, r) = r.split_at_mut(0);
    let (c, r) = r.split_at_mut(0);
    let (d, r) = r.split_at_mut(0);
    let (e, f) = r.split_at_mut(0);
    RodasBlk {
        blk: BlockArgs {
            caller_id: 0,
            nvar: 0,
            nz: 0,
            lblk: a,
            dblk: b,
            ublk: c,
        },
        uf_lblk: d,
        uf_dblk: e,
        uf_ublk: f,
    }
}

fn verify_ros_implicit(feed: &mut OracleFeed) {
    for s in 1..=7 {
        let rc = feed.next("ROS_COEFFS", &format!("s_{s}"));
        let ns = match s {
            1 => 2,
            2 | 3 => 3,
            4 | 5 => 4,
            _ => 6,
        };
        let c = match s {
            1 => ros2_coeffs(ns),
            2 => rose2_coeffs(ns),
            3 => ros3p_coeffs(ns),
            4 => ros3pl_coeffs(ns),
            5 => rodas3_coeffs(ns),
            6 => rodas4_coeffs(ns),
            _ => rodasp_coeffs(ns),
        }
        .unwrap();
        assert_eq!(c.ns, parse_i32(&rc[0]) as usize);
        assert_eq!(c.ros_elo, parse_i32(&rc[1]));
        assert_eq!(i32::from(c.no_aux_in_error), parse_i32(&rc[2]));
        assert_eq!(c.ros_name, rc[3]);
        let mut p = 4;
        for v in &c.ros_m {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.ros_e {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.ros_alpha {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.ros_gamma {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.ra {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.rc {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.rd {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        for v in &c.ros_d {
            assert_eq!(v.to_bits(), hex64(&rc[p]));
            p += 1;
        }
        assert_eq!(p, rc.len());
    }

    let rws = feed.next("ROS_WS", "dense_4");
    let ws = calculate_work_sizes(4, 8, 4, 4, 4, 4, 0);
    assert_eq!(
        [
            ws.lwork, ws.liwork, ws.ieynew, ws.iedy1, ws.iedy, ws.ieak,
            ws.iefx, ws.iecon, ws.iejac, ws.iemas, ws.iee, ws.iesj, ws.iesa,
            ws.ieip, ws.ieia, ws.ieja
        ],
        [
            i64::from(parse_i32(&rws[0])),
            i64::from(parse_i32(&rws[1])),
            i64::from(parse_i32(&rws[2])),
            i64::from(parse_i32(&rws[3])),
            i64::from(parse_i32(&rws[4])),
            i64::from(parse_i32(&rws[5])),
            i64::from(parse_i32(&rws[6])),
            i64::from(parse_i32(&rws[7])),
            i64::from(parse_i32(&rws[8])),
            i64::from(parse_i32(&rws[9])),
            i64::from(parse_i32(&rws[10])),
            i64::from(parse_i32(&rws[11])),
            i64::from(parse_i32(&rws[12])),
            i64::from(parse_i32(&rws[13])),
            i64::from(parse_i32(&rws[14])),
            i64::from(parse_i32(&rws[15])),
        ]
    );

    let rtol1 = [1.0e-5_f64];
    let atol1 = [1.0e-6_f64];
    for s in 1..=8 {
        let ri = feed.next("ISOLVE", &format!("s_{s}"));
        let mut work = vec![0.0_f64; 256];
        let mut iwork = vec![0_i32; 64];
        let mut x = 0.0;
        let mut h = 1.0e-3;
        let mut y = [2.0, 0.0];
        let mut scratch = [];
        let mut bk = empty_blk(&mut scratch);
        let mut procs = OdeProcs {
            mode: 2,
            rpar1: 1.0e-2,
            rpar2: 0.0,
            banded: false,
            isparse: 0,
            track_solout: true,
            solout_count: 0,
            solout_interp: 0.0,
        };
        let mut solver = MockSolvers::default();
        let st = RodasSetup {
            n: 2,
            ifcn: 0,
            xend: 0.5,
            max_step_size: 0.0,
            max_steps: 5000,
            rtol: &rtol1,
            atol: &atol1,
            itol: 0,
            y_min: -1.0e99,
            y_max: 1.0e99,
            ijac: 1,
            nzmax: 0,
            isparse: 0,
            mljac_in: 2,
            mujac_in: 2,
            idfx: 0,
            imas: 0,
            mlmas: 0,
            mumas: 0,
            iout: 1,
            lout: 0,
        };
        let ws = if s == 8 { -1 } else { s };
        let idid = isolve(
            ws,
            &st,
            &mut procs,
            &mut solver,
            &mut bk,
            &mut x,
            &mut y,
            &mut h,
            &mut work,
            &mut iwork,
        )
        .unwrap();
        assert_eq!(idid, parse_i32(&ri[0]), "isolve s_{s} idid");
        assert_eq!(procs.solout_count, parse_i32(&ri[1]), "isolve s_{s} sc");
        for j in 0..7 {
            assert_eq!(
                iwork[13 + j],
                parse_i32(&ri[2 + j]),
                "isolve s_{s} iw[{j}]"
            );
        }
        assert_eq!(x.to_bits(), hex64(&ri[9]));
        assert_eq!(h.to_bits(), hex64(&ri[10]));
        assert_eq!(y[0].to_bits(), hex64(&ri[11]));
        assert_eq!(y[1].to_bits(), hex64(&ri[12]));
        assert_eq!(procs.solout_interp.to_bits(), hex64(&ri[13]));
    }

    let rtol_r = [1.0e-5_f64; 4];
    let atol_r = [1.0e-7_f64; 4];
    for s in 1..=7 {
        let rr = feed.next("DO_ROS", &format!("s_{s}"));
        let mut work = vec![0.0_f64; 256];
        let mut iwork = vec![0_i32; 64];
        let mut x = 0.0;
        let mut h = 1.0e-3;
        let mut y = [1.0, 0.5, -0.25, 0.1];
        let mut scratch = [];
        let mut bk = empty_blk(&mut scratch);
        let mut procs = OdeProcs {
            mode: 6,
            rpar1: 1.0,
            rpar2: 0.25,
            banded: true,
            isparse: 0,
            track_solout: false,
            solout_count: 0,
            solout_interp: 0.0,
        };
        let mut solver = MockSolvers::default();
        let st = RodasSetup {
            n: 4,
            ifcn: 0,
            xend: 0.3,
            max_step_size: 0.0,
            max_steps: 5000,
            rtol: &rtol_r[..1],
            atol: &atol_r[..1],
            itol: 0,
            y_min: -1.0e99,
            y_max: 1.0e99,
            ijac: 1,
            nzmax: 0,
            isparse: 0,
            mljac_in: 1,
            mujac_in: 1,
            idfx: 0,
            imas: 0,
            mlmas: 0,
            mumas: 0,
            iout: 0,
            lout: 0,
        };
        let idid = match s {
            1 => do_ros2(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            2 => do_rose2(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            3 => do_ros3p(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            4 => do_ros3pl(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            5 => do_rodas3(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            6 => do_rodas4(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
            _ => do_rodasp(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            ),
        }
        .unwrap();
        assert_eq!(idid, parse_i32(&rr[0]), "do_ros s_{s} idid");
        for j in 0..7 {
            assert_eq!(iwork[13 + j], parse_i32(&rr[1 + j]));
        }
        assert_eq!(x.to_bits(), hex64(&rr[8]));
        assert_eq!(h.to_bits(), hex64(&rr[9]));
        for j in 0..4 {
            assert_eq!(
                y[j].to_bits(),
                hex64(&rr[10 + j]),
                "do_ros s_{s} y[{j}]"
            );
        }

        // Also check forwarding entrypoints ros2..rodasp produce identical output.
        let mut work_f = vec![0.0_f64; 256];
        let mut iwork_f = vec![0_i32; 64];
        let mut xf = 0.0;
        let mut hf = 1.0e-3;
        let mut yf = [1.0, 0.5, -0.25, 0.1];
        let mut s_f = MockSolvers::default();
        let idid_f = match s {
            1 => ros2(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            2 => rose2(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            3 => ros3p(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            4 => ros3pl(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            5 => rodas3(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            6 => rodas4(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
            _ => rodasp(
                &st,
                &mut procs,
                &mut s_f,
                &mut bk,
                &mut xf,
                &mut yf,
                &mut hf,
                &mut work_f,
                &mut iwork_f,
            ),
        }
        .unwrap();
        assert_eq!(idid_f, idid);
        for j in 0..4 {
            assert_eq!(yf[j].to_bits(), y[j].to_bits());
        }
    }

    // sparse_csr
    let rs = feed.next("DO_RODAS", "sparse_csr");
    let mut work = vec![0.0_f64; 256];
    let mut iwork = vec![0_i32; 64];
    let mut x = 0.0;
    let mut h = 1.0e-3;
    let mut y = [2.0, 0.0];
    let mut scratch = [];
    let mut bk = empty_blk(&mut scratch);
    let mut procs = OdeProcs {
        mode: 2,
        rpar1: 1.0e-2,
        rpar2: 0.0,
        banded: false,
        isparse: 1,
        track_solout: false,
        solout_count: 0,
        solout_interp: 0.0,
    };
    let mut solver = MockSolvers {
        isparse: 1,
        ..MockSolvers::default()
    };
    let st_csr = RodasSetup {
        n: 2,
        ifcn: 0,
        xend: 0.25,
        max_step_size: 0.0,
        max_steps: 2000,
        rtol: &rtol_r[..1],
        atol: &atol_r[..1],
        itol: 0,
        y_min: -1.0e99,
        y_max: 1.0e99,
        ijac: 1,
        nzmax: 4,
        isparse: 1,
        mljac_in: 2,
        mujac_in: 2,
        idfx: 0,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout: 0,
        lout: 0,
    };
    let idid = do_rodas(
        6,
        contro4,
        rodas4_coeffs,
        &st_csr,
        &mut procs,
        &mut solver,
        &mut bk,
        &mut x,
        &mut y,
        &mut h,
        &mut work,
        &mut iwork,
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&rs[0]));
    for j in 0..7 {
        assert_eq!(iwork[13 + j], parse_i32(&rs[1 + j]));
    }
    assert_eq!(x.to_bits(), hex64(&rs[8]));
    assert_eq!(h.to_bits(), hex64(&rs[9]));
    assert_eq!(y[0].to_bits(), hex64(&rs[10]));
    assert_eq!(y[1].to_bits(), hex64(&rs[11]));

    // blk_2x2
    let rb = feed.next("DO_RODAS", "blk_2x2");
    work.fill(0.0);
    iwork.fill(0);
    x = 0.0;
    h = 1.0e-3;
    let mut y4 = [1.0, 0.5, -0.25, 0.1];
    let (mut lblk, mut dblk, mut ublk) =
        (vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]);
    let (mut uf_l, mut uf_d, mut uf_u) =
        (vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]);
    let mut bk2 = RodasBlk {
        blk: BlockArgs {
            caller_id: 1,
            nvar: 2,
            nz: 2,
            lblk: &mut lblk,
            dblk: &mut dblk,
            ublk: &mut ublk,
        },
        uf_lblk: &mut uf_l,
        uf_dblk: &mut uf_d,
        uf_ublk: &mut uf_u,
    };
    let st_blk = RodasSetup {
        n: 4,
        ifcn: 0,
        xend: 0.25,
        max_step_size: 0.0,
        max_steps: 2000,
        rtol: &rtol_r[..1],
        atol: &atol_r[..1],
        itol: 0,
        y_min: -1.0e99,
        y_max: 1.0e99,
        ijac: 1,
        nzmax: 0,
        isparse: 0,
        mljac_in: 4,
        mujac_in: 4,
        idfx: 0,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout: 0,
        lout: 0,
    };
    let idid = do_rodas(
        6,
        contro4,
        rodas4_coeffs,
        &st_blk,
        &mut procs,
        &mut solver,
        &mut bk2,
        &mut x,
        &mut y4,
        &mut h,
        &mut work,
        &mut iwork,
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&rb[0]));
    for j in 0..7 {
        assert_eq!(iwork[13 + j], parse_i32(&rb[1 + j]));
    }
    assert_eq!(x.to_bits(), hex64(&rb[8]));
    assert_eq!(h.to_bits(), hex64(&rb[9]));
    for j in 0..4 {
        assert_eq!(y4[j].to_bits(), hex64(&rb[10 + j]));
    }

    // nonaut_mas
    let rn = feed.next("DO_RODAS", "nonaut_mas");
    work.fill(0.0);
    iwork.fill(0);
    x = 0.0;
    h = 1.0e-3;
    let mut y3 = [1.0, -0.5, 0.25];
    procs.mode = 3;
    procs.rpar1 = 1.0;
    procs.rpar2 = 0.25;
    procs.banded = false;
    procs.track_solout = true;
    let st_mas = RodasSetup {
        n: 3,
        ifcn: 1,
        xend: 0.4,
        max_step_size: 0.0,
        max_steps: 2000,
        rtol: &rtol_r[..3],
        atol: &atol_r[..3],
        itol: 1,
        y_min: -1.0e99,
        y_max: 1.0e99,
        ijac: 0,
        nzmax: 0,
        isparse: 0,
        mljac_in: 3,
        mujac_in: 3,
        idfx: 1,
        imas: 1,
        mlmas: 0,
        mumas: 0,
        iout: 1,
        lout: 0,
    };
    let idid = do_rodas(
        6,
        contro4,
        rodas4_coeffs,
        &st_mas,
        &mut procs,
        &mut solver,
        &mut bk,
        &mut x,
        &mut y3,
        &mut h,
        &mut work,
        &mut iwork,
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&rn[0]));
    for j in 0..7 {
        assert_eq!(iwork[13 + j], parse_i32(&rn[1 + j]));
    }
    assert_eq!(x.to_bits(), hex64(&rn[8]));
    assert_eq!(h.to_bits(), hex64(&rn[9]));
    for j in 0..3 {
        assert_eq!(y3[j].to_bits(), hex64(&rn[10 + j]));
    }

    // Direct roscor
    let rr = feed.next("ROSCOR", "direct_vdpol");
    let mut x = 0.0;
    let mut y2 = [2.0, 0.0];
    let mut h = 1.0e-3;
    let mut stats = RosStats::default();
    let (
        mut ynew,
        mut dy1,
        mut dy,
        mut ak1,
        mut fx,
        mut fjac,
        mut e1,
        mut fmas,
        mut rwork_c,
    ) = (
        vec![0.0; 2],
        vec![0.0; 2],
        vec![0.0; 2],
        vec![0.0; 12],
        vec![0.0; 2],
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0; 12],
    );
    let mut ip = vec![0_i32; 2];
    let (mut sj0, mut sa0) = (Vec::new(), Vec::new());
    let arrays = RosArrays {
        ynew: &mut ynew,
        dy1: &mut dy1,
        dy: &mut dy,
        ak1: &mut ak1,
        fx: &mut fx,
        rwork: &mut rwork_c,
        fjac: &mut fjac,
        fmas: &mut fmas,
        e1: &mut e1,
        ip: &mut ip,
        sparse_jac: &mut sj0,
        sa: &mut sa0,
    };
    let rp = RosParams {
        ns: 6,
        n: 2,
        hmax: 0.2,
        uround: 2.3e-16,
        ijob: 1,
        fac1: 5.0,
        fac2: 1.0 / 3.0,
        safe: 0.9,
        autnms: true,
        implct: false,
        banded: false,
        pred: true,
        ldjac: 2,
        lde: 2,
        ldmas: 2,
        mljac: 2,
        mujac: 2,
        mlmas: 2,
        mumas: 2,
        m1: 0,
        m2: 2,
        nm1: 2,
        nerror: 2,
        nmax: 1000,
        itol: 0,
        y_min: -1.0e99,
        y_max: 1.0e99,
        ijac: 1,
        nzmax: 0,
        isparse: SparseFormat::CompressedColumnSparse,
        idfx: 0,
        iout: 0,
    };
    let st_rc = RodasSetup {
        n: 2,
        ifcn: 0,
        xend: 0.2,
        max_step_size: 0.2,
        max_steps: 1000,
        rtol: &rtol_r[..1],
        atol: &atol_r[..1],
        itol: 0,
        y_min: -1.0e99,
        y_max: 1.0e99,
        ijac: 1,
        nzmax: 0,
        isparse: 0,
        mljac_in: 2,
        mujac_in: 2,
        idfx: 0,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout: 0,
        lout: 0,
    };
    procs.mode = 2;
    procs.rpar1 = 1.0e-2;
    procs.rpar2 = 0.0;
    procs.track_solout = false;
    let idid = roscor(
        &rp,
        contro4,
        rodas4_coeffs,
        &st_rc,
        &mut procs,
        &mut solver,
        &mut bk,
        &mut x,
        &mut y2,
        &mut h,
        arrays,
        &mut stats,
    )
    .unwrap();
    assert_eq!(idid, parse_i32(&rr[0]));
    assert_eq!(
        [
            stats.nfcn,
            stats.njac,
            stats.nstep,
            stats.naccpt,
            stats.nrejct,
            stats.ndec,
            stats.nsol
        ],
        [
            parse_i32(&rr[1]),
            parse_i32(&rr[2]),
            parse_i32(&rr[3]),
            parse_i32(&rr[4]),
            parse_i32(&rr[5]),
            parse_i32(&rr[6]),
            parse_i32(&rr[7])
        ]
    );
    assert_eq!(x.to_bits(), hex64(&rr[8]));
    assert_eq!(h.to_bits(), hex64(&rr[9]));
    assert_eq!(y2[0].to_bits(), hex64(&rr[10]));
    assert_eq!(y2[1].to_bits(), hex64(&rr[11]));
}

fn verify_decsol_glue(feed: &mut OracleFeed) {
    let mut fjac = vec![0.0_f64; 16];
    let mut fmas = vec![0.0_f64; 16];
    for j in 1..=4 {
        for i in 1..=4 {
            fjac[(i - 1) + 4 * (j - 1)] = 0.25 * g_det((i + 7 * j) as i32);
            fmas[(i - 1) + 4 * (j - 1)] = if i == j {
                2.0 + 0.1 * (i as f64)
            } else {
                0.15 * g_det((i * 3 + j) as i32)
            };
        }
    }
    let y0: Vec<f64> = (1..=4).map(|i| 1.0 + 0.1 * f64::from(i)).collect();
    let y: Vec<f64> = (1..=4).map(|i| y0[i - 1] + 0.02 * (i as f64)).collect();
    let scal: Vec<f64> = (1..=4).map(|i| 1.0 + 0.25 * f64::from(i)).collect();
    let ia = [1_usize, 2, 3, 4, 5];
    let ja = [1_usize, 2, 3, 4];
    let sparse_jac: Vec<f64> = (0..4).map(|i| fjac[i + 4 * i]).collect();
    let dy: Vec<f64> = (1..=4).map(|i| 0.05 * f64::from(i)).collect();
    let fx: Vec<f64> = (1..=4).map(|i| -0.04 * f64::from(i)).collect();
    let ynew: Vec<f64> = (1..=4).map(|i| 0.12 * f64::from(i)).collect();
    let mut ak = vec![0.0_f64; 4];
    let (mut lblk, mut dblk, mut ublk) =
        (vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]);
    let (uf_l, mut uf_d, uf_u) = (vec![0.0; 8], vec![0.0; 8], vec![0.0; 8]);
    let jobs_all = [1_i32, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15];
    let jobs_rod = [1_i32, 2, 3, 4, 5, 6, 8, 9];
    let mut solver = MockSolvers {
        isparse: 1,
        ..MockSolvers::default()
    };
    let sp = SparseArgs {
        isparse: SparseFormat::CompressedRowSparse,
        nzmax: 4,
        ia: &ia,
        ja: &ja,
    };
    let mut z1 = [0.01, 0.02, 0.03, 0.04];
    let mut z2 = [-0.02, -0.04, -0.06, -0.08];
    let mut z3 = [0.015, 0.030, 0.045, 0.060];
    let mut cont = [0.0; 4];
    let mut f1 = [0.3; 4];
    let mut f2 = [-0.2; 4];

    for ijob in jobs_all {
        let jstr = format!("j_{ijob:02}");
        let (n, m1, m2, nm1) = if ijob >= 11 {
            (4, 2, 1, 2)
        } else {
            (4, 0, 1, 4)
        };
        let dims = HairerDims {
            n,
            ldjac: 4,
            mljac: 1,
            mujac: 1,
            ldmas: 4,
            mlmas: 1,
            mumas: 1,
            m1,
            m2,
            nm1,
            lde1: 4,
            mle: 1,
            mue: 1,
            mbjac: 3,
            mbb: 3,
            mdiag: 2,
            mdiff: 0,
            mbdiag: 2,
        };
        let mut e1 = vec![0.0_f64; 4 * nm1];
        let mut ip1 = vec![0_i32; nm1];
        let mut sa = vec![0.0_f64; 4];
        ak.fill(0.0);
        solver.rpar_decsol.fill(0.0);
        let mut blk0 = BlockArgs {
            caller_id: 0,
            nvar: 0,
            nz: 0,
            lblk: &mut lblk,
            dblk: &mut dblk,
            ublk: &mut ublk,
        };
        let rd = feed.next("DECOMR", &jstr);
        let ier = decomr(
            &dims,
            &fjac,
            &fmas,
            5.0,
            &mut e1,
            &mut ip1,
            &mut ak,
            ijob,
            &sp,
            &sparse_jac,
            &mut sa,
            &mut blk0,
            (&uf_l, &uf_d, &uf_u),
            &mut solver,
        );
        assert_eq!(ier, Ok(parse_i32(&rd[0])), "decomr {jstr}");
        let mut p = 1;
        for v in &e1 {
            assert_eq!(v.to_bits(), hex64(&rd[p]), "decomr {jstr} e1[{p}]");
            p += 1;
        }
        for v in &sa {
            assert_eq!(v.to_bits(), hex64(&rd[p]), "decomr {jstr} sa[{p}]");
            p += 1;
        }

        let re = feed.next("ESTRAD", &jstr);
        cont.fill(0.0);
        f1.fill(0.3);
        f2.fill(-0.2);
        let mut nfcn = 0_i32;
        let mut err_est = 0.0_f64;
        let es = EstradScalars {
            nerror: n,
            h: 0.05,
            dd: [0.5, -0.3, 0.2],
            x: 0.2,
            fac1: 5.0,
            first: false,
            reject: false,
        };
        let mut est_fcn =
            |_n: usize, xv: f64, _h: f64, yv: &[f64], fv: &mut [f64]| {
                eval_ode_fcn(6, 1.0, 0.25, xv, yv, fv)
            };
        let ier = estrad(
            &dims,
            &es,
            &fjac,
            &fmas,
            &mut est_fcn,
            &mut nfcn,
            &y0,
            &y,
            ijob,
            &mut e1,
            &mut z1,
            &z2,
            &z3,
            &mut cont,
            &mut f1,
            &mut f2,
            &mut ip1,
            &scal,
            &mut err_est,
            &sp,
            &mut sa,
            &mut solver,
        );
        assert_eq!(ier, parse_i32(&re[0]), "estrad {jstr} ier");
        assert_eq!(nfcn, parse_i32(&re[1]), "estrad {jstr} nfcn");
        assert_eq!(err_est.to_bits(), hex64(&re[2]), "estrad {jstr} err");
        for k in 0..4 {
            assert_eq!(cont[k].to_bits(), hex64(&re[3 + k]));
        }
        assert_eq!(z1[0].to_bits(), hex64(&re[7]));

        let rdc = feed.next("DECOMC", &jstr);
        let mut e2r = vec![0.0_f64; 4 * nm1];
        let mut e2i = vec![0.0_f64; 4 * nm1];
        let mut ip2 = vec![0_i32; nm1];
        let (mut br, mut bi) = (vec![0.0_f64; 4], vec![0.0_f64; 4]);
        let (mut sar, mut sai) = (vec![0.0_f64; 4], vec![0.0_f64; 4]);
        let ier = decomc(
            &dims,
            &fjac,
            &fmas,
            3.0,
            4.0,
            &mut e2r,
            &mut e2i,
            &mut ip2,
            &mut br,
            &mut bi,
            ijob,
            &sp,
            &sparse_jac,
            &mut sar,
            &mut sai,
            &mut solver,
        );
        assert_eq!(ier, Ok(parse_i32(&rdc[0])), "decomc {jstr} ier");
        let mut p = 1;
        for v in &e2r {
            assert_eq!(v.to_bits(), hex64(&rdc[p]), "decomc {jstr} e2r");
            p += 1;
        }
        for v in &sar {
            assert_eq!(v.to_bits(), hex64(&rdc[p]), "decomc {jstr} sar");
            p += 1;
        }

        let rs = feed.next("SLVRAD", &jstr);
        for k in 1..=4 {
            z1[k - 1] = 0.01 * (k as f64);
            z2[k - 1] = -0.02 * (k as f64);
            z3[k - 1] = 0.015 * (k as f64);
            f1[k - 1] = 0.3 * (k as f64);
            f2[k - 1] = -0.2 * (k as f64);
        }
        let f3 = [0.1, 0.2, 0.1 * 3.0, 0.4];
        let ier = slvrad(
            &dims,
            &fjac,
            &fmas,
            5.0,
            3.0,
            4.0,
            &mut e1,
            &mut e2r,
            &mut e2i,
            &mut z1,
            &mut z2,
            &mut z3,
            &f1,
            &f2,
            &f3,
            &mut ip1,
            &mut ip2,
            ijob,
            &sp,
            &mut sa,
            &mut sar,
            &mut sai,
            &mut solver,
        );
        assert_eq!(ier, parse_i32(&rs[0]));
        for k in 0..4 {
            assert_eq!(z1[k].to_bits(), hex64(&rs[1 + k]), "slvrad {jstr} z1");
            assert_eq!(z2[k].to_bits(), hex64(&rs[5 + k]), "slvrad {jstr} z2");
            assert_eq!(z3[k].to_bits(), hex64(&rs[9 + k]), "slvrad {jstr} z3");
        }

        let rdn = feed.next("DCSOL_DONE", &jstr);
        let ier_r = decsol_done(
            &dims,
            &mut e1,
            &mut ip1,
            &mut ak,
            ijob,
            &sp,
            &mut sa,
            &mut blk0,
            &mut solver,
        );
        assert_eq!(ier_r, 0);
        let ier_c = decsolc_done(
            &dims,
            &mut e2r,
            &mut e2i,
            &mut ip2,
            &mut br,
            &mut bi,
            ijob,
            &sp,
            &mut sar,
            &mut sai,
            &mut solver,
        );
        assert_eq!(ier_c, parse_i32(&rdn[0]));
    }

    let dims_r = HairerDims {
        n: 4,
        ldjac: 4,
        mljac: 1,
        mujac: 1,
        ldmas: 4,
        mlmas: 1,
        mumas: 1,
        m1: 0,
        m2: 1,
        nm1: 4,
        lde1: 4,
        mle: 1,
        mue: 1,
        mbjac: 3,
        mbb: 3,
        mdiag: 2,
        mdiff: 0,
        mbdiag: 2,
    };
    for (k, &ijob) in jobs_rod.iter().enumerate() {
        let jstr = format!("j_{ijob:02}");
        let rr = feed.next("SLVROD", &jstr);
        let mut e1 = vec![0.0_f64; 16];
        let mut ip1 = vec![0_i32; 4];
        let mut sa = vec![0.0_f64; 4];
        solver.rpar_decsol.fill(0.0);
        let mut blk0 = BlockArgs {
            caller_id: 0,
            nvar: 0,
            nz: 0,
            lblk: &mut lblk,
            dblk: &mut dblk,
            ublk: &mut ublk,
        };
        let _ = decomr(
            &dims_r,
            &fjac,
            &fmas,
            5.0,
            &mut e1,
            &mut ip1,
            &mut ak,
            ijob,
            &sp,
            &sparse_jac,
            &mut sa,
            &mut blk0,
            (&uf_l, &uf_d, &uf_u),
            &mut solver,
        );
        let hd = if (k + 1) % 2 == 0 { 0.0 } else { 0.2 };
        ak.fill(0.0);
        let ier = slvrod(
            &dims_r,
            &fmas,
            &mut e1,
            &mut ip1,
            &dy,
            &mut ak,
            &fx,
            &ynew,
            hd,
            ijob,
            k >= 2,
            &sp,
            &mut sa,
            &mut blk0,
            &mut solver,
        );
        assert_eq!(ier, parse_i32(&rr[0]), "slvrod {jstr}");
        for j in 0..4 {
            assert_eq!(ak[j].to_bits(), hex64(&rr[1 + j]), "slvrod {jstr}");
        }
    }

    let rblk = feed.next("SLVROD", "blk_2x2");
    uf_d.copy_from_slice(&[2.0, 0.1, 0.2, 3.0, 2.5, -0.1, 0.3, 1.5]);
    let mut e1 = vec![0.0_f64; 16];
    let mut ip1 = vec![0_i32; 4];
    let mut sa = vec![0.0_f64; 4];
    let dims_b = HairerDims {
        n: 4,
        ldjac: 4,
        mljac: 0,
        mujac: 0,
        ldmas: 4,
        mlmas: 0,
        mumas: 0,
        m1: 0,
        m2: 1,
        nm1: 4,
        lde1: 4,
        mle: 0,
        mue: 0,
        mbjac: 0,
        mbb: 0,
        mdiag: 0,
        mdiff: 0,
        mbdiag: 1,
    };
    let mut bk_s = BlockArgs {
        caller_id: 1,
        nvar: 2,
        nz: 2,
        lblk: &mut lblk,
        dblk: &mut dblk,
        ublk: &mut ublk,
    };
    let uf_l_blk = vec![0.05; 8];
    let uf_u_blk = vec![-0.05; 8];
    let _ = decomr(
        &dims_b,
        &fjac,
        &fmas,
        5.0,
        &mut e1,
        &mut ip1,
        &mut ak,
        1,
        &sp,
        &sparse_jac,
        &mut sa,
        &mut bk_s,
        (&uf_l_blk, &uf_d, &uf_u_blk),
        &mut solver,
    );
    let ier = slvrod(
        &dims_b,
        &fmas,
        &mut e1,
        &mut ip1,
        &dy,
        &mut ak,
        &fx,
        &ynew,
        0.2,
        1,
        true,
        &sp,
        &mut sa,
        &mut bk_s,
        &mut solver,
    );
    assert_eq!(ier, parse_i32(&rblk[0]));
    for j in 0..4 {
        assert_eq!(ak[j].to_bits(), hex64(&rblk[1 + j]));
    }
}

#[allow(clippy::struct_excessive_bools)]
struct NewtCallbacks {
    ipar: [i32; 8],
    rpar: [f64; 4],
    use_custom_bdomain: bool,
    use_custom_xdomain: bool,
    use_custom_inspect: bool,
    use_custom_force: bool,
}

impl NewtonProcs for NewtCallbacks {
    fn set_primaries(&mut self, _nvar: usize, _nz: usize, _x: &[f64]) -> i32 {
        self.ipar[2] += 1;
        0
    }
    fn set_secondaries(&mut self, _ivar: i32) -> i32 {
        self.ipar[3] += 1;
        0
    }
    fn set_xscale(
        &mut self,
        nvar: usize,
        nz: usize,
        xold: &[f64],
        xscale: &mut [f64],
    ) -> i32 {
        for i in 0..nvar * nz {
            xscale[i] = spyres_autodiff::f_max_mesa(1.0, xold[i].abs());
        }
        0
    }
    fn eval_equations(
        &mut self,
        _iter: i32,
        _nvar: usize,
        nz: usize,
        x: &[f64],
        _xscale: &[f64],
        equ: &mut [f64],
    ) -> i32 {
        if self.ipar[0] == 1 {
            equ[0] = x[0] * x[0] + x[1] * x[1] - 4.0;
            equ[1] = exp(x[0]) - x[1] - 1.0;
        } else if self.ipar[0] == 2 {
            for k in 0..nz {
                equ[2 * k] =
                    x[2 * k] * x[2 * k] + 0.1 * x[2 * k + 1] - self.rpar[0];
                equ[2 * k + 1] = x[2 * k + 1] - 0.5 * x[2 * k] - 0.2;
                if k > 0 {
                    equ[2 * k] -= 0.05 * x[2 * (k - 1)];
                }
                if k + 1 < nz {
                    equ[2 * k + 1] -= 0.05 * x[2 * (k + 1) + 1];
                }
            }
        }
        0
    }
    fn bdomain(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        b: &mut [f64],
        x: &[f64],
        xscale: &[f64],
        cf: &mut f64,
    ) -> i32 {
        if !self.use_custom_bdomain {
            return default_bdomain(iter, nvar, nz, b, x, xscale, cf);
        }
        if self.ipar[4] == 1 && *cf > 0.8 {
            *cf = 0.8;
        }
        0
    }
    fn xdomain(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &mut [f64],
        dx: &mut [f64],
        xold: &[f64],
    ) -> i32 {
        if !self.use_custom_xdomain {
            return default_xdomain(iter, nvar, nz, x, dx, xold);
        }
        if self.ipar[4] == 2 && x[0] > 4.0 {
            x[0] = 4.0;
            dx[0] = x[0] - xold[0];
        }
        0
    }
    fn inspect_b(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &[f64],
        b: &[f64],
        xscale: &[f64],
    ) -> i32 {
        if !self.use_custom_inspect {
            return default_inspect_b(iter, nvar, nz, x, b, xscale);
        }
        self.ipar[5] += 1;
        0
    }
    fn enter_setmatrix(
        &mut self,
        _iter: i32,
        nvar: usize,
        nz: usize,
        neqs: usize,
        x: &[f64],
        xold: &[f64],
        xscale: &[f64],
        xder: &mut [f64],
        ld_a: usize,
        a1: &mut [f64],
        _idiag: &mut i32,
    ) -> Result<bool, i32> {
        if self.ipar[1] == 0 {
            for i in 0..neqs {
                xder[i] = 1.0e-7 * (xscale[i] + xold[i].abs());
            }
            return Ok(true);
        }
        if self.ipar[0] == 1 {
            a1[0] = xscale[0] * (2.0 * x[0]);
            a1[1] = xscale[0] * exp(x[0]);
            a1[ld_a] = xscale[1] * (2.0 * x[1]);
            a1[1 + ld_a] = -xscale[1];
            Ok(false)
        } else if self.ipar[0] == 2 {
            let nv2 = nvar * nvar;
            a1[..3 * nvar * neqs].fill(0.0);
            for k in 0..nz {
                a1[nvar * neqs + nv2 * k] = xscale[2 * k] * (2.0 * x[2 * k]);
                a1[nvar * neqs + nv2 * k + 1] = xscale[2 * k] * (-0.5);
                a1[nvar * neqs + nv2 * k + 2] = xscale[2 * k + 1] * 0.1;
                a1[nvar * neqs + nv2 * k + 3] = xscale[2 * k + 1] * 1.0;
                if k > 0 {
                    a1[2 * nvar * neqs + nv2 * k] =
                        xscale[2 * (k - 1)] * (-0.05);
                }
                if k + 1 < nz {
                    a1[nv2 * k + 3] = xscale[2 * (k + 1) + 1] * (-0.05);
                }
            }
            Ok(false)
        } else {
            for i in 0..neqs {
                xder[i] = 1.0e-7 * (xscale[i] + xold[i].abs());
            }
            Ok(true)
        }
    }
    fn failed_in_setmatrix(&mut self, j: i32) -> i32 {
        self.ipar[6] += j;
        0
    }
    fn force_another_iteration(&mut self, iter: i32, itermin: i32) -> i32 {
        if !self.use_custom_force {
            return default_force_another_iter(iter, itermin);
        }
        i32::from(iter < itermin)
    }
}

fn verify_newton(feed: &mut OracleFeed) {
    let r = feed.next("NEWTON_WS", "get_blk");
    let (lw, liw) =
        get_newton_work_sizes(1, 1, 2, 3, 2, BLOCK_TRIDIAG_DBLE_MATRIX_TYPE);
    assert_eq!(
        (lw, liw, 0),
        (
            parse_i32(&r[0]) as usize,
            parse_i32(&r[1]) as usize,
            parse_i32(&r[2])
        )
    );

    let r = feed.next("NEWTON_WS", "pub_sq");
    let (lw, liw) = newton_work_sizes(0, 0, 2, 1, 0, SQUARE_MATRIX_TYPE);
    assert_eq!(
        (lw, liw, 0),
        (
            parse_i32(&r[0]) as usize,
            parse_i32(&r[1]) as usize,
            parse_i32(&r[2])
        )
    );

    let r = feed.next("NEWTON_WS", "pub_band");
    let (lw, liw) = newton_work_sizes(1, 1, 2, 3, 0, BANDED_MATRIX_TYPE);
    assert_eq!(
        (lw, liw, 0),
        (
            parse_i32(&r[0]) as usize,
            parse_i32(&r[1]) as usize,
            parse_i32(&r[2])
        )
    );

    let mut px = [1.5, -0.5];
    let pxo = [0.25, -2.5];
    let pxs = [1.0, 2.5];
    let mut pb = [0.04, -0.12];
    let peq = [1.0e-3, -4.0e-3];
    let mut pdx = [0.0, 0.0];
    let mut cf = 0.9;

    let r = feed.next("NEWT_DEF", "set_prim");
    assert_eq!(default_set_primaries(2, 1, &px), parse_i32(&r[0]));
    let r = feed.next("NEWT_DEF", "set_sec");
    assert_eq!(default_set_secondaries(1), parse_i32(&r[0]));
    let r = feed.next("NEWT_DEF", "sizeB");
    let (mc, cn) = default_size_b(1, 2, 1, &px, &pb, &pxs).unwrap();
    assert_eq!(0, parse_i32(&r[2]));
    assert_eq!(mc.to_bits(), hex64(&r[0]));
    assert_eq!(cn.to_bits(), hex64(&r[1]));
    let r = feed.next("NEWT_DEF", "Bdom");
    assert_eq!(
        default_bdomain(1, 2, 1, &mut pb, &px, &pxs, &mut cf),
        parse_i32(&r[1])
    );
    assert_eq!(cf.to_bits(), hex64(&r[0]));
    let r = feed.next("NEWT_DEF", "xdom");
    assert_eq!(
        default_xdomain(1, 2, 1, &mut px, &mut pdx, &pxo),
        parse_i32(&r[0])
    );
    let r = feed.next("NEWT_DEF", "size_equ");
    let (rn, mr) = default_size_equ(1, 2, 1, &peq).unwrap();
    assert_eq!(0, parse_i32(&r[2]));
    assert_eq!(rn.to_bits(), hex64(&r[0]));
    assert_eq!(mr.to_bits(), hex64(&r[1]));
    let r = feed.next("NEWT_DEF", "inspectB");
    assert_eq!(default_inspect_b(1, 2, 1, &px, &pb, &pxs), parse_i32(&r[0]));
    let r = feed.next("NEWT_DEF", "force");
    assert_eq!(default_force_another_iter(1, 2), parse_i32(&r[0]));
    assert_eq!(default_force_another_iter(2, 2), parse_i32(&r[1]));

    // sq_analytic
    let r = feed.next("NEWTON", "sq_analytic");
    let (lw, liw) = newton_work_sizes(0, 0, 2, 1, 0, SQUARE_MATRIX_TYPE);
    let mut work = vec![0.0; lw];
    let mut iwork = vec![0_i32; liw];
    work[R_TOL_RESIDUAL_NORM - 1] = 1.0e-12;
    work[R_TOL_MAX_RESIDUAL - 1] = 1.0e-12;
    let mut x1 = vec![1.5, 1.5];
    let mut xold1 = x1.clone();
    let mut xscale1 = vec![0.0; 2];
    let mut equ1 = vec![0.0; 2];
    let mut af1 = vec![0.0; 16];
    let mut solver = MockSolvers::default();
    let mut procs = NewtCallbacks {
        ipar: [1, 1, 0, 0, 1, 0, 0, 0],
        rpar: [2.0, 0.0, 0.0, 0.0],
        use_custom_bdomain: true,
        use_custom_xdomain: true,
        use_custom_inspect: true,
        use_custom_force: true,
    };
    let mut wrap = WrapperArgs {
        which_decsol: LAPACK,
        lrd: 16,
        lid: 4,
        af: &mut af1,
    };
    let out = do_newton_wrapper(
        NewtonArgs {
            nz: 1,
            nvar: 2,
            x1: &mut x1,
            xold1: &mut xold1,
            af1: &mut [],
            ld_af: 2,
            neq: 2,
            matrix_type: SQUARE_MATRIX_TYPE,
            mljac: 0,
            mujac: 0,
            tol_correction_norm: 1.0e-10,
            xscale1: &mut xscale1,
            equ1: &mut equ1,
            ldy: 1,
            nsec: 0,
            work: &mut work,
            iwork: &mut iwork,
        },
        &mut wrap,
        &mut procs,
        &mut solver.clone(),
        &mut solver,
    );
    assert_eq!(i32::from(out.convergence_failure), parse_i32(&r[0]));
    assert_eq!(out.ierr, parse_i32(&r[1]));
    assert_eq!(iwork[I_NUM_SOLVES - 1], parse_i32(&r[2]));
    assert_eq!(iwork[I_NUM_JACOBIANS - 1], parse_i32(&r[3]));
    assert_eq!(
        procs.ipar[2..7],
        [
            parse_i32(&r[4]),
            parse_i32(&r[5]),
            parse_i32(&r[6]),
            parse_i32(&r[7]),
            parse_i32(&r[8]),
        ]
    );
    assert_eq!(x1[0].to_bits(), hex64(&r[9]));
    assert_eq!(x1[1].to_bits(), hex64(&r[10]));
    assert_eq!(equ1[0].to_bits(), hex64(&r[11]));
    assert_eq!(equ1[1].to_bits(), hex64(&r[12]));

    // blk_numjac & blk_analytic
    let (lw, liw) =
        get_newton_work_sizes(0, 0, 2, 3, 0, BLOCK_TRIDIAG_DBLE_MATRIX_TYPE);
    for (tag, jac_mode) in [("blk_numjac", 0_i32), ("blk_analytic", 1_i32)] {
        let rb = feed.next("NEWTON", tag);
        let mut work = vec![0.0; lw];
        let mut iwork = vec![0_i32; liw];
        work[R_TOL_RESIDUAL_NORM - 1] = 1.0e-11;
        work[R_TOL_MAX_RESIDUAL - 1] = 1.0e-11;
        let mut x1 = vec![1.0, 0.5, 1.1, 0.6, 1.2, 0.7];
        let mut xold1 = x1.clone();
        let mut xscale1 = vec![0.0; 6];
        let mut equ1 = vec![0.0; 6];
        let mut af1 = vec![0.0; 36];
        let mut solver = MockSolvers::default();
        let mut procs = NewtCallbacks {
            ipar: [2, jac_mode, 0, 0, 2, 0, 0, 0],
            rpar: [1.0, 0.0, 0.0, 0.0],
            use_custom_bdomain: true,
            use_custom_xdomain: true,
            use_custom_inspect: true,
            use_custom_force: true,
        };
        let mut wrap = WrapperArgs {
            which_decsol: LAPACK,
            lrd: 64,
            lid: 16,
            af: &mut af1,
        };
        let out = do_newton_wrapper(
            NewtonArgs {
                nz: 3,
                nvar: 2,
                x1: &mut x1,
                xold1: &mut xold1,
                af1: &mut [],
                ld_af: 6,
                neq: 6,
                matrix_type: BLOCK_TRIDIAG_DBLE_MATRIX_TYPE,
                mljac: 0,
                mujac: 0,
                tol_correction_norm: 1.0e-10,
                xscale1: &mut xscale1,
                equ1: &mut equ1,
                ldy: 3,
                nsec: 0,
                work: &mut work,
                iwork: &mut iwork,
            },
            &mut wrap,
            &mut procs,
            &mut solver.clone(),
            &mut solver,
        );
        assert_eq!(
            i32::from(out.convergence_failure),
            parse_i32(&rb[0]),
            "{tag}"
        );
        assert_eq!(out.ierr, parse_i32(&rb[1]), "{tag}");
        assert_eq!(iwork[I_NUM_SOLVES - 1], parse_i32(&rb[2]), "{tag}");
        assert_eq!(iwork[I_NUM_JACOBIANS - 1], parse_i32(&rb[3]), "{tag}");
        for j in 0..6 {
            assert_eq!(x1[j].to_bits(), hex64(&rb[4 + j]), "{tag} x[{j}]");
            assert_eq!(equ1[j].to_bits(), hex64(&rb[10 + j]), "{tag} equ[{j}]");
        }
    }

    // banded_numjac via direct do_newton
    let rb = feed.next("NEWTON", "banded_numjac");
    let (lw, liw) = get_newton_work_sizes(3, 3, 2, 3, 0, BANDED_MATRIX_TYPE);
    let mut work = vec![0.0; lw];
    let mut iwork = vec![0_i32; liw];
    work[R_TOL_RESIDUAL_NORM - 1] = 1.0e-11;
    work[R_TOL_MAX_RESIDUAL - 1] = 1.0e-11;
    let mut x1 = vec![1.0, 0.5, 1.1, 0.6, 1.2, 0.7];
    let mut xold1 = x1.clone();
    let mut xscale1 = vec![0.0; 6];
    let mut equ1 = vec![0.0; 6];
    let mut af1 = vec![0.0; 60];
    let mut solver = MockSolvers::default();
    let mut procs = NewtCallbacks {
        ipar: [2, 0, 0, 0, 0, 0, 0, 0],
        rpar: [1.0, 0.0, 0.0, 0.0],
        use_custom_bdomain: false,
        use_custom_xdomain: false,
        use_custom_inspect: false,
        use_custom_force: false,
    };
    let out = do_newton(
        NewtonArgs {
            nz: 3,
            nvar: 2,
            x1: &mut x1,
            xold1: &mut xold1,
            af1: &mut af1,
            ld_af: 10,
            neq: 6,
            matrix_type: BANDED_MATRIX_TYPE,
            mljac: 3,
            mujac: 3,
            tol_correction_norm: 1.0e-10,
            xscale1: &mut xscale1,
            equ1: &mut equ1,
            ldy: 3,
            nsec: 0,
            work: &mut work,
            iwork: &mut iwork,
        },
        &mut procs,
        &mut solver.clone(),
        &mut solver,
    );
    assert_eq!(i32::from(out.convergence_failure), parse_i32(&rb[0]));
    assert_eq!(out.ierr, parse_i32(&rb[1]));
    assert_eq!(iwork[I_NUM_SOLVES - 1], parse_i32(&rb[2]));
    assert_eq!(iwork[I_NUM_JACOBIANS - 1], parse_i32(&rb[3]));
    for j in 0..6 {
        assert_eq!(x1[j].to_bits(), hex64(&rb[4 + j]));
    }
}

fn calfun_quad_bound(x: &[f64]) -> Result<f64, NumError> {
    let mut s = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        let idx = (i + 1) as f64;
        let d = xi - 0.1 * idx;
        s += idx * d * d;
    }
    Ok(s)
}

#[allow(clippy::assign_op_pattern)]
fn calfun_rosen_mod(x: &[f64]) -> Result<f64, NumError> {
    let mut f = 0.0;
    for i in 0..x.len() - 1 {
        let t1 = x[i + 1] - x[i] * x[i];
        let t2 = 1.0 - x[i];
        f = f + 100.0 * t1 * t1 + t2 * t2;
    }
    Ok(f)
}

fn verify_bobyqa_newuoa_simplex(feed: &mut OracleFeed) {
    let r = feed.next("BOBYQA", "quad_2d_pub");
    let mut x = [0.8, -0.7];
    let xl = [-1.0, -1.0];
    let xu = [0.05, 0.5];
    let _ = bobyqa_port(
        2,
        5,
        &mut x,
        &xl,
        &xu,
        0.25,
        1.0e-8,
        200,
        1.0e99,
        calfun_quad_bound,
    )
    .unwrap();
    assert_eq!(x[0].to_bits(), hex64(&r[0]));
    assert_eq!(x[1].to_bits(), hex64(&r[1]));

    let r = feed.next("BOBYQA", "rosen_2d_do");
    let mut x = [-0.5, 0.5];
    let mut w = vec![0.0; bobyqa_workspace_len(2, 6).max(512)];
    let _ = do_bobyqa(
        2,
        6,
        &mut x,
        &[-1.2, -1.2],
        &[1.2, 1.2],
        0.2,
        1.0e-7,
        400,
        &mut w,
        calfun_rosen_mod,
        1.0e99,
    )
    .unwrap();
    assert_eq!(x[0].to_bits(), hex64(&r[0]));
    assert_eq!(x[1].to_bits(), hex64(&r[1]));

    // BOBYQA internal helpers in flat W layout
    let n = 3_usize;
    let npt = 7_usize;
    let ndim = npt + n;
    let nptm = npt - n - 1;
    let o = BobyqaLayout {
        xbase: 0,
        xpt: n,
        fval: n + npt * n,
        xopt: n + npt * n + npt,
        gopt: n + npt * n + npt + n,
        hq: n + npt * n + npt + 2 * n,
        pq: n + npt * n + npt + 2 * n + (n * (n + 1)) / 2,
        bmat: n + npt * n + 2 * npt + 2 * n + (n * (n + 1)) / 2,
        zmat: n + npt * n + 2 * npt + 2 * n + (n * (n + 1)) / 2 + ndim * n,
        sl: n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        su: 2 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        xnew: 3 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        xalt: 4 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        d: 5 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        vlag: 6 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm,
        w: 6 * n
            + npt * n
            + 2 * npt
            + 2 * n
            + (n * (n + 1)) / 2
            + ndim * n
            + npt * nptm
            + ndim,
    };
    let mut wb = vec![0.0_f64; o.w + 3 * ndim + 32];
    let xl = [-1.5; 3];
    let xu = [1.5; 3];
    let mut xb = [0.2, -0.3, 0.1];
    for j in 0..n {
        wb[o.sl + j] = xl[j] - xb[j];
        wb[o.su + j] = xu[j] - xb[j];
    }
    let rp = feed.next("BOBYQA_U", "prelim");
    let mut cb = calfun_quad_bound;
    let (nf, kopt) = prelim(
        n, npt, &mut xb, &xl, &xu, 0.25, 100, &mut wb, o, ndim, &mut cb,
    )
    .unwrap();
    let (mut nf, mut kopt) = (nf, kopt);
    assert_eq!(nf, parse_i32(&rp[0]) as isize);
    assert_eq!(kopt, parse_i32(&rp[1]) as usize);
    let mut p = 2;
    for k in 0..npt {
        assert_eq!(wb[o.fval + k].to_bits(), hex64(&rp[p]));
        p += 1;
    }
    for j in 0..n {
        assert_eq!(wb[o.gopt + j].to_bits(), hex64(&rp[p]));
        p += 1;
    }
    for k in 0..ndim * n {
        assert_eq!(wb[o.bmat + k].to_bits(), hex64(&rp[p]));
        p += 1;
    }

    for j in 0..n {
        wb[o.xopt + j] = wb[o.xpt + (kopt - 1) + j * npt];
    }
    let ra = feed.next("BOBYQA_U", "altmov");
    wb[o.w..o.w + ndim + 2 * n].fill(0.0);
    let (alpha, cauchy) = altmov(
        n,
        npt,
        &mut wb,
        o,
        ndim,
        kopt,
        4,
        0.2,
        o.w,
        o.w + n,
        o.w + ndim,
    )
    .unwrap();
    assert_eq!(alpha.to_bits(), hex64(&ra[0]));
    assert_eq!(cauchy.to_bits(), hex64(&ra[1]));
    for j in 0..n {
        assert_eq!(wb[o.xnew + j].to_bits(), hex64(&ra[2 + j]));
        assert_eq!(wb[o.xalt + j].to_bits(), hex64(&ra[2 + n + j]));
    }

    let rt = feed.next("BOBYQA_U", "trsbox");
    wb[o.xnew..o.xnew + n].fill(0.0);
    wb[o.d..o.d + n].fill(0.0);
    wb[o.w..o.w + 5 * n].fill(0.0);
    let (dsq, crvmin) = trsbox(
        n,
        npt,
        &mut wb,
        o,
        0.15,
        o.w,
        o.w + n,
        o.w + 2 * n,
        o.w + 3 * n,
        o.w + 4 * n,
    )
    .unwrap();
    assert_eq!(dsq.to_bits(), hex64(&rt[0]));
    assert_eq!(crvmin.to_bits(), hex64(&rt[1]));
    for j in 0..n {
        assert_eq!(wb[o.xnew + j].to_bits(), hex64(&rt[2 + j]));
        assert_eq!(wb[o.d + j].to_bits(), hex64(&rt[2 + n + j]));
    }

    let rr = feed.next("BOBYQA_U", "rescue");
    wb[o.vlag..o.vlag + ndim].fill(0.0);
    wb[o.w..o.w + 2 * ndim + 2 * n].fill(0.0);
    let (nf_r, kopt_r) = rescue(
        n,
        npt,
        &xl,
        &xu,
        200,
        &mut wb,
        o,
        ndim,
        nf,
        0.1,
        kopt,
        o.w,
        o.w + 2 * n,
        o.w + ndim + n,
        &mut cb,
    )
    .unwrap();
    nf = nf_r;
    kopt = kopt_r;
    assert_eq!(nf, parse_i32(&rr[0]) as isize);
    assert_eq!(kopt, parse_i32(&rr[1]) as usize);
    for k in 0..npt {
        assert_eq!(wb[o.fval + k].to_bits(), hex64(&rr[2 + k]));
        assert_eq!(wb[o.w + 2 * n + k].to_bits(), hex64(&rr[2 + npt + k]));
    }

    let ru = feed.next("BOBYQA_U", "update");
    for i in 1..=ndim {
        wb[o.vlag + i - 1] = 0.2 * g_det(i as i32 + 50);
    }
    wb[o.vlag + 4] = 1.0;
    wb[o.w..o.w + ndim].fill(0.0);
    spyres_num::mod_bobyqa::update(
        n, npt, &mut wb, o, ndim, o.w, -0.35, 1.25, 5,
    )
    .unwrap();
    let mut p = 0;
    for k in 0..ndim * n {
        assert_eq!(wb[o.bmat + k].to_bits(), hex64(&ru[p]));
        p += 1;
    }
    for k in 0..npt * nptm {
        assert_eq!(wb[o.zmat + k].to_bits(), hex64(&ru[p]));
        p += 1;
    }

    let rq = feed.next("BOBYQA_U", "bobyqb");
    wb.fill(0.0);
    let mut xqb = [0.3, -0.4, 0.2];
    for j in 0..n {
        wb[o.sl + j] = xl[j] - xqb[j];
        wb[o.su + j] = xu[j] - xqb[j];
    }
    let _ = bobyqb(
        n, npt, &mut xqb, &xl, &xu, 0.2, 1.0e-6, 120, &mut wb, o, ndim,
        &mut cb, 1.0e99,
    )
    .unwrap();
    for j in 0..n {
        assert_eq!(xqb[j].to_bits(), hex64(&rq[j]));
    }
    assert_eq!(wb[o.fval].to_bits(), hex64(&rq[n]));

    // NEWUOA internal helpers in flat W layout
    let no = NewuoaLayout {
        xbase: 0,
        xopt: n,
        xnew: 2 * n,
        xpt: 3 * n,
        fval: 3 * n + npt * n,
        gq: 3 * n + npt * n + npt,
        hq: 4 * n + npt * n + npt,
        pq: 4 * n + npt * n + npt + 6,
        bmat: 4 * n + npt * n + 2 * npt + 6,
        zmat: 4 * n + npt * n + 2 * npt + 6 + ndim * n,
        d: 4 * n + npt * n + 2 * npt + 6 + ndim * n + npt * nptm,
        vlag: 5 * n + npt * n + 2 * npt + 6 + ndim * n + npt * nptm,
        w: 5 * n + npt * n + 2 * npt + 6 + ndim * n + npt * nptm + ndim,
    };
    let mut wn = vec![0.0_f64; no.w + 128];
    for j in 1..=n {
        for k in 1..=npt {
            wn[no.xpt + (k - 1) + (j - 1) * npt] = g_det((k + 10 * j) as i32);
        }
        wn[no.xopt + j - 1] = wn[no.xpt + 1 + (j - 1) * npt];
        wn[no.gq + j - 1] = 0.3 * g_det((j + 20) as i32);
        for i in 1..=ndim {
            wn[no.bmat + (i - 1) + (j - 1) * ndim] =
                0.1 * g_det((3 * i + 7 * j + 200) as i32);
        }
    }
    for j in 1..=nptm {
        for k in 1..=npt {
            wn[no.zmat + (k - 1) + (j - 1) * npt] =
                g_det((5 * k + 11 * j + 400) as i32);
        }
    }
    for i in 1..=6 {
        wn[no.hq + i - 1] = 0.2 * g_det((i + 90) as i32);
    }
    for k in 1..=npt {
        wn[no.pq + k - 1] = 0.15 * g_det((k + 130) as i32);
    }
    let rl = feed.next("NEWUOA_U", "biglag");
    let mut idz = 1_usize;
    wn[no.d..no.d + n].fill(0.0);
    wn[no.vlag..no.vlag + ndim].fill(0.0);
    wn[no.w..no.w + 3 * n].fill(0.0);
    let alpha = biglag(
        n,
        npt,
        &mut wn,
        no.xopt,
        no.xpt,
        no.bmat,
        no.zmat,
        idz,
        ndim,
        5,
        0.3,
        no.d,
        no.vlag,
        no.vlag + npt,
        no.w,
        no.w + n,
        no.w + 2 * n,
    );
    assert_eq!(alpha.to_bits(), hex64(&rl[0]));
    for j in 0..n {
        assert_eq!(wn[no.d + j].to_bits(), hex64(&rl[1 + j]));
    }

    let rtr = feed.next("NEWUOA_U", "trsapp");
    wn[no.d..no.d + n].fill(0.0);
    wn[no.w..no.w + 4 * n].fill(0.0);
    let crvmin: f64 = trsapp(
        n,
        npt,
        &mut wn,
        no.xopt,
        no.xpt,
        no.gq,
        no.hq,
        no.pq,
        0.25,
        no.d,
        no.w,
        no.w + n,
        no.w + 2 * n,
        no.w + 3 * n,
    );
    assert_eq!(crvmin.to_bits(), hex64(&rtr[0]));
    for j in 0..n {
        assert_eq!(wn[no.d + j].to_bits(), hex64(&rtr[1 + j]));
    }

    let rnu = feed.next("NEWUOA_U", "update");
    for i in 1..=ndim {
        wn[no.vlag + i - 1] = 0.2 * g_det((i + 50) as i32);
    }
    wn[no.vlag + 4] = 1.0;
    wn[no.w..no.w + ndim].fill(0.0);
    idz = 1;
    spyres_num::newuoa::update(
        n, npt, &mut wn, no.bmat, no.zmat, &mut idz, ndim, no.vlag, -0.4, 5,
        no.w,
    );
    assert_eq!(idz, parse_i32(&rnu[0]) as usize);
    let mut p = 1;
    for k in 0..ndim * n {
        assert_eq!(wn[no.bmat + k].to_bits(), hex64(&rnu[p]));
        p += 1;
    }
    for k in 0..npt * nptm {
        assert_eq!(wn[no.zmat + k].to_bits(), hex64(&rnu[p]));
        p += 1;
    }

    let rnb = feed.next("NEWUOA_U", "newuob");
    wn.fill(0.0);
    let mut xnb = [0.4, -0.5, 0.3];
    let mut cr = calfun_rosen_mod;
    let _ = newuob(
        n, npt, &mut xnb, 0.2, 1.0e-6, 120, &mut wn, no, ndim, &mut cr, 1.0e99,
    )
    .unwrap();
    for j in 0..n {
        assert_eq!(xnb[j].to_bits(), hex64(&rnb[j]));
    }
    assert_eq!(wn[no.fval].to_bits(), hex64(&rnb[n]));

    // SIMPLEX info + entries
    for op in -1..=10_i32 {
        let raw = feed.next_raw("SIMPLEX", &format!("info_{op}"));
        let sp = raw.find(' ').unwrap();
        let want_ierr = parse_i32(&raw[..sp]);
        let want_str = raw[sp + 1..].trim_matches('"');
        let (got_s, got_ierr) = simplex_info_str(op);
        assert_eq!(got_ierr, want_ierr, "simplex_info_str {op}");
        assert_eq!(got_s, want_str, "simplex_info_str {op}");
    }

    let rn = feed.next("SIMPLEX", "nm_rosen");
    let sim_x = [-1.2, 1.0];
    let sim_xl = [-5.0, -5.0];
    let sim_xu = [5.0, 5.0];
    let mut xf = [0.0; 2];
    let mut smplx = [0.0; 6];
    let mut farr = [0.0; 3];
    let mut seed = 12345_i32;
    let mut evals = 0_i32;
    let setup1 = SimplexSetup {
        n: 2,
        x_lower: &sim_xl,
        x_upper: &sim_xu,
        x_first: &sim_x,
        start_from_given_simplex_and_f: false,
        x_atol: 1.0e-8,
        x_rtol: 1.0e-8,
        iter_max: 200,
        fcn_calls_max: 400,
        centroid_weight_power: 0.0,
        enforce_bounds: true,
        adaptive_random_search: false,
        alpha: 1.0,
        beta: 2.0,
        gamma: 0.5,
        delta: 0.5,
    };
    let res1 = {
        let mut sim_fcn =
            |_n: usize, x: &[f64], _op: i32, ierr: &mut i32| -> f64 {
                *ierr = 0;
                evals += 1;
                let t1 = x[1] - x[0] * x[0];
                let t2 = 1.0 - x[0];
                100.0 * t1 * t1 + t2 * t2
            };
        nm_simplex_entry(
            &setup1,
            &mut xf,
            &mut smplx,
            &mut farr,
            &mut seed,
            &mut sim_fcn,
        )
        .unwrap()
    };
    assert_eq!(res1.num_iters, parse_i32(&rn[0]));
    assert_eq!(res1.num_fcn_calls, parse_i32(&rn[1]));
    assert_eq!(res1.num_fcn_calls_for_ars, parse_i32(&rn[2]));
    assert_eq!(res1.num_accepted_for_ars, parse_i32(&rn[3]));
    assert_eq!(res1.ierr, parse_i32(&rn[4]));
    assert_eq!(evals, parse_i32(&rn[5]));
    assert_eq!(xf[0].to_bits(), hex64(&rn[6]));
    assert_eq!(xf[1].to_bits(), hex64(&rn[7]));
    assert_eq!(res1.f_final().unwrap().to_bits(), hex64(&rn[8]));

    let rd = feed.next("SIMPLEX", "do_rosen");
    xf = [0.0; 2];
    smplx = [0.0; 6];
    farr = [0.0; 3];
    seed = 98765;
    let mut setup2 = setup1;
    setup2.x_atol = 1.0e-6;
    setup2.x_rtol = 1.0e-6;
    setup2.iter_max = 150;
    setup2.fcn_calls_max = 300;
    setup2.centroid_weight_power = 1.0;
    setup2.adaptive_random_search = true;
    let mut sim_fcn2 =
        |_n: usize, x: &[f64], _op: i32, ierr: &mut i32| -> f64 {
            *ierr = 0;
            let t1 = x[1] - x[0] * x[0];
            let t2 = 1.0 - x[0];
            100.0 * t1 * t1 + t2 * t2
        };
    let res2 = do_simplex(
        &setup2,
        &mut xf,
        &mut smplx,
        &mut farr,
        &mut seed,
        &mut sim_fcn2,
    )
    .unwrap();
    assert_eq!(res2.num_iters, parse_i32(&rd[0]));
    assert_eq!(res2.num_fcn_calls, parse_i32(&rd[1]));
    assert_eq!(res2.num_fcn_calls_for_ars, parse_i32(&rd[2]));
    assert_eq!(res2.num_accepted_for_ars, parse_i32(&rd[3]));
    assert_eq!(res2.ierr, parse_i32(&rd[4]));
    assert_eq!(seed, parse_i32(&rd[5]));
    assert_eq!(xf[0].to_bits(), hex64(&rd[6]));
    assert_eq!(xf[1].to_bits(), hex64(&rd[7]));
    assert_eq!(res2.f_final().unwrap().to_bits(), hex64(&rd[8]));
}

fn run_section_test(sections: &[&str], f: fn(&mut OracleFeed)) {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut feed = OracleFeed::parse_sections(sections);
        f(&mut feed);
        feed.assert_exhausted();
    });
}

#[test]
fn num_r2_01_acc_sum() {
    run_section_test(&["QUAD_SELF", "ACC_SUM"], verify_acc_sum);
}

#[test]
fn num_r2_02_acc_adr() {
    run_section_test(&["ACC_ADR"], verify_acc_adr);
}

#[test]
fn num_r2_03_search_qsort_rand_interp() {
    run_section_test(
        &["BS_SG", "QSORT", "RAND", "LINTERP", "TWOPC"],
        verify_search_qsort_rand_interp,
    );
}

#[test]
fn num_r2_04_intg_dense() {
    run_section_test(&["INTG", "DENSE"], verify_intg_dense);
}

#[test]
fn num_r2_05_root_solout() {
    run_section_test(&["ROOT", "SOLOUT_ROOT"], verify_root_solout);
}

#[test]
fn num_r2_06_ode_explicit() {
    run_section_test(
        &["ODE_HINIT", "DOPRI5", "DOP853", "DOPCOR", "DP86CO"],
        verify_ode_explicit,
    );
}

#[test]
fn num_r2_07_ros_implicit() {
    run_section_test(
        &[
            "ROS_COEFFS",
            "ROS_WS",
            "ISOLVE",
            "DO_ROS",
            "DO_RODAS",
            "ROSCOR",
        ],
        verify_ros_implicit,
    );
}

#[test]
fn num_r2_08_decsol_glue() {
    run_section_test(
        &[
            "DECOMR",
            "ESTRAD",
            "DECOMC",
            "SLVRAD",
            "DCSOL_DONE",
            "SLVROD",
        ],
        verify_decsol_glue,
    );
}

#[test]
fn num_r2_09_newton() {
    run_section_test(&["NEWTON_WS", "NEWT_DEF", "NEWTON"], verify_newton);
}

#[test]
fn num_r2_10_bobyqa_newuoa_simplex() {
    run_section_test(
        &["BOBYQA", "BOBYQA_U", "NEWUOA_U", "SIMPLEX"],
        verify_bobyqa_newuoa_simplex,
    );
}

#[test]
fn num_r2_oracles_all_rows_bit_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut feed = OracleFeed::parse();
        verify_acc_sum(&mut feed);
        verify_acc_adr(&mut feed);
        verify_search_qsort_rand_interp(&mut feed);
        verify_intg_dense(&mut feed);
        verify_root_solout(&mut feed);
        verify_ode_explicit(&mut feed);
        verify_ros_implicit(&mut feed);
        verify_decsol_glue(&mut feed);
        verify_newton(&mut feed);
        verify_bobyqa_newuoa_simplex(&mut feed);
        feed.assert_exhausted();
    });
}
