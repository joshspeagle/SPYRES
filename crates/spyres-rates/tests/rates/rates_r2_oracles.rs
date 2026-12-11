// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`0` ULP, `to_bits()`) parity tests against MESA 26.4.1
//! Round-2 wide-grid and edge-value oracles for `rates` (`#1524`).
//!
//! Every non-comment, non-header line of
//! `benchmarks/fortran_mesa/rates_r2_oracles/mesa_26_4_1_rates_r2_oracles.tsv`
//! must be parsed and checked unconditionally under [`NumericsMode::Strict`]
//! with zero tolerance, zero `is_nan()` shortcuts, and zero `$MESA_DIR`
//! runtime dependence.

use std::collections::HashMap;
use std::sync::Arc;

use spyres_chem::elements::get_partition_fcn_indx;
use spyres_chem::nuclides::NuclideCatalog;
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_rates::ecapnuc::eval_ecapnuc_rate;
use spyres_rates::loader::RatesCatalog;
use spyres_rates::ratelib::{
    eval_analytic_rate, rate_c12c12_fxt_multi, rate_o16o16g_fxt,
};
use spyres_rates::ratelib_unwired::{
    heavy_fxt, jina, light_and_cno, weak_and_utils,
};
use spyres_rates::rates_api::{
    assign_weights, create_reaction_handle, create_skip_warnings_dict,
    do_eval_reaclib_21, do_eval_reaclib_22, do_start_rates_def_init,
    eval_mazurek_rate, eval_n14_electron_capture_rate,
    eval_num_reaction_inputs, eval_num_reaction_outputs,
    get_num_reaction_inputs, get_num_reaction_outputs, get_reaction_handle,
    get_reverse_reaction_handle, rates_eval_reaclib_21, rates_eval_reaclib_22,
    rates_two_to_one_coeffs_for_reverse_factor,
    rates_two_to_one_reverse_factor,
    rates_two_to_two_coeffs_for_reverse_factor,
    rates_two_to_two_reverse_factor, rates_warning_init,
    reaclib_create_ec_handle, reaclib_create_handle,
    reaclib_create_reverse_handle, reaclib_create_wk_handle, reaction_handle,
    reverse_reaction_handle, screening_option_str, set_rattab_range,
    set_up_network_information, set_weight,
};
use spyres_rates::raw_rates::{
    eval_reaclib_handle, eval_reaction_raw,
    eval_reaction_raw_with_table_policy, get_reaclib_rate_and_dlnt,
    set_raw_rate, set_raw_rates, RateTable1D,
};
use spyres_rates::screen::{screen5_init_az_info, screen_pair};
use spyres_rates::tfactors::TFactors;
use spyres_rates::types::{RatesError, ScreeningMode};
use spyres_rates::user_tables::{parse_weak_rate_name, ActiveWeakTables};
use spyres_rates::weak::eval_weak_reaction_pair_ierr;

const R2_ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/rates_r2_oracles/mesa_26_4_1_rates_r2_oracles.tsv"
);

fn parse_hex_f64(tok: &str, ctx: &str) -> f64 {
    let hex = tok
        .strip_prefix("0x")
        .unwrap_or_else(|| panic!("{ctx}: missing 0x prefix in {tok:?}"));
    let bits = u64::from_str_radix(hex, 16)
        .unwrap_or_else(|e| panic!("{ctx}: invalid hex {tok:?}: {e}"));
    f64::from_bits(bits)
}

fn parse_i32(tok: &str, ctx: &str) -> i32 {
    tok.parse::<i32>()
        .unwrap_or_else(|e| panic!("{ctx}: invalid i32 {tok:?}: {e}"))
}

fn parse_usize(tok: &str, ctx: &str) -> usize {
    tok.parse::<usize>()
        .unwrap_or_else(|e| panic!("{ctx}: invalid usize {tok:?}: {e}"))
}

fn assert_bits(got: f64, want: f64, label: &str) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: got={got:.17e} (0x{:016X}) != want={want:.17e} (0x{:016X})",
        got.to_bits(),
        want.to_bits()
    );
}

fn assert_pair_bits(got: (f64, f64), want: (f64, f64), label: &str) {
    assert_bits(got.0, want.0, &format!("{label}.fr"));
    assert_bits(got.1, want.1, &format!("{label}.rr"));
}

fn build_tf_for_oracle(temp: f64, t9: f64) -> TFactors {
    if t9 > 0.0 && t9.is_finite() {
        return TFactors::from_log_t(spyres_math::log10(temp.max(1.0)), temp);
    }
    // Mirrors `make_raw_tf` in `gen_rates_r2_oracles.f90` for IEEE edge inputs
    // (`0.0`, `-0.0`, `+-Inf`, `NaN`, or negative cutoffs).
    let mut tf = TFactors::from_temp(1.0);
    tf.t9 = t9;
    tf.t9i = spyres_math::f_div_mesa(1.0, t9);
    if t9 == 0.0 || t9.is_infinite() || t9.is_nan() {
        tf.t913 = spyres_math::pow(t9, 1.0 / 3.0);
        tf.t923 = spyres_math::f_mul_mesa(tf.t913, tf.t913);
        tf.t943 = spyres_math::f_mul_mesa(t9, tf.t913);
        tf.t953 = spyres_math::f_mul_mesa(tf.t943, tf.t913);
        tf.t9113 = spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(t9, t9), t9),
            tf.t923,
        );
        tf.t9i13 = spyres_math::f_div_mesa(1.0, tf.t913);
        tf.t9i23 = spyres_math::f_div_mesa(1.0, tf.t923);
        tf.t9i32 = spyres_math::pow(tf.t9i, 1.5);
        tf.t9i54 = spyres_math::pow(tf.t9i, 1.25);
        tf.t92 = spyres_math::f_mul_mesa(t9, t9);
        tf.t93 = spyres_math::f_mul_mesa(tf.t92, t9);
        tf.t94 = spyres_math::f_mul_mesa(tf.t93, t9);
        tf.t95 = spyres_math::f_mul_mesa(tf.t94, t9);
        tf.t96 = spyres_math::f_mul_mesa(tf.t95, t9);
        tf.t912 = spyres_math::f_sqrt_mesa(t9);
        tf.t932 = spyres_math::f_mul_mesa(t9, tf.t912);
        tf.t952 = spyres_math::f_mul_mesa(tf.t92, tf.t912);
        tf.t972 = spyres_math::f_mul_mesa(tf.t93, tf.t912);
        tf.t973 = spyres_math::f_mul_mesa(tf.t92, tf.t913);
        tf.t916 = spyres_math::pow(t9, 1.0 / 6.0);
        tf.t976 = spyres_math::f_mul_mesa(t9, tf.t916);
        tf.t9i12 = spyres_math::f_div_mesa(1.0, tf.t912);
        tf.t9i2 = spyres_math::f_mul_mesa(tf.t9i, tf.t9i);
        tf.t9i3 = spyres_math::f_mul_mesa(tf.t9i2, tf.t9i);
        tf.t9i72 = spyres_math::f_mul_mesa(tf.t9i3, tf.t9i12);
        tf.t9i76 = spyres_math::f_div_mesa(tf.t9i, tf.t916);
        tf.ln_t9 = spyres_math::log(t9);
    }
    tf
}

fn dispatch_ratelib_ana(name: &str, tf: &TFactors, temp: f64) -> (f64, f64) {
    match name {
        "rate_al27pg_c96" => heavy_fxt::rate_al27pg_c96(tf),
        "rate_ar36ag_fxt" => heavy_fxt::rate_ar36ag_fxt(tf),
        "rate_ar36ap_fxt" => heavy_fxt::rate_ar36ap_fxt(tf),
        "rate_c12ag_fxt" => light_and_cno::rate_c12ag_fxt(tf),
        "rate_c12ag_kunz" => light_and_cno::rate_c12ag_kunz(tf),
        "rate_c12c12_fxt" => light_and_cno::rate_c12c12_fxt(tf),
        "rate_c12c12_fxt_basic" => light_and_cno::rate_c12c12_fxt_basic(tf),
        "rate_c12c12_fxt_multi" => {
            let direct = rate_c12c12_fxt_multi(tf);
            let via_op = eval_analytic_rate(7, tf);
            assert_pair_bits(direct, via_op, "rate_c12c12_fxt_multi_op7");
            direct
        }
        "rate_c12c12a_fxt" => light_and_cno::rate_c12c12a_fxt(tf),
        "rate_c12o16_to_mg24_fxt" => light_and_cno::rate_c12o16_to_mg24_fxt(tf),
        "rate_c12o16_to_si28_fxt" => light_and_cno::rate_c12o16_to_si28_fxt(tf),
        "rate_c12o16n" => light_and_cno::rate_c12o16n(tf),
        "rate_c12o16p" => light_and_cno::rate_c12o16p(tf),
        "rate_c12o16p_fxt" => light_and_cno::rate_c12o16p_fxt(tf),
        "rate_c13an_fxt" => light_and_cno::rate_c13an_fxt(tf),
        "rate_ca40ag_fxt" => heavy_fxt::rate_ca40ag_fxt(tf),
        "rate_ca40ap_fxt" => heavy_fxt::rate_ca40ap_fxt(tf),
        "rate_cl35pg_fxt" => heavy_fxt::rate_cl35pg_fxt(tf),
        "rate_co55pg_fxt" => heavy_fxt::rate_co55pg_fxt(tf),
        "rate_cr48ag_fxt" => heavy_fxt::rate_cr48ag_fxt(tf),
        "rate_cr48ap_fxt" => heavy_fxt::rate_cr48ap_fxt(tf),
        "rate_f18pa_wk82" => light_and_cno::rate_f18pa_wk82(tf),
        "rate_f19ap_cf88" => light_and_cno::rate_f19ap_cf88(tf),
        "rate_fe52ag_fxt" => heavy_fxt::rate_fe52ag_fxt(tf),
        "rate_fe52ap_fxt" => heavy_fxt::rate_fe52ap_fxt(tf),
        "rate_fe52ng_fxt" => heavy_fxt::rate_fe52ng_fxt(tf),
        "rate_fe53ng_fxt" => heavy_fxt::rate_fe53ng_fxt(tf),
        "rate_fe54pg_fxt" => heavy_fxt::rate_fe54pg_fxt(tf),
        "rate_k39pg_fxt" => heavy_fxt::rate_k39pg_fxt(tf),
        "rate_mg24ag_fxt" => heavy_fxt::rate_mg24ag_fxt(tf),
        "rate_mg24ap_fxt" => heavy_fxt::rate_mg24ap_fxt(tf),
        "rate_mn51pg_fxt" => heavy_fxt::rate_mn51pg_fxt(tf),
        "rate_n14pg_fxt" => light_and_cno::rate_n14pg_fxt(tf),
        "rate_ne18ap_fxt" => light_and_cno::rate_ne18ap_fxt(tf),
        "rate_ne19pg_fxt" => light_and_cno::rate_ne19pg_fxt(tf),
        "rate_o14ap_fxt" => light_and_cno::rate_o14ap_fxt(tf),
        "rate_o15ag_fxt" => light_and_cno::rate_o15ag_fxt(tf),
        "rate_o16o16_fxt" => light_and_cno::rate_o16o16_fxt(tf),
        "rate_o16o16a" => light_and_cno::rate_o16o16a(tf),
        "rate_o16o16a_fxt" => light_and_cno::rate_o16o16a_fxt(tf),
        "rate_o16o16g_fxt" => {
            let direct = rate_o16o16g_fxt(tf);
            let via_op = eval_analytic_rate(23, tf);
            assert_pair_bits(direct, via_op, "rate_o16o16g_fxt_op23");
            direct
        }
        "rate_o16o16p_fxt" => light_and_cno::rate_o16o16p_fxt(tf),
        "rate_p31pg_fxt" => heavy_fxt::rate_p31pg_fxt(tf),
        "rate_pp_fxt" => light_and_cno::rate_pp_fxt(tf),
        "rate_s32ag_fxt" => heavy_fxt::rate_s32ag_fxt(tf),
        "rate_s32ap_fxt" => heavy_fxt::rate_s32ap_fxt(tf),
        "rate_sc43pg_fxt" => heavy_fxt::rate_sc43pg_fxt(tf),
        "rate_si28ag_fxt" => heavy_fxt::rate_si28ag_fxt(tf),
        "rate_si28ap_fxt" => heavy_fxt::rate_si28ap_fxt(tf),
        "rate_ti44ag_fxt" => heavy_fxt::rate_ti44ag_fxt(tf),
        "rate_ti44ap_fxt" => heavy_fxt::rate_ti44ap_fxt(tf),
        "rate_tripalf_fxt" => light_and_cno::rate_tripalf_fxt(tf),
        "rate_tripalf_nacre" => light_and_cno::rate_tripalf_nacre(tf),
        "rate_tripalf_reaclib" => light_and_cno::rate_tripalf_reaclib(tf, temp)
            .expect("rate_tripalf_reaclib finite row"),
        "rate_v47pg_fxt" => heavy_fxt::rate_v47pg_fxt(tf),
        other => panic!("unhandled ratelib_ana function {other}"),
    }
}

fn dispatch_ratelib_jina(
    name: &str,
    tf: &TFactors,
) -> Result<(f64, f64), RatesError> {
    match name {
        "rate_ar36ag_jina" => jina::rate_ar36ag_jina(tf),
        "rate_b8_wk_he4_he4_jina" => Ok(jina::rate_b8_wk_he4_he4_jina(tf)),
        "rate_be7em_jina" => Ok(jina::rate_be7em_jina(tf)),
        "rate_be7pg_jina" => jina::rate_be7pg_jina(tf),
        "rate_c12c12a_jina" => jina::rate_c12c12a_jina(tf),
        "rate_c12c12p_jina" => jina::rate_c12c12p_jina(tf),
        "rate_c12o16_jina" => jina::rate_c12o16_jina(tf),
        "rate_c12pg_jina" => jina::rate_c12pg_jina(tf),
        "rate_c13an_jina" => jina::rate_c13an_jina(tf),
        "rate_c13pg_jina" => jina::rate_c13pg_jina(tf),
        "rate_ca40ag_jina" => jina::rate_ca40ag_jina(tf),
        "rate_co53pg_jina" => jina::rate_co53pg_jina(tf),
        "rate_co54pg_jina" => jina::rate_co54pg_jina(tf),
        "rate_cr48ag_jina" => jina::rate_cr48ag_jina(tf),
        "rate_dpg_jina" => jina::rate_dpg_jina(tf),
        "rate_f17ap_jina" => jina::rate_f17ap_jina(tf),
        "rate_f18pa_jina" => jina::rate_f18pa_jina(tf),
        "rate_f19ap_jina" => jina::rate_f19ap_jina(tf),
        "rate_f19pa_jina" => jina::rate_f19pa_jina(tf),
        "rate_fe52ag_jina" => jina::rate_fe52ag_jina(tf),
        "rate_fe54ag_jina" => jina::rate_fe54ag_jina(tf),
        "rate_fe56pg_jina" => jina::rate_fe56pg_jina(tf),
        "rate_ga62pg_jina" => jina::rate_ga62pg_jina(tf),
        "rate_ga63pg_jina" => jina::rate_ga63pg_jina(tf),
        "rate_he3he3_jina" => jina::rate_he3he3_jina(tf),
        "rate_he3he4_jina" => jina::rate_he3he4_jina(tf),
        "rate_hep_jina" => Ok(jina::rate_hep_jina(tf)),
        "rate_li7pa_jina" => jina::rate_li7pa_jina(tf),
        "rate_mg24ag_jina" => jina::rate_mg24ag_jina(tf),
        "rate_n13ap_jina" => jina::rate_n13ap_jina(tf),
        "rate_n13pg_jina" => jina::rate_n13pg_jina(tf),
        "rate_n14pg_jina" => jina::rate_n14pg_jina(tf),
        "rate_ne20ag_jina" => jina::rate_ne20ag_jina(tf),
        "rate_ne20pg_jina" => jina::rate_ne20pg_jina(tf),
        "rate_ne22ag_jina" => jina::rate_ne22ag_jina(tf),
        "rate_ne22pg_jina" => jina::rate_ne22pg_jina(tf),
        "rate_o14ag_jina" => jina::rate_o14ag_jina(tf),
        "rate_o14ap_jina" => jina::rate_o14ap_jina(tf),
        "rate_o15ag_jina" => jina::rate_o15ag_jina(tf),
        "rate_o16ag_jina" => jina::rate_o16ag_jina(tf),
        "rate_o16pg_jina" => jina::rate_o16pg_jina(tf),
        "rate_o17pa_jina" => jina::rate_o17pa_jina(tf),
        "rate_o18ag_jina" => jina::rate_o18ag_jina(tf),
        "rate_o18pa_jina" => jina::rate_o18pa_jina(tf),
        "rate_o18pg_jina" => jina::rate_o18pg_jina(tf),
        "rate_pep_jina" => Ok(jina::rate_pep_jina(tf)),
        "rate_pp_jina" => Ok(jina::rate_pp_jina(tf)),
        "rate_s32ag_jina" => jina::rate_s32ag_jina(tf),
        "rate_si28ag_jina" => jina::rate_si28ag_jina(tf),
        "rate_ti44ag_jina" => jina::rate_ti44ag_jina(tf),
        "rate_v44pg_jina" => jina::rate_v44pg_jina(tf),
        "rate_v45pg_jina" => jina::rate_v45pg_jina(tf),
        other => panic!("unhandled ratelib_jina function {other}"),
    }
}

fn parse_rxn_pair(rxn: &str) -> (Vec<&str>, Vec<&str>) {
    let (lhs, rhs) = rxn
        .split_once("->")
        .unwrap_or_else(|| panic!("invalid reaction arrow: {rxn:?}"));
    let ins: Vec<&str> = lhs.split(',').collect();
    let outs: Vec<&str> = rhs.split(',').collect();
    (ins, outs)
}

fn check_csv_ints(s: &str, ctx: &str) -> Vec<i32> {
    s.split(',').map(|x| parse_i32(x, ctx)).collect()
}

#[allow(clippy::too_many_lines)]
fn check_handle_row(section: &str, tag: &str, f: &[&str], line_no: usize) {
    let mut parts = tag.split('|');
    let rxn = parts.next().expect("rxn");
    let flag_str = parts.next().expect("flag");
    let rev_str = parts.next().expect("rev");
    assert_eq!(parts.next(), None, "line {line_no}: extra handle tag pipe");
    let (ins, outs) = parse_rxn_pair(rxn);
    let flag = flag_str.chars().next().expect("flag char");
    let rev = rev_str == "T";

    match section {
        "handle" => {
            assert_eq!(f.len(), 3, "line {line_no}: handle len");
            assert_eq!(
                jina::get1_reaction_handle(&ins, &outs, false, '-')
                    .expect("get1_reaction_handle"),
                f[0],
                "line {line_no}: get1"
            );
            assert_eq!(
                reaction_handle(&ins, &outs, '-').expect("reaction_handle"),
                f[1],
                "line {line_no}: reaction_handle"
            );
            assert_eq!(
                reaclib_create_handle(&ins, &outs)
                    .expect("reaclib_create_handle"),
                f[2],
                "line {line_no}: reaclib_create_handle"
            );
        }
        "handle_rev" => {
            assert_eq!(f.len(), 4, "line {line_no}: handle_rev len");
            assert_eq!(
                jina::get1_reaction_handle(&ins, &outs, true, '-')
                    .expect("get1 rev"),
                f[0],
                "line {line_no}: get1 rev"
            );
            assert_eq!(
                reverse_reaction_handle(&ins, &outs)
                    .expect("reverse_reaction_handle"),
                f[1],
                "line {line_no}: reverse_reaction_handle"
            );
            assert_eq!(
                reaclib_create_reverse_handle(&ins, &outs)
                    .expect("reaclib_create_reverse_handle"),
                f[2],
                "line {line_no}: reaclib_create_reverse_handle"
            );
            assert_eq!(
                get_reverse_reaction_handle(&ins, &outs)
                    .expect("get_reverse_reaction_handle"),
                f[3],
                "line {line_no}: get_reverse_reaction_handle"
            );
        }
        "handle_ec" => {
            assert_eq!(f.len(), 2, "line {line_no}: handle_ec len");
            assert_eq!(
                jina::get1_reaction_handle(&ins, &outs, false, 'e')
                    .expect("get1 ec"),
                f[0],
                "line {line_no}: get1 ec"
            );
            assert_eq!(
                reaclib_create_ec_handle(&ins, &outs)
                    .expect("reaclib_create_ec_handle"),
                f[1],
                "line {line_no}: reaclib_create_ec_handle"
            );
        }
        "handle_wk" => {
            assert_eq!(f.len(), 2, "line {line_no}: handle_wk len");
            assert_eq!(
                jina::get1_reaction_handle(&ins, &outs, false, 'w')
                    .expect("get1 wk"),
                f[0],
                "line {line_no}: get1 wk"
            );
            assert_eq!(
                reaclib_create_wk_handle(&ins, &outs)
                    .expect("reaclib_create_wk_handle"),
                f[1],
                "line {line_no}: reaclib_create_wk_handle"
            );
        }
        "handle_other" => {
            assert!(
                f.len() <= 1,
                "line {line_no}: handle_other len={}",
                f.len()
            );
            let want = f.first().copied().unwrap_or("");
            assert!(rev && (flag == 'e' || flag == 'w'));
            let got = jina::get1_reaction_handle(&ins, &outs, rev, flag)
                .unwrap_or_else(|e| format!("ERR:{e}"));
            assert_eq!(got, want, "line {line_no}: handle_other({tag})");
        }
        "handle_pub" => {
            assert!(f.len() <= 1, "line {line_no}: handle_pub len={}", f.len());
            let want = f.first().copied().unwrap_or("");
            let got = create_reaction_handle(&ins, &outs, rev, flag)
                .unwrap_or_else(|e| format!("ERR:{e}"));
            assert_eq!(got, want, "line {line_no}: handle_pub({tag})");
            if !rev {
                let got_g = get_reaction_handle(&ins, &outs, flag)
                    .unwrap_or_else(|e| format!("ERR:{e}"));
                assert_eq!(
                    got_g, want,
                    "line {line_no}: get_reaction_handle({tag})"
                );
            }
        }
        other => panic!("unexpected handle section {other}"),
    }
}

fn check_weaklib_row(tag: &str, f: &[&str], line_no: usize) {
    assert_eq!(f.len(), 8, "line {line_no}: eval_weaklib fields");
    let (id_part, suz_part) = tag.split_once('_').expect("eval_weaklib tag");
    let (lhs, rhs) = match id_part {
        "1" => ("n14", "c14"),
        "2" => ("f20", "ne20"),
        "3" => ("fe56", "mn56"),
        other => panic!("line {line_no}: unknown eval_weaklib pair {other}"),
    };
    let use_suzuki = match suz_part {
        "suzT" => true,
        "suzF" => false,
        other => panic!("line {line_no}: unknown suzuki flag {other}"),
    };
    let t9 = parse_hex_f64(f[0], "weaklib t9");
    let yeho = parse_hex_f64(f[1], "weaklib yeho");
    let want_ierr = parse_i32(f[2], "weaklib ierr");
    let (ev, got_ierr) =
        eval_weak_reaction_pair_ierr(lhs, rhs, t9, yeho, use_suzuki)
            .expect("eval_weak_reaction_pair_ierr");
    assert_eq!(
        i32::from(got_ierr),
        i32::from(want_ierr != 0),
        "line {line_no}: weaklib ierr (want {want_ierr})"
    );
    assert_bits(
        ev.lambda,
        parse_hex_f64(f[3], "lambda"),
        &format!("line {line_no}: weaklib lambda"),
    );
    assert_bits(
        ev.dlambda_dln_t,
        parse_hex_f64(f[4], "dlt"),
        &format!("line {line_no}: weaklib dlt"),
    );
    assert_bits(
        ev.dlambda_dln_rho,
        parse_hex_f64(f[5], "dlr"),
        &format!("line {line_no}: weaklib dlr"),
    );
    assert_bits(
        ev.q,
        parse_hex_f64(f[6], "qtot"),
        &format!("line {line_no}: weaklib qtot"),
    );
    assert_bits(
        ev.qneu,
        parse_hex_f64(f[7], "qneu"),
        &format!("line {line_no}: weaklib qneu"),
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_rates_r2_grid_and_edge_oracles_bit_exact() {
    with_numerics_mode(NumericsMode::Strict, || {
        let chem = NuclideCatalog::builtin_ref();
        let cat = RatesCatalog::builtin();
        let mazurek_coeffs = weak_and_utils::mazurek_init();

        let mut total_rows = 0usize;
        let mut consumed = 0usize;
        let mut raw_batch: Vec<(usize, f64, f64, usize)> = Vec::new();
        let mut assign_chapters = Vec::new();
        let mut assign_species = Vec::new();
        let mut assign_wants = Vec::new();
        let mut assign_lines = Vec::new();
        let empty_overrides: HashMap<String, Arc<RateTable1D>> = HashMap::new();

        for (idx, raw) in R2_ORACLE_TSV.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw.trim_end_matches('\r');
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed == "section\ttag\tpayload"
            {
                continue;
            }
            total_rows += 1;
            let cols: Vec<&str> = trimmed.split('\t').collect();
            assert!(
                cols.len() >= 3,
                "line {line_no}: expected >= 3 cols, got {cols:?}"
            );
            let section = cols[0];
            let tag = cols[1];
            let f = &cols[2..];

            match section {
                "pfc_indx" => {
                    assert_eq!(f.len(), 2, "line {line_no}: pfc_indx");
                    let t9 = parse_hex_f64(f[0], "pfc t9");
                    let want = parse_usize(f[1], "pfc indx");
                    let got = get_partition_fcn_indx(t9);
                    assert_eq!(
                        got,
                        want,
                        "line {line_no}: get_partition_fcn_indx(0x{:016X})",
                        t9.to_bits()
                    );
                }
                "ratelib_ana" => {
                    assert_eq!(f.len(), 4, "line {line_no}: ratelib_ana");
                    let temp = parse_hex_f64(f[0], "ana temp");
                    let t9 = parse_hex_f64(f[1], "ana t9");
                    let want = (
                        parse_hex_f64(f[2], "ana fr"),
                        parse_hex_f64(f[3], "ana rr"),
                    );
                    let tf = build_tf_for_oracle(temp, t9);
                    let got = dispatch_ratelib_ana(tag, &tf, temp);
                    assert_pair_bits(
                        got,
                        want,
                        &format!("line {line_no}: {tag}(T9={t9:.6e})"),
                    );
                }
                "ratelib_jina" => {
                    assert_eq!(f.len(), 4, "line {line_no}: ratelib_jina");
                    let temp = parse_hex_f64(f[0], "jina temp");
                    let t9 = parse_hex_f64(f[1], "jina t9");
                    let want = (
                        parse_hex_f64(f[2], "jina fr"),
                        parse_hex_f64(f[3], "jina rr"),
                    );
                    let tf = build_tf_for_oracle(temp, t9);
                    let got =
                        dispatch_ratelib_jina(tag, &tf).unwrap_or_else(|e| {
                            panic!("line {line_no}: {tag} failed: {e}")
                        });
                    assert_pair_bits(
                        got,
                        want,
                        &format!("line {line_no}: {tag}(T9={t9:.6e})"),
                    );
                }
                "ratelib_npa" => {
                    assert_eq!(f.len(), 8, "line {line_no}: ratelib_npa");
                    let temp = parse_hex_f64(f[0], "npa temp");
                    let t9 = parse_hex_f64(f[1], "npa t9");
                    let tf = build_tf_for_oracle(temp, t9);
                    let w1 = (
                        parse_hex_f64(f[2], "npa fr1"),
                        parse_hex_f64(f[3], "npa rr1"),
                    );
                    let w2 = (
                        parse_hex_f64(f[4], "npa fr2"),
                        parse_hex_f64(f[5], "npa rr2"),
                    );
                    let w3 = (
                        parse_hex_f64(f[6], "npa fr3"),
                        parse_hex_f64(f[7], "npa rr3"),
                    );
                    let (g1, g2, g3) = match tag {
                        "rate_c12c12npa" => light_and_cno::rate_c12c12npa(&tf),
                        "rate_c12o16npa" => light_and_cno::rate_c12o16npa(&tf),
                        other => panic!("line {line_no}: unknown npa {other}"),
                    };
                    assert_pair_bits(
                        g1,
                        w1,
                        &format!("line {line_no}: {tag}.1"),
                    );
                    assert_pair_bits(
                        g2,
                        w2,
                        &format!("line {line_no}: {tag}.2"),
                    );
                    assert_pair_bits(
                        g3,
                        w3,
                        &format!("line {line_no}: {tag}.3"),
                    );
                }
                "ratelib_npad" => {
                    assert_eq!(f.len(), 10, "line {line_no}: ratelib_npad");
                    let temp = parse_hex_f64(f[0], "npad temp");
                    let t9 = parse_hex_f64(f[1], "npad t9");
                    let tf = build_tf_for_oracle(temp, t9);
                    let (g1, g2, g3, g4) = light_and_cno::rate_o16o16npad(&tf);
                    assert_pair_bits(
                        g1,
                        (
                            parse_hex_f64(f[2], "fr1"),
                            parse_hex_f64(f[3], "rr1"),
                        ),
                        &format!("line {line_no}: npad.1"),
                    );
                    assert_pair_bits(
                        g2,
                        (
                            parse_hex_f64(f[4], "fr2"),
                            parse_hex_f64(f[5], "rr2"),
                        ),
                        &format!("line {line_no}: npad.2"),
                    );
                    assert_pair_bits(
                        g3,
                        (
                            parse_hex_f64(f[6], "fr3"),
                            parse_hex_f64(f[7], "rr3"),
                        ),
                        &format!("line {line_no}: npad.3"),
                    );
                    assert_pair_bits(
                        g4,
                        (
                            parse_hex_f64(f[8], "fr4"),
                            parse_hex_f64(f[9], "rr4"),
                        ),
                        &format!("line {line_no}: npad.4"),
                    );
                }
                "fowthrsh" => {
                    assert_eq!(f.len(), 2, "line {line_no}: fowthrsh");
                    let x = parse_hex_f64(f[0], "fowthrsh x");
                    let want = parse_hex_f64(f[1], "fowthrsh val");
                    let got = light_and_cno::fowthrsh(x);
                    assert_bits(
                        got,
                        want,
                        &format!(
                            "line {line_no}: fowthrsh(0x{:016X})",
                            x.to_bits()
                        ),
                    );
                }
                "do_reaclib" => {
                    assert_eq!(f.len(), 9, "line {line_no}: do_reaclib");
                    let t9 = parse_hex_f64(f[0], "do_reaclib t9");
                    let tf = build_tf_for_oracle(t9 * 1.0e9, t9);
                    let got = weak_and_utils::do_reaclib(
                        &tf,
                        parse_hex_f64(f[1], "a1"),
                        parse_hex_f64(f[2], "a2"),
                        parse_hex_f64(f[3], "a3"),
                        parse_hex_f64(f[4], "a4"),
                        parse_hex_f64(f[5], "a5"),
                        parse_hex_f64(f[6], "a6"),
                        parse_hex_f64(f[7], "a7"),
                    )
                    .expect("do_reaclib finite");
                    let want = parse_hex_f64(f[8], "do_reaclib want");
                    assert_bits(
                        got,
                        want,
                        &format!("line {line_no}: do_reaclib"),
                    );
                }
                "mazurek" => {
                    assert_eq!(f.len(), 8, "line {line_no}: mazurek");
                    let btemp = parse_hex_f64(f[0], "btemp");
                    let bden = parse_hex_f64(f[1], "bden");
                    let y56 = parse_hex_f64(f[2], "y56");
                    let ye = parse_hex_f64(f[3], "ye");
                    let w1 =
                        (parse_hex_f64(f[4], "r1"), parse_hex_f64(f[5], "s1"));
                    let w2 =
                        (parse_hex_f64(f[6], "r2"), parse_hex_f64(f[7], "s2"));
                    let g1 = weak_and_utils::mazurek(
                        &mazurek_coeffs,
                        btemp,
                        bden,
                        y56,
                        ye,
                    );
                    let g2 = eval_mazurek_rate(btemp, bden, y56, ye);
                    assert_pair_bits(
                        g1,
                        w1,
                        &format!("line {line_no}: mazurek"),
                    );
                    assert_pair_bits(
                        g2,
                        w2,
                        &format!("line {line_no}: eval_mazurek"),
                    );
                }
                "n14_ec" => {
                    assert_eq!(f.len(), 5, "line {line_no}: n14_ec");
                    let temp = parse_hex_f64(f[0], "temp");
                    let rho = parse_hex_f64(f[1], "rho");
                    let ue = parse_hex_f64(f[2], "ue");
                    let w1 = parse_hex_f64(f[3], "r1");
                    let w2 = parse_hex_f64(f[4], "r2");
                    let g1 = weak_and_utils::n14_electron_capture_rate(
                        temp, rho, ue,
                    );
                    let g2 = eval_n14_electron_capture_rate(temp, rho, ue);
                    assert_bits(g1, w1, &format!("line {line_no}: n14_ec"));
                    assert_bits(
                        g2,
                        w2,
                        &format!("line {line_no}: eval_n14_ec"),
                    );
                }
                "try1" => {
                    assert_eq!(f.len(), 5, "line {line_no}: try1");
                    let t9 = parse_hex_f64(f[0], "try1 t9");
                    let (ins, outs) = parse_rxn_pair(f[1]);
                    let want_ierr = parse_i32(f[2], "try1 ierr");
                    assert_eq!(
                        want_ierr, 0,
                        "line {line_no}: expected try1 hit"
                    );
                    let tf = build_tf_for_oracle(t9 * 1.0e9, t9);
                    let got = jina::try1_reaclib(&ins, &outs, &tf)
                        .unwrap_or_else(|e| panic!("line {line_no}: {e}"));
                    let want = (
                        parse_hex_f64(f[3], "try1 fr"),
                        parse_hex_f64(f[4], "try1 rr"),
                    );
                    assert_pair_bits(
                        got,
                        want,
                        &format!("line {line_no}: {tag}"),
                    );
                }
                "try1_miss" => {
                    assert_eq!(f.len(), 3, "line {line_no}: try1_miss");
                    let t9 = parse_hex_f64(f[0], "try1_miss t9");
                    let (ins, outs) = parse_rxn_pair(f[1]);
                    let want_ierr = parse_i32(f[2], "try1_miss ierr");
                    assert_ne!(want_ierr, 0);
                    let tf = build_tf_for_oracle(t9 * 1.0e9, t9);
                    assert!(
                        jina::try1_reaclib(&ins, &outs, &tf).is_err(),
                        "line {line_no}: try1_miss({tag}, {}) expected Err",
                        f[1]
                    );
                }
                "jina" => {
                    assert_eq!(f.len(), 4, "line {line_no}: jina");
                    let t9 = parse_hex_f64(f[0], "jina t9");
                    let (ins, outs) = parse_rxn_pair(f[1]);
                    let tf = build_tf_for_oracle(t9 * 1.0e9, t9);
                    let got = jina::eval_jina_reaclib(&ins, &outs, &tf)
                        .unwrap_or_else(|e| panic!("line {line_no}: {e}"));
                    let want = (
                        parse_hex_f64(f[2], "jina fr"),
                        parse_hex_f64(f[3], "jina rr"),
                    );
                    assert_pair_bits(
                        got,
                        want,
                        &format!("line {line_no}: {tag}"),
                    );
                }
                "reaclib_rate" => {
                    assert_eq!(f.len(), 4, "line {line_no}: reaclib_rate");
                    let t9 = parse_hex_f64(f[0], "t9");
                    assert_eq!(parse_i32(f[1], "ierr"), 0);
                    assert_eq!(tag, "r_c12_pg_n13");
                    let got = jina::reaclib_rate(&["c12", "h1"], &["n13"], t9)
                        .expect("reaclib_rate");
                    let want =
                        (parse_hex_f64(f[2], "fr"), parse_hex_f64(f[3], "rr"));
                    assert_pair_bits(got, want, &format!("line {line_no}: rl"));
                }
                "reaclib_rate_miss" => {
                    assert_eq!(f.len(), 1, "line {line_no}: reaclib_rate_miss");
                    assert_ne!(parse_i32(f[0], "ierr"), 0);
                    assert!(jina::reaclib_rate(&["c12", "c12"], &["n13"], 1.0)
                        .is_err());
                }
                "reaclib_handle" => {
                    assert_eq!(f.len(), 4, "line {line_no}: reaclib_handle");
                    let t9 = parse_hex_f64(f[0], "t9");
                    assert_eq!(parse_i32(f[1], "ierr"), 0);
                    let (fr, _, rr, _) = eval_reaclib_handle(tag, t9, true)
                        .expect("eval_reaclib_handle");
                    let want =
                        (parse_hex_f64(f[2], "fr"), parse_hex_f64(f[3], "rr"));
                    assert_pair_bits(
                        (fr, rr),
                        want,
                        &format!("line {line_no}: {tag}"),
                    );
                }
                "reaclib_dlnT" => {
                    assert_eq!(f.len(), 6, "line {line_no}: reaclib_dlnT");
                    let t9 = parse_hex_f64(f[0], "t9");
                    assert_eq!(parse_i32(f[1], "ierr"), 0);
                    let (fr, dfr, rr, drr) =
                        eval_reaclib_handle(tag, t9, false)
                            .expect("eval_reaclib_handle");
                    assert_bits(
                        fr,
                        parse_hex_f64(f[2], "fr"),
                        &format!("line {line_no}: dlnT fr"),
                    );
                    assert_bits(
                        dfr,
                        parse_hex_f64(f[3], "dfr"),
                        &format!("line {line_no}: dlnT dfr"),
                    );
                    assert_bits(
                        rr,
                        parse_hex_f64(f[4], "rr"),
                        &format!("line {line_no}: dlnT rr"),
                    );
                    assert_bits(
                        drr,
                        parse_hex_f64(f[5], "drr"),
                        &format!("line {line_no}: dlnT drr"),
                    );
                }
                "rates_def" => {
                    if tag == "do_start_rates_def_init" {
                        assert_eq!(f.len(), 5);
                        let init = do_start_rates_def_init();
                        assert_bits(
                            init.rattab.tlo,
                            parse_hex_f64(f[0], "tlo"),
                            "init.tlo",
                        );
                        assert_bits(
                            init.rattab.thi,
                            parse_hex_f64(f[1], "thi"),
                            "init.thi",
                        );
                        assert_bits(
                            init.rattab.tstp,
                            parse_hex_f64(f[2], "tstp"),
                            "init.tstp",
                        );
                        assert_eq!(
                            init.rattab.nrattab,
                            parse_i32(f[3], "nrattab")
                        );
                        assert_bits(
                            init.reaclib_min_t9,
                            parse_hex_f64(f[4], "min_t9"),
                            "init.reaclib_min_t9",
                        );
                    } else {
                        assert_eq!(f.len(), 4);
                        let r = match tag {
                            "set_rattab_range_wide" => {
                                set_rattab_range(5.0, 10.3)
                            }
                            "set_rattab_range_degen" => {
                                set_rattab_range(6.0, 6.0)
                            }
                            "set_rattab_range_inv" => {
                                set_rattab_range(8.0, 7.0)
                            }
                            other => panic!("unknown rates_def {other}"),
                        };
                        assert_bits(r.tlo, parse_hex_f64(f[0], "tlo"), tag);
                        assert_bits(r.thi, parse_hex_f64(f[1], "thi"), tag);
                        assert_bits(r.tstp, parse_hex_f64(f[2], "tstp"), tag);
                        assert_eq!(
                            r.nrattab,
                            parse_i32(f[3], "nrattab"),
                            "{tag}"
                        );
                    }
                }
                "screen_opt" => {
                    assert_eq!(f.len(), 2, "line {line_no}: screen_opt");
                    let want_code = parse_i32(f[0], "scr_code");
                    assert_eq!(parse_i32(f[1], "ierr"), 0);
                    let mode = ScreeningMode::from_mesa_option(tag)
                        .unwrap_or_else(|e| panic!("line {line_no}: {e}"));
                    let expected_mode = match want_code {
                        0 => ScreeningMode::NoScreening,
                        2 => ScreeningMode::Extended,
                        3 => ScreeningMode::Salpeter,
                        4 => ScreeningMode::Chugunov,
                        other => panic!("unexpected code {other}"),
                    };
                    assert_eq!(mode, expected_mode);
                    assert_eq!(
                        mode.to_mesa_option(),
                        screening_option_str(want_code)
                            .expect("screening_option_str")
                    );
                }
                "screen_opt_str" => {
                    assert_eq!(f.len(), 2, "line {line_no}: screen_opt_str");
                    let code = parse_i32(tag, "scr_code");
                    assert_eq!(parse_i32(f[1], "ierr"), 0);
                    assert_eq!(
                        screening_option_str(code)
                            .expect("screening_option_str"),
                        f[0]
                    );
                }
                "screen_opt_err" => {
                    assert_eq!(f.len(), 1);
                    assert_ne!(parse_i32(f[0], "ierr"), 0);
                    assert!(ScreeningMode::from_mesa_option(tag).is_err());
                }
                "warn_init" => {
                    assert_eq!(f.len(), 2);
                    let warn = f[0] == "T";
                    let max_logt = parse_hex_f64(f[1], "max_logt");
                    let s = rates_warning_init(warn, max_logt);
                    assert_eq!(s.warn_rates_for_high_temp, warn);
                    assert_bits(
                        s.max_safe_log_t_for_rates,
                        max_logt,
                        "max_safe_logt",
                    );
                }
                "skip_warn" => {
                    assert_eq!(f.len(), 1);
                    let want_found = parse_i32(f[0], "skip ierr") == 0;
                    let list = create_skip_warnings_dict(
                        "! MESA skip_warnings subset\nr_h1_wk_neut\nr_be10_pn_b10\n",
                    )
                    .expect("create_skip_warnings_dict");
                    assert_eq!(list.iter().any(|x| x == tag), want_found);
                }
                "num_io" => {
                    assert_eq!(f.len(), 7, "line {line_no}: num_io");
                    let ir = parse_usize(tag, "num_io ir");
                    let rxn_name = f[0];
                    let in_col = check_csv_ints(f[1], "inputs");
                    let out_col = check_csv_ints(f[2], "outputs");
                    let nin = parse_i32(f[3], "nin");
                    let nout = parse_i32(f[4], "nout");
                    let enin = parse_i32(f[5], "enin");
                    let enout = parse_i32(f[6], "enout");
                    assert_eq!(get_num_reaction_inputs(&in_col), nin);
                    assert_eq!(get_num_reaction_outputs(&out_col), nout);
                    assert_eq!(eval_num_reaction_inputs(&in_col), enin);
                    assert_eq!(eval_num_reaction_outputs(&out_col), enout);
                    if ir <= cat.reactions.len() {
                        let info = cat.reaction_by_id(ir).expect("rxn");
                        assert_eq!(info.name, rxn_name);
                    }
                }
                "reaclib_rev_chk" => {
                    assert_eq!(f.len(), 3, "line {line_no}: reaclib_rev_chk");
                    let rev_handle = f[1];
                    let found = parse_i32(f[2], "found");
                    if found == 1 {
                        assert!(
                            eval_reaclib_handle(rev_handle, 1.0, false).is_ok(),
                            "line {line_no}: missing reverse {rev_handle}"
                        );
                    } else {
                        assert_eq!(rev_handle, "");
                    }
                }
                "rev_2to1" => {
                    assert_eq!(f.len(), 8, "line {line_no}: rev_2to1");
                    let q_val = parse_hex_f64(f[0], "q");
                    let t9 = parse_hex_f64(f[1], "t9");
                    let t932 = parse_hex_f64(f[2], "t932");
                    let names: Vec<&str> = f[3].split(',').collect();
                    let masses = [
                        chem.get_by_name(names[0]).unwrap().w,
                        chem.get_by_name(names[1]).unwrap().w,
                        chem.get_by_name(names[2]).unwrap().w,
                    ];
                    let spin = [
                        chem.get_by_name(names[0]).unwrap().spin,
                        chem.get_by_name(names[1]).unwrap().spin,
                        chem.get_by_name(names[2]).unwrap().spin,
                    ];
                    let (coeff_a, coeff_b) =
                        rates_two_to_one_coeffs_for_reverse_factor(
                            q_val, &masses, &spin,
                        )
                        .expect("rev_2to1 coeffs");
                    let (rev, drev) = rates_two_to_one_reverse_factor(
                        q_val, t9, t932, &masses, &spin,
                    )
                    .expect("rev_2to1");
                    assert_bits(coeff_a, parse_hex_f64(f[4], "a"), "2to1 a");
                    assert_bits(coeff_b, parse_hex_f64(f[5], "b"), "2to1 b");
                    assert_bits(rev, parse_hex_f64(f[6], "rev"), "2to1 rev");
                    assert_bits(drev, parse_hex_f64(f[7], "drev"), "2to1 drev");
                }
                "rev_2to2" => {
                    assert_eq!(f.len(), 7, "line {line_no}: rev_2to2");
                    let q_val = parse_hex_f64(f[0], "q");
                    let t9 = parse_hex_f64(f[1], "t9");
                    let names: Vec<&str> = f[2].split(',').collect();
                    let masses = [
                        chem.get_by_name(names[0]).unwrap().w,
                        chem.get_by_name(names[1]).unwrap().w,
                        chem.get_by_name(names[2]).unwrap().w,
                        chem.get_by_name(names[3]).unwrap().w,
                    ];
                    let spin = [
                        chem.get_by_name(names[0]).unwrap().spin,
                        chem.get_by_name(names[1]).unwrap().spin,
                        chem.get_by_name(names[2]).unwrap().spin,
                        chem.get_by_name(names[3]).unwrap().spin,
                    ];
                    if q_val < 0.0 {
                        assert!(rates_two_to_two_coeffs_for_reverse_factor(
                            q_val, &masses, &spin
                        )
                        .is_err());
                        assert!(rates_two_to_two_reverse_factor(
                            q_val, t9, &masses, &spin
                        )
                        .is_err());
                    } else {
                        let (coeff_a, coeff_b) =
                            rates_two_to_two_coeffs_for_reverse_factor(
                                q_val, &masses, &spin,
                            )
                            .expect("rev_2to2 coeffs");
                        let (rev, drev) = rates_two_to_two_reverse_factor(
                            q_val, t9, &masses, &spin,
                        )
                        .expect("rev_2to2");
                        assert_bits(
                            coeff_a,
                            parse_hex_f64(f[3], "a"),
                            "2to2 a",
                        );
                        assert_bits(
                            coeff_b,
                            parse_hex_f64(f[4], "b"),
                            "2to2 b",
                        );
                        assert_bits(
                            rev,
                            parse_hex_f64(f[5], "rev"),
                            "2to2 rev",
                        );
                        assert_bits(
                            drev,
                            parse_hex_f64(f[6], "drev"),
                            "2to2 drev",
                        );
                    }
                }
                s if s.starts_with("handle") => {
                    check_handle_row(s, tag, f, line_no);
                }
                "net_info" => {
                    assert_eq!(f.len(), 5, "line {line_no}: net_info");
                    let nch = parse_usize(f[0], "nchapters");
                    let b1_lo = parse_i32(f[1], "b1_lo");
                    let b1_hi = parse_i32(f[2], "b1_hi");
                    let b4_lo = parse_i32(f[3], "b4_lo");
                    let b4_hi = parse_i32(f[4], "b4_hi");
                    assert_eq!(nch, 11);
                    let mut chapters = Vec::with_capacity(
                        usize::try_from(b4_hi).expect("b4_hi >= 0"),
                    );
                    chapters
                        .resize(usize::try_from(b1_hi).expect("b1_hi >= 0"), 1);
                    let mid_chs = [2, 3, 5, 6, 7, 8, 9, 10, 11];
                    let gap =
                        usize::try_from(b4_lo - 1 - b1_hi).expect("gap >= 0");
                    for (j, &ch) in mid_chs.iter().enumerate() {
                        let count = if j + 1 == mid_chs.len() {
                            gap - (mid_chs.len() - 1)
                        } else {
                            1
                        };
                        chapters.extend(std::iter::repeat_n(ch, count));
                    }
                    chapters.extend(std::iter::repeat_n(
                        4,
                        usize::try_from(b4_hi - b4_lo + 1).expect("b4 span"),
                    ));
                    let info = set_up_network_information(&chapters)
                        .expect("set_up_network_information");
                    assert_eq!(info.nchapters_included, nch);
                    assert_eq!(info.bookmarks[0][0], b1_lo);
                    assert_eq!(info.bookmarks[1][0], b1_hi);
                    assert_eq!(info.bookmarks[0][3], b4_lo);
                    assert_eq!(info.bookmarks[1][3], b4_hi);
                }
                "assign_wt" => {
                    assert_eq!(f.len(), 4, "line {line_no}: assign_wt");
                    assert!(
                        cat.reaclib_terms(tag).is_ok(),
                        "line {line_no}: reaclib_index({tag}) missing"
                    );
                    let ch = parse_i32(f[0], "ch");
                    let mut sp = [0_i32; 6];
                    for (j, name) in f[1].split(',').enumerate() {
                        sp[j] = if name == "-" {
                            -1
                        } else {
                            i32::try_from(
                                chem.get_by_name(name)
                                    .unwrap_or_else(|| {
                                        panic!("line {line_no}: iso {name}")
                                    })
                                    .chem_id,
                            )
                            .unwrap()
                        };
                    }
                    assign_chapters.push(ch);
                    assign_species.push(sp);
                    assign_wants.push((
                        parse_hex_f64(f[2], "wt"),
                        parse_hex_f64(f[3], "wt_rev"),
                    ));
                    assign_lines.push(line_no);
                }
                "eval_21" | "eval_22" => {
                    assert_eq!(f.len(), 12, "line {line_no}: eval_21/22");
                    let temp = parse_hex_f64(f[0], "temp");
                    let den = parse_hex_f64(f[1], "den");
                    let want_fwd = parse_hex_f64(f[2], "lam");
                    let want_fwd_dln = parse_hex_f64(f[3], "dlam");
                    let want_rev = parse_hex_f64(f[4], "rlam");
                    let want_rev_dln = parse_hex_f64(f[5], "drlam");
                    let ir = cat.reaction_id_by_name(tag).expect("rxn id");
                    let info = cat.reaction_by_id(ir).expect("rxn info");
                    let (got_fwd, got_fwd_dln, got_rev, got_rev_dln) =
                        eval_reaclib_handle(
                            &info.target_handle,
                            temp * 1.0e-9,
                            true,
                        )
                        .expect("eval_reaclib_handle");
                    assert_bits(
                        got_fwd,
                        want_fwd,
                        &format!("line {line_no}: lam"),
                    );
                    assert_bits(
                        got_fwd_dln,
                        want_fwd_dln,
                        &format!("line {line_no}: dlam"),
                    );
                    assert_bits(
                        got_rev,
                        want_rev,
                        &format!("line {line_no}: rlam"),
                    );
                    assert_bits(
                        got_rev_dln,
                        want_rev_dln,
                        &format!("line {line_no}: drlam"),
                    );
                    let rl = get_reaclib_rate_and_dlnt(ir, temp)
                        .expect("get_reaclib_rate_and_dlnt");
                    assert_bits(
                        rl.lambda,
                        want_fwd,
                        &format!("line {line_no}: get lam"),
                    );
                    assert_bits(
                        rl.dlambda_dln_t,
                        want_fwd_dln,
                        &format!("line {line_no}: get dlam"),
                    );
                    assert_bits(
                        rl.rlambda,
                        want_rev,
                        &format!("line {line_no}: get rlam"),
                    );
                    assert_bits(
                        rl.drlambda_dln_t,
                        want_rev_dln,
                        &format!("line {line_no}: get drlam"),
                    );
                    let mut fwd_do = [0.0; 3];
                    let mut rev_do = [0.0; 3];
                    let mut fwd_pub = [0.0; 3];
                    let mut rev_pub = [0.0; 3];
                    if section == "eval_21" {
                        do_eval_reaclib_21(
                            ir,
                            temp,
                            den,
                            &mut fwd_do,
                            &mut rev_do,
                        )
                        .expect("do_eval_reaclib_21");
                        rates_eval_reaclib_21(
                            ir,
                            temp,
                            den,
                            &mut fwd_pub,
                            &mut rev_pub,
                        )
                        .expect("rates_eval_reaclib_21");
                    } else {
                        do_eval_reaclib_22(
                            ir,
                            temp,
                            den,
                            &mut fwd_do,
                            &mut rev_do,
                        )
                        .expect("do_eval_reaclib_22");
                        rates_eval_reaclib_22(
                            ir,
                            temp,
                            den,
                            &mut fwd_pub,
                            &mut rev_pub,
                        )
                        .expect("rates_eval_reaclib_22");
                    }
                    for j in 0..3 {
                        let w_r = parse_hex_f64(f[6 + j], "rate_raw");
                        let w_v = parse_hex_f64(f[9 + j], "rev_raw");
                        assert_bits(
                            fwd_do[j],
                            w_r,
                            &format!("line {line_no}: do rr[{j}]"),
                        );
                        assert_bits(
                            fwd_pub[j],
                            w_r,
                            &format!("line {line_no}: rates rr[{j}]"),
                        );
                        assert_bits(
                            rev_do[j],
                            w_v,
                            &format!("line {line_no}: do rv[{j}]"),
                        );
                        assert_bits(
                            rev_pub[j],
                            w_v,
                            &format!("line {line_no}: rates rv[{j}]"),
                        );
                    }
                }
                "lookup_rate" => {
                    assert_eq!(f.len(), 1);
                    let want = parse_i32(f[0], "lookup_rate");
                    let got = cat.reaction_id_by_name(tag);
                    if want > 0 {
                        assert_eq!(
                            got,
                            Some(usize::try_from(want).expect("want > 0"))
                        );
                    } else {
                        assert_eq!(got, None);
                    }
                }
                "parse_wk" => {
                    assert_eq!(f.len(), 3, "line {line_no}: parse_wk");
                    let want_ierr = parse_i32(f[0], "parse_wk ierr");
                    let got = parse_weak_rate_name(tag);
                    if want_ierr == 0 {
                        assert_eq!(
                            got,
                            Some((f[1].to_string(), f[2].to_string())),
                            "line {line_no}: parse_wk({tag:?})"
                        );
                    } else {
                        assert_eq!(
                            got, None,
                            "line {line_no}: parse_wk err({tag:?})"
                        );
                    }
                }
                "raw_rates" => {
                    assert_eq!(f.len(), 2, "line {line_no}: raw_rates");
                    let temp = parse_hex_f64(f[0], "raw temp");
                    let want = parse_hex_f64(f[1], "raw val");
                    let ir = cat.reaction_id_by_name(tag).expect("raw id");
                    let tf = TFactors::from_temp(temp);
                    let got =
                        set_raw_rate(ir, temp, &tf).expect("set_raw_rate");
                    assert_bits(
                        got,
                        want,
                        &format!("line {line_no}: set_raw_rate({tag})"),
                    );
                    raw_batch.push((ir, temp, want, line_no));
                }
                "custom_rate_list" => {
                    assert_eq!(f.len(), 2, "line {line_no}: custom_rate_list");
                    assert_eq!(tag, "get_raw_r_c12_ag_o16");
                    assert_eq!(parse_i32(f[0], "ierr"), 0);
                    let want = parse_hex_f64(f[1], "raw val");
                    // Upstream `gen_rates_r2_oracles.f90` evaluates `10.0d0**8.5d0`
                    // as gfortran's constant-folded `10^8 * sqrt(10)` (`0x41B2D940B6044F7E`).
                    let temp = 1.0e8 * 10.0_f64.sqrt();
                    let tf = TFactors::from_log_t(8.5, temp);
                    let info = cat
                        .reaction_by_id(
                            cat.reaction_id_by_name("r_c12_ag_o16")
                                .expect("c12_ag_o16"),
                        )
                        .expect("info");
                    let got = eval_reaction_raw(cat, info, temp, &tf)
                        .expect("eval_reaction_raw");
                    let via_policy = eval_reaction_raw_with_table_policy(
                        cat,
                        info,
                        temp,
                        &tf,
                        true,
                        &empty_overrides,
                        None,
                    )
                    .expect("policy");
                    assert_bits(got, want, "custom_rate_list get_raw");
                    assert_bits(via_policy, want, "policy get_raw");
                }
                "eval_weaklib" => check_weaklib_row(tag, f, line_no),
                "user_weak" => {
                    let active = ActiveWeakTables::default_builtin();
                    let w = active
                        .weak_by_pair("be7", "li7")
                        .expect("builtin be7->li7");
                    if tag == "be7_li7_dims" {
                        assert_eq!(f.len(), 2);
                        assert_eq!(w.t9s.len(), parse_usize(f[0], "nt9"));
                        assert_eq!(w.lyerhos.len(), parse_usize(f[1], "nlye"));
                    } else if tag == "be7_li7_vals" {
                        assert_eq!(f.len(), 5);
                        assert_bits(
                            w.t9s[0],
                            parse_hex_f64(f[0], "t9"),
                            "be7 t9",
                        );
                        assert_bits(
                            w.lyerhos[0],
                            parse_hex_f64(f[1], "lye"),
                            "be7 lye",
                        );
                        assert_bits(
                            w.ldecay[0],
                            parse_hex_f64(f[2], "ldecay"),
                            "be7 ldecay",
                        );
                        assert_bits(
                            w.lcapture[0],
                            parse_hex_f64(f[3], "lcap"),
                            "be7 lcapture",
                        );
                        assert_bits(
                            w.lneutrino[0],
                            parse_hex_f64(f[4], "lneu"),
                            "be7 lneutrino",
                        );
                    } else {
                        panic!("line {line_no}: unexpected user_weak {tag}");
                    }
                }
                "ecapnuc_hieta" => {
                    assert_eq!(f.len(), 7, "line {line_no}: ecapnuc_hieta");
                    let eta = parse_hex_f64(f[0], "eta");
                    let temp = parse_hex_f64(f[1], "temp");
                    let rho = parse_hex_f64(f[2], "rho");
                    let (rpen, rnep, spen, snep) =
                        eval_ecapnuc_rate(eta, temp, rho);
                    assert_bits(rpen, parse_hex_f64(f[3], "rpen"), "rpen");
                    assert_bits(rnep, parse_hex_f64(f[4], "rnep"), "rnep");
                    assert_bits(spen, parse_hex_f64(f[5], "spen"), "spen");
                    assert_bits(snep, parse_hex_f64(f[6], "snep"), "snep");
                }
                "screen_edge" => {
                    assert_eq!(f.len(), 6, "line {line_no}: screen_edge");
                    let (mode_s, pair_s) =
                        tag.split_once('_').expect("screen_edge tag");
                    let mode = match mode_s {
                        "1" => ScreeningMode::NoScreening,
                        "2" => ScreeningMode::Extended,
                        "3" => ScreeningMode::Salpeter,
                        "4" => ScreeningMode::Chugunov,
                        other => panic!("unknown screen mode {other}"),
                    };
                    let (a1, z1, a2, z2) = match pair_s {
                        "n_c12" => (1.0, 0.0, 12.0, 6.0),
                        "c12_c12" => (12.0, 6.0, 12.0, 6.0),
                        other => panic!("unknown screen pair {other}"),
                    };
                    let temp = parse_hex_f64(f[0], "temp");
                    let rho = parse_hex_f64(f[1], "rho");
                    assert_eq!(parse_i32(f[2], "ierr"), 0);
                    let _az = screen5_init_az_info(a1, z1, a2, z2);
                    let ev = screen_pair(
                        mode, temp, rho, 7.0, 14.0, 50.0, a1, z1, a2, z2,
                    );
                    assert_bits(
                        ev.scor,
                        parse_hex_f64(f[3], "scor"),
                        &format!("line {line_no}: {tag} scor"),
                    );
                    assert_bits(
                        ev.dscor_dt,
                        parse_hex_f64(f[4], "dsc_dt"),
                        &format!("line {line_no}: {tag} dsc_dt"),
                    );
                    assert_bits(
                        ev.dscor_dd,
                        parse_hex_f64(f[5], "dsc_dd"),
                        &format!("line {line_no}: {tag} dsc_dd"),
                    );
                }
                other => panic!("line {line_no}: unhandled section {other}"),
            }
            consumed += 1;
        }

        // Batch verify `assign_weights` + `set_weight` + `set_raw_rates`.
        let (wts, wt_revs) = assign_weights(&assign_chapters, &assign_species);
        for (i, ((&g_wt, &g_rev), &(w_wt, w_rev))) in wts
            .iter()
            .zip(wt_revs.iter())
            .zip(assign_wants.iter())
            .enumerate()
        {
            let ln = assign_lines[i];
            assert_bits(g_wt, w_wt, &format!("line {ln}: assign_wt"));
            assert_bits(g_rev, w_rev, &format!("line {ln}: assign_wt_rev"));
            let p = &assign_species[i];
            if assign_chapters[i] == 4 || assign_chapters[i] == 5 {
                let s = set_weight(p[0], p[1], -3, -4);
                assert_bits(s, w_wt, &format!("line {ln}: set_weight"));
            }
        }
        assert_eq!(raw_batch.len(), 30);
        let (raw_chunks, raw_rem) = raw_batch.as_chunks::<10>();
        assert_eq!(raw_rem, []);
        for chunk in raw_chunks {
            let temp = chunk[0].1;
            let tf = TFactors::from_temp(temp);
            let ids: Vec<usize> = chunk.iter().map(|c| c.0).collect();
            let got = set_raw_rates(&ids, temp, &tf).expect("set_raw_rates");
            for (j, &val) in got.iter().enumerate() {
                assert_bits(
                    val,
                    chunk[j].2,
                    &format!("line {}: set_raw_rates[{j}]", chunk[j].3),
                );
            }
        }

        assert!(consumed > 2800, "unexpectedly small TSV count: {consumed}");
        assert_eq!(consumed, total_rows, "every TSV data row must be consumed");
    });
}
