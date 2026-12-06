// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 hex parity tests for `#1250` (`W2-micro-kap`, `#700`-`#704`,
//! `#924`, `#1163`, `#1164`, `#1203`, `#1207`, `#1215`) against the committed
//! `libkap.a` oracle table `mesa_26_4_1_kap_parity_1250_oracles.tsv` (`212` rows),
//! plus runtime callback (`KapHooks`) and `DECISIONS #43` non-finite abort probes.

#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::{HashMap, HashSet};

use spyres_kap::loader::kap_tables;
use spyres_kap::spline::{get_output_string, locate_log};
use spyres_kap::{
    aesopus_get_with_data, combine_rad_with_conduction,
    combine_rad_with_conduction_with_hooks, compton_opacity,
    do_electron_conduction, get1_kap_co_results, get1_kap_fixed_metal_results,
    get_kap_low_t_results_with_hooks, get_kap_results, get_kap_results_blend_t,
    get_kap_results_with_hooks, kap_get_compton_opacity,
    kap_get_compton_opacity_with_hooks, kap_get_elect_cond_opacity,
    kap_get_elect_cond_opacity_with_hooks, kap_get_radiative_opacity,
    kap_get_radiative_opacity_with_hooks, kap_get_with_hooks, kapcn_get,
    resolve_aesopus_data, KapCoOption, KapConfig, KapError, KapHooks,
    KapLowTOption, KapOption,
};
use spyres_math::{exp10, log10, with_numerics_mode, NumericsMode};

const ORACLE_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/kap_parity_1250_oracles/mesa_26_4_1_kap_parity_1250_oracles.tsv"
);

#[derive(Debug)]
struct OracleTable {
    nums: HashMap<(String, String), u64>,
    strs: HashMap<String, (i32, String)>,
    errs: HashMap<String, (i32, i32, u64)>,
    total_rows: usize,
}

fn parse_hex(raw: &str) -> u64 {
    let hex_str = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    u64::from_str_radix(hex_str, 16)
        .unwrap_or_else(|e| panic!("invalid hex literal `{raw}`: {e}"))
}

fn load_oracle_table() -> OracleTable {
    let mut nums = HashMap::new();
    let mut strs = HashMap::new();
    let mut errs = HashMap::new();
    let mut total_rows = 0_usize;

    for line in ORACLE_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        total_rows += 1;
        match cols[0] {
            "NUM" => {
                assert_eq!(cols.len(), 6, "bad NUM row: {line}");
                let prev = nums.insert(
                    (cols[1].to_string(), cols[3].to_string()),
                    parse_hex(cols[4]),
                );
                assert!(
                    prev.is_none(),
                    "duplicate NUM key: {} {}",
                    cols[1],
                    cols[3]
                );
            }
            "STR" => {
                assert_eq!(cols.len(), 5, "bad STR row: {line}");
                let (code_s, rest) = cols[4]
                    .split_once(':')
                    .expect("expected code:[...]hex=... in STR row");
                let code: i32 = code_s.parse().expect("valid STR error code");
                let open = rest.find('[').expect("missing '[' in STR row");
                let close =
                    rest.rfind("]hex=").expect("missing ']hex=' in STR row");
                let text = rest[open + 1..close].trim().to_string();
                let prev = strs.insert(cols[1].to_string(), (code, text));
                assert!(prev.is_none(), "duplicate STR key: {}", cols[1]);
            }
            "ERR" => {
                assert_eq!(cols.len(), 6, "bad ERR row: {line}");
                let code: i32 = cols[2].parse().expect("valid ERR code");
                let aux_i: i32 = cols[3].parse().expect("valid ERR aux_int");
                let aux_hex = parse_hex(cols[4]);
                let prev =
                    errs.insert(cols[1].to_string(), (code, aux_i, aux_hex));
                assert!(prev.is_none(), "duplicate ERR key: {}", cols[1]);
            }
            other => panic!("unexpected TSV tag `{other}` in line: {line}"),
        }
    }

    OracleTable {
        nums,
        strs,
        errs,
        total_rows,
    }
}

fn assert_bit_or_nan(
    tbl: &OracleTable,
    checked_rows: &mut usize,
    seen_cases: &mut HashSet<String>,
    case_id: &str,
    field: &str,
    actual: f64,
) {
    let want_bits = *tbl
        .nums
        .get(&(case_id.to_string(), field.to_string()))
        .unwrap_or_else(|| panic!("missing oracle NUM ({case_id}, {field})"));
    let want = f64::from_bits(want_bits);
    *checked_rows += 1;
    seen_cases.insert(case_id.to_string());
    if want.is_nan() {
        assert!(
            actual.is_nan(),
            "{case_id}.{field}: expected NaN (0x{want_bits:016X}), got {actual} (0x{:016X})",
            actual.to_bits()
        );
    } else {
        assert_eq!(
            actual.to_bits(),
            want_bits,
            "{case_id}.{field}: bit mismatch: got {actual} (0x{:016X}), expected {want} (0x{want_bits:016X})",
            actual.to_bits()
        );
    }
}

fn mark_err_checked(
    tbl: &OracleTable,
    checked_rows: &mut usize,
    seen_cases: &mut HashSet<String>,
    case_id: &str,
    actual_code: i32,
    actual_aux: i32,
) {
    let &(want_code, want_aux, _) = tbl
        .errs
        .get(case_id)
        .unwrap_or_else(|| panic!("missing oracle ERR ({case_id})"));
    *checked_rows += 1;
    seen_cases.insert(case_id.to_string());
    assert_eq!(
        actual_code, want_code,
        "{case_id}: error code mismatch: got {actual_code}, expected {want_code}"
    );
    if want_aux != 0 {
        assert_eq!(
            actual_aux, want_aux,
            "{case_id}: aux int mismatch: got {actual_aux}, expected {want_aux}"
        );
    }
}

fn base_cfg() -> KapConfig {
    KapConfig {
        use_type2_opacities: false,
        kap_low_t_option: KapLowTOption::LowTFa05Gs98,
        ..KapConfig::default()
    }
}

#[test]
fn test_kap_parity_1250_all_212_oracles() {
    with_numerics_mode(NumericsMode::Strict, || {
        let tbl = load_oracle_table();
        let mut checked = 0_usize;
        let mut seen = HashSet::new();

        // 1. `get_output_string` (10 STR rows)
        let str_inputs: &[(&str, f64)] = &[
            ("str_zero", 0.0),
            ("str_neg_zero", -0.0),
            ("str_p02", 0.02),
            ("str_half", 0.5),
            ("str_one", 1.0),
            ("str_neg_p01", -0.01),
            ("str_gt_one", 1.01),
            ("str_nan", f64::NAN),
            ("str_pos_inf", f64::INFINITY),
            ("str_neg_inf", f64::NEG_INFINITY),
        ];
        for &(cid, val) in str_inputs {
            let (want_code, want_text) = tbl
                .strs
                .get(cid)
                .unwrap_or_else(|| panic!("missing STR {cid}"));
            checked += 1;
            seen.insert(cid.to_string());
            match get_output_string(val) {
                Ok(txt) => {
                    assert_eq!(*want_code, 0, "{cid}: expected err");
                    assert_eq!(&txt, want_text, "{cid}: text mismatch");
                }
                Err(_) => {
                    assert_eq!(*want_code, -1, "{cid}: unexpected Err");
                }
            }
        }

        // 2. `locate_log` (10 ERR + 4 NUM rows)
        let unif = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0];
        let nonunif = [-8.0, -6.5, -5.0, -3.5, -2.0, -1.0];
        let nan_first = [f64::NAN, -7.0, -6.0, -5.0];
        let nan_last = [-8.0, -7.0, -6.0, f64::NAN];

        let r =
            locate_log(-8.0, -1.0, true, &unif, -1.0 - 5.0e-8, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            "log0",
            r.2,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            "log1",
            r.3,
        );

        let r =
            locate_log(-8.0, -1.0, true, &unif, -1.0 - 2.0e-7, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            "log0",
            r.2,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            "log1",
            r.3,
        );

        assert!(locate_log(-8.0, -1.0, true, &unif, -0.5, false).is_err());
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_oob_hi",
            -1,
            7,
        );

        assert!(
            locate_log(-8.0, -1.0, false, &nonunif, f64::NAN, true).is_err()
        );
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nonunif_nan",
            -1,
            -1,
        );

        let r = locate_log(-8.0, -5.0, false, &nan_first, -5.5, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_logs1_nan",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );

        let r = locate_log(f64::NAN, -1.0, false, &unif, -5.5, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_min_in_nan",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );

        let r = locate_log(-8.0, f64::NAN, false, &unif, -5.5, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_max_in_nan",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );

        assert!(locate_log(-8.0, -5.0, false, &nan_last, -5.5, true).is_err());
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_logsn_nan",
            -1,
            -1,
        );

        let r =
            locate_log(-8.0, -1.0, true, &unif, f64::INFINITY, true).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_pinf",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );

        let r = locate_log(-8.0, -1.0, true, &unif, f64::NEG_INFINITY, true)
            .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_ninf",
            0,
            i32::try_from(r.0 + 1).unwrap(),
        );

        // 3. Conduction + Compton + `kap_lib` entrypoints
        let mut cfg_pot = base_cfg();
        cfg_pot.use_blouin_conductive_opacities = false;
        let cond_full_cases: &[(&str, bool, f64, f64, f64)] = &[
            ("cond_pot_ok", false, 1.2, 4.0, 7.0),
            ("cond_pot_zbar_nan", false, f64::NAN, 4.0, 7.0),
            ("cond_pot_zbar_neg", false, -1.0, 4.0, 7.0),
            ("cond_pot_zbar_hi", false, 100.0, 4.0, 7.0),
            ("cond_pot_clip_lo_rho_hi_t", false, 2.0, -8.0, 12.0),
            ("cond_blouin_active", true, 1.5, 1.0, 6.0),
            ("cond_blouin_fallback", true, 6.0, 4.0, 7.0),
        ];
        for &(cid, blouin, zbar, lr, lt) in cond_full_cases {
            let mut c = base_cfg();
            c.use_blouin_conductive_opacities = blouin;
            let (k, dr, dt) = do_electron_conduction(&c, zbar, lr, lt).unwrap();
            mark_err_checked(&tbl, &mut checked, &mut seen, cid, 0, 0);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        let mut cfg_bl = base_cfg();
        cfg_bl.use_blouin_conductive_opacities = true;
        let (k, dr, dt) =
            kap_get_elect_cond_opacity(&cfg_bl, 1.5, 1.0, 6.0).unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "dlnt",
            dt,
        );

        let (k, dr, dt) =
            compton_opacity(1.0e-4, 1.0e8, -0.5, 0.01, -0.02, -3.0, 0.5, -0.4);
        mark_err_checked(&tbl, &mut checked, &mut seen, "compton_std", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            "dlnt",
            dt,
        );

        let (k, _, _) = kap_get_compton_opacity(
            &cfg_bl, 1.0e-4, 1.0e8, -0.5, 0.01, -0.02, -3.0, 0.5, -0.4,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_compton",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_compton",
            "kap",
            k,
        );

        let cond_kap_only: &[(&str, bool, f64)] = &[
            ("cond_blouin_zbar_n0", true, -0.0),
            ("cond_blouin_zbar_ninf", true, f64::NEG_INFINITY),
            ("cond_pot_zbar_n0", false, -0.0),
            ("cond_pot_zbar_pinf", false, f64::INFINITY),
            ("cond_pot_zbar_ninf", false, f64::NEG_INFINITY),
        ];
        for &(cid, blouin, zbar) in cond_kap_only {
            let mut c = base_cfg();
            c.use_blouin_conductive_opacities = blouin;
            let (k, _, _) = do_electron_conduction(&c, zbar, 4.0, 7.0).unwrap();
            mark_err_checked(&tbl, &mut checked, &mut seen, cid, 0, 0);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "kap", k);
        }

        let (k, dr, dt) = compton_opacity(
            1.0e-4,
            f64::NAN,
            -0.5,
            0.01,
            -0.02,
            -3.0,
            0.5,
            -0.4,
        );
        mark_err_checked(&tbl, &mut checked, &mut seen, "compton_t_nan", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            "dlnt",
            dt,
        );

        // 4. Fixed-metal + CO-enhanced
        let mut cfg_lin = base_cfg();
        cfg_lin.cubic_interpolation_in_x = false;
        cfg_lin.cubic_interpolation_in_z = false;
        let (lk, dr, dt) = get1_kap_fixed_metal_results(
            &cfg_lin, "gs98", 0.018, 0.7, -6.0, 6.0,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "fixed_gs98_lin", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            "logk",
            lk,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            "dlnt",
            dt,
        );

        let mut cfg_cub = base_cfg();
        cfg_cub.cubic_interpolation_in_x = true;
        cfg_cub.cubic_interpolation_in_z = true;
        let (lk, dr, dt) = get1_kap_fixed_metal_results(
            &cfg_cub, "gs98", 0.018, 0.7, -6.0, 6.0,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "fixed_gs98_cub", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "logk",
            lk,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "dlnt",
            dt,
        );

        let (lk, dr, dt) =
            get1_kap_fixed_metal_results(&cfg_cub, "gs98", 0.02, 0.7, 5.0, 6.0)
                .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "logk",
            lk,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "dlnt",
            dt,
        );

        assert!(get1_kap_fixed_metal_results(
            &cfg_cub, "gs98", 0.02, 0.7, -6.0, 9.0
        )
        .is_err());
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_oob_logt_hi",
            -1,
            0,
        );

        let (lk, dr, dt) = get1_kap_fixed_metal_results(
            &cfg_cub,
            "gs98",
            0.02,
            f64::NAN,
            -6.0,
            6.0,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "fixed_x_nan", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            "logk",
            lk,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            "dlnt",
            dt,
        );

        let co_cases: &[(&str, f64, f64, f64, f64)] = &[
            ("co_neg_dxco_cub", 0.018, 0.0, -0.01, -0.0),
            ("co_dxc_nan", 0.018, 0.0, f64::NAN, 0.01),
            ("co_renorm_gt_max", 0.02, 0.1, 0.7, 0.5),
            ("co_dxc_gt_dxo", 0.02, 0.0, 0.021, 0.019),
            ("co_dxo_gt_dxc", 0.02, 0.0, 0.015, 0.035),
            ("co_midline_exact", 0.02, 0.0, 0.03, 0.03),
            ("co_x_nan", 0.02, f64::NAN, 0.02, 0.02),
        ];
        for &(cid, zb, x, dxc, dxo) in co_cases {
            let (lk, dr, dt) =
                get1_kap_co_results(&cfg_cub, zb, x, dxc, dxo, -6.0, 6.0)
                    .unwrap();
            mark_err_checked(&tbl, &mut checked, &mut seen, cid, 0, 0);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "logk", lk);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        // 5. kapCN + AESOPUS
        let kapcn_full_cases: &[(&str, f64, f64, f64, f64)] = &[
            ("kapcn_exact_z", 0.02, 0.7, 1.0, 1.0),
            ("kapcn_interp_z", 0.015, 0.7, 1.5, 2.0),
            ("kapcn_z_nan", f64::NAN, 0.7, 1.0, 1.0),
            ("kapcn_xfc_nan_inf", 0.02, f64::NAN, f64::NAN, f64::INFINITY),
        ];
        for &(cid, z, x, fc, fn_val) in kapcn_full_cases {
            let (k, dr, dt) = kapcn_get(z, x, fc, fn_val, -8.0, 3.5).unwrap();
            mark_err_checked(&tbl, &mut checked, &mut seen, cid, 0, 0);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        let (k, _, _) =
            kapcn_get(f64::INFINITY, -0.0, -0.0, f64::NEG_INFINITY, -8.0, 3.5)
                .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "kapcn_inf_n0", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_inf_n0",
            "kap",
            k,
        );

        let (k, _, _) =
            kapcn_get(f64::NEG_INFINITY, 0.7, 1.0, 1.0, -8.0, 3.5).unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "kapcn_z_ninf", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_z_ninf",
            "kap",
            k,
        );

        let mut cfg_cn = base_cfg();
        cfg_cn.kap_low_t_option = KapLowTOption::KapCn;
        cfg_cn.zbase = 0.0;
        let (_, _, _, k, dr, dt) = get_kap_results_blend_t(
            &cfg_cn, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0, 3.5,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "dlnt",
            dt,
        );

        let (_, _, _, k, dr, dt) = get_kap_results_blend_t(
            &cfg_cn, 0.7, 0.01, 0.005, 0.002, 0.003, 0.0, -8.0, 3.5,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "dlnt",
            dt,
        );

        assert!(kapcn_get(0.02, 0.7, 1.0, 1.0, -30.0, 3.5).is_err());
        mark_err_checked(&tbl, &mut checked, &mut seen, "kapcn_oob", -1, 0);
        // Fortran `kapCN_get` initializes `kap = -1d0` on OOB (`-1.0` = `0xBFF0000000000000`);
        // Rust returns `Err(KapError::OutOfBounds)` without writing `-1.0`.
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_oob",
            "kap",
            -1.0,
        );

        let ka = resolve_aesopus_data("AESOPUS_AGSS09.h5").unwrap();
        let ae_full: &[(&str, f64, f64, f64, f64, f64)] = &[
            ("aesopus_std", 0.014, 0.7, 0.003, 0.001, 0.005),
            ("aesopus_z_lo", 1.0e-6, 0.7, 0.003, 0.001, 0.005),
            ("aesopus_xc0", 0.014, 0.7, 0.0, 0.001, 0.005),
            ("aesopus_xc0_xo0", 0.014, 0.7, 0.0, 0.001, 0.0),
            ("aesopus_z_nan", f64::NAN, 0.7, 0.003, 0.001, 0.005),
        ];
        for &(cid, zref, x, xc, xn, xo) in ae_full {
            let (k, dr, dt) =
                aesopus_get_with_data(&ka, zref, x, xc, xn, xo, -9.0, 3.5)
                    .unwrap();
            mark_err_checked(&tbl, &mut checked, &mut seen, cid, 0, 0);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bit_or_nan(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        let (k, _, _) = aesopus_get_with_data(
            &ka, 0.5, 0.7, 0.003, 0.001, 0.005, -9.0, 3.5,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "aesopus_z_hi", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "aesopus_z_hi",
            "kap",
            k,
        );

        assert!(aesopus_get_with_data(
            &ka, 0.014, 0.7, 0.003, 0.001, 0.005, -30.0, 3.5
        )
        .is_err());
        mark_err_checked(&tbl, &mut checked, &mut seen, "aesopus_oob", -1, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "aesopus_oob",
            "kap",
            -1.0,
        );

        // 6. Blend, high-T Type 2, `get_kap_results` (#1215), `combine_rad_with_conduction`, `OP_a09`
        let mut cfg_b = base_cfg();
        cfg_b.kap_blend_log_t_lower_bdy = f64::NAN;
        let (fl, fh, _, k, dr, dt) = get_kap_results_blend_t(
            &cfg_b, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "f_low",
            fl,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "f_high",
            fh,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "dlnt",
            dt,
        );

        cfg_b.kap_blend_log_t_lower_bdy = 3.80;
        cfg_b.kap_blend_log_t_upper_bdy = f64::NAN;
        let (_, _, _, k, _, _) = get_kap_results_blend_t(
            &cfg_b, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_upper_bdy_nan",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_upper_bdy_nan",
            "kap",
            k,
        );

        let mut cfg_t2 = base_cfg();
        cfg_t2.use_type2_opacities = true;
        cfg_t2.use_zbase_for_type1 = true;
        cfg_t2.zbase = 0.018;
        let (_, _, f_t2, k, dr, dt) = get_kap_results_blend_t(
            &cfg_t2, 0.0, 0.05, 0.02, 0.001, 0.02, 0.001, -6.0, 6.0,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "f_t2",
            f_t2,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "dlnt",
            dt,
        );

        let (_, _, f_t2, k, dr, dt) = get_kap_results_blend_t(
            &cfg_t2,
            0.0,
            f64::NAN,
            0.02,
            0.001,
            0.02,
            0.001,
            -6.0,
            6.0,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "hight_z_nan", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "f_t2",
            f_t2,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "dlnt",
            dt,
        );

        let (_, _, f_t2, k, dr, dt) = get_kap_results_blend_t(
            &cfg_t2,
            0.0,
            0.05,
            f64::NAN,
            0.001,
            0.02,
            0.001,
            -6.0,
            6.0,
        )
        .unwrap();
        mark_err_checked(&tbl, &mut checked, &mut seen, "hight_xc_nan", 0, 0);
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "f_t2",
            f_t2,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "dlnt",
            dt,
        );

        assert!(get_kap_results_blend_t(
            &cfg_t2,
            0.0,
            0.05,
            f64::INFINITY,
            0.001,
            0.02,
            0.001,
            -6.0,
            6.0,
        )
        .is_err());
        mark_err_checked(&tbl, &mut checked, &mut seen, "hight_xc_pinf", -1, 0);

        let cfg_rad = base_cfg();
        let (_, _, _, k, dr, dt) = kap_get_radiative_opacity(
            &cfg_rad, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "kap",
            k,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "dlnd",
            dr,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "dlnt",
            dt,
        );

        let mut cfg_nocond = base_cfg();
        cfg_nocond.include_electron_conduction = false;
        let out = get_kap_results(
            &cfg_nocond,
            f64::NAN,
            0.7,
            0.02,
            0.0,
            0.0,
            0.0,
            0.0,
            -6.0,
            6.0,
            -0.2,
            0.0,
            0.0,
            -10.0,
            0.0,
            0.0,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_zbar_nan_nocond",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_zbar_nan_nocond",
            "kap",
            out.kap,
        );

        let mut cfg_cond = base_cfg();
        cfg_cond.include_electron_conduction = true;
        let out = get_kap_results(
            &cfg_cond,
            1.1,
            f64::NAN,
            0.02,
            0.0,
            0.0,
            0.0,
            0.0,
            -6.0,
            6.0,
            -0.2,
            0.0,
            0.0,
            -10.0,
            0.0,
            0.0,
        )
        .unwrap();
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            0,
            0,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "kap",
            out.kap,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "dlnd",
            out.dlnkap_dln_rho,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "dlnt",
            out.dlnkap_dln_t,
        );

        assert!(combine_rad_with_conduction(
            &cfg_cond,
            -6.0,
            6.0,
            1.1,
            f64::NAN,
            0.0,
            0.0,
        )
        .is_err());
        mark_err_checked(
            &tbl,
            &mut checked,
            &mut seen,
            "combine_kaprad_nan",
            -1,
            0,
        );

        let mut cfg_op = base_cfg();
        cfg_op.kap_option = KapOption::OpA09;
        cfg_op.kap_co_option = KapCoOption::A09Co;
        let (lt_hi, lr_lo) =
            kap_tables().unwrap().compton_blend_bounds(&cfg_op).unwrap();
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "op_a09_compton_hi",
            "logt_compton_blend_hi",
            lt_hi,
        );
        assert_bit_or_nan(
            &tbl,
            &mut checked,
            &mut seen,
            "op_a09_compton_hi",
            "logr_compton_blend_lo",
            lr_lo,
        );

        assert_eq!(
            checked, tbl.total_rows,
            "all {} rows of mesa_26_4_1_kap_parity_1250_oracles.tsv must be verified (seen {})",
            tbl.total_rows,
            seen.len()
        );
    });
}

type RadHookResult = Result<(f64, f64, f64, f64, f64, f64), KapError>;

#[derive(Default)]
struct CountingHooks {
    ec: Option<Result<(f64, f64, f64), KapError>>,
    comp: Option<Result<(f64, f64, f64), KapError>>,
    rad: Option<RadHookResult>,
    low_t: Option<Result<(f64, f64, f64), KapError>>,
}

impl KapHooks for CountingHooks {
    fn other_elect_cond_opacity(
        &self,
        _cfg: &KapConfig,
        _zbar: f64,
        _log_rho: f64,
        _log_t: f64,
    ) -> Option<Result<(f64, f64, f64), KapError>> {
        self.ec.clone()
    }

    fn other_compton_opacity(
        &self,
        _cfg: &KapConfig,
        _rho: f64,
        _t: f64,
        _lnfree_e: f64,
        _d_lnfree_e_dln_rho: f64,
        _d_lnfree_e_dln_t: f64,
        _eta: f64,
        _d_eta_dln_rho: f64,
        _d_eta_dln_t: f64,
    ) -> Option<Result<(f64, f64, f64), KapError>> {
        self.comp.clone()
    }

    fn other_radiative_opacity(
        &self,
        _cfg: &KapConfig,
        _x: f64,
        _z: f64,
        _xc: f64,
        _xn: f64,
        _xo: f64,
        _xne: f64,
        _log_rho: f64,
        _log_t: f64,
    ) -> Option<Result<(f64, f64, f64, f64, f64, f64), KapError>> {
        self.rad.clone()
    }

    fn other_low_t_opacity(
        &self,
        _cfg: &KapConfig,
        _x: f64,
        _z: f64,
        _xc: f64,
        _xn: f64,
        _xo: f64,
        _log_rho: f64,
        _log_t: f64,
    ) -> Option<Result<(f64, f64, f64), KapError>> {
        self.low_t.clone()
    }
}

#[test]
fn test_kap_hooks_and_conduction_badness_contracts() {
    let mut cfg = base_cfg();
    cfg.include_electron_conduction = true;
    let empty_hooks = CountingHooks::default();

    // Empty hooks match built-in defaults bit for bit across all entrypoints.
    let base_eval = get_kap_results(
        &cfg, 1.1, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 8.5, -0.2, 0.01, -0.02,
        -5.0, 0.1, -0.2,
    )
    .unwrap();
    let hooked_eval = get_kap_results_with_hooks(
        &cfg,
        1.1,
        0.7,
        0.02,
        0.0,
        0.0,
        0.0,
        0.0,
        -6.0,
        8.5,
        -0.2,
        0.01,
        -0.02,
        -5.0,
        0.1,
        -0.2,
        Some(&empty_hooks),
    )
    .unwrap();
    assert_eq!(base_eval.kap.to_bits(), hooked_eval.kap.to_bits());
    assert_eq!(
        base_eval.dlnkap_dln_rho.to_bits(),
        hooked_eval.dlnkap_dln_rho.to_bits()
    );
    assert_eq!(
        base_eval.dlnkap_dln_t.to_bits(),
        hooked_eval.dlnkap_dln_t.to_bits()
    );

    // Override each hook individually and check error propagation & direct wrappers.
    let ec_hooks = CountingHooks {
        ec: Some(Ok((2.5, 0.2, -0.3))),
        ..Default::default()
    };
    assert_eq!(
        kap_get_elect_cond_opacity_with_hooks(
            &cfg,
            1.1,
            -6.0,
            6.0,
            Some(&ec_hooks)
        )
        .unwrap(),
        (2.5, 0.2, -0.3)
    );
    let comp_hooks = CountingHooks {
        comp: Some(Ok((0.4, 0.05, -0.05))),
        ..Default::default()
    };
    assert_eq!(
        kap_get_compton_opacity_with_hooks(
            &cfg,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            Some(&comp_hooks)
        )
        .unwrap(),
        (0.4, 0.05, -0.05)
    );
    let rad_hooks = CountingHooks {
        rad: Some(Ok((0.0, 1.0, 0.25, 1.2, 0.3, -0.4))),
        ..Default::default()
    };
    assert_eq!(
        kap_get_radiative_opacity_with_hooks(
            &cfg,
            0.7,
            0.02,
            0.0,
            0.0,
            0.0,
            0.0,
            -6.0,
            6.0,
            Some(&rad_hooks)
        )
        .unwrap(),
        (0.0, 1.0, 0.25, 1.2, 0.3, -0.4)
    );
    let low_hooks = CountingHooks {
        low_t: Some(Ok((3.3, 0.7, 1.1))),
        ..Default::default()
    };
    assert_eq!(
        get_kap_low_t_results_with_hooks(
            &cfg,
            0.7,
            0.02,
            0.0,
            0.0,
            0.0,
            -6.0,
            3.5,
            Some(&low_hooks)
        )
        .unwrap(),
        (3.3, 0.7, 1.1)
    );
    let mut cfg_no_ec = cfg.clone();
    cfg_no_ec.include_electron_conduction = false;
    let out_kg = kap_get_with_hooks(
        &cfg_no_ec,
        &[2, 7],
        &[0.7, 0.3],
        -6.0,
        3.5,
        -0.2,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
        Some(&low_hooks),
    )
    .unwrap();
    assert_eq!(out_kg.kap.to_bits(), exp10(log10(3.3)).to_bits());

    // `combine_rad_with_conduction` checks `is_bad(kap_ec)` and `is_bad(kap/dlnd/dlnt)` (#924.3, #700).
    let bad_ec = CountingHooks {
        ec: Some(Ok((f64::NAN, 0.0, 0.0))),
        ..Default::default()
    };
    assert!(matches!(
        combine_rad_with_conduction_with_hooks(
            &cfg,
            -6.0,
            6.0,
            1.1,
            1.0,
            0.0,
            0.0,
            Some(&bad_ec)
        ),
        Err(KapError::NumericalFailure(_))
    ));
    let bad_drho = CountingHooks {
        ec: Some(Ok((1.0, f64::INFINITY, 0.0))),
        ..Default::default()
    };
    assert!(matches!(
        combine_rad_with_conduction_with_hooks(
            &cfg,
            -6.0,
            6.0,
            1.1,
            1.0,
            0.0,
            0.0,
            Some(&bad_drho)
        ),
        Err(KapError::NumericalFailure(_))
    ));
    let bad_dt = CountingHooks {
        ec: Some(Ok((1.0, 0.0, f64::NAN))),
        ..Default::default()
    };
    assert!(matches!(
        combine_rad_with_conduction_with_hooks(
            &cfg,
            -6.0,
            6.0,
            1.1,
            1.0,
            0.0,
            0.0,
            Some(&bad_dt)
        ),
        Err(KapError::NumericalFailure(_))
    ));

    // When `include_electron_conduction` is false, `combine_rad_with_conduction` returns early.
    assert!(combine_rad_with_conduction(
        &cfg_no_ec,
        -6.0,
        6.0,
        1.1,
        f64::NAN,
        0.0,
        0.0
    )
    .unwrap()
    .0
    .is_nan());
}

#[test]
fn test_dec43_nonfinite_fortran_sigsegv_or_oob_guards() {
    let cfg = base_cfg();
    let unif = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0];
    let nonunif = [-8.0, -6.5, -5.0, -3.5, -2.0, -1.0];
    // Upstream `locate_log` (`kap_eval_support.f90:77-103`, `#701`, `#1242`):
    // `NaN log_find` fails in both evenly-spaced (`ili = true`) and `binary_search` (`ili = false`) branches.
    assert!(matches!(
        locate_log(-8.0, -1.0, true, &unif, f64::NAN, true),
        Err(KapError::OutOfBounds(_))
    ));
    assert!(matches!(
        locate_log(-8.0, -1.0, false, &nonunif, f64::NAN, true),
        Err(KapError::OutOfBounds(_))
    ));
    // Upstream `locate_log(ili=1)` hits `int(NaN)` SIGSEGV (`#1242`, `--probe eval_logrho_nan`).
    assert!(get_kap_results(
        &cfg,
        1.1,
        0.7,
        0.02,
        0.0,
        0.0,
        0.0,
        0.0,
        f64::NAN,
        6.0,
        -0.2,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
    )
    .is_err());
    // Upstream `kap_eval_fixed.f90:104-109` exits with `iz = num_Zs` on NaN `Z` and reads `z_tables(num_Zs + 1)` OOB (`#43`).
    assert!(matches!(
        get1_kap_fixed_metal_results(&cfg, "gs98", f64::NAN, 0.7, -6.0, 6.0),
        Err(KapError::OutOfBounds(_))
    ));
    // Upstream `kap_eval_co.f90:93-98` exits with `iz = num_Zs` on NaN `Zbase` and reads `ar(num_Zs + 1)` OOB (`#43`).
    assert!(matches!(
        get1_kap_co_results(&cfg, f64::NAN, 0.7, 0.01, 0.01, -6.0, 6.0),
        Err(KapError::OutOfBounds(_))
    ));
    // Upstream `kapCN_get(logRho = NaN)` hits `herm2xy_db int(NaN)` SIGSEGV (`bicub_db.f:2132,2152`, `#1242`, `--probe kapcn_logr_nan`).
    assert!(matches!(
        kapcn_get(0.02, 0.7, 1.0, 1.0, f64::NAN, 3.5),
        Err(KapError::NumericalFailure(_))
    ));
    // Upstream `Get1_kap_CO_Results(dXC = +Inf)` renorms to NaN `dXC`, exits `do idXC = 2, 8` with `9` and reads `CO_table_numbers(9, ...)` OOB (`--probe co_dxc_pinf`, `#43`).
    assert!(matches!(
        get1_kap_co_results(&cfg, 0.02, 0.0, f64::INFINITY, 0.01, -6.0, 6.0),
        Err(KapError::OutOfBounds(_))
    ));
    let ka = resolve_aesopus_data("AESOPUS_AGSS09.h5").unwrap();
    // Upstream `clipped_linear_weights` (`kap_aesopus.f90:544-545`) returns `loc = -1` on NaN `X` and reads `vec(-1)` OOB (`#43`, `#702`).
    assert!(matches!(
        aesopus_get_with_data(
            &ka,
            0.014,
            f64::NAN,
            0.003,
            0.001,
            0.005,
            -9.0,
            3.5
        ),
        Err(KapError::OutOfBounds(_))
    ));
    // Upstream `AESOPUS_interp_RT` -> `herm2xy_db` hits `int(NaN)` SIGSEGV (`bicub_db.f:2132,2152`, `#43`, `#1242`).
    assert!(matches!(
        aesopus_get_with_data(
            &ka,
            0.014,
            0.7,
            0.003,
            0.001,
            0.005,
            f64::NAN,
            3.5
        ),
        Err(KapError::NumericalFailure(_))
    ));
}
