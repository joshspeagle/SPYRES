// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact verification of Issue `#1161` EOS fixes against compiled MESA `26.4.1`
//! `libeos.a` hex oracles (`benchmarks/fortran_mesa/eos_parity_1161_oracles/`).

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{CRAD, ONE_THIRD};
use spyres_eos::tables_4d::EosDtXzTable;
use spyres_eos::types::I_LN_FREE_E;
use spyres_eos::{
    compute_ion_offset, compute_ion_offset_from_za, do_convert_helm_results,
    eos_dt_get, eos_pt_get, eval_cms_eos_from_weights, eval_helm_eos,
    eval_helm_eos_zones, format_xz_str, get1_eosdt_for_x, get1_eosdt_results,
    helmeos2, locate_log_q, locate_log_t, CmsConfig, CmsTableSet, EosConfig,
    EosDtTableKind, EosDtTableSet, EosError, HelmConfig, HelmTable,
    I_FRAC_HELM, I_LN_E, I_LN_PGAS, NUM_EOS_BASIC_RESULTS,
    NUM_EOS_D_DXA_RESULTS,
};
use spyres_math::{log10, pow4};
use spyres_utils::is_bad;

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/eos_parity_1161_oracles/mesa_26_4_1_eos_parity_1161_oracles.tsv"
));

fn num_oracle_bits(case: &str, role: &str, field: &str, part: &str) -> u64 {
    for line in ORACLE_TSV.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 6
            && cols[0] == "NUM"
            && cols[1] == case
            && cols[2] == role
            && cols[3] == field
            && cols[4] == part
        {
            let hex = cols[5].trim_start_matches("0x");
            return u64::from_str_radix(hex, 16)
                .expect("valid IEEE-754 hex column");
        }
    }
    panic!("missing NUM oracle row: {case} {role} {field} {part}");
}

fn err_oracle(case: &str) -> (i32, i32, u64) {
    for line in ORACLE_TSV.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 5 && cols[0] == "ERR" && cols[1] == case {
            let code = cols[2].parse::<i32>().expect("ierr_code");
            let aux_i = cols[3].parse::<i32>().expect("aux_int");
            let hex = cols[4].trim_start_matches("0x");
            let aux_bits = u64::from_str_radix(hex, 16).expect("aux_hex");
            return (code, aux_i, aux_bits);
        }
    }
    panic!("missing ERR oracle row: {case}");
}

fn str_oracles(case: &str) -> Vec<(u64, String)> {
    let mut rows = Vec::new();
    for line in ORACLE_TSV.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 5 && cols[0] == "STR" && cols[1] == case {
            let hex = cols[3].trim_start_matches("0x");
            let val_bits = u64::from_str_radix(hex, 16).expect("input_hex");
            rows.push((val_bits, cols[4].to_string()));
        }
    }
    assert!(!rows.is_empty(), "missing STR oracle rows for {case}");
    rows
}

fn assert_bits(label: &str, actual: f64, expected_bits: u64) {
    let actual_bits = actual.to_bits();
    assert_eq!(
        actual_bits,
        expected_bits,
        "{label}: expected {exp:.17e} (0x{expected_bits:016X}), got {actual:.17e} (0x{actual_bits:016X})",
        exp = f64::from_bits(expected_bits),
    );
}

fn solar7_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin();
    ["h1", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .into_iter()
        .map(|name| cat.get_by_name(name).expect(name).chem_id)
        .collect()
}

fn solar7_xa(x_in: f64, z_in: f64) -> [f64; 7] {
    let zf_c = 0.173_312;
    let zf_n = 0.053_177;
    let zf_o = 0.482_398;
    let zf_ne = 0.098_675;
    [
        x_in,
        1.0 - x_in - z_in,
        z_in * zf_c,
        z_in * zf_n,
        z_in * zf_o,
        z_in * zf_ne,
        z_in * (1.0 - zf_c - zf_n - zf_o - zf_ne),
    ]
}

#[test]
fn test_item1_cms_include_radiation_pow4_hex_parity() {
    let t = 3.33e7_f64;
    assert_bits(
        "T",
        t,
        num_oracle_bits("item1_pow4_3p33e7", "in", "T", "val"),
    );
    assert_bits(
        "pow4(3.33e7)",
        pow4(t),
        num_oracle_bits("item1_pow4_3p33e7", "out", "pow4", "val"),
    );
    let prad = (ONE_THIRD * CRAD) * pow4(t);
    assert_bits(
        "prad(3.33e7)",
        prad,
        num_oracle_bits("item1_pow4_3p33e7", "out", "prad_pow4", "val"),
    );

    let cms_tables = CmsTableSet::builtin();
    let z_int = vec![1_usize, 2, 6, 7, 8, 10, 12];

    let check_case = |case_id: &str,
                      xh: f64,
                      _xa: &[f64],
                      rho: f64,
                      log_rho: f64,
                      include_radiation: bool| {
        let cfg = CmsConfig {
            include_radiation,
            ..CmsConfig::default()
        };
        let out = eval_cms_eos_from_weights(
            cms_tables,
            &cfg,
            xh,
            rho,
            log_rho,
            t,
            log10(t),
            &z_int,
        )
        .expect(case_id);
        for slot in 0..NUM_EOS_BASIC_RESULTS {
            let fld = format!("ch_{}", slot + 1);
            assert_bits(
                &format!("{case_id}.{fld}.val"),
                out.res[slot],
                num_oracle_bits(case_id, "out", &fld, "val"),
            );
            assert_bits(
                &format!("{case_id}.{fld}.dlnd"),
                out.d_dlnd[slot],
                num_oracle_bits(case_id, "out", &fld, "dlnd"),
            );
            assert_bits(
                &format!("{case_id}.{fld}.dlnt"),
                out.d_dln_t[slot],
                num_oracle_bits(case_id, "out", &fld, "dlnt"),
            );
        }
    };

    let xa_70 = solar7_xa(0.70, 0.0);
    check_case(
        "item1_cms_norad_3p33e7_rho10",
        0.70,
        &xa_70,
        10.0,
        1.0,
        false,
    );
    check_case("item1_cms_rad_3p33e7_rho10", 0.70, &xa_70, 10.0, 1.0, true);

    let xa_h = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    check_case(
        "item1_cms_pureH_norad_3p33e7_rho1",
        1.0,
        &xa_h,
        1.0,
        0.0,
        false,
    );
    check_case(
        "item1_cms_pureH_rad_3p33e7_rho1",
        1.0,
        &xa_h,
        1.0,
        0.0,
        true,
    );
}

#[test]
fn test_item2_format_xz_str_matches_fortran_setstr() {
    for (val_bits, expected_str) in str_oracles("item2_setstr") {
        let v = f64::from_bits(val_bits);
        assert_eq!(
            format_xz_str(v),
            expected_str,
            "format_xz_str({v:?} / 0x{val_bits:016X})"
        );
    }
    assert_eq!(format_xz_str(f64::NAN), "0*");
}

#[test]
fn test_item3_axis_overflow_nan_and_dt_guards() {
    let tables = EosDtTableSet::builtin();
    let free_tbl = tables
        .get_table(EosDtTableKind::FreeEos, 1, 1)
        .expect("FreeEOS (1, 1)");

    let (code_q, logq_idx, logq_bits) = err_oracle("item3_locate_logQ_0");
    assert_eq!(code_q, 0);
    let (iq, lq0, _, _) = locate_log_q(&free_tbl, 0.0, true).expect("nominal");
    assert_eq!(Ok(iq), usize::try_from(logq_idx));
    assert_bits("locate_log_q(0.0).logQ0", lq0, logq_bits);

    let (code_t, temp_idx, temp_bits) = err_oracle("item3_locate_logT_5");
    assert_eq!(code_t, 0);
    let (it, lt0, _, _) = locate_log_t(&free_tbl, 5.0, true).expect("nominal");
    assert_eq!(Ok(it), usize::try_from(temp_idx));
    assert_bits("locate_log_t(5.0).logT0", lt0, temp_bits);

    for bad in [
        1.0e19_f64,
        -1.0e19_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let err_q = locate_log_q(&free_tbl, bad, true)
            .expect_err("extreme/non-finite logQ must error");
        assert!(matches!(err_q, EosError::OffTable { .. }));
        let err_t = locate_log_t(&free_tbl, bad, true)
            .expect_err("extreme/non-finite logT must error");
        assert!(matches!(err_t, EosError::OffTable { .. }));
    }

    // CMS axis locator must not panic in debug mode on +Inf/NaN/1e19.
    let cms_tables = CmsTableSet::builtin();
    let z_int = [1_usize];
    let cfg = CmsConfig::default();
    for bad in [
        1.0e19_f64,
        -1.0e19_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let out = eval_cms_eos_from_weights(
            cms_tables, &cfg, 1.0, 1.0, bad, 1.0e5, 5.0, &z_int,
        )
        .expect("CMS locate_cms_axis clamps box 1 without panicking");
        assert!(out.res[I_LN_PGAS].is_finite());

        let out_t = eval_cms_eos_from_weights(
            cms_tables, &cfg, 1.0, 1.0, 0.0, 1.0e5, bad, &z_int,
        )
        .expect("CMS locate_cms_axis clamps T box 1 without panicking");
        assert!(out_t.res[I_LN_PGAS].is_finite());
    }

    // `get1_eosdt_for_x`: `X = NaN` rejects cleanly via `ix_hi < 0` check instead of defaulting to (1, 3).
    let err_x_nan = get1_eosdt_for_x(
        tables,
        EosDtTableKind::FreeEos,
        1,
        f64::NAN,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect_err("X=NaN must error in get1_eosdt_for_x");
    assert!(matches!(err_x_nan, EosError::InvalidState { .. }));

    let err_res_x_nan = get1_eosdt_results(
        tables,
        EosDtTableKind::FreeEos,
        0.02,
        f64::NAN,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect_err("X=NaN must error in get1_eosdt_results");
    assert!(matches!(err_res_x_nan, EosError::InvalidState { .. }));

    // `get1_eosdt_results`: `Z = NaN` returns `Ok` with `NaN` matching `libeos.a`.
    let (res_z_nan, _, _) = get1_eosdt_results(
        tables,
        EosDtTableKind::FreeEos,
        f64::NAN,
        0.70,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect("Z=NaN matches libeos.a returning Ok(NaN)");
    assert!(res_z_nan.res[I_LN_PGAS].is_nan());
}

fn build_logfree_e_oracle_ascii(tok: &str) -> String {
    use std::fmt::Write as _;
    let mut s = String::from(
        "   version   X   Z   num_logTs   logT_min   logT_max   del_logT   num_logQs   logQ_min   logQ_max   del_logQ\n\
            51   0.0000   0.0000   5   3.0000   7.0000   1.0000   5   -4.0000   0.0000   1.0000\n",
    );
    for iq in 1..=5_u8 {
        let lq = -4.0 + f64::from(iq - 1);
        if iq > 1 {
            s.push('\n');
        }
        let _ =
            writeln!(s, "\n       logQ = logRho - 2*logT + 12\n{lq:15.6}\n");
        s.push_str(
            "logT logPgas logE logS chiRho chiT Cp Cv dE_dRho dS_dT dS_dRho mu log_free_e gamma1 gamma3 grad_ad eta\n",
        );
        for jt in 1..=5_u8 {
            let lt = 3.0 + f64::from(jt - 1);
            let _ = write!(s, "{lt:6.2}");
            for k in 1..=16_usize {
                if k == 12 {
                    if iq == 2 && jt == 3 {
                        let _ = write!(s, " {tok}");
                    } else {
                        let fe_val = -3.0 + 0.25 * f64::from(iq - 1)
                            - 0.125 * f64::from(jt - 1)
                            + 0.0625 * f64::from((iq - 1) * (jt - 1));
                        let _ = write!(s, " {fe_val:10.4}");
                    }
                } else {
                    let _ = write!(s, " {:5.1}", 2.0_f64);
                }
            }
            s.push('\n');
        }
    }
    s
}

#[test]
fn test_item3_logfree_e_maxsd_and_check_xeos_matches_mesa_0ulp() {
    let base = I_LN_FREE_E * 4;
    for (tok, tag) in [
        ("NaN", "nan"),
        ("-Inf", "ninf"),
        ("Inf", "pinf"),
        ("-0.0", "nzero"),
        ("0.0", "pzero"),
    ] {
        let ascii = build_logfree_e_oracle_ascii(tok);
        let tbl = EosDtXzTable::from_ascii_reader(ascii.as_bytes())
            .unwrap_or_else(|e| panic!("from_ascii_reader({tok}) failed: {e}"));
        let dense = tbl.dense.as_ref().expect("dense vertices");
        let case_id = format!("item3_logfree_e_{tag}");
        for m in 0..4_usize {
            let fld_v = format!("v12_m{}", m + 1);
            assert_bits(
                &format!("{case_id}.{fld_v}"),
                dense[7].coeffs[base + m],
                num_oracle_bits(&case_id, "out", &fld_v, "val"),
            );
            let fld_nb = format!("nb00_m{}", m + 1);
            assert_bits(
                &format!("{case_id}.{fld_nb}"),
                dense[0].coeffs[base + m],
                num_oracle_bits(&case_id, "out", &fld_nb, "val"),
            );
        }
    }
}

fn custom_dt_table_set(tables: &EosDtTableSet) -> EosDtTableSet {
    let mut set = tables.data_dir.as_deref().map_or_else(
        || {
            let d = std::env::var_os("SPYRES_DATA_DIR").unwrap_or_default();
            EosDtTableSet::with_data_dir(d)
        },
        EosDtTableSet::with_data_dir,
    );
    if set.data_dir.as_deref() == Some(std::path::Path::new("")) {
        set.data_dir = None;
    }
    set
}

#[test]
fn test_item3_get1_eosdt_dt_xz_guards() {
    // Custom `DtXzInfo` & `is_bad(d_dX[0])` guard checks (`Xs_for_Z(1, iz) == 0`,
    // `nZs < 3`, `zs[0] == 0`, uniform spacing, non-finite `d_dX[0]`).
    let tables = EosDtTableSet::builtin();
    let mut bad_xs0 = custom_dt_table_set(tables);
    bad_xs0.free_xz.xs_for_z[0][0] = 0.05;
    let err_xs0 = get1_eosdt_for_x(
        &bad_xs0,
        EosDtTableKind::FreeEos,
        1,
        0.50,
        -2.0,
        6.0,
        false,
        1.0e-6,
    )
    .expect_err("Xs_for_Z(1, iz) != 0 must error");
    assert!(matches!(err_xs0, EosError::InvalidState { .. }));

    let mut bad_dup_lin = custom_dt_table_set(tables);
    bad_dup_lin.free_xz.xs_for_z[0] = vec![0.0, 0.0, 0.2];
    let err_bad_dx_lin = get1_eosdt_for_x(
        &bad_dup_lin,
        EosDtTableKind::FreeEos,
        1,
        0.0,
        -2.0,
        6.0,
        true,
        0.0,
    )
    .expect_err("is_bad(d_dX[0]) in do_linear must error");
    assert!(matches!(err_bad_dx_lin, EosError::InvalidState { .. }));

    let mut bad_dup_quad = custom_dt_table_set(tables);
    bad_dup_quad.free_xz.xs_for_z[0] = vec![0.0, 0.0, 0.0, 0.2];
    let err_bad_dx_quad = get1_eosdt_for_x(
        &bad_dup_quad,
        EosDtTableKind::FreeEos,
        1,
        0.0,
        -2.0,
        6.0,
        false,
        0.0,
    )
    .expect_err("is_bad(d_dX[0]) in quadratic X interp must error");
    assert!(matches!(err_bad_dx_quad, EosError::InvalidState { .. }));

    let mut bad_nzs = custom_dt_table_set(tables);
    bad_nzs.free_xz.zs.truncate(2);
    assert!(matches!(
        get1_eosdt_results(
            &bad_nzs,
            EosDtTableKind::FreeEos,
            0.01,
            0.70,
            -2.0,
            6.0,
            false,
            1.0e-6
        ),
        Err(EosError::InvalidState { .. })
    ));

    let mut bad_z0 = custom_dt_table_set(tables);
    bad_z0.free_xz.zs[0] = 0.01;
    assert!(matches!(
        get1_eosdt_results(
            &bad_z0,
            EosDtTableKind::FreeEos,
            0.02,
            0.70,
            -2.0,
            6.0,
            false,
            1.0e-6
        ),
        Err(EosError::InvalidState { .. })
    ));

    let mut bad_step = custom_dt_table_set(tables);
    bad_step.free_xz.zs[1] = 0.015;
    assert!(matches!(
        get1_eosdt_results(
            &bad_step,
            EosDtTableKind::FreeEos,
            0.02,
            0.70,
            -2.0,
            6.0,
            false,
            1.0e-6
        ),
        Err(EosError::InvalidState { .. })
    ));
}

#[test]
fn test_item4_helm_convert_sentinel_and_frac_helm() {
    // 4a. `do_convert_helm_results` leaves `I_PHASE..I_FRAC_IDEAL` untouched,
    // while `eval_helm_eos*` sets `I_FRAC_HELM = 1.0`.
    let ht = HelmTable::builtin().expect("builtin HELM");
    let hcfg = HelmConfig::default();
    let (helm_raw, off) = helmeos2(ht, 1.0e8, 8.0, 1.0e6, 6.0, 4.0, 2.0, &hcfg)
        .expect("helmeos2");
    assert!(!off);
    let (conv_out, _, _) =
        do_convert_helm_results(4.0, 2.0, 1.0e6, 1.0e8, &helm_raw);
    for (slot, &val) in conv_out.res.iter().enumerate().take(16) {
        let fld = format!("ch_{}", slot + 1);
        assert_bits(
            &format!("do_convert_helm.{fld}"),
            val,
            num_oracle_bits(
                "item4_do_convert_helm_sentinel",
                "out",
                &fld,
                "val",
            ),
        );
    }
    assert_eq!(conv_out.res[I_FRAC_HELM], 0.0);

    let (helm_full, _, _) =
        eval_helm_eos(1.0e8, 1.0e6, 4.0, 2.0).expect("helm");
    assert_bits(
        "eval_helm_eos.frac_helm",
        helm_full.res[I_FRAC_HELM],
        num_oracle_bits(
            "item4_get_helm_for_eosdt",
            "out",
            "ch_frac_helm",
            "val",
        ),
    );
    let zones = eval_helm_eos_zones(&[1.0e8], &[1.0e6], &[4.0], &[2.0])
        .expect("helm zones");
    assert_eq!(zones[0].res[I_FRAC_HELM], 1.0);
}

#[test]
fn test_item4_ion_offset_zero_norm() {
    // 4b. `compute_ion_offset` / `compute_ion_offset_from_za` when `norm == 0`.
    let cat = NuclideCatalog::builtin();
    let ih1 = cat.get_by_name("h1").expect("h1").chem_id;
    let ihe4 = cat.get_by_name("he4").expect("he4").chem_id;
    let ic12 = cat.get_by_name("c12").expect("c12").chem_id;
    let ineut = cat.get_by_name("neut").expect("neut").chem_id;

    let off_h1 = compute_ion_offset(&[0.0], &[ih1]).expect("h1 norm==0");
    assert_eq!(off_h1.to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(
        compute_ion_offset_from_za(&[0.0], &[1], &[1.0]).to_bits(),
        0xFFF8_0000_0000_0000
    );

    let off_3sp = compute_ion_offset(&[0.0, 0.0, 0.0], &[ih1, ihe4, ic12])
        .expect("3sp norm==0");
    assert_eq!(off_3sp.to_bits(), 0xFFF8_0000_0000_0000);

    let off_neut = compute_ion_offset(&[0.0], &[ineut]).expect("neut norm==0");
    assert_bits(
        "compute_ion_offset(neut, 0.0)",
        off_neut,
        num_oracle_bits("item4_ion_offset_zero_neut", "out", "offset", "val"),
    );
    assert_eq!(
        compute_ion_offset_from_za(&[0.0], &[0], &[1.0]).to_bits(),
        0
    );
}

#[test]
fn test_item4_eospt_composition_guards_and_ddxa() {
    // 4c. `eos_pt_get` `X/Z < tiny_fuzz -> 0.0`, `1 < X <= 1.0001 -> 1.0`, `X > 1.0001` & `NaN` guards.
    let ht = HelmTable::builtin().expect("builtin HELM");
    let cat = NuclideCatalog::builtin();
    let ids = solar7_ids();
    let cfg = EosConfig::default();

    let xa_low_h = solar7_xa(5.0e-7, 0.02);
    let pt_x = eos_pt_get(ht, &ids, &xa_low_h, 11.0, 5.0, &cfg)
        .expect("eos_pt_get X < tiny_fuzz");
    assert_bits(
        "eos_pt_X_lt_tiny.rho",
        pt_x.rho,
        num_oracle_bits("item4_eospt_X_lt_tiny", "out", "rho", "val"),
    );
    assert_bits(
        "eos_pt_X_lt_tiny.lnPgas",
        pt_x.eos.res[I_LN_PGAS],
        num_oracle_bits("item4_eospt_X_lt_tiny", "out", "lnPgas", "val"),
    );
    assert_bits(
        "eos_pt_X_lt_tiny.lnE",
        pt_x.eos.res[I_LN_E],
        num_oracle_bits("item4_eospt_X_lt_tiny", "out", "lnE", "val"),
    );

    let xa_low_z = solar7_xa(0.70, 5.0e-7);
    let pt_z = eos_pt_get(ht, &ids, &xa_low_z, 11.0, 5.0, &cfg)
        .expect("eos_pt_get Z < tiny_fuzz");
    assert_bits(
        "eos_pt_Z_lt_tiny.rho",
        pt_z.rho,
        num_oracle_bits("item4_eospt_Z_lt_tiny", "out", "rho", "val"),
    );
    assert_bits(
        "eos_pt_Z_lt_tiny.lnPgas",
        pt_z.eos.res[I_LN_PGAS],
        num_oracle_bits("item4_eospt_Z_lt_tiny", "out", "lnPgas", "val"),
    );
    assert_bits(
        "eos_pt_Z_lt_tiny.lnE",
        pt_z.eos.res[I_LN_E],
        num_oracle_bits("item4_eospt_Z_lt_tiny", "out", "lnE", "val"),
    );

    // Unclamped `eos_dt_get` at the same `(rho, 1e5)` differs (`Z=5e-7` not clamped).
    let dt_unclamped = eos_dt_get(ht, pt_z.rho, 1.0e5, &ids, &xa_low_z, &cfg)
        .expect("eos_dt_get Z=5e-7");
    assert_bits(
        "eos_dt_Z_5em7.lnPgas",
        dt_unclamped.res[I_LN_PGAS],
        num_oracle_bits("item4_eosdt_Z_5em7_unclamped", "out", "lnPgas", "val"),
    );
    assert_ne!(
        dt_unclamped.res[I_LN_PGAS].to_bits(),
        pt_z.eos.res[I_LN_PGAS].to_bits()
    );

    // `X = 1.00005` clamped to `1.0`; `X = 1.0002` & `NaN` rejected.
    let mut xa_over = [0.0; 7];
    xa_over[0] = 1.00005;
    let pt_over = eos_pt_get(ht, &ids, &xa_over, 11.0, 5.0, &cfg)
        .expect("X=1.00005 <= 1.0001 clamped");
    let (_, _, exp_rho_over) = err_oracle("item4_eospt_get_xa1_1p00005");
    assert_bits("eos_pt_xa1_1p00005.rho", pt_over.rho, exp_rho_over);

    xa_over[0] = 1.0002;
    let err_x_hi = eos_pt_get(ht, &ids, &xa_over, 11.0, 5.0, &cfg)
        .expect_err("X=1.0002 > 1.0001 must fail");
    assert!(matches!(err_x_hi, EosError::InvalidState { .. }));

    xa_over[0] = f64::NAN;
    let err_x_nan = eos_pt_get(ht, &ids, &xa_over, 11.0, 5.0, &cfg)
        .expect_err("X=NaN must fail");
    assert!(matches!(err_x_nan, EosError::InvalidState { .. }));

    // 4d. Public `eos_dt_get` preserves 2-channel `d_dxa` (`NUM_EOS_D_DXA_RESULTS = 2`).
    assert_eq!(NUM_EOS_D_DXA_RESULTS, 2);
    let xa_sol = solar7_xa(0.70, 0.02);
    let comp_sol =
        get_composition_info(&cat, &ids, &xa_sol, true).expect("comp");
    assert!((comp_sol.xh - 0.70).abs() < 1e-15);
    let dt_ddxa =
        eos_dt_get(ht, 1.0e-2, 1.0e6, &ids, &xa_sol, &cfg).expect("eosDT_get");
    assert_bits(
        "eosDT_get.ddxa[0][0]",
        dt_ddxa.d_dxa[0][0],
        num_oracle_bits("item4_ddxa2_eosDT_get", "out", "sp1_ch1", "val"),
    );
    assert_bits(
        "eosDT_get.ddxa[0][1]",
        dt_ddxa.d_dxa[0][1],
        num_oracle_bits("item4_ddxa2_eosDT_get", "out", "sp1_ch2", "val"),
    );
    assert!(!is_bad(dt_ddxa.res[I_LN_PGAS]));
}
