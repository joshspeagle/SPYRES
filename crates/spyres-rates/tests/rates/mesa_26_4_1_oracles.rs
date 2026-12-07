// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-level MESA `26.4.1` Fortran oracle verification for `spyres-rates` (`#161`).
//!
//! Parses `benchmarks/fortran_mesa/rates_oracles/mesa_26_4_1_rates_oracles.tsv`
//! (captured directly against compiled MESA `r26.4.1` `librates.a` + `CRMATH`)
//! and verifies all `185` oracle outputs in `NumericsMode::Strict`:
//! - `0 ULP` across all `screen` (`33`), `reaclib` (`80`, including `T9 = 11.5 > 10`
//!   partition extrapolation and `d/dlnT`), `raw_rate` (`18`), `pycno` (`2`),
//!   and `weak` (`36`, including `Suzuki2016` interior and out-of-bounds fallback)
//!   outputs (`169 / 169` at `0 ULP`).
//! - `0 ULP` across all `coulomb` (`16`) outputs across `None`, `DGC1973`,
//!   `I1993`, `PCR2009`, `ThomasFermi`, and `Itoh2002`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_chem::NuclideCatalog;
use spyres_const::KEV;
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_rates::coulomb::{
    mui_coulomb_dcw1973, mui_coulomb_i1993, mui_coulomb_pcr2009, pcr2009_fie,
    pcr2009_fii, vs_coulomb_itoh, vs_coulomb_tf,
};
use spyres_rates::ecapture_psi::{
    fd_integral, psi_iec_and_jec, psi_iee_and_jee,
};
use spyres_rates::{
    compute_rev_ratio_coeff1, coulomb_set_context, do_mui_coulomb,
    do_vs_coulomb, eval_analytic_rate, eval_ecapnuc_rate,
    eval_ecapture_pair_with_derivs, eval_ecapture_pair_with_tables,
    eval_fl_epsnuc_3alf, eval_fl_epsnuc_3alf_with_derivs,
    eval_interp_rate_table, eval_mui_coulomb, eval_mui_coulomb_with_derivs,
    eval_reaclib_handle, eval_reaclib_inverse_ratio, eval_reaclib_inverse_term,
    eval_reaclib_terms, eval_reaclib_terms_with_mode, eval_reaction_raw,
    eval_reaction_raw_with_overrides, eval_vs_coulomb,
    eval_vs_coulomb_with_derivs, eval_weak_reaction_info,
    eval_weak_reaction_pair, is_weak_reaction, screen5_init_az_info,
    screen_chugunov, screen_extended, screen_pair, screen_salpeter,
    set_raw_rate, set_raw_rates, try_bilinear_interp_2d, try_eval_suzuki_one,
    try_eval_weak_reaction_with_table, try_eval_weaklib_one, ActiveWeakTables,
    CoulombMuiOption, CoulombVsOption, EcaptureTables, RateTable1D,
    RatesCatalog, ReactionInfo, ScreenInfo, ScreeningMode, SpecialWeakRates,
    TFactors, WeaklibBlendControls, DEFAULT_REACLIB_MIN_T9,
};

fn oracles_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/rates_oracles")
}

fn decode_hex_f64(hex_tok: &str) -> f64 {
    let trimmed = hex_tok
        .trim()
        .strip_prefix("0x")
        .or_else(|| hex_tok.trim().strip_prefix("0X"))
        .unwrap_or_else(|| panic!("expected 0x hex token, got {hex_tok:?}"));
    let bits = u64::from_str_radix(trimmed, 16)
        .unwrap_or_else(|e| panic!("invalid hex {hex_tok:?}: {e}"));
    f64::from_bits(bits)
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    if (ua >> 63) != (ub >> 63) {
        return u64::MAX;
    }
    ua.abs_diff(ub)
}

#[derive(Debug, Clone)]
struct OracleRow {
    row_id: usize,
    section: String,
    label: String,
    inputs: [f64; 5],
    out_name: String,
    expected: f64,
}

#[test]
fn test_rates_oracles_bundle_records_mesa_26_4_1_provenance_and_hygiene() {
    let dir = oracles_dir();
    let forbidden = [
        concat!("/", "home/"),
        concat!("/", "tmp/"),
        concat!("/", "mnt/"),
        concat!(".", "venvs"),
        concat!("file", "://"),
        "\u{2014}",
    ];
    for rel in [
        "Makefile",
        "README.md",
        "gen_rates_oracles.f90",
        "gen_rates_extended_oracles.f90",
        "mesa_26_4_1_rates_oracles.tsv",
        "mesa_26_4_1_rates_extended_oracles.tsv",
    ] {
        let path = dir.join(rel);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        for tok in forbidden {
            assert!(
                !text.contains(tok),
                "forbidden token {tok:?} in {}",
                path.display()
            );
        }
    }

    for (tsv_name, exp_titles) in [
        (
            "mesa_26_4_1_rates_oracles.tsv",
            [
                "# SPYRES MESA 26.4.1 nuclear reaction rates (rates) oracle vectors (#161)",
                "# FlexMESA MESA 26.4.1 nuclear reaction rates (rates) oracle vectors (#161)",
            ],
        ),
        (
            "mesa_26_4_1_rates_extended_oracles.tsv",
            [
                "# SPYRES MESA 26.4.1 extended nuclear reaction rates (rates) oracle vectors (#161)",
                "# FlexMESA MESA 26.4.1 extended nuclear reaction rates (rates) oracle vectors (#161)",
            ],
        ),
    ] {
        let tsv = fs::read_to_string(dir.join(tsv_name))
            .unwrap_or_else(|e| panic!("read {tsv_name}: {e}"));
        assert!(
            exp_titles.iter().any(|h| tsv.contains(h)),
            "missing provenance header in {tsv_name} (#161)"
        );
        for header in [
            "# mesa_version: r26.4.1",
            "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
            "# mesasdk_version: x86_64-linux-26.6.1",
            "# math_backend: CRMATH",
        ] {
            assert!(
                tsv.contains(header),
                "missing provenance header {header:?} in {tsv_name}"
            );
        }
    }
}

#[test]
fn test_all_185_mesa_26_4_1_rates_oracles_match_in_strict_mode() {
    let path = oracles_dir().join("mesa_26_4_1_rates_oracles.tsv");
    let text = fs::read_to_string(&path).expect("read rates oracle TSV");
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("row_id\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 11, "malformed line {}: {line:?}", idx + 1);
        rows.push(OracleRow {
            row_id: cols[0].trim().parse().expect("row_id"),
            section: cols[1].trim().to_string(),
            label: cols[2].trim().to_string(),
            inputs: [
                decode_hex_f64(cols[3]),
                decode_hex_f64(cols[4]),
                decode_hex_f64(cols[5]),
                decode_hex_f64(cols[6]),
                decode_hex_f64(cols[7]),
            ],
            out_name: cols[8].trim().to_string(),
            expected: decode_hex_f64(cols[9]),
        });
    }
    assert_eq!(rows.len(), 185, "expected 185 rates oracle rows");

    with_numerics_mode(NumericsMode::Strict, || {
        let chem = NuclideCatalog::builtin_ref();
        let cat = RatesCatalog::builtin();
        let mut coulomb_groups: BTreeMap<String, Vec<OracleRow>> =
            BTreeMap::new();

        for row in &rows {
            if row.section == "coulomb" {
                coulomb_groups
                    .entry(row.label.clone())
                    .or_default()
                    .push(row.clone());
                continue;
            }

            let got = match row.section.as_str() {
                "screen" => {
                    let parts: Vec<&str> = row.label.split(':').collect();
                    let mode = ScreeningMode::from_name(parts[0])
                        .expect("screening mode");
                    let pair_str = *parts.last().expect("pair");
                    let (n1, n2) = match pair_str {
                        "h1_h1" => ("h1", "h1"),
                        "he4_c12" => ("he4", "c12"),
                        "h1_n14" => ("h1", "n14"),
                        "c12_c12" => ("c12", "c12"),
                        "o16_o16" => ("o16", "o16"),
                        "neut_fe" => ("neut", "si28"),
                        "mg24_mg24" => ("mg24", "mg24"),
                        "c12_o16" => ("c12", "o16"),
                        other => panic!("unexpected screen pair {other}"),
                    };
                    let iso1 = chem.get_by_name(n1).expect("iso1");
                    let iso2 = chem.get_by_name(n2).expect("iso2");
                    let s = screen_pair(
                        mode,
                        row.inputs[0],
                        row.inputs[1],
                        row.inputs[2],
                        row.inputs[3],
                        row.inputs[4],
                        iso1.w,
                        iso1.z as f64,
                        iso2.w,
                        iso2.z as f64,
                    );
                    match row.out_name.as_str() {
                        "scor" => s.scor,
                        "dscor_dt" => s.dscor_dt,
                        "dscor_dd" => s.dscor_dd,
                        other => panic!("unexpected screen output {other}"),
                    }
                }
                "reaclib" => {
                    let (lam, dlam, rlam, drlam) =
                        eval_reaclib_handle(&row.label, row.inputs[0], false)
                            .expect("eval_reaclib_handle");
                    match row.out_name.as_str() {
                        "lambda" => lam,
                        "dlambda_dlnT" => dlam,
                        "rlambda" => rlam,
                        "drlambda_dlnT" => drlam,
                        other => panic!("unexpected reaclib output {other}"),
                    }
                }
                "raw_rate" => {
                    let ir = cat
                        .reaction_id_by_name(&row.label)
                        .expect("reaction_id_by_name");
                    let tf = TFactors::from_log_t(row.inputs[0], row.inputs[1]);
                    set_raw_rate(ir, row.inputs[1], &tf).expect("set_raw_rate")
                }
                "pycno" => eval_fl_epsnuc_3alf(
                    row.inputs[0],
                    row.inputs[1],
                    row.inputs[2],
                    row.inputs[3],
                ),
                "weak" => {
                    let pair_str = row.label.split(':').nth(1).expect("pair");
                    let (lhs, rhs) = pair_str.split_once('_').expect("lhs_rhs");
                    let use_suzuki = row.inputs[2] != 0.0;
                    let w = eval_weak_reaction_pair(
                        lhs,
                        rhs,
                        row.inputs[0],
                        row.inputs[1],
                        use_suzuki,
                    )
                    .expect("eval_weak_reaction_pair");
                    match row.out_name.as_str() {
                        "lambda" => w.lambda,
                        "dlambda_dlnT" => w.dlambda_dln_t,
                        "dlambda_dlnRho" => w.dlambda_dln_rho,
                        "Q" => w.q,
                        "dQ_dlnT" => w.dq_dln_t,
                        "dQ_dlnRho" => w.dq_dln_rho,
                        "Qneu" => w.qneu,
                        "dQneu_dlnT" => w.dqneu_dln_t,
                        "dQneu_dlnRho" => w.dqneu_dln_rho,
                        other => panic!("unexpected weak output {other}"),
                    }
                }
                other => panic!("unknown section {other}"),
            };

            assert_eq!(
                got.to_bits(),
                row.expected.to_bits(),
                "row {} ({}:{} {}) bit mismatch: got={got:.17e} (0x{:016x}) \
                 expected={:.17e} (0x{:016x})",
                row.row_id,
                row.section,
                row.label,
                row.out_name,
                got.to_bits(),
                row.expected,
                row.expected.to_bits()
            );
        }

        assert_eq!(coulomb_groups.len(), 4);
        for (lbl, crows) in &coulomb_groups {
            let (mui_name, vs_name) = lbl.split_once(':').expect("mui:vs");
            let mui_opt =
                CoulombMuiOption::from_name(mui_name).expect("mui option");
            let vs_opt =
                CoulombVsOption::from_name(vs_name).expect("vs option");
            let r0 = &crows[0];
            let (t, rho, zb, ab, z1) = (
                r0.inputs[0],
                r0.inputs[1],
                r0.inputs[2],
                r0.inputs[3],
                r0.inputs[4],
            );
            let z2 = crows[1].inputs[4];
            let mu1 = eval_mui_coulomb(mui_opt, t, rho, zb, ab, z1);
            let mu2 = eval_mui_coulomb(mui_opt, t, rho, zb, ab, z2);
            let dmu_ev = (mu1 - mu2).abs() * KEV * t;
            let vs = eval_vs_coulomb(vs_opt, t, rho, zb, ab, z1);
            for crow in crows {
                let got = match crow.out_name.as_str() {
                    "mu1" => mu1,
                    "mu2" => mu2,
                    "dmu_ev" => dmu_ev,
                    "vs" => vs,
                    other => panic!("unexpected coulomb output {other}"),
                };
                assert_eq!(
                    got.to_bits(),
                    crow.expected.to_bits(),
                    "coulomb row {} ({lbl} {}) bit mismatch: got={got:.17e} \
                     (0x{:016x}) expected={:.17e} (0x{:016x})",
                    crow.row_id,
                    crow.out_name,
                    got.to_bits(),
                    crow.expected,
                    crow.expected.to_bits()
                );
            }
        }
    });
}

#[test]
fn test_coulomb_option_aliases_and_detailed_balance_coeff1_match_upstream() {
    assert_eq!(
        CoulombMuiOption::from_name("dgc1973"),
        Ok(CoulombMuiOption::Dcw1973)
    );
    assert_eq!(
        CoulombMuiOption::from_name("i1993"),
        Ok(CoulombMuiOption::Slr1982)
    );
    assert_eq!(
        CoulombMuiOption::from_name("pcr2009"),
        Ok(CoulombMuiOption::Pcr2009)
    );
    assert_eq!(
        CoulombVsOption::from_name("thomasfermi"),
        Ok(CoulombVsOption::Throwe1983)
    );
    assert_eq!(
        CoulombVsOption::from_name("itoh2002"),
        Ok(CoulombVsOption::Itoh2002)
    );
    assert!(CoulombMuiOption::from_name("unknown_mui").is_err());
    assert!(CoulombVsOption::from_name("unknown_vs").is_err());

    with_numerics_mode(NumericsMode::Strict, || {
        let chem = NuclideCatalog::builtin_ref();
        let cat = RatesCatalog::builtin();
        let c12 = chem.get_by_name("c12").expect("c12");
        let he4 = chem.get_by_name("he4").expect("he4");
        let o16 = chem.get_by_name("o16").expect("o16");
        let c1 = compute_rev_ratio_coeff1(
            &[c12.w, he4.w],
            &[c12.spin, he4.spin],
            &[o16.w],
            &[o16.spin],
        );
        let (_, terms) =
            cat.reaclib_terms("r_c12_ag_o16").expect("r_c12_ag_o16");
        assert_eq!(ulp_distance(c1, terms[0].inv_c1), 0);
    });
}

fn load_tsv_rows(filename: &str, expected_count: usize) -> Vec<OracleRow> {
    let path = oracles_dir().join(filename);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {filename}: {e}"));
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("row_id\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 11, "malformed line {}: {line:?}", idx + 1);
        rows.push(OracleRow {
            row_id: cols[0].trim().parse().expect("row_id"),
            section: cols[1].trim().to_string(),
            label: cols[2].trim().to_string(),
            inputs: [
                decode_hex_f64(cols[3]),
                decode_hex_f64(cols[4]),
                decode_hex_f64(cols[5]),
                decode_hex_f64(cols[6]),
                decode_hex_f64(cols[7]),
            ],
            out_name: cols[8].trim().to_string(),
            expected: decode_hex_f64(cols[9]),
        });
    }
    assert_eq!(
        rows.len(),
        expected_count,
        "expected {expected_count} rows in {filename}, got {}",
        rows.len()
    );
    rows
}

fn load_extended_oracles() -> Vec<OracleRow> {
    load_tsv_rows("mesa_26_4_1_rates_extended_oracles.tsv", 2450)
}

fn assert_exact_bits(row: &OracleRow, got: f64) {
    if row.expected.is_nan() {
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            got.to_bits(),
            row.expected.to_bits(),
            "extended row {} ({}:{} {}) NaN bit mismatch: got={got:.17e} \
             (0x{:016x}) expected=0x{:016x}",
            row.row_id,
            row.section,
            row.label,
            row.out_name,
            got.to_bits(),
            row.expected.to_bits()
        );
        #[cfg(not(target_arch = "x86_64"))]
        assert!(
            got.is_nan(),
            "extended row {} ({}:{} {}) expected NaN, got={got:.17e} (0x{:016x})",
            row.row_id,
            row.section,
            row.label,
            row.out_name,
            got.to_bits()
        );
        return;
    }
    assert_eq!(
        got.to_bits(),
        row.expected.to_bits(),
        "extended row {} ({}:{} {}) bit mismatch: got={got:.17e} \
         (0x{:016x}) expected={:.17e} (0x{:016x})",
        row.row_id,
        row.section,
        row.label,
        row.out_name,
        got.to_bits(),
        row.expected,
        row.expected.to_bits()
    );
}

fn pick_ad3(ad: AutoDiffReal2VarOrder1, out_name: &str) -> f64 {
    if out_name.ends_with("_val") {
        ad.val
    } else if out_name.ends_with("_d1") {
        ad.d1[0]
    } else if out_name.ends_with("_d2") {
        ad.d1[1]
    } else {
        panic!("unexpected autodiff output {out_name}")
    }
}

fn pick_weak9(w: spyres_rates::WeakRateEval, out_name: &str) -> f64 {
    match out_name {
        "lambda" => w.lambda,
        "dlambda_dlnT" => w.dlambda_dln_t,
        "dlambda_dlnRho" => w.dlambda_dln_rho,
        "Q" => w.q,
        "dQ_dlnT" => w.dq_dln_t,
        "dQ_dlnRho" => w.dq_dln_rho,
        "Qneu" => w.qneu,
        "dQneu_dlnT" => w.dqneu_dln_t,
        "dQneu_dlnRho" => w.dqneu_dln_rho,
        other => panic!("unexpected weak output {other}"),
    }
}

#[test]
fn test_extended_coulomb_and_option_oracles_match_zero_ulp() {
    let rows = load_extended_oracles();
    with_numerics_mode(NumericsMode::Strict, || {
        for row in &rows {
            let x = row.inputs;
            match row.section.as_str() {
                "coulomb_ctx" => {
                    let lt = if row.label == "wd_dense" {
                        8.45_f64
                    } else {
                        spyres_math::log10(x[0])
                    };
                    let lr = if row.label == "wd_dense" {
                        9.35_f64
                    } else {
                        spyres_math::log10(x[1])
                    };
                    let cc = coulomb_set_context(
                        x[0], x[1], lt, lr, x[2], x[3], x[4],
                    );
                    let got = match row.out_name.as_str() {
                        "temp" => cc.temp,
                        "den" => cc.den,
                        "logT" => cc.log_t,
                        "logRho" => cc.log_rho,
                        "zbar" => cc.zbar,
                        "abar" => cc.abar,
                        "z2bar" => cc.z2bar,
                        s if s.starts_with("gamma_e_") => {
                            pick_ad3(cc.gamma_e, s)
                        }
                        s if s.starts_with("rs_") => pick_ad3(cc.rs, s),
                        other => panic!("unexpected coulomb_ctx field {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "coulomb_mui" => {
                    let (_, opt_s) =
                        row.label.split_once(':').expect("mui lbl");
                    let cc = coulomb_set_context(
                        x[0],
                        x[1],
                        spyres_math::log10(x[0]),
                        spyres_math::log10(x[1]),
                        x[2],
                        x[3],
                        0.0,
                    );
                    let ad = match opt_s {
                        "direct_DGC1973" => mui_coulomb_dcw1973(&cc, x[4]),
                        "direct_I1993" => mui_coulomb_i1993(&cc, x[4]),
                        "direct_PCR2009" => {
                            let direct = mui_coulomb_pcr2009(&cc, x[4]);
                            let gam =
                                cc.gamma_e * spyres_math::pow(x[4], 5.0 / 3.0);
                            let split = pcr2009_fii(gam)
                                + pcr2009_fie(cc.rs, cc.gamma_e, x[4]);
                            assert_eq!(ulp_distance(direct.val, split.val), 0);
                            direct
                        }
                        other => {
                            let opt =
                                CoulombMuiOption::from_star_job_option(other)
                                    .expect("mui option");
                            let (v, d1, d2) = eval_mui_coulomb_with_derivs(
                                opt, x[0], x[1], x[2], x[3], x[4],
                            );
                            let ad = do_mui_coulomb(opt, &cc, x[4]);
                            assert_eq!(ulp_distance(ad.val, v), 0);
                            assert_eq!(ulp_distance(ad.d1[0], d1), 0);
                            assert_eq!(ulp_distance(ad.d1[1], d2), 0);
                            assert_eq!(
                                ulp_distance(
                                    eval_mui_coulomb(
                                        opt, x[0], x[1], x[2], x[3], x[4]
                                    ),
                                    v
                                ),
                                0
                            );
                            ad
                        }
                    };
                    assert_exact_bits(row, pick_ad3(ad, &row.out_name));
                }
                "coulomb_vs" => {
                    let (_, opt_s) = row.label.split_once(':').expect("vs lbl");
                    let cc = coulomb_set_context(
                        x[0],
                        x[1],
                        spyres_math::log10(x[0]),
                        spyres_math::log10(x[1]),
                        x[2],
                        x[3],
                        0.0,
                    );
                    let ad = match opt_s {
                        "direct_TF" => vs_coulomb_tf(&cc, x[4]),
                        "direct_Itoh2002" => vs_coulomb_itoh(&cc, x[4]),
                        other => {
                            let opt =
                                CoulombVsOption::from_star_job_option(other)
                                    .expect("vs option");
                            let (v, d1, d2) = eval_vs_coulomb_with_derivs(
                                opt, x[0], x[1], x[2], x[3], x[4],
                            );
                            let ad = do_vs_coulomb(opt, &cc, x[4]);
                            assert_eq!(ulp_distance(ad.val, v), 0);
                            assert_eq!(ulp_distance(ad.d1[0], d1), 0);
                            assert_eq!(ulp_distance(ad.d1[1], d2), 0);
                            assert_eq!(
                                ulp_distance(
                                    eval_vs_coulomb(
                                        opt, x[0], x[1], x[2], x[3], x[4]
                                    ),
                                    v
                                ),
                                0
                            );
                            ad
                        }
                    };
                    assert_exact_bits(row, pick_ad3(ad, &row.out_name));
                }
                "option_id" => {
                    let (kind, name) =
                        row.label.split_once(':').expect("option lbl");
                    let got = match kind {
                        "mui" => CoulombMuiOption::from_star_job_option(name)
                            .expect("mui opt")
                            as i32 as f64,
                        "vs" => {
                            match CoulombVsOption::from_star_job_option(name)
                                .expect("vs opt")
                            {
                                CoulombVsOption::None => 0.0,
                                CoulombVsOption::Throwe1983 => 1.0,
                                CoulombVsOption::Itoh2002 => 2.0,
                            }
                        }
                        "screen" | "screen_case" => {
                            let arg = match name {
                                "blank" => "",
                                "trail_no_screening" => "No_Screening  ",
                                "trail_chugunov" => "chugunov  ",
                                other => other,
                            };
                            let via_mesa = ScreeningMode::from_mesa_option(arg)
                                .expect("mesa screen mode");
                            if kind == "screen" {
                                assert_eq!(
                                    ScreeningMode::from_name(arg)
                                        .expect("screen mode"),
                                    via_mesa
                                );
                            }
                            match via_mesa {
                                ScreeningMode::NoScreening => 0.0,
                                ScreeningMode::Salpeter => 3.0,
                                ScreeningMode::Extended => 2.0,
                                ScreeningMode::Chugunov => 4.0,
                            }
                        }
                        "screen_err" => {
                            let arg = if name == "lead_extended" {
                                "  extended"
                            } else {
                                name
                            };
                            assert!(
                                ScreeningMode::from_mesa_option(arg).is_err(),
                                "expected rejection for '{arg}'"
                            );
                            1.0
                        }
                        other => panic!("unexpected option kind {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                _ => {}
            }
        }
    });
}

#[test]
fn test_extended_screening_context_and_az_oracles_match_zero_ulp() {
    let rows = load_extended_oracles();
    with_numerics_mode(NumericsMode::Strict, || {
        let chem = NuclideCatalog::builtin_ref();
        let xfrac = [0.20_f64, 0.50_f64, 0.30_f64];
        let mix_isos = ["he4", "c12", "o16"];
        let mut y = [0.0_f64; 3];
        let mut z158 = [0.0_f64; 3];
        for (j, name) in mix_isos.iter().enumerate() {
            let n = chem.get_by_name(name).expect("mix iso");
            y[j] = xfrac[j] / n.w;
            z158[j] = spyres_math::pow(n.z as f64, 1.58);
        }

        for row in &rows {
            let x = row.inputs;
            match row.section.as_str() {
                "screen_ctx" => {
                    let lt = spyres_math::log10(x[0]);
                    let lr = spyres_math::log10(x[1]);
                    let sc = ScreenInfo::set_context(
                        x[0], x[1], lt, lr, x[2], x[3], x[4], false, &y, &z158,
                    )
                    .expect("ScreenInfo::set_context");
                    let got = match row.out_name.as_str() {
                        "zbar13" => sc.zbar13,
                        "z1pt58bar" => sc.z1pt58bar,
                        "ytot" => sc.ytot,
                        "rr" => sc.rr,
                        "tempi" => sc.tempi,
                        "dtempi" => sc.dtempi,
                        "deni" => sc.deni,
                        "pp" => sc.pp,
                        "dppdt" => sc.dppdt,
                        "dppdd" => sc.dppdd,
                        "qlam0z" => sc.qlam0z,
                        "qlam0zdt" => sc.qlam0zdt,
                        "qlam0zdd" => sc.qlam0zdd,
                        "taufac" => sc.taufac,
                        "taufacdt" => sc.taufacdt,
                        "xni" => sc.xni,
                        "dxnidd" => sc.dxnidd,
                        "aa" => sc.aa,
                        "daadt" => sc.daadt,
                        "daadd" => sc.daadd,
                        "ntot" => sc.ntot,
                        "a_e" => sc.a_e,
                        other => panic!("unexpected screen_ctx field {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "screen5_az" => {
                    let (zs13, zhat, zhat2, lzav, aznut, zs13inv) =
                        screen5_init_az_info(x[0], x[1], x[2], x[3]);
                    let got = match row.out_name.as_str() {
                        "zs13" => zs13,
                        "zhat" => zhat,
                        "zhat2" => zhat2,
                        "lzav" => lzav,
                        "aznut" => aznut,
                        "zs13inv" => zs13inv,
                        other => panic!("unexpected screen5_az field {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "screen_edge" => {
                    let parts: Vec<&str> = row.label.split(':').collect();
                    let (n1, n2) = match parts[2] {
                        "o16_o16" => ("o16", "o16"),
                        "he4_c12" => ("he4", "c12"),
                        "h1_h1" => ("h1", "h1"),
                        other => panic!("unexpected edge pair {other}"),
                    };
                    let iso1 = chem.get_by_name(n1).expect("iso1");
                    let iso2 = chem.get_by_name(n2).expect("iso2");
                    let (a1, z1) = (iso1.w, iso1.z as f64);
                    let (a2, z2) = (iso2.w, iso2.z as f64);
                    let mode =
                        ScreeningMode::from_name(parts[0]).expect("mode");
                    let ev = match parts[0] {
                        "extended" => {
                            let s = screen_extended(
                                x[0], x[1], x[2], x[3], x[4], a1, z1, a2, z2,
                            );
                            let sp = screen_pair(
                                mode, x[0], x[1], x[2], x[3], x[4], a1, z1, a2,
                                z2,
                            );
                            assert_eq!(ulp_distance(s.scor, sp.scor), 0);
                            s
                        }
                        "salpeter" => screen_salpeter(
                            x[0], x[1], x[2], x[3], x[4], z1, z2,
                        ),
                        "chugunov" => screen_chugunov(
                            x[0], x[1], x[2], x[3], a1, z1, a2, z2,
                        ),
                        other => panic!("unexpected edge mode {other}"),
                    };
                    let got = match row.out_name.as_str() {
                        "scor" => ev.scor,
                        "dscor_dt" => ev.dscor_dt,
                        "dscor_dd" => ev.dscor_dd,
                        other => panic!("unexpected screen_edge field {other}"),
                    };
                    if parts[1].starts_with("h12_") && !row.expected.is_nan() {
                        assert_eq!(got.to_bits(), row.expected.to_bits());
                    }
                    assert_exact_bits(row, got);
                }
                _ => {}
            }
        }
    });
}

#[test]
fn test_extended_ecapture_and_psi_oracles_match_zero_ulp() {
    let rows = load_extended_oracles();
    with_numerics_mode(NumericsMode::Strict, || {
        let aic_states = include_str!("../../data/aic.states");
        let aic_trans = include_str!("../../data/aic.transitions");
        let parsed_tables =
            EcaptureTables::from_str_pair(aic_states, aic_trans)
                .expect("from_str_pair");
        let builtin_tables = EcaptureTables::builtin();

        for row in &rows {
            let x = row.inputs;
            match row.section.as_str() {
                "eval_psi" => {
                    let ad = if row.label.starts_with("dk") {
                        let y = AutoDiffReal2VarOrder1::new(x[1], [x[2], x[3]]);
                        fd_integral(x[0], y)
                    } else {
                        let beta =
                            AutoDiffReal2VarOrder1::new(x[0], [-x[0], 0.0]);
                        let zeta = AutoDiffReal2VarOrder1::new(
                            x[1],
                            [-x[1] + x[3], x[4]],
                        );
                        let (e_d1, e_d2) = if row.label.starts_with("ec_") {
                            (-0.8, 1.7)
                        } else {
                            (-0.6, 1.4)
                        };
                        let eta =
                            AutoDiffReal2VarOrder1::new(x[2], [e_d1, e_d2]);
                        let (i_ad, j_ad) = if row.label.starts_with("ec_") {
                            psi_iec_and_jec(beta, zeta, eta).expect("ec")
                        } else {
                            psi_iee_and_jee(beta, zeta, eta).expect("ee")
                        };
                        if row.out_name.starts_with("I_") {
                            i_ad
                        } else {
                            j_ad
                        }
                    };
                    assert_exact_bits(row, pick_ad3(ad, &row.out_name));
                }
                "ecapture_tbl" => {
                    let parts: Vec<&str> = row.label.split(':').collect();
                    let got = match parts[0] {
                        "state_count" => {
                            let st = builtin_tables
                                .lookup_states(parts[1])
                                .expect("states");
                            assert_eq!(
                                st,
                                parsed_tables
                                    .lookup_states(parts[1])
                                    .expect("parsed states")
                            );
                            st.len() as f64
                        }
                        "state" => {
                            let idx: usize = parts[2].parse().expect("idx");
                            let st = builtin_tables
                                .lookup_states(parts[1])
                                .expect("states");
                            let (e, j) = st[idx - 1];
                            match row.out_name.as_str() {
                                "E" => e,
                                "J" => j,
                                other => panic!("unexpected state col {other}"),
                            }
                        }
                        "trans_count" => {
                            let (lhs, rhs) =
                                parts[1].split_once('_').expect("pair");
                            let (_, _, tr, _, _, _) = builtin_tables
                                .pair_data(lhs, rhs)
                                .expect("pair_data");
                            assert_eq!(
                                tr,
                                parsed_tables
                                    .lookup_transitions(lhs, rhs)
                                    .expect("parsed trans")
                            );
                            tr.len() as f64
                        }
                        "trans" => {
                            let (lhs, rhs) =
                                parts[1].split_once('_').expect("pair");
                            let idx: usize = parts[2].parse().expect("idx");
                            let tr = builtin_tables
                                .lookup_transitions(lhs, rhs)
                                .expect("trans");
                            let (si, sf, logft) = tr[idx - 1];
                            match row.out_name.as_str() {
                                "Si" => si as f64,
                                "Sf" => sf as f64,
                                "logft" => logft,
                                other => panic!("unexpected trans col {other}"),
                            }
                        }
                        other => panic!("unexpected ecapture_tbl kind {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "ecapture_eval" => {
                    let (mode_tag, pair_tag) =
                        row.label.split_once(':').expect("ecap eval lbl");
                    let (lhs, rhs) = pair_tag.split_once('_').expect("pair");
                    let (mui, vs) = match mode_tag {
                        "none" => {
                            (CoulombMuiOption::None, CoulombVsOption::None)
                        }
                        "pcr_itoh" => (
                            CoulombMuiOption::Pcr2009,
                            CoulombVsOption::Itoh2002,
                        ),
                        "dgc_tf" => (
                            CoulombMuiOption::Dcw1973,
                            CoulombVsOption::Throwe1983,
                        ),
                        "i1993_itoh" => (
                            CoulombMuiOption::Slr1982,
                            CoulombVsOption::Itoh2002,
                        ),
                        other => panic!("unexpected ecapture mode {other}"),
                    };
                    let zb = 10.909_090_909_090_908;
                    let ab = 21.818_181_818_181_817;
                    let z2b = 119.818_181_818_181_81;
                    let temp = spyres_math::exp10(8.45);
                    let rho = spyres_math::exp10(9.35);
                    let ye_rho = (zb / ab) * rho;
                    let w_drv = eval_ecapture_pair_with_derivs(
                        lhs, rhs, x[0], ye_rho, x[1], x[2], x[3], mui, vs, zb,
                        ab,
                    )
                    .expect("eval_ecapture_pair_with_derivs");
                    let w_tbl = eval_ecapture_pair_with_tables(
                        &parsed_tables,
                        lhs,
                        rhs,
                        x[0],
                        ye_rho,
                        x[1],
                        x[2],
                        x[3],
                        mui,
                        vs,
                        zb,
                        ab,
                    )
                    .expect("eval_ecapture_pair_with_tables");
                    let cc =
                        coulomb_set_context(temp, rho, 8.45, 9.35, zb, ab, z2b);
                    let swr = SpecialWeakRates {
                        tables: parsed_tables.clone(),
                        which_mui: mui,
                        which_vs: vs,
                    };
                    let w_swr = swr
                        .eval_reaction(&cc, lhs, rhs, x[0], x[1], x[2], x[3])
                        .expect("swr")
                        .expect("non-none");
                    let g1 = pick_weak9(w_drv, &row.out_name);
                    let g2 = pick_weak9(w_tbl, &row.out_name);
                    let g3 = pick_weak9(w_swr, &row.out_name);
                    assert_eq!(ulp_distance(g1, g2), 0);
                    if mode_tag == "none" {
                        assert_eq!(ulp_distance(g1, g3), 0);
                    } else {
                        assert!(ulp_distance(g1, g3) <= 4);
                    }
                    assert_exact_bits(row, g3);
                }
                _ => {}
            }
        }
    });
}

#[test]
fn test_extended_ecapnuc_pycno_tfactors_and_analytic_oracles_match_zero_ulp() {
    let rows = load_extended_oracles();
    with_numerics_mode(NumericsMode::Strict, || {
        for row in &rows {
            let x = row.inputs;
            match row.section.as_str() {
                "ecapnuc" => {
                    let (rpen, rnep, spen, snep) =
                        eval_ecapnuc_rate(x[0], x[1], x[2]);
                    let got = match row.out_name.as_str() {
                        "rpen" => rpen,
                        "rnep" => rnep,
                        "spen" => spen,
                        "snep" => snep,
                        other => panic!("unexpected ecapnuc field {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "pycno_ext" => {
                    let (eps, d_t, d_rho) =
                        eval_fl_epsnuc_3alf_with_derivs(x[0], x[1], x[2], x[3]);
                    let got = match row.out_name.as_str() {
                        "eps_nuc" => eps,
                        "deps_nuc_dT" => d_t,
                        "deps_nuc_dRho" => d_rho,
                        other => panic!("unexpected pycno field {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "tfactors" => {
                    let tf = TFactors::from_log_t(x[0], x[1]);
                    let got = match row.out_name.as_str() {
                        "lnT9" => tf.ln_t9,
                        "T9" => tf.t9,
                        "T92" => tf.t92,
                        "T93" => tf.t93,
                        "T94" => tf.t94,
                        "T95" => tf.t95,
                        "T96" => tf.t96,
                        "T912" => tf.t912,
                        "T932" => tf.t932,
                        "T952" => tf.t952,
                        "T972" => tf.t972,
                        "T913" => tf.t913,
                        "T923" => tf.t923,
                        "T943" => tf.t943,
                        "T953" => tf.t953,
                        "T973" => tf.t973,
                        "T9113" => tf.t9113,
                        "T914" => tf.t914,
                        "T934" => tf.t934,
                        "T954" => tf.t954,
                        "T974" => tf.t974,
                        "T915" => tf.t915,
                        "T935" => tf.t935,
                        "T945" => tf.t945,
                        "T965" => tf.t965,
                        "T916" => tf.t916,
                        "T976" => tf.t976,
                        "T917" => tf.t917,
                        "T927" => tf.t927,
                        "T947" => tf.t947,
                        "T918" => tf.t918,
                        "T938" => tf.t938,
                        "T958" => tf.t958,
                        "T9i" => tf.t9i,
                        "T9i2" => tf.t9i2,
                        "T9i3" => tf.t9i3,
                        "T9i12" => tf.t9i12,
                        "T9i32" => tf.t9i32,
                        "T9i52" => tf.t9i52,
                        "T9i72" => tf.t9i72,
                        "T9i13" => tf.t9i13,
                        "T9i23" => tf.t9i23,
                        "T9i43" => tf.t9i43,
                        "T9i53" => tf.t9i53,
                        "T9i14" => tf.t9i14,
                        "T9i34" => tf.t9i34,
                        "T9i54" => tf.t9i54,
                        "T9i15" => tf.t9i15,
                        "T9i35" => tf.t9i35,
                        "T9i45" => tf.t9i45,
                        "T9i65" => tf.t9i65,
                        "T9i76" => tf.t9i76,
                        "T9i17" => tf.t9i17,
                        "T9i27" => tf.t9i27,
                        "T9i47" => tf.t9i47,
                        "T9i18" => tf.t9i18,
                        "T9i38" => tf.t9i38,
                        "T9i58" => tf.t9i58,
                        other => panic!("unexpected tfactors field {other}"),
                    };
                    if row.label == "nzero_logt" && row.out_name == "lnT9" {
                        assert_eq!(
                            tf.log_t.to_bits(),
                            (-0.0_f64).to_bits(),
                            "ratelib.o:0x3ef5 must preserve -0.0 in log_t"
                        );
                    }
                    if !row.expected.is_nan() && row.expected == 0.0 {
                        assert_eq!(got.to_bits(), row.expected.to_bits());
                    }
                    assert_exact_bits(row, got);
                }
                "ratelib_analytic" => {
                    let (op_str, _) =
                        row.label.split_once(':').expect("analytic label");
                    let op: u8 = op_str.parse().expect("analytic op");
                    let tf = TFactors::from_log_t(x[1], x[2]);
                    let (fr, rr) = eval_analytic_rate(op, &tf);
                    let got = match row.out_name.as_str() {
                        "fr" => fr,
                        "rr" => rr,
                        other => panic!("unexpected analytic col {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                _ => {}
            }
        }
    });
}

#[test]
fn test_extended_reaclib_raw_rates_and_weak_oracles_match_zero_ulp() {
    let rows = load_extended_oracles();
    with_numerics_mode(NumericsMode::Strict, || {
        let chem = NuclideCatalog::builtin_ref();
        let cat = RatesCatalog::builtin();
        let deboer = Arc::new(
            RateTable1D::resolve_and_load(
                "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
                None,
            )
            .expect("deboer table"),
        );
        let mut overrides = HashMap::new();
        overrides.insert(String::from("r_c12_ag_o16"), Arc::clone(&deboer));

        // Exercise set_raw_rates batch sweep once across 1..=316
        let irs_all: Vec<usize> = (1..=316).collect();
        let tf_batch = TFactors::from_log_t(8.35, spyres_math::exp10(8.35));
        let batch_vals =
            set_raw_rates(&irs_all, tf_batch.temp, &tf_batch).expect("batch");
        assert_eq!(batch_vals.len(), 316);

        let active_weak = ActiveWeakTables::default_builtin();
        let mut consumed_added = 0usize;

        for row in &rows {
            let x = row.inputs;
            match row.section.as_str() {
                "reaclib_api" => {
                    let (kind, rest) =
                        row.label.split_once(':').expect("reaclib lbl");
                    let handle = if kind == "full_eval_edge" {
                        rest.split_once(':').expect("edge handle").1
                    } else {
                        rest
                    };
                    let (is_rev, terms) =
                        cat.reaclib_terms(handle).expect("reaclib_terms");
                    let got = match kind {
                        "indices" => terms.len() as f64,
                        "reaclib_rate" | "rate_for_handle_e" => {
                            let (lam, _, rlam, _) =
                                eval_reaclib_handle(handle, x[0], true)
                                    .expect("handle true");
                            match row.out_name.as_str() {
                                "lambda" => lam,
                                "rlambda" => rlam,
                                other => panic!("unexpected {other}"),
                            }
                        }
                        "rate_dlnT_e" | "rate_dlnT_w" | "get_reaclib_rev" => {
                            let t9_arg = if kind == "get_reaclib_rev" {
                                x[0] * 1.0e-9
                            } else {
                                x[0]
                            };
                            let (lam, dlam, rlam, drlam) =
                                eval_reaclib_handle(handle, t9_arg, false)
                                    .expect("handle false");
                            match row.out_name.as_str() {
                                "lambda" => lam,
                                "dlambda" => dlam,
                                "rlambda" => rlam,
                                "drlambda" => drlam,
                                other => panic!("unexpected {other}"),
                            }
                        }
                        // The extended oracle driver
                        // (`benchmarks/fortran_mesa/rates_oracles/gen_rates_extended_oracles.f90`,
                        // lines 859, 865, 873) calls
                        // `do_reaclib_reaction_rates` / `reaclib_reaction_rates`
                        // (`rates/public/rates_lib.f90:585-605` ->
                        // `rates/private/reaclib_eval.f90:270-288`
                        // `reaction_rates`), which skips the `reaclib_min_T9`
                        // cutoff (`reaclib_min_T9 = 1.0e-2`, `rates_def.f90:1143`)
                        // checked only in `rates/private/ratelib.f90:4148,4202,4233`
                        // (`rate_dlnT_e`, `rate_dlnT_w`, `get_reaclib_rev`). Pass
                        // `f64::NEG_INFINITY` so non-finite/`<= 0` inputs reach
                        // `reaction_rates` matching MESA.
                        "fwd_only" => {
                            assert!(!is_rev);
                            let (lam, dlam, rlam, drlam) =
                                eval_reaclib_terms_with_mode(
                                    terms,
                                    x[0],
                                    f64::NEG_INFINITY,
                                    false,
                                    true,
                                );
                            match row.out_name.as_str() {
                                "lambda" => lam,
                                "dlambda" => dlam,
                                "rlambda" => rlam,
                                "drlambda" => drlam,
                                other => panic!("unexpected {other}"),
                            }
                        }
                        "full_eval" => {
                            let (lam, _, rlam, _) = eval_reaclib_terms(
                                terms,
                                x[0],
                                f64::NEG_INFINITY,
                                false,
                            );
                            match row.out_name.as_str() {
                                "lambda" => lam,
                                "rlambda" => rlam,
                                other => panic!("unexpected {other}"),
                            }
                        }
                        "full_eval_edge" => {
                            let (lam, dlam, rlam, drlam) = eval_reaclib_terms(
                                terms,
                                x[0],
                                f64::NEG_INFINITY,
                                false,
                            );
                            match row.out_name.as_str() {
                                "lambda" => lam,
                                "dlambda" => dlam,
                                "rlambda" => rlam,
                                "drlambda" => drlam,
                                other => panic!("unexpected {other}"),
                            }
                        }
                        other => panic!("unexpected reaclib_api kind {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "reaclib_inv" => {
                    let (_, terms) =
                        cat.reaclib_terms(&row.label).expect("inv terms");
                    let got = eval_reaclib_inverse_ratio(&terms[0], x[0]);
                    assert_exact_bits(row, got);
                }
                "reaclib_inv_lam" => {
                    let (_, handle) =
                        row.label.split_once(':').expect("inv_lam lbl");
                    let (_, terms) =
                        cat.reaclib_terms(handle).expect("inv_lam terms");
                    let (inv_lam, dinv_lam) = eval_reaclib_inverse_term(
                        &terms[0], x[0], x[1], x[2], x[3],
                    );
                    let got = match row.out_name.as_str() {
                        "inv_lambda" => inv_lam,
                        "dinv_lambda_dlnT" => dinv_lam,
                        other => panic!("unexpected inv_lam col {other}"),
                    };
                    if !row.expected.is_nan() && row.expected == 0.0 {
                        assert_eq!(got.to_bits(), row.expected.to_bits());
                    }
                    assert_exact_bits(row, got);
                }
                "rev_coeff" => {
                    let (_, terms) =
                        cat.reaclib_terms(&row.label).expect("rev terms");
                    let got = match row.out_name.as_str() {
                        "inv_c1" => terms[0].inv_c1,
                        "inv_c2" => terms[0].inv_c2,
                        "inv_part1" => terms[0].inv_part[0],
                        "inv_part24" => terms[0].inv_part[23],
                        other => panic!("unexpected rev_coeff {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "raw_rate_all" | "raw_rate_fn" => {
                    let got = if row.section == "raw_rate_fn" {
                        let (_, rname) =
                            row.label.split_once(':').expect("fn lbl");
                        let ir =
                            cat.reaction_id_by_name(rname).expect("id_by_name");
                        let info = cat.reaction_by_id(ir).expect("by_id");
                        let tf = TFactors::from_log_t(x[0], x[1]);
                        eval_reaction_raw(cat, info, x[1], &tf)
                            .expect("eval_reaction_raw")
                    } else {
                        let ir = cat
                            .reaction_id_by_name(&row.label)
                            .expect("id_by_name");
                        let ir_u32 = u32::try_from(ir).expect("ir u32");
                        assert_eq!(f64::from(ir_u32).to_bits(), x[0].to_bits());
                        let tf = TFactors::from_log_t(x[1], x[2]);
                        set_raw_rate(ir, x[2], &tf).expect("set_raw_rate")
                    };
                    assert_exact_bits(row, got);
                }
                "rate_table" => {
                    let got = if row.label == "c12ag_deboer_meta" {
                        deboer.t8s.len() as f64
                    } else {
                        let (kind, rname) =
                            row.label.split_once(':').expect("tbl lbl");
                        let ir = cat.reaction_id_by_name(rname).expect("ir");
                        let info = cat.reaction_by_id(ir).expect("info");
                        let tf = TFactors::from_log_t(x[1], x[0]);
                        match kind {
                            "eval_table" => {
                                let direct = deboer.eval(x[0]).expect("eval").0;
                                let interp = eval_interp_rate_table(
                                    &deboer.t8s,
                                    &deboer.f1,
                                    x[0],
                                )
                                .expect("eval_interp")
                                .0;
                                assert_eq!(ulp_distance(direct, interp), 0);
                                eval_reaction_raw_with_overrides(
                                    cat, info, x[0], &tf, &overrides, None,
                                )
                                .expect("override eval")
                            }
                            "eval_table_rev" => {
                                eval_reaction_raw_with_overrides(
                                    cat,
                                    info,
                                    x[0],
                                    &tf,
                                    &overrides,
                                    Some("r_c12_ag_o16"),
                                )
                                .expect("override rev eval")
                            }
                            other => panic!("unexpected rate_table {other}"),
                        }
                    };
                    assert_exact_bits(row, got);
                }
                "weak_info" => {
                    let (lhs, rhs) =
                        row.label.split_once('_').expect("weak_info lbl");
                    let got = match row.out_name.as_str() {
                        "has_weak_id" => {
                            if cat.weak_by_pair(lhs, rhs).is_ok() {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        "halflife" | "Qneu" => {
                            let l_id = u16::try_from(
                                chem.get_nuclide_index(lhs).expect("lhs idx"),
                            )
                            .expect("lhs u16");
                            let r_id = u16::try_from(
                                chem.get_nuclide_index(rhs).expect("rhs idx"),
                            )
                            .expect("rhs u16");
                            let (hl, qn) = cat
                                .weak_info_by_ids(l_id, r_id)
                                .expect("weak_info_by_ids");
                            if row.out_name == "halflife" {
                                hl
                            } else {
                                qn
                            }
                        }
                        other => panic!("unexpected weak_info col {other}"),
                    };
                    assert_exact_bits(row, got);
                }
                "weaklib_ext" => {
                    let (_, pair_s) =
                        row.label.split_once(':').expect("weaklib_ext lbl");
                    let (lhs, rhs) = pair_s.split_once('_').expect("pair");
                    let use_suzuki = x[2] != 0.0;
                    let wtab =
                        cat.weak_by_pair(lhs, rhs).expect("weak_by_pair");
                    let w1 = try_eval_weak_reaction_with_table(
                        wtab, lhs, rhs, x[0], x[1], use_suzuki,
                    )
                    .expect("try_eval_weak_reaction_with_table");
                    let w2 = eval_weak_reaction_pair(
                        lhs, rhs, x[0], x[1], use_suzuki,
                    )
                    .expect("eval_weak_reaction_pair");
                    if !use_suzuki {
                        let lyerho = spyres_math::log10(x[1]);
                        let w3 = try_eval_weaklib_one(wtab, x[0], lyerho)
                            .expect("try_eval_weaklib_one");
                        assert_eq!(
                            ulp_distance(
                                pick_weak9(w1, &row.out_name),
                                pick_weak9(w3, &row.out_name)
                            ),
                            0
                        );
                    }
                    let got = pick_weak9(w1, &row.out_name);
                    assert_eq!(
                        ulp_distance(got, pick_weak9(w2, &row.out_name)),
                        0
                    );
                    assert_exact_bits(row, got);
                }
                "suzuki_all" => {
                    let (lhs, rhs) = row.label.split_once('_').expect("pair");
                    let stab =
                        cat.suzuki_by_pair(lhs, rhs).expect("suzuki_by_pair");
                    let ev = try_eval_suzuki_one(stab, x[0], x[1])
                        .expect("try_eval_suzuki_one");
                    if stab.has_capture && row.out_name == "lambda" {
                        let log_t = spyres_math::log10(x[0]) + 9.0;
                        let (bval, _, _) = try_bilinear_interp_2d(
                            &stab.logts,
                            &stab.lyerhos,
                            &stab.capture_rate,
                            log_t,
                            x[1],
                        )
                        .expect("try_bilinear_interp_2d");
                        assert!(bval.is_finite());
                    }
                    let got = pick_weak9(ev, &row.out_name);
                    assert_exact_bits(row, got);
                }
                "reaclib_w_edge" => {
                    let (_, handle) =
                        row.label.split_once(':').expect("reaclib_w_edge lbl");
                    let (_, terms) =
                        cat.reaclib_terms(handle).expect("reaclib_terms w");
                    let (lam, dlam, rlam, drlam) = eval_reaclib_terms(
                        terms,
                        x[0],
                        DEFAULT_REACLIB_MIN_T9,
                        false,
                    );
                    let got = match row.out_name.as_str() {
                        "lambda" => lam,
                        "dlambda" => dlam,
                        "rlambda" => rlam,
                        "drlambda" => drlam,
                        other => {
                            panic!("unexpected reaclib_w_edge col {other}")
                        }
                    };
                    assert_exact_bits(row, got);
                    consumed_added += 1;
                }
                "is_weak_reaction" => {
                    let ir = cat
                        .reaction_id_by_name(&row.label)
                        .expect("is_weak reaction id");
                    let rxn =
                        cat.reaction_by_id(ir).expect("is_weak reaction info");
                    let got = if is_weak_reaction(rxn) {
                        1.0_f64
                    } else {
                        0.0_f64
                    };
                    assert_eq!(
                        got.to_bits(),
                        if ReactionInfo::is_weak_reaction(rxn) {
                            1.0_f64
                        } else {
                            0.0_f64
                        }
                        .to_bits()
                    );
                    assert_exact_bits(row, got);
                    consumed_added += 1;
                }
                "weak_info_eval" => {
                    let (pair_s, rxn_name) =
                        row.label.split_once(':').expect("weak_info_eval lbl");
                    let (lhs, rhs) = pair_s.split_once('_').expect("pair");
                    let ir = cat
                        .reaction_id_by_name(rxn_name)
                        .expect("weak_info_eval reaction id");
                    let rxn =
                        cat.reaction_by_id(ir).expect("weak_info_eval rxn");
                    let ev = eval_weak_reaction_info(
                        &active_weak,
                        lhs,
                        rhs,
                        Some(rxn),
                        x[0],
                        x[1],
                        false,
                        false,
                        &WeaklibBlendControls::default(),
                    )
                    .expect("eval_weak_reaction_info");
                    let got = pick_weak9(ev, &row.out_name);
                    assert_exact_bits(row, got);
                    consumed_added += 1;
                }
                _ => {}
            }
        }
        assert_eq!(consumed_added, 51, "all new rates sections consumed");
    });
}
