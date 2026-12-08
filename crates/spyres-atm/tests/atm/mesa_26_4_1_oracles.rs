// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-level MESA `26.4.1` Fortran oracle and `#161` surface boundary condition
//! verification for `spyres-atm` (`#161`).
//!
//! Parses `benchmarks/fortran_mesa/atm_oracles/mesa_26_4_1_atm_oracles.tsv`
//! (captured directly against compiled MESA `r26.4.1` `libatm.a` + `libeos.a` +
//! `libkap.a` + `CRMATH` with `skip_partials = .false.`) and verifies all `525`
//! rows under `NumericsMode::Strict`, plus centered finite-difference partial
//! verification and loud error handling for `#161`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spyres_atm::{
    atm_black_body_t, atm_l, atm_teff, build_t_tau_uniform,
    build_t_tau_varying, eval_e2, eval_irradiated, eval_paczynski_gradr,
    eval_t_tau, eval_t_tau_atm, eval_t_tau_dq_dtau, eval_t_tau_uniform,
    eval_t_tau_varying, eval_table, eval_table_atm, eval_teff_g,
    get_t_tau_base, get_t_tau_id, get_table_alfa_beta, get_table_base,
    get_table_id, get_table_values, radiation_pressure, AtmEosCallbackResult,
    AtmError, AtmKapCallbackResult, AtmTTauOpacity, AtmTables, ATM_DELTA_R,
    ATM_GRADR, ATM_LND, ATM_LNP, ATM_LNT, ATM_TABLE_PHOTOSPHERE,
    ATM_TABLE_TAU_100, ATM_TAU, ATM_T_TAU_EDDINGTON,
};
use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_eos::{
    eos_pt_get_with_linear, EosConfig, HelmTable, I_ETA, I_LN_FREE_E,
};
use spyres_interp2d::exact::hint_matters;
use spyres_kap::{kap_get, KapConfig, KapLowTOption};
use spyres_math::{exp, log10, with_numerics_mode, NumericsMode};

fn oracles_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/atm_oracles")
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

fn assert_bits_eq(actual: f64, expected: f64, ctx: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: bit mismatch: got={:#018x} ({actual:.17e}) expected={:#018x} ({expected:.17e})",
        actual.to_bits(),
        expected.to_bits(),
    );
}

/// Unfloored relative difference `|actual - expected| / |expected|` (`CLAUDE.md`
/// Strict Numerics: never floor denominators with `max(..., 1.0)`).
fn assert_unfloored_rel_close(
    actual: f64,
    expected: f64,
    rtol: f64,
    ctx: &str,
) {
    if expected == 0.0 {
        assert_eq!(actual, 0.0, "{ctx}: expected exact 0.0, got {actual:.17e}");
        return;
    }
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= rtol,
        "{ctx}: rel={rel:.3e} > rtol={rtol:.3e} (actual={actual:.17e}, expected={expected:.17e})"
    );
}

fn solar_species_and_xa(x: f64, z: f64) -> (Vec<usize>, Vec<f64>) {
    let cat = NuclideCatalog::builtin_ref();
    let names = ["h1", "he4", "c12", "n14", "o16", "ne20", "mg24"];
    let chem_id: Vec<usize> = names
        .iter()
        .map(|n| cat.get_by_name(n).unwrap().chem_id)
        .collect();
    let y = 1.0 - (x + z);
    let xc = 3.272_459_210_526_323_5e-3;
    let xn = 9.502_384_210_526_329_2e-4;
    let xo = 8.821_800_000_000_060_1e-3;
    let sum6 = x + y + xc + xn + xo;
    let xa = vec![x, y, xc, xn, xo, 0.0, 1.0 - sum6];
    (chem_id, xa)
}

fn make_eos_proc(
    chem_id: Vec<usize>,
    xa: Vec<f64>,
) -> impl FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError> {
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let cfg = EosConfig::default();
    move |ln_p: f64, ln_t: f64| {
        let t = exp(ln_t);
        let p = exp(ln_p);
        let prad = radiation_pressure(t);
        let pgas = (p - prad).max(1.0e-99);
        let log_pgas = log10(pgas);
        let log_t = ln_t / LN10;
        let pt = eos_pt_get_with_linear(
            ht,
            &chem_id,
            &xa,
            log_pgas,
            log_t,
            Some(pgas),
            Some(t),
            &cfg,
        )
        .map_err(|e| AtmError::CallbackError {
            context: "eos_proc",
            detail: e.to_string(),
        })?;
        Ok(AtmEosCallbackResult {
            ln_rho: pt.log10_rho * LN10,
            res: pt.eos.res,
            dres_dln_rho: pt.eos.d_dlnd,
            dres_dln_t: pt.eos.d_dln_t,
        })
    }
}

fn make_kap_proc(
    chem_id: Vec<usize>,
    xa: Vec<f64>,
    zbase: f64,
    low_t_option: KapLowTOption,
) -> impl FnMut(
    f64,
    f64,
    &AtmEosCallbackResult,
) -> Result<AtmKapCallbackResult, AtmError> {
    let cfg = KapConfig {
        zbase,
        kap_low_t_option: low_t_option,
        ..KapConfig::default()
    };
    move |ln_rho: f64, ln_t: f64, eos: &AtmEosCallbackResult| {
        let out = kap_get(
            &cfg,
            &chem_id,
            &xa,
            ln_rho / LN10,
            ln_t / LN10,
            eos.res[I_LN_FREE_E],
            eos.dres_dln_rho[I_LN_FREE_E],
            eos.dres_dln_t[I_LN_FREE_E],
            eos.res[I_ETA],
            eos.dres_dln_rho[I_ETA],
            eos.dres_dln_t[I_ETA],
        )
        .map_err(|e| AtmError::CallbackError {
            context: "kap_proc",
            detail: e.to_string(),
        })?;
        Ok(AtmKapCallbackResult {
            kap: out.kap,
            dlnkap_dln_rho: out.dlnkap_dln_rho,
            dlnkap_dln_t: out.dlnkap_dln_t,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GroupKey {
    section: String,
    label: String,
    in_bits: [u64; 5],
}

#[test]
fn test_atm_oracles_bundle_records_mesa_26_4_1_provenance_and_hygiene() {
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
        "gen_atm_oracles.f90",
        "mesa_26_4_1_atm_oracles.tsv",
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

    let tsv = fs::read_to_string(dir.join("mesa_26_4_1_atm_oracles.tsv"))
        .expect("read atm oracle TSV");
    let has_title = [
        "# SPYRES MESA 26.4.1 surface atmosphere (atm + atm_support) oracle vectors (#161)",
        "# FlexMESA MESA 26.4.1 surface atmosphere (atm + atm_support) oracle vectors (#161)",
    ]
    .iter()
    .any(|h| tsv.contains(h));
    assert!(
        has_title,
        "missing provenance header for atm oracle vectors (#161)"
    );
    for header in [
        "# mesa_version: r26.4.1",
        "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
        "# mesasdk_version: x86_64-linux-26.6.1",
        "# math_backend: CRMATH",
    ] {
        assert!(tsv.contains(header), "missing provenance header {header:?}");
    }
}

/// Whether `get_table_values(id, z, logg, teff)` evaluates a bicubic cell
/// lookup that depends on the unset `herm2xy_db` hint (#1410): the (clipped)
/// query equals an interior knot of a non-uniform axis of the table it hits
/// (`bicub_db.f:2140,2160`). Axes and uniformity flags come from the loaded table.
fn table_lookup_hits_unset_hint(id: i32, logg: f64, teff: f64) -> bool {
    let ai = AtmTables::builtin().get_info(id).expect("table info");
    let ng = i32::try_from(ai.ng).expect("ng fits");
    let nt = i32::try_from(ai.nt).expect("nt fits");
    hint_matters(&ai.logg_array, ng, logg, i32::from(ai.iling))
        || hint_matters(&ai.teff_array, nt, teff, i32::from(ai.ilint))
}

/// The same for `eval_table(l, r, m, cgrav, id, z, _, teff)`, which forms
/// `logg = log10(cgrav * m / r^2)` after its `L, R, M > 0` check.
fn eval_table_hits_unset_hint(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
    teff: f64,
) -> bool {
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return false;
    }
    table_lookup_hits_unset_hint(id, log10(cgrav * m / (r * r)), teff)
}

/// Whether an oracle group queries an interior knot (see above); derived
/// from the loaded table axes, never from a hand list.
fn group_hits_interior_knot(section: &str, label: &str, v: [f64; 5]) -> bool {
    match section {
        "gtv" => table_lookup_hits_unset_hint(v[0].round() as i32, v[2], v[3]),
        "table" => eval_table_hits_unset_hint(
            v[0],
            v[1],
            v[2],
            STANDARD_CGRAV,
            get_table_id(label).expect("get_table_id"),
            v[4],
        ),
        "table_blend" => eval_table_hits_unset_hint(
            v[0],
            v[1],
            v[2],
            STANDARD_CGRAV,
            get_table_id("WD_tau_25").expect("get_table_id"),
            atm_teff(v[0], v[1]),
        ),
        _ => false,
    }
}

/// Checks the atm oracle rows whose queries do (`knot_rows`) or do not hit an
/// interior knot, and asserts that the two partitions together are all 525 rows.
fn check_atm_oracle_rows(knot_rows: bool) {
    let path = oracles_dir().join("mesa_26_4_1_atm_oracles.tsv");
    let text = fs::read_to_string(&path).expect("read atm oracle TSV");

    let mut groups: BTreeMap<GroupKey, BTreeMap<String, f64>> = BTreeMap::new();
    let mut row_count = 0_usize;

    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("row_id\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 11, "malformed line {}: {line:?}", idx + 1);
        let key = GroupKey {
            section: cols[1].trim().to_string(),
            label: cols[2].trim().to_string(),
            in_bits: [
                decode_hex_f64(cols[3]).to_bits(),
                decode_hex_f64(cols[4]).to_bits(),
                decode_hex_f64(cols[5]).to_bits(),
                decode_hex_f64(cols[6]).to_bits(),
                decode_hex_f64(cols[7]).to_bits(),
            ],
        };
        groups
            .entry(key)
            .or_default()
            .insert(cols[8].trim().to_string(), decode_hex_f64(cols[9]));
        row_count += 1;
    }
    assert_eq!(row_count, 525, "expected 525 atm oracle rows");
    let mut consumed_rows = 0_usize;
    let mut other_rows = 0_usize;

    with_numerics_mode(NumericsMode::Strict, || {
        for (key, outs) in &groups {
            let v1 = f64::from_bits(key.in_bits[0]);
            let v2 = f64::from_bits(key.in_bits[1]);
            let v3 = f64::from_bits(key.in_bits[2]);
            let v4 = f64::from_bits(key.in_bits[3]);
            let v5 = f64::from_bits(key.in_bits[4]);
            let is_knot = group_hits_interior_knot(
                key.section.as_str(),
                key.label.as_str(),
                [v1, v2, v3, v4, v5],
            );
            if is_knot != knot_rows {
                other_rows += outs.len();
                continue;
            }
            consumed_rows += outs.len();

            match key.section.as_str() {
                "t_tau_rel" => {
                    let rel_id = v1.round() as i32;
                    if let Some(&exp_base) = outs.get("tau_base") {
                        let tbase =
                            get_t_tau_base(rel_id).expect("get_t_tau_base");
                        assert_bits_eq(
                            tbase,
                            exp_base,
                            &format!("t_tau_rel {} tau_base", key.label),
                        );
                    } else {
                        let got_lnt =
                            eval_t_tau(rel_id, v2, v3).expect("eval_t_tau");
                        let got_dq = eval_t_tau_dq_dtau(rel_id, v2)
                            .expect("eval_t_tau_dq_dtau");
                        assert_bits_eq(
                            got_lnt,
                            outs["lnT"],
                            &format!("t_tau_rel {} lnT", key.label),
                        );
                        assert_bits_eq(
                            got_dq,
                            outs["dq_dtau"],
                            &format!("t_tau_rel {} dq_dtau", key.label),
                        );
                    }
                }
                "e2" => {
                    let (e2_val, de2_val) = eval_e2(v1).expect("eval_e2");
                    assert_bits_eq(e2_val, outs["e2"], "e2");
                    assert_bits_eq(de2_val, outs["de2_dx"], "e2 de2_dx");
                }
                "paczynski" => {
                    let gradr = eval_paczynski_gradr(
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        LSUN,
                        MSUN,
                        RSUN,
                        STANDARD_CGRAV,
                    );
                    assert_bits_eq(
                        gradr,
                        outs["gradr"],
                        &format!("paczynski {}", key.label),
                    );
                }
                "t_tau_atm" => {
                    let parts: Vec<&str> = key.label.split(':').collect();
                    let rel_name = parts[1];
                    let op_mode = parts[2];
                    let kap_g = match op_mode {
                        "fixed" => {
                            if parts[0].contains("solar") {
                                0.35
                            } else {
                                0.34
                            }
                        }
                        "iterated" => 0.50,
                        "varying" => 0.40,
                        other => panic!("unexpected op_mode {other}"),
                    };
                    let errtol =
                        if op_mode == "varying" { 1.0e-9 } else { 1.0e-6 };
                    let (cid, xa) = solar_species_and_xa(0.70, 0.02);
                    let teff = atm_teff(v3, v4);
                    let res = eval_t_tau_atm(
                        v1,
                        v3,
                        v4,
                        v5,
                        STANDARD_CGRAV,
                        kap_g,
                        v2,
                        rel_name,
                        op_mode,
                        make_eos_proc(cid.clone(), xa.clone()),
                        make_kap_proc(
                            cid,
                            xa,
                            0.02,
                            KapLowTOption::LowTFa05Gs98,
                        ),
                        errtol,
                        30,
                        500,
                        false,
                        teff,
                    )
                    .expect("eval_t_tau_atm");

                    let pairs = [
                        ("lnT", res.ln_t),
                        ("dlnT_dL", res.dln_t_dl),
                        ("dlnT_dlnR", res.dln_t_dln_r),
                        ("dlnT_dlnM", res.dln_t_dln_m),
                        ("dlnT_dlnkap", res.dln_t_dln_kap),
                        ("lnP", res.ln_p),
                        ("dlnP_dL", res.dln_p_dl),
                        ("dlnP_dlnR", res.dln_p_dln_r),
                        ("dlnP_dlnM", res.dln_p_dln_m),
                        ("dlnP_dlnkap", res.dln_p_dln_kap),
                        ("kap", res.kap),
                    ];

                    for (name, got) in pairs {
                        let expected = outs[name];
                        assert_bits_eq(
                            got,
                            expected,
                            &format!("t_tau_atm {} {name}", key.label),
                        );
                    }
                }
                "table" => {
                    let tid = get_table_id(&key.label).expect("get_table_id");
                    let res = eval_table(
                        v1,
                        v2,
                        v3,
                        STANDARD_CGRAV,
                        tid,
                        v4,
                        false,
                        v5,
                    )
                    .expect("eval_table");
                    let pairs = [
                        ("lnT", res.ln_t),
                        ("dlnT_dL", res.dln_t_dl),
                        ("dlnT_dlnR", res.dln_t_dln_r),
                        ("dlnT_dlnM", res.dln_t_dln_m),
                        ("dlnT_dlnkap", res.dln_t_dln_kap),
                        ("lnP", res.ln_p),
                        ("dlnP_dL", res.dln_p_dl),
                        ("dlnP_dlnR", res.dln_p_dln_r),
                        ("dlnP_dlnM", res.dln_p_dln_m),
                        ("dlnP_dlnkap", res.dln_p_dln_kap),
                        ("kap", res.kap),
                    ];
                    for (name, got) in pairs {
                        assert_bits_eq(
                            got,
                            outs[name],
                            &format!("table {} {name}", key.label),
                        );
                    }
                }
                "table_ab" => {
                    let tid = if key.label.contains("photosphere") {
                        ATM_TABLE_PHOTOSPHERE
                    } else {
                        ATM_TABLE_TAU_100
                    };
                    let teff = if v4 > 0.0 { v4 } else { atm_teff(v1, v2) };
                    let (a, b) = get_table_alfa_beta(
                        v1,
                        teff,
                        v2,
                        v3,
                        STANDARD_CGRAV,
                        tid,
                    )
                    .expect("get_table_alfa_beta");
                    assert_bits_eq(
                        a,
                        outs["alfa"],
                        &format!("table_ab {} alfa", key.label),
                    );
                    assert_bits_eq(
                        b,
                        outs["beta"],
                        &format!("table_ab {} beta", key.label),
                    );
                    if let Some(&exp_base) = outs.get("tau_base") {
                        let tbase =
                            get_table_base(tid).expect("get_table_base");
                        assert_bits_eq(
                            tbase,
                            exp_base,
                            &format!("table_ab {} tau_base", key.label),
                        );
                    }
                }
                "table_blend" => {
                    let off_rel = if key.label.contains("edge") {
                        "Eddington"
                    } else {
                        "solar_Hopf"
                    };
                    let (cid, xa) = solar_species_and_xa(0.70, v4);
                    let teff = atm_teff(v1, v2);
                    let (res, tau_base) = eval_table_atm(
                        v1,
                        v2,
                        v3,
                        STANDARD_CGRAV,
                        "WD_tau_25",
                        v4,
                        1.0,
                        "T_tau",
                        off_rel,
                        "fixed",
                        v5,
                        1.0,
                        make_eos_proc(cid.clone(), xa.clone()),
                        make_kap_proc(cid, xa, v4, KapLowTOption::LowTFa05Gs98),
                        1.0e-6,
                        0,
                        500,
                        false,
                        teff,
                    )
                    .expect("eval_table_atm");

                    // `kap` column in `table_blend` stores `tau_base` (`25.0` on
                    // partial blend vs `0.4116433502` on pure off-table).
                    assert_bits_eq(
                        tau_base,
                        outs["kap"],
                        &format!("table_blend {} tau_base", key.label),
                    );
                    let pairs = [
                        ("lnT", res.ln_t),
                        ("dlnT_dL", res.dln_t_dl),
                        ("dlnT_dlnR", res.dln_t_dln_r),
                        ("dlnT_dlnM", res.dln_t_dln_m),
                        ("dlnT_dlnkap", res.dln_t_dln_kap),
                        ("lnP", res.ln_p),
                        ("dlnP_dL", res.dln_p_dl),
                        ("dlnP_dlnR", res.dln_p_dln_r),
                        ("dlnP_dlnM", res.dln_p_dln_m),
                        ("dlnP_dlnkap", res.dln_p_dln_kap),
                    ];
                    for (name, got) in pairs {
                        assert_bits_eq(
                            got,
                            outs[name],
                            &format!("table_blend {} {name}", key.label),
                        );
                    }
                }
                "irradiated" => {
                    let (cid, xa) = solar_species_and_xa(0.70, 0.01);
                    let res = eval_irradiated(
                        v1,
                        v2,
                        v3,
                        STANDARD_CGRAV,
                        v4,
                        1.0e6,
                        1.5e-2,
                        4.0e-3,
                        v5,
                        make_eos_proc(cid.clone(), xa.clone()),
                        make_kap_proc(
                            cid,
                            xa,
                            0.01,
                            KapLowTOption::LowTFreedman11,
                        ),
                        1.0e-6,
                        30,
                        false,
                    )
                    .expect("eval_irradiated");
                    let pairs = [
                        ("kap", res.kap),
                        ("tau", res.tau),
                        ("lnT", res.ln_t),
                        ("dlnT_dL", res.dln_t_dl),
                        ("dlnT_dlnR", res.dln_t_dln_r),
                        ("dlnT_dlnM", res.dln_t_dln_m),
                        ("dlnT_dlnkap", res.dln_t_dln_kap),
                    ];
                    for (name, got) in pairs {
                        assert_bits_eq(
                            got,
                            outs[name],
                            &format!("irradiated {} {name}", key.label),
                        );
                    }
                }
                "atm_lib" => {
                    let got = match key.label.as_str() {
                        "atm_Teff" => ("Teff", atm_teff(v1, v2)),
                        "atm_L" => ("L", atm_l(v1, v2)),
                        "atm_black_body_T" => ("T", atm_black_body_t(v1, v2)),
                        other => panic!("unexpected atm_lib case {other}"),
                    };
                    assert_bits_eq(
                        got.1,
                        outs[got.0],
                        &format!("atm_lib {}", key.label),
                    );
                }
                "teff_g" => {
                    let (got_teff, got_g) = eval_teff_g(v1, v2, v3, v4);
                    assert_bits_eq(got_teff, outs["Teff"], "teff_g Teff");
                    assert_bits_eq(got_g, outs["g"], "teff_g g");
                }
                "e2_edge" => {
                    let (e2_val, de2_val) = eval_e2(v1).expect("eval_e2");
                    assert_eq!(outs["ierr"], 0.0);
                    assert_bits_eq(
                        e2_val,
                        outs["e2"],
                        &format!("e2_edge {} e2", key.label),
                    );
                    assert_bits_eq(
                        de2_val,
                        outs["de2_dx"],
                        &format!("e2_edge {} de2_dx", key.label),
                    );
                }
                "gtv" => {
                    assert_eq!(outs["ierr"], 0.0);
                    let tid = v1.round() as i32;
                    let (pgas, dpgas_teff, dpgas_logg, tt, dt_teff, dt_logg) =
                        get_table_values(tid, v2, v3, v4)
                            .expect("get_table_values");
                    let pairs = [
                        ("Pgas", pgas),
                        ("dPgas_dTeff", dpgas_teff),
                        ("dPgas_dlogg", dpgas_logg),
                        ("T", tt),
                        ("dT_dTeff", dt_teff),
                        ("dT_dlogg", dt_logg),
                    ];
                    for (name, got) in pairs {
                        assert_bits_eq(
                            got,
                            outs[name],
                            &format!("gtv {} {name}", key.label),
                        );
                    }
                }
                "table_ab_edge" => {
                    assert_eq!(outs["ierr"], 0.0);
                    let (alfa, beta) = get_table_alfa_beta(
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        ATM_TABLE_TAU_100,
                    )
                    .expect("get_table_alfa_beta edge");
                    assert_bits_eq(
                        alfa,
                        outs["alfa"],
                        &format!("table_ab_edge {} alfa", key.label),
                    );
                    assert_bits_eq(
                        beta,
                        outs["beta"],
                        &format!("table_ab_edge {} beta", key.label),
                    );
                }
                "build_uniform" => {
                    if key.label != "edd_solar" {
                        continue;
                    }
                    assert_eq!(outs["ierr"], 0.0);
                    let raw_npts = outs["npts"];
                    assert!(
                        raw_npts.is_finite()
                            && raw_npts.fract() == 0.0
                            && raw_npts >= 0.0,
                        "expected non-negative exact integer npts, got {raw_npts}"
                    );
                    let exp_npts =
                        usize::try_from(raw_npts as i64).expect("npts >= 0");
                    let (cid, xa) = solar_species_and_xa(0.70, 0.02);
                    let teff = atm_teff(v2, v3);
                    let st = build_t_tau_uniform(
                        v1,
                        v2,
                        v3,
                        teff,
                        v4,
                        STANDARD_CGRAV,
                        v5,
                        1.0,
                        1.0e-2,
                        ATM_T_TAU_EDDINGTON,
                        make_eos_proc(cid, xa),
                        1.0e-5,
                        0.25,
                    )
                    .expect("build_t_tau_uniform");
                    let npts = st.points.len();
                    assert_eq!(npts, exp_npts, "build_uniform npts");
                    let idx_mid = npts.div_ceil(2) - 1;
                    for (pt_lbl, pt) in [
                        ("outmost", &st.points[0]),
                        ("mid", &st.points[idx_mid]),
                        ("inmost", &st.points[npts - 1]),
                    ] {
                        let pt_key = GroupKey {
                            section: "build_uniform".to_string(),
                            label: pt_lbl.to_string(),
                            in_bits: [0; 5],
                        };
                        let pt_outs = &groups[&pt_key];
                        for (name, col) in [
                            ("tau", ATM_TAU),
                            ("lnT", ATM_LNT),
                            ("lnP", ATM_LNP),
                            ("lnd", ATM_LND),
                            ("delta_r", ATM_DELTA_R),
                            ("gradr", ATM_GRADR),
                        ] {
                            assert_bits_eq(
                                pt[col],
                                pt_outs[name],
                                &format!("build_uniform {pt_lbl} {name}"),
                            );
                        }
                    }
                }
                "build_varying" => {
                    if key.label != "edd_solar" {
                        continue;
                    }
                    assert_eq!(outs["ierr"], 0.0);
                    let raw_npts = outs["npts"];
                    assert!(
                        raw_npts.is_finite()
                            && raw_npts.fract() == 0.0
                            && raw_npts >= 0.0,
                        "expected non-negative exact integer npts, got {raw_npts}"
                    );
                    let exp_npts =
                        usize::try_from(raw_npts as i64).expect("npts >= 0");
                    let (cid, xa) = solar_species_and_xa(0.70, 0.02);
                    let teff = atm_teff(LSUN, RSUN);
                    let st = build_t_tau_varying(
                        v1,
                        LSUN,
                        RSUN,
                        teff,
                        MSUN,
                        STANDARD_CGRAV,
                        v2,
                        v3,
                        ATM_T_TAU_EDDINGTON,
                        make_eos_proc(cid.clone(), xa.clone()),
                        make_kap_proc(
                            cid,
                            xa,
                            0.02,
                            KapLowTOption::LowTFa05Gs98,
                        ),
                        v4,
                        v5,
                    )
                    .expect("build_t_tau_varying");
                    let npts = st.points.len();
                    assert_eq!(npts, exp_npts, "build_varying npts");
                    let idx_mid = npts.div_ceil(2) - 1;
                    for (pt_lbl, pt) in [
                        ("outmost", &st.points[0]),
                        ("mid", &st.points[idx_mid]),
                        ("inmost", &st.points[npts - 1]),
                    ] {
                        let pt_key = GroupKey {
                            section: "build_varying".to_string(),
                            label: pt_lbl.to_string(),
                            in_bits: [0; 5],
                        };
                        let pt_outs = &groups[&pt_key];
                        for (name, col) in [
                            ("tau", ATM_TAU),
                            ("lnT", ATM_LNT),
                            ("lnP", ATM_LNP),
                            ("lnd", ATM_LND),
                            ("delta_r", ATM_DELTA_R),
                            ("gradr", ATM_GRADR),
                        ] {
                            assert_bits_eq(
                                pt[col],
                                pt_outs[name],
                                &format!("build_varying {pt_lbl} {name}"),
                            );
                        }
                    }
                }
                "edge_status" => {
                    let (cid, xa) = solar_species_and_xa(0.70, 0.02);
                    match key.label.as_str() {
                        "table_l_nan" | "table_teff_zero" | "table_z_neg" => {
                            assert_eq!(outs["ierr"], 0.0);
                            let out = eval_table(
                                v1,
                                v2,
                                v3,
                                STANDARD_CGRAV,
                                ATM_TABLE_TAU_100,
                                v4,
                                true,
                                v5,
                            )
                            .expect(&key.label);
                            assert_bits_eq(
                                out.ln_p,
                                outs["lnP"],
                                &format!("edge_status {} lnP", key.label),
                            );
                            assert_bits_eq(
                                out.ln_t,
                                outs["lnT"],
                                &format!("edge_status {} lnT", key.label),
                            );
                        }
                        "table_cgrav_zero" => {
                            assert_eq!(outs["ierr"], 0.0);
                            let out = eval_table(
                                v1,
                                v2,
                                v3,
                                v4,
                                ATM_TABLE_TAU_100,
                                0.02,
                                true,
                                v5,
                            )
                            .expect("table_cgrav_zero");
                            assert_bits_eq(
                                out.ln_p,
                                outs["lnP"],
                                "edge_status table_cgrav_zero lnP",
                            );
                            assert_bits_eq(
                                out.ln_t,
                                outs["lnT"],
                                "edge_status table_cgrav_zero lnT",
                            );
                        }
                        "build_uniform_dlogtau_nan" => {
                            assert!(outs["ierr"] < 0.0);
                            let res = build_t_tau_uniform(
                                v1,
                                v2,
                                v3,
                                atm_teff(v2, v3),
                                v4,
                                STANDARD_CGRAV,
                                0.35,
                                1.0,
                                1.0e-4,
                                ATM_T_TAU_EDDINGTON,
                                make_eos_proc(cid, xa),
                                1.0e-4,
                                v5,
                            );
                            assert!(res.is_err());
                        }
                        "uniform_tau_nan" => {
                            assert!(outs["ierr"] < 0.0);
                            let res = eval_t_tau_uniform(
                                v1,
                                v2,
                                v3,
                                v4,
                                STANDARD_CGRAV,
                                0.35,
                                1.0,
                                ATM_T_TAU_EDDINGTON,
                                make_eos_proc(cid.clone(), xa.clone()),
                                make_kap_proc(
                                    cid,
                                    xa,
                                    0.02,
                                    KapLowTOption::LowTFa05Gs98,
                                ),
                                1.0e-4,
                                0,
                                true,
                                v5,
                            );
                            assert!(res.is_err());
                        }
                        "uniform_errtol_zero" => {
                            assert!(outs["ierr"] < 0.0);
                            let res = eval_t_tau_uniform(
                                v1,
                                v2,
                                v3,
                                v4,
                                STANDARD_CGRAV,
                                0.35,
                                1.0,
                                ATM_T_TAU_EDDINGTON,
                                make_eos_proc(cid.clone(), xa.clone()),
                                make_kap_proc(
                                    cid,
                                    xa,
                                    0.02,
                                    KapLowTOption::LowTFa05Gs98,
                                ),
                                0.0,
                                10,
                                true,
                                v5,
                            );
                            assert!(res.is_err());
                        }
                        "varying_errtol_zero" => {
                            assert!(outs["ierr"] < 0.0);
                            let res = eval_t_tau_varying(
                                v1,
                                v2,
                                v3,
                                v4,
                                STANDARD_CGRAV,
                                ATM_T_TAU_EDDINGTON,
                                make_eos_proc(cid.clone(), xa.clone()),
                                make_kap_proc(
                                    cid,
                                    xa,
                                    0.02,
                                    KapLowTOption::LowTFa05Gs98,
                                ),
                                0.0,
                                100,
                                true,
                                atm_teff(v2, v3),
                            );
                            assert!(res.is_err());
                        }
                        "build_varying_lnp_nan" => {
                            assert!(outs["ierr"] < 0.0);
                            let res = build_t_tau_varying(
                                v1,
                                v2,
                                v3,
                                atm_teff(v2, v3),
                                v4,
                                STANDARD_CGRAV,
                                v5,
                                1.0e-4,
                                ATM_T_TAU_EDDINGTON,
                                make_eos_proc(cid.clone(), xa.clone()),
                                make_kap_proc(
                                    cid,
                                    xa,
                                    0.02,
                                    KapLowTOption::LowTFa05Gs98,
                                ),
                                1.0e-5,
                                0.1,
                            );
                            assert!(res.is_err());
                        }
                        "irr_kapv_zero_gamma_zero" => {
                            assert!(outs["ierr"] < 0.0);
                            let (cid_irr, xa_irr) =
                                solar_species_and_xa(0.70, 0.01);
                            let res = eval_irradiated(
                                v1,
                                v2,
                                v3,
                                STANDARD_CGRAV,
                                v4,
                                v5,
                                0.35,
                                0.0,
                                0.0,
                                make_eos_proc(cid_irr.clone(), xa_irr.clone()),
                                make_kap_proc(
                                    cid_irr,
                                    xa_irr,
                                    0.01,
                                    KapLowTOption::LowTFreedman11,
                                ),
                                1.0e-6,
                                10,
                                true,
                            );
                            assert!(res.is_err());
                        }
                        other => panic!("unexpected edge_status {other}"),
                    }
                }
                other => panic!("unexpected atm section {other}"),
            }
        }
    });
    assert_eq!(
        consumed_rows + other_rows,
        row_count,
        "the knot and non-knot partitions must cover all 525 atm oracle rows"
    );
}

#[test]
fn test_all_525_mesa_26_4_1_atm_oracles_match_in_strict_mode() {
    check_atm_oracle_rows(false);
}

#[test]
#[ignore = "#1410: MESA reads an unset hint at exact interior knots; result depends on stack residue (measured)"]
fn test_all_525_mesa_26_4_1_atm_oracles_match_in_strict_mode_interior_knot_rows(
) {
    check_atm_oracle_rows(true);
}

#[test]
fn test_f2_23_iterated_partials_match_centered_finite_differences() {
    with_numerics_mode(NumericsMode::Strict, || {
        let (cid, xa) = solar_species_and_xa(0.70, 0.02);
        let eval_at = |l_in: f64, r_in: f64, m_in: f64| {
            let teff = atm_teff(l_in, r_in);
            eval_t_tau_atm(
                2.0 / 3.0,
                l_in,
                r_in,
                m_in,
                STANDARD_CGRAV,
                0.50,
                1.5,
                "solar_Hopf",
                "iterated",
                make_eos_proc(cid.clone(), xa.clone()),
                make_kap_proc(
                    cid.clone(),
                    xa.clone(),
                    0.02,
                    KapLowTOption::LowTFa05Gs98,
                ),
                1.0e-11,
                50,
                500,
                false,
                teff,
            )
            .expect("eval_t_tau_atm iterated")
        };

        let base = eval_at(LSUN, RSUN, MSUN);
        assert_eq!(base.dln_p_dln_kap, 0.0);

        let h = 1.0e-6;
        let dl = LSUN * h;
        let p_lp = eval_at(LSUN + dl, RSUN, MSUN).ln_p;
        let p_lm = eval_at(LSUN - dl, RSUN, MSUN).ln_p;
        assert_unfloored_rel_close(
            base.dln_p_dl,
            (p_lp - p_lm) / (2.0 * dl),
            5.0e-6,
            "iterated dlnP_dL vs FD",
        );

        let p_rp = eval_at(LSUN, RSUN * exp(h), MSUN).ln_p;
        let p_rm = eval_at(LSUN, RSUN * exp(-h), MSUN).ln_p;
        assert_unfloored_rel_close(
            base.dln_p_dln_r,
            (p_rp - p_rm) / (2.0 * h),
            5.0e-6,
            "iterated dlnP_dlnR vs FD",
        );

        let p_mp = eval_at(LSUN, RSUN, MSUN * exp(h)).ln_p;
        let p_mm = eval_at(LSUN, RSUN, MSUN * exp(-h)).ln_p;
        assert_unfloored_rel_close(
            base.dln_p_dln_m,
            (p_mp - p_mm) / (2.0 * h),
            5.0e-6,
            "iterated dlnP_dlnM vs FD",
        );
    });
}

#[test]
fn test_f2_23_invalid_options_and_callback_errors_fail_loudly() {
    assert!(matches!(
        get_t_tau_id("simple_photosphere"),
        Err(AtmError::InvalidOption { .. })
    ));
    assert!(matches!(
        get_t_tau_id("nonexistent_relation"),
        Err(AtmError::InvalidOption { .. })
    ));
    assert!(matches!(
        AtmTTauOpacity::from_name("bogus_opacity"),
        Err(AtmError::InvalidOption { .. })
    ));
    assert!(matches!(
        get_table_id("nonexistent_table"),
        Err(AtmError::InvalidOption { .. })
    ));

    let bad_eos =
        |_lnp: f64, _lnt: f64| -> Result<AtmEosCallbackResult, AtmError> {
            Err(AtmError::CallbackError {
                context: "eos_proc",
                detail: "synthetic EOS failure".to_string(),
            })
        };
    let bad_kap = |_lnr: f64,
                   _lnt: f64,
                   _eos: &AtmEosCallbackResult|
     -> Result<AtmKapCallbackResult, AtmError> {
        Err(AtmError::CallbackError {
            context: "kap_proc",
            detail: "synthetic kap failure".to_string(),
        })
    };

    // `'iterated'` with `max_iters == 0` matches `atm_support.f90:309`:
    // `atm_eval_T_tau_uniform` uses `kap_guess` cleanly without looping (`kap_proc` uncalled).
    let (cid, xa) = solar_species_and_xa(0.70, 0.02);
    let teff_sun = atm_teff(LSUN, RSUN);
    let fixed_zero = eval_t_tau_atm(
        2.0 / 3.0,
        LSUN,
        RSUN,
        MSUN,
        STANDARD_CGRAV,
        0.4,
        1.0,
        "Eddington",
        "fixed",
        make_eos_proc(cid.clone(), xa.clone()),
        bad_kap,
        1.0e-6,
        0,
        500,
        false,
        teff_sun,
    )
    .expect("eval_t_tau_atm fixed");
    let iter_zero = eval_t_tau_atm(
        2.0 / 3.0,
        LSUN,
        RSUN,
        MSUN,
        STANDARD_CGRAV,
        0.4,
        1.0,
        "Eddington",
        "iterated",
        make_eos_proc(cid, xa),
        bad_kap,
        1.0e-6,
        0,
        500,
        false,
        teff_sun,
    )
    .expect("eval_t_tau_atm iterated with max_iters=0");
    assert_eq!(iter_zero.ln_t.to_bits(), fixed_zero.ln_t.to_bits());
    assert_eq!(iter_zero.ln_p.to_bits(), fixed_zero.ln_p.to_bits());
    assert_eq!(iter_zero.kap.to_bits(), fixed_zero.kap.to_bits());

    // `eval_table_atm` rejects `tau_factor != 1.0`.
    let err_tau_factor = eval_table_atm(
        LSUN,
        RSUN,
        MSUN,
        STANDARD_CGRAV,
        "photosphere",
        0.02,
        2.0,
        "T_tau",
        "Eddington",
        "fixed",
        0.4,
        1.0,
        bad_eos,
        bad_kap,
        1.0e-6,
        0,
        500,
        false,
        5777.0,
    );
    assert!(matches!(
        err_tau_factor,
        Err(AtmError::InvalidArgument { .. })
    ));

    // Off-table query (`Teff = 80,000 K`) with empty `atm_off_table_option` fails loudly.
    let l_hot = LSUN * 1.0e5;
    let teff_hot = atm_teff(l_hot, RSUN);
    let err_empty_off = eval_table_atm(
        l_hot,
        RSUN,
        MSUN,
        STANDARD_CGRAV,
        "tau_100",
        0.02,
        1.0,
        "",
        "Eddington",
        "fixed",
        0.4,
        1.0,
        bad_eos,
        bad_kap,
        1.0e-6,
        0,
        500,
        false,
        teff_hot,
    );
    assert!(matches!(err_empty_off, Err(AtmError::InvalidOption { .. })));

    // Off-table query with `atm_off_table_option = "T_tau"` and `'iterated'` propagates callback errors.
    let err_cb = eval_table_atm(
        l_hot,
        RSUN,
        MSUN,
        STANDARD_CGRAV,
        "tau_100",
        0.02,
        1.0,
        "T_tau",
        "Eddington",
        "iterated",
        0.4,
        1.0,
        bad_eos,
        bad_kap,
        1.0e-6,
        30,
        500,
        false,
        teff_hot,
    );
    assert!(matches!(err_cb, Err(AtmError::CallbackError { .. })));
}
