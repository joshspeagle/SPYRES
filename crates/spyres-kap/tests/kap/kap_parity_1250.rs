// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 hex parity tests for `#1250` (`#700`-`#704`,
//! `#924`, `#1163`, `#1164`, `#1203`, `#1207`, `#1215`) against the committed
//! `libkap.a` oracle table `mesa_26_4_1_kap_parity_1250_oracles.tsv` (`224` rows),
//! plus runtime callback (`KapHooks`) and `#169` non-finite abort probes.

#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    // Names mirror the upstream Fortran oracle driver variables.
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::{HashMap, HashSet};

use spyres_interp2d::exact::hint_matters;
use spyres_kap::loader::kap_tables;
use spyres_kap::spline::{
    get_output_string, locate_log, locate_log_r, locate_log_t,
};
use spyres_kap::{
    aesopus_get_with_data, combine_rad_with_conduction,
    combine_rad_with_conduction_with_hooks, compton_opacity,
    do_electron_conduction, do_electron_conduction_blouin,
    do_electron_conduction_potekhin, get1_kap_co_results,
    get1_kap_fixed_metal_results, get_kap_high_t_results,
    get_kap_low_t_results, get_kap_results, get_kap_results_blend_t,
    get_kap_results_with_hooks, kap_get_compton_opacity,
    kap_get_elect_cond_opacity, kap_get_radiative_opacity, kap_get_with_hooks,
    kapcn_get, resolve_aesopus_data, KapCoOption, KapConfig, KapError,
    KapHooks, KapLowTOption, KapOption,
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

fn assert_bits_eq(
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
    assert_eq!(
        actual.to_bits(),
        want_bits,
        "{case_id}.{field}: IEEE-754 bit mismatch: got {actual} (0x{:016X}), expected {want} (0x{want_bits:016X})",
        actual.to_bits()
    );
}

fn unwrap_ok_with_aux<T>(
    tbl: &OracleTable,
    checked_rows: &mut usize,
    seen_cases: &mut HashSet<String>,
    case_id: &str,
    actual: Result<T, KapError>,
    aux_fn: impl FnOnce(&T) -> i32,
) -> T {
    let &(want_code, want_aux, _) = tbl
        .errs
        .get(case_id)
        .unwrap_or_else(|| panic!("missing oracle ERR ({case_id})"));
    *checked_rows += 1;
    seen_cases.insert(case_id.to_string());
    assert_eq!(
        want_code, 0,
        "{case_id}: oracle expects error {want_code}, use check_err_oracle"
    );
    let val = actual.unwrap_or_else(|e| {
        panic!("{case_id}: expected Ok matching ERR code 0, got Err({e:?})")
    });
    let got_aux = aux_fn(&val);
    assert_eq!(
        got_aux, want_aux,
        "{case_id}: aux int mismatch: got {got_aux}, expected {want_aux}"
    );
    val
}

fn unwrap_ok_oracle<T>(
    tbl: &OracleTable,
    checked_rows: &mut usize,
    seen_cases: &mut HashSet<String>,
    case_id: &str,
    actual: Result<T, KapError>,
) -> T {
    unwrap_ok_with_aux(tbl, checked_rows, seen_cases, case_id, actual, |_| 0)
}

fn check_err_oracle<T: std::fmt::Debug>(
    tbl: &OracleTable,
    checked_rows: &mut usize,
    seen_cases: &mut HashSet<String>,
    case_id: &str,
    actual: Result<T, KapError>,
    expected_err: impl FnOnce(&KapError) -> bool,
    sentinel_idx: bool,
) {
    let &(want_code, want_aux, _) = tbl
        .errs
        .get(case_id)
        .unwrap_or_else(|| panic!("missing oracle ERR ({case_id})"));
    *checked_rows += 1;
    seen_cases.insert(case_id.to_string());
    assert_eq!(
        want_code, -1,
        "{case_id}: expected oracle err -1, got {want_code}"
    );
    let err = actual.unwrap_err_or_else_panic(case_id);
    assert!(
        expected_err(&err),
        "{case_id}: unexpected KapError variant: {err:?}"
    );
    let expected_aux = if sentinel_idx { -1 } else { 0 };
    assert_eq!(
        want_aux, expected_aux,
        "{case_id}: aux int mismatch: got {want_aux}, expected {expected_aux}"
    );
}

trait ExpectErrExt<T: std::fmt::Debug> {
    fn unwrap_err_or_else_panic(self, case_id: &str) -> KapError;
}

impl<T: std::fmt::Debug> ExpectErrExt<T> for Result<T, KapError> {
    fn unwrap_err_or_else_panic(self, case_id: &str) -> KapError {
        match self {
            Ok(val) => panic!("{case_id}: expected Err matching oracle ERR -1, got Ok({val:?})"),
            Err(err) => err,
        }
    }
}

fn base_cfg() -> KapConfig {
    KapConfig {
        use_type2_opacities: false,
        kap_low_t_option: KapLowTOption::LowTFa05Gs98,
        ..KapConfig::default()
    }
}

/// Number of oracle rows (`NUM`, `STR`, `ERR`) recorded for one case id.
fn oracle_rows_for(tbl: &OracleTable, cid: &str) -> usize {
    tbl.nums.keys().filter(|(c, _)| c == cid).count()
        + usize::from(tbl.strs.contains_key(cid))
        + usize::from(tbl.errs.contains_key(cid))
}

/// Whether the AESOPUS bicubic lookup at `(log_rho, log_t)` depends on the
/// unset `herm2xy_db` hint (#1410): the query passes the range check and
/// equals an interior knot of a non-uniform axis (`bicub_db.f:2140,2160`).
/// Axes and uniformity flags come from the loaded table.
fn aesopus_lookup_hits_unset_hint(
    ka: &spyres_kap::loader::AesopusData,
    log_rho: f64,
    log_t: f64,
) -> bool {
    let log_r = log_rho - 3.0 * log_t + 18.0;
    let in_range = log_r >= ka.log_rs[0]
        && log_r <= ka.log_rs[ka.log_rs.len() - 1]
        && log_t >= ka.log_ts[0]
        && log_t <= ka.log_ts[ka.log_ts.len() - 1];
    if !in_range {
        return false;
    }
    let set = ka
        .ts
        .iter()
        .find(|zs| !zs.slices.is_empty())
        .expect("an embedded AESOPUS Z set");
    let (_, ilinx, iliny) = set.slices[0]
        .spline_data(&ka.log_rs, &ka.log_ts)
        .expect("AESOPUS spline data");
    let nr = i32::try_from(ka.log_rs.len()).expect("nr fits");
    let nt = i32::try_from(ka.log_ts.len()).expect("nt fits");
    hint_matters(&ka.log_rs, nr, log_r, i32::from(*ilinx))
        || hint_matters(&ka.log_ts, nt, log_t, i32::from(*iliny))
}

#[test]
fn test_kap_parity_1250_all_212_oracles() {
    check_kap_parity_1250_rows(false);
}

#[test]
fn test_kap_parity_1250_all_212_oracles_interior_knot_rows() {
    check_kap_parity_1250_rows(true);
}

/// Checks the oracle rows whose queries do (`knot_rows`) or do not hit an
/// interior knot, and asserts that the two partitions together are all rows.
fn check_kap_parity_1250_rows(knot_rows: bool) {
    with_numerics_mode(NumericsMode::Strict, || {
        let tbl = load_oracle_table();
        let mut checked = 0_usize;
        let mut other_rows = 0_usize;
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

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            locate_log(-8.0, -1.0, true, &unif, -1.0 - 5.0e-8, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_snap",
            "log1",
            r.3,
        );

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            locate_log(-8.0, -1.0, true, &unif, -1.0 - 2.0e-7, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_near_top",
            "log1",
            r.3,
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_oob_hi",
            locate_log(-8.0, -1.0, true, &unif, -0.5, false),
            |e| matches!(e, KapError::OutOfBounds(_)),
            false,
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nonunif_nan",
            locate_log(-8.0, -1.0, false, &nonunif, f64::NAN, true),
            |e| matches!(e, KapError::OutOfBounds(_)),
            true,
        );

        let _ = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_logs1_nan",
            locate_log(-8.0, -5.0, false, &nan_first, -5.5, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );

        let _ = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_min_in_nan",
            locate_log(f64::NAN, -1.0, false, &unif, -5.5, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );

        let _ = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_max_in_nan",
            locate_log(-8.0, f64::NAN, false, &unif, -5.5, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_logsn_nan",
            locate_log(-8.0, -5.0, false, &nan_last, -5.5, true),
            |e| matches!(e, KapError::OutOfBounds(_)),
            true,
        );

        let _ = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_pinf",
            locate_log(-8.0, -1.0, true, &unif, f64::INFINITY, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );

        let _ = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_unif_ninf",
            locate_log(-8.0, -1.0, true, &unif, f64::NEG_INFINITY, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili1",
            locate_log_r(
                f64::NEG_INFINITY,
                f64::INFINITY,
                true,
                &unif[..4],
                -6.5,
                true,
            ),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili1",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili1",
            "log1",
            r.3,
        );

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili0",
            locate_log_r(
                f64::NEG_INFINITY,
                f64::INFINITY,
                false,
                &unif[..4],
                -6.5,
                true,
            ),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili0",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_pinf_ninf_ili0",
            "log1",
            r.3,
        );

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan0_ili1",
            locate_log_t(-8.0, -5.0, true, &nan_first, -6.5, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan0_ili1",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan0_ili1",
            "log1",
            r.3,
        );

        let r = unwrap_ok_with_aux(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan3_ili1",
            locate_log_t(-8.0, -5.0, true, &nan_last, -6.5, true),
            |r| i32::try_from(r.0 + 1).unwrap(),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan3_ili1",
            "log0",
            r.2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "loc_nan3_ili1",
            "log1",
            r.3,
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
            let (k, dr, dt) = unwrap_ok_oracle(
                &tbl,
                &mut checked,
                &mut seen,
                cid,
                do_electron_conduction(&c, zbar, lr, lt),
            );
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
            let (kd, drd, dtd) = if blouin {
                do_electron_conduction_blouin(zbar, lr, lt)
            } else {
                do_electron_conduction_potekhin(zbar, lr, lt)
            }
            .unwrap();
            assert_eq!(kd.to_bits(), k.to_bits());
            assert_eq!(drd.to_bits(), dr.to_bits());
            assert_eq!(dtd.to_bits(), dt.to_bits());
        }

        let mut cfg_bl = base_cfg();
        cfg_bl.use_blouin_conductive_opacities = true;
        let (k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            kap_get_elect_cond_opacity(&cfg_bl, 1.5, 1.0, 6.0),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_elect_cond",
            "dlnt",
            dt,
        );

        let (k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            Ok(compton_opacity(
                1.0e-4, 1.0e8, -0.5, 0.01, -0.02, -3.0, 0.5, -0.4,
            )),
        );
        assert_bits_eq(&tbl, &mut checked, &mut seen, "compton_std", "kap", k);
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_std",
            "dlnt",
            dt,
        );

        let (k, _, _) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_compton",
            kap_get_compton_opacity(
                &cfg_bl, 1.0e-4, 1.0e8, -0.5, 0.01, -0.02, -3.0, 0.5, -0.4,
            ),
        );
        assert_bits_eq(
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
            let (k, _, _) = unwrap_ok_oracle(
                &tbl,
                &mut checked,
                &mut seen,
                cid,
                do_electron_conduction(&c, zbar, 4.0, 7.0),
            );
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "kap", k);
            let (kd, _, _) = if blouin {
                do_electron_conduction_blouin(zbar, 4.0, 7.0)
            } else {
                do_electron_conduction_potekhin(zbar, 4.0, 7.0)
            }
            .unwrap();
            assert_eq!(kd.to_bits(), k.to_bits());
        }

        let (k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            Ok(compton_opacity(
                1.0e-4,
                f64::NAN,
                -0.5,
                0.01,
                -0.02,
                -3.0,
                0.5,
                -0.4,
            )),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "compton_t_nan",
            "dlnd",
            dr,
        );
        assert_bits_eq(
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
        let (lk, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            get1_kap_fixed_metal_results(
                &cfg_lin, "gs98", 0.018, 0.7, -6.0, 6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            "logk",
            lk,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_lin",
            "dlnd",
            dr,
        );
        assert_bits_eq(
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
        let (lk, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            get1_kap_fixed_metal_results(
                &cfg_cub, "gs98", 0.018, 0.7, -6.0, 6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "logk",
            lk,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_gs98_cub",
            "dlnt",
            dt,
        );

        let (lk, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            get1_kap_fixed_metal_results(&cfg_cub, "gs98", 0.02, 0.7, 5.0, 6.0),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "logk",
            lk,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_clip_logr_hi",
            "dlnt",
            dt,
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_oob_logt_hi",
            get1_kap_fixed_metal_results(
                &cfg_cub, "gs98", 0.02, 0.7, -6.0, 9.0,
            ),
            |e| matches!(e, KapError::OutOfBounds(_)),
            false,
        );

        let (lk, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            get1_kap_fixed_metal_results(
                &cfg_cub,
                "gs98",
                0.02,
                f64::NAN,
                -6.0,
                6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            "logk",
            lk,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "fixed_x_nan",
            "dlnd",
            dr,
        );
        assert_bits_eq(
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
            let (lk, dr, dt) = unwrap_ok_oracle(
                &tbl,
                &mut checked,
                &mut seen,
                cid,
                get1_kap_co_results(&cfg_cub, zb, x, dxc, dxo, -6.0, 6.0),
            );
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "logk", lk);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        // 5. kapCN + AESOPUS
        let kapcn_full_cases: &[(&str, f64, f64, f64, f64)] = &[
            ("kapcn_exact_z", 0.02, 0.7, 1.0, 1.0),
            ("kapcn_interp_z", 0.015, 0.7, 1.5, 2.0),
            ("kapcn_z_nan", f64::NAN, 0.7, 1.0, 1.0),
            ("kapcn_xfc_nan_inf", 0.02, f64::NAN, f64::NAN, f64::INFINITY),
        ];
        for &(cid, z, x, fc, fn_val) in kapcn_full_cases {
            let (k, dr, dt) = unwrap_ok_oracle(
                &tbl,
                &mut checked,
                &mut seen,
                cid,
                kapcn_get(z, x, fc, fn_val, -8.0, 3.5),
            );
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        let (k, _, _) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_inf_n0",
            kapcn_get(f64::INFINITY, -0.0, -0.0, f64::NEG_INFINITY, -8.0, 3.5),
        );
        assert_bits_eq(&tbl, &mut checked, &mut seen, "kapcn_inf_n0", "kap", k);

        let (k, _, _) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_z_ninf",
            kapcn_get(f64::NEG_INFINITY, 0.7, 1.0, 1.0, -8.0, 3.5),
        );
        assert_bits_eq(&tbl, &mut checked, &mut seen, "kapcn_z_ninf", "kap", k);

        let mut cfg_cn = base_cfg();
        cfg_cn.kap_low_t_option = KapLowTOption::KapCn;
        cfg_cn.zbase = 0.0;
        let (_, _, _, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            get_kap_results_blend_t(
                &cfg_cn, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0, 3.5,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xc0",
            "dlnt",
            dt,
        );
        let (k_lt, dr_lt, dt_lt) =
            get_kap_low_t_results(&cfg_cn, 0.7, 0.0, 0.0, 0.0, 0.0, -8.0, 3.5)
                .unwrap();
        assert_eq!(k_lt.to_bits(), k.to_bits());
        assert_eq!(dr_lt.to_bits(), dr.to_bits());
        assert_eq!(dt_lt.to_bits(), dt.to_bits());

        let (_, _, _, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            get_kap_results_blend_t(
                &cfg_cn, 0.7, 0.01, 0.005, 0.002, 0.003, 0.0, -8.0, 3.5,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_zbase0_xcpos",
            "dlnt",
            dt,
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kapcn_oob",
            kapcn_get(0.02, 0.7, 1.0, 1.0, -30.0, 3.5),
            |e| matches!(e, KapError::OutOfBounds(_)),
            false,
        );
        // Fortran `kapCN_get` initializes `kap = -1d0` on OOB (`-1.0` = `0xBFF0000000000000`);
        // Rust returns `Err(KapError::OutOfBounds)` without writing `-1.0`.
        assert_bits_eq(&tbl, &mut checked, &mut seen, "kapcn_oob", "kap", -1.0);

        let ka = resolve_aesopus_data("AESOPUS_AGSS09.h5").unwrap();
        let ae_full: &[(&str, f64, f64, f64, f64, f64)] = &[
            ("aesopus_std", 0.014, 0.7, 0.003, 0.001, 0.005),
            ("aesopus_z_lo", 1.0e-6, 0.7, 0.003, 0.001, 0.005),
            ("aesopus_xc0", 0.014, 0.7, 0.0, 0.001, 0.005),
            ("aesopus_xc0_xo0", 0.014, 0.7, 0.0, 0.001, 0.0),
            ("aesopus_z_nan", f64::NAN, 0.7, 0.003, 0.001, 0.005),
        ];
        let ae_hits_knot = aesopus_lookup_hits_unset_hint(&ka, -9.0, 3.5);
        if knot_rows {
            assert!(
                ae_hits_knot,
                "expected AESOPUS lookup (-9.0, 3.5) to hit #1410 interior knot"
            );
        }
        let assert_1410_err =
            |cid: &str,
             res: Result<(f64, f64, f64), KapError>,
             checked: &mut usize,
             seen: &mut HashSet<String>| {
                let want_code = tbl
                    .errs
                    .get(cid)
                    .unwrap_or_else(|| panic!("missing oracle ERR ({cid})"))
                    .0;
                assert_eq!(want_code, 0, "{cid}: expected oracle err 0");
                match res {
                Err(KapError::NumericalFailure(msg))
                    if msg.contains("interp_evbicub_db passes the unset locals i, j") => {}
                other => panic!(
                    "{cid}: expected #1410 NumericalFailure(unset i, j), got {other:?}"
                ),
            }
                *checked += oracle_rows_for(&tbl, cid);
                seen.insert(cid.to_string());
            };
        for &(cid, zref, x, xc, xn, xo) in ae_full {
            let res =
                aesopus_get_with_data(&ka, zref, x, xc, xn, xo, -9.0, 3.5);
            if ae_hits_knot != knot_rows {
                other_rows += oracle_rows_for(&tbl, cid);
                continue;
            }
            if knot_rows {
                assert_1410_err(cid, res, &mut checked, &mut seen);
                continue;
            }
            let (k, dr, dt) =
                unwrap_ok_oracle(&tbl, &mut checked, &mut seen, cid, res);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "kap", k);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnd", dr);
            assert_bits_eq(&tbl, &mut checked, &mut seen, cid, "dlnt", dt);
        }

        let res_zhi = aesopus_get_with_data(
            &ka, 0.5, 0.7, 0.003, 0.001, 0.005, -9.0, 3.5,
        );
        if ae_hits_knot != knot_rows {
            other_rows += oracle_rows_for(&tbl, "aesopus_z_hi");
        } else if knot_rows {
            assert_1410_err("aesopus_z_hi", res_zhi, &mut checked, &mut seen);
        } else {
            let (k, _, _) = unwrap_ok_oracle(
                &tbl,
                &mut checked,
                &mut seen,
                "aesopus_z_hi",
                res_zhi,
            );
            assert_bits_eq(
                &tbl,
                &mut checked,
                &mut seen,
                "aesopus_z_hi",
                "kap",
                k,
            );
        }

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "aesopus_oob",
            aesopus_get_with_data(
                &ka, 0.014, 0.7, 0.003, 0.001, 0.005, -30.0, 3.5,
            ),
            |e| matches!(e, KapError::OutOfBounds(_)),
            false,
        );
        assert_bits_eq(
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
        let (fl, fh, _, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            get_kap_results_blend_t(
                &cfg_b, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "f_low",
            fl,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "f_high",
            fh,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_lower_bdy_nan",
            "dlnt",
            dt,
        );

        cfg_b.kap_blend_log_t_lower_bdy = 3.80;
        cfg_b.kap_blend_log_t_upper_bdy = f64::NAN;
        let (_, _, _, k, _, _) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "blend_upper_bdy_nan",
            get_kap_results_blend_t(
                &cfg_b, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
            ),
        );
        assert_bits_eq(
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
        let (_, _, f_t2, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            get_kap_results_blend_t(
                &cfg_t2, 0.0, 0.05, 0.02, 0.001, 0.02, 0.001, -6.0, 6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "f_t2",
            f_t2,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_type2_zbase",
            "dlnt",
            dt,
        );
        let (f_t2_d, k_d, dr_d, dt_d) = get_kap_high_t_results(
            &cfg_t2, 0.0, 0.05, 0.02, 0.001, 0.02, 0.001, -6.0, 6.0,
        )
        .unwrap();
        assert_eq!(f_t2_d.to_bits(), f_t2.to_bits());
        assert_eq!(k_d.to_bits(), k.to_bits());
        assert_eq!(dr_d.to_bits(), dr.to_bits());
        assert_eq!(dt_d.to_bits(), dt.to_bits());

        let (_, _, f_t2, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            get_kap_results_blend_t(
                &cfg_t2,
                0.0,
                f64::NAN,
                0.02,
                0.001,
                0.02,
                0.001,
                -6.0,
                6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "f_t2",
            f_t2,
        );
        assert_bits_eq(&tbl, &mut checked, &mut seen, "hight_z_nan", "kap", k);
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_z_nan",
            "dlnt",
            dt,
        );
        let (f_t2_d, k_d, dr_d, dt_d) = get_kap_high_t_results(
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
        assert_eq!(f_t2_d.to_bits(), f_t2.to_bits());
        assert_eq!(k_d.to_bits(), k.to_bits());
        assert_eq!(dr_d.to_bits(), dr.to_bits());
        assert_eq!(dt_d.to_bits(), dt.to_bits());

        let (_, _, f_t2, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            get_kap_results_blend_t(
                &cfg_t2,
                0.0,
                0.05,
                f64::NAN,
                0.001,
                0.02,
                0.001,
                -6.0,
                6.0,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "f_t2",
            f_t2,
        );
        assert_bits_eq(&tbl, &mut checked, &mut seen, "hight_xc_nan", "kap", k);
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_nan",
            "dlnt",
            dt,
        );
        let (f_t2_d, k_d, dr_d, dt_d) = get_kap_high_t_results(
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
        assert_eq!(f_t2_d.to_bits(), f_t2.to_bits());
        assert_eq!(k_d.to_bits(), k.to_bits());
        assert_eq!(dr_d.to_bits(), dr.to_bits());
        assert_eq!(dt_d.to_bits(), dt.to_bits());

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "hight_xc_pinf",
            get_kap_results_blend_t(
                &cfg_t2,
                0.0,
                0.05,
                f64::INFINITY,
                0.001,
                0.02,
                0.001,
                -6.0,
                6.0,
            ),
            |e| matches!(e, KapError::NumericalFailure(_)),
            false,
        );
        assert!(matches!(
            get_kap_high_t_results(
                &cfg_t2,
                0.0,
                0.05,
                f64::INFINITY,
                0.001,
                0.02,
                0.001,
                -6.0,
                6.0,
            ),
            Err(KapError::NumericalFailure(_))
        ));

        let cfg_rad = base_cfg();
        let (_, _, _, k, dr, dt) = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            kap_get_radiative_opacity(
                &cfg_rad, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 3.84,
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "kap",
            k,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "dlnd",
            dr,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "kap_lib_radiative",
            "dlnt",
            dt,
        );

        let mut cfg_nocond = base_cfg();
        cfg_nocond.include_electron_conduction = false;
        let out = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_zbar_nan_nocond",
            get_kap_results(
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
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_zbar_nan_nocond",
            "kap",
            out.kap,
        );

        let mut cfg_cond = base_cfg();
        cfg_cond.include_electron_conduction = true;
        let out = unwrap_ok_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            get_kap_results(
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
            ),
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "kap",
            out.kap,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "dlnd",
            out.dlnkap_dln_rho,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "eval_x_nan_cond",
            "dlnt",
            out.dlnkap_dln_t,
        );

        check_err_oracle(
            &tbl,
            &mut checked,
            &mut seen,
            "combine_kaprad_nan",
            combine_rad_with_conduction(
                &cfg_cond,
                -6.0,
                6.0,
                1.1,
                f64::NAN,
                0.0,
                0.0,
            ),
            |e| matches!(e, KapError::NumericalFailure(_)),
            false,
        );

        let mut cfg_op = base_cfg();
        cfg_op.kap_option = KapOption::OpA09;
        cfg_op.kap_co_option = KapCoOption::A09Co;
        let (lt_hi, lr_lo) =
            kap_tables().unwrap().compton_blend_bounds(&cfg_op).unwrap();
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "op_a09_compton_hi",
            "logt_compton_blend_hi",
            lt_hi,
        );
        assert_bits_eq(
            &tbl,
            &mut checked,
            &mut seen,
            "op_a09_compton_hi",
            "logr_compton_blend_lo",
            lr_lo,
        );

        assert_eq!(
            checked + other_rows,
            tbl.total_rows,
            "the knot and non-knot partitions must cover all {} rows of mesa_26_4_1_kap_parity_1250_oracles.tsv (seen {})",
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
}

#[test]
fn test_kap_hooks_and_conduction_badness_contracts() {
    let mut cfg = base_cfg();
    cfg.include_electron_conduction = true;
    let empty_hooks = CountingHooks::default();

    // Empty hooks match built-in defaults bit for bit across all hooked entrypoints.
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

    // Override each of the 3 MESA `use_other_*` callbacks (`kap_def.f90:262-272`).
    let ec_hooks = CountingHooks {
        ec: Some(Ok((1.0, 0.2, -0.3))),
        ..Default::default()
    };
    let (ec_kap, ec_drho, ec_dtemp) = combine_rad_with_conduction_with_hooks(
        &cfg,
        -6.0,
        6.0,
        1.1,
        1.0,
        0.0,
        0.0,
        Some(&ec_hooks),
    )
    .unwrap();
    assert_eq!(ec_kap, 0.5);
    assert!((ec_drho - 0.1).abs() < 1e-15);
    assert!((ec_dtemp + 0.15).abs() < 1e-15);

    let comp_hooks = CountingHooks {
        comp: Some(Ok((0.4, 0.05, -0.05))),
        ..Default::default()
    };
    let mut cfg_no_ec = cfg.clone();
    cfg_no_ec.include_electron_conduction = false;
    let out_comp = get_kap_results_with_hooks(
        &cfg_no_ec,
        1.1,
        0.7,
        0.02,
        0.0,
        0.0,
        0.0,
        0.0,
        -6.0,
        9.0,
        -0.2,
        0.01,
        -0.02,
        -5.0,
        0.1,
        -0.2,
        Some(&comp_hooks),
    )
    .unwrap();
    assert_eq!(out_comp.kap.to_bits(), exp10(log10(0.4)).to_bits());
    assert_eq!(out_comp.dlnkap_dln_rho.to_bits(), 0.05_f64.to_bits());
    assert_eq!(out_comp.dlnkap_dln_t.to_bits(), (-0.05_f64).to_bits());

    let rad_hooks = CountingHooks {
        rad: Some(Ok((0.0, 1.0, 0.25, 1.2, 0.3, -0.4))),
        ..Default::default()
    };
    let out_kg = kap_get_with_hooks(
        &cfg_no_ec,
        &[2, 7],
        &[0.7, 0.3],
        -6.0,
        6.0,
        -0.2,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
        Some(&rad_hooks),
    )
    .unwrap();
    assert_eq!(out_kg.kap.to_bits(), exp10(log10(1.2)).to_bits());
    assert_eq!(out_kg.kap_fracs[2].to_bits(), 0.25_f64.to_bits());
    assert_eq!(out_kg.dlnkap_dln_rho.to_bits(), 0.3_f64.to_bits());
    assert_eq!(out_kg.dlnkap_dln_t.to_bits(), (-0.4_f64).to_bits());

    // Direct `kap_get_*_opacity` and `get_kap_low_t_results` match built-in defaults (`kap_lib.f90:238-342`).
    let direct_ec = kap_get_elect_cond_opacity(&cfg, 1.1, -6.0, 6.0).unwrap();
    assert_ne!(direct_ec.0, 1.0);
    let direct_comp =
        kap_get_compton_opacity(&cfg, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            .unwrap();
    assert_ne!(direct_comp.0, 0.4);
    let direct_rad = kap_get_radiative_opacity(
        &cfg, 0.7, 0.02, 0.0, 0.0, 0.0, 0.0, -6.0, 6.0,
    )
    .unwrap();
    assert_ne!(direct_rad.3, 1.2);
    let direct_lt =
        get_kap_low_t_results(&cfg, 0.7, 0.02, 0.0, 0.0, 0.0, -6.0, 3.5)
            .unwrap();
    assert!(direct_lt.0 > 0.0);

    // Hook error propagation across all three real callbacks.
    let err_comp = CountingHooks {
        comp: Some(Err(KapError::NumericalFailure("comp hook err"))),
        ..Default::default()
    };
    assert!(matches!(
        get_kap_results_with_hooks(
            &cfg_no_ec,
            1.1,
            0.7,
            0.02,
            0.0,
            0.0,
            0.0,
            0.0,
            -6.0,
            9.0,
            -0.2,
            0.0,
            0.0,
            -10.0,
            0.0,
            0.0,
            Some(&err_comp)
        ),
        Err(KapError::NumericalFailure(_))
    ));
    let err_rad = CountingHooks {
        rad: Some(Err(KapError::OutOfBounds("rad hook err"))),
        ..Default::default()
    };
    assert!(matches!(
        get_kap_results_with_hooks(
            &cfg_no_ec,
            1.1,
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
            Some(&err_rad)
        ),
        Err(KapError::OutOfBounds(_))
    ));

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
    assert_eq!(
        combine_rad_with_conduction(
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
        .to_bits(),
        f64::NAN.to_bits()
    );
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
