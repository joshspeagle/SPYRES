// SPDX-License-Identifier: GPL-3.0-or-later
//! Zero-ULP (`to_bits()`) MESA 26.4.1 Phase B R2-A wide `colors` parity tests.
//!
//! Parses every row of
//! `benchmarks/fortran_mesa/colors_r2_oracles/mesa_26_4_1_colors_r2_oracles.tsv`
//! and asserts 100% row consumption with `MESA_DIR` unset.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static R2_MISMATCHES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn push_mismatch(msg: String) {
    R2_MISMATCHES.with(|m| m.borrow_mut().push(msg));
}

use spyres_colors::{
    basename, calculate_bolometric_phot_mut, calculate_synthetic,
    calculate_synthetic_flux, calculate_synthetic_with_csv,
    compute_ab_zero_point, compute_interp_radius_lookup, compute_st_zero_point,
    compute_vega_zero_point, dilute_flux, find_bracket_index,
    find_containing_cell, find_interval, find_nearest_point, flux_to_magnitude,
    get_closest_stellar_models, h00, h01, h10, h11, hermite_tensor_interp3d,
    how_many_colors_history_columns, interp_linear_internal, interpolate_array,
    linear_interpolate, load_filter_file, load_sed_file, load_vega_file,
    remove_dat, resolve_path, simpson_integration, trapezoidal_integration,
    trilinear_interp, ColorsContext, ColorsError, ColorsLoadConfig, MagSystem,
    SedCube, SedFileGrid, SedInterpMethod, D_10PC_CM, Z_OVER_X_REF_GS98,
};
use spyres_math::{with_numerics_mode, NumericsMode};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_colors_r2_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
struct OracleRow {
    idx: usize,
    section: String,
    case_id: String,
    method: String,
    mag_system: String,
    p: [u64; 5],
    out_name: String,
    val_kind: String,
    val_hex: u64,
    val_extra: String,
}

fn oracle_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/colors_r2_oracles")
}

fn parse_hex_u64(tok: &str) -> u64 {
    let stripped = tok.strip_prefix("0x").unwrap_or(tok);
    u64::from_str_radix(stripped, 16)
        .unwrap_or_else(|e| panic!("bad hex '{tok}': {e}"))
}

fn load_r2_rows() -> Vec<OracleRow> {
    let path = oracle_root().join("mesa_26_4_1_colors_r2_oracles.tsv");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut rows = Vec::new();
    let mut header_seen = false;
    for raw in text.lines() {
        if raw.trim().is_empty() || raw.starts_with('#') {
            continue;
        }
        if !header_seen {
            header_seen = true;
            assert!(
                raw.starts_with("section\tcase_id\t"),
                "unexpected header: {raw}"
            );
            continue;
        }
        let cols: Vec<&str> = raw.split('\t').collect();
        assert_eq!(
            cols.len(),
            13,
            "expected 13 columns, got {}: {raw}",
            cols.len()
        );
        rows.push(OracleRow {
            idx: rows.len(),
            section: cols[0].to_string(),
            case_id: cols[1].to_string(),
            method: cols[2].to_string(),
            mag_system: cols[3].to_string(),
            p: [
                parse_hex_u64(cols[4]),
                parse_hex_u64(cols[5]),
                parse_hex_u64(cols[6]),
                parse_hex_u64(cols[7]),
                parse_hex_u64(cols[8]),
            ],
            out_name: cols[9].to_string(),
            val_kind: cols[10].to_string(),
            val_hex: parse_hex_u64(cols[11]),
            val_extra: cols[12].to_string(),
        });
    }
    assert!(!rows.is_empty(), "parsed zero R2 oracle rows");
    rows
}

fn pf(row: &OracleRow, i: usize) -> f64 {
    f64::from_bits(row.p[i])
}

fn check_f64_bits(row: &OracleRow, consumed: &mut [bool], actual: f64) {
    assert_eq!(row.val_kind, "f64", "row {} kind mismatch", row.idx);
    consumed[row.idx] = true;
    let abits = actual.to_bits();
    let ebits = row.val_hex;
    if abits != ebits {
        push_mismatch(format!(
            "0-ULP mismatch at row {} ({} / {} / {} / {} / {}): actual={actual:.17e} (0x{abits:016X}) vs expected={} (0x{ebits:016X})",
            row.idx,
            row.section,
            row.case_id,
            row.method,
            row.mag_system,
            row.out_name,
            row.val_extra,
        ));
    }
}

fn check_i64(row: &OracleRow, consumed: &mut [bool], actual: i64) {
    assert_eq!(row.val_kind, "i64", "row {} kind mismatch", row.idx);
    consumed[row.idx] = true;
    let exp = i64::from_ne_bytes(row.val_hex.to_ne_bytes());
    if actual != exp {
        push_mismatch(format!(
            "i64 mismatch at row {} ({} / {} / {}): actual={actual} vs exp={exp}",
            row.idx, row.section, row.case_id, row.out_name
        ));
    }
}

fn check_str(row: &OracleRow, consumed: &mut [bool], actual: &str) {
    assert_eq!(row.val_kind, "str", "row {} kind mismatch", row.idx);
    consumed[row.idx] = true;
    let trimmed = actual.trim_end();
    let expected = row
        .val_extra
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&row.val_extra);
    if trimmed != expected
        || usize::try_from(row.val_hex).ok() != Some(trimmed.len())
    {
        push_mismatch(format!(
            "str mismatch at row {} ({} / {} / {}): actual={trimmed:?} (len {}) vs exp={expected:?} (len {})",
            row.idx,
            row.section,
            row.case_id,
            row.out_name,
            trimmed.len(),
            row.val_hex
        ));
    }
}

fn parse_method(s: &str) -> SedInterpMethod {
    match s {
        "Hermite" => SedInterpMethod::Hermite,
        "Linear" => SedInterpMethod::Linear,
        "Knn" => SedInterpMethod::Knn,
        other => panic!("unknown method {other}"),
    }
}

fn make_lut(
    rows: &[OracleRow],
) -> HashMap<(String, String, String, String, String), Vec<OracleRow>> {
    let mut map: HashMap<
        (String, String, String, String, String),
        Vec<OracleRow>,
    > = HashMap::new();
    for r in rows {
        map.entry((
            r.section.clone(),
            r.case_id.clone(),
            r.method.clone(),
            r.mag_system.clone(),
            r.out_name.clone(),
        ))
        .or_default()
        .push(r.clone());
    }
    map
}

#[test]
fn test_mesa_26_4_1_colors_r2_wide_zero_ulp_oracles() {
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = load_r2_rows();
        let mut consumed = vec![false; rows.len()];
        let lut = make_lut(&rows);

        let get_one = |sec: &str,
                       cid: &str,
                       meth: &str,
                       msys: &str,
                       out: &str|
         -> OracleRow {
            let key = (
                sec.to_string(),
                cid.to_string(),
                meth.to_string(),
                msys.to_string(),
                out.to_string(),
            );
            let vec = lut
                .get(&key)
                .unwrap_or_else(|| panic!("missing oracle row {key:?}"));
            assert_eq!(vec.len(), 1, "expected unique row for {key:?}");
            vec[0].clone()
        };

        // 1. dilute
        for r in rows.iter().filter(|r| r.section == "dilute") {
            let out = dilute_flux(&[pf(r, 0)], pf(r, 1), pf(r, 2));
            check_f64_bits(r, &mut consumed, out[0]);
        }

        // 2. trap & simp
        let x2 = [1.0, 3.5];
        let y2 = [2.0, 6.0];
        let x3 = [100.0, 130.0, 210.0];
        let y3 = [1.5, 3.0, 0.5];
        let x4 = [100.0, 130.0, 210.0, 260.0];
        let y4 = [1.5, 3.0, 0.5, 2.0];
        let x5 = [10.0, 12.0, 19.0, 31.0, 50.0];
        let y5 = [0.1, 0.8, -0.3, 1.2, 0.0];
        let x6 = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0];
        let y6 = [1.0, 4.0, 16.0, 49.0, 121.0, 256.0];
        let x7 = [1.0, 2.0, 3.5, 6.0, 10.0, 15.0, 22.0];
        let y7 = [1.0e-3, 2.5e-2, 1.2e-1, 0.9, 0.4, 0.05, 1.0e-4];
        let subnorm_min = f64::from_bits(0x0000_0000_0000_0001);
        let subnorm_hi = f64::from_bits(0x000F_FFFF_FFFF_FFFF);
        let tin = f64::MIN_POSITIVE;
        let thuge = f64::MAX;
        let qnan_pos = f64::from_bits(0x7FF8_0000_0000_0000);
        let qnan_neg = f64::from_bits(0xFFF8_0000_0000_0000);

        for r in rows.iter().filter(|r| r.section == "trap") {
            let val = match r.case_id.as_str() {
                "n2_norm" => trapezoidal_integration(&x2, &y2).unwrap(),
                "n2_neg_zero" => {
                    trapezoidal_integration(&x2, &[-0.0, -0.0]).unwrap()
                }
                "n2_subnorm" => trapezoidal_integration(
                    &[0.0, 1.0],
                    &[subnorm_min, subnorm_hi],
                )
                .unwrap(),
                "n2_tiny" => {
                    trapezoidal_integration(&[0.0, 2.0], &[tin, -tin]).unwrap()
                }
                "n2_huge_ovf" => {
                    trapezoidal_integration(&[0.0, 4.0], &[thuge, thuge])
                        .unwrap()
                }
                "n2_dx_zero_inf" => {
                    trapezoidal_integration(&[2.0, 2.0], &[f64::INFINITY, 1.0])
                        .unwrap()
                }
                "n2_qnan" => {
                    trapezoidal_integration(&x2, &[qnan_pos, 1.0]).unwrap()
                }
                "n2_nqnan" => {
                    trapezoidal_integration(&x2, &[1.0, qnan_neg]).unwrap()
                }
                "n3_nonunif" => trapezoidal_integration(&x3, &y3).unwrap(),
                "n3_decreasing" => {
                    trapezoidal_integration(&[3.0, 2.0, 1.0], &y3).unwrap()
                }
                "n5_nonunif" => trapezoidal_integration(&x5, &y5).unwrap(),
                "n6_poly" => trapezoidal_integration(&x6, &y6).unwrap(),
                other => panic!("unexpected trap case {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        for r in rows.iter().filter(|r| r.section == "simp") {
            let val = match r.case_id.as_str() {
                "n2_trap_tail" => simpson_integration(&x2, &y2).unwrap(),
                "n3_nonunif" => simpson_integration(&x3, &y3).unwrap(),
                "n4_even_tail" => simpson_integration(&x4, &y4).unwrap(),
                "n5_nonunif" => simpson_integration(&x5, &y5).unwrap(),
                "n6_poly" => simpson_integration(&x6, &y6).unwrap(),
                "n7_odd" => simpson_integration(&x7, &y7).unwrap(),
                "n3_subnorm" => simpson_integration(
                    &[0.0, 1.0, 3.0],
                    &[subnorm_min, subnorm_hi, subnorm_min],
                )
                .unwrap(),
                "n3_tiny" => simpson_integration(
                    &[0.0, 1.0, 2.0],
                    &[tin, 2.0 * tin, -tin],
                )
                .unwrap(),
                "n3_huge" => {
                    simpson_integration(&[0.0, 1.0, 2.0], &[thuge, 1.0, -thuge])
                        .unwrap()
                }
                "n3_neg_zero" => {
                    simpson_integration(&[0.0, 1.0, 2.0], &[-0.0, -0.0, -0.0])
                        .unwrap()
                }
                "n3_h1_zero" => {
                    simpson_integration(&[1.0, 1.0, 3.0], &[1.0, 2.0, 3.0])
                        .unwrap()
                }
                "n4_pinf" => {
                    simpson_integration(&x4, &[1.0, f64::INFINITY, 1.0, 1.0])
                        .unwrap()
                }
                "n4_ninf" => simpson_integration(
                    &x4,
                    &[1.0, f64::NEG_INFINITY, 1.0, 1.0],
                )
                .unwrap(),
                "n4_qnan" => {
                    simpson_integration(&x4, &[1.0, 2.0, qnan_pos, 3.0])
                        .unwrap()
                }
                "n4_nqnan" => {
                    simpson_integration(&x4, &[1.0, 2.0, 3.0, qnan_neg])
                        .unwrap()
                }
                other => panic!("unexpected simp case {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        // 3. interparr, interparr_edge, interparr_dup, linint, linint_edge, strpath
        let xin = [100.0, 200.0, 400.0, 700.0, 1000.0];
        let yin = [1.0, 3.0, -2.0, 5.0, 0.0];
        let xout = [50.0, 100.0, 250.0, 400.0, 850.0, 1000.0, 1500.0];
        let xdup = [10.0, 20.0, 20.0, 30.0];
        let ydup = [1.0, 2.0, 5.0, 8.0];

        let ia_norm = interpolate_array(&xin, &yin, &xout).unwrap();
        let ia_rows: Vec<_> =
            rows.iter().filter(|r| r.section == "interparr").collect();
        assert_eq!(ia_rows.len(), ia_norm.len());
        for (r, &v) in ia_rows.iter().zip(&ia_norm) {
            check_f64_bits(r, &mut consumed, v);
        }
        for r in rows.iter().filter(|r| r.section == "interparr_edge") {
            let v = interpolate_array(&xin, &yin, &[pf(r, 0)]).unwrap()[0];
            let v_direct = linear_interpolate(&xin, &yin, pf(r, 0)).unwrap();
            assert_eq!(v.to_bits(), v_direct.to_bits());
            check_f64_bits(r, &mut consumed, v);
        }
        let ia_dup =
            interpolate_array(&xdup, &ydup, &[15.0, 20.0, 25.0]).unwrap();
        for (r, &v) in rows
            .iter()
            .filter(|r| r.section == "interparr_dup")
            .zip(&ia_dup)
        {
            check_f64_bits(r, &mut consumed, v);
        }

        let li_empty = interp_linear_internal(&xout, &[], &[]).unwrap();
        let li_single =
            interp_linear_internal(&xout, &[500.0], &[42.0]).unwrap();
        let li_norm = interp_linear_internal(&xout, &xin, &yin).unwrap();
        let mut li_norm_idx = 0usize;
        for r in rows.iter().filter(|r| r.section == "linint") {
            let val = match r.case_id.as_str() {
                "empty_in" => li_empty[0],
                "single_in" => li_single[0],
                "norm" => {
                    let v = li_norm[li_norm_idx];
                    li_norm_idx += 1;
                    v
                }
                other => panic!("unexpected linint {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }
        let li_dup = interp_linear_internal(
            &[20.0, qnan_pos, f64::INFINITY, f64::NEG_INFINITY, -0.0],
            &xdup,
            &ydup,
        )
        .unwrap();
        let mut ld_i = 0usize;
        for r in rows.iter().filter(|r| r.section == "linint_edge") {
            let val = match r.case_id.as_str() {
                "edge" => {
                    let v = li_dup[ld_i];
                    ld_i += 1;
                    v
                }
                "subnorm" => interp_linear_internal(
                    &[0.5],
                    &[0.0, 1.0],
                    &[subnorm_min, subnorm_hi],
                )
                .unwrap()[0],
                "huge" => interp_linear_internal(
                    &[0.5],
                    &[0.0, 1.0],
                    &[-thuge, thuge],
                )
                .unwrap()[0],
                other => panic!("unexpected linint_edge {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        for r in rows.iter().filter(|r| r.section == "strpath") {
            match r.case_id.as_str() {
                "remove_dat_basic" => {
                    check_str(r, &mut consumed, remove_dat("Gbp_bright.dat"));
                }
                "remove_dat_multidot" => {
                    check_str(r, &mut consumed, remove_dat("a.b.c"));
                }
                "remove_dat_nodot" => {
                    check_str(r, &mut consumed, remove_dat("Johnson"));
                }
                "basename_dir" => check_str(
                    r,
                    &mut consumed,
                    basename("data/colors_data/filters/Generic/Johnson"),
                ),
                "basename_single" => {
                    check_str(r, &mut consumed, basename("Johnson"));
                }
                "basename_trailing" => {
                    check_str(r, &mut consumed, basename("a/b/"));
                }
                "resolve_rel" => {
                    let rp = resolve_path("./fixtures/mini_filters", None);
                    check_str(r, &mut consumed, rp.to_str().unwrap());
                }
                "resolve_data_len_delta" => {
                    let prefix = "SENTINEL_MESA";
                    let rp = resolve_path(
                        "data/colors_data/filters/Generic/Johnson",
                        Some(Path::new(prefix)),
                    );
                    let rp_str = rp.to_str().unwrap();
                    let delta = (rp_str.len() - prefix.len() - 1) as i64;
                    check_i64(r, &mut consumed, delta);
                }
                "resolve_data_suffix" => {
                    let prefix = "SENTINEL_MESA";
                    let rp = resolve_path(
                        "data/colors_data/filters/Generic/Johnson",
                        Some(Path::new(prefix)),
                    );
                    let rp_str = rp.to_str().unwrap();
                    let suf = &rp_str[prefix.len() + 1..];
                    check_str(r, &mut consumed, suf);
                }
                other => panic!("unexpected strpath {other}"),
            }
        }

        // 4. grid indexing: find_interval, find_bracket, find_cell, find_nearest
        let g1 = [5000.0];
        let g2 = [4000.0, 6000.0];
        let g5 = [3500.0, 4500.0, 6000.0, 8500.0, 12000.0];
        let gd0 = [0.0, 0.0, 0.0];
        let gd999 = [999.0, 999.0, 999.0];
        let gdm999 = [-999.0, -999.0, -999.0];

        let mut n1_qs = [4999.0, 5000.0, 5001.0].into_iter();
        let mut last_n1_q = 0.0_f64;
        for r in rows.iter().filter(|r| r.section == "find_interval") {
            match r.case_id.as_str() {
                "n1" => {
                    if r.out_name == "idx" {
                        last_n1_q = n1_qs.next().unwrap();
                        let (idx, _) = find_interval(&g1, last_n1_q).unwrap();
                        check_i64(r, &mut consumed, idx as i64 + 1);
                    } else {
                        let (_, t) = find_interval(&g1, last_n1_q).unwrap();
                        check_f64_bits(r, &mut consumed, t);
                    }
                }
                "dummy_0" => {
                    let (idx, t) = find_interval(&gd0, pf(r, 0)).unwrap();
                    if r.out_name == "idx" {
                        check_i64(r, &mut consumed, idx as i64 + 1);
                    } else {
                        check_f64_bits(r, &mut consumed, t);
                    }
                }
                "dummy_999" => {
                    let (idx, t) = find_interval(&gd999, pf(r, 0)).unwrap();
                    if r.out_name == "idx" {
                        check_i64(r, &mut consumed, idx as i64 + 1);
                    } else {
                        check_f64_bits(r, &mut consumed, t);
                    }
                }
                "dummy_m999" => {
                    let (idx, _) = find_interval(&gdm999, pf(r, 0)).unwrap();
                    check_i64(r, &mut consumed, idx as i64 + 1);
                }
                "g5" => {
                    let (idx, t) = find_interval(&g5, pf(r, 0)).unwrap();
                    if r.out_name == "idx" {
                        check_i64(r, &mut consumed, idx as i64 + 1);
                    } else {
                        check_f64_bits(r, &mut consumed, t);
                    }
                }
                other => panic!("unexpected find_interval {other}"),
            }
        }
        for r in rows.iter().filter(|r| r.section == "find_bracket") {
            let idx = match r.case_id.as_str() {
                "g5" => find_bracket_index(&g5, pf(r, 0)) as i64 + 1,
                "n1" => find_bracket_index(&g1, pf(r, 0)) as i64 + 1,
                other => panic!("unexpected find_bracket {other}"),
            };
            check_i64(r, &mut consumed, idx);
        }
        for r in rows.iter().filter(|r| r.section == "find_cell") {
            let ((ix, tx), (iy, ty), (iz, tz)) = find_containing_cell(
                pf(r, 0),
                pf(r, 1),
                pf(r, 2),
                &g5,
                &g2,
                &gd999,
            )
            .unwrap();
            match r.out_name.as_str() {
                "ix" => check_i64(r, &mut consumed, ix as i64 + 1),
                "iy" => check_i64(r, &mut consumed, iy as i64 + 1),
                "iz" => check_i64(r, &mut consumed, iz as i64 + 1),
                "tx" => check_f64_bits(r, &mut consumed, tx),
                "ty" => check_f64_bits(r, &mut consumed, ty),
                "tz" => check_f64_bits(r, &mut consumed, tz),
                other => panic!("unexpected find_cell out {other}"),
            }
        }
        for r in rows.iter().filter(|r| r.section == "find_nearest") {
            let (ix, iy, iz) = find_nearest_point(
                pf(r, 0),
                pf(r, 1),
                pf(r, 2),
                &g5,
                &g2,
                &[-1.0, 0.5],
            );
            match r.out_name.as_str() {
                "ix" => check_i64(r, &mut consumed, ix as i64 + 1),
                "iy" => check_i64(r, &mut consumed, iy as i64 + 1),
                "iz" => check_i64(r, &mut consumed, iz as i64 + 1),
                other => panic!("unexpected find_nearest out {other}"),
            }
        }

        // 5. bolphot (compute_interp_radius_lookup + eval_sed_hermite + calculate_bolometric_phot_mut + flux_to_magnitude)
        let eval_bol_edge = |waves: Vec<f64>,
                             flux: Vec<f64>,
                             lt: Vec<f64>,
                             lg: Vec<f64>,
                             lm: Vec<f64>,
                             teff: f64,
                             logg: f64,
                             meta: f64,
                             r_cm: f64,
                             d_cm: f64|
         -> (f64, f64, f64) {
            let cube = SedCube::from_dense(
                vec![4000.0, 6000.0],
                vec![2.0, 4.0],
                vec![-1.0, 0.0],
                waves,
                flux,
            )
            .unwrap();
            let irad =
                compute_interp_radius_lookup(teff, logg, meta, &lt, &lg, &lm)
                    .unwrap();
            let mut sed =
                cube.eval_sed_hermite_generic(teff, logg, meta, r_cm, d_cm);
            let (bmag, bflux) =
                calculate_bolometric_phot_mut(&cube.wavelengths, &mut sed)
                    .unwrap();
            (bmag, bflux, irad)
        };

        let w5 = vec![1000.0, 2000.0, 4000.0, 6000.0, 8000.0];
        let mut bol_map: HashMap<&str, (f64, f64, f64)> = HashMap::new();
        bol_map.insert(
            "small_flux_ident_logg_dummy_meta",
            eval_bol_edge(
                w5.clone(),
                vec![1.0e-18; 40],
                vec![4000.0, 6000.0],
                vec![2.0, 2.0],
                vec![999.0, 999.0],
                5000.0,
                2.0,
                0.5,
                1.0,
                1.0,
            ),
        );
        bol_map.insert(
            "zero_flux",
            eval_bol_edge(
                w5.clone(),
                vec![0.0; 40],
                vec![4000.0, 6000.0],
                vec![2.0, 2.0],
                vec![999.0, 999.0],
                5000.0,
                3.0,
                -0.5,
                1.0,
                1.0,
            ),
        );
        bol_map.insert(
            "r_neg_zero",
            eval_bol_edge(
                w5.clone(),
                vec![1.0e4; 40],
                vec![4000.0, 6000.0],
                vec![2.0, 2.0],
                vec![999.0, 999.0],
                5000.0,
                3.0,
                -0.5,
                -0.0,
                1.0,
            ),
        );
        let mut clean_flux = vec![0.0; 40];
        for cell in 0..8 {
            clean_flux[cell * 5] = 5.0;
            clean_flux[cell * 5 + 1] = -100.0;
            clean_flux[cell * 5 + 2] = 1.0e-3;
            clean_flux[cell * 5 + 3] = 2.0e-3;
            clean_flux[cell * 5 + 4] = -1.0e-2;
        }
        bol_map.insert(
            "clean_vs_last_neg",
            eval_bol_edge(
                vec![0.0, 2000.0, 4000.0, 6000.0, 8000.0],
                clean_flux,
                vec![4000.0, 6000.0],
                vec![2.0, 2.0],
                vec![999.0, 999.0],
                5000.0,
                3.0,
                -0.5,
                1.0,
                1.0,
            ),
        );
        bol_map.insert(
            "empty_lu_tiny_flux",
            eval_bol_edge(
                w5.clone(),
                vec![tin; 40],
                vec![],
                vec![],
                vec![],
                5000.0,
                3.0,
                -0.5,
                1.0,
                1.0,
            ),
        );
        bol_map.insert(
            "huge_span_huge_flux",
            eval_bol_edge(
                w5.clone(),
                vec![1.0e300; 40],
                vec![-thuge, thuge],
                vec![-999.0, -999.0],
                vec![0.0, 0.0],
                0.0,
                0.0,
                0.0,
                1.0e10,
                1.0,
            ),
        );
        bol_map.insert(
            "nan_flux_nan_teff",
            eval_bol_edge(
                w5,
                vec![qnan_pos; 40],
                vec![-thuge, thuge],
                vec![-999.0, -999.0],
                vec![0.0, 0.0],
                qnan_pos,
                0.0,
                0.0,
                1.0,
                1.0,
            ),
        );
        for r in rows.iter().filter(|r| r.section == "bolphot") {
            let (bmag, bflux, irad) = bol_map[r.case_id.as_str()];
            let v = match r.out_name.as_str() {
                "Mag_bol" => {
                    assert_eq!(
                        flux_to_magnitude(bflux).to_bits(),
                        bmag.to_bits()
                    );
                    bmag
                }
                "Flux_bol" => bflux,
                "Interp_rad" => irad,
                other => panic!("unexpected bolphot out {other}"),
            };
            check_f64_bits(r, &mut consumed, v);
        }

        // 6. synth & sedcsv
        let fw = [3500.0, 4000.0, 4500.0, 5000.0, 5500.0];
        let ft = [0.0, 0.5, 1.0, 0.5, 0.0];
        let sw = [3000.0, 4000.0, 4500.0, 5000.0, 6000.0];
        let sf = [1.0e-5, 2.5e-5, 3.0e-5, 2.0e-5, 1.0e-5];
        let vw = [3000.0, 4000.0, 4500.0, 5000.0, 6000.0];
        let vf = [8.0e-9, 6.0e-9, 5.0e-9, 4.0e-9, 3.0e-9];
        let ft_zero = [0.0; 5];
        for r in rows.iter().filter(|r| r.section == "synth") {
            let val = match r.case_id.as_str() {
                "vega_zp_norm" => {
                    compute_vega_zero_point(&vw, &vf, &fw, &ft).unwrap()
                }
                "vega_zp_zero" => {
                    compute_vega_zero_point(&vw, &vf, &fw, &ft_zero).unwrap()
                }
                "ab_zp_norm" => compute_ab_zero_point(&fw, &ft).unwrap(),
                "ab_zp_nonpos_w" => compute_ab_zero_point(
                    &[-100.0, 0.0, 4000.0, 5000.0],
                    &[0.5, 0.5, 1.0, 0.0],
                )
                .unwrap(),
                "ab_zp_subnorm" => compute_ab_zero_point(
                    &[subnorm_min, 4000.0, 5000.0],
                    &[0.5, 1.0, 0.0],
                )
                .unwrap(),
                "ab_zp_zero" => compute_ab_zero_point(&fw, &ft_zero).unwrap(),
                "st_zp_norm" => compute_st_zero_point(&fw, &ft).unwrap(),
                "st_zp_zero" => compute_st_zero_point(&fw, &ft_zero).unwrap(),
                "syn_norm" => {
                    let fg = interpolate_array(&fw, &ft, &sw).unwrap();
                    let conv: Vec<f64> =
                        sf.iter().zip(&fg).map(|(a, b)| a * b).collect();
                    let syn_f =
                        calculate_synthetic_flux(&sw, &conv, &fg).unwrap();
                    assert!(syn_f > 0.0);
                    calculate_synthetic(&sw, &sf, &fw, &ft, 1.0e-5).unwrap()
                }
                "syn_zp_zero" => {
                    calculate_synthetic(&sw, &sf, &fw, &ft, 0.0).unwrap()
                }
                "syn_zp_nan" => {
                    calculate_synthetic(&sw, &sf, &fw, &ft, qnan_pos).unwrap()
                }
                "syn_subnorm" => calculate_synthetic(
                    &sw,
                    &[subnorm_min, subnorm_hi, 1.0e-315, subnorm_min, 0.0],
                    &fw,
                    &ft,
                    1.0e-5,
                )
                .unwrap(),
                "syn_nan_flux" => calculate_synthetic(
                    &sw,
                    &[1.0, qnan_pos, 1.0, 1.0, 1.0],
                    &fw,
                    &ft,
                    1.0e-5,
                )
                .unwrap(),
                "syn_zero_filt" => {
                    calculate_synthetic(&sw, &sf, &fw, &ft_zero, 1.0e-5)
                        .unwrap()
                }
                "syn_inf_flux" => calculate_synthetic(
                    &sw,
                    &[1.0, f64::INFINITY, 1.0, 1.0, 1.0],
                    &fw,
                    &ft,
                    1.0e-5,
                )
                .unwrap(),
                other => panic!("unexpected synth {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        // sedcsv
        let csv_dir = TempDirGuard::new("sedcsv");
        let csv_dir_str = csv_dir.path().to_str().unwrap();
        let w_csv = [3500.0, 4000.0, 4500.0, 5000.0, 5500.0];
        let ft_csv = [0.0, 1.0, 0.5, 0.25, 0.0];
        let mag_a = calculate_synthetic_with_csv(
            &w_csv,
            &[-0.0, 1.0e-100, 1.0e100, subnorm_min, 0.0],
            &fw,
            &ft_csv,
            1.0e-5,
            "EdgeA.dat",
            true,
            false,
            csv_dir_str,
            7,
        )
        .unwrap();
        let mag_b = calculate_synthetic_with_csv(
            &w_csv,
            &[
                f64::INFINITY,
                f64::NEG_INFINITY,
                qnan_pos,
                1.2345675e-5,
                -9.8765435e12,
            ],
            &fw,
            &ft_csv,
            1.0e-5,
            "EdgeB.dat",
            true,
            true,
            csv_dir_str,
            42,
        )
        .unwrap();
        let mag_c = calculate_synthetic_with_csv(
            &w_csv,
            &[-1.0e-100, -1.0e100, qnan_neg, -subnorm_min, tin],
            &fw,
            &ft_csv,
            1.0e-5,
            "EdgeC.dat",
            true,
            false,
            csv_dir_str,
            9,
        )
        .unwrap();
        let csv_a =
            fs::read_to_string(csv_dir.path().join("EdgeA_SED.csv")).unwrap();
        let csv_b =
            fs::read_to_string(csv_dir.path().join("EdgeB_SED_00000042.csv"))
                .unwrap();
        let csv_c =
            fs::read_to_string(csv_dir.path().join("EdgeC_SED.csv")).unwrap();
        let lines_a: Vec<&str> = csv_a.lines().collect();
        let lines_b: Vec<&str> = csv_b.lines().collect();
        let lines_c: Vec<&str> = csv_c.lines().collect();
        for r in rows.iter().filter(|r| r.section == "sedcsv") {
            match r.case_id.as_str() {
                "csv_edgeA_mag" => check_f64_bits(r, &mut consumed, mag_a),
                "csv_edgeB_mag" => check_f64_bits(r, &mut consumed, mag_b),
                "csv_edgeC_mag" => check_f64_bits(r, &mut consumed, mag_c),
                "edgeA" => {
                    let lno: usize = r
                        .out_name
                        .strip_prefix("line_")
                        .unwrap()
                        .parse()
                        .unwrap();
                    check_str(r, &mut consumed, lines_a[lno - 1]);
                }
                "edgeB_m42" => {
                    let lno: usize = r
                        .out_name
                        .strip_prefix("line_")
                        .unwrap()
                        .parse()
                        .unwrap();
                    check_str(r, &mut consumed, lines_b[lno - 1]);
                }
                "edgeC" => {
                    let lno: usize = r
                        .out_name
                        .strip_prefix("line_")
                        .unwrap()
                        .parse()
                        .unwrap();
                    check_str(r, &mut consumed, lines_c[lno - 1]);
                }
                other => panic!("unexpected sedcsv {other}"),
            }
        }

        // 7. herm3 & trilin3 (row-major in Rust vs column-major in Fortran!)
        let x2 = [4000.0, 6000.0];
        let y2 = [2.0, 4.0];
        let z2 = [-1.0, 0.5];
        let gd0 = [0.0, 0.0];
        let gd999 = [999.0, 999.0];
        let gdm999 = [-999.0, -999.0];
        let mut f2_idx = Vec::with_capacity(8);
        for ix in 1..=2 {
            for iy in 1..=2 {
                for iz in 1..=2 {
                    f2_idx.push(f64::from(100 * ix + 10 * iy + iz));
                }
            }
        }
        let x4 = [3500.0, 5000.0, 7500.0, 12000.0];
        let y3h = [1.5, 3.0, 4.5];
        let z2b = [-1.0, 0.5];
        let mut f432 = Vec::with_capacity(24);
        for &xv in &x4 {
            for &yv in &y3h {
                for &zv in &z2b {
                    f432.push(
                        (xv / 5000.0)
                            * (xv / 5000.0)
                            * (1.0 + 0.1 * yv)
                            * (2.0 + zv),
                    );
                }
            }
        }
        let mut f2_sub = vec![subnorm_hi; 8];
        f2_sub[7] = subnorm_min;
        for r in rows.iter().filter(|r| r.section == "herm3") {
            let val = match r.case_id.as_str() {
                "n111" => hermite_tensor_interp3d(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &[5000.0],
                    &[4.0],
                    &[0.0],
                    &[1.2345e6],
                )
                .unwrap(),
                "n222_int" | "n222_pinf" | "n222_qnan" | "n222_neg_zero" => {
                    hermite_tensor_interp3d(
                        pf(r, 0),
                        pf(r, 1),
                        pf(r, 2),
                        &x2,
                        &y2,
                        &z2,
                        &f2_idx,
                    )
                    .unwrap()
                }
                "n222_dummy" => hermite_tensor_interp3d(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &gd0,
                    &gd999,
                    &f2_idx,
                )
                .unwrap(),
                "n432_mid" | "n432_clamp" => hermite_tensor_interp3d(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x4,
                    &y3h,
                    &z2b,
                    &f432,
                )
                .unwrap(),
                "n222_subnorm" => hermite_tensor_interp3d(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &y2,
                    &z2,
                    &f2_sub,
                )
                .unwrap(),
                other => panic!("unexpected herm3 {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        // Exercise Hermite basis functions h00/h10/h01/h11 explicitly
        assert_eq!(h00(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(h10(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(h01(1.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(h11(1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!((h00(0.25) + h01(0.25)).to_bits(), 1.0_f64.to_bits());

        let mut f2_tiny = vec![0.0; 8];
        f2_tiny[0] = 1.0e-35;
        f2_tiny[7] = 1.0e-35;
        let mut f2_neg = vec![2.0; 8];
        f2_neg[0] = -1.0;
        for r in rows.iter().filter(|r| r.section == "trilin3") {
            let val = match r.case_id.as_str() {
                "n432_log" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x4,
                    &y3h,
                    &z2b,
                    &f432,
                )
                .unwrap(),
                "n222_tiny_lin" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &y2,
                    &z2,
                    &f2_tiny,
                )
                .unwrap(),
                "n222_neg_corner" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &y2,
                    &z2,
                    &f2_neg,
                )
                .unwrap(),
                "n222_dummy" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &gd0,
                    &gdm999,
                    &[2.0; 8],
                )
                .unwrap(),
                "n222_inf_nan" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &y2,
                    &z2,
                    &[2.0; 8],
                )
                .unwrap(),
                "n222_subnorm" => trilinear_interp(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    &x2,
                    &y2,
                    &z2,
                    &[subnorm_min; 8],
                )
                .unwrap(),
                other => panic!("unexpected trilin3 {other}"),
            };
            check_f64_bits(r, &mut consumed, val);
        }

        // 8. loaders: readstr, loadfilt, loadvega, loadtbl, loadsed, loadflux
        let fix = oracle_root().join("fixtures");
        let ctx_g432 = ColorsContext::load(
            &ColorsLoadConfig {
                instrument: "./fixtures/filters_multi",
                stellar_atm: "./fixtures/grid_432",
                vega_sed: "./fixtures/vega_flam_mini.csv",
                mag_system: "Vega",
                distance: D_10PC_CM,
                z_over_x_ref: Z_OVER_X_REF_GS98,
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                mesa_dir: crate::NO_MESA_TREE,
            },
            Some(&oracle_root()),
        )
        .unwrap();

        let r_cnt = get_one("readstr", "filters_multi", "-", "-", "count");
        check_i64(&r_cnt, &mut consumed, ctx_g432.filters.len() as i64);
        for (idx, filt) in ctx_g432.filters.iter().enumerate() {
            let r_band = get_one(
                "readstr",
                "filters_multi",
                "-",
                "-",
                &format!("band_{}", idx + 1),
            );
            let stem_file = format!("{}.dat", filt.name);
            check_str(&r_band, &mut consumed, &stem_file);
            let (fw_d, ft_d) =
                load_filter_file(&fix.join("filters_multi").join(&stem_file))
                    .unwrap();
            assert_eq!(fw_d, filt.wavelengths);
            assert_eq!(ft_d, filt.transmission);
            let rl = get_one("loadfilt", &stem_file, "-", "-", "len");
            check_i64(&rl, &mut consumed, fw_d.len() as i64);
            let rw1 = get_one("loadfilt", &stem_file, "-", "-", "w1");
            check_f64_bits(&rw1, &mut consumed, fw_d[0]);
            let rwl = get_one("loadfilt", &stem_file, "-", "-", "wlast");
            check_f64_bits(&rwl, &mut consumed, fw_d[fw_d.len() - 1]);
            let rtm = get_one("loadfilt", &stem_file, "-", "-", "tmid");
            check_f64_bits(&rtm, &mut consumed, ft_d[(ft_d.len() - 1) / 2]);
        }

        let vega1 = load_vega_file(&fix.join("vega_flam_mini.csv")).unwrap();
        let vega2 = load_vega_file(&fix.join("vega_sed_mini.txt")).unwrap();
        check_i64(
            &get_one("loadvega", "vega_flam_mini", "-", "-", "len"),
            &mut consumed,
            vega1.wavelengths.len() as i64,
        );
        check_f64_bits(
            &get_one("loadvega", "vega_flam_mini", "-", "-", "w1"),
            &mut consumed,
            vega1.wavelengths[0],
        );
        check_f64_bits(
            &get_one("loadvega", "vega_flam_mini", "-", "-", "flast"),
            &mut consumed,
            *vega1.fluxes.last().unwrap(),
        );
        check_i64(
            &get_one("loadvega", "vega_sed_mini", "-", "-", "len"),
            &mut consumed,
            vega2.wavelengths.len() as i64,
        );
        check_f64_bits(
            &get_one("loadvega", "vega_sed_mini", "-", "-", "w1"),
            &mut consumed,
            vega2.wavelengths[0],
        );
        check_f64_bits(
            &get_one("loadvega", "vega_sed_mini", "-", "-", "flast"),
            &mut consumed,
            *vega2.fluxes.last().unwrap(),
        );

        // loadtbl checks via ColorsContext::lu_* + lookup file verification
        let ctx_gf = ColorsContext::load(
            &ColorsLoadConfig {
                instrument: "./fixtures/filters_multi",
                stellar_atm: "./fixtures/grid_files_stencil",
                vega_sed: "./fixtures/vega_sed_mini.txt",
                mag_system: "Vega",
                distance: D_10PC_CM,
                z_over_x_ref: Z_OVER_X_REF_GS98,
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                mesa_dir: crate::NO_MESA_TREE,
            },
            Some(&oracle_root()),
        )
        .unwrap();
        let ctx_bb = ColorsContext::load(
            &ColorsLoadConfig {
                instrument: "./fixtures/filters_multi",
                stellar_atm: "./fixtures/bbody_1d",
                vega_sed: "./fixtures/vega_flam_mini.csv",
                mag_system: "Vega",
                distance: D_10PC_CM,
                z_over_x_ref: Z_OVER_X_REF_GS98,
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                mesa_dir: crate::NO_MESA_TREE,
            },
            Some(&oracle_root()),
        )
        .unwrap();
        let ctx_bbf = ColorsContext::load(
            &ColorsLoadConfig {
                instrument: "./fixtures/filters_multi",
                stellar_atm: "./fixtures/bbody_1d_nocube",
                vega_sed: "./fixtures/vega_sed_mini.txt",
                mag_system: "Vega",
                distance: D_10PC_CM,
                z_over_x_ref: Z_OVER_X_REF_GS98,
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                mesa_dir: crate::NO_MESA_TREE,
            },
            Some(&oracle_root()),
        )
        .unwrap();

        let grid432_lu_row1_name =
            fs::read_to_string(fix.join("grid_432/lookup_table.csv"))
                .unwrap()
                .lines()
                .nth(1)
                .unwrap()
                .split(',')
                .next()
                .unwrap()
                .to_string();
        let bb_lu_row1_name =
            fs::read_to_string(fix.join("bbody_1d/lookup_table.csv"))
                .unwrap()
                .lines()
                .nth(1)
                .unwrap()
                .split(',')
                .next()
                .unwrap()
                .to_string();

        check_i64(
            &get_one("loadtbl", "grid_432", "-", "-", "nrows"),
            &mut consumed,
            ctx_g432.lu_teff.len() as i64,
        );
        check_str(
            &get_one("loadtbl", "grid_432", "-", "-", "row1_file"),
            &mut consumed,
            &grid432_lu_row1_name,
        );
        check_f64_bits(
            &get_one("loadtbl", "grid_432", "-", "-", "row1_teff"),
            &mut consumed,
            ctx_g432.lu_teff[0],
        );
        check_f64_bits(
            &get_one("loadtbl", "grid_432", "-", "-", "row_last_meta"),
            &mut consumed,
            *ctx_g432.lu_meta.last().unwrap(),
        );
        check_i64(
            &get_one("loadtbl", "grid_files_aliases", "-", "-", "nrows"),
            &mut consumed,
            ctx_gf.lu_teff.len() as i64,
        );
        check_f64_bits(
            &get_one("loadtbl", "grid_files_aliases", "-", "-", "row1_logg"),
            &mut consumed,
            ctx_gf.lu_logg[0],
        );
        check_f64_bits(
            &get_one("loadtbl", "grid_files_aliases", "-", "-", "row1_meta"),
            &mut consumed,
            ctx_gf.lu_meta[0],
        );
        check_i64(
            &get_one("loadtbl", "bbody_1d_crlf", "-", "-", "nrows"),
            &mut consumed,
            ctx_bb.lu_teff.len() as i64,
        );
        check_str(
            &get_one("loadtbl", "bbody_1d_crlf", "-", "-", "row1_file"),
            &mut consumed,
            &bb_lu_row1_name,
        );
        check_f64_bits(
            &get_one("loadtbl", "bbody_1d_crlf", "-", "-", "row1_teff"),
            &mut consumed,
            ctx_bb.lu_teff[0],
        );
        check_f64_bits(
            &get_one("loadtbl", "bbody_1d_crlf", "-", "-", "row1_logg_def"),
            &mut consumed,
            ctx_bb.lu_logg[0],
        );
        check_f64_bits(
            &get_one("loadtbl", "bbody_1d_crlf", "-", "-", "row1_meta_def"),
            &mut consumed,
            ctx_bb.lu_meta[0],
        );

        let (sw1, sf1) =
            load_sed_file(&fix.join("grid_files_stencil/m_t0_g0_m0.txt"))
                .unwrap();
        check_i64(
            &get_one("loadsed", "m000_7pt", "-", "-", "len"),
            &mut consumed,
            sw1.len() as i64,
        );
        check_f64_bits(
            &get_one("loadsed", "m000_7pt", "-", "-", "f1"),
            &mut consumed,
            sf1[0],
        );
        check_f64_bits(
            &get_one("loadsed", "m000_7pt", "-", "-", "flast"),
            &mut consumed,
            *sf1.last().unwrap(),
        );

        let (sw2, sf2) =
            load_sed_file(&fix.join("grid_files_stencil/m_t3_g2_m1.txt"))
                .unwrap();
        check_i64(
            &get_one("loadsed", "m321_8pt_2hdr", "-", "-", "len"),
            &mut consumed,
            sw2.len() as i64,
        );
        check_f64_bits(
            &get_one("loadsed", "m321_8pt_2hdr", "-", "-", "f5"),
            &mut consumed,
            sf2[4],
        );

        let fc_g432 =
            SedCube::from_mesa_flux_cube(&fix.join("grid_432/flux_cube.bin"))
                .unwrap();
        check_i64(
            &get_one("loadflux", "grid_432", "-", "-", "nt"),
            &mut consumed,
            fc_g432.teff_grid.len() as i64,
        );
        check_i64(
            &get_one("loadflux", "grid_432", "-", "-", "ng"),
            &mut consumed,
            fc_g432.logg_grid.len() as i64,
        );
        check_i64(
            &get_one("loadflux", "grid_432", "-", "-", "nm"),
            &mut consumed,
            fc_g432.meta_grid.len() as i64,
        );
        check_i64(
            &get_one("loadflux", "grid_432", "-", "-", "nlam"),
            &mut consumed,
            fc_g432.wavelengths.len() as i64,
        );
        check_f64_bits(
            &get_one("loadflux", "grid_432", "-", "-", "f_1111"),
            &mut consumed,
            fc_g432.sed_at(0, 0, 0)[0],
        );
        check_f64_bits(
            &get_one("loadflux", "grid_432", "-", "-", "f_4328"),
            &mut consumed,
            fc_g432.sed_at(3, 2, 1)[7],
        );
        check_f64_bits(
            &get_one("loadflux", "grid_432", "-", "-", "f_2314"),
            &mut consumed,
            fc_g432.sed_at(1, 2, 0)[3],
        );

        let fc_bb =
            SedCube::from_mesa_flux_cube(&fix.join("bbody_1d/flux_cube.bin"))
                .unwrap();
        check_i64(
            &get_one("loadflux", "bbody_1d", "-", "-", "nt"),
            &mut consumed,
            fc_bb.teff_grid.len() as i64,
        );
        check_i64(
            &get_one("loadflux", "bbody_1d", "-", "-", "ng"),
            &mut consumed,
            fc_bb.logg_grid.len() as i64,
        );
        check_f64_bits(
            &get_one("loadflux", "bbody_1d", "-", "-", "g1"),
            &mut consumed,
            fc_bb.logg_grid[0],
        );
        check_f64_bits(
            &get_one("loadflux", "bbody_1d", "-", "-", "f_4118"),
            &mut consumed,
            fc_bb.sed_at(3, 0, 0)[7],
        );

        // 9. kurucz_sed & kurucz_hist_Johnson / kurucz_hist_GAIA (built-in, MESA_DIR unset!)
        let kcube = SedCube::from_builtin().unwrap();
        let mut herm_buf = [0.0_f64; 1199];
        for r in rows.iter().filter(|r| r.section == "kurucz_sed") {
            let lam_idx: usize =
                r.out_name.strip_prefix("lam_").unwrap().parse().unwrap();
            let sed = match r.method.as_str() {
                "Hermite" => {
                    kcube.eval_sed_hermite_into(
                        pf(r, 0),
                        pf(r, 1),
                        pf(r, 2),
                        pf(r, 3),
                        pf(r, 4),
                        &mut herm_buf,
                    );
                    let generic = kcube
                        .eval_sed(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                            SedInterpMethod::Hermite,
                        )
                        .unwrap();
                    assert_eq!(
                        herm_buf[lam_idx - 1].to_bits(),
                        generic[lam_idx - 1].to_bits()
                    );
                    generic
                }
                "Linear" => kcube
                    .eval_sed_trilinear(
                        pf(r, 0),
                        pf(r, 1),
                        pf(r, 2),
                        pf(r, 3),
                        pf(r, 4),
                    )
                    .unwrap(),
                "Knn" => kcube.eval_sed_knn(
                    pf(r, 0),
                    pf(r, 1),
                    pf(r, 2),
                    pf(r, 3),
                    pf(r, 4),
                ),
                other => panic!("unexpected kurucz_sed method {other}"),
            };
            check_f64_bits(r, &mut consumed, sed[lam_idx - 1]);
        }

        for &(inst_name, inst_path) in &[
            ("Johnson", "data/colors_data/filters/Generic/Johnson"),
            ("GAIA", "data/colors_data/filters/GAIA/GAIA"),
        ] {
            for &msys in &["Vega", "AB", "ST"] {
                let ctx = ColorsContext::load(
                    &ColorsLoadConfig {
                        instrument: inst_path,
                        stellar_atm:
                            "data/colors_data/stellar_models/Kurucz2003all",
                        vega_sed:
                            "data/colors_data/stellar_models/vega_flam.csv",
                        mag_system: msys,
                        distance: D_10PC_CM,
                        z_over_x_ref: Z_OVER_X_REF_GS98,
                        make_csv: false,
                        sed_per_model: false,
                        colors_results_directory: "SED",
                        mesa_dir: crate::NO_MESA_TREE,
                    },
                    None,
                )
                .unwrap();
                let r_nc =
                    get_one("kurucz_hist", inst_name, "Hermite", msys, "ncols");
                let ncols = how_many_colors_history_columns(
                    true,
                    inst_path,
                    crate::NO_MESA_TREE,
                    None,
                )
                .unwrap();
                check_i64(&r_nc, &mut consumed, ncols as i64);

                let sec_name = format!("kurucz_hist_{inst_name}");
                let col_names = ctx.column_names();
                let mut cache: HashMap<String, Vec<f64>> = HashMap::new();
                for r in rows
                    .iter()
                    .filter(|r| r.section == sec_name && r.mag_system == msys)
                {
                    let vals =
                        cache.entry(r.case_id.clone()).or_insert_with(|| {
                            let res = ctx
                                .data_for_colors_history_columns(
                                    pf(r, 0),
                                    pf(r, 1),
                                    pf(r, 2),
                                    pf(r, 3),
                                    1,
                                    false,
                                )
                                .unwrap();
                            let mut v =
                                vec![res.mag_bol, res.flux_bol, res.interp_rad];
                            v.extend_from_slice(&res.filter_mags);
                            v
                        });
                    let pos = col_names
                        .iter()
                        .position(|n| n == &r.out_name)
                        .unwrap();
                    check_f64_bits(r, &mut consumed, vals[pos]);
                }

                if inst_name == "Johnson" && msys == "Vega" {
                    let eval_row = get_one(
                        "kurucz_hist_Johnson",
                        "solar_ms",
                        "Hermite",
                        "Vega",
                        "Mag_bol",
                    );
                    let direct_ec = kcube
                        .eval_colors(
                            pf(&eval_row, 0),
                            pf(&eval_row, 1),
                            pf(&eval_row, 2),
                            pf(&eval_row, 3),
                            D_10PC_CM,
                            MagSystem::Vega,
                            SedInterpMethod::Hermite,
                        )
                        .unwrap();
                    let direct_ec_gen = kcube
                        .eval_colors_generic(
                            pf(&eval_row, 0),
                            pf(&eval_row, 1),
                            pf(&eval_row, 2),
                            pf(&eval_row, 3),
                            D_10PC_CM,
                            MagSystem::Vega,
                        )
                        .unwrap();
                    assert_eq!(direct_ec[0].to_bits(), eval_row.val_hex);
                    assert_eq!(direct_ec_gen[0].to_bits(), eval_row.val_hex);

                    let r_tz_ierr = get_one(
                        "kurucz_hist_edge",
                        "teff_zero",
                        "Hermite",
                        "Vega",
                        "ierr",
                    );
                    let r_tz_b = get_one(
                        "kurucz_hist_edge",
                        "teff_zero",
                        "Hermite",
                        "Vega",
                        "B",
                    );
                    let out_tz = ctx
                        .data_for_colors_history_columns(
                            0.0,
                            4.44,
                            pf(&r_tz_b, 2),
                            pf(&r_tz_b, 3),
                            1,
                            false,
                        )
                        .unwrap();
                    check_i64(&r_tz_ierr, &mut consumed, 0);
                    check_f64_bits(
                        &r_tz_b,
                        &mut consumed,
                        out_tz.filter_mags[0],
                    );

                    let r_tn_ierr = get_one(
                        "kurucz_hist_edge",
                        "teff_neg",
                        "Hermite",
                        "Vega",
                        "ierr",
                    );
                    let r_tn_bol = get_one(
                        "kurucz_hist_edge",
                        "teff_neg",
                        "Hermite",
                        "Vega",
                        "Mag_bol",
                    );
                    let r_tn_b = get_one(
                        "kurucz_hist_edge",
                        "teff_neg",
                        "Hermite",
                        "Vega",
                        "B",
                    );
                    let err_tn = ctx
                        .data_for_colors_history_columns(
                            -100.0,
                            4.44,
                            pf(&r_tn_b, 2),
                            pf(&r_tn_b, 3),
                            1,
                            false,
                        )
                        .unwrap_err();
                    match err_tn {
                        ColorsError::HistoryEvalFailed { output, .. } => {
                            check_i64(&r_tn_ierr, &mut consumed, 1);
                            check_f64_bits(
                                &r_tn_bol,
                                &mut consumed,
                                output.mag_bol,
                            );
                            check_f64_bits(
                                &r_tn_b,
                                &mut consumed,
                                output.filter_mags[0],
                            );
                        }
                        other => panic!("unexpected err: {other:?}"),
                    }
                }
            }
        }

        // 10. fix_sed & fix_hist_* (grid_432 cube, grid_files_stencil lazy SedFileGrid + ctx_gf, bbody_1d cube, bbody_1d_nocube lazy)
        let mut sfg_files =
            SedFileGrid::from_dir(&fix.join("grid_files_stencil")).unwrap();
        let mut sfg_probe =
            SedFileGrid::from_dir(&fix.join("grid_files_stencil")).unwrap();
        sfg_probe.build_unique_grids();
        sfg_probe.build_grid_to_lu_map();
        let cached_7pt = sfg_probe.load_sed_cached(1).unwrap();
        assert_eq!(cached_7pt.len(), 8);
        sfg_probe.load_stencil(0, 1, 0, 1, 0, 1).unwrap();
        let closest_lu = get_closest_stellar_models(
            5000.0,
            3.0,
            -1.0,
            &ctx_gf.lu_teff,
            &ctx_gf.lu_logg,
            &ctx_gf.lu_meta,
        )
        .unwrap();
        assert_eq!(closest_lu.len(), 4);
        let mut sfg_bb =
            SedFileGrid::from_dir(&fix.join("bbody_1d_nocube")).unwrap();
        let ctx_arr = [
            ("grid432_cube", &ctx_g432),
            ("grid432_files", &ctx_gf),
            ("bbody1d_cube", &ctx_bb),
            ("bbody1d_files", &ctx_bbf),
        ];

        for r in rows.iter().filter(|r| r.section == "fix_sed") {
            let (base_tag, is_cachehit) =
                match r.case_id.strip_suffix("_cachehit") {
                    Some(b) => (b, true),
                    None => (r.case_id.as_str(), false),
                };
            let _ = is_cachehit;
            let flux = match (base_tag, r.method.as_str()) {
                ("grid432_cube", _) => ctx_g432
                    .cube
                    .eval_sed(
                        pf(r, 0),
                        pf(r, 1),
                        pf(r, 2),
                        pf(r, 3),
                        pf(r, 4),
                        parse_method(&r.method),
                    )
                    .unwrap(),
                ("bbody1d_cube", "Linear") => {
                    assert!(matches!(
                        ctx_bb.cube.eval_sed(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                            SedInterpMethod::Linear,
                        ),
                        Err(ColorsError::InvalidArrayLength { .. })
                    ));
                    consumed[r.idx] = true;
                    continue;
                }
                ("bbody1d_cube", _) => ctx_bb
                    .cube
                    .eval_sed(
                        pf(r, 0),
                        pf(r, 1),
                        pf(r, 2),
                        pf(r, 3),
                        pf(r, 4),
                        parse_method(&r.method),
                    )
                    .unwrap(),
                ("grid432_files", "Hermite") => {
                    sfg_files
                        .construct_sed_hermite(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        )
                        .unwrap()
                        .1
                }
                ("grid432_files", "Linear") => {
                    sfg_files
                        .construct_sed_linear(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        )
                        .unwrap()
                        .1
                }
                ("grid432_files", "Knn") => {
                    sfg_files
                        .construct_sed_knn(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        )
                        .unwrap()
                        .1
                }
                ("bbody1d_files", "Hermite") => {
                    sfg_bb
                        .construct_sed_hermite(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        )
                        .unwrap()
                        .1
                }
                ("bbody1d_files", "Linear") => {
                    assert!(matches!(
                        sfg_bb.construct_sed_linear(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        ),
                        Err(ColorsError::InvalidArrayLength { .. })
                    ));
                    consumed[r.idx] = true;
                    continue;
                }
                ("bbody1d_files", "Knn") => {
                    sfg_bb
                        .construct_sed_knn(
                            pf(r, 0),
                            pf(r, 1),
                            pf(r, 2),
                            pf(r, 3),
                            pf(r, 4),
                        )
                        .unwrap()
                        .1
                }
                other => panic!("unexpected fix_sed {other:?}"),
            };
            let v = match r.out_name.as_str() {
                "f1" => flux[0],
                "f4" => flux[3],
                "flast" => *flux.last().unwrap(),
                other => panic!("unexpected fix_sed out {other}"),
            };
            check_f64_bits(r, &mut consumed, v);
        }

        for &(tag, ctx) in &ctx_arr {
            let sec_name = format!("fix_hist_{tag}");
            let col_names = ctx.column_names();
            let mut cache: HashMap<String, Vec<f64>> = HashMap::new();
            for r in rows.iter().filter(|r| r.section == sec_name) {
                let vals =
                    cache.entry(r.case_id.clone()).or_insert_with(|| {
                        let res = ctx
                            .data_for_colors_history_columns(
                                pf(r, 0),
                                pf(r, 1),
                                pf(r, 2),
                                pf(r, 3),
                                1,
                                false,
                            )
                            .unwrap();
                        let mut v =
                            vec![res.mag_bol, res.flux_bol, res.interp_rad];
                        v.extend_from_slice(&res.filter_mags);
                        v
                    });
                let pos =
                    col_names.iter().position(|n| n == &r.out_name).unwrap();
                check_f64_bits(r, &mut consumed, vals[pos]);
            }
        }

        // 11. inlist_meta & inlist_eval
        check_i64(
            &get_one("inlist_meta", "default_inlist", "-", "-", "ncols"),
            &mut consumed,
            how_many_colors_history_columns(
                false,
                "data/colors_data/filters/Generic/Johnson",
                crate::NO_MESA_TREE,
                None,
            )
            .unwrap() as i64,
        );
        check_f64_bits(
            &get_one("inlist_meta", "default_inlist", "-", "-", "distance"),
            &mut consumed,
            D_10PC_CM,
        );
        check_f64_bits(
            &get_one("inlist_meta", "default_inlist", "-", "-", "z_over_x_ref"),
            &mut consumed,
            Z_OVER_X_REF_GS98,
        );
        check_str(
            &get_one("inlist_meta", "default_inlist", "-", "-", "mag_system"),
            &mut consumed,
            "Vega",
        );
        check_i64(
            &get_one("inlist_meta", "disabled_inlist", "-", "-", "ncols"),
            &mut consumed,
            how_many_colors_history_columns(
                false,
                "./fixtures/filters_multi",
                crate::NO_MESA_TREE,
                Some(&oracle_root()),
            )
            .unwrap() as i64,
        );

        let r_st_dist =
            get_one("inlist_meta", "recursive_inlist", "-", "ST", "distance");
        let r_st_zx = get_one(
            "inlist_meta",
            "recursive_inlist",
            "-",
            "ST",
            "z_over_x_ref",
        );
        let ctx_st = ColorsContext::load(
            &ColorsLoadConfig {
                instrument: "./fixtures/filters_multi",
                stellar_atm: "./fixtures/grid_432",
                vega_sed: "./fixtures/vega_flam_mini.csv",
                mag_system: "ST",
                distance: f64::from_bits(r_st_dist.val_hex),
                z_over_x_ref: f64::from_bits(r_st_zx.val_hex),
                make_csv: false,
                sed_per_model: false,
                colors_results_directory: "SED",
                mesa_dir: crate::NO_MESA_TREE,
            },
            Some(&oracle_root()),
        )
        .unwrap();
        check_i64(
            &get_one("inlist_meta", "recursive_inlist", "-", "ST", "ncols"),
            &mut consumed,
            how_many_colors_history_columns(
                true,
                "./fixtures/filters_multi",
                crate::NO_MESA_TREE,
                Some(&oracle_root()),
            )
            .unwrap() as i64,
        );
        check_f64_bits(&r_st_dist, &mut consumed, ctx_st.distance);
        check_f64_bits(&r_st_zx, &mut consumed, ctx_st.z_over_x_ref);
        check_str(
            &get_one(
                "inlist_meta",
                "recursive_inlist",
                "-",
                "ST",
                "mag_system",
            ),
            &mut consumed,
            "ST",
        );
        assert_eq!(ctx_st.mag_system, Some(MagSystem::St));

        let st_cols = ctx_st.column_names();
        let st_first =
            rows.iter().find(|r| r.section == "inlist_eval").unwrap();
        let st_out = ctx_st
            .data_for_colors_history_columns(
                pf(st_first, 0),
                pf(st_first, 1),
                pf(st_first, 2),
                pf(st_first, 3),
                99,
                false,
            )
            .unwrap();
        let mut st_vals =
            vec![st_out.mag_bol, st_out.flux_bol, st_out.interp_rad];
        st_vals.extend_from_slice(&st_out.filter_mags);
        for r in rows.iter().filter(|r| r.section == "inlist_eval") {
            let pos = st_cols.iter().position(|n| n == &r.out_name).unwrap();
            check_f64_bits(r, &mut consumed, st_vals[pos]);
        }

        let missed: Vec<_> = consumed
            .iter()
            .enumerate()
            .filter(|&(_, &ok)| !ok)
            .map(|(i, _)| {
                format!("{}: {}/{}", i, rows[i].section, rows[i].case_id)
            })
            .collect();
        assert!(
            missed.is_empty(),
            "unconsumed R2 oracle rows ({}/{}): {:?}",
            missed.len(),
            rows.len(),
            &missed[..missed.len().min(10)]
        );
        R2_MISMATCHES.with(|m| {
            let errs = m.borrow();
            assert!(
                errs.is_empty(),
                "total {} R2 oracle mismatch(es):\n{}",
                errs.len(),
                errs.join("\n")
            );
        });
    });
}
