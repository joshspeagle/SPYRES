// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact 64-bit IEEE-754 oracle regression suite against MESA `26.4.1`
//! `libcolors.a` (`benchmarks/fortran_mesa/colors_oracles/mesa_26_4_1_colors_oracles.tsv`).
//!
//! Runs 100% hermetically without `$MESA_DIR` by loading fixtures committed in
//! `benchmarks/fortran_mesa/colors_oracles/fixtures/` alongside compiled-in
//! `Kurucz2003all`, `Johnson`, and `Gaia` tables, asserting `consumed == total`
//! across all `324` rows with `.to_bits()` equality (including `-0.0` vs `+0.0`
//! and quiet-`NaN` sign/payload bits).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_colors::{
    basename, builtin_sed_cube, calculate_bolometric_phot,
    calculate_bolometric_phot_mut, calculate_synthetic,
    calculate_synthetic_flux, calculate_synthetic_with_csv,
    colors_history_column_names, compute_ab_zero_point,
    compute_interp_radius_lookup, compute_st_zero_point,
    compute_vega_zero_point, dilute_flux, find_bracket_index,
    find_containing_cell, find_interval, find_nearest_point, flux_to_magnitude,
    get_closest_stellar_models, h00, h01, h10, h11, hermite_tensor_interp3d,
    how_many_colors_history_columns, interp_linear_internal, interpolate_array,
    linear_interpolate, load_filter_file, load_sed_file, load_vega_file,
    remove_dat, resolve_path, simpson_integration, trapezoidal_integration,
    trilinear_interp, ColorsContext, ColorsError, ColorsLoadConfig, MagSystem,
    SedCube, SedFileGrid, SedInterpMethod, D_10PC_CM, JOHNSON_FILTERS,
    Z_OVER_X_REF_GS98,
};
use spyres_const::RSUN;
use spyres_math::{with_numerics_mode, NumericsMode};

const QNAN_POS_BITS: u64 = 0x7FF8_0000_0000_0000;
const PINF_BITS: u64 = 0x7FF0_0000_0000_0000;
const NINF_BITS: u64 = 0xFFF0_0000_0000_0000;
const NEG_ZERO_BITS: u64 = 0x8000_0000_0000_0000;

/// High-precision parsec value matching `10 * 3.0856775814913673e18` in
/// `benchmarks/fortran_mesa/colors_oracles/gen_colors_oracles.f90` (line 157).
const D_10PC_ORACLE: f64 = 10.0 * 3.085_677_581_491_367_3e18;

#[derive(Debug, Clone)]
struct OracleRow {
    row_id: usize,
    section: String,
    case_label: String,
    out_name: String,
    raw_bits: u64,
    decimal: String,
}

struct OracleTable {
    rows: Vec<OracleRow>,
    consumed: Vec<bool>,
    failures: Vec<String>,
    index: HashMap<(String, String, String), Vec<usize>>,
}

impl OracleTable {
    fn load() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/fortran_mesa/colors_oracles/mesa_26_4_1_colors_oracles.tsv");
        let text = fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("failed to read oracle TSV {}: {e}", path.display())
        });
        let mut rows = Vec::new();
        let mut saw_header = false;
        for raw in text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if !saw_header {
                assert!(
                    line.starts_with("row_id\t"),
                    "unexpected TSV header: {line}"
                );
                saw_header = true;
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 10, "expected 10 columns in row: {line}");
            rows.push(OracleRow {
                row_id: cols[0].parse().expect("row_id"),
                section: cols[1].to_string(),
                case_label: cols[2].to_string(),
                out_name: cols[7].to_string(),
                raw_bits: parse_hex_u64(cols[8]),
                decimal: cols[9].to_string(),
            });
        }
        assert!(!rows.is_empty(), "oracle TSV contained zero data rows");
        let mut index: HashMap<(String, String, String), Vec<usize>> =
            HashMap::new();
        for (idx, r) in rows.iter().enumerate() {
            index
                .entry((
                    r.section.clone(),
                    r.case_label.clone(),
                    r.out_name.clone(),
                ))
                .or_default()
                .push(idx);
        }
        let n = rows.len();
        Self {
            rows,
            consumed: vec![false; n],
            failures: Vec::new(),
            index,
        }
    }

    fn take_unique(&mut self, sec: &str, label: &str, out: &str) -> OracleRow {
        let key = (sec.to_string(), label.to_string(), out.to_string());
        let indices = self.index.get(&key).unwrap_or_else(|| {
            panic!("missing oracle key ({sec}, {label}, {out})")
        });
        assert_eq!(
            indices.len(),
            1,
            "expected unique key for ({sec}, {label}, {out}), found {}",
            indices.len()
        );
        let idx = indices[0];
        assert!(
            !self.consumed[idx],
            "duplicate consumption of row {} ({sec}/{label}/{out})",
            self.rows[idx].row_id
        );
        self.consumed[idx] = true;
        self.rows[idx].clone()
    }

    fn take_series(
        &mut self,
        sec: &str,
        label: &str,
        out: &str,
    ) -> Vec<OracleRow> {
        let key = (sec.to_string(), label.to_string(), out.to_string());
        let indices = self
            .index
            .get(&key)
            .unwrap_or_else(|| {
                panic!("missing oracle series ({sec}, {label}, {out})")
            })
            .clone();
        let mut out_rows = Vec::with_capacity(indices.len());
        for idx in indices {
            assert!(
                !self.consumed[idx],
                "duplicate consumption of row {} ({sec}/{label}/{out})",
                self.rows[idx].row_id
            );
            self.consumed[idx] = true;
            out_rows.push(self.rows[idx].clone());
        }
        out_rows
    }

    fn assert_f64(&mut self, sec: &str, label: &str, out: &str, actual: f64) {
        let row = self.take_unique(sec, label, out);
        if actual.to_bits() != row.raw_bits {
            self.failures.push(format!(
                "row {} ({sec}::{label}::{out}): got 0x{:016x} ({actual:.16e}), \
                 expected 0x{:016x} ({})",
                row.row_id, actual.to_bits(), row.raw_bits, row.decimal
            ));
        }
    }

    fn assert_i64(&mut self, sec: &str, label: &str, out: &str, actual: i64) {
        let row = self.take_unique(sec, label, out);
        let actual_u64 = actual.cast_unsigned();
        if actual_u64 != row.raw_bits {
            self.failures.push(format!(
                "row {} ({sec}::{label}::{out}): got i64 {actual} (0x{actual_u64:016x}), \
                 expected 0x{:016x} ({})",
                row.row_id, row.raw_bits, row.decimal
            ));
        }
    }

    fn assert_str(&mut self, sec: &str, label: &str, out: &str, actual: &str) {
        let row = self.take_unique(sec, label, out);
        let len_u64 = u64::try_from(actual.len()).expect("len fits u64");
        if len_u64 != row.raw_bits || format!("[{actual}]") != row.decimal {
            self.failures.push(format!(
                "row {} ({sec}::{label}::{out}): got [{actual}] (len={len_u64}), \
                 expected {} (len=0x{:x})",
                row.row_id, row.decimal, row.raw_bits
            ));
        }
    }

    fn assert_all_consumed(&self) {
        let total = self.rows.len();
        let consumed = self.consumed.iter().filter(|&&c| c).count();
        if consumed != total {
            let unconsumed: Vec<String> = self
                .rows
                .iter()
                .zip(self.consumed.iter())
                .filter(|(_, &c)| !c)
                .map(|(r, _)| {
                    format!(
                        "row {} ({}::{}::{})",
                        r.row_id, r.section, r.case_label, r.out_name
                    )
                })
                .collect();
            panic!(
                "unconsumed oracle rows ({consumed}/{total}):\n{}",
                unconsumed.join("\n")
            );
        }
        assert!(
            self.failures.is_empty(),
            "oracle mismatches ({} / {}):\n{}",
            self.failures.len(),
            total,
            self.failures.join("\n")
        );
        assert_eq!(consumed, total);
    }
}

fn parse_hex_u64(raw: &str) -> u64 {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| panic!("expected 0x-prefixed hex, got {raw:?}"));
    u64::from_str_radix(hex, 16)
        .unwrap_or_else(|e| panic!("invalid hex {raw:?}: {e}"))
}

struct ScratchDir(PathBuf);
impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_colors_oracles_324_exact_bit_parity() {
    let mut table = OracleTable::load();
    assert_eq!(table.rows.len(), 324, "expected 324 oracle rows");

    let oracles_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/colors_oracles");
    let fixtures_dir = oracles_dir.join("fixtures");

    let qnan_pos = f64::from_bits(QNAN_POS_BITS);
    let pinf = f64::from_bits(PINF_BITS);
    let ninf = f64::from_bits(NINF_BITS);
    let neg_zero = f64::from_bits(NEG_ZERO_BITS);
    let pos_zero = 0.0_f64;

    with_numerics_mode(NumericsMode::Strict, || {
        // --- 1. Utils: dilute_flux, trapezoidal, simpson, strings, find_* ---
        for (label, f, r, d) in [
            ("subroutine_solar", 1.0e6, RSUN, D_10PC_ORACLE),
            ("r_zero", 1.0e6, 0.0, D_10PC_ORACLE),
            ("neg_d", 1.0e6, RSUN, -D_10PC_ORACLE),
            ("d_zero_flux_one", 1.0, 1.0, 0.0),
            ("d_zero_flux_zero", 0.0, 1.0, 0.0),
            ("neg_zero_flux", neg_zero, 1.0, 2.0),
            ("nan_flux", qnan_pos, 1.0, 2.0),
            ("nan_r", 1.0, qnan_pos, 2.0),
        ] {
            let out = dilute_flux(&[f], r, d);
            table.assert_f64("dilute_flux", label, "flux", out[0]);
        }

        let x5 = [1.0, 2.0, 4.0, 7.0, 11.0];
        let y5 = [2.0, 5.0, 3.0, 8.0, 1.0];
        let x4 = [1.0, 2.5, 5.0, 9.0];
        let y4 = [3.0, 1.5, 4.0, 2.0];
        let x2 = [1.0, 3.0];
        let y2 = [2.0, 6.0];

        table.assert_f64(
            "trap",
            "n5_nonuniform",
            "integral",
            trapezoidal_integration(&x5, &y5).expect("trap n5"),
        );
        table.assert_f64(
            "trap",
            "n2",
            "integral",
            trapezoidal_integration(&x2, &y2).expect("trap n2"),
        );
        table.assert_f64(
            "trap",
            "neg_zero_y",
            "integral",
            trapezoidal_integration(&x2, &[neg_zero, neg_zero])
                .expect("trap -0.0"),
        );
        table.assert_f64(
            "trap",
            "nan_y",
            "integral",
            trapezoidal_integration(&x2, &[1.0, qnan_pos]).expect("trap nan"),
        );

        table.assert_f64(
            "simpson",
            "n5_nonuniform",
            "integral",
            simpson_integration(&x5, &y5).expect("simpson n5"),
        );
        table.assert_f64(
            "simpson",
            "n4_nonuniform",
            "integral",
            simpson_integration(&x4, &y4).expect("simpson n4"),
        );
        table.assert_f64(
            "simpson",
            "n3_nonuniform",
            "integral",
            simpson_integration(&x5[..3], &y5[..3]).expect("simpson n3"),
        );
        table.assert_f64(
            "simpson",
            "n2",
            "integral",
            simpson_integration(&x2, &y2).expect("simpson n2"),
        );
        table.assert_f64(
            "simpson",
            "neg_zero_y",
            "integral",
            simpson_integration(&x4, &[neg_zero; 4]).expect("simpson -0.0"),
        );
        table.assert_f64(
            "simpson",
            "nan_y",
            "integral",
            simpson_integration(&x4, &[1.0, qnan_pos, 2.0, 3.0])
                .expect("simpson nan"),
        );
        table.assert_f64(
            "simpson",
            "dup_x_0_1",
            "integral",
            simpson_integration(&[1.0, 1.0, 2.0, 3.0], &y4)
                .expect("simpson dup x"),
        );

        for (label, input) in [
            ("simple", "V.dat"),
            ("trailing_spaces", "U.dat   "),
            ("leading_spaces", "  B.dat  "),
            ("multi_dot", "B.filter.dat"),
            ("no_dot", "nodot   "),
            ("leading_dot", ".dat"),
            ("all_spaces", "   "),
        ] {
            table.assert_str("remove_dat", label, "str", remove_dat(input));
        }
        for (label, input) in [
            ("nested", "a/b/c.csv"),
            ("file_only", "c.csv"),
            ("trailing_slash", "a/b/"),
            ("spaces", "   "),
        ] {
            table.assert_str("basename", label, "str", basename(input));
        }
        for (label, input, mesa_dir) in [
            ("dot_rel", "./fixtures/mini_vega.txt", None),
            (
                "parent_rel",
                "../colors_oracles/fixtures/mini_vega.txt",
                None,
            ),
            (
                "nonexistent_abs",
                "/nonexistent/colors/file",
                Some(Path::new("/opt/mesa")),
            ),
            (
                "relative",
                "data/colors_data/vega",
                Some(Path::new("/opt/mesa")),
            ),
            ("empty_mesa_dir_rel", "data/colors_data/vega", None),
            ("empty_mesa_dir_abs", "/nonexistent/colors/file", None),
        ] {
            let resolved = resolve_path(input, mesa_dir);
            table.assert_str(
                "resolve_path",
                label,
                "str",
                &resolved.to_string_lossy(),
            );
        }

        // `find_interval` (oracle records 1-based Fortran index -> 0-based + 1)
        let xg = [100.0, 200.0, 400.0, 800.0];
        for (label, q) in [
            ("below_first", 50.0),
            ("eq_first", 100.0),
            ("interior_1", 150.0),
            ("eq_knot_2", 200.0),
            ("eq_last", 800.0),
            ("above_last", 900.0),
            ("nan_query", qnan_pos),
            ("pinf_query", pinf),
            ("ninf_query", ninf),
        ] {
            let (idx, t) = find_interval(&xg, q).unwrap();
            table.assert_i64("find_interval", label, "idx", idx as i64 + 1);
            table.assert_f64("find_interval", label, "t", t);
        }
        let gdup = [0.0, 1.0, 1.0, 2.0];
        let dummy_zero = [0.0, 0.0];
        let dummy_999 = [999.0, 999.0];
        let dummy_neg999 = [-999.0, -999.0];
        let tiny_g = [1.0e-31, 2.0e-31];
        let zero_tiny = [0.0, 1.0e-31];
        let near_neg999 = [-999.0 + 1.0e-13, -999.0 + 2.0e-13];
        let neg_zero_grid = [neg_zero, 1.0];
        let single_g = [5.0];
        for (label, grid, q) in [
            ("dummy_zero", dummy_zero.as_slice(), 5.0),
            ("dummy_999", dummy_999.as_slice(), 5.0),
            ("dummy_neg999", dummy_neg999.as_slice(), 5.0),
            ("tiny_nondummy", tiny_g.as_slice(), 1.5e-31),
            ("zero_tiny_nondummy", zero_tiny.as_slice(), 5.0e-32),
            (
                "near_neg999_nondummy",
                near_neg999.as_slice(),
                -999.0 + 1.5e-13,
            ),
            ("dup_interior", gdup.as_slice(), 1.0),
            ("empty", [].as_slice(), 1.0),
            ("neg_zero_grid_pos0", neg_zero_grid.as_slice(), pos_zero),
            ("single_below", single_g.as_slice(), 3.0),
            ("single_eq", single_g.as_slice(), 5.0),
            ("single_above", single_g.as_slice(), 6.0),
        ] {
            let (idx, t) = find_interval(grid, q).unwrap();
            table.assert_i64("find_interval", label, "idx", idx as i64 + 1);
            table.assert_f64("find_interval", label, "t", t);
        }
        assert!(matches!(
            find_interval(&single_g, qnan_pos),
            Err(ColorsError::InvalidData { .. })
        ));

        for (label, q) in [
            ("below", 50.0),
            ("interior", 250.0),
            ("above", 900.0),
            ("nan_query", qnan_pos),
        ] {
            let idx = find_bracket_index(&xg, q);
            table.assert_i64("find_bracket", label, "idx", idx as i64 + 1);
        }

        let t_g = [5000.0, 6000.0];
        let g_g = [4.0, 4.5];
        let m_g = [-0.5, 0.0, 0.5];
        let (ix, iy, iz) =
            find_nearest_point(5500.0, 4.25, -0.1, &t_g, &g_g, &m_g);
        table.assert_i64("find_nearest", "midpoint_tie", "ix", ix as i64 + 1);
        table.assert_i64("find_nearest", "midpoint_tie", "iy", iy as i64 + 1);
        table.assert_i64("find_nearest", "midpoint_tie", "iz", iz as i64 + 1);

        let nan_g = [qnan_pos, qnan_pos];
        let pnan_g = [qnan_pos, 5000.0, 6000.0];
        let (ix_n, iy_n, iz_n) =
            find_nearest_point(qnan_pos, 5800.0, 5800.0, &t_g, &pnan_g, &nan_g);
        table.assert_i64(
            "find_nearest",
            "nan_cases",
            "ix_nan_q",
            ix_n as i64 + 1,
        );
        table.assert_i64(
            "find_nearest",
            "nan_cases",
            "iy_pnan_g",
            iy_n as i64 + 1,
        );
        table.assert_i64(
            "find_nearest",
            "nan_cases",
            "iz_allnan_g",
            iz_n as i64 + 1,
        );

        let ((cx, ctx_t), _, (cz, ctz_t)) =
            find_containing_cell(5500.0, 4.25, -0.25, &t_g, &g_g, &m_g)
                .unwrap();
        table.assert_i64("containing_cell", "mini", "ix", cx as i64 + 1);
        table.assert_f64("containing_cell", "mini", "tx", ctx_t);
        table.assert_i64("containing_cell", "mini", "iz", cz as i64 + 1);
        table.assert_f64("containing_cell", "mini", "tz", ctz_t);

        // `interp_linear_internal` vs `interpolate_array`
        let tin = [1.0e-31, 2.0e-31];
        let tyo = [10.0, 20.0];
        let txo = [0.5e-31, 1.5e-31, 2.5e-31, qnan_pos];
        let y_int =
            interp_linear_internal(&txo, &tin, &tyo).expect("interp_lin_int");
        let y_arr = interpolate_array(&tin, &tyo, &txo).expect("interp_array");
        for (idx, label) in ["tiny_left", "tiny_mid", "tiny_right", "nan_xout"]
            .into_iter()
            .enumerate()
        {
            table.assert_f64("interp_lin_int", label, "y", y_int[idx]);
            table.assert_f64("interp_array", label, "y", y_arr[idx]);
        }
        let ydup = [10.0, 20.0, 30.0, 40.0];
        table.assert_f64(
            "interp_lin_int",
            "dup_x_at_1",
            "y",
            interp_linear_internal(&[1.0], &gdup, &ydup).expect("dup int")[0],
        );
        table.assert_f64(
            "interp_array",
            "dup_x_at_1",
            "y",
            interpolate_array(&gdup, &ydup, &[1.0]).expect("dup arr")[0],
        );
        let lin_scalar =
            linear_interpolate(&tin, &tyo, 1.5e-31).expect("linear scalar");
        assert_eq!(lin_scalar.to_bits(), y_arr[1].to_bits());
        assert_eq!(
            linear_interpolate(&[1.0], &[42.0], 1.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            linear_interpolate(&[1.0, 2.0], &[42.0], 1.5)
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );
        table.assert_f64(
            "interp_array",
            "zero_one_mid",
            "y",
            interpolate_array(&[0.0, 1.0], &[10.0, 20.0], &[0.5]).unwrap()[0],
        );
        table.assert_f64(
            "interp_array",
            "neg999_one_mid",
            "y",
            interpolate_array(&[-999.0, 1.0], &[10.0, 20.0], &[-500.0])
                .unwrap()[0],
        );
        table.assert_f64(
            "interp_array",
            "nan_y",
            "y",
            interpolate_array(&[100.0, 200.0], &[10.0, qnan_pos], &[150.0])
                .unwrap()[0],
        );
        let neg0_clamp = interpolate_array(
            &[100.0, 200.0],
            &[neg_zero, 1.0],
            &[50.0, 100.0],
        )
        .unwrap();
        table.assert_f64("interp_array", "neg_zero_clamp", "y", neg0_clamp[0]);

        // --- 2. Loaders & file stencil ---
        let inst_index =
            fs::read_to_string(fixtures_dir.join("mini_filters/mini_filters"))
                .expect("read mini_filters index");
        let str_list: Vec<&str> = inst_index
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        table.assert_i64(
            "loaders",
            "read_strings_count",
            "n",
            str_list.len() as i64,
        );
        table.assert_str("loaders", "read_strings_1", "name", str_list[0]);
        table.assert_str("loaders", "read_strings_2", "name", str_list[1]);

        let vega = load_vega_file(&fixtures_dir.join("mini_vega.txt"))
            .expect("load mini_vega");
        table.assert_i64(
            "loaders",
            "vega_len",
            "n",
            vega.wavelengths.len() as i64,
        );
        table.assert_f64("loaders", "vega_w1", "w1", vega.wavelengths[0]);
        table.assert_f64(
            "loaders",
            "vega_f6",
            "f6",
            *vega.fluxes.last().unwrap(),
        );

        let (fw_b, ft_b) =
            load_filter_file(&fixtures_dir.join("mini_filters/B.dat"))
                .expect("load mini_filters/B.dat");
        table.assert_i64("loaders", "filter_B_len", "n", fw_b.len() as i64);
        table.assert_f64("loaders", "filter_B_t3", "t3", ft_b[2]);

        let mini_atm_dir = fixtures_dir.join("mini_atm");
        let mut fgrid =
            SedFileGrid::from_dir(&mini_atm_dir).expect("SedFileGrid");
        fgrid.build_unique_grids();
        fgrid.build_grid_to_lu_map();
        table.assert_i64(
            "loaders",
            "unique_nt",
            "nt",
            fgrid.u_teff().len() as i64,
        );
        table.assert_f64("loaders", "unique_t1", "t1", fgrid.u_teff()[0]);
        table.assert_f64("loaders", "unique_m2", "m2", fgrid.u_meta()[1]);
        let lu_idx_112 = fgrid.grid_to_lu_index(0, 0, 1);
        table.assert_i64(
            "loaders",
            "grid_to_lu_1_1_2",
            "lu",
            lu_idx_112 as i64 + 1,
        );

        let (_sw, sf) = load_sed_file(&mini_atm_dir.join("m01.txt"))
            .expect("load_sed m01.txt");
        table.assert_f64("loaders", "load_sed_m01_f2", "f2", sf[1]);

        fgrid
            .load_stencil(0, 1, 0, 1, 0, 1)
            .expect("load_stencil 2x2x2");
        let stencil_f = fgrid
            .stencil_cube()
            .expect("stencil cube loaded")
            .sed_at(0, 0, 1)[1];
        table.assert_f64("loaders", "stencil_flux_112_2", "f2", stencil_f);
        let cached_f = fgrid.load_sed_cached(lu_idx_112).expect("sed cached");
        table.assert_f64("loaders", "sed_cached_112_2", "f2", cached_f[1]);

        // --- 3. Interpolation: scalar 3D + file stencil + edge synthetic cubes ---
        let xg2 = [1.0, 2.0];
        let yg2 = [10.0, 20.0];
        let zg2 = [-1.0, 1.0];
        let mut f2 = Vec::with_capacity(8);
        for it in 1..=2 {
            for ig in 1..=2 {
                for im in 1..=2 {
                    f2.push(f64::from(it * 100 + ig * 10 + im));
                }
            }
        }
        table.assert_f64(
            "trilinear_3d",
            "interior_pos",
            "f",
            trilinear_interp(1.25, 14.0, 0.5, &xg2, &yg2, &zg2, &f2).unwrap(),
        );
        table.assert_f64(
            "trilinear_3d",
            "clamped",
            "f",
            trilinear_interp(0.5, 25.0, -2.0, &xg2, &yg2, &zg2, &f2).unwrap(),
        );
        table.assert_f64(
            "trilinear_3d",
            "nan_x",
            "f",
            trilinear_interp(qnan_pos, 14.0, 0.5, &xg2, &yg2, &zg2, &f2)
                .unwrap(),
        );
        f2[0] = -5.0;
        table.assert_f64(
            "trilinear_3d",
            "neg_corner_tiny",
            "f",
            trilinear_interp(1.25, 14.0, 0.5, &xg2, &yg2, &zg2, &f2).unwrap(),
        );
        f2[0] = qnan_pos;
        table.assert_f64(
            "trilinear_3d",
            "nan_corner_tiny",
            "f",
            trilinear_interp(1.25, 14.0, 0.5, &xg2, &yg2, &zg2, &f2).unwrap(),
        );
        f2.fill(-2.0);
        table.assert_f64(
            "trilinear_3d",
            "all_neg_fallback",
            "f",
            trilinear_interp(1.25, 14.0, 0.5, &xg2, &yg2, &zg2, &f2).unwrap(),
        );

        let xh = [4000.0, 5000.0, 6500.0, 8000.0];
        let yh = [3.5, 4.0, 4.5, 5.0];
        let zh = [-1.0, -0.5, 0.0, 0.5];
        let mut f3 = Vec::with_capacity(64);
        for it in 1..=4 {
            for ig in 1..=4 {
                for im in 1..=4 {
                    f3.push(
                        1.0e5
                            * (f64::from(it)
                                + 0.3 * f64::from(ig)
                                + 0.1 * f64::from(im * im)),
                    );
                }
            }
        }
        table.assert_f64(
            "hermite_3d",
            "interior",
            "f",
            hermite_tensor_interp3d(5750.0, 4.2, -0.25, &xh, &yh, &zh, &f3)
                .unwrap(),
        );
        table.assert_f64(
            "hermite_3d",
            "boundary_cell",
            "f",
            hermite_tensor_interp3d(4200.0, 3.6, 0.3, &xh, &yh, &zh, &f3)
                .unwrap(),
        );
        table.assert_f64(
            "hermite_3d",
            "clamped",
            "f",
            hermite_tensor_interp3d(3500.0, 5.5, -1.5, &xh, &yh, &zh, &f3)
                .unwrap(),
        );
        table.assert_f64(
            "hermite_3d",
            "nan_x",
            "f",
            hermite_tensor_interp3d(qnan_pos, 4.2, -0.25, &xh, &yh, &zh, &f3)
                .unwrap(),
        );
        // Fortran f3(2, 2, 2) -> 0-based (1, 1, 1) -> (1 * 4 + 1) * 4 + 1 = 21.
        f3[21] = qnan_pos;
        table.assert_f64(
            "hermite_3d",
            "nan_corner",
            "f",
            hermite_tensor_interp3d(5750.0, 4.2, -0.25, &xh, &yh, &zh, &f3)
                .unwrap(),
        );
        assert_eq!(h00(0.5_f64).to_bits(), 0.5_f64.to_bits());
        assert_eq!(h10(0.5_f64).to_bits(), 0.125_f64.to_bits());
        assert_eq!(h01(0.5_f64).to_bits(), 0.5_f64.to_bits());
        assert_eq!(h11(0.5_f64).to_bits(), (-0.125_f64).to_bits());

        let mut fgrid2 =
            SedFileGrid::from_dir(&mini_atm_dir).expect("fresh SedFileGrid");
        for (sec, label, teff, res) in [
            (
                "sed_file_hermite",
                "mid",
                5500.0,
                fgrid2
                    .construct_sed_hermite(
                        5500.0,
                        4.25,
                        -0.25,
                        RSUN,
                        D_10PC_ORACLE,
                    )
                    .unwrap()
                    .1,
            ),
            (
                "sed_file_linear",
                "mid",
                5500.0,
                fgrid2
                    .construct_sed_linear(
                        5500.0,
                        4.25,
                        -0.25,
                        RSUN,
                        D_10PC_ORACLE,
                    )
                    .unwrap()
                    .1,
            ),
            (
                "sed_file_knn",
                "mid",
                5500.0,
                fgrid2
                    .construct_sed_knn(5500.0, 4.25, -0.25, RSUN, D_10PC_ORACLE)
                    .unwrap()
                    .1,
            ),
            (
                "sed_file_knn",
                "exact_hit",
                5000.0,
                fgrid2
                    .construct_sed_knn(5000.0, 4.0, -0.5, RSUN, D_10PC_ORACLE)
                    .unwrap()
                    .1,
            ),
        ] {
            let _ = teff;
            let series = table.take_series(sec, label, "flux");
            assert_eq!(res.len(), series.len());
            for (got, row) in res.iter().zip(series.iter()) {
                if got.to_bits() != row.raw_bits {
                    table.failures.push(format!(
                        "row {} ({sec}::{label}): got 0x{:016x} ({got:.16e}), \
                         expected 0x{:016x}",
                        row.row_id,
                        got.to_bits(),
                        row.raw_bits
                    ));
                }
            }
        }

        // Edge 2x2x2x4 dummy-m cube
        let mut edge_flux = vec![100.0_f64; 32];
        // (1,1,1,2) in 1-based -> (0,0,0)[1]
        edge_flux[1] = -5.0;
        // (1,1,1,3) -> (0,0,0)[2]
        edge_flux[2] = qnan_pos;
        // (2,2,2,4) -> (1,1,1)[3] = 7*4 + 3 = 31
        edge_flux[31] = neg_zero;
        let edge_cube = SedCube::from_dense(
            vec![5000.0, 6000.0],
            vec![4.0, 4.5],
            vec![0.0, 0.0],
            vec![3000.0, 4000.0, 5000.0, 6000.0],
            edge_flux,
        )
        .expect("edge cube");
        let mut edge_h_into = vec![0.0_f64; edge_cube.wavelengths.len()];
        edge_cube.eval_sed_hermite_into(
            5500.0,
            4.25,
            0.0,
            1.0,
            1.0,
            &mut edge_h_into,
        );
        let edge_h_gen =
            edge_cube.eval_sed_hermite_generic(5500.0, 4.25, 0.0, 1.0, 1.0);
        for (a, b) in edge_h_into.iter().zip(edge_h_gen.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (sec, label, sed_out) in [
            (
                "sed_cube_linear",
                "edge_cube",
                edge_cube
                    .eval_sed_trilinear(5500.0, 4.25, 0.0, 1.0, 1.0)
                    .unwrap(),
            ),
            (
                "sed_cube_knn",
                "edge_cube_dummy_m",
                edge_cube.eval_sed_knn(5500.0, 4.25, 0.0, 1.0, 1.0),
            ),
            (
                "sed_cube_hermite",
                "edge_cube_dummy_m",
                edge_cube.eval_sed_hermite_generic(5500.0, 4.25, 0.0, 1.0, 1.0),
            ),
            (
                "sed_cube_knn",
                "nan_teff",
                edge_cube.eval_sed_knn(qnan_pos, 4.25, 0.0, 1.0, 1.0),
            ),
        ] {
            let series = table.take_series(sec, label, "flux");
            assert_eq!(sed_out.len(), series.len());
            for (got, row) in sed_out.iter().zip(series.iter()) {
                if got.to_bits() != row.raw_bits {
                    table.failures.push(format!(
                        "row {} ({sec}::{label}): got 0x{:016x}, expected 0x{:016x}",
                        row.row_id,
                        got.to_bits(),
                        row.raw_bits
                    ));
                }
            }
        }

        // --- 4. Bolometric + interp_radius ---
        let mini_cfg = ColorsLoadConfig {
            instrument: "./fixtures/mini_filters",
            stellar_atm: "./fixtures/mini_atm",
            vega_sed: "./fixtures/mini_vega.txt",
            mag_system: "Vega",
            distance: D_10PC_CM,
            z_over_x_ref: Z_OVER_X_REF_GS98,
            make_csv: false,
            sed_per_model: false,
            colors_results_directory: "./mini_results_missing",
            mesa_dir: crate::NO_MESA_TREE,
        };
        let mini_ctx = ColorsContext::load(&mini_cfg, Some(&oracles_dir))
            .expect("load mini_inlist context");
        let (bw_m, mut bf_m) = fgrid2
            .construct_sed_hermite(5500.0, 4.25, -0.25, RSUN, D_10PC_ORACLE)
            .unwrap();
        let (bm_im, bflux_im) =
            calculate_bolometric_phot(&bw_m, &bf_m).unwrap();
        let (bm_m, bflux_m) =
            calculate_bolometric_phot_mut(&bw_m, &mut bf_m).unwrap();
        assert_eq!(bm_im.to_bits(), bm_m.to_bits());
        assert_eq!(bflux_im.to_bits(), bflux_m.to_bits());
        assert_eq!(flux_to_magnitude(bflux_m).to_bits(), bm_m.to_bits());
        assert_eq!(flux_to_magnitude(0.0_f64).to_bits(), 99.0_f64.to_bits());
        let knn_lu = get_closest_stellar_models(
            5500.0,
            4.25,
            -0.25,
            &mini_ctx.lu_teff,
            &mini_ctx.lu_logg,
            &mini_ctx.lu_meta,
        )
        .unwrap();
        assert_eq!(knn_lu.len(), 4);
        let irad_m = compute_interp_radius_lookup(
            5500.0,
            4.25,
            -0.25,
            &mini_ctx.lu_teff,
            &mini_ctx.lu_logg,
            &mini_ctx.lu_meta,
        )
        .unwrap();
        table.assert_f64("bolometric", "file_mini_mid", "mag_bol", bm_m);
        table.assert_f64("bolometric", "file_mini_mid", "flux_bol", bflux_m);
        table.assert_f64("bolometric", "file_mini_mid", "interp_rad", irad_m);

        let (bw_inc, mut bf_inc) = fgrid2
            .construct_sed_hermite(6000.0, 4.5, 0.0, RSUN, D_10PC_ORACLE)
            .unwrap();
        let (bm_inc, bflux_inc) =
            calculate_bolometric_phot_mut(&bw_inc, &mut bf_inc).unwrap();
        let lu_t7 = [5000.0, 5000.0, 6000.0, 5000.0, 6000.0, 6000.0, 5000.0];
        let lu_g7 = [4.5, 4.0, 4.0, 4.5, 4.5, 4.0, 4.0];
        let lu_m7 = [-0.5, -0.5, 0.0, 0.0, -0.5, -0.5, 0.0];
        let irad_inc = compute_interp_radius_lookup(
            6000.0, 4.5, 0.0, &lu_t7, &lu_g7, &lu_m7,
        )
        .unwrap();
        table.assert_f64(
            "bolometric",
            "mini_incomplete_corner",
            "mag_bol",
            bm_inc,
        );
        table.assert_f64(
            "bolometric",
            "mini_incomplete_corner",
            "flux_bol",
            bflux_inc,
        );
        table.assert_f64(
            "bolometric",
            "mini_incomplete_corner",
            "interp_rad",
            irad_inc,
        );
        // Verify `SedCube::eval_colors` honors `with_lookup_table` on incomplete grids.
        let mut inc_seds = Vec::with_capacity(8 * bw_inc.len());
        for &tv in &[5000.0, 6000.0] {
            for &gv in &[4.0, 4.5] {
                for &mv in &[-0.5, 0.0] {
                    let (_, flx) = fgrid2
                        .construct_sed_hermite(tv, gv, mv, 1.0, 1.0)
                        .unwrap();
                    inc_seds.extend_from_slice(&flx);
                }
            }
        }
        let inc_cube = SedCube::from_dense(
            vec![5000.0, 6000.0],
            vec![4.0, 4.5],
            vec![-0.5, 0.0],
            bw_inc.clone(),
            inc_seds,
        )
        .unwrap()
        .with_lookup_table(lu_t7.to_vec(), lu_g7.to_vec(), lu_m7.to_vec())
        .unwrap();
        let inc_eval = inc_cube
            .eval_colors(
                6000.0,
                4.5,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                MagSystem::Vega,
                SedInterpMethod::Hermite,
            )
            .unwrap();
        assert_eq!(inc_eval[0].to_bits(), bm_inc.to_bits());
        assert_eq!(inc_eval[1].to_bits(), bflux_inc.to_bits());
        assert_eq!(inc_eval[2].to_bits(), irad_inc.to_bits());

        let bol_cube = SedCube::from_dense(
            vec![5000.0, 6000.0],
            vec![4.0, 4.5],
            vec![-0.5, 0.0],
            vec![3000.0, 5000.0, 7000.0],
            vec![1.0e5; 24],
        )
        .unwrap();
        let mut r0_sed = bol_cube.eval_sed_hermite_generic(
            5500.0,
            4.25,
            -0.25,
            0.0,
            D_10PC_ORACLE,
        );
        let (bm_r0, bf_r0) =
            calculate_bolometric_phot_mut(&bol_cube.wavelengths, &mut r0_sed)
                .unwrap();
        table.assert_f64("bolometric", "r_zero_huge_mag", "mag_bol", bm_r0);
        table.assert_f64("bolometric", "r_zero_huge_mag", "flux_bol", bf_r0);

        table.assert_f64(
            "interp_radius",
            "empty_lu",
            "rad",
            compute_interp_radius_lookup(5500.0, 4.25, -0.25, &[], &[], &[])
                .unwrap(),
        );
        table.assert_f64(
            "interp_radius",
            "tiny_teff_dummy_gm",
            "rad",
            compute_interp_radius_lookup(
                1.5e-31,
                4.0,
                0.0,
                &[1.0e-31, 2.0e-31],
                &[999.0, 999.0],
                &[-999.0, -999.0],
            )
            .unwrap(),
        );
        table.assert_f64(
            "interp_radius",
            "near_999_nondummy",
            "rad",
            compute_interp_radius_lookup(
                5500.0,
                999.0,
                -999.0,
                &[5000.0, 6000.0],
                &[999.0, 999.0 + 1.0e-13],
                &[-999.0, -999.0 + 1.0e-13],
            )
            .unwrap(),
        );
        table.assert_f64(
            "interp_radius",
            "single_point",
            "rad",
            compute_interp_radius_lookup(
                5500.0,
                4.5,
                0.0,
                &[5000.0],
                &[4.0],
                &[0.0],
            )
            .unwrap(),
        );
        table.assert_f64(
            "interp_radius",
            "nan_teff",
            "rad",
            compute_interp_radius_lookup(
                qnan_pos,
                4.25,
                -0.25,
                &[5000.0, 6000.0],
                &[4.0, 4.5],
                &[-0.5, 0.0],
            )
            .unwrap(),
        );
        let mut nan_t_sed = bol_cube.eval_sed_hermite_generic(
            qnan_pos,
            4.25,
            -0.25,
            RSUN,
            D_10PC_ORACLE,
        );
        let (bm_nt, bf_nt) = calculate_bolometric_phot_mut(
            &bol_cube.wavelengths,
            &mut nan_t_sed,
        )
        .unwrap();
        table.assert_f64("bolometric", "nan_teff", "mag_bol", bm_nt);
        table.assert_f64("bolometric", "nan_teff", "flux_bol", bf_nt);

        table.assert_f64(
            "interp_radius",
            "partial_nan_lu",
            "rad",
            compute_interp_radius_lookup(
                5500.0,
                4.25,
                -0.25,
                &[qnan_pos, 6000.0],
                &[4.0, 4.5],
                &[-0.5, 0.0],
            )
            .unwrap(),
        );

        let mut neg_flux = vec![-1.0e3_f64; 24];
        for slot in 0..8 {
            neg_flux[slot * 3 + 2] = -10.0;
        }
        neg_flux[0] = 1.0;
        neg_flux[21] = 1.0; // (2,2,2,1) -> (1,1,1)[0] = 7*3 + 0 = 21
        let neg_cube = SedCube::from_dense(
            vec![5000.0, 6000.0],
            vec![4.0, 4.5],
            vec![-0.5, 0.0],
            vec![3000.0, 5000.0, 7000.0],
            neg_flux,
        )
        .unwrap();
        let mut neg_sed = neg_cube.eval_sed_hermite_generic(
            5500.0,
            4.25,
            -0.25,
            RSUN,
            D_10PC_ORACLE,
        );
        let (bm_neg, bf_neg) =
            calculate_bolometric_phot_mut(&neg_cube.wavelengths, &mut neg_sed)
                .unwrap();
        table.assert_f64("bolometric", "neg_flux_cube", "mag_bol", bm_neg);
        table.assert_f64("bolometric", "neg_flux_cube", "flux_bol", bf_neg);

        // --- 5. Zero points & synthetic photometry ---
        table.assert_f64(
            "zero_point",
            "st_mini_B",
            "zp",
            compute_st_zero_point(&fw_b, &ft_b).unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "ab_mini_B",
            "zp",
            compute_ab_zero_point(&fw_b, &ft_b).unwrap(),
        );
        let zp_vega_b = compute_vega_zero_point(
            &vega.wavelengths,
            &vega.fluxes,
            &fw_b,
            &ft_b,
        )
        .unwrap();
        table.assert_f64("zero_point", "vega_mini_B", "zp", zp_vega_b);

        let fw3 = [4000.0, 4500.0, 5000.0];
        let ft3_zero = [0.0, 0.0, 0.0];
        table.assert_f64(
            "zero_point",
            "st_zero_filter",
            "zp",
            compute_st_zero_point(&fw3, &ft3_zero).unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "ab_zero_filter",
            "zp",
            compute_ab_zero_point(&fw3, &ft3_zero).unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "vega_zero_filter",
            "zp",
            compute_vega_zero_point(
                &vega.wavelengths,
                &vega.fluxes,
                &fw3,
                &ft3_zero,
            )
            .unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "st_nan_trans",
            "zp",
            compute_st_zero_point(&fw3, &[0.5, qnan_pos, 0.5]).unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "ab_neg_wave",
            "zp",
            compute_ab_zero_point(&[-10.0, 4500.0, 5000.0], &[0.5, 1.0, 0.5])
                .unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "ab_nan_wave",
            "zp",
            compute_ab_zero_point(
                &[qnan_pos, 4500.0, 5000.0],
                &[0.5, 1.0, 0.5],
            )
            .unwrap(),
        );
        table.assert_f64(
            "zero_point",
            "vega_nan_flux",
            "zp",
            compute_vega_zero_point(
                &[3000.0, 4500.0, 6000.0],
                &[1.0, qnan_pos, 1.0],
                &fw3,
                &[0.5, 1.0, 0.5],
            )
            .unwrap(),
        );

        let w4 = [3500.0, 4200.0, 4800.0, 5500.0];
        let f4 = [1.0e-10, 2.0e-10, 1.5e-10, 1.0e-10];
        let f_on_w4 = interpolate_array(&fw_b, &ft_b, &w4).unwrap();
        let conv_w4: Vec<f64> = f4
            .iter()
            .zip(f_on_w4.iter())
            .map(|(&a, &b)| a * b)
            .collect();
        let pos_flux =
            calculate_synthetic_flux(&w4, &conv_w4, &f_on_w4).unwrap();
        assert!(pos_flux > 0.0);
        assert_eq!(
            calculate_synthetic_flux(&fw3, &[1.0; 3], &ft3_zero)
                .unwrap()
                .to_bits(),
            (-1.0_f64).to_bits()
        );
        let pos_mag =
            calculate_synthetic(&w4, &f4, &fw_b, &ft_b, zp_vega_b).unwrap();
        table.assert_f64("synthetic", "pos_mini_B", "mag", pos_mag);
        table.assert_i64("synthetic", "pos_mini_B", "ierr", 0);

        table.assert_f64(
            "synthetic",
            "neg_flux_uncleaned",
            "mag",
            calculate_synthetic(
                &[-100.0, 4200.0, 4800.0, 5500.0],
                &[1.0e-10, -0.5e-10, 2.0e-10, 1.0e-10],
                &fw_b,
                &ft_b,
                zp_vega_b,
            )
            .unwrap(),
        );
        table.assert_f64(
            "synthetic",
            "neg_syn_flux_huge",
            "mag",
            calculate_synthetic(&w4, &f4.map(|v| -v), &fw_b, &ft_b, zp_vega_b)
                .unwrap(),
        );
        table.assert_f64(
            "synthetic",
            "zero_zp_huge",
            "mag",
            calculate_synthetic(&w4, &f4, &fw_b, &ft_b, 0.0).unwrap(),
        );
        table.assert_f64(
            "synthetic",
            "neg_zero_zp_huge",
            "mag",
            calculate_synthetic(&w4, &f4, &fw_b, &ft_b, neg_zero).unwrap(),
        );
        table.assert_f64(
            "synthetic",
            "nan_flux_huge",
            "mag",
            calculate_synthetic(
                &w4,
                &[f4[0], qnan_pos, f4[2], f4[3]],
                &fw_b,
                &ft_b,
                zp_vega_b,
            )
            .unwrap(),
        );
        table.assert_f64(
            "synthetic",
            "nan_zp_huge",
            "mag",
            calculate_synthetic(&w4, &f4, &fw_b, &ft_b, qnan_pos).unwrap(),
        );

        let vega_file_str =
            fixtures_dir.join("mini_vega.txt").display().to_string();
        let csv_err = calculate_synthetic_with_csv(
            &w4,
            &f4,
            &fw_b,
            &ft_b,
            zp_vega_b,
            "B",
            true,
            false,
            &vega_file_str,
            1,
        )
        .expect_err("file as CSV dir must fail");
        match csv_err {
            ColorsError::SyntheticCsvIo { fallback_mag, .. } => {
                table.assert_f64(
                    "synthetic",
                    "csv_err_file_as_dir",
                    "mag",
                    fallback_mag,
                );
                table.assert_i64(
                    "synthetic",
                    "csv_err_file_as_dir",
                    "ierr_nonzero",
                    1,
                );
            }
            other => panic!("unexpected CSV error: {other:?}"),
        }

        // --- 6. History (`how_many_colors_history_columns` + `data_for_colors_history_columns`) ---
        let ncol = how_many_colors_history_columns(
            true,
            "./fixtures/mini_filters",
            crate::NO_MESA_TREE,
            Some(&oracles_dir),
        )
        .unwrap();
        assert_eq!(
            colors_history_column_names(
                true,
                "./fixtures/mini_filters",
                crate::NO_MESA_TREE,
                Some(&oracles_dir),
            )
            .unwrap()
            .len(),
            ncol
        );
        table.assert_i64("history", "mini_ncol", "ncol", ncol as i64);

        let h_ok = mini_ctx
            .data_for_colors_history_columns(
                5500.0, 4.25, -0.25, RSUN, 1, false,
            )
            .expect("mini_eval should succeed");
        table.assert_i64("history", "mini_eval", "ierr", 0);
        table.assert_f64("history", "mini_eval", "Mag_bol", h_ok.mag_bol);
        table.assert_f64("history", "mini_eval", "Flux_bol", h_ok.flux_bol);
        table.assert_f64("history", "mini_eval", "Interp_rad", h_ok.interp_rad);
        for (idx, filt) in mini_ctx.filters.iter().enumerate() {
            table.assert_f64(
                "history",
                "mini_eval",
                &filt.name,
                h_ok.filter_mags[idx],
            );
        }

        let err_neg = mini_ctx
            .data_for_colors_history_columns(
                -100.0, 4.25, -0.25, RSUN, 2, false,
            )
            .expect_err("mini_neg_teff must fail with ierr=1");
        let ColorsError::HistoryEvalFailed {
            output: h_neg,
            is_io: false,
            ..
        } = err_neg
        else {
            panic!("expected non-IO HistoryEvalFailed, got {err_neg:?}");
        };
        table.assert_i64("history", "mini_neg_teff", "ierr", 1);
        table.assert_f64("history", "mini_neg_teff", "Mag_bol", h_neg.mag_bol);
        table.assert_f64(
            "history",
            "mini_neg_teff",
            "Flux_bol",
            h_neg.flux_bol,
        );
        table.assert_f64(
            "history",
            "mini_neg_teff",
            "Interp_rad",
            h_neg.interp_rad,
        );
        for (idx, filt) in mini_ctx.filters.iter().enumerate() {
            table.assert_f64(
                "history",
                "mini_neg_teff",
                &filt.name,
                h_neg.filter_mags[idx],
            );
        }

        let csv_cfg = ColorsLoadConfig {
            make_csv: true,
            colors_results_directory: "./fixtures/mini_vega.txt",
            mesa_dir: crate::NO_MESA_TREE,
            ..mini_cfg
        };
        let csv_ctx =
            ColorsContext::load(&csv_cfg, Some(&oracles_dir)).unwrap();
        let err_csv = csv_ctx
            .data_for_colors_history_columns(5500.0, 4.25, -0.25, RSUN, 3, true)
            .expect_err("mini_csv_err must fail with HistoryEvalFailed");
        let ColorsError::HistoryEvalFailed {
            output: h_csv,
            is_io: true,
            ..
        } = err_csv
        else {
            panic!("expected IO HistoryEvalFailed, got {err_csv:?}");
        };
        table.assert_i64("history", "mini_csv_err", "ierr_nonzero", 1);
        table.assert_f64("history", "mini_csv_err", "Mag_bol", h_csv.mag_bol);
        table.assert_f64("history", "mini_csv_err", "Flux_bol", h_csv.flux_bol);
        table.assert_f64(
            "history",
            "mini_csv_err",
            "Interp_rad",
            h_csv.interp_rad,
        );
        for (idx, filt) in csv_ctx.filters.iter().enumerate() {
            table.assert_f64(
                "history",
                "mini_csv_err",
                &filt.name,
                h_csv.filter_mags[idx],
            );
        }

        let scratch_non_last = ScratchDir(std::env::temp_dir().join(format!(
            "spyres_colors_oracle_nonlast_{}",
            std::process::id()
        )));
        fs::create_dir_all(scratch_non_last.0.join("B_SED.csv")).unwrap();
        let non_last_dir = scratch_non_last.0.to_string_lossy().into_owned();
        let non_last_cfg = ColorsLoadConfig {
            make_csv: true,
            sed_per_model: false,
            colors_results_directory: &non_last_dir,
            mesa_dir: crate::NO_MESA_TREE,
            ..mini_cfg
        };
        let non_last_ctx =
            ColorsContext::load(&non_last_cfg, Some(&oracles_dir)).unwrap();
        let h_non_last = non_last_ctx
            .data_for_colors_history_columns(5500.0, 4.25, -0.25, RSUN, 4, true)
            .expect("non-last CSV filter failure must return Ok");
        table.assert_i64("history", "mini_non_last_csv_err", "ierr", 0);
        table.assert_f64(
            "history",
            "mini_non_last_csv_err",
            "Mag_bol",
            h_non_last.mag_bol,
        );
        table.assert_f64(
            "history",
            "mini_non_last_csv_err",
            "Flux_bol",
            h_non_last.flux_bol,
        );
        table.assert_f64(
            "history",
            "mini_non_last_csv_err",
            "Interp_rad",
            h_non_last.interp_rad,
        );
        for (idx, filt) in non_last_ctx.filters.iter().enumerate() {
            table.assert_f64(
                "history",
                "mini_non_last_csv_err",
                &filt.name,
                h_non_last.filter_mags[idx],
            );
        }

        let scratch_last =
            ScratchDir(std::env::temp_dir().join(format!(
                "spyres_colors_oracle_last_{}",
                std::process::id()
            )));
        fs::create_dir_all(scratch_last.0.join("U_SED.csv")).unwrap();
        let last_dir = scratch_last.0.to_string_lossy().into_owned();
        let last_cfg = ColorsLoadConfig {
            make_csv: true,
            sed_per_model: false,
            colors_results_directory: &last_dir,
            mesa_dir: crate::NO_MESA_TREE,
            ..mini_cfg
        };
        let last_ctx =
            ColorsContext::load(&last_cfg, Some(&oracles_dir)).unwrap();
        let err_last = last_ctx
            .data_for_colors_history_columns(5500.0, 4.25, -0.25, RSUN, 5, true)
            .expect_err("last CSV filter failure must fail with IO error");
        let ColorsError::HistoryEvalFailed {
            output: h_last,
            is_io: true,
            ..
        } = err_last
        else {
            panic!(
                "expected IO HistoryEvalFailed on last filter, got {err_last:?}"
            );
        };
        table.assert_i64("history", "mini_last_csv_err", "ierr_nonzero", 1);
        table.assert_f64(
            "history",
            "mini_last_csv_err",
            "Mag_bol",
            h_last.mag_bol,
        );
        table.assert_f64(
            "history",
            "mini_last_csv_err",
            "Flux_bol",
            h_last.flux_bol,
        );
        table.assert_f64(
            "history",
            "mini_last_csv_err",
            "Interp_rad",
            h_last.interp_rad,
        );
        for (idx, filt) in last_ctx.filters.iter().enumerate() {
            table.assert_f64(
                "history",
                "mini_last_csv_err",
                &filt.name,
                h_last.filter_mags[idx],
            );
        }

        // --- 7. Hermetic built-in MESA Johnson/Gaia/Kurucz2003all checks ---
        let cube = builtin_sed_cube();
        table.assert_i64(
            "kurucz_cube",
            "dims",
            "nt",
            cube.teff_grid.len() as i64,
        );
        table.assert_i64(
            "kurucz_cube",
            "dims",
            "nlam",
            cube.wavelengths.len() as i64,
        );

        let kl = cube
            .eval_sed(
                5778.0,
                4.44,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                SedInterpMethod::Linear,
            )
            .unwrap();
        table.assert_f64("kurucz_linear", "solar", "f_first", kl[0]);
        table.assert_f64("kurucz_linear", "solar", "f_400", kl[399]);
        table.assert_f64("kurucz_linear", "solar", "f_last", kl[1198]);

        let kk = cube
            .eval_sed(
                5778.0,
                4.44,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                SedInterpMethod::Knn,
            )
            .unwrap();
        table.assert_f64("kurucz_knn", "solar", "f_first", kk[0]);
        table.assert_f64("kurucz_knn", "solar", "f_400", kk[399]);
        table.assert_f64("kurucz_knn", "solar", "f_last", kk[1198]);

        let kh = cube
            .eval_sed(
                5778.0,
                4.44,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                SedInterpMethod::Hermite,
            )
            .unwrap();
        let eval_c = cube
            .eval_colors(
                5778.0,
                4.44,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                MagSystem::Vega,
                SedInterpMethod::Hermite,
            )
            .unwrap();
        table.assert_f64("kurucz_bol", "solar", "mag_bol", eval_c[0]);
        table.assert_f64("kurucz_bol", "solar", "flux_bol", eval_c[1]);
        table.assert_f64("kurucz_bol", "solar", "interp_rad", eval_c[2]);

        let eval_inc = cube
            .eval_colors(
                20000.0,
                2.0,
                0.0,
                RSUN,
                D_10PC_ORACLE,
                MagSystem::Vega,
                SedInterpMethod::Hermite,
            )
            .unwrap();
        table.assert_f64(
            "kurucz_incomplete",
            "gap_20k_logg2",
            "mag_bol",
            eval_inc[0],
        );
        table.assert_f64(
            "kurucz_incomplete",
            "gap_20k_logg2",
            "flux_bol",
            eval_inc[1],
        );
        table.assert_f64(
            "kurucz_incomplete",
            "gap_20k_logg2",
            "interp_rad",
            eval_inc[2],
        );

        for (idx, filt) in JOHNSON_FILTERS.iter().enumerate() {
            let label = format!("johnson_{}", filt.name);
            let ab_zp =
                compute_ab_zero_point(filt.wavelengths, filt.transmission)
                    .unwrap();
            let st_zp =
                compute_st_zero_point(filt.wavelengths, filt.transmission)
                    .unwrap();
            table.assert_f64(
                "mesa_zp",
                &label,
                "vega_zp",
                filt.vega_zero_point,
            );
            table.assert_f64("mesa_zp", &label, "ab_zp", ab_zp);
            table.assert_f64("mesa_zp", &label, "st_zp", st_zp);

            for (sys, zp) in [
                ("solar_Vega", filt.vega_zero_point),
                ("solar_AB", ab_zp),
                ("solar_ST", st_zp),
            ] {
                let mag = calculate_synthetic(
                    &cube.wavelengths,
                    &kh,
                    filt.wavelengths,
                    filt.transmission,
                    zp,
                )
                .unwrap();
                table.assert_f64("kurucz_johnson", sys, filt.name, mag);
                if sys == "solar_Vega" {
                    assert_eq!(eval_c[3 + idx].to_bits(), mag.to_bits());
                }
            }
            table.assert_f64(
                "kurucz_incomplete",
                "gap_20k_logg2",
                filt.name,
                eval_inc[3 + idx],
            );
        }

        let gaia_cfg = ColorsLoadConfig {
            instrument: "data/colors_data/filters/GAIA/GAIA",
            stellar_atm: "data/colors_data/stellar_models/Kurucz2003all",
            vega_sed: "data/colors_data/stellar_models/vega_flam.csv",
            mag_system: "Vega",
            distance: D_10PC_CM,
            z_over_x_ref: Z_OVER_X_REF_GS98,
            make_csv: false,
            sed_per_model: false,
            colors_results_directory: "SED",
            mesa_dir: crate::NO_MESA_TREE,
        };
        let gaia_ctx = ColorsContext::load(&gaia_cfg, None).unwrap();
        for filt in &gaia_ctx.filters {
            let label = format!("gaia_{}", filt.name);
            let ab_zp =
                compute_ab_zero_point(&filt.wavelengths, &filt.transmission)
                    .unwrap();
            let st_zp =
                compute_st_zero_point(&filt.wavelengths, &filt.transmission)
                    .unwrap();
            table.assert_f64(
                "mesa_zp",
                &label,
                "vega_zp",
                filt.vega_zero_point,
            );
            table.assert_f64("mesa_zp", &label, "ab_zp", ab_zp);
            table.assert_f64("mesa_zp", &label, "st_zp", st_zp);

            for (sys, zp) in [
                ("solar_Vega", filt.vega_zero_point),
                ("solar_AB", ab_zp),
                ("solar_ST", st_zp),
            ] {
                let mag = calculate_synthetic(
                    &cube.wavelengths,
                    &kh,
                    &filt.wavelengths,
                    &filt.transmission,
                    zp,
                )
                .unwrap();
                table.assert_f64("kurucz_gaia", sys, &filt.name, mag);
            }
        }

        table.assert_all_consumed();
    });
}
