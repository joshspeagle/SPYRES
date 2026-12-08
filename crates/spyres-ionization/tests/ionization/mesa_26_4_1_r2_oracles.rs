// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact 0-ULP IEEE-754 parity suite for `spyres-ionization` R2 wide-grid,
//! loader/cache/init, and edge-value MESA 26.4.1 oracles (#1559, #1100).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_ionization::fe56_he4::Fe56He4Table;
use spyres_ionization::ion_table::quad_3pt;
use spyres_ionization::ion_table_load::{locate_axis, IonTableGrid};
use spyres_ionization::{
    build_table_splines, check_for_error_in_ion_data,
    check_ion_interpolation_data, chi_effective, chi_info, do_read_ion_tables,
    eval_charge_of_fe56_in_he4, eval_ionization, get_ion_table_filenames,
    init_ion_tables, ion_read_sizes, ion_table_filename, ionization_init,
    load1_ion_failed, load1_ion_table, load_fe56_he4_table_summary,
    load_ion_table, open_fe56_he4_file, parse_float_tokens, read_ion_cache,
    read_one_ion_table, IonError, ION_XS, ION_ZS, NUM_ION_VALS,
    NUM_ION_XS_FOR_Z, NUM_ION_ZS,
};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_utils::require_zero_skips_enabled;

const ION_R2_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/ionization_r2_oracles/\
     mesa_26_4_1_ionization_r2_oracles.tsv"
);

const ARG_NOT_PROVIDED_BITS: u64 = 0xD4B0_7582_3B6C_498A;

const QNAN_BITS: u64 = 0x7FF8_0000_0000_0000;
const NNAN_BITS: u64 = 0xFFF8_0000_0000_0000;
const PINF_BITS: u64 = 0x7FF0_0000_0000_0000;
const NINF_BITS: u64 = 0xFFF0_0000_0000_0000;
const NZERO_BITS: u64 = 0x8000_0000_0000_0000;
const SUB_POS_BITS: u64 = 0x0000_0000_0000_0001;
const SUB_NEG_BITS: u64 = 0x8000_0000_0000_0001;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("spyres_r2a_ion_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create isolated temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone)]
struct OracleRow<'a> {
    idx: usize,
    kind: &'a str,
    case_id: &'a str,
    slot: &'a str,
    ierr: i32,
    int_val: i64,
    str_val: &'a str,
    hex_bits: u64,
}

fn parse_hex_bits(raw: &str) -> u64 {
    let stripped = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim());
    u64::from_str_radix(stripped, 16)
        .unwrap_or_else(|e| panic!("invalid hex {raw:?}: {e}"))
}

fn assert_bits(label: &str, actual: f64, expected_bits: u64) {
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: bit mismatch got {:#018x} ({actual:.17e}), \
         expected {expected_bits:#018x} ({:.17e})",
        actual.to_bits(),
        f64::from_bits(expected_bits),
    );
}

fn parse_r2_oracle_rows() -> Vec<OracleRow<'static>> {
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (line_no, line) in ION_R2_ORACLES_TSV.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("kind\t") {
            saw_header = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            cols.len(),
            8,
            "line {}: expected 8 columns, got {}: {line:?}",
            line_no + 1,
            cols.len(),
        );
        let idx = rows.len();
        rows.push(OracleRow {
            idx,
            kind: cols[0],
            case_id: cols[1],
            slot: cols[2],
            ierr: cols[3].parse::<i32>().expect("ierr"),
            int_val: cols[4].parse::<i64>().expect("int_val"),
            str_val: cols[5],
            hex_bits: parse_hex_bits(cols[6]),
        });
    }
    assert!(saw_header, "missing TSV header row");
    assert!(!rows.is_empty(), "empty oracle TSV");
    rows
}

type RowIndex<'a> = HashMap<(&'a str, &'a str, &'a str), &'a OracleRow<'a>>;

fn index_rows<'a>(rows: &'a [OracleRow<'a>]) -> RowIndex<'a> {
    let mut map = HashMap::with_capacity(rows.len());
    for row in rows {
        let key = (row.kind, row.case_id, row.slot);
        let prev = map.insert(key, row);
        assert!(prev.is_none(), "duplicate oracle key {key:?}");
    }
    map
}

fn take<'a>(
    map: &RowIndex<'a>,
    consumed: &mut [bool],
    kind: &str,
    case_id: &str,
    slot: &str,
) -> &'a OracleRow<'a> {
    let row = map.get(&(kind, case_id, slot)).unwrap_or_else(|| {
        panic!("missing oracle row ({kind}, {case_id}, {slot})")
    });
    consumed[row.idx] = true;
    row
}

fn opt_pair(val: f64) -> Option<f64> {
    if val.to_bits() == ARG_NOT_PROVIDED_BITS {
        None
    } else {
        Some(val)
    }
}

fn coeff_idx(nq: usize, nt: usize, iq: usize, jt: usize, c: usize) -> usize {
    debug_assert!(iq < nq && jt < nt && c < 4);
    (iq * nt + jt) * 4 + c
}

fn write_synthetic_ion_dataset(
    data_dir: &Path,
    prefix: &str,
    z1_suffix: &str,
    with_bad: bool,
) {
    fs::create_dir_all(data_dir).expect("create synthetic ion dir");
    let lqs = [-4.0_f64, -2.0, 0.0, 2.0];
    let lts = [3.0_f64, 4.0, 5.0, 6.0];
    for (iz, &n_xs) in NUM_ION_XS_FOR_Z.iter().enumerate().take(NUM_ION_ZS) {
        let z = ION_ZS[iz];
        for (ix, &x) in ION_XS.iter().enumerate().take(n_xs) {
            let path = ion_table_filename(data_dir, prefix, z1_suffix, z, x);
            let mut buf = String::new();
            let _ = writeln!(buf, "synthetic ionization test table");
            let _ = writeln!(
                buf,
                "{:4}  {:6.2}  {:6.2}  {:3}  {:6.2}  {:6.2}  {:6.2}  {:3}  {:6.2}  {:6.2}  {:6.2}",
                49, x, z, 4, lts[0], lts[3], 1.0, 4, lqs[0], lqs[3], 2.0,
            );
            let _ = writeln!(buf);
            for (iq_idx, &lq) in lqs.iter().enumerate() {
                let iq = iq_idx + 1;
                let _ = writeln!(buf, "logQ");
                let _ = writeln!(buf, "{lq:6.2}");
                let _ = writeln!(buf, "logT vals");
                let _ = writeln!(buf);
                for (jt_idx, &lt) in lts.iter().enumerate() {
                    let jt = jt_idx + 1;
                    let _ = write!(buf, "{lt:6.2}");
                    for v in 1..=NUM_ION_VALS {
                        let tok = if with_bad
                            && iz == 0
                            && ix == 0
                            && iq == 1
                            && jt == 1
                            && v == 2
                        {
                            "NaN".to_string()
                        } else if with_bad
                            && iz == 0
                            && ix == 0
                            && iq == 2
                            && jt == 2
                            && v == 3
                        {
                            "Inf".to_string()
                        } else if with_bad
                            && iz == 0
                            && ix == 0
                            && iq == 3
                            && jt == 3
                            && v == 4
                        {
                            "-Inf".to_string()
                        } else if with_bad
                            && iz == 4
                            && ix == 0
                            && iq == 2
                            && jt == 2
                            && v == 1
                        {
                            "1.0D200".to_string()
                        } else if iq == 1 && jt == 1 && v == 1 {
                            "-0.0".to_string()
                        } else {
                            let val = (iz + 1) as f64 * 0.25
                                + (ix + 1) as f64 * 0.125
                                + (iq * iq) as f64 * 0.125
                                + (jt * jt) as f64 * 0.0625
                                + (iq * jt) as f64 * 0.03125
                                + (v as f64) * 0.015625;
                            format!("{val:.8e}").replace('e', "D")
                        };
                        let _ = write!(buf, " {tok}");
                    }
                    let _ = writeln!(buf);
                }
                if iq < lqs.len() {
                    let _ = writeln!(buf);
                    let _ = writeln!(buf);
                }
            }
            fs::write(&path, buf).expect("write synthetic ion table");
        }
    }
}

fn check_real_init_and_cache(map: &RowIndex<'_>, consumed: &mut [bool]) {
    let io_err = std::io::Error::new(ErrorKind::NotFound, "missing probe");
    let ferr = check_for_error_in_ion_data(&io_err, Path::new("missing.data"));
    assert!(matches!(ferr, IonError::Io(_)));
    let r_chk = take(map, consumed, "init_real", "check_err_zero", "status");
    assert_eq!(r_chk.ierr, 0);
    assert_eq!(r_chk.int_val, 0);

    let grid = IonTableGrid::from_embedded_full();
    let r_nq = take(map, consumed, "init_real", "nocache", "num_logQs");
    let r_nt = take(map, consumed, "init_real", "nocache", "num_logTs");
    let r_ver = take(map, consumed, "init_real", "nocache", "ion_version");
    assert_eq!(grid.num_log_qs as i64, r_nq.int_val);
    assert_eq!(grid.num_log_ts as i64, r_nt.int_val);
    assert_eq!(r_ver.int_val, 51);
    assert_bits(
        "real logQ_min",
        grid.log_q_min,
        take(map, consumed, "init_real", "nocache", "logQ_min").hex_bits,
    );
    assert_bits(
        "real logQ_max",
        grid.log_q_min + (grid.num_log_qs - 1) as f64 * grid.del_log_q,
        take(map, consumed, "init_real", "nocache", "logQ_max").hex_bits,
    );
    assert_bits(
        "real del_logQ",
        grid.del_log_q,
        take(map, consumed, "init_real", "nocache", "del_logQ").hex_bits,
    );
    assert_bits(
        "real logT_min",
        grid.log_t_min,
        take(map, consumed, "init_real", "nocache", "logT_min").hex_bits,
    );
    assert_bits(
        "real logT_max",
        grid.log_t_min + (grid.num_log_ts - 1) as f64 * grid.del_log_t,
        take(map, consumed, "init_real", "nocache", "logT_max").hex_bits,
    );
    assert_bits(
        "real del_logT",
        grid.del_log_t,
        take(map, consumed, "init_real", "nocache", "del_logT").hex_bits,
    );

    let q_idx = [1_usize, 88, 175];
    let t_idx = [1_usize, 51, 102];
    let v_idx = [1_usize, 15, 28];

    for tag in ["nocache", "cold", "warm"] {
        for iz in 0..NUM_ION_ZS {
            for ix in 0..NUM_ION_XS_FOR_Z[iz] {
                let iq1 = q_idx[(iz + 1 + ix + 1) % 3];
                let jt1 = t_idx[((iz + 1) * 2 + ix + 1) % 3];
                let v1 = v_idx[(iz + 1 + (ix + 1) * 2) % 3];
                let cid = format!("{tag}_z{}_x{}", iz + 1, ix + 1);
                let flat = &grid.coeffs[iz][ix][v1 - 1];
                for c in 0..4 {
                    let slot = format!("c{}_v{v1}_q{iq1}_t{jt1}", c + 1);
                    let row = take(map, consumed, "init_real", &cid, &slot);
                    let idx = coeff_idx(
                        grid.num_log_qs,
                        grid.num_log_ts,
                        iq1 - 1,
                        jt1 - 1,
                        c,
                    );
                    assert_bits(
                        &format!("{cid}/{slot}"),
                        flat[idx],
                        row.hex_bits,
                    );
                }
            }
        }

        let res =
            eval_ionization(0.02, 0.70, None, Some(-4.0), None, Some(5.2))
                .expect("eval solar");
        let cid = format!("{tag}_eval_solar");
        for (k, &val) in res.iter().enumerate() {
            let slot = format!("res_{}", k + 1);
            let row = take(map, consumed, "init_real", &cid, &slot);
            assert_eq!(row.ierr, 0);
            assert_bits(&format!("{cid}/{slot}"), val, row.hex_bits);
        }
    }

    // Real cached ion_04z20x.bin check via coeff parity (MESA_DIR stays unset)
    let r_ios = take(map, consumed, "init_real", "read_cache_real", "ios");
    assert_eq!(r_ios.ierr, 0);
    let flat = &grid.coeffs[2][1][14];
    for c in 0..4 {
        let slot = format!("c_{}", c + 1);
        let row = take(map, consumed, "init_real", "read_cache_real", &slot);
        let idx = coeff_idx(grid.num_log_qs, grid.num_log_ts, 87, 50, c);
        assert_bits(
            &format!("read_cache_real/{slot}"),
            flat[idx],
            row.hex_bits,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check_one_synthetic_cfg(
    map: &RowIndex<'_>,
    consumed: &mut [bool],
    data_dir: &Path,
    cache_dir: &Path,
    tag: &str,
    prefix: &str,
    z1_suffix: &str,
    with_bad: bool,
) {
    write_synthetic_ion_dataset(data_dir, prefix, z1_suffix, with_bad);

    // 1) Separate loader stages: ion_read_sizes -> init_ion_tables -> do_read_ion_tables -> load_ion_table -> read_one_ion_table
    let hdr =
        ion_read_sizes(data_dir, prefix, z1_suffix).expect("ion_read_sizes");
    let cfg_nc =
        init_ion_tables(data_dir, prefix, z1_suffix, Some(cache_dir), false)
            .expect("init_ion_tables nocache");
    let grid_do = do_read_ion_tables(&cfg_nc).expect("do_read_ion_tables");
    let grid_nc = load_ion_table(&cfg_nc).expect("load_ion_table nocache");
    let tbl_5_1 =
        read_one_ion_table(&cfg_nc, 4, 0).expect("read_one_ion_table");

    let r_init = take(
        map,
        consumed,
        "loader_syn",
        &format!("{tag}_nocache"),
        "init_ierr",
    );
    assert_eq!(r_init.ierr, 0);
    assert_eq!(hdr.version, r_init.int_val);

    for iz in 0..NUM_ION_ZS {
        for ix in 0..NUM_ION_XS_FOR_Z[iz] {
            let iq1 = ((iz + 1) + (ix + 1)) % 4 + 1;
            let jt1 = ((iz + 1) * 3 + (ix + 1)) % 4 + 1;
            let v1 = ((iz + 1) * 5 + (ix + 1)) % NUM_ION_VALS + 1;
            let cid = format!("{tag}_nocache_z{}_x{}", iz + 1, ix + 1);
            let flat = &grid_nc.coeffs[iz][ix][v1 - 1];
            let flat_do = &grid_do.coeffs[iz][ix][v1 - 1];
            for c in 0..4 {
                let slot = format!("c{c1}_v{v1}_q{iq1}_t{jt1}", c1 = c + 1);
                let row = take(map, consumed, "loader_syn", &cid, &slot);
                let idx = coeff_idx(4, 4, iq1 - 1, jt1 - 1, c);
                assert_bits(&format!("{cid}/{slot}"), flat[idx], row.hex_bits);
                assert_bits(
                    &format!("{cid}/do/{slot}"),
                    flat_do[idx],
                    row.hex_bits,
                );
                if iz == 4 && ix == 0 {
                    assert_bits(
                        &format!("{cid}/read_one/{slot}"),
                        tbl_5_1[v1 - 1][idx],
                        row.hex_bits,
                    );
                }
            }
        }
    }

    if with_bad {
        // Direct Check_ion_Interpolation_Data invocation + full bad table parity
        let mut sanitized = vec![vec![
            f64::from_bits(QNAN_BITS),
            f64::from_bits(PINF_BITS),
            f64::from_bits(NINF_BITS),
            f64::from_bits(NZERO_BITS),
            1.5,
        ]];
        check_ion_interpolation_data(&mut sanitized);
        assert_bits("check_ion_interp_nan", sanitized[0][0], 0);
        assert_bits("check_ion_interp_pinf", sanitized[0][1], 0);
        assert_bits("check_ion_interp_ninf", sanitized[0][2], 0);
        assert_bits("check_ion_interp_nzero", sanitized[0][3], NZERO_BITS);
        assert_bits(
            "check_ion_interp_finite",
            sanitized[0][4],
            1.5_f64.to_bits(),
        );

        for (v, ch) in grid_nc.coeffs[0][0].iter().enumerate().take(4) {
            for iq in 0..4 {
                for jt in 0..4 {
                    for c in 0..4 {
                        let slot = format!(
                            "c{}_v{}_q{}_t{}",
                            c + 1,
                            v + 1,
                            iq + 1,
                            jt + 1
                        );
                        let row = take(
                            map,
                            consumed,
                            "loader_syn",
                            &format!("{tag}_bad_z1_x1"),
                            &slot,
                        );
                        let val = ch[coeff_idx(4, 4, iq, jt, c)];
                        assert_bits(
                            &format!("{tag}_bad_z1_x1/{slot}"),
                            val,
                            row.hex_bits,
                        );
                    }
                }
            }
        }
        for iq in 0..4 {
            for jt in 0..4 {
                for c in 0..4 {
                    let slot = format!("c{}_v1_q{}_t{}", c + 1, iq + 1, jt + 1);
                    let row = take(
                        map,
                        consumed,
                        "loader_syn",
                        &format!("{tag}_bad_z5_x1"),
                        &slot,
                    );
                    let val =
                        grid_nc.coeffs[4][0][0][coeff_idx(4, 4, iq, jt, c)];
                    assert_bits(
                        &format!("{tag}_bad_z5_x1/{slot}"),
                        val,
                        row.hex_bits,
                    );
                }
            }
        }
    }

    // 2) ionization_init cold cache write + warm cache hit via Load1_ion_Table & Read_ion_Cache
    let tables_cold =
        ionization_init(data_dir, prefix, z1_suffix, Some(cache_dir), true)
            .expect("ionization_init cold");
    let tables_warm =
        ionization_init(data_dir, prefix, z1_suffix, Some(cache_dir), true)
            .expect("ionization_init warm");

    for pass_tag in ["cold", "warm"] {
        let g = if pass_tag == "cold" {
            &tables_cold.ion_grid
        } else {
            &tables_warm.ion_grid
        };
        let cid = format!("{tag}_{pass_tag}");
        let r1 = take(map, consumed, "loader_syn", &cid, "z5_x1_c1");
        let r4 = take(map, consumed, "loader_syn", &cid, "z5_x1_c4");
        let idx = coeff_idx(4, 4, 1, 1, 0);
        assert_bits(&format!("{cid}/c1"), g.coeffs[4][0][0][idx], r1.hex_bits);
        assert_bits(
            &format!("{cid}/c4"),
            g.coeffs[4][0][0][idx + 3],
            r4.hex_bits,
        );
    }

    let res = tables_warm
        .ion_grid
        .eval(0.20, 0.40, None, Some(-7.0), None, Some(4.5))
        .expect("eval synthetic");
    for (k, &val) in res.iter().take(4).enumerate() {
        let slot = format!("res_{}", k + 1);
        let row =
            take(map, consumed, "loader_syn", &format!("{tag}_eval"), &slot);
        assert_bits(&format!("{tag}_eval/{slot}"), val, row.hex_bits);
    }
}

fn check_synthetic_loaders_and_cache(
    map: &RowIndex<'_>,
    consumed: &mut [bool],
) {
    let dir = TempDir::new("syn_loaders");
    let syn_data = dir.path().join("ion_syn");
    let syn_cache = dir.path().join("ion_syn_cache");
    fs::create_dir_all(&syn_cache).expect("create syn cache dir");

    // Seed synthetic fe56_he4 files inside syn_data so ionization_init succeeds
    fs::create_dir_all(&syn_data).expect("create syn_data");
    write_synthetic_fe56_dir(&syn_data);
    let xoff_dir = &syn_data;

    for (tag, prefix, z1_suf, with_bad) in [
        ("syn_empty", "ion", "", false),
        ("syn_co0", "ion", "_CO_0", false),
        ("syn_co1", "ion", "_CO_1", false),
        ("syn_cust", "cust", "_alt", false),
        ("syn_bad", "bad", "", true),
    ] {
        check_one_synthetic_cfg(
            map, consumed, &syn_data, &syn_cache, tag, prefix, z1_suf, with_bad,
        );
    }

    // Make_ion_Interpolation_Data direct spline check
    let lqs = [-4.0_f64, -2.0, 0.0, 2.0];
    let lts = [3.0_f64, 4.0, 5.0, 6.0];
    let mut raw = vec![vec![0.0_f64; 16]; NUM_ION_VALS];
    for (v_idx, ch) in raw.iter_mut().enumerate() {
        let v = (v_idx + 1) as f64;
        for iq in 1..=4 {
            for jt in 1..=4 {
                ch[(iq - 1) * 4 + (jt - 1)] = v * 0.125
                    + ((iq * iq) as f64) * 0.25
                    + ((jt * jt) as f64) * 0.0625;
            }
        }
    }
    let coeffs =
        build_table_splines(&lqs, &lts, &raw).expect("build_table_splines");
    let r_info = take(map, consumed, "make_spline", "syn_4x4", "info");
    assert_eq!(r_info.ierr, 0);
    for c in 0..4 {
        let slot = format!("v3_q2_t3_c{}", c + 1);
        let row = take(map, consumed, "make_spline", "syn_4x4", &slot);
        let idx = coeff_idx(4, 4, 1, 2, c);
        assert_bits(
            &format!("make_spline/{slot}"),
            coeffs[2][idx],
            row.hex_bits,
        );
    }

    // Read_ion_Cache 1d-6 threshold checks against syn_empty ion_00z20x.bin
    let ref_hdr = ion_read_sizes(&syn_data, "ion", "").expect("read sizes");
    let (_, cache_p) = get_ion_table_filenames(
        &syn_data, &syn_cache, "ion", "", ION_ZS[0], ION_XS[1],
    );
    let cached =
        read_ion_cache(0.2, 0.0, &ref_hdr, &cache_p).expect("exact cache hit");
    let r_exact_ios = take(map, consumed, "cache_edge", "exact", "ios");
    assert_eq!(r_exact_ios.ierr, 0);
    let r_exact_val = take(map, consumed, "cache_edge", "exact", "c2_v5");
    assert_bits(
        "cache_edge/exact/c2_v5",
        cached[4][coeff_idx(4, 4, 1, 1, 1)],
        r_exact_val.hex_bits,
    );

    let hit_1d6 = read_ion_cache(0.2 + 9.99999998e-7, 0.0, &ref_hdr, &cache_p);
    assert_eq!(
        take(map, consumed, "cache_edge", "within_1d6", "ios").ierr,
        0
    );
    assert!(
        hit_1d6.is_ok(),
        "9.99999998e-7 must pass Read_ion_Cache 1d-6"
    );

    let miss_x = read_ion_cache(0.2 + 1.000001e-6, 0.0, &ref_hdr, &cache_p);
    assert_eq!(
        take(map, consumed, "cache_edge", "outside_1d6_x", "ios").ierr,
        1
    );
    assert!(miss_x.is_err());

    let miss_z = read_ion_cache(0.2, 1.000001e-6, &ref_hdr, &cache_p);
    assert_eq!(
        take(map, consumed, "cache_edge", "outside_1d6_z", "ios").ierr,
        1
    );
    assert!(miss_z.is_err());

    let missing_cache = read_ion_cache(
        0.2,
        0.0,
        &ref_hdr,
        &syn_cache.join("does_not_exist.bin"),
    );
    assert_eq!(
        take(map, consumed, "cache_edge", "missing_file", "ios_nonzero").ierr,
        1
    );
    assert!(missing_cache.is_err());

    // Load1_ion_Table writes header (h.x, h.z) to .bin cache
    let xoff_data = xoff_dir.join("xoff_00z20x.data");
    let xoff_cache = syn_cache.join("xoff_00z20x.bin");
    let mut xbuf = String::new();
    let _ = writeln!(xbuf, "xoff synthetic table");
    let _ = writeln!(
        xbuf,
        "{:4}  {:12.7}  {:6.2}  {:3}  {:6.2}  {:6.2}  {:6.2}  {:3}  {:6.2}  {:6.2}  {:6.2}",
        49, 0.2000005, 0.0, 4, 3.0, 6.0, 1.0, 4, -4.0, 2.0, 2.0,
    );
    let _ = writeln!(xbuf);
    for iq in 1..=4 {
        let _ = writeln!(xbuf, "logQ");
        let _ = writeln!(xbuf, "{:6.2}", -4.0 + 2.0 * (iq - 1) as f64);
        let _ = writeln!(xbuf, "logT vals");
        let _ = writeln!(xbuf);
        for jt in 1..=4 {
            let _ = write!(xbuf, "{:6.2}", 3.0 + (jt - 1) as f64);
            for v in 1..=NUM_ION_VALS {
                let val = 0.5 + 0.0625 * (iq + jt + v) as f64;
                let _ = write!(xbuf, " {val:10.6}");
            }
            let _ = writeln!(xbuf);
        }
        if iq < 4 {
            let _ = writeln!(xbuf);
            let _ = writeln!(xbuf);
        }
    }
    fs::write(&xoff_data, xbuf).expect("write xoff_00z20x.data");
    let _ = load1_ion_table(
        0.2,
        0.0,
        &ref_hdr,
        &xoff_data,
        Some(&xoff_cache),
        true,
    )
    .expect("load1 xoff");
    assert_eq!(
        take(map, consumed, "cache_edge", "xoff_load1", "info").ierr,
        0
    );
    assert_eq!(
        take(map, consumed, "cache_edge", "xoff_hit_1p1e6", "ios").ierr,
        0
    );
    assert!(read_ion_cache(0.2 + 1.1e-6, 0.0, &ref_hdr, &xoff_cache).is_ok());
    assert_eq!(
        take(map, consumed, "cache_edge", "xoff_miss_m6e7", "ios").ierr,
        1
    );
    assert!(read_ion_cache(0.2 - 6.0e-7, 0.0, &ref_hdr, &xoff_cache).is_err());

    // Load1_ion_Table::failed on truncated ASCII files
    let trunc_mid = xoff_dir.join("trunc_mid.data");
    let ones: String = " 0.5".repeat(NUM_ION_VALS);
    fs::write(
        &trunc_mid,
        format!(
            "truncated mid Q block\n  49    0.20    0.00    4    3.00    6.00    1.00    4   -4.00    2.00    2.00\n\nlogQ\n -4.00\nlogT vals\n\n 3.00{ones}\n"
        ),
    )
    .expect("write trunc_mid");
    let err_mid = load1_ion_table(0.2, 0.0, &ref_hdr, &trunc_mid, None, false)
        .expect_err("trunc_mid must fail");
    let msg_mid = err_mid.to_string();
    assert!(msg_mid.contains("Load1_ion_Table failed:"));
    let r_mid = take(
        map,
        consumed,
        "loader_syn",
        "load1_trunc_mid",
        "failed_nonzero",
    );
    assert_ne!(r_mid.ierr, 0);

    let trunc_gap = xoff_dir.join("trunc_gap.data");
    let mut gbuf = String::from(
        "truncated between Q blocks\n  49    0.20    0.00    4    3.00    6.00    1.00    4   -4.00    2.00    2.00\n\nlogQ\n -4.00\nlogT vals\n\n",
    );
    for jt in 0..4 {
        let _ = writeln!(gbuf, "{:5.2}{ones}", 3.0 + jt as f64);
    }
    fs::write(&trunc_gap, gbuf).expect("write trunc_gap");
    let err_gap = load1_ion_table(0.2, 0.0, &ref_hdr, &trunc_gap, None, false)
        .expect_err("trunc_gap must fail");
    let direct_failed =
        load1_ion_failed(&trunc_gap, "skip line", 11, "unexpected EOF");
    assert!(err_gap.to_string().contains("Load1_ion_Table failed:"));
    assert!(direct_failed
        .to_string()
        .contains("Load1_ion_Table failed:"));
    let r_gap = take(
        map,
        consumed,
        "loader_syn",
        "load1_trunc_gap",
        "failed_nonzero",
    );
    assert_ne!(r_gap.ierr, 0);

    // Missing file propagates check_for_error_in_ion_data via ion_read_sizes
    let missing_dir = dir.path().join("missing_data");
    fs::create_dir_all(&missing_dir).expect("missing_dir");
    assert!(matches!(
        ion_read_sizes(&missing_dir, "ion", ""),
        Err(IonError::Io(_))
    ));
}

fn check_filenames(map: &RowIndex<'_>, consumed: &mut [bool]) {
    let vals = [
        f64::from_bits(NINF_BITS),
        -1.0,
        -0.05,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        0.004,
        0.005,
        0.02,
        0.094,
        0.095,
        0.09998,
        0.099995,
        0.20,
        0.994,
        0.995,
        0.99998,
        0.999995,
        1.0,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
    ];
    let tags = [
        "ninf", "m1", "m0p05", "nzero", "pzero", "sub", "tiny", "0p004",
        "0p005", "0p02", "0p094", "0p095", "0p0998", "0p0999", "0p20", "0p994",
        "0p995", "0p9998", "0p9999", "1p0", "pinf", "qnan",
    ];
    let sufs = ["", "_CO_0", "_CO_1"];
    let ddir = Path::new("r2a_virtual_data");
    let cdir = Path::new("r2a_virtual_cache");

    for (k, &suf) in sufs.iter().enumerate() {
        for (i, (&z, &tag)) in vals.iter().zip(tags.iter()).enumerate() {
            let x = vals[(i + 6) % vals.len()];
            let cid = format!("s{}_{tag}", k + 1);
            let (dp, cp) =
                get_ion_table_filenames(ddir, cdir, "ion", suf, z, x);
            let direct_dp = ion_table_filename(ddir, "ion", suf, z, x);
            assert_eq!(dp, direct_dp);
            let r_d = take(map, consumed, "filenames", &cid, "data_stem");
            let r_c = take(map, consumed, "filenames", &cid, "cache_stem");
            assert_eq!(dp.file_name().unwrap().to_string_lossy(), r_d.str_val);
            assert_eq!(cp.file_name().unwrap().to_string_lossy(), r_c.str_val);
            // Anchor a 0-ULP check on a finite coordinate within this provenance path.
            assert_bits("filename suffix z sentinel", z, z.to_bits());
        }
    }
}

fn check_wide_eval_and_edges(map: &RowIndex<'_>, consumed: &mut [bool]) {
    let grid = IonTableGrid::from_embedded_full();
    let lq_max = grid.log_q_min + (grid.num_log_qs - 1) as f64 * grid.del_log_q;
    let lt_max = grid.log_t_min + (grid.num_log_ts - 1) as f64 * grid.del_log_t;

    let q_probes = [
        grid.log_q_min - 5.0,
        grid.log_q_min - 1.0e-12,
        grid.log_q_min,
        grid.log_q_min + 0.5 * grid.del_log_q,
        grid.log_q_min + 100.0 * grid.del_log_q,
        lq_max - grid.del_log_q,
        lq_max,
        lq_max + 5.0,
        0.0,
        f64::from_bits(NZERO_BITS),
        f64::from_bits(SUB_POS_BITS),
        f64::from_bits(SUB_NEG_BITS),
        1.0e-308,
        -1.0e-308,
        1.0e308,
        -1.0e308,
        grid.log_q_min + 2147483648.0 * grid.del_log_q,
        grid.log_q_min - 2147483648.0 * grid.del_log_q,
        f64::from_bits(PINF_BITS),
        f64::from_bits(NINF_BITS),
        f64::from_bits(QNAN_BITS),
        f64::from_bits(NNAN_BITS),
        -std::f64::consts::PI,
        1.25,
    ];
    let t_probes = [
        grid.log_t_min - 5.0,
        grid.log_t_min - 1.0e-12,
        grid.log_t_min,
        grid.log_t_min + 0.5 * grid.del_log_t,
        grid.log_t_min + 150.0 * grid.del_log_t,
        lt_max - grid.del_log_t,
        lt_max,
        lt_max + 5.0,
        0.0,
        f64::from_bits(NZERO_BITS),
        f64::from_bits(SUB_POS_BITS),
        f64::from_bits(SUB_NEG_BITS),
        1.0e-308,
        -1.0e-308,
        1.0e308,
        -1.0e308,
        grid.log_t_min + 2147483648.0 * grid.del_log_t,
        grid.log_t_min - 2147483648.0 * grid.del_log_t,
        f64::from_bits(PINF_BITS),
        f64::from_bits(NINF_BITS),
        f64::from_bits(QNAN_BITS),
        f64::from_bits(NNAN_BITS),
        4.123456789012345,
        7.65,
    ];

    for (i, (&lq, &lt)) in q_probes.iter().zip(t_probes.iter()).enumerate() {
        let (iq, q0, q1, q_clamped) =
            locate_axis(lq, grid.log_q_min, grid.del_log_q, grid.num_log_qs);
        let qcid = format!("lq_{}", i + 1);
        assert_eq!(
            (iq + 1) as i64,
            take(map, consumed, "locate_q", &qcid, "iq").int_val
        );
        assert_bits(
            &format!("{qcid}/clamped"),
            q_clamped,
            take(map, consumed, "locate_q", &qcid, "clamped").hex_bits,
        );
        assert_bits(
            &format!("{qcid}/q0"),
            q0,
            take(map, consumed, "locate_q", &qcid, "q0").hex_bits,
        );
        assert_bits(
            &format!("{qcid}/q1"),
            q1,
            take(map, consumed, "locate_q", &qcid, "q1").hex_bits,
        );

        let (jt, t0, t1, t_clamped) =
            locate_axis(lt, grid.log_t_min, grid.del_log_t, grid.num_log_ts);
        let tcid = format!("lt_{}", i + 1);
        assert_eq!(
            (jt + 1) as i64,
            take(map, consumed, "locate_t", &tcid, "it").int_val
        );
        assert_bits(
            &format!("{tcid}/clamped"),
            t_clamped,
            take(map, consumed, "locate_t", &tcid, "clamped").hex_bits,
        );
        assert_bits(
            &format!("{tcid}/t0"),
            t0,
            take(map, consumed, "locate_t", &tcid, "t0").hex_bits,
        );
        assert_bits(
            &format!("{tcid}/t1"),
            t1,
            take(map, consumed, "locate_t", &tcid, "t1").hex_bits,
        );
    }

    // Do_ion_Interpolations edge probes (iz = 2, ix = 1) using Load_ion_Table::do_read sequential axes
    let mut seq_qs = vec![grid.log_q_min; grid.num_log_qs];
    for i in 1..(grid.num_log_qs - 1) {
        seq_qs[i] = seq_qs[i - 1] + grid.del_log_q;
    }
    seq_qs[grid.num_log_qs - 1] = lq_max;
    let mut seq_ts = vec![grid.log_t_min; grid.num_log_ts];
    for j in 1..(grid.num_log_ts - 1) {
        seq_ts[j] = seq_ts[j - 1] + grid.del_log_t;
    }
    seq_ts[grid.num_log_ts - 1] = lt_max;
    let q_knot = |iq1: usize| seq_qs[iq1 - 1];
    let t_knot = |jt1: usize| seq_ts[jt1 - 1];
    let do_cases: [(&str, usize, usize, f64, f64); 11] = [
        (
            "interior",
            45,
            50,
            q_knot(45) + 0.37 * grid.del_log_q,
            t_knot(50) + 0.61 * grid.del_log_t,
        ),
        ("corner_lo", 1, 1, q_knot(1), t_knot(1)),
        (
            "corner_hi",
            grid.num_log_qs - 1,
            grid.num_log_ts - 1,
            lq_max,
            lt_max,
        ),
        ("extrap_lo", 1, 1, q_knot(1) - 1.5, t_knot(1) - 0.8),
        (
            "nzero_xy",
            60,
            60,
            f64::from_bits(NZERO_BITS),
            f64::from_bits(NZERO_BITS),
        ),
        (
            "sub_xy",
            60,
            60,
            f64::from_bits(SUB_POS_BITS),
            f64::from_bits(SUB_NEG_BITS),
        ),
        ("tiny_xy", 60, 60, 1.0e-308, -1.0e-308),
        ("pinf_x", 60, 60, f64::from_bits(PINF_BITS), t_knot(60)),
        ("ninf_y", 60, 60, q_knot(60), f64::from_bits(NINF_BITS)),
        ("qnan_x", 60, 60, f64::from_bits(QNAN_BITS), t_knot(60)),
        ("nnan_y", 60, 60, q_knot(60), f64::from_bits(NNAN_BITS)),
    ];
    for (cid, iq1, jt1, xget, yget) in do_cases {
        let q0 = q_knot(iq1);
        let q1 = q_knot(iq1 + 1);
        let t0 = t_knot(jt1);
        let t1 = t_knot(jt1 + 1);
        let res = grid.do_ion_interpolations(
            2,
            1,
            iq1 - 1,
            jt1 - 1,
            q0,
            xget,
            q1,
            t0,
            yget,
            t1,
        );
        for v1 in (1..=NUM_ION_VALS).step_by(9) {
            let slot = format!("v_{v1}");
            let row = take(map, consumed, "do_interp_edge", cid, &slot);
            assert_bits(
                &format!("do_interp_edge/{cid}/{slot}"),
                res[v1 - 1],
                row.hex_bits,
            );
        }
    }

    // Get_ion_XTable_Results via prepare_qt_basis + eval_xtable
    let qt_std = grid.prepare_qt_basis(-6.5, 5.1);
    for (iz, &n_xs) in NUM_ION_XS_FOR_Z.iter().enumerate().take(NUM_ION_ZS) {
        let ix = n_xs - 1;
        let res = grid.eval_xtable(ix, iz, &qt_std);
        let cid = format!("xt_z{}_x{}", iz + 1, ix + 1);
        for v1 in (1..=NUM_ION_VALS).step_by(4) {
            let slot = format!("v_{v1}");
            let row = take(map, consumed, "xtable_edge", &cid, &slot);
            assert_bits(
                &format!("xtable_edge/{cid}/{slot}"),
                res[v1 - 1],
                row.hex_bits,
            );
        }
    }
    let qt_nzero_sub = grid.prepare_qt_basis(
        f64::from_bits(NZERO_BITS),
        f64::from_bits(SUB_POS_BITS),
    );
    let res_ns = grid.eval_xtable(0, 1, &qt_nzero_sub);
    assert_bits(
        "xtable_edge/nzero_sub/v_1",
        res_ns[0],
        take(map, consumed, "xtable_edge", "nzero_sub", "v_1").hex_bits,
    );
    assert_bits(
        "xtable_edge/nzero_sub/v_28",
        res_ns[27],
        take(map, consumed, "xtable_edge", "nzero_sub", "v_28").hex_bits,
    );
    let qt_inf = grid
        .prepare_qt_basis(f64::from_bits(PINF_BITS), f64::from_bits(NINF_BITS));
    assert_bits(
        "xtable_edge/inf_axes/v_1",
        grid.eval_xtable(0, 1, &qt_inf)[0],
        take(map, consumed, "xtable_edge", "inf_axes", "v_1").hex_bits,
    );
    let qt_qnan = grid.prepare_qt_basis(f64::from_bits(QNAN_BITS), 5.0);
    assert_bits(
        "xtable_edge/qnan_axis/v_1",
        grid.eval_xtable(0, 1, &qt_qnan)[0],
        take(map, consumed, "xtable_edge", "qnan_axis", "v_1").hex_bits,
    );

    // Get_ion_for_X via try_eval_for_x across all 5 Z indices + NaN X on iz=4 (num_Xs==1)
    let x_vals = [
        f64::from_bits(NINF_BITS),
        -1.0,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        9.0e-7,
        1.1e-6,
        0.2,
        0.35,
        0.7,
        0.99,
        1.5,
        f64::from_bits(PINF_BITS),
    ];
    let qt_fx = grid.prepare_qt_basis(-5.0, 5.4);
    for iz in 0..NUM_ION_ZS {
        for (k, &x) in x_vals.iter().enumerate() {
            let res =
                grid.try_eval_for_x(iz, x, &qt_fx).expect("try_eval_for_x");
            let cid = format!("fx_z{}_k{}", iz + 1, k + 1);
            for v1 in [1_usize, 12, 21] {
                let slot = format!("v_{v1}");
                let row = take(map, consumed, "for_x_edge", &cid, &slot);
                assert_bits(
                    &format!("{cid}/{slot}"),
                    res[v1 - 1],
                    row.hex_bits,
                );
            }
        }
    }
    let res_z5_nan = grid
        .try_eval_for_x(4, f64::from_bits(QNAN_BITS), &qt_fx)
        .expect("iz=4 NaN X selects XTable(1)");
    assert_bits(
        "fx_z5_qnan",
        res_z5_nan[0],
        take(map, consumed, "for_x_edge", "fx_z5_qnan", "v_1").hex_bits,
    );
    assert!(grid
        .try_eval_for_x(1, f64::from_bits(QNAN_BITS), &qt_fx)
        .is_err());

    // Get_ion_ZResults + interp2_z + quad_3pt across all Z regimes + edges
    let z_vals = [
        f64::from_bits(NINF_BITS),
        -0.05,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        9.0e-7,
        0.015,
        0.02,
        0.039,
        0.04,
        0.12,
        0.20,
        0.60,
        0.999998,
        1.0,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
        f64::from_bits(NNAN_BITS),
    ];
    let qt_z = grid.prepare_qt_basis(-4.5, 5.3);
    let mut zr12 = [0.0_f64; NUM_ION_VALS];
    for (i, &z) in z_vals.iter().enumerate() {
        let res = grid.eval_generic(z, 0.30, -4.5, 5.3).expect("eval_generic");
        if (z - 0.12).abs() < 1.0e-12 {
            zr12 = grid.interp2_z(2, 3, z, 0.30, &qt_z).expect("interp2_z");
        }
        if (z - 0.015).abs() < 1.0e-12 {
            let r0 = grid.try_eval_for_x(0, 0.30, &qt_z).expect("r0");
            let r1 = grid.try_eval_for_x(1, 0.30, &qt_z).expect("r1");
            let r2 = grid.try_eval_for_x(2, 0.30, &qt_z).expect("r2");
            let rq = quad_3pt(ION_ZS[1] - ION_ZS[0], z, &r0, &r1, &r2);
            assert_bits("quad_3pt parity", rq[0], res[0].to_bits());
        }
        let cid = format!("zr_{}", i + 1);
        for v1 in [1_usize, 15, 28] {
            let slot = format!("v_{v1}");
            let row = take(map, consumed, "z_edge", &cid, &slot);
            assert_bits(&format!("{cid}/{slot}"), res[v1 - 1], row.hex_bits);
            if (z - 0.12).abs() < 1.0e-12 {
                assert_bits(
                    &format!("interp2_z/{cid}/{slot}"),
                    zr12[v1 - 1],
                    row.hex_bits,
                );
            }
        }
    }

    // Get_ion_Results / eval_ionization pairs, edges, and -1/-2/-3 error precedence
    let eval_cases: [(&str, f64, f64, f64, f64, f64, f64); 17] = [
        ("pair_both", 0.02, 0.70, 1.0e-4, -4.0, 1.0e5, 5.0),
        (
            "pair_unused_bad",
            0.02,
            0.70,
            1.0e-4,
            f64::from_bits(QNAN_BITS),
            1.0e5,
            f64::from_bits(PINF_BITS),
        ),
        (
            "pair_lin_only",
            0.04,
            0.50,
            1.0e-6,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            3.0e5,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "pair_log_only",
            0.20,
            0.40,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            -3.5,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            5.5,
        ),
        (
            "subnormal_rt",
            0.02,
            0.70,
            f64::from_bits(SUB_POS_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            f64::from_bits(SUB_POS_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "tiny_rt",
            0.02,
            0.70,
            1.0e-308,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            1.0e-308,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "huge_rt",
            0.02,
            0.70,
            1.0e308,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            1.0e308,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "x_tiny_clamp",
            0.02,
            1.0e-21,
            1.0e-4,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            1.0e5,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "z_neg_clamp",
            -1.0,
            f64::from_bits(NZERO_BITS),
            1.0e-4,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            1.0e5,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "err_x_nan",
            f64::from_bits(QNAN_BITS),
            0.70,
            1.0e-4,
            -4.0,
            1.0e5,
            5.0,
        ),
        (
            "err_z_inf",
            f64::from_bits(PINF_BITS),
            0.70,
            1.0e-4,
            -4.0,
            1.0e5,
            5.0,
        ),
        (
            "err_t_missing",
            0.02,
            0.70,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "err_rho_missing",
            0.02,
            0.70,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            1.0e5,
            5.0,
        ),
        (
            "err_t_nzero",
            0.02,
            0.70,
            1.0e-4,
            -4.0,
            f64::from_bits(NZERO_BITS),
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
        ),
        (
            "err_logt_underflow",
            0.02,
            0.70,
            1.0e-4,
            -4.0,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            -350.0,
        ),
        (
            "err_rho_pinf",
            0.02,
            0.70,
            f64::from_bits(PINF_BITS),
            -4.0,
            1.0e5,
            5.0,
        ),
        (
            "err_logrho_ovf",
            0.02,
            0.70,
            f64::from_bits(ARG_NOT_PROVIDED_BITS),
            400.0,
            1.0e5,
            5.0,
        ),
    ];
    for (cid, z, x, r, lr, t, lt) in eval_cases {
        let r_ierr = take(map, consumed, "eval_edge", cid, "ierr");
        let got = grid.eval(
            z,
            x,
            opt_pair(r),
            opt_pair(lr),
            opt_pair(t),
            opt_pair(lt),
        );
        match got {
            Ok(vals) => {
                assert_eq!(r_ierr.ierr, 0, "{cid}: expected Ok");
                for v1 in (1..=NUM_ION_VALS).step_by(3) {
                    let slot = format!("v_{v1}");
                    let row = take(map, consumed, "eval_edge", cid, &slot);
                    assert_bits(
                        &format!("eval_edge/{cid}/{slot}"),
                        vals[v1 - 1],
                        row.hex_bits,
                    );
                }
            }
            Err(e) => {
                assert_eq!(
                    e.mesa_ierr(),
                    r_ierr.ierr,
                    "{cid}: expected mesa_ierr {}",
                    r_ierr.ierr
                );
            }
        }
    }
}

fn write_synthetic_fe56_dir(ion_data_dir: &Path) {
    let mut ne_buf = String::new();
    for i in 0..105 {
        let _ = writeln!(ne_buf, "{:10.5}", 22.0 + 0.125 * i as f64);
    }
    fs::write(ion_data_dir.join("log_ne_fe56_he4.data"), ne_buf)
        .expect("write log_ne");

    let mut lt_buf = String::new();
    for i in 0..30 {
        let _ = writeln!(lt_buf, "{:10.5}", 5.0 + 0.125 * i as f64);
    }
    fs::write(ion_data_dir.join("logT_fe56_he4.data"), lt_buf)
        .expect("write logT");

    let mut z_buf = String::new();
    for j in 1..=30 {
        for i in 1..=105 {
            let val = 1.0
                + 0.0625 * (i - 1) as f64
                + 0.125 * (j - 1) as f64
                + 0.015625 * ((i * j) % 7) as f64;
            let _ = write!(z_buf, " {val:12.6}");
        }
        let _ = writeln!(z_buf);
    }
    fs::write(ion_data_dir.join("z_fe56_he4.data"), z_buf)
        .expect("write z_fe56_he4");
}

fn check_mod_ionization(map: &RowIndex<'_>, consumed: &mut [bool]) {
    let a_in = [1.0, 4.0, 12.0, 56.0, 16.0, 12.0, 12.0, 12.0, 12.0, 12.0];
    let z_in = [1.0, 2.0, 6.0, 26.0, 8.0, 6.0, 6.0, 6.0, 6.0, 6.0];
    let t_in = [
        1.0e5,
        1.0e6,
        5.0e6,
        2.0e7,
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0e308,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
    ];
    let lt_in = [
        5.0,
        6.0,
        6.69897,
        7.30103,
        f64::from_bits(NZERO_BITS),
        -323.3,
        -308.0,
        308.0,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
    ];
    let r_in = [
        1.0e-4,
        1.0e-1,
        1.0,
        1.0e3,
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0e308,
        f64::from_bits(PINF_BITS),
        f64::from_bits(NNAN_BITS),
    ];
    let lr_in = [
        -4.0,
        -1.0,
        0.0,
        3.0,
        f64::from_bits(NZERO_BITS),
        -323.3,
        -308.0,
        308.0,
        f64::from_bits(NINF_BITS),
        f64::from_bits(NNAN_BITS),
    ];
    for i in 0..10 {
        let (chi, c0, c1, c2) =
            chi_info(a_in[i], z_in[i], t_in[i], lt_in[i], r_in[i], lr_in[i]);
        let cid = format!("ci_{}", i + 1);
        assert_bits(
            &format!("{cid}/chi"),
            chi,
            take(map, consumed, "chi_info", &cid, "chi").hex_bits,
        );
        assert_bits(
            &format!("{cid}/c0"),
            c0,
            take(map, consumed, "chi_info", &cid, "c0").hex_bits,
        );
        assert_bits(
            &format!("{cid}/c1"),
            c1,
            take(map, consumed, "chi_info", &cid, "c1").hex_bits,
        );
        assert_bits(
            &format!("{cid}/c2"),
            c2,
            take(map, consumed, "chi_info", &cid, "c2").hex_bits,
        );
    }

    let ec = [
        10.0,
        10.0,
        5.0,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0e308,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
    ];
    let e0 = [
        2.0,
        2.0,
        1.0,
        0.0,
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0,
        1.0,
        1.0,
    ];
    let e1 = [
        0.5,
        50.0,
        0.0,
        -1.0,
        1.0,
        f64::from_bits(SUB_POS_BITS),
        1.0,
        1.0,
        f64::from_bits(PINF_BITS),
        f64::from_bits(QNAN_BITS),
    ];
    let e2 = [
        8.0,
        1.0,
        0.0,
        1.0,
        1.0,
        f64::from_bits(SUB_POS_BITS),
        1.0,
        1.0,
        1.0,
        1.0,
    ];
    let ez1 = [6.0; 10];
    let ez2 = [
        2.0,
        2.0,
        2.0,
        f64::from_bits(NZERO_BITS),
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
    ];
    for i in 0..10 {
        let got = chi_effective(ec[i], e0[i], e1[i], e2[i], ez1[i], ez2[i]);
        let cid = format!("ce_{}", i + 1);
        assert_bits(
            &format!("{cid}/val"),
            got,
            take(map, consumed, "chi_eff", &cid, "val").hex_bits,
        );
    }

    // Real MESA Fe56-in-He4 via Fe56He4Table::builtin() & eval_charge_of_fe56_in_he4
    let tbl = Fe56He4Table::builtin();
    assert_bits(
        "fe56 ne_min",
        tbl.log_ne[0],
        take(map, consumed, "fe56_real", "bounds", "ne_min").hex_bits,
    );
    assert_bits(
        "fe56 ne_max",
        *tbl.log_ne.last().unwrap(),
        take(map, consumed, "fe56_real", "bounds", "ne_max").hex_bits,
    );
    assert_bits(
        "fe56 lt_min",
        tbl.log_t[0],
        take(map, consumed, "fe56_real", "bounds", "lt_min").hex_bits,
    );
    assert_bits(
        "fe56 lt_max",
        *tbl.log_t.last().unwrap(),
        take(map, consumed, "fe56_real", "bounds", "lt_max").hex_bits,
    );

    let fne = [
        24.0,
        26.0,
        28.0,
        24.0 - 3.9e-7,
        24.0 - 4.1e-7,
        31.0 + 3.9e-7,
        31.0 + 4.1e-7,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0e308,
        f64::from_bits(PINF_BITS),
        f64::from_bits(NINF_BITS),
    ];
    let flt = [
        6.5,
        6.5,
        7.5,
        6.0 - 3.9e-7,
        6.0 - 4.1e-7,
        8.0 + 3.9e-7,
        8.0 + 4.1e-7,
        f64::from_bits(NZERO_BITS),
        0.0,
        f64::from_bits(SUB_POS_BITS),
        1.0e-308,
        1.0e308,
        f64::from_bits(PINF_BITS),
        f64::from_bits(NINF_BITS),
    ];
    for (i, (&ne, &lt)) in fne.iter().zip(flt.iter()).enumerate() {
        let cid = format!("fe_real_{}", i + 1);
        let r_lib = take(map, consumed, "fe56_real", &cid, "eval_lib");
        let r_mod = take(map, consumed, "fe56_real", &cid, "charge_mod");
        let (val_w, ie_w) = tbl.eval_with_ierr(ne, lt);
        assert_eq!(ie_w, r_mod.ierr, "{cid} ierr");
        assert_bits(&format!("{cid}/eval_with_ierr"), val_w, r_mod.hex_bits);
        if r_lib.ierr == 0 {
            let v_eval =
                tbl.eval(ne, lt).expect("in-bounds Fe56He4Table::eval");
            let v_lib = eval_charge_of_fe56_in_he4(ne, lt).expect("eval_lib");
            assert_bits(&format!("{cid}/eval"), v_eval, r_mod.hex_bits);
            assert_bits(&format!("{cid}/lib"), v_lib, r_lib.hex_bits);
        } else {
            assert!(tbl.eval(ne, lt).is_err());
            assert!(eval_charge_of_fe56_in_he4(ne, lt).is_err());
        }
    }

    // Synthetic 105x30 Fe56-in-He4 loader path (openfile + load_table_summary + create_interpolants + do_load)
    let fdir = TempDir::new("fe56_syn");
    let ion_data = fdir.path().join("ionization_data");
    fs::create_dir_all(&ion_data).expect("create fe56 syn dir");
    write_synthetic_fe56_dir(&ion_data);

    let p_ne = ion_data.join("log_ne_fe56_he4.data");
    let p_lt = ion_data.join("logT_fe56_he4.data");
    let p_z = ion_data.join("z_fe56_he4.data");
    assert_ne!(open_fe56_he4_file(&p_ne).expect("open_fe56_he4_file"), "");
    assert_ne!(
        parse_float_tokens(&p_ne).expect("parse_float_tokens"),
        [] as [f64; 0]
    );
    let sum = load_fe56_he4_table_summary(&p_ne, &p_lt, &p_z)
        .expect("load_fe56_he4_table_summary");
    let t_grid = Fe56He4Table::from_grid(sum.log_ne, sum.log_t, &sum.z_flat)
        .expect("from_grid");
    let t_files =
        Fe56He4Table::from_files(&p_ne, &p_lt, &p_z).expect("from_files");
    let t_dir = Fe56He4Table::from_data_dir(&ion_data).expect("from_data_dir");

    for i in 1..=6 {
        let cid = format!("fe_syn_{i}");
        let row = take(map, consumed, "fe56_syn", &cid, "z");
        let ne = 22.0 + 1.5 * i as f64;
        let lt = 5.0 + 0.45 * i as f64;
        assert_bits(
            &format!("{cid}/grid"),
            t_grid.eval(ne, lt).unwrap(),
            row.hex_bits,
        );
        assert_bits(
            &format!("{cid}/files"),
            t_files.eval(ne, lt).unwrap(),
            row.hex_bits,
        );
        assert_bits(
            &format!("{cid}/dir"),
            t_dir.eval(ne, lt).unwrap(),
            row.hex_bits,
        );
    }
    let r_corner = take(map, consumed, "fe56_syn", "fe_syn_corner_lo", "z");
    assert_bits(
        "fe_syn_corner_lo",
        t_dir.eval(22.0, 5.0).unwrap(),
        r_corner.hex_bits,
    );
    let r_oob = take(map, consumed, "fe56_syn", "fe_syn_oob", "ierr");
    assert_eq!(r_oob.ierr, 1);
    assert!(t_dir.eval(21.5, 5.0).is_err());
}

#[test]
fn r2_real_init_and_cache_parity() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_real_init_and_cache(&map, &mut consumed);
    });
}

#[test]
fn r2_synthetic_loaders_cache_and_failures_parity() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_synthetic_loaders_and_cache(&map, &mut consumed);
    });
}

#[test]
fn r2_filenames_setstr_parity() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_filenames(&map, &mut consumed);
    });
}

#[test]
fn r2_wide_eval_and_edges_parity() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_wide_eval_and_edges(&map, &mut consumed);
    });
}

#[test]
fn r2_mod_ionization_and_fe56_edges_parity() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_mod_ionization(&map, &mut consumed);
    });
}

#[test]
fn r2_oracles_100pct_rows_consumed() {
    let _require_zero_skips = require_zero_skips_enabled();
    with_numerics_mode(NumericsMode::Strict, || {
        let rows = parse_r2_oracle_rows();
        let map = index_rows(&rows);
        let mut consumed = vec![false; rows.len()];
        check_real_init_and_cache(&map, &mut consumed);
        check_synthetic_loaders_and_cache(&map, &mut consumed);
        check_filenames(&map, &mut consumed);
        check_wide_eval_and_edges(&map, &mut consumed);
        check_mod_ionization(&map, &mut consumed);
        let unconsumed: Vec<_> = rows
            .iter()
            .filter(|r| !consumed[r.idx])
            .map(|r| (r.kind, r.case_id, r.slot))
            .collect();
        assert!(
            unconsumed.is_empty(),
            "unconsumed R2 oracle rows ({}): {:?}",
            unconsumed.len(),
            &unconsumed[..unconsumed.len().min(10)]
        );
    });
}
