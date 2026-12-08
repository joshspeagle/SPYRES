use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_interp2d::{interp_mkbicub_db, BicubicBc};
use spyres_utils::cache_envelope::write_verified_cache_atomic;
use spyres_utils::is_bad;

use crate::ion_cache::{
    ion_cache_path, ION_CACHE_BUILDER_VERSION, ION_CACHE_MAGIC,
};
use crate::ion_table_load::{IonTableGrid, ION_HEADER_TINY};
use crate::{IonError, ION_XS, ION_ZS, NUM_ION_VALS, NUM_ION_XS_FOR_Z};

use super::*;

/// Header row of every MESA 26.4.1 `data/ionization_data/ion_*.data`
/// table, with the `(X, Z)` fields substituted per file.
fn mesa_26_4_1_header_row(x: f64, z: f64) -> String {
    format!(
        "            51        {x:.4}        {z:.4}       102            \
         2.1000        8.1600        0.0600       175          \
         -10.0000        5.6600        0.0900"
    )
}

/// Write 22 small `4 x 4` tables whose header rows come from `header`
/// (`(file_name, X, Z) -> row`), following the upstream line layout.
#[allow(clippy::cast_precision_loss)]
fn write_synthetic_ion_tables(
    dir: &Path,
    header: impl Fn(&str, f64, f64) -> String,
) {
    fs::create_dir_all(dir).expect("mkdir ion dir");
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(dir, "ion", "", z, x);
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let mut out = String::from("version X Z ...\n");
            out.push_str(&header(name, x, z));
            out.push_str("\n\n");
            for iq in 0..4_u32 {
                out.push_str("\n      logQ\n\n logT vals\n");
                for jt in 0..4_u32 {
                    let _ = write!(out, "{:.2}", 3.0 + 0.06 * f64::from(jt));
                    for v in 0..NUM_ION_VALS {
                        let val = 0.25
                            + 0.011 * f64::from(iq * iq)
                            + 0.007 * f64::from(jt)
                            + 0.001 * (v as f64);
                        let _ = write!(out, " {val:.3}");
                    }
                    out.push('\n');
                }
                if iq + 1 < 4 {
                    out.push_str("\n\n");
                }
            }
            fs::write(&p, out).expect("write synthetic ion table");
        }
    }
}

fn small_header_row(version: i64, x: f64, z: f64) -> String {
    format!("{version} {x:.4} {z:.4} 4 3.00 3.18 0.06 4 -6.00 -5.73 0.09")
}

fn assert_bad_header_case(
    dir: &Path,
    target_file: &str,
    override_row: &str,
    expected_detail: &str,
) {
    write_synthetic_ion_tables(dir, |name, x, z| {
        if name == target_file {
            override_row.to_string()
        } else {
            small_header_row(51, x, z)
        }
    });
    let err = IonTableGrid::from_data_dir(dir, "ion", "")
        .expect_err("bad header must be rejected");
    let (path, detail) = table_parse_detail(&err);
    assert!(path.ends_with(target_file), "got path {path}");
    assert!(
        detail.contains(expected_detail),
        "expected '{expected_detail}' in '{detail}'"
    );
}

fn table_parse_detail(err: &IonError) -> (String, String) {
    match err {
        IonError::TableParse { path, detail } => (path.clone(), detail.clone()),
        other => panic!("expected IonError::TableParse, got {other:?}"),
    }
}

#[test]
fn test_header_tiny_equals_single_precision_literal_widened_to_double() {
    assert_eq!(ION_HEADER_TINY.to_bits(), f64::from(1.0e-6_f32).to_bits());
}

#[test]
fn test_valid_mesa_26_4_1_header_rows_pass_upstream_header_checks() {
    let dir = Path::new("ionization_data");
    let mut paths = Vec::new();
    let mut headers = Vec::new();
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(dir, "ion", "", z, x);
            let h = parse_ion_header_line(&p, &mesa_26_4_1_header_row(x, z))
                .expect("MESA 26.4.1 header row parses");
            paths.push(p);
            headers.push((h, z, x));
        }
    }
    let entries: Vec<(&Path, IonAsciiHeader, f64, f64)> = paths
        .iter()
        .zip(headers.iter())
        .map(|(p, &(h, z, x))| (p.as_path(), h, z, x))
        .collect();
    let reference =
        validate_ion_headers(&entries).expect("valid 26.4.1 headers");
    assert_eq!(reference.version, 51);
    assert_eq!((reference.num_log_qs, reference.num_log_ts), (175, 102));
    assert_eq!(reference.log_q_min.to_bits(), (-10.0_f64).to_bits());
    assert_eq!(reference.del_log_q.to_bits(), 0.09_f64.to_bits());
    assert_eq!(reference.log_t_min.to_bits(), 2.1_f64.to_bits());
    assert_eq!(reference.del_log_t.to_bits(), 0.06_f64.to_bits());
    assert_eq!(reference.log_q_max.to_bits(), 5.66_f64.to_bits());
    assert_eq!(reference.log_t_max.to_bits(), 8.16_f64.to_bits());
}

#[test]
fn test_from_data_dir_accepts_valid_and_sub_tiny_headers() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_hdr_ok_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);

    let ok_dir = root.join("ok");
    write_synthetic_ion_tables(&ok_dir, |_, x, z| small_header_row(51, x, z));
    let grid = IonTableGrid::from_data_dir(&ok_dir, "ion", "")
        .expect("valid synthetic headers load");
    assert_eq!((grid.num_log_qs, grid.num_log_ts), (4, 4));

    let near_dir = root.join("near");
    write_synthetic_ion_tables(&near_dir, |name, x, z| {
        if name == "ion_02z40x.data" {
            format!("51 {x:.4} {z:.4} 4 3.00 3.18 0.0600005 4 -6.00 -5.73 0.09")
        } else {
            small_header_row(51, x, z)
        }
    });
    IonTableGrid::from_data_dir(&near_dir, "ion", "")
        .expect("5e-7 grid offset is within tiny");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_cache_entry_does_not_bypass_header_checks() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_hdr_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let cache_v1 = root.join("cache").join("v1");

    let ok_dir = root.join("ok");
    write_synthetic_ion_tables(&ok_dir, |_, x, z| small_header_row(51, x, z));
    let grid = IonTableGrid::from_data_dir(&ok_dir, "ion", "")
        .expect("valid synthetic headers load");

    // A directory whose first header carries a version below
    // `min_version`, with a well-formed cache entry already present for
    // its hash (as code without header checks would have written).
    let bad_dir = root.join("bad");
    write_synthetic_ion_tables(&bad_dir, |_, x, z| small_header_row(48, x, z));
    let bad_sha =
        compute_ion_dir_sha256(&bad_dir, "ion", "").expect("hash bad dir");
    let cache_path = ion_cache_path(&cache_v1, &bad_sha);
    write_verified_cache_atomic(
        &cache_path,
        ION_CACHE_BUILDER_VERSION,
        ION_CACHE_MAGIC,
        &bad_sha,
        &grid.encode_cache_payload().expect("encode payload"),
    )
    .expect("plant cache entry");
    assert!(cache_path.is_file());

    let err =
        IonTableGrid::load_or_verify_cache_in(Some(&bad_dir), Some(&cache_v1))
            .expect_err(
                "stale header must be rejected despite the cache entry",
            );
    assert!(
        matches!(err, IonError::TableParse { .. }),
        "expected IonError::TableParse, got {err:?}"
    );

    // A valid directory still loads through its cache entry.
    let g1 =
        IonTableGrid::load_or_verify_cache_in(Some(&ok_dir), Some(&cache_v1))
            .expect("build and cache valid dir");
    let g2 =
        IonTableGrid::load_or_verify_cache_in(Some(&ok_dir), Some(&cache_v1))
            .expect("reload valid dir from cache");
    assert_eq!(g1.num_log_qs, g2.num_log_qs);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_from_data_dir_rejects_bad_headers_naming_file_and_field() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_headers_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);

    // All tables stale (version < min_version = 49) fails on ion_00z00x.
    let stale_dir = root.join("stale");
    write_synthetic_ion_tables(&stale_dir, |_, x, z| {
        small_header_row(48, x, z)
    });
    let (p, d) = table_parse_detail(
        &IonTableGrid::from_data_dir(&stale_dir, "ion", "")
            .expect_err("stale version must fail"),
    );
    assert!(p.ends_with("ion_00z00x.data"), "got {p}");
    assert!(d.contains("version = 48"), "got {d}");

    let cases = [
        (
            "ion_04z20x.data",
            "50 0.2000 0.0400 4 3.00 3.18 0.06 4 -6.00 -5.73 0.09",
            "version = 50",
        ),
        (
            "ion_02z40x.data",
            "51 0.6000 0.0200 4 3.00 3.18 0.06 4 -6.00 -5.73 0.09",
            "field X = 0.6",
        ),
        (
            "ion_20z60x.data",
            "51 0.6000 0.0200 4 3.00 3.18 0.06 4 -6.00 -5.73 0.09",
            "field Z = 0.02",
        ),
        (
            "ion_00z20x.data",
            "51 0.2000 0.0000 5 3.00 3.24 0.06 4 -6.00 -5.73 0.09",
            "field num_logTs = 5",
        ),
        (
            "ion_00z40x.data",
            "51 0.4000 0.0000 4 3.01 3.18 0.06 4 -6.00 -5.73 0.09",
            "field logT_min = 3.01",
        ),
        (
            "ion_20z60x.data",
            "51 0.6000 0.2000 4 3.00 3.18002 0.06 4 -6.00 -5.73 0.09",
            "field logT_max = 3.18002",
        ),
        (
            "ion_02z20x.data",
            "51 0.2000 0.0200 4 3.00 3.18 0.07 4 -6.00 -5.73 0.09",
            "field del_logT = 0.07",
        ),
        (
            "ion_00z80x.data",
            "51 0.8000 0.0000 4 3.00 3.18 0.06 5 -6.00 -5.64 0.09",
            "field num_logQs = 5",
        ),
        (
            "ion_04z40x.data",
            "51 0.4000 0.0400 4 3.00 3.18 0.06 4 -5.99 -5.73 0.09",
            "field logQ_min = -5.99",
        ),
        (
            "ion_100z00x.data",
            "51 0.0000 1.0000 4 3.00 3.18 0.06 4 -6.00 -5.70 0.09",
            "field logQ_max = -5.7",
        ),
        (
            "ion_20z80x.data",
            "51 0.8000 0.2000 4 3.00 3.18 0.06 4 -6.00 -5.73 0.08",
            "field del_logQ = 0.08",
        ),
    ];
    for (i, (file, row, needle)) in cases.iter().enumerate() {
        assert_bad_header_case(
            &root.join(format!("bad_{i}")),
            file,
            row,
            needle,
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_ion_ascii_allows_nan_header_and_rejects_nonfinite_axes_at_eval() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_nan_hdr_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("mkdir");

    // Upstream `Load1_ion_Table` (`ion_tables_load.f90:258-288`) compares
    // header fields via `abs(X - X_in) > tiny`, which is `false` for `NaN`, so
    // `NaN` in `logT_max` passes header checks without load-time `#43` error.
    let single_nan_dir = root.join("single_nan_hdr");
    write_synthetic_ion_tables(&single_nan_dir, |name, x, z| {
        if name == "ion_04z60x.data" {
            "51 0.6000 0.0400 4 3.00 NaN 0.06 4 -6.00 -5.73 0.09".to_string()
        } else {
            small_header_row(51, x, z)
        }
    });
    assert!(
        IonTableGrid::from_data_dir(&single_nan_dir, "ion", "").is_ok(),
        "NaN in single table logT_max must pass matching abs(...) > tiny"
    );

    // When tables share a non-finite `logT_min` (`NaN`), loading succeeds
    // (zeroing non-finite fitted splines), and `#43` (`#1242`) rejects at eval
    // before `locate_axis` derives an integer cell index from `NaN`.
    let shared_nan_dir = root.join("shared_nan_min");
    write_synthetic_ion_tables(&shared_nan_dir, |_name, x, z| {
        format!("51 {x:.4} {z:.4} 4 NaN 3.18 0.06 4 -6.00 -5.73 0.09")
    });
    let grid = IonTableGrid::from_data_dir(&shared_nan_dir, "ion", "")
        .expect("NaN logT_min header passes load matching upstream");
    assert!(matches!(
        grid.eval(0.02, 0.70, None, Some(-5.8), None, Some(3.1)),
        Err(IonError::InvalidInput { .. })
    ));
    assert!(matches!(
        grid.eval_zones(&[0.02], &[0.70], &[-5.8], &[3.1]),
        Err(IonError::InvalidInput { .. })
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_build_table_splines_zeros_non_finite_coefficients_matching_upstream() {
    let log_qs = [-6.0_f64, -5.9, -5.8, -5.7];
    let log_ts = [3.0_f64, 3.1, 3.2, 3.3];
    let mut raw = vec![vec![0.0_f64; 16]; NUM_ION_VALS];
    // Choose finite vertex values whose first-pass f_xx (~1e307) stays
    // finite while the second-pass cross-derivative f_xxyy (~1e309)
    // overflows to +/-Inf inside interp_mkbicub_db.
    raw[0][0] = 1.0e305;
    raw[0][1] = -1.0e305;
    // Confirm raw interp_mkbicub_db actually produces non-finite derivative
    // terms on this grid, then verify build_table_splines zeroes them per
    // Check_ion_Interpolation_Data (ionization/private/ion_tables_load.f90:362-382).
    let (raw_c, _, _) = interp_mkbicub_db(
        &log_qs,
        &log_ts,
        &raw[0],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
    )
    .expect("bicubic fit returns array with overflowed derivative terms");
    let bad_indices: Vec<usize> = raw_c
        .iter()
        .flatten()
        .enumerate()
        .filter_map(|(idx, &val)| is_bad(val).then_some(idx))
        .collect();
    assert!(
        !bad_indices.is_empty(),
        "test input must trigger non-finite spline derivatives"
    );

    let coeffs = build_table_splines(&log_qs, &log_ts, &raw).expect(
        "upstream Check_ion_Interpolation_Data zeroes non-finite entries",
    );
    assert!(
        coeffs[0].iter().all(|&v| !is_bad(v)),
        "all output spline coefficients must be finite"
    );
    for idx in bad_indices {
        assert_eq!(
            coeffs[0][idx], 0.0,
            "non-finite spline entry at idx={idx} must be replaced with 0.0"
        );
    }
}

#[test]
fn test_parse_ion_ascii_table_accepts_non_finite_and_zeros_post_fit() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_nonfinite_tok_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("mkdir");

    let hdr = IonAsciiHeader {
        version: 51,
        x: 0.70,
        z: 0.02,
        num_log_ts: 4,
        log_t_min: 3.00,
        log_t_max: 3.18,
        del_log_t: 0.06,
        num_log_qs: 4,
        log_q_min: -6.00,
        log_q_max: -5.73,
        del_log_q: 0.09,
    };

    for tok in ["NaN", "Inf", "-Inf", "Infinity"] {
        let p = root.join(format!("ion_nonfinite_{tok}.data"));
        let mut out = String::from("version X Z ...\n");
        let _ =
            writeln!(out, "{}", small_header_row(hdr.version, hdr.x, hdr.z));
        out.push('\n');
        for iq in 0..4_u32 {
            out.push_str("\n      logQ\n\n logT vals\n");
            for jt in 0..4_u32 {
                let _ = write!(out, "{:.2}", 3.0 + 0.06 * f64::from(jt));
                for v in 0..NUM_ION_VALS {
                    if iq == 2 && jt == 1 && v == 0 {
                        let _ = write!(out, " {tok}");
                    } else {
                        let v_u32 = u32::try_from(v).unwrap_or(0);
                        let val = 0.25
                            + 0.011 * f64::from(iq * iq)
                            + 0.007 * f64::from(jt)
                            + 0.001 * f64::from(v_u32);
                        let _ = write!(out, " {val:.3}");
                    }
                }
                out.push('\n');
            }
            if iq + 1 < 4 {
                out.push_str("\n\n");
            }
        }
        fs::write(&p, out).expect("write ion ascii");

        let coeffs = parse_ion_ascii_table(&p, &hdr)
            .unwrap_or_else(|e| panic!("tok '{tok}' must parse cleanly: {e}"));
        assert!(
            coeffs.iter().flatten().all(|&c| !is_bad(c)),
            "Check_ion_Interpolation_Data must zero all is_bad entries"
        );
        // Cell `(iq=2, jt=1)` -> flat cell `2*4 + 1 = 9`: all 4 slots zeroed.
        assert_eq!(&coeffs[0][9 * 4..9 * 4 + 4], &[0.0; 4]);
        // Tridiagonal solve propagated NaN/Inf to `f_xxyy` at `(0, 0)` before zeroing.
        assert_eq!(coeffs[0][3], 0.0);
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_fe56_he4_from_grid_leaves_non_finite_unzeroed() {
    use crate::fe56_he4::Fe56He4Table;

    let log_ne = vec![10.0, 11.0, 12.0, 13.0];
    let log_t = vec![5.0, 5.5, 6.0, 6.5];
    let mut z_flat = vec![20.0_f64; 16];
    z_flat[2 * 4 + 1] = f64::NAN;

    let tbl = Fe56He4Table::from_grid(log_ne, log_t.clone(), &z_flat)
        .expect("Fe56_He4 has no Check_* and must preserve IEEE NaN");
    assert!(tbl.coeffs[2 * 4 + 1][0].is_nan());
    assert!(tbl.coeffs[0][3].is_nan());

    // `splinck_db` matches `bicub_db.f:3086-3093` (passing NaN axis at fit).
    // `herm2xy_db` range-checks only `x(1)` and `x(nx)` (`bicub_db.f:2092-2124`)
    // and MESA has no finiteness check on interior knots, so the evaluation
    // returns `Ok` (here carrying the NaN datum through); the former
    // `Fe56He4Table::eval` guard against a non-finite axis (`#43`) was a
    // departure and is removed.
    let bad_grid = vec![10.0, f64::NAN, 12.0, 13.0];
    let bad_tbl = Fe56He4Table::from_grid(bad_grid, log_t, &z_flat)
        .expect("from_grid allows NaN axis via splinck_db");
    assert!(bad_tbl.eval(11.5, 5.5).is_ok());
}
