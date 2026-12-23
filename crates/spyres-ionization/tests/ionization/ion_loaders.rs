// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for `ion_tables_load.f90`, `mod_ionization.f90`
//! (`Fe56He4Table::from_data_dir`), Fortran sequential `.bin` cache
//! (`read_ion_cache`), and `ionization_init` in `spyres-ionization`.

use spyres_ionization::{
    check_for_error_in_ion_data, check_ion_interpolation_data,
    do_read_ion_tables, get_ion_table_filenames, init_ion_tables,
    ion_read_sizes, ion_table_filename, ionization_init, load1_ion_table,
    load_fe56_he4_table_summary, load_ion_table, open_fe56_he4_file,
    read_ion_cache, read_one_ion_table, request_user_to_reinstall,
    Fe56He4Table, IonAsciiHeader, IonError, ION_XS, ION_ZS, LOG_NE_FE56_HE4,
    LOG_T_FE56_HE4, NUM_ION_VALS, NUM_ION_XS_FOR_Z, NUM_ION_ZS,
    NUM_LOG_NE_FE56_HE4, NUM_LOG_T_FE56_HE4,
};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn write_synthetic_ion_file(
    path: &Path,
    version: i64,
    x: f64,
    z: f64,
    nq: u32,
    nt: u32,
    corrupt_body: bool,
) {
    let min_log_q = -10.0_f64;
    let del_q = 1.0_f64;
    let max_log_q = min_log_q + f64::from(nq - 1) * del_q;
    let min_log_t = 2.1_f64;
    let del_t = 0.2_f64;
    let max_log_t = min_log_t + f64::from(nt - 1) * del_t;

    let mut s = format!(
        "version X Z num_logTs logT_min logT_max del_logT num_logQs logQ_min logQ_max del_logQ\n\
         {version} {x:.4} {z:.4} {nt} {min_log_t:.4} {max_log_t:.4} {del_t:.4} {nq} {min_log_q:.4} {max_log_q:.4} {del_q:.4}\n\n"
    );
    for iq in 0..nq {
        let log_q = min_log_q + f64::from(iq) * del_q;
        let _ =
            writeln!(s, "logQ = logRho - 2*logT + 12\n{log_q:.6}\n\nlogT cols");
        for jt in 0..nt {
            if corrupt_body && iq == 0 && jt == 1 {
                s.push_str("BAD_TOKEN\n");
                continue;
            }
            let log_t = min_log_t + f64::from(jt) * del_t;
            let _ = write!(s, "{log_t:.4}");
            for v in 0..NUM_ION_VALS {
                let vf = f64::from(u32::try_from(v).unwrap());
                let val = 0.1 * vf + 0.05 * log_q + 0.2 * log_t + x + z;
                let _ = write!(s, " {val:.6}");
            }
            s.push('\n');
        }
        if iq + 1 < nq {
            s.push_str("\n\n");
        }
    }
    fs::write(path, s).expect("write synthetic ion table");
}

fn write_synthetic_fe56_dir(dir: &Path) {
    let lne: String = LOG_NE_FE56_HE4
        .iter()
        .map(|v| format!("{v:.10E}"))
        .collect::<Vec<_>>()
        .join("\n");
    let lt: String = LOG_T_FE56_HE4
        .iter()
        .map(|v| format!("{v:.10E}"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(dir.join("log_ne_fe56_he4.data"), format!("{lne}\n"))
        .expect("write log_ne");
    fs::write(dir.join("logT_fe56_he4.data"), format!("{lt}\n"))
        .expect("write logT");

    let mut z_lines = String::new();
    for iy in 0..NUM_LOG_T_FE56_HE4 {
        let fy = f64::from(u32::try_from(iy).unwrap());
        for ix in 0..NUM_LOG_NE_FE56_HE4 {
            let fx = f64::from(u32::try_from(ix).unwrap());
            let v = 10.0 + 0.02 * fx + 0.1 * fy;
            let _ = write!(z_lines, " {v:.10E}");
        }
        z_lines.push('\n');
    }
    fs::write(dir.join("z_fe56_he4.data"), z_lines).expect("write z_fe56");
}

#[test]
fn test_ionization_init_and_fortran_bin_cache_roundtrip() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_ion_init_{}", std::process::id()));
    let cache_dir = dir.join("custom_cache");
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean stale dir");
    }
    fs::create_dir_all(&dir).expect("mkdir");

    let z1_suffix = "_CO_1";
    for (iz, &z) in ION_ZS.iter().enumerate() {
        for &x in ION_XS.iter().take(NUM_ION_XS_FOR_Z[iz]) {
            let p = ion_table_filename(&dir, "ion", z1_suffix, z, x);
            write_synthetic_ion_file(&p, 51, x, z, 4, 4, false);
        }
    }
    write_synthetic_fe56_dir(&dir);

    let cold = ionization_init(&dir, "ion", z1_suffix, Some(&cache_dir), true)
        .expect("ionization_init cold load");
    let ev = cold
        .ion_grid
        .eval(0.02, 0.4, None, Some(-8.0), None, Some(2.5))
        .expect("eval from initialized grid");
    assert!(ev[0].is_finite());
    assert!(cold.fe56_he4.eval(26.0, 7.0).is_ok());

    for (iz, &z) in ION_ZS.iter().enumerate() {
        for &x in ION_XS.iter().take(NUM_ION_XS_FOR_Z[iz]) {
            let (dp, cp) = get_ion_table_filenames(
                &dir, &cache_dir, "ion", z1_suffix, z, x,
            );
            assert!(cp.is_file(), "expected Fortran cache {}", cp.display());
            write_synthetic_ion_file(&dp, 51, x, z, 4, 4, true);
        }
    }

    let warm = ionization_init(&dir, "ion", z1_suffix, Some(&cache_dir), true)
        .expect("ionization_init warm .bin cache hit");
    for iz in 0..NUM_ION_ZS {
        for ix in 0..ION_XS.len() {
            for v in 0..NUM_ION_VALS {
                for (a, b) in cold.ion_grid.coeffs[iz][ix][v]
                    .iter()
                    .zip(&warm.ion_grid.coeffs[iz][ix][v])
                {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    fs::remove_dir_all(&dir).expect("cleanup synthetic ion dir");
}

#[test]
fn test_ion_loader_helpers_and_validation_checks() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_ion_helpers_{}", std::process::id()));
    let cache_dir = dir.join("custom_cache");
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean stale dir");
    }
    fs::create_dir_all(&dir).expect("mkdir");

    let z1_suffix = "_CO_1";
    for (iz, &z) in ION_ZS.iter().enumerate() {
        for &x in ION_XS.iter().take(NUM_ION_XS_FOR_Z[iz]) {
            let p = ion_table_filename(&dir, "ion", z1_suffix, z, x);
            write_synthetic_ion_file(&p, 51, x, z, 4, 4, false);
        }
    }
    write_synthetic_fe56_dir(&dir);

    let cfg = init_ion_tables(&dir, "ion", z1_suffix, Some(&cache_dir), true)
        .expect("init_ion_tables");
    let tbl_one = read_one_ion_table(&cfg, 0, 0).expect("read_one");
    assert_eq!(tbl_one.len(), NUM_ION_VALS);
    let _ = do_read_ion_tables(&cfg).expect("do_read");
    let _ = load_ion_table(&cfg).expect("load_ion_table");

    let (p0, c0) =
        get_ion_table_filenames(&dir, &cache_dir, "ion", z1_suffix, 0.0, 0.0);
    let ref_hdr = ion_read_sizes(&dir, "ion", z1_suffix).expect("read sizes");
    assert!(read_ion_cache(0.2, 0.0, &ref_hdr, &c0).is_err());

    let mut dirty = vec![vec![1.0, f64::NAN, f64::INFINITY, -2.0]];
    check_ion_interpolation_data(&mut dirty);
    assert_eq!(dirty[0], vec![1.0, 0.0, 0.0, -2.0]);

    assert!(matches!(
        request_user_to_reinstall(&p0, 48),
        IonError::TableParse { .. }
    ));
    let io_err = check_for_error_in_ion_data(
        &std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        &p0,
    );
    assert!(matches!(io_err, IonError::Io(_)));

    assert!(matches!(
        open_fe56_he4_file(&dir.join("missing.data")),
        Err(IonError::Io(_))
    ));
    let fe_sum = load_fe56_he4_table_summary(
        &dir.join("log_ne_fe56_he4.data"),
        &dir.join("logT_fe56_he4.data"),
        &dir.join("z_fe56_he4.data"),
    )
    .expect("load_fe56_he4_table_summary");
    assert_eq!(fe_sum.log_ne.len(), NUM_LOG_NE_FE56_HE4);
    assert_eq!(fe_sum.log_t.len(), NUM_LOG_T_FE56_HE4);
    assert_eq!(
        fe_sum.z_flat.len(),
        NUM_LOG_NE_FE56_HE4 * NUM_LOG_T_FE56_HE4
    );

    write_synthetic_ion_file(&p0, 48, 0.0, 0.0, 4, 4, false);
    assert!(matches!(
        ion_read_sizes(&dir, "ion", z1_suffix),
        Err(IonError::TableParse { .. })
    ));

    fs::remove_dir_all(&dir).expect("cleanup synthetic helper dir");
}

#[test]
#[ignore = "#2190: needs full MESA data/ionization_data/ion_00z00x.data absent from CI mesa_test_inputs bundle"]
fn test_read_upstream_fortran_cache_and_fe56_when_mesa_dir_present() {
    let mesa_dir = std::env::var_os("MESA_DIR").expect(
        "set MESA_DIR to a full MESA tree containing \
         data/ionization_data/ion_00z00x.data",
    );
    let ion_data_dir =
        PathBuf::from(mesa_dir).join("data").join("ionization_data");
    assert!(
        ion_data_dir.join("ion_00z00x.data").is_file(),
        "missing full MESA file `{}`",
        ion_data_dir.join("ion_00z00x.data").display()
    );

    let fe56 = Fe56He4Table::from_data_dir(&ion_data_dir)
        .expect("Fe56He4Table::from_data_dir");
    let builtin_fe = Fe56He4Table::builtin();
    // Off-knot test points from ionization/test/src/test_ionization_support.f90:75-77.
    for (log_ne, log_t) in [(30.5_f64, 7.9_f64), (26.0, 7.0), (24.5, 6.1)] {
        let v_dir = fe56.eval(log_ne, log_t).expect("eval from_data_dir");
        let v_bin = builtin_fe.eval(log_ne, log_t).expect("eval builtin");
        assert_eq!(
            v_dir.to_bits(),
            v_bin.to_bits(),
            "fe56 ({log_ne}, {log_t}) raw={v_dir:?} builtin={v_bin:?}"
        );
    }

    let bin_file = ion_data_dir.join("cache").join("ion_00z00x.bin");
    if bin_file.is_file() {
        let hdr = ion_read_sizes(&ion_data_dir, "ion", "")
            .expect("ion_read_sizes mesa");
        let cached =
            read_ion_cache(0.0, 0.0, &hdr, &bin_file).expect("read_ion_cache");
        let ascii = load1_ion_table(
            0.0,
            0.0,
            &hdr,
            &ion_data_dir.join("ion_00z00x.data"),
            None,
            false,
        )
        .expect("load1_ion_table ascii");
        for v in 0..NUM_ION_VALS {
            for (c_val, a_val) in cached[v].iter().zip(&ascii[v]) {
                assert!((c_val - a_val).abs() < 1.0e-11);
            }
        }
    }
    let _ = IonAsciiHeader {
        version: 51,
        x: 0.0,
        z: 0.0,
        num_log_ts: 2,
        log_t_min: 0.0,
        log_t_max: 1.0,
        del_log_t: 1.0,
        num_log_qs: 2,
        log_q_min: 0.0,
        log_q_max: 1.0,
        del_log_q: 1.0,
    };
}
