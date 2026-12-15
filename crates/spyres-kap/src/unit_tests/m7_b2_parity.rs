// SPDX-License-Identifier: GPL-3.0-or-later
//! Focused parity unit tests for M7 PR-b2 (`load_kap`, `load_co_kap`,
//! `op_common` SIMD NaN reduction `#922`/`#1386`, and `#1387` bounds checks).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cache_write::{
    prepare_kap_co_x_table, prepare_kap_x_table, read_kap_co_x_table_ascii,
    read_kap_co_x_table_cache, read_kap_x_table_ascii, read_kap_x_table_cache,
    write_kap_co_x_table_cache, write_kap_x_table_cache,
};
use crate::loader::{
    check_interpolation_data, find_in_dxs, find_next_dxc_table,
    find_next_dxo_table, get_dx_lookup, KapCoSubTable, KapCoXTable, KapXTable,
};
use crate::loader_ascii::{
    create_co_fname, create_fname, get_co_filenames, get_filenames,
};
use crate::op_mono::hu::{f_max_mesa_f32, f_min_mesa_f32, findne};
use crate::op_mono::op4stars::{idx3, Op4Stars, IPE};
use crate::op_mono::OpMonoError;
use crate::types::KapError;
use std::sync::OnceLock;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn synthetic_fixed_ascii(form: i32, version: i32, x: f64, z: f64) -> String {
    let rs = [-8.0, -7.0, -6.0, -5.0];
    let ts = [3.75, 4.00, 4.30, 4.50]; // non-uniform -> ili_logTs == 2 in MESA cache
    let mut s = String::new();
    writeln!(s, "fixed metal distribution -- synthetic test table").unwrap();
    writeln!(
        s,
        "    form     version        X           Z          logRs    \
         logR_min    logR_max       logTs    logT_min    logT_max"
    )
    .unwrap();
    writeln!(
        s,
        "{form:8}  {version:10}  {x:10.6}  {z:10.6}  {:10}  {:10.6}  {:10.6}  \
         {:10}  {:10.6}  {:10.6}",
        rs.len(),
        rs[0],
        rs[rs.len() - 1],
        ts.len(),
        ts[0],
        ts[ts.len() - 1],
    )
    .unwrap();
    writeln!(s).unwrap();
    writeln!(s, "   logT                       logR").unwrap();
    let _ = write!(s, "        ");
    for r in rs {
        let _ = write!(s, "  {r:7.3}");
    }
    writeln!(s).unwrap();
    writeln!(s).unwrap();
    for (jt, t) in ts.iter().enumerate() {
        let _ = write!(s, "  {t:6.3}");
        for (ir, r) in rs.iter().enumerate() {
            let v = -1.2
                + 0.15 * (*r + 8.0)
                + 0.25 * (jt as f64)
                + 0.01 * (ir as f64);
            let _ = write!(s, "  {v:7.3}");
        }
        writeln!(s).unwrap();
    }
    s
}

fn synthetic_co_ascii(
    form: i32,
    version: i32,
    x: f64,
    z: f64,
    zfrac: [f64; 4],
    num_tables_override: Option<usize>,
) -> String {
    let rs = [-8.0, -7.0, -6.0, -5.0];
    let ts = [3.75, 4.00, 4.30, 4.50]; // non-uniform -> ili_logTs == 2 in MESA cache
                                       // (table_num, dxc, dxo)
    let subspecs = [
        (1_i32, 0.01, 0.00),
        (2_i32, 0.00, 0.00),
        (3_i32, 0.00, 0.01),
    ];
    let ntab = num_tables_override.unwrap_or(subspecs.len());
    let mut s = String::new();
    writeln!(s, "C/O enriched -- synthetic test table").unwrap();
    writeln!(s, "    form   version   Tables   X   Zbase  Zfrac_C Zfrac_N Zfrac_O Zfrac_Ne  logRs min max logTs min max").unwrap();
    writeln!(
        s,
        "{form:8} {version:8} {ntab:8} {x:10.6} {z:10.6} {:.6} {:.6} {:.6} {:.6} {} {:.2} {:.2} {} {:.2} {:.2}",
        zfrac[0],
        zfrac[1],
        zfrac[2],
        zfrac[3],
        rs.len(),
        rs[0],
        rs[rs.len() - 1],
        ts.len(),
        ts[0],
        ts[ts.len() - 1],
    )
    .unwrap();
    writeln!(s).unwrap();
    writeln!(s, "  1 tables with dXC > dXO").unwrap();
    writeln!(
        s,
        "------------------------------------------------------------"
    )
    .unwrap();
    writeln!(s).unwrap();
    for (num, dxc, dxo) in subspecs {
        let y = 1.0 - (x + z + dxc + dxo);
        writeln!(s, "     Table   X   Y   Zbase  dXC  dXO").unwrap();
        writeln!(s, "{num:8} {x:.4} {y:.4} {z:.4} {dxc:.4} {dxo:.4}").unwrap();
        writeln!(s).unwrap();
        writeln!(s, "   logT   logR").unwrap();
        let _ = write!(s, "        ");
        for r in rs {
            let _ = write!(s, "  {r:7.3}");
        }
        writeln!(s).unwrap();
        writeln!(s).unwrap();
        for (jt, t) in ts.iter().enumerate() {
            let _ = write!(s, "  {t:6.3}");
            for (ir, r) in rs.iter().enumerate() {
                let v = -0.8
                    + 0.1 * (*r + 8.0)
                    + 0.2 * (jt as f64)
                    + 0.02 * (ir as f64)
                    + 0.5 * dxc
                    + 0.3 * dxo;
                let _ = write!(s, "  {v:7.3}");
            }
            writeln!(s).unwrap();
        }
        writeln!(s).unwrap();
    }
    s
}

#[test]
fn hu_findne_simd_nan_reduction_matches_libkap_0ulp_922() {
    // Direct libkap.a (`op_common.o:0x1400-0x1432`) SIMD maxps/minps lane order:
    // min/max of [r3, r1] and [r2, r0], then -1000.0 / 1000.0.
    let simd_flrmin = |r: [f32; 4]| -> f32 {
        f_max_mesa_f32(
            f_max_mesa_f32(
                f_max_mesa_f32(r[3], r[1]),
                f_max_mesa_f32(r[2], r[0]),
            ),
            -1000.0_f32,
        )
    };
    let simd_flrmax = |s: [f32; 4]| -> f32 {
        f_min_mesa_f32(
            f_min_mesa_f32(
                f_min_mesa_f32(s[3], s[1]),
                f_min_mesa_f32(s[2], s[0]),
            ),
            1000.0_f32,
        )
    };

    // Oracles verified directly against hardware x86 SSE instructions from
    // libkap.a (`op_common.o:0x1400-0x1432`) across all four NaN lanes in [1,2,3,4].
    assert_eq!(
        simd_flrmin([f32::NAN, 2.0, 3.0, 4.0]).to_bits(),
        0xC47A_0000
    );
    assert_eq!(
        simd_flrmin([1.0, f32::NAN, 3.0, 4.0]).to_bits(),
        0x4040_0000
    );
    assert_eq!(
        simd_flrmin([1.0, 2.0, f32::NAN, 4.0]).to_bits(),
        0x4080_0000
    );
    assert_eq!(
        simd_flrmin([1.0, 2.0, 3.0, f32::NAN]).to_bits(),
        0x4040_0000
    );

    assert_eq!(
        simd_flrmax([f32::NAN, 2.0, 3.0, 4.0]).to_bits(),
        0x447A_0000
    );
    assert_eq!(
        simd_flrmax([1.0, f32::NAN, 3.0, 4.0]).to_bits(),
        0x3F80_0000
    );
    assert_eq!(
        simd_flrmax([1.0, 2.0, f32::NAN, 4.0]).to_bits(),
        0x3F80_0000
    );
    assert_eq!(
        simd_flrmax([1.0, 2.0, 3.0, f32::NAN]).to_bits(),
        0x3F80_0000
    );

    // Exercise actual `hu::findne` with NaN injected into row i=1 (`r[1]`/`s[1]`):
    // jh = 24..=27 for ilab = [198, 200, 202, 204] -> jne = 48..=54.
    let mut epatom = vec![0.0_f32; IPE * 91 * 25];
    let ite1 = 140;
    let ilab = [198, 200, 202, 204];
    let mut jn1 = vec![48_i32; 91];
    let mut jn2 = vec![54_i32; 91];
    let rs = [0.5_f32, 0.25_f32, 0.125_f32, 0.0625_f32];
    for (i, &lb) in ilab.iter().enumerate() {
        let itt = ((lb - ite1) / 2 + 1) as usize;
        jn1[itt - 1] = 48;
        jn2[itt - 1] = 54;
        for jnn in 1..=4 {
            let val = if i == 1 {
                f32::NAN
            } else {
                rs[i] * (jnn as f32)
            };
            epatom[idx3(1, itt, jnn)] = val;
        }
    }
    let d = Op4Stars {
        path: PathBuf::new(),
        ntotv: 0,
        dv: 0.0,
        dv1: 0.0,
        umesh: Vec::new(),
        semesh: Vec::new(),
        cu: Vec::new(),
        aa: Vec::new(),
        bb: Vec::new(),
        cin: Vec::new(),
        itot: 0,
        cnn: 0,
        ite1,
        ite2: 320,
        ite3: 2,
        jne3: 0,
        ntotp: 0,
        nc: 0,
        nf: 0,
        jn1,
        jn2,
        int: Vec::new(),
        umin: 0.0,
        umax: 0.0,
        epatom,
        oplnck: Vec::new(),
        ne1p: Vec::new(),
        ne2p: Vec::new(),
        fionp: Vec::new(),
        np: Vec::new(),
        kp1: Vec::new(),
        kp2: Vec::new(),
        kp3: Vec::new(),
        npp: Vec::new(),
        yy2: Vec::new(),
        nx: Vec::new(),
        yx: Vec::new(),
    };
    let mut fa = [0.0_f32; IPE];
    fa[0] = 1.0;
    let mut nkz = [0_usize; IPE];
    nkz[0] = 1;
    // Out-of-range flrho triggers findne range check including computed flrmin/flrmax.
    let err = findne(&d, &ilab, &fa, 1, &nkz, 24, 27, -2000.0, 5.0, 0.0, 0.0)
        .err()
        .expect("out-of-range logRho should return Err(Ierr(101, _))");
    match err {
        OpMonoError::Ierr(101, msg) => {
            // r[0] > r[2] > r[3]; r[1]=NaN -> max(max(r3, NaN), max(r2, r0)) = max(r2, r0) = r0
            // whereas naive f32::max would swallow NaN into r[0]/r[2]/r[3].
            assert!(
                !msg.contains("outside NaN") && !msg.contains("to NaN"),
                "r[1]=NaN must yield finite bounds from non-NaN lanes, got: {msg}"
            );
            assert!(
                !msg.contains("-1000 to"),
                "r[1]=NaN should use non-NaN min/max rather than -1000 sentinel: {msg}"
            );
        }
        other => panic!("unexpected findne error: {other:?}"),
    }
}

#[test]
fn filenames_and_co_lookup_helpers_match_mesa_704() {
    let (f, c) = create_fname("gs98", false, 0.7, 0.02).unwrap();
    assert_eq!(f, "gs98_z0.02_x0.7.data");
    assert_eq!(c, "gs98_z0.02_x0.7.bin");

    let (lf, lc) = create_fname("lowT_Freedman11", true, 0.7, 0.02).unwrap();
    assert_eq!(lf, "lowT_Freedman11_z0.02.data");
    assert_eq!(lc, "lowT_Freedman11_z0.02.bin");

    let (zf, zc) = create_fname("gs98", false, -0.0, 0.0).unwrap();
    assert_eq!(zf, "gs98_z0.0_x0.0.data");
    assert_eq!(zc, "gs98_z0.0_x0.0.bin");

    let (fname, p_data, p_cache, p_tmp) = get_filenames(
        "a09",
        false,
        0.7,
        0.02,
        Path::new("data_dir"),
        Path::new("cache_dir"),
        Path::new("tmp_dir"),
    )
    .unwrap();
    assert_eq!(fname, "a09_z0.02_x0.7.data");
    assert_eq!(p_data, Path::new("data_dir/a09_z0.02_x0.7.data"));
    assert_eq!(p_cache, Path::new("cache_dir/a09_z0.02_x0.7.bin"));
    assert_eq!(p_tmp, Path::new("tmp_dir/a09_z0.02_x0.7.bin"));

    assert_eq!(
        create_co_fname("gn93_co", 0.02, 0.7).unwrap(),
        "gn93_co_z0.02_x0.7"
    );
    let (stem, co_d, co_c, co_t) = get_co_filenames(
        "gn93_co",
        0.02,
        0.7,
        Path::new("d"),
        Path::new("c"),
        Path::new("t"),
    )
    .unwrap();
    assert_eq!(stem, "gn93_co_z0.02_x0.7");
    assert_eq!(co_d, Path::new("d/gn93_co_z0.02_x0.7.data"));
    assert_eq!(co_c, Path::new("c/gn93_co_z0.02_x0.7.bin"));
    assert_eq!(co_t, Path::new("t/gn93_co_z0.02_x0.7.bin"));

    assert_eq!(find_in_dxs(0.0), 1);
    assert_eq!(find_in_dxs(0.01), 2);
    assert_eq!(find_in_dxs(0.03 + 5.0e-7), 3);
    assert_eq!(find_in_dxs(0.03 + 2.0e-6), -1);
    assert_eq!(find_in_dxs(f64::NAN), -1);

    let sub = |dxc: f64, dxo: f64| KapCoSubTable {
        dxc,
        dxo,
        dxc_lookup: get_dx_lookup(dxc, 0.02),
        dxo_lookup: get_dx_lookup(dxo, 0.02),
        raw_grid: None,
        spline: OnceLock::new(),
    };
    let subs = vec![
        sub(0.01, 0.00), // 1: dXC > dXO -> next dXC = i+2 = 2
        sub(0.03, 0.00), // 2: dXC > dXO -> next dXC = i+2 = 3 (none really, tests MESA i+1 rule)
        sub(0.00, 0.00), // 3: diag -> next dXC = 1, next dXO = 4
        sub(0.00, 0.01), // 4: dXC < dXO -> next dXO = i+2 = 5
    ];
    assert_eq!(find_next_dxc_table(&subs, 0), 2);
    assert_eq!(find_next_dxc_table(&subs, 2), 1);
    assert_eq!(find_next_dxc_table(&subs, 3), -1);
    assert_eq!(find_next_dxc_table(&subs, 9), -1);

    assert_eq!(find_next_dxo_table(&subs, 2), 4);
    assert_eq!(find_next_dxo_table(&subs, 3), 5);
    assert_eq!(find_next_dxo_table(&subs, 0), -1);
    assert_eq!(find_next_dxo_table(&subs, 9), -1);

    let mut coeffs = [
        [1.25_f64, f64::NAN, -0.5_f64, f64::INFINITY],
        [f64::NEG_INFINITY, 0.0, 2.5_f64, -3.5_f64],
    ];
    check_interpolation_data(&mut coeffs);
    assert_eq!(coeffs[0][0].to_bits(), 1.25_f64.to_bits());
    assert_eq!(coeffs[0][1].to_bits(), 0.0_f64.to_bits());
    assert_eq!(coeffs[0][2].to_bits(), (-0.5_f64).to_bits());
    assert_eq!(coeffs[0][3].to_bits(), 0.0_f64.to_bits());
    assert_eq!(coeffs[1][0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(coeffs[1][1].to_bits(), 0.0_f64.to_bits());
    assert_eq!(coeffs[1][2].to_bits(), 2.5_f64.to_bits());
    assert_eq!(coeffs[1][3].to_bits(), (-3.5_f64).to_bits());
}

#[test]
fn prepare_fixed_and_co_tables_roundtrip_cache_0ulp_and_validate() {
    let dir = ScratchDir::new("spyres_kap_b2");
    let fixed_ascii_path = dir.path().join("gs98_z0.02_x0.7.data");
    let fixed_cache_path = dir.path().join("gs98_z0.02_x0.7.bin");
    let fixed_tmp_path = dir.path().join("gs98_z0.02_x0.7.bin.tmp");

    let fixed_ascii = synthetic_fixed_ascii(1, 38, 0.7, 0.02);
    fs::write(&fixed_ascii_path, &fixed_ascii).unwrap();

    // read_later = true stores metadata without fitting spline or writing cache
    let lazy = prepare_kap_x_table(
        0.7,
        0.02,
        true,
        &fixed_ascii_path,
        Some(&fixed_cache_path),
        Some(&fixed_tmp_path),
    )
    .unwrap();
    assert_eq!(lazy.log_rs, Vec::<f64>::new());
    assert!(!fixed_cache_path.exists());
    assert!(matches!(lazy.spline_data(), Err(KapError::MissingTable(_))));

    // Full load parses ASCII, fits spline, and writes .bin cache atomically
    let (direct, ver) =
        read_kap_x_table_ascii(&fixed_ascii, 0.7, 0.02).unwrap();
    assert_eq!(ver, 38);
    let prepared = prepare_kap_x_table(
        0.7,
        0.02,
        false,
        &fixed_ascii_path,
        Some(&fixed_cache_path),
        Some(&fixed_tmp_path),
    )
    .unwrap();
    assert!(fixed_cache_path.exists());
    assert!(!fixed_tmp_path.exists());

    let cached_bytes = fs::read(&fixed_cache_path).unwrap();
    let from_cache = read_kap_x_table_cache(
        &cached_bytes,
        0.7,
        0.02,
        Some(38),
        Some((4, 4)),
    )
    .unwrap();
    let (d_c, d_ir, d_it) = direct.spline_data().unwrap();
    let (p_c, p_ir, p_it) = prepared.spline_data().unwrap();
    let (k_c, k_ir, k_it) = from_cache.spline_data().unwrap();
    assert!(d_ir);
    assert!(!d_it); // non-uniform logTs encoded as 2 in MESA cache
    assert_eq!((p_ir, p_it), (d_ir, d_it));
    assert_eq!((k_ir, k_it), (d_ir, d_it));
    for idx in 0..d_c.len() {
        for q in 0..4 {
            assert_eq!(p_c[idx][q].to_bits(), d_c[idx][q].to_bits());
            assert_eq!(k_c[idx][q].to_bits(), d_c[idx][q].to_bits());
        }
    }

    // Corrupt cache falls back cleanly to ASCII and rewrites cache
    fs::write(&fixed_cache_path, b"corrupt_cache").unwrap();
    let recovered = prepare_kap_x_table(
        0.7,
        0.02,
        false,
        &fixed_ascii_path,
        Some(&fixed_cache_path),
        None,
    )
    .unwrap();
    assert_eq!(recovered.spline_data().unwrap().0.len(), d_c.len());

    // Strict header rejections
    assert!(read_kap_x_table_ascii(
        &synthetic_fixed_ascii(1, 36, 0.7, 0.02),
        0.7,
        0.02
    )
    .is_err());
    assert!(read_kap_x_table_ascii(
        &synthetic_fixed_ascii(2, 38, 0.7, 0.02),
        0.7,
        0.02
    )
    .is_err());
    assert!(read_kap_x_table_ascii(&fixed_ascii, 0.65, 0.02).is_err());

    // Type-2 CO roundtrip & validation
    let co_ascii_path = dir.path().join("gn93_co_z0.02_x0.7.data");
    let co_cache_path = dir.path().join("gn93_co_z0.02_x0.7.bin");
    let co_tmp_path = dir.path().join("gn93_co_z0.02_x0.7.bin.tmp");
    let zfrac = [0.173285, 0.053152, 0.482273, 0.098668];
    let co_ascii = synthetic_co_ascii(2, 38, 0.7, 0.02, zfrac, None);
    fs::write(&co_ascii_path, &co_ascii).unwrap();

    let (co_direct, zf_d, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    assert_eq!(co_ver, 38);
    assert_eq!(zf_d, zfrac);
    let (co_prep, zf_p) = prepare_kap_co_x_table(
        0.7,
        0.02,
        false,
        &co_ascii_path,
        Some(&co_cache_path),
        Some(&co_tmp_path),
    )
    .unwrap();
    assert_eq!(zf_p, zfrac);
    assert!(co_cache_path.exists());
    assert!(!co_tmp_path.exists());

    let co_bytes = fs::read(&co_cache_path).unwrap();
    let co_cached = read_kap_co_x_table_cache(
        &co_bytes,
        0.7,
        0.02,
        Some(38),
        Some((4, 4)),
        Some(3),
    )
    .unwrap();
    assert_eq!(co_cached.num_co_tables, co_direct.num_co_tables);
    assert_eq!(co_cached.num_dxc_gt_dxo, co_direct.num_dxc_gt_dxo);
    assert_eq!(co_cached.co_table_numbers, co_direct.co_table_numbers);
    assert_eq!(co_cached.next_dxc_table, co_direct.next_dxc_table);
    assert_eq!(co_cached.next_dxo_table, co_direct.next_dxo_table);
    for (s_c, s_d) in co_cached.co_tables.iter().zip(&co_direct.co_tables) {
        let (sc, sir, sit) = s_c
            .spline_data(&co_cached.log_rs, &co_cached.log_ts)
            .unwrap();
        let (dc, dir_f, dit_f) = s_d
            .spline_data(&co_direct.log_rs, &co_direct.log_ts)
            .unwrap();
        assert_eq!((sir, sit), (dir_f, dit_f));
        for idx in 0..dc.len() {
            for q in 0..4 {
                assert_eq!(sc[idx][q].to_bits(), dc[idx][q].to_bits());
            }
        }
    }
    let _ = co_prep;

    assert!(read_kap_co_x_table_ascii(
        &synthetic_co_ascii(2, 38, 0.7, 0.02, [-0.1, 0.1, 0.1, 0.1], None),
        0.7,
        0.02,
    )
    .is_err());
    assert!(read_kap_co_x_table_ascii(
        &synthetic_co_ascii(2, 38, 0.7, 0.02, zfrac, Some(71)),
        0.7,
        0.02,
    )
    .is_err());

    // #169 / #1387 OOB checks
    let fixed_tables: Vec<KapXTable> = vec![direct];
    let mut dummy = Vec::new();
    let err_x =
        write_kap_x_table_cache(&fixed_tables, 1, &mut dummy, 38, false)
            .unwrap_err();
    assert!(err_x.to_string().contains("#1387"));

    let co_tables: Vec<KapCoXTable> = vec![co_cached];
    let err_co =
        write_kap_co_x_table_cache(&co_tables, 1, &mut dummy, 4, 4, 38)
            .unwrap_err();
    assert!(err_co.to_string().contains("#1387"));
    let err_co_dims =
        write_kap_co_x_table_cache(&co_tables, 0, &mut dummy, 99, 4, 38)
            .unwrap_err();
    assert!(err_co_dims.to_string().contains("#1387"));
}
