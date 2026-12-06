use super::*;
use crate::cms::table::CMS_RAW_BIN_MAGIC;
use crate::tables_4d::table_io::DT_RAW_BIN_MAGIC;

fn reload_verified_dt_slice_streaming(
    cache_file: &Path,
) -> Result<EosDtXzTable, EosError> {
    reload_verified_dt_slice_streaming_with_buf(cache_file, None)
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_eos_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn build_synthetic_dt_raw_bytes(inject_nan: bool) -> Vec<u8> {
    let n_q = 4_usize;
    let n_t = 4_usize;
    let mut out = Vec::with_capacity(84 + n_q * n_t * 16 * 8);
    out.extend_from_slice(DT_RAW_BIN_MAGIC);
    out.extend_from_slice(&51_i32.to_le_bytes());
    out.extend_from_slice(&0.70_f64.to_le_bytes());
    out.extend_from_slice(&0.02_f64.to_le_bytes());
    out.extend_from_slice(&(n_t as u32).to_le_bytes());
    out.extend_from_slice(&4.0_f64.to_le_bytes());
    out.extend_from_slice(&4.3_f64.to_le_bytes());
    out.extend_from_slice(&0.1_f64.to_le_bytes());
    out.extend_from_slice(&(n_q as u32).to_le_bytes());
    out.extend_from_slice(&(-5.0_f64).to_le_bytes());
    out.extend_from_slice(&(-4.4_f64).to_le_bytes());
    out.extend_from_slice(&0.2_f64.to_le_bytes());
    for iq in 0..n_q {
        for jt in 0..n_t {
            for k in 0..16 {
                let val = if inject_nan && iq == 2 && jt == 1 && k == 3 {
                    f64::NAN
                } else {
                    10.0 + 0.05 * (iq as f64)
                        + 0.1 * (jt as f64)
                        + 0.01 * (k as f64)
                };
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    out
}

fn build_synthetic_cms_raw_bytes(inject_inf: bool) -> Vec<u8> {
    let n_t = 4_usize;
    let n_rho = 4_usize;
    let mut out = Vec::with_capacity(76 + n_t * n_rho * 16 * 8);
    out.extend_from_slice(CMS_RAW_BIN_MAGIC);
    out.extend_from_slice(&1_i32.to_le_bytes());
    out.extend_from_slice(&0.70_f64.to_le_bytes());
    out.extend_from_slice(&(n_t as u32).to_le_bytes());
    out.extend_from_slice(&3.0_f64.to_le_bytes());
    out.extend_from_slice(&3.3_f64.to_le_bytes());
    out.extend_from_slice(&0.1_f64.to_le_bytes());
    out.extend_from_slice(&(n_rho as u32).to_le_bytes());
    out.extend_from_slice(&(-4.0_f64).to_le_bytes());
    out.extend_from_slice(&(-3.7_f64).to_le_bytes());
    out.extend_from_slice(&0.1_f64.to_le_bytes());
    for it in 0..n_t {
        for jrho in 0..n_rho {
            for k in 0..16 {
                let val = if inject_inf && it == 1 && jrho == 2 && k == 4 {
                    f64::INFINITY
                } else {
                    5.0 + 0.03 * (it as f64)
                        + 0.07 * (jrho as f64)
                        + 0.01 * (k as f64)
                };
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    out
}

fn build_synthetic_dt_ascii(
    override_vals: Option<(usize, usize, usize, &str)>,
) -> String {
    use std::fmt::Write as _;

    let mut s = String::from(
        "version X Z num_logTs logT_min logT_max del_logT num_logQs logQ_min logQ_max del_logQ\n\
         51 0.70 0.02 4 4.0 4.3 0.1 4 -5.0 -4.4 0.2\n",
    );
    for iq in 0..4_usize {
        let _ = write!(
            s,
            "\nlogQ\n{:.2}\nlogT vals...\n",
            -5.0 + 0.2 * (iq as f64)
        );
        for jt in 0..4_usize {
            let _ = write!(s, "{:.2}", 4.0 + 0.1 * (jt as f64));
            for k in 0..16_usize {
                if let Some((oiq, ojt, ok, tok)) = override_vals {
                    if iq == oiq && jt == ojt && k == ok {
                        s.push(' ');
                        s.push_str(tok);
                        continue;
                    }
                }
                let val = 10.0
                    + 0.05 * (iq as f64)
                    + 0.1 * (jt as f64)
                    + 0.01 * (k as f64);
                let _ = write!(s, " {val:.6}");
            }
            s.push('\n');
        }
    }
    s
}

#[test]
fn test_eosdt_non_finite_raw_and_overflow_apply_check_xeos_post_fit() {
    use crate::tables_4d::spline::{
        validate_4d_grid_header, EosDtVertex, NUM_EOS_TABLE_VALS,
    };
    use crate::types::{I_CHI_RHO, I_LN_FREE_E, I_LN_PGAS};
    use spyres_const::LN10;
    use spyres_utils::is_bad;

    let dir = make_temp_dir("dt_check_xeos");
    let dt_nan = dir.join("nan_dt.raw");
    std::fs::write(&dt_nan, build_synthetic_dt_raw_bytes(true))
        .expect("write nan dt raw");
    let tbl = EosDtXzTable::from_raw_bin(&dt_nan)
        .expect("eosDT raw NaN succeeds with Check_XEoS post-fit zeroing");
    let dense = tbl.dense.as_ref().expect("dense vertices");
    assert!(
        dense.iter().all(|v| v.coeffs.iter().all(|c| !is_bad(*c))),
        "Check_XEoS must zero all is_bad entries"
    );
    // `(iq=2, jt=1, file_col=3 -> I_CHI_RHO)` had `NaN`: all 4 spline slots at (2, 1)
    // and cross-derivative `f_xxyy` at `(0, 0)` (poisoned by `V_SPLINE_db`) must be `0.0`.
    let base = I_CHI_RHO * 4;
    assert_eq!(dense[2 * 4 + 1].coeffs[base..base + 4], [0.0; 4]);
    assert_eq!(dense[0].coeffs[base + 3], 0.0);
    // Unrelated variable `I_LN_PGAS` stays completely intact.
    assert!(dense[2 * 4 + 1].coeffs[I_LN_PGAS * 4] > 20.0);

    // Raw ASCII tokens `"NaN"`, `"Inf"`, `"-Inf"`, `"Infinity"` parse with IOSTAT = 0.
    for tok in ["NaN", "Inf", "-Inf", "Infinity"] {
        let ascii = build_synthetic_dt_ascii(Some((2, 1, 3, tok)));
        let parsed = EosDtXzTable::from_ascii_reader(ascii.as_bytes())
            .unwrap_or_else(|e| panic!("tok '{tok}' must parse cleanly: {e}"));
        let d = parsed.dense.as_ref().expect("dense");
        assert!(d.iter().all(|v| v.coeffs.iter().all(|c| !is_bad(*c))));
        assert_eq!(d[2 * 4 + 1].coeffs[base..base + 4], [0.0; 4]);
    }

    // `file_vals[11]` (`logfree_e`) uses `f_max_mesa(file_vals[11], -4.0) * LN10`
    // matching `eosdt_load_tables.o:0x1a2e` (`maxsd %xmm3(-4.0), %xmm1(x)`):
    // `-Inf` and `NaN` both clamp to `-4.0 * LN10` pre-fit, `-0.0` stays `-0.0`,
    // and `+Inf` propagates through `mkspline` then gets zeroed by `Check_XEoS`.
    for tok in ["-Inf", "NaN"] {
        let ascii = build_synthetic_dt_ascii(Some((1, 2, 11, tok)));
        let tbl = EosDtXzTable::from_ascii_reader(ascii.as_bytes())
            .unwrap_or_else(|e| panic!("{tok} logfree_e failed: {e}"));
        let d = tbl.dense.as_ref().expect("dense");
        assert!(d.iter().all(|v| v.coeffs.iter().all(|c| !is_bad(*c))));
        assert_eq!(
            d[6].coeffs[I_LN_FREE_E * 4].to_bits(),
            (-4.0 * LN10).to_bits(),
            "{tok} logfree_e must clamp to -4.0 * LN10"
        );
    }
    let ascii_nzero = build_synthetic_dt_ascii(Some((1, 2, 11, "-0.0")));
    let t_nzero = EosDtXzTable::from_ascii_reader(ascii_nzero.as_bytes())
        .expect("-0.0 logfree_e");
    assert_eq!(
        t_nzero.dense.as_ref().expect("dense")[6].coeffs[I_LN_FREE_E * 4]
            .to_bits(),
        (-0.0_f64).to_bits()
    );
    let ascii_pzero = build_synthetic_dt_ascii(Some((1, 2, 11, "0.0")));
    let t_pzero = EosDtXzTable::from_ascii_reader(ascii_pzero.as_bytes())
        .expect("+0.0 logfree_e");
    assert_eq!(
        t_pzero.dense.as_ref().expect("dense")[6].coeffs[I_LN_FREE_E * 4]
            .to_bits(),
        0.0_f64.to_bits()
    );
    let ascii_pinf = build_synthetic_dt_ascii(Some((1, 2, 11, "Inf")));
    let t_pinf = EosDtXzTable::from_ascii_reader(ascii_pinf.as_bytes())
        .expect("+Inf logfree_e");
    let d_pinf = t_pinf.dense.as_ref().expect("dense");
    assert!(d_pinf.iter().all(|v| v.coeffs.iter().all(|c| !is_bad(*c))));
    assert_eq!(
        d_pinf[6].coeffs[I_LN_FREE_E * 4..I_LN_FREE_E * 4 + 4],
        [0.0; 4]
    );

    // Finite raw inputs causing `V_SPLINE_db` overflow (`1e305`) also get zeroed post-fit.
    let mut overflow_raw = build_synthetic_dt_raw_bytes(false);
    let off_0 = 84;
    let off_1 = 84 + NUM_EOS_TABLE_VALS * 8;
    overflow_raw[off_0..off_0 + 8].copy_from_slice(&1.0e305_f64.to_le_bytes());
    overflow_raw[off_1..off_1 + 8]
        .copy_from_slice(&(-1.0e305_f64).to_le_bytes());
    let dt_ovf = dir.join("ovf_dt.raw");
    std::fs::write(&dt_ovf, overflow_raw).expect("write ovf dt raw");
    let t_ovf = EosDtXzTable::from_raw_bin(&dt_ovf)
        .expect("finite spline overflow must zero post-fit");
    let d_ovf: &[EosDtVertex] = t_ovf.dense.as_ref().expect("dense");
    assert!(d_ovf.iter().all(|v| v.coeffs.iter().all(|c| !is_bad(*c))));

    // `validate_4d_grid_header` accepts IEEE non-finite composition/grid fields
    // matching upstream load (`eosdt_load_tables.f90`); evaluation-time index
    // derivation (`locate_log_q`, `eval_cms_fixed_x`) enforces `#43`/`#1242` guards.
    assert!(validate_4d_grid_header(
        "test",
        "ieee_hdr",
        f64::NAN,
        0.02,
        4,
        f64::NAN,
        -4.4,
        0.2,
        4,
        4.0,
        4.3,
        0.1,
    )
    .is_ok());
    let mut bad_axis_dt = EosDtXzTable::from_raw_bin(&{
        let p = dir.join("clean_dt_eval.raw");
        std::fs::write(&p, build_synthetic_dt_raw_bytes(false)).expect("clean");
        p
    })
    .expect("clean dt");
    bad_axis_dt.log_q_min = f64::NAN;
    assert!(matches!(
        crate::tables_4d::spline::locate_log_q(&bad_axis_dt, -4.7, true),
        Err(EosError::OffTable { .. })
    ));

    let clean_tbl = EosDtXzTable::from_raw_bin(&{
        let p = dir.join("clean_dt.raw");
        std::fs::write(&p, build_synthetic_dt_raw_bytes(false)).expect("clean");
        p
    })
    .expect("clean dt");
    let mut bad_cache_bytes =
        encode_dt_slice_bytes(&clean_tbl).expect("encode dt");
    let tail = bad_cache_bytes.len();
    bad_cache_bytes[tail - 8..tail].copy_from_slice(&f64::NAN.to_le_bytes());
    let cache_p = dir.join("corrupt_dt_cache.bin");
    std::fs::write(&cache_p, &bad_cache_bytes).expect("write bad cache");
    let f = std::fs::File::open(&cache_p).expect("open bad cache");
    let err = decode_dt_slice_from_reader(
        "test",
        std::io::BufReader::new(f),
        bad_cache_bytes.len() as u64,
        "corrupt_dt_cache",
        None,
        true,
    )
    .expect_err("corrupt FMDT4D01 with NaN must error");
    assert!(err.to_string().contains("non-finite"), "got: {err}");

    // Corrupt `FMDT4D01` header float (post-`Check_XEoS` cache) must error.
    let mut bad_cache_hdr =
        encode_dt_slice_bytes(&clean_tbl).expect("encode dt");
    bad_cache_hdr[12..20].copy_from_slice(&f64::NAN.to_le_bytes());
    let hdr_p = dir.join("corrupt_dt_hdr_cache.bin");
    std::fs::write(&hdr_p, &bad_cache_hdr).expect("write bad hdr cache");
    let f_hdr = std::fs::File::open(&hdr_p).expect("open bad hdr cache");
    let err_hdr = decode_dt_slice_from_reader(
        "test",
        std::io::BufReader::new(f_hdr),
        bad_cache_hdr.len() as u64,
        "corrupt_dt_hdr_cache",
        None,
        true,
    )
    .expect_err("corrupt FMDT4D01 header with NaN must error");
    assert!(err_hdr.to_string().contains("non-finite"), "got: {err_hdr}");

    let mut bad_cms = CmsXTable::from_raw_bin(&{
        let p = dir.join("clean_cms_eval.raw");
        std::fs::write(&p, build_synthetic_cms_raw_bytes(false))
            .expect("clean cms");
        p
    })
    .expect("clean cms");
    bad_cms.log_t_min = f64::NAN;
    assert!(matches!(
        crate::cms::eval_cms_fixed_x(&bad_cms, -3.0, 5.0),
        Err(EosError::InvalidState { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cms_non_finite_preserves_ieee_and_roundtrips_cache() {
    use crate::types::{I_CHI_T, I_CP, I_CV};
    use std::fmt::Write as _;

    let dir = make_temp_dir("cms_ieee");
    let data_dir = dir.join("data");
    let cache_v1 = dir.join("cache").join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let cms_stem = "mesa-CMS_ieee_test";
    let cms_bad = raw_dir.join(format!("{cms_stem}.raw"));
    std::fs::write(&cms_bad, build_synthetic_cms_raw_bytes(true))
        .expect("write bad cms raw");
    let tbl = CmsXTable::from_raw_bin(&cms_bad)
        .expect("CMS raw Inf succeeds without Check_XEoS zeroing");
    let dense = tbl.dense.as_ref().expect("dense");
    // `k = 4` (`I_CHI_T`) at cell `(it=1, jrho=2)` -> idx `6` retains IEEE non-finite values.
    assert!(!dense[6].coeffs[I_CHI_T * 4].is_finite());

    // `Cp`/`Cv` (`k = 5, 6`) apply `safe_log -> -99.0` while other columns stay IEEE.
    let mut ascii = String::from(
        "version X Z num_logTs logT_min logT_max delta_logT num_logRhos logRho_min logRho_max delta_logRho\n\
         1 0.70 0.00 4 3.0 3.3 0.1 4 -4.0 -3.7 0.1\n\
         logT logRho logP logE logS chiRho chiT Cp Cv dEdRho dSdT dSdRho mu logfree_e gamma1 gamma3 grad_ad eta\n",
    );
    for it in 0..4_usize {
        for jrho in 0..4_usize {
            let _ = write!(
                ascii,
                "{:.2} {:.2}",
                3.0 + 0.1 * (it as f64),
                -4.0 + 0.1 * (jrho as f64)
            );
            for k in 0..16_usize {
                if it == 1 && jrho == 2 && k == 5 {
                    ascii.push_str(" NaN");
                } else if it == 1 && jrho == 2 && k == 6 {
                    ascii.push_str(" -Inf");
                } else if it == 2 && jrho == 1 && k == 4 {
                    ascii.push_str(" Infinity");
                } else {
                    let _ = write!(
                        ascii,
                        " {:.4}",
                        5.0 + 0.03 * (it as f64)
                            + 0.07 * (jrho as f64)
                            + 0.01 * (k as f64)
                    );
                }
            }
            ascii.push('\n');
        }
    }
    let cms_asc = CmsXTable::from_ascii_reader(ascii.as_bytes())
        .expect("CMS ASCII NaN/Inf/Infinity");
    let d_asc = cms_asc.dense.as_ref().expect("dense");
    assert_eq!(d_asc[6].coeffs[I_CP * 4], -99.0);
    assert_eq!(d_asc[6].coeffs[I_CV * 4], -99.0);
    assert!(d_asc[2 * 4 + 1].coeffs[I_CHI_T * 4].is_infinite());

    // Runtime cache round-trip (`FMCMS001` inside `FMCENV01`) preserves non-finite IEEE bits.
    let cached =
        load_or_build_cms_slice_in(&data_dir, None, Some(&cache_v1), cms_stem)
            .expect("cold CMS cache with IEEE non-finite payload");
    let reloaded =
        load_or_build_cms_slice_in(&data_dir, None, Some(&cache_v1), cms_stem)
            .expect("reload CMS cache with IEEE non-finite payload");
    assert!(
        !reloaded.dense.as_ref().expect("dense")[6].coeffs[I_CHI_T * 4]
            .is_finite()
    );
    assert_eq!(
        encode_cms_slice_bytes(&cached).expect("enc1"),
        encode_cms_slice_bytes(&reloaded).expect("enc2")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_slice_cache_path_separates_numerics_modes() {
    let root = Path::new("cache_root");
    let sha = "0123456789abcdef0123456789abcdef";
    let strict =
        slice_cache_path(root, "mesa-CMS_000x", sha, NumericsMode::Strict);
    let fast = slice_cache_path(root, "mesa-CMS_000x", sha, NumericsMode::Fast);
    assert_ne!(strict, fast);
    assert_eq!(
        strict,
        root.join("eos_4d_slices")
            .join("mesa-CMS_000x.0123456789abcdef.v2.strict.bin")
    );
    assert_eq!(
        fast,
        root.join("eos_4d_slices")
            .join("mesa-CMS_000x.0123456789abcdef.v2.fast.bin")
    );
}

#[test]
fn test_slice_cache_isolates_from_data_dir_and_detects_corruption() {
    let dir = make_temp_dir("cache_iso");
    let data_dir = dir.join("data");
    let cache_dir = dir.join("cache");
    let cache_v1 = cache_dir.join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let stem = "mesa-eosDT_synthetic";
    let raw_path = raw_dir.join(format!("{stem}.raw"));
    std::fs::write(&raw_path, build_synthetic_dt_raw_bytes(false))
        .expect("write raw");
    let cms_stem = "mesa-CMS_synthetic";
    let cms_raw_path = raw_dir.join(format!("{cms_stem}.raw"));
    std::fs::write(&cms_raw_path, build_synthetic_cms_raw_bytes(false))
        .expect("write cms raw");

    // 1. Disabled mode (cache_root = None) builds cleanly with zero cache files written
    let _ = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        None,
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("load dt with cache disabled");
    assert!(!cache_dir.exists());
    assert!(!data_dir.join("eos_4d_slices").exists());

    // 2. Enabled mode populates v1/eos_4d_slices/*.bin without touching data_dir
    let (dt1, _) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("populate dt cache");
    let cms1 = load_or_populate_slice_cache_in(
        "test_slice_cache",
        cms_stem,
        &cms_raw_path,
        *CMS_SLICE_BIN_MAGIC,
        Some(&cache_v1),
        || CmsXTable::from_raw_bin(&cms_raw_path),
        encode_cms_slice_bytes,
        decode_cms_slice_bytes,
    )
    .expect("populate cms cache");
    assert!(!data_dir.join("eos_4d_slices").exists());
    let cached_slices_dir = cache_v1.join("eos_4d_slices");
    let cached_files: Vec<PathBuf> = std::fs::read_dir(&cached_slices_dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    assert_eq!(cached_files.len(), 2);

    // Reload from verified cache
    let (dt2, _) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("reload dt cache");
    assert_eq!(dt1.dense, dt2.dense);
    let cms2 = load_or_populate_slice_cache_in(
        "test_slice_cache",
        cms_stem,
        &cms_raw_path,
        *CMS_SLICE_BIN_MAGIC,
        Some(&cache_v1),
        || CmsXTable::from_raw_bin(&cms_raw_path),
        encode_cms_slice_bytes,
        decode_cms_slice_bytes,
    )
    .expect("reload cms cache");
    assert_eq!(cms1.dense, cms2.dense);

    // 3. Corrupting 1 byte in cached file must fail loudly (not fall back)
    let dt_cache = cached_files
        .iter()
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().contains("eosDT"))
        })
        .expect("find dt cache file");
    let mut bytes = std::fs::read(dt_cache).expect("read cached dt");
    let tail = bytes.len() - 1;
    bytes[tail] ^= 0x01;
    std::fs::write(dt_cache, &bytes).expect("write corrupt cache");
    let err = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect_err("corrupt cache must fail loudly");
    assert!(
        err.to_string().contains("SHA-256 mismatch"),
        "unexpected err: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_reload_verified_dt_slice_streaming_matches_full_decode() {
    let dir = make_temp_dir("streaming_reload");
    let data_dir = dir.join("data");
    let cache_v1 = dir.join("cache").join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let stem = "mesa-eosDT_stream_test";
    let raw_path = raw_dir.join(format!("{stem}.raw"));
    std::fs::write(&raw_path, build_synthetic_dt_raw_bytes(false))
        .expect("write raw");

    let (full_tbl, maybe_cache) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("build and cache dt slice");
    let cache_file = maybe_cache.expect("expected cache path");
    assert!(cache_file.is_file());

    let streamed = reload_verified_dt_slice_streaming(&cache_file)
        .expect("streaming reload");
    assert_eq!(streamed.version, full_tbl.version);
    assert_eq!(streamed.x, full_tbl.x);
    assert_eq!(streamed.z, full_tbl.z);
    assert_eq!(streamed.num_log_ts, full_tbl.num_log_ts);
    assert_eq!(streamed.num_log_qs, full_tbl.num_log_qs);
    assert_eq!(streamed.dense, full_tbl.dense);

    let orig = std::fs::read(&cache_file).expect("read cache bytes");
    // Bad magic rejected.
    let mut bad_magic = orig.clone();
    bad_magic[0] = b'X';
    std::fs::write(&cache_file, &bad_magic).expect("write bad magic");
    let err = reload_verified_dt_slice_streaming(&cache_file)
        .expect_err("bad magic must fail");
    assert!(err.to_string().contains("magic"), "unexpected err: {err}");

    // Truncated file rejected.
    std::fs::write(&cache_file, &orig[..orig.len() - 16])
        .expect("write truncated");
    let err = reload_verified_dt_slice_streaming(&cache_file)
        .expect_err("truncated cache must fail");
    assert!(
        err.to_string().contains("length mismatch"),
        "unexpected err: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_slice_cache_v2_path_ignores_stale_v1_and_rejects_v2_builder_mismatch() {
    let dir = make_temp_dir("v2_builder_invalidation");
    let data_dir = dir.join("data");
    let cache_v1 = dir.join("cache").join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let stem = "mesa-eosDT_v2_invalidation_test";
    let raw_path = raw_dir.join(format!("{stem}.raw"));
    std::fs::write(&raw_path, build_synthetic_dt_raw_bytes(false))
        .expect("write raw");
    let sha = compute_sha256_file(&raw_path).expect("hash dt raw");

    // Plant a legacy v1 filename (without `.v2.`); v2 loader must ignore it
    // and rebuild cleanly at `.v2.<mode>.bin`.
    let slices_dir = cache_v1.join("eos_4d_slices");
    std::fs::create_dir_all(&slices_dir).expect("mkdir eos_4d_slices");
    let mode_str = numerics_mode().as_str();
    let stale_v1_path =
        slices_dir.join(format!("{stem}.{}.{mode_str}.bin", &sha[..16]));
    std::fs::write(&stale_v1_path, b"stale_v1_spline_payload")
        .expect("write stale v1");

    let (built, maybe_cache) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("build v2 slice ignoring stale v1");
    assert!(
        stale_v1_path.is_file(),
        "stale v1 file should remain intact"
    );
    let v2_path = maybe_cache.expect("expected v2 cache path");
    assert!(v2_path.is_file(), "expected v2 cache file at {v2_path:?}");
    assert!(
        v2_path.file_name().is_some_and(|n| {
            let s = n.to_string_lossy();
            s.contains(".v2.") && s.ends_with(&format!(".{mode_str}.bin"))
        }),
        "unexpected v2 filename: {v2_path:?}"
    );

    // Overwrite the `.v2.` path with builder_version = 1 inside a valid
    // envelope -> verified reader must still fail loudly on version mismatch.
    write_verified_cache_atomic(
        &v2_path,
        1,
        DT_SLICE_BIN_MAGIC,
        &sha,
        &encode_dt_slice_bytes(&built).expect("encode dt payload"),
    )
    .expect("overwrite v2 slice with builder_version=1");
    let err = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect_err("v2 slice path with builder_version=1 must fail loudly");
    assert!(
        err.to_string().contains("builder version mismatch"),
        "unexpected err: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_load_or_build_dt_slice_streams_and_detects_corruption() {
    let dir = make_temp_dir("dt_streaming_hit");
    let data_dir = dir.join("data");
    let cache_v1 = dir.join("cache").join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let stem = "mesa-eosDT_stream_hit_test";
    let raw_path = raw_dir.join(format!("{stem}.raw"));
    std::fs::write(&raw_path, build_synthetic_dt_raw_bytes(false))
        .expect("write raw");

    let (built, maybe_cache) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("cold build and cache");
    let cache_file = maybe_cache.expect("expected cache path");

    let (loaded, _same_path) = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect("streaming verified hit");
    assert_eq!(loaded.dense, built.dense);

    let mut corrupt = std::fs::read(&cache_file).expect("read cache");
    let tail = corrupt.len() - 1;
    corrupt[tail] ^= 0x01;
    std::fs::write(&cache_file, &corrupt).expect("write corrupt");
    let err = load_or_build_dt_slice_with_cache_path_in(
        &data_dir,
        None,
        Some(&cache_v1),
        EosDtTableKind::OpalScvh,
        stem,
    )
    .expect_err("corrupt first streaming hit must fail");
    assert!(
        err.to_string().contains("SHA-256 mismatch"),
        "unexpected err: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cms_slice_cache_uses_cms2_suffix_and_ignores_stale_v1() {
    let dir = make_temp_dir("cms2_suffix");
    let data_dir = dir.join("data");
    let cache_v1 = dir.join("cache").join("v1");
    let raw_dir = data_dir.join("eos_4d_raw");
    std::fs::create_dir_all(&raw_dir).expect("mkdir raw");

    let cms_stem = "mesa-CMS_suffix_test";
    let cms_raw_path = raw_dir.join(format!("{cms_stem}.raw"));
    std::fs::write(&cms_raw_path, build_synthetic_cms_raw_bytes(false))
        .expect("write cms raw");
    let sha = compute_sha256_file(&cms_raw_path).expect("hash cms raw");
    let stale_file =
        slice_cache_path(&cache_v1, cms_stem, &sha, numerics_mode());
    std::fs::create_dir_all(stale_file.parent().expect("parent"))
        .expect("mkdir cache slices");
    std::fs::write(&stale_file, b"stale_v1_axis_grid_payload")
        .expect("write stale v1");

    let built =
        load_or_build_cms_slice_in(&data_dir, None, Some(&cache_v1), cms_stem)
            .expect("build cms2 slice ignoring stale v1");
    let reloaded =
        load_or_build_cms_slice_in(&data_dir, None, Some(&cache_v1), cms_stem)
            .expect("reload cms2 slice");
    assert_eq!(built.dense, reloaded.dense);

    let cms2_stem = format!("{cms_stem}{CMS_CACHE_STEM_SUFFIX}");
    let cms2_file =
        slice_cache_path(&cache_v1, &cms2_stem, &sha, numerics_mode());
    assert!(
        cms2_file.is_file(),
        "expected cms2 cache file at {cms2_file:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
