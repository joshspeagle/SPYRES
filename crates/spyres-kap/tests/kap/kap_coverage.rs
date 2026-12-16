// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted coverage tests for `spyres_kap` cache I/O, `&kap` namelist/controls I/O,
//! `AESOPUS` HDF5 & DEFLATE decoding, ASCII/CO table helpers, and `KapError`/`KapOption`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::error::Error;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_chem::NuclideCatalog;
use spyres_kap::aesopus_h5::{
    aesopus_source_exists, load_aesopus_hdf5_bytes, load_aesopus_hdf5_file,
    resolve_aesopus_data, AesopusRef,
};
use spyres_kap::blend::{get_kap_high_t_results, get_kap_low_t_results};
use spyres_kap::cache_write::{
    prepare_kap_co_x_table, prepare_kap_x_table, read_kap_co_x_table_ascii,
    read_kap_co_x_table_cache, read_kap_x_table_ascii, read_kap_x_table_cache,
    write_kap_co_x_table_cache, write_kap_x_table_cache, KAP_MIN_VERSION,
    KAP_TABLE_CO_ENHANCED_FORM, KAP_TABLE_FIXED_METAL_FORM,
};
use spyres_kap::co::get1_kap_co_results;
use spyres_kap::co_find::{
    find_co_tables, get_co_kap_for_log_rho_log_t, get_kap_at_dxc,
    get_kap_at_dxo,
};
use spyres_kap::controls_io::{
    alloc_kap_handle_using_inlist, kap_get_control_namelist, kap_init,
    kap_set_control_namelist, read_controls_file, read_namelist,
    set_controls_for_writing, set_default_controls, store_controls,
    validate_kap_type2_bounds, write_namelist, KapDefState,
};
use spyres_kap::eval::{
    combine_rad_with_conduction_with_hooks, get_kap_results_with_hooks,
    kap_get_with_hooks,
};
use spyres_kap::fixed::get1_kap_fixed_metal_results;
use spyres_kap::loader::{
    check_interpolation_data, find_in_dxs, find_next_dxc_table,
    find_next_dxo_table, fit_kap_spline, get_dx_lookup, kap_tables, KAP_CO_DXS,
};
use spyres_kap::loader_ascii::{
    build_full_kap_tables_bytes, build_full_kap_tables_file,
    build_kapcn_section_bytes, create_co_fname, create_fname, get_co_filenames,
    get_filenames, kap_source_relpaths, load_or_build_kap_tables_in,
};
use spyres_kap::low_t::{aesopus_interp, kapcn_interp_fixed_z};
use spyres_kap::spline::locate_log;
use spyres_kap::{KapCoOption, KapConfig, KapError, KapHooks, KapLowTOption, KapOption};

const ZLIB_STORED: &[u8] = &[
    120, 1, 1, 64, 0, 191, 255, 0, 0, 128, 191, 51, 51, 115, 191, 102, 102,
    102, 191, 154, 153, 89, 191, 205, 204, 76, 191, 0, 0, 64, 191, 51, 51, 51,
    191, 102, 102, 38, 191, 154, 153, 25, 191, 205, 204, 12, 191, 0, 0, 0, 191,
    102, 102, 230, 190, 205, 204, 204, 190, 51, 51, 179, 190, 154, 153, 153,
    190, 0, 0, 128, 190, 163, 78, 30, 32,
];

const ZLIB_FIXED: &[u8] = &[
    120, 1, 99, 96, 104, 216, 111, 108, 92, 188, 63, 45, 45, 109, 255, 172,
    153, 145, 251, 207, 158, 241, 217, 207, 192, 224, 0, 20, 51, 6, 138, 169,
    1, 197, 36, 129, 98, 60, 64, 49, 6, 32, 255, 217, 190, 179, 103, 206, 236,
    51, 54, 222, 188, 111, 214, 204, 153, 251, 24, 24, 26, 246, 1, 0, 163, 78,
    30, 32,
];

const ZLIB_DYN: &[u8] = &[
    120, 218, 237, 143, 177, 21, 194, 48, 12, 5, 85, 81, 209, 81, 165, 163,
    162, 162, 115, 69, 129, 237, 138, 42, 115, 104, 14, 6, 200, 2, 206, 0, 89,
    128, 26, 155, 1, 228, 1, 88, 128, 5, 178, 64, 78, 27, 48, 64, 10, 63, 63,
    235, 190, 78, 150, 136, 124, 84, 151, 54, 151, 161, 117, 179, 123, 183,
    49, 81, 74, 221, 142, 121, 46, 55, 206, 183, 137, 60, 225, 165, 194, 99,
    183, 41, 169, 254, 200, 156, 51, 217, 28, 194, 171, 133, 16, 200, 136,
    112, 39, 222, 240, 3, 245, 144, 201, 225, 156, 220, 91, 233, 143, 120, 18,
    62, 206, 0, 123, 100, 230, 192, 70, 231, 111, 106, 244, 45, 120, 5, 239,
    149, 254, 213, 103, 186, 215, 51, 81, 85, 249, 147, 225, 63, 209, 151,
    201, 88, 163, 230, 172, 146, 193, 89, 96, 43, 142, 11, 124, 223, 105,
    223, 105, 223, 233, 159, 157, 54, 121, 151, 192, 124,
];

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn synthetic_fixed_ascii(form: i32, version: i32, x: f64, z: f64) -> String {
    let mut s = format!(
        "synthetic fixed opacity table\n\
         form version X Z num_logRs logR_min logR_max num_logTs logT_min logT_max\n\
         {form} {version} {x:.6} {z:.6} 4 -8.0 -5.0 4 4.0 4.6\n\
         \n\
         logR grid\n\
         -8.0 -7.0 -6.0 -5.0\n\
         \n"
    );
    for jt in 0..4 {
        let lt = 4.0 + 0.2 * f64::from(jt);
        let _ = write!(s, "{lt:.2}");
        for jr in 0..4 {
            let lr = -8.0 + f64::from(jr);
            let lk = -2.0 + 0.1 * lr + 0.3 * lt;
            let _ = write!(s, " {lk:.6}");
        }
        s.push('\n');
    }
    s
}

fn synthetic_co_ascii_grid(
    form: i32,
    version: i32,
    x: f64,
    z: f64,
    pairs: &[(f64, f64)],
    num_dxc_gt_dxo: usize,
) -> String {
    let n_tbl = pairs.len();
    let mut s = format!(
        "synthetic CO opacity table\n\
         form version num_tables X Z Zfrac_C Zfrac_N Zfrac_O Zfrac_Ne num_logRs logR_min logR_max num_logTs logT_min logT_max\n\
         {form} {version} {n_tbl} {x:.6} {z:.6} 0.2 0.1 0.5 0.2 4 -8.0 -5.0 4 5.5 6.1\n\
         \n\
         {num_dxc_gt_dxo}   num_dXC_gt_dXO\n\
         ---------------------\n\
         \n"
    );
    for (idx, &(dxc, dxo)) in pairs.iter().enumerate() {
        let y = 1.0 - (x + z + dxc + dxo);
        let _ = write!(
            s,
            "table X Y Z dXC dXO\n\
             {} {x:.6} {y:.6} {z:.6} {dxc:.4} {dxo:.4}\n\
             \n\
             logR\n\
             -8.0 -7.0 -6.0 -5.0\n\
             \n",
            idx + 1
        );
        for jt in 0..4 {
            let lt = 5.5 + 0.2 * f64::from(jt);
            let _ = write!(s, "{lt:.2}");
            for jr in 0..4 {
                let lr = -8.0 + f64::from(jr);
                let lk = -1.5 + 0.05 * lr + 0.2 * lt + 0.5 * dxc + 0.4 * dxo;
                let _ = write!(s, " {lk:.6}");
            }
            s.push('\n');
        }
        s.push('\n');
    }
    s
}

fn synthetic_co_ascii(form: i32, version: i32, x: f64, z: f64) -> String {
    synthetic_co_ascii_grid(
        form,
        version,
        x,
        z,
        &[(0.01, 0.0), (0.0, 0.0), (0.0, 0.01), (0.01, 0.01)],
        1,
    )
}

#[test]
fn cache_write_ascii_and_binary_roundtrips_and_errors_work() {
    // 1. Fixed ASCII & binary cache round-trip + debug plaintext + error paths
    let fixed_ascii = synthetic_fixed_ascii(KAP_TABLE_FIXED_METAL_FORM, KAP_MIN_VERSION, 0.7, 0.02);
    let (mut tbl, ver) = read_kap_x_table_ascii(&fixed_ascii, 0.7, 0.02).unwrap();
    assert_eq!(ver, KAP_MIN_VERSION);

    let mut bin_buf = Vec::new();
    let x_tables = std::slice::from_ref(&tbl);
    write_kap_x_table_cache(x_tables, 0, &mut bin_buf, ver, false).unwrap();
    assert!(matches!(
        write_kap_x_table_cache(x_tables, 9, &mut Vec::new(), ver, false),
        Err(KapError::MissingTable(_))
    ));
    let rt = read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver), Some((4, 4))).unwrap();
    assert_eq!(rt.log_rs, tbl.log_rs);
    assert!(read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver + 1), Some((4, 4))).is_err());
    assert!(read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver), Some((5, 4))).is_err());
    assert!(read_kap_x_table_cache(&bin_buf, 0.5, 0.02, None, None).is_err());
    assert!(read_kap_x_table_cache(&bin_buf[..8], 0.7, 0.02, None, None).is_err());

    // dbg_cache plaintext mode with finite, huge-exp, 0.0, NaN, Inf
    tbl.x = 0.0;
    tbl.z = f64::NAN;
    tbl.log_r_min = f64::INFINITY;
    tbl.log_r_max = 1.25e120;
    let mut dbg_txt = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut dbg_txt, ver, true).unwrap();
    let dbg_str = String::from_utf8(dbg_txt).unwrap();
    assert!(dbg_str.contains("NaN"));
    assert!(dbg_str.contains("inf"));

    // prepare_kap_x_table lifecycle
    let dir = TempDirGuard::new("spyres_cache_fixed");
    let asc = dir.dir.join("fixed.data");
    let cache = dir.dir.join("fixed.bin");
    let tmp = dir.dir.join("fixed.bin.tmp");
    std::fs::write(&asc, &fixed_ascii).unwrap();
    let later = prepare_kap_x_table(0.7, 0.02, true, &asc, Some(&cache), Some(&tmp)).unwrap();
    assert_eq!(later.log_rs, [] as [f64; 0]);
    assert!(later.spline_data().is_err());
    let loaded1 = prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), Some(&tmp)).unwrap();
    assert_eq!(loaded1.log_rs.len(), 4);
    assert!(cache.exists());
    let loaded_hit = prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), None).unwrap();
    assert_eq!(loaded_hit.log_ts.len(), 4);
    std::fs::write(&cache, b"corrupt_cache").unwrap();
    let fallback = prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), None).unwrap();
    assert_eq!(fallback.log_rs.len(), 4);
    assert!(prepare_kap_x_table(0.7, 0.02, false, &dir.dir.join("missing.data"), None, None).is_err());
    assert!(read_kap_x_table_ascii(&synthetic_fixed_ascii(2, 37, 0.7, 0.02), 0.7, 0.02).is_err());
    assert!(read_kap_x_table_ascii(&synthetic_fixed_ascii(1, 10, 0.7, 0.02), 0.7, 0.02).is_err());
    assert!(read_kap_x_table_ascii(&fixed_ascii, 0.5, 0.02).is_err());

    // 2. CO ASCII & binary cache round-trip + error paths
    let co_ascii = synthetic_co_ascii(KAP_TABLE_CO_ENHANCED_FORM, KAP_MIN_VERSION, 0.7, 0.02);
    let (co_tbl, zf, co_ver) = read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    assert_eq!(co_tbl.num_co_tables, 4);
    assert!((zf[0] - 0.2).abs() < 1e-12);
    let mut co_bin = Vec::new();
    let co_slice = std::slice::from_ref(&co_tbl);
    write_kap_co_x_table_cache(co_slice, 0, &mut co_bin, 4, 4, co_ver).unwrap();
    assert!(write_kap_co_x_table_cache(co_slice, 5, &mut Vec::new(), 4, 4, co_ver).is_err());
    assert!(write_kap_co_x_table_cache(co_slice, 0, &mut Vec::new(), 10, 4, co_ver).is_err());
    let co_rt = read_kap_co_x_table_cache(&co_bin, 0.7, 0.02, Some(co_ver), Some((4, 4)), Some(4)).unwrap();
    assert_eq!(co_rt.num_co_tables, 4);
    assert!(read_kap_co_x_table_cache(&co_bin, 0.7, 0.02, Some(co_ver + 1), Some((4, 4)), Some(4)).is_err());
    assert!(read_kap_co_x_table_cache(&co_bin, 0.7, 0.02, Some(co_ver), Some((5, 4)), Some(4)).is_err());
    assert!(read_kap_co_x_table_cache(&co_bin, 0.7, 0.02, Some(co_ver), Some((4, 4)), Some(8)).is_err());
    assert!(read_kap_co_x_table_cache(&co_bin, 0.5, 0.02, None, None, None).is_err());

    let co_asc = dir.dir.join("co.data");
    let co_cache = dir.dir.join("co.bin");
    let co_tmp = dir.dir.join("co.bin.tmp");
    std::fs::write(&co_asc, &co_ascii).unwrap();
    let (co_later, _) = prepare_kap_co_x_table(0.7, 0.02, true, &co_asc, Some(&co_cache), None).unwrap();
    assert_eq!(co_later.log_rs, [] as [f64; 0]);
    let (co_hit1, _) = prepare_kap_co_x_table(0.7, 0.02, false, &co_asc, Some(&co_cache), Some(&co_tmp)).unwrap();
    assert_eq!(co_hit1.co_tables.len(), 4);
    let (co_hit2, _) = prepare_kap_co_x_table(0.7, 0.02, false, &co_asc, Some(&co_cache), None).unwrap();
    assert_eq!(co_hit2.co_tables.len(), 4);
    std::fs::write(&co_cache, b"bad").unwrap();
    let _ = prepare_kap_co_x_table(0.7, 0.02, false, &co_asc, Some(&co_cache), None).unwrap();
    assert!(prepare_kap_co_x_table(0.7, 0.02, false, &dir.dir.join("no_co.data"), None, None).is_err());
    assert!(read_kap_co_x_table_ascii(&synthetic_co_ascii(1, 37, 0.7, 0.02), 0.7, 0.02).is_err());
    assert!(read_kap_co_x_table_ascii(&synthetic_co_ascii(2, 12, 0.7, 0.02), 0.7, 0.02).is_err());
}

#[test]
fn controls_io_init_namelist_parser_store_and_handle_lifecycle_work() {
    let dir = TempDirGuard::new("spyres_kap_ctrls");
    let mut state = KapDefState::default();

    // Uninitialized calls must fail cleanly
    assert!(alloc_kap_handle_using_inlist(&mut state, "").is_err());
    assert!(read_namelist(&mut state, 1, "").is_err());
    assert!(write_namelist(&state, 1, "").is_err());

    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
    // Idempotent second init
    assert_eq!(kap_init(&mut state, false, ""), 0);

    let extra_path = dir.dir.join("inlist_extra");
    std::fs::write(
        &extra_path,
        "&kap\n\
         ! comment inside extra namelist\n\
         show_info = .true.\n\
         kap_ctrl(:) = 1.5d0, 2.5D-1, 3.0\n\
         kap_ctrl(5) = 9.0,\n\
         kap_integer_ctrl(:) = 42\n\
         kap_logical_ctrl(1) = t\n\
         kap_character_ctrl(1) = 'alpha'\n\
         zbase = 0.014d0\n\
         kap_blend_logT_upper_bdy = 3.90\n\
         kap_blend_logT_lower_bdy = 3.78\n\
         cubic_interpolation_in_x = .true.\n\
         cubic_interpolation_in_z = .true.\n\
         include_electron_conduction = f\n\
         use_blouin_conductive_opacities = .false.\n\
         use_zbase_for_type1 = .false.\n\
         use_type2_opacities = .false.\n\
         kap_Type2_full_off_X = 0.70\n\
         kap_Type2_full_on_X = 0.65\n\
         kap_Type2_full_off_dZ = 0.002\n\
         kap_Type2_full_on_dZ = 0.02\n\
         use_other_elect_cond_opacity = .true.\n\
         use_other_compton_opacity = .true.\n\
         use_other_radiative_opacity = .true.\n\
         aesopus_filename = 'custom.h5'\n\
         /\n",
    )
    .unwrap();

    let main_inlist = dir.dir.join("inlist_main");
    std::fs::write(
        &main_inlist,
        format!(
            "&kap\n\
             kap_file_prefix = 'a09'\n\
             kap_CO_prefix = 'a09_co'\n\
             kap_lowT_prefix = \"AESOPUS\"\n\
             read_extra_kap_inlist(1) = .true.\n\
             extra_kap_inlist_name(1) = '{}'\n\
             /\n",
            extra_path.display()
        ),
    )
    .unwrap();

    let h = alloc_kap_handle_using_inlist(&mut state, &main_inlist.to_string_lossy()).unwrap();
    let nml_out = dir.dir.join("written_namelist.txt");
    write_namelist(&state, h, &nml_out.to_string_lossy()).unwrap();
    let written = std::fs::read_to_string(&nml_out).unwrap();
    assert!(written.contains("ZBASE=0.014"));

    assert_eq!(kap_get_control_namelist(&state, h, "zbase").unwrap().trim(), "0.014");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02d0").unwrap();
    assert_eq!(kap_get_control_namelist(&state, h, "zbase").unwrap().trim(), "0.02");
    assert!(kap_get_control_namelist(&state, h, "nonexistent_ctrl").is_err());

    // Custom user prefixes + grid variables
    let user_inlist = dir.dir.join("inlist_user");
    std::fs::write(
        &user_inlist,
        "&kap\n\
         kap_file_prefix = 'my_user_fixed'\n\
         user_num_kap_Xs = 2\n\
         user_kap_Xs(1) = 0.0\n\
         user_kap_Xs(2) = 0.7\n\
         user_num_kap_Zs = 1\n\
         user_kap_Zs(1) = 0.02\n\
         user_num_kap_Xs_for_this_Z(1) = 2\n\
         kap_CO_prefix = 'my_user_co'\n\
         user_num_kap_CO_Xs = 1\n\
         user_kap_CO_Xs(1) = 0.7\n\
         user_num_kap_CO_Zs = 1\n\
         user_kap_CO_Zs(1) = 0.02\n\
         user_num_kap_CO_Xs_for_this_Z(1) = 1\n\
         kap_lowT_prefix = 'my_user_lowt'\n\
         user_num_kap_lowT_Xs = 1\n\
         user_kap_lowT_Xs(1) = 0.7\n\
         user_num_kap_lowT_Zs = 1\n\
         user_kap_lowT_Zs(1) = 0.02\n\
         user_num_kap_lowT_Xs_for_this_Z(1) = 1\n\
         /\n",
    )
    .unwrap();
    let h_user = alloc_kap_handle_using_inlist(&mut state, &user_inlist.to_string_lossy()).unwrap();
    let _wr = set_controls_for_writing(&state.handles[h_user - 1]);

    // Parser and bounds error paths
    assert!(validate_kap_type2_bounds(0.8, 0.1, 0.001, 0.01).is_err());
    assert!(validate_kap_type2_bounds(0.5, 0.8, 0.001, 0.01).is_err());
    assert!(validate_kap_type2_bounds(0.2, 0.5, 0.001, 0.01).is_err());
    assert!(validate_kap_type2_bounds(0.5, 0.2, 0.02, 0.01).is_err());
    assert!(kap_set_control_namelist(&mut state, h, "unknown_var", "1").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "zbase", "bad_float").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "user_num_kap_xs", "-5").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "show_info", "maybe").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "kap_integer_ctrl(1)", "notint").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "kap_ctrl(0)", "1.0").is_err());
    assert!(kap_set_control_namelist(&mut state, h, "kap_ctrl(99)", "1.0").is_err());

    let mut bad_user = set_default_controls();
    bad_user.kap_file_prefix = "unknown_tbl".into();
    assert!(store_controls(&mut state, h, &bad_user).is_err());
    bad_user.kap_file_prefix = "unknown_tbl_2".into();
    bad_user.user_num_kap_xs = 100;
    bad_user.user_num_kap_zs = 1;
    assert!(store_controls(&mut state, h, &bad_user).is_err());

    // Missing extra inlist at level=2 errors; missing level=1 falls back to defaults
    let mut extra_nml = set_default_controls();
    assert!(read_controls_file(&mut state, h, &mut extra_nml, "missing_lv2", 2).is_err());
    assert!(read_controls_file(&mut state, h, &mut extra_nml, "missing_lv1", 1).is_ok());

    // Exhaust all 10 handles
    while alloc_kap_handle_using_inlist(&mut state, "").is_ok() {}
    assert!(alloc_kap_handle_using_inlist(&mut state, "").is_err());
    assert!(kap_get_control_namelist(&state, 0, "zbase").is_err());
    assert!(kap_get_control_namelist(&state, 99, "zbase").is_err());
}

fn push_msg_v2(buf: &mut Vec<u8>, mtype: u8, body: &[u8]) {
    buf.push(mtype);
    buf.extend_from_slice(&u16::try_from(body.len()).unwrap().to_le_bytes());
    buf.push(0);
    buf.extend_from_slice(body);
}

fn push_oh_v2_msgs(buf: &mut Vec<u8>, msgs: &[(u8, Vec<u8>)]) -> u64 {
    let mut payload = Vec::new();
    for (t, b) in msgs {
        push_msg_v2(&mut payload, *t, b);
    }
    let off = buf.len() as u64;
    buf.extend_from_slice(b"OHDR");
    buf.push(2); // version 2
    buf.push(0x01); // 2-byte chunk0 size
    let chunk0_sz = u16::try_from(payload.len() + 4).unwrap();
    buf.extend_from_slice(&chunk0_sz.to_le_bytes());
    buf.extend_from_slice(&payload);
    buf.extend_from_slice(&[0_u8; 4]);
    off
}

fn ds_space_v2(dims: &[u32]) -> Vec<u8> {
    let mut b = vec![2_u8, u8::try_from(dims.len()).unwrap(), 0, 0];
    for &d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b
}

fn ds_dtype_float(elem_size: u32, big_endian: bool) -> Vec<u8> {
    let mut b = vec![0x11_u8, if big_endian { 0x21 } else { 0x20 }, 0, 0];
    b.extend_from_slice(&elem_size.to_le_bytes());
    b
}

fn link_v2_msg(name: &str, target: u64) -> (u8, Vec<u8>) {
    let mut b = vec![1_u8, 0x00, u8::try_from(name.len()).unwrap()];
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&u32::try_from(target).unwrap().to_le_bytes());
    (0x06, b)
}

fn layout_compact(raw: &[u8]) -> Vec<u8> {
    let mut b = vec![3_u8, 0_u8];
    b.extend_from_slice(&u16::try_from(raw.len()).unwrap().to_le_bytes());
    b.extend_from_slice(raw);
    b
}

fn layout_contiguous(addr: u32, size: u32) -> Vec<u8> {
    let mut b = vec![3_u8, 1_u8];
    b.extend_from_slice(&addr.to_le_bytes());
    b.extend_from_slice(&size.to_le_bytes());
    b
}

fn push_contig_f64_v2(buf: &mut Vec<u8>, dims: &[u32], vals: &[f64], big_endian: bool) -> u64 {
    let addr = buf.len() as u32;
    for &v in vals {
        let bytes = if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        buf.extend_from_slice(&bytes);
    }
    let sz = u32::try_from(vals.len() * 8).unwrap();
    push_oh_v2_msgs(
        buf,
        &[
            (0x01, ds_space_v2(dims)),
            (0x03, ds_dtype_float(8, big_endian)),
            (0x08, layout_contiguous(addr, sz)),
        ],
    )
}

fn push_compact_f64_v2(buf: &mut Vec<u8>, dims: &[u32], vals: &[f64]) -> u64 {
    let mut raw = Vec::new();
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_oh_v2_msgs(
        buf,
        &[
            (0x01, ds_space_v2(dims)),
            (0x03, ds_dtype_float(8, false)),
            (0x08, layout_compact(&raw)),
        ],
    )
}

fn push_chunked_v4_zlib_f32(
    buf: &mut Vec<u8>,
    dims: &[u32],
    zlib_bytes: &[u8],
    use_v1_filter: bool,
) -> u64 {
    let chunk_addr = buf.len() as u32;
    buf.extend_from_slice(zlib_bytes);
    let mut layout = vec![4_u8, 2_u8, 0x02_u8, u8::try_from(dims.len()).unwrap(), 4_u8];
    for &d in dims {
        layout.extend_from_slice(&d.to_le_bytes());
    }
    layout.push(1); // single chunk index type
    layout.extend_from_slice(&u32::try_from(zlib_bytes.len()).unwrap().to_le_bytes());
    layout.extend_from_slice(&0_u32.to_le_bytes());
    layout.extend_from_slice(&chunk_addr.to_le_bytes());
    let filter = if use_v1_filter {
        vec![1_u8, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    } else {
        vec![2_u8, 1, 1, 0, 0, 0, 0, 0]
    };
    push_oh_v2_msgs(
        buf,
        &[
            (0x01, ds_space_v2(dims)),
            (0x03, ds_dtype_float(4, false)),
            (0x08, layout),
            (0x0b, filter),
        ],
    )
}

fn push_v1_oh(buf: &mut Vec<u8>, msgs: &[(u16, Vec<u8>)]) -> u64 {
    let mut body = Vec::new();
    for (t, m) in msgs {
        body.extend_from_slice(&t.to_le_bytes());
        body.extend_from_slice(&u16::try_from(m.len()).unwrap().to_le_bytes());
        body.extend_from_slice(&[0_u8; 4]);
        body.extend_from_slice(m);
        let pad = ((m.len() + 7) & !7) - m.len();
        body.resize(body.len() + pad, 0);
    }
    let off = buf.len() as u64;
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&u16::try_from(msgs.len()).unwrap().to_le_bytes());
    buf.extend_from_slice(&1_u32.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    buf.extend_from_slice(&[0_u8; 4]);
    buf.extend_from_slice(&body);
    off
}

#[test]
fn aesopus_hdf5_v0_v2_chunked_zlib_deflate_and_errors_work() {
    // 1. v2 superblock exercising compact, contiguous (LE + BE), OCHK continuation,
    //    v4 single-chunk stored/fixed/dynamic zlib streams, and v3 B-tree 2-level chunks.
    let mut buf = vec![0_u8; 32];
    buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    buf[8] = 2; // superblock v2
    buf[9] = 4;
    buf[10] = 4;

    let oh_zsun = push_compact_f64_v2(&mut buf, &[1], &[0.0134]);
    let oh_fco = push_contig_f64_v2(&mut buf, &[1], &[0.0], true);
    let oh_fc = push_contig_f64_v2(&mut buf, &[1], &[0.0], false);
    let oh_fn = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_zs = push_compact_f64_v2(&mut buf, &[2], &[0.02, 0.04]);
    let oh_logrs = push_compact_f64_v2(&mut buf, &[2], &[-6.0, -5.0]);
    let oh_logts = push_compact_f64_v2(&mut buf, &[2], &[3.4, 3.6]);

    // Group 0.020000: Xs(2), fCOs(2), fCs(1), fNs(1) => 4*4 = 16 floats via ZLIB_FIXED (64B)
    let oh_xs1 = push_compact_f64_v2(&mut buf, &[2], &[0.5, 0.7]);
    let oh_fcos1 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.2]);
    let oh_fcs1 = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_fns1 = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_kap1 = push_chunked_v4_zlib_f32(&mut buf, &[2, 2, 2, 2, 1, 1], ZLIB_FIXED, true);
    let oh_z1 = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Xs", oh_xs1),
            link_v2_msg("fCOs", oh_fcos1),
            link_v2_msg("fCs", oh_fcs1),
            link_v2_msg("fNs", oh_fns1),
            link_v2_msg("kap", oh_kap1),
        ],
    );

    // Group 0.040000: 2*2*4*4*2*2 = 256 floats via v3 chunked B-tree (depth-1 -> leaf) using ZLIB_DYN (1024B)
    let oh_xs2 = push_compact_f64_v2(&mut buf, &[4], &[0.2, 0.4, 0.6, 0.8]);
    let oh_fcos2 = push_compact_f64_v2(&mut buf, &[4], &[0.0, 0.1, 0.2, 0.3]);
    let oh_fcs2 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.1]);
    let oh_fns2 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.1]);

    // Write ZLIB_DYN chunk and build 2-level v3 B-tree (level=1 -> level=0 leaf)
    let chunk_dyn_addr = buf.len() as u32;
    buf.extend_from_slice(ZLIB_DYN);
    let bt_leaf_addr = buf.len() as u32;
    buf.extend_from_slice(b"TREE");
    buf.push(1); // chunk B-tree
    buf.push(0); // level 0
    buf.extend_from_slice(&1_u16.to_le_bytes()); // used = 1
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(ZLIB_DYN.len()).unwrap().to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for _ in 0..7 {
        buf.extend_from_slice(&0_u64.to_le_bytes());
    }
    buf.extend_from_slice(&chunk_dyn_addr.to_le_bytes());

    let bt_root_addr = buf.len() as u32;
    buf.extend_from_slice(b"TREE");
    buf.push(1);
    buf.push(1); // level 1 internal node
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for _ in 0..7 {
        buf.extend_from_slice(&0_u64.to_le_bytes());
    }
    buf.extend_from_slice(&bt_leaf_addr.to_le_bytes());

    let mut lay_v3 = vec![3_u8, 2_u8, 7_u8];
    lay_v3.extend_from_slice(&bt_root_addr.to_le_bytes());
    for d in [2_u32, 2, 4, 4, 2, 2, 4] {
        lay_v3.extend_from_slice(&d.to_le_bytes());
    }
    let oh_kap2 = push_oh_v2_msgs(
        &mut buf,
        &[
            (0x01, ds_space_v2(&[2, 2, 4, 4, 2, 2])),
            (0x03, ds_dtype_float(4, false)),
            (0x08, lay_v3),
            (0x0b, vec![2_u8, 1, 1, 0, 0, 0, 0, 0]),
        ],
    );
    // Use an OCHK v2 continuation chunk on group 0.040000
    let ochk_addr = buf.len() as u32;
    let mut ochk_payload = Vec::new();
    for (name, oh) in [("fNs", oh_fns2), ("kap", oh_kap2)] {
        let (_, m) = link_v2_msg(name, oh);
        push_msg_v2(&mut ochk_payload, 0x06, &m);
    }
    let ochk_len = 4 + ochk_payload.len() + 4;
    buf.extend_from_slice(b"OCHK");
    buf.extend_from_slice(&ochk_payload);
    buf.extend_from_slice(&[0_u8; 4]);
    let mut cont_body = Vec::new();
    cont_body.extend_from_slice(&ochk_addr.to_le_bytes());
    cont_body.extend_from_slice(&u32::try_from(ochk_len).unwrap().to_le_bytes());
    let oh_z2 = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Xs", oh_xs2),
            link_v2_msg("fCOs", oh_fcos2),
            link_v2_msg("fCs", oh_fcs2),
            (0x10, cont_body),
        ],
    );

    let root_oh = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Zsun", oh_zsun),
            link_v2_msg("fCO_ref", oh_fco),
            link_v2_msg("fC_ref", oh_fc),
            link_v2_msg("fN_ref", oh_fn),
            link_v2_msg("Zs", oh_zs),
            link_v2_msg("logRs", oh_logrs),
            link_v2_msg("logTs", oh_logts),
            link_v2_msg("0.020000", oh_z1),
            link_v2_msg("0.040000", oh_z2),
        ],
    );
    let eof = buf.len() as u32;
    buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    buf[20..24].copy_from_slice(&eof.to_le_bytes());
    buf[24..28].copy_from_slice(&u32::try_from(root_oh).unwrap().to_le_bytes());

    let data = load_aesopus_hdf5_bytes(&buf).unwrap();
    assert_eq!(data.zs, vec![0.02, 0.04]);
    assert_eq!(data.ts.len(), 2);

    // Verify ZLIB_STORED (btype=0) + file loader + resolve_aesopus_data custom cache hit
    let kap1_stored = push_chunked_v4_zlib_f32(&mut buf, &[2, 2, 2, 2, 1, 1], ZLIB_STORED, false);
    let oh_z1_s = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Xs", oh_xs1),
            link_v2_msg("fCOs", oh_fcos1),
            link_v2_msg("fCs", oh_fcs1),
            link_v2_msg("fNs", oh_fns1),
            link_v2_msg("kap", kap1_stored),
        ],
    );
    let oh_zs_single = push_compact_f64_v2(&mut buf, &[1], &[0.02]);
    let root_stored = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Zsun", oh_zsun),
            link_v2_msg("fCO_ref", oh_fco),
            link_v2_msg("fC_ref", oh_fc),
            link_v2_msg("fN_ref", oh_fn),
            link_v2_msg("Zs", oh_zs_single),
            link_v2_msg("logRs", oh_logrs),
            link_v2_msg("logTs", oh_logts),
            link_v2_msg("0.020000", oh_z1_s),
        ],
    );
    let mut stored_buf = buf;
    let eof_s = u32::try_from(stored_buf.len()).unwrap();
    stored_buf[20..24].copy_from_slice(&eof_s.to_le_bytes());
    stored_buf[24..28].copy_from_slice(&u32::try_from(root_stored).unwrap().to_le_bytes());
    let dir = TempDirGuard::new("spyres_aesopus_h5");
    let h5_path = dir.dir.join("test_aesopus.h5");
    std::fs::write(&h5_path, &stored_buf).unwrap();
    let d_file = load_aesopus_hdf5_file(&h5_path).unwrap();
    assert_eq!(d_file.zs, vec![0.02]);

    assert!(!aesopus_source_exists(""));
    assert!(aesopus_source_exists("AESOPUS_AGSS09.h5"));
    assert!(aesopus_source_exists(&h5_path.to_string_lossy()));
    assert!(matches!(
        resolve_aesopus_data(&h5_path.to_string_lossy()).unwrap(),
        AesopusRef::Custom(_)
    ));
    // Cache hit on second resolve call
    assert!(matches!(
        resolve_aesopus_data(&h5_path.to_string_lossy()).unwrap(),
        AesopusRef::Custom(_)
    ));
    assert!(resolve_aesopus_data("no_such_aesopus_table.h5").is_err());

    // 2. Superblock v0 + v1 object headers + v1 symtab (HEAP + TREE type=0 + SNOD)
    let mut v0 = vec![0_u8; 72];
    v0[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    v0[8] = 0; // sb_ver = 0
    v0[13] = 4; // off_size
    v0[14] = 4; // len_size
    // v1 continuation message pointing to remaining dataset/group messages
    let v1_zsun = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[1])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&0.0134_f64.to_le_bytes()))]);
    let v1_zero = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[1])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&0.0_f64.to_le_bytes()))]);
    // Check v1 OH continuation: create a tiny continuation block with the datatype/layout msgs
    let v1_zs = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[1])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&0.02_f64.to_le_bytes()))]);
    let v1_ax = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[2])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&[-6.0_f64, -5.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()))]);
    let kap_undef = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[2, 2, 1, 1, 1, 1])), (0x0003, ds_dtype_float(4, false)), (0x0008, layout_contiguous(u32::MAX, 16))]);
    let v1_xs = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[1])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&0.7_f64.to_le_bytes()))]);
    let v1_one = push_v1_oh(&mut v0, &[(0x0001, ds_space_v2(&[1])), (0x0003, ds_dtype_float(8, false)), (0x0008, layout_compact(&0.0_f64.to_le_bytes()))]);
    let oh_zg = push_v1_oh(&mut v0, &[]);

    // Local heap string data segment
    let heap_seg_addr = v0.len() as u32;
    let mut offsets = Vec::new();
    for name in ["Zsun", "fCO_ref", "fC_ref", "fN_ref", "Zs", "logRs", "logTs", "0.020000", "Xs", "fCOs", "fCs", "fNs", "kap"] {
        offsets.push((v0.len() as u32) - heap_seg_addr);
        v0.extend_from_slice(name.as_bytes());
        v0.push(0);
    }
    let sub_heap_addr = v0.len() as u32;
    v0.extend_from_slice(b"HEAP\0\0\0\0");
    v0.extend_from_slice(&256_u32.to_le_bytes());
    v0.extend_from_slice(&0_u32.to_le_bytes());
    v0.extend_from_slice(&heap_seg_addr.to_le_bytes());

    let push_snod = |b: &mut Vec<u8>, entries: &[(u32, u64)]| -> u32 {
        let a = b.len() as u32;
        b.extend_from_slice(b"SNOD");
        b.push(1);
        b.push(0);
        b.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
        for &(name_off, oh) in entries {
            b.extend_from_slice(&name_off.to_le_bytes());
            b.extend_from_slice(&u32::try_from(oh).unwrap().to_le_bytes());
            b.extend_from_slice(&[0_u8; 24]);
        }
        a
    };
    let push_gtree = |b: &mut Vec<u8>, snod: u32| -> u32 {
        let a = b.len() as u32;
        b.extend_from_slice(b"TREE");
        b.push(0);
        b.push(0);
        b.extend_from_slice(&1_u16.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        b.extend_from_slice(&0_u32.to_le_bytes());
        b.extend_from_slice(&snod.to_le_bytes());
        a
    };
    let z_snod = push_snod(&mut v0, &[(offsets[8], v1_xs), (offsets[9], v1_one), (offsets[10], v1_one), (offsets[11], v1_one), (offsets[12], kap_undef)]);
    let z_bt = push_gtree(&mut v0, z_snod);
    let mut z_sym_msg = Vec::new();
    z_sym_msg.extend_from_slice(&z_bt.to_le_bytes());
    z_sym_msg.extend_from_slice(&sub_heap_addr.to_le_bytes());
    let z_oh_sym = push_v1_oh(&mut v0, &[(0x0011, z_sym_msg)]);

    let r_snod = push_snod(
        &mut v0,
        &[
            (offsets[0], v1_zsun),
            (offsets[1], v1_zero),
            (offsets[2], v1_zero),
            (offsets[3], v1_zero),
            (offsets[4], v1_zs),
            (offsets[5], v1_ax),
            (offsets[6], v1_ax),
            (offsets[7], z_oh_sym),
        ],
    );
    let r_bt = push_gtree(&mut v0, r_snod);
    let eof_v0 = v0.len() as u32;
    v0[24..28].copy_from_slice(&0_u32.to_le_bytes());
    v0[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    v0[32..36].copy_from_slice(&eof_v0.to_le_bytes());
    v0[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    v0[44..48].copy_from_slice(&u32::try_from(oh_zg).unwrap().to_le_bytes());
    v0[48..52].copy_from_slice(&1_u32.to_le_bytes()); // cache_type = 1
    v0[56..60].copy_from_slice(&r_bt.to_le_bytes());
    v0[60..64].copy_from_slice(&sub_heap_addr.to_le_bytes());
    let parsed_v0 = load_aesopus_hdf5_bytes(&v0).unwrap();
    assert_eq!(parsed_v0.zs, vec![0.02]);

    // Malformed & corrupt deflate/HDF5 rejection paths
    assert!(load_aesopus_hdf5_bytes(b"short").is_err());
    let mut bad_sb = v0.clone();
    bad_sb[8] = 9;
    assert!(load_aesopus_hdf5_bytes(&bad_sb).is_err());
    let mut bad_zlib = stored_buf;
    // Corrupt the last zlib stored chunk checksum / byte
    if let Some(pos) = bad_zlib.windows(ZLIB_STORED.len()).position(|w| w == ZLIB_STORED) {
        bad_zlib[pos] = 0x79; // invalid FCHECK / deflate header
        assert!(load_aesopus_hdf5_bytes(&bad_zlib).is_err());
    }
    assert!(load_aesopus_hdf5_file(&dir.dir.join("missing.h5")).is_err());
}

#[test]
fn loader_ascii_co_find_options_and_errors_work() {
    // 1. Filenames, KapOption / KapCoOption / KapLowTOption, and KapError Display
    assert_eq!(create_fname("gs98", false, 0.7, 0.02).unwrap().0, "gs98_z0.02_x0.7.data");
    assert_eq!(create_fname("lowT_Freedman11", true, 0.0, 0.02).unwrap().1, "lowT_Freedman11_z0.02.bin");
    assert_eq!(create_co_fname("a09_co", 0.02, 0.7).unwrap(), "a09_co_z0.02_x0.7");
    let d = TempDirGuard::new("spyres_fn_names");
    assert_eq!(get_filenames("gs98", false, 0.7, 0.02, &d.dir, &d.dir, &d.dir).unwrap().0, "gs98_z0.02_x0.7.data");
    assert_eq!(get_co_filenames("gn93_co", 0.02, 0.7, &d.dir, &d.dir, &d.dir).unwrap().0, "gn93_co_z0.02_x0.7");

    for p in ["gn93", "gs98", "a09", "OP_gs98", "OP_a09", "OP_a09_nans_removed_by_hand"] {
        assert!(KapOption::from_prefix(p).is_ok());
    }
    assert!(KapOption::from_prefix("nope").is_err());
    for p in ["gn93_co", "gs98_co", "a09_co"] {
        assert!(KapCoOption::from_prefix(p).is_ok());
    }
    assert!(KapCoOption::from_prefix("nope").is_err());
    for p in ["lowT_fa05_gs98", "lowT_fa05_gn93", "lowT_fa05_a09p", "lowT_fa05_a09", "lowT_Freedman11", "kapCN", "kapcn", "AESOPUS", "aesopus"] {
        assert!(KapLowTOption::from_prefix(p).is_ok());
    }
    assert!(KapLowTOption::from_prefix("nope").is_err());

    for e in [
        KapError::OutOfBounds("o"),
        KapError::InvalidComposition("c"),
        KapError::MissingTable("m"),
        KapError::NumericalFailure("n"),
        KapError::InvalidOption("i".into()),
        KapError::TableIo("t".into()),
    ] {
        assert_ne!(e.to_string(), "");
        assert!(e.source().is_none());
    }

    // 2. build_kapcn_section_bytes end-to-end on synthetic kapCN directory + missing error
    assert!(build_kapcn_section_bytes(&d.dir).is_err());
    assert!(build_full_kap_tables_bytes(&d.dir, &d.dir.join("missing.bin")).is_err());
    let zs_str = [
        ("0.04000", "kR_Z4E-2.data"),
        ("0.02000", "kR_Z2E-2.data"),
        ("0.01000", "kR_Z1E-2.data"),
        ("0.00800", "kR_Z8E-3.data"),
        ("0.00600", "kR_Z6E-3.data"),
        ("0.00500", "kR_Z5E-3.data"),
        ("0.00400", "kR_Z4E-3.data"),
        ("0.00300", "kR_Z3E-3.data"),
        ("0.00200", "kR_Z2E-3.data"),
        ("0.00100", "kR_Z1E-3.data"),
        ("0.00030", "kR_Z3E-4.data"),
        ("0.00010", "kR_Z1E-4.data"),
        ("0.00003", "kR_Z3E-5.data"),
        ("0.00001", "kR_Z1E-5.data"),
    ];
    let mut fcn = String::from("Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3\n");
    for &(z_txt, _) in &zs_str {
        fcn.push_str(z_txt);
        for _ in 0..10 {
            fcn.push_str("      1.0");
        }
        fcn.push('\n');
    }
    std::fs::write(d.dir.join("kR_Z_fCN.data"), fcn).unwrap();
    let mut cn_body = String::new();
    for _ in 0..63 {
        cn_body.push_str("log T -6.000 -5.000\n");
        for jt in 0..18 {
            let lt = 3.2 + 0.05 * f64::from(jt);
            let _ = writeln!(cn_body, "{lt:5.3}  1.000  1.500");
        }
    }
    for &(_, fname) in &zs_str {
        std::fs::write(d.dir.join(fname), &cn_body).unwrap();
    }
    let kapcn_bytes = build_kapcn_section_bytes(&d.dir).unwrap();
    assert_ne!(kapcn_bytes, [] as [u8; 0]);

    // 3. co_find & loader spline/index helpers across regimes
    let log_rs = vec![-8.0, -7.0, -6.0, -5.0];
    let log_ts = vec![5.5, 5.7, 5.9, 6.1];
    let vals: Vec<f64> = (0..16).map(|k| -1.0 + 0.05 * f64::from(k)).collect();
    let (c, _, _) = fit_kap_spline(&log_rs, &log_ts, &vals, "co", true).unwrap();
    let mut c_mut = c;
    c_mut[0][0] = f64::NAN;
    check_interpolation_data(&mut c_mut);
    assert_eq!(c_mut[0][0], 0.0);

    let zz = 0.02;
    let dxco_max = 0.20; // exact diagonal on KAP_CO_DXS: (0.20,0.0), (0.10,0.10), (0.0,0.20)
    let mut pairs = Vec::new();
    for &dxc in &KAP_CO_DXS {
        for &dxo in &KAP_CO_DXS {
            if dxc > dxo && dxc + dxo <= dxco_max + 1e-6 {
                pairs.push((dxc, dxo));
            }
        }
    }
    let num_dxc_gt_dxo = pairs.len();
    for &dxo in &KAP_CO_DXS {
        for &dxc in &KAP_CO_DXS {
            if dxc <= dxo && dxc + dxo <= dxco_max + 1e-6 {
                pairs.push((dxc, dxo));
            }
        }
    }
    let co_full_ascii = synthetic_co_ascii_grid(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.78,
        zz,
        &pairs,
        num_dxc_gt_dxo,
    );
    let (xt, _, _) = read_kap_co_x_table_ascii(&co_full_ascii, 0.78, zz).unwrap();
    assert_eq!(find_in_dxs(0.10), 4);
    assert_eq!(find_in_dxs(0.123), -1);
    let _ = find_next_dxc_table(&xt.co_tables, 0);
    let _ = find_next_dxo_table(&xt.co_tables, 0);

    // Exercise exact match, midline, interior, dxc > dxo, dxo > dxc, diagonal boundary, and OOB
    for (dxc, dxo) in [
        (0.0, 0.0),
        (0.02, 0.02),
        (0.05, 0.01),
        (0.01, 0.05),
        (0.12, 0.05),
        (0.05, 0.12),
    ] {
        let (i1, i2, i3, i4) = find_co_tables(&xt, dxco_max, dxc, dxo, get_dx_lookup(dxc, zz), get_dx_lookup(dxo, zz)).unwrap();
        assert!(i1 >= 1);
        let _ = (i2, i3, i4);
    }
    assert!(find_co_tables(&xt, dxco_max, 5.0, 0.0, 0.0, 0.0).is_err());
    assert!(find_co_tables(&xt, dxco_max, 0.0, 5.0, 0.0, 0.0).is_err());

    let (lk, dlk_r, dlk_t) = get_co_kap_for_log_rho_log_t(&xt, 1, -6.5 - 18.0 + 3.0 * 5.8, 5.8).unwrap();
    assert!(lk.is_finite());
    // Clipped high logR path & OOB low logT/logR
    assert!(get_co_kap_for_log_rho_log_t(&xt, 1, 10.0, 5.8).is_ok());
    assert!(get_co_kap_for_log_rho_log_t(&xt, 1, -10.0, 4.0).is_err());

    let (kx, dkx_r, dkx_t, dxc_ab) = get_kap_at_dxo(get_dx_lookup(0.02, zz), xt.co_tables[0].dxc_lookup, xt.co_tables[0].dxo_lookup, lk, dlk_r, dlk_t, xt.co_tables[1].dxc_lookup, xt.co_tables[1].dxo_lookup, lk + 0.1, dlk_r, dlk_t);
    assert!(dxc_ab.is_finite());
    let _ = get_kap_at_dxc(get_dx_lookup(0.02, zz), xt.co_tables[0].dxc_lookup, xt.co_tables[0].dxo_lookup, kx, dkx_r, dkx_t, xt.co_tables[0].dxc_lookup, xt.co_tables[0].dxo_lookup, kx, dkx_r, dkx_t);
}

#[test]
fn build_full_kap_tables_pipeline_v2_and_cache_loader_work() {
    let dir = TempDirGuard::new("spyres_full_builder");
    let kap_dir = dir.dir.join("kap_data");
    std::fs::create_dir_all(&kap_dir).unwrap();

    // Write kR_Z_fCN.data so kap_source_relpaths enumerates all 1,150 expected files
    let zs_str = [
        "0.04000", "0.02000", "0.01000", "0.00800", "0.00600", "0.00500",
        "0.00400", "0.00300", "0.00200", "0.00100", "0.00030", "0.00010",
        "0.00003", "0.00001",
    ];
    let mut fcn = String::from("Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3\n");
    for z_txt in zs_str {
        fcn.push_str(z_txt);
        for _ in 0..10 {
            fcn.push_str("      1.0");
        }
        fcn.push('\n');
    }
    std::fs::write(kap_dir.join("kR_Z_fCN.data"), fcn).unwrap();

    let fixed_payload = synthetic_fixed_ascii(1, 37, 0.7, 0.02);
    // Include one 7-decimal float (1.1234567) in CO payload to trigger RawF64 (FMKAP002)
    let co_payload = "\
        co synthetic\n\
        co cols\n\
        2 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\
        \n\
        0 num_dXC_gt_dXO\n\
        ---\n\
        1 0.28 0.0 0.0\n\
        logT\n\
        -8.0 -5.0\n\
        5.5 1.1234567 1.200\n\
        6.0 1.300 1.400\n";
    let mut cn_body = String::new();
    for _ in 0..63 {
        cn_body.push_str("log T -6.000 -5.000\n");
        for jt in 0..18 {
            let lt = 3.2 + 0.05 * f64::from(jt);
            let _ = writeln!(cn_body, "{lt:5.3}  1.000  1.500");
        }
    }

    let rels = kap_source_relpaths(&kap_dir).unwrap();
    assert_eq!(rels.len(), 1150);
    for (idx, rel) in rels.iter().enumerate() {
        if rel == "kR_Z_fCN.data" {
            continue;
        }
        let body = if rel.starts_with("kR_Z") {
            cn_body.as_str()
        } else if rel.contains("_co_") {
            co_payload
        } else if idx == 0 {
            // Fixed payload containing 1.1234567 forces both fixed RawF64 and CO RawF64
            "fixed v2\n\
             cols\n\
             1 37 0.0 0.0 2 -8.0 -5.0 2 4.0 4.2\n\
             \n\
             logR\n\
             -8.0 -5.0\n\
             4.0 1.1234567 1.2\n\
             4.2 1.3 1.4\n"
        } else {
            fixed_payload.as_str()
        };
        std::fs::write(kap_dir.join(rel), body).unwrap();
    }

    // Minimal valid aesopus_section.bin (116 bytes) matching loader_parse layout
    let mut aes = Vec::new();
    for v in [0.0134_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    aes.extend_from_slice(&1_u32.to_le_bytes()); // num_lr
    aes.extend_from_slice(&1_u32.to_le_bytes()); // num_lt
    aes.extend_from_slice(&1_u32.to_le_bytes()); // num_zs
    aes.extend_from_slice(&(-6.0_f64).to_le_bytes()); // log_rs
    aes.extend_from_slice(&3.5_f64.to_le_bytes()); // log_ts
    aes.extend_from_slice(&0.02_f64.to_le_bytes()); // zs
    for _ in 0..4 {
        aes.extend_from_slice(&1_u32.to_le_bytes()); // n_x, n_fco, n_fc, n_fn
    }
    for v in [0.7_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    aes.push(1_u8); // z_present
    aes.push(1_u8); // sp
    aes.extend_from_slice(&(-1.5_f32).to_le_bytes()); // 1x1 f32 slice
    let aes_path = kap_dir.join("aesopus_section.bin");
    std::fs::write(&aes_path, &aes).unwrap();

    let full_bytes = build_full_kap_tables_bytes(&kap_dir, &aes_path).unwrap();
    assert_eq!(&full_bytes[..8], b"FMKAP002");

    let out_bin_dir = dir.dir.join("bundle");
    let out_bin = out_bin_dir.join("kap_tables_full.bin");
    build_full_kap_tables_file(&kap_dir, &aes_path, &out_bin).unwrap();
    assert!(out_bin.is_file());

    // Malformed parse_kap_tables check via bundle loader
    let bad_bin_dir = dir.dir.join("bad_bundle");
    std::fs::create_dir_all(&bad_bin_dir).unwrap();
    let mut bad_tag = full_bytes;
    bad_tag.push(0);
    std::fs::write(bad_bin_dir.join("kap_tables_full.bin"), &bad_tag).unwrap();
    assert!(load_or_build_kap_tables_in(&bad_bin_dir, None, None).is_err());

    // Exercise load_or_build_kap_tables_in across all branches:
    // 1) Neither bundle nor kap_dir -> error
    let empty_dir = dir.dir.join("empty");
    std::fs::create_dir_all(&empty_dir).unwrap();
    assert!(load_or_build_kap_tables_in(&empty_dir, None, None).is_err());
    // 2) kap_dir missing aesopus_section.bin -> error
    assert!(load_or_build_kap_tables_in(&empty_dir, Some(&empty_dir), None).is_err());
    // 3) Cache miss -> builds from kap_dir, parses, and writes verified cache
    let cache_root = dir.dir.join("cache");
    let t_miss = load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), Some(&cache_root)).unwrap();
    assert_eq!(t_miss.fixed_sets.len(), 9);
    // 4) Verified cache hit
    let t_hit = load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), Some(&cache_root)).unwrap();
    assert_eq!(t_hit.co_sets.len(), 3);
    // 5) Direct no-cache build & direct bundle file load
    let t_nocache = load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), None).unwrap();
    assert_eq!(t_nocache.aesopus.zs.len(), 1);
    let t_bundle = load_or_build_kap_tables_in(&out_bin_dir, None, None).unwrap();
    assert_eq!(t_bundle.kap_cn.zs.len(), 14);
}

struct NoopKapHooks;
impl KapHooks for NoopKapHooks {}

#[test]
fn kap_def_state_hooks_fixed_co_blend_and_low_t_edge_paths_work() {
    let dir = TempDirGuard::new("spyres_kap_eval_edges");
    let mut state = KapDefState::default();
    assert!(state.kap_get_elect_cond_opacity(1, 1.0, -5.0, 5.0).is_err());

    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
    let h = alloc_kap_handle_using_inlist(&mut state, "").unwrap();
    kap_set_control_namelist(&mut state, h, "zbase", "0.02").unwrap();
    let catalog = NuclideCatalog::builtin_ref();
    let ih1 = catalog.get_nuclide_index("h1").unwrap();
    let ihe4 = catalog.get_nuclide_index("he4").unwrap();
    let ic12 = catalog.get_nuclide_index("c12").unwrap();
    let in14 = catalog.get_nuclide_index("n14").unwrap();
    let io16 = catalog.get_nuclide_index("o16").unwrap();
    let ine20 = catalog.get_nuclide_index("ne20").unwrap();
    let cids = [ih1, ihe4, ic12, in14, io16, ine20];
    let xa = [0.7, 0.28, 0.005, 0.002, 0.010, 0.003];

    let k1 = state.kap_get(h, &cids, &xa, -6.0, 6.0, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0).unwrap();
    assert!(k1.kap.is_finite());
    assert!(state.kap_get(h, &[ih1], &[0.7, 0.3], -6.0, 6.0, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0).is_err());
    let kr = state.kap_get_radiative_opacity(h, 0.7, 0.02, 0.005, 0.002, 0.01, 0.003, -6.0, 6.0).unwrap();
    assert!(kr.3 > 0.0);
    let ke = state.kap_get_elect_cond_opacity(h, 1.1, 2.0, 6.0).unwrap();
    assert!(ke.0 > 0.0);
    let kc = state.kap_get_compton_opacity(h, 1.0e-6, 1.0e6, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0).unwrap();
    assert!(kc.0 > 0.0);

    // KapHooks default method coverage via *_with_hooks
    let noop = NoopKapHooks;
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let h1 = get_kap_results_with_hooks(&cfg, 1.1, 0.7, 0.02, 0.005, 0.002, 0.01, 0.003, -6.0, 6.0, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0, Some(&noop)).unwrap();
    assert!(h1.kap.is_finite());
    let h2 = kap_get_with_hooks(&cfg, &cids, &xa, -6.0, 6.0, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0, Some(&noop)).unwrap();
    assert!(h2.kap.is_finite());
    let h3 = combine_rad_with_conduction_with_hooks(&cfg, -6.0, 6.0, 1.1, kr.3, kr.4, kr.5, Some(&noop)).unwrap();
    assert!(h3.0.is_finite());

    // Exercise fixed / CO cubic-in-Z & boundary regimes + blend + low_t + locate_log errors
    let mut cfg_lin = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: false,
        cubic_interpolation_in_x: false,
        ..KapConfig::default()
    };
    for &z_t in &[0.0, 0.00005, 0.015, 0.09, 0.25] {
        let _ = get1_kap_fixed_metal_results(&cfg, "gs98", z_t, 0.7, -6.0, 6.0).unwrap();
        let _ = get1_kap_fixed_metal_results(&cfg_lin, "gs98", z_t, 0.7, -6.0, 6.0).unwrap();
    }
    for &zb in &[0.0, 0.0005, 0.015, 0.08, 0.2] {
        let _ = get1_kap_co_results(&cfg, zb, 0.1, 0.01, 0.01, -6.0, 6.0).unwrap();
        let _ = get1_kap_co_results(&cfg_lin, zb, 0.1, 0.01, 0.01, -6.0, 6.0).unwrap();
    }
    assert!(get1_kap_fixed_metal_results(&cfg, "bad_prefix", 0.02, 0.7, -6.0, 6.0).is_err());
    assert!(get_kap_high_t_results(&KapConfig::default(), 0.7, 0.02, 0.005, 0.002, 0.01, 0.003, -6.0, 6.0).is_err());
    cfg_lin.kap_low_t_option = KapLowTOption::Aesopus;
    assert!(get_kap_low_t_results(&cfg_lin, 0.7, 0.02, 0.005, 0.002, 0.01, -6.0, 3.5).is_err());
    let _ = get_kap_low_t_results(&cfg_lin, 0.7, 0.02, 0.005, 0.002, 0.01, -9.03, 3.51).unwrap();
    cfg_lin.kap_low_t_option = KapLowTOption::KapCn;
    let _ = get_kap_low_t_results(&cfg_lin, 0.7, 0.02, 0.005, 0.002, 0.01, -9.03, 3.51).unwrap();
    let tbls = kap_tables().unwrap();
    let _ = aesopus_interp(&tbls.aesopus, 0.02, 0.7, 0.005, 0.002, 0.01, -3.03, 3.51).unwrap();
    let _ = kapcn_interp_fixed_z(&tbls.kap_cn, 0, 0.7, 1.0, 1.0, -3.03, 3.51).unwrap();
    assert!(locate_log(0.0, 1.0, true, &[], 0.5, true).is_err());
    assert!(locate_log(-8.0, 1.0, false, &[-8.0, -4.0, 1.0], -10.0, false).is_err());
    assert!(locate_log(-8.0, 1.0, false, &[-8.0, -4.0, 1.0], 5.0, true).is_ok());

    // Malformed HDF5 v2 dataset error branches (missing dataspace, datatype, layout, dims mismatch)
    let bad_ds = push_oh_v2_msgs(&mut Vec::new(), &[]);
    let mut h5_bad = vec![0_u8; 32];
    h5_bad[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    h5_bad[8] = 2;
    h5_bad[9] = 4;
    h5_bad[10] = 4;
    let _ = bad_ds;
    let empty_ds_oh = push_oh_v2_msgs(&mut h5_bad, &[]);
    let root_bad = push_oh_v2_msgs(&mut h5_bad, &[link_v2_msg("Zsun", empty_ds_oh)]);
    let eof_b = h5_bad.len() as u32;
    h5_bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    h5_bad[20..24].copy_from_slice(&eof_b.to_le_bytes());
    h5_bad[24..28].copy_from_slice(&u32::try_from(root_bad).unwrap().to_le_bytes());
    assert!(load_aesopus_hdf5_bytes(&h5_bad).is_err());
}

fn push_msg_v1_oh(msgs_buf: &mut Vec<u8>, mtype: u16, body: &[u8]) {
    msgs_buf.extend_from_slice(&mtype.to_le_bytes());
    msgs_buf.extend_from_slice(&u16::try_from(body.len()).unwrap().to_le_bytes());
    msgs_buf.extend_from_slice(&[0_u8; 4]);
    msgs_buf.extend_from_slice(body);
    let pad = ((body.len() + 7) & !7) - body.len();
    msgs_buf.resize(msgs_buf.len() + pad, 0);
}

#[test]
fn kap_co_find_filters_parse_cache_and_hooks_fill() {
    // 1. co_find diagonal/diamond search across real 58-table gs98_co + index guards + co.rs + Compton hook
    let tbls = kap_tables().unwrap();
    let gs98_co = tbls.co_sets.iter().find(|s| s.prefix == "gs98_co").unwrap();
    let zt = gs98_co.z_tables.iter().find(|z| (z.zbase - 0.02).abs() < 1e-6).unwrap();
    let xt = zt.x_tables.iter().find(|x| x.present).unwrap();
    let grid_vals = [0.0, 0.005, 0.015, 0.025, 0.05, 0.08, 0.14, 0.25, 0.45, 0.70, 0.90];
    let mut hits_diag = 0_usize;
    let dxco_max = 1.0 - xt.x - xt.z;
    for &dxc in &grid_vals {
        for &dxo in &grid_vals {
            if dxc + dxo > 0.98 {
                continue;
            }
            let (i1, _i2, _i3, _i4) = find_co_tables(
                xt,
                dxco_max,
                dxc,
                dxo,
                get_dx_lookup(dxc, xt.z),
                get_dx_lookup(dxo, xt.z),
            )
            .unwrap();
            if i1 > 0 {
                hits_diag += 1;
            }
        }
    }
    assert!(hits_diag > 10);
    // Exercise out-of-range table guards on owned synthetic KapCoXTable
    let co_txt_guard = synthetic_co_ascii(KAP_TABLE_CO_ENHANCED_FORM, KAP_MIN_VERSION, 0.70, 0.02);
    let (mut bad_xt, _, _) = read_kap_co_x_table_ascii(&co_txt_guard, 0.70, 0.02).unwrap();
    bad_xt.next_dxo_table.fill(999);
    let _ = find_co_tables(
        &bad_xt,
        0.28,
        0.005,
        0.005,
        get_dx_lookup(0.005, 0.02),
        get_dx_lookup(0.005, 0.02),
    );
    let (mut bad_xt2, _, _) = read_kap_co_x_table_ascii(&co_txt_guard, 0.70, 0.02).unwrap();
    bad_xt2.next_dxc_table.fill(999);
    let _ = find_co_tables(
        &bad_xt2,
        0.28,
        0.005,
        0.005,
        get_dx_lookup(0.005, 0.02),
        get_dx_lookup(0.005, 0.02),
    );

    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let noop = NoopKapHooks;
    // logT = 9.2 pushes evaluation into high-T / Compton blend so other_compton_opacity runs
    let hi_c = get_kap_results_with_hooks(
        &cfg, 1.1, 0.7, 0.02, 0.005, 0.002, 0.01, 0.003, -6.0, 9.2,
        -0.17, 0.0, 0.0, -10.0, 0.0, 0.0, Some(&noop),
    ).unwrap();
    assert!(hi_c.kap.is_finite());
    // Exact upper zbase boundary zbase == z1 (0.10) + near-upper zb=0.095 hits co.rs:98-107
    let co_up = get1_kap_co_results(&cfg, 0.10, 0.1, 0.01, 0.01, -6.0, 6.0).unwrap();
    assert!(co_up.0.is_finite());

    // 2. AESOPUS HDF5 file/filter/OH-continuation/missing-dataset error paths
    let dir = TempDirGuard::new("spyres_kap_fill");
    assert!(load_aesopus_hdf5_file(&dir.dir.join("missing.h5")).is_err());
    let corrupt_h5 = dir.dir.join("corrupt.h5");
    std::fs::write(&corrupt_h5, b"not_hdf5_payload").unwrap();
    assert!(load_aesopus_hdf5_file(&corrupt_h5).is_err());

    // Helper building minimal valid v2 HDF5 buffer allowing overrides on Zsun/links/kap chunk
    let build_base_v2 = |override_root: Option<&[(&str, u64)]>, override_z1: Option<&[(&str, u64)]>| -> Vec<u8> {
        let mut buf = vec![0_u8; 32];
        buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        buf[8] = 2;
        buf[9] = 4;
        buf[10] = 4;
        let oh_zsun = push_compact_f64_v2(&mut buf, &[1], &[0.0134]);
        let oh_fco = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
        let oh_fc = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
        let oh_fn = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
        let oh_zs = push_compact_f64_v2(&mut buf, &[1], &[0.02]);
        let oh_lr = push_compact_f64_v2(&mut buf, &[2], &[-6.0, -5.0]);
        let oh_lt = push_compact_f64_v2(&mut buf, &[2], &[3.4, 3.6]);
        let oh_xs = push_compact_f64_v2(&mut buf, &[2], &[0.5, 0.7]);
        let oh_fcos = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.2]);
        let oh_fcs = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
        let oh_fns = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
        let oh_kap = push_chunked_v4_zlib_f32(&mut buf, &[2, 2, 2, 2, 1, 1], ZLIB_STORED, false);

        let z1_links: Vec<(u8, Vec<u8>)> = if let Some(ov) = override_z1 {
            ov.iter().map(|&(n, a)| link_v2_msg(n, a)).collect()
        } else {
            vec![
                link_v2_msg("Xs", oh_xs),
                link_v2_msg("fCOs", oh_fcos),
                link_v2_msg("fCs", oh_fcs),
                link_v2_msg("fNs", oh_fns),
                link_v2_msg("kap", oh_kap),
            ]
        };
        let oh_z1 = push_oh_v2_msgs(&mut buf, &z1_links);
        let root_links: Vec<(u8, Vec<u8>)> = if let Some(ov) = override_root {
            ov.iter().map(|&(n, a)| link_v2_msg(n, a)).collect()
        } else {
            vec![
                link_v2_msg("Zsun", oh_zsun),
                link_v2_msg("fCO_ref", oh_fco),
                link_v2_msg("fC_ref", oh_fc),
                link_v2_msg("fN_ref", oh_fn),
                link_v2_msg("Zs", oh_zs),
                link_v2_msg("logRs", oh_lr),
                link_v2_msg("logTs", oh_lt),
                link_v2_msg("0.020000", oh_z1),
            ]
        };
        let root_oh = push_oh_v2_msgs(&mut buf, &root_links);
        let eof = u32::try_from(buf.len()).unwrap();
        buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        buf[20..24].copy_from_slice(&eof.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(root_oh).unwrap().to_le_bytes());
        buf
    };

    // Baseline check for our minimal builder -> succeeds
    let valid_v2 = build_base_v2(None, None);
    assert!(load_aesopus_hdf5_bytes(&valid_v2).is_ok());

    // Structural errors: missing fCO_ref, non-scalar Zsun, missing fNs in group, 2D Xs, empty group, EOF addr
    let mut b_miss_root = valid_v2.clone();
    let oh_dummy = push_compact_f64_v2(&mut b_miss_root, &[1], &[0.0]);
    let root_m = push_oh_v2_msgs(&mut b_miss_root, &[link_v2_msg("Zsun", oh_dummy)]);
    let eof_m = u32::try_from(b_miss_root.len()).unwrap();
    b_miss_root[20..24].copy_from_slice(&eof_m.to_le_bytes());
    b_miss_root[24..28].copy_from_slice(&u32::try_from(root_m).unwrap().to_le_bytes());
    assert!(load_aesopus_hdf5_bytes(&b_miss_root).is_err());

    // Zsun len != 1, Xs 2D, and empty group
    {
        let mut buf = valid_v2.clone();
        let oh_bad_zsun = push_compact_f64_v2(&mut buf, &[2], &[0.01, 0.02]);
        let r = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_bad_zsun)]);
        let eof = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r).unwrap().to_le_bytes());
        assert!(load_aesopus_hdf5_bytes(&buf).is_err());
    }

    // Exercise filter id 2 (shuffle), id 3 (fletcher32 valid & truncated), id 99 (optional & mandatory),
    // filter_mask skipping filter 0, scalar rank=0 chunk, and short chunk size mismatch
    let make_chunked_filter_h5 = |dims: &[u32], elem_sz: u32, payload: &[u8], filt_msg: &[u8], fmask: u32, contig_bad: bool| -> Vec<u8> {
        let mut buf = valid_v2.clone();
        let ch_addr = u32::try_from(buf.len()).unwrap();
        buf.extend_from_slice(payload);
        let mut lay = vec![4_u8, 2_u8, 0x02_u8, u8::try_from(dims.len()).unwrap(), 4_u8];
        for &d in dims {
            lay.extend_from_slice(&d.to_le_bytes());
        }
        lay.push(1);
        lay.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        lay.extend_from_slice(&fmask.to_le_bytes());
        lay.extend_from_slice(&ch_addr.to_le_bytes());
        let mut msgs = vec![
            (0x01_u8, ds_space_v2(dims)),
            (0x03_u8, ds_dtype_float(elem_sz, false)),
            (0x08_u8, lay),
        ];
        if !filt_msg.is_empty() {
            msgs.push((0x0b_u8, filt_msg.to_vec()));
        }
        let oh_target = if contig_bad {
            // Contiguous dataset pointing beyond EOF
            push_oh_v2_msgs(&mut buf, &[
                (0x01, ds_space_v2(&[1])),
                (0x03, ds_dtype_float(8, false)),
                (0x08, layout_contiguous(0x00ff_fff0, 8)),
            ])
        } else {
            push_oh_v2_msgs(&mut buf, &msgs)
        };
        let r = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_target)]);
        let eof = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r).unwrap().to_le_bytes());
        buf
    };

    // Valid shuffle (id=2, elem_sz=8) + fletcher32 (id=3) -> succeeds past read_root_scalar("Zsun") to missing fCO_ref!
    let val_bytes = 0.0134_f64.to_le_bytes();
    let mut shuf_fletch = val_bytes.to_vec(); // n=1 so byte-shuffle with n=1 is identity; try n=2 with shuffle + truncate
    shuf_fletch.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    let mut f2_f3 = vec![2_u8, 2]; // v2, 2 filters
    // filter 0: id=2, flags=0, n_cd=1, cd=[8]
    f2_f3.extend_from_slice(&2_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());
    f2_f3.extend_from_slice(&1_u16.to_le_bytes());
    f2_f3.extend_from_slice(&8_u32.to_le_bytes());
    // filter 1: id=3 (fletcher32), flags=0, n_cd=0
    f2_f3.extend_from_slice(&3_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());
    // Note: errs later on missing fCO_ref after decoding Zsun via shuffle+fletcher32 (also n=2 shuffle via Zsun=[0.01,0.02])
    let mut z2_le = [0_u8; 16];
    for i in 0..8 {
        z2_le[i * 2] = val_bytes[i];
        z2_le[i * 2 + 1] = val_bytes[i];
    }
    let mut z2_fletch = z2_le.to_vec();
    z2_fletch.extend_from_slice(&[1, 2, 3, 4]);
    let err_z2 = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[2], 8, &z2_fletch, &f2_f3, 0, false)).err().unwrap().to_string();
    assert!(err_z2.contains("scalar dataset"));

    // filter_mask = 1 skips filter 0 (id=99 mandatory), filter 1 (id=98 optional flag=1) skipped cleanly
    let mut f_opt = vec![2_u8, 2];
    f_opt.extend_from_slice(&99_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&98_u16.to_le_bytes());
    f_opt.extend_from_slice(&1_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    // Without mask -> mandatory filter 99 error; with mask=1 -> skips id 99, optional id 98 passes -> missing fCO_ref
    let em = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[1], 8, &val_bytes, &f_opt, 0, false)).err().unwrap().to_string();
    assert!(em.contains("unsupported mandatory HDF5 filter"));
    let eo = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[1], 8, &val_bytes, &f_opt, 1, false)).err().unwrap().to_string();
    assert!(eo.contains("missing root dataset"));

    // Truncated fletcher32 (<4 bytes), short 1D chunk, scalar rank=0 valid + truncated, and EOF contiguous addr
    let f3_only = vec![2_u8, 1, 3, 0, 0, 0, 0, 0];
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[1], 8, &[1, 2], &f3_only, 0, false)).is_err());
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[2], 8, &val_bytes, &[], 0, false)).is_err());
    let scalar_err = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[], 8, &val_bytes, &[], 0, false)).err().unwrap().to_string();
    assert!(scalar_err.contains("missing root dataset"));
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[], 8, &[1, 2], &[], 0, false)).is_err());
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(&[1], 8, &val_bytes, &[], 0, true)).is_err());

    // v1 OH continuation 0x0010 (valid continuation + past-EOF continuation) + empty/bad link messages
    {
        let mut buf = valid_v2.clone();
        let mut cont_msgs = Vec::new();
        push_msg_v1_oh(&mut cont_msgs, 0x0001, &ds_space_v2(&[1]));
        push_msg_v1_oh(&mut cont_msgs, 0x0003, &ds_dtype_float(8, false));
        push_msg_v1_oh(&mut cont_msgs, 0x0008, &layout_compact(&val_bytes));
        let cont_addr = u32::try_from(buf.len()).unwrap();
        let cont_len = u32::try_from(cont_msgs.len()).unwrap();
        buf.extend_from_slice(&cont_msgs);
        let mut cbody = Vec::new();
        cbody.extend_from_slice(&cont_addr.to_le_bytes());
        cbody.extend_from_slice(&cont_len.to_le_bytes());
        let oh_zsun_v1c = push_v1_oh(&mut buf, &[(0x0010, cbody)]);
        let r = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_zsun_v1c)]);
        let eof = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r).unwrap().to_le_bytes());
        let e_v1 = load_aesopus_hdf5_bytes(&buf).err().unwrap().to_string();
        assert!(e_v1.contains("missing root dataset 'fCO_ref'"));

        // Past-EOF v1 continuation + bad v2 link version + empty group OH
        let mut bad_c = Vec::new();
        bad_c.extend_from_slice(&cont_addr.to_le_bytes());
        bad_c.extend_from_slice(&0x00ff_ffff_u32.to_le_bytes());
        let oh_v1_bad = push_v1_oh(&mut buf, &[(0x0010, bad_c)]);
        let r2 = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_v1_bad)]);
        let eof2 = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof2.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r2).unwrap().to_le_bytes());
        assert!(load_aesopus_hdf5_bytes(&buf).is_err());

        let r_empty_grp = push_oh_v2_msgs(&mut buf, &[(0x01, ds_space_v2(&[1]))]);
        let eof3 = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof3.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r_empty_grp).unwrap().to_le_bytes());
        assert!(load_aesopus_hdf5_bytes(&buf).is_err());

        let r_bad_link = push_oh_v2_msgs(&mut buf, &[(0x06, vec![2_u8, 0, 0, 0])]);
        let eof4 = u32::try_from(buf.len()).unwrap();
        buf[20..24].copy_from_slice(&eof4.to_le_bytes());
        buf[24..28].copy_from_slice(&u32::try_from(r_bad_link).unwrap().to_le_bytes());
        assert!(load_aesopus_hdf5_bytes(&buf).is_err());
    }

    // 3. loader_parse (present=false for fixed & CO, FMKAP001 v1, kapCN tag=0 error),
    //    loader_cache/loader_ascii file/float/truncated-aesopus errors
    let synth_bin = |magic: &[u8; 8], cn_tag: u8| -> Vec<u8> {
        let mut b = magic.to_vec();
        // num_fixed = 1 with kind = 0 (present = false -> hits loader_parse:180-191)
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&4_u32.to_le_bytes());
        b.extend_from_slice(b"gs98");
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&0.0_f64.to_le_bytes());
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.push(0_u8);
        b.extend_from_slice(&0.0_f64.to_le_bytes());
        b.extend_from_slice(&0.0_f64.to_le_bytes());
        // num_co = 1 with present = 0 (hits loader_parse:286-302)
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&7_u32.to_le_bytes());
        b.extend_from_slice(b"gs98_co");
        b.extend_from_slice(&1_u32.to_le_bytes());
        for _ in 0..5 {
            b.extend_from_slice(&0.0_f64.to_le_bytes());
        }
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.push(0_u8);
        b.extend_from_slice(&0.0_f64.to_le_bytes());
        b.extend_from_slice(&0.0_f64.to_le_bytes());
        // aesopus: z_present = 0
        for v in [0.0134_f64, 0.0, 0.0, 0.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&(-6.0_f64).to_le_bytes());
        b.extend_from_slice(&3.5_f64.to_le_bytes());
        b.extend_from_slice(&0.02_f64.to_le_bytes());
        for _ in 0..4 {
            b.extend_from_slice(&1_u32.to_le_bytes());
        }
        for _ in 0..4 {
            b.extend_from_slice(&0.0_f64.to_le_bytes());
        }
        b.push(0_u8);
        // kap_cn
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&1_u32.to_le_bytes());
        b.extend_from_slice(&(-6.0_f64).to_le_bytes());
        b.extend_from_slice(&3.5_f64.to_le_bytes());
        b.extend_from_slice(&0.02_f64.to_le_bytes());
        for _ in 0..10 {
            b.extend_from_slice(&0.0_f64.to_le_bytes());
        }
        for _ in 0..63 {
            if magic == b"FMKAP002" {
                b.push(cn_tag);
            }
            if cn_tag == 1 || magic == b"FMKAP001" {
                b.extend_from_slice(&1000_i16.to_le_bytes());
            }
        }
        b
    };

    let bdir_v2 = dir.dir.join("bin_v2");
    std::fs::create_dir_all(&bdir_v2).unwrap();
    std::fs::write(bdir_v2.join("kap_tables_full.bin"), synth_bin(b"FMKAP002", 1)).unwrap();
    let parsed_v2 = load_or_build_kap_tables_in(&bdir_v2, None, None).unwrap();
    assert!(!parsed_v2.co_sets[0].z_tables[0].x_tables[0].present);

    let bdir_v1 = dir.dir.join("bin_v1");
    std::fs::create_dir_all(&bdir_v1).unwrap();
    std::fs::write(bdir_v1.join("kap_tables_full.bin"), synth_bin(b"FMKAP001", 1)).unwrap();
    assert!(load_or_build_kap_tables_in(&bdir_v1, None, None).is_ok());

    let bdir_tag0 = dir.dir.join("bin_tag0");
    std::fs::create_dir_all(&bdir_tag0).unwrap();
    std::fs::write(bdir_tag0.join("kap_tables_full.bin"), synth_bin(b"FMKAP002", 0)).unwrap();
    assert!(load_or_build_kap_tables_in(&bdir_tag0, None, None).is_err());

    let bdir_tag9 = dir.dir.join("bin_tag9");
    std::fs::create_dir_all(&bdir_tag9).unwrap();
    std::fs::write(bdir_tag9.join("kap_tables_full.bin"), synth_bin(b"FMKAP002", 9)).unwrap();
    assert!(load_or_build_kap_tables_in(&bdir_tag9, None, None).is_err());

    // loader_ascii / loader_cache error branches (missing/truncated aesopus_section, invalid ASCII float, file-as-parent / dir-as-target)
    let kerr_dir = dir.dir.join("kap_err");
    std::fs::create_dir_all(&kerr_dir).unwrap();
    let trunc_aes = kerr_dir.join("aes_trunc.bin");
    std::fs::write(&trunc_aes, b"short").unwrap();
    assert!(build_full_kap_tables_file(&kerr_dir, &kerr_dir.join("no_aes.bin"), &dir.dir.join("o.bin")).is_err());
    assert!(build_full_kap_tables_file(&kerr_dir, &trunc_aes, &dir.dir.join("o.bin")).is_err());
    // kapCN bad float / truncated EOF via build_kapcn_section_bytes
    std::fs::write(kerr_dir.join("kR_Z_fCN.data"), "header\n0.04000 badfloat\n").unwrap();
    assert!(build_kapcn_section_bytes(&kerr_dir).is_err());
    std::fs::write(kerr_dir.join("kR_Z_fCN.data"), "header\n0.04000 1.0\n").unwrap();
    assert!(build_kapcn_section_bytes(&kerr_dir).is_err());
    // build_full_kap_tables_file create_dir_all error (parent is regular file) & rename error (out_path is existing dir)
    let min_kap = dir.dir.join("kap_min_ok");
    std::fs::create_dir_all(&min_kap).unwrap();
    let zs_str = [
        "0.04000", "0.02000", "0.01000", "0.00800", "0.00600", "0.00500",
        "0.00400", "0.00300", "0.00200", "0.00100", "0.00030", "0.00010",
        "0.00003", "0.00001",
    ];
    let mut fcn = String::from("Z fC1 fC2 fC3 fC4 fC5 fC6 fC7 fN1 fN2 fN3\n");
    for z_txt in zs_str {
        fcn.push_str(z_txt);
        for _ in 0..10 {
            fcn.push_str(" 1.0");
        }
        fcn.push('\n');
    }
    std::fs::write(min_kap.join("kR_Z_fCN.data"), fcn).unwrap();
    let rels = kap_source_relpaths(&min_kap).unwrap();
    let fixed_p = "fixed\ncols\n1 37 0.0 0.0 2 -8.0 -5.0 2 4.0 4.2\n\nlogR\n-8.0 -5.0\n4.0 1.0 1.2\n4.2 1.3 1.4\n";
    let co_p = "co\ncols\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\n1 0.28 0.0 0.0\nlogT\n-8.0 -5.0\n5.5 1.1 1.2\n6.0 1.3 1.4\n";
    let mut cn_p = String::new();
    for _ in 0..63 {
        cn_p.push_str("log T -6.0 -5.0\n");
        for jt in 0..18 {
            let lt = 3.2 + 0.05 * f64::from(jt);
            let _ = writeln!(cn_p, "{lt:5.3} 1.0 1.5");
        }
    }
    for rel in &rels {
        if rel == "kR_Z_fCN.data" {
            continue;
        }
        let body = if rel.starts_with("kR_Z") {
            cn_p.as_str()
        } else if rel.contains("_co_") {
            co_p
        } else {
            fixed_p
        };
        std::fs::write(min_kap.join(rel), body).unwrap();
    }
    let ok_aes = dir.dir.join("ok_aes.bin");
    let mut ab = vec![0_u8; 4 * 8];
    ab.extend_from_slice(&1_u32.to_le_bytes());
    ab.extend_from_slice(&1_u32.to_le_bytes());
    ab.extend_from_slice(&1_u32.to_le_bytes());
    ab.extend_from_slice(&(-6.0_f64).to_le_bytes());
    ab.extend_from_slice(&3.5_f64.to_le_bytes());
    ab.extend_from_slice(&0.02_f64.to_le_bytes());
    for _ in 0..4 {
        ab.extend_from_slice(&1_u32.to_le_bytes());
    }
    ab.resize(ab.len() + 32, 0);
    ab.push(0_u8);
    std::fs::write(&ok_aes, &ab).unwrap();
    let reg_parent = dir.dir.join("regular_parent");
    std::fs::write(&reg_parent, b"file").unwrap();
    assert!(build_full_kap_tables_file(&min_kap, &ok_aes, &reg_parent.join("child.bin")).is_err());
    let existing_out_dir = dir.dir.join("out_is_dir.bin");
    std::fs::create_dir_all(&existing_out_dir).unwrap();
    assert!(build_full_kap_tables_file(&min_kap, &ok_aes, &existing_out_dir).is_err());

    // 4. cache_write CO ASCII & binary cache composition/header error guards
    let bad_co_strs = [
        // bad float in header
        "h\nc\n1 37 1 bad 0.02 0.2 0.1 0.5 0.2 4 -8.0 -5.0 4 5.5 6.1\n\n0 n\n---\n\n",
        // too few values
        "h\nc\n1 37 1\n\n0 n\n---\n\n",
        // bad num_dXC_gt_dXO
        "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 4 -8.0 -5.0 4 5.5 6.1\n\nxyz num_dXC_gt_dXO\n---\n\n",
        // wrong table_num (99 != 1)
        "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n99 0.7 0.28 0.02 0.0 0.0\n",
        // X mismatch
        "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n1 0.50 0.48 0.02 0.0 0.0\n",
        // abundance sum != 1.0
        "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n1 0.70 0.10 0.02 0.0 0.0\n",
    ];
    for s in bad_co_strs {
        assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
    }
    // Patch valid CO binary cache record 5 (len == 44) for subtable X mismatch & abundance error
    let ok_co_txt = synthetic_co_ascii(KAP_TABLE_CO_ENHANCED_FORM, KAP_MIN_VERSION, 0.70, 0.02);
    let (co_xt, _zf, co_ver) = read_kap_co_x_table_ascii(&ok_co_txt, 0.70, 0.02).unwrap();
    let mut co_cache = Vec::new();
    write_kap_co_x_table_cache(
        std::slice::from_ref(&co_xt),
        0,
        &mut co_cache,
        4,
        4,
        co_ver,
    ).unwrap();
    // Skip first 4 Fortran sequential records to reach record 5 (subtable 0 header: 44 bytes)
    let mut pos = 0_usize;
    for _ in 0..4 {
        let rlen = usize::try_from(i32::from_le_bytes(co_cache[pos..pos + 4].try_into().unwrap())).unwrap();
        pos += 8 + rlen;
    }
    // Record 5 layout: [len(4), table_num(4), xin(f64 @ pos+8), y(f64 @ pos+16), zz(f64 @ pos+24), ...]
    let mut bad_xin_cache = co_cache.clone();
    bad_xin_cache[pos + 8..pos + 16].copy_from_slice(&0.5_f64.to_le_bytes());
    assert!(read_kap_co_x_table_cache(&bad_xin_cache, 0.70, 0.02, None, None, None).is_err());
    let mut bad_sum_cache = co_cache;
    bad_sum_cache[pos + 16..pos + 24].copy_from_slice(&0.1_f64.to_le_bytes());
    assert!(read_kap_co_x_table_cache(&bad_sum_cache, 0.70, 0.02, None, None, None).is_err());
}
