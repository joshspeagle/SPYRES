// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-condition coverage tests for `spyres_kap` cache I/O, `&kap`
//! namelist/controls I/O, `AESOPUS` HDF5 & DEFLATE decoding, ASCII/CO table
//! helpers, and `KapError`/`KapOption`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names
)]

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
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
use spyres_kap::{
    KapCoOption, KapConfig, KapError, KapHooks, KapLowTOption, KapOption,
};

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

const KAPCN_Z_FILES: [(&str, &str); 14] = [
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

struct NoopKapHooks;
impl KapHooks for NoopKapHooks {}

// ---------------------------------------------------------------------------
// Shared synthetic table, namelist, and HDF5 fixture builders
// ---------------------------------------------------------------------------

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

fn build_full_co_diamond_table() -> spyres_kap::loader::KapCoXTable {
    let zz = 0.02;
    let dxco_max = 0.20;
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
    let txt = synthetic_co_ascii_grid(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.78,
        zz,
        &pairs,
        num_dxc_gt_dxo,
    );
    read_kap_co_x_table_ascii(&txt, 0.78, zz).unwrap().0
}

fn write_synthetic_kapcn_files(dir: &Path) -> String {
    let mut fcn = String::from(
        "Z            fC1      fC2      fC3      fC4      fC5      fC6      fC7      fN1      fN2      fN3\n",
    );
    for &(z_txt, _) in &KAPCN_Z_FILES {
        fcn.push_str(z_txt);
        for _ in 0..10 {
            fcn.push_str("      1.0");
        }
        fcn.push('\n');
    }
    std::fs::write(dir.join("kR_Z_fCN.data"), fcn).unwrap();
    let mut cn_body = String::new();
    for _ in 0..63 {
        cn_body.push_str("log T -6.000 -5.000\n");
        for jt in 0..18 {
            let lt = 3.2 + 0.05 * f64::from(jt);
            let _ = writeln!(cn_body, "{lt:5.3}  1.000  1.500");
        }
    }
    for &(_, fname) in &KAPCN_Z_FILES {
        std::fs::write(dir.join(fname), &cn_body).unwrap();
    }
    cn_body
}

fn minimal_aesopus_section_bytes(with_slice: bool) -> Vec<u8> {
    let mut aes = Vec::new();
    for v in [0.0134_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    aes.extend_from_slice(&1_u32.to_le_bytes());
    aes.extend_from_slice(&1_u32.to_le_bytes());
    aes.extend_from_slice(&1_u32.to_le_bytes());
    aes.extend_from_slice(&(-6.0_f64).to_le_bytes());
    aes.extend_from_slice(&3.5_f64.to_le_bytes());
    aes.extend_from_slice(&0.02_f64.to_le_bytes());
    for _ in 0..4 {
        aes.extend_from_slice(&1_u32.to_le_bytes());
    }
    for v in [0.7_f64, 0.0, 0.0, 0.0] {
        aes.extend_from_slice(&v.to_le_bytes());
    }
    if with_slice {
        aes.push(1_u8);
        aes.push(1_u8);
        aes.extend_from_slice(&(-1.5_f32).to_le_bytes());
    } else {
        aes.push(0_u8);
    }
    aes
}

fn populate_synthetic_kap_source_dir(kap_dir: &Path, trigger_raw_f64: bool) {
    std::fs::create_dir_all(kap_dir).unwrap();
    let cn_body = write_synthetic_kapcn_files(kap_dir);
    let fixed_payload = synthetic_fixed_ascii(1, 37, 0.7, 0.02);
    let co_payload = if trigger_raw_f64 {
        "\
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
        6.0 1.300 1.400\n"
    } else {
        "co\ncols\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\n1 0.28 0.0 0.0\nlogT\n-8.0 -5.0\n5.5 1.1 1.2\n6.0 1.3 1.4\n"
    };
    let fixed_first = if trigger_raw_f64 {
        "fixed v2\n\
         cols\n\
         1 37 0.0 0.0 2 -8.0 -5.0 2 4.0 4.2\n\
         \n\
         logR\n\
         -8.0 -5.0\n\
         4.0 1.1234567 1.2\n\
         4.2 1.3 1.4\n"
    } else {
        "fixed\ncols\n1 37 0.0 0.0 2 -8.0 -5.0 2 4.0 4.2\n\nlogR\n-8.0 -5.0\n4.0 1.0 1.2\n4.2 1.3 1.4\n"
    };

    let rels = kap_source_relpaths(kap_dir).unwrap();
    assert_eq!(rels.len(), 1150);
    for (idx, rel) in rels.iter().enumerate() {
        if rel == "kR_Z_fCN.data" {
            continue;
        }
        let body = if rel.starts_with("kR_Z") {
            cn_body.as_str()
        } else if rel.contains("_co_") {
            co_payload
        } else if idx == 0 || !trigger_raw_f64 {
            fixed_first
        } else {
            fixed_payload.as_str()
        };
        std::fs::write(kap_dir.join(rel), body).unwrap();
    }
    std::fs::write(
        kap_dir.join("aesopus_section.bin"),
        minimal_aesopus_section_bytes(true),
    )
    .unwrap();
}

fn synth_binary_bundle_bytes(magic: [u8; 8], cn_tag: u8) -> Vec<u8> {
    let mut b = magic.to_vec();
    b.extend_from_slice(&1_u32.to_le_bytes());
    b.extend_from_slice(&4_u32.to_le_bytes());
    b.extend_from_slice(b"gs98");
    b.extend_from_slice(&1_u32.to_le_bytes());
    b.extend_from_slice(&0.0_f64.to_le_bytes());
    b.extend_from_slice(&1_u32.to_le_bytes());
    b.push(0_u8);
    b.extend_from_slice(&0.0_f64.to_le_bytes());
    b.extend_from_slice(&0.0_f64.to_le_bytes());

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
        if &magic == b"FMKAP002" {
            b.push(cn_tag);
        }
        if cn_tag == 1 || &magic == b"FMKAP001" {
            b.extend_from_slice(&1000_i16.to_le_bytes());
        }
    }
    b
}

fn init_kap_state_with_handle(prefix: &str) -> (TempDirGuard, KapDefState, usize) {
    let dir = TempDirGuard::new(prefix);
    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
    let h = alloc_kap_handle_using_inlist(&mut state, "").unwrap();
    (dir, state, h)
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
    buf.push(2);
    buf.push(0x01);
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

fn push_contig_f64_v2(
    buf: &mut Vec<u8>,
    dims: &[u32],
    vals: &[f64],
    big_endian: bool,
) -> u64 {
    let addr = buf.len() as u32;
    for &v in vals {
        let bytes = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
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
    let mut layout =
        vec![4_u8, 2_u8, 0x02_u8, u8::try_from(dims.len()).unwrap(), 4_u8];
    for &d in dims {
        layout.extend_from_slice(&d.to_le_bytes());
    }
    layout.push(1);
    layout.extend_from_slice(
        &u32::try_from(zlib_bytes.len()).unwrap().to_le_bytes(),
    );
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

fn push_msg_v1_oh(msgs_buf: &mut Vec<u8>, mtype: u16, body: &[u8]) {
    msgs_buf.extend_from_slice(&mtype.to_le_bytes());
    msgs_buf.extend_from_slice(&u16::try_from(body.len()).unwrap().to_le_bytes());
    msgs_buf.extend_from_slice(&[0_u8; 4]);
    msgs_buf.extend_from_slice(body);
    let pad = ((body.len() + 7) & !7) - body.len();
    msgs_buf.resize(msgs_buf.len() + pad, 0);
}

fn push_v1_oh(buf: &mut Vec<u8>, msgs: &[(u16, Vec<u8>)]) -> u64 {
    let mut body = Vec::new();
    for (t, m) in msgs {
        push_msg_v1_oh(&mut body, *t, m);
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

fn set_v2_root(buf: &mut [u8], root_oh: u64) {
    let eof = u32::try_from(buf.len()).unwrap();
    buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    buf[20..24].copy_from_slice(&eof.to_le_bytes());
    buf[24..28].copy_from_slice(&u32::try_from(root_oh).unwrap().to_le_bytes());
}

fn push_v3_btree_node(buf: &mut Vec<u8>, level: u8, child_addr: u32, chunk_len: u32) -> u32 {
    let addr = buf.len() as u32;
    buf.extend_from_slice(b"TREE");
    buf.push(1);
    buf.push(level);
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&chunk_len.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for _ in 0..7 {
        buf.extend_from_slice(&0_u64.to_le_bytes());
    }
    buf.extend_from_slice(&child_addr.to_le_bytes());
    addr
}

fn push_v2_ochk_group(
    buf: &mut Vec<u8>,
    xs: u64,
    fcos: u64,
    fcs: u64,
    fns: u64,
    kap: u64,
) -> u64 {
    let ochk_addr = buf.len() as u32;
    let mut ochk_payload = Vec::new();
    for (name, oh) in [("fNs", fns), ("kap", kap)] {
        let (_, m) = link_v2_msg(name, oh);
        push_msg_v2(&mut ochk_payload, 0x06, &m);
    }
    let ochk_len = 4 + ochk_payload.len() + 4;
    buf.extend_from_slice(b"OCHK");
    buf.extend_from_slice(&ochk_payload);
    buf.extend_from_slice(&[0_u8; 4]);
    let mut cont_body = Vec::new();
    cont_body.extend_from_slice(&ochk_addr.to_le_bytes());
    cont_body
        .extend_from_slice(&u32::try_from(ochk_len).unwrap().to_le_bytes());
    push_oh_v2_msgs(
        buf,
        &[
            link_v2_msg("Xs", xs),
            link_v2_msg("fCOs", fcos),
            link_v2_msg("fCs", fcs),
            (0x10, cont_body),
        ],
    )
}

fn build_v2_multi_group_zlib_bytes() -> Vec<u8> {
    let mut buf = vec![0_u8; 32];
    buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    buf[8] = 2;
    buf[9] = 4;
    buf[10] = 4;

    let oh_zsun = push_compact_f64_v2(&mut buf, &[1], &[0.0134]);
    let oh_fco = push_contig_f64_v2(&mut buf, &[1], &[0.0], true);
    let oh_fc = push_contig_f64_v2(&mut buf, &[1], &[0.0], false);
    let oh_fn = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_zs = push_compact_f64_v2(&mut buf, &[2], &[0.02, 0.04]);
    let oh_logrs = push_compact_f64_v2(&mut buf, &[2], &[-6.0, -5.0]);
    let oh_logts = push_compact_f64_v2(&mut buf, &[2], &[3.4, 3.6]);

    let oh_xs1 = push_compact_f64_v2(&mut buf, &[2], &[0.5, 0.7]);
    let oh_fcos1 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.2]);
    let oh_fcs1 = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_fns1 = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let oh_kap1 =
        push_chunked_v4_zlib_f32(&mut buf, &[2, 2, 2, 2, 1, 1], ZLIB_FIXED, true);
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

    let oh_xs2 = push_compact_f64_v2(&mut buf, &[4], &[0.2, 0.4, 0.6, 0.8]);
    let oh_fcos2 = push_compact_f64_v2(&mut buf, &[4], &[0.0, 0.1, 0.2, 0.3]);
    let oh_fcs2 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.1]);
    let oh_fns2 = push_compact_f64_v2(&mut buf, &[2], &[0.0, 0.1]);

    let chunk_dyn_addr = buf.len() as u32;
    buf.extend_from_slice(ZLIB_DYN);
    let bt_leaf = push_v3_btree_node(
        &mut buf,
        0,
        chunk_dyn_addr,
        u32::try_from(ZLIB_DYN.len()).unwrap(),
    );
    let bt_root = push_v3_btree_node(&mut buf, 1, bt_leaf, 0);
    let mut lay_v3 = vec![3_u8, 2_u8, 7_u8];
    lay_v3.extend_from_slice(&bt_root.to_le_bytes());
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
    let oh_z2 =
        push_v2_ochk_group(&mut buf, oh_xs2, oh_fcos2, oh_fcs2, oh_fns2, oh_kap2);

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
    set_v2_root(&mut buf, root_oh);
    buf
}

fn build_v2_minimal_stored_bytes() -> Vec<u8> {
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
    let oh_kap = push_chunked_v4_zlib_f32(
        &mut buf,
        &[2, 2, 2, 2, 1, 1],
        ZLIB_STORED,
        false,
    );
    let oh_z1 = push_oh_v2_msgs(
        &mut buf,
        &[
            link_v2_msg("Xs", oh_xs),
            link_v2_msg("fCOs", oh_fcos),
            link_v2_msg("fCs", oh_fcs),
            link_v2_msg("fNs", oh_fns),
            link_v2_msg("kap", oh_kap),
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
            link_v2_msg("logRs", oh_lr),
            link_v2_msg("logTs", oh_lt),
            link_v2_msg("0.020000", oh_z1),
        ],
    );
    set_v2_root(&mut buf, root_oh);
    buf
}

fn push_v1_compact_f64(buf: &mut Vec<u8>, dims: &[u32], vals: &[f64]) -> u64 {
    let raw: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
    push_v1_oh(
        buf,
        &[
            (0x0001, ds_space_v2(dims)),
            (0x0003, ds_dtype_float(8, false)),
            (0x0008, layout_compact(&raw)),
        ],
    )
}

fn push_v0_snod_gtree(buf: &mut Vec<u8>, entries: &[(u32, u64)]) -> u32 {
    let snod = buf.len() as u32;
    buf.extend_from_slice(b"SNOD");
    buf.push(1);
    buf.push(0);
    buf.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for &(name_off, oh) in entries {
        buf.extend_from_slice(&name_off.to_le_bytes());
        buf.extend_from_slice(&u32::try_from(oh).unwrap().to_le_bytes());
        buf.extend_from_slice(&[0_u8; 24]);
    }
    let tree = buf.len() as u32;
    buf.extend_from_slice(b"TREE");
    buf.push(0);
    buf.push(0);
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&snod.to_le_bytes());
    tree
}

fn build_v0_symtab_bytes() -> Vec<u8> {
    let mut v0 = vec![0_u8; 72];
    v0[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    v0[8] = 0;
    v0[13] = 4;
    v0[14] = 4;
    let v1_zsun = push_v1_compact_f64(&mut v0, &[1], &[0.0134]);
    let v1_zero = push_v1_compact_f64(&mut v0, &[1], &[0.0]);
    let v1_zs = push_v1_compact_f64(&mut v0, &[1], &[0.02]);
    let v1_ax = push_v1_compact_f64(&mut v0, &[2], &[-6.0, -5.0]);
    let kap_undef = push_v1_oh(
        &mut v0,
        &[
            (0x0001, ds_space_v2(&[2, 2, 1, 1, 1, 1])),
            (0x0003, ds_dtype_float(4, false)),
            (0x0008, layout_contiguous(u32::MAX, 16)),
        ],
    );
    let v1_xs = push_v1_compact_f64(&mut v0, &[1], &[0.7]);
    let v1_one = push_v1_compact_f64(&mut v0, &[1], &[0.0]);
    let oh_zg = push_v1_oh(&mut v0, &[]);

    let heap_seg_addr = v0.len() as u32;
    let mut offsets = Vec::new();
    for name in [
        "Zsun", "fCO_ref", "fC_ref", "fN_ref", "Zs", "logRs", "logTs",
        "0.020000", "Xs", "fCOs", "fCs", "fNs", "kap",
    ] {
        offsets.push((v0.len() as u32) - heap_seg_addr);
        v0.extend_from_slice(name.as_bytes());
        v0.push(0);
    }
    let sub_heap_addr = v0.len() as u32;
    v0.extend_from_slice(b"HEAP\0\0\0\0");
    v0.extend_from_slice(&256_u32.to_le_bytes());
    v0.extend_from_slice(&0_u32.to_le_bytes());
    v0.extend_from_slice(&heap_seg_addr.to_le_bytes());

    let z_bt = push_v0_snod_gtree(
        &mut v0,
        &[
            (offsets[8], v1_xs),
            (offsets[9], v1_one),
            (offsets[10], v1_one),
            (offsets[11], v1_one),
            (offsets[12], kap_undef),
        ],
    );
    let mut z_sym_msg = Vec::new();
    z_sym_msg.extend_from_slice(&z_bt.to_le_bytes());
    z_sym_msg.extend_from_slice(&sub_heap_addr.to_le_bytes());
    let z_oh_sym = push_v1_oh(&mut v0, &[(0x0011, z_sym_msg)]);

    let r_bt = push_v0_snod_gtree(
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
    let eof_v0 = v0.len() as u32;
    v0[24..28].copy_from_slice(&0_u32.to_le_bytes());
    v0[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    v0[32..36].copy_from_slice(&eof_v0.to_le_bytes());
    v0[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    v0[44..48].copy_from_slice(&u32::try_from(oh_zg).unwrap().to_le_bytes());
    v0[48..52].copy_from_slice(&1_u32.to_le_bytes());
    v0[56..60].copy_from_slice(&r_bt.to_le_bytes());
    v0[60..64].copy_from_slice(&sub_heap_addr.to_le_bytes());
    v0
}

fn make_chunked_filter_h5(
    dims: &[u32],
    elem_sz: u32,
    payload: &[u8],
    filt_msg: &[u8],
    fmask: u32,
    contig_bad: bool,
) -> Vec<u8> {
    let mut buf = build_v2_minimal_stored_bytes();
    let ch_addr = u32::try_from(buf.len()).unwrap();
    buf.extend_from_slice(payload);
    let mut lay =
        vec![4_u8, 2_u8, 0x02_u8, u8::try_from(dims.len()).unwrap(), 4_u8];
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
        push_oh_v2_msgs(
            &mut buf,
            &[
                (0x01, ds_space_v2(&[1])),
                (0x03, ds_dtype_float(8, false)),
                (0x08, layout_contiguous(0x00ff_fff0, 8)),
            ],
        )
    } else {
        push_oh_v2_msgs(&mut buf, &msgs)
    };
    let r = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_target)]);
    set_v2_root(&mut buf, r);
    buf
}

fn patched_co_cache_record5_bytes(offset: usize, val: f64) -> Vec<u8> {
    let ok_txt = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.70,
        0.02,
    );
    let (co_xt, _, co_ver) =
        read_kap_co_x_table_ascii(&ok_txt, 0.70, 0.02).unwrap();
    let mut co_cache = Vec::new();
    write_kap_co_x_table_cache(
        std::slice::from_ref(&co_xt),
        0,
        &mut co_cache,
        4,
        4,
        co_ver,
    )
    .unwrap();
    let mut pos = 0_usize;
    for _ in 0..4 {
        let rlen = usize::try_from(i32::from_le_bytes(
            co_cache[pos..pos + 4].try_into().unwrap(),
        ))
        .unwrap();
        pos += 8 + rlen;
    }
    co_cache[pos + offset..pos + offset + 8]
        .copy_from_slice(&val.to_le_bytes());
    co_cache
}

// ---------------------------------------------------------------------------
// cache_write: fixed & CO ASCII / binary roundtrips, dbg_cache, prepare, errors
// ---------------------------------------------------------------------------

#[test]
fn read_kap_x_table_ascii_with_valid_table_parses_version_and_grid() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    assert_eq!(ver, KAP_MIN_VERSION);
    assert_eq!(tbl.log_rs.len(), 4);
}

#[test]
fn read_kap_x_table_ascii_with_wrong_form_returns_error() {
    assert!(read_kap_x_table_ascii(
        &synthetic_fixed_ascii(2, 37, 0.7, 0.02),
        0.7,
        0.02
    )
    .is_err());
}

#[test]
fn read_kap_x_table_ascii_with_old_version_returns_error() {
    assert!(read_kap_x_table_ascii(
        &synthetic_fixed_ascii(1, 10, 0.7, 0.02),
        0.7,
        0.02
    )
    .is_err());
}

#[test]
fn read_kap_x_table_ascii_with_mismatched_x_returns_error() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    assert!(read_kap_x_table_ascii(&asc, 0.5, 0.02).is_err());
}

#[test]
fn write_kap_x_table_cache_and_read_roundtrip_preserves_grid() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    let mut bin_buf = Vec::new();
    write_kap_x_table_cache(std::slice::from_ref(&tbl), 0, &mut bin_buf, ver, false)
        .unwrap();
    let rt =
        read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver), Some((4, 4)))
            .unwrap();
    assert_eq!(rt.log_rs, tbl.log_rs);
}

#[test]
fn write_kap_x_table_cache_with_oob_index_returns_missing_table() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    assert!(matches!(
        write_kap_x_table_cache(&[tbl], 9, &mut Vec::new(), ver, false),
        Err(KapError::MissingTable(_))
    ));
}

#[test]
fn read_kap_x_table_cache_with_version_mismatch_returns_error() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    let mut bin_buf = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut bin_buf, ver, false).unwrap();
    assert!(
        read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver + 1), Some((4, 4)))
            .is_err()
    );
}

#[test]
fn read_kap_x_table_cache_with_grid_size_mismatch_returns_error() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    let mut bin_buf = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut bin_buf, ver, false).unwrap();
    assert!(
        read_kap_x_table_cache(&bin_buf, 0.7, 0.02, Some(ver), Some((5, 4)))
            .is_err()
    );
}

#[test]
fn read_kap_x_table_cache_with_x_mismatch_returns_error() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    let mut bin_buf = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut bin_buf, ver, false).unwrap();
    assert!(read_kap_x_table_cache(&bin_buf, 0.5, 0.02, None, None).is_err());
}

#[test]
fn read_kap_x_table_cache_with_truncated_bytes_returns_error() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    let mut bin_buf = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut bin_buf, ver, false).unwrap();
    assert!(read_kap_x_table_cache(&bin_buf[..8], 0.7, 0.02, None, None).is_err());
}

#[test]
fn write_kap_x_table_cache_dbg_mode_formats_nonfinite_and_extreme_floats() {
    let asc = synthetic_fixed_ascii(
        KAP_TABLE_FIXED_METAL_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (mut tbl, ver) = read_kap_x_table_ascii(&asc, 0.7, 0.02).unwrap();
    tbl.x = 0.0;
    tbl.z = f64::NAN;
    tbl.log_r_min = f64::INFINITY;
    tbl.log_r_max = 1.25e120;
    let mut dbg_txt = Vec::new();
    write_kap_x_table_cache(&[tbl], 0, &mut dbg_txt, ver, true).unwrap();
    let dbg_str = String::from_utf8(dbg_txt).unwrap();
    assert!(dbg_str.contains("NaN"));
    assert!(dbg_str.contains("inf"));
}

#[test]
fn prepare_kap_x_table_with_read_later_defers_spline_data() {
    let dir = TempDirGuard::new("spyres_cache_later");
    let asc = dir.dir.join("fixed.data");
    let cache = dir.dir.join("fixed.bin");
    let tmp = dir.dir.join("fixed.bin.tmp");
    std::fs::write(
        &asc,
        synthetic_fixed_ascii(
            KAP_TABLE_FIXED_METAL_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    let later =
        prepare_kap_x_table(0.7, 0.02, true, &asc, Some(&cache), Some(&tmp))
            .unwrap();
    assert_eq!(later.log_rs, [] as [f64; 0]);
    assert!(later.spline_data().is_err());
}

#[test]
fn prepare_kap_x_table_writes_cache_then_reloads_on_hit() {
    let dir = TempDirGuard::new("spyres_cache_hit");
    let asc = dir.dir.join("fixed.data");
    let cache = dir.dir.join("fixed.bin");
    let tmp = dir.dir.join("fixed.bin.tmp");
    std::fs::write(
        &asc,
        synthetic_fixed_ascii(
            KAP_TABLE_FIXED_METAL_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    let loaded1 =
        prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), Some(&tmp))
            .unwrap();
    assert_eq!(loaded1.log_rs.len(), 4);
    assert!(cache.exists());
    let loaded_hit =
        prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), None).unwrap();
    assert_eq!(loaded_hit.log_ts.len(), 4);
}

#[test]
fn prepare_kap_x_table_with_corrupt_cache_rebuilds_from_ascii() {
    let dir = TempDirGuard::new("spyres_cache_corrupt");
    let asc = dir.dir.join("fixed.data");
    let cache = dir.dir.join("fixed.bin");
    std::fs::write(
        &asc,
        synthetic_fixed_ascii(
            KAP_TABLE_FIXED_METAL_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    std::fs::write(&cache, b"corrupt_cache").unwrap();
    let fallback =
        prepare_kap_x_table(0.7, 0.02, false, &asc, Some(&cache), None).unwrap();
    assert_eq!(fallback.log_rs.len(), 4);
}

#[test]
fn prepare_kap_x_table_with_missing_ascii_returns_error() {
    let dir = TempDirGuard::new("spyres_cache_miss");
    assert!(prepare_kap_x_table(
        0.7,
        0.02,
        false,
        &dir.dir.join("missing.data"),
        None,
        None
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_valid_table_parses_four_subtables() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, zf, _) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    assert_eq!(co_tbl.num_co_tables, 4);
    assert!((zf[0] - 0.2).abs() < 1e-12);
}

#[test]
fn write_kap_co_x_table_cache_and_read_roundtrip_preserves_count() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    let mut co_bin = Vec::new();
    write_kap_co_x_table_cache(
        std::slice::from_ref(&co_tbl),
        0,
        &mut co_bin,
        4,
        4,
        co_ver,
    )
    .unwrap();
    let co_rt = read_kap_co_x_table_cache(
        &co_bin,
        0.7,
        0.02,
        Some(co_ver),
        Some((4, 4)),
        Some(4),
    )
    .unwrap();
    assert_eq!(co_rt.num_co_tables, 4);
}

#[test]
fn write_kap_co_x_table_cache_with_oob_index_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    assert!(write_kap_co_x_table_cache(
        &[co_tbl],
        5,
        &mut Vec::new(),
        4,
        4,
        co_ver
    )
    .is_err());
}

#[test]
fn write_kap_co_x_table_cache_with_mismatched_num_log_rs_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    assert!(write_kap_co_x_table_cache(
        &[co_tbl],
        0,
        &mut Vec::new(),
        10,
        4,
        co_ver
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_cache_with_version_mismatch_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    let mut co_bin = Vec::new();
    write_kap_co_x_table_cache(&[co_tbl], 0, &mut co_bin, 4, 4, co_ver)
        .unwrap();
    assert!(read_kap_co_x_table_cache(
        &co_bin,
        0.7,
        0.02,
        Some(co_ver + 1),
        Some((4, 4)),
        Some(4)
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_cache_with_grid_size_mismatch_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    let mut co_bin = Vec::new();
    write_kap_co_x_table_cache(&[co_tbl], 0, &mut co_bin, 4, 4, co_ver)
        .unwrap();
    assert!(read_kap_co_x_table_cache(
        &co_bin,
        0.7,
        0.02,
        Some(co_ver),
        Some((5, 4)),
        Some(4)
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_cache_with_table_count_mismatch_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    let mut co_bin = Vec::new();
    write_kap_co_x_table_cache(&[co_tbl], 0, &mut co_bin, 4, 4, co_ver)
        .unwrap();
    assert!(read_kap_co_x_table_cache(
        &co_bin,
        0.7,
        0.02,
        Some(co_ver),
        Some((4, 4)),
        Some(8)
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_cache_with_x_mismatch_returns_error() {
    let co_ascii = synthetic_co_ascii(
        KAP_TABLE_CO_ENHANCED_FORM,
        KAP_MIN_VERSION,
        0.7,
        0.02,
    );
    let (co_tbl, _, co_ver) =
        read_kap_co_x_table_ascii(&co_ascii, 0.7, 0.02).unwrap();
    let mut co_bin = Vec::new();
    write_kap_co_x_table_cache(&[co_tbl], 0, &mut co_bin, 4, 4, co_ver)
        .unwrap();
    assert!(
        read_kap_co_x_table_cache(&co_bin, 0.5, 0.02, None, None, None).is_err()
    );
}

#[test]
fn prepare_kap_co_x_table_with_read_later_defers_grid() {
    let dir = TempDirGuard::new("spyres_co_later");
    let co_asc = dir.dir.join("co.data");
    let co_cache = dir.dir.join("co.bin");
    std::fs::write(
        &co_asc,
        synthetic_co_ascii(
            KAP_TABLE_CO_ENHANCED_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    let (co_later, _) =
        prepare_kap_co_x_table(0.7, 0.02, true, &co_asc, Some(&co_cache), None)
            .unwrap();
    assert_eq!(co_later.log_rs, [] as [f64; 0]);
}

#[test]
fn prepare_kap_co_x_table_writes_cache_then_reloads_on_hit() {
    let dir = TempDirGuard::new("spyres_co_hit");
    let co_asc = dir.dir.join("co.data");
    let co_cache = dir.dir.join("co.bin");
    let co_tmp = dir.dir.join("co.bin.tmp");
    std::fs::write(
        &co_asc,
        synthetic_co_ascii(
            KAP_TABLE_CO_ENHANCED_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    let (co_hit1, _) = prepare_kap_co_x_table(
        0.7,
        0.02,
        false,
        &co_asc,
        Some(&co_cache),
        Some(&co_tmp),
    )
    .unwrap();
    assert_eq!(co_hit1.co_tables.len(), 4);
    let (co_hit2, _) =
        prepare_kap_co_x_table(0.7, 0.02, false, &co_asc, Some(&co_cache), None)
            .unwrap();
    assert_eq!(co_hit2.co_tables.len(), 4);
}

#[test]
fn prepare_kap_co_x_table_with_corrupt_cache_rebuilds_from_ascii() {
    let dir = TempDirGuard::new("spyres_co_corrupt");
    let co_asc = dir.dir.join("co.data");
    let co_cache = dir.dir.join("co.bin");
    std::fs::write(
        &co_asc,
        synthetic_co_ascii(
            KAP_TABLE_CO_ENHANCED_FORM,
            KAP_MIN_VERSION,
            0.7,
            0.02,
        ),
    )
    .unwrap();
    std::fs::write(&co_cache, b"bad").unwrap();
    let (tbl, _) =
        prepare_kap_co_x_table(0.7, 0.02, false, &co_asc, Some(&co_cache), None)
            .unwrap();
    assert_eq!(tbl.co_tables.len(), 4);
}

#[test]
fn prepare_kap_co_x_table_with_missing_ascii_returns_error() {
    let dir = TempDirGuard::new("spyres_co_miss");
    assert!(prepare_kap_co_x_table(
        0.7,
        0.02,
        false,
        &dir.dir.join("no_co.data"),
        None,
        None
    )
    .is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_wrong_form_returns_error() {
    assert!(
        read_kap_co_x_table_ascii(&synthetic_co_ascii(1, 37, 0.7, 0.02), 0.7, 0.02)
            .is_err()
    );
}

#[test]
fn read_kap_co_x_table_ascii_with_old_version_returns_error() {
    assert!(
        read_kap_co_x_table_ascii(&synthetic_co_ascii(2, 12, 0.7, 0.02), 0.7, 0.02)
            .is_err()
    );
}

#[test]
fn read_kap_co_x_table_ascii_with_bad_header_float_returns_error() {
    let s = "h\nc\n1 37 1 bad 0.02 0.2 0.1 0.5 0.2 4 -8.0 -5.0 4 5.5 6.1\n\n0 n\n---\n\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_truncated_header_returns_error() {
    let s = "h\nc\n1 37 1\n\n0 n\n---\n\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_bad_num_dxc_gt_dxo_returns_error() {
    let s = "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 4 -8.0 -5.0 4 5.5 6.1\n\nxyz num_dXC_gt_dXO\n---\n\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_wrong_subtable_index_returns_error() {
    let s = "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n99 0.7 0.28 0.02 0.0 0.0\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_subtable_x_mismatch_returns_error() {
    let s = "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n1 0.50 0.48 0.02 0.0 0.0\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_ascii_with_non_unit_abundance_sum_returns_error() {
    let s = "h\nc\n1 37 1 0.70 0.02 0.2 0.1 0.5 0.2 2 -8.0 -5.0 2 5.5 6.0\n\n0 n\n---\n\nc\n1 0.70 0.10 0.02 0.0 0.0\n";
    assert!(read_kap_co_x_table_ascii(s, 0.70, 0.02).is_err());
}

#[test]
fn read_kap_co_x_table_cache_with_subtable_x_mismatch_returns_error() {
    let bad = patched_co_cache_record5_bytes(8, 0.5);
    assert!(
        read_kap_co_x_table_cache(&bad, 0.70, 0.02, None, None, None).is_err()
    );
}

#[test]
fn read_kap_co_x_table_cache_with_non_unit_abundance_sum_returns_error() {
    let bad = patched_co_cache_record5_bytes(16, 0.1);
    assert!(
        read_kap_co_x_table_cache(&bad, 0.70, 0.02, None, None, None).is_err()
    );
}

// ---------------------------------------------------------------------------
// controls_io: init, namelist parser/writer, store, validation, handles
// ---------------------------------------------------------------------------

#[test]
fn alloc_kap_handle_before_kap_init_returns_error() {
    let mut state = KapDefState::default();
    assert!(alloc_kap_handle_using_inlist(&mut state, "").is_err());
}

#[test]
fn read_namelist_before_kap_init_returns_error() {
    let mut state = KapDefState::default();
    assert!(read_namelist(&mut state, 1, "").is_err());
}

#[test]
fn write_namelist_before_kap_init_returns_error() {
    let state = KapDefState::default();
    assert!(write_namelist(&state, 1, "").is_err());
}

#[test]
fn kap_init_is_idempotent_on_second_call() {
    let dir = TempDirGuard::new("spyres_kap_init");
    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
    assert_eq!(kap_init(&mut state, false, ""), 0);
}

#[test]
fn alloc_kap_handle_with_extra_inlist_and_write_namelist_roundtrips_zbase() {
    let dir = TempDirGuard::new("spyres_kap_nml");
    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);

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

    let h = alloc_kap_handle_using_inlist(
        &mut state,
        &main_inlist.to_string_lossy(),
    )
    .unwrap();
    let nml_out = dir.dir.join("written_namelist.txt");
    write_namelist(&state, h, &nml_out.to_string_lossy()).unwrap();
    let written = std::fs::read_to_string(&nml_out).unwrap();
    assert!(written.contains("ZBASE=0.014"));
    assert_eq!(
        kap_get_control_namelist(&state, h, "zbase").unwrap().trim(),
        "0.014"
    );
}

#[test]
fn kap_set_and_get_control_namelist_updates_zbase() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_ctrls_set");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02d0").unwrap();
    assert_eq!(
        kap_get_control_namelist(&state, h, "zbase").unwrap().trim(),
        "0.02"
    );
}

#[test]
fn kap_get_control_namelist_with_unknown_key_returns_error() {
    let (_dir, state, h) = init_kap_state_with_handle("spyres_ctrls_get_unk");
    assert!(kap_get_control_namelist(&state, h, "nonexistent_ctrl").is_err());
}

#[test]
fn alloc_kap_handle_with_user_prefix_grids_populates_controls_for_writing() {
    let dir = TempDirGuard::new("spyres_ctrls_user");
    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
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
    let h_user = alloc_kap_handle_using_inlist(
        &mut state,
        &user_inlist.to_string_lossy(),
    )
    .unwrap();
    let wr = set_controls_for_writing(&state.handles[h_user - 1]);
    assert_eq!(wr.kap_file_prefix, "my_user_fixed");
}

#[test]
fn validate_kap_type2_bounds_with_full_off_x_above_0_71_returns_error() {
    assert!(validate_kap_type2_bounds(0.8, 0.1, 0.001, 0.01).is_err());
}

#[test]
fn validate_kap_type2_bounds_with_full_on_x_above_0_71_returns_error() {
    assert!(validate_kap_type2_bounds(0.5, 0.8, 0.001, 0.01).is_err());
}

#[test]
fn validate_kap_type2_bounds_with_full_off_x_below_full_on_x_returns_error() {
    assert!(validate_kap_type2_bounds(0.2, 0.5, 0.001, 0.01).is_err());
}

#[test]
fn validate_kap_type2_bounds_with_full_off_dz_above_full_on_dz_returns_error() {
    assert!(validate_kap_type2_bounds(0.5, 0.2, 0.02, 0.01).is_err());
}

#[test]
fn kap_set_control_namelist_with_unknown_key_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_unk");
    assert!(kap_set_control_namelist(&mut state, h, "unknown_var", "1").is_err());
}

#[test]
fn kap_set_control_namelist_with_invalid_float_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_flt");
    assert!(
        kap_set_control_namelist(&mut state, h, "zbase", "bad_float").is_err()
    );
}

#[test]
fn kap_set_control_namelist_with_negative_user_num_xs_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_neg");
    assert!(
        kap_set_control_namelist(&mut state, h, "user_num_kap_xs", "-5").is_err()
    );
}

#[test]
fn kap_set_control_namelist_with_invalid_logical_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_bool");
    assert!(
        kap_set_control_namelist(&mut state, h, "show_info", "maybe").is_err()
    );
}

#[test]
fn kap_set_control_namelist_with_invalid_array_integer_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_int");
    assert!(kap_set_control_namelist(
        &mut state,
        h,
        "kap_integer_ctrl(1)",
        "notint"
    )
    .is_err());
}

#[test]
fn kap_set_control_namelist_with_zero_subscript_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_sub0");
    assert!(
        kap_set_control_namelist(&mut state, h, "kap_ctrl(0)", "1.0").is_err()
    );
}

#[test]
fn kap_set_control_namelist_with_oob_subscript_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_set_sub99");
    assert!(
        kap_set_control_namelist(&mut state, h, "kap_ctrl(99)", "1.0").is_err()
    );
}

#[test]
fn store_controls_with_unknown_prefix_and_empty_grid_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_store_unk");
    let mut bad_user = set_default_controls();
    bad_user.kap_file_prefix = "unknown_tbl".into();
    assert!(store_controls(&mut state, h, &bad_user).is_err());
}

#[test]
fn store_controls_with_oversized_user_num_xs_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_store_big");
    let mut bad_user = set_default_controls();
    bad_user.kap_file_prefix = "unknown_tbl_2".into();
    bad_user.user_num_kap_xs = 100;
    bad_user.user_num_kap_zs = 1;
    assert!(store_controls(&mut state, h, &bad_user).is_err());
}

#[test]
fn read_controls_file_missing_at_level_2_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_read_lv2");
    let mut extra_nml = set_default_controls();
    assert!(read_controls_file(&mut state, h, &mut extra_nml, "missing_lv2", 2)
        .is_err());
}

#[test]
fn read_controls_file_missing_at_level_1_succeeds_with_defaults() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_read_lv1");
    let mut extra_nml = set_default_controls();
    assert!(read_controls_file(&mut state, h, &mut extra_nml, "missing_lv1", 1)
        .is_ok());
}

#[test]
fn alloc_kap_handle_past_max_handles_returns_error() {
    let dir = TempDirGuard::new("spyres_max_handles");
    let mut state = KapDefState::default();
    assert_eq!(kap_init(&mut state, true, &dir.dir.to_string_lossy()), 0);
    while alloc_kap_handle_using_inlist(&mut state, "").is_ok() {}
    assert!(alloc_kap_handle_using_inlist(&mut state, "").is_err());
}

#[test]
fn kap_get_control_namelist_with_zero_handle_returns_error() {
    let (_dir, state, _) = init_kap_state_with_handle("spyres_h0");
    assert!(kap_get_control_namelist(&state, 0, "zbase").is_err());
}

#[test]
fn kap_get_control_namelist_with_oob_handle_returns_error() {
    let (_dir, state, _) = init_kap_state_with_handle("spyres_h99");
    assert!(kap_get_control_namelist(&state, 99, "zbase").is_err());
}

// ---------------------------------------------------------------------------
// aesopus_h5, h5, deflate
// ---------------------------------------------------------------------------

#[test]
fn load_aesopus_hdf5_bytes_v2_fixed_and_dynamic_zlib_succeeds() {
    let buf = build_v2_multi_group_zlib_bytes();
    let data = load_aesopus_hdf5_bytes(&buf).unwrap();
    assert_eq!(data.zs, vec![0.02, 0.04]);
    assert_eq!(data.ts.len(), 2);
}

#[test]
fn load_aesopus_hdf5_file_v2_stored_zlib_succeeds() {
    let dir = TempDirGuard::new("spyres_aesopus_file");
    let h5_path = dir.dir.join("test_aesopus.h5");
    std::fs::write(&h5_path, build_v2_minimal_stored_bytes()).unwrap();
    let d_file = load_aesopus_hdf5_file(&h5_path).unwrap();
    assert_eq!(d_file.zs, vec![0.02]);
}

#[test]
fn aesopus_source_exists_with_empty_name_returns_false() {
    assert!(!aesopus_source_exists(""));
}

#[test]
fn aesopus_source_exists_with_bundled_name_returns_true() {
    assert!(aesopus_source_exists("AESOPUS_AGSS09.h5"));
}

#[test]
fn aesopus_source_exists_with_custom_file_returns_true() {
    let dir = TempDirGuard::new("spyres_aesopus_exists");
    let h5_path = dir.dir.join("test_aesopus.h5");
    std::fs::write(&h5_path, build_v2_minimal_stored_bytes()).unwrap();
    assert!(aesopus_source_exists(&h5_path.to_string_lossy()));
}

#[test]
fn resolve_aesopus_data_caches_custom_file_on_repeated_calls() {
    let dir = TempDirGuard::new("spyres_aesopus_cache");
    let h5_path = dir.dir.join("test_aesopus.h5");
    std::fs::write(&h5_path, build_v2_minimal_stored_bytes()).unwrap();
    assert!(matches!(
        resolve_aesopus_data(&h5_path.to_string_lossy()).unwrap(),
        AesopusRef::Custom(_)
    ));
    assert!(matches!(
        resolve_aesopus_data(&h5_path.to_string_lossy()).unwrap(),
        AesopusRef::Custom(_)
    ));
}

#[test]
fn resolve_aesopus_data_with_missing_path_returns_error() {
    assert!(resolve_aesopus_data("no_such_aesopus_table.h5").is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_v0_superblock_and_symtab_succeeds() {
    let parsed_v0 = load_aesopus_hdf5_bytes(&build_v0_symtab_bytes()).unwrap();
    assert_eq!(parsed_v0.zs, vec![0.02]);
}

#[test]
fn load_aesopus_hdf5_bytes_with_truncated_header_returns_error() {
    assert!(load_aesopus_hdf5_bytes(b"short").is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_unsupported_superblock_version_returns_error() {
    let mut bad_sb = build_v0_symtab_bytes();
    bad_sb[8] = 9;
    assert!(load_aesopus_hdf5_bytes(&bad_sb).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_corrupt_zlib_header_returns_error() {
    let mut bad_zlib = build_v2_minimal_stored_bytes();
    let pos = bad_zlib
        .windows(ZLIB_STORED.len())
        .position(|w| w == ZLIB_STORED)
        .expect("zlib chunk");
    bad_zlib[pos] = 0x79;
    assert!(load_aesopus_hdf5_bytes(&bad_zlib).is_err());
}

#[test]
fn load_aesopus_hdf5_file_with_missing_file_returns_error() {
    let dir = TempDirGuard::new("spyres_h5_missing");
    assert!(load_aesopus_hdf5_file(&dir.dir.join("missing.h5")).is_err());
}

#[test]
fn load_aesopus_hdf5_file_with_non_hdf5_contents_returns_error() {
    let dir = TempDirGuard::new("spyres_h5_corrupt");
    let corrupt_h5 = dir.dir.join("corrupt.h5");
    std::fs::write(&corrupt_h5, b"not_hdf5_payload").unwrap();
    assert!(load_aesopus_hdf5_file(&corrupt_h5).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_empty_dataset_header_returns_error() {
    let mut h5_bad = vec![0_u8; 32];
    h5_bad[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    h5_bad[8] = 2;
    h5_bad[9] = 4;
    h5_bad[10] = 4;
    let empty_ds_oh = push_oh_v2_msgs(&mut h5_bad, &[]);
    let root_bad =
        push_oh_v2_msgs(&mut h5_bad, &[link_v2_msg("Zsun", empty_ds_oh)]);
    set_v2_root(&mut h5_bad, root_bad);
    assert!(load_aesopus_hdf5_bytes(&h5_bad).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_missing_root_fco_ref_returns_error() {
    let mut buf = build_v2_minimal_stored_bytes();
    let oh_dummy = push_compact_f64_v2(&mut buf, &[1], &[0.0]);
    let root_m = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_dummy)]);
    set_v2_root(&mut buf, root_m);
    assert!(load_aesopus_hdf5_bytes(&buf).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_non_scalar_zsun_returns_error() {
    let mut buf = build_v2_minimal_stored_bytes();
    let oh_bad_zsun = push_compact_f64_v2(&mut buf, &[2], &[0.01, 0.02]);
    let r = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_bad_zsun)]);
    set_v2_root(&mut buf, r);
    assert!(load_aesopus_hdf5_bytes(&buf).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_shuffled_fletcher32_2elem_zsun_reports_scalar_error(
) {
    let val_bytes = 0.0134_f64.to_le_bytes();
    let mut f2_f3 = vec![2_u8, 2];
    f2_f3.extend_from_slice(&2_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());
    f2_f3.extend_from_slice(&1_u16.to_le_bytes());
    f2_f3.extend_from_slice(&8_u32.to_le_bytes());
    f2_f3.extend_from_slice(&3_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());
    f2_f3.extend_from_slice(&0_u16.to_le_bytes());

    let mut z2_le = [0_u8; 16];
    for i in 0..8 {
        z2_le[i * 2] = val_bytes[i];
        z2_le[i * 2 + 1] = val_bytes[i];
    }
    let mut z2_fletch = z2_le.to_vec();
    z2_fletch.extend_from_slice(&[1, 2, 3, 4]);
    let err = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[2],
        8,
        &z2_fletch,
        &f2_f3,
        0,
        false,
    ))
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("scalar dataset"));
}

#[test]
fn load_aesopus_hdf5_bytes_with_unmasked_mandatory_filter_returns_error() {
    let val_bytes = 0.0134_f64.to_le_bytes();
    let mut f_opt = vec![2_u8, 2];
    f_opt.extend_from_slice(&99_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&98_u16.to_le_bytes());
    f_opt.extend_from_slice(&1_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    let em = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[1],
        8,
        &val_bytes,
        &f_opt,
        0,
        false,
    ))
    .err()
    .unwrap()
    .to_string();
    assert!(em.contains("unsupported mandatory HDF5 filter"));
}

#[test]
fn load_aesopus_hdf5_bytes_with_masked_mandatory_and_optional_filters_proceeds()
{
    let val_bytes = 0.0134_f64.to_le_bytes();
    let mut f_opt = vec![2_u8, 2];
    f_opt.extend_from_slice(&99_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    f_opt.extend_from_slice(&98_u16.to_le_bytes());
    f_opt.extend_from_slice(&1_u16.to_le_bytes());
    f_opt.extend_from_slice(&0_u16.to_le_bytes());
    let eo = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[1],
        8,
        &val_bytes,
        &f_opt,
        1,
        false,
    ))
    .err()
    .unwrap()
    .to_string();
    assert!(eo.contains("missing root dataset"));
}

#[test]
fn load_aesopus_hdf5_bytes_with_truncated_fletcher32_chunk_returns_error() {
    let f3_only = vec![2_u8, 1, 3, 0, 0, 0, 0, 0];
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[1],
        8,
        &[1, 2],
        &f3_only,
        0,
        false
    ))
    .is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_short_1d_chunk_returns_error() {
    let val_bytes = 0.0134_f64.to_le_bytes();
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[2],
        8,
        &val_bytes,
        &[],
        0,
        false
    ))
    .is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_rank0_scalar_zsun_decodes_dataset() {
    let val_bytes = 0.0134_f64.to_le_bytes();
    let err = load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[],
        8,
        &val_bytes,
        &[],
        0,
        false,
    ))
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("missing root dataset"));
}

#[test]
fn load_aesopus_hdf5_bytes_with_truncated_rank0_chunk_returns_error() {
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[],
        8,
        &[1, 2],
        &[],
        0,
        false
    ))
    .is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_past_eof_contiguous_address_returns_error() {
    let val_bytes = 0.0134_f64.to_le_bytes();
    assert!(load_aesopus_hdf5_bytes(&make_chunked_filter_h5(
        &[1],
        8,
        &val_bytes,
        &[],
        0,
        true
    ))
    .is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_v1_oh_continuation_decodes_dataset() {
    let val_bytes = 0.0134_f64.to_le_bytes();
    let mut buf = build_v2_minimal_stored_bytes();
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
    set_v2_root(&mut buf, r);
    let e_v1 = load_aesopus_hdf5_bytes(&buf).err().unwrap().to_string();
    assert!(e_v1.contains("missing root dataset 'fCO_ref'"));
}

#[test]
fn load_aesopus_hdf5_bytes_with_past_eof_v1_oh_continuation_returns_error() {
    let mut buf = build_v2_minimal_stored_bytes();
    let cont_addr = u32::try_from(buf.len()).unwrap();
    let mut bad_c = Vec::new();
    bad_c.extend_from_slice(&cont_addr.to_le_bytes());
    bad_c.extend_from_slice(&0x00ff_ffff_u32.to_le_bytes());
    let oh_v1_bad = push_v1_oh(&mut buf, &[(0x0010, bad_c)]);
    let r2 = push_oh_v2_msgs(&mut buf, &[link_v2_msg("Zsun", oh_v1_bad)]);
    set_v2_root(&mut buf, r2);
    assert!(load_aesopus_hdf5_bytes(&buf).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_empty_root_group_returns_error() {
    let mut buf = build_v2_minimal_stored_bytes();
    let r_empty_grp = push_oh_v2_msgs(&mut buf, &[(0x01, ds_space_v2(&[1]))]);
    set_v2_root(&mut buf, r_empty_grp);
    assert!(load_aesopus_hdf5_bytes(&buf).is_err());
}

#[test]
fn load_aesopus_hdf5_bytes_with_unsupported_v2_link_version_returns_error() {
    let mut buf = build_v2_minimal_stored_bytes();
    let r_bad_link = push_oh_v2_msgs(&mut buf, &[(0x06, vec![2_u8, 0, 0, 0])]);
    set_v2_root(&mut buf, r_bad_link);
    assert!(load_aesopus_hdf5_bytes(&buf).is_err());
}

// ---------------------------------------------------------------------------
// loader_ascii, loader_cache, loader_parse, co_find, KapOption*, KapError
// ---------------------------------------------------------------------------

#[test]
fn create_fname_with_fixed_prefix_formats_data_filename() {
    assert_eq!(
        create_fname("gs98", false, 0.7, 0.02).unwrap().0,
        "gs98_z0.02_x0.7.data"
    );
}

#[test]
fn create_fname_with_low_t_prefix_formats_bin_filename() {
    assert_eq!(
        create_fname("lowT_Freedman11", true, 0.0, 0.02)
            .unwrap()
            .1,
        "lowT_Freedman11_z0.02.bin"
    );
}

#[test]
fn create_co_fname_formats_co_table_stem() {
    assert_eq!(
        create_co_fname("a09_co", 0.02, 0.7).unwrap(),
        "a09_co_z0.02_x0.7"
    );
}

#[test]
fn get_filenames_returns_fixed_table_filename() {
    let d = TempDirGuard::new("spyres_fn_names");
    assert_eq!(
        get_filenames("gs98", false, 0.7, 0.02, &d.dir, &d.dir, &d.dir)
            .unwrap()
            .0,
        "gs98_z0.02_x0.7.data"
    );
}

#[test]
fn get_co_filenames_returns_co_table_stem() {
    let d = TempDirGuard::new("spyres_cofn_names");
    assert_eq!(
        get_co_filenames("gn93_co", 0.02, 0.7, &d.dir, &d.dir, &d.dir)
            .unwrap()
            .0,
        "gn93_co_z0.02_x0.7"
    );
}

#[test]
fn kap_option_from_prefix_gn93_returns_ok() {
    assert!(KapOption::from_prefix("gn93").is_ok());
}

#[test]
fn kap_option_from_prefix_gs98_returns_ok() {
    assert!(KapOption::from_prefix("gs98").is_ok());
}

#[test]
fn kap_option_from_prefix_a09_returns_ok() {
    assert!(KapOption::from_prefix("a09").is_ok());
}

#[test]
fn kap_option_from_prefix_op_gs98_returns_ok() {
    assert!(KapOption::from_prefix("OP_gs98").is_ok());
}

#[test]
fn kap_option_from_prefix_op_a09_returns_ok() {
    assert!(KapOption::from_prefix("OP_a09").is_ok());
}

#[test]
fn kap_option_from_prefix_op_a09_nans_removed_returns_ok() {
    assert!(KapOption::from_prefix("OP_a09_nans_removed_by_hand").is_ok());
}

#[test]
fn kap_option_from_prefix_rejects_unknown_prefix() {
    assert!(KapOption::from_prefix("nope").is_err());
}

#[test]
fn kap_co_option_from_prefix_gn93_co_returns_ok() {
    assert!(KapCoOption::from_prefix("gn93_co").is_ok());
}

#[test]
fn kap_co_option_from_prefix_gs98_co_returns_ok() {
    assert!(KapCoOption::from_prefix("gs98_co").is_ok());
}

#[test]
fn kap_co_option_from_prefix_a09_co_returns_ok() {
    assert!(KapCoOption::from_prefix("a09_co").is_ok());
}

#[test]
fn kap_co_option_from_prefix_rejects_unknown_prefix() {
    assert!(KapCoOption::from_prefix("nope").is_err());
}

#[test]
fn kap_low_t_option_from_prefix_fa05_gs98_returns_ok() {
    assert!(KapLowTOption::from_prefix("lowT_fa05_gs98").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_fa05_gn93_returns_ok() {
    assert!(KapLowTOption::from_prefix("lowT_fa05_gn93").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_fa05_a09p_returns_ok() {
    assert!(KapLowTOption::from_prefix("lowT_fa05_a09p").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_fa05_a09_returns_ok() {
    assert!(KapLowTOption::from_prefix("lowT_fa05_a09").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_freedman11_returns_ok() {
    assert!(KapLowTOption::from_prefix("lowT_Freedman11").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_kapcn_uppercase_returns_ok() {
    assert!(KapLowTOption::from_prefix("kapCN").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_kapcn_lowercase_returns_ok() {
    assert!(KapLowTOption::from_prefix("kapcn").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_aesopus_uppercase_returns_ok() {
    assert!(KapLowTOption::from_prefix("AESOPUS").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_aesopus_lowercase_returns_ok() {
    assert!(KapLowTOption::from_prefix("aesopus").is_ok());
}

#[test]
fn kap_low_t_option_from_prefix_rejects_unknown_prefix() {
    assert!(KapLowTOption::from_prefix("nope").is_err());
}

#[test]
fn kap_error_out_of_bounds_display_and_source_return_nonempty_and_none() {
    let e = KapError::OutOfBounds("o");
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn kap_error_invalid_composition_display_and_source_return_nonempty_and_none() {
    let e = KapError::InvalidComposition("c");
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn kap_error_missing_table_display_and_source_return_nonempty_and_none() {
    let e = KapError::MissingTable("m");
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn kap_error_numerical_failure_display_and_source_return_nonempty_and_none() {
    let e = KapError::NumericalFailure("n");
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn kap_error_invalid_option_display_and_source_return_nonempty_and_none() {
    let e = KapError::InvalidOption("i".into());
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn kap_error_table_io_display_and_source_return_nonempty_and_none() {
    let e = KapError::TableIo("t".into());
    assert_ne!(e.to_string(), "");
    assert!(e.source().is_none());
}

#[test]
fn build_kapcn_section_bytes_with_missing_files_returns_error() {
    let d = TempDirGuard::new("spyres_kapcn_miss");
    assert!(build_kapcn_section_bytes(&d.dir).is_err());
}

#[test]
fn build_full_kap_tables_bytes_with_missing_files_returns_error() {
    let d = TempDirGuard::new("spyres_full_miss");
    assert!(
        build_full_kap_tables_bytes(&d.dir, &d.dir.join("missing.bin")).is_err()
    );
}

#[test]
fn build_kapcn_section_bytes_with_synthetic_grid_produces_nonempty_payload() {
    let d = TempDirGuard::new("spyres_kapcn_ok");
    let _ = write_synthetic_kapcn_files(&d.dir);
    let kapcn_bytes = build_kapcn_section_bytes(&d.dir).unwrap();
    assert_ne!(kapcn_bytes, [] as [u8; 0]);
}

#[test]
fn check_interpolation_data_replaces_nan_coefficients_with_zero() {
    let log_rs = vec![-8.0, -7.0, -6.0, -5.0];
    let log_ts = vec![5.5, 5.7, 5.9, 6.1];
    let vals: Vec<f64> = (0..16).map(|k| -1.0 + 0.05 * f64::from(k)).collect();
    let (c, _, _) = fit_kap_spline(&log_rs, &log_ts, &vals, "co", true).unwrap();
    let mut c_mut = c;
    c_mut[0][0] = f64::NAN;
    check_interpolation_data(&mut c_mut);
    assert_eq!(c_mut[0][0], 0.0);
}

#[test]
fn find_in_dxs_with_exact_grid_value_returns_index() {
    assert_eq!(find_in_dxs(0.10), 4);
}

#[test]
fn find_in_dxs_with_off_grid_value_returns_negative_one() {
    assert_eq!(find_in_dxs(0.123), -1);
}

#[test]
fn find_next_dxc_table_from_origin_returns_nonzero_index() {
    let xt = build_full_co_diamond_table();
    assert!(find_next_dxc_table(&xt.co_tables, 0) != 0);
}

#[test]
fn find_next_dxo_table_from_origin_returns_nonzero_index() {
    let xt = build_full_co_diamond_table();
    assert!(find_next_dxo_table(&xt.co_tables, 0) != 0);
}

fn verify_find_co_tables_synthetic_regime(dxc: f64, dxo: f64) {
    let xt = build_full_co_diamond_table();
    let (zz, dxco_max) = (0.02, 0.20);
    let (i1, _, _, _) = find_co_tables(
        &xt,
        dxco_max,
        dxc,
        dxo,
        get_dx_lookup(dxc, zz),
        get_dx_lookup(dxo, zz),
    )
    .unwrap();
    assert!(i1 >= 1);
}

#[test]
fn find_co_tables_at_origin_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.0, 0.0);
}

#[test]
fn find_co_tables_on_equal_c_o_enrichment_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.02, 0.02);
}

#[test]
fn find_co_tables_in_c_dominated_regime_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.05, 0.01);
}

#[test]
fn find_co_tables_in_o_dominated_regime_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.01, 0.05);
}

#[test]
fn find_co_tables_near_high_c_boundary_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.12, 0.05);
}

#[test]
fn find_co_tables_near_high_o_boundary_returns_positive_base_index() {
    verify_find_co_tables_synthetic_regime(0.05, 0.12);
}

#[test]
fn find_co_tables_with_oob_dxc_returns_error() {
    let xt = build_full_co_diamond_table();
    assert!(find_co_tables(&xt, 0.20, 5.0, 0.0, 0.0, 0.0).is_err());
}

#[test]
fn find_co_tables_with_oob_dxo_returns_error() {
    let xt = build_full_co_diamond_table();
    assert!(find_co_tables(&xt, 0.20, 0.0, 5.0, 0.0, 0.0).is_err());
}

#[test]
fn find_co_tables_across_full_gs98_co_diamond_grid_succeeds() {
    let tbls = kap_tables().unwrap();
    let gs98_co = tbls.co_sets.iter().find(|s| s.prefix == "gs98_co").unwrap();
    let zt = gs98_co
        .z_tables
        .iter()
        .find(|z| (z.zbase - 0.02).abs() < 1e-6)
        .unwrap();
    let xt = zt.x_tables.iter().find(|x| x.present).unwrap();
    let grid_vals =
        [0.0, 0.005, 0.015, 0.025, 0.05, 0.08, 0.14, 0.25, 0.45, 0.70, 0.90];
    let mut hits = 0_usize;
    let dxco_max = 1.0 - xt.x - xt.z;
    for &dxc in &grid_vals {
        for &dxo in &grid_vals {
            if dxc + dxo > 0.98 {
                continue;
            }
            let (i1, _, _, _) = find_co_tables(
                xt,
                dxco_max,
                dxc,
                dxo,
                get_dx_lookup(dxc, xt.z),
                get_dx_lookup(dxo, xt.z),
            )
            .unwrap();
            if i1 > 0 {
                hits += 1;
            }
        }
    }
    assert!(hits > 10);
}

#[test]
fn find_co_tables_with_corrupt_next_dxo_table_guard_returns_error() {
    let mut bad_xt = build_full_co_diamond_table();
    bad_xt.next_dxo_table.fill(999);
    assert!(matches!(
        find_co_tables(
            &bad_xt,
            0.20,
            0.05,
            0.12,
            get_dx_lookup(0.05, 0.02),
            get_dx_lookup(0.12, 0.02),
        ),
        Err(KapError::NumericalFailure(_))
    ));
}

#[test]
fn find_co_tables_with_corrupt_next_dxc_table_guard_returns_error() {
    let mut bad_xt = build_full_co_diamond_table();
    bad_xt.next_dxc_table.fill(999);
    assert!(matches!(
        find_co_tables(
            &bad_xt,
            0.20,
            0.12,
            0.05,
            get_dx_lookup(0.12, 0.02),
            get_dx_lookup(0.05, 0.02),
        ),
        Err(KapError::NumericalFailure(_))
    ));
}

#[test]
fn get_co_kap_for_log_rho_log_t_inside_grid_returns_finite() {
    let xt = build_full_co_diamond_table();
    let (lk, _, _) =
        get_co_kap_for_log_rho_log_t(&xt, 1, -6.5 - 18.0 + 3.0 * 5.8, 5.8)
            .unwrap();
    assert!(lk.is_finite());
}

#[test]
fn get_co_kap_for_log_rho_log_t_with_high_log_r_clips_cleanly() {
    let xt = build_full_co_diamond_table();
    assert!(get_co_kap_for_log_rho_log_t(&xt, 1, 10.0, 5.8).is_ok());
}

#[test]
fn get_co_kap_for_log_rho_log_t_with_oob_low_log_t_returns_error() {
    let xt = build_full_co_diamond_table();
    assert!(get_co_kap_for_log_rho_log_t(&xt, 1, -10.0, 4.0).is_err());
}

#[test]
fn get_kap_at_dxo_interpolates_linearly_between_tables() {
    let xt = build_full_co_diamond_table();
    let (lk, dlk_r, dlk_t) =
        get_co_kap_for_log_rho_log_t(&xt, 1, -6.5 - 18.0 + 3.0 * 5.8, 5.8)
            .unwrap();
    let (_, _, _, dxc_ab) = get_kap_at_dxo(
        get_dx_lookup(0.02, 0.02),
        xt.co_tables[0].dxc_lookup,
        xt.co_tables[0].dxo_lookup,
        lk,
        dlk_r,
        dlk_t,
        xt.co_tables[1].dxc_lookup,
        xt.co_tables[1].dxo_lookup,
        lk + 0.1,
        dlk_r,
        dlk_t,
    );
    assert!(dxc_ab.is_finite());
}

#[test]
fn get_kap_at_dxc_interpolates_linearly_between_tables() {
    let xt = build_full_co_diamond_table();
    let (lk, dlk_r, dlk_t) =
        get_co_kap_for_log_rho_log_t(&xt, 1, -6.5 - 18.0 + 3.0 * 5.8, 5.8)
            .unwrap();
    let (kx, dkx_r, dkx_t, _) = get_kap_at_dxo(
        get_dx_lookup(0.02, 0.02),
        xt.co_tables[0].dxc_lookup,
        xt.co_tables[0].dxo_lookup,
        lk,
        dlk_r,
        dlk_t,
        xt.co_tables[1].dxc_lookup,
        xt.co_tables[1].dxo_lookup,
        lk + 0.1,
        dlk_r,
        dlk_t,
    );
    let (out, _, _, _) = get_kap_at_dxc(
        get_dx_lookup(0.02, 0.02),
        xt.co_tables[0].dxc_lookup,
        xt.co_tables[0].dxo_lookup,
        kx,
        dkx_r,
        dkx_t,
        xt.co_tables[0].dxc_lookup,
        xt.co_tables[0].dxo_lookup,
        kx,
        dkx_r,
        dkx_t,
    );
    assert!(out.is_finite());
}

#[test]
fn build_full_kap_tables_bytes_with_7_decimal_floats_emits_fmkap002_header() {
    let dir = TempDirGuard::new("spyres_full_bytes");
    let kap_dir = dir.dir.join("kap_data");
    populate_synthetic_kap_source_dir(&kap_dir, true);
    let full_bytes = build_full_kap_tables_bytes(
        &kap_dir,
        &kap_dir.join("aesopus_section.bin"),
    )
    .unwrap();
    assert_eq!(&full_bytes[..8], b"FMKAP002");
}

#[test]
fn build_full_kap_tables_file_writes_bundle_and_loads_from_bundle() {
    let dir = TempDirGuard::new("spyres_full_file");
    let kap_dir = dir.dir.join("kap_data");
    populate_synthetic_kap_source_dir(&kap_dir, true);
    let out_bin_dir = dir.dir.join("bundle");
    let out_bin = out_bin_dir.join("kap_tables_full.bin");
    build_full_kap_tables_file(
        &kap_dir,
        &kap_dir.join("aesopus_section.bin"),
        &out_bin,
    )
    .unwrap();
    assert!(out_bin.is_file());
    let t_bundle = load_or_build_kap_tables_in(&out_bin_dir, None, None).unwrap();
    assert_eq!(t_bundle.kap_cn.zs.len(), 14);
}

#[test]
fn load_or_build_kap_tables_in_with_corrupt_bundle_returns_error() {
    let dir = TempDirGuard::new("spyres_bad_bundle");
    let kap_dir = dir.dir.join("kap_data");
    populate_synthetic_kap_source_dir(&kap_dir, true);
    let mut bad_tag = build_full_kap_tables_bytes(
        &kap_dir,
        &kap_dir.join("aesopus_section.bin"),
    )
    .unwrap();
    bad_tag.push(0);
    let bad_bin_dir = dir.dir.join("bad_bundle");
    std::fs::create_dir_all(&bad_bin_dir).unwrap();
    std::fs::write(bad_bin_dir.join("kap_tables_full.bin"), &bad_tag).unwrap();
    assert!(load_or_build_kap_tables_in(&bad_bin_dir, None, None).is_err());
}

#[test]
fn load_or_build_kap_tables_in_with_empty_dirs_returns_error() {
    let dir = TempDirGuard::new("spyres_empty_bundle");
    assert!(load_or_build_kap_tables_in(&dir.dir, None, None).is_err());
}

#[test]
fn load_or_build_kap_tables_in_with_missing_aesopus_returns_error() {
    let dir = TempDirGuard::new("spyres_no_aes_bundle");
    assert!(load_or_build_kap_tables_in(&dir.dir, Some(&dir.dir), None).is_err());
}

#[test]
fn load_or_build_kap_tables_in_writes_cache_on_miss_and_reloads_on_hit() {
    let dir = TempDirGuard::new("spyres_cache_bundle");
    let kap_dir = dir.dir.join("kap_data");
    populate_synthetic_kap_source_dir(&kap_dir, true);
    let empty_dir = dir.dir.join("empty");
    std::fs::create_dir_all(&empty_dir).unwrap();
    let cache_root = dir.dir.join("cache");
    let t_miss =
        load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), Some(&cache_root))
            .unwrap();
    assert_eq!(t_miss.fixed_sets.len(), 9);
    let t_hit =
        load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), Some(&cache_root))
            .unwrap();
    assert_eq!(t_hit.co_sets.len(), 3);
}

#[test]
fn load_or_build_kap_tables_in_without_cache_builds_directly() {
    let dir = TempDirGuard::new("spyres_nocache_bundle");
    let kap_dir = dir.dir.join("kap_data");
    populate_synthetic_kap_source_dir(&kap_dir, true);
    let empty_dir = dir.dir.join("empty");
    std::fs::create_dir_all(&empty_dir).unwrap();
    let t_nocache =
        load_or_build_kap_tables_in(&empty_dir, Some(&kap_dir), None).unwrap();
    assert_eq!(t_nocache.aesopus.zs.len(), 1);
}

#[test]
fn load_or_build_kap_tables_in_fmkap002_with_absent_fixed_and_co_succeeds() {
    let dir = TempDirGuard::new("spyres_bin_v2");
    std::fs::write(
        dir.dir.join("kap_tables_full.bin"),
        synth_binary_bundle_bytes(*b"FMKAP002", 1),
    )
    .unwrap();
    let parsed = load_or_build_kap_tables_in(&dir.dir, None, None).unwrap();
    assert!(!parsed.co_sets[0].z_tables[0].x_tables[0].present);
}

#[test]
fn load_or_build_kap_tables_in_fmkap001_legacy_format_succeeds() {
    let dir = TempDirGuard::new("spyres_bin_v1");
    std::fs::write(
        dir.dir.join("kap_tables_full.bin"),
        synth_binary_bundle_bytes(*b"FMKAP001", 1),
    )
    .unwrap();
    assert!(load_or_build_kap_tables_in(&dir.dir, None, None).is_ok());
}

#[test]
fn load_or_build_kap_tables_in_fmkap002_with_kapcn_tag_zero_returns_error() {
    let dir = TempDirGuard::new("spyres_bin_tag0");
    std::fs::write(
        dir.dir.join("kap_tables_full.bin"),
        synth_binary_bundle_bytes(*b"FMKAP002", 0),
    )
    .unwrap();
    assert!(load_or_build_kap_tables_in(&dir.dir, None, None).is_err());
}

#[test]
fn load_or_build_kap_tables_in_fmkap002_with_invalid_kapcn_tag_returns_error() {
    let dir = TempDirGuard::new("spyres_bin_tag9");
    std::fs::write(
        dir.dir.join("kap_tables_full.bin"),
        synth_binary_bundle_bytes(*b"FMKAP002", 9),
    )
    .unwrap();
    assert!(load_or_build_kap_tables_in(&dir.dir, None, None).is_err());
}

#[test]
fn build_full_kap_tables_file_with_missing_aesopus_returns_error() {
    let dir = TempDirGuard::new("spyres_aes_miss");
    assert!(build_full_kap_tables_file(
        &dir.dir,
        &dir.dir.join("no_aes.bin"),
        &dir.dir.join("o.bin")
    )
    .is_err());
}

#[test]
fn build_full_kap_tables_file_with_truncated_aesopus_returns_error() {
    let dir = TempDirGuard::new("spyres_aes_trunc");
    let trunc_aes = dir.dir.join("aes_trunc.bin");
    std::fs::write(&trunc_aes, b"short").unwrap();
    assert!(
        build_full_kap_tables_file(&dir.dir, &trunc_aes, &dir.dir.join("o.bin"))
            .is_err()
    );
}

#[test]
fn build_kapcn_section_bytes_with_invalid_float_returns_error() {
    let dir = TempDirGuard::new("spyres_kapcn_flt");
    std::fs::write(
        dir.dir.join("kR_Z_fCN.data"),
        "header\n0.04000 badfloat\n",
    )
    .unwrap();
    assert!(build_kapcn_section_bytes(&dir.dir).is_err());
}

#[test]
fn build_kapcn_section_bytes_with_truncated_row_returns_error() {
    let dir = TempDirGuard::new("spyres_kapcn_trunc");
    std::fs::write(dir.dir.join("kR_Z_fCN.data"), "header\n0.04000 1.0\n")
        .unwrap();
    assert!(build_kapcn_section_bytes(&dir.dir).is_err());
}

#[test]
fn build_full_kap_tables_file_when_parent_is_regular_file_returns_error() {
    let dir = TempDirGuard::new("spyres_parent_file");
    let min_kap = dir.dir.join("kap_min_ok");
    populate_synthetic_kap_source_dir(&min_kap, false);
    let ok_aes = dir.dir.join("ok_aes.bin");
    std::fs::write(&ok_aes, minimal_aesopus_section_bytes(false)).unwrap();
    let reg_parent = dir.dir.join("regular_parent");
    std::fs::write(&reg_parent, b"file").unwrap();
    assert!(build_full_kap_tables_file(
        &min_kap,
        &ok_aes,
        &reg_parent.join("child.bin")
    )
    .is_err());
}

#[test]
fn build_full_kap_tables_file_when_target_is_directory_returns_error() {
    let dir = TempDirGuard::new("spyres_target_dir");
    let min_kap = dir.dir.join("kap_min_ok");
    populate_synthetic_kap_source_dir(&min_kap, false);
    let ok_aes = dir.dir.join("ok_aes.bin");
    std::fs::write(&ok_aes, minimal_aesopus_section_bytes(false)).unwrap();
    let existing_out_dir = dir.dir.join("out_is_dir.bin");
    std::fs::create_dir_all(&existing_out_dir).unwrap();
    assert!(build_full_kap_tables_file(&min_kap, &ok_aes, &existing_out_dir)
        .is_err());
}

// ---------------------------------------------------------------------------
// KapDefState, eval hooks, fixed/CO/blend/low_t regimes, spline::locate_log
// ---------------------------------------------------------------------------

fn standard_solar_cids_xa() -> ([usize; 6], [f64; 6]) {
    let catalog = NuclideCatalog::builtin_ref();
    let cids = [
        catalog.get_nuclide_index("h1").unwrap(),
        catalog.get_nuclide_index("he4").unwrap(),
        catalog.get_nuclide_index("c12").unwrap(),
        catalog.get_nuclide_index("n14").unwrap(),
        catalog.get_nuclide_index("o16").unwrap(),
        catalog.get_nuclide_index("ne20").unwrap(),
    ];
    let xa = [0.7, 0.28, 0.005, 0.002, 0.010, 0.003];
    (cids, xa)
}

#[test]
fn kap_def_state_before_init_returns_error() {
    let state = KapDefState::default();
    assert!(state.kap_get_elect_cond_opacity(1, 1.0, -5.0, 5.0).is_err());
}

#[test]
fn kap_def_state_kap_get_with_valid_mixture_returns_finite_opacity() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_state_get");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02").unwrap();
    let (cids, xa) = standard_solar_cids_xa();
    let k = state
        .kap_get(h, &cids, &xa, -6.0, 6.0, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0)
        .unwrap();
    assert!(k.kap.is_finite());
}

#[test]
fn kap_def_state_kap_get_with_mismatched_cids_length_returns_error() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_state_len");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02").unwrap();
    let (cids, _) = standard_solar_cids_xa();
    assert!(state
        .kap_get(
            h,
            &cids[..1],
            &[0.7, 0.3],
            -6.0,
            6.0,
            -0.17,
            0.0,
            0.0,
            -10.0,
            0.0,
            0.0
        )
        .is_err());
}

#[test]
fn kap_def_state_kap_get_radiative_opacity_returns_positive_kap() {
    let (_dir, mut state, h) = init_kap_state_with_handle("spyres_state_rad");
    kap_set_control_namelist(&mut state, h, "zbase", "0.02").unwrap();
    let kr = state
        .kap_get_radiative_opacity(
            h, 0.7, 0.02, 0.005, 0.002, 0.01, 0.003, -6.0, 6.0,
        )
        .unwrap();
    assert!(kr.3 > 0.0);
}

#[test]
fn kap_def_state_kap_get_elect_cond_opacity_returns_positive_kap() {
    let (_dir, state, h) = init_kap_state_with_handle("spyres_state_ec");
    let ke = state.kap_get_elect_cond_opacity(h, 1.1, 2.0, 6.0).unwrap();
    assert!(ke.0 > 0.0);
}

#[test]
fn kap_def_state_kap_get_compton_opacity_returns_positive_kap() {
    let (_dir, state, h) = init_kap_state_with_handle("spyres_state_comp");
    let kc = state
        .kap_get_compton_opacity(
            h, 1.0e-6, 1.0e6, -0.17, 0.0, 0.0, -10.0, 0.0, 0.0,
        )
        .unwrap();
    assert!(kc.0 > 0.0);
}

#[test]
fn get_kap_results_with_hooks_noop_returns_finite_opacity() {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let noop = NoopKapHooks;
    let out = get_kap_results_with_hooks(
        &cfg,
        1.1,
        0.7,
        0.02,
        0.005,
        0.002,
        0.01,
        0.003,
        -6.0,
        6.0,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
        Some(&noop),
    )
    .unwrap();
    assert!(out.kap.is_finite());
}

#[test]
fn kap_get_with_hooks_noop_returns_finite_opacity() {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let (cids, xa) = standard_solar_cids_xa();
    let noop = NoopKapHooks;
    let out = kap_get_with_hooks(
        &cfg,
        &cids,
        &xa,
        -6.0,
        6.0,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
        Some(&noop),
    )
    .unwrap();
    assert!(out.kap.is_finite());
}

#[test]
fn combine_rad_with_conduction_with_hooks_noop_returns_finite_opacity() {
    let cfg = KapConfig {
        zbase: 0.02,
        ..KapConfig::default()
    };
    let noop = NoopKapHooks;
    let out = combine_rad_with_conduction_with_hooks(
        &cfg,
        -6.0,
        6.0,
        1.1,
        1.5,
        0.1,
        -0.2,
        Some(&noop),
    )
    .unwrap();
    assert!(out.0.is_finite());
}

#[test]
fn get_kap_results_with_hooks_high_log_t_exercises_compton_blend() {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let noop = NoopKapHooks;
    let hi_c = get_kap_results_with_hooks(
        &cfg,
        1.1,
        0.7,
        0.02,
        0.005,
        0.002,
        0.01,
        0.003,
        -6.0,
        9.2,
        -0.17,
        0.0,
        0.0,
        -10.0,
        0.0,
        0.0,
        Some(&noop),
    )
    .unwrap();
    assert!(hi_c.kap.is_finite());
}

fn verify_fixed_metal_z_regime(cubic: bool, z: f64) {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: cubic,
        cubic_interpolation_in_x: cubic,
        ..KapConfig::default()
    };
    let out =
        get1_kap_fixed_metal_results(&cfg, "gs98", z, 0.7, -6.0, 6.0).unwrap();
    assert!(out.0.is_finite());
}

#[test]
fn get1_kap_fixed_metal_results_cubic_z_at_zero_succeeds() {
    verify_fixed_metal_z_regime(true, 0.0);
}

#[test]
fn get1_kap_fixed_metal_results_cubic_z_below_grid_min_succeeds() {
    verify_fixed_metal_z_regime(true, 0.00005);
}

#[test]
fn get1_kap_fixed_metal_results_cubic_z_in_interior_succeeds() {
    verify_fixed_metal_z_regime(true, 0.015);
}

#[test]
fn get1_kap_fixed_metal_results_cubic_z_near_upper_grid_succeeds() {
    verify_fixed_metal_z_regime(true, 0.09);
}

#[test]
fn get1_kap_fixed_metal_results_cubic_z_above_grid_max_succeeds() {
    verify_fixed_metal_z_regime(true, 0.25);
}

#[test]
fn get1_kap_fixed_metal_results_linear_z_at_zero_succeeds() {
    verify_fixed_metal_z_regime(false, 0.0);
}

#[test]
fn get1_kap_fixed_metal_results_linear_z_below_grid_min_succeeds() {
    verify_fixed_metal_z_regime(false, 0.00005);
}

#[test]
fn get1_kap_fixed_metal_results_linear_z_in_interior_succeeds() {
    verify_fixed_metal_z_regime(false, 0.015);
}

#[test]
fn get1_kap_fixed_metal_results_linear_z_near_upper_grid_succeeds() {
    verify_fixed_metal_z_regime(false, 0.09);
}

#[test]
fn get1_kap_fixed_metal_results_linear_z_above_grid_max_succeeds() {
    verify_fixed_metal_z_regime(false, 0.25);
}

#[test]
fn get1_kap_fixed_metal_results_with_unknown_prefix_returns_error() {
    let cfg = KapConfig::default();
    assert!(
        get1_kap_fixed_metal_results(&cfg, "bad_prefix", 0.02, 0.7, -6.0, 6.0)
            .is_err()
    );
}

fn verify_co_zbase_regime(cubic: bool, zbase: f64) {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: cubic,
        cubic_interpolation_in_x: cubic,
        ..KapConfig::default()
    };
    let out =
        get1_kap_co_results(&cfg, zbase, 0.1, 0.01, 0.01, -6.0, 6.0).unwrap();
    assert!(out.0.is_finite());
}

#[test]
fn get1_kap_co_results_cubic_z_at_zero_zbase_succeeds() {
    verify_co_zbase_regime(true, 0.0);
}

#[test]
fn get1_kap_co_results_cubic_z_below_min_zbase_succeeds() {
    verify_co_zbase_regime(true, 0.0005);
}

#[test]
fn get1_kap_co_results_cubic_z_in_interior_zbase_succeeds() {
    verify_co_zbase_regime(true, 0.015);
}

#[test]
fn get1_kap_co_results_cubic_z_near_upper_zbase_succeeds() {
    verify_co_zbase_regime(true, 0.08);
}

#[test]
fn get1_kap_co_results_cubic_z_above_max_zbase_succeeds() {
    verify_co_zbase_regime(true, 0.2);
}

#[test]
fn get1_kap_co_results_linear_z_at_zero_zbase_succeeds() {
    verify_co_zbase_regime(false, 0.0);
}

#[test]
fn get1_kap_co_results_linear_z_below_min_zbase_succeeds() {
    verify_co_zbase_regime(false, 0.0005);
}

#[test]
fn get1_kap_co_results_linear_z_in_interior_zbase_succeeds() {
    verify_co_zbase_regime(false, 0.015);
}

#[test]
fn get1_kap_co_results_linear_z_near_upper_zbase_succeeds() {
    verify_co_zbase_regime(false, 0.08);
}

#[test]
fn get1_kap_co_results_linear_z_above_max_zbase_succeeds() {
    verify_co_zbase_regime(false, 0.2);
}

#[test]
fn get1_kap_co_results_at_upper_zbase_boundary_returns_finite() {
    let cfg = KapConfig {
        zbase: 0.02,
        cubic_interpolation_in_z: true,
        cubic_interpolation_in_x: true,
        ..KapConfig::default()
    };
    let co_up =
        get1_kap_co_results(&cfg, 0.10, 0.1, 0.01, 0.01, -6.0, 6.0).unwrap();
    assert!(co_up.0.is_finite());
}

#[test]
fn get_kap_high_t_results_with_zero_zbase_returns_error() {
    assert!(get_kap_high_t_results(
        &KapConfig::default(),
        0.7,
        0.02,
        0.005,
        0.002,
        0.01,
        0.003,
        -6.0,
        6.0
    )
    .is_err());
}

#[test]
fn get_kap_low_t_results_aesopus_with_oob_log_r_returns_error() {
    let cfg = KapConfig {
        zbase: 0.02,
        kap_low_t_option: KapLowTOption::Aesopus,
        ..KapConfig::default()
    };
    assert!(
        get_kap_low_t_results(&cfg, 0.7, 0.02, 0.005, 0.002, 0.01, -6.0, 3.5)
            .is_err()
    );
}

#[test]
fn get_kap_low_t_results_aesopus_in_bounds_returns_finite() {
    let cfg = KapConfig {
        zbase: 0.02,
        kap_low_t_option: KapLowTOption::Aesopus,
        ..KapConfig::default()
    };
    let out =
        get_kap_low_t_results(&cfg, 0.7, 0.02, 0.005, 0.002, 0.01, -9.03, 3.51)
            .unwrap();
    assert!(out.0.is_finite());
}

#[test]
fn get_kap_low_t_results_kapcn_in_bounds_returns_finite() {
    let cfg = KapConfig {
        zbase: 0.02,
        kap_low_t_option: KapLowTOption::KapCn,
        ..KapConfig::default()
    };
    let out =
        get_kap_low_t_results(&cfg, 0.7, 0.02, 0.005, 0.002, 0.01, -9.03, 3.51)
            .unwrap();
    assert!(out.0.is_finite());
}

#[test]
fn aesopus_interp_with_valid_inputs_returns_finite() {
    let tbls = kap_tables().unwrap();
    let out = aesopus_interp(
        &tbls.aesopus,
        0.02,
        0.7,
        0.005,
        0.002,
        0.01,
        -3.03,
        3.51,
    )
    .unwrap();
    assert!(out[0].is_finite());
}

#[test]
fn kapcn_interp_fixed_z_with_valid_inputs_returns_finite() {
    let tbls = kap_tables().unwrap();
    let out =
        kapcn_interp_fixed_z(&tbls.kap_cn, 0, 0.7, 1.0, 1.0, -3.03, 3.51)
            .unwrap();
    assert!(out[0].is_finite());
}

#[test]
fn locate_log_with_empty_table_returns_error() {
    assert!(locate_log(0.0, 1.0, true, &[], 0.5, true).is_err());
}

#[test]
fn locate_log_with_oob_and_clip_false_returns_error() {
    assert!(
        locate_log(-8.0, 1.0, false, &[-8.0, -4.0, 1.0], -10.0, false).is_err()
    );
}

#[test]
fn locate_log_with_oob_and_clip_true_clamps_to_boundary() {
    assert!(
        locate_log(-8.0, 1.0, false, &[-8.0, -4.0, 1.0], 5.0, true).is_ok()
    );
}
