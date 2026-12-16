// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for container headers, groups/links/attrs, layouts, chunk indices,
//! heaps, filters, zlib/DEFLATE, and external links in `spyres-hdf5`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::similar_names
)]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use crate::builder::{
    adler32, attr_msg, ds_null, ds_scalar, ds_simple, dt_f32_le, dt_f64_le, dt_int, dt_string,
    dt_vlen_str, filter_pipeline_v2, fletcher32, layout_chunked_single, layout_compact,
    layout_contiguous, link_external, link_hard, link_soft, lookup3, mt, with_checksum,
    zlib_stored, BitWriter, H5Builder, TempDirGuard, UNDEF,
};
use spyres_hdf5::{File, Hdf5Error, ObjectType};

static ELINK_LOCK: Mutex<()> = Mutex::new(());

struct EnvVarGuard(&'static str);

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        std::env::remove_var(self.0);
    }
}

fn build_v2_simple_dataset(
    dt: Vec<u8>,
    ds: Vec<u8>,
    layout: Vec<u8>,
    msgs_extra: Vec<(u16, u8, Vec<u8>)>,
) -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let mut msgs = vec![
        (mt::DATATYPE, 0, dt),
        (mt::DATASPACE, 0, ds),
        (mt::LAYOUT, 0, layout),
    ];
    msgs.extend(msgs_extra);
    let dset = b.add_ohdr_v2(&msgs);
    let root = b.add_group(&[link_hard("d", dset)], &[]);
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).expect("open v2 dataset")
}

fn make_sb_v01(version: u8) -> Vec<u8> {
    let mut data = vec![0_u8; 256];
    data[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    data[8] = version;
    data[13] = 8;
    data[14] = 8;
    let fixed = if version == 0 { 24 } else { 28 };
    let ohdr_addr = 128_u64;
    let put64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    put64(&mut data, fixed, 0);
    put64(&mut data, fixed + 8, UNDEF);
    put64(&mut data, fixed + 16, 256);
    put64(&mut data, fixed + 24, UNDEF);
    put64(&mut data, fixed + 32, 0);
    put64(&mut data, fixed + 40, ohdr_addr);
    data[128] = 1;
    data[130..132].copy_from_slice(&1_u16.to_le_bytes());
    data[132..136].copy_from_slice(&1_u32.to_le_bytes());
    data[136..140].copy_from_slice(&24_u32.to_le_bytes());
    let m = 144;
    data[m..m + 2].copy_from_slice(&mt::LINK_INFO.to_le_bytes());
    data[m + 2..m + 4].copy_from_slice(&16_u16.to_le_bytes());
    data[m + 10..m + 18].copy_from_slice(&UNDEF.to_le_bytes());
    data[m + 18..m + 26].copy_from_slice(&UNDEF.to_le_bytes());
    data
}

fn make_v3_user_block_bytes() -> Vec<u8> {
    let mut b = H5Builder::new_v2_placeholder(512);
    let root = b.add_group(&[], &[]);
    b.finish_v2(3, root, UNDEF, 512)
}

fn make_ohdr_v1_cont_img() -> Vec<u8> {
    let mut img = vec![0_u8; 512];
    img[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    img[8] = 0;
    img[13] = 8;
    img[14] = 8;
    let put64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    put64(&mut img, 24, 0);
    put64(&mut img, 32, UNDEF);
    put64(&mut img, 40, 512);
    put64(&mut img, 48, UNDEF);
    put64(&mut img, 56, 0);
    put64(&mut img, 64, 128);
    img[128] = 1;
    img[130..132].copy_from_slice(&3_u16.to_le_bytes());
    img[132..136].copy_from_slice(&1_u32.to_le_bytes());
    img[136..140].copy_from_slice(&32_u32.to_le_bytes());
    img[144..146].copy_from_slice(&mt::NIL.to_le_bytes());
    img[152..154].copy_from_slice(&mt::CONTINUATION.to_le_bytes());
    img[154..156].copy_from_slice(&16_u16.to_le_bytes());
    put64(&mut img, 160, 256);
    put64(&mut img, 168, 26);
    img[256..258].copy_from_slice(&mt::LINK_INFO.to_le_bytes());
    img[258..260].copy_from_slice(&18_u16.to_le_bytes());
    put64(&mut img, 266, UNDEF);
    put64(&mut img, 274, UNDEF);
    img
}

fn make_ohdr_v2_cont_img() -> Vec<u8> {
    let mut b = H5Builder::new_v2_placeholder(0);
    let mut ochk = b"OCHK".to_vec();
    let linfo = vec![
        0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff,
    ];
    ochk.push(mt::LINK_INFO as u8);
    ochk.extend_from_slice(&(linfo.len() as u16).to_le_bytes());
    ochk.push(0);
    ochk.extend_from_slice(&0_u16.to_le_bytes());
    ochk.extend_from_slice(&linfo);
    let ochk_full = with_checksum(ochk);
    let ochk_addr = b.append(&ochk_full);
    let mut cont = Vec::new();
    cont.extend_from_slice(&ochk_addr.to_le_bytes());
    cont.extend_from_slice(&(ochk_full.len() as u64).to_le_bytes());
    let root = b.add_ohdr_v2_opts(
        &[(mt::NIL, 0, vec![]), (mt::CONTINUATION, 0, cont)],
        true,
        true,
        true,
    );
    b.finish_v2(2, root, UNDEF, 0)
}

fn make_ohdr_v2_bad_ochk_img() -> (Vec<u8>, usize) {
    let mut b = H5Builder::new_v2_placeholder(0);
    let bad_addr = b.append(b"BADD0000");
    let mut cont = bad_addr.to_le_bytes().to_vec();
    cont.extend_from_slice(&8_u64.to_le_bytes());
    let root = b.add_ohdr_v2(&[(mt::CONTINUATION, 0, cont)]);
    (b.finish_v2(2, root, UNDEF, 0), root as usize)
}

fn append_sohm_fractal_heap(b: &mut H5Builder, dt_body: &[u8]) -> (u64, u16) {
    let frhp_addr = b.pos();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"FRHP");
    hdr.push(0);
    hdr.extend_from_slice(&8_u16.to_le_bytes());
    hdr.extend_from_slice(&0_u16.to_le_bytes());
    hdr.push(0x02);
    hdr.extend_from_slice(&256_u32.to_le_bytes());
    hdr.extend_from_slice(&0_u64.to_le_bytes());
    hdr.extend_from_slice(&UNDEF.to_le_bytes());
    hdr.extend_from_slice(&0_u64.to_le_bytes());
    hdr.extend_from_slice(&UNDEF.to_le_bytes());
    for _ in 0..8 {
        hdr.extend_from_slice(&0_u64.to_le_bytes());
    }
    hdr.extend_from_slice(&1_u16.to_le_bytes());
    hdr.extend_from_slice(&128_u64.to_le_bytes());
    hdr.extend_from_slice(&128_u64.to_le_bytes());
    hdr.extend_from_slice(&16_u16.to_le_bytes());
    hdr.extend_from_slice(&1_u16.to_le_bytes());
    let fhdb_addr = frhp_addr + (hdr.len() as u64) + 8 + 2 + 4;
    hdr.extend_from_slice(&fhdb_addr.to_le_bytes());
    hdr.extend_from_slice(&0_u16.to_le_bytes());
    assert_eq!(b.append(&with_checksum(hdr)), frhp_addr);

    let mut db = vec![0_u8; 128];
    db[0..4].copy_from_slice(b"FHDB");
    db[4] = 0;
    db[5..13].copy_from_slice(&frhp_addr.to_le_bytes());
    let obj_off = 19_usize;
    db[obj_off..obj_off + dt_body.len()].copy_from_slice(dt_body);
    let csum = lookup3(&db, 0);
    db[15..19].copy_from_slice(&csum.to_le_bytes());
    assert_eq!(b.append(&db), fhdb_addr);

    let mut smtb = b"SMTB\0\0".to_vec();
    smtb.extend_from_slice(&(1_u16 << mt::DATATYPE).to_le_bytes());
    smtb.extend_from_slice(&[0_u8; 10]);
    smtb.extend_from_slice(&UNDEF.to_le_bytes());
    smtb.extend_from_slice(&frhp_addr.to_le_bytes());
    (b.append(&smtb), obj_off as u16)
}

fn make_attr_v1_f32(name_padded: [u8; 8], val: f32) -> Vec<u8> {
    let mut attr = vec![1_u8, 0];
    attr.extend_from_slice(&2_u16.to_le_bytes());
    attr.extend_from_slice(&(dt_f32_le().len() as u16).to_le_bytes());
    attr.extend_from_slice(&(ds_scalar().len() as u16).to_le_bytes());
    attr.extend_from_slice(&name_padded);
    let mut dt_p = dt_f32_le();
    dt_p.resize(dt_p.len().div_ceil(8) * 8, 0);
    attr.extend_from_slice(&dt_p);
    let mut ds_p = ds_scalar();
    ds_p.resize(8, 0);
    attr.extend_from_slice(&ds_p);
    attr.extend_from_slice(&val.to_le_bytes());
    attr
}

fn make_attr_v3_shared(name_nul: &[u8], shared_ref: &[u8], val: f64) -> Vec<u8> {
    let mut attr = vec![3_u8, 0x01];
    attr.extend_from_slice(&(name_nul.len() as u16).to_le_bytes());
    attr.extend_from_slice(&(shared_ref.len() as u16).to_le_bytes());
    attr.extend_from_slice(&(ds_scalar().len() as u16).to_le_bytes());
    attr.push(0);
    attr.extend_from_slice(name_nul);
    attr.extend_from_slice(shared_ref);
    attr.extend_from_slice(&ds_scalar());
    attr.extend_from_slice(&val.to_le_bytes());
    attr
}

fn build_sohm_and_shared_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let dt_body = dt_f64_le();
    let committed_dt = b.add_ohdr_v2(&[(mt::DATATYPE, 0, dt_body.clone())]);
    let (smtb_addr, obj_off) = append_sohm_fractal_heap(&mut b, &dt_body);

    let mut sohm_msg = vec![0_u8];
    sohm_msg.extend_from_slice(&smtb_addr.to_le_bytes());
    sohm_msg.push(1);
    let ext = b.add_ohdr_v2(&[(mt::SOHM_INFO, 0, sohm_msg)]);

    let mut heap_id = vec![0x00_u8];
    heap_id.extend_from_slice(&obj_off.to_le_bytes());
    heap_id.push(dt_body.len() as u8);
    heap_id.resize(8, 0);
    let mut shared_sohm_ref = vec![3_u8, 1];
    shared_sohm_ref.extend_from_slice(&heap_id);

    let mut shared_v1_ref = vec![1_u8, 0, 0, 0, 0, 0, 0, 0];
    shared_v1_ref.extend_from_slice(&0_u64.to_le_bytes());
    shared_v1_ref.extend_from_slice(&committed_dt.to_le_bytes());

    let val = 7.25_f64.to_le_bytes().to_vec();
    let d1 = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0x02, shared_sohm_ref),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&val)),
    ]);
    let d2 = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0x02, shared_v1_ref.clone()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&val)),
    ]);
    let empty_obj = b.add_ohdr_v2(&[]);
    let attr_v1 = make_attr_v1_f32(*b"a\0\0\0\0\0\0\0", 3.5);
    let attr_v3 = make_attr_v3_shared(b"b\0", &shared_v1_ref, 9.5);

    let root = b.add_group(
        &[
            link_hard("d1", d1),
            link_hard("d2", d2),
            link_hard("dt", committed_dt),
            link_hard("unk", empty_obj),
        ],
        &[attr_v1, attr_v3],
    );
    File::from_bytes(b.finish_v2(2, root, ext, 0)).unwrap()
}

fn append_gcol_with_hello(b: &mut H5Builder) -> u64 {
    let gcol_addr = b.pos();
    let mut gcol = b"GCOL\x01\0\0\0".to_vec();
    let item = b"hello";
    let mut item_rec = Vec::new();
    item_rec.extend_from_slice(&1_u16.to_le_bytes());
    item_rec.extend_from_slice(&1_u16.to_le_bytes());
    item_rec.extend_from_slice(&[0; 4]);
    item_rec.extend_from_slice(&(item.len() as u64).to_le_bytes());
    item_rec.extend_from_slice(item);
    item_rec.extend_from_slice(&[0; 3]);
    item_rec.extend_from_slice(&[0_u8; 16]);
    let total_sz = (16 + item_rec.len()) as u64;
    gcol.extend_from_slice(&total_sz.to_le_bytes());
    gcol.extend_from_slice(&item_rec);
    b.append(&gcol);
    gcol_addr
}

fn make_compound_xy_dataset(b: &mut H5Builder) -> u64 {
    let mut cmp_dt = vec![(3 << 4) | 6, 2, 0, 0, 12, 0, 0, 0];
    cmp_dt.extend_from_slice(b"x\0");
    cmp_dt.push(0);
    cmp_dt.extend_from_slice(&dt_f32_le());
    cmp_dt.extend_from_slice(b"y\0");
    cmp_dt.push(4);
    cmp_dt.extend_from_slice(&dt_f64_le());
    let cmp_raw = [1.5_f32.to_le_bytes().as_slice(), &9.25_f64.to_le_bytes()].concat();
    b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, cmp_dt),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&cmp_raw)),
    ])
}

fn build_links_strings_compound_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let gcol_addr = append_gcol_with_hello(&mut b);

    let mut vlen_raw = Vec::new();
    vlen_raw.extend_from_slice(&5_u32.to_le_bytes());
    vlen_raw.extend_from_slice(&gcol_addr.to_le_bytes());
    vlen_raw.extend_from_slice(&1_u32.to_le_bytes());
    vlen_raw.extend_from_slice(&0_u32.to_le_bytes());
    vlen_raw.extend_from_slice(&UNDEF.to_le_bytes());
    vlen_raw.extend_from_slice(&0_u32.to_le_bytes());

    let ds_vlen = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_vlen_str(0, 0)),
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (mt::LAYOUT, 0, layout_compact(&vlen_raw)),
    ]);
    let ds_fstr = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_string(4, 2, 0)),
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (mt::LAYOUT, 0, layout_compact(b"ab  xyz ")),
    ]);
    let ds_fstr_utf = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_string(4, 0, 1)),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(b"ab\0\0")),
    ]);
    let ds_cmp = make_compound_xy_dataset(&mut b);

    let a_fstr = attr_msg("fs", &dt_string(4, 0, 0), &ds_scalar(), b"hi\0\0");
    let a_vlen = attr_msg("vs", &dt_vlen_str(0, 0), &ds_scalar(), &vlen_raw[..16]);
    let a_i32 = attr_msg(
        "iv",
        &dt_int(4, false, true, 0, 32, false),
        &ds_scalar(),
        &42_i32.to_le_bytes(),
    );
    let luser = vec![1, 0x08, 99, 1, b'u'];
    let bad_grp = b.add_group(
        &[
            link_soft("loop", "loop"),
            link_external("badv", "a.h5", "/", 0x10),
            link_external("badf", "a.h5", "/", 0x01),
            luser,
        ],
        &[],
    );
    let sub = b.add_group(&[link_hard("c", ds_cmp), link_soft("rel_c", "c")], &[]);
    let root = b.add_group(
        &[
            link_hard("v", ds_vlen),
            link_hard("fs", ds_fstr),
            link_hard("fsu", ds_fstr_utf),
            link_hard("sub", sub),
            link_hard("bad", bad_grp),
            link_soft("abs_v", "/v"),
        ],
        &[a_fstr, a_vlen, a_i32],
    );
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap()
}

fn make_dynamic_huffman_zlib() -> Vec<u8> {
    let push_18 = |w: &mut BitWriter, cnt: usize| {
        w.push_code(0b10, 2);
        w.push_bits((cnt - 11) as u32, 7);
    };
    let push_17 = |w: &mut BitWriter, cnt: usize| {
        w.push_code(0b111, 3);
        w.push_bits((cnt - 3) as u32, 3);
    };
    let payload_dyn = b"ABCD";
    let mut dw = BitWriter::new();
    dw.push_bits(1, 1);
    dw.push_bits(2, 2);
    dw.push_bits(0, 5);
    dw.push_bits(0, 5);
    dw.push_bits(5, 4);
    for l in [3_u32, 3, 2, 2, 0, 0, 0, 0, 2] {
        dw.push_bits(l, 3);
    }
    push_18(&mut dw, 65);
    dw.push_code(0b01, 2);
    dw.push_code(0b110, 3);
    dw.push_bits(0, 2);
    push_18(&mut dw, 138);
    push_18(&mut dw, 39);
    push_17(&mut dw, 9);
    dw.push_code(0b00, 2);
    dw.push_code(0b01, 2);
    dw.push_code(0b00, 2);
    for code in 0..=4 {
        dw.push_code(code, 10);
    }
    let mut zlib_dyn = vec![0x78, 0x01];
    zlib_dyn.extend_from_slice(&dw.finish());
    zlib_dyn.extend_from_slice(&adler32(payload_dyn).to_be_bytes());
    zlib_dyn
}

fn make_fixed_huffman_zlib() -> Vec<u8> {
    let mut fw = BitWriter::new();
    fw.push_bits(1, 1);
    fw.push_bits(1, 2);
    fw.push_code(0x30 + b'A' as u32, 8);
    fw.push_code(0x30 + b'B' as u32, 8);
    fw.push_code(0x30 + b'A' as u32, 8);
    fw.push_code(1, 7);
    fw.push_code(2, 5);
    fw.push_code(0, 7);
    let mut zfix = vec![0x78, 0x01];
    zfix.extend_from_slice(&fw.finish());
    zfix.extend_from_slice(&adler32(b"ABAABA").to_be_bytes());
    zfix
}

fn push_v1_filter_entry(
    dst: &mut Vec<u8>,
    id: u16,
    flags: u16,
    cd: &[u32],
    name: Option<&str>,
) {
    dst.extend_from_slice(&id.to_le_bytes());
    let nlen = name.map_or(0, |s| s.len() + 1);
    dst.extend_from_slice(&(nlen as u16).to_le_bytes());
    dst.extend_from_slice(&flags.to_le_bytes());
    dst.extend_from_slice(&(cd.len() as u16).to_le_bytes());
    if let Some(s) = name {
        dst.extend_from_slice(s.as_bytes());
        dst.push(0);
        let pad = (8 - nlen % 8) % 8;
        dst.extend(std::iter::repeat_n(0_u8, pad));
    }
    for v in cd {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    if cd.len() % 2 == 1 {
        dst.extend_from_slice(&[0; 4]);
    }
}

fn read_single_chunk_with_pipeline(
    pipe: &[(u16, u16, &[u32], Option<&str>)],
    bytes: &[u8],
    dim: u64,
) -> Result<Vec<u8>, Hdf5Error> {
    let mut bx = H5Builder::new_v2_placeholder(0);
    let ca = bx.append(bytes);
    let d = bx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[dim], None)),
        (
            mt::LAYOUT,
            0,
            layout_chunked_single(&[dim], 1, ca, Some((bytes.len() as u64, 0)), false),
        ),
        (mt::FILTERS, 0, filter_pipeline_v2(pipe)),
    ]);
    let rt = bx.add_group(&[link_hard("d", d)], &[]);
    let fx = File::from_bytes(bx.finish_v2(2, rt, UNDEF, 0)).unwrap();
    fx.root()?.dataset("d")?.read_raw()
}

fn read_single_deflate_chunk(stream: &[u8], out_len: u64) -> Result<Vec<u8>, Hdf5Error> {
    read_single_chunk_with_pipeline(&[(1, 0, &[], None)], stream, out_len)
}

fn wrap_zlib_from_bits(bw: BitWriter) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    z.extend_from_slice(&bw.finish());
    z.extend_from_slice(&[0, 0, 0, 1]);
    z
}

fn build_external_data_fixture(td: &TempDirGuard) -> File {
    let ext_path = td.path.join("ext.bin");
    std::fs::write(&ext_path, 42.5_f64.to_le_bytes()).unwrap();
    let mut bx = H5Builder::new_v2_placeholder(0);
    let ext_name = ext_path.to_string_lossy().into_owned();
    let mut hdata = ext_name.as_bytes().to_vec();
    hdata.push(0);
    let hdata_addr = bx.append(&hdata);
    let mut lheap = b"HEAP\0\0\0\0".to_vec();
    lheap.extend_from_slice(&(hdata.len() as u64).to_le_bytes());
    lheap.extend_from_slice(&0_u64.to_le_bytes());
    lheap.extend_from_slice(&hdata_addr.to_le_bytes());
    let lheap_addr = bx.append(&lheap);
    let mut ext_msg = vec![1, 0, 0, 0];
    ext_msg.extend_from_slice(&1_u16.to_le_bytes());
    ext_msg.extend_from_slice(&1_u16.to_le_bytes());
    ext_msg.extend_from_slice(&lheap_addr.to_le_bytes());
    ext_msg.extend_from_slice(&0_u64.to_le_bytes());
    ext_msg.extend_from_slice(&0_u64.to_le_bytes());
    ext_msg.extend_from_slice(&8_u64.to_le_bytes());
    let dex = bx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_contiguous(UNDEF, 8)),
        (mt::EXTERNAL, 0, ext_msg),
    ]);
    let rx = bx.add_group(&[link_hard("d", dex)], &[]);
    File::from_bytes(bx.finish_v2(2, rx, UNDEF, 0)).unwrap()
}

fn build_fixed_array_paged_fixture() -> File {
    let mut bidx = H5Builder::new_v2_placeholder(0);
    let ch0_addr = bidx.append(&11.0_f64.to_le_bytes());
    let ch1_addr = bidx.append(&22.0_f64.to_le_bytes());
    let fahd_addr = bidx.pos();
    let fadb_addr = fahd_addr + 28;
    let mut fadb = b"FADB\0\0".to_vec();
    fadb.extend_from_slice(&fahd_addr.to_le_bytes());
    fadb.push(0x80);
    fadb = with_checksum(fadb);
    let mut page0 = Vec::new();
    page0.extend_from_slice(&ch0_addr.to_le_bytes());
    page0.extend_from_slice(&ch1_addr.to_le_bytes());
    fadb.extend_from_slice(&with_checksum(page0));

    let mut fahd = b"FAHD\0\0".to_vec();
    fahd.push(8);
    fahd.push(1);
    fahd.extend_from_slice(&3_u64.to_le_bytes());
    fahd.extend_from_slice(&fadb_addr.to_le_bytes());
    let fahd_cs = with_checksum(fahd);
    assert_eq!(fahd_cs.len(), 28);
    assert_eq!(bidx.append(&fahd_cs), fahd_addr);
    assert_eq!(bidx.append(&fadb), fadb_addr);

    let mut flay = vec![4, 2, 0, 2, 8];
    flay.extend_from_slice(&1_u64.to_le_bytes());
    flay.extend_from_slice(&8_u64.to_le_bytes());
    flay.push(3);
    flay.push(0);
    flay.extend_from_slice(&fahd_addr.to_le_bytes());
    let dfa = bidx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[3], None)),
        (mt::LAYOUT, 0, flay),
    ]);
    let ridx = bidx.add_group(&[link_hard("fa", dfa)], &[]);
    File::from_bytes(bidx.finish_v2(2, ridx, UNDEF, 0)).unwrap()
}

struct ElinkFixture {
    _guard: MutexGuard<'static, ()>,
    _td: TempDirGuard,
    parent_file: PathBuf,
    sub_dir: PathBuf,
    link_parent: PathBuf,
}

impl ElinkFixture {
    fn new() -> Self {
        let guard = ELINK_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let td = TempDirGuard::new("elink_tests");

        let mut bt = H5Builder::new_v2_placeholder(0);
        let tdset = bt.add_ohdr_v2(&[
            (mt::DATATYPE, 0, dt_f64_le()),
            (mt::DATASPACE, 0, ds_scalar()),
            (mt::LAYOUT, 0, layout_compact(&99.0_f64.to_le_bytes())),
        ]);
        let troot = bt.add_group(&[link_hard("t", tdset)], &[]);
        let tbytes = bt.finish_v2(2, troot, UNDEF, 0);

        let sub_dir = td.path.join("prefix");
        std::fs::create_dir_all(&sub_dir).unwrap();
        let abs_target = td.path.join("abs_target.h5");
        let pre_target = sub_dir.join("pre_target.h5");
        let rel_target = td.path.join("rel_target.h5");
        std::fs::write(&abs_target, &tbytes).unwrap();
        std::fs::write(&pre_target, &tbytes).unwrap();
        std::fs::write(&rel_target, &tbytes).unwrap();

        let parent_file = td.path.join("parent.h5");
        let mut bp = H5Builder::new_v2_placeholder(0);
        let pr = bp.add_group(
            &[
                link_external("abs", &abs_target.to_string_lossy(), "/t", 0),
                link_external("abs_fb", "/no/such/path/rel_target.h5", "/t", 0),
                link_external("pre", "pre_target.h5", "/t", 0),
                link_external("dir", "rel_target.h5", "/t", 0),
                link_external("miss", "missing_target.h5", "/t", 0),
            ],
            &[],
        );
        std::fs::write(&parent_file, bp.finish_v2(2, pr, UNDEF, 0)).unwrap();

        let link_parent = td.path.join("parent_sym.h5");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&parent_file, &link_parent).unwrap();

        Self {
            _guard: guard,
            _td: td,
            parent_file,
            sub_dir,
            link_parent,
        }
    }
}

fn read_elink_f64(path: &Path, name: &str) -> Result<Vec<f64>, Hdf5Error> {
    let f = File::open(path)?;
    f.root()?.dataset(name)?.read_f64()
}

fn build_layout_v1_compact_dataset(b: &mut H5Builder) -> u64 {
    let mut l1 = vec![1, 1, 0, 0, 0, 0, 0, 0];
    l1.extend_from_slice(&1_u32.to_le_bytes());
    l1.extend_from_slice(&8_u32.to_le_bytes());
    l1.extend_from_slice(&5.5_f64.to_le_bytes());
    b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, l1),
    ])
}

fn build_btree_v1_level1_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let c_addr = b.append(&88.0_f64.to_le_bytes());
    let c_oob = b.append(&99.0_f64.to_le_bytes());
    let mut bt_leaf = b"TREE\x01\x00".to_vec();
    bt_leaf.extend_from_slice(&2_u16.to_le_bytes());
    bt_leaf.extend_from_slice(&UNDEF.to_le_bytes());
    bt_leaf.extend_from_slice(&UNDEF.to_le_bytes());
    for &(off, ca) in &[(0_u64, c_addr), (5_u64, c_oob)] {
        bt_leaf.extend_from_slice(&8_u32.to_le_bytes());
        bt_leaf.extend_from_slice(&0_u32.to_le_bytes());
        bt_leaf.extend_from_slice(&off.to_le_bytes());
        bt_leaf.extend_from_slice(&0_u64.to_le_bytes());
        bt_leaf.extend_from_slice(&ca.to_le_bytes());
    }
    let bt_leaf_addr = b.append(&bt_leaf);
    let mut bt_root = b"TREE\x01\x01".to_vec();
    bt_root.extend_from_slice(&1_u16.to_le_bytes());
    bt_root.extend_from_slice(&UNDEF.to_le_bytes());
    bt_root.extend_from_slice(&UNDEF.to_le_bytes());
    bt_root.extend_from_slice(&8_u32.to_le_bytes());
    bt_root.extend_from_slice(&0_u32.to_le_bytes());
    bt_root.extend_from_slice(&0_u64.to_le_bytes());
    bt_root.extend_from_slice(&0_u64.to_le_bytes());
    bt_root.extend_from_slice(&bt_leaf_addr.to_le_bytes());
    let bt_root_addr = b.append(&bt_root);

    let mut l2_chk = vec![2, 2, 2, 0, 0, 0, 0, 0];
    l2_chk.extend_from_slice(&bt_root_addr.to_le_bytes());
    l2_chk.extend_from_slice(&1_u32.to_le_bytes());
    l2_chk.extend_from_slice(&8_u32.to_le_bytes());
    let d_bt1 = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[1], None)),
        (mt::LAYOUT, 0, l2_chk),
    ]);
    let root = b.add_group(&[link_hard("bt1", d_bt1)], &[]);
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap()
}

fn build_extensible_array_paged_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let p_ch0 = b.append(&1.0_f64.to_le_bytes());
    let p_ch4 = b.append(&5.0_f64.to_le_bytes());

    let eahd_addr = b.pos();
    let eaib_addr = eahd_addr + 72;
    let mut eahd = b"EAHD\0\0".to_vec();
    eahd.extend_from_slice(&[8, 8, 1, 2, 2, 1]);
    for _ in 0..4 {
        eahd.extend_from_slice(&0_u64.to_le_bytes());
    }
    eahd.extend_from_slice(&8_u64.to_le_bytes());
    eahd.extend_from_slice(&2_u64.to_le_bytes());
    eahd.extend_from_slice(&eaib_addr.to_le_bytes());
    let eahd_cs = with_checksum(eahd);
    assert_eq!(eahd_cs.len(), 72);

    let mut eaib = b"EAIB\0\0".to_vec();
    eaib.extend_from_slice(&eahd_addr.to_le_bytes());
    eaib.extend_from_slice(&p_ch0.to_le_bytes());
    eaib.extend_from_slice(&UNDEF.to_le_bytes());
    eaib.extend_from_slice(&UNDEF.to_le_bytes());
    let easb_addr = eaib_addr + (eaib.len() as u64) + 6 * 8 + 4;
    eaib.extend_from_slice(&easb_addr.to_le_bytes());
    for _ in 0..5 {
        eaib.extend_from_slice(&UNDEF.to_le_bytes());
    }
    let eaib_cs = with_checksum(eaib);

    let eadb_addr = easb_addr + 37;
    let mut easb = b"EASB\0\0".to_vec();
    easb.extend_from_slice(&eahd_addr.to_le_bytes());
    easb.push(0);
    easb.extend_from_slice(&[0x80, 0x00]);
    easb.extend_from_slice(&eadb_addr.to_le_bytes());
    easb.extend_from_slice(&UNDEF.to_le_bytes());
    let easb_cs = with_checksum(easb);
    assert_eq!(easb_cs.len(), 37);

    let mut eadb = b"EADB\0\0".to_vec();
    eadb.extend_from_slice(&eahd_addr.to_le_bytes());
    eadb.push(0);
    let eadb_hdr_cs = with_checksum(eadb);
    let mut eadb_page0 = Vec::new();
    eadb_page0.extend_from_slice(&p_ch4.to_le_bytes());
    eadb_page0.extend_from_slice(&UNDEF.to_le_bytes());
    let eadb_p0_cs = with_checksum(eadb_page0);

    assert_eq!(b.append(&eahd_cs), eahd_addr);
    assert_eq!(b.append(&eaib_cs), eaib_addr);
    assert_eq!(b.append(&easb_cs), easb_addr);
    assert_eq!(b.append(&eadb_hdr_cs), eadb_addr);
    b.append(&eadb_p0_cs);

    let mut lea = vec![4, 2, 0, 2, 8];
    lea.extend_from_slice(&1_u64.to_le_bytes());
    lea.extend_from_slice(&8_u64.to_le_bytes());
    lea.push(4);
    lea.extend_from_slice(&[0; 5]);
    lea.extend_from_slice(&eahd_addr.to_le_bytes());
    let d_ea = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[8], Some(&[UNDEF]))),
        (mt::LAYOUT, 0, lea),
    ]);
    let root = b.add_group(&[link_hard("ea", d_ea)], &[]);
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap()
}

fn build_symbol_table_btree_level1_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let heap_bytes = b"sub_sym\0d1\0s_sym\0";
    let hdata_addr = b.append(heap_bytes);
    let mut lheap = b"HEAP\0\0\0\0".to_vec();
    lheap.extend_from_slice(&(heap_bytes.len() as u64).to_le_bytes());
    lheap.extend_from_slice(&0_u64.to_le_bytes());
    lheap.extend_from_slice(&hdata_addr.to_le_bytes());
    let lheap_addr = b.append(&lheap);

    let d1 = build_layout_v1_compact_dataset(&mut b);

    let mut snod = b"SNOD\x01\x00".to_vec();
    snod.extend_from_slice(&2_u16.to_le_bytes());
    snod.extend_from_slice(&0_u64.to_le_bytes());
    snod.extend_from_slice(&d1.to_le_bytes());
    snod.extend_from_slice(&1_u32.to_le_bytes());
    snod.extend_from_slice(&0_u32.to_le_bytes());
    snod.extend_from_slice(&[0; 16]);
    snod.extend_from_slice(&11_u64.to_le_bytes());
    snod.extend_from_slice(&UNDEF.to_le_bytes());
    snod.extend_from_slice(&2_u32.to_le_bytes());
    snod.extend_from_slice(&0_u32.to_le_bytes());
    let mut scr = [0_u8; 16];
    scr[0..4].copy_from_slice(&8_u32.to_le_bytes());
    snod.extend_from_slice(&scr);
    let snod_addr = b.append(&snod);

    let mut grp_l0 = b"TREE\x00\x00".to_vec();
    grp_l0.extend_from_slice(&1_u16.to_le_bytes());
    grp_l0.extend_from_slice(&UNDEF.to_le_bytes());
    grp_l0.extend_from_slice(&UNDEF.to_le_bytes());
    grp_l0.extend_from_slice(&0_u64.to_le_bytes());
    grp_l0.extend_from_slice(&snod_addr.to_le_bytes());
    let grp_l0_addr = b.append(&grp_l0);

    let mut grp_l1 = b"TREE\x00\x01".to_vec();
    grp_l1.extend_from_slice(&1_u16.to_le_bytes());
    grp_l1.extend_from_slice(&UNDEF.to_le_bytes());
    grp_l1.extend_from_slice(&UNDEF.to_le_bytes());
    grp_l1.extend_from_slice(&0_u64.to_le_bytes());
    grp_l1.extend_from_slice(&grp_l0_addr.to_le_bytes());
    let grp_l1_addr = b.append(&grp_l1);

    let mut st_msg = Vec::new();
    st_msg.extend_from_slice(&grp_l1_addr.to_le_bytes());
    st_msg.extend_from_slice(&lheap_addr.to_le_bytes());
    let sym_grp = b.add_ohdr_v2(&[(mt::SYMBOL_TABLE, 0, st_msg)]);

    let root = b.add_group(&[link_hard("sym", sym_grp)], &[]);
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap()
}

fn append_filtered_nested_fractal_heap(b: &mut H5Builder, dtarget: u64) -> (u64, u8) {
    let lnk = link_hard("m", dtarget);
    let lnk_h = link_hard("h", dtarget);
    let lnk_h_z = zlib_stored(&lnk_h);
    let huge_addr = b.append(&lnk_h_z);

    let frhp_pos = b.pos();
    let ffilt = filter_pipeline_v2(&[(1, 0, &[], None)]);
    let frhp_len = 142 + 12 + ffilt.len() + 4;
    let huge_bt_pos = frhp_pos + frhp_len as u64;

    let mut h_btlf = b"BTLF\0\0".to_vec();
    h_btlf.extend_from_slice(&huge_addr.to_le_bytes());
    h_btlf.extend_from_slice(&(lnk_h_z.len() as u64).to_le_bytes());
    h_btlf.extend_from_slice(&0_u32.to_le_bytes());
    h_btlf.extend_from_slice(&(lnk_h.len() as u64).to_le_bytes());
    h_btlf.extend_from_slice(&1_u64.to_le_bytes());
    let h_btlf_cs = with_checksum(h_btlf);
    let h_btlf_pos = huge_bt_pos + 38;

    let mut h_bthd = b"BTHD\0\0".to_vec();
    h_bthd.extend_from_slice(&512_u32.to_le_bytes());
    h_bthd.extend_from_slice(&36_u16.to_le_bytes());
    h_bthd.extend_from_slice(&0_u16.to_le_bytes());
    h_bthd.extend_from_slice(&[0; 2]);
    h_bthd.extend_from_slice(&h_btlf_pos.to_le_bytes());
    h_bthd.extend_from_slice(&1_u16.to_le_bytes());
    h_bthd.extend_from_slice(&1_u64.to_le_bytes());
    let h_bthd_cs = with_checksum(h_bthd);
    assert_eq!(h_bthd_cs.len(), 38);

    let root_fhib_pos = h_btlf_pos + h_btlf_cs.len() as u64;
    let child_fhib_pos = root_fhib_pos + 67;
    let child_fhdb_pos = child_fhib_pos + 59;

    let mut fhdb_raw = vec![0_u8; 64];
    fhdb_raw[0..4].copy_from_slice(b"FHDB");
    fhdb_raw[5..13].copy_from_slice(&frhp_pos.to_le_bytes());
    fhdb_raw[15..15 + lnk.len()].copy_from_slice(&lnk);
    let fhdb_z = zlib_stored(&fhdb_raw);

    let mut child_fhib = b"FHIB\0".to_vec();
    child_fhib.extend_from_slice(&frhp_pos.to_le_bytes());
    child_fhib.extend_from_slice(&128_u16.to_le_bytes());
    child_fhib.extend_from_slice(&UNDEF.to_le_bytes());
    child_fhib.extend_from_slice(&0_u64.to_le_bytes());
    child_fhib.extend_from_slice(&0_u32.to_le_bytes());
    child_fhib.extend_from_slice(&child_fhdb_pos.to_le_bytes());
    child_fhib.extend_from_slice(&(fhdb_z.len() as u64).to_le_bytes());
    child_fhib.extend_from_slice(&0_u32.to_le_bytes());
    let child_fhib_cs = with_checksum(child_fhib);
    assert_eq!(child_fhib_cs.len(), 59);

    let mut root_fhib = b"FHIB\0".to_vec();
    root_fhib.extend_from_slice(&frhp_pos.to_le_bytes());
    root_fhib.extend_from_slice(&0_u16.to_le_bytes());
    for _ in 0..2 {
        root_fhib.extend_from_slice(&UNDEF.to_le_bytes());
        root_fhib.extend_from_slice(&0_u64.to_le_bytes());
        root_fhib.extend_from_slice(&0_u32.to_le_bytes());
    }
    root_fhib.extend_from_slice(&child_fhib_pos.to_le_bytes());
    let root_fhib_cs = with_checksum(root_fhib);
    assert_eq!(root_fhib_cs.len(), 67);

    let mut frhp = b"FRHP\0".to_vec();
    frhp.extend_from_slice(&8_u16.to_le_bytes());
    frhp.extend_from_slice(&(ffilt.len() as u16).to_le_bytes());
    frhp.push(0);
    frhp.extend_from_slice(&256_u32.to_le_bytes());
    frhp.extend_from_slice(&0_u64.to_le_bytes());
    frhp.extend_from_slice(&huge_bt_pos.to_le_bytes());
    frhp.extend_from_slice(&0_u64.to_le_bytes());
    frhp.extend_from_slice(&UNDEF.to_le_bytes());
    for _ in 0..8 {
        frhp.extend_from_slice(&0_u64.to_le_bytes());
    }
    frhp.extend_from_slice(&1_u16.to_le_bytes());
    frhp.extend_from_slice(&64_u64.to_le_bytes());
    frhp.extend_from_slice(&64_u64.to_le_bytes());
    frhp.extend_from_slice(&16_u16.to_le_bytes());
    frhp.extend_from_slice(&1_u16.to_le_bytes());
    frhp.extend_from_slice(&root_fhib_pos.to_le_bytes());
    frhp.extend_from_slice(&3_u16.to_le_bytes());
    frhp.extend_from_slice(&0_u64.to_le_bytes());
    frhp.extend_from_slice(&0_u32.to_le_bytes());
    frhp.extend_from_slice(&ffilt);
    let frhp_cs = with_checksum(frhp);
    assert_eq!(frhp_cs.len(), frhp_len);

    assert_eq!(b.append(&frhp_cs), frhp_pos);
    assert_eq!(b.append(&h_bthd_cs), huge_bt_pos);
    assert_eq!(b.append(&h_btlf_cs), h_btlf_pos);
    assert_eq!(b.append(&root_fhib_cs), root_fhib_pos);
    assert_eq!(b.append(&child_fhib_cs), child_fhib_pos);
    assert_eq!(b.append(&fhdb_z), child_fhdb_pos);
    (frhp_pos, lnk.len() as u8)
}

fn append_btree_v2_depth2_name_index(b: &mut H5Builder, link_len: u8) -> u64 {
    let mut id_man = vec![0x00_u8];
    id_man.extend_from_slice(&207_u16.to_le_bytes());
    id_man.push(link_len);
    id_man.resize(8, 0);
    let mut rec = vec![0_u8; 4];
    rec.extend_from_slice(&id_man);

    let btlf_a = b.append(&with_checksum([b"BTLF\0\0".as_slice(), &rec].concat()));
    let btlf_b = b.append(&with_checksum([b"BTLF\0\0".as_slice(), &rec].concat()));

    let mut btin1_a = b"BTIN\0\0".to_vec();
    btin1_a.extend_from_slice(&btlf_a.to_le_bytes());
    btin1_a.push(1);
    let btin1_a_addr = b.append(&with_checksum(btin1_a));

    let mut btin1_b = b"BTIN\0\0".to_vec();
    btin1_b.extend_from_slice(&btlf_b.to_le_bytes());
    btin1_b.push(1);
    let btin1_b_addr = b.append(&with_checksum(btin1_b));

    let mut btin2 = b"BTIN\0\0".to_vec();
    btin2.extend_from_slice(&rec);
    btin2.extend_from_slice(&btin1_a_addr.to_le_bytes());
    btin2.push(0);
    btin2.extend_from_slice(&1_u16.to_le_bytes());
    btin2.extend_from_slice(&btin1_b_addr.to_le_bytes());
    btin2.push(0);
    btin2.extend_from_slice(&1_u16.to_le_bytes());
    let btin2_addr = b.append(&with_checksum(btin2));

    let mut n_bthd = b"BTHD\0\0".to_vec();
    n_bthd.extend_from_slice(&512_u32.to_le_bytes());
    n_bthd.extend_from_slice(&12_u16.to_le_bytes());
    n_bthd.extend_from_slice(&2_u16.to_le_bytes());
    n_bthd.extend_from_slice(&[0; 2]);
    n_bthd.extend_from_slice(&btin2_addr.to_le_bytes());
    n_bthd.extend_from_slice(&1_u16.to_le_bytes());
    n_bthd.extend_from_slice(&3_u64.to_le_bytes());
    b.append(&with_checksum(n_bthd))
}

fn build_dense_group_nested_fractal_heap_fixture() -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let dtarget = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&3.25_f64.to_le_bytes())),
    ]);
    let (frhp_pos, link_len) = append_filtered_nested_fractal_heap(&mut b, dtarget);
    let n_bthd_addr = append_btree_v2_depth2_name_index(&mut b, link_len);

    let mut linfo = vec![0_u8, 1];
    linfo.extend_from_slice(&0_u64.to_le_bytes());
    linfo.extend_from_slice(&frhp_pos.to_le_bytes());
    linfo.extend_from_slice(&n_bthd_addr.to_le_bytes());
    let dense_grp = b.add_ohdr_v2(&[(mt::LINK_INFO, 0, linfo)]);
    let root = b.add_group(&[link_hard("dg", dense_grp)], &[]);
    File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap()
}

// --- Error Display and File::open ---

#[test]
fn hdf5_error_io_display_formats_message() {
    let err = Hdf5Error::Io("io".into());
    assert!(err.to_string().contains("HDF5"));
    let _: &dyn std::error::Error = &err;
}

#[test]
fn hdf5_error_format_display_formats_message() {
    let err = Hdf5Error::Format("fmt".into());
    assert!(err.to_string().contains("HDF5"));
}

#[test]
fn hdf5_error_unsupported_display_formats_message() {
    let err = Hdf5Error::Unsupported("unsup".into());
    assert!(err.to_string().contains("HDF5"));
}

#[test]
fn hdf5_error_not_found_display_formats_message() {
    let err = Hdf5Error::NotFound("nf".into());
    assert!(err.to_string().contains("HDF5"));
}

#[test]
fn hdf5_error_undefined_display_formats_message() {
    let err = Hdf5Error::Undefined("undef".into());
    assert!(err.to_string().contains("HDF5"));
}

#[test]
fn file_open_missing_path_returns_io_error() {
    assert!(matches!(
        File::open("/no/such/hdf5_file.h5"),
        Err(Hdf5Error::Io(_))
    ));
}

// --- Superblock versions and validation ---

#[test]
fn superblock_v0_opens_root_group() {
    let f = File::from_bytes(make_sb_v01(0)).unwrap();
    assert_eq!(f.root().unwrap().path(), "/");
}

#[test]
fn superblock_v1_opens_root_group() {
    let f = File::from_bytes(make_sb_v01(1)).unwrap();
    assert_eq!(f.root().unwrap().path(), "/");
}

#[test]
fn superblock_v3_after_user_block_opens_root_group() {
    let f = File::from_bytes(make_v3_user_block_bytes()).unwrap();
    assert_eq!(f.root().unwrap().path(), "/");
}

#[test]
fn superblock_missing_signature_returns_error() {
    assert!(File::from_bytes(vec![0; 16]).is_err());
}

#[test]
fn superblock_bad_version_returns_error() {
    let mut bytes = make_v3_user_block_bytes();
    bytes[520] = 4;
    assert!(File::from_bytes(bytes).is_err());
}

#[test]
fn superblock_bad_offset_size_returns_error() {
    let mut bytes = make_v3_user_block_bytes();
    bytes[521] = 3;
    assert!(File::from_bytes(bytes).is_err());
}

#[test]
fn superblock_bad_length_size_returns_error() {
    let mut bytes = make_v3_user_block_bytes();
    bytes[522] = 3;
    assert!(File::from_bytes(bytes).is_err());
}

#[test]
fn superblock_bad_checksum_returns_error() {
    let mut bytes = make_v3_user_block_bytes();
    bytes[559] ^= 1;
    assert!(File::from_bytes(bytes).is_err());
}

#[test]
fn superblock_truncated_header_returns_error() {
    let bytes = make_v3_user_block_bytes();
    assert!(File::from_bytes(bytes[..540].to_vec()).is_err());
}

// --- Object headers v1/v2 and continuations ---

#[test]
fn ohdr_v1_continuation_and_nil_parse_empty_group() {
    let f = File::from_bytes(make_ohdr_v1_cont_img()).unwrap();
    assert_eq!(f.root().unwrap().links().unwrap(), vec![]);
}

#[test]
fn ohdr_v1_bad_version_returns_error() {
    let mut img = make_ohdr_v1_cont_img();
    img[128] = 9;
    assert!(File::from_bytes(img).unwrap().root().is_err());
}

#[test]
fn ohdr_v2_options_and_ochk_continuation_parse_empty_group() {
    let f = File::from_bytes(make_ohdr_v2_cont_img()).unwrap();
    assert_eq!(f.root().unwrap().links().unwrap(), vec![]);
}

#[test]
fn ohdr_v2_bad_ochk_signature_returns_error() {
    let (bytes, _) = make_ohdr_v2_bad_ochk_img();
    assert!(File::from_bytes(bytes).unwrap().root().is_err());
}

#[test]
fn ohdr_v2_bad_version_returns_error() {
    let (mut bytes, root_off) = make_ohdr_v2_bad_ochk_img();
    bytes[root_off + 4] = 99;
    assert!(File::from_bytes(bytes).unwrap().root().is_err());
}

// --- Shared messages, object types, and attribute versions ---

#[test]
fn shared_sohm_heap_datatype_reads_dataset_f64() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().dataset("d1").unwrap().read_f64().unwrap(), vec![7.25]);
}

#[test]
fn shared_committed_v1_datatype_reads_dataset_f64() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().dataset("d2").unwrap().read_f64().unwrap(), vec![7.25]);
}

#[test]
fn group_exists_committed_datatype_returns_datatype_kind() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().exists("dt").unwrap(), Some(ObjectType::Datatype));
}

#[test]
fn group_exists_missing_link_returns_none() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().exists("missing").unwrap(), None);
}

#[test]
fn group_exists_unknown_object_class_returns_error() {
    let f = build_sohm_and_shared_fixture();
    assert!(f.root().unwrap().exists("unk").is_err());
}

#[test]
fn group_open_dataset_as_group_returns_error() {
    let f = build_sohm_and_shared_fixture();
    assert!(f.root().unwrap().group("d1").is_err());
}

#[test]
fn group_open_datatype_as_dataset_returns_error() {
    let f = build_sohm_and_shared_fixture();
    assert!(f.root().unwrap().dataset("dt").is_err());
}

#[test]
fn attr_v1_reads_f64_value() {
    let f = build_sohm_and_shared_fixture();
    let a = f.root().unwrap().attr("a").unwrap();
    assert_eq!(a.read_f64().unwrap(), vec![3.5]);
}

#[test]
fn attr_v1_raw_returns_file_bytes() {
    let f = build_sohm_and_shared_fixture();
    let a = f.root().unwrap().attr("a").unwrap();
    assert_eq!(a.raw(), &3.5_f32.to_le_bytes());
}

#[test]
fn attr_v3_shared_datatype_reads_f64() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().attr("b").unwrap().read_f64().unwrap(), vec![9.5]);
}

#[test]
fn group_attr_missing_name_returns_error() {
    let f = build_sohm_and_shared_fixture();
    assert!(f.root().unwrap().attr("nope").is_err());
}

#[test]
fn group_attr_names_returns_declared_order() {
    let f = build_sohm_and_shared_fixture();
    assert_eq!(f.root().unwrap().attr_names().unwrap(), vec!["a", "b"]);
}

// --- Links, strings, compound datasets/attrs, and error paths ---

#[test]
fn dataset_vlen_strings_reads_gcol_and_undef_entries() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().dataset("v").unwrap().read_vlen_strings().unwrap(),
        vec![b"hello".to_vec(), Vec::new()]
    );
}

#[test]
fn dataset_soft_link_relative_resolves_target() {
    let f = build_links_strings_compound_fixture();
    let r = f.root().unwrap();
    assert_eq!(r.dataset("sub/rel_c").unwrap().dtype(), r.dataset("sub/c").unwrap().dtype());
}

#[test]
fn dataset_soft_link_absolute_resolves_target() {
    let f = build_links_strings_compound_fixture();
    let r = f.root().unwrap();
    assert_eq!(r.dataset("abs_v").unwrap().dtype(), r.dataset("v").unwrap().dtype());
}

#[test]
fn dataset_compound_f64_reads_requested_fields() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().dataset("sub/c").unwrap().read_compound_f64(&["x", "y"]).unwrap(),
        vec![vec![1.5], vec![9.25]]
    );
}

#[test]
fn dataset_compound_f64_missing_field_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("sub/c").unwrap().read_compound_f64(&["nope"]).is_err());
}

#[test]
fn dataset_compound_f64_on_non_compound_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("v").unwrap().read_compound_f64(&["x"]).is_err());
}

#[test]
fn dataset_fixed_strings_matching_width_preserves_spacepad() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().dataset("fs").unwrap().read_fixed_strings(4).unwrap(),
        vec![b"ab  ".to_vec(), b"xyz ".to_vec()]
    );
}

#[test]
fn dataset_fixed_strings_shorter_width_truncates_elements() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().dataset("fs").unwrap().read_fixed_strings(2).unwrap(),
        vec![b"ab".to_vec(), b"xy".to_vec()]
    );
}

#[test]
fn dataset_fixed_strings_utf8_cset_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("fsu").unwrap().read_fixed_strings(4).is_err());
}

#[test]
fn dataset_fixed_strings_on_non_string_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("v").unwrap().read_fixed_strings(4).is_err());
}

#[test]
fn dataset_vlen_strings_on_non_vlen_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("fs").unwrap().read_vlen_strings().is_err());
}

#[test]
fn group_soft_link_cycle_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("bad/loop").is_err());
}

#[test]
fn group_external_link_bad_version_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("bad/badv").is_err());
}

#[test]
fn group_external_link_bad_flags_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("bad/badf").is_err());
}

#[test]
fn group_user_defined_link_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().dataset("bad/u").is_err());
}

#[test]
fn attr_fixed_strings_pads_to_target_width() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().attr("fs").unwrap().read_fixed_strings(3).unwrap(),
        vec![b"hi ".to_vec()]
    );
}

#[test]
fn attr_vlen_strings_reads_global_heap_string() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().attr("vs").unwrap().read_vlen_strings(&f).unwrap(),
        vec![b"hello".to_vec()]
    );
}

#[test]
fn attr_i32_reads_scalar_integer() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(f.root().unwrap().attr("iv").unwrap().read_i32().unwrap(), vec![42]);
}

#[test]
fn attr_fixed_strings_on_non_string_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().attr("iv").unwrap().read_fixed_strings(2).is_err());
}

#[test]
fn attr_vlen_strings_on_non_vlen_returns_error() {
    let f = build_links_strings_compound_fixture();
    assert!(f.root().unwrap().attr("iv").unwrap().read_vlen_strings(&f).is_err());
}

#[test]
fn group_names_lists_subgroups() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(f.root().unwrap().group_names().unwrap(), vec!["sub", "bad"]);
}

#[test]
fn group_dataset_names_lists_datasets() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(
        f.root().unwrap().dataset_names().unwrap(),
        vec!["v", "fs", "fsu", "abs_v"]
    );
}

#[test]
fn dataset_shape_returns_declared_dims() {
    let f = build_links_strings_compound_fixture();
    assert_eq!(f.root().unwrap().dataset("v").unwrap().shape(), vec![2]);
}

// --- Deflate, shuffle, fletcher32, and filter pipeline errors ---

#[test]
fn inflate_dynamic_huffman_with_rle_and_slow_codes_decompresses() {
    let z = make_dynamic_huffman_zlib();
    assert_eq!(read_single_deflate_chunk(&z, 4).unwrap(), b"ABCD");
}

#[test]
fn inflate_fixed_huffman_with_backref_decompresses() {
    let z = make_fixed_huffman_zlib();
    assert_eq!(read_single_deflate_chunk(&z, 6).unwrap(), b"ABAABA");
}

#[test]
fn filter_pipeline_v1_with_mask_skip_shuffle_deflate_fletcher32_decompresses() {
    let mut bf = H5Builder::new_v2_placeholder(0);
    let mut zf = zlib_stored(b"ab");
    let fl_sum = fletcher32(&zf);
    zf.extend_from_slice(&fl_sum.to_le_bytes());
    let caddr = bf.append(&zf);

    let mut f_v1 = vec![1, 4, 0, 0, 0, 0, 0, 0];
    push_v1_filter_entry(&mut f_v1, 301, 1, &[], Some("skipme"));
    push_v1_filter_entry(&mut f_v1, 2, 0, &[1], Some("shuf"));
    push_v1_filter_entry(&mut f_v1, 1, 0, &[], None);
    push_v1_filter_entry(&mut f_v1, 3, 0, &[], None);

    let df = bf.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (
            mt::LAYOUT,
            0,
            layout_chunked_single(&[2], 1, caddr, Some((zf.len() as u64, 0x01)), false),
        ),
        (mt::FILTERS, 0, f_v1),
    ]);
    let rootf = bf.add_group(&[link_hard("d", df)], &[]);
    let ff = File::from_bytes(bf.finish_v2(2, rootf, UNDEF, 0)).unwrap();
    assert_eq!(ff.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), b"ab");
}

#[test]
fn filter_unknown_named_returns_error() {
    assert!(read_single_chunk_with_pipeline(&[(300, 0, &[], Some("myfilt"))], &[1, 2, 3, 4], 4).is_err());
}

#[test]
fn filter_unknown_unnamed_returns_error() {
    assert!(read_single_chunk_with_pipeline(&[(300, 0, &[], None)], &[1, 2, 3, 4], 4).is_err());
}

#[test]
fn filter_shuffle_missing_params_returns_error() {
    assert!(read_single_chunk_with_pipeline(&[(2, 0, &[], None)], &[1, 2, 3, 4], 4).is_err());
}

#[test]
fn filter_fletcher32_short_chunk_returns_error() {
    assert!(read_single_chunk_with_pipeline(&[(3, 0, &[], None)], &[1, 2], 4).is_err());
}

#[test]
fn filter_fletcher32_checksum_mismatch_returns_error() {
    assert!(read_single_chunk_with_pipeline(&[(3, 0, &[], None)], &[1, 2, 3, 4, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_zlib_truncated_stream_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0], 4).is_err());
}

#[test]
fn inflate_zlib_bad_compression_method_returns_error() {
    assert!(read_single_deflate_chunk(&[0x79, 0x01, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_zlib_bad_header_checksum_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x02, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_zlib_fdict_flag_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x20, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_stored_block_length_mismatch_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0x01, 0x05, 0x00, 0x00, 0x00, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_reserved_block_type_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0x07, 0, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn inflate_missing_adler32_trailer_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0x01, 0, 0, 0xff, 0xff], 4).is_err());
}

#[test]
fn inflate_adler32_mismatch_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0x01, 0, 0, 0xff, 0xff, 0, 0, 0, 0], 4).is_err());
}

#[test]
fn filter_pipeline_bad_version_returns_error() {
    let f = build_v2_simple_dataset(
        dt_int(1, false, false, 0, 8, false),
        ds_scalar(),
        layout_compact(&[1]),
        vec![(mt::FILTERS, 0, vec![9, 0])],
    );
    assert!(f.root().unwrap().dataset("d").is_err());
}

// --- Layouts, fill values, external data, and chunk indices ---

#[test]
fn layout_virtual_returns_unsupported_error() {
    let f = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), vec![4, 3], vec![]);
    assert!(matches!(
        f.root().unwrap().dataset("d").unwrap().read_raw(),
        Err(Hdf5Error::Unsupported(_))
    ));
}

#[test]
fn layout_compact_short_buffer_returns_error() {
    let f = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), layout_compact(&[1, 2]), vec![]);
    assert!(f.root().unwrap().dataset("d").unwrap().read_raw().is_err());
}

#[test]
fn layout_null_dataspace_undef_contiguous_returns_empty() {
    let f = build_v2_simple_dataset(dt_f64_le(), ds_null(), layout_contiguous(UNDEF, 0), vec![]);
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), Vec::<u8>::new());
}

#[test]
fn fill_v2_defined_value_populates_undef_contiguous() {
    let mut fill_v2_def = vec![2, 0, 2, 1];
    fill_v2_def.extend_from_slice(&8_u32.to_le_bytes());
    fill_v2_def.extend_from_slice(&1.25_f64.to_le_bytes());
    let f = build_v2_simple_dataset(
        dt_f64_le(),
        ds_scalar(),
        layout_contiguous(UNDEF, 8),
        vec![(mt::FILL, 0, fill_v2_def)],
    );
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![1.25]);
}

#[test]
fn fill_v3_fill_time_never_on_undef_returns_undefined_error() {
    let f = build_v2_simple_dataset(
        dt_f64_le(),
        ds_scalar(),
        layout_contiguous(UNDEF, 8),
        vec![(mt::FILL, 0, vec![3, 1 << 2])],
    );
    assert!(matches!(
        f.root().unwrap().dataset("d").unwrap().read_raw(),
        Err(Hdf5Error::Undefined(_))
    ));
}

#[test]
fn fill_old_size_mismatch_returns_error() {
    let f = build_v2_simple_dataset(
        dt_f64_le(),
        ds_scalar(),
        layout_contiguous(UNDEF, 8),
        vec![(mt::FILL_OLD, 0, vec![4, 0, 0, 0, 1, 2, 3, 4])],
    );
    assert!(f.root().unwrap().dataset("d").unwrap().read_raw().is_err());
}

#[test]
fn layout_external_data_file_reads_scalar_f64() {
    let td = TempDirGuard::new("ext_data");
    let f = build_external_data_fixture(&td);
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![42.5]);
}

#[test]
fn chunkidx_fixed_array_paged_reads_present_and_zero_fills_missing_page() {
    let f = build_fixed_array_paged_fixture();
    assert_eq!(f.root().unwrap().dataset("fa").unwrap().read_f64().unwrap(), vec![11.0, 22.0, 0.0]);
}

// --- External links ---

#[test]
fn elink_absolute_path_resolves_target() {
    let fx = ElinkFixture::new();
    assert_eq!(read_elink_f64(&fx.parent_file, "abs").unwrap(), vec![99.0]);
}

#[test]
fn elink_missing_absolute_path_falls_back_to_parent_dir() {
    let fx = ElinkFixture::new();
    assert_eq!(read_elink_f64(&fx.parent_file, "abs_fb").unwrap(), vec![99.0]);
}

#[test]
fn elink_env_prefix_resolves_relative_target() {
    let fx = ElinkFixture::new();
    let _env_guard = EnvVarGuard("HDF5_EXT_PREFIX");
    std::env::set_var("HDF5_EXT_PREFIX", fx.sub_dir.to_string_lossy().as_ref());
    assert_eq!(read_elink_f64(&fx.parent_file, "pre").unwrap(), vec![99.0]);
}

#[test]
fn elink_env_prefix_miss_falls_back_to_parent_dir() {
    let fx = ElinkFixture::new();
    let _env_guard = EnvVarGuard("HDF5_EXT_PREFIX");
    std::env::set_var("HDF5_EXT_PREFIX", fx.sub_dir.to_string_lossy().as_ref());
    assert_eq!(read_elink_f64(&fx.parent_file, "dir").unwrap(), vec![99.0]);
}

#[test]
fn elink_parent_dir_resolves_relative_target() {
    let fx = ElinkFixture::new();
    assert_eq!(read_elink_f64(&fx.parent_file, "dir").unwrap(), vec![99.0]);
}

#[test]
fn elink_missing_target_file_returns_error() {
    let fx = ElinkFixture::new();
    assert!(read_elink_f64(&fx.parent_file, "miss").is_err());
}

#[cfg(unix)]
#[test]
fn elink_symlinked_parent_resolves_via_actual_dir() {
    let fx = ElinkFixture::new();
    assert_eq!(read_elink_f64(&fx.link_parent, "dir").unwrap(), vec![99.0]);
}

// --- Layout v1, B-tree v1 level 1, implicit layout, extensible array, symbol tables ---

#[test]
fn layout_v1_compact_reads_scalar_f64() {
    let mut b = H5Builder::new_v2_placeholder(0);
    let d1 = build_layout_v1_compact_dataset(&mut b);
    let root = b.add_group(&[link_hard("d1", d1)], &[]);
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    assert_eq!(f.root().unwrap().dataset("d1").unwrap().read_f64().unwrap(), vec![5.5]);
}

#[test]
fn chunkidx_btree_v1_level1_skips_out_of_bounds_chunk() {
    let f = build_btree_v1_level1_fixture();
    assert_eq!(f.root().unwrap().dataset("bt1").unwrap().read_f64().unwrap(), vec![88.0]);
}

#[test]
fn layout_v4_implicit_undef_returns_zero_fill() {
    let mut limpl = vec![4, 2, 0, 2, 8];
    limpl.extend_from_slice(&1_u64.to_le_bytes());
    limpl.extend_from_slice(&8_u64.to_le_bytes());
    limpl.push(2);
    limpl.extend_from_slice(&UNDEF.to_le_bytes());
    let f = build_v2_simple_dataset(dt_f64_le(), ds_simple(&[1], None), limpl, vec![]);
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![0.0]);
}

#[test]
fn chunkidx_extensible_array_paged_reads_sparse_elements() {
    let f = build_extensible_array_paged_fixture();
    let vals = f.root().unwrap().dataset("ea").unwrap().read_f64().unwrap();
    assert_eq!(vals.len(), 8);
    assert_eq!(vals[0], 1.0);
}

#[test]
fn group_symbol_table_btree_level1_resolves_hard_link() {
    let f = build_symbol_table_btree_level1_fixture();
    assert_eq!(f.root().unwrap().dataset("sym/sub_sym").unwrap().read_f64().unwrap(), vec![5.5]);
}

// --- Fractal heap nested indirect + compressed FHDB and B-tree v2 depth 2 ---

#[test]
fn dense_group_btree_v2_depth2_lists_all_entries() {
    let f = build_dense_group_nested_fractal_heap_fixture();
    let links = f.root().unwrap().group("dg").unwrap().links().unwrap();
    assert_eq!(links.len(), 3);
}

#[test]
fn fractal_heap_nested_indirect_compressed_direct_block_resolves_target() {
    let f = build_dense_group_nested_fractal_heap_fixture();
    assert_eq!(f.root().unwrap().dataset("dg/m").unwrap().read_f64().unwrap(), vec![3.25]);
}

// --- Multi-block inflate and malformed Huffman bitstreams ---

#[test]
fn inflate_multiblock_stored_zlib_concatenates_blocks() {
    let mut mb = vec![0x78, 0x01];
    mb.extend_from_slice(&[0x00, 0x02, 0x00, 0xFD, 0xFF, b'A', b'B']);
    mb.extend_from_slice(&[0x01, 0x02, 0x00, 0xFD, 0xFF, b'C', b'D']);
    mb.extend_from_slice(&adler32(b"ABCD").to_be_bytes());
    assert_eq!(read_single_deflate_chunk(&mb, 4).unwrap(), b"ABCD");
}

#[test]
fn inflate_stored_block_truncated_payload_returns_error() {
    assert!(read_single_deflate_chunk(&[0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, 1, 2], 4).is_err());
}

#[test]
fn inflate_dynamic_hlit_above_286_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(2, 2);
    w.push_bits(31, 5);
    w.push_bits(0, 5);
    w.push_bits(0, 4);
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}

#[test]
fn inflate_dynamic_oversubscribed_cl_tree_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(2, 2);
    w.push_bits(0, 5);
    w.push_bits(0, 5);
    w.push_bits(1, 4);
    for _ in 0..5 {
        w.push_bits(2, 3);
    }
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}

#[test]
fn inflate_dynamic_repeat_code16_without_prior_length_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(2, 2);
    w.push_bits(0, 5);
    w.push_bits(0, 5);
    w.push_bits(0, 4);
    w.push_bits(1, 3);
    w.push_bits(0, 9);
    w.push_code(0, 1);
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}

#[test]
fn inflate_fixed_invalid_length_symbol_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(1, 2);
    w.push_code(0xC6, 8);
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}

#[test]
fn inflate_fixed_distance_exceeding_output_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(1, 2);
    w.push_code(0x71, 8);
    w.push_code(1, 7);
    w.push_code(4, 5);
    w.push_bits(0, 1);
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}

#[test]
fn inflate_fixed_invalid_distance_symbol_returns_error() {
    let mut w = BitWriter::new();
    w.push_bits(1, 1);
    w.push_bits(1, 2);
    w.push_code(0x71, 8);
    w.push_code(1, 7);
    w.push_code(30, 5);
    assert!(read_single_deflate_chunk(&wrap_zlib_from_bits(w), 4).is_err());
}
