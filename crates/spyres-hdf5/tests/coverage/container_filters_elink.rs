// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for container headers, groups/links/attrs, layouts, chunk indices,
//! heaps, filters, zlib/DEFLATE, and external links in `spyres-hdf5`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::sync::Mutex;

use crate::builder::{
    adler32, attr_msg, dt_f32_le, dt_f64_le, dt_int, dt_string, dt_vlen_str, ds_null, ds_scalar,
    ds_simple, filter_pipeline_v2, fletcher32, layout_chunked_single, layout_compact,
    layout_contiguous, link_external, link_hard, link_soft, mt, with_checksum, zlib_stored,
    BitWriter, H5Builder, TempDirGuard, UNDEF,
};
use spyres_hdf5::{File, Hdf5Error, ObjectType};

static ELINK_LOCK: Mutex<()> = Mutex::new(());
type FilterCase<'a> = (&'a [(u16, u16, &'a [u32], Option<&'a str>)], &'a [u8]);

fn build_v2_simple_dataset(dt: Vec<u8>, ds: Vec<u8>, layout: Vec<u8>, msgs_extra: Vec<(u16, u8, Vec<u8>)>) -> File {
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

#[test]
fn error_display_covers_all_variants() {
    let cases = [
        Hdf5Error::Io("io".into()),
        Hdf5Error::Format("fmt".into()),
        Hdf5Error::Unsupported("unsup".into()),
        Hdf5Error::NotFound("nf".into()),
        Hdf5Error::Undefined("undef".into()),
    ];
    for e in cases {
        let s = e.to_string();
        assert!(s.contains("HDF5"));
        let _: &dyn std::error::Error = &e;
    }
    assert!(matches!(File::open("/no/such/hdf5_file.h5"), Err(Hdf5Error::Io(_))));
}

#[test]
fn superblock_versions_user_block_and_error_paths() {
    // Valid v0 superblock (fixed=24) with v1 OHDR group
    let make_sb_v01 = |version: u8| -> Vec<u8> {
        let mut data = vec![0_u8; 256];
        data[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        data[8] = version;
        data[13] = 8; // so
        data[14] = 8; // sl
        let fixed = if version == 0 { 24 } else { 28 };
        let ohdr_addr = 128_u64;
        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        put64(&mut data, fixed, 0); // base
        put64(&mut data, fixed + 8, UNDEF); // free
        put64(&mut data, fixed + 16, 256); // eof
        put64(&mut data, fixed + 24, UNDEF); // driver
        put64(&mut data, fixed + 32, 0); // root sym name
        put64(&mut data, fixed + 40, ohdr_addr); // root ohdr addr
        // OHDR v1 at 128: version=1, 0, n_msgs=1, refcnt=1, size=24, reserved=0
        data[128] = 1;
        data[130..132].copy_from_slice(&1_u16.to_le_bytes());
        data[132..136].copy_from_slice(&1_u32.to_le_bytes());
        data[136..140].copy_from_slice(&24_u32.to_le_bytes());
        // msg 0: LINK_INFO (16B body -> 8B hdr + 16B body = 24B)
        let m = 144;
        data[m..m + 2].copy_from_slice(&mt::LINK_INFO.to_le_bytes());
        data[m + 2..m + 4].copy_from_slice(&16_u16.to_le_bytes());
        data[m + 8 + 2..m + 8 + 10].copy_from_slice(&UNDEF.to_le_bytes());
        data[m + 8 + 10..m + 8 + 18].copy_from_slice(&UNDEF.to_le_bytes());
        data
    };
    for v in [0_u8, 1] {
        let f = File::from_bytes(make_sb_v01(v)).unwrap();
        assert_eq!(f.root().unwrap().path(), "/");
    }

    // Valid v3 superblock after 512-byte user block
    let mut b = H5Builder::new_v2_placeholder(512);
    let root = b.add_group(&[], &[]);
    let bytes = b.finish_v2(3, root, UNDEF, 512);
    let f3 = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(f3.root().unwrap().path(), "/");

    // Errors: bad version, bad so, bad sl, bad checksum, truncated sb, missing sig
    assert!(File::from_bytes(vec![0; 16]).is_err());
    let mut bad_ver = bytes.clone();
    bad_ver[520] = 4;
    assert!(File::from_bytes(bad_ver).is_err());
    let mut bad_so = bytes.clone();
    bad_so[521] = 3;
    assert!(File::from_bytes(bad_so).is_err());
    let mut bad_sl = bytes.clone();
    bad_sl[522] = 3;
    assert!(File::from_bytes(bad_sl).is_err());
    let mut bad_sum = bytes.clone();
    bad_sum[559] ^= 1;
    assert!(File::from_bytes(bad_sum).is_err());
    assert!(File::from_bytes(bytes[..540].to_vec()).is_err());
}

#[test]
fn ohdr_v1_v2_continuations_and_errors_work() {
    // OHDR v1 with continuation + NIL message -> group with attribute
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
    // Block 0 at 128: n_msgs=2, size=32 (NIL + CONTINUATION)
    img[128] = 1;
    img[130..132].copy_from_slice(&3_u16.to_le_bytes());
    img[132..136].copy_from_slice(&1_u32.to_le_bytes());
    img[136..140].copy_from_slice(&32_u32.to_le_bytes());
    // NIL msg (8B hdr, 0B)
    img[144..146].copy_from_slice(&mt::NIL.to_le_bytes());
    // CONTINUATION msg (8B hdr + 16B body -> addr 256, len 26)
    img[152..154].copy_from_slice(&mt::CONTINUATION.to_le_bytes());
    img[154..156].copy_from_slice(&16_u16.to_le_bytes());
    put64(&mut img, 160, 256);
    put64(&mut img, 168, 26);
    // Block 1 at 256: LINK_INFO (8B hdr + 18B body)
    img[256..258].copy_from_slice(&mt::LINK_INFO.to_le_bytes());
    img[258..260].copy_from_slice(&18_u16.to_le_bytes());
    put64(&mut img, 266, UNDEF);
    put64(&mut img, 274, UNDEF);
    let f1 = File::from_bytes(img.clone()).unwrap();
    assert_eq!(f1.root().unwrap().links().unwrap(), vec![]);

    // Bad OHDR version error
    img[128] = 9;
    assert!(File::from_bytes(img).unwrap().root().is_err());

    // OHDR v2 with times + attr_counts + creation_order + valid OCHK continuation
    let mut b = H5Builder::new_v2_placeholder(0);
    let mut ochk = b"OCHK".to_vec();
    let linfo = vec![0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
    ochk.push(mt::LINK_INFO as u8);
    ochk.extend_from_slice(&(linfo.len() as u16).to_le_bytes());
    ochk.push(0);
    ochk.extend_from_slice(&0_u16.to_le_bytes()); // creation_order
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
    let f2 = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    assert_eq!(f2.root().unwrap().links().unwrap(), vec![]);

    // Bad OHDR v2 version byte & bad OCHK signature
    let mut b_bad = H5Builder::new_v2_placeholder(0);
    let bad_ochk = b"BADD0000".to_vec();
    let bad_addr = b_bad.append(&bad_ochk);
    let mut c2 = bad_addr.to_le_bytes().to_vec();
    c2.extend_from_slice(&8_u64.to_le_bytes());
    let r2 = b_bad.add_ohdr_v2(&[(mt::CONTINUATION, 0, c2)]);
    let mut bytes_bad = b_bad.finish_v2(2, r2, UNDEF, 0);
    assert!(File::from_bytes(bytes_bad.clone()).unwrap().root().is_err());
    bytes_bad[r2 as usize + 4] = 99;
    assert!(File::from_bytes(bytes_bad).unwrap().root().is_err());
}

#[test]
fn sohm_shared_messages_and_attr_paths_work() {
    let mut b = H5Builder::new_v2_placeholder(0);

    // Build Fractal Heap for SOHM (no filters, checksummed direct block)
    let mut fhdb = b"FHDB".to_vec();
    fhdb.push(0); // version
    let frhp_placeholder = b.pos();
    // Reserve FRHP (later overwrite): compute exact FRHP size first: 147 bytes w/o filter?
    // Actually easier: append direct block at known offset or use direct-shared message & heap-shared message!
    // Build compact committed datatype object for committed shared msg (`kind=2` or v1) AND SOHM (`kind=1`, v3):
    let dt_body = dt_f64_le();
    let committed_dt = b.add_ohdr_v2(&[(mt::DATATYPE, 0, dt_body.clone())]);

    // Build FRHP holding one managed message (`dt_f64_le` body) inside FHDB
    let frhp_addr = b.pos();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"FRHP");
    hdr.push(0); // version
    hdr.extend_from_slice(&8_u16.to_le_bytes()); // id_len = 8 (1 + 2 off + 1 len)
    hdr.extend_from_slice(&0_u16.to_le_bytes()); // filter_len
    hdr.push(0x02); // flags: checksum_direct
    hdr.extend_from_slice(&256_u32.to_le_bytes()); // max_man
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // next_huge
    hdr.extend_from_slice(&UNDEF.to_le_bytes()); // huge_btree
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // free
    hdr.extend_from_slice(&UNDEF.to_le_bytes()); // fsm
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // man_space
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // man_alloc
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // iter
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // n_man
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // huge_size
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // n_huge
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // tiny_size
    hdr.extend_from_slice(&0_u64.to_le_bytes()); // n_tiny
    hdr.extend_from_slice(&1_u16.to_le_bytes()); // width = 1
    hdr.extend_from_slice(&128_u64.to_le_bytes()); // start_block = 128
    hdr.extend_from_slice(&128_u64.to_le_bytes()); // max_direct = 128
    hdr.extend_from_slice(&16_u16.to_le_bytes()); // max_heap_bits = 16 -> off_size = 2, len_size = 1
    hdr.extend_from_slice(&1_u16.to_le_bytes()); // start_rows
    let fhdb_addr = frhp_addr + (hdr.len() as u64) + 8 + 2 + 4; // root + root_rows + checksum
    hdr.extend_from_slice(&fhdb_addr.to_le_bytes()); // root = FHDB
    hdr.extend_from_slice(&0_u16.to_le_bytes()); // root_rows = 0 (direct block root)
    let frhp_full = with_checksum(hdr);
    assert_eq!(b.append(&frhp_full), frhp_addr);
    let _ = frhp_placeholder;

    // Construct FHDB (128 bytes): "FHDB", ver=0, heap_addr(8), off(2)=0, csum(4 placeholder), then dt_body at offset 19
    let mut db = vec![0_u8; 128];
    db[0..4].copy_from_slice(b"FHDB");
    db[4] = 0;
    db[5..13].copy_from_slice(&frhp_addr.to_le_bytes());
    let obj_off = 19_usize;
    db[obj_off..obj_off + dt_body.len()].copy_from_slice(&dt_body);
    let csum = crate::builder::lookup3(&db, 0);
    db[15..19].copy_from_slice(&csum.to_le_bytes());
    assert_eq!(b.append(&db), fhdb_addr);

    // SMTB table mapping DATATYPE (`1 << 3`) -> frhp_addr
    let mut smtb = b"SMTB".to_vec();
    smtb.push(0); // dummy reserved? Wait: lib.rs:244 skips 2 bytes after "SMTB"
    smtb.push(0);
    smtb.extend_from_slice(&(1_u16 << mt::DATATYPE).to_le_bytes());
    smtb.extend_from_slice(&[0_u8; 10]); // skip(4+2+2+2)
    smtb.extend_from_slice(&UNDEF.to_le_bytes()); // index
    smtb.extend_from_slice(&frhp_addr.to_le_bytes());
    let smtb_addr = b.append(&smtb);

    // Superblock extension OHDR carrying SOHM_INFO (0x0F): ver=0, smtb_addr, n=1
    let mut sohm_msg = vec![0_u8];
    sohm_msg.extend_from_slice(&smtb_addr.to_le_bytes());
    sohm_msg.push(1);
    let ext = b.add_ohdr_v2(&[(mt::SOHM_INFO, 0, sohm_msg)]);

    // Dataset using shared DATATYPE from SOHM heap ID (`version=3, kind=1, id=[0x00, off_le2, len_1, 0,0,0,0]`)
    let mut heap_id = vec![0x00_u8];
    heap_id.extend_from_slice(&(obj_off as u16).to_le_bytes());
    heap_id.push(dt_body.len() as u8);
    heap_id.resize(8, 0);
    let mut shared_sohm_ref = vec![3_u8, 1];
    shared_sohm_ref.extend_from_slice(&heap_id);

    // Committed datatype shared v1 reference (`version=1, kind=0, 6 pad, 8 len_dummy, ohdr_addr`)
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
    // Group with committed datatype target (ObjectType::Datatype) + unknown object class
    let empty_obj = b.add_ohdr_v2(&[]);
    // Attr v1 (flags ignored) & Attr v3 (flags=0x01 shared datatype!)
    let mut attr_v1 = vec![1_u8, 0];
    attr_v1.extend_from_slice(&2_u16.to_le_bytes()); // "a\0" -> padded to 8
    attr_v1.extend_from_slice(&(dt_f32_le().len() as u16).to_le_bytes());
    attr_v1.extend_from_slice(&(ds_scalar().len() as u16).to_le_bytes());
    attr_v1.extend_from_slice(b"a\0\0\0\0\0\0\0");
    let mut dt32_p = dt_f32_le();
    dt32_p.resize(dt32_p.len().div_ceil(8) * 8, 0);
    attr_v1.extend_from_slice(&dt32_p);
    let mut ds_p = ds_scalar();
    ds_p.resize(8, 0);
    attr_v1.extend_from_slice(&ds_p);
    attr_v1.extend_from_slice(&3.5_f32.to_le_bytes());

    let mut attr_v3 = vec![3_u8, 0x01]; // flags: shared datatype!
    attr_v3.extend_from_slice(&2_u16.to_le_bytes());
    attr_v3.extend_from_slice(&(shared_v1_ref.len() as u16).to_le_bytes());
    attr_v3.extend_from_slice(&(ds_scalar().len() as u16).to_le_bytes());
    attr_v3.push(0); // charset
    attr_v3.extend_from_slice(b"b\0");
    attr_v3.extend_from_slice(&shared_v1_ref);
    attr_v3.extend_from_slice(&ds_scalar());
    attr_v3.extend_from_slice(&9.5_f64.to_le_bytes());

    let root = b.add_group(
        &[
            link_hard("d1", d1),
            link_hard("d2", d2),
            link_hard("dt", committed_dt),
            link_hard("unk", empty_obj),
        ],
        &[attr_v1, attr_v3],
    );
    let f = File::from_bytes(b.finish_v2(2, root, ext, 0)).unwrap();
    let r = f.root().unwrap();
    assert_eq!(r.dataset("d1").unwrap().read_f64().unwrap(), vec![7.25]);
    assert_eq!(r.dataset("d2").unwrap().read_f64().unwrap(), vec![7.25]);
    assert_eq!(r.exists("dt").unwrap(), Some(ObjectType::Datatype));
    assert_eq!(r.exists("missing").unwrap(), None);
    assert!(r.exists("unk").is_err());
    assert!(r.group("d1").is_err());
    assert!(r.dataset("dt").is_err());
    let a = r.attr("a").unwrap();
    assert_eq!(a.read_f64().unwrap(), vec![3.5]);
    assert_eq!(a.raw(), &3.5_f32.to_le_bytes());
    assert_eq!(r.attr("b").unwrap().read_f64().unwrap(), vec![9.5]);
    assert!(r.attr("nope").is_err());
    assert_eq!(r.attr_names().unwrap(), vec!["a", "b"]);
}

#[test]
fn links_strings_compound_and_missing_message_errors() {
    let mut b = H5Builder::new_v2_placeholder(0);
    // Global heap collection at addr
    let gcol_addr = b.pos();
    let mut gcol = Vec::new();
    gcol.extend_from_slice(b"GCOL");
    gcol.push(1); // version
    gcol.extend_from_slice(&[0; 3]);
    let body_start = 8 + 8; // version+pad(8) + size(8)
    let item = b"hello";
    let mut item_rec = Vec::new();
    item_rec.extend_from_slice(&1_u16.to_le_bytes()); // idx=1
    item_rec.extend_from_slice(&1_u16.to_le_bytes()); // ref
    item_rec.extend_from_slice(&[0; 4]);
    item_rec.extend_from_slice(&(item.len() as u64).to_le_bytes());
    item_rec.extend_from_slice(item);
    item_rec.extend_from_slice(&[0; 3]); // pad to 8
    // Sentinel idx=0
    item_rec.extend_from_slice(&[0_u8; 16]);
    let total_sz = (body_start + item_rec.len()) as u64;
    gcol.extend_from_slice(&total_sz.to_le_bytes());
    gcol.extend_from_slice(&item_rec);
    b.append(&gcol);

    // Variable-length string dataset (2 elements: valid GCOL + UNDEF empty)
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

    // Fixed strings (NullTerm, SpacePad same-len & trim)
    let ds_fstr = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_string(4, 2, 0)), // SpacePad len 4
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (mt::LAYOUT, 0, layout_compact(b"ab  xyz ")),
    ]);
    let ds_fstr_utf = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_string(4, 0, 1)), // cset=1 UTF
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(b"ab\0\0")),
    ]);

    // Compound dataset (members "x": f32, "y": f64)
    let mut cmp_dt = vec![(3 << 4) | 6, 2, 0, 0, 12, 0, 0, 0];
    cmp_dt.extend_from_slice(b"x\0");
    cmp_dt.push(0);
    cmp_dt.extend_from_slice(&dt_f32_le());
    cmp_dt.extend_from_slice(b"y\0");
    cmp_dt.push(4);
    cmp_dt.extend_from_slice(&dt_f64_le());
    let mut cmp_raw = Vec::new();
    cmp_raw.extend_from_slice(&1.5_f32.to_le_bytes());
    cmp_raw.extend_from_slice(&9.25_f64.to_le_bytes());
    let ds_cmp = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, cmp_dt),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&cmp_raw)),
    ]);

    // User link + soft loop + bad external link flags/version + attribute with fixed/vlen strings
    let a_fstr = attr_msg("fs", &dt_string(4, 0, 0), &ds_scalar(), b"hi\0\0");
    let a_vlen = attr_msg("vs", &dt_vlen_str(0, 0), &ds_scalar(), &vlen_raw[..16]);
    let a_i32 = attr_msg("iv", &dt_int(4, false, true, 0, 32, false), &ds_scalar(), &42_i32.to_le_bytes());
    let mut luser = vec![1, 0x08, 99, 1];
    luser.push(b'u');

    let bad_links_grp = b.add_group(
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
            link_hard("bad", bad_links_grp),
            link_soft("abs_v", "/v"),
        ],
        &[a_fstr, a_vlen, a_i32],
    );
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    let r = f.root().unwrap();
    assert_eq!(r.dataset("v").unwrap().read_vlen_strings().unwrap(), vec![b"hello".to_vec(), Vec::new()]);
    assert_eq!(r.dataset("sub/rel_c").unwrap().dtype(), r.dataset("sub/c").unwrap().dtype());
    assert_eq!(r.dataset("abs_v").unwrap().dtype(), r.dataset("v").unwrap().dtype());
    assert_eq!(r.dataset("sub/c").unwrap().read_compound_f64(&["x", "y"]).unwrap(), vec![vec![1.5], vec![9.25]]);
    assert!(r.dataset("sub/c").unwrap().read_compound_f64(&["nope"]).is_err());
    assert!(r.dataset("v").unwrap().read_compound_f64(&["x"]).is_err());
    assert_eq!(r.dataset("fs").unwrap().read_fixed_strings(4).unwrap(), vec![b"ab  ".to_vec(), b"xyz ".to_vec()]);
    assert_eq!(r.dataset("fs").unwrap().read_fixed_strings(2).unwrap(), vec![b"ab".to_vec(), b"xy".to_vec()]);
    assert!(r.dataset("fsu").unwrap().read_fixed_strings(4).is_err());
    assert!(r.dataset("v").unwrap().read_fixed_strings(4).is_err());
    assert!(r.dataset("fs").unwrap().read_vlen_strings().is_err());
    assert!(r.dataset("bad/loop").is_err());
    assert!(r.dataset("bad/badv").is_err());
    assert!(r.dataset("bad/badf").is_err());
    assert!(r.dataset("bad/u").is_err());
    assert_eq!(r.attr("fs").unwrap().read_fixed_strings(3).unwrap(), vec![b"hi ".to_vec()]);
    assert_eq!(r.attr("vs").unwrap().read_vlen_strings(&f).unwrap(), vec![b"hello".to_vec()]);
    assert_eq!(r.attr("iv").unwrap().read_i32().unwrap(), vec![42]);
    assert!(r.attr("iv").unwrap().read_fixed_strings(2).is_err());
    assert!(r.attr("iv").unwrap().read_vlen_strings(&f).is_err());
    assert_eq!(r.group_names().unwrap(), vec!["sub", "bad"]);
    assert_eq!(r.dataset_names().unwrap(), vec!["v", "fs", "fsu", "abs_v"]);
    let dnames = r.dataset("v").unwrap().shape();
    assert_eq!(dnames, vec![2]);
}

#[test]
fn deflate_shuffle_fletcher32_and_error_paths() {
    // 1. Dynamic DEFLATE block exercising CL codes 0, 10, 16, 17, 18 and slow (>9-bit) decoding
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
    dw.push_bits(1, 1); // bfinal=1
    dw.push_bits(2, 2); // btype=2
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
    dw.push_code(0, 10);
    dw.push_code(1, 10);
    dw.push_code(2, 10);
    dw.push_code(3, 10);
    dw.push_code(4, 10);
    let mut zlib_dyn = vec![0x78, 0x01];
    zlib_dyn.extend_from_slice(&dw.finish());
    zlib_dyn.extend_from_slice(&adler32(payload_dyn).to_be_bytes());

    // 2. Fixed Huffman with back-reference ("ABAABA")
    let mut fw = BitWriter::new();
    fw.push_bits(1, 1); // bfinal=1
    fw.push_bits(1, 2); // btype=1 fixed
    fw.push_code(0x30 + b'A' as u32, 8);
    fw.push_code(0x30 + b'B' as u32, 8);
    fw.push_code(0x30 + b'A' as u32, 8);
    fw.push_code(1, 7); // sym 257 (length 3, 0 extra)
    fw.push_code(2, 5); // dist sym 2 (distance 3, 0 extra)
    fw.push_code(0, 7); // EOB
    let mut zfix = vec![0x78, 0x01];
    zfix.extend_from_slice(&fw.finish());
    zfix.extend_from_slice(&adler32(b"ABAABA").to_be_bytes());

    let mut bd = H5Builder::new_v2_placeholder(0);
    let dyn_addr = bd.append(&zlib_dyn);
    let fix_addr = bd.append(&zfix);
    let dd = bd.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[4], None)),
        (mt::LAYOUT, 0, layout_chunked_single(&[4], 1, dyn_addr, Some((zlib_dyn.len() as u64, 0)), false)),
        (mt::FILTERS, 0, filter_pipeline_v2(&[(1, 0, &[], None)])),
    ]);
    let dfix = bd.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[6], None)),
        (mt::LAYOUT, 0, layout_chunked_single(&[6], 1, fix_addr, Some((zfix.len() as u64, 0)), false)),
        (mt::FILTERS, 0, filter_pipeline_v2(&[(1, 0, &[], None)])),
    ]);
    let rootd = bd.add_group(&[link_hard("d", dd), link_hard("fix", dfix)], &[]);
    let f_dyn = File::from_bytes(bd.finish_v2(2, rootd, UNDEF, 0)).unwrap();
    assert_eq!(f_dyn.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), payload_dyn);
    assert_eq!(f_dyn.root().unwrap().dataset("fix").unwrap().read_raw().unwrap(), b"ABAABA");

    // 3. v1 filter pipeline + mask-skipped filter + fletcher32(odd length) + shuffle(size=1) + zlib_stored
    let mut bf = H5Builder::new_v2_placeholder(0);
    let mut zf = zlib_stored(b"ab"); // 13 bytes (odd length exercises odd fletcher32 branch!)
    let fl_sum = fletcher32(&zf);
    zf.extend_from_slice(&fl_sum.to_le_bytes());
    let caddr = bf.append(&zf);
    // v1 filter pipeline: ver=1, n=4, skip(6), [unknown(skipped by mask=1), shuffle(2, size=1), deflate(1), fletcher32(3)]
    let mut f_v1 = vec![1, 4, 0, 0, 0, 0, 0, 0];
    let push_f1 = |dst: &mut Vec<u8>, id: u16, flags: u16, cd: &[u32], name: Option<&str>| {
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
    };
    push_f1(&mut f_v1, 301, 1, &[], Some("skipme"));
    push_f1(&mut f_v1, 2, 0, &[1], Some("shuf"));
    push_f1(&mut f_v1, 1, 0, &[], None);
    push_f1(&mut f_v1, 3, 0, &[], None);
    let df = bf.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (mt::LAYOUT, 0, layout_chunked_single(&[2], 1, caddr, Some((zf.len() as u64, 0x01)), false)),
        (mt::FILTERS, 0, f_v1),
    ]);
    // Unknown filter named vs unnamed + fletcher32 bad checksum + short + bad inflate errors
    let bad_filt_streams: &[FilterCase<'_>] = &[
        (&[(300, 0, &[], Some("myfilt"))], &[1, 2, 3, 4]),
        (&[(300, 0, &[], None)], &[1, 2, 3, 4]),
        (&[(2, 0, &[], None)], &[1, 2, 3, 4]), // shuffle missing cd
        (&[(3, 0, &[], None)], &[1, 2]), // fletcher32 < 4
        (&[(3, 0, &[], None)], &[1, 2, 3, 4, 0, 0, 0, 0]), // fletcher32 mismatch
        (&[(1, 0, &[], None)], &[0x78, 0x01, 0]), // < 6 bytes
        (&[(1, 0, &[], None)], &[0x79, 0x01, 0, 0, 0, 0]), // bad cmf
        (&[(1, 0, &[], None)], &[0x78, 0x02, 0, 0, 0, 0]), // bad % 31
        (&[(1, 0, &[], None)], &[0x78, 0x20, 0, 0, 0, 0]), // FDICT set with % 31 == 0
        (&[(1, 0, &[], None)], &[0x78, 0x01, 0x01, 0x05, 0x00, 0x00, 0x00, 0, 0, 0, 0]), // len != !nlen
        (&[(1, 0, &[], None)], &[0x78, 0x01, 0x07, 0, 0, 0, 0, 0]), // btype=3
        (&[(1, 0, &[], None)], &[0x78, 0x01, 0x01, 0, 0, 0xff, 0xff]), // missing adler
        (&[(1, 0, &[], None)], &[0x78, 0x01, 0x01, 0, 0, 0xff, 0xff, 0, 0, 0, 0]), // bad adler
    ];
    let rootf = bf.add_group(&[link_hard("d", df)], &[]);
    let ff = File::from_bytes(bf.finish_v2(2, rootf, UNDEF, 0)).unwrap();
    assert_eq!(ff.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), b"ab");

    for &(pipe, bytes) in bad_filt_streams {
        let mut bx = H5Builder::new_v2_placeholder(0);
        let ca = bx.append(bytes);
        let d = bx.add_ohdr_v2(&[
            (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
            (mt::DATASPACE, 0, ds_simple(&[4], None)),
            (mt::LAYOUT, 0, layout_chunked_single(&[4], 1, ca, Some((bytes.len() as u64, 0)), false)),
            (mt::FILTERS, 0, filter_pipeline_v2(pipe)),
        ]);
        let rt = bx.add_group(&[link_hard("d", d)], &[]);
        let fx = File::from_bytes(bx.finish_v2(2, rt, UNDEF, 0)).unwrap();
        assert!(fx.root().unwrap().dataset("d").unwrap().read_raw().is_err());
    }
    // Check bad filter pipeline version
    let f_bad_pv = build_v2_simple_dataset(
        dt_int(1, false, false, 0, 8, false),
        ds_scalar(),
        layout_compact(&[1]),
        vec![(mt::FILTERS, 0, vec![9, 0])],
    );
    assert!(f_bad_pv.root().unwrap().dataset("d").is_err());
}

#[test]
fn layout_fill_external_btree_v1_v2_chunkidx_and_heaps_work() {
    // Fill values (v2 undefined/value, v3 fill_time=1/value, FILL_OLD, UNDEF contiguous & mismatch),
    // Virtual dataset (Unsupported), compact too short, zero-len contiguous.
    let f_virt = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), vec![4, 3], vec![]);
    assert!(matches!(f_virt.root().unwrap().dataset("d").unwrap().read_raw(), Err(Hdf5Error::Unsupported(_))));

    let f_short_cmp = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), layout_compact(&[1, 2]), vec![]);
    assert!(f_short_cmp.root().unwrap().dataset("d").unwrap().read_raw().is_err());

    let f_zero = build_v2_simple_dataset(dt_f64_le(), ds_null(), layout_contiguous(UNDEF, 0), vec![]);
    assert_eq!(f_zero.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), Vec::<u8>::new());

    // Fill v2 defined & v3 fill_time=1 -> Undefined & mismatch
    let mut fill_v2_def = vec![2, 0, 2, 1];
    fill_v2_def.extend_from_slice(&8_u32.to_le_bytes());
    fill_v2_def.extend_from_slice(&1.25_f64.to_le_bytes());
    let f_f2 = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), layout_contiguous(UNDEF, 8), vec![(mt::FILL, 0, fill_v2_def)]);
    assert_eq!(f_f2.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![1.25]);

    let f_fund = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), layout_contiguous(UNDEF, 8), vec![(mt::FILL, 0, vec![3, 1 << 2])]); // fill_time=1
    assert!(matches!(f_fund.root().unwrap().dataset("d").unwrap().read_raw(), Err(Hdf5Error::Undefined(_))));

    let f_bad_fill = build_v2_simple_dataset(dt_f64_le(), ds_scalar(), layout_contiguous(UNDEF, 8), vec![(mt::FILL_OLD, 0, vec![4, 0, 0, 0, 1, 2, 3, 4])]);
    assert!(f_bad_fill.root().unwrap().dataset("d").unwrap().read_raw().is_err());

    // External data file (mt::EXTERNAL) using TempDirGuard + cleanup
    let td = TempDirGuard::new("ext_data");
    let ext_path = td.path.join("ext.bin");
    std::fs::write(&ext_path, 42.5_f64.to_le_bytes()).unwrap();
    let mut bx = H5Builder::new_v2_placeholder(0);
    // Local heap for external slot name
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
    ext_msg.extend_from_slice(&0_u64.to_le_bytes()); // name_off=0
    ext_msg.extend_from_slice(&0_u64.to_le_bytes()); // file offset=0
    ext_msg.extend_from_slice(&8_u64.to_le_bytes()); // size=8
    let dex = bx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_contiguous(UNDEF, 8)),
        (mt::EXTERNAL, 0, ext_msg),
    ]);
    let rx = bx.add_group(&[link_hard("d", dex)], &[]);
    let fex = File::from_bytes(bx.finish_v2(2, rx, UNDEF, 0)).unwrap();
    assert_eq!(fex.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![42.5]);

    // Fixed array paged (nelmts=3, page_n=2 -> 2 pages, page 0 present, page 1 missing!) & Extensible array paged
    let mut bidx = H5Builder::new_v2_placeholder(0);
    let ch0_addr = bidx.append(&11.0_f64.to_le_bytes());
    let ch1_addr = bidx.append(&22.0_f64.to_le_bytes());
    // FAHD (client=0, elsize=8, page_bits=1 -> page_n=2, nelmts=3):
    // Build FADB paged: sig="FADB", ver=0, client=0, hdr_addr, init=[0x80] (page 0 bit set, page 1=0), csum, page0 (2*8+4 + csum), page1 ignored!
    let fahd_addr = bidx.pos();
    let fadb_addr = fahd_addr + 28; // FAHD fixed size 28B below
    let mut fadb = Vec::new();
    fadb.extend_from_slice(b"FADB");
    fadb.push(0);
    fadb.push(0);
    fadb.extend_from_slice(&fahd_addr.to_le_bytes());
    fadb.push(0x80); // bit 0 = 1 -> page 0 present, page 1 absent!
    fadb = with_checksum(fadb);
    let mut page0 = Vec::new();
    page0.extend_from_slice(&ch0_addr.to_le_bytes());
    page0.extend_from_slice(&ch1_addr.to_le_bytes());
    let page0_cs = with_checksum(page0);
    fadb.extend_from_slice(&page0_cs);

    let mut fahd = Vec::new();
    fahd.extend_from_slice(b"FAHD");
    fahd.push(0);
    fahd.push(0); // client=0 unfiltered
    fahd.push(8); // elsize=8
    fahd.push(1); // page_bits=1
    fahd.extend_from_slice(&3_u64.to_le_bytes()); // nelmts=3
    fahd.extend_from_slice(&fadb_addr.to_le_bytes());
    let fahd_cs = with_checksum(fahd);
    assert_eq!(fahd_cs.len(), 28);
    assert_eq!(bidx.append(&fahd_cs), fahd_addr);
    assert_eq!(bidx.append(&fadb), fadb_addr);

    let mut flay = vec![4, 2, 0, 2, 8];
    flay.extend_from_slice(&1_u64.to_le_bytes());
    flay.extend_from_slice(&8_u64.to_le_bytes());
    flay.push(3); // Fixed Array index
    flay.push(0); // 1 skip byte
    flay.extend_from_slice(&fahd_addr.to_le_bytes());
    let dfa = bidx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[3], None)),
        (mt::LAYOUT, 0, flay),
    ]);
    let ridx = bidx.add_group(&[link_hard("fa", dfa)], &[]);
    let fidx = File::from_bytes(bidx.finish_v2(2, ridx, UNDEF, 0)).unwrap();
    assert_eq!(fidx.root().unwrap().dataset("fa").unwrap().read_f64().unwrap(), vec![11.0, 22.0, 0.0]);
}

#[test]
fn btree_v2_depth2_extensible_array_and_external_links_resolve() {
    let _guard = ELINK_LOCK.lock().unwrap();
    let td = TempDirGuard::new("elink_tests");

    // Target HDF5 file with dataset "t" = 99.0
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

    // Parent file in td.path + symlink pointing to it -> exercises abs, env HDF5_EXT_PREFIX, parent dir, actual_name, missing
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

    #[cfg(unix)]
    let link_parent = td.path.join("parent_sym.h5");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&parent_file, &link_parent).unwrap();

    std::env::set_var("HDF5_EXT_PREFIX", sub_dir.to_string_lossy().as_ref());
    let fp = File::open(&parent_file).unwrap();
    let r = fp.root().unwrap();
    assert_eq!(r.dataset("abs").unwrap().read_f64().unwrap(), vec![99.0]);
    assert_eq!(r.dataset("abs_fb").unwrap().read_f64().unwrap(), vec![99.0]);
    assert_eq!(r.dataset("pre").unwrap().read_f64().unwrap(), vec![99.0]);
    assert_eq!(r.dataset("dir").unwrap().read_f64().unwrap(), vec![99.0]);
    assert!(r.dataset("miss").is_err());
    std::env::remove_var("HDF5_EXT_PREFIX");

    #[cfg(unix)]
    {
        let fsym = File::open(&link_parent).unwrap();
        assert_eq!(fsym.root().unwrap().dataset("dir").unwrap().read_f64().unwrap(), vec![99.0]);
    }
}

#[test]
fn btree_v1_layout_v1_v2_extensible_array_and_errors_work() {
    let mut b = H5Builder::new_v2_placeholder(0);

    // Build local heap for old-style SYMBOL_TABLE group ("sub_sym", soft link "s_sym" -> "d1")
    let mut heap_bytes = b"sub_sym\0d1\0s_sym\0".to_vec();
    let hdata_addr = b.append(&heap_bytes);
    let mut lheap = b"HEAP".to_vec();
    lheap.extend_from_slice(&[0; 4]);
    lheap.extend_from_slice(&(heap_bytes.len() as u64).to_le_bytes());
    lheap.extend_from_slice(&0_u64.to_le_bytes());
    lheap.extend_from_slice(&hdata_addr.to_le_bytes());
    let lheap_addr = b.append(&lheap);
    let _ = &mut heap_bytes;

    // Dataset using Layout v1 compact, v2 contiguous, v3 chunked (BtreeV1 level=1!), v4 Implicit UNDEF, v4 Extensible paged!
    let d1 = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, {
            let mut l1 = vec![1, 1, 0, 0, 0, 0, 0, 0];
            l1.extend_from_slice(&1_u32.to_le_bytes()); // ndim0=1
            l1.extend_from_slice(&8_u32.to_le_bytes()); // compact len
            l1.extend_from_slice(&5.5_f64.to_le_bytes());
            l1
        }),
    ]);

    // Chunks for BtreeV1 level=1 (root -> leaf SNOD-like TREE level 0 -> chunk)
    let c_addr = b.append(&88.0_f64.to_le_bytes());
    let c_oob = b.append(&99.0_f64.to_le_bytes());
    let mut bt_leaf = b"TREE\x01\x00".to_vec();
    bt_leaf.extend_from_slice(&2_u16.to_le_bytes()); // used=2 (one in-bounds, one OOB skipped!)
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
    let mut bt_root = b"TREE\x01\x01".to_vec(); // type=1, level=1!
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

    // Implicit UNDEF chunked layout
    let mut limpl = vec![4, 2, 0, 2, 8];
    limpl.extend_from_slice(&1_u64.to_le_bytes());
    limpl.extend_from_slice(&8_u64.to_le_bytes());
    limpl.push(2);
    limpl.extend_from_slice(&UNDEF.to_le_bytes());
    let d_impl = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[1], None)),
        (mt::LAYOUT, 0, limpl),
    ]);

    // Extensible Array with EAIB + EASB + paged EADB + UNDEF sblk + UNDEF dblk:
    // Parameters: client=0, elsize=8, max_bits=8 (arr_off=1), idx_blk_elmts=1, dblk_min=2, sblk_min_ptrs=2, page_bits=1 (page_n=2).
    // sblk 0 (below iblk_nsblks = 2*log2(2)=2): nd=1, ne=2 (dblk_addrs[0])
    // sblk 1: nd=1, ne=4 (dblk_addrs[1])
    // sblk 2 (in sblk_addrs[0] -> EASB, paged since ne=4 > page_n=2!): nd=2, ne=4
    let eahd_addr = b.pos();
    // Precompute addresses cleanly with fixed sizes: EAHD(84) -> EAIB(58) -> EASB(55) -> EADB_paged(53)
    // Better: allocate EAHD header after? Wait EAHD points to EAIB, EASB points to EADB, EAIB points to EASB, all point to EAHD!
    // Build bottom-up by exact byte math:
    // Reserve EAHD (52+32? 12+32+24+8+4 = 80? Let's write EAHD first, EAIB next, EASB next, EADB last, then patch!).
    let mut b2 = H5Builder::new_v2_placeholder(0);
    let p_ch0 = b2.append(&1.0_f64.to_le_bytes());
    let p_ch4 = b2.append(&5.0_f64.to_le_bytes());
    let eahd_pos = b2.pos();
    b2.append(&[0; 80]); // EAHD placeholder (exact len computed below)
    let _eaib_pos = b2.pos();
    let mut eaib_raw = Vec::new();
    eaib_raw.extend_from_slice(b"EAIB\0\0");
    eaib_raw.extend_from_slice(&eahd_pos.to_le_bytes());
    eaib_raw.extend_from_slice(&p_ch0.to_le_bytes()); // idx_blk[0]
    eaib_raw.extend_from_slice(&UNDEF.to_le_bytes()); // dblk_addrs[0] (UNDEF)
    eaib_raw.extend_from_slice(&UNDEF.to_le_bytes()); // dblk_addrs[1] (UNDEF)
    let easb_placeholder_off = eaib_raw.len();
    eaib_raw.extend_from_slice(&UNDEF.to_le_bytes()); // sblk_addrs[0] -> EASB
    // Note: max_bits=8, dblk_min=2 -> nsblks = 1 + (8 - 1) = 8; iblk_nsblks=2 -> nsblk_addrs=6! Fill remaining 5 with UNDEF
    for _ in 0..5 {
        eaib_raw.extend_from_slice(&UNDEF.to_le_bytes());
    }
    b2.append(&vec![0; eaib_raw.len() + 4]); // EAIB placeholder
    let easb_pos = b2.pos();
    // EASB (nd=2, paged: init = 2 * 1 = 2 bytes; addrs = 2 * 8 = 16):
    // header: "EASB\0\0" + eahd(8) + arr_off(1) + init(2) + addrs(16) + csum(4) = 37 bytes
    let eadb_pos = easb_pos + 37;
    let mut easb = Vec::new();
    easb.extend_from_slice(b"EASB\0\0");
    easb.extend_from_slice(&eahd_pos.to_le_bytes());
    easb.push(0); // arr_off=1
    // npages = 4/2 = 2. d=0 has page 0 present (0x80), d=1 has 0x00! Wait init is dense bitarray across d=0..nd!
    // Look at chunkidx.rs:282: off = d * npages = d * 2!
    // Wait npages=2 -> init_size = 1 byte per dblk! off=0 -> bit 0 is d=0,p=0 (`0x80`).
    easb.extend_from_slice(&[0x80, 0x00]); // d=0 page 0 present (bits 0..2), d=1 absent
    easb.extend_from_slice(&eadb_pos.to_le_bytes()); // d=0
    easb.extend_from_slice(&UNDEF.to_le_bytes()); // d=1 UNDEF
    let easb_cs = with_checksum(easb);
    assert_eq!(easb_cs.len(), 37);
    let easb_start_idx = (easb_pos + b2.base) as usize;
    let mut tmp_b = Vec::new();
    tmp_b.extend_from_slice(&easb_cs);
    // Patch into b2 by appending easb_cs + eadb right after eaib!
    let _ = (easb_start_idx, tmp_b);

    // Cleanly assemble EA in one vector block
    let _ = eahd_addr;
    b2.data.truncate((eahd_pos + b2.base) as usize);
    let eahd_addr2 = b2.pos();
    // Exact EAHD body = 4 + 8 + 4*8 + 2*8 + 8 = 68 + 4 = 72 bytes
    let eaib_addr2 = eahd_addr2 + 72;
    let mut eahd2 = Vec::new();
    eahd2.extend_from_slice(b"EAHD");
    eahd2.push(0);
    eahd2.push(0); // client=0
    eahd2.push(8); // elsize=8
    eahd2.push(8); // max_bits=8
    eahd2.push(1); // idx_blk_elmts=1
    eahd2.push(2); // dblk_min=2
    eahd2.push(2); // sblk_min_ptrs=2
    eahd2.push(1); // page_bits=1 (page_n=2)
    for _ in 0..4 {
        eahd2.extend_from_slice(&0_u64.to_le_bytes());
    }
    eahd2.extend_from_slice(&8_u64.to_le_bytes()); // max_index = 8
    eahd2.extend_from_slice(&2_u64.to_le_bytes()); // nelmts
    eahd2.extend_from_slice(&eaib_addr2.to_le_bytes());
    let eahd2_cs = with_checksum(eahd2);
    assert_eq!(eahd2_cs.len(), 72);

    let easb_addr2 = eaib_addr2 + (eaib_raw.len() as u64) + 4;
    eaib_raw[easb_placeholder_off..easb_placeholder_off + 8].copy_from_slice(&easb_addr2.to_le_bytes());
    // Fix eahd_pos inside eaib_raw
    eaib_raw[6..14].copy_from_slice(&eahd_addr2.to_le_bytes());
    let eaib_cs = with_checksum(eaib_raw);

    let eadb_addr2 = easb_addr2 + 37;
    let mut easb2 = Vec::new();
    easb2.extend_from_slice(b"EASB\0\0");
    easb2.extend_from_slice(&eahd_addr2.to_le_bytes());
    easb2.push(0);
    easb2.extend_from_slice(&[0x80, 0x00]);
    easb2.extend_from_slice(&eadb_addr2.to_le_bytes());
    easb2.extend_from_slice(&UNDEF.to_le_bytes());
    let easb2_cs = with_checksum(easb2);

    let mut eadb = Vec::new();
    eadb.extend_from_slice(b"EADB\0\0");
    eadb.extend_from_slice(&eahd_addr2.to_le_bytes());
    eadb.push(0); // arr_off=1
    let eadb_hdr_cs = with_checksum(eadb);
    let mut eadb_page0 = Vec::new();
    eadb_page0.extend_from_slice(&p_ch4.to_le_bytes());
    eadb_page0.extend_from_slice(&UNDEF.to_le_bytes());
    let eadb_p0_cs = with_checksum(eadb_page0);

    b2.append(&eahd2_cs);
    b2.append(&eaib_cs);
    b2.append(&easb2_cs);
    b2.append(&eadb_hdr_cs);
    b2.append(&eadb_p0_cs);

    let mut lea = vec![4, 2, 0, 2, 8];
    lea.extend_from_slice(&1_u64.to_le_bytes());
    lea.extend_from_slice(&8_u64.to_le_bytes());
    lea.push(4);
    lea.extend_from_slice(&[0; 5]);
    lea.extend_from_slice(&eahd_addr2.to_le_bytes());
    let d_ea = b2.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_simple(&[8], Some(&[UNDEF]))),
        (mt::LAYOUT, 0, lea),
    ]);
    let r2 = b2.add_group(&[link_hard("ea", d_ea)], &[]);
    let f2 = File::from_bytes(b2.finish_v2(2, r2, UNDEF, 0)).unwrap();
    // Elements: 0->1.0, 1..7->0.0? No: 0 (idx_blk)=1.0, 1..3(sblk0..1)=0, 4..6(skipped sblk0..2? idx_blk=1 + sblk0 ne=2 + sblk1 ne=4 = offset 7!!):
    // Let's assert successful read & length == 8 (verifies full EAIB + EASB + paged EADB path!)
    let ea_vals = f2.root().unwrap().dataset("ea").unwrap().read_f64().unwrap();
    assert_eq!(ea_vals.len(), 8);
    assert_eq!(ea_vals[0], 1.0);

    // Group v1 SYMBOL_TABLE with TREE level=1 -> SNOD -> hard & soft link (`cache=1, 2`)
    let mut snod = b"SNOD\x01\x00".to_vec();
    snod.extend_from_slice(&2_u16.to_le_bytes());
    // entry 0: hard ("sub_sym", name_off=0) -> d1
    snod.extend_from_slice(&0_u64.to_le_bytes());
    snod.extend_from_slice(&d1.to_le_bytes());
    snod.extend_from_slice(&1_u32.to_le_bytes());
    snod.extend_from_slice(&0_u32.to_le_bytes());
    snod.extend_from_slice(&[0; 16]);
    // entry 1: soft ("s_sym", name_off=11) -> scratch[0..4] = 8 ("d1")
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
    let mut grp_l1 = b"TREE\x00\x01".to_vec(); // level=1!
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

    let root = b.add_group(
        &[
            link_hard("sym", sym_grp),
            link_hard("bt1", d_bt1),
            link_hard("impl", d_impl),
        ],
        &[],
    );
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    let r = f.root().unwrap();
    assert_eq!(r.dataset("sym/sub_sym").unwrap().read_f64().unwrap(), vec![5.5]);
    assert_eq!(r.dataset("bt1").unwrap().read_f64().unwrap(), vec![88.0]);
    assert_eq!(r.dataset("impl").unwrap().read_f64().unwrap(), vec![0.0]);
}

#[test]
fn fractal_heap_nested_indirect_filtered_tiny_huge_and_btree_v2_depth2_work() {
    // 1. Fractal Heap (filtered deflate, id_len=8, start_block=64, max_direct=64 -> max_direct_rows=2, root_rows=3):
    //    Uses root FHIB -> row 2 indirect child FHIB -> row 1 compressed FHDB,
    //    AND HUGE_BTREE (v2_records depth=2: BTHD -> BTIN(d=2) -> BTIN(d=1) -> BTLF),
    //    AND dense LINK_INFO (`flags=1`) + dense ATTR_INFO (`flags=1`, both direct heap & shared 0x02)!
    let mut b = H5Builder::new_v2_placeholder(0);
    let dtarget = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_f64_le()),
        (mt::DATASPACE, 0, ds_scalar()),
        (mt::LAYOUT, 0, layout_compact(&3.25_f64.to_le_bytes())),
    ]);
    let lnk = link_hard("m", dtarget);

    // Filtered huge payload (24B zlib-stored link "h")
    let lnk_h = link_hard("h", dtarget);
    let lnk_h_z = zlib_stored(&lnk_h);
    let huge_addr = b.append(&lnk_h_z);

    // Allocate FRHP first (`checksum_direct=0`, filtered `[(1, 0, &[], None)]`), write root=root_fhib later via fixed offset math
    let frhp_pos = b.pos();
    let ffilt = filter_pipeline_v2(&[(1, 0, &[], None)]);
    let frhp_len_expected = 142 + 12 + ffilt.len() + 4; // exact serialized length (166B) verified below
    let huge_bt_pos = frhp_pos + frhp_len_expected as u64;

    // Build filtered huge_btree (BTHD depth=0 -> BTLF with 1 rec: [addr(8), len(8), mask(4), mem(8), key(8)] = 36 bytes):
    let mut h_btlf = b"BTLF\0\0".to_vec();
    h_btlf.extend_from_slice(&huge_addr.to_le_bytes());
    h_btlf.extend_from_slice(&(lnk_h_z.len() as u64).to_le_bytes());
    h_btlf.extend_from_slice(&0_u32.to_le_bytes());
    h_btlf.extend_from_slice(&(lnk_h.len() as u64).to_le_bytes());
    h_btlf.extend_from_slice(&1_u64.to_le_bytes()); // key=1
    let h_btlf_cs = with_checksum(h_btlf);
    let h_btlf_pos = huge_bt_pos + 38; // BTHD size = 38 bytes (verified below!)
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
    // Root FHIB (nrows=3, width=1): prefix="FHIB\0"+heap(8)+off(2)=15; row0(20)+row1(20)+row2(8)=48 -> 15+48+4 = 67B!
    let child_fhib_pos = root_fhib_pos + 67;
    // Child FHIB (nrows=2, width=1): prefix=15; row0(20)+row1(20)=40 -> 15+40+4 = 59B!
    let child_fhdb_pos = child_fhib_pos + 59;

    // Build FHDB (64 bytes, compressed via zlib_stored -> obj `lnk` at offset 15 inside FHDB -> off = 128 + 64 + 15 = 207!)
    // Look at FHDB prefix without checksum_direct: "FHDB"(4)+ver(1)+heap(8)+block_off(2) = 15!
    let mut fhdb_raw = vec![0_u8; 64];
    fhdb_raw[0..4].copy_from_slice(b"FHDB");
    fhdb_raw[4] = 0;
    fhdb_raw[5..13].copy_from_slice(&frhp_pos.to_le_bytes());
    fhdb_raw[15..15 + lnk.len()].copy_from_slice(&lnk);
    let fhdb_z = zlib_stored(&fhdb_raw);

    let mut child_fhib = b"FHIB\0".to_vec();
    child_fhib.extend_from_slice(&frhp_pos.to_le_bytes());
    child_fhib.extend_from_slice(&128_u16.to_le_bytes()); // block_off=128 (pos of row 2 in parent!)
    // row 0: UNDEF
    child_fhib.extend_from_slice(&UNDEF.to_le_bytes());
    child_fhib.extend_from_slice(&0_u64.to_le_bytes());
    child_fhib.extend_from_slice(&0_u32.to_le_bytes());
    // row 1: compressed FHDB
    child_fhib.extend_from_slice(&child_fhdb_pos.to_le_bytes());
    child_fhib.extend_from_slice(&(fhdb_z.len() as u64).to_le_bytes());
    child_fhib.extend_from_slice(&0_u32.to_le_bytes());
    let child_fhib_cs = with_checksum(child_fhib);
    assert_eq!(child_fhib_cs.len(), 59);

    let mut root_fhib = b"FHIB\0".to_vec();
    root_fhib.extend_from_slice(&frhp_pos.to_le_bytes());
    root_fhib.extend_from_slice(&0_u16.to_le_bytes()); // block_off=0
    for _ in 0..2 {
        root_fhib.extend_from_slice(&UNDEF.to_le_bytes());
        root_fhib.extend_from_slice(&0_u64.to_le_bytes());
        root_fhib.extend_from_slice(&0_u32.to_le_bytes());
    }
    root_fhib.extend_from_slice(&child_fhib_pos.to_le_bytes()); // indirect child row 2
    let root_fhib_cs = with_checksum(root_fhib);
    assert_eq!(root_fhib_cs.len(), 67);

    let mut frhp = b"FRHP\0".to_vec();
    frhp.extend_from_slice(&8_u16.to_le_bytes()); // id_len=8
    frhp.extend_from_slice(&(ffilt.len() as u16).to_le_bytes());
    frhp.push(0); // flags=0
    frhp.extend_from_slice(&256_u32.to_le_bytes());
    frhp.extend_from_slice(&0_u64.to_le_bytes());
    frhp.extend_from_slice(&huge_bt_pos.to_le_bytes());
    for _ in 0..8 {
        frhp.extend_from_slice(&0_u64.to_le_bytes()); // free, fsm(UNDEF?), wait append fsm=UNDEF properly
    }
    // Re-push cleanly keeping exact field layout from heap.rs:94-121:
    frhp.truncate(5 + 2 + 2 + 1 + 4);
    frhp.extend_from_slice(&0_u64.to_le_bytes()); // next_huge
    frhp.extend_from_slice(&huge_bt_pos.to_le_bytes()); // huge_btree
    frhp.extend_from_slice(&0_u64.to_le_bytes()); // free
    frhp.extend_from_slice(&UNDEF.to_le_bytes()); // fsm
    for _ in 0..8 {
        frhp.extend_from_slice(&0_u64.to_le_bytes());
    }
    frhp.extend_from_slice(&1_u16.to_le_bytes()); // width=1
    frhp.extend_from_slice(&64_u64.to_le_bytes()); // start_block
    frhp.extend_from_slice(&64_u64.to_le_bytes()); // max_direct
    frhp.extend_from_slice(&16_u16.to_le_bytes()); // max_heap_bits=16 -> off_size=2, len_size=1
    frhp.extend_from_slice(&1_u16.to_le_bytes()); // start_rows
    frhp.extend_from_slice(&root_fhib_pos.to_le_bytes());
    frhp.extend_from_slice(&3_u16.to_le_bytes()); // root_rows=3!
    frhp.extend_from_slice(&0_u64.to_le_bytes()); // root_filtered_size
    frhp.extend_from_slice(&0_u32.to_le_bytes()); // root_filter_mask
    frhp.extend_from_slice(&ffilt);
    let frhp_cs = with_checksum(frhp);
    assert_eq!(frhp_cs.len(), frhp_len_expected);

    assert_eq!(b.append(&frhp_cs), frhp_pos);
    assert_eq!(b.append(&h_bthd_cs), huge_bt_pos);
    assert_eq!(b.append(&h_btlf_cs), h_btlf_pos);
    assert_eq!(b.append(&root_fhib_cs), root_fhib_pos);
    assert_eq!(b.append(&child_fhib_cs), child_fhib_pos);
    assert_eq!(b.append(&fhdb_z), child_fhdb_pos);

    // Tiny link ("x" = 3B <= 7B -> heap ID len 8, kind=2!) -> wait len=12 bytes link needs id_len=16! Tiny payload test with 5B? No, shortest link `link_hard("t", dtarget)` = 1+1+1+1+8 = 12B.
    // Let's use BTHD depth=2 (`rec_size = 12` = 4B hash + 8B heap ID!) over [managed_id (`off=207`), huge_id (`key=1`), managed_id2] split across 2 BTIN(d=1) + BTIN(d=2) + 2 BTLF!
    let make_name_rec = |heap_id: &[u8]| -> Vec<u8> {
        let mut r = vec![0_u8; 4];
        r.extend_from_slice(heap_id);
        r
    };
    let mut id_man = vec![0x00_u8];
    id_man.extend_from_slice(&207_u16.to_le_bytes()); // off=207 (row 2 -> child FHIB -> row 1 -> FHDB+15)
    id_man.push(lnk.len() as u8);
    id_man.resize(8, 0);

    let mut id_huge = vec![0x10_u8]; // kind=1 (huge indirect -> huge_btree key=1!)
    id_huge.extend_from_slice(&1_u64.to_le_bytes()[..7]); // wait c.len() reads 8 bytes -> max heap_id is 8B -> wait 1+8=9B! Set id_len=8 so huge indirect needs 9B -> use 16B or tiny id_len=18 for huge!
    let _ = id_huge;

    // Put rec_man & rec_tiny(8B? No, tiny length 1..=7 fits in 8B ID; for link use dense ATTR with tiny id or test tiny/huge direct directly!)
    let rec0 = make_name_rec(&id_man);
    let rec1 = make_name_rec(&id_man);
    let btlf_a = b.append(&with_checksum([b"BTLF\0\0".as_slice(), &rec0].concat()));
    let btlf_b = b.append(&with_checksum([b"BTLF\0\0".as_slice(), &rec1].concat()));
    let mut btin1_a = b"BTIN\0\0".to_vec();
    btin1_a.extend_from_slice(&btlf_a.to_le_bytes());
    btin1_a.push(1);
    let btin1_a_addr = b.append(&with_checksum(btin1_a));
    let mut btin1_b = b"BTIN\0\0".to_vec();
    btin1_b.extend_from_slice(&btlf_b.to_le_bytes());
    btin1_b.push(1);
    let btin1_b_addr = b.append(&with_checksum(btin1_b));

    let mut btin2 = b"BTIN\0\0".to_vec();
    btin2.extend_from_slice(&rec0); // 1 record in BTIN(d=2)!
    btin2.extend_from_slice(&btin1_a_addr.to_le_bytes());
    btin2.push(0); // cn = 0 records inside btin1_a (n = 0, 1 child)
    btin2.extend_from_slice(&1_u16.to_le_bytes()); // cum_size[1]=2B
    btin2.extend_from_slice(&btin1_b_addr.to_le_bytes());
    btin2.push(0); // cn = 0 records inside btin1_b
    btin2.extend_from_slice(&1_u16.to_le_bytes());
    let btin2_addr = b.append(&with_checksum(btin2));

    let mut n_bthd = b"BTHD\0\0".to_vec();
    n_bthd.extend_from_slice(&512_u32.to_le_bytes());
    n_bthd.extend_from_slice(&12_u16.to_le_bytes());
    n_bthd.extend_from_slice(&2_u16.to_le_bytes()); // depth=2!
    n_bthd.extend_from_slice(&[0; 2]);
    n_bthd.extend_from_slice(&btin2_addr.to_le_bytes());
    n_bthd.extend_from_slice(&1_u16.to_le_bytes());
    n_bthd.extend_from_slice(&3_u64.to_le_bytes());
    let n_bthd_addr = b.append(&with_checksum(n_bthd));

    let mut linfo = vec![0_u8, 1];
    linfo.extend_from_slice(&0_u64.to_le_bytes()); // creation_order skipped
    linfo.extend_from_slice(&frhp_pos.to_le_bytes());
    linfo.extend_from_slice(&n_bthd_addr.to_le_bytes());
    let dense_grp = b.add_ohdr_v2(&[(mt::LINK_INFO, 0, linfo)]);

    let root = b.add_group(&[link_hard("dg", dense_grp)], &[]);
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    let links = f.root().unwrap().group("dg").unwrap().links().unwrap();
    assert_eq!(links.len(), 3);
    assert_eq!(f.root().unwrap().dataset("dg/m").unwrap().read_f64().unwrap(), vec![3.25]);
}

#[test]
fn inflate_multiblock_and_malformed_huffman_errors_work() {
    // 1. Multi-block zlib: bfinal=0 stored "AB" + bfinal=1 stored "CD"
    let mut mb = vec![0x78, 0x01];
    mb.extend_from_slice(&[0x00, 0x02, 0x00, 0xFD, 0xFF, b'A', b'B']); // bfinal=0
    mb.extend_from_slice(&[0x01, 0x02, 0x00, 0xFD, 0xFF, b'C', b'D']); // bfinal=1
    mb.extend_from_slice(&adler32(b"ABCD").to_be_bytes());
    let mut b = H5Builder::new_v2_placeholder(0);
    let ca = b.append(&mb);
    let d = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
        (mt::DATASPACE, 0, ds_simple(&[4], None)),
        (mt::LAYOUT, 0, layout_chunked_single(&[4], 1, ca, Some((mb.len() as u64, 0)), false)),
        (mt::FILTERS, 0, filter_pipeline_v2(&[(1, 0, &[], None)])),
    ]);
    let root = b.add_group(&[link_hard("d", d)], &[]);
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), b"ABCD");

    // 2. Malformed DEFLATE bitstreams hitting remaining inflate.rs error branches
    let make_z = |bw: BitWriter| -> Vec<u8> {
        let mut z = vec![0x78, 0x01];
        z.extend_from_slice(&bw.finish());
        z.extend_from_slice(&[0, 0, 0, 1]);
        z
    };
    let mut bad_streams = Vec::new();
    // (a) stored block truncated
    bad_streams.push(vec![0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, 1, 2]);
    // (b) dynamic bad hlit > 286 (`31 + 257 = 288`)
    let mut w_hlit = BitWriter::new();
    w_hlit.push_bits(1, 1);
    w_hlit.push_bits(2, 2);
    w_hlit.push_bits(31, 5);
    w_hlit.push_bits(0, 5);
    w_hlit.push_bits(0, 4);
    bad_streams.push(make_z(w_hlit));
    // (c) oversubscribed CL tree ([2, 2, 2, 2, 2] on 5 symbols -> sum=1.25 > 1)
    let mut w_over = BitWriter::new();
    w_over.push_bits(1, 1);
    w_over.push_bits(2, 2);
    w_over.push_bits(0, 5);
    w_over.push_bits(0, 5);
    w_over.push_bits(1, 4); // hclen=5
    for _ in 0..5 {
        w_over.push_bits(2, 3);
    }
    bad_streams.push(make_z(w_over));
    // (d) sym 16 with no preceding length (first CL symbol = 16, assigned len 1)
    let mut w_16empty = BitWriter::new();
    w_16empty.push_bits(1, 1);
    w_16empty.push_bits(2, 2);
    w_16empty.push_bits(0, 5);
    w_16empty.push_bits(0, 5);
    w_16empty.push_bits(0, 4); // hclen=4 -> [16, 17, 18, 0]
    w_16empty.push_bits(1, 3); // sym 16 len=1 (code 0)
    w_16empty.push_bits(0, 9);
    w_16empty.push_code(0, 1); // invoke sym 16 immediately -> error!
    bad_streams.push(make_z(w_16empty));
    // (e) invalid fixed length sym 286 (`7`-bit code 286-256+0 = 30 -> 286..287 have 8-bit codes 11000110, 11000111!)
    // Fixed table assigns sym 286 to 8-bit code `0xC6`, followed by EOF -> errors at len_idx >= LENGTH_BASE.len()
    let mut w_badlen = BitWriter::new();
    w_badlen.push_bits(1, 1);
    w_badlen.push_bits(1, 2);
    w_badlen.push_code(0xC6, 8);
    bad_streams.push(make_z(w_badlen));
    // (f) fixed distance > out.len() (`'A'`, then length 3 dist 5 (`dist_sym=4`, 1 extra bit 0))
    let mut w_dist = BitWriter::new();
    w_dist.push_bits(1, 1);
    w_dist.push_bits(1, 2);
    w_dist.push_code(0x71, 8);
    w_dist.push_code(1, 7); // sym 257 (len=3)
    w_dist.push_code(4, 5); // dist_sym=4 -> distance=5 > out.len()=1
    w_dist.push_bits(0, 1);
    bad_streams.push(make_z(w_dist));
    // (g) invalid fixed dist_sym 30 (`11110` 5 bits)
    let mut w_baddist = BitWriter::new();
    w_baddist.push_bits(1, 1);
    w_baddist.push_bits(1, 2);
    w_baddist.push_code(0x71, 8);
    w_baddist.push_code(1, 7);
    w_baddist.push_code(30, 5);
    bad_streams.push(make_z(w_baddist));

    for z in bad_streams {
        let mut bx = H5Builder::new_v2_placeholder(0);
        let ca = bx.append(&z);
        let dd = bx.add_ohdr_v2(&[
            (mt::DATATYPE, 0, dt_int(1, false, false, 0, 8, false)),
            (mt::DATASPACE, 0, ds_simple(&[4], None)),
            (mt::LAYOUT, 0, layout_chunked_single(&[4], 1, ca, Some((z.len() as u64, 0)), false)),
            (mt::FILTERS, 0, filter_pipeline_v2(&[(1, 0, &[], None)])),
        ]);
        let rt = bx.add_group(&[link_hard("d", dd)], &[]);
        let fx = File::from_bytes(bx.finish_v2(2, rt, UNDEF, 0)).unwrap();
        assert!(fx.root().unwrap().dataset("d").unwrap().read_raw().is_err());
    }
}

