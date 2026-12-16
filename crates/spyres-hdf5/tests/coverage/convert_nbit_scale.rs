// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for `convert`, `types`, `nbit`, and `scaleoffset` in `spyres-hdf5`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use crate::builder::{
    add_single_attr_dataset, ds_null, ds_scalar, ds_simple, dt_f16_le, dt_f32_le, dt_f64_le,
    dt_float, dt_float_le, dt_int, dt_string, filter_pipeline_v2, layout_chunked_single,
    layout_compact, mt, H5Builder, UNDEF,
};
use spyres_hdf5::{ByteOrder, Datatype, File, Native, StrPad, Values};

fn build_attr_file(dt: &[u8], ds: &[u8], raw: &[u8]) -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let root = add_single_attr_dataset(&mut b, dt, ds, raw);
    let bytes = b.finish_v2(2, root, UNDEF, 0);
    File::from_bytes(bytes).expect("parse attr test image")
}

fn read_single_attr(dt: &[u8], ds: &[u8], raw: &[u8], to: Native) -> Result<Values, spyres_hdf5::Hdf5Error> {
    let f = build_attr_file(dt, ds, raw);
    let g = f.root()?;
    let a = g.attr("val")?;
    assert_eq!(a.shape(), a.space.dims());
    a.read(to)
}

fn build_single_chunk_filtered(
    dt: Vec<u8>,
    ds: Vec<u8>,
    cdims: &[u64],
    elem_size: u64,
    filters: &[(u16, u16, &[u32], Option<&str>)],
    chunk: &[u8],
) -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let caddr = b.append(chunk);
    let layout = layout_chunked_single(cdims, elem_size, caddr, Some((chunk.len() as u64, 0)), false);
    let fmsg = filter_pipeline_v2(filters);
    let dset = b.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt),
        (mt::DATASPACE, 0, ds),
        (mt::LAYOUT, 0, layout),
        (mt::FILTERS, 0, fmsg),
    ]);
    let link = crate::builder::link_hard("d", dset);
    let root = b.add_group(&[link], &[]);
    let bytes = b.finish_v2(2, root, UNDEF, 0);
    File::from_bytes(bytes).expect("parse filtered dataset image")
}

#[test]
fn convert_binary16_covers_finite_nan_inf_to_all_natives() {
    let vals_u16: [u16; 5] = [
        0x3C00, // 1.0
        0xC000, // -2.0
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // qNaN
    ];
    let raw: Vec<u8> = vals_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ds = ds_simple(&[5], None);
    let dt = dt_f16_le();

    let Values::F64(f64s) = read_single_attr(&dt, &ds, &raw, Native::F64).unwrap() else {
        panic!("expected F64");
    };
    assert_eq!(f64s[0], 1.0);
    assert_eq!(f64s[1], -2.0);
    assert!(f64s[2].is_infinite() && f64s[2].is_sign_positive());
    assert!(f64s[3].is_infinite() && f64s[3].is_sign_negative());
    assert!(f64s[4].is_nan());

    let Values::F32(f32s) = read_single_attr(&dt, &ds, &raw, Native::F32).unwrap() else {
        panic!("expected F32");
    };
    assert_eq!(f32s[0], 1.0_f32);
    assert!(f32s[4].is_nan());

    let Values::I32(i32s) = read_single_attr(&dt, &ds, &raw, Native::I32).unwrap() else {
        panic!("expected I32");
    };
    assert_eq!(i32s, vec![1, -2, i32::MIN, i32::MIN, i32::MIN]);

    let Values::I64(i64s) = read_single_attr(&dt, &ds, &raw, Native::I64).unwrap() else {
        panic!("expected I64");
    };
    assert_eq!(i64s, vec![1, -2, i64::MIN, i64::MIN, i64::MIN]);
}

#[test]
fn convert_big_endian_native_floats_and_non_ieee_floats_work() {
    let mut f64_be_raw = Vec::new();
    f64_be_raw.extend_from_slice(&(-3.5_f64).to_be_bytes());
    f64_be_raw.extend_from_slice(&f64::NAN.to_be_bytes());
    let dt_be64 = dt_float(8, 1, 63, 52, 11, 0, 52, 1023, 2);
    let ds2 = ds_simple(&[2], None);
    let Values::F64(out64) = read_single_attr(&dt_be64, &ds2, &f64_be_raw, Native::F64).unwrap() else {
        panic!();
    };
    assert_eq!(out64[0], -3.5);
    assert!(out64[1].is_nan());

    // BE f32 -> native f32 fast byte-swap and native f64 widening + ints.
    let f32_be_dt = dt_float(4, 1, 31, 23, 8, 0, 23, 127, 2);
    let mut f32_be_raw = Vec::new();
    f32_be_raw.extend_from_slice(&2.25_f32.to_be_bytes());
    f32_be_raw.extend_from_slice(&f32::NAN.to_be_bytes());
    let Values::F32(out32) = read_single_attr(&f32_be_dt, &ds2, &f32_be_raw, Native::F32).unwrap() else {
        panic!();
    };
    assert_eq!(out32[0], 2.25);
    assert!(out32[1].is_nan());
    let Values::F64(w64) = read_single_attr(&f32_be_dt, &ds2, &f32_be_raw, Native::F64).unwrap() else {
        panic!();
    };
    assert_eq!(w64[0], 2.25);

    // Non-IEEE 4-byte precision forces soft_f_i and soft_f_f error checks.
    let non_ieee4 = dt_float(4, 0, 31, 23, 8, 0, 22, 127, 2);
    let scalar = ds_scalar();
    let raw4 = 1.5_f32.to_le_bytes();
    let Values::I32(ni32) = read_single_attr(&non_ieee4, &scalar, &raw4, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(ni32, vec![1]);
    let Values::I64(ni64) = read_single_attr(&non_ieee4, &scalar, &raw4, Native::I64).unwrap() else {
        panic!();
    };
    assert_eq!(ni64, vec![1]);

    // Unsupported normalization (norm=1) rejected for both soft_f_f and soft_f_i.
    let bad_norm = dt_float(4, 1, 31, 23, 8, 0, 23, 127, 1);
    let r = 1.0_f32.to_be_bytes();
    assert!(read_single_attr(&bad_norm, &scalar, &r, Native::F64).is_err());
    assert!(read_single_attr(&bad_norm, &scalar, &r, Native::I64).is_err());
}

#[test]
fn convert_soft_float_covers_vax_subnormals_rounding_overflow_and_int_truncation() {
    // Soft float: BE binary16 (size=2, order=Be) -> F64 and F32 and I32 and I64
    let be16 = dt_float(2, 1, 15, 10, 5, 0, 10, 15, 2);
    let samples16: [u16; 7] = [
        0x8000, // -0.0
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // NaN
        0x0001, // smallest subnormal (bitno == 0)
        0x0200, // subnormal with bitno > 0
        0x3400, // 0.25 (|x| < 0.5)
    ];
    let raw16: Vec<u8> = samples16.iter().flat_map(|v| v.to_be_bytes()).collect();
    let ds7 = ds_simple(&[7], None);
    let Values::F64(f64_16) = read_single_attr(&be16, &ds7, &raw16, Native::F64).unwrap() else {
        panic!();
    };
    assert!(f64_16[0] == 0.0 && f64_16[0].is_sign_negative());
    assert!(f64_16[1].is_infinite() && f64_16[2].is_infinite() && f64_16[3].is_nan());
    assert!(f64_16[4] > 0.0 && f64_16[5] > f64_16[4]);
    let Values::I32(i32_16) = read_single_attr(&be16, &ds7, &raw16, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(i32_16[0], 0);
    assert_eq!(i32_16[1], i32::MAX);
    assert_eq!(i32_16[2], i32::MIN);
    assert_eq!(i32_16[3], 0);
    let Values::I64(i64_16) = read_single_attr(&be16, &ds7, &raw16, Native::I64).unwrap() else {
        panic!();
    };
    assert_eq!(i64_16[2], i64::MIN);

    // Custom 4-byte NORM_NONE float (`msize=23, esize=8, ebias=127`) tests NORM_NONE branches
    let norm_none = dt_float_le(4, 31, 23, 8, 0, 23, 127, 0);
    let nn_words: [u32; 4] = [
        0x7FC0_0000, // INF with NORM_NONE explicit MSB=1 and lower=0
        0x7FC0_0001, // NaN
        0xBF40_0000, // sign=1, exp=0x7E, explicit MSB=1 -> -0.5 (|x| in [0.5, 1))
        0xBE40_0000, // sign=1, exp=0x7C, explicit MSB=1 -> -0.125 (negative tiny < 0.5)
    ];
    let nn_raw: Vec<u8> = nn_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ds4 = ds_simple(&[4], None);
    let Values::F64(nn_f64) = read_single_attr(&norm_none, &ds4, &nn_raw, Native::F64).unwrap() else {
        panic!();
    };
    assert!(nn_f64[0].is_infinite() && nn_f64[1].is_nan());
    // Missing explicit mantissa bit with nonzero exponent fails under NORM_NONE.
    let scalar = ds_scalar();
    assert!(read_single_attr(&norm_none, &scalar, &0x3F80_0000_u32.to_le_bytes(), Native::F64).is_err());
    // soft_f_i on NORM_NONE INF & [-0.5..-1, <-0.5]
    let Values::I32(nn_i32) = read_single_attr(&norm_none, &ds4, &nn_raw, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(nn_i32[0], i32::MAX);
    assert_eq!(nn_i32[1], 0);

    // 8-byte float with wide exponent (size=8, esize=13, ebias=4095, msize=50) -> F32:
    // hits underflow (expo < -23), subnormal mrsh bands (>24, ==24, ==23, <23), overflow, bit_inc carry,
    // multi-byte Dir::Msb search on subnormal, and bit_inc carry overflowing expo_max!
    let custom64 = dt_float_le(8, 63, 50, 13, 0, 50, 4095, 2);
    let make64 = |sign: u64, exp: u64, man: u64| -> [u8; 8] {
        ((sign << 63) | ((exp & 0x1FFF) << 50) | (man & ((1_u64 << 50) - 1))).to_le_bytes()
    };
    let mut wide_raw = Vec::new();
    wide_raw.extend_from_slice(&make64(0, 4095 - 200, 0)); // deep underflow -> 0
    wide_raw.extend_from_slice(&make64(0, 4095 - 151, 1 << 49)); // mrsh == 25 (msize+1)? dst=f32 (ebias=127, msize=23)
    wide_raw.extend_from_slice(&make64(0, 4095 - 150, 1 << 49)); // mrsh == 24 (dst.msize+1)
    wide_raw.extend_from_slice(&make64(0, 4095 - 149, (1 << 50) - 1)); // mrsh == 23 with rounding carry
    wide_raw.extend_from_slice(&make64(0, 4095 - 135, 1 << 20)); // 0 < mrsh < 23
    wide_raw.extend_from_slice(&make64(0, 4095 - 127, (1 << 50) - 1)); // denormal boundary rounding
    wide_raw.extend_from_slice(&make64(0, 4095 + 100, (1 << 50) - 1)); // carry -> implied = 2
    wide_raw.extend_from_slice(&make64(0, 4095 + 300, 0)); // direct overflow -> INF
    wide_raw.extend_from_slice(&make64(1, 4095 + 40, 0)); // saturating negative in soft_f_i
    wide_raw.extend_from_slice(&make64(0, 0, 1)); // subnormal lowest bit across 7 bytes (Dir::Msb)
    wide_raw.extend_from_slice(&make64(1, 4095 - 5, 0)); // negative < 0.5 -> MIN in soft_f_i
    wide_raw.extend_from_slice(&make64(0, 4095 + 3, 1 << 48)); // finite +truncation

    let ds12 = ds_simple(&[12], None);
    let Values::F32(wide_f32) = read_single_attr(&custom64, &ds12, &wide_raw, Native::F32).unwrap() else {
        panic!();
    };
    assert_eq!(wide_f32[0], 0.0);
    assert!(wide_f32[6].is_finite() && wide_f32[7].is_infinite());

    let Values::I32(wide_i32) = read_single_attr(&custom64, &ds12, &wide_raw, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(wide_i32[8], i32::MIN);
    assert_eq!(wide_i32[10], i32::MIN);
    assert!(wide_i32[11] > 0);

    // VAX byte order float -> F64 and I32.
    let vax32 = dt_float(4, 0x41, 31, 23, 8, 0, 23, 127, 2);
    let mut vax_raw = 3.5_f32.to_le_bytes();
    vax_raw.swap(0, 2);
    vax_raw.swap(1, 3);
    let Values::F64(vf64) = read_single_attr(&vax32, &scalar, &vax_raw, Native::F64).unwrap() else {
        panic!();
    };
    assert_eq!(vf64, vec![3.5]);
    let Values::I32(vi32) = read_single_attr(&vax32, &scalar, &vax_raw, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(vi32, vec![3]);
}

#[test]
fn convert_wide_integers_be_offset_and_error_paths() {
    // 160-byte unsigned & signed integer (>1000 bits triggers multi-step scale in to_float(F64/F32))
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    let big_zero = vec![0_u8; 160];
    let mut big_max = vec![0xff_u8; 160];
    big_max[0] = 0xAB;
    let mut raw = Vec::new();
    raw.extend_from_slice(&big_zero);
    raw.extend_from_slice(&big_max);
    let ds2 = ds_simple(&[2], None);
    let Values::F64(f64s) = read_single_attr(&dt_u1280, &ds2, &raw, Native::F64).unwrap() else {
        panic!();
    };
    assert_eq!(f64s[0], 0.0);
    assert!(f64s[1].is_infinite());
    let Values::F32(f32s) = read_single_attr(&dt_u1280, &ds2, &raw, Native::F32).unwrap() else {
        panic!();
    };
    assert!(f32s[1].is_infinite());
    let Values::I64(i64s) = read_single_attr(&dt_u1280, &ds2, &raw, Native::I64).unwrap() else {
        panic!();
    };
    assert_eq!(i64s, vec![0, i64::MAX]);

    // Big-endian signed 20-byte negative number -> I32 clamp & F64 negative
    let dt_be_s160 = dt_int(20, true, true, 0, 160, false);
    let scalar = ds_scalar();
    let neg_be = vec![0x80; 20];
    let Values::I32(neg32) = read_single_attr(&dt_be_s160, &scalar, &neg_be, Native::I32).unwrap() else {
        panic!();
    };
    assert_eq!(neg32, vec![i32::MIN]);
    let Values::F64(negf64) = read_single_attr(&dt_be_s160, &scalar, &neg_be, Native::F64).unwrap() else {
        panic!();
    };
    assert!(negf64[0] < 0.0);

    // Sub-byte signed bitfield with offset=3, precision=5 -> 2's complement neg (-3)
    let dt_sub = dt_int(2, false, true, 3, 5, true);
    let raw_sub = (0b11101_u16 << 3).to_le_bytes(); // 0b11101 (5-bit -3)
    let Values::I64(sub64) = read_single_attr(&dt_sub, &scalar, &raw_sub, Native::I64).unwrap() else {
        panic!();
    };
    assert_eq!(sub64, vec![-3]);

    // Errors: bad precision/offset and unsupported conversion path from String
    let bad_p = dt_int(4, false, false, 16, 20, false);
    assert!(read_single_attr(&bad_p, &scalar, &[0; 4], Native::I32).is_err());
    assert!(read_single_attr(&dt_string(4, 0, 0), &scalar, b"abcd", Native::F64).is_err());
}

#[test]
fn types_decode_covers_all_classes_versions_and_errors() {
    // Time(2), Opaque(5), Compound v1 & v2 & v3, Reference(7), Enum v1 & v3, VlenSeq(9.0), Array v2 & v3.
    let mut b = H5Builder::new_v2_placeholder(0);
    let mut attrs = Vec::new();

    // Time (class 2)
    let mut dt_time = vec![(1 << 4) | 2, 0, 0, 0, 8, 0, 0, 0, 64, 0];
    attrs.push(crate::builder::attr_msg("t", &dt_time, &ds_null(), &[]));

    // Opaque (class 5)
    let mut dt_opaque = vec![(1 << 4) | 5, 4, 0, 0, 4, 0, 0, 0];
    dt_opaque.extend_from_slice(b"tag\0");
    attrs.push(crate::builder::attr_msg("o", &dt_opaque, &ds_null(), &[]));

    // Reference (class 7)
    let dt_ref = vec![(1 << 4) | 7, 0, 0, 0, 8, 0, 0, 0];
    attrs.push(crate::builder::attr_msg("r", &dt_ref, &ds_null(), &[]));

    // Enum v1 (class 8): f0=2 names, padded to 8
    let mut dt_enum_v1 = vec![(1 << 4) | 8, 2, 0, 0, 1, 0, 0, 0];
    dt_enum_v1.extend_from_slice(&dt_int(1, false, false, 0, 8, false));
    dt_enum_v1.extend_from_slice(b"A\0\0\0\0\0\0\0B\0\0\0\0\0\0\0");
    dt_enum_v1.extend_from_slice(&[0, 1]);
    attrs.push(crate::builder::attr_msg("ev1", &dt_enum_v1, &ds_null(), &[]));

    // Enum v3 (class 8, compact unpadded names)
    let mut dt_enum_v3 = vec![(3 << 4) | 8, 1, 0, 0, 1, 0, 0, 0];
    dt_enum_v3.extend_from_slice(&dt_int(1, false, false, 0, 8, false));
    dt_enum_v3.extend_from_slice(b"OK\0");
    dt_enum_v3.push(7);
    attrs.push(crate::builder::attr_msg("ev3", &dt_enum_v3, &ds_null(), &[]));

    // Array v2 (with 3-byte pad and 4-byte perm) & Array v3
    let mut dt_arr2 = vec![(2 << 4) | 0x0A, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0];
    dt_arr2.extend_from_slice(&2_u32.to_le_bytes()); // dim=2
    dt_arr2.extend_from_slice(&0_u32.to_le_bytes()); // perm=0
    dt_arr2.extend_from_slice(&dt_f32_le());
    attrs.push(crate::builder::attr_msg("av2", &dt_arr2, &ds_null(), &[]));

    let mut dt_arr3 = vec![(3 << 4) | 0x0A, 0, 0, 0, 8, 0, 0, 0, 1];
    dt_arr3.extend_from_slice(&2_u32.to_le_bytes());
    dt_arr3.extend_from_slice(&dt_f32_le());
    attrs.push(crate::builder::attr_msg("av3", &dt_arr3, &ds_null(), &[]));

    // VlenSeq (class 9, kind=0, SpacePad=2, cset=0)
    let mut dt_vseq = vec![(1 << 4) | 9, 0x20, 0, 0, 16, 0, 0, 0];
    dt_vseq.extend_from_slice(&dt_f32_le());
    attrs.push(crate::builder::attr_msg("vs", &dt_vseq, &ds_null(), &[]));

    // Compound v1 (with member array dims=1) and v3
    let mut dt_cmp1 = vec![(1 << 4) | 6, 1, 0, 0, 8, 0, 0, 0];
    dt_cmp1.extend_from_slice(b"x\0\0\0\0\0\0\0"); // 8-byte padded name
    dt_cmp1.extend_from_slice(&0_u32.to_le_bytes()); // offset
    dt_cmp1.push(1); // nd=1
    dt_cmp1.extend_from_slice(&[0; 11]); // skip(3+4+4)
    dt_cmp1.extend_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    dt_cmp1.extend_from_slice(&dt_f32_le());
    attrs.push(crate::builder::attr_msg("cv1", &dt_cmp1, &ds_null(), &[]));

    let mut dt_cmp3 = vec![(3 << 4) | 6, 1, 0, 0, 8, 0, 0, 0];
    dt_cmp3.extend_from_slice(b"x\0");
    dt_cmp3.push(0); // 1-byte offset because size=8 <= 255
    dt_cmp3.extend_from_slice(&dt_f64_le());
    attrs.push(crate::builder::attr_msg("cv3", &dt_cmp3, &ds_null(), &[]));

    // Simple v1 dataspace with max_dims
    let mut ds_v1 = vec![1, 1, 1, 0, 0, 0, 0, 0];
    ds_v1.extend_from_slice(&2_u64.to_le_bytes());
    ds_v1.extend_from_slice(&UNDEF.to_le_bytes());
    attrs.push(crate::builder::attr_msg("spv1", &dt_f32_le(), &ds_v1, &[0; 8]));

    let root = b.add_group(&[], &attrs);
    let f = File::from_bytes(b.finish_v2(2, root, UNDEF, 0)).unwrap();
    let g = f.root().unwrap();
    let list = g.attributes().unwrap();
    assert_eq!(list.len(), 11);
    assert_eq!(list[0].dtype.size(), 8); // Time
    assert_eq!(list[1].dtype.size(), 4); // Opaque
    assert_eq!(list[2].dtype.size(), 8); // Reference
    assert_eq!(list[3].dtype.size(), 1); // Enum
    assert_eq!(list[5].dtype.size(), 8); // Array
    assert_eq!(list[7].dtype.size(), 16); // VlenSeq
    assert_eq!(list[10].space.n_elements(), 2);
    assert!(matches!(list[0].space, spyres_hdf5::Dataspace::Null));
    assert!(matches!(list[4].dtype, Datatype::Enum { .. }));
    assert!(matches!(list[8].dtype, Datatype::Compound { .. }));
    assert_eq!(list[3].space.dims(), Vec::<u64>::new());
    let _ = (&mut dt_time, ByteOrder::Vax, StrPad::NullPad);

    // Invalid datatype & dataspace versions / classes / paddings
    assert!(File::from_bytes({
        let mut x = H5Builder::new_v2_placeholder(0);
        let r = add_single_attr_dataset(&mut x, &[(1 << 4) | 3, 9, 0, 0, 4, 0, 0, 0], &ds_scalar(), &[0; 4]);
        x.finish_v2(2, r, UNDEF, 0)
    }).unwrap().root().unwrap().attributes().is_err());

    assert!(File::from_bytes({
        let mut x = H5Builder::new_v2_placeholder(0);
        let r = add_single_attr_dataset(&mut x, &[(1 << 4) | 0x0B, 0, 0, 0, 4, 0, 0, 0], &ds_scalar(), &[0; 4]);
        x.finish_v2(2, r, UNDEF, 0)
    }).unwrap().root().unwrap().attributes().is_err());

    let mut bad_cmp4 = vec![(4 << 4) | 6, 1, 0, 0, 4, 0, 0, 0];
    bad_cmp4.extend_from_slice(b"a\0");
    assert!(build_attr_file(&bad_cmp4, &ds_scalar(), &[0; 4]).root().unwrap().attributes().is_err());

    let mut bad_vlen = vec![(1 << 4) | 9, 3, 0, 0, 16, 0, 0, 0];
    bad_vlen.extend_from_slice(&dt_f32_le());
    assert!(build_attr_file(&bad_vlen, &ds_null(), &[]).root().unwrap().attributes().is_err());

    assert!(build_attr_file(&dt_f32_le(), &[3, 0, 0, 0], &[]).root().unwrap().attributes().is_err());
    assert!(build_attr_file(&dt_f32_le(), &[2, 0, 0, 9], &[]).root().unwrap().attributes().is_err());
}

#[test]
fn nbit_decompress_covers_atomic_array_compound_noop_and_errors() {
    // 1. Atomic LE & BE across single-byte & multi-byte packing
    // 2 elements of 2-byte LE precision=12 offset=2 -> bytes packed MSB-first into stream:
    // elem0 = (0xABC << 2) -> begin_i=1 (k=1: bits 8..13 -> top 6 bits; k=0: bits 2..7 -> low 6 bits)
    let pack_bits = |bits_msb: &[u8]| -> Vec<u8> {
        let mut out = vec![0_u8; bits_msb.len().div_ceil(8)];
        for (i, &bit) in bits_msb.iter().enumerate() {
            if bit != 0 {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    };
    let push_bits = |dst: &mut Vec<u8>, val: u32, width: usize| {
        for i in (0..width).rev() {
            dst.push(((val >> i) & 1) as u8);
        }
    };

    // Atomic LE: size=2, prec=10, off=3 (crosses 2 bytes), followed by single-byte Atomic LE prec=5 off=2
    let mut b1 = Vec::new();
    push_bits(&mut b1, 0x2A5, 10);
    push_bits(&mut b1, 0x15B, 10);
    let cd_le = [8, 0, 2, 1, 2, 0, 10, 3];
    let f = build_single_chunk_filtered(dt_int(2, false, false, 3, 10, false), ds_simple(&[2], None), &[2], 2, &[(5, 0, &cd_le, None)], &pack_bits(&b1));
    assert_eq!(f.root().unwrap().dataset("d").unwrap().read_i32().unwrap(), vec![0x2A5, 0x15B]);

    // Single-byte begin_i == end_i (size=1, prec=5, off=2)
    let mut bs = Vec::new();
    push_bits(&mut bs, 0b10110, 5);
    let cd_single = [8, 0, 1, 1, 1, 0, 5, 2];
    let fs = build_single_chunk_filtered(dt_int(1, false, false, 2, 5, false), ds_simple(&[1], None), &[1], 1, &[(5, 0, &cd_single, None)], &pack_bits(&bs));
    assert_eq!(fs.root().unwrap().dataset("d").unwrap().read_i32().unwrap(), vec![0b10110]);

    // Atomic BE: (prec+off)%8==0 (size=2, prec=8, off=8 -> byte 0 only) & multi-byte BE (size=3, prec=12, off=4)
    let mut b_be = Vec::new();
    push_bits(&mut b_be, 0x5A, 8);
    let cd_be0 = [8, 0, 1, 1, 2, 1, 8, 8];
    let fbe0 = build_single_chunk_filtered(dt_int(2, true, false, 8, 8, false), ds_simple(&[1], None), &[1], 2, &[(5, 0, &cd_be0, None)], &pack_bits(&b_be));
    assert_eq!(fbe0.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0x5A, 0x00]);

    let mut b_be2 = Vec::new();
    push_bits(&mut b_be2, 0xABC, 12);
    let cd_be2 = [8, 0, 1, 1, 3, 1, 12, 4];
    let fbe2 = build_single_chunk_filtered(dt_int(3, true, false, 4, 12, false), ds_simple(&[1], None), &[1], 3, &[(5, 0, &cd_be2, None)], &pack_bits(&b_be2));
    assert_eq!(fbe2.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0x00, 0xAB, 0xC0]);

    // need_noop fast path (`cd[1] != 0`)
    let cd_noop_flag = [5, 1, 1, 4, 2];
    let fnp = build_single_chunk_filtered(dt_int(2, false, false, 0, 16, false), ds_simple(&[1], None), &[1], 2, &[(5, 0, &cd_noop_flag, None)], &[0x34, 0x12]);
    assert_eq!(fnp.root().unwrap().dataset("d").unwrap().read_i32().unwrap(), vec![0x1234]);

    // Top-level NOOPTYPE (`4`) is rejected (`bad nbit datatype class`)
    let cd_noop = [5, 0, 1, 4, 2];
    let fnt = build_single_chunk_filtered(dt_int(2, false, false, 0, 16, false), ds_simple(&[1], None), &[1], 2, &[(5, 0, &cd_noop, None)], &[0x78, 0x56]);
    assert!(fnt.root().unwrap().dataset("d").unwrap().read_raw().is_err());

    // Top-level ARRAY over ATOMIC, nested ARRAY, COMPOUND, and NOOPTYPE
    // Array of 2 x (u16 prec=9 off=0 -> total=4)
    let mut ba = Vec::new();
    push_bits(&mut ba, 0x123, 9);
    push_bits(&mut ba, 0x07F, 9);
    let cd_arr_atomic = [10, 0, 1, 2, 4, 1, 2, 0, 9, 0];
    let faa = build_single_chunk_filtered(dt_f32_le(), ds_simple(&[1], None), &[1], 4, &[(5, 0, &cd_arr_atomic, None)], &pack_bits(&ba));
    assert_eq!(faa.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0x23, 0x01, 0x7F, 0x00]);

    // Array of 1 x Nested Array(1 x Atomic(1B, prec=5, off=0))
    let mut bn = Vec::new();
    push_bits(&mut bn, 0b10101, 5);
    let cd_arr_nested = [12, 0, 1, 2, 1, 2, 1, 1, 1, 0, 5, 0];
    let fnest = build_single_chunk_filtered(dt_int(1, false, false, 0, 8, false), ds_simple(&[1], None), &[1], 1, &[(5, 0, &cd_arr_nested, None)], &pack_bits(&bn));
    assert_eq!(fnest.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0b10101]);

    // Array of 1 x NOOPTYPE(size=2)
    let cd_arr_noop = [7, 0, 1, 2, 2, 4, 2];
    let fan = build_single_chunk_filtered(dt_int(2, false, false, 0, 16, false), ds_simple(&[1], None), &[1], 2, &[(5, 0, &cd_arr_noop, None)], &[0xAA, 0xBB]);
    assert_eq!(fan.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0xAA, 0xBB]);

    // Compound(size=6, nmembers=4: Atomic(1B p=5 off=0 @0), Array(2B=2x1B atomic p=4 off=0 @1), NestedCompound(1B atomic p=3 @3), Noop(2B @4))
    let mut bc = Vec::new();
    push_bits(&mut bc, 0x15, 5); // m0 atomic (5b -> buf_len becomes 3)
    push_bits(&mut bc, 0x09, 4); // m1 arr[0]
    push_bits(&mut bc, 0x06, 4); // m1 arr[1]
    push_bits(&mut bc, 0x05, 3); // m2 nested compound atomic
    push_bits(&mut bc, 0xAA, 8); // m3 noop byte0 (splits across byte boundary!)
    push_bits(&mut bc, 0xBB, 8); // m3 noop byte1 (finishes!)
    let cd_cmp = [
        33, 0, 1, 3, 6, 4, // header len=33, nmemb=4
        0, 1, 1, 0, 5, 0, // m0: off=0 ATOMIC(1, LE, 5, 0)
        1, 2, 2, 1, 1, 0, 4, 0, // m1: off=1 ARRAY(total=2, ATOMIC(1, LE, 4, 0))
        3, 3, 1, 1, 0, 1, 1, 0, 3, 0, // m2: off=3 COMPOUND(size=1, n=1, off=0, ATOMIC(1, LE, 3, 0))
        4, 4, 2, // m3: off=4 NOOPTYPE(size=2)
    ];
    let fcmp = build_single_chunk_filtered(dt_int(6, false, false, 0, 48, false), ds_simple(&[1], None), &[1], 6, &[(5, 0, &cd_cmp, None)], &pack_bits(&bc));
    assert_eq!(fcmp.root().unwrap().dataset("d").unwrap().read_raw().unwrap(), vec![0x15, 0x09, 0x06, 0x05, 0xAA, 0xBB]);

    // Error cases for nbit
    let bad_cds: &[(&[u32], &[u8])] = &[
        (&[], &[]),
        (&[9, 0, 1, 1, 1, 0, 4, 0], &[0]), // wrong length
        (&[5, 0, 1, 99, 1], &[0]), // bad top class
        (&[8, 0, 1, 1, 1, 0, 9, 0], &[0]), // precision > size*8
        (&[8, 0, 1, 1, 1, 0, 4, 6], &[0]), // prec+off > size*8
        (&[8, 0, 1, 1, 2, 0, 12, 0], &[0]), // stream truncated
        (&[7, 0, 1, 2, 2, 2, 0], &[0]), // array base_size == 0
        (&[7, 0, 1, 2, 2, 99, 2], &[0]), // array bad base class
        (&[9, 0, 1, 3, 2, 1, 1, 4, 2], &[0]), // compound member_offset + size > size
        (&[9, 0, 1, 3, 2, 1, 0, 99, 1], &[0]), // compound bad member class
        (&[5, 0, 1, 3, 2], &[0]), // truncated params
    ];
    for &(cd, buf) in bad_cds {
        let fe = build_single_chunk_filtered(dt_int(4, false, false, 0, 32, false), ds_simple(&[1], None), &[1], 4, &[(5, 0, cd, None)], buf);
        assert!(fe.root().unwrap().dataset("d").unwrap().read_raw().is_err(), "expected err for cd={cd:?}");
    }
}

#[test]
fn scaleoffset_decompress_covers_float_int_fill_endian_and_errors() {
    let make_chunk = |minbits: u32, minval_bytes: &[u8], payload: &[u8]| -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(&minbits.to_le_bytes());
        c.push(minval_bytes.len() as u8);
        c.extend_from_slice(minval_bytes);
        c.resize(21, 0);
        c.extend_from_slice(payload);
        c
    };

    // 1. Float32 d_val=1 (`powf_10(1)=10.0`), minbits=4 (packed nibbles 0x2F = 2, 15=FILL_DEFINED), fill=-9.5_f32
    let fill32 = (-9.5_f32).to_bits();
    let cd_f32: [u32; 20] = [0, 1, 2, 1, 4, 0, 0, 1, fill32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let chk32 = make_chunk(4, &1.0_f32.to_le_bytes(), &[0x2F]);
    let f32_ds = build_single_chunk_filtered(dt_f32_le(), ds_simple(&[2], None), &[2], 4, &[(6, 0, &cd_f32, None)], &chk32);
    let got32 = f32_ds.root().unwrap().dataset("d").unwrap().read_f64().unwrap();
    assert!((got32[0] - 1.2).abs() < 1e-6);
    assert_eq!(got32[1], -9.5);

    // Extreme powf_10 exponents (-46 -> div 0 = +Inf; 39 -> div Inf = 0.0 -> min)
    for exp_i32 in [-46_i32, 39_i32] {
        let cd_ext: [u32; 20] = [0, exp_i32.cast_unsigned(), 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let chk = make_chunk(4, &1.0_f32.to_le_bytes(), &[0x30]);
        let fe = build_single_chunk_filtered(dt_f32_le(), ds_simple(&[1], None), &[1], 4, &[(6, 0, &cd_ext, None)], &chk);
        let v = fe.root().unwrap().dataset("d").unwrap().read_f64().unwrap()[0];
        assert!(v.is_infinite() || (v - 1.0).abs() < 1e-6);
    }

    // 2. Float64 d_val=0, FILL_DEFINED, minbits=2
    let fill64_bits = 42.5_f64.to_bits();
    let cd_f64: [u32; 20] = [0, 0, 2, 1, 8, 0, 0, 1, fill64_bits as u32, (fill64_bits >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let chk64 = make_chunk(2, &10.0_f64.to_le_bytes(), &[0b0111_0000]);
    let f64_ds = build_single_chunk_filtered(dt_f64_le(), ds_simple(&[2], None), &[2], 8, &[(6, 0, &cd_f64, None)], &chk64);
    assert_eq!(f64_ds.root().unwrap().dataset("d").unwrap().read_f64().unwrap(), vec![11.0, 42.5]);

    // 3. Integer all sizes [1, 2, 4, 8] + ORDER_BE + negative scale_factor + scale_factor==full passthrough
    for &(sz, be) in &[(1, 0_u32), (2, 1), (4, 0), (8, 0)] {
        let cd_i: [u32; 20] = [2, (-3_i32).cast_unsigned(), 2, 0, sz, 0, be, 1, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let chki = make_chunk(4, &10_u64.to_le_bytes()[..sz as usize], &[0x2F]);
        let fi = build_single_chunk_filtered(dt_int(sz as usize, be != 0, false, 0, (sz * 8) as u16, false), ds_simple(&[2], None), &[2], u64::from(sz), &[(6, 0, &cd_i, None)], &chki);
        assert_eq!(fi.root().unwrap().dataset("d").unwrap().read_i32().unwrap(), vec![12, 99]);
    }
    let cd_full: [u32; 20] = [2, 16, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let ffull = build_single_chunk_filtered(dt_int(2, false, false, 0, 16, false), ds_simple(&[1], None), &[1], 2, &[(6, 0, &cd_full, None)], &[0x34, 0x12]);
    assert_eq!(ffull.root().unwrap().dataset("d").unwrap().read_i32().unwrap(), vec![0x1234]);

    // 4. Error paths
    let bad_cases: Vec<(&[u32], Vec<u8>)> = vec![
        (&[0, 1, 2], vec![0; 24]), // cd.len != 20
        (&[9, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], vec![0; 24]), // bad float scale type
        (&[0, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], vec![0; 24]), // bad int scale type
        (&[1, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], vec![0; 24]), // E-scale unsupported
        (&[2, 33, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], vec![0; 24]), // scale_factor > full
        (&[2, 4, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], vec![0; 10]), // chunk < 21
        (&[2, 4, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], make_chunk(32, &[0], &[0])), // minbits >= size*8
        (&[2, 4, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], make_chunk(4, &[0], &[0])), // invalid int size=3
        (&[0, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], make_chunk(4, &[0], &[0])), // invalid float size=2
        (&[0, 1, 2, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], make_chunk(12, &[0], &[0])), // truncated bitstream
    ];
    for (cd, buf) in bad_cases {
        let fe = build_single_chunk_filtered(dt_int(4, false, false, 0, 32, false), ds_simple(&[1], None), &[1], 4, &[(6, 0, cd, None)], &buf);
        assert!(fe.root().unwrap().dataset("d").unwrap().read_raw().is_err(), "expected scaleoffset err");
    }

    // Extra convert.rs paths: negative soft_f_i truncation (-3.25 -> -3), Dataset::read_f32/read_i64,
    // Dataset attribute/space/dtype/non-numeric error, custom zero-exp float overflow & subnormal edges.
    let f_extra_f32 = {
        let mut bx = H5Builder::new_v2_placeholder(0);
        let d = bx.add_ohdr_v2(&[
            (mt::DATATYPE, 0, dt_float(8, 1, 63, 52, 11, 0, 52, 1023, 2)), // BE f64 -> read_f32 & read_i64
            (mt::DATASPACE, 0, ds_simple(&[2], None)),
            (mt::LAYOUT, 0, layout_compact(&[(-3.25_f64).to_be_bytes(), 7.75_f64.to_be_bytes()].concat())),
            (mt::ATTRIBUTE, 0, crate::builder::attr_msg("k", &dt_f32_le(), &ds_scalar(), &2.5_f32.to_le_bytes())),
        ]);
        let r = bx.add_group(&[crate::builder::link_hard("d", d)], &[]);
        File::from_bytes(bx.finish_v2(2, r, UNDEF, 0)).unwrap()
    };
    let ds_ex = f_extra_f32.root().unwrap().dataset("d").unwrap();
    assert_eq!(ds_ex.read_f32().unwrap(), vec![-3.25_f32, 7.75_f32]);
    assert_eq!(ds_ex.read_i64().unwrap(), vec![-3, 7]);
    assert_eq!(ds_ex.attributes().unwrap().len(), 1);
    assert_eq!(ds_ex.space().dims(), vec![2]);
}
