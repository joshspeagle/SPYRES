// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for `convert`, `types`, `nbit`, and `scaleoffset` in `spyres-hdf5`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use crate::builder::{
    add_single_attr_dataset, attr_msg, ds_null, ds_scalar, ds_simple, dt_f16_le, dt_f32_le,
    dt_f64_le, dt_float, dt_float_le, dt_int, dt_string, filter_pipeline_v2,
    layout_chunked_single, layout_compact, link_hard, mt, H5Builder, UNDEF,
};
use spyres_hdf5::{ByteOrder, Dataset, Dataspace, Datatype, File, Hdf5Error, Native, Values};

fn build_attr_file(dt: &[u8], ds: &[u8], raw: &[u8]) -> File {
    let mut b = H5Builder::new_v2_placeholder(0);
    let root = add_single_attr_dataset(&mut b, dt, ds, raw);
    let bytes = b.finish_v2(2, root, UNDEF, 0);
    File::from_bytes(bytes).expect("parse attr test image")
}

fn read_single_attr(dt: &[u8], ds: &[u8], raw: &[u8], to: Native) -> Result<Values, Hdf5Error> {
    let f = build_attr_file(dt, ds, raw);
    let g = f.root()?;
    let a = g.attr("val")?;
    assert_eq!(a.shape(), a.space.dims());
    a.read(to)
}

fn read_attr_f64(dt: &[u8], ds: &[u8], raw: &[u8]) -> Result<Vec<f64>, Hdf5Error> {
    let Values::F64(v) = read_single_attr(dt, ds, raw, Native::F64)? else {
        panic!("expected Values::F64");
    };
    Ok(v)
}

fn read_attr_f32(dt: &[u8], ds: &[u8], raw: &[u8]) -> Result<Vec<f32>, Hdf5Error> {
    let Values::F32(v) = read_single_attr(dt, ds, raw, Native::F32)? else {
        panic!("expected Values::F32");
    };
    Ok(v)
}

fn read_attr_i32(dt: &[u8], ds: &[u8], raw: &[u8]) -> Result<Vec<i32>, Hdf5Error> {
    let Values::I32(v) = read_single_attr(dt, ds, raw, Native::I32)? else {
        panic!("expected Values::I32");
    };
    Ok(v)
}

fn read_attr_i64(dt: &[u8], ds: &[u8], raw: &[u8]) -> Result<Vec<i64>, Hdf5Error> {
    let Values::I64(v) = read_single_attr(dt, ds, raw, Native::I64)? else {
        panic!("expected Values::I64");
    };
    Ok(v)
}

fn decode_attr_dtype(dt: &[u8]) -> Result<Datatype, Hdf5Error> {
    let f = build_attr_file(dt, &ds_null(), &[]);
    let attrs = f.root()?.attributes()?;
    Ok(attrs.into_iter().next().expect("single attr").dtype)
}

fn decode_attr_space(ds: &[u8], raw: &[u8]) -> Result<Dataspace, Hdf5Error> {
    let f = build_attr_file(&dt_f32_le(), ds, raw);
    let attrs = f.root()?.attributes()?;
    Ok(attrs.into_iter().next().expect("single attr").space)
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
    let root = b.add_group(&[link_hard("d", dset)], &[]);
    let bytes = b.finish_v2(2, root, UNDEF, 0);
    File::from_bytes(bytes).expect("parse filtered dataset image")
}

fn open_single_dataset(file: &File) -> Dataset {
    file.root().unwrap().dataset("d").unwrap()
}

fn build_be_f64_dataset_with_attr() -> File {
    let mut bx = H5Builder::new_v2_placeholder(0);
    let raw = [(-3.25_f64).to_be_bytes(), 7.75_f64.to_be_bytes()].concat();
    let d = bx.add_ohdr_v2(&[
        (mt::DATATYPE, 0, dt_be_f64()),
        (mt::DATASPACE, 0, ds_simple(&[2], None)),
        (mt::LAYOUT, 0, layout_compact(&raw)),
        (
            mt::ATTRIBUTE,
            0,
            attr_msg("k", &dt_f32_le(), &ds_scalar(), &2.5_f32.to_le_bytes()),
        ),
    ]);
    let r = bx.add_group(&[link_hard("d", d)], &[]);
    File::from_bytes(bx.finish_v2(2, r, UNDEF, 0)).unwrap()
}

fn f16_le_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_be_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn dt_be_f64() -> Vec<u8> {
    dt_float(8, 1, 63, 52, 11, 0, 52, 1023, 2)
}

fn dt_be_f32() -> Vec<u8> {
    dt_float(4, 1, 31, 23, 8, 0, 23, 127, 2)
}

fn dt_be_f16() -> Vec<u8> {
    dt_float(2, 1, 15, 10, 5, 0, 10, 15, 2)
}

fn dt_norm_none_f32() -> Vec<u8> {
    dt_float_le(4, 31, 23, 8, 0, 23, 127, 0)
}

fn dt_custom_wide64() -> Vec<u8> {
    dt_float_le(8, 63, 50, 13, 0, 50, 4095, 2)
}

fn make_wide64_word(sign: u64, exp: u64, man: u64) -> [u8; 8] {
    ((sign << 63) | ((exp & 0x1FFF) << 50) | (man & ((1_u64 << 50) - 1))).to_le_bytes()
}

fn pack_bits_msb(bits_msb: &[u8]) -> Vec<u8> {
    let mut out = vec![0_u8; bits_msb.len().div_ceil(8)];
    for (i, &bit) in bits_msb.iter().enumerate() {
        if bit != 0 {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

fn push_bits_msb(dst: &mut Vec<u8>, val: u32, width: usize) {
    for i in (0..width).rev() {
        dst.push(((val >> i) & 1) as u8);
    }
}

fn read_nbit_raw(
    dt: Vec<u8>,
    nelmts: u64,
    elem_size: u64,
    cd: &[u32],
    chunk: &[u8],
) -> Result<Vec<u8>, Hdf5Error> {
    let f = build_single_chunk_filtered(
        dt,
        ds_simple(&[nelmts], None),
        &[nelmts],
        elem_size,
        &[(5, 0, cd, None)],
        chunk,
    );
    open_single_dataset(&f).read_raw()
}

fn read_nbit_i32(
    dt: Vec<u8>,
    nelmts: u64,
    elem_size: u64,
    cd: &[u32],
    chunk: &[u8],
) -> Result<Vec<i32>, Hdf5Error> {
    let f = build_single_chunk_filtered(
        dt,
        ds_simple(&[nelmts], None),
        &[nelmts],
        elem_size,
        &[(5, 0, cd, None)],
        chunk,
    );
    open_single_dataset(&f).read_i32()
}

fn make_scaleoffset_chunk(minbits: u32, minval_bytes: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut c = Vec::new();
    c.extend_from_slice(&minbits.to_le_bytes());
    c.push(minval_bytes.len() as u8);
    c.extend_from_slice(minval_bytes);
    c.resize(21, 0);
    c.extend_from_slice(payload);
    c
}

fn scaleoffset_cd_f32(d_val: i32, nelmts: u32, fill: Option<f32>) -> [u32; 20] {
    let (favail, fbits) = match fill {
        Some(v) => (1, v.to_bits()),
        None => (0, 0),
    };
    [
        0,
        d_val.cast_unsigned(),
        nelmts,
        1,
        4,
        0,
        0,
        favail,
        fbits,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

fn read_scaleoffset_f64(
    dt: Vec<u8>,
    nelmts: u64,
    elem_size: u64,
    cd: &[u32],
    chunk: &[u8],
) -> Result<Vec<f64>, Hdf5Error> {
    let f = build_single_chunk_filtered(
        dt,
        ds_simple(&[nelmts], None),
        &[nelmts],
        elem_size,
        &[(6, 0, cd, None)],
        chunk,
    );
    open_single_dataset(&f).read_f64()
}

fn read_scaleoffset_i32(
    dt: Vec<u8>,
    nelmts: u64,
    elem_size: u64,
    cd: &[u32],
    chunk: &[u8],
) -> Result<Vec<i32>, Hdf5Error> {
    let f = build_single_chunk_filtered(
        dt,
        ds_simple(&[nelmts], None),
        &[nelmts],
        elem_size,
        &[(6, 0, cd, None)],
        chunk,
    );
    open_single_dataset(&f).read_i32()
}

fn read_scaleoffset_raw(cd: &[u32], chunk: &[u8]) -> Result<Vec<u8>, Hdf5Error> {
    let f = build_single_chunk_filtered(
        dt_int(4, false, false, 0, 32, false),
        ds_simple(&[1], None),
        &[1],
        4,
        &[(6, 0, cd, None)],
        chunk,
    );
    open_single_dataset(&f).read_raw()
}

// --- Native half (binary16) conversions ---

#[test]
fn convert_binary16_finite_to_f64_preserves_exact_values() {
    let raw = f16_le_bytes(&[0x3C00, 0xC000]);
    let out = read_attr_f64(&dt_f16_le(), &ds_simple(&[2], None), &raw).unwrap();
    assert_eq!(out, vec![1.0, -2.0]);
}

#[test]
fn convert_binary16_specials_to_f64_preserve_infinities_and_nan() {
    let raw = f16_le_bytes(&[0x7C00, 0xFC00, 0x7E00]);
    let out = read_attr_f64(&dt_f16_le(), &ds_simple(&[3], None), &raw).unwrap();
    assert!(out[0].is_infinite() && out[0].is_sign_positive());
    assert!(out[1].is_infinite() && out[1].is_sign_negative());
    assert!(out[2].is_nan());
}

#[test]
fn convert_binary16_to_f32_preserves_finite_and_nan() {
    let raw = f16_le_bytes(&[0x3C00, 0x7E00]);
    let out = read_attr_f32(&dt_f16_le(), &ds_simple(&[2], None), &raw).unwrap();
    assert_eq!(out[0], 1.0_f32);
    assert!(out[1].is_nan());
}

#[test]
fn convert_binary16_to_i32_truncates_finite_and_maps_nonfinite_to_min() {
    let raw = f16_le_bytes(&[0x3C00, 0xC000, 0x7C00, 0xFC00, 0x7E00]);
    let out = read_attr_i32(&dt_f16_le(), &ds_simple(&[5], None), &raw).unwrap();
    assert_eq!(out, vec![1, -2, i32::MIN, i32::MIN, i32::MIN]);
}

#[test]
fn convert_binary16_to_i64_truncates_finite_and_maps_nonfinite_to_min() {
    let raw = f16_le_bytes(&[0x3C00, 0xC000, 0x7C00, 0xFC00, 0x7E00]);
    let out = read_attr_i64(&dt_f16_le(), &ds_simple(&[5], None), &raw).unwrap();
    assert_eq!(out, vec![1, -2, i64::MIN, i64::MIN, i64::MIN]);
}

// --- Big-endian IEEE, dataset conversion helpers, and non-IEEE float conversions ---

#[test]
fn convert_be_f64_to_f64_preserves_value_and_nan() {
    let raw = [(-3.5_f64).to_be_bytes(), f64::NAN.to_be_bytes()].concat();
    let out = read_attr_f64(&dt_be_f64(), &ds_simple(&[2], None), &raw).unwrap();
    assert_eq!(out[0], -3.5);
    assert!(out[1].is_nan());
}

#[test]
fn convert_be_f32_to_f32_preserves_value_and_nan() {
    let raw = [2.25_f32.to_be_bytes(), f32::NAN.to_be_bytes()].concat();
    let out = read_attr_f32(&dt_be_f32(), &ds_simple(&[2], None), &raw).unwrap();
    assert_eq!(out[0], 2.25);
    assert!(out[1].is_nan());
}

#[test]
fn convert_be_f32_to_f64_widens_via_soft_float() {
    let raw = 2.25_f32.to_be_bytes();
    let out = read_attr_f64(&dt_be_f32(), &ds_scalar(), &raw).unwrap();
    assert_eq!(out, vec![2.25]);
}

#[test]
fn dataset_be_f64_read_f32_narrows_values() {
    let f = build_be_f64_dataset_with_attr();
    assert_eq!(open_single_dataset(&f).read_f32().unwrap(), vec![-3.25_f32, 7.75_f32]);
}

#[test]
fn dataset_be_f64_read_i64_truncates_toward_zero() {
    let f = build_be_f64_dataset_with_attr();
    assert_eq!(open_single_dataset(&f).read_i64().unwrap(), vec![-3, 7]);
}

#[test]
fn dataset_attributes_return_attached_metadata() {
    let f = build_be_f64_dataset_with_attr();
    assert_eq!(open_single_dataset(&f).attributes().unwrap().len(), 1);
}

#[test]
fn dataset_space_returns_declared_dims() {
    let f = build_be_f64_dataset_with_attr();
    assert_eq!(open_single_dataset(&f).space().dims(), vec![2]);
}

#[test]
fn convert_non_ieee_f32_to_i32_truncates_via_soft_f_i() {
    let non_ieee4 = dt_float(4, 0, 31, 23, 8, 0, 22, 127, 2);
    let out = read_attr_i32(&non_ieee4, &ds_scalar(), &1.5_f32.to_le_bytes()).unwrap();
    assert_eq!(out, vec![1]);
}

#[test]
fn convert_non_ieee_f32_to_i64_truncates_via_soft_f_i() {
    let non_ieee4 = dt_float(4, 0, 31, 23, 8, 0, 22, 127, 2);
    let out = read_attr_i64(&non_ieee4, &ds_scalar(), &1.5_f32.to_le_bytes()).unwrap();
    assert_eq!(out, vec![1]);
}

#[test]
fn convert_unsupported_norm_to_f64_returns_error() {
    let bad_norm = dt_float(4, 1, 31, 23, 8, 0, 23, 127, 1);
    assert!(read_single_attr(&bad_norm, &ds_scalar(), &1.0_f32.to_be_bytes(), Native::F64).is_err());
}

#[test]
fn convert_unsupported_norm_to_i64_returns_error() {
    let bad_norm = dt_float(4, 1, 31, 23, 8, 0, 23, 127, 1);
    assert!(read_single_attr(&bad_norm, &ds_scalar(), &1.0_f32.to_be_bytes(), Native::I64).is_err());
}

// --- Soft float conversions (BE16, NORM_NONE, wide64, VAX) ---

#[test]
fn convert_soft_be16_specials_to_f64_preserve_signed_zero_inf_nan() {
    let raw = f16_be_bytes(&[0x8000, 0x7C00, 0xFC00, 0x7E00]);
    let out = read_attr_f64(&dt_be_f16(), &ds_simple(&[4], None), &raw).unwrap();
    assert!(out[0] == 0.0 && out[0].is_sign_negative());
    assert!(out[1].is_infinite() && out[1].is_sign_positive());
    assert!(out[2].is_infinite() && out[2].is_sign_negative());
    assert!(out[3].is_nan());
}

#[test]
fn convert_soft_be16_subnormals_to_f64_preserve_magnitude_order() {
    let raw = f16_be_bytes(&[0x0001, 0x0200]);
    let out = read_attr_f64(&dt_be_f16(), &ds_simple(&[2], None), &raw).unwrap();
    assert!(out[0] > 0.0 && out[1] > out[0]);
}

#[test]
fn convert_soft_be16_to_i32_maps_specials_and_fraction() {
    let raw = f16_be_bytes(&[0x8000, 0x7C00, 0xFC00, 0x7E00, 0x3400]);
    let out = read_attr_i32(&dt_be_f16(), &ds_simple(&[5], None), &raw).unwrap();
    assert_eq!(out, vec![0, i32::MAX, i32::MIN, 0, 0]);
}

#[test]
fn convert_soft_be16_neg_inf_to_i64_saturates_to_min() {
    let raw = f16_be_bytes(&[0xFC00]);
    let out = read_attr_i64(&dt_be_f16(), &ds_scalar(), &raw).unwrap();
    assert_eq!(out, vec![i64::MIN]);
}

#[test]
fn convert_soft_norm_none_inf_and_nan_to_f64_succeed() {
    let raw = [0x7FC0_0000_u32.to_le_bytes(), 0x7FC0_0001_u32.to_le_bytes()].concat();
    let out = read_attr_f64(&dt_norm_none_f32(), &ds_simple(&[2], None), &raw).unwrap();
    assert!(out[0].is_infinite());
    assert!(out[1].is_nan());
}

#[test]
fn convert_soft_norm_none_negative_values_to_f64_preserve_magnitudes() {
    let raw = [0xBF40_0000_u32.to_le_bytes(), 0xBE40_0000_u32.to_le_bytes()].concat();
    let out = read_attr_f64(&dt_norm_none_f32(), &ds_simple(&[2], None), &raw).unwrap();
    assert_eq!(out, vec![-0.5, -0.125]);
}

#[test]
fn convert_soft_norm_none_missing_explicit_msb_returns_error() {
    let raw = 0x3F80_0000_u32.to_le_bytes();
    assert!(read_single_attr(&dt_norm_none_f32(), &ds_scalar(), &raw, Native::F64).is_err());
}

#[test]
fn convert_soft_norm_none_inf_to_i32_saturates_to_max() {
    let raw = 0x7FC0_0000_u32.to_le_bytes();
    assert_eq!(read_attr_i32(&dt_norm_none_f32(), &ds_scalar(), &raw).unwrap(), vec![i32::MAX]);
}

#[test]
fn convert_soft_norm_none_nan_to_i32_returns_zero() {
    let raw = 0x7FC0_0001_u32.to_le_bytes();
    assert_eq!(read_attr_i32(&dt_norm_none_f32(), &ds_scalar(), &raw).unwrap(), vec![0]);
}

#[test]
fn convert_soft_norm_none_negative_half_to_i32_returns_zero() {
    let raw = 0xBF40_0000_u32.to_le_bytes();
    assert_eq!(read_attr_i32(&dt_norm_none_f32(), &ds_scalar(), &raw).unwrap(), vec![0]);
}

#[test]
fn convert_soft_norm_none_negative_tiny_to_i32_saturates_to_min() {
    let raw = 0xBE40_0000_u32.to_le_bytes();
    assert_eq!(read_attr_i32(&dt_norm_none_f32(), &ds_scalar(), &raw).unwrap(), vec![i32::MIN]);
}

#[test]
fn convert_soft_wide_float_underflow_to_f32_flushes_to_zero() {
    let raw = make_wide64_word(0, 4095 - 200, 0);
    assert_eq!(read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap(), vec![0.0_f32]);
}

#[test]
fn convert_soft_wide_float_mrsh_24_to_f32_rounds_to_smallest_subnormal() {
    let raw = make_wide64_word(0, 4095 - 150, 1 << 49);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0.0 && out[0].is_subnormal());
}

#[test]
fn convert_soft_wide_float_mrsh_23_carry_to_f32_rounds_to_subnormal() {
    let raw = make_wide64_word(0, 4095 - 149, (1 << 50) - 1);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0.0 && out[0].is_subnormal());
}

#[test]
fn convert_soft_wide_float_mrsh_mid_to_f32_shifts_mantissa_to_subnormal() {
    let raw = make_wide64_word(0, 4095 - 135, 1 << 20);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0.0 && out[0].is_subnormal());
}

#[test]
fn convert_soft_wide_float_denormal_boundary_to_f32_rounds_to_finite() {
    let raw = make_wide64_word(0, 4095 - 127, (1 << 50) - 1);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0.0 && out[0].is_finite());
}

#[test]
fn convert_soft_wide_float_rounding_carry_to_f32_increments_exponent() {
    let raw = make_wide64_word(0, 4095 + 100, (1 << 50) - 1);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0.0 && out[0].is_finite());
}

#[test]
fn convert_soft_wide_float_overflow_to_f32_saturates_to_infinity() {
    let raw = make_wide64_word(0, 4095 + 300, 0);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0].is_infinite() && out[0].is_sign_positive());
}

#[test]
fn convert_soft_wide_float_subnormal_lowest_bit_to_f32_flushes_after_msb_search() {
    let raw = make_wide64_word(0, 0, 1);
    let out = read_attr_f32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert_eq!(out, vec![0.0_f32]);
}

#[test]
fn convert_soft_wide_float_negative_overflow_to_i32_saturates_to_min() {
    let raw = make_wide64_word(1, 4095 + 40, 0);
    assert_eq!(read_attr_i32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap(), vec![i32::MIN]);
}

#[test]
fn convert_soft_wide_float_negative_underflow_to_i32_returns_min() {
    let raw = make_wide64_word(1, 4095 - 5, 0);
    assert_eq!(read_attr_i32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap(), vec![i32::MIN]);
}

#[test]
fn convert_soft_wide_float_positive_to_i32_truncates_toward_zero() {
    let raw = make_wide64_word(0, 4095 + 3, 1 << 48);
    let out = read_attr_i32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap();
    assert!(out[0] > 0);
}

#[test]
fn convert_soft_wide_float_positive_overflow_to_i32_saturates_to_max() {
    let raw = make_wide64_word(0, 4095 + 40, 0);
    assert_eq!(read_attr_i32(&dt_custom_wide64(), &ds_scalar(), &raw).unwrap(), vec![i32::MAX]);
}

#[test]
fn convert_soft_vax_f32_to_f64_decodes_word_swapped_value() {
    let vax32 = dt_float(4, 0x41, 31, 23, 8, 0, 23, 127, 2);
    let mut vax_raw = 3.5_f32.to_le_bytes();
    vax_raw.swap(0, 2);
    vax_raw.swap(1, 3);
    assert!(matches!(
        decode_attr_dtype(&vax32).unwrap(),
        Datatype::Float { order: ByteOrder::Vax, .. }
    ));
    let out = read_attr_f64(&vax32, &ds_scalar(), &vax_raw).unwrap();
    assert_eq!(out, vec![3.5]);
}

#[test]
fn convert_soft_vax_f32_to_i32_truncates_word_swapped_value() {
    let vax32 = dt_float(4, 0x41, 31, 23, 8, 0, 23, 127, 2);
    let mut vax_raw = 3.5_f32.to_le_bytes();
    vax_raw.swap(0, 2);
    vax_raw.swap(1, 3);
    let out = read_attr_i32(&vax32, &ds_scalar(), &vax_raw).unwrap();
    assert_eq!(out, vec![3]);
}

// --- Wide integer, bitfield, and conversion error paths ---

#[test]
fn convert_u1280_zero_to_f64_returns_zero() {
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    assert_eq!(read_attr_f64(&dt_u1280, &ds_scalar(), &[0_u8; 160]).unwrap(), vec![0.0]);
}

#[test]
fn convert_u1280_max_to_f64_overflows_to_infinity() {
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    let mut big_max = vec![0xff_u8; 160];
    big_max[0] = 0xAB;
    let out = read_attr_f64(&dt_u1280, &ds_scalar(), &big_max).unwrap();
    assert!(out[0].is_infinite());
}

#[test]
fn convert_u1280_max_to_f32_overflows_to_inf() {
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    let mut big_max = vec![0xff_u8; 160];
    big_max[0] = 0xAB;
    let out = read_attr_f32(&dt_u1280, &ds_scalar(), &big_max).unwrap();
    assert!(out[0].is_infinite());
}

#[test]
fn convert_u1280_zero_to_i64_returns_zero() {
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    assert_eq!(read_attr_i64(&dt_u1280, &ds_scalar(), &[0_u8; 160]).unwrap(), vec![0]);
}

#[test]
fn convert_u1280_max_to_i64_saturates_to_max() {
    let dt_u1280 = dt_int(160, false, false, 0, 1280, false);
    assert_eq!(read_attr_i64(&dt_u1280, &ds_scalar(), &[0xff_u8; 160]).unwrap(), vec![i64::MAX]);
}

#[test]
fn convert_be_i160_min_to_i32_saturates_to_min() {
    let dt_be_s160 = dt_int(20, true, true, 0, 160, false);
    let out = read_attr_i32(&dt_be_s160, &ds_scalar(), &[0x80; 20]).unwrap();
    assert_eq!(out, vec![i32::MIN]);
}

#[test]
fn convert_be_i160_min_to_f64_is_negative() {
    let dt_be_s160 = dt_int(20, true, true, 0, 160, false);
    let out = read_attr_f64(&dt_be_s160, &ds_scalar(), &[0x80; 20]).unwrap();
    assert!(out[0] < 0.0);
}

#[test]
fn convert_bitfield_i5_with_offset_to_i64_sign_extends() {
    let dt_sub = dt_int(2, false, true, 3, 5, true);
    let raw_sub = (0b11101_u16 << 3).to_le_bytes();
    let out = read_attr_i64(&dt_sub, &ds_scalar(), &raw_sub).unwrap();
    assert_eq!(out, vec![-3]);
}

#[test]
fn convert_int_offset_plus_precision_exceeding_size_returns_error() {
    let bad_p = dt_int(4, false, false, 16, 20, false);
    assert!(read_single_attr(&bad_p, &ds_scalar(), &[0; 4], Native::I32).is_err());
}

#[test]
fn convert_string_to_f64_returns_unsupported_conversion_error() {
    assert!(read_single_attr(&dt_string(4, 0, 0), &ds_scalar(), b"abcd", Native::F64).is_err());
}

// --- Datatype and dataspace decoding ---

#[test]
fn types_decode_time_sets_declared_size() {
    let dt_time = vec![(1 << 4) | 2, 0, 0, 0, 8, 0, 0, 0, 64, 0];
    let dt = decode_attr_dtype(&dt_time).unwrap();
    assert_eq!(dt.size(), 8);
    assert!(matches!(dt, Datatype::Time { size: 8 }));
}

#[test]
fn types_decode_opaque_preserves_size_and_tag() {
    let mut dt_opaque = vec![(1 << 4) | 5, 4, 0, 0, 4, 0, 0, 0];
    dt_opaque.extend_from_slice(b"tag\0");
    let dt = decode_attr_dtype(&dt_opaque).unwrap();
    assert_eq!(dt.size(), 4);
    assert!(matches!(dt, Datatype::Opaque { size: 4, ref tag } if tag == "tag"));
}

#[test]
fn types_decode_reference_sets_size_and_kind() {
    let dt_ref = vec![(1 << 4) | 7, 0, 0, 0, 8, 0, 0, 0];
    let dt = decode_attr_dtype(&dt_ref).unwrap();
    assert_eq!(dt.size(), 8);
    assert!(matches!(dt, Datatype::Reference { size: 8, kind: 0 }));
}

#[test]
fn types_decode_enum_v1_unpads_member_names() {
    let mut dt_enum_v1 = vec![(1 << 4) | 8, 2, 0, 0, 1, 0, 0, 0];
    dt_enum_v1.extend_from_slice(&dt_int(1, false, false, 0, 8, false));
    dt_enum_v1.extend_from_slice(b"A\0\0\0\0\0\0\0B\0\0\0\0\0\0\0");
    dt_enum_v1.extend_from_slice(&[0, 1]);
    let dt = decode_attr_dtype(&dt_enum_v1).unwrap();
    assert_eq!(dt.size(), 1);
    assert!(matches!(dt, Datatype::Enum { ref values, .. } if values.len() == 2 && values[0].0 == "A"));
}

#[test]
fn types_decode_enum_v3_reads_compact_member_names() {
    let mut dt_enum_v3 = vec![(3 << 4) | 8, 1, 0, 0, 1, 0, 0, 0];
    dt_enum_v3.extend_from_slice(&dt_int(1, false, false, 0, 8, false));
    dt_enum_v3.extend_from_slice(b"OK\0");
    dt_enum_v3.push(7);
    let dt = decode_attr_dtype(&dt_enum_v3).unwrap();
    assert!(matches!(dt, Datatype::Enum { ref values, .. } if values == &[("OK".to_string(), vec![7])]));
}

#[test]
fn types_decode_array_v2_skips_padding_and_permutation_indices() {
    let mut dt_arr2 = vec![(2 << 4) | 0x0A, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0];
    dt_arr2.extend_from_slice(&2_u32.to_le_bytes());
    dt_arr2.extend_from_slice(&0_u32.to_le_bytes());
    dt_arr2.extend_from_slice(&dt_f32_le());
    let dt = decode_attr_dtype(&dt_arr2).unwrap();
    assert_eq!(dt.size(), 8);
    assert!(matches!(dt, Datatype::Array { ref dims, .. } if dims == &[2]));
}

#[test]
fn types_decode_array_v3_reads_compact_dimensions() {
    let mut dt_arr3 = vec![(3 << 4) | 0x0A, 0, 0, 0, 8, 0, 0, 0, 1];
    dt_arr3.extend_from_slice(&2_u32.to_le_bytes());
    dt_arr3.extend_from_slice(&dt_f32_le());
    let dt = decode_attr_dtype(&dt_arr3).unwrap();
    assert_eq!(dt.size(), 8);
    assert!(matches!(dt, Datatype::Array { ref dims, .. } if dims == &[2]));
}

#[test]
fn types_decode_vlen_seq_preserves_element_size_and_base() {
    let mut dt_vseq = vec![(1 << 4) | 9, 0x20, 0, 0, 16, 0, 0, 0];
    dt_vseq.extend_from_slice(&dt_f32_le());
    let dt = decode_attr_dtype(&dt_vseq).unwrap();
    assert_eq!(dt.size(), 16);
    assert!(matches!(dt, Datatype::VlenSeq { size: 16, .. }));
}

#[test]
fn types_decode_compound_v1_decodes_member_array_dims() {
    let mut dt_cmp1 = vec![(1 << 4) | 6, 1, 0, 0, 8, 0, 0, 0];
    dt_cmp1.extend_from_slice(b"x\0\0\0\0\0\0\0");
    dt_cmp1.extend_from_slice(&0_u32.to_le_bytes());
    dt_cmp1.push(1);
    dt_cmp1.extend_from_slice(&[0; 11]);
    dt_cmp1.extend_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    dt_cmp1.extend_from_slice(&dt_f32_le());
    let dt = decode_attr_dtype(&dt_cmp1).unwrap();
    assert!(matches!(dt, Datatype::Compound { size: 8, ref members } if members.len() == 1));
}

#[test]
fn types_decode_compound_v3_decodes_compact_member_offset() {
    let mut dt_cmp3 = vec![(3 << 4) | 6, 1, 0, 0, 8, 0, 0, 0];
    dt_cmp3.extend_from_slice(b"x\0");
    dt_cmp3.push(0);
    dt_cmp3.extend_from_slice(&dt_f64_le());
    let dt = decode_attr_dtype(&dt_cmp3).unwrap();
    assert!(matches!(dt, Datatype::Compound { size: 8, ref members } if members[0].name == "x"));
}

#[test]
fn dataspace_decode_null_reports_zero_elements_and_empty_dims() {
    let sp = decode_attr_space(&ds_null(), &[]).unwrap();
    assert!(matches!(sp, Dataspace::Null));
    assert_eq!(sp.dims(), Vec::<u64>::new());
}

#[test]
fn dataspace_decode_v1_simple_reads_dims_and_max_dims() {
    let mut ds_v1 = vec![1, 1, 1, 0, 0, 0, 0, 0];
    ds_v1.extend_from_slice(&2_u64.to_le_bytes());
    ds_v1.extend_from_slice(&UNDEF.to_le_bytes());
    let sp = decode_attr_space(&ds_v1, &[0; 8]).unwrap();
    assert_eq!(sp.n_elements(), 2);
}

#[test]
fn types_decode_reserved_string_padding_returns_error() {
    assert!(decode_attr_dtype(&[(1 << 4) | 3, 9, 0, 0, 4, 0, 0, 0]).is_err());
}

#[test]
fn types_decode_unknown_class_returns_error() {
    assert!(decode_attr_dtype(&[(1 << 4) | 0x0B, 0, 0, 0, 4, 0, 0, 0]).is_err());
}

#[test]
fn types_decode_bad_compound_version_returns_error() {
    let mut bad_cmp4 = vec![(4 << 4) | 6, 1, 0, 0, 4, 0, 0, 0];
    bad_cmp4.extend_from_slice(b"a\0");
    assert!(decode_attr_dtype(&bad_cmp4).is_err());
}

#[test]
fn types_decode_reserved_vlen_kind_returns_error() {
    let mut bad_vlen = vec![(1 << 4) | 9, 3, 0, 0, 16, 0, 0, 0];
    bad_vlen.extend_from_slice(&dt_f32_le());
    assert!(decode_attr_dtype(&bad_vlen).is_err());
}

#[test]
fn dataspace_decode_bad_version_returns_error() {
    assert!(decode_attr_space(&[3, 0, 0, 0], &[]).is_err());
}

#[test]
fn dataspace_decode_unknown_class_returns_error() {
    assert!(decode_attr_space(&[2, 0, 0, 9], &[]).is_err());
}

// --- N-bit decompression ---

#[test]
fn nbit_decompress_atomic_le_multibyte_unpacks_elements() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0x2A5, 10);
    push_bits_msb(&mut bits, 0x15B, 10);
    let cd = [8, 0, 2, 1, 2, 0, 10, 3];
    let got = read_nbit_i32(dt_int(2, false, false, 3, 10, false), 2, 2, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0x2A5, 0x15B]);
}

#[test]
fn nbit_decompress_atomic_le_single_byte_unpacks_element() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0b10110, 5);
    let cd = [8, 0, 1, 1, 1, 0, 5, 2];
    let got = read_nbit_i32(dt_int(1, false, false, 2, 5, false), 1, 1, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0b10110]);
}

#[test]
fn nbit_decompress_atomic_be_aligned_byte_unpacks_element() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0x5A, 8);
    let cd = [8, 0, 1, 1, 2, 1, 8, 8];
    let got = read_nbit_raw(dt_int(2, true, false, 8, 8, false), 1, 2, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0x5A, 0x00]);
}

#[test]
fn nbit_decompress_atomic_be_multibyte_unpacks_element() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0xABC, 12);
    let cd = [8, 0, 1, 1, 3, 1, 12, 4];
    let got = read_nbit_raw(dt_int(3, true, false, 4, 12, false), 1, 3, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0x00, 0xAB, 0xC0]);
}

#[test]
fn nbit_decompress_need_noop_flag_returns_chunk_unchanged() {
    let cd = [5, 1, 1, 4, 2];
    let got = read_nbit_i32(dt_int(2, false, false, 0, 16, false), 1, 2, &cd, &[0x34, 0x12]).unwrap();
    assert_eq!(got, vec![0x1234]);
}

#[test]
fn nbit_decompress_top_level_noop_class_returns_error() {
    let cd = [5, 0, 1, 4, 2];
    assert!(read_nbit_raw(dt_int(2, false, false, 0, 16, false), 1, 2, &cd, &[0x78, 0x56]).is_err());
}

#[test]
fn nbit_decompress_array_of_atomic_unpacks_elements() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0x123, 9);
    push_bits_msb(&mut bits, 0x07F, 9);
    let cd = [10, 0, 1, 2, 4, 1, 2, 0, 9, 0];
    let got = read_nbit_raw(dt_f32_le(), 1, 4, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0x23, 0x01, 0x7F, 0x00]);
}

#[test]
fn nbit_decompress_array_of_nested_array_unpacks_element() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0b10101, 5);
    let cd = [12, 0, 1, 2, 1, 2, 1, 1, 1, 0, 5, 0];
    let got = read_nbit_raw(dt_int(1, false, false, 0, 8, false), 1, 1, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0b10101]);
}

#[test]
fn nbit_decompress_array_of_noop_copies_raw_bytes() {
    let cd = [7, 0, 1, 2, 2, 4, 2];
    let got = read_nbit_raw(dt_int(2, false, false, 0, 16, false), 1, 2, &cd, &[0xAA, 0xBB]).unwrap();
    assert_eq!(got, vec![0xAA, 0xBB]);
}

#[test]
fn nbit_decompress_compound_mixed_members_unpacks_layout() {
    let mut bits = Vec::new();
    push_bits_msb(&mut bits, 0x15, 5);
    push_bits_msb(&mut bits, 0x09, 4);
    push_bits_msb(&mut bits, 0x06, 4);
    push_bits_msb(&mut bits, 0x05, 3);
    push_bits_msb(&mut bits, 0xAA, 8);
    push_bits_msb(&mut bits, 0xBB, 8);
    let cd = [
        33, 0, 1, 3, 6, 4,
        0, 1, 1, 0, 5, 0,
        1, 2, 2, 1, 1, 0, 4, 0,
        3, 3, 1, 1, 0, 1, 1, 0, 3, 0,
        4, 4, 2,
    ];
    let got = read_nbit_raw(dt_int(6, false, false, 0, 48, false), 1, 6, &cd, &pack_bits_msb(&bits)).unwrap();
    assert_eq!(got, vec![0x15, 0x09, 0x06, 0x05, 0xAA, 0xBB]);
}

#[test]
fn nbit_decompress_empty_params_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[], &[]).is_err());
}

#[test]
fn nbit_decompress_mismatched_param_length_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[9, 0, 1, 1, 1, 0, 4, 0], &[0]).is_err());
}

#[test]
fn nbit_decompress_unknown_top_class_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[5, 0, 1, 99, 1], &[0]).is_err());
}

#[test]
fn nbit_decompress_precision_exceeds_size_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[8, 0, 1, 1, 1, 0, 9, 0], &[0]).is_err());
}

#[test]
fn nbit_decompress_precision_plus_offset_exceeds_size_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[8, 0, 1, 1, 1, 0, 4, 6], &[0]).is_err());
}

#[test]
fn nbit_decompress_truncated_stream_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[8, 0, 1, 1, 2, 0, 12, 0], &[0]).is_err());
}

#[test]
fn nbit_decompress_array_zero_base_size_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[7, 0, 1, 2, 2, 2, 0], &[0]).is_err());
}

#[test]
fn nbit_decompress_array_unknown_base_class_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[7, 0, 1, 2, 2, 99, 2], &[0]).is_err());
}

#[test]
fn nbit_decompress_compound_member_overflow_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[9, 0, 1, 3, 2, 1, 1, 4, 2], &[0]).is_err());
}

#[test]
fn nbit_decompress_compound_unknown_member_class_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[9, 0, 1, 3, 2, 1, 0, 99, 1], &[0]).is_err());
}

#[test]
fn nbit_decompress_compound_truncated_params_returns_error() {
    assert!(read_nbit_raw(dt_int(4, false, false, 0, 32, false), 1, 4, &[5, 0, 1, 3, 2], &[0]).is_err());
}

// --- Scale-offset decompression ---

#[test]
fn scaleoffset_decompress_f32_dscale_with_fill_restores_values() {
    let cd = scaleoffset_cd_f32(1, 2, Some(-9.5));
    let chk = make_scaleoffset_chunk(4, &1.0_f32.to_le_bytes(), &[0x2F]);
    let got = read_scaleoffset_f64(dt_f32_le(), 2, 4, &cd, &chk).unwrap();
    assert!((got[0] - 1.2).abs() < 1e-6);
    assert_eq!(got[1], -9.5);
}

#[test]
fn scaleoffset_decompress_f32_underflow_dscale_neg46_yields_infinity() {
    let cd = scaleoffset_cd_f32(-46, 1, None);
    let chk = make_scaleoffset_chunk(4, &1.0_f32.to_le_bytes(), &[0x30]);
    let got = read_scaleoffset_f64(dt_f32_le(), 1, 4, &cd, &chk).unwrap();
    assert!(got[0].is_infinite());
}

#[test]
fn scaleoffset_decompress_f32_overflow_dscale_39_yields_minval() {
    let cd = scaleoffset_cd_f32(39, 1, None);
    let chk = make_scaleoffset_chunk(4, &1.0_f32.to_le_bytes(), &[0x30]);
    let got = read_scaleoffset_f64(dt_f32_le(), 1, 4, &cd, &chk).unwrap();
    assert!((got[0] - 1.0).abs() < 1e-6);
}

#[test]
fn scaleoffset_decompress_f64_dscale_zero_with_fill_restores_values() {
    let fill64_bits = 42.5_f64.to_bits();
    let cd: [u32; 20] = [
        0,
        0,
        2,
        1,
        8,
        0,
        0,
        1,
        fill64_bits as u32,
        (fill64_bits >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let chk = make_scaleoffset_chunk(2, &10.0_f64.to_le_bytes(), &[0b0111_0000]);
    let got = read_scaleoffset_f64(dt_f64_le(), 2, 8, &cd, &chk).unwrap();
    assert_eq!(got, vec![11.0, 42.5]);
}

fn assert_scaleoffset_int_size_case(sz: u32, be: u32) {
    let cd: [u32; 20] = [
        2,
        (-3_i32).cast_unsigned(),
        2,
        0,
        sz,
        0,
        be,
        1,
        99,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let chk = make_scaleoffset_chunk(4, &10_u64.to_le_bytes()[..sz as usize], &[0x2F]);
    let dt = dt_int(sz as usize, be != 0, false, 0, (sz * 8) as u16, false);
    let got = read_scaleoffset_i32(dt, 2, u64::from(sz), &cd, &chk).unwrap();
    assert_eq!(got, vec![12, 99]);
}

#[test]
fn scaleoffset_decompress_int_u8_with_negative_scale_restores_values() {
    assert_scaleoffset_int_size_case(1, 0);
}

#[test]
fn scaleoffset_decompress_int_u16_be_restores_swapped_values() {
    assert_scaleoffset_int_size_case(2, 1);
}

#[test]
fn scaleoffset_decompress_int_u32_with_fill_restores_values() {
    assert_scaleoffset_int_size_case(4, 0);
}

#[test]
fn scaleoffset_decompress_int_u64_with_fill_restores_values() {
    assert_scaleoffset_int_size_case(8, 0);
}

#[test]
fn scaleoffset_decompress_int_full_width_returns_passthrough() {
    let cd: [u32; 20] = [2, 16, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let got = read_scaleoffset_i32(dt_int(2, false, false, 0, 16, false), 1, 2, &cd, &[0x34, 0x12]).unwrap();
    assert_eq!(got, vec![0x1234]);
}

#[test]
fn scaleoffset_decompress_wrong_param_count_returns_error() {
    assert!(read_scaleoffset_raw(&[0, 1, 2], &[0; 24]).is_err());
}

#[test]
fn scaleoffset_decompress_bad_float_scale_type_returns_error() {
    let cd = [9, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &[0; 24]).is_err());
}

#[test]
fn scaleoffset_decompress_bad_int_scale_type_returns_error() {
    let cd = [0, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &[0; 24]).is_err());
}

#[test]
fn scaleoffset_decompress_float_escale_returns_unsupported_error() {
    let cd = [1, 0, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &[0; 24]).is_err());
}

#[test]
fn scaleoffset_decompress_int_scale_exceeding_width_returns_error() {
    let cd = [2, 33, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &[0; 24]).is_err());
}

#[test]
fn scaleoffset_decompress_short_chunk_header_returns_error() {
    let cd = [2, 4, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &[0; 10]).is_err());
}

#[test]
fn scaleoffset_decompress_minbits_at_full_width_returns_error() {
    let cd = [2, 4, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &make_scaleoffset_chunk(32, &[0], &[0])).is_err());
}

#[test]
fn scaleoffset_decompress_invalid_int_size_returns_error() {
    let cd = [2, 4, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &make_scaleoffset_chunk(4, &[0], &[0])).is_err());
}

#[test]
fn scaleoffset_decompress_invalid_float_size_returns_error() {
    let cd = [0, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &make_scaleoffset_chunk(4, &[0], &[0])).is_err());
}

#[test]
fn scaleoffset_decompress_truncated_bitstream_returns_error() {
    let cd = [0, 1, 2, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(read_scaleoffset_raw(&cd, &make_scaleoffset_chunk(12, &[0], &[0])).is_err());
}
