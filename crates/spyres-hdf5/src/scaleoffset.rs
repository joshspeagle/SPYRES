// SPDX-License-Identifier: GPL-3.0-or-later
//! The read direction of the `scaleoffset` filter (filter id 6),
//! transcribed from HDF5 1.14.6 `src/H5Zscaleoffset.c` for a little-endian
//! host: `H5Z__filter_scaleoffset` with `H5Z_FLAG_REVERSE` (:1095-1290),
//! `H5Z__scaleoffset_decompress` and helpers (:1600-1690),
//! `H5Z__scaleoffset_postdecompress_i` (:1510-1555),
//! `H5Z__scaleoffset_postdecompress_fd` (:1576-1597) and the macros they use
//! (:256-345, :631-745). `pow` is the reference host's glibc `pow`
//! (`spyres_math::glibc::pow`). `powf(10, D)` for the integer scale factor
//! `D` is the correctly rounded `10^D` (see [`POWF_10`]). A read past the
//! end of the compressed buffer, which libhdf5 does not check, is an error.

use crate::io::{fmt, us};

/// `powf(10.0f, (float)D)` for `D` in `-45..=38`, as bit patterns: the
/// correctly rounded `10^D`, which glibc 2.39's `powf` returns on the
/// reference host (Ubuntu `2.39-0ubuntu8.8`) for every integer `D` in
/// `-50..=50` (checked against exact rational rounding). Below `-45` the
/// result is `+0`, above `38` it is `+inf`.
const POWF_10: [u32; 84] = [
    0x0000_0001,
    0x0000_0007,
    0x0000_0047,
    0x0000_02CA,
    0x0000_1BE0,
    0x0001_16C2,
    0x000A_E398,
    0x006C_E3EE,
    0x0208_1CEA,
    0x03AA_2425,
    0x0554_AD2E,
    0x0704_EC3D,
    0x08A6_274C,
    0x0A4F_B11F,
    0x0C01_CEB3,
    0x0DA2_4260,
    0x0F4A_D2F8,
    0x10FD_87B6,
    0x129E_74D2,
    0x1446_1206,
    0x15F7_9688,
    0x179A_BE15,
    0x1941_6D9A,
    0x1AF1_C901,
    0x1C97_1DA0,
    0x1E3C_E508,
    0x1FEC_1E4A,
    0x2193_92EF,
    0x2338_77AA,
    0x24E6_9595,
    0x2690_1D7D,
    0x2834_24DC,
    0x29E1_2E13,
    0x2B8C_BCCC,
    0x2D2F_EBFF,
    0x2EDB_E6FF,
    0x3089_705F,
    0x322B_CC77,
    0x33D6_BF95,
    0x3586_37BD,
    0x3727_C5AC,
    0x38D1_B717,
    0x3A83_126F,
    0x3C23_D70A,
    0x3DCC_CCCD,
    0x3F80_0000,
    0x4120_0000,
    0x42C8_0000,
    0x447A_0000,
    0x461C_4000,
    0x47C3_5000,
    0x4974_2400,
    0x4B18_9680,
    0x4CBE_BC20,
    0x4E6E_6B28,
    0x5015_02F9,
    0x51BA_43B7,
    0x5368_D4A5,
    0x5511_84E7,
    0x56B5_E621,
    0x5863_5FA9,
    0x5A0E_1BCA,
    0x5BB1_A2BC,
    0x5D5E_0B6B,
    0x5F0A_C723,
    0x60AD_78EC,
    0x6258_D727,
    0x6407_8678,
    0x65A9_6816,
    0x6753_C21C,
    0x6904_5951,
    0x6AA5_6FA6,
    0x6C4E_CB8F,
    0x6E01_3F39,
    0x6FA1_8F08,
    0x7149_F2CA,
    0x72FC_6F7C,
    0x749D_C5AE,
    0x7645_3719,
    0x77F6_84DF,
    0x799A_130C,
    0x7B40_97CE,
    0x7CF0_BDC2,
    0x7E96_7699,
];

/// `powf(10, D)` for an integer `D`.
fn powf_10(d: i32) -> f32 {
    match d {
        ..=-46 => 0.0,
        39.. => f32::INFINITY,
        _ => f32::from_bits(POWF_10[usize::try_from(d + 45).unwrap_or(0)]),
    }
}
use crate::Hdf5Error;

const PARM_SCALETYPE: usize = 0;
const PARM_SCALEFACTOR: usize = 1;
const PARM_NELMTS: usize = 2;
const PARM_CLASS: usize = 3;
const PARM_SIZE: usize = 4;
const PARM_SIGN: usize = 5;
const PARM_ORDER: usize = 6;
const PARM_FILAVAIL: usize = 7;
const PARM_FILVAL: usize = 8;
const CLS_INTEGER: u32 = 0;
const CLS_FLOAT: u32 = 1;
const SGN_NONE: u32 = 0;
const ORDER_BE: u32 = 1;
const FILL_DEFINED: u32 = 1;
const SO_FLOAT_DSCALE: u32 = 0;
const SO_FLOAT_ESCALE: u32 = 1;
const SO_INT: u32 = 2;

/// `H5Z__filter_scaleoffset` with `H5Z_FLAG_REVERSE`.
pub(crate) fn decompress(buf: &[u8], cd: &[u32], _expect: usize) -> Result<Vec<u8>, Hdf5Error> {
    if cd.len() != 20 {
        return Err(fmt("invalid scaleoffset number of parameters"));
    }
    // Host is little-endian: convert when the dataset is big-endian.
    let need_convert = cd[PARM_ORDER] == ORDER_BE;
    let d_nelmts = us(u64::from(cd[PARM_NELMTS]))?;
    let dtype_class = cd[PARM_CLASS];
    let dtype_sign = cd[PARM_SIGN];
    let filavail = cd[PARM_FILAVAIL];
    #[allow(clippy::cast_possible_wrap)]
    let mut scale_factor = cd[PARM_SCALEFACTOR] as i32;
    let scale_type = cd[PARM_SCALETYPE];
    if dtype_class == CLS_FLOAT && scale_type != SO_FLOAT_DSCALE && scale_type != SO_FLOAT_ESCALE {
        return Err(fmt("invalid scale type"));
    }
    if dtype_class == CLS_INTEGER {
        if scale_type != SO_INT {
            return Err(fmt("invalid scale type"));
        }
        if scale_factor < 0 {
            scale_factor = 0;
        }
    }
    if scale_type == SO_FLOAT_ESCALE {
        return Err(fmt("E-scaling method not supported"));
    }
    let size = cd[PARM_SIZE];
    let d_val = if scale_type == SO_FLOAT_DSCALE {
        f64::from(scale_factor)
    } else {
        #[allow(clippy::cast_possible_wrap)]
        let full = (size * 8) as i32;
        if scale_factor > full {
            return Err(fmt("minimum number of bits exceeds maximum"));
        }
        if scale_factor == full {
            return Ok(buf.to_vec());
        }
        0.0
    };
    if buf.len() < 21 {
        return Err(fmt("scaleoffset chunk too short"));
    }
    let minbits = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if minbits >= size * 8 {
        return Err(fmt("minimum number of bits exceeds size of type"));
    }
    let minval_size = usize::from(buf[4]).min(8);
    let mut minval = 0_u64;
    for i in 0..minval_size {
        minval |= u64::from(buf[5 + i]) << (i * 8);
    }
    let sz = us(u64::from(size))?;
    let size_out = d_nelmts * sz;
    let mut out = vec![0_u8; size_out];
    if minbits != 0 {
        decompress_bits(&mut out, d_nelmts, &buf[21..], sz, minbits)?;
    }
    if dtype_class == CLS_INTEGER {
        post_i(&mut out, sz, dtype_sign, filavail, cd, minbits, minval)?;
    } else if dtype_class == CLS_FLOAT && scale_type == SO_FLOAT_DSCALE {
        post_fd(&mut out, sz, filavail, cd, minbits, minval, d_val)?;
    }
    if need_convert && sz > 1 {
        for e in out.chunks_exact_mut(sz) {
            e.reverse();
        }
    }
    Ok(out)
}

// :1600-1690, little-endian memory order.
fn decompress_bits(
    data: &mut [u8],
    d_nelmts: usize,
    buffer: &[u8],
    size: usize,
    minbits: u32,
) -> Result<(), Hdf5Error> {
    let dtype_len = size * 8;
    let minbits = minbits as usize;
    let mut j = 0_usize;
    let mut buf_len = 8_usize;
    let at = |j: usize| -> Result<u8, Hdf5Error> {
        buffer.get(j).copied().ok_or_else(|| fmt("scaleoffset chunk too short"))
    };
    let mask = |n: usize| -> u32 { if n >= 32 { u32::MAX } else { !(u32::MAX << n) } };
    for i in 0..d_nelmts {
        let off = i * size;
        let begin_i = size - 1 - (dtype_len - minbits) / 8;
        for k in (0..=begin_i).rev() {
            let mut val = at(j)?;
            let mut dat_len = if k == begin_i { 8 - (dtype_len - minbits) % 8 } else { 8 };
            if buf_len > dat_len {
                data[off + k] = ((u32::from(val) >> (buf_len - dat_len)) & mask(dat_len)) as u8;
                buf_len -= dat_len;
            } else {
                data[off + k] = ((u32::from(val) & mask(buf_len)) << (dat_len - buf_len)) as u8;
                dat_len -= buf_len;
                j += 1;
                buf_len = 8;
                if dat_len == 0 {
                    continue;
                }
                val = at(j)?;
                data[off + k] |= ((u32::from(val) >> (buf_len - dat_len)) & mask(dat_len)) as u8;
                buf_len -= dat_len;
            }
        }
    }
    Ok(())
}

/// `H5Z_scaleoffset_get_filval_1` on a little-endian host: `size` bytes
/// from the 4-byte `cd_values` starting at index 8.
fn filval_bytes(cd: &[u32], size: usize) -> Result<[u8; 8], Hdf5Error> {
    let mut out = [0_u8; 8];
    let mut rem = size;
    let mut p = 0;
    let mut i = PARM_FILVAL;
    while rem > 0 {
        let n = rem.min(4);
        let v = cd.get(i).ok_or_else(|| fmt("scaleoffset fill value truncated"))?.to_le_bytes();
        out[p..p + n].copy_from_slice(&v[..n]);
        p += n;
        rem -= n;
        i += 1;
    }
    Ok(out)
}

fn rd(e: &[u8]) -> u64 {
    crate::io::le(e)
}

fn wr(e: &mut [u8], v: u64) {
    let b = v.to_le_bytes();
    let n = e.len();
    e.copy_from_slice(&b[..n]);
}

/// `H5Z__scaleoffset_postdecompress_i` for every integer size.
fn post_i(
    data: &mut [u8],
    size: usize,
    sign: u32,
    filavail: u32,
    cd: &[u32],
    minbits: u32,
    minval: u64,
) -> Result<(), Hdf5Error> {
    if ![1, 2, 4, 8].contains(&size) {
        return Err(fmt("cannot use C integer datatype for cast"));
    }
    let bits = size * 8;
    let trunc = |v: u64| if bits == 64 { v } else { v & ((1_u64 << bits) - 1) };
    let marker = (1_u64 << minbits) - 1; // minbits < bits <= 64
    let filval = rd(&filval_bytes(cd, size)?[..size]);
    for e in data.chunks_exact_mut(size) {
        let raw = rd(e);
        let v = if filavail == FILL_DEFINED && raw == marker {
            filval
        } else {
            // buf[i] + minval (unsigned) or buf[i] + sminval (signed): the
            // low `bits` bits of the two's-complement sum.
            trunc(raw.wrapping_add(minval))
        };
        wr(e, v);
    }
    // `sign` only selects the C type: t_schar compares the promoted signed
    // value with 2**minbits - 1 (< 128 since minbits < 8), the other signed
    // types compare as unsigned (`(unsigned type)buf[i]`), so every case is
    // the unsigned comparison of the stored bits.
    let _ = (sign, SGN_NONE);
    Ok(())
}

/// `H5Z__scaleoffset_postdecompress_fd` (`H5Z_scaleoffset_postdecompress_3`).
fn post_fd(
    data: &mut [u8],
    size: usize,
    filavail: u32,
    cd: &[u32],
    minbits: u32,
    minval: u64,
    d_val: f64,
) -> Result<(), Hdf5Error> {
    match size {
        4 => {
            // powf((float)10, (float)D_val); D_val is the integer scale factor.
            #[allow(clippy::cast_possible_truncation)]
            let p = powf_10(d_val as i32);
            #[allow(clippy::cast_possible_truncation)]
            let min = f32::from_bits(minval as u32);
            let filval = f32::from_bits(u32::from_le_bytes(filval_bytes(cd, 4)?[..4].try_into().unwrap_or([0; 4])));
            let marker = ((1_u32 << minbits) - 1) as i32;
            for e in data.chunks_exact_mut(4) {
                let iv = i32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                #[allow(clippy::cast_precision_loss)]
                let v = if filavail == FILL_DEFINED && iv == marker {
                    filval
                } else {
                    iv as f32 / p + min
                };
                e.copy_from_slice(&v.to_le_bytes());
            }
        }
        8 => {
            let p = spyres_math::glibc::pow(10.0, d_val);
            let min = f64::from_bits(minval);
            let filval = f64::from_bits(u64::from_le_bytes(filval_bytes(cd, 8)?));
            #[allow(clippy::cast_possible_wrap)]
            let marker = ((1_u64 << minbits) - 1) as i64;
            for e in data.chunks_exact_mut(8) {
                #[allow(clippy::cast_possible_wrap)]
                let iv = rd(e) as i64;
                #[allow(clippy::cast_precision_loss)]
                let v = if filavail == FILL_DEFINED && iv == marker {
                    filval
                } else {
                    iv as f64 / p + min
                };
                e.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => return Err(fmt("cannot find matched integer datatype")),
    }
    Ok(())
}
