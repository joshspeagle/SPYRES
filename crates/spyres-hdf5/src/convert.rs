// SPDX-License-Identifier: GPL-3.0-or-later
//! Conversion of stored elements to native memory types, as libhdf5 1.14.6
//! does on an x86-64 little-endian host with no conversion exception
//! callback:
//!
//! - same type: copy (`H5T__conv_noop`), byte order only: swap
//!   (`H5T__conv_order`);
//! - "hard" conversions between native integer and IEEE float types
//!   (`H5Tconv_macros.h`, the `_NOEX_CORE` variants): integer overflow
//!   saturates; double to float above `FLT_MAX` gives infinity; float to
//!   integer saturates beyond `(ST)D_MAX`/`(ST)D_MIN` and otherwise uses the
//!   C cast, whose x86-64 result for NaN or an out-of-range value is the
//!   "integer indefinite" `INT_MIN`/`LONG_MIN`; float widening and narrowing
//!   keep NaN payload bits as `cvtss2sd`/`cvtsd2ss` do;
//! - "soft" float conversion for non-native float layouts
//!   (`H5T__conv_f_f`, `H5Tconv_float.c:41-620`), transcribed bit for bit,
//!   including its state that persists between the elements of one
//!   conversion call (`denormalized`, `msize`, `bitno`);
//! - soft integer conversion (`H5T__conv_i_i`): saturating.
//!
//! - soft integer-to-float (`H5T__conv_i_f`): correctly rounded, any
//!   integer width;
//! - soft float-to-integer (`H5T__conv_f_i`), with its small-negative
//!   underflow quirk.

use crate::io::fmt;
use crate::types::{ByteOrder, Datatype};
use crate::Hdf5Error;

/// A native memory type to convert to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Native {
    /// `H5T_NATIVE_DOUBLE`.
    F64,
    /// `H5T_NATIVE_FLOAT`.
    F32,
    /// `H5T_NATIVE_INT`.
    I32,
    /// `H5T_NATIVE_LLONG` / `H5T_NATIVE_INT64`.
    I64,
}

impl Native {
    fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
        }
    }
}

/// Converted values.
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    /// `f64` values.
    F64(Vec<f64>),
    /// `f32` values.
    F32(Vec<f32>),
    /// `i32` values.
    I32(Vec<i32>),
    /// `i64` values.
    I64(Vec<i64>),
}

/// Whether the type is `H5T_NATIVE_FLOAT16` (little-endian IEEE binary16).
/// The MESA SDK's libhdf5 is built with `H5_HAVE__FLOAT16`, so such data
/// takes the hard conversions of `H5Tconv_float.c:1288-1500`.
fn native_half(dt: &Datatype) -> bool {
    matches!(
        *dt,
        Datatype::Float {
            size: 2,
            order: ByteOrder::Le,
            offset: 0,
            precision: 16,
            sign_pos: 15,
            exp_pos: 10,
            exp_size: 5,
            man_pos: 0,
            man_size: 10,
            exp_bias: 15,
            norm: 2,
        }
    )
}

/// A binary16 value widened as GCC widens `_Float16` (libgcc's soft-fp
/// extend): finite values exactly, NaNs quieted with the payload kept in
/// the top fraction bits. Returns `(f64 bits, f32 bits)`.
fn half_widen(h: u16) -> (u64, u32) {
    let sign = h >> 15;
    let e = (h >> 10) & 0x1F;
    let m = h & 0x3FF;
    if e == 0x1F {
        let (q64, q32) = if m == 0 { (0, 0) } else { (1u64 << 51, 1u32 << 22) };
        return (
            (u64::from(sign) << 63) | 0x7FF0_0000_0000_0000 | q64 | (u64::from(m) << 42),
            (u32::from(sign) << 31) | 0x7F80_0000 | q32 | (u32::from(m) << 13),
        );
    }
    // Every finite binary16 value is m * 2^-24 or (1024 + m) * 2^(e-25):
    // exact in f32, so the f64 widening of it is exact too.
    let mag = if e == 0 {
        f32::from(m) * f32::from_bits(0x3380_0000) // 2^-24
    } else {
        f32::from_bits((u32::from(e) + 112) << 23 | u32::from(m) << 13)
    };
    let v = if sign == 1 { -mag } else { mag };
    (f64::from(v).to_bits(), v.to_bits())
}

/// `H5T_CONV_fX` / `H5T_CONV_xX_CORE` (`H5Tconv_macros.h:175-178,
/// 714-718`): a bare C cast `(DT)(_Float16)`. GCC widens to `float` and
/// truncates with `cvttss2si`, which yields the type's minimum for NaN,
/// infinities and out-of-range values.
fn half_to_int(h: u16, bits64: bool) -> i64 {
    let v = f32::from_bits(half_widen(h).1);
    if !v.is_finite() {
        return if bits64 { i64::MIN } else { i64::from(i32::MIN) };
    }
    // |v| <= 65504, so the truncation toward zero is in range for both
    // widths.
    #[allow(clippy::cast_possible_truncation)]
    let t = v as i64;
    t
}

/// Little-endian IEEE float layout of `size` bytes, if the type is one.
fn native_float(dt: &Datatype) -> Option<usize> {
    if let Datatype::Float {
        size,
        order: ByteOrder::Le,
        offset: 0,
        precision,
        sign_pos,
        exp_pos,
        exp_size,
        man_pos: 0,
        man_size,
        exp_bias,
        norm: 2,
    } = *dt
    {
        let ok = match size {
            4 => precision == 32 && sign_pos == 31 && exp_pos == 23 && exp_size == 8 && man_size == 23 && exp_bias == 127,
            8 => precision == 64 && sign_pos == 63 && exp_pos == 52 && exp_size == 11 && man_size == 52 && exp_bias == 1023,
            _ => false,
        };
        if ok {
            return Some(size);
        }
    }
    None
}

/// `cvtss2sd`.
fn f32_to_f64(x: f32) -> f64 {
    if x.is_nan() {
        let b = x.to_bits();
        let sign = u64::from(b >> 31) << 63;
        let frac = u64::from((b & 0x007F_FFFF) | 0x0040_0000);
        f64::from_bits(sign | 0x7FF0_0000_0000_0000 | (frac << 29))
    } else {
        f64::from(x)
    }
}

/// `H5T_CONV_Ff_NOEX_CORE(DOUBLE, FLOAT, ..., -FLT_MAX, FLT_MAX)` with
/// `cvtsd2ss` for the cast.
fn f64_to_f32(x: f64) -> f32 {
    if x > f64::from(f32::MAX) {
        f32::INFINITY
    } else if x < -f64::from(f32::MAX) {
        f32::NEG_INFINITY
    } else if x.is_nan() {
        let b = x.to_bits();
        #[allow(clippy::cast_possible_truncation)]
        let sign = ((b >> 63) as u32) << 31;
        #[allow(clippy::cast_possible_truncation)]
        let frac = ((b >> 29) as u32) & 0x003F_FFFF;
        f32::from_bits(sign | 0x7FC0_0000 | frac)
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let y = x as f32;
        y
    }
}

/// `H5T_CONV_Fx_NOEX_CORE` to a signed integer of `bits` bits from a
/// float of `sprec` significant bits, with the x86-64 cast.
fn float_to_int(x: f64, bits: u32, src_is_f32: bool) -> i64 {
    let max = (1_i128 << (bits - 1)) - 1;
    let min = -(1_i128 << (bits - 1));
    // (ST)(D_MAX): the bound rounded to the source float type.
    #[allow(clippy::cast_precision_loss)]
    let (smax, smin) = if src_is_f32 {
        (f64::from(max as f32), f64::from(min as f32))
    } else {
        (max as f64, min as f64)
    };
    #[allow(clippy::cast_possible_truncation)]
    if x > smax {
        return max as i64;
    }
    #[allow(clippy::cast_possible_truncation)]
    if x < smin {
        return min as i64;
    }
    // (DT)(*S): cvttsd2si/cvttss2si of 32 or 64 bits; narrower C types go
    // through a 32-bit conversion and keep the low bits.
    let conv_bits = if bits <= 32 { 32 } else { 64 };
    let lo = -(1_i128 << (conv_bits - 1));
    let hi = (1_i128 << (conv_bits - 1)) - 1;
    let t = if x.is_nan() {
        lo
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let t = x.trunc() as i128;
        if t < lo || t > hi {
            lo
        } else {
            t
        }
    };
    let m = (1_i128 << bits) - 1;
    let low = t & m;
    #[allow(clippy::cast_possible_truncation)]
    if low > max {
        (low - (1_i128 << bits)) as i64
    } else {
        low as i64
    }
}

fn read_le(e: &[u8]) -> u64 {
    crate::io::le(e)
}

/// An integer element of any size and layout: its sign and magnitude, the
/// magnitude as little-endian bytes.
struct IntVal {
    neg: bool,
    mag: Vec<u8>,
}

impl IntVal {
    /// Index of the highest set bit of the magnitude, or `None` for zero.
    fn msb(&self) -> Option<usize> {
        let k = self.mag.iter().rposition(|&b| b != 0)?;
        Some(8 * k + 7 - self.mag[k].leading_zeros() as usize)
    }

    /// The low 128 bits of the magnitude.
    fn low128(&self) -> u128 {
        self.mag
            .iter()
            .take(16)
            .enumerate()
            .fold(0_u128, |v, (k, &x)| v | (u128::from(x) << (8 * k)))
    }

    /// The value as `i128`, saturated beyond the `i128` range (callers
    /// saturate further to at most 64 bits).
    #[allow(clippy::cast_possible_wrap)]
    fn to_i128(&self) -> i128 {
        match self.msb() {
            None => 0,
            Some(m) if m >= 126 => {
                if self.neg {
                    i128::MIN
                } else {
                    i128::MAX
                }
            }
            Some(_) => {
                let v = self.low128() as i128;
                if self.neg {
                    -v
                } else {
                    v
                }
            }
        }
    }

    /// The correctly rounded value (round to nearest, ties to even; the
    /// result of both `(DT)(*S)` and `H5T__conv_i_f`), as `f64` or `f32`.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn to_float(&self, single: bool) -> f64 {
        let Some(m) = self.msb() else {
            return 0.0;
        };
        // Keep the top 127 bits with a sticky bit for everything below:
        // enough guard bits for a single correct rounding.
        let (top, shift) = if m < 127 {
            (self.low128(), 0)
        } else {
            let shift = m - 126;
            let mut t = 0_u128;
            for k in 0..127 {
                if bget(&self.mag, shift + k) {
                    t |= 1 << k;
                }
            }
            let sticky = (0..shift).any(|k| bget(&self.mag, k));
            ((t << 1) | u128::from(sticky), shift - 1)
        };
        let scale = |x: f64| -> f64 {
            // x * 2^shift, exact up to overflow to infinity.
            let mut y = x;
            let mut left = shift;
            while left > 0 {
                let step = left.min(1000);
                let e = 1023 + step as u64;
                y *= f64::from_bits(e << 52);
                left -= step;
            }
            y
        };
        let v = if single {
            let f = top as f32;
            let mut y = f;
            let mut left = shift;
            while left > 0 {
                let step = left.min(120);
                y *= f32::from_bits((127 + step as u32) << 23);
                left -= step;
            }
            f64::from(y)
        } else {
            scale(top as f64)
        };
        if self.neg {
            -v
        } else {
            v
        }
    }
}

/// The value of an integer element of any layout.
fn int_value(dt: &Datatype, e: &[u8]) -> Result<IntVal, Hdf5Error> {
    let Datatype::Int {
        size,
        order,
        signed,
        offset,
        precision,
        ..
    } = *dt
    else {
        return Err(fmt("not an integer type"));
    };
    let p = usize::from(precision);
    if p == 0 || usize::from(offset) + p > 8 * size {
        return Err(fmt("bad HDF5 integer precision or offset"));
    }
    let mut b = e[..size].to_vec();
    if order == ByteOrder::Be {
        b.reverse();
    }
    let mut mag = vec![0_u8; p.div_ceil(8)];
    bit_copy(&mut mag, 0, &b, usize::from(offset), p);
    let neg = signed && bget(&mag, p - 1);
    if neg {
        // Two's complement magnitude: invert the p bits and add one.
        for k in 0..p {
            let v = bget(&mag, k);
            bput(&mut mag, k, !v);
        }
        let mut k = 0;
        while k < p {
            let v = bget(&mag, k);
            bput(&mut mag, k, !v);
            if !v {
                break;
            }
            k += 1;
        }
    }
    Ok(IntVal { neg, mag })
}

fn saturate(v: i128, bits: u32) -> i64 {
    let max = (1_i128 << (bits - 1)) - 1;
    let min = -(1_i128 << (bits - 1));
    #[allow(clippy::cast_possible_truncation)]
    let r = v.clamp(min, max) as i64;
    r
}

/// Converts `n` stored elements of type `dt` in `raw` to `to`. `calls`
/// lists, for soft conversions, the element index groups that libhdf5
/// converts in one `H5T_convert` call each (state resets between calls);
/// `None` means a single call over all elements.
pub(crate) fn convert(
    dt: &Datatype,
    raw: &[u8],
    n: usize,
    to: Native,
    calls: Option<&[Vec<usize>]>,
) -> Result<Values, Hdf5Error> {
    let es = dt.size();
    if raw.len() < n * es {
        return Err(fmt("element buffer too short"));
    }
    let el = |i: usize| &raw[i * es..(i + 1) * es];
    if native_half(dt) {
        let h = |i: usize| u16::from_le_bytes([el(i)[0], el(i)[1]]);
        return Ok(match to {
            Native::F64 => Values::F64((0..n).map(|i| f64::from_bits(half_widen(h(i)).0)).collect()),
            Native::F32 => Values::F32((0..n).map(|i| f32::from_bits(half_widen(h(i)).1)).collect()),
            #[allow(clippy::cast_possible_truncation)]
            Native::I32 => Values::I32((0..n).map(|i| half_to_int(h(i), false) as i32).collect()),
            Native::I64 => Values::I64((0..n).map(|i| half_to_int(h(i), true)).collect()),
        });
    }
    // A big-endian IEEE float read into the native type of the same size
    // goes through H5T__conv_order (H5Tconv.c): a byte swap that keeps NaN
    // payloads; other sizes take the soft H5T__conv_f_f below.
    if let Datatype::Float {
        order: ByteOrder::Be,
        ..
    } = *dt
    {
        let mut le = dt.clone();
        if let Datatype::Float { order, .. } = &mut le {
            *order = ByteOrder::Le;
        }
        if native_float(&le) == Some(to.size()) {
            let mut swapped = raw[..n * es].to_vec();
            for c in swapped.chunks_mut(es) {
                c.reverse();
            }
            return convert(&le, &swapped, n, to, calls);
        }
    }
    match dt {
        Datatype::Float { .. } => {
            if let Some(sz) = native_float(dt) {
                let get = |i: usize| -> f64 {
                    if sz == 8 {
                        f64::from_bits(read_le(el(i)))
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let f = f32::from_bits(read_le(el(i)) as u32);
                        f32_to_f64(f)
                    }
                };
                return Ok(match to {
                    Native::F64 => Values::F64((0..n).map(get).collect()),
                    Native::F32 => Values::F32(
                        (0..n)
                            .map(|i| {
                                if sz == 4 {
                                    #[allow(clippy::cast_possible_truncation)]
                                    let f = f32::from_bits(read_le(el(i)) as u32);
                                    f
                                } else {
                                    f64_to_f32(get(i))
                                }
                            })
                            .collect(),
                    ),
                    Native::I32 => Values::I32(
                        (0..n)
                            .map(|i| {
                                #[allow(clippy::cast_possible_truncation)]
                                let v = float_to_int(get(i), 32, sz == 4) as i32;
                                v
                            })
                            .collect(),
                    ),
                    Native::I64 => Values::I64((0..n).map(|i| float_to_int(get(i), 64, sz == 4)).collect()),
                });
            }
            match to {
                Native::F64 | Native::F32 => soft_f_f(dt, raw, n, to, calls),
                Native::I32 => Ok(Values::I32(
                    (0..n)
                        .map(|i| {
                            #[allow(clippy::cast_possible_truncation)]
                            soft_f_i(dt, el(i), 32).map(|v| v as i32)
                        })
                        .collect::<Result<_, _>>()?,
                )),
                Native::I64 => Ok(Values::I64(
                    (0..n).map(|i| soft_f_i(dt, el(i), 64)).collect::<Result<_, _>>()?,
                )),
            }
        }
        Datatype::Int { .. } => {
            let ivals: Vec<IntVal> = (0..n).map(|i| int_value(dt, el(i))).collect::<Result<_, _>>()?;
            let vals: Vec<i128> = ivals.iter().map(IntVal::to_i128).collect();
            Ok(match to {
                Native::I32 => Values::I32(
                    vals.iter()
                        .map(|&v| {
                            #[allow(clippy::cast_possible_truncation)]
                            let r = saturate(v, 32) as i32;
                            r
                        })
                        .collect(),
                ),
                Native::I64 => Values::I64(vals.iter().map(|&v| saturate(v, 64)).collect()),
                Native::F64 => Values::F64(ivals.iter().map(|v| v.to_float(false)).collect()),
                #[allow(clippy::cast_possible_truncation)]
                Native::F32 => Values::F32(ivals.iter().map(|v| v.to_float(true) as f32).collect()),
            })
        }
        _ => Err(fmt(format!(
            "no appropriate function for conversion path from {dt:?} to {to:?}"
        ))),
    }
}

// ---- H5Tbit.c helpers (bit 0 is the least significant bit of byte 0) ----

fn bget(b: &[u8], i: usize) -> bool {
    b[i / 8] >> (i % 8) & 1 == 1
}

fn bput(b: &mut [u8], i: usize, v: bool) {
    if v {
        b[i / 8] |= 1 << (i % 8);
    } else {
        b[i / 8] &= !(1 << (i % 8));
    }
}

/// `H5T__bit_copy`.
fn bit_copy(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, size: usize) {
    for k in 0..size {
        let v = bget(src, soff + k);
        bput(dst, doff + k, v);
    }
}

/// `H5T__bit_get_d` (little-endian host).
fn bit_get_d(b: &[u8], off: usize, size: usize) -> u64 {
    let mut v = 0_u64;
    for k in 0..size.min(64) {
        if bget(b, off + k) {
            v |= 1 << k;
        }
    }
    v
}

/// `H5T__bit_set_d`.
fn bit_set_d(b: &mut [u8], off: usize, size: usize, val: u64) {
    for k in 0..size {
        bput(b, off + k, k < 64 && val >> k & 1 == 1);
    }
}

/// `H5T__bit_set`.
fn bit_set(b: &mut [u8], off: usize, size: usize, v: bool) {
    for k in 0..size {
        bput(b, off + k, v);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    Lsb,
    Msb,
}

/// `H5T__bit_find` (`H5Tbit.c:386-483`), transcribed with its byte loops.
#[allow(clippy::cast_possible_wrap)]
fn bit_find(buf: &[u8], offset: usize, size: usize, dir: Dir, value: bool) -> isize {
    let base = offset as isize;
    let mut size = size;
    let mut offset = offset;
    let byte = |i: isize| -> u8 { buf.get(i as usize).copied().unwrap_or(0) };
    match dir {
        Dir::Lsb => {
            let mut idx = (offset / 8) as isize;
            offset %= 8;
            if offset != 0 {
                let mut iu = offset;
                while iu < 8 && size > 0 {
                    if value == ((byte(idx) >> iu) & 1 == 1) {
                        return 8 * idx + iu as isize - base;
                    }
                    iu += 1;
                    size -= 1;
                }
                idx += 1;
            }
            while size >= 8 {
                if (if value { 0x00 } else { 0xff }) != byte(idx) {
                    for i in 0..8 {
                        if value == ((byte(idx) >> i) & 1 == 1) {
                            return 8 * idx + i - base;
                        }
                    }
                }
                size -= 8;
                idx += 1;
            }
            for i in 0..size as isize {
                if value == ((byte(idx) >> i) & 1 == 1) {
                    return 8 * idx + i - base;
                }
            }
        }
        Dir::Msb => {
            if size == 0 {
                return -1;
            }
            let mut idx = ((offset + size - 1) / 8) as isize;
            offset %= 8;
            if size > 8 - offset && (offset + size) % 8 != 0 {
                let mut iu = (offset + size) % 8;
                while iu > 0 {
                    if value == ((byte(idx) >> (iu - 1)) & 1 == 1) {
                        return 8 * idx + (iu - 1) as isize - base;
                    }
                    iu -= 1;
                    size -= 1;
                }
                idx -= 1;
            }
            while size >= 8 {
                if (if value { 0x00 } else { 0xff }) != byte(idx) {
                    for i in (0..8).rev() {
                        if value == ((byte(idx) >> i) & 1 == 1) {
                            return 8 * idx + i - base;
                        }
                    }
                }
                size -= 8;
                idx -= 1;
            }
            if size > 0 {
                let mut iu = offset + size;
                while iu > offset {
                    if value == ((byte(idx) >> (iu - 1)) & 1 == 1) {
                        return 8 * idx + (iu - 1) as isize - base;
                    }
                    iu -= 1;
                }
            }
        }
    }
    -1
}

/// `H5T__bit_inc` (`H5Tbit.c:485-535`).
fn bit_inc(buf: &mut [u8], start: usize, size: usize) -> bool {
    let mut idx = start / 8;
    let mut carry: u32 = 1;
    let mut start = start % 8;
    let mut size = size;
    if start != 0 {
        let mask: u32 = if size + start < 8 {
            (1 << size) - 1
        } else {
            (1 << (8 - start)) - 1
        };
        let mut acc = (u32::from(buf[idx]) >> start) & mask;
        acc += 1;
        carry = acc & (1 << size.min(8 - start));
        buf[idx] &= !((mask << start) as u8);
        buf[idx] |= ((acc & mask) << start) as u8;
        size -= size.min(8 - start);
        start = 0;
        idx += 1;
    }
    let _ = start;
    while carry != 0 && size >= 8 {
        let mut acc = u32::from(buf[idx]);
        acc += 1;
        carry = acc & 0x100;
        buf[idx] = (acc & 0xff) as u8;
        idx += 1;
        size -= 8;
    }
    if carry != 0 && size > 0 {
        let mask: u32 = (1 << size) - 1;
        let mut acc = u32::from(buf[idx]) & mask;
        acc += 1;
        carry = acc & (1 << size);
        buf[idx] &= !(mask as u8);
        buf[idx] |= (acc & mask) as u8;
    }
    carry != 0
}

struct FloatFields {
    size: usize,
    order: ByteOrder,
    sign: usize,
    epos: usize,
    esize: usize,
    mpos: usize,
    msize: usize,
    ebias: u64,
    norm: u8,
}

fn fields(dt: &Datatype) -> Result<FloatFields, Hdf5Error> {
    let Datatype::Float {
        size,
        order,
        sign_pos,
        exp_pos,
        exp_size,
        man_pos,
        man_size,
        exp_bias,
        norm,
        ..
    } = *dt
    else {
        return Err(fmt("not a float type"));
    };
    Ok(FloatFields {
        size,
        order,
        sign: usize::from(sign_pos),
        epos: usize::from(exp_pos),
        esize: usize::from(exp_size),
        mpos: usize::from(man_pos),
        msize: usize::from(man_size),
        ebias: u64::from(exp_bias),
        norm,
    })
}

const NORM_IMPLIED: u8 = 2;
const NORM_NONE: u8 = 0;

/// `H5T__conv_f_f` from a non-native float type to native IEEE.
#[allow(clippy::too_many_lines, clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn soft_f_f(
    dt: &Datatype,
    raw: &[u8],
    n: usize,
    to: Native,
    calls: Option<&[Vec<usize>]>,
) -> Result<Values, Hdf5Error> {
    let src = fields(dt)?;
    let dst = match to {
        Native::F64 => FloatFields {
            size: 8,
            order: ByteOrder::Le,
            sign: 63,
            epos: 52,
            esize: 11,
            mpos: 0,
            msize: 52,
            ebias: 1023,
            norm: NORM_IMPLIED,
        },
        _ => FloatFields {
            size: 4,
            order: ByteOrder::Le,
            sign: 31,
            epos: 23,
            esize: 8,
            mpos: 0,
            msize: 23,
            ebias: 127,
            norm: NORM_IMPLIED,
        },
    };
    if src.norm != NORM_IMPLIED && src.norm != NORM_NONE {
        // The error H5T__conv_f_f itself raises (H5Tconv_float.c).
        return Err(fmt("normalization method not implemented yet"));
    }
    let ds = to.size();
    let mut out = vec![0_u8; n * ds];
    let expo_max: i64 = (1_i64 << dst.esize) - 1;
    let all: Vec<usize>;
    let groups: &[Vec<usize>] = if let Some(c) = calls {
        c
    } else {
        all = (0..n).collect();
        std::slice::from_ref(&all)
    };
    for group in groups {
        // Function-scope state of one H5T__conv_f_f call.
        let mut bitno: isize = 0;
        let mut msize: usize = 0;
        let mut carry = false;
        let mut denormalized = false;
        for &e in group {
            let mut s = raw[e * src.size..(e + 1) * src.size].to_vec();
            let mut d = vec![0_u8; ds];
            if src.order == ByteOrder::Be {
                s.reverse();
            } else if src.order == ByteOrder::Vax {
                let t = src.size;
                let mut i = 0;
                while i < t {
                    s.swap(i, (t - 2) - i);
                    s.swap(i + 1, (t - 1) - i);
                    i += 4;
                }
            }
            let sign = bit_get_d(&s, src.sign, 1);
            let _ = sign;
            'elem: {
                if bit_find(&s, src.mpos, src.msize, Dir::Lsb, true) < 0 {
                    if bit_find(&s, src.epos, src.esize, Dir::Lsb, true) < 0 {
                        bit_copy(&mut d, dst.sign, &s, src.sign, 1);
                        bit_set(&mut d, dst.epos, dst.esize, false);
                        bit_set(&mut d, dst.mpos, dst.msize, false);
                        break 'elem;
                    } else if bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0 {
                        bit_copy(&mut d, dst.sign, &s, src.sign, 1);
                        bit_set(&mut d, dst.epos, dst.esize, true);
                        bit_set(&mut d, dst.mpos, dst.msize, false);
                        break 'elem;
                    }
                } else if src.norm == NORM_NONE
                    && bit_find(&s, src.mpos, src.msize - 1, Dir::Lsb, true) < 0
                    && bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0
                {
                    bit_copy(&mut d, dst.sign, &s, src.sign, 1);
                    bit_set(&mut d, dst.epos, dst.esize, true);
                    bit_set(&mut d, dst.mpos, dst.msize, false);
                    break 'elem;
                } else if bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0 {
                    // NaN: all significand bits set.
                    bit_copy(&mut d, dst.sign, &s, src.sign, 1);
                    bit_set(&mut d, dst.epos, dst.esize, true);
                    bit_set(&mut d, dst.mpos, dst.msize, true);
                    break 'elem;
                }
                let mut expo = bit_get_d(&s, src.epos, src.esize) as i64;
                if expo == 0 {
                    denormalized = true;
                }
                let mut implied: u64 = 1;
                let mpos = src.mpos;
                let mut mrsh: usize = 0;
                if expo == 0 || src.norm == NORM_NONE {
                    bitno = bit_find(&s, src.mpos, src.msize, Dir::Msb, true);
                    if bitno > 0 {
                        msize = bitno as usize;
                    } else if bitno == 0 {
                        msize = 1;
                        bit_set(&mut s, src.mpos, 1, false);
                    }
                } else {
                    msize = src.msize;
                }
                bit_copy(&mut d, dst.sign, &s, src.sign, 1);
                if expo == 0 || src.norm == NORM_NONE {
                    if bitno < 0 {
                        return Err(fmt("soft float conversion without a mantissa bit"));
                    }
                    expo -= ((src.ebias - 1) + (src.msize as u64 - bitno as u64)) as i64;
                } else {
                    expo -= src.ebias as i64;
                }
                expo += dst.ebias as i64;
                if expo < -(dst.msize as i64) {
                    expo = 0;
                    bit_set(&mut d, dst.mpos, dst.msize, false);
                    msize = 0;
                } else if expo <= 0 {
                    mrsh += (1 - expo) as usize;
                    expo = 0;
                    denormalized = true;
                } else if expo >= expo_max {
                    expo = expo_max;
                    bit_set(&mut d, dst.mpos, dst.msize, false);
                    msize = 0;
                }
                if msize > 0 && mrsh <= dst.msize && mrsh + msize > dst.msize {
                    bitno = (mrsh + msize - dst.msize) as isize;
                    let b = bitno as usize;
                    if bit_get_d(&s, (mpos + b) - 1, 1) != 0 && !denormalized {
                        if bit_find(&s, mpos + b, msize - b, Dir::Lsb, false) >= 0 || expo < expo_max - 1 {
                            carry = bit_inc(&mut s, mpos + b - 1, 1 + msize - b);
                            if carry {
                                implied = 2;
                            }
                        }
                    } else if bit_get_d(&s, (mpos + b) - 1, 1) != 0 && denormalized {
                        bit_inc(&mut s, mpos + b - 1, 1 + msize - b);
                    }
                } else {
                    carry = false;
                }
                if mrsh > dst.msize + 1 {
                    bit_set(&mut d, dst.mpos, dst.msize, false);
                } else if mrsh == dst.msize + 1 {
                    bit_set(&mut d, dst.mpos + 1, dst.msize - 1, false);
                    bit_set(&mut d, dst.mpos, 1, true);
                } else if mrsh == dst.msize {
                    bit_set(&mut d, dst.mpos, dst.msize, false);
                    bit_set_d(&mut d, dst.mpos, dst.msize.min(2), implied);
                } else {
                    if mrsh > 0 {
                        bit_set(&mut d, dst.mpos + dst.msize - mrsh, mrsh, false);
                        bit_set_d(&mut d, dst.mpos + dst.msize - mrsh, 2, implied);
                    }
                    if mrsh + msize >= dst.msize {
                        let from = mpos + msize + mrsh - dst.msize;
                        let s2 = s.clone();
                        bit_copy(&mut d, dst.mpos, &s2, from, dst.msize - mrsh);
                    } else {
                        let s2 = s.clone();
                        bit_copy(&mut d, dst.mpos + dst.msize - (mrsh + msize), &s2, mpos, msize);
                        bit_set(&mut d, dst.mpos, dst.msize - (mrsh + msize), false);
                    }
                }
                if carry {
                    expo += 1;
                    if expo >= expo_max {
                        expo = expo_max;
                        bit_set(&mut d, dst.mpos, dst.msize, false);
                    }
                }
                carry = false;
                bit_set_d(&mut d, dst.epos, dst.esize, expo as u64);
            }
            out[e * ds..(e + 1) * ds].copy_from_slice(&d);
        }
    }
    Ok(match to {
        Native::F64 => Values::F64(
            out.chunks_exact(8)
                .map(|c| f64::from_bits(read_le(c)))
                .collect(),
        ),
        _ => Values::F32(
            out.chunks_exact(4)
                .map(|c| {
                    #[allow(clippy::cast_possible_truncation)]
                    let f = f32::from_bits(read_le(c) as u32);
                    f
                })
                .collect(),
        ),
    })
}

/// `H5T__conv_f_i` (`H5Tconv_float.c:634-1286`) from a non-native float
/// type to a native signed integer of `bits` bits, with no conversion
/// exception callback (`hdf5io_t` sets none).
///
/// Zero and NaN give 0, infinities saturate, and finite values truncate
/// toward zero and saturate. As upstream, a negative value whose integer
/// part is shifted below bit -1 (magnitude under 0.5) takes the underflow
/// branch and gives the most negative value, while a magnitude in
/// `[0.5, 1)` gives 0 (`new_msb_pos == -1`).
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn soft_f_i(dt: &Datatype, e: &[u8], bits: u32) -> Result<i64, Hdf5Error> {
    let src = fields(dt)?;
    let Datatype::Float { precision, .. } = *dt else {
        return Err(fmt("not a float type"));
    };
    let prec = usize::from(precision);
    let (min, max) = if bits == 64 {
        (i64::MIN, i64::MAX)
    } else {
        (-(1_i64 << (bits - 1)), (1_i64 << (bits - 1)) - 1)
    };
    let mut s = e[..src.size].to_vec();
    if src.order == ByteOrder::Be {
        s.reverse();
    } else if src.order == ByteOrder::Vax {
        let t = src.size;
        let mut i = 0;
        while i < t {
            s.swap(i, (t - 2) - i);
            s.swap(i + 1, (t - 1) - i);
            i += 4;
        }
    }
    let sign = bit_get_d(&s, src.sign, 1) != 0;
    if bit_find(&s, src.mpos, src.msize, Dir::Lsb, true) < 0 {
        if bit_find(&s, src.epos, src.esize, Dir::Lsb, true) < 0 {
            return Ok(0);
        } else if bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0 {
            return Ok(if sign { min } else { max });
        }
    } else if src.norm == NORM_NONE
        && bit_find(&s, src.mpos, src.msize - 1, Dir::Lsb, true) < 0
        && bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0
    {
        return Ok(if sign { min } else { max });
    } else if bit_find(&s, src.epos, src.esize, Dir::Lsb, false) < 0 {
        return Ok(0);
    }
    let mut expo = bit_get_d(&s, src.epos, src.esize) as i64;
    if expo == 0 || src.norm == NORM_NONE {
        expo -= src.ebias as i64 - 1;
    } else if src.norm == NORM_IMPLIED {
        expo -= src.ebias as i64;
    } else {
        return Err(fmt("normalization method not implemented yet"));
    }
    // int_buf: the significand at bit 0, with the implied bit at `msize`.
    let implied = src.norm == NORM_IMPLIED;
    let mbit = |j: usize| -> bool {
        if j < src.msize {
            bget(&s, src.mpos + j)
        } else {
            j == src.msize && implied
        }
    };
    let Some(msb_pos_s) = (0..prec).rev().find(|&j| mbit(j)) else {
        return Ok(0);
    };
    let shift_val = expo - src.msize as i64;
    let new_msb_pos = msb_pos_s as i64 + shift_val;
    if new_msb_pos == -1 {
        return Ok(0);
    }
    let dprec = i64::from(bits);
    // The integer part: bit k of the shifted buffer is significand bit
    // k - shift_val.
    let int_part = || -> i64 {
        let mut v = 0_i64;
        for k in 0..=new_msb_pos {
            let j = k - shift_val;
            if j >= 0 && mbit(j as usize) {
                v |= 1_i64 << k;
            }
        }
        v
    };
    Ok(if sign {
        if new_msb_pos >= 0 && new_msb_pos < dprec - 1 {
            -int_part()
        } else {
            min
        }
    } else if new_msb_pos >= dprec - 1 {
        max
    } else if new_msb_pos >= 0 {
        int_part()
    } else {
        0
    })
}
