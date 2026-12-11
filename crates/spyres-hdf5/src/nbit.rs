// SPDX-License-Identifier: GPL-3.0-or-later
//! The read direction of the `nbit` filter (filter id 5), transcribed from
//! HDF5 1.14.6 `src/H5Znbit.c:915-1316` (`H5Z__filter_nbit` with
//! `H5Z_FLAG_REVERSE`, `H5Z__nbit_decompress` and its helpers). A read past
//! the end of the compressed buffer, which libhdf5 does not check, is an
//! error here.

use crate::io::{fmt, us};
use crate::Hdf5Error;

const ATOMIC: u32 = 1;
const ARRAY: u32 = 2;
const COMPOUND: u32 = 3;
const NOOPTYPE: u32 = 4;
const ORDER_LE: u32 = 0;

#[derive(Clone, Copy)]
struct Atomic {
    size: u32,
    order: u32,
    precision: u32,
    offset: u32,
}

struct St<'a> {
    buf: &'a [u8],
    j: usize,
    buf_len: usize,
}

impl St<'_> {
    fn at(&self) -> Result<u8, Hdf5Error> {
        self.buf
            .get(self.j)
            .copied()
            .ok_or_else(|| fmt("nbit-compressed chunk too short"))
    }

    // H5Znbit.c:989-994
    fn next_byte(&mut self) {
        self.j += 1;
        self.buf_len = 8;
    }
}

fn mask(n: usize) -> u32 {
    // (unsigned)(~((unsigned)(~0) << n)) for n < 32
    if n >= 32 {
        u32::MAX
    } else {
        !(u32::MAX << n)
    }
}

/// `H5Z__filter_nbit` with `H5Z_FLAG_REVERSE` (`H5Znbit.c:915-987`).
pub(crate) fn decompress(buf: &[u8], cd: &[u32], _expect: usize) -> Result<Vec<u8>, Hdf5Error> {
    let p = |i: usize| -> Result<u32, Hdf5Error> {
        cd.get(i).copied().ok_or_else(|| fmt("nbit filter parameters truncated"))
    };
    if cd.len() != us(u64::from(p(0)?))? {
        return Err(fmt("invalid nbit aggression level"));
    }
    if p(1)? != 0 {
        return Ok(buf.to_vec());
    }
    let d_nelmts = us(u64::from(p(2)?))?;
    let size_out = d_nelmts * us(u64::from(p(4)?))?;
    let mut data = vec![0_u8; size_out];
    let mut st = St {
        buf,
        j: 0,
        buf_len: 8,
    };
    // H5Z__nbit_decompress (H5Znbit.c:1252-1316)
    match p(3)? {
        ATOMIC => {
            let a = Atomic {
                size: p(4)?,
                order: p(5)?,
                precision: p(6)?,
                offset: p(7)?,
            };
            check_atomic(&a)?;
            for i in 0..d_nelmts {
                one_atomic(&mut data, i * a.size as usize, &mut st, &a)?;
            }
        }
        ARRAY => {
            let size = us(u64::from(p(4)?))?;
            for i in 0..d_nelmts {
                let mut idx = 4;
                one_array(&mut data, i * size, &mut st, cd, &mut idx)?;
            }
        }
        COMPOUND => {
            let size = us(u64::from(p(4)?))?;
            for i in 0..d_nelmts {
                let mut idx = 4;
                one_compound(&mut data, i * size, &mut st, cd, &mut idx)?;
            }
        }
        _ => return Err(fmt("bad nbit datatype class")),
    }
    Ok(data)
}

fn check_atomic(a: &Atomic) -> Result<(), Hdf5Error> {
    if a.precision > a.size * 8 || a.precision + a.offset > a.size * 8 {
        return Err(fmt("invalid datatype precision/offset"));
    }
    Ok(())
}

fn get(cd: &[u32], idx: &mut usize) -> Result<u32, Hdf5Error> {
    let v = cd
        .get(*idx)
        .copied()
        .ok_or_else(|| fmt("nbit filter parameters truncated"))?;
    *idx += 1;
    Ok(v)
}

// H5Znbit.c:996-1044
#[allow(clippy::too_many_arguments)]
fn one_byte(
    data: &mut [u8],
    data_offset: usize,
    k: usize,
    begin_i: usize,
    end_i: usize,
    st: &mut St<'_>,
    p: &Atomic,
    datatype_len: usize,
) -> Result<(), Hdf5Error> {
    let mut val = st.at()?;
    let mut dat_offset = 0_usize;
    let (prec, off) = (p.precision as usize, p.offset as usize);
    let mut dat_len = if begin_i != end_i {
        if k == begin_i {
            8 - (datatype_len - prec - off) % 8
        } else if k == end_i {
            let l = 8 - off % 8;
            dat_offset = 8 - l;
            l
        } else {
            8
        }
    } else {
        dat_offset = off % 8;
        prec
    };
    let out = data
        .get_mut(data_offset + k)
        .ok_or_else(|| fmt("nbit output index out of range"))?;
    if st.buf_len > dat_len {
        *out = (((u32::from(val) >> (st.buf_len - dat_len)) & mask(dat_len)) << dat_offset) as u8;
        st.buf_len -= dat_len;
    } else {
        *out = (((u32::from(val) & mask(st.buf_len)) << (dat_len - st.buf_len)) << dat_offset) as u8;
        dat_len -= st.buf_len;
        st.next_byte();
        if dat_len == 0 {
            return Ok(());
        }
        val = st.at()?;
        *out |= (((u32::from(val) >> (st.buf_len - dat_len)) & mask(dat_len)) << dat_offset) as u8;
        st.buf_len -= dat_len;
    }
    Ok(())
}

// H5Znbit.c:1046-1071
fn one_nooptype(data: &mut [u8], data_offset: usize, st: &mut St<'_>, size: usize) -> Result<(), Hdf5Error> {
    for i in 0..size {
        let mut val = st.at()?;
        let mut dat_len = 8_usize;
        let out = data
            .get_mut(data_offset + i)
            .ok_or_else(|| fmt("nbit output index out of range"))?;
        *out = ((u32::from(val) & mask(st.buf_len)) << (dat_len - st.buf_len)) as u8;
        dat_len -= st.buf_len;
        st.next_byte();
        if dat_len == 0 {
            continue;
        }
        val = st.at()?;
        *out |= ((u32::from(val) >> (st.buf_len - dat_len)) & mask(dat_len)) as u8;
        st.buf_len -= dat_len;
    }
    Ok(())
}

// H5Znbit.c:1073-1112
fn one_atomic(data: &mut [u8], data_offset: usize, st: &mut St<'_>, p: &Atomic) -> Result<(), Hdf5Error> {
    let datatype_len = p.size as usize * 8;
    let (prec, off) = (p.precision as usize, p.offset as usize);
    if p.order == ORDER_LE {
        let begin_i = if (prec + off) % 8 != 0 {
            (prec + off) / 8
        } else {
            ((prec + off) / 8).wrapping_sub(1)
        };
        let end_i = off / 8;
        let mut k = begin_i as isize;
        while k >= end_i as isize {
            one_byte(data, data_offset, k as usize, begin_i, end_i, st, p, datatype_len)?;
            k -= 1;
        }
    } else {
        let begin_i = (datatype_len - prec - off) / 8;
        let end_i = if off % 8 != 0 {
            (datatype_len - off) / 8
        } else {
            ((datatype_len - off) / 8).wrapping_sub(1)
        };
        // `(int)k <= (int)end_i`: a wrapped end_i is -1 and runs no bytes.
        let mut k = begin_i as isize;
        while k <= end_i as isize {
            one_byte(data, data_offset, k as usize, begin_i, end_i, st, p, datatype_len)?;
            k += 1;
        }
    }
    Ok(())
}

// H5Znbit.c:1114-1179
fn one_array(
    data: &mut [u8],
    data_offset: usize,
    st: &mut St<'_>,
    cd: &[u32],
    idx: &mut usize,
) -> Result<(), Hdf5Error> {
    let total_size = get(cd, idx)?;
    let base_class = get(cd, idx)?;
    match base_class {
        ATOMIC => {
            let a = Atomic {
                size: get(cd, idx)?,
                order: get(cd, idx)?,
                precision: get(cd, idx)?,
                offset: get(cd, idx)?,
            };
            check_atomic(&a)?;
            let n = total_size / a.size;
            for i in 0..n as usize {
                one_atomic(data, data_offset + i * a.size as usize, st, &a)?;
            }
        }
        ARRAY | COMPOUND => {
            let base_size = *cd.get(*idx).ok_or_else(|| fmt("nbit parameters truncated"))?;
            if base_size == 0 {
                return Err(fmt("nbit zero base size"));
            }
            let n = total_size / base_size;
            let begin = *idx;
            for i in 0..n as usize {
                let off = data_offset + i * base_size as usize;
                if base_class == ARRAY {
                    one_array(data, off, st, cd, idx)?;
                } else {
                    one_compound(data, off, st, cd, idx)?;
                }
                *idx = begin;
            }
        }
        NOOPTYPE => {
            *idx += 1;
            one_nooptype(data, data_offset, st, total_size as usize)?;
        }
        _ => return Err(fmt("bad nbit datatype class")),
    }
    Ok(())
}

// H5Znbit.c:1181-1250
fn one_compound(
    data: &mut [u8],
    data_offset: usize,
    st: &mut St<'_>,
    cd: &[u32],
    idx: &mut usize,
) -> Result<(), Hdf5Error> {
    let size = get(cd, idx)?;
    let nmembers = get(cd, idx)?;
    let mut used_size = 0_u32;
    for _ in 0..nmembers {
        let member_offset = get(cd, idx)?;
        let member_class = get(cd, idx)?;
        let member_size = *cd.get(*idx).ok_or_else(|| fmt("nbit parameters truncated"))?;
        let prev = used_size;
        used_size = used_size.wrapping_add(member_size);
        if used_size > size || used_size <= prev || member_offset + member_size > size {
            return Err(fmt("compound member size overflowed compound size"));
        }
        let off = data_offset + member_offset as usize;
        match member_class {
            ATOMIC => {
                *idx += 1;
                let a = Atomic {
                    size: member_size,
                    order: get(cd, idx)?,
                    precision: get(cd, idx)?,
                    offset: get(cd, idx)?,
                };
                check_atomic(&a)?;
                one_atomic(data, off, st, &a)?;
            }
            ARRAY => one_array(data, off, st, cd, idx)?,
            COMPOUND => one_compound(data, off, st, cd, idx)?,
            NOOPTYPE => {
                *idx += 1;
                one_nooptype(data, off, st, member_size as usize)?;
            }
            _ => return Err(fmt("bad nbit datatype class")),
        }
    }
    Ok(())
}
