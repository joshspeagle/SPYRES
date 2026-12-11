// SPDX-License-Identifier: GPL-3.0-or-later
//! The filter pipeline message (IV.A.2.l) and the read direction of the
//! predefined filters: `deflate` (1), `shuffle` (2), `fletcher32` (3),
//! `nbit` (5) and `scaleoffset` (6): the filters registered in the HDF5
//! 1.14.6 library of the MESA SDK, which is built without szip
//! (`H5_HAVE_FILTER_SZIP` undefined in its `H5pubconf.h`). Any other filter,
//! szip included, fails the read as `H5Z_pipeline` does when no plugin
//! provides it: "required filter ... is not registered" (`H5Z.c`).

use crate::io::{fmt, us, Cur};
use crate::Hdf5Error;

/// One filter of a pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Filter {
    pub(crate) id: u16,
    pub(crate) flags: u16,
    pub(crate) cd: Vec<u32>,
    /// The optional filter name stored in the message.
    pub(crate) name: Option<String>,
}

/// A filter pipeline, in the order the filters were applied on write.
pub(crate) type Pipeline = Vec<Filter>;

/// Decodes a filter pipeline message.
pub(crate) fn decode_pipeline(c: &mut Cur<'_>) -> Result<Pipeline, Hdf5Error> {
    let version = c.u8()?;
    let n = usize::from(c.u8()?);
    if version == 1 {
        c.skip(6)?;
    } else if version != 2 {
        return Err(fmt("bad HDF5 filter pipeline version"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = c.u16()?;
        let name_len = if version == 1 || id >= 256 {
            usize::from(c.u16()?)
        } else {
            0
        };
        let flags = c.u16()?;
        let ncd = usize::from(c.u16()?);
        let mut name = None;
        if name_len > 0 {
            let raw = c.take(name_len)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            name = Some(String::from_utf8_lossy(&raw[..end]).into_owned());
            if version == 1 {
                c.skip((8 - name_len % 8) % 8)?;
            }
        }
        let mut cd = Vec::with_capacity(ncd);
        for _ in 0..ncd {
            cd.push(c.u32()?);
        }
        if version == 1 && ncd % 2 == 1 {
            c.skip(4)?;
        }
        out.push(Filter {
            id,
            flags,
            cd,
            name,
        });
    }
    Ok(out)
}

/// Reverses the pipeline on `buf` (filters whose bit is set in `mask` were
/// skipped on write). `expect` is the unfiltered size when known (0 if not).
pub(crate) fn apply_pipeline(
    p: &Pipeline,
    mask: u32,
    mut buf: Vec<u8>,
    expect: usize,
) -> Result<Vec<u8>, Hdf5Error> {
    for (i, f) in p.iter().enumerate().rev() {
        if i < 32 && mask & (1 << i) != 0 {
            continue;
        }
        buf = match f.id {
            1 => crate::inflate::zlib_decompress(&buf, expect)?,
            2 => unshuffle(&buf, f)?,
            3 => fletcher32_check(buf)?,
            5 => crate::nbit::decompress(&buf, &f.cd, expect)?,
            6 => crate::scaleoffset::decompress(&buf, &f.cd, expect)?,
            _ => {
                return Err(fmt(match &f.name {
                    Some(n) => format!("required filter '{n}' is not registered"),
                    None => "required filter (name unavailable) is not registered".to_string(),
                }))
            }
        };
    }
    Ok(buf)
}

fn unshuffle(buf: &[u8], f: &Filter) -> Result<Vec<u8>, Hdf5Error> {
    let size = us(u64::from(
        *f.cd.first().ok_or_else(|| fmt("shuffle filter without element size"))?,
    ))?;
    let n = buf.len().checked_div(size).unwrap_or(0);
    if size <= 1 || n <= 1 {
        return Ok(buf.to_vec());
    }
    let mut out = vec![0_u8; buf.len()];
    for j in 0..size {
        for i in 0..n {
            out[i * size + j] = buf[j * n + i];
        }
    }
    let done = n * size;
    out[done..].copy_from_slice(&buf[done..]);
    Ok(out)
}

/// `H5_checksum_fletcher32`.
fn fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let words = data.len() / 2;
    let mut k = 0;
    let mut left = words;
    while left > 0 {
        let t = left.min(360);
        left -= t;
        for _ in 0..t {
            sum1 += (u32::from(data[k]) << 8) | u32::from(data[k + 1]);
            k += 2;
            sum2 += sum1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    if data.len() % 2 == 1 {
        sum1 += u32::from(data[k]) << 8;
        sum2 += sum1;
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    (sum2 << 16) | sum1
}

fn fletcher32_check(mut buf: Vec<u8>) -> Result<Vec<u8>, Hdf5Error> {
    if buf.len() < 4 {
        return Err(fmt("fletcher32 chunk too short"));
    }
    let n = buf.len() - 4;
    let s = &buf[n..];
    let stored = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
    let sum = fletcher32(&buf[..n]);
    let b = sum.to_le_bytes();
    let reversed = u32::from_le_bytes([b[1], b[0], b[3], b[2]]);
    if stored != sum && stored != reversed {
        return Err(fmt("HDF5 fletcher32 checksum mismatch"));
    }
    buf.truncate(n);
    Ok(buf)
}
