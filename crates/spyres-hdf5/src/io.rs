// SPDX-License-Identifier: GPL-3.0-or-later
//! Byte-level access to an HDF5 file image: little-endian fields, the
//! superblock's "size of offsets" and "size of lengths", the base address,
//! signatures and the Jenkins `lookup3` checksum of version 2 structures.

use crate::Hdf5Error;

/// The undefined address (all bits set in "size of offsets" bytes).
pub(crate) const UNDEF: u64 = u64::MAX;

/// A whole HDF5 file in memory plus the field widths its superblock declares.
#[derive(Debug)]
pub(crate) struct Image {
    pub(crate) bytes: Vec<u8>,
    /// Size of offsets (addresses), bytes.
    pub(crate) so: usize,
    /// Size of lengths, bytes.
    pub(crate) sl: usize,
    /// Base address: every stored address is relative to it.
    pub(crate) base: u64,
}

/// A forward cursor over a byte slice.
#[derive(Debug, Clone)]
pub(crate) struct Cur<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) p: usize,
    so: usize,
    sl: usize,
}

pub(crate) fn fmt(msg: impl Into<String>) -> Hdf5Error {
    Hdf5Error::Format(msg.into())
}

pub(crate) fn unsupported(msg: impl Into<String>) -> Hdf5Error {
    Hdf5Error::Unsupported(msg.into())
}

/// Little-endian unsigned integer of `b.len()` (at most 8) bytes.
pub(crate) fn le(b: &[u8]) -> u64 {
    b.iter()
        .enumerate()
        .fold(0_u64, |v, (k, &x)| v | (u64::from(x) << (8 * k)))
}

/// Usize from a file value.
pub(crate) fn us(v: u64) -> Result<usize, Hdf5Error> {
    usize::try_from(v).map_err(|_| fmt("HDF5 value does not fit in usize"))
}

impl<'a> Cur<'a> {
    pub(crate) fn new(b: &'a [u8], so: usize, sl: usize) -> Self {
        Self { b, p: 0, so, sl }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], Hdf5Error> {
        let s = self
            .b
            .get(self.p..self.p.checked_add(n).ok_or_else(|| fmt("overflow"))?)
            .ok_or_else(|| fmt("HDF5 structure truncated"))?;
        self.p += n;
        Ok(s)
    }

    pub(crate) fn skip(&mut self, n: usize) -> Result<(), Hdf5Error> {
        self.take(n).map(|_| ())
    }

    pub(crate) fn uint(&mut self, n: usize) -> Result<u64, Hdf5Error> {
        if n > 8 {
            // Wider fields (never seen for counts) must fit in 64 bits.
            let s = self.take(n)?;
            if s[8..].iter().any(|&x| x != 0) {
                return Err(fmt("HDF5 field wider than 64 bits"));
            }
            return Ok(le(&s[..8]));
        }
        Ok(le(self.take(n)?))
    }

    pub(crate) fn u8(&mut self) -> Result<u8, Hdf5Error> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, Hdf5Error> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, Hdf5Error> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, Hdf5Error> {
        self.uint(8)
    }

    /// An address field (`H5F_addr_decode_len`): all-ones is [`UNDEF`];
    /// otherwise the low eight bytes (wider fields lose their high bytes,
    /// as in a release build of libhdf5).
    pub(crate) fn addr(&mut self) -> Result<u64, Hdf5Error> {
        let s = self.take(self.so)?;
        if s.iter().all(|&b| b == 0xff) {
            return Ok(UNDEF);
        }
        Ok(le(&s[..s.len().min(8)]))
    }

    /// A length field (`H5F_DECODE_LENGTH_LEN`): the low eight bytes.
    pub(crate) fn len(&mut self) -> Result<u64, Hdf5Error> {
        let s = self.take(self.sl)?;
        Ok(le(&s[..s.len().min(8)]))
    }

    pub(crate) fn so(&self) -> usize {
        self.so
    }

    pub(crate) fn sl(&self) -> usize {
        self.sl
    }

    pub(crate) fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }

    pub(crate) fn sig(&mut self, s: &[u8; 4]) -> Result<(), Hdf5Error> {
        if self.take(4)? != s {
            return Err(fmt(format!(
                "expected HDF5 signature {}",
                String::from_utf8_lossy(s)
            )));
        }
        Ok(())
    }

    /// A NUL-terminated string starting here (the NUL is consumed).
    pub(crate) fn cstr(&mut self) -> Result<Vec<u8>, Hdf5Error> {
        let rest = &self.b[self.p.min(self.b.len())..];
        let n = rest
            .iter()
            .position(|&c| c == 0)
            .ok_or_else(|| fmt("unterminated HDF5 string"))?;
        let s = rest[..n].to_vec();
        self.p += n + 1;
        Ok(s)
    }
}

impl Image {
    /// The bytes `[addr, addr + n)` of the file, `addr` relative to the base.
    pub(crate) fn at(&self, addr: u64, n: usize) -> Result<&[u8], Hdf5Error> {
        if addr == UNDEF {
            return Err(fmt("read at the undefined HDF5 address"));
        }
        let a = us(addr.checked_add(self.base).ok_or_else(|| fmt("overflow"))?)?;
        self.bytes
            .get(a..a.checked_add(n).ok_or_else(|| fmt("overflow"))?)
            .ok_or_else(|| fmt("HDF5 address past end of file"))
    }

    /// A cursor from `addr` to the end of the file.
    pub(crate) fn cur(&self, addr: u64) -> Result<Cur<'_>, Hdf5Error> {
        if addr == UNDEF {
            return Err(fmt("read at the undefined HDF5 address"));
        }
        let a = us(addr.checked_add(self.base).ok_or_else(|| fmt("overflow"))?)?;
        let b = self
            .bytes
            .get(a..)
            .ok_or_else(|| fmt("HDF5 address past end of file"))?;
        Ok(Cur::new(b, self.so, self.sl))
    }

    /// A cursor over `[addr, addr + n)`.
    pub(crate) fn cur_n(&self, addr: u64, n: usize) -> Result<Cur<'_>, Hdf5Error> {
        Ok(Cur::new(self.at(addr, n)?, self.so, self.sl))
    }

    /// A cursor over an in-memory buffer with this file's field widths.
    pub(crate) fn cur_of<'b>(&self, b: &'b [u8]) -> Cur<'b> {
        Cur::new(b, self.so, self.sl)
    }
}

/// Jenkins `lookup3` `hashlittle` with initial value 0, the checksum of
/// every version 2 metadata structure (HDF5 specification, appendix C;
/// `H5_checksum_lookup3`).
pub(crate) fn lookup3(k: &[u8], initval: u32) -> u32 {
    fn rot(x: u32, k: u32) -> u32 {
        x.rotate_left(k)
    }
    let mut a: u32 = 0xdead_beef_u32
        .wrapping_add(u32::try_from(k.len()).unwrap_or(u32::MAX))
        .wrapping_add(initval);
    let mut b = a;
    let mut c = a;
    let mut rest = k;
    let w = |s: &[u8]| -> u32 {
        let mut v = 0_u32;
        for (i, &x) in s.iter().enumerate() {
            v |= u32::from(x) << (8 * i);
        }
        v
    };
    while rest.len() > 12 {
        a = a.wrapping_add(w(&rest[0..4]));
        b = b.wrapping_add(w(&rest[4..8]));
        c = c.wrapping_add(w(&rest[8..12]));
        // mix(a, b, c)
        a = a.wrapping_sub(c);
        a ^= rot(c, 4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a);
        b ^= rot(a, 6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b);
        c ^= rot(b, 8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c);
        a ^= rot(c, 16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a);
        b ^= rot(a, 19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b);
        c ^= rot(b, 4);
        b = b.wrapping_add(a);
        rest = &rest[12..];
    }
    if rest.is_empty() {
        return c;
    }
    let n = rest.len();
    a = a.wrapping_add(w(&rest[0..n.min(4)]));
    if n > 4 {
        b = b.wrapping_add(w(&rest[4..n.min(8)]));
    }
    if n > 8 {
        c = c.wrapping_add(w(&rest[8..n]));
    }
    // final(a, b, c)
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c = c.wrapping_sub(rot(b, 24));
    c
}

/// Checks the trailing 4-byte `lookup3` checksum of `block`.
pub(crate) fn check_sum(block: &[u8], what: &str) -> Result<(), Hdf5Error> {
    if block.len() < 4 {
        return Err(fmt(format!("{what} too short for a checksum")));
    }
    let (data, sum) = block.split_at(block.len() - 4);
    let stored = u32::from_le_bytes([sum[0], sum[1], sum[2], sum[3]]);
    if lookup3(data, 0) != stored {
        return Err(fmt(format!("{what} checksum mismatch")));
    }
    Ok(())
}

/// Bytes needed to encode `v` (`H5VM_limit_enc_size`: `log2(v) / 8 + 1`).
pub(crate) fn limit_enc_size(v: u64) -> usize {
    let log2 = if v == 0 { 0 } else { v.ilog2() };
    (log2 / 8 + 1) as usize
}

/// `floor(log2(v))` for `v > 0`, 0 for 0 (`H5VM_log2_gen`).
pub(crate) fn log2_gen(v: u64) -> u32 {
    if v == 0 {
        0
    } else {
        v.ilog2()
    }
}
