// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal pure-Rust HDF5 binary fixture constructors for coverage tests.

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]

use std::path::PathBuf;

pub const UNDEF: u64 = u64::MAX;

pub mod mt {
    pub const NIL: u16 = 0x00;
    pub const DATASPACE: u16 = 0x01;
    pub const LINK_INFO: u16 = 0x02;
    pub const DATATYPE: u16 = 0x03;
    pub const FILL_OLD: u16 = 0x04;
    pub const FILL: u16 = 0x05;
    pub const LINK: u16 = 0x06;
    pub const EXTERNAL: u16 = 0x07;
    pub const LAYOUT: u16 = 0x08;
    pub const FILTERS: u16 = 0x0B;
    pub const ATTRIBUTE: u16 = 0x0C;
    pub const CONTINUATION: u16 = 0x10;
    pub const SYMBOL_TABLE: u16 = 0x11;
    pub const ATTR_INFO: u16 = 0x15;
    pub const SOHM_INFO: u16 = 0x0F;
}

/// Jenkins `lookup3` (`H5_checksum_lookup3`) matching `spyres_hdf5::io::lookup3`.
pub fn lookup3(k: &[u8], initval: u32) -> u32 {
    fn rot(x: u32, r: u32) -> u32 {
        x.rotate_left(r)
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

pub fn with_checksum(mut body: Vec<u8>) -> Vec<u8> {
    let sum = lookup3(&body, 0);
    body.extend_from_slice(&sum.to_le_bytes());
    body
}

pub fn fletcher32(data: &[u8]) -> u32 {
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

pub fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for chunk in bytes.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Encode raw bytes into a valid zlib stream using a single stored DEFLATE block.
pub fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    assert!(u16::try_from(raw.len()).is_ok());
    let len = raw.len() as u16;
    let nlen = !len;
    let mut out = vec![0x78, 0x01, 0x01]; // CMF=0x78, FLG=0x01, BFINAL=1|BTYPE=0
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(raw);
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

pub struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    pub fn push_bits(&mut self, val: u32, n: u8) {
        for i in 0..n {
            if (val >> i) & 1 != 0 {
                self.cur |= 1 << self.bits;
            }
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    /// Push Huffman canonical code MSB-first.
    pub fn push_code(&mut self, code: u32, len: u8) {
        for i in (0..len).rev() {
            self.push_bits((code >> i) & 1, 1);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Simple HDF5 file builder using 8-byte offsets and 8-byte lengths.
pub struct H5Builder {
    pub data: Vec<u8>,
    pub base: u64,
}

impl H5Builder {
    pub fn new_v2_placeholder(user_block: usize) -> Self {
        let data = vec![0_u8; user_block + 48];
        Self {
            data,
            base: user_block as u64,
        }
    }

    /// Relative address (from `self.base`) where the next append will land.
    pub fn pos(&self) -> u64 {
        (self.data.len() as u64) - self.base
    }

    pub fn append(&mut self, bytes: &[u8]) -> u64 {
        let addr = self.pos();
        self.data.extend_from_slice(bytes);
        addr
    }

    pub fn finish_v2(mut self, version: u8, root: u64, ext: u64, base_header: u64) -> Vec<u8> {
        let off = self.base as usize;
        let eof = self.data.len() as u64;
        let mut sb = Vec::with_capacity(48);
        sb.extend_from_slice(b"\x89HDF\r\n\x1a\n");
        sb.push(version);
        sb.push(8); // so
        sb.push(8); // sl
        sb.push(0); // flags
        sb.extend_from_slice(&base_header.to_le_bytes());
        sb.extend_from_slice(&ext.to_le_bytes());
        sb.extend_from_slice(&eof.to_le_bytes());
        sb.extend_from_slice(&root.to_le_bytes());
        let sum = lookup3(&sb, 0);
        sb.extend_from_slice(&sum.to_le_bytes());
        self.data[off..off + 48].copy_from_slice(&sb);
        self.data
    }

    pub fn add_ohdr_v2(&mut self, msgs: &[(u16, u8, Vec<u8>)]) -> u64 {
        self.add_ohdr_v2_opts(msgs, false, false, false)
    }

    pub fn add_ohdr_v2_opts(
        &mut self,
        msgs: &[(u16, u8, Vec<u8>)],
        creation_order: bool,
        with_times: bool,
        with_attr_counts: bool,
    ) -> u64 {
        let mut payload = Vec::new();
        for (ty, mf, body) in msgs {
            payload.push(*ty as u8);
            payload.extend_from_slice(&(body.len() as u16).to_le_bytes());
            payload.push(*mf);
            if creation_order {
                payload.extend_from_slice(&0_u16.to_le_bytes());
            }
            payload.extend_from_slice(body);
        }
        let mut flags = 2_u8; // 4-byte chunk0 size
        if creation_order {
            flags |= 0x04;
        }
        if with_attr_counts {
            flags |= 0x10;
        }
        if with_times {
            flags |= 0x20;
        }
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"OHDR");
        hdr.push(2);
        hdr.push(flags);
        if with_times {
            hdr.extend_from_slice(&[0_u8; 16]);
        }
        if with_attr_counts {
            hdr.extend_from_slice(&[0_u8; 4]);
        }
        hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&payload);
        self.append(&with_checksum(hdr))
    }

    pub fn add_group(&mut self, links: &[Vec<u8>], attrs: &[Vec<u8>]) -> u64 {
        let mut msgs = Vec::new();
        let mut linfo = Vec::new();
        linfo.push(0);
        linfo.push(0);
        linfo.extend_from_slice(&UNDEF.to_le_bytes());
        linfo.extend_from_slice(&UNDEF.to_le_bytes());
        msgs.push((mt::LINK_INFO, 0, linfo));
        for l in links {
            msgs.push((mt::LINK, 0, l.clone()));
        }
        for a in attrs {
            msgs.push((mt::ATTRIBUTE, 0, a.clone()));
        }
        self.add_ohdr_v2(&msgs)
    }
}

pub fn dt_int(size: usize, be: bool, signed: bool, offset: u16, precision: u16, bitfield: bool) -> Vec<u8> {
    let class = if bitfield { 4_u8 } else { 0_u8 };
    let mut f0 = u8::from(be);
    if signed {
        f0 |= 0x08;
    }
    let mut b = vec![(1 << 4) | class, f0, 0, 0];
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b.extend_from_slice(&offset.to_le_bytes());
    b.extend_from_slice(&precision.to_le_bytes());
    b
}

#[allow(clippy::too_many_arguments)]
pub fn dt_float_le(size: usize, sign: u8, epos: u8, esize: u8, mpos: u8, msize: u8, bias: u32, norm: u8) -> Vec<u8> {
    dt_float(size, 0, sign, epos, esize, mpos, msize, bias, norm)
}

#[allow(clippy::too_many_arguments)]
pub fn dt_float(
    size: usize,
    order_flags: u8,
    sign: u8,
    epos: u8,
    esize: u8,
    mpos: u8,
    msize: u8,
    bias: u32,
    norm: u8,
) -> Vec<u8> {
    let f0 = (order_flags & 0x41) | ((norm & 3) << 4);
    let mut b = vec![(1 << 4) | 1, f0, sign, 0];
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b.extend_from_slice(&0_u16.to_le_bytes()); // offset
    b.extend_from_slice(&((size * 8) as u16).to_le_bytes()); // precision
    b.push(epos);
    b.push(esize);
    b.push(mpos);
    b.push(msize);
    b.extend_from_slice(&bias.to_le_bytes());
    b
}

pub fn dt_f64_le() -> Vec<u8> {
    dt_float_le(8, 63, 52, 11, 0, 52, 1023, 2)
}

pub fn dt_f32_le() -> Vec<u8> {
    dt_float_le(4, 31, 23, 8, 0, 23, 127, 2)
}

pub fn dt_f16_le() -> Vec<u8> {
    dt_float_le(2, 15, 10, 5, 0, 10, 15, 2)
}

pub fn dt_string(size: usize, pad: u8, cset: u8) -> Vec<u8> {
    let f0 = (cset << 4) | (pad & 0x0F);
    let mut b = vec![(1 << 4) | 3, f0, 0, 0];
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b
}

pub fn dt_vlen_str(pad: u8, cset: u8) -> Vec<u8> {
    let f0 = ((pad & 0x0F) << 4) | 1;
    let mut b = vec![(1 << 4) | 9, f0, cset & 0x0F, 0];
    b.extend_from_slice(&16_u32.to_le_bytes()); // 4 len + 8 addr + 4 idx
    b.extend_from_slice(&dt_int(1, false, false, 0, 8, false));
    b
}

pub fn ds_scalar() -> Vec<u8> {
    vec![2, 0, 0, 0]
}

pub fn ds_null() -> Vec<u8> {
    vec![2, 0, 0, 2]
}

pub fn ds_simple(dims: &[u64], max_dims: Option<&[u64]>) -> Vec<u8> {
    let mut b = vec![2, dims.len() as u8, u8::from(max_dims.is_some()), 1];
    for &d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    if let Some(md) = max_dims {
        for &d in md {
            b.extend_from_slice(&d.to_le_bytes());
        }
    }
    b
}

pub fn layout_compact(raw: &[u8]) -> Vec<u8> {
    let mut b = vec![4, 0];
    b.extend_from_slice(&(raw.len() as u16).to_le_bytes());
    b.extend_from_slice(raw);
    b
}

pub fn layout_contiguous(addr: u64, size: u64) -> Vec<u8> {
    let mut b = vec![4, 1];
    b.extend_from_slice(&addr.to_le_bytes());
    b.extend_from_slice(&size.to_le_bytes());
    b
}

pub fn layout_chunked_single(cdims: &[u64], elem_size: u64, addr: u64, filtered: Option<(u64, u32)>, unfiltered_edges: bool) -> Vec<u8> {
    let mut flags = u8::from(unfiltered_edges);
    if filtered.is_some() {
        flags |= 0x02;
    }
    let mut b = vec![4, 2, flags, (cdims.len() + 1) as u8, 8];
    for &d in cdims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&elem_size.to_le_bytes());
    b.push(1); // single-chunk index
    if let Some((fsize, mask)) = filtered {
        b.extend_from_slice(&fsize.to_le_bytes());
        b.extend_from_slice(&mask.to_le_bytes());
    }
    b.extend_from_slice(&addr.to_le_bytes());
    b
}

pub fn filter_pipeline_v2(filters: &[(u16, u16, &[u32], Option<&str>)]) -> Vec<u8> {
    let mut b = vec![2, filters.len() as u8];
    for &(id, flags, cd, name) in filters {
        b.extend_from_slice(&id.to_le_bytes());
        if id >= 256 {
            let nlen = name.map_or(0, |s| s.len() + 1);
            b.extend_from_slice(&(nlen as u16).to_le_bytes());
        }
        b.extend_from_slice(&flags.to_le_bytes());
        b.extend_from_slice(&(cd.len() as u16).to_le_bytes());
        if id >= 256 {
            if let Some(s) = name {
                b.extend_from_slice(s.as_bytes());
                b.push(0);
            }
        }
        for &v in cd {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b
}

pub fn attr_msg(name: &str, dt: &[u8], ds: &[u8], raw: &[u8]) -> Vec<u8> {
    let nbytes = [name.as_bytes(), &[0]].concat();
    let mut b = vec![2, 0];
    b.extend_from_slice(&(nbytes.len() as u16).to_le_bytes());
    b.extend_from_slice(&(dt.len() as u16).to_le_bytes());
    b.extend_from_slice(&(ds.len() as u16).to_le_bytes());
    b.extend_from_slice(&nbytes);
    b.extend_from_slice(dt);
    b.extend_from_slice(ds);
    b.extend_from_slice(raw);
    b
}

pub fn link_hard(name: &str, addr: u64) -> Vec<u8> {
    let mut b = vec![1, 0, name.len() as u8];
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&addr.to_le_bytes());
    b
}

pub fn link_soft(name: &str, target: &str) -> Vec<u8> {
    let mut b = vec![1, 0x08, 1, name.len() as u8];
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&(target.len() as u16).to_le_bytes());
    b.extend_from_slice(target.as_bytes());
    b
}

pub fn link_external(name: &str, file: &str, obj: &str, vf_byte: u8) -> Vec<u8> {
    let mut body = vec![vf_byte];
    body.extend_from_slice(file.as_bytes());
    body.push(0);
    body.extend_from_slice(obj.as_bytes());
    body.push(0);
    let mut b = vec![1, 0x08, 64, name.len() as u8];
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&(body.len() as u16).to_le_bytes());
    b.extend_from_slice(&body);
    b
}

pub fn add_single_attr_dataset(
    h5: &mut H5Builder,
    dt: &[u8],
    ds: &[u8],
    raw: &[u8],
) -> u64 {
    let a = attr_msg("val", dt, ds, raw);
    h5.add_group(&[], &[a])
}

pub struct TempDirGuard {
    pub path: PathBuf,
}

impl TempDirGuard {
    pub fn new(prefix: &str) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!(
            "spyres_hdf5_{prefix}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self { path: p }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
