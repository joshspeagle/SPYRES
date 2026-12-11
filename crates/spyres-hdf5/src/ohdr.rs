// SPDX-License-Identifier: GPL-3.0-or-later
//! Object headers, version 1 and version 2 (specification IV.A.1), with
//! continuation blocks followed in order.

use crate::io::{check_sum, fmt, us, Image};
use crate::Hdf5Error;

/// Message types used by the reader.
pub(crate) mod mt {
    pub(crate) const NIL: u16 = 0x00;
    pub(crate) const DATASPACE: u16 = 0x01;
    pub(crate) const LINK_INFO: u16 = 0x02;
    pub(crate) const DATATYPE: u16 = 0x03;
    pub(crate) const FILL_OLD: u16 = 0x04;
    pub(crate) const FILL: u16 = 0x05;
    pub(crate) const LINK: u16 = 0x06;
    pub(crate) const EXTERNAL: u16 = 0x07;
    pub(crate) const LAYOUT: u16 = 0x08;
    pub(crate) const FILTERS: u16 = 0x0B;
    pub(crate) const ATTRIBUTE: u16 = 0x0C;
    pub(crate) const CONTINUATION: u16 = 0x10;
    pub(crate) const SYMBOL_TABLE: u16 = 0x11;
    pub(crate) const ATTR_INFO: u16 = 0x15;
}

/// One header message: type, flags and a copy of its body.
#[derive(Debug, Clone)]
pub(crate) struct Msg {
    pub(crate) ty: u16,
    pub(crate) flags: u8,
    pub(crate) data: Vec<u8>,
}

impl Msg {
    /// Bit 1 of the flags: the body is a shared-message reference.
    pub(crate) fn is_shared(&self) -> bool {
        self.flags & 0x02 != 0
    }
}

/// Reads every message of the object header at `addr`, in storage order,
/// excluding NIL and continuation messages.
pub(crate) fn read(img: &Image, addr: u64) -> Result<Vec<Msg>, Hdf5Error> {
    let head = img.at(addr, 4)?;
    if head == b"OHDR" {
        read_v2(img, addr)
    } else if head[0] == 1 {
        read_v1(img, addr)
    } else {
        Err(fmt("unknown HDF5 object header version"))
    }
}

fn read_v1(img: &Image, addr: u64) -> Result<Vec<Msg>, Hdf5Error> {
    let mut c = img.cur_n(addr, 16)?;
    c.skip(2)?;
    let n_msgs = usize::from(c.u16()?);
    let _refcount = c.u32()?;
    let size = u64::from(c.u32()?);
    let mut blocks = vec![(addr + 16, size)];
    let mut out = Vec::new();
    let mut seen = 0_usize;
    let mut bi = 0;
    while bi < blocks.len() {
        let (start, len) = blocks[bi];
        let mut c = img.cur_n(start, us(len)?)?;
        while c.remaining() >= 8 && seen < n_msgs {
            let ty = c.u16()?;
            let sz = usize::from(c.u16()?);
            let flags = c.u8()?;
            c.skip(3)?;
            let data = c.take(sz)?.to_vec();
            seen += 1;
            if ty == mt::CONTINUATION {
                let mut d = img.cur_of(&data);
                let a = d.addr()?;
                let l = d.len()?;
                blocks.push((a, l));
            } else if ty != mt::NIL {
                out.push(Msg { ty, flags, data });
            }
        }
        bi += 1;
    }
    Ok(out)
}

fn read_v2(img: &Image, addr: u64) -> Result<Vec<Msg>, Hdf5Error> {
    let mut c = img.cur(addr)?;
    c.sig(b"OHDR")?;
    if c.u8()? != 2 {
        return Err(fmt("bad HDF5 version 2 object header version"));
    }
    let flags = c.u8()?;
    if flags & 0x20 != 0 {
        c.skip(16)?; // access, modification, change, birth times
    }
    if flags & 0x10 != 0 {
        c.skip(4)?; // max compact / min dense attributes
    }
    let size_w = 1_usize << (flags & 0x03);
    let chunk0 = us(c.uint(size_w)?)?;
    let prefix = c.p;
    let creation_order = flags & 0x04 != 0;
    let whole = img.at(addr, prefix + chunk0 + 4)?;
    check_sum(whole, "HDF5 object header")?;
    let mut blocks: Vec<Vec<u8>> = vec![whole[prefix..prefix + chunk0].to_vec()];
    let mut out = Vec::new();
    let mut bi = 0;
    while bi < blocks.len() {
        let block = blocks[bi].clone();
        let mut c = img.cur_of(&block);
        let hdr = if creation_order { 6 } else { 4 };
        while c.remaining() >= hdr {
            let ty = u16::from(c.u8()?);
            let sz = usize::from(c.u16()?);
            let mflags = c.u8()?;
            if creation_order {
                c.skip(2)?;
            }
            let data = c.take(sz)?.to_vec();
            if ty == mt::CONTINUATION {
                let mut d = img.cur_of(&data);
                let a = d.addr()?;
                let l = us(d.len()?)?;
                let cb = img.at(a, l)?;
                if &cb[..4] != b"OCHK" {
                    return Err(fmt("bad HDF5 object header continuation"));
                }
                check_sum(cb, "HDF5 object header continuation")?;
                blocks.push(cb[4..l - 4].to_vec());
            } else if ty != mt::NIL {
                out.push(Msg {
                    ty,
                    flags: mflags,
                    data,
                });
            }
        }
        bi += 1;
    }
    Ok(out)
}
