// SPDX-License-Identifier: GPL-3.0-or-later
//! Version 1 B-trees (III.A.1: group nodes and raw-data chunk nodes), symbol
//! table nodes (III.B) and version 2 B-trees (III.A.2).

use crate::io::{check_sum, fmt, limit_enc_size, us, Image, UNDEF};
use crate::Hdf5Error;

/// A symbol table entry: link name offset in the local heap, object header
/// address and the cached symbol table addresses (cache type 1).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymEntry {
    pub(crate) name_off: u64,
    pub(crate) ohdr: u64,
    /// Local heap offset of a soft link's value (cache type 2).
    pub(crate) soft: Option<u64>,
}

/// The symbol table entries of a version 1 group B-tree, in key order.
pub(crate) fn group_entries(img: &Image, addr: u64) -> Result<Vec<SymEntry>, Hdf5Error> {
    let mut out = Vec::new();
    group_walk(img, addr, &mut out, 0)?;
    Ok(out)
}

fn group_walk(
    img: &Image,
    addr: u64,
    out: &mut Vec<SymEntry>,
    depth: u32,
) -> Result<(), Hdf5Error> {
    if depth > 64 {
        return Err(fmt("HDF5 group B-tree too deep"));
    }
    let mut c = img.cur(addr)?;
    c.sig(b"TREE")?;
    if c.u8()? != 0 {
        return Err(fmt("expected an HDF5 group B-tree node"));
    }
    let level = c.u8()?;
    let used = usize::from(c.u16()?);
    c.addr()?;
    c.addr()?;
    for _ in 0..used {
        c.len()?; // key: heap offset
        let child = c.addr()?;
        if level > 0 {
            group_walk(img, child, out, depth + 1)?;
        } else {
            let mut s = img.cur(child)?;
            s.sig(b"SNOD")?;
            if s.u8()? != 1 {
                return Err(fmt("bad HDF5 symbol table node version"));
            }
            s.skip(1)?;
            let n = usize::from(s.u16()?);
            for _ in 0..n {
                let name_off = s.len()?;
                let ohdr = s.addr()?;
                let cache = s.u32()?;
                s.skip(4)?;
                let scratch = s.take(16)?;
                let soft = (cache == 2).then(|| {
                    u64::from(u32::from_le_bytes([
                        scratch[0], scratch[1], scratch[2], scratch[3],
                    ]))
                });
                out.push(SymEntry {
                    name_off,
                    ohdr,
                    soft,
                });
            }
        }
    }
    Ok(())
}

/// A chunk record of a version 1 raw-data B-tree.
#[derive(Debug, Clone)]
pub(crate) struct ChunkRec {
    pub(crate) size: u64,
    pub(crate) mask: u32,
    /// Element offsets of the chunk origin, one per dataset dimension.
    pub(crate) offsets: Vec<u64>,
    pub(crate) addr: u64,
}

/// The chunks of a version 1 raw-data B-tree with `ndims` dataset
/// dimensions (the stored key has one more, the element-size dimension).
pub(crate) fn chunk_records(
    img: &Image,
    addr: u64,
    ndims: usize,
) -> Result<Vec<ChunkRec>, Hdf5Error> {
    let mut out = Vec::new();
    if addr != UNDEF {
        chunk_walk(img, addr, ndims, &mut out, 0)?;
    }
    Ok(out)
}

fn chunk_walk(
    img: &Image,
    addr: u64,
    ndims: usize,
    out: &mut Vec<ChunkRec>,
    depth: u32,
) -> Result<(), Hdf5Error> {
    if depth > 64 {
        return Err(fmt("HDF5 chunk B-tree too deep"));
    }
    let mut c = img.cur(addr)?;
    c.sig(b"TREE")?;
    if c.u8()? != 1 {
        return Err(fmt("expected an HDF5 raw-data B-tree node"));
    }
    let level = c.u8()?;
    let used = usize::from(c.u16()?);
    c.addr()?;
    c.addr()?;
    for _ in 0..used {
        let size = u64::from(c.u32()?);
        let mask = c.u32()?;
        let mut offsets = Vec::with_capacity(ndims);
        for _ in 0..=ndims {
            offsets.push(c.u64()?);
        }
        offsets.truncate(ndims);
        let child = c.addr()?;
        if level > 0 {
            chunk_walk(img, child, ndims, out, depth + 1)?;
        } else {
            out.push(ChunkRec {
                size,
                mask,
                offsets,
                addr: child,
            });
        }
    }
    Ok(())
}

/// Every record of the version 2 B-tree at `addr`, in key order.
pub(crate) fn v2_records(img: &Image, addr: u64) -> Result<Vec<Vec<u8>>, Hdf5Error> {
    if addr == UNDEF {
        return Ok(Vec::new());
    }
    let mut c = img.cur(addr)?;
    c.sig(b"BTHD")?;
    if c.u8()? != 0 {
        return Err(fmt("bad HDF5 v2 B-tree header version"));
    }
    let _ty = c.u8()?;
    let node_size = u64::from(c.u32()?);
    let rec_size = usize::from(c.u16()?);
    let depth = usize::from(c.u16()?);
    c.skip(2)?;
    let root = c.addr()?;
    let root_nrec = u64::from(c.u16()?);
    let _total = c.len()?;
    check_sum(img.at(addr, c.p + 4)?, "HDF5 v2 B-tree header")?;
    // H5B2__hdr_init: per-depth maximum record counts and field widths.
    const PREFIX: u64 = 10;
    let so = img.so as u64;
    let rs = rec_size as u64;
    let mut max_nrec = vec![(node_size - PREFIX) / rs];
    let mut cum_max = vec![max_nrec[0]];
    let mut cum_size = vec![0_usize];
    let max_nrec_size = limit_enc_size(max_nrec[0]);
    for u in 1..=depth {
        let ptr = so + max_nrec_size as u64 + if u > 1 { cum_size[u - 1] as u64 } else { 0 };
        let m = (node_size - (PREFIX + ptr)) / (rs + ptr);
        max_nrec.push(m);
        let cm = (m + 1) * cum_max[u - 1] + m;
        cum_max.push(cm);
        cum_size.push(limit_enc_size(cm));
    }
    let mut out = Vec::new();
    if root != UNDEF {
        let w = Widths {
            rec_size,
            max_nrec_size,
            cum_size: &cum_size,
        };
        v2_walk(img, root, depth, root_nrec, &w, &mut out)?;
    }
    Ok(out)
}

struct Widths<'a> {
    rec_size: usize,
    max_nrec_size: usize,
    cum_size: &'a [usize],
}

fn v2_walk(
    img: &Image,
    addr: u64,
    depth: usize,
    nrec: u64,
    w: &Widths<'_>,
    out: &mut Vec<Vec<u8>>,
) -> Result<(), Hdf5Error> {
    let n = us(nrec)?;
    let mut c = img.cur(addr)?;
    if depth == 0 {
        c.sig(b"BTLF")?;
        c.skip(2)?;
        for _ in 0..n {
            out.push(c.take(w.rec_size)?.to_vec());
        }
        check_sum(img.at(addr, c.p + 4)?, "HDF5 v2 B-tree leaf")?;
        return Ok(());
    }
    c.sig(b"BTIN")?;
    c.skip(2)?;
    let mut recs = Vec::with_capacity(n);
    for _ in 0..n {
        recs.push(c.take(w.rec_size)?.to_vec());
    }
    let mut children = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        let a = c.addr()?;
        let cn = c.uint(w.max_nrec_size)?;
        if depth > 1 {
            c.uint(w.cum_size[depth - 1])?;
        }
        children.push((a, cn));
    }
    check_sum(img.at(addr, c.p + 4)?, "HDF5 v2 B-tree internal node")?;
    for (i, (a, cn)) in children.into_iter().enumerate() {
        v2_walk(img, a, depth - 1, cn, w, out)?;
        if i < n {
            out.push(recs[i].clone());
        }
    }
    Ok(())
}
