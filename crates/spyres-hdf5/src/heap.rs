// SPDX-License-Identifier: GPL-3.0-or-later
//! Local heaps (III.D), global heap collections (III.E) and fractal heaps
//! (III.G) of the HDF5 file format.

use crate::filters::{apply_pipeline, Pipeline};
use crate::io::{check_sum, fmt, limit_enc_size, log2_gen, us, Image, UNDEF};
use crate::Hdf5Error;

/// The data segment address of the local heap at `addr`.
pub(crate) fn local_heap_data(img: &Image, addr: u64) -> Result<u64, Hdf5Error> {
    let mut c = img.cur(addr)?;
    c.sig(b"HEAP")?;
    if c.u8()? != 0 {
        return Err(fmt("bad HDF5 local heap version"));
    }
    c.skip(3)?;
    let _size = c.len()?;
    let _free = c.len()?;
    c.addr()
}

/// The NUL-terminated string at `offset` in a local heap data segment.
pub(crate) fn local_heap_str(
    img: &Image,
    data: u64,
    offset: u64,
) -> Result<Vec<u8>, Hdf5Error> {
    img.cur(data + offset)?.cstr()
}

/// The bytes of object `index` of the global heap collection at `addr`.
pub(crate) fn global_heap_object(
    img: &Image,
    addr: u64,
    index: u32,
) -> Result<Vec<u8>, Hdf5Error> {
    let mut c = img.cur(addr)?;
    c.sig(b"GCOL")?;
    if c.u8()? != 1 {
        return Err(fmt("bad HDF5 global heap version"));
    }
    c.skip(3)?;
    let size = us(c.len()?)?;
    let mut c = img.cur_n(addr, size)?;
    c.skip(8 + c.sl())?;
    while c.remaining() >= 8 + c.sl() {
        let idx = c.u16()?;
        let _refs = c.u16()?;
        c.skip(4)?;
        let osize = us(c.len()?)?;
        if idx == 0 {
            break; // free space runs to the end of the collection
        }
        let data = c.take(osize)?;
        c.skip((8 - osize % 8) % 8).ok();
        if u32::from(idx) == index {
            return Ok(data.to_vec());
        }
    }
    Err(fmt("HDF5 global heap object not found"))
}

/// A fractal heap header (`FRHP`).
#[derive(Debug, Clone)]
pub(crate) struct FractalHeap {
    addr: u64,
    id_len: usize,
    pipeline: Option<Pipeline>,
    checksum_direct: bool,
    huge_btree: u64,
    width: u64,
    start_block: u64,
    max_direct: u64,
    max_heap_bits: u32,
    root: u64,
    root_rows: u64,
    root_filtered_size: u64,
    root_filter_mask: u32,
    off_size: usize,
    len_size: usize,
}

impl FractalHeap {
    pub(crate) fn open(img: &Image, addr: u64) -> Result<Self, Hdf5Error> {
        let mut c = img.cur(addr)?;
        c.sig(b"FRHP")?;
        if c.u8()? != 0 {
            return Err(fmt("bad HDF5 fractal heap version"));
        }
        let id_len = usize::from(c.u16()?);
        let filter_len = usize::from(c.u16()?);
        let flags = c.u8()?;
        let max_man = u64::from(c.u32()?);
        let _next_huge = c.len()?;
        let huge_btree = c.addr()?;
        let _free = c.len()?;
        let _fsm = c.addr()?;
        let _man_space = c.len()?;
        let _man_alloc = c.len()?;
        let _iter = c.len()?;
        let _n_man = c.len()?;
        let _huge_size = c.len()?;
        let _n_huge = c.len()?;
        let _tiny_size = c.len()?;
        let _n_tiny = c.len()?;
        let width = u64::from(c.u16()?);
        let start_block = c.len()?;
        let max_direct = c.len()?;
        let max_heap_bits = u32::from(c.u16()?);
        let _start_rows = c.u16()?;
        let root = c.addr()?;
        let root_rows = u64::from(c.u16()?);
        let (mut root_filtered_size, mut root_filter_mask, mut pipeline) = (0, 0, None);
        if filter_len > 0 {
            root_filtered_size = c.len()?;
            root_filter_mask = c.u32()?;
            let body = c.take(filter_len)?;
            pipeline = Some(crate::filters::decode_pipeline(&mut img.cur_of(body))?);
        }
        let end = c.p + 4;
        check_sum(img.at(addr, end)?, "HDF5 fractal heap header")?;
        let off_size = (max_heap_bits as usize).div_ceil(8);
        let len_size = limit_enc_size(max_direct.min(max_man));
        Ok(Self {
            addr,
            id_len,
            pipeline,
            checksum_direct: flags & 0x02 != 0,
            huge_btree,
            width,
            start_block,
            max_direct,
            max_heap_bits,
            root,
            root_rows,
            root_filtered_size,
            root_filter_mask,
            off_size,
            len_size,
        })
    }

    fn row_size(&self, row: u64) -> u64 {
        if row == 0 {
            self.start_block
        } else {
            self.start_block << (row - 1)
        }
    }

    fn max_direct_rows(&self) -> u64 {
        u64::from(log2_gen(self.max_direct)) - u64::from(log2_gen(self.start_block)) + 2
    }

    /// The bytes of the object with heap ID `id`.
    pub(crate) fn get(&self, img: &Image, id: &[u8]) -> Result<Vec<u8>, Hdf5Error> {
        let kind = (id[0] >> 4) & 0x03;
        if id[0] >> 6 != 0 {
            return Err(fmt("bad HDF5 fractal heap ID version"));
        }
        match kind {
            0 => {
                let mut c = img.cur_of(&id[1..]);
                let off = c.uint(self.off_size)?;
                let len = us(c.uint(self.len_size)?)?;
                self.managed(img, off, len)
            }
            1 => self.huge(img, id),
            2 => {
                // Tiny: length - 1 in the low nibble (and a second byte when
                // the ID is longer than 18 bytes).
                if self.id_len <= 18 {
                    let n = usize::from(id[0] & 0x0F) + 1;
                    Ok(id.get(1..1 + n).ok_or_else(|| fmt("bad tiny heap ID"))?.to_vec())
                } else {
                    let n = (usize::from(id[0] & 0x0F) << 8 | usize::from(id[1])) + 1;
                    Ok(id.get(2..2 + n).ok_or_else(|| fmt("bad tiny heap ID"))?.to_vec())
                }
            }
            _ => Err(fmt("reserved HDF5 fractal heap ID type")),
        }
    }

    fn huge(&self, img: &Image, id: &[u8]) -> Result<Vec<u8>, Hdf5Error> {
        let so = img.so;
        let sl = img.sl;
        // Directly accessed huge objects when the ID can hold address and
        // length (plus filter mask and memory size when filtered).
        let direct = if self.pipeline.is_some() {
            self.id_len > so + sl + 4 + sl
        } else {
            self.id_len > so + sl
        };
        let mut c = img.cur_of(&id[1..]);
        let (addr, len, mask) = if direct {
            let a = c.addr()?;
            let l = c.len()?;
            let m = if self.pipeline.is_some() { c.u32()? } else { 0 };
            (a, l, m)
        } else {
            let key = c.len()?;
            let recs = crate::btree::v2_records(img, self.huge_btree)?;
            let mut found = None;
            for r in recs {
                let mut rc = img.cur_of(&r);
                let a = rc.addr()?;
                let l = rc.len()?;
                let (m, k) = if self.pipeline.is_some() {
                    let m = rc.u32()?;
                    let _mem = rc.len()?;
                    (m, rc.len()?)
                } else {
                    (0, rc.len()?)
                };
                if k == key {
                    found = Some((a, l, m));
                    break;
                }
            }
            found.ok_or_else(|| fmt("HDF5 huge heap object not found"))?
        };
        let raw = img.at(addr, us(len)?)?.to_vec();
        match &self.pipeline {
            Some(p) => apply_pipeline(p, mask, raw, 0),
            None => Ok(raw),
        }
    }

    fn direct_block(
        &self,
        img: &Image,
        addr: u64,
        size: u64,
        filtered: Option<(u64, u32)>,
    ) -> Result<Vec<u8>, Hdf5Error> {
        let block = match (&self.pipeline, filtered) {
            (Some(p), Some((fsize, mask))) => {
                let raw = img.at(addr, us(fsize)?)?.to_vec();
                apply_pipeline(p, mask, raw, us(size)?)?
            }
            _ => img.at(addr, us(size)?)?.to_vec(),
        };
        let mut c = img.cur_of(&block);
        c.sig(b"FHDB")?;
        if c.u8()? != 0 {
            return Err(fmt("bad HDF5 fractal heap direct block version"));
        }
        if c.addr()? != self.addr {
            return Err(fmt("HDF5 direct block points at another heap"));
        }
        if self.checksum_direct {
            let hdr = 5 + img.so + self.off_size;
            let stored = &block[hdr..hdr + 4];
            let mut copy = block.clone();
            copy[hdr..hdr + 4].fill(0);
            let sum = crate::io::lookup3(&copy, 0);
            if sum.to_le_bytes() != stored {
                return Err(fmt("HDF5 fractal heap direct block checksum mismatch"));
            }
        }
        Ok(block)
    }

    fn managed(&self, img: &Image, off: u64, len: usize) -> Result<Vec<u8>, Hdf5Error> {
        if self.root == UNDEF {
            return Err(fmt("empty HDF5 fractal heap"));
        }
        if self.max_heap_bits < 64 && off >> self.max_heap_bits != 0 {
            return Err(fmt("HDF5 fractal heap offset out of range"));
        }
        if self.root_rows == 0 {
            let filt = self
                .pipeline
                .as_ref()
                .map(|_| (self.root_filtered_size, self.root_filter_mask));
            let b = self.direct_block(img, self.root, self.start_block, filt)?;
            let o = us(off)?;
            return Ok(b.get(o..o + len).ok_or_else(|| fmt("bad heap object"))?.to_vec());
        }
        self.in_indirect(img, self.root, self.root_rows, 0, off, len)
    }

    fn in_indirect(
        &self,
        img: &Image,
        addr: u64,
        nrows: u64,
        base: u64,
        off: u64,
        len: usize,
    ) -> Result<Vec<u8>, Hdf5Error> {
        let mut c = img.cur(addr)?;
        c.sig(b"FHIB")?;
        if c.u8()? != 0 {
            return Err(fmt("bad HDF5 fractal heap indirect block version"));
        }
        c.addr()?;
        let block_off = c.uint(self.off_size)?;
        if block_off != base {
            return Err(fmt("HDF5 indirect block offset mismatch"));
        }
        let direct_rows = nrows.min(self.max_direct_rows());
        let mut pos = base;
        for row in 0..nrows {
            let size = self.row_size(row);
            for _col in 0..self.width {
                if row < direct_rows {
                    let child = c.addr()?;
                    let filt = if self.pipeline.is_some() {
                        Some((c.len()?, c.u32()?))
                    } else {
                        None
                    };
                    if off >= pos && off < pos + size {
                        if child == UNDEF {
                            return Err(fmt("HDF5 heap object in an unallocated block"));
                        }
                        let b = self.direct_block(img, child, size, filt)?;
                        let o = us(off - pos)?;
                        return Ok(b.get(o..o + len).ok_or_else(|| fmt("bad heap object"))?.to_vec());
                    }
                } else {
                    let child = c.addr()?;
                    if off >= pos && off < pos + size {
                        let child_rows = u64::from(log2_gen(size))
                            - u64::from(log2_gen(self.start_block * self.width))
                            + 1;
                        return self.in_indirect(img, child, child_rows, pos, off, len);
                    }
                }
                pos += size;
            }
        }
        // Managed objects always lie inside the root block (H5HF__man_dblock_locate).
        Err(fmt("fractal heap object offset beyond the heap space"))
    }
}
