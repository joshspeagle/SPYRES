// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed array (VIII.A) and extensible array (VIII.B) chunk indices.
//! Element layout and paging follow libhdf5 1.14.6 `H5FAcache.c`,
//! `H5FAdblock.c:105-140`, `H5FA.c:340-370`, `H5EAhdr.c:169-219`,
//! `H5EAiblock.c:110-116`, `H5EAsblock.c:105-147`, `H5EAdblock.c:100-120`
//! and `H5EA.c:306-560`.

use crate::io::{fmt, log2_gen, us, Cur, Image, UNDEF};
use crate::layout::sum_ok;
use crate::Hdf5Error;

/// One index element: chunk address, stored size and filter mask (size and
/// mask are zero for unfiltered indices); `None` if never written.
pub(crate) type Elem = Option<(u64, u64, u32)>;

fn decode_elem(c: &mut Cur<'_>, client: u8, elsize: usize) -> Result<Elem, Hdf5Error> {
    let start = c.p;
    let a = c.addr()?;
    let (size, mask) = if client == 1 {
        let w = elsize
            .checked_sub(c.so() + 4)
            .ok_or_else(|| fmt("bad filtered chunk index element size"))?;
        (c.uint(w)?, c.u32()?)
    } else {
        (0, 0)
    };
    c.p = start + elsize;
    Ok(if a == UNDEF { None } else { Some((a, size, mask)) })
}

/// `H5VM_bit_get`: most significant bit first.
fn bit(b: &[u8], i: usize) -> bool {
    b.get(i / 8).is_some_and(|x| x & (0x80 >> (i % 8)) != 0)
}

/// All elements of the fixed array whose header is at `addr`.
pub(crate) fn fixed_array(img: &Image, addr: u64) -> Result<Vec<Elem>, Hdf5Error> {
    if addr == UNDEF {
        return Ok(Vec::new());
    }
    let mut c = img.cur(addr)?;
    c.sig(b"FAHD")?;
    if c.u8()? != 0 {
        return Err(fmt("bad HDF5 fixed array header version"));
    }
    let client = c.u8()?;
    let elsize = usize::from(c.u8()?);
    let page_bits = u32::from(c.u8()?);
    let nelmts = us(c.len()?)?;
    let dblk = c.addr()?;
    sum_ok(img.at(addr, c.p + 4)?, "HDF5 fixed array header")?;
    let mut out = vec![None; nelmts];
    if dblk == UNDEF {
        return Ok(out);
    }
    let page_n = 1_usize << page_bits;
    let mut c = img.cur(dblk)?;
    c.sig(b"FADB")?;
    c.skip(2)?;
    c.addr()?;
    if nelmts > page_n {
        let npages = nelmts.div_ceil(page_n);
        let init = c.take(npages.div_ceil(8))?.to_vec();
        let prefix = c.p + 4;
        sum_ok(img.at(dblk, prefix)?, "HDF5 fixed array data block")?;
        let page_size = page_n * elsize + 4;
        for p in 0..npages {
            if !bit(&init, p) {
                continue;
            }
            let n = if p + 1 == npages && nelmts % page_n != 0 {
                nelmts % page_n
            } else {
                page_n
            };
            let pa = dblk + (prefix + p * page_size) as u64;
            let block = img.at(pa, n * elsize + 4)?;
            sum_ok(block, "HDF5 fixed array data block page")?;
            let mut pc = img.cur_of(block);
            for k in 0..n {
                out[p * page_n + k] = decode_elem(&mut pc, client, elsize)?;
            }
        }
    } else {
        for e in &mut out {
            *e = decode_elem(&mut c, client, elsize)?;
        }
        sum_ok(img.at(dblk, c.p + 4)?, "HDF5 fixed array data block")?;
    }
    Ok(out)
}

struct EaHdr {
    client: u8,
    elsize: usize,
    idx_blk_elmts: usize,
    dblk_min: u64,
    sblk_min_ptrs: u64,
    page_n: u64,
    arr_off: usize,
    nsblks: usize,
    max_index: u64,
}

impl EaHdr {
    /// (ndblks, dblk_nelmts, start_idx, start_dblk) of super block `u`
    /// (`H5EAhdr.c:194-205`).
    fn sblk(&self, u: usize) -> (u64, u64, u64, u64) {
        let mut start_idx = 0;
        let mut start_dblk = 0;
        for k in 0..=u {
            let nd = 1_u64 << (k / 2);
            let ne = (1_u64 << ((k + 1) / 2)) * self.dblk_min;
            if k == u {
                return (nd, ne, start_idx, start_dblk);
            }
            start_idx += nd * ne;
            start_dblk += nd;
        }
        unreachable!()
    }
}

/// Reads a non-paged data block of `n` elements, or a paged one through
/// `page_init` (bits from the owning super block, offset `init_off`).
fn ea_dblock(
    img: &Image,
    h: &EaHdr,
    addr: u64,
    n: u64,
    page_init: Option<(&[u8], usize)>,
    out: &mut Vec<Elem>,
) -> Result<(), Hdf5Error> {
    let start = out.len();
    let n_us = us(n)?;
    if addr == UNDEF {
        // Never written: only the elements below max_idx_set matter.
        let left = us(h.max_index)?.saturating_sub(start);
        out.resize(start + n_us.min(left), None);
        return Ok(());
    }
    out.resize(start + n_us, None);
    let mut c = img.cur(addr)?;
    c.sig(b"EADB")?;
    c.skip(2)?;
    c.addr()?;
    c.skip(h.arr_off)?;
    if n > h.page_n {
        let prefix = c.p + 4;
        sum_ok(img.at(addr, prefix)?, "HDF5 extensible array data block")?;
        let npages = us(n / h.page_n)?;
        let pn = us(h.page_n)?;
        let page_size = pn * h.elsize + 4;
        let (init, off) = page_init.ok_or_else(|| fmt("paged data block without page bits"))?;
        for p in 0..npages {
            if !bit(init, off + p) {
                continue;
            }
            let pa = addr + (prefix + p * page_size) as u64;
            let block = img.at(pa, page_size)?;
            sum_ok(block, "HDF5 extensible array data block page")?;
            let mut pc = img.cur_of(block);
            for k in 0..pn {
                out[start + p * pn + k] = decode_elem(&mut pc, h.client, h.elsize)?;
            }
        }
    } else {
        for k in 0..n_us {
            out[start + k] = decode_elem(&mut c, h.client, h.elsize)?;
        }
        sum_ok(img.at(addr, c.p + 4)?, "HDF5 extensible array data block")?;
    }
    Ok(())
}

/// The elements `0..max_idx_set` of the extensible array at `addr`.
pub(crate) fn extensible_array(img: &Image, addr: u64) -> Result<Vec<Elem>, Hdf5Error> {
    if addr == UNDEF {
        return Ok(Vec::new());
    }
    let mut c = img.cur(addr)?;
    c.sig(b"EAHD")?;
    if c.u8()? != 0 {
        return Err(fmt("bad HDF5 extensible array header version"));
    }
    let client = c.u8()?;
    let elsize = usize::from(c.u8()?);
    let max_bits = u32::from(c.u8()?);
    let idx_blk_elmts = usize::from(c.u8()?);
    let dblk_min = u64::from(c.u8()?);
    let sblk_min_ptrs = u64::from(c.u8()?);
    let page_bits = u32::from(c.u8()?);
    for _ in 0..4 {
        c.len()?;
    }
    let max_index = c.len()?;
    let _nelmts = c.len()?;
    let iblk = c.addr()?;
    sum_ok(img.at(addr, c.p + 4)?, "HDF5 extensible array header")?;
    if dblk_min == 0 || sblk_min_ptrs == 0 {
        return Err(fmt("bad HDF5 extensible array parameters"));
    }
    let h = EaHdr {
        client,
        elsize,
        idx_blk_elmts,
        dblk_min,
        sblk_min_ptrs,
        page_n: 1_u64 << page_bits,
        arr_off: (max_bits as usize).div_ceil(8),
        nsblks: 1 + (max_bits - log2_gen(dblk_min)) as usize,
        max_index,
    };
    let mut out: Vec<Elem> = Vec::new();
    if iblk == UNDEF {
        return Ok(out);
    }
    let iblk_nsblks = 2 * log2_gen(h.sblk_min_ptrs) as usize;
    let ndblk_addrs = us(2 * (h.sblk_min_ptrs - 1))?;
    let nsblk_addrs = h.nsblks.saturating_sub(iblk_nsblks);
    let mut c = img.cur(iblk)?;
    c.sig(b"EAIB")?;
    c.skip(2)?;
    c.addr()?;
    for _ in 0..h.idx_blk_elmts {
        out.push(decode_elem(&mut c, h.client, h.elsize)?);
    }
    let mut dblk_addrs = Vec::with_capacity(ndblk_addrs);
    for _ in 0..ndblk_addrs {
        dblk_addrs.push(c.addr()?);
    }
    let mut sblk_addrs = Vec::with_capacity(nsblk_addrs);
    for _ in 0..nsblk_addrs {
        sblk_addrs.push(c.addr()?);
    }
    sum_ok(img.at(iblk, c.p + 4)?, "HDF5 extensible array index block")?;
    // Data blocks addressed from the index block (super blocks below
    // `iblk_nsblks`) are never paged (H5EA.c:382-436).
    let limit = us(h.max_index)?;
    for s in 0..iblk_nsblks.min(h.nsblks) {
        let (nd, ne, _, start_dblk) = h.sblk(s);
        for d in 0..nd {
            if out.len() >= limit {
                break;
            }
            let a = dblk_addrs
                .get(us(start_dblk + d)?)
                .copied()
                .unwrap_or(UNDEF);
            ea_dblock(img, &h, a, ne, None, &mut out)?;
        }
    }
    for (k, &sa) in sblk_addrs.iter().enumerate() {
        if out.len() >= limit {
            break;
        }
        let s = iblk_nsblks + k;
        let (nd, ne, _, _) = h.sblk(s);
        if sa == UNDEF {
            let left = limit - out.len();
            out.resize(out.len() + us(nd * ne)?.min(left), None);
            continue;
        }
        let mut c = img.cur(sa)?;
        c.sig(b"EASB")?;
        c.skip(2)?;
        c.addr()?;
        c.skip(h.arr_off)?;
        let paged = ne > h.page_n;
        let npages = if paged { us(ne / h.page_n)? } else { 0 };
        let init_size = if paged { npages.div_ceil(8) } else { 0 };
        let init = c.take(us(nd)? * init_size)?.to_vec();
        let mut addrs = Vec::with_capacity(us(nd)?);
        for _ in 0..nd {
            addrs.push(c.addr()?);
        }
        sum_ok(img.at(sa, c.p + 4)?, "HDF5 extensible array super block")?;
        for (d, &a) in addrs.iter().enumerate() {
            if out.len() >= limit {
                break;
            }
            let pi = if paged { Some((init.as_slice(), d * npages)) } else { None };
            ea_dblock(img, &h, a, ne, pi, &mut out)?;
        }
    }
    out.truncate(limit.max(h.idx_blk_elmts.min(out.len())));
    Ok(out)
}
