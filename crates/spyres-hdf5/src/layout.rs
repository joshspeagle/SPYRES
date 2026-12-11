// SPDX-License-Identifier: GPL-3.0-or-later
//! Data layout (message 0x0008, versions 1-4), external data files (0x0007),
//! fill values (0x0004, 0x0005) and the chunk indices: version 1 B-tree,
//! single chunk, implicit, fixed array, extensible array and version 2
//! B-tree (specification IV.A.2.i, VII and VIII; libhdf5 1.14.6
//! `H5Olayout.c`, `H5Ofill.c`, `H5Dchunk.c`, `H5Dfarray.c`, `H5Dearray.c`,
//! `H5FA*.c`, `H5EA*.c`). Reads return the raw bytes of every element in
//! the file datatype, in row-major order.

use crate::btree;
use crate::filters::{apply_pipeline, Pipeline};
use crate::io::{check_sum, fmt, unsupported, us, Image, UNDEF};
use crate::Hdf5Error;

/// Chunk index of a chunked layout.
#[derive(Debug, Clone)]
pub(crate) enum Index {
    BtreeV1(u64),
    Single {
        addr: u64,
        filtered: Option<(u64, u32)>,
    },
    Implicit(u64),
    Fixed(u64),
    Extensible(u64),
    BtreeV2(u64),
}

/// Decoded data layout.
#[derive(Debug, Clone)]
pub(crate) enum Layout {
    Compact(Vec<u8>),
    Contiguous {
        addr: u64,
    },
    Chunked {
        /// Chunk dimensions, elements (the element-size dimension removed).
        dims: Vec<u64>,
        index: Index,
        /// `H5O_LAYOUT_CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS`.
        unfiltered_edges: bool,
    },
    Virtual,
}

/// Decodes a layout message.
pub(crate) fn decode(img: &Image, data: &[u8]) -> Result<Layout, Hdf5Error> {
    let mut c = img.cur_of(data);
    let version = c.u8()?;
    if !(1..=4).contains(&version) {
        return Err(fmt("bad HDF5 layout message version"));
    }
    if version < 3 {
        let ndims = usize::from(c.u8()?);
        let class = c.u8()?;
        c.skip(5)?;
        let addr = if class == 0 { UNDEF } else { c.addr()? };
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(u64::from(c.u32()?));
        }
        return Ok(match class {
            0 => {
                let n = us(u64::from(c.u32()?))?;
                Layout::Compact(c.take(n)?.to_vec())
            }
            1 => Layout::Contiguous { addr },
            2 => {
                if ndims < 2 {
                    return Err(fmt("bad HDF5 chunk dimensionality"));
                }
                dims.pop();
                Layout::Chunked {
                    dims,
                    index: Index::BtreeV1(addr),
                    unfiltered_edges: false,
                }
            }
            _ => return Err(fmt("bad HDF5 layout class")),
        });
    }
    let class = c.u8()?;
    Ok(match class {
        0 => {
            let n = usize::from(c.u16()?);
            Layout::Compact(c.take(n)?.to_vec())
        }
        1 => {
            let addr = c.addr()?;
            let _size = c.len()?;
            Layout::Contiguous { addr }
        }
        2 if version == 3 => {
            let nd = usize::from(c.u8()?);
            let addr = c.addr()?;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u64::from(c.u32()?));
            }
            dims.pop();
            Layout::Chunked {
                dims,
                index: Index::BtreeV1(addr),
                unfiltered_edges: false,
            }
        }
        2 => {
            let flags = c.u8()?;
            let nd = usize::from(c.u8()?);
            let enc = usize::from(c.u8()?);
            if enc == 0 || enc > 8 {
                return Err(fmt("bad HDF5 chunk dimension encoding"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.uint(enc)?);
            }
            dims.pop();
            let ty = c.u8()?;
            let index = match ty {
                1 => {
                    let filtered = if flags & 0x02 != 0 {
                        Some((c.len()?, c.u32()?))
                    } else {
                        None
                    };
                    let addr = c.addr()?;
                    Index::Single { addr, filtered }
                }
                2 => Index::Implicit(c.addr()?),
                3 => {
                    c.skip(1)?;
                    Index::Fixed(c.addr()?)
                }
                4 => {
                    c.skip(5)?;
                    Index::Extensible(c.addr()?)
                }
                5 => {
                    c.skip(6)?;
                    Index::BtreeV2(c.addr()?)
                }
                _ => return Err(fmt("bad HDF5 chunk index type")),
            };
            Layout::Chunked {
                dims,
                index,
                unfiltered_edges: flags & 0x01 != 0,
            }
        }
        3 => Layout::Virtual,
        _ => return Err(fmt("bad HDF5 layout class")),
    })
}

/// Fill value state of a dataset.
#[derive(Debug, Clone)]
pub(crate) enum Fill {
    /// Unwritten elements read as this value (zeros when empty).
    Value(Vec<u8>),
    /// Unwritten elements are left untouched by libhdf5 (fill value
    /// undefined, or fill time `H5D_FILL_TIME_NEVER`).
    Undefined,
}

/// Decodes fill value messages: the new message (0x0005) wins over the
/// old one (0x0004); with neither, the fill value is zero.
pub(crate) fn decode_fill(
    new: Option<&[u8]>,
    old: Option<&[u8]>,
) -> Result<Fill, Hdf5Error> {
    if let Some(d) = new {
        let mut c = crate::io::Cur::new(d, 8, 8);
        let version = c.u8()?;
        let (fill_time, size) = if version < 3 {
            let _alloc = c.u8()?;
            let fill_time = c.u8()?;
            let defined = c.u8()?;
            let size = if defined != 0 {
                #[allow(clippy::cast_possible_wrap)]
                let s = c.u32()? as i32;
                Some(s)
            } else {
                None
            };
            (fill_time, size)
        } else {
            let flags = c.u8()?;
            let fill_time = (flags >> 2) & 0x03;
            let size = if flags & 0x10 != 0 {
                None
            } else if flags & 0x20 != 0 {
                #[allow(clippy::cast_possible_wrap)]
                let s = c.u32()? as i32;
                Some(s)
            } else {
                Some(0)
            };
            (fill_time, size)
        };
        if fill_time == 1 {
            return Ok(Fill::Undefined);
        }
        return Ok(match size {
            None => Fill::Undefined,
            Some(s) if s > 0 => Fill::Value(c.take(us(u64::from(s.unsigned_abs()))?)?.to_vec()),
            Some(_) => Fill::Value(Vec::new()),
        });
    }
    if let Some(d) = old {
        let mut c = crate::io::Cur::new(d, 8, 8);
        let n = us(u64::from(c.u32()?))?;
        return Ok(Fill::Value(c.take(n)?.to_vec()));
    }
    Ok(Fill::Value(Vec::new()))
}

/// An external data file slot: name, offset in that file, size.
#[derive(Debug, Clone)]
pub(crate) struct ExtSlot {
    pub(crate) name: String,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Decodes an external data files message (0x0007).
pub(crate) fn decode_external(img: &Image, data: &[u8]) -> Result<Vec<ExtSlot>, Hdf5Error> {
    let mut c = img.cur_of(data);
    if c.u8()? != 1 {
        return Err(fmt("bad HDF5 external files message version"));
    }
    c.skip(3)?;
    let _alloc = c.u16()?;
    let used = usize::from(c.u16()?);
    let heap = c.addr()?;
    let heap_data = crate::heap::local_heap_data(img, heap)?;
    let mut out = Vec::with_capacity(used);
    for _ in 0..used {
        let name_off = c.len()?;
        let offset = c.len()?;
        let size = c.len()?;
        let name = crate::heap::local_heap_str(img, heap_data, name_off)?;
        out.push(ExtSlot {
            name: String::from_utf8_lossy(&name).into_owned(),
            offset,
            size,
        });
    }
    Ok(out)
}

/// Everything needed to read a dataset's raw bytes.
pub(crate) struct ReadSpec<'a> {
    pub(crate) dims: &'a [u64],
    pub(crate) max_dims: &'a [u64],
    pub(crate) n_elements: u64,
    pub(crate) elem_size: usize,
    pub(crate) layout: &'a Layout,
    pub(crate) pipeline: Option<&'a Pipeline>,
    pub(crate) fill: &'a Fill,
    pub(crate) external: Option<&'a [ExtSlot]>,
}

fn filled(spec: &ReadSpec<'_>, total: usize) -> Result<Vec<u8>, Hdf5Error> {
    match spec.fill {
        Fill::Value(v) if v.is_empty() => Ok(vec![0_u8; total]),
        Fill::Value(v) => {
            if v.len() != spec.elem_size {
                return Err(fmt("HDF5 fill value size differs from the element size"));
            }
            Ok(v.iter().copied().cycle().take(total).collect())
        }
        Fill::Undefined => Err(Hdf5Error::Undefined(
            "dataset storage not allocated and its fill value is undefined (libhdf5 leaves the \
             read buffer unchanged)"
                .into(),
        )),
    }
}

/// Reads all elements of a dataset as raw file-type bytes.
pub(crate) fn read_raw(img: &Image, spec: &ReadSpec<'_>) -> Result<Vec<u8>, Hdf5Error> {
    let total = us(spec.n_elements)?
        .checked_mul(spec.elem_size)
        .ok_or_else(|| fmt("dataset too large"))?;
    if let Some(ext) = spec.external {
        return read_external(ext, total);
    }
    match spec.layout {
        Layout::Compact(d) => {
            if d.len() < total {
                return Err(fmt("HDF5 compact data shorter than the dataset"));
            }
            Ok(d[..total].to_vec())
        }
        Layout::Contiguous { addr } => {
            if total == 0 {
                return Ok(Vec::new());
            }
            if *addr == UNDEF {
                return filled(spec, total);
            }
            Ok(img.at(*addr, total)?.to_vec())
        }
        Layout::Virtual => Err(unsupported("HDF5 virtual dataset layout")),
        Layout::Chunked {
            dims,
            index,
            unfiltered_edges,
        } => read_chunked(img, spec, dims, index, *unfiltered_edges, total),
    }
}

fn read_external(ext: &[ExtSlot], total: usize) -> Result<Vec<u8>, Hdf5Error> {
    // libhdf5 with no external-file prefix opens the names as given,
    // relative to the current working directory (H5D__build_file_prefix).
    let mut out = Vec::with_capacity(total);
    for s in ext {
        if out.len() >= total {
            break;
        }
        let want = us(s.size)?.min(total - out.len());
        let bytes = std::fs::read(&s.name)
            .map_err(|e| Hdf5Error::Io(format!("external data file {}: {e}", s.name)))?;
        let o = us(s.offset)?;
        out.extend_from_slice(
            bytes
                .get(o..o + want)
                .ok_or_else(|| fmt("external data file shorter than declared"))?,
        );
    }
    if out.len() < total {
        return Err(fmt("external data files hold fewer bytes than the dataset"));
    }
    Ok(out)
}

/// A located chunk: scaled chunk coordinates, address, stored size and
/// filter mask.
struct Chunk {
    scaled: Vec<u64>,
    addr: u64,
    size: u64,
    mask: u32,
}

/// `H5VM_array_down`: row-major strides of an array of extents.
fn array_down(extents: &[u64]) -> Vec<u64> {
    let mut down = vec![1_u64; extents.len()];
    for i in (0..extents.len().saturating_sub(1)).rev() {
        down[i] = down[i + 1].saturating_mul(extents[i + 1]);
    }
    down
}

#[allow(clippy::too_many_lines)]
fn read_chunked(
    img: &Image,
    spec: &ReadSpec<'_>,
    cdims: &[u64],
    index: &Index,
    unfiltered_edges: bool,
    total: usize,
) -> Result<Vec<u8>, Hdf5Error> {
    let nd = spec.dims.len();
    if cdims.len() != nd {
        return Err(fmt("HDF5 chunk rank differs from the dataspace rank"));
    }
    let es = spec.elem_size;
    let chunk_elems: u64 = cdims.iter().product();
    let chunk_bytes = us(chunk_elems)? * es;
    // Current and maximum chunk counts per dimension (H5D__chunk_set_info_real).
    let nchunks: Vec<u64> = (0..nd).map(|i| spec.dims[i].div_ceil(cdims[i])).collect();
    let max_chunks: Vec<u64> = (0..nd)
        .map(|i| {
            let m = spec.max_dims.get(i).copied().unwrap_or(spec.dims[i]);
            if m == u64::MAX {
                u64::MAX
            } else {
                m.div_ceil(cdims[i])
            }
        })
        .collect();
    let mut chunks: Vec<Chunk> = Vec::new();
    // Unravel a linear chunk index with strides `down`.
    let unravel = |mut idx: u64, down: &[u64]| -> Vec<u64> {
        down.iter()
            .map(|&d| {
                let q = idx / d;
                idx %= d;
                q
            })
            .collect()
    };
    match index {
        Index::BtreeV1(addr) => {
            for r in btree::chunk_records(img, *addr, nd)? {
                let scaled = (0..nd).map(|i| r.offsets[i] / cdims[i]).collect();
                chunks.push(Chunk {
                    scaled,
                    addr: r.addr,
                    size: r.size,
                    mask: r.mask,
                });
            }
        }
        Index::Single { addr, filtered } => {
            if *addr != UNDEF {
                let (size, mask) = filtered.unwrap_or((chunk_bytes as u64, 0));
                chunks.push(Chunk {
                    scaled: vec![0; nd],
                    addr: *addr,
                    size,
                    mask,
                });
            }
        }
        Index::Implicit(addr) => {
            if *addr != UNDEF {
                let down = array_down(&max_chunks);
                let n: u64 = max_chunks.iter().product();
                for i in 0..n {
                    chunks.push(Chunk {
                        scaled: unravel(i, &down),
                        addr: addr + i * chunk_bytes as u64,
                        size: chunk_bytes as u64,
                        mask: 0,
                    });
                }
            }
        }
        Index::Fixed(addr) => {
            let down = array_down(&max_chunks);
            for (i, e) in crate::chunkidx::fixed_array(img, *addr)?.into_iter().enumerate() {
                if let Some((a, size, mask)) = e {
                    chunks.push(Chunk {
                        scaled: unravel(i as u64, &down),
                        addr: a,
                        size: if spec.pipeline.is_some() { size } else { chunk_bytes as u64 },
                        mask,
                    });
                }
            }
        }
        Index::Extensible(addr) => {
            // H5Dearray.c:1100-1119 and :1217-1239: the unlimited dimension
            // is swizzled to be the slowest before linearizing.
            let unlim = (0..nd)
                .find(|&i| max_chunks[i] == u64::MAX)
                .ok_or_else(|| fmt("extensible array index without an unlimited dimension"))?;
            let mut sw_max = max_chunks.clone();
            sw_max[..=unlim].rotate_right(1);
            let down = array_down(&sw_max);
            for (i, e) in crate::chunkidx::extensible_array(img, *addr)?.into_iter().enumerate() {
                if let Some((a, size, mask)) = e {
                    let mut s = unravel(i as u64, &down);
                    s[..=unlim].rotate_left(1);
                    chunks.push(Chunk {
                        scaled: s,
                        addr: a,
                        size: if spec.pipeline.is_some() { size } else { chunk_bytes as u64 },
                        mask,
                    });
                }
            }
        }
        Index::BtreeV2(addr) => {
            let filtered = spec.pipeline.is_some();
            for rec in btree::v2_records(img, *addr)? {
                let mut c = img.cur_of(&rec);
                let a = c.addr()?;
                let (size, mask) = if filtered {
                    let w = rec.len() - img.so - 4 - 8 * nd;
                    (c.uint(w)?, c.u32()?)
                } else {
                    (chunk_bytes as u64, 0)
                };
                let mut scaled = Vec::with_capacity(nd);
                for _ in 0..nd {
                    scaled.push(c.u64()?);
                }
                chunks.push(Chunk {
                    scaled,
                    addr: a,
                    size,
                    mask,
                });
            }
        }
    }
    // Every chunk that intersects the dataset must be present unless the
    // fill value covers the gaps.
    let needed: u64 = nchunks.iter().product();
    let mut out = if (chunks.iter().filter(|c| {
        c.addr != UNDEF && (0..nd).all(|i| c.scaled[i] < nchunks[i])
    }).count() as u64)
        < needed
    {
        filled(spec, total)?
    } else {
        vec![0_u8; total]
    };
    let down_out = array_down(spec.dims);
    for ch in &chunks {
        if ch.addr == UNDEF || (0..nd).any(|i| ch.scaled[i] >= nchunks[i]) {
            continue;
        }
        let raw = img.at(ch.addr, us(ch.size)?)?.to_vec();
        let partial = (0..nd).any(|i| (ch.scaled[i] + 1) * cdims[i] > spec.dims[i]);
        let data = match spec.pipeline {
            Some(p) if !(unfiltered_edges && partial) => apply_pipeline(p, ch.mask, raw, chunk_bytes)?,
            _ => raw,
        };
        if data.len() < chunk_bytes {
            return Err(fmt("HDF5 chunk shorter than its nominal size"));
        }
        copy_chunk(&data, &mut out, &ch.scaled, cdims, spec.dims, &down_out, es);
    }
    Ok(out)
}

/// Copies the in-bounds part of a chunk into the row-major output.
fn copy_chunk(
    data: &[u8],
    out: &mut [u8],
    scaled: &[u64],
    cdims: &[u64],
    dims: &[u64],
    down_out: &[u64],
    es: usize,
) {
    let nd = dims.len();
    if nd == 0 {
        out.copy_from_slice(&data[..out.len()]);
        return;
    }
    let origin: Vec<u64> = (0..nd).map(|i| scaled[i] * cdims[i]).collect();
    let extent: Vec<u64> = (0..nd).map(|i| cdims[i].min(dims[i] - origin[i])).collect();
    let down_chunk = array_down(cdims);
    let run = extent[nd - 1] as usize * es;
    let mut pos = vec![0_u64; nd];
    loop {
        let src: u64 = (0..nd).map(|i| pos[i] * down_chunk[i]).sum();
        let dst: u64 = (0..nd).map(|i| (origin[i] + pos[i]) * down_out[i]).sum();
        let s = src as usize * es;
        let d = dst as usize * es;
        out[d..d + run].copy_from_slice(&data[s..s + run]);
        // advance all but the last dimension
        let mut k = nd - 1;
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            pos[k] += 1;
            if pos[k] < extent[k] {
                break;
            }
            pos[k] = 0;
        }
    }
}

/// Checks a metadata block checksum (re-exported for chunk indices).
pub(crate) fn sum_ok(b: &[u8], what: &str) -> Result<(), Hdf5Error> {
    check_sum(b, what)
}
