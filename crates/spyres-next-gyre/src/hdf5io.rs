// SPDX-License-Identifier: GPL-3.0-only
//! A Safe Rust reader and writer for the HDF5 files ForUM's `hdf5io_m`
//! (`gyre/gyre/src/forum/src/lib/hdf5io_m.fypp`) reads and writes for GYRE:
//! groups, scalar attributes and contiguous datasets of 32-bit integers and
//! 64-bit reals.
//!
//! Upstream links the HDF5 library; the port cannot (`#165`: no FFI outside
//! `spyres-crlibm-sys`), so this module implements the file format itself
//! (HDF5 File Format Specification, version 0 superblock, version 1 object
//! headers, symbol-table groups with version 1 B-trees and local heaps), the
//! layout libhdf5 writes with its default property lists, which is the
//! layout of GYRE's data files (`gyre/gyre/data/tar/*.h5`). The writer emits
//! the same structures; the files it writes are equivalent in content to
//! libhdf5's, not byte-identical.
//!
//! Reading converts the stored IEEE floating-point and fixed-point types to
//! the requested `real(RD)` or default `integer`, as `h5aread_f` and
//! `h5dread_f` do with a native memory type.

// Byte-level encoding: the integer casts below are the format's field
// widths, checked where a value comes from the file.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::collections::BTreeMap;

use crate::cheb_fit_m::{H5Read, H5Write};
use crate::GyreError;

const UNDEF: u64 = u64::MAX;

fn fmt_err(what: &'static str) -> GyreError {
    GyreError::Abort(what)
}

/// A stored numeric value or array, with its element type.
#[derive(Debug, Clone, PartialEq)]
enum Data {
    I32(Vec<i32>),
    F64(Vec<f64>),
    /// Complex reals as (`re`, `im`) pairs: ForUM's compound file type of
    /// two `H5T_IEEE_F64LE` members `re` and `im`
    /// (`gyre/gyre/src/forum/src/lib/hdf5io_m.fypp:996-1015`). Written only.
    C128(Vec<f64>),
}

/// An attribute or dataset: shape (`None` for a scalar dataspace) and data.
#[derive(Debug, Clone, PartialEq)]
struct Item {
    dims: Option<Vec<u64>>,
    data: Data,
}

/// A group: attributes, datasets and subgroups by name.
#[derive(Debug, Clone, Default, PartialEq)]
struct Group {
    attrs: BTreeMap<String, Item>,
    dsets: BTreeMap<String, Item>,
    groups: BTreeMap<String, Group>,
}

/// `hdf5io_t`: an open file and the group it addresses.
#[derive(Debug)]
pub struct Hdf5Io {
    path: Option<String>,
    root: Group,
    read_only: bool,
}

/// `OPEN_FILE_RO` / `CREATE_FILE` handles share one in-memory tree; a
/// writable file is written out by [`Hdf5Io::final_`].
impl Hdf5Io {
    /// `hdf5io_t(file_name, OPEN_FILE_RO)`.
    ///
    /// # Errors
    ///
    /// I/O errors and files outside the supported format subset.
    pub fn open_ro(file_name: &str) -> Result<Self, GyreError> {
        let bytes = std::fs::read(file_name.trim_end())
            .map_err(|_| fmt_err("unable to open HDF5 file"))?;
        let root = Reader { b: &bytes }.read_file()?;
        Ok(Self {
            path: None,
            root,
            read_only: true,
        })
    }

    /// `hdf5io_t(file_name, CREATE_FILE)`: an empty file, written on
    /// [`Hdf5Io::final_`].
    #[must_use]
    pub fn create(file_name: &str) -> Self {
        Self {
            path: Some(file_name.trim_end().to_string()),
            root: Group::default(),
            read_only: false,
        }
    }

    /// `call hi%final()`: write a created file.
    ///
    /// # Errors
    ///
    /// I/O errors.
    pub fn final_(self) -> Result<(), GyreError> {
        if let Some(path) = &self.path {
            let bytes = write_file(&self.root);
            std::fs::write(path, bytes)
                .map_err(|_| fmt_err("unable to write HDF5 file"))?;
        }
        Ok(())
    }

    /// `alloc_read_dset(name, data)` for a rank-1 `real(RD)` dataset.
    ///
    /// # Errors
    ///
    /// Missing dataset or wrong rank.
    pub fn alloc_read_dset_r1(
        &mut self,
        name: &str,
    ) -> Result<Vec<f64>, GyreError> {
        GroupRef {
            g: &mut self.root,
            read_only: self.read_only,
        }
        .alloc_read_dset(name)
    }

    /// The root group as a reader.
    pub fn root_read(&mut self) -> GroupRef<'_> {
        GroupRef {
            g: &mut self.root,
            read_only: self.read_only,
        }
    }

    /// The root group as a writer.
    pub fn root_write(&mut self) -> GroupRef<'_> {
        GroupRef {
            g: &mut self.root,
            read_only: self.read_only,
        }
    }
}

/// A group of an open [`Hdf5Io`] (`hdf5io_t(hi_parent, group_name)`).
#[derive(Debug)]
pub struct GroupRef<'a> {
    g: &'a mut Group,
    read_only: bool,
}

fn as_f64(d: &Data) -> Vec<f64> {
    match d {
        Data::F64(v) => v.clone(),
        Data::I32(v) => v.iter().map(|&i| f64::from(i)).collect(),
        Data::C128(_) => Vec::new(),
    }
}

impl H5Read for GroupRef<'_> {
    fn read_attr_real(&mut self, name: &str) -> Result<f64, GyreError> {
        let it = self
            .g
            .attrs
            .get(name)
            .ok_or(fmt_err("attribute not found"))?;
        as_f64(&it.data)
            .first()
            .copied()
            .ok_or(fmt_err("empty attribute"))
    }

    fn read_attr_int(&mut self, name: &str) -> Result<i32, GyreError> {
        let it = self
            .g
            .attrs
            .get(name)
            .ok_or(fmt_err("attribute not found"))?;
        match &it.data {
            Data::I32(v) => {
                v.first().copied().ok_or(fmt_err("empty attribute"))
            }
            Data::F64(_) | Data::C128(_) => {
                Err(fmt_err("no conversion from float to integer"))
            }
        }
    }

    fn alloc_read_dset(&mut self, name: &str) -> Result<Vec<f64>, GyreError> {
        let it = self.g.dsets.get(name).ok_or(fmt_err("dataset not found"))?;
        match &it.dims {
            Some(d) if d.len() == 1 => Ok(as_f64(&it.data)),
            _ => Err(fmt_err("dataset rank mismatch")),
        }
    }

    fn group(&mut self, name: &str) -> Result<Box<dyn H5Read + '_>, GyreError> {
        let read_only = self.read_only;
        let g =
            self.g.groups.get_mut(name).ok_or(GyreError::Abort(
                "attempt to open non-existant group",
            ))?;
        Ok(Box::new(GroupRef { g, read_only }))
    }
}

impl H5Write for GroupRef<'_> {
    fn write_attr_real(&mut self, name: &str, x: f64) -> Result<(), GyreError> {
        self.check_writable()?;
        self.g.attrs.insert(
            name.to_string(),
            Item {
                dims: None,
                data: Data::F64(vec![x]),
            },
        );
        Ok(())
    }

    fn write_attr_int(&mut self, name: &str, i: i32) -> Result<(), GyreError> {
        self.check_writable()?;
        self.g.attrs.insert(
            name.to_string(),
            Item {
                dims: None,
                data: Data::I32(vec![i]),
            },
        );
        Ok(())
    }

    fn write_dset(&mut self, name: &str, f: &[f64]) -> Result<(), GyreError> {
        self.check_writable()?;
        self.g.dsets.insert(
            name.to_string(),
            Item {
                dims: Some(vec![f.len() as u64]),
                data: Data::F64(f.to_vec()),
            },
        );
        Ok(())
    }

    fn group(
        &mut self,
        name: &str,
    ) -> Result<Box<dyn H5Write + '_>, GyreError> {
        let read_only = self.read_only;
        if read_only && !self.g.groups.contains_key(name) {
            return Err(GyreError::Abort("attempt to open non-existant group"));
        }
        let g = self.g.groups.entry(name.to_string()).or_default();
        Ok(Box::new(GroupRef { g, read_only }))
    }
}

impl GroupRef<'_> {
    fn check_writable(&self) -> Result<(), GyreError> {
        if self.read_only {
            Err(GyreError::Assert("attempt to write to read-only file"))
        } else {
            Ok(())
        }
    }

    fn put_dset(
        &mut self,
        name: &str,
        shape: &[usize],
        n: usize,
        data: Data,
    ) -> Result<(), GyreError> {
        self.check_writable()?;
        if shape.iter().product::<usize>() != n {
            return Err(GyreError::Assert("shape mismatch"));
        }
        // h5screate_simple_f takes the Fortran shape; the file dataspace
        // lists it slowest-varying first, so reversed.
        let dims = shape.iter().rev().map(|&d| d as u64).collect();
        self.g.dsets.insert(
            name.to_string(),
            Item {
                dims: Some(dims),
                data,
            },
        );
        Ok(())
    }

    /// `hi%write_dset(name, data)` for a complex dataset of Fortran shape
    /// `shape` (`write_dset_cd_<rank>_`,
    /// `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp:761-826`): `re_im` holds
    /// the elements in Fortran order as (`re`, `im`) pairs.
    ///
    /// # Errors
    ///
    /// Read-only file; `re_im` not matching `shape`.
    pub fn write_dset_c(
        &mut self,
        name: &str,
        shape: &[usize],
        re_im: &[f64],
    ) -> Result<(), GyreError> {
        if !re_im.len().is_multiple_of(2) {
            return Err(GyreError::Assert("shape mismatch"));
        }
        self.put_dset(name, shape, re_im.len() / 2, Data::C128(re_im.to_vec()))
    }

    /// `hi%write_dset(name, data)` for a real dataset of Fortran shape
    /// `shape` (`write_dset_rd_<rank>_`, file type `H5T_IEEE_F64LE`):
    /// `data` holds the elements in Fortran order.
    ///
    /// # Errors
    ///
    /// Read-only file; `data` not matching `shape`.
    pub fn write_dset_r(
        &mut self,
        name: &str,
        shape: &[usize],
        data: &[f64],
    ) -> Result<(), GyreError> {
        self.put_dset(name, shape, data.len(), Data::F64(data.to_vec()))
    }

    /// `hi%write_dset(name, data)` for a default-integer dataset of Fortran
    /// shape `shape` (`write_dset_is_<rank>_`, file type `H5T_STD_I32LE`).
    ///
    /// # Errors
    ///
    /// Read-only file; `data` not matching `shape`.
    pub fn write_dset_int(
        &mut self,
        name: &str,
        shape: &[usize],
        data: &[i32],
    ) -> Result<(), GyreError> {
        self.put_dset(name, shape, data.len(), Data::I32(data.to_vec()))
    }

    /// `hdf5io_t(hi, group_name)` on a writable file: the sub-group, created
    /// when absent (`gyre/gyre/src/forum/src/lib/hdf5io_m.fypp:186-224`).
    ///
    /// # Errors
    ///
    /// A missing group in a read-only file.
    pub fn subgroup(&mut self, name: &str) -> Result<GroupRef<'_>, GyreError> {
        let read_only = self.read_only;
        if read_only && !self.g.groups.contains_key(name) {
            return Err(GyreError::Abort("attempt to open non-existant group"));
        }
        let g = self.g.groups.entry(name.to_string()).or_default();
        Ok(GroupRef { g, read_only })
    }
}

// ---------------------------------------------------------------- reader

struct Reader<'b> {
    b: &'b [u8],
}

impl Reader<'_> {
    fn bytes(&self, at: u64, n: usize) -> Result<&[u8], GyreError> {
        let at =
            usize::try_from(at).map_err(|_| fmt_err("bad HDF5 address"))?;
        self.b
            .get(at..at + n)
            .ok_or(fmt_err("HDF5 address past end of file"))
    }

    fn u(&self, at: u64, n: usize) -> Result<u64, GyreError> {
        let s = self.bytes(at, n)?;
        let mut v = 0_u64;
        for (k, &x) in s.iter().enumerate() {
            v |= u64::from(x) << (8 * k);
        }
        Ok(v)
    }

    fn read_file(&self) -> Result<Group, GyreError> {
        if self.bytes(0, 8)? != b"\x89HDF\r\n\x1a\n" {
            return Err(fmt_err("not an HDF5 file"));
        }
        let sb_version = self.u(8, 1)?;
        if sb_version > 1 {
            return Err(fmt_err("HDF5 superblock version not supported"));
        }
        if self.u(13, 1)? != 8 || self.u(14, 1)? != 8 {
            return Err(fmt_err("HDF5 offset/length size not supported"));
        }
        // Version 0: 24 bytes of fixed fields, then four addresses; version
        // 1 adds 4 bytes (indexed storage K and reserved).
        let addrs = if sb_version == 0 { 24 } else { 28 };
        let base = self.u(addrs, 8)?;
        if base != 0 {
            return Err(fmt_err("HDF5 base address not supported"));
        }
        let root_entry = addrs + 32;
        let oh = self.u(root_entry + 8, 8)?;
        self.read_group(oh)
    }

    /// The messages of the version 1 object header at `at`.
    fn messages(&self, at: u64) -> Result<Vec<(u16, u64, usize)>, GyreError> {
        if self.u(at, 1)? != 1 {
            return Err(fmt_err("HDF5 object header version not supported"));
        }
        let n_msgs = usize::try_from(self.u(at + 2, 2)?).unwrap_or(0);
        let size = self.u(at + 8, 4)?;
        let mut blocks = vec![(at + 16, size)];
        let mut out = Vec::new();
        let mut bi = 0;
        while bi < blocks.len() && out.len() < n_msgs {
            let (mut p, len) = blocks[bi];
            let end = p + len;
            while p + 8 <= end && out.len() < n_msgs {
                let ty = u16::try_from(self.u(p, 2)?).unwrap_or(0);
                let sz = usize::try_from(self.u(p + 2, 2)?).unwrap_or(0);
                let data = p + 8;
                if ty == 0x10 {
                    blocks.push((self.u(data, 8)?, self.u(data + 8, 8)?));
                }
                out.push((ty, data, sz));
                p = data + sz as u64;
            }
            bi += 1;
        }
        Ok(out)
    }

    fn read_group(&self, oh: u64) -> Result<Group, GyreError> {
        let mut g = Group::default();
        let mut stab = None;
        for (ty, at, sz) in self.messages(oh)? {
            match ty {
                0x11 => stab = Some((self.u(at, 8)?, self.u(at + 8, 8)?)),
                0x0C => {
                    let (name, item) = self.attribute(at, sz)?;
                    g.attrs.insert(name, item);
                }
                _ => {}
            }
        }
        let (btree, heap) =
            stab.ok_or(fmt_err("HDF5 group without symbol table"))?;
        let heap_data = self.u(heap + 24, 8)?;
        for (name_off, child) in self.btree_entries(btree)? {
            let name = self.cstr(heap_data + name_off)?;
            if self.is_group(child)? {
                g.groups.insert(name, self.read_group(child)?);
            } else {
                g.dsets.insert(name, self.dataset(child)?);
            }
        }
        Ok(g)
    }

    fn is_group(&self, oh: u64) -> Result<bool, GyreError> {
        Ok(self.messages(oh)?.iter().any(|m| m.0 == 0x11))
    }

    fn cstr(&self, at: u64) -> Result<String, GyreError> {
        let mut s = Vec::new();
        let mut p = at;
        loop {
            let c = self.bytes(p, 1)?[0];
            if c == 0 {
                break;
            }
            s.push(c);
            p += 1;
        }
        String::from_utf8(s).map_err(|_| fmt_err("bad HDF5 name"))
    }

    /// The (name offset, object header) pairs of a group B-tree.
    fn btree_entries(&self, at: u64) -> Result<Vec<(u64, u64)>, GyreError> {
        if self.bytes(at, 4)? != b"TREE" || self.u(at + 4, 1)? != 0 {
            return Err(fmt_err("bad HDF5 group B-tree"));
        }
        let level = self.u(at + 5, 1)?;
        let used = self.u(at + 6, 2)?;
        let mut out = Vec::new();
        // keys and children interleave from at+24: key0, child0, key1, ...
        for k in 0..used {
            let child = self.u(at + 24 + 8 + 16 * k, 8)?;
            if level > 0 {
                out.extend(self.btree_entries(child)?);
            } else {
                if self.bytes(child, 4)? != b"SNOD" {
                    return Err(fmt_err("bad HDF5 symbol table node"));
                }
                let n = self.u(child + 6, 2)?;
                for e in 0..n {
                    let ent = child + 8 + 40 * e;
                    out.push((self.u(ent, 8)?, self.u(ent + 8, 8)?));
                }
            }
        }
        Ok(out)
    }

    /// Element type: (is_float, size, little_endian, signed).
    fn datatype(
        &self,
        at: u64,
    ) -> Result<(bool, usize, bool, bool), GyreError> {
        let cv = self.u(at, 1)?;
        let class = cv & 0x0F;
        let bits = self.u(at + 1, 1)?;
        let size = usize::try_from(self.u(at + 4, 4)?).unwrap_or(0);
        let le = bits & 0x01 == 0;
        match class {
            0 => Ok((false, size, le, bits & 0x08 != 0)),
            1 => Ok((true, size, le, true)),
            _ => Err(fmt_err("HDF5 datatype class not supported")),
        }
    }

    /// Dimensions of a dataspace message (`None` for scalar).
    fn dataspace(&self, at: u64) -> Result<Option<Vec<u64>>, GyreError> {
        let version = self.u(at, 1)?;
        let rank = self.u(at + 1, 1)?;
        let dims_at = match version {
            1 => at + 8,
            2 => {
                if self.u(at + 3, 1)? == 0 {
                    return Ok(None);
                }
                at + 4
            }
            _ => return Err(fmt_err("HDF5 dataspace version not supported")),
        };
        if rank == 0 {
            return Ok(None);
        }
        (0..rank)
            .map(|k| self.u(dims_at + 8 * k, 8))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    fn decode(
        &self,
        at: u64,
        n: u64,
        ty: (bool, usize, bool, bool),
    ) -> Result<Data, GyreError> {
        let (is_float, size, le, signed) = ty;
        let raw = |k: u64| -> Result<u64, GyreError> {
            let s = self.bytes(at + k * size as u64, size)?;
            let mut v = 0_u64;
            for i in 0..size {
                let byte = if le { s[i] } else { s[size - 1 - i] };
                v |= u64::from(byte) << (8 * i);
            }
            Ok(v)
        };
        if is_float {
            let mut out = Vec::new();
            for k in 0..n {
                let v = raw(k)?;
                out.push(match size {
                    8 => f64::from_bits(v),
                    4 => f64::from(f32::from_bits(
                        u32::try_from(v).map_err(|_| fmt_err("bad float"))?,
                    )),
                    _ => return Err(fmt_err("HDF5 float size not supported")),
                });
            }
            Ok(Data::F64(out))
        } else {
            let mut out = Vec::new();
            for k in 0..n {
                let v = raw(k)?;
                let bits = 8 * size as u32;
                let x: i64 = if signed && bits < 64 && v >> (bits - 1) & 1 == 1
                {
                    (v | (u64::MAX << bits)) as i64
                } else {
                    v as i64
                };
                out.push(
                    i32::try_from(x)
                        .map_err(|_| fmt_err("integer overflow"))?,
                );
            }
            Ok(Data::I32(out))
        }
    }

    fn attribute(
        &self,
        at: u64,
        _sz: usize,
    ) -> Result<(String, Item), GyreError> {
        let version = self.u(at, 1)?;
        let name_len = self.u(at + 2, 2)?;
        let dt_len = self.u(at + 4, 2)?;
        let ds_len = self.u(at + 6, 2)?;
        let pad = |x: u64| if version == 1 { (x + 7) & !7 } else { x };
        let mut p = at + 8 + u64::from(version == 3);
        let name = self.cstr(p)?;
        p += pad(name_len);
        let ty = self.datatype(p)?;
        p += pad(dt_len);
        let dims = self.dataspace(p)?;
        p += pad(ds_len);
        let n = dims.as_ref().map_or(1, |d| d.iter().product());
        Ok((
            name,
            Item {
                data: self.decode(p, n, ty)?,
                dims,
            },
        ))
    }

    fn dataset(&self, oh: u64) -> Result<Item, GyreError> {
        let mut ty = None;
        let mut dims = None;
        let mut data_at = None;
        for (t, at, _) in self.messages(oh)? {
            match t {
                0x01 => dims = Some(self.dataspace(at)?),
                0x03 => ty = Some(self.datatype(at)?),
                0x08 => {
                    let version = self.u(at, 1)?;
                    if version != 3 {
                        return Err(fmt_err(
                            "HDF5 layout version not supported",
                        ));
                    }
                    data_at = Some(match self.u(at + 1, 1)? {
                        0 => at + 4,
                        1 => self.u(at + 2, 8)?,
                        _ => {
                            return Err(fmt_err(
                                "HDF5 chunked layout not supported",
                            ))
                        }
                    });
                }
                _ => {}
            }
        }
        let ty = ty.ok_or(fmt_err("HDF5 dataset without datatype"))?;
        let dims = dims.ok_or(fmt_err("HDF5 dataset without dataspace"))?;
        let data_at = data_at.ok_or(fmt_err("HDF5 dataset without layout"))?;
        let n = dims.as_ref().map_or(1, |d| d.iter().product());
        let data = if data_at == UNDEF {
            // Never written: libhdf5 returns the default fill value 0.
            if ty.0 {
                Data::F64(vec![0.0; usize::try_from(n).unwrap_or(0)])
            } else {
                Data::I32(vec![0; usize::try_from(n).unwrap_or(0)])
            }
        } else {
            self.decode(data_at, n, ty)?
        };
        Ok(Item { dims, data })
    }
}

// ---------------------------------------------------------------- writer

struct Writer {
    b: Vec<u8>,
}

impl Writer {
    fn put(&mut self, v: u64, n: usize) {
        for k in 0..n {
            let byte = if k < 8 {
                ((v >> (8 * k)) & 0xFF) as u8
            } else {
                0
            };
            self.b.push(byte);
        }
    }

    fn at(&self) -> u64 {
        self.b.len() as u64
    }

    fn patch(&mut self, at: u64, v: u64, n: usize) {
        let at = at as usize;
        for k in 0..n {
            let byte = if k < 8 {
                ((v >> (8 * k)) & 0xFF) as u8
            } else {
                0
            };
            self.b[at + k] = byte;
        }
    }

    fn align8(&mut self) {
        while !self.b.len().is_multiple_of(8) {
            self.b.push(0);
        }
    }
}

fn datatype_msg(d: &Data) -> Vec<u8> {
    let mut w = Writer { b: Vec::new() };
    match d {
        Data::C128(_) => {
            // Compound, version 1, two members (`h5tcreate_f`,
            // `h5tinsert_f` at offsets 0 and 8).
            w.put(0x16, 1);
            w.put(2, 3);
            w.put(16, 4);
            let member = datatype_msg(&Data::F64(Vec::new()));
            for (name, offset) in [("re", 0), ("im", 8)] {
                let mut nm = name.as_bytes().to_vec();
                nm.push(0);
                w.b.extend(pad8(nm));
                w.put(offset, 4);
                w.put(0, 1); // dimensionality (scalar member)
                w.put(0, 3);
                w.put(0, 4); // dimension permutation
                w.put(0, 4);
                w.put(0, 16); // dimension sizes
                w.b.extend(&member);
            }
        }
        Data::I32(_) => {
            w.put(0x10, 1); // class 0, version 1
            w.put(0x08, 3); // little endian, signed
            w.put(4, 4);
            w.put(0, 2); // bit offset
            w.put(32, 2); // precision
        }
        Data::F64(_) => {
            w.put(0x11, 1); // class 1, version 1
            w.put(0x20, 1); // LE, implied mantissa msb
            w.put(63, 1); // sign location
            w.put(0, 1);
            w.put(8, 4);
            w.put(0, 2);
            w.put(64, 2);
            w.put(52, 1); // exponent location
            w.put(11, 1); // exponent size
            w.put(0, 1); // mantissa location
            w.put(52, 1); // mantissa size
            w.put(1023, 4); // exponent bias
        }
    }
    w.b
}

fn dataspace_msg(dims: Option<&Vec<u64>>) -> Vec<u8> {
    let mut w = Writer { b: Vec::new() };
    w.put(1, 1); // version 1
    let rank = dims.map_or(0, Vec::len);
    w.put(rank as u64, 1);
    w.put(0, 1); // no maximum dimensions
    w.put(0, 5);
    if let Some(d) = dims {
        for &x in d {
            w.put(x, 8);
        }
    }
    w.b
}

fn data_bytes(d: &Data) -> Vec<u8> {
    let mut w = Writer { b: Vec::new() };
    match d {
        Data::I32(v) => v.iter().for_each(|&x| w.put(u64::from(x as u32), 4)),
        Data::F64(v) | Data::C128(v) => {
            for &x in v {
                w.put(x.to_bits(), 8);
            }
        }
    }
    w.b
}

fn pad8(mut v: Vec<u8>) -> Vec<u8> {
    while !v.len().is_multiple_of(8) {
        v.push(0);
    }
    v
}

fn attribute_msg(name: &str, it: &Item) -> Vec<u8> {
    let mut nm = name.as_bytes().to_vec();
    nm.push(0);
    let dt = datatype_msg(&it.data);
    let ds = dataspace_msg(it.dims.as_ref());
    let mut w = Writer { b: Vec::new() };
    w.put(1, 1);
    w.put(0, 1);
    w.put(nm.len() as u64, 2);
    w.put(dt.len() as u64, 2);
    w.put(ds.len() as u64, 2);
    w.b.extend(pad8(nm));
    w.b.extend(pad8(dt));
    w.b.extend(pad8(ds));
    w.b.extend(data_bytes(&it.data));
    w.b
}

/// Write a version 1 object header holding `msgs` (type, body).
fn object_header(w: &mut Writer, msgs: &[(u16, Vec<u8>)]) -> u64 {
    w.align8();
    let at = w.at();
    let size: usize = msgs.iter().map(|(_, m)| 8 + pad8(m.clone()).len()).sum();
    w.put(1, 1);
    w.put(0, 1);
    w.put(msgs.len() as u64, 2);
    w.put(1, 4); // reference count
    w.put(size as u64, 4);
    w.put(0, 4); // alignment padding
    for (ty, m) in msgs {
        let body = pad8(m.clone());
        w.put(u64::from(*ty), 2);
        w.put(body.len() as u64, 2);
        w.put(0, 4);
        w.b.extend(body);
    }
    at
}

/// Write `g` and return the address of its object header.
fn write_group(w: &mut Writer, g: &Group) -> u64 {
    // Children first, so their addresses are known.
    let mut children: Vec<(String, u64)> = Vec::new();
    for (name, sub) in &g.groups {
        children.push((name.clone(), write_group(w, sub)));
    }
    for (name, it) in &g.dsets {
        let raw = data_bytes(&it.data);
        w.align8();
        let data_at = w.at();
        w.b.extend(&raw);
        let mut layout = Writer { b: Vec::new() };
        layout.put(3, 1);
        layout.put(1, 1); // contiguous
        layout.put(data_at, 8);
        layout.put(raw.len() as u64, 8);
        let mut fill = Writer { b: Vec::new() };
        fill.put(2, 1); // fill value message version 2
        fill.put(2, 1); // allocation time late
        fill.put(2, 1); // fill time if set
        fill.put(0, 1); // fill value undefined (default)
        let oh = object_header(
            w,
            &[
                (0x01, dataspace_msg(it.dims.as_ref())),
                (0x03, datatype_msg(&it.data)),
                (0x05, fill.b),
                (0x08, layout.b),
            ],
        );
        children.push((name.clone(), oh));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));
    // Local heap: offset 0 holds the empty name, then each child name.
    let mut heap_data = vec![0_u8; 8];
    let mut name_off = Vec::new();
    for (name, _) in &children {
        name_off.push(heap_data.len() as u64);
        heap_data.extend(name.as_bytes());
        heap_data.push(0);
        while !heap_data.len().is_multiple_of(8) {
            heap_data.push(0);
        }
    }
    w.align8();
    let heap_data_at = w.at();
    w.b.extend(&heap_data);
    w.align8();
    let heap_at = w.at();
    w.b.extend(b"HEAP");
    w.put(0, 4);
    w.put(heap_data.len() as u64, 8);
    w.put(1, 8); // H5HL_FREE_NULL: no free block
    w.put(heap_data_at, 8);
    // Symbol table nodes of at most 2K = 8 entries each.
    let mut snods = Vec::new();
    for chunk in children.chunks(8).enumerate() {
        let (ci, ents) = chunk;
        w.align8();
        let at = w.at();
        w.b.extend(b"SNOD");
        w.put(1, 1);
        w.put(0, 1);
        w.put(ents.len() as u64, 2);
        for (k, (_, oh)) in ents.iter().enumerate() {
            w.put(name_off[ci * 8 + k], 8);
            w.put(*oh, 8);
            w.put(0, 4);
            w.put(0, 4);
            w.put(0, 16);
        }
        for _ in ents.len()..8 {
            w.put(0, 40);
        }
        let last = name_off[ci * 8 + ents.len() - 1];
        snods.push((at, last));
    }
    // One leaf B-tree node (group nodes, level 0).
    w.align8();
    let btree_at = w.at();
    w.b.extend(b"TREE");
    w.put(0, 1);
    w.put(0, 1);
    w.put(snods.len() as u64, 2);
    w.put(UNDEF, 8);
    w.put(UNDEF, 8);
    w.put(0, 8); // key 0: the empty name
    for (at, last) in &snods {
        w.put(*at, 8);
        w.put(*last, 8);
    }
    // libhdf5 reads whole nodes: 2K = 32 children with the internal K.
    while w.at() < btree_at + 24 + 8 * 33 + 8 * 32 {
        w.b.push(0);
    }
    let mut msgs: Vec<(u16, Vec<u8>)> = Vec::new();
    let mut st = Writer { b: Vec::new() };
    st.put(btree_at, 8);
    st.put(heap_at, 8);
    msgs.push((0x11, st.b));
    for (name, it) in &g.attrs {
        msgs.push((0x0C, attribute_msg(name, it)));
    }
    object_header(w, &msgs)
}

fn write_file(root: &Group) -> Vec<u8> {
    let mut w = Writer { b: Vec::new() };
    // Superblock version 0 (96 bytes with the root symbol table entry).
    w.b.extend(b"\x89HDF\r\n\x1a\n");
    w.put(0, 4); // superblock, free-space, root group, reserved
    w.put(0, 1); // shared header version
    w.put(8, 1); // size of offsets
    w.put(8, 1); // size of lengths
    w.put(0, 1);
    w.put(4, 2); // group leaf node K
    w.put(16, 2); // group internal node K
    w.put(0, 4); // file consistency flags
    w.put(0, 8); // base address
    w.put(UNDEF, 8); // free-space info
    let eof_at = w.at();
    w.put(0, 8); // end of file address, patched below
    w.put(UNDEF, 8); // driver information
    let root_entry = w.at();
    w.put(0, 8); // link name offset
    w.put(0, 8); // object header, patched
    w.put(1, 4); // cache type: symbol table
    w.put(0, 4);
    w.put(0, 16); // scratch: B-tree and heap, patched
    let oh = write_group(&mut w, root);
    w.patch(root_entry + 8, oh, 8);
    // Cached B-tree and heap addresses of the root group.
    let r = Reader { b: &w.b };
    let stab = r
        .messages(oh)
        .ok()
        .and_then(|m| m.into_iter().find(|x| x.0 == 0x11))
        .map(|(_, at, _)| {
            (r.u(at, 8).unwrap_or(UNDEF), r.u(at + 8, 8).unwrap_or(UNDEF))
        });
    if let Some((bt, hp)) = stab {
        w.patch(root_entry + 24, bt, 8);
        w.patch(root_entry + 32, hp, 8);
    }
    let end = w.at();
    w.patch(eof_at, end, 8);
    w.b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_put_patch_wide_fields_and_c128_avoid_shift_overflow() {
        let mut w = Writer { b: Vec::new() };
        let val = 0x0102_0304_0506_0708_u64;
        w.put(val, 16);
        let mut expected = val.to_le_bytes().to_vec();
        expected.extend_from_slice(&[0_u8; 8]);
        assert_eq!(w.b, expected);

        let patched = 0x1122_3344_5566_7788_u64;
        w.patch(0, patched, 16);
        let mut expected_patched = patched.to_le_bytes().to_vec();
        expected_patched.extend_from_slice(&[0_u8; 8]);
        assert_eq!(w.b, expected_patched);

        let c128_msg = datatype_msg(&Data::C128(vec![1.0, -2.0]));
        assert_ne!(c128_msg, [] as [u8; 0]);

        let mut root = Group::default();
        root.dsets.insert(
            String::from("mode"),
            Item {
                dims: Some(vec![1]),
                data: Data::C128(vec![1.5, -2.5]),
            },
        );
        let bytes = write_file(&root);
        assert_eq!(&bytes[..8], b"\x89HDF\r\n\x1a\n");
        let re_bytes = 1.5_f64.to_le_bytes();
        let im_bytes = (-2.5_f64).to_le_bytes();
        let mut payload = Vec::with_capacity(16);
        payload.extend_from_slice(&re_bytes);
        payload.extend_from_slice(&im_bytes);
        assert!(bytes.windows(16).any(|w| w == payload.as_slice()));
    }

    #[test]
    fn round_trip_keeps_groups_attributes_and_datasets() {
        let mut root = Group::default();
        root.attrs.insert(
            "m".into(),
            Item {
                dims: None,
                data: Data::I32(vec![-2]),
            },
        );
        let mut cf = Group::default();
        cf.attrs.insert(
            "x_a".into(),
            Item {
                dims: None,
                data: Data::F64(vec![-0.5]),
            },
        );
        cf.dsets.insert(
            "f".into(),
            Item {
                dims: Some(vec![3]),
                data: Data::F64(vec![1.0, f64::MIN_POSITIVE, -3.25]),
            },
        );
        root.groups.insert("cf".into(), cf);
        let bytes = write_file(&root);
        let back = Reader { b: &bytes }.read_file().expect("read back");
        assert_eq!(back, root);
    }
}
