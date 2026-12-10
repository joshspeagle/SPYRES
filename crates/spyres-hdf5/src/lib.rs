// SPDX-License-Identifier: GPL-3.0-or-later
//! A read-only Safe Rust reader of the HDF5 file format.
//!
//! MESA `26.4.1` reads HDF5 files through the HDF5 library (`forum_m`'s
//! `hdf5io_t` in `rates`, `colors`, `kap` and GYRE). The port cannot link
//! libhdf5 (`#165`: no FFI outside `spyres-crlibm-sys`), so this crate reads
//! the file format directly (HDF5 File Format Specification version 3.0)
//! and converts stored values to native types the way libhdf5 1.14.6 (the
//! MESA SDK `x86_64-linux-26.6.1` build) does. It has no dependencies
//! outside the workspace; DEFLATE is decoded by its own [`inflate`]
//! module.
//!
//! Supported:
//! - superblocks versions 0-3 (at offset 0 or after a user block),
//!   superblock extensions and shared object header message tables;
//! - object headers versions 1 and 2 with continuation blocks, shared
//!   (committed and SOHM) messages;
//! - groups: symbol tables (version 1 B-trees, symbol table nodes, local
//!   heaps), compact link messages, dense link storage (fractal heap and
//!   version 2 B-tree name index); hard, soft and external links (the
//!   target file found as `H5F_prefix_open_file` searches for it);
//! - attributes: compact (versions 1-3) and dense storage;
//! - dataspaces (scalar, simple, null), all datatype classes (decoded);
//! - layouts: compact, contiguous, external files, chunked with version 1
//!   B-tree, single-chunk, implicit, fixed array, extensible array and
//!   version 2 B-tree indices; fill values;
//! - filters: deflate, shuffle, fletcher32, nbit and scaleoffset, the
//!   filters the SDK's libhdf5 registers (it is built without szip, so a
//!   szip or third-party filter fails the read as it does in MESA);
//! - conversions to `f64`, `f32`, `i32`, `i64` (see [`convert`]), fixed
//!   strings as `H5T_NATIVE_CHARACTER` of a given length, variable-length
//!   strings, and compound members by name.
//!
//! Not supported (explicit [`Hdf5Error::Unsupported`]): virtual datasets.
//! Malformed files and reads that libhdf5 itself rejects give
//! [`Hdf5Error::Format`] with libhdf5's message.
//!
//! Names are listed in libhdf5's native iteration order for the name index
//! (`H5_INDEX_NAME`, `H5_ITER_NATIVE`), the order `hdf5io_t` uses: B-tree
//! order for symbol tables and dense storage, header message order for
//! compact links and attributes.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::items_after_statements,
    clippy::struct_field_names,
    clippy::doc_markdown,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::if_not_else,
    clippy::trivially_copy_pass_by_ref,
    clippy::cast_precision_loss
)]

mod btree;
mod chunkidx;
pub mod convert;
mod elink;
mod filters;
mod heap;
pub mod inflate;
mod io;
mod layout;
mod nbit;
mod ohdr;
mod scaleoffset;
pub mod types;

use std::fmt;

pub use convert::{Native, Values};
pub use types::{ByteOrder, Dataspace, Datatype, Member, StrPad};

use io::{fmt as ferr, us, Image, UNDEF};
use ohdr::{mt, Msg};

/// Errors of the reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hdf5Error {
    /// File system error.
    Io(String),
    /// Malformed or inconsistent file structure.
    Format(String),
    /// A valid feature this reader does not implement.
    Unsupported(String),
    /// A name that does not exist, or an object of the wrong kind.
    NotFound(String),
    /// A read whose result libhdf5 leaves undefined.
    Undefined(String),
}

impl fmt::Display for Hdf5Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "HDF5 I/O error: {m}"),
            Self::Format(m) => write!(f, "HDF5 format error: {m}"),
            Self::Unsupported(m) => write!(f, "HDF5 feature not supported: {m}"),
            Self::NotFound(m) => write!(f, "HDF5 object not found: {m}"),
            Self::Undefined(m) => write!(f, "HDF5 read undefined: {m}"),
        }
    }
}

impl std::error::Error for Hdf5Error {}

/// `H5D_TEMP_BUF_SIZE`: the default type-conversion buffer, bytes.
const TCONV_BUF: usize = 1024 * 1024;

/// An open HDF5 file (the whole file is held in memory). Cloning is cheap:
/// clones share the file image.
#[derive(Debug, Clone)]
pub struct File {
    inner: std::sync::Arc<FileImage>,
}

/// The parsed image behind a [`File`].
#[derive(Debug)]
pub struct FileImage {
    img: Image,
    root: u64,
    /// (message types, heap address) of each shared-message index.
    sohm: Vec<(u16, u64)>,
    /// The name the file was opened with (`None` for an in-memory image).
    name: Option<std::path::PathBuf>,
}

impl std::ops::Deref for File {
    type Target = FileImage;
    fn deref(&self) -> &FileImage {
        &self.inner
    }
}

/// The kind of object a link points to (`H5O_type_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectType {
    /// Group.
    Group,
    /// Dataset.
    Dataset,
    /// Committed datatype.
    Datatype,
}

impl File {
    /// Opens and reads the file at `path`.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, Hdf5Error> {
        let p = path.as_ref();
        let bytes =
            std::fs::read(p).map_err(|e| Hdf5Error::Io(format!("{}: {e}", p.display())))?;
        Self::parse(bytes, Some(p.to_path_buf()))
    }

    /// Reads a file image.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Hdf5Error> {
        Self::parse(bytes, None)
    }

    fn parse(bytes: Vec<u8>, name: Option<std::path::PathBuf>) -> Result<Self, Hdf5Error> {
        const SIG: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
        let mut at = 0_usize;
        loop {
            if bytes.get(at..at + 8) == Some(SIG.as_slice()) {
                break;
            }
            at = if at == 0 { 512 } else { at * 2 };
            if at + 8 > bytes.len() {
                return Err(ferr("no HDF5 superblock signature"));
            }
        }
        let version = bytes[at + 8];
        let mut img = Image {
            bytes,
            so: 8,
            sl: 8,
            base: 0,
        };
        let (root, ext) = match version {
            0 | 1 => {
                let so = usize::from(img.bytes[at + 13]);
                let sl = usize::from(img.bytes[at + 14]);
                img.so = so;
                img.sl = sl;
                let fixed = if version == 0 { 24 } else { 28 };
                let mut c = io::Cur::new(&img.bytes[at + fixed..], so, sl);
                let base = c.addr()?;
                let _free = c.addr()?;
                let _eof = c.addr()?;
                let _driver = c.addr()?;
                // Root group symbol table entry.
                let _name = c.len()?;
                let root = c.addr()?;
                img.base = if base == UNDEF || base != at as u64 { at as u64 } else { base };
                (root, UNDEF)
            }
            2 | 3 => {
                let so = usize::from(img.bytes[at + 9]);
                let sl = usize::from(img.bytes[at + 10]);
                img.so = so;
                img.sl = sl;
                let mut c = io::Cur::new(&img.bytes[at + 12..], so, sl);
                let base = c.addr()?;
                let ext = c.addr()?;
                let _eof = c.addr()?;
                let root = c.addr()?;
                let n = 12 + c.p;
                io::check_sum(
                    img.bytes.get(at..at + n + 4).ok_or_else(|| ferr("truncated superblock"))?,
                    "HDF5 superblock",
                )?;
                img.base = if base == UNDEF || base != at as u64 { at as u64 } else { base };
                (root, ext)
            }
            // H5F__cache_superblock_deserialize: versions 0 to 3 only.
            _ => return Err(ferr(format!("bad superblock version number {version}"))),
        };
        // H5F__superblock_prefix_decode (H5Fsuper_cache.c:187-192).
        if ![2, 4, 8, 16, 32].contains(&img.so) {
            return Err(ferr("bad byte number in an address"));
        }
        if ![2, 4, 8, 16, 32].contains(&img.sl) {
            return Err(ferr("bad byte number for object size"));
        }
        let mut sohm = Vec::new();
        if ext != UNDEF {
            for m in ohdr::read(&img, ext)? {
                if m.ty == 0x0F {
                    let mut c = img.cur_of(&m.data);
                    c.u8()?;
                    let table = c.addr()?;
                    let n = usize::from(c.u8()?);
                    let mut t = img.cur(table)?;
                    t.sig(b"SMTB")?;
                    for _ in 0..n {
                        t.skip(2)?;
                        let types = t.u16()?;
                        t.skip(4 + 2 + 2 + 2)?;
                        let _index = t.addr()?;
                        let heap = t.addr()?;
                        sohm.push((types, heap));
                    }
                }
            }
        }
        Ok(Self {
            inner: std::sync::Arc::new(FileImage {
                img,
                root,
                sohm,
                name,
            }),
        })
    }

    /// The root group.
    pub fn root(&self) -> Result<Group, Hdf5Error> {
        Group::at(self, self.root, "/")
    }

    /// The body of message `m` of type `ty`, resolving shared messages.
    fn body(&self, ty: u16, m: &Msg) -> Result<Vec<u8>, Hdf5Error> {
        if !m.is_shared() {
            return Ok(m.data.clone());
        }
        self.shared(ty, &m.data)
    }

    /// Resolves a shared-message encoding to the body of the target message.
    fn shared(&self, ty: u16, data: &[u8]) -> Result<Vec<u8>, Hdf5Error> {
        let mut c = self.img.cur_of(data);
        let version = c.u8()?;
        let kind = if version >= 2 {
            c.u8()?
        } else {
            c.u8()?;
            2
        };
        if version == 1 {
            c.skip(6)?;
            c.len()?; // local heap address field of the old entry
        }
        if kind == 1 && version >= 3 {
            let id = c.take(8)?;
            // H5SM__get_index: the first index whose types include `ty`
            // (the old fill message shares under the new type).
            let flag_ty = if ty == mt::FILL_OLD { mt::FILL } else { ty };
            let heap = self
                .sohm
                .iter()
                .find(|(types, _)| types & (1 << flag_ty) != 0)
                .map(|&(_, h)| h)
                .ok_or_else(|| ferr("shared message without a matching SOHM index"))?;
            let fh = heap::FractalHeap::open(&self.img, heap)?;
            return fh.get(&self.img, id);
        }
        let addr = c.addr()?;
        let msgs = ohdr::read(&self.img, addr)?;
        let m = msgs
            .iter()
            .find(|m| m.ty == ty)
            .ok_or_else(|| ferr("shared message target lacks the message"))?;
        self.body(ty, m)
    }

    fn object_type(&self, addr: u64) -> Result<ObjectType, Hdf5Error> {
        let msgs = ohdr::read(&self.img, addr)?;
        let has = |t: u16| msgs.iter().any(|m| m.ty == t);
        // H5O__obj_class_real: group, then dataset, then datatype.
        if has(mt::SYMBOL_TABLE) || has(mt::LINK_INFO) {
            Ok(ObjectType::Group)
        } else if has(mt::DATATYPE) && has(mt::DATASPACE) {
            Ok(ObjectType::Dataset)
        } else if has(mt::DATATYPE) {
            Ok(ObjectType::Datatype)
        } else {
            Err(ferr("unknown HDF5 object class"))
        }
    }
}

/// A link: name and target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkTarget {
    /// Object header address.
    Hard(u64),
    /// Path within the file.
    Soft(String),
    /// External link: file name, object path, and the version and flags
    /// byte of the link value.
    External(String, String, u8),
    /// User-defined link of the given type.
    User(u8),
}

/// A group of an open file.
#[derive(Debug)]
pub struct Group {
    file: File,
    addr: u64,
    path: String,
    msgs: Vec<Msg>,
}

fn decode_link(img: &Image, data: &[u8]) -> Result<(String, LinkTarget), Hdf5Error> {
    let mut c = img.cur_of(data);
    if c.u8()? != 1 {
        return Err(ferr("bad HDF5 link message version"));
    }
    let flags = c.u8()?;
    let ty = if flags & 0x08 != 0 { c.u8()? } else { 0 };
    if flags & 0x04 != 0 {
        c.skip(8)?;
    }
    if flags & 0x10 != 0 {
        c.skip(1)?;
    }
    let nlen = us(c.uint(1 << (flags & 0x03))?)?;
    let name = String::from_utf8_lossy(c.take(nlen)?).into_owned();
    let target = match ty {
        0 => LinkTarget::Hard(c.addr()?),
        1 => {
            let l = usize::from(c.u16()?);
            LinkTarget::Soft(String::from_utf8_lossy(c.take(l)?).into_owned())
        }
        64 => {
            let l = usize::from(c.u16()?);
            let body = c.take(l)?;
            let parts: Vec<&[u8]> = body.get(1..).unwrap_or(&[]).split(|&b| b == 0).collect();
            LinkTarget::External(
                String::from_utf8_lossy(parts.first().copied().unwrap_or(&[])).into_owned(),
                String::from_utf8_lossy(parts.get(1).copied().unwrap_or(&[])).into_owned(),
                body.first().copied().unwrap_or(0),
            )
        }
        t => LinkTarget::User(t),
    };
    Ok((name, target))
}

impl Group {
    fn at(file: &File, addr: u64, path: &str) -> Result<Self, Hdf5Error> {
        let msgs = ohdr::read(&file.img, addr)?;
        Ok(Self {
            file: file.clone(),
            addr,
            path: path.to_string(),
            msgs,
        })
    }

    /// The group's path from the root.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// All links in native name-index order.
    pub fn links(&self) -> Result<Vec<(String, LinkTarget)>, Hdf5Error> {
        let img = &self.file.img;
        if let Some(m) = self.msgs.iter().find(|m| m.ty == mt::SYMBOL_TABLE) {
            let mut c = img.cur_of(&m.data);
            let bt = c.addr()?;
            let heap = c.addr()?;
            let data = heap::local_heap_data(img, heap)?;
            return btree::group_entries(img, bt)?
                .into_iter()
                .map(|e| {
                    let n = heap::local_heap_str(img, data, e.name_off)?;
                    let target = match e.soft {
                        Some(off) => LinkTarget::Soft(
                            String::from_utf8_lossy(&heap::local_heap_str(img, data, off)?)
                                .into_owned(),
                        ),
                        None => LinkTarget::Hard(e.ohdr),
                    };
                    Ok((String::from_utf8_lossy(&n).into_owned(), target))
                })
                .collect();
        }
        if let Some(m) = self.msgs.iter().find(|m| m.ty == mt::LINK_INFO) {
            let mut c = img.cur_of(&m.data);
            c.u8()?;
            let flags = c.u8()?;
            if flags & 1 != 0 {
                c.skip(8)?;
            }
            let fheap = c.addr()?;
            let name_bt = c.addr()?;
            if fheap != UNDEF {
                let fh = heap::FractalHeap::open(img, fheap)?;
                return btree::v2_records(img, name_bt)?
                    .into_iter()
                    .map(|r| decode_link(img, &fh.get(img, &r[4..])?))
                    .collect();
            }
        }
        self.msgs
            .iter()
            .filter(|m| m.ty == mt::LINK)
            .map(|m| decode_link(img, &m.data))
            .collect()
    }

    /// The file and object header address a link of this group points to
    /// (`H5G__traverse_real`; at most `H5L_NUM_LINKS` = 16 soft or external
    /// links are followed).
    fn resolve(&self, target: &LinkTarget, depth: u32) -> Result<(File, u64), Hdf5Error> {
        if depth > 16 && !matches!(target, LinkTarget::Hard(_)) {
            return Err(ferr("too many links"));
        }
        match target {
            LinkTarget::Hard(a) => Ok((self.file.clone(), *a)),
            LinkTarget::Soft(p) => {
                let start = if p.starts_with('/') {
                    self.file.root()?
                } else {
                    Group::at(&self.file, self.addr, &self.path)?
                };
                start.lookup(p, depth + 1)
            }
            LinkTarget::External(f, p, flags) => {
                // H5L__extern_traverse (H5Lexternal.c): version 0, no flags.
                if (flags >> 4) & 0x0F > 0 {
                    return Err(ferr("bad version number for external link"));
                }
                if flags & 0x0F != 0 {
                    return Err(ferr("bad flags for external link"));
                }
                let ext = elink::open_external(&self.file, f)?;
                ext.root()?.lookup(p, depth + 1)
            }
            LinkTarget::User(t) => Err(ferr(format!("link class {t} is not registered"))),
        }
    }

    fn lookup(&self, path: &str, depth: u32) -> Result<(File, u64), Hdf5Error> {
        let mut file = self.file.clone();
        let mut addr = self.addr;
        let mut cur_path = self.path.clone();
        for comp in path.split('/').filter(|s| !s.is_empty() && *s != ".") {
            let g = Group::at(&file, addr, &cur_path)?;
            let target = g
                .links()?
                .into_iter()
                .find(|(n, _)| n == comp)
                .map(|(_, t)| t)
                .ok_or_else(|| Hdf5Error::NotFound(format!("{cur_path}/{comp}")))?;
            (file, addr) = g.resolve(&target, depth)?;
            cur_path = format!("{}/{comp}", cur_path.trim_end_matches('/'));
        }
        Ok((file, addr))
    }

    /// Names of the links whose targets are objects of type `kind`, in
    /// native order (`hdf5io_t%group_names` / `%dset_names`).
    pub fn names_of(&self, kind: ObjectType) -> Result<Vec<String>, Hdf5Error> {
        let mut out = Vec::new();
        for (name, t) in self.links()? {
            let (f, a) = self.resolve(&t, 0)?;
            if f.object_type(a)? == kind {
                out.push(name);
            }
        }
        Ok(out)
    }

    /// Names of the subgroups.
    pub fn group_names(&self) -> Result<Vec<String>, Hdf5Error> {
        self.names_of(ObjectType::Group)
    }

    /// Names of the datasets.
    pub fn dataset_names(&self) -> Result<Vec<String>, Hdf5Error> {
        self.names_of(ObjectType::Dataset)
    }

    /// The type of the object at `path`, or `None` if no link exists.
    pub fn exists(&self, path: &str) -> Result<Option<ObjectType>, Hdf5Error> {
        match self.lookup(path, 0) {
            Ok((f, a)) => Ok(Some(f.object_type(a)?)),
            Err(Hdf5Error::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The subgroup at `path`.
    pub fn group(&self, path: &str) -> Result<Group, Hdf5Error> {
        let (f, a) = self.lookup(path, 0)?;
        if f.object_type(a)? != ObjectType::Group {
            return Err(Hdf5Error::NotFound(format!("{path} is not a group")));
        }
        Group::at(&f, a, &format!("{}/{path}", self.path.trim_end_matches('/')))
    }

    /// The dataset at `path`.
    pub fn dataset(&self, path: &str) -> Result<Dataset, Hdf5Error> {
        let (f, a) = self.lookup(path, 0)?;
        if f.object_type(a)? != ObjectType::Dataset {
            return Err(Hdf5Error::NotFound(format!("{path} is not a dataset")));
        }
        Dataset::at(&f, a)
    }

    /// The attributes of this group, in native order.
    pub fn attributes(&self) -> Result<Vec<Attribute>, Hdf5Error> {
        attributes(&self.file, &self.msgs)
    }

    /// Attribute names in native order.
    pub fn attr_names(&self) -> Result<Vec<String>, Hdf5Error> {
        Ok(self.attributes()?.into_iter().map(|a| a.name).collect())
    }

    /// The attribute `name`.
    pub fn attr(&self, name: &str) -> Result<Attribute, Hdf5Error> {
        self.attributes()?
            .into_iter()
            .find(|a| a.name == name)
            .ok_or_else(|| Hdf5Error::NotFound(format!("attribute {name}")))
    }
}

fn attributes(file: &File, msgs: &[Msg]) -> Result<Vec<Attribute>, Hdf5Error> {
    let img = &file.img;
    let mut out = Vec::new();
    for m in msgs.iter().filter(|m| m.ty == mt::ATTRIBUTE) {
        let body = file.body(mt::ATTRIBUTE, m)?;
        out.push(Attribute::decode(file, &body)?);
    }
    if let Some(m) = msgs.iter().find(|m| m.ty == mt::ATTR_INFO) {
        let mut c = img.cur_of(&m.data);
        c.u8()?;
        let flags = c.u8()?;
        if flags & 1 != 0 {
            c.skip(2)?;
        }
        let fheap = c.addr()?;
        let name_bt = c.addr()?;
        if fheap != UNDEF {
            let fh = heap::FractalHeap::open(img, fheap)?;
            for r in btree::v2_records(img, name_bt)? {
                let id = &r[..8];
                let mflags = r[8];
                let body = if mflags & 0x02 != 0 {
                    let mut enc = vec![3_u8, 1];
                    enc.extend_from_slice(id);
                    file.shared(mt::ATTRIBUTE, &enc)?
                } else {
                    fh.get(img, id)?
                };
                out.push(Attribute::decode(file, &body)?);
            }
        }
    }
    Ok(out)
}

/// A decoded attribute with its raw data.
#[derive(Debug, Clone)]
pub struct Attribute {
    /// Name.
    pub name: String,
    /// Datatype.
    pub dtype: Datatype,
    /// Dataspace.
    pub space: Dataspace,
    raw: Vec<u8>,
}

impl Attribute {
    fn decode(file: &File, d: &[u8]) -> Result<Self, Hdf5Error> {
        let img = &file.img;
        let mut c = img.cur_of(d);
        let version = c.u8()?;
        let flags = if version >= 2 { c.u8()? } else {
            c.u8()?;
            0
        };
        let name_len = usize::from(c.u16()?);
        let dt_size = usize::from(c.u16()?);
        let ds_size = usize::from(c.u16()?);
        if version >= 3 {
            c.u8()?;
        }
        let pad = |n: usize| if version < 2 { n.div_ceil(8) * 8 } else { n };
        let name_b = c.take(pad(name_len))?;
        let name = String::from_utf8_lossy(&name_b[..name_len.saturating_sub(1)]).into_owned();
        let dt_b = c.take(pad(dt_size))?.to_vec();
        let ds_b = c.take(pad(ds_size))?.to_vec();
        let dt_body = if flags & 0x01 != 0 {
            file.shared(mt::DATATYPE, &dt_b)?
        } else {
            dt_b
        };
        let ds_body = if flags & 0x02 != 0 {
            file.shared(mt::DATASPACE, &ds_b)?
        } else {
            ds_b
        };
        let dt = types::decode(&mut img.cur_of(&dt_body))?;
        let space = types::decode_space(&mut img.cur_of(&ds_body))?;
        let n = us(space.n_elements())? * dt.size;
        let raw = c.take(n)?.to_vec();
        Ok(Self {
            name,
            dtype: dt.t,
            space,
            raw,
        })
    }

    /// Dimensions in stored (C) order; empty for a scalar.
    #[must_use]
    pub fn shape(&self) -> Vec<u64> {
        self.space.dims()
    }

    /// Converts the values to a native type.
    pub fn read(&self, to: Native) -> Result<Values, Hdf5Error> {
        convert::convert(&self.dtype, &self.raw, us(self.space.n_elements())?, to, None)
    }

    /// The values as `f64`.
    pub fn read_f64(&self) -> Result<Vec<f64>, Hdf5Error> {
        match self.read(Native::F64)? {
            Values::F64(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// The values as `i32`.
    pub fn read_i32(&self) -> Result<Vec<i32>, Hdf5Error> {
        match self.read(Native::I32)? {
            Values::I32(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// Fixed-length strings converted to `H5T_NATIVE_CHARACTER` of length
    /// `len` (space padded).
    pub fn read_fixed_strings(&self, len: usize) -> Result<Vec<Vec<u8>>, Hdf5Error> {
        fixed_strings(&self.dtype, &self.raw, us(self.space.n_elements())?, len)
    }

    /// Raw stored bytes.
    #[must_use]
    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// Variable-length strings (needs the file for the global heap).
    pub fn read_vlen_strings(&self, file: &File) -> Result<Vec<Vec<u8>>, Hdf5Error> {
        vlen_strings(file, &self.dtype, &self.raw, us(self.space.n_elements())?)
    }
}

/// `H5T__conv_s_s` to a Fortran `H5T_NATIVE_CHARACTER` of length `len`
/// (ASCII, space padded), or a copy when the types are identical.
fn fixed_strings(dt: &Datatype, raw: &[u8], n: usize, len: usize) -> Result<Vec<Vec<u8>>, Hdf5Error> {
    let Datatype::String { size, pad, cset } = *dt else {
        // H5T_path_find finds no conversion function (H5T.c).
        return Err(ferr(format!("no appropriate function for conversion path from {dt:?} to a fixed string")));
    };
    if cset != 0 {
        return Err(ferr("The library doesn't convert between strings of ASCII and UTF"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = &raw[i * size..(i + 1) * size];
        if pad == StrPad::SpacePad && size == len {
            out.push(s.to_vec());
            continue;
        }
        let nchars = match pad {
            StrPad::NullTerm | StrPad::NullPad => {
                s.iter().take(len.min(size)).take_while(|&&b| b != 0).count()
            }
            StrPad::SpacePad => {
                let mut k = size;
                while k > 0 && s[k - 1] == b' ' {
                    k -= 1;
                }
                k.min(len)
            }
        };
        let mut d = s[..nchars].to_vec();
        d.resize(len, b' ');
        out.push(d);
    }
    Ok(out)
}

fn vlen_strings(file: &File, dt: &Datatype, raw: &[u8], n: usize) -> Result<Vec<Vec<u8>>, Hdf5Error> {
    let Datatype::VlenStr { size, .. } = *dt else {
        return Err(ferr("no appropriate function for conversion path to a variable-length string"));
    };
    let img = &file.img;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut c = img.cur_of(&raw[i * size..(i + 1) * size]);
        let len = us(u64::from(c.u32()?))?;
        let addr = c.addr()?;
        let idx = c.u32()?;
        if addr == UNDEF || addr == 0 {
            out.push(Vec::new());
            continue;
        }
        let obj = heap::global_heap_object(img, addr, idx)?;
        out.push(obj.get(..len).ok_or_else(|| ferr("short vlen string"))?.to_vec());
    }
    Ok(out)
}

/// A dataset of an open file.
#[derive(Debug)]
pub struct Dataset {
    file: File,
    dtype: Datatype,
    elem_size: usize,
    space: Dataspace,
    max_dims: Vec<u64>,
    layout: layout::Layout,
    pipeline: Option<filters::Pipeline>,
    fill: layout::Fill,
    external: Option<Vec<layout::ExtSlot>>,
    attrs: Vec<Msg>,
}

impl Dataset {
    fn at(file: &File, addr: u64) -> Result<Self, Hdf5Error> {
        let img = &file.img;
        let msgs = ohdr::read(img, addr)?;
        let get = |t: u16| msgs.iter().find(|m| m.ty == t);
        let dtm = get(mt::DATATYPE).ok_or_else(|| ferr("dataset without datatype"))?;
        let dt = types::decode(&mut img.cur_of(&file.body(mt::DATATYPE, dtm)?))?;
        let dsm = get(mt::DATASPACE).ok_or_else(|| ferr("dataset without dataspace"))?;
        let ds_body = file.body(mt::DATASPACE, dsm)?;
        let space = types::decode_space(&mut img.cur_of(&ds_body))?;
        let max_dims = max_dims(img, &ds_body)?;
        let lm = get(mt::LAYOUT).ok_or_else(|| ferr("dataset without layout"))?;
        let layout = layout::decode(img, &lm.data)?;
        let pipeline = match get(mt::FILTERS) {
            Some(m) => Some(filters::decode_pipeline(&mut img.cur_of(&file.body(mt::FILTERS, m)?))?),
            None => None,
        };
        let new_fill = match get(mt::FILL) {
            Some(m) => Some(file.body(mt::FILL, m)?),
            None => None,
        };
        let old_fill = match get(mt::FILL_OLD) {
            Some(m) => Some(file.body(mt::FILL_OLD, m)?),
            None => None,
        };
        let fill = layout::decode_fill(new_fill.as_deref(), old_fill.as_deref())?;
        let external = match get(mt::EXTERNAL) {
            Some(m) => Some(layout::decode_external(img, &m.data)?),
            None => None,
        };
        let attrs = msgs
            .iter()
            .filter(|m| m.ty == mt::ATTRIBUTE || m.ty == mt::ATTR_INFO)
            .cloned()
            .collect();
        Ok(Self {
            file: file.clone(),
            elem_size: dt.size,
            dtype: dt.t,
            space,
            max_dims,
            layout,
            pipeline,
            fill,
            external,
            attrs,
        })
    }

    /// The stored datatype.
    #[must_use]
    pub fn dtype(&self) -> &Datatype {
        &self.dtype
    }

    /// The dataspace.
    #[must_use]
    pub fn space(&self) -> &Dataspace {
        &self.space
    }

    /// Dimensions in stored (C, slowest first) order; empty for a scalar.
    /// The HDF5 Fortran interface reports them reversed.
    #[must_use]
    pub fn shape(&self) -> Vec<u64> {
        self.space.dims()
    }

    /// The dataset's attributes in native order.
    pub fn attributes(&self) -> Result<Vec<Attribute>, Hdf5Error> {
        attributes(&self.file, &self.attrs)
    }

    /// All elements as raw stored bytes, row-major.
    pub fn read_raw(&self) -> Result<Vec<u8>, Hdf5Error> {
        let dims = self.space.dims();
        let spec = layout::ReadSpec {
            dims: &dims,
            max_dims: &self.max_dims,
            n_elements: self.space.n_elements(),
            elem_size: self.elem_size,
            layout: &self.layout,
            pipeline: self.pipeline.as_ref(),
            fill: &self.fill,
            external: self.external.as_deref(),
        };
        layout::read_raw(&self.file.img, &spec)
    }

    /// The element groups libhdf5 converts in one `H5T_convert` call each
    /// (`H5D__scatgath_read`): strips of `1 MiB / max(source, target
    /// size)` elements, per chunk for chunked layouts (chunks in row-major
    /// chunk order, elements in row-major order inside the chunk).
    fn conversion_calls(&self, target_size: usize) -> Vec<Vec<usize>> {
        let n = self.space.n_elements() as usize;
        let strip = (TCONV_BUF / self.elem_size.max(target_size)).max(1);
        let dims = self.space.dims();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut push = |g: Vec<usize>| {
            for s in g.chunks(strip) {
                groups.push(s.to_vec());
            }
        };
        match &self.layout {
            layout::Layout::Chunked { dims: cd, .. } if !dims.is_empty() => {
                let nd = dims.len();
                let nch: Vec<u64> = (0..nd).map(|i| dims[i].div_ceil(cd[i])).collect();
                let total: u64 = nch.iter().product();
                for lin in 0..total {
                    let mut rem = lin;
                    let mut scaled = vec![0_u64; nd];
                    for i in (0..nd).rev() {
                        scaled[i] = rem % nch[i];
                        rem /= nch[i];
                    }
                    let mut g = Vec::new();
                    let ext: Vec<u64> = (0..nd).map(|i| cd[i].min(dims[i] - scaled[i] * cd[i])).collect();
                    let cnt: u64 = ext.iter().product();
                    for k in 0..cnt {
                        let mut r = k;
                        let mut idx = 0_u64;
                        let mut stride = 1_u64;
                        let mut pos = vec![0_u64; nd];
                        for i in (0..nd).rev() {
                            pos[i] = r % ext[i];
                            r /= ext[i];
                        }
                        for i in (0..nd).rev() {
                            idx += (scaled[i] * cd[i] + pos[i]) * stride;
                            stride *= dims[i];
                        }
                        g.push(idx as usize);
                    }
                    push(g);
                }
            }
            _ => push((0..n).collect()),
        }
        groups
    }

    /// Reads and converts all elements to a native type.
    pub fn read(&self, to: Native) -> Result<Values, Hdf5Error> {
        let raw = self.read_raw()?;
        let n = us(self.space.n_elements())?;
        let calls = self.conversion_calls(match to {
            Native::F64 | Native::I64 => 8,
            Native::F32 | Native::I32 => 4,
        });
        convert::convert(&self.dtype, &raw, n, to, Some(&calls))
    }

    /// All elements as `f64` (`H5T_NATIVE_DOUBLE`), row-major.
    pub fn read_f64(&self) -> Result<Vec<f64>, Hdf5Error> {
        match self.read(Native::F64)? {
            Values::F64(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// All elements as `f32` (`H5T_NATIVE_FLOAT`), row-major.
    pub fn read_f32(&self) -> Result<Vec<f32>, Hdf5Error> {
        match self.read(Native::F32)? {
            Values::F32(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// All elements as `i32` (`H5T_NATIVE_INT`), row-major.
    pub fn read_i32(&self) -> Result<Vec<i32>, Hdf5Error> {
        match self.read(Native::I32)? {
            Values::I32(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// All elements as `i64`, row-major.
    pub fn read_i64(&self) -> Result<Vec<i64>, Hdf5Error> {
        match self.read(Native::I64)? {
            Values::I64(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    /// Fixed-length strings as `H5T_NATIVE_CHARACTER` of length `len`.
    pub fn read_fixed_strings(&self, len: usize) -> Result<Vec<Vec<u8>>, Hdf5Error> {
        let raw = self.read_raw()?;
        fixed_strings(&self.dtype, &raw, us(self.space.n_elements())?, len)
    }

    /// Variable-length strings.
    pub fn read_vlen_strings(&self) -> Result<Vec<Vec<u8>>, Hdf5Error> {
        let raw = self.read_raw()?;
        vlen_strings(&self.file, &self.dtype, &raw, us(self.space.n_elements())?)
    }

    /// The named members of a compound dataset, each converted to `f64`
    /// (`H5T__conv_struct` matches members by name).
    pub fn read_compound_f64(&self, names: &[&str]) -> Result<Vec<Vec<f64>>, Hdf5Error> {
        let Datatype::Compound { size, members } = &self.dtype else {
            return Err(ferr("no appropriate function for conversion path to a compound type"));
        };
        let raw = self.read_raw()?;
        let n = us(self.space.n_elements())?;
        names
            .iter()
            .map(|nm| {
                let m = members
                    .iter()
                    .find(|m| m.name == *nm)
                    .ok_or_else(|| Hdf5Error::NotFound(format!("compound member {nm}")))?;
                let ms = m.dtype.size();
                let mut sub = Vec::with_capacity(n * ms);
                for i in 0..n {
                    sub.extend_from_slice(&raw[i * size + m.offset..i * size + m.offset + ms]);
                }
                match convert::convert(&m.dtype, &sub, n, Native::F64, None)? {
                    Values::F64(v) => Ok(v),
                    _ => unreachable!(),
                }
            })
            .collect()
    }
}

/// Maximum dimensions of a dataspace message (`u64::MAX` = unlimited),
/// or the current dimensions when none are stored.
fn max_dims(img: &Image, d: &[u8]) -> Result<Vec<u64>, Hdf5Error> {
    let mut c = img.cur_of(d);
    let version = c.u8()?;
    let rank = usize::from(c.u8()?);
    let flags = c.u8()?;
    if version == 1 {
        c.skip(5)?;
    } else {
        c.u8()?;
    }
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.len()?);
    }
    if flags & 1 == 0 {
        return Ok(dims);
    }
    let mut maxd = Vec::with_capacity(rank);
    for _ in 0..rank {
        let v = c.len()?;
        let all_ones = if img.sl >= 8 { u64::MAX } else { (1_u64 << (8 * img.sl)) - 1 };
        maxd.push(if v == all_ones { u64::MAX } else { v });
    }
    Ok(maxd)
}
