// SPDX-License-Identifier: GPL-3.0-or-later
//! Datatype (message 0x0003) and dataspace (message 0x0001) decoding
//! (HDF5 File Format Specification version 3.0, sections IV.A.2.d and
//! IV.A.2.b).

use crate::io::{fmt, us, Cur};
use crate::Hdf5Error;

/// Byte order of an atomic type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    /// Little-endian.
    Le,
    /// Big-endian.
    Be,
    /// VAX mixed order (floating point only).
    Vax,
}

/// String padding (`H5T_str_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrPad {
    /// `H5T_STR_NULLTERM`.
    NullTerm,
    /// `H5T_STR_NULLPAD`.
    NullPad,
    /// `H5T_STR_SPACEPAD`.
    SpacePad,
}

/// A compound member.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    /// Member name.
    pub name: String,
    /// Byte offset in the compound element.
    pub offset: usize,
    /// Member type.
    pub dtype: Datatype,
}

/// A decoded HDF5 datatype.
#[derive(Debug, Clone, PartialEq)]
pub enum Datatype {
    /// Fixed-point (class 0) or bitfield (class 4) integer.
    Int {
        /// Element size, bytes.
        size: usize,
        /// Byte order.
        order: ByteOrder,
        /// Two's-complement signed.
        signed: bool,
        /// Bit offset of the value.
        offset: u16,
        /// Bit precision.
        precision: u16,
        /// Class 4 (bitfield).
        bitfield: bool,
    },
    /// Floating point (class 1).
    Float {
        /// Element size, bytes.
        size: usize,
        /// Byte order.
        order: ByteOrder,
        /// Bit offset of the value.
        offset: u16,
        /// Bit precision.
        precision: u16,
        /// Sign bit position.
        sign_pos: u8,
        /// Exponent bit position.
        exp_pos: u8,
        /// Exponent size, bits.
        exp_size: u8,
        /// Mantissa bit position.
        man_pos: u8,
        /// Mantissa size, bits.
        man_size: u8,
        /// Exponent bias.
        exp_bias: u32,
        /// Mantissa normalization (0 none, 1 MSB set, 2 implied MSB).
        norm: u8,
    },
    /// Fixed-length string (class 3).
    String {
        /// Length, bytes.
        size: usize,
        /// Padding.
        pad: StrPad,
        /// Character set (0 ASCII, 1 UTF-8).
        cset: u8,
    },
    /// Opaque (class 5).
    Opaque {
        /// Element size, bytes.
        size: usize,
        /// ASCII tag.
        tag: String,
    },
    /// Compound (class 6).
    Compound {
        /// Element size, bytes.
        size: usize,
        /// Members in stored order.
        members: Vec<Member>,
    },
    /// Reference (class 7).
    Reference {
        /// Element size, bytes.
        size: usize,
        /// Reference type (0 object, 1 dataset region, ...).
        kind: u8,
    },
    /// Enumeration (class 8).
    Enum {
        /// Base integer type.
        base: Box<Datatype>,
        /// Names and raw values (base-type bytes).
        values: Vec<(String, Vec<u8>)>,
    },
    /// Variable-length sequence (class 9, type 0).
    VlenSeq {
        /// Stored element size (length + heap ID), bytes.
        size: usize,
        /// Base type.
        base: Box<Datatype>,
    },
    /// Variable-length string (class 9, type 1).
    VlenStr {
        /// Stored element size (length + heap ID), bytes.
        size: usize,
        /// Padding.
        pad: StrPad,
        /// Character set.
        cset: u8,
    },
    /// Fixed-size array (class 10).
    Array {
        /// Dimensions.
        dims: Vec<u64>,
        /// Base type.
        base: Box<Datatype>,
    },
    /// Time (class 2), which libhdf5 cannot convert.
    Time {
        /// Element size, bytes.
        size: usize,
    },
}

impl Datatype {
    /// Element size in the file, bytes (variable-length elements are
    /// stored as a 4-byte length and a global heap ID).
    #[must_use]
    pub fn size(&self) -> usize {
        match self {
            Self::Int { size, .. }
            | Self::Float { size, .. }
            | Self::String { size, .. }
            | Self::Opaque { size, .. }
            | Self::Compound { size, .. }
            | Self::Reference { size, .. }
            | Self::Time { size }
            | Self::VlenSeq { size, .. }
            | Self::VlenStr { size, .. } => *size,
            Self::Enum { base, .. } => base.size(),
            Self::Array { dims, base } => {
                let n: u64 = dims.iter().product();
                usize::try_from(n).unwrap_or(usize::MAX).saturating_mul(base.size())
            }
        }
    }
}

fn order_of(bits0: u8, vax: bool) -> ByteOrder {
    if vax {
        ByteOrder::Vax
    } else if bits0 & 1 == 0 {
        ByteOrder::Le
    } else {
        ByteOrder::Be
    }
}

fn pad_of(v: u8) -> Result<StrPad, Hdf5Error> {
    Ok(match v {
        0 => StrPad::NullTerm,
        1 => StrPad::NullPad,
        2 => StrPad::SpacePad,
        _ => return Err(fmt("reserved HDF5 string padding")),
    })
}

/// A decoded datatype plus its stored element size.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dt {
    pub(crate) t: Datatype,
    pub(crate) size: usize,
}

/// Decodes a datatype message at the cursor.
pub(crate) fn decode(c: &mut Cur<'_>) -> Result<Dt, Hdf5Error> {
    let cv = c.u8()?;
    let class = cv & 0x0F;
    let version = cv >> 4;
    let f0 = c.u8()?;
    let f1 = c.u8()?;
    let _f2 = c.u8()?;
    let size = us(u64::from(c.u32()?))?;
    let t = match class {
        0 | 4 => {
            let offset = c.u16()?;
            let precision = c.u16()?;
            Datatype::Int {
                size,
                order: order_of(f0, false),
                signed: f0 & 0x08 != 0,
                offset,
                precision,
                bitfield: class == 4,
            }
        }
        1 => {
            let offset = c.u16()?;
            let precision = c.u16()?;
            let exp_pos = c.u8()?;
            let exp_size = c.u8()?;
            let man_pos = c.u8()?;
            let man_size = c.u8()?;
            let exp_bias = c.u32()?;
            Datatype::Float {
                size,
                order: order_of(f0, f0 & 0x40 != 0 && f0 & 1 != 0),
                offset,
                precision,
                sign_pos: f1,
                exp_pos,
                exp_size,
                man_pos,
                man_size,
                exp_bias,
                norm: (f0 >> 4) & 3,
            }
        }
        2 => {
            let _precision = c.u16()?;
            Datatype::Time { size }
        }
        3 => Datatype::String {
            size,
            pad: pad_of(f0 & 0x0F)?,
            cset: f0 >> 4,
        },
        5 => {
            let taglen = us(u64::from(f0))?;
            let tag = c.take(taglen)?;
            let n = tag.iter().position(|&x| x == 0).unwrap_or(tag.len());
            Datatype::Opaque {
                size,
                tag: String::from_utf8_lossy(&tag[..n]).into_owned(),
            }
        }
        6 => {
            let nmemb = usize::from(u16::from_le_bytes([f0, f1]));
            let mut members = Vec::with_capacity(nmemb);
            for _ in 0..nmemb {
                let start = c.p;
                let name = c.cstr()?;
                if version < 3 {
                    // Name padded to a multiple of 8 bytes (NUL included).
                    let used = c.p - start;
                    c.skip((8 - used % 8) % 8)?;
                }
                let offset = match version {
                    1 | 2 => us(u64::from(c.u32()?))?,
                    3 => {
                        let w = crate::io::limit_enc_size(size as u64);
                        us(c.uint(w)?)?
                    }
                    _ => return Err(fmt("bad HDF5 compound datatype version")),
                };
                let mut dims = Vec::new();
                if version == 1 {
                    let nd = usize::from(c.u8()?);
                    c.skip(3 + 4 + 4)?;
                    for k in 0..4 {
                        let d = c.u32()?;
                        if k < nd {
                            dims.push(u64::from(d));
                        }
                    }
                }
                let mt = decode(c)?;
                let dtype = if dims.is_empty() {
                    mt.t
                } else {
                    Datatype::Array {
                        dims,
                        base: Box::new(mt.t),
                    }
                };
                members.push(Member {
                    name: String::from_utf8_lossy(&name).into_owned(),
                    offset,
                    dtype,
                });
            }
            Datatype::Compound { size, members }
        }
        7 => Datatype::Reference {
            size,
            kind: f0 & 0x0F,
        },
        8 => {
            let nmemb = usize::from(u16::from_le_bytes([f0, f1]));
            let base = decode(c)?;
            let mut names = Vec::with_capacity(nmemb);
            for _ in 0..nmemb {
                let start = c.p;
                let name = c.cstr()?;
                if version < 3 {
                    let used = c.p - start;
                    c.skip((8 - used % 8) % 8)?;
                }
                names.push(String::from_utf8_lossy(&name).into_owned());
            }
            let mut values = Vec::with_capacity(nmemb);
            for name in names {
                values.push((name, c.take(base.size)?.to_vec()));
            }
            Datatype::Enum {
                base: Box::new(base.t),
                values,
            }
        }
        9 => {
            let kind = f0 & 0x0F;
            let pad = pad_of((f0 >> 4) & 0x0F)?;
            let cset = f1 & 0x0F;
            let base = decode(c)?;
            match kind {
                0 => Datatype::VlenSeq {
                    size,
                    base: Box::new(base.t),
                },
                1 => Datatype::VlenStr { size, pad, cset },
                _ => return Err(fmt("reserved HDF5 variable-length type")),
            }
        }
        10 => {
            let nd = usize::from(c.u8()?);
            if version < 3 {
                c.skip(3)?;
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u64::from(c.u32()?));
            }
            if version < 3 {
                c.skip(4 * nd)?; // permutation indices
            }
            let base = decode(c)?;
            Datatype::Array {
                dims,
                base: Box::new(base.t),
            }
        }
        // H5O__dtype_decode_helper: classes 0 to 10 only.
        _ => return Err(fmt(format!("unknown datatype class found: {class}"))),
    };
    Ok(Dt { t, size })
}

/// A decoded dataspace: `None` dims for a scalar, `Some(empty)` never; a
/// null dataspace has no elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dataspace {
    /// One element.
    Scalar,
    /// No elements (`H5S_NULL`).
    Null,
    /// Simple dataspace with dimensions in stored (C, slowest first) order.
    Simple(Vec<u64>),
}

impl Dataspace {
    /// Number of elements.
    #[must_use]
    pub fn n_elements(&self) -> u64 {
        match self {
            Self::Scalar => 1,
            Self::Null => 0,
            Self::Simple(d) => d.iter().product(),
        }
    }

    /// Dimensions in stored (C) order; empty for scalar and null.
    #[must_use]
    pub fn dims(&self) -> Vec<u64> {
        match self {
            Self::Simple(d) => d.clone(),
            _ => Vec::new(),
        }
    }
}

/// Decodes a dataspace message.
pub(crate) fn decode_space(c: &mut Cur<'_>) -> Result<Dataspace, Hdf5Error> {
    let version = c.u8()?;
    let rank = usize::from(c.u8()?);
    let flags = c.u8()?;
    let kind = match version {
        1 => {
            c.skip(5)?;
            u8::from(rank != 0)
        }
        2 => c.u8()?,
        _ => return Err(fmt("bad HDF5 dataspace version")),
    };
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.len()?);
    }
    if flags & 1 != 0 {
        for _ in 0..rank {
            c.len()?;
        }
    }
    Ok(match kind {
        0 => Dataspace::Scalar,
        1 => Dataspace::Simple(dims),
        2 => Dataspace::Null,
        _ => return Err(fmt("bad HDF5 dataspace type")),
    })
}
