// SPDX-License-Identifier: GPL-3.0-or-later
//! Sequential unformatted input as gfortran performs it, for the OP4STARS
//! `.mesh` and per-temperature files (`kap/private/op_load.f:169,250,257`,
//! opened with `FORM='UNFORMATTED'`).
//!
//! # Record layout
//! gfortran writes each record as a 4-byte signed length marker, the data,
//! and the same marker again. A record longer than the largest subrecord
//! (2**31 - 9 bytes) is split into subrecords; a negative leading marker
//! means another subrecord of the same record follows, and the absolute
//! value is the subrecord's length. The OP4STARS files and MESA's OP cache
//! are little endian, which is gfortran's native order on the `x86_64` and
//! `aarch64` hosts MESA runs on, so markers and items are read little endian.
//!
//! # READ semantics
//! One READ statement consumes one record ([`SeqUnformatted::next_record`]).
//! Items are taken from its start in list order ([`Record::i32`],
//! [`Record::f32`]); the rest of the record is skipped, so a READ with an
//! empty list skips a whole record. Asking for more bytes than the record
//! holds is gfortran's "short record" error, which upstream, reading without
//! `iostat`, turns into a stop; here it is an error.

use std::borrow::Cow;

/// A whole sequential unformatted file held in memory, read record by
/// record.
pub(crate) struct SeqUnformatted {
    bytes: Vec<u8>,
    pos: usize,
}

impl SeqUnformatted {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0 }
    }

    fn marker(&mut self) -> Result<i32, &'static str> {
        let end = self.pos + 4;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or("end of file inside a record marker")?;
        self.pos = end;
        Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    /// The next record, its subrecords joined; an error at the end of the
    /// file or on a malformed marker.
    pub(crate) fn next_record(&mut self) -> Result<Record<'_>, &'static str> {
        if self.pos == self.bytes.len() {
            return Err("end of file");
        }
        let mut pieces: Vec<(usize, usize)> = Vec::with_capacity(1);
        loop {
            let lead = self.marker()?;
            if lead == i32::MIN {
                return Err("invalid record marker");
            }
            let len = usize::try_from(lead.unsigned_abs())
                .map_err(|_| "invalid record marker")?;
            let start = self.pos;
            let end = start + len;
            if end > self.bytes.len() {
                return Err("end of file inside a record");
            }
            self.pos = end;
            let trail = self.marker()?;
            if trail.unsigned_abs() != lead.unsigned_abs() {
                return Err("record markers disagree");
            }
            pieces.push((start, end));
            if lead >= 0 {
                break;
            }
        }
        let data = if let [(start, end)] = pieces[..] {
            Cow::Borrowed(&self.bytes[start..end])
        } else {
            Cow::Owned(
                pieces
                    .iter()
                    .flat_map(|&(s, e)| self.bytes[s..e].iter().copied())
                    .collect(),
            )
        };
        Ok(Record { data, pos: 0 })
    }
}

/// One record being read item by item.
pub(crate) struct Record<'a> {
    data: Cow<'a, [u8]>,
    pos: usize,
}

impl Record<'_> {
    fn word(&mut self) -> Result<[u8; 4], &'static str> {
        let end = self.pos + 4;
        let raw = self
            .data
            .get(self.pos..end)
            .ok_or("short record: the READ list is longer than the record")?;
        self.pos = end;
        Ok([raw[0], raw[1], raw[2], raw[3]])
    }

    /// A default-kind `INTEGER` item.
    pub(crate) fn i32(&mut self) -> Result<i32, &'static str> {
        self.word().map(i32::from_le_bytes)
    }

    /// A default-kind `REAL` item, bit pattern kept.
    pub(crate) fn f32(&mut self) -> Result<f32, &'static str> {
        self.word().map(f32::from_le_bytes)
    }

    /// A double-precision `REAL(dp)` item, bit pattern kept.
    pub(crate) fn f64(&mut self) -> Result<f64, &'static str> {
        let lo = self.word()?;
        let hi = self.word()?;
        Ok(f64::from_le_bytes([
            lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3],
        ]))
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_fortran_unformatted.rs"]
mod tests;
