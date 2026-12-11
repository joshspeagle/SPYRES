// SPDX-License-Identifier: GPL-3.0-or-later
//! Sequential unformatted files as gfortran reads and writes them, for the
//! `rates` caches (`jina_reaclib.bin`, `rates/private/reaclib_input.f90:91-218`;
//! `weakreactions.bin`, `rates/private/load_weak.f90:174-368`; the rate-table
//! caches of `rates/private/rates_support.f90:352-515`).
//!
//! # Record layout
//! gfortran writes each record as a 4-byte signed length marker, the data and
//! the same marker again. A record longer than the largest subrecord
//! (`2**31 - 9` bytes) is split into subrecords; a negative leading marker
//! means another subrecord of the same record follows. The caches are written
//! in the host's native (little-endian) order, as on the `x86_64` and
//! `aarch64` hosts MESA runs on.
//!
//! # READ semantics
//! One READ statement consumes one record ([`SeqUnformattedReader::next_record`]).
//! Items are taken from its start in list order; the rest of the record is
//! skipped. Asking for more bytes than the record holds is gfortran's "short
//! record" error (`iostat /= 0`).

use std::borrow::Cow;

/// Largest subrecord gfortran writes (`max_subrecord_length`, libgfortran
/// `io/unix.c`, `2**31 - 9`).
const MAX_SUBRECORD: usize = 2_147_483_639;

/// A whole sequential unformatted file held in memory, read record by record.
#[derive(Debug, Clone)]
pub struct SeqUnformattedReader {
    bytes: Vec<u8>,
    pos: usize,
}

/// Error of an unformatted READ (`iostat /= 0` upstream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnformattedError(pub &'static str);

impl std::fmt::Display for UnformattedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for UnformattedError {}

impl SeqUnformattedReader {
    /// Reader positioned at the start of `bytes`.
    #[must_use]
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0 }
    }

    fn marker(&mut self) -> Result<i32, UnformattedError> {
        let end = self.pos + 4;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or(UnformattedError("end of file inside a record marker"))?;
        self.pos = end;
        Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    /// The next record, its subrecords joined.
    ///
    /// # Errors
    /// At the end of the file or on a malformed marker.
    pub fn next_record(
        &mut self,
    ) -> Result<UnformattedRecord<'_>, UnformattedError> {
        if self.pos == self.bytes.len() {
            return Err(UnformattedError("end of file"));
        }
        let mut pieces: Vec<(usize, usize)> = Vec::with_capacity(1);
        loop {
            let lead = self.marker()?;
            if lead == i32::MIN {
                return Err(UnformattedError("invalid record marker"));
            }
            let len = usize::try_from(lead.unsigned_abs())
                .map_err(|_| UnformattedError("invalid record marker"))?;
            let start = self.pos;
            let end = start + len;
            if end > self.bytes.len() {
                return Err(UnformattedError("end of file inside a record"));
            }
            self.pos = end;
            let trail = self.marker()?;
            if trail.unsigned_abs() != lead.unsigned_abs() {
                return Err(UnformattedError("record markers disagree"));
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
        Ok(UnformattedRecord { data, pos: 0 })
    }
}

/// One record being read item by item.
#[derive(Debug)]
pub struct UnformattedRecord<'a> {
    data: Cow<'a, [u8]>,
    pos: usize,
}

impl UnformattedRecord<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], UnformattedError> {
        let end = self.pos + n;
        let start = self.pos;
        if end > self.data.len() {
            return Err(UnformattedError(
                "short record: the READ list is longer than the record",
            ));
        }
        self.pos = end;
        Ok(&self.data[start..end])
    }

    /// A default-kind `INTEGER` item.
    ///
    /// # Errors
    /// Short record.
    pub fn i32(&mut self) -> Result<i32, UnformattedError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A `REAL(dp)` item, bit pattern kept.
    ///
    /// # Errors
    /// Short record.
    pub fn f64(&mut self) -> Result<f64, UnformattedError> {
        let b = self.take(8)?;
        let mut a = [0_u8; 8];
        a.copy_from_slice(b);
        Ok(f64::from_le_bytes(a))
    }

    /// A `character(len=n)` item, bytes kept.
    ///
    /// # Errors
    /// Short record.
    pub fn chars(&mut self, n: usize) -> Result<Vec<u8>, UnformattedError> {
        Ok(self.take(n)?.to_vec())
    }
}

/// A sequential unformatted file being written record by record.
#[derive(Debug, Clone, Default)]
pub struct SeqUnformattedWriter {
    bytes: Vec<u8>,
    record: Vec<u8>,
}

impl SeqUnformattedWriter {
    /// Empty file.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            record: Vec::new(),
        }
    }

    /// Append a default-kind `INTEGER` item to the current record.
    pub fn i32(&mut self, v: i32) {
        self.record.extend_from_slice(&v.to_le_bytes());
    }

    /// Append a `REAL(dp)` item to the current record.
    pub fn f64(&mut self, v: f64) {
        self.record.extend_from_slice(&v.to_le_bytes());
    }

    /// Append a `character(len=n)` item: `s` blank-padded or truncated to `n`.
    pub fn chars(&mut self, s: &[u8], n: usize) {
        for k in 0..n {
            self.record.push(s.get(k).copied().unwrap_or(b' '));
        }
    }

    /// End the WRITE statement: emit the current record with its markers.
    ///
    /// # Errors
    /// A record longer than one subrecord (`2**31 - 9` bytes). gfortran splits
    /// such a record into subrecords; no `rates` cache comes near that size
    /// (the largest, `jina_reaclib.bin`, is about 10 MB), so the subrecord
    /// writer is not transcribed and the case fails loudly (`#147`).
    pub fn end_record(&mut self) -> Result<(), UnformattedError> {
        let data = std::mem::take(&mut self.record);
        if data.len() > MAX_SUBRECORD {
            return Err(UnformattedError(
                "record longer than one gfortran subrecord",
            ));
        }
        let len = i32::try_from(data.len())
            .map_err(|_| UnformattedError("record length overflows i32"))?;
        self.bytes.extend_from_slice(&len.to_le_bytes());
        self.bytes.extend_from_slice(&data);
        self.bytes.extend_from_slice(&len.to_le_bytes());
        Ok(())
    }

    /// The bytes written so far.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_round_trips_through_reader() {
        let mut w = SeqUnformattedWriter::new();
        w.i32(3);
        w.end_record().unwrap();
        w.i32(-7);
        w.f64(1.5);
        w.chars(b"h1", 8);
        w.end_record().unwrap();
        let bytes = w.into_bytes();
        assert_eq!(&bytes[..12], &[4, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]);
        let mut r = SeqUnformattedReader::new(bytes);
        assert_eq!(r.next_record().unwrap().i32().unwrap(), 3);
        let mut rec = r.next_record().unwrap();
        assert_eq!(rec.i32().unwrap(), -7);
        assert_eq!(rec.f64().unwrap().to_bits(), 1.5_f64.to_bits());
        assert_eq!(rec.chars(8).unwrap(), b"h1      ".to_vec());
        assert!(rec.i32().is_err());
        assert!(r.next_record().is_err());
    }
}
