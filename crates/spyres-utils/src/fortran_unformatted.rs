// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran unformatted sequential records, as `gfortran` writes them for
//! `open(..., form='unformatted')` followed by `write(iounit) list`.
//!
//! Each `write` statement produces one record: a 4-byte little-endian length
//! marker, the bytes of every list item in order with no padding, and the
//! same length marker again. Item encodings follow `gfortran` on `x86_64`
//! and `aarch64`: `integer` is 4-byte little endian, `real(dp)` is the 8-byte
//! IEEE-754 pattern, `logical` is a 4-byte integer holding 1 or 0, and
//! `character(len=n)` is exactly `n` bytes padded with blanks. MESA's photo
//! files (`star/private/photo_out.f90`, `binary/private/binary_photos.f90`)
//! use this layout. Records longer than `2^31 - 1` bytes, which `gfortran`
//! splits into subrecords, are rejected rather than emulated.

/// Builds the bytes of an unformatted sequential file record by record.
#[derive(Debug, Default)]
pub struct RecordWriter {
    out: Vec<u8>,
    rec: Vec<u8>,
}

impl RecordWriter {
    /// Creates an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a 4-byte `integer` item to the current record.
    pub fn int(&mut self, v: i32) -> &mut Self {
        self.rec.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// Appends 4-byte `integer` items to the current record.
    pub fn ints(&mut self, v: &[i32]) -> &mut Self {
        for &x in v {
            self.int(x);
        }
        self
    }

    /// Appends an 8-byte `real(dp)` item, bit for bit, to the current record.
    pub fn real(&mut self, v: f64) -> &mut Self {
        self.rec.extend_from_slice(&v.to_bits().to_le_bytes());
        self
    }

    /// Appends 8-byte `real(dp)` items to the current record.
    pub fn reals(&mut self, v: &[f64]) -> &mut Self {
        for &x in v {
            self.real(x);
        }
        self
    }

    /// Appends a 4-byte `logical` item (1 for true, 0 for false).
    pub fn logical(&mut self, v: bool) -> &mut Self {
        self.int(i32::from(v))
    }

    /// Appends 4-byte `logical` items to the current record.
    pub fn logicals(&mut self, v: &[bool]) -> &mut Self {
        for &x in v {
            self.logical(x);
        }
        self
    }

    /// Appends a `character(len=len)` item: `s` truncated to `len` bytes or
    /// padded with blanks to `len` bytes, as Fortran assignment does.
    pub fn chars(&mut self, s: &str, len: usize) -> &mut Self {
        let b = s.as_bytes();
        let n = b.len().min(len);
        self.rec.extend_from_slice(&b[..n]);
        self.rec.resize(self.rec.len() + (len - n), b' ');
        self
    }

    /// Appends raw bytes to the current record, for records whose layout
    /// the caller keeps opaque.
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.rec.extend_from_slice(b);
        self
    }

    /// Closes the current record, writing its leading and trailing markers.
    ///
    /// # Panics
    /// Panics if the record exceeds `i32::MAX` bytes (a `gfortran`
    /// subrecord file, which this writer does not produce).
    pub fn end_record(&mut self) -> &mut Self {
        let n = i32::try_from(self.rec.len())
            .expect("unformatted record shorter than 2^31 bytes");
        self.out.extend_from_slice(&n.to_le_bytes());
        self.out.append(&mut self.rec);
        self.out.extend_from_slice(&n.to_le_bytes());
        self
    }

    /// Returns the file bytes. Items appended after the last
    /// [`RecordWriter::end_record`] are discarded.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.out
    }
}

/// Reads an unformatted sequential file record by record.
#[derive(Debug)]
pub struct RecordReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    rec: &'a [u8],
    rec_pos: usize,
    rec_index: usize,
}

impl<'a> RecordReader<'a> {
    /// Creates a reader over the bytes of a whole file.
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0, rec: &[], rec_pos: 0, rec_index: 0 }
    }

    /// Returns whether every record has been consumed.
    #[must_use]
    pub fn at_end(&self) -> bool {
        self.pos == self.bytes.len()
    }

    /// Advances to the next record, like the start of a Fortran `read`.
    ///
    /// # Errors
    /// Returns an error at end of file, on a negative (subrecord) marker, or
    /// when the leading and trailing markers disagree.
    pub fn next_record(&mut self) -> Result<&mut Self, String> {
        let head = self.marker(self.pos)?;
        let start = self.pos + 4;
        let end = start + head;
        let tail = self.marker(end)?;
        if tail != head {
            return Err(format!(
                "record {}: leading marker {head} != trailing marker {tail}",
                self.rec_index + 1
            ));
        }
        self.rec = &self.bytes[start..end];
        self.rec_pos = 0;
        self.rec_index += 1;
        self.pos = end + 4;
        Ok(self)
    }

    fn marker(&self, at: usize) -> Result<usize, String> {
        let b = self.bytes.get(at..at + 4).ok_or_else(|| {
            format!("end of file reading record {}", self.rec_index + 1)
        })?;
        let n = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        usize::try_from(n).map_err(|_| {
            format!(
                "record {}: subrecord marker {n} is not supported",
                self.rec_index + 1
            )
        })
    }

    /// Returns the length in bytes of the current record.
    #[must_use]
    pub fn record_len(&self) -> usize {
        self.rec.len()
    }

    /// Returns the whole body of the current record.
    #[must_use]
    pub fn raw_record(&self) -> &'a [u8] {
        self.rec
    }

    /// Returns the bytes of the current record not yet read.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.rec.len() - self.rec_pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let b = self.rec.get(self.rec_pos..self.rec_pos + n).ok_or_else(|| {
            format!(
                "record {}: read of {n} bytes past its end ({} of {} used)",
                self.rec_index,
                self.rec_pos,
                self.rec.len()
            )
        })?;
        self.rec_pos += n;
        Ok(b)
    }

    /// Reads a 4-byte `integer` item.
    ///
    /// # Errors
    /// Returns an error if the record has fewer than 4 bytes left.
    pub fn int(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads `n` 4-byte `integer` items.
    ///
    /// # Errors
    /// Returns an error if the record is too short.
    pub fn ints(&mut self, n: usize) -> Result<Vec<i32>, String> {
        (0..n).map(|_| self.int()).collect()
    }

    /// Reads an 8-byte `real(dp)` item bit for bit.
    ///
    /// # Errors
    /// Returns an error if the record has fewer than 8 bytes left.
    pub fn real(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        let mut a = [0_u8; 8];
        a.copy_from_slice(b);
        Ok(f64::from_bits(u64::from_le_bytes(a)))
    }

    /// Reads `n` 8-byte `real(dp)` items.
    ///
    /// # Errors
    /// Returns an error if the record is too short.
    pub fn reals(&mut self, n: usize) -> Result<Vec<f64>, String> {
        (0..n).map(|_| self.real()).collect()
    }

    /// Reads a 4-byte `logical` item: `gfortran` treats any nonzero value
    /// as true.
    ///
    /// # Errors
    /// Returns an error if the record has fewer than 4 bytes left.
    pub fn logical(&mut self) -> Result<bool, String> {
        Ok(self.int()? != 0)
    }

    /// Reads `n` 4-byte `logical` items.
    ///
    /// # Errors
    /// Returns an error if the record is too short.
    pub fn logicals(&mut self, n: usize) -> Result<Vec<bool>, String> {
        (0..n).map(|_| self.logical()).collect()
    }

    /// Reads a `character(len=len)` item and returns it with trailing blanks
    /// removed, as `trim` does.
    ///
    /// # Errors
    /// Returns an error if the record is too short or the bytes are not
    /// UTF-8.
    pub fn chars(&mut self, len: usize) -> Result<String, String> {
        let b = self.take(len)?;
        let s = std::str::from_utf8(b).map_err(|e| {
            format!("record {}: character item is not UTF-8: {e}", self.rec_index)
        })?;
        Ok(s.trim_end_matches(' ').to_string())
    }

    /// Checks that the current record has been read completely. A Fortran
    /// `read` may stop short of a record's end; MESA's photo readers never
    /// do, so leftover bytes mean the layout is wrong.
    ///
    /// # Errors
    /// Returns an error naming the record and the unread byte count.
    pub fn end_record(&self) -> Result<(), String> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(format!(
                "record {}: {} of {} bytes left unread",
                self.rec_index,
                self.remaining(),
                self.rec.len()
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_with_markers_padding_and_bit_patterns() {
        let snan = f64::from_bits(0x7FF4_0000_0000_0000);
        let mut w = RecordWriter::new();
        w.int(17).end_record();
        w.real(-0.0).real(snan).logical(true).chars("abc", 5).end_record();
        let bytes = w.finish();
        assert_eq!(&bytes[..12], &[4, 0, 0, 0, 17, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(bytes.len(), 12 + 8 + 8 + 8 + 4 + 5);
        let mut r = RecordReader::new(&bytes);
        assert_eq!(r.next_record().unwrap().int().unwrap(), 17);
        r.end_record().unwrap();
        r.next_record().unwrap();
        assert_eq!(r.record_len(), 25);
        assert_eq!(r.real().unwrap().to_bits(), (-0.0_f64).to_bits());
        assert_eq!(r.real().unwrap().to_bits(), snan.to_bits());
        assert!(r.logical().unwrap());
        assert_eq!(r.chars(5).unwrap(), "abc");
        r.end_record().unwrap();
        assert!(r.at_end());
        assert!(r.next_record().is_err());
    }

    #[test]
    fn reader_rejects_mismatched_markers_and_overreads() {
        let bad = [4, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0];
        assert!(RecordReader::new(&bad).next_record().is_err());
        let mut w = RecordWriter::new();
        w.int(1).end_record();
        let bytes = w.finish();
        let mut r = RecordReader::new(&bytes);
        r.next_record().unwrap();
        assert!(r.real().is_err());
    }
}
