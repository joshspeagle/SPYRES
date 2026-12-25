// SPDX-License-Identifier: GPL-3.0-or-later
//! Plain-number encoding of component memory for restart snapshots
//! ([`spyres_next_engine::Component::snapshot`], `#2225`).
//!
//! A snapshot is a flat `Vec<f64>`: counts and lengths are stored as exact
//! integers (below `2^53`), an `Option` as a tag `0` or `1` before its
//! value, a vector as its length followed by its values. Each component
//! documents the order of its fields.

/// Appends fields to a snapshot.
#[derive(Debug, Default)]
pub struct Writer(pub Vec<f64>);

impl Writer {
    /// A number.
    pub fn num(&mut self, v: f64) -> &mut Self {
        self.0.push(v);
        self
    }

    /// A count or length (exact below `2^53`).
    #[allow(clippy::cast_precision_loss)]
    pub fn count(&mut self, n: usize) -> &mut Self {
        self.0.push(n as f64);
        self
    }

    /// A vector: its length, then its values.
    pub fn vec(&mut self, v: &[f64]) -> &mut Self {
        self.count(v.len());
        self.0.extend_from_slice(v);
        self
    }

    /// A vector of pairs, flattened.
    pub fn pairs(&mut self, v: &[[f64; 2]]) -> &mut Self {
        self.count(v.len());
        for p in v {
            self.0.extend_from_slice(p);
        }
        self
    }

    /// The tag of an `Option`: `1` when present.
    pub fn tag(&mut self, present: bool) -> &mut Self {
        self.num(if present { 1.0 } else { 0.0 })
    }
}

/// Reads fields of a snapshot in the order they were written.
#[derive(Debug)]
pub struct Reader<'a> {
    data: &'a [f64],
    at: usize,
}

impl<'a> Reader<'a> {
    /// A reader at the start of `data`.
    #[must_use]
    pub const fn new(data: &'a [f64]) -> Self {
        Self { data, at: 0 }
    }

    /// The next number.
    ///
    /// # Errors
    /// At the end of the data.
    pub fn num(&mut self) -> Result<f64, String> {
        let v = self
            .data
            .get(self.at)
            .copied()
            .ok_or_else(|| format!("snapshot ends at field {}", self.at))?;
        self.at += 1;
        Ok(v)
    }

    /// The next count or length.
    ///
    /// # Errors
    /// At the end of the data, or on a value that is not a count.
    pub fn count(&mut self) -> Result<usize, String> {
        let v = self.num()?;
        #[allow(clippy::cast_precision_loss)]
        let ok = v >= 0.0 && v.fract() == 0.0 && v <= (1u64 << 53) as f64;
        if !ok {
            return Err(format!(
                "snapshot field {} is not a count: {v}",
                self.at - 1
            ));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(v as usize)
    }

    /// The next vector.
    ///
    /// # Errors
    /// When the data end inside it.
    pub fn vec(&mut self) -> Result<Vec<f64>, String> {
        let n = self.count()?;
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len());
        let end = end.ok_or_else(|| {
            format!("snapshot vector of {n} values is cut short")
        })?;
        let v = self.data[self.at..end].to_vec();
        self.at = end;
        Ok(v)
    }

    /// The next vector of pairs.
    ///
    /// # Errors
    /// When the data end inside it.
    pub fn pairs(&mut self) -> Result<Vec<[f64; 2]>, String> {
        let n = self.count()?;
        (0..n).map(|_| Ok([self.num()?, self.num()?])).collect()
    }

    /// The next tag of an `Option`.
    ///
    /// # Errors
    /// On a tag that is neither `0` nor `1`.
    pub fn tag(&mut self) -> Result<bool, String> {
        match self.count()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(format!("snapshot tag {t} is neither 0 nor 1")),
        }
    }

    /// Checks that every field was read.
    ///
    /// # Errors
    /// When fields are left over.
    pub fn finish(&self) -> Result<(), String> {
        if self.at == self.data.len() {
            Ok(())
        } else {
            Err(format!(
                "snapshot has {} fields, {} were read",
                self.data.len(),
                self.at
            ))
        }
    }
}
