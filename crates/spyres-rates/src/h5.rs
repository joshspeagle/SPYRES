// SPDX-License-Identifier: GPL-3.0-or-later
//! Root-group `real(dp)` dataset reads for the weak-rate tables, as
//! `hdf5io_t%read_dset` performs them (`rates/private/load_weak.f90:585-622`,
//! `read_hd5_file`; `rates/private/suzuki_tables.f90:367-553`).
//!
//! The file format itself is read by `spyres-hdf5`, which converts stored
//! values to native `f64` with the conversion rules of the HDF5 library
//! MESA `26.4.1` links. Datasets are returned in stored (C, row-major)
//! element order with their dimensions as stored in the file; callers that
//! mirror a Fortran read transpose them (the HDF5 Fortran interface reverses
//! the dimension order).

use crate::types::RatesError;

fn err(path: &std::path::Path, e: impl std::fmt::Display) -> RatesError {
    RatesError::InvalidTableData(format!("'{}': {e}", path.display()))
}

/// An open HDF5 file.
pub(crate) struct H5File {
    file: spyres_hdf5::File,
    path: std::path::PathBuf,
}

impl H5File {
    /// Opens and parses the file at `path`.
    pub(crate) fn open(path: &std::path::Path) -> Result<Self, RatesError> {
        let file = spyres_hdf5::File::open(path).map_err(|e| err(path, e))?;
        Ok(Self {
            file,
            path: path.to_path_buf(),
        })
    }

    /// Reads dataset `name` (a path from the root group) as
    /// `(dims, values)`, `dims` in the file's (row-major) order.
    pub(crate) fn read_f64_dataset(
        &self,
        name: &str,
    ) -> Result<(Vec<usize>, Vec<f64>), RatesError> {
        let ds = self
            .file
            .root()
            .and_then(|r| r.dataset(name))
            .map_err(|e| err(&self.path, e))?;
        let dims = ds
            .shape()
            .into_iter()
            .map(|d| usize::try_from(d).map_err(|e| err(&self.path, e)))
            .collect::<Result<Vec<_>, _>>()?;
        let values = ds.read_f64().map_err(|e| err(&self.path, e))?;
        Ok((dims, values))
    }
}

#[cfg(test)]
#[path = "unit_tests/inline/h5.rs"]
pub(crate) mod tests;
