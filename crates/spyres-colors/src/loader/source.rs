// SPDX-License-Identifier: GPL-3.0-or-later
//! Path resolution and file access for the `colors` loaders
//! (`colors/private/colors_utils.f90:resolve_path`).

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use crate::mesa_data::{embedded_for, MesaDataFile};
use crate::types::ColorsError;
use crate::utils::resolve_path;

use super::list_read::truncate_chars;

/// Where a resolved `colors` file is read from.
pub(super) enum Located {
    /// The file exists on disk at this path.
    Disk(PathBuf),
    /// The file is missing on disk and is the embedded MESA file of the same
    /// path ([`crate::mesa_data`]).
    Embedded(&'static MesaDataFile),
    /// Neither: opening it fails as upstream's `open` does.
    Missing(PathBuf),
}

/// The `mesa_dir` and working directory that `colors` paths resolve
/// against. MESA runs in the case directory, so a relative path is relative
/// to `case_dir`.
#[derive(Debug, Clone, Copy)]
pub(super) struct ColorsFs<'a> {
    pub(super) mesa_dir: &'a str,
    pub(super) case_dir: Option<&'a Path>,
}

impl ColorsFs<'_> {
    /// `trim(resolve_path(path))` (`colors_utils.f90:493-525`): the result
    /// is `character(len=512)`.
    pub(super) fn resolve(&self, path: &str) -> String {
        let mesa_dir = self.mesa_dir.trim_end_matches(' ');
        let full = resolve_path(path, Some(Path::new(mesa_dir)));
        let full = full.to_string_lossy();
        truncate_chars(&full, 512).trim_end_matches(' ').to_string()
    }

    /// Locates the file named by the already-resolved `full_path`, given as
    /// the `character` variable upstream opens (its trailing blanks are not
    /// part of the name).
    pub(super) fn locate(&self, full_path: &str) -> Located {
        let name = Path::new(full_path.trim_end_matches(' '));
        let on_disk = match self.case_dir {
            Some(dir) if name.is_relative() => dir.join(name),
            _ => name.to_path_buf(),
        };
        if on_disk.exists() {
            return Located::Disk(on_disk);
        }
        embedded_for(name, self.mesa_dir)
            .map_or(Located::Missing(on_disk), Located::Embedded)
    }

    /// Reads the file named by `full_path` from disk or, when it is missing
    /// there, from the embedded MESA copy of the same path.
    ///
    /// # Errors
    /// [`ColorsError::IoError`] if the file is on neither.
    pub(super) fn read(
        &self,
        full_path: &str,
    ) -> Result<Cow<'static, [u8]>, ColorsError> {
        match self.locate(full_path) {
            Located::Disk(p) => {
                std::fs::read(&p).map(Cow::Owned).map_err(|e| {
                    ColorsError::IoError {
                        path: p.display().to_string(),
                        detail: e.to_string(),
                    }
                })
            }
            Located::Embedded(f) => Ok(f.bytes()),
            Located::Missing(p) => Err(ColorsError::IoError {
                path: p.display().to_string(),
                detail: String::from(
                    "not found on disk, and not a MESA 26.4.1 data file \
                     packaged with SPYRES",
                ),
            }),
        }
    }

    /// [`Self::read`] as text.
    ///
    /// # Errors
    /// [`ColorsError::IoError`] if the file cannot be read or is not UTF-8.
    pub(super) fn read_text(
        &self,
        full_path: &str,
    ) -> Result<String, ColorsError> {
        let bytes = self.read(full_path)?;
        String::from_utf8(bytes.into_owned()).map_err(|e| {
            ColorsError::IoError {
                path: full_path.to_string(),
                detail: e.to_string(),
            }
        })
    }
}
