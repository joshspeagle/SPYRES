// SPDX-License-Identifier: GPL-3.0-or-later
//! The target-file search of external links (`H5F_prefix_open_file` with
//! `H5F_PREFIX_ELINK`, `H5Fint.c`, HDF5 1.14.6), with the default link
//! access properties of `hdf5io_t`: no link-access prefix.

use std::path::{Path, PathBuf};

use crate::io::fmt as ferr;
use crate::{File, Hdf5Error};

/// `H5F__build_name`: `prefix`, a `/` unless `prefix` is empty or already
/// ends in one, then `name`.
fn build_name(prefix: &str, name: &str) -> String {
    if prefix.is_empty() || prefix.ends_with('/') {
        format!("{prefix}{name}")
    } else {
        format!("{prefix}/{name}")
    }
}

/// `H5_build_extpath` (`H5system.c`): the directory of the absolute form of
/// the name the parent file was opened with, ending in `/`.
fn extpath(name: &Path) -> Option<String> {
    let s = name.to_string_lossy().into_owned();
    let full = if s.starts_with('/') {
        s
    } else {
        let cwd = std::env::current_dir().ok()?.to_string_lossy().into_owned();
        if cwd.is_empty() {
            return None;
        }
        build_name(&cwd, &s)
    };
    let cut = full.rfind('/')?;
    Some(full[..=cut].to_string())
}

/// `H5F__build_actual_name`: the parent file's name with symbolic links
/// resolved when the name itself is a symbolic link.
fn actual_name(name: &Path) -> PathBuf {
    match std::fs::symlink_metadata(name) {
        Ok(m) if m.file_type().is_symlink() => {
            std::fs::canonicalize(name).unwrap_or_else(|_| name.to_path_buf())
        }
        _ => name.to_path_buf(),
    }
}

/// `H5F__efc_open` with `try = true`: the file, or `None` when it cannot
/// be opened as HDF5.
fn try_open(name: &str) -> Option<File> {
    File::open(name).ok()
}

/// Opens the target file `file_name` of an external link in `parent`,
/// trying in order: the name itself when absolute (then only its last
/// component), each prefix of `HDF5_EXT_PREFIX` (`:`-separated), the
/// parent's directory, the name relative to the working directory, and the
/// directory of the parent's resolved name.
pub(crate) fn open_external(parent: &File, file_name: &str) -> Result<File, Hdf5Error> {
    let mut temp = file_name.to_string();
    if file_name.starts_with('/') {
        if let Some(f) = try_open(file_name) {
            return Ok(f);
        }
        if let Some(cut) = file_name.rfind('/') {
            temp = file_name[cut + 1..].to_string();
        }
    }
    if let Ok(env) = std::env::var("HDF5_EXT_PREFIX") {
        for prefix in env.split(':').filter(|p| !p.is_empty()) {
            if let Some(f) = try_open(&build_name(prefix, &temp)) {
                return Ok(f);
            }
        }
    }
    let parent_name = parent.name.as_deref();
    if let Some(dir) = parent_name.and_then(extpath) {
        if let Some(f) = try_open(&build_name(&dir, &temp)) {
            return Ok(f);
        }
    }
    if let Some(f) = try_open(&temp) {
        return Ok(f);
    }
    if let Some(p) = parent_name {
        let actual = actual_name(p).to_string_lossy().into_owned();
        let dir = actual.rfind('/').map_or("", |c| &actual[..c]);
        if let Some(f) = try_open(&build_name(dir, &temp)) {
            return Ok(f);
        }
    }
    Err(ferr(format!(
        "unable to open external file, external link file name = '{file_name}'"
    )))
}
