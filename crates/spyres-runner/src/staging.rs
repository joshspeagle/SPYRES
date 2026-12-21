// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical RAII temporary case directory staging (`TempCaseStaging`) for
//! read-only MESA `test_suite` and restart isolation (`#1841`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_star::controls::StarError;

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary workspace staging a single `test_suite` case directory under
/// `std::env::temp_dir()` while preserving relative `../` and `../../` sibling
/// lookups (`../shared`, `../../test_suite`).
#[derive(Debug)]
pub struct TempCaseStaging {
    tmp_root: Option<PathBuf>,
    /// Staged writable case directory whose basename equals `orig_case_dir`.
    pub staged_dir: PathBuf,
}

fn path_matches_readonly_prefix(
    orig_case_dir: &Path,
    readonly_prefixes: &[&Path],
) -> bool {
    for prefix in readonly_prefixes {
        if prefix.as_os_str().is_empty() {
            continue;
        }
        if orig_case_dir.starts_with(prefix) {
            return true;
        }
        if let (Ok(canon_case), Ok(canon_prefix)) =
            (fs::canonicalize(orig_case_dir), fs::canonicalize(prefix))
        {
            if canon_case.starts_with(&canon_prefix) {
                return true;
            }
        }
    }
    false
}

fn default_is_readonly_case_dir(orig_case_dir: &Path) -> bool {
    if orig_case_dir
        .components()
        .any(|c| c.as_os_str() == "mesa_test_inputs")
    {
        return true;
    }
    if let Some(mesa_dir) = crate::inlist_env::resolve_mesa_dir_env() {
        return path_matches_readonly_prefix(orig_case_dir, &[&mesa_dir]);
    }
    false
}

impl TempCaseStaging {
    /// Copies `orig_case_dir` into a fresh process- and thread-unique temporary
    /// directory when `orig_case_dir` lies under `$MESA_DIR` or
    /// `mesa_test_inputs`, or executes in place for user-owned directories.
    ///
    /// # Errors
    /// Returns [`StarError`] if staging directories or copies fail.
    pub fn new(orig_case_dir: &Path) -> Result<Self, StarError> {
        Self::new_inner(orig_case_dir, false, None)
    }

    /// Copies `orig_case_dir` into a temporary workspace when it lies under any
    /// path in `readonly_prefixes`, or executes in place otherwise.
    ///
    /// # Errors
    /// Returns [`StarError`] if staging directories or copies fail.
    pub fn new_with_readonly_prefixes(
        orig_case_dir: &Path,
        readonly_prefixes: &[&Path],
    ) -> Result<Self, StarError> {
        Self::new_inner(orig_case_dir, false, Some(readonly_prefixes))
    }

    /// Always copies `orig_case_dir` into a fresh temporary workspace so
    /// staged restart photos never alter `orig_case_dir`.
    ///
    /// # Errors
    /// Returns [`StarError`] if staging directories or copies fail.
    pub fn new_temp_copy(orig_case_dir: &Path) -> Result<Self, StarError> {
        Self::new_inner(orig_case_dir, true, None)
    }

    fn new_inner(
        orig_case_dir: &Path,
        force_temp: bool,
        readonly_prefixes: Option<&[&Path]>,
    ) -> Result<Self, StarError> {
        let should_copy = force_temp
            || match readonly_prefixes {
                Some(prefixes) => {
                    path_matches_readonly_prefix(orig_case_dir, prefixes)
                }
                None => default_is_readonly_case_dir(orig_case_dir),
            };
        if !should_copy {
            return Ok(Self {
                tmp_root: None,
                staged_dir: orig_case_dir.to_path_buf(),
            });
        }
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let case_name = orig_case_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("case");
        let parent_name = orig_case_dir
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("suite");
        let gparent_name = orig_case_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("g");

        let tmp_root = std::env::temp_dir()
            .join(format!("spyres_case_{pid}_{seq}_{case_name}"));
        let staged_grandparent = tmp_root.join(gparent_name);
        let staged_parent = staged_grandparent.join(parent_name);
        let staged_dir = staged_parent.join(case_name);

        fs::create_dir_all(&staged_dir).map_err(|e| {
            StarError::IoError(format!(
                "failed to create staged case dir {}: {e}",
                staged_dir.display()
            ))
        })?;

        if let Some(orig_parent) = orig_case_dir.parent() {
            if let Some(orig_gparent) = orig_parent.parent() {
                if let Some(orig_ggparent) = orig_gparent.parent() {
                    link_sibling_entries(
                        orig_ggparent,
                        &tmp_root,
                        gparent_name,
                    )?;
                }
                link_sibling_entries(
                    orig_gparent,
                    &staged_grandparent,
                    parent_name,
                )?;
            }
            link_sibling_entries(orig_parent, &staged_parent, case_name)?;
        }

        copy_dir_tree(orig_case_dir, &staged_dir, 0)?;

        Ok(Self {
            tmp_root: Some(tmp_root),
            staged_dir,
        })
    }
}

impl Drop for TempCaseStaging {
    fn drop(&mut self) {
        if let Some(root) = &self.tmp_root {
            let _ = fs::remove_dir_all(root);
        }
    }
}

fn copy_dir_tree(
    src: &Path,
    dst: &Path,
    depth: usize,
) -> Result<(), StarError> {
    if depth > 16 {
        return Err(StarError::IoError(format!(
            "exceeded symlink/directory nesting limit while staging {}",
            src.display()
        )));
    }
    fs::create_dir_all(dst).map_err(|e| {
        StarError::IoError(format!("mkdir {}: {e}", dst.display()))
    })?;
    let entries = fs::read_dir(src).map_err(|e| {
        StarError::IoError(format!("read_dir {}: {e}", src.display()))
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| StarError::IoError(e.to_string()))?;
        let name = entry.file_name();
        if name == "docs" || name == "LOGS" || name == "photos" {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ft = entry
            .file_type()
            .map_err(|e| StarError::IoError(e.to_string()))?;
        if ft.is_dir() {
            copy_dir_tree(&src_path, &dst_path, depth + 1)?;
        } else if ft.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                StarError::IoError(format!(
                    "copy {} -> {}: {e}",
                    src_path.display(),
                    dst_path.display()
                ))
            })?;
        } else if ft.is_symlink() {
            let target_meta = fs::metadata(&src_path).map_err(|e| {
                StarError::IoError(format!(
                    "broken symlink {}: {e}",
                    src_path.display()
                ))
            })?;
            if target_meta.is_dir() {
                copy_dir_tree(&src_path, &dst_path, depth + 1)?;
            } else if target_meta.is_file() {
                fs::copy(&src_path, &dst_path).map_err(|e| {
                    StarError::IoError(format!(
                        "copy symlink target {} -> {}: {e}",
                        src_path.display(),
                        dst_path.display()
                    ))
                })?;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn link_sibling_entries(
    orig_dir: &Path,
    staged_dir: &Path,
    skip_name: &str,
) -> Result<(), StarError> {
    let Ok(entries) = fs::read_dir(orig_dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_str() == Some(skip_name) {
            continue;
        }
        let dst = staged_dir.join(&name);
        if !dst.exists() {
            let src =
                fs::canonicalize(entry.path()).unwrap_or_else(|_| entry.path());
            std::os::unix::fs::symlink(&src, &dst).map_err(|e| {
                StarError::IoError(format!(
                    "symlink {} -> {}: {e}",
                    dst.display(),
                    src.display()
                ))
            })?;
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn link_sibling_entries(
    orig_dir: &Path,
    staged_dir: &Path,
    skip_name: &str,
) -> Result<(), StarError> {
    for rel in ["shared", "rsp2_utils"] {
        if rel == skip_name {
            continue;
        }
        let src = orig_dir.join(rel);
        let dst = staged_dir.join(rel);
        if src.is_dir() && !dst.exists() {
            copy_dir_tree(&src, &dst, 0)?;
        }
    }
    Ok(())
}
