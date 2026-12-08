// SPDX-License-Identifier: GPL-3.0-or-later
//! Filesystem and C-string utilities (`utils/private/utils_system.f90` and
//! `utils/private/utils_c_system.c`).
//!
//! Replaces MESA's `ISO_C_BINDING` C calls with safe Rust `std::fs` operations
//! while preserving upstream status return conventions (`0` on success, `-1`
//! or `-2` on error, `bool` for `is_dir`).

use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const PATHLEN: usize = 4096;
const SUCCESS: i32 = 0;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn trim_fortran(s: &str) -> &str {
    s.trim_end_matches(' ')
}

/// Convert a Fortran string (trimmed of trailing spaces) to a NUL-terminated
/// C byte buffer (`f_c_string` in `utils/private/utils_system.f90:62-74`).
#[must_use]
pub fn f_c_string(f_str: &str) -> Vec<u8> {
    let trimmed = trim_fortran(f_str).as_bytes();
    let mut out = Vec::with_capacity(trimmed.len() + 1);
    out.extend_from_slice(trimmed);
    out.push(0);
    out
}

/// Check whether `folder` exists as a directory
/// (`is_dir` in `utils/private/utils_system.f90:102-107`,
/// `utils/private/utils_c_system.c:93-101`).
#[must_use]
pub fn is_dir(folder: &str) -> bool {
    let path = trim_fortran(folder);
    if path.is_empty() {
        return false;
    }
    Path::new(path).is_dir()
}

/// Create `folder` and any missing parent directories
/// (`mkdir_p` in `utils/private/utils_system.f90:77-82`,
/// `utils/private/utils_c_system.c:45-91`).
///
/// Returns `0` on success (or if `folder` already exists — `c_mkdir` treats
/// `errno == EEXIST` as success at `utils/private/utils_c_system.c:46-52`) and
/// `-1` if `folder` is empty, `>= 4096` bytes, or directory creation fails.
#[must_use]
pub fn mkdir_p(folder: &str) -> i32 {
    if is_dir(folder) {
        return SUCCESS;
    }
    let path = trim_fortran(folder);
    if path.is_empty() || path.len() >= PATHLEN {
        return -1;
    }
    match fs::create_dir_all(path) {
        Ok(()) => SUCCESS,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => SUCCESS,
        Err(_) => -1,
    }
}

/// Copy `src` to `dest` (`cp` in `utils/private/utils_system.f90:94-99`,
/// `utils/private/utils_c_system.c:168-211`).
///
/// Returns `0` on success, `-1` when `src` cannot be opened, and `-2` on
/// destination creation or transfer failure.
#[must_use]
pub fn cp(src: &str, dest: &str) -> i32 {
    let src_p = trim_fortran(src);
    let dest_p = trim_fortran(dest);
    let Ok(mut in_f) = fs::File::open(src_p) else {
        return -1;
    };
    let Ok(mut out_f) = fs::File::create(dest_p) else {
        return -2;
    };
    if io::copy(&mut in_f, &mut out_f).is_ok() {
        SUCCESS
    } else {
        -2
    }
}

/// Move `src` to `dest`, falling back to same-filesystem staging copy + atomic
/// rename across filesystems (`mv` in `utils/private/utils_system.f90:86-91`,
/// `utils/private/utils_c_system.c:112-165`).
///
/// Returns `0` on success and `-1` on error.
#[must_use]
pub fn mv(src: &str, dest: &str) -> i32 {
    let src_p = trim_fortran(src);
    let dest_p = trim_fortran(dest);
    match fs::rename(src_p, dest_p) {
        Ok(()) => return SUCCESS,
        Err(err) if err.kind() != io::ErrorKind::CrossesDevices => return -1,
        Err(_) => {}
    }
    if dest_p.len() >= PATHLEN {
        return -1;
    }
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dest_path = Path::new(dest_p);
    let temp_path = match dest_path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            dir.join(format!(".temp-{seq}"))
        }
        _ => Path::new(&format!(".temp-{seq}")).to_path_buf(),
    };
    let temp_str = temp_path.to_string_lossy();
    if cp(src_p, &temp_str) != SUCCESS {
        let _ = fs::remove_file(&temp_path);
        return -1;
    }
    if fs::rename(&temp_path, dest_path).is_err() {
        let _ = fs::remove_file(&temp_path);
        return -1;
    }
    let _ = fs::remove_file(src_p);
    SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_system_unwired_dir_copy_move() {
        assert_eq!(f_c_string("abc  "), b"abc\0");
        let base = std::env::temp_dir().join(format!(
            "spyres_utils_sys_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let nested = base.join("a/b");
        let nested_str = nested.to_string_lossy();
        assert!(!is_dir(&nested_str));
        assert_eq!(mkdir_p(&nested_str), 0);
        assert!(is_dir(&nested_str));

        let src = nested.join("src.txt");
        let copied = nested.join("copy.txt");
        let moved = nested.join("moved.txt");
        fs::write(&src, b"hello mesa").expect("write temp file");
        assert_eq!(cp(&src.to_string_lossy(), &copied.to_string_lossy()), 0);
        assert_eq!(fs::read(&copied).expect("read copy"), b"hello mesa");
        assert_eq!(mv(&copied.to_string_lossy(), &moved.to_string_lossy()), 0);
        assert!(!copied.exists());
        assert_eq!(fs::read(&moved).expect("read moved"), b"hello mesa");
        fs::remove_dir_all(&base).expect("cleanup temp dir");
    }
}
