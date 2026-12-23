// SPDX-License-Identifier: GPL-3.0-or-later
//! RAII temporary scratch directory helper shared across crates and tests.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// RAII temporary scratch directory under `std::env::temp_dir()` removed on
/// drop.
#[derive(Debug)]
pub struct ScratchTempDir {
    path: PathBuf,
}

impl ScratchTempDir {
    /// Creates an empty temporary directory under `std::env::temp_dir()`.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if directory creation fails.
    pub fn new(prefix: &str) -> io::Result<Self> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    /// Returns the path to the temporary directory.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::ScratchTempDir;
    use std::fs;

    #[test]
    fn scratch_temp_dir_creates_unique_dirs_and_cleans_up_on_drop() {
        let first = ScratchTempDir::new("spyres_testing_scratch")
            .expect("create first scratch dir");
        let second = ScratchTempDir::new("spyres_testing_scratch")
            .expect("create second scratch dir");
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();

        assert_ne!(first_path, second_path);
        assert!(first_path.is_dir());
        assert!(second_path.is_dir());

        fs::write(first_path.join("marker.txt"), b"ok")
            .expect("write marker file");
        drop(first);
        assert!(!first_path.exists());
        assert!(second_path.is_dir());
        drop(second);
        assert!(!second_path.exists());
    }
}
