// SPDX-License-Identifier: GPL-3.0-or-later
//! Opening of `history_columns.list` and `profile_columns.list` files the
//! way `add_history_columns` (`star/private/history_specs.f90:105-127`) and
//! `add_profile_columns` (`star/private/profile.f90:75-96`) open them.
//!
//! The run directory stands in for upstream's working directory: every
//! relative name, including one given by an `include` inside an included
//! file, is opened relative to it.

use std::fs;
use std::path::{Path, PathBuf};

use crate::controls::StarError;
use crate::state::model::StarModel;

/// `character (len=strlen) :: buffer, string` (`strlen = 256`,
/// `const/public/const_def.f90:37`) of both list readers.
pub(crate) const LIST_STRLEN: usize = 256;

/// `max_level = 20` of both list readers
/// (`star/private/history_specs.f90:91`, `star/private/profile.f90:61`).
pub(crate) const MAX_LIST_LEVEL: usize = 20;

/// Where a columns list is read from.
pub(crate) struct ColumnsListFiles<'a> {
    run_dir: Option<&'a Path>,
    mesa_dir: Option<PathBuf>,
    list_name: &'static str,
    shipped_default: &'static str,
}

impl<'a> ColumnsListFiles<'a> {
    /// Files of `list_name` (`history_columns.list` or
    /// `profile_columns.list`) for `model` run in `run_dir`.
    /// `shipped_default` is the text of `$MESA_DIR/star/defaults/<list_name>`
    /// at MESA `26.4.1`, read when no `mesa_dir` is configured.
    pub(crate) fn new(
        model: &StarModel,
        run_dir: Option<&'a Path>,
        list_name: &'static str,
        shipped_default: &'static str,
    ) -> Self {
        Self::with_mesa_dir(
            crate::controls::star_job::resolve_star_mesa_dir(
                &model.job.mesa_dir,
                run_dir,
            ),
            run_dir,
            list_name,
            shipped_default,
        )
    }

    /// As [`Self::new`] with an explicit `mesa_dir` (`None` reads
    /// `shipped_default` for the MESA default list).
    pub(crate) const fn with_mesa_dir(
        mesa_dir: Option<PathBuf>,
        run_dir: Option<&'a Path>,
        list_name: &'static str,
        shipped_default: &'static str,
    ) -> Self {
        Self {
            run_dir,
            mesa_dir,
            list_name,
            shipped_default,
        }
    }

    fn in_run_dir(&self, name: &str) -> PathBuf {
        match self.run_dir {
            Some(d) => d.join(name),
            None => PathBuf::from(name),
        }
    }

    /// `trim(mesa_dir) // '/star/defaults/<list_name>'`.
    fn defaults_text(&self) -> Result<String, StarError> {
        let Some(mesa_dir) = &self.mesa_dir else {
            return Ok(self.shipped_default.to_owned());
        };
        let path = mesa_dir.join("star").join("defaults").join(self.list_name);
        fs::read_to_string(&path).map_err(|e| {
            StarError::IoError(format!(
                "failed to open {}: {e}",
                path.display()
            ))
        })
    }

    /// The text of the file a reader at nesting `level` opens for
    /// `filename`: at level 1 a blank name means `<list_name>` in the run
    /// directory, and a file that does not exist there is replaced by the
    /// MESA default list; at a deeper level a blank name (`include ''`)
    /// means the MESA default list and any other name is opened as given
    /// (`star/private/history_specs.f90:105-127`,
    /// `star/private/profile.f90:75-96`).
    ///
    /// # Errors
    /// [`StarError::IoError`] when the file cannot be opened (`failed to
    /// open`).
    pub(crate) fn open(
        &self,
        level: usize,
        filename: &str,
    ) -> Result<String, StarError> {
        let filename = filename.trim_end_matches(' ');
        if level == 1 {
            let name = if filename.is_empty() {
                self.list_name
            } else {
                filename
            };
            let path = self.in_run_dir(name);
            if !path.exists() {
                return self.defaults_text();
            }
            return fs::read_to_string(&path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to open {}: {e}",
                    path.display()
                ))
            });
        }
        if filename.is_empty() {
            return self.defaults_text();
        }
        let path = self.in_run_dir(filename);
        fs::read_to_string(&path).map_err(|e| {
            StarError::IoError(format!(
                "failed to open {filename}: {e} ({})",
                path.display()
            ))
        })
    }
}
