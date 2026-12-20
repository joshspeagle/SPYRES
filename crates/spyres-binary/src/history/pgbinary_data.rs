// SPDX-License-Identifier: GPL-3.0-or-later
//! The `pgbinary` history data file `<photo_directory>/pgbinary.dat`, which
//! MESA writes whenever `pgbinary_flag` is set, independently of any plot
//! device (`binary/private/pgbinary_full.f90`: `do_start_new_run_for_pgbinary`
//! `:779-793`, `update_pgbinary_data` `:1014-1059`,
//! `update_pgbinary_history_file` `:910-951`, and the list update
//! `add_to_pgbinary_hist`, `binary/private/pgbinary_support.f90:37-60`).
//!
//! The file is Fortran unformatted sequential: a first record holding the
//! column count `n`, then one record `age, step, vals(1:n)` per step. A step
//! adds a record only when the history values it read had at least `n`
//! entries; on the first step of a run, before any binary history has been
//! evaluated, `number_of_binary_history_columns` is still unset, the node's
//! value array is empty, and only the header is written.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use spyres_star::StarError;
use spyres_utils::fortran_unformatted::RecordWriter;

/// The `pgbinary_hist` list and its data file for one binary run.
#[derive(Debug)]
pub struct PgbinaryData {
    path: PathBuf,
    /// `model_number` of every node of `b% pg% pgbinary_hist`, newest first.
    steps: Vec<usize>,
}

impl PgbinaryData {
    /// `do_start_new_run_for_pgbinary` (`pgbinary_full.f90:779-793`): an
    /// existing `pgbinary.dat` is replaced by an empty file and the list is
    /// cleared. `photo_dir` is the run's `photo_directory`.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if an existing file cannot be emptied.
    pub fn start_new_run(photo_dir: &Path) -> Result<Self, StarError> {
        let path = photo_dir.join("pgbinary.dat");
        if path.exists() {
            fs::write(&path, b"").map_err(|e| io_err(&path, &e))?;
        }
        Ok(Self {
            path,
            steps: Vec::new(),
        })
    }

    /// `update_pgbinary_data` followed by `update_pgbinary_history_file`
    /// (`pgbinary_full.f90:787-791`) for the step that ended at
    /// `model_number`.
    ///
    /// `vals` are `b% binary_history_values` at this point, so `vals.len()`
    /// is `number_of_binary_history_columns` after the evaluation. The node's
    /// value array has `num_before` entries, the column count as it stood
    /// before `get_hist_values` ran (`None` while it is still unset, which
    /// allocates an empty array, `:1029-1030`).
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if the file cannot be opened or
    /// written, and [`StarError::InvalidInput`] if a count exceeds `i32`.
    pub fn update(
        &mut self,
        model_number: usize,
        binary_age: f64,
        num_before: Option<usize>,
        vals: &[f64],
    ) -> Result<(), StarError> {
        // `add_to_pgbinary_hist`: nodes with a step not below the new one are
        // discarded before it is pushed on the front.
        while self.steps.first().is_some_and(|&s| model_number <= s) {
            self.steps.remove(0);
        }
        self.steps.insert(0, model_number);
        let n = vals.len();
        let node_len = num_before.unwrap_or(0);
        let mut w = RecordWriter::new();
        let append = self.steps.len() > 1;
        if !append {
            w.int(to_i32(n)?).end_record();
        }
        if node_len >= n {
            w.real(binary_age)
                .int(to_i32(model_number)?)
                .reals(&vals[..n])
                .end_record();
        }
        let bytes = w.finish();
        if let Some(dir) =
            self.path.parent().filter(|p| !p.as_os_str().is_empty())
        {
            fs::create_dir_all(dir).map_err(|e| io_err(dir, &e))?;
        }
        let mut opts = OpenOptions::new();
        if append {
            opts.append(true).create(true);
        } else {
            opts.write(true).create(true).truncate(true);
        }
        let mut f =
            opts.open(&self.path).map_err(|e| io_err(&self.path, &e))?;
        f.write_all(&bytes).map_err(|e| io_err(&self.path, &e))
    }
}

fn to_i32(n: usize) -> Result<i32, StarError> {
    i32::try_from(n).map_err(|_| {
        StarError::InvalidInput(format!("pgbinary.dat: {n} exceeds i32"))
    })
}

fn io_err(path: &Path, e: &std::io::Error) -> StarError {
    StarError::IoError(format!("pgbinary.dat {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_utils::fortran_unformatted::RecordReader;

    fn scratch_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir()
            .join(format!("spyres_pgbinary_{tag}_{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn first_step_before_any_history_writes_only_the_column_count() {
        // MESA 26.4.1 star_plus_point_mass: header n = 31, then records for
        // models 2.. only, because model 1 ran before the first history
        // evaluation set number_of_binary_history_columns.
        let dir = scratch_dir("first");
        let mut pg = PgbinaryData::start_new_run(&dir).unwrap();
        let vals: Vec<f64> = (0..31).map(f64::from).collect();
        pg.update(1, 10.0, None, &vals).unwrap();
        pg.update(2, 20.0, Some(31), &vals).unwrap();
        pg.update(3, 30.0, Some(31), &vals).unwrap();
        let bytes = fs::read(dir.join("pgbinary.dat")).unwrap();
        let mut r = RecordReader::new(&bytes);
        assert_eq!(r.next_record().unwrap().int().unwrap(), 31);
        for (step, age) in [(2, 20.0), (3, 30.0)] {
            r.next_record().unwrap();
            assert_eq!(r.record_len(), 12 + 31 * 8);
            assert_eq!(r.real().unwrap().to_bits(), f64::to_bits(age));
            assert_eq!(r.int().unwrap(), step);
        }
        assert!(r.at_end());
        fs::remove_file(dir.join("pgbinary.dat")).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn new_run_empties_an_existing_file_and_a_lower_step_restarts_it() {
        let dir = scratch_dir("restart");
        fs::write(dir.join("pgbinary.dat"), b"stale").unwrap();
        let mut pg = PgbinaryData::start_new_run(&dir).unwrap();
        assert_eq!(fs::read(dir.join("pgbinary.dat")).unwrap().len(), 0);
        pg.update(5, 1.0, Some(2), &[1.0, 2.0]).unwrap();
        pg.update(6, 2.0, Some(2), &[1.0, 2.0]).unwrap();
        // A step not above the newest node discards the list, so the file is
        // replaced and starts again with its header.
        pg.update(4, 3.0, Some(2), &[1.0, 2.0]).unwrap();
        let bytes = fs::read(dir.join("pgbinary.dat")).unwrap();
        assert_eq!(bytes.len(), 12 + (8 + 12 + 16));
        fs::remove_file(dir.join("pgbinary.dat")).unwrap();
        fs::remove_dir(&dir).unwrap();
    }
}
