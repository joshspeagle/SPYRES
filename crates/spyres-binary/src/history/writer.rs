// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary history header/row formatting and incremental file writers
//! (`binary/private/binary_history.f90:291-325`,
//! `binary/private/run_binary_support.f90:662-752`).

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use spyres_const::SECDAY;
use spyres_star::{
    format_mesa_dbl_width, format_mesa_header_str_width,
    push_mesa_6line_header, write_mesa_dbl_width, write_mesa_int_width,
    MesaCellValue, StarError, StarLogsWriter, MESA_REF_VERSION_NUMBER,
};

use crate::history::columns::{
    resolve_binary_history_columns, BinaryHistoryColumnSpec,
    BINARY_LOG_COL_WIDTH,
};
use crate::history::eval::{
    binary_history_row_as_f64_pairs, evaluate_binary_history_row,
};
use crate::system::system::BinarySystem;

/// Formats the 6-line MESA `26.4.1` `binary_history.data` header at width 32
/// (`do_binary_history_info` in `binary/private/binary_history.f90:291-325` and
/// `binary/defaults/binary_controls.defaults:119-121`).
#[must_use]
pub fn format_binary_history_file_header(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
) -> String {
    format_binary_history_file_header_with_extra(sys, specs, &[])
}

fn format_binary_history_file_header_with_extra(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
    extra_names: &[&str],
) -> String {
    let w = BINARY_LOG_COL_WIDTH;
    let hdr_items: [(&str, String); 9] = [
        (
            "version_number",
            format_mesa_header_str_width(MESA_REF_VERSION_NUMBER, w),
        ),
        (
            "initial_don_mass",
            format_mesa_dbl_width(sys.initial_mass_msun[0], w),
        ),
        (
            "initial_acc_mass",
            format_mesa_dbl_width(sys.initial_mass_msun[1], w),
        ),
        (
            "initial_period_days",
            format_mesa_dbl_width(sys.initial_binary_period_sec / SECDAY, w),
        ),
        ("compiler", format_mesa_header_str_width("rustc", w)),
        ("build", format_mesa_header_str_width("spyres", w)),
        (
            "MESA_SDK_version",
            format_mesa_header_str_width("spyres-0.1", w),
        ),
        (
            "math_backend",
            format_mesa_header_str_width(
                spyres_math::numerics_mode().as_str(),
                w,
            ),
        ),
        ("date", format_mesa_header_str_width("20260401", w)),
    ];
    let mut col_names: Vec<&str> =
        specs.iter().map(|sp| sp.column_name()).collect();
    col_names.extend_from_slice(extra_names);
    let mut out = String::with_capacity(512 + col_names.len() * 68);
    push_mesa_6line_header(&mut out, &hdr_items, &col_names, w);
    out
}

/// Formats one evaluated `binary_history.data` row line at width 32
/// (`binary/private/binary_history.f90:409-451`).
#[must_use]
pub fn format_binary_history_data_line(
    row: &[(String, MesaCellValue)],
) -> String {
    let w = BINARY_LOG_COL_WIDTH;
    let mut line = String::with_capacity(row.len() * (w + 1) + 1);
    for (_, val) in row {
        match *val {
            MesaCellValue::Int(i) => write_mesa_int_width(&mut line, i, w),
            MesaCellValue::Float(x) => write_mesa_dbl_width(&mut line, x, w),
        }
    }
    let _ = writeln!(line);
    line
}

/// Incremental `binary_history.data` writer that writes the 6-line MESA header
/// on the first recorded step and flushes every row immediately to disk (`#163`).
pub struct IncrementalBinaryHistoryWriter {
    path: PathBuf,
    specs: Vec<BinaryHistoryColumnSpec>,
    writer: Option<BufWriter<File>>,
    rows_written: usize,
    last_model_number: Option<usize>,
}

impl IncrementalBinaryHistoryWriter {
    /// Creates an incremental binary history writer targeting `path`.
    #[must_use]
    pub fn new(path: PathBuf, specs: Vec<BinaryHistoryColumnSpec>) -> Self {
        Self {
            path,
            specs,
            writer: None,
            rows_written: 0,
            last_model_number: None,
        }
    }

    /// Removes any pre-existing file at `self.path` before step 1.
    pub fn clear_stale_file(&self) -> Result<(), StarError> {
        if self.path.is_file() {
            fs::remove_file(&self.path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to clear stale {}: {e}",
                    self.path.display()
                ))
            })?;
        }
        Ok(())
    }

    /// Output file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of rows flushed to disk so far.
    #[must_use]
    pub const fn rows_written(&self) -> usize {
        self.rows_written
    }

    /// Evaluates `sys`, writes the header on the first row, appends the row, and
    /// flushes immediately (`write_binary_history_info` in `binary_history.f90:92-98`).
    pub fn write_step(&mut self, sys: &BinarySystem) -> Result<(), StarError> {
        if self.last_model_number == Some(sys.model_number) {
            return Ok(());
        }
        let row = evaluate_binary_history_row(sys, &self.specs)?;
        self.write_evaluated_row_with_extra(sys, row, &[])
    }

    fn write_evaluated_row_with_extra(
        &mut self,
        sys: &BinarySystem,
        mut row: Vec<(String, MesaCellValue)>,
        extra_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        if self.last_model_number == Some(sys.model_number) {
            return Ok(());
        }
        if self.writer.is_none() {
            if let Some(parent) =
                self.path.parent().filter(|p| !p.as_os_str().is_empty())
            {
                fs::create_dir_all(parent).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create binary log directory {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.path)
                .map_err(|e| {
                    StarError::IoError(format!(
                        "failed to open {}: {e}",
                        self.path.display()
                    ))
                })?;
            let mut bw = BufWriter::new(f);
            let extra_names: Vec<&str> =
                extra_cols.iter().map(|(k, _)| k.as_str()).collect();
            let hdr = format_binary_history_file_header_with_extra(
                sys,
                &self.specs,
                &extra_names,
            );
            bw.write_all(hdr.as_bytes()).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write header {}: {e}",
                    self.path.display()
                ))
            })?;
            self.writer = Some(bw);
        }

        for (name, val) in extra_cols {
            row.push((name.clone(), MesaCellValue::Float(*val)));
        }
        let line = format_binary_history_data_line(&row);
        if let Some(ref mut bw) = self.writer {
            bw.write_all(line.as_bytes()).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write row {}: {e}",
                    self.path.display()
                ))
            })?;
            bw.flush().map_err(|e| {
                StarError::IoError(format!(
                    "failed to flush {}: {e}",
                    self.path.display()
                ))
            })?;
        }
        self.rows_written += 1;
        self.last_model_number = Some(sys.model_number);
        Ok(())
    }
}

/// Coupled binary + component-star log coordinator (`run_binary_support.f90:662-752`).
pub struct BinaryLogsWriter {
    binary_specs: Vec<BinaryHistoryColumnSpec>,
    binary_writer: IncrementalBinaryHistoryWriter,
    star_writers: [Option<StarLogsWriter>; 2],
    history_interval_override: Option<usize>,
    append_to_star_history: bool,
}

impl BinaryLogsWriter {
    /// Initializes a [`BinaryLogsWriter`] rooted at `output_root` (writing
    /// `<output_root>/<log_directory>/<history_name>` plus component `LOGS1/` /
    /// `LOGS2/` files when `write_star_logs` is `true`).
    pub fn for_run(
        sys: &BinarySystem,
        case_dir: &Path,
        output_root: &Path,
        explicit_binary_history_file: Option<&Path>,
        history_interval_override: Option<usize>,
        write_star_logs: bool,
    ) -> Result<Self, StarError> {
        let binary_specs = resolve_binary_history_columns(sys, Some(case_dir))?;
        let bin_path = if let Some(exp) = explicit_binary_history_file {
            exp.to_path_buf()
        } else {
            output_root
                .join(sys.controls.log_directory.trim())
                .join(sys.controls.history_name.trim())
        };
        let binary_writer =
            IncrementalBinaryHistoryWriter::new(bin_path, binary_specs.clone());
        binary_writer.clear_stale_file()?;

        let mut star_writers = [None, None];
        if write_star_logs {
            for idx in 1..=2_usize {
                if let Some(star) = sys.star_ref(idx) {
                    star_writers[idx - 1] = Some(StarLogsWriter::for_stage(
                        star,
                        case_dir,
                        output_root,
                        history_interval_override,
                        None,
                    )?);
                }
            }
            if let (Some(w0), Some(w1)) = (&star_writers[0], &star_writers[1]) {
                if w0.log_dir() == w1.log_dir() {
                    return Err(StarError::InvalidInput(format!(
                        "two-star binary component log_directory paths collide at {}; set distinct log_directory values (e.g. LOGS1 and LOGS2)",
                        w0.log_dir().display()
                    )));
                }
            }
        }
        Ok(Self {
            binary_specs,
            binary_writer,
            star_writers,
            history_interval_override,
            append_to_star_history: sys.controls.append_to_star_history,
        })
    }

    /// Path to `binary_history.data`.
    #[must_use]
    pub fn binary_history_path(&self) -> &Path {
        self.binary_writer.path()
    }

    /// Records a converged coupled binary step (`run_binary_support.f90:662-752`),
    /// forwarding each component star's own pre-step `doing_first_model_of_run`
    /// flag (`star_is_first = [star_1, star_2]`), and clearing each written
    /// component star's per-write history flags (`history.f90:499`).
    pub fn record_step(
        &mut self,
        sys: &mut BinarySystem,
        star_is_first: [bool; 2],
        is_terminating: bool,
    ) -> Result<(), StarError> {
        self.record_step_with_extra(
            sys,
            star_is_first,
            is_terminating,
            &[],
            &[Vec::new(), Vec::new()],
        )
    }

    /// Returns whether `binary_history.data` or component `LOGS*` will consume
    /// extra history columns on the current step (`is_binary_due`, `is_star_due`).
    #[must_use]
    pub fn extra_history_due_flags(
        &self,
        sys: &BinarySystem,
        star_is_first: [bool; 2],
        is_terminating: bool,
    ) -> (bool, [bool; 2]) {
        let hist_int = self
            .history_interval_override
            .unwrap_or(sys.controls.history_interval);
        let bin_due = is_terminating
            || (hist_int > 0 && sys.model_number.is_multiple_of(hist_int));
        let star_due = [
            match (self.star_writers[0].as_ref(), sys.star_ref(1)) {
                (Some(sw), Some(star)) => {
                    sw.is_history_due(star, star_is_first[0], is_terminating)
                }
                _ => false,
            },
            match (self.star_writers[1].as_ref(), sys.star_ref(2)) {
                (Some(sw), Some(star)) => {
                    sw.is_history_due(star, star_is_first[1], is_terminating)
                }
                _ => false,
            },
        ];
        (bin_due, star_due)
    }

    /// Evaluates and writes binary and component logs for the current step with
    /// caller-supplied extra binary and component history columns (`#148`), and
    /// clears each written component star's per-write history flags
    /// (`star/private/history.f90:499`, `run_binary_support.f90:700`).
    pub fn record_step_with_extra(
        &mut self,
        sys: &mut BinarySystem,
        star_is_first: [bool; 2],
        is_terminating: bool,
        extra_bin_cols: &[(String, f64)],
        extra_star_cols: &[Vec<(String, f64)>; 2],
    ) -> Result<(), StarError> {
        let (bin_due, star_due) =
            self.extra_history_due_flags(sys, star_is_first, is_terminating);
        let any_star_hist_due = star_due[0] || star_due[1];

        let need_extra = self.append_to_star_history && any_star_hist_due;
        let evaluated = if bin_due || need_extra {
            Some(evaluate_binary_history_row(sys, &self.binary_specs)?)
        } else {
            None
        };

        let appended_bin_cols = if need_extra {
            evaluated
                .as_deref()
                .map_or_else(Vec::new, binary_history_row_as_f64_pairs)
        } else {
            Vec::new()
        };

        if bin_due {
            if let Some(row) = evaluated {
                self.binary_writer.write_evaluated_row_with_extra(
                    sys,
                    row,
                    extra_bin_cols,
                )?;
            }
        }

        // `star/private/history.f90:472-480` & `run_binary_support.f90:252-258`:
        // component `extra_cols`, then `binary` cols, then `extra_binary_cols`.
        for idx in 1..=2_usize {
            if !star_due[idx - 1] {
                continue;
            }
            if let (Some(sw), Some(star)) =
                (self.star_writers[idx - 1].as_mut(), sys.star_mut(idx))
            {
                let extra_bin_len = if self.append_to_star_history {
                    extra_bin_cols.len()
                } else {
                    0
                };
                let mut combined_star_cols = Vec::with_capacity(
                    extra_star_cols[idx - 1].len()
                        + appended_bin_cols.len()
                        + extra_bin_len,
                );
                combined_star_cols.extend_from_slice(&extra_star_cols[idx - 1]);
                if self.append_to_star_history {
                    combined_star_cols.extend_from_slice(&appended_bin_cols);
                    combined_star_cols.extend_from_slice(extra_bin_cols);
                }
                sw.record_step_with_extra(
                    star,
                    star_is_first[idx - 1],
                    is_terminating,
                    &combined_star_cols,
                )?;
                // `finish_step` (`star/private/evolve.f90:2318-2320, 2335`, via
                // `binary/private/run_binary_support.f90:700`).
                if star.controls.output.write_profiles_flag {
                    star.aux.step_hist.need_to_save_profiles_now = false;
                }
                star.aux.step_hist.need_to_update_history_now = false;
            }
        }
        Ok(())
    }
}
