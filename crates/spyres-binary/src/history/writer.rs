// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary history header/row formatting and incremental file writers
//! (`binary/private/binary_history.f90:291-325`,
//! `binary/private/run_binary_support.f90:662-752`).

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use spyres_const::SECDAY;
use spyres_star::io::photo_mesa_build::MesaPhotoContext;

use crate::system::photo_mesa_build::BinaryPhotoHistory;
use spyres_star::{
    MesaCellValue, StarError, StarLogsWriter, MESA_REF_VERSION_NUMBER,
};

use crate::history::columns::{
    resolve_binary_history_columns, BinaryHistoryColumnSpec,
};
use crate::history::eval::{
    binary_history_row_as_f64_pairs, evaluate_binary_history_row,
};
use crate::history::formats::{BinaryHistoryFormats, HistoryText};
use crate::system::system::BinarySystem;

/// Formats the 6-line MESA `26.4.1` `binary_history.data` header at width 32
/// (`do_binary_history_info` in `binary/private/binary_history.f90:291-325` and
/// `binary/defaults/binary_controls.defaults:119-121`).
#[must_use]
pub fn format_binary_history_file_header(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
) -> String {
    format_binary_history_file_header_with_extra(
        sys,
        specs,
        &[],
        &[],
        &BinaryHistoryFormats::default(),
    )
}

/// Header of `do_binary_history_info` (`binary/private/binary_history.f90:262-325`):
/// the fixed items, the `extra_binary_history_header_items`, then the column
/// numbers and names, written with the history edit descriptors.
fn format_binary_history_file_header_with_extra(
    sys: &BinarySystem,
    specs: &[BinaryHistoryColumnSpec],
    extra_names: &[&str],
    extra_header_items: &[(String, f64)],
    fmts: &BinaryHistoryFormats,
) -> String {
    enum Item<'a> {
        Str(&'a str),
        Dbl(f64),
    }
    let mut hdr_items: Vec<(&str, Item<'_>)> = vec![
        ("version_number", Item::Str(MESA_REF_VERSION_NUMBER)),
        ("initial_don_mass", Item::Dbl(sys.initial_mass_msun[0])),
        ("initial_acc_mass", Item::Dbl(sys.initial_mass_msun[1])),
        (
            "initial_period_days",
            Item::Dbl(sys.initial_binary_period_sec / SECDAY),
        ),
    ];
    for (name, value) in spyres_star::header_provenance() {
        hdr_items.push((name, Item::Str(value)));
    }
    for (name, val) in extra_header_items {
        hdr_items.push((name.as_str(), Item::Dbl(*val)));
    }
    let mut col_names: Vec<&str> =
        specs.iter().map(|sp| sp.column_name()).collect();
    col_names.extend_from_slice(extra_names);
    let mut out = HistoryText::default();
    for idx in 1..=hdr_items.len() {
        fmts.write_int(&mut out, i64::try_from(idx).unwrap_or(i64::MAX));
    }
    out.end_line();
    for (name, _) in &hdr_items {
        fmts.write_txt(&mut out, name.trim());
    }
    out.end_line();
    for (_, val) in &hdr_items {
        match val {
            Item::Str(v) => {
                fmts.write_txt(&mut out, &format!("\"{}\"", v.trim()));
            }
            Item::Dbl(x) => fmts.write_dbl(&mut out, *x),
        }
    }
    out.end_line();
    out.end_line();
    for idx in 1..=col_names.len() {
        fmts.write_int(&mut out, i64::try_from(idx).unwrap_or(i64::MAX));
    }
    out.end_line();
    for name in &col_names {
        fmts.write_txt(&mut out, name.trim());
    }
    out.end_line();
    out.finish()
}

/// Formats one evaluated `binary_history.data` row line at width 32
/// (`binary/private/binary_history.f90:409-451`).
#[must_use]
pub fn format_binary_history_data_line(
    row: &[(String, MesaCellValue)],
) -> String {
    format_binary_history_data_line_with(row, &BinaryHistoryFormats::default())
}

/// [`format_binary_history_data_line`] with the history edit descriptors;
/// a non-finite real is written as `-1d99` (`binary_history.f90:433-437`).
fn format_binary_history_data_line_with(
    row: &[(String, MesaCellValue)],
    fmts: &BinaryHistoryFormats,
) -> String {
    let mut line = HistoryText::default();
    for (_, val) in row {
        match *val {
            MesaCellValue::Int(i) => fmts.write_int(&mut line, i),
            MesaCellValue::Float(x) => fmts
                .write_dbl(&mut line, if x.is_finite() { x } else { -1.0e99 }),
        }
    }
    line.end_line();
    line.finish()
}

/// Incremental `binary_history.data` writer that writes the 6-line MESA header
/// on the first recorded step and flushes every row immediately to disk (`#163`).
pub struct IncrementalBinaryHistoryWriter {
    path: PathBuf,
    specs: Vec<BinaryHistoryColumnSpec>,
    formats: BinaryHistoryFormats,
    extra_header_items: Vec<(String, f64)>,
    writer: Option<BufWriter<File>>,
    rows_written: usize,
    last_model_number: Option<usize>,
    /// `b% open_new_history_file` (`binary/private/binary_evolve.f90:53, 64`;
    /// `binary/private/binary_history.f90:247-255`): `true` on fresh runs,
    /// `false` on restart so an existing `binary_history.data` is appended to.
    open_new_history_file: bool,
}

impl IncrementalBinaryHistoryWriter {
    /// Creates an incremental binary history writer targeting `path`.
    #[must_use]
    pub fn new(path: PathBuf, specs: Vec<BinaryHistoryColumnSpec>) -> Self {
        Self {
            path,
            specs,
            formats: BinaryHistoryFormats::default(),
            extra_header_items: Vec::new(),
            writer: None,
            rows_written: 0,
            last_model_number: None,
            open_new_history_file: true,
        }
    }

    /// Sets `b% open_new_history_file` (`binary/private/binary_evolve.f90:64`,
    /// `binary/private/binary_history.f90:248-255`).
    pub fn set_open_new_history_file(&mut self, open_new: bool) {
        self.open_new_history_file = open_new;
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

    /// Sets the history edit descriptors (`binary_history.f90:138-140`).
    pub fn set_formats(&mut self, formats: BinaryHistoryFormats) {
        self.formats = formats;
    }

    /// Whether the header is still to be written, i.e. whether the next row
    /// starts the log (`i0 == 1`, `binary/private/binary_history.f90:247-263`).
    #[must_use]
    pub fn header_pending(&self) -> bool {
        self.writer.is_none()
            && (self.open_new_history_file || !self.path.is_file())
    }

    /// Sets the `extra_binary_history_header_items` written in the header
    /// (`binary_history.f90:264-289`).
    pub fn set_extra_header_items(&mut self, items: Vec<(String, f64)>) {
        self.extra_header_items = items;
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
        // `binary/private/binary_history.f90:147-150`.
        if self.specs.is_empty() && extra_cols.is_empty() {
            println!(
                " WARNING: do not have any output specified for binary logs."
            );
            return Ok(());
        }
        // `binary/private/binary_history.f90:247-255`: check whether the file
        // exists before each write so a removed file gets a fresh header.
        if self.writer.is_some() && !self.path.is_file() {
            self.writer = None;
        }
        if self.writer.is_none() {
            if self.open_new_history_file || !self.path.is_file() {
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
                    &self.extra_header_items,
                    &self.formats,
                );
                bw.write_all(hdr.as_bytes()).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to write header {}: {e}",
                        self.path.display()
                    ))
                })?;
                self.open_new_history_file = false;
                self.writer = Some(bw);
            } else {
                // `binary/private/binary_history.f90:252-255`: `i0 = 3`,
                // append to existing file without rewriting the header.
                let f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)
                    .map_err(|e| {
                        StarError::IoError(format!(
                            "failed to open {} for appending: {e}",
                            self.path.display()
                        ))
                    })?;
                self.writer = Some(BufWriter::new(f));
            }
        }

        for (name, val) in extra_cols {
            row.push((name.clone(), MesaCellValue::Float(*val)));
        }
        let line = format_binary_history_data_line_with(&row, &self.formats);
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
    /// Whether `b% binary_history_values` has been evaluated in this run,
    /// which is when `number_of_binary_history_columns` gets set
    /// (`binary/private/binary_history.f90:158-159`).
    binary_values_evaluated: bool,
    /// The history words of the binary photo (`binary_photos.f90:136-149`).
    photo_history: BinaryPhotoHistory,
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
        let photo_history = BinaryPhotoHistory {
            column_spec: None,
            ..BinaryPhotoHistory::default()
        };
        Self::for_run_inner(
            sys,
            case_dir,
            output_root,
            explicit_binary_history_file,
            history_interval_override,
            write_star_logs,
            photo_history,
            false,
        )
    }

    /// Initializes a [`BinaryLogsWriter`] for a binary photo restart,
    /// preserving the binary photo's history metadata and restoring each star
    /// writer's [`StarLogsWriter::restore_photo_context`] from
    /// `model.aux.restart_photo`.
    pub fn for_restart(
        sys: &mut BinarySystem,
        case_dir: &Path,
        output_root: &Path,
        explicit_binary_history_file: Option<&Path>,
        history_interval_override: Option<usize>,
        write_star_logs: bool,
        photo_history: BinaryPhotoHistory,
    ) -> Result<Self, StarError> {
        let mut out = Self::for_run_inner(
            sys,
            case_dir,
            output_root,
            explicit_binary_history_file,
            history_interval_override,
            write_star_logs,
            photo_history,
            true,
        )?;
        for idx in 1..=2_usize {
            let ctx = sys
                .star_mut(idx)
                .and_then(|star| star.aux.restart_photo.take());
            if let (Some(sw), Some(ctx)) =
                (out.star_writers[idx - 1].as_mut(), ctx.as_ref())
            {
                sw.restore_photo_context(ctx);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn for_run_inner(
        sys: &BinarySystem,
        case_dir: &Path,
        output_root: &Path,
        explicit_binary_history_file: Option<&Path>,
        history_interval_override: Option<usize>,
        write_star_logs: bool,
        photo_history_in: BinaryPhotoHistory,
        is_restart: bool,
    ) -> Result<Self, StarError> {
        let binary_specs = resolve_binary_history_columns(sys, Some(case_dir))?;
        let bin_path = if let Some(exp) = explicit_binary_history_file {
            exp.to_path_buf()
        } else {
            output_root
                .join(sys.controls.log_directory.trim())
                .join(sys.controls.history_name.trim())
        };
        let mut binary_writer =
            IncrementalBinaryHistoryWriter::new(bin_path, binary_specs.clone());
        binary_writer
            .set_formats(BinaryHistoryFormats::from_controls(&sys.controls)?);
        // `binary/private/binary_evolve.f90:53, 64` and
        // `binary/private/binary_history.f90:247-255`: preserve an existing
        // `binary_history.data` on restart so rows append without a new header.
        binary_writer.set_open_new_history_file(!is_restart);
        if !is_restart {
            binary_writer.clear_stale_file()?;
        }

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
        let binary_values_evaluated =
            is_restart && photo_history_in.number_of_columns >= 0;
        let photo_history = if is_restart {
            let mut h = photo_history_in;
            if h.column_spec.is_none() {
                h.column_spec =
                    Some(binary_specs.iter().map(|s| s.spec_code()).collect());
            }
            h
        } else {
            // `binary_history_specs.f90:229-247`: the spec array always exists
            // after `set_binary_history_columns`.
            BinaryPhotoHistory {
                column_spec: Some(
                    binary_specs.iter().map(|s| s.spec_code()).collect(),
                ),
                ..BinaryPhotoHistory::default()
            }
        };
        Ok(Self {
            photo_history,
            binary_specs,
            binary_writer,
            star_writers,
            history_interval_override,
            append_to_star_history: sys.controls.append_to_star_history,
            binary_values_evaluated,
        })
    }

    /// Whether the binary log header is still to be written.
    #[must_use]
    pub fn binary_history_header_pending(&self) -> bool {
        self.binary_writer.header_pending()
    }

    /// Sets the `extra_binary_history_header_items` of the binary log
    /// header (`binary/private/binary_history.f90:264-289`).
    pub fn set_extra_binary_history_header_items(
        &mut self,
        items: Vec<(String, f64)>,
    ) {
        self.binary_writer.set_extra_header_items(items);
    }

    /// Whether binary history values have been evaluated in this run, so
    /// that `number_of_binary_history_columns` is set
    /// (`binary/private/binary_history.f90:158-159`).
    #[must_use]
    pub const fn binary_history_values_evaluated(&self) -> bool {
        self.binary_values_evaluated
    }

    /// `b% binary_history_values` for the current state: the standard
    /// columns followed by `extra_bin_cols`, integer columns as `dble`
    /// (`do_get_data_for_binary_history_columns`,
    /// `binary/private/binary_history.f90:136-200`). Marks the values as
    /// evaluated.
    ///
    /// # Errors
    /// Returns the error of [`evaluate_binary_history_row`].
    pub fn binary_history_values(
        &mut self,
        sys: &BinarySystem,
        extra_bin_cols: &[(String, f64)],
    ) -> Result<Vec<f64>, StarError> {
        let row = evaluate_binary_history_row(sys, &self.binary_specs)?;
        self.binary_values_evaluated = true;
        self.note_history_evaluated(sys, &row, extra_bin_cols)?;
        Ok(binary_history_row_as_f64_pairs(&row)
            .into_iter()
            .map(|(_, v)| v)
            .chain(extra_bin_cols.iter().map(|(_, v)| *v))
            .collect())
    }

    /// Records what `do_binary_history_info` leaves in `b%` after it
    /// evaluates the values: the column count, names and integer flags
    /// (`binary/private/binary_history.f90:150-212, 367-451`), the model
    /// number (`:331`) and `need_to_set_binary_history_names_etc = .false.`
    /// (`:342`).
    fn note_history_evaluated(
        &mut self,
        sys: &BinarySystem,
        row: &[(String, MesaCellValue)],
        extra_bin_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        let h = &mut self.photo_history;
        h.names = row
            .iter()
            .map(|(n, _)| n.clone())
            .chain(extra_bin_cols.iter().map(|(n, _)| n.clone()))
            .collect();
        h.value_is_integer = row
            .iter()
            .map(|(_, v)| matches!(v, MesaCellValue::Int(_)))
            .chain(extra_bin_cols.iter().map(|_| false))
            .collect();
        h.number_of_columns = i32::try_from(h.names.len()).map_err(|_| {
            StarError::InvalidInput("too many binary history columns".into())
        })?;
        h.model_number_of_values =
            i32::try_from(sys.model_number).map_err(|_| {
                StarError::InvalidInput("binary model_number overflow".into())
            })?;
        h.need_to_set_names_etc = false;
        Ok(())
    }

    /// The history words of the binary photo, as the last evaluation of
    /// the binary history values left them (`binary_photos.f90:136-149`).
    #[must_use]
    pub const fn photo_history(&self) -> &BinaryPhotoHistory {
        &self.photo_history
    }

    /// The photo words star `idx`'s LOGS writer holds, the filename words
    /// and the history part (`star/private/photo_out.f90:96-99, 141-157`),
    /// for the star photos `do_saves_for_binary` writes
    /// (`binary/private/binary_photos.f90:52-61`). Empty when the run
    /// writes no LOGS for that star.
    ///
    /// # Errors
    /// Propagates [`StarLogsWriter::update_photo_context`] failures.
    pub fn star_photo_context(
        &self,
        idx: usize,
    ) -> Result<MesaPhotoContext, StarError> {
        let mut ctx = MesaPhotoContext::default();
        if let Some(Some(w)) = self.star_writers.get(idx.wrapping_sub(1)) {
            w.update_photo_context(&mut ctx)?;
        }
        Ok(ctx)
    }

    /// Path of the binary history file.
    #[must_use]
    pub fn binary_history_path(&self) -> &Path {
        self.binary_writer.path()
    }

    /// Path of component star `idx` (`1` or `2`) history file, when written.
    #[must_use]
    pub fn star_history_path(&self, idx: usize) -> Option<&Path> {
        self.star_writers
            .get(idx.wrapping_sub(1))
            .and_then(|opt| opt.as_ref())
            .and_then(StarLogsWriter::history_path)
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
            let row = evaluate_binary_history_row(sys, &self.binary_specs)?;
            if bin_due {
                // `binary/private/binary_history.f90:56-90, 92-98, 158-159, 331, 342`:
                // `data_for_binary_history_columns` (called by component star
                // history when `append_to_star_history` is set) does not invoke
                // `do_binary_history_info`, so only `write_binary_history_info`
                // sets `number_of_binary_history_columns` and the binary photo
                // history state.
                self.binary_values_evaluated = true;
                self.note_history_evaluated(sys, &row, extra_bin_cols)?;
            }
            Some(row)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::columns::default_binary_history_specs;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    fn make_test_binary() -> BinarySystem {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        spyres_star::io::report::set_phot_info(&mut s1);
        BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0)
    }

    fn scratch_hist_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("spyres_bin_hist_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("binary_history.data")
    }

    #[test]
    fn restart_appends_existing_binary_history_without_duplicate_header() {
        let path = scratch_hist_path("append_existing");
        let mut bin = make_test_binary();
        let specs = default_binary_history_specs();

        let mut w1 =
            IncrementalBinaryHistoryWriter::new(path.clone(), specs.clone());
        bin.model_number = 1;
        assert!(w1.header_pending());
        w1.write_step(&bin).unwrap();
        bin.model_number = 2;
        w1.write_step(&bin).unwrap();
        drop(w1);

        let initial_lines = fs::read_to_string(&path).unwrap().lines().count();
        assert_eq!(initial_lines, 8); // 6-line header + 2 rows

        let mut w2 = IncrementalBinaryHistoryWriter::new(path.clone(), specs);
        w2.set_open_new_history_file(false);
        assert!(!w2.header_pending());
        bin.model_number = 3;
        w2.write_step(&bin).unwrap();
        drop(w2);

        let content = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 9);
        assert_eq!(
            content.matches("version_number").count(),
            1,
            "restart must not duplicate the 6-line header"
        );
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn restart_writes_header_when_binary_history_file_is_absent() {
        let path = scratch_hist_path("absent_file");
        let mut bin = make_test_binary();
        let specs = default_binary_history_specs();

        let mut w = IncrementalBinaryHistoryWriter::new(path.clone(), specs);
        w.set_open_new_history_file(false);
        assert!(w.header_pending());
        bin.model_number = 5;
        w.write_step(&bin).unwrap();
        drop(w);

        let content = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 7); // 6-line header + 1 row
        assert_eq!(content.matches("version_number").count(), 1);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
