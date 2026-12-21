// SPDX-License-Identifier: GPL-3.0-or-later
//! `history.data` 6-line header/row ASCII formatting and incremental flushing
//! writer (`star/private/history.f90:378-557`).

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use spyres_const::{L_SUN, M_SUN, R_SUN};

use super::eval::{
    eval_colors_for_model, evaluate_star_history_cells_with_ctx,
};
use super::specs::{HistoryColumnSpec, MesaCellValue};
use crate::controls::StarError;
use crate::io::report::log_formats::{LogHeaderValue, StarLogFormats};
use crate::io::report::{StepReportContext, MESA_REF_VERSION_NUMBER};
use crate::state::model::StarModel;

/// Upstream accepts any extra header item name, blank included
/// (`star/private/history.f90:337-345`, `star/private/profile.f90:504-508`
/// only warn about names left at 'unknown'), so there is nothing to check.
#[allow(clippy::unnecessary_wraps)]
pub(crate) const fn validate_extra_header_items(
    _kind: &str,
    _items: &[(String, f64)],
) -> Result<(), StarError> {
    Ok(())
}

/// Formats the 6-line MESA `26.4.1` `history.data` header (`do_history_info` in
/// `star/private/history.f90:378-405, 469-484`).
#[must_use]
pub fn format_star_history_file_header(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
) -> String {
    format_star_history_file_header_with_extra(model, specs, &[])
}

/// Formats the 6-line MESA `26.4.1` `history.data` header including optional
/// appended extra/binary columns (`do_binary_col` in `star/private/history.f90:548-557`).
#[must_use]
pub fn format_star_history_file_header_with_extra(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
    extra_col_names: &[&str],
) -> String {
    format_star_history_file_header_with_extras(
        model,
        specs,
        &[],
        extra_col_names,
    )
}

/// Formats the 6-line MESA `26.4.1` `history.data` header including both
/// `extra_history_header_items` (`star/private/history.f90:353-398`) and
/// appended extra/binary column names (`star/private/history.f90:548-557`),
/// with upstream's default edit descriptors.
#[must_use]
pub fn format_star_history_file_header_with_extras(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
    extra_header_items: &[(String, f64)],
    extra_col_names: &[&str],
) -> String {
    format_star_history_file_header_fmt(
        model,
        &StarLogFormats::Default,
        specs,
        extra_header_items,
        extra_col_names,
    )
}

/// Formats the 6-line `history.data` header with the edit descriptors
/// `fmts` (`star_history_{dbl,int,txt}_format`, `do_history_info` in
/// `star/private/history.f90:93-95, 353-405, 469-484`).
#[must_use]
pub fn format_star_history_file_header_fmt(
    model: &StarModel,
    fmts: &StarLogFormats,
    specs: &[HistoryColumnSpec],
    extra_header_items: &[(String, f64)],
    extra_col_names: &[&str],
) -> String {
    let o = &model.controls.output;
    let mut hdr_items: Vec<(&str, LogHeaderValue)> =
        Vec::with_capacity(11 + extra_header_items.len());
    hdr_items.push((
        "version_number",
        LogHeaderValue::Str(MESA_REF_VERSION_NUMBER.to_owned()),
    ));
    for (name, value) in crate::io::report::header_provenance() {
        hdr_items.push((name, LogHeaderValue::Str(value.to_owned())));
    }
    // `write_val` writes header values with `dbl_fmt` and no bad-value
    // substitution (`star/private/history.f90:1223-1236`).
    hdr_items.push(("burn_min1", LogHeaderValue::Dbl(o.burn_min1)));
    hdr_items.push(("burn_min2", LogHeaderValue::Dbl(o.burn_min2)));
    hdr_items.push(("msun", LogHeaderValue::Dbl(M_SUN)));
    hdr_items.push(("rsun", LogHeaderValue::Dbl(R_SUN)));
    hdr_items.push(("lsun", LogHeaderValue::Dbl(L_SUN)));
    for (name, val) in extra_header_items {
        hdr_items.push((name.trim(), LogHeaderValue::Dbl(*val)));
    }
    let spec_names: Vec<String> =
        specs.iter().map(HistoryColumnSpec::column_name).collect();
    let mut col_names: Vec<&str> =
        Vec::with_capacity(spec_names.len() + extra_col_names.len());
    for n in &spec_names {
        col_names.push(n.as_str());
    }
    col_names.extend_from_slice(extra_col_names);

    let mut out = String::with_capacity(512 + col_names.len() * 84);
    fmts.push_header(&mut out, &hdr_items, &col_names);
    out
}

/// Formats one evaluated `history.data` row line plus optional appended `f64`
/// columns (`do_binary_col` in `star/private/history.f90:548-557`), with
/// upstream's default edit descriptors.
#[must_use]
pub fn format_star_history_data_line_with_extra(
    row: &[(String, MesaCellValue)],
    extra_cols: &[(String, f64)],
) -> String {
    format_star_history_data_line_fmt(&StarLogFormats::Default, row, extra_cols)
}

/// Formats one `history.data` row with the edit descriptors `fmts`: a bad
/// real is written as `-1d99` (`star/private/history.f90:1168-1174`), an
/// integer with `int_fmt` (`:1184`), and appended extra/binary columns
/// as `-1d99` when bad (`:548-557`).
#[must_use]
pub fn format_star_history_data_line_fmt(
    fmts: &StarLogFormats,
    row: &[(String, MesaCellValue)],
    extra_cols: &[(String, f64)],
) -> String {
    let mut line =
        String::with_capacity((row.len() + extra_cols.len()) * 41 + 1);
    let dbl = |line: &mut String, x: f64| {
        fmts.dbl(line, if x.is_finite() { x } else { -1.0e99 });
    };
    for (_, val) in row {
        match *val {
            MesaCellValue::Int(i) => fmts.int(&mut line, i),
            MesaCellValue::Float(x) => dbl(&mut line, x),
        }
    }
    for (_, x) in extra_cols {
        dbl(&mut line, *x);
    }
    let _ = writeln!(line);
    line
}

/// Incremental `LOGS/history.data` writer that writes the 6-line MESA header on
/// the first recorded step (or to `<log_dir>/<star_history_header_name>` when
/// configured per `star/private/history.f90:315-318, 423-431`) and flushes every
/// row immediately to disk (`#163`).
pub struct IncrementalHistoryWriter {
    path: PathBuf,
    header_path: Option<PathBuf>,
    specs: Vec<HistoryColumnSpec>,
    colors_specs: Vec<HistoryColumnSpec>,
    writer: Option<BufWriter<File>>,
    rows_written: usize,
    /// `s% history_names`, `s% history_value_is_integer` and
    /// `s% model_number_of_history_values` as the last row left them
    /// (`star/private/history.f90:160-190, 493`), for the photo.
    photo_columns: Option<(Vec<String>, Vec<bool>, usize)>,
    /// Last evaluated full history row `(model_number, vals)` cached for
    /// `pgstar_hist` reuse (`#1796`).
    last_row_vals: Option<(usize, Vec<f64>)>,
}

struct EvaluatedHistoryRow {
    row: Vec<(String, MesaCellValue)>,
    colors_tail: Vec<(String, f64)>,
    vals: Vec<f64>,
    col_err: Option<StarError>,
}

fn evaluate_history_row_common(
    model: &StarModel,
    regular_specs: &[HistoryColumnSpec],
    colors_specs: &[HistoryColumnSpec],
    ctx: &StepReportContext,
    extra_cols: &[(String, f64)],
    write_colors_csv: bool,
) -> Result<EvaluatedHistoryRow, StarError> {
    // `do_col_pass3` (`star/private/history.f90:1148-1156`): a column whose
    // `history_getval` fails is written as the integer `-99999999` and
    // the row is completed. `history_getval` resets `ierr = 0` on entry
    // (`:1265`), so the `ierr` `do_history_info` returns is that of the
    // last column that called it (region columns do not).
    let cells =
        evaluate_star_history_cells_with_ctx(model, regular_specs, ctx)?;
    let mut col_err: Option<StarError> = None;
    let row: Vec<(String, MesaCellValue)> = cells
        .into_iter()
        .zip(regular_specs)
        .map(|(cell, sp)| {
            let calls_getval = !sp.is_region();
            match cell {
                Ok(c) => {
                    if calls_getval {
                        col_err = None;
                    }
                    c
                }
                Err(e) => {
                    let name = sp.column_name();
                    println!(" missing log info for {}", name.trim());
                    col_err = Some(e);
                    (name, MesaCellValue::Int(-99_999_999))
                }
            }
        })
        .collect();

    let mut colors_tail = Vec::with_capacity(colors_specs.len());
    if let Some(c_ctx) = colors_specs
        .first()
        .and_then(HistoryColumnSpec::colors_context)
    {
        let out = eval_colors_for_model(model, ctx, c_ctx, write_colors_csv)?;
        for sp in colors_specs {
            let val = match sp {
                HistoryColumnSpec::ColorBolMag(_) => out.mag_bol,
                HistoryColumnSpec::ColorBolFlux(_) => out.flux_bol,
                HistoryColumnSpec::ColorInterpRad(_) => out.interp_rad,
                HistoryColumnSpec::ColorBand(_, idx) => {
                    *out.filter_mags.get(*idx).ok_or_else(|| {
                        StarError::InvalidInput(format!(
                            "colors history column {idx} out of range (len={})",
                            out.filter_mags.len()
                        ))
                    })?
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "non-colors spec {} in colors columns",
                        other.column_name()
                    )));
                }
            };
            colors_tail.push((sp.column_name(), val));
        }
    }

    let mut vals =
        Vec::with_capacity(row.len() + extra_cols.len() + colors_tail.len());
    for (_, cell) in &row {
        vals.push(match *cell {
            MesaCellValue::Int(i) => i as f64,
            MesaCellValue::Float(x) => x,
        });
    }
    for (_, x) in extra_cols {
        vals.push(*x);
    }
    for (_, x) in &colors_tail {
        vals.push(*x);
    }

    Ok(EvaluatedHistoryRow {
        row,
        colors_tail,
        vals,
        col_err,
    })
}

/// Evaluates `all_specs` + `extra_cols` in `history_names_dict` order without
/// opening or writing `history.data`, replicating `do_get_data_for_history_columns`
/// for `update_pgstar_data` (`star/private/pgstar_full.f90:1572-1614`,
/// `star/private/history.f90:40-53, 493-499, 584-595`).
pub(crate) fn evaluate_history_row_for_pgstar(
    model: &mut StarModel,
    all_specs: &[HistoryColumnSpec],
    ctx: &StepReportContext,
    extra_cols: &[(String, f64)],
) -> Result<Vec<f64>, StarError> {
    let (colors_specs, regular_specs): (Vec<_>, Vec<_>) = all_specs
        .iter()
        .cloned()
        .partition(HistoryColumnSpec::is_colors);
    let ncols = regular_specs.len() + extra_cols.len() + colors_specs.len();
    if ncols == 0 {
        return Ok(Vec::new());
    }
    super::names::check_number_of_history_columns(model, ncols);
    let eval = evaluate_history_row_common(
        model,
        &regular_specs,
        &colors_specs,
        ctx,
        extra_cols,
        false,
    )?;
    super::names::define_history_names(
        model,
        eval.row
            .iter()
            .map(|(n, _)| n.as_str())
            .chain(extra_cols.iter().map(|(n, _)| n.as_str()))
            .chain(eval.colors_tail.iter().map(|(n, _)| n.as_str())),
    );
    model.with_internal_controls_diff(
        "history:need_to_set_history_names_etc:l495",
        "star/private/history.f90:495-499",
        |c| c.output.need_to_set_history_names_etc = false,
    );
    eval.col_err.map_or(Ok(eval.vals), Err)
}

impl IncrementalHistoryWriter {
    /// Creates an incremental writer targeting `path` with resolved `specs`.
    #[must_use]
    pub fn new(path: PathBuf, specs: Vec<HistoryColumnSpec>) -> Self {
        Self::with_header_path(path, None, specs)
    }

    /// Creates an incremental writer targeting `path` with an optional split
    /// `header_path` (`star_history_header_name`).
    #[must_use]
    pub fn with_header_path(
        path: PathBuf,
        header_path: Option<PathBuf>,
        specs: Vec<HistoryColumnSpec>,
    ) -> Self {
        // Place `&colors` columns after `extra_cols` in `history.data`,
        // matching `star/private/history.f90:472-483, 572-581`.
        let (colors_specs, regular_specs): (Vec<_>, Vec<_>) =
            specs.into_iter().partition(HistoryColumnSpec::is_colors);
        Self {
            path,
            header_path,
            specs: regular_specs,
            colors_specs,
            writer: None,
            rows_written: 0,
            photo_columns: None,
            last_row_vals: None,
        }
    }

    /// Returns the last written history row values when they match `model_number`.
    #[must_use]
    pub(crate) fn last_row_for_model(&self, model_number: usize) -> Option<&[f64]> {
        self.last_row_vals
            .as_ref()
            .filter(|(mnum, _)| *mnum == model_number)
            .map(|(_, vals)| vals.as_slice())
    }

    /// The history part of a MESA photo (`star/private/photo_out.f90:
    /// 141-157`): the spec codes of the columns read from
    /// `history_columns.list` and the names, integer flags and model number
    /// of the last row. `None` before the first row.
    ///
    /// # Errors
    /// Propagates [`crate::io::star_history_def::history_column_names_init`]
    /// failures.
    pub fn photo_history_info(
        &self,
    ) -> Result<Option<crate::io::photo_mesa_build::PhotoHistoryInfo>, StarError>
    {
        let Some((names, is_integer, mnum)) = &self.photo_columns else {
            return Ok(None);
        };
        let registry =
            crate::io::star_history_def::history_column_names_init()?;
        let spec = self
            .specs
            .iter()
            .filter_map(|sp| {
                crate::io::photo_mesa_build::history_spec_code(sp, &registry)
            })
            .collect();
        Ok(Some(crate::io::photo_mesa_build::PhotoHistoryInfo {
            spec,
            names: names.clone(),
            is_integer: is_integer.clone(),
            model_number_of_history_values: i32::try_from(*mnum)
                .unwrap_or(i32::MAX),
            need_to_set_history_names_etc: false,
        }))
    }

    /// Takes over the history part a restart photo holds
    /// (`star/private/photo_in.f90:242-277`): the names, integer flags and
    /// model number of the last row, as [`Self::photo_history_info`]
    /// reports them for the next photo.
    pub fn restore_photo_history_info(
        &mut self,
        h: &crate::io::photo_mesa_build::PhotoHistoryInfo,
    ) {
        if h.names.is_empty() {
            return;
        }
        self.photo_columns = Some((
            h.names.clone(),
            h.is_integer.clone(),
            usize::try_from(h.model_number_of_history_values).unwrap_or(0),
        ));
    }

    /// Removes any pre-existing file at `self.path` (and `self.header_path`) before
    /// step 1 so a step-1 stage failure never leaves a previous stage's file intact.
    pub fn clear_stale_file(&self) -> Result<(), StarError> {
        if self.path.is_file() {
            fs::remove_file(&self.path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to clear stale {}: {e}",
                    self.path.display()
                ))
            })?;
        }
        if let Some(ref hp) = self.header_path {
            if hp.is_file() {
                fs::remove_file(hp).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to clear stale {}: {e}",
                        hp.display()
                    ))
                })?;
            }
        }
        Ok(())
    }

    /// Output file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of data rows flushed to disk so far.
    #[must_use]
    pub const fn rows_written(&self) -> usize {
        self.rows_written
    }

    fn files_exist_for_append(&self) -> bool {
        // `star/private/history.f90:310-313`: upstream checks only
        // `inquire(file = trim(fname), exist = history_file_exists)` on
        // `star_history_name` (regardless of file size or `star_history_header_name`).
        self.path.exists()
    }

    /// Returns whether the next write for `model` and `is_first_step` will
    /// write a fresh 6-line header rather than appending to an existing file
    /// (`star/private/history.f90:311-322`).
    #[must_use]
    pub fn will_write_header(
        &self,
        model: &StarModel,
        is_first_step: bool,
    ) -> bool {
        let force_replace = model.controls.output.need_to_set_history_names_etc;
        if self.writer.is_some() && !force_replace && self.path.exists() {
            return false;
        }
        force_replace || is_first_step || !self.files_exist_for_append()
    }

    /// Evaluates `model`, writes the header on the first row, appends the row,
    /// clears `need_to_set_history_names_etc`, and flushes immediately
    /// (`write_history_info` in `star/private/history.f90:48-53, 499`).
    pub fn write_step(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.write_step_with_extra(model, &[])
    }

    /// Evaluates `model` plus optional extra/binary columns (`append_to_star_history`
    /// in `star/private/history.f90:475-477, 548-557`), writes the header on the
    /// first row, appends the row, clears `need_to_set_history_names_etc`, and
    /// flushes immediately.
    pub fn write_step_with_extra(
        &mut self,
        model: &mut StarModel,
        extra_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        let ctx = StepReportContext::compute_checked(model)?;
        self.write_step_with_ctx_and_extra(model, &ctx, extra_cols)
    }

    /// Evaluates `model` reusing `ctx`, writes the header on the first row, appends
    /// the row, clears `need_to_set_history_names_etc`, and flushes immediately.
    pub fn write_step_with_ctx_and_extra(
        &mut self,
        model: &mut StarModel,
        ctx: &StepReportContext,
        extra_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        self.write_step_with_ctx_and_extras(model, ctx, &[], extra_cols)
    }

    /// Evaluates `model` reusing `ctx` with both `extra_history_header_items`
    /// (`star/private/history.f90:353-398`) and appended `extra_cols`, writing
    /// the header when replacing or creating the file, clearing
    /// `need_to_set_history_names_etc`, and flushing immediately.
    pub fn write_step_with_ctx_and_extras(
        &mut self,
        model: &mut StarModel,
        ctx: &StepReportContext,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        let is_first_step = model.doing_first_model_of_run;
        self.write_step_with_ctx_and_extras_for_step(
            model,
            ctx,
            extra_header_items,
            extra_cols,
            is_first_step,
        )
    }

    /// Evaluates `model` reusing `ctx` with explicit `is_first_step`
    /// (`doing_first_model_of_run`), replacing an existing file only when
    /// `self.path` does not exist (`history.f90:310-313`), `is_first_step` is
    /// true, or `need_to_set_history_names_etc` is set, otherwise opening
    /// for append (`i0 = 3` in `star/private/history.f90:311-322`), and
    /// clearing `need_to_set_history_names_etc` after writing (`history.f90:499`).
    pub fn write_step_with_ctx_and_extras_for_step(
        &mut self,
        model: &mut StarModel,
        ctx: &StepReportContext,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, f64)],
        is_first_step: bool,
    ) -> Result<(), StarError> {
        // `star/private/history.f90:121-126`.
        if self.specs.len() + extra_cols.len() + self.colors_specs.len() == 0 {
            println!(" WARNING: do not have any output specified for logs.");
            return Err(StarError::InvalidInput(String::from(
                "do not have any output specified for logs \
                 (star/private/history.f90:121-126)",
            )));
        }
        // `star/private/history.f90:130-151`.
        super::names::check_number_of_history_columns(
            model,
            self.specs.len() + extra_cols.len() + self.colors_specs.len(),
        );
        // `dbl_fmt`, `int_fmt`, `txt_fmt` (`star/private/history.f90:93-95`).
        let fmts = StarLogFormats::history(&model.controls)?;
        let force_replace = model.controls.output.need_to_set_history_names_etc;
        // Upstream checks for the file before every row and, when it is
        // gone, writes a new one with its header as on the first row
        // (`star/private/history.f90:312-314`).
        if self.writer.is_some() && (force_replace || !self.path.exists()) {
            self.writer = None;
        }
        let header_row = if self.writer.is_none() {
            let replace_existing = force_replace
                || is_first_step
                || !self.files_exist_for_append();
            if replace_existing {
                validate_extra_header_items("history", extra_header_items)?;
                if let Some(parent) =
                    self.path.parent().filter(|p| !p.as_os_str().is_empty())
                {
                    fs::create_dir_all(parent).map_err(|e| {
                        StarError::IoError(format!(
                            "failed to create log directory {}: {e}",
                            parent.display()
                        ))
                    })?;
                }
                let color_names: Vec<String> = self
                    .colors_specs
                    .iter()
                    .map(HistoryColumnSpec::column_name)
                    .collect();
                let mut extra_names: Vec<&str> =
                    Vec::with_capacity(extra_cols.len() + color_names.len());
                extra_names.extend(extra_cols.iter().map(|(k, _)| k.as_str()));
                extra_names.extend(color_names.iter().map(String::as_str));
                let hdr = format_star_history_file_header_fmt(
                    model,
                    &fmts,
                    &self.specs,
                    extra_header_items,
                    &extra_names,
                );
                if let Some(ref hp) = self.header_path {
                    if let Some(hparent) =
                        hp.parent().filter(|p| !p.as_os_str().is_empty())
                    {
                        fs::create_dir_all(hparent).map_err(|e| {
                            StarError::IoError(format!(
                                "failed to create header directory {}: {e}",
                                hparent.display()
                            ))
                        })?;
                    }
                    fs::write(hp, hdr.as_bytes()).map_err(|e| {
                        StarError::IoError(format!(
                            "failed to write history header {}: {e}",
                            hp.display()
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
                if self.header_path.is_none() {
                    bw.write_all(hdr.as_bytes()).map_err(|e| {
                        StarError::IoError(format!(
                            "failed to write history header {}: {e}",
                            self.path.display()
                        ))
                    })?;
                }
                self.writer = Some(bw);
                true
            } else {
                // `star/private/history.f90:319-322`: `i0 = 3`, append row to
                // the existing file without rewriting headers.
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
                false
            }
        } else {
            false
        };

        let eval = evaluate_history_row_common(
            model,
            &self.specs,
            &self.colors_specs,
            ctx,
            extra_cols,
            true,
        )?;
        let EvaluatedHistoryRow {
            row,
            colors_tail,
            vals,
            col_err,
        } = eval;
        // `history.f90:170-190`: names and integer flags are set while
        // `need_to_set_history_names_etc` holds; the model number on every
        // evaluation (`:493`).
        let mnum = model.model_number;
        match self.photo_columns.as_mut() {
            Some(pc) if !force_replace => pc.2 = mnum,
            _ => {
                let mut names: Vec<String> =
                    row.iter().map(|(n, _)| n.clone()).collect();
                let mut is_int: Vec<bool> = row
                    .iter()
                    .map(|(_, v)| matches!(v, MesaCellValue::Int(_)))
                    .collect();
                names.extend(extra_cols.iter().map(|(n, _)| n.clone()));
                names.extend(colors_tail.iter().map(|(n, _)| n.clone()));
                is_int.resize(names.len(), false);
                self.photo_columns = Some((names, is_int, mnum));
            }
        }
        let line = if colors_tail.is_empty() {
            format_star_history_data_line_fmt(&fmts, &row, extra_cols)
        } else {
            let mut tail: Vec<(String, f64)> =
                Vec::with_capacity(extra_cols.len() + colors_tail.len());
            tail.extend(extra_cols.iter().cloned());
            tail.extend(colors_tail.iter().cloned());
            format_star_history_data_line_fmt(&fmts, &row, &tail)
        };
        if let Some(ref mut bw) = self.writer {
            bw.write_all(line.as_bytes()).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write history row to {}: {e}",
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
        // Upstream opens the file for every row: it replaces the file on the
        // first row of a run (or when the file is gone) and appends after
        // that (`star/private/history.f90:307-321`). Appending from here on
        // keeps the rows another writer adds to the same file in between
        // (the stars of a multi-star run, `star/job/multi_stars_extras.inc`).
        if header_row && self.writer.is_some() {
            let f = OpenOptions::new().append(true).open(&self.path).map_err(
                |e| {
                    StarError::IoError(format!(
                        "failed to reopen {} for appending: {e}",
                        self.path.display()
                    ))
                },
            )?;
            self.writer = Some(BufWriter::new(f));
        }
        // `do_name` in pass 2 (`star/private/history.f90:584-595`), in
        // column order: specs, extra and binary columns, colors.
        super::names::define_history_names(
            model,
            row.iter()
                .map(|(n, _)| n.as_str())
                .chain(extra_cols.iter().map(|(n, _)| n.as_str()))
                .chain(colors_tail.iter().map(|(n, _)| n.as_str())),
        );
        model.with_internal_controls_diff(
            "history:need_to_set_history_names_etc:l495",
            "star/private/history.f90:495-499",
            |c| c.output.need_to_set_history_names_etc = false,
        );
        self.rows_written += 1;
        self.last_row_vals = Some((model.model_number, vals));
        col_err.map_or(Ok(()), Err)
    }
}
