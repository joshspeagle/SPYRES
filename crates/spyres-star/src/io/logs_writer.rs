// SPDX-License-Identifier: GPL-3.0-or-later
//! Stage-level `LOGS/` coordinator writing `history.data`, `profileN.data`, and
//! `profiles.index` incrementally (infrastructure, no upstream counterpart;
//! implements `do_one_check_model` / `terminate_normal_evolve_loop` cadence).

use std::fs;
use std::path::{Path, PathBuf};

use crate::controls::StarError;
use crate::io::history::{
    resolve_star_history_columns, HistoryColumnSpec, IncrementalHistoryWriter,
};
use crate::io::profile::writer::{
    format_star_profile_parts_with_extras_impl, validate_extra_profile_inputs,
    write_profile_sidecars, zero_unused_velocity_and_omega, DELTA_PRIORITY,
};
use crate::io::profile::{
    default_star_profile_specs, resolve_star_profile_columns,
    ProfileColumnSpec, ProfileEvalExtras, ProfilesIndex,
};
use crate::io::report::StepReportContext;
use crate::state::model::StarModel;

/// Caller-supplied extra log headers and columns for one converged step.
#[derive(Debug, Default, Clone, Copy)]
pub struct StarStepLogExtras<'a> {
    /// Extra header scalars emitted on `history.data` header creation
    /// (`data_for_extra_history_header_items`).
    pub history_header_items: &'a [(String, f64)],
    /// Extra per-step scalars appended to `history.data` rows
    /// (`data_for_extra_history_columns`).
    pub history_columns: &'a [(String, f64)],
    /// Extra header scalars emitted on each `profileN.data` header
    /// (`data_for_extra_profile_header_items`).
    pub profile_header_items: &'a [(String, f64)],
    /// Extra per-zone arrays appended to `profileN.data` rows
    /// (`data_for_extra_profile_columns`).
    pub profile_columns: &'a [(String, Vec<f64>)],
}

/// Stage-level `LOGS/` coordinator writing `history.data`, `profileN.data`, and
/// `profiles.index` incrementally according to `do_one_check_model`
/// (`star/private/do_one_utils.f90:507-536, 1520-1540`) and
/// `terminate_normal_evolve_loop` (`star/job/run_star_support.f90:783-806`).
///
/// `history_interval_override` is a diagnostic of the trace instrument and has
/// no upstream counterpart: `Some(n)` adds a history row on every multiple of
/// `n` on top of upstream's latched rows. It is set only when a run is asked
/// not to respect intervals (`StarLogsOptions::from_target` with
/// `respect_intervals = false`); the strict harness and the `case-run`
/// harness mode always respect intervals, so on the strict path it is `None`
/// and the history cadence is upstream's.
pub struct StarLogsWriter {
    log_dir: PathBuf,
    output_root: PathBuf,
    history_writer: Option<IncrementalHistoryWriter>,
    hist_specs: Vec<HistoryColumnSpec>,
    history_header_path: Option<PathBuf>,
    is_explicit_history_file: bool,
    profile_specs: Vec<ProfileColumnSpec>,
    profiles_index: ProfilesIndex,
    history_interval_override: Option<usize>,
    write_profiles_override: Option<bool>,
    /// The photo's filename words (`star/private/photo_out.f90:96-99`) as
    /// the profile saves set them (`star/private/profile.f90:669, 706,
    /// 1163-1184`).
    photo_filenames: [String; 5],
}

/// Resolves the effective `history_interval` using `override_interval` when
/// supplied, otherwise falling back to `&controls::history_interval`.
#[must_use]
pub(crate) const fn effective_history_interval(
    o: &crate::OutputControls,
    override_interval: Option<usize>,
) -> usize {
    match override_interval {
        Some(v) => v,
        None => o.history_interval,
    }
}

impl StarLogsWriter {
    /// Returns the optional `history_interval` override attached to this writer.
    #[must_use]
    pub(crate) const fn history_interval_override(&self) -> Option<usize> {
        self.history_interval_override
    }

    /// Whether this stage starts fresh rather than continuing from an outer
    /// `restart_photo` restart (`.not. restart`,
    /// `star/job/run_star_support.f90:482`). A non-restart `load_saved_photo`
    /// keeps `aux.restart_photo` for log bookkeeping with
    /// `loaded_from_saved_photo = true`.
    #[must_use]
    const fn is_starting_model(model: &StarModel) -> bool {
        model.aux.restart_photo.is_none() || model.aux.loaded_from_saved_photo
    }

    /// Initializes a [`StarLogsWriter`] for `model` rooted at `output_root`
    /// (writing to `<output_root>/<log_directory>/`), resolving column list
    /// files from `case_dir`.
    pub fn for_stage(
        model: &StarModel,
        case_dir: &Path,
        output_root: &Path,
        history_interval_override: Option<usize>,
        write_profiles_override: Option<bool>,
    ) -> Result<Self, StarError> {
        Self::for_stage_with_logs_dir(
            model,
            case_dir,
            output_root,
            None,
            history_interval_override,
            write_profiles_override,
        )
    }

    /// Initializes a [`StarLogsWriter`] honoring an optional `do_one` 3rd-argument
    /// `stage_logs_dir` (`star/test_suite/test_suite_helpers:45-49`) when
    /// `model.controls.output.log_directory` has its default `"LOGS"` value.
    pub fn for_stage_with_logs_dir(
        model: &StarModel,
        case_dir: &Path,
        output_root: &Path,
        stage_logs_dir: Option<&str>,
        history_interval_override: Option<usize>,
        write_profiles_override: Option<bool>,
    ) -> Result<Self, StarError> {
        Self::build(
            model,
            case_dir,
            output_root,
            stage_logs_dir,
            history_interval_override,
            write_profiles_override,
            |_| Ok((Vec::new(), Vec::new())),
        )
    }

    /// Initializes a [`StarLogsWriter`] honoring `stage_logs_dir` and fetching
    /// `extra_profile_header_items` / `extra_profile_columns` only when
    /// `profile_starting_model` triggers an initial profile snapshot.
    pub fn for_stage_with_logs_dir_and_profile_extras<F>(
        model: &mut StarModel,
        case_dir: &Path,
        output_root: &Path,
        stage_logs_dir: Option<&str>,
        history_interval_override: Option<usize>,
        write_profiles_override: Option<bool>,
        fetch_starting_profile_extras: F,
    ) -> Result<Self, StarError>
    where
        F: FnOnce(
            &StarModel,
        ) -> Result<
            (Vec<(String, f64)>, Vec<(String, Vec<f64>)>),
            StarError,
        >,
    {
        // `profile_starting_model` runs `star_set_vars(id, 0d0, ierr)` on the
        // star before `save_profile` (`star/job/run_star_support.f90:482-486`);
        // `dt` is not used by `set_vars` (`star/private/hydro_vars.f90:62-88,
        // 205-268`).
        let write_profs = write_profiles_override
            .unwrap_or(model.controls.output.write_profiles_flag);
        // Not on an outer restart (`.not. restart`, `run_star_support.f90:482`).
        let starting = Self::is_starting_model(model);
        if model.job.profile_starting_model && write_profs && starting {
            crate::hydro::vars::set_vars(model)?;
        }
        Self::build(
            model,
            case_dir,
            output_root,
            stage_logs_dir,
            history_interval_override,
            write_profiles_override,
            fetch_starting_profile_extras,
        )
    }

    /// Builds the writer and saves the `profile_starting_model` profile from
    /// `model` as it is (no `set_vars`).
    fn build<F>(
        model: &StarModel,
        case_dir: &Path,
        output_root: &Path,
        stage_logs_dir: Option<&str>,
        history_interval_override: Option<usize>,
        write_profiles_override: Option<bool>,
        fetch_starting_profile_extras: F,
    ) -> Result<Self, StarError>
    where
        F: FnOnce(
            &StarModel,
        ) -> Result<
            (Vec<(String, f64)>, Vec<(String, Vec<f64>)>),
            StarError,
        >,
    {
        let o = &model.controls.output;
        let ctrl_log_dir = o.log_directory.trim();
        let eff_log_dir = match stage_logs_dir.map(str::trim) {
            Some(s) if !s.is_empty() && ctrl_log_dir == "LOGS" => s,
            _ => ctrl_log_dir,
        };
        let log_dir = output_root.join(eff_log_dir);
        let hist_specs = resolve_star_history_columns(model, Some(case_dir))?;
        let write_profs =
            write_profiles_override.unwrap_or(o.write_profiles_flag);
        let allow_term_prof = write_profiles_override != Some(false)
            && model.job.write_profile_when_terminate;
        let profile_specs = if write_profs || allow_term_prof {
            resolve_star_profile_columns(model, Some(case_dir))?
        } else {
            default_star_profile_specs()
        };
        let (history_writer, history_header_path) = if o.do_history_file {
            // `fname = trim(log_directory)//'/'//trim(star_history_name)`
            // (`star/private/history.f90:310`): an empty name opens the log
            // directory itself, which fails, so the first history write
            // returns an error (`:317-322`; `evolve.f90:2327-2333`).
            let hist_name = o.star_history_name.trim();
            let hdr_name = o.star_history_header_name.trim();
            let hdr_path =
                (!hdr_name.is_empty()).then(|| log_dir.join(hdr_name));
            let hw = IncrementalHistoryWriter::with_header_path(
                log_dir.join(hist_name),
                hdr_path.clone(),
                hist_specs.clone(),
            );
            // Upstream MESA (`star/private/history.f90:311-322`) only replaces
            // an existing `history.data` when writing a row with
            // `doing_first_model_of_run` or `need_to_set_history_names_etc`;
            // leaving an existing file untouched here preserves multi-stage
            // shared-`LOGS` continuation when `doing_first_model_of_run` is
            // cleared before the first history write.
            (Some(hw), hdr_path)
        } else {
            (None, None)
        };
        // `do_save_profiles` reads `profiles.index` from the log directory at
        // every save and never deletes it (`star/private/profile.f90:972-975`),
        // so a later run sharing the directory continues its numbering.
        let profiles_index = ProfilesIndex::default();

        let mut out = Self {
            log_dir,
            output_root: output_root.to_path_buf(),
            history_writer,
            hist_specs,
            history_header_path,
            is_explicit_history_file: false,
            profile_specs,
            profiles_index,
            history_interval_override,
            write_profiles_override,
            photo_filenames: Default::default(),
        };
        let starting = Self::is_starting_model(model);
        if model.job.profile_starting_model && starting {
            // `write(*, '(a, i12)') 'save profile for model number ',
            // s% model_number` (`star/job/run_star_support.f90:484`), before
            // `save_profile`, which writes nothing without
            // `write_profiles_flag`.
            println!(
                "save profile for model number {:>12}",
                model.model_number
            );
        }
        if model.job.profile_starting_model && write_profs && starting {
            // `save_profile` at the start of the run goes through
            // `do_save_profiles`, which zeroes `v`, `u` and `omega` when
            // their flags are off (`star/job/run_star_support.f90:482-487`,
            // `star/private/profile.f90:960-962`). This constructor only
            // reads the model, so the profile is written from a zeroed
            // copy and the model itself keeps its arrays until the next
            // profile save zeroes them (not verified against MESA for
            // history columns that read `v`, `u` or `omega` in between).
            let mut zeroed = model.clone();
            zero_unused_velocity_and_omega(&mut zeroed);
            let model = &zeroed;
            let (extra_hdr, extra_cols) = fetch_starting_profile_extras(model)?;
            let ctx = StepReportContext::compute_checked(model)?;
            out.profiles_index.save_profile_reading_index(
                model,
                &out.profile_specs,
                &ctx,
                &out.log_dir,
                3,
                &extra_hdr,
                &extra_cols,
                &ProfileEvalExtras::default(),
            )?;
            out.note_profile_saved(model);
        }
        Ok(out)
    }

    /// `save_profile(id, priority, ierr)` (`star/public/star_lib.f90:
    /// 1731-1745`) outside the step cadence: sets
    /// `save_profiles_model_priority` and runs `do_save_profiles`
    /// (`star/private/profile.f90:944-1021`), which zeroes `v`, `u` and
    /// `omega` when their flags are off and does nothing without
    /// `write_profiles_flag`. A stage run with profiles turned off writes
    /// none.
    ///
    /// # Errors
    /// As [`ProfilesIndex::do_save_profiles`] and the extra-column hooks.
    pub(crate) fn save_profile_now(
        &mut self,
        model: &mut StarModel,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, Vec<f64>)],
        priority: i32,
    ) -> Result<(), StarError> {
        if self.write_profiles_override == Some(false) {
            return Ok(());
        }
        model.aux.step_hist.save_profiles_model_priority = priority;
        let ctx = StepReportContext::compute_checked(model)?;
        let saved = self.profiles_index.do_save_profiles(
            model,
            &self.profile_specs,
            &ctx,
            &self.log_dir,
            extra_header_items,
            extra_cols,
            &ProfileEvalExtras::default(),
        )?;
        if saved.is_some() {
            self.note_profile_saved(model);
        }
        Ok(())
    }

    /// Updates the photo's filename words after `do_save_profiles` wrote the
    /// profile of `model` in slot `n`: `get_model_profile_filename` sets the
    /// profile, controls and model names for the profile's slot
    /// (`star/private/profile.f90:989, 1163-1184`), `do_profile_info` the
    /// most recent profile (`:669`) and, with
    /// `write_controls_info_with_profile`, the most recent controls file
    /// (`:700-707`).
    fn note_profile_number_saved(&mut self, model: &StarModel, n: usize) {
        let o = &model.controls.output;
        let dir = o.log_directory.as_str();
        let name = |prefix: &str, suffix: &str| {
            crate::io::photo_mesa_build::mesa_log_filename(
                dir, prefix, n, suffix,
            )
        };
        let controls_name = name(
            o.controls_data_prefix.as_str(),
            o.controls_data_suffix.as_str(),
        );
        let profile_name = name(
            o.profile_data_prefix.as_str(),
            o.profile_data_suffix.as_str(),
        );
        self.photo_filenames[0].clone_from(&controls_name);
        self.photo_filenames[1] =
            name(o.model_data_prefix.as_str(), o.model_data_suffix.as_str());
        self.photo_filenames[2] =
            format!("{profile_name}{}", o.profile_data_header_suffix.trim());
        if o.write_controls_info_with_profile {
            self.photo_filenames[3] = controls_name;
        }
    }

    fn note_profile_saved(&mut self, model: &StarModel) {
        let Some(n) = self
            .profiles_index
            .entries
            .iter()
            .find(|e| e.model_number == model.model_number)
            .map(|e| e.profile_number)
        else {
            return;
        };
        self.note_profile_number_saved(model, n);
    }

    /// Applies any profile slot written directly via
    /// [`crate::state::star_lib_io::save_profile`] (for example from
    /// `astero`'s `save_best_info`) into this writer's photo filename words
    /// (`star/private/profile.f90:669, 706, 989, 1163-1184`,
    /// `star/private/photo_out.f90:95-98`).
    pub(crate) fn sync_direct_saved_profile(&mut self, model: &mut StarModel) {
        if let Some(n) =
            model.aux.step_hist.last_direct_saved_profile_number.take()
        {
            self.note_profile_number_saved(model, n);
        }
    }

    /// Copies the photo words this writer owns into `ctx`: the filename
    /// words and the history part (`star/private/photo_out.f90:96-99,
    /// 141-157`).
    ///
    /// # Errors
    /// As [`IncrementalHistoryWriter::photo_history_info`].
    pub fn update_photo_context(
        &self,
        ctx: &mut crate::io::photo_mesa_build::MesaPhotoContext,
    ) -> Result<(), StarError> {
        ctx.filenames.clone_from(&self.photo_filenames);
        if let Some(hw) = &self.history_writer {
            if let Some(h) = hw.photo_history_info()? {
                ctx.history = Some(h);
            }
        }
        Ok(())
    }

    /// Takes over the photo words of a restart photo this writer owns: the
    /// filename words and the history part (`star/private/photo_in.f90:
    /// 162-166, 242-277`).
    pub fn restore_photo_context(
        &mut self,
        ctx: &crate::io::photo_mesa_build::MesaPhotoContext,
    ) {
        self.photo_filenames.clone_from(&ctx.filenames);
        if let (Some(hw), Some(h)) =
            (self.history_writer.as_mut(), ctx.history.as_ref())
        {
            hw.restore_photo_history_info(h);
        }
    }

    /// Creates a [`StarLogsWriter`] writing `history.data` directly to
    /// `explicit_history_path` (without profiles unless requested).
    pub fn for_explicit_history_file(
        model: &StarModel,
        case_dir: &Path,
        explicit_history_path: PathBuf,
        history_interval_override: Option<usize>,
    ) -> Result<Self, StarError> {
        let o = &model.controls.output;
        let hist_specs = resolve_star_history_columns(model, Some(case_dir))?;
        let log_dir = explicit_history_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let hdr_name = o.star_history_header_name.trim();
        let hdr_path = (!hdr_name.is_empty()).then(|| log_dir.join(hdr_name));
        let hw = IncrementalHistoryWriter::with_header_path(
            explicit_history_path,
            hdr_path.clone(),
            hist_specs.clone(),
        );
        Ok(Self {
            output_root: log_dir.clone(),
            log_dir,
            history_writer: Some(hw),
            hist_specs,
            history_header_path: hdr_path,
            is_explicit_history_file: true,
            profile_specs: default_star_profile_specs(),
            profiles_index: ProfilesIndex::default(),
            history_interval_override,
            write_profiles_override: Some(false),
            photo_filenames: Default::default(),
        })
    }

    /// Path to `LOGS/` directory.
    #[must_use]
    pub fn log_dir(&self) -> &Path {
        &self.log_dir
    }

    /// Path to `history.data` when history writing is enabled.
    #[must_use]
    pub fn history_path(&self) -> Option<&Path> {
        self.history_writer
            .as_ref()
            .map(IncrementalHistoryWriter::path)
    }

    /// Returns whether this writer is pinned to a single explicit history file
    /// rather than a stage `LOGS/` directory.
    #[must_use]
    pub const fn is_explicit_history_file(&self) -> bool {
        self.is_explicit_history_file
    }

    #[must_use]
    pub(crate) const fn has_history_interval_override(&self) -> bool {
        self.history_interval_override.is_some()
    }

    #[must_use]
    pub(crate) const fn has_history_writer(&self) -> bool {
        self.history_writer.is_some()
    }

    /// Captures the current model's history row into
    /// `model.aux.step_hist.pgstar_hist_vals` when `pgstar_flag` is enabled
    /// (`update_pgstar_data`, `star/private/pgstar_full.f90:1572-1614`, `#1796`).
    /// Reuses the row already evaluated by `history_writer` on this step if
    /// present; otherwise evaluates the columns in memory without writing disk
    /// logs (`do_get_data_for_history_columns`).
    pub(crate) fn update_pgstar_history_row(
        &self,
        model: &mut StarModel,
        extras: &dyn crate::inlist::runner::StarExtras,
    ) -> Result<(), StarError> {
        if let Some(hw) = &self.history_writer {
            if !model.controls.output.need_to_set_history_names_etc {
                if let Some(vals) = hw.last_row_for_model(model.model_number) {
                    model.aux.step_hist.pgstar_hist_vals = vals.to_vec();
                    model.aux.step_hist.history_data_model_number =
                        model.model_number as i64;
                    model.update_pgstar_extra_profile_cols(extras);
                    return Ok(());
                }
            }
        }
        let extra_cols = extras.extra_history_columns(model)?;
        if self.hist_specs.is_empty() && extra_cols.is_empty() {
            model.update_pgstar_extra_profile_cols(extras);
            return Ok(());
        }
        let ctx = StepReportContext::compute_checked(model)?;
        let vals = crate::io::history::writer::evaluate_history_row_for_pgstar(
            model,
            &self.hist_specs,
            &ctx,
            &extra_cols,
        )?;
        model.aux.step_hist.pgstar_hist_vals = vals;
        model.aux.step_hist.history_data_model_number =
            model.model_number as i64;
        model.update_pgstar_extra_profile_cols(extras);
        Ok(())
    }

    /// Number of history rows written by this stage's writer (`0` when no
    /// rows were emitted, such as an `extras_start_step` early stop).
    #[must_use]
    pub fn history_rows_written(&self) -> usize {
        self.history_writer
            .as_ref()
            .map_or(0, IncrementalHistoryWriter::rows_written)
    }

    fn history_rotation_target(
        &self,
        o: &crate::OutputControls,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        if self.is_explicit_history_file {
            return None;
        }
        let hw = self.history_writer.as_ref()?;
        // No default for an empty name (`star/private/history.f90:310`).
        let hist_name = o.star_history_name.trim();
        let target_path = self.log_dir.join(hist_name);
        let hdr_name = o.star_history_header_name.trim();
        let target_hdr =
            (!hdr_name.is_empty()).then(|| self.log_dir.join(hdr_name));
        if hw.path() != target_path || self.history_header_path != target_hdr {
            Some((target_path, target_hdr))
        } else {
            None
        }
    }

    fn rotate_history_writer_inner(
        &mut self,
        o: &crate::OutputControls,
    ) -> bool {
        let Some((target_path, target_hdr)) = self.history_rotation_target(o)
        else {
            return false;
        };
        self.history_header_path.clone_from(&target_hdr);
        let hw = IncrementalHistoryWriter::with_header_path(
            target_path,
            target_hdr,
            self.hist_specs.clone(),
        );
        self.history_writer = Some(hw);
        true
    }

    /// Rotates the active incremental history file when `star_history_name` or
    /// `star_history_header_name` targets a different file
    /// (`star/private/history.f90:310-322`); `need_to_set_history_names_etc` is
    /// cleared only after the history write (`star/private/history.f90:499`).
    pub fn sync_history_target(&mut self, model: &StarModel) {
        let _ = self.rotate_history_writer_inner(&model.controls.output);
    }

    fn due_flags(
        &self,
        model: &StarModel,
        is_terminating: bool,
    ) -> (bool, bool) {
        self.due_flags_inner(model, is_terminating, None)
    }

    /// Profile and history writes of `finish_step`
    /// (`star/private/evolve.f90:2318-2335`), which read the flags
    /// `do_one_check_model` latched (`star/private/do_one_utils.f90:1520-1539`
    /// through `set_save_profiles_info` and `get_history_info`, `:50-55,
    /// 534`) and the first-model `need_to_update_history_now =
    /// doing_first_model_of_run` (`star/private/evolve.f90:1942`). A normal
    /// termination saves a priority-3 profile and sets
    /// `need_to_update_history_now` before `finish_step`
    /// (`star/job/run_star_support.f90:782-785`).
    ///
    /// A writer built with a `history_interval_override` (the trace
    /// instrument's every-step history, never set by the strict harness)
    /// also writes on multiples of that interval; it has no upstream
    /// counterpart.
    fn due_flags_inner(
        &self,
        model: &StarModel,
        is_terminating: bool,
        hist_due_override: Option<bool>,
    ) -> (bool, bool) {
        let o = &model.controls.output;
        let sh = &model.aux.step_hist;
        let write_profs = self
            .write_profiles_override
            .unwrap_or(o.write_profiles_flag);
        let prof_due =
            write_profs && (is_terminating || sh.need_to_save_profiles_now);
        let trace_due = self
            .history_interval_override
            .is_some_and(|n| n > 0 && model.model_number.is_multiple_of(n));
        let hist_due = self.history_writer.is_some()
            && hist_due_override.unwrap_or(
                is_terminating || sh.need_to_update_history_now || trace_due,
            );
        (prof_due, hist_due)
    }

    /// Returns whether `record_step*` will write a `history.data` row on this step.
    #[must_use]
    ///
    /// `_is_first_step` is not read: the first model's history row comes
    /// from `need_to_update_history_now = doing_first_model_of_run`
    /// (`star/private/evolve.f90:1942`).
    pub fn is_history_due(
        &self,
        model: &StarModel,
        _is_first_step: bool,
        is_terminating: bool,
    ) -> bool {
        self.due_flags(model, is_terminating).1
    }

    /// Returns whether `record_step*` will emit a `profileN.data` or termination
    /// profile on this step.
    #[must_use]
    pub fn is_profile_due(
        &self,
        model: &StarModel,
        _is_first_step: bool,
        is_terminating: bool,
    ) -> bool {
        let (prof_due, _) = self.due_flags(model, is_terminating);
        let term_prof_due = is_terminating
            && self.write_profiles_override != Some(false)
            && model.job.write_profile_when_terminate;
        prof_due || term_prof_due
    }

    /// Returns whether the next write for `model` and `is_first_step` will
    /// emit a fresh 6-line header rather than appending to an existing file
    /// (`star/private/history.f90:311-322`).
    #[must_use]
    pub fn needs_history_header_for(
        &self,
        model: &StarModel,
        is_first_step: bool,
    ) -> bool {
        self.history_writer
            .as_ref()
            .is_some_and(|hw| hw.will_write_header(model, is_first_step))
    }

    /// Records a converged step (`is_first_step` corresponds to
    /// `doing_first_model_of_run`, `is_terminating` corresponds to stage termination)
    /// and clears `need_to_set_history_names_etc` after any history write
    /// (`star/private/history.f90:499`).
    pub fn record_step(
        &mut self,
        model: &mut StarModel,
        is_first_step: bool,
        is_terminating: bool,
    ) -> Result<(), StarError> {
        self.record_step_with_extra(model, is_first_step, is_terminating, &[])
    }

    /// Records a converged step with optional appended history columns
    /// (`append_to_star_history` in `star/private/history.f90:475-477`) and
    /// clears `need_to_set_history_names_etc` after any history write (`:499`).
    pub fn record_step_with_extra(
        &mut self,
        model: &mut StarModel,
        is_first_step: bool,
        is_terminating: bool,
        extra_history_cols: &[(String, f64)],
    ) -> Result<(), StarError> {
        self.record_step_with_extras(
            model,
            is_first_step,
            is_terminating,
            StarStepLogExtras {
                history_columns: extra_history_cols,
                ..StarStepLogExtras::default()
            },
        )
    }

    /// Records a converged step with caller-supplied history and profile extra
    /// headers and columns (`history.f90:353-398, 475-477, 499` and
    /// `profile.f90:590-592, 653-656`).
    pub fn record_step_with_extras(
        &mut self,
        model: &mut StarModel,
        is_first_step: bool,
        is_terminating: bool,
        extras: StarStepLogExtras<'_>,
    ) -> Result<(), StarError> {
        self.record_step_with_extras_inner(
            model,
            is_first_step,
            is_terminating,
            None,
            extras,
        )
    }

    pub(crate) fn record_step_with_extras_inner(
        &mut self,
        model: &mut StarModel,
        is_first_step: bool,
        is_terminating: bool,
        hist_due_override: Option<bool>,
        extras: StarStepLogExtras<'_>,
    ) -> Result<(), StarError> {
        let (prof_due, hist_due) =
            self.due_flags_inner(model, is_terminating, hist_due_override);
        let term_prof_due = is_terminating
            && self.write_profiles_override != Some(false)
            && model.job.write_profile_when_terminate;

        if !prof_due && !hist_due && !term_prof_due {
            return Ok(());
        }

        if prof_due {
            // `do_save_profiles` (`star/private/profile.f90:960-962`).
            zero_unused_velocity_and_omega(model);
        }
        let ctx = StepReportContext::compute_checked(model)?;

        // Upstream `finish_step` (`evolve.f90:2318-2336`) saves profiles first,
        // then appends `history.data`.
        if prof_due {
            // `save_profile(id, 3, ierr)` on a normal termination
            // (`star/job/run_star_support.f90:782`), otherwise the priority
            // `set_save_profiles_info` latched (`do_one_utils.f90:50-55`).
            let priority = if is_terminating {
                3
            } else {
                model.aux.step_hist.save_profiles_model_priority
            };
            self.profiles_index.save_profile_reading_index(
                model,
                &self.profile_specs,
                &ctx,
                &self.log_dir,
                priority,
                extras.profile_header_items,
                extras.profile_columns,
                &ProfileEvalExtras::default(),
            )?;
            self.note_profile_saved(model);
            // `star/private/evolve.f90:2320`,
            // `star/job/run_star_support.f90:784`.
            model.aux.step_hist.need_to_save_profiles_now = false;
            // `do_save_profiles` resets the priority to `delta_priority`
            // after writing (`star/private/profile.f90:997`).
            model.aux.step_hist.save_profiles_model_priority = DELTA_PRIORITY;
        }

        if hist_due {
            let _ = self.rotate_history_writer_inner(&model.controls.output);
            if let Some(ref mut hw) = self.history_writer {
                hw.write_step_with_ctx_and_extras_for_step(
                    model,
                    &ctx,
                    extras.history_header_items,
                    extras.history_columns,
                    is_first_step,
                )?;
            }
            // `star/private/evolve.f90:2335`.
            model.aux.step_hist.need_to_update_history_now = false;
        }

        if term_prof_due {
            let fname = model.job.filename_for_profile_when_terminate.trim();
            if fname.is_empty() {
                return Err(StarError::InvalidInput(String::from(
                    "filename_for_profile_when_terminate must be non-empty when write_profile_when_terminate is true",
                )));
            }
            validate_extra_profile_inputs(
                model.nz,
                extras.profile_header_items,
                extras.profile_columns,
            )?;
            let out_path = self.output_root.join(fname);
            if let Some(parent) =
                out_path.parent().filter(|p| !p.as_os_str().is_empty())
            {
                fs::create_dir_all(parent).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to create {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            let (hdr_t, body_t) = format_star_profile_parts_with_extras_impl(
                model,
                &self.profile_specs,
                &ctx,
                extras.profile_header_items,
                extras.profile_columns,
            )?;
            let mut full = String::with_capacity(hdr_t.len() + body_t.len());
            full.push_str(&hdr_t);
            full.push_str(&body_t);
            fs::write(&out_path, full).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write {}: {e}",
                    out_path.display()
                ))
            })?;
            // `star_write_profile_info` -> `do_profile_info`
            // (`star/job/run_star_support.f90:797`,
            // `star/private/profile.f90:671-716`): the save lines, then the
            // files written with the profile, named as for the last numbered
            // profile (`:339-355, 675-708`).
            crate::io::terminal::write_profile_save_lines(
                model,
                &crate::io::profile::writer::profile_fname1(
                    &model.controls.output,
                    &model.job.filename_for_profile_when_terminate,
                ),
            );
            write_profile_sidecars(
                model,
                &out_path,
                self.profiles_index.sidecar_filenames.as_ref(),
            )?;
            // `do_profile_info` records the file it wrote
            // (`star/private/profile.f90:483-488, 669`).
            self.photo_filenames[2] = format!(
                "{fname}{}",
                model.controls.output.profile_data_header_suffix.trim()
            );
        }
        Ok(())
    }
}
