// SPDX-License-Identifier: GPL-3.0-or-later
//! The terminal header and step summary of MESA `26.4.1`, written to
//! `extra_terminal_output_file` (`star/private/do_one_utils.f90:58-65,
//! 116-501`, `star/private/star_utils.f90:3525-3546`).
//!
//! `SPYRES` does not print MESA's terminal log; it writes only the copy that
//! upstream appends to `extra_terminal_output_file`. The file is resolved in
//! the run directory of [`TerminalOutputTarget`], which the run driver sets
//! when it writes `LOGS`; without a target no copy is written.

use std::fs::OpenOptions;
use std::io::Write;

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::{category_name, NuclideCatalog};
use spyres_utils::fortran_format::{FortranFormat, FortranValue};

use crate::evolve::timestep::tlim;
use crate::inlist::runner::StarExtras;
use crate::io::history::eval::evaluate_star_history_cells_with_ctx;
use crate::io::history::{parse_star_history_columns, MesaCellValue};
use crate::io::report::{
    center_avg_x_by_name, resolve_iso_slot, surface_avg_x_by_name,
    StepReportContext,
};
use crate::state::aux_hooks::{ResultReason, TerminalOutputTarget};
use crate::state::star_private_def::DT_WHY_STR;
use crate::{StarError, StarModel};
use spyres_const::{DAYYER, SECYER};
use spyres_math::safe_log10;

/// The 75 + 75 underscores that open and close the header
/// (`star/private/do_one_utils.f90:144-146, 219-221`).
const RULE: &str =
    "_______________________________________________________________________\
___________________________________________________________________________";

/// The history columns whose values the summary shows, each the same
/// expression as upstream's `s%` field (`star/private/history.f90:1414-2990`,
/// `star/private/report.f90:171-175, 259-273`).
const SUMMARY_COLUMNS: [&str; 28] = [
    "log_max_T",
    "Teff",
    "log_LH",
    "lg_Lnuc_tot",
    "star_mass",
    "H_rich",
    "N_cntr",
    "eta_cntr",
    "time_step",
    "log_center_T",
    "log_R",
    "log_LHe",
    "lg_Lneu",
    "lg_Mdot",
    "He_core",
    "He_cntr",
    "O_cntr",
    "gam_cntr",
    "star_age",
    "log_center_Rho",
    "log_L",
    "log_LZ",
    "lg_Lphoto",
    "lg_Dsurf",
    "CO_core",
    "C_cntr",
    "Ne_cntr",
    "Si_cntr",
];

/// The columns `get1_hist_value` searches when a name is not a history
/// column of the star (`star/private/history.f90:3266-3335`).
pub struct HistoryValueSources<'a> {
    /// `s% data_for_extra_history_columns` from `run_star_extras`
    /// (`:3293-3313`).
    pub extras: &'a dyn StarExtras,
    /// `s% data_for_binary_history_columns` for a star in a binary
    /// (`:3315-3333`); `None` when `how_many_binary_history_columns` is 0.
    pub binary: Option<BinaryHistoryValues>,
}

impl<'a> HistoryValueSources<'a> {
    /// The sources of a star that is not in a binary.
    #[must_use]
    pub fn single(extras: &'a dyn StarExtras) -> Self {
        Self {
            extras,
            binary: None,
        }
    }
}

/// The binary history columns of the star's binary, named as
/// `data_for_binary_history_columns` names them
/// (`binary/private/binary_history.f90:56-90`).
pub struct BinaryHistoryValues {
    /// `(binary_history_column_name(c), value)`, integers as reals.
    pub columns: Vec<(String, f64)>,
    /// `s% include_binary_history_in_log_file` (`= b% append_to_star_history`,
    /// `binary/private/run_binary_support.f90:252`): whether the columns are
    /// in the star's history and so in `history_names_dict`
    /// (`star/private/history.f90:111-117, 591-592`).
    pub in_star_history: bool,
}

/// Whether a trace name of the star is not one of its history columns, so
/// that `show_trace_history_values` reaches `get1_hist_value`
/// (`star/private/do_one_utils.f90:470-476`). A binary driver evaluates the
/// binary history columns only then.
#[must_use]
pub fn trace_history_needs_get1(model: &StarModel) -> bool {
    let o = &model.controls.output;
    let num = usize::try_from(o.num_trace_history_values.max(0)).unwrap_or(0);
    o.trace_history_value_name.iter().take(num).any(|raw| {
        parse_star_history_columns(raw.trim_end(), None, model).is_err()
    })
}

/// `get1_hist_value` (`star/private/history.f90:3266-3337`) as
/// `show_trace_history_values` calls it: the value of history item `name`
/// from the columns that are not the star's own. Returns `None` for
/// upstream's `.false.`.
///
/// The dictionary is `history_names_dict`
/// ([`crate::io::history::names::HistoryNames::lookup`]) and the search runs
/// through the extras, then the binary columns, as in
/// [`crate::io::history::names::get1_hist_value`]. Two things differ from
/// that function:
///
/// - `show_trace_history_values` calls `do_get_data_for_history_columns`
///   first (`do_one_utils.f90:469`), which defines `history_names_dict` in
///   that same call while `need_to_set_history_names_etc` is set
///   (`history.f90:584-595`). SPYRES defines the dictionary with the next
///   history row ([`crate::io::history::names::HistoryNames::define_on_next_row`]),
///   so while that is pending the dictionary upstream would hold is taken
///   from the columns being defined: a name that is not one of the star's
///   own columns is in it when it is a `run_star_extras` column or, when
///   the binary history is part of the star's history, a binary column.
/// - Upstream reads the value from `pgstar`'s copy of the history row once
///   `pgstar` has stored one (`:3283-3291`); `pgstar` stores a row at the
///   end of each step it runs (`star/job/run_star_support.f90:746-750`,
///   `star/private/pgstar_full.f90:1570-1593`).
///
/// # Errors
/// [`StarError::InvalidInput`] when the value would come from `pgstar`'s
/// history row (`pgstar_flag` after the first model of the run): `pgstar`
/// is not ported (`#173`).
pub fn get1_hist_value(
    model: &StarModel,
    name: &str,
    sources: &HistoryValueSources<'_>,
) -> Result<Option<f64>, StarError> {
    // Fortran `==` on character values ignores trailing blanks.
    let name = name.trim_end();
    let extras = sources.extras.extra_history_columns(model);
    let binary: &[(String, f64)] =
        sources.binary.as_ref().map_or(&[], |b| b.columns.as_slice());
    let has = |cols: &[(String, f64)]| cols.iter().any(|(n, _)| n.trim_end() == name);
    // `integer_dict_lookup(s% history_names_dict, name, i, ierr)` (`:3281-3282`).
    let in_dict = if model.history_names.define_on_next_row {
        has(&extras)
            || sources
                .binary
                .as_ref()
                .is_some_and(|b| b.in_star_history && has(&b.columns))
    } else {
        model.history_names.lookup(name).is_some_and(|i| i != 0)
    };
    if !in_dict {
        return Ok(None);
    }
    if model.job.pgstar_flag && !model.doing_first_model_of_run {
        return Err(StarError::InvalidInput(format!(
            "get1_hist_value('{name}') with pgstar_flag reads pgstar's stored \
             history row (star/private/history.f90:3283-3291); pgstar is not \
             ported (#173)"
        )));
    }
    // `:3293-3313`, then `:3315-3335`.
    Ok(extras
        .iter()
        .chain(binary)
        .find(|(n, _)| n.trim_end() == name)
        .map(|&(_, v)| v))
}

/// The terminal part of `get_history_info` once the model is `logged`
/// (`star/private/do_one_utils.f90:526-533`): the header every
/// `write_header_frequency*terminal_interval` models after the first model
/// of the run, then the summary when `write_terminal`.
/// `doing_first_model_of_run` is its value at the check, before
/// `finish_step` clears it.
///
/// # Errors
/// As [`output_terminal_summary`].
pub fn get_history_info_terminal(
    model: &mut StarModel,
    write_terminal: bool,
    doing_first_model_of_run: bool,
    sources: &HistoryValueSources<'_>,
) -> Result<(), StarError> {
    let o = &model.controls.output;
    let header_every = o.write_header_frequency * o.terminal_interval as i64;
    if header_every > 0
        && (model.model_number as i64) % header_every == 0
        && !doing_first_model_of_run
    {
        write_terminal_header(model);
    }
    if write_terminal {
        do_terminal_summary(model, sources)?;
    }
    Ok(())
}

/// `write_terminal_header` (`star/private/do_one_utils.f90:58-65`).
pub fn write_terminal_header(model: &mut StarModel) {
    let sh = &model.aux.step_hist;
    if model.model_number as i64 <= sh.recent_log_header
        || sh.just_wrote_terminal_header
    {
        return;
    }
    model.aux.step_hist.recent_log_header = model.model_number as i64;
    // `do_show_terminal_header` (`:116-132`).
    if let Some(target) = extra_terminal_target(model) {
        let text = output_terminal_header(model);
        append_to_extra_terminal_output_file(model, &target, &text);
    }
    model.aux.step_hist.just_wrote_terminal_header = true;
}

/// `do_terminal_summary` (`star/private/do_one_utils.f90:230-246`).
///
/// # Errors
/// As [`output_terminal_summary`].
pub fn do_terminal_summary(
    model: &mut StarModel,
    sources: &HistoryValueSources<'_>,
) -> Result<(), StarError> {
    if let Some(target) = extra_terminal_target(model) {
        let text = output_terminal_summary(model, target.star_id, sources)?;
        append_to_extra_terminal_output_file(model, &target, &text);
    }
    // The terminal copy's `show_trace_history_values` gathers the history
    // data when there are trace values (`:467-469`), which records this
    // model in `model_number_of_history_values` (`history.f90:493`).
    if model.controls.output.num_trace_history_values > 0 {
        model.aux.step_hist.history_data_model_number =
            model.model_number as i64;
    }
    // `s% just_wrote_terminal_header = .false.` (`:450`) runs for the
    // terminal copy whether or not the file is written.
    model.aux.step_hist.just_wrote_terminal_header = false;
    Ok(())
}

/// `write(*,'(a)') 'terminated evolution: ' // trim(result_reason_str(s%
/// result_reason))` when `result_reason /= result_reason_normal`
/// (`star/job/run_star_support.f90:865-868`), with the strings of
/// `result_reason_init` (`star_data/public/star_data_def.f90:134-152`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `result_reason` still holds the
/// `0` of a new star (`star/private/init.f90:755`): `result_reason_str(0)`
/// lies outside the array (`star_data/public/star_data_def.inc:333`), so
/// upstream reads past its start (#1705).
pub fn write_terminated_evolution(model: &StarModel) -> Result<(), StarError> {
    if model.aux.step_hist.result_reason == ResultReason::Normal {
        return Ok(());
    }
    let text = result_reason_text(model)?;
    println!("terminated evolution: {text}");
    Ok(())
}

/// The `report_retries` line of the step loop
/// (`star/job/run_star_support.f90:219-222`):
/// `write(*,'(i6,3x,a,/)') model_number, 'retry reason ' //
/// trim(result_reason_str(s% result_reason))`. The model number is the one
/// the failed try ran as, `model_number_old + 1`
/// (`star/private/evolve.f90:2017`).
///
/// # Errors
/// As [`write_terminated_evolution`] for a `result_reason` of `0`.
pub fn write_retry_reason(model: &StarModel) -> Result<(), StarError> {
    if !model.job.report_retries {
        return Ok(());
    }
    let text = result_reason_text(model)?;
    let n = (model.model_number_old + 1).to_string();
    let n = if n.len() > 6 { "*".repeat(6) } else { format!("{n:>6}") };
    println!("{n}   retry reason {text}\n");
    Ok(())
}

/// `trim(result_reason_str(s% result_reason))`
/// (`star_data/public/star_data_def.f90:134-152`).
///
/// # Errors
/// [`StarError::InvalidInput`] for the `0` of a new star (#1705).
fn result_reason_text(model: &StarModel) -> Result<&'static str, StarError> {
    Ok(match model.aux.step_hist.result_reason {
        ResultReason::Normal => "normal",
        ResultReason::Unset => {
            return Err(StarError::InvalidInput(String::from(
                "after_evolve_loop: result_reason is still 0, and \
                 result_reason_str(0) is outside the array \
                 (star/job/run_star_support.f90:865-868, \
                 star_data/public/star_data_def.inc:333; #1705)",
            )))
        }
        ResultReason::DtIsZero => "dt_is_zero",
        ResultReason::NonzeroIerr => "nonzero_ierr",
        ResultReason::HydroFailedToConverge => "hydro_failed",
        ResultReason::AdjustMeshFailed => "adjust_mesh_failed",
        ResultReason::TimestepLimits => "cannot find acceptable model",
        ResultReason::AbsRelRunEErr => "abs_rel_run_E_err",
        ResultReason::ForcedStop => "forced_stop",
    })
}

/// The end of `after_evolve_loop` after a normal result
/// (`star/job/run_star_support.f90:883-897`): `show_terminal_header` and
/// `write_terminal_summary` (`star/public/star_lib.f90:1685-1708`), which
/// write the header without the `recent_log_header` check of
/// [`write_terminal_header`].
///
/// # Errors
/// As [`output_terminal_summary`].
pub fn after_evolve_terminal_output(
    model: &mut StarModel,
    sources: &HistoryValueSources<'_>,
) -> Result<(), StarError> {
    if model.aux.step_hist.result_reason != ResultReason::Normal {
        return Ok(());
    }
    if let Some(target) = extra_terminal_target(model) {
        let text = output_terminal_header(model);
        append_to_extra_terminal_output_file(model, &target, &text);
    }
    do_terminal_summary(model, sources)
}

/// `write_to_extra_terminal_output_file(s, str, .false.)`
/// (`star/private/star_utils.f90:3525-3546`): appends `trim(str)` as one
/// non-advancing write, which gfortran ends with a newline when it closes the
/// file.
pub(crate) fn write_to_extra_terminal_output_file(
    model: &StarModel,
    text: &str,
) {
    if let Some(target) = extra_terminal_target(model) {
        let mut line = String::from(text.trim_end_matches(' '));
        line.push('\n');
        append_to_extra_terminal_output_file(model, &target, &line);
    }
}

/// The save lines `do_profile_info` writes after a profile
/// (`star/private/profile.f90:671-673, 711-716`): `'save ' // trim(fname1)`
/// and `' for model ' // model_number`, each as its own write.
pub(crate) fn write_profile_save_lines(model: &StarModel, fname1: &str) {
    write_to_extra_terminal_output_file(
        model,
        &format!("save {}", fname1.trim_end_matches(' ')),
    );
    // `(a,iN.N)` with `N = 1 + log10(max(1, model_number))` digits
    // (`:711-714`) writes the number without padding.
    write_to_extra_terminal_output_file(
        model,
        &format!(" for model {}", model.model_number),
    );
}

/// The target when `len_trim(extra_terminal_output_file) > 0` and the run
/// driver set a directory.
fn extra_terminal_target(model: &StarModel) -> Option<TerminalOutputTarget> {
    let name = model.controls.output.extra_terminal_output_file.trim_end();
    if name.is_empty() {
        return None;
    }
    model.aux.step_hist.terminal_output.clone()
}

/// `open(newunit=io, file=trim(s% extra_terminal_output_file),
/// action='write', position='append', iostat=ierr)`; a failed open is
/// reported on the terminal and the run goes on
/// (`star/private/do_one_utils.f90:120-130`).
fn append_to_extra_terminal_output_file(
    model: &StarModel,
    target: &TerminalOutputTarget,
    text: &str,
) {
    let name = model.controls.output.extra_terminal_output_file.trim_end();
    let path = target.root.join(name);
    let written = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(text.as_bytes()));
    if written.is_err() {
        println!(" failed to open extra_terminal_output_file {name}");
    }
}

/// `output_terminal_header` (`star/private/do_one_utils.f90:135-227`).
///
/// An unrecognized `terminal_show_timestep_units` or
/// `terminal_show_age_units` ends the header where upstream returns
/// (`:173-176, 206-209`).
#[must_use]
pub fn output_terminal_header(model: &StarModel) -> String {
    let o = &model.controls.output;
    let mut out = String::new();
    out.push_str(RULE);
    out.push_str("\n\n");
    out.push_str(
        "       step    lg_Tmax     Teff     lg_LH      lg_Lnuc_tot Mass       \
         H_rich     H_cntr     N_cntr     Y_surf   eta_cntr   zones  retry\n",
    );
    let dt_units = o.terminal_show_timestep_units.trim_end();
    let dt_label = match dt_units {
        "seconds" | "secs" => {
            if o.terminal_show_log_dt {
                "  lg_dt_sec"
            } else {
                "     dt_sec"
            }
        }
        "days" => {
            if o.terminal_show_log_dt {
                " lg_dt_days"
            } else {
                "    dt_days"
            }
        }
        "years" | "yrs" => {
            if o.terminal_show_log_dt {
                "  lg_dt_yrs"
            } else {
                "     dt_yrs"
            }
        }
        _ => {
            println!(
                " unrecognized option for terminal_show_timestep_units {dt_units}"
            );
            return out;
        }
    };
    out.push_str(dt_label);
    if model.controls.initial_z >= 1.0e-5 {
        out.push_str(
            "    lg_Tcntr    lg_R     lg_L3a     lg_Lneu     lg_Mdot    \
             He_core    He_cntr    O_cntr     Z_surf   gam_cntr   iters  \n",
        );
    } else {
        out.push_str(
            "    lg_Tcntr    lg_R     lg_L3a     lg_Lneu     lg_Mdot    \
             He_core    He_cntr    O_cntr     lg_Z_surf gam_cntr  iters  \n",
        );
    }
    let age_units = o.terminal_show_age_units.trim_end();
    let age_label = match age_units {
        "seconds" | "secs" => {
            if o.terminal_show_log_age {
                "lg_age_secs"
            } else {
                "   age_secs"
            }
        }
        "days" => {
            if o.terminal_show_log_age {
                "lg_age_days"
            } else {
                "   age_days"
            }
        }
        "years" | "yrs" => {
            if o.terminal_show_log_age {
                " lg_age_yrs"
            } else {
                "    age_yrs"
            }
        }
        _ => {
            println!(
                " unrecognized option for terminal_show_age_units {age_units}"
            );
            return out;
        }
    };
    out.push_str(age_label);
    if has_si28(model) {
        out.push_str(
            "    lg_Dcntr    lg_L     lg_LZ      lg_Lphoto   lg_Dsurf   \
             CO_core    C_cntr     Ne_cntr    Si_cntr  v_div_cs       dt_limit\n",
        );
    } else {
        out.push_str(
            "    lg_Dcntr    lg_L     lg_LZ      lg_Lphoto   lg_Dsurf   \
             CO_core    C_cntr     Ne_cntr    Z_cntr   v_div_cs       dt_limit\n",
        );
    }
    out.push_str(RULE);
    out.push_str("\n\n");
    out
}

/// `s% net_iso(isi28) /= 0`.
fn has_si28(model: &StarModel) -> bool {
    resolve_iso_slot(model, "si28").is_ok_and(|(_, slot)| slot.is_some())
}

/// `output_terminal_summary` (`star/private/do_one_utils.f90:249-503`):
/// the three summary lines, the trace history values and a blank line.
/// `star_id` is printed as `i3` when the run has more than one star
/// (`:300-304`).
///
/// # Errors
/// [`StarError::InvalidInput`] when a summary value cannot be evaluated, a
/// trace history value is bad (`mesa_error`, `:483, 496`), as
/// [`get1_hist_value`], or `num_trace_history_values` exceeds the 50 names
/// (`star_data/private/star_controls.inc:168`).
#[allow(clippy::too_many_lines)]
pub fn output_terminal_summary(
    model: &StarModel,
    star_id: Option<usize>,
    sources: &HistoryValueSources<'_>,
) -> Result<String, StarError> {
    let o = &model.controls.output;
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "output_terminal_summary: model has no zones",
        )));
    }
    let ctx = StepReportContext::compute_checked(model)?;
    let list = SUMMARY_COLUMNS.join("\n");
    let specs = parse_star_history_columns(&list, None, model)?;
    let mut vals = Vec::with_capacity(specs.len());
    for cell in evaluate_star_history_cells_with_ctx(model, &specs, &ctx)? {
        vals.push(cell?.1);
    }
    let f = |name: &str| -> f64 {
        let i = SUMMARY_COLUMNS.iter().position(|n| *n == name).unwrap_or(0);
        vals[i].as_f64()
    };

    let mut age = f("star_age");
    match o.terminal_show_age_units.trim_end() {
        "seconds" | "secs" => age *= SECYER,
        "days" => age *= DAYYER,
        _ => {}
    }
    let mut time_step = f("time_step");
    match o.terminal_show_timestep_units.trim_end() {
        "seconds" | "secs" => time_step *= SECYER,
        "days" => time_step *= DAYYER,
        _ => {}
    }
    if o.terminal_show_log_age {
        age = safe_log10(age);
    }
    if o.terminal_show_log_dt {
        time_step = safe_log10(time_step);
    }

    let v = if model.controls.u_flag {
        model.u[0]
    } else if model.controls.v_flag {
        model.v[0]
    } else {
        0.0
    };
    let vsurf_div_csound = v / model.csound[0];

    let id_str =
        star_id.map_or_else(|| String::from("   "), |id| format!("{id:>3}"));
    let teff = model.teff;
    let star_mass = f("star_mass");
    let eta_nz = model.eta[nz - 1];
    let gam_nz = model.gam[nz - 1];

    // Line 1 (`:306-345`).
    let fmt2 = if teff < 1.0e4 {
        "f11.3,"
    } else {
        "1pe11.3,0p,"
    };
    let fmt3 = if star_mass >= 1.0e2 {
        "2f11.6,2(1pe11.3),0p,"
    } else {
        "4f11.6,"
    };
    let fmt4 = if eta_nz >= 1.0e3 {
        "3f11.6,e11.3,"
    } else {
        "3f11.6,f11.6,"
    };
    let fmt = format!("(a3,i8,f11.6,{fmt2}{fmt3}{fmt4}2i7)");
    let surface_he3 = surface_avg_x_by_name(model, "he3");
    let surface_he4 = surface_avg_x_by_name(model, "he4");
    let center_h1 = center_avg_x_by_name(model, "h1")?;
    let mut out = write_line(
        &fmt,
        &[
            FortranValue::Str(&id_str),
            FortranValue::Int(model.model_number as i64),
            FortranValue::Real(f("log_max_T")),
            FortranValue::Real(teff),
            FortranValue::Real(f("log_LH")),
            FortranValue::Real(f("lg_Lnuc_tot")),
            FortranValue::Real(star_mass),
            FortranValue::Real(f("H_rich")),
            FortranValue::Real(center_h1),
            FortranValue::Real(f("N_cntr")),
            FortranValue::Real(surface_he3 + surface_he4),
            FortranValue::Real(eta_nz),
            FortranValue::Int(nz as i64),
            FortranValue::Int(model.num_retries as i64),
        ],
    )?;

    // Line 2 (`:347-374`).
    let surface_h1 = surface_avg_x_by_name(model, "h1");
    let mut tmp = f_max_mesa(
        0.0,
        f_min_mesa(1.0, 1.0 - (surface_h1 + surface_he3 + surface_he4)),
    );
    let fmt1 = if model.controls.initial_z >= 1.0e-5 {
        "(1pe11.4, 0p, 9f11.6,"
    } else {
        tmp = safe_log10(tmp);
        "(1pe11.4, 0p, 8f11.6, e11.2,"
    };
    let fmt2 = if gam_nz >= 1.0e3 { "e11.3," } else { "f11.6," };
    let fmt = format!("{fmt1}{fmt2} i7)");
    out.push_str(&write_line(
        &fmt,
        &[
            FortranValue::Real(time_step),
            FortranValue::Real(f("log_center_T")),
            FortranValue::Real(f("log_R")),
            FortranValue::Real(f("log_LHe")),
            FortranValue::Real(f("lg_Lneu")),
            FortranValue::Real(f("lg_Mdot")),
            FortranValue::Real(f("He_core")),
            FortranValue::Real(f("He_cntr")),
            FortranValue::Real(f("O_cntr")),
            FortranValue::Real(tmp),
            FortranValue::Real(gam_nz),
            // `iters = s% num_solver_iterations` (`:361`).
            FortranValue::Int(
                model.aux.step_hist.last_solver_iterations as i64,
            ),
        ],
    )?);

    // Line 3 (`:376-441`).
    let why = why_tlim_text(model);
    let tmp = if has_si28(model) {
        f("Si_cntr")
    } else {
        let center_he3 = center_avg_x_by_name(model, "he3")?;
        let center_he4 = center_avg_x_by_name(model, "he4")?;
        1.0 - (center_h1 + center_he3 + center_he4)
    };
    out.push_str(&write_line(
        "(1pe11.4, 0p, 5f11.6, 0p4f11.6, 0p, e11.3, a14)",
        &[
            FortranValue::Real(age),
            FortranValue::Real(f("log_center_Rho")),
            FortranValue::Real(f("log_L")),
            FortranValue::Real(f("log_LZ")),
            FortranValue::Real(f("lg_Lphoto")),
            FortranValue::Real(f("lg_Dsurf")),
            FortranValue::Real(f("CO_core")),
            FortranValue::Real(f("C_cntr")),
            FortranValue::Real(f("Ne_cntr")),
            FortranValue::Real(tmp),
            FortranValue::Real(vsurf_div_csound),
            FortranValue::Str(why.trim_end()),
        ],
    )?);

    show_trace_history_values(model, &ctx, sources, &mut out)?;
    out.push('\n');
    Ok(out)
}

/// The `dt_limit` text (`star/private/do_one_utils.f90:376-405`), held in
/// `character (len=32) :: why`.
fn why_tlim_text(model: &StarModel) -> String {
    let why_tlim = model.why_tlim;
    let diag = &model.aux.step_hist.tlim_diag;
    let species = model.species;
    let iso_name = |j: i32| -> Option<String> {
        let j = usize::try_from(j).ok().filter(|&j| j > 0 && j <= species)?;
        let cid = *model.chem_id.get(j - 1)?;
        NuclideCatalog::builtin_ref()
            .get_by_id(cid)
            .map(|e| e.name.clone())
    };
    let binary_label = model.aux.step_hist.dt_why_str_binary.as_deref();
    let base = |i: usize| match binary_label {
        Some(label) if i == tlim::BINARY => label.trim_end(),
        _ => DT_WHY_STR[i - 1].trim_end(),
    };
    let mut why = if why_tlim == 0 {
        String::from("initial dt")
    } else {
        let mut why = String::from(base(why_tlim.min(tlim::NUM_TLIM)));
        let with_species = |j: i32| -> Option<String> {
            iso_name(j).map(|n| format!("{} {}", base(why_tlim), n.trim_end()))
        };
        if why_tlim == tlim::DX {
            if let Some(w) = with_species(diag.tlim_dx_species) {
                why = w;
            }
        } else if why_tlim == tlim::DX_DIV_X {
            if let Some(w) = with_species(diag.tlim_dx_div_x_species) {
                why = w;
            }
        } else if why_tlim == tlim::DX_NUC_DROP {
            if let Some(w) = with_species(diag.dx_nuc_drop_max_j) {
                why = w;
            }
        } else if why_tlim == tlim::DLGL_NUC_CAT {
            why = usize::try_from(diag.tlim_dlgl_nuc_category)
                .ok()
                .and_then(category_name)
                .map_or_else(|| String::from("???"), String::from);
        }
        why
    };
    // `character (len=32) :: why` keeps the first 32 characters.
    if let Some((i, _)) = why.char_indices().nth(32) {
        why.truncate(i);
    }
    why
}

/// `show_trace_history_values` (`star/private/do_one_utils.f90:458-501`).
fn show_trace_history_values(
    model: &StarModel,
    ctx: &StepReportContext,
    sources: &HistoryValueSources<'_>,
    out: &mut String,
) -> Result<(), StarError> {
    let o = &model.controls.output;
    let num = usize::try_from(o.num_trace_history_values.max(0)).unwrap_or(0);
    if num == 0 {
        return Ok(());
    }
    if num > o.trace_history_value_name.len() {
        return Err(StarError::InvalidInput(format!(
            "num_trace_history_values = {num} exceeds the {} entries of \
             trace_history_value_name (star_data/private/star_controls.inc:168)",
            o.trace_history_value_name.len()
        )));
    }
    for raw in &o.trace_history_value_name[..num] {
        let name = raw.trim_end();
        // `get_history_specs(..., .false.)` gives -1 for a name that is not
        // a history column, and `get_history_values` marks it
        // `failed_to_find_value` (`star/private/history.f90:3240-3260,
        // 3384-3385`).
        let value = if let Ok(specs) =
            parse_star_history_columns(name, None, model)
        {
            let cells =
                evaluate_star_history_cells_with_ctx(model, &specs, ctx)?;
            let Some(cell) = cells.into_iter().next() else {
                continue;
            };
            cell?.1
        } else {
            // `do_one_utils.f90:475-484`.
            let Some(val) = get1_hist_value(model, name, sources)? else {
                println!(" failed to find history value {name}");
                continue;
            };
            if !val.is_finite() {
                return Err(StarError::InvalidInput(format!(
                    "show_trace_history_values bad from get1_hist_value: \
                     {val} for '{name}' (star/private/do_one_utils.f90:483)"
                )));
            }
            MesaCellValue::Float(val)
        };
        match value {
            MesaCellValue::Int(i) => {
                out.push_str(&write_line(
                    "(a40,i14)",
                    &[FortranValue::Str(name), FortranValue::Int(i)],
                )?);
            }
            MesaCellValue::Float(val) => {
                let fmt = if val == 0.0
                    || (val.abs() > 1.0e-4 && val.abs() < 1.0e4)
                {
                    "(a40,99(f26.16))"
                } else {
                    if !val.is_finite() {
                        return Err(StarError::InvalidInput(format!(
                            "show_trace_history_values: bad value {val} for \
                             '{name}' (star/private/do_one_utils.f90:496)"
                        )));
                    }
                    "(a40,99(1pd26.16))"
                };
                out.push_str(&write_line(
                    fmt,
                    &[FortranValue::Str(name), FortranValue::Real(val)],
                )?);
            }
        }
    }
    Ok(())
}

/// One formatted `write(io, fmt)` of `items`, each record ended by a newline.
pub(crate) fn write_line(
    fmt: &str,
    items: &[FortranValue<'_>],
) -> Result<String, StarError> {
    let format = FortranFormat::parse_statement(fmt).map_err(|e| {
        StarError::InvalidInput(format!("terminal format {fmt}: {e}"))
    })?;
    let records = format.write_statement(items).map_err(|e| {
        StarError::InvalidInput(format!("terminal format {fmt}: {e}"))
    })?;
    let mut out = String::new();
    for r in records {
        out.push_str(&r);
        out.push('\n');
    }
    Ok(out)
}
