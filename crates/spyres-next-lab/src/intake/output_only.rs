// SPDX-License-Identifier: GPL-3.0-or-later
//! Settings that act only on output, or only under a switch the case
//! leaves off (`#2225`, the 12M keys, patch A).
//!
//! - `pulse_data_format` and `add_atmosphere_to_pulse_data` configure pulse
//!   data files, which MESA writes only with `write_pulse_data_with_profile`
//!   (`star/private/profile.f90:675-680`), at
//!   `save_pulse_data_for_model_number` or with
//!   `save_pulse_data_when_terminate` (`star/job/run_star_support.f90:
//!   793-794, 1283-1286`). With all three off it is inert; with any on it
//!   is output the run does not write. A case's extras that write pulse
//!   data themselves pass these to `star_export_pulse_data`, and its hook
//!   reads them from the case's values.
//! - The `superad_reduction_*` settings are read only in
//!   `set_superad_reduction`, called only under `use_superad_reduction`
//!   (`star/private/turb_support.f90:346, 381, 448-453`). With the switch
//!   off they are inert; with it on they stay refused.
//! - `max_X_for_conv_timescale` and `max_q_for_conv_timescale` (and their
//!   `min_` partners) choose the cells of `set_conv_time_scales`
//!   (`star/private/star_utils.f90:3731-3752`), whose results feed only
//!   six history columns (`history.f90:2276-2287`) and anything the
//!   extras read. With none of those columns listed and no extras read
//!   they are inert; otherwise they are output the run does not write.

use std::path::Path;

use spyres_schema::ControlValue;

use super::table::Values;
use super::Class;

/// History columns that report the convective time scales.
const TAU_CONV_COLUMNS: &[&str] = &[
    "dt_div_max_tau_conv",
    "dt_div_min_tau_conv",
    "max_tau_conv",
    "min_tau_conv",
    "log_max_tau_conv",
    "log_min_tau_conv",
];

/// Names through which extras read the convective time scales.
const TAU_CONV_EXTRAS: &[&str] = &["conv_time_scale"];

const CONV_TIMESCALE: &[&str] = &[
    "max_x_for_conv_timescale",
    "min_x_for_conv_timescale",
    "max_q_for_conv_timescale",
    "min_q_for_conv_timescale",
];

const SUPERAD: &[&str] = &[
    "superad_reduction_gamma_limit",
    "superad_reduction_gamma_limit_scale",
    "superad_reduction_gamma_inv_scale",
    "superad_reduction_diff_grads_limit",
    "superad_reduction_limit",
];

fn on(v: &dyn Values, group: &str, name: &str) -> bool {
    matches!(v.get(group, name, 1), Some(ControlValue::Logical(true)))
}

/// The class of a set member of this module's lists, or `None` (left to
/// the table: any other member, one at MESA's default, or one whose
/// switch is on and which the engine does not do).
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
) -> Option<Class> {
    if v.at_default(group, name, 1) {
        return None;
    }
    match (group, name) {
        ("star_job", "mesa_dir") => Some(Class::Inert(
            "upstream MESA directory used to locate data files; not read by \
             the engine",
        )),
        ("star_job", "warn_run_star_extras") => Some(Class::Inert(
            "controls only warnings for unhooked default run_star_extras \
             routines",
        )),
        ("star_job", "disable_pgstar_during_relax_flag") => Some(Class::Inert(
            "pgstar display control; the engine does not run pgstar",
        )),
        (
            "controls",
            "pulse_data_format"
            | "add_atmosphere_to_pulse_data"
            | "add_center_point_to_pulse_data"
            | "add_double_points_to_pulse_data",
        ) => Some(pulse(v)),
        ("controls", n) if SUPERAD.contains(&n) => {
            (!on(v, "controls", "use_superad_reduction")).then_some(
                Class::Inert(
                    "read only under use_superad_reduction, which is off \
                 (turb_support.f90:346, 381, 448-453)",
                ),
            )
        }
        ("controls", n) if CONV_TIMESCALE.contains(&n) => {
            Some(conv_timescale(n, v))
        }
        _ => None,
    }
}

fn pulse(v: &dyn Values) -> Class {
    let mut writes = Vec::new();
    if on(v, "controls", "write_pulse_data_with_profile") {
        writes.push("write_pulse_data_with_profile (profile.f90:675-680)");
    }
    if on(v, "star_job", "save_pulse_data_when_terminate") {
        writes.push(
            "save_pulse_data_when_terminate (run_star_support.f90:793-794)",
        );
    }
    if matches!(v.get("star_job", "save_pulse_data_for_model_number", 1),
        Some(ControlValue::Integer(n)) if n > 0)
    {
        writes.push(
            "save_pulse_data_for_model_number (run_star_support.f90:1283-1286)",
        );
    }
    if writes.is_empty() {
        Class::Inert(
            "the format of pulse data files, and none is written: \
             write_pulse_data_with_profile, save_pulse_data_when_terminate \
             and save_pulse_data_for_model_number are off \
             (profile.f90:675-680, run_star_support.f90:793-794, 1283-1286)",
        )
    } else {
        Class::OutputMissing(format!(
            "pulse data files the run does not write, asked for by {}",
            writes.join(", ")
        ))
    }
}

fn conv_timescale(name: &str, v: &dyn Values) -> Class {
    let Some(dir) = v.case_dir() else {
        return Class::Refused {
            key: name.to_owned(),
            why: "the case directory is not known, so its history columns \
                  and extras cannot be checked"
                .to_owned(),
        };
    };
    let file = match v.get("star_job", "history_columns_file", 1) {
        Some(ControlValue::String(s)) if !s.trim().is_empty() => {
            s.trim().to_owned()
        }
        _ => "history_columns.list".to_owned(),
    };
    let mut uses = match listed_columns(dir, &file, TAU_CONV_COLUMNS, 0) {
        Ok(cols) => cols,
        Err(e) => return refuse_unknown(name, &e),
    };
    match super::extras::mentions(dir, TAU_CONV_EXTRAS) {
        Ok(m) => {
            uses.extend(m.into_iter().map(|w| format!("the extras read {w}")));
        }
        Err(e) => return refuse_unknown(name, &e),
    }
    if uses.is_empty() {
        Class::Inert(
            "chooses the cells of the convective time scales, which feed \
             only the *_tau_conv history columns and the extras \
             (star_utils.f90:3731-3752, history.f90:2276-2287); the case \
             lists none and its extras read none",
        )
    } else {
        Class::OutputMissing(format!(
            "convective time scales the run does not compute, used by: {}",
            uses.join(", ")
        ))
    }
}

fn refuse_unknown(name: &str, e: &str) -> Class {
    Class::Refused {
        key: name.to_owned(),
        why: format!(
            "whether the convective time scales are used cannot be told: {e}"
        ),
    }
}

/// The columns of `wanted` that the history columns file `file` of the
/// case directory `dir` lists outside comments, following `include`
/// lines as MESA does (`history_specs.f90:106-120`): a missing top-level
/// file means MESA's default list, as does `include ''`; MESA's default
/// list names none of the convective time-scale columns (all six are
/// commented out in `star/defaults/history_columns.list:449-450, 911-914`).
fn listed_columns(
    dir: &Path,
    file: &str,
    wanted: &[&str],
    level: usize,
) -> Result<Vec<String>, String> {
    if level > 8 {
        return Err("history column files nest too deeply".to_owned());
    }
    let path = dir.join(file);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) if level == 0 && file == "history_columns.list" => {
            return Ok(Vec::new())
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut found = Vec::new();
    for line in text.lines() {
        let code = line
            .split('!')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if let Some(rest) = code.strip_prefix("include") {
            let inner = rest.trim().trim_matches(|c| c == '\'' || c == '"');
            if !inner.is_empty() {
                found.extend(listed_columns(dir, inner, wanted, level + 1)?);
            }
            continue;
        }
        if let Some(word) = code.split_whitespace().next() {
            if wanted.contains(&word) {
                found.push(format!("history column {word} ({file})"));
            }
        }
    }
    Ok(found)
}

/// Every entry of the history columns file `file` of the case directory
/// `dir`, with the file that lists it, in MESA's order
/// (`history_specs.f90:80-150`): `include` lines followed, a missing
/// top-level `history_columns.list` and `include ''` read as MESA's
/// default list `star/defaults/history_columns.list` of `mesa_dir`. An
/// entry of two words (`center h1`) is named with the words joined by
/// `_`, as MESA names its column.
///
/// # Errors
/// A file that cannot be read, other than the top-level default name,
/// and includes nested more than 8 deep.
pub(crate) fn history_entries(
    dir: &Path,
    file: &str,
    mesa_dir: &Path,
) -> Result<Vec<(String, String)>, String> {
    let default = mesa_dir.join("star/defaults/history_columns.list");
    entries_in(&dir.join(file), file == "history_columns.list", &default, 0)
}

fn entries_in(
    path: &Path,
    may_be_missing: bool,
    default: &Path,
    level: usize,
) -> Result<Vec<(String, String)>, String> {
    if level > 8 {
        return Err("history column files nest too deeply".to_owned());
    }
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) if may_be_missing && path != default => {
            return entries_in(default, false, default, level + 1);
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let label = path
        .file_name()
        .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    let mut found = Vec::new();
    for line in text.lines() {
        let code = line.split('!').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let lower = code.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("include") {
            let inner = rest.trim().trim_matches(|c| c == '\'' || c == '"');
            let next = if inner.is_empty() {
                default.to_path_buf()
            } else {
                path.parent().unwrap_or(Path::new(".")).join(inner)
            };
            found.extend(entries_in(&next, false, default, level + 1)?);
            continue;
        }
        let name = code.split_whitespace().collect::<Vec<_>>().join("_");
        found.push((name, label.clone()));
    }
    Ok(found)
}
