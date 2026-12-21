// SPDX-License-Identifier: GPL-3.0-or-later
//! Directive, surface-cut, `other_adjust_mdot`, and `other_timestep_limit`
//! result parsers for Python `star` extras hooks (`#148`, `#87`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use spyres_star::inlist::runner::ExtrasDirective;
use spyres_star::{StarError, StarModel};

use super::extras_updates_py::apply_star_updates;

const VALID_XTRA_TERMINATION_SLOTS: [&str; 9] = [
    "t_xtra1", "t_xtra2", "t_xtra3", "t_xtra4", "t_xtra5", "t_xtra6",
    "t_xtra7", "t_xtra8", "t_xtra9",
];

/// Named upstream termination codes a hook may set itself, with the fixed
/// `termination_code_str` of each (`star/private/star_private_def.f90:186,
/// 212-213`). Hooks select one only where the case's `run_star_extras.f90`
/// assigns `s% termination_code` to it; a hook that returns `terminate`
/// without a slot leaves `s% termination_code == 0`, as upstream does.
const NAMED_TERMINATION_SLOTS: [(&str, &str); 3] = [
    ("t_xa_central_lower_limit", "xa_central_lower_limit"),
    ("t_extras_check_model", "extras_check_model"),
    ("t_extras_finish_step", "extras_finish_step"),
];

fn extract_optional_non_none<'py>(
    d: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(obj) = d.get_item(key)? else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(obj))
}

fn extract_str_field(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<String> {
    obj.extract().map_err(|e| {
        let ty = obj
            .get_type()
            .name()
            .map_or_else(|_| String::from("?"), |n| n.to_string());
        PyValueError::new_err(format!(
            "hook returned '{key}' of type {ty}; expected str: {e}"
        ))
    })
}

fn extract_xtra_termination_code(
    d: &Bound<'_, PyDict>,
    allow_xtra_slots: bool,
) -> PyResult<Option<String>> {
    if extract_optional_non_none(d, "termination_code")?.is_some() {
        return Err(PyValueError::new_err(
            "free-form 'termination_code' is unsupported; specify \
             'termination_code_slot' ('t_xtra1'..'t_xtra9' with optional \
             'termination_code_str', or a named upstream code such as \
             't_extras_check_model') (#579)",
        ));
    }
    let slot_obj = extract_optional_non_none(d, "termination_code_slot")?;
    let str_obj = extract_optional_non_none(d, "termination_code_str")?;
    if !allow_xtra_slots && (slot_obj.is_some() || str_obj.is_some()) {
        return Err(PyValueError::new_err(
            "t_xtra termination_code_slot is only supported by \
             extras_start_step, extras_check_model, and extras_finish_step \
             (#579)",
        ));
    }
    let Some(slot_val) = slot_obj else {
        if str_obj.is_some() {
            return Err(PyValueError::new_err(
                "'termination_code_str' requires 'termination_code_slot' \
                 ('t_xtra1'..'t_xtra9')",
            ));
        }
        return Ok(None);
    };
    let slot_raw = extract_str_field(&slot_val, "termination_code_slot")?;
    let slot = slot_raw.as_str();
    if let Some((_, code_str)) = NAMED_TERMINATION_SLOTS
        .iter()
        .find(|(name, _)| *name == slot)
    {
        if str_obj.is_some() {
            return Err(PyValueError::new_err(format!(
                "'termination_code_str' can only be set for the t_xtra \
                 slots, not for '{slot}'"
            )));
        }
        return Ok(Some((*code_str).to_string()));
    }
    if !VALID_XTRA_TERMINATION_SLOTS.contains(&slot) {
        return Err(PyValueError::new_err(format!(
            "invalid termination_code_slot '{slot}'; expected one of \
             't_xtra1'..'t_xtra9', 't_xa_central_lower_limit', \
             't_extras_check_model' or 't_extras_finish_step'"
        )));
    }
    let Some(str_val) = str_obj else {
        return Ok(Some(format!(
            "customize by setting termination_code_str({slot})"
        )));
    };
    let msg_raw = extract_str_field(&str_val, "termination_code_str")?;
    let trimmed = msg_raw.trim_end();
    // Fortran `trim()` strips trailing blanks while preserving leading spaces
    // (`run_star_support.f90:837-838, 872`). Blank runtime overrides are valid
    // because `star_private_def.f90:225-236` only guards initial defaults and
    // `run_star_support.f90:831` uses `s% termination_code == 0` for unset (#1205).
    Ok(Some(trimmed.to_string()))
}

/// Key of a star directive result dict that asks the adapter to run
/// `star_remove_surface_at_cell_k` with that 1-based cell.
const SURFACE_CUT_KEY: &str = "remove_surface_at_cell_k";

/// Reads a `star_remove_surface_at_cell_k` request from a star hook result.
///
/// A hook asks for the removal by returning a dict with
/// `"remove_surface_at_cell_k": k`, the 1-based cell that upstream passes to
/// `star_remove_surface_at_cell_k(id, k, ierr)`. Upstream returns without
/// removing anything when `k <= 1` (`star/private/remove_shells.f90:738`),
/// so such a request reads as no request. Only `extras_finish_step`
/// requests are executed, so the key from any other hook is an error rather
/// than ignored (`#231`).
///
/// # Errors
/// Returns [`PyValueError`] when the key comes from a hook other than
/// `extras_finish_step`, or its value is not an integer.
pub(super) fn extract_surface_cut_request(
    res: &Bound<'_, PyAny>,
    method: &str,
) -> PyResult<Option<usize>> {
    let Ok(d) = res.cast::<PyDict>() else {
        return Ok(None);
    };
    let Some(val) = d.get_item(SURFACE_CUT_KEY)? else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if method != "extras_finish_step" {
        return Err(PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' is only executed from extras_finish_step, \
             got it from {method}"
        )));
    }
    if val.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' must be a 1-based cell index, got a bool"
        )));
    }
    let k: i64 = val.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' must be an integer cell index"
        ))
    })?;
    // `if (k <= 1) return` (`remove_shells.f90:738`).
    if k <= 1 {
        return Ok(None);
    }
    usize::try_from(k).map(Some).map_err(|_| {
        PyValueError::new_err(format!(
            "'{SURFACE_CUT_KEY}' = {k} does not fit a cell index"
        ))
    })
}

/// Directive of an `extras_finish_step` whose surface cut at the 1-based
/// cell `k_remove` returned `result` (`#231`).
///
/// An upstream `extras_finish_step` returns `terminate` when
/// `star_remove_surface_at_cell_k` sets `ierr`, so a failed cut ends the run
/// as any `extras_finish_step` terminate does, after the step's history row
/// (`star/job/run_star_support.f90:733-744`). A path that is not ported or has no
/// defined upstream behaviour ([`StarError::InvalidInput`], `#147`,
/// `#169`) stays an explicit error.
pub(super) fn surface_cut_directive(
    dir: ExtrasDirective,
    k_remove: usize,
    result: Result<(), StarError>,
) -> ExtrasDirective {
    match result {
        Ok(()) => dir,
        Err(e @ StarError::InvalidInput(_)) => ExtrasDirective::Error(format!(
            "extras_finish_step: star_remove_surface_at_cell_k at cell \
             {k_remove}: {e}"
        )),
        Err(e) => {
            eprintln!(
                "failed in star_remove_surface_at_cell_k {k_remove}: {e}"
            );
            match dir {
                ExtrasDirective::Terminate(code) => {
                    ExtrasDirective::Terminate(code)
                }
                ExtrasDirective::TerminateBlank => {
                    ExtrasDirective::TerminateBlank
                }
                // `extras_finish_step = terminate` with no
                // `s% termination_code`
                // (`star/test_suite/make_co_wd/src/run_star_extras.f90:207-211`).
                _ => ExtrasDirective::Terminate(String::new()),
            }
        }
    }
}

/// Converts a star hook's return value into an [`ExtrasDirective`].
///
/// A plain `terminate` leaves the termination code unset
/// (`s% termination_code == 0`): a case's `run_star_extras.f90` sets one only
/// where it assigns `s% termination_code` itself, so a hook that returns
/// `terminate` alone ends the run with no code and
/// `termination_code_string_okay` is `.true.`
/// (`star/job/run_star_support.f90:830-831`). When `allow_xtra_slots` is
/// `true` (`extras_start_step`, `extras_check_model`, `extras_finish_step`), a
/// hook returning `"action": "terminate"` sets the code with
/// `"termination_code_slot"`: a named upstream code
/// (`"t_xa_central_lower_limit"`, `"t_extras_check_model"`,
/// `"t_extras_finish_step"`; `star/private/star_private_def.f90:186,212-213`)
/// or a `t_xtra` slot (`"t_xtra1".."t_xtra9"`,
/// `star_data/public/star_data_def.inc:238-246`) with optional
/// `"termination_code_str"` (`star/private/star_private_def.f90:215-223`;
/// `#579`), defaulting to MESA's `"customize by setting
/// termination_code_str(t_xtraN)"`. Trailing whitespace is stripped
/// (`star/job/run_star_support.f90:831-842,872`). A message supplied via
/// `"message"` or `("terminate", msg)` is diagnostic only and goes to stderr;
/// `hook_name` labels it and the error messages.
pub(super) fn parse_star_directive(
    res: &Bound<'_, PyAny>,
    hook_name: &str,
    allow_xtra_slots: bool,
    model: &mut StarModel,
) -> PyResult<ExtrasDirective> {
    if res.is_none() {
        return Ok(ExtrasDirective::KeepGoing);
    }
    let mut dict_msg: Option<String> = None;
    let mut custom_code: Option<String> = None;
    let directive_str: String = if let Ok(tup) = res.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "expected 2-tuple from star extras hook",
            ));
        }
        let second = tup.get_item(1)?;
        if let Ok(updates) = second.cast::<PyDict>() {
            let actor = format!("extras:{hook_name}");
            apply_star_updates(model, updates, &actor)?;
            tup.get_item(0)?.extract::<String>()?
        } else {
            let first: String = tup.get_item(0)?.extract()?;
            let msg: String = second.extract()?;
            match first.as_str() {
                "terminate" => dict_msg = Some(msg),
                "error" => return Ok(ExtrasDirective::Error(msg)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported star directive tuple tag '{first}' \
                         from {hook_name}"
                    )));
                }
            }
            first
        }
    } else if let Ok(d) = res.cast::<PyDict>() {
        custom_code = extract_xtra_termination_code(d, allow_xtra_slots)?;
        let act_str = if let Some(act) = d.get_item("action")? {
            act.extract::<String>()?
        } else {
            String::from("keep_going")
        };
        if custom_code.is_some() && act_str != "terminate" {
            return Err(PyValueError::new_err(format!(
                "'termination_code_slot' is only valid when \
                 action == 'terminate', got '{act_str}'"
            )));
        }
        if let Some(updates) = d.get_item("updates")? {
            if let Ok(udict) = updates.cast::<PyDict>() {
                let actor = format!("extras:{hook_name}");
                apply_star_updates(model, udict, &actor)?;
            } else if !updates.is_none() {
                return Err(PyValueError::new_err(format!(
                    "hook returned 'updates' of type {}; expected a dict",
                    updates.get_type().name()?
                )));
            }
        }
        if let Some(msg_obj) = d.get_item("message")? {
            if !msg_obj.is_none() {
                dict_msg = Some(msg_obj.extract::<String>()?);
            }
        }
        act_str
    } else {
        res.extract::<String>()?
    };

    match directive_str.as_str() {
        "keep_going" => Ok(ExtrasDirective::KeepGoing),
        "redo" => Ok(ExtrasDirective::Redo),
        "retry" => Ok(ExtrasDirective::Retry),
        "error" => Ok(ExtrasDirective::Error(dict_msg.unwrap_or_else(|| {
            String::from("error returned by star extras hook")
        }))),
        "terminate" => {
            if let Some(msg) = dict_msg {
                eprintln!("{hook_name}: {msg}");
            }
            match custom_code {
                Some(code) if code.is_empty() => {
                    Ok(ExtrasDirective::TerminateBlank)
                }
                Some(code) => Ok(ExtrasDirective::Terminate(code)),
                None => Ok(ExtrasDirective::Terminate(String::new())),
            }
        }
        other => Err(PyValueError::new_err(format!(
            "unrecognised directive '{other}' returned by \
             {hook_name}"
        ))),
    }
}

fn read_optional_mutated_scalar(
    snap: &Bound<'_, PyDict>,
    key: &str,
    prev_bits: u64,
) -> PyResult<Option<f64>> {
    match snap.get_item(key)? {
        Some(v) if !v.is_none() => {
            let val = v.extract::<f64>()?;
            Ok((val.to_bits() != prev_bits).then_some(val))
        }
        _ => Ok(None),
    }
}

/// Parses a Python `other_adjust_mdot` return value and snapshot mutations.
///
/// Preserves legacy `float | None` hooks while allowing hooks to return
/// `{"mstar_dot": ..., "accreted_material_j": ..., "updates": ...}` or mutate
/// `snap["mstar_dot"]` / `snap["accreted_material_j"]` directly.
pub(super) fn parse_adjust_mdot_result(
    res: &Bound<'_, PyAny>,
    snap: &Bound<'_, PyDict>,
    model: &mut StarModel,
    current_mdot: f64,
    pre_bits: (u64, u64),
) -> PyResult<Option<f64>> {
    let (pre_mdot_bits, pre_acc_j_bits) = pre_bits;
    let snap_mdot =
        read_optional_mutated_scalar(snap, "mstar_dot", pre_mdot_bits)?;
    let snap_acc_j = read_optional_mutated_scalar(
        snap,
        "accreted_material_j",
        pre_acc_j_bits,
    )?;

    if res.is_none() {
        if let Some(j) = snap_acc_j {
            model.apply_extras_controls_diff("extras:other_adjust_mdot", |c| {
                c.mix_wind.accreted_material_j = j;
            });
        }
        if let Some(mdot) = snap_mdot {
            return Ok(Some(mdot));
        }
        if snap_acc_j.is_some() {
            return Ok(Some(current_mdot));
        }
        return Ok(None);
    }

    if let Ok(d) = res.cast::<PyDict>() {
        let mut ret_mdot: Option<f64> = None;
        let mut ret_acc_j: Option<f64> = None;
        let mut saw_updates = false;
        for (k_obj, v_obj) in d.iter() {
            let key: String = k_obj.extract()?;
            match key.as_str() {
                "mstar_dot" => {
                    if !v_obj.is_none() {
                        ret_mdot = Some(v_obj.extract::<f64>()?);
                    }
                }
                "accreted_material_j" => {
                    if !v_obj.is_none() {
                        ret_acc_j = Some(v_obj.extract::<f64>()?);
                    }
                }
                "updates" => {
                    if let Ok(udict) = v_obj.cast::<PyDict>() {
                        apply_star_updates(
                            model,
                            udict,
                            "extras:other_adjust_mdot",
                        )?;
                        saw_updates = true;
                    } else if !v_obj.is_none() {
                        return Err(PyValueError::new_err(format!(
                            "hook returned 'updates' of type {}; expected a \
                             dict",
                            v_obj.get_type().name()?
                        )));
                    }
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported star adjust_mdot dict key '{other}'"
                    )));
                }
            }
        }
        if let Some(j) = ret_acc_j.or(snap_acc_j) {
            model.apply_extras_controls_diff("extras:other_adjust_mdot", |c| {
                c.mix_wind.accreted_material_j = j;
            });
        }
        if let Some(mdot) = ret_mdot.or(snap_mdot) {
            return Ok(Some(mdot));
        }
        if ret_acc_j.is_some() || snap_acc_j.is_some() || saw_updates {
            return Ok(Some(model.mstar_dot));
        }
        return Ok(None);
    }

    let mdot = res.extract::<f64>()?;
    if let Some(j) = snap_acc_j {
        model.apply_extras_controls_diff("extras:other_adjust_mdot", |c| {
            c.mix_wind.accreted_material_j = j;
        });
    }
    Ok(Some(mdot))
}
pub(super) fn parse_timestep_limit_result(
    res: &Bound<'_, PyAny>,
    model: &mut StarModel,
) -> PyResult<(ExtrasDirective, f64)> {
    if res.is_none() {
        return Ok((ExtrasDirective::KeepGoing, 0.0));
    }
    if let Ok(ratio) = res.extract::<f64>() {
        if !ratio.is_finite() {
            return Err(PyValueError::new_err(
                "other_timestep_limit returned non-finite dt_limit_ratio",
            ));
        }
        return Ok((ExtrasDirective::KeepGoing, ratio));
    }
    if let Ok(d) = res.cast::<PyDict>() {
        let ratio = if let Some(val) = d.get_item("dt_limit_ratio")? {
            if val.is_none() {
                0.0
            } else {
                let r = val.extract::<f64>()?;
                if !r.is_finite() {
                    return Err(PyValueError::new_err(
                        "other_timestep_limit returned non-finite dt_limit_ratio",
                    ));
                }
                r
            }
        } else {
            0.0
        };
        let dir =
            parse_star_directive(res, "other_timestep_limit", false, model)?;
        return Ok((dir, ratio));
    }
    let dir = parse_star_directive(res, "other_timestep_limit", false, model)?;
    Ok((dir, 0.0))
}
