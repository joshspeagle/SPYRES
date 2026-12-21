// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `binary_info` snapshot builder, update parser, and
//! `binary_extras_snapshot` PyO3 export (`#148`, `#231`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use spyres_binary::{
    separation_from_period, BinaryCompanion, BinaryExtrasAction, BinarySystem,
};
use spyres_const::{M_SUN, RSUN};
use spyres_schema::provenance::ProvenanceValue;
use spyres_star::{
    center_avg_x_by_name, compute_core_masses, safe_log10, StarModel,
};

use super::binary_system_py::PyBinarySystem;
use crate::star::extras_snapshot_scalars_py::{
    set_user_controls, surface_iso_frac,
};
use crate::star::star_helpers_py::to_py_err;

fn set_binary_star_scalars(
    d: &Bound<'_, PyDict>,
    prefix: &str,
    star: &StarModel,
) -> PyResult<()> {
    let powers =
        spyres_star::state::core_boundaries::compute_power_categories(star)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cores = compute_core_masses(star);
    d.set_item(format!("{prefix}_star_age"), star.star_age)?;
    d.set_item(
        format!("{prefix}_log_lnuc"),
        safe_log10(powers.power_nuc_burn - powers.power_photo),
    )?;
    d.set_item(format!("{prefix}_log_l"), safe_log10(star.surface_l_lsun()))?;
    // `s% L_nuc_burn_total` (`star/private/report.f90:112`, in `Lsun`),
    // `s% L(1)` (`erg s^-1`) and `s% mstar_dot` (`g s^-1`) as read by
    // `binary/test_suite/double_bh/src/run_binary_extras.f90:172,197` and
    // `binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:160`.
    d.set_item(format!("{prefix}_l_nuc_burn_total"), powers.power_nuc_burn)?;
    if let Some(&l_surf) = star.lum.first() {
        d.set_item(format!("{prefix}_l_surf"), l_surf)?;
    }
    d.set_item(format!("{prefix}_mstar_dot"), star.mstar_dot)?;
    d.set_item(
        format!("{prefix}_center_h1"),
        center_avg_x_by_name(star, "h1").map_err(to_py_err)?,
    )?;
    d.set_item(
        format!("{prefix}_center_he4"),
        center_avg_x_by_name(star, "he4").map_err(to_py_err)?,
    )?;
    d.set_item(
        format!("{prefix}_center_c12"),
        center_avg_x_by_name(star, "c12").map_err(to_py_err)?,
    )?;
    if let Some(y) = surface_iso_frac(star, "he4") {
        d.set_item(format!("{prefix}_surface_he4"), y)?;
    }
    d.set_item(format!("{prefix}_he_core_mass"), cores.he_core_mass)?;
    d.set_item(
        format!("{prefix}_omega_avg_surf"),
        star.aux.surf_avg_rot.omega,
    )?;
    Ok(())
}

pub(super) fn build_binary_snapshot<'py>(
    py: Python<'py>,
    bin: &BinarySystem,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let initial_sep_cm = if bin.controls.initial_period_in_days > 0.0 {
        separation_from_period(
            bin.initial_mass_msun[0] * M_SUN,
            bin.initial_mass_msun[1] * M_SUN,
            bin.initial_binary_period_sec,
        )
    } else {
        bin.controls.initial_separation_in_rsuns * RSUN
    };
    let d = PyDict::new(py);
    d.set_item("model_number", bin.model_number)?;
    d.set_item("binary_age_yr", bin.binary_age_yr)?;
    d.set_item("separation", bin.separation)?;
    d.set_item("period", bin.period)?;
    d.set_item("eccentricity", bin.eccentricity)?;
    d.set_item("initial_period_sec", bin.initial_binary_period_sec)?;
    d.set_item("initial_separation_cm", initial_sep_cm)?;
    // The controls `b% initial_period_in_days` and
    // `b% initial_separation_in_Rsuns` exactly as set by the inlist; upstream
    // never rewrites them (`binary/private/binary_evolve.f90:106-108`).
    d.set_item(
        "initial_period_in_days",
        bin.controls.initial_period_in_days,
    )?;
    d.set_item(
        "initial_separation_in_rsuns",
        bin.controls.initial_separation_in_rsuns,
    )?;
    // The controls `b% m1` and `b% m2` (`Msun`) as set by the inlist, which
    // `jdot_gr_check` and `jdot_ml_check` read, as opposed to
    // `initial_mass_msun` (`binary_evolve.f90:73-85`).
    d.set_item("m1", bin.controls.m1_msun)?;
    d.set_item("m2", bin.controls.m2_msun)?;
    // `b% m(1:2)` in grams, ordered by star index.
    d.set_item("m", PyList::new(py, bin.star_masses_g())?)?;
    d.set_item("initial_mass_msun", PyList::new(py, bin.initial_mass_msun)?)?;
    d.set_item("initial_eccentricity", bin.controls.initial_eccentricity)?;
    d.set_item("angular_momentum_j", bin.angular_momentum_j)?;
    d.set_item("mtransfer_rate", bin.mtransfer_rate)?;
    d.set_item("step_mtransfer_rate", bin.step_mtransfer_rate)?;
    d.set_item("mass_transfer_alpha", bin.mass_transfer_alpha)?;
    d.set_item("mass_transfer_beta", bin.mass_transfer_beta)?;
    d.set_item("mass_transfer_delta", bin.mass_transfer_delta)?;
    d.set_item("mass_transfer_gamma", bin.mass_transfer_gamma)?;
    d.set_item("jdot", bin.jdot)?;
    d.set_item("rl", PyList::new(py, bin.rl_by_star())?)?;
    d.set_item(
        "rl_relative_gap",
        PyList::new(py, bin.rl_relative_gap_by_star())?,
    )?;
    d.set_item("point_mass_i", bin.point_mass_i)?;
    d.set_item("donor_i", bin.donor_i)?;
    d.set_item("ignore_rlof_flag", bin.ignore_rlof_flag)?;
    d.set_item("eq_initial_bh_mass", bin.eq_initial_bh_mass)?;
    let map_by_star = |pair: [f64; 2]| -> [f64; 2] {
        if bin.donor_i == 1 {
            pair
        } else {
            [pair[1], pair[0]]
        }
    };
    let mdot = &bin.last_mdot;
    d.set_item(
        "component_mdot",
        PyList::new(py, map_by_star(mdot.component_mdot))?,
    )?;
    d.set_item(
        "mdot_wind_transfer",
        PyList::new(py, map_by_star(mdot.mdot_wind_transfer))?,
    )?;
    d.set_item(
        "mdot_system_transfer",
        PyList::new(py, map_by_star(mdot.mdot_system_transfer))?,
    )?;
    d.set_item(
        "mdot_system_wind",
        PyList::new(py, map_by_star(mdot.mdot_system_wind))?,
    )?;
    d.set_item(
        "wind_xfer_fraction",
        PyList::new(py, map_by_star(mdot.wind_xfer_fraction))?,
    )?;
    d.set_item("mdot_edd", mdot.mdot_edd)?;
    d.set_item("mdot_edd_eta", mdot.mdot_edd_eta)?;
    d.set_item("accretion_luminosity", mdot.accretion_luminosity)?;
    d.set_item("donor_mass_msun", bin.donor.mstar / M_SUN)?;
    d.set_item("accretor_mass_msun", bin.accretor_mass_g() / M_SUN)?;
    d.set_item("case_dir", case_dir)?;
    set_user_controls(&d, &bin.donor.controls)?;
    if let Some(star1) = bin.star_slot_ref(1) {
        set_binary_star_scalars(&d, "s1", star1)?;
    }
    if let Some(star2) = bin.star_slot_ref(2) {
        set_binary_star_scalars(&d, "s2", star2)?;
    }
    Ok(d)
}

pub(super) fn apply_binary_updates(
    bin: &mut BinarySystem,
    updates: &Bound<'_, PyDict>,
    actor: &str,
) -> PyResult<()> {
    if let Some(val) = updates.get_item("ignore_rlof_flag")? {
        bin.set_ignore_rlof_flag(val.extract::<bool>()?);
    }
    if let Some(val) = updates.get_item("point_mass_i")? {
        bin.set_point_mass_i(val.extract::<usize>()?)
            .map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("eq_initial_bh_mass")? {
        bin.set_eq_initial_bh_mass(val.extract::<f64>()?);
    }
    if let Some(val) = updates.get_item("m1")? {
        bin.set_m1(val.extract::<f64>()?).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("m2")? {
        bin.set_m2(val.extract::<f64>()?).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("period_eccentricity")? {
        let (p_sec, ecc) = val.extract::<(f64, f64)>()?;
        bin.set_period_eccentricity(p_sec, ecc).map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("separation_eccentricity")? {
        let (sep_cm, ecc) = val.extract::<(f64, f64)>()?;
        bin.set_separation_eccentricity(sep_cm, ecc)
            .map_err(to_py_err)?;
    }
    if let Some(val) = updates.get_item("max_implicit_abs_mdot")? {
        bin.apply_extras_control_write(
            "binary_controls",
            "max_implicit_abs_mdot",
            &ProvenanceValue::float(val.extract::<f64>()?),
            actor,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    if let Some(val) = updates.get_item("terminate_if_l2_overflow")? {
        bin.apply_extras_control_write(
            "binary_controls",
            "terminate_if_l2_overflow",
            &ProvenanceValue::Bool(val.extract::<bool>()?),
            actor,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    if let Some(val) = updates.get_item("delta_mdot_hard_limit")? {
        let lim = val.extract::<f64>()?;
        bin.donor.apply_extras_controls_diff(actor, |c| {
            c.mix_wind.delta_mdot_hard_limit = lim;
        });
        if let BinaryCompanion::Star(s2) = &mut bin.companion {
            s2.apply_extras_controls_diff(actor, |c| {
                c.mix_wind.delta_mdot_hard_limit = lim;
            });
        }
    }
    Ok(())
}

/// Converts a binary hook's return value into a [`BinaryExtrasAction`].
///
/// Binary hooks always use `default_terminate_code` (the hook's upstream
/// name), a message supplied with `terminate` is printed to stderr, and an
/// unrecognised action string is an error.
pub(super) fn parse_binary_action(
    res: &Bound<'_, PyAny>,
    default_terminate_code: &str,
    bin: &mut BinarySystem,
) -> PyResult<BinaryExtrasAction> {
    if res.is_none() {
        return Ok(BinaryExtrasAction::KeepGoing);
    }
    let mut dict_msg: Option<String> = None;
    let action_str: String = if let Ok(tup) = res.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "expected 2-tuple from binary extras hook",
            ));
        }
        let second = tup.get_item(1)?;
        if let Ok(updates) = second.cast::<PyDict>() {
            let actor = format!("extras:{default_terminate_code}");
            apply_binary_updates(bin, updates, &actor)?;
            tup.get_item(0)?.extract::<String>()?
        } else {
            let first: String = tup.get_item(0)?.extract()?;
            let msg: String = second.extract()?;
            match first.as_str() {
                "terminate" => dict_msg = Some(msg),
                "error" => return Ok(BinaryExtrasAction::Error(msg)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported binary action tuple tag '{first}' \
                         from {default_terminate_code}"
                    )));
                }
            }
            first
        }
    } else if let Ok(d) = res.cast::<PyDict>() {
        if let Some(updates) = d.get_item("updates")? {
            if let Ok(udict) = updates.cast::<PyDict>() {
                let actor = format!("extras:{default_terminate_code}");
                apply_binary_updates(bin, udict, &actor)?;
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
        if let Some(act) = d.get_item("action")? {
            act.extract::<String>()?
        } else {
            String::from("keep_going")
        }
    } else {
        res.extract::<String>()?
    };

    match action_str.as_str() {
        "keep_going" => Ok(BinaryExtrasAction::KeepGoing),
        "redo" => Ok(BinaryExtrasAction::Redo),
        "retry" => Ok(BinaryExtrasAction::Retry),
        "error" => {
            Ok(BinaryExtrasAction::Error(dict_msg.unwrap_or_else(|| {
                String::from("error returned by binary extras hook")
            })))
        }
        "terminate" => {
            if let Some(msg) = dict_msg {
                eprintln!("{default_terminate_code}: {msg}");
            }
            Ok(BinaryExtrasAction::Terminate(
                default_terminate_code.to_string(),
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "unrecognised action '{other}' returned by \
             {default_terminate_code}"
        ))),
    }
}
/// Builds the general MESA `binary_info` extras snapshot dictionary for a
/// [`PyBinarySystem`] without running a full trace (`#148`, `#231`).
///
/// # Errors
/// Returns [`PyErr`] if Python dictionary construction fails.
#[pyfunction]
#[pyo3(signature = (bin, case_dir = ""))]
pub fn binary_extras_snapshot<'py>(
    py: Python<'py>,
    bin: PyRef<'_, PyBinarySystem>,
    case_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    build_binary_snapshot(py, &bin.inner, case_dir)
}

/// Registers `binary_extras_snapshot` on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(binary_extras_snapshot, m)?)?;
    Ok(())
}
