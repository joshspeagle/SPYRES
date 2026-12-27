// SPDX-License-Identifier: GPL-3.0-or-later
//! `&star_job relax_core` and `relax_initial_core` with their parameters
//! (`#2225`): a core of mass `new_core_mass` grown under the envelope
//! before the run (`star/job/run_star_support.f90:2489-2497`,
//! `star/private/relax.f90:1999-2192`,
//! [`spyres_next_star::relax_core`]). A run from a saved model performs it
//! ([`crate::intake::start::RelaxSurfaceSpec::core`]); the other starts
//! refuse it ([`crate::intake::start`]).

use spyres_schema::ControlValue;

use super::table::Values;
use super::Class;

/// The `&star_job` settings classed here.
pub(crate) const STAR_JOB: &[&str] = &[
    "relax_core",
    "relax_initial_core",
    "new_core_mass",
    "dlg_core_mass_per_step",
    "relax_core_years_for_dt",
    "core_avg_rho",
    "core_avg_eps",
];

fn flag(v: &dyn Values, name: &str) -> Option<bool> {
    match v.get("star_job", name, 1)? {
        ControlValue::Logical(b) => Some(b),
        _ => None,
    }
}

#[allow(clippy::cast_precision_loss)]
fn real(v: &dyn Values, name: &str) -> Option<f64> {
    match v.get("star_job", name, 1)? {
        ControlValue::Float(x) => Some(x),
        ControlValue::Integer(i) => Some(i as f64),
        _ => None,
    }
}

/// Whether the core relax runs: `relax_core`, or `relax_initial_core` (a
/// run here is never a restart).
pub(crate) fn on(v: &dyn Values) -> Option<bool> {
    Some(flag(v, "relax_core")? || flag(v, "relax_initial_core")?)
}

/// The class of `name`; `None` for other names.
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
) -> Option<Class> {
    if group != "star_job" || !STAR_JOB.contains(&name) {
        return None;
    }
    let refused = |why: &str| Class::Refused {
        key: name.to_owned(),
        why: why.to_owned(),
    };
    let Some(on) = on(v) else {
        return Some(refused(
            "relax_core and relax_initial_core must be logical",
        ));
    };
    let numbers = (
        real(v, "new_core_mass"),
        real(v, "dlg_core_mass_per_step"),
        real(v, "relax_core_years_for_dt"),
        real(v, "core_avg_rho"),
        real(v, "core_avg_eps"),
    );
    let (Some(mass), Some(dlg), Some(yrs), Some(rho), Some(eps)) = numbers
    else {
        return Some(refused("a relax_core parameter is not a number"));
    };
    Some(match name {
        _ if !on => Class::AtDefault("a parameter of relax_core, which is off"),
        // MESA returns an error for these (`relax.f90:2023-2027`); a
        // density or step that is not positive gives no core radius or
        // no step.
        _ if mass <= 0.0 => refused("new_core_mass must be positive (relax.f90:2023-2027)"),
        _ if !(rho > 0.0 && yrs > 0.0 && dlg > 0.0) => refused(
            "core_avg_rho, relax_core_years_for_dt and dlg_core_mass_per_step must be positive",
        ),
        _ => Class::Honoured(format!(
            "relax_core to {mass:e} Msun in steps of {dlg} dex, each after a step of {yrs} yr, \
             core density {rho} g/cm^3 and power {eps} erg/g/s: run by star_run from a saved \
             model (run_star_support.f90:2489-2497, relax.f90:1999-2192)"
        )),
    })
}
