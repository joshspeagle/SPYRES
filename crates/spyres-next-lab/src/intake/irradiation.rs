// SPDX-License-Identifier: GPL-3.0-or-later
//! The irradiation settings (`#2225`): `&controls irradiation_flux` and
//! `column_depth_for_irradiation`, MESA's heating of the outer column
//! ([`spyres_next_star::irradiation`]), and `&star_job
//! relax_initial_irradiation` with its parameters, which move them to new
//! values before the run (`star/job/run_star_support.f90:2557-2566`,
//! `star/private/relax.f90:1743-1873`).
//!
//! The run's irradiation is the one after the relax: MESA sets the new
//! values on the relax's last model and keeps them (`relax.f90:1850-1851`).
//! A run from a saved model performs the relax itself
//! ([`crate::intake::start::RelaxSurfaceSpec`]); a run from a capture
//! starts after it. `relax_irradiation` (also on a restart) and
//! `set_irradiation`/`set_initial_irradiation` are left to the other rules
//! (refused when set).

use spyres_next_star::irradiation::Irradiation;
use spyres_next_star::recipe::StarConfig;

use spyres_schema::ControlValue;

use super::table::Values;
use super::Class;

/// The `&controls` settings classed here.
pub(crate) const CONTROLS: &[&str] =
    &["irradiation_flux", "column_depth_for_irradiation"];

/// The `&star_job` settings classed here.
pub(crate) const STAR_JOB: &[&str] = &[
    "relax_initial_irradiation",
    "relax_to_this_irrad_flux",
    "irrad_col_depth",
    "relax_irradiation_min_steps",
    "relax_irradiation_max_yrs_dt",
];

#[allow(clippy::cast_precision_loss)]
fn real(v: &dyn Values, group: &str, name: &str) -> Option<f64> {
    match v.get(group, name, 1)? {
        ControlValue::Float(x) => Some(x),
        ControlValue::Integer(i) => Some(i as f64),
        _ => None,
    }
}

fn flag(v: &dyn Values, group: &str, name: &str) -> Option<bool> {
    match v.get(group, name, 1)? {
        ControlValue::Logical(b) => Some(b),
        _ => None,
    }
}

/// The irradiation of `&controls` (before any relax).
fn of_controls(v: &dyn Values) -> Option<Irradiation> {
    Some(Irradiation {
        flux: real(v, "controls", "irradiation_flux")?,
        column_depth: real(v, "controls", "column_depth_for_irradiation")?,
    })
}

/// The relax's target, when `relax_initial_irradiation` is on.
fn relax_target(v: &dyn Values) -> Option<Option<Irradiation>> {
    if !flag(v, "star_job", "relax_initial_irradiation")? {
        return Some(None);
    }
    Some(Some(Irradiation {
        flux: real(v, "star_job", "relax_to_this_irrad_flux")?,
        column_depth: real(v, "star_job", "irrad_col_depth")?,
    }))
}

/// The class of `name`, setting `cfg.irradiation` to the run's
/// irradiation; `None` for other names.
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let ours = (group == "controls" && CONTROLS.contains(&name))
        || (group == "star_job" && STAR_JOB.contains(&name));
    if !ours {
        return None;
    }
    let refused = |why: &str| Class::Refused {
        key: name.to_owned(),
        why: why.to_owned(),
    };
    let (Some(before), Some(target)) = (of_controls(v), relax_target(v)) else {
        return Some(refused("an irradiation setting is not a number"));
    };
    // With a column depth that is not positive MESA heats nothing (the
    // heated fraction is not above the surface's, `star_utils.f90:1855-1857`),
    // as [`Irradiation::heat`] does.
    let run = target.unwrap_or(before);
    cfg.irradiation = run;
    Some(match (group, target) {
        ("controls", None) if !run.is_on() => {
            Class::AtDefault("acts only when nonzero (hydro_vars.f90:259)")
        }
        ("controls", None) => Class::Honoured(format!(
            "irradiation flux {:e} erg/cm^2/s into the outer {:e} g/cm^2 \
             (star_utils.f90:1849-1866, hydro_energy.f90:306)",
            run.flux, run.column_depth
        )),
        ("controls", Some(_)) => Class::Honoured(
            "the irradiation before relax_initial_irradiation, which \
             replaces it for the run (relax.f90:1850-1851)"
                .to_owned(),
        ),
        (_, None) => Class::AtDefault(
            "a parameter of relax_initial_irradiation, which is off",
        ),
        (_, Some(t)) => {
            let steps = real(v, "star_job", "relax_irradiation_min_steps");
            match steps {
                Some(n) if n >= 1.0 => Class::Honoured(format!(
                    "relax_initial_irradiation to flux {:e}, column depth \
                     {:e} over {n} models: run by star_run from a saved \
                     model, before the capture otherwise \
                     (run_star_support.f90:2557-2566, relax.f90:1743-1873)",
                    t.flux, t.column_depth
                )),
                _ => refused(
                    "relax_irradiation_min_steps < 1: MESA divides by it \
                     (relax.f90:1842)",
                ),
            }
        }
    })
}
