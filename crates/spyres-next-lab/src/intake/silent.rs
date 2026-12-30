// SPDX-License-Identifier: GPL-3.0-or-later
//! Settings that the allowed cases write at MESA's default value and that
//! the table had no reason for (`#2225`, the silent settings). Each gets
//! the class of what MESA does with it in the case:
//!
//! - `calculate_Brunt_B`: MESA forms the Brunt composition term `B` and,
//!   with the Ledoux criterion, uses it as the criterion's composition
//!   term (`star/private/hydro_vars.f90:1079-1090`). The engine forms `B`
//!   for the Ledoux criterion (`spyres_next_star::ledoux`). Off with the
//!   Ledoux criterion, MESA's criterion has no composition term, which
//!   the engine does not do.
//! - `calculate_Brunt_N2 = .false.`: MESA leaves `brunt_N2` NaN
//!   (`star/private/brunt.f90:128-131`); it is read only by output (the
//!   `delta_Pg` history columns, `history.f90:2753-2777`, and the brunt
//!   profile columns) and by `overshoot_brunt_B_max > 0`
//!   (`overshoot.f90:198-202`), left to the other rules when set.
//! - `gradT_excess_f1`: read only when `gradT_excess_alpha > 0`
//!   (`turb_info.f90:369-370`), which stays zero while
//!   `okay_to_reduce_gradT_excess` is off (`turb_info.f90:422-423`).
//! - `D_DSI_factor`: a factor on a rotational mixing coefficient; zero adds
//!   nothing (`mix_info.f90:1628`, `rotation_mix_info.f90:114, 268`).
//! - `D_omega_mixing_rate`, `D_omega_mixing_across_convection_boundary`:
//!   read only in the mixing of `omega` (`rotation_mix_info.f90:308-360`),
//!   which needs rotation; with rotation on they are left to the rotation
//!   rules.
//! - `superad_reduction_*` at their defaults: read only under
//!   `use_superad_reduction` (`turb_support.f90:346, 381, 448-453`); set
//!   away from their defaults they are classed by the output-only rules.
//! - `xa_scale`: the scale of composition corrections in MESA's coupled
//!   Newton solve (`solver_support.f90:66`); composition is not an unknown
//!   of the engine's structure solve.

use spyres_schema::ControlValue;

use super::table::Values;
use super::Class;

/// The settings classed here.
pub(crate) const KEYS: &[&str] = &[
    "calculate_brunt_b",
    "calculate_brunt_n2",
    "gamma1_limit_max_q",
    "gradt_excess_f1",
    "d_dsi_factor",
    "d_omega_mixing_rate",
    "d_omega_mixing_across_convection_boundary",
    "superad_reduction_gamma_limit",
    "superad_reduction_gamma_limit_scale",
    "superad_reduction_gamma_inv_scale",
    "superad_reduction_diff_grads_limit",
    "superad_reduction_limit",
    "xa_scale",
];

fn flag(v: &dyn Values, name: &str) -> Option<bool> {
    match v.get("controls", name, 1)? {
        ControlValue::Logical(b) => Some(b),
        _ => None,
    }
}

#[allow(clippy::cast_precision_loss)]
fn real(v: &dyn Values, name: &str) -> Option<f64> {
    match v.get("controls", name, 1)? {
        ControlValue::Float(x) => Some(x),
        ControlValue::Integer(i) => Some(i as f64),
        _ => None,
    }
}

/// The class of `name`, or `None` to leave it to the other rules.
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
) -> Option<Class> {
    if group != "controls" || !KEYS.contains(&name) {
        return None;
    }
    let at_default = v.at_default(group, name, 1);
    match name {
        "calculate_brunt_b" => {
            let ledoux = flag(v, "use_ledoux_criterion")?;
            Some(match (flag(v, name)?, ledoux) {
                (true, true) => Class::Honoured(
                    "the Ledoux criterion's composition term B, which the \
                     engine forms (hydro_vars.f90:1079-1090)"
                        .to_owned(),
                ),
                (false, true) => Class::Refused {
                    key: name.to_owned(),
                    why: "without B MESA's Ledoux criterion has no \
                          composition term (hydro_vars.f90:1087); the \
                          engine always forms it"
                        .to_owned(),
                },
                (_, false) => Class::AtDefault(
                    "with the Schwarzschild criterion B feeds only \
                     overshoot_brunt_B_max (off at 0, overshoot.f90:198), \
                     phase separation (off, phase_separation.f90:375) and \
                     output",
                ),
            })
        }
        "calculate_brunt_n2" => (!flag(v, name)?
            && real(v, "overshoot_brunt_b_max")? <= 0.0)
            .then(|| {
                Class::Honoured(
                    "brunt_N2 left NaN, read only by output columns the \
                     run does not write and by overshoot_brunt_B_max, \
                     which is off (brunt.f90:128-131, history.f90:2753-2777, \
                     overshoot.f90:198)"
                        .to_owned(),
                )
            }),
        "gamma1_limit_max_q" => (real(v, "gamma1_limit").unwrap_or(-1.0)
            <= 0.0)
            .then_some(Class::AtDefault(
                "only bounds set_min_gamma1 (report.f90:42); \
                     gamma1_limit is off",
            )),
        "gradt_excess_f1" => (flag(v, "okay_to_reduce_gradt_excess")
            == Some(false))
        .then_some(Class::AtDefault(
            "read only with gradT_excess_alpha > 0, which stays 0 while \
             okay_to_reduce_gradT_excess is off (turb_info.f90:369-370, \
             422-423)",
        )),
        "d_dsi_factor" => (real(v, name)? == 0.0).then_some(Class::AtDefault(
            "a rotational mixing factor; 0 adds nothing (mix_info.f90:1628, \
             rotation_mix_info.f90:114, 268)",
        )),
        "d_omega_mixing_rate" | "d_omega_mixing_across_convection_boundary" => {
            super::rotation::triggers(v)
                .is_empty()
                .then_some(Class::AtDefault(
                    "read only in the mixing of omega, which needs rotation \
                     (rotation_mix_info.f90:308-360); nothing in the case \
                     turns rotation on",
                ))
        }
        n if n.starts_with("superad_reduction_") => (at_default
            && flag(v, "use_superad_reduction") == Some(false))
        .then_some(Class::AtDefault(
            "read only under use_superad_reduction, which is off \
             (turb_support.f90:346, 381, 448-453)",
        )),
        "xa_scale" => Some(Class::Shortcut(
            "the scale of composition corrections in MESA's coupled Newton \
             solve (solver_support.f90:66); composition is not an unknown \
             of the engine's structure solve"
                .to_owned(),
        )),
        _ => None,
    }
}
