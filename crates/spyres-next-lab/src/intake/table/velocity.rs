// SPDX-License-Identifier: GPL-3.0-or-later
//! The controls of MESA's face velocities (`v_flag`, `#2225`), with the
//! engine's eliminated velocities ([`spyres_next_star::velocity`]).

use spyres_next_star::recipe::StarConfig;

use super::{flag, real, refused, Values};
use crate::intake::Class;

/// MESA's regions where `v` is forced to zero
/// (`star/private/hydro_momentum.f90:561-575`) and the momentum row's
/// low-temperature acceleration (`:403-419`), with their defaults
/// (`controls.defaults:8132-8166`: `1d99`, `-1d99`, `-1d99`), which force
/// nothing.
const FORCE_ZERO: &[&str] = &[
    "velocity_q_upper_bound",
    "velocity_tau_lower_bound",
    "velocity_logt_lower_bound",
];

/// Convection cut-offs on the start velocity
/// (`star/private/turb_info.f90:165-205`), off at their defaults.
const CONVECTION_CUTS: &[&str] = &[
    "max_v_for_convection",
    "max_v_div_cs_for_convection",
    "max_q_for_convection_with_hydro_on",
];

/// The class of a velocity control, or `None` for any other control.
/// `star_job`'s `change_v_flag`, `change_initial_v_flag` and `new_v_flag`
/// set [`StarConfig::v_flag`], which the run applies to the start state.
pub(super) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let on = |g: &str, n: &str| flag(v.get(g, n, 1)) == Some(true);
    match (group, name) {
        (
            "star_job",
            "change_v_flag" | "change_initial_v_flag" | "new_v_flag",
        ) => {
            let asked = on("star_job", "change_v_flag")
                || on("star_job", "change_initial_v_flag");
            if !asked {
                return Some(if name == "new_v_flag" {
                    Class::Inert("read only with change_v_flag or change_initial_v_flag, both off (run_star_support.f90)")
                } else {
                    Class::Honoured("no change of v_flag".to_owned())
                });
            }
            let want = on("star_job", "new_v_flag");
            cfg.v_flag = Some(want);
            Some(Class::Honoured(format!(
                "v_flag {want}: {} (star/private/set_flags.f90, set_v_flag)",
                if want {
                    "a start state without face velocities gets v = 0"
                } else {
                    "the start state's face velocities are dropped"
                }
            )))
        }
        ("controls", n) if FORCE_ZERO.contains(&n) => {
            Some(if v.at_default(group, n, 1) {
                Class::Honoured(
                    "at its default: MESA forces v = 0 nowhere (hydro_momentum.f90:403-419, 561-575)"
                        .to_owned(),
                )
            } else {
                refused(
                    n,
                    "the regions where MESA forces v = 0 are not implemented",
                )
            })
        }
        ("controls", "max_dt_yrs_for_velocity_logt_lower_bound") => {
            Some(if v.at_default(group, "velocity_logt_lower_bound", 1) {
                Class::Inert("acts only with velocity_logT_lower_bound, at its default (hydro_momentum.f90:565-567)")
            } else {
                refused(
                    name,
                    "the regions where MESA forces v = 0 are not implemented",
                )
            })
        }
        ("controls", "include_v_in_correction_limits") => {
            Some(if flag(v.get(group, name, 1)) == Some(false) {
                refused(
                    name,
                    "the eliminated velocity always counts in the Newton norm",
                )
            } else {
                Class::Honoured(
                    "the eliminated velocity's correction counts in the Newton norm (solver_support.f90:358-361)"
                        .to_owned(),
                )
            })
        }
        ("controls", n) if CONVECTION_CUTS.contains(&n) => {
            Some(if v.at_default(group, n, 1) {
                Class::Honoured(
                    "at its default: no convection cut on the start velocity (turb_info.f90:181-195)"
                        .to_owned(),
                )
            } else {
                refused(
                    n,
                    "convection cuts on the start velocity are not implemented",
                )
            })
        }
        ("controls", "no_mlt_below_shock") => {
            Some(if flag(v.get(group, name, 1)) == Some(false) {
                Class::Honoured(
                    "off: no shock test (turb_info.f90:165-178)".to_owned(),
                )
            } else {
                refused(
                    name,
                    "the shock test of the convection is not implemented",
                )
            })
        }
        ("controls", "drag_coefficient") => {
            let Some(val) = real(v.get(group, name, 1)) else {
                return Some(refused(name, "drag_coefficient must be numeric"));
            };
            if !val.is_finite() || val < 0.0 {
                return Some(refused(
                    name,
                    "drag_coefficient must be finite and >= 0",
                ));
            }
            cfg.drag_coefficient = val;
            Some(if val > 0.0 {
                Class::Honoured(format!(
                    "face-velocity drag_coefficient = {val} \
                     (hydro_momentum.f90:424-428, hydro_energy.f90:281-304)"
                ))
            } else {
                Class::Inert(
                    "acts only when positive (hydro_energy.f90:285, 294)",
                )
            })
        }
        ("controls", "min_q_for_drag") => {
            let Some(val) = real(v.get(group, name, 1)) else {
                return Some(refused(name, "min_q_for_drag must be numeric"));
            };
            if !val.is_finite() {
                return Some(refused(name, "min_q_for_drag must be finite"));
            }
            cfg.min_q_for_drag = val;
            let drag = real(v.get(group, "drag_coefficient", 1)).unwrap_or(0.0);
            Some(if drag > 0.0 {
                Class::Honoured(format!(
                    "face-velocity drag active above q = {val} \
                     (hydro_momentum.f90:424-428, hydro_energy.f90:284, 293)"
                ))
            } else {
                Class::Inert(
                    "acts only with drag_coefficient > 0 \
                     (hydro_momentum.f90:424-428)",
                )
            })
        }
        ("controls", "use_drag_energy") => {
            let Some(use_e) = flag(v.get(group, name, 1)) else {
                return Some(refused(name, "use_drag_energy must be logical"));
            };
            cfg.use_drag_energy = use_e;
            let drag = real(v.get(group, "drag_coefficient", 1)).unwrap_or(0.0);
            Some(if drag > 0.0 {
                Class::Honoured(format!(
                    "drag work heating {use_e} (hydro_energy.f90:281-304)"
                ))
            } else {
                Class::Inert(
                    "acts only with drag_coefficient > 0 \
                     (hydro_momentum.f90:424-428)",
                )
            })
        }
        _ => None,
    }
}
