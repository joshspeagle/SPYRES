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
const FORCE_ZERO: &[&str] =
    &["velocity_q_upper_bound", "velocity_tau_lower_bound"];

/// Convection cut-offs on the start velocity
/// (`star/private/turb_info.f90:165-205`). Only `max_abs_du_div_cs_for_convection`
/// is active at its default (`0.03`, `controls.defaults:3529`).
const CONVECTION_CUTS: &[&str] = &[
    "max_v_for_convection",
    "max_v_div_cs_for_convection",
    "max_q_for_convection_with_hydro_on",
    "max_abs_du_div_cs_for_convection",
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
    // MESA's cell velocities (`u_flag`), asked by the part.
    let u_asked = on("star_job", "change_u_flag")
        || on("star_job", "change_initial_u_flag");
    let u_on = (u_asked && on("star_job", "new_u_flag"))
        || (!u_asked && v.start_has_u());
    match (group, name) {
        (
            "star_job",
            "change_u_flag" | "change_initial_u_flag" | "new_u_flag",
        ) => {
            if !u_asked {
                return Some(if name == "new_u_flag" {
                    Class::Inert("read only with change_u_flag or change_initial_u_flag, both off (run_star_support.f90:2058-2059)")
                } else {
                    Class::Honoured("no change of u_flag".to_owned())
                });
            }
            cfg.u_flag = Some(u_on);
            Some(Class::Honoured(format!(
                "u_flag {u_on}: {} (star/private/set_flags.f90:122-219, set_u_flag)",
                if u_on {
                    "cell velocities u from the face velocities, or 0, and the HLLC hydrodynamics (hydro_riemann.f90)"
                } else {
                    "the start state's cell velocities are dropped"
                }
            )))
        }
        ("controls", "use_compression_outer_bc") if u_on => {
            let want = on(group, name);
            cfg.riemann.compression_bc = want;
            let alt_bc = on("controls", "use_momentum_outer_bc")
                || on("controls", "use_fixed_vsurf_outer_bc");
            Some(if want {
                Class::Honoured(
                    "the momentum row of cell 1 is the compression boundary (hydro_eqns.f90:1084-1100)"
                        .to_owned(),
                )
            } else if alt_bc {
                Class::Honoured(
                    "off; surface momentum row uses momentum or fixed_vsurf outer BC (hydro_eqns.f90:1076-1122)"
                        .to_owned(),
                )
            } else {
                refused(
                    name,
                    "with u_flag enable use_compression_outer_bc, use_momentum_outer_bc, or use_fixed_vsurf_outer_bc (#2225)",
                )
            })
        }
        ("controls", "use_dprad_dm_form_of_t_gradient_eqn") if u_on => {
            let want = on(group, name);
            cfg.riemann.dprad_form = want;
            Some(if want {
                Class::Honoured(
                    "temperature row dPrad/dm = -dm_bar kap_face L_rad / (c A^2) (hydro_temperature.f90:43-155)"
                        .to_owned(),
                )
            } else {
                refused(
                    name,
                    "with u_flag only the dPrad/dm temperature row is provided (#2225)",
                )
            })
        }
        ("controls", "min_kap_for_dprad_dm_eqn") if u_on => {
            let k = real(v.get(group, name, 1))?;
            cfg.riemann.min_kap_for_dprad = k;
            Some(Class::Honoured(format!(
                "floor {k:e} cm^2/g on the face opacity of the dPrad/dm row (hydro_temperature.f90:96-97)"
            )))
        }
        ("controls", "use_flux_limiting_with_dprad_dm_form") if u_on => {
            Some(if on(group, name) {
                refused(
                    name,
                    "flux limiting in the dPrad/dm row is not implemented",
                )
            } else {
                Class::Honoured(
                    "off: no flux limiting (hydro_temperature.f90:107-114)"
                        .to_owned(),
                )
            })
        }
        ("controls", "velocity_logt_lower_bound") if u_on => {
            let b = real(v.get(group, name, 1))?;
            cfg.riemann.velocity_log_t_lower_bound = b;
            Some(Class::Honoured(format!(
                "the radius row forces u = 0 where the start log T < {b} (hydro_momentum.f90:561-575)"
            )))
        }
        ("controls", "max_dt_yrs_for_velocity_logt_lower_bound") if u_on => {
            let y = real(v.get(group, name, 1))?;
            cfg.riemann.max_dt_yrs_for_velocity_log_t_lower_bound = y;
            Some(Class::Honoured(format!(
                "velocity_logT_lower_bound acts while dt < {y:e} yr (hydro_momentum.f90:563-564)"
            )))
        }
        ("controls", "include_u_in_correction_limits") => {
            Some(if flag(v.get(group, name, 1)) == Some(false) {
                refused(
                    name,
                    "the correction of u always counts in the Newton norm",
                )
            } else {
                Class::Honoured(
                    "the correction of u counts in the Newton norm (solver_support.f90:352-356)"
                        .to_owned(),
                )
            })
        }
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
        ("controls", "velocity_logt_lower_bound") => {
            let Some(val) = real(v.get(group, name, 1)) else {
                return Some(refused(name, "expected a finite real number"));
            };
            if !val.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            cfg.velocity_bounds.logt_lower_bound = val;
            Some(Class::Honoured(format!(
                "forces v = 0 where lnT_start/ln10 < {val:e} and dt < secyer * max_dt_yrs_for_velocity_logT_lower_bound (hydro_momentum.f90:561-575)"
            )))
        }
        ("controls", "max_dt_yrs_for_velocity_logt_lower_bound") => {
            let Some(val) = real(v.get(group, name, 1)) else {
                return Some(refused(name, "expected a finite real number"));
            };
            if !val.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            cfg.velocity_bounds.max_dt_yrs_for_logt_lower_bound = val;
            Some(if v.at_default(group, "velocity_logt_lower_bound", 1) {
                Class::Inert("acts only with velocity_logT_lower_bound, at its default (hydro_momentum.f90:565-567)")
            } else {
                Class::Honoured(format!(
                    "forces v = 0 when velocity_logT_lower_bound applies and dt < {val:e} yr (hydro_momentum.f90:561-575)"
                ))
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
            if n == "max_abs_du_div_cs_for_convection" {
                if v.at_default(group, n, 1) {
                    return Some(Class::Honoured(
                        "at its default 0.03: passed to riemann::cut_convection (turb_info.f90:196-205)"
                            .to_owned(),
                    ));
                }
                let Some(val) = real(v.get(group, n, 1)) else {
                    return Some(refused(n, "expected a finite real number"));
                };
                if !val.is_finite() {
                    return Some(refused(n, "must be finite"));
                }
                cfg.riemann.conv_cuts.max_abs_du_div_cs = val;
                return Some(Class::Honoured(format!(
                    "{n} = {val:e} passed to riemann::cut_convection (turb_info.f90:196-205)"
                )));
            }
            if v.at_default(group, n, 1) {
                return Some(Class::Honoured(
                    "at its default: no convection cut on the start velocity (turb_info.f90:181-195)"
                        .to_owned(),
                ));
            }
            let Some(val) = real(v.get(group, n, 1)) else {
                return Some(refused(n, "expected a finite real number"));
            };
            if !val.is_finite() {
                return Some(refused(n, "must be finite"));
            }
            match n {
                "max_v_for_convection" => cfg.riemann.conv_cuts.max_v_kms = val,
                "max_v_div_cs_for_convection" => {
                    cfg.riemann.conv_cuts.max_v_div_cs = val;
                }
                _ => cfg.riemann.conv_cuts.max_q = val,
            }
            Some(Class::Honoured(format!(
                "{n} = {val:e} passed to riemann::cut_convection (turb_info.f90:181-208)"
            )))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intake::receipt_coverage;

    struct StubValues {
        at_def: bool,
        val: f64,
    }

    impl Values for StubValues {
        fn get(
            &self,
            _group: &str,
            _name: &str,
            _i: usize,
        ) -> Option<spyres_schema::ControlValue> {
            Some(spyres_schema::ControlValue::Float(self.val))
        }
        fn at_default(&self, _group: &str, _name: &str, _i: usize) -> bool {
            self.at_def
        }
        fn set_elements(&self, _group: &str, _name: &str) -> Vec<usize> {
            Vec::new()
        }
        fn start_has_u(&self) -> bool {
            true
        }
    }

    #[test]
    fn max_abs_du_div_cs_defaults_003_overrides_and_receipts() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert_eq!(cfg.riemann.conv_cuts.max_abs_du_div_cs, 0.03);
        let def_v = StubValues {
            at_def: true,
            val: 0.03,
        };
        let cls_def = classify(
            "controls",
            "max_abs_du_div_cs_for_convection",
            &def_v,
            &mut cfg,
        );
        assert!(matches!(cls_def, Some(Class::Honoured(_))));
        assert_eq!(cfg.riemann.conv_cuts.max_abs_du_div_cs, 0.03);

        let ov_v = StubValues {
            at_def: false,
            val: 0.05,
        };
        let cls_ov = classify(
            "controls",
            "max_abs_du_div_cs_for_convection",
            &ov_v,
            &mut cfg,
        );
        assert!(matches!(cls_ov, Some(Class::Honoured(_))));
        assert_eq!(cfg.riemann.conv_cuts.max_abs_du_div_cs, 0.05);
        assert!(receipt_coverage::is_receipted(
            "controls",
            "max_abs_du_div_cs_for_convection"
        ));
    }
}
