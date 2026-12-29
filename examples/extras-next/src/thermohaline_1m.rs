// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run range checks for `1M_thermohaline`
//! (`star/test_suite/1M_thermohaline/src/run_star_extras.f90:85-113`).

use spyres_next_star::consts::LN10;
use spyres_next_star::hooks::{Declaration, EndView, Ending, StarHooks};

use crate::own_check::{
    enclosed_masses, evaluate_checks, he_core_omega, mass_avg, mass_window,
    safe_log10, total_j, RangeCheck,
};

/// Declaration for `1M_thermohaline` (`src/run_star_extras.f90`).
pub const THERMOHALINE_1M_DECL: Declaration = Declaration {
    extras_sha256:
        "802f2db82b0e2ceb111df5966c5160a2a621f7847ced58a56439697f6cf19b36",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementing `1M_thermohaline`'s `extras_after_evolve` range checks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Thermohaline1M;

impl StarHooks for Thermohaline1M {
    fn declaration(&self) -> &Declaration {
        &THERMOHALINE_1M_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let s = view.state;
        let nz = s.n_zones();
        let m_g = enclosed_masses(s);
        let j_tot = total_j(s).unwrap_or(f64::NAN);
        let omega_c = if nz > 0 {
            s.omega(nz - 1, s.ln_r[nz - 1].exp()).unwrap_or(f64::NAN)
        } else {
            f64::NAN
        };
        let omega_he = he_core_omega(s, view.species);
        let omega_1 = if nz > 0 {
            s.omega(0, s.ln_r[0].exp()).unwrap_or(f64::NAN)
        } else {
            f64::NAN
        };
        let j_1 = s
            .j_rot
            .as_ref()
            .and_then(|j| j.first().copied())
            .unwrap_or(f64::NAN);
        let v_1 = if nz > 0 {
            omega_1 * s.ln_r[0].exp() * 1.0e-5
        } else {
            f64::NAN
        };
        let mut missing = Vec::new();
        let mut checks = vec![
            RangeCheck {
                name: "log_total_angular_momentum",
                value: safe_log10(j_tot),
                low: 45.0,
                high: 55.0,
            },
            RangeCheck {
                name: "log_center_omega",
                value: safe_log10(omega_c),
                low: -4.0,
                high: -2.0,
            },
            RangeCheck {
                name: "log_surface_j_rot",
                value: safe_log10(j_1),
                low: 5.0,
                high: 25.0,
            },
            RangeCheck {
                name: "surface_v_rot",
                value: v_1,
                low: 0.0,
                high: 1.0,
            },
        ];
        if let Some(w_he) = omega_he {
            checks.push(RangeCheck {
                name: "log_he_core_omega",
                value: safe_log10(w_he),
                low: -6.0,
                high: -3.0,
            });
        } else {
            missing.push("log_he_core_omega");
        }
        let d_st = view.end_diags.and_then(|d| d.d_st.as_deref());
        let nu_st = view.end_diags.and_then(|d| d.nu_st.as_deref());
        if let Some((ks, kc)) = mass_window(&m_g, 0.24, 0.25) {
            let log_t = mass_avg(&s.ln_t, &s.dm, ks, kc) / LN10;
            let log_rho = mass_avg(&s.ln_rho, &s.dm, ks, kc) / LN10;
            let j_avg = s
                .j_rot
                .as_deref()
                .map_or(f64::NAN, |j| mass_avg(j, &s.dm, ks, kc));
            checks.push(RangeCheck {
                name: "avg_logT_0.24_0.25",
                value: log_t,
                low: 7.0,
                high: 7.5,
            });
            checks.push(RangeCheck {
                name: "avg_logRho_0.24_0.25",
                value: log_rho,
                low: 0.5,
                high: 2.0,
            });
            checks.push(RangeCheck {
                name: "avg_log_j_rot_0.24_0.25",
                value: safe_log10(j_avg),
                low: 10.0,
                high: 20.0,
            });
            match d_st {
                Some(v) if kc < v.len() => checks.push(RangeCheck {
                    name: "avg_D_ST_0.24_0.25",
                    value: safe_log10(mass_avg(v, &s.dm, ks, kc)),
                    low: 1.0,
                    high: 8.0,
                }),
                _ => missing.push("avg_D_ST"),
            }
            match nu_st {
                Some(v) if kc < v.len() => checks.push(RangeCheck {
                    name: "avg_nu_ST_0.24_0.25",
                    value: safe_log10(mass_avg(v, &s.dm, ks, kc)),
                    low: 4.0,
                    high: 9.0,
                }),
                _ => missing.push("avg_nu_ST"),
            }
        } else {
            missing.push("avg_window_0.24_0.25");
        }
        Ok(Some(evaluate_checks("1M_thermohaline", &checks, &missing)?))
    }
}
