// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run range checks for `15M_dynamo`
//! (`star/test_suite/15M_dynamo/src/run_star_extras.f90:87-115`).

use spyres_next_star::consts::{LN10, M_SUN};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    StarHooks,
};

use crate::own_check::{
    enclosed_masses, evaluate_checks, he_core_omega, mass_avg, mass_window,
    safe_log10, total_j, RangeCheck,
};
use crate::CaseValues;

/// Declaration for `15M_dynamo` (`src/run_star_extras.f90`).
pub const DYNAMO_15M_DECL: Declaration = Declaration {
    extras_sha256:
        "20d227f6f05f43eb8ea45ba9d7c08674f9e0d157e6049e2dde47f3f2d224d040",
    controls: &[ControlDecl {
        name: "x_logical_ctrl(1)",
        usage: ControlUse::Hook("enable end-of-run range checks"),
        reads: "src/run_star_extras.f90:87",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementing `15M_dynamo`'s `extras_after_evolve` range checks.
#[derive(Debug, Clone, Copy)]
pub struct Dynamo15M {
    run_checks: bool,
}

impl Dynamo15M {
    /// Builds the hook from `x_logical_ctrl(1)`.
    #[must_use]
    pub fn from_values(values: &dyn CaseValues) -> Self {
        let run_checks = values.value("x_logical_ctrl(1)").is_some_and(|v| {
            let t = v.trim();
            t.eq_ignore_ascii_case(".true.")
                || t.eq_ignore_ascii_case(".t.")
                || t.eq_ignore_ascii_case("t")
        });
        Self { run_checks }
    }
}

impl StarHooks for Dynamo15M {
    fn declaration(&self) -> &Declaration {
        &DYNAMO_15M_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if !self.run_checks {
            // MESA returns here too: the first two parts of the case set no
            // test (`src/run_star_extras.f90:87`), and say so by name.
            let line = "15M_dynamo: x_logical_ctrl(1) = .false.: this part \
                        has no end check, 0 checked";
            eprintln!("{line}");
            return Ok(Some(Ending {
                values: vec![("checked", 0.0)],
                lines: vec![line.to_owned()],
                verdict: CheckVerdict::None,
            }));
        }
        let s = view.state;
        let nz = s.n_zones();
        let m_g = enclosed_masses(s);
        let star_mass = view.report.mstar() / M_SUN;
        let he_core = view.report.he_core_mass().unwrap_or(f64::NAN);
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
                name: "star_mass",
                value: star_mass,
                low: 12.5,
                high: 14.5,
            },
            RangeCheck {
                name: "log_total_angular_momentum",
                value: safe_log10(j_tot),
                low: 50.0,
                high: 53.0,
            },
            RangeCheck {
                name: "log_center_omega",
                value: safe_log10(omega_c),
                low: -6.0,
                high: -2.0,
            },
            RangeCheck {
                name: "he_core_mass",
                value: he_core,
                low: 2.0,
                high: 5.0,
            },
            RangeCheck {
                name: "log_surface_j_rot",
                value: safe_log10(j_1),
                low: 17.0,
                high: 19.0,
            },
            RangeCheck {
                name: "surface_v_rot",
                value: v_1,
                low: 0.01,
                high: 0.6,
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
        let d_es = view.end_diags.and_then(|d| d.d_es.as_deref());
        let d_st = view.end_diags.and_then(|d| d.d_st.as_deref());
        let nu_st = view.end_diags.and_then(|d| d.nu_st.as_deref());
        if let Some((ks, kc)) = mass_window(&m_g, 3.0, 3.4) {
            let log_t = mass_avg(&s.ln_t, &s.dm, ks, kc) / LN10;
            let log_rho = mass_avg(&s.ln_rho, &s.dm, ks, kc) / LN10;
            let j_avg = s
                .j_rot
                .as_deref()
                .map_or(f64::NAN, |j| mass_avg(j, &s.dm, ks, kc));
            checks.push(RangeCheck {
                name: "avg_logT_3.0_3.4",
                value: log_t,
                low: 7.2,
                high: 8.1,
            });
            checks.push(RangeCheck {
                name: "avg_logRho_3.0_3.4",
                value: log_rho,
                low: 1.0,
                high: 3.0,
            });
            checks.push(RangeCheck {
                name: "avg_log_j_rot_3.0_3.4",
                value: safe_log10(j_avg),
                low: 14.5,
                high: 15.5,
            });
            match d_es {
                Some(v) if kc < v.len() => checks.push(RangeCheck {
                    name: "avg_D_ES_3.0_3.4",
                    value: safe_log10(mass_avg(v, &s.dm, ks, kc)),
                    low: 1.0,
                    high: 5.0,
                }),
                _ => missing.push("avg_D_ES"),
            }
            match d_st {
                Some(v) if kc < v.len() => checks.push(RangeCheck {
                    name: "avg_D_ST_3.0_3.4",
                    value: safe_log10(mass_avg(v, &s.dm, ks, kc)),
                    low: 0.12,
                    high: 12.0,
                }),
                _ => missing.push("avg_D_ST"),
            }
            match nu_st {
                Some(v) if kc < v.len() => checks.push(RangeCheck {
                    name: "avg_nu_ST_3.0_3.4",
                    value: safe_log10(mass_avg(v, &s.dm, ks, kc)),
                    low: 8.0,
                    high: 12.0,
                }),
                _ => missing.push("avg_nu_ST"),
            }
        } else {
            missing.push("avg_window_3.0_3.4");
        }
        Ok(Some(evaluate_checks("15M_dynamo", &checks, &missing)?))
    }
}
