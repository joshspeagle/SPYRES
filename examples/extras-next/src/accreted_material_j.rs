// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for MESA `26.4.1` `star/test_suite/accreted_material_j`
//! (`src/run_star_extras.f90`):
//! - `other_adjust_mdot => accretor_adjust_mdot`: sets
//!   `accreted_material_j = x_ctrl(1) * sqrt(cgrav * M * R_phot)` and adds
//!   `10^x_ctrl(2) Msun/yr` to `mstar_dot`.
//! - `extras_check_model`: verifies `(j_acc * dm - dJ) / (j_acc * dm)` stays
//!   within `1e-5` whenever `j_acc * dm > 1e-5 * J_total`, and tracks sign
//!   switches from accretion to mass loss (and vice versa).
//! - `extras_after_evolve`: fails if zero accreting steps were checked;
//!   prints every checked summary and compares final `log_total_angular_momentum`
//!   against MESA's stored reference history as info.

use std::sync::{Arc, Mutex};

use spyres_next_star::consts::{M_SUN, R_SUN, YEAR};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, OtherAdjustMdotOut, OtherAdjustMdotRule, OtherAdjustMdotView,
    OtherDecl, OtherUse, StarHooks, StepAction,
};
use spyres_next_star::rotation::total_angular_momentum;

use crate::CaseValues;

const SHA256: &str =
    "e3de61dd08fb298eef6f3311282402d4696b466b483800ced287461a76b15300";

const DECL: Declaration = Declaration {
    extras_sha256: SHA256,
    controls: &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("other_adjust_mdot"),
            reads: "src/run_star_extras.f90:69",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("other_adjust_mdot"),
            reads: "src/run_star_extras.f90:72",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_adjust_mdot",
        usage: OtherUse::Hook("other_adjust_mdot"),
        reads: "src/run_star_extras.f90:48, 63-74",
    }],
    not_written: &[],
};

/// MESA `26.4.1` stored reference final values (`history.data`, model 452).
const MESA_REF_LOG_J: f64 = 52.676_812_841_371_8;
const MESA_REF_MASS_MSUN: f64 = 25.000_746_544_576_533;
const MESA_REF_AGE_YR: f64 = 5_000.746_544_576_547;

/// Computes `accreted_material_j` and adjusted `mstar_dot` matching
/// `accretor_adjust_mdot` (`src/run_star_extras.f90:63-74`).
#[must_use]
pub fn accretor_adjust_mdot(
    mstar_g: f64,
    photosphere_r_rsun: f64,
    cgrav: f64,
    mstar_dot: f64,
    f_kep: f64,
    log_mdot_msun_yr: f64,
) -> OtherAdjustMdotOut {
    let r_cm = photosphere_r_rsun * R_SUN;
    let j_acc = f_kep * (cgrav * mstar_g * r_cm).sqrt();
    let mdot = mstar_dot + 10.0_f64.powf(log_mdot_msun_yr) * M_SUN / YEAR;
    OtherAdjustMdotOut {
        mstar_dot: mdot,
        accreted_material_j: j_acc,
    }
}

/// Checks one accreting step's angular-momentum balance
/// (`src/run_star_extras.f90:119-128`).
///
/// Returns `Ok(Some(am_error))` when checked, `Ok(None)` when skipped
/// (`expected_dj <= 1e-5 * j_cur`), or `Err` when `|am_error| > 1e-5`.
///
/// # Errors
/// When the relative angular-momentum error exceeds `1e-5` on a significant
/// accretion step.
pub fn check_accreted_j_step(
    j_acc: f64,
    dm_g: f64,
    j_prev: f64,
    j_cur: f64,
) -> Result<Option<f64>, String> {
    let expected_dj = j_acc * dm_g;
    if !(expected_dj > 0.0) || !expected_dj.is_finite() {
        return Ok(None);
    }
    let am_error = (expected_dj - (j_cur - j_prev)) / expected_dj;
    if am_error.abs() > 1.0e-5 && expected_dj > 1.0e-5 * j_cur {
        return Err(format!(
            "Error in accreted J is too high: am_error={am_error:.6e} \
             (expected_dJ={expected_dj:.6e}, actual_dJ={:.6e}, J={j_cur:.6e})",
            j_cur - j_prev
        ));
    }
    Ok(Some(am_error))
}

/// Hook implementation for `star/test_suite/accreted_material_j`.
#[derive(Debug, Clone)]
pub struct AccretedMaterialJ {
    f_kep: f64,
    log_mdot_msun_yr: f64,
    use_other_adjust_mdot: bool,
    last_j_acc: Arc<Mutex<Option<f64>>>,
    prev_mass_g: Option<f64>,
    prev_j: Option<f64>,
    prev_dm: Option<f64>,
    checked: u64,
    max_abs_am_error: f64,
    saw_acc_to_loss: bool,
    saw_loss_to_acc: bool,
}

impl AccretedMaterialJ {
    /// Builds the hook from case `x_ctrl(1)` and `x_ctrl(2)`.
    ///
    /// # Errors
    /// If a present control value cannot be parsed as a finite float.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let parse = |key: &str, default: f64| -> Result<f64, String> {
            let Some(raw) = values.value(key) else {
                return Ok(default);
            };
            let norm = raw.trim().replace(['d', 'D'], "e");
            let v = norm
                .parse::<f64>()
                .map_err(|e| format!("{key} = '{raw}': {e}"))?;
            if !v.is_finite() {
                return Err(format!("{key} = '{raw}' is not finite"));
            }
            Ok(v)
        };
        let use_other_adjust_mdot =
            values.value("use_other_adjust_mdot").is_some_and(|raw| {
                let v = raw.trim();
                v.eq_ignore_ascii_case(".true.")
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case(".t.")
                    || v.eq_ignore_ascii_case("t")
            });
        Ok(Self {
            f_kep: parse("x_ctrl(1)", 0.0)?,
            log_mdot_msun_yr: parse("x_ctrl(2)", -3.0)?,
            use_other_adjust_mdot,
            last_j_acc: Arc::new(Mutex::new(None)),
            prev_mass_g: None,
            prev_j: None,
            prev_dm: None,
            checked: 0,
            max_abs_am_error: 0.0,
            saw_acc_to_loss: false,
            saw_loss_to_acc: false,
        })
    }
}

impl StarHooks for AccretedMaterialJ {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn other_adjust_mdot(&self) -> Option<OtherAdjustMdotRule> {
        if !self.use_other_adjust_mdot {
            return None;
        }
        let f_kep = self.f_kep;
        let log_mdot = self.log_mdot_msun_yr;
        let slot = Arc::clone(&self.last_j_acc);
        Some(Arc::new(move |view: &OtherAdjustMdotView<'_>| {
            let out = accretor_adjust_mdot(
                view.mstar_g,
                view.photosphere_r_rsun,
                view.cgrav,
                view.mstar_dot,
                f_kep,
                log_mdot,
            );
            let mut g = slot.lock().map_err(|e| {
                format!("accreted_material_j lock poisoned: {e}")
            })?;
            *g = Some(out.accreted_material_j);
            Ok(out)
        }))
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let m_cur: f64 = view.state.dm.iter().sum::<f64>() + view.state.inner.m;
        let j_cur = total_angular_momentum(view.state);
        if let (Some(m_prev), Some(j_prev)) = (self.prev_mass_g, self.prev_j) {
            let dm = m_cur - m_prev;
            if let Some(dm_prev) = self.prev_dm {
                if dm < 0.0 && dm_prev > 0.0 {
                    self.saw_acc_to_loss = true;
                }
                if dm > 0.0 && dm_prev < 0.0 {
                    self.saw_loss_to_acc = true;
                }
            }
            if view.state.model_number > 1 && dm > 0.0 {
                let j_acc = self.last_j_acc.lock().ok().and_then(|g| *g);
                if let Some(ja) = j_acc {
                    if let Some(err) =
                        check_accreted_j_step(ja, dm, j_prev, j_cur)?
                    {
                        self.checked += 1;
                        self.max_abs_am_error =
                            self.max_abs_am_error.max(err.abs());
                    }
                }
            }
            self.prev_dm = Some(dm);
        }
        self.prev_mass_g = Some(m_cur);
        self.prev_j = Some(j_cur);
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if !self.use_other_adjust_mdot {
            return Ok(Some(Ending {
                values: vec![("accreted_j_checked", 0.0)],
                lines: vec![
                    "accreted_material_j: use_other_adjust_mdot = .false.; \
                     0 accreting steps checked (end check not judged)"
                        .to_owned(),
                ],
                verdict: CheckVerdict::None,
            }));
        }
        if self.checked == 0 {
            return Ok(Some(Ending {
                values: vec![("accreted_j_checked", 0.0)],
                lines: vec![
                    "accreted_material_j: 0 accreting steps checked".to_owned()
                ],
                verdict: CheckVerdict::Failed,
            }));
        }
        let j_tot = total_angular_momentum(view.state);
        let log_j = if j_tot > 0.0 { j_tot.log10() } else { f64::NAN };
        let mass_msun =
            (view.state.dm.iter().sum::<f64>() + view.state.inner.m) / M_SUN;
        let age_yr = view.state.age / YEAR;
        let lines = vec![
            format!(
                "accreted_material_j: checked={} max_abs_am_error={:.6e} \
                 [tol 1e-5]",
                self.checked, self.max_abs_am_error
            ),
            format!(
                "accreted_material_j: saw_acc_to_loss={} saw_loss_to_acc={}",
                self.saw_acc_to_loss, self.saw_loss_to_acc
            ),
            format!(
                "accreted_material_j info: log_total_angular_momentum={log_j:.6} \
                 (MESA ref {MESA_REF_LOG_J:.6}), star_mass={mass_msun:.6} \
                 (MESA ref {MESA_REF_MASS_MSUN:.6}), star_age={age_yr:.4} \
                 (MESA ref {MESA_REF_AGE_YR:.4})"
            ),
        ];
        #[allow(clippy::cast_precision_loss)]
        let checked_f = self.checked as f64;
        let values = vec![
            ("accreted_j_checked", checked_f),
            ("max_abs_am_error", self.max_abs_am_error),
            ("log_total_angular_momentum", log_j),
        ];
        let verdict = if self.max_abs_am_error.is_finite()
            && self.max_abs_am_error <= 1.0e-5
        {
            CheckVerdict::Passed
        } else {
            CheckVerdict::Failed
        };
        Ok(Some(Ending {
            values,
            lines,
            verdict,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{accretor_adjust_mdot, check_accreted_j_step};
    use spyres_next_star::consts::{M_SUN, R_SUN, YEAR};

    #[test]
    fn accretor_adjust_mdot_matches_fortran_formula() {
        let out = accretor_adjust_mdot(
            20.0 * M_SUN,
            6.0,
            6.674_30e-8,
            -1.0e-5 * M_SUN / YEAR,
            0.1,
            -3.0,
        );
        let want_j = 0.1 * (6.674_30e-8 * 20.0 * M_SUN * 6.0 * R_SUN).sqrt();
        let want_mdot = -1.0e-5 * M_SUN / YEAR + 1.0e-3 * M_SUN / YEAR;
        assert!((out.accreted_material_j - want_j).abs() / want_j < 1.0e-14);
        assert!((out.mstar_dot - want_mdot).abs() / want_mdot < 1.0e-14);
    }

    #[test]
    fn check_accreted_j_step_passes_and_rejects_large_error() {
        // Rounding (1e52 + 1e48) - 1e52 in IEEE-754 f64 introduces ~3.51e-13
        // relative error against 1e48 (ULP(1e52) / 1e48 ~ 1.6e-12).
        let err =
            check_accreted_j_step(1.0e18, 1.0e30, 1.0e52, 1.0e52 + 1.0e48)
                .unwrap()
                .expect("accretion step should be checked");
        assert!(err.abs() < 1.0e-12, "unexpected rounding error {err:e}");
        assert!(check_accreted_j_step(
            1.0e18,
            1.0e30,
            1.0e52,
            1.0e52 + 1.001e48
        )
        .is_err());
        assert_eq!(
            check_accreted_j_step(1.0e18, -1.0e30, 1.0e52, 1.0e52).unwrap(),
            None
        );
    }

    #[test]
    fn after_evolve_sets_passed_and_failed_verdicts() {
        use super::AccretedMaterialJ;
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
        use spyres_next_star::hooks::{CheckVerdict, EndView, StarHooks};
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let mut x = SpeciesMajor::zeros(sp.names().len(), 2);
        x.set(sp.h1, 0, 0.7);
        x.set(sp.he4, 0, 0.3);
        x.set(sp.h1, 1, 0.7);
        x.set(sp.he4, 1, 0.3);
        let state = State {
            dm: vec![10.0 * M_SUN, 15.0 * M_SUN],
            ln_rho: vec![0.0; 2],
            ln_t: vec![16.0; 2],
            ln_r: vec![(6.0 * R_SUN).ln(), (3.0 * R_SUN).ln()],
            lum: vec![3.828e33; 2],
            u: None,
            vel: None,
            j_rot: Some(vec![1.0e18; 2]),
            x,
            age: 1.0e3 * YEAR,
            dt: YEAR,
            model_number: 5,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let report = Report::new(&state, &sp, &[], ReportControls::default());
        let view = EndView {
            state: &state,
            species: &sp,
            report: &report,
            stop: "max_age",
            brunt_n2_comp: None,
            end_diags: None,
        };
        let mk = |checked: u64, max_abs_am_error: f64| AccretedMaterialJ {
            f_kep: 0.1,
            log_mdot_msun_yr: -3.0,
            use_other_adjust_mdot: true,
            last_j_acc: std::sync::Arc::new(std::sync::Mutex::new(None)),
            prev_mass_g: None,
            prev_j: None,
            prev_dm: None,
            checked,
            max_abs_am_error,
            saw_acc_to_loss: false,
            saw_loss_to_acc: false,
        };

        let zero = mk(0, 0.0).after_evolve(&view).unwrap().expect("ending");
        assert_eq!(zero.verdict, CheckVerdict::Failed);

        let ok = mk(3, 1.0e-7).after_evolve(&view).unwrap().expect("ending");
        assert_eq!(ok.verdict, CheckVerdict::Passed);

        let bad = mk(3, 1.0e-4).after_evolve(&view).unwrap().expect("ending");
        assert_eq!(bad.verdict, CheckVerdict::Failed);
    }

    #[test]
    fn from_values_guards_after_evolve_on_use_other_adjust_mdot() {
        use super::AccretedMaterialJ;
        use crate::CaseValues;
        use spyres_next_engine::state::State;
        use spyres_next_star::hooks::{CheckVerdict, EndView, StarHooks};
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        struct MapVals<'a>(&'a [(&'a str, &'a str)]);
        impl CaseValues for MapVals<'_> {
            fn value(&self, name: &str) -> Option<String> {
                self.0
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| (*v).to_owned())
            }
        }

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let state = State::default();
        let report = Report::new(&state, &sp, &[], ReportControls::default());
        let view = EndView {
            state: &state,
            species: &sp,
            report: &report,
            stop: "Lnuc_div_L_zams_limit",
            brunt_n2_comp: None,
            end_diags: None,
        };

        // Inactive part (`inlist_zams`): `use_other_adjust_mdot` unset / `.false.`
        for vals in [&[][..], &[("use_other_adjust_mdot", ".false.")][..]] {
            let mut hook =
                AccretedMaterialJ::from_values(&MapVals(vals)).unwrap();
            assert!(hook.other_adjust_mdot().is_none());
            let end = hook.after_evolve(&view).unwrap().expect("ending");
            assert_eq!(end.verdict, CheckVerdict::None);
            assert!(end.lines[0].contains("use_other_adjust_mdot = .false."));
        }

        // Active part (`inlist_accreted_material_j`): `use_other_adjust_mdot = .true.`
        let mut active = AccretedMaterialJ::from_values(&MapVals(&[
            ("use_other_adjust_mdot", ".true."),
            ("x_ctrl(1)", "0.1d0"),
            ("x_ctrl(2)", "-3d0"),
        ]))
        .unwrap();
        assert!(active.other_adjust_mdot().is_some());
        let end = active.after_evolve(&view).unwrap().expect("ending");
        assert_eq!(end.verdict, CheckVerdict::Failed);
    }
}
