// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `tzo` (`star/test_suite/tzo/src/run_star_extras.f90:1-263`):
//! - `my_other_cgrav` (`:213-259`): reuses [`crate::ns_cgrav::TovGravity::cgrav`]
//!   (exact Tolman–Oppenheimer–Volkoff gravity correction).
//! - `extras_check_model` (`:133-147`): terminates with
//!   `"PASS: Have reached requested NS mass"` when `inlist_part == 4` and
//!   `m_center / M_SUN > target_mass`.
//! - `extras_start_step` (`:98-127`): [`TzoHooks::start_step_edit`] calls
//!   [`tzo_center_step`] to update `inner.m`, `inner.l`, and turn on `v_flag`
//!   after `100 yr` (logging loudly to stderr when `v_flag` switches on).

use std::sync::Arc;

use spyres_next_star::cgrav::CgravRule;
use spyres_next_star::consts::{C_LIGHT, FOUR_PI, G, M_SUN, YEAR};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, OtherDecl, OtherUse,
    StarHooks, StartStepEdit, StartStepView, StepAction,
};

use crate::ns_cgrav::TovGravity;
use crate::CaseValues;

/// Exact termination string set by `tzo` (`src/run_star_extras.f90:143`).
pub const TZO_PASS_MSG: &str = "PASS: Have reached requested NS mass";

/// Stage index in `x_integer_ctrl(1)` that activates TZO evolution hooks.
pub const TZO_EVOLVE_PART: i64 = 4;

/// Outputs of [`tzo_center_step`] (`src/run_star_extras.f90:108-125`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TzoCenterUpdate {
    /// Updated inner-boundary mass `m_center` (`g`).
    pub m_center_g: f64,
    /// Updated inner-boundary luminosity `L_center` (`erg s^-1`).
    pub l_center_erg_s: f64,
    /// Eddington luminosity `L_edd` (`erg s^-1`) computed from `kap_base`.
    pub l_edd_erg_s: f64,
    /// Whether `v_flag` should be switched on (`star_age_yr > 100`).
    pub enable_v_flag: bool,
}

/// Pure kernel matching `tzo`'s `extras_start_step`
/// (`src/run_star_extras.f90:106-125`) for `inlist_part == 4`.
///
/// # Errors
/// Returns an error if `kap_base` is non-positive or non-finite.
pub fn tzo_center_step(
    inlist_part: i64,
    star_age_yr: f64,
    v_flag: bool,
    use_hydro: bool,
    m_center_g: f64,
    kap_base: f64,
    dt_s: f64,
    eta_ledd: f64,
    eta_medd: f64,
) -> Result<Option<TzoCenterUpdate>, String> {
    if inlist_part != TZO_EVOLVE_PART {
        return Ok(None);
    }
    if !(kap_base.is_finite() && kap_base > 0.0) {
        return Err(format!(
            "tzo_center_step: invalid base opacity {kap_base}"
        ));
    }
    let c2 = C_LIGHT * C_LIGHT;
    let l_edd = FOUR_PI * G * m_center_g * C_LIGHT / kap_base;
    let mdot_center = eta_medd * l_edd / c2;
    Ok(Some(TzoCenterUpdate {
        m_center_g: m_center_g + mdot_center * dt_s,
        l_center_erg_s: eta_ledd * l_edd,
        l_edd_erg_s: l_edd,
        enable_v_flag: star_age_yr > 100.0 && !v_flag && use_hydro,
    }))
}

/// Pure helper matching `tzo`'s `extras_check_model`
/// (`src/run_star_extras.f90:142-146`).
#[must_use]
pub fn tzo_check_ns_mass(
    inlist_part: i64,
    m_center_g: f64,
    target_mass_msun: f64,
) -> StepAction {
    if inlist_part == TZO_EVOLVE_PART && m_center_g / M_SUN > target_mass_msun {
        StepAction::Terminate(TZO_PASS_MSG.to_owned())
    } else {
        StepAction::Continue
    }
}

fn parse_fortran_f64(raw: &str, name: &str) -> Result<f64, String> {
    raw.trim()
        .replace(['d', 'D'], "e")
        .parse::<f64>()
        .map_err(|e| format!("tzo: invalid float {name} = '{raw}': {e}"))
}

fn parse_i64(raw: &str, name: &str) -> Result<i64, String> {
    raw.trim()
        .parse::<i64>()
        .map_err(|e| format!("tzo: invalid integer {name} = '{raw}': {e}"))
}

fn parse_bool(raw: &str, name: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        ".true." | "true" | "t" => Ok(true),
        ".false." | "false" | "f" => Ok(false),
        other => Err(format!("tzo: invalid logical {name} = '{other}'")),
    }
}

/// Hook set for `star/test_suite/tzo`.
#[derive(Debug, Clone, Copy)]
pub struct TzoHooks {
    /// `x_integer_ctrl(1)` stage selector (`1..=4`).
    pub inlist_part: i64,
    /// `x_ctrl(1)` Eddington luminosity multiplier.
    pub eta_ledd: f64,
    /// `x_ctrl(2)` Eddington accretion efficiency.
    pub eta_medd: f64,
    /// `x_ctrl(3)` target neutron-star mass (`Msun`).
    pub target_mass_msun: f64,
    /// `x_logical_ctrl(1)` whether to turn on `v_flag` after `100 yr`.
    pub use_hydro: bool,
}

impl TzoHooks {
    /// Reads the `tzo` control parameters from `values`.
    ///
    /// # Errors
    /// Returns an error if a present control fails to parse.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let inlist_part = match values.value("x_integer_ctrl(1)") {
            Some(v) => parse_i64(&v, "x_integer_ctrl(1)")?,
            None => 0,
        };
        let eta_ledd = match values.value("x_ctrl(1)") {
            Some(v) => parse_fortran_f64(&v, "x_ctrl(1)")?,
            None => 1.0,
        };
        let eta_medd = match values.value("x_ctrl(2)") {
            Some(v) => parse_fortran_f64(&v, "x_ctrl(2)")?,
            None => 1.0,
        };
        let target_mass_msun = match values.value("x_ctrl(3)") {
            Some(v) => parse_fortran_f64(&v, "x_ctrl(3)")?,
            None => 1.4,
        };
        let use_hydro = match values.value("x_logical_ctrl(1)") {
            Some(v) => parse_bool(&v, "x_logical_ctrl(1)")?,
            None => false,
        };
        Ok(Self {
            inlist_part,
            eta_ledd,
            eta_medd,
            target_mass_msun,
            use_hydro,
        })
    }

    /// Evaluates [`tzo_center_step`] using `age_s` (`s`).
    ///
    /// # Errors
    /// Propagates errors from [`tzo_center_step`].
    pub fn center_step_at_age_s(
        &self,
        age_s: f64,
        v_flag: bool,
        m_center_g: f64,
        kap_base: f64,
        dt_s: f64,
    ) -> Result<Option<TzoCenterUpdate>, String> {
        tzo_center_step(
            self.inlist_part,
            age_s / YEAR,
            v_flag,
            self.use_hydro,
            m_center_g,
            kap_base,
            dt_s,
            self.eta_ledd,
            self.eta_medd,
        )
    }
}

impl StarHooks for TzoHooks {
    fn declaration(&self) -> &Declaration {
        &TZO_DECL
    }

    fn cgrav(&self) -> Option<CgravRule> {
        Some(Arc::new(|v| Ok(TovGravity::cgrav(v))))
    }

    fn edits_start_step(&self) -> bool {
        self.inlist_part == TZO_EVOLVE_PART
    }

    fn start_step_edit(
        &mut self,
        view: &StartStepView<'_>,
    ) -> Result<StartStepEdit, String> {
        let Some(u) = self.center_step_at_age_s(
            view.state.age,
            view.state.vel.is_some(),
            view.state.inner.m,
            view.kap_base,
            view.prev_dt,
        )?
        else {
            return Ok(StartStepEdit::default());
        };
        if u.enable_v_flag {
            eprintln!(
                "INFO [tzo]: enabling v_flag at age = {:.6} yr (model {})",
                view.state.age / YEAR,
                view.state.model_number
            );
        }
        Ok(StartStepEdit {
            inner_m: Some(u.m_center_g),
            keep_mstar: true,
            inner_l: Some(u.l_center_erg_s),
            v_flag: u.enable_v_flag.then_some(true),
        })
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        Ok(tzo_check_ns_mass(
            self.inlist_part,
            view.state.inner.m,
            self.target_mass_msun,
        ))
    }
}

/// Declaration of `star/test_suite/tzo/src/run_star_extras.f90` at MESA `26.4.1`.
pub const TZO_DECL: Declaration = Declaration {
    extras_sha256:
        "a117701b9ff38ce7ad62a3463d875c62de70af9b0b3bfb6deb3eead38fba2457",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:63",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("start_step_edit"),
            reads: "src/run_star_extras.f90:64",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("start_step_edit"),
            reads: "src/run_star_extras.f90:65",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:66",
        },
        ControlDecl {
            name: "x_logical_ctrl(1)",
            usage: ControlUse::Hook("start_step_edit"),
            reads: "src/run_star_extras.f90:62",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_cgrav",
        usage: OtherUse::Hook("cgrav"),
        reads: "src/run_star_extras.f90:58,213-259",
    }],
    not_written: &[],
};

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_star::cgrav::CgravView;

    #[test]
    fn tov_cgrav_matches_surface_schwarzschild_and_interior_factor() {
        let m = 1.4 * M_SUN;
        let r = 4.0 * G * m / (C_LIGHT * C_LIGHT);
        let g = TovGravity::cgrav(&CgravView {
            r: &[r, r],
            m: &[m, m],
            rho: &[1.0e5, 3.0e5],
            peos: &[0.0, 0.0],
        });
        assert!((g[0] / (2.0 * G) - 1.0).abs() <= 1.0e-14);
        assert!((g[1] / (2.0 * G) - 1.0).abs() <= 1.0e-14);
    }

    #[test]
    fn tzo_center_step_computes_eddington_luminosity_accretion_and_v_flag() {
        let m0 = 1.4 * M_SUN;
        let kap = 0.2;
        let dt = 1.0e6;
        // Inactive outside part 4.
        assert!(
            tzo_center_step(1, 200.0, false, true, m0, kap, dt, 1.0, 1.0)
                .expect("part 1")
                .is_none()
        );
        // Active at part 4, age <= 100 yr keeps v_flag off.
        let u1 = tzo_center_step(4, 100.0, false, true, m0, kap, dt, 1.0, 0.5)
            .expect("part 4")
            .expect("some");
        let want_ledd = FOUR_PI * G * m0 * C_LIGHT / kap;
        assert!((u1.l_edd_erg_s - want_ledd).abs() <= 1.0e-12 * want_ledd);
        assert!((u1.l_center_erg_s - want_ledd).abs() <= 1.0e-12 * want_ledd);
        let want_dm = 0.5 * want_ledd / (C_LIGHT * C_LIGHT) * dt;
        assert!((u1.m_center_g - (m0 + want_dm)).abs() <= 1.0e-12 * want_dm);
        assert!(!u1.enable_v_flag);
        // Age > 100 yr turns v_flag on when use_hydro is true and v_flag is off.
        let u2 = tzo_center_step(4, 101.0, false, true, m0, kap, dt, 1.0, 1.0)
            .expect("part 4")
            .expect("some");
        assert!(u2.enable_v_flag);
    }

    #[test]
    fn tzo_check_ns_mass_terminates_only_on_part_4_above_target() {
        assert_eq!(
            tzo_check_ns_mass(3, 1.5 * M_SUN, 1.40002),
            StepAction::Continue
        );
        assert_eq!(
            tzo_check_ns_mass(4, 1.4 * M_SUN, 1.40002),
            StepAction::Continue
        );
        assert_eq!(
            tzo_check_ns_mass(4, 1.40003 * M_SUN, 1.40002),
            StepAction::Terminate(TZO_PASS_MSG.to_owned())
        );
    }

    #[test]
    fn tzo_start_step_edit_updates_inner_boundary_and_flips_v_flag() {
        use spyres_next_engine::state::{InnerBoundary, State};
        use spyres_next_star::species::Species;

        let sp = Species::new(
            vec!["h1".to_owned(), "he4".to_owned()],
            vec![1.0, 4.0],
            vec![1.0, 2.0],
        )
        .unwrap();
        let mut h = TzoHooks {
            inlist_part: 4,
            eta_ledd: 1.0,
            eta_medd: 0.5,
            target_mass_msun: 1.40002,
            use_hydro: true,
        };
        assert!(h.edits_start_step());
        let st = State {
            age: 101.0 * YEAR,
            inner: InnerBoundary {
                m: 1.4 * M_SUN,
                r: 1.2e6,
                l: 1.0e37,
            },
            vel: None,
            ..State::default()
        };
        let view = StartStepView {
            state: &st,
            species: &sp,
            dt: 9.0e9,
            prev_dt: 1.0e6,
            kap_base: 0.2,
        };
        let edit = h.start_step_edit(&view).expect("start_step_edit");
        let want_ledd = FOUR_PI * G * (1.4 * M_SUN) * C_LIGHT / 0.2;
        let want_dm = 0.5 * want_ledd / (C_LIGHT * C_LIGHT) * 1.0e6;
        assert!(
            (edit.inner_m.expect("inner_m") - (1.4 * M_SUN + want_dm)).abs()
                <= 1.0e-12 * want_dm
        );
        assert!(edit.keep_mstar);
        assert!(edit.inner_l.expect("inner_l") > 0.0);
        assert_eq!(edit.v_flag, Some(true));
        // Invalid opacity fails loudly.
        let bad_view = StartStepView {
            kap_base: 0.0,
            ..view
        };
        assert!(h.start_step_edit(&bad_view).is_err());
    }
}
