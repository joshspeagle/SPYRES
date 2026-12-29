// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run checks for `wd_acc_small_dm`
//! (`star/test_suite/wd_acc_small_dm/src/run_star_extras.f90:228-321`).

use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::hooks::{
    Declaration, EndView, Ending, StarHooks, StartView,
};

use crate::own_check::{evaluate_checks, parse_fortran_f64, RangeCheck};
use crate::CaseValues;

/// Declaration for `wd_acc_small_dm` (`src/run_star_extras.f90`).
pub const WD_ACC_SMALL_DM_DECL: Declaration = Declaration {
    extras_sha256:
        "ddf0f297d9177f57b00cbffb2969fd3be30e4ada3771a506ce84ca638648be89",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "other_photo_read and other_photo_write (restart-only)",
        "history column h1_mass_added and profile column zbar_div_abar",
    ],
};

/// Hook checking `wd_acc_small_dm`'s accreted `h1` abundance profile and
/// integrated `h1` mass added against `accretion_h1` and `mass_change`.
#[derive(Debug, Clone, Copy)]
pub struct WdAccSmallDmCheck {
    h1_acc_abund: Option<f64>,
    mass_change_msun_yr: Option<f64>,
    initial_h1_mass_g: Option<f64>,
    h1_init_surf_abund: Option<f64>,
}

impl WdAccSmallDmCheck {
    /// Reads `accretion_h1` and `mass_change` from the case's inlist.
    #[must_use]
    pub fn from_values(values: &dyn CaseValues) -> Self {
        Self {
            h1_acc_abund: values
                .value("accretion_h1")
                .and_then(|s| parse_fortran_f64(&s)),
            mass_change_msun_yr: values
                .value("mass_change")
                .and_then(|s| parse_fortran_f64(&s)),
            initial_h1_mass_g: None,
            h1_init_surf_abund: None,
        }
    }
}

/// Checks `wd_acc_small_dm`'s profile (`0..0.8*dm_acc` within `0.005` of
/// `h1_acc_abund`, `1.2..2.0*dm_acc` within `0.001` of `h1_init_surf_abund`).
///
/// # Errors
/// Returns `Err` on `BAD` or zero checked.
pub fn check_accretion_profile(
    dm: &[f64],
    h1: &[f64],
    accreted_mass_g: f64,
    h1_acc_abund: f64,
    h1_init_surf_abund: f64,
    initial_h1_mass_g: f64,
) -> Result<Ending, String> {
    if accreted_mass_g <= 0.0 || !accreted_mass_g.is_finite() {
        return evaluate_checks("wd_acc_small_dm", &[], &[]);
    }
    let h1_mass_g: f64 = dm.iter().zip(h1).map(|(m, x)| m * x).sum();
    let h1_added_msun = (h1_mass_g - initial_h1_mass_g) / M_SUN;
    let exp_added_msun = (accreted_mass_g / M_SUN) * h1_acc_abund;
    let rel_mass_err = if exp_added_msun > 0.0 {
        ((h1_added_msun - exp_added_msun) / exp_added_msun).abs()
    } else {
        f64::NAN
    };

    let mut xm = 0.0;
    let mut k = 0_usize;
    let mut max_top_err = 0.0_f64;
    let mut n_top = 0_usize;
    while k < dm.len() && xm < 0.8 * accreted_mass_g {
        max_top_err = max_top_err.max((h1[k] - h1_acc_abund).abs());
        n_top += 1;
        xm += dm[k];
        k += 1;
    }
    while k < dm.len() && xm < 1.2 * accreted_mass_g {
        xm += dm[k];
        k += 1;
    }
    let mut max_bot_err = 0.0_f64;
    let mut n_bot = 0_usize;
    while k < dm.len() && xm < 2.0 * accreted_mass_g {
        max_bot_err = max_bot_err.max((h1[k] - h1_init_surf_abund).abs());
        n_bot += 1;
        xm += dm[k];
        k += 1;
    }
    if n_top == 0 || n_bot == 0 {
        return evaluate_checks("wd_acc_small_dm", &[], &[]);
    }
    evaluate_checks(
        "wd_acc_small_dm",
        &[
            RangeCheck {
                name: "h1_mass_added_rel_err",
                value: rel_mass_err,
                low: 0.0,
                high: 0.005,
            },
            RangeCheck {
                name: "accreted_layer_h1_abs_err",
                value: max_top_err,
                low: 0.0,
                high: 0.005,
            },
            RangeCheck {
                name: "substrate_h1_abs_err",
                value: max_bot_err,
                low: 0.0,
                high: 0.001,
            },
        ],
        &[],
    )
}

impl StarHooks for WdAccSmallDmCheck {
    fn declaration(&self) -> &Declaration {
        &WD_ACC_SMALL_DM_DECL
    }

    fn startup(&mut self, view: &StartView<'_>) -> Result<(), String> {
        let Some(h1_idx) = view.species.index("h1") else {
            return Ok(());
        };
        let h1 = view.state.x.species(h1_idx);
        self.initial_h1_mass_g =
            Some(view.state.dm.iter().zip(h1).map(|(m, x)| m * x).sum());
        self.h1_init_surf_abund = h1.first().copied();
        Ok(())
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let (Some(h1_idx), Some(h1_acc), Some(mdot), Some(m0), Some(x0)) = (
            view.species.index("h1"),
            self.h1_acc_abund,
            self.mass_change_msun_yr,
            self.initial_h1_mass_g,
            self.h1_init_surf_abund,
        ) else {
            return Ok(Some(evaluate_checks("wd_acc_small_dm", &[], &[])?));
        };
        let accreted_mass_g = (view.state.age / YEAR) * mdot * M_SUN;
        Ok(Some(check_accretion_profile(
            &view.state.dm,
            view.state.x.species(h1_idx),
            accreted_mass_g,
            h1_acc,
            x0,
            m0,
        )?))
    }
}
