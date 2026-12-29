// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run checks for `wd_diffusion`
//! (`star/test_suite/wd_diffusion/src/run_star_extras.f90:73-102`).

use spyres_next_star::consts::{L_SUN, PI, SIGMA_SB};
use spyres_next_star::hooks::{Declaration, EndView, Ending, StarHooks};

use crate::own_check::{evaluate_checks, parse_fortran_f64, RangeCheck};
use crate::CaseValues;

/// Declaration for `wd_diffusion` (`src/run_star_extras.f90`).
pub const WD_DIFFUSION_DECL: Declaration = Declaration {
    extras_sha256:
        "e9005f3761401dfcc6f14446d95f1e721169c3d5c105a50e44207fddd1646ae8",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementing `wd_diffusion`'s `extras_after_evolve` check, reading
/// `Teff_lower_limit` from the case's inlist.
#[derive(Debug, Clone, Copy)]
pub struct WdDiffusionCheck {
    teff_lower_limit: Option<f64>,
}

impl WdDiffusionCheck {
    /// Reads `Teff_lower_limit` from the case values.
    #[must_use]
    pub fn from_values(values: &dyn CaseValues) -> Self {
        let teff_lower_limit = values
            .value("teff_lower_limit")
            .or_else(|| values.value("Teff_lower_limit"))
            .and_then(|s| parse_fortran_f64(&s));
        Self { teff_lower_limit }
    }
}

impl StarHooks for WdDiffusionCheck {
    fn declaration(&self) -> &Declaration {
        &WD_DIFFUSION_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let mut checks = Vec::new();
        let mut missing = Vec::new();
        if let Some(lim) = self.teff_lower_limit {
            let l_surf = view.report.l_surf() * L_SUN;
            let r_surf = view.state.ln_r.first().map_or(f64::NAN, |x| x.exp());
            let teff = if l_surf > 0.0 && r_surf > 0.0 {
                (l_surf / (4.0 * PI * r_surf * r_surf * SIGMA_SB)).powf(0.25)
            } else {
                f64::NAN
            };
            checks.push(RangeCheck {
                name: "Teff",
                value: teff,
                low: 0.0,
                high: lim,
            });
        }
        if let Some(e_emg) = view.end_diags.and_then(|d| d.core_e_over_amu_g) {
            checks.push(RangeCheck {
                name: "core_eE_over_mg",
                value: e_emg,
                low: 1.95,
                high: 2.05,
            });
        } else {
            missing.push("core_eE_over_mg");
        }
        Ok(Some(evaluate_checks("wd_diffusion", &checks, &missing)?))
    }
}
