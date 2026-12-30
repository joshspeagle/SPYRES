// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_co_wd` case hooks (`src/run_star_extras.f90:36-228`, MESA `26.4.1`).
//!
//! During parts 0 and 1 (`x_integer_ctrl(1) = 0` or `1`, including
//! `inlist_to_end_he_core_burn`), `extras_check_model` terminates when the
//! `c12 + c12` burning luminosity exceeds `1e4 Lsun` (`:110-117`). Part 2
//! (`star_remove_surface_at_cell_k` surface cut reading `x_ctrl(1)`, `:191-221`)
//! is not ported and returns an explicit error if invoked. Part 3 toggles
//! element diffusion via `StepEdit::diffusion_enabled` (and before step 1
//! via `startup_diffusion_enabled`) when `power_he_burn <= 1e3 Lsun`
//! (`:70-76, 120-126`).

use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_star::consts::L_SUN;
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, HookTerminationCode,
    StarHooks, StartView, StepAction, StepEdit,
};

use crate::CaseValues;

/// 0-based index of MESA's `icc` (`c12 + c12`, 1-based `17` in
/// `chem/public/chem_def.f90:433`).
pub const C12_C12_CATEGORY: usize = 16;

/// Carbon-ignition stop threshold (`Lsun`, `src/run_star_extras.f90:110`).
pub const C_BURN_LIMIT_LSUN: f64 = 1.0e4;

/// Helium-burning luminosity above which part 3 disables element diffusion
/// (`Lsun`, `src/run_star_extras.f90:70, 120`).
pub const HE_BURN_DIFFUSION_LIMIT_LSUN: f64 = 1.0e3;

/// Total `c12 + c12` burning luminosity in `Lsun` from cell masses `dm` (`g`)
/// and cell-major category rates `eps_cats` (`erg g^-1 s^-1`).
#[must_use]
pub fn c12_c12_luminosity_lsun(dm: &[f64], eps_cats: &[f64]) -> f64 {
    let nz = dm.len();
    if eps_cats.len() != nz * NUM_EPS_CATEGORIES {
        return 0.0;
    }
    let mut erg_s = 0.0_f64;
    for (k, &dm_k) in dm.iter().enumerate() {
        erg_s += eps_cats[k * NUM_EPS_CATEGORIES + C12_C12_CATEGORY] * dm_k;
    }
    erg_s / L_SUN
}

/// Case hooks for `make_co_wd`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MakeCoWd {
    /// `x_integer_ctrl(1)` (`0`: `inlist_to_end_he_core_burn`, `1`: `co_core`,
    /// `2`: `remove_env`, `3`: `settle`).
    pub part: i64,
    /// `x_ctrl(1)` (`H_env_limit`, used only when `part == 2`).
    pub h_env_limit: Option<f64>,
}

impl MakeCoWd {
    /// Builds the hook set from the case's intake values.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)` or `x_ctrl(1)` cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let part = match values.value("x_integer_ctrl(1)") {
            Some(s) => s
                .trim()
                .parse::<i64>()
                .map_err(|e| format!("x_integer_ctrl(1) = {s:?}: {e}"))?,
            None => 0,
        };
        let h_env_limit = match values.value("x_ctrl(1)") {
            Some(s) => Some(
                s.trim()
                    .parse::<f64>()
                    .map_err(|e| format!("x_ctrl(1) = {s:?}: {e}"))?,
            ),
            None => None,
        };
        Ok(Self { part, h_env_limit })
    }
}

impl StarHooks for MakeCoWd {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn wants_startup_net(&self) -> bool {
        self.part == 3
    }

    fn startup_diffusion_enabled(
        &mut self,
        view: &StartView<'_>,
    ) -> Result<Option<bool>, String> {
        if self.part == 3 {
            let l_he =
                view.report.power_he_burn().map_err(|e| e.to_string())?;
            return Ok(Some(l_he <= HE_BURN_DIFFUSION_LIMIT_LSUN));
        }
        Ok(None)
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        Ok(())
    }

    fn termination_code(&self) -> HookTerminationCode {
        // `src/run_star_extras.f90:116` sets `t_extras_check_model`.
        HookTerminationCode::Fixed("extras_check_model")
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let l_cc = c12_c12_luminosity_lsun(&view.state.dm, &view.net.eps_cats);
        if l_cc > C_BURN_LIMIT_LSUN {
            return Ok(StepAction::Terminate(format!(
                "carbon has ignited: L_by_category(icc) = {l_cc:.3e} Lsun > \
                 {C_BURN_LIMIT_LSUN:.1e}"
            )));
        }
        Ok(StepAction::Continue)
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        if self.part == 3 {
            let l_he =
                view.report.power_he_burn().map_err(|e| e.to_string())?;
            return Ok(StepEdit {
                diffusion_enabled: Some(l_he <= HE_BURN_DIFFUSION_LIMIT_LSUN),
                ..StepEdit::default()
            });
        }
        Ok(StepEdit::default())
    }

    fn finish_step(
        &mut self,
        _view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part == 2 {
            return Err(format!(
                "make_co_wd part 2 (x_integer_ctrl(1) == 2, \
                 star_remove_surface_at_cell_k cut, x_ctrl(1)={:?}) is not \
                 ported",
                self.h_env_limit
            ));
        }
        Ok(StepAction::Continue)
    }
}

const CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("check_model, edit_step, finish_step"),
        reads: "src/run_star_extras.f90:70, 120, 191",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("finish_step"),
        reads: "src/run_star_extras.f90:192",
    },
];

/// Declaration for `make_co_wd`.
pub const DECL: Declaration = Declaration {
    extras_sha256:
        "7445a572f416d084557900adf8449d5eb2fc5fbef8e3c5e03dc833bf0cb65c36",
    controls: CONTROLS,
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};
