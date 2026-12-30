// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_co_wd` case hooks (`src/run_star_extras.f90:36-228`, MESA `26.4.1`).
//!
//! During parts 0 and 1 (`x_integer_ctrl(1) = 0` or `1`, including
//! `inlist_to_end_he_core_burn`), `extras_check_model` terminates when the
//! `c12 + c12` burning luminosity exceeds `1e4 Lsun` (`:110-117`). Part 2
//! (`star_remove_surface_at_cell_k`, reading `x_ctrl(1)`, `:191-221`) locates
//! the surface-cut cell `k_remove` where `m(k) > m_bottom + H_env_limit * Msun`
//! (with `m_bottom` at the innermost cell where `X > he_core_boundary_h1_fraction`)
//! and emits `StepEdit::star_cut_k` once (`lxtra(1)` latch). Part 3 toggles
//! element diffusion via `StepEdit::diffusion_enabled` (and before step 1
//! via `startup_diffusion_enabled`) when `power_he_burn <= 1e3 Lsun`
//! (`:70-76, 120-126`).

use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_star::consts::{L_SUN, M_SUN};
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

/// Locates the 0-based surface-first cell `k` matching MESA's
/// `run_star_extras.f90:195-210` cut search.
#[must_use]
pub fn find_star_cut_k(
    dm: &[f64],
    m_inner: f64,
    h1: &[f64],
    he_core_h1_frac: f64,
    h_env_limit_msun: f64,
) -> Option<usize> {
    let nz = dm.len();
    if nz == 0 || h1.len() != nz {
        return None;
    }
    let mut m_outer = vec![0.0_f64; nz];
    let mut acc = m_inner;
    for k in (0..nz).rev() {
        acc += dm[k];
        m_outer[k] = acc;
    }
    let mut kbot = 0_usize;
    let mut bottom_mass = m_outer[0];
    for k in (0..nz).rev() {
        if h1[k] > he_core_h1_frac {
            bottom_mass = m_outer[k];
            kbot = k;
            break;
        }
    }
    let target = bottom_mass + h_env_limit_msun * M_SUN;
    (0..=kbot).rev().find(|&k| m_outer[k] > target)
}

/// Case hooks for `make_co_wd`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MakeCoWd {
    /// `x_integer_ctrl(1)` (`0`: `inlist_to_end_he_core_burn`, `1`: `co_core`,
    /// `2`: `remove_env`, `3`: `settle`).
    pub part: i64,
    /// `x_ctrl(1)` (`H_env_limit`, used only when `part == 2`).
    pub h_env_limit: Option<f64>,
    /// `s% lxtra(1)` latch so the star cut executes at most once.
    cut_done: bool,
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
        Ok(Self {
            part,
            h_env_limit,
            cut_done: false,
        })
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
        if self.part == 2 && !self.cut_done {
            let h_env_limit = self.h_env_limit.ok_or_else(|| {
                "make_co_wd part 2 requires x_ctrl(1) (H_env_limit)".to_owned()
            })?;
            let h1_idx = view.species.index("h1").ok_or_else(|| {
                "make_co_wd part 2: network missing h1".to_owned()
            })?;
            let he_core_h1 =
                view.report.controls().he_core_boundary_h1_fraction;
            if let Some(k) = find_star_cut_k(
                &view.state.dm,
                view.state.inner.m,
                view.state.x.species(h1_idx),
                he_core_h1,
                h_env_limit,
            ) {
                self.cut_done = true;
                return Ok(StepEdit {
                    star_cut_k: Some(k),
                    ..StepEdit::default()
                });
            }
        }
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
        Ok(StepAction::Continue)
    }
}

const CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("check_model, edit_step"),
        reads: "src/run_star_extras.f90:70, 120, 191",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("edit_step"),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_star_cut_k_matches_mesa_bottom_up_search() {
        let dm = vec![
            0.005 * M_SUN,
            0.004 * M_SUN,
            0.0005 * M_SUN,
            0.0006 * M_SUN,
            0.59 * M_SUN,
        ];
        // Cell 3 is innermost with X > 0.1 (bottom_mass = 0.5906 Msun).
        // Cell 2 has m = 0.5911 (< 0.5916); cell 1 has m = 0.5951 (> 0.5916).
        let h1 = vec![0.7, 0.7, 0.5, 0.2, 0.0];
        let k = find_star_cut_k(&dm, 0.0, &h1, 0.1, 1.0e-3);
        assert_eq!(k, Some(1));
        assert_eq!(find_star_cut_k(&dm, 0.0, &h1, 0.1, 1.0), None);
    }
}
