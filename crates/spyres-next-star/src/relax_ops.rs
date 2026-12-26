// SPDX-License-Identifier: GPL-3.0-or-later
//! The relax operations the pre-main-sequence start runs (`#2225`, rotation
//! slice S2 step 6b), as [`RelaxOp`]s for [`crate::relax::relax`]:
//! `relax_num_steps` (`star/private/relax.f90:3323-3417`) and
//! `relax_to_radiative_core` (`:3421-3533`), both called by
//! `create_pre_main_sequence_model` (`init.f90:1077-1115`), and the
//! first by `create_initial_model` too.
//!
//! The caller owns what `init.f90` does around them: the atmosphere and
//! `Pextra_factor` set for the relaxes and put back after them
//! ([`pre_ms_relax_surface`], `:1126-1142`) and the mass relax before
//! them.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{L_SUN, M_SUN, YEAR};
use crate::recipe::StarConfig;
use crate::relax::{RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView};
use crate::surface::{Surface, TTau, TTauOpacity, TTauRelation};

/// `relax_num_steps`: `n` models with the step held at `max_dt`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxNumSteps {
    /// `num_steps` (`pre_ms_relax_num_steps`, default `300`;
    /// `initial_model_relax_num_steps`).
    pub n: u64,
    /// `max_timestep` (s); `<= 0` takes one year (`:3349-3353`). The
    /// pre-main-sequence start passes its `dt_next` (`init.f90:1097`).
    pub max_dt: f64,
}

impl RelaxOp for RelaxNumSteps {
    fn name(&self) -> &'static str {
        "relax_num_steps"
    }

    fn skip(&self, start: &State) -> Option<String> {
        let _ = start;
        // `if (num_steps <= 0) return` (`:3341`).
        (self.n == 0).then(|| "num_steps <= 0".to_owned())
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = (cfg, start);
        // `use_gradT_actual_vs_gradT_MLT_for_T_gradient_eqn = .false.`
        // (`:3359`): this engine's temperature gradient equation has no
        // such option, and `.false.` is MESA's default, so for a case that
        // leaves it the relax is the same.
        let dt = if self.max_dt <= 0.0 {
            YEAR
        } else {
            self.max_dt
        };
        // `before_evolve_relax_num_steps` (`:3379-3391`).
        ctl.max_dt = Some(dt);
        ctl.dt_next = Some(dt);
        // `max_model_number = num_steps` (`:3389`) is never read in the
        // relax loop ([`RelaxControls::max_steps`]); the check below ends
        // it.
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let _ = edit;
        // `relax_num_steps_check_model` (`:3401-3415`).
        Ok(if view.state.model_number >= self.n {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

/// The `star_job` controls of `relax_to_radiative_core`
/// (`star/defaults/star_job.defaults:475-479`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiativeCoreControls {
    /// `pre_ms_check_radiative_core_start` (`1d-6`): checking starts once
    /// the smallest `conv_mx1_bot` seen is below it.
    pub start: f64,
    /// `pre_ms_check_radiative_core_stop` (`1d-3`): done when
    /// `conv_mx1_bot` is above it.
    pub stop: f64,
    /// `pre_ms_check_radiative_core_Lnuc_div_L_limit` (`0.1`): done when
    /// `L_nuc_burn_total / L_phot` is above it.
    pub lnuc_div_l_limit: f64,
    /// `pre_ms_check_radiative_core_min_mass` (`0.3`, Msun): no relax
    /// below it.
    pub min_mass: f64,
}

impl Default for RadiativeCoreControls {
    fn default() -> Self {
        Self {
            start: 1e-6,
            stop: 1e-3,
            lnuc_div_l_limit: 0.1,
            min_mass: 0.3,
        }
    }
}

/// `relax_to_radiative_core`: evolve until a radiative core appears or
/// nuclear burning takes over.
///
/// `pre_ms_min_steps_before_check_radiative_core` is read by MESA's
/// `star_job` input but used nowhere in `26.4.1`, and the one-thousand-year
/// `max_timestep` `do_relax_to_radiative_core` computes (`:3448`) is never
/// applied (`before_evolve_relax_to_radiative_core` only calls
/// `setup_before_relax`, `:3480-3488`); neither is applied here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxToRadiativeCore {
    /// The controls.
    pub controls: RadiativeCoreControls,
    /// The smallest `conv_mx1_bot` seen (`rpar(2)`, from `1d99`).
    min_conv_mx1_bot: f64,
}

impl RelaxToRadiativeCore {
    /// The operation with `controls`.
    #[must_use]
    pub const fn new(controls: RadiativeCoreControls) -> Self {
        Self {
            controls,
            min_conv_mx1_bot: 1e99,
        }
    }

    /// Whether MESA relaxes a star of `mass` (g) at all (`:3440-3443`).
    #[must_use]
    pub fn applies(&self, mass: f64) -> bool {
        mass / M_SUN >= self.controls.min_mass
    }
}

/// `L_nuc_burn_total / L_phot` of an accepted model (`report.f90:76-112`,
/// `star_utils.f90:1128-1157`): the nuclear heating `sum dm eps_nuc` over
/// the photosphere's luminosity, which `get_phot_info` takes as
/// `max(1, L(1))` erg s^-1 on every path (`:1149, 1185`).
///
/// # Errors
/// Under `op_split_burn`, where MESA takes the split burn's average in the
/// cells it burns alone (`report.f90:90-94`), not provided here.
pub fn lnuc_div_lphot(view: &RelaxView<'_>) -> Result<f64, String> {
    if view.cfg.op_split.is_some() {
        return Err("L_nuc_burn_total under op_split_burn (the split \
                    burn's average, report.f90:90-94) is not provided"
            .into());
    }
    let s = view.state;
    let mut lnuc = 0.0;
    for k in 0..s.n_zones() {
        lnuc += view.net.eps_nuc.val[k] * s.dm[k];
    }
    lnuc /= L_SUN;
    let l1 = if s.lum[0] > 1.0 { s.lum[0] } else { 1.0 };
    Ok(lnuc / (l1 / L_SUN))
}

impl RelaxOp for RelaxToRadiativeCore {
    fn name(&self) -> &'static str {
        "relax_to_radiative_core"
    }

    fn skip(&self, start: &State) -> Option<String> {
        // `:3440-3443`: MESA returns without relaxing.
        let mass = start.inner.m + start.dm.iter().sum::<f64>();
        (!self.applies(mass)).then(|| {
            format!(
                "star_mass {:.4} < pre_ms_check_radiative_core_min_mass {}",
                mass / M_SUN,
                self.controls.min_mass
            )
        })
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        // `before_evolve_relax_to_radiative_core` only calls
        // `setup_before_relax`: no step limit, no step cap. The check reads
        // `conv_mx1_bot`, which MESA always has.
        let _ = (ctl, start);
        cfg.conv_mx_rows = true;
        self.min_conv_mx1_bot = 1e99;
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let _ = edit;
        // `relax_to_radiative_core_check_model` (`:3500-3530`).
        if lnuc_div_lphot(view)? > self.controls.lnuc_div_l_limit {
            return Ok(RelaxAction::Finished);
        }
        let bot = view.row.conv_mx.map(|c| c[1]).ok_or(
            "conv_mx1_bot needs the mixing table's convective regions \
             (core_definition)",
        )?;
        if bot < self.min_conv_mx1_bot {
            self.min_conv_mx1_bot = bot;
        }
        Ok(
            if self.min_conv_mx1_bot < self.controls.start
                && bot > self.controls.stop
            {
                RelaxAction::Finished
            } else {
                RelaxAction::KeepGoing
            },
        )
    }
}

/// The outer boundary MESA sets for the relaxes after it creates a
/// pre-main-sequence star (`setup_for_relax_after_create_pre_ms_model`,
/// `init.f90:1126-1135`): `atm_option = 'T_tau'`, `atm_T_tau_relation =
/// 'Eddington'`, `atm_T_tau_opacity = 'fixed'` and `Pextra_factor = 2`,
/// with the run's `tau_factor` and surface mixing kept. The caller puts
/// the run's own boundary back after the last of those relaxes
/// (`done_relax_after_create_pre_ms_model`, `:1137-1142`).
#[must_use]
pub fn pre_ms_relax_surface(cfg: &StarConfig) -> Surface {
    let (tau_factor, surface_no_mixing) = match cfg.surface.t_tau() {
        Some(t) => (t.tau_factor, t.surface_no_mixing),
        None => (1.0, cfg.surface_no_mixing),
    };
    Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        opacity: TTauOpacity::Fixed,
        pextra_factor: 2.0,
        tau_factor,
        surface_no_mixing,
    })
}

/// `relax_mass_scale` (`relax.f90:2195-2336`): the star's mass is moved to
/// `new_mass` in steps of `dlgm_per_step` in `log10` mass, each scaling
/// every cell's mass by the same factor (`q` held, `xmstar` changed), once
/// the step has grown to near `change_mass_years_for_dt`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxMassScale {
    /// `new_mass` (Msun).
    pub new_mass: f64,
    /// `dlgm_per_step` (`star_job.defaults:1030`, `1d-3`).
    pub dlgm_per_step: f64,
    /// `change_mass_years_for_dt` (`star_job.defaults:1031`, `1`, yr).
    pub change_mass_years_for_dt: f64,
    /// `star_mass` (Msun), the operation's own scalar as MESA's.
    star_mass: f64,
    /// The age of the last accepted model (s), for the step it took.
    prev_age: f64,
}

impl RelaxMassScale {
    /// The operation to `new_mass` (Msun) with `dlgm_per_step` and
    /// `change_mass_years_for_dt` (yr).
    #[must_use]
    pub const fn new(
        new_mass: f64,
        dlgm_per_step: f64,
        change_mass_years_for_dt: f64,
    ) -> Self {
        Self {
            new_mass,
            dlgm_per_step,
            change_mass_years_for_dt,
            star_mass: f64::NAN,
            prev_age: f64::NAN,
        }
    }
}

/// `state` with every cell's mass scaled so the star's mass is
/// `new_mass` (Msun), the centre's mass held (`xmstar = mstar - M_center`
/// with `q` fixed).
fn scale_mass(state: &State, from_mass: f64, new_mass: f64) -> State {
    let mut s = state.clone();
    let f = (new_mass * M_SUN - s.inner.m) / (from_mass * M_SUN - s.inner.m);
    for dm in &mut s.dm {
        *dm *= f;
    }
    s
}

impl RelaxOp for RelaxMassScale {
    fn name(&self) -> &'static str {
        "relax_mass_scale"
    }

    fn skip(&self, start: &State) -> Option<String> {
        // `:2219-2224`.
        let mass = (start.inner.m + start.dm.iter().sum::<f64>()) / M_SUN;
        ((self.new_mass - mass).abs() <= 1e-12 * self.new_mass)
            .then(|| format!("star_mass {mass} is new_mass"))
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        // `:2213-2217`.
        if self.new_mass <= 0.0 {
            return Err(format!("invalid new_mass {}", self.new_mass));
        }
        if !(self.dlgm_per_step > 0.0 && self.change_mass_years_for_dt > 0.0) {
            return Err(format!(
                "dlgm_per_step {} and change_mass_years_for_dt {} must be positive",
                self.dlgm_per_step, self.change_mass_years_for_dt
            ));
        }
        self.star_mass = (start.inner.m + start.dm.iter().sum::<f64>()) / M_SUN;
        self.prev_age = start.age;
        // `eps_mdot_factor = 0` (`:2242-2243`); `max_years_for_timestep`
        // alone (`:2245-2247`), `max_timestep` kept.
        cfg.eps_mdot_factor = 0.0;
        cfg.mesa_controls.max_years_for_timestep =
            self.change_mass_years_for_dt;
        cfg.max_dt_yr = self.change_mass_years_for_dt;
        // `before_evolve_relax_mass_scale` (`:2261-2272`); its
        // `max_model_number = -111` is never read ([`RelaxControls`]).
        ctl.dt_next = Some(self.change_mass_years_for_dt * YEAR);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        // `relax_mass_scale_check_model` (`:2283-2336`).
        let dt = view.state.age - self.prev_age;
        self.prev_age = view.state.age;
        let mut dlgm = self.dlgm_per_step;
        if self.star_mass < 0.01 {
            dlgm *= 0.1;
        }
        if (self.star_mass - self.new_mass).abs() < 1e-12 * self.new_mass {
            edit.state =
                Some(scale_mass(view.state, self.star_mass, self.new_mass));
            self.star_mass = self.new_mass;
            return Ok(RelaxAction::Finished);
        }
        if dt < self.change_mass_years_for_dt * YEAR * 0.9 {
            return Ok(RelaxAction::KeepGoing);
        }
        // `safe_log10` (`math_lib`): `log10(max(1d-99, x))`.
        let lg = Exact::log10(self.star_mass.max(1e-99));
        let next = if self.new_mass < self.star_mass {
            Exact::exp10(lg - dlgm).max(self.new_mass)
        } else {
            Exact::exp10(lg + dlgm).min(self.new_mass)
        };
        edit.state = Some(scale_mass(view.state, self.star_mass, next));
        self.star_mass = next;
        Ok(RelaxAction::KeepGoing)
    }
}
