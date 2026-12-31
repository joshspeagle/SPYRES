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

use std::path::Path;
use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{L_SUN, M_SUN, YEAR};
use crate::hooks::{OtherTorqueRule, OtherTorqueView};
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
        tau_base: TTauRelation::Eddington.tau_base(),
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
    /// `set_rho_to_dm_div_dV` (`&controls`, MESA's default `.true.`): MESA
    /// sets each cell's density to `dm / dV` at the start of every step
    /// (`evolve.f90:1854-1857`), so after a scaling each cell keeps its
    /// volume and its density rises with its mass, at fixed `T`; the cell's
    /// entropy falls and the star contracts. `true` from [`Self::new`].
    pub rho_from_volume: bool,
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
            rho_from_volume: true,
            star_mass: f64::NAN,
            prev_age: f64::NAN,
        }
    }
}

/// `state` with every cell's mass scaled so the star's mass is
/// `new_mass` (Msun), the centre's mass held (`xmstar = mstar - M_center`
/// with `q` fixed).
///
/// With `rho_from_volume` each cell's density is then `dm / dV` from its
/// unchanged faces, as MESA's next `prepare_for_new_step` sets it
/// (`evolve.f90:1854-1857`); that also follows the last scaling, which
/// MESA's next evolve step starts from.
fn scale_mass(
    state: &State,
    from_mass: f64,
    new_mass: f64,
    rho_from_volume: bool,
) -> State {
    let mut s = state.clone();
    let f = (new_mass * M_SUN - s.inner.m) / (from_mass * M_SUN - s.inner.m);
    for dm in &mut s.dm {
        *dm *= f;
    }
    if rho_from_volume {
        crate::relax_core::set_rho_to_dm_div_dv(&mut s);
    }
    s
}

impl RelaxOp for RelaxMassScale {
    fn name(&self) -> &'static str {
        "relax_mass_scale"
    }

    fn progress_target(&self) -> Option<f64> {
        Some(self.new_mass)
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
            edit.state = Some(scale_mass(
                view.state,
                self.star_mass,
                self.new_mass,
                self.rho_from_volume,
            ));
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
        edit.state = Some(scale_mass(
            view.state,
            self.star_mass,
            next,
            self.rho_from_volume,
        ));
        self.star_mass = next;
        Ok(RelaxAction::KeepGoing)
    }
}

/// Decision of one [`relax_mass_step`] check (`relax.f90:240-310`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelaxMassDecision {
    /// Within `1e-4 * new_mass` (or `|mdot| < 1e-50`); stop relaxing.
    Finished,
    /// Continue with the given mass-change rate (`Msun yr^-1`).
    Continue {
        /// Prescribed `mass_change` (`Msun yr^-1`, negative for loss).
        mdot_msun_yr: f64,
        /// MESA's `s% max_timestep = abs(new_mass - s% mstar) / mdot`
        /// (`star/private/relax.f90:294`): `Some` when adding mass
        /// (`mdot > 0`), `None` when removing mass (`mdot < 0`, where MESA
        /// writes a negative `max_timestep` that disables the cap).
        max_dt_s: Option<f64>,
    },
}

/// Evaluates one accepted model of `relax_mass_check_model`
/// (`star/private/relax.f90:240-310`), including the mass-dependent default
/// `lg_max_abs_mdot`, 12-step `1.1^(model - 12)` ramp, and `0.05 * mstar / dt`
/// cap.
///
/// Deliberate difference from MESA: passing the next step (`dt_next_s`) in
/// `((new_mass_g - mstar_g) / dt_next_s)` lands on `new_mass` without
/// overshoot, whereas MESA's `relax_mass_check_model` runs before
/// `pick_next_timestep` and divides by the step just taken.
#[must_use]
pub fn relax_mass_step(
    mstar_g: f64,
    new_mass_g: f64,
    dt_next_s: f64,
    dt_s: f64,
    model_number: u64,
    lg_max_abs_mdot: f64,
) -> RelaxMassDecision {
    let max_abs_mdot =
        crate::winds::relax_max_abs_mdot(mstar_g / M_SUN, lg_max_abs_mdot);
    let abs_diff = (mstar_g - new_mass_g).abs();
    let mut mdot =
        ((new_mass_g - mstar_g) / dt_next_s).clamp(-max_abs_mdot, max_abs_mdot);
    if abs_diff < 1e-4 * new_mass_g || mdot.abs() < 1e-50 {
        return RelaxMassDecision::Finished;
    }
    let max_dt_s = if mdot > 0.0 {
        Some(abs_diff / mdot)
    } else {
        None
    };
    let ramp: u64 = 12;
    if model_number < ramp {
        #[allow(clippy::cast_precision_loss)]
        let exp = (model_number as f64) - (ramp as f64);
        mdot *= Exact::pow(1.1, exp);
    }
    if dt_s > 0.0 && mdot.abs() * dt_s > 0.05 * mstar_g {
        mdot = (0.05 * mstar_g / dt_s).copysign(mdot);
    }
    RelaxMassDecision::Continue {
        mdot_msun_yr: mdot / (M_SUN / YEAR),
        max_dt_s,
    }
}

/// `relax_mass` (`star/private/relax.f90:126-313`): gradually changes total
/// stellar mass to `new_mass` (`Msun`) at up to `10^lg_max_abs_mdot`
/// (`Msun yr^-1`), with `varcontrol_target = 1e-3`, `eps_mdot_factor = 0`,
/// winds off, initial `dt_next = min(dt_next, 1e4 yr)`, and post-relax
/// `dt_next = 0.1 * starting_dt_next`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxMass {
    /// Target mass `new_mass` (`Msun`).
    pub new_mass: f64,
    /// `lg_max_abs_mdot` (`log10(Msun yr^-1)`; `<= -100` uses MESA's
    /// mass-dependent default).
    pub lg_max_abs_mdot: f64,
    /// `set_rho_to_dm_div_dV` (`&controls`, MESA's default `.true.`): the
    /// relax ends within `1d-4` of `new_mass` and scales every cell's mass
    /// to it (`relax.f90:280-283`, `:195-196`); MESA's next step then sets
    /// each density to `dm / dV` (`evolve.f90:1854-1857`), as here when on.
    /// `true` from [`Self::new`].
    pub rho_from_volume: bool,
    /// Age of the previous accepted model (s).
    prev_age: f64,
}

impl RelaxMass {
    /// Creates a `RelaxMass` operation targeting `new_mass` (`Msun`).
    #[must_use]
    pub const fn new(new_mass: f64, lg_max_abs_mdot: f64) -> Self {
        Self {
            new_mass,
            lg_max_abs_mdot,
            rho_from_volume: true,
            prev_age: f64::NAN,
        }
    }

    /// Computes the target mass (`Msun`) for
    /// `star_relax_mass_to_remove_H_env` (`star/public/star_lib.f90:1271-1287`):
    /// `he_core_mass + extra_mass_msun`.
    ///
    /// # Errors
    /// Returns any error from [`crate::report::Report::he_core_mass`].
    pub fn target_for_remove_h_env(
        state: &State,
        species: &crate::species::Species,
        extra_mass_msun: f64,
        report_ctl: crate::report::ReportControls,
    ) -> Result<f64, String> {
        let he = crate::report::Report::new(state, species, &[], report_ctl)
            .he_core_mass()
            .map_err(|e| e.to_string())?;
        Ok(he + extra_mass_msun)
    }
}

impl RelaxOp for RelaxMass {
    fn name(&self) -> &'static str {
        "relax_mass"
    }

    fn progress_target(&self) -> Option<f64> {
        Some(self.new_mass)
    }

    fn skip(&self, start: &State) -> Option<String> {
        // `relax.f90:146-151`.
        let mass = (start.inner.m + start.dm.iter().sum::<f64>()) / M_SUN;
        ((self.new_mass - mass).abs() < 1e-12 * self.new_mass)
            .then(|| format!("star_mass {mass} is new_mass"))
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        // `relax.f90:157-186, 215-216`.
        if !(self.new_mass.is_finite() && self.new_mass > 0.0) {
            return Err(format!("invalid new_mass {}", self.new_mass));
        }
        self.prev_age = start.age;
        cfg.varcontrol_target = 1e-3;
        cfg.eps_mdot_factor = 0.0;
        cfg.external_mass_change = true;
        // MESA overwrites `s% max_timestep` inside `relax_mass_check_model`
        // (`relax.f90:294`) and restores it on exit (`do_internal_evolve`
        // `:4197, 4254`); clear it here so mass loss is not clamped by the
        // outer run's `max_timestep` (mass gain sets `edit.max_dt` per step).
        cfg.mesa_controls.max_timestep = 0.0;
        ctl.dt_next = Some(start.dt.min(1e4 * YEAR));
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let dt_s = view.state.age - self.prev_age;
        self.prev_age = view.state.age;
        let mstar_g: f64 =
            view.state.inner.m + view.state.dm.iter().sum::<f64>();
        let new_mass_g = self.new_mass * M_SUN;
        match relax_mass_step(
            mstar_g,
            new_mass_g,
            view.state.dt,
            dt_s,
            view.state.model_number,
            self.lg_max_abs_mdot,
        ) {
            RelaxMassDecision::Finished => {
                edit.mass_change_msun_yr = Some(0.0);
                edit.state = Some(scale_mass(
                    view.state,
                    mstar_g / M_SUN,
                    self.new_mass,
                    self.rho_from_volume,
                ));
                Ok(RelaxAction::Finished)
            }
            RelaxMassDecision::Continue {
                mdot_msun_yr,
                max_dt_s,
            } => {
                edit.mass_change_msun_yr = Some(mdot_msun_yr);
                edit.max_dt = max_dt_s;
                Ok(RelaxAction::KeepGoing)
            }
        }
    }

    fn post_dt(&self, _relax_dt: f64, start_dt: f64) -> f64 {
        // MESA's `save_stuff`/`restore_stuff` restore `dt_next` before
        // `relax.f90:188`, so `min(dt_next, starting_dt_next) * 0.1` is always
        // `0.1 * start_dt`.
        0.1 * start_dt
    }
}

/// `relax_to_xaccrete` (`star/private/relax.f90:550-684`, called for
/// `relax_initial_to_xaccrete` at `star/job/run_star_support.f90:2241-2244`):
/// over `num_steps` models, each accepted model's composition moves toward
/// the accreted one, `xa = (1 - f) xa + f xa_accrete` in every cell with
/// `f = (n / num_steps)^2` at the relax's model `n` (`:660-668`), and the
/// relax ends at model `num_steps` (`:673-677`), where `f = 1`. Burning
/// and mixing are off (`:599-602`); the run's next step is put back
/// (`:615`). MESA's `do_element_diffusion = .false.` there sets a local
/// copy only (`:603-604`), so diffusion stays as the run has it.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxToXaccrete {
    /// `num_steps_to_relax_composition` (`star_job.defaults:892`, `100`).
    pub num_steps: u64,
    /// `get_xa_for_accretion`'s mass fractions, in the state's species
    /// order (`adjust_xyz.f90:910-947`,
    /// [`crate::accretion::AccretionComposition::xa`]).
    pub xa: Vec<f64>,
}

impl RelaxToXaccrete {
    /// The relax over `num_steps` models to mass fractions `xa`.
    ///
    /// # Errors
    /// `num_steps <= 0`, which MESA refuses (`relax.f90:578-582`).
    pub fn new(num_steps: i64, xa: Vec<f64>) -> Result<Self, String> {
        match u64::try_from(num_steps) {
            Ok(n) if n > 0 => Ok(Self { num_steps: n, xa }),
            _ => Err(format!(
                "invalid num_steps_to_use to relax_to_xaccrete {num_steps} (relax.f90:578-582)"
            )),
        }
    }

    /// `relax_to_xaccrete_check_model`'s blend (`relax.f90:660-668`): the
    /// fraction `f = (model / num_steps)^2` and `x` moved to `f` of the
    /// way to [`Self::xa`], in place.
    fn blend(
        &self,
        model: u64,
        x: &mut spyres_next_engine::state::SpeciesMajor,
    ) {
        #[allow(clippy::cast_precision_loss)]
        let frac = {
            let f = model as f64 / self.num_steps as f64;
            f * f
        };
        for k in 0..x.n_zones() {
            for (j, &t) in self.xa.iter().enumerate() {
                let v = x.get(j, k);
                x.set(j, k, (1.0 - frac) * v + frac * t);
            }
        }
    }
}

impl RelaxOp for RelaxToXaccrete {
    fn name(&self) -> &'static str {
        "relax_to_xaccrete"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = cfg;
        if self.xa.len() != start.x.n_species() {
            return Err(format!(
                "relax_to_xaccrete: {} accreted mass fractions for {} species",
                self.xa.len(),
                start.x.n_species()
            ));
        }
        // `dxdt_nuc_factor = 0` and `mix_factor = 0` (`relax.f90:599-602`);
        // `restore_at_end` puts back the next step (`:609-615`).
        ctl.burn_composition = false;
        ctl.mixing = false;
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let n = view.state.model_number;
        let mut st = view.state.clone();
        self.blend(n, &mut st.x);
        edit.state = Some(st);
        Ok(if n >= self.num_steps {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

#[cfg(test)]
mod relax_to_xaccrete_tests {
    use super::*;

    #[test]
    fn relax_to_xaccrete_blends_by_the_square_of_the_step_fraction_and_ends_on_the_target(
    ) {
        let op = RelaxToXaccrete::new(4, vec![0.0, 1.0]).unwrap();
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(2, 2);
        for k in 0..2 {
            x.set(0, k, 1.0);
        }
        // Model 1 of 4: f = 1/16.
        op.blend(1, &mut x);
        assert_eq!(x.get(0, 0), 1.0 - 1.0 / 16.0);
        assert_eq!(x.get(1, 1), 1.0 / 16.0);
        // Model 4 of 4: f = 1, the target exactly.
        op.blend(4, &mut x);
        assert_eq!((x.get(0, 0), x.get(1, 0)), (0.0, 1.0));
        assert!(RelaxToXaccrete::new(0, vec![1.0]).is_err());
    }
}

#[cfg(test)]
mod relax_mass_tests {
    use super::*;

    #[test]
    fn relax_mass_step_matches_ramp_cap_and_stop_oracles() {
        let mstar = 1.0 * M_SUN;
        let target = 0.15 * M_SUN;
        let dt_next = 1e2 * YEAR;
        let dt = 1e2 * YEAR;
        // Explicit lg_max_abs_mdot = -7 -> max |mdot| = 1e-7 Msun/yr.
        // At model 12 (past ramp), un-capped and below 0.05*mstar/dt.
        match relax_mass_step(mstar, target, dt_next, dt, 12, -7.0) {
            RelaxMassDecision::Continue { mdot_msun_yr, .. } => {
                assert!((mdot_msun_yr + 1e-7).abs() < 1e-20, "{mdot_msun_yr}");
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        // Ramp at model 6: multiplied by 1.1^(6 - 12).
        match relax_mass_step(mstar, target, dt_next, dt, 6, -7.0) {
            RelaxMassDecision::Continue { mdot_msun_yr, .. } => {
                let expect = -1e-7 * Exact::pow(1.1, -6.0);
                assert!((mdot_msun_yr - expect).abs() < 1e-20);
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        // 0.05 * mstar / dt cap: default lg_max_abs_mdot (-100) at 1 Msun
        // gives 1e-3 Msun/yr; with dt = 1e3 yr, 0.05*1/1e3 = 5e-5 Msun/yr caps it.
        match relax_mass_step(mstar, target, 1.0 * YEAR, 1e3 * YEAR, 12, -100.0)
        {
            RelaxMassDecision::Continue { mdot_msun_yr, .. } => {
                assert!((mdot_msun_yr + 5e-5).abs() < 1e-18, "{mdot_msun_yr}");
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        // Stop tolerance: |mstar - new_mass| < 1e-4 * new_mass.
        let near = target * (1.0 + 5e-5);
        assert_eq!(
            relax_mass_step(near, target, dt_next, dt, 12, -7.0),
            RelaxMassDecision::Finished
        );
    }

    #[test]
    fn relax_mass_configure_skip_and_post_dt() {
        let mut s = State::default();
        s.dm = vec![0.15 * M_SUN];
        s.dt = 1e6 * YEAR;
        let op = RelaxMass::new(0.15, -7.0);
        assert!(op.skip(&s).is_some());

        let mut op2 = RelaxMass::new(0.5, -7.0);
        assert!(op2.skip(&s).is_none());
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let mut ctl = RelaxControls::mesa();
        op2.configure(&mut cfg, &mut ctl, &s).expect("configure");
        assert!((cfg.varcontrol_target - 1e-3).abs() < 1e-16);
        assert_eq!(cfg.eps_mdot_factor, 0.0);
        assert!(cfg.external_mass_change);
        assert_eq!(ctl.dt_next, Some(1e4 * YEAR));
        assert!((op2.post_dt(100.0, 50.0) - 5.0).abs() < 1e-14);
        assert!((op2.post_dt(20.0, 50.0) - 5.0).abs() < 1e-14);
    }

    /// A three-cell state (surface first) whose densities are `dm / dV`
    /// of its faces, as MESA's start of step leaves them.
    pub(super) fn consistent_state() -> State {
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor};
        let mut s = State {
            dm: vec![1e33, 2e33, 4e33],
            ln_rho: vec![0.0; 3],
            ln_t: vec![12.0, 13.0, 14.0],
            ln_r: vec![Exact::ln(3e11), Exact::ln(2e11), Exact::ln(1e11)],
            lum: vec![1e38; 3],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 3),
            age: 0.0,
            dt: 0.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        crate::relax_core::set_rho_to_dm_div_dv(&mut s);
        s
    }

    #[test]
    fn mass_scaling_with_rho_from_volume_raises_every_density_by_the_mass_factor(
    ) {
        // Faces held, `dm` scaled by `f`: `rho = f dm / dV = f rho_old`
        // (`evolve.f90:1854-1857`).
        let s0 = consistent_state();
        let m0 = s0.dm.iter().sum::<f64>() / M_SUN;
        let m1 = m0 * 1.01;
        let f = m1 / m0;
        let s = scale_mass(&s0, m0, m1, true);
        assert_eq!(s.ln_r, s0.ln_r);
        assert_eq!(s.ln_t, s0.ln_t);
        for k in 0..3 {
            let want = Exact::exp(s0.ln_rho[k]) * f;
            let got = Exact::exp(s.ln_rho[k]);
            assert!((got - want).abs() <= 1e-14 * want, "cell {k}");
        }
        // Without it each cell keeps its density.
        assert_eq!(scale_mass(&s0, m0, m1, false).ln_rho, s0.ln_rho);
    }

    #[test]
    fn relax_mass_and_relax_mass_scale_set_rho_from_volume_by_default() {
        assert!(RelaxMassScale::new(250.0, 2e-3, 1e-2).rho_from_volume);
        assert!(RelaxMass::new(0.15, -3.0).rho_from_volume);
    }

    #[test]
    fn relax_mass_removing_mass_clears_max_timestep_and_leaves_no_step_cap() {
        let mut s = State::default();
        s.dm = vec![1.0 * M_SUN];
        s.dt = 1e4 * YEAR;
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.0);
        cfg.mesa_controls.max_timestep = 1.0e7;
        cfg.mesa_controls.max_years_for_timestep = 1.0e5;
        let mut ctl = RelaxControls::mesa();
        let mut op = RelaxMass::new(0.5, -2.0);
        op.configure(&mut cfg, &mut ctl, &s).expect("configure");
        assert_eq!(cfg.mesa_controls.max_timestep, 0.0);
        assert_eq!(cfg.mesa_controls.max_years_for_timestep, 1.0e5);
        match relax_mass_step(1.0 * M_SUN, 0.5 * M_SUN, 1.0e8, 1.0e8, 12, -2.0)
        {
            RelaxMassDecision::Continue { max_dt_s, .. } => {
                assert_eq!(max_dt_s, None);
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
    }

    #[test]
    fn relax_mass_adding_mass_caps_step_to_mass_diff_over_mdot() {
        let mstar = 1.0 * M_SUN;
        let target = 1.5 * M_SUN;
        // Post-max_abs_mdot, pre-ramp rate: 1e-2 Msun/yr = 1e-2 * M_SUN / YEAR.
        let expected_mdot = 1.0e-2 * M_SUN / YEAR;
        let expected_cap = (target - mstar) / expected_mdot;
        match relax_mass_step(mstar, target, 1.0e6, 1.0e6, 4, -2.0) {
            RelaxMassDecision::Continue { max_dt_s, .. } => {
                let cap = max_dt_s.expect("cap when adding mass");
                assert!(
                    (cap - expected_cap).abs() <= 1.0e-12 * expected_cap,
                    "got {cap:e} want {expected_cap:e}"
                );
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        let mut s = State::default();
        s.dm = vec![mstar];
        s.dt = 1.0e6;
        s.age = 1.0e6;
        s.model_number = 4;
        let mut op = RelaxMass::new(1.5, -2.0);
        op.prev_age = 0.0;
        let mut edit = RelaxEdit::default();
        let sp =
            crate::species::Species::of_net_name("basic.net").expect("species");
        let derived = spyres_next_engine::state::Derived::default();
        let net = spyres_next_engine::micro::NetOut::default();
        let row = crate::run::HistoryRow::default();
        let cfg = StarConfig::new("basic.net", 0.02, 1.0);
        let view = RelaxView {
            state: &s,
            species: &sp,
            derived: &derived,
            net: &net,
            row: &row,
            cfg: &cfg,
        };
        let act = op.check(&view, &mut edit).expect("check");
        assert_eq!(act, RelaxAction::KeepGoing);
        let cap = edit.max_dt.expect("edit.max_dt");
        assert!(
            (cap - expected_cap).abs() <= 1.0e-12 * expected_cap,
            "got {cap:e} want {expected_cap:e}"
        );
    }

    #[test]
    fn relax_mass_restores_caller_max_timestep_on_every_exit() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.0);
        cfg.mesa_controls.max_timestep = 1.0e7;
        // (a) Skip exit: star already at new_mass.
        let mut s = State::default();
        s.dm = vec![1.0 * M_SUN];
        let mut op_skip = RelaxMass::new(1.0, -2.0);
        let (_, end_cfg) =
            crate::relax::relax::<Exact>(&cfg, s.clone(), &mut op_skip)
                .expect("skip exit");
        assert_eq!(cfg.mesa_controls.max_timestep, 1.0e7);
        assert_eq!(end_cfg.mesa_controls.max_timestep, 1.0e7);
        // (b) Error exit: invalid negative target mass.
        let mut op_err = RelaxMass::new(-1.0, -2.0);
        assert!(crate::relax::relax::<Exact>(&cfg, s, &mut op_err).is_err());
        assert_eq!(cfg.mesa_controls.max_timestep, 1.0e7);
        // (c) Normal completed exit on a tiny toy model (1 step within 1e-4).
        let toy =
            spyres_next_toy::ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        start.dt = 1.0e3;
        let m0 = (start.inner.m + start.dm.iter().sum::<f64>()) / M_SUN;
        let mut op_done = RelaxMass::new(m0 * (1.0 - 5.0e-5), -2.0);
        let (_, done_cfg) =
            crate::relax::relax::<Exact>(&cfg, start, &mut op_done)
                .expect("completed relax exit");
        assert_eq!(cfg.mesa_controls.max_timestep, 1.0e7);
        assert_eq!(done_cfg.mesa_controls.max_timestep, 1.0e7);
    }
}

/// Cell-center exterior mass fraction `xq` (surface first), matching MESA's
/// `relax.f90:489-492, 935-938, 1185-1188`.
///
/// # Errors
/// Empty `dm`, non-finite or non-positive total mass, or negative `dm`.
pub fn cell_center_xq(dm: &[f64]) -> Result<Vec<f64>, String> {
    if dm.is_empty() {
        return Err("cell_center_xq: empty mesh".to_owned());
    }
    let mut total = 0.0;
    for (k, &d) in dm.iter().enumerate() {
        if !d.is_finite() || d < 0.0 {
            return Err(format!(
                "cell_center_xq: invalid cell mass dm[{k}] = {d:e}"
            ));
        }
        total += d;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(format!(
            "cell_center_xq: non-positive total mass {total:e}"
        ));
    }
    let mut xq = Vec::with_capacity(dm.len());
    let mut prev_dq = dm[0] / total;
    let mut cur = 0.5 * prev_dq;
    xq.push(cur);
    for &d in &dm[1..] {
        let dq = d / total;
        cur += 0.5 * (dq + prev_dq);
        xq.push(cur);
        prev_dq = dq;
    }
    Ok(xq)
}

/// Piecewise-monotone cubic Hermite profile matching MESA's `interp_pm`
/// (`interp_1d_pm.f90`) with endpoint clamping matching `interp_values`.
/// Uses [`crate::conv_speed::pm_slopes`] for `n >= 4`, linear interpolation
/// for `n == 2`, constant for `n == 1`, and monotone three-point slopes for
/// `n == 3`.
#[derive(Debug, Clone, PartialEq)]
pub struct PmProfile {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl PmProfile {
    /// Builds a validated profile from strictly increasing knots `x` and
    /// values `y`.
    ///
    /// # Errors
    /// Empty inputs, mismatched lengths, non-finite values, or non-increasing
    /// `x`.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, String> {
        let n = x.len();
        if n == 0 {
            return Err("PmProfile: empty table".to_owned());
        }
        if y.len() != n {
            return Err(format!(
                "PmProfile: length mismatch ({n} x knots vs {} y values)",
                y.len()
            ));
        }
        for i in 0..n {
            if !x[i].is_finite() || !y[i].is_finite() {
                return Err(format!(
                    "PmProfile: non-finite entry at row {i} \
                     (x={:e}, y={:e})",
                    x[i], y[i]
                ));
            }
            if i > 0 && x[i] <= x[i - 1] {
                return Err(format!(
                    "PmProfile: x must be strictly increasing at row {i} \
                     ({:e} <= {:e})",
                    x[i],
                    x[i - 1]
                ));
            }
        }
        let d = match n {
            1 => vec![0.0],
            2 => {
                let s = (y[1] - y[0]) / (x[1] - x[0]);
                vec![s, s]
            }
            3 => {
                let h0 = x[1] - x[0];
                let h1 = x[2] - x[1];
                let s0 = (y[1] - y[0]) / h0;
                let s1 = (y[2] - y[1]) / h1;
                let end = |sa: f64, sb: f64, ha: f64, hb: f64| {
                    let p = sa * (1.0 + ha / (ha + hb)) - sb * ha / (ha + hb);
                    if p * sa <= 0.0 {
                        0.0
                    } else if p.abs() > 2.0 * sa.abs() {
                        2.0 * sa
                    } else {
                        p
                    }
                };
                let p = (s0 * h1 + s1 * h0) / (h0 + h1);
                let d1 = (1.0_f64.copysign(s0) + 1.0_f64.copysign(s1))
                    * s0.abs().min(s1.abs()).min(0.5 * p.abs());
                vec![end(s0, s1, h0, h1), d1, end(s1, s0, h1, h0)]
            }
            _ => crate::conv_speed::pm_slopes(&x, &y),
        };
        Ok(Self { x, y, d })
    }

    /// Outermost knot `x` coordinate.
    #[must_use]
    pub fn x_min(&self) -> f64 {
        self.x[0]
    }

    /// Innermost knot `x` coordinate.
    #[must_use]
    pub fn x_max(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// Node values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.y
    }

    /// Evaluates the interpolant at `xq`, clamping outside
    /// `[x_min(), x_max()]`.
    #[must_use]
    pub fn eval_at(&self, xq: f64) -> f64 {
        let n = self.x.len();
        if n == 1 || xq <= self.x[0] {
            return self.y[0];
        }
        if xq >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let i = self.x.partition_point(|&v| v <= xq) - 1;
        let h = self.x[i + 1] - self.x[i];
        let t = (xq - self.x[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.y[i]
            + h10 * h * self.d[i]
            + h01 * self.y[i + 1]
            + h11 * h * self.d[i + 1]
    }
}

fn parse_fortran_f64(tok: &str, label: &str) -> Result<f64, String> {
    let val = tok
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| format!("{label}: invalid float {tok:?} ({e})"))?;
    if !val.is_finite() {
        return Err(format!("{label}: non-finite value {tok:?}"));
    }
    Ok(val)
}

/// Reads a MESA scalar relax profile (`run_star_support.f90:2875-2950`):
/// header `num_pts`, followed by `num_pts` rows `xq value`.
///
/// # Errors
/// Missing/unreadable file, malformed header or row, wrong row count,
/// non-finite values, or non-increasing `xq`.
pub fn parse_scalar_profile(path: &Path) -> Result<PmProfile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    parse_scalar_profile_str(&text, &path.display().to_string())
}

/// Parses a MESA scalar relax profile from text.
///
/// # Errors
/// Malformed header or row, wrong row count, non-finite values, or
/// non-increasing `xq`.
pub fn parse_scalar_profile_str(
    text: &str,
    label: &str,
) -> Result<PmProfile, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| format!("{label}: empty profile file"))?;
    let n_tok = header
        .split_whitespace()
        .next()
        .ok_or_else(|| format!("{label}: missing num_pts header"))?;
    let n: usize = n_tok
        .parse()
        .map_err(|e| format!("{label}: invalid num_pts {n_tok:?} ({e})"))?;
    if n == 0 {
        return Err(format!("{label}: num_pts must be > 0"));
    }
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for row in 0..n {
        let line = lines.next().ok_or_else(|| {
            format!("{label}: expected {n} rows, ended after {row}")
        })?;
        let mut it = line.split_whitespace();
        let x_tok = it.next().ok_or_else(|| {
            format!("{label}: row {row} missing xq coordinate")
        })?;
        let y_tok = it
            .next()
            .ok_or_else(|| format!("{label}: row {row} missing value"))?;
        let rlabel = format!("{label} row {row}");
        x.push(parse_fortran_f64(x_tok, &rlabel)?);
        y.push(parse_fortran_f64(y_tok, &rlabel)?);
    }
    PmProfile::new(x, y).map_err(|e| format!("{label}: {e}"))
}

/// Reads a MESA composition relax profile (`run_star_support.f90:2793-2860`):
/// header `num_pts num_species`, followed by `num_pts` rows
/// `xq xa(1..num_species)`.
///
/// # Errors
/// Missing/unreadable file, species mismatch, malformed header or row, wrong
/// row count, non-finite values, or non-increasing `xq`.
pub fn parse_composition_profile(
    path: &Path,
    expected_species: usize,
) -> Result<Vec<PmProfile>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    parse_composition_profile_str(
        &text,
        expected_species,
        &path.display().to_string(),
    )
}

/// MESA `adjust_mesh.f90:68-69` / `net_eval.f90:801-849` target-row limits.
/// Rows with `|sum(X) - 1.0| > TARGET_ROW_SUM_ERR_LIMIT` or
/// `sum(|X|) > TARGET_ROW_ABS_SUM_LIMIT` are rejected on read; smaller errors
/// are normalized onto the simplex and recorded on [`RelaxComposition`].
pub const TARGET_ROW_SUM_ERR_LIMIT: f64 = 1.0e-2;
/// Maximum allowed `sum(|X|)` for a composition-relax target row.
pub const TARGET_ROW_ABS_SUM_LIMIT: f64 = 10.0;

/// Validates and normalizes species-major target rows `[species][row]`.
///
/// Rejects non-finite values, `sum(|X|) > TARGET_ROW_ABS_SUM_LIMIT`, or
/// `|sum(X) - 1.0| > TARGET_ROW_SUM_ERR_LIMIT`, naming `label` and `row`.
/// Rows with smaller non-zero error are divided by `sum`; returns the largest
/// normalized `|sum(X) - 1.0|` error, or `None` when every row already summed
/// to `1.0`.
pub(crate) fn validate_and_normalize_target_rows(
    cols: &mut [Vec<f64>],
    label: &str,
) -> Result<Option<f64>, String> {
    let ns = cols.len();
    if ns == 0 {
        return Err(format!("{label}: empty species list"));
    }
    let n = cols[0].len();
    for (j, col) in cols.iter().enumerate() {
        if col.len() != n {
            return Err(format!(
                "{label}: species {j} has {} rows, expected {n}",
                col.len()
            ));
        }
    }
    let mut max_err: Option<f64> = None;
    for r in 0..n {
        let mut sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for col in cols.iter() {
            let v = col[r];
            if !v.is_finite() {
                return Err(format!(
                    "{label}: row {r} has non-finite target mass fraction \
                     {v:e}"
                ));
            }
            sum += v;
            abs_sum += v.abs();
        }
        if !sum.is_finite() || !abs_sum.is_finite() {
            return Err(format!(
                "{label}: row {r} has non-finite mass-fraction sum \
                 (sum={sum:e}, sum_abs={abs_sum:e})"
            ));
        }
        if abs_sum > TARGET_ROW_ABS_SUM_LIMIT {
            return Err(format!(
                "{label}: row {r} sum(|X|) = {abs_sum:.6e} exceeds limit \
                 {TARGET_ROW_ABS_SUM_LIMIT:.1}"
            ));
        }
        let err = (sum - 1.0).abs();
        if err > TARGET_ROW_SUM_ERR_LIMIT {
            return Err(format!(
                "{label}: row {r} |sum(X) - 1.0| = {err:.6e} (sum={sum:.6e}) \
                 exceeds limit {TARGET_ROW_SUM_ERR_LIMIT:.1e}"
            ));
        }
        if sum != 1.0 {
            for col in cols.iter_mut() {
                col[r] /= sum;
            }
            max_err = Some(max_err.map_or(err, |m| m.max(err)));
        }
    }
    Ok(max_err)
}

/// Validates and normalizes a `Vec<PmProfile>` sharing a common knot grid.
pub(crate) fn validate_and_normalize_target_profiles(
    profiles: &mut [PmProfile],
    label: &str,
) -> Result<Option<f64>, String> {
    if profiles.is_empty() {
        return Err(format!("{label}: empty species profiles"));
    }
    let x0 = &profiles[0].x;
    if !profiles.iter().all(|p| p.x == *x0) {
        return Err(format!(
            "{label}: target species profiles must share the same xq grid"
        ));
    }
    let mut cols: Vec<Vec<f64>> =
        profiles.iter().map(|p| p.y.clone()).collect();
    let max_err = validate_and_normalize_target_rows(&mut cols, label)?;
    if max_err.is_some() {
        let x = x0.clone();
        for (p, col) in profiles.iter_mut().zip(cols) {
            *p = PmProfile::new(x.clone(), col)
                .map_err(|e| format!("{label}: {e}"))?;
        }
    }
    Ok(max_err)
}

/// Reads a MESA composition relax profile and returns the largest normalized
/// row-sum error (`None` when every row already summed to `1.0`).
///
/// # Errors
/// Missing/unreadable file, species mismatch, malformed header or row, wrong
/// row count, non-finite values, non-increasing `xq`, or row-sum check failure
/// (`#2452`).
pub fn parse_composition_profile_with_norm(
    path: &Path,
    expected_species: usize,
) -> Result<(Vec<PmProfile>, Option<f64>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    parse_composition_profile_str_with_norm(
        &text,
        expected_species,
        &path.display().to_string(),
    )
}

/// Parses a MESA composition relax profile from text, returning the largest
/// normalized row-sum error (`None` when every row already summed to `1.0`).
///
/// # Errors
/// Species mismatch, malformed header or row, wrong row count, non-finite
/// values, non-increasing `xq`, or row-sum check failure (`#2452`).
pub fn parse_composition_profile_str_with_norm(
    text: &str,
    expected_species: usize,
    label: &str,
) -> Result<(Vec<PmProfile>, Option<f64>), String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| format!("{label}: empty composition profile file"))?;
    let mut hdr = header.split_whitespace();
    let n_tok = hdr
        .next()
        .ok_or_else(|| format!("{label}: missing num_pts header"))?;
    let s_tok = hdr
        .next()
        .ok_or_else(|| format!("{label}: missing num_species header"))?;
    let n: usize = n_tok
        .parse()
        .map_err(|e| format!("{label}: invalid num_pts {n_tok:?} ({e})"))?;
    let ns: usize = s_tok
        .parse()
        .map_err(|e| format!("{label}: invalid num_species {s_tok:?} ({e})"))?;
    if n == 0 {
        return Err(format!("{label}: num_pts must be > 0"));
    }
    if ns != expected_species {
        return Err(format!(
            "{label}: num_species = {ns}, expected {expected_species} \
             for active network"
        ));
    }
    let mut x = Vec::with_capacity(n);
    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); ns];
    for row in 0..n {
        let line = lines.next().ok_or_else(|| {
            format!("{label}: expected {n} rows, ended after {row}")
        })?;
        let mut it = line.split_whitespace();
        let x_tok = it.next().ok_or_else(|| {
            format!("{label}: row {row} missing xq coordinate")
        })?;
        let rlabel = format!("{label} row {row}");
        x.push(parse_fortran_f64(x_tok, &rlabel)?);
        for (j, col) in cols.iter_mut().enumerate() {
            let tok = it.next().ok_or_else(|| {
                format!("{label}: row {row} missing species column {j}")
            })?;
            col.push(parse_fortran_f64(tok, &rlabel)?);
        }
    }
    let max_err = validate_and_normalize_target_rows(&mut cols, label)?;
    let profs = cols
        .into_iter()
        .enumerate()
        .map(|(j, y)| {
            PmProfile::new(x.clone(), y)
                .map_err(|e| format!("{label} species {j}: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((profs, max_err))
}

/// Parses a MESA composition relax profile from text.
///
/// # Errors
/// Species mismatch, malformed header or row, wrong row count, non-finite
/// values, non-increasing `xq`, or row-sum check failure (`#2452`).
pub fn parse_composition_profile_str(
    text: &str,
    expected_species: usize,
    label: &str,
) -> Result<Vec<PmProfile>, String> {
    parse_composition_profile_str_with_norm(text, expected_species, label)
        .map(|(profs, _)| profs)
}

/// `do_relax_composition` (`star/private/relax.f90:316-545`): relaxes cell
/// mass fractions toward interpolated target profiles while burning, mixing,
/// and element diffusion are disabled.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxComposition {
    /// `num_steps_to_relax_composition` (`star_job.defaults:892`, `100`).
    pub num_steps: u64,
    /// `timescale_for_relax_composition` in **seconds**
    /// (`star_job.defaults:894`, `-1.0`; `< 0` uses the linear step-count
    /// ramp over `num_steps`).
    pub timescale_s: f64,
    /// Per-species target profiles over cell-center exterior mass fraction
    /// `xq`.
    pub profiles: Vec<PmProfile>,
    /// Largest normalized target row-sum error `|sum(X) - 1.0|` (`None` when
    /// every row already summed to `1.0`).
    pub max_norm_err: Option<f64>,
    prev_dt: Option<f64>,
}

impl RelaxComposition {
    /// Constructs a validated composition-relax operation.
    ///
    /// # Errors
    /// Non-finite `timescale_s`, `num_steps <= 0` when `timescale_s < 0`, or
    /// empty `profiles`.
    pub fn new(
        num_steps: i64,
        timescale_s: f64,
        mut profiles: Vec<PmProfile>,
    ) -> Result<Self, String> {
        if !timescale_s.is_finite() {
            return Err(format!(
                "timescale_for_relax_composition must be finite, \
                 got {timescale_s:e}"
            ));
        }
        if profiles.is_empty() {
            return Err("relax_composition: empty species profiles".to_owned());
        }
        let max_norm_err = validate_and_normalize_target_profiles(
            &mut profiles,
            "relax_composition",
        )?;
        let steps = if timescale_s < 0.0 {
            match u64::try_from(num_steps) {
                Ok(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "invalid num_steps_to_relax_composition {num_steps} \
                         (relax.f90:334-340)"
                    ));
                }
            }
        } else {
            u64::try_from(num_steps.max(0)).unwrap_or(0)
        };
        Ok(Self {
            num_steps: steps,
            timescale_s,
            profiles,
            max_norm_err,
            prev_dt: None,
        })
    }

    /// Attaches a pre-normalization row-sum error reported by the parser.
    #[must_use]
    pub const fn with_max_norm_err(mut self, err: Option<f64>) -> Self {
        if let Some(e) = err {
            self.max_norm_err = match self.max_norm_err {
                Some(cur) if cur > e => Some(cur),
                _ => Some(e),
            };
        }
        self
    }

    /// Largest normalized target row-sum error `|sum(X) - 1.0|`.
    #[must_use]
    pub const fn max_norm_err(&self) -> Option<f64> {
        self.max_norm_err
    }

    fn lambda(&self, model: u64, dt: f64) -> f64 {
        if self.timescale_s < 0.0 {
            #[allow(clippy::cast_precision_loss)]
            let denom = self.num_steps.saturating_sub(1).max(1) as f64;
            #[allow(clippy::cast_precision_loss)]
            let num = model.saturating_sub(1) as f64;
            (num / denom).clamp(0.0, 1.0)
        } else if self.timescale_s == 0.0 {
            1.0
        } else {
            (dt / self.timescale_s).clamp(0.0, 1.0)
        }
    }

    fn blend(
        &self,
        model: u64,
        dt: f64,
        dm: &[f64],
        x: &mut spyres_next_engine::state::SpeciesMajor,
    ) -> Result<f64, String> {
        if self.profiles.len() != x.n_species() {
            return Err(format!(
                "relax_composition: {} target species for {} state species",
                self.profiles.len(),
                x.n_species()
            ));
        }
        let xq = cell_center_xq(dm)?;
        let lam = self.lambda(model, dt);
        for (k, &q) in xq.iter().enumerate() {
            let mut sum = 0.0_f64;
            for (j, prof) in self.profiles.iter().enumerate() {
                let mut target = prof.eval_at(q);
                // Enforce non-negative mass fractions against tiny cubic
                // overshoot (~ -1e-115; `relax.f90:497-502`).
                if target < 0.0 {
                    target = 0.0;
                }
                let cur = x.get(j, k);
                let v = (1.0 - lam) * cur + lam * target;
                x.set(j, k, v);
                sum += v;
            }
            // MESA `adjust_xa` (`relax.f90:478-509`) relies on
            // `adjust_mesh.f90:109` (`clean_up_fractions`); normalizing per
            // cell keeps `sum(X) == 1` even when remesh is deferred.
            if !(sum.is_finite() && sum > 0.0) {
                return Err(format!(
                    "relax_composition: cell {k} blended mass-fraction sum is \
                     non-positive or non-finite ({sum:e})"
                ));
            }
            for j in 0..self.profiles.len() {
                x.set(j, k, x.get(j, k) / sum);
            }
        }
        Ok(lam)
    }
}

impl RelaxOp for RelaxComposition {
    fn name(&self) -> &'static str {
        "relax_composition"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        if self.profiles.len() != start.x.n_species() {
            return Err(format!(
                "relax_composition: {} target species for {} state species",
                self.profiles.len(),
                start.x.n_species()
            ));
        }
        // `relax.f90:369-376`: disable burning, mixing, and element
        // diffusion for the relax; `relax_config` restores evolution settings
        // afterward.
        cfg.diffusion = None;
        ctl.burn_composition = false;
        ctl.mixing = false;
        self.prev_dt = None;
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let model = view.state.model_number;
        let dt = view.state.dt;
        let mut st = view.state.clone();
        self.blend(model, dt, &st.dm, &mut st.x)?;
        edit.state = Some(st);
        let done = if self.timescale_s < 0.0 {
            model >= self.num_steps
        } else {
            model > 1
                && dt > self.timescale_s
                && self.prev_dt.is_some_and(|p| p > self.timescale_s)
        };
        self.prev_dt = Some(dt);
        Ok(if done {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

/// Evaluates MESA's `angular_momentum_relax_other_torque`
/// (`star/private/relax.f90:1165-1238`) for one face array.
///
/// Departure from MESA: for `constant_omega_center = true`, selects the first
/// cell beyond `profile.x_max()` (`k_inner = k - 1`) to hold central angular
/// velocity constant as intended by the comment at `relax.f90:1207`; upstream
/// omits `exit` at `relax.f90:1209-1215`.
///
/// # Errors
/// Non-positive `dt_total`, bad mesh, non-positive `i_rot` at `k_inner`, or
/// non-finite torque values.
#[allow(clippy::too_many_arguments)]
pub fn angular_momentum_relax_torque(
    profile: &PmProfile,
    timescale_yr: f64,
    constant_omega_center: bool,
    dm: &[f64],
    i_rot: &[f64],
    j_rot: &[f64],
    dt_total: f64,
    out: &mut [f64],
) -> Result<(), String> {
    let nz = dm.len();
    if i_rot.len() != nz || j_rot.len() != nz || out.len() != nz {
        return Err(format!(
            "angular_momentum_relax_torque: length mismatch (nz={nz}, \
             i_rot={}, j_rot={}, out={})",
            i_rot.len(),
            j_rot.len(),
            out.len()
        ));
    }
    if dt_total <= 0.0 {
        out.fill(0.0);
        return Ok(());
    }
    let tau_s = timescale_yr * YEAR;
    if !tau_s.is_finite() || tau_s <= 0.0 {
        return Err(format!(
            "timescale_for_relax_angular_momentum must be finite and > 0, \
             got {timescale_yr:e} yr"
        ));
    }
    let xq = cell_center_xq(dm)?;
    let frac = 1.0 - Exact::exp(-dt_total / tau_s);
    let mut vals: Vec<f64> = xq.iter().map(|&q| profile.eval_at(q)).collect();
    if constant_omega_center {
        if let Some(k_first) = (1..nz).find(|&k| xq[k] > profile.x_max()) {
            let k_inner = k_first - 1;
            let i_in = i_rot[k_inner];
            if !i_in.is_finite() || i_in <= 0.0 {
                return Err(format!(
                    "angular_momentum_relax_torque: invalid \
                     i_rot[{k_inner}] = {i_in:e} for constant_omega_center"
                ));
            }
            let omega_target = vals[k_inner] / i_in;
            if !omega_target.is_finite() {
                return Err(format!(
                    "angular_momentum_relax_torque: non-finite \
                     omega_target at face {k_inner}"
                ));
            }
            for k in (k_inner + 1)..nz {
                vals[k] = omega_target * i_rot[k];
            }
        }
    }
    for k in 0..nz {
        let jdot = frac * (vals[k] - j_rot[k]) / dt_total;
        if !jdot.is_finite() {
            return Err(format!(
                "angular_momentum_relax_torque: non-finite torque at face {k}"
            ));
        }
        out[k] = jdot;
    }
    Ok(())
}

/// `do_relax_angular_momentum` (`star/private/relax.f90:947-1238`): drives
/// `j_rot` toward an interpolated profile using [`RelaxOp::other_torque`]
/// while burning, mixing, element diffusion, and rotational angular-momentum
/// mixing are disabled.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxAngularMomentum {
    /// Target specific angular momentum profile (`cm^2 s^-1`) over `xq`.
    pub profile: PmProfile,
    /// `timescale_for_relax_angular_momentum` (`yr`, default `1e-10`).
    pub timescale_yr: f64,
    /// `max_dt_for_relax_angular_momentum` (`yr`, default `1e-9`).
    pub max_dt_yr: f64,
    /// `num_timescales_for_relax_angular_momentum` (default `1000`).
    pub num_timescales: f64,
    /// `max_steps_to_relax_angular_momentum` (default `1000`).
    pub max_steps: u64,
    /// `relax_angular_momentum_constant_omega_center` (default `true`).
    pub constant_omega_center: bool,
    elapsed_s: f64,
}

impl RelaxAngularMomentum {
    /// Constructs a validated angular-momentum relax operation.
    ///
    /// # Errors
    /// Non-finite or non-positive timescale, `max_dt_yr`, `num_timescales`, or
    /// `max_steps == 0`.
    pub fn new(
        profile: PmProfile,
        timescale_yr: f64,
        max_dt_yr: f64,
        num_timescales: f64,
        max_steps: i64,
        constant_omega_center: bool,
    ) -> Result<Self, String> {
        if !timescale_yr.is_finite() || timescale_yr <= 0.0 {
            return Err(format!(
                "timescale_for_relax_angular_momentum must be finite and > 0, \
                 got {timescale_yr:e}"
            ));
        }
        if !max_dt_yr.is_finite() || max_dt_yr <= 0.0 {
            return Err(format!(
                "max_dt_for_relax_angular_momentum must be finite and > 0, \
                 got {max_dt_yr:e}"
            ));
        }
        if !num_timescales.is_finite() || num_timescales <= 0.0 {
            return Err(format!(
                "num_timescales_for_relax_angular_momentum must be finite and \
                 > 0, got {num_timescales:e}"
            ));
        }
        let max_steps = match u64::try_from(max_steps) {
            Ok(n) if n > 0 => n,
            _ => {
                return Err(format!(
                    "max_steps_to_relax_angular_momentum must be > 0, \
                     got {max_steps}"
                ));
            }
        };
        Ok(Self {
            profile,
            timescale_yr,
            max_dt_yr,
            num_timescales,
            max_steps,
            constant_omega_center,
            elapsed_s: 0.0,
        })
    }

    fn stop_time_s(&self) -> f64 {
        self.timescale_yr * self.num_timescales * YEAR
    }
}

impl RelaxOp for RelaxAngularMomentum {
    fn name(&self) -> &'static str {
        "relax_angular_momentum"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        if start.j_rot.is_none() {
            return Err(
                "relax_angular_momentum requires a rotating start with j_rot"
                    .to_owned(),
            );
        }
        cfg.diffusion = None;
        if let Some(rr) = cfg.rotation_run.as_mut() {
            rr.mix.am_d_mix_factor = 0.0;
        }
        ctl.burn_composition = false;
        ctl.mixing = false;
        let max_dt_s = self.max_dt_yr * YEAR;
        ctl.max_dt = Some(max_dt_s);
        ctl.dt_next = Some(if start.dt > 0.0 {
            start.dt.min(max_dt_s)
        } else {
            max_dt_s
        });
        self.elapsed_s = 0.0;
        Ok(())
    }

    fn other_torque(&self) -> Option<OtherTorqueRule> {
        let profile = self.profile.clone();
        let timescale_yr = self.timescale_yr;
        let constant_omega_center = self.constant_omega_center;
        Some(Arc::new(
            move |view: &OtherTorqueView<'_>, out: &mut [f64]| {
                angular_momentum_relax_torque(
                    &profile,
                    timescale_yr,
                    constant_omega_center,
                    &view.state.dm,
                    view.i_rot,
                    view.j_rot,
                    view.dt_total,
                    out,
                )
            },
        ))
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let _ = edit;
        // Track elapsed relax time (matches `star_job.defaults:1058`; avoids
        // exiting on model 1 when `set_initial_age` exceeds the relax window).
        self.elapsed_s += view.state.dt;
        let done = self.elapsed_s >= self.stop_time_s()
            || view.state.model_number >= self.max_steps;
        Ok(if done {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

/// Backing handle for [`RelaxEntropy`]'s extra heating term
/// (`entropy_relax_other_energy`, `star/private/relax.f90:919-945`).
///
/// Equality compares allocation identity (`Arc::ptr_eq`), matching
/// [`crate::irradiation::LiveControls`].
#[derive(Clone)]
pub struct RelaxEntropyHeat(pub Arc<RelaxEntropyHeatInner>);

/// Parameters of [`RelaxEntropyHeat`].
pub struct RelaxEntropyHeatInner {
    /// Target specific entropy (`erg g^-1 K^-1`) over cell-center `xq`.
    pub profile: PmProfile,
    /// Relaxation timescale (`s`, `timescale_for_relax_entropy * YEAR`).
    pub timescale_s: f64,
}

impl RelaxEntropyHeat {
    /// Evaluates MESA's `entropy_relax_other_energy` heating rate
    /// (`erg g^-1 s^-1`) for cell `k` with O(1) `xq` from `m_face[k]`.
    #[must_use]
    pub fn eval_cell(
        &self,
        xmstar: f64,
        m_face_k: f64,
        dm_k: f64,
        s_k: f64,
        e_k: f64,
    ) -> f64 {
        if !xmstar.is_finite() || xmstar <= 0.0 {
            return f64::NAN;
        }
        let xq_k = (xmstar - m_face_k + 0.5 * dm_k) / xmstar;
        let s_target = self.0.profile.eval_at(xq_k);
        if !s_target.is_finite() || s_target <= 0.0 {
            return f64::NAN;
        }
        (1.0 - s_k / s_target) * e_k / self.0.timescale_s
    }
}

impl std::fmt::Debug for RelaxEntropyHeat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RelaxEntropyHeat")
    }
}

impl PartialEq for RelaxEntropyHeat {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// `do_relax_entropy` (`star/private/relax.f90:694-945`): adds
/// `extra_heat(k) = (1 - s / s_target) * e / (timescale * YEAR)` with zero
/// partials while burning, mixing, and element diffusion are disabled.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxEntropy {
    /// Shared handle passed into `StarConfig::relax_extra_heat`.
    pub heat: RelaxEntropyHeat,
    /// `timescale_for_relax_entropy` (`yr`, default `1e-9`).
    pub timescale_yr: f64,
    /// `max_dt_for_relax_entropy` (`yr`, default `1e-9`).
    pub max_dt_yr: f64,
    /// `num_timescales_for_relax_entropy` (default `100`).
    pub num_timescales: f64,
    /// `max_steps_to_relax_entropy` (default `1000`).
    pub max_steps: u64,
    elapsed_s: f64,
}

impl RelaxEntropy {
    /// Constructs a validated entropy-relax operation.
    ///
    /// # Errors
    /// Non-finite or non-positive timescale, `max_dt_yr`, `num_timescales`,
    /// `max_steps == 0`, or any non-positive entropy knot.
    pub fn new(
        profile: PmProfile,
        timescale_yr: f64,
        max_dt_yr: f64,
        num_timescales: f64,
        max_steps: i64,
    ) -> Result<Self, String> {
        if !timescale_yr.is_finite() || timescale_yr <= 0.0 {
            return Err(format!(
                "timescale_for_relax_entropy must be finite and > 0, \
                 got {timescale_yr:e}"
            ));
        }
        if !max_dt_yr.is_finite() || max_dt_yr <= 0.0 {
            return Err(format!(
                "max_dt_for_relax_entropy must be finite and > 0, \
                 got {max_dt_yr:e}"
            ));
        }
        if !num_timescales.is_finite() || num_timescales <= 0.0 {
            return Err(format!(
                "num_timescales_for_relax_entropy must be finite and > 0, \
                 got {num_timescales:e}"
            ));
        }
        let max_steps = match u64::try_from(max_steps) {
            Ok(n) if n > 0 => n,
            _ => {
                return Err(format!(
                    "max_steps_to_relax_entropy must be > 0, got {max_steps}"
                ));
            }
        };
        if let Some((i, &s)) = profile
            .values()
            .iter()
            .enumerate()
            .find(|(_, &v)| !v.is_finite() || v <= 0.0)
        {
            return Err(format!(
                "relax_entropy: target entropy knot {i} must be finite and \
                 > 0, got {s:e}"
            ));
        }
        let heat = RelaxEntropyHeat(Arc::new(RelaxEntropyHeatInner {
            profile,
            timescale_s: timescale_yr * YEAR,
        }));
        Ok(Self {
            heat,
            timescale_yr,
            max_dt_yr,
            num_timescales,
            max_steps,
            elapsed_s: 0.0,
        })
    }

    fn stop_time_s(&self) -> f64 {
        self.timescale_yr * self.num_timescales * YEAR
    }
}

impl RelaxOp for RelaxEntropy {
    fn name(&self) -> &'static str {
        "relax_entropy"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        cfg.diffusion = None;
        cfg.relax_extra_heat = Some(self.heat.clone());
        ctl.burn_composition = false;
        ctl.mixing = false;
        let max_dt_s = self.max_dt_yr * YEAR;
        ctl.max_dt = Some(max_dt_s);
        ctl.dt_next = Some(if start.dt > 0.0 {
            start.dt.min(max_dt_s)
        } else {
            max_dt_s
        });
        self.elapsed_s = 0.0;
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let _ = edit;
        // Track elapsed relax time (matches `star_job.defaults:1114`; avoids
        // exiting on model 1 when `set_initial_age` exceeds the relax window).
        self.elapsed_s += view.state.dt;
        let done = self.elapsed_s >= self.stop_time_s()
            || view.state.model_number >= self.max_steps;
        Ok(if done {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

#[cfg(test)]
mod relax_profile_tests {
    use super::*;

    #[test]
    fn pm_profile_interpolates_clamps_and_rejects_bad_tables() {
        let p = PmProfile::new(
            vec![0.0, 0.25, 0.5, 0.75, 1.0],
            vec![1.0, 2.0, 4.0, 8.0, 16.0],
        )
        .unwrap();
        assert!((p.eval_at(-0.1) - 1.0).abs() < 1e-15);
        assert!((p.eval_at(1.2) - 16.0).abs() < 1e-15);
        assert!((p.eval_at(0.5) - 4.0).abs() < 1e-15);
        // Monotone between knots.
        let mid = p.eval_at(0.375);
        assert!(mid > 2.0 && mid < 4.0, "{mid}");
        assert!(PmProfile::new(vec![], vec![]).is_err());
        assert!(PmProfile::new(vec![0.2, 0.2], vec![1.0, 2.0]).is_err());
        assert!(PmProfile::new(vec![0.0, 0.5], vec![1.0, f64::NAN]).is_err());

        let scalar = "3\n0.0 1.0d2\n0.5 2.0D2\n1.0 4.0e2\n";
        let sp = parse_scalar_profile_str(scalar, "test").unwrap();
        assert_eq!(sp.values(), &[100.0, 200.0, 400.0]);
        assert!(parse_scalar_profile_str("2\n0.0 1.0\n", "short").is_err());

        let comp = "2 2\n0.0 0.7d0 0.3d0\n1.0 0.0 1.0\n";
        let cp = parse_composition_profile_str(comp, 2, "comp").unwrap();
        assert_eq!(cp.len(), 2);
        assert!((cp[0].eval_at(0.5) - 0.35).abs() < 1e-15);
        assert!(parse_composition_profile_str(comp, 3, "comp").is_err());
    }

    #[test]
    fn relax_composition_blends_clamps_negative_and_stops() {
        let p0 = PmProfile::new(vec![0.0, 1.0], vec![0.0, 0.0]).unwrap();
        let p1 = PmProfile::new(vec![0.0, 1.0], vec![1.0, 1.0]).unwrap();
        let op = RelaxComposition::new(3, -1.0, vec![p0, p1]).unwrap();
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(2, 2);
        x.set(0, 0, 0.8);
        x.set(1, 0, 0.2);
        x.set(0, 1, 0.6);
        x.set(1, 1, 0.4);
        // Step 1 of 3: lambda = 0.0.
        assert_eq!(op.blend(1, 10.0, &[1.0, 1.0], &mut x).unwrap(), 0.0);
        assert!((x.get(0, 0) - 0.8).abs() < 1e-15);
        // Step 2 of 3: lambda = 0.5.
        assert_eq!(op.blend(2, 10.0, &[1.0, 1.0], &mut x).unwrap(), 0.5);
        assert!((x.get(0, 0) - 0.4).abs() < 1e-15);
        assert!((x.get(1, 0) - 0.6).abs() < 1e-15);
        // Step 3 of 3: lambda = 1.0 -> exact target.
        assert_eq!(op.blend(3, 10.0, &[1.0, 1.0], &mut x).unwrap(), 1.0);
        assert_eq!((x.get(0, 1), x.get(1, 1)), (0.0, 1.0));
        // Negative target knot is clamped to 0 (relax.f90:497-502).
        let neg = PmProfile::new(vec![0.0, 1.0], vec![-1e-115, 0.0]).unwrap();
        let pos = PmProfile::new(vec![0.0, 1.0], vec![1.0, 1.0]).unwrap();
        let op_neg =
            RelaxComposition::new(2, 5.0, vec![neg, pos.clone()]).unwrap();
        let mut x2 = spyres_next_engine::state::SpeciesMajor::zeros(2, 1);
        x2.set(0, 0, 0.5);
        x2.set(1, 0, 0.5);
        assert_eq!(op_neg.blend(1, 10.0, &[1.0], &mut x2).unwrap(), 1.0);
        assert_eq!(x2.get(0, 0), 0.0);
        assert_eq!(x2.get(1, 0), 1.0);
        // Negative num_steps refused when timescale_s < 0.
        assert!(RelaxComposition::new(0, -1.0, vec![pos]).is_err());
    }

    #[test]
    fn relax_angular_momentum_torque_and_constant_omega_center() {
        // Profile covers xq in [0.0, 0.6]; innermost cell (xq = 0.75) lies
        // beyond x_max and takes omega_target from cell 1 (xq = 0.5).
        let prof =
            PmProfile::new(vec![0.0, 0.6], vec![1.0e17, 4.0e17]).unwrap();
        let dm = vec![0.2, 0.4, 0.4];
        // xq = [0.1, 0.4, 0.8] -> first k >= 1 with xq[k] > 0.6 is k=2, so k_inner=1.
        let i_rot = vec![1.0e20, 2.0e20, 5.0e20];
        let j_rot = vec![1.0e16, 2.0e16, 3.0e16];
        let tau_yr = 1.0e-10;
        let dt = 0.5 * tau_yr * YEAR;
        let frac = 1.0 - Exact::exp(-0.5);
        let mut out = vec![0.0; 3];
        angular_momentum_relax_torque(
            &prof, tau_yr, true, &dm, &i_rot, &j_rot, dt, &mut out,
        )
        .unwrap();
        let v0 = prof.eval_at(0.1);
        let v1 = prof.eval_at(0.4);
        let v2_const_omega = (v1 / i_rot[1]) * i_rot[2];
        assert!(
            (out[0] - frac * (v0 - j_rot[0]) / dt).abs()
                <= 1e-12 * out[0].abs()
        );
        assert!(
            (out[1] - frac * (v1 - j_rot[1]) / dt).abs()
                <= 1e-12 * out[1].abs()
        );
        assert!(
            (out[2] - frac * (v2_const_omega - j_rot[2]) / dt).abs()
                <= 1e-12 * out[2].abs()
        );
        // Without constant_omega_center, cell 2 clamps to prof.eval_at(0.6).
        angular_momentum_relax_torque(
            &prof, tau_yr, false, &dm, &i_rot, &j_rot, dt, &mut out,
        )
        .unwrap();
        assert!(
            (out[2] - frac * (4.0e17 - j_rot[2]) / dt).abs()
                <= 1e-12 * out[2].abs()
        );
        // Refuses invalid bounds.
        assert!(RelaxAngularMomentum::new(prof, 0.0, 1e-9, 100.0, 10, true)
            .is_err());
    }

    #[test]
    fn relax_entropy_heat_matches_formula_and_rejects_nonpositive_knots() {
        let prof = PmProfile::new(vec![0.0, 1.0], vec![1.0e9, 2.0e9]).unwrap();
        let tau_yr = 1.0e-9;
        let op = RelaxEntropy::new(prof, tau_yr, 1.0e-9, 100.0, 500).unwrap();
        // Two equal cells: m_face = [2.0, 1.0], xmstar = 2.0, xq = [0.25, 0.75].
        let s_k = 1.5e9;
        let e_k = 3.0e15;
        let got = op.heat.eval_cell(2.0, 1.0, 1.0, s_k, e_k);
        let s_target = 1.75e9;
        let want = (1.0 - s_k / s_target) * e_k / (tau_yr * YEAR);
        assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} vs {want}");
        // Non-positive knot refused.
        let bad = PmProfile::new(vec![0.0, 1.0], vec![0.0, 1.0e9]).unwrap();
        assert!(RelaxEntropy::new(bad, tau_yr, 1.0e-9, 100.0, 500).is_err());
    }

    #[test]
    fn relax_z_and_relax_y_step_and_converge_within_range() {
        use crate::species::Species;
        let sp = Species::new(
            vec!["h1".to_owned(), "he4".to_owned(), "c12".to_owned()],
            vec![1.0, 4.0, 12.0],
            vec![1.0, 2.0, 6.0],
        )
        .unwrap();
        let mut st = super::relax_mass_tests::consistent_state();
        st.x = spyres_next_engine::state::SpeciesMajor::zeros(3, 3);
        for k in 0..3 {
            st.x.set(0, k, 0.70);
            st.x.set(1, k, 0.28);
            st.x.set(2, k, 0.02);
        }
        let cfg = StarConfig::new("basic.net", 0.02, 1.0);
        let derived = spyres_next_engine::state::Derived::default();
        let mut rz = RelaxZ::new(1.0e-4, 1.0, 0.0, 1.0);
        let mut ctl = RelaxControls::mesa();
        let mut rcfg = cfg.clone();
        rz.configure(&mut rcfg, &mut ctl, &st)
            .expect("rz configure");
        assert_eq!(ctl.max_dt, Some(YEAR));
        let mut edit = RelaxEdit::default();
        let net = spyres_next_engine::micro::NetOut::default();
        let row = crate::run::HistoryRow::default();
        let view = RelaxView {
            state: &st,
            species: &sp,
            derived: &derived,
            net: &net,
            row: &row,
            cfg: &rcfg,
        };
        let act = rz.check(&view, &mut edit).expect("rz check 1");
        assert_eq!(act, RelaxAction::KeepGoing);
        let next_st = edit.state.take().expect("rz state");
        let z_mid =
            crate::init_mod::eval_current_z_range(&next_st, &sp, 0, 2).unwrap();
        assert!(z_mid < 0.02 && z_mid > 1.0e-4);

        let mut ry = RelaxY::new(0.40, 0.05, 0.0, 1.0);
        let mut ctl_y = RelaxControls::mesa();
        ry.configure(&mut rcfg, &mut ctl_y, &st)
            .expect("ry configure");
        let mut edit_y = RelaxEdit::default();
        let view_y = RelaxView {
            state: &next_st,
            species: &sp,
            derived: &derived,
            net: &net,
            row: &row,
            cfg: &rcfg,
        };
        let act_y = ry.check(&view_y, &mut edit_y).expect("ry check 1");
        assert_eq!(act_y, RelaxAction::KeepGoing);
        let next_y = edit_y.state.take().expect("ry state");
        let y_mid =
            crate::init_mod::eval_current_y_range(&next_y, &sp, 0, 2).unwrap();
        assert!((y_mid - (0.28 / 0.98 * (1.0 - z_mid) + 0.05)).abs() < 1e-6);
    }
}

/// Minimum `Z` floor used by `relax_Z` (`relax.f90:3578,3655`).
const MIN_Z: f64 = 1e-12;
/// Threshold in `ln Z` below which `relax_Z` jumps straight to `new_Z`
/// (`relax.f90:3678`).
const MIN_DLNZ: f64 = -30.0;

/// `relax_Z` (`star/private/relax.f90:3536-3701`): moves mass-averaged `Z`
/// in `q` range `[minq, maxq]` toward `new_z` in steps of `dlnz` in `ln Z`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxZ {
    /// Target metallicity `new_Z`.
    pub new_z: f64,
    /// Maximum step `|d(ln Z)|` per model (`relax_dlnZ`).
    pub dlnz: f64,
    /// Lower mass coordinate `relax_Z_minq`.
    pub minq: f64,
    /// Upper mass coordinate `relax_Z_maxq`.
    pub maxq: f64,
}

impl RelaxZ {
    /// Creates a [`RelaxZ`] operation.
    #[must_use]
    pub const fn new(new_z: f64, dlnz: f64, minq: f64, maxq: f64) -> Self {
        Self {
            new_z,
            dlnz,
            minq,
            maxq,
        }
    }
}

impl RelaxOp for RelaxZ {
    fn name(&self) -> &'static str {
        "relax_Z"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = (cfg, start);
        if !(0.0..=1.0).contains(&self.new_z) || !self.new_z.is_finite() {
            return Err(format!("invalid new_Z {}", self.new_z));
        }
        if !(self.dlnz > 0.0 && self.dlnz.is_finite()) {
            return Err(format!("invalid relax_dlnZ {}", self.dlnz));
        }
        // `before_evolve_relax_Z` (`relax.f90:3601-3605`).
        ctl.max_dt = Some(YEAR);
        ctl.dt_next = Some(YEAR);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let khi = crate::init_mod::k_for_q(view.state, self.minq);
        let klo = crate::init_mod::k_for_q(view.state, self.maxq);
        let current_z = crate::init_mod::eval_current_z_range(
            view.state,
            view.species,
            klo,
            khi,
        )
        .map_err(|e| e.to_string())?;
        if (current_z - self.new_z).abs() <= 1e-6 * self.new_z {
            return Ok(RelaxAction::Finished);
        }
        let lnz_target = Exact::ln(self.new_z.max(MIN_Z));
        let lnz = Exact::ln(current_z.max(MIN_Z));
        let step = self.dlnz.abs().min((lnz - lnz_target).abs());
        let new_lnz = if lnz_target < lnz {
            lnz - step
        } else {
            lnz + step
        };
        let next_z = if new_lnz >= MIN_DLNZ {
            Exact::exp(new_lnz)
        } else {
            self.new_z
        };
        let mut next = view.state.clone();
        crate::init_mod::set_z_range(&mut next, view.species, next_z, klo, khi)
            .map_err(|e| e.to_string())?;
        edit.state = Some(next);
        edit.max_dt = Some(view.state.dt);
        Ok(RelaxAction::KeepGoing)
    }

    fn record_op_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        rc.take(
            "new_z",
            crate::receipts::ReceiptValue::Float(self.new_z),
            "relax_Z",
            "crates/spyres-next-star/src/relax_ops.rs",
        );
    }
}

/// `relax_Y` (`star/private/relax.f90:3704-3875`): moves mass-averaged `Y`
/// in `q` range `[minq, maxq]` toward `new_y` in steps of `dy` (`relax_dY`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxY {
    /// Target helium mass fraction `new_Y`.
    pub new_y: f64,
    /// Maximum step `|dY|` per model (`relax_dY`).
    pub dy: f64,
    /// Lower mass coordinate `relax_Y_minq`.
    pub minq: f64,
    /// Upper mass coordinate `relax_Y_maxq`.
    pub maxq: f64,
}

impl RelaxY {
    /// Creates a [`RelaxY`] operation.
    #[must_use]
    pub const fn new(new_y: f64, dy: f64, minq: f64, maxq: f64) -> Self {
        Self {
            new_y,
            dy,
            minq,
            maxq,
        }
    }
}

impl RelaxOp for RelaxY {
    fn name(&self) -> &'static str {
        "relax_Y"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = (cfg, start);
        if !(0.0..=1.0).contains(&self.new_y) || !self.new_y.is_finite() {
            return Err(format!("invalid new_Y {}", self.new_y));
        }
        if !(self.dy > 0.0 && self.dy.is_finite()) {
            return Err(format!("invalid relax_dY {}", self.dy));
        }
        // `before_evolve_relax_Y` (`relax.f90:3765-3771`).
        ctl.max_dt = Some(YEAR);
        ctl.dt_next = Some(YEAR);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let khi = crate::init_mod::k_for_q(view.state, self.minq);
        let klo = crate::init_mod::k_for_q(view.state, self.maxq);
        let current_y = crate::init_mod::eval_current_y_range(
            view.state,
            view.species,
            klo,
            khi,
        )
        .map_err(|e| e.to_string())?;
        if (current_y - self.new_y).abs() < 1e-10 {
            return Ok(RelaxAction::Finished);
        }
        let diff = (current_y - self.new_y).abs();
        let end_now = diff < self.dy;
        let step = diff.min(self.dy.abs());
        let next_y = if self.new_y >= current_y {
            current_y + step
        } else {
            current_y - step
        };
        let mut next = view.state.clone();
        crate::init_mod::set_y_range(&mut next, view.species, next_y, klo, khi)
            .map_err(|e| e.to_string())?;
        let actual_y = crate::init_mod::eval_current_y_range(
            &next,
            view.species,
            klo,
            khi,
        )
        .map_err(|e| e.to_string())?;
        edit.state = Some(next);
        if (actual_y - self.new_y).abs() < 1e-10 || end_now {
            return Ok(RelaxAction::Finished);
        }
        edit.max_dt = Some(view.state.dt);
        Ok(RelaxAction::KeepGoing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relax_composition_blend_normalizes_each_cell_onto_simplex() {
        // Target profiles whose values sum to 1 + 3.4e-5 across the grid.
        let xq = vec![0.0, 0.5, 1.0];
        let p0 = PmProfile::new(xq.clone(), vec![0.6, 0.6, 0.6]).unwrap();
        let p1 =
            PmProfile::new(xq, vec![0.4 + 3.4e-5, 0.4 + 3.4e-5, 0.4 + 3.4e-5])
                .unwrap();
        let op = RelaxComposition::new(10, 0.0, vec![p0, p1]).unwrap();
        let dm = vec![1.0e30; 4];
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(2, 4);
        for k in 0..4 {
            x.set(0, k, 0.5);
            x.set(1, k, 0.5);
        }
        let lam = op.blend(1, 1.0, &dm, &mut x).expect("blend");
        assert!((lam - 1.0).abs() <= 1.0e-15);
        for k in 0..4 {
            let x0 = x.get(0, k);
            let x1 = x.get(1, k);
            assert!(x0 >= 0.0 && x1 >= 0.0, "cell {k} negative: {x0}, {x1}");
            assert!(
                (x0 + x1 - 1.0).abs() <= 1.0e-14,
                "cell {k} sum = {}",
                x0 + x1
            );
        }
    }

    #[test]
    fn parse_and_new_validate_target_row_sums_and_track_max_norm_err() {
        // |sum - 1| = 0.1 > 1e-2 refused naming file and row index.
        let bad_sum = "2 2\n0.0 0.7 0.3\n1.0 0.5 0.4\n";
        let err = parse_composition_profile_str(bad_sum, 2, "bad_comp.dat")
            .unwrap_err();
        assert!(
            err.contains("bad_comp.dat") && err.contains("row 1"),
            "unexpected err: {err}"
        );

        // sum(|X|) = 11.0 > 10.0 refused even when sum(X) == 1.0.
        let bad_abs = "2 2\n0.0 0.7 0.3\n1.0 6.0 -5.0\n";
        let err_abs = parse_composition_profile_str(bad_abs, 2, "abs_comp.dat")
            .unwrap_err();
        assert!(
            err_abs.contains("abs_comp.dat")
                && err_abs.contains("row 1")
                && err_abs.contains("sum(|X|)"),
            "unexpected err: {err_abs}"
        );

        // Small error 3e-3 is normalized onto simplex and returned.
        let ok = "2 2\n0.0 0.7 0.3\n1.0 0.602 0.401\n";
        let (profs, max_err) =
            parse_composition_profile_str_with_norm(ok, 2, "ok_comp.dat")
                .expect("within 1e-2");
        assert!(
            (profs[0].eval_at(1.0) + profs[1].eval_at(1.0) - 1.0).abs()
                <= 1.0e-15
        );
        let max_err = max_err.expect("recorded");
        assert!((max_err - 3.0e-3).abs() <= 1.0e-14, "max_err={max_err:e}");
        let op_norm = RelaxComposition::new(5, 0.0, profs)
            .unwrap()
            .with_max_norm_err(Some(max_err));
        assert_eq!(op_norm.max_norm_err(), Some(max_err));

        // 1e-16 off from 1.0 is accepted and normalized.
        let tiny = format!(
            "2 2\n0.0 0.7 0.3\n1.0 0.6 {}\n",
            0.4 + 2.220_446_049_250_313e-16
        );
        let (tiny_profs, tiny_err) =
            parse_composition_profile_str_with_norm(&tiny, 2, "tiny.dat")
                .expect("1e-16 accepted");
        assert!(tiny_err.is_some_and(|e| e > 0.0 && e < 1.0e-14));
        assert!(
            (tiny_profs[0].eval_at(1.0) + tiny_profs[1].eval_at(1.0) - 1.0)
                .abs()
                <= 1.0e-15
        );

        // Non-positive cell sum in blend returns Err naming cell index.
        let op_zero =
            RelaxComposition::new(5, 1.0, op_norm.profiles.clone()).unwrap();
        let mut x_zero = spyres_next_engine::state::SpeciesMajor::zeros(2, 2);
        x_zero.set(0, 0, 0.5);
        x_zero.set(1, 0, 0.5);
        let err_zero =
            op_zero.blend(1, 0.0, &[1.0, 1.0], &mut x_zero).unwrap_err();
        assert!(
            err_zero.contains("cell 1"),
            "expected cell index in err: {err_zero}"
        );

        // RelaxComposition::new also rejects |sum - 1| > 1e-2.
        let p0 = PmProfile::new(vec![0.0, 1.0], vec![0.7, 0.5]).unwrap();
        let p1 = PmProfile::new(vec![0.0, 1.0], vec![0.3, 0.4]).unwrap();
        let err_new = RelaxComposition::new(5, -1.0, vec![p0, p1]).unwrap_err();
        assert!(err_new.contains("row 1"), "unexpected err: {err_new}");
    }
}
