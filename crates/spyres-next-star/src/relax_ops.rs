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
            RelaxMassDecision::Continue { mdot_msun_yr } => {
                edit.mass_change_msun_yr = Some(mdot_msun_yr);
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
            RelaxMassDecision::Continue { mdot_msun_yr } => {
                assert!((mdot_msun_yr + 1e-7).abs() < 1e-20, "{mdot_msun_yr}");
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        // Ramp at model 6: multiplied by 1.1^(6 - 12).
        match relax_mass_step(mstar, target, dt_next, dt, 6, -7.0) {
            RelaxMassDecision::Continue { mdot_msun_yr } => {
                let expect = -1e-7 * Exact::pow(1.1, -6.0);
                assert!((mdot_msun_yr - expect).abs() < 1e-20);
            }
            RelaxMassDecision::Finished => panic!("expected Continue"),
        }
        // 0.05 * mstar / dt cap: default lg_max_abs_mdot (-100) at 1 Msun
        // gives 1e-3 Msun/yr; with dt = 1e3 yr, 0.05*1/1e3 = 5e-5 Msun/yr caps it.
        match relax_mass_step(mstar, target, 1.0 * YEAR, 1e3 * YEAR, 12, -100.0)
        {
            RelaxMassDecision::Continue { mdot_msun_yr } => {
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
    fn consistent_state() -> State {
        use spyres_next_engine::state::{InnerBoundary, SpeciesMajor};
        let mut s = State {
            dm: vec![1e33, 2e33, 4e33],
            ln_rho: vec![0.0; 3],
            ln_t: vec![12.0, 13.0, 14.0],
            ln_r: vec![Exact::ln(3e11), Exact::ln(2e11), Exact::ln(1e11)],
            lum: vec![1e38; 3],
            vel: None,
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
}
