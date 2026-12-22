// SPDX-License-Identifier: GPL-3.0-or-later
//! The mass and composition relaxes of `star/private/relax.f90` at MESA
//! `26.4.1`, run through [`do_internal_evolve`]: `do_relax_mass`
//! (`relax.f90:126-313`), `do_relax_mass_scale` (`relax.f90:2195-2336`),
//! `do_relax_composition` (`relax.f90:316-548`), `do_relax_Z`
//! (`relax.f90:3536-3701`) and `do_relax_Y` (`relax.f90:3704-3873`).
//!
//! Each relax keeps upstream's `rpar`/`ipar` values as fields of its hook
//! struct. The composition arithmetic (`set_y`, `set_z`, `eval_current_*`,
//! the `interp_pm` target profile) lives in [`crate::init::relax_comp`]; this module
//! holds only the evolve loops.

use std::path::Path;

use spyres_const::{FOUR_THIRDS_PI, M_SUN, ONE_THIRD, SECYER};

use crate::controls::StarError;
use crate::init::relax_comp::{
    eval_current_y, eval_current_z, set_y, set_z, CompositionProfile,
    RelaxCompositionInterpolants, RelaxScalarInterpolant,
};
use crate::init::relax_driver::{
    do_internal_evolve, setup_before_relax, turn_off_winds, RelaxHookResult,
    RelaxHooks, RELAX_FINISHED_OKAY,
};
use crate::inlist::parser::InlistBundle;
use crate::inlist::runner::{ExtrasDirective, RspBuildOutcome, StarExtras};
use crate::rsp::eos_kap::RspChemCache;
use crate::state::aux_hooks::{
    OtherAdjustMltGradtFractionHandle, OtherOvershootingSchemeHandle,
};
use crate::state::core_boundaries::k_for_q_1based;
use crate::state::model::StarModel;

/// `min_z` (`star/private/relax.f90:58`).
const MIN_Z: f64 = 1.0e-12;
/// `min_dlnz` (`star/private/relax.f90:57`).
const MIN_DLNZ: f64 = -12.0;

fn finished() -> RelaxHookResult {
    RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY))
}

/// `s% star_mass` as `do_report` sets it before `check_model`
/// (`star/private/report.f90:231`).
fn star_mass(model: &StarModel) -> f64 {
    model.mstar / M_SUN
}

/// Sets `star_mass`, `mstar` and `xmstar` for `new_mass` in $M_\odot$
/// (`star/private/relax.f90:147-149`).
fn set_star_mass(model: &mut StarModel, new_mass: f64) {
    model.mstar = new_mass * M_SUN;
    model.xmstar = model.mstar - model.m_center;
}

/// `before_evolve_relax_mass` and `relax_mass_check_model`
/// (`star/private/relax.f90:207-313`). Masses are in grams.
struct RelaxMass {
    /// `rpar(1) = new_mass*Msun`.
    new_mass: f64,
    /// `rpar(2) = lg_max_abs_mdot`.
    lg_max_abs_mdot: f64,
}

impl RelaxHooks for RelaxMass {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_mass",
            "star/private/relax.f90:207-220",
            |c| {
                c.mass_change = 0.0;
            },
        );
        // MESA 26.4.1 object __relax_MOD_before_evolve_relax_mass+0x54: `minsd` operand order (#1301).
        model.dt_next = spyres_math::f_min_mesa(model.dt_next, 1.0e4 * SECYER);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `do_bare_bones_check_model` only gathers history values.
        let new_mass = self.new_mass;
        let mut lg_max_abs_mdot = self.lg_max_abs_mdot;
        if lg_max_abs_mdot <= -100.0 {
            let sm = star_mass(model);
            lg_max_abs_mdot = if sm < 0.003 {
                -7.0
            } else if sm < 0.006 {
                -6.3
            } else if sm < 0.01 {
                -6.0
            } else if sm < 0.1 {
                -4.0
            } else {
                -3.0
            };
        }
        let max_abs_mdot =
            spyres_math::exp10(lg_max_abs_mdot) * (M_SUN / SECYER);

        // `max_model_number = -1111` while relaxing (`setup_before_relax`),
        // so the `model_number >= max_model_number` test never fires.
        if let Some(max) = model.controls.max_model_number {
            if model.model_number >= max && max > 0 {
                return Ok(RelaxHookResult::Terminate(String::from(
                    "max_model_number",
                )));
            }
        }

        let abs_diff = (model.mstar - new_mass).abs();
        let mut mdot = (new_mass - model.mstar) / model.dt_next;
        if mdot.abs() > max_abs_mdot {
            mdot = max_abs_mdot.copysign(mdot);
        }

        if abs_diff < 1.0e-4 * new_mass || mdot.abs() < 1.0e-50 {
            model.with_internal_controls_diff(
                "relax:relax_mass_check_model:done",
                "star/private/relax.f90:275-285",
                |c| {
                    c.mass_change = 0.0;
                },
            );
            // Upstream sets `s% mstar = new_mass*Msun` with `new_mass =
            // rpar(1)` already in grams (`star/private/relax.f90:280-284`),
            // so `mstar` holds $M\,M_\odot$ until `do_relax_mass` resets it
            // after the loop (`relax.f90:195-197`). Reproduced.
            set_star_mass(model, new_mass);
            return Ok(finished());
        }

        let max_timestep = (new_mass - model.mstar).abs() / mdot;

        let ramp = 12_usize;
        if model.model_number < ramp {
            mdot *=
                spyres_math::pow(1.1, model.model_number as f64 - ramp as f64);
        }

        if mdot.abs() * model.dt > 0.05 * model.mstar {
            mdot = (0.05 * model.mstar / model.dt).copysign(mdot);
        }

        let next_mass_change = mdot / (M_SUN / SECYER);
        model.with_internal_controls_diff(
            "relax:relax_mass_check_model:step",
            "star/private/relax.f90:287-313",
            |c| {
                c.ts_stop.max_timestep = max_timestep;
                c.mass_change = next_mass_change;
            },
        );
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_mass` (`star/private/relax.f90:126-204`): changes the total mass
/// to `new_mass` ($M_\odot$) through `mass_change`, at most
/// $10^{\texttt{lg\_max\_abs\_mdot}}\,M_\odot\,\mathrm{yr}^{-1}$, and resets
/// `initial_mass`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_mass <= 0` and the relax error
/// when the evolve loop fails.
pub(crate) fn do_relax_mass(
    model: &mut StarModel,
    new_mass: f64,
    lg_max_abs_mdot: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if (new_mass - star_mass(model)).abs() < 1.0e-12 * new_mass {
        set_star_mass(model, new_mass);
        return Ok(());
    }
    if new_mass <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new mass {new_mass} (star/private/relax.f90:157-161)"
        )));
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("mass", model);
    let (
        cool_wind_agb_scheme,
        cool_wind_rgb_scheme,
        varcontrol_target,
        eps_mdot_factor,
        max_model_number,
    ) = model.with_internal_controls_diff(
        "relax:do_relax_mass:enter",
        "star/private/relax.f90:162-182",
        |c| {
            let cool_wind_agb_scheme =
                std::mem::take(&mut c.cool_wind_agb_scheme);
            let cool_wind_rgb_scheme =
                std::mem::take(&mut c.cool_wind_rgb_scheme);
            let varcontrol_target = c.varcontrol_target;
            c.varcontrol_target = 1.0e-3;
            let eps_mdot_factor = c.mix_wind.eps_mdot_factor;
            c.mix_wind.eps_mdot_factor = 0.0;
            let max_model_number = c.max_model_number;
            c.max_model_number = None;
            (
                cool_wind_agb_scheme,
                cool_wind_rgb_scheme,
                varcontrol_target,
                eps_mdot_factor,
                max_model_number,
            )
        },
    );
    let starting_dt_next = model.dt_next;

    let mut hooks = RelaxMass {
        new_mass: new_mass * M_SUN,
        lg_max_abs_mdot,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    // `relax.o` `do_relax_mass+0x12ef4`:
    // `minsd 0x10(%rax)[dt_next], %xmm3[starting_dt_next]`.
    model.dt_next =
        spyres_math::f_min_mesa(starting_dt_next, model.dt_next) * 1.0e-1;
    model.with_internal_controls_diff(
        "relax:do_relax_mass:exit",
        "star/private/relax.f90:183-204",
        |c| {
            c.max_model_number = max_model_number;
            c.initial_mass = new_mass;
            c.cool_wind_agb_scheme = cool_wind_agb_scheme;
            c.cool_wind_rgb_scheme = cool_wind_rgb_scheme;
            c.varcontrol_target = varcontrol_target;
            c.mix_wind.eps_mdot_factor = eps_mdot_factor;
        },
    );
    set_star_mass(model, new_mass);
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `before_evolve_relax_mass_scale` and `relax_mass_scale_check_model`
/// (`star/private/relax.f90:2261-2336`).
struct RelaxMassScale {
    /// `rpar(1)`, $M_\odot$.
    new_mass: f64,
    /// `rpar(2)`.
    dlgm_per_step: f64,
    /// `rpar(3)`, years.
    change_mass_years_for_dt: f64,
}

impl RelaxHooks for RelaxMassScale {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_mass_scale",
            "star/private/relax.f90:2261-2275",
            |c| {
                c.max_model_number = None;
            },
        );
        model.dt_next = SECYER * self.change_mass_years_for_dt;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let new_mass = self.new_mass;
        let mut dlgm_per_step = self.dlgm_per_step;
        let sm = star_mass(model);
        if sm < 0.01 {
            dlgm_per_step *= 0.1;
        }

        if (sm - new_mass).abs() < 1.0e-12 * new_mass {
            set_star_mass(model, new_mass);
            return Ok(finished());
        }

        let relax_mass_scale_dt = SECYER * self.change_mass_years_for_dt;

        // Give a chance to stabilize.
        if model.dt < relax_mass_scale_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }

        let next = if new_mass < sm {
            let next =
                spyres_math::exp10(spyres_math::safe_log10(sm) - dlgm_per_step);
            if next < new_mass {
                new_mass
            } else {
                next
            }
        } else {
            let next =
                spyres_math::exp10(spyres_math::safe_log10(sm) + dlgm_per_step);
            if next > new_mass {
                new_mass
            } else {
                next
            }
        };
        set_star_mass(model, next);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_mass_scale` (`star/private/relax.f90:2195-2258`): changes the
/// total mass to `new_mass` ($M_\odot$) by rescaling the cell masses, by
/// `dlgm_per_step` in $\log_{10} M$ per step of `change_mass_years_for_dt`
/// years.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_mass <= 0` and the relax error
/// when the evolve loop fails.
pub(crate) fn do_relax_mass_scale(
    model: &mut StarModel,
    new_mass: f64,
    dlgm_per_step: f64,
    change_mass_years_for_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_mass <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_mass {new_mass} (star/private/relax.f90:2213-2217)"
        )));
    }
    if (new_mass - star_mass(model)).abs() <= 1.0e-12 * new_mass {
        set_star_mass(model, new_mass);
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("mass_scale", model);
    let max_model_number = model.controls.max_model_number;
    let eps_mdot_factor = model.controls.mix_wind.eps_mdot_factor;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    let relax_mass_scale_dt = SECYER * change_mass_years_for_dt;
    model.with_internal_controls_diff(
        "relax:do_relax_mass_scale:enter",
        "star/private/relax.f90:2225-2242",
        |c| {
            c.max_model_number = None;
            c.mix_wind.eps_mdot_factor = 0.0;
            c.max_years_for_timestep = relax_mass_scale_dt / SECYER;
        },
    );

    let mut hooks = RelaxMassScale {
        new_mass,
        dlgm_per_step,
        change_mass_years_for_dt,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    set_star_mass(model, new_mass);
    model.with_internal_controls_diff(
        "relax:do_relax_mass_scale:exit",
        "star/private/relax.f90:2243-2258",
        |c| {
            c.max_model_number = max_model_number;
            c.mix_wind.eps_mdot_factor = eps_mdot_factor;
            c.max_years_for_timestep = max_years_for_timestep;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// 0-based inclusive zone range `klo..=khi` for `minq`/`maxq`
/// (`khi = k_for_q(s, minq)`, `klo = k_for_q(s, maxq)`).
fn zone_range_for_q(model: &StarModel, minq: f64, maxq: f64) -> (usize, usize) {
    let khi = k_for_q_1based(model, minq);
    let klo = k_for_q_1based(model, maxq);
    (klo - 1, khi - 1)
}

/// `before_evolve_relax_Z` and `relax_Z_check_model`
/// (`star/private/relax.f90:3594-3701`).
struct RelaxZ {
    /// `rpar(1) = log(max(min_z, new_z))`.
    lnz_target: f64,
    /// `rpar(2)`.
    new_z: f64,
    /// `rpar(3) = abs(dlnz)`.
    dlnz: f64,
    /// `rpar(4)`.
    minq: f64,
    /// `rpar(5)`.
    maxq: f64,
}

impl RelaxHooks for RelaxZ {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_z",
            "star/private/relax.f90:3594-3610",
            |c| {
                c.max_model_number = None;
                c.ts_stop.max_timestep = SECYER;
            },
        );
        model.dt_next = model.controls.ts_stop.max_timestep;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let (lnz_target, new_z) = (self.lnz_target, self.new_z);
        let mut dlnz = self.dlnz;
        let (klo, khi) = zone_range_for_q(model, self.minq, self.maxq);

        let current_z = eval_current_z(model, klo, khi)?;

        if (current_z - new_z).abs() <= 1.0e-6 * new_z {
            return Ok(finished());
        }

        // MESA 26.4.1 object __relax_MOD_relax_z_check_model+0x2c2: `maxsd` operand order (#1301).
        let lnz = spyres_math::log(spyres_math::f_max_mesa(current_z, MIN_Z));

        if (lnz - lnz_target).abs() < dlnz {
            dlnz = (lnz - lnz_target).abs();
        }

        let new_lnz = if lnz_target < lnz {
            lnz - dlnz
        } else {
            lnz + dlnz
        };

        let next_z = if new_lnz >= MIN_DLNZ {
            spyres_math::exp(new_lnz)
        } else {
            new_z
        };

        // `set_z` failing sets `result_reason = nonzero_ierr` and terminates
        // without a termination code (`star/private/relax.f90:3687-3692`),
        // so `do_internal_evolve` returns `ierr = -1`.
        set_z(model, next_z, klo, khi)?;

        let update_initial_z = klo == 0 && khi == model.nz - 1;
        let max_timestep = SECYER * (model.dt / SECYER);
        model.with_internal_controls_diff(
            "relax:relax_z_check_model",
            "star/private/relax.f90:3693-3701",
            |c| {
                if update_initial_z {
                    c.initial_z = next_z;
                }
                c.ts_stop.max_timestep = max_timestep;
            },
        );
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_Z` (`star/private/relax.f90:3536-3591`): relaxes $Z$ between
/// `minq` and `maxq` to `new_z` by `dlnz` in $\ln Z$ per step.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_z` outside `[0, 1]`, a
/// `set_z` failure, and the relax error when the evolve loop fails.
pub(crate) fn do_relax_z(
    model: &mut StarModel,
    new_z: f64,
    dlnz: f64,
    minq: f64,
    maxq: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // A NaN `new_Z` passes `new_Z < 0 .or. new_Z > 1`
    // (`star/private/relax.f90:3553`).
    if new_z < 0.0 || new_z > 1.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_Z {new_z} (star/private/relax.f90:3554-3558)"
        )));
    }
    let nz = model.nz;
    let z = eval_current_z(model, 0, nz - 1)?;
    if (new_z - z).abs() <= 1.0e-6 * z {
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("z", model);
    // `relax.o` `do_relax_z+0xa7ed`: `maxsd %xmm2[z], %xmm5[new_Z]`.
    if spyres_math::f_max_mesa(new_z, z) > 1.0e-6
        && (new_z - z).abs() <= 1.0e-3 * new_z
    {
        let res = set_z(model, new_z, 0, nz - 1);
        if res.is_ok() {
            tap.exit(model);
        }
        return res;
    }
    let max_model_number = model.controls.max_model_number;
    model.with_internal_controls_diff(
        "relax:do_relax_z:enter",
        "star/private/relax.f90:3570-3582",
        |c| {
            c.max_model_number = None;
            c.initial_z = z;
        },
    );
    let mut hooks = RelaxZ {
        // `relax.o` `do_relax_z+0xabba`: `maxsd .LC29[min_z], %xmm0[new_Z]`.
        lnz_target: spyres_math::log(spyres_math::f_max_mesa(new_z, MIN_Z)),
        new_z,
        dlnz: dlnz.abs(),
        minq,
        maxq,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_z:exit",
        "star/private/relax.f90:3583-3591",
        |c| {
            c.max_model_number = max_model_number;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `before_evolve_relax_Y` and `relax_Y_check_model`
/// (`star/private/relax.f90:3761-3873`).
struct RelaxY {
    /// `rpar(1)`.
    new_y: f64,
    /// `rpar(2) = abs(dY)`.
    dy: f64,
    /// `rpar(3)`.
    minq: f64,
    /// `rpar(4)`.
    maxq: f64,
}

impl RelaxHooks for RelaxY {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_y",
            "star/private/relax.f90:3761-3775",
            |c| {
                c.max_model_number = None;
                c.ts_stop.max_timestep = SECYER;
            },
        );
        model.dt_next = model.controls.ts_stop.max_timestep;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let new_y = self.new_y;
        let mut dy = self.dy;
        let mut end_now = false;
        let (klo, khi) = zone_range_for_q(model, self.minq, self.maxq);

        let current_y = eval_current_y(model, klo, khi)?;
        if !current_y.is_finite() {
            return Err(StarError::ConvergenceFailure(format!(
                "relax_y_check_model: current_y = {current_y} \
                 (star/private/relax.f90:3812-3815)"
            )));
        }

        if (current_y - new_y).abs() < 1.0e-10 {
            return Ok(finished());
        }

        if (current_y - new_y).abs() < dy {
            dy = (current_y - new_y).abs();
            end_now = true;
        }

        let next_y = if new_y >= current_y {
            current_y + dy
        } else {
            current_y - dy
        };

        // `set_y` failing terminates without a termination code
        // (`star/private/relax.f90:3851-3856`).
        set_y(model, next_y, klo, khi)?;

        let actual_next_y = eval_current_y(model, klo, khi)?;

        if (actual_next_y - new_y).abs() < 1.0e-10 || end_now {
            return Ok(finished());
        }

        let update_initial_y = klo == 0 && khi == model.nz - 1;
        let max_timestep = SECYER * (model.dt / SECYER);
        model.with_internal_controls_diff(
            "relax:relax_y_check_model",
            "star/private/relax.f90:3864-3873",
            |c| {
                if update_initial_y {
                    c.initial_y = next_y;
                }
                c.ts_stop.max_timestep = max_timestep;
            },
        );
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_Y` (`star/private/relax.f90:3704-3758`): relaxes $Y$ between
/// `minq` and `maxq` to `new_y` by `dy` per step.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_y` outside `[0, 1]`, a
/// non-finite current $Y$, a `set_y` failure, and the relax error when the
/// evolve loop fails.
pub(crate) fn do_relax_y(
    model: &mut StarModel,
    new_y: f64,
    dy: f64,
    minq: f64,
    maxq: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let (klo, khi) = zone_range_for_q(model, minq, maxq);
    let y = eval_current_y(model, klo, khi)?;
    if !y.is_finite() {
        return Err(StarError::ConvergenceFailure(format!(
            "do_relax_Y: y = {y} (star/private/relax.f90:3730-3733)"
        )));
    }
    if (new_y - y).abs() <= 1.0e-6 * new_y {
        return Ok(());
    }
    if new_y < 0.0 || new_y > 1.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_Y {new_y} (star/private/relax.f90:3736-3740)"
        )));
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("y", model);
    let max_model_number = model.controls.max_model_number;
    model.with_internal_controls_diff(
        "relax:do_relax_y:enter",
        "star/private/relax.f90:3741-3750",
        |c| {
            c.max_model_number = None;
            c.initial_y = y;
        },
    );
    let mut hooks = RelaxY {
        new_y,
        dy: dy.abs(),
        minq,
        maxq,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_y:exit",
        "star/private/relax.f90:3751-3758",
        |c| {
            c.max_model_number = max_model_number;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `before_evolve_relax_composition`, `relax_composition_adjust_model` and
/// `relax_composition_check_model` (`star/private/relax.f90:424-547`).
struct RelaxComposition {
    interp: RelaxCompositionInterpolants,
    /// `ipar(2)`.
    num_steps_to_use: usize,
    /// `ipar(3)`.
    starting_model_number: usize,
}

impl RelaxHooks for RelaxComposition {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        Ok(())
    }

    fn adjust_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let lambda = RelaxCompositionInterpolants::eval_lambda(
            model.dt,
            model.job.timescale_for_relax_composition,
            model.model_number,
            self.starting_model_number,
            self.num_steps_to_use,
        )?;
        // Upstream sets `terminate` when `adjust_xa` returns `ierr /= 0` and
        // then overwrites it with `keep_going` (`star/private/relax.f90:
        // 469-474`), so a failed `adjust_xa` is ignored. Its only failing
        // path (`allocate(..., stat=ierr)`, `relax.f90:485-486`) returns
        // before `xa` is touched, and `apply_step` also fails only before it
        // changes `xa`, so the step continues with `xa` unchanged.
        // Reproduced; deferred bug #440.
        // `do_evolve_step_part1` starts fresh and sets the variables of the
        // unchanged composition (`star/private/evolve.f90:319, 409`) before
        // `adjust_model` runs.
        crate::hydro::vars::set_hydro_vars(model, false, false)?;
        let _ = self.interp.apply_step(model, lambda);
        // `adjust_xa` changes `xa` without setting `need_to_setvars`, so the
        // solve starts from the microphysics of the unchanged composition
        // (`star/private/evolve.f90:580`,
        // `star/private/solver_support.f90:108-118`).
        model.aux.need_to_setvars = false;
        Ok(RelaxHookResult::KeepGoing)
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let timescale = model.job.timescale_for_relax_composition;
        if timescale < 0.0 {
            if model.model_number as i64 - self.starting_model_number as i64
                >= self.num_steps_to_use as i64
            {
                return Ok(finished());
            }
        } else if model.generations > 1
            && model.dt > timescale
            && model.dt_old > timescale
        {
            return Ok(finished());
        }
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_composition` (`star/private/relax.f90:316-421`): relaxes the
/// composition toward `profile` (`xq`, `xa`) over `num_steps_to_use` steps,
/// or on `timescale_for_relax_composition`, with burning, mixing and element
/// diffusion off.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the profile's species count does
/// not match the model or its interpolants cannot be built, and the relax
/// error when the evolve loop fails.
pub(crate) fn do_relax_composition(
    model: &mut StarModel,
    num_steps_to_use: usize,
    profile: &CompositionProfile,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if profile.species != model.species {
        return Err(StarError::InvalidInput(format!(
            "relax_composition: profile has {} species, model has {} \
             (star/private/relax.f90:345-348)",
            profile.species, model.species
        )));
    }
    let interp = RelaxCompositionInterpolants::from_profile(profile)?;
    let tap = crate::io::phase_tap::RelaxScope::enter("comp", model);

    let next_max_model = Some(num_steps_to_use + model.model_number + 1);
    let (
        max_model_number,
        dxdt_nuc_factor,
        mix_factor,
        do_element_diffusion,
        include_composition_in_eps_grav,
    ) = model.with_internal_controls_diff(
        "relax:do_relax_composition:enter",
        "star/private/relax.f90:360-395",
        |c| {
            let max_model_number = c.max_model_number;
            c.max_model_number = next_max_model;
            let dxdt_nuc_factor = c.dxdt_nuc_factor;
            c.dxdt_nuc_factor = 0.0;
            let mix_factor = c.mix_factor;
            c.mix_factor = 0.0;
            let do_element_diffusion = c.do_element_diffusion;
            c.do_element_diffusion = false;
            let include_composition_in_eps_grav =
                c.include_composition_in_eps_grav;
            c.include_composition_in_eps_grav = false;
            (
                max_model_number,
                dxdt_nuc_factor,
                mix_factor,
                do_element_diffusion,
                include_composition_in_eps_grav,
            )
        },
    );
    let starting_dt_next = model.dt_next;

    let mut hooks = RelaxComposition {
        interp,
        num_steps_to_use,
        starting_model_number: model.model_number,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    model.dt_next = starting_dt_next;
    model.with_internal_controls_diff(
        "relax:do_relax_composition:exit",
        "star/private/relax.f90:400-421",
        |c| {
            c.max_model_number = max_model_number;
            c.dxdt_nuc_factor = dxdt_nuc_factor;
            c.mix_factor = mix_factor;
            c.do_element_diffusion = do_element_diffusion;
            c.include_composition_in_eps_grav = include_composition_in_eps_grav;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// `do1_relax_R_center` (`star/private/relax.f90:2616-2637`): sets
/// `R_center` and rebuilds every `lnR` outward from it so each cell keeps its
/// density, writing `xh(i_lnR, k)` (`store_lnR_in_xh` at `relax.f90:2633`) as
/// the first guess for the next model.
pub(crate) fn do1_relax_r_center(
    model: &mut StarModel,
    new_r_center: f64,
) -> Result<(), StarError> {
    model.r_center = new_r_center;
    let mut rp13 = model.r_center * model.r_center * model.r_center;
    for k in (0..model.nz).rev() {
        let dm = model.dm[k];
        let rho = model.rho[k];
        let dr3 = dm / (rho * FOUR_THIRDS_PI);
        let ln_r = spyres_math::log(rp13 + dr3) * ONE_THIRD;
        // Only `xh(i_lnR,k)` changes; `r` follows at the next `set_vars`
        // (`star/private/relax.f90:2633`).
        model.ln_r[k] = ln_r;
        model.store_cell_lnr_in_xh(k)?;
        rp13 += dr3;
    }
    Ok(())
}

/// `do1_relax_L_center` (`star/private/relax.f90:2871-2889`): sets
/// `L_center` and shifts both `L` and `xh(i_lum, k)` (`relax.f90:2886`) by
/// the change.
pub(crate) fn do1_relax_l_center(
    model: &mut StarModel,
    new_l_center: f64,
) -> Result<(), StarError> {
    let l_center_prev = model.l_center;
    model.l_center = new_l_center;
    // `if (i_lum == 0) return` (`star/private/relax.f90:2882-2883`): only
    // RSP has no `i_lum` (`alloc.f90:2317-2321`).
    if model.controls.rsp_flag {
        return Ok(());
    }
    let d_l = new_l_center - l_center_prev;
    for k in 0..model.nz {
        model.lum[k] += d_l;
        model.store_cell_lum_in_xh(k)?;
    }
    Ok(())
}

/// `do1_relax_core` (`star/private/relax.f90:2178-2192`): `next` in
/// $M_\odot$; `core_avg_rho` in g cm$^{-3}$, `core_avg_eps` in erg g$^{-1}$
/// s$^{-1}$.
fn do1_relax_core(
    model: &mut StarModel,
    next: f64,
    core_avg_rho: f64,
    core_avg_eps: f64,
) -> Result<(), StarError> {
    model.m_center = next * M_SUN;
    model.xmstar = model.mstar - model.m_center;
    let next_r_center = spyres_math::pow(
        model.m_center / (core_avg_rho * FOUR_THIRDS_PI),
        ONE_THIRD,
    );
    do1_relax_r_center(model, next_r_center)?;
    let next_l_center = model.m_center * core_avg_eps;
    do1_relax_l_center(model, next_l_center)
}

/// `before_evolve_relax_core` and `relax_core_check_model`
/// (`star/private/relax.f90:2063-2176`).
struct RelaxCore {
    new_core_mass: f64,
    dlg_core_mass_per_step: f64,
    years_for_dt: f64,
    core_avg_rho: f64,
    core_avg_eps: f64,
}

impl RelaxHooks for RelaxCore {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_core",
            "star/private/relax.f90:2063-2080",
            |c| {
                c.max_model_number = None;
            },
        );
        model.dt_next = SECYER * self.years_for_dt;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let new_core_mass = self.new_core_mass;
        let current_core_mass = model.m_center / M_SUN;
        if (new_core_mass - current_core_mass).abs() <= 1.0e-12 * new_core_mass
        {
            // A failed `do1_relax_core` is only reported; the relax still
            // ends `finished_okay` (`star/private/relax.f90:2112-2119`).
            let _ = do1_relax_core(
                model,
                new_core_mass,
                self.core_avg_rho,
                self.core_avg_eps,
            );
            return Ok(finished());
        }

        let relax_core_dt = SECYER * self.years_for_dt;
        // Give a chance to stabilize.
        if model.dt < relax_core_dt * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }

        let mut end_now = false;
        let next = if new_core_mass < current_core_mass {
            let next = spyres_math::exp10(
                spyres_math::safe_log10(current_core_mass)
                    - self.dlg_core_mass_per_step,
            );
            if next < new_core_mass {
                end_now = true;
                new_core_mass
            } else {
                next
            }
        } else {
            let next = spyres_math::exp10(
                // MESA 26.4.1 object __relax_MOD_relax_core_check_model+0x3b8: operand order per `maxsd`/`minsd` (#1301).
                spyres_math::log10(spyres_math::f_max_mesa(
                    current_core_mass,
                    1.0e-8,
                )) + self.dlg_core_mass_per_step,
            );
            if next > new_core_mass {
                end_now = true;
                new_core_mass
            } else {
                next
            }
        };

        // A failure sets `terminate` without a code, but `end_now` then
        // overrides it with `finished_okay` (`star/private/relax.f90:
        // 2153-2172`).
        let res =
            do1_relax_core(model, next, self.core_avg_rho, self.core_avg_eps);

        if end_now {
            return Ok(finished());
        }
        res?;
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_core` (`star/private/relax.f90:1999-2060`): moves the inner
/// boundary mass `M_center` to `new_core_mass` ($M_\odot$) by
/// `dlg_core_mass_per_step` in $\log_{10}$ per step of
/// `relax_core_years_for_dt` years, with `R_center` from `core_avg_rho` and
/// `L_center` from `core_avg_eps`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_core_mass <= 0` and the relax
/// error when the evolve loop fails.
pub(crate) fn do_relax_core(
    model: &mut StarModel,
    new_core_mass: f64,
    dlg_core_mass_per_step: f64,
    years_for_dt: f64,
    core_avg_rho: f64,
    core_avg_eps: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_core_mass <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_core_mass {new_core_mass} \
             (star/private/relax.f90:2022-2026)"
        )));
    }
    let current_core_mass = model.m_center / M_SUN;
    if (new_core_mass - current_core_mass).abs() <= 1.0e-12 * new_core_mass {
        do1_relax_core(model, new_core_mass, core_avg_rho, core_avg_eps)?;
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("core", model);
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.with_internal_controls_diff(
        "relax:do_relax_core:enter",
        "star/private/relax.f90:2035-2050",
        |c| {
            c.max_model_number = None;
            c.max_years_for_timestep = years_for_dt;
        },
    );
    let mut hooks = RelaxCore {
        new_core_mass,
        dlg_core_mass_per_step,
        years_for_dt,
        core_avg_rho,
        core_avg_eps,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_core:exit",
        "star/private/relax.f90:2051-2060",
        |c| {
            c.max_model_number = max_model_number;
            c.max_years_for_timestep = max_years_for_timestep;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}
/// `set_new_mass_for_relax_M_center` (`star/private/relax.f90:2477-2488`).
fn set_new_mass_for_relax_m_center(model: &mut StarModel, new_mass: f64) {
    model.mstar = new_mass * M_SUN;
    model.m_center = model.mstar - model.xmstar;
}

/// `before_evolve_relax_M_center` and `relax_M_center_check_model`
/// (`star/private/relax.f90:2392-2475`).
struct RelaxMCenter {
    new_mass: f64,
    dlgm_per_step: f64,
    dt_seconds: f64,
}

impl RelaxHooks for RelaxMCenter {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_m_center",
            "star/private/relax.f90:2392-2410",
            |c| {
                c.max_model_number = None;
            },
        );
        model.dt_next = self.dt_seconds;
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let new_mass = self.new_mass;
        let sm = star_mass(model);
        let mut end_now = false;
        let next = if new_mass < sm {
            let next = spyres_math::exp10(
                spyres_math::safe_log10(sm) - self.dlgm_per_step,
            );
            if next < new_mass {
                end_now = true;
                new_mass
            } else {
                next
            }
        } else {
            let next = spyres_math::exp10(
                spyres_math::safe_log10(sm) + self.dlgm_per_step,
            );
            if next > new_mass {
                end_now = true;
                new_mass
            } else {
                next
            }
        };

        if (sm - new_mass).abs() < 1.0e-15 || end_now {
            set_new_mass_for_relax_m_center(model, new_mass);
            return Ok(finished());
        }

        // Give a chance to stabilize.
        if model.dt < self.dt_seconds * 0.9 {
            return Ok(RelaxHookResult::KeepGoing);
        }

        set_new_mass_for_relax_m_center(model, next);
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_M_center` (`star/private/relax.f90:2339-2389`): changes the
/// total mass to `new_mass` ($M_\odot$) at fixed envelope mass `xmstar` by
/// moving `M_center`, `dlgm_per_step` in $\log_{10}$ per step of
/// `relax_M_center_dt` seconds.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_mass <= 0` and the relax error
/// when the evolve loop fails.
pub(crate) fn do_relax_m_center(
    model: &mut StarModel,
    new_mass: f64,
    dlgm_per_step: f64,
    dt_seconds: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_mass <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_mass {new_mass} (star/private/relax.f90:2354-2358)"
        )));
    }
    if (new_mass - star_mass(model)).abs() <= 1.0e-6 {
        set_star_mass(model, new_mass);
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("m_center", model);
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.with_internal_controls_diff(
        "relax:do_relax_m_center:enter",
        "star/private/relax.f90:2365-2380",
        |c| {
            c.max_model_number = None;
            c.max_years_for_timestep = dt_seconds / SECYER;
        },
    );
    let mut hooks = RelaxMCenter {
        new_mass,
        dlgm_per_step,
        dt_seconds,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_m_center:exit",
        "star/private/relax.f90:2381-2389",
        |c| {
            c.max_model_number = max_model_number;
            c.max_years_for_timestep = max_years_for_timestep;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}
/// `before_evolve_relax_tau_factor` and `relax_tau_factor_check_model`
/// (`star/private/relax.f90:1442-1502`).
struct RelaxTauFactor {
    new_tau_factor: f64,
    dlogtau_factor: f64,
}

impl RelaxHooks for RelaxTauFactor {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_tau_factor",
            "star/private/relax.f90:1442-1452",
            |c| {
                c.max_model_number = None;
            },
        );
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let new_tau_factor = self.new_tau_factor;
        let current = model.controls.tau_factor;
        if (current - new_tau_factor).abs() < 1.0e-15 {
            model.with_internal_controls_diff(
                "relax:relax_tau_factor_check_model:done",
                "star/private/relax.f90:1460-1470",
                |c| {
                    c.tau_factor = new_tau_factor;
                },
            );
            return Ok(finished());
        }
        let next = if new_tau_factor < current {
            let next = spyres_math::exp10(
                spyres_math::safe_log10(current) - self.dlogtau_factor,
            );
            if next < new_tau_factor {
                new_tau_factor
            } else {
                next
            }
        } else {
            let next = spyres_math::exp10(
                spyres_math::safe_log10(current) + self.dlogtau_factor,
            );
            if next > new_tau_factor {
                new_tau_factor
            } else {
                next
            }
        };
        let max_timestep = SECYER * (model.dt / SECYER);
        model.with_internal_controls_diff(
            "relax:relax_tau_factor_check_model:step",
            "star/private/relax.f90:1495-1502",
            |c| {
                c.tau_factor = next;
                c.ts_stop.max_timestep = max_timestep;
            },
        );
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_tau_factor` (`star/private/relax.f90:1394-1439`): relaxes
/// `tau_factor` to `new_tau_factor` by `dlogtau_factor` in $\log_{10}$ per
/// step, then sets `force_tau_factor` (`:1437`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `new_tau_factor <= 0` and the
/// relax error when the evolve loop fails.
pub(crate) fn do_relax_tau_factor(
    model: &mut StarModel,
    new_tau_factor: f64,
    dlogtau_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if new_tau_factor <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "invalid new_tau_factor {new_tau_factor} \
             (star/private/relax.f90:1410-1414)"
        )));
    }
    if (new_tau_factor - model.controls.tau_factor).abs() <= 1.0e-6 {
        model.with_internal_controls_diff(
            "relax:do_relax_tau_factor:noop",
            "star/private/relax.f90:1415-1422",
            |c| {
                c.tau_factor = new_tau_factor;
            },
        );
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("tau_factor", model);
    let max_model_number = model.controls.max_model_number;
    model.with_internal_controls_diff(
        "relax:do_relax_tau_factor:enter",
        "star/private/relax.f90:1423-1430",
        |c| {
            c.max_model_number = None;
        },
    );
    let mut hooks = RelaxTauFactor {
        new_tau_factor,
        dlogtau_factor,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_tau_factor:exit",
        "star/private/relax.f90:1431-1439",
        |c| {
            c.max_model_number = max_model_number;
        },
    );
    // `if (ierr == 0) s% force_tau_factor = s% tau_factor`
    // (`star/private/relax.f90:1437`).
    if res.is_ok() {
        model.aux.step_hist.force_tau_factor = model.controls.tau_factor;
        tap.exit(model);
    }
    res
}

/// `before_evolve_relax_irradiation` and `relax_irradiation_check_model`
/// (`star/private/relax.f90:1800-1874`).
struct RelaxIrradiation {
    /// `ipar(1)`, advanced while waiting for `dt`.
    adjust_model: i64,
    /// `ipar(2)`.
    max_num_steps: i64,
    new_irrad_flux: f64,
    new_irrad_col_depth: f64,
    old_irrad_flux: f64,
    old_irrad_col_depth: f64,
}

impl RelaxHooks for RelaxIrradiation {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        turn_off_winds(model);
        model.with_internal_controls_diff(
            "relax:before_evolve_relax_irradiation",
            "star/private/relax.f90:1800-1812",
            |c| {
                c.max_model_number = None;
            },
        );
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        let num_steps = model.model_number as i64 - self.adjust_model;
        let frac = num_steps as f64 / self.max_num_steps as f64;

        if model.dt < model.controls.max_years_for_timestep * SECYER {
            self.adjust_model += 1;
            return Ok(RelaxHookResult::KeepGoing);
        }

        if frac >= 1.0 {
            let new_irrad_flux = self.new_irrad_flux;
            let new_irrad_col_depth = self.new_irrad_col_depth;
            model.with_internal_controls_diff(
                "relax:relax_irradiation_check_model:done",
                "star/private/relax.f90:1855-1865",
                |c| {
                    c.irradiation_flux = new_irrad_flux;
                    c.column_depth_for_irradiation = new_irrad_col_depth;
                },
            );
            return Ok(finished());
        }

        let next_irrad_flux =
            frac * self.new_irrad_flux + (1.0 - frac) * self.old_irrad_flux;
        let next_irrad_col_depth = frac * self.new_irrad_col_depth
            + (1.0 - frac) * self.old_irrad_col_depth;
        model.with_internal_controls_diff(
            "relax:relax_irradiation_check_model:step",
            "star/private/relax.f90:1866-1874",
            |c| {
                c.irradiation_flux = next_irrad_flux;
                c.column_depth_for_irradiation = next_irrad_col_depth;
            },
        );
        Ok(RelaxHookResult::KeepGoing)
    }
}

/// `do_relax_irradiation` (`star/private/relax.f90:1743-1797`): ramps the
/// irradiation flux and column depth linearly to the new values over at
/// least `min_steps` steps taken at `relax_irradiation_max_yrs_dt`.
///
/// # Errors
/// Returns the relax error when the evolve loop fails.
pub(crate) fn do_relax_irradiation(
    model: &mut StarModel,
    min_steps: i64,
    new_irrad_flux: f64,
    new_irrad_col_depth: f64,
    relax_irradiation_max_yrs_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let mut hooks = RelaxIrradiation {
        adjust_model: model.model_number as i64,
        max_num_steps: min_steps,
        new_irrad_flux,
        new_irrad_col_depth,
        old_irrad_flux: model.controls.irradiation_flux,
        old_irrad_col_depth: model.controls.column_depth_for_irradiation,
    };
    if (hooks.new_irrad_flux - hooks.old_irrad_flux).abs() <= 1.0e-10
        && (hooks.new_irrad_col_depth - hooks.old_irrad_col_depth).abs()
            <= 1.0e-10
    {
        return Ok(());
    }
    let tap = crate::io::phase_tap::RelaxScope::enter("irradiation", model);
    let max_model_number = model.controls.max_model_number;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    model.with_internal_controls_diff(
        "relax:do_relax_irradiation:enter",
        "star/private/relax.f90:1770-1785",
        |c| {
            c.max_model_number = None;
            c.max_years_for_timestep = relax_irradiation_max_yrs_dt;
        },
    );
    let res = do_internal_evolve(model, &mut hooks, true, extras);
    model.with_internal_controls_diff(
        "relax:do_relax_irradiation:exit",
        "star/private/relax.f90:1786-1797",
        |c| {
            c.max_model_number = max_model_number;
            c.max_years_for_timestep = max_years_for_timestep;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

/// Configuration for [`do_relax_angular_momentum`] matching MESA `&star_job`
/// defaults (`star/defaults/star_job.defaults:1083-1088`,
/// `star/private/relax.f90:947-1232`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxAngularMomentumConfig {
    /// Angular momentum relaxation timescale $\tau_J$ in years
    /// (`timescale_for_relax_angular_momentum`, `1e-10` default).
    pub timescale_for_relax_angular_momentum: f64,
    /// Maximum timestep during angular momentum relaxation in years
    /// (`max_dt_for_relax_angular_momentum`, `1e-9` default).
    pub max_dt_for_relax_angular_momentum: f64,
    /// Target relaxation duration in units of
    /// `timescale_for_relax_angular_momentum`
    /// (`num_timescales_for_relax_angular_momentum`, `1000.0` default).
    pub num_timescales_for_relax_angular_momentum: f64,
    /// Hold constant $\Omega$ across innermost cells where `xq > xq_last`
    /// (`relax_angular_momentum_constant_omega_center`, `true` default).
    pub constant_omega_center: bool,
}

impl Default for RelaxAngularMomentumConfig {
    fn default() -> Self {
        Self {
            timescale_for_relax_angular_momentum: 1.0e-10,
            max_dt_for_relax_angular_momentum: 1.0e-9,
            num_timescales_for_relax_angular_momentum: 1000.0,
            constant_omega_center: true,
        }
    }
}

/// Evaluates `angular_momentum_relax_other_torque`
/// (`star/private/relax.f90:1171-1232`) across every zone of `model`.
fn eval_relax_extra_jdot(
    interpolant: &RelaxScalarInterpolant,
    config: RelaxAngularMomentumConfig,
    model: &StarModel,
) -> Result<Vec<f64>, StarError> {
    let nz = model.nz;
    if model.j_rot.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "do_relax_angular_momentum requires j_rot length {} >= nz {nz}",
            model.j_rot.len()
        )));
    }
    let (xq_star, vals) = interpolant.interpolate_to_model(model)?;
    let mut jdot = vec![0.0_f64; nz];
    // Upstream divides by `s% dt` with no check (`star/private/relax.f90:
    // 1196-1206`); with `j_rot_flag` the difference is taken from
    // `j_rot_start` (`:1197-1201`).
    let dt = model.dt;
    let tau_sec = config.timescale_for_relax_angular_momentum * SECYER;
    let factor = 1.0 - spyres_math::exp(-dt / tau_sec);
    let j_ref: Vec<f64> = if model.controls.j_rot_flag {
        if model.aux.j_rot_start.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "do_relax_angular_momentum with j_rot_flag requires \
                 j_rot_start length {} >= nz {nz}",
                model.aux.j_rot_start.len()
            )));
        }
        model.aux.j_rot_start[..nz].to_vec()
    } else {
        model.j_rot[..nz].to_vec()
    };
    for k in 0..nz {
        jdot[k] = factor * (vals[k] - j_ref[k]) / dt;
    }
    if config.constant_omega_center {
        if let Some(&x_last) = interpolant.xq().last() {
            if model.aux.i_rot.len() < nz {
                return Err(StarError::InvalidInput(format!(
                    "do_relax_angular_momentum requires i_rot length {} >= nz \
                     {nz}",
                    model.aux.i_rot.len()
                )));
            }
            // Matches `relax.f90:1208-1213` (full loop scan without exit).
            let mut k_inner: Option<usize> = None;
            for k in 1..nz {
                if xq_star[k] > x_last {
                    k_inner = Some(k - 1);
                }
            }
            if let Some(ki) = k_inner {
                let i_rot_ki = model.aux.i_rot[ki];
                let omega_target = vals[ki] / i_rot_ki;
                for k in (ki + 1)..nz {
                    let j_rot_target = omega_target * model.aux.i_rot[k];
                    // `relax.f90:1219-1227`.
                    jdot[k] = factor * (j_rot_target - j_ref[k]) / dt;
                }
            }
        }
    }
    Ok(jdot)
}

/// Delegating [`StarExtras`] adapter that supplies `other_torque` during
/// [`do_relax_angular_momentum`] while forwarding all other hooks to `inner`.
struct RelaxExtrasAdapter<'a> {
    inner: &'a mut dyn StarExtras,
    interpolant: &'a RelaxScalarInterpolant,
    config: RelaxAngularMomentumConfig,
}

impl StarExtras for RelaxExtrasAdapter<'_> {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.inner.extras_controls(model)
    }

    fn extras_startup(
        &mut self,
        m: &mut StarModel,
        r: bool,
    ) -> Result<(), StarError> {
        self.inner.extras_startup(m, r)
    }

    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_net::NetGeneralInfo,
    ) -> Result<(), StarError> {
        self.inner.set_rate_factors(model, net_info)
    }

    fn extras_start_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.inner.extras_start_step(m)
    }

    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.inner.extras_check_model(m)
    }

    fn other_timestep_limit(
        &mut self,
        m: &mut StarModel,
        skip_hard_limit: bool,
        dt: f64,
    ) -> (ExtrasDirective, f64) {
        self.inner.other_timestep_limit(m, skip_hard_limit, dt)
    }

    fn extras_finish_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.inner.extras_finish_step(m)
    }

    fn extras_after_evolve(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        self.inner.extras_after_evolve(m)
    }

    fn other_wind(
        &self,
        m: &StarModel,
        l: f64,
        ms: f64,
        r: f64,
        t: f64,
    ) -> Result<Option<f64>, StarError> {
        self.inner.other_wind(m, l, ms, r, t)
    }

    fn other_adjust_mdot(
        &mut self,
        m: &mut StarModel,
        current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        self.inner.other_adjust_mdot(m, current_mdot)
    }

    fn other_torque(&self, m: &StarModel) -> Option<Vec<f64>> {
        eval_relax_extra_jdot(self.interpolant, self.config, m).ok()
    }

    fn apply_other_torque(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        let jdot = eval_relax_extra_jdot(self.interpolant, self.config, m)?;
        m.aux.extra_jdot.resize(m.nz, 0.0);
        m.aux.extra_jdot[..m.nz].copy_from_slice(&jdot);
        Ok(())
    }

    fn other_torque_implicit(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn other_energy(&self, m: &StarModel) -> Option<Vec<f64>> {
        self.inner.other_energy(m)
    }

    fn other_pressure(&mut self, m: &mut StarModel) -> Result<(), StarError> {
        self.inner.other_pressure(m)
    }

    fn other_build_initial_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<bool, StarError> {
        self.inner.other_build_initial_model(model, bundle)
    }

    fn other_rsp_build_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        self.inner.other_rsp_build_model(model, bundle)
    }

    fn other_rsp_linear_analysis(
        &mut self,
        model: &mut StarModel,
        chem: &RspChemCache,
        log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        self.inner.other_rsp_linear_analysis(model, chem, log_dir)
    }

    fn extra_history_columns(
        &self,
        m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.inner.extra_history_columns(m)
    }

    fn extra_profile_columns(
        &self,
        m: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        self.inner.extra_profile_columns(m)
    }

    fn extra_history_header_items(
        &self,
        m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.inner.extra_history_header_items(m)
    }

    fn extra_profile_header_items(
        &self,
        m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.inner.extra_profile_header_items(m)
    }

    fn other_photo_write(
        &self,
        m: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        self.inner.other_photo_write(m)
    }

    fn other_photo_read(
        &mut self,
        m: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        self.inner.other_photo_read(m, records)
    }

    fn supports_photo_xtra(&self) -> bool {
        self.inner.supports_photo_xtra()
    }

    fn extra_info(
        &self,
        m: &StarModel,
    ) -> Result<(Vec<i32>, Vec<f64>), StarError> {
        self.inner.extra_info(m)
    }

    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.inner.set_staged_case_dir(case_dir);
    }

    fn set_profile_output(&mut self, enabled: bool) {
        self.inner.set_profile_output(enabled);
    }

    fn set_logs_dir(&mut self, logs_dir: Option<&Path>) {
        self.inner.set_logs_dir(logs_dir);
    }

    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        self.inner.other_overshooting_scheme_handle()
    }

    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<OtherAdjustMltGradtFractionHandle> {
        self.inner.other_adjust_mlt_gradt_fraction_handle()
    }

    fn other_cgrav_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_cgrav_handle()
    }

    fn other_alpha_mlt_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_alpha_mlt_handle()
    }

    fn other_gradr_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_gradr_factor_handle()
    }

    fn other_energy_implicit_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_energy_implicit_handle()
    }

    fn other_momentum_implicit_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_momentum_implicit_handle()
    }

    fn other_opacity_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_opacity_factor_handle()
    }

    fn other_screening_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherScreeningHandle> {
        self.inner.other_screening_handle()
    }

    fn other_kap_get_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherKapGetHandle> {
        self.inner.other_kap_get_handle()
    }

    fn set_op_mono_factors_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::SetOpMonoFactorsHandle> {
        self.inner.set_op_mono_factors_handle()
    }

    fn other_eval_i_rot_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEvalIRotHandle> {
        self.inner.other_eval_i_rot_handle()
    }

    fn other_eval_fp_ft_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEvalFpFtHandle> {
        self.inner.other_eval_fp_ft_handle()
    }

    fn other_am_mixing_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        self.inner.other_am_mixing_handle()
    }

    fn other_eps_grav_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEpsGravHandle> {
        self.inner.other_eps_grav_handle()
    }

    fn other_astero_freq_corr_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherAsteroFreqCorrHandle> {
        self.inner.other_astero_freq_corr_handle()
    }

    fn other_diffusion_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionFactorHandle> {
        self.inner.other_diffusion_factor_handle()
    }

    fn other_diffusion_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionHandle> {
        self.inner.other_diffusion_handle()
    }

    fn other_diffusion_coefficients_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionCoefficientsHandle> {
        self.inner.other_diffusion_coefficients_handle()
    }

    fn other_kap_get_op_mono_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherKapGetOpMonoHandle> {
        self.inner.other_kap_get_op_mono_handle()
    }

    fn other_net_get_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherNetGetHandle> {
        self.inner.other_net_get_handle()
    }

    fn other_net_derivs_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherNetDerivsHandle> {
        self.inner.other_net_derivs_handle()
    }

    fn other_eos_hooks_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEosHooksHandle> {
        self.inner.other_eos_hooks_handle()
    }

    fn other_kap_hooks_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherKapHooksHandle> {
        self.inner.other_kap_hooks_handle()
    }

    fn other_export_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherExportPulseDataHandle> {
        self.inner.other_export_pulse_data_handle()
    }

    fn other_get_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherGetPulseDataHandle> {
        self.inner.other_get_pulse_data_handle()
    }

    fn other_edit_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEditPulseDataHandle> {
        self.inner.other_edit_pulse_data_handle()
    }
}

fn validate_angular_momentum_relax_inputs(
    timescale: f64,
    max_dt: f64,
    num_timescales: f64,
    xq: &[f64],
    values: &[f64],
) -> Result<RelaxScalarInterpolant, StarError> {
    // Upstream checks none of the timescales or target values
    // (`star/private/relax.f90:950-1012`); only the interpolation needs
    // two points.
    let _ = (timescale, max_dt, num_timescales);
    if values.len() != xq.len() || values.len() < 2 {
        return Err(StarError::InvalidInput(format!(
            "do_relax_angular_momentum requires matching slices of len >= 2, \
             got ({}, {})",
            xq.len(),
            values.len()
        )));
    }
    RelaxScalarInterpolant::from_slices(xq, values)
}

struct SavedScalarRelaxState {
    max_model_number: Option<usize>,
    dxdt_nuc_factor: f64,
    mix_factor: f64,
    do_element_diffusion: bool,
    dt_next: f64,
    time_sec: f64,
}

impl SavedScalarRelaxState {
    fn enter(
        model: &mut StarModel,
        max_steps_to_use: usize,
        max_dt_years: f64,
    ) -> (Self, usize) {
        let max_model_number_target = model
            .model_number
            .saturating_add(max_steps_to_use)
            .saturating_add(1);
        let saved = Self {
            max_model_number: model.controls.max_model_number,
            dxdt_nuc_factor: model.controls.dxdt_nuc_factor,
            mix_factor: model.controls.mix_factor,
            do_element_diffusion: model.controls.do_element_diffusion,
            dt_next: model.dt_next,
            time_sec: model.time_sec,
        };
        model.with_internal_controls_diff(
            "relax:do_relax_angular_momentum:enter_scalar",
            "star/private/relax.f90:1005-1020",
            |c| {
                c.max_model_number = Some(max_model_number_target);
                c.dxdt_nuc_factor = 0.0;
                c.mix_factor = 0.0;
                c.do_element_diffusion = false;
            },
        );
        // `relax.o` `do_relax_angular_momentum+0x11270`:
        // `minsd %xmm2[dt_next], %xmm0[max_dt*secyer]`.
        model.dt_next =
            spyres_math::f_min_mesa(max_dt_years * SECYER, model.dt_next);
        // `time = s% time; s% time = 0d0` (`star/private/relax.f90:1017-1018`):
        // only `time` is zeroed; `star_age` follows from it at each step.
        model.time_sec = 0.0;
        (saved, max_model_number_target)
    }

    fn restore(self, model: &mut StarModel) {
        model.dt_next = self.dt_next;
        model.with_internal_controls_diff(
            "relax:do_relax_angular_momentum:restore_scalar",
            "star/private/relax.f90:1028-1036",
            |c| {
                c.max_model_number = self.max_model_number;
                c.dxdt_nuc_factor = self.dxdt_nuc_factor;
                c.mix_factor = self.mix_factor;
                c.do_element_diffusion = self.do_element_diffusion;
            },
        );
        // `s% time = time` (`star/private/relax.f90:1034`); `star_age` is
        // the one `restore_stuff` put back (`relax.f90:4245`).
        model.time_sec = self.time_sec;
    }
}

/// `before_evolve_relax_angular_momentum`,
/// `relax_angular_momentum_adjust_model`, and
/// `relax_angular_momentum_check_model` (`star/private/relax.f90:1067-1169`).
struct RelaxAngularMomentum<'a> {
    interpolant: &'a RelaxScalarInterpolant,
    config: RelaxAngularMomentumConfig,
    max_model_number: usize,
}

/// A `terminate` with no termination code: `adjust_angular_momentum`
/// failed (`star/private/relax.f90:1120`), so the relax returns `ierr = -1`.
const AM_INTERP_FAILED: &str = "relax_angular_momentum interpolation failed";

impl RelaxHooks for RelaxAngularMomentum<'_> {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `adjust_angular_momentum` only computes the printed `avg_err`; a
        // failed interpolation sets `terminate` without a code, which the
        // age and model-number checks overwrite with `finished_okay`
        // (`star/private/relax.f90:1117-1137`).
        let mut result = RelaxHookResult::KeepGoing;
        if self.interpolant.interpolate_to_model(model).is_err() {
            result = RelaxHookResult::Terminate(String::from(AM_INTERP_FAILED));
        }
        if model.star_age
            >= self.config.timescale_for_relax_angular_momentum
                * self.config.num_timescales_for_relax_angular_momentum
            || model.model_number >= self.max_model_number
        {
            result =
                RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY));
        }
        Ok(result)
    }
}

/// `do_relax_angular_momentum` (`star/private/relax.f90:947-1232`): relaxes
/// specific angular momentum `j_rot` toward `(xq, angular_momentum)` via
/// explicit torque over
/// `num_timescales_for_relax_angular_momentum * timescale_for_relax_angular_momentum`
/// years (or at most `max_steps_to_use` steps) with nuclear burning, mixing,
/// angular-momentum diffusion (`am_d_mix_factor`), and element diffusion
/// disabled.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for non-positive or non-finite timing
/// controls or invalid profile grids, or [`StarError`] when the internal
/// evolution loop fails.
pub fn do_relax_angular_momentum(
    model: &mut StarModel,
    max_steps_to_use: usize,
    angular_momentum: &[f64],
    xq: &[f64],
    config: RelaxAngularMomentumConfig,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let interpolant = validate_angular_momentum_relax_inputs(
        config.timescale_for_relax_angular_momentum,
        config.max_dt_for_relax_angular_momentum,
        config.num_timescales_for_relax_angular_momentum,
        xq,
        angular_momentum,
    )?;
    let tap = crate::io::phase_tap::RelaxScope::enter("jrot", model);

    let (saved, max_model_number_target) = SavedScalarRelaxState::enter(
        model,
        max_steps_to_use,
        config.max_dt_for_relax_angular_momentum,
    );
    // `star/private/relax.f90:982`.
    let line = spyres_utils::fortran_write::write_list_directed(
        &[
            spyres_utils::fortran_format::FortranValue::Str(
                "relax_angular_momentum: max_steps_to_use",
            ),
            spyres_utils::fortran_format::FortranValue::Int(
                i64::try_from(max_steps_to_use).unwrap_or(i64::MAX),
            ),
        ],
        false,
    )
    .map_err(StarError::InvalidInput)?;
    println!("{line}");
    let am_d_mix_factor = model.controls.mix_wind.am_d_mix_factor;
    let max_timestep = model.controls.ts_stop.max_timestep;
    let use_other_torque = model.controls.use_other_torque;
    let next_max_timestep = config.max_dt_for_relax_angular_momentum * SECYER;
    model.with_internal_controls_diff(
        "relax:do_relax_angular_momentum:enter",
        "star/private/relax.f90:983-996",
        |c| {
            c.mix_wind.am_d_mix_factor = 0.0;
            c.ts_stop.max_timestep = next_max_timestep;
            c.use_other_torque = true;
        },
    );

    let mut hooks = RelaxAngularMomentum {
        interpolant: &interpolant,
        config,
        max_model_number: max_model_number_target,
    };
    let mut adapter = RelaxExtrasAdapter {
        inner: extras,
        interpolant: &interpolant,
        config,
    };
    let res = do_internal_evolve(model, &mut hooks, true, &mut adapter);

    saved.restore(model);
    model.with_internal_controls_diff(
        "relax:do_relax_angular_momentum:exit",
        "star/private/relax.f90:1025-1038",
        |c| {
            c.mix_wind.am_d_mix_factor = am_d_mix_factor;
            c.ts_stop.max_timestep = max_timestep;
            c.use_other_torque = use_other_torque;
        },
    );
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

#[cfg(test)]
#[path = "../unit_tests/inline/init_relax_mass_comp.rs"]
mod tests;
