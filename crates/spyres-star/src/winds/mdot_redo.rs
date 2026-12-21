// SPDX-License-Identifier: GPL-3.0-or-later
//! Critical-rotation implicit wind-revision redo loop (`setup_for_implicit_mdot_loop`
//! and `select_mdot_action` in `star/private/evolve.f90:747-1057`, paired with
//! `set_surf_avg_rotation_info` in `star/private/hydro_rotation.f90:593-744`).

use spyres_const::{CLIGHT, CRAD, M_SUN, PI, SECYER};

use crate::state::model::StarModel;

/// Action selected by [`MdotRedoState::select_action`] after a converged Henyey
/// structure-burn-mix trial (`select_mdot_action` in `evolve.f90:788-1057`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectMdotAction {
    /// Accept the current `model.mstar_dot` and proceed to `timestep_controller`.
    Accept,
    /// Restore `model` to start-of-step values, set `model.mstar_dot = new_mdot`,
    /// and re-run `do_adjust_mass_step` + `do_struct_burn_mix` at the same `dt`.
    RedoWithMdot(f64),
    /// Cannot bring $\Omega / \Omega_{\mathrm{crit}}$ below limit at current `dt`;
    /// trigger an outer timestep-reduction retry.
    ForceRetry,
}

/// Evaluates optical-depth mass-averaged $\langle \Omega / \Omega_{\mathrm{crit}} \rangle_{\mathrm{surf}}$
/// across $[\tau_{\min}, \tau_{\max}]$ (`set_surf_avg_rotation_info` in
/// `star/private/hydro_rotation.f90:588-739`), called from the implicit-wind
/// loop (`star/private/evolve.f90:847-848`): stores the surface averages and
/// returns `s% w_div_w_crit_avg_surf`.
pub fn eval_surf_avg_w_div_w_crit(model: &mut StarModel) -> f64 {
    // Upstream reads `s% surf_avg_tau_min` and `s% surf_avg_tau`. If a Rust
    // caller customized `mix_wind.surf_avg_tau*` directly while leaving
    // `output.surf_avg_tau*` at its defaults `(1.0, 100.0)`, apply those bounds
    // temporarily around `eval_surf_avg_rotation_info`.
    let mw_taus = (
        model.controls.mix_wind.surf_avg_tau_min,
        model.controls.mix_wind.surf_avg_tau,
    );
    let out_taus = (
        model.controls.output.surf_avg_tau_min,
        model.controls.output.surf_avg_tau,
    );
    let forward_mw_override = mw_taus != out_taus && out_taus == (1.0, 100.0);
    if forward_mw_override {
        model.with_internal_controls_diff(
            "mdot_redo:surf_avg_tau_forward",
            "star/private/winds.f90",
            |c| {
                c.output.surf_avg_tau_min = mw_taus.0;
                c.output.surf_avg_tau = mw_taus.1;
            },
        );
    }
    crate::io::report::set_surf_avg_rotation_info(model);
    let w_div_w_crit = model.aux.surf_avg_rot.w_div_w_crit;
    if forward_mw_override {
        model.with_internal_controls_diff(
            "mdot_redo:surf_avg_tau_restore",
            "star/private/winds.f90",
            |c| {
                c.output.surf_avg_tau_min = out_taus.0;
                c.output.surf_avg_tau = out_taus.1;
            },
        );
    }
    w_div_w_crit
}

/// Per-attempt state machine for implicit wind and `max_mdot_redo_cnt`
/// rotational mass-loss iteration (`evolve.f90:747-1057`).
#[derive(Debug, Clone)]
pub struct MdotRedoState {
    ignored_first_step: bool,
    mstar_dot_tracked: f64,
    w_div_w_crit: f64,
    surf_limit: f64,
    mdot_redo_cnt: usize,
    max_mdot_redo_cnt: usize,
    max_wind_mdot: f64,
    have_too_large_wind_mdot: bool,
    have_too_small_wind_mdot: bool,
    too_large_wind_mdot: f64,
    too_small_wind_mdot: f64,
    explicit_mdot: f64,
    abs_mstar_delta: f64,
    iwind_redo_cnt: usize,
    iwind_max_redo_cnt: usize,
    iwind_tolerance: f64,
    iwind_lambda: f64,
}

impl MdotRedoState {
    /// Initializes the redo state before the first `do_adjust_mass_step` try of a
    /// timestep (`setup_for_implicit_mdot_loop` in `evolve.f90:747-785`).
    pub fn setup(model: &mut StarModel) -> Self {
        // Upstream tests `s% generations == 2` (`star/private/evolve.f90:768`),
        // true during every step once `new_generation` has run.
        let has_prev_generation = model.generations == 2;
        Self::setup_with_generation(model, has_prev_generation)
    }

    /// Initializes the redo state with an explicit `has_prev_generation` flag
    /// (`s% generations == 2` in `evolve.f90:768`).
    pub fn setup_with_generation(
        model: &mut StarModel,
        has_prev_generation: bool,
    ) -> Self {
        let surf_limit = model.controls.surf_omega_div_omega_crit_limit;
        let max_cnt = model.controls.mix_wind.max_mdot_redo_cnt;
        let explicit_mdot = model.mstar_dot;
        let mdot_old = model.aux.step_hist.mstar_dot_old;
        let was_in_limit = model.aux.step_hist.was_in_implicit_wind_limit;
        let rev_fac = model.controls.mix_wind.mdot_revise_factor;

        let mut ignored_first_step = false;
        let mut mdot_redo_cnt = 0_usize;
        if was_in_limit
            && has_prev_generation
            && mdot_old.abs() > 0.0
            && ((model.mstar_dot - mdot_old) / mdot_old).abs() + 1.0 > rev_fac
        {
            model.mstar_dot = mdot_old;
            mdot_redo_cnt = 1;
            ignored_first_step = true;
        }

        Self {
            ignored_first_step,
            mstar_dot_tracked: 0.0,
            w_div_w_crit: -1.0,
            surf_limit,
            mdot_redo_cnt,
            max_mdot_redo_cnt: max_cnt,
            max_wind_mdot: 10.0 * M_SUN / SECYER,
            have_too_large_wind_mdot: false,
            have_too_small_wind_mdot: false,
            too_large_wind_mdot: 0.0,
            too_small_wind_mdot: 0.0,
            explicit_mdot,
            abs_mstar_delta: 0.0,
            iwind_redo_cnt: 0,
            iwind_max_redo_cnt: model.controls.max_tries_for_implicit_wind,
            iwind_tolerance: model.controls.iwind_tolerance,
            iwind_lambda: model.controls.iwind_lambda,
        }
    }

    /// Evaluates `select_mdot_action` (`evolve.f90:788-1057`) on a converged
    /// post-Henyey trial at `dt` (s) using [`crate::inlist::runner::DefaultStarExtras`].
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] as
    /// [`Self::select_action_with_extras`] does.
    pub fn select_action(
        &mut self,
        model: &mut StarModel,
        dt: f64,
    ) -> Result<SelectMdotAction, crate::controls::StarError> {
        let mut extras = crate::inlist::runner::DefaultStarExtras;
        self.select_action_with_extras(model, dt, &mut extras)
    }

    /// Evaluates `select_mdot_action` (`evolve.f90:788-1057`) on a converged
    /// post-Henyey trial at `dt` (s) with explicit [`crate::inlist::runner::StarExtras`].
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if a custom `other_wind` hook fails
    /// with a non-retriable configuration error during `iwind` evaluation.
    pub fn select_action_with_extras(
        &mut self,
        model: &mut StarModel,
        dt: f64,
        extras: &mut dyn crate::inlist::runner::StarExtras,
    ) -> Result<SelectMdotAction, crate::controls::StarError> {
        if model.mstar_dot == 0.0 || self.max_mdot_redo_cnt == 0 {
            return Ok(SelectMdotAction::Accept);
        }

        if self.iwind_redo_cnt < self.iwind_max_redo_cnt
            && self.iwind_lambda > 0.0
        {
            let saved_mdot = model.mstar_dot;
            // `star/private/evolve.f90:800-821` calls live `get_phot_info`
            // (`do_set_mdot_live_phot_with_extras`) before `set_mdot` on the
            // end-of-step star without saving/restoring `s% rotational_mdot_boost`;
            // `set_current_to_old` (`evolve_support.f90:147-240`) leaves it
            // untouched across redos, and any retry resets it in `do_step_part1`.
            match crate::winds::winds::do_set_mdot_live_phot_with_extras(
                model, extras,
            ) {
                Ok(_) => {}
                Err(e) if !e.is_retriable() => {
                    model.mstar_dot = saved_mdot;
                    return Err(e);
                }
                Err(_) => {
                    model.mstar_dot = saved_mdot;
                    return Ok(SelectMdotAction::ForceRetry);
                }
            }
            let implicit_mdot = model.mstar_dot;
            if (self.explicit_mdot - implicit_mdot).abs()
                > implicit_mdot.abs() * self.iwind_tolerance
            {
                model.mstar_dot = saved_mdot;
                let next_mdot = self.explicit_mdot
                    + self.iwind_lambda * (implicit_mdot - self.explicit_mdot);
                self.explicit_mdot = next_mdot;
                self.iwind_redo_cnt += 1;
                return Ok(SelectMdotAction::RedoWithMdot(next_mdot));
            }
            // Within tolerance: `s% mstar_dot` keeps the value `set_mdot`
            // just gave it (`star/private/evolve.f90:807-821`).
            self.iwind_max_redo_cnt = self.iwind_redo_cnt;
        }

        if !model.controls.rotation_flag {
            return Ok(SelectMdotAction::Accept);
        }

        let mstar_dot_prev = self.mstar_dot_tracked;
        self.mstar_dot_tracked = model.mstar_dot;
        let mstar_dot = model.mstar_dot;
        let wind_mdot = -mstar_dot;

        if self.mdot_redo_cnt == 1 || self.ignored_first_step {
            // `star/private/evolve.f90:836-842`, with no clamps or
            // fallbacks: `r_phot = sqrt(L(1)/(pi*crad*clight*pow4(Teff)))`
            // and `eval_kh_timescale` (`star_utils.f90:2890-2897`), which is
            // 0 for `L <= 0`, giving an infinite `max_wind_mdot`.
            let l1 = model.lum[0];
            let r_phot = (l1
                / (PI * CRAD * CLIGHT * spyres_math::pow4(model.teff)))
            .sqrt();
            let kh_timescale = if l1 <= 0.0 {
                0.0
            } else {
                0.75 * model.cgrav[0] * model.mstar * model.mstar
                    / (r_phot * l1)
            };
            let dmskhf = model.controls.mix_wind.rotational_mdot_kh_fac;
            let dmsfac = model.controls.mix_wind.rotational_mdot_boost_fac;
            self.max_wind_mdot = dmskhf * model.mstar / kh_timescale;
            if wind_mdot > 0.0 {
                // `evolve.o` `do_evolve_step_part2+0x9bb0`:
                // `minsd %xmm2[wind_mdot*dmsfac], %xmm0[max_wind_mdot]`.
                self.max_wind_mdot = spyres_math::f_min_mesa(
                    self.max_wind_mdot,
                    wind_mdot * dmsfac,
                );
            }
        }

        let w_prev = self.w_div_w_crit;
        self.w_div_w_crit = eval_surf_avg_w_div_w_crit(model);
        let w = self.w_div_w_crit;
        let tol = model.controls.mix_wind.surf_omega_div_omega_crit_tol;

        if wind_mdot >= self.max_wind_mdot {
            if self.mdot_redo_cnt > 0 || w > self.surf_limit {
                return Ok(SelectMdotAction::ForceRetry);
            }
            return Ok(SelectMdotAction::Accept);
        }

        if w <= self.surf_limit && self.mdot_redo_cnt == 0 {
            model.aux.step_hist.was_in_implicit_wind_limit = false;
            return Ok(SelectMdotAction::Accept);
        }
        if w <= self.surf_limit && model.mstar_dot == self.explicit_mdot {
            return Ok(SelectMdotAction::Accept);
        }

        model.aux.step_hist.was_in_implicit_wind_limit = true;
        if dt / SECYER < model.controls.mix_wind.min_years_dt_for_redo_mdot {
            return Ok(SelectMdotAction::Accept);
        }

        self.mdot_redo_cnt += 1;
        let rev_fac = model.controls.mix_wind.mdot_revise_factor;

        if self.mdot_redo_cnt == 1 {
            self.have_too_small_wind_mdot = true;
            self.too_small_wind_mdot = wind_mdot;
            let mut next = if mstar_dot < 0.0 {
                mstar_dot * rev_fac
            } else {
                mstar_dot / rev_fac
            };
            if -next > self.max_wind_mdot {
                next = -self.max_wind_mdot;
            }
            self.abs_mstar_delta = next.abs();
            return Ok(SelectMdotAction::RedoWithMdot(next));
        } else if self.mdot_redo_cnt == 2 && self.ignored_first_step {
            self.abs_mstar_delta = model.aux.step_hist.mstar_dot_old.abs();
        }

        if w <= self.surf_limit
            && self.have_too_small_wind_mdot
            && ((wind_mdot - self.too_small_wind_mdot) / wind_mdot).abs() < tol
        {
            return Ok(SelectMdotAction::Accept);
        }

        if self.mdot_redo_cnt >= self.max_mdot_redo_cnt {
            return Ok(SelectMdotAction::ForceRetry);
        }
        if w > self.surf_limit
            && w_prev >= self.surf_limit
            && -mstar_dot >= self.max_wind_mdot
        {
            return Ok(SelectMdotAction::ForceRetry);
        }

        if w >= self.surf_limit {
            if !self.have_too_small_wind_mdot
                || wind_mdot > self.too_small_wind_mdot
            {
                self.too_small_wind_mdot = wind_mdot;
                self.have_too_small_wind_mdot = true;
            }
        } else if w < self.surf_limit
            && (!self.have_too_large_wind_mdot
                || wind_mdot < self.too_large_wind_mdot)
        {
            // `else if (w_div_w_crit < surf_omega_div_omega_crit_limit)`
            // (`star/private/evolve.f90:986`): a NaN `w_div_w_crit` records
            // neither bound.
            self.too_large_wind_mdot = wind_mdot;
            self.have_too_large_wind_mdot = true;
        }

        let next =
            if self.have_too_large_wind_mdot && self.have_too_small_wind_mdot {
                if ((self.too_large_wind_mdot - self.too_small_wind_mdot)
                    / self.too_large_wind_mdot)
                    .abs()
                    < tol
                {
                    -self.too_large_wind_mdot
                } else {
                    -0.5 * (self.too_large_wind_mdot + self.too_small_wind_mdot)
                }
            } else {
                let boost = model.controls.mix_wind.implicit_mdot_boost;
                let mut nxt = if self.have_too_small_wind_mdot {
                    if self.mdot_redo_cnt % 2 == 1 {
                        mstar_dot - boost * self.abs_mstar_delta
                    } else if mstar_dot < 0.0 {
                        mstar_dot * rev_fac
                    } else {
                        mstar_dot / rev_fac
                    }
                } else if self.mdot_redo_cnt % 2 == 1 {
                    mstar_dot + boost * self.abs_mstar_delta
                } else if mstar_dot < 0.0 {
                    mstar_dot / rev_fac
                } else {
                    mstar_dot * rev_fac
                };
                if mstar_dot_prev != self.explicit_mdot {
                    // `evolve.o` `do_evolve_step_part2+0xb7bc`:
                    // `minsd %xmm1[explicit_mdot], %xmm0[mstar_dot_nxt]`.
                    nxt = spyres_math::f_min_mesa(nxt, self.explicit_mdot);
                }
                if -nxt > self.max_wind_mdot {
                    nxt = -self.max_wind_mdot;
                }
                nxt
            };
        Ok(SelectMdotAction::RedoWithMdot(next))
    }
}
