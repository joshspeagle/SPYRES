// SPDX-License-Identifier: GPL-3.0-or-later
//! `run_star_extras` hook trait ([`StarExtras`]), control directives
//! ([`ExtrasDirective`], [`RspBuildOutcome`]), and [`DefaultStarExtras`].

use std::path::Path;

use crate::controls::StarError;
use crate::inlist::parser::InlistBundle;
use crate::rsp::eos_kap::RspChemCache;
use crate::state::model::StarModel;

/// Control flow directive returned by [`StarExtras`] step hooks (`keep_going`,
/// `redo`, `retry`, `terminate` in `star/public/star_def.inc`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtrasDirective {
    /// Continue normal evolution (`keep_going`).
    KeepGoing,
    /// Re-run the current step at identical timestep (`redo`).
    Redo,
    /// Force a step retry with reduced timestep (`retry`).
    Retry,
    /// Terminate the evolutionary stage with the given reason string (`terminate`).
    /// An empty string represents `s% termination_code == 0` (unset).
    Terminate(String),
    /// Terminate the evolutionary stage with an explicit `t_xtraN` slot whose
    /// runtime `termination_code_str(t_xtraN)` was overwritten with a blank
    /// string (`s% termination_code /= 0`, `star/job/run_star_support.f90:828-843`).
    TerminateBlank,
    /// Abort the stage immediately with a fatal error message (`#147`).
    Error(String),
}

/// Outcome returned by [`StarExtras::other_rsp_build_model`] (`RSP` envelope
/// construction or clean pre-evolution termination as in `rsp_check_2nd_crossing`).
#[derive(Debug, Clone)]
pub enum RspBuildOutcome {
    /// The hook returned `ierr = 0` with the star built in place (for
    /// example by [`crate::rsp::build::do1_rsp_build`]);
    /// `build_rsp_model` goes on to finish it (`star/private/rsp.f90:110-136`).
    Built,
    /// Terminated cleanly during model construction with termination code (`ierr = -1`).
    Terminate(String),
}

/// Rust trait equivalent of upstream MESA's `run_star_extras.f90` hooks and
/// `other_*` physics callbacks.
pub trait StarExtras {
    /// Invoked after `inlist` controls are loaded before `&star_job` relaxations.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom control setup fails.
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        Ok(())
    }

    /// Invoked once at the start of an evolutionary stage after model loading.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom startup initialization fails.
    fn extras_startup(
        &mut self,
        _m: &mut StarModel,
        _r: bool,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Invoked inside `set_net` to populate reaction rate multipliers
    /// (`s% set_rate_factors` in `star/job/run_star_support.f90:1544`,
    /// `star/private/net.f90:670-674, 729-733`). Default runs stock
    /// [`crate::micro::net::set_rate_factors`].
    ///
    /// # Errors
    /// Returns [`StarError`] if setting reaction rate factors fails.
    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_net::NetGeneralInfo,
    ) -> Result<(), StarError> {
        crate::micro::net::set_rate_factors(model, net_info)
    }
    /// Invoked at the start of each evolutionary step before remeshing.
    fn extras_start_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// End of `new_generation`: where MESA copies `extra_work`,
    /// `extra_iwork`, `ixtra`, `xtra` and `lxtra` into their `*_old`
    /// copies and calls `other_new_generation`
    /// (`star/private/evolve_support.f90:107-119`). An implementation that
    /// keeps per-step state of its own saves it here. Default: no-op.
    ///
    /// # Errors
    /// Returns [`StarError`] when the hook fails (`ierr` of
    /// `other_new_generation`).
    fn other_new_generation(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// End of `set_current_to_old`: where MESA restores `extra_work`,
    /// `extra_iwork`, `ixtra`, `xtra` and `lxtra` from their `*_old` copies
    /// and calls `other_set_current_to_old`
    /// (`star/private/evolve_support.f90:224-236`), on every retry and redo.
    /// An implementation restores here the state it saved in
    /// [`Self::other_new_generation`]. Default: no-op.
    fn other_set_current_to_old(&mut self, _m: &mut StarModel) {}
    /// Invoked immediately after a step converges to check custom limits.
    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// Optional custom timestep limiter (`use_other_timestep_limit` in `timestep.f90:134-138`),
    /// returning `(ExtrasDirective, dt_limit_ratio)`.
    fn other_timestep_limit(
        &mut self,
        _m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        (ExtrasDirective::KeepGoing, 0.0)
    }
    /// Invoked at the end of a step after history extraction.
    fn extras_finish_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// `s% finish_relax_step` (`star/private/relax.f90:4123-4126`), called
    /// after each accepted relax step; any result other than `KeepGoing`
    /// ends the relax. The default stands for the unassociated pointer
    /// (`star/private/init.f90:586`).
    fn finish_relax_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }
    /// `s% finished_relax` (`star/private/relax.f90:4149`), called once when
    /// a relax ends, before the saved controls are restored. The default
    /// stands for the unassociated pointer (`star/private/init.f90:587`).
    fn finished_relax(&mut self, _m: &mut StarModel) {}
    /// Invoked once after the evolutionary loop terminates.
    ///
    /// # Errors
    /// Returns [`StarError`] if post-run export or verification fails.
    fn extras_after_evolve(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Custom wind mass-loss rate $\dot{M}$ ($M_\odot\,\mathrm{yr^{-1}}$).
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating custom wind fails.
    fn other_wind(
        &self,
        _m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        Ok(None)
    }
    /// Custom adjusted $\dot{M}$ ($\mathrm{g\,s^{-1}}$) or `None` to keep `current_mdot`.
    /// Hooks may also mutate `m` (such as `m.controls.mix_wind.accreted_material_j`,
    /// mirroring `star/other/other_adjust_mdot.f90` and `star/private/winds.f90:44-50`).
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating custom $\dot{M}$ fails.
    fn other_adjust_mdot(
        &mut self,
        _m: &mut StarModel,
        _current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        Ok(None)
    }
    /// Custom specific angular momentum torque $\dot{j}_{\mathrm{extra}}(k)$ ($\mathrm{cm^2\,s^{-2}}$).
    fn other_torque(&self, _m: &StarModel) -> Option<Vec<f64>> {
        None
    }
    /// Populates `model.aux.extra_jdot` and/or `model.aux.extra_omegadot`
    /// inside `do_solve_omega_mix` when `use_other_torque` is enabled
    /// (`other_torque` in `star/private/solve_omega_mix.f90:81-88`).
    ///
    /// By default delegates to [`Self::other_torque`] and copies any returned
    /// profile into `model.aux.extra_jdot`.
    ///
    /// # Errors
    /// Returns [`StarError`] if evaluating or validating the torque fails.
    fn apply_other_torque(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        if let Some(jdot) = self.other_torque(m) {
            if jdot.len() != m.nz {
                return Err(StarError::InvalidInput(format!(
                    "other_torque returned {} values for nz = {}",
                    jdot.len(),
                    m.nz
                )));
            }
            m.aux.extra_jdot.resize(m.nz, 0.0);
            m.aux.extra_jdot[..m.nz].copy_from_slice(&jdot);
        }
        Ok(())
    }
    /// Populates implicit torque sources (`extra_jdot`, `extra_omegadot`) and
    /// their $\Omega$-partials (`d_extra_{jdot,omegadot}_domega_{m1,00,p1}`)
    /// inside each Newton iteration of `do_solve_omega_mix` when
    /// `use_other_torque_implicit` is enabled
    /// (`other_torque_implicit` in `star/private/solve_omega_mix.f90:201-208`).
    ///
    /// # Errors
    /// Returns [`StarError`] to trigger an outer-step retry (`solve_omega_mix.f90:204-206`).
    fn other_torque_implicit(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Cell to remove the surface down to, `other_remove_surface`, called in
    /// `before_step_loop` when `use_other_remove_surface` is set
    /// (`star/job/run_star_support.f90:584-590`). The default is
    /// `default_other_remove_surface`, which returns `k = 0`
    /// (`star/other/other_remove_surface.f90:30-42`).
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_remove_surface(
        &mut self,
        m: &mut StarModel,
    ) -> Result<usize, StarError> {
        crate::state::star_other_b::default_other_remove_surface(m)
    }
    /// `s% other_pressure(id, ierr)`, called under `use_other_pressure`
    /// before the structure solve (`star/private/evolve.f90:657-660`). It
    /// sets `model.aux.extra_pressure`, in $\mathrm{erg\,cm^{-3}}$ with
    /// partials. The default is upstream's `default_other_pressure`
    /// (`star/private/init.f90:612`), which zeroes it
    /// (`star/other/other_pressure.f90:30-45`).
    ///
    /// # Errors
    /// Returns [`StarError`] for a nonzero `ierr`, which fails the step
    /// (`evolve.f90:659`).
    fn other_pressure(&mut self, m: &mut StarModel) -> Result<(), StarError> {
        let mut extra = std::mem::take(&mut m.aux.extra_pressure);
        let out =
            crate::state::star_other_b::default_other_pressure(m, &mut extra);
        m.aux.extra_pressure = extra;
        out
    }
    /// Custom extra specific energy generation $\epsilon_{\mathrm{extra}}(k)$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    fn other_energy(&self, _m: &StarModel) -> Option<Vec<f64>> {
        None
    }
    /// Optional custom initial model builder (`use_other_build_initial_model`,
    /// `star/private/create_initial_model.f90:89-92`), called on the star
    /// `model_builder` set up: no zones yet, the network from `set_net`,
    /// `mstar = initial_mass*Msun` and the hydro flags off
    /// (`star/private/init.f90:933-960`). The hook builds the model on that
    /// star, as upstream's hook does on `s`. Returns `Ok(true)` when it
    /// built the star and `Ok(false)` when no hook is installed.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom model construction fails.
    fn other_build_initial_model(
        &mut self,
        _model: &mut StarModel,
        _bundle: &InlistBundle,
    ) -> Result<bool, StarError> {
        Ok(false)
    }
    /// Optional custom `RSP` model builder (`use_other_rsp_build_model`,
    /// `star/private/rsp.f90:110-115`), called on the star `build_rsp_model`
    /// has set up.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom `RSP` envelope construction fails.
    fn other_rsp_build_model(
        &mut self,
        _model: &mut StarModel,
        _bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        Ok(None)
    }
    /// Optional custom `RSP` linear analysis (`use_other_rsp_linear_analysis`).
    ///
    /// Returns `Ok(true)` when the hook populated `lina_*`, `period`, and
    /// initial velocities, or `Ok(false)` when unimplemented.
    ///
    /// # Errors
    /// Returns [`StarError`] if custom linear pulsation analysis fails.
    fn other_rsp_linear_analysis(
        &mut self,
        _model: &mut StarModel,
        _chem: &RspChemCache,
        _log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        Ok(false)
    }
    /// Extra per-step history columns appended to `history.data` rows
    /// (`data_for_extra_history_columns`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra history column generation fails.
    fn extra_history_columns(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }
    /// Extra per-zone profile columns appended to `profileN.data` rows
    /// (`how_many_extra_profile_columns` + `data_for_extra_profile_columns`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra profile column generation fails.
    fn extra_profile_columns(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        Ok(Vec::new())
    }
    /// Extra header items emitted when starting a `history.data` log
    /// (`how_many_extra_history_header_items` +
    /// `data_for_extra_history_header_items`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra history header generation fails.
    fn extra_history_header_items(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }
    /// Extra header items emitted on each `profileN.data` snapshot
    /// (`how_many_extra_profile_header_items` +
    /// `data_for_extra_profile_header_items`).
    ///
    /// # Errors
    /// Returns [`StarError`] if extra profile header generation fails.
    fn extra_profile_header_items(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }
    /// `other_photo_write` (`star/private/photo_out.f90:166-168`): the bodies
    /// of the unformatted records the hook writes between photo parts 7
    /// and 8, in order. The default hook writes none
    /// (`star/other/other_photo_write.f90`).
    ///
    /// # Errors
    /// Returns [`StarError`] if the hook fails.
    fn other_photo_write(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        Ok(Vec::new())
    }
    /// `other_photo_read` (`star/private/photo_in.f90:284-288`): consumes the
    /// hook records written by `other_photo_write` during a photo restart.
    ///
    /// Upstream's default `other_photo_read` reads nothing, causing MESA to
    /// fail at the closing part number when `records` is non-empty. Likewise
    /// the default returns [`StarError::InvalidInput`] if `!records.is_empty()`.
    ///
    /// # Errors
    /// Returns [`StarError`] if `!records.is_empty()` or reading fails.
    fn other_photo_read(
        &mut self,
        _m: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if !records.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "photo holds other_photo_write records and SPYRES has no \
                 other_photo_read handler (star/private/photo_in.f90:284-288)",
            )));
        }
        Ok(())
    }
    /// Returns whether this [`StarExtras`] implementation consumes restored
    /// `extra_iwork`, `extra_work`, `ixtra`, `xtra`, and `lxtra` photo words.
    /// Defaults to `false` so
    /// [`crate::io::photo_mesa_in::read_star_photo_with_extras`] fails
    /// loudly instead of silently dropping photo extras state.
    fn supports_photo_xtra(&self) -> bool {
        false
    }
    /// `s% extra_iwork(1:len_extra_iwork)` and `s% extra_work(1:len_extra_work)`
    /// as the run's extras last stored them (`star_alloc_extras`,
    /// `star/private/alloc.f90:100-120`); `output_star_photo` writes them
    /// (`star/private/photo_out.f90:127-134`). The default stores none.
    ///
    /// # Errors
    /// Returns [`StarError`] if the hook fails.
    fn extra_info(
        &self,
        _m: &StarModel,
    ) -> Result<(Vec<i32>, Vec<f64>), StarError> {
        Ok((Vec::new(), Vec::new()))
    }
    /// Receives the staged temporary case directory path before stage execution
    /// so caller-supplied extras write auxiliary outputs inside the staged copy.
    fn set_staged_case_dir(&mut self, _case_dir: &Path) {}

    /// Receives whether the run writes radial profiles before stage
    /// execution. A run started with profiles off (the history harness)
    /// skips the profiles extras request with `star_write_profile_info`,
    /// as it skips its own; profiles do not change the star.
    fn set_profile_output(&mut self, _enabled: bool) {}

    /// Receives the directory the stage writes its logs to (upstream's
    /// `log_directory`, relative to the case's working directory), so that
    /// files extras write under `log_directory` land beside the history.
    fn set_logs_dir(&mut self, _logs_dir: Option<&Path>) {}

    /// Receives the optional stage output directory (`output_root`, or parent
    /// of `explicit_history_file`) before stage execution so caller-supplied
    /// extras write auxiliary artifacts outside shared test-suite inputs.
    fn set_output_dir(&mut self, _output_dir: Option<&Path>) {}

    /// Optional custom convective overshooting scheme handle installed onto
    /// `model.aux.other_overshooting_scheme` (`other_overshooting_scheme` in
    /// `star/other/other_overshooting_scheme.f90`).
    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherOvershootingSchemeHandle> {
        None
    }

    /// Optional custom `adjust_mlt_gradT_fraction` handle installed onto
    /// `model.aux.other_adjust_mlt_gradt_fraction`
    /// (`other_adjust_mlt_gradT_fraction` in
    /// `star/other/other_adjust_mlt_gradt_fraction.f90`).
    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherAdjustMltGradtFractionHandle>
    {
        None
    }

    /// Optional custom effective gravitational constant profile
    /// $G_{\mathrm{eff}}(k)$ installed onto `model.aux.other_cgrav`
    /// (`other_cgrav`, called from `set_cgrav` in
    /// `star/private/hydro_vars.f90:763-776`).
    fn other_cgrav_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional custom `other_j_for_adjust_J_lost` handle installed onto
    /// `model.aux.other_j_for_adjust_j_lost`
    /// (`star/private/adjust_mass.f90:1497-1506`).
    fn other_j_for_adjust_j_lost_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherJForAdjustJLostHandle> {
        None
    }

    /// Optional custom mixing-length parameter profile
    /// $\alpha_{\mathrm{MLT}}(k)$ installed onto `model.aux.other_alpha_mlt`
    /// (`other_alpha_mlt`, `star/private/hydro_vars.f90:572-579`).
    fn other_alpha_mlt_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_gradr_factor` hook installed onto
    /// `model.aux.other_gradr_factor` (`star/private/hydro_vars.f90:582-585`,
    /// under `use_other_gradr_factor`).
    fn other_gradr_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_energy_implicit` hook installed onto
    /// `model.aux.other_energy_implicit` (`star/private/hydro_eqns.f90:141-149`,
    /// under `use_other_energy_implicit`).
    fn other_energy_implicit_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_momentum_implicit` hook installed onto
    /// `model.aux.other_momentum_implicit`
    /// (`star/private/hydro_eqns.f90:151-159`, under
    /// `use_other_momentum_implicit`).
    fn other_momentum_implicit_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional per-cell opacity factor hook installed onto
    /// `model.aux.other_opacity_factor` (`other_opacity_factor`, called from
    /// `star/private/micro.f90:152-156` under `use_other_opacity_factor`).
    fn other_opacity_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional custom screening handle installed onto
    /// `model.aux.other_screening` (`other_screening`, used when
    /// `use_other_screening` is set, `star/private/net.f90:79-82`).
    fn other_screening_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherScreeningHandle> {
        None
    }

    /// Optional custom raw-rate handle installed onto
    /// `model.aux.other_rate_get` (`other_rate_get`, installed for the rate
    /// tables when `use_other_rate_get` is set, `star/private/net.f90:754-757`).
    fn other_rate_get_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherRateGetHandle> {
        None
    }

    /// Optional custom opacity handle installed onto `model.aux.other_kap_get`
    /// (`other_kap_get`, used when `use_other_kap` is set,
    /// `star/private/kap_support.f90:481-487`).
    fn other_kap_get_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherKapGetHandle> {
        None
    }

    /// Optional `other_mlt_results` hook installed onto
    /// `model.aux.other_mlt_results` (`star/private/turb_support.f90:176-181`).
    fn other_mlt_results_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherMltResultsHandle> {
        None
    }

    /// Optional `other_accreting_state` hook installed onto
    /// `model.aux.other_accreting_state` (`star/private/eps_mdot.f90:571-574`).
    fn other_accreting_state_handle(
        &self,
    ) -> Option<crate::mesh::eps_mdot::OtherAccretingStateHandle> {
        None
    }

    /// Optional `other_close_gaps` hook installed onto
    /// `model.aux.other_close_gaps` (`star/private/mix_info.f90:1082-1105`).
    fn other_close_gaps_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherCloseGapsHandle> {
        None
    }

    /// Optional `other_D_mix` hook installed onto `model.aux.other_d_mix`
    /// (`star/private/mix_info.f90:276-279`).
    fn other_d_mix_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_after_set_mixing_info` hook installed onto
    /// `model.aux.other_after_set_mixing_info`
    /// (`star/private/mix_info.f90:233-234`).
    fn other_after_set_mixing_info_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_brunt` hook installed onto `model.aux.other_brunt`
    /// (`star/private/brunt.f90:59-60`).
    fn other_brunt_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_brunt_smoothing` hook installed onto
    /// `model.aux.other_brunt_smoothing` (`star/private/brunt.f90:85-86`).
    fn other_brunt_smoothing_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional custom neutrino-loss handle installed onto `model.aux.other_neu`
    /// (`other_neu`, used when `use_other_neu` is set,
    /// `star/private/neu.f90:78-83`).
    fn other_neu_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherNeuHandle> {
        None
    }

    /// Optional `set_op_mono_factors` routine installed onto
    /// `model.aux.set_op_mono_factors` (`s% set_op_mono_factors`, called from
    /// `set_net`, `star/private/net.f90:676-683`).
    fn set_op_mono_factors_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::SetOpMonoFactorsHandle> {
        None
    }

    /// Optional custom outer-boundary temperature and pressure hook installed
    /// onto `model.aux.other_surface_pt` (`other_surface_PT`,
    /// `star/private/hydro_vars.f90:435-440`).
    fn other_surface_pt_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherSurfacePtHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_before_struct_burn_mix`
    /// (`other_before_struct_burn_mix`,
    /// `star/private/struct_burn_mix.f90:64-67`).
    fn other_before_struct_burn_mix_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherBeforeStructBurnMixHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_after_struct_burn_mix`
    /// (`other_after_struct_burn_mix`,
    /// `star/private/struct_burn_mix.f90:204-205`).
    fn other_after_struct_burn_mix_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherAfterStructBurnMixHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_split_burn`
    /// (`other_split_burn`, `star/private/struct_burn_mix.f90:1027-1052`).
    fn other_split_burn_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherSplitBurnHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_momentum`
    /// (`other_momentum`, `star/private/hydro_vars.f90:249-256`).
    fn other_momentum_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_after_solver_setmatrix`
    /// (`other_after_solver_setmatrix`, `star/private/star_solver.f90:718`).
    fn other_after_solver_setmatrix_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherAfterSolverSetmatrixHandle> {
        None
    }

    /// Optional hook installed onto `model.aux.other_solver_monitor`
    /// (`other_solver_monitor`, `star/private/star_solver.f90:597-607`).
    fn other_solver_monitor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherSolverMonitorHandle> {
        None
    }

    /// Optional custom mesh spacing functions handle installed onto
    /// `model.aux.other_mesh_functions` (`other_mesh_functions` in
    /// `star/other/other_mesh_functions.f90`).
    fn other_mesh_functions_handle(
        &self,
    ) -> Option<crate::mesh::functions::OtherMeshFunctionsHandle> {
        None
    }

    /// Optional custom local mesh multiplier handle installed onto
    /// `model.aux.other_mesh_delta_coeff_factor`
    /// (`other_mesh_delta_coeff_factor` in
    /// `star/other/other_mesh_delta_coeff_factor.f90`).
    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<crate::mesh::support::OtherMeshDeltaCoeffFactorHandle> {
        None
    }

    /// Optional `other_eval_i_rot` callback handle installed onto
    /// `model.aux.other_eval_i_rot` during job initialization
    /// (`star/other/other_eval_i_rot.f90`, `use_other_eval_i_rot`).
    fn other_eval_i_rot_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEvalIRotHandle> {
        None
    }

    /// Optional `other_eval_fp_ft` callback handle installed onto
    /// `model.aux.other_eval_fp_ft` during job initialization
    /// (`star/other/other_eval_fp_ft.f90`, `use_other_eval_fp_ft`).
    fn other_eval_fp_ft_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEvalFpFtHandle> {
        None
    }

    /// Optional `other_am_mixing` callback handle installed onto
    /// `model.aux.other_am_mixing` during job initialization
    /// (`star/other/other_am_mixing.f90`, `use_other_am_mixing`).
    fn other_am_mixing_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        None
    }

    /// Optional `other_eps_grav` callback handle
    /// (`star/private/eps_grav.f90:60-64`).
    fn other_eps_grav_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEpsGravHandle> {
        None
    }

    /// Optional `other_astero_freq_corr` callback handle
    /// (`astero/private/astero_support.f90:1276-1279`).
    fn other_astero_freq_corr_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherAsteroFreqCorrHandle> {
        None
    }

    /// Optional `other_diffusion_factor` callback handle
    /// (`star/private/element_diffusion.f90:95-101`).
    fn other_diffusion_factor_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionFactorHandle> {
        None
    }

    /// Optional `other_diffusion` callback handle
    /// (`star/private/element_diffusion.f90:103-108`).
    fn other_diffusion_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionHandle> {
        None
    }

    /// Optional `other_diffusion_coefficients` callback handle
    /// (`star/private/diffusion_support.f90:427-430`).
    fn other_diffusion_coefficients_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherDiffusionCoefficientsHandle> {
        None
    }

    /// Optional `other_kap_get_op_mono` callback handle
    /// (`star/private/kap_support.f90:392-397`).
    fn other_kap_get_op_mono_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherKapGetOpMonoHandle> {
        None
    }

    /// Optional `other_net_get` callback handle
    /// (`star/private/net.f90:231-244`).
    fn other_net_get_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherNetGetHandle> {
        None
    }

    /// Optional `other_net_derivs` callback handle
    /// (`star/private/net.f90:85-91`).
    fn other_net_derivs_handle(
        &self,
    ) -> Option<crate::micro::other_hooks::OtherNetDerivsHandle> {
        None
    }

    /// Optional `other_eos` hook bundle (`eos/private/eosdt_eval.f90:256,299,345`).
    fn other_eos_hooks_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEosHooksHandle> {
        None
    }

    /// Optional `other_*_opacity` hook bundle
    /// (`kap/private/kap_eval.f90:145,175,726`).
    fn other_kap_hooks_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherKapHooksHandle> {
        None
    }

    /// Optional `other_export_pulse_data` callback handle
    /// (`star/private/pulse.f90:67-71`).
    fn other_export_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherExportPulseDataHandle> {
        None
    }

    /// Optional `other_get_pulse_data` callback handle
    /// (`star/private/pulse.f90:113-117`).
    fn other_get_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherGetPulseDataHandle> {
        None
    }

    /// Optional `other_edit_pulse_data` callback handle
    /// (`star/private/pulse.f90:141-143`).
    fn other_edit_pulse_data_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::OtherEditPulseDataHandle> {
        None
    }
}

/// Installs any `other_overshooting_scheme`, `other_adjust_mlt_gradT_fraction`,
/// `other_cgrav`, `other_alpha_mlt`, `other_gradr_factor`,
/// `other_energy_implicit`, `other_momentum_implicit`, `other_screening`,
/// `other_rate_get`,
/// `other_kap_get`, `other_eval_i_rot`, `other_eval_fp_ft`, `other_am_mixing`,
/// `other_surface_PT`, `other_mesh_functions`, and
/// `other_mesh_delta_coeff_factor` handles exposed by `extras` onto
/// `model.aux` without clearing handles already installed directly by
/// `extras_controls`.
pub fn install_star_aux_hooks<E: StarExtras + ?Sized>(
    extras: &E,
    model: &mut StarModel,
) {
    if let Some(handle) = extras.other_overshooting_scheme_handle() {
        model.aux.other_overshooting_scheme = Some(handle);
    }
    if let Some(handle) = extras.other_adjust_mlt_gradt_fraction_handle() {
        model.aux.other_adjust_mlt_gradt_fraction = Some(handle);
    }
    if let Some(handle) = extras.other_cgrav_handle() {
        model.aux.other_cgrav = Some(handle);
    }
    if let Some(handle) = extras.other_j_for_adjust_j_lost_handle() {
        model.aux.other_j_for_adjust_j_lost = Some(handle);
    }
    if let Some(handle) = extras.other_alpha_mlt_handle() {
        model.aux.other_alpha_mlt = Some(handle);
    }
    if let Some(handle) = extras.other_gradr_factor_handle() {
        model.aux.other_gradr_factor = Some(handle);
    }
    if let Some(handle) = extras.other_energy_implicit_handle() {
        model.aux.other_energy_implicit = Some(handle);
    }
    if let Some(handle) = extras.other_momentum_implicit_handle() {
        model.aux.other_momentum_implicit = Some(handle);
    }
    if let Some(handle) = extras.other_opacity_factor_handle() {
        model.aux.other_opacity_factor = Some(handle);
    }
    if let Some(handle) = extras.other_screening_handle() {
        model.aux.other_screening = Some(handle);
    }
    if let Some(handle) = extras.other_rate_get_handle() {
        model.aux.other_rate_get = Some(handle);
    }
    if let Some(handle) = extras.other_kap_get_handle() {
        model.aux.other_kap_get = Some(handle);
    }
    if let Some(handle) = extras.other_mlt_results_handle() {
        model.aux.other_mlt_results = Some(handle);
    }
    if let Some(handle) = extras.other_eval_i_rot_handle() {
        model.aux.other_eval_i_rot = Some(handle);
    }
    if let Some(handle) = extras.other_eval_fp_ft_handle() {
        model.aux.other_eval_fp_ft = Some(handle);
    }
    if let Some(handle) = extras.other_accreting_state_handle() {
        model.aux.other_accreting_state = Some(handle);
    }
    if let Some(handle) = extras.other_close_gaps_handle() {
        model.aux.other_close_gaps = Some(handle);
    }
    if let Some(handle) = extras.other_d_mix_handle() {
        model.aux.other_d_mix = Some(handle);
    }
    if let Some(handle) = extras.other_am_mixing_handle() {
        model.aux.other_am_mixing = Some(handle);
    }
    if let Some(handle) = extras.other_after_set_mixing_info_handle() {
        model.aux.other_after_set_mixing_info = Some(handle);
    }
    if let Some(handle) = extras.other_brunt_handle() {
        model.aux.other_brunt = Some(handle);
    }
    if let Some(handle) = extras.other_brunt_smoothing_handle() {
        model.aux.other_brunt_smoothing = Some(handle);
    }
    if let Some(handle) = extras.other_neu_handle() {
        model.aux.other_neu = Some(handle);
    }
    if let Some(handle) = extras.set_op_mono_factors_handle() {
        model.aux.set_op_mono_factors = Some(handle);
    }
    if let Some(handle) = extras.other_surface_pt_handle() {
        model.aux.other_surface_pt = Some(handle);
    }
    if let Some(handle) = extras.other_mesh_functions_handle() {
        model.aux.other_mesh_functions = Some(handle);
    }
    if let Some(handle) = extras.other_mesh_delta_coeff_factor_handle() {
        model.aux.other_mesh_delta_coeff_factor = Some(handle);
    }
    if let Some(handle) = extras.other_before_struct_burn_mix_handle() {
        model.aux.other_before_struct_burn_mix = Some(handle);
    }
    if let Some(handle) = extras.other_after_struct_burn_mix_handle() {
        model.aux.other_after_struct_burn_mix = Some(handle);
    }
    if let Some(handle) = extras.other_split_burn_handle() {
        model.aux.other_split_burn = Some(handle);
    }
    if let Some(handle) = extras.other_momentum_handle() {
        model.aux.other_momentum = Some(handle);
    }
    if let Some(handle) = extras.other_after_solver_setmatrix_handle() {
        model.aux.other_after_solver_setmatrix = Some(handle);
    }
    if let Some(handle) = extras.other_solver_monitor_handle() {
        model.aux.other_solver_monitor = Some(handle);
    }
    if let Some(handle) = extras.other_eps_grav_handle() {
        model.aux.other_eps_grav = Some(handle);
    }
    if let Some(handle) = extras.other_astero_freq_corr_handle() {
        model.aux.other_astero_freq_corr = Some(handle);
    }
    if let Some(handle) = extras.other_diffusion_factor_handle() {
        model.aux.other_diffusion_factor = Some(handle);
    }
    if let Some(handle) = extras.other_diffusion_handle() {
        model.aux.other_diffusion = Some(handle);
    }
    if let Some(handle) = extras.other_diffusion_coefficients_handle() {
        model.aux.other_diffusion_coefficients = Some(handle);
    }
    if let Some(handle) = extras.other_kap_get_op_mono_handle() {
        model.aux.other_kap_get_op_mono = Some(handle);
    }
    if let Some(handle) = extras.other_net_get_handle() {
        model.aux.other_net_get = Some(handle);
    }
    if let Some(handle) = extras.other_net_derivs_handle() {
        model.aux.other_net_derivs = Some(handle);
    }
    if let Some(handle) = extras.other_eos_hooks_handle() {
        model.aux.other_eos = Some(handle);
    }
    if let Some(handle) = extras.other_kap_hooks_handle() {
        model.aux.other_kap_hooks = Some(handle);
    }
    if let Some(handle) = extras.other_export_pulse_data_handle() {
        model.aux.other_export_pulse_data = Some(handle);
    }
    if let Some(handle) = extras.other_get_pulse_data_handle() {
        model.aux.other_get_pulse_data = Some(handle);
    }
    if let Some(handle) = extras.other_edit_pulse_data_handle() {
        model.aux.other_edit_pulse_data = Some(handle);
    }
}

/// Default no-op [`StarExtras`] implementation (`standard_run_star_extras.inc`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultStarExtras;
impl StarExtras for DefaultStarExtras {}

// ---------------------------------------------------------------------------
// `star/job/other_extras.f90`: the `null_*` hooks `before_evolve`
// (`star/job/run_star_support.f90:419-427`) installs on every star before
// `extras_controls`, so they run for any hook a case's `run_star_extras`
// leaves unset. [`DefaultStarExtras`] is `standard_run_star_extras.inc`
// instead (every hook set), so a case that leaves a hook unset calls the
// matching function below from its [`StarExtras`] method. `warn` is
// `s% job% warn_run_star_extras` (`star/defaults/star_job.defaults:3004`,
// default `.true.`).

/// `warn_run_star_extras` (`star/job/other_extras.f90:181-204`): with `warn`
/// set, writes the warning to standard output and stops the run (`stop`,
/// `:201`), returned here as [`StarError::Terminated`]; otherwise does
/// nothing.
///
/// List-directed `write(*,*)` of one character item starts the record with
/// one blank (gfortran), and `write(*,'(A)')` with no items writes an empty
/// record.
///
/// # Errors
/// Returns [`StarError::Terminated`] when `warn` is set (`stop`, `:201`).
pub fn warn_run_star_extras(
    warn: bool,
    routine: &str,
    model_number: usize,
) -> Result<(), StarError> {
    if warn {
        let r = routine.trim_end();
        let mut out = String::new();
        // `star/job/other_extras.f90:186-200`.
        out.push_str(" WARNING: you are calling a null version of ");
        out.push_str(r);
        out.push('\n');
        out.push('\n');
        out.push_str(" If you have customized your run_star_extras.f file, your routine is not being called.\n");
        out.push_str(" Check that your extras_controls has a line like\n");
        out.push_str("     s% ");
        out.push_str(r);
        out.push_str(" => ");
        out.push_str(r);
        out.push('\n');
        out.push_str(" See $MESA_DIR/star/job/standard_run_star_extras.inc for the standard example.\n");
        out.push('\n');
        out.push_str(" This error can also occur if you switched MESA versions without recompiling.\n");
        out.push_str(" Do a ./clean and ./mk in your work directory to get recompiled.\n");
        out.push('\n');
        out.push_str(" To disable this warning set\n");
        out.push_str("     warn_run_star_extras = .false.\n");
        out.push_str(" in your star_job inlist.\n");
        out.push('\n');
        out.push_str(" MESA exited due to run_star_extras warning.\n");
        print!("{out}");
        return Err(StarError::Terminated {
            model_number,
            reason: String::from("MESA exited due to run_star_extras warning."),
        });
    }
    Ok(())
}

/// `null_extras_startup` (`star/job/other_extras.f90:38-50`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_extras_startup(
    model: &StarModel,
    _restart: bool,
    warn: bool,
) -> Result<(), StarError> {
    warn_run_star_extras(warn, "extras_startup", model.model_number)
}

/// `null_extras_check_model` (`star/job/other_extras.f90:54-66`): returns
/// `keep_going` (`:62`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_extras_check_model(
    model: &StarModel,
    warn: bool,
) -> Result<ExtrasDirective, StarError> {
    let d = ExtrasDirective::KeepGoing;
    warn_run_star_extras(warn, "extras_check_model", model.model_number)?;
    Ok(d)
}

/// `null_extras_start_step` (`star/job/other_extras.f90:71-83`): returns
/// `keep_going` (`:79`); its `warn_run_star_extras` call is commented out
/// upstream (`:81`).
#[must_use]
pub const fn null_extras_start_step(_model: &StarModel) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

/// `null_extras_finish_step` (`star/job/other_extras.f90:88-100`): returns
/// `keep_going` (`:96`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_extras_finish_step(
    model: &StarModel,
    warn: bool,
) -> Result<ExtrasDirective, StarError> {
    let d = ExtrasDirective::KeepGoing;
    warn_run_star_extras(warn, "extras_finish_step", model.model_number)?;
    Ok(d)
}

/// `null_extras_after_evolve` (`star/job/other_extras.f90:103-114`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_extras_after_evolve(
    model: &StarModel,
    warn: bool,
) -> Result<(), StarError> {
    warn_run_star_extras(warn, "extras_after_evolve", model.model_number)
}

/// `null_how_many_extra_history_columns`
/// (`star/job/other_extras.f90:117-129`): returns `0` (`:125`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_how_many_extra_history_columns(
    model: &StarModel,
    warn: bool,
) -> Result<usize, StarError> {
    warn_run_star_extras(
        warn,
        "how_many_extra_history_columns",
        model.model_number,
    )?;
    Ok(0)
}

/// `null_data_for_extra_history_columns`
/// (`star/job/other_extras.f90:132-146`): leaves `names` and `vals`
/// unchanged.
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_data_for_extra_history_columns(
    model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
    warn: bool,
) -> Result<(), StarError> {
    warn_run_star_extras(
        warn,
        "data_for_extra_history_columns",
        model.model_number,
    )
}

/// `null_how_many_extra_profile_columns`
/// (`star/job/other_extras.f90:149-161`): returns `0` (`:157`).
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_how_many_extra_profile_columns(
    model: &StarModel,
    warn: bool,
) -> Result<usize, StarError> {
    warn_run_star_extras(
        warn,
        "how_many_extra_profile_columns",
        model.model_number,
    )?;
    Ok(0)
}

/// `null_data_for_extra_profile_columns`
/// (`star/job/other_extras.f90:164-178`): leaves `names` and `vals`
/// (`vals(nz, n)`, column-major) unchanged.
///
/// # Errors
/// Returns the [`warn_run_star_extras`] stop when `warn` is set.
pub fn null_data_for_extra_profile_columns(
    model: &StarModel,
    _names: &mut [String],
    _vals: &mut [f64],
    warn: bool,
) -> Result<(), StarError> {
    warn_run_star_extras(
        warn,
        "data_for_extra_profile_columns",
        model.model_number,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    #[test]
    fn default_extra_profile_columns_returns_empty() {
        let m = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        let cols = DefaultStarExtras
            .extra_profile_columns(&m)
            .expect("default extra profile columns");
        assert_eq!(cols, Vec::<(String, Vec<f64>)>::new());
    }
}
