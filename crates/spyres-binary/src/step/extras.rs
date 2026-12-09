// SPDX-License-Identifier: GPL-3.0-or-later
//! User-extensible hooks for coupled [`crate::system::system::BinarySystem`] evolution
//! (`run_binary_extras.f90` and coupled `other_wind` callbacks).

use spyres_star::{StarError, StarModel};

use crate::system::system::BinarySystem;

/// Control flow action returned by [`BinaryExtras::startup`],
/// [`BinaryExtras::check_model`], and [`BinaryExtras::finish_step`]
/// (`keep_going`, `redo`, `retry`, `terminate` in `run_binary_support.f90`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryExtrasAction {
    /// Continue coupled binary evolution (`keep_going`).
    KeepGoing,
    /// Re-run the current trial step at the same timestep (`redo`).
    Redo,
    /// Reject the trial step and retry with a reduced timestep (`retry`).
    Retry,
    /// Terminate coupled binary evolution with the supplied reason code (`terminate`).
    Terminate(String),
    /// Abort coupled binary evolution with a fatal error message.
    Error(String),
}

/// Trait equivalent of upstream MESA's `run_binary_extras.f90` step hooks and
/// binary-coupled `other_wind` prescription (`star/private/winds.f90`).
pub trait BinaryExtras {
    /// Invoked once before the coupled evolutionary loop begins
    /// (`extras_binary_startup` in `run_binary_support.f90:345`).
    fn startup(
        &mut self,
        _bin: &mut BinarySystem,
        _restart: bool,
    ) -> BinaryExtrasAction {
        BinaryExtrasAction::KeepGoing
    }

    /// Evaluates a custom intrinsic wind mass-loss rate $\dot{M}_{\mathrm{wind}} \le 0$
    /// in $M_\odot\,\mathrm{yr^{-1}}$ (upstream's `other_wind` result `w`,
    /// negated) for component `star_idx` (`1` or `2`) when
    /// `star.controls.use_other_wind` is `true`. `set_mdot` converts it once,
    /// `wind*Msun/secyer` (`star/private/winds.f90:186-189`).
    ///
    /// Returning `Ok(Some(wind))` supplies the raw signed wind rate before
    /// `max_wind`, rotational $\Omega/\Omega_{\mathrm{crit}}$ enhancement, and
    /// Tout & Eggleton (1988) tidal wind enhancement are applied. Returning
    /// `Ok(None)` when `use_other_wind = true` is upstream's default
    /// `null_other_wind`, which gives `w = 0`
    /// (`star/other/other_wind.f90:35-48`).
    ///
    /// # Errors
    /// Returns [`StarError`] if custom wind evaluation fails.
    fn other_wind_msun_yr(
        &mut self,
        _star: &StarModel,
        _star_idx: usize,
        _ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        Ok(None)
    }

    /// Surface-aware variant of [`BinaryExtras::other_wind_msun_yr`] receiving
    /// the photospheric surface quantities `(l1, m1, r1, t1)` passed by
    /// `set_mdot` (`star/private/winds.f90:81-84, 345`). By default this
    /// delegates to [`BinaryExtras::other_wind_msun_yr`].
    ///
    /// # Errors
    /// Returns [`StarError`] if custom wind evaluation fails.
    #[allow(clippy::too_many_arguments)]
    fn other_wind_msun_yr_with_surface(
        &mut self,
        star: &StarModel,
        star_idx: usize,
        ignore_rlof_flag: bool,
        _l1_erg_s: f64,
        _m1_g: f64,
        _r1_cm: f64,
        _t1_k: f64,
    ) -> Result<Option<f64>, StarError> {
        self.other_wind_msun_yr(star, star_idx, ignore_rlof_flag)
    }

    /// Invoked on every coupled binary trial step (`extras_binary_check_model`
    /// in `run_binary_support.f90:537`).
    fn check_model(&mut self, _bin: &mut BinarySystem) -> BinaryExtrasAction {
        BinaryExtrasAction::KeepGoing
    }

    /// Invoked after the trial loop accepts or terminates a coupled binary step
    /// (`extras_binary_finish_step` in `run_binary_support.f90:654`).
    fn finish_step(&mut self, _bin: &mut BinarySystem) -> BinaryExtrasAction {
        BinaryExtrasAction::KeepGoing
    }

    /// Invoked once after the coupled evolutionary loop ends
    /// (`extras_binary_after_evolve` in `run_binary_support.f90:798`).
    ///
    /// # Errors
    /// Returns [`StarError`] if post-run verification or cleanup fails.
    fn after_evolve(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Additional `(name, value)` columns appended to `binary_history.data`
    /// (`how_many_extra_binary_history_columns` / `data_for_extra_binary_history_columns`).
    fn extra_binary_history_columns(
        &self,
        _bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        Vec::new()
    }

    /// Additional `(name, value)` columns appended to component star `LOGS1` /
    /// `LOGS2` `history.data` (`star_idx` in `1..=2`).
    fn extra_star_history_columns(
        &self,
        _bin: &BinarySystem,
        _star_idx: usize,
    ) -> Vec<(String, f64)> {
        Vec::new()
    }

    /// Receives the active case directory path before binary initialization.
    fn set_staged_case_dir(&mut self, _case_dir: &std::path::Path) {}

    /// Custom gravitational-wave torque callback (`other_jdot_gr`, `binary_jdot.f90:44`).
    fn other_jdot_gr(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_jdot_gr(bin);
        Ok(())
    }

    /// Custom mass-loss torque callback (`other_jdot_ml`, `binary_jdot.f90:53`).
    fn other_jdot_ml(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_jdot_ml(bin);
        Ok(())
    }

    /// Custom spin-orbit torque callback (`other_jdot_ls`, `binary_jdot.f90:62`).
    fn other_jdot_ls(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_jdot_ls(bin);
        Ok(())
    }

    /// Custom missing-wind torque callback (`other_jdot_missing_wind`, `binary_jdot.f90:71`).
    fn other_jdot_missing_wind(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_jdot_missing_wind(bin);
        Ok(())
    }

    /// Custom magnetic-braking torque callback (`other_jdot_mb`, `binary_jdot.f90:80`).
    fn other_jdot_mb(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_jdot_mb(bin);
        Ok(())
    }

    /// Custom extra orbital torque callback (`other_extra_jdot`, `binary_jdot.f90:87`).
    fn other_extra_jdot(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        crate::other::binary_jdot::null_other_extra_jdot(bin);
        Ok(())
    }

    /// Custom tidal-deformation blending switch (`other_tidal_deformation_switch_function`,
    /// `binary_roche_deformation.f90:385`).
    fn other_tidal_deformation_switch_function(
        &mut self,
        id: usize,
        k: usize,
        omega_in: f64,
    ) -> Result<f64, StarError> {
        crate::other::tidal_deformation_switch_function::null_other_tidal_deformation_switch_function(
            id, k, omega_in,
        )
    }
}

/// Default no-op [`BinaryExtras`] implementation (`standard_run_binary_extras.inc`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultBinaryExtras;

impl BinaryExtras for DefaultBinaryExtras {}
