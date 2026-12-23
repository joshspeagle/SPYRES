// SPDX-License-Identifier: GPL-3.0-or-later
//! User-extensible hooks for coupled [`crate::system::system::BinarySystem`] evolution
//! (`run_binary_extras.f90` and coupled `other_wind` callbacks).

use spyres_star::{StarError, StarModel};

use crate::system::system::BinarySystem;

/// Control flow action returned by [`BinaryExtras::startup`],
/// [`BinaryExtras::start_step`], [`BinaryExtras::check_model`], and
/// [`BinaryExtras::finish_step`]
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

/// Trait equivalent of upstream MESA's `run_binary_extras.f90` step,
/// photo I/O (`other_binary_photo_read` / `other_binary_photo_write`), and
/// binary-coupled physics hooks (such as `other_wind` in `star/private/winds.f90`).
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

    /// Invoked at the top of each step attempt inside `step_loop`, before
    /// `set_donor_star` and `set_star_timesteps`
    /// (`extras_binary_start_step` in
    /// `binary/private/run_binary_support.f90:396-401`). The default matches
    /// stock `null_extras_binary_start_step`
    /// (`binary/other/mod_other_binary_extras.f90:47-61`).
    ///
    /// # Errors
    /// Returns [`StarError`] if `extras_binary_start_step` fails.
    fn start_step(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<BinaryExtrasAction, StarError> {
        Ok(BinaryExtrasAction::KeepGoing)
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

    /// `(name, value)` items appended to the `binary_history.data` header
    /// (`how_many_extra_binary_history_header_items` /
    /// `data_for_extra_binary_history_header_items`,
    /// `binary/private/binary_history.f90:264-289`). The default is the null
    /// pair, which adds none
    /// (`binary/other/mod_other_binary_extras.f90`).
    fn extra_binary_history_header_items(
        &self,
        _bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        Vec::new()
    }

    /// The `b% ixtra`, `b% xtra` and `b% lxtra` values the run's
    /// `run_binary_extras.f90` holds now, which the binary photo writes
    /// (`binary/private/binary_photos.f90:131-133`); zero unless the extras
    /// set them (`binary_evolve.f90:175-177`).
    fn binary_xtra(&self) -> crate::system::photo_mesa_build::BinaryXtra {
        crate::system::photo_mesa_build::BinaryXtra::default()
    }

    /// Restores `b% ixtra`, `b% xtra`, and `b% lxtra` from `*_old` when
    /// `binary_set_current_to_old` rolls back a redo or retry or on photo
    /// restart (`binary/private/binary_evolve.f90:619-623, 638-640`).
    fn set_binary_xtra(
        &mut self,
        _xtra: &crate::system::photo_mesa_build::BinaryXtra,
    ) {
    }

    /// Returns whether this [`BinaryExtras`] implementation overrides
    /// `set_binary_xtra` to restore `ixtra`/`xtra`/`lxtra` state.
    fn supports_set_binary_xtra(&self) -> bool {
        false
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

    /// Optional shared handle providing custom `other_tsync` and
    /// `other_sync_spin_to_orbit` callbacks
    /// (`binary/private/binary_tides.f90:86, 171`).
    fn other_tides_handle(
        &self,
    ) -> Option<crate::system::tides::BinaryTidesOtherHandle> {
        None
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

    /// Custom explicit mass-transfer rate `other_rlo_mdot`
    /// (`binary/private/binary_evolve.f90:430-436`,
    /// `binary/private/binary_mdot.f90:162-168`), returning `mdot`
    /// ($\mathrm{g\,s^{-1}}$). The default is
    /// `null_other_rlo_mdot` (`binary/other/mod_other_rlo_mdot.f90:29-43`).
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0` (`retry`).
    fn other_rlo_mdot(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        let mut mdot = 0.0;
        crate::other::rlo_mdot::null_other_rlo_mdot(bin, &mut mdot);
        Ok(mdot)
    }

    /// Custom implicit mass-transfer check `other_check_implicit_rlo`
    /// (`binary/private/binary_evolve.f90:413-417`), returning the result
    /// code and `new_mdot` ($\mathrm{g\,s^{-1}}$). The default is
    /// `null_other_check_implicit_rlo`
    /// (`binary/other/mod_other_implicit_rlo.f90:32-49`).
    ///
    /// # Errors
    /// Returns [`StarError`] if the custom check fails.
    fn other_check_implicit_rlo(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(BinaryExtrasAction, f64), StarError> {
        let mut new_mdot = 0.0;
        let (act, msg) =
            crate::other::implicit_rlo::null_other_check_implicit_rlo(
                bin,
                &mut new_mdot,
            );
        println!("{msg}");
        Ok((act, new_mdot))
    }

    /// Custom implicit objective `other_implicit_function_to_solve`
    /// (`binary/private/binary_mdot.f90:88-101`). `detached` enters as
    /// `.false.` (`binary_mdot.f90:57`); the default
    /// `null_other_implicit_function_to_solve`
    /// (`binary/other/mod_other_implicit_rlo.f90:51-69`) leaves it unchanged.
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0` (`retry`).
    fn other_implicit_function_to_solve(
        &mut self,
        bin: &mut BinarySystem,
        function_to_solve: &mut f64,
        use_sum: &mut bool,
        detached: &mut bool,
    ) -> Result<(), StarError> {
        let mut d = Some(*detached);
        let msg =
            crate::other::implicit_rlo::null_other_implicit_function_to_solve(
                bin,
                function_to_solve,
                use_sum,
                &mut d,
            );
        println!("{msg}");
        if let Some(v) = d {
            *detached = v;
        }
        Ok(())
    }

    /// Custom replacement of `adjust_mdots`, `other_adjust_mdots`
    /// (`binary/private/binary_mdot.f90:504-511`). It sets the stars'
    /// `mstar_dot` and the accounting in `bin.last_mdot` and
    /// `bin.fixed_xfer_fraction`. The default is `null_other_adjust_mdots`
    /// (`binary/other/mod_other_adjust_mdots.f90:29-58`).
    ///
    /// # Errors
    /// Returns [`StarError`] when the hook fails (upstream `stop`), and from
    /// the default when a point-mass companion is present: upstream then
    /// writes `b% s_accretor% mstar_dot` through a pointer that has no
    /// star (`mod_other_adjust_mdots.f90:51-52`), which is undefined.
    fn other_adjust_mdots(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        if bin.point_mass_i != 0 {
            return Err(StarError::InvalidInput(String::from(
                "null_other_adjust_mdots writes b% s_accretor% mstar_dot \
                 with a point-mass companion \
                 (binary/other/mod_other_adjust_mdots.f90:51-52), an \
                 undefined write upstream",
            )));
        }
        let mut fixed = bin.fixed_xfer_fraction;
        crate::other::adjust_mdots::null_other_adjust_mdots(bin, &mut fixed);
        bin.fixed_xfer_fraction = fixed;
        bin.last_mdot.fixed_xfer_fraction = fixed;
        Ok(())
    }

    /// Custom Eddington rate `other_mdot_edd`
    /// (`binary/private/binary_mdot.f90:516-520`), returning
    /// `(mdot_edd, mdot_edd_eta)`. The default is `null_other_mdot_edd`
    /// (`binary/other/mod_other_mdot_edd.f90`).
    ///
    /// # Errors
    /// Returns [`StarError`] if the custom rate fails.
    fn other_mdot_edd(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(f64, f64), StarError> {
        let (mut edd, mut eta) = (0.0, 0.0);
        crate::other::mdot_edd::null_other_mdot_edd(bin, &mut edd, &mut eta);
        Ok((edd, eta))
    }

    /// Custom accreted specific angular momentum
    /// `other_accreted_material_j` (`binary/private/binary_mdot.f90:563-567`),
    /// returning `(accretion_mode, acc_am_div_kep_am, accreted_material_j)`,
    /// where `accreted_material_j` is `None` when the hook leaves
    /// `s_accretor% accreted_material_j` unchanged. The default
    /// `null_other_accreted_material_j`
    /// (`binary/other/mod_other_accreted_material_j.f90:29-44`) sets only the
    /// first two.
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_accreted_material_j(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(i64, f64, Option<f64>), StarError> {
        let (mut mode, mut ratio) = (0_i32, 0.0);
        crate::other::accreted_material_j::null_other_accreted_material_j(
            bin, &mut mode, &mut ratio,
        );
        Ok((i64::from(mode), ratio, None))
    }

    /// Custom wind transfer fraction `other_binary_wind_transfer` for star
    /// `s_i` (`binary/private/binary_wind.f90:47-52, 66-71`), returning
    /// `wind_xfer_fraction(s_i)`. The default is
    /// `null_other_binary_wind_transfer`
    /// (`binary/other/mod_other_binary_wind_transfer.f90:30-40`).
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_binary_wind_transfer(
        &mut self,
        bin: &mut BinarySystem,
        s_i: usize,
    ) -> Result<f64, StarError> {
        crate::other::binary_wind_transfer::null_other_binary_wind_transfer(
            bin, s_i,
        )?;
        Ok(bin.last_mdot.wind_xfer_fraction[s_i - 1])
    }

    /// Custom tidal circularisation rate `other_edot_tidal`
    /// (`binary/private/binary_edot.f90:44-48`), returning `edot_tidal`
    /// ($\mathrm{s}^{-1}$). The default is `null_other_edot_tidal`.
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_edot_tidal(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        crate::other::binary_edot::null_other_edot_tidal(bin);
        Ok(bin.last_edot.edot_tidal)
    }

    /// Custom eccentricity enhancement `other_edot_enhance`
    /// (`binary/private/binary_edot.f90:64-68`). The default is
    /// `null_other_edot_enhance`.
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_edot_enhance(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        crate::other::binary_edot::null_other_edot_enhance(bin);
        Ok(bin.last_edot.edot_enhance)
    }

    /// Custom extra eccentricity rate `other_extra_edot`
    /// (`binary/private/binary_edot.f90:82-88`). The default is
    /// `null_other_extra_edot`.
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    fn other_extra_edot(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        crate::other::binary_edot::null_other_extra_edot(bin);
        Ok(bin.last_edot.extra_edot)
    }

    /// The `other_CE_*` hooks used when `use_other_CE_init`,
    /// `use_other_CE_rlo_mdot`, `use_other_CE_binary_evolve_step` or
    /// `use_other_CE_binary_finish_step` is set
    /// (`binary/private/binary_ce.f90:59-62, 211-214, 238-241, 338-341`).
    /// `None` uses the null routines of
    /// `binary/other/mod_other_binary_ce.f90`.
    fn ce_other_hooks(
        &mut self,
    ) -> Option<&mut dyn crate::physics::ce::BinaryCeOtherHooks> {
        None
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

    /// Custom extra binary photo records written by `other_binary_photo_write`
    /// (`binary/private/binary_photos.f90:157`). The default delegates to
    /// [`crate::other::binary_photos::default_other_binary_photo_write`]
    /// (`binary/other/mod_other_binary_photos.f90:33-37`), writing no records.
    ///
    /// # Errors
    /// Returns [`StarError`] if encoding extra photo records fails.
    fn other_binary_photo_write(
        &self,
        _bin: &BinarySystem,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let mut buf = Vec::new();
        crate::other::binary_photos::default_other_binary_photo_write(
            1, &mut buf,
        )?;
        Ok(if buf.is_empty() {
            Vec::new()
        } else {
            vec![buf]
        })
    }

    /// Consumes custom extra binary photo records written by
    /// `other_binary_photo_write` during restart (`other_binary_photo_read`,
    /// `binary/private/binary_photos.f90:305`).
    ///
    /// When `records` is empty, delegates to
    /// [`crate::other::binary_photos::default_other_binary_photo_read`]
    /// (`binary/other/mod_other_binary_photos.f90:40-46`). Fails loudly with
    /// [`StarError::InvalidInput`] when `records` is non-empty and the hook
    /// has no handler (upstream's default hook ignores trailing unread records;
    /// `SPYRES` refuses unhandled records explicitly per `#147`).
    ///
    /// # Errors
    /// Returns [`StarError`] if `records` is non-empty without a custom handler
    /// or if reading extra photo records fails.
    fn other_binary_photo_read(
        &mut self,
        _bin: &mut BinarySystem,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if !records.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "binary photo holds other_binary_photo_write records and \
                 SPYRES has no other_binary_photo_read handler \
                 (binary/private/binary_photos.f90:305)",
            )));
        }
        let mut empty: &[u8] = &[];
        crate::other::binary_photos::default_other_binary_photo_read(
            1, &mut empty,
        )
    }
}

/// Default no-op [`BinaryExtras`] implementation (`standard_run_binary_extras.inc`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultBinaryExtras;

impl BinaryExtras for DefaultBinaryExtras {}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras};
    use crate::system::system::BinarySystem;

    #[test]
    fn default_binary_extras_match_null_hooks() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams donor");
        set_phot_info(&mut donor);
        let mut sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);
        let mut ex = DefaultBinaryExtras;
        assert_eq!(ex.startup(&mut sys, false), BinaryExtrasAction::KeepGoing);
        assert_eq!(ex.check_model(&mut sys), BinaryExtrasAction::KeepGoing);
        assert_eq!(ex.finish_step(&mut sys), BinaryExtrasAction::KeepGoing);
        ex.after_evolve(&mut sys).expect("after_evolve ok");
        assert_eq!(ex.extra_binary_history_columns(&sys), Vec::new());
    }
}
