// SPDX-License-Identifier: GPL-3.0-or-later
//! Population of the `&controls` keys wired by the controls-reader sweep
//! (`#1616`) for [`InlistBundle::populate_typed_structs`]: the
//! [`crate::controls::misc::MiscControls`] fields and the existing fields
//! the sweep started to read.

use crate::controls::StarError;
use crate::inlist::parser::InlistBundle;
use crate::inlist::populate::{map_bools, map_f64s, map_strs};

impl InlistBundle {
    /// Stores the `starlib_init` `&star_job` keys
    /// (`star/private/star_job_ctrls_io.f90`, `star/public/star_lib.f90:155-171`)
    /// and rejects data-file choices this port cannot honour.
    pub(crate) fn populate_star_job_misc(&mut self) -> Result<(), StarError> {
        if let Some(sj) = self.sections.get("star_job") {
            let m = &mut self.job.misc;
            map_strs!(
                "star_job",
                sj,
                m,
                [
                    eosdt_cache_dir,
                    ionization_cache_dir,
                    kap_cache_dir,
                    rates_cache_dir,
                    chem_isotopes_filename,
                    net_reaction_filename,
                    jina_reaclib_filename,
                    ionization_file_prefix,
                    ionization_z1_suffix,
                    stop_if_this_file_exists,
                    star_job_namelist_name,
                ]
            );
            map_f64s!("star_job", sj, m, [jina_reaclib_min_t9]);
            map_bools!(
                "star_job",
                sj,
                m,
                [
                    save_star_job_namelist,
                    load_saved_photo,
                    create_merger_model
                ]
            );
            map_strs!(
                "star_job",
                sj,
                m,
                [
                    saved_photo_name,
                    saved_model_for_merger_1,
                    saved_model_for_merger_2,
                ]
            );
            sj.try_i64_into(
                "star_job",
                &mut m.profile_model_number,
                "profile_model_number",
            )?;
            sj.try_i64_into(
                "star_job",
                &mut m.save_pulse_data_for_model_number,
                "save_pulse_data_for_model_number",
            )?;
            // `pre_ms_logT_surf_limit`, `pre_ms_logP_surf_limit`
            // (`star_job.defaults:429-430`), passed to
            // `star_create_pre_ms_model` (`star/job/run_star_support.f90:1660-1667`)
            // and read at `star/private/pre_ms_model.f90:417-422`.
            let j = &mut self.job;
            sj.try_f64_into(
                "star_job",
                &mut j.pre_ms_log_t_surf_limit,
                "pre_ms_logt_surf_limit",
            )?;
            sj.try_f64_into(
                "star_job",
                &mut j.pre_ms_log_p_surf_limit,
                "pre_ms_logp_surf_limit",
            )?;
        }
        self.job.misc.check_supported()
    }

    /// Stores the sweep's `&controls` keys (`store_controls`,
    /// `star/private/ctrls_io.f90:767-2486`).
    pub(crate) fn populate_controls_misc(&mut self) -> Result<(), StarError> {
        let Some(ctrl) = self.sections.get("controls") else {
            return Ok(());
        };
        let m = &mut self.controls.misc;
        map_f64s!(
            "controls",
            ctrl,
            m,
            [
                v_drag_factor,
                v_drag,
                q_for_v_drag_full_off,
                q_for_v_drag_full_on,
                lgt_lo_for_set_new_abundances,
                lgt_hi_for_set_new_abundances,
                rsp2_min_lt_div_l_for_overshooting_mixing_type,
                rsp2_min_lc_div_l_for_convective_mixing_type,
                tdc_hydro_t_anchor,
                tdc_hydro_dq_1_factor,
                atm_fixed_teff,
                atm_fixed_tsurf,
                atm_fixed_psurf,
                tsurf_factor,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            m,
            [
                fix_d_eos_dxa_partials,
                use_other_gradr_factor,
                use_other_energy_implicit,
                remesh_for_tdc_pulsations_log_core_zoning,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            m,
            [
                use_other_pgstar_plots,
                use_other_set_pgstar_controls,
                use_other_export_pulse_data,
                use_other_get_pulse_data,
                use_other_edit_pulse_data,
                save_controls_namelist,
                use_other_net_get,
                use_other_net_derivs,
                use_other_astero_freq_corr,
            ]
        );
        map_strs!(
            "controls",
            ctrl,
            m,
            [
                controls_namelist_name,
                star_history_dbl_format,
                star_history_int_format,
                star_history_txt_format,
                profile_dbl_format,
                profile_int_format,
                profile_txt_format,
            ]
        );
        ctrl.try_indexed_strings_onto(
            "controls",
            "fgong_header",
            &mut m.fgong_header,
        )?;
        ctrl.try_i64_into(
            "controls",
            &mut m.energy_conservation_dump_model_number,
            "energy_conservation_dump_model_number",
        )?;
        ctrl.try_i64_into(
            "controls",
            &mut m.solver_save_photo_call_number,
            "solver_save_photo_call_number",
        )?;
        ctrl.try_i64_into("controls", &mut m.tdc_hydro_nz, "tdc_hydro_nz")?;
        ctrl.try_i64_into(
            "controls",
            &mut m.tdc_hydro_nz_outer,
            "tdc_hydro_nz_outer",
        )?;
        map_strs!("controls", ctrl, m, [default_net_name]);
        let c = &mut self.controls;
        map_bools!("controls", ctrl, c, [do_normalize_dqs_as_part_of_set_qs]);
        let o = &mut self.controls.output;
        map_bools!(
            "controls",
            ctrl,
            o,
            [report_dt_hard_limit_retries, report_min_dr_div_cs]
        );
        // Keys upstream stores and never reads (`CONTROLS_UNREAD`): stored
        // through `store_controls`' own assignment path, which checks each
        // value's type as the namelist read does, with no effect on the run.
        {
            use crate::controls::ctrls_io::{
                apply_control_assignment, ControlsNamelistBuffer,
                ControlsUnwiredState,
            };
            let unread =
                crate::inlist::inventory::star_controls::CONTROLS_UNREAD;
            let mut scratch = crate::controls::StarControls::default();
            let mut job = self.job.clone();
            let mut unwired = ControlsUnwiredState::default();
            let mut nml = ControlsNamelistBuffer::default();
            for assign in ctrl.namelist_assignments() {
                if unread.contains(&assign.name.as_str()) {
                    apply_control_assignment(
                        &mut scratch,
                        &mut job,
                        &mut unwired,
                        &mut nml,
                        &assign,
                    )?;
                }
            }
        }
        // The formats are checked when read, as gfortran would stop at the
        // first write of a log value.
        crate::io::report::log_formats::StarLogFormats::history(
            &self.controls,
        )?;
        crate::io::report::log_formats::StarLogFormats::profile(
            &self.controls,
        )?;
        Ok(())
    }

    /// `call write_controls(s, controls_namelist_name, ierr)` when
    /// `save_controls_namelist` (`star/private/ctrls_io.f90:604-611`): the
    /// `&controls` namelist as read, written in the run directory. The
    /// namelist variables are rebuilt from the recorded assignments, and
    /// those `StarControls` holds come from it.
    ///
    /// # Errors
    /// Returns [`StarError`] when an assignment cannot be stored or the file
    /// cannot be written (`write(*,*) 'ierr from write_controls '`).
    pub(crate) fn save_controls_namelist(&self) -> Result<(), StarError> {
        use crate::controls::ctrls_io::{
            apply_control_assignment, resolve_write_controls_filename,
            write_controls, ControlsNamelistBuffer, ControlsUnwiredState,
        };
        let mut scratch_controls = crate::controls::StarControls::default();
        let mut scratch_job = self.job.clone();
        let mut unwired = ControlsUnwiredState::default();
        let mut nml = ControlsNamelistBuffer::default();
        if let Some(ctrl) = self.sections.get("controls") {
            for assign in ctrl.namelist_assignments() {
                apply_control_assignment(
                    &mut scratch_controls,
                    &mut scratch_job,
                    &mut unwired,
                    &mut nml,
                    &assign,
                )?;
            }
        }
        let name = resolve_write_controls_filename(std::path::Path::new(
            &self.controls.misc.controls_namelist_name,
        ));
        write_controls(
            &self.controls,
            &self.job,
            &unwired,
            &mut nml,
            &self.case_dir.join(name),
        )
        .map_err(|e| {
            StarError::IoError(format!(
                "ierr from write_controls {}: {e}",
                self.controls.misc.controls_namelist_name.trim_end()
            ))
        })
    }

    /// `call write_star_job(s, s% job% star_job_namelist_name, ierr)` when
    /// `save_star_job_namelist` (`star/job/run_star_support.f90:1592-1599`):
    /// the `&star_job` namelist as read, written in the run directory. A
    /// blank name fails to open, as upstream's `open(file='')` does.
    ///
    /// # Errors
    /// Returns [`StarError`] when an assignment cannot be stored or the file
    /// cannot be written (`'ierr from write_star_job '`).
    pub(crate) fn save_star_job_namelist(&self) -> Result<(), StarError> {
        use crate::controls::star_job_ctrls_io::{
            apply_star_job_assignment, do_write_star_job,
            StarJobNamelistBuffer, StarJobUnwiredState,
        };
        let mut scratch_job = crate::StarJobControls::default();
        let mut scratch_rsp2 = self.controls.rsp2.clone();
        let mut unwired = StarJobUnwiredState::default();
        let mut nml = StarJobNamelistBuffer::default();
        if let Some(sj) = self.sections.get("star_job") {
            for assign in sj.namelist_assignments() {
                apply_star_job_assignment(
                    &mut scratch_job,
                    &mut scratch_rsp2,
                    &mut unwired,
                    &mut nml,
                    &assign,
                )?;
            }
        }
        let name = self.job.misc.star_job_namelist_name.trim_end();
        let path = if name.is_empty() {
            std::path::PathBuf::new()
        } else {
            self.case_dir.join(name)
        };
        do_write_star_job(
            &self.job,
            &self.controls.rsp2,
            &unwired,
            &mut nml,
            &path,
        )
        .map_err(|e| {
            StarError::IoError(format!("ierr from write_star_job {name}: {e}"))
        })
    }
}
