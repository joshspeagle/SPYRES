// SPDX-License-Identifier: GPL-3.0-or-later
//! Snapshot and rollback transfer implementation for [`super::PrimaryStateBuffer`].

use crate::controls::{StarError, VarLayout};
use crate::rotation::mix_info::StStartInfo;
use crate::rsp::def::RspState;
use crate::state::aux_hooks::StepHistoryScalars;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};
use spyres_eos::EosConfig;
use spyres_kap::KapConfig;

use super::copy_helpers::{
    model_scalar_copy_from_buf, model_scalar_copy_to_buf, rsp_heap_bytes,
    st_start_heap_bytes,
};
use super::PrimaryStateBuffer;

macro_rules! make_empty_buf {
    (vecs: [$($v:ident),+ $(,)?], zeros: [$($z:ident),+ $(,)?], falses: [$($b:ident),+ $(,)?]) => {
        Self {
            nz: 0,
            species: 0,
            layout: VarLayout::new(0, false, false),
            eos_config: EosConfig::default(),
            kap_config: KapConfig::default(),
            dt_limit_ratio: 0.0,
            dt_limit_ratio_old: 0.0,
            mixing: crate::mix::mixing_state::MixingPrimarySnapshot::default(),
            st_start: StStartInfo::default(),
            step_hist: StepHistoryScalars::default(),
            rsp: RspState::new(0),
            tidal_deformation: None,
            binary_other_torque: None,
            binary_other_torque_implicit: None,
            other_overshooting_scheme: None,
            other_adjust_mlt_gradt_fraction: None,
            other_cgrav: None,
            other_alpha_mlt: None,
            other_opacity_factor: None,
            other_momentum: None,
            other_surface_pt: None,
            other_after_solver_setmatrix: None,
            other_solver_monitor: None,
            extra_grav_if_nonzero: None,
            model_number: 0,
            model_number_old: 0,
            generations: 0,
            init_model_number: 0,
            k_below_just_added: 1,
            num_surf_revisions: 0,
            solver_first_try_of_step: true,
            adjust_j_q: 1.0,
            need_to_setvars: true,
            diffusion_call_number: 0,
            k_below_const_q: 1,
            k_const_mass: 0,
            total_internal_energy_start: None,
            $( $v: Vec::new(), )+
            $( $z: 0.0, )+
            $( $b: false, )+
        }
    };
}

impl PrimaryStateBuffer {
    fn empty() -> Self {
        make_empty_buf!(
            vecs: [
                chem_id, iso_names, lnd, ln_t, ln_r, lum, v, u, omega, j_rot,
                xa, xh, lnd_start, ln_t_start, ln_r_start, lum_start, v_start,
                u_start, ln_pgas_start, ln_peos_start, ln_e_start, ln_s_start,
                energy_start, peos_start, non_nuc_neu_start, xa_start,
                xa_sub_xa_start, xh_start, lnd_old, ln_t_old, ln_r_old, lum_old,
                v_old, u_old, xa_old, dq_old, dq, q, xq, dm, dm_bar, m, m_grav,
                cgrav, grav, r, rmid, energy, eps_nuc, dxdt_nuc, eps_mdot, gradt,
                gradr, gradl, scale_height, mlt_vc, mlt_d, mlt_cdc, mlt_gamma,
                d_mix, conv_vel, sig, mixing_type, brunt_b, brunt_n2, cp_start,
                grada_start, chi_t_start, chi_rho_start, cv_start,
                de_drho_start, ergs_error, burn_avg_epsnuc, burn_num_iters,
                eps_nuc_categories, extra_heat, d_extra_heat_dlnd,
                d_extra_heat_dlnt, eps_wd_sedimentation, eps_diffusion,
                eps_pre_mix, eps_phase_separation, irradiation_heat, etrb,
                etrb_start, et_rsp_old, hp_face_old, csound_start, rmid_start, mlt_vc_old,
                eta_rti, etamid_rti, sig_rti, sigmid_rti, dpdr_drhodr_info,
                source_plus_alpha_rti, source_minus_alpha_rti, alpha_rti,
                alpha_rti_start, alpha_rti_old, alpha_rti_xh, alpha_rti_xh_old, u_face_start, p_face_start,
                w_div_wc, fp_rot, d_fp_rot_dlnr, ft_rot, d_ft_rot_dlnr, i_rot,
                d_i_rot_dlnr, am_nu_non_rot, am_nu_rot, am_nu_omega, am_nu_j,
                brunt_n2_composition_term, smoothed_brunt_b,
                mass_correction, omega_old, j_rot_old, eps_mdot_old,
                fixed_gradr_sticky, xa_removed
            ],
            zeros: [
                star_age, star_age_old, time_sec, time_old_sec, dt, dt_next,
                dt_old, mstar, mstar_start, mstar_old, xmstar, xmstar_old,
                mstar_dot, m_center, m_center_old, r_center, r_center_old,
                l_center, l_center_old, v_center, v_center_old, surf_lns,
                tau_base, teff, residual_norm, max_residual, total_energy,
                cumulative_energy_error,
                non_epsnuc_energy_change_from_split_burn,
                crystal_core_boundary_mass, phase_sep_mixing_mass,
                opacity_start_surf
            ],
            falses: [
                doing_first_model_of_run,
                doing_first_model_after_restart,
                used_extra_iter_in_solver_for_accretion,
                using_gold_tolerances,
                solver_skip_global_corr_coeff_limit, doing_relax,
                doing_finish_load_model, doing_struct_burn_mix, have_mlt_vc,
                have_j_rot, okay_to_set_mlt_vc, v_flag, u_flag
            ]
        )
    }

    /// Captures a new [`PrimaryStateBuffer`] from `model`.
    #[must_use]
    pub fn from_model(model: &StarModel) -> Self {
        let mut buf = Self::empty();
        buf.capture_from(model);
        buf
    }

    /// Overwrites this buffer in place from `model`, reusing existing heap
    /// capacities across retries and implicit trials.
    pub fn capture_from(&mut self, model: &StarModel) {
        model_scalar_copy_to_buf(self, model);
        self.v_flag = model.controls.v_flag;
        self.u_flag = model.controls.u_flag;
        self.kap_config.clone_from(model.kap_config.get());
        clone_vecs!(
            self,
            model,
            [
                chem_id,
                iso_names,
                layout,
                lnd,
                ln_t,
                ln_r,
                lum,
                v,
                u,
                omega,
                j_rot,
                xa,
                xh,
                lnd_start,
                ln_t_start,
                ln_r_start,
                lum_start,
                v_start,
                u_start,
                ln_pgas_start,
                ln_peos_start,
                ln_e_start,
                ln_s_start,
                energy_start,
                peos_start,
                non_nuc_neu_start,
                xa_start,
                xa_sub_xa_start,
                xh_start,
                lnd_old,
                ln_t_old,
                ln_r_old,
                lum_old,
                v_old,
                u_old,
                xa_old,
                dq_old,
                dq,
                q,
                xq,
                dm,
                dm_bar,
                m,
                m_grav,
                cgrav,
                grav,
                r,
                rmid,
                energy,
                eps_nuc,
                dxdt_nuc,
                eps_mdot,
                gradt,
                gradr,
                gradl,
                scale_height,
                mlt_vc,
                mlt_d,
                mlt_cdc,
                mlt_gamma,
                d_mix,
                conv_vel,
                sig,
                mixing_type,
                brunt_b,
                brunt_n2
            ]
        );
        let a = &model.aux;
        copy_scalars!(
            self,
            a,
            [
                doing_relax,
                doing_finish_load_model,
                need_to_setvars,
                doing_struct_burn_mix,
                have_mlt_vc,
                have_j_rot,
                okay_to_set_mlt_vc,
                k_below_const_q,
                k_const_mass,
                total_energy,
                total_internal_energy_start,
                cumulative_energy_error,
                non_epsnuc_energy_change_from_split_burn,
                opacity_start_surf,
                crystal_core_boundary_mass,
                phase_sep_mixing_mass,
                diffusion_call_number
            ]
        );
        self.mixing.capture_from(&a.mixing);
        clone_vecs!(
            self,
            a,
            [
                cp_start,
                grada_start,
                chi_t_start,
                chi_rho_start,
                cv_start,
                de_drho_start,
                ergs_error,
                burn_avg_epsnuc,
                burn_num_iters,
                eps_nuc_categories,
                extra_heat,
                d_extra_heat_dlnd,
                d_extra_heat_dlnt,
                eps_wd_sedimentation,
                eps_diffusion,
                eps_pre_mix,
                eps_phase_separation,
                irradiation_heat,
                etrb,
                etrb_start,
                et_rsp_old,
                hp_face_old,
                csound_start,
                rmid_start,
                mlt_vc_old,
                eta_rti,
                etamid_rti,
                sig_rti,
                sigmid_rti,
                dpdr_drhodr_info,
                source_plus_alpha_rti,
                source_minus_alpha_rti,
                alpha_rti,
                alpha_rti_start,
                alpha_rti_old,
                alpha_rti_xh,
                alpha_rti_xh_old,
                u_face_start,
                p_face_start,
                w_div_wc,
                fp_rot,
                d_fp_rot_dlnr,
                ft_rot,
                d_ft_rot_dlnr,
                i_rot,
                d_i_rot_dlnr,
                am_nu_non_rot,
                am_nu_rot,
                am_nu_omega,
                am_nu_j,
                brunt_n2_composition_term,
                smoothed_brunt_b,
                mass_correction,
                omega_old,
                j_rot_old,
                eps_mdot_old,
                fixed_gradr_sticky,
                xa_removed,
                st_start,
                step_hist,
                rsp,
                tidal_deformation,
                binary_other_torque,
                binary_other_torque_implicit,
                other_overshooting_scheme,
                other_adjust_mlt_gradt_fraction,
                other_cgrav,
                other_alpha_mlt,
                other_opacity_factor,
                other_momentum,
                other_surface_pt,
                other_after_solver_setmatrix,
                other_solver_monitor
            ]
        );
        let has_nonzero = a
            .extra_grav
            .iter()
            .any(|g| g.val != 0.0 || g.d1.iter().any(|&x| x != 0.0));
        if has_nonzero {
            match &mut self.extra_grav_if_nonzero {
                Some(dst) => dst.clone_from(&a.extra_grav),
                None => {
                    self.extra_grav_if_nonzero = Some(a.extra_grav.clone());
                }
            }
        } else {
            self.extra_grav_if_nonzero = None;
        }
    }

    /// Restores buffered state into `model` in place while preserving `controls`
    /// (except layout-coupled `v_flag`/`u_flag` flags, which stay synchronized
    /// with `layout`), `job`, `aux.micro_cache`, and all 6 cumulative
    /// solver/retry/redo/cache counters, then repopulates derived microphysics.
    ///
    /// # Errors
    /// Returns [`StarError`] if microphysics recomputation fails.
    pub fn restore_into(&self, model: &mut StarModel) -> Result<(), StarError> {
        let chem_changed = model.chem_id != self.chem_id;
        let resize_needed = model.nz != self.nz
            || model.species != self.species
            || model.layout != self.layout;
        model.species = self.species;
        clone_vecs!(model, self, [chem_id, iso_names, layout]);
        let v_flag = self.v_flag;
        let u_flag = self.u_flag;
        model.with_internal_controls_diff(
            "primary_state:restore_into:velocity_flags",
            "spyres:primary_state_buffer_restore_into",
            |c| {
                c.v_flag = v_flag;
                c.u_flag = u_flag;
            },
        );
        if chem_changed {
            model.net_iso.fill(None);
            for (j, &cid) in model.chem_id.iter().enumerate() {
                if cid < model.net_iso.len() {
                    model.net_iso[cid] = Some(j);
                }
            }
        }
        if resize_needed {
            model.resize_zones(self.nz);
        } else {
            model.nz = self.nz;
        }
        model_scalar_copy_from_buf(model, self);
        let kap_saved = &self.kap_config;
        model.with_internal_kap_config_diff(
            "primary_state:restore_kap_config",
            "star/private/evolve_support.f90",
            |k| k.clone_from(kap_saved),
        );
        clone_vecs!(
            model,
            self,
            [
                lnd,
                ln_t,
                ln_r,
                lum,
                v,
                u,
                omega,
                j_rot,
                xa,
                xh,
                lnd_start,
                ln_t_start,
                ln_r_start,
                lum_start,
                v_start,
                u_start,
                ln_pgas_start,
                ln_peos_start,
                ln_e_start,
                ln_s_start,
                energy_start,
                peos_start,
                non_nuc_neu_start,
                xa_start,
                xa_sub_xa_start,
                xh_start,
                lnd_old,
                ln_t_old,
                ln_r_old,
                lum_old,
                v_old,
                u_old,
                xa_old,
                dq_old,
                dq,
                q,
                xq,
                dm,
                dm_bar,
                m,
                m_grav,
                cgrav,
                grav,
                r,
                rmid,
                energy,
                sig
            ]
        );

        {
            let a = &mut model.aux;
            copy_scalars!(
                a,
                self,
                [
                    doing_relax,
                    doing_finish_load_model,
                    need_to_setvars,
                    have_mlt_vc,
                    have_j_rot,
                    okay_to_set_mlt_vc,
                    k_below_const_q,
                    k_const_mass,
                    total_energy,
                    total_internal_energy_start,
                    cumulative_energy_error,
                    non_epsnuc_energy_change_from_split_burn,
                    crystal_core_boundary_mass,
                    phase_sep_mixing_mass,
                    diffusion_call_number,
                    opacity_start_surf
                ]
            );
            a.doing_struct_burn_mix = false;
            clone_vecs!(
                a,
                self,
                [
                    cp_start,
                    grada_start,
                    chi_t_start,
                    chi_rho_start,
                    cv_start,
                    de_drho_start,
                    ergs_error,
                    burn_avg_epsnuc,
                    burn_num_iters,
                    extra_heat,
                    d_extra_heat_dlnd,
                    d_extra_heat_dlnt,
                    eps_wd_sedimentation,
                    eps_diffusion,
                    eps_pre_mix,
                    eps_phase_separation,
                    irradiation_heat,
                    etrb,
                    etrb_start,
                    et_rsp_old,
                    hp_face_old,
                    csound_start,
                    rmid_start,
                    mlt_vc_old,
                    eta_rti,
                    etamid_rti,
                    sig_rti,
                    sigmid_rti,
                    dpdr_drhodr_info,
                    source_plus_alpha_rti,
                    source_minus_alpha_rti,
                    alpha_rti,
                    alpha_rti_start,
                    alpha_rti_old,
                    alpha_rti_xh,
                    alpha_rti_xh_old,
                    u_face_start,
                    p_face_start,
                    fp_rot,
                    ft_rot,
                    i_rot,
                    brunt_n2_composition_term,
                    mass_correction,
                    omega_old,
                    j_rot_old,
                    eps_mdot_old,
                    xa_removed,
                    st_start,
                    step_hist,
                    rsp,
                    tidal_deformation,
                    binary_other_torque,
                    binary_other_torque_implicit,
                    other_overshooting_scheme,
                    other_adjust_mlt_gradt_fraction,
                    other_cgrav,
                    other_alpha_mlt,
                    other_opacity_factor,
                    other_momentum,
                    other_surface_pt,
                    other_after_solver_setmatrix,
                    other_solver_monitor
                ]
            );
            // A new try starts outside the solver (`prepare_for_new_try`,
            // `star/private/evolve.f90:2019`).
            a.solver_iter = 0;
            // `fixed_gradr_for_rest_of_solver_iters` is not cleared here
            // upstream; only `hydro_vars.f90:568-570` clears it (#1516).
            self.mixing.restore_pre_hydro(&mut a.mixing);
            if let Some(ref eg) = self.extra_grav_if_nonzero {
                a.extra_grav.clone_from(eg);
            } else {
                a.extra_grav.fill(StarAdOrder1::ZERO);
            }
        }
        // Clear `solver_adjust_iter` and `retry_message` outside `let a = &mut model.aux`
        // (`star/private/evolve.f90:312, 2010-2020`).
        model.solver_adjust_iter = 0;
        model.retry_message.clear();

        if self.nz > 0 {
            crate::hydro::vars::set_hydro_vars(model, false, false)?;
        }

        // Restore exact post-step values (e.g., overshoot/predictive mixing,
        // operator-split burn averages, rotation distortion + `grav`, and
        // solver latches) overwritten by `set_hydro_vars` without pre-physics.
        clone_vecs!(
            model,
            self,
            [
                omega,
                j_rot,
                grav,
                eps_nuc,
                dxdt_nuc,
                eps_mdot,
                gradt,
                gradr,
                gradl,
                scale_height,
                mlt_vc,
                mlt_d,
                mlt_cdc,
                mlt_gamma,
                d_mix,
                conv_vel,
                sig,
                mixing_type,
                brunt_b,
                brunt_n2
            ]
        );
        let a = &mut model.aux;
        copy_scalars!(
            a,
            self,
            [
                doing_struct_burn_mix,
                doing_finish_load_model,
                need_to_setvars,
                have_j_rot,
                opacity_start_surf,
                crystal_core_boundary_mass,
                phase_sep_mixing_mass,
                diffusion_call_number
            ]
        );
        self.mixing.restore_post_hydro(&mut a.mixing);
        clone_vecs!(
            a,
            self,
            [
                eps_nuc_categories,
                w_div_wc,
                fp_rot,
                d_fp_rot_dlnr,
                ft_rot,
                d_ft_rot_dlnr,
                i_rot,
                d_i_rot_dlnr,
                am_nu_non_rot,
                am_nu_rot,
                am_nu_omega,
                am_nu_j,
                smoothed_brunt_b,
                fixed_gradr_sticky
            ]
        );
        Ok(())
    }

    /// Returns the approximate live heap byte size of this rollback buffer.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let own_vecs = sum_vec_bytes!(
            self,
            [
                chem_id,
                lnd,
                ln_t,
                ln_r,
                lum,
                v,
                u,
                omega,
                j_rot,
                xa,
                xh,
                lnd_start,
                ln_t_start,
                ln_r_start,
                lum_start,
                v_start,
                u_start,
                ln_pgas_start,
                ln_peos_start,
                ln_e_start,
                ln_s_start,
                energy_start,
                peos_start,
                non_nuc_neu_start,
                xa_start,
                xa_sub_xa_start,
                xh_start,
                lnd_old,
                ln_t_old,
                ln_r_old,
                lum_old,
                v_old,
                u_old,
                xa_old,
                dq_old,
                dq,
                q,
                xq,
                dm,
                dm_bar,
                m,
                m_grav,
                cgrav,
                grav,
                r,
                rmid,
                energy,
                eps_nuc,
                dxdt_nuc,
                eps_mdot,
                gradt,
                gradr,
                gradl,
                scale_height,
                mlt_vc,
                mlt_d,
                mlt_cdc,
                mlt_gamma,
                d_mix,
                conv_vel,
                sig,
                mixing_type,
                brunt_b,
                brunt_n2,
                cp_start,
                grada_start,
                chi_t_start,
                chi_rho_start,
                cv_start,
                de_drho_start,
                ergs_error,
                burn_avg_epsnuc,
                burn_num_iters,
                eps_nuc_categories,
                extra_heat,
                d_extra_heat_dlnd,
                d_extra_heat_dlnt,
                eps_wd_sedimentation,
                eps_diffusion,
                eps_pre_mix,
                eps_phase_separation,
                irradiation_heat,
                etrb,
                etrb_start,
                et_rsp_old,
                hp_face_old,
                csound_start,
                rmid_start,
                mlt_vc_old,
                eta_rti,
                etamid_rti,
                sig_rti,
                sigmid_rti,
                dpdr_drhodr_info,
                source_plus_alpha_rti,
                source_minus_alpha_rti,
                alpha_rti,
                alpha_rti_start,
                alpha_rti_old,
                alpha_rti_xh,
                alpha_rti_xh_old,
                u_face_start,
                p_face_start,
                w_div_wc,
                fp_rot,
                d_fp_rot_dlnr,
                ft_rot,
                d_ft_rot_dlnr,
                i_rot,
                d_i_rot_dlnr,
                am_nu_non_rot,
                am_nu_rot,
                am_nu_omega,
                am_nu_j,
                brunt_n2_composition_term,
                smoothed_brunt_b,
                mass_correction,
                omega_old,
                j_rot_old,
                eps_mdot_old,
                fixed_gradr_sticky
            ]
        );
        let name_bytes: usize = self.iso_names.iter().map(String::len).sum();
        let extra_grav = self
            .extra_grav_if_nonzero
            .as_ref()
            .map_or(0, |v| size_of_val(v.as_slice()));
        own_vecs
            + name_bytes
            + st_start_heap_bytes(&self.st_start)
            + rsp_heap_bytes(&self.rsp)
            + self.mixing.heap_bytes()
            + extra_grav
    }
}
