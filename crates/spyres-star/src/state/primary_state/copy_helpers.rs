// SPDX-License-Identifier: GPL-3.0-or-later
//! Low-level scalar/vector copy macros and heap byte accounting helpers for
//! [`super::PrimaryStateBuffer`].

use crate::rotation::mix_info::StStartInfo;
use crate::rsp::def::RspState;
use crate::state::model::StarModel;

use super::PrimaryStateBuffer;

macro_rules! copy_scalars {
    ($dst:expr, $src:expr, [ $($field:ident),+ $(,)? ]) => {
        $( $dst.$field = $src.$field; )+
    };
}

macro_rules! clone_vecs {
    ($dst:expr, $src:expr, [ $($field:ident),+ $(,)? ]) => {
        $( $dst.$field.clone_from(&$src.$field); )+
    };
}

macro_rules! sum_vec_bytes {
    ($obj:expr, [ $($field:ident),+ $(,)? ]) => {{
        let mut total = 0_usize;
        $( total += size_of_val($obj.$field.as_slice()); )+
        total
    }};
}

pub(super) fn model_scalar_copy_to_buf(
    dst: &mut PrimaryStateBuffer,
    src: &StarModel,
) {
    dst.eos_config = *src.eos_config.get();
    copy_scalars!(
        dst,
        src,
        [
            nz,
            species,
            model_number,
            model_number_old,
            generations,
            init_model_number,
            doing_first_model_of_run,
            doing_first_model_after_restart,
            star_age,
            star_age_old,
            time_sec,
            time_old_sec,
            dt,
            dt_next,
            dt_old,
            dt_limit_ratio,
            dt_limit_ratio_old,
            mstar,
            mstar_start,
            mstar_old,
            xmstar,
            xmstar_old,
            mstar_dot,
            m_center,
            m_center_old,
            r_center,
            r_center_old,
            l_center,
            l_center_old,
            v_center,
            v_center_old,
            k_below_just_added,
            surf_lns,
            num_surf_revisions,
            used_extra_iter_in_solver_for_accretion,
            using_gold_tolerances,
            solver_skip_global_corr_coeff_limit,
            solver_first_try_of_step,
            residual_norm,
            max_residual,
            adjust_j_q,
            tau_base,
            teff
        ]
    );
}

pub(super) fn model_scalar_copy_from_buf(
    dst: &mut StarModel,
    src: &PrimaryStateBuffer,
) {
    let eos_saved = src.eos_config;
    dst.with_internal_eos_config_diff(
        "primary_state:restore_eos_config",
        "star/private/evolve_support.f90",
        |e| *e = eos_saved,
    );
    copy_scalars!(
        dst,
        src,
        [
            model_number,
            model_number_old,
            generations,
            init_model_number,
            doing_first_model_of_run,
            doing_first_model_after_restart,
            star_age,
            star_age_old,
            time_sec,
            time_old_sec,
            dt,
            dt_next,
            dt_old,
            dt_limit_ratio,
            dt_limit_ratio_old,
            mstar,
            mstar_start,
            mstar_old,
            xmstar,
            xmstar_old,
            mstar_dot,
            m_center,
            m_center_old,
            r_center,
            r_center_old,
            l_center,
            l_center_old,
            v_center,
            v_center_old,
            k_below_just_added,
            surf_lns,
            num_surf_revisions,
            used_extra_iter_in_solver_for_accretion,
            using_gold_tolerances,
            solver_skip_global_corr_coeff_limit,
            solver_first_try_of_step,
            residual_norm,
            max_residual,
            adjust_j_q,
            tau_base,
            teff
        ]
    );
}

pub(super) fn st_start_heap_bytes(st: &StStartInfo) -> usize {
    sum_vec_bytes!(
        st,
        [
            d_st_start,
            nu_st_start,
            prev_mesh_d_st_start,
            prev_mesh_nu_st_start,
            prev_mesh_dq
        ]
    )
}

pub(super) fn rsp_heap_bytes(rsp: &RspState) -> usize {
    let map_cols: usize = rsp.map_col_names.iter().map(String::len).sum();
    let vecs = sum_vec_bytes!(
        rsp,
        [
            et_rsp,
            erad_rsp,
            fr_rsp,
            lc_rsp,
            lt_rsp,
            ptrb_rsp,
            pvsc_rsp,
            egas_rsp,
            hp_face,
            vol_rsp,
            f_edd_rsp,
            y_face_rsp,
            pii_rsp,
            chi_rsp,
            coupl_rsp,
            eq_rsp,
            uq_rsp,
            qq_rsp,
            source_rsp,
            damp_rsp,
            dampr_rsp,
            vol_start,
            w_start,
            fr_start,
            erad_start,
            egas_start,
            pgas_start,
            prad_start,
            opacity_start,
            qq_start,
            lc_start,
            lt_start,
            t_start_rsp,
            r_start_rsp,
            v_start_rsp,
            csound_start_rsp,
            pvsc_start,
            ptrb_start,
            chi_start,
            coupl_start,
            ppp0,
            ppq0,
            ppt0,
            ppc0,
            vv0,
            work,
            workq,
            workt,
            workc
        ]
    );
    vecs + map_cols
}

/// Computes live heap bytes of a [`StarModel`]'s primary, grid, mixing, aux,
/// and `RSP` fields (excluding `aux.extra_grav`, counted separately in
/// [`StarModel::heap_bytes`]) with zero heap allocations.
pub(crate) fn primary_heap_bytes(model: &StarModel) -> usize {
    let model_vecs = sum_vec_bytes!(
        model,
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
            brunt_b,
            brunt_n2,
            chem_id,
            mixing_type
        ]
    );
    let aux = &model.aux;
    let aux_vecs = sum_vec_bytes!(
        aux,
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
            w_div_wc,
            fp_rot,
            d_fp_rot_dlnr,
            ft_rot,
            d_ft_rot_dlnr,
            i_rot,
            d_i_rot_dlnr,
            brunt_n2_composition_term,
            smoothed_brunt_b,
            mass_correction,
            omega_old,
            j_rot_old,
            eps_mdot_old,
            eps_nuc_categories,
            fixed_gradr_sticky
        ]
    );
    let name_bytes: usize = model.iso_names.iter().map(String::len).sum();
    model_vecs
        + aux_vecs
        + aux.mixing.heap_bytes()
        + name_bytes
        + st_start_heap_bytes(&aux.st_start)
        + rsp_heap_bytes(&aux.rsp)
}
