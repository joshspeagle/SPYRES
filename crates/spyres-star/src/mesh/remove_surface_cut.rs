// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_remove_surface` (`star/private/remove_shells.f90:996-1151`),
//! `do_remove_surface_at_cell_k` (`star/private/remove_shells.f90:729-740`),
//! and `do_relax_to_star_cut` (`star/private/remove_shells.f90:1156-1404`).
//!
//! When `remove_surface_by_relax_to_star_cut` is false, `do_remove_surface`
//! computes `tau_eff`, prunes the outer shells with `do_prune_mesh_surface`,
//! updates `tau_factor` under `use_momentum_outer_bc`, and finishes the model
//! load. When `remove_surface_by_relax_to_star_cut` is true, it saves the
//! composition and entropy profiles of the cells from `k_remove` inward, loads
//! a ZAMS model of the mass interior to that cell on `basic.net`, restores the
//! net, and relaxes the new model onto the saved profiles with
//! `do_relax_composition` and `do_relax_entropy`.

use std::path::Path;

use spyres_const::{AVO, BOLTZ_SIGMA, CLIGHT, KERG, M_SUN, PI, PI4, SECYER};

use spyres_eos::EosConfig;
use spyres_kap::KapConfig;

use crate::controls::StarError;
use crate::evolve::evolve::StepCounters;
use crate::init::job_init::carry_extras_hooks;
use crate::init::load_model::{finish_load_model, prepare_new_model_for_relax};
use crate::init::relax_comp::CompositionProfile;
use crate::init::relax_entropy::{do_relax_entropy, RelaxEntropyTarget};
use crate::init::relax_mass_comp::do_relax_composition;
use crate::init::zams::{load_zams_model_from_catalog_in_range, ZamsCatalog};
use crate::inlist::runner::StarExtras;
use crate::io::history::names::HistoryNames;
use crate::io::report::PhotosphereInfo;
use crate::mesh::remap::do_prune_mesh_surface;
use crate::micro::micro::change_model_network_with_adjust_and_extras;
use crate::state::aux_hooks::{
    ResultReason, TerminalOutputTarget, TlimDiagnostics,
};
use crate::state::model::{StarModel, SurfPt};
use crate::state::run_counters::RunCounters;
use crate::state::star_ad::StarAdOrder1;
use crate::state::timing::StarTiming;

/// Net that the ZAMS model is loaded on (`remove_shells.f90:1303`).
const ZAMS_NET: &str = "basic.net";

/// `tau_eff` (`star/private/star_utils.f90:1750-1768`): optical depth at 0-based
/// cell `k` that gives the local pressure as `P_atm` if placed at the surface.
fn eval_tau_eff(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return model.tau[0];
    }
    if model.cgrav[k] <= 0.0 {
        return 0.0;
    }
    let peos = (model.dq[k - 1] * model.peos[k]
        + model.dq[k] * model.peos[k - 1])
        / (model.dq[k - 1] + model.dq[k]);
    let g = model.cgrav[k] * model.m_grav[k] / (model.r[k] * model.r[k]);
    let pextra_factor = model.controls.pextra_factor;
    model.opacity[k]
        * (peos / g
            - pextra_factor * (model.lum[k] / model.m_grav[k])
                / (6.0 * PI * CLIGHT * model.cgrav[k]))
}

/// Mesh-pruning branch of `do_remove_surface`
/// (`star/private/remove_shells.f90:1037-1151`).
fn do_remove_surface_prune(
    model: &mut StarModel,
    surface_k: usize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz_old = model.nz;
    let skip = surface_k - 1;
    if skip < 1 || skip >= nz_old {
        return Ok(());
    }
    if model.tau.len() < nz_old
        || model.cgrav.len() < nz_old
        || model.dq.len() < nz_old
        || model.peos.len() < nz_old
        || model.m_grav.len() < nz_old
        || model.r.len() < nz_old
        || model.opacity.len() < nz_old
        || model.lum.len() < nz_old
        || model.rmid.len() < nz_old
        || model.t.len() < nz_old
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface: model arrays are shorter than nz",
        )));
    }
    if skip + 1 >= nz_old {
        // Upstream indexes `s% L(2 + skip)` = `L(nz_old + 1)` without checking
        // `skip == nz_old - 1` (`star/private/remove_shells.f90:1041,1052`;
        // #169, #1392).
        return Err(StarError::InvalidInput(format!(
            "do_remove_surface: k_remove = {surface_k} == nz ({nz_old}) reads L(nz+1) out of bounds (star/private/remove_shells.f90:1052; #169, #1392)"
        )));
    }

    let tau_surf_new = eval_tau_eff(model, skip);
    let tau_factor_new =
        model.controls.tau_factor * tau_surf_new / model.tau[0];

    let rmid = model.rmid[skip];
    let lmid = 0.5 * (model.lum[skip] + model.lum[skip + 1]);
    let t_surf = model.t[skip];
    // `Tsurf_factor` and `force_Tsurf_factor`
    // (`star/private/remove_shells.f90:1124-1130`).
    let tsurf_factor = if lmid > 0.0 {
        let t_black_body =
            spyres_math::pow(lmid / (PI4 * rmid * rmid * BOLTZ_SIGMA), 0.25);
        t_surf / t_black_body
    } else {
        1.0
    };

    let nz_new = nz_old - skip;
    do_prune_mesh_surface(model, nz_new)?;

    model.with_internal_controls_diff(
        "remove_shells:tsurf_factor:l1130",
        "star/private/remove_shells.f90:1130-1135",
        |c| c.misc.tsurf_factor = tsurf_factor,
    );
    model.aux.step_hist.force_tsurf_factor = tsurf_factor;
    // `star/private/remove_shells.f90:1132-1135`.
    if model.controls.use_momentum_outer_bc {
        model.with_internal_controls_diff(
            "remove_shells:tau_factor:l1133",
            "star/private/remove_shells.f90:1132-1135",
            |c| c.tau_factor = tau_factor_new,
        );
        model.aux.step_hist.force_tau_factor = tau_factor_new;
    }

    model.aux.need_to_setvars = true;
    finish_load_model(model, extras)
}

/// `do_remove_surface_at_cell_k` (`star/private/remove_shells.f90:729-740`),
/// the routine behind `star_remove_surface_at_cell_k`, followed by
/// `do_remove_surface` (`star/private/remove_shells.f90:996-1151`): removes
/// cells outside `k_remove` (1-based; the cell `k_remove` becomes outermost).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on out-of-range/incomplete model arrays
/// or `k_remove == nz` (`#169`, `#1392`) in mesh-pruning mode, when `r_center != 0`
/// in relax-to-cut mode, or propagates errors from [`do_prune_mesh_surface`],
/// `finish_load_model`, or [`do_relax_to_star_cut`].
pub fn remove_surface_at_cell_k(
    model: &mut StarModel,
    k_remove: usize,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    // `if (k <= 1) return` (`star/private/remove_shells.f90:738`), and
    // `surface_k == 1` in `do_remove_surface` (`remove_shells.f90:1012-1015`).
    if k_remove <= 1 {
        return Ok(());
    }
    if !model.job.remove_surface_by_relax_to_star_cut {
        return do_remove_surface_prune(model, k_remove, extras);
    }
    // `remove_shells.f90:1024-1030`: upstream sets `ierr = -1` and stops.
    if model.r_center != 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "remove surface currently requires model with inner boundary at \
             true center of star (star/private/remove_shells.f90:1025-1029)",
        )));
    }
    let (do_jrot, do_entropy, turn_off) = (
        model.job.remove_surface_do_jrot,
        model.job.remove_surface_do_entropy,
        model.job.remove_surface_turn_off_energy_sources_and_sinks,
    );
    do_relax_to_star_cut(
        model, k_remove, do_jrot, do_entropy, turn_off, search_dir, extras,
    )
}

/// The entropy profile that `do_relax_to_star_cut` saves for the entropy
/// relax, `entropy(:) = s% entropy(k_remove:s% nz)*avo*kerg`
/// (`star/private/remove_shells.f90:1253-1255`), for the cells from the
/// 0-based cell `kr` inward (erg g^-1 K^-1, shape `(nz - kr,)`).
///
/// Upstream reads `s% entropy` as `do_report` last left it,
/// `exp(lnS)/(avo*kerg)` in $k_B$ per baryon (`star/private/report.f90:278`;
/// `do_report` runs in `finish_load_model`, `read_model.f90:198`,
/// `set_start_of_step_info`, `evolve.f90:1774`, and at step end,
/// `evolve.f90:721`). Both roundings (`/ (AVO * KERG)` then `* AVO * KERG`)
/// are preserved.
fn saved_entropy_profile(model: &StarModel, kr: usize) -> Vec<f64> {
    model.entropy[kr..model.nz]
        .iter()
        .map(|&s| s * AVO * KERG)
        .collect()
}

/// Scalar and bookkeeping state that lives on `star_info` across
/// `load_zams_model` inside `do_relax_to_star_cut`
/// (`star/private/init.f90:336-387, 485-771`,
/// `star/private/remove_shells.f90:1191-1404`, `star/private/photo_out.f90:70-72`).
struct PreCutCarriedState {
    eos_config: EosConfig,
    kap_config: KapConfig,
    teff: f64,
    photosphere: Option<PhotosphereInfo>,
    surf_pt: SurfPt,
    ln_peos_surf_ad: StarAdOrder1,
    ln_t_surf_ad: StarAdOrder1,
    t_surf: f64,
    p_surf: f64,
    force_tau_factor: f64,
    force_tsurf_factor: f64,
    force_opacity_factor: f64,
    have_initial_energy_integrals: bool,
    total_internal_energy_initial: f64,
    total_gravitational_energy_initial: f64,
    total_radial_kinetic_energy_initial: f64,
    total_rotational_kinetic_energy_initial: f64,
    total_turbulent_energy_initial: f64,
    total_energy_initial: f64,
    step_counters: StepCounters,
    run_counters: RunCounters,
    timing: StarTiming,
    rates_run: spyres_net::RatesRun,
    net_search_dir: Option<std::path::PathBuf>,
    rsp_case_dir: Option<std::path::PathBuf>,
    rsp_log_dir: Option<std::path::PathBuf>,
    history_names: HistoryNames,
    history_data_model_number: i64,
    history_interval_override: Option<usize>,
    terminal_output: Option<TerminalOutputTarget>,
    dt_why_str_binary: Option<String>,
    last_direct_saved_profile_number: Option<usize>,
    need_to_set_history_names_etc: bool,
    need_to_update_history_now: bool,
    need_to_save_profiles_now: bool,
    save_profiles_model_priority: i32,
    recent_log_header: i64,
    just_wrote_terminal_header: bool,
    tau_base: f64,
    init_model_number: isize,
    have_mlt_vc: bool,
    num_solver_setvars: usize,
    solver_call_number: usize,
    diffusion_call_number: usize,
    mesh_call_number: usize,
    mesh_adjust_ie_conservation: f64,
    mesh_adjust_pe_conservation: f64,
    mesh_adjust_ke_conservation: f64,
    mesh_adjust_eturb_conservation: f64,
    total_num_solver_iterations: usize,
    total_num_solver_calls: usize,
    num_retries: usize,
    num_redos: usize,
    num_hydro_merges: usize,
    num_hydro_splits: usize,
    last_solver_iterations: usize,
    burn_max_num_substeps: usize,
    num_diffusion_solver_steps: usize,
    num_diffusion_solver_iters: usize,
    num_rotation_solver_steps: usize,
    why_tlim: usize,
    why_tlim_neg_x: bool,
    tlim_diag: TlimDiagnostics,
    result_reason: ResultReason,
    dt_why_count: Vec<usize>,
    dt_why_retry_count: Vec<usize>,
    time_step_yr: f64,
    timestep_hold: i64,
    model_number_for_last_retry: i64,
    dt_next: f64,
    dt_next_unclipped: f64,
    dt_old: f64,
    dt_limit_ratio: f64,
    dt_limit_ratio_old: f64,
    model_number_old: usize,
    time_old_sec: f64,
    star_age_old: f64,
    mstar_old: f64,
    m_center_old: f64,
    xmstar_old: f64,
    r_center_old: f64,
    l_center_old: f64,
    v_center_old: f64,
    using_revised_max_yr_dt: bool,
    revised_max_yr_dt: f64,
    astero_using_revised_max_yr_dt: bool,
    astero_revised_max_yr_dt: f64,
    using_revised_net_name: bool,
    revised_net_name: String,
    k_below_const_q: usize,
    k_const_mass: usize,
    k_below_just_added: usize,
    adjust_j_q: f64,
    gradt_excess_alpha: f64,
    gradt_excess_alpha_old: f64,
    crystal_core_boundary_mass: f64,
    crystal_core_boundary_mass_old: f64,
    phase_sep_mixing_mass: f64,
    was_in_implicit_wind_limit: bool,
    doing_rlo_wind: bool,
    explicit_mstar_dot: f64,
    super_eddington_wind_mdot: f64,
    surf_lns: f64,
    num_surf_revisions: usize,
    power_h_burn: f64,
    power_he_burn: f64,
    power_z_burn: f64,
    power_photo: f64,
    power_nuc_burn: f64,
    power_h_burn_old: f64,
    power_he_burn_old: f64,
    power_z_burn_old: f64,
    power_photo_old: f64,
    power_nuc_burn_old: f64,
    teff_old: f64,
    l_surf_old: f64,
    l_phot_old: f64,
    mstar_dot_old: f64,
    rotational_mdot_boost_old: f64,
    total_angular_momentum_old: Option<f64>,
    total_energy_old: f64,
    cumulative_energy_error_old: f64,
    surface_cell_specific_total_energy_old: f64,
    ixtra: [i32; 30],
    ixtra_old: [i32; 30],
    xtra: [f64; 30],
    xtra_old: [f64; 30],
    lxtra: [bool; 30],
    lxtra_old: [bool; 30],
}

impl PreCutCarriedState {
    fn capture(model: &StarModel) -> Self {
        let sh = &model.aux.step_hist;
        Self {
            eos_config: *model.eos_config.get(),
            kap_config: model.kap_config.get().clone(),
            teff: model.teff,
            photosphere: model.photosphere,
            surf_pt: model.surf_pt,
            ln_peos_surf_ad: model.ln_peos_surf_ad,
            ln_t_surf_ad: model.ln_t_surf_ad,
            t_surf: model.t_surf,
            p_surf: model.p_surf,
            force_tau_factor: sh.force_tau_factor,
            force_tsurf_factor: sh.force_tsurf_factor,
            force_opacity_factor: sh.force_opacity_factor,
            have_initial_energy_integrals: sh.have_initial_energy_integrals,
            total_internal_energy_initial: sh.total_internal_energy_initial,
            total_gravitational_energy_initial: sh
                .total_gravitational_energy_initial,
            total_radial_kinetic_energy_initial: sh
                .total_radial_kinetic_energy_initial,
            total_rotational_kinetic_energy_initial: sh
                .total_rotational_kinetic_energy_initial,
            total_turbulent_energy_initial: sh.total_turbulent_energy_initial,
            total_energy_initial: sh.total_energy_initial,
            step_counters: StepCounters::take(model),
            run_counters: model.run_counters.clone(),
            timing: model.aux.timing.clone(),
            rates_run: model.rates_run.clone(),
            net_search_dir: model.aux.net_search_dir.clone(),
            rsp_case_dir: model.aux.rsp.case_dir.clone(),
            rsp_log_dir: model.aux.rsp.log_dir.clone(),
            history_names: model.history_names.clone(),
            history_data_model_number: sh.history_data_model_number,
            history_interval_override: sh.history_interval_override,
            terminal_output: sh.terminal_output.clone(),
            dt_why_str_binary: sh.dt_why_str_binary.clone(),
            last_direct_saved_profile_number: sh
                .last_direct_saved_profile_number,
            need_to_set_history_names_etc: model
                .controls
                .output
                .need_to_set_history_names_etc,
            need_to_update_history_now: sh.need_to_update_history_now,
            need_to_save_profiles_now: sh.need_to_save_profiles_now,
            save_profiles_model_priority: sh.save_profiles_model_priority,
            recent_log_header: sh.recent_log_header,
            just_wrote_terminal_header: sh.just_wrote_terminal_header,
            tau_base: model.tau_base,
            init_model_number: model.init_model_number,
            have_mlt_vc: model.aux.have_mlt_vc,
            num_solver_setvars: model.aux.num_solver_setvars,
            solver_call_number: model.solver_call_number,
            diffusion_call_number: model.aux.diffusion_call_number,
            mesh_call_number: model.aux.mesh_call_number,
            mesh_adjust_ie_conservation: model.aux.mesh_adjust_ie_conservation,
            mesh_adjust_pe_conservation: model.aux.mesh_adjust_pe_conservation,
            mesh_adjust_ke_conservation: model.aux.mesh_adjust_ke_conservation,
            mesh_adjust_eturb_conservation: model
                .aux
                .mesh_adjust_eturb_conservation,
            total_num_solver_iterations: model.total_num_solver_iterations,
            total_num_solver_calls: model.total_num_solver_calls,
            num_retries: model.num_retries,
            num_redos: model.num_redos,
            num_hydro_merges: model.aux.num_hydro_merges,
            num_hydro_splits: model.aux.num_hydro_splits,
            last_solver_iterations: sh.last_solver_iterations,
            burn_max_num_substeps: sh.burn_max_num_substeps,
            num_diffusion_solver_steps: sh.num_diffusion_solver_steps,
            num_diffusion_solver_iters: sh.num_diffusion_solver_iters,
            num_rotation_solver_steps: sh.num_rotation_solver_steps,
            why_tlim: model.why_tlim,
            why_tlim_neg_x: model.why_tlim_neg_x,
            tlim_diag: sh.tlim_diag,
            result_reason: sh.result_reason,
            dt_why_count: sh.dt_why_count.clone(),
            dt_why_retry_count: sh.dt_why_retry_count.clone(),
            time_step_yr: model.aux.time_step_yr,
            timestep_hold: sh.timestep_hold,
            model_number_for_last_retry: sh.model_number_for_last_retry,
            dt_next: model.dt_next,
            dt_next_unclipped: sh.dt_next_unclipped,
            dt_old: model.dt_old,
            dt_limit_ratio: model.dt_limit_ratio,
            dt_limit_ratio_old: model.dt_limit_ratio_old,
            model_number_old: model.model_number_old,
            time_old_sec: model.time_old_sec,
            star_age_old: model.star_age_old,
            mstar_old: model.mstar_old,
            m_center_old: model.m_center_old,
            xmstar_old: model.xmstar_old,
            r_center_old: model.r_center_old,
            l_center_old: model.l_center_old,
            v_center_old: model.v_center_old,
            using_revised_max_yr_dt: sh.using_revised_max_yr_dt,
            revised_max_yr_dt: sh.revised_max_yr_dt,
            astero_using_revised_max_yr_dt: sh.astero_using_revised_max_yr_dt,
            astero_revised_max_yr_dt: sh.astero_revised_max_yr_dt,
            using_revised_net_name: sh.using_revised_net_name,
            revised_net_name: sh.revised_net_name.clone(),
            k_below_const_q: model.aux.k_below_const_q,
            k_const_mass: model.aux.k_const_mass,
            k_below_just_added: model.k_below_just_added,
            adjust_j_q: model.adjust_j_q,
            gradt_excess_alpha: model.aux.mixing.gradt_excess_alpha,
            gradt_excess_alpha_old: model.aux.mixing.gradt_excess_alpha_old,
            crystal_core_boundary_mass: model.aux.crystal_core_boundary_mass,
            crystal_core_boundary_mass_old: model
                .aux
                .mixing
                .crystal_core_boundary_mass_old,
            phase_sep_mixing_mass: model.aux.phase_sep_mixing_mass,
            was_in_implicit_wind_limit: sh.was_in_implicit_wind_limit,
            doing_rlo_wind: sh.doing_rlo_wind,
            explicit_mstar_dot: sh.explicit_mstar_dot,
            super_eddington_wind_mdot: sh.super_eddington_wind_mdot,
            surf_lns: model.surf_lns,
            num_surf_revisions: model.num_surf_revisions,
            power_h_burn: sh.power_h_burn,
            power_he_burn: sh.power_he_burn,
            power_z_burn: sh.power_z_burn,
            power_photo: sh.power_photo,
            power_nuc_burn: sh.power_nuc_burn,
            power_h_burn_old: sh.power_h_burn_old,
            power_he_burn_old: sh.power_he_burn_old,
            power_z_burn_old: sh.power_z_burn_old,
            power_photo_old: sh.power_photo_old,
            power_nuc_burn_old: sh.power_nuc_burn_old,
            teff_old: sh.teff_old,
            l_surf_old: sh.l_surf_old,
            l_phot_old: sh.l_phot_old,
            mstar_dot_old: sh.mstar_dot_old,
            rotational_mdot_boost_old: sh.rotational_mdot_boost_old,
            total_angular_momentum_old: sh.total_angular_momentum_old,
            total_energy_old: sh.total_energy_old,
            cumulative_energy_error_old: sh.cumulative_energy_error_old,
            surface_cell_specific_total_energy_old: sh
                .surface_cell_specific_total_energy_old,
            ixtra: sh.ixtra,
            ixtra_old: sh.ixtra_old,
            xtra: sh.xtra,
            xtra_old: sh.xtra_old,
            lxtra: sh.lxtra,
            lxtra_old: sh.lxtra_old,
        }
    }

    fn apply_before_tail(&self, old: &mut StarModel, new: &mut StarModel) {
        // `other_star_info` is nullified only when the star is created
        // (`star/private/init.f90:265`), and `s% prev_mesh_nz = 0` before
        // `load_zams_model` (`star/private/remove_shells.f90:1301`, `#796`).
        new.aux.remesh_omega_storage =
            std::mem::take(&mut old.aux.remesh_omega_storage);
        new.aux.remesh_omega_storage.zero_when_allocate =
            new.controls.mix_wind.zero_when_allocate;
        new.aux.remesh_omega_storage.mark_fresh_load(0, new.nz);
        // Directly-installed `other_*` and binary hooks live on `star_info`
        // across `load_zams_model` (`star/private/init.f90:599-652`).
        carry_extras_hooks(&old.aux, new);
        new.aux
            .tidal_deformation
            .clone_from(&old.aux.tidal_deformation);
        new.aux
            .binary_other_torque
            .clone_from(&old.aux.binary_other_torque);
        new.aux
            .binary_other_torque_implicit
            .clone_from(&old.aux.binary_other_torque_implicit);
        new.aux
            .other_eval_i_rot
            .clone_from(&old.aux.other_eval_i_rot);
        new.aux
            .other_eval_fp_ft
            .clone_from(&old.aux.other_eval_fp_ft);
        new.aux.other_am_mixing.clone_from(&old.aux.other_am_mixing);
        new.aux
            .other_energy_implicit
            .clone_from(&old.aux.other_energy_implicit);
        new.aux
            .other_momentum_implicit
            .clone_from(&old.aux.other_momentum_implicit);
        // The `&controls` namelist variables live in `ctrls_io`, not on `star_info`
        // (`star/private/ctrls_io.f90:600-711`).
        new.controls_namelist = old.controls_namelist.take();

        new.set_initial_eos_kap(
            "stage_1",
            "remove_surface_cut",
            &self.eos_config,
            self.kap_config.clone(),
        );
        // `s% Teff` (`init.f90:708`) and cached `photosphere_*` scalars keep
        // their pre-cut values across `load_zams_model` until `finish_load_model
        // -> do_report -> set_phot_info` (`read_model.f90:198`,
        // `report.f90:327`) recomputes them (or step-1 `do_relax_mass` on the
        // out-of-range ZAMS path).
        new.teff = self.teff;
        new.photosphere = self.photosphere;
        // `T_surf` / `P_surf` (`star/private/init.f90:698-699`) survive
        // `load_zams_model`; copy before `finish_load_model -> do_report ->
        // set_phot_info` reads `T_surf` when `tau_factor < 1`.
        new.surf_pt = self.surf_pt;
        new.ln_peos_surf_ad = self.ln_peos_surf_ad;
        new.ln_t_surf_ad = self.ln_t_surf_ad;
        new.t_surf = self.t_surf;
        new.p_surf = self.p_surf;
        new.tau_base = self.tau_base;
        new.init_model_number = self.init_model_number;
        new.total_num_solver_iterations = self.total_num_solver_iterations;
        new.total_num_solver_calls = self.total_num_solver_calls;
        new.num_retries = self.num_retries;
        new.num_redos = self.num_redos;
        new.rates_run = self.rates_run.clone();
        new.run_counters = self.run_counters.clone();
        new.aux.timing = self.timing.clone();
        new.aux.net_search_dir.clone_from(&self.net_search_dir);
        new.aux.rsp.case_dir.clone_from(&self.rsp_case_dir);
        new.aux.rsp.log_dir.clone_from(&self.rsp_log_dir);
        new.history_names = self.history_names.clone();
        let need_to_set_history_names_etc = self.need_to_set_history_names_etc;
        new.with_internal_controls_diff(
            "remove_shells:pre_cut_carried:history_names",
            "star/private/remove_shells.f90:1200-1205",
            |c| {
                c.output.need_to_set_history_names_etc =
                    need_to_set_history_names_etc;
            },
        );
        new.aux.num_solver_setvars = self.num_solver_setvars;
        new.solver_call_number = self.solver_call_number;
        new.aux.diffusion_call_number = self.diffusion_call_number;
        new.aux.mesh_call_number = self.mesh_call_number;
        new.aux.mesh_adjust_ie_conservation = self.mesh_adjust_ie_conservation;
        new.aux.mesh_adjust_pe_conservation = self.mesh_adjust_pe_conservation;
        new.aux.mesh_adjust_ke_conservation = self.mesh_adjust_ke_conservation;
        new.aux.mesh_adjust_eturb_conservation =
            self.mesh_adjust_eturb_conservation;
        new.aux.num_hydro_merges = self.num_hydro_merges;
        new.aux.num_hydro_splits = self.num_hydro_splits;
        new.why_tlim = self.why_tlim;
        new.why_tlim_neg_x = self.why_tlim_neg_x;
        new.aux.time_step_yr = self.time_step_yr;
        new.dt_old = self.dt_old;
        new.dt_limit_ratio = self.dt_limit_ratio;
        new.dt_limit_ratio_old = self.dt_limit_ratio_old;
        new.model_number_old = self.model_number_old;
        new.time_old_sec = self.time_old_sec;
        new.star_age_old = self.star_age_old;
        new.mstar_old = self.mstar_old;
        new.m_center_old = self.m_center_old;
        new.xmstar_old = self.xmstar_old;
        new.r_center_old = self.r_center_old;
        new.l_center_old = self.l_center_old;
        new.v_center_old = self.v_center_old;
        new.aux.k_below_const_q = self.k_below_const_q;
        new.aux.k_const_mass = self.k_const_mass;
        new.k_below_just_added = self.k_below_just_added;
        new.adjust_j_q = self.adjust_j_q;
        new.aux.mixing.gradt_excess_alpha = self.gradt_excess_alpha;
        new.aux.mixing.gradt_excess_alpha_old = self.gradt_excess_alpha_old;
        new.aux.crystal_core_boundary_mass = self.crystal_core_boundary_mass;
        new.aux.mixing.crystal_core_boundary_mass_old =
            self.crystal_core_boundary_mass_old;
        new.aux.phase_sep_mixing_mass = self.phase_sep_mixing_mass;
        new.surf_lns = self.surf_lns;
        new.num_surf_revisions = self.num_surf_revisions;

        self.step_counters.put(new);
        let sh = &mut new.aux.step_hist;
        sh.force_tau_factor = self.force_tau_factor;
        sh.force_tsurf_factor = self.force_tsurf_factor;
        sh.force_opacity_factor = self.force_opacity_factor;
        sh.have_initial_energy_integrals = self.have_initial_energy_integrals;
        sh.total_internal_energy_initial = self.total_internal_energy_initial;
        sh.total_gravitational_energy_initial =
            self.total_gravitational_energy_initial;
        sh.total_radial_kinetic_energy_initial =
            self.total_radial_kinetic_energy_initial;
        sh.total_rotational_kinetic_energy_initial =
            self.total_rotational_kinetic_energy_initial;
        sh.total_turbulent_energy_initial = self.total_turbulent_energy_initial;
        sh.total_energy_initial = self.total_energy_initial;
        sh.history_data_model_number = self.history_data_model_number;
        sh.history_interval_override = self.history_interval_override;
        sh.terminal_output.clone_from(&self.terminal_output);
        sh.dt_why_str_binary.clone_from(&self.dt_why_str_binary);
        sh.last_direct_saved_profile_number =
            self.last_direct_saved_profile_number;
        sh.need_to_update_history_now = self.need_to_update_history_now;
        sh.need_to_save_profiles_now = self.need_to_save_profiles_now;
        sh.save_profiles_model_priority = self.save_profiles_model_priority;
        sh.recent_log_header = self.recent_log_header;
        sh.just_wrote_terminal_header = self.just_wrote_terminal_header;
        sh.last_solver_iterations = self.last_solver_iterations;
        sh.burn_max_num_substeps = self.burn_max_num_substeps;
        sh.num_diffusion_solver_steps = self.num_diffusion_solver_steps;
        sh.num_diffusion_solver_iters = self.num_diffusion_solver_iters;
        sh.num_rotation_solver_steps = self.num_rotation_solver_steps;
        sh.tlim_diag = self.tlim_diag;
        sh.result_reason = self.result_reason;
        sh.dt_why_count.clone_from(&self.dt_why_count);
        sh.dt_why_retry_count.clone_from(&self.dt_why_retry_count);
        sh.timestep_hold = self.timestep_hold;
        sh.model_number_for_last_retry = self.model_number_for_last_retry;
        sh.dt_next_unclipped = self.dt_next_unclipped;
        sh.using_revised_max_yr_dt = self.using_revised_max_yr_dt;
        sh.revised_max_yr_dt = self.revised_max_yr_dt;
        sh.astero_using_revised_max_yr_dt = self.astero_using_revised_max_yr_dt;
        sh.astero_revised_max_yr_dt = self.astero_revised_max_yr_dt;
        sh.using_revised_net_name = self.using_revised_net_name;
        sh.revised_net_name.clone_from(&self.revised_net_name);
        sh.was_in_implicit_wind_limit = self.was_in_implicit_wind_limit;
        sh.doing_rlo_wind = self.doing_rlo_wind;
        sh.explicit_mstar_dot = self.explicit_mstar_dot;
        sh.super_eddington_wind_mdot = self.super_eddington_wind_mdot;
        sh.power_h_burn = self.power_h_burn;
        sh.power_he_burn = self.power_he_burn;
        sh.power_z_burn = self.power_z_burn;
        sh.power_photo = self.power_photo;
        sh.power_nuc_burn = self.power_nuc_burn;
        sh.power_h_burn_old = self.power_h_burn_old;
        sh.power_he_burn_old = self.power_he_burn_old;
        sh.power_z_burn_old = self.power_z_burn_old;
        sh.power_photo_old = self.power_photo_old;
        sh.power_nuc_burn_old = self.power_nuc_burn_old;
        sh.teff_old = self.teff_old;
        sh.l_surf_old = self.l_surf_old;
        sh.l_phot_old = self.l_phot_old;
        sh.mstar_dot_old = self.mstar_dot_old;
        sh.rotational_mdot_boost_old = self.rotational_mdot_boost_old;
        sh.total_angular_momentum_old = self.total_angular_momentum_old;
        sh.total_energy_old = self.total_energy_old;
        sh.cumulative_energy_error_old = self.cumulative_energy_error_old;
        sh.surface_cell_specific_total_energy_old =
            self.surface_cell_specific_total_energy_old;
        sh.ixtra = self.ixtra;
        sh.ixtra_old = self.ixtra_old;
        sh.xtra = self.xtra;
        sh.xtra_old = self.xtra_old;
        sh.lxtra = self.lxtra;
        sh.lxtra_old = self.lxtra_old;
    }

    /// Re-applies pre-cut `*_old` and init fields that
    /// [`prepare_new_model_for_relax`] (`init/load_model.rs:279,301`) overwrote
    /// before `do_relax_composition`'s `save_stuff`/`restore_stuff`
    /// (`star/private/relax.f90:4224-4225, 4281-4282`).
    fn restore_after_prepare(&self, model: &mut StarModel) {
        model.init_model_number = self.init_model_number;
        model.aux.have_mlt_vc = self.have_mlt_vc;
        model.dt_old = self.dt_old;
        model.model_number_old = self.model_number_old;
        model.time_old_sec = self.time_old_sec;
        model.star_age_old = self.star_age_old;
        model.mstar_old = self.mstar_old;
        model.m_center_old = self.m_center_old;
        model.xmstar_old = self.xmstar_old;
        model.r_center_old = self.r_center_old;
        model.l_center_old = self.l_center_old;
        model.v_center_old = self.v_center_old;
        model.dt_limit_ratio_old = self.dt_limit_ratio_old;
        model.aux.mixing.gradt_excess_alpha_old = self.gradt_excess_alpha_old;
        model.aux.mixing.crystal_core_boundary_mass_old =
            self.crystal_core_boundary_mass_old;
        let sh = &mut model.aux.step_hist;
        sh.teff_old = self.teff_old;
        sh.l_surf_old = self.l_surf_old;
        sh.l_phot_old = self.l_phot_old;
        sh.mstar_dot_old = self.mstar_dot_old;
        sh.rotational_mdot_boost_old = self.rotational_mdot_boost_old;
        sh.power_h_burn_old = self.power_h_burn_old;
        sh.power_he_burn_old = self.power_he_burn_old;
        sh.power_z_burn_old = self.power_z_burn_old;
        sh.power_photo_old = self.power_photo_old;
        sh.power_nuc_burn_old = self.power_nuc_burn_old;
        sh.total_energy_old = self.total_energy_old;
        sh.cumulative_energy_error_old = self.cumulative_energy_error_old;
        sh.surface_cell_specific_total_energy_old =
            self.surface_cell_specific_total_energy_old;
        sh.total_angular_momentum_old = self.total_angular_momentum_old;
        sh.ixtra_old = self.ixtra_old;
        sh.xtra_old = self.xtra_old;
        sh.lxtra_old = self.lxtra_old;
    }
}

/// `do_relax_to_star_cut` (`star/private/remove_shells.f90:1156-1404`):
/// relaxes `model` to a model whose outermost cell is the current cell
/// `k_remove` (1-based), keeping the composition and, with `do_entropy`, the
/// entropy of the cells that remain.
///
/// `turn_off_energy_sources_and_sinks` zeroes `non_nuc_neu_factor` and
/// `eps_nuc_factor` and zeros `num_trace_history_values` during the relaxes
/// (`remove_shells.f90:1321`, restored at `:1388`), while preserving
/// `need_to_set_history_names_etc` and `need_to_update_history_now` across the
/// ZAMS reload. The ZAMS model is built fresh rather than reloaded into the
/// old arrays, so state that upstream leaves in place (`dt_next`, the solver
/// counters, the energy error and heating sums) is carried over by hand.
/// `star_age` is not carried over:
/// the load's `finish_load_model` derives it from `time = 0` and
/// `model_number = 0` (`do_report`, `star/private/report.f90:215-223`), each
/// relax restores the value it found (`restore_stuff`,
/// `star/private/relax.f90:4245`), and only `time` is restored at the end
/// (`remove_shells.f90:1386`), so `star_age` is `0` until the next
/// `do_report`.
///
/// As upstream, the velocity flags are restored afterwards, and `v` and `u`
/// restart at zero (`remove_shells.f90:1373-1382`). `RTI_flag` is not
/// restored (#533). Rotation comes back only with `do_jrot`, which relaxes
/// `j_rot` to the saved profile with `do_relax_angular_momentum` after the
/// composition relax (`:1327-1342`); without it the model stays
/// non-rotating (`:1277-1280`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `k_remove` is outside `1..=nz`
/// (upstream would index outside the arrays), and the errors of the ZAMS
/// load, the net change and the relaxes.
pub fn do_relax_to_star_cut(
    model: &mut StarModel,
    k_remove: usize,
    do_jrot: bool,
    do_entropy: bool,
    turn_off_energy_sources_and_sinks: bool,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if k_remove < 1 || k_remove > nz {
        return Err(StarError::InvalidInput(format!(
            "do_relax_to_star_cut: k_remove = {k_remove} is outside 1..={nz} \
             (star/private/remove_shells.f90:1206-1222)"
        )));
    }
    // `rotation_flag = do_jrot .and. s% rotation_flag` (`remove_shells.f90:1210-1214`).
    let rotation_flag = do_jrot && model.controls.rotation_flag;
    let tap = crate::io::phase_tap::RelaxScope::enter("star_cut", model);
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_pre", model);
    let kr = k_remove - 1;
    let species = model.species;
    let num_pts = nz - kr;

    // `remove_shells.f90:1191-1205`.
    let eps_nuc_factor = model.controls.eps_nuc_factor;
    let non_nuc_neu_factor = model.controls.non_nuc_neu_factor;
    let net_name = model.job.net_name.clone();
    let num_trace_history_values =
        model.controls.output.num_trace_history_values;
    let time = model.time_sec;
    let model_number = model.model_number;
    let cumulative_energy_error = model.aux.cumulative_energy_error;
    let cumulative_extra_heating = model.aux.step_hist.cumulative_extra_heating;
    let carried = PreCutCarriedState::capture(model);

    // Cell-centered exterior mass fraction of the remaining mass
    // (`remove_shells.f90:1218-1222`).
    let q_cut = model.q[kr];
    let mut xq = Vec::with_capacity(num_pts);
    xq.push(model.dq[kr] / 2.0 / q_cut);
    for j in 1..num_pts {
        xq.push(
            xq[j - 1] + (model.dq[kr + j] + model.dq[kr + j - 1]) / q_cut / 2.0,
        );
    }
    // `xa(:,:) = s% xa(:,k_remove:s% nz)` (`remove_shells.f90:1248`).
    let xa = model.xa[kr * species..nz * species].to_vec();
    let entropy = saved_entropy_profile(model, kr);
    // `j_rot(:) = s% j_rot(k_remove:s% nz)` (`remove_shells.f90:1249-1251`).
    let j_rot = rotation_flag.then(|| model.j_rot[kr..nz].to_vec());
    let profile = CompositionProfile {
        num_pts,
        species,
        xq: xq.clone(),
        xa,
    };
    // Built before the model is touched so that a bad profile leaves it as
    // it was (`interp_pm` errors, `relax.f90:803-804`).
    let entropy_target = if do_entropy {
        Some(RelaxEntropyTarget::new(&xq, &entropy)?)
    } else {
        None
    };

    // The ZAMS model of the mass inside the cut, with the velocity,
    // rotation and RTI flags off (`remove_shells.f90:1257-1281`). `v_flag`
    // and `u_flag` come back below.
    let v_flag = model.controls.v_flag;
    let u_flag = model.controls.u_flag;
    let photo_interval = model.controls.output.photo_interval;
    let initial = (
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
    );
    let mut controls = (*model.controls).clone();
    controls.v_flag = false;
    controls.u_flag = false;
    // Upstream saves `RTI_flag` but never restores it (#533).
    controls.rti_flag = false;
    controls.rotation_flag = false;
    // `set_rotation_flag(id, .false., ierr)` also turns `w_div_wc_flag` and
    // `j_rot_flag` off (`star/private/set_flags.f90:766-772`), and
    // `set_flags_rotation_flag_on` (`:913`) restores `w_div_wc_flag` when
    // `use_w_div_wc_flag_with_rotation` is set (`star/private/set_flags.f90:775-783`;
    // default `.false.`). The ZAMS model is built without the `w_div_wc`
    // variable and the run goes on without it. The call runs only
    // `if (s% rotation_flag)` (`remove_shells.f90:1278-1279`), so a model
    // already without rotation keeps its `w_div_wc_flag`.
    if model.controls.rotation_flag {
        controls.w_div_wc_flag = false;
    }
    controls.output.photo_interval = 10_000_000;
    controls.initial_z = 0.02;
    controls.initial_y = 0.28;
    controls.initial_mass = model.m[kr] / M_SUN;
    let mut job = (*model.job).clone();
    job.net_name = String::from(ZAMS_NET);
    // `load_zams_model` runs `get_zams_model` (`remove_shells.f90:1166,
    // 1306`; `init.f90:818-824, 1009-1013`). A cut mass outside the catalog
    // is loaded at the edge mass and relaxed to the cut mass below
    // (`init_model.f90:118-127`).
    let cut_mass = model.m[kr] / M_SUN;
    let (mut new, in_range) = load_zams_model_from_catalog_in_range(
        ZamsCatalog::builtin(),
        controls,
        job,
    )?;

    // State that upstream keeps in `s` across `load_zams_model`.
    carried.apply_before_tail(model, &mut new);
    // `s% model_number = 0` and `s% time = 0` for the relaxes
    // (`remove_shells.f90:1203-1205`).
    new.model_number = 0;
    new.time_sec = 0.0;
    new.dt = 0.0;
    if in_range {
        // `dt_next` stays unless it is not positive
        // (`init.f90:1014-1016`).
        if carried.dt_next > 0.0 {
            new.dt_next = carried.dt_next;
        }
    } else {
        // `get_zams_model` relaxes the edge-mass model to the cut mass
        // inside `load_zams_model`, before the net change below
        // (`init_model.f90:118-127`).
        crate::init::zams::relax_out_of_range_zams_mass(
            &mut new, cut_mass, extras,
        )?;
        if new.dt_next <= 0.0 {
            // `init.f90:1014-1016`.
            new.dt_next =
                crate::init::zams::yrs_for_init_timestep(cut_mass) * SECYER;
        }
    }
    // The rest of `model_builder` for the `basic.net` ZAMS model, before the
    // net change (`remove_shells.f90:1306-1309`): `extra_heat` cleared,
    // `finish_load_model`, the `max_years_for_timestep` cap on `dt_next`,
    // `set_phase_of_evolution` and the total-energy integrals
    // (`init.f90:1042-1075`), with `num_trace_history_values = 0` meanwhile
    // (`init.f90:915-916, 1121`).
    crate::init::job_init::run_model_builder_tail(
        &mut new, false, false, extras,
    )?;
    *model = new;

    // `change_net(id, .true., net_name)` (`remove_shells.f90:1309-1311`).
    change_model_network_with_adjust_and_extras(
        model, &net_name, search_dir, true, extras,
    )?;
    // `change_net` only sets `need_to_setvars` (`adjust_xyz.f90`
    // `do_composition_fixup`); `SPYRES` sets the variables on the new net
    // here, before `do_relax_composition`.
    prepare_new_model_for_relax(model, extras)?;
    // Restore pre-cut `init_model_number`, `have_mlt_vc`, and `*_old` fields
    // that `prepare_new_model_for_relax` overwrote (`init/load_model.rs:279,301`).
    carried.restore_after_prepare(model);
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_zams_net", model);

    model.with_internal_controls_diff(
        "remove_shells:do_relax_to_star_cut:pre_relax",
        "star/private/remove_shells.f90:1318-1325",
        |c| {
            if turn_off_energy_sources_and_sinks {
                c.non_nuc_neu_factor = 0.0;
                c.eps_nuc_factor = 0.0;
            }
            c.output.num_trace_history_values = 0;
        },
    );
    do_relax_composition(
        model,
        model.job.num_steps_to_relax_composition,
        &profile,
        extras,
    )?;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_comp", model);
    // Rotation back on, then relax `j_rot` to the saved profile
    // (`remove_shells.f90:1327-1342`).
    if let Some(j_rot) = j_rot {
        crate::controls::job_rotation::set_flags_rotation_flag_on(model);
        crate::hydro::rotation::set_rotation_info(model, false);
        crate::rotation::mix_info::set_rotation_mixing_info(model)?;
        let job = &model.job;
        let config = crate::init::relax_mass_comp::RelaxAngularMomentumConfig {
            timescale_for_relax_angular_momentum: job
                .timescale_for_relax_angular_momentum,
            max_dt_for_relax_angular_momentum: job
                .max_dt_for_relax_angular_momentum,
            num_timescales_for_relax_angular_momentum: job
                .num_timescales_for_relax_angular_momentum,
            constant_omega_center: job
                .relax_angular_momentum_constant_omega_center,
        };
        let max_steps = job.max_steps_to_relax_angular_momentum;
        crate::init::relax_mass_comp::do_relax_angular_momentum(
            model, max_steps, &j_rot, &xq, config, extras,
        )?;
        crate::io::phase_tap::relax_sub_kind(
            "star_cut",
            "cut_post_jrot",
            model,
        );
    }
    if let Some(target) = entropy_target {
        let max_steps = model.job.max_steps_to_relax_entropy;
        do_relax_entropy(model, max_steps, target, extras)?;
        crate::io::phase_tap::relax_sub_kind(
            "star_cut",
            "cut_post_entropy",
            model,
        );
    }

    // `s% generations = 1`, then the velocity flags come back with zero
    // velocities (`set_v_flag`, `set_u_flag`; `remove_shells.f90:1373-1382`).
    model.generations = 1;
    let nz_new = model.nz;
    if v_flag {
        model.v = vec![0.0; nz_new];
        model.v_start = vec![0.0; nz_new];
        model.v_center = 0.0;
    }
    if u_flag {
        model.u = vec![0.0; nz_new];
        model.u_start = vec![0.0; nz_new];
    }
    model.with_internal_controls_diff(
        "remove_shells:do_relax_to_star_cut:post_restore",
        "star/private/remove_shells.f90:1373-1402",
        |c| {
            if v_flag {
                c.v_flag = true;
            }
            if u_flag {
                c.u_flag = true;
            }
            c.output.num_trace_history_values = num_trace_history_values;
            c.non_nuc_neu_factor = non_nuc_neu_factor;
            c.eps_nuc_factor = eps_nuc_factor;
            (c.initial_z, c.initial_y, c.initial_mass) = initial;
            c.output.photo_interval = photo_interval;
        },
    );
    model.layout = crate::controls::VarLayout::from_controls(
        model.species,
        &model.controls,
    );

    // `remove_shells.f90:1384-1402`.
    model.doing_first_model_of_run = false;
    model.time_sec = time;
    model.model_number = model_number;
    model.aux.cumulative_energy_error = cumulative_energy_error;
    model.aux.step_hist.cumulative_extra_heating = cumulative_extra_heating;
    model.aux.need_to_setvars = true;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_restore", model);
    tap.exit(model);
    Ok(())
}

#[cfg(test)]
#[path = "../unit_tests/inline/mesh_remove_surface_cut.rs"]
mod tests;
