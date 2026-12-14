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

use crate::controls::StarError;
use crate::init::load_model::{finish_load_model, prepare_new_model_for_relax};
use crate::init::relax_comp::CompositionProfile;
use crate::init::relax_entropy::{do_relax_entropy, RelaxEntropyTarget};
use crate::init::relax_mass_comp::do_relax_composition;
use crate::init::zams::{load_zams_model_from_catalog_in_range, ZamsCatalog};
use crate::inlist::runner::StarExtras;
use crate::mesh::remap::do_prune_mesh_surface;
use crate::micro::micro::change_model_network_with_adjust;
use crate::state::model::StarModel;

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

    model.controls.misc.tsurf_factor = tsurf_factor;
    model.aux.step_hist.force_tsurf_factor = tsurf_factor;
    // `star/private/remove_shells.f90:1132-1135`.
    if model.controls.use_momentum_outer_bc {
        model.controls.tau_factor = tau_factor_new;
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
    let need_to_set_history_names_etc =
        model.controls.output.need_to_set_history_names_etc;
    let need_to_update_history_now =
        model.aux.step_hist.need_to_update_history_now;
    let time = model.time_sec;
    let model_number = model.model_number;
    let cumulative_energy_error = model.aux.cumulative_energy_error;
    let cumulative_extra_heating = model.aux.step_hist.cumulative_extra_heating;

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
    let have_mlt_vc = model.aux.have_mlt_vc;
    let photo_interval = model.controls.output.photo_interval;
    let initial = (
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
    );
    let mut controls = model.controls.clone();
    controls.v_flag = false;
    controls.u_flag = false;
    // Upstream saves `RTI_flag` but never restores it (#533).
    controls.rti_flag = false;
    controls.rotation_flag = false;
    // `set_rotation_flag(id, .false., ierr)` also turns `w_div_wc_flag` and
    // `j_rot_flag` off (`star/private/set_flags.f90:766-772`), and the
    // `set_rotation_flag(id, .true., ierr)` after the composition relax turns
    // them back on only with `use_w_div_wc_flag_with_rotation` (`:775-783`,
    // not ported, #505; default `.false.`). The ZAMS model is built without
    // the `w_div_wc` variable and the run goes on without it. The call runs
    // only `if (s% rotation_flag)` (`remove_shells.f90:1278-1279`), so a model
    // already without rotation keeps its `w_div_wc_flag`.
    if model.controls.rotation_flag {
        controls.w_div_wc_flag = false;
    }
    controls.output.photo_interval = 10_000_000;
    controls.initial_z = 0.02;
    controls.initial_y = 0.28;
    controls.initial_mass = model.m[kr] / M_SUN;
    let mut job = model.job.clone();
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
    // `other_star_info` is nullified only when the star is created
    // (`star/private/init.f90:265`); `load_zams_model` allocates new,
    // uninitialised arrays for `s` and leaves it alone, so the next remesh
    // still receives the storage the last remesh before the cut kept
    // (`adjust_mesh.f90:302-319`, `#796`). `s% prev_mesh_nz = 0`
    // just before the load (`star/private/remove_shells.f90:1301`), so the
    // new storage has ZAMS `nz + nz_alloc_extra` faces
    // (`init_model.f90:102-103`, `alloc.f90:486-489`).
    new.aux.remesh_omega_storage =
        std::mem::take(&mut model.aux.remesh_omega_storage);
    new.aux.remesh_omega_storage.zero_when_allocate =
        new.controls.mix_wind.zero_when_allocate;
    new.aux.remesh_omega_storage.mark_fresh_load(0, new.nz);
    // `s% gradT_excess_alpha` and `s% gradT_excess_alpha_old` are set to 0
    // only when the star is allocated (`star/private/init.f90:701-702`, in
    // `set_starting_star_data` from `alloc_star_data`), so they keep the
    // values of the last step before the cut; the first relax step's
    // `set_vars_if_needed` reads the old alpha before `set_gradT_excess_alpha`
    // sets a new one (`star/private/evolve.f90:1769, 1791`).
    new.aux.mixing.gradt_excess_alpha = model.aux.mixing.gradt_excess_alpha;
    new.aux.mixing.gradt_excess_alpha_old =
        model.aux.mixing.gradt_excess_alpha_old;
    new.eos_config = model.eos_config;
    new.kap_config = model.kap_config.clone();
    new.star_age_old = model.star_age_old;
    // The `&controls` namelist variables live in `ctrls_io`, not in the
    // star, so a load leaves them as the last read set them
    // (`star/private/ctrls_io.f90:600-711`).
    new.controls_namelist = model.controls_namelist.take();
    // Run-wide step counters live on `star_info` and are not cleared by
    // `load_zams_model` (`remove_shells.f90:1306`, `evolve.rs:3674-3707`).
    crate::evolve::evolve::StepCounters::take(model).put(&mut new);
    // User `ixtra`/`xtra`/`lxtra` scratch arrays also live on `star_info`
    // (`star_data_step_work.inc:956-958`) and survive `load_zams_model`.
    new.aux.step_hist.ixtra = model.aux.step_hist.ixtra;
    new.aux.step_hist.ixtra_old = model.aux.step_hist.ixtra_old;
    new.aux.step_hist.xtra = model.aux.step_hist.xtra;
    new.aux.step_hist.xtra_old = model.aux.step_hist.xtra_old;
    new.aux.step_hist.lxtra = model.aux.step_hist.lxtra;
    new.aux.step_hist.lxtra_old = model.aux.step_hist.lxtra_old;
    new.total_num_solver_iterations = model.total_num_solver_iterations;
    new.total_num_solver_calls = model.total_num_solver_calls;
    // `num_retries` is zeroed only when the star is allocated
    // (`set_starting_star_data`, `star/private/init.f90:500, 739`), not by
    // `load_zams_model`, so the run's count carries across the cut.
    new.num_retries = model.num_retries;
    // The run counters are zeroed with `num_retries`
    // (`star/private/init.f90:489-499`).
    new.run_counters = model.run_counters.clone();
    // `s% have_initial_energy_integrals` and `total_*_initial` are initialized
    // only in `alloc_star_data` (`star/private/init.f90:361`), not by
    // `load_zams_model`, so upstream preserves the captured initial total energy
    // across `do_relax_to_star_cut` (`star/private/evolve.f90:441-452`, #867;
    // component `total_*_initial` breakdowns are not yet stored separately).
    new.aux.step_hist.have_initial_energy_integrals =
        model.aux.step_hist.have_initial_energy_integrals;
    new.aux.step_hist.total_energy_initial =
        model.aux.step_hist.total_energy_initial;
    // Counters and atmosphere base initialized in `alloc_star_data` /
    // `set_starting_star_data` (`star/private/init.f90:341, 364, 501-508,
    // 741-747`) also survive `load_zams_model` (#856).
    let init_model_number = model.init_model_number;
    new.tau_base = model.tau_base;
    new.init_model_number = init_model_number;
    new.aux.num_solver_setvars = model.aux.num_solver_setvars;
    new.solver_call_number = model.solver_call_number;
    new.aux.diffusion_call_number = model.aux.diffusion_call_number;
    new.why_tlim = model.why_tlim;
    new.aux
        .step_hist
        .dt_why_count
        .clone_from(&model.aux.step_hist.dt_why_count);
    new.aux
        .step_hist
        .dt_why_retry_count
        .clone_from(&model.aux.step_hist.dt_why_retry_count);
    new.aux.step_hist.recent_log_header = model.aux.step_hist.recent_log_header;
    new.aux.time_step_yr = model.aux.time_step_yr;
    new.aux.mesh_call_number = model.aux.mesh_call_number;
    new.aux.step_hist.timestep_hold = model.aux.step_hist.timestep_hold;
    new.aux.step_hist.model_number_for_last_retry =
        model.aux.step_hist.model_number_for_last_retry;
    new.aux.num_hydro_merges = model.aux.num_hydro_merges;
    new.aux.num_hydro_splits = model.aux.num_hydro_splits;
    // `s% model_number = 0` and `s% time = 0` for the relaxes
    // (`remove_shells.f90:1203-1205`); `load_zams_model` leaves the
    // existing `need_to_set_history_names_etc` / `need_to_update_history_now`
    // flags in place (`remove_shells.f90:1306`).
    new.controls.output.need_to_set_history_names_etc =
        need_to_set_history_names_etc;
    new.aux.step_hist.need_to_update_history_now = need_to_update_history_now;
    new.model_number = 0;
    new.time_sec = 0.0;
    new.dt = 0.0;
    if in_range {
        // `dt_next` stays unless it is not positive
        // (`init.f90:1014-1016`).
        if model.dt_next > 0.0 {
            new.dt_next = model.dt_next;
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
    change_model_network_with_adjust(model, &net_name, search_dir, true)?;
    // `change_net` only sets `need_to_setvars` (`adjust_xyz.f90`
    // `do_composition_fixup`); `SPYRES` sets the variables on the new net
    // here, before `do_relax_composition`.
    prepare_new_model_for_relax(model, extras)?;
    // `prepare_new_model_for_relax` (`init/load_model.rs:279`) resets
    // `init_model_number` to the pre-restore placeholder (`0`). MESA's
    // `star_remove_surface_at_cell_k` preserves the pre-cut value
    // (`remove_shells.f90:1306`).
    model.init_model_number = init_model_number;
    model.aux.have_mlt_vc = have_mlt_vc;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_zams_net", model);

    if turn_off_energy_sources_and_sinks {
        model.controls.non_nuc_neu_factor = 0.0;
        model.controls.eps_nuc_factor = 0.0;
    }

    model.controls.output.num_trace_history_values = 0;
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
        model.controls.v_flag = true;
        model.v = vec![0.0; nz_new];
        model.v_start = vec![0.0; nz_new];
        model.v_center = 0.0;
    }
    if u_flag {
        model.controls.u_flag = true;
        model.u = vec![0.0; nz_new];
        model.u_start = vec![0.0; nz_new];
    }
    model.layout = crate::controls::VarLayout::from_controls(
        model.species,
        &model.controls,
    );

    // `remove_shells.f90:1384-1402`.
    model.doing_first_model_of_run = false;
    model.time_sec = time;
    model.model_number = model_number;
    model.controls.output.num_trace_history_values = num_trace_history_values;
    model.aux.cumulative_energy_error = cumulative_energy_error;
    model.aux.step_hist.cumulative_extra_heating = cumulative_extra_heating;
    model.controls.non_nuc_neu_factor = non_nuc_neu_factor;
    model.controls.eps_nuc_factor = eps_nuc_factor;
    (
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
    ) = initial;
    model.controls.output.photo_interval = photo_interval;
    model.aux.need_to_setvars = true;
    crate::io::phase_tap::relax_sub_kind("star_cut", "cut_post_restore", model);
    tap.exit(model);
    Ok(())
}

#[cfg(test)]
#[path = "../unit_tests/inline/mesh_remove_surface_cut.rs"]
mod tests;
