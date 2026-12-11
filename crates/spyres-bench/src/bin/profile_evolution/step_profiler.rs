// SPDX-License-Identifier: GPL-3.0-or-later
//! Real-evolution trajectory timer, warmup harness, and `#150` micro-probe
//! measurements (`#168`).

use std::collections::BTreeSet;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use spyres_math::{math_init, numerics_mode};
use spyres_mtx::{solve_block_tridiag_bcyclic, solve_block_tridiagonal};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::evolve::struct_burn_mix::op_split_burn_zones;
use spyres_star::evolve::timestep_limits::timestep_controller;
use spyres_star::hydro::eps_grav::eval_eps_grav;
use spyres_star::hydro::eqns::{assemble_henyey_system, HenyeySystem};
use spyres_star::hydro::vars::{
    do_brunt_b, do_brunt_n2, eval_surf_bc, set_hydro_vars, set_mlt_vars,
};
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::rn_parser::{parse_rn_stages, RnStage};
use spyres_star::init::zams::load_zams_model;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{
    run_inlist_stage_with_logs, StarLogsOptions,
};
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::io::model_io::{
    compute_photo_checksum, write_mod_string, write_photo_bytes,
};
use spyres_star::mesh::adjust::{plan_mesh, remap_onto_dq, MeshFunctionConfig};
use spyres_star::micro::micro::{
    do_eos, do_kap, do_net, do_neu, resolve_model_net, set_basic_vars,
};
use spyres_star::solver::henyey::{
    compute_corr_coeff, compute_model_correction_norms, compute_residual_norms,
};
use spyres_star::state::model::StarModel;
use spyres_star::state::primary_state::PrimaryStateBuffer;
use spyres_star::{
    eval_total_energy_integrals, update_step_energy_conservation,
};

use crate::json_fmt::{current_rss_kib, peak_rss_kib, StagedCaseGuard};
use crate::phase_breakdown::{CaseProfileRecord, ProfileExtras};

/// Warms up `spyres-math`, `HelmTable`, `KapTables`, and `basic.net` static
/// tables so cold-start disk `mmap` and spline loads are isolated from
/// steady-state per-step timings.
pub fn warmup_static_tables() -> Result<f64, String> {
    let t0 = Instant::now();
    math_init();
    let ctrl = StarControls {
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .map_err(|e| format!("warmup load_zams_model failed: {e}"))?;
    set_hydro_vars(&mut model, false, false)
        .map_err(|e| format!("warmup set_hydro_vars failed: {e}"))?;
    Ok(t0.elapsed().as_secs_f64())
}
pub(super) struct StepKernelSample {
    pub(super) eos_sec: f64,
    pub(super) kap_sec: f64,
    pub(super) neu_sec: f64,
    pub(super) net_jac_sec: f64,
    pub(super) turb_sec: f64,
    pub(super) cache_hit_copy_sec: f64,
    pub(super) assembly_sec: f64,
    pub(super) block_solve_sec: f64,
    pub(super) remesh_plan_sec: f64,
    pub(super) remesh_remap_sec: f64,
    pub(super) star_clone_sec: f64,
    pub(super) primary_buf_sec: f64,
    pub(super) step_bookkeeping_sec: f64,
}

pub(super) fn measure_step_kernels_on_probe(
    model: &StarModel,
    do_remesh: bool,
    did_remap: bool,
) -> Result<StepKernelSample, StarError> {
    let t_clone0 = Instant::now();
    let mut probe = black_box(model.clone());
    let star_clone_sec = t_clone0.elapsed().as_secs_f64();

    let t_pbuf0 = Instant::now();
    let pbuf = black_box(PrimaryStateBuffer::from_model(&probe));
    let primary_buf_sec = t_pbuf0.elapsed().as_secs_f64();
    black_box(&pbuf);

    let net_info = resolve_model_net(&probe)?;
    let do_burn =
        probe.controls.do_burn && probe.controls.dxdt_nuc_factor > 0.0;
    let do_mix = probe.controls.do_mix && probe.controls.mix_factor > 0.0;
    let include_chem = (do_burn || do_mix) && probe.species > 0;

    let t0 = Instant::now();
    set_basic_vars(&mut probe)?;
    do_eos(&mut probe)?;
    let eos_sec = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    do_kap(&mut probe)?;
    let kap_sec = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    do_neu(&mut probe)?;
    let neu_sec = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    do_net(&mut probe, &net_info, false)?;
    let dt_probe = probe.dt;
    if probe.controls.op_split_burn && do_burn && dt_probe > 0.0 {
        op_split_burn_zones(&mut probe, dt_probe)?;
    }
    let net_jac_sec = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    do_brunt_b(&mut probe)?;
    set_mlt_vars(&mut probe)?;
    do_brunt_n2(&mut probe)?;
    eval_surf_bc(&mut probe)?;
    eval_eps_grav(&mut probe)?;
    let turb_sec = t0.elapsed().as_secs_f64();

    // Prime `MicrophysicsCache` on `probe`, then time a warm `set_hydro_vars` hit.
    probe.aux.micro_cache.clear();
    set_hydro_vars(&mut probe, false, false)?;
    let t0 = Instant::now();
    set_hydro_vars(&mut probe, false, false)?;
    let warm_hydro_sec = t0.elapsed().as_secs_f64();
    let cache_hit_copy_sec = (warm_hydro_sec - turb_sec).max(0.0);

    probe.save_start_values()?;
    // Upstream `save_start_values` also latches `ye_start` and
    // `eps_nuc_start` (`star/private/struct_burn_mix.f90:309-311`).
    probe.ye_start.clone_from(&probe.ye);
    probe.eps_nuc_start.clone_from(&probe.eps_nuc);
    probe.pack_xh();
    if include_chem && probe.species > 0 {
        probe.xa_sub_xa_start.resize(probe.xa.len(), 0.0);
        probe.xa_sub_xa_start.fill(0.0);
    }
    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    let t0 = Instant::now();
    assemble_henyey_system(&mut probe, include_chem, &mut sys)?;
    let assembly_sec = t0.elapsed().as_secs_f64();

    let rhs: Vec<f64> = sys.equ.iter().map(|&r| -r).collect();
    let t0 = Instant::now();
    let dx_scaled = if sys.nz >= 2 {
        solve_block_tridiag_bcyclic(
            sys.nvar, sys.nz, &sys.lblk, &sys.dblk, &sys.ublk, &rhs, true,
        )
    } else {
        solve_block_tridiagonal(
            sys.nvar, sys.nz, &sys.lblk, &sys.dblk, &sys.ublk, &rhs,
        )
    }
    .map_err(|e| StarError::ConvergenceFailure(format!("probe solve: {e}")))?;
    let _ = compute_model_correction_norms(
        &probe,
        sys.nz,
        sys.nvar,
        &dx_scaled,
        &sys.x_scale,
    );
    let _ =
        compute_corr_coeff(&probe, sys.nz, sys.nvar, &dx_scaled, &sys.x_scale);
    let _ = compute_residual_norms(&probe, sys.nvar, &sys.equ);
    let block_solve_sec = t0.elapsed().as_secs_f64();

    let (mut remesh_plan_sec, mut remesh_remap_sec) = (0.0, 0.0);
    if do_remesh {
        let t0 = Instant::now();
        let mesh_cfg = MeshFunctionConfig::from_controls(&probe.controls);
        let (dq_new, ns, nm) = plan_mesh(&probe, &mesh_cfg);
        remesh_plan_sec = t0.elapsed().as_secs_f64();
        if did_remap && (ns + nm > 0) {
            let t1 = Instant::now();
            remap_onto_dq(&mut probe, &dq_new)?;
            remesh_remap_sec = t1.elapsed().as_secs_f64();
        }
    }

    let t0 = Instant::now();
    probe.save_old_values();
    probe.save_start_values()?;
    // Upstream `save_start_values` also latches `ye_start` and
    // `eps_nuc_start` (`star/private/struct_burn_mix.f90:309-311`).
    probe.ye_start.clone_from(&probe.ye);
    probe.eps_nuc_start.clone_from(&probe.eps_nuc);
    let xh_backup = black_box(probe.xh.clone());
    let species_backup = black_box(probe.xa.clone());
    black_box((xh_backup, species_backup));
    let _ = black_box(eval_total_energy_integrals(&probe));
    let dt_econs = probe.dt.max(1.0);
    update_step_energy_conservation(&mut probe, dt_econs);
    let _ = black_box(timestep_controller(&mut probe));
    let _ = black_box(extract_history_row(&probe)?);
    let step_bookkeeping_sec = t0.elapsed().as_secs_f64();

    Ok(StepKernelSample {
        eos_sec,
        kap_sec,
        neu_sec,
        net_jac_sec,
        turb_sec,
        cache_hit_copy_sec,
        assembly_sec,
        block_solve_sec,
        remesh_plan_sec,
        remesh_remap_sec,
        star_clone_sec,
        primary_buf_sec,
        step_bookkeeping_sec,
    })
}
/// Runs a staged `star/test_suite/<case>` directory cleanly through the
/// canonical `run_inlist_stage_with_logs` driver (with optional per-step
/// kernel phase decomposition and optional full-history or `LOGS/` output).
pub fn profile_star_case(
    orig_case_dir: &Path,
    allow_unsupported_controls: bool,
    max_steps_per_stage: Option<usize>,
    with_phase_profile: bool,
    reference_evolve_sec_override: Option<f64>,
    history_out: Option<&Path>,
    logs_dir_out: Option<&Path>,
) -> Result<CaseProfileRecord, String> {
    let warmup_wall_sec = warmup_static_tables()?;
    let mode_str = numerics_mode().as_str().to_string();
    let rayon_threads = rayon::current_num_threads();

    let t_total0 = Instant::now();
    let staging = StagedCaseGuard::new(orig_case_dir)?;
    let case_dir = staging.staged_dir.as_path();
    let case_name = orig_case_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let rn_stages = parse_rn_stages(case_dir, true)
        .map_err(|e| format!("parse_rn_stages failed: {e}"))?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
    };
    let mut extras = ProfileExtras::new(with_phase_profile);
    let mut current_model: Option<StarModel> = None;

    let mut init_wall_sec = 0.0_f64;
    let mut evolve_wall_sec = 0.0_f64;
    let mut steps_taken = 0_usize;
    let mut initial_zones = 0_usize;
    let mut total_newton_iterations = 0_usize;
    let mut accepted_step_newton_iterations = 0_usize;
    let mut total_solver_calls = 0_usize;
    let mut total_retries = 0_usize;
    let mut total_redos = 0_usize;
    let mut micro_cache_hits = 0_usize;
    let mut micro_cache_misses = 0_usize;
    let mut termination_code = String::from("no_stages_executed");
    let mut ignored_set: BTreeSet<String> = BTreeSet::new();

    for stage in &rn_stages {
        match stage {
            RnStage::CopyCheckpoint { src_mod, dst_mod } => {
                current_model = None;
                let (src, dst) =
                    (case_dir.join(src_mod), case_dir.join(dst_mod));
                fs::copy(&src, &dst).map_err(|e| {
                    format!(
                        "checkpoint copy {src_mod} -> {dst_mod} failed: {e}"
                    )
                })?;
            }
            RnStage::DoOne {
                inlist,
                output_mod,
                logs_dir,
            } => {
                let t_init0 = Instant::now();
                let bundle = InlistBundle::from_file_in_case_dir_with_options(
                    case_dir, inlist, load_opts,
                )
                .map_err(|e| format!("inlist load failed: {e}"))?;
                for sec in &bundle.validation_report.unsupported_sections {
                    ignored_set.insert(format!("&{sec}"));
                }
                for (sec, key) in &bundle.validation_report.unsupported_controls
                {
                    ignored_set.insert(format!("&{sec}::{key}"));
                }
                let mut model = init_or_update_model_from_bundle(
                    &bundle,
                    current_model.take(),
                    &mut extras,
                )
                .map_err(|e| format!("model init failed: {e}"))?;
                init_wall_sec += t_init0.elapsed().as_secs_f64();

                if initial_zones == 0 {
                    initial_zones = model.nz;
                }
                let base_hits = model.micro_cache_hits;
                let base_misses = model.micro_cache_misses;
                let base_solver_iters = model.total_num_solver_iterations;
                let base_solver_calls = model.total_num_solver_calls;
                let base_redos = model.num_redos;
                extras.reset_stage(&model);

                let mut logs_writer = if let Some(l_dir) = logs_dir_out {
                    let logs_opts =
                        StarLogsOptions::from_target(l_dir, true, false, true);
                    logs_opts
                        .build_writer(&mut model, case_dir, logs_dir.as_deref())
                        .map_err(|e| format!("logs writer init failed: {e}"))?
                } else if let Some(h_path) = history_out {
                    let logs_opts = StarLogsOptions::from_target(
                        h_path, false, false, false,
                    );
                    logs_opts
                        .build_writer(&mut model, case_dir, logs_dir.as_deref())
                        .map_err(|e| format!("logs writer init failed: {e}"))?
                } else {
                    None
                };

                let stage_rep = run_inlist_stage_with_logs(
                    &mut model,
                    &bundle,
                    &mut extras,
                    max_steps_per_stage,
                    logs_writer.as_mut(),
                )
                .map_err(|e| format!("stage evolution failed: {e}"))?;

                evolve_wall_sec += stage_rep.runtime_sec;
                steps_taken += stage_rep.steps_taken;
                accepted_step_newton_iterations +=
                    stage_rep.total_newton_iterations;
                total_retries += stage_rep.total_retries;
                termination_code = stage_rep.termination_code;

                total_newton_iterations += model
                    .total_num_solver_iterations
                    .saturating_sub(base_solver_iters);
                micro_cache_hits +=
                    model.micro_cache_hits.saturating_sub(base_hits);
                micro_cache_misses +=
                    model.micro_cache_misses.saturating_sub(base_misses);
                total_solver_calls += model
                    .total_num_solver_calls
                    .saturating_sub(base_solver_calls);
                total_redos += model.num_redos.saturating_sub(base_redos);

                if let Some(out_name) = output_mod {
                    let out_path = case_dir.join(out_name);
                    if !out_path.exists() {
                        let txt = write_mod_string(&model)
                            .map_err(|e| format!("write_mod failed: {e}"))?;
                        fs::write(&out_path, txt).map_err(|e| {
                            format!("fs::write mod failed: {e}")
                        })?;
                    }
                }
                current_model = Some(model);
            }
        }
    }

    let total_wall_sec = t_total0.elapsed().as_secs_f64();
    let final_model = current_model
        .ok_or_else(|| String::from("no model produced across case stages"))?;
    let final_history =
        extract_history_row(&final_model).map_err(|e| e.to_string())?;
    let photo_bytes = write_photo_bytes(&final_model);
    let photo_checksum = compute_photo_checksum(&photo_bytes);
    let star_model_heap_bytes = final_model.heap_bytes();
    let pbuf_final = PrimaryStateBuffer::from_model(&final_model);
    let primary_state_buffer_heap_bytes = pbuf_final.heap_bytes();
    let do_burn = final_model.controls.do_burn
        && final_model.controls.dxdt_nuc_factor > 0.0;
    let do_mix =
        final_model.controls.do_mix && final_model.controls.mix_factor > 0.0;
    let include_chem = (do_burn || do_mix) && final_model.species > 0;
    let nvar_coupled = final_model.layout.nvar(include_chem);

    let ignored_controls: Vec<String> = ignored_set.into_iter().collect();
    let n_controls_ignored = ignored_controls.len();
    let run_mode = if !allow_unsupported_controls || n_controls_ignored == 0 {
        String::from("strict")
    } else {
        format!("diagnostic ({n_controls_ignored} controls ignored)")
    };

    let mut phases = extras.phases;
    let phases_opt = if with_phase_profile {
        phases.net_and_jacobian_sec = phases.neu_sec + phases.net_sec;
        let ref_sec = reference_evolve_sec_override.unwrap_or(evolve_wall_sec);
        let non_bookkeeping = phases.eos_sec
            + phases.kap_sec
            + phases.net_and_jacobian_sec
            + phases.turbulence_sec
            + phases.equation_assembly_sec
            + phases.block_solve_sec
            + phases.remesh_sec;
        phases.bottom_up_total_sec =
            non_bookkeeping + phases.direct_bookkeeping_measured_sec;
        if non_bookkeeping + phases.direct_bookkeeping_measured_sec <= ref_sec {
            phases.reference_evolve_wall_sec = ref_sec;
            phases.bookkeeping_and_copies_sec = ref_sec - non_bookkeeping;
        } else {
            let scale = ref_sec / phases.bottom_up_total_sec.max(1.0e-12);
            phases.eos_sec *= scale;
            phases.kap_sec *= scale;
            phases.neu_sec *= scale;
            phases.net_sec *= scale;
            phases.net_and_jacobian_sec *= scale;
            phases.turbulence_sec *= scale;
            phases.equation_assembly_sec *= scale;
            phases.block_solve_sec *= scale;
            phases.remesh_sec *= scale;
            phases.bookkeeping_and_copies_sec =
                phases.direct_bookkeeping_measured_sec * scale;
            phases.reference_evolve_wall_sec = ref_sec;
        }
        Some(phases)
    } else {
        None
    };

    Ok(CaseProfileRecord {
        case_name,
        numerics_mode: mode_str,
        rayon_threads,
        allow_unsupported_controls,
        n_controls_ignored,
        ignored_controls,
        run_mode,
        net_name: final_model.job.net_name.clone(),
        termination_code,
        warmup_wall_sec,
        init_wall_sec,
        evolve_wall_sec,
        total_wall_sec,
        steps_taken,
        total_zone_steps: extras.total_zone_steps,
        total_zone_newton_iters: extras.total_zone_newton_iters,
        initial_zones,
        final_zones: final_model.nz,
        species: final_model.species,
        nvar_coupled,
        total_newton_iterations,
        accepted_step_newton_iterations,
        total_solver_calls,
        total_retries,
        total_redos,
        remesh_applied_steps: extras.remesh_applied_steps,
        micro_cache_hits,
        micro_cache_misses,
        photo_checksum,
        star_model_heap_bytes,
        primary_state_buffer_heap_bytes,
        current_rss_kib: current_rss_kib(),
        peak_rss_kib: peak_rss_kib(),
        final_history,
        phases: phases_opt,
    })
}
