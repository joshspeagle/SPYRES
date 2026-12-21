// SPDX-License-Identifier: GPL-3.0-or-later
//! Phase 5a Henyey convergence, variable-temperature `op_split_burn`, `.photo`
//! RTI/Riemann serialization, and `sizequ`/`sizeB` norm filter verification
//! (`Issue #112`).

use spyres_const::SECYER;
use spyres_star::io::photo_io::{read_photo_bytes, write_photo_bytes};
use spyres_star::solver::norms::compute_residual_norms;
use spyres_star::{
    active_solver_tolerances, change_model_network,
    compute_model_correction_norms, do_struct_burn_mix, load_zams_model,
    set_hydro_vars, solve_henyey_step, star_evolve_step, StarControls,
    StarError, StarJobControls, StarModel,
};

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("small test zone index fits in u32"))
}

fn build_compact_zams(
    nz_target: usize,
    mut controls: StarControls,
) -> StarModel {
    if controls.zbase < 0.0 {
        controls.zbase = 0.02;
    }
    let full = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS model should load");
    let nz = nz_target.max(4).min(full.nz);
    let lnp_min = full.ln_peos[0];
    let lnp_max = full.ln_peos[full.nz - 1];
    let mut bounds = Vec::with_capacity(nz + 1);
    bounds.push(0);
    let mut prev = 0_usize;
    for b in 1..nz {
        let target_lnp =
            lnp_min + usize_to_f64(b) * (lnp_max - lnp_min) / usize_to_f64(nz);
        let max_idx = full.nz - (nz - b);
        let idx = (prev + 1..=max_idx)
            .find(|&s| full.ln_peos[s] >= target_lnp)
            .unwrap_or(max_idx)
            .clamp(prev + 1, max_idx);
        bounds.push(idx);
        prev = idx;
    }
    bounds.push(full.nz);

    let mut m = StarModel::new(
        nz,
        full.chem_id.clone(),
        (*full.job).clone(),
        (*full.controls).clone(),
    );
    m.mstar = full.mstar;
    m.mstar_start = full.mstar;
    m.mstar_old = full.mstar;
    m.xmstar = full.xmstar;
    m.r_center = full.r_center;
    m.m_center = full.m_center;
    m.l_center = full.l_center;
    m.dt = 1.0e2 * SECYER;
    m.dt_next = m.dt;
    m.dt_old = m.dt;
    for dst_k in 0..nz {
        let k0 = bounds[dst_k];
        let k1 = bounds[dst_k + 1];
        let cell_dq_total: f64 = full.dq[k0..k1].iter().sum();
        let cell_mass_total: f64 = full.dm[k0..k1].iter().sum();
        let vol_sum: f64 = (k0..k1)
            .map(|s| full.dm[s] / spyres_math::exp(full.lnd[s]).max(1.0e-30))
            .sum();
        let lnt_sum: f64 = (k0..k1).map(|s| full.dm[s] * full.ln_t[s]).sum();
        m.dq[dst_k] = cell_dq_total;
        m.lnd[dst_k] = spyres_math::log(cell_mass_total / vol_sum.max(1.0e-30));
        m.ln_t[dst_k] = lnt_sum / cell_mass_total.max(1.0e-30);
        m.ln_r[dst_k] = full.ln_r[k0];
        m.lum[dst_k] = full.lum[k0];
        for j in 0..m.species {
            let x_sum: f64 = (k0..k1)
                .map(|s| full.dm[s] * full.xa[s * full.species + j])
                .sum();
            m.xa[dst_k * m.species + j] = x_sum / cell_mass_total.max(1.0e-30);
        }
    }
    m.sync_mesh_and_pack().expect("sync mesh should succeed");
    m.reconstruct_ln_r_from_lnd_and_dm();
    m.finish_init_model().expect("compact init should succeed");
    set_hydro_vars(&mut m, false, false).expect("initial set_hydro_vars");
    m.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut m);
    m.save_old_values();
    m
}

#[test]
fn test_coupled_u_flag_hllc_henyey_step_converges_to_strict_residual_tolerances(
) {
    let controls_full = StarControls {
        u_flag: true,
        v_flag: false,
        use_compression_outer_bc: true,
        use_dprad_dm_form_of_t_gradient_eqn: true,
        velocity_q_upper_bound: 2.0,
        velocity_tau_lower_bound: -1.0,
        velocity_logt_lower_bound: -1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut full_model =
        load_zams_model(controls_full, StarJobControls::default())
            .expect("full 1 Msun ZAMS model should load");
    full_model.dt = 0.5;
    let r_surf = full_model.r[0].max(1.0);
    for k in 0..full_model.nz {
        full_model.u[k] = 5.0e3 * (full_model.r[k] / r_surf);
    }
    set_hydro_vars(&mut full_model, false, true)
        .expect("u_flag set_hydro_vars");
    full_model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut full_model);

    let report_full = solve_henyey_step(&mut full_model, false)
        .expect("full-star coupled u_flag HLLC Henyey solve should succeed");
    assert!(
        report_full.converged,
        "full u_flag report = {report_full:?}"
    );
    assert!(report_full.max_residual <= 1.0e-3);
    assert!(report_full.residual_norm <= 1.0e-6);
    assert!(full_model.u.iter().all(|u| u.is_finite()));
    assert!(full_model.aux.p_face_ad.iter().all(|p| p.val > 0.0));

    let controls_mom = StarControls {
        u_flag: true,
        v_flag: false,
        use_momentum_outer_bc: true,
        velocity_q_upper_bound: 2.0,
        velocity_tau_lower_bound: -1.0,
        velocity_logt_lower_bound: -1.0,
        ..StarControls::default()
    };
    let mut mom_model = build_compact_zams(24, controls_mom);
    mom_model.dt = 0.5;
    let r_surf_c = mom_model.r[0].max(1.0);
    for k in 0..mom_model.nz {
        mom_model.u[k] = 5.0e3 * (mom_model.r[k] / r_surf_c);
    }
    set_hydro_vars(&mut mom_model, false, true)
        .expect("compact u_flag set_hydro_vars");
    mom_model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut mom_model);

    let report_mom = solve_henyey_step(&mut mom_model, false)
        .expect("momentum-BC u_flag HLLC Henyey solve should succeed");
    assert!(report_mom.converged, "mom u_flag report = {report_mom:?}");
    assert!(report_mom.max_residual <= 1.0e-3);
    assert!(report_mom.residual_norm <= 1.0e-6);
}

#[test]
fn test_multi_isotope_approx21_coupled_and_variable_t_const_density_op_split_burn_converge(
) {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS model should load");
    change_model_network(&mut model, "approx21.net", None)
        .expect("switching to 21-isotope approx21.net should succeed");
    assert_eq!(model.species, 21);
    set_hydro_vars(&mut model, false, false).expect("approx21 set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();

    // 1. Coupled 21-species Henyey solve (`op_split_burn = false`).
    let mut m_coupled = model.clone();
    m_coupled.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.op_split_burn = false;
    }).unwrap();
    let dt = 10.0 * SECYER;
    let rep_coupled = do_struct_burn_mix(&mut m_coupled, dt, false, true, &[])
        .expect("coupled 21-isotope do_struct_burn_mix should succeed");
    assert!(rep_coupled.converged, "coupled approx21 = {rep_coupled:?}");
    for k in 0..m_coupled.nz {
        let sum_x: f64 = m_coupled.cell_xa(k).iter().sum();
        assert!((sum_x - 1.0).abs() < 1.0e-12);
    }

    // 2. Variable-T `burn_1_zone_const_density` (`T_c ~ 1.5e7 > 1.2e7` K).
    let mut m_var_t = model;
    m_var_t.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.op_split_burn = true;
        __cfg.op_split_burn_min_t = 1.0e7;
        __cfg.op_split_burn_min_t_for_variable_t_solver = 1.2e7;
    }).unwrap();
    assert!(spyres_math::exp(m_var_t.ln_t[m_var_t.nz - 1]) > 1.2e7);
    let rep_var_t = do_struct_burn_mix(&mut m_var_t, dt, true, true, &[])
        .expect("variable-T op_split_burn approx21 step should succeed");
    assert!(rep_var_t.converged, "var-T op_split = {rep_var_t:?}");
    assert!(m_var_t.aux.burn_avg_epsnuc[m_var_t.nz - 1] > 0.0);
}

#[test]
fn test_photo_rti_and_u_flag_roundtrip_bit_parity_and_buffer_validation() {
    let controls = StarControls {
        u_flag: true,
        v_flag: false,
        rti_flag: true,
        use_momentum_outer_bc: true,
        ..StarControls::default()
    };
    let mut model = build_compact_zams(8, controls);
    for k in 0..model.nz {
        model.u[k] = 3.0e5 * usize_to_f64(k + 1);
        model.aux.alpha_rti[k] = 0.04 + 0.01 * usize_to_f64(k);
    }
    set_hydro_vars(&mut model, false, true).expect("u_flag + rti hydro vars");
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model.aux.alpha_rti[2] = 0.19;
    model.pack_xh();

    let bytes = write_photo_bytes(&model);
    let restored =
        read_photo_bytes(
            &bytes,
            (*model.controls).clone(),
            (*model.job).clone(),
        )
            .expect("photo round-trip should succeed");
    assert_eq!(restored.layout.nvar_hydro, model.layout.nvar_hydro);
    for k in 0..model.nz {
        assert_eq!(
            restored.aux.alpha_rti[k].to_bits(),
            model.aux.alpha_rti[k].to_bits()
        );
        assert_eq!(
            restored.aux.alpha_rti_start[k].to_bits(),
            model.aux.alpha_rti_start[k].to_bits()
        );
        assert_eq!(
            restored.aux.p_face_start[k].to_bits(),
            model.aux.p_face_start[k].to_bits()
        );
    }

    let mut trailing = bytes.clone();
    trailing.push(0xFF);
    assert!(
        read_photo_bytes(
            &trailing,
            (*model.controls).clone(),
            (*model.job).clone(),
        )
            .is_err(),
        "trailing garbage bytes must fail read_photo_bytes"
    );
    assert!(
        read_photo_bytes(
            &bytes[..bytes.len() - 4],
            (*model.controls).clone(),
            (*model.job).clone()
        )
        .is_err(),
        "truncated photo bytes must fail read_photo_bytes"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_sizeb_filter_flags_nan_propagation_and_strict_unconverged_rejection() {
    let mut model = build_compact_zams(
        6,
        StarControls {
            rti_flag: true,
            ..StarControls::default()
        },
    );
    let nvar = model.layout.nvar(true);
    let x_scale = vec![1.0; model.nz * nvar];
    let mut dx_scaled = vec![0.0; model.nz * nvar];

    // 1. Trace species (`xa_start < 5e-3`) filtered from `sizeB`.
    let trace_species = (0..model.species)
        .find(|&j| model.xa_start[j] < model.controls.correction_xa_limit)
        .expect("ZAMS should have at least one trace species < 5e-3");
    dx_scaled[model.layout.chem_var_index(trace_species)] = 0.8;
    let (cn_filtered, mc_filtered) = compute_model_correction_norms(
        &model, model.nz, nvar, &dx_scaled, &x_scale,
    )
    .expect("norms");
    assert_eq!(cn_filtered, 0.0);
    assert_eq!(mc_filtered, 0.0);

    // 2. `NaN` in a filtered trace-species slot MUST still propagate!
    dx_scaled[model.layout.chem_var_index(trace_species)] = f64::NAN;
    // `sizeB` sets `ierr = -1` (a bad correction,
    // `star/private/solver_support.f90:412-427`), so there are no norms to
    // return (#1606).
    let err = compute_model_correction_norms(
        &model, model.nz, nvar, &dx_scaled, &x_scale,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("sizeB: ierr = -1"), "{err}");
    dx_scaled[model.layout.chem_var_index(trace_species)] = 0.0;

    // 3. `ignore_species_in_max_correction` & `include_l_in_correction_limits`.
    dx_scaled[model.layout.chem_var_index(0)] = 0.8;
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.ignore_species_in_max_correction = true;
    }).unwrap();
    let (cn_no_sp, mc_no_sp) = compute_model_correction_norms(
        &model, model.nz, nvar, &dx_scaled, &x_scale,
    )
    .expect("norms");
    assert!(cn_no_sp > 0.0 && mc_no_sp.abs() <= 1.0e-30);
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.ignore_species_in_max_correction = false;
    }).unwrap();
    dx_scaled[model.layout.chem_var_index(0)] = 0.0;
    dx_scaled[model.layout.i_lum] = 1.0e33;
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.include_l_in_correction_limits = false;
    }).unwrap();
    let (_, mc_l_off) = compute_model_correction_norms(
        &model, model.nz, nvar, &dx_scaled, &x_scale,
    )
    .expect("norms");
    assert!(mc_l_off.abs() <= 1.0e-30);
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.include_l_in_correction_limits = true;
    }).unwrap();
    let (_, mc_l_on) = compute_model_correction_norms(
        &model, model.nz, nvar, &dx_scaled, &x_scale,
    )
    .expect("norms");
    assert!(mc_l_on > 0.0);
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.include_l_in_correction_limits = false;
    }).unwrap();
    dx_scaled[model.layout.i_lum] = 0.0;

    // 4. `sizequ` skips an ignored `equL` before its bad-number check, so a
    // `NaN` there leaves the norms finite (`star/private/solver_support.f90:224-227, 244-246`).
    let mut equ = vec![0.0; model.nz * nvar];
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.convergence_ignore_equl_residuals = true;
    }).unwrap();
    equ[model.layout.i_equ_l] = f64::NAN;
    let (res_norm_nan, max_res_nan) =
        compute_residual_norms(&model, nvar, &equ).expect("norms");
    assert!(res_norm_nan.is_finite() && max_res_nan.is_finite());
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.convergence_ignore_equl_residuals = false;
    }).unwrap();

    // 5. 3-stage `gold2` schedule and strict rejection of unconverged 1-iter solve.
    model.model_number = 200;
    model.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.use_gold_tolerances = false;
        __cfg.use_gold2_tolerances = false;
        __cfg.steps_before_use_gold2_tolerances = 100;
    }).unwrap();
    let (rn1, mr1, _, _) = active_solver_tolerances(&model, 1);
    let (rn2, mr2, _, _) = active_solver_tolerances(&model, 7);
    let (rn3, mr3, _, _) = active_solver_tolerances(&model, 15);
    assert!(
        (rn1 - model.controls.gold2_tol_residual_norm1).abs() <= 1.0e-25
            && (mr1 - model.controls.gold2_tol_max_residual1).abs() <= 1.0e-25
    );
    assert!(
        (rn1 - 1.0e-11).abs() <= 1.0e-25
            && rn1 < rn2
            && rn2 < rn3
            && mr1 < mr2
            && mr2 < mr3
    );

    let mut perturbed = model;
    perturbed.doing_first_model_of_run = false;
    perturbed.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_max_tries_before_reject = 1;
        __cfg.solver_itermin = 1;
        __cfg.use_gold_tolerances = true;
    }).unwrap();
    perturbed.lnd[2] += 0.15;
    perturbed.pack_xh();
    let err = solve_henyey_step(&mut perturbed, false)
        .expect_err("unconverged 1-iter solve must fail with StepFailure");
    match err {
        StarError::StepFailure(info) => {
            assert!(info.iterations >= 1);
            assert!(info.zone.is_some());
            assert!(info.equation.is_some());
            assert!(info.variable.is_some());
            assert!(info.value.is_some());
        }
        other => panic!("expected StarError::StepFailure, got {other:?}"),
    }
}

#[test]
fn test_star_evolve_step_retry_exhaustion_returns_step_failure() {
    let mut evolve_fail = build_compact_zams(12, StarControls::default());
    evolve_fail.doing_first_model_of_run = false;
    evolve_fail.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_max_tries_before_reject = 1;
        __cfg.max_tries_for_retry = 1;
        __cfg.solver_itermin = 1;
        __cfg.ts_stop.retry_limit = 1;
    }).unwrap();
    evolve_fail.lnd[2] += 0.25;
    evolve_fail.pack_xh();
    let ev_err = star_evolve_step(&mut evolve_fail, false, false, true)
        .expect_err(
            "star_evolve_step retry exhaustion must return StepFailure",
        );
    match ev_err {
        StarError::StepFailure(info) => {
            assert_eq!(info.model_number, 1);
            assert_eq!(info.retries, 2);
            assert!(info.zone.is_some());
            assert!(info.equation.is_some());
            assert!(info.value.is_some());
            assert_ne!(info.retry_reason, "");
        }
        other => panic!("expected StarError::StepFailure, got {other:?}"),
    }
}

/// A compact ZAMS model ready for one structure-only solve, with the solver
/// partials self-test aimed at the first iteration of that solve
/// (`star/private/star_solver.f90:635-639`).
fn self_test_model(equ: &str, var: &str, sink: &str) -> StarModel {
    let mut m = build_compact_zams(24, StarControls::default());
    m.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut m, false, true).expect("hydro vars");
    m.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut m);
    let call_number =
        i64::try_from(m.solver_call_number + 1).expect("call number");
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |c| {
        c.solver_test_partials_dx_0 = 1.0e-5;
        c.solver_test_partials_k = 5;
        c.solver_test_partials_call_number = call_number;
        c.solver_test_partials_iter_number = 1;
        c.solver_test_partials_equ_name = equ.to_string();
        c.solver_test_partials_var_name = var.to_string();
        c.solver_test_partials_sink_name = sink.to_string();
    })
    .unwrap();
    m
}

#[test]
fn test_solver_test_partials_runs_and_ends_in_mesa_error() {
    // Every equation against every hydro variable at cell 5, then
    // `mesa_error('done solver_test_partials')` (`star_solver.f90:673`).
    let mut m = self_test_model("all", "all", "");
    let err = solve_henyey_step(&mut m, false)
        .expect_err("the self-test always stops the run");
    assert!(!err.is_retriable(), "fatal, got {err}");
    assert!(
        err.to_string().contains("done solver_test_partials"),
        "got {err}"
    );
    assert!(m.aux.doing_check_partials);

    // A named quantity (`lnE`, `star_solver.f90:1081-1082`).
    let mut m = self_test_model("lnE", "lnT", "");
    let err = solve_henyey_step(&mut m, false)
        .expect_err("the self-test always stops the run");
    assert!(err.to_string().contains("done solver_test_partials"));
}

#[test]
fn test_solver_test_partials_without_equation_differentiates_hook_value() {
    // No equation name (`i_equ == 0`, `star_solver.f90:1162-1166, 1567`):
    // the self-test differentiates `s% solver_test_partials_val`. With no
    // hook enabled it keeps its zero start value (static `star_handles`)
    // and the test still ends in `done solver_test_partials`.
    let mut m = self_test_model("", "lnT", "");
    let err = solve_henyey_step(&mut m, false)
        .expect_err("the self-test always stops the run");
    assert!(err.to_string().contains("done solver_test_partials"), "{err}");
    assert_eq!(m.aux.solver_test_partials_val, 0.0);

    // `solver_test_eos_partials`: the EOS hook stores `abar` of the test
    // cell (`eos/private/eosdt_eval.f90:264-266`, `micro.f90:371-375`).
    let mut m = self_test_model("", "lnT", "");
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_test_eos_partials = true;
    }).unwrap();
    let err = solve_henyey_step(&mut m, false)
        .expect_err("the self-test always stops the run");
    assert!(err.to_string().contains("done solver_test_partials"), "{err}");
    assert_eq!(m.aux.solver_test_partials_val.to_bits(), m.abar[4].to_bits());
    assert_eq!(m.aux.solver_test_partials_dval_dx, 0.0);

    // `solver_test_kap_partials`: `kap_test_partials_val` is never
    // assigned by kap, so the copy stores zero
    // (`star/private/kap_support.f90:501-504`).
    let mut m = self_test_model("", "lnT", "");
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_test_kap_partials = true;
    }).unwrap();
    m.aux.solver_test_partials_val = 7.0;
    let err = solve_henyey_step(&mut m, false)
        .expect_err("the self-test always stops the run");
    assert!(err.to_string().contains("done solver_test_partials"), "{err}");
    assert_eq!(m.aux.solver_test_partials_val, 0.0);

    // No equation and no variable name: `solver_test_partials_var` is still
    // zero, so upstream stops (`star_solver.f90:1167-1171`).
    let mut m = self_test_model("", "", "");
    let err = solve_henyey_step(&mut m, false).expect_err("mesa_error");
    assert!(
        err.to_string().contains("star_solver.f90:1170"),
        "got {err}"
    );
}

#[test]
fn test_solver_test_partials_reads_outside_upstream_arrays_are_explicit_errors()
{
    // `grad_ad` against an abundance reads `d_eos_dxa(i_grad_ad, ...)` past
    // `num_eos_d_dxa_results = 2` (`star_solver.f90:1245-1247`).
    let mut m = self_test_model("grad_ad", "h1", "he4");
    let err =
        solve_henyey_step(&mut m, false).expect_err("undefined read");
    assert!(err.to_string().contains("#169"), "got {err}");
}

#[test]
fn test_solver_test_partials_show_dx_line_prints_lnd_dx_and_value_at_test_cell()
{
    // `report_dx` (`star/private/solver_support.f90:863-885`): format 3,
    // `(a55,2i12,99(1pd26.16))`, with `x = xh_start + solver_dx`.
    use spyres_star::solver::test_partials::solver_test_partials_dx_line;
    let mut m = self_test_model("all", "all", "");
    m.solver_call_number += 1;
    m.aux.solver_iter = 1;
    let nvar = m.layout.nvar(false);
    let nvar_hydro = m.layout.nvar_hydro;
    let xh_start = m.xh.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    let (vars, _) =
        spyres_star::state::star_utils_ext::model_var_and_equ_names(&m);
    let i_lnd = vars
        .iter()
        .position(|v| v.trim_end() == "lnd")
        .expect("lnd");
    dx[4 * nvar + i_lnd] = 0.25;

    // Blank name: no line.
    assert!(solver_test_partials_dx_line(&m, false, &xh_start, &dx)
        .expect("ok")
        .is_none());
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_test_partials_show_dx_var_name = "lnd".to_string();
    }).unwrap();
    let line = solver_test_partials_dx_line(&m, false, &xh_start, &dx)
        .expect("ok")
        .expect("line");
    let x = xh_start[4 * nvar_hydro + i_lnd] + 0.25;
    assert_eq!(line.len(), 55 + 12 + 12 + 26 + 26, "{line}");
    // `A55` right-justifies a shorter string.
    assert_eq!(&line[..55], format!("{:>55}", "dx, x for var name lnd"));
    assert_eq!(&line[55..79], format!("{:>12}{:>12}", 5, 1));
    assert_eq!(
        &line[79..],
        format!(
            "{}{}",
            spyres_kap::op_mono::fortran_write::d26_16(0.25),
            spyres_kap::op_mono::fortran_write::d26_16(x)
        )
    );

    // An unknown name is `i_var = 0`: no line.
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_test_partials_show_dx_var_name = "nope".to_string();
    }).unwrap();
    assert!(solver_test_partials_dx_line(&m, false, &xh_start, &dx)
        .expect("ok")
        .is_none());
    // An abundance row a structure-only solve never writes (#169).
    m.override_controls_with("test:solver_norms_and_burn", "test setup", |__cfg| {
        __cfg.solver_test_partials_show_dx_var_name = "h1".to_string();
    }).unwrap();
    let err = solver_test_partials_dx_line(&m, false, &xh_start, &dx)
        .expect_err("unset row");
    assert!(err.to_string().contains("#169"), "{err}");
}

#[test]
fn test_save_start_values_leaves_v_start_at_reset_value_without_v_flag() {
    // `reset_starting_vectors` sets `v_start = -1d99` and `set_basic_vars`
    // latches `v` only when `v_flag` (`star/private/star_utils.f90:1571`,
    // `star/private/hydro_vars.f90:728-730`); `save_start_values` does not
    // touch it (`star/private/struct_burn_mix.f90:296`).
    let mut m = build_compact_zams(24, StarControls::default());
    assert!(!m.controls.v_flag);
    m.save_start_values().expect("save_start_values");
    assert_eq!(m.v_start.len(), m.nz);
    assert!(m
        .v_start
        .iter()
        .all(|&v| v.to_bits() == (-1.0e99_f64).to_bits()));
}

#[test]
fn test_save_start_values_stores_zbar_and_luminosity_by_category_start() {
    // `s% zbar_start(k) = s% zbar(k)` and, after
    // `set_luminosity_by_category`, `luminosity_by_category_start`
    // (`star/private/struct_burn_mix.f90:277-287, 322`).
    let mut m = build_compact_zams(24, StarControls::default());
    m.lum_by_category_start.clear();
    m.save_start_values().expect("save_start_values");
    assert_eq!(m.aux.zbar_start, m.zbar);
    assert_eq!(m.lum_by_category_start.len(), m.nz);
    assert!(m
        .lum_by_category_start
        .iter()
        .all(|row| row.iter().all(|v| v.is_finite())));
}
