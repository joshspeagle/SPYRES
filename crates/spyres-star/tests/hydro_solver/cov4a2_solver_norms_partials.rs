// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted coverage and solver-invariant tests for
//! `spyres_star::solver::{support, norms, test_partials}`.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, SECYER};
use spyres_star::hydro::eqns::{compute_x_scale, HenyeySystem};
use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::solver::norms::{
    active_gold_level, compute_model_correction_norms_in_solver,
    compute_residual_norms_with_argmax, residual_tolerance_schedule, size_b,
    sizequ, FlailingTracker,
};
use spyres_star::solver::support::{
    apply_bdomain, check_after_converge, current_min_xa_hard_limit,
    current_sum_xa_hard_limit, rti_check_after_converge, set_vars_for_solver,
};
use spyres_star::solver::test_partials::run_solver_test_partials;
use spyres_star::{
    load_zams_model, record_start_of_step_energy_integrals,
    reset_dpdr_drhodr_info, StarControls, StarError, StarJobControls,
    StarModel,
};

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("zone count fits in u32"))
}

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn base_zams() -> &'static StarModel {
    static ZAMS: OnceLock<StarModel> = OnceLock::new();
    ZAMS.get_or_init(|| {
        let controls = StarControls {
            zbase: 0.02,
            ..StarControls::default()
        };
        load_zams_model(controls, StarJobControls::default())
            .expect("1 Msun ZAMS model should load")
    })
}

fn compact_zams(nz_target: usize, mut controls: StarControls) -> StarModel {
    if controls.zbase < 0.0 {
        controls.zbase = 0.02;
    }
    let full = base_zams();
    let nz = nz_target.max(4).min(full.nz);
    let sp = full.species;
    let mut m = StarModel::new(
        nz,
        full.chem_id.clone(),
        StarJobControls::default(),
        controls,
    );
    m.mstar = full.mstar;
    m.m_center = full.m_center;
    m.r_center = full.r_center;
    m.dt = if full.dt > 0.0 { full.dt } else { SECYER };
    let stride = full.nz / nz;
    let mut dm_sum = 0.0;
    for k in 0..nz {
        let src_lo = k * stride;
        let src_hi = if k + 1 == nz {
            full.nz
        } else {
            (k + 1) * stride
        };
        let mut dm_cell = 0.0;
        let mut weighted_rho = 0.0;
        let mut weighted_temp = 0.0;
        let mut xa_w = vec![0.0; sp];
        for i in src_lo..src_hi {
            dm_cell += full.dm[i];
            weighted_rho += full.dm[i] * full.lnd[i];
            weighted_temp += full.dm[i] * full.ln_t[i];
            for (s, w) in xa_w.iter_mut().enumerate() {
                *w += full.dm[i] * full.xa[i * sp + s];
            }
        }
        m.dm[k] = dm_cell;
        m.lnd[k] = weighted_rho / dm_cell;
        m.ln_t[k] = weighted_temp / dm_cell;
        m.lum[k] = full.lum[src_lo];
        for (s, &w) in xa_w.iter().enumerate() {
            m.xa[k * sp + s] = w / dm_cell;
        }
        dm_sum += dm_cell;
    }
    for (dq, &dm) in m.dq.iter_mut().zip(&m.dm) {
        *dq = dm / dm_sum;
    }
    m.xmstar = dm_sum;
    m.mstar = m.m_center + dm_sum;
    m.reconstruct_ln_r_from_lnd_and_dm();
    m.finish_init_model()
        .expect("compact ZAMS init should succeed");
    set_hydro_vars(&mut m, false, false).expect("compact ZAMS set_hydro_vars");
    m.save_start_values()
        .expect("compact ZAMS save_start_values");
    record_start_of_step_energy_integrals(&mut m);
    m.save_old_values();
    reset_dpdr_drhodr_info(&mut m);
    m
}

fn cached_compact_6() -> &'static StarModel {
    static ZAMS6: OnceLock<StarModel> = OnceLock::new();
    ZAMS6.get_or_init(|| compact_zams(6, StarControls::default()))
}

fn test_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    vec![
        cat.get_nuclide_index("h1").expect("h1"),
        cat.get_nuclide_index("he4").expect("he4"),
    ]
}

fn synthetic_flag_model(nz: usize, controls: StarControls) -> StarModel {
    let mut m = StarModel::new(
        nz,
        test_chem_ids(),
        StarJobControls::default(),
        controls,
    );
    let sp = m.species;
    let nvar_h = m.layout.nvar_hydro;
    for k in 0..nz {
        let f = usize_to_f64(nz - k);
        m.lnd[k] = -10.0;
        m.ln_t[k] = 12.0;
        m.ln_r[k] = spyres_math::log(1.0e9 * f);
        m.r[k] = 1.0e9 * f;
        m.rho[k] = spyres_math::exp(m.lnd[k]);
        m.t[k] = spyres_math::exp(m.ln_t[k]);
        m.lum[k] = 1.0e33;
        m.dm[k] = 1.0e28;
        m.dm_bar[k] = 1.0e28;
        m.dq[k] = 1.0 / usize_to_f64(nz);
        m.csound[k] = 1.0e6;
        m.peos[k] = 1.0e10;
        m.energy[k] = 1.0e12;
        m.v[k] = 1.0e3;
        m.u[k] = 1.0e3;
        m.j_rot[k] = 1.0e15;
        m.xh[k * nvar_h + m.layout.i_lnd] = m.lnd[k];
        m.xh[k * nvar_h + m.layout.i_lnt] = m.ln_t[k];
        m.xh[k * nvar_h + m.layout.i_lnr] = m.ln_r[k];
        m.xh[k * nvar_h + m.layout.i_lum] = m.lum[k];
        m.xa[k * sp] = 0.7;
        m.xa[k * sp + 1] = 0.3;
    }
    m.xh_start.clone_from(&m.xh);
    m.lnd_start.clone_from(&m.lnd);
    m.ln_t_start.clone_from(&m.ln_t);
    m.ln_r_start.clone_from(&m.ln_r);
    m.lum_start.clone_from(&m.lum);
    m.xa_start.clone_from(&m.xa);
    m.aux.r_start.clone_from(&m.r);
    m.aux.rho_start.clone_from(&m.rho);
    m.aux.csound_start.clone_from(&m.csound);
    fill_vec(&mut m.aux.rsp.w, nz, 1.0e2);
    fill_vec(&mut m.aux.rsp.hp_face, nz, 1.0e8);
    fill_vec(&mut m.aux.alpha_rti, nz, 0.1);
    fill_vec(&mut m.aux.alpha_rti_start, nz, 0.1);
    fill_vec(&mut m.aux.alpha_rti_xh, nz, 0.1);
    fill_vec(&mut m.aux.w_div_wc, nz, 0.1);
    m
}

fn assert_done_test_partials(res: Result<String, StarError>) {
    let err = res.expect_err("completed run_solver_test_partials returns Err");
    let msg = format!("{err}");
    assert!(msg.contains("done solver_test_partials"), "{msg}");
}

fn run_partials_pair(
    m: &mut StarModel,
    include_chem: bool,
    equ_name: &str,
    var_name: &str,
) -> Result<String, StarError> {
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_k = 3;
        __cfg.solver_test_partials_dx_0 = 1.0e-5;
        __cfg.solver_test_partials_equ_name = String::from(equ_name);
        __cfg.solver_test_partials_var_name = String::from(var_name);
    }).unwrap();
    let nvar = m.layout.nvar(include_chem);
    let x_scale = compute_x_scale(m, include_chem);
    let xh_start = m.xh_start.clone();
    let mut solver_dx = vec![0.0; m.nz * nvar];
    let mut sys = HenyeySystem::new(m.nz, nvar, x_scale);
    run_solver_test_partials(
        m,
        include_chem,
        &mut sys,
        &xh_start,
        &mut solver_dx,
    )
}

// =========================================================================
// Section 1: spyres_star::solver::support
// =========================================================================

#[test]
fn current_min_xa_hard_limit_interpolation_band_returns_midpoint() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.min_xa_hard_limit = -1.0e-4;
        __cfg.min_xa_hard_limit_for_hight = -1.0e-2;
        __cfg.logt_max_for_min_xa_hard_limit = 7.0;
        __cfg.logt_min_for_min_xa_hard_limit_for_hight = 9.0;
    }).unwrap();
    let last = m.nz - 1;
    m.ln_t[last] = 8.0 * LN10;
    let got = current_min_xa_hard_limit(&m);
    let expected = f64::midpoint(-1.0e-4, -1.0e-2);
    assert!((got - expected).abs() < 1.0e-12);
}

#[test]
fn current_sum_xa_hard_limit_interpolation_band_returns_midpoint() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.sum_xa_hard_limit = 1.0e-4;
        __cfg.sum_xa_hard_limit_for_hight = 1.0e-2;
        __cfg.logt_max_for_sum_xa_hard_limit = 7.0;
        __cfg.logt_min_for_sum_xa_hard_limit_for_hight = 9.0;
    }).unwrap();
    let last = m.nz - 1;
    m.ln_t[last] = 8.0 * LN10;
    let got = current_sum_xa_hard_limit(&m);
    let expected = f64::midpoint(1.0e-4, 1.0e-2);
    assert!((got - expected).abs() < 1.0e-12);
}

#[test]
fn apply_bdomain_zero_nz_leaves_correction_factor_unchanged() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.nz = 0;
    let mut factor = 0.75;
    let mut soln = Vec::new();
    apply_bdomain(&m, 4, &[], &[], &[], &mut soln, &mut factor);
    assert_eq!(factor.to_bits(), 0.75_f64.to_bits());
}

#[test]
fn apply_bdomain_negative_rsp2_w_clips_soln_nonnegative() {
    let c = StarControls {
        rsp2_flag: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iw = m.layout.i_w.expect("rsp2 w slot");
    let nvar = m.layout.nvar_hydro;
    let h_len = m.nz * nvar;
    let xh_start = m.xh_start.clone();
    let solver_dx = vec![0.0; h_len];
    let x_scale = vec![1.0; h_len];
    let mut soln = vec![0.0; h_len];
    soln[iw] = -5.0 * (xh_start[iw] + 1.0);
    let mut factor = 1.0;
    m.xh_start[iw] = 10.0;
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln,
        &mut factor,
    );
    assert!(m.xh_start[iw] + soln[iw] * factor >= -1.0e-12);
}

#[test]
fn apply_bdomain_negative_alpha_rti_clips_soln_nonnegative() {
    let c = StarControls {
        rti_flag: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let ia = m.layout.i_alpha_rti.expect("alpha_rti slot");
    let nvar = m.layout.nvar_hydro;
    let h_len = m.nz * nvar;
    let solver_dx = vec![0.0; h_len];
    let x_scale = vec![1.0; h_len];
    let mut soln = vec![0.0; h_len];
    m.xh_start[ia] = 0.4;
    soln[ia] = -1.0;
    let mut factor = 1.0;
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln,
        &mut factor,
    );
    assert!(m.xh_start[ia] + soln[ia] * factor >= -1.0e-12);
}

#[test]
fn apply_bdomain_damping_empty_xa_start_uses_model_xa() {
    let c = StarControls {
        do_solver_damping_for_neg_xa: true,
        do_mix: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    m.xa_start.clear();
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let total = m.nz * nvar;
    let solver_dx = vec![0.0; total];
    let x_scale = vec![1.0; total];
    let mut soln = vec![0.0; total];
    soln[nvar_h] = -2.0;
    let mut factor = 1.0;
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln,
        &mut factor,
    );
    assert!(factor > 0.0);
    assert!(factor < 1.0);
}

#[test]
fn apply_bdomain_trace_solver_damping_preserves_factor_behavior() {
    let c = StarControls {
        do_solver_damping_for_neg_xa: true,
        do_mix: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let total = m.nz * nvar;
    let solver_dx = vec![0.0; total];
    let x_scale = vec![1.0; total];
    let mut soln_plain = vec![0.0; total];
    soln_plain[nvar_h] = -2.0;
    let mut soln_traced = soln_plain.clone();
    let mut factor_plain = 1.0;
    let mut factor_traced = 1.0;
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln_plain,
        &mut factor_plain,
    );
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.trace_solver_damping = true;
    }).unwrap();
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln_traced,
        &mut factor_traced,
    );
    assert_eq!(factor_plain.to_bits(), factor_traced.to_bits());
}

#[test]
fn apply_bdomain_no_mix_no_burn_skips_chem_damping() {
    let c = StarControls {
        do_solver_damping_for_neg_xa: true,
        do_mix: false,
        do_burn: false,
        ..StarControls::default()
    };
    let m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let total = m.nz * nvar;
    let solver_dx = vec![0.0; total];
    let x_scale = vec![1.0; total];
    let mut soln = vec![0.0; total];
    soln[nvar_h] = -2.0;
    let mut factor = 1.0;
    apply_bdomain(
        &m,
        nvar,
        &m.xh_start,
        &solver_dx,
        &x_scale,
        &mut soln,
        &mut factor,
    );
    assert_eq!(factor.to_bits(), 1.0_f64.to_bits());
}

#[test]
fn set_vars_for_solver_zero_nz_returns_ok() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.nz = 0;
    let mut dx = Vec::new();
    assert!(set_vars_for_solver(&mut m, false, &[], &mut dx).is_ok());
}

#[test]
fn set_vars_for_solver_unset_ln_t_start_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    m.ln_t_start.clear();
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("unset ln_t_start must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_t_with_report_ierr_fails() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lnt] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN T fails");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_t_stop_bad_nums_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lnt] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN T with stop_for_bad_nums raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_lum_with_chem_returns_error() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let nvar = m.layout.nvar(true);
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lum] = f64::NAN;
    let err = set_vars_for_solver(&mut m, true, &xh_start, &mut dx)
        .expect_err("NaN lum with stop_for_bad_nums raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_negative_rsp2_w_clamps_to_fix_floor() {
    let mut c = StarControls {
        rsp2_flag: true,
        ..StarControls::default()
    };
    c.rsp2.w_fix_if_neg = 5.0e-5;
    let mut m = synthetic_flag_model(4, c);
    let iw = m.layout.i_w.expect("rsp2 w slot");
    let nvar = m.layout.nvar_hydro;
    let mut xh_start = m.xh_start.clone();
    xh_start[iw] = 1.0e-3;
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iw] = -1.0;
    set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect("negative w clamps to w_fix_if_neg");
    assert_eq!(m.aux.rsp.w[0].to_bits(), 5.0e-5_f64.to_bits());
}

#[test]
fn set_vars_for_solver_nonfinite_rsp2_w_stop_bad_nums_errors() {
    let c = StarControls {
        rsp2_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iw = m.layout.i_w.expect("rsp2 w slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iw] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN w raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_rsp2_hp_stop_bad_nums_errors() {
    let c = StarControls {
        rsp2_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let ihp = m.layout.i_hp.expect("rsp2 hp slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[ihp] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN hp_face raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_v_stop_bad_nums_errors() {
    let c = StarControls {
        v_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iv = m.layout.i_v.expect("v slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iv] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN v raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_u_stop_bad_nums_errors() {
    let c = StarControls {
        u_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iu = m.layout.i_u.expect("u slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iu] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN u raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_alpha_rti_fails() {
    let mut c = StarControls {
        rti_flag: true,
        ..StarControls::default()
    };
    c.output.report_ierr = true;
    let mut m = synthetic_flag_model(4, c);
    let ia = m.layout.i_alpha_rti.expect("alpha_rti slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[ia] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN alpha_rti triggers ConvergenceFailure");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}

#[test]
fn set_vars_for_solver_w_div_wc_clamps_to_magnitude_cap() {
    let c = StarControls {
        w_div_wc_flag: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iwc = m.layout.i_w_div_wc.expect("w_div_wc slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iwc] = 2.0;
    dx[nvar + iwc] = -2.0;
    set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect("out-of-range w_div_wc clamps to +-0.99");
    assert_eq!(m.aux.w_div_wc[0].to_bits(), 0.99_f64.to_bits());
    assert_eq!(m.aux.w_div_wc[1].to_bits(), (-0.99_f64).to_bits());
}

#[test]
fn set_vars_for_solver_nonfinite_w_div_wc_stop_bad_nums_errors() {
    let c = StarControls {
        w_div_wc_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let iwc = m.layout.i_w_div_wc.expect("w_div_wc slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[iwc] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN w_div_wc raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_j_rot_stop_bad_nums_errors() {
    let c = StarControls {
        j_rot_flag: true,
        stop_for_bad_nums: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let ij = m.layout.i_j_rot.expect("j_rot slot");
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[ij] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN j_rot raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_ln_r_during_partials_check_fails() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.aux.doing_check_partials = true;
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lnr] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN ln_r triggers ConvergenceFailure");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}

#[test]
fn set_vars_for_solver_excess_dlogrho_fails_convergence() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
        __cfg.hydro_mtx_max_allowed_abs_dlogrho = 0.05;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lnd] = 0.5;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("excess dlogRho must fail");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}

#[test]
fn set_vars_for_solver_nonfinite_rho_stop_bad_nums_errors() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
        __cfg.hydro_mtx_max_allowed_abs_dlogrho = 1.0e99;
        __cfg.hydro_mtx_min_allowed_logrho = -1.0e99;
        __cfg.hydro_mtx_max_allowed_logrho = 1.0e99;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[m.layout.i_lnd] = f64::NAN;
    let err = set_vars_for_solver(&mut m, false, &xh_start, &mut dx)
        .expect_err("NaN rho with stop_for_bad_nums raises InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_vars_for_solver_min_xa_violation_sets_why_tlim_neg_x() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
        __cfg.min_xa_hard_limit = -1.0e-5;
    }).unwrap();
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[nvar_h] = -0.8;
    let err = set_vars_for_solver(&mut m, true, &xh_start, &mut dx)
        .expect_err("xa below min_xa_hard_limit fails");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
    assert!(m.why_tlim_neg_x);
}

#[test]
fn set_vars_for_solver_sum_xa_violation_fails_without_neg_x_flag() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.output.report_ierr = true;
        __cfg.sum_xa_hard_limit = 1.0e-4;
    }).unwrap();
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let xh_start = m.xh_start.clone();
    let mut dx = vec![0.0; m.nz * nvar];
    dx[nvar_h] = 0.25;
    let err = set_vars_for_solver(&mut m, true, &xh_start, &mut dx)
        .expect_err("sum_xa violation fails");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
    assert!(!m.why_tlim_neg_x);
}

#[test]
fn check_after_converge_zero_nz_returns_ok() {
    let mut m = cached_compact_6().clone();
    m.nz = 0;
    assert!(check_after_converge(&m).is_ok());
}

#[test]
fn check_after_converge_r_center_exceeds_inner_radius_returns_err() {
    let mut m = cached_compact_6().clone();
    let inner = m.nz - 1;
    m.r_center = spyres_math::exp(m.ln_r[inner]) * 1.1;
    let err = check_after_converge(&m).expect_err("r_center > r_nz fails");
    assert!(err.contains("volume < 0"), "{err}");
}

#[test]
fn check_after_converge_inverted_radii_returns_err() {
    let mut m = cached_compact_6().clone();
    m.ln_r[1] = m.ln_r[2] - 0.1;
    let err = check_after_converge(&m).expect_err("inverted ln_r fails");
    assert!(err.contains("negative cell volume"), "{err}");
}

#[test]
fn check_after_converge_high_logt_returns_err() {
    let mut m = cached_compact_6().clone();
    m.ln_t[1] = 13.0 * LN10;
    let err = check_after_converge(&m).expect_err("logT > 12 fails");
    assert!(err.contains("logT > 12"), "{err}");
}

#[test]
fn check_after_converge_low_logt_returns_err() {
    let mut m = cached_compact_6().clone();
    m.ln_t[1] = 0.5 * LN10;
    let err = check_after_converge(&m).expect_err("logT < 1 fails");
    assert!(err.contains("logT < 1"), "{err}");
}

#[test]
fn check_after_converge_high_logrho_returns_err() {
    let mut m = cached_compact_6().clone();
    m.lnd[1] = 13.0 * LN10;
    let err = check_after_converge(&m).expect_err("logRho > 12 fails");
    assert!(err.contains("logRho > 12"), "{err}");
}

#[test]
fn check_after_converge_low_logrho_returns_err() {
    let mut m = cached_compact_6().clone();
    m.lnd[1] = -31.0 * LN10;
    let err = check_after_converge(&m).expect_err("logRho < -30 fails");
    assert!(err.contains("logRho < -30"), "{err}");
}

#[test]
fn check_after_converge_valid_zams_returns_ok() {
    let m = cached_compact_6();
    assert!(check_after_converge(m).is_ok());
}

#[test]
fn rti_check_after_converge_low_energy_damps_negative_u_velocity() {
    let c = StarControls {
        rti_flag: true,
        u_flag: true,
        ..StarControls::default()
    };
    let mut m = compact_zams(6, c);
    m.aux.alpha_rti[1] = 0.5;
    let rti_floor = 1.01 * m.energy[1];
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.rti_energy_floor = rti_floor;
    }).unwrap();
    let vel_init = 10.0 * spyres_math::safe_sqrt(m.energy[1]);
    m.u[1] = -vel_init;
    let iu = m.layout.i_u.expect("u slot");
    m.xh[m.layout.nvar_hydro + iu] = m.u[1];
    let old_lnt = m.ln_t[1];
    rti_check_after_converge(&mut m).expect("rti floor succeeds");
    assert!(m.ln_t[1] > old_lnt);
    assert!(m.u[1] < 0.0);
    assert!(m.u[1].abs() < vel_init);
}

#[test]
fn rti_check_after_converge_low_energy_damps_positive_v_velocity() {
    let c = StarControls {
        rti_flag: true,
        v_flag: true,
        ..StarControls::default()
    };
    let mut m = compact_zams(6, c);
    m.aux.alpha_rti[1] = 0.5;
    let rti_floor = 1.01 * m.energy[1];
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.rti_energy_floor = rti_floor;
    }).unwrap();
    let vel_init = 10.0 * spyres_math::safe_sqrt(m.energy[1]);
    m.v[1] = vel_init;
    let iv = m.layout.i_v.expect("v slot");
    m.xh[m.layout.nvar_hydro + iv] = m.v[1];
    let old_lnt = m.ln_t[1];
    rti_check_after_converge(&mut m).expect("rti v_flag floor succeeds");
    assert!(m.ln_t[1] > old_lnt);
    assert!(m.v[1] > 0.0);
    assert!(m.v[1] < vel_init);
}

// =========================================================================
// Section 2: spyres_star::solver::norms
// =========================================================================

#[test]
fn flailing_tracker_increasing_same_argmax_reports_flailing() {
    let mut tr = FlailingTracker::default();
    tr.shift(0.2, 1, 2);
    tr.shift(0.4, 1, 2);
    assert!(tr.flailing(0.8, 0.1, 1, 2));
}

#[test]
fn flailing_tracker_observe_none_argmax_returns_raw_correction() {
    let mut tr = FlailingTracker::default();
    let val = tr.observe(2, 1.0e-3, 1.5, None);
    assert_eq!(val.to_bits(), 1.5_f64.to_bits());
}

#[test]
fn sizequ_undersized_equ_returns_invalid_input() {
    let m = synthetic_flag_model(4, StarControls::default());
    let err = sizequ(&m, m.layout.nvar_hydro, &[0.0; 2])
        .expect_err("short equ buffer must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn sizequ_ignore_alpha_rti_excludes_rti_residuals() {
    let c = StarControls {
        rti_flag: true,
        convergence_ignore_alpha_rti_residuals: true,
        ..StarControls::default()
    };
    let m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar_hydro;
    let ia = m.layout.i_alpha_rti.expect("alpha_rti slot");
    let mut equ = vec![1.0e-3; m.nz * nvar];
    equ[ia] = 1.0e4;
    let out = sizequ(&m, nvar, &equ).expect("ignore alpha_rti succeeds");
    assert!((out.equ_max - 1.0e-3).abs() < 1.0e-12);
}

#[test]
fn sizequ_nonfinite_equ_check_everything_returns_invalid_input() {
    let c = StarControls {
        do_burn: false,
        do_mix: false,
        solver_check_everything: true,
        ..StarControls::default()
    };
    let m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar_hydro;
    let mut equ = vec![1.0e-3; m.nz * nvar];
    equ[0] = f64::NAN;
    let err = sizequ(&m, nvar, &equ)
        .expect_err("NaN equ with solver_check_everything fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn sizequ_nonfinite_equ_report_ierr_sets_negative_ierr() {
    let mut c = StarControls {
        do_burn: false,
        do_mix: false,
        ..StarControls::default()
    };
    c.output.report_ierr = true;
    let m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar_hydro;
    let mut equ = vec![1.0e-3; m.nz * nvar];
    equ[0] = f64::NAN;
    let out = sizequ(&m, nvar, &equ).expect("NaN sets ierr = -1");
    assert_eq!(out.ierr, -1);
}

#[test]
fn sizequ_chem_residual_dominates_argmax_when_burn_active() {
    let c = StarControls {
        do_burn: true,
        ..StarControls::default()
    };
    let m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let mut equ = vec![1.0e-6; m.nz * nvar];
    equ[nvar + nvar_h] = 0.5;
    let out = sizequ(&m, nvar, &equ).expect("chem residual counted");
    assert_eq!(out.j_max, nvar_h + 1);
    assert_eq!(out.k_max, 2);
}

#[test]
fn sizequ_check_everything_zero_equ_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_check_everything = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let equ = vec![0.0; m.nz * nvar];
    let err = sizequ(&m, nvar, &equ)
        .expect_err("all-zero equ with solver_check_everything fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn sizequ_check_everything_nonzero_equ_returns_exact_norm() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_check_everything = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let equ = vec![0.25; m.nz * nvar];
    let out = sizequ(&m, nvar, &equ).expect("nonzero equ succeeds");
    assert!((out.equ_norm - 0.25).abs() < 1.0e-12);
}

#[test]
fn compute_residual_norms_with_argmax_propagates_sizequ_error() {
    let m = synthetic_flag_model(4, StarControls::default());
    let err = compute_residual_norms_with_argmax(&m, 4, &[0.0]).unwrap_err();
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
}

#[test]
fn size_b_undersized_buffer_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    let mut tr = FlailingTracker::default();
    let err = size_b(&mut m, 4, &[0.0; 2], &[1.0; 16], 1.0, &mut tr)
        .expect_err("short b buffer must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn size_b_missing_xa_start_when_burn_active_returns_invalid_input() {
    let c = StarControls {
        do_burn: true,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    m.xa_start.clear();
    let nvar = m.layout.nvar(true);
    let b = vec![0.0; m.nz * nvar];
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let err = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect_err("missing xa_start must error");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn size_b_excluded_velocities_ignored_in_max_correction() {
    let c = StarControls {
        u_flag: true,
        v_flag: true,
        include_u_in_correction_limits: false,
        include_v_in_correction_limits: false,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar_hydro;
    let iu = m.layout.i_u.expect("u slot");
    let iv = m.layout.i_v.expect("v slot");
    let mut b = vec![0.0; m.nz * nvar];
    b[iu] = 1.0e5;
    b[iv] = -1.0e5;
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let out = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect("excluded u/v are skipped");
    assert_eq!(out.max_correction.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn size_b_nonfinite_hydro_stop_bad_nums_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let mut b = vec![0.0; m.nz * nvar];
    b[0] = f64::NAN;
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let err = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect_err("NaN in b with stop_for_bad_nums fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn size_b_nonfinite_trace_species_report_ierr_sets_negative_ierr() {
    let mut c = StarControls {
        do_mix: true,
        correction_xa_limit: 1.0e-5,
        ..StarControls::default()
    };
    c.output.report_ierr = true;
    let mut m = synthetic_flag_model(4, c);
    m.xa_start.fill(1.0e-8);
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let mut b = vec![0.0; m.nz * nvar];
    b[nvar_h] = f64::NAN;
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let out = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect("NaN chem returns ierr = -1");
    assert_eq!(out.ierr, -1);
}

#[test]
fn size_b_chem_var_included_updates_max_var_index() {
    let c = StarControls {
        do_mix: true,
        ignore_species_in_max_correction: false,
        correction_xa_limit: 1.0e-6,
        ..StarControls::default()
    };
    let mut m = synthetic_flag_model(4, c);
    let nvar = m.layout.nvar(true);
    let nvar_h = m.layout.nvar_hydro;
    let mut b = vec![1.0e-4; m.nz * nvar];
    b[nvar_h] = 0.2;
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let out = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect("chem max included in size_b");
    assert_eq!(out.max_var, nvar_h + 1);
}

#[test]
fn size_b_show_correction_info_nonzero_succeeds() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_show_correction_info = true;
    }).unwrap();
    m.aux.solver_iter = 1;
    let nvar = m.layout.nvar_hydro;
    let b = vec![1.0e-2; m.nz * nvar];
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let out = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect("show_correction_info prints and succeeds");
    assert!(out.correction_norm > 0.0);
}

#[test]
fn size_b_show_correction_info_zero_b_returns_invalid_input() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_show_correction_info = true;
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let b = vec![0.0; m.nz * nvar];
    let xs = vec![1.0; m.nz * nvar];
    let mut tr = FlailingTracker::default();
    let err = size_b(&mut m, nvar, &b, &xs, 1.0, &mut tr)
        .expect_err("all-zero b with show_correction_info errors");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn compute_model_correction_norms_in_solver_propagates_size_b_error() {
    let m = synthetic_flag_model(4, StarControls::default());
    let mut tr = FlailingTracker::default();
    let err = compute_model_correction_norms_in_solver(
        &m,
        4,
        m.layout.nvar_hydro,
        &[0.0],
        Some((2, 1.0, &mut tr)),
    )
    .unwrap_err();
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
}

#[test]
fn active_gold_level_relax_mode_gates_on_flag_only_temperature_bound() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.aux.doing_relax = true;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.relax_use_gold_tolerances = false;
    }).unwrap();
    assert_eq!(active_gold_level(&m), 0);

    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.relax_use_gold_tolerances = true;
        __cfg.relax_maxt_for_gold_tolerances = 1.0e8;
    }).unwrap();
    assert_eq!(active_gold_level(&m), 1);

    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.relax_maxt_for_gold_tolerances = 1.0;
    }).unwrap();
    assert_eq!(active_gold_level(&m), 0);
}

#[test]
fn active_gold_level_evolution_mode_gates_on_max_t_for_gold() {
    let mut m = synthetic_flag_model(4, StarControls::default());
    m.aux.doing_relax = false;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.use_gold_tolerances = true;
        __cfg.steps_before_use_gold_tolerances = 0;
    }).unwrap();
    m.model_number = 5;
    m.init_model_number = 0;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.max_t_for_gold_tolerances = 1.0e8;
    }).unwrap();
    assert_eq!(active_gold_level(&m), 1);

    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.max_t_for_gold_tolerances = 1.0;
    }).unwrap();
    assert_eq!(active_gold_level(&m), 0);
}

#[test]
fn residual_tolerance_schedule_relax_overrides_nonzero_norms() {
    let c = StarControls {
        relax_iter_for_resid_tol2: 0,
        relax_iter_for_resid_tol3: 8,
        relax_tol_residual_norm1: 1.0e-5,
        relax_tol_max_residual1: 2.0e-4,
        relax_tol_residual_norm2: 3.0e-5,
        relax_tol_max_residual2: 4.0e-4,
        relax_tol_residual_norm3: 5.0e-5,
        relax_tol_max_residual3: 6.0e-4,
        ..StarControls::default()
    };
    let sched = residual_tolerance_schedule(&c, true, 0);
    assert_eq!(sched.2.to_bits(), 1.0e-5_f64.to_bits());
    assert_eq!(sched.4.to_bits(), 3.0e-5_f64.to_bits());
    assert_eq!(sched.6.to_bits(), 5.0e-5_f64.to_bits());
}

// =========================================================================
// Section 3: spyres_star::solver::test_partials
// =========================================================================

#[test]
fn run_solver_test_partials_k_beyond_nz_returns_invalid_input() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_k = 100;
        __cfg.solver_test_partials_dx_0 = 1.0e-5;
        __cfg.solver_test_partials_equ_name = String::from("lnP");
        __cfg.solver_test_partials_var_name = String::from("lnd");
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let x_scale = compute_x_scale(&m, false);
    let xh_start = m.xh_start.clone();
    let mut solver_dx = vec![0.0; m.nz * nvar];
    let mut sys = HenyeySystem::new(m.nz, nvar, x_scale);
    let err = run_solver_test_partials(
        &mut m,
        false,
        &mut sys,
        &xh_start,
        &mut solver_dx,
    )
    .expect_err("k beyond nz must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn run_solver_test_partials_k_low_range_evaluates_subset() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_k = -1;
        __cfg.solver_test_partials_k_low = 2;
        __cfg.solver_test_partials_k_high = 3;
        __cfg.solver_test_partials_dx_0 = 1.0e-5;
        __cfg.solver_test_partials_equ_name = String::from("lnP");
        __cfg.solver_test_partials_var_name = String::from("lnd");
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let x_scale = compute_x_scale(&m, false);
    let xh_start = m.xh_start.clone();
    let mut solver_dx = vec![0.0; m.nz * nvar];
    let mut sys = HenyeySystem::new(m.nz, nvar, x_scale);
    assert_done_test_partials(run_solver_test_partials(
        &mut m,
        false,
        &mut sys,
        &xh_start,
        &mut solver_dx,
    ));
}

#[test]
fn run_solver_test_partials_show_dx_chem_line_formats_with_start() {
    let mut m = cached_compact_6().clone();
    m.solver_call_number = 1;
    m.aux.solver_iter = 1;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_call_number = 1;
        __cfg.solver_test_partials_iter_number = 1;
        __cfg.solver_test_partials_show_dx_var_name = String::from("h1");
    }).unwrap();
    let res = run_partials_pair(&mut m, true, "lnP", "lnd");
    assert_done_test_partials(res);
}

#[test]
fn run_solver_test_partials_show_dx_hydro_line_formats_with_start() {
    let mut m = cached_compact_6().clone();
    m.solver_call_number = 1;
    m.aux.solver_iter = 1;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_call_number = 1;
        __cfg.solver_test_partials_iter_number = 1;
        __cfg.solver_test_partials_show_dx_var_name = String::from("lnd");
    }).unwrap();
    assert_done_test_partials(run_partials_pair(&mut m, false, "lnP", "lnd"));
}

#[test]
fn run_solver_test_partials_named_lne_versus_lnt_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(&mut m, false, "lnE", "lnT"));
}

#[test]
fn run_solver_test_partials_named_eps_nuc_versus_lnd_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m, false, "eps_nuc", "lnd",
    ));
}

#[test]
fn run_solver_test_partials_named_opacity_versus_lnt_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m, false, "opacity", "lnT",
    ));
}

#[test]
fn run_solver_test_partials_named_non_nuc_neu_versus_lnt_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m,
        false,
        "non_nuc_neu",
        "lnT",
    ));
}

#[test]
fn run_solver_test_partials_named_gradt_versus_w_div_wc_completes() {
    let c = StarControls {
        rotation_flag: true,
        w_div_wc_flag: true,
        ..StarControls::default()
    };
    let mut m = compact_zams(6, c);
    assert_done_test_partials(run_partials_pair(
        &mut m, false, "gradT", "w_div_wc",
    ));
}

#[test]
fn run_solver_test_partials_named_mlt_vc_versus_lnd_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m, false, "mlt_vc", "lnd",
    ));
}

#[test]
fn run_solver_test_partials_named_grad_ad_versus_lnt_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m, false, "grad_ad", "lnT",
    ));
}

#[test]
fn run_solver_test_partials_named_lnp_chem_partial_completes() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_sink_name = String::from("he4");
    }).unwrap();
    assert_done_test_partials(run_partials_pair(&mut m, true, "lnP", "h1"));
}

#[test]
fn run_solver_test_partials_real_equ_l_versus_l_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(&mut m, false, "equL", "L"));
}

#[test]
fn run_solver_test_partials_real_equ_chem_subtracts_sink_blk() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_sink_name = String::from("he4");
    }).unwrap();
    assert_done_test_partials(run_partials_pair(&mut m, true, "equ_h1", "h1"));
}

#[test]
fn run_solver_test_partials_unknown_var_name_still_completes() {
    let mut m = cached_compact_6().clone();
    assert_done_test_partials(run_partials_pair(
        &mut m,
        false,
        "equL",
        "no_such_var",
    ));
}

#[test]
fn run_solver_test_partials_chem_var_bad_sink_fails_early() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_sink_name = String::from("lnd");
    }).unwrap();
    let err = run_partials_pair(&mut m, true, "lnP", "h1")
        .expect_err("hydro sink for chem var must fail");
    assert!(!format!("{err}").contains("done solver_test_partials"));
}

#[test]
fn run_solver_test_partials_chem_var_empty_sink_fails_in_dfridr() {
    let mut m = cached_compact_6().clone();
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_sink_name = String::new();
    }).unwrap();
    let err = run_partials_pair(&mut m, true, "lnP", "h1")
        .expect_err("empty sink for chem var must fail inside dfridr_func");
    assert!(!format!("{err}").contains("done solver_test_partials"));
}

#[test]
fn run_solver_test_partials_hook_mode_unset_var_returns_invalid_input() {
    let mut m = cached_compact_6().clone();
    m.aux.solver_test_partials_var = 0;
    let err = run_partials_pair(&mut m, false, "", "")
        .expect_err("hook mode with var = 0 must fail");
    assert!(format!("{err}").contains("failed solver_test_partials"));
}

#[test]
fn run_solver_test_partials_hook_mode_hydro_var_completes() {
    let mut m = cached_compact_6().clone();
    m.aux.solver_test_partials_var = 1;
    m.aux.solver_test_partials_val = m.opacity[2];
    m.aux.solver_test_partials_dval_dx = 0.0;
    assert_done_test_partials(run_partials_pair(&mut m, false, "", ""));
}

#[test]
fn run_solver_test_partials_hook_mode_chem_bad_sink_fails_early() {
    let mut m = cached_compact_6().clone();
    let nvar_h =
        i64::try_from(m.layout.nvar_hydro).expect("nvar_hydro fits i64");
    m.aux.solver_test_partials_var = nvar_h + 1;
    m.aux.solver_test_partials_dx_sink = 1;
    let err = run_partials_pair(&mut m, true, "", "")
        .expect_err("hook chem var with hydro sink must fail");
    assert!(!format!("{err}").contains("done solver_test_partials"));
}

#[test]
fn run_solver_test_partials_dfridr_huge_dx_fails_setmatrix() {
    let mut m = cached_compact_6().clone();
    m.aux.solver_iter = 1;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.solver_test_partials_k = 3;
        __cfg.solver_test_partials_dx_0 = 100.0;
        __cfg.solver_test_partials_equ_name = String::from("equL");
        __cfg.solver_test_partials_var_name = String::from("lnT");
    }).unwrap();
    let nvar = m.layout.nvar_hydro;
    let x_scale = compute_x_scale(&m, false);
    let xh_start = m.xh_start.clone();
    let mut solver_dx = vec![0.0; m.nz * nvar];
    let mut sys = HenyeySystem::new(m.nz, nvar, x_scale);
    let err = run_solver_test_partials(
        &mut m,
        false,
        &mut sys,
        &xh_start,
        &mut solver_dx,
    )
    .expect_err("huge perturbation triggers setmatrix error");
    assert!(!format!("{err}").contains("done solver_test_partials"));
}

#[test]
fn run_solver_test_partials_retriable_first_eval_returns_ok_message() {
    let mut m = cached_compact_6().clone();
    m.aux.solver_iter = 1;
    m.override_controls_with("test:cov4a2_solver_norms_partials", "test setup", |__cfg| {
        __cfg.hydro_mtx_min_allowed_logrho = 10.0;
    }).unwrap();
    let out = run_partials_pair(&mut m, false, "equL", "lnT")
        .expect("retriable first do_equations returns Ok message");
    assert_eq!(out, "solver_test_partials returned ierr /= 0");
}
