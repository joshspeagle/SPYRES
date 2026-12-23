// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#345` (`COV4a-1`) single-condition tests for `io/history/eval.rs`,
//! `io/profile/eval.rs`, `io/profile_getval_extra.rs`, and `io/terminal.rs`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use spyres_const::{
    MixingType, FOUR_PI, LN10, L_SUN, M_SUN, ONE_THIRD, PI, R_SUN, SECDAY,
    SECYER,
};
use spyres_math::{exp, exp10, pow, safe_log10};
use spyres_net::types::NetGeneralInfo;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::evolve::timestep::TLIM_BINARY;
use spyres_star::hydro::rotation::{
    eval_fp_ft, set_rotation_info, use_xh_to_update_i_rot_and_j_rot,
};
use spyres_star::inlist::runner::{DefaultStarExtras, StarExtras};
use spyres_star::io::history::names::{
    check_number_of_history_columns, define_history_names,
    get1_hist_value as hist_names_get1,
};
use spyres_star::io::history::{
    evaluate_star_history_row, get_history_values, get_iso_val,
    parse_star_history_columns, star_get_history_output,
    star_get_history_output_with_columns, HistoryColumnSpec, MesaCellValue,
};
use spyres_star::io::profile::{
    format_star_profile_text_with_eval_extras,
    parse_star_profile_columns_with_net, ProfileColumnSpec, ProfileEvalExtras,
    RateProfileKind,
};
use spyres_star::io::profile_getval_extra::{
    am_nu_factor_at, do1_profile_spec,
    do_get_data_for_profile_columns_with_extras, get_brunt_n_div_r_integral,
    get_dlog_eps_dlogp, get_dlogx_dlogp, get_k_r_integral, get_l_vel,
    get_profile_id, get_profile_val, if_rot, if_rot_ad, ABUNDANCE_OFFSET,
    ADD_ABUNDANCES, ADD_LOG_ABUNDANCES, CATEGORY_OFFSET, DIFFUSION_DX_OFFSET,
    DIFFUSION_D_OFFSET, EDV_OFFSET, EPS_NEU_RATE_OFFSET, EPS_NUC_RATE_OFFSET,
    EXTRA_DIFFUSION_FACTOR_OFFSET, EXTRA_OFFSET, IONIZATION_OFFSET,
    LOG_ABUNDANCE_OFFSET, LOG_CONCENTRATION_OFFSET, LOG_G_RAD_OFFSET,
    MAX_PROFILE_OFFSET, RAW_RATE_OFFSET, SCREENED_RATE_OFFSET,
    TYPICAL_CHARGE_OFFSET, V_RAD_OFFSET, XADOT_OFFSET, XAPREV_OFFSET,
};
use spyres_star::io::report::{
    center_value, csound_face_at, eval_upstream_omega_crit,
    surface_avg_x_by_name,
};
use spyres_star::io::terminal::{
    after_evolve_terminal_output, do_terminal_summary, get1_hist_value,
    get_history_info_terminal, output_terminal_header, output_terminal_summary,
    trace_history_needs_get1, write_retry_reason, write_terminal_header,
    write_terminated_evolution, BinaryHistoryValues, HistoryValueSources,
};
use spyres_star::micro::micro::resolve_model_net;
use spyres_star::state::aux_hooks::{ResultReason, TerminalOutputTarget};
use spyres_star::state::star_ad::StarAdOrder1;
use spyres_star::state::zone_rates::save_rates_into;
use spyres_star::{
    change_model_network, load_zams_model, set_hydro_vars, StarModel,
};

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_cov4a1_ioterm_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("mkdir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct CustomTraceExtras {
    cols: Vec<(String, f64)>,
}

impl StarExtras for CustomTraceExtras {
    fn extra_history_columns(
        &self,
        _m: &StarModel,
    ) -> Result<Vec<(String, f64)>, spyres_star::StarError> {
        Ok(self.cols.clone())
    }
}

fn cached_zams_base() -> &'static StarModel {
    static BASE: OnceLock<StarModel> = OnceLock::new();
    BASE.get_or_init(|| {
        let ctrl = StarControls {
            initial_mass: 1.5,
            initial_z: 0.02,
            zbase: 0.02,
            rotation_flag: true,
            calculate_brunt_n2: true,
            calculate_brunt_b: true,
            ..StarControls::default()
        };
        load_zams_model(ctrl, StarJobControls::default()).expect("zams")
    })
}

fn hydrate_star_model(mut m: StarModel) -> StarModel {
    m.dt = m.dt_next.max(1.0e5 * SECYER);
    m.model_number = 7;
    let nz = m.nz;
    for k in 0..nz {
        m.aux.r_equatorial[k] = eval_fp_ft(m.r[k], m.aux.w_div_wc[k]).3;
        let wc = eval_upstream_omega_crit(&m, k);
        m.omega[k] = 0.25 * wc;
    }
    use_xh_to_update_i_rot_and_j_rot(&mut m);
    set_rotation_info(&mut m, false);
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut m).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut m);
    m.save_start_values().expect("save_start_values");
    m.save_old_values();
    populate_all_optional_profile_vecs(&mut m);
    m
}

fn cached_rich_model() -> &'static StarModel {
    static RICH: OnceLock<StarModel> = OnceLock::new();
    RICH.get_or_init(|| {
        let mut m = cached_zams_base().clone();
        change_model_network(&mut m, "approx21.net", None).expect("approx21");
        hydrate_star_model(m)
    })
}

fn cached_basic_model() -> &'static StarModel {
    static BASIC: OnceLock<StarModel> = OnceLock::new();
    BASIC.get_or_init(|| hydrate_star_model(cached_zams_base().clone()))
}

fn cached_rich_net() -> &'static NetGeneralInfo {
    static NET: OnceLock<Arc<NetGeneralInfo>> = OnceLock::new();
    NET.get_or_init(|| resolve_model_net(cached_rich_model()).expect("net"))
        .as_ref()
}

fn rich_star_model() -> StarModel {
    cached_rich_model().clone()
}

fn basic_star_model() -> StarModel {
    cached_basic_model().clone()
}

fn fill_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

fn populate_all_optional_profile_vecs(m: &mut StarModel) {
    populate_micro_mixing_vecs(m);
    populate_rot_diff_rti_vecs(m);
    populate_rsp_vecs(m);
}

fn populate_micro_mixing_vecs(m: &mut StarModel) {
    let nz = m.nz;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.op_split_burn = true;
        __cfg.mlt_pturb_factor = 0.1;
        __cfg.do_element_diffusion = true;
        __cfg.rti_flag = true;
        __cfg.am_nu_rot_flag = true;
    }).unwrap();
    m.aux.okay_to_set_mlt_vc = true;
    fill_vec(&mut m.aux.mixing.d_mix_non_rotation, nz, 1.0e8);
    fill_vec(
        &mut m.aux.mixing.mlt_mixing_type,
        nz,
        MixingType::ConvectiveMixing,
    );
    fill_vec(&mut m.aux.mixing.mlt_mixing_length, nz, 1.0e9);
    fill_vec(&mut m.aux.mixing.mlt_gradt, nz, 0.4);
    fill_vec(&mut m.aux.mixing.y_face, nz, 0.01);
    fill_vec(&mut m.aux.mixing.grada_face, nz, 0.4);
    fill_vec(&mut m.aux.mixing.gradt_sub_grada, nz, 0.01);
    fill_vec(&mut m.aux.mixing.l_conv, nz, 1.0e32);
    fill_vec(&mut m.aux.mixing.tdc_num_iters, nz, 2);
    fill_vec(&mut m.aux.mixing.dvc_dt_tdc, nz, 1.0e-3);
    fill_vec(&mut m.aux.mlt_vc_old, nz, 1.0e4);
    fill_vec(&mut m.aux.mixing.sig_raw, nz, 1.0e20);
    fill_vec(&mut m.aux.mixing.superad_reduction_factor, nz, 1.0);
    fill_vec(&mut m.aux.mixing.gradt_excess_effect, nz, 0.05);
    fill_vec(&mut m.aux.nonnucneu_channels, nz, [1.0e-5; 5]);
    fill_vec(&mut m.aux.ergs_error, nz, 1.0e20);
    fill_vec(&mut m.aux.kap_frac, nz, [0.25; 4]);
    fill_vec(&mut m.aux.kap_frac_op_mono, nz, 0.0);
    fill_vec(&mut m.aux.dr_div_csound, nz, 10.0);
    fill_vec(&mut m.aux.dpdr_info, nz, 1.0);
    fill_vec(&mut m.aux.drhodr_info, nz, 1.0);
    fill_vec(&mut m.aux.dpdr_drhodr_info, nz, 1.0);
    fill_vec(&mut m.aux.burn_avg_epsnuc, nz, 1.0);
    fill_vec(&mut m.aux.burn_num_iters, nz, 1);
    fill_vec(&mut m.aux.extra_heat, nz, 1.0);
    fill_vec(&mut m.eps_nuc_start, nz, 1.0);
    fill_vec(&mut m.mu_start, nz, 0.6);
    fill_vec(&mut m.aux.brunt_n2_composition_term, nz, 1.0e-8);
    m.aux.total_energy_integrals_start =
        Some([-1.0e48, -2.0e48, 1.0e40, 1.0e38, 0.0, -1.0e48]);
    m.aux.step_hist.total_energy_end = -1.0e48;
    m.aux.step_hist.total_internal_energy_end = 1.0e48;
}

fn populate_rot_diff_rti_vecs(m: &mut StarModel) {
    let nz = m.nz;
    fill_vec(&mut m.aux.p_face_ad, nz, StarAdOrder1::constant(1.0e12));
    fill_vec(&mut m.aux.u_face_ad, nz, StarAdOrder1::constant(1.0e4));
    fill_vec(&mut m.aux.v_div_csound, nz, 0.1);
    fill_vec(&mut m.aux.fp_rot, nz, 1.0);
    fill_vec(&mut m.aux.ft_rot, nz, 1.0);
    fill_vec(&mut m.aux.am_nu_j, nz, 1.0e8);
    fill_vec(&mut m.aux.am_nu_non_rot, nz, 1.0e7);
    fill_vec(&mut m.aux.am_nu_omega, nz, 1.0e7);
    fill_vec(&mut m.aux.am_nu_rot, nz, 1.0e7);
    fill_vec(&mut m.aux.am_sig_j, nz, 1.0e20);
    fill_vec(&mut m.aux.am_sig_omega, nz, 1.0e20);
    fill_vec(&mut m.aux.rotmix.omega_shear, nz, 1.0e-5);
    fill_vec(&mut m.aux.rotmix.d_omega, nz, 1.0e7);
    fill_vec(&mut m.aux.rotmix.domega_dlnr, nz, 1.0e-6);
    fill_vec(&mut m.aux.rotmix.dynamo_b_r, nz, 100.0);
    fill_vec(&mut m.aux.rotmix.dynamo_b_phi, nz, 200.0);
    fill_vec(&mut m.aux.rotmix.richardson_number, nz, 1.0);
    let n_zx = nz * m.species;
    fill_vec(&mut m.aux.edv, n_zx, 1.0e-4);
    fill_vec(&mut m.aux.extra_diffusion_factor, n_zx, 1.0);
    fill_vec(&mut m.aux.e_field, nz, 1.0e-8);
    fill_vec(&mut m.aux.g_field_element_diffusion, nz, 1.0e3);
    fill_vec(&mut m.aux.diffusion_d_self, n_zx, 1.0e2);
    fill_vec(&mut m.aux.typical_charge, n_zx, 1.0);
    fill_vec(&mut m.aux.v_rad, n_zx, 1.0e-3);
    fill_vec(&mut m.aux.g_rad, n_zx, 1.0e2);
    fill_vec(&mut m.aux.diffusion_dx, n_zx, 1.0e-6);
    fill_vec(&mut m.aux.eps_diffusion, nz, 1.0e-5);
    fill_vec(&mut m.aux.eps_wd_sedimentation, nz, 1.0e-6);
    fill_vec(&mut m.aux.eps_phase_separation, nz, 0.0);
    fill_vec(&mut m.aux.alpha_rti, nz, 0.1);
    fill_vec(&mut m.aux.eta_rti, nz, 1.0e6);
    fill_vec(&mut m.aux.boost_for_eta_rti, nz, 1.0);
    fill_vec(&mut m.aux.etamid_rti, nz, 1.0e6);
    fill_vec(&mut m.aux.sig_rti, nz, 1.0e15);
    fill_vec(&mut m.aux.sigmid_rti, nz, 1.0e15);
    fill_vec(&mut m.aux.dedt_rti, nz, 1.0e-4);
    fill_vec(&mut m.aux.dudt_rti, nz, 1.0e-4);
    fill_vec(&mut m.aux.rti_du_diffusion_kick, nz, 1.0e2);
    fill_vec(&mut m.aux.source_plus_alpha_rti, nz, 1.0e-3);
    fill_vec(&mut m.aux.source_minus_alpha_rti, nz, 0.0);
}

fn populate_rsp_vecs(m: &mut StarModel) {
    let nz = m.nz;
    m.aux.rsp.resize(nz);
    for k in 0..nz {
        m.aux.rsp.et_rsp[k] = 1.0e8;
        m.aux.rsp.erad_rsp[k] = 1.0e10;
        m.aux.rsp.fr_rsp[k] = 1.0e10;
        m.aux.rsp.lc_rsp[k] = 1.0e32;
        m.aux.rsp.lt_rsp[k] = 1.0e31;
        m.aux.rsp.ptrb_rsp[k] = 1.0e8;
        m.aux.rsp.pvsc_rsp[k] = 1.0e7;
        m.aux.rsp.hp_face[k] = 1.0e9;
        m.aux.rsp.y_face_rsp[k] = 1.0e-2;
        m.aux.rsp.pii_rsp[k] = 1.0e2;
        m.aux.rsp.chi_rsp[k] = 1.0e2;
        m.aux.rsp.coupl_rsp[k] = 1.0;
        m.aux.rsp.eq_rsp[k] = 1.0;
        m.aux.rsp.qq_rsp[k] = 1.0;
        m.aux.rsp.source_rsp[k] = 1.0;
        m.aux.rsp.damp_rsp[k] = 1.0;
        m.aux.rsp.dampr_rsp[k] = 1.0;
        m.aux.rsp.uq_rsp[k] = 1.0;
    }
}

fn assert_close(got: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (got - expected).abs() <= rel_tol * scale,
        "{label}: got {got}, expected {expected} (tol={rel_tol})"
    );
}

fn history_raw_map(
    m: &StarModel,
    list: &str,
) -> BTreeMap<String, MesaCellValue> {
    let specs = parse_star_history_columns(list, None, m)
        .unwrap_or_else(|e| panic!("parse history columns failed: {e}"));
    let cells = evaluate_star_history_row(m, &specs)
        .unwrap_or_else(|e| panic!("evaluate_star_history_row failed: {e}"));
    let mut out = BTreeMap::new();
    for (sp, (_, cell)) in specs.iter().zip(cells) {
        let name = sp.column_name();
        let val = cell.as_f64();
        assert!(val.is_finite(), "non-finite history col {name}: {val}");
        out.insert(name, cell);
    }
    out
}

fn history_map(m: &StarModel, list: &str) -> BTreeMap<String, f64> {
    history_raw_map(m, list)
        .into_iter()
        .map(|(k, v)| (k, v.as_f64()))
        .collect()
}

fn cell_int(cells: &BTreeMap<String, MesaCellValue>, key: &str) -> i64 {
    match cells.get(key).unwrap_or_else(|| panic!("missing {key}")) {
        MesaCellValue::Int(v) => *v,
        MesaCellValue::Float(v) => panic!("expected Int for {key}, got {v}"),
    }
}

fn cell_usize(cells: &BTreeMap<String, MesaCellValue>, key: &str) -> usize {
    usize::try_from(cell_int(cells, key))
        .unwrap_or_else(|_| panic!("negative {key}"))
}

fn profile_map(
    m: &StarModel,
    list: &str,
    extra_cols: &[(&str, &[f64])],
    extras: &ProfileEvalExtras<'_>,
) -> BTreeMap<String, Vec<f64>> {
    let specs = parse_star_profile_columns_with_net(list, None, extras.net)
        .unwrap_or_else(|e| panic!("parse profile failed: {e}"));
    let data = do_get_data_for_profile_columns_with_extras(
        m, &specs, extra_cols, extras,
    )
    .unwrap_or_else(|e| panic!("do_get_data failed: {e}"));
    assert_eq!(data.n_rows, m.nz);
    let mut out = BTreeMap::new();
    for (name, vals) in data.names.into_iter().zip(data.vals) {
        assert_eq!(vals.len(), m.nz, "row mismatch for {name}");
        for (k, &v) in vals.iter().enumerate() {
            assert!(v.is_finite(), "non-finite {name}[{k}]: {v}");
        }
        out.insert(name, vals);
    }
    out
}

fn populate_test_zone_rates(m: &mut StarModel, net: &NetGeneralInfo) {
    let nr = net.num_reactions;
    m.zone_rates.ensure(m.nz, nr);
    let st = m.zone_rates.stride();
    let raw = vec![2.0_f64; nr];
    let screened = vec![3.0_f64; nr];
    let eps_nuc = vec![5.0_f64; nr];
    let eps_neu = vec![7.0_f64; nr];
    for k in 0..m.nz {
        save_rates_into(
            &mut m.zone_rates.data[k * st..(k + 1) * st],
            nr,
            &raw,
            &screened,
            &eps_nuc,
            &eps_neu,
        );
    }
}

fn setup_kr_evanescent_model() -> (StarModel, f64, usize, usize) {
    let mut m = rich_star_model();
    let nz = m.nz;
    let l2 = 2.0_f64;
    let sl2_at = |model: &StarModel, k0: usize| -> f64 {
        let cs = csound_face_at(model, k0);
        l2 * cs * cs / (model.r[k0] * model.r[k0])
    };
    let sl_surf = sl2_at(&m, 1).sqrt();
    let sl_mid = sl2_at(&m, nz / 2).sqrt();
    let omega = f64::midpoint(sl_surf, sl_mid);
    let omega2 = omega * omega;
    let nu_max = 1.0e6 * omega / (2.0 * PI);
    let k_inner_0 = 3 * nz / 4;
    m.brunt_n2[..k_inner_0].fill(0.1 * omega2);
    m.brunt_n2[k_inner_0..].fill(4.0 * omega2);
    let k_outer = (3..=nz)
        .find(|&k1| sl2_at(&m, k1 - 1) > omega2)
        .expect("k_outer");
    let k_inner = k_inner_0 + 1;
    assert!(k_inner > k_outer + 2);
    (m, nu_max, k_outer, k_inner)
}

// ---------------------------------------------------------------------------
// History scalar, nuclide, and API tests (`io/history/eval.rs`)
// ---------------------------------------------------------------------------

#[test]
fn history_eval_step_counters_match_step_hist() {
    let m = rich_star_model();
    let cols = "\
species\nnum_retries\nretries\ntotal_step_attempts\ntotal_step_retries\n\
total_step_redos\ntotal_steps_taken\ntotal_steps_finished\n\
total_relax_step_attempts\ntotal_relax_step_retries\n\
total_relax_step_redos\ntotal_relax_steps_taken\n\
total_relax_steps_finished\n";
    let cells = history_raw_map(&m, cols);
    let sh = &m.aux.step_hist;
    assert_eq!(cell_usize(&cells, "species"), m.species);
    assert_eq!(cell_usize(&cells, "num_retries"), m.num_retries);
    assert_eq!(cell_usize(&cells, "retries"), m.num_retries);
    assert_eq!(
        cell_int(&cells, "total_steps_taken"),
        sh.total_step_attempts - sh.total_step_retries - sh.total_step_redos
    );
    assert_eq!(
        cell_int(&cells, "total_relax_steps_taken"),
        sh.total_relax_step_attempts
            - sh.total_relax_step_retries
            - sh.total_relax_step_redos
    );
}

#[test]
fn history_eval_solver_counters_match_run_counters() {
    let m = rich_star_model();
    let cols = "\
total_num_solver_iterations\ntotal_num_solver_calls_made\n\
avg_skipped_setvars_per_step\navg_setvars_per_step\n\
avg_solver_setvars_per_step\ntotal_num_solver_relax_calls_failed\n\
TDC_num_cells\nnum_hydro_splits\nburn_solver_maxsteps\n\
rotation_solver_steps\ndiffusion_solver_steps\ndiffusion_solver_iters\n";
    let cells = history_raw_map(&m, cols);
    let sh = &m.aux.step_hist;
    let rc = &m.run_counters;
    assert_eq!(
        cell_int(&cells, "total_num_solver_relax_calls_failed"),
        rc.total_num_solver_relax_calls_made
            - rc.total_num_solver_relax_calls_converged
    );
    assert_eq!(cell_usize(&cells, "TDC_num_cells"), m.nz);
    assert_eq!(
        cell_usize(&cells, "burn_solver_maxsteps"),
        sh.burn_max_num_substeps
    );
    assert_eq!(
        cell_usize(&cells, "num_hydro_splits"),
        m.aux.num_hydro_splits
    );
}

#[test]
fn history_eval_runtime_timers_match_run_counters() {
    let m = rich_star_model();
    let r = history_map(&m, "tau_QHSE_yrs\nelapsed_time\n");
    assert_close(
        r["tau_QHSE_yrs"],
        m.run_counters.max_qhse_time_scale / SECYER,
        1.0e-14,
        "tau_QHSE_yrs",
    );
    assert_close(
        r["elapsed_time"],
        m.run_counters.total_elapsed_time,
        1.0e-14,
        "elapsed_time",
    );
}

#[test]
fn history_eval_cpt_absmdot_div_l_columns_match_selected_zone() {
    let mut m = rich_star_model();
    m.run_counters.k_for_test_cpt_absmdot_div_l = 2;
    let r = history_map(
        &m,
        "k_for_test_CpT_absMdot_div_L\nq_for_test_CpT_absMdot_div_L\n\
         logxq_for_test_CpT_absMdot_div_L\n",
    );
    assert_close(r["k_for_test_CpT_absMdot_div_L"], 2.0, 0.0, "k_cpt");
    assert_close(r["q_for_test_CpT_absMdot_div_L"], m.q[1], 1.0e-14, "q_cpt");
    assert_close(
        r["logxq_for_test_CpT_absMdot_div_L"],
        safe_log10(m.dq[0]),
        1.0e-14,
        "logxq_cpt",
    );
}

#[test]
fn history_eval_center_velocity_columns_match_zero_v_center() {
    let m = rich_star_model();
    let r = history_map(&m, "v_center\nv_center_kms\ninfall_div_cs\n");
    assert_close(r["v_center"], m.v_center, 1.0e-14, "v_center");
    assert_close(
        r["v_center_kms"],
        m.v_center * 1.0e-5,
        1.0e-14,
        "v_center_kms",
    );
    assert_close(r["infall_div_cs"], 0.0, 0.0, "infall_div_cs");
}

#[test]
fn history_eval_center_infall_columns_match_negative_v_center() {
    let mut m = rich_star_model();
    m.v_center = -2.5e6;
    let r = history_map(&m, "v_center\nv_center_kms\ninfall_div_cs\n");
    let expected_mach = -m.v_center / m.csound[m.nz - 1];
    assert_close(r["v_center_kms"], -25.0, 1.0e-14, "v_center_kms");
    assert_close(r["infall_div_cs"], expected_mach, 1.0e-14, "infall_div_cs");
}

#[test]
fn history_eval_star_mass_grav_div_mass_matches_ratio() {
    let m = rich_star_model();
    let r = history_map(&m, "star_mass_grav_div_mass\n");
    assert_close(
        r["star_mass_grav_div_mass"],
        m.m_grav[0] / m.m[0],
        1.0e-14,
        "grav_div_mass",
    );
}

#[test]
fn history_eval_e_thermal_matches_zone_sum() {
    let m = rich_star_model();
    let r = history_map(&m, "e_thermal\n");
    let e_th: f64 = (0..m.nz).map(|k| m.dm[k] * m.t[k] * m.cp[k]).sum();
    assert_close(r["e_thermal"], e_th, 1.0e-14, "e_thermal");
}

#[test]
fn history_eval_total_angular_momentum_matches_j_rot_integral() {
    let m = rich_star_model();
    let r = history_map(&m, "total_angular_momentum\n");
    let j_tot: f64 = (0..m.nz).map(|k| m.dm_bar[k] * m.j_rot[k]).sum();
    assert_close(
        r["total_angular_momentum"],
        j_tot,
        1.0e-14,
        "total_angular_momentum",
    );
}

#[test]
fn history_eval_tsurf_factor_matches_misc_control() {
    let m = rich_star_model();
    let r = history_map(&m, "Tsurf_factor\n");
    assert_close(
        r["Tsurf_factor"],
        m.controls.misc.tsurf_factor,
        1.0e-14,
        "Tsurf_factor",
    );
}

#[test]
fn history_eval_optical_depth_columns_match_model_tau() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.tau_factor = 0.5;
    }).unwrap();
    let r = history_map(
        &m,
        "tau_factor\ntau_surface\nsurface_optical_depth\n\
         log_surf_optical_depth\nlog_tau_center\n",
    );
    let tau_s = 0.5 * m.tau_base;
    assert_close(r["tau_factor"], 0.5, 1.0e-14, "tau_factor");
    assert_close(r["tau_surface"], tau_s, 1.0e-14, "tau_surface");
    assert_close(
        r["surface_optical_depth"],
        tau_s,
        1.0e-14,
        "surface_optical_depth",
    );
    assert_close(
        r["log_surf_optical_depth"],
        safe_log10(tau_s),
        1.0e-14,
        "log_surf_tau",
    );
    assert_close(
        r["log_tau_center"],
        safe_log10(m.tau[m.nz - 1]),
        1.0e-14,
        "log_tau_center",
    );
}

#[test]
fn history_eval_thermodynamic_extrema_match_zone_bounds() {
    let m = rich_star_model();
    let r = history_map(&m, "max_T\ngamma1_min\nlogQ_max\nlogQ_min\n");
    let max_t = exp10(
        m.ln_t[..m.nz]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            / LN10,
    );
    let min_g1 = (0..m.nz)
        .filter(|&k| m.q[k] <= m.controls.output.gamma1_limit_max_q)
        .map(|k| m.gamma1[k])
        .fold(f64::INFINITY, f64::min);
    assert_close(r["max_T"], max_t, 1.0e-12, "max_T");
    assert_close(r["gamma1_min"], min_g1, 1.0e-12, "gamma1_min");
    assert!(r["logQ_max"] >= r["logQ_min"]);
}

#[test]
fn history_eval_surface_c12_o16_columns_match_surface_abundances() {
    let m = rich_star_model();
    let r = history_map(&m, "surf_c12_minus_o16\nsurf_num_c12_div_num_o16\n");
    let c12 = surface_avg_x_by_name(&m, "c12");
    let o16 = surface_avg_x_by_name(&m, "o16");
    assert_close(r["surf_c12_minus_o16"], c12 - o16, 1.0e-14, "c12_minus_o16");
    assert_close(
        r["surf_num_c12_div_num_o16"],
        (16.0 / 12.0) * c12 / o16.max(1.0e-99),
        1.0e-14,
        "num_c12_div_o16",
    );
}

#[test]
fn history_eval_conv_mx_boundaries_are_ordered() {
    let m = rich_star_model();
    let cols = "\
conv_mx2_bot\nconv_mx1_top_r\nconv_mx1_bot_r\n\
conv_mx2_top_r\nconv_mx2_bot_r\nmass_conv_core\n";
    let r = history_map(&m, cols);
    assert!((0.0..=1.0).contains(&r["conv_mx2_bot"]));
    assert!(r["conv_mx1_top_r"] >= r["conv_mx1_bot_r"]);
    assert!(r["conv_mx2_top_r"] >= r["conv_mx2_bot_r"]);
    assert!(r["mass_conv_core"] >= 0.0);
}

#[test]
fn history_eval_mx_boundaries_are_ordered() {
    let m = rich_star_model();
    let cols = "\
mx1_top\nmx1_bot\nmx2_top\nmx2_bot\n\
mx1_top_r\nmx1_bot_r\nmx2_top_r\nmx2_bot_r\nmass_semiconv_core\n";
    let r = history_map(&m, cols);
    for q_col in ["mx1_top", "mx1_bot", "mx2_top", "mx2_bot"] {
        assert!((0.0..=1.0).contains(&r[q_col]), "{q_col} out of [0,1]");
    }
    assert!(r["mx1_top"] >= r["mx1_bot"]);
    assert!(r["mx1_top_r"] >= r["mx1_bot_r"]);
    assert!(r["mass_semiconv_core"] >= 0.0);
}

#[test]
fn history_eval_luminosity_ergs_s_equals_luminosity_times_lsun() {
    let m = rich_star_model();
    let r = history_map(&m, "luminosity\nluminosity_ergs_s\n");
    assert_close(
        r["luminosity_ergs_s"],
        r["luminosity"] * L_SUN,
        1.0e-12,
        "luminosity_ergs_s",
    );
}

#[test]
fn history_eval_log_luminosity_columns_match_safe_log10() {
    let m = rich_star_model();
    let r =
        history_map(&m, "luminosity\nlog_L\nluminosity_ergs_s\nlog_L_ergs_s\n");
    assert_close(r["log_L"], safe_log10(r["luminosity"]), 1.0e-14, "log_L");
    assert_close(
        r["log_L_ergs_s"],
        safe_log10(r["luminosity_ergs_s"]),
        1.0e-14,
        "log_L_ergs_s",
    );
}

#[test]
fn history_eval_radius_cm_equals_radius_times_rsun() {
    let m = rich_star_model();
    let r = history_map(&m, "radius_cm\nlog_R_cm\nradius\nlog_R\n");
    assert_close(r["radius_cm"], r["radius"] * R_SUN, 1.0e-12, "radius_cm");
    assert_close(
        r["log_R_cm"],
        safe_log10(r["radius_cm"]),
        1.0e-14,
        "log_R_cm",
    );
    assert_close(r["log_R"], safe_log10(r["radius"]), 1.0e-14, "log_R");
}

#[test]
fn history_eval_teff_columns_match_effective_t() {
    let m = rich_star_model();
    let r = history_map(&m, "log_Teff\nTeff\neffective_T\n");
    assert_close(r["Teff"], r["effective_T"], 0.0, "Teff");
    assert_close(r["log_Teff"], safe_log10(r["Teff"]), 1.0e-14, "log_Teff");
}

#[test]
fn history_eval_gravity_columns_match_log_g() {
    let m = rich_star_model();
    let r = history_map(&m, "gravity\nlog_g\n");
    assert_close(r["log_g"], safe_log10(r["gravity"]), 1.0e-14, "log_g");
}

#[test]
fn history_eval_photosphere_quantities_match_phot_state() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.tau_factor = 0.5;
    }).unwrap();
    let r = history_map(
        &m,
        "star_mass\nphotosphere_cell_k\nphotosphere_L\nphotosphere_log_L\n\
         photosphere_r\nphotosphere_log_r\nphotosphere_T\n\
         photosphere_black_body_T\nphotosphere_logg\nphotosphere_csound\n\
         photosphere_opacity\nphotosphere_column_density\n\
         photosphere_log_column_density\nphotosphere_m\nphotosphere_xm\n\
         photosphere_v_div_cs\n",
    );
    assert!(r["photosphere_cell_k"] >= 1.0);
    assert_close(
        r["photosphere_log_L"],
        safe_log10(r["photosphere_L"]),
        1.0e-14,
        "phot_log_L",
    );
    assert_close(
        r["photosphere_log_r"],
        safe_log10(r["photosphere_r"]),
        1.0e-14,
        "phot_log_r",
    );
    assert_close(
        r["photosphere_xm"],
        r["star_mass"] - r["photosphere_m"],
        1.0e-12,
        "photosphere_xm",
    );
    assert_close(
        r["photosphere_log_column_density"],
        safe_log10(r["photosphere_column_density"]),
        1.0e-14,
        "phot_log_col",
    );
}

#[test]
fn history_eval_photosphere_cell_columns_match_model_at_phot_k() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.tau_factor = 0.5;
    }).unwrap();
    let raw = history_raw_map(
        &m,
        "photosphere_cell_k\nphotosphere_cell_log_density\n\
         photosphere_cell_density\nphotosphere_cell_log_opacity\n\
         photosphere_cell_opacity\nphotosphere_cell_log_free_e\n\
         photosphere_cell_free_e\nphotosphere_cell_log_T\n\
         photosphere_cell_T\n",
    );
    let k = cell_usize(&raw, "photosphere_cell_k").saturating_sub(1);
    let f = |n: &str| raw[n].as_f64();
    assert_close(f("photosphere_cell_density"), m.rho[k], 1.0e-14, "phot_rho");
    assert_close(
        f("photosphere_cell_log_density"),
        m.lnd[k] / LN10,
        1.0e-14,
        "phot_lg_rho",
    );
    assert_close(
        f("photosphere_cell_opacity"),
        m.opacity[k],
        1.0e-14,
        "phot_kap",
    );
    assert_close(
        f("photosphere_cell_log_opacity"),
        safe_log10(m.opacity[k]),
        1.0e-14,
        "phot_lg_kap",
    );
    assert_close(
        f("photosphere_cell_free_e"),
        exp(m.lnfree_e[k]),
        1.0e-14,
        "phot_free_e",
    );
    assert_close(
        f("photosphere_cell_log_free_e"),
        m.lnfree_e[k] / LN10,
        1.0e-14,
        "phot_lg_free_e",
    );
    assert_close(f("photosphere_cell_T"), m.t[k], 1.0e-14, "phot_t");
    assert_close(
        f("photosphere_cell_log_T"),
        m.ln_t[k] / LN10,
        1.0e-14,
        "phot_lg_t",
    );
}

#[test]
fn history_eval_photosphere_column_density_fails_when_tau_factor_ge_one() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.tau_factor = 1.0;
    }).unwrap();
    let specs =
        parse_star_history_columns("photosphere_column_density\n", None, &m)
            .expect("parse");
    assert!(evaluate_star_history_row(&m, &specs).is_err());
}

#[test]
fn history_eval_min_opacity_columns_match_zone_minimum() {
    let m = rich_star_model();
    let r = history_map(&m, "min_opacity\nlog_min_opacity\n");
    let min_kap = m.opacity[..m.nz]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert_close(r["min_opacity"], min_kap, 1.0e-14, "min_opacity");
    assert_close(
        r["log_min_opacity"],
        safe_log10(min_kap),
        1.0e-14,
        "log_min_opacity",
    );
}

#[test]
fn history_eval_center_thermodynamic_columns_match_center() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "center_P\nlog_center_P\nlog_cntr_P\ncenter_T\ncenter_Rho\n\
         center_entropy\ncenter_eps_nuc\nlog_center_eps_nuc\ncenter_eps_grav\n\
         center_non_nuc_neu\ncenter_mu\ncenter_ye\n",
    );
    assert_close(r["log_center_P"], r["log_cntr_P"], 0.0, "log_cntr_P");
    assert_close(r["center_P"], exp10(r["log_center_P"]), 1.0e-14, "center_P");
    assert_close(
        r["center_mu"],
        center_value(&m, &m.mu).expect("mu"),
        1.0e-14,
        "center_mu",
    );
    assert_close(
        r["center_ye"],
        center_value(&m, &m.ye).expect("ye"),
        1.0e-14,
        "center_ye",
    );
}

#[test]
fn history_eval_center_rotation_columns_match_center_omega() {
    let m = rich_star_model();
    let r = history_map(&m, "center_omega\ncenter_omega_div_omega_crit\n");
    assert_close(
        r["center_omega"],
        center_value(&m, &m.omega).expect("omega"),
        1.0e-14,
        "center_omega",
    );
    assert!(
        r["center_omega_div_omega_crit"] > 0.0
            && r["center_omega_div_omega_crit"] < 1.0
    );
}

#[test]
fn history_eval_velocity_summary_columns_match_u_flag_field() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    m.u.fill(1.0e5);
    m.u[0] = 1.0e6;
    m.u[1] = 2.0e6;
    let r = history_map(
        &m,
        "avg_abs_v_div_cs\nmax_abs_v_div_cs\navg_abs_v\nmax_abs_v\n\
         max_infall_speed\n",
    );
    assert_close(r["max_abs_v"], 2.0e6, 1.0e-14, "max_abs_v");
    assert!(r["max_abs_v_div_cs"] >= r["avg_abs_v_div_cs"]);
    assert!(r["max_infall_speed"] <= 0.0);
}

#[test]
fn history_eval_u_surface_columns_match_u_flag_field() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    m.u.fill(1.0e5);
    m.u[0] = 1.0e6;
    let r = history_map(
        &m,
        "u_div_csound_max\nu_div_csound_surf\nu_surf\nu_surf_km_s\n",
    );
    assert_close(
        r["u_surf_km_s"],
        r["u_surf"] * 1.0e-5,
        1.0e-14,
        "u_surf_km_s",
    );
    assert!(r["u_div_csound_max"] >= 0.0);
}

#[test]
fn history_eval_v_div_csound_surf_matches_v_flag_surface_mach() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = false;
        __cfg.v_flag = true;
    }).unwrap();
    m.v.fill(1.0e5);
    let r = history_map(&m, "v_div_csound_surf\n");
    assert!(r["v_div_csound_surf"] > 0.0);
}

#[test]
fn history_eval_remnant_ejecta_masses_sum_to_star_mass() {
    let m = rich_star_model();
    let r = history_map(&m, "star_mass\nremnant_M\nejecta_M\n");
    assert_close(
        r["remnant_M"] + r["ejecta_M"],
        r["star_mass"],
        1.0e-12,
        "remnant_plus_ejecta",
    );
}

#[test]
fn history_eval_radiation_pressure_bounds_hold() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "max_L_rad_div_Ledd\nmax_L_rad_div_Ledd_div_phi_Joss\nmin_Pgas_div_P\n",
    );
    assert!(r["max_L_rad_div_Ledd"] >= 0.0);
    assert!(r["max_L_rad_div_Ledd_div_phi_Joss"] >= 0.0);
    assert!(r["min_Pgas_div_P"] > 0.0 && r["min_Pgas_div_P"] <= 1.0);
}

#[test]
fn history_eval_compactness_below_threshold_returns_zero() {
    let m = rich_star_model();
    let r = history_map(&m, "compactness\ncompactness_parameter\n");
    assert_close(r["compactness"], 0.0, 0.0, "compactness");
    assert_close(
        r["compactness_parameter"],
        0.0,
        0.0,
        "compactness_parameter",
    );
}

#[test]
fn history_eval_composition_layer_masses_match_core_masses() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "star_mass\nhe_core_mass\nh_rich_layer_mass\nenvelope_mass\n\
         he_rich_layer_mass\nco_rich_layer_mass\nH_rich\nH_cntr\n\
         total_ni_co_56\n",
    );
    assert_close(
        r["h_rich_layer_mass"],
        r["star_mass"] - r["he_core_mass"],
        1.0e-14,
        "h_rich_layer_mass",
    );
    assert_close(
        r["envelope_mass"],
        r["h_rich_layer_mass"],
        0.0,
        "envelope_mass",
    );
    assert!(r["H_cntr"] > 0.0 && r["total_ni_co_56"] >= 0.0);
}

#[test]
fn history_eval_global_timescales_are_positive() {
    let m = rich_star_model();
    let r = history_map(&m, "dynamic_timescale\nkh_timescale\nnuc_timescale\n");
    assert!(
        r["dynamic_timescale"] > 0.0
            && r["kh_timescale"] > 0.0
            && r["nuc_timescale"] > 0.0
    );
}

#[test]
fn history_eval_heating_integrals_match_model_sums() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "eps_grav_integral\nlog_abs_Lgrav\nextra_L\nlog_extra_L\n",
    );
    let extra_l: f64 = (0..m.nz)
        .map(|k| m.dm[k] * m.aux.extra_heat[k])
        .sum::<f64>()
        / L_SUN;
    assert_close(
        r["log_abs_Lgrav"],
        safe_log10(r["eps_grav_integral"].abs()),
        1.0e-14,
        "log_Lgrav",
    );
    assert_close(r["extra_L"], extra_l, 1.0e-14, "extra_L");
    assert_close(
        r["log_extra_L"],
        safe_log10(extra_l),
        1.0e-14,
        "log_extra_L",
    );
}

#[test]
fn history_eval_max_eps_nuc_mass_fractions_sum_to_star_mass() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "star_mass\nmass_loc_of_max_eps_nuc\nmass_ext_to_max_eps_nuc\n",
    );
    assert_close(
        r["mass_loc_of_max_eps_nuc"] + r["mass_ext_to_max_eps_nuc"],
        r["star_mass"],
        1.0e-12,
        "max_eps_nuc_mass_sum",
    );
}

#[test]
fn history_eval_surface_cell_columns_match_zone_zero() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "log_surf_cell_opacity\nlog_surf_cell_density\nlg_Dsurf\n\
         surface_cell_temperature\nlog_surf_cell_temperature\n\
         surface_cell_entropy\nlog_surf_cell_P\nlog_surf_cell_pressure\n\
         log_surf_cell_z\ntemperature_H_He_bdy\n",
    );
    assert_close(r["log_surf_cell_density"], r["lg_Dsurf"], 0.0, "lg_Dsurf");
    assert_close(
        r["log_surf_cell_opacity"],
        safe_log10(m.opacity[0]),
        1.0e-14,
        "log_surf_kap",
    );
    assert_close(
        r["surface_cell_temperature"],
        m.t[0],
        1.0e-14,
        "surf_cell_T",
    );
    assert_close(
        r["log_surf_cell_temperature"],
        m.ln_t[0] / LN10,
        1.0e-14,
        "log_surf_T",
    );
    assert_close(
        r["log_surf_cell_P"],
        r["log_surf_cell_pressure"],
        0.0,
        "log_surf_P",
    );
}

#[test]
fn history_eval_courant_min_dr_div_cs_columns_match_dt_ratio() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    let r = history_map(
        &m,
        "min_dr_div_cs_k\nmin_dr_div_cs\nlog_min_dr_div_cs\n\
         log_min_dr_div_cs_yr\ndt_div_min_dr_div_cs\n\
         log_dt_div_min_dr_div_cs\n",
    );
    assert_close(
        r["log_min_dr_div_cs"],
        safe_log10(r["min_dr_div_cs"]),
        1.0e-14,
        "log_min_dr",
    );
    assert_close(
        r["log_min_dr_div_cs_yr"],
        safe_log10(r["min_dr_div_cs"] / SECYER),
        1.0e-14,
        "log_min_dr_yr",
    );
    assert_close(
        r["dt_div_min_dr_div_cs"],
        m.dt / r["min_dr_div_cs"],
        1.0e-14,
        "dt_div_min_dr",
    );
}

#[test]
fn history_eval_cell_collapse_time_columns_match_dt_ratio() {
    let m = rich_star_model();
    let r = history_map(&m, "dt_cell_collapse\ndt_div_dt_cell_collapse\n");
    assert_close(
        r["dt_div_dt_cell_collapse"],
        m.dt / r["dt_cell_collapse"],
        1.0e-14,
        "dt_div_collapse",
    );
}

#[test]
fn history_eval_cz_boundary_columns_are_ordered() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "cz_bot_mass\ncz_mass\ncz_top_mass\ncz_omega\n\
         cz_omega_div_omega_crit\ncz_top_omega_div_omega_crit\n\
         cz_zone\ncz_top_zone\n",
    );
    assert!(
        r["cz_top_mass"] >= r["cz_mass"] && r["cz_top_zone"] <= r["cz_zone"]
    );
}

#[test]
fn history_eval_convective_extrema_columns_are_bounded() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "max_gradT_div_grada\nmax_gradT_sub_grada\nmin_log_mlt_Gamma\n\
         max_conv_vel_div_csound\n",
    );
    assert!(r["max_gradT_div_grada"] >= 0.0 && r["max_gradT_sub_grada"] >= 0.0);
    assert!(r["max_conv_vel_div_csound"] >= 0.0);
}

#[test]
fn history_eval_astero_scalars_are_positive() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "acoustic_radius\ndelta_nu\nnu_max\ndelta_Pg\nlog_delta_Pg\n\
         apsidal_constant_k2\n",
    );
    assert!(
        r["acoustic_radius"] > 0.0 && r["delta_nu"] > 0.0 && r["nu_max"] > 0.0
    );
    assert!(r["delta_Pg"] >= 0.0 && r["apsidal_constant_k2"] >= 0.0);
}

#[test]
fn history_eval_seismic_k_r_integrals_are_nonnegative() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "int_k_r_dr_0pt5_nu_max_Sl3\nint_k_r_dr_2pt0_nu_max_Sl3\n",
    );
    assert!(
        r["int_k_r_dr_0pt5_nu_max_Sl3"] >= 0.0
            && r["int_k_r_dr_2pt0_nu_max_Sl3"] >= 0.0
    );
}

#[test]
fn history_eval_virial_thm_columns_match_energy_balance() {
    let m = rich_star_model();
    let r = history_map(&m, "virial_thm_P_avg\nvirial_thm_rel_err\ntot_PE\n");
    assert_close(
        r["virial_thm_rel_err"],
        (r["virial_thm_P_avg"] + r["tot_PE"]) / r["virial_thm_P_avg"],
        1.0e-14,
        "virial_thm_rel_err",
    );
}

#[test]
fn history_eval_convective_timescales_match_dt_ratio() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "max_tau_conv\nmin_tau_conv\nlog_max_tau_conv\n\
         log_min_tau_conv\ndt_div_max_tau_conv\n",
    );
    assert!(r["max_tau_conv"] >= r["min_tau_conv"]);
    assert_close(
        r["log_max_tau_conv"],
        safe_log10(r["max_tau_conv"]),
        1.0e-14,
        "log_max_tc",
    );
    assert_close(
        r["log_min_tau_conv"],
        safe_log10(r["min_tau_conv"]),
        1.0e-14,
        "log_min_tc",
    );
    assert_close(
        r["dt_div_max_tau_conv"],
        m.dt / r["max_tau_conv"],
        1.0e-14,
        "dt_div_max_tc",
    );
}

#[test]
fn history_eval_fe_core_infall_columns_match_step_hist() {
    let mut m = rich_star_model();
    m.aux.step_hist.fe_core_k = Some(m.nz - 2);
    let raw = history_raw_map(
        &m,
        "fe_core_k\nfe_core_infall\nnon_fe_core_infall\n\
         non_fe_core_rebound\n",
    );
    assert_eq!(cell_usize(&raw, "fe_core_k"), m.nz - 1);
}

#[test]
fn history_eval_const_mass_columns_match_model_q() {
    let m = rich_star_model();
    let raw = history_raw_map(&m, "k_const_mass\nq_const_mass\n");
    let k_cm = cell_usize(&raw, "k_const_mass").saturating_sub(1);
    assert_close(raw["q_const_mass"].as_f64(), m.q[k_cm], 1.0e-14, "q_cm");
}

#[test]
fn history_eval_shock_columns_match_cgs_unit_ratios() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.u[0] = 1.0e6;
    m.u[1] = 2.0e6;
    let r = history_map(
        &m,
        "shock_k\nshock_mass\nshock_mass_gm\nshock_q\nshock_radius\n\
         shock_radius_cm\nshock_v_div_cs\n",
    );
    assert_close(
        r["shock_mass_gm"],
        r["shock_mass"] * M_SUN,
        1.0e-10,
        "shock_mass_gm",
    );
    assert_close(
        r["shock_radius_cm"],
        r["shock_radius"] * R_SUN,
        1.0e-10,
        "shock_radius_cm",
    );
}

#[test]
fn history_eval_h1_czb_mass_returns_zero() {
    let m = rich_star_model();
    let r = history_map(&m, "h1_czb_mass\n");
    assert_close(r["h1_czb_mass"], 0.0, 0.0, "h1_czb_mass");
}

#[test]
fn history_eval_he_core_boundary_columns_match_model() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "he_core_mass\nhe_core_radius\nhe_core_lgT\nhe_core_lgRho\n\
         he_core_L\nhe_core_v\nhe_core_omega\nhe_core_omega_div_omega_crit\n",
    );
    assert_close(r["he_core_mass"], 0.0, 0.0, "he_core_mass");
    assert_close(r["he_core_radius"], 0.0, 0.0, "he_core_radius");
}

#[test]
fn history_eval_h1_mass_columns_match_average_times_xmstar() {
    let m = rich_star_model();
    let r =
        history_map(&m, "center h1\nsurface h1\naverage h1\ntotal_mass h1\n");
    assert_close(
        r["total_mass_h1"],
        r["average_h1"] * m.xmstar / M_SUN,
        1.0e-12,
        "total_mass_h1",
    );
}

#[test]
fn history_eval_h1_log_columns_match_safe_log10() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "center h1\nsurface h1\naverage h1\ntotal_mass h1\n\
         log_total_mass h1\nlog_average h1\nlog_center h1\nlog_surface h1\n",
    );
    assert_close(
        r["log_total_mass_h1"],
        safe_log10(r["total_mass_h1"]),
        1.0e-14,
        "log_tm_h1",
    );
    assert_close(
        r["log_average_h1"],
        safe_log10(r["average_h1"]),
        1.0e-14,
        "log_avg_h1",
    );
    assert_close(
        r["log_center_h1"],
        safe_log10(r["center_h1"]),
        1.0e-14,
        "log_cntr_h1",
    );
    assert_close(
        r["log_surface_h1"],
        safe_log10(r["surface_h1"]),
        1.0e-14,
        "log_surf_h1",
    );
}

#[test]
fn history_eval_total_energy_components_match_foe_unit() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "tot_E\ntotal_energy\ntotal_energy_foe\ntotal_angular_momentum\n",
    );
    assert_close(r["tot_E"], r["total_energy"], 0.0, "tot_E");
    assert_close(
        r["total_energy_foe"],
        r["tot_E"] * 1.0e-51,
        1.0e-14,
        "tot_E_foe",
    );
}

#[test]
fn history_eval_total_energy_log_aliases_match() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "log_tot_E\nlog_total_energy\nlog_tot_IE\nlog_total_internal_energy\n\
         log_tot_PE\nlog_total_gravitational_energy\nlog_tot_KE\n\
         log_total_radial_kinetic_energy\nlog_total_rotational_kinetic_energy\n\
         log_tot_Et\nlog_total_turbulent_energy\n",
    );
    assert_close(r["log_tot_E"], r["log_total_energy"], 0.0, "log_tot_E");
    assert_close(
        r["log_tot_IE"],
        r["log_total_internal_energy"],
        0.0,
        "log_tot_IE",
    );
    assert_close(
        r["log_tot_PE"],
        r["log_total_gravitational_energy"],
        0.0,
        "log_tot_PE",
    );
    assert_close(
        r["log_tot_KE"],
        r["log_total_radial_kinetic_energy"],
        0.0,
        "log_tot_KE",
    );
    assert_close(
        r["log_tot_Et"],
        r["log_total_turbulent_energy"],
        0.0,
        "log_tot_Et",
    );
}

#[test]
fn history_eval_energy_conservation_errors_match_aliases() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "error_in_energy_conservation\nrel_error_in_energy_conservation\n\
         log_rel_error_in_energy_conservation\nrel_E_err\nlog_rel_E_err\n\
         abs_rel_E_err\nrel_run_E_err\nlog_rel_run_E_err\n\
         cumulative_energy_error\nrel_cumulative_energy_error\n\
         log_rel_cumulative_energy_error\ntot_E_equ_err\n",
    );
    assert_close(
        r["rel_error_in_energy_conservation"],
        r["rel_E_err"],
        0.0,
        "rel_E_err",
    );
    assert_close(
        r["log_rel_error_in_energy_conservation"],
        r["log_rel_E_err"],
        0.0,
        "log_rel_E_err",
    );
    assert_close(
        r["log_rel_cumulative_energy_error"],
        r["log_rel_run_E_err"],
        0.0,
        "log_rel_run_E_err",
    );
    assert_close(
        r["abs_rel_E_err"],
        r["rel_E_err"].abs(),
        1.0e-14,
        "abs_rel_E_err",
    );
}

#[test]
fn history_eval_energy_adjust_mass_sources_match_step_hist() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "total_energy_after_adjust_mass\n\
         total_internal_energy_after_adjust_mass\n\
         total_gravitational_energy_after_adjust_mass\n\
         total_radial_kinetic_energy_after_adjust_mass\n\
         total_rotational_kinetic_energy_after_adjust_mass\n\
         total_turbulent_energy_after_adjust_mass\n\
         work_inward_at_center\nwork_outward_at_surface\ntotal_eps_grav\n\
         total_nuclear_heating\ntotal_non_nuc_neu_cooling\n\
         total_irradiation_heating\ntotal_WD_sedimentation_heating\n\
         total_extra_heating\ntotal_energy_sources_and_sinks\n",
    );
    assert_close(
        r["total_energy_after_adjust_mass"],
        m.aux.step_hist.total_energy_after_adjust_mass,
        1.0e-14,
        "adjust_mass_E",
    );
    assert_close(
        r["total_energy_sources_and_sinks"],
        m.aux.step_hist.total_energy_sources_and_sinks,
        1.0e-14,
        "sources_and_sinks",
    );
}

#[test]
fn history_eval_surface_rot_averages_match_model() {
    let m = rich_star_model();
    let r = history_map(
        &m,
        "surf_avg_Lrad_div_Ledd\nsurf_avg_logRho\nsurf_avg_logT\n\
         surf_avg_opacity\nsurf_avg_v_crit\nsurf_avg_v_div_v_crit\n\
         i_rot_total\n",
    );
    let i_rot_tot: f64 = (0..m.nz).map(|k| m.dm_bar[k] * m.aux.i_rot[k]).sum();
    assert_close(r["i_rot_total"], i_rot_tot, 1.0e-14, "i_rot_total");
}

#[test]
fn history_eval_surface_escape_ratios_match_u_surface() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.u[0] = 1.0e6;
    let r = history_map(&m, "surf_escape_v\nv_div_vesc\nv_surf_div_escape_v\n");
    assert_close(r["v_div_vesc"], r["v_surf_div_escape_v"], 0.0, "v_div_vesc");
    assert_close(
        r["v_surf_div_escape_v"],
        m.u[0] / r["surf_escape_v"],
        1.0e-14,
        "v_surf_div_vesc",
    );
}

#[test]
fn history_eval_center_eps_nuc_derivatives_are_finite() {
    let m = rich_star_model();
    let r = history_map(&m, "d_center_eps_nuc_dlnT\nd_center_eps_nuc_dlnd\n");
    assert!(
        r["d_center_eps_nuc_dlnT"].is_finite()
            && r["d_center_eps_nuc_dlnd"].is_finite()
    );
}

#[test]
fn history_eval_rsp_columns_match_rsp_state() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
    }).unwrap();
    m.aux.rsp.period = 86_400.0;
    m.aux.rsp.tt1 = 0.0;
    m.aux.rsp.delta_r = 1.25;
    m.aux.rsp.delta_mag = 0.4;
    m.aux.rsp.grekm = 2.5;
    m.aux.rsp.num_periods = 3;
    let raw = history_raw_map(
        &m,
        "rsp_DeltaR\nrsp_DeltaMag\nrsp_GREKM\nrsp_phase\n\
         rsp_period_in_days\nrsp_num_periods\n",
    );
    assert_close(raw["rsp_DeltaR"].as_f64(), 1.25, 1.0e-14, "rsp_DeltaR");
    assert_close(raw["rsp_DeltaMag"].as_f64(), 0.4, 1.0e-14, "rsp_DeltaMag");
    assert_close(raw["rsp_GREKM"].as_f64(), 2.5, 1.0e-14, "rsp_GREKM");
    assert_close(
        raw["rsp_phase"].as_f64(),
        m.time_sec / 86_400.0,
        1.0e-14,
        "rsp_phase",
    );
    assert_close(
        raw["rsp_period_in_days"].as_f64(),
        86_400.0 / SECDAY,
        1.0e-14,
        "rsp_period_in_days",
    );
    assert_eq!(cell_int(&raw, "rsp_num_periods"), 3);
}

#[test]
fn history_eval_rsp_columns_disabled_return_zero() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rsp_flag = false;
    }).unwrap();
    let r = history_map(
        &m,
        "rsp_DeltaR\nrsp_DeltaMag\nrsp_GREKM\nrsp_phase\n\
         rsp_period_in_days\nrsp_num_periods\n",
    );
    for (col_name, val) in r {
        assert_close(val, 0.0, 0.0, &col_name);
    }
}

#[test]
fn history_eval_center_degeneracy_unset_returns_error() {
    let mut m = rich_star_model();
    m.aux.center_degeneracy = None;
    let specs =
        parse_star_history_columns("center_degeneracy\n", None, &m).expect("p");
    assert!(evaluate_star_history_row(&m, &specs).is_err());
}

#[test]
fn get_iso_val_center_h1_matches_center_column() {
    let m = rich_star_model();
    let r = history_map(&m, "center h1\n");
    let got = get_iso_val(&m, "center h1").expect("center h1");
    assert_close(got, r["center_h1"], 1.0e-14, "center h1");
}

#[test]
fn get_iso_val_surface_h1_matches_surface_column() {
    let m = rich_star_model();
    let r = history_map(&m, "surface h1\n");
    let got = get_iso_val(&m, "surface h1").expect("surface h1");
    assert_close(got, r["surface_h1"], 1.0e-14, "surface h1");
}

#[test]
fn get_iso_val_average_h1_matches_star_avg_x() {
    let m = rich_star_model();
    let r = history_map(&m, "average h1\n");
    let got = get_iso_val(&m, "average h1").expect("average h1");
    assert_close(got, r["average_h1"], 1.0e-14, "average h1");
}

#[test]
fn get_iso_val_total_mass_h1_equals_average_times_xmstar() {
    let m = rich_star_model();
    let avg = get_iso_val(&m, "average h1").expect("average h1");
    let tot = get_iso_val(&m, "total_mass h1").expect("total_mass h1");
    assert_close(tot, avg * m.xmstar / M_SUN, 1.0e-14, "total_mass h1");
}

#[test]
fn get_iso_val_log_queries_match_safe_log10_of_linear() {
    let m = rich_star_model();
    for (log_q, lin_q) in [
        ("log_center h1", "center h1"),
        ("log_surface h1", "surface h1"),
        ("log_average h1", "average h1"),
        ("log_total_mass h1", "total_mass h1"),
    ] {
        let lin = get_iso_val(&m, lin_q).expect(lin_q);
        let log_v = get_iso_val(&m, log_q).expect(log_q);
        assert_close(log_v, safe_log10(lin), 1.0e-14, log_q);
    }
}

#[test]
fn get_iso_val_unknown_iso_returns_error() {
    let m = rich_star_model();
    assert!(get_iso_val(&m, "center xx99").is_err());
}

#[test]
fn get_iso_val_missing_space_returns_error() {
    let m = rich_star_model();
    for bad in ["center_h1", "center ", " h1"] {
        assert!(get_iso_val(&m, bad).is_err(), "expected err for {bad:?}");
    }
}

#[test]
fn get_iso_val_unknown_query_returns_error() {
    let m = rich_star_model();
    assert!(get_iso_val(&m, "median h1").is_err());
}

#[test]
fn get_history_values_none_spec_yields_none() {
    let m = rich_star_model();
    let vals = get_history_values(&m, &[None]).expect("get_history_values");
    assert_eq!(vals, vec![None]);
}

#[test]
fn get_history_values_scalar_spec_matches_star_mass() {
    let m = rich_star_model();
    let vals =
        get_history_values(&m, &[Some(HistoryColumnSpec::Scalar("star_mass"))])
            .expect("get_history_values");
    let mass = vals[0].expect("Some").as_f64();
    assert_close(mass, m.mstar / M_SUN, 1.0e-14, "star_mass");
}

#[test]
fn get_history_values_empty_model_returns_error() {
    let mut m = rich_star_model();
    m.nz = 0;
    assert!(get_history_values(&m, &[None]).is_err());
}

#[test]
fn star_get_history_output_scalar_matches_star_mass() {
    let m = rich_star_model();
    let mass = star_get_history_output(&m, "star_mass").expect("star_mass");
    assert_close(mass, m.mstar / M_SUN, 1.0e-14, "star_mass");
}

#[test]
fn star_get_history_output_unknown_column_returns_error() {
    let m = rich_star_model();
    assert!(star_get_history_output(&m, "no_such_history_col").is_err());
}

#[test]
fn star_get_history_output_with_columns_reads_defined_extra_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    check_number_of_history_columns(&mut m, 2);
    define_history_names(&mut m, ["star_mass", "my_extra_col"]);
    let extra = vec![(String::from("my_extra_col"), 3.25)];
    let got =
        star_get_history_output_with_columns(&m, "my_extra_col", &extra, &[])
            .expect("extra col");
    assert_close(got, 3.25, 1.0e-14, "my_extra_col");
}

#[test]
fn star_get_history_output_with_columns_reads_defined_binary_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    check_number_of_history_columns(&mut m, 2);
    define_history_names(&mut m, ["star_mass", "my_bin_col"]);
    let binary = vec![(String::from("my_bin_col"), 7.5)];
    let got =
        star_get_history_output_with_columns(&m, "my_bin_col", &[], &binary)
            .expect("binary col");
    assert_close(got, 7.5, 1.0e-14, "my_bin_col");
    let direct = hist_names_get1(&m, "my_bin_col", &[], &binary).expect("get1");
    assert_close(direct, 7.5, 1.0e-14, "hist_names_get1");
}

// ---------------------------------------------------------------------------
// Profile evaluation & getval_extra tests (`io/profile/eval.rs`,
// `io/profile_getval_extra.rs`)
// ---------------------------------------------------------------------------

#[test]
fn profile_eval_core_micro_columns_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
zone\nmass\nlog_mass\nlog_D_mix_non_rotation\nmlt_mixing_type\n\
nonnucneu_plas\nergs_error\nergs_rel_error_integral\nkap_frac_lowT\n\
kap_frac_op_mono\nmlt_mixing_length\nmlt_Gamma\nmlt_Pturb\nmlt_vc\n\
tdc_num_iters\ndvc_dt_TDC_div_g\nsuperad_reduction_factor\ngradT_excess_effect\n\
pressure_scale_height\npressure_scale_height_cm\nscale_height\ndelta_mu\n\
total_energy_sign\nlog_rel_E_err\nextra_heat\nextra_grav\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["zone"][0], 1.0, 0.0, "zone[0]");
    assert_close(
        p["log_mass"][1],
        safe_log10(p["mass"][1]),
        1.0e-14,
        "log_mass",
    );
    assert_close(
        p["pressure_scale_height_cm"][1],
        p["pressure_scale_height"][1] * R_SUN,
        1.0e-12,
        "hp_cm",
    );
}

#[test]
fn profile_eval_burn_columns_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
delta_eps_nuc\neps_nuc_start\nburn_avg_epsnuc\nlog_burn_avg_epsnuc\n\
burn_num_iters\ndPdr_info\ndRhodr_info\ndPdr_dRhodr_info\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["burn_avg_epsnuc"][1], 1.0, 1.0e-14, "burn_avg_epsnuc");
    assert_close(p["log_burn_avg_epsnuc"][1], 0.0, 1.0e-14, "log_burn");
    assert_close(p["dPdr_info"][1], 1.0, 0.0, "dPdr_info");
}

#[test]
fn profile_eval_brunt_columns_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
brunt_B\nbrunt_N2\nbrunt_N2_composition_term\nbrunt_N2_structure_term\n\
brunt_nonB\nbrunt_nu\nlog_brunt_N\nlog_brunt_N2\nsign_brunt_N2\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["brunt_N2_structure_term"][1],
        p["brunt_N2"][1] - p["brunt_N2_composition_term"][1],
        1.0e-12,
        "brunt_structure",
    );
}

#[test]
fn profile_eval_seismic_integral_columns_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "brunt_N_div_r_integral\nk_r_integral\ndlog_si28_dlogP\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["brunt_N_div_r_integral"][0], 1.0, 0.0, "brunt_int_surf");
    assert!((0.0..=1.0).contains(&p["brunt_N_div_r_integral"][m.nz / 2]));
    assert!((0.0..=1.0).contains(&p["k_r_integral"][m.nz / 2]));
}

#[test]
fn profile_eval_mixing_diffusivities_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
log_D_conv\nlog_D_ovr\nlog_D_semi\nlog_D_thrm\nlog_D_anon\n\
log_D_minimum\nlog_D_leftover\nlog_D_omega\nlog_D_rayleigh_taylor\n\
log_sig_mix\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["log_D_rayleigh_taylor"][1],
        safe_log10(m.aux.eta_rti[1]),
        1.0e-14,
        "log_D_rti",
    );
}

#[test]
fn profile_eval_rotation_columns_match_omega_jrot() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
omega_div_omega_crit\nshear\nlog_omega\nlog_abs_shear\n\
log_abs_dlnR_domega\nam_domega_dlnR\nam_log_nu_omega\nam_log_sig_omega\n\
omega_crit\ni_rot\nj_rot\nv_rot\nlog_J_inside\nlog_J_div_M53\n\
log_am_nu\nft_rot_div_fp_rot\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["omega_div_omega_crit"][1],
        m.omega[1] / p["omega_crit"][1],
        1.0e-14,
        "omega_div_omega_crit",
    );
    assert_close(p["j_rot"][1], p["i_rot"][1] * m.omega[1], 1.0e-12, "j_rot");
    assert_close(
        p["log_omega"][1],
        safe_log10(m.omega[1]),
        1.0e-14,
        "log_omega",
    );
}

#[test]
fn profile_eval_diffusion_fields_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
e_field\nlog_e_field\ng_field_element_diffusion\n\
log_g_field_element_diffusion\nlog_eE_div_mg_element_diffusion\n\
eps_diffusion\nlog_eps_diffusion\neps_WD_sedimentation\n\
log_eps_WD_sedimentation\neps_phase_separation\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["log_e_field"][1],
        safe_log10(p["e_field"][1]),
        1.0e-14,
        "log_e_field",
    );
    assert_close(
        p["log_g_field_element_diffusion"][1],
        safe_log10(p["g_field_element_diffusion"][1]),
        1.0e-14,
        "log_g_field",
    );
    assert_close(
        p["log_eps_diffusion"][1],
        safe_log10(p["eps_diffusion"][1]),
        1.0e-14,
        "log_eps_diffusion",
    );
}

#[test]
fn profile_eval_bulk_abundances_match_log_abundances() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let p =
        profile_map(&m, "add_abundances\nadd_log_abundances\n", &[], &extras);
    assert_close(p["log_h1"][1], safe_log10(p["h1"][1]), 1.0e-14, "log_h1");
}

#[test]
fn profile_eval_nuclide_diffusion_props_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
h1\nxadot h1\nxaprev h1\nionization h1\ntypical_charge h1\nedv h1\n\
extra_diffusion_factor h1\nv_rad h1\nlog_g_rad h1\nlog_concentration h1\n\
diffusion_dX h1\ndiffusion_D h1\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["xadot_h1"][1],
        p["h1"][1] - p["xaprev_h1"][1],
        1.0e-14,
        "xadot_h1",
    );
    assert_close(p["edv_h1"][1], 1.0e-4, 1.0e-14, "edv_h1");
}

#[test]
fn profile_eval_convection_luminosity_columns_match_model() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
Lc\nLc_div_L\nLt\nLt_div_L\nconv_L_div_L\nlog_conv_L_div_L\n\
gradT_div_gradr\nlog_gradT_div_gradr\ngrad_density\ngrad_temperature\n\
compression_gradient\nalpha_mlt\nHp_face\nP_face\nlog_P_face\n\
thermal_time_to_surface\nlog_thermal_time_to_surface\n\
cell_internal_energy_fraction_start\nlog_rho_times_r3\nlog_L_div_CpTMdot\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["Lc"][0], 0.0, 0.0, "Lc[0]");
    assert_close(p["Lc_div_L"][1], p["Lc"][1] / m.lum[1], 1.0e-14, "Lc_div_L");
    assert_close(
        p["log_P_face"][1],
        safe_log10(p["P_face"][1]),
        1.0e-14,
        "log_P_face",
    );
    assert_close(
        p["log_thermal_time_to_surface"][1],
        safe_log10(p["thermal_time_to_surface"][1]),
        1.0e-14,
        "log_therm",
    );
}

#[test]
fn profile_eval_thermohaline_columns_match_model() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
gradL_composition_term\ndominant_isoA_for_thermohaline\n\
dominant_isoZ_for_thermohaline\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert!(p["dominant_isoA_for_thermohaline"][1] >= 1.0);
    assert!(p["dominant_isoZ_for_thermohaline"][1] >= 0.0);
}

#[test]
fn profile_format_extras_includes_named_extra_columns() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extra_col = vec![42.0_f64; m.nz];
    let eval_extras = ProfileEvalExtras {
        profile_extra: &[&extra_col],
        profile_extra_names: &["my_extra"],
        net: Some(net),
    };
    let mut specs =
        parse_star_profile_columns_with_net("zone\nmass\n", None, Some(net))
            .expect("parse");
    specs.push(ProfileColumnSpec::Extra(1));
    let txt = format_star_profile_text_with_eval_extras(
        &m,
        &specs,
        &[],
        &[(String::from("extra_user_col"), extra_col.clone())],
        &eval_extras,
    )
    .expect("format");
    assert!(txt.contains("my_extra") && txt.contains("extra_user_col"));
}

#[test]
fn profile_eval_u_columns_match_u_flag() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    m.u.fill(1.0e5);
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "u\nu_face\nd_u_div_rmid\nd_u_div_rmid_start\nlog_mdot_v\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["u"][1], 1.0e5, 1.0e-14, "u[1]");
}

#[test]
fn profile_eval_velocity_columns_match_u_flag() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    m.u.fill(1.0e5);
    let net = cached_rich_net();
    let extra_col = vec![42.0_f64; m.nz];
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "v\nvelocity\nv_kms\nvel_km_per_s\nv_div_r\nv_div_v_escape\nv_times_t_div_r\n";
    let p = profile_map(&m, cols, &[("custom_z", &extra_col)], &extras);
    assert_close(p["v_kms"][1], p["velocity"][1] * 1.0e-5, 1.0e-14, "v_kms");
    assert_close(p["vel_km_per_s"][1], p["v_kms"][1], 0.0, "vel_km_per_s");
    assert_close(p["custom_z"][1], 42.0, 0.0, "custom_z");
}

#[test]
fn profile_eval_rti_columns_match_rti_state() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.v_flag = false;
    }).unwrap();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
alpha_RTI\nlog_alpha_RTI\neta_RTI\nlog_eta_RTI\nboost_for_eta_RTI\n\
log_boost_for_eta_RTI\nlog_etamid_RTI\nlog_sig_RTI\nlog_sigmid_RTI\n\
dedt_RTI\ndudt_RTI\nRTI_du_diffusion_kick\nlog_du_kick_div_du\n\
source_plus_alpha_RTI\nsource_minus_alpha_RTI\nlog_source_RTI\n\
log_source_plus_alpha_RTI\nlog_source_minus_alpha_RTI\n\
log_lambda_RTI_div_Hrho\nlambda_RTI\nw\nlog_w\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(
        p["log_alpha_RTI"][1],
        safe_log10(p["alpha_RTI"][1]),
        1.0e-14,
        "log_alpha_RTI",
    );
    assert_close(
        p["log_eta_RTI"][1],
        safe_log10(p["eta_RTI"][1]),
        1.0e-14,
        "log_eta_RTI",
    );
    assert_close(p["log_w"][1], safe_log10(p["w"][1]), 1.0e-14, "log_w");
}

#[test]
fn profile_eval_rsp_disabled_turbulence_columns_return_zero() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rsp_flag = false;
        __cfg.rsp2_flag = false;
    }).unwrap();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let p = profile_map(
        &m,
        "Ptrb\nlog_Ptrb\netrb\nlog_etrb\nPvsc\nHp_face\nY_face\nPII_face\n",
        &[],
        &extras,
    );
    for (col_name, vals) in p {
        assert_close(vals[1], 0.0, 0.0, &col_name);
    }
}

#[test]
fn profile_eval_rsp_columns_match_rsp_state() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
        __cfg.v_flag = true;
        __cfg.u_flag = false;
    }).unwrap();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
rsp_Chi\nrsp_Lc\nrsp_Lr\nrsp_Lt\nrsp_damp\nrsp_dampR\nrsp_erad\n\
rsp_gradT\nrsp_heat_exchange_timescale\nrsp_logEt\n\
rsp_log_dt_div_heat_exchange_timescale\nrsp_log_erad\n\
rsp_log_heat_exchange_timescale\nrsp_sink\nrsp_src\n\
Ptrb\nlog_Ptrb\netrb\nlog_etrb\nPvsc\nHp_face\nY_face\nPII_face\n\
Lc\nLc_div_L\nLt\nLt_div_L\ndiv_v\nd_v_div_r_dm\nd_v_div_r_dr\n\
dt_dv_div_dr\ncell_collapse_time\nlog_cell_collapse_time\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["Ptrb"][1], p["etrb"][1] * m.rho[1], 1.0e-14, "Ptrb");
    assert_close(
        p["rsp_Lr"][1],
        m.aux.rsp.fr_rsp[1] * FOUR_PI * m.r[1] * m.r[1],
        1.0e-14,
        "rsp_Lr",
    );
    assert_close(
        p["rsp_logEt"][1],
        safe_log10(m.aux.rsp.et_rsp[1]),
        1.0e-14,
        "rsp_logEt",
    );
    let specs = parse_star_profile_columns_with_net(cols, None, Some(net))
        .expect("parse");
    let txt = format_star_profile_text_with_eval_extras(
        &m,
        &specs,
        &[],
        &[],
        &extras,
    )
    .expect("format rsp");
    assert!(txt.contains("rsp_Chi"));
}

#[test]
fn profile_eval_rsp2_turbulence_columns_match_etrb() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rsp2_flag = true;
        __cfg.rsp_flag = false;
    }).unwrap();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let p = profile_map(&m, "Ptrb\nlog_Ptrb\netrb\nlog_etrb\n", &[], &extras);
    assert_close(p["Ptrb"][1], p["etrb"][1] * m.rho[1], 1.0e-14, "Ptrb_rsp2");
    assert_close(
        p["log_Ptrb"][1],
        safe_log10(p["Ptrb"][1]),
        1.0e-14,
        "log_Ptrb_rsp2",
    );
    assert_close(
        p["log_etrb"][1],
        safe_log10(p["etrb"][1]),
        1.0e-14,
        "log_etrb_rsp2",
    );
}

#[test]
fn profile_getval_do1_spec_xadot_evaluates_change_over_step() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let (id_xadot, used) =
        do1_profile_spec(&["xadot", "h1"], net).expect("do1");
    assert_eq!(used, 2);
    let val = get_profile_val(&m, id_xadot, 1, &extras, &[]).expect("xadot");
    assert_close(val, m.cell_xa(0)[0] - m.xa_start[0], 1.0e-14, "xadot h1");
}

#[test]
fn profile_getval_bulk_directive_ids_return_error() {
    let m = rich_star_model();
    let extras = ProfileEvalExtras::default();
    assert!(get_profile_val(&m, ADD_ABUNDANCES, 1, &extras, &[]).is_err());
    assert!(get_profile_val(&m, ADD_LOG_ABUNDANCES, 1, &extras, &[]).is_err());
}

#[test]
fn profile_getval_offset_ids_evaluate_finite_values() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extra_col = vec![42.0_f64; m.nz];
    let eval_extras = ProfileEvalExtras {
        profile_extra: &[&extra_col],
        profile_extra_names: &["my_extra"],
        net: Some(net),
    };
    let h1 = m.chem_id[0];
    for id in [
        CATEGORY_OFFSET + 1,
        ABUNDANCE_OFFSET + h1,
        LOG_ABUNDANCE_OFFSET + h1,
        XADOT_OFFSET + h1,
        XAPREV_OFFSET + h1,
        IONIZATION_OFFSET + h1,
        TYPICAL_CHARGE_OFFSET + h1,
        EDV_OFFSET + h1,
        EXTRA_DIFFUSION_FACTOR_OFFSET + h1,
        V_RAD_OFFSET + h1,
        LOG_G_RAD_OFFSET + h1,
        LOG_CONCENTRATION_OFFSET + h1,
        DIFFUSION_DX_OFFSET + h1,
        DIFFUSION_D_OFFSET + h1,
        EXTRA_OFFSET + 1,
        MAX_PROFILE_OFFSET + 1,
    ] {
        let v = get_profile_val(&m, id, 1, &eval_extras, &[&extra_col])
            .unwrap_or_else(|e| panic!("get_profile_val({id}): {e}"));
        assert!(v.is_finite(), "non-finite get_profile_val({id}): {v}");
    }
}

#[test]
fn profile_getval_named_scalar_id_matches_model_mass() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let id_mass = get_profile_id("mass", net, &[]).expect("mass id");
    let got = get_profile_val(&m, id_mass, 1, &extras, &[]).expect("mass");
    assert_close(got, m.m[0] / M_SUN, 1.0e-14, "mass");
}

#[test]
fn profile_getval_l_vel_matches_luminosity_flux_scale() {
    let m = rich_star_model();
    let got = get_l_vel(&m, 2).expect("get_l_vel");
    let rho_face =
        (m.dq[0] * m.rho[1] + m.dq[1] * m.rho[0]) / (m.dq[0] + m.dq[1]);
    let expected = pow(
        m.lum[1].max(1.0) / (FOUR_PI * m.r[1] * m.r[1] * rho_face),
        ONE_THIRD,
    );
    assert_close(got, expected, 1.0e-12, "get_l_vel");
}

#[test]
fn profile_getval_brunt_n_div_r_integral_surface_returns_one() {
    let m = rich_star_model();
    let surf = get_brunt_n_div_r_integral(&m, 1).expect("surf");
    assert_close(surf, 1.0, 0.0, "brunt_int_k1");
}

#[test]
fn profile_getval_brunt_n_div_r_integral_interior_lies_in_unit_interval() {
    let m = rich_star_model();
    let mid = get_brunt_n_div_r_integral(&m, m.nz / 2).expect("mid");
    assert!((0.0..=1.0).contains(&mid));
}

#[test]
fn profile_getval_dlogx_dlogp_is_finite() {
    let m = rich_star_model();
    let h1 = m.chem_id[0];
    let dlogx = get_dlogx_dlogp(&m, h1, 1).expect("dlogx");
    assert!(dlogx.is_finite());
}

#[test]
fn profile_getval_dlog_eps_dlogp_is_finite() {
    let m = rich_star_model();
    let dlog_eps = get_dlog_eps_dlogp(&m, 1, 1).expect("dlog_eps");
    assert!(dlog_eps.is_finite());
}

#[test]
fn profile_getval_am_nu_factor_returns_tapered_factor() {
    let m = rich_star_model();
    let factor = am_nu_factor_at(&m, 1);
    assert!(factor.is_finite() && factor >= 0.0);
}

#[test]
fn profile_get_k_r_integral_evanescent_zone_lies_in_unit_interval() {
    let (m, nu_max, k_outer, k_inner) = setup_kr_evanescent_model();
    let v_mid = get_k_r_integral(&m, k_outer + 1, 1, nu_max, 1.0).expect("mid");
    let v_deep =
        get_k_r_integral(&m, k_inner - 1, 1, nu_max, 1.0).expect("deep");
    assert!(0.0 < v_deep && v_deep < v_mid && v_mid < 1.0);
}

#[test]
fn profile_get_k_r_integral_below_inner_crossing_returns_one() {
    let (m, nu_max, _, k_inner) = setup_kr_evanescent_model();
    let val = get_k_r_integral(&m, k_inner + 1, 1, nu_max, 1.0).expect("inner");
    assert_close(val, 1.0, 0.0, "k_in > k_inner");
}

#[test]
fn profile_get_k_r_integral_surface_zone_returns_one() {
    let (m, nu_max, _, _) = setup_kr_evanescent_model();
    let at_surf = get_k_r_integral(&m, 1, 1, nu_max, 1.0).expect("k1=1");
    assert_close(at_surf, 1.0, 0.0, "k_in == 1");
}

#[test]
fn profile_get_k_r_integral_above_outer_crossing_returns_one() {
    let (m, nu_max, k_outer, _) = setup_kr_evanescent_model();
    let at_outer =
        get_k_r_integral(&m, k_outer, 1, nu_max, 1.0).expect("outer");
    assert_close(at_outer, 1.0, 0.0, "k_in == k_outer");
}

#[test]
fn profile_get_k_r_integral_without_inner_crossing_returns_zero() {
    let (mut m, nu_max, k_outer, _) = setup_kr_evanescent_model();
    m.brunt_n2.fill(0.0);
    let val =
        get_k_r_integral(&m, k_outer + 1, 1, nu_max, 1.0).expect("no inner");
    assert_close(val, 0.0, 0.0, "no inner crossing");
}

#[test]
fn profile_get_k_r_integral_without_outer_crossing_returns_zero() {
    let m = rich_star_model();
    let val = get_k_r_integral(&m, m.nz / 2, 1, 1.0e12, 1.0).expect("no outer");
    assert_close(val, 0.0, 0.0, "no outer crossing");
}

#[test]
fn profile_get_k_r_integral_without_first_turning_point_returns_zero() {
    let m = rich_star_model();
    let val = get_k_r_integral(&m, m.nz / 2, 1, 1.0e-9, 1.0).expect("no k1");
    assert_close(val, 0.0, 0.0, "no k1");
}

#[test]
fn profile_get_k_r_integral_invalid_zone_returns_error() {
    let m = rich_star_model();
    for bad_k in [0_usize, m.nz + 1] {
        assert!(
            get_k_r_integral(&m, bad_k, 1, 100.0, 1.0).is_err(),
            "expected error for zone {bad_k}"
        );
    }
}

#[test]
fn profile_do_get_data_empty_model_returns_error() {
    let mut m = rich_star_model();
    m.nz = 0;
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Scalar("zone")],
        &[],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do_get_data_subsamples_when_max_zones_below_nz() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.max_num_profile_zones = 12;
    }).unwrap();
    let data = do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Scalar("zone")],
        &[],
        &ProfileEvalExtras::default(),
    )
    .expect("subsampled");
    assert_eq!(data.n_rows, 12);
    assert_eq!(data.vals[0].len(), 12);
}

#[test]
fn profile_do_get_data_short_extra_col_returns_error() {
    let m = rich_star_model();
    let short_col = vec![1.0_f64; 1];
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Scalar("zone")],
        &[("short_col", &short_col)],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do_get_data_missing_profile_extra_slot_returns_error() {
    let m = rich_star_model();
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Extra(1)],
        &[],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do_get_data_unnamed_profile_extra_uses_default_name() {
    let m = rich_star_model();
    let extra = vec![9.0_f64; m.nz];
    let extras = ProfileEvalExtras {
        profile_extra: &[&extra],
        profile_extra_names: &[""],
        net: None,
    };
    let data = do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Extra(1)],
        &[],
        &extras,
    )
    .expect("default extra name");
    assert_eq!(data.names, vec!["profile_extra_1"]);
    assert_close(data.vals[0][0], 9.0, 0.0, "profile_extra_1");
}

#[test]
fn profile_do_get_data_unset_category_returns_error() {
    let mut m = rich_star_model();
    m.aux.eps_nuc_categories.clear();
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::CategoryEps(1)],
        &[],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do_get_data_unknown_category_id_returns_error() {
    let m = rich_star_model();
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::CategoryEps(999)],
        &[],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do_get_data_rate_columns_scale_by_zone_mass() {
    let mut m = rich_star_model();
    let net = cached_rich_net();
    populate_test_zone_rates(&mut m, net);
    let rxn = net.reactions[0].name.trim().to_owned();
    let specs = [
        ProfileColumnSpec::RateProp(RateProfileKind::Raw, rxn.clone()),
        ProfileColumnSpec::RateProp(RateProfileKind::Screened, rxn.clone()),
        ProfileColumnSpec::RateProp(RateProfileKind::EpsNuc, rxn.clone()),
        ProfileColumnSpec::RateProp(RateProfileKind::EpsNeu, rxn),
        ProfileColumnSpec::AddRates(RateProfileKind::Raw),
    ];
    let data = do_get_data_for_profile_columns_with_extras(
        &m,
        &specs,
        &[],
        &ProfileEvalExtras::default(),
    )
    .expect("rate columns");
    assert_close(data.vals[0][0], 2.0 * m.dm[0], 1.0e-14, "raw_rate");
    assert_close(data.vals[1][0], 3.0 * m.dm[0], 1.0e-14, "screened_rate");
    assert_close(data.vals[2][0], 5.0 * m.dm[0], 1.0e-14, "eps_nuc_rate");
    assert_close(data.vals[3][0], 7.0 * m.dm[0], 1.0e-14, "eps_neu_rate");
}

#[test]
fn profile_do_get_data_missing_rate_in_net_returns_error() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::RateProp(
            RateProfileKind::Raw,
            String::from("r_nonexistent_rate"),
        )],
        &[],
        &extras,
    )
    .is_err());
}

#[test]
fn profile_do_get_data_non_net_nuclide_returns_zero_or_floor() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
li7\nlog li7\nxadot li7\nxaprev li7\nlog_g_rad li7\n\
log_concentration li7\nedv li7\n";
    let p = profile_map(&m, cols, &[], &extras);
    assert_close(p["li7"][0], 0.0, 0.0, "li7");
    assert_close(p["log_li7"][0], -99.0, 0.0, "log_li7");
    assert_close(p["xadot_li7"][0], 0.0, 0.0, "xadot_li7");
    assert_close(p["xaprev_li7"][0], 0.0, 0.0, "xaprev_li7");
    assert_close(p["log_g_rad_li7"][0], 0.0, 0.0, "log_g_rad_li7");
    assert_close(p["log_concentration_li7"][0], 0.0, 0.0, "log_conc_li7");
    assert_close(p["edv_li7"][0], 0.0, 0.0, "edv_li7");
}

#[test]
fn profile_do_get_data_diffusion_disabled_zeros_diffusion_props() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.do_element_diffusion = false;
    }).unwrap();
    m.aux.edv.clear();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let cols = "\
edv h1\nv_rad h1\nlog_g_rad h1\ntypical_charge h1\n\
extra_diffusion_factor h1\ndiffusion_dX h1\ndiffusion_D h1\n";
    let p = profile_map(&m, cols, &[], &extras);
    for (col_name, vals) in p {
        assert_close(vals[0], 0.0, 0.0, &col_name);
    }
}

#[test]
fn profile_do_get_data_unset_diffusion_array_returns_error() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.do_element_diffusion = true;
    }).unwrap();
    m.aux.edv.clear();
    let net = cached_rich_net();
    let specs =
        parse_star_profile_columns_with_net("edv h1\n", None, Some(net))
            .expect("parse");
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &specs,
        &[],
        &ProfileEvalExtras {
            net: Some(net),
            ..Default::default()
        },
    )
    .is_err());
}

#[test]
fn profile_do_get_data_unset_v_div_csound_returns_error() {
    let mut m = rich_star_model();
    m.aux.v_div_csound.clear();
    assert!(do_get_data_for_profile_columns_with_extras(
        &m,
        &[ProfileColumnSpec::Scalar("v_div_csound")],
        &[],
        &ProfileEvalExtras::default(),
    )
    .is_err());
}

#[test]
fn profile_do1_profile_spec_numeric_token_returns_error() {
    let net = cached_rich_net();
    assert!(do1_profile_spec(&["123"], net).is_err());
}

#[test]
fn profile_do1_profile_spec_unknown_name_returns_error() {
    let net = cached_rich_net();
    assert!(do1_profile_spec(&["no_such_col"], net).is_err());
}

#[test]
fn profile_do1_profile_spec_rate_directives_return_expected_offsets() {
    let net = cached_rich_net();
    let rxn = net.reactions[0].name.trim();
    for (prefix, offset) in [
        ("raw_rate", RAW_RATE_OFFSET),
        ("screened_rate", SCREENED_RATE_OFFSET),
        ("eps_nuc_rate", EPS_NUC_RATE_OFFSET),
        ("eps_neu_rate", EPS_NEU_RATE_OFFSET),
    ] {
        let (id, used) = do1_profile_spec(&[prefix, rxn], net).expect(prefix);
        assert_eq!(used, 2, "{prefix}");
        assert_eq!(id, offset + 1, "{prefix}");
    }
}

#[test]
fn profile_do1_profile_spec_bulk_add_rates_directives_return_error() {
    let net = cached_rich_net();
    for kw in [
        "add_raw_rates",
        "add_screened_rates",
        "add_eps_nuc_rates",
        "add_eps_neu_rates",
    ] {
        assert!(do1_profile_spec(&[kw], net).is_err(), "{kw} must fail");
    }
}

#[test]
fn profile_get_profile_id_unknown_name_returns_none() {
    let net = cached_rich_net();
    assert_eq!(get_profile_id("unknown_profile_col", net, &[]), None);
    assert_eq!(get_profile_id("123", net, &[]), None);
}

#[test]
fn profile_get_profile_id_custom_extra_returns_max_offset_id() {
    let net = cached_rich_net();
    let id = get_profile_id("custom_col", net, &["first", "custom_col"]);
    assert_eq!(id, Some(MAX_PROFILE_OFFSET + 2));
}

#[test]
fn profile_get_profile_val_invalid_zone_returns_error() {
    let m = rich_star_model();
    let net = cached_rich_net();
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    let id = get_profile_id("mass", net, &[]).expect("mass");
    for bad_k in [0_usize, m.nz + 1] {
        assert!(
            get_profile_val(&m, id, bad_k, &extras, &[]).is_err(),
            "expected error for zone {bad_k}"
        );
    }
}

#[test]
fn profile_get_profile_val_unknown_spec_id_returns_error() {
    let m = rich_star_model();
    assert!(
        get_profile_val(&m, 0, 1, &ProfileEvalExtras::default(), &[]).is_err()
    );
}

#[test]
fn profile_get_profile_val_missing_custom_extra_col_returns_error() {
    let m = rich_star_model();
    assert!(get_profile_val(
        &m,
        MAX_PROFILE_OFFSET + 1,
        1,
        &ProfileEvalExtras::default(),
        &[],
    )
    .is_err());
}

#[test]
fn profile_get_profile_val_rate_offsets_equal_dm_times_zone_rate() {
    let mut m = rich_star_model();
    let net = cached_rich_net();
    populate_test_zone_rates(&mut m, net);
    let extras = ProfileEvalExtras {
        net: Some(net),
        ..Default::default()
    };
    for (id, rate) in [
        (RAW_RATE_OFFSET + 1, 2.0),
        (SCREENED_RATE_OFFSET + 1, 3.0),
        (EPS_NUC_RATE_OFFSET + 1, 5.0),
        (EPS_NEU_RATE_OFFSET + 1, 7.0),
    ] {
        let got = get_profile_val(&m, id, 1, &extras, &[]).expect("rate val");
        assert_close(got, rate * m.dm[0], 1.0e-14, "rate_offset");
    }
}

#[test]
fn profile_if_rot_unset_array_returns_error() {
    let m = rich_star_model();
    let empty_f: &[f64] = &[];
    let empty_ad: &[StarAdOrder1] = &[];
    assert!(if_rot(&m, empty_f, 0, 3.0).is_err());
    assert!(if_rot_ad(&m, empty_ad, 0, 3.0).is_err());
}

#[test]
fn profile_if_rot_disabled_returns_fallback() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.rotation_flag = false;
    }).unwrap();
    let empty_f: &[f64] = &[];
    let empty_ad: &[StarAdOrder1] = &[];
    assert_close(if_rot(&m, empty_f, 0, 3.0).expect("alt"), 3.0, 0.0, "alt");
    assert_close(
        if_rot_ad(&m, empty_ad, 0, 4.0).expect("alt_ad"),
        4.0,
        0.0,
        "alt_ad",
    );
}

// ---------------------------------------------------------------------------
// Terminal header, summary, trace, and retry tests (`io/terminal.rs`)
// ---------------------------------------------------------------------------

#[test]
fn terminal_header_seconds_units_match_log_flag() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_age_units = String::from("seconds");
        __cfg.output.terminal_show_timestep_units = String::from("seconds");
        __cfg.output.terminal_show_log_age = true;
        __cfg.output.terminal_show_log_dt = true;
    }).unwrap();
    let log_hdr = output_terminal_header(&m);
    assert!(log_hdr.contains("lg_dt_sec") && log_hdr.contains("lg_age_secs"));
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_log_age = false;
        __cfg.output.terminal_show_log_dt = false;
    }).unwrap();
    let lin_hdr = output_terminal_header(&m);
    assert!(lin_hdr.contains("dt_sec") && lin_hdr.contains("age_secs"));
}

#[test]
fn terminal_header_days_units_match_log_flag() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_age_units = String::from("days");
        __cfg.output.terminal_show_timestep_units = String::from("days");
        __cfg.output.terminal_show_log_age = true;
        __cfg.output.terminal_show_log_dt = true;
    }).unwrap();
    let log_hdr = output_terminal_header(&m);
    assert!(log_hdr.contains("lg_dt_days") && log_hdr.contains("lg_age_days"));
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_log_age = false;
        __cfg.output.terminal_show_log_dt = false;
    }).unwrap();
    let lin_hdr = output_terminal_header(&m);
    assert!(lin_hdr.contains("dt_days") && lin_hdr.contains("age_days"));
}

#[test]
fn terminal_header_years_units_match_log_flag() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_age_units = String::from("years");
        __cfg.output.terminal_show_timestep_units = String::from("years");
        __cfg.output.terminal_show_log_age = true;
        __cfg.output.terminal_show_log_dt = true;
    }).unwrap();
    let log_hdr = output_terminal_header(&m);
    assert!(log_hdr.contains("lg_dt_yrs") && log_hdr.contains("lg_age_yrs"));
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_log_age = false;
        __cfg.output.terminal_show_log_dt = false;
    }).unwrap();
    let lin_hdr = output_terminal_header(&m);
    assert!(lin_hdr.contains("dt_yrs") && lin_hdr.contains("age_yrs"));
}

#[test]
fn terminal_header_low_metallicity_shows_lg_z_surf() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.initial_z = 1.0e-7;
    }).unwrap();
    let hdr = output_terminal_header(&m);
    assert!(hdr.contains("lg_Z_surf"));
}

#[test]
fn terminal_header_without_si28_shows_z_cntr() {
    let m = basic_star_model();
    let hdr = output_terminal_header(&m);
    assert!(hdr.contains("Z_cntr") && !hdr.contains("Si_cntr"));
}

#[test]
fn terminal_header_bad_timestep_units_truncates_before_lg_tcntr() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_timestep_units = String::from("bad_unit");
    }).unwrap();
    let hdr = output_terminal_header(&m);
    assert!(hdr.contains("Mass") && !hdr.contains("lg_Tcntr"));
}

#[test]
fn terminal_header_bad_age_units_truncates_before_lg_dcntr() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.terminal_show_age_units = String::from("bad_age");
    }).unwrap();
    let hdr = output_terminal_header(&m);
    assert!(hdr.contains("iters") && !hdr.contains("lg_Dcntr"));
}

#[test]
fn terminal_summary_default_controls_formats_three_lines() {
    let m = rich_star_model();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("summary");
    assert!(sum.starts_with("   ") && sum.lines().count() >= 3);
}

#[test]
fn terminal_summary_star_id_prefixes_id_on_first_line() {
    let m = rich_star_model();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, Some(1), &sources).expect("with_id");
    assert!(sum.starts_with("  1") && sum.lines().count() >= 3);
}

#[test]
fn terminal_summary_age_units_scale_output() {
    let mut m = rich_star_model();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    for (age_u, log_age) in
        [("seconds", true), ("days", false), ("years", false)]
    {
        m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
            __cfg.output.terminal_show_age_units = String::from(age_u);
            __cfg.output.terminal_show_log_age = log_age;
        }).unwrap();
        let sum = output_terminal_summary(&m, Some(1), &sources).expect(age_u);
        assert!(sum.contains('\n'), "{age_u}");
    }
}

#[test]
fn terminal_summary_timestep_units_scale_output() {
    let mut m = rich_star_model();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    for (dt_u, log_dt) in [("seconds", true), ("days", false), ("years", true)]
    {
        m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
            __cfg.output.terminal_show_timestep_units = String::from(dt_u);
            __cfg.output.terminal_show_log_dt = log_dt;
        }).unwrap();
        let sum = output_terminal_summary(&m, Some(1), &sources).expect(dt_u);
        assert!(sum.contains('\n'), "{dt_u}");
    }
}

#[test]
fn terminal_summary_low_metallicity_formats_output() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.initial_z = 1.0e-7;
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("low_z");
    assert!(sum.lines().count() >= 3);
}

#[test]
fn terminal_summary_without_si28_formats_output() {
    let m = basic_star_model();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("no_si28");
    assert!(sum.lines().count() >= 3);
}

#[test]
fn terminal_summary_large_teff_mass_eta_gam_uses_exp_formats() {
    let mut m = rich_star_model();
    let nz = m.nz;
    m.teff = 2.0e4;
    m.mstar = 150.0 * M_SUN;
    m.eta[nz - 1] = 2.0e3;
    m.gam[nz - 1] = 2.0e3;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("exp fmt");
    assert!(sum.contains('E') || sum.contains('e'));
}

#[test]
fn terminal_summary_empty_model_returns_error() {
    let mut m = rich_star_model();
    m.nz = 0;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    assert!(output_terminal_summary(&m, None, &sources).is_err());
}

#[test]
fn terminal_summary_why_tlim_species_formats_label() {
    let mut m = rich_star_model();
    m.aux.step_hist.tlim_diag.tlim_dx_species = 1;
    m.aux.step_hist.tlim_diag.tlim_dx_div_x_species = 1;
    m.aux.step_hist.tlim_diag.dx_nuc_drop_max_j = 1;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    for why in [0, 7, 8, 44, 45, 57] {
        m.why_tlim = why;
        let sum = output_terminal_summary(&m, None, &sources).expect("why");
        assert!(sum.contains('\n'), "why={why}");
    }
}

#[test]
fn terminal_summary_why_tlim_nuc_category_formats_label() {
    let mut m = rich_star_model();
    m.why_tlim = 15;
    m.aux.step_hist.tlim_diag.tlim_dlgl_nuc_category = 1;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("cat");
    assert!(sum.contains("cno") || sum.contains("pp"));
}

#[test]
fn terminal_summary_why_tlim_binary_formats_label() {
    let mut m = rich_star_model();
    m.why_tlim = TLIM_BINARY;
    m.aux.step_hist.dt_why_str_binary =
        Some(String::from("very_long_binary_timestep_limit_label"));
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("binary");
    assert!(sum.contains("very_long_bina"));
}

#[test]
fn terminal_summary_unknown_nuc_category_formats_question_marks() {
    let mut m = rich_star_model();
    m.why_tlim = 15;
    m.aux.step_hist.tlim_diag.tlim_dlgl_nuc_category = 999;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("cat");
    assert!(sum.contains("???"));
}

#[test]
fn terminal_summary_trace_history_formats_int_row() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("model_number");
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("trace int");
    assert!(sum.contains("model_number"));
}

#[test]
fn terminal_summary_trace_history_formats_float_row() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("star_mass");
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("trace float");
    assert!(sum.contains("star_mass"));
}

#[test]
fn terminal_summary_trace_history_formats_exp_row() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("radius_cm");
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("trace exp");
    assert!(sum.contains("radius_cm"));
}

#[test]
fn terminal_summary_trace_history_too_many_values_returns_error() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 51;
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    assert!(output_terminal_summary(&m, None, &sources).is_err());
}

#[test]
fn terminal_summary_trace_history_reads_extra_row() {
    let mut m = rich_star_model();
    m.history_names.define_on_next_row = true;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("trace_extra");
    }).unwrap();
    let extras = CustomTraceExtras {
        cols: vec![(String::from("trace_extra"), 12.5)],
    };
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("extra trace");
    assert!(sum.contains("trace_extra"));
}

#[test]
fn terminal_summary_trace_history_skips_missing_row() {
    let mut m = rich_star_model();
    m.history_names.define_on_next_row = true;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("missing_col");
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let sum = output_terminal_summary(&m, None, &sources).expect("skip trace");
    assert!(!sum.contains("missing_col"));
}

#[test]
fn terminal_summary_trace_history_nonfinite_extra_returns_error() {
    let mut m = rich_star_model();
    m.history_names.define_on_next_row = true;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("bad_extra");
    }).unwrap();
    let extras = CustomTraceExtras {
        cols: vec![(String::from("bad_extra"), f64::NAN)],
    };
    let sources = HistoryValueSources::single(&extras);
    assert!(output_terminal_summary(&m, None, &sources).is_err());
}

#[test]
fn terminal_trace_history_needs_get1_false_for_builtin_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("star_mass");
    }).unwrap();
    assert!(!trace_history_needs_get1(&m));
}

#[test]
fn terminal_trace_history_needs_get1_true_for_custom_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("custom_col");
    }).unwrap();
    assert!(trace_history_needs_get1(&m));
}

#[test]
fn terminal_get1_hist_value_reads_extra_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    define_history_names(&mut m, ["star_mass", "ex1"]);
    let extras = CustomTraceExtras {
        cols: vec![(String::from("ex1"), 1.5)],
    };
    let sources = HistoryValueSources::single(&extras);
    let got = get1_hist_value(&m, "ex1", &sources)
        .expect("ok")
        .expect("ex1");
    assert_close(got, 1.5, 1.0e-14, "ex1");
}

#[test]
fn terminal_get1_hist_value_reads_binary_column() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    define_history_names(&mut m, ["star_mass", "bin1"]);
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources {
        extras: &extras,
        binary: Some(BinaryHistoryValues {
            columns: vec![(String::from("bin1"), 2.5)],
            in_star_history: true,
        }),
    };
    let got = get1_hist_value(&m, "bin1", &sources)
        .expect("ok")
        .expect("bin1");
    assert_close(got, 2.5, 1.0e-14, "bin1");
}

#[test]
fn terminal_get1_hist_value_prefers_pgstar_stored_row() {
    let mut m = rich_star_model();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.need_to_set_history_names_etc = true;
    }).unwrap();
    define_history_names(&mut m, ["star_mass", "ex1", "bin1"]);
    m.aux.step_hist.pgstar_hist_vals = vec![10.0, 20.0, 30.0];
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    let got = get1_hist_value(&m, "bin1", &sources)
        .expect("ok")
        .expect("pgstar");
    assert_close(got, 30.0, 1.0e-14, "pgstar_bin1");
}

#[test]
fn terminal_get_history_info_terminal_writes_header_on_cadence() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("info_hdr");
    m.model_number = 4;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.write_header_frequency = 2;
        __cfg.output.terminal_interval = 2;
        __cfg.output.extra_terminal_output_file = String::from("info_hdr.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: None,
    });
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    get_history_info_terminal(&mut m, false, false, &sources).expect("info");
    let text = fs::read_to_string(dir.root.join("info_hdr.txt")).expect("read");
    assert!(
        text.contains("step") && m.aux.step_hist.just_wrote_terminal_header
    );
}

#[test]
fn terminal_get_history_info_terminal_writes_summary_when_enabled() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("info_sum");
    m.model_number = 3;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.write_header_frequency = 2;
        __cfg.output.terminal_interval = 2;
        __cfg.output.extra_terminal_output_file = String::from("info_sum.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: None,
    });
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    get_history_info_terminal(&mut m, true, false, &sources).expect("info");
    let text = fs::read_to_string(dir.root.join("info_sum.txt")).expect("read");
    assert!(!text.contains("Teff") && text.contains("initial dt"));
}

#[test]
fn terminal_write_terminal_header_skips_duplicate_model_number() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("hdr_dup");
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.extra_terminal_output_file = String::from("hdr.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: None,
    });
    write_terminal_header(&mut m);
    let len_first = fs::read_to_string(dir.root.join("hdr.txt"))
        .expect("read")
        .len();
    write_terminal_header(&mut m);
    let len_second = fs::read_to_string(dir.root.join("hdr.txt"))
        .expect("read")
        .len();
    assert_eq!(len_first, len_second);
}

#[test]
fn terminal_do_terminal_summary_records_trace_model_number() {
    let mut m = rich_star_model();
    m.model_number = 9;
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.num_trace_history_values = 1;
    }).unwrap();
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.trace_history_value_name[0] = String::from("star_mass");
    }).unwrap();
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    do_terminal_summary(&mut m, &sources).expect("do_terminal_summary");
    assert_eq!(m.aux.step_hist.history_data_model_number, 9);
}

#[test]
fn terminal_write_terminated_evolution_normal_returns_ok() {
    let mut m = rich_star_model();
    m.aux.step_hist.result_reason = ResultReason::Normal;
    assert!(write_terminated_evolution(&m).is_ok());
}

#[test]
fn terminal_write_terminated_evolution_non_normal_reasons_return_ok() {
    let mut m = rich_star_model();
    for reason in [
        ResultReason::DtIsZero,
        ResultReason::NonzeroIerr,
        ResultReason::HydroFailedToConverge,
        ResultReason::AdjustMeshFailed,
        ResultReason::TimestepLimits,
        ResultReason::AbsRelRunEErr,
        ResultReason::ForcedStop,
    ] {
        m.aux.step_hist.result_reason = reason;
        assert!(write_terminated_evolution(&m).is_ok(), "{reason:?}");
    }
}

#[test]
fn terminal_write_terminated_evolution_unset_returns_error() {
    let mut m = rich_star_model();
    m.aux.step_hist.result_reason = ResultReason::Unset;
    assert!(write_terminated_evolution(&m).is_err());
}

#[test]
fn terminal_write_retry_reason_normal_succeeds() {
    let mut m = rich_star_model();
    m.override_job_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.report_retries = true;
    }).unwrap();
    m.aux.step_hist.result_reason = ResultReason::Normal;
    assert!(write_retry_reason(&m).is_ok());
}

#[test]
fn terminal_write_retry_reason_unset_returns_error() {
    let mut m = rich_star_model();
    m.override_job_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.report_retries = true;
    }).unwrap();
    m.aux.step_hist.result_reason = ResultReason::Unset;
    assert!(write_retry_reason(&m).is_err());
}

#[test]
fn terminal_write_retry_reason_disabled_skips_unset_error() {
    let mut m = rich_star_model();
    m.override_job_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.report_retries = false;
    }).unwrap();
    m.aux.step_hist.result_reason = ResultReason::Unset;
    assert!(write_retry_reason(&m).is_ok());
}

#[test]
fn terminal_write_retry_reason_large_model_number_succeeds() {
    let mut m = rich_star_model();
    m.override_job_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.report_retries = true;
    }).unwrap();
    m.model_number_old = 1_000_000;
    m.aux.step_hist.result_reason = ResultReason::DtIsZero;
    assert!(write_retry_reason(&m).is_ok());
}

#[test]
fn terminal_after_evolve_output_normal_writes_extra_file() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("term_extra");
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.extra_terminal_output_file = String::from("term_extra.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: Some(1),
    });
    m.aux.step_hist.result_reason = ResultReason::Normal;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    after_evolve_terminal_output(&mut m, &sources).expect("after_evolve");
    let text =
        fs::read_to_string(dir.root.join("term_extra.txt")).expect("read");
    assert!(text.contains("step") && text.contains("Teff"));
}

#[test]
fn terminal_after_evolve_output_non_normal_skips_extra_file() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("term_skip");
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.extra_terminal_output_file = String::from("term_skip.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: Some(1),
    });
    m.aux.step_hist.result_reason = ResultReason::ForcedStop;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    after_evolve_terminal_output(&mut m, &sources).expect("skip");
    assert!(!dir.root.join("term_skip.txt").exists());
}

#[test]
fn terminal_after_evolve_output_unopenable_path_returns_ok() {
    let mut m = rich_star_model();
    let dir = TempDirGuard::new("term_unopenable");
    m.override_controls_with("test:cov4a1_history_profile_terminal", "test setup", |__cfg| {
        __cfg.output.extra_terminal_output_file = String::from("nonexistent_subdir/term.txt");
    }).unwrap();
    m.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.root.clone(),
        star_id: None,
    });
    m.aux.step_hist.result_reason = ResultReason::Normal;
    let extras = DefaultStarExtras;
    let sources = HistoryValueSources::single(&extras);
    assert!(after_evolve_terminal_output(&mut m, &sources).is_ok());
}

#[test]
fn history_eval_photosphere_column_density_matches_phot_state() {
    let mut m = rich_star_model();
    m.override_controls_with(
        "test:cov4a1_history_profile_terminal",
        "test setup",
        |c| {
            c.tau_factor = 0.5;
        },
    )
    .unwrap();
    let ctx =
        spyres_star::io::report::StepReportContext::compute_checked(&m)
            .expect("ctx");
    let yphot = ctx.phot.column_density.expect("tau_factor < 1");
    let r = history_map(
        &m,
        "photosphere_column_density\nphotosphere_log_column_density\n",
    );
    assert_eq!(r["photosphere_column_density"].to_bits(), yphot.to_bits());
    assert_eq!(
        r["photosphere_log_column_density"].to_bits(),
        safe_log10(yphot).to_bits()
    );
}

#[test]
fn profile_eval_eps_grav_composition_term_gates_and_errors_when_unset() {
    let mut m = rich_star_model();
    let extras = ProfileEvalExtras::default();
    let expected = 1.25e4_f64;
    m.aux.eps_grav_composition_term = vec![expected; m.nz];

    // Disabled gate returns 0.0.
    m.override_controls_with(
        "test:cov4a1_history_profile_terminal",
        "test setup",
        |c| {
            c.include_composition_in_eps_grav = false;
        },
    )
    .unwrap();
    let off = profile_map(&m, "eps_grav_composition_term\n", &[], &extras);
    assert_eq!(off["eps_grav_composition_term"][0].to_bits(), 0.0_f64.to_bits());

    // Enabled gate returns stored eps_grav_composition_term values.
    m.override_controls_with(
        "test:cov4a1_history_profile_terminal",
        "test setup",
        |c| {
            c.include_composition_in_eps_grav = true;
        },
    )
    .unwrap();
    let on = profile_map(&m, "eps_grav_composition_term\n", &[], &extras);
    assert_eq!(
        on["eps_grav_composition_term"][0].to_bits(),
        expected.to_bits()
    );

    // Enabled gate with unpopulated storage fails explicitly (#169).
    m.aux.eps_grav_composition_term.clear();
    let specs = parse_star_profile_columns_with_net(
        "eps_grav_composition_term\n",
        None,
        None,
    )
    .expect("parse eps_grav_composition_term");
    let err = format_star_profile_text_with_eval_extras(
        &m,
        &specs,
        &[],
        &[],
        &extras,
    )
    .expect_err("unset eps_grav_composition_term must error");
    assert!(err.to_string().contains("eps_grav_composition_term"), "{err}");
}

#[test]
fn profile_header_emits_m_center_and_v_center_only_when_nonzero() {
    let parse_header = |txt: &str| -> BTreeMap<String, String> {
        let mut lines = txt.lines();
        let _idx = lines.next().expect("header index line");
        let names = lines.next().expect("header names line");
        let vals = lines.next().expect("header values line");
        names
            .split_whitespace()
            .map(str::to_owned)
            .zip(vals.split_whitespace().map(str::to_owned))
            .collect()
    };

    let mut m = rich_star_model();
    let specs =
        parse_star_profile_columns_with_net("zone\n", None, None).expect("spec");
    let extras = ProfileEvalExtras::default();

    m.m_center = 0.0;
    m.v_center = 0.0;
    let txt_zero = format_star_profile_text_with_eval_extras(
        &m,
        &specs,
        &[],
        &[],
        &extras,
    )
    .expect("format zero center");
    let hdr_zero = parse_header(&txt_zero);
    assert!(!hdr_zero.contains_key("M_center"));
    assert!(!hdr_zero.contains_key("v_center"));

    m.m_center = 1.25e32;
    m.v_center = -2.5e6;
    let txt_set = format_star_profile_text_with_eval_extras(
        &m,
        &specs,
        &[],
        &[],
        &extras,
    )
    .expect("format nonzero center");
    let hdr_set = parse_header(&txt_set);
    let m_val: f64 = hdr_set
        .get("M_center")
        .expect("M_center header")
        .replace('D', "E")
        .parse()
        .expect("parse M_center");
    let v_val: f64 = hdr_set
        .get("v_center")
        .expect("v_center header")
        .replace('D', "E")
        .parse()
        .expect("parse v_center");
    assert_close(m_val, 1.25e32, 1.0e-12, "M_center");
    assert_close(v_val, -2.5e6, 1.0e-12, "v_center");
}
