// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#345` (`COV4a-1`) tests for `state/star_lib.rs`,
//! `state/star_lib_namelist.rs`, and `state/star_utils_ext.rs`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

use spyres_chem::{NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{CLIGHT, CRAD, LN10, PI, PI4};
use spyres_math::{exp, pow2, pow3, safe_log10};
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::vars::{GetResultsFace, GetResultsIn};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::io::model_io::read_mod_str;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::rsp::hyd_work::RspHydWork;
use spyres_star::state::star_ad::{StarAdExt, StarAdOrder1};
use spyres_star::state::star_lib::{
    change_to_xa_for_accretion, current_abundance_at_point,
    current_abundance_in_section, get_current_abundance, get_current_y,
    get_current_y_at_point, get_current_y_in_section, get_current_z,
    get_current_z_at_point, get_current_z_in_section, rsp_do1_eos_and_kap,
    set_abundance_ratio_in_section, set_y_in_section, set_z_in_section,
    star_basic_composition_info, star_build_atm, star_do_eos_for_cell,
    star_do_kap_for_cell, star_get_atm_pt, star_get_kap, star_get_surf_pt,
    star_mlt_grad_t, star_mlt_results, star_new_model_for_build,
    star_normalize_dqs, star_relax_uniform_omega, star_set_abundance_ratio,
    star_set_dm_bar, star_set_m_and_dm, star_set_mlt_vars, star_set_qs,
    star_set_xqs, star_set_y, star_set_z, star_solve_eos_given_pgas_t,
    star_solve_eos_given_pgas_t_auto, star_write_model,
    star_xa_for_standard_metals,
};
use spyres_star::state::star_lib_namelist::{
    do_write_star_job, get_control, get_star_job, set_control, set_star_job,
    write_controls,
};
use spyres_star::state::star_utils_ext::{
    cooling_time_scale, do_boxcar_mixing, eps_nuc_time_scale,
    eval_cell_section_total_energy, eval_deltam_total_from_profile,
    eval_integrated_total_energy_profile,
    eval_total_energy_integrals_and_profile, find_cell_for_mass, foreach_cell,
    get_ladv, get_lconv, get_log_concentration, get_lrad, get_phi_joss,
    get_t_from_xh, get_tau_at_r, get_total_energy_integral,
    get_total_energy_integral_outward, interp_xa_to_pt, lookup_nameofequ,
    lookup_nameofvar, model_var_and_equ_names, qhse_time_scale,
    reset_epsnuc_vectors, safe_div, save_eqn_dxa_partials, set_zero_alpha_rti,
    smooth_abundances, tau_eff,
};
use spyres_star::{load_zams_model, set_hydro_vars, StarModel};
use spyres_turb::MltOption;

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_cov4a1_statelib_{tag}_{}_{id}",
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

fn build_zams_hydrated() -> StarModel {
    let ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("load zams");
    model.dt = model.dt_next;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    model.save_start_values().expect("save_start_values");
    model.save_old_values();
    model
}

fn zams_hydrated() -> StarModel {
    static ZAMS_HYDRATED: OnceLock<StarModel> = OnceLock::new();
    ZAMS_HYDRATED.get_or_init(build_zams_hydrated).clone()
}

fn zams_with_v_flag() -> StarModel {
    let mut m = zams_hydrated();
    let nz = m.nz;
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    m.v.fill(1.0e4);
    m.v_start.fill(0.5e4);
    m.aux.mixing.l_conv.resize(nz, 0.0);
    m
}

fn rti_test_model(nz: usize) -> StarModel {
    let h1 = NuclideCatalog::builtin_ref()
        .get_nuclide_index("h1")
        .expect("h1");
    let ctrl = StarControls {
        u_flag: true,
        rti_flag: true,
        ..StarControls::default()
    };
    StarModel::new(nz, vec![h1], StarJobControls::default(), ctrl)
}

fn sample_mlt_results_input(m: &StarModel) -> GetResultsIn {
    GetResultsIn {
        r: StarAdOrder1::constant(m.r[1]),
        l: StarAdOrder1::constant(m.lum[1]),
        t: StarAdOrder1::constant(m.t[1]),
        p: StarAdOrder1::constant(m.peos[1]),
        opacity: StarAdOrder1::constant(m.opacity[1]),
        rho: StarAdOrder1::constant(m.rho[1]),
        chi_rho: StarAdOrder1::constant(1.0),
        chi_t: StarAdOrder1::constant(1.0),
        cp: StarAdOrder1::constant(m.cp[1]),
        gradr: StarAdOrder1::constant(m.gradr[1]),
        grada: StarAdOrder1::constant(m.grada[1]),
        scale_height: StarAdOrder1::constant(m.scale_height[1]),
        iso: m.chem_id[0],
        cgrav: m.cgrav[1],
        m: m.m[1],
        gradl_composition_term: 0.0,
        mixing_length_alpha: 2.0,
        alpha_semiconvection: 0.0,
        thermohaline_coeff: 0.0,
        face: GetResultsFace::Given {
            dv: StarAdOrder1::ZERO,
            energy: StarAdOrder1::ZERO,
            xh1: m.xh_mass[1],
        },
    }
}

// =========================================================================
// state/star_lib.rs
// =========================================================================

#[test]
fn star_lib_new_model_for_build_valid_net_populates_rate_factors() {
    let model = star_new_model_for_build(
        "basic.net",
        6,
        StarControls::default(),
        StarJobControls::default(),
        None,
    )
    .expect("star_new_model_for_build");
    assert!(model.aux.rate_factors.is_some());
}

#[test]
fn star_lib_new_model_for_build_unknown_net_returns_error() {
    let res = star_new_model_for_build(
        "nonexistent_net_xyz.net",
        6,
        StarControls::default(),
        StarJobControls::default(),
        None,
    );
    assert!(res.is_err());
}

#[test]
fn star_lib_normalize_dqs_perturbed_dqs_sums_to_unity() {
    let mut m = zams_hydrated();
    let ratio_before = m.dq[0] / m.dq[1];
    m.dq[0] *= 2.0;
    star_normalize_dqs(&mut m).expect("normalize dqs");
    let sum: f64 = m.dq[..m.nz].iter().sum();
    assert!((sum - 1.0).abs() < 1.0e-12, "sum={sum}");
    assert!((m.dq[0] / m.dq[1] - 2.0 * ratio_before).abs() < 1.0e-12);
}

#[test]
fn star_lib_set_qs_normalized_dqs_sets_surface_q_unity() {
    let mut m = zams_hydrated();
    star_normalize_dqs(&mut m).expect("normalize dqs");
    star_set_qs(&mut m).expect("set qs");
    assert!((m.q[0] - 1.0).abs() < 1.0e-14);
}

#[test]
fn star_lib_set_m_and_dm_valid_model_matches_xmstar() {
    let mut m = zams_hydrated();
    star_set_m_and_dm(&mut m);
    let dm_sum: f64 = m.dm[..m.nz].iter().sum();
    assert!((dm_sum - m.xmstar).abs() <= 1.0e-12 * m.xmstar);
}

#[test]
fn star_lib_set_dm_bar_valid_model_populates_positive_dm_bar() {
    let mut m = zams_hydrated();
    star_set_m_and_dm(&mut m);
    star_set_dm_bar(&mut m).expect("set dm bar");
    assert!(m.dm_bar[1] > 0.0);
}

#[test]
fn star_lib_set_xqs_valid_dq_complements_q() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    star_normalize_dqs(&mut m).expect("normalize dqs");
    star_set_qs(&mut m).expect("set qs");
    let mut xq = vec![0.0_f64; nz];
    star_set_xqs(nz, &mut xq, &mut m.dq).expect("set xqs");
    assert!((xq[0] + m.q[0] - 1.0).abs() < 1.0e-14);
}

#[test]
fn star_lib_change_to_xa_for_accretion_bounded_range_copies_surface_xa() {
    let mut m = zams_hydrated();
    let surf_h1 = m.cell_xa(0)[0];
    m.cell_xa_mut(2)[0] = 0.25;
    change_to_xa_for_accretion(&mut m, -1, 5).expect("accretion xa");
    assert!((m.cell_xa(2)[0] - surf_h1).abs() < 1.0e-14);
}

#[test]
fn star_lib_change_to_xa_for_accretion_bad_fractions_returns_error() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = true;
        __cfg.mix_wind.num_accretion_species = 1;
        __cfg.accretion_species_id = vec![String::from("h1")];
        __cfg.accretion_species_xa = vec![0.1];
    }).unwrap();
    assert!(change_to_xa_for_accretion(&mut m, -1, 5).is_err());
}

#[test]
fn star_lib_change_to_xa_for_accretion_bad_fractions_sets_retry_message() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.accrete_same_as_surface = false;
        __cfg.accrete_given_mass_fractions = true;
        __cfg.mix_wind.num_accretion_species = 1;
        __cfg.accretion_species_id = vec![String::from("h1")];
        __cfg.accretion_species_xa = vec![0.1];
    }).unwrap();
    let _ = change_to_xa_for_accretion(&mut m, -1, 5);
    assert!(m.retry_message.contains("get_xa_for_accretion"));
}

#[test]
fn star_lib_basic_composition_info_valid_cell_sums_to_unity() {
    let mut m = zams_hydrated();
    change_to_xa_for_accretion(&mut m, -1, 5).expect("accretion xa");
    star_basic_composition_info(&mut m, 0).expect("basic comp");
    assert!((m.xh_mass[0] + m.yhe_mass[0] + m.z_mass[0] - 1.0).abs() < 1.0e-12);
}

#[test]
fn star_lib_get_current_y_whole_star_matches_full_section() {
    let m = zams_hydrated();
    let y_all = get_current_y(&m).expect("get_current_y");
    let y_sec =
        get_current_y_in_section(&m, 0, m.nz - 1).expect("get_current_y_sec");
    assert!((y_all - y_sec).abs() < 1.0e-14);
}

#[test]
fn star_lib_get_current_y_in_section_outer_cells_is_nonnegative() {
    let m = zams_hydrated();
    let y_sec = get_current_y_in_section(&m, 0, 2).expect("y sec");
    assert!(y_sec >= 0.0);
}

#[test]
fn star_lib_get_current_y_at_point_surface_matches_single_cell_section() {
    let m = zams_hydrated();
    let y_pt = get_current_y_at_point(&m, 0).expect("y pt");
    let y_sec = get_current_y_in_section(&m, 0, 0).expect("y sec");
    assert!((y_pt - y_sec).abs() < 1.0e-14);
}

#[test]
fn star_lib_get_current_z_whole_star_matches_full_section() {
    let m = zams_hydrated();
    let z_all = get_current_z(&m).expect("get_current_z");
    let z_sec =
        get_current_z_in_section(&m, 0, m.nz - 1).expect("get_current_z_sec");
    assert!((z_all - z_sec).abs() < 1.0e-14);
}

#[test]
fn star_lib_get_current_z_at_point_surface_is_nonnegative() {
    let m = zams_hydrated();
    let z_pt = get_current_z_at_point(&m, 0).expect("z pt");
    assert!(z_pt >= 0.0);
}

#[test]
fn star_lib_get_current_abundance_h1_matches_mass_weighted_average() {
    let m = zams_hydrated();
    let h1 = m.chem_id[0];
    let dm_sum: f64 = m.dm[..m.nz].iter().sum();
    let weighted: f64 =
        (0..m.nz).map(|k| m.dm[k] * m.cell_xa(k)[0]).sum::<f64>() / dm_sum;
    let got = get_current_abundance(&m, h1).expect("get_current_abundance");
    assert!((got - weighted).abs() < 1.0e-12);
}

#[test]
fn star_lib_current_abundance_in_section_outer_cells_is_positive() {
    let m = zams_hydrated();
    let h1 = m.chem_id[0];
    let abund = current_abundance_in_section(&m, h1, 0, 2).expect("abund sec");
    assert!(abund > 0.0);
}

#[test]
fn star_lib_current_abundance_at_point_surface_matches_cell_xa() {
    let m = zams_hydrated();
    let h1 = m.chem_id[0];
    let got = current_abundance_at_point(&m, h1, 0).expect("abund pt");
    assert!((got - m.cell_xa(0)[0]).abs() < 1.0e-14);
}

#[test]
fn star_lib_get_current_abundance_oob_iso_returns_error() {
    let m = zams_hydrated();
    let oob = m.net_iso.len() + 1;
    assert!(get_current_abundance(&m, oob).is_err());
}

#[test]
fn star_lib_star_set_y_whole_star_updates_helium_fraction() {
    let mut m = zams_hydrated();
    star_set_y(&mut m, 0.27).expect("star_set_y");
    assert!((get_current_y(&m).expect("y check") - 0.27).abs() < 1.0e-12);
}

#[test]
fn star_lib_set_y_in_section_outer_range_updates_helium_fraction() {
    let mut m = zams_hydrated();
    set_y_in_section(&mut m, 0.25, 0, 1).expect("set y sec");
    assert!(
        (get_current_y_in_section(&m, 0, 1).expect("y check") - 0.25).abs()
            < 1.0e-12
    );
}

#[test]
fn star_lib_star_set_z_whole_star_updates_metallicity() {
    let mut m = zams_hydrated();
    star_set_z(&mut m, 0.03).expect("star_set_z");
    assert!((get_current_z(&m).expect("z check") - 0.03).abs() < 1.0e-12);
}

#[test]
fn star_lib_set_z_in_section_outer_range_updates_metallicity() {
    let mut m = zams_hydrated();
    star_set_z(&mut m, 0.03).expect("star_set_z");
    set_z_in_section(&mut m, 0.02, 0, 1).expect("set_z_in_section");
    assert!(
        (get_current_z_at_point(&m, 0).expect("z check") - 0.02).abs()
            < 1.0e-12
    );
}

#[test]
fn star_lib_set_abundance_ratio_whole_star_updates_species_ratio() {
    let mut m = zams_hydrated();
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    star_set_abundance_ratio(&mut m, h1, he4, 2.0).expect("ratio");
    let x_h1 = current_abundance_at_point(&m, h1, 0).expect("h1 pt");
    let x_he4 = current_abundance_at_point(&m, he4, 0).expect("he4 pt");
    assert!((x_h1 / x_he4 - 2.0).abs() < 1.0e-12);
}

#[test]
fn star_lib_set_abundance_ratio_in_section_leaves_interior_unchanged() {
    let mut m = zams_hydrated();
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let k_mid = m.nz / 2;
    let h1_mid_before =
        current_abundance_at_point(&m, h1, k_mid).expect("h1 mid before");
    set_abundance_ratio_in_section(&mut m, h1, he4, 3.0, 0, 1)
        .expect("ratio section");
    let h1_mid_after =
        current_abundance_at_point(&m, h1, k_mid).expect("h1 mid after");
    assert!((h1_mid_after - h1_mid_before).abs() < 1.0e-14);
}

#[test]
fn star_lib_xa_for_standard_metals_valid_inputs_sums_to_unity() {
    let m = zams_hydrated();
    let xa = star_xa_for_standard_metals(
        &m, &m.chem_id, 0.70, 0.0, 0.0, 0.28, 3, true,
    )
    .expect("standard metals");
    assert!((xa.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
}

#[test]
fn star_lib_build_atm_valid_surface_produces_nonempty_points() {
    let m = zams_hydrated();
    let atm = star_build_atm(&m, m.lum[0], m.r[0], m.teff, m.m[0], m.cgrav[0])
        .expect("build_atm");
    assert_ne!(atm.points.len(), 0);
}

#[test]
fn star_lib_get_atm_pt_valid_surface_returns_finite_ln_t() {
    let mut m = zams_hydrated();
    let (tau_base, lum0, r0, m0, cg0, teff0) =
        (m.tau_base, m.lum[0], m.r[0], m.m[0], m.cgrav[0], m.teff);
    let atm_pt =
        star_get_atm_pt(&mut m, tau_base, lum0, r0, m0, cg0, false, teff0)
            .expect("get_atm_pt");
    assert!(atm_pt.ln_t.is_finite());
}

#[test]
fn star_lib_get_surf_pt_valid_model_returns_finite_ln_t() {
    let mut m = zams_hydrated();
    let surf_pt =
        star_get_surf_pt(&mut m, false, true, true).expect("get_surf_pt");
    assert!(surf_pt.ln_t.is_finite());
}

#[test]
fn star_lib_solve_eos_given_pgas_t_valid_state_returns_finite_pgas() {
    let m = zams_hydrated();
    let xa0 = m.cell_xa(0).to_vec();
    let log_t0 = m.ln_t[0] / LN10;
    let log_pg0 = safe_log10(m.pgas[0]);
    let (_, eos1) = star_solve_eos_given_pgas_t(
        &m,
        1,
        &xa0,
        log_t0,
        log_pg0,
        m.lnd[0] / LN10,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve eos");
    assert!(eos1.res[spyres_eos::I_LN_PGAS].is_finite());
}

#[test]
fn star_lib_solve_eos_given_pgas_t_auto_matches_initial_guess_solve() {
    let m = zams_hydrated();
    let xa0 = m.cell_xa(0).to_vec();
    let log_t0 = m.ln_t[0] / LN10;
    let log_pg0 = safe_log10(m.pgas[0]);
    let (lr1, _) = star_solve_eos_given_pgas_t(
        &m,
        1,
        &xa0,
        log_t0,
        log_pg0,
        m.lnd[0] / LN10,
        1.0e-9,
        1.0e-9,
    )
    .expect("solve eos");
    let (lr2, _) = star_solve_eos_given_pgas_t_auto(
        &m, 1, &xa0, log_t0, log_pg0, 1.0e-9, 1.0e-9,
    )
    .expect("solve eos auto");
    assert!((lr1 - lr2).abs() < 1.0e-6);
}

#[test]
fn star_lib_do_eos_for_cell_surface_zone_keeps_pgas_positive() {
    let mut m = zams_hydrated();
    star_do_eos_for_cell(&mut m, 0).expect("do eos cell");
    assert!(m.pgas[0].is_finite() && m.pgas[0] > 0.0);
}

#[test]
fn star_lib_do_kap_for_cell_surface_zone_keeps_opacity_positive() {
    let mut m = zams_hydrated();
    star_do_kap_for_cell(&mut m, 0).expect("do kap cell");
    assert!(m.opacity[0].is_finite() && m.opacity[0] > 0.0);
}

#[test]
fn star_lib_get_kap_surface_zone_returns_positive_opacity() {
    let mut m = zams_hydrated();
    let xa0 = m.cell_xa(0).to_vec();
    let log_t0 = m.ln_t[0] / LN10;
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.solver_test_kap_partials = true;
    }).unwrap();
    let (zbar0, log_rho0, lnfe0, eta0) =
        (m.zbar[0], m.lnd[0] / LN10, m.lnfree_e[0], m.eta[0]);
    let (_, kap, _, _) = star_get_kap(
        &mut m,
        1,
        zbar0,
        &xa0,
        log_rho0,
        log_t0,
        [lnfe0, 0.0, 0.0],
        [eta0, 0.0, 0.0],
    )
    .expect("get_kap");
    assert!(kap > 0.0);
}

#[test]
fn star_lib_get_kap_test_partials_cell_zeroes_partials_state() {
    let mut m = zams_hydrated();
    let xa0 = m.cell_xa(0).to_vec();
    let log_t0 = m.ln_t[0] / LN10;
    let (zbar0, log_rho0, lnfe0, eta0) =
        (m.zbar[0], m.lnd[0] / LN10, m.lnfree_e[0], m.eta[0]);
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.solver_test_kap_partials = true;
        __cfg.solver_test_partials_k = 1;
        __cfg.solver_test_partials_call_number = 0;
        __cfg.solver_test_partials_iter_number = 0;
    }).unwrap();
    m.solver_call_number = 0;
    m.aux.solver_iter = 0;
    m.aux.solver_test_partials_val = 42.0;
    m.aux.solver_test_partials_dval_dx = 7.0;
    let _ = star_get_kap(
        &mut m,
        1,
        zbar0,
        &xa0,
        log_rho0,
        log_t0,
        [lnfe0, 0.0, 0.0],
        [eta0, 0.0, 0.0],
    )
    .expect("get_kap test partials");
    assert_eq!(m.aux.solver_test_partials_val, 0.0);
}

#[test]
fn star_lib_mlt_grad_t_interior_cell_returns_finite_gradient() {
    let mut m = zams_hydrated();
    let vals = [
        m.r[1],
        m.lum[1],
        m.t[1],
        m.peos[1],
        m.opacity[1],
        m.rho[1],
        1.0,
        1.0,
        m.cp[1],
        m.gradr[1],
        m.grada[1],
        m.scale_height[1],
    ];
    let (iso0, xh1, cg1, m1) = (m.chem_id[0], m.xh_mass[1], m.cgrav[1], m.m[1]);
    let (_, mlt_arr) = star_mlt_grad_t(
        &mut m,
        MltOption::Cox,
        vals,
        iso0,
        xh1,
        cg1,
        m1,
        0.0,
        2.0,
    )
    .expect("mlt_grad_t");
    assert!(mlt_arr[0].is_finite());
}

#[test]
fn star_lib_mlt_results_interior_cell_returns_finite_grad_t() {
    let mut m = zams_hydrated();
    let inp = sample_mlt_results_input(&m);
    let xh1 = m.xh_mass[1];
    let mlt_res = star_mlt_results(&mut m, 1, MltOption::Cox, &inp, xh1)
        .expect("mlt_res");
    assert!(mlt_res.grad_t.val.is_finite());
}

#[test]
fn star_lib_set_mlt_vars_whole_star_produces_finite_grad_t() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    star_set_mlt_vars(&mut m, 0, nz - 1).expect("set_mlt_vars");
    assert!(m.gradt[1].is_finite());
}

#[test]
fn star_lib_rsp_do1_eos_and_kap_zero_index_returns_error() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let xa0 = m.cell_xa(0).to_vec();
    m.aux.rsp.resize(nz);
    for k in 0..nz {
        m.aux.rsp.vol_rsp[k] = 1.0 / m.rho[k];
    }
    let chem = RspChemCache::from_xa(&m.chem_id, xa0).expect("chem cache");
    let mut wk = RspHydWork::from_model(&m);
    assert!(rsp_do1_eos_and_kap(&mut m, &chem, &mut wk, 0).is_err());
}

#[test]
fn star_lib_rsp_do1_eos_and_kap_surface_index_succeeds() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let xa0 = m.cell_xa(0).to_vec();
    m.aux.rsp.resize(nz);
    for k in 0..nz {
        m.aux.rsp.vol_rsp[k] = 1.0 / m.rho[k];
    }
    let chem = RspChemCache::from_xa(&m.chem_id, xa0).expect("chem cache");
    let mut wk = RspHydWork::from_model(&m);
    assert!(rsp_do1_eos_and_kap(&mut m, &chem, &mut wk, 1).is_ok());
}

#[test]
fn star_lib_write_model_valid_path_roundtrips_via_read_mod_str() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("write_mod");
    let mod_path = dir.root.join("out.mod");
    star_write_model(&m, &mod_path).expect("write_model");
    let text = fs::read_to_string(&mod_path).expect("read written mod");
    let parsed = read_mod_str(
        &text,
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("parse mod");
    assert_eq!(parsed.nz, m.nz);
}

#[test]
fn star_lib_write_model_missing_dir_returns_io_error() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("write_mod_err");
    let bad_path = dir.root.join("missing_subdir").join("out.mod");
    assert!(star_write_model(&m, &bad_path).is_err());
}

#[test]
fn star_lib_relax_uniform_omega_invalid_kind_returns_error() {
    let mut m = zams_hydrated();
    let mut extras = DefaultStarExtras;
    assert!(
        star_relax_uniform_omega(&mut m, 99, 1.0e-5, 1, 1.0, &mut extras)
            .is_err()
    );
}

#[test]
fn star_lib_relax_uniform_omega_kind_zero_without_rotation_succeeds() {
    let mut m = zams_hydrated();
    let mut extras = DefaultStarExtras;
    assert!(
        star_relax_uniform_omega(&mut m, 0, 1.0e-5, 0, 1.0, &mut extras)
            .is_ok()
    );
}

#[test]
fn star_lib_relax_uniform_omega_kind_one_without_rotation_succeeds() {
    let mut m = zams_hydrated();
    let mut extras = DefaultStarExtras;
    assert!(
        star_relax_uniform_omega(&mut m, 1, 0.25, 0, 1.0, &mut extras).is_ok()
    );
}

#[test]
fn star_lib_relax_uniform_omega_kind_two_without_rotation_succeeds() {
    let mut m = zams_hydrated();
    let mut extras = DefaultStarExtras;
    assert!(
        star_relax_uniform_omega(&mut m, 2, 1.0e6, 0, 1.0, &mut extras).is_ok()
    );
}

// =========================================================================
// state/star_lib_namelist.rs
// =========================================================================

#[test]
fn star_lib_namelist_set_get_control_float_roundtrips_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "initial_mass", "2.5d0").expect("set float control");
    assert!(get_control(&m, "initial_mass")
        .expect("get float")
        .starts_with("2.5"));
}

#[test]
fn star_lib_namelist_set_get_control_bool_roundtrips_logical() {
    let mut m = zams_hydrated();
    set_control(&mut m, "use_gold_tolerances", ".false.").expect("set bool");
    assert_eq!(
        get_control(&m, "use_gold_tolerances").expect("get bool"),
        "F"
    );
}

#[test]
fn star_lib_namelist_set_get_control_int_roundtrips_integer() {
    let mut m = zams_hydrated();
    set_control(&mut m, "max_model_number", "42").expect("set int");
    assert_eq!(get_control(&m, "max_model_number").expect("get int"), "42");
}

#[test]
fn star_lib_namelist_set_get_control_string_roundtrips_text() {
    let mut m = zams_hydrated();
    set_control(&mut m, "log_directory", "'LOGS_COV'").expect("set str");
    assert_eq!(
        get_control(&m, "log_directory").expect("get dir"),
        "LOGS_COV"
    );
}

#[test]
fn star_lib_namelist_set_get_control_enum_roundtrips_variant() {
    let mut m = zams_hydrated();
    set_control(&mut m, "mlt_option", "'Henyey'").expect("set mlt_option");
    assert_eq!(get_control(&m, "mlt_option").expect("get mlt"), "Henyey");
}

#[test]
fn star_lib_namelist_set_get_control_option_float_roundtrips_some() {
    let mut m = zams_hydrated();
    set_control(&mut m, "log_l_upper_limit", "2.25d0").expect("set opt float");
    assert_eq!(
        get_control(&m, "log_l_upper_limit").expect("get opt float"),
        "2.25"
    );
}

#[test]
fn star_lib_namelist_set_get_control_real_array_roundtrips_element() {
    let mut m = zams_hydrated();
    set_control(&mut m, "x_ctrl(1)", "3.5d0").expect("set x_ctrl");
    assert_eq!(get_control(&m, "x_ctrl(1)").expect("get x_ctrl"), "3.5");
}

#[test]
fn star_lib_namelist_set_get_control_int_array_roundtrips_element() {
    let mut m = zams_hydrated();
    set_control(&mut m, "x_integer_ctrl(2)", "17").expect("set x_integer_ctrl");
    assert_eq!(
        get_control(&m, "x_integer_ctrl(2)").expect("get x_integer_ctrl"),
        "17"
    );
}

#[test]
fn star_lib_namelist_set_get_control_bool_array_roundtrips_element() {
    let mut m = zams_hydrated();
    set_control(&mut m, "x_logical_ctrl(3)", ".true.")
        .expect("set x_logical_ctrl");
    assert_eq!(
        get_control(&m, "x_logical_ctrl(3)").expect("get x_logical_ctrl"),
        "T"
    );
}

#[test]
fn star_lib_namelist_set_get_control_str_array_roundtrips_element() {
    let mut m = zams_hydrated();
    set_control(&mut m, "x_character_ctrl(1)", "'cov_tag'")
        .expect("set x_character_ctrl");
    assert_eq!(
        get_control(&m, "x_character_ctrl(1)").expect("get x_character_ctrl"),
        "cov_tag"
    );
}

#[test]
fn star_lib_namelist_set_get_control_rsp_prefixed_roundtrips_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "rsp_alfa", "1.5d0").expect("set rsp_alfa");
    assert_eq!(get_control(&m, "rsp_alfa").expect("get rsp_alfa"), "1.5");
}

#[test]
fn star_lib_namelist_set_get_control_rsp_special_key_roundtrips_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "min_logt_for_opacity_factor_off", "4.2d0")
        .expect("set rsp special");
    assert_eq!(
        get_control(&m, "min_logt_for_opacity_factor_off")
            .expect("get rsp special"),
        "4.2"
    );
}

#[test]
fn star_lib_namelist_set_get_control_rsp2_prefixed_roundtrips_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "rsp2_alfad", "1.25d0").expect("set rsp2_alfad");
    assert_eq!(
        get_control(&m, "rsp2_alfad").expect("get rsp2_alfad"),
        "1.25"
    );
}

#[test]
fn star_lib_namelist_set_get_control_rsp2_special_key_roundtrips_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "use_tdc_enthalpy_flux_limiter", ".false.")
        .expect("set rsp2 special");
    assert_eq!(
        get_control(&m, "use_tdc_enthalpy_flux_limiter")
            .expect("get rsp2 special"),
        "F"
    );
}

#[test]
fn star_lib_namelist_set_get_control_job_bool_scalar_roundtrips_section() {
    let mut m = zams_hydrated();
    set_control(&mut m, "use_other_build_initial_model", ".false.")
        .expect("set job-stored control bool");
    assert_eq!(
        get_control(&m, "use_other_build_initial_model").expect("get bool"),
        "F"
    );
}

#[test]
fn star_lib_namelist_set_get_control_job_str_scalar_roundtrips_section() {
    let mut m = zams_hydrated();
    set_control(&mut m, "pulse_data_format", "'FGONG'")
        .expect("set pulse_data_format");
    assert_eq!(
        get_control(&m, "pulse_data_format").expect("get pulse_data_format"),
        "FGONG"
    );
}

#[test]
fn star_lib_namelist_set_get_control_unwired_int_scalar_roundtrips_section() {
    let mut m = zams_hydrated();
    set_control(&mut m, "max_num_gyre_points", "250")
        .expect("set max_num_gyre_points");
    assert_eq!(
        get_control(&m, "max_num_gyre_points")
            .expect("get max_num_gyre_points"),
        "250"
    );
}

#[test]
fn star_lib_namelist_set_get_control_unwired_float_scalar_roundtrips_section() {
    let mut m = zams_hydrated();
    set_control(&mut m, "mach1_mass_upper_limit", "1.5d0")
        .expect("set mach1_mass_upper_limit");
    assert_eq!(
        get_control(&m, "mach1_mass_upper_limit")
            .expect("get mach1_mass_upper_limit"),
        "1.5"
    );
}

#[test]
fn star_lib_namelist_set_get_control_unwired_indexed_bool_roundtrips_section() {
    let mut m = zams_hydrated();
    set_control(&mut m, "read_extra_controls_inlist(1)", ".true.")
        .expect("set read_extra_controls_inlist");
    assert_eq!(
        get_control(&m, "read_extra_controls_inlist(1)")
            .expect("get read_extra_controls_inlist"),
        "T"
    );
}

#[test]
fn star_lib_namelist_get_control_case_and_space_insensitive_matches() {
    let mut m = zams_hydrated();
    set_control(&mut m, "x_ctrl(1)", "6.25d0").expect("set x_ctrl");
    assert_eq!(get_control(&m, " X_CTRL( 1 ) ").expect("get"), "6.25");
}

#[test]
fn star_lib_namelist_set_control_null_assignment_preserves_existing_value() {
    let mut m = zams_hydrated();
    set_control(&mut m, "initial_mass", "3.0d0").expect("set mass");
    set_control(&mut m, "initial_mass", "").expect("null assignment");
    assert!(get_control(&m, "initial_mass")
        .expect("get mass")
        .starts_with("3.0"));
}

#[test]
fn star_lib_namelist_set_control_unknown_key_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_control(&mut m, "not_a_real_ctrl_xyz", "1").is_err());
}

#[test]
fn star_lib_namelist_get_control_unknown_key_returns_error() {
    let m = zams_hydrated();
    assert!(get_control(&m, "not_a_real_ctrl_xyz").is_err());
}

#[test]
fn star_lib_namelist_set_control_invalid_type_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_control(&mut m, "initial_mass", "'not_a_float'").is_err());
}

#[test]
fn star_lib_namelist_set_control_invalid_enum_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_control(&mut m, "mlt_option", "'InvalidMlt'").is_err());
}

#[test]
fn star_lib_namelist_set_control_malformed_syntax_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_control(&mut m, "initial_mass", "'unterminated").is_err());
}

#[test]
fn star_lib_namelist_set_control_blank_key_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_control(&mut m, "   ", "1").is_err());
}

#[test]
fn star_lib_namelist_set_get_star_job_bool_roundtrips_logical() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "save_model_when_terminate", ".true.")
        .expect("set sj bool");
    assert_eq!(
        get_star_job(&m, "save_model_when_terminate").expect("get sj"),
        "T"
    );
}

#[test]
fn star_lib_namelist_set_get_star_job_str_roundtrips_text() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "new_net_name", "'approx21.net'").expect("set sj str");
    assert_eq!(
        get_star_job(&m, "new_net_name").expect("get net"),
        "approx21.net"
    );
}

#[test]
fn star_lib_namelist_set_get_star_job_int_roundtrips_integer() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "steps_to_take_before_terminate", "12")
        .expect("set sj int");
    assert_eq!(
        get_star_job(&m, "steps_to_take_before_terminate").expect("get sj int"),
        "12"
    );
}

#[test]
fn star_lib_namelist_set_get_star_job_float_roundtrips_value() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "pre_ms_t_c", "4.5d5").expect("set sj float");
    assert_eq!(
        get_star_job(&m, "pre_ms_t_c").expect("get sj float"),
        "450000.0"
    );
}

#[test]
fn star_lib_namelist_set_get_star_job_indexed_float_roundtrips_element() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "special_rate_factor(1)", "2.5d0")
        .expect("set special_rate_factor");
    assert_eq!(
        get_star_job(&m, "special_rate_factor(1)")
            .expect("get special_rate_factor"),
        "2.5"
    );
}

#[test]
fn star_lib_namelist_set_get_star_job_quoted_apostrophe_roundtrips_text() {
    let mut m = zams_hydrated();
    set_star_job(&mut m, "new_net_name", "'a''b.net'").expect("set sj quote");
    assert_eq!(
        get_star_job(&m, "new_net_name").expect("get sj quote"),
        "a'b.net"
    );
}

#[test]
fn star_lib_namelist_set_star_job_unknown_key_returns_error() {
    let mut m = zams_hydrated();
    assert!(set_star_job(&mut m, "bad_sj_key_xyz", "1").is_err());
}

#[test]
fn star_lib_namelist_get_star_job_unknown_key_returns_error() {
    let m = zams_hydrated();
    assert!(get_star_job(&m, "bad_sj_key_xyz").is_err());
}

#[test]
fn star_lib_namelist_set_star_job_invalid_type_returns_error() {
    let mut m = zams_hydrated();
    let res = set_star_job(&mut m, "save_model_when_terminate", "'bad'");
    assert!(res.is_err());
}

#[test]
fn star_lib_namelist_set_star_job_malformed_syntax_returns_error() {
    let mut m = zams_hydrated();
    assert!(
        set_star_job(&mut m, "save_model_when_terminate", "'unterminated")
            .is_err()
    );
}

#[test]
fn star_lib_namelist_write_controls_valid_path_writes_section() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("nml_ctrl");
    let ctrl_path = dir.root.join("controls.nml");
    write_controls(&m, ctrl_path.to_str().expect("utf8"))
        .expect("write_controls");
    assert!(fs::read_to_string(&ctrl_path)
        .expect("read ctrl")
        .contains("&controls"));
}

#[test]
fn star_lib_namelist_write_controls_missing_dir_returns_io_error() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("nml_ctrl_err");
    let bad_path = dir.root.join("missing_subdir").join("controls.nml");
    assert!(write_controls(&m, bad_path.to_str().expect("utf8")).is_err());
}

#[test]
fn star_lib_namelist_do_write_star_job_valid_path_writes_section() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("nml_sj");
    let sj_path = dir.root.join("star_job.nml");
    do_write_star_job(&m, sj_path.to_str().expect("utf8")).expect("write_sj");
    assert!(fs::read_to_string(&sj_path)
        .expect("read sj")
        .contains("&star_job"));
}

#[test]
fn star_lib_namelist_do_write_star_job_blank_path_returns_error() {
    let m = zams_hydrated();
    assert!(do_write_star_job(&m, "   ").is_err());
}

#[test]
fn star_lib_namelist_do_write_star_job_missing_dir_returns_io_error() {
    let m = zams_hydrated();
    let dir = TempDirGuard::new("nml_sj_err");
    let bad_path = dir.root.join("missing_subdir").join("star_job.nml");
    assert!(do_write_star_job(&m, bad_path.to_str().expect("utf8")).is_err());
}

// =========================================================================
// state/star_utils_ext.rs
// =========================================================================

#[test]
fn star_utils_ext_foreach_cell_empty_range_visits_zero_cells() {
    let mut m = zams_with_v_flag();
    let mut count = 0usize;
    foreach_cell(&mut m, 3, 1, false, &mut |_, _| {
        count += 1;
        Ok(())
    })
    .expect("empty range");
    assert_eq!(count, 0);
}

#[test]
fn star_utils_ext_foreach_cell_single_cell_visits_once() {
    let mut m = zams_with_v_flag();
    let mut count = 0usize;
    foreach_cell(&mut m, 2, 2, false, &mut |_, _| {
        count += 1;
        Ok(())
    })
    .expect("single cell");
    assert_eq!(count, 1);
}

#[test]
fn star_utils_ext_foreach_cell_ascending_range_visits_in_order() {
    let mut m = zams_with_v_flag();
    let mut visited = Vec::new();
    foreach_cell(&mut m, 1, 3, false, &mut |_, k| {
        visited.push(k);
        Ok(())
    })
    .expect("ascending range");
    assert_eq!(visited, vec![1, 2, 3]);
}

#[test]
fn star_utils_ext_foreach_cell_oob_single_zone_returns_error() {
    let mut m = zams_with_v_flag();
    let oob = m.nz;
    assert!(foreach_cell(&mut m, oob, oob, false, &mut |_, _| Ok(())).is_err());
}

#[test]
fn star_utils_ext_foreach_cell_oob_range_returns_error() {
    let mut m = zams_with_v_flag();
    let oob = m.nz;
    assert!(foreach_cell(&mut m, 0, oob, false, &mut |_, _| Ok(())).is_err());
}

#[test]
fn star_utils_ext_smooth_abundances_zero_count_flags_setvars() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    m.aux.need_to_setvars = false;
    smooth_abundances(&mut m, 0, 0, nz - 1).expect("smooth 0");
    assert!(m.aux.need_to_setvars);
}

#[test]
fn star_utils_ext_smooth_abundances_interior_range_averages_neighbors() {
    let mut m = zams_hydrated();
    let sp = m.species;
    m.xa[sp] = 0.3;
    m.xa[2 * sp] = 0.9;
    m.xa[3 * sp] = 0.3;
    smooth_abundances(&mut m, 1, 2, 2).expect("smooth interior");
    assert!((m.xa[2 * sp] - 0.5).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_smooth_abundances_left_boundary_updates_surface_cell() {
    let mut m = zams_hydrated();
    let sp = m.species;
    m.xa[0] = 0.9;
    m.xa[sp] = 0.3;
    smooth_abundances(&mut m, 1, 0, 0).expect("smooth left bdy");
    assert!((m.xa[0] - 0.7).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_smooth_abundances_interior_reaching_center_returns_error() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    assert!(smooth_abundances(&mut m, 1, 1, nz - 1).is_err());
}

#[test]
fn star_utils_ext_get_t_from_xh_default_slice_matches_model_t() {
    let m = zams_hydrated();
    let got = get_t_from_xh(&m, 1, None).expect("get_t_from_xh");
    assert!((got - m.t[1]).abs() <= 1.0e-12 * m.t[1]);
}

#[test]
fn star_utils_ext_get_t_from_xh_custom_slice_matches_exp_lnt() {
    let m = zams_hydrated();
    let mut xh = m.xh.clone();
    let custom_lnt = 15.2_f64;
    xh[m.layout.nvar_hydro + m.layout.i_lnt] = custom_lnt;
    let got = get_t_from_xh(&m, 1, Some(&xh)).expect("get_t_from_xh custom");
    assert!((got - exp(custom_lnt)).abs() <= 1.0e-12 * exp(custom_lnt));
}

#[test]
fn star_utils_ext_get_t_from_xh_oob_zone_returns_error() {
    let m = zams_hydrated();
    assert!(get_t_from_xh(&m, 9999, None).is_err());
}

#[test]
fn star_utils_ext_interp_xa_to_pt_surface_cell_matches_surface_xa() {
    let m = zams_hydrated();
    let got = interp_xa_to_pt(&m.xa, m.species, 1, 0, m.nz, &m.dq, "s")
        .expect("interp surface");
    assert!((got - m.xa[0]).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_interp_xa_to_pt_zero_species_returns_zero() {
    let m = zams_hydrated();
    let got = interp_xa_to_pt(&m.xa, m.species, 0, 1, m.nz, &m.dq, "zero")
        .expect("interp zero");
    assert_eq!(got, 0.0);
}

#[test]
fn star_utils_ext_interp_xa_to_pt_first_interior_face_uses_linear_dq() {
    let mut m = zams_hydrated();
    let sp = m.species;
    m.xa[0] = 0.8;
    m.xa[sp] = 0.4;
    let expected =
        (m.xa[sp] * m.dq[0] + m.xa[0] * m.dq[1]) / (m.dq[0] + m.dq[1]);
    let got = interp_xa_to_pt(&m.xa, sp, 1, 1, m.nz, &m.dq, "linear")
        .expect("interp linear");
    assert!((got - expected).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_interp_xa_to_pt_deep_interior_face_is_bounded() {
    let m = zams_hydrated();
    let k_mid = m.nz / 2;
    let got = interp_xa_to_pt(&m.xa, m.species, 1, k_mid, m.nz, &m.dq, "cubic")
        .expect("interp cubic");
    assert!((0.0..=1.0).contains(&got));
}

#[test]
fn star_utils_ext_interp_xa_to_pt_invalid_species_returns_error() {
    let m = zams_hydrated();
    assert!(interp_xa_to_pt(
        &m.xa,
        m.species,
        m.species + 1,
        1,
        m.nz,
        &m.dq,
        "oob"
    )
    .is_err());
}

#[test]
fn star_utils_ext_find_cell_for_mass_interior_mass_locates_matching_zone() {
    let m = zams_hydrated();
    let k_mid = m.nz / 2;
    let target_m = f64::midpoint(m.m[k_mid], m.m[k_mid + 1]);
    assert_eq!(find_cell_for_mass(&m, target_m).expect("find_cell"), k_mid);
}

#[test]
fn star_utils_ext_find_cell_for_mass_zero_mass_returns_center_cell() {
    let m = zams_hydrated();
    assert_eq!(find_cell_for_mass(&m, 0.0).expect("find_cell"), m.nz - 1);
}

#[test]
fn star_utils_ext_find_cell_for_mass_empty_model_returns_error() {
    let mut m = zams_hydrated();
    m.nz = 0;
    assert!(find_cell_for_mass(&m, 1.0).is_err());
}

#[test]
fn star_utils_ext_get_tau_at_r_above_surface_returns_surface_tau() {
    let m = zams_hydrated();
    let expected = m.controls.tau_factor * m.tau_base;
    let got = get_tau_at_r(&m, m.r[0] * 1.1).expect("tau surf");
    assert!((got - expected).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_get_tau_at_r_interior_radius_returns_positive() {
    let m = zams_hydrated();
    let tau = get_tau_at_r(&m, m.r[m.nz / 2]).expect("tau mid");
    assert!(tau > m.controls.tau_factor * m.tau_base);
}

#[test]
fn star_utils_ext_get_tau_at_r_zero_radius_returns_surface_tau() {
    let m = zams_hydrated();
    let expected = m.controls.tau_factor * m.tau_base;
    let got = get_tau_at_r(&m, 0.0).expect("tau zero");
    assert!((got - expected).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_get_tau_at_r_empty_model_returns_error() {
    let mut m = zams_hydrated();
    m.nz = 0;
    assert!(get_tau_at_r(&m, 1.0).is_err());
}

#[test]
fn star_utils_ext_reset_epsnuc_vectors_nonzero_rates_zeroes_all_fields() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let sp = m.species;
    m.eps_nuc[..nz].fill(12.0);
    m.d_epsnuc_dlnd[..nz].fill(1.5);
    m.d_epsnuc_dlnt[..nz].fill(2.5);
    m.d_epsnuc_dx[..nz * sp].fill(3.5);
    m.aux.eps_nuc_categories[..nz].fill([4.5; NUM_CATEGORIES]);
    m.dxdt_nuc[..nz * sp].fill(5.5);
    m.d_dxdt_nuc_dlnd[..nz * sp].fill(6.5);
    m.d_dxdt_nuc_dlnt[..nz * sp].fill(7.5);
    m.d_dxdt_nuc_dx[..nz * sp * sp].fill(8.5);
    m.eps_nuc_neu_total[..nz].fill(9.5);
    reset_epsnuc_vectors(&mut m).expect("reset epsnuc");
    let all_cleared = m.eps_nuc[..nz].iter().all(|&v| v == 0.0)
        && m.d_epsnuc_dlnd[..nz].iter().all(|&v| v == 0.0)
        && m.d_epsnuc_dlnt[..nz].iter().all(|&v| v == 0.0)
        && m.d_epsnuc_dx[..nz * sp].iter().all(|&v| v == 0.0)
        && m.aux.eps_nuc_categories[..nz]
            .iter()
            .all(|row| row.iter().all(|&v| v == 0.0))
        && m.dxdt_nuc[..nz * sp].iter().all(|&v| v == 0.0)
        && m.d_dxdt_nuc_dlnd[..nz * sp].iter().all(|&v| v == 0.0)
        && m.d_dxdt_nuc_dlnt[..nz * sp].iter().all(|&v| v == 0.0)
        && m.d_dxdt_nuc_dx[..nz * sp * sp].iter().all(|&v| v == 0.0)
        && m.eps_nuc_neu_total[..nz].iter().all(|&v| v == 0.0);
    assert!(all_cleared);
}

#[test]
fn star_utils_ext_reset_epsnuc_vectors_short_array_returns_error() {
    let mut m = zams_hydrated();
    m.eps_nuc.truncate(m.nz - 1);
    assert!(reset_epsnuc_vectors(&mut m).is_err());
}

#[test]
fn star_utils_ext_save_eqn_dxa_partials_interior_zone_populates_blocks() {
    let m = zams_hydrated();
    let nz = m.nz;
    let nvar = m.layout.nvar_hydro + m.species;
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0_f64; nz * nvar]);
    let dm1 = vec![2.0_f64; m.species];
    let d00 = vec![3.0_f64; m.species];
    let dp1 = vec![4.0_f64; m.species];
    save_eqn_dxa_partials(
        &m, &mut sys, 1, 0, m.species, &dm1, &d00, &dp1, "ok",
    )
    .expect("save_dxa");
    let idx = nvar * nvar + m.layout.nvar_hydro;
    assert!(
        (sys.lblk[idx] - 2.0).abs() < 1.0e-14
            && (sys.dblk[idx] - 3.0).abs() < 1.0e-14
            && (sys.ublk[idx] - 4.0).abs() < 1.0e-14
    );
}

#[test]
fn star_utils_ext_save_eqn_dxa_partials_innermost_nonzero_dxap1_returns_error()
{
    let m = zams_hydrated();
    let nz = m.nz;
    let nvar = m.layout.nvar_hydro + m.species;
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0_f64; nz * nvar]);
    let ones = vec![1.0_f64; m.species];
    assert!(save_eqn_dxa_partials(
        &m,
        &mut sys,
        nz - 1,
        0,
        m.species,
        &ones,
        &ones,
        &ones,
        "bad"
    )
    .is_err());
}

#[test]
fn star_utils_ext_save_eqn_dxa_partials_hydro_only_system_skips_species() {
    let m = zams_hydrated();
    let nz = m.nz;
    let nvar = m.layout.nvar_hydro;
    let mut sys = HenyeySystem::new(nz, nvar, vec![1.0_f64; nz * nvar]);
    let ones = vec![1.0_f64; m.species];
    save_eqn_dxa_partials(
        &m, &mut sys, 1, 0, m.species, &ones, &ones, &ones, "skip",
    )
    .expect("skip oob j_var");
    assert!(sys.dblk.iter().all(|&v| v == 0.0));
}

#[test]
fn star_utils_ext_tau_eff_surface_zone_matches_tau() {
    let m = zams_hydrated();
    assert!((tau_eff(&m, 0).expect("tau0") - m.tau[0]).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_tau_eff_interior_zone_matches_analytic_formula() {
    let m = zams_hydrated();
    let k = m.nz / 2;
    let peos = (m.dq[k - 1] * m.peos[k] + m.dq[k] * m.peos[k - 1])
        / (m.dq[k - 1] + m.dq[k]);
    let g = m.cgrav[k] * m.m_grav[k] / pow2(m.r[k]);
    let expected = m.opacity[k]
        * (peos / g
            - m.controls.pextra_factor * (m.lum[k] / m.m_grav[k])
                / (6.0 * PI * CLIGHT * m.cgrav[k]));
    let got = tau_eff(&m, k).expect("tau_eff mid");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_tau_eff_zero_cgrav_returns_zero() {
    let mut m = zams_hydrated();
    let k = m.nz / 2;
    m.cgrav[k] = 0.0;
    assert_eq!(tau_eff(&m, k).expect("tau_eff zero cgrav"), 0.0);
}

#[test]
fn star_utils_ext_do_boxcar_mixing_valid_range_conserves_species_mass() {
    let mut m = zams_hydrated();
    let sp = m.species;
    let h1_before: f64 = (0..m.nz).map(|k| m.dm[k] * m.xa[k * sp]).sum::<f64>();
    do_boxcar_mixing(&mut m, 0.1, 0.9, 0.2, 1).expect("boxcar");
    let h1_after: f64 = (0..m.nz).map(|k| m.dm[k] * m.xa[k * sp]).sum::<f64>();
    assert!((h1_before - h1_after).abs() <= 1.0e-12 * h1_before);
}

#[test]
fn star_utils_ext_do_boxcar_mixing_zero_iterations_flags_setvars() {
    let mut m = zams_hydrated();
    m.aux.need_to_setvars = false;
    do_boxcar_mixing(&mut m, 0.1, 0.9, 0.2, 0).expect("boxcar 0");
    assert!(m.aux.need_to_setvars);
}

#[test]
fn star_utils_ext_get_lrad_mlt_mode_equals_lum_minus_lconv() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let k_mid = nz / 2;
    m.aux.mixing.l_conv.resize(nz, 0.0);
    m.aux.mixing.l_conv[k_mid] = 1.5e33;
    let expected = m.lum[k_mid] - 1.5e33;
    let got = get_lrad(&m, k_mid).expect("lrad");
    assert!((got - expected).abs() <= 1.0e-12 * m.lum[k_mid].abs().max(1.0));
}

#[test]
fn star_utils_ext_get_lconv_surface_face_returns_zero() {
    let m = zams_hydrated();
    assert_eq!(get_lconv(&m, 0).expect("lconv surf"), 0.0);
}

#[test]
fn star_utils_ext_get_lconv_mlt_mode_returns_nonzero_mixing_flux() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let k_mid = nz / 2;
    m.aux.mixing.l_conv.resize(nz, 0.0);
    m.aux.mixing.l_conv[k_mid] = 1.25e33;
    let got = get_lconv(&m, k_mid).expect("lconv mlt");
    assert!((got - 1.25e33).abs() < 1.0e18);
}

#[test]
fn star_utils_ext_get_lconv_rsp_mode_returns_nonzero_rsp_flux() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let k_mid = nz / 2;
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
    }).unwrap();
    m.aux.rsp.resize(nz);
    m.aux.rsp.lc_rsp[k_mid] = 2.5e33;
    let got = get_lconv(&m, k_mid).expect("lconv rsp");
    assert!((got - 2.5e33).abs() < 1.0e18);
}

#[test]
fn star_utils_ext_get_lrad_plus_lconv_equals_total_luminosity() {
    let m = zams_with_v_flag();
    let k_mid = m.nz / 2;
    let sum = get_lrad(&m, k_mid).expect("lrad")
        + get_lconv(&m, k_mid).expect("lconv");
    assert!(
        (sum - m.lum[k_mid]).abs() <= 1.0e-12 * m.lum[k_mid].abs().max(1.0)
    );
}

#[test]
fn star_utils_ext_get_ladv_v_flag_matches_analytic_flux() {
    let m = zams_with_v_flag();
    let k_mid = m.nz / 2;
    let expected = PI4
        * m.rmid[k_mid]
        * m.rmid[k_mid]
        * m.v[k_mid]
        * CRAD
        * m.t[k_mid]
        * pow3(m.t[k_mid]);
    let got = get_ladv(&m, k_mid).expect("ladv v");
    assert!((got - expected).abs() < 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_get_ladv_u_flag_matches_analytic_flux() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let k_mid = nz / 2;
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.v_flag = false;
        __cfg.u_flag = true;
    }).unwrap();
    m.u.resize(nz, 0.0);
    m.u[k_mid] = 2.0e4;
    let expected = PI4
        * m.rmid[k_mid]
        * m.rmid[k_mid]
        * m.u[k_mid]
        * CRAD
        * m.t[k_mid]
        * pow3(m.t[k_mid]);
    let got = get_ladv(&m, k_mid).expect("ladv u");
    assert!((got - expected).abs() < 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_get_ladv_no_velocity_flag_returns_zero() {
    let m = zams_hydrated();
    assert_eq!(get_ladv(&m, m.nz / 2).expect("ladv zero"), 0.0);
}

#[test]
fn star_utils_ext_eval_deltam_total_from_profile_partial_cell_interpolates() {
    let m = zams_with_v_flag();
    let prof_vals = vec![1.0_f64; m.nz];
    let dm_part = m.dm[0] + 0.5 * m.dm[1];
    let got = eval_deltam_total_from_profile(dm_part, &m.dm, &prof_vals)
        .expect("deltam");
    assert!((got - 1.5).abs() < 1.0e-12);
}

#[test]
fn star_utils_ext_eval_deltam_total_from_profile_zero_mass_returns_zero() {
    let m = zams_hydrated();
    let prof_vals = vec![1.0_f64; m.nz];
    let got =
        eval_deltam_total_from_profile(0.0, &m.dm, &prof_vals).expect("dm 0");
    assert_eq!(got, 0.0);
}

#[test]
fn star_utils_ext_eval_deltam_total_from_profile_short_profile_returns_error() {
    let m = zams_hydrated();
    let short = vec![1.0_f64; m.nz - 1];
    assert!(eval_deltam_total_from_profile(m.dm[0], &m.dm, &short).is_err());
}

#[test]
fn star_utils_ext_eval_integrated_total_energy_profile_inward_matches_total() {
    let m = zams_with_v_flag();
    let nz = m.nz;
    let mut ein = vec![0.0_f64; nz];
    eval_integrated_total_energy_profile(&m, &mut ein, 1).expect("e in");
    let total_e = eval_cell_section_total_energy(&m, 0, nz - 1).expect("e tot");
    assert!((ein[nz - 1] - total_e).abs() <= 1.0e-10 * total_e.abs().max(1.0));
}

#[test]
fn star_utils_ext_eval_integrated_total_energy_profile_outward_matches_total() {
    let m = zams_with_v_flag();
    let nz = m.nz;
    let mut eout = vec![0.0_f64; nz];
    eval_integrated_total_energy_profile(&m, &mut eout, -1).expect("e out");
    let total_e = eval_cell_section_total_energy(&m, 0, nz - 1).expect("e tot");
    assert!((eout[0] - total_e).abs() <= 1.0e-10 * total_e.abs().max(1.0));
}

#[test]
fn star_utils_ext_eval_integrated_total_energy_profile_zero_dir_returns_error()
{
    let m = zams_with_v_flag();
    let mut ein = vec![0.0_f64; m.nz];
    assert!(eval_integrated_total_energy_profile(&m, &mut ein, 0).is_err());
}

#[test]
fn star_utils_ext_eval_cell_section_total_energy_subrange_splits_full_star() {
    let m = zams_with_v_flag();
    let k_mid = m.nz / 2;
    let full = eval_cell_section_total_energy(&m, 0, m.nz - 1).expect("full");
    let outer = eval_cell_section_total_energy(&m, 0, k_mid).expect("outer");
    let inner =
        eval_cell_section_total_energy(&m, k_mid + 1, m.nz - 1).expect("inner");
    assert!((outer + inner - full).abs() <= 1.0e-10 * full.abs().max(1.0));
}

#[test]
fn star_utils_ext_eval_cell_section_total_energy_inverted_range_returns_error()
{
    let m = zams_hydrated();
    assert!(eval_cell_section_total_energy(&m, 3, 1).is_err());
}

#[test]
fn star_utils_ext_eval_total_energy_integrals_and_profile_sums_components() {
    let m = zams_with_v_flag();
    let (profile, e_int, e_grav, e_kin, _e_rot, e_turb, e_tot) =
        eval_total_energy_integrals_and_profile(&m);
    let comp_sum = e_int + e_grav + e_kin + e_turb;
    assert!(
        profile.len() == m.nz
            && (comp_sum - e_tot).abs() <= 1.0e-12 * e_tot.abs().max(1.0)
    );
}

#[test]
fn star_utils_ext_get_total_energy_integral_interior_matches_inward_profile() {
    let m = zams_with_v_flag();
    let k_mid = m.nz / 2;
    let mut ein = vec![0.0_f64; m.nz];
    eval_integrated_total_energy_profile(&m, &mut ein, 1).expect("e in");
    let got = get_total_energy_integral(&m, k_mid).expect("e_inward");
    assert!((got - ein[k_mid]).abs() <= 1.0e-10 * ein[k_mid].abs().max(1.0));
}

#[test]
fn star_utils_ext_get_total_energy_integral_oob_zone_returns_error() {
    let m = zams_hydrated();
    assert!(get_total_energy_integral(&m, m.nz).is_err());
}

#[test]
fn star_utils_ext_get_total_energy_integral_outward_surface_matches_total() {
    let m = zams_with_v_flag();
    let total_e =
        eval_cell_section_total_energy(&m, 0, m.nz - 1).expect("e tot");
    let got = get_total_energy_integral_outward(&m, 0).expect("e out 0");
    assert!((got - total_e).abs() < 1.0e-10);
}

#[test]
fn star_utils_ext_get_total_energy_integral_outward_interior_complements_in() {
    let m = zams_with_v_flag();
    let k_mid = m.nz / 2;
    let total_e =
        eval_cell_section_total_energy(&m, 0, m.nz - 1).expect("e tot");
    let inward = get_total_energy_integral(&m, k_mid - 1).expect("e in");
    let outward = get_total_energy_integral_outward(&m, k_mid).expect("e out");
    assert!((inward + outward - total_e).abs() <= 1.0e-10 * total_e.abs());
}

#[test]
fn star_utils_ext_get_total_energy_integral_outward_oob_zone_returns_error() {
    let m = zams_hydrated();
    assert!(get_total_energy_integral_outward(&m, m.nz).is_err());
}

#[test]
fn star_utils_ext_get_log_concentration_interior_zone_matches_analytic_ratio() {
    let m = zams_hydrated();
    let k_mid = m.nz / 2;
    let cat = NuclideCatalog::builtin_ref();
    let mut ne_factor = 0.0_f64;
    for (i, &cid) in m.chem_id[..m.species].iter().enumerate() {
        let nuc = cat.get_by_id(cid).expect("nuc");
        let z_f = f64::from(u32::try_from(nuc.z).expect("z fits u32"));
        let a_f = f64::from(u32::try_from(nuc.z_plus_n).expect("A fits u32"));
        ne_factor += z_f * m.xa[k_mid * m.species + i] / a_f;
    }
    let nuc0 = cat.get_by_id(m.chem_id[0]).expect("nuc0");
    let a0_f = f64::from(u32::try_from(nuc0.z_plus_n).expect("A0 fits u32"));
    let expected = safe_log10((m.xa[k_mid * m.species] / a0_f) / ne_factor);
    let got = get_log_concentration(&m, 0, k_mid).expect("log_conc");
    assert!((got - expected).abs() < 1.0e-12);
}

#[test]
fn star_utils_ext_get_log_concentration_zero_chemid_returns_floor() {
    let mut m = zams_hydrated();
    m.chem_id[0] = 0;
    let got = get_log_concentration(&m, 0, 0).expect("zero chemid");
    assert!((got + 1.0e99).abs() < 1.0e85);
}

#[test]
fn star_utils_ext_get_log_concentration_oob_species_returns_error() {
    let m = zams_hydrated();
    assert!(get_log_concentration(&m, m.species, 0).is_err());
}

#[test]
fn star_utils_ext_get_phi_joss_interior_zone_matches_analytic_formula() {
    let m = zams_hydrated();
    let k_mid = m.nz / 2;
    let expected = 1.0
        / (1.0
            + (m.pgas[k_mid] / (4.0 * m.prad[k_mid]))
                * m.eos_d_dlnt[k_mid][spyres_eos::I_LN_PGAS]);
    let got = get_phi_joss(&m, k_mid).expect("phi_joss");
    assert!((got - expected).abs() < 1.0e-12);
}

#[test]
fn star_utils_ext_get_phi_joss_oob_zone_returns_error() {
    let m = zams_hydrated();
    assert!(get_phi_joss(&m, m.nz).is_err());
}

#[test]
fn star_utils_ext_model_var_and_equ_names_rti_flag_includes_alpha_rti() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.rti_flag = true;
    }).unwrap();
    let (vars, _) = model_var_and_equ_names(&m);
    assert!(vars.contains(&String::from("alpha_RTI")));
}

#[test]
fn star_utils_ext_model_var_and_equ_names_j_rot_flag_includes_dj_rot_dt() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.j_rot_flag = true;
    }).unwrap();
    let (_, equs) = model_var_and_equ_names(&m);
    assert!(equs.contains(&String::from("dj_rot_dt")));
}

#[test]
fn star_utils_ext_model_var_and_equ_names_rsp_flag_omits_luminosity_var() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
    }).unwrap();
    let (vars, _) = model_var_and_equ_names(&m);
    assert!(!vars.contains(&String::from("L")));
}

#[test]
fn star_utils_ext_lookup_nameofvar_known_name_returns_one_based_index() {
    let m = zams_hydrated();
    assert_eq!(lookup_nameofvar(&m, "lnd"), 1);
}

#[test]
fn star_utils_ext_lookup_nameofvar_unknown_name_returns_zero() {
    let m = zams_hydrated();
    assert_eq!(lookup_nameofvar(&m, "no_such_var_xyz"), 0);
}

#[test]
fn star_utils_ext_lookup_nameofequ_known_name_returns_positive_index() {
    let m = zams_hydrated();
    assert!(lookup_nameofequ(&m, "dlnd_dt") > 0);
}

#[test]
fn star_utils_ext_lookup_nameofequ_unknown_name_returns_zero() {
    let m = zams_hydrated();
    assert_eq!(lookup_nameofequ(&m, "no_such_equ_xyz"), 0);
}

#[test]
fn star_utils_ext_qhse_time_scale_v_flag_matches_analytic_ratio() {
    let m = zams_with_v_flag();
    let k = m.nz / 2;
    let g = m.cgrav[k] * m.m_grav[k] / pow2(m.r[k]);
    let expected = (m.v[k] - m.v_start[k]).abs() / g;
    let got = qhse_time_scale(&m, k).expect("qhse v");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_qhse_time_scale_u_flag_matches_analytic_ratio() {
    let mut m = zams_hydrated();
    let nz = m.nz;
    let k = nz / 2;
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.aux.u_face_ad.resize(nz, StarAdOrder1::ZERO);
    m.aux.u_face_ad[k] = StarAdOrder1::constant(2.5e4);
    m.aux.u_face_start.resize(nz, 0.0);
    m.aux.u_face_start[k] = 1.0e4;
    let g = m.cgrav[k] * m.m_grav[k] / pow2(m.r[k]);
    let expected = (2.5e4_f64 - 1.0e4_f64).abs() / g;
    let got = qhse_time_scale(&m, k).expect("qhse u");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_qhse_time_scale_no_velocity_returns_zero() {
    let m = zams_hydrated();
    assert_eq!(qhse_time_scale(&m, m.nz / 2).expect("qhse 0"), 0.0);
}

#[test]
fn star_utils_ext_eps_nuc_time_scale_active_burn_matches_analytic_ratio() {
    let mut m = zams_hydrated();
    let k = m.nz / 2;
    m.eps_nuc[k] = 1.0e3;
    let expected = m.cp[k] * m.t[k] / 1.0e3;
    let got = eps_nuc_time_scale(&m, k).expect("eps_nuc_ts");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_eps_nuc_time_scale_zero_burn_uses_floor() {
    let mut m = zams_hydrated();
    let k = m.nz / 2;
    m.eps_nuc[k] = 0.0;
    let expected = m.cp[k] * m.t[k] / 1.0e-10;
    let got = eps_nuc_time_scale(&m, k).expect("eps_nuc_ts floor");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_cooling_time_scale_interior_zone_matches_analytic_ratio() {
    let m = zams_hydrated();
    let k = m.nz / 2;
    let cond = (4.0 * CRAD * CLIGHT * pow3(m.t[k]))
        / (3.0 * m.opacity[k] * m.rho[k] * m.cp[k]);
    let expected = pow2(m.scale_height[k]) / cond;
    let got = cooling_time_scale(&m, k).expect("cooling_ts");
    assert!((got - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
}

#[test]
fn star_utils_ext_safe_div_nonzero_denominator_returns_exact_quotient() {
    let mut num = StarAdOrder1::constant(6.0);
    num.d1[0] = 3.0;
    let den = StarAdOrder1::constant(2.0);
    let q = safe_div(num, den, None);
    assert!((q.val - 3.0).abs() < 1.0e-14 && (q.d1[0] - 1.5).abs() < 1.0e-14);
}

#[test]
fn star_utils_ext_safe_div_below_default_limit_returns_zero() {
    let q = safe_div(
        StarAdOrder1::constant(2.0),
        StarAdOrder1::constant(1.0e-25),
        None,
    );
    assert_eq!(q.val, 0.0);
}

#[test]
fn star_utils_ext_safe_div_custom_limit_guards_denominator() {
    let q = safe_div(
        StarAdOrder1::constant(2.0),
        StarAdOrder1::constant(0.25),
        Some(0.5),
    );
    assert_eq!(q.val, 0.0);
}

#[test]
fn star_utils_ext_set_zero_alpha_rti_u_flag_and_rti_clears_arrays() {
    let mut m = rti_test_model(4);
    let ia = m.layout.i_alpha_rti.expect("i_alpha_rti");
    let nvar = m.layout.nvar_hydro;
    for k in 0..m.nz {
        m.xh[k * nvar + ia] = 0.7;
    }
    m.aux.alpha_rti.fill(0.5);
    m.aux.alpha_rti_xh.fill(0.5);
    set_zero_alpha_rti(&mut m).expect("set_zero_alpha_rti");
    let cleared = (0..m.nz).all(|k| {
        m.xh[k * nvar + ia] == 0.0
            && m.aux.alpha_rti[k] == 0.0
            && m.aux.alpha_rti_xh[k] == 0.0
    });
    assert!(cleared);
}

#[test]
fn star_utils_ext_set_zero_alpha_rti_missing_layout_slot_returns_error() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    assert!(set_zero_alpha_rti(&mut m).is_err());
}

#[test]
fn star_utils_ext_set_zero_alpha_rti_u_flag_false_succeeds_as_noop() {
    let mut m = zams_hydrated();
    m.override_controls_with("test:cov4a1_star_lib_and_utils", "test setup", |__cfg| {
        __cfg.u_flag = false;
    }).unwrap();
    assert!(set_zero_alpha_rti(&mut m).is_ok());
}
