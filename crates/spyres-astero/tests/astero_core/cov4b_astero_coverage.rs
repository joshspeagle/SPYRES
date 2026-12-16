// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted analytic, invariant, and round-trip unit tests covering public
//! `spyres-astero` APIs across `work`, `eval`, `inlist`, `search`, and `pulse`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_adipls::{AmdlAa, StoreAmdlOutput, IAA_ARG};
use spyres_astero::eval::check_controls::check_search_controls;
use spyres_astero::eval::mode_scan::{
    apply_surface_corr, eval_alt_surface_corr, match_osc_results_with_alt,
    scan_bounds_from_targets,
};
use spyres_astero::eval::ratios_chi2::{
    eval_astero_chi2, eval_frequency_ratios_r02_with_dnu,
    eval_frequency_ratios_with_trimming, eval_r02_model_with_indices,
    eval_r02_obs_with_indices, match_modes_by_degree, AsteroChi2Weights,
};
use spyres_astero::eval::sample::{
    eval_model_astero_sample_with_output_root, AsteroSampleResult,
};
use spyres_astero::eval::scaling::{
    eval_acoustic_profile, eval_delta_nu_radius_scaling,
    eval_delta_pg_bildsten2012, eval_delta_pg_traditional,
    eval_glitch_acoustic_depths, eval_radial_delta_nu_ols, DELTA_NU_SUN,
};
use spyres_astero::eval::surface_corr::{
    eval_surf_coefs, get_kjeldsen_nonradial_freq_corr,
    get_kjeldsen_radial_freq_corr, init_obs_data,
};
use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use spyres_astero::inlist::inventory::{
    copy_cleaned_astero_case, validate_astero_sections_with_pgstar,
};
use spyres_astero::inlist::parser::{
    parse_astero_search_controls, parse_astero_search_controls_from_file,
    parse_astero_search_controls_with_options,
};
use spyres_astero::pulse::adipls_support_unwired::{
    check_arg_data, dump, format_fgong_dump, is_bad, read_and_store,
    read_fgong_file, redist_amdl, show_adipls_results,
};
use spyres_astero::pulse::gyre_support::{
    num_string, save_gyre_mode_info, store_new_oscillation_results, AsteroGyre,
};
use spyres_astero::search::best_report::{
    format_show_best_report, format_show_best_report_with_ratios,
    show_best_el_info, show_best_r010_ratios_info, show_best_r02_ratios_info,
    write_best_sample_file,
};
use spyres_astero::search::driver::{zero_best_info, AsteroCaseHooks};
use spyres_astero::search::extras_support_unwired::{
    astero_data_for_extra_profile_columns, astero_extras_startup,
    astero_how_many_extra_profile_columns, set_current_from_best,
};
use spyres_astero::search::powell_grid::{
    scan_cartesian_grid, try_bobyqa_minimize, try_newuoa_minimize,
};
use spyres_astero::search::run_support_unwired::{
    simplex_inverse, simplex_inverse_scaled, simplex_param,
    simplex_param_scaled,
};
use spyres_astero::search::sample_io::{
    read_samples_from_file, save_sample_results_to_file,
    show_all_sample_results,
};
use spyres_astero::work::{
    run as work_run, run_star_extras, WorkRunStarExtras,
};
use spyres_const::{MixingType, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_math::{log10, pow, pow2};
use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
    StarJobControls,
};
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::report::set_phot_info;
use spyres_star::state::model::StarModel;
use spyres_star::{load_zams_model, set_hydro_vars};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("spyres_cov4b_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, text).expect("write temp fixture");
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn assert_rel(got: f64, expected: f64, rtol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= rtol * scale,
        "{label}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}"
    );
}

fn hydrated_solar_zams() -> StarModel {
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    set_phot_info(&mut model);
    model
}

fn default_param_set() -> AsteroParamSet {
    AsteroParamSet {
        initial_mass: 1.0,
        initial_y: 0.274,
        initial_feh: 0.0,
        alpha: 1.9,
        f_ov: 0.0,
        my_param1: 0.1,
        my_param2: 0.2,
        my_param3: 0.3,
    }
}

fn empty_sample(sample_number: usize, chi2: f64) -> AsteroSampleResult {
    AsteroSampleResult {
        sample_number,
        params: default_param_set(),
        model_number: 100 + sample_number,
        age_yr: 4.5e9,
        teff: 5772.0,
        logg: 4.44,
        log_l: 0.0,
        log_r: 0.0,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        delta_nu_uhz: 135.0,
        nu_max_uhz: 3090.0,
        a_div_r: -1.0,
        correction_r: -1.0,
        chi2,
        chi2_seismo: chi2,
        chi2_spectro: 0.5,
        chi2_radial: 0.4,
        chi2_r010: 0.2,
        chi2_r02: 0.1,
        model_freqs: Default::default(),
        model_freqs_corr: Default::default(),
        model_inertias: Default::default(),
        model_orders: Default::default(),
        surf_coef1: -1.2e-7,
        surf_coef2: 1.02,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: Vec::new(),
        obs_r01_sigmas: Vec::new(),
        model_r01: Vec::new(),
        obs_r10: Vec::new(),
        obs_r10_sigmas: Vec::new(),
        model_r10: Vec::new(),
        obs_r02: Vec::new(),
        obs_r02_sigmas: Vec::new(),
        model_r02: Vec::new(),
        model_freqs_alt_up: Default::default(),
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up: Default::default(),
        model_orders_alt_up: Default::default(),
        model_freqs_alt_down: Default::default(),
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down: Default::default(),
        model_orders_alt_down: Default::default(),
        op_code: None,
        freq_corr_applied: false,
    }
}

fn synthetic_ratio_sample(
    ctrl: &AsteroSearchControls,
    sample_number: usize,
    chi2: f64,
    offset_uhz: f64,
) -> AsteroSampleResult {
    let mut s = empty_sample(sample_number, chi2);
    for l in 0..3 {
        let n = ctrl.nl[l];
        for (i, &f_obs) in ctrl.freq_target[l].iter().enumerate().take(n) {
            let f = f_obs + offset_uhz;
            s.model_freqs[l].push(f);
            s.model_freqs_corr[l].push(f - 0.1 * offset_uhz);
            let idx_f = f64::from(u32::try_from(i).expect("mode index"));
            s.model_inertias[l].push(1.0e-6 * (1.0 + 0.05 * idx_f));
            s.model_orders[l].push(15 + i.cast_signed());
        }
    }
    let r010_obs = eval_frequency_ratios_with_trimming(
        &ctrl.freq_target[0],
        &ctrl.freq_sigma[0],
        &ctrl.freq_target[1],
        &ctrl.freq_sigma[1],
        ctrl.delta_nu,
        true,
        0,
        0,
        0,
    )
    .expect("obs r010");
    let r010_mod = eval_frequency_ratios_with_trimming(
        &s.model_freqs[0],
        &ctrl.freq_sigma[0],
        &s.model_freqs[1],
        &ctrl.freq_sigma[1],
        ctrl.delta_nu,
        false,
        r010_obs.n,
        r010_obs.l0_first,
        r010_obs.l1_first,
    )
    .expect("mod r010");
    s.ratios_n = r010_obs.n;
    s.ratios_l0_first = r010_obs.l0_first;
    s.ratios_l1_first = r010_obs.l1_first;
    s.obs_r01 = r010_obs.ratios_r01;
    s.obs_r01_sigmas = r010_obs.sigmas_r01;
    s.model_r01 = r010_mod.ratios_r01;
    s.obs_r10 = r010_obs.ratios_r10;
    s.obs_r10_sigmas = r010_obs.sigmas_r10;
    s.model_r10 = r010_mod.ratios_r10;

    let r02_obs = eval_r02_obs_with_indices(
        &ctrl.freq_target[0],
        &ctrl.freq_sigma[0],
        &ctrl.freq_target[1],
        &ctrl.freq_sigma[1],
        &ctrl.freq_target[2],
        &ctrl.freq_sigma[2],
        s.ratios_n,
        s.ratios_l0_first,
        s.ratios_l1_first,
    );
    let (r02_mod, _) = eval_r02_model_with_indices(
        &s.model_freqs[0],
        &s.model_freqs[1],
        &s.model_freqs[2],
        s.ratios_l0_first,
        s.ratios_l1_first,
        &r02_obs,
    )
    .expect("mod r02");
    s.obs_r02 = vec![0.05; ctrl.nl[0]];
    s.obs_r02_sigmas = vec![0.0; ctrl.nl[0]];
    s.model_r02 = vec![0.05; ctrl.nl[0]];
    for (k, ((&ro, &so), &rm)) in r02_obs
        .ratios_r02
        .iter()
        .zip(&r02_obs.sigmas_r02)
        .zip(&r02_mod)
        .enumerate()
    {
        if k < ctrl.nl[0] {
            s.obs_r02[k] = ro;
            s.obs_r02_sigmas[k] = so;
            s.model_r02[k] = rm;
        }
    }
    s.constraint_values[0] = 5772.0;
    s
}

fn parsed_search_controls_for_io_tests(
    dir: &TempDirGuard,
) -> AsteroSearchControls {
    let txt = "&astero_search_controls
  search_type = 'simplex'
  chi2_seismo_fraction = 0.75d0
  chi2_seismo_r_010_fraction = 0.2d0
  chi2_seismo_r_02_fraction = 0.2d0
  include_age_in_chi2_spectro = .true.
  age_target = 4.57d9
  age_sigma = 0.10d9
  delta_nu = 135.0d0
  delta_nu_sigma = 1.0d0
  nl(0) = 6
  nl(1) = 5
  nl(2) = 4
  freq_target(0,1:6) = 1500.0, 1635.0, 1770.0, 1905.0, 2040.0, 2175.0
  freq_sigma(0,1:6)  = 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
  freq_target(1,1:5) = 1562.0, 1697.0, 1832.0, 1967.0, 2102.0
  freq_sigma(1,1:5)  = 0.5, 0.5, 0.5, 0.5, 0.5
  freq_target(2,1:4) = 1626.0, 1761.0, 1896.0, 2031.0
  freq_sigma(2,1:4)  = 0.5, 0.5, 0.5, 0.5
  param_name(1) = 'initial_mass'
  param_name(2) = 'initial_Y'
  constraint_name(1) = 'Teff'
  constraint_target(1) = 5772.0
  constraint_sigma(1) = 50.0
  include_constraint_in_chi2_spectro(1) = .true.
  astero_results_dbl_format = '(1pes26.16)'
  astero_results_int_format = '(i26)'
  astero_results_txt_format = '(a26)'
/
";
    dir.write("inlist_astero_search_controls", txt);
    parse_astero_search_controls(&dir.path).expect("parse sample io controls")
}

#[test]
fn work_run_star_extras_trait_methods_and_run_error() {
    let dir = TempDirGuard::new("work_traits");
    let mut model = hydrated_solar_zams();
    let ctrl = AsteroSearchControls::default();
    let mut extras = WorkRunStarExtras::default();

    extras.extras_startup(&mut model, false).expect("startup");
    assert_eq!(
        StarExtras::extras_check_model(&mut extras, &mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(
        StarExtras::extras_finish_step(&mut extras, &mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(extras.extra_history_columns(&model).len(), 0);
    assert_eq!(
        StarExtras::extra_profile_columns(&extras, &model)
            .expect("prof cols")
            .len(),
        0
    );
    assert_eq!(
        extras
            .extra_history_header_items(&model)
            .expect("hist hdr")
            .len(),
        0
    );
    assert_eq!(
        StarExtras::extra_profile_header_items(&extras, &model)
            .expect("prof hdr")
            .len(),
        0
    );
    assert_eq!(
        AsteroCaseHooks::extra_profile_columns(&extras, &model)
            .expect("hook prof cols")
            .len(),
        0
    );
    assert_eq!(
        AsteroCaseHooks::extra_profile_header_items(&extras, &model)
            .expect("hook prof hdr")
            .len(),
        0
    );
    assert!(extras
        .extras_after_evolve_for_sample(&model, 1.0, &ctrl, &dir.path, 1)
        .expect("after evolve sample")
        .is_none());
    StarExtras::extras_after_evolve(&mut extras, &mut model)
        .expect("after evolve");
    assert!(work_run::run(&dir.path.join("missing_case")).is_err());
}

#[test]
fn work_run_star_extras_set_param_covers_all_parameters() {
    let dir = TempDirGuard::new("work_params");
    dir.write("inlist", "&star_job\n/\n&controls\n/\n&eos\n/\n&kap\n/\n");
    let mut bundle = InlistBundle::from_file_in_case_dir(&dir.path, "inlist")
        .expect("bundle");
    let mut ctrl = AsteroSearchControls::default();
    let mut extras = WorkRunStarExtras::default();

    AsteroCaseHooks::set_param(
        &mut extras,
        &mut bundle,
        &ctrl,
        "initial_mass",
        1.15,
    )
    .expect("initial_mass");
    assert_rel(bundle.job.new_mass, 1.15, 1e-15, "new_mass");
    assert!(bundle.job.relax_initial_mass);

    AsteroCaseHooks::set_param(
        &mut extras,
        &mut bundle,
        &ctrl,
        "initial_Y",
        0.28,
    )
    .expect("initial_Y");
    assert_rel(
        bundle.job.initial_he3 + bundle.job.initial_he4,
        0.28,
        1e-15,
        "he sum",
    );

    ctrl.y_depends_on_z = false;
    AsteroCaseHooks::set_param(
        &mut extras,
        &mut bundle,
        &ctrl,
        "initial_FeH",
        0.1,
    )
    .expect("FeH fixed Y");
    let z_fixed = 1.0 - bundle.job.initial_h1 - 0.28;
    assert_rel(
        z_fixed / bundle.job.initial_h1,
        ctrl.z_div_x_solar * pow(10.0, 0.1),
        1e-14,
        "Z/X fixed Y",
    );

    ctrl.y_depends_on_z = true;
    AsteroCaseHooks::set_param(
        &mut extras,
        &mut bundle,
        &ctrl,
        "initial_FeH",
        -0.1,
    )
    .expect("FeH y_depends_on_z");
    let x_dep = bundle.job.initial_h1;
    let y_dep = bundle.job.initial_he3 + bundle.job.initial_he4;
    let z_dep = 1.0 - x_dep - y_dep;
    assert_rel(
        z_dep / x_dep,
        ctrl.z_div_x_solar * pow(10.0, -0.1),
        1e-14,
        "Z/X y_depends_on_z",
    );
    assert_rel(
        y_dep,
        ctrl.y0 + ctrl.dydz * z_dep,
        1e-14,
        "Y = y0 + dydz * Z",
    );

    AsteroCaseHooks::set_param(&mut extras, &mut bundle, &ctrl, "alpha", 2.05)
        .expect("alpha");
    assert_rel(bundle.controls.mixing_length_alpha, 2.05, 1e-15, "alpha");

    ctrl.f0_ov_div_f_ov = 0.5;
    AsteroCaseHooks::set_param(&mut extras, &mut bundle, &ctrl, "f_ov", 0.016)
        .expect("f_ov > 0");
    assert_eq!(
        bundle.controls.mix_wind.overshoot_sets[0].scheme,
        "exponential"
    );
    assert_rel(
        bundle.controls.mix_wind.overshoot_sets[0].f0,
        0.008,
        1e-15,
        "f0",
    );

    AsteroCaseHooks::set_param(&mut extras, &mut bundle, &ctrl, "f_ov", 0.0)
        .expect("f_ov == 0");
    assert_eq!(bundle.controls.mix_wind.overshoot_sets[0].scheme.len(), 0);

    assert!(AsteroCaseHooks::set_param(
        &mut extras,
        &mut bundle,
        &ctrl,
        "no_such_param",
        1.0
    )
    .is_err());
}

#[test]
fn work_run_star_extras_set_constraint_value_covers_all_targets() {
    let model = hydrated_solar_zams();
    let ctrl = AsteroSearchControls::default();
    let mut extras = WorkRunStarExtras::default();

    let mh = AsteroCaseHooks::set_constraint_value(
        &mut extras,
        &model,
        &ctrl,
        "M_H",
    )
    .expect("M_H");
    let zx = AsteroCaseHooks::set_constraint_value(
        &mut extras,
        &model,
        &ctrl,
        "surface_Z_div_X",
    )
    .expect("Z/X");
    let he = AsteroCaseHooks::set_constraint_value(
        &mut extras,
        &model,
        &ctrl,
        "surface_He",
    )
    .expect("surface_He");
    assert_rel(
        mh,
        log10(zx / ctrl.z_div_x_solar),
        1e-14,
        "M_H == log10(Z/X)",
    );
    assert!(he > 0.0 && he < 1.0);
    let teff = AsteroCaseHooks::set_constraint_value(
        &mut extras,
        &model,
        &ctrl,
        "log_Teff",
    )
    .expect("fallback log_Teff");
    assert!(teff > 3.0);

    let mut rcz_model = model;
    rcz_model.mixing_type.fill(MixingType::NoMixing);
    assert!(
        run_star_extras::set_constraint_value(&rcz_model, &ctrl, "Rcz")
            .is_err()
    );
    if let Some(idx) = (0..(rcz_model.nz - 1)).find(|&i| {
        rcz_model.r[i + 1] > 0.25 * RSUN && rcz_model.r[i] < 0.9 * RSUN
    }) {
        rcz_model.mixing_type[idx] = MixingType::ConvectiveMixing;
        let rcz =
            run_star_extras::set_constraint_value(&rcz_model, &ctrl, "Rcz")
                .expect("Rcz hit");
        assert_rel(rcz, rcz_model.r[idx] / RSUN, 1e-15, "Rcz");
    }
}

#[test]
fn eval_scaling_relations_and_acoustic_integrals_match_analytic_formulas() {
    assert_eq!(eval_acoustic_profile(&[], &[], 0.0, RSUN).2, 0.0);

    // Uniform grid r = [4.0, 2.0, 0.0] with constant sound speed cs = 2.0 -> tau_0 = 2.0 s
    let r = [4.0_f64, 2.0, 1.0];
    let cs = [2.0_f64, 2.0, 2.0];
    let (tau_r, tau_d, tau_phot) = eval_acoustic_profile(&r, &cs, 0.0, 2.5);
    assert_rel(tau_r[0], 2.0, 1e-15, "tau_r[0]");
    assert_rel(tau_d[0], 0.0, 1e-15, "tau_d[0]");
    assert_rel(tau_d[2], 1.5, 1e-15, "tau_d[2]");
    assert_rel(tau_phot, 1.25, 1e-15, "tau_phot inside grid");

    let (_, _, tau_below) = eval_acoustic_profile(&r, &cs, 0.0, 0.5);
    assert_rel(tau_below, 0.25, 1e-15, "tau_phot below r[last]");

    let dnu_r = eval_delta_nu_radius_scaling(MSUN, 2.0 * RSUN);
    assert_rel(dnu_r, DELTA_NU_SUN * pow(2.0, -1.5), 1e-15, "dnu radius");

    // Period spacing edge & asymptotic checks
    assert_eq!(eval_delta_pg_traditional(&[1.0], &[1.0], &[1.0]), 0.0);
    assert_eq!(
        eval_delta_pg_traditional(&[2.0, 1.0], &[2.0, 1.0], &[-1.0, -2.0]),
        0.0
    );
    assert_eq!(
        eval_delta_pg_bildsten2012(&[1.0], &[1.0], &[1.0], &[1.0], 100.0),
        0.0
    );
    assert_eq!(
        eval_delta_pg_bildsten2012(
            &[1.0e10, 0.5e10],
            &[1.0e10, 0.5e10],
            &[-1.0, -1.0],
            &[1.0e6, 1.0e6],
            100.0,
        ),
        0.0
    );
    // Construct WKB tunneling cutoff (i_integral > 0.5 break branch)
    let r_w = [1.0e10, 0.8e10, 0.5e10, 0.2e10];
    let r_mid_w = [1.0e10, 0.8e10, 0.5e10, 0.2e10];
    let n2_w = [0.0, 1.0e-5, 1.0e-12, 1.0e-12];
    let cs_w = [1.0e6; 4];
    let dp_b = eval_delta_pg_bildsten2012(&r_w, &r_mid_w, &n2_w, &cs_w, 1.0);
    assert!(dp_b > 0.0);

    // Analytic BCZ + He II ionization glitch depths
    assert_eq!(
        eval_glitch_acoustic_depths(
            &[1.0],
            &[1.0],
            &[1.0],
            &[0.5],
            &[1.6],
            &[1.0e4],
            0.0
        ),
        (0.0, 0.0, 0.0)
    );
    let r_g = [RSUN, 0.9 * RSUN, 0.7 * RSUN, 0.5 * RSUN];
    let cs_g = [1.0e7; 4];
    let rad_grad = [2.0, 2.0, 0.5, 0.5];
    let ad_grad = [1.0; 4];
    let gamma1 = [1.66, 1.41, 1.66, 1.66];
    let t_g = [1.0e4, 4.5e4, 2.0e5, 1.0e6];
    let (r_bcz, tau_bcz, tau_heii) = eval_glitch_acoustic_depths(
        &r_g, &cs_g, &rad_grad, &ad_grad, &gamma1, &t_g, 0.0,
    );
    assert_rel(r_bcz, 0.9, 1e-15, "r_bcz");
    assert_rel(tau_bcz, 0.1 * RSUN / 1.0e7, 1e-15, "tau_bcz");
    assert_rel(tau_heii, 0.1 * RSUN / 1.0e7, 1e-15, "tau_heii");

    // OLS delta_nu exact recovery + degenerate guards
    assert_eq!(eval_radial_delta_nu_ols(&[1.0], &[100.0]), 0.0);
    assert_eq!(eval_radial_delta_nu_ols(&[5.0, 5.0], &[100.0, 200.0]), 0.0);
    let orders = [10.0, 11.0, 12.0, 13.0, 14.0];
    let freqs: Vec<f64> = orders.iter().map(|&n| 300.0 + 134.5 * n).collect();
    assert_rel(
        eval_radial_delta_nu_ols(&orders, &freqs),
        134.5,
        1e-14,
        "ols dnu",
    );
}

#[test]
fn eval_ratios_chi2_mode_matching_and_weighting_cover_edge_branches() {
    // Unsorted candidate frequencies matched monotonically
    let obs = [1000.0, 1135.0, 1270.0];
    let cand_f = [1271.2, 998.9, 1134.8, 1405.0];
    let cand_i = [0.4, 0.1, 0.2, 0.5];
    let cand_n = [12, 9, 10, 13];
    let (mf, mi, mn) = match_modes_by_degree(&obs, &cand_f, &cand_i, &cand_n);
    assert_eq!(mn, vec![9, 10, 12]);
    assert_rel(mf[0], 998.9, 1e-15, "mf[0]");
    assert_rel(mi[2], 0.4, 1e-15, "mi[2]");
    let (ef, _, _) =
        match_modes_by_degree(&[1000.0, 1100.0], &[999.0], &[0.1], &[9]);
    assert_eq!(ef.len(), 1);

    // Ratio trimming + r02 helper + unpaired sigma fallback
    let l0_f = [1500.0, 1635.0, 1770.0, 1905.0, 2040.0, 2175.0];
    let l0_s = [0.5; 6];
    let l1_f = [1562.0, 1697.0, 1832.0, 1967.0, 2102.0];
    let l1_s = [0.5; 5];
    let l2_f = [1626.0, 1761.0, 1896.0, 2031.0];
    let l2_s = [0.5, -1.0, 0.5, 0.5];
    let r010 = eval_frequency_ratios_with_trimming(
        &l0_f, &l0_s, &l1_f, &l1_s, 135.0, true, 0, 0, 0,
    )
    .expect("obs ratios");
    assert_eq!(r010.n, 3);
    let (r02_vals, r02_sig, r02_freq) = eval_frequency_ratios_r02_with_dnu(
        &l0_f,
        &l0_s,
        &l1_f,
        &l1_s,
        &l2_f,
        &l2_s,
        r010.l0_first,
        r010.l1_first,
        135.0,
    );
    assert_eq!(r02_vals.len(), r02_sig.len());
    assert_eq!(r02_vals.len(), r02_freq.len());
    assert_ne!(r02_vals.len(), 0);

    // Chi2 evaluation with unnormalized vs normalized components and odd/paired r010 sigmas
    let w = AsteroChi2Weights {
        chi2_seismo_fraction: 0.8,
        chi2_seismo_freq_fraction: None,
        chi2_seismo_delta_nu_fraction: 0.1,
        chi2_seismo_nu_max_fraction: 0.1,
        chi2_seismo_r_010_fraction: 0.2,
        chi2_seismo_r_02_fraction: 0.1,
        normalize_chi2_seismo_frequencies: false,
        normalize_chi2_seismo_r_010: false,
        normalize_chi2_seismo_r_02: false,
        normalize_chi2_spectro: false,
    };
    let (tot, seis, spec, freq, r010_c, r02_c) = eval_astero_chi2(
        &w,
        &[100.0, 200.0],
        &[1.0, 1.0],
        &[102.0, 203.0],
        &[0.1, 0.2, 0.3],
        &[0.1, -1.0, 0.1],
        &[0.3, 0.2, 0.5],
        &[0.1],
        &[0.1],
        &[0.2],
        135.0,
        1.0,
        136.0,
        3090.0,
        10.0,
        3100.0,
        &[5772.0],
        &[50.0],
        &[5872.0],
    );
    assert_rel(freq, 4.0 + 9.0, 1e-14, "freq chi2");
    assert_rel(r010_c, 4.0 + 4.0, 1e-14, "r010 odd+masked chi2");
    assert_rel(r02_c, 1.0, 1e-14, "r02 chi2");
    assert_rel(spec, 4.0, 1e-14, "spec chi2");
    assert!(tot > 0.0 && seis > 0.0);

    // Zero-sigma / empty ratios produce zero chi2
    let (_, _, spec0, freq0, r010_0, r02_0) = eval_astero_chi2(
        &AsteroChi2Weights::default(),
        &[100.0],
        &[-1.0],
        &[105.0],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        135.0,
        -1.0,
        140.0,
        3090.0,
        -1.0,
        3200.0,
        &[],
        &[],
        &[],
    );
    assert_eq!((spec0, freq0, r010_0, r02_0), (0.0, 0.0, 0.0, 0.0));
}

#[test]
fn eval_surface_corr_and_init_obs_data_cover_schemes_and_error_guards() {
    let mut ctrl = AsteroSearchControls::default();
    let empty_init = init_obs_data(&ctrl).expect("nl0=0 ok");
    assert_eq!(empty_init.avg_nu_obs, 0.0);

    ctrl.nl[0] = 3;
    assert!(init_obs_data(&ctrl).is_err());

    ctrl.freq_target[0] = vec![1500.0, 1635.0, 1770.0];
    ctrl.freq_sigma[0] = vec![0.5, 0.5, 0.5];
    assert!(init_obs_data(&ctrl).is_err()); // delta_nu <= 0 with no l0_n_obs

    ctrl.l0_n_obs = vec![10.0, 11.0, 12.0];
    let wls = init_obs_data(&ctrl).expect("WLS delta_nu inferred");
    assert_rel(wls.delta_nu, 135.0, 1e-12, "WLS delta_nu");
    assert!(wls.delta_nu_sigma > 0.0);
    assert_rel(wls.avg_nu_obs, 1635.0, 1e-12, "avg_nu_obs");

    ctrl.nl = [6, 5, 4, 0];
    ctrl.freq_target[0] = vec![1500.0, 1635.0, 1770.0, 1905.0, 2040.0, 2175.0];
    ctrl.freq_sigma[0] = vec![0.5; 6];
    ctrl.freq_target[1] = vec![1562.0, 1697.0, 1832.0, 1967.0, 2102.0];
    ctrl.freq_sigma[1] = vec![0.5; 5];
    ctrl.freq_target[2] = vec![1626.0, 1761.0, 1896.0, 2031.0];
    ctrl.freq_sigma[2] = vec![0.5; 4];
    ctrl.l0_n_obs.clear();
    ctrl.delta_nu = 135.0;
    ctrl.nu_max = 2500.0;
    ctrl.weights.chi2_seismo_r_010_fraction = 0.2;
    ctrl.weights.chi2_seismo_r_02_fraction = 0.2;
    ctrl.correction_scheme = String::from("cubic");
    let non_kjeldsen = init_obs_data(&ctrl).expect("non-kjeldsen with ratios");
    assert!(non_kjeldsen.ratios_r010.is_some());
    assert!(non_kjeldsen.ratios_r02.is_some());
    assert_eq!(non_kjeldsen.avg_nu_obs, 0.0);

    // Kjeldsen non-radial correction with check_obs mask and eval_surf_coefs variants
    let mut corr_out = vec![0.0_f64; 2];
    get_kjeldsen_nonradial_freq_corr(
        -0.5,
        4.9,
        3090.0,
        1.0,
        true,
        &[-1.0, 1700.0],
        &[1560.0, 1700.0],
        &mut corr_out,
        &[2.0e-6, 2.0e-6],
        &[1500.0, 1770.0],
        &[1.0e-6, 1.0e-6],
    );
    assert_eq!(corr_out[0], 0.0);
    assert!(corr_out[1] < 1700.0);

    let mut rad_out = vec![0.0_f64; 2];
    get_kjeldsen_radial_freq_corr(
        -0.5,
        4.9,
        3090.0,
        1.0,
        true,
        &[-1.0, 1635.0],
        &[1500.0, 1635.0],
        &mut rad_out,
    );
    assert_eq!(rad_out[0], 0.0);
    assert!(rad_out[1] < 1635.0);

    assert_eq!(eval_surf_coefs("cubic", 1.0, 2.0, 0.0, 0.0).1, 0.0);
    assert_rel(
        eval_surf_coefs("combined", 1.0, 5000.0, 0.0, 0.0).1,
        1.0,
        1e-14,
        "combined fallback ratio=5000",
    );
    assert_eq!(
        eval_surf_coefs("other", 1.0, 2.0, 3000.0, 3090.0),
        (0.0, 0.0)
    );
}

#[test]
fn search_powell_grid_and_simplex_helpers_locate_exact_extrema() {
    let (bx, bf, pts, vals) = scan_cartesian_grid(&[], &[], &[], |_| 1.0);
    assert!(bx.is_empty() && pts.is_empty() && vals.is_empty() && bf == 0.0);

    // 2D grid with one varied axis and one fixed (delta <= 0) axis
    let (best_x, best_f, all_pts, all_vals) =
        scan_cartesian_grid(&[-2.0, 3.0], &[2.0, 3.0], &[1.0, 0.0], |x| {
            pow2(x[0] - 1.0) + pow2(x[1] - 3.0)
        });
    assert_eq!(all_pts.len(), 5);
    assert_eq!(all_vals.len(), 5);
    assert_rel(best_x[0], 1.0, 1e-14, "grid x0");
    assert_rel(best_x[1], 3.0, 1e-14, "grid x1");
    assert_rel(best_f, 0.0, 1e-14, "grid f_min");

    // Infeasible lower > upper falls back to single lower point
    let (fx, _, fpts, _) =
        scan_cartesian_grid(&[5.0], &[1.0], &[1.0], |x| x[0]);
    assert_eq!(fpts.len(), 1);
    assert_eq!(fx, vec![5.0]);

    // NEWUOA and BOBYQA boundary error branches and 2D quadratic convergence
    assert!(
        try_newuoa_minimize(&[1.0], &[0.0], &[2.0], 0, 0.5, 1e-4, |x| Ok(
            x[0] * x[0]
        ),)
        .is_err()
    );
    let _ = try_newuoa_minimize(
        &[1.0, 1.0],
        &[0.0, 0.0],
        &[2.0, 2.0],
        20,
        0.4,
        1e-4,
        |x| Ok(pow2(x[0] - 0.5) + pow2(x[1] - 1.5)),
    );
    let (bobyqa_x, bobyqa_f, _) = try_bobyqa_minimize(
        &[0.5, 0.5],
        &[0.0, 0.0],
        &[1.0, 1.0],
        80,
        0.4,
        1.0e-5,
        |x| Ok(pow2(x[0] - 0.25) + pow2(x[1] - 0.75)),
    )
    .expect("bobyqa quadratic");
    assert_rel(bobyqa_f, 0.0, 1e-8, "bobyqa min");
    assert_rel(bobyqa_x[0], 0.25, 1e-4, "bobyqa x0");
    assert!(try_bobyqa_minimize(
        &[0.5, 0.5],
        &[0.0, 0.0],
        &[1.0, 1.0],
        10,
        0.4,
        1.0e-5,
        |_| Err(StarError::InvalidInput(String::from("abort"))),
    )
    .is_err());

    // Simplex unscaled / scaled helpers across negative and positive branches
    assert_eq!(simplex_param(2.5, 1.0, 0.5, 4.0), 2.5);
    assert_eq!(simplex_inverse(2.5, 1.0, 0.5, 4.0), 2.5);
    let phys_neg = simplex_param_scaled(-0.5, 1.0, 0.4, 2.0, true);
    assert_rel(phys_neg, 0.7, 1e-15, "simplex_param_scaled negative");
    assert_rel(
        simplex_inverse_scaled(phys_neg, 1.0, 0.4, 2.0, true),
        -0.5,
        1e-14,
        "simplex_inverse_scaled negative",
    );
}

#[test]
fn search_sample_io_best_report_and_extras_support_round_trip() {
    let dir = TempDirGuard::new("sample_io");
    let mut ctrl = parsed_search_controls_for_io_tests(&dir);
    let s1 = synthetic_ratio_sample(&ctrl, 1, 2.5, 0.2);
    let s2 = synthetic_ratio_sample(&ctrl, 2, 1.1, 0.1);
    let table_path = dir.path.join("out/simplex_samples.data");
    save_sample_results_to_file(
        &table_path,
        &ctrl,
        &[s1.clone(), s2.clone()],
        4,
    )
    .expect("save sample table");

    let read_back =
        read_samples_from_file(&table_path, &ctrl).expect("read sample table");
    assert_eq!(read_back.len(), 2);
    // Samples are sorted ascending by chi2 -> sample 2 first
    assert_eq!(read_back[0].sample_number, 2);
    assert_rel(read_back[0].chi2, 1.1, 1e-12, "sorted best chi2");
    assert_eq!(read_back[0].model_orders[0], s2.model_orders[0]);

    // Fixed ('(f26.12)') and general ('(g26.12)') formats exercise show_all_sample_results
    ctrl.astero_results_dbl_format = String::from("(f26.12)");
    let fixed_txt =
        show_all_sample_results(&ctrl, std::slice::from_ref(&s2), None, true)
            .expect("stdout_only f-format");
    assert!(fixed_txt.contains("search_type"));
    ctrl.astero_results_dbl_format = String::from("(g26.12)");
    let gen_txt =
        show_all_sample_results(&ctrl, std::slice::from_ref(&s2), None, false)
            .expect("g-format");
    assert!(gen_txt.contains("r02_obs_1"));

    // Error paths in read_samples_from_file
    assert!(read_samples_from_file(&dir.path.join("nope.data"), &ctrl).is_err());
    dir.write("short.data", "only\ntwo\nlines\n");
    assert!(
        read_samples_from_file(&dir.path.join("short.data"), &ctrl).is_err()
    );
    dir.write("bad_count.data", "1\nc\nabc\n\n5\nhdr\n");
    assert!(
        read_samples_from_file(&dir.path.join("bad_count.data"), &ctrl)
            .is_err()
    );

    // Best report formatting & sample file writer (weights == 1.0 and 0.0 and mixed)
    let mut rep_buf = String::new();
    show_best_el_info(&mut rep_buf, &ctrl, &s2);
    show_best_r010_ratios_info(&mut rep_buf, &ctrl, &s2, &s1);
    show_best_r02_ratios_info(&mut rep_buf, &ctrl, &s2, &s1)
        .expect("show_best_r02");
    assert!(rep_buf.contains("chi2term"));

    let mut short_r02 = empty_sample(3, 5.0);
    short_r02.obs_r02_sigmas = vec![0.1; 1];
    assert!(show_best_r02_ratios_info(
        &mut rep_buf,
        &ctrl,
        &short_r02,
        &short_r02
    )
    .is_err());

    let full_rep =
        format_show_best_report(&ctrl, &s2).expect("format_show_best_report");
    assert!(full_rep.contains("chi^2 combined"));
    ctrl.weights.chi2_seismo_fraction = 1.0;
    assert!(format_show_best_report_with_ratios(&ctrl, &s2, &s1)
        .expect("seismo=1")
        .contains("chi^2 seismo"));
    ctrl.weights.chi2_seismo_fraction = 0.0;
    assert!(format_show_best_report(&ctrl, &s2)
        .expect("seismo=0")
        .contains("chi^2 spectro"));

    write_best_sample_file(&dir.path.join("results"), &ctrl, &s2, Some(&s1))
        .expect("write best sample file");
    assert!(dir.path.join("results/sample_0002.data").is_file());

    // set_current_from_best + unwired extras_support + zero_best_info
    let mut cur = empty_sample(9, 99.0);
    set_current_from_best(&mut cur, &s2, &ctrl.nl, s2.ratios_n)
        .expect("set_current_from_best");
    assert_rel(cur.chi2, s2.chi2, 1e-15, "restored chi2");
    assert_eq!(cur.model_freqs[0], s2.model_freqs[0]);
    let broken = empty_sample(4, 1.0);
    assert!(set_current_from_best(&mut cur, &broken, &ctrl.nl, 1).is_err());

    zero_best_info(&mut cur);
    assert_eq!(cur.chi2, 0.0);
    assert_eq!(cur.model_freqs[0].len(), 0);
    assert_eq!(cur.model_r02.len(), 0);

    let mut work_extras = WorkRunStarExtras::default();
    let mut model = hydrated_solar_zams();
    astero_extras_startup(&mut work_extras, &mut model, false)
        .expect("astero_extras_startup");
    assert_eq!(
        astero_how_many_extra_profile_columns(&work_extras, &model)
            .expect("extra prof count"),
        0
    );
    assert_eq!(
        astero_data_for_extra_profile_columns(&work_extras, &model)
            .expect("extra prof data")
            .len(),
        0
    );
}

#[test]
fn eval_model_sample_covers_spectro_and_ratio_paths_without_pulsation() {
    let dir = TempDirGuard::new("eval_sample");
    let mut ctrl = parsed_search_controls_for_io_tests(&dir);
    let mut model = hydrated_solar_zams();
    // Test invalid fraction guard first
    ctrl.weights.chi2_seismo_fraction = 1.5;
    assert!(eval_model_astero_sample_with_output_root(
        &model,
        &ctrl,
        &[5800.0; MAX_CONSTRAINTS],
        default_param_set(),
        1,
        &dir.path,
        &dir.path,
    )
    .is_err());

    // Trace-enabled spectro + delta_nu scaling sample (no pulsation run when seismo_fraction == 0)
    ctrl.weights.chi2_seismo_fraction = 0.0;
    ctrl.trace_chi2_spectro_info = true;
    ctrl.trace_chi2_seismo_delta_nu_info = true;
    ctrl.trace_chi2_seismo_nu_max_info = true;
    ctrl.nu_max = 3090.0;
    ctrl.nu_max_sigma = 50.0;
    model.star_age = 4.57e9;
    let res = eval_model_astero_sample_with_output_root(
        &model,
        &ctrl,
        &[5822.0; MAX_CONSTRAINTS],
        default_param_set(),
        1,
        &dir.path,
        &dir.path,
    )
    .expect("eval_model_astero_sample spectro");
    assert_rel(
        res.chi2,
        res.chi2_spectro,
        1e-15,
        "seismo=0 => chi2=spectro",
    );
    assert!(res.delta_nu_uhz > 0.0 && res.nu_max_uhz > 0.0);
}

#[test]
fn inlist_round_trip_includes_inventory_and_check_controls_work() {
    let dir = TempDirGuard::new("inlist_rt");
    let mut ctrl = AsteroSearchControls::default();
    ctrl.search_type = String::from("scan_grid");
    ctrl.correction_scheme = String::from("sonoi");
    ctrl.trace_limits = true;
    ctrl.trace_chi2_spectro_info = true;
    ctrl.save_controls = true;
    ctrl.save_controls_filename = String::from("dump/controls.out");
    ctrl.l0_n_obs = vec![15.0, 16.0];
    ctrl.nl = [2, 1, 0, 0];
    ctrl.freq_target[0] = vec![2000.0, 2135.0];
    ctrl.freq_sigma[0] = vec![0.5, 0.5];
    ctrl.freq_target[1] = vec![2065.0];
    ctrl.freq_sigma[1] = vec![0.5];
    ctrl.read_extra_astero_search_inlist[0] = true;
    ctrl.extra_astero_search_inlist_name[0] = String::from("inlist_extra");

    // Round-trip format_namelist -> write -> parse
    dir.write(
        "inlist_extra",
        "&astero_search_controls\n  constraint_name(1) = 'Teff'\n  param_name(1) = 'initial_mass'\n  vary_param(1) = .true.\n  first_param(1) = 1.05d0\n/\n",
    );
    dir.write(
        "inlist",
        "&star_job\n  pgstar_flag = .false.\n/\n&controls\n/\n&eos\n/\n&kap\n/\n",
    );
    ctrl.write_controls_if_requested(&dir.path)
        .expect("write_controls_if_requested");
    let dumped = fs::read_to_string(dir.path.join("dump/controls.out"))
        .expect("read dumped controls");
    dir.write("inlist_astero_search_controls", &dumped);

    let reparsed =
        parse_astero_search_controls(&dir.path).expect("round-trip reparse");
    assert_eq!(reparsed.search_type, "scan_grid");
    assert_eq!(reparsed.correction_scheme, "sonoi");
    assert!(reparsed.trace_limits);
    assert_eq!(reparsed.nl, [2, 1, 0, 0]);
    assert_rel(reparsed.l0_n_obs[0], 15.0, 1e-14, "l0_n_obs(1)");

    // parse_astero_search_controls_from_file with explicit relative path & missing file error
    let direct = parse_astero_search_controls_from_file(
        &dir.path,
        "inlist_extra",
        InlistLoadOptions::default(),
    )
    .expect("from explicit file");
    assert_rel(direct.mass.first, 1.05, 1e-15, "param first_param(1)");
    assert!(parse_astero_search_controls_from_file(
        &dir.path,
        "missing_astero_inlist",
        InlistLoadOptions::default()
    )
    .is_err());

    // Error branches on invalid search_type, degree > 3, index == 0, index > 10
    dir.write(
        "bad_search.in",
        "&astero_search_controls\n  search_type = 'invalid_driver'\n/\n",
    );
    assert!(parse_astero_search_controls_from_file(
        &dir.path,
        "bad_search.in",
        InlistLoadOptions::default()
    )
    .is_err());
    dir.write("bad_deg.in", "&astero_search_controls\n  nl(4) = 1\n/\n");
    assert!(parse_astero_search_controls_from_file(
        &dir.path,
        "bad_deg.in",
        InlistLoadOptions::default()
    )
    .is_err());
    dir.write(
        "bad_slot.in",
        "&astero_search_controls\n  constraint_target(11) = 1.0\n/\n",
    );
    assert!(parse_astero_search_controls_from_file(
        &dir.path,
        "bad_slot.in",
        InlistLoadOptions::default()
    )
    .is_err());

    // Missing include file returns IoError
    dir.write(
        "missing_inc.in",
        "&astero_search_controls\n  read_extra_astero_search_inlist(1) = .true.\n  extra_astero_search_inlist_name(1) = 'no_such_include'\n/\n",
    );
    assert!(parse_astero_search_controls_from_file(
        &dir.path,
        "missing_inc.in",
        InlistLoadOptions::default()
    )
    .is_err());

    // check_search_controls ascending pass, len mismatch error, unsorted error
    check_search_controls(&reparsed).expect("ascending controls ok");
    let mut bad_nl = reparsed.clone();
    bad_nl.nl[0] = 9;
    assert!(check_search_controls(&bad_nl).is_err());
    let mut bad_order = reparsed;
    bad_order.freq_target[0].swap(0, 1);
    assert!(check_search_controls(&bad_order).is_err());
}

#[test]
fn inlist_parameter_table_inventory_clean_and_validation() {
    let dir = TempDirGuard::new("inlist_inv");
    dir.write(
        "inlist",
        "&star_job\n  pgstar_flag = .false.\n/\n&controls\n/\n&eos\n/\n&kap\n/\n",
    );
    dir.write(
        "inlist_astero_search_controls",
        "&astero_search_controls\n  search_type = 'use_first_values'\n/\n",
    );
    let mut pctrl = AsteroSearchControls::default();
    pctrl.mass.vary = true;
    pctrl.file_column_for_mass = 1;
    pctrl.y.vary = false;
    assert!(pctrl.read_parameters_from_file(&dir.path).is_err());
    pctrl.filename_for_parameters = String::from("params.dat");
    dir.write(
        "params.dat",
        "! comment line\nmass y\n1 2 3\n1.02 0.27\n1.05d0 0.28\n",
    );
    let plist = pctrl
        .read_parameters_from_file(&dir.path)
        .expect("read_parameters_from_file");
    assert_eq!(plist.len(), 2);
    assert_rel(plist[0].initial_mass, 1.02, 1e-15, "row 0 mass");
    assert_rel(plist[1].initial_mass, 1.05, 1e-15, "row 1 mass");

    dir.write("params_bad.dat", "bad_float 0.2\n");
    pctrl.filename_for_parameters = String::from("params_bad.dat");
    assert!(pctrl.read_parameters_from_file(&dir.path).is_err());

    let mut secs = HashMap::new();
    secs.insert(
        String::from("astero_search_controls"),
        vec![String::from("search_type")],
    );
    secs.insert(
        String::from("astero_pgstar_controls"),
        vec![String::from("plot_win_flag")],
    );
    secs.insert(String::from("pgstar"), vec![String::from("hr_win_flag")]);
    secs.insert(String::from("unknown_section"), vec![String::from("foo")]);
    let report = validate_astero_sections_with_pgstar(&secs, false);
    assert_eq!(report.unknown_sections.len(), 1);

    let cleaned_dir = TempDirGuard::new("cleaned_dst");
    let cleaned = &cleaned_dir.path;
    copy_cleaned_astero_case(&dir.path, cleaned)
        .expect("copy_cleaned_astero_case");
    assert!(cleaned.join("inlist").is_file());
    assert!(cleaned.join("inlist_astero_search_controls").is_file());
    assert!(parse_astero_search_controls_with_options(
        cleaned,
        InlistLoadOptions::default()
    )
    .is_ok());
}

#[test]
fn pulse_adipls_unwired_check_arg_data_and_redist_errors() {
    assert!(!is_bad(1.0, 1.0 + 1e-12));
    assert!(is_bad(1.0, 1.01));

    let mut aa = AmdlAa::new_unset(2);
    for row in [1, 2, 3, 4, 5, 10] {
        aa.set_row(row, vec![0.5, 1.0]).expect("set row");
    }
    let data = [1.0; 8];
    let x = [0.2, 1.0];
    assert!(
        check_arg_data(2, &data, IAA_ARG + 1, &aa, &x, 2, &data, &aa, &x)
            .is_err()
    );
    assert!(
        check_arg_data(2, &data, IAA_ARG, &aa, &x, 3, &data, &aa, &x).is_err()
    );
    let mut bad_data = data;
    bad_data[3] = 2.0;
    assert!(
        check_arg_data(2, &data, IAA_ARG, &aa, &x, 2, &bad_data, &aa, &x)
            .is_err()
    );
    assert!(check_arg_data(
        2,
        &data,
        IAA_ARG,
        &aa,
        &[0.2, 0.9],
        2,
        &data,
        &aa,
        &x
    )
    .is_err());
    let mut aa_unset_row = aa.clone();
    aa_unset_row.set_row(6, vec![0.0, 0.0]).expect("row 6");
    assert!(check_arg_data(
        2,
        &data,
        IAA_ARG,
        &aa,
        &x,
        2,
        &data,
        &aa_unset_row,
        &x
    )
    .is_err());

    let mut store = StoreAmdlOutput {
        nn: 2,
        iturpr: 0,
        data: [0.0; 8],
        x: vec![0.0, 1.0],
        aa: AmdlAa::new_unset(2),
    };
    assert!(redist_amdl(
        &mut store,
        true,
        2,
        1,
        0,
        |_, _, _, _, _, _, nn, _, _| {
            (-2, vec![0.0; nn], AmdlAa::new_unset(nn))
        }
    )
    .is_err());
}

#[test]
fn pulse_adipls_unwired_fgong_round_trip_and_dump() {
    let dir = TempDirGuard::new("pulse_fgong_rt");
    let fgong_path = dir.path.join("test.fgong");
    let mut content = String::from(
        "h1\nh2\nh3\nh4\n         3        15        36      1300\n",
    );
    let mut glob = [0.0_f64; 15];
    glob[0] = MSUN;
    glob[1] = RSUN;
    glob[2] = LSUN;
    for chunk in glob.chunks(5) {
        for v in chunk {
            let _ = write!(content, "{v:16.9E}");
        }
        content.push('\n');
    }
    for (z, rad) in [1.0e8_f64, 3.0e10, RSUN].into_iter().enumerate() {
        let mut row = vec![0.0_f64; 36];
        row[0] = rad;
        let zf = f64::from(u32::try_from(z).expect("zone index"));
        row[1] = -2.0 + 0.5 * zf;
        row[2] = 1.0e7;
        row[3] = 1.0e15;
        row[4] = 1.0;
        row[9] = 5.0 / 3.0;
        row[14] = if z < 2 { 20.0 } else { 0.0 };
        for chunk in row.chunks(5) {
            for v in chunk {
                let _ = write!(content, "{v:16.9E}");
            }
            content.push('\n');
        }
    }
    fs::write(&fgong_path, &content).expect("write fgong");
    let fg = read_fgong_file(&fgong_path).expect("read_fgong_file");
    let mut iturpr = 0;
    let stored =
        read_and_store(Some(&fgong_path), 0, &mut iturpr, STANDARD_CGRAV)
            .expect("read_and_store");
    assert_eq!(stored.nn, 3);

    assert!(format_fgong_dump(0, &glob, &fg.model.var, 36).is_err());
    dump(Path::new("   "), 3, &glob, &fg.model.var, 36).expect("empty noop");
    let dump_file = dir.path.join("fgong.dump");
    dump(&dump_file, fg.nn, &fg.model.glob, &fg.model.var, fg.ivar)
        .expect("dump fgong");
    assert!(dump_file.is_file());
}

#[test]
fn pulse_gyre_and_mode_scan_surface_correction_schemes() {
    let dir = TempDirGuard::new("pulse_gyre_sc");
    let mut modes = Vec::new();
    store_new_oscillation_results(
        &mut modes, 0, 10, 0, 1.0e-5, 2000.0, -1.0e-9,
    );
    store_new_oscillation_results(
        &mut modes, 1, 10, 0, 2.0e-5, 2060.0, -1.0e-9,
    );
    store_new_oscillation_results(
        &mut modes, 1, 11, 0, 1.5e-5, 2195.0, -1.0e-9,
    );
    let shown = show_adipls_results(&modes);
    assert!(shown.contains("ADIPLS"));
    assert_eq!(num_string(7, 4), "0007");
    save_gyre_mode_info(modes[0], 5, 10, 0, 10, &dir.path, "")
        .expect("model mismatch noop");
    save_gyre_mode_info(modes[0], 10, 10, 0, 10, &dir.path, "")
        .expect("default save_mode.data");
    assert!(dir.path.join("save_mode.data").is_file());

    let mut gctrl = AsteroSearchControls::default();
    assert!(AsteroGyre::init(&dir.path, &gctrl, ".").is_err()); // code != gyre
    gctrl.oscillation_code = String::from("gyre");
    assert!(AsteroGyre::init(&dir.path, &gctrl, ".").is_err()); // missing gyre.in

    // mode_scan helpers + apply_surface_corr / eval_alt_surface_corr across all schemes
    assert_eq!(
        scan_bounds_from_targets(&[-1.0], 0.8, 1.2, 135.0),
        (67.5, 4725.0)
    );
    let matched = match_osc_results_with_alt(&[2061.0], &modes[1..], 1)
        .expect("alt match");
    assert_eq!(matched.orders[0], 10);
    assert_eq!(matched.orders_alt_up[0], 11);
}

#[test]
fn mode_scan_apply_surface_corr_and_alt_schemes() {
    let dir = TempDirGuard::new("mode_scan_sc");

    let mut sc_ctrl = parsed_search_controls_for_io_tests(&dir);
    let mod_l0 = vec![1501.0, 1636.0, 1771.0, 1906.0, 2041.0, 2176.0];
    let in_l0 = vec![1.0e-5; 6];
    let mut all_obs = Vec::new();
    let mut all_sig = Vec::new();
    let mut all_mod = Vec::new();
    let mut all_in = Vec::new();
    for l in 0..3 {
        for (i, &fo) in sc_ctrl.freq_target[l].iter().enumerate() {
            all_obs.push(fo);
            all_sig.push(sc_ctrl.freq_sigma[l][i]);
            all_mod.push(fo + 1.0);
            all_in.push(1.0e-5);
        }
    }
    let mut dnu_out = 135.0;
    for scheme in [
        "none",
        "kjeldsen",
        "cubic",
        "combined",
        "power_law",
        "sonoi",
    ] {
        sc_ctrl.correction_scheme = String::from(scheme);
        let sc = apply_surface_corr(
            &sc_ctrl,
            &mod_l0,
            &in_l0,
            &all_obs,
            &all_sig,
            &all_mod,
            &all_in,
            135.0,
            2000.0,
            2000.0,
            3090.0,
            &mut dnu_out,
        )
        .expect(scheme);
        assert_eq!(sc.corrected.len(), all_mod.len());
    }
    sc_ctrl.correction_scheme = String::from("bad_scheme");
    assert!(apply_surface_corr(
        &sc_ctrl,
        &mod_l0,
        &in_l0,
        &all_obs,
        &all_sig,
        &all_mod,
        &all_in,
        135.0,
        2000.0,
        2000.0,
        3090.0,
        &mut dnu_out,
    )
    .is_err());

    sc_ctrl.correction_scheme = String::from("cubic");
    let m_arr = [
        sc_ctrl.freq_target[0].clone(),
        sc_ctrl.freq_target[1].clone(),
        Vec::new(),
        Vec::new(),
    ];
    let i_arr = [vec![1.0e-5; 6], vec![1.0e-5; 5], Vec::new(), Vec::new()];
    let alt_m = [Vec::new(), vec![1563.0; 5], Vec::new(), Vec::new()];
    let alt_i = [Vec::new(), vec![1.0e-5; 5], Vec::new(), Vec::new()];
    let alt_out = eval_alt_surface_corr(
        &sc_ctrl,
        &m_arr,
        &i_arr,
        &alt_m,
        &alt_i,
        &all_obs[..11],
        &all_sig[..11],
        135.0,
        2000.0,
        2000.0,
        3090.0,
    )
    .expect("eval_alt_surface_corr");
    assert_eq!(alt_out[0].len(), 6);
    assert_eq!(alt_out[1].len(), 5);
}
