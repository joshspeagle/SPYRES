// SPDX-License-Identifier: GPL-3.0-or-later
//! Dispatch and unit tests for the ten `star_ns_wd_simplex` and
//! `star_mixing_init` handlers (`#1834`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_const::{
    MixingType, BOLTZ_SIGMA, CLIGHT, MSUN, PI, RSUN, SECYER, STANDARD_CGRAV,
};
use spyres_examples_extras::star_mixing_init::{
    calc_dq_factor, calc_peclet_number, compute_tov_cgrav, dq_f, evaluate_hp,
    taper_overshoot_params, ExtendedConvectivePenetrationStarExtras,
    MakeEnvStarExtras, TzoStarExtras,
};
use spyres_examples_extras::star_ns_wd_simplex::{
    eval_gradr_grada_mesh_fcn, eval_simplex_chi2, eval_xtra_coeff_os_factors,
    read_inlist_xtra_coeff_os, read_simplex_search_controls,
    set_simplex_my_vars, show_best_lines, simplex_inverse, simplex_param,
    will_set_simplex_my_param, NeutronStarEnvStarExtras, PreMs1MToWdStarExtras,
    SimplexSolarCalibrationStarExtras, SimplexVal, WdCool06MStarExtras,
    WdNovaBurstStarExtras, XtraCoeffOsParams,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_math::{cospi, log, pow3, safe_log10};
use spyres_star::io::report::PhotosphereInfo;
use spyres_star::{
    ExtrasDirective, StarControls, StarExtras, StarJobControls, StarModel,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("spyres_x6e_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn synthetic_model(nz: usize, iso_names: &[&str]) -> StarModel {
    let controls = StarControls {
        x_ctrl: vec![0.0; 10],
        x_integer_ctrl: vec![0; 10],
        x_logical_ctrl: vec![false; 10],
        x_character_ctrl: vec![String::new(); 10],
        ..StarControls::default()
    };
    let chem_ids: Vec<usize> = (1..=iso_names.len()).collect();
    let mut model =
        StarModel::new(nz, chem_ids, StarJobControls::default(), controls);
    model.iso_names = iso_names.iter().map(|&s| String::from(s)).collect();
    model
}

fn synthetic_phot(l_lsun: f64, r_rsun: f64) -> PhotosphereInfo {
    PhotosphereInfo {
        r_cm: r_rsun * RSUN,
        l_erg: l_lsun * spyres_const::LSUN,
        r_rsun,
        m_msun: 1.0,
        v_cm_s: 0.0,
        l_lsun,
        t_phot: 5777.0,
        black_body_t: 5777.0,
        csound: 1.0e6,
        opacity: 1.0,
        logg: 4.4,
        column_density: None,
        cell_k_1based: 1,
    }
}

#[test]
fn dispatch_handles_all_ten_new_star_keys() {
    assert_eq!(LINKED_STAR_HANDLERS.len(), 21);
    let new_keys = [
        "examples_extras::star::1M_pre_ms_to_wd",
        "examples_extras::star::extended_convective_penetration",
        "examples_extras::star::make_env",
        "examples_extras::star::ns_c",
        "examples_extras::star::ns_h",
        "examples_extras::star::ns_he",
        "examples_extras::star::simplex_solar_calibration",
        "examples_extras::star::tzo",
        "examples_extras::star::wd_cool_0.6M",
        "examples_extras::star::wd_nova_burst",
    ];
    for key in new_keys {
        let req = ExtrasDispatchRequest {
            config_path: "spyres.toml",
            table_name: "[extras]",
            language: "rust",
            handler: Some(key),
            status: Some("active"),
            fortran_source: None,
            detected_hooks: &[],
            stub_path: None,
        };
        assert!(
            dispatch_star_handler(&req).is_ok(),
            "failed to dispatch {key}"
        );
    }
}

#[test]
fn tov_cgrav_matches_formula_and_rejects_non_finite() {
    let mut model = synthetic_model(2, &["h1"]);
    model.r = vec![1.2e6, 1.0e6];
    model.m = vec![1.4 * MSUN, 1.3 * MSUN];
    model.rho = vec![1.0e6, 2.0e6];
    model.peos = vec![1.0e22, 2.0e22];

    let cgrav = compute_tov_cgrav(&model).expect("finite TOV cgrav");
    let c2 = CLIGHT * CLIGHT;
    let f3_0 = 1.0 - (2.0 * STANDARD_CGRAV * model.m[0]) / (model.r[0] * c2);
    assert!((cgrav[0] - STANDARD_CGRAV / f3_0).abs() <= 1.0e-18);

    let rho_f = 1.5e6;
    let p_f = 1.5e22;
    let f1 = 1.0 + p_f / (rho_f * c2);
    let f2 = 1.0 + (4.0 * PI * pow3(model.r[1]) * p_f) / (model.m[1] * c2);
    let f3_1 = 1.0 - (2.0 * STANDARD_CGRAV * model.m[1]) / (model.r[1] * c2);
    let expected_1 = (STANDARD_CGRAV * f1 * f2) / f3_1;
    assert!((cgrav[1] - expected_1).abs() <= 1.0e-18);

    let mut ns_extras = NeutronStarEnvStarExtras::new();
    ns_extras
        .extras_controls(&mut model)
        .expect("install ns other_cgrav hook");
    model
        .aux
        .other_cgrav
        .clone()
        .expect("other_cgrav handle installed")
        .apply(&mut model)
        .expect("apply ns other_cgrav");
    assert_eq!(model.cgrav[0], cgrav[0]);
    assert_eq!(model.cgrav[1], cgrav[1]);

    // Schwarzschild radius hits division by zero -> non-finite error.
    model.r[0] = (2.0 * STANDARD_CGRAV * model.m[0]) / c2;
    assert!(compute_tov_cgrav(&model).is_err());
}

#[test]
fn tzo_part4_accretion_and_termination() {
    let mut model = synthetic_model(2, &["h1"]);
    model.apply_extras_controls_diff("test", |c| {
        c.x_logical_ctrl[0] = true;
        c.x_integer_ctrl[0] = 4;
        c.x_ctrl[0] = 0.5;
        c.x_ctrl[1] = 0.1;
        c.x_ctrl[2] = 1.4;
    });
    model.m_center = 1.39 * MSUN;
    model.mstar = 10.0 * MSUN;
    model.opacity = vec![0.4, 0.34];
    model.dt = 1.0e5;
    model.star_age = 150.0;
    model.xh = vec![0.0; model.nz * model.layout.nvar_hydro];
    model.xh_start = vec![0.0; model.nz * model.layout.nvar_hydro];

    let mut extras = TzoStarExtras::new();
    extras.extras_controls(&mut model).expect("tzo controls");
    assert!(model.aux.other_cgrav.is_some());

    let (enable_v, m_new, xmstar_new, l_new) =
        extras.compute_part4_center_step(&model);
    let l_edd = (4.0 * PI * STANDARD_CGRAV * model.m_center * CLIGHT) / 0.34;
    assert!(enable_v);
    assert!((l_new - 0.5 * l_edd).abs() / l_edd <= 1.0e-15);
    assert!(m_new > model.m_center);
    assert!((xmstar_new - (model.mstar - m_new)).abs() <= 1.0e-10);

    assert_eq!(
        extras.extras_start_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert!(model.controls.v_flag);
    assert_eq!(
        extras.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );

    model.m_center = 1.41 * MSUN;
    assert_eq!(
        extras.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::from(
            "PASS: Have reached requested NS mass"
        ))
    );
}

#[test]
fn wd_cool_and_nova_burst_hooks_and_photo_round_trip() {
    let mut model = synthetic_model(3, &["he4"]);
    model.zbar = vec![2.0, 6.0, 8.0];
    model.abar = vec![4.0, 12.0, 16.0];
    model.aux.eos_frac_pc = vec![0.1, 0.85, 0.4];
    model.photosphere = Some(synthetic_phot(1.5e4, 0.02));

    let cool = WdCool06MStarExtras::new();
    let cols = cool.extra_profile_columns(&model).expect("wd_cool cols");
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0].0, "zbar_div_abar");
    assert_eq!(cols[0].1, vec![0.5, 0.5, 0.5]);
    assert_eq!(cols[1].0, "eosPC_fraction");
    assert_eq!(cool.max_frac(), 0.85);
    assert_eq!(cool.kmax_1based(), 2);

    let mut nova = WdNovaBurstStarExtras::new();
    nova.extras_startup(&mut model, false).expect("startup");
    assert_eq!(
        nova.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(nova.num_bursts, 1);
    assert!(!nova.waiting_for_burst);

    let recs = nova.other_photo_write(&model).expect("photo write");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].len(), 8);

    let mut restored = WdNovaBurstStarExtras::new();
    restored
        .other_photo_read(&mut model, &recs)
        .expect("photo read");
    assert_eq!(restored.num_bursts, 1);
    assert!(!restored.waiting_for_burst);
    restored
        .extras_startup(&mut model, true)
        .expect("restart preserves state");
    assert_eq!(restored.num_bursts, 1);

    model.photosphere = Some(synthetic_phot(500.0, 0.01));
    assert_eq!(
        restored.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::from("have finished burst"))
    );

    assert!(restored.other_photo_read(&mut model, &[]).is_err());
    assert!(restored
        .other_photo_read(&mut model, &[vec![0_u8; 4]])
        .is_err());
    let nova_cols = restored.extra_profile_columns(&model).expect("nova cols");
    assert_eq!(nova_cols.len(), 1);
    assert_eq!(nova_cols[0].0, "zbar_div_abar");
}

#[test]
fn pre_ms_xtra_coeff_os_parser_and_both_passes() {
    let dir = TempDirGuard::new("pre_ms");
    fs::write(
        dir.path.join("inlist_xtra_coeff_os"),
        "&xtra_coeff_os\n\
         ! comment line\n\
         xtra_coef_os_full_on = 1d-3\n\
         xtra_coef_os_full_off = 0.2d0\n\
         xtra_coef_os_below_burn_h = 0.5d0,\n\
         xtra_coef_os_above_burn_h = 0.25d0\n\
         xtra_dist_os_below_burn_h = 0.5d0\n\
         xtra_dist_os_above_burn_h = 0.5d0\n\
         /\n",
    )
    .expect("write inlist_xtra_coeff_os");
    let params =
        read_inlist_xtra_coeff_os(&dir.path).expect("parse xtra_coeff_os");
    assert_eq!(params.full_on, 1.0e-3);
    assert_eq!(params.full_off, 0.2);
    assert_eq!(params.below_burn_h, 0.5);
    assert_eq!(params.above_burn_h, 0.25);

    let bad_dir = TempDirGuard::new("pre_ms_bad");
    fs::write(
        bad_dir.path.join("inlist_xtra_coeff_os"),
        "&xtra_coeff_os\n unknown_key = 1.0\n/\n",
    )
    .expect("write bad inlist");
    assert!(read_inlist_xtra_coeff_os(&bad_dir.path).is_err());

    let mut model = synthetic_model(7, &["he4"]);
    for k in 0..7 {
        model.cell_xa_mut(k)[0] = 0.0;
    }
    // Cell 0..=1 convective (H burning), cell 2 overshoot below, cell 3
    // radiative, cell 4 overshoot above, cell 5..=6 convective (H burning).
    model.mixing_type = vec![
        MixingType::ConvectiveMixing,
        MixingType::ConvectiveMixing,
        MixingType::OvershootMixing,
        MixingType::NoMixing,
        MixingType::OvershootMixing,
        MixingType::ConvectiveMixing,
        MixingType::ConvectiveMixing,
    ];
    model.eps_nuc = vec![10.0, 20.0, 0.0, 0.0, 0.0, 20.0, 10.0];
    model.aux.eps_nuc_categories = vec![[0.0; spyres_chem::NUM_CATEGORIES]; 7];
    model.aux.eps_nuc_categories[1][0] = 18.0;
    model.aux.eps_nuc_categories[5][0] = 18.0;
    model.peos = vec![1.0e10; 7];
    model.rho = vec![1.0; 7];
    model.grav = vec![1.0e4; 7];
    model.r = vec![7.0e6, 6.0e6, 5.0e6, 4.0e6, 3.0e6, 2.0e6, 1.0e6];

    let mut factors = vec![1.0; 7];
    eval_xtra_coeff_os_factors(&model, &params, &mut factors)
        .expect("eval xtra_coeff_os factors");
    // Pass 1 refines cell 2 (0.5) and extends into cell 3 (r_extra = 4.5e6 < 5e6 -> wait 4e6 < 4.5e6 stops).
    assert_eq!(factors[2], 0.5);
    // Pass 2 refines cell 4 (0.25) and extends into cell 3 (r_extra = 4.5e6? wait r[3]=4e6 > 3.5e6 stops -> 0.25 on cell 4).
    assert_eq!(factors[4], 0.25);

    let mut handler = PreMs1MToWdStarExtras::new();
    model.apply_extras_controls_diff("test", |c| {
        c.mix_wind.use_other_mesh_delta_coeff_factor = true;
    });
    assert!(handler.extras_controls(&mut model).is_err());
    handler.set_staged_case_dir(&dir.path);
    handler
        .extras_controls(&mut model)
        .expect("load xtra_coeff_os via extras_controls");
    assert_eq!(handler.params(), params);
    let mut hook_factors = vec![1.0; 7];
    model
        .aux
        .other_mesh_delta_coeff_factor
        .clone()
        .expect("mesh factor handle installed")
        .0
        .eval_mesh_delta_coeff_factor(&model, &mut hook_factors)
        .expect("run mesh factor hook");
    assert_eq!(hook_factors, factors);
    let _ = XtraCoeffOsParams::default();
}

#[test]
#[allow(clippy::too_many_lines)]
fn simplex_solar_calibration_parsers_helpers_and_single_sample() {
    let dir = TempDirGuard::new("simplex");
    fs::write(
        dir.path.join("inlist_simplex_search_controls"),
        "&simplex_search_controls\n\
         just_do_first_values = .true.\n\
         first_mass = 1.0d0\n\
         first_alpha = 1.9d0\n\
         first_Y = 0.27d0\n\
         first_FeH = 0.0d0\n\
         first_f_ov = 0.01d0\n\
         f0_ov_div_f_ov = 0.5d0\n\
         include_Teff_in_chi2 = .true.\n\
         Teff_target = 5777.0d0\n\
         Teff_sigma = 10.0d0\n\
         min_age_limit = 0.0d0\n\
         min_age_for_chi2 = 0.0d0\n\
         max_age_for_chi2 = 5.0d9\n\
         read_extra_simplex_search_inlist1 = .true.\n\
         extra_simplex_search_inlist1_name = 'extra_simplex.nml'\n\
         /\n",
    )
    .expect("write main simplex inlist");
    fs::write(
        dir.path.join("extra_simplex.nml"),
        "&simplex_search_controls\n\
         first_alpha = 2.05d0 ! override from extra\n\
         /\n",
    )
    .expect("write extra simplex inlist");

    let cfg = read_simplex_search_controls(
        &dir.path,
        "inlist_simplex_search_controls",
    )
    .expect("parse recursive simplex controls");
    assert_eq!(cfg.get("first_alpha"), Some(&SimplexVal::Float(2.05)));
    assert_eq!(
        cfg.get("read_extra_simplex_search_inlist1"),
        Some(&SimplexVal::Bool(false))
    );

    // Depth >= 10 cycle must error.
    let cyc_dir = TempDirGuard::new("simplex_cycle");
    fs::write(
        cyc_dir.path.join("inlist_simplex_search_controls"),
        "&simplex_search_controls\n\
         read_extra_simplex_search_inlist1 = .true.\n\
         extra_simplex_search_inlist1_name = 'inlist_simplex_search_controls'\n\
         /\n",
    )
    .expect("write cycle inlist");
    assert!(read_simplex_search_controls(
        &cyc_dir.path,
        "inlist_simplex_search_controls"
    )
    .is_err());

    // Parameter scaling round-trip & helper functions.
    let p = simplex_param(0.4, 1.0, 0.5, 2.0, true);
    assert!((simplex_inverse(p, 1.0, 0.5, 2.0, true) - 0.4).abs() <= 1.0e-15);
    assert_eq!(set_simplex_my_vars(5800.0, true), Some(5800.0));
    assert_eq!(will_set_simplex_my_param(1, 2.1, true), Some(2.1));
    let (chi2, n_terms) = eval_simplex_chi2(&[
        (true, 5787.0, 5777.0, 10.0),
        (false, 0.0, 1.0, 1.0),
    ]);
    assert_eq!(n_terms, 1);
    assert!((chi2 - 1.0).abs() <= 1.0e-15);

    let mut model = synthetic_model(3, &["h1", "he3", "he4"]);
    model.apply_extras_controls_diff("test", |c| {
        c.x_ctrl[0] = 2.0;
        c.x_ctrl[1] = 0.1;
        c.x_ctrl[2] = 0.0;
        c.max_years_for_timestep = 1.0e7;
    });
    model.gradr = vec![0.4, 0.5, 0.3];
    model.grada = vec![0.4, 0.4, 0.4];
    let col = eval_gradr_grada_mesh_fcn(&model);
    assert_eq!(col.name, "gradr_grada_function");
    assert!(!col.is_xa_function);
    assert_eq!(col.vals.len(), 3);
    assert_eq!(col.vals[0], 0.0);

    let mut handler = SimplexSolarCalibrationStarExtras::new();
    handler.set_staged_case_dir(&dir.path);
    handler
        .extras_controls(&mut model)
        .expect("single-sample simplex controls");
    assert_eq!(model.controls.mixing_length_alpha, 2.05);
    assert_eq!(model.controls.mix_wind.overshoot_sets[0].f, 0.01);
    assert_eq!(model.controls.mix_wind.overshoot_sets[0].f0, 0.005);
    assert!(model.job.relax_initial_mass);
    assert!(model.job.set_uniform_initial_composition);

    // Prepare state for check_model & sample output.
    for k in 0..3 {
        let xa = model.cell_xa_mut(k);
        xa[0] = 0.71;
        xa[1] = 2.7e-5;
        xa[2] = 0.27;
    }
    model.dq = vec![0.2, 0.3, 0.5];
    model.r = vec![RSUN, 0.6 * RSUN, 0.2 * RSUN];
    model.dm = vec![0.2 * MSUN, 0.3 * MSUN, 0.5 * MSUN];
    model.eps_nuc = vec![1.0e1, 1.0e1, 1.0e1];
    model.lum = vec![spyres_const::LSUN; 3];
    model.grav = vec![2.74e4; 3];
    model.teff = 5787.0;
    model.star_age = 4.6e9;
    model.model_number = 42;
    model.dt = 1.0e6 * SECYER;
    model.dt_next = 2.0e6 * SECYER;
    model.photosphere = Some(synthetic_phot(1.0, 1.0));
    model.aux.eps_nuc_categories =
        vec![[1.0e1; spyres_chem::NUM_CATEGORIES]; 3];

    // First check_model cuts dt to max_yrs_dt_chi2_smallest_limit (5e4 yr)
    // and requests Redo before storing best_chi2.
    assert_eq!(
        handler.extras_check_model(&mut model),
        ExtrasDirective::Redo
    );
    assert!((model.dt - 5.0e4 * SECYER).abs() <= 1.0e-3);
    assert_eq!(model.aux.step_hist.timestep_hold, 52);

    // Re-running at the reduced dt records best_chi2 and allows write_best.
    assert_eq!(
        handler.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    handler
        .extras_after_evolve(&mut model)
        .expect("write sample_0001.data");
    let sample_path = dir.path.join("outputs/sample_0001.data");
    assert!(sample_path.is_file());
    let sample_text = fs::read_to_string(&sample_path).expect("read sample");
    assert!(sample_text.contains("Teff chi2term"));
    assert!(sample_text.contains("model number"));

    // Verify show_best_lines works directly.
    let lines = show_best_lines(
        &cfg,
        &BTreeMap::from([(String::from("Teff"), 5777.0)]),
        42,
        &BTreeMap::new(),
    );
    assert!(lines.iter().any(|l| l.contains("Teff chi2term")));

    // Multi-sample mode fails loudly (#162).
    let multi_dir = TempDirGuard::new("simplex_multi");
    fs::write(
        multi_dir.path.join("inlist_simplex_search_controls"),
        "&simplex_search_controls\n just_do_first_values = .false.\n/\n",
    )
    .expect("write multi inlist");
    let mut multi_handler = SimplexSolarCalibrationStarExtras::new();
    multi_handler.set_staged_case_dir(&multi_dir.path);
    assert!(multi_handler.extras_controls(&mut model).is_err());

    // Synthetic solar_csound.data RMS check (79 points, 11 header lines).
    let mesa_dir = TempDirGuard::new("simplex_mesa");
    let cs_dir = mesa_dir.path.join("data/star_data");
    fs::create_dir_all(&cs_dir).expect("create data/star_data");
    let mut cs_text = String::new();
    for i in 0..11 {
        let _ = writeln!(cs_text, "# header {i}");
    }
    for i in 0..79 {
        let r_frac = 0.05 + f64::from(i) * 0.012;
        let _ = writeln!(cs_text, "{r_frac:.4} 0.0 3.0e7 0.0 0.0 0.0 1.0e5");
    }
    fs::write(cs_dir.join("solar_csound.data"), cs_text)
        .expect("write solar_csound.data");
    model.csound = vec![3.0e7; 3];
    let mut rms_handler = SimplexSolarCalibrationStarExtras::new()
        .with_mesa_dir(mesa_dir.path.clone());
    let rms = rms_handler
        .calc_current_rms(&model)
        .expect("compute synthetic solar csound RMS");
    assert!(rms <= 1.0e-12);
}

#[test]
fn extended_convective_penetration_hooks_and_checks() {
    let mut model = synthetic_model(5, &["h1"]);
    model.mstar = 1.5 * MSUN;
    model.m_center = 0.0;
    model.xmstar = 1.5 * MSUN;
    model.q = vec![1.0, 0.9, 0.7, 0.6, 0.5];
    model.m =
        vec![1.55 * MSUN, 1.2 * MSUN, 1.0 * MSUN, 0.85 * MSUN, 0.5 * MSUN];
    model.r = vec![5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10];
    model.lnd = vec![log(1.0); 5];
    model.ln_peos = vec![log(1.0e15); 5];
    model.cgrav = vec![STANDARD_CGRAV; 5];
    model.t = vec![1.0e7; 5];
    model.rho = vec![1.0; 5];
    model.opacity = vec![1.0; 5];
    model.cp = vec![1.0e8; 5];
    model.conv_vel = vec![1.0e5; 5];
    model.d_mix = vec![1.0e1, 1.0e4, 1.0e10, 1.0e10, 1.0e10];
    model.apply_extras_controls_diff("test", |c| {
        c.mixing_length_alpha = 2.0;
        c.min_d_mix = 1.0e2;
        c.mix_wind.overshoot_sets[0].f = 0.1;
        c.mix_wind.overshoot_sets[0].f0 = 0.05;
        c.mix_wind.overshoot_sets[0].mass_full_on = 2.0;
        c.mix_wind.overshoot_sets[0].mass_full_off = 1.0;
        c.x_ctrl[0] = 0.02;
    });

    let hp = evaluate_hp(
        model.ln_peos[0],
        model.lnd[0],
        model.cgrav[0],
        model.m_center,
        model.xmstar,
        model.q[0],
        model.r[0],
    );
    let cond = 16.0 * BOLTZ_SIGMA * pow3(model.t[0]) / (3.0 * model.cp[0]);
    let pe_expected = model.conv_vel[0] * hp * 2.0 / cond;
    assert!((calc_peclet_number(&model, 0) - pe_expected).abs() <= 1.0e-12);

    let (f, f0, f2, _, _) =
        taper_overshoot_params(&model, 0).expect("cosine taper");
    let fac = 0.5 * (1.0 - cospi(0.5));
    assert!((f - 0.1 * fac).abs() <= 1.0e-15);
    assert!((f0 - 0.05 * fac).abs() <= 1.0e-15);
    assert!((f2 - 0.02 * fac).abs() <= 1.0e-15);

    model.aux.mixing.conv_bdy_loc = vec![3];
    model.aux.mixing.top_conv_bdy = vec![true];
    model.aux.mixing.adjust_mlt_gradt_fraction = vec![-1.0; 5];

    let mut extras = ExtendedConvectivePenetrationStarExtras::new();
    extras
        .extras_controls(&mut model)
        .expect("extended penetration controls");
    model
        .aux
        .other_adjust_mlt_gradt_fraction
        .clone()
        .expect("gradt fraction hook")
        .apply(&mut model)
        .expect("apply peclet hook");
    assert_eq!(model.aux.mixing.adjust_mlt_gradt_fraction[0], -1.0);
    assert!(model.aux.mixing.adjust_mlt_gradt_fraction[4] >= 0.0);

    // Construct exact state satisfying all 11 checks.
    model.mixing_type = vec![
        MixingType::MinimumMixing,
        MixingType::OvershootMixing,
        MixingType::OvershootMixing,
        MixingType::ConvectiveMixing,
        MixingType::ConvectiveMixing,
    ];
    let target_pe = 1.0_f64;
    let pe_raw = calc_peclet_number(&model, 1);
    model.conv_vel[1] *= target_pe / pe_raw;
    let blend_frac = (safe_log10(calc_peclet_number(&model, 1)) + 2.0) / 4.0;
    model.grada = vec![0.4; 5];
    model.gradr = vec![0.6; 5];
    model.gradt = vec![
        0.6,
        blend_frac * 0.4 + (1.0 - blend_frac) * 0.6,
        0.4,
        0.4,
        0.4,
    ];
    model.d_mix = vec![1.0e1, 5.0e4, 1.0e10, 1.0e10, 1.0e10];
    extras
        .extras_after_evolve(&mut model)
        .expect("after evolve checks");
    assert_eq!(extras.checks_okay, Some(true));

    // Break one check -> checks_okay becomes false.
    model.gradt[0] = 0.9;
    extras
        .extras_after_evolve(&mut model)
        .expect("after evolve checks fail");
    assert_eq!(extras.checks_okay, Some(false));
}

#[test]
fn make_env_dq_solver_and_controls_gate() {
    // Choose parameters whose root lies strictly inside calc_dq_factor's
    // [1.01, 1.05] bracket (r = 1.042681606728175).
    let dq1 = 1.0e-5;
    let n = 200_usize;
    let r = calc_dq_factor(n, dq1).expect("solve dq_factor");
    let (resid, deriv) = dq_f(r, n, dq1);
    assert!(resid.abs() <= 1.0e-10, "resid={resid}");
    assert!(deriv.is_finite() && deriv != 0.0);

    let mut model = synthetic_model(2, &["h1"]);
    let mut extras = MakeEnvStarExtras::new();
    // x_logical_ctrl[0] == false -> no-op even without case_dir.
    extras
        .extras_controls(&mut model)
        .expect("inactive make_env is no-op");

    // x_logical_ctrl[0] == true without case_dir -> explicit error.
    model.apply_extras_controls_diff("test", |c| {
        c.x_logical_ctrl[0] = true;
    });
    assert!(extras.extras_controls(&mut model).is_err());
}
