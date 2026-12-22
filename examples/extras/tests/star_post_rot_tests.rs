// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the ten `star_post_checks` and `star_rot_mix_checks` Rust
//! extras handlers (`#1834`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use spyres_const::{MixingType, AMU, LN10, L_SUN, MSUN, QE};
use spyres_examples_extras::star_post_checks::{
    ConvCoreCpmStarExtras, HighRotDarkeningStarExtras, HotCoolWindStarExtras,
    SemiconvectionStarExtras, WdDiffusionStarExtras,
};
use spyres_examples_extras::star_rot_mix_checks::{
    compute_op_mono_factors, DiffusionSmoothnessStarExtras,
    Dynamo15MStarExtras, HighRotation20MZ2m2StarExtras,
    RadiativeLevitationStarExtras, Thermohaline1MStarExtras,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_star::micro::other_hooks::SetOpMonoFactorsArgs;
use spyres_star::{
    ExtrasDirective, StarControls, StarExtras, StarJobControls, StarModel,
};

const POST_ROT_KEYS: &[&str] = &[
    "examples_extras::star::conv_core_cpm",
    "examples_extras::star::high_rot_darkening",
    "examples_extras::star::hot_cool_wind",
    "examples_extras::star::semiconvection",
    "examples_extras::star::wd_diffusion",
    "examples_extras::star::15M_dynamo",
    "examples_extras::star::1M_thermohaline",
    "examples_extras::star::20M_z2m2_high_rotation",
    "examples_extras::star::diffusion_smoothness",
    "examples_extras::star::radiative_levitation",
];

fn unique_temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("spyres_x6f_{tag}_{nanos}_{id}"));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn base_model(nz: usize, iso_names: &[&str]) -> StarModel {
    let ns = iso_names.len();
    let chem_id: Vec<usize> = (1..=ns).collect();
    let mut model = StarModel::new(
        nz,
        chem_id,
        StarJobControls::default(),
        StarControls::default(),
    );
    model.iso_names = iso_names.iter().map(|&s| String::from(s)).collect();
    model.xa = vec![0.0_f64; nz * ns];
    model.mstar = MSUN;
    model.xmstar = MSUN;
    model.m = vec![MSUN; nz];
    model.dq = vec![0.25; nz];
    model.dm_bar = vec![0.25 * MSUN; nz];
    model.r = vec![1.0e11; nz];
    model.lum = vec![1.0; nz];
    model.ln_t = vec![7.2 * LN10; nz];
    model.lnd = vec![1.77 * LN10; nz];
    model.omega = vec![1.0e-5; nz];
    model.j_rot = vec![1.0e15; nz];
    model.zbar = vec![1.0; nz];
    model.abar = vec![2.0; nz];
    model.mixing_type = vec![MixingType::NoMixing; nz];
    model.aux.e_field = vec![0.0; nz];
    model.aux.g_field_element_diffusion = vec![1.0; nz];
    model.aux.w_div_wc = vec![0.5; nz];
    model.aux.brunt_n2_composition_term = vec![1.0; nz];
    model
}

#[test]
fn dispatch_registers_all_ten_post_and_rot_handlers() {
    for &key in POST_ROT_KEYS {
        assert!(
            LINKED_STAR_HANDLERS.contains(&key),
            "missing '{key}' in LINKED_STAR_HANDLERS"
        );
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
            "expected '{key}' to dispatch cleanly"
        );
    }
}

#[test]
fn hot_cool_wind_and_conv_core_cpm_evaluate_bounds() {
    let mut model = base_model(2, &["h1"]);
    model.mstar = 6.75 * MSUN;
    model.lum = vec![1.0e4 * L_SUN, 1.0e4 * L_SUN];
    model.apply_extras_controls_diff("test:hcw", |c| {
        c.log_l_upper_limit = Some(3.5);
        c.x_ctrl = vec![0.0, 0.5];
    });

    let mut hcw = HotCoolWindStarExtras::new();
    hcw.extras_after_evolve(&mut model).expect("hcw");
    assert_eq!(hcw.within_tolerance, Some(true));

    let mut cpm = ConvCoreCpmStarExtras::new();
    cpm.extras_after_evolve(&mut model).expect("cpm");
    assert_eq!(cpm.within_tolerance, Some(true));
}

#[test]
fn wd_diffusion_checks_teff_and_core_eemg() {
    let mut model = base_model(3, &["he4"]);
    model.m = vec![0.8 * MSUN, 0.4 * MSUN, 0.1 * MSUN];
    model.teff = 1.0e4;
    model.apply_extras_controls_diff("test:wd", |c| {
        c.teff_lower_limit = Some(1.2e4);
    });
    model.aux.g_field_element_diffusion = vec![1.0e8, 1.0e8, 1.0e8];
    model.aux.e_field = vec![0.0, 2.0 * AMU * 1.0e8 / QE, 0.0];

    let mut handler = WdDiffusionStarExtras::new();
    handler.extras_after_evolve(&mut model).expect("wd ok");
    assert_eq!(handler.within_tolerance, Some(true));
    assert!((handler.core_eemg.expect("eemg") - 2.0).abs() < 1.0e-12);

    model.teff = 1.5e4;
    assert!(handler.extras_after_evolve(&mut model).is_err());
}

#[test]
fn high_rot_darkening_and_20m_profile_column() {
    let mut model = base_model(2, &["h1"]);
    model.aux.surf_avg_rot.w_div_w_crit = 0.85;
    model.aux.w_div_wc = vec![0.91, 0.40];
    let mut hrd = HighRotDarkeningStarExtras::new();
    assert_eq!(
        hrd.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(hrd.last_w_div_w_crit_avg_surf, Some(0.85));
    assert_eq!(hrd.last_w_div_w_crit_roche_surf, Some(0.91));

    let pre_ms = StarModel::new(
        2,
        vec![1],
        StarJobControls {
            create_pre_ms_model: true,
            ..StarJobControls::default()
        },
        (*model.controls).clone(),
    );
    let mut pre_ms = pre_ms;
    let mut hrd2 = HighRotDarkeningStarExtras::new();
    assert_eq!(
        hrd2.extras_finish_step(&mut pre_ms),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(hrd2.last_w_div_w_crit_avg_surf, None);

    let hi_rot = HighRotation20MZ2m2StarExtras::new();
    let cols = hi_rot.extra_profile_columns(&model).expect("zbar_div_abar");
    assert_eq!(cols[0].0, "zbar_div_abar");
    assert_eq!(cols[0].1, vec![0.5, 0.5]);
}

#[test]
fn semiconvection_checks_mixing_types_and_averages() {
    let mut model = base_model(3, &["h1"]);
    model.m = vec![0.15 * MSUN, 0.14 * MSUN, 0.13 * MSUN];
    model.mixing_type = vec![
        MixingType::NoMixing,
        MixingType::SemiconvectiveMixing,
        MixingType::ConvectiveMixing,
    ];
    let mut handler = SemiconvectionStarExtras::new();
    handler.extras_after_evolve(&mut model).expect("semi ok");
    assert_eq!(handler.checks_okay, Some(true));

    model.mixing_type[1] = MixingType::NoMixing;
    handler.extras_after_evolve(&mut model).expect("semi fail");
    assert_eq!(handler.checks_okay, Some(false));
}

#[test]
fn dynamo_15m_and_thermohaline_1m_run_all_checks() {
    let mut model = base_model(4, &["h1"]);
    model.mstar = 13.5 * MSUN;
    model.m = vec![5.0 * MSUN, 3.5 * MSUN, 3.2 * MSUN, 2.0 * MSUN];
    model.apply_extras_controls_diff("test:dyn", |c| {
        c.x_logical_ctrl = vec![false];
        c.rotation_flag = true;
    });
    let mut dyn15 = Dynamo15MStarExtras::new();
    dyn15.extras_after_evolve(&mut model).expect("disabled");
    assert_eq!(dyn15.checks_okay, None);

    model.apply_extras_controls_diff("test:dyn_on", |c| {
        c.x_logical_ctrl = vec![true];
    });
    dyn15.extras_after_evolve(&mut model).expect("enabled");
    assert_eq!(dyn15.checks_okay, Some(false));
    assert_ne!(dyn15.failed_checks, Vec::<String>::new());

    let mut th = Thermohaline1MStarExtras::new();
    th.extras_after_evolve(&mut model).expect("thermohaline");
    assert_eq!(th.checks_okay, Some(false));
    assert_ne!(th.failed_checks, Vec::<String>::new());

    // `center_omega` uses `center_value` over `center_avg_value_dq` (not only
    // `omega[nz - 1]`), matching `star/private/report.f90:192-199`.
    model.apply_extras_controls_diff("test:center_omega", |c| {
        c.output.center_avg_value_dq = 0.5;
    });
    model.dq = vec![0.25, 0.25, 0.25, 0.25];
    model.omega = vec![1.0e-5, 1.0e-5, 1.0e-1, 1.0e-3];
    // dq-avg over bottom 2 cells is ~0.0505 (outside [-4, -2] and [-6, -2]),
    // whereas `omega[nz - 1]` alone is 1e-3 (log10 = -3, inside both).
    th.extras_after_evolve(&mut model)
        .expect("thermohaline avg omega");
    assert!(th.failed_checks.contains(&String::from("log center_omega")));
    dyn15
        .extras_after_evolve(&mut model)
        .expect("dynamo avg omega");
    assert!(dyn15
        .failed_checks
        .contains(&String::from("log center_omega")));
}

#[test]
fn diffusion_smoothness_checks_inner_150_zones() {
    let mut model = base_model(160, &["h1"]);
    model.apply_extras_controls_diff("test:ds", |c| {
        c.x_integer_ctrl = vec![1];
    });
    let mut handler = DiffusionSmoothnessStarExtras::new();
    handler.extras_after_evolve(&mut model).expect("smooth");
    assert_eq!(handler.smooth_enough, Some(true));
    assert!(handler.avg_d2n2.expect("avg") < 1.0e-12);

    let mut short = base_model(20, &["h1"]);
    short.apply_extras_controls_diff("test:ds_short", |c| {
        c.x_integer_ctrl = vec![1];
    });
    assert!(handler.extras_after_evolve(&mut short).is_err());

    let mut exact = base_model(150, &["h1"]);
    exact.apply_extras_controls_diff("test:ds_exact", |c| {
        c.x_integer_ctrl = vec![1];
    });
    assert!(handler.extras_after_evolve(&mut exact).is_err());
}

#[test]
fn radiative_levitation_op_mono_and_after_evolve_checks() {
    let names = ["h1", "fe56", "ni58"];
    let chem_id = [1, 2, 3];
    let args = SetOpMonoFactorsArgs {
        chem_id: &chem_id,
        names: &names,
        x_ctrl: &[3.5],
    };
    assert_eq!(
        compute_op_mono_factors(&args).expect("factors"),
        vec![1.0, 3.5, 1.0]
    );

    let dir = unique_temp_dir("radlev");
    fs::write(dir.join("a06.140"), b"stub").expect("write a06.140");
    let mut model = base_model(2, &names);
    model.dq = vec![1.0e-9, 0.5];
    model.mixing_type =
        vec![MixingType::NoMixing, MixingType::ConvectiveMixing];
    model.xa = vec![0.9, 0.03, 0.01, 0.9, 0.03, 0.01];
    model.star_age = 1.0e8;
    model.apply_extras_controls_diff("test:radlev", |c| {
        c.x_ctrl = vec![3.5];
        c.max_age = 1.0e7;
        c.op_mono.op_mono_data_path = dir.to_string_lossy().into_owned();
    });

    let mut handler = RadiativeLevitationStarExtras::new();
    handler.extras_controls(&mut model).expect("controls ok");
    assert!(model.aux.set_op_mono_factors.is_some());
    handler.extras_after_evolve(&mut model).expect("after ok");
    assert_eq!(handler.levitation_ok, Some(true));
    assert_eq!(
        handler.outcome.as_deref(),
        Some("found expected effects of radiative levitation")
    );

    // Dominant fe56 + ni58 region fails the check with expected outcome.
    model.xa = vec![0.1, 0.5, 0.4, 0.9, 0.03, 0.01];
    handler.extras_after_evolve(&mut model).expect("after dom");
    assert_eq!(handler.levitation_ok, Some(false));
    assert_eq!(
        handler.outcome.as_deref(),
        Some("a region dominated by fe56/ni58 has formed")
    );

    let _ = fs::remove_dir_all(&dir);
}
