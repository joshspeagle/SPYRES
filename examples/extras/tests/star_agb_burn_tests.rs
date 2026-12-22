// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the ten `star_agb_hb` and `star_burn_flame` Rust extras
//! handlers (`#1834`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use spyres_const::MSUN;
use spyres_eos::{
    I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_OPAL_SCVH,
    I_FRAC_PC, I_FRAC_SKYE, NUM_EOS_BASIC_RESULTS,
};
use spyres_examples_extras::star_agb_hb::{
    C13PocketStarExtras, Hb2MStarExtras, LowZStarExtras, RCrBStarExtras,
};
use spyres_examples_extras::star_burn_flame::{
    flame_properties, gamma1_integral, has_ignited, in_eos_blend,
    AdjustNetStarExtras, CarbonKhStarExtras, CburnInwardStarExtras,
    CepheidBlueLoopStarExtras, ConductiveFlameStarExtras, PisnStarExtras,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_star::state::model::StarModel;
use spyres_star::{ExtrasDirective, StarControls, StarExtras, StarJobControls};

const AGB_BURN_KEYS: &[&str] = &[
    "examples_extras::star::R_CrB_star",
    "examples_extras::star::c13_pocket",
    "examples_extras::star::hb_2M",
    "examples_extras::star::low_z",
    "examples_extras::star::5M_cepheid_blue_loop",
    "examples_extras::star::adjust_net",
    "examples_extras::star::carbon_kh",
    "examples_extras::star::cburn_inward",
    "examples_extras::star::conductive_flame",
    "examples_extras::star::pisn",
];

fn unique_temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("spyres_x6c_{tag}_{nanos}_{id}"));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn minimal_model(nz: usize, iso_names: &[&str]) -> StarModel {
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
    model.m = vec![0.5 * MSUN; nz];
    model.q = vec![0.5; nz];
    model.dq = vec![1.0 / 4.0; nz];
    model.dm = vec![0.25 * MSUN; nz];
    model.r = vec![1.0e10; nz];
    model.t = vec![1.0e7; nz];
    model.ln_t_start = vec![spyres_math::log(1.0e7); nz];
    model.lnd_start = vec![spyres_math::log(1.0); nz];
    model.rho = vec![1.0; nz];
    model.peos = vec![1.0e15; nz];
    model.gamma1 = vec![5.0 / 3.0; nz];
    model.energy = vec![1.0e14; nz];
    model.energy_start = vec![1.0e14; nz];
    model.cv = vec![1.0e8; nz];
    model.eps_nuc = vec![0.0; nz];
    model.non_nuc_neu = vec![0.0; nz];
    model.zbar = vec![1.0; nz];
    model.abar = vec![2.0; nz];
    model.eos_res = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; nz];
    model.aux.cv_start = vec![1.0e8; nz];
    model.aux.de_drho_start = vec![0.0; nz];
    model.aux.dxh_lnt = vec![0.0; nz];
    model.aux.dxh_lnd = vec![0.0; nz];
    model.aux.ergs_error = vec![0.0; nz];
    model.aux.step_hist.total_energy_end = 1.0e48;
    model
}

#[test]
fn dispatch_registers_all_ten_agb_and_burn_handlers() {
    for &key in AGB_BURN_KEYS {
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
fn low_z_and_adjust_net_report_headers_and_species() {
    let mut model = minimal_model(2, &["h1", "he4", "c12"]);
    model.apply_extras_controls_diff("test:low_z", |c| {
        c.mixing_length_alpha = 1.82;
        c.x_integer_ctrl = vec![2];
    });
    let low_z = LowZStarExtras::new();
    assert_eq!(
        low_z.extra_history_header_items(&model).expect("hist"),
        vec![(String::from("mixing_length_alpha"), 1.82)]
    );
    assert_eq!(
        low_z.extra_profile_header_items(&model).expect("prof"),
        vec![(String::from("mixing_length_alpha"), 1.82)]
    );

    let mut adj = AdjustNetStarExtras::new();
    adj.extras_after_evolve(&mut model).expect("adjust_net");
    assert_eq!(adj.testhub_extras.get("num_isos"), Some(&3.0));
}

#[test]
fn r_crb_star_writes_inlist_nzhi_and_requires_case_dir() {
    let mut model = minimal_model(4, &["he4"]);
    model.t = vec![1.0e6, 5.0e7, 2.0e8, 3.0e8];
    model.apply_extras_controls_diff("test:rcrb", |c| {
        c.x_logical_ctrl = vec![true];
    });

    let mut handler = RCrBStarExtras::new();
    assert!(handler
        .extras_after_evolve(&mut model)
        .expect_err("missing case_dir must fail")
        .to_string()
        .contains("set_staged_case_dir"));

    let dir = unique_temp_dir("rcrb");
    handler.set_staged_case_dir(&dir);
    handler.extras_after_evolve(&mut model).expect("write");
    assert_eq!(handler.saved_nzhi, Some(3));
    let txt = fs::read_to_string(dir.join("inlist_nzhi")).expect("read");
    assert_eq!(txt, " &star_job\n  set_nzhi =    3\n /\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c13_pocket_photo_round_trip_and_part4_metrics() {
    let mut model = minimal_model(3, &["h1", "he4", "c12", "c13"]);
    model.apply_extras_controls_diff("test:c13", |c| {
        c.x_integer_ctrl = vec![2];
    });
    let mut src = C13PocketStarExtras::new();
    src.mcore_at_tp = 0.61;
    src.age_at_tp = 1.0e8;
    src.mcore_min_after_tp = 0.59;
    src.mcore_1tp = 0.58;
    src.age_1tp = 9.0e7;
    src.tp_count = 3;
    src.in_lhe_peak = true;
    src.mcore_2tp_with_3dup = 0.60;
    src.age_2tp_with_3dup = 9.5e7;
    src.tp_with_3dup = 1;

    let recs = src.other_photo_write(&model).expect("write part 2");
    let mut dst = C13PocketStarExtras::new();
    dst.other_photo_read(&mut model, &recs)
        .expect("read part 2");
    assert_eq!(dst.tp_count, 3);
    assert!(dst.in_lhe_peak);
    assert_eq!(dst.tp_with_3dup, 1);
    assert!((dst.mcore_2tp_with_3dup - 0.60).abs() < 1.0e-15);

    // Part 4 metrics & tolerance check.
    model.apply_extras_controls_diff("test:c13_p4", |c| {
        c.x_integer_ctrl = vec![4];
        c.x_ctrl = vec![0.02, 0.625, 0.25, 0.0];
    });
    model.dq = vec![0.25, 0.25, 0.5];
    model.q = vec![0.75, 0.5, 0.0];
    model.xa = vec![
        0.7, 0.28, 0.01, 0.0, // zone 0 (surface)
        0.7, 0.27, 0.01, 0.02, // zone 1 (c13 peak)
        0.7, 0.29, 0.01, 0.0, // zone 2
    ];
    let mut p4 = C13PocketStarExtras::new();
    p4.extras_startup(&mut model, false).expect("p4 startup");
    p4.extras_after_evolve(&mut model).expect("p4 after");
    assert_eq!(p4.within_tolerance, Some(true));
    assert!((p4.testhub_extras["max_c13"] - 0.02).abs() < 1.0e-15);
}

#[test]
fn hb_2m_photo_round_trip_and_profile_column() {
    let mut model = minimal_model(2, &["h1", "he4"]);
    model.zbar = vec![1.0, 2.0];
    model.abar = vec![2.0, 4.0];
    model.apply_extras_controls_diff("test:hb", |c| {
        c.x_integer_ctrl = vec![3];
        c.x_ctrl = vec![0.1, 0.5];
    });
    let mut handler = Hb2MStarExtras::new();
    handler.extras_startup(&mut model, false).expect("startup");
    let cols = handler.extra_profile_columns(&model).expect("zbar/abar");
    assert_eq!(cols[0].0, "zbar_div_abar");
    assert_eq!(cols[0].1, vec![0.5, 0.5]);

    let recs = handler.other_photo_write(&model).expect("write");
    let mut restored = Hb2MStarExtras::new();
    restored.other_photo_read(&mut model, &recs).expect("read");
    assert!((restored.mass_conv_core_y050() - (-1.0)).abs() < 1.0e-15);
    assert_eq!(
        restored.extra_history_columns(&model).expect("hist"),
        vec![(String::from("mass_conv_core_y050"), -1.0)]
    );
}

#[test]
fn cepheid_blue_loop_tracks_crossings_and_guards_extra_info() {
    let mut model = minimal_model(2, &["h1"]);
    model.teff = 1.0e4; // log_t = 4.0
    model.lum = vec![1.0e3, 1.0e3];
    model.apply_extras_controls_diff("test:cep", |c| {
        // x_ctrl(1)=unused; blue edge constant log_t=3.8, red edge log_t=3.6
        c.x_ctrl = vec![0.0, 3.8, 2.0, 3.8, 4.0, 3.6, 4.0, 3.6, 2.0];
    });
    let mut handler = CepheidBlueLoopStarExtras::new();
    assert!(handler.supports_photo_xtra());
    assert!(handler.extra_info(&model).is_err());
    assert_eq!(
        handler.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(handler.extra_info(&model).expect("iwork").0, vec![1, 1]);

    // Move cooler than blue edge -> terminates.
    model.teff = spyres_math::pow(10.0, 3.7);
    assert_eq!(
        handler.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::new())
    );
}

#[test]
fn cburn_inward_photo_round_trip_and_ignition_check() {
    let mut model = minimal_model(2, &["he4", "ne20", "na23", "mg24"]);
    model.apply_extras_controls_diff("test:cburn", |c| {
        c.x_integer_ctrl = vec![2];
    });
    let handler = CburnInwardStarExtras::new();
    let recs = handler.other_photo_write(&model).expect("write");
    let mut restored = CburnInwardStarExtras::new();
    restored.other_photo_read(&mut model, &recs).expect("read");
    assert_eq!(
        restored.extra_history_columns(&model).expect("hist").len(),
        4
    );
    // No CO core on minimal model -> not ignited.
    assert!(!has_ignited(&model, 0).expect("has_ignited"));
}

#[test]
fn cburn_inward_finish_step_terminates_at_half_ignition_mass() {
    let iso_names = ["he4", "c12", "o16", "ne20", "na23", "mg24"];
    let mut model = minimal_model(2, &iso_names);
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    model.chem_id = iso_names
        .iter()
        .map(|name| {
            catalog
                .get_nuclide_index(name)
                .expect("builtin nuclide index")
        })
        .collect();
    model.apply_extras_controls_diff("test:cburn_term", |c| {
        c.x_integer_ctrl = vec![2];
    });
    // Zone 0 sets co_core_mass = 1.0 Msun; zone 1 satisfies ignition criteria.
    model.m = vec![MSUN, 0.8 * MSUN];
    model.q = vec![1.0, 0.8];
    model.xa = vec![
        // zone 0 (CO core boundary)
        0.0, 0.5, 0.5, 0.0, 0.0, 0.0,
        // zone 1 (ne20 > na23 > mg24, he4 = 0)
        0.0, 0.0, 0.0, 0.6, 0.3, 0.1,
    ];
    model.eps_nuc = vec![0.0, 1.0e5];
    model.non_nuc_neu = vec![0.0, 0.0];

    let mut handler = CburnInwardStarExtras::new();
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );

    // Flame moves below 0.5 * ign_mass (0.3 < 0.4 Msun) -> terminates with slot.
    model.m[1] = 0.3 * MSUN;
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(String::from("extras_finish_step"))
    );
}

#[test]
fn conductive_flame_surface_hook_and_front_properties() {
    let mut model = minimal_model(5, &["c12", "o16", "ne20"]);
    model.eps_nuc = vec![0.0, 5.0, 100.0, 20.0, 0.0];
    model.r = vec![50.0, 40.0, 30.0, 20.0, 10.0];
    model.apply_extras_controls_diff("test:cf", |c| {
        c.x_ctrl = vec![1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 1.0, 20.0];
    });
    let (pos, width) = flame_properties(&model.eps_nuc, &model.r);
    assert_eq!(pos, 30.0);
    assert_eq!(width, 30.0);

    let mut handler = ConductiveFlameStarExtras::new();
    let hook = handler
        .other_surface_pt_handle()
        .expect("surface pt handle present");
    let recs_in = {
        let mut b = Vec::new();
        b.extend_from_slice(&20.5_f64.to_le_bytes());
        b.extend_from_slice(&18.25_f64.to_le_bytes());
        b.extend_from_slice(&15.0_f64.to_le_bytes());
        b.extend_from_slice(&1.0_f64.to_le_bytes());
        vec![b]
    };
    handler
        .other_photo_read(&mut model, &recs_in)
        .expect("photo read");
    let surf = hook.eval(&model, true).expect("hook eval");
    assert_eq!(surf.ln_p, 20.5);
    assert_eq!(surf.ln_t, 18.25);
    assert_eq!(surf.dlnp_dl, 0.0);
    assert_eq!(
        handler
            .extra_history_header_items(&model)
            .expect("headers")
            .len(),
        5
    );
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(String::from("flame reached halfway point"))
    );
}

#[test]
fn carbon_kh_tracks_blend_and_energy_residuals() {
    let mut model = minimal_model(2, &["c12"]);
    model.dt = 10.0;
    model.eos_res[0][I_FRAC_HELM] = 0.6;
    model.eos_res[0][I_FRAC_FREE_EOS] = 0.4;
    model.eos_res[0][I_FRAC_OPAL_SCVH] = 0.0;
    model.eos_res[0][I_FRAC_SKYE] = 0.0;
    model.eos_res[0][I_FRAC_PC] = 0.0;
    model.eos_res[0][I_FRAC_CMS] = 0.0;
    model.eos_res[0][I_DE_DRHO] = 0.0;
    model.eos_res[1][I_FRAC_HELM] = 1.0;
    model.aux.ergs_error = vec![1.0, 2.0];
    model.energy = vec![10.0, 10.0];
    model.energy_start = vec![9.0, 10.0];
    assert!(in_eos_blend(&model, 0));
    assert!(!in_eos_blend(&model, 1));

    let mut handler = CarbonKhStarExtras::new();
    handler.extras_startup(&mut model, false).expect("startup");
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    let hist = handler.extra_history_columns(&model).expect("hist");
    assert_eq!(hist.len(), 6);
    assert!((hist[0].1 - 3.0 / 1.0e48).abs() < 1.0e-60);
    let prof = handler.extra_profile_columns(&model).expect("prof");
    assert_eq!(prof.len(), 4);
    assert_eq!(prof[0].0, "eos_frac_HELM");
    assert_eq!(prof[2].1, vec![10.0, 0.0]);

    let recs = handler.other_photo_write(&model).expect("write");
    let mut restored = CarbonKhStarExtras::new();
    restored.other_photo_read(&mut model, &recs).expect("read");
    assert_eq!(restored.extra_history_columns(&model).expect("hist"), hist);
}

#[test]
fn pisn_computes_gamma1_integral_and_guards_remove_surface() {
    let mut model = minimal_model(2, &["o16"]);
    model.gamma1 = vec![1.2, 1.2];
    model.apply_extras_controls_diff("test:pisn", |c| {
        c.x_integer_ctrl = vec![7];
    });
    let expected = 1.2 - (4.0 / 3.0);
    assert!((gamma1_integral(&model) - expected).abs() < 1.0e-14);

    let mut handler = PisnStarExtras::new();
    handler.extras_startup(&mut model, false).expect("startup");
    model.aux.total_energy = 1.0e49;
    assert_eq!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(String::from("Star is unbound"))
    );
    handler.extras_after_evolve(&mut model).expect("after");
    assert!(
        (handler.testhub_extras["gamma1_cntr_pulse_start"] - expected).abs()
            < 1.0e-14
    );

    model.apply_extras_controls_diff("test:pisn_rs", |c| {
        c.use_other_remove_surface = true;
    });
    assert!(handler.extras_controls(&mut model).is_err());
}
