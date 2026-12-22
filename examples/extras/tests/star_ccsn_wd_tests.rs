// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and failure-path tests for the 11 core-collapse, `ccsn_IIp`, `ppisn`,
//! and white-dwarf `StarExtras` handlers in `examples/extras/` (`#1834`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_const::{DAYYER, LN10, L_SUN, M_SUN, RSUN, SECYER};
use spyres_examples_extras::star_ccsn_iip::{
    compute_adjusted_v_center, enable_magnetar, fortran_1pe,
    read_inlist_stella_into, set_nico_mass_arrays, write_stella_files,
    CcsnIIpExtras, StellaParams,
};
use spyres_examples_extras::star_core_collapse::{
    compute_alpha_mlt_vector, CoreCollapseFeInfallExtras,
    MakePreCcsn13bvnExtras, SplitBurnBigNetExtras,
};
use spyres_examples_extras::star_ppisn::{
    compute_gamma1_integral, eval_roche_fp_ft, PpisnExtras,
};
use spyres_examples_extras::star_wd_hooks::{
    center_avg_x, make_co_wd_envelope_cut_cell, MakeCoWdExtras,
    MakeONeWdExtras, WdAccSmallDmExtras, WdAicExtras,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_math::log;
use spyres_star::controls::read_controls::ControlsNamelist;
use spyres_star::inlist::parser::SectionControls;
use spyres_star::micro::other_hooks::OtherKapGetArgs;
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
            std::env::temp_dir().join(format!("spyres_x6d_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn dispatch_req(handler: &str) -> ExtrasDispatchRequest<'_> {
    ExtrasDispatchRequest {
        config_path: "spyres.toml",
        table_name: "[extras]",
        language: "rust",
        handler: Some(handler),
        status: Some("active"),
        fortran_source: None,
        detected_hooks: &[],
        stub_path: None,
    }
}

#[allow(clippy::cast_precision_loss)]
fn base_model(nz: usize, iso_names: &[&str]) -> StarModel {
    let controls = StarControls {
        x_ctrl: vec![0.0; 100],
        x_integer_ctrl: vec![0; 10],
        x_logical_ctrl: vec![false; 40],
        x_character_ctrl: vec![String::new(); 10],
        zbase: 0.0142,
        ..StarControls::default()
    };
    let chem_id: Vec<usize> = (1..=iso_names.len()).collect();
    let mut model =
        StarModel::new(nz, chem_id, StarJobControls::default(), controls);
    model.iso_names = iso_names.iter().map(|s| (*s).to_owned()).collect();
    model.species = iso_names.len();
    model.mstar = 10.0 * M_SUN;
    model.m_center = 1.4 * M_SUN;
    model.r_center = 1.0e8;
    model.dm = vec![1.0 * M_SUN; nz];
    model.dm_bar = vec![1.0 * M_SUN; nz];
    model.dq = vec![1.0 / nz as f64; nz];
    model.q = (0..nz).map(|k| 1.0 - (k as f64) / (nz as f64)).collect();
    model.m = (0..nz)
        .map(|k| (10.0 - (k as f64) * 8.0 / (nz.max(1) as f64)) * M_SUN)
        .collect();
    model.r = (0..nz)
        .map(|k| (100.0 - (k as f64) * 90.0 / (nz.max(1) as f64)) * RSUN)
        .collect();
    model.cgrav = vec![6.674_30e-8; nz];
    model.rho = vec![1.0e-3; nz];
    model.lnd = model.rho.iter().map(|&r| log(r)).collect();
    model.t = vec![1.0e6; nz];
    model.ln_t = model.t.iter().map(|&t| log(t)).collect();
    model.lum = vec![1.0e5 * L_SUN; nz];
    model.pgas = vec![1.0e10; nz];
    model.prad = vec![1.0e9; nz];
    model.gamma1 = vec![1.4; nz];
    model.csound = vec![1.0e7; nz];
    model.energy = vec![1.0e13; nz];
    model.entropy = vec![10.0; nz];
    model.mu = vec![1.0; nz];
    model.mlt_vc = vec![1.0e4; nz];
    model.zbar = vec![1.0; nz];
    model.abar = vec![2.0; nz];
    model.tau = vec![1.0; nz];
    model.opacity = vec![0.4; nz];
    model.teff = 1.0e4;
    model.xa = vec![0.0; nz * iso_names.len()];
    model.net_iso = (0..100).map(|_| None).collect();
    // Match `StarModel::new`: 1-based `chem_id` maps directly to 0-based `j`.
    for (j, _) in iso_names.iter().enumerate() {
        if j < model.chem_id.len() {
            let cid = model.chem_id[j];
            if cid < model.net_iso.len() {
                model.net_iso[cid] = Some(j);
            }
        } else {
            let cid = j + 1;
            model.chem_id.push(cid);
            if cid < model.net_iso.len() {
                model.net_iso[cid] = Some(j);
            }
        }
    }
    model
}

fn set_species(model: &mut StarModel, iso: &str, vals: &[f64]) {
    let j = model
        .iso_names
        .iter()
        .position(|n| n == iso)
        .expect("iso present");
    let sp = model.species;
    for (k, &v) in vals.iter().enumerate() {
        model.xa[k * sp + j] = v;
    }
}

#[test]
fn dispatch_registers_all_eleven_new_handlers() {
    let keys = [
        "examples_extras::star::12M_pre_ms_to_core_collapse",
        "examples_extras::star::20M_pre_ms_to_core_collapse",
        "examples_extras::star::ccsn_IIp",
        "examples_extras::star::make_co_wd",
        "examples_extras::star::make_o_ne_wd",
        "examples_extras::star::make_pre_ccsn_13bvn",
        "examples_extras::star::ppisn",
        "examples_extras::star::split_burn_big_net",
        "examples_extras::star::wd_acc_small_dm",
        "examples_extras::star::wd_aic",
        "examples_extras::star::zams_to_cc_80",
    ];
    for key in keys {
        assert!(
            LINKED_STAR_HANDLERS.contains(&key),
            "missing '{key}' in LINKED_STAR_HANDLERS"
        );
        assert!(dispatch_star_handler(&dispatch_req(key)).is_ok());
    }
}

#[test]
fn core_collapse_handlers_cover_alpha_mlt_infall_split_burn_and_13bvn() {
    let mut model = base_model(4, &["h1", "he4"]);
    set_species(&mut model, "h1", &[0.7, 0.4, 0.05, 0.0]);
    assert!(compute_alpha_mlt_vector(&model).is_none());
    model.apply_extras_controls_diff("test:cc", |c| {
        c.use_other_alpha_mlt = true;
        c.x_ctrl[20] = 2.0;
        c.x_ctrl[21] = 1.5;
        c.x_ctrl[22] = 0.5;
        c.x_ctrl[23] = 0.1;
    });
    let alpha = compute_alpha_mlt_vector(&model).expect("alpha vector");
    assert_eq!(alpha.len(), 4);
    assert!((alpha[0] - 2.0).abs() < 1.0e-12);
    assert!((alpha[3] - 1.5).abs() < 1.0e-12);

    let mut h12 = CoreCollapseFeInfallExtras::pre_ms_12m();
    let mut h20 = CoreCollapseFeInfallExtras::pre_ms_20m();
    model.apply_extras_controls_diff("test:cc", |c| {
        c.x_integer_ctrl[0] = 6;
        c.fe_core_infall_limit = 1.0e8;
    });
    assert_eq!(
        h12.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(h12.within_tolerance, None);
    assert_eq!(
        h20.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(h20.within_tolerance, None);

    let mut split = SplitBurnBigNetExtras::new();
    model.apply_extras_controls_diff("test:split", |c| {
        c.x_integer_ctrl[0] = 1;
    });
    model.aux.burn_num_iters = vec![2, 5, 3, 4];
    split.extras_after_evolve(&mut model).expect("split after");
    assert_eq!(
        split.testhub_extras,
        vec![(String::from("total_burn_solver_steps"), 14.0)]
    );

    let mut pre = MakePreCcsn13bvnExtras::new();
    model.aux.dvdt_drag = vec![1.0, 2.0, 3.0, 4.0];
    model.aux.fdotv_drag_energy = vec![10.0, 20.0, 30.0, 40.0];
    model.apply_extras_controls_diff("test:13bvn", |c| {
        c.v_flag = true;
        c.drag_coefficient = 1.0;
        c.min_q_for_drag = 0.5;
        c.x_logical_ctrl[0] = true;
        c.star_species_mass_min_limit = 1.0e-3;
    });
    model.aux.step_hist.he_core_mass = 4.0;
    let h13 = pre.extra_history_columns(&model).expect("13bvn hist");
    assert_eq!(h13[0].0, "log_total_drag_energy");
    assert!(h13[0].1.is_finite());
    let p13 = pre.extra_profile_columns(&model).expect("13bvn prof");
    assert_eq!(p13.len(), 3);
    assert_eq!(p13[0].0, "zbar_div_abar");
    assert_eq!(p13[1].1, vec![1.0, 2.0, 3.0, 4.0]);

    let before_writes = model.controls.write_log().events().len();
    assert_eq!(
        pre.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert!((model.controls.mass_change - (-1.0e-3)).abs() < 1.0e-15);
    assert!(model.controls.write_log().events().len() > before_writes);
}

#[test]
#[allow(clippy::too_many_lines)]
fn wd_hooks_cover_acc_aic_one_and_co_wd() {
    let mut model = base_model(4, &["h1", "he4", "mg24", "na24", "ne20"]);
    set_species(&mut model, "h1", &[0.7, 0.7, 0.0, 0.0]);
    model.apply_extras_controls_diff("test:wd_acc", |c| {
        c.accretion_h1 = 0.7;
    });
    let mut acc = WdAccSmallDmExtras::new();
    acc.extras_startup(&mut model, false)
        .expect("wd_acc startup");
    let recs = acc.other_photo_write(&model).expect("photo write");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].len(), 16);
    let mut acc_rt = WdAccSmallDmExtras::new();
    acc_rt
        .other_photo_read(&mut model, &recs)
        .expect("photo read");
    acc_rt
        .extras_startup(&mut model, true)
        .expect("wd_acc restart");
    let err = acc_rt
        .check_initial_accretion_ok(&model.dm, &[0.7, 0.7, 0.0, 0.0], 1.0)
        .expect_err("0.5% mismatch must fail");
    assert!(err.to_string().contains("check_initial_accretion_ok"));
    assert!(acc.check_accretion_profile_ok(
        &model.dm,
        &[0.7, 0.7, 0.0, 0.0],
        1.0
    ));

    let avg =
        center_avg_x(&[0.25, 0.25, 0.25, 0.25], &[0.0, 0.0, 0.2, 0.6], 0.4);
    assert!((avg - (0.6 * 0.25 + 0.2 * 0.15) / 0.4).abs() < 1.0e-15);

    let mut aic = WdAicExtras::new();
    model.apply_extras_controls_diff("test:aic", |c| {
        c.x_integer_ctrl[0] = 1;
        c.output.center_avg_value_dq = 0.25;
    });
    set_species(&mut model, "mg24", &[0.0, 0.0, 0.0, 0.05]);
    set_species(&mut model, "na24", &[0.0, 0.0, 0.0, 0.0]);
    set_species(&mut model, "ne20", &[0.0, 0.0, 0.0, 0.44]);
    model.lnd[3] = 9.8 * LN10;
    model.ln_t[3] = 8.5 * LN10;
    assert!(matches!(
        aic.extras_check_model(&mut model),
        ExtrasDirective::Terminate(msg) if msg.contains("A=24")
    ));
    model.lnd[3] = 9.2 * LN10;
    model.ln_t[3] = 8.9 * LN10;
    assert!(matches!(
        aic.extras_check_model(&mut model),
        ExtrasDirective::Terminate(msg) if msg.contains("FAIL: A=20")
    ));
    set_species(&mut model, "ne20", &[0.0, 0.0, 0.0, 0.30]);
    assert!(matches!(
        aic.extras_check_model(&mut model),
        ExtrasDirective::Terminate(msg) if msg.contains("PASS: A=20")
    ));
    set_species(&mut model, "mg24", &[0.0, 0.0, 0.0, 0.0]);
    model.ln_t[3] = 8.5 * LN10;
    model.lnd[3] = 10.1 * LN10;
    assert!(matches!(
        aic.extras_check_model(&mut model),
        ExtrasDirective::Terminate(msg) if msg.contains("FAIL: electron captures")
    ));

    let mut one_wd = MakeONeWdExtras::new();
    model.apply_extras_controls_diff("test:one", |c| {
        c.x_integer_ctrl[0] = 2;
        c.x_ctrl[0] = 1.0e6;
        c.x_ctrl[1] = 1.0e3;
        c.x_ctrl[2] = 5.0;
    });
    assert!(matches!(
        one_wd.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(_)
    ));

    let mut co_wd = MakeCoWdExtras::new();
    model.apply_extras_controls_diff("test:co", |c| {
        c.x_integer_ctrl[0] = 3;
        c.do_element_diffusion = false;
    });
    let before = model.controls.write_log().events().len();
    co_wd.extras_startup(&mut model, false).expect("co startup");
    assert!(model.controls.do_element_diffusion);
    assert!(model.controls.write_log().events().len() > before);
    model.aux.eps_nuc_categories = vec![[0.0; 24]; model.nz];
    model.aux.eps_nuc_categories[0][16] = 2.0e4 * L_SUN / model.dm[0];
    assert_eq!(
        co_wd.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::from("extras_check_model"))
    );

    assert_eq!(
        make_co_wd_envelope_cut_cell(
            &[0.7, 0.6, 0.0, 0.0],
            &[4.0 * M_SUN, 3.0 * M_SUN, 2.0 * M_SUN, 1.0 * M_SUN],
            4,
            0.1,
            0.5
        )
        .expect("cut cell"),
        Some(1)
    );
    let err = make_co_wd_envelope_cut_cell(
        &[0.0, 0.0],
        &[2.0 * M_SUN, 1.0 * M_SUN],
        2,
        0.1,
        0.5,
    )
    .expect_err("unset bottom_mass must error");
    assert!(err.to_string().contains("#810"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn ccsn_iip_covers_stella_nico_photo_and_deferred_errors() {
    assert_eq!(fortran_1pe(0.0, 12, 4), "  0.0000E+00");
    assert_eq!(fortran_1pe(1.2345e-5, 12, 4), "  1.2345E-05");

    let tmp = TempDirGuard::new("stella");
    fs::write(
        tmp.path.join("inlist_stella"),
        "&stella\n  stella_num_points = 8\n  stella_nz_extra = 2\n  \
         stella_show_headers = .true.\n  save_stella_data_filename = 'test_s'\n/\n",
    )
    .expect("write inlist_stella");
    let mut sp = StellaParams::default();
    read_inlist_stella_into(&tmp.path, &mut sp).expect("parse inlist_stella");
    assert_eq!(sp.stella_num_points, 8);
    assert_eq!(sp.stella_nz_extra, 2);
    assert!(sp.stella_show_headers);
    assert_eq!(sp.save_stella_data_filename, "test_s");

    let bad_tmp = TempDirGuard::new("stella_bad");
    fs::write(
        bad_tmp.path.join("inlist_stella"),
        "&stella\n  unknown_key = 1\n/\n",
    )
    .expect("write bad inlist_stella");
    assert!(read_inlist_stella_into(
        &bad_tmp.path,
        &mut StellaParams::default()
    )
    .is_err());

    let mut xa = vec![vec![0.1; 4], vec![0.2; 4], vec![0.5; 4]];
    let dm = vec![0.5 * M_SUN; 4];
    let m_arr = vec![4.0 * M_SUN, 3.5 * M_SUN, 3.0 * M_SUN, 2.5 * M_SUN];
    let res_ni = set_nico_mass_arrays(
        &mut xa,
        &dm,
        &m_arr,
        3,
        1,
        2,
        0.3,
        1.5 * M_SUN,
        2.0 * M_SUN,
        1.0,
        2.0,
        false,
        None,
        0.0,
        false,
        0.0,
        0.0,
    )
    .expect("nico rescale");
    assert!((res_ni - 0.3).abs() < 1.0e-6);
    assert!(xa[0].iter().all(|v| v.is_finite() && *v >= 0.0));

    let mut model =
        base_model(6, &["h1", "he4", "c12", "n14", "o16", "ni56", "co56"]);
    set_species(&mut model, "h1", &[0.6, 0.6, 0.5, 0.1, 0.0, 0.0]);
    set_species(&mut model, "he4", &[0.3, 0.3, 0.4, 0.7, 0.2, 0.1]);
    set_species(&mut model, "o16", &[0.05, 0.05, 0.05, 0.1, 0.6, 0.7]);
    set_species(&mut model, "ni56", &[0.01, 0.01, 0.01, 0.02, 0.1, 0.1]);
    set_species(&mut model, "co56", &[0.01, 0.01, 0.01, 0.02, 0.05, 0.05]);
    model.apply_extras_controls_diff("test:ccsn", |c| {
        c.x_ctrl[54] = 1.0;
    });
    assert!(enable_magnetar(&model)
        .expect_err("#245")
        .to_string()
        .contains("#245"));
    assert!(compute_adjusted_v_center(&model).is_finite());

    let mut ccsn = CcsnIIpExtras::new();
    // Simulate chem_id[0] != 1 so double net_iso(net_iso(ih1)) hits #246.
    let saved_net_iso_1 = model.net_iso[1];
    model.net_iso[1] = None;
    let rti_err = ccsn.check_rti(&model).expect_err("#246");
    model.net_iso[1] = saved_net_iso_1;
    assert!(rti_err.to_string().contains("#246"));

    let recs = ccsn.other_photo_write(&model).expect("ccsn photo write");
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].len(), 40);
    assert_eq!(recs[1].len(), 28);
    let mut ccsn_rt = CcsnIIpExtras::new();
    ccsn_rt
        .other_photo_read(&mut model, &recs)
        .expect("ccsn photo read");

    model.apply_extras_controls_diff("test:ccsn_part", |c| {
        c.x_integer_ctrl[0] = -3;
        c.mix_wind.total_mass_for_inject_extra_ergs_sec = 0.1;
        c.v_flag = true;
    });
    assert!(ccsn
        .extras_startup(&mut model, false)
        .expect_err("#152")
        .to_string()
        .contains("#152"));
    model.apply_extras_controls_diff("test:ccsn_part5", |c| {
        c.x_integer_ctrl[0] = 5;
        c.x_ctrl[18] = 1.0;
    });
    assert!(ccsn
        .extras_startup(&mut model, false)
        .expect_err("#154")
        .to_string()
        .contains("#154"));

    model.lnd[0] = -15.0 * LN10;
    model.dt = 1.0e5;
    let w = ccsn
        .other_wind(&model, 1.0e5 * L_SUN, 10.0 * M_SUN, 500.0 * RSUN, 4000.0)
        .expect("ccsn wind");
    assert!(w.expect("Some wind") > 0.0);

    let mut stella_model =
        base_model(20, &["h1", "he4", "c12", "n14", "o16", "ni56", "co56"]);
    set_species(&mut stella_model, "h1", &[0.6; 20]);
    set_species(&mut stella_model, "he4", &[0.3; 20]);
    set_species(&mut stella_model, "o16", &[0.08; 20]);
    set_species(&mut stella_model, "ni56", &[0.01; 20]);
    set_species(&mut stella_model, "co56", &[0.01; 20]);
    sp.stella_num_points = 18;
    sp.stella_nz_extra = 2;
    write_stella_files(&stella_model, &tmp.path, &sp)
        .expect("write stella files");
    assert!(tmp.path.join("test_s.hyd").is_file());
    assert!(tmp.path.join("test_s.abn").is_file());
}

#[test]
#[allow(clippy::too_many_lines)]
fn ppisn_covers_helpers_hooks_audited_writes_and_gaps() {
    let g_int = compute_gamma1_integral(
        &[1.0e10, 2.0e10],
        &[1.0e9, 2.0e9],
        &[1.0, 2.0],
        &[1.0, 1.0],
        &[1.5, 1.5],
    );
    assert!((g_int - (1.5 - 4.0 / 3.0)).abs() < 1.0e-15);

    let r_nom = eval_roche_fp_ft(0.5, 1.0, 0.5, false, true);
    assert!(r_nom.r_equatorial > 1.0 && r_nom.r_polar < 1.0);
    assert!(r_nom.dfp_daw != 0.0);
    let r_cap = eval_roche_fp_ft(0.5, 1.0, 0.9995, true, true);
    assert_eq!(r_cap.fp, 1.0);
    assert_eq!(r_cap.ft, 1.0);
    assert_eq!(r_cap.dfp_daw, 0.0);
    let r_blend = eval_roche_fp_ft(0.5, 1.0, 0.9985, true, true);
    assert!(r_blend.fp > r_nom.fp && r_blend.fp < 1.0);

    let mut model = base_model(4, &["h1", "he4"]);
    set_species(&mut model, "h1", &[0.7, 0.7, 0.0, 0.0]);
    set_species(&mut model, "he4", &[0.3, 0.3, 0.99, 0.99]);
    let mut ppisn = PpisnExtras::new();
    assert!(ppisn.supports_photo_xtra());

    // Reject use_other_eval_fp_ft (#159).
    model.apply_extras_controls_diff("test:ppisn", |c| {
        c.use_other_eval_fp_ft = true;
        c.x_logical_ctrl[0] = true; // stop_100d_after_pulse
    });
    assert!(ppisn
        .extras_controls(&mut model)
        .expect_err("#159")
        .to_string()
        .contains("#159"));
    model.apply_extras_controls_diff("test:ppisn", |c| {
        c.use_other_eval_fp_ft = false;
    });
    ppisn.extras_controls(&mut model).expect("ppisn controls");
    ppisn
        .extras_startup(&mut model, false)
        .expect("ppisn startup");

    // Brott wind across cool/intermediate/hot regimes.
    let w_cool = ppisn
        .other_wind(&model, 1.0e5 * L_SUN, 30.0 * M_SUN, 20.0 * RSUN, 1.5e4)
        .expect("cool wind")
        .expect("Some");
    let w_hot = ppisn
        .other_wind(&model, 1.0e5 * L_SUN, 30.0 * M_SUN, 20.0 * RSUN, 4.0e4)
        .expect("hot wind")
        .expect("Some");
    assert!(w_cool > 0.0 && w_hot > 0.0);

    // other_adjust_mdot +/-5% clamp when generations > 2.
    model.generations = 3;
    model.aux.step_hist.mstar_dot_old = -1.0e-5;
    let hi = ppisn
        .other_adjust_mdot(&mut model, -2.0e-5)
        .expect("adjust hi")
        .expect("Some");
    let lo = ppisn
        .other_adjust_mdot(&mut model, -0.5e-5)
        .expect("adjust lo")
        .expect("Some");
    assert!((hi - (-1.05e-5)).abs() < 1.0e-18);
    assert!((lo - (-0.95e-5)).abs() < 1.0e-18);

    // 22 history columns and 1 vs 8 profile columns.
    assert_eq!(ppisn.extra_history_columns(&model).expect("hist").len(), 22);
    assert_eq!(ppisn.extra_profile_columns(&model).expect("prof1").len(), 1);
    model.set_u_flag(true).expect("set u_flag");
    assert_eq!(ppisn.extra_profile_columns(&model).expect("prof8").len(), 8);

    // Escape-path other_kap_get applies only at surface cell `k == 1` and
    // returns NaN kap_fracs (#953).
    model.xh_mass = vec![0.7, 0.7, 0.0, 0.0];
    let slot_u = model.layout.i_u.expect("i_u present");
    model.xh[slot_u] = 1.0e10;
    model.aux.solver_iter = 0;
    let kap_handle = ppisn.other_kap_get_handle().expect("kap handle");
    let args = OtherKapGetArgs {
        model: &model,
        k: 1,
        kap_config: &model.kap_config,
        chem_id: &model.chem_id,
        xa: &model.xa[0..model.species],
        log10_rho: -3.0,
        log10_t: 6.0,
        lnfree_e: 0.0,
        d_lnfree_e_dlnrho: 0.0,
        d_lnfree_e_dlnt: 0.0,
        eta: 0.0,
        d_eta_dlnrho: 0.0,
        d_eta_dlnt: 0.0,
    };
    let res = kap_handle.0.other_kap_get(&args).expect("escape kap");
    assert!(res.kap_fracs.iter().all(|v| v.is_nan()));
    assert!((res.kap - 0.2 * 1.7).abs() < 1.0e-15);

    // 100d post-relax termination.
    model.aux.step_hist.ixtra[1] = 1;
    model.aux.step_hist.xtra[7] = 1.0;
    model.star_age = 1.0 + 101.0 / DAYYER;
    assert!(matches!(
        ppisn.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(msg) if msg.contains("100 days")
    ));

    // Helium-ZAMS relax_uniform_omega(kind_of_relax = 1) reports pub(crate) gap.
    model.apply_extras_controls_diff("test:ppisn_hezams", |c| {
        c.x_logical_ctrl[1] = false;
    });
    model
        .override_job_with("test:ppisn_hezams", "enable rotation", |j| {
            j.change_rotation_flag = true;
            j.new_rotation_flag = true;
        })
        .expect("override job");
    model.aux.step_hist.lxtra[4] = false;
    model.star_age = 2.0e3;
    model.eps_nuc = vec![0.0; model.nz];
    model.eps_nuc[0] = model.lum[0] / model.dm[0];
    model.aux.eps_nuc_categories = vec![[0.0; 24]; model.nz];
    let dir = ppisn.extras_start_step(&mut model);
    assert!(matches!(
        dir,
        ExtrasDirective::Error(msg) if msg.contains("NewOmegaDivOmegaCrit")
    ));

    // other_before_struct_burn_mix records audited writes.
    let tmp = TempDirGuard::new("ppisn");
    fs::write(tmp.path.join("inlist_hydro_on"), "&controls\n/\n")
        .expect("write inlist_hydro_on");
    model.controls_namelist = Some(ControlsNamelist {
        section: SectionControls::default(),
        allow_unsupported_controls: false,
    });
    ppisn.set_staged_case_dir(&tmp.path);
    let bsbm = ppisn
        .other_before_struct_burn_mix_handle()
        .expect("bsbm handle");
    let before = model.controls.write_log().events().len();
    assert_eq!(
        bsbm.call(&mut model, 1.0).expect("bsbm"),
        ExtrasDirective::KeepGoing
    );
    assert!(model.controls.write_log().events().len() > before);
}

#[test]
fn wd_acc_small_dm_finish_step_uses_msun_per_yr_mdot() {
    let mut model = base_model(4, &["h1", "he4"]);
    model.dm = vec![1.0e-6 * M_SUN, 1.0e-6 * M_SUN, 1.0 * M_SUN, 1.0 * M_SUN];
    set_species(&mut model, "h1", &[0.0, 0.0, 0.0, 0.0]);
    model.apply_extras_controls_diff("test:wd_acc_units", |c| {
        c.accretion_h1 = 0.7;
    });
    let mut acc = WdAccSmallDmExtras::new();
    acc.extras_startup(&mut model, false)
        .expect("wd_acc startup");
    // 1.0e-6 Msun/yr stored in g/s, evolved for 1.0 yr -> 1.0e-6 Msun accreted.
    model.mstar_dot = 1.0e-6 * (M_SUN / SECYER);
    model.star_age = 1.0;
    set_species(&mut model, "h1", &[0.7, 0.0, 0.0, 0.0]);
    assert_eq!(
        acc.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert!(acc.all_ok);
    // Wrong H1 mass must fail check_initial_accretion_ok.
    set_species(&mut model, "h1", &[0.0, 0.0, 0.0, 0.0]);
    assert!(matches!(
        acc.extras_finish_step(&mut model),
        ExtrasDirective::Error(msg) if msg.contains("check_initial_accretion_ok")
    ));
}

#[test]
fn ccsn_iip_check_rti_uses_1based_net_iso_double_lookup() {
    let mut model = base_model(4, &["neut", "h1", "he4", "o16"]);
    // `h1` is 1-based slot 2 (`chem_id = 2`), so `net_iso[2] = Some(1)` ->
    // 1-based second slot 2 (`xa[k * species + 1]`).
    model.m = vec![10.0 * M_SUN, 8.0 * M_SUN, 6.0 * M_SUN, 4.0 * M_SUN];
    set_species(&mut model, "neut", &[0.01, 0.01, 0.01, 0.01]);
    set_species(&mut model, "h1", &[0.5, 0.5, 0.5, 0.0]);
    let mut ccsn = CcsnIIpExtras::new();
    let mut recs = ccsn.other_photo_write(&model).expect("ccsn photo write");
    recs[1][20..28].copy_from_slice(&(7.0 * M_SUN).to_le_bytes());
    ccsn.other_photo_read(&mut model, &recs)
        .expect("ccsn photo read sets max_mass_h");
    assert_eq!(model.net_iso[2], Some(1));
    let h1_mass = ccsn.check_rti(&model).expect("double lookup succeeds");
    assert!((h1_mass - 0.5).abs() < 1.0e-15);

    // Clearing `net_iso[h1_slot]` must fail with `#246`.
    model.net_iso[2] = None;
    let err = ccsn.check_rti(&model).expect_err("missing net_iso[2]");
    assert!(err.to_string().contains("#246"));
}

#[test]
fn ppisn_other_kap_get_overrides_only_surface_cell_and_uses_ln_r_start() {
    let mut model = base_model(4, &["h1", "he4"]);
    model.xh_mass = vec![0.6, 0.2, 0.0, 0.0];
    set_species(&mut model, "h1", &[0.2, 0.2, 0.0, 0.0]);
    set_species(&mut model, "he4", &[0.8, 0.8, 1.0, 1.0]);
    model.set_u_flag(true).expect("set u_flag");
    let slot_u = model.layout.i_u.expect("i_u present");
    model.xh[slot_u] = 1.0e10;
    model.xh_start = model.xh.clone();
    model.ln_r_start = vec![log(model.r[0]); model.nz];
    // Reset `model.aux.r_start` to the sentinel value to confirm `ln_r_start`
    // is read instead of `aux.r_start`.
    model.aux.r_start = vec![-1.0e99; model.nz];
    model.aux.solver_iter = 1;

    let ppisn = PpisnExtras::new();
    let kap_handle = ppisn.other_kap_get_handle().expect("kap handle");
    let make_args = |k: usize| OtherKapGetArgs {
        model: &model,
        k,
        kap_config: &model.kap_config,
        chem_id: &model.chem_id,
        xa: &model.xa[0..model.species],
        log10_rho: -3.0,
        log10_t: 6.0,
        lnfree_e: 0.0,
        d_lnfree_e_dlnrho: 0.0,
        d_lnfree_e_dlnt: 0.0,
        eta: 0.0,
        d_eta_dlnrho: 0.0,
        d_eta_dlnt: 0.0,
    };

    // Surface cell `k == 1` uses `exp(ln_r_start[0])` and `xh_mass[0] = 0.6`.
    let surf = kap_handle
        .0
        .other_kap_get(&make_args(1))
        .expect("surface override");
    assert!(surf.kap_fracs.iter().all(|v| v.is_nan()));
    assert!((surf.kap - 0.2 * 1.6).abs() < 1.0e-15);

    // Interior (`k == 2`) and non-cell (`k == 0`) bypass the surface override.
    for k in [0_usize, 2_usize] {
        let non_surf = kap_handle
            .0
            .other_kap_get(&make_args(k))
            .expect("non-surface kap_get");
        assert!(
            non_surf.kap_fracs.iter().all(|v| v.is_finite()),
            "k={k} must not hit NaN surface override"
        );
    }

    // Missing `ln_r_start` at `solver_iter > 0` returns an explicit error.
    model.ln_r_start.clear();
    let missing_args = OtherKapGetArgs {
        model: &model,
        k: 1,
        kap_config: &model.kap_config,
        chem_id: &model.chem_id,
        xa: &model.xa[0..model.species],
        log10_rho: -3.0,
        log10_t: 6.0,
        lnfree_e: 0.0,
        d_lnfree_e_dlnrho: 0.0,
        d_lnfree_e_dlnt: 0.0,
        eta: 0.0,
        d_eta_dlnrho: 0.0,
        d_eta_dlnt: 0.0,
    };
    let err = kap_handle
        .0
        .other_kap_get(&missing_args)
        .expect_err("missing ln_r_start");
    assert!(err.to_string().contains("ln_r_start"));
}

#[test]
fn ppisn_before_struct_burn_mix_clamps_both_xh_and_u() {
    let mut model = base_model(4, &["h1", "he4"]);
    model.set_u_flag(true).expect("set u_flag");
    model.apply_extras_controls_diff("test:ppisn_clamp", |c| {
        c.x_ctrl[16] = 2.0e4; // vsurf = 2.0e9 cm/s
    });
    let slot_u = model.layout.i_u.expect("i_u present");
    let nvar = model.layout.nvar_hydro;
    let raw = [2.5e9, 2.000_000_000_067e9, 1.5e9, -1.0e8];
    for (k, &v) in raw.iter().enumerate() {
        model.xh[k * nvar + slot_u] = v;
        model.u[k] = v;
    }

    let tmp = TempDirGuard::new("ppisn_clamp");
    fs::write(tmp.path.join("inlist_hydro_on"), "&controls\n/\n")
        .expect("write inlist_hydro_on");
    model.controls_namelist = Some(ControlsNamelist {
        section: SectionControls::default(),
        allow_unsupported_controls: false,
    });

    let mut ppisn = PpisnExtras::new();
    ppisn.extras_controls(&mut model).expect("ppisn controls");
    ppisn.set_staged_case_dir(&tmp.path);
    let bsbm = ppisn
        .other_before_struct_burn_mix_handle()
        .expect("bsbm handle");
    assert_eq!(
        bsbm.call(&mut model, 1.0).expect("bsbm call"),
        ExtrasDirective::KeepGoing
    );

    let expected = [2.0e9, 2.0e9, 1.5e9, -1.0e8];
    for (k, &exp_v) in expected.iter().enumerate() {
        assert_eq!(model.xh[k * nvar + slot_u], exp_v);
        assert_eq!(model.u[k], exp_v);
    }
    assert!(model.controls.use_fixed_vsurf_outer_bc);
    assert!(!model.controls.use_momentum_outer_bc);
    assert_eq!(model.controls.fixed_vsurf, 2.0e9);
}
