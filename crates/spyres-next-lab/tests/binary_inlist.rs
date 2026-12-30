// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `spyres_next_lab::binary_inlist` and the orbit-alone
//! analytic verification mode of `spyres_next_lab::binary_run`.

use std::fs;
use std::path::PathBuf;

use spyres_next_lab::binary_inlist::parse_binary_inlist_file;
use spyres_next_lab::binary_run::{parse_args, run_orbit_check};

fn write_temp_inlist(tag: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres-binary-inlist-{tag}-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join("inlist_project");
    fs::write(&path, body).expect("write inlist");
    path
}

fn cleanup_temp(path: &PathBuf) {
    if let Some(dir) = path.parent() {
        let _ = fs::remove_file(path);
        let _ = fs::remove_dir(dir);
    }
}

const ML_INLIST: &str = r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/
&binary_controls
   fr = 0.01
   fr_limit = 1d-3
   fj = 0.001
   m1 = 1.0d0
   m2 = 1.4d0
   initial_period_in_days = -1
   initial_separation_in_Rsuns = 2.75
   mass_transfer_alpha = 0.4d0
   mass_transfer_beta = 0.4d0
   mass_transfer_delta = 0.19d0
   mass_transfer_gamma = 2.0d0
   limit_retention_by_mdot_edd = .false.
   use_radiation_corrected_transfer_rate = .false.
   do_jdot_mb = .false.
   do_jdot_gr = .false.
   do_jdot_ml = .true.
   max_tries_to_achieve = 100
   implicit_scheme_tolerance = 1d-2
   min_change_factor = 1.005
   max_change_factor = 1.025d0
   initial_change_factor = 1.025d0
   change_factor_fraction = 0.8d0
   implicit_lambda = 0.4d0
/
"#;

const GR_INLIST: &str = r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/
&binary_controls
   mdot_scheme = "roche_lobe"
   m1 = 0.5d0
   m2 = 0.8d0
   initial_period_in_days = -1
   initial_separation_in_Rsuns = 2d0
   do_jdot_mb = .false.
   fj = 0.001
   use_radiation_corrected_transfer_rate = .false.
   max_tries_to_achieve = 20
/
"#;

const LS_INLIST: &str = r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/
&binary_controls
   m1 = 1.0d0
   m2 = 0.8d0
   initial_period_in_days = 1.0d0
   do_tidal_sync = .true.
   do_initial_orbit_sync_1 = .true.
   do_jdot_mb = .false.
/
"#;

const SPPM_INLIST: &str = r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
   pgbinary_flag = .true.
/
&binary_controls
   m1 = 5d0
   m2 = 10d0
   initial_period_in_days = 1d0
   fr = 0.05
   fr_limit = 1d-2
   limit_retention_by_mdot_edd = .true.
/
"#;

#[test]
fn parses_jdot_and_point_mass_inlists_and_reports_exact_gaps() {
    let p_ml = write_temp_inlist("ml", ML_INLIST);
    let c_ml = parse_binary_inlist_file(&p_ml).expect("parse ml");
    assert!(!c_ml.evolve_both_stars);
    assert!(c_ml.initial_separation_cm().is_some());
    assert!(c_ml.initial_period_s().is_none());
    assert!(!c_ml.do_jdot_gr);
    assert!(!c_ml.do_jdot_mb);
    assert!(c_ml.do_jdot_ml);
    assert_eq!(c_ml.rlof.max_tries_to_achieve, 100);
    assert_eq!(c_ml.unsupported_controls.len(), 0);
    cleanup_temp(&p_ml);

    let p_gr = write_temp_inlist("gr", GR_INLIST);
    let c_gr = parse_binary_inlist_file(&p_gr).expect("parse gr");
    assert_eq!(c_gr.mdot_scheme, "roche_lobe");
    assert!(c_gr.do_jdot_gr);
    assert!(!c_gr.do_jdot_mb);
    assert_eq!(c_gr.unsupported_controls.len(), 0);
    cleanup_temp(&p_gr);

    let p_ls = write_temp_inlist("ls", LS_INLIST);
    let c_ls = parse_binary_inlist_file(&p_ls).expect("parse ls");
    assert!(c_ls.do_tidal_sync);
    assert!(c_ls.do_initial_orbit_sync_1);
    assert!(c_ls.do_jdot_ls);
    assert_eq!(c_ls.unsupported_controls.len(), 0);
    cleanup_temp(&p_ls);

    let p_sp = write_temp_inlist("sppm", SPPM_INLIST);
    let c_sp = parse_binary_inlist_file(&p_sp).expect("parse sppm");
    assert!(c_sp.limit_retention_by_mdot_edd);
    assert!(c_sp.pgbinary_flag);
    assert_eq!(c_sp.unsupported_controls.len(), 0);
    cleanup_temp(&p_sp);
}

#[test]
fn follows_inlist_to_inlist_project_chain_and_ignores_pgbinary() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-binary-chain-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    let root = dir.join("inlist");
    let proj = dir.join("inlist_project");
    fs::write(
        &root,
        r#"
&binary_job
   read_extra_binary_job_inlist(1) = .true.
   extra_binary_job_inlist_name(1) = 'inlist_project'
/
&binary_controls
   read_extra_binary_controls_inlist(1) = .true.
   extra_binary_controls_inlist_name(1) = 'inlist_project'
/
&pgbinary
   read_extra_pgbinary_inlist(1) = .true.
   extra_pgbinary_inlist_name(1) = 'inlist_pgbinary'
/
"#,
    )
    .expect("write root inlist");
    fs::write(&proj, SPPM_INLIST).expect("write inlist_project");

    let cfg = parse_binary_inlist_file(&root).expect("parse chained inlist");
    assert!(!cfg.evolve_both_stars);
    assert_eq!(cfg.m1_msun, 5.0);
    assert_eq!(cfg.m2_msun, 10.0);
    assert!(cfg.limit_retention_by_mdot_edd);
    assert!(cfg.unsupported_controls.is_empty());

    let _ = fs::remove_file(&root);
    let _ = fs::remove_file(&proj);
    let _ = fs::remove_dir(&dir);
}

#[test]
fn explicit_mdot_and_evolve_both_stars_inlists_have_zero_gaps() {
    let p_exp = write_temp_inlist(
        "exp_mdot",
        r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/
&binary_controls
   m1 = 5d0
   m2 = 10d0
   initial_period_in_days = 1d0
   fr = 0.05
   fr_limit = 1d-2
   limit_retention_by_mdot_edd = .true.
   max_tries_to_achieve = 0
/
"#,
    );
    let c_exp = parse_binary_inlist_file(&p_exp).expect("parse exp_mdot");
    assert!(!c_exp.evolve_both_stars);
    assert_eq!(c_exp.rlof.max_tries_to_achieve, 0);
    assert!(c_exp.limit_retention_by_mdot_edd);
    assert!(c_exp.unsupported_controls.is_empty());
    cleanup_temp(&p_exp);

    let dir = std::env::temp_dir()
        .join(format!("spyres-binary-both-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    let root = dir.join("inlist");
    let proj = dir.join("inlist_project");
    fs::write(
        &root,
        r#"
&binary_job
   read_extra_binary_job_inlist(1) = .true.
   extra_binary_job_inlist_name(1) = 'inlist_project'
/
&binary_controls
   read_extra_binary_controls_inlist(1) = .true.
   extra_binary_controls_inlist_name(1) = 'inlist_project'
/
"#,
    )
    .expect("write root");
    fs::write(
        &proj,
        r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .true.
/
&binary_controls
   m1 = 1.0d0
   m2 = 0.8d0
   initial_period_in_days = 0.5d0
   fr = 0.01
   fr_limit = 1d-3
   limit_retention_by_mdot_edd = .false.
/
"#,
    )
    .expect("write proj");
    let c_both = parse_binary_inlist_file(&root).expect("parse both");
    assert!(c_both.evolve_both_stars);
    assert_eq!(c_both.inlist_names, ["inlist1", "inlist2"]);
    assert_eq!(c_both.m1_msun, 1.0);
    assert_eq!(c_both.m2_msun, 0.8);
    assert!(c_both.unsupported_controls.is_empty());
    let _ = fs::remove_file(&root);
    let _ = fs::remove_file(&proj);
    let _ = fs::remove_dir(&dir);
}

#[test]
fn wind_fed_hmxb_inlist_parses_with_zero_gaps() {
    let p_wf = write_temp_inlist(
        "wind_fed",
        r#"
&binary_job
   inlist_names(1) = 'inlist1'
   inlist_names(2) = 'inlist2'
   evolve_both_stars = .false.
/
&binary_controls
   m1 = 20d0
   m2 = 10d0
   initial_period_in_days = 1.5d0
   initial_bh_spin = 2d0
   mdot_scheme = "Kolb"
   use_radiation_corrected_transfer_rate = .true.
   fr = 0.05
   fr_limit = 1d-2
   fj = 0.005d0
   limit_retention_by_mdot_edd = .true.
   do_wind_mass_transfer_1 = .true.
   wind_BH_beta_1 = 1.25d-1
   do_jdot_mb = .false.
   report_rlo_solver_progress = .true.
   implicit_scheme_tolerance = 1d-8
   implicit_scheme_tiny_factor = 0d0
   max_tries_to_achieve = 20
/
"#,
    );
    let cfg = parse_binary_inlist_file(&p_wf).expect("parse wind_fed");
    assert!(!cfg.evolve_both_stars);
    assert_eq!(cfg.mdot_scheme, "Kolb");
    assert!(cfg.use_radiation_corrected_transfer_rate);
    assert!(cfg.do_wind_mass_transfer_1);
    assert_eq!(cfg.initial_bh_spin, 2.0);
    assert_eq!(cfg.wind_bh_beta_1, 0.125);
    assert_eq!(cfg.rlof.implicit_scheme_tolerance, 1.0e-8);
    assert_eq!(cfg.rlof.implicit_scheme_tiny_factor, 0.0);
    assert!(cfg.unsupported_controls.is_empty());
    cleanup_temp(&p_wf);
}

#[test]
fn unknown_binary_inlist_key_is_refused() {
    let bad = write_temp_inlist(
        "bad",
        "&binary_controls\n  no_such_binary_control = 1.0\n/\n",
    );
    let err =
        parse_binary_inlist_file(&bad).expect_err("must reject unknown key");
    assert!(err.contains("no_such_binary_control"));
    cleanup_temp(&bad);
}

#[test]
fn binary_job_ignore_rlof_flag_and_do_j_accretion_parse_and_map() {
    for (change, new_val, want) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let c = if change { ".true." } else { ".false." };
        let n = if new_val { ".true." } else { ".false." };
        let tag = format!("ign_{change}_{new_val}");
        let p = write_temp_inlist(
            &tag,
            &format!(
                "&binary_job\n  change_initial_ignore_rlof_flag = {c}\n  new_ignore_rlof_flag = {n}\n/\n&binary_controls\n  m1 = 10.0\n  do_j_accretion = .true.\n  fm_limit = 1d-1\n  dt_softening_factor = 0.4\n  min_mdot_for_implicit = 1d-10\n  accretor_overflow_terminate = 100.0d0\n/\n"
            ),
        );
        let cfg = parse_binary_inlist_file(&p).expect("parse w2 binary flags");
        assert_eq!(cfg.ignore_rlof_flag(), want);
        let bc = cfg.to_binary_controls();
        assert_eq!(bc.ignore_rlof_flag, want);
        assert!(bc.do_j_accretion);
        assert_eq!(bc.timestep.fm_limit, 0.1);
        assert_eq!(bc.timestep.dt_softening_factor, 0.4);
        assert_eq!(bc.rlof.min_mdot_for_implicit_msun_yr, 1.0e-10);
        assert_eq!(bc.accretor_overflow_terminate, 100.0);
        cleanup_temp(&p);
    }
}

#[test]
fn orbit_check_mode_reports_analytic_errors_for_all_three_jdot_cases() {
    // 1. Mass-loss angular momentum vs Tauris & van den Heuvel (2003) eq. 16.20
    let p_ml = write_temp_inlist("run_ml", ML_INLIST);
    let args_ml = vec![
        "--orbit-check".to_owned(),
        "--inlist-project".to_owned(),
        p_ml.to_string_lossy().into_owned(),
        "--orbit-steps".to_owned(),
        "100".to_owned(),
        "--orbit-dt-yr".to_owned(),
        "1e3".to_owned(),
        "--orbit-mdot-msun-yr".to_owned(),
        "-1e-7".to_owned(),
    ];
    let s_ml = run_orbit_check(&parse_args(&args_ml).expect("args ml"))
        .expect("run ml");
    assert_eq!(s_ml.analytic_check, "tauris_vanden_heuvel_2003");
    assert!(s_ml.max_analytic_rel_err < 1.0e-4);
    cleanup_temp(&p_ml);

    // 2. Gravitational radiation vs Peters (1964)
    let p_gr = write_temp_inlist("run_gr", GR_INLIST);
    let args_gr = vec![
        "--orbit-check".to_owned(),
        "--inlist-project".to_owned(),
        p_gr.to_string_lossy().into_owned(),
        "--orbit-steps".to_owned(),
        "100".to_owned(),
        "--orbit-dt-yr".to_owned(),
        "1e6".to_owned(),
    ];
    let s_gr = run_orbit_check(&parse_args(&args_gr).expect("args gr"))
        .expect("run gr");
    assert_eq!(s_gr.analytic_check, "peters_1964");
    assert!(s_gr.max_analytic_rel_err < 1.0e-6);
    cleanup_temp(&p_gr);

    // 3. Spin-orbit coupling J_orb + S_1 conservation (accounting for GR)
    let p_ls = write_temp_inlist("run_ls", LS_INLIST);
    let args_ls = vec![
        "--orbit-check".to_owned(),
        "--inlist-project".to_owned(),
        p_ls.to_string_lossy().into_owned(),
        "--orbit-steps".to_owned(),
        "20".to_owned(),
        "--orbit-dt-yr".to_owned(),
        "1e4".to_owned(),
        "--orbit-ds-spin".to_owned(),
        "1e48".to_owned(),
    ];
    let s_ls = run_orbit_check(&parse_args(&args_ls).expect("args ls"))
        .expect("run ls");
    assert_eq!(s_ls.analytic_check, "j_orb_plus_spin_conservation");
    assert!(s_ls.max_analytic_rel_err < 1.0e-13);
    cleanup_temp(&p_ls);
}

#[test]
fn parses_do_jdot_missing_wind_and_keeps_default_false() {
    let p_default = write_temp_inlist("mw_def", GR_INLIST);
    let c_default = parse_binary_inlist_file(&p_default).expect("parse def");
    assert!(!c_default.do_jdot_missing_wind);
    assert!(!c_default.to_binary_controls().do_jdot_missing_wind);
    cleanup_temp(&p_default);

    let inlist = r#"
&binary_controls
   do_jdot_missing_wind = .true.
/
"#;
    let p_on = write_temp_inlist("mw_on", inlist);
    let c_on = parse_binary_inlist_file(&p_on).expect("parse on");
    assert!(c_on.do_jdot_missing_wind);
    assert!(c_on.to_binary_controls().do_jdot_missing_wind);
    assert!(c_on.unsupported_controls.is_empty());
    cleanup_temp(&p_on);
}

#[test]
fn parses_contact_and_star2_sync_and_flags_tidal_deformation() {
    let inlist = r#"
&binary_controls
   mdot_scheme = 'contact'
   do_initial_orbit_sync_2 = .true.
   sync_type_2 = 'Hut_rad'
   sync_mode_2 = 'Uniform'
   Ftid_2 = 1.5d0
   terminate_if_initial_overflow = .false.
   use_tidal_deformation = .true.
   varcontrol_case_a = 1d-3
   varcontrol_case_b = 1d-3
   varcontrol_ms = 1d-3
   varcontrol_post_ms = 1d-3
   roche_min_mdot = 1d-10
   roche_min_mdot = 1d-12
   terminal_interval = 10
/
"#;
    let p = write_temp_inlist("contact_sync2", inlist);
    let c = parse_binary_inlist_file(&p).expect("parse contact");
    assert_eq!(
        c.to_binary_controls().rlof.mdot_scheme,
        spyres_next_binary::rlof::MdotScheme::Contact
    );
    assert!(c.do_initial_orbit_sync_2);
    assert_eq!(c.sync_type_2, spyres_next_binary::SyncType::HutRad);
    assert_eq!(c.sync_mode_2, spyres_next_binary::SyncMode::Uniform);
    assert!((c.f_tid_2 - 1.5).abs() <= 1.0e-15);
    assert!(!c.terminate_if_initial_overflow);
    assert!((c.rlof.roche_min_mdot_msun_yr - 1.0e-12).abs() <= 1.0e-25);
    assert!((c.varcontrol_case_a - 1.0e-3).abs() <= 1.0e-15);
    assert_eq!(c.terminal_interval, 10);
    assert!(c.use_tidal_deformation);
    assert!(
        !c.unsupported_controls
            .iter()
            .any(|s| s.contains("use_tidal_deformation")),
        "use_tidal_deformation is supported once roche_data is present, got {:?}",
        c.unsupported_controls
    );
    cleanup_temp(&p);
}
