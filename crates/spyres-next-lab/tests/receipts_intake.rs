// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake tests for `CaseConfig::receipt_expectations` (`#2432` item 1).

use std::path::PathBuf;

use spyres_next_lab::intake::{CaseConfig, CaseStops, Class, Line, Report};
use spyres_next_star::receipts::ReceiptValue;
use spyres_next_star::recipe::StarConfig;

fn line(
    group: &'static str,
    name: &str,
    value: &str,
    source: &str,
    class: Class,
) -> Line {
    Line {
        group,
        name: name.to_owned(),
        value: value.to_owned(),
        source: source.to_owned(),
        class,
    }
}

#[test]
fn receipt_expectations_cover_all_six_domains_with_typed_values_and_sources() {
    let report = Report {
        header: PathBuf::from("inlist"),
        lines: vec![
            // Wind (active)
            line(
                "controls",
                "hot_wind_scheme",
                "'Dutch'",
                "inlist1:60",
                Class::Honoured("Dutch wind".to_owned()),
            ),
            line(
                "controls",
                "dutch_scaling_factor",
                "20d0",
                "inlist1:63",
                Class::Honoured("scale".to_owned()),
            ),
            // Diffusion (active + indexed class factors)
            line(
                "controls",
                "do_element_diffusion",
                ".true.",
                "inlist_project:42",
                Class::Honoured("diffusion on".to_owned()),
            ),
            line(
                "controls",
                "diffusion_class_factor(1)",
                "1.0d0",
                "inlist_project:45",
                Class::Honoured("class 1".to_owned()),
            ),
            line(
                "controls",
                "diffusion_class_factor(2)",
                "0.5d0",
                "inlist_project:46",
                Class::Honoured("class 2".to_owned()),
            ),
            // Mixing
            line(
                "controls",
                "mixing_length_alpha",
                "1.8d0",
                "inlist_project:21",
                Class::Honoured("alpha".to_owned()),
            ),
            // Rotation
            line(
                "star_job",
                "new_rotation_flag",
                ".true.",
                "inlist_project:12",
                Class::Honoured("rot".to_owned()),
            ),
            // Burning
            line(
                "controls",
                "op_split_burn_min_t",
                "1.0d8",
                "inlist_project:80",
                Class::Honoured("split burn".to_owned()),
            ),
            // Energy (must match the actual solved step-1 form, not just intake)
            line(
                "controls",
                "energy_eqn_option",
                "'eps_grav'",
                "inlist_project:62",
                Class::Honoured("LocalWork".to_owned()),
            ),
            // years_for_initial_dt (even while Borrowed in table.rs)
            line(
                "star_job",
                "set_initial_dt",
                ".true.",
                "inlist_project:15",
                Class::Borrowed("start state".to_owned()),
            ),
            line(
                "star_job",
                "years_for_initial_dt",
                "1.0d-9",
                "inlist_project:16",
                Class::Borrowed("start state".to_owned()),
            ),
            // Excluded: default source / AtDefault / Inert / turned-off switch
            line(
                "controls",
                "reimers_scaling_factor",
                "0.0d0",
                "default",
                Class::Honoured("default".to_owned()),
            ),
            line(
                "controls",
                "do_conv_premix",
                ".false.",
                "inlist_project:55",
                Class::Honoured("off".to_owned()),
            ),
            line(
                "controls",
                "blurb",
                "0",
                "inlist_project:99",
                Class::Inert("output"),
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let case = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.8),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = case.receipt_expectations();
    let get = |name: &str| {
        exps.iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing expectation for {name}"))
    };
    assert_eq!(
        get("hot_wind_scheme").value,
        ReceiptValue::Str("dutch".to_owned())
    );
    assert_eq!(get("hot_wind_scheme").source, "inlist1:60");
    assert_eq!(get("dutch_scaling_factor").value, ReceiptValue::Float(20.0));
    assert_eq!(get("dutch_scaling_factor").source, "inlist1:63");
    assert_eq!(get("do_element_diffusion").value, ReceiptValue::Bool(true));
    assert_eq!(
        get("diffusion_class_factor").value,
        ReceiptValue::FloatSlice(vec![1.0, 0.5])
    );
    assert_eq!(get("diffusion_class_factor").source, "inlist_project:45");
    assert_eq!(get("mixing_length_alpha").value, ReceiptValue::Float(1.8));
    assert_eq!(get("new_rotation_flag").value, ReceiptValue::Bool(true));
    assert_eq!(get("op_split_burn_min_t").value, ReceiptValue::Float(1.0e8));
    assert_eq!(
        get("energy_eqn_option").value,
        ReceiptValue::Str("eps_grav".to_owned())
    );
    assert_eq!(get("energy_eqn_option").source, "inlist_project:62");
    assert_eq!(
        get("years_for_initial_dt").value,
        ReceiptValue::Float(1.0e-9)
    );
    assert_eq!(get("years_for_initial_dt").source, "inlist_project:16");
    assert!(exps.iter().all(|e| e.name != "reimers_scaling_factor"));
    assert!(exps.iter().all(|e| e.name != "do_conv_premix"));
    assert!(exps.iter().all(|e| e.name != "blurb"));
}

#[test]
fn receipt_coverage_tables_are_disjoint_and_point_to_real_file_lines() {
    use spyres_next_lab::intake::receipt_coverage::{
        RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
    };
    use std::collections::BTreeSet;

    let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");
    let mut receipted = BTreeSet::new();
    let mut unreceipted = BTreeSet::new();

    let check_loc = |what: &str, loc: &str| {
        let (rel, ln_s) = loc
            .rsplit_once(':')
            .unwrap_or_else(|| panic!("{what}: missing :line in {loc}"));
        let ln: usize = ln_s
            .parse()
            .unwrap_or_else(|_| panic!("{what}: invalid line in {loc}"));
        let path = ws.join(rel);
        let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("{what}: cannot read {}: {e}", path.display())
        });
        let n = txt.lines().count();
        assert!(ln >= 1 && ln <= n, "{what}: {loc} out of range (1..={n})");
    };

    for c in RECEIPTED_CONTROLS {
        assert!(
            receipted.insert((c.group, c.name)),
            "duplicate RECEIPTED_CONTROLS entry: {}.{}",
            c.group,
            c.name
        );
        check_loc(c.name, c.receipted_at);
    }
    for c in UNRECEIPTED_HONOURED {
        assert!(
            unreceipted.insert((c.group, c.name)),
            "duplicate UNRECEIPTED_HONOURED entry: {}.{}",
            c.group,
            c.name
        );
        assert!(
            !receipted.contains(&(c.group, c.name)),
            "overlap between RECEIPTED_CONTROLS and UNRECEIPTED_HONOURED: {}.{}",
            c.group,
            c.name
        );
        check_loc(c.name, c.used_at);
    }
}

#[test]
fn receipt_coverage_every_honoured_setting_is_receipted_or_listed() {
    use spyres_next_lab::intake::receipt_coverage::{self, CoverageStatus};
    use spyres_next_star::mesa_limits::{LimitClass, MesaLimitControls};
    use std::collections::BTreeSet;

    let mut unaccounted: BTreeSet<(&'static str, String)> = BTreeSet::new();
    let mut check = |group: &'static str, name: &str| {
        if receipt_coverage::coverage_status(group, name)
            == CoverageStatus::Unaccounted
        {
            unaccounted
                .insert((group, receipt_coverage::base_name(name).to_owned()));
        }
    };

    for e in MesaLimitControls::default().entries() {
        if matches!(e.class, LimitClass::Honoured | LimitClass::Off) {
            check("controls", &e.name);
        }
    }
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let suite = mesa.join("star/test_suite");
    if let Ok(dirs) = std::fs::read_dir(&suite) {
        for dir in dirs.filter_map(|e| e.ok().map(|x| x.path())) {
            let Ok(files) = std::fs::read_dir(&dir) else {
                continue;
            };
            for f in files.filter_map(|e| e.ok().map(|x| x.path())) {
                let Some(fname) = f.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname != "inlist" && !fname.starts_with("inlist_") {
                    continue;
                }
                let Ok(case) = CaseConfig::read(&f, &mesa) else {
                    continue;
                };
                for l in &case.report.lines {
                    if matches!(l.class, Class::Honoured(_)) {
                        check(l.group, &l.name);
                    }
                }
            }
        }
    }

    let (r, u) = receipt_coverage::coverage_counts();
    eprintln!(
        "receipt coverage: receipted={r}, honoured_not_receipted={u}, total={}",
        r + u
    );
    assert!(
        unaccounted.is_empty(),
        "unaccounted Class::Honoured entries: {unaccounted:?}"
    );
}

#[test]
fn intake_reports_read_until_receipted_and_honoured_once_receipted() {
    let report = Report {
        header: PathBuf::from("inlist"),
        lines: vec![
            line(
                "controls",
                "energy_eqn_option",
                "'eps_grav'",
                "inlist:10",
                Class::Honoured("LocalWork".to_owned()),
            ),
            line(
                "controls",
                "hot_wind_scheme",
                "'Dutch'",
                "inlist:11",
                Class::Honoured("Dutch".to_owned()),
            ),
            line(
                "controls",
                "mixing_length_alpha",
                "1.8d0",
                "inlist:12",
                Class::Honoured("alpha".to_owned()),
            ),
            line(
                "controls",
                "mesh_delta_coeff",
                "1.0d0",
                "inlist:13",
                Class::Honoured("mesh".to_owned()),
            ),
            line(
                "controls",
                "max_model_number",
                "100",
                "inlist:14",
                Class::Honoured("stop".to_owned()),
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    assert_eq!(report.lines[0].label(), "honoured");
    assert_eq!(report.lines[1].label(), "honoured");
    assert_eq!(report.lines[2].label(), "honoured");
    assert_eq!(report.lines[3].label(), "read");
    assert_eq!(report.lines[4].label(), "read");
    let summary = report.summary();
    assert!(summary.contains("honoured 3"), "{summary}");
    assert!(summary.contains("read 2"), "{summary}");
    assert!(summary.contains("  honoured &controls energy_eqn_option"));
    assert!(summary.contains("  read &controls mesh_delta_coeff"));
    let full = report.full();
    assert!(full.contains("honoured\t&controls\tmixing_length_alpha\t"));
    assert!(full.contains("read\t&controls\tmax_model_number\t"));
}

#[test]
fn pre_ms_start_records_years_for_initial_dt_before_relax() {
    use spyres_next_lab::intake::start::{
        build_and_relax_pre_ms, PreMsStartRequest,
    };
    use spyres_next_star::init_prems::PreMsSpec;
    use spyres_next_star::receipts::{Claim, Expectation, ReceiptHandle};

    let mut spec = PreMsSpec::new(1.0, 0.02);
    spec.pre_ms_relax_num_steps = 0;
    spec.pre_ms_relax_to_start_radiative_core = false;
    spec.overrides.set_initial_dt_yr = Some(1.0e-5);
    let req = PreMsStartRequest { spec };

    let rc = ReceiptHandle::new(vec![Expectation {
        group: "star_job",
        name: "years_for_initial_dt".to_owned(),
        value: ReceiptValue::Float(1.0e-5),
        source: "inlist:10".to_owned(),
        waiting_on: None,
    }]);
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.receipts = Some(rc.clone());

    let _ = build_and_relax_pre_ms(&cfg, &req).expect("pre-MS build ok");
    assert!(matches!(
        rc.claim("years_for_initial_dt"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 1.0e-5).abs() == 0.0
    ));
    assert!(rc
        .verify_after_step1()
        .expect("pre-MS years_for_initial_dt receipt must pass")
        .is_some());
}

#[test]
fn initial_model_start_records_years_for_initial_dt_before_relax() {
    use spyres_next_lab::intake::start::build_and_relax_initial_model;
    use spyres_next_star::receipts::{Claim, Expectation, ReceiptHandle};

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = mesa.join(
        "star/test_suite/make_brown_dwarf/inlist_make_brown_dwarf_header",
    );
    assert!(header.is_file(), "missing {}", header.display());
    let case = CaseConfig::read(&header, &mesa).expect("read make_brown_dwarf");
    let mut req = case
        .initial_model_start()
        .expect("parse initial_model_start")
        .expect("make_brown_dwarf uses create_initial_model");
    req.spec.relax_num_steps = 0;
    req.spec.overrides.set_initial_dt_yr = Some(1.0e-4);

    let rc = ReceiptHandle::new(vec![Expectation {
        group: "star_job",
        name: "years_for_initial_dt".to_owned(),
        value: ReceiptValue::Float(1.0e-4),
        source: "inlist:12".to_owned(),
        waiting_on: None,
    }]);
    let mut cfg = case.config.clone();
    cfg.receipts = Some(rc.clone());

    let _ = build_and_relax_initial_model(&cfg, &req)
        .expect("initial model build ok");
    assert!(matches!(
        rc.claim("years_for_initial_dt"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 1.0e-4).abs() == 0.0
    ));
    assert!(rc
        .verify_after_step1()
        .expect("initial_model years_for_initial_dt receipt must pass")
        .is_some());
}

#[test]
fn zams_start_records_years_for_initial_dt() {
    use std::process::Command;

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let zams = mesa.join("data/star_data/zams_models/zams_z2m2_y28.data");
    assert!(zams.is_file(), "missing {}", zams.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_zams_rcpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90"),
        dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_zams_receipt");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           load_saved_model = .false.\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1d-4\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02d0\n\
           initial_y = 0.28d0\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run zams");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt = std::fs::read_to_string(out.join("run.txt")).ok();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "zams star_run failed: {stderr}");
    let run_txt = run_txt.expect("run.txt written");
    assert!(run_txt.contains("receipts: 1 expected,"), "{run_txt}");
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
}

#[test]
fn winds_and_center_removal_written_as_off_are_accepted() {
    use std::process::Command;

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let zams = mesa.join("data/star_data/zams_models/zams_z2m2_y28.data");
    assert!(zams.is_file(), "missing {}", zams.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_off_values_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90"),
        dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_off_values");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           load_saved_model = .false.\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1d-4\n\
           remove_center_set_zero_v_center = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02d0\n\
           initial_y = 0.28d0\n\
           mass_change = 0d0\n\
           max_wind = 0d0\n\
           min_wind = 0d0\n\
           super_eddington_scaling_factor = 0d0\n\
           cool_wind_RGB_scheme = ''\n\
           hot_wind_scheme = ''\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run zams");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt = std::fs::read_to_string(out.join("run.txt")).ok();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "zams star_run failed: {stderr}");
    let run_txt = run_txt.expect("run.txt written");
    // years_for_initial_dt, mass_change, max_wind and the super-Eddington
    // factor; an empty scheme name is not expected, min_wind has no receipt.
    assert!(run_txt.contains("receipts: 4 expected,"), "{run_txt}");
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
}

#[test]
fn receipt_expectations_include_batch2_core_choice_settings() {
    use spyres_next_lab::intake::receipt_coverage;

    let report = Report {
        header: PathBuf::from("inlist"),
        lines: vec![
            line(
                "star_job",
                "change_initial_net",
                ".true.",
                "inlist:10",
                Class::Honoured("net".to_owned()),
            ),
            line(
                "controls",
                "semiconvection_option",
                "'Langer_85'",
                "inlist:20",
                Class::Honoured("sc".to_owned()),
            ),
            line(
                "controls",
                "thermohaline_option",
                "'Kippenhahn'",
                "inlist:21",
                Class::Honoured("th".to_owned()),
            ),
            line(
                "controls",
                "phase_separation_option",
                "'CO'",
                "inlist:22",
                Class::Honoured("ps".to_owned()),
            ),
            line(
                "controls",
                "atm_option",
                "'table'",
                "inlist:30",
                Class::Honoured("atm".to_owned()),
            ),
            line(
                "controls",
                "atm_table",
                "'WD_tau_25'",
                "inlist:31",
                Class::Honoured("tbl".to_owned()),
            ),
            line(
                "controls",
                "atm_t_tau_relation",
                "'Eddington'",
                "inlist:32",
                Class::Honoured("rel".to_owned()),
            ),
            line(
                "controls",
                "atm_t_tau_opacity",
                "'fixed'",
                "inlist:33",
                Class::Honoured("op".to_owned()),
            ),
            line(
                "controls",
                "atm_off_table_option",
                "''",
                "inlist:34",
                Class::Honoured("off".to_owned()),
            ),
            line(
                "eos",
                "use_freeeos",
                ".true.",
                "inlist:40",
                Class::Honoured("feos".to_owned()),
            ),
            line(
                "eos",
                "use_skye",
                ".false.",
                "inlist:41",
                Class::Honoured("skye".to_owned()),
            ),
            line(
                "eos",
                "use_pc",
                ".true.",
                "inlist:42",
                Class::Honoured("pc".to_owned()),
            ),
            line(
                "eos",
                "use_opal_scvh",
                ".true.",
                "inlist:43",
                Class::Honoured("opal".to_owned()),
            ),
            line(
                "eos",
                "skye_solid_mixing_rule",
                "'Ogata'",
                "inlist:44",
                Class::Honoured("rule".to_owned()),
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let case = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.8),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = case.receipt_expectations();
    assert_eq!(exps.len(), 14);
    let get = |name: &str| {
        exps.iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing expectation for {name}"))
    };
    assert_eq!(get("change_initial_net").value, ReceiptValue::Present);
    assert_eq!(
        get("semiconvection_option").value,
        ReceiptValue::Str("langer_85".to_owned())
    );
    assert_eq!(
        get("thermohaline_option").value,
        ReceiptValue::Str("kippenhahn".to_owned())
    );
    assert_eq!(
        get("phase_separation_option").value,
        ReceiptValue::Str("co".to_owned())
    );
    assert_eq!(
        get("atm_option").value,
        ReceiptValue::Str("table".to_owned())
    );
    assert_eq!(
        get("atm_table").value,
        ReceiptValue::Str("wd_tau_25".to_owned())
    );
    assert_eq!(
        get("atm_t_tau_relation").value,
        ReceiptValue::Str("eddington".to_owned())
    );
    assert_eq!(
        get("atm_t_tau_opacity").value,
        ReceiptValue::Str("fixed".to_owned())
    );
    assert_eq!(
        get("atm_off_table_option").value,
        ReceiptValue::Str(String::new())
    );
    assert_eq!(get("use_freeeos").value, ReceiptValue::Bool(true));
    assert_eq!(get("use_skye").value, ReceiptValue::Bool(false));
    assert_eq!(get("use_pc").value, ReceiptValue::Bool(true));
    assert_eq!(get("use_opal_scvh").value, ReceiptValue::Bool(true));
    assert_eq!(
        get("skye_solid_mixing_rule").value,
        ReceiptValue::Str("ogata".to_owned())
    );

    // Turned-off change_initial_net is skipped just like change_net.
    let off_case = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.8),
        stops: CaseStops::default(),
        report: Report {
            header: PathBuf::from("inlist"),
            lines: vec![line(
                "star_job",
                "change_initial_net",
                ".false.",
                "inlist:10",
                Class::Honoured("off".to_owned()),
            )],
            allowed: Vec::new(),
            absent: Vec::new(),
            replacements: Vec::new(),
            warnings: Vec::new(),
            live_dangerously: false,
        },
        start_model: None,
    };
    assert!(off_case.receipt_expectations().is_empty());

    let (r, u) = receipt_coverage::coverage_counts();
    assert_eq!(r, 143);
    assert_eq!(u, 897);
    let seen_r: std::collections::HashSet<_> =
        receipt_coverage::RECEIPTED_CONTROLS
            .iter()
            .map(|c| (c.group, c.name))
            .collect();
    let seen_u: std::collections::HashSet<_> =
        receipt_coverage::UNRECEIPTED_HONOURED
            .iter()
            .map(|c| (c.group, c.name))
            .collect();
    assert_eq!(seen_r.len(), r);
    assert_eq!(seen_u.len(), u);
    assert!(seen_r.is_disjoint(&seen_u));
}

#[test]
fn receipt_expectations_include_batch3_kap_v_domega_z_tau_and_min_d_mix() {
    use spyres_next_lab::intake::receipt_coverage::{
        RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
    };
    use spyres_next_star::receipts::ReceiptValue;

    assert_eq!(RECEIPTED_CONTROLS.len(), 143);
    assert_eq!(UNRECEIPTED_HONOURED.len(), 897);

    let dir = std::env::temp_dir()
        .join(format!("spyres_batch3_rcpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let inlist = dir.join("inlist_b3");
    std::fs::write(
        &inlist,
        "&star_job\n\
           change_v_flag = .true.\n\
           new_v_flag = .true.\n\
           change_initial_z = .true.\n\
           new_z = 0.014d0\n\
           set_tau_factor = .true.\n\
           set_to_this_tau_factor = 1.5d0\n\
         /\n\
         &kap\n\
           kap_file_prefix = 'a09'\n\
           kap_lowt_prefix = 'lowT_fa05_a09p'\n\
           kap_co_prefix = 'a09_co'\n\
           use_type2_opacities = .false.\n\
         /\n\
         &controls\n\
           set_min_d_mix = .true.\n\
         /\n",
    )
    .expect("write inlist");
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let cfg = CaseConfig::read(&inlist, &mesa).expect("read inlist");
    let exps = cfg.receipt_expectations();
    let _ = std::fs::remove_dir_all(&dir);

    let find = |n: &str| exps.iter().find(|e| e.name == n);
    assert_eq!(
        find("kap_file_prefix").map(|e| &e.value),
        Some(&ReceiptValue::Str("a09".to_owned()))
    );
    assert_eq!(
        find("kap_lowt_prefix").map(|e| &e.value),
        Some(&ReceiptValue::Str("lowt_fa05_a09p".to_owned()))
    );
    assert_eq!(
        find("kap_co_prefix").map(|e| &e.value),
        Some(&ReceiptValue::Str("a09_co".to_owned()))
    );
    assert_eq!(
        find("use_type2_opacities").map(|e| &e.value),
        Some(&ReceiptValue::Bool(false))
    );
    let inlist_z1 = dir.join("inlist_b3_z1");
    std::fs::create_dir_all(&dir).expect("mkdir z1");
    std::fs::write(
        &inlist_z1,
        "&star_job\n/\n&kap\n  use_zbase_for_type1 = .false.\n/\n&controls\n/\n",
    )
        .expect("write z1");
    let cfg_z1 = CaseConfig::read(&inlist_z1, &mesa).expect("read z1");
    let exps_z1 = cfg_z1.receipt_expectations();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        exps_z1
            .iter()
            .find(|e| e.name == "use_zbase_for_type1")
            .map(|e| &e.value),
        Some(&ReceiptValue::Bool(false))
    );
    assert_eq!(
        find("set_min_d_mix").map(|e| &e.value),
        Some(&ReceiptValue::Bool(true))
    );
    assert_eq!(
        find("set_tau_factor").map(|e| &e.value),
        Some(&ReceiptValue::Present)
    );
    assert_eq!(
        find("set_to_this_tau_factor").map(|e| &e.value),
        Some(&ReceiptValue::Float(1.5))
    );
    assert_eq!(
        find("change_v_flag").map(|e| &e.value),
        Some(&ReceiptValue::Present)
    );
    assert_eq!(
        find("new_v_flag").map(|e| &e.value),
        Some(&ReceiptValue::Bool(true))
    );
    assert_eq!(
        find("change_initial_z").map(|e| &e.value),
        Some(&ReceiptValue::Present)
    );
    assert_eq!(
        find("new_z").map(|e| &e.value),
        Some(&ReceiptValue::Float(0.014))
    );
}

#[test]
fn overshoot_scheme_expectation_distinguishes_blank_from_exponential() {
    use spyres_next_star::receipts::ReceiptValue;
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let dir = std::env::temp_dir()
        .join(format!("spyres_ov_scheme_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let blank = dir.join("inlist_blank");
    std::fs::write(
        &blank,
        "&star_job\n/\n&controls\n\
           overshoot_scheme(1) = ''\n\
           overshoot_zone_type(1) = 'burn_H'\n\
           overshoot_f(1) = 0.014d0\n\
         /\n",
    )
    .expect("write blank");
    let cfg_blank = CaseConfig::read(&blank, &mesa).expect("read blank");
    let exps_blank = cfg_blank.receipt_expectations();
    assert_eq!(
        exps_blank
            .iter()
            .find(|e| e.name == "overshoot_scheme")
            .map(|e| &e.value),
        Some(&ReceiptValue::Str(String::new()))
    );

    let active = dir.join("inlist_exp");
    std::fs::write(
        &active,
        "&star_job\n/\n&controls\n\
           overshoot_scheme(1) = 'exponential'\n\
           overshoot_zone_type(1) = 'burn_H'\n\
           overshoot_zone_loc(1) = 'core'\n\
           overshoot_bdy_loc(1) = 'top'\n\
           overshoot_f(1) = 0.014d0\n\
           overshoot_f0(1) = 0.004d0\n\
         /\n",
    )
    .expect("write active");
    let cfg_active = CaseConfig::read(&active, &mesa).expect("read active");
    let exps_active = cfg_active.receipt_expectations();
    assert_eq!(
        exps_active
            .iter()
            .find(|e| e.name == "overshoot_scheme")
            .map(|e| &e.value),
        Some(&ReceiptValue::Present)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn seconds_for_initial_dt_does_not_expect_default_years_for_initial_dt() {
    let report = Report {
        header: PathBuf::from("inlist_add_he_layer_header"),
        lines: vec![
            line(
                "star_job",
                "set_initial_dt",
                ".true.",
                "inlist_add_he_layer:25",
                Class::Borrowed("start state".to_owned()),
            ),
            line(
                "star_job",
                "seconds_for_initial_dt",
                "1d-8",
                "inlist_add_he_layer:26",
                Class::Borrowed("start state".to_owned()),
            ),
            line(
                "star_job",
                "years_for_initial_dt",
                "-1",
                "default",
                Class::Borrowed("start state".to_owned()),
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let case = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.8),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = case.receipt_expectations();
    assert!(
        exps.iter().all(|e| e.name != "years_for_initial_dt"),
        "unexpected years_for_initial_dt expectation: {exps:?}"
    );
}

#[test]
fn receipt_expectations_include_batch4_relax_tau_core_irrad_omega_and_center() {
    use spyres_next_lab::intake::receipt_coverage::{
        RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
    };
    use spyres_next_lab::intake::CaseConfig;
    use spyres_next_star::receipts::ReceiptValue;

    assert_eq!(
        spyres_next_lab::intake::receipt_coverage::coverage_counts(),
        (RECEIPTED_CONTROLS.len(), UNRECEIPTED_HONOURED.len())
    );

    let hline =
        |g, n, v, s| line(g, n, v, s, Class::Honoured("test".to_owned()));
    let report = spyres_next_lab::intake::Report {
        header: std::path::PathBuf::from("inlist"),
        lines: vec![
            hline("star_job", "set_initial_tau_factor", ".true.", "inlist:1"),
            hline("star_job", "relax_initial_tau_factor", ".true.", "inlist:2"),
            hline("star_job", "relax_to_this_tau_factor", "10d0", "inlist:3"),
            hline("star_job", "relax_core", ".true.", "inlist:4"),
            hline("star_job", "relax_initial_core", ".false.", "inlist:5"),
            hline("star_job", "new_core_mass", "0.2d0", "inlist:6"),
            hline("star_job", "relax_core_years_for_dt", "1d0", "inlist:7"),
            hline(
                "star_job",
                "relax_initial_irradiation",
                ".true.",
                "inlist:8",
            ),
            hline("star_job", "relax_irradiation_min_steps", "20", "inlist:9"),
            hline(
                "star_job",
                "relax_irradiation_max_yrs_dt",
                "1d0",
                "inlist:10",
            ),
            hline("star_job", "relax_to_this_irrad_flux", "1d8", "inlist:11"),
            hline(
                "star_job",
                "set_initial_surface_rotation_v",
                ".true.",
                "inlist:12",
            ),
            hline("star_job", "new_surface_rotation_v", "50d0", "inlist:13"),
            hline("star_job", "set_initial_omega", ".false.", "inlist:14"),
            hline("star_job", "new_omega", "1d-5", "inlist:15"),
            hline(
                "star_job",
                "near_zams_relax_omega_div_omega_crit",
                ".true.",
                "inlist:16",
            ),
            hline("star_job", "relax_omega_max_yrs_dt", "1d4", "inlist:17"),
            hline(
                "star_job",
                "remove_initial_center_by_temperature",
                "2d6",
                "inlist:18",
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let cfg = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.89),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = cfg.receipt_expectations();
    let get = |n: &str| {
        exps.iter()
            .find(|e| e.name == n)
            .unwrap_or_else(|| panic!("missing expectation {n}: {exps:?}"))
    };
    assert_eq!(
        get("set_initial_tau_factor").value,
        ReceiptValue::Bool(true)
    );
    assert_eq!(
        get("set_initial_surface_rotation_v").value,
        ReceiptValue::Bool(true)
    );
    assert_eq!(
        get("relax_omega_max_yrs_dt").value,
        ReceiptValue::Float(1.0e4)
    );
    assert!(get("relax_omega_max_yrs_dt").waiting_on.is_some());
    assert_eq!(
        get("remove_initial_center_by_temperature").value,
        ReceiptValue::Float(2.0e6)
    );
    // Not claimed yet: the relaxation starts do not record these before the
    // first check, so they stay on the list warned about by name.
    for unclaimed in [
        "relax_initial_tau_factor",
        "relax_to_this_tau_factor",
        "relax_core",
        "new_core_mass",
        "relax_core_years_for_dt",
        "relax_initial_irradiation",
        "relax_irradiation_min_steps",
        "relax_irradiation_max_yrs_dt",
        "relax_to_this_irrad_flux",
        "new_surface_rotation_v",
    ] {
        assert!(
            exps.iter().all(|e| e.name != unclaimed),
            "unexpected {unclaimed}"
        );
    }
    // Disabled / inactive entries must not be expected.
    for absent in ["relax_initial_core", "set_initial_omega", "new_omega"] {
        assert!(exps.iter().all(|e| e.name != absent), "unexpected {absent}");
    }
}

#[test]
fn receipt_expectations_include_batch7_lifecycle_and_3a() {
    use spyres_next_lab::intake::receipt_coverage::{
        RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
    };
    use spyres_next_lab::intake::CaseConfig;
    use spyres_next_star::receipts::ReceiptValue;

    assert_eq!(
        spyres_next_lab::intake::receipt_coverage::coverage_counts(),
        (RECEIPTED_CONTROLS.len(), UNRECEIPTED_HONOURED.len())
    );

    let hline =
        |g, n, v, s| line(g, n, v, s, Class::Honoured("test".to_owned()));
    let report = spyres_next_lab::intake::Report {
        header: std::path::PathBuf::from("inlist"),
        lines: vec![
            hline("star_job", "load_saved_model", ".true.", "inlist:1"),
            hline("star_job", "load_model_filename", "'start.mod'", "inlist:2"),
            hline(
                "star_job",
                "save_model_when_terminate",
                ".true.",
                "inlist:3",
            ),
            hline("star_job", "save_model_filename", "'final.mod'", "inlist:4"),
            hline("star_job", "set_initial_age", ".true.", "inlist:5"),
            hline("star_job", "set_initial_model_number", ".true.", "inlist:6"),
            hline("star_job", "set_initial_dt", ".true.", "inlist:7"),
            hline(
                "star_job",
                "set_initial_cumulative_energy_error",
                ".true.",
                "inlist:8",
            ),
            hline(
                "star_job",
                "set_uniform_initial_composition",
                ".true.",
                "inlist:9",
            ),
            hline("star_job", "create_initial_model", ".false.", "inlist:10"),
            hline("star_job", "use_3a_fl87", ".true.", "inlist:11"),
            hline(
                "controls",
                "relax_hard_limits_after_retry",
                ".true.",
                "inlist:12",
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let cfg = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.89),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = cfg.receipt_expectations();
    let get = |n: &str| {
        exps.iter()
            .find(|e| e.name == n)
            .unwrap_or_else(|| panic!("missing expectation {n}: {exps:?}"))
    };
    assert_eq!(get("load_saved_model").value, ReceiptValue::Bool(true));
    assert_eq!(get("load_model_filename").value, ReceiptValue::Present);
    // Not claimed until every runner writes the final model: the binary
    // runner does not yet, so both stay on the list warned about by name.
    for name in ["save_model_when_terminate", "save_model_filename"] {
        assert!(exps.iter().all(|e| e.name != name), "{name}: {exps:?}");
    }
    assert_eq!(get("use_3a_fl87").value, ReceiptValue::Bool(true));
    assert_eq!(
        get("relax_hard_limits_after_retry").value,
        ReceiptValue::Bool(true)
    );
    assert!(exps.iter().all(|e| e.name != "create_initial_model"));
    assert!(exps.iter().all(|e| e.name != "new_cumulative_energy_error"));
}

#[test]
fn receipt_expectations_include_batch5_and_batch6_off_default() {
    use spyres_next_star::receipts::ReceiptValue;

    let hline =
        |g, n, v, s| line(g, n, v, s, Class::Honoured("test".to_owned()));
    let report = Report {
        header: PathBuf::from("inlist"),
        lines: vec![
            hline("controls", "do_premix_heating", ".true.", "inlist:1"),
            hline("controls", "do_phase_separation", ".true.", "inlist:2"),
            hline(
                "controls",
                "do_phase_separation_heating",
                ".true.",
                "inlist:3",
            ),
            hline("controls", "do_starspots", ".true.", "inlist:4"),
            hline("controls", "use_superad_reduction", ".false.", "inlist:5"),
            hline(
                "controls",
                "use_time_centered_eps_grav",
                ".true.",
                "inlist:6",
            ),
            hline(
                "controls",
                "include_composition_in_eps_grav",
                ".true.",
                "inlist:7",
            ),
            hline("controls", "remove_mixing_glitches", ".true.", "inlist:8"),
            hline(
                "controls",
                "remove_embedded_semiconvection",
                ".true.",
                "inlist:9",
            ),
            hline(
                "controls",
                "overshoot_zone_type(1)",
                "'burn_H'",
                "inlist:10",
            ),
            hline(
                "controls",
                "predictive_zone_type(1)",
                "'burn_H'",
                "inlist:11",
            ),
            hline("controls", "use_simple_es_for_kap", ".true.", "inlist:12"),
            hline("controls", "use_op_mono_alt_get_kap", ".true.", "inlist:13"),
            hline("kap", "aesopus_filename", "'AESOPUS_AGSS09'", "inlist:14"),
            hline("controls", "screening_mode", "'chugunov'", "inlist:15"),
            hline("controls", "stop_at_phase_c_burn", ".true.", "inlist:16"),
            hline("controls", "stop_at_phase_ne_burn", ".true.", "inlist:17"),
            hline("controls", "stop_at_phase_o_burn", ".true.", "inlist:18"),
            hline("controls", "stop_at_phase_tp_agb", ".true.", "inlist:19"),
            hline("controls", "stop_near_zams", ".true.", "inlist:20"),
            hline("controls", "use_other_alpha_mlt", ".true.", "inlist:21"),
            hline(
                "controls",
                "use_dprad_dm_form_of_t_gradient_eqn",
                ".false.",
                "inlist:22",
            ),
            hline("controls", "use_momentum_outer_bc", ".false.", "inlist:23"),
            hline(
                "controls",
                "use_compression_outer_bc",
                ".false.",
                "inlist:24",
            ),
            hline(
                "controls",
                "use_fixed_vsurf_outer_bc",
                ".false.",
                "inlist:25",
            ),
            hline("controls", "use_other_wind", ".false.", "inlist:26"),
            hline("controls", "atm_irradiated_opacity", "'fixed'", "inlist:27"),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let case = CaseConfig {
        config: StarConfig::new("basic.net", 0.02, 1.8),
        stops: CaseStops::default(),
        report,
        start_model: None,
    };
    let exps = case.receipt_expectations();
    let get = |n: &str| {
        exps.iter()
            .find(|e| e.name == n)
            .unwrap_or_else(|| panic!("missing expectation {n}: {exps:?}"))
    };
    for name in [
        "do_premix_heating",
        "do_phase_separation",
        "do_phase_separation_heating",
        "do_starspots",
        "use_time_centered_eps_grav",
        "include_composition_in_eps_grav",
        "remove_mixing_glitches",
        "remove_embedded_semiconvection",
        "use_simple_es_for_kap",
        "use_op_mono_alt_get_kap",
        "stop_at_phase_c_burn",
        "stop_at_phase_ne_burn",
        "stop_at_phase_o_burn",
        "stop_at_phase_tp_agb",
        "use_other_alpha_mlt",
    ] {
        assert_eq!(get(name).value, ReceiptValue::Bool(true), "{name}");
    }
    assert!(exps.iter().all(|e| e.name != "stop_near_zams"), "unclaimed");
    for name in [
        "use_superad_reduction",
        "use_dprad_dm_form_of_t_gradient_eqn",
        "use_momentum_outer_bc",
        "use_compression_outer_bc",
        "use_fixed_vsurf_outer_bc",
        "use_other_wind",
    ] {
        assert_eq!(get(name).value, ReceiptValue::Bool(false), "{name}");
    }
    assert_eq!(get("overshoot_zone_type").value, ReceiptValue::Present);
    assert_eq!(get("predictive_zone_type").value, ReceiptValue::Present);
    assert_eq!(
        get("aesopus_filename").value,
        ReceiptValue::Str("aesopus_agss09".to_owned())
    );
    assert_eq!(
        get("screening_mode").value,
        ReceiptValue::Str("chugunov".to_owned())
    );
    assert_eq!(
        get("atm_irradiated_opacity").value,
        ReceiptValue::Str("fixed".to_owned())
    );
}

#[test]
fn receipt_batch8_counts_rsp_mismatch_and_cli_intake() {
    use spyres_next_lab::intake::receipt_coverage::{
        RECEIPTED_CONTROLS, UNRECEIPTED_HONOURED,
    };
    use spyres_next_lab::star_run::check_rsp_receipts;
    use spyres_next_star::receipts::{
        Expectation, ReceiptHandle, FINDING_MISMATCH,
    };

    assert_eq!(
        spyres_next_lab::intake::receipt_coverage::coverage_counts(),
        (RECEIPTED_CONTROLS.len(), UNRECEIPTED_HONOURED.len())
    );
    for (group, name) in [
        ("controls", "mlt_make_surface_no_mixing"),
        ("controls", "op_mono_method"),
        ("controls", "use_other_cgrav"),
        ("controls", "use_other_mesh_delta_coeff_factor"),
        ("eos", "use_simple_skye_blends"),
        ("star_job", "near_zams_relax_initial_surface_rotation_v"),
        ("star_job", "near_zams_relax_omega_div_omega_crit"),
        ("star_job", "remove_center_set_zero_v_center"),
        ("controls", "rsp_relax_initial_model"),
        ("controls", "use_other_rsp_build_model"),
        ("controls", "use_other_rsp_linear_analysis"),
        ("star_job", "create_rsp_model"),
    ] {
        assert!(
            RECEIPTED_CONTROLS
                .iter()
                .any(|c| c.group == group && c.name == name),
            "missing from RECEIPTED_CONTROLS: {group}.{name}"
        );
        assert!(
            UNRECEIPTED_HONOURED
                .iter()
                .all(|c| !(c.group == group && c.name == name)),
            "still in UNRECEIPTED_HONOURED: {group}.{name}"
        );
    }

    // RSP receipt check: happy path + mismatch break tests.
    let exps = vec![
        Expectation {
            group: "star_job",
            name: "create_rsp_model".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:1".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "rsp_relax_initial_model".to_owned(),
            value: ReceiptValue::Bool(false),
            source: "inlist:2".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "use_other_rsp_build_model".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:3".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "use_other_rsp_linear_analysis".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:4".to_owned(),
            waiting_on: None,
        },
    ];
    let rc_ok = ReceiptHandle::new(exps.clone());
    check_rsp_receipts(&rc_ok, true, false, true, true)
        .expect("matching RSP receipts must pass");

    let rc_bad_relax = ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "rsp_relax_initial_model".to_owned(),
        value: ReceiptValue::Bool(false),
        source: "inlist:2".to_owned(),
        waiting_on: None,
    }]);
    let err_relax = check_rsp_receipts(&rc_bad_relax, true, true, false, false)
        .expect_err("mismatched rsp_relax_initial_model must fail");
    assert!(err_relax.contains(FINDING_MISMATCH), "{err_relax}");
    assert!(err_relax.contains("rsp_relax_initial_model"), "{err_relax}");

    let rc_bad_create = ReceiptHandle::new(exps);
    let err_create =
        check_rsp_receipts(&rc_bad_create, false, false, true, true)
            .expect_err("mismatched create_rsp_model must fail");
    assert!(err_create.contains(FINDING_MISMATCH), "{err_create}");
    assert!(err_create.contains("create_rsp_model"), "{err_create}");

    // Off-default built-CLI intake check via CARGO_BIN_EXE_star_run.
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let dir = std::env::temp_dir()
        .join(format!("spyres_b8_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let work = dir.join("work");
    let out = dir.join("out");
    std::fs::create_dir_all(&work).expect("mkdir work");
    std::fs::create_dir_all(&out).expect("mkdir out");
    let timing = mesa.join("star/test_suite/timing");
    std::fs::copy(timing.join("standard_zams.mod"), work.join("zams.mod"))
        .expect("copy zams.mod");
    std::fs::create_dir_all(work.join("src")).expect("mkdir src");
    std::fs::copy(
        timing.join("src/run_star_extras.f90"),
        work.join("src/run_star_extras.f90"),
    )
    .expect("copy run_star_extras.f90");
    let inlist = work.join("inlist_b8");
    std::fs::write(
        &inlist,
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'zams.mod'\n/\n\
         &kap\n  use_type2_opacities = .false.\n/\n\
         &eos\n  use_simple_skye_blends = .true.\n/\n\
         &controls\n  mlt_make_surface_no_mixing = .true.\n/\n",
    )
    .expect("write inlist");
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let output = cmd
        .current_dir(&work)
        .env("MESA_DIR", &mesa)
        .env("STAR_START", "mod")
        .env("STAR_INLISTS", &inlist)
        .args(["-", out.to_str().expect("out str"), "control", "1"])
        .output()
        .expect("run star_run");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let run_txt =
        std::fs::read_to_string(out.join("run.txt")).unwrap_or_default();
    let intake_txt =
        std::fs::read_to_string(out.join("intake.txt")).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "star_run failed:\nstderr:\n{stderr}\nrun.txt:\n{run_txt}"
    );
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
    assert!(
        intake_txt.contains("honoured\t&controls\tmlt_make_surface_no_mixing"),
        "{intake_txt}"
    );
    assert!(
        intake_txt.contains("honoured\t&eos\tuse_simple_skye_blends"),
        "{intake_txt}"
    );
}

#[test]
fn report_summary_and_full_split_used_handed_over_and_start_counts() {
    use spyres_next_lab::intake::receipt_coverage::{
        taken_at, taken_at_counts, TakenAt,
    };

    assert_eq!(taken_at_counts(), (28, 100, 15));
    assert_eq!(taken_at("controls", "hot_wind_scheme"), Some(TakenAt::Used));
    assert_eq!(
        taken_at("controls", "mlt_option"),
        Some(TakenAt::HandedOver)
    );
    assert_eq!(
        taken_at("star_job", "years_for_initial_dt"),
        Some(TakenAt::Start)
    );
    assert_eq!(TakenAt::Used.label(), "used");
    assert_eq!(TakenAt::HandedOver.label(), "handed over");
    assert_eq!(TakenAt::Start.label(), "start");

    let report = Report {
        header: PathBuf::from("inlist"),
        lines: vec![
            line(
                "controls",
                "hot_wind_scheme",
                "'Dutch'",
                "inlist:1",
                Class::Honoured("wind".to_owned()),
            ),
            line(
                "controls",
                "mlt_option",
                "'Cox'",
                "inlist:2",
                Class::Honoured("mlt".to_owned()),
            ),
            line(
                "star_job",
                "years_for_initial_dt",
                "1.0d2",
                "inlist:3",
                Class::Honoured("dt".to_owned()),
            ),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    assert_eq!(report.receipt_taken_counts(), (1, 1, 1));
    let expected = "case receipted by site: used 1, handed over 1, start 1";
    assert!(report.summary().contains(expected), "{}", report.summary());
    assert!(report.full().contains(expected), "{}", report.full());
}

#[test]
fn star_run_warns_by_name_on_unreceipted_user_setting() {
    use std::process::Command;

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let zams = mesa.join("data/star_data/zams_models/zams_z2m2_y28.data");
    assert!(zams.is_file(), "missing {}", zams.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_unrcpt_warn_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90"),
        dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_unreceipted_warn");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           load_saved_model = .false.\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1d-4\n\
         /\n\
         &kap\n\
           use_type2_opacities = .false.\n\
         /\n\
         &controls\n\
           mesh_delta_coeff = 0.8d0\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run unreceipted warn");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt = std::fs::read_to_string(out.join("run.txt")).ok();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "star_run failed: {stderr}");
    let run_txt = run_txt.expect("run.txt written");
    assert!(
        stderr.contains("WARNING [CFG_UNRECEIPTED_SETTING]"),
        "missing warning tag on stderr: {stderr}"
    );
    assert!(
        stderr.contains("accepted; this version does not yet prove at run time that they are used:"),
        "missing summary line on stderr: {stderr}"
    );
    assert_eq!(
        stderr
            .lines()
            .filter(|l| l.contains("CFG_UNRECEIPTED_SETTING"))
            .count(),
        1,
        "stderr should emit exactly one summary line: {stderr}"
    );
    assert!(
        run_txt.contains("WARNING [CFG_UNRECEIPTED_SETTING]"),
        "missing warning tag in run.txt: {run_txt}"
    );
    assert!(
        run_txt.contains("mesh_delta_coeff"),
        "missing mesh_delta_coeff in run.txt: {run_txt}"
    );
    assert!(
        run_txt.contains("accepted; this version does not yet prove at run time that it is used"),
        "missing per-setting wording in run.txt: {run_txt}"
    );
}

#[test]
fn star_run_silent_when_all_user_settings_are_receipted() {
    use std::process::Command;

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let zams = mesa.join("data/star_data/zams_models/zams_z2m2_y28.data");
    assert!(zams.is_file(), "missing {}", zams.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_unrcpt_silent_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90"),
        dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_all_receipted");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           load_saved_model = .false.\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1d-4\n\
         /\n\
         &kap\n\
           use_type2_opacities = .false.\n\
         /\n\
         &controls\n\
           mixing_length_alpha = 2.0d0\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run all receipted");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt = std::fs::read_to_string(out.join("run.txt")).ok();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "star_run failed: {stderr}");
    let run_txt = run_txt.expect("run.txt written");
    assert!(
        !stderr.contains("CFG_UNRECEIPTED_SETTING"),
        "unexpected warning on stderr: {stderr}"
    );
    assert!(
        !run_txt.contains("CFG_UNRECEIPTED_SETTING"),
        "unexpected warning in run.txt: {run_txt}"
    );
}

#[test]
fn pre_ms_relax_with_max_model_number_passes_receipts() {
    use std::process::Command;

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmpl =
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90");
    assert!(tmpl.is_file(), "missing template {}", tmpl.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_prems_maxm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(&tmpl, dir.join("src/run_star_extras.f90"))
        .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_prems_maxm");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .true.\n\
           pre_ms_relax_num_steps = 2\n\
           pre_ms_relax_to_start_radiative_core = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
           use_type2_opacities = .false.\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           max_model_number = 5\n\
           mixing_length_alpha = 2.0d0\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run pre-MS with max_model_number");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let run_txt =
        std::fs::read_to_string(out.join("run.txt")).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "star_run failed: {stderr}\n{run_txt}");
    assert!(
        !stderr.contains("CFG_RECEIPT")
            && !stderr.contains("receipt check failed")
            && !run_txt.contains("CFG_RECEIPT")
            && !run_txt.contains("receipt check failed"),
        "unexpected receipt failure: stderr={stderr}\nrun_txt={run_txt}"
    );
}
