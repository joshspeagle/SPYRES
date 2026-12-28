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
