// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake regression test for `hb_limit` (`hb_2M`) and
//! `he_layer_mass_lower_limit` (`R_CrB_star`).

use spyres_next_lab::intake::{CaseConfig, Class};

#[test]
fn hb_limit_and_he_layer_mass_lower_limit_are_honoured_by_intake() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_stop_limits_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let inlist = dir.join("inlist_stops");
    std::fs::write(
        &inlist,
        "&star_job\n/\n&eos\n/\n&kap\n/\n&controls\n\
           HB_limit = 0.98d0\n\
           he_layer_mass_lower_limit = 0.45d0\n\
         /\n",
    )
    .expect("write inlist");
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let cfg = CaseConfig::read(&inlist, &mesa).expect("read inlist");
    let _ = std::fs::remove_dir_all(&dir);

    for name in ["hb_limit", "he_layer_mass_lower_limit"] {
        let line = cfg
            .report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .unwrap_or_else(|| panic!("missing line for {name}"));
        assert!(
            matches!(line.class, Class::Honoured(_)),
            "expected {name} Honoured, got {:?}",
            line.class
        );
    }
    let stop_names: Vec<&str> = cfg
        .config
        .stops
        .conditions()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert!(stop_names.contains(&"hb_limit"), "{stop_names:?}");
    assert!(
        stop_names.contains(&"he_layer_mass_lower_limit"),
        "{stop_names:?}"
    );
}

#[test]
fn star_run_cli_accepts_and_honours_hb_and_he_layer_stop_limits() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir()
        .join(format!("spyres_stop_limits_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let case_dir = tmp.join("case");
    std::fs::create_dir_all(case_dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        case_dir.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");
    std::fs::copy(
        mesa.join("star/test_suite/timing/standard_zams.mod"),
        case_dir.join("zams.mod"),
    )
    .expect("copy zams.mod");
    let inlist = case_dir.join("inlist_stops");
    std::fs::write(
        &inlist,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n\
           HB_limit = 0.98d0\n\
           he_layer_mass_lower_limit = 0.45d0\n\
         /\n",
    )
    .expect("write inlist");
    let out = tmp.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    let st = std::process::Command::new(bin)
        .env("STAR_INLISTS", &inlist)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("out"), "control", "1"])
        .output()
        .expect("run star_run");
    let stderr = String::from_utf8_lossy(&st.stderr);
    assert!(st.status.success(), "star_run failed:\n{stderr}");
    assert!(!stderr.contains("CFG_RECEIPT_"), "{stderr}");
    let intake =
        std::fs::read_to_string(out.join("intake.txt")).expect("intake.txt");
    for (name, val) in [
        ("hb_limit", "9.8e-1"),
        ("he_layer_mass_lower_limit", "4.5e-1"),
    ] {
        let line = intake
            .lines()
            .find(|l| l.contains(name) && l.contains("controls"))
            .unwrap_or_else(|| {
                panic!("missing {name} in intake.txt:\n{intake}")
            });
        assert!(
            line.starts_with("read\t") || line.starts_with("honoured\t"),
            "expected read or honoured: {line}"
        );
        assert!(line.contains(val), "expected off-default {val}: {line}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn star_run_cli_with_empty_required_termination_code_runs_past_step_one() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir()
        .join(format!("spyres_empty_req_term_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let case_dir = tmp.join("case");
    std::fs::create_dir_all(case_dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        case_dir.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");
    std::fs::copy(
        mesa.join("star/test_suite/timing/standard_zams.mod"),
        case_dir.join("zams.mod"),
    )
    .expect("copy zams.mod");
    let inlist = case_dir.join("inlist_empty_req");
    std::fs::write(
        &inlist,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
           required_termination_code_string = ''\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n/\n",
    )
    .expect("write inlist");
    let out = tmp.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    let st = std::process::Command::new(bin)
        .env("STAR_INLISTS", &inlist)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("out"), "control", "2"])
        .output()
        .expect("run star_run");
    let stdout = String::from_utf8_lossy(&st.stdout);
    let stderr = String::from_utf8_lossy(&st.stderr);
    assert!(
        st.status.success(),
        "star_run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(!stderr.contains("CFG_RECEIPT_"), "{stderr}");
    assert!(!stderr.contains("receipt missing"), "{stderr}");
    let run_txt =
        std::fs::read_to_string(out.join("run.txt")).expect("run.txt");
    let own_lines: Vec<&str> = run_txt
        .lines()
        .filter(|l| l.starts_with("own_check "))
        .collect();
    assert_eq!(own_lines.len(), 1, "{run_txt}");
    assert!(
        own_lines[0].contains(" none - no required code"),
        "{}",
        own_lines[0]
    );
    assert!(!own_lines[0].contains("stop_wrong"), "{}", own_lines[0]);
    let stdout_own: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("own_check "))
        .collect();
    assert_eq!(stdout_own, own_lines, "{stdout}");
    let _ = std::fs::remove_dir_all(&tmp);
}
