// SPDX-License-Identifier: GPL-3.0-or-later
//! Verifies that special rate tables outside the active network are accepted
//! without error, carried on [`RunOutput::unused_special_rates`], and named in
//! single-star `run.txt`, while typo / unparseable handles remain an error
//! (`rates/private/rates_initialize.f90:632-662`).

use spyres_next_lab::star_run::format_unused_special_rates_line;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::evolve;
use spyres_next_star::species::StarNetwork;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

#[test]
fn format_unused_special_rates_line_omits_when_empty_and_lists_unused() {
    assert_eq!(format_unused_special_rates_line("nco.net", &[]), None);
    let line = format_unused_special_rates_line(
        "basic.net",
        &[String::from("r_c14_ag_o18"), String::from("r_n14_wk_c14")],
    )
    .expect("non-empty unused list must format a run.txt line");
    assert_eq!(
        line,
        "unused_special_rates: r_c14_ag_o18, r_n14_wk_c14 (not in active net basic.net)"
    );
}

#[test]
fn evolve_records_unused_special_rates_on_active_net_and_rejects_typo() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.special_rates.tables = vec![
        (
            String::from("r_c14_ag_o18"),
            String::from("c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
        ),
        (
            String::from("r_c12_ag_o16"),
            String::from("c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
        ),
    ];

    let net =
        StarNetwork::for_config(&cfg).expect("mixed special rates must build");
    assert_eq!(net.network().unused_special_rates(), &["r_c14_ag_o18"]);

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e6 * YEAR;
    let out = evolve::<Exact>(&cfg, start, 0.0, 1, |_, _, _| {})
        .expect("evolve with valid non-net special rate must succeed");
    assert_eq!(out.unused_special_rates, vec![String::from("r_c14_ag_o18")]);
    assert_eq!(
        format_unused_special_rates_line(
            &cfg.net_name,
            &out.unused_special_rates
        )
        .as_deref(),
        Some(
            "unused_special_rates: r_c14_ag_o18 (not in active net basic.net)"
        )
    );

    let mut bad_cfg = StarConfig::new("basic.net", 0.02, 1.89);
    bad_cfg.special_rates.tables = vec![(
        String::from("r_bogus_ag_o18"),
        String::from("c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
    )];
    let err = StarNetwork::for_config(&bad_cfg)
        .expect_err("typo handle must fail StarNetwork::for_config");
    assert!(
        err.contains("r_bogus_ag_o18"),
        "expected typo name in error: {err}"
    );
}

#[test]
fn star_run_cli_writes_unused_special_rates_to_run_txt_and_rejects_typo() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir().join(format!(
        "spyres_unused_special_rates_{}",
        std::process::id()
    ));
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

    // 1. Valid non-net handle (`r_c14_ag_o18`) + active handle (`r_c12_ag_o16`)
    // on `basic.net`: succeeds and `run.txt` names ONLY the unused handle.
    let inlist_ok = case_dir.join("inlist_unused_ok");
    std::fs::write(
        &inlist_ok,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
           reaction_for_special_factor(1) = 'r_c14_ag_o18'\n\
           filename_of_special_rate(1) = 'c12ag_deboer_sigma_0p0_2000_Tgrid.dat'\n\
           reaction_for_special_factor(2) = 'r_c12_ag_o16'\n\
           filename_of_special_rate(2) = 'c12ag_deboer_sigma_0p0_2000_Tgrid.dat'\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n/\n",
    )
    .expect("write inlist_ok");
    let out_ok = tmp.join("out_ok");
    std::fs::create_dir_all(&out_ok).expect("mkdir out_ok");
    let st_ok = std::process::Command::new(bin)
        .env("STAR_INLISTS", &inlist_ok)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", &mesa)
        .args(["-", out_ok.to_str().expect("out_ok"), "control", "1"])
        .output()
        .expect("run star_run ok");
    let stdout_ok = String::from_utf8_lossy(&st_ok.stdout);
    let stderr_ok = String::from_utf8_lossy(&st_ok.stderr);
    assert!(
        st_ok.status.success(),
        "star_run failed on valid non-net handle:\nstdout:\n{stdout_ok}\nstderr:\n{stderr_ok}"
    );
    let run_txt =
        std::fs::read_to_string(out_ok.join("run.txt")).expect("read run.txt");
    let unused_line = run_txt
        .lines()
        .find(|l| l.starts_with("unused_special_rates: "))
        .unwrap_or_else(|| {
            panic!("missing unused_special_rates line in run.txt:\n{run_txt}")
        });
    assert_eq!(
        unused_line,
        "unused_special_rates: r_c14_ag_o18 (not in active net basic.net)"
    );

    // 2. Typo / unparseable handle fails loudly.
    let inlist_bad = case_dir.join("inlist_unused_bad");
    std::fs::write(
        &inlist_bad,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
           reaction_for_special_factor(1) = 'r_bogus_ag_o18'\n\
           filename_of_special_rate(1) = 'c12ag_deboer_sigma_0p0_2000_Tgrid.dat'\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n/\n",
    )
    .expect("write inlist_bad");
    let out_bad = tmp.join("out_bad");
    std::fs::create_dir_all(&out_bad).expect("mkdir out_bad");
    let st_bad = std::process::Command::new(bin)
        .env("STAR_INLISTS", &inlist_bad)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", &mesa)
        .args(["-", out_bad.to_str().expect("out_bad"), "control", "1"])
        .output()
        .expect("run star_run bad");
    let stderr_bad = String::from_utf8_lossy(&st_bad.stderr);
    assert!(
        !st_bad.status.success(),
        "star_run must fail on typo handle 'r_bogus_ag_o18'"
    );
    assert!(
        stderr_bad.contains("r_bogus_ag_o18"),
        "stderr must name typo handle: {stderr_bad}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
