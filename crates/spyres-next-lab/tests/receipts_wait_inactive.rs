// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end 2-step CLI regression checks for receipt rows marked `wait`
//! when set in their inactive forms (`#2432`).

use std::path::Path;

fn stage_timing_case(
    tmp: &Path,
    mesa: &Path,
    inlist_name: &str,
    inlist_body: &str,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let _ = std::fs::remove_dir_all(tmp);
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
    let inlist = case_dir.join(inlist_name);
    std::fs::write(&inlist, inlist_body).expect("write inlist");
    let out = tmp.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    (inlist, out)
}

fn run_two_steps(mesa: &Path, inlist: &Path, out: &Path) -> (String, String) {
    let bin = env!("CARGO_BIN_EXE_star_run");
    let st = std::process::Command::new(bin)
        .current_dir(out)
        .env("STAR_INLISTS", inlist)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", mesa)
        .args(["-", out.to_str().expect("out"), "control", "2"])
        .output()
        .expect("run star_run");
    let stdout = String::from_utf8_lossy(&st.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&st.stderr).into_owned();
    assert!(
        st.status.success(),
        "star_run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(!stderr.contains("CFG_RECEIPT_"), "{stderr}");
    assert!(!stderr.contains("receipt missing"), "{stderr}");
    (stdout, stderr)
}

#[test]
fn star_run_cli_with_inactive_wait_rows_runs_two_steps() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmp = std::env::temp_dir()
        .join(format!("spyres_wait_inactive_cli_{}", std::process::id()));
    let body = "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
           required_termination_code_string = ''\n\
           save_model_when_terminate = .false.\n\
           save_model_filename = 'unused.mod'\n\
           auto_extend_net = .false.\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n\
           predictive_mix(1) = .false.\n\
           predictive_zone_type(1) = 'any'\n\
           predictive_superad_thresh(1) = 0.01d0\n\
           overshoot_scheme(1) = ''\n\
           overshoot_zone_type(1) = 'burn_H'\n\
           overshoot_f(1) = 0.016d0\n\
           cool_wind_rgb_scheme = ''\n\
           cool_wind_agb_scheme = ''\n\
           hot_wind_scheme = ''\n\
           do_conv_premix = .false.\n\
           do_phase_separation = .false.\n\
           use_Ledoux_criterion = .false.\n\
           remove_mixing_glitches = .false.\n\
           op_split_burn = .false.\n\
           use_other_torque = .false.\n\
           use_other_adjust_mdot = .false.\n\
           use_other_alpha_mlt = .false.\n\
           use_accreted_material_j = .false.\n\
         /\n";
    let (inlist, out) =
        stage_timing_case(&tmp, &mesa, "inlist_wait_inactive", body);
    let _ = run_two_steps(&mesa, &inlist, &out);
    assert!(
        !out.join("unused.mod").exists(),
        "save_model_when_terminate = .false. must not write unused.mod"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn star_run_cli_with_overshoot_omitted_scheme_runs_two_steps() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmp = std::env::temp_dir().join(format!(
        "spyres_wait_overshoot_omitted_{}",
        std::process::id()
    ));
    let body = "&star_job\n\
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
           overshoot_zone_type(1) = 'burn_H'\n\
           overshoot_f(1) = 0.016d0\n\
         /\n";
    let (inlist, out) =
        stage_timing_case(&tmp, &mesa, "inlist_overshoot_omitted", body);
    let _ = run_two_steps(&mesa, &inlist, &out);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn star_run_cli_with_save_model_when_terminate_waits_past_step_one() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmp = std::env::temp_dir()
        .join(format!("spyres_wait_save_model_{}", std::process::id()));
    let body = "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_age = .true.\n\
           initial_age = 0\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 'end.mod'\n\
         /\n\
         &eos\n/\n\
         &kap\n\
           Zbase = 0.02d0\n\
           kap_file_prefix = 'gs98'\n\
         /\n\
         &controls\n/\n";
    let (inlist, out) =
        stage_timing_case(&tmp, &mesa, "inlist_save_model", body);
    let _ = run_two_steps(&mesa, &inlist, &out);
    assert!(
        out.join("end.mod").is_file(),
        "save_model_when_terminate = .true. should write end.mod at stop"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
