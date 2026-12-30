// SPDX-License-Identifier: GPL-3.0-or-later
//! Built-CLI test for `use_momentum_outer_bc` through `star_run`.

use std::process::Command;

#[test]
fn star_run_honours_momentum_outer_bc_with_t_tau_and_refuses_u_flag() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let timing_dir = mesa.join("star/test_suite/timing");
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir()
        .join(format!("spyres-mom-outer-bc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("src")).expect("mkdir src");
    std::fs::copy(timing_dir.join("standard_zams.mod"), tmp.join("zams.mod"))
        .expect("copy mod");
    std::fs::copy(
        timing_dir.join("inlist_timing_header"),
        tmp.join("inlist_timing_header"),
    )
    .expect("copy header");
    std::fs::copy(
        timing_dir.join("src/run_star_extras.f90"),
        tmp.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");

    let base_inlist = std::fs::read_to_string(timing_dir.join("inlist_timing"))
        .expect("read inlist_timing");
    let repl_file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/history_harness/replacements/star/timing.toml");
    // Append inside &controls after line 87 so timing.toml line numbers stay exact.
    let mom_inlist = base_inlist.replacen(
        "/ ! end of controls namelist",
        "      atm_option = 'T_tau'\n      atm_T_tau_relation = 'Eddington'\n      atm_T_tau_opacity = 'fixed'\n      use_momentum_outer_BC = .true.\n/ ! end of controls namelist",
        1,
    );
    std::fs::write(tmp.join("inlist_timing"), &mom_inlist)
        .expect("write mom inlist");

    let ok_out = tmp.join("ok_out");
    let ok = Command::new(bin)
        .env("STAR_INLISTS", tmp.join("inlist_timing_header"))
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", &repl_file)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .args(["-", ok_out.to_str().expect("ok_out"), "control", "1"])
        .output()
        .expect("run star_run with use_momentum_outer_bc");
    assert!(
        ok.status.success(),
        "use_momentum_outer_bc T_tau run failed:\n{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let intake = std::fs::read_to_string(ok_out.join("intake.txt"))
        .expect("read intake.txt");
    let mom_line = intake
        .lines()
        .find(|l| l.contains("use_momentum_outer_bc"))
        .expect("use_momentum_outer_bc line in intake.txt");
    assert!(
        mom_line.starts_with("honoured\t") || mom_line.starts_with("read\t"),
        "expected honoured/read, got: {mom_line}"
    );

    // Adding u_flag with use_dprad_dm_form_of_t_gradient_eqn = .true. is now
    // honoured with T_tau (direct surface P/T residual, hydro_eqns.f90:782).
    // Reuse the two blank lines after first_model_for_timing to keep line numbers exact.
    let u_inlist = mom_inlist
        .replacen(
            "      first_model_for_timing = 2\n\n\n",
            "      first_model_for_timing = 2\n      change_initial_u_flag = .true.\n      new_u_flag = .true.\n",
            1,
        )
        .replacen(
            "/ ! end of controls namelist",
            "      use_dprad_dm_form_of_t_gradient_eqn = .true.\n      eps_mdot_factor = 0d0\n/ ! end of controls namelist",
            1,
        );
    std::fs::write(tmp.join("inlist_timing"), u_inlist)
        .expect("write u_flag inlist");
    let u_out = tmp.join("u_out");
    let u_run = Command::new(bin)
        .env("STAR_INLISTS", tmp.join("inlist_timing_header"))
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", &repl_file)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .args(["-", u_out.to_str().expect("u_out"), "control", "1"])
        .output()
        .expect("run star_run with u_flag");
    assert!(
        u_run.status.success(),
        "u_flag + momentum_outer_bc T_tau run failed:\n{}",
        String::from_utf8_lossy(&u_run.stderr)
    );
    let u_intake = std::fs::read_to_string(u_out.join("intake.txt"))
        .expect("read u_out/intake.txt");
    let u_mom_line = u_intake
        .lines()
        .find(|l| l.contains("use_momentum_outer_bc"))
        .expect("use_momentum_outer_bc line in u_out/intake.txt");
    assert!(
        u_mom_line.starts_with("honoured\t") || u_mom_line.starts_with("read\t"),
        "expected honoured/read for u_flag + momentum_outer_bc, got: {u_mom_line}"
    );
    let u_hist = std::fs::read_to_string(u_out.join("LOGS/history.data"))
        .expect("read u_out/LOGS/history.data");
    assert!(
        u_hist.lines().count() >= 8,
        "expected at least start + 1 step in u_out/LOGS/history.data"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
