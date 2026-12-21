// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#147` fail-loudly validation tests for `spyres-binary`.

#![forbid(unsafe_code)]

use spyres_runner::{run_binary_test_suite_case_with_extras};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::inlist::inventory::{BINARY_CONTROLS_SUPPORTED, BINARY_JOB_HEADLESS_GUI, BINARY_JOB_SUPPORTED};
use spyres_binary::inlist::namelist_io::{binary_get_control_namelist, get_binary_control, write_binary_controls};
use spyres_binary::physics::edd_wind::bh_initial_equatorial_mass;
use spyres_binary::physics::mdot_implicit::{ImplicitMdotSolver, ImplicitSolverMode, ImplicitStepAction};
use spyres_binary::physics::roche_deformation::RocheDeformationTables;
use spyres_binary::{BinaryLogsOptions};
use spyres_binary::step::extras::{BinaryExtras, BinaryExtrasAction};
use spyres_binary::system::rlof::eval_scheme_explicit_mdot;
use spyres_binary::system::system::BinarySystem;
use spyres_const::{MSUN, SECYER};
use spyres_schema::upstream_section_keys;
use spyres_star::{load_zams_model, InlistLoadOptions, StarControls, StarError, StarJobControls};

struct TempBinGuard {
    root: PathBuf,
}

impl TempBinGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_bin_147_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp binary dir");
        Self { root }
    }
}

impl Drop for TempBinGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn test_binary_unsupported_unknown_and_headless_pgbinary_validation() {
    let tmp = TempBinGuard::new("schema");
    let unimpl = tmp.root.join("unimpl");
    fs::create_dir_all(&unimpl).expect("mkdir");
    fs::write(
        unimpl.join("inlist"),
        "&binary_controls\n  m1 = 2.0d0\n  not_a_binary_control = 'log'\n/\n",
    )
    .expect("write");
    let err = BinaryInlistControls::from_case_dir(&unimpl)
        .expect_err("unimplemented binary control must fail by default");
    assert!(matches!(err, StarError::InvalidInput(_)));
    assert!(err.to_string().contains("not_a_binary_control"));
    // An unknown name is rejected even when unsupported controls are allowed.
    assert!(BinaryInlistControls::from_case_dir_with_options(
        &unimpl,
        InlistLoadOptions {
            allow_unsupported_controls: true,
            resolution_factor: None,
        },
    )
    .is_err());

    let pg_ok = tmp.root.join("pg_ok");
    fs::create_dir_all(&pg_ok).expect("mkdir");
    fs::write(
        pg_ok.join("inlist"),
        "&binary_job\n  pgbinary_flag = .true.\n/\n\
         &pgbinary\n  pgbinary_interval = 1\n/\n\
         &binary_controls\n  m1 = 1.5d0\n/\n",
    )
    .expect("write");
    assert!(BinaryInlistControls::from_case_dir(&pg_ok).is_ok());

    let pg_bad = tmp.root.join("pg_bad");
    fs::create_dir_all(&pg_bad).expect("mkdir");
    fs::write(
        pg_bad.join("inlist"),
        "&binary_job\n  pgbinary_flag = .true.\n/\n\
         &pgbinary\n  no_such_pgbinary_ctrl = 1\n/\n",
    )
    .expect("write");
    assert!(BinaryInlistControls::from_case_dir(&pg_bad).is_err());

    let pg_inactive = tmp.root.join("pg_inactive");
    fs::create_dir_all(&pg_inactive).expect("mkdir");
    fs::write(
        pg_inactive.join("inlist"),
        "&binary_job\n  pgbinary_flag = .false.\n/\n\
         &pgbinary\n  no_such_pgbinary_ctrl = 1\n  pgbinary_interval = 1\n/\n",
    )
    .expect("write");
    assert!(BinaryInlistControls::from_case_dir(&pg_inactive).is_ok());

    for (sec, list) in [
        ("binary_job", BINARY_JOB_SUPPORTED),
        ("binary_job", BINARY_JOB_HEADLESS_GUI),
        ("binary_controls", BINARY_CONTROLS_SUPPORTED),
    ] {
        let upstream = upstream_section_keys(sec)
            .unwrap_or_else(|| panic!("missing schema keys for &{sec}"));
        for &key in list {
            assert!(
                upstream.contains(key),
                "binary inventory '&{sec}::{key}' missing from MESA 26.4.1 schema"
            );
        }
    }
}

#[test]
fn test_binary_missing_inlist2_uses_star_defaults_and_missing_roche_tables_fail_loudly(
) {
    // A missing star inlist leaves that star's namelists at their defaults:
    // the `&controls` and `&star_job` readers return before storing and
    // their callers reset `ierr` (`star/private/ctrls_io.f90:628-638,
    // 672-676`, `star/private/star_job_ctrls_io.f90:545-546, 570-574`), and
    // `&eos`/`&kap` use defaults at level 1
    // (`eos/private/eos_ctrls_io.f90:305-308`) (#941).
    let tmp = TempBinGuard::new("missing");
    let case_dir = tmp.root.join("missing_inlist2");
    fs::create_dir_all(&case_dir).expect("mkdir");
    let star2 =
        spyres_star::inlist::parser::InlistBundle::from_file_in_case_dir(
            &case_dir,
            "missing_inlist2",
        )
        .expect("a missing star inlist runs on defaults");
    assert_eq!(
        star2.controls.initial_mass.to_bits(),
        StarControls::default().initial_mass.to_bits()
    );

    assert!(RocheDeformationTables::from_dir(Path::new(
        "/nonexistent_roche_dir"
    ))
    .is_err());
}

#[test]
fn test_binary_option_strings_and_removed_clamps_fail_loudly() {
    // `store_binary_controls` (`binary/private/binary_ctrls_io.f90:332-541`)
    // stores values without checks; unrecognised option strings are handled
    // where they are read (`binary_mdot.f90:342-348, 646-651`,
    // `binary_edot.f90:117-137`, `binary_tides.f90:246-252, 379-383`).
    let tmp = TempBinGuard::new("opts");
    for (idx, body) in [
        "&binary_controls\n  mdot_scheme = 'bogus_scheme'\n/\n",
        "&binary_controls\n  solver_type = 'bogus_solver'\n/\n",
        "&binary_controls\n  sync_type_1 = 'bogus_sync'\n/\n",
        "&binary_controls\n  sync_mode_1 = 'bogus_mode'\n/\n",
        "&binary_controls\n  circ_type_1 = 'bogus_circ'\n/\n",
        "&binary_controls\n  anomaly_steps = 1\n/\n",
        "&binary_controls\n  history_interval = -1\n/\n",
        "&binary_controls\n  dt_reduction_factor_for_j = 1.5d0\n/\n",
        "&binary_controls\n  time_delta_coeff = 0.0d0\n/\n",
    ]
    .iter()
    .enumerate()
    {
        let d = tmp.root.join(format!("opt_{idx}"));
        fs::create_dir_all(&d).expect("mkdir");
        fs::write(d.join("inlist"), body).expect("write");
        assert!(
            BinaryInlistControls::from_case_dir(&d).is_ok(),
            "upstream stores {body} unchecked"
        );
    }

    let bh_clamp_dir = tmp.root.join("bh_clamp");
    fs::create_dir_all(&bh_clamp_dir).expect("mkdir");
    fs::write(
        bh_clamp_dir.join("inlist"),
        "&binary_controls\n  initial_bh_spin = 2.0d0\n/\n",
    )
    .expect("write");
    let raw_parsed = BinaryInlistControls::from_case_dir(&bh_clamp_dir)
        .expect("store_binary_controls stores initial_bh_spin unchecked");
    assert!((raw_parsed.initial_bh_spin - 2.0).abs() < 1.0e-15);

    let bad_solver = BinaryInlistControls {
        solver_type: String::from("bogus_solver"),
        ..BinaryInlistControls::default()
    };
    // `binary/private/binary_mdot.f90:342-348`: an unrecognised solver_type
    // is replaced by "both" with a warning.
    let solver_both = ImplicitMdotSolver::from_controls(&bad_solver, 1.2)
        .expect("unrecognised solver_type falls back to both");
    assert_eq!(solver_both.solver_mode, ImplicitSolverMode::Both);

    let mut solver = ImplicitMdotSolver::from_controls(
        &BinaryInlistControls::default(),
        1.2,
    )
    .expect("valid default solver");
    // Upstream `binary/private/binary_mdot.f90:157,646,675-681` supports
    // `"Arras"` in implicit RLOF trials alongside `"Ritter"` and `"Kolb"`.
    // `binary/private/binary_mdot.f90:148-191, 646-651`: an unrecognised
    // scheme takes the explicit branch, whose rate is zero.
    assert_eq!(
        solver
            .evaluate_trial("bogus_scheme", 1, 10, 0.0, 0.0, -1.0, -1.0, 0.8)
            .expect("unrecognised scheme is not an error"),
        ImplicitStepAction::Converged(0.0)
    );
    assert!(solver
        .evaluate_trial("Arras", 1, 10, 0.0, 0.0, -1.0, -1.0, 0.8)
        .is_ok());

    let mut donor = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    spyres_star::io::report::set_phot_info(&mut donor);
    // `binary/private/binary_mdot.f90:641-651`: no explicit transfer.
    for scheme in ["roche_lobe", "bogus_mdot", "ritter"] {
        let m = eval_scheme_explicit_mdot(
            scheme, &donor, 1.0e33, 1.0e11, 3.0e11, 0.0,
        )
        .expect("not an error upstream");
        assert_eq!(m.to_bits(), 0.0_f64.to_bits(), "{scheme}");
    }
}

fn zams_star(mass_msun: f64) -> spyres_star::StarModel {
    let mut s = load_zams_model(
        StarControls {
            initial_mass: mass_msun,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS model");
    spyres_star::io::report::set_phot_info(&mut s);
    s.dt = 1.0e3 * SECYER;
    s.dt_next = 1.0e3 * SECYER;
    s
}

#[derive(Default)]
struct ControlObserverExtras {
    startup_spin: Option<f64>,
    check_spins: Vec<f64>,
    finish_spins: Vec<f64>,
    after_spin: Option<f64>,
    check_solvers: Vec<String>,
    finish_solvers: Vec<String>,
    after_solver: Option<String>,
    retry_once_on_model_1: bool,
    did_retry: bool,
}

impl BinaryExtras for ControlObserverExtras {
    fn startup(
        &mut self,
        bin: &mut BinarySystem,
        _restart: bool,
    ) -> BinaryExtrasAction {
        self.startup_spin = Some(bin.controls.initial_bh_spin);
        BinaryExtrasAction::KeepGoing
    }

    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.check_spins.push(bin.controls.initial_bh_spin);
        self.check_solvers.push(bin.controls.solver_type.clone());
        if self.retry_once_on_model_1 && !self.did_retry {
            self.did_retry = true;
            return BinaryExtrasAction::Retry;
        }
        BinaryExtrasAction::KeepGoing
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        self.finish_spins.push(bin.controls.initial_bh_spin);
        self.finish_solvers.push(bin.controls.solver_type.clone());
        BinaryExtrasAction::KeepGoing
    }

    fn after_evolve(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        self.after_spin = Some(bin.controls.initial_bh_spin);
        self.after_solver = Some(bin.controls.solver_type.clone());
        Ok(())
    }
}

fn write_minimal_binary_case(
    dir: &Path,
    evolve_both_stars: bool,
    initial_bh_spin: &str,
) {
    fs::create_dir_all(dir).expect("mkdir case");
    fs::write(
        dir.join("inlist"),
        format!(
            "&binary_job\n  evolve_both_stars = {}\n  inlist_names(1) = 'inlist1'\n  inlist_names(2) = 'inlist2'\n/\n&binary_controls\n  m1 = 1.5d0\n  m2 = 1.0d0\n  initial_period_in_days = 5.0d0\n  initial_bh_spin = {initial_bh_spin}\n  terminate_if_initial_overflow = .false.\n/\n",
            if evolve_both_stars { ".true." } else { ".false." }
        ),
    )
    .expect("write binary inlist");
    let star_nml = "&star_job\n/\n&kap\n  zbase = 0.02d0\n/\n&controls\n  initial_mass = 1.0d0\n  max_model_number = 5\n/\n";
    fs::write(dir.join("inlist1"), star_nml).expect("write inlist1");
    if evolve_both_stars {
        fs::write(dir.join("inlist2"), star_nml).expect("write inlist2");
    }
}

fn write_controls_string(ctrl: &BinaryInlistControls) -> String {
    let mut buf = Vec::new();
    write_binary_controls(ctrl, &mut buf).expect("write_binary_controls");
    String::from_utf8(buf).expect("utf8 controls")
}

fn run_stdout_probe(mode: &str) -> String {
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "loud_controls::r7_1919_stdout_probe_worker",
            "--nocapture",
        ])
        .env("SPYRES_R7_1919_PROBE", mode)
        .output()
        .expect("spawn stdout probe");
    assert!(
        output.status.success(),
        "stdout probe '{mode}' failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn test_initial_bh_spin_programmatic_clamping_and_two_star_preservation() {
    let qnan = f64::from_bits(0x7ff8_0000_0000_002a);
    let neg_zero = -0.0_f64;

    for (spin_in, spin_want) in [(-0.5_f64, 0.0_f64), (2.0, 1.0), (0.35, 0.35)]
    {
        let ctrl = BinaryInlistControls {
            m1_msun: 1.5,
            m2_msun: 5.0,
            initial_period_in_days: 5.0,
            initial_bh_spin: spin_in,
            use_radiation_corrected_transfer_rate: true,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let sys = BinarySystem::from_controls_point_mass(zams_star(1.5), ctrl)
            .expect("from_controls_point_mass");
        assert_eq!(sys.controls.initial_bh_spin.to_bits(), spin_want.to_bits());
        let expected_eq = bh_initial_equatorial_mass(5.0 * MSUN, spin_want);
        assert_eq!(sys.eq_initial_bh_mass.to_bits(), expected_eq.to_bits());
        let got_nml =
            binary_get_control_namelist(&sys, "initial_bh_spin").unwrap();
        let dumped = write_controls_string(&sys.controls);
        if spin_want == 0.0 {
            assert_eq!(got_nml, "0.0d0");
            assert!(dumped.contains("  initial_bh_spin = 0.0d0\n"));
        } else {
            let parsed_val: f64 = got_nml.replace('d', "e").parse().unwrap();
            assert_eq!(parsed_val.to_bits(), spin_want.to_bits());
            assert!(
                dumped.contains(&format!("  initial_bh_spin = {got_nml}\n"))
            );
        }
    }

    let pm_nan = BinarySystem::from_controls_point_mass(
        zams_star(1.5),
        BinaryInlistControls {
            initial_bh_spin: qnan,
            ..BinaryInlistControls::default()
        },
    )
    .expect("from_controls_point_mass NaN");
    assert_eq!(pm_nan.controls.initial_bh_spin.to_bits(), qnan.to_bits());

    let pm_neg0 = BinarySystem::from_controls_point_mass(
        zams_star(1.5),
        BinaryInlistControls {
            initial_bh_spin: neg_zero,
            ..BinaryInlistControls::default()
        },
    )
    .expect("from_controls_point_mass -0.0");
    assert_eq!(
        pm_neg0.controls.initial_bh_spin.to_bits(),
        neg_zero.to_bits()
    );

    let npm_lo =
        BinarySystem::new_point_mass(zams_star(1.5), 5.0, 5.0, 0.0, true, -0.7);
    assert_eq!(npm_lo.controls.initial_bh_spin.to_bits(), 0.0_f64.to_bits());
    let npm_hi =
        BinarySystem::new_point_mass(zams_star(1.5), 5.0, 5.0, 0.0, true, 1.8);
    assert_eq!(npm_hi.controls.initial_bh_spin.to_bits(), 1.0_f64.to_bits());
    let npm_nan =
        BinarySystem::new_point_mass(zams_star(1.5), 5.0, 5.0, 0.0, true, qnan);
    assert_eq!(npm_nan.controls.initial_bh_spin.to_bits(), qnan.to_bits());

    for raw_spin in [-0.5_f64, 2.0_f64] {
        let two_ctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.5,
            m2_msun: 1.2,
            initial_period_in_days: 5.0,
            initial_bh_spin: raw_spin,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let two_sys = BinarySystem::from_controls_two_stars(
            zams_star(1.5),
            zams_star(1.2),
            two_ctrl,
        )
        .expect("from_controls_two_stars");
        assert_eq!(two_sys.point_mass_i, 0);
        assert_eq!(
            two_sys.controls.initial_bh_spin.to_bits(),
            raw_spin.to_bits()
        );
        let got = get_binary_control(&two_sys.controls, "initial_bh_spin")
            .expect("get_binary_control");
        let parsed: f64 = got.replace('d', "e").parse().expect("parse f64");
        assert_eq!(parsed.to_bits(), raw_spin.to_bits());
    }
}

#[test]
fn test_initial_bh_spin_set_point_mass_i() {
    for (pm_idx, spin_in, spin_want) in
        [(1_usize, -0.3_f64, 0.0_f64), (2_usize, 1.7, 1.0)]
    {
        let ctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.5,
            m2_msun: 1.2,
            initial_period_in_days: 5.0,
            initial_bh_spin: spin_in,
            use_radiation_corrected_transfer_rate: true,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        let mut sys = BinarySystem::from_controls_two_stars(
            zams_star(1.5),
            zams_star(1.2),
            ctrl,
        )
        .expect("two-star");
        assert_eq!(sys.controls.initial_bh_spin.to_bits(), spin_in.to_bits());
        sys.set_point_mass_i(0).expect("no-op point_mass_i == 0");
        assert_eq!(sys.controls.initial_bh_spin.to_bits(), spin_in.to_bits());
        assert!(sys.set_point_mass_i(3).is_err());
        assert_eq!(sys.controls.initial_bh_spin.to_bits(), spin_in.to_bits());

        sys.set_point_mass_i(pm_idx).expect("set_point_mass_i");
        assert_eq!(sys.controls.initial_bh_spin.to_bits(), spin_want.to_bits());
        let expected_eq = bh_initial_equatorial_mass(
            sys.star_masses_g()[pm_idx - 1],
            spin_want,
        );
        assert_eq!(sys.eq_initial_bh_mass.to_bits(), expected_eq.to_bits());
        let got_nml =
            binary_get_control_namelist(&sys, "initial_bh_spin").unwrap();
        let parsed: f64 = got_nml.replace('d', "e").parse().unwrap();
        assert_eq!(parsed.to_bits(), spin_want.to_bits());
    }
}

#[test]
fn test_initial_bh_spin_inlist_scope_and_stdout() {
    let tmp = TempBinGuard::new("inlist_spin");
    let pm_case = tmp.root.join("pm_spin");
    write_minimal_binary_case(&pm_case, false, "2.0d0");
    assert_eq!(
        BinaryInlistControls::from_case_dir(&pm_case)
            .unwrap()
            .initial_bh_spin
            .to_bits(),
        2.0_f64.to_bits()
    );
    let mut pm_obs = ControlObserverExtras::default();
    let pm_rep = run_binary_test_suite_case_with_extras(
        &pm_case,
        Some(1),
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut pm_obs,
    )
    .expect("pm inlist run");
    assert_eq!(pm_rep.total_steps, 1);
    assert_eq!(pm_obs.startup_spin, Some(1.0));
    assert_eq!(pm_obs.check_spins, vec![1.0]);
    assert_eq!(pm_obs.finish_spins, vec![1.0]);
    assert_eq!(pm_obs.after_spin, Some(1.0));

    let two_case = tmp.root.join("two_spin");
    write_minimal_binary_case(&two_case, true, "-0.5d0");
    assert_eq!(
        BinaryInlistControls::from_case_dir(&two_case)
            .unwrap()
            .initial_bh_spin
            .to_bits(),
        (-0.5_f64).to_bits()
    );
    let mut two_obs = ControlObserverExtras::default();
    let two_rep = run_binary_test_suite_case_with_extras(
        &two_case,
        Some(1),
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut two_obs,
    )
    .expect("two-star inlist run");
    assert_eq!(two_rep.total_steps, 1);
    assert_eq!(two_obs.startup_spin, Some(-0.5));
    assert_eq!(two_obs.check_spins, vec![-0.5]);
    assert_eq!(two_obs.finish_spins, vec![-0.5]);
    assert_eq!(two_obs.after_spin, Some(-0.5));

    let out_pm = run_stdout_probe("bh_spin_pm");
    assert_eq!(
        out_pm
            .matches(
                "initial_bh_spin is smaller than zero. It has been set to zero."
            )
            .count(),
        1,
        "stdout:\n{out_pm}"
    );
    assert_eq!(
        out_pm
            .matches(
                "initial_bh_spin is larger than one. It has been set to one."
            )
            .count(),
        2,
        "stdout:\n{out_pm}"
    );

    let out_two = run_stdout_probe("bh_spin_two_star");
    assert!(
        !out_two.contains("initial_bh_spin is smaller than zero")
            && !out_two.contains("initial_bh_spin is larger than one"),
        "two-star run must not emit initial_bh_spin clamp warning:\n{out_two}"
    );
}

#[test]
fn test_solver_type_unrecognized_mutates_to_both_and_warns_at_most_once() {
    // 1. Explicit RLO and detached / try-1-converged implicit RLO do NOT
    //    enter `pick_mdot_for_implicit_rlo` -> no mutation, no warning.
    let out_non_pick = run_stdout_probe("solver_non_pick");
    assert!(
        !out_non_pick.contains("unrecognized b% solver_type"),
        "explicit/detached steps must not warn on solver_type:\n{out_non_pick}"
    );

    // 2. Implicit RLO entering `pick_mdot_for_implicit_rlo` mutates
    //    `sys.controls.solver_type` to `"both"` immediately and warns AT MOST
    //    ONCE across multiple tries, an outer Retry, and multiple steps.
    let out_imp = run_stdout_probe("solver_implicit_once");
    assert_eq!(
        out_imp
            .matches("ERROR: unrecognized b% solver_typebogus_solver")
            .count(),
        1,
        "expected exactly 1 unrecognized solver_type error:\n{out_imp}"
    );
    assert_eq!(
        out_imp.matches("setting b% solver_type to 'both'").count(),
        1,
        "expected exactly 1 fallback notice:\n{out_imp}"
    );
}

fn probe_bh_spin_pm() {
    let _ =
        BinarySystem::new_point_mass(zams_star(1.5), 5.0, 5.0, 0.0, true, -0.4);
    let mut two = BinarySystem::from_controls_two_stars(
        zams_star(1.5),
        zams_star(1.2),
        BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.5,
            m2_msun: 1.2,
            initial_period_in_days: 5.0,
            initial_bh_spin: 1.8,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .unwrap();
    two.set_point_mass_i(2).unwrap();
    let qnan = f64::from_bits(0x7ff8_0000_0000_002a);
    let _ =
        BinarySystem::new_point_mass(zams_star(1.5), 5.0, 5.0, 0.0, true, qnan);
    let tmp = TempBinGuard::new("probe_pm_inlist");
    let pm_case = tmp.root.join("pm");
    write_minimal_binary_case(&pm_case, false, "2.0d0");
    let mut obs = ControlObserverExtras::default();
    let _ = run_binary_test_suite_case_with_extras(
        &pm_case,
        Some(1),
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut obs,
    )
    .unwrap();
    assert_eq!(obs.after_spin, Some(1.0));
}

fn probe_bh_spin_two_star() {
    let tmp = TempBinGuard::new("probe_two");
    let two_case = tmp.root.join("two");
    write_minimal_binary_case(&two_case, true, "2.5d0");
    let mut obs = ControlObserverExtras::default();
    let _ = run_binary_test_suite_case_with_extras(
        &two_case,
        Some(1),
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut obs,
    )
    .unwrap();
    assert_eq!(obs.after_spin, Some(2.5));
}

fn probe_solver_non_pick() {
    let mut exp_sys = BinarySystem::from_controls_point_mass(
        zams_star(2.0),
        BinaryInlistControls {
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 0.5045,
            mdot_scheme: String::from("Ritter"),
            solver_type: String::from("bogus_solver"),
            max_tries_to_achieve: 0,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .unwrap();
    let (dt1, _) = exp_sys.try_step(1.0e3 * SECYER).unwrap();
    let _ = exp_sys.try_step(dt1).unwrap();
    assert_eq!(exp_sys.controls.solver_type, "bogus_solver");

    let mut det_sys = BinarySystem::from_controls_point_mass(
        zams_star(1.5),
        BinaryInlistControls {
            m1_msun: 1.5,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            mdot_scheme: String::from("roche_lobe"),
            solver_type: String::from("bogus_solver"),
            max_tries_to_achieve: 20,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .unwrap();
    let (dt1, _) = det_sys.try_step(1.0e3 * SECYER).unwrap();
    let _ = det_sys.try_step(dt1).unwrap();
    assert_eq!(det_sys.controls.solver_type, "bogus_solver");
}

fn probe_solver_implicit_once() {
    let mut sys = BinarySystem::from_controls_point_mass(
        zams_star(2.0),
        BinaryInlistControls {
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 0.5045,
            mdot_scheme: String::from("Ritter"),
            solver_type: String::from("bogus_solver"),
            max_tries_to_achieve: 20,
            terminate_if_initial_overflow: false,
            use_radiation_corrected_transfer_rate: false,
            ..BinaryInlistControls::default()
        },
    )
    .unwrap();
    let mut obs = ControlObserverExtras {
        retry_once_on_model_1: true,
        ..ControlObserverExtras::default()
    };
    let (dt1, _) = sys.try_step_with_extras(1.0e3 * SECYER, &mut obs).unwrap();
    assert!(obs.did_retry);
    assert!(
        obs.check_solvers.iter().all(|s| s == "both"),
        "every extras.check_model after pick_mdot must observe 'both', got {:?}",
        obs.check_solvers
    );
    assert_eq!(obs.finish_solvers, vec![String::from("both")]);
    let (dt2, _) = sys.try_step_with_extras(dt1, &mut obs).unwrap();
    let _ = sys.try_step_with_extras(dt2, &mut obs).unwrap();
    assert_eq!(sys.controls.solver_type, "both");
    assert_eq!(
        binary_get_control_namelist(&sys, "solver_type").unwrap(),
        "both"
    );
    let dumped = write_controls_string(&sys.controls);
    assert!(dumped.contains("  solver_type = 'both'\n"));
}

#[test]
fn r7_1919_stdout_probe_worker() {
    let Ok(mode) = std::env::var("SPYRES_R7_1919_PROBE") else {
        return;
    };
    match mode.as_str() {
        "bh_spin_pm" => probe_bh_spin_pm(),
        "bh_spin_two_star" => probe_bh_spin_two_star(),
        "solver_non_pick" => probe_solver_non_pick(),
        "solver_implicit_once" => probe_solver_implicit_once(),
        other => panic!("unknown probe mode {other}"),
    }
}
