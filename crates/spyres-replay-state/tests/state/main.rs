// SPDX-License-Identifier: GPL-3.0-or-later
//! State replay of committed samples of real MESA 26.4.1 records.
//!
//! `tests/data/1p3m_ms_high_z_state_sample.replay` holds entry and exit
//! records of fifteen per-cell star routines (`do_eos_for_cell`,
//! `store_eos_for_cell`, `do_neu_for_cell`, `do1_mlt_2`, `calc_Ptot_ad_tw`,
//! `get_area_info_opt_time_center`, `set_energy_eqn_scal`,
//! `get_dke_dt_dpe_dt`, `expected_non_HSE_term`, `eval_dlnPdm_qhse`,
//! `do1_energy_eqn`, `do1_momentum_eqn`, `do1_density_eqn`,
//! `do1_dlnT_dm_eqn`, `do1_chem_eqns`) from `star/1.3M_ms_high_Z`.
//! `tests/data/wd_diffusion_state_sample.replay` holds
//! `eval_eps_grav_and_partials`, `switch_to_radiative`, `do1_energy_eqn`
//! in `eps_grav` form and `do1_chem_eqns` from `star/wd_diffusion`.
//! `tests/data/hse_riemann_state_sample.replay` holds the `u_flag` layout
//! (`do1_Riemann_momentum_eqn`, `do1_radius_eqn`, `do1_density_eqn`,
//! `do1_dlnT_dm_eqn`, `do1_energy_eqn`, and `calc_Ptot_ad_tw` with the
//! Riemann solver's `skip_mlt_Pturb = .false.`) from `star/hse_riemann`, and
//! `tests/data/gyre_in_mesa_wd_state_sample.replay` the `v_flag` layout
//! (`do1_momentum_eqn`, `expected_non_HSE_term`, `do1_radius_eqn`,
//! `do1_density_eqn`, `do1_dlnT_dm_eqn`, `do1_chem_eqns`) from
//! `star/gyre_in_mesa_wd`. A second run in the `hse_riemann` sample adds
//! `eval1_work` and `eval1_A_times_v_face_ad` in the `u_flag` form, and one
//! in the `gyre_in_mesa_wd` sample `eval1_A_times_v_face_ad` with `v_flag`.
//! `tests/data/carbon_kh_state_sample.replay` holds `get_eos`,
//! `get_face_weights`, `adjust_gradT_fraction`, `adjust_gradT_excess` (one
//! run) and `do_std_eps_grav`, `eval1_eps_grav_and_partials`,
//! `eval_eps_grav_composition`, `eval1_work`, `eval1_A_times_v_face_ad`,
//! `calc_Ptot_ad_tw` (a second run) from `star/carbon_kh`. A further run in
//! the `carbon_kh` (`nvar = 8`) and `hse_riemann` (`nvar = 5`, MESA's
//! unrolled `my_getf2_n5` and `my_getrs1_n5`) samples holds the dense block
//! routines of `star_bcyclic.f90`: `dense_factor`, `dense_solve` and
//! `dense_solve1`.
//! `tests/data/1p3m_ms_high_z_pdv_state_sample.replay` and
//! `wd_diffusion_pdv_state_sample.replay` hold `calc_Ptot_ad_tw` as the
//! energy equation's `eval_simple_PdV_work` calls it
//! (`hydro_energy.f90:865`), which no test inlist reaches: they come from
//! copies of `star/1.3M_ms_high_Z` and `star/wd_diffusion` whose
//! `&controls` add `steps_before_use_velocity_time_centering = 0` and
//! `use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .true.`
//! (and, for `1.3M_ms_high_Z`, `mlt_Pturb_factor = 1d0`, so that
//! `skip_mlt_Pturb = .false.`); the header records the inlist hashes. All
//! hold the first two models and were
//! cut by `benchmarks/fortran_mesa/replay/make_state_sample.py` from
//! captures with zones 1-3, 10, 100, 300, 500, 700, 900, 1000, 1100, 1200
//! (MESA r26.4.1, gfortran 15.2.0, SDK x86_64-linux-26.6.1, 2 OpenMP
//! threads), with the run's `CONFIG EOS` line and `SST_` records. The
//! records carry neighbour cells (`x@k-1`), whole columns (`x@col`),
//! auto-diff values, the solver arrays of the equation routines, and every
//! field a routine may write. The expected results are MESA's own exit
//! records; the negative controls check that a flipped input bit, a
//! flipped output bit, an unhydrated mapped field and a Rust read outside
//! the hydrated set are each reported.

#![forbid(unsafe_code)]

use std::io::Cursor;

use spyres_replay_state::{
    access, replay, scorecard_tsv, split_name, Controls, FamilyReport, Report,
    Slot, SCORECARD_HEADER,
};

const SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/1p3m_ms_high_z_state_sample.replay"
));

const WD_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/wd_diffusion_state_sample.replay"
));

const HSE_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/hse_riemann_state_sample.replay"
));

const GYRE_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/gyre_in_mesa_wd_state_sample.replay"
));

const CARBON_SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/carbon_kh_state_sample.replay"
));

const PDV_SAMPLES: [&str; 2] = [
    include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/1p3m_ms_high_z_pdv_state_sample.replay"
    )),
    include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/wd_diffusion_pdv_state_sample.replay"
    )),
];

fn run(ctl: &Controls) -> Report {
    replay(Cursor::new(SAMPLE), ctl).expect("sample replays")
}

fn run_wd(ctl: &Controls) -> Report {
    replay(Cursor::new(WD_SAMPLE), ctl).expect("sample replays")
}

fn run_on(sample: &str, ctl: &Controls) -> Report {
    replay(Cursor::new(sample), ctl).expect("sample replays")
}

fn assert_all_identical(r: &Report, fams: &[&str]) {
    for fam in fams {
        let f = &r.families[*fam];
        assert!(f.calls > 0, "{fam}");
        assert_eq!(f.identical, f.calls, "{fam}: {:?}", differing(f));
        assert_eq!((f.unpaired, f.hydrate_errors), (0, 0), "{fam}");
    }
}

fn differing(f: &FamilyReport) -> Vec<&str> {
    f.fields
        .iter()
        .filter(|(_, t)| t.differ > 0)
        .map(|(n, _)| n.as_str())
        .collect()
}

#[test]
fn sample_routines_with_complete_counterparts_replay_bit_identically() {
    assert_all_identical(
        &run(&Controls::default()),
        &[
            "STORE_EOS_FOR_CELL",
            "DO_NEU_FOR_CELL",
            "DO1_MLT_2",
            "CALC_PTOT_AD_TW",
            "GET_AREA_INFO_OPT_TIME_CENTER",
            "SET_ENERGY_EQN_SCAL",
            "GET_DKE_DT_DPE_DT",
            "EXPECTED_NON_HSE_TERM",
            "EVAL_DLNPDM_QHSE",
            "DO1_ENERGY_EQN",
            "DO1_MOMENTUM_EQN",
            "DO1_DENSITY_EQN",
            "DO1_DLNT_DM_EQN",
            "DO1_CHEM_EQNS",
        ],
    );
}

#[test]
fn wd_sample_eps_grav_switch_and_eps_grav_form_energy_replay_identically() {
    assert_all_identical(
        &run_wd(&Controls::default()),
        &[
            "EVAL_EPS_GRAV_AND_PARTIALS",
            "SWITCH_TO_RADIATIVE",
            "DO1_ENERGY_EQN",
            "DO1_CHEM_EQNS",
        ],
    );
}

#[test]
fn u_flag_sample_equations_replay_identically() {
    let r = run_on(HSE_SAMPLE, &Controls::default());
    assert_all_identical(
        &r,
        &[
            "DO1_DENSITY_EQN",
            "DO1_RADIUS_EQN",
            "DO1_DLNT_DM_EQN",
            "DO1_ENERGY_EQN",
            "CALC_PTOT_AD_TW",
            "EVAL1_WORK",
            "EVAL1_A_TIMES_V_FACE_AD",
        ],
    );
    // The Riemann momentum row and blocks are identical; MESA stores
    // dudt_RTI(k) = 0 in every call (hydro_riemann.f90:283), SPYRES only
    // with RTI_flag (hydro/eqns.rs), so a stale entry value stays.
    let f = &r.families["DO1_RIEMANN_MOMENTUM_EQN"];
    assert!(f.calls > 0 && f.rust_errors == 0);
    for name in differing(f) {
        assert_eq!(name, "dudt_RTI");
        assert_eq!(f.fields[name].unwritten, f.fields[name].differ);
    }
    assert_eq!(f.fields["dblk"].compared, f.calls);
}

#[test]
fn v_flag_sample_equations_replay_identically() {
    assert_all_identical(
        &run_on(GYRE_SAMPLE, &Controls::default()),
        &[
            "DO1_MOMENTUM_EQN",
            "EXPECTED_NON_HSE_TERM",
            "DO1_RADIUS_EQN",
            "DO1_DENSITY_EQN",
            "DO1_DLNT_DM_EQN",
            "DO1_CHEM_EQNS",
            "EVAL1_A_TIMES_V_FACE_AD",
        ],
    );
}

#[test]
fn carbon_kh_sample_eos_eps_grav_and_work_routines_replay_identically() {
    assert_all_identical(
        &run_on(CARBON_SAMPLE, &Controls::default()),
        &[
            "GET_EOS",
            "GET_FACE_WEIGHTS",
            "ADJUST_GRADT_FRACTION",
            "ADJUST_GRADT_EXCESS",
            "DO_STD_EPS_GRAV",
            "EVAL1_EPS_GRAV_AND_PARTIALS",
            "EVAL_EPS_GRAV_COMPOSITION",
            "EVAL1_WORK",
            "EVAL1_A_TIMES_V_FACE_AD",
            "CALC_PTOT_AD_TW",
        ],
    );
}

#[test]
fn dense_block_factor_and_solves_replay_identically() {
    for sample in [CARBON_SAMPLE, HSE_SAMPLE] {
        assert_all_identical(
            &run_on(sample, &Controls::default()),
            &["DENSE_FACTOR", "DENSE_SOLVE", "DENSE_SOLVE1"],
        );
    }
}

/// With OpenMP threads, the EOS family can write the run's `CONFIG EOS`
/// record after the first `get_eos` call has returned; that call replays
/// with the run's EOS configuration all the same.
#[test]
fn get_eos_exit_record_before_the_config_record_replays_identically() {
    let first_exit = CARBON_SAMPLE.find("\nSOUT_GET_EOS ").expect("exit");
    let config = CARBON_SAMPLE.find("\nCONFIG EOS ").expect("config");
    assert!(first_exit < config, "sample no longer has the late CONFIG");
    let r = run_on(CARBON_SAMPLE, &Controls::default());
    let f = &r.families["GET_EOS"];
    assert_eq!(f.identical, f.calls, "{:?}", differing(f));
}

#[test]
fn energy_equation_calc_ptot_forms_replay_identically() {
    let mut forms = std::collections::BTreeSet::new();
    for sample in PDV_SAMPLES {
        assert_all_identical(
            &run_on(sample, &Controls::default()),
            &["CALC_PTOT_AD_TW"],
        );
        // (skip_Peos, skip_mlt_Pturb): the last two entry fields.
        for ln in sample.lines().filter(|l| l.starts_with("SIN_CALC_PTOT")) {
            let tok: Vec<&str> = ln.split(' ').collect();
            forms.insert((tok[tok.len() - 2], tok[tok.len() - 1]));
        }
    }
    let want = [("F", "F"), ("F", "T"), ("T", "T")];
    assert_eq!(forms.into_iter().collect::<Vec<_>>(), want);
}

#[test]
fn v_flag_acceleration_without_xh_old_differs() {
    // expected_non_HSE_term picks its acceleration from xh_old(i_lnT, k)
    // (hydro_momentum.f90:402-420); SPYRES keeps it in ln_t_old. Left
    // unhydrated, the read probe finds ln_t_old and the d/dv lane differs.
    let r = run_on(
        GYRE_SAMPLE,
        &Controls {
            drop: Some("xh_old".into()),
            read_probe_calls: 1,
            ..Controls::default()
        },
    );
    let f = &r.families["EXPECTED_NON_HSE_TERM"];
    assert!(f.unhydrated_reads.contains_key("ln_t_old"), "{f:?}");
    assert_eq!(f.identical, 0, "{f:?}");
}

#[test]
fn wd_energy_equation_without_its_form_flag_differs() {
    // `eps_grav_form_for_energy_eqn` is MESA's logical form of
    // `energy_eqn_option` (hydro_eqns.f90:117-123); left unhydrated, SPYRES
    // keeps its default `dedt` form and the residual and blocks change.
    let r = run_wd(&Controls {
        drop: Some("eps_grav_form_for_energy_eqn".into()),
        ..Controls::default()
    });
    let f = &r.families["DO1_ENERGY_EQN"];
    assert_eq!(f.identical, 0, "{f:?}");
    assert!(f.fields["dblk"].differ > 0);
}

#[test]
fn equation_solver_array_outputs_are_compared() {
    // `equ` and the blocks have no model field; the bindings return them.
    let r = run(&Controls {
        flip_output: Some("dblk".into()),
        ..Controls::default()
    });
    for fam in ["DO1_ENERGY_EQN", "DO1_MOMENTUM_EQN"] {
        let f = &r.families[fam];
        assert_eq!(differing(f), vec!["dblk"], "{fam}");
        assert_eq!(f.fields["dblk"].differ, f.calls, "{fam}");
        assert_eq!(f.fields["equ"].compared, f.calls, "{fam}");
    }
}

#[test]
fn sample_do_eos_differs_at_most_in_unwritten_mass_correction() {
    // MESA stores basic_composition_info's mass_correction in every call
    // (star/private/micro.f90:321-324); the live SPYRES sweep
    // (set_basic_vars_with, then do_eos) does not, so a call differs where
    // MESA's entry value was not already the one it writes.
    let r = run(&Controls::default());
    let f = &r.families["DO_EOS_FOR_CELL"];
    assert_eq!(f.rust_errors, 0);
    for name in differing(f) {
        assert_eq!(name, "mass_correction");
        assert_eq!(f.fields[name].unwritten, f.fields[name].differ);
    }
}

#[test]
fn sample_expected_non_hse_term_compares_other_ad_and_dvdt_drag() {
    // hydro_momentum.f90:400,427 store s% dvdt_drag(k) in every call; the
    // live SPYRES store follows the momentum equation (hydro/eqns.rs), and
    // the binding runs it after expected_non_hse_term.
    let r = run(&Controls::default());
    let f = &r.families["EXPECTED_NON_HSE_TERM"];
    assert_eq!(f.fields["arg_other_ad"].compared, f.calls);
    assert_eq!(f.fields["dvdt_drag"].compared, f.calls);
    assert_eq!(f.fields["dvdt_drag"].unwritten, 0);
}

#[test]
fn read_probe_reports_ln_r_when_lnr_is_dropped() {
    // MESA reads s% r and s% r_start; hydro/cell_energy.rs takes
    // exp(ln_r) and exp(ln_r_start), hydrated from MESA's lnR ([map]).
    let r = run(&Controls {
        drop: Some("lnR".into()),
        read_probe_calls: 2,
        ..Controls::default()
    });
    let f = &r.families["GET_DKE_DT_DPE_DT"];
    assert!(f.unhydrated_reads.contains_key("ln_r"), "{f:?}");
    assert_eq!(r.families["CALC_PTOT_AD_TW"].unhydrated_reads.len(), 0);
}

#[test]
fn scorecard_has_one_line_per_routine() {
    let r = run(&Controls::default());
    let tsv = scorecard_tsv(&r, "sample");
    let cols = SCORECARD_HEADER.split('\t').count();
    assert_eq!(cols, 9);
    let rows: Vec<Vec<&str>> =
        tsv.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), r.families.len() + r.unbound.len());
    assert!(rows.iter().all(|c| c.len() == cols && c[0] == "sample"));
    let energy = rows
        .iter()
        .find(|c| c[1] == "DO1_ENERGY_EQN")
        .expect("energy row");
    assert_eq!(energy[2], energy[3]);
    assert_eq!(energy[8], "-");
}

#[test]
fn flipped_input_bit_is_reported() {
    let r = run(&Controls {
        flip_input: Some("lnT".into()),
        ..Controls::default()
    });
    let f = &r.families["DO_NEU_FOR_CELL"];
    assert!(f.identical < f.calls, "{:?}", differing(f));
}

#[test]
fn flipped_output_bit_is_reported_on_that_field() {
    let r = run(&Controls {
        flip_output: Some("gamma1".into()),
        ..Controls::default()
    });
    let f = &r.families["STORE_EOS_FOR_CELL"];
    assert_eq!(differing(f), vec!["gamma1"]);
    assert_eq!(f.fields["gamma1"].differ, f.calls);
}

#[test]
fn flipped_auto_diff_output_bit_is_reported() {
    let r = run(&Controls {
        flip_output: Some("arg_ptot_ad".into()),
        ..Controls::default()
    });
    let f = &r.families["CALC_PTOT_AD_TW"];
    assert_eq!(differing(f), vec!["arg_ptot_ad"]);
}

#[test]
fn dropped_mapped_field_reads_poison() {
    // `zbar` is read by store_eos_for_cell for `gam` (micro.f90:480-481);
    // left unhydrated it holds the poison NaN, which reaches `gam`.
    let r = run(&Controls {
        drop: Some("zbar".into()),
        ..Controls::default()
    });
    let f = &r.families["STORE_EOS_FOR_CELL"];
    assert_eq!(differing(f), vec!["gam"]);
    assert_eq!(f.fields["gam"].poisoned, f.calls);
}

#[test]
fn dropped_neighbour_field_is_found_by_the_read_probe() {
    // eval_dlnPdm_qhse reads Peos(k) and, through wrap_Peos_m1, Peos(k-1)
    // (hydro_temperature.f90:427,436-437). With `Peos` and `Peos@k-1`
    // left unhydrated no call matches MESA and the probe names the storage.
    let r = run(&Controls {
        drop: Some("Peos".into()),
        read_probe_calls: 2,
        ..Controls::default()
    });
    let f = &r.families["EVAL_DLNPDM_QHSE"];
    assert_eq!(f.identical, 0, "{f:?}");
    assert!(f.unhydrated_reads.contains_key("peos"), "{f:?}");
}

#[test]
fn entry_names_parse_into_cell_slots() {
    assert_eq!(split_name("rho"), Ok(("rho", Slot::Cell(0))));
    assert_eq!(split_name("rho@k-1"), Ok(("rho", Slot::Cell(-1))));
    assert_eq!(split_name("r_start@k+1"), Ok(("r_start", Slot::Cell(1))));
    assert_eq!(split_name("m@col"), Ok(("m", Slot::Col)));
    assert!(split_name("m@q").is_err());
}

#[test]
fn auto_diff_lanes_round_trip_through_the_mesa_layout() {
    let mut d1 = [0.0_f64; spyres_replay::record::STAR_AD_LANES];
    for (i, x) in d1.iter_mut().enumerate().take(24) {
        *x = f64::from(u32::try_from(i).unwrap_or(0)) + 0.5;
    }
    let x = spyres_replay::record::MesaAd::new(3.0, d1);
    let back = access::ad_to_mesa(&access::ad_from_mesa(&x));
    assert_eq!(access::ad_bits(&back), access::ad_bits(&x));
    let mut lost = x;
    lost.d1[25] = 1.0; // i_jrot_00, no StarAdOrder1 slot
    assert_eq!(access::lost_lane(&lost), Some(26));
}

/// The committed scorecard (`benchmarks/fortran_mesa/replay/
/// state_scorecard.tsv`, written by `state_scorecard.py` there) is the
/// scorecard of the committed samples, in name order, with the binary's
/// controls.
#[test]
fn committed_scorecard_matches_samples() {
    use std::path::Path;
    const SUFFIX: &str = "_state_sample.replay";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths: Vec<_> = std::fs::read_dir(root.join("tests/data"))
        .expect("tests/data")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.to_string_lossy().ends_with(SUFFIX))
        .collect();
    paths.sort();
    let ctl = Controls {
        extra_write_calls: 3,
        ..Controls::default()
    };
    let mut tsv = format!("{SCORECARD_HEADER}\n");
    for p in &paths {
        let name = p.file_name().expect("name").to_string_lossy();
        let label = name.strip_suffix(SUFFIX).expect("suffix");
        let text = std::fs::read_to_string(p).expect("sample");
        let rep = replay(Cursor::new(text), &ctl).expect("sample replays");
        tsv.push_str(&scorecard_tsv(&rep, label));
    }
    let committed = std::fs::read_to_string(
        root.join("../../benchmarks/fortran_mesa/replay/state_scorecard.tsv"),
    )
    .expect("committed scorecard");
    assert_eq!(
        committed, tsv,
        "stale scorecard: run benchmarks/fortran_mesa/replay/state_scorecard.py"
    );
}
