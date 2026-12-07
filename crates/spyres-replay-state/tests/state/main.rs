// SPDX-License-Identifier: GPL-3.0-or-later
//! State replay of committed samples of real MESA 26.4.1 records.
//!
//! `tests/data/1p3m_ms_high_z_state_sample.replay` holds entry and exit
//! records of twelve per-cell star routines (`do_eos_for_cell`,
//! `store_eos_for_cell`, `do_neu_for_cell`, `do1_mlt_2`, `calc_Ptot_ad_tw`,
//! `get_area_info_opt_time_center`, `set_energy_eqn_scal`,
//! `get_dke_dt_dpe_dt`, `expected_non_HSE_term`, `eval_dlnPdm_qhse`,
//! `do1_energy_eqn`, `do1_momentum_eqn`) from `star/1.3M_ms_high_Z`, first
//! two models. `tests/data/wd_diffusion_state_sample.replay` holds
//! `eval_eps_grav_and_partials`, `switch_to_radiative` and `do1_energy_eqn`
//! in `eps_grav` form from `star/wd_diffusion`, first two models. Both were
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

fn run(ctl: &Controls) -> Report {
    replay(Cursor::new(SAMPLE), ctl).expect("sample replays")
}

fn run_wd(ctl: &Controls) -> Report {
    replay(Cursor::new(WD_SAMPLE), ctl).expect("sample replays")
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
            "EVAL_DLNPDM_QHSE",
            "DO1_ENERGY_EQN",
            "DO1_MOMENTUM_EQN",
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
        ],
    );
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
    // star_do_eos_for_cell does not store basic_composition_info's
    // mass_correction (star/private/micro.f90:316-319); a call differs
    // where MESA's entry value was not already the one it writes.
    let r = run(&Controls::default());
    let f = &r.families["DO_EOS_FOR_CELL"];
    assert_eq!(f.rust_errors, 0);
    for name in differing(f) {
        assert_eq!(name, "mass_correction");
        assert_eq!(f.fields[name].unwritten, f.fields[name].differ);
    }
}

#[test]
fn sample_expected_non_hse_term_differs_at_most_in_unwritten_dvdt_drag() {
    // other_ad is bit-identical; hydro_momentum.f90 sets s% dvdt_drag(k)
    // in every call and the Rust counterpart does not write it.
    let r = run(&Controls::default());
    let f = &r.families["EXPECTED_NON_HSE_TERM"];
    for name in differing(f) {
        assert_eq!(name, "dvdt_drag");
        assert_eq!(f.fields[name].unwritten, f.fields[name].differ);
    }
    assert_eq!(f.fields["arg_other_ad"].compared, f.calls);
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
