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

mod field_accessor_cross_2245;

use std::collections::HashMap;
use std::io::Cursor;
use std::process::Command;

use spyres_replay::record::Value;
use spyres_replay_state::{
    access, field, replay, scorecard_tsv, split_name, Controls, FamilyReport,
    Report, Slot, NONE_COMPARED, SCORECARD_HEADER,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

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
        assert!(f.not_compared.is_empty(), "{fam}: {:?}", f.not_compared);
        assert_eq!(
            (
                f.unpaired,
                f.hydrate_errors,
                f.compare_errors,
                f.both_failed
            ),
            (0, 0, 0, 0),
            "{fam}"
        );
    }
}

/// Every compared field identical in every call; calls may still be
/// partial (a written field without a counterpart, listed in the
/// scorecard's `fields_not_compared`).
fn assert_compared_fields_identical(r: &Report, fams: &[&str]) {
    for fam in fams {
        let f = &r.families[*fam];
        assert!(f.calls > 0, "{fam}");
        assert_eq!(f.differing(), 0, "{fam}: {:?}", differing(f));
        assert_eq!(f.identical + f.partial, f.calls, "{fam}");
        assert_eq!(
            (
                f.unpaired,
                f.hydrate_errors,
                f.compare_errors,
                f.both_failed
            ),
            (0, 0, 0, 0),
            "{fam}"
        );
    }
}

/// `sample` with column `field` of every `tag` record set to `value`.
fn set_column(sample: &str, tag: &str, field: &str, value: &str) -> String {
    edit_records(sample, tag, |schema, toks| {
        let i = schema.iter().position(|f| *f == field).expect("field");
        toks[i] = value.to_string();
    })
}

/// `sample` with column `field` (`name:type`) appended to `tag`'s schema
/// and records, holding `value`.
fn add_column(sample: &str, tag: &str, field: &str, value: &str) -> String {
    let with_schema = sample
        .lines()
        .map(|l| {
            if l.starts_with(&format!("SCHEMA {tag} ")) {
                format!("{l} {field}")
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    edit_records(&with_schema, tag, |_, toks| toks.push(value.to_string()))
}

/// `sample` with column `old` of `tag`'s schema renamed `new`.
fn rename_column(sample: &str, tag: &str, old: &str, new: &str) -> String {
    sample
        .lines()
        .map(|l| {
            if l.starts_with(&format!("SCHEMA {tag} ")) {
                l.split(' ')
                    .map(|w| match w.split_once(':') {
                        Some((n, ty)) if n == old => format!("{new}:{ty}"),
                        _ => w.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn edit_records(
    sample: &str,
    tag: &str,
    mut edit: impl FnMut(&[&str], &mut Vec<String>),
) -> String {
    let mut schema: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for l in sample.lines() {
        let mut words = l.split(' ');
        let first = words.next().unwrap_or_default();
        if first == "SCHEMA" && words.next() == Some(tag) {
            schema = words
                .map(|w| w.split(':').next().unwrap_or(w).to_string())
                .collect();
            out.push(l.to_string());
        } else if first == tag {
            let names: Vec<&str> = schema.iter().map(String::as_str).collect();
            let mut toks: Vec<String> =
                l.split(' ').skip(1).map(str::to_string).collect();
            edit(&names, &mut toks);
            out.push(format!("{tag} {}", toks.join(" ")));
        } else {
            out.push(l.to_string());
        }
    }
    out.join("\n")
}

fn differing(f: &FamilyReport) -> Vec<&str> {
    f.fields
        .iter()
        .filter(|(_, t)| t.differ > 0)
        .map(|(n, _)| n.as_str())
        .collect()
}

#[test]
fn sample_routines_with_every_written_field_compared_replay_identically() {
    assert_all_identical(
        &run(&Controls::default()),
        &[
            "DO_NEU_FOR_CELL",
            "GET_AREA_INFO_OPT_TIME_CENTER",
            "SET_ENERGY_EQN_SCAL",
            "GET_DKE_DT_DPE_DT",
            "STORE_EOS_FOR_CELL",
        ],
    );
    assert_all_identical(
        &run_wd(&Controls::default()),
        &["SWITCH_TO_RADIATIVE"],
    );
}

#[test]
fn sample_routines_with_uncompared_written_fields_are_partial() {
    let r = run(&Controls::default());
    assert_compared_fields_identical(
        &r,
        &[
            "DO_EOS_FOR_CELL",
            "DO1_MLT_2",
            "CALC_PTOT_AD_TW",
            "EXPECTED_NON_HSE_TERM",
            "EVAL_DLNPDM_QHSE",
            "DO1_ENERGY_EQN",
            "DO1_MOMENTUM_EQN",
            "DO1_DENSITY_EQN",
            "DO1_DLNT_DM_EQN",
            "DO1_CHEM_EQNS",
        ],
    );
    // DO1_ENERGY_EQN writes Chi and Pvsc, which have no counterpart.
    let f = &r.families["DO1_ENERGY_EQN"];
    assert_eq!((f.identical, f.partial), (0, f.calls));
    assert_eq!(f.not_compared.get("Chi"), Some(&f.calls), "{f:?}");
    assert_eq!(f.not_compared.get("Pvsc"), Some(&f.calls), "{f:?}");
}

/// Every call of `fam` compared `fields` and found them identical.
fn assert_fields_compared(r: &Report, fam: &str, fields: &[&str]) {
    let f = &r.families[fam];
    for name in fields {
        let t = f
            .fields
            .get(*name)
            .unwrap_or_else(|| panic!("{fam} {name}"));
        assert_eq!((t.compared, t.differ), (f.calls, 0), "{fam} {name}");
    }
}

#[test]
fn outputs_upstream_stores_beside_the_equations_match_mesa() {
    let r = run(&Controls::default());
    assert_fields_compared(
        &r,
        "DO1_ENERGY_EQN",
        &[
            "dL_dm",
            "dwork_dm",
            "energy_sources",
            "energy_others",
            "dedt",
            "dkedt",
            "dpedt",
        ],
    );
    assert_fields_compared(
        &r,
        "DO1_DLNT_DM_EQN",
        &["flux_limit_R", "flux_limit_lambda"],
    );
    assert_fields_compared(
        &r,
        "DO1_MLT_2",
        &[
            "Lambda_ad",
            "Y_face_ad",
            "dvc_dt_TDC",
            "mlt_mixing_type",
            "tdc_num_iters",
        ],
    );
    let eos = [
        "Cv_for_partials",
        "QQ",
        "dE_dRho_for_partials",
        "dS_dRho_for_partials",
        "dS_dT_for_partials",
    ];
    assert_fields_compared(&r, "STORE_EOS_FOR_CELL", &eos);
    assert_fields_compared(&r, "DO_EOS_FOR_CELL", &eos);
    assert_fields_compared(&r, "DO_EOS_FOR_CELL", &["d_eos_dxa"]);
    assert_fields_compared(&r, "CALC_PTOT_AD_TW", &["arg_d_ptot_dxa"]);
    assert_fields_compared(
        &r,
        "EXPECTED_NON_HSE_TERM",
        &["arg_accel_ad", "arg_uq_ad", "arg_other"],
    );
    let wd = run_wd(&Controls::default());
    assert_fields_compared(
        &wd,
        "EVAL_EPS_GRAV_AND_PARTIALS",
        &["eps_grav_composition_term"],
    );
    assert_fields_compared(
        &wd,
        "DO1_ENERGY_EQN",
        &["eps_grav_composition_term"],
    );
    assert_fields_compared(&wd, "SWITCH_TO_RADIATIVE", &["mlt_mixing_type"]);
    // hse_riemann uses the dPrad/dm form without flux limiting: MESA zeroes
    // an entry left unset by an earlier step (hydro_temperature.f90:111-112).
    let hse = run_on(HSE_SAMPLE, &Controls::default());
    assert_fields_compared(
        &hse,
        "DO1_DLNT_DM_EQN",
        &["flux_limit_R", "flux_limit_lambda"],
    );
}

#[test]
fn wd_sample_eps_grav_switch_and_eps_grav_form_energy_compared_fields_match() {
    assert_compared_fields_identical(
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
fn u_flag_sample_equations_compared_fields_match() {
    let r = run_on(HSE_SAMPLE, &Controls::default());
    assert_compared_fields_identical(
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
fn v_flag_sample_equations_compared_fields_match() {
    assert_compared_fields_identical(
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
fn carbon_kh_sample_eos_eps_grav_and_work_routines_compared_fields_match() {
    let r = run_on(CARBON_SAMPLE, &Controls::default());
    assert_all_identical(
        &r,
        &[
            "GET_FACE_WEIGHTS",
            "ADJUST_GRADT_FRACTION",
            "ADJUST_GRADT_EXCESS",
            "EVAL1_A_TIMES_V_FACE_AD",
        ],
    );
    assert_compared_fields_identical(
        &r,
        &[
            "GET_EOS",
            "DO_STD_EPS_GRAV",
            "EVAL1_EPS_GRAV_AND_PARTIALS",
            "EVAL_EPS_GRAV_COMPOSITION",
            "EVAL1_WORK",
            "CALC_PTOT_AD_TW",
        ],
    );
}

#[test]
fn dense_block_factor_and_solves_compared_fields_match() {
    for sample in [CARBON_SAMPLE, HSE_SAMPLE] {
        let r = run_on(sample, &Controls::default());
        assert_compared_fields_identical(
            &r,
            &["DENSE_FACTOR", "DENSE_SOLVE", "DENSE_SOLVE1"],
        );
        assert_fields_compared(&r, "DENSE_FACTOR", &["arg_mtxf", "arg_ipivot"]);
        assert_fields_compared(&r, "DENSE_SOLVE", &["arg_x_mtx"]);
        assert_fields_compared(&r, "DENSE_SOLVE1", &["arg_x_vec"]);
    }
}

/// With OpenMP threads, the EOS family can write the run's `CONFIG EOS`
/// record after the first `get_eos` call has returned; that call replays
/// with the run's EOS configuration all the same.
#[test]
fn get_eos_exit_record_before_the_config_record_compared_fields_match() {
    let first_exit = CARBON_SAMPLE.find("\nSOUT_GET_EOS ").expect("exit");
    let config = CARBON_SAMPLE.find("\nCONFIG EOS ").expect("config");
    assert!(first_exit < config, "sample no longer has the late CONFIG");
    let r = run_on(CARBON_SAMPLE, &Controls::default());
    assert_compared_fields_identical(&r, &["GET_EOS"]);
}

#[test]
fn energy_equation_calc_ptot_forms_compared_fields_match() {
    let mut forms = std::collections::BTreeSet::new();
    for sample in PDV_SAMPLES {
        assert_compared_fields_identical(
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
    assert_eq!(f.differing(), f.calls, "{f:?}");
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
    assert_eq!(f.differing(), f.calls, "{f:?}");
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
fn read_probe_reports_no_ln_r_read_when_lnr_is_dropped() {
    // MESA reads s% r, s% r_start and s% m_grav_start, and so does
    // hydro/cell_energy.rs (star/private/star_utils.f90:2244-2316): dropping
    // lnR leaves no unhydrated read of ln_r.
    let r = run(&Controls {
        drop: Some("lnR".into()),
        read_probe_calls: 2,
        ..Controls::default()
    });
    let f = &r.families["GET_DKE_DT_DPE_DT"];
    assert!(!f.unhydrated_reads.contains_key("ln_r"), "{f:?}");
    assert_eq!(r.families["CALC_PTOT_AD_TW"].unhydrated_reads.len(), 0);
}

#[test]
fn scorecard_has_one_line_per_routine() {
    let r = run(&Controls::default());
    let tsv = scorecard_tsv(&r, "sample");
    let cols = SCORECARD_HEADER.split('\t').count();
    assert_eq!(cols, 14);
    let rows: Vec<Vec<&str>> =
        tsv.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), r.families.len() + r.unbound.len());
    assert!(rows.iter().all(|c| c.len() == cols && c[0] == "sample"));
    let energy = rows
        .iter()
        .find(|c| c[1] == "DO1_ENERGY_EQN")
        .expect("energy row");
    // calls, identical, partial, differing.
    assert_eq!(energy[3], "0");
    assert_eq!(energy[2], energy[4]);
    assert_eq!(energy[5], "0");
    assert!(energy[11].split(',').any(|n| n == "Chi"), "{energy:?}");
    assert_eq!((energy[12], energy[13]), ("-", "-"));
    let neu = rows
        .iter()
        .find(|c| c[1] == "DO_NEU_FOR_CELL")
        .expect("neutrino row");
    assert_eq!((neu[2], neu[11]), (neu[3], "-"));
    // The sample's `do1_mlt_2` entry `mlt_mixing_type` is an integer MESA
    // had not set (not a `MixingType` code) in both calls.
    let mlt = rows.iter().find(|c| c[1] == "DO1_MLT_2").expect("mlt row");
    assert_eq!(mlt[12], "mlt_mixing_type:2", "{mlt:?}");
}

#[test]
fn exit_field_with_a_bad_slot_suffix_fails_the_call() {
    let s = rename_column(
        SAMPLE,
        "SOUT_DO_NEU_FOR_CELL",
        "non_nuc_neu",
        "non_nuc_neu@q",
    );
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!((f.compare_errors, f.differing()), (f.calls, f.calls));
}

#[test]
fn exit_field_outside_a_single_cell_model_makes_the_call_partial() {
    let s = rename_column(
        SAMPLE,
        "SOUT_DO_NEU_FOR_CELL",
        "non_nuc_neu",
        "non_nuc_neu@k+1",
    );
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!((f.identical, f.partial), (0, f.calls), "{f:?}");
    assert_eq!(f.not_compared.get("non_nuc_neu@k+1"), Some(&f.calls));
}

#[test]
fn exit_column_on_a_single_cell_model_makes_the_call_partial() {
    // `non_nuc_neu` recorded as a whole column holding MESA's cell-k value
    // in every cell: the one-cell model compares cell k only, so the
    // other cells are not compared.
    let mut nz: HashMap<String, usize> = HashMap::new();
    let _ = edit_records(SAMPLE, "SIN_DO_NEU_FOR_CELL", |schema, toks| {
        let at = |f: &str| schema.iter().position(|n| *n == f).expect(f);
        nz.insert(
            toks[at("seq")].clone(),
            toks[at("ctx_nz")].parse().expect("ctx_nz"),
        );
    });
    let s = edit_records(SAMPLE, "SOUT_DO_NEU_FOR_CELL", |schema, toks| {
        let at = |f: &str| schema.iter().position(|n| *n == f).expect(f);
        let i = at("non_nuc_neu");
        let n = nz[&toks[at("seq")]];
        toks[i] = vec![toks[i].as_str(); n].join(",");
    })
    .lines()
    .map(|l| {
        if l.starts_with("SCHEMA SOUT_DO_NEU_FOR_CELL ") {
            l.replace(" non_nuc_neu:r ", " non_nuc_neu@col:v ")
        } else {
            l.to_string()
        }
    })
    .collect::<Vec<_>>()
    .join("\n");
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!((f.identical, f.partial), (0, f.calls), "{f:?}");
    assert_eq!(f.not_compared.get("non_nuc_neu@col"), Some(&f.calls));
    assert_eq!(f.fields["non_nuc_neu@col"].differ, 0);
}

#[test]
fn exit_values_all_na_compare_nothing_and_are_never_identical() {
    // Every written exit value `NA`: no field is compared, so no call can
    // be identical; each `NA` field is listed as not compared.
    let s = edit_records(SAMPLE, "SOUT_DO_NEU_FOR_CELL", |schema, toks| {
        for (i, name) in schema.iter().enumerate() {
            if !matches!(
                *name,
                "id" | "model" | "solver_iter" | "k" | "seq" | "arg_ierr"
            ) {
                toks[i] = "NA".to_string();
            }
        }
    });
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert!(f.calls > 0);
    assert_eq!((f.identical, f.partial), (0, f.calls), "{f:?}");
    assert!(f.fields.is_empty(), "{:?}", f.fields);
    for name in [NONE_COMPARED, "non_nuc_neu", "d_nonnucneu_dlnT"] {
        assert_eq!(f.not_compared.get(name), Some(&f.calls), "{name}");
    }
}

#[test]
fn na_entry_of_an_integer_or_logical_output_starts_as_the_marker() {
    // `i_lnT` and `doing_relax` are `NA` on entry and never written by
    // do_neu: they start away from MESA's exit value, not at the model
    // defaults, so the unwritten outputs differ.
    let s = add_column(SAMPLE, "SIN_DO_NEU_FOR_CELL", "i_lnT:i", "NA");
    let s = add_column(&s, "SIN_DO_NEU_FOR_CELL", "doing_relax:l", "NA");
    let s = add_column(&s, "SOUT_DO_NEU_FOR_CELL", "i_lnT:i", "2");
    let s = add_column(&s, "SOUT_DO_NEU_FOR_CELL", "doing_relax:l", "F");
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!(f.differing(), f.calls, "{f:?}");
    for name in ["i_lnT", "doing_relax"] {
        let t = &f.fields[name];
        assert_eq!((t.differ, t.unwritten), (f.calls, f.calls), "{name}");
    }
}

#[test]
fn record_of_an_undeclared_tag_is_a_format_error() {
    let s = format!("{SAMPLE}\nBOGUS 1 2 3\n");
    assert!(replay(Cursor::new(s.as_str()), &Controls::default()).is_err());
    // A declaration lasts one run, as the schemas do.
    let s = "RUN\nSCHEMA EOS a:i\nEOS 1\nRUN\nEOS 1\n";
    assert!(replay(Cursor::new(s), &Controls::default()).is_err());
}

/// Exit status of the replay binary on a capture holding `text`.
fn cli_status(name: &str, text: &str, extra: &[&str]) -> Option<i32> {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("{name}.replay"));
    std::fs::write(&path, text).expect("write capture");
    let out = Command::new(env!("CARGO_BIN_EXE_spyres-replay-state"))
        .arg(&path)
        .args(extra)
        .output()
        .expect("run binary");
    std::fs::remove_file(&path).expect("remove capture");
    out.status.code()
}

#[test]
fn cli_fails_when_nothing_is_replayed_or_a_tag_is_undeclared() {
    assert_eq!(cli_status("empty", "", &[]), Some(1));
    assert_eq!(cli_status("run_only", "RUN\n# header\n", &[]), Some(1));
    let other = "RUN\nSCHEMA EOS a:i\nEOS 1\n";
    assert_eq!(cli_status("other_family", other, &[]), Some(1));
    assert_eq!(cli_status("unknown_tag", "RUN\nBOGUS 1\n", &[]), Some(2));
}

#[test]
fn cli_never_passes_a_diagnostic_run() {
    // `--from-exit '*'` hydrates from MESA's exit record; whatever the
    // verdicts, the run is a diagnostic and exits nonzero.
    let s = SAMPLE
        .lines()
        .filter(|l| {
            !l.starts_with("SIN_") && !l.starts_with("SOUT_")
                || l.starts_with("SIN_DO_NEU_FOR_CELL ")
                || l.starts_with("SOUT_DO_NEU_FOR_CELL ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(cli_status("neu_only", &s, &[]), Some(0));
    assert_eq!(cli_status("neu_diag", &s, &["--from-exit", "*"]), Some(1));
    assert_eq!(
        cli_status("neu_diag_card", &s, &["--drop", "rho", "--scorecard", "x"]),
        Some(2)
    );
}

#[test]
fn u_flag_zero_dv_dt_index_keeps_the_momentum_slot() {
    // With u_flag MESA stores 0 in i_dv_dt and keeps the momentum equation
    // in i_du_dt (alloc.f90:2372-2386); SPYRES keeps it in i_dv_dt.
    let fm = field("i_dv_dt").expect("i_dv_dt is mapped");
    let mut m = StarModel::new(
        1,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let slot = m.layout.i_dv_dt;
    (fm.set)(&mut m, 0, &Value::Int(0)).expect("0 is MESA's u_flag value");
    assert_eq!(m.layout.i_dv_dt, slot);
    m.layout.i_u = Some(slot);
    assert_eq!((fm.get)(&m, 0, 1), Value::Int(0));
    m.layout.i_u = None;
    assert_eq!(
        (fm.get)(&m, 0, 1),
        Value::Int(i64::try_from(slot).expect("slot") + 1)
    );
    assert!((fm.set)(&mut m, 0, &Value::Int(-1)).is_err());
}

#[test]
fn exit_only_index_whose_getter_ignores_the_marker_is_not_compared() {
    // Under u_flag the `i_dv_dt` getter returns MESA's 0 whatever the
    // slot holds, so an exit-only `i_dv_dt = 0` cannot show whether Rust
    // wrote it: it is not compared, and the call is not identical.
    let s = add_column(HSE_SAMPLE, "SOUT_DO1_DENSITY_EQN", "i_dv_dt:i", "0");
    let f = &run_on(&s, &Controls::default()).families["DO1_DENSITY_EQN"];
    assert!(f.calls > 0);
    assert!(!f.fields.contains_key("i_dv_dt"), "{:?}", f.fields);
    assert_eq!(f.not_compared.get("i_dv_dt"), Some(&f.calls), "{f:?}");
    assert_eq!(f.identical, 0, "{f:?}");
}

#[test]
fn unrepresentable_entry_cell_starts_as_the_marker_and_is_counted() {
    // `mlt_mixing_type` on entry to the sample's `do1_mlt_2` is not a
    // `MixingType` code (MESA had not set it): the cell starts as the
    // marker, is counted, and the exit value Rust writes is compared.
    let f = &run(&Controls::default()).families["DO1_MLT_2"];
    assert!(f.calls > 0);
    assert_eq!(f.hydrate_errors, 0, "{:?}", f.first_hydrate_error);
    assert_eq!(
        f.unrepresentable_entries.get("mlt_mixing_type"),
        Some(&f.calls)
    );
    assert_eq!(f.unrepresentable_entries.len(), 1, "{f:?}");
    let t = &f.fields["mlt_mixing_type"];
    assert_eq!((t.compared, t.differ), (f.calls, 0));
}

#[test]
fn other_setter_errors_on_written_fields_stay_hydration_errors() {
    // An entry `i_lnT = 0` is not a 1-based slot: a malformed value, not
    // one the type cannot hold, so it fails hydration.
    let s = add_column(SAMPLE, "SIN_DO_NEU_FOR_CELL", "i_lnT:i", "0");
    let s = add_column(&s, "SOUT_DO_NEU_FOR_CELL", "i_lnT:i", "2");
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!(f.hydrate_errors, f.calls, "{f:?}");
    assert!(f.unrepresentable_entries.is_empty(), "{f:?}");
    assert_eq!(f.differing(), f.calls);
}

#[test]
fn scorecard_first_mismatch_carries_no_absolute_path() {
    let mut rep = Report::default();
    rep.families.insert(
        "X".into(),
        FamilyReport {
            calls: 1,
            first_error: Some(
                "line 3: table /a/b/helm_table.dat: not found".into(),
            ),
            ..FamilyReport::default()
        },
    );
    let tsv = scorecard_tsv(&rep, "c");
    assert!(
        tsv.contains("table <path>/helm_table.dat: not found"),
        "{tsv}"
    );
    assert!(!tsv.contains("/a/b"), "{tsv}");
}

#[test]
fn exit_column_of_the_wrong_shape_fails_the_call() {
    // A scalar recorded under a whole-column name.
    let s = rename_column(
        SAMPLE,
        "SOUT_DO_NEU_FOR_CELL",
        "non_nuc_neu",
        "non_nuc_neu@col",
    );
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    assert_eq!((f.compare_errors, f.differing()), (f.calls, f.calls));
}

#[test]
fn both_sides_failing_is_its_own_verdict() {
    // eval_eps_grav_and_partials fails on dt <= 0 (SPYRES eps_grav_cell);
    // MESA's exit record is given ierr = -1.
    let s = set_column(
        WD_SAMPLE,
        "SIN_EVAL_EPS_GRAV_AND_PARTIALS",
        "dt",
        "0000000000000000",
    );
    let s = set_column(&s, "SOUT_EVAL_EPS_GRAV_AND_PARTIALS", "arg_ierr", "-1");
    let f = &run_on(&s, &Controls::default()).families
        ["EVAL_EPS_GRAV_AND_PARTIALS"];
    assert_eq!((f.both_failed, f.identical, f.differing()), (f.calls, 0, 0));
    assert_eq!(f.mesa_ierr, f.calls);
}

#[test]
fn use_other_eps_grav_delegates_to_null_hook_with_identical_results() {
    // `#1792`: `use_other_eps_grav = T` calls `null_other_eps_grav` after the
    // standard `eps_grav` calculation and before `eps_grav_factor`, matching
    // `use_other_eps_grav = F`.
    let base = run_wd(&Controls::default());
    let f_base = &base.families["EVAL_EPS_GRAV_AND_PARTIALS"];
    let s = set_column(
        WD_SAMPLE,
        "SIN_EVAL_EPS_GRAV_AND_PARTIALS",
        "use_other_eps_grav",
        "T",
    );
    let with_hook = run_on(&s, &Controls::default());
    assert_compared_fields_identical(
        &with_hook,
        &["EVAL_EPS_GRAV_AND_PARTIALS"],
    );
    let f_hook = &with_hook.families["EVAL_EPS_GRAV_AND_PARTIALS"];
    assert_eq!(
        (
            f_hook.calls,
            f_hook.identical,
            f_hook.partial,
            f_hook.differing()
        ),
        (
            f_base.calls,
            f_base.identical,
            f_base.partial,
            f_base.differing()
        )
    );
}

#[test]
fn unwritten_integer_and_logical_outputs_missing_from_the_entry_differ() {
    // do_neu writes neither MESA's 1-based `i_lnT` nor `doing_relax`; with
    // the entry lacking them, the replay starts both away from MESA's
    // exit value so the unwritten outputs differ.
    let s = add_column(SAMPLE, "SOUT_DO_NEU_FOR_CELL", "i_lnT:i", "2");
    let s = add_column(&s, "SOUT_DO_NEU_FOR_CELL", "doing_relax:l", "F");
    let f = &run_on(&s, &Controls::default()).families["DO_NEU_FOR_CELL"];
    for name in ["i_lnT", "doing_relax"] {
        let t = &f.fields[name];
        assert_eq!((t.differ, t.unwritten), (f.calls, f.calls), "{name}");
    }
}

#[test]
fn mesa_one_based_layout_index_hydrates_a_zero_based_slot() {
    let fm = field("i_lnT").expect("i_lnT is mapped");
    let mut m = StarModel::new(
        1,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    (fm.set)(&mut m, 0, &Value::Int(2)).expect("index 2 hydrates");
    assert_eq!(m.layout.i_lnt, 1);
    assert_eq!((fm.get)(&m, 0, 1), Value::Int(2));
    assert!((fm.set)(&mut m, 0, &Value::Int(0)).is_err());
}

#[test]
fn duplicated_entry_seq_is_a_format_error() {
    let dup = SAMPLE
        .lines()
        .find(|l| l.starts_with("SIN_DO_NEU_FOR_CELL "))
        .expect("entry record");
    let s = SAMPLE.replacen(dup, &format!("{dup}\n{dup}"), 1);
    assert!(replay(Cursor::new(s.as_str()), &Controls::default()).is_err());
}

#[test]
fn flipped_input_bit_is_reported() {
    let r = run(&Controls {
        flip_input: Some("lnT".into()),
        ..Controls::default()
    });
    let f = &r.families["DO_NEU_FOR_CELL"];
    assert!(f.differing() > 0, "{:?}", differing(f));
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
    assert_eq!(f.differing(), f.calls, "{f:?}");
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
    lost.d1[27] = 1.0; // i_xtra1_m1, no StarAdOrder1 slot
    assert_eq!(access::lost_lane(&lost), Some(28));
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
