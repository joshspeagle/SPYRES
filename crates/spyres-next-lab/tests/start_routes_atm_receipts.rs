// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration checks verifying non-default atmosphere receipts across all
//! four start routes (`pre_ms`, `create_initial_model`, `saved_model`, and
//! `relax`) without modifying `prems_relax.rs`.

use std::path::{Path, PathBuf};
use std::process::Command;

use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::receipts::{
    Claim, Expectation, ReceiptHandle, ReceiptValue,
};
use spyres_next_star::relax::relax;
use spyres_next_star::relax_ops::RelaxNumSteps;
use spyres_next_star::run::evolve;
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_start_atm_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn run_star_run(
    work: &Path,
    out: &Path,
    inlist: &Path,
    start: &str,
    mesa: &Path,
) -> (bool, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let output = cmd
        .current_dir(work)
        .env("MESA_DIR", mesa)
        .env("STAR_START", start)
        .env("STAR_INLISTS", inlist)
        .args(["-", out.to_str().expect("utf8 out"), "control", "1"])
        .output()
        .expect("run star_run");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let run_txt =
        std::fs::read_to_string(out.join("run.txt")).unwrap_or_default();
    (output.status.success(), stderr, run_txt)
}

#[test]
fn saved_model_route_records_non_default_table_atmosphere_receipt() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let dir = tmp_dir("saved_mod");
    let work = dir.join("work");
    let out = dir.join("out");
    std::fs::create_dir_all(&work).expect("mkdir work");
    std::fs::create_dir_all(&out).expect("mkdir out");
    let timing = mesa.join("star/test_suite/timing");
    std::fs::copy(timing.join("standard_zams.mod"), work.join("zams.mod"))
        .expect("copy zams.mod");
    let src_dir = work.join("src");
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    std::fs::copy(
        timing.join("src/run_star_extras.f90"),
        src_dir.join("run_star_extras.f90"),
    )
    .expect("copy extras");
    let inlist = work.join("inlist_saved_atm");
    std::fs::write(
        &inlist,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'zams.mod'\n\
         /\n\
         &kap\n\
           use_type2_opacities = .false.\n\
         /\n\
         &controls\n\
           atm_option = 'table'\n\
           atm_table = 'photosphere'\n\
         /\n",
    )
    .expect("write inlist");

    let (ok, stderr, run_txt) =
        run_star_run(&work, &out, &inlist, "mod", &mesa);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        ok,
        "saved_model star_run failed:\nstderr:\n{stderr}\n{run_txt}"
    );
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
    assert!(run_txt.contains("receipts:"), "{run_txt}");
}

#[test]
fn pre_ms_route_records_non_default_iterated_ttau_receipt() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let dir = tmp_dir("pre_ms");
    let work = dir.join("work");
    let out = dir.join("out");
    std::fs::create_dir_all(&work).expect("mkdir work");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(work.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        work.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");
    let inlist = work.join("inlist_pre_ms_atm");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .true.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           initial_y = 0.28d0\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'iterated'\n\
         /\n",
    )
    .expect("write inlist");

    let cfg = CaseConfig::read(&inlist, &mesa).expect("read pre_ms inlist");
    let exps = cfg.receipt_expectations();
    assert!(
        exps.iter().any(|e| {
            e.name == "atm_t_tau_opacity"
                && e.value == ReceiptValue::Str("iterated".to_owned())
        }),
        "missing atm_t_tau_opacity='iterated' expectation: {exps:?}"
    );

    let (ok, stderr, run_txt) =
        run_star_run(&work, &out, &inlist, "prems", &mesa);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok, "pre_ms star_run failed:\nstderr:\n{stderr}\n{run_txt}");
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
}

#[test]
fn create_initial_model_route_preserves_non_default_iterated_ttau_expectation()
{
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let dir = tmp_dir("init_model");
    let work = dir.join("work");
    let out = dir.join("out");
    std::fs::create_dir_all(&work).expect("mkdir work");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(work.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        work.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");
    let inlist = work.join("inlist_init_model_atm");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_initial_model = .true.\n\
           mass_in_gm_for_create_initial_model = 1.9892d31\n\
           radius_in_cm_for_create_initial_model = 3.5d10\n\
         /\n\
         &kap\n\
           Zbase = 0.0001d0\n\
           kap_lowT_prefix = 'lowT_Freedman11'\n\
         /\n\
         &controls\n\
           initial_z = 0.0001d0\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'iterated'\n\
         /\n",
    )
    .expect("write inlist");

    let cfg =
        CaseConfig::read(&inlist, &mesa).expect("read initial_model inlist");
    let exps = cfg.receipt_expectations();
    assert!(
        exps.iter().any(|e| {
            e.name == "atm_t_tau_opacity"
                && e.value == ReceiptValue::Str("iterated".to_owned())
        }),
        "missing atm_t_tau_opacity='iterated' expectation: {exps:?}"
    );

    let (ok, stderr, run_txt) =
        run_star_run(&work, &out, &inlist, "initial_model", &mesa);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        ok,
        "create_initial_model star_run failed:\nstderr:\n{stderr}\n{run_txt}"
    );
    assert!(!run_txt.contains("CFG_RECEIPT_"), "{run_txt}");
}

#[test]
fn relax_route_forks_cleanly_and_records_non_default_iterated_ttau_after_relax()
{
    let exps = vec![
        Expectation {
            group: "controls",
            name: "atm_option".to_owned(),
            value: ReceiptValue::Str("t_tau".to_owned()),
            source: "inlist:1".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_t_tau_opacity".to_owned(),
            value: ReceiptValue::Str("iterated".to_owned()),
            source: "inlist:2".to_owned(),
            waiting_on: None,
        },
    ];
    let rc = ReceiptHandle::new(exps);
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.surface = Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::Iterated {
            errtol: 1.0e-5,
            max_iters: 100,
        },
        pextra_factor: 0.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    });
    cfg.receipts = Some(rc.clone());

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e3 * YEAR;

    let mut op = RelaxNumSteps {
        n: 1,
        max_dt: 1.0e3 * YEAR,
    };
    let (relaxed, after_cfg) =
        relax::<Exact>(&cfg, start, &mut op).expect("relax ok");
    assert!(!rc.is_checked(), "relax must not finalize parent book");
    assert_eq!(rc.override_count(), 0, "relax must not pollute parent book");

    evolve::<Exact>(&after_cfg, relaxed.final_state, 0.0, 1, |_, _, _| {})
        .expect("evolution step 1 after relax passes");
    assert!(rc.is_checked());
    assert!(matches!(
        rc.claim("atm_t_tau_opacity"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "iterated"
    ));
}
