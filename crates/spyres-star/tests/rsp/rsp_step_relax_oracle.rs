// SPDX-License-Identifier: GPL-3.0-or-later
//! 0-ULP MESA `26.4.1` oracle replay and integration tests for unified `RSP`
//! split stepping (`star_evolve_step_part1`, `star_evolve_step_part2`,
//! `star_pick_next_timestep_after_step`, `star_finalize_terminated_step`,
//! `star_evolve_step_once`) and internal relax loops (`do_relax_num_steps`,
//! `do_relax_to_limit`, `do_relax_l_center`) (Refs #1785, Refs #1786).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use spyres_const::SECYER;
use spyres_eos::EosConfig;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::relax_extra::{
    do_relax_l_center, do_relax_num_steps, do_relax_to_limit,
};
use spyres_star::inlist::runner::{
    DefaultStarExtras, ExtrasDirective, StarExtras,
};
use spyres_star::{
    do_rsp_build_model, read_mod_str, rsp_setup_model, run_inlist_stage,
    star_evolve_step, star_evolve_step_once, star_evolve_step_part1,
    star_evolve_step_part2, star_finalize_terminated_step,
    star_pick_next_timestep_after_step, InlistBundle, RspConfig, StarControls,
    StarEvolveStepResult, StarJobControls, StarModel, StarPickTimestepOutcome,
    StarStepAttemptOutcome, PHASE_RELAX, PHASE_STARTING,
};

const RSP_STEP_RELAX_ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/rsp_step_relax/mesa_26_4_1_rsp_step_relax.tsv"
));

type OracleVectors = (Vec<(String, i64)>, Vec<(String, String)>);

static RSP_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct RspTempCaseDir {
    path: PathBuf,
}

impl RspTempCaseDir {
    fn from_rsp_bep_photo(tag: &str) -> (Self, InlistBundle) {
        let seq = RSP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("spyres_1785_{tag}_{}_{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp rsp oracle dir");

        let photo_src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("data")
            .join("mesa_26_4_1_photos")
            .join("rsp_BEP_x255");
        let bytes = std::fs::read(&photo_src).expect("read rsp_BEP_x255 bytes");
        std::fs::write(dir.join("saved_photo"), &bytes)
            .expect("stage saved_photo");

        let inlist = "&star_job\n\
                show_log_description_at_start = .false.\n\
                warn_run_star_extras = .false.\n\
                load_saved_photo = .true.\n\
                saved_photo_name = 'saved_photo'\n\
             /\n\n\
             &kap\n\
                Zbase = 0.01d0\n\
             /\n\n\
             &controls\n\
                photo_interval = 100000\n\
                profile_interval = 100000\n\
                history_interval = 100000\n\
                terminal_interval = 100000\n\
             /\n";
        std::fs::write(dir.join("inlist"), inlist).expect("write test inlist");
        let bundle = InlistBundle::from_file_in_case_dir(&dir, "inlist")
            .expect("parse test inlist");
        (Self { path: dir }, bundle)
    }
}

impl Drop for RspTempCaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn load_rsp_bep_model(tag: &str) -> (RspTempCaseDir, InlistBundle, StarModel) {
    let (dir, bundle) = RspTempCaseDir::from_rsp_bep_photo(tag);
    let model =
        init_or_update_model_from_bundle(&bundle, None, &mut DefaultStarExtras)
            .expect("init_or_update_model_from_bundle rsp_BEP_x255");
    (dir, bundle, model)
}

fn hex_f64(val: f64) -> String {
    format!("{:016X}", val.to_bits())
}

fn expected_oracle(case_id: &str) -> OracleVectors {
    let mut ints = Vec::new();
    let mut vals = Vec::new();
    for raw in RSP_STEP_RELAX_ORACLE_TSV.lines() {
        if raw.is_empty() || raw.starts_with('#') || raw.starts_with("case_id")
        {
            continue;
        }
        let cols: Vec<&str> = raw.split('\t').collect();
        assert!(cols.len() >= 6, "malformed oracle row: {raw}");
        if cols[0] != case_id {
            continue;
        }
        let field = cols[2].to_string();
        match cols[3] {
            "int" => {
                let v = cols[5]
                    .trim()
                    .parse::<i64>()
                    .unwrap_or_else(|e| panic!("bad int in {raw}: {e}"));
                ints.push((field, v));
            }
            "val" => {
                vals.push((field, cols[4].trim().to_string()));
            }
            other => panic!("unknown oracle part '{other}' in {raw}"),
        }
    }
    assert!(!ints.is_empty(), "missing oracle ints for {case_id}");
    assert!(!vals.is_empty(), "missing oracle vals for {case_id}");
    (ints, vals)
}

fn push_snapshot(
    prefix: &str,
    model: &StarModel,
    emit_old_mn: bool,
    ints: &mut Vec<(String, i64)>,
    vals: &mut Vec<(String, String)>,
) {
    ints.push((
        format!("{prefix}model_number"),
        i64::try_from(model.model_number).expect("model_number"),
    ));
    if emit_old_mn {
        ints.push((
            format!("{prefix}model_number_old"),
            i64::try_from(model.model_number_old).expect("model_number_old"),
        ));
    }
    ints.push((
        format!("{prefix}doing_first_model_of_run"),
        i64::from(model.doing_first_model_of_run),
    ));
    ints.push((
        format!("{prefix}why_tlim"),
        i64::try_from(model.why_tlim).expect("why_tlim"),
    ));
    ints.push((
        format!("{prefix}phase_of_evolution"),
        i64::from(model.aux.step_hist.phase_of_evolution),
    ));

    vals.push((format!("{prefix}time"), hex_f64(model.time_sec)));
    vals.push((format!("{prefix}time_old"), hex_f64(model.time_old_sec)));
    vals.push((format!("{prefix}star_age"), hex_f64(model.star_age)));
    vals.push((format!("{prefix}dt"), hex_f64(model.dt)));
    vals.push((format!("{prefix}dt_next"), hex_f64(model.dt_next)));
    vals.push((format!("{prefix}rsp_dt"), hex_f64(model.aux.rsp.rsp_dt)));
    vals.push((
        format!("{prefix}total_energy"),
        hex_f64(model.aux.total_energy),
    ));
    vals.push((
        format!("{prefix}total_energy_old"),
        hex_f64(model.aux.step_hist.total_energy_old),
    ));
    vals.push((
        format!("{prefix}error_in_energy_conservation"),
        hex_f64(model.aux.step_hist.error_in_energy_conservation),
    ));
    vals.push((format!("{prefix}L_center"), hex_f64(model.l_center)));
    vals.push((format!("{prefix}r(1)"), hex_f64(model.r[0])));
    vals.push((format!("{prefix}v(1)"), hex_f64(model.v[0])));
    vals.push((format!("{prefix}L(1)"), hex_f64(model.lum[0])));
    if model.nz >= 75 {
        vals.push((
            format!("{prefix}RSP_Et(75)"),
            hex_f64(model.aux.rsp.et_rsp[74]),
        ));
        let max_et = model.aux.rsp.et_rsp[..model.nz]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, spyres_autodiff::f_max_mesa);
        vals.push((format!("{prefix}max_RSP_Et"), hex_f64(max_et)));
    }
}

fn assert_matches_oracle(case_id: &str, actual: &OracleVectors) {
    let (exp_ints, exp_vals) = expected_oracle(case_id);
    assert_eq!(actual.0, exp_ints, "{case_id} int fields mismatch");
    assert_eq!(actual.1, exp_vals, "{case_id} f64 binary64 bits mismatch");
}

fn run_split_step(model: &mut StarModel, extras: &mut dyn StarExtras) {
    let p1 = star_evolve_step_part1(model, true, true, true, extras)
        .expect("rsp part1");
    let conv = match star_evolve_step_part2(model, p1, true, true, true, extras)
        .expect("rsp part2")
    {
        StarStepAttemptOutcome::Converged(c) => c,
        StarStepAttemptOutcome::Retry { reason, .. } => {
            panic!("unexpected rsp retry: {reason}")
        }
    };
    match star_pick_next_timestep_after_step(model, &conv, 0, extras)
        .expect("rsp pick_next_timestep")
    {
        StarPickTimestepOutcome::KeepGoing(_) => {}
        StarPickTimestepOutcome::Retry { reason, .. } => {
            panic!("unexpected rsp timestep retry: {reason}")
        }
    }
}

fn cached_part1_part2_pick() -> &'static OracleVectors {
    static CACHE: OnceLock<OracleVectors> = OnceLock::new();
    CACHE.get_or_init(|| {
        spyres_math::with_numerics_mode(
            spyres_math::NumericsMode::Strict,
            || {
                let (_dir, _bundle, mut model) =
                    load_rsp_bep_model("split_pick");
                let mut extras = DefaultStarExtras;
                let mut ints = Vec::new();
                let mut vals = Vec::new();
                run_split_step(&mut model, &mut extras);
                push_snapshot("s1_", &model, true, &mut ints, &mut vals);
                run_split_step(&mut model, &mut extras);
                push_snapshot("s2_", &model, true, &mut ints, &mut vals);
                (ints, vals)
            },
        )
    })
}

fn cached_relax_num_steps() -> &'static OracleVectors {
    static CACHE: OnceLock<OracleVectors> = OnceLock::new();
    CACHE.get_or_init(|| {
        spyres_math::with_numerics_mode(
            spyres_math::NumericsMode::Strict,
            || {
                let (_dir, bundle, mut model) =
                    load_rsp_bep_model("rel_num_steps");
                let mut extras = DefaultStarExtras;
                do_relax_num_steps(&mut model, 2, -1.0, &mut extras)
                    .expect("do_relax_num_steps on RSP model");
                let mut ints = Vec::new();
                let mut vals = Vec::new();
                push_snapshot("rel_", &model, false, &mut ints, &mut vals);

                run_inlist_stage(&mut model, &bundle, &mut extras, Some(1))
                    .expect("post relax_num_steps stage step");
                push_snapshot("post_", &model, true, &mut ints, &mut vals);
                (ints, vals)
            },
        )
    })
}

fn cached_relax_to_limit_no_restore() -> &'static OracleVectors {
    static CACHE: OnceLock<OracleVectors> = OnceLock::new();
    CACHE.get_or_init(|| {
        spyres_math::with_numerics_mode(
            spyres_math::NumericsMode::Strict,
            || {
                let (_dir, bundle, mut model) =
                    load_rsp_bep_model("rel_to_limit");
                let mut extras = DefaultStarExtras;
                model.controls.max_model_number = Some(model.model_number + 2);
                do_relax_to_limit(&mut model, false, &mut extras)
                    .expect("do_relax_to_limit restore_at_end=false on RSP");
                let mut ints = Vec::new();
                let mut vals = Vec::new();
                push_snapshot("rel_", &model, true, &mut ints, &mut vals);

                model.controls.max_model_number = None;
                run_inlist_stage(&mut model, &bundle, &mut extras, Some(1))
                    .expect("post relax_to_limit stage step");
                push_snapshot("post_", &model, true, &mut ints, &mut vals);
                (ints, vals)
            },
        )
    })
}

fn cached_relax_l_center() -> &'static OracleVectors {
    static CACHE: OnceLock<OracleVectors> = OnceLock::new();
    CACHE.get_or_init(|| {
        spyres_math::with_numerics_mode(
            spyres_math::NumericsMode::Strict,
            || {
                let (_dir, bundle, mut model) =
                    load_rsp_bep_model("rel_l_center");
                let mut extras = DefaultStarExtras;
                run_inlist_stage(&mut model, &bundle, &mut extras, Some(1))
                    .expect("pre relax_l_center stage step");
                let target_l = model.l_center * 1.1;
                let dt_relax = model.dt_next;
                do_relax_l_center(
                    &mut model,
                    target_l,
                    0.4,
                    dt_relax,
                    &mut extras,
                )
                .expect("do_relax_l_center on RSP model");
                let mut ints = Vec::new();
                let mut vals = Vec::new();
                push_snapshot("rel_", &model, true, &mut ints, &mut vals);

                run_inlist_stage(&mut model, &bundle, &mut extras, Some(1))
                    .expect("post relax_l_center stage step");
                push_snapshot("post_", &model, true, &mut ints, &mut vals);
                (ints, vals)
            },
        )
    })
}

#[test]
fn rsp_part1_part2_pick_matches_mesa_26_4_1_oracle_0ulp() {
    assert_matches_oracle("rsp_part1_part2_pick", cached_part1_part2_pick());
}

#[test]
fn rsp_relax_num_steps_matches_mesa_26_4_1_oracle_0ulp() {
    let actual = cached_relax_num_steps();
    assert_matches_oracle("rsp_relax_num_steps", actual);
    assert!(
        actual.0.iter().any(|(k, v)| k == "rel_phase_of_evolution"
            && *v == i64::from(PHASE_RELAX)),
        "relax must leave phase_of_evolution == PHASE_RELAX"
    );
}

#[test]
fn rsp_relax_to_limit_no_restore_matches_mesa_26_4_1_oracle_0ulp() {
    assert_matches_oracle(
        "rsp_relax_to_limit_no_restore",
        cached_relax_to_limit_no_restore(),
    );
}

#[test]
fn rsp_relax_l_center_matches_mesa_26_4_1_oracle_0ulp() {
    assert_matches_oracle("rsp_relax_l_center", cached_relax_l_center());
}

#[test]
fn rsp_step_relax_oracle_tsv_consumes_every_row() {
    let cases = [
        ("rsp_part1_part2_pick", cached_part1_part2_pick()),
        ("rsp_relax_num_steps", cached_relax_num_steps()),
        (
            "rsp_relax_to_limit_no_restore",
            cached_relax_to_limit_no_restore(),
        ),
        ("rsp_relax_l_center", cached_relax_l_center()),
    ];
    let mut seen_keys: HashSet<(String, String)> = HashSet::new();
    let mut data_rows = 0_usize;
    for raw in RSP_STEP_RELAX_ORACLE_TSV.lines() {
        if raw.is_empty() || raw.starts_with('#') || raw.starts_with("case_id")
        {
            continue;
        }
        data_rows += 1;
        let cols: Vec<&str> = raw.split('\t').collect();
        seen_keys.insert((cols[0].to_string(), cols[2].to_string()));
    }
    let mut checked = 0_usize;
    for (cid, actual) in cases {
        let (exp_ints, exp_vals) = expected_oracle(cid);
        checked += exp_ints.len() + exp_vals.len();
        assert_eq!(actual.0, exp_ints, "case {cid} ints");
        assert_eq!(actual.1, exp_vals, "case {cid} vals");
        for (k, _) in &exp_ints {
            assert!(seen_keys.contains(&(cid.to_string(), k.clone())));
        }
        for (k, _) in &exp_vals {
            assert!(seen_keys.contains(&(cid.to_string(), k.clone())));
        }
    }
    assert_eq!(checked, data_rows);
}

fn delta_scuti_model() -> StarModel {
    let mut ctrl = StarControls {
        rsp_mass: 2.0,
        rsp_teff: 6900.0,
        rsp_l: 30.0,
        rsp_x: 0.70,
        rsp_z: 0.02,
        zbase: 0.02,
        rsp: RspConfig {
            alfam: 0.25,
            alfa: 1.2,
            kick_vsurf_km_per_sec: 3.0,
            fraction_1st_overtone: 0.5,
            ..Default::default()
        },
        ..Default::default()
    };
    ctrl.output.write_profiles_flag = false;
    let job = StarJobControls {
        create_rsp_model: true,
        initial_zfracs: 6,
        set_initial_age: true,
        initial_age: 0.0,
        set_initial_model_number: true,
        initial_model_number: 0,
        set_initial_cumulative_energy_error: true,
        new_cumulative_energy_error: 0.0,
        ..Default::default()
    };
    let kap = KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase: ctrl.rsp_z,
        ..Default::default()
    };
    let (mut built, _) =
        do_rsp_build_model(ctrl, job, EosConfig::default(), kap, None)
            .expect("build delta scuti rsp model");
    rsp_setup_model(&mut built, true, false).expect("rsp setup model");
    built.aux.rsp.have_set_velocities = false;
    built
}

#[test]
fn rsp_part1_part2_pick_matches_star_evolve_step_on_fresh_lina_model() {
    let mut m_full = delta_scuti_model();
    let mut m_split = m_full.clone();
    let mut extras = DefaultStarExtras;

    for step in 1..=2 {
        let rep_full = star_evolve_step(&mut m_full, false, true, true)
            .unwrap_or_else(|e| panic!("full step {step} failed: {e}"));
        let p1 =
            star_evolve_step_part1(&mut m_split, true, true, true, &mut extras)
                .unwrap_or_else(|e| panic!("part1 step {step} failed: {e}"));
        let conv = match star_evolve_step_part2(
            &mut m_split,
            p1,
            true,
            true,
            true,
            &mut extras,
        )
        .unwrap_or_else(|e| panic!("part2 step {step} failed: {e}"))
        {
            StarStepAttemptOutcome::Converged(c) => c,
            StarStepAttemptOutcome::Retry { reason, .. } => {
                panic!("unexpected split retry on step {step}: {reason}")
            }
        };
        let rep_split = match star_pick_next_timestep_after_step(
            &mut m_split,
            &conv,
            0,
            &mut extras,
        )
        .unwrap_or_else(|e| panic!("pick_next step {step} failed: {e}"))
        {
            StarPickTimestepOutcome::KeepGoing(r) => r,
            StarPickTimestepOutcome::Retry { reason, .. } => {
                panic!("unexpected pick retry on step {step}: {reason}")
            }
        };

        assert_eq!(rep_split.model_number, rep_full.model_number);
        assert_eq!(rep_split.dt.to_bits(), rep_full.dt.to_bits());
        assert_eq!(rep_split.dt_next.to_bits(), rep_full.dt_next.to_bits());
        assert_eq!(m_split.time_sec.to_bits(), m_full.time_sec.to_bits());
        assert_eq!(
            m_split.time_old_sec.to_bits(),
            m_full.time_old_sec.to_bits()
        );
        assert_eq!(m_split.r[0].to_bits(), m_full.r[0].to_bits());
        assert_eq!(m_split.v[0].to_bits(), m_full.v[0].to_bits());
        assert_eq!(m_split.lum[0].to_bits(), m_full.lum[0].to_bits());
        assert_eq!(
            m_split.aux.rsp.et_rsp[74].to_bits(),
            m_full.aux.rsp.et_rsp[74].to_bits()
        );
        assert_eq!(
            m_split.aux.step_hist.phase_of_evolution,
            m_full.aux.step_hist.phase_of_evolution
        );
        assert_eq!(m_split.why_tlim, m_full.why_tlim);
        assert_eq!(
            m_split.aux.step_hist.need_to_save_profiles_now,
            m_full.aux.step_hist.need_to_save_profiles_now
        );
        if step == 1 {
            // LINA step 1 sets `need_to_save_profiles_now = .true.` (`rsp.f90:432,477`).
            assert!(m_full.aux.step_hist.need_to_save_profiles_now);
        } else {
            assert!(!m_full.aux.step_hist.need_to_save_profiles_now);
        }
        assert!(!m_full.aux.burn_zone_mass_non_rsp_computed);
        assert!(!m_split.aux.burn_zone_mass_non_rsp_computed);
    }
}

#[test]
fn rsp_star_evolve_step_once_and_outer_retry_redo_behave_like_mesa() {
    struct OnceDirectiveExtras {
        directive: ExtrasDirective,
        fired: bool,
    }
    impl StarExtras for OnceDirectiveExtras {
        fn extras_check_model(
            &mut self,
            _m: &mut StarModel,
        ) -> ExtrasDirective {
            if self.fired {
                ExtrasDirective::KeepGoing
            } else {
                self.fired = true;
                self.directive.clone()
            }
        }
    }

    // 1. `star_evolve_step_once` + `star_pick_next_timestep_after_step`
    //    matches `star_evolve_step` bit-for-bit on `rsp_BEP_x255`.
    let (_dir, _bundle, mut m_once) = load_rsp_bep_model("step_once");
    let mut m_full = m_once.clone();
    let mut extras = DefaultStarExtras;
    let rep_full =
        star_evolve_step(&mut m_full, true, true, true).expect("full step");
    let conv_once = match star_evolve_step_once(&mut m_once, true, &mut extras)
        .expect("step_once")
    {
        StarEvolveStepResult::KeepGoing(c) => c,
        other => panic!("unexpected step_once outcome: {other:?}"),
    };
    let rep_once = match star_pick_next_timestep_after_step(
        &mut m_once,
        &conv_once,
        0,
        &mut extras,
    )
    .expect("pick_next_timestep after step_once")
    {
        StarPickTimestepOutcome::KeepGoing(r) => r,
        StarPickTimestepOutcome::Retry { reason, .. } => {
            panic!("unexpected retry: {reason}")
        }
    };
    assert_eq!(rep_once.dt.to_bits(), rep_full.dt.to_bits());
    assert_eq!(rep_once.dt_next.to_bits(), rep_full.dt_next.to_bits());
    assert_eq!(m_once.r[0].to_bits(), m_full.r[0].to_bits());

    // 2. Outer `Retry` once then `KeepGoing` exercises `set_current_to_old_rsp`
    //    and `aux.rsp` clock restoration in `restore_attempt_state`.
    let mut m_retry = m_once.clone();
    let base_retries = m_retry.num_retries;
    let base_time = m_retry.time_sec;
    let retry_fac = m_retry.controls.ts_stop.timestep_factor_for_retries;
    let max_dt_fac = m_retry.controls.ts_stop.max_timestep_factor;
    let steps_per_cycle =
        u32::try_from(m_retry.controls.rsp_target_steps_per_cycle)
            .expect("rsp_target_steps_per_cycle fits u32");
    let rsp_target_dt = m_retry.aux.rsp.period / f64::from(steps_per_cycle);
    let expected_retry_dt = spyres_autodiff::f_min_mesa(
        rsp_target_dt,
        m_retry.dt_next * retry_fac * max_dt_fac,
    );
    let mut retry_extras = OnceDirectiveExtras {
        directive: ExtrasDirective::Retry,
        fired: false,
    };
    let rep_retry = spyres_star::star_evolve_step_with_extras(
        &mut m_retry,
        true,
        true,
        true,
        &mut retry_extras,
    )
    .expect("RSP step recovers cleanly from outer Retry");
    assert!(retry_extras.fired);
    assert_eq!(m_retry.num_retries, base_retries + 1);
    assert_eq!(rep_retry.retries, 1);
    assert_eq!(rep_retry.dt.to_bits(), expected_retry_dt.to_bits());
    assert_eq!(
        m_retry.time_sec.to_bits(),
        (base_time + expected_retry_dt).to_bits()
    );
    assert_eq!(
        m_retry.aux.rsp.time_sec.to_bits(),
        m_retry.time_sec.to_bits()
    );

    // 3. Outer `Redo` once then `KeepGoing` increments `num_redos` cleanly.
    let mut m_redo = m_once;
    let base_redos = m_redo.num_redos;
    let mut redo_extras = OnceDirectiveExtras {
        directive: ExtrasDirective::Redo,
        fired: false,
    };
    let _rep_redo = spyres_star::star_evolve_step_with_extras(
        &mut m_redo,
        true,
        true,
        true,
        &mut redo_extras,
    )
    .expect("RSP step recovers cleanly from outer Redo");
    assert!(redo_extras.fired);
    assert_eq!(m_redo.num_redos, base_redos + 1);
    assert_eq!(m_redo.aux.rsp.time_sec.to_bits(), m_redo.time_sec.to_bits());
}

#[test]
fn rsp_star_finalize_terminated_step_sets_rsp_dt_next_and_preserves_first_model_flag(
) {
    let mod_text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("tests/fixtures/golden/rsp/rsp_Delta_Scuti_cycle0.mod"),
    )
    .expect("read delta scuti cycle0.mod");
    let ctrl = StarControls {
        rsp_mass: 2.0,
        rsp_teff: 6900.0,
        rsp_l: 30.0,
        rsp_x: 0.70,
        rsp_z: 0.02,
        zbase: 0.02,
        rsp_flag: true,
        rsp_target_steps_per_cycle: 120,
        ..Default::default()
    };
    let mut model = read_mod_str(&mod_text, ctrl, StarJobControls::default())
        .expect("read_mod_str delta scuti");
    rsp_setup_model(&mut model, false, false).expect("rsp setup");
    assert_eq!(model.aux.step_hist.phase_of_evolution, PHASE_STARTING);
    assert!(model.doing_first_model_of_run);

    let mut extras = DefaultStarExtras;
    let p1 = star_evolve_step_part1(&mut model, true, true, false, &mut extras)
        .expect("rsp part1");
    let conv = match star_evolve_step_part2(
        &mut model,
        p1,
        true,
        true,
        true,
        &mut extras,
    )
    .expect("rsp part2")
    {
        StarStepAttemptOutcome::Converged(c) => c,
        StarStepAttemptOutcome::Retry { reason, .. } => {
            panic!("unexpected retry: {reason}")
        }
    };
    let expected_rsp_dt = model.aux.rsp.rsp_dt;
    assert!(expected_rsp_dt > 0.0 && expected_rsp_dt.is_finite());
    let rep = star_finalize_terminated_step(&mut model, &conv, 0);
    assert_eq!(rep.dt_next.to_bits(), expected_rsp_dt.to_bits());
    assert_eq!(model.dt_next.to_bits(), expected_rsp_dt.to_bits());
    assert_eq!(model.why_tlim, 32); // TLIM_MAX_TIMESTEP
    assert!(model.doing_first_model_of_run);
    assert!(!model.aux.burn_zone_mass_non_rsp_computed);
    assert_eq!((model.star_age - model.time_sec / SECYER).abs(), 0.0);
}
