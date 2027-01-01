// SPDX-License-Identifier: GPL-3.0-or-later
//! Proof tests for run receipts (`#2432` item 1):
//! 1. Fault #1 (`do_element_diffusion = .true.` silently zeroed in astero fits)
//!    stops after step 1 unless explicitly recorded via `record_override`.
//! 2. Fault #2 (`hot_wind_scheme = 'Dutch'` / `Dutch_scaling_factor = 20` never
//!    taken by `PointMassDriver`) stops after step 1 unless claimed (`Taken`
//!    or `Waiting`).
//! 3. Typed `ReceiptValue` tolerance, Fortran literal parsing, and all 6
//!    domains (wind, diffusion, mixing, rotation, burning,
//!    `years_for_initial_dt`).

use spyres_next_star::receipts::{
    format_violations, Expectation, ReceiptBook, ReceiptHandle, ReceiptValue,
    Severity, ViolationKind, FINDING_MISMATCH, FINDING_NOT_TAKEN,
};

#[test]
fn receipts_fault1_astero_zeroed_diffusion_class_factor_stops_run() {
    let expectations = vec![
        Expectation {
            group: "controls",
            name: "do_element_diffusion".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist_project:42".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "diffusion_class_factor".to_owned(),
            value: ReceiptValue::FloatSlice(vec![1.0, 1.0, 1.0]),
            source: "inlist_project:45".to_owned(),
            waiting_on: None,
        },
    ];

    // Fault restored: adapter zeroes class_factor to params.my_param3 = 0.0
    // without calling record_override.
    let rc = ReceiptHandle::new(expectations.clone());
    let at = "crates/spyres-next-star/src/recipe.rs:2266";
    rc.take(
        "do_element_diffusion",
        ReceiptValue::Bool(true),
        "StarConfig::components",
        at,
    );
    rc.take(
        "diffusion_class_factor",
        ReceiptValue::FloatSlice(vec![0.0, 0.0, 0.0]),
        "StarConfig::components",
        at,
    );
    let errs = rc
        .verify_after_step1()
        .expect_err("silently zeroed diffusion_class_factor must stop the run");
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].severity, Severity::Error);
    assert_eq!(errs[0].finding_id, FINDING_MISMATCH);
    assert!(errs[0].bypassable);
    assert_eq!(errs[0].name, "diffusion_class_factor");
    assert_eq!(errs[0].source, "inlist_project:45");
    assert!(matches!(errs[0].kind, ViolationKind::ValueMismatch { .. }));
    let msg = format_violations(&errs);
    assert!(msg.contains("diffusion_class_factor"), "{msg}");
    assert!(msg.contains("inlist_project:45"), "{msg}");
    assert!(msg.contains("recipe.rs"), "{msg}");

    // Sibling: when diffusion_class_factor is genuinely overridden by an active
    // search parameter and recorded explicitly, verification passes.
    let rc_ok = ReceiptHandle::new(expectations);
    rc_ok.record_override(
        "diffusion_class_factor",
        ReceiptValue::FloatSlice(vec![1.0, 1.0, 1.0]),
        ReceiptValue::FloatSlice(vec![0.0, 0.0, 0.0]),
        "astero search param my_param3",
        "crates/spyres-next-astero/src/adapter.rs:519",
    );
    rc_ok.take(
        "do_element_diffusion",
        ReceiptValue::Bool(true),
        "StarConfig::components",
        at,
    );
    rc_ok.take(
        "diffusion_class_factor",
        ReceiptValue::FloatSlice(vec![0.0, 0.0, 0.0]),
        "StarConfig::components",
        at,
    );
    assert!(rc_ok
        .verify_after_step1()
        .expect("override must pass")
        .is_some());

    // Sibling: if do_element_diffusion is dropped entirely (never built),
    // both expectations fail as NotTaken.
    let rc_drop = ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "do_element_diffusion".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist_project:42".to_owned(),
        waiting_on: None,
    }]);
    let drop_errs = rc_drop
        .verify_after_step1()
        .expect_err("dropped do_element_diffusion must stop the run");
    assert_eq!(drop_errs.len(), 1);
    assert_eq!(drop_errs[0].severity, Severity::Error);
    assert_eq!(drop_errs[0].finding_id, FINDING_NOT_TAKEN);
    assert!(drop_errs[0].bypassable);
    assert_eq!(drop_errs[0].kind, ViolationKind::NotTaken);
    let drop_msg = format_violations(&drop_errs);
    assert!(drop_msg.contains("do_element_diffusion"), "{drop_msg}");
    assert!(drop_msg.contains("inlist_project:42"), "{drop_msg}");
}

#[test]
fn receipts_fault2_point_mass_driver_missing_wind_stops_run() {
    let expectations = vec![
        Expectation {
            group: "controls",
            name: "hot_wind_scheme".to_owned(),
            value: ReceiptValue::Str("dutch".to_owned()),
            source: "inlist1:60".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "dutch_scaling_factor".to_owned(),
            value: ReceiptValue::Float(20.0),
            source: "inlist1:63".to_owned(),
            waiting_on: None,
        },
    ];

    // Fault restored: PointMassDriver never calls wind_mass_rate*, so no wind
    // receipt is emitted.
    let rc = ReceiptHandle::new(expectations.clone());
    let errs = rc
        .verify_after_step1()
        .expect_err("unconsumed Dutch wind in PointMassDriver must stop run");
    assert_eq!(errs.len(), 2);
    let msg = format_violations(&errs);
    assert!(msg.contains("hot_wind_scheme"), "{msg}");
    assert!(msg.contains("dutch_scaling_factor"), "{msg}");
    assert!(msg.contains("inlist1:60"), "{msg}");
    assert!(msg.contains("inlist1:63"), "{msg}");

    // Sibling 1: wind consumer takes both with matching typed values.
    let rc_taken = ReceiptHandle::new(expectations.clone());
    rc_taken.take(
        "hot_wind_scheme",
        ReceiptValue::Str("Dutch".to_owned()),
        "evolve_core/wind_mass_rate",
        "crates/spyres-next-star/src/run.rs:3751",
    );
    rc_taken.take(
        "dutch_scaling_factor",
        ReceiptValue::Float(20.0),
        "evolve_core/wind_mass_rate",
        "crates/spyres-next-star/src/run.rs:3751",
    );
    assert!(rc_taken
        .verify_after_step1()
        .expect("matching wind receipts must pass")
        .is_some());

    // Sibling 2: wind consumer wired and explicitly waiting for a gate.
    let rc_wait = ReceiptHandle::new(expectations);
    rc_wait.wait(
        "hot_wind_scheme",
        "Teff/central-T/Ledd wind gate",
        "evolve_core/wind_mass_rate",
        "crates/spyres-next-star/src/run.rs:3751",
    );
    rc_wait.wait(
        "dutch_scaling_factor",
        "Teff/central-T/Ledd wind gate",
        "evolve_core/wind_mass_rate",
        "crates/spyres-next-star/src/run.rs:3751",
    );
    assert!(rc_wait
        .verify_after_step1()
        .expect("waiting wind receipts must pass")
        .is_some());
    let summary = rc_wait.summary_lines().join("\n");
    assert!(summary.contains("waiting:"), "{summary}");
    assert!(
        summary.contains("Teff/central-T/Ledd wind gate"),
        "{summary}"
    );
}

#[test]
fn receipts_typed_value_tolerance_and_fortran_parsing() {
    assert_eq!(
        ReceiptValue::parse_fortran("20d0"),
        ReceiptValue::Float(20.0)
    );
    assert_eq!(
        ReceiptValue::parse_fortran("1.5D-3"),
        ReceiptValue::Float(1.5e-3)
    );
    assert_eq!(
        ReceiptValue::parse_fortran("'Dutch'"),
        ReceiptValue::Str("dutch".to_owned())
    );
    assert_eq!(
        ReceiptValue::parse_fortran(".TRUE."),
        ReceiptValue::Bool(true)
    );
    assert_eq!(ReceiptValue::parse_fortran("42"), ReceiptValue::Int(42));

    let exp_f = ReceiptValue::parse_fortran("20d0");
    assert!(exp_f.matches(&ReceiptValue::Float(20.0)));
    assert!(exp_f.matches(&ReceiptValue::Float(20.0 * (1.0 + 1.0e-13))));
    assert!(!exp_f.matches(&ReceiptValue::Float(20.0 * (1.0 + 1.0e-10))));
    assert!(exp_f.matches(&ReceiptValue::Int(20)));
    assert!(ReceiptValue::Str("dutch".to_owned())
        .matches(&ReceiptValue::Str("DUTCH".to_owned())));
    assert!(ReceiptValue::FloatSlice(vec![1.0, 2.0])
        .matches_prefix(&ReceiptValue::FloatSlice(vec![1.0, 2.0, 1.0])));
    assert!(!ReceiptValue::FloatSlice(vec![1.0, 2.0])
        .matches_prefix(&ReceiptValue::FloatSlice(vec![1.0, 0.0, 1.0])));
}

#[test]
fn receipts_all_six_domains_pass_when_taken_or_waiting() {
    let mut book = ReceiptBook::new(vec![
        Expectation {
            group: "controls",
            name: "hot_wind_scheme".to_owned(),
            value: ReceiptValue::Str("dutch".to_owned()),
            source: "inlist:10".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "do_element_diffusion".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:20".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "mixing_length_alpha".to_owned(),
            value: ReceiptValue::Float(1.8),
            source: "inlist:30".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "new_rotation_flag".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:40".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "op_split_burn_min_t".to_owned(),
            value: ReceiptValue::Float(1.0e8),
            source: "inlist:50".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "years_for_initial_dt".to_owned(),
            value: ReceiptValue::Float(1.0e-9),
            source: "inlist:60".to_owned(),
            waiting_on: None,
        },
    ]);
    book.take(
        "hot_wind_scheme",
        ReceiptValue::Str("dutch".to_owned()),
        "wind_mass_rate",
        "run.rs:3751",
    );
    book.take(
        "do_element_diffusion",
        ReceiptValue::Bool(true),
        "StarConfig::components",
        "recipe.rs:2266",
    );
    book.take(
        "mixing_length_alpha",
        ReceiptValue::Float(1.8),
        "StarConfig::components",
        "recipe.rs:2205",
    );
    book.wait(
        "new_rotation_flag",
        "Lnuc_div_L_zams_limit",
        "star_engine",
        "run.rs:3278",
    );
    book.take(
        "op_split_burn_min_t",
        ReceiptValue::Float(1.0e8),
        "StarConfig::components",
        "recipe.rs:2205",
    );
    book.take(
        "years_for_initial_dt",
        ReceiptValue::Float(1.0e-9),
        "initial_dt_for_mod",
        "star_run.rs:2129",
    );
    let us = book.verify_after_step1().expect("all 6 domains ok");
    assert!(us.is_some());
    // Idempotent: second call returns Ok(None).
    assert_eq!(book.verify_after_step1().expect("idempotent"), None);
}

#[test]
fn receipts_severity_live_dangerously_and_accept_finding() {
    let exp = vec![Expectation {
        group: "controls",
        name: "hot_wind_scheme".to_owned(),
        value: ReceiptValue::Str("dutch".to_owned()),
        source: "inlist1:60".to_owned(),
        waiting_on: None,
    }];

    // Default: Error stops the run.
    let rc_strict = ReceiptHandle::new(exp.clone());
    let errs = rc_strict
        .verify_after_step1()
        .expect_err("default is ERROR");
    assert_eq!(errs[0].severity, Severity::Error);
    assert_eq!(errs[0].finding_id, FINDING_NOT_TAKEN);

    // live_dangerously: downgrades bypassable Error -> WARNING in summary.
    let rc_live = ReceiptHandle::new(exp.clone());
    rc_live.set_live_dangerously(true);
    assert!(rc_live.verify_after_step1().expect("bypassed").is_some());
    let lines = rc_live.summary_lines().join("\n");
    assert!(lines.contains("WARNING [CFG_RECEIPT_NOT_TAKEN]"), "{lines}");
    assert!(lines.contains("live_dangerously"), "{lines}");

    // accept_finding: accepts only matching finding_id.
    let rc_acc = ReceiptHandle::new(exp);
    rc_acc.accept_finding(FINDING_NOT_TAKEN);
    assert!(rc_acc.verify_after_step1().expect("accepted id").is_some());
    let acc_lines = rc_acc.summary_lines().join("\n");
    assert!(acc_lines.contains("accepted finding_id"), "{acc_lines}");
}

#[test]
fn receipts_fault3_accrete_total_energy_override_stops_run() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::physics::EnergyForm;
    use spyres_next_star::rowmicro::RowMicro;
    use spyres_next_star::run::evolve;
    use spyres_next_star::wind_mesh::WindMassRule;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let make_cfg = |accrete_total: bool| {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.energy_form = EnergyForm::LocalWork;
        cfg.accrete_total_energy = accrete_total;
        cfg.row_micro = RowMicro::Fresh;
        cfg.remesh = false;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.eps_mdot_factor = 1.0;
        cfg.winds.mass_change = 1.0e-9;
        cfg.receipts = Some(ReceiptHandle::new(vec![Expectation {
            group: "controls",
            name: "energy_eqn_option".to_owned(),
            value: ReceiptValue::Str("eps_grav".to_owned()),
            source: "inlist:62".to_owned(),
            waiting_on: None,
        }]));
        cfg
    };
    let make_start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e6 * YEAR;
        s
    };

    // Fault: accrete_total_energy forced true silently swaps eps_grav -> dedt
    // inside accretion_form on step 1; the step-1 receipt must STOP the run.
    let err = format!(
        "{:?}",
        evolve::<Exact>(&make_cfg(true), make_start(), 0.0, 2, |_, _, _| {})
            .expect_err("forced accrete_total_energy override must stop run")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("energy_eqn_option"), "{err}");
    assert!(err.contains("eps_grav"), "{err}");
    assert!(err.contains("dedt"), "{err}");

    // Control: keeping eps_grav (accrete_total_energy = false) passes step 1.
    let out =
        evolve::<Exact>(&make_cfg(false), make_start(), 0.0, 1, |_, _, _| {})
            .expect("matching eps_grav step-1 receipt must pass");
    assert_eq!(out.steps.len(), 1);
    assert!(!out.steps[0].form_overridden);
}

#[test]
fn receipts_fault3_late_step_accretion_override_stops_on_onset_step() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::hooks::{
        Declaration, FinishView, StarHooks, StepEdit,
    };
    use spyres_next_star::physics::EnergyForm;
    use spyres_next_star::rowmicro::RowMicro;
    use spyres_next_star::run::evolve_hooked;
    use spyres_next_star::wind_mesh::WindMassRule;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    static DECL: Declaration = Declaration {
        extras_sha256: "test",
        controls: &[],
        not_written: &[],
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
    };
    struct TurnOnAccretion {
        on_after: u64,
        done: u64,
    }
    impl StarHooks for TurnOnAccretion {
        fn declaration(&self) -> &Declaration {
            &DECL
        }
        fn edit_step(
            &mut self,
            _view: &FinishView<'_>,
        ) -> Result<StepEdit, String> {
            self.done += 1;
            let mut e = StepEdit::default();
            if self.done == self.on_after {
                e.mass_change_msun_yr = Some(1.0e-9);
            }
            Ok(e)
        }
    }

    let rc = ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "energy_eqn_option".to_owned(),
        value: ReceiptValue::Str("eps_grav".to_owned()),
        source: "inlist:62".to_owned(),
        waiting_on: None,
    }]);
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::LocalWork;
    cfg.accrete_total_energy = true;
    cfg.external_mass_change = true;
    cfg.row_micro = RowMicro::Fresh;
    cfg.remesh = false;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.eps_mdot_factor = 1.0;
    cfg.receipts = Some(rc.clone());

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e6 * YEAR;
    let m0 = start.model_number;
    let mut hooks = TurnOnAccretion {
        on_after: 2,
        done: 0,
    };

    let err = format!(
        "{:?}",
        evolve_hooked::<Exact>(
            &cfg,
            start,
            0.0,
            5,
            |_, _, _| {},
            Some(&mut hooks),
        )
        .expect_err("late-step accretion override must stop on onset step")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("energy_eqn_option"), "{err}");
    assert!(err.contains("eps_grav"), "{err}");
    assert!(err.contains("dedt"), "{err}");
    assert!(
        err.contains(&format!("model {}", m0 + 3)),
        "expected onset model {}: {err}",
        m0 + 3
    );
    assert!(err.contains("physics.rs"), "{err}");
    assert!(
        rc.energy_checks() >= 3,
        "expected >= 3 per-step checks, got {}",
        rc.energy_checks()
    );
}

#[test]
fn receipts_per_step_energy_check_cost_is_well_below_point_one_percent() {
    use std::time::Instant;

    let rc = ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "energy_eqn_option".to_owned(),
        value: ReceiptValue::Str("eps_grav".to_owned()),
        source: "inlist:62".to_owned(),
        waiting_on: None,
    }]);
    // Prime once so the loop measures the lock-free fast path.
    rc.verify_step_energy_form(
        "eps_grav",
        1,
        "bench",
        "crates/spyres-next-star/tests/receipts_proofs.rs",
    )
    .expect("prime");
    let iters = 100_000_u64;
    let t0 = Instant::now();
    for m in 2..=iters + 1 {
        rc.verify_step_energy_form(
            "eps_grav",
            m,
            "bench",
            "crates/spyres-next-star/tests/receipts_proofs.rs",
        )
        .expect("fast path");
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    let mean_ns = elapsed_ns / (iters as f64);
    println!("step_energy_check_ns={mean_ns:.2}");
    assert_eq!(rc.energy_checks(), iters + 1);
    assert!(
        mean_ns < 500.0,
        "expected fast-path mean < 500 ns, got {mean_ns:.2} ns"
    );
}

#[test]
fn receipts_class_a_op_split_waits_cool_and_takes_hot() {
    use std::sync::Arc;

    use spyres_next_net::provider::CompiledNetwork;
    use spyres_next_net::split_burn::{NeuLoss, SplitBurnControls};
    use spyres_next_num::{CostCounters, Exact, MathPolicy};
    use spyres_next_star::opsplit::{OpSplit, OpSplitSettings};
    use spyres_next_star::receipts::Claim;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let min_t = 3.0e8_f64;
    let net =
        Arc::new(CompiledNetwork::from_name("basic.net").expect("basic.net"));
    let settings = OpSplitSettings {
        min_t,
        burn: SplitBurnControls {
            eps: 1.0e-5,
            odescal: 1.0e-5,
            max_steps: 250,
        },
        neu: NeuLoss::Integrated {
            norm_fraction: None,
        },
        mesa_fallback: true,
    };
    let expectations = vec![
        Expectation {
            group: "controls",
            name: "op_split_burn".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:12".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "op_split_burn_min_t".to_owned(),
            value: ReceiptValue::Float(min_t),
            source: "inlist:13".to_owned(),
            waiting_on: None,
        },
    ];

    let rc = ReceiptHandle::new(expectations);
    let op = OpSplit::new(settings, &net).with_receipts(Some(rc.clone()));
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut cool = zams_model::<Exact>(&toy).expect("toy model").state;
    let max_cool_t = Exact::ln(2.0e8);
    for lt in &mut cool.ln_t {
        if *lt > max_cool_t {
            *lt = max_cool_t;
        }
    }
    let mut work = CostCounters::default();
    op.burn(&mut cool, 1.0, &mut work).expect("cool burn");
    assert!(matches!(
        rc.claim("op_split_burn"),
        Some(Claim::Taken {
            value: ReceiptValue::Bool(true),
            ..
        })
    ));
    assert!(matches!(
        rc.claim("op_split_burn_min_t"),
        Some(Claim::Waiting { .. })
    ));
    assert!(rc
        .verify_after_step1()
        .expect("cool Waiting op_split_burn_min_t must pass")
        .is_some());

    // Subsequent hot step upgrades Waiting -> Taken with exact min_t.
    let mut hot = cool;
    let nz = hot.n_zones();
    hot.ln_t[nz - 1] = Exact::ln(3.5e8);
    op.burn(&mut hot, 1.0e-3, &mut work).expect("hot burn");
    assert!(matches!(
        rc.claim("op_split_burn_min_t"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - min_t).abs() == 0.0
    ));
}

#[test]
fn receipts_class_b_relax_forks_book_and_standalone_wind_records() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::physics::EnergyForm;
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::relax::relax;
    use spyres_next_star::relax_ops::RelaxNumSteps;
    use spyres_next_star::run::{evolve, wind_mass_rate};
    use spyres_next_star::species::Species;
    use spyres_next_star::winds::WindScheme;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let expectations = vec![
        Expectation {
            group: "controls",
            name: "energy_eqn_option".to_owned(),
            value: ReceiptValue::Str("dedt".to_owned()),
            source: "inlist:20".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "hot_wind_scheme".to_owned(),
            value: ReceiptValue::Str("dutch".to_owned()),
            source: "inlist:21".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "dutch_scaling_factor".to_owned(),
            value: ReceiptValue::Float(0.8),
            source: "inlist:22".to_owned(),
            waiting_on: None,
        },
    ];
    let rc = ReceiptHandle::new(expectations.clone());
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.winds.hot_wind_scheme = WindScheme::Dutch;
    cfg.winds.dutch_scaling_factor = 0.8;
    cfg.receipts = Some(rc.clone());

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e3 * YEAR;

    let mut op = RelaxNumSteps {
        n: 1,
        max_dt: 1.0e3 * YEAR,
    };
    let (relaxed, after_cfg) =
        relax::<Exact>(&cfg, start.clone(), &mut op).expect("relax ok");
    assert!(!rc.is_checked(), "relax must not finalize parent book");
    assert_eq!(rc.override_count(), 0, "relax must not pollute parent book");
    assert!(rc.claim("energy_eqn_option").is_none());
    assert!(rc.claim("hot_wind_scheme").is_none());

    evolve::<Exact>(&after_cfg, relaxed.final_state, 0.0, 1, |_, _, _| {})
        .expect("evolution step 1 passes");
    assert!(rc.is_checked());
    assert_eq!(rc.override_count(), 0);
    assert!(matches!(
        rc.claim("energy_eqn_option"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "dedt"
    ));
    assert!(matches!(
        rc.claim("hot_wind_scheme"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "dutch"
    ));
    assert!(matches!(
        rc.claim("dutch_scaling_factor"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 0.8).abs() < 1.0e-15
    ));

    // Standalone wind_mass_rate call (as PointMassDriver does for the donor)
    // records wind receipts directly.
    let rc_wind = ReceiptHandle::new(vec![
        expectations[1].clone(),
        expectations[2].clone(),
    ]);
    let mut cfg_wind = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_wind.winds.hot_wind_scheme = WindScheme::Dutch;
    cfg_wind.winds.dutch_scaling_factor = 0.8;
    cfg_wind.receipts = Some(rc_wind.clone());
    let sp = Species::of_net_name("basic.net").expect("basic.net species");
    let _ = wind_mass_rate(&cfg_wind, &start, &sp).expect("wind_mass_rate");
    assert!(rc_wind
        .verify_after_step1()
        .expect("standalone wind receipt passes")
        .is_some());
    assert!(matches!(
        rc_wind.claim("hot_wind_scheme"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "dutch"
    ));
    assert!(matches!(
        rc_wind.claim("dutch_scaling_factor"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 0.8).abs() < 1.0e-15
    ));
}

#[test]
fn receipts_class_c_mass_change_and_years_for_initial_dt_before_post_dt() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::init_mod::{
        apply_start_overrides_with_receipts, LoadedModel, ModHeader,
        StartOverrides,
    };
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::relax::relax;
    use spyres_next_star::relax_ops::RelaxNumSteps;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let rc = ReceiptHandle::new(vec![
        Expectation {
            group: "controls",
            name: "mass_change".to_owned(),
            value: ReceiptValue::Float(1.0e-9),
            source: "inlist:30".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "years_for_initial_dt".to_owned(),
            value: ReceiptValue::Float(1.0e3),
            source: "inlist:31".to_owned(),
            waiting_on: None,
        },
    ]);
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut loaded = LoadedModel {
        state: zams_model::<Exact>(&toy).expect("toy model").state,
        header: ModHeader::default(),
        has_mlt_vc: false,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: None,
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    };
    let ov = StartOverrides {
        set_initial_dt_yr: Some(1.0e3),
        ..StartOverrides::default()
    };
    apply_start_overrides_with_receipts(&mut loaded, &ov, Some(&rc));

    // Simulate relax_mass::post_dt scaling state.dt down by 0.1 before evolve.
    loaded.state.dt = 1.0e2 * YEAR;

    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.winds.mass_change = 1.0e-9;
    cfg.receipts = Some(rc.clone());

    let mut op = RelaxNumSteps {
        n: 1,
        max_dt: 1.0e2 * YEAR,
    };
    let (relaxed, after_cfg) =
        relax::<Exact>(&cfg, loaded.state, &mut op).expect("relax ok");
    assert!(!rc.is_checked());
    assert_eq!(rc.override_count(), 0);
    assert!(rc.claim("mass_change").is_none());
    assert!(matches!(
        rc.claim("years_for_initial_dt"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 1.0e3).abs() == 0.0
    ));

    evolve::<Exact>(&after_cfg, relaxed.final_state, 0.0, 1, |_, _, _| {})
        .expect("evolution step 1 passes");
    assert!(rc.is_checked());
    assert!(matches!(
        rc.claim("mass_change"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 1.0e-9).abs() == 0.0
    ));
    assert!(matches!(
        rc.claim("years_for_initial_dt"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 1.0e3).abs() == 0.0
    ));
}

#[test]
fn receipts_class_d_relax_overrides_tdc_to_cox_while_evolution_keeps_tdc() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::mlt::MltOption;
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::relax::relax;
    use spyres_next_star::relax_ops::RelaxNumSteps;
    use spyres_next_star::run::evolve;
    use spyres_next_star::tdc::TdcControls;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let rc = ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "mlt_option".to_owned(),
        value: ReceiptValue::Str("tdc".to_owned()),
        source: "inlist:40".to_owned(),
        waiting_on: None,
    }]);
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha));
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
    assert!(relaxed
        .swapped
        .iter()
        .any(|s| s.contains("MLT_option TDC -> Cox")));
    assert!(!rc.is_checked());
    assert_eq!(rc.override_count(), 0);
    assert!(matches!(after_cfg.conv.option, MltOption::Tdc(_)));

    evolve::<Exact>(&after_cfg, relaxed.final_state, 0.0, 1, |_, _, _| {})
        .expect("evolution step 1 keeps TDC and passes");
    assert!(rc.is_checked());
    assert_eq!(rc.override_count(), 0);
    assert!(matches!(
        rc.claim("mlt_option"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "tdc"
    ));
}

#[test]
fn receipts_negative_truly_dropped_settings_still_stop_run() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::mlt::MltOption;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e3 * YEAR;
        s
    };

    // 1. Expected op_split_burn_min_t dropped with op_split = None.
    let mut cfg_split = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_split.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "op_split_burn_min_t".to_owned(),
        value: ReceiptValue::Float(3.0e8),
        source: "inlist:50".to_owned(),
        waiting_on: None,
    }]));
    let err_split = format!(
        "{:?}",
        evolve::<Exact>(&cfg_split, start(), 0.0, 1, |_, _, _| {})
            .expect_err("dropped op_split_burn_min_t must stop run")
    );
    assert!(err_split.contains(FINDING_NOT_TAKEN), "{err_split}");
    assert!(err_split.contains("op_split_burn_min_t"), "{err_split}");

    // 2. Expected mlt_option='tdc' forced to Cox without override.
    let mut cfg_mlt = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_mlt.conv.option = MltOption::Cox;
    cfg_mlt.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "mlt_option".to_owned(),
        value: ReceiptValue::Str("tdc".to_owned()),
        source: "inlist:51".to_owned(),
        waiting_on: None,
    }]));
    let err_mlt = format!(
        "{:?}",
        evolve::<Exact>(&cfg_mlt, start(), 0.0, 1, |_, _, _| {})
            .expect_err("unrecorded tdc -> cox must stop run")
    );
    assert!(err_mlt.contains(FINDING_MISMATCH), "{err_mlt}");
    assert!(err_mlt.contains("mlt_option"), "{err_mlt}");

    // 3. Expected mass_change=1e-9 with winds.mass_change=0.0.
    let mut cfg_mc = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_mc.winds.mass_change = 0.0;
    cfg_mc.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "mass_change".to_owned(),
        value: ReceiptValue::Float(1.0e-9),
        source: "inlist:52".to_owned(),
        waiting_on: None,
    }]));
    let err_mc = format!(
        "{:?}",
        evolve::<Exact>(&cfg_mc, start(), 0.0, 1, |_, _, _| {})
            .expect_err("dropped mass_change must stop run")
    );
    // The wind step records the rate it used, zero included, so a dropped
    // rate is reported as a wrong value.
    assert!(err_mc.contains(FINDING_MISMATCH), "{err_mc}");
    assert!(err_mc.contains("mass_change"), "{err_mc}");
}

#[test]
fn receipts_batch2_core_choice_settings_taken_waiting_and_negative_drop() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::mlt::{
        Criterion, LedouxMlt, Semiconvection, ThermohalineOption,
    };
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::recipe::{EosComponents, SkyeSolidMixingRule};
    use spyres_next_star::run::evolve;
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e3 * YEAR;
        s
    };

    // Active run covering net_and_extend, other_option_scheme, atm (T_tau),
    // and eos choice receipts together.
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.criterion = Criterion::Ledoux(LedouxMlt {
        alpha_semiconvection: 0.1,
        semiconvection: Semiconvection::Langer85,
        thermohaline_coeff: 2.0,
        thermohaline: ThermohalineOption::Kippenhahn,
        remove_small_d_limit: 1e-6,
    });
    cfg.surface = Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        opacity: TTauOpacity::Fixed,
        tau_base: TTauRelation::Eddington.tau_base(),
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    });
    cfg.eos_components = EosComponents {
        skye: true,
        free_eos: true,
        opal_scvh: true,
    };
    cfg.skye_solid_mixing_rule = SkyeSolidMixingRule::Pc;

    let rc = ReceiptHandle::new(vec![
        Expectation {
            group: "star_job",
            name: "change_initial_net".to_owned(),
            value: ReceiptValue::Present,
            source: "inlist:10".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "semiconvection_option".to_owned(),
            value: ReceiptValue::Str("Langer_85".to_owned()),
            source: "inlist:20".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "thermohaline_option".to_owned(),
            value: ReceiptValue::Str("Kippenhahn".to_owned()),
            source: "inlist:21".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "phase_separation_option".to_owned(),
            value: ReceiptValue::Str("CO".to_owned()),
            source: "inlist:22".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_option".to_owned(),
            value: ReceiptValue::Str("T_tau".to_owned()),
            source: "inlist:30".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_t_tau_relation".to_owned(),
            value: ReceiptValue::Str("Eddington".to_owned()),
            source: "inlist:31".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_t_tau_opacity".to_owned(),
            value: ReceiptValue::Str("fixed".to_owned()),
            source: "inlist:32".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_table".to_owned(),
            value: ReceiptValue::Str("photosphere".to_owned()),
            source: "inlist:33".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "atm_off_table_option".to_owned(),
            value: ReceiptValue::Str("T_tau".to_owned()),
            source: "inlist:34".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "use_freeeos".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:40".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "use_skye".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:41".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "use_pc".to_owned(),
            value: ReceiptValue::Bool(false),
            source: "inlist:42".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "use_opal_scvh".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:43".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "skye_solid_mixing_rule".to_owned(),
            value: ReceiptValue::Str("PC".to_owned()),
            source: "inlist:44".to_owned(),
            waiting_on: None,
        },
    ]);
    cfg.receipts = Some(rc.clone());

    evolve::<Exact>(&cfg, start(), 0.0, 1, |_, _, _| {})
        .expect("all 14 batch-2 receipts must pass");
    assert!(rc.is_checked());
    // Active entries are Taken; inactive entries wait honestly.
    assert!(matches!(
        rc.claim("atm_option"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "t_tau"
    ));
    assert!(matches!(rc.claim("atm_table"), Some(Claim::Waiting { .. })));
    assert!(matches!(
        rc.claim("atm_off_table_option"),
        Some(Claim::Waiting { .. })
    ));
    assert!(matches!(
        rc.claim("phase_separation_option"),
        Some(Claim::Waiting { .. })
    ));
    assert!(matches!(
        rc.claim("semiconvection_option"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "langer_85"
    ));
    assert!(matches!(
        rc.claim("skye_solid_mixing_rule"),
        Some(Claim::Taken {
            value: ReceiptValue::Str(ref s),
            ..
        }) if s == "pc"
    ));

    // Negative drop 1: atm_option dropped from 'T_tau' to default Surface::Grey.
    let mut cfg_atm_drop = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_atm_drop.surface = Surface::Grey;
    cfg_atm_drop.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "atm_option".to_owned(),
        value: ReceiptValue::Str("T_tau".to_owned()),
        source: "inlist:30".to_owned(),
        waiting_on: None,
    }]));
    let err_atm = format!(
        "{:?}",
        evolve::<Exact>(&cfg_atm_drop, start(), 0.0, 1, |_, _, _| {})
            .expect_err("dropped atm_option must stop run")
    );
    assert!(err_atm.contains(FINDING_MISMATCH), "{err_atm}");
    assert!(err_atm.contains("atm_option"), "{err_atm}");

    // Negative drop 2: eos:use_skye dropped from false to default true.
    let mut cfg_skye_drop = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_skye_drop.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "eos",
        name: "use_skye".to_owned(),
        value: ReceiptValue::Bool(false),
        source: "inlist:41".to_owned(),
        waiting_on: None,
    }]));
    let err_skye = format!(
        "{:?}",
        evolve::<Exact>(&cfg_skye_drop, start(), 0.0, 1, |_, _, _| {})
            .expect_err("dropped eos:use_skye must stop run")
    );
    assert!(err_skye.contains(FINDING_MISMATCH), "{err_skye}");
    assert!(err_skye.contains("use_skye"), "{err_skye}");

    // Negative drop 3: semiconvection_option dropped to default GradTIsGradr.
    let mut cfg_sc_drop = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_sc_drop.conv.criterion = Criterion::Ledoux(LedouxMlt {
        alpha_semiconvection: 0.1,
        semiconvection: Semiconvection::GradTIsGradr,
        thermohaline_coeff: 0.0,
        thermohaline: ThermohalineOption::Kippenhahn,
        remove_small_d_limit: 1e-6,
    });
    cfg_sc_drop.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "semiconvection_option".to_owned(),
        value: ReceiptValue::Str("Langer_85".to_owned()),
        source: "inlist:20".to_owned(),
        waiting_on: None,
    }]));
    let err_sc = format!(
        "{:?}",
        evolve::<Exact>(&cfg_sc_drop, start(), 0.0, 1, |_, _, _| {})
            .expect_err("dropped semiconvection_option must stop run")
    );
    assert!(err_sc.contains(FINDING_MISMATCH), "{err_sc}");
    assert!(err_sc.contains("semiconvection_option"), "{err_sc}");
}

#[test]
fn receipts_batch3_kap_flags_tau_z_and_negative_mismatch() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::glitches::MinDMix;
    use spyres_next_star::init_mod::{
        apply_start_overrides_with_receipts, LoadedModel, ModHeader,
        StartOverrides,
    };
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::run::evolve;
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e3 * YEAR;

    let exps = vec![
        Expectation {
            group: "kap",
            name: "kap_file_prefix".to_owned(),
            value: ReceiptValue::Str("gs98".to_owned()),
            source: "inlist:10".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "kap",
            name: "kap_lowt_prefix".to_owned(),
            value: ReceiptValue::Str("lowt_fa05_gs98".to_owned()),
            source: "inlist:11".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "kap",
            name: "kap_co_prefix".to_owned(),
            value: ReceiptValue::Str("gs98_co".to_owned()),
            source: "inlist:12".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "kap",
            name: "use_type2_opacities".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:13".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "kap",
            name: "use_zbase_for_type1".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:14".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "controls",
            name: "set_min_d_mix".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:15".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_tau_factor".to_owned(),
            value: ReceiptValue::Present,
            source: "inlist:16".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_to_this_tau_factor".to_owned(),
            value: ReceiptValue::Float(1.5),
            source: "inlist:17".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "change_v_flag".to_owned(),
            value: ReceiptValue::Present,
            source: "inlist:18".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "new_v_flag".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:19".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "change_initial_z".to_owned(),
            value: ReceiptValue::Present,
            source: "inlist:20".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "new_z".to_owned(),
            value: ReceiptValue::Float(0.014),
            source: "inlist:21".to_owned(),
            waiting_on: None,
        },
    ];
    let rc = ReceiptHandle::new(exps);
    let mut loaded = LoadedModel {
        state: start.clone(),
        header: ModHeader {
            initial_z: 0.014,
            ..ModHeader::default()
        },
        has_mlt_vc: false,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: None,
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    };
    let ov = StartOverrides {
        new_z: Some(0.014),
        ..StartOverrides::default()
    };
    apply_start_overrides_with_receipts(&mut loaded, &ov, Some(&rc));

    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.min_d_mix = Some(MinDMix::default());
    cfg.v_flag = Some(true);
    cfg.surface = Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        opacity: TTauOpacity::Fixed,
        tau_base: 2.0 / 3.0,
        pextra_factor: 1.0,
        tau_factor: 1.5,
        surface_no_mixing: false,
    });
    cfg.receipts = Some(rc.clone());
    evolve::<Exact>(&cfg, loaded.state, 0.0, 1, |_, _, _| {})
        .expect("batch3 receipts all match");
    for k in [
        "kap_file_prefix",
        "kap_lowt_prefix",
        "kap_co_prefix",
        "use_type2_opacities",
        "use_zbase_for_type1",
        "set_min_d_mix",
        "set_tau_factor",
        "set_to_this_tau_factor",
        "change_v_flag",
        "new_v_flag",
        "change_initial_z",
        "new_z",
    ] {
        assert!(
            matches!(rc.claim(k), Some(Claim::Taken { .. })),
            "expected {k} Taken, got {:?}",
            rc.claim(k)
        );
    }

    // Negative change test: wrong kap_file_prefix stops with CFG_RECEIPT_MISMATCH.
    let mut bad_cfg = StarConfig::new("basic.net", 0.02, 1.89);
    bad_cfg.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "kap",
        name: "kap_file_prefix".to_owned(),
        value: ReceiptValue::Str("a09".to_owned()),
        source: "inlist:99".to_owned(),
        waiting_on: None,
    }]));
    let err = format!(
        "{:?}",
        evolve::<Exact>(&bad_cfg, start, 0.0, 1, |_, _, _| {})
            .expect_err("wrong kap_file_prefix must stop with mismatch")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("kap_file_prefix"), "{err}");
}

/// The pre-main-sequence relax sets its own surface (`init.f90:1126-1135`),
/// records that as an override and hands the handle to relaxes that fork it
/// again: the override must survive every fork, and must not reach the
/// parent or excuse a setting that has none.
#[test]
fn receipts_fork_of_a_fork_keeps_overrides_and_still_stops_on_others() {
    let at = "crates/spyres-next-star/src/prems_relax.rs";
    let text = |s: &str| ReceiptValue::Str(s.to_owned());
    let expect = |name: &str, value: &str| Expectation {
        group: "controls",
        name: name.to_owned(),
        value: text(value),
        source: "inlist:1".to_owned(),
        waiting_on: None,
    };
    let parent = ReceiptHandle::new(vec![
        expect("atm_option", "table"),
        expect("atm_t_tau_opacity", "iterated"),
    ]);
    let pre_ms = parent.fork_for_relax();
    pre_ms.record_override(
        "atm_option",
        text("table"),
        text("T_tau"),
        "init.f90:1126-1135",
        at,
    );
    let relax = pre_ms.fork_for_relax().fork_for_relax();
    relax.take("atm_option", text("T_tau"), "components", at);
    relax.take("atm_t_tau_opacity", text("fixed"), "components", at);
    let errs = relax
        .verify_after_step1()
        .expect_err("a change without an override must stop the run");
    assert_eq!(errs.len(), 1, "{}", format_violations(&errs));
    assert_eq!(errs[0].name, "atm_t_tau_opacity");

    pre_ms.record_override(
        "atm_t_tau_opacity",
        text("iterated"),
        text("fixed"),
        "init.f90:1126-1135",
        at,
    );
    let relax = pre_ms.fork_for_relax().fork_for_relax();
    relax.take("atm_option", text("T_tau"), "components", at);
    relax.take("atm_t_tau_opacity", text("fixed"), "components", at);
    assert!(relax
        .verify_after_step1()
        .expect("both changes are recorded")
        .is_some());
    assert_eq!(parent.override_count(), 0, "the parent book is untouched");
}

#[test]
fn receipts_batch4_relax_rotation_center_and_negative_mismatch() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::init_mod::{
        apply_start_overrides_with_receipts, LoadedModel, ModHeader,
        StartOverrides,
    };
    use spyres_next_star::irradiation::Irradiation;
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::relax_core::RelaxCore;
    use spyres_next_star::relax_omega::{OmegaTarget, RelaxUniformOmega};
    use spyres_next_star::relax_surface::{RelaxIrradiation, RelaxTauFactor};
    use spyres_next_star::rotation::RotationControls;
    use spyres_next_star::rotation_run::{RotationRun, UniformOmega};
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut state = zams_model::<Exact>(&toy).expect("toy model").state;
    state.dt = 1.0e3 * YEAR;

    let rc = ReceiptHandle::new(vec![
        Expectation {
            group: "star_job",
            name: "relax_core".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:10".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "new_core_mass".to_owned(),
            value: ReceiptValue::Float(0.2),
            source: "inlist:11".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_core_years_for_dt".to_owned(),
            value: ReceiptValue::Float(1.0),
            source: "inlist:12".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_initial_tau_factor".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:13".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_to_this_tau_factor".to_owned(),
            value: ReceiptValue::Float(10.0),
            source: "inlist:14".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_initial_irradiation".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:15".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_irradiation_min_steps".to_owned(),
            value: ReceiptValue::Int(20),
            source: "inlist:16".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_irradiation_max_yrs_dt".to_owned(),
            value: ReceiptValue::Float(1.0),
            source: "inlist:17".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_to_this_irrad_flux".to_owned(),
            value: ReceiptValue::Float(1.0e8),
            source: "inlist:18".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_initial_surface_rotation_v".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:19".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "new_surface_rotation_v".to_owned(),
            value: ReceiptValue::Float(50.0),
            source: "inlist:20".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "relax_omega_max_yrs_dt".to_owned(),
            value: ReceiptValue::Float(1.0e4),
            source: "inlist:21".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "remove_initial_center_by_temperature".to_owned(),
            value: ReceiptValue::Float(2.0e6),
            source: "inlist:22".to_owned(),
            waiting_on: None,
        },
    ]);

    RelaxCore {
        new_core_mass: 0.2,
        dlg_core_mass_per_step: 1.0e-3,
        relax_core_years_for_dt: 1.0,
        core_avg_rho: 10.0,
        core_avg_eps: 1.0e-6,
        rho_from_volume: true,
    }
    .record_receipts(&rc);
    RelaxTauFactor::new(1.0, 10.0, 0.1)
        .expect("tau relax")
        .record_receipts(&rc);
    RelaxIrradiation::new(
        Irradiation::default(),
        Irradiation {
            flux: 1.0e8,
            column_depth: 100.0,
        },
        20,
        1.0,
    )
    .expect("irrad relax")
    .record_receipts(&rc);
    RelaxUniformOmega::new(OmegaTarget::Omega(1.0e-5), 50, 1.0e4)
        .record_receipts(&rc);
    let rot_run = RotationRun {
        start: Some(UniformOmega::SurfaceV(50.0)),
        ..RotationRun::default()
    };
    rot_run
        .start_rotation_with_receipts(
            &mut state,
            &RotationControls::default(),
            Some(&rc),
        )
        .expect("rotation start");
    let mut loaded = LoadedModel {
        header: ModHeader::default(),
        state,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: None,
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
        has_mlt_vc: false,
    };
    let ov = StartOverrides {
        remove_initial_center_by_temperature: Some(2.0e6),
        ..StartOverrides::default()
    };
    apply_start_overrides_with_receipts(&mut loaded, &ov, Some(&rc));

    rc.verify_after_step1().expect("all batch4 claims match");
    assert!(matches!(
        rc.claim("new_core_mass"),
        Some(Claim::Taken {
            value: ReceiptValue::Float(v),
            ..
        }) if (v - 0.2).abs() == 0.0
    ));

    // Negative check: wrong new_core_mass triggers CFG_RECEIPT_MISMATCH.
    let bad = ReceiptHandle::new(vec![Expectation {
        group: "star_job",
        name: "new_core_mass".to_owned(),
        value: ReceiptValue::Float(0.5),
        source: "inlist:11".to_owned(),
        waiting_on: None,
    }]);
    RelaxCore {
        new_core_mass: 0.2,
        dlg_core_mass_per_step: 1.0e-3,
        relax_core_years_for_dt: 1.0,
        core_avg_rho: 10.0,
        core_avg_eps: 1.0e-6,
        rho_from_volume: true,
    }
    .record_receipts(&bad);
    let err = format!(
        "{:?}",
        bad.verify_after_step1()
            .expect_err("wrong new_core_mass must mismatch")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("new_core_mass"), "{err}");
}

#[test]
fn receipts_batch5_mismatch_is_caught() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e6 * YEAR;
        s
    };

    // Expected do_starspots=.true. with StarConfig::do_starspots=false.
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.do_starspots = false;
    cfg.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "do_starspots".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist:70".to_owned(),
        waiting_on: None,
    }]));
    let err = format!(
        "{:?}",
        evolve::<Exact>(&cfg, start(), 0.0, 1, |_, _, _| {})
            .expect_err("mismatched do_starspots must stop run")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("do_starspots"), "{err}");

    // Expected use_simple_es_for_kap=.true. with StarConfig::simple_es_kap=false.
    let mut cfg_es = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_es.simple_es_kap = false;
    cfg_es.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "use_simple_es_for_kap".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist:71".to_owned(),
        waiting_on: None,
    }]));
    let err_es = format!(
        "{:?}",
        evolve::<Exact>(&cfg_es, start(), 0.0, 1, |_, _, _| {})
            .expect_err("mismatched use_simple_es_for_kap must stop run")
    );
    assert!(err_es.contains(FINDING_MISMATCH), "{err_es}");
    assert!(err_es.contains("use_simple_es_for_kap"), "{err_es}");
}

#[test]
fn receipts_batch6_mismatch_is_caught() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e6 * YEAR;
        s
    };

    // Expected use_other_alpha_mlt=.true. with no hook supplied.
    let mut cfg_alpha = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_alpha.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "use_other_alpha_mlt".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist:80".to_owned(),
        waiting_on: None,
    }]));
    let err_alpha = format!(
        "{:?}",
        evolve::<Exact>(&cfg_alpha, start(), 0.0, 1, |_, _, _| {})
            .expect_err("mismatched use_other_alpha_mlt must stop run")
    );
    assert!(err_alpha.contains(FINDING_MISMATCH), "{err_alpha}");
    assert!(err_alpha.contains("use_other_alpha_mlt"), "{err_alpha}");

    // Expected stop_near_zams=.true. when stop is absent from StarConfig::stops.
    let mut cfg_zams = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_zams.receipts = Some(ReceiptHandle::new(vec![Expectation {
        group: "controls",
        name: "stop_near_zams".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist:81".to_owned(),
        waiting_on: None,
    }]));
    let err_zams = format!(
        "{:?}",
        evolve::<Exact>(&cfg_zams, start(), 0.0, 1, |_, _, _| {})
            .expect_err("mismatched stop_near_zams must stop run")
    );
    assert!(err_zams.contains(FINDING_MISMATCH), "{err_zams}");
    assert!(err_zams.contains("stop_near_zams"), "{err_zams}");
}

#[test]
fn receipts_batch7_overrides_3a_and_negative_mismatch() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::init_mod::{
        apply_start_overrides_with_receipts, LoadedModel, ModHeader,
        StartOverrides, UniformCompOverride,
    };
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::species::StarNetwork;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut state = zams_model::<Exact>(&toy).expect("toy model").state;
    state.dt = 1.0e3 * YEAR;

    let rc = ReceiptHandle::new(vec![
        Expectation {
            group: "star_job",
            name: "set_initial_age".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:1".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_initial_model_number".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:2".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_initial_cumulative_energy_error".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:3".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_initial_dt".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:4".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "set_uniform_initial_composition".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:5".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "use_3a_fl87".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:6".to_owned(),
            waiting_on: None,
        },
    ]);
    let mut loaded = LoadedModel {
        header: ModHeader::default(),
        state,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: None,
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
        has_mlt_vc: false,
    };
    let ov = StartOverrides {
        set_initial_age_yr: Some(1.0),
        set_initial_model_number: Some(0),
        set_initial_cumulative_energy_error: Some(0.0),
        set_initial_dt_yr: Some(1.0e-4),
        uniform_comp: Some(UniformCompOverride {
            h1: 0.7,
            h2: 0.0,
            he3: 0.0,
            he4: 0.28,
            initial_zfracs: 3,
            dump_missing_metals_into_heaviest: true,
        }),
        ..StartOverrides::default()
    };
    apply_start_overrides_with_receipts(&mut loaded, &ov, Some(&rc));

    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.use_3a_fl87 = true;
    cfg.receipts = Some(rc.clone());
    let _ = StarNetwork::for_config(&cfg).expect("basic.net");

    rc.verify_after_step1().expect("batch7 claims match");
    assert!(matches!(
        rc.claim("use_3a_fl87"),
        Some(Claim::Taken {
            value: ReceiptValue::Bool(true),
            ..
        })
    ));

    // Negative check: wrong use_3a_fl87 triggers CFG_RECEIPT_MISMATCH.
    let bad = ReceiptHandle::new(vec![Expectation {
        group: "star_job",
        name: "use_3a_fl87".to_owned(),
        value: ReceiptValue::Bool(true),
        source: "inlist:6".to_owned(),
        waiting_on: None,
    }]);
    let mut cfg_bad = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_bad.use_3a_fl87 = false;
    cfg_bad.receipts = Some(bad.clone());
    let _ = StarNetwork::for_config(&cfg_bad).expect("basic.net");
    let err = format!(
        "{:?}",
        bad.verify_after_step1()
            .expect_err("use_3a_fl87 mismatch must stop run")
    );
    assert!(err.contains(FINDING_MISMATCH), "{err}");
    assert!(err.contains("use_3a_fl87"), "{err}");
}

#[test]
fn receipts_batch8_choices_and_negative_mismatch() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::init_mod::{
        apply_start_overrides_with_receipts, LoadedModel, ModHeader,
        StartOverrides,
    };
    use spyres_next_star::receipts::Claim;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e3 * YEAR;

    let exps = vec![
        Expectation {
            group: "controls",
            name: "mlt_make_surface_no_mixing".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:10".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "eos",
            name: "use_simple_skye_blends".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:11".to_owned(),
            waiting_on: None,
        },
        Expectation {
            group: "star_job",
            name: "remove_center_set_zero_v_center".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:12".to_owned(),
            waiting_on: None,
        },
    ];
    let rc = ReceiptHandle::new(exps);

    let mut loaded = LoadedModel {
        state: start.clone(),
        header: ModHeader::default(),
        dt_next: None,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        has_mlt_vc: false,
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    };
    let ov = StartOverrides {
        remove_initial_center_by_temperature: Some(1.0e7),
        remove_center_set_zero_v_center: Some(true),
        ..StartOverrides::default()
    };
    apply_start_overrides_with_receipts(&mut loaded, &ov, Some(&rc));

    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.surface_no_mixing = true;
    cfg.eos_blends.use_simple_skye_blends = Some(true);
    cfg.receipts = Some(rc.clone());
    evolve::<Exact>(&cfg, start.clone(), 0.0, 1, |_, _, _| {})
        .expect("batch8 active choices must satisfy receipts");
    for name in [
        "mlt_make_surface_no_mixing",
        "use_simple_skye_blends",
        "remove_center_set_zero_v_center",
    ] {
        assert!(
            matches!(rc.claim(name), Some(Claim::Taken { .. })),
            "{name} not taken: {:?}",
            rc.claim(name)
        );
    }

    // Negative mismatch break tests.
    for (grp, name) in [
        ("controls", "mlt_make_surface_no_mixing"),
        ("eos", "use_simple_skye_blends"),
    ] {
        let mut bad = StarConfig::new("basic.net", 0.02, 1.89);
        bad.receipts = Some(ReceiptHandle::new(vec![Expectation {
            group: grp,
            name: name.to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:99".to_owned(),
            waiting_on: None,
        }]));
        let err = format!(
            "{:?}",
            evolve::<Exact>(&bad, start.clone(), 0.0, 1, |_, _, _| {})
                .expect_err("wrong batch8 choice must stop with mismatch")
        );
        assert!(err.contains(FINDING_MISMATCH), "{name}: {err}");
        assert!(err.contains(name), "{name}: {err}");
    }
}

#[test]
fn ogata_solid_mixing_rule_adds_r_gt_4_pc_note_to_run_report() {
    use spyres_next_num::Exact;
    use spyres_next_star::consts::YEAR;
    use spyres_next_star::recipe::SkyeSolidMixingRule;
    use spyres_next_star::run::evolve;
    use spyres_next_star::StarConfig;
    use spyres_next_toy::model::zams_model;
    use spyres_next_toy::recipe::ToyConfig;

    let start = || {
        let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
        let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
        s.dt = 1.0e3 * YEAR;
        s
    };

    let mut cfg_pc = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_pc.skye_solid_mixing_rule = SkyeSolidMixingRule::Pc;
    let out_pc = evolve::<Exact>(&cfg_pc, start(), 0.0, 1, |_, _, _| {})
        .expect("pc evolve");
    assert!(
        !out_pc
            .relax_notes
            .iter()
            .any(|l| l.contains("ogata uses PC for Z_j / Z_i > 4")),
        "{:?}",
        out_pc.relax_notes
    );

    let mut cfg_og = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_og.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    let out_og = evolve::<Exact>(&cfg_og, start(), 0.0, 1, |_, _, _| {})
        .expect("ogata evolve");
    assert!(
        out_og
            .relax_notes
            .iter()
            .any(|l| l.contains("ogata uses PC for Z_j / Z_i > 4")),
        "{:?}",
        out_og.relax_notes
    );
}
