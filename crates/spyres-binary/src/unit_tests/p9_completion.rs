// SPDX-License-Identifier: GPL-3.0-or-later
//! Branches completed for `#140` package P9: `use_other_*` dispatch, the
//! common-envelope and model-twins branches of `adjust_mdots`,
//! `check_implicit_rlo` and `binary_check_model`, and the remaining binary
//! history columns. Expected values are upstream's own literals and control
//! flow (`binary/private/*.f90` at tag `26.4.1`), cited per test.

use spyres_const::{MSUN, SECYER};
use spyres_star::io::report::set_phot_info;
use spyres_star::{load_zams_model, StarControls, StarError, StarJobControls};

use crate::history::columns::parse_binary_history_columns;
use crate::history::eval::evaluate_binary_history_row;
use crate::inlist::controls::BinaryInlistControls;
use crate::physics::mdot_implicit::{
    ImplicitMdotSolver, ImplicitObjective, ImplicitStepAction,
    RloIterReportContext,
};
use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
use crate::system::system::BinarySystem;

fn pm_binary(ctrl: BinaryInlistControls) -> BinarySystem {
    let mut donor = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_phot_info(&mut donor);
    BinarySystem::from_controls_point_mass(donor, ctrl).expect("binary")
}

/// Extras returning fixed values from the hooks under test.
struct FixedHooks;

impl BinaryExtras for FixedHooks {
    fn other_rlo_mdot(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(-3.0e17)
    }
    fn other_implicit_function_to_solve(
        &mut self,
        _bin: &mut BinarySystem,
        function_to_solve: &mut f64,
        use_sum: &mut bool,
        detached: &mut bool,
    ) -> Result<(), StarError> {
        *function_to_solve = 0.25;
        *use_sum = true;
        *detached = true;
        Ok(())
    }
    fn other_binary_wind_transfer(
        &mut self,
        _bin: &mut BinarySystem,
        _s_i: usize,
    ) -> Result<f64, StarError> {
        Ok(0.375)
    }
    fn other_extra_edot(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(-2.0e-12)
    }
}

#[test]
fn implicit_objective_follows_upstream_branch_order() {
    // `binary/private/binary_mdot.f90:88-169`.
    let mut sys = pm_binary(BinaryInlistControls {
        mdot_scheme: String::from("roche_lobe"),
        ..BinaryInlistControls::default()
    });
    assert_eq!(
        sys.implicit_objective(&mut DefaultBinaryExtras).unwrap(),
        Some(ImplicitObjective::RocheLobe)
    );
    // `use_other_rlo_mdot` sends "roche_lobe" to the explicit branch.
    sys.override_control(
        "binary_controls",
        "use_other_rlo_mdot",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:p9_completion",
        "exercise other_rlo_mdot branch",
    )
    .unwrap();
    assert_eq!(
        sys.implicit_objective(&mut FixedHooks).unwrap(),
        Some(ImplicitObjective::Explicit(-3.0e17))
    );
    // The hook branch comes first and reports its three outputs.
    sys.override_control(
        "binary_controls",
        "use_other_implicit_function_to_solve",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:p9_completion",
        "exercise implicit function hook branch",
    )
    .unwrap();
    assert_eq!(
        sys.implicit_objective(&mut FixedHooks).unwrap(),
        Some(ImplicitObjective::Other {
            function_to_solve: 0.25,
            use_sum: true,
            detached: true,
        })
    );
    // The null hook leaves `detached` at `.false.` (`:57`) and sets
    // `function_to_solve = 0`, `use_sum = .false.`
    // (`binary/other/mod_other_implicit_rlo.f90:51-69`).
    assert_eq!(
        sys.implicit_objective(&mut DefaultBinaryExtras).unwrap(),
        Some(ImplicitObjective::Other {
            function_to_solve: 0.0,
            use_sum: false,
            detached: false,
        })
    );
    // `"contact"` during a common envelope is explicit (`:113, 149`).
    sys.override_control(
        "binary_controls",
        "use_other_implicit_function_to_solve",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(false),
        "test:p9_completion",
        "exercise contact branch",
    )
    .unwrap();
    sys.override_control(
        "binary_controls",
        "use_other_rlo_mdot",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(false),
        "test:p9_completion",
        "exercise contact branch",
    )
    .unwrap();
    sys.override_control(
        "binary_controls",
        "mdot_scheme",
        None,
        &spyres_schema::provenance::ProvenanceValue::String(String::from(
            "contact",
        )),
        "test:p9_completion",
        "exercise contact branch",
    )
    .unwrap();
    assert_eq!(
        sys.implicit_objective(&mut DefaultBinaryExtras).unwrap(),
        Some(ImplicitObjective::Contact)
    );
}

#[test]
fn hook_objective_detached_keeps_current_rate() {
    // `binary/private/binary_mdot.f90:96-101, 194`: `keep_going` with
    // `new_mdot = b% mtransfer_rate`.
    let mut solver = ImplicitMdotSolver::from_controls(
        &BinaryInlistControls::default(),
        1.5,
    )
    .unwrap();
    let m_cur = -1.0e17;
    let act = solver
        .evaluate_trial_with_context(
            "Ritter",
            ImplicitObjective::Other {
                function_to_solve: 3.0,
                use_sum: false,
                detached: true,
            },
            1,
            20,
            m_cur,
            -0.1,
            -0.5,
            0.8,
            RloIterReportContext::default(),
        )
        .unwrap();
    assert_eq!(act, ImplicitStepAction::Converged(m_cur));
    // Within tolerance (`:196-203`) the current rate is accepted.
    let act = solver
        .evaluate_trial_with_context(
            "Ritter",
            ImplicitObjective::Other {
                function_to_solve: 1.0e-3,
                use_sum: false,
                detached: false,
            },
            1,
            20,
            m_cur,
            -0.1,
            -0.5,
            0.8,
            RloIterReportContext::default(),
        )
        .unwrap();
    assert_eq!(act, ImplicitStepAction::Converged(m_cur));
}

#[test]
fn explicit_branch_with_roche_lobe_scheme_uses_scheme_detachment() {
    // `binary/private/binary_mdot.f90:252-262`: with `mdot_scheme =
    // "roche_lobe"` the detachment exit applies in the explicit branch too.
    let ctrl = BinaryInlistControls {
        min_mdot_for_implicit: 0.0,
        ..BinaryInlistControls::default()
    };
    let mut solver = ImplicitMdotSolver::from_controls(&ctrl, 1.5).unwrap();
    let tiny = -1.0e-20 * MSUN / SECYER;
    // `f = (explicit - new)/explicit < 0` and the next rate is below
    // `roche_min_mdot`.
    let act = solver
        .evaluate_trial_with_context(
            "roche_lobe",
            ImplicitObjective::Explicit(tiny),
            1,
            20,
            2.0 * tiny,
            -0.1,
            -0.5,
            0.8,
            RloIterReportContext::default(),
        )
        .unwrap();
    assert_eq!(act, ImplicitStepAction::Detached);
}

#[test]
fn ce_begins_at_max_implicit_rate_only_when_enabled() {
    // `binary/private/binary_evolve.f90:491-496`.
    let mut sys = pm_binary(BinaryInlistControls::default());
    sys.mtransfer_rate = -sys.controls.max_implicit_abs_mdot * MSUN / SECYER;
    assert!(!sys.begin_ce_at_max_implicit_abs_mdot());
    sys.override_control(
        "binary_controls",
        "ce_begin_at_max_implicit_abs_mdot",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:p9_completion",
        "enable CE trigger",
    )
    .unwrap();
    sys.ce.ce_init = true;
    assert!(sys.begin_ce_at_max_implicit_abs_mdot());
    assert!(sys.ce_flag);
    assert!(!sys.ce.ce_init);
    // No overflow terminations during a common envelope (`:454`).
    sys.doing_first_model_of_run = true;
    sys.rl_relative_gap = [1.0, 1.0];
    assert_eq!(sys.eval_binary_overflow_termination(), None);
}

#[test]
fn wind_xfer_fractions_twins_gate_and_hook() {
    // `binary/private/binary_wind.f90:44-74`.
    let mut sys = pm_binary(BinaryInlistControls {
        do_wind_mass_transfer_1: true,
        ..BinaryInlistControls::default()
    });
    let f = sys
        .eval_wind_xfer_fractions(&mut DefaultBinaryExtras)
        .unwrap();
    assert!(f[0] > 0.0);
    sys.model_twins_flag = true;
    let f = sys
        .eval_wind_xfer_fractions(&mut DefaultBinaryExtras)
        .unwrap();
    assert_eq!(f[0].to_bits(), 0.0_f64.to_bits());
    sys.model_twins_flag = false;
    sys.override_control(
        "binary_controls",
        "use_other_binary_wind_transfer",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:p9_completion",
        "exercise wind transfer hook",
    )
    .unwrap();
    let f = sys.eval_wind_xfer_fractions(&mut FixedHooks).unwrap();
    assert_eq!(f[0].to_bits(), 0.375_f64.to_bits());
    // The null hook sets 0 (`mod_other_binary_wind_transfer.f90:30-40`).
    let f = sys
        .eval_wind_xfer_fractions(&mut DefaultBinaryExtras)
        .unwrap();
    assert_eq!(f[0].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn get_edot_adds_extra_edot_hook() {
    // `binary/private/binary_edot.f90:36-41, 82-93`.
    let mut sys = pm_binary(BinaryInlistControls {
        use_other_extra_edot: true,
        ..BinaryInlistControls::default()
    });
    let (m_d, m_a) = (sys.donor.mstar, sys.accretor_mass_g());
    let (a, p) = (sys.separation, sys.period);
    let eb = sys
        .get_edot_for_step(&mut FixedHooks, m_d, m_a, a, p, 0.1)
        .unwrap();
    assert_eq!(eb.extra_edot.to_bits(), (-2.0e-12_f64).to_bits());
    assert_eq!(eb.edot_total.to_bits(), (-2.0e-12_f64).to_bits());
    // A circular orbit zeroes every term before any hook runs.
    let eb = sys
        .get_edot_for_step(&mut FixedHooks, m_d, m_a, a, p, 0.0)
        .unwrap();
    assert_eq!(eb.edot_total.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn null_adjust_mdots_with_point_mass_is_an_explicit_error() {
    // `binary/other/mod_other_adjust_mdots.f90:51-52` writes
    // `b% s_accretor% mstar_dot` with no accretor star (undefined).
    let mut sys = pm_binary(BinaryInlistControls::default());
    assert!(DefaultBinaryExtras.other_adjust_mdots(&mut sys).is_err());
}

#[test]
fn history_list_tokens_and_ce_twins_columns() {
    // `binary/private/binary_history_specs.f90:93-130` reads names with
    // `utils_lib` `token`, several to a line; `binary_history.f90:703-741`.
    let specs = parse_binary_history_columns(
        "model_number CE_flag  ! comment\n  model_twins_flag,\n CE_num1 extra_edot\n",
        None,
    );
    assert!(specs.is_err(), "a comma is not a name token");
    let specs = parse_binary_history_columns(
        "model_number CE_flag  ! comment\n  model_twins_flag\n CE_num1 extra_edot CE_lambda1\n",
        None,
    )
    .unwrap();
    assert_eq!(specs.len(), 6);
    let mut sys = pm_binary(BinaryInlistControls::default());
    sys.ce_flag = true;
    sys.ce.ce_num1 = 2;
    sys.ce.ce_lambda1 = 0.5;
    sys.last_edot.extra_edot = 7.0;
    let row = evaluate_binary_history_row(&sys, &specs).unwrap();
    let vals: Vec<String> = row.iter().map(|(_, v)| format!("{v:?}")).collect();
    assert_eq!(
        vals,
        vec![
            "Int(0)",
            "Int(1)",
            "Int(0)",
            "Int(2)",
            "Float(7.0)",
            "Float(0.5)"
        ]
    );
    let empty = parse_binary_history_columns("", None).unwrap();
    assert_eq!(empty.len(), 0);
}

#[test]
fn x_ctrl_arrays_and_ce_controls_are_read() {
    // `binary/private/binary_ctrls_io.f90:183-230` and
    // `binary/public/binary_controls.inc:185-188`.
    let dir = std::env::temp_dir()
        .join(format!("spyres_p9_xctrl_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("inlist"),
        "&binary_job\n  relax_primary_to_th_eq = .true.\n  max_steps_for_relax_primary_to_th_eq = 7\n/\n\
         &binary_controls\n  x_ctrl(3) = 2.5d0\n  x_integer_ctrl(100) = -4\n  x_logical_ctrl(1) = .true.\n  x_character_ctrl(2) = 'abc'\n  CE_fixed_lambda = 0.75d0\n  history_dbl_format = '(1pes40.16e3, 1x)'\n/\n",
    )
    .unwrap();
    let c = BinaryInlistControls::from_case_dir(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    let c = c.unwrap();
    assert_eq!(c.x_ctrl[2].to_bits(), 2.5_f64.to_bits());
    assert_eq!(c.x_integer_ctrl[99], -4);
    assert!(c.x_logical_ctrl[0]);
    assert_eq!(c.x_character_ctrl[1], "abc");
    assert_eq!(c.ce_fixed_lambda.to_bits(), 0.75_f64.to_bits());
    assert!(c.relax_primary_to_th_eq);
    assert_eq!(c.max_steps_for_relax_primary_to_th_eq, 7);
    assert_eq!(c.history_dbl_format, "(1pes40.16e3, 1x)");
}

/// Records the stars' rates each hook sees.
#[derive(Default)]
struct SeenRates {
    wind_hook: Vec<(f64, f64)>,
    accj_hook: Vec<(f64, f64, i64)>,
}

impl BinaryExtras for SeenRates {
    fn other_binary_wind_transfer(
        &mut self,
        bin: &mut BinarySystem,
        _s_i: usize,
    ) -> Result<f64, StarError> {
        let acc = bin.star_ref(2).map_or(f64::NAN, |s| s.mstar_dot);
        self.wind_hook.push((bin.donor.mstar_dot, acc));
        Ok(0.0)
    }
    fn other_accreted_material_j(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(i64, f64, Option<f64>), StarError> {
        let acc = bin.star_ref(2).map_or(f64::NAN, |s| s.mstar_dot);
        self.accj_hook.push((
            bin.donor.mstar_dot,
            acc,
            bin.last_mdot.accretion_mode,
        ));
        Ok((0, 0.0, None))
    }
}

#[test]
fn adjust_mdots_hooks_see_upstream_state() {
    // `binary/private/binary_mdot.f90:522-567`: the wind transfer hook runs
    // after `Tout_enhance_wind` has set the stars' wind `mstar_dot`; the
    // accreted-j hook runs after both stars' new `mstar_dot` are set, with
    // `accretion_mode = 0`.
    let make = || {
        let mut s = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams");
        set_phot_info(&mut s);
        super::seed_start_of_step_winds(&mut s);
        s
    };
    let ctrl = BinaryInlistControls {
        evolve_both_stars: true,
        use_other_binary_wind_transfer: true,
        do_wind_mass_transfer_1: true,
        do_wind_mass_transfer_2: true,
        do_j_accretion: true,
        use_other_accreted_material_j: true,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_two_stars(make(), make(), ctrl).unwrap();
    let mut seen = SeenRates::default();
    let trial = -1.0e-9 * MSUN / SECYER;
    let acct = sys
        .adjust_mdots_for_trial(&mut seen, None, trial, false)
        .unwrap();
    assert_eq!(seen.wind_hook.len(), 2);
    for (d, a) in &seen.wind_hook {
        assert_eq!(d.to_bits(), acct.mdot_wind_intrinsic[0].to_bits());
        assert_eq!(a.to_bits(), acct.mdot_wind_intrinsic[1].to_bits());
    }
    assert_eq!(seen.accj_hook.len(), 1);
    let (d, a, mode) = seen.accj_hook[0];
    assert_eq!(d.to_bits(), acct.component_mdot[0].to_bits());
    assert_eq!(a.to_bits(), acct.component_mdot[1].to_bits());
    assert_eq!(mode, 0);
}
