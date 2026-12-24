// SPDX-License-Identifier: GPL-3.0-or-later
//! The no-op recipe ([`spyres_next_engine::noop`]): one trivial
//! implementation of every component trait, wired through `Recipe` and
//! driven by `Engine`, so the interfaces are shown to compose end to end
//! under both math policies (`I0.10`, `#2220`).
//!
//! The physics is the identity (`F(x) = x - x_start`), so every step leaves
//! the state unchanged apart from age and model number, and the work
//! counters have exact expected values.

use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::error::{ConfigError, EngineError, MicroError};
use spyres_next_engine::extras::{Extras, HookAction, NoExtras, StepView};
use spyres_next_engine::micro::{
    BatchOutput, KapOut, Provider, ProviderKind, Shadow, ThermoBatch,
};
use spyres_next_engine::noop::{
    components, initial_state, settings, shares, NoopRecipe, DT, NZ,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_num::{CostCounters, Exact, Fast, MathPolicy, WorkEvent};

/// An opacity provider returning a constant (cm^2 g^-1), for the shadow
/// test.
#[derive(Debug)]
struct ConstKap(f64);

impl<P: MathPolicy> Provider<P> for ConstKap {
    type Input = ThermoBatch;
    type Output = KapOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "const-kap"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        input: &ThermoBatch,
        out: &mut KapOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        out.resize(input.len());
        out.kap.val.fill(self.0);
        work.record(WorkEvent::ProviderZones, input.len() as u64);
        Ok(())
    }
}

fn engine<P: MathPolicy, E: Extras>(
    rejections: u32,
    extras: E,
) -> Engine<P, NoopRecipe, E> {
    spyres_next_engine::noop::engine(rejections, extras)
        .expect("the no-op recipe builds")
}

// ---------------------------------------------------------------- tests

#[test]
fn noop_recipe_composes_and_steps_with_exact_counters() {
    let mut e = engine::<Exact, _>(0, NoExtras);
    assert_eq!(e.layout().n_vars(), 4);
    for _ in 0..3 {
        let out = e.step().unwrap();
        assert!(matches!(out, StepOutcome::Accepted { dt, .. } if dt == DT));
    }
    let s = e.state();
    let mut expected = initial_state();
    expected.age = 3.0 * DT;
    expected.model_number = 3;
    assert_eq!(*s, expected);
    // Per try: one Newton iteration with one residual and one Jacobian (each
    // refreshing three providers over NZ zones), plus the end-of-try
    // refresh; plus the initial refresh at construction.
    let refreshes = 1 + 3 * 3;
    assert_eq!(
        *e.work(),
        CostCounters {
            steps: 3,
            tries: 3,
            iterations: 3,
            zone_iterations: 3 * NZ as u64,
            residuals: 3,
            jacobians: 3,
            factorizations: 3,
            solves: 3,
            provider_zones: refreshes * 3 * NZ as u64,
            burn_substeps: 0,
        }
    );
    assert_eq!(*e.wasted_work(), CostCounters::default());
    assert_eq!(e.work().wasted_fraction(e.wasted_work()), Some(0.0));
}

#[test]
fn a_rejected_try_is_counted_as_wasted_work_with_its_exact_cost() {
    let mut e = engine::<Exact, _>(1, NoExtras);
    for _ in 0..3 {
        assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
    }
    // Four tries, of which the first was rejected by the controller. A try
    // costs one Newton iteration over NZ zones with one residual, Jacobian,
    // factorization and solve, and three provider refreshes (residual,
    // Jacobian, end of try) of three providers over NZ zones.
    let nz = NZ as u64;
    assert_eq!((e.work().tries, e.work().steps), (4, 3));
    assert_eq!(
        *e.wasted_work(),
        CostCounters {
            steps: 0,
            tries: 1,
            iterations: 1,
            zone_iterations: nz,
            residuals: 1,
            jacobians: 1,
            factorizations: 1,
            solves: 1,
            provider_zones: 3 * 3 * nz,
            burn_substeps: 0,
        }
    );
    assert_eq!(e.work().wasted_fraction(e.wasted_work()), Some(0.25));
}

#[test]
fn the_same_recipe_type_checks_and_runs_under_the_fast_policy() {
    let mut e = engine::<Fast, _>(0, NoExtras);
    assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
}

#[test]
fn controller_rejection_retries_with_a_shorter_step_from_the_accepted_state() {
    let mut e = engine::<Exact, _>(1, NoExtras);
    match e.step().unwrap() {
        StepOutcome::Accepted { dt, .. } => assert_eq!(dt, 0.5 * DT),
        other @ StepOutcome::Terminated { .. } => {
            panic!("unexpected {other:?}")
        }
    }
    assert_eq!((e.work().tries, e.work().steps), (2, 1));
    assert_eq!(e.state().age, 0.5 * DT);
}

#[test]
fn a_model_approximation_is_refused_at_full_fidelity_and_allowed_below() {
    let refused = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Reduced),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Balanced, shares()),
    );
    assert!(matches!(
        refused,
        Err(EngineError::Config(ConfigError::Fidelity {
            component: "no-transport",
            ..
        }))
    ));
    let allowed = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Reduced),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Fast, shares()),
    );
    assert!(allowed.is_ok());
}

#[test]
fn an_error_source_without_a_budget_share_is_refused() {
    let r = Engine::<Exact, NoopRecipe, NoExtras>::new(
        components(0, Fidelity::Full),
        NoExtras,
        initial_state(),
        settings(SpeedPreset::Full, vec![(ErrorSource::Newton, 1.0)]),
    );
    assert!(matches!(
        r,
        Err(EngineError::Config(ConfigError::Budget(_)))
    ));
}

#[test]
fn check_model_hook_terminates_after_accepting_the_step() {
    struct StopAtSecond(u32);
    impl Extras for StopAtSecond {
        fn check_model(&mut self, _: &StepView<'_>) -> HookAction {
            self.0 += 1;
            if self.0 == 2 {
                HookAction::Terminate {
                    reason: "second step".to_owned(),
                }
            } else {
                HookAction::Continue
            }
        }
    }
    let mut e = engine::<Exact, _>(0, StopAtSecond(0));
    assert!(matches!(e.step(), Ok(StepOutcome::Accepted { .. })));
    assert!(matches!(e.step(), Ok(StepOutcome::Terminated { .. })));
    assert_eq!(e.state().model_number, 2);
}

#[test]
fn shadow_passes_agreeing_providers_and_fails_loudly_on_divergence() {
    let batch = {
        let mut b = ThermoBatch {
            ln_rho: vec![0.0; 3],
            ln_t: vec![16.0; 3],
            abar: vec![1.0; 3],
            zbar: vec![1.0; 3],
            x: SpeciesMajor::zeros(1, 3),
            ..ThermoBatch::default()
        };
        b.x.species_mut(0).fill(1.0);
        b
    };
    let mut work = CostCounters::default();
    let mut out = KapOut::default();

    let agree = Shadow::new(ConstKap(0.34), ConstKap(0.34), 1, 1e-12);
    Provider::<Fast>::eval_batch(
        &agree,
        &batch,
        &mut out,
        &mut ((), ()),
        &mut work,
    )
    .unwrap();
    assert_eq!(out.kap.val, [0.34; 3]);
    assert_eq!(Provider::<Fast>::kind(&agree), ProviderKind::Shadow);

    let differ = Shadow::new(ConstKap(0.34), ConstKap(0.35), 1, 1e-3);
    let e = Provider::<Exact>::eval_batch(
        &differ,
        &batch,
        &mut out,
        &mut ((), ()),
        &mut work,
    );
    assert!(matches!(e, Err(MicroError::ShadowDivergence { .. })));
    assert_eq!(work.provider_zones, 12);
}
