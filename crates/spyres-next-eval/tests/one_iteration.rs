// SPDX-License-Identifier: GPL-3.0-or-later
//! The engine's prediction hand-off for one-iteration Newton acceptance
//! (`#2225`): a solve sees the prediction's displacement only when the
//! prediction is trusted, never on the first step, right after a remesh
//! or in a retry.

use std::sync::Arc;

use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::extras::{Extras, HookAction, StepView};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_eval::{components, OneMode, Order, Predicting, Probes};
use spyres_next_num::Exact;
use spyres_next_toy::mixing::ConvectiveMixing;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::ToyConfig;

/// Rejects the try of the `at`-th `check_model` call once.
struct RejectOnce {
    calls: usize,
    at: usize,
}

impl Extras for RejectOnce {
    fn check_model(&mut self, _view: &StepView<'_>) -> HookAction {
        self.calls += 1;
        if self.calls == self.at {
            HookAction::Reject { dt_factor: 0.5 }
        } else {
            HookAction::Continue
        }
    }
}

#[test]
fn prediction_is_withheld_on_the_first_step_after_a_remesh_and_in_a_retry() {
    let cfg = ToyConfig::baseline(16.0);
    let start = zams_model::<Exact>(&cfg).expect("start").state;
    let probes = Probes {
        one_mode: OneMode::Act,
        ..Probes::default()
    };
    let settings = cfg.engine_settings().expect("settings");
    assert!(settings.shares.iter().all(|s| s.0 != ErrorSource::Cache));
    let reject_at = 25;
    let mut e = Engine::new(
        components::<Exact, _, _>(
            &cfg,
            Predicting(Arc::clone(&probes.one)),
            ConvectiveMixing::new(cfg.conv),
            Order::burn_first(),
            &probes,
        ),
        RejectOnce {
            calls: 0,
            at: reject_at,
        },
        start,
        settings,
    )
    .expect("engine");
    // Per try: whether the zone count changed at its start (a remesh).
    let mut remeshed = Vec::new();
    let mut nz = e.state().n_zones();
    for _ in 0..400 {
        let tries_before = e.work().tries;
        match e.step().expect("step") {
            StepOutcome::Accepted { .. } => {}
            StepOutcome::Terminated { reason } => panic!("{reason}"),
        }
        let tries = e.work().tries - tries_before;
        let changed = e.state().n_zones() != nz;
        nz = e.state().n_zones();
        for t in 0..tries {
            remeshed.push(changed && t == 0);
        }
    }
    let log = probes.predictions.lock().expect("log").clone();
    assert_eq!(log.len(), remeshed.len(), "one solve per try");
    assert_eq!(log[0], None, "first step had a prediction");
    assert_eq!(log[reject_at], None, "the retry had a prediction");
    assert!(log[reject_at - 1].is_some(), "the rejected try had none");
    let mut n_remesh = 0;
    for (i, r) in remeshed.iter().enumerate() {
        if *r {
            n_remesh += 1;
            assert_eq!(log[i], None, "try {i} after a remesh had a prediction");
        }
    }
    assert!(n_remesh > 0, "no remesh in the run");
    let trusted = log.iter().filter(|p| p.is_some()).count();
    assert!(
        trusted * 10 > log.len() * 8,
        "only {trusted} of {} solves had a prediction",
        log.len()
    );
}
