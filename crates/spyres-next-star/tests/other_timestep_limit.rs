// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for `use_other_timestep_limit` and
//! `StarHooks::other_timestep_limit` (`#2617`).

use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{Declaration, OtherTimestepRule, StarHooks};
use spyres_next_star::run::evolve_hooked;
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

struct NoRule;

impl StarHooks for NoRule {
    fn declaration(&self) -> &Declaration {
        &DECL
    }
}

struct CapRule {
    cap_s: f64,
}

impl StarHooks for CapRule {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn other_timestep_limit(&self) -> Option<OtherTimestepRule> {
        let cap = self.cap_s;
        Some(Arc::new(move |_view| Ok(Some(cap))))
    }
}

fn start_state() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1.0e5 * YEAR;
    s
}

#[test]
fn use_other_timestep_limit_without_hook_returns_error() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    cfg.mesa_controls.use_other_timestep_limit = true;
    let mut hook = NoRule;
    let err = format!(
        "{:?}",
        evolve_hooked::<Exact>(
            &cfg,
            start_state(),
            0.0,
            2,
            |_, _, _| {},
            Some(&mut hook),
        )
        .expect_err("must error when hook is absent")
    );
    assert!(err.contains("use_other_timestep_limit"), "{err}");
}

#[test]
fn other_timestep_limit_hook_clamps_next_step_dt() {
    let mut base_cfg = StarConfig::new("basic.net", 0.02, 1.89);
    base_cfg.remesh = false;
    let base = evolve_hooked::<Exact>(
        &base_cfg,
        start_state(),
        0.0,
        2,
        |_, _, _| {},
        None,
    )
    .expect("uncapped baseline");
    assert_eq!(base.steps.len(), 2, "stop={}", base.stop);
    let cap_s = 0.25 * base.steps[1].dt;

    // With min_timestep_factor disabled, the hook cap applies verbatim.
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    cfg.mesa_controls.use_other_timestep_limit = true;
    cfg.mesa_controls.min_timestep_factor = 0.0;
    let mut hook = CapRule { cap_s };
    let out = evolve_hooked::<Exact>(
        &cfg,
        start_state(),
        0.0,
        2,
        |_, _, _| {},
        Some(&mut hook),
    )
    .expect("run with uncapped hook");
    assert_eq!(out.steps.len(), 2, "stop={}", out.stop);
    assert!(
        (out.steps[1].dt - cap_s).abs() <= 1.0e-12 * cap_s,
        "expected step 2 dt={cap_s:e} s (< uncapped {:e} s), got {:e} s",
        base.steps[1].dt,
        out.steps[1].dt
    );

    // With default min_timestep_factor > 0, the hook cap is floored by
    // min_timestep_factor * dt (timestep.f90:354-355).
    let mut floored_cfg = StarConfig::new("basic.net", 0.02, 1.89);
    floored_cfg.remesh = false;
    floored_cfg.mesa_controls.use_other_timestep_limit = true;
    let min_fac = floored_cfg.mesa_controls.min_timestep_factor;
    assert!(
        min_fac > 0.0,
        "expected positive default min_timestep_factor"
    );
    let mut hook_floored = CapRule { cap_s };
    let out_floored = evolve_hooked::<Exact>(
        &floored_cfg,
        start_state(),
        0.0,
        2,
        |_, _, _| {},
        Some(&mut hook_floored),
    )
    .expect("run with floored hook");
    assert_eq!(out_floored.steps.len(), 2, "stop={}", out_floored.stop);
    let expected_floored = cap_s
        .max(min_fac * out_floored.steps[0].dt)
        .min(base.steps[1].dt);
    assert!(
        (out_floored.steps[1].dt - expected_floored).abs()
            <= 1.0e-12 * expected_floored,
        "expected floored step 2 dt={expected_floored:e} s, got {:e} s",
        out_floored.steps[1].dt
    );
}
