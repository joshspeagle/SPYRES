// SPDX-License-Identifier: GPL-3.0-or-later
//! A run split in two and joined ([`RunOutput::append`],
//! [`spyres_next_star::run::Continued`]; lab, `#2225`), as a near-ZAMS
//! rotation start splits it, with nothing done between the parts: the
//! first part stops with [`StopKind::NearZamsRotation`] at a limit every
//! step reaches, and the second goes on from its final state.
//! - The joined output is the concatenation or sum of the parts, field by
//!   field.
//! - The case hooks start once, see every model once and end once.
//! - A joined run is not the run left whole bit for bit: the first step
//!   after the join moves in the tenth digit (`log L` by `1.2e-12`,
//!   `log L_nuc` by `2e-8`) with the same step and start state, also with
//!   the solve started from the start state, so the engine carries more
//!   than the state and the step from one step to the next (`#2225`).

#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

/// `v` printed: every finite `f64` prints the shortest text that reads
/// back to it, so two printed rows are equal when their numbers are bit
/// for bit, and a `NaN` (the empty `conv_mx` of the start row) equals a
/// `NaN`, where `==` would not.
fn printed<T: std::fmt::Debug>(v: &T) -> String {
    format!("{v:?}")
}

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{
    Declaration, EndView, Ending, FinishView, StarHooks, StartView, StepAction,
};
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve_hooked, Continued, RunOutput, StopKind};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const STEPS: u64 = 6;

fn config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.row_micro = RowMicro::Fresh;
    cfg.remesh = false;
    cfg
}

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e5 * YEAR;
    s
}

static DECLARATION: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Counts the hook calls and the models `finish_step` sees.
#[derive(Default)]
struct Seen {
    startups: u32,
    ends: u32,
    models: Vec<u64>,
}

impl StarHooks for Seen {
    fn declaration(&self) -> &Declaration {
        &DECLARATION
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        self.startups += 1;
        Ok(())
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        self.models.push(view.row.model_number);
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        _view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        self.ends += 1;
        Ok(None)
    }
}

fn whole() -> (RunOutput, Seen) {
    let mut seen = Seen::default();
    let out = evolve_hooked::<Exact>(
        &config(),
        start(),
        0.0,
        STEPS,
        |_, _, _| {},
        Some(&mut seen),
    )
    .expect("whole run");
    assert_eq!(out.steps.len() as u64, STEPS, "{}", out.stop);
    (out, seen)
}

/// The two parts and the hooks that saw both.
fn parts() -> (RunOutput, RunOutput, Seen) {
    let mut seen = Seen::default();
    let mut first_cfg = config();
    // Every state's `L_nuc / L` is at least 0: the first step stops.
    first_cfg.near_zams_rotation = Some(0.0);
    let first = evolve_hooked::<Exact>(
        &first_cfg,
        start(),
        0.0,
        STEPS,
        |_, _, _| {},
        Some(&mut seen),
    )
    .expect("first part");
    assert_eq!(
        first.stop_kind,
        StopKind::NearZamsRotation,
        "{}",
        first.stop
    );
    assert_eq!(first.steps.len(), 1);
    let mut rest_cfg = config();
    rest_cfg.first_model_of_run = false;
    rest_cfg.continued = Some(Continued {
        run_retries: first.history.iter().map(|r| r.num_retries).sum(),
        cumulative_energy_error: 0.0,
    });
    let second = evolve_hooked::<Exact>(
        &rest_cfg,
        first.final_state.clone(),
        0.0,
        STEPS - 1,
        |_, _, _| {},
        Some(&mut seen),
    )
    .expect("second part");
    (first, second, seen)
}

#[test]
fn a_joined_run_is_its_parts_concatenated_and_summed_field_by_field() {
    let (first, second, _) = parts();
    let joined = first.clone().append(second.clone());
    let mut history = first.history.clone();
    history.extend(second.history.iter().skip(1));
    assert_eq!(printed(&joined.history), printed(&history));
    let mut steps = first.steps.clone();
    steps.extend(second.steps.iter().cloned());
    assert_eq!(printed(&joined.steps), printed(&steps));
    let mut work = first.work;
    work.accumulate(&second.work);
    assert_eq!(joined.work, work);
    let mut wasted = first.wasted;
    wasted.accumulate(&second.wasted);
    assert_eq!(joined.wasted, wasted);
    assert_eq!(
        joined.retries.total(),
        first.retries.total() + second.retries.total()
    );
    assert_eq!(joined.redos, first.redos + second.redos);
    assert_eq!(joined.moved_cells, first.moved_cells + second.moved_cells);
    assert_eq!(joined.wall_s, first.wall_s + second.wall_s);
    assert_eq!(joined.stop_kind, second.stop_kind);
    assert_eq!(joined.stop, second.stop);
    assert_eq!(printed(&joined.final_state), printed(&second.final_state));
    assert_eq!(joined.startup, first.startup);
}

#[test]
fn the_case_hooks_start_once_see_every_model_once_and_end_once() {
    let (_, _, seen) = parts();
    let (_, whole_seen) = whole();
    assert_eq!(seen.startups, 1);
    assert_eq!(seen.ends, 1);
    assert_eq!(seen.models, whole_seen.models);
    assert_eq!(seen.models.len() as u64, STEPS);
}
