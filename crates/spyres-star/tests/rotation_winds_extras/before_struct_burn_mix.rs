// SPDX-License-Identifier: GPL-3.0-or-later
//! `other_before_struct_burn_mix` in `do_struct_burn_mix`
//! (`star/private/struct_burn_mix.f90:64-67`): the hook runs before the
//! solve, and the controls it leaves are the ones the solve reads, as upstream
//! reads `s% op_split_burn` after it (`:82, 100`).

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_star::inlist::runner::ExtrasDirective;
use spyres_star::state::aux_hooks::{
    OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
};
use spyres_star::{
    do_struct_burn_mix, load_zams_model, record_start_of_step_energy_integrals,
    set_hydro_vars, StarControls, StarError, StarJobControls, StarModel,
};

/// Turns `op_split_burn` on, as a `star_read_controls` of an inlist that
/// sets it would, and counts its calls.
struct TurnOnOpSplit(Arc<AtomicUsize>);

impl OtherBeforeStructBurnMix for TurnOnOpSplit {
    fn call(
        &self,
        model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        model.override_controls_with("test:before_struct_burn_mix", "test setup", |__cfg| {
            __cfg.op_split_burn = true;
        }).unwrap();
        Ok(ExtrasDirective::KeepGoing)
    }
}

struct ReturnRetry;

impl OtherBeforeStructBurnMix for ReturnRetry {
    fn call(
        &self,
        _model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        Ok(ExtrasDirective::Retry)
    }
}

fn prepared_zams() -> StarModel {
    let mut m = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    m.aux.need_to_setvars = true;
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m.aux.need_to_setvars = false;
    m.save_start_values().expect("save_start_values");
    record_start_of_step_energy_integrals(&mut m);
    m.save_old_values();
    m
}

#[test]
fn test_hook_that_sets_op_split_burn_makes_the_solve_split_and_it_persists() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut m = prepared_zams();
    m.override_controls_with("test:before_struct_burn_mix", "test setup", |__cfg| {
        __cfg.use_other_before_struct_burn_mix = true;
    }).unwrap();
    m.aux.other_before_struct_burn_mix = Some(
        OtherBeforeStructBurnMixHandle::new(TurnOnOpSplit(Arc::clone(&calls))),
    );
    m.aux.burn_num_iters.fill(77);
    let rep = do_struct_burn_mix(&mut m, 10.0, false, true, &[])
        .expect("do_struct_burn_mix");
    assert!(rep.converged, "{rep:?}");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // The split burn ran (it resets the per-zone iteration counts), and the
    // control keeps the hook's value after the step.
    assert_eq!(m.aux.burn_num_iters[0], 0);
    assert!(m.aux.step_hist.used_op_split_burn);
    assert!(m.controls.op_split_burn);
}

#[test]
fn test_hook_flag_without_handler_is_an_error() {
    let mut m = prepared_zams();
    m.override_controls_with("test:before_struct_burn_mix", "test setup", |__cfg| {
        __cfg.use_other_before_struct_burn_mix = true;
    }).unwrap();
    let err = do_struct_burn_mix(&mut m, 10.0, false, true, &[])
        .expect_err("no handler");
    assert!(err.to_string().contains("other_before_struct_burn_mix"));
}

#[test]
fn test_hook_retry_returns_before_the_solve_as_a_retriable_failure() {
    // `if (do_struct_burn_mix /= keep_going) return`
    // (`star/private/struct_burn_mix.f90:64-67`).
    let mut m = prepared_zams();
    m.override_controls_with("test:before_struct_burn_mix", "test setup", |__cfg| {
        __cfg.use_other_before_struct_burn_mix = true;
    }).unwrap();
    m.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(ReturnRetry));
    let err =
        do_struct_burn_mix(&mut m, 10.0, false, true, &[]).expect_err("retry");
    assert!(err.is_retriable(), "{err}");
    assert!(err.to_string().contains("returned retry"), "{err}");
    assert!(!m.aux.struct_burn_mix_redo);
}
