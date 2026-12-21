// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the clock rules of MESA 26.4.1: `s% time` (seconds) is
//! primary and `s% star_age` (years) is derived from it.
//!
//! - A step sets `s% time = s% time_old + dt` and
//!   `s% star_age = s% time/secyer` (`star/private/evolve.f90:567-568`).
//! - `do_report` sets `s% star_age = s% time/secyer`, and `0` when
//!   `s% model_number <= 0` (`star/private/report.f90:215-223`); it runs in
//!   `finish_load_model` (`star/private/read_model.f90:198`) and at the start
//!   of every try (`evolve.f90:1774`).
//! - A model file stores `star_age`, and `read_model` sets
//!   `s% time = s% star_age*secyer` (`star/private/read_model.f90:305`).
//! - `do_relax_entropy` zeroes `s% time`, ends when `star_age` reaches
//!   `timescale_for_relax_entropy*num_timescales_for_relax_entropy`, and
//!   restores `s% time` (`star/private/relax.f90:762-763, 870, 778`); the
//!   `restore_stuff` of `do_internal_evolve` puts back the `star_age` and
//!   `model_number` it saved on entry (`relax.f90:4245-4247`).

use spyres_const::SECYER;

use crate::evolve::support::do_report_age;
use crate::init::load_model::finish_load_model;
use crate::init::relax_entropy::{do_relax_entropy, RelaxEntropyTarget};
use crate::{
    load_zams_model, read_mod_str, star_evolve_step, write_mod_string,
    DefaultStarExtras, ExtrasDirective, StarControls, StarExtras,
    StarJobControls, StarModel,
};

/// Records `star_age` at each `other_timestep_limit` call, which runs once
/// per accepted step that goes on to pick a next timestep
/// (`star/private/timestep.f90:134-138`).
#[derive(Default)]
struct AgeRecorder {
    ages: Vec<f64>,
}

impl StarExtras for AgeRecorder {
    fn other_timestep_limit(
        &mut self,
        m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        self.ages.push(m.star_age);
        (ExtrasDirective::KeepGoing, 0.0)
    }
}

fn zams_1m() -> StarModel {
    let ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    load_zams_model(ctrl, StarJobControls::default()).expect("1M ZAMS")
}

/// A clock value whose round trip through years is not exact, so the tests
/// tell `time/secyer` from any recomputation of `time` from `star_age`.
fn clock_not_a_whole_number_of_years() -> f64 {
    1.0e9 * SECYER + 12_345.678
}

#[test]
fn step_advances_time_from_time_old_and_derives_star_age_by_time_div_secyer() {
    let mut model = zams_1m();
    let t0 = clock_not_a_whole_number_of_years();
    model.time_sec = t0;
    // A `star_age` that disagrees with `time`: upstream never reads it back
    // into the clock, so the step must start from `t0`.
    model.star_age = 7.0;
    model.dt_next = 1.0e3 * SECYER;

    let rep = star_evolve_step(&mut model, false, false, true)
        .expect("one step from ZAMS");
    assert!(rep.converged);

    assert_eq!(model.time_old_sec.to_bits(), t0.to_bits());
    assert_eq!(model.time_sec.to_bits(), (t0 + model.dt).to_bits());
    assert_eq!(
        model.star_age.to_bits(),
        (model.time_sec / SECYER).to_bits()
    );
}

#[test]
fn do_report_age_sets_star_age_to_time_div_secyer_and_zero_at_model_zero() {
    let mut model = zams_1m();
    let t0 = clock_not_a_whole_number_of_years();
    model.time_sec = t0;
    model.star_age = -1.0;
    model.model_number = 5;
    do_report_age(&mut model);
    assert_eq!(model.star_age.to_bits(), (t0 / SECYER).to_bits());
    assert_eq!(model.time_sec.to_bits(), t0.to_bits());

    model.model_number = 0;
    do_report_age(&mut model);
    assert_eq!(model.star_age.to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.time_sec.to_bits(), t0.to_bits());
}

#[test]
fn model_file_load_sets_time_from_stored_age_and_finish_load_derives_age_back()
{
    let mut model = zams_1m();
    model.model_number = 12;
    model.star_age = 1.234_567_890_123e9;
    let text = write_mod_string(&model).expect("write .mod");

    let mut loaded = read_mod_str(
        &text,
        model.controls.get().clone(),
        StarJobControls::default(),
    )
    .expect("read .mod");
    let stored_age = loaded.star_age;
    assert_eq!(loaded.model_number, 12);
    assert_eq!(loaded.time_sec.to_bits(), (stored_age * SECYER).to_bits());

    // A clock that `star_age` would not reproduce, to show that
    // `finish_load_model` reads `time`, not the stored age.
    let t0 = clock_not_a_whole_number_of_years();
    loaded.time_sec = t0;
    finish_load_model(&mut loaded, &mut DefaultStarExtras)
        .expect("finish_load_model");
    assert_eq!(loaded.time_sec.to_bits(), t0.to_bits());
    assert_eq!(loaded.star_age.to_bits(), (t0 / SECYER).to_bits());
}

#[test]
fn relax_entropy_with_time_zeroed_advances_star_age_from_zero_and_restores_the_clock(
) {
    let mut model = zams_1m();
    let t0 = clock_not_a_whole_number_of_years();
    model.time_sec = t0;
    model.star_age = t0 / SECYER;
    model.model_number = 10;
    model.doing_first_model_of_run = false;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = false;
    }).unwrap();
    let timescale = 1.0e-9;
    let num_timescales = 3.0;
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.timescale_for_relax_entropy = timescale;
        ctl_mut.num_timescales_for_relax_entropy = num_timescales;
        ctl_mut.max_dt_for_relax_entropy = timescale;
    }).unwrap();
    model.dt_next = timescale * SECYER;

    // The model's own entropy at cell centers (`remove_shells.f90:1218-1222`
    // with the whole star kept), so the relax only has to hold it.
    let nz = model.nz;
    let mut xq = Vec::with_capacity(nz);
    xq.push(model.dq[0] / 2.0);
    for k in 1..nz {
        xq.push(xq[k - 1] + (model.dq[k] + model.dq[k - 1]) / 2.0);
    }
    let entropy: Vec<f64> =
        model.ln_s.iter().map(|&v| spyres_math::exp(v)).collect();
    let target = RelaxEntropyTarget::new(&xq, &entropy).expect("target");

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut recorder = AgeRecorder::default();
    do_relax_entropy(&mut model, 50, target, &mut recorder)
        .expect("relax entropy");

    // Each step is at most `max_dt_for_relax_entropy` years on a clock that
    // started at zero, so reaching three timescales takes at least three
    // steps, all but the last of which pick a next timestep. A clock reset
    // to the pre-relax age would end the relax on its first step.
    assert!(
        recorder.ages.len() >= 2,
        "relax picked {} timesteps",
        recorder.ages.len()
    );
    for (i, &age) in recorder.ages.iter().enumerate() {
        let bound = (i as f64 + 1.0) * timescale * (1.0 + 1.0e-12);
        assert!(age > 0.0 && age <= bound, "step {i}: star_age {age:e}");
    }
    // `s% time = time` (`relax.f90:778`), and `restore_stuff` puts back the
    // `star_age` saved on entry (`relax.f90:4245`).
    assert_eq!(model.time_sec.to_bits(), t0.to_bits());
    assert_eq!(model.star_age.to_bits(), (t0 / SECYER).to_bits());
}
