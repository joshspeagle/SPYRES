// SPDX-License-Identifier: GPL-3.0-or-later
//! Extras that heat keep the serial row assembly (`#2225`).
//!
//! The structure rows run on the thread pool only for extras that declare
//! no heating ([`Extras::has_extra_heat`]); a heating hook keeps the
//! serial loop, which passes the hook every zone. The test runs a few steps
//! of the real star with a heating hook in child processes on 1 and 4 pool
//! threads (the pool is sized once per process) and requires the same
//! trajectory, bit for bit, and a trajectory different from the one
//! without the hook, so the hook was applied.

use std::process::Command;
use std::sync::Arc;

use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::kernel::ZoneSample;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::{Exact, Real};
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Marks a child process and names what it runs.
const CHILD: &str = "SPYRES_HEATING_TEST_CHILD";
/// Accepted steps per run.
const STEPS: usize = 3;

/// A uniform extra heating of 1 erg g^-1 s^-1.
struct Heat;

impl Extras for Heat {
    fn extra_heat<R: Real>(&self, _zone: &ZoneSample<R>) -> Option<R> {
        Some(R::cst(1.0))
    }
}

/// The unknowns of `s`, as bits.
fn fingerprint(s: &State) -> String {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    format!(
        "{:?} {:?} {:?} {:?}",
        bits(&s.ln_rho),
        bits(&s.ln_t),
        bits(&s.ln_r),
        bits(&s.lum)
    )
}

/// `STEPS` accepted steps from the toy's ZAMS model with `extras`;
/// returns the fingerprint of the final state.
fn run<E: Extras>(extras: E) -> String {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::<Exact, StarRecipe, E>::new(
        cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        ),
        extras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    for _ in 0..STEPS {
        match e.step().expect("step") {
            StepOutcome::Accepted { .. } => {}
            StepOutcome::Terminated { reason } => {
                panic!("terminated: {reason}")
            }
        }
    }
    fingerprint(e.state())
}

/// Runs this test in a child process on `threads` pool threads and returns
/// what the child printed for `what` (`heat` or `none`).
fn child(threads: usize, what: &str) -> String {
    let out = Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "heating_extras_keep_the_serial_rows_and_the_same_trajectory_on_1_and_4_threads",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, what)
        .env("SPYRES_NEXT_THREADS", threads.to_string())
        .env("RAYON_NUM_THREADS", threads.to_string())
        .output()
        .expect("child process");
    assert!(
        out.status.success(),
        "child on {threads} threads failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.split_once("FINGERPRINT ").map(|(_, f)| f.to_owned()))
        .expect("child printed a fingerprint")
}

#[test]
fn heating_extras_keep_the_serial_rows_and_the_same_trajectory_on_1_and_4_threads(
) {
    if let Ok(what) = std::env::var(CHILD) {
        let f = if what == "heat" {
            assert!(
                Heat.has_extra_heat(),
                "a heating hook keeps the rows serial"
            );
            run(Heat)
        } else {
            run(NoExtras)
        };
        println!("\nFINGERPRINT {f}");
        return;
    }
    let one = child(1, "heat");
    let four = child(4, "heat");
    assert!(one == four, "heating run differs between 1 and 4 threads");
    let none = child(4, "none");
    assert!(one != none, "the heating hook changed nothing");
}
