// SPDX-License-Identifier: GPL-3.0-or-later
//! The alpha rule end to end (`#2225`): runs of `1.3M_ms_high_Z` from a
//! captured start (`SPYRES_TDC_CAPTURE`), the lab's first-star settings,
//! through [`spyres_next_star::run::evolve_hooked`] with a case hook that
//! gives a constant alpha at every face.
//!
//! MESA's structure and mixing-length theory never read the rule's value
//! (`turb_info.f90:55`, `:107-111`; [`spyres_next_star::alpha_mlt`]), and
//! these settings turn on none of the mixing stages that do (predictive
//! mixing, overshooting, filled-in faces). So a rule giving any constant
//! must give the run without a rule, bit for bit, while the same constant
//! as `mixing_length_alpha` gives another run.
//!
//! Both with the local theory (the lab's default) and with TDC (the start
//! speeds of the capture).

use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_star::hooks::{AlphaRule, AlphaView, Declaration, StarHooks};
use spyres_next_star::mlt::MltOption;
use spyres_next_star::run::{evolve_hooked, HistoryRow, Micro};
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::StarConfig;

/// Steps per run.
const STEPS: u64 = 25;
/// The lab's default `mixing_length_alpha` for these runs.
const ALPHA: f64 = 1.89;
/// The other constant.
const OTHER: f64 = 2.4;

static DECLARATION: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// A hook set whose only hook is a constant alpha rule.
struct Constant(f64);

impl StarHooks for Constant {
    fn declaration(&self) -> &Declaration {
        &DECLARATION
    }

    fn alpha_mlt(&self) -> Option<AlphaRule> {
        let a = self.0;
        Some(Arc::new(move |v: &AlphaView<'_>| {
            Ok(Some(vec![a; v.state.n_zones()]))
        }))
    }
}

fn capture() -> Option<std::path::PathBuf> {
    if let Ok(d) = std::env::var("SPYRES_TDC_CAPTURE") {
        return Some(d.into());
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_TDC_CAPTURE unset: set it to a captured 1.3M_ms_high_Z \
         window, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: SPYRES_TDC_CAPTURE unset");
    None
}

fn config(alpha: f64, tdc: bool) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, alpha);
    // Its trials read the rule's value (`predictive_mix.f90:802`).
    cfg.predictive = spyres_next_star::predictive::Predictive::default();
    if tdc {
        cfg.conv.option = MltOption::Tdc(TdcControls::mesa(alpha));
    }
    cfg
}

fn start(dir: &std::path::Path, cfg: &StarConfig, tdc: bool) -> State {
    let micro = Micro::new(cfg).expect("microphysics");
    let cap = spyres_next_capture::Capture::open(dir).expect("capture");
    let model = cap.manifest.snapshots[0].model;
    let mut s =
        spyres_next_star::run::load_start_for(dir, model, &micro.net.species)
            .expect("start state");
    if tdc {
        let v = spyres_next_star::run::load_speeds(dir, model).expect("speeds");
        spyres_next_star::conv_speed::store(&mut s, v);
    }
    s
}

/// The history of `STEPS` steps under `cfg`, with `hooks` if given.
fn history(
    cfg: &StarConfig,
    s: &State,
    hooks: Option<&mut dyn StarHooks>,
) -> Vec<HistoryRow> {
    let out = evolve_hooked::<spyres_next_num::Exact>(
        cfg,
        s.clone(),
        0.0,
        STEPS,
        |_, _, _| {},
        hooks,
    )
    .expect("run");
    assert!(out.history.len() > 2, "{} rows", out.history.len());
    out.history
}

fn bits(h: &[HistoryRow]) -> Vec<String> {
    // `HistoryRow` is plain numbers; its debug form shows every bit that
    // differs as a different decimal (shortest round-trip printing).
    h.iter().map(|r| format!("{r:?}")).collect()
}

fn check(tdc: bool) {
    let Some(dir) = capture() else {
        return;
    };
    let s = start(&dir, &config(ALPHA, tdc), tdc);
    let plain = bits(&history(&config(ALPHA, tdc), &s, None));
    let ruled = bits(&history(
        &config(ALPHA, tdc),
        &s,
        Some(&mut Constant(OTHER)),
    ));
    assert_eq!(ruled, plain, "the rule reaches neither rows nor MLT");
    let scalar = bits(&history(&config(OTHER, tdc), &s, None));
    assert_ne!(scalar, plain, "the two alphas give different runs");
    println!("tdc {tdc}: {} rows, identical as asserted", plain.len());
}

#[test]
fn a_constant_rule_leaves_a_run_without_mixing_stages_unchanged_in_the_local_theory(
) {
    check(false);
}

#[test]
fn a_constant_rule_leaves_a_run_without_mixing_stages_unchanged_with_tdc() {
    check(true);
}
