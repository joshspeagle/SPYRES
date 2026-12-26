// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `other_alpha_mlt` in this engine (`#2225`): a mixing-length
//! parameter per face, formed once per step on the start state and held
//! through the solve (`star/private/hydro_vars.f90:571-573`,
//! `solver_support.f90:835`).
//!
//! The slot's contract needs no input. The structure checks run on a
//! captured start state of `12M_pre_ms_to_core_collapse`
//! (`SPYRES_ALPHA_CAPTURE`) with that case's rule (`run_star_extras.f90:
//! 63-93`: alpha `x_ctrl(21) = 3.0` at face `k` where cell `k` holds
//! `X(h1) >= x_ctrl(23) = 0.5`, else `x_ctrl(22) = 1.5`):
//!
//! * every face of the structure's rows with the rule is, bit for bit, the
//!   face of a structure with the scalar alpha that the rule gives there;
//! * the mixing's face profile likewise;
//! * the rule runs once per step, however often the faces are evaluated;
//! * mutations are caught: a rule that ignores the threshold, or reads
//!   cell `k - 1` for face `k`, changes `gradT` or `D` at some face.
//!
//! The kernel with each of the two alphas is compared with the frozen
//! engine's on the same window in `tdc_faces.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::State;
use spyres_next_num::{CostCounters, Exact, Real};
use spyres_next_star::alpha_mlt::AlphaSlot;
use spyres_next_star::hooks::{AlphaRule, AlphaView};
use spyres_next_star::mixing::{face_profile_alpha, face_profile_steps};
use spyres_next_star::mlt::MltOption;
use spyres_next_star::physics::StarStructure;
use spyres_next_star::run::Micro;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::StarConfig;

/// The case's network (`inlist_common`, `new_net_name`).
const NET: &str = "approx21_cr60_plus_co56.net";
/// `mixing_length_alpha` of the case.
const ALPHA: f64 = 1.5;

/// The case's rule with the hydrogen limit `limit` and the cell offset
/// `shift` (0: cell `k` for face `k`, as MESA; 1: cell `k - 1`, a
/// mutation), counting its calls in `calls`.
fn rule(limit: f64, shift: usize, calls: Arc<AtomicUsize>) -> AlphaRule {
    Arc::new(move |v: &AlphaView<'_>| {
        calls.fetch_add(1, Ordering::Relaxed);
        let h1 = v.species.h1;
        let nz = v.state.n_zones();
        Ok(Some(
            (0..nz)
                .map(|k| {
                    if v.state.x.get(h1, k.saturating_sub(shift)) >= limit {
                        3.0
                    } else {
                        1.5
                    }
                })
                .collect(),
        ))
    })
}

fn capture() -> Option<std::path::PathBuf> {
    if let Ok(d) = std::env::var("SPYRES_ALPHA_CAPTURE") {
        return Some(d.into());
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_ALPHA_CAPTURE unset: set it to a captured \
         12M_pre_ms_to_core_collapse window, or SPYRES_REQUIRE_ZERO_SKIPS=0 \
         to skip"
    );
    println!("SKIPPED: SPYRES_ALPHA_CAPTURE unset");
    None
}

/// The case's TDC configuration with the scalar alpha `alpha`.
fn config(alpha: f64) -> StarConfig {
    let mut cfg = StarConfig::new(NET, 0.02, alpha);
    cfg.conv.alpha = alpha;
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(alpha));
    cfg
}

/// The first captured start state, with its start speeds.
fn start(dir: &std::path::Path, micro: &Micro) -> State {
    let cap = spyres_next_capture::Capture::open(dir).expect("capture");
    let model = cap.manifest.snapshots[0].model;
    let mut s =
        spyres_next_star::run::load_start_for(dir, model, &micro.net.species)
            .expect("start state");
    let v = spyres_next_star::run::load_speeds(dir, model).expect("speeds");
    spyres_next_star::conv_speed::store(&mut s, v);
    s
}

/// `(grad_t, d_mix)` bits of every row face of a structure of `cfg`
/// prepared on `s` (as its own trial), with `rule` if given.
fn row_faces(
    cfg: &StarConfig,
    micro: &Micro,
    s: &State,
    rule: Option<AlphaRule>,
) -> Vec<(u64, u64)> {
    let (d, _) = micro.evaluate(s).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    // The captured states carry face velocities, which need this form.
    phys.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    phys.alpha_slot =
        rule.map(|r| AlphaSlot::new(r, Arc::clone(&micro.net.species), ALPHA));
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, s, &d, &mut w).expect("prepare");
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        s,
        s,
        &StepProducts::default(),
        s.dt,
        &mut w,
    )
    .expect("prepare_structure");
    let once = phys.row_faces::<Exact>(s, &d).expect("faces");
    let again = phys.row_faces::<Exact>(s, &d).expect("faces again");
    let bits = |f: &Vec<spyres_next_star::mixing::FaceMix<Exact>>| {
        f.iter()
            .map(|(_, o, _)| {
                (o.grad_t.val().to_bits(), o.d_mix.val().to_bits())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&once), bits(&again), "faces repeat");
    bits(&once)
}

#[test]
fn the_slot_fills_checks_and_holds_the_rule_alpha() {
    let micro = Micro::new(&config(ALPHA)).expect("microphysics");
    let s = State {
        dm: vec![1.0; 3],
        ..State::default()
    };
    let slot =
        |r: AlphaRule| AlphaSlot::new(r, Arc::clone(&micro.net.species), ALPHA);
    let none = slot(Arc::new(|_: &AlphaView<'_>| Ok(None)));
    assert!(none.held(3).is_err(), "nothing held before the first form");
    none.form(&s).expect("form");
    assert_eq!(none.held(3).expect("held"), vec![ALPHA; 3], "Ok(None)");
    assert!(none.held(4).is_err(), "held for another mesh");
    let given =
        slot(Arc::new(|_: &AlphaView<'_>| Ok(Some(vec![1.0, 2.0, 3.0]))));
    given.form(&s).expect("form");
    assert_eq!(given.held(3).expect("held"), vec![1.0, 2.0, 3.0]);
    // Refused by the hooks' check: wrong length, not finite, not positive;
    // the rule's own error passes through.
    for v in [vec![1.0], vec![1.0, f64::NAN, 1.0], vec![1.0, 0.0, 1.0]] {
        let r = slot(Arc::new(move |_: &AlphaView<'_>| Ok(Some(v.clone()))));
        assert!(r.form(&s).is_err());
    }
    let stop = slot(Arc::new(|_: &AlphaView<'_>| Err("stop".into())));
    assert_eq!(stop.form(&s), Err("stop".into()));
}

#[test]
fn every_face_takes_the_alpha_the_rule_gives_there_once_per_step() {
    let Some(dir) = capture() else {
        return;
    };
    let micro = Micro::new(&config(ALPHA)).expect("microphysics");
    let s = start(&dir, &micro);
    let nz = s.n_zones();
    let h1 = micro.net.species.h1;
    // Faces where the case's rule gives alpha_H = 3 (cell `k` holds
    // `X(h1) >= 0.5`).
    let is_high: Vec<bool> = (0..nz).map(|k| s.x.get(h1, k) >= 0.5).collect();
    let alpha: Vec<f64> =
        is_high.iter().map(|h| if *h { 3.0 } else { 1.5 }).collect();
    let high = is_high.iter().filter(|h| **h).count();
    println!("{nz} cells, {high} faces at alpha 3.0");
    assert!(high > 0 && high < nz, "both alphas occur: {high} of {nz}");

    let calls = Arc::new(AtomicUsize::new(0));
    let with = row_faces(
        &config(ALPHA),
        &micro,
        &s,
        Some(rule(0.5, 0, Arc::clone(&calls))),
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1, "one rule call per step");
    let at = |a: f64| row_faces(&config(a), &micro, &s, None);
    let (lo, hi) = (at(1.5), at(3.0));
    // Row faces start at face 1.
    let mut differ = 0;
    for (j, f) in with.iter().enumerate() {
        let k = j + 1;
        let want = if is_high[k] { hi[j] } else { lo[j] };
        assert_eq!(*f, want, "row face {k} (alpha {})", alpha[k]);
        differ += usize::from(lo[j] != hi[j]);
    }
    println!("row faces where the two alphas differ: {differ}");
    assert!(differ > 0, "the alpha reaches gradT or D somewhere");

    // Mutations: the threshold ignored, and the wrong cell.
    let ignored = row_faces(
        &config(ALPHA),
        &micro,
        &s,
        Some(rule(f64::INFINITY, 0, Arc::new(AtomicUsize::new(0)))),
    );
    assert_ne!(ignored, with, "a rule ignoring the threshold is caught");
    let shifted = row_faces(
        &config(ALPHA),
        &micro,
        &s,
        Some(rule(0.5, 1, Arc::new(AtomicUsize::new(0)))),
    );
    let boundary = (1..nz).filter(|&k| is_high[k] != is_high[k - 1]).count();
    println!("faces where cell k and k-1 give different alphas: {boundary}");
    if boundary > 0 {
        assert_ne!(shifted, with, "reading cell k - 1 is caught");
    }

    // The mixing's face profile (no TDC context: each face's alpha in the
    // local theory), per face against the scalar profiles.
    let (d, _) = micro.evaluate(&s).expect("microphysics");
    let prof = |a: &[f64], scalar: f64| {
        let cfg = config(scalar);
        let p = if a.is_empty() {
            face_profile_steps::<Exact>(&s, &d, cfg.conv, &[], Vec::new())
        } else {
            face_profile_alpha::<Exact>(&s, &d, cfg.conv, &[], Vec::new(), a)
        }
        .expect("profile");
        p.iter()
            .map(|(_, o, _)| {
                (o.grad_t.val().to_bits(), o.d_mix.val().to_bits())
            })
            .collect::<Vec<_>>()
    };
    let (mix, mlo, mhi) = (prof(&alpha, ALPHA), prof(&[], 1.5), prof(&[], 3.0));
    for k in 0..nz {
        let want = if is_high[k] { mhi[k] } else { mlo[k] };
        assert_eq!(mix[k], want, "mixing face {k} (alpha {})", alpha[k]);
    }
    assert_ne!(mlo, mhi, "the alpha reaches the mixing faces somewhere");
}
