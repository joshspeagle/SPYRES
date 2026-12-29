// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `other_alpha_mlt` in this engine (`#2225`): a mixing-length
//! parameter per face, formed once per step on the start state and held
//! through the solve (`star/private/hydro_vars.f90:571-573`,
//! `solver_support.f90:835`).
//!
//! MESA hands `alpha_mlt` to the later stages of the mixing only; its
//! mixing-length theory and TDC take the scalar `mixing_length_alpha`
//! (`turb_info.f90:55`, `:107-111`). The slot's contract needs no input.
//! The other checks run on a captured start state of
//! `12M_pre_ms_to_core_collapse` (`SPYRES_ALPHA_CAPTURE`) with that case's
//! rule (`run_star_extras.f90:63-93`: alpha `x_ctrl(21) = 3.0` at face `k`
//! where cell `k` holds `X(h1) >= x_ctrl(23) = 0.5`, else `x_ctrl(22) =
//! 1.5`):
//!
//! * the structure's rows with the rule are, bit for bit, the rows without
//!   it, and the rule runs once per step;
//! * in the hydrogen envelope the rows' `gradT` is the one MESA recorded
//!   at its first solver call on that state; with the rule's 3.0 there it
//!   is not;
//! * the mixing table carries the rule's value in `alpha_mlt` face by
//!   face, while its `D`, `gradT` and mixing length are the scalar's;
//! * mutations of the rule (threshold ignored, cell `k - 1` for face `k`)
//!   change the table's `alpha_mlt`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::State;
use spyres_next_num::{CostCounters, Exact, Real};
use spyres_next_star::alpha_mlt::AlphaSlot;
use spyres_next_star::hooks::{AlphaRule, AlphaView};
use spyres_next_star::mixing::face_profile_steps;
use spyres_next_star::mixstages::mix_table;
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
/// prepared on `s` (as its own trial), with `rule` if given and the
/// opacity `opacity` (cm^2 g^-1) per cell.
fn row_faces(
    cfg: &StarConfig,
    micro: &Micro,
    s: &State,
    rule: Option<AlphaRule>,
    opacity: &[f64],
) -> Vec<(u64, u64)> {
    let (mut d, _) = micro.evaluate(s).expect("microphysics");
    d.kap.kap.val.copy_from_slice(opacity);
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

/// Largest relative difference of the rows' `gradT` from MESA's allowed in
/// the envelope. Set before the first run: MESA's value comes from its own
/// start speeds, ours from the speeds after its first evaluation, which
/// this short step (94 s) hardly changes.
const GRAD_T_BOUND: f64 = 1e-2;

#[test]
fn the_rule_reaches_the_mixing_table_and_never_the_rows() {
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
    let high = is_high.iter().filter(|h| **h).count();
    println!("{nz} cells, {high} faces at alpha 3.0");
    assert!(high > 0 && high < nz, "both alphas occur: {high} of {nz}");

    // MESA's own outputs on this state. The rows take its opacity: the
    // case selects other low-temperature tables than this test's setup,
    // which alone moves gradr by 7 to 18 % at log T below 3.8.
    let cap = spyres_next_capture::Capture::open(&dir).expect("capture");
    let first = &cap.manifest.snapshots[0];
    let mesa = cap
        .snapshot(1, first.model, first.call)
        .and_then(|c| c.aux())
        .expect("MESA's outputs at its first solver call");

    let calls = Arc::new(AtomicUsize::new(0));
    let with = row_faces(
        &config(ALPHA),
        &micro,
        &s,
        Some(rule(0.5, 0, Arc::clone(&calls))),
        &mesa.opacity,
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1, "one rule call per step");
    let scalar = row_faces(&config(ALPHA), &micro, &s, None, &mesa.opacity);
    let at_three = row_faces(&config(3.0), &micro, &s, None, &mesa.opacity);
    assert_eq!(with, scalar, "the rows take mixing_length_alpha");
    assert_ne!(at_three, scalar, "the alpha matters to the rows");

    // MESA's gradT. Row faces start at face 1; the three faces next to
    // the surface are left out, and so are faces within MESA's smoothing
    // of the Ledoux composition term (3 cells) of a change of hydrogen,
    // since these rows are given no such term.
    let uniform = |k: usize| {
        let x = |j: usize| s.x.get(h1, j);
        (k - 3..=k + 3).all(|j| (x(j) - x(k)).abs() < 1e-4)
    };
    let compared: Vec<usize> = (3..nz - 3)
        .filter(|&k| {
            is_high[k] && uniform(k) && mesa.grad_r[k] > mesa.grad_a[k]
        })
        .collect();
    println!("{} convective envelope faces compared", compared.len());
    assert!(compared.len() > 200, "the envelope is compared");
    let worst = |rows: &[(u64, u64)]| {
        compared
            .iter()
            .map(|&k| {
                let ours = f64::from_bits(rows[k - 1].0);
                ((ours / mesa.grad_t[k] - 1.0).abs(), k)
            })
            .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
    };
    let (ours, three) = (worst(&scalar), worst(&at_three));
    println!("gradT against MESA: alpha 1.5 {ours:?}, alpha 3.0 {three:?}");
    assert!(ours.0 < GRAD_T_BOUND, "gradT is MESA's: {ours:?}");
    assert!(three.0 > 0.2, "3.0 in the envelope is caught: {three:?}");

    // The mixing table.
    let (d, _) = micro.evaluate(&s).expect("microphysics");
    let conv = config(ALPHA).conv;
    let prof = face_profile_steps::<Exact>(&s, &d, conv, &[], Vec::new(), &[])
        .expect("profile");
    let table = |r: Option<AlphaRule>| {
        let held = r.map_or_else(Vec::new, |r| {
            let slot = AlphaSlot::new(r, Arc::clone(&micro.net.species), ALPHA);
            slot.form(&s).expect("form");
            slot.held(nz).expect("held")
        });
        let species = vec![(1.0, 1.0); s.x.n_species()];
        mix_table::<Exact>(&s, &d, &prof, &[], (ALPHA, &held), (&species, &[]))
    };
    let plain = table(None);
    let count = || Arc::new(AtomicUsize::new(0));
    let ruled = table(Some(rule(0.5, 0, count())));
    for k in 0..nz {
        let want: f64 = if is_high[k] { 3.0 } else { 1.5 };
        assert_eq!(ruled.alpha_mlt[k].to_bits(), want.to_bits(), "face {k}");
    }
    assert_eq!(plain.alpha_mlt, vec![ALPHA; nz], "no rule");
    assert_eq!(ruled.mixing_length, plain.mixing_length, "mixing length");
    assert_eq!(ruled.d, plain.d, "D");
    assert_eq!(ruled.grad_t, plain.grad_t, "gradT");
    let ignored = table(Some(rule(f64::INFINITY, 0, count())));
    assert_ne!(ignored.alpha_mlt, ruled.alpha_mlt, "threshold ignored");
    let boundary = (1..nz).filter(|&k| is_high[k] != is_high[k - 1]).count();
    assert!(boundary > 0, "the two alphas meet somewhere");
    let shifted = table(Some(rule(0.5, 1, count())));
    assert_ne!(shifted.alpha_mlt, ruled.alpha_mlt, "cell k - 1 is caught");
}
