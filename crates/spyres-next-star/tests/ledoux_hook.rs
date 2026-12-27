// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure equations' hook for the held Ledoux composition term
//! (`#2225`, P3a): a held table of zeros gives the rows of no table bit for
//! bit, a nonzero term reaches the rows, and a table of another try or of
//! another zone count is refused.
//!
//! The star is the toy's relaxed 1.5 Msun ZAMS model (the same eight
//! species as `basic.net`, no capture needed), with this star's
//! microphysics evaluated on it; the rows are those of the start state as
//! its own trial.

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::State;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::ledoux::FaceTerms;
use spyres_next_star::mlt::{Convection, Criterion, LedouxMlt};
use spyres_next_star::physics::StarStructure;
use spyres_next_star::run::Micro;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    s
}

/// The structure rows of `s` under the Ledoux criterion with the face
/// table `terms` (`None`: no table), as bit patterns; or the error of
/// `prepare_structure`.
fn rows(s: &State, terms: Option<FaceTerms>) -> Result<Vec<[u64; 4]>, String> {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv = Convection {
        alpha: 1.89,
        criterion: Criterion::Ledoux(LedouxMlt::default()),
        schwarzschild_small_d_limit: None,
        henyey_y: spyres_next_star::mlt::HENYEY_Y,
        henyey_nu: spyres_next_star::mlt::HENYEY_NU,
        option: spyres_next_star::mlt::MltOption::Henyey,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    };
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d, net) = micro.evaluate(s).expect("microphysics on the state");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.face_terms = terms;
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
    .map_err(|e| e.to_string())?;
    let r = phys
        .rows_plain::<Exact, _>(s, &d, &net, s.dt, &NoExtras)
        .expect("rows");
    Ok(r.iter().map(|z| z.map(f64::to_bits)).collect())
}

fn table(stamp: (u64, f64, f64), glc: Vec<f64>) -> FaceTerms {
    let t = FaceTerms::default();
    t.publish(stamp, glc).expect("publish");
    t
}

#[test]
fn held_zero_terms_give_the_rows_of_no_table_bit_for_bit() {
    let s = start();
    let nz = s.n_zones();
    let stamp = (s.model_number, s.age, s.dt);
    let none = rows(&s, None).expect("no table");
    let zeros = rows(&s, Some(table(stamp, vec![0.0; nz]))).expect("zeros");
    assert_eq!(zeros, none);
    // Not vacuous: a nonzero term changes the rows.
    let some = rows(&s, Some(table(stamp, vec![0.1; nz]))).expect("term");
    assert_ne!(some, none, "the held term does not reach the rows");
}

#[test]
fn held_terms_of_another_zone_count_or_try_are_refused() {
    let s = start();
    let nz = s.n_zones();
    let stamp = (s.model_number, s.age, s.dt);
    for (what, t) in [
        ("one zone short", table(stamp, vec![0.0; nz - 1])),
        ("one zone more", table(stamp, vec![0.0; nz + 1])),
        (
            "another model",
            table((s.model_number + 1, s.age, s.dt), vec![0.0; nz]),
        ),
        (
            "another step",
            table((s.model_number, s.age, 2.0 * s.dt), vec![0.0; nz]),
        ),
        ("nothing published", FaceTerms::default()),
    ] {
        let e = rows(&s, Some(t)).expect_err(what);
        assert!(e.contains("Ledoux face terms"), "{what}: {e}");
    }
}
