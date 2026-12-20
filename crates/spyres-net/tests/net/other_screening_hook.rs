// SPDX-License-Identifier: GPL-3.0-or-later
//! The `other_screening` hook replaces the `screening_mode` formula for every
//! screened pair (`rates/public/rates_lib.f90:632-633, 837-838`), receives the
//! `Screen_Info` context set by `do_screen_set_context`
//! (`rates/private/screen.f90:57-100`), and propagates its `ierr`.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::too_many_arguments)]

use std::sync::Mutex;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_math::exp10;
use spyres_net::{NetEvalResult, NetGeneralInfo};
use spyres_rates::{
    OtherScreening, RatesError, ScreenEval, ScreenInfo, Screening,
    ScreeningMode,
};

/// `my_screening` of `star/test_suite/other_physics_hooks`
/// (`star/test_suite/other_physics_hooks/src/run_star_extras.f90:369-372`):
/// no screening.
struct UnitScreening;

impl OtherScreening for UnitScreening {
    fn other_screening(
        &self,
        _sc: &ScreenInfo,
        _z1: f64,
        _z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Ok(ScreenEval {
            scor: 1.0,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        })
    }
}

/// Records every call and returns a fixed factor of 2.
#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<(ScreenInfo, [f64; 4])>>,
}

impl OtherScreening for Recorder {
    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        self.calls.lock().unwrap().push((*sc, [z1, z2, a1, a2]));
        Ok(ScreenEval {
            scor: 2.0,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        })
    }
}

struct Failing;

impl OtherScreening for Failing {
    fn other_screening(
        &self,
        _sc: &ScreenInfo,
        _z1: f64,
        _z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Err(RatesError::InvalidOption(String::from("ierr = -1")))
    }
}

struct Cell {
    g: NetGeneralInfo,
    x: Vec<f64>,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
}

fn basic_net_cell() -> Cell {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let cat = NuclideCatalog::builtin_ref();
    let mut x = vec![0.0; g.num_isos];
    for (name, val) in [
        ("h1", 0.7),
        ("he3", 1.0e-5),
        ("he4", 0.28),
        ("c12", 3.0e-3),
        ("n14", 1.0e-3),
        ("o16", 9.0e-3),
        ("ne20", 1.6e-3),
        ("mg24", 5.39e-3),
    ] {
        let cid = cat.get_nuclide_index(name).expect("nuclide");
        let iso = g.net_iso[cid];
        assert!(iso > 0, "{name} not in basic.net");
        x[iso - 1] = val;
    }
    let comp = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    let log_t = 7.2;
    let log_rho = 2.0;
    Cell {
        x,
        temp: exp10(log_t),
        log_t,
        rho: exp10(log_rho),
        log_rho,
        abar: comp.abar,
        zbar: comp.zbar,
        z2bar: comp.z2bar,
        ye: comp.ye,
        g,
    }
}

fn eval(c: &Cell, screening: Screening<'_>) -> Result<NetEvalResult, String> {
    let rate_factors = vec![1.0; c.g.num_reactions];
    spyres_net::eval_net(
        &c.g,
        false,
        false,
        &c.x,
        c.temp,
        c.log_t,
        c.rho,
        c.log_rho,
        c.abar,
        c.zbar,
        c.z2bar,
        c.ye,
        0.0,
        0.0,
        0.0,
        &rate_factors,
        1.0,
        screening,
        false,
        false,
        false,
    )
    .map_err(|e| e.to_string())
}

#[test]
fn test_unit_other_screening_replaces_chugunov_bit_identically_to_no_screening()
{
    let c = basic_net_cell();
    let hook = UnitScreening;
    let other =
        eval(&c, Screening::new(ScreeningMode::Chugunov, Some(&hook))).unwrap();
    let none = eval(&c, ScreeningMode::NoScreening.into()).unwrap();
    let chugunov = eval(&c, ScreeningMode::Chugunov.into()).unwrap();
    assert_eq!(
        other.eps_nuc.unwrap().to_bits(),
        none.eps_nuc.unwrap().to_bits()
    );
    assert_eq!(
        other.d_eps_nuc_dt.unwrap().to_bits(),
        none.d_eps_nuc_dt.unwrap().to_bits()
    );
    assert_eq!(other.dxdt, none.dxdt);
    assert_ne!(
        other.eps_nuc, chugunov.eps_nuc,
        "the hook must replace the chugunov formula"
    );
}

#[test]
fn test_other_screening_receives_screen_info_context_and_pair_charges() {
    let c = basic_net_cell();
    let hook = Recorder::default();
    let res = eval(&c, Screening::new(ScreeningMode::Chugunov, Some(&hook)));
    assert!(res.is_ok(), "{res:?}");
    let calls = hook.calls.lock().unwrap();
    assert!(!calls.is_empty(), "hook never called");
    let (sc0, _) = calls[0];
    assert_eq!(sc0.temp, c.temp);
    assert_eq!(sc0.den, c.rho);
    assert_eq!(sc0.log_t, c.log_t);
    assert_eq!(sc0.log_rho, c.log_rho);
    assert_eq!(sc0.zbar, c.zbar);
    assert_eq!(sc0.abar, c.abar);
    assert_eq!(sc0.ytot, 1.0 / c.abar);
    assert!(sc0.z1pt58bar > 0.0);
    // p + p (`r_h1_h1_ec_h2` / `rpp_to_he3`) is screened with z = a = 1.
    assert!(
        calls.iter().any(|(_, p)| *p == [1.0, 1.0, 1.0, 1.0]),
        "no p + p pair: {:?}",
        calls.iter().map(|(_, p)| *p).collect::<Vec<_>>()
    );
    // Every call in one evaluation sees the same context.
    assert!(calls.iter().all(|(sc, _)| *sc == sc0));
}

#[test]
fn test_other_screening_ierr_fails_the_net_evaluation() {
    let c = basic_net_cell();
    let hook = Failing;
    let err = eval(&c, Screening::new(ScreeningMode::Chugunov, Some(&hook)))
        .expect_err("hook ierr must propagate");
    assert!(err.contains("other_screening"), "{err}");
}
