// SPDX-License-Identifier: GPL-3.0-or-later
//! Non-finite inputs to the TDC kernel (`#2225`): MESA lets a NaN travel
//! through (`Q(0) > 0` is false for a NaN, and the solve ends with a NaN
//! result). The engine's kernel keeps MESA's dispatch and returns
//! [`TdcError::NonFinite`] where a root solve, the residual scale, the
//! start speed or the speed is not finite; elsewhere the NaN reaches
//! `gradT`, where the solver sees it. Never a finite answer from a NaN.
//!
//! Untested here: the root's `NotConverged` when its bracket collapses to
//! rounding with `|Q| / scale` above MESA's `1e-8` (`tdc.f90:245`). No
//! input is known that collapses the bracket: over the oracle vectors, the
//! captured 1.3M faces and a full 1.3M run (about 1.08 million roots) every
//! root met the `1e-12` residual first.

use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::tdc::{tdc, TdcControls, TdcError, TdcFace, TdcStep};

type R = Plain<Exact>;

/// A convective envelope face (CGS), the one of the dispatch test.
fn face() -> TdcFace<R> {
    let c = R::cst;
    let g = 6.674_3e-8 * 2.0e33 / (5.0e10 * 5.0e10);
    TdcFace {
        chi_t: c(1.2),
        chi_rho: c(1.0),
        gradr: c(2.0),
        r: c(5.0e10),
        p: c(3.0e10),
        t: c(2.0e5),
        rho: c(1.0e-3),
        dv: c(0.0),
        cp: c(2.0e9),
        kap: c(50.0),
        hp: c(3.0e10 / (1.0e-3 * g)),
        gradl: c(0.3),
        grada: c(0.3),
        eq_div_w: c(0.0),
        grav: c(g),
        energy: c(0.0),
        m: 2.0e33,
        cgrav: 6.674_3e-8,
    }
}

fn step() -> TdcStep {
    TdcStep {
        dt: 3e10,
        vc_start: 1e5,
        scale: 3.8e33,
        max_conv_vel: 1e99,
        prefer_rad: false,
    }
}

#[test]
fn a_finite_face_solves_and_a_nan_or_infinite_input_is_refused() {
    let k = TdcControls::mesa(2.0);
    let ok = tdc(&k, &step(), &face()).expect("finite face");
    assert!(ok.v_c.val() > 0.0 && ok.v_c.val().is_finite());
    let cases: [(&str, fn(&mut TdcFace<R>)); 6] = [
        ("gradr NaN", |f| f.gradr = R::cst(f64::NAN)),
        ("gradr inf", |f| f.gradr = R::cst(f64::INFINITY)),
        ("kap NaN", |f| f.kap = R::cst(f64::NAN)),
        ("t NaN", |f| f.t = R::cst(f64::NAN)),
        ("rho NaN", |f| f.rho = R::cst(f64::NAN)),
        ("cp NaN", |f| f.cp = R::cst(f64::NAN)),
    ];
    for (name, set) in cases {
        let mut f = face();
        set(&mut f);
        match tdc(&k, &step(), &f) {
            Err(e) => assert_eq!(e, TdcError::NonFinite, "{name}"),
            Ok(o) => {
                println!(
                    "{name}: {:?} v_c {:e} gradT {:e}",
                    o.path,
                    o.v_c.val(),
                    o.grad_t.val()
                );
                assert!(
                    !o.grad_t.val().is_finite(),
                    "{name}: finite gradT {:e} from a non-finite input",
                    o.grad_t.val()
                );
            }
        }
    }
    // A NaN start speed or residual scale.
    let mut s = step();
    s.vc_start = f64::NAN;
    assert_eq!(
        tdc(&k, &s, &face()).map(|o| o.v_c.val()),
        Err(TdcError::NonFinite)
    );
    let mut s = step();
    s.scale = f64::NAN;
    assert_eq!(
        tdc(&k, &s, &face()).map(|o| o.v_c.val()),
        Err(TdcError::NonFinite)
    );
}
