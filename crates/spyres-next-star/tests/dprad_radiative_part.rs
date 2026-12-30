// SPDX-License-Identifier: GPL-3.0-or-later
//! The radiative part of `L` in the `dPrad/dm` temperature row,
//! `L_rad = K grad_T` with `K = L / grad_rad` formed without `L`
//! ([`spyres_next_star::mlt::radiative_l_per_gradient`]), against MESA's
//! `L gradT / gradr` (`star/private/hydro_temperature.f90:83-90`) where
//! `gradr > 0`, and where MESA's form jumps: `L < 0` and `L` through 0.

#![forbid(unsafe_code)]

use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::mlt::{
    mlt_criterion_with, radiative_l_per_gradient, Convection, Criterion,
    FaceIn, FaceOut, MixClass, MltOption, StarspotFace, ZetaForm, HENYEY_NU,
    HENYEY_Y,
};
use spyres_next_star::tdc::{tdc, TdcControls, TdcKernel, TdcStep};

/// Slots: ln T, ln rho, ln P, ln r, ln kap, L.
type D = Dual<Exact, 6>;
const L_SLOT: usize = 5;

/// A face of a contracting carbon-oxygen core (CGS), near a contracting-core
/// step where convection coasts through `L < 0`, with luminosity `lum`.
fn face(lum: f64, factor: f64, spot: Option<StarspotFace>) -> FaceIn<D> {
    let v = |x: f64, i: usize| D::var(x.ln(), i).exp();
    FaceIn {
        t: v(6.0e8, 0),
        rho: v(3.27e3, 1),
        p: v(4.2e20, 2),
        kap: v(0.13, 4),
        cp: D::cst(1.2e10),
        grad_ad: D::cst(0.2514),
        chi_rho: D::cst(0.22),
        chi_t: D::cst(3.3),
        m: 1.0e35,
        r: v(1.5e10, 3),
        lum: D::var(lum, L_SLOT),
        gradr_factor: D::cst(factor),
        starspot: spot,
        thermo: None,
        cgrav: 6.6743e-8,
    }
}

/// TDC over 0.15 s from a speed of 7.8e4 cm/s.
fn convection(f: &FaceIn<D>) -> (FaceOut<D>, MixClass) {
    let conv = Convection {
        alpha: 1.5,
        criterion: Criterion::Schwarzschild,
        schwarzschild_small_d_limit: Some(1e-6),
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option: MltOption::Tdc(TdcControls::mesa(1.5)),
        zeta_form: ZetaForm::Identity,
    };
    let step = TdcStep {
        dt: 0.15,
        vc_start: 7.8e4,
        scale: 2.5e40,
        max_conv_vel: 1e99,
        prefer_rad: false,
    };
    let kernel: TdcKernel<D> = tdc::<D>;
    mlt_criterion_with(f, &conv, 0.0, Some((&step, kernel))).expect("TDC")
}

fn l_rad(f: &FaceIn<D>, o: &FaceOut<D>) -> D {
    radiative_l_per_gradient(f) * o.grad_t
}

#[test]
fn equals_mesas_form_to_1e_13_where_gradr_is_positive() {
    let spot = StarspotFace {
        fspot: 0.3,
        pb_i: 1.0e19,
    };
    for lum in [3.0e40, 1.0e42, 8.0e44, 1.0e48] {
        for (factor, s) in [(1.0, None), (0.97, None), (1.0, Some(spot))] {
            let f = face(lum, factor, s);
            let (o, _) = convection(&f);
            assert!(o.grad_rad.val() > 0.0);
            let (new, mesa) = (l_rad(&f, &o), f.lum * o.grad_t / o.grad_rad);
            let near = |a: f64, b: f64, scale: f64, what: &str| {
                assert!(
                    (a - b).abs() <= 1e-13 * scale,
                    "L {lum:e} {what}: {a:e} against {b:e}"
                );
            };
            near(new.val(), mesa.val(), mesa.val().abs(), "value");
            for i in 0..6 {
                // MESA's form cancels `1/L` between `L` and `gradr`: its
                // partials carry the rounding of the terms that cancel.
                let scale = if i == L_SLOT {
                    (o.grad_t.val() / o.grad_rad.val()).abs()
                } else {
                    mesa.val().abs()
                };
                near(new.d[i], mesa.d[i], scale.max(mesa.d[i].abs()), "slope");
            }
        }
    }
}

#[test]
fn stays_the_radiative_part_where_l_is_negative() {
    let f = face(-1.3e45, 1.0, None);
    let (o, class) = convection(&f);
    // The convection coasts: convective, `gradr < 0`, `gradT` near
    // `grad_ad`. MESA's row takes the whole of `L` here.
    assert_eq!(class, MixClass::Convective);
    assert!(o.grad_rad.val() < 0.0);
    let got = l_rad(&f, &o);
    // K from its closed form.
    let (a, c) = (7.565_733_250_280_007e-15, 2.997_924_58e10);
    let k = 16.0
        * spyres_next_star::consts::PI
        * a
        * c
        * f.cgrav
        * f.m
        * f.t.val().powi(4)
        / (3.0 * f.kap.val() * f.p.val());
    let want = k * o.grad_t.val();
    assert!(want > 0.0);
    assert!(
        (got.val() - want).abs() <= 1e-9 * want,
        "{} {want}",
        got.val()
    );
}

#[test]
fn has_no_jump_where_l_goes_through_zero() {
    let at = |lum: f64| {
        let f = face(lum, 1.0, None);
        let (o, class) = convection(&f);
        assert_eq!(class, MixClass::Convective, "L {lum:e}");
        l_rad(&f, &o)
    };
    let zero = at(0.0);
    assert!(zero.val().is_finite() && zero.d.iter().all(|d| d.is_finite()));
    for eps in [1e-30, 1e20, 1e30, 1e36] {
        for lum in [-eps, eps] {
            let l = at(lum);
            // At most the whole of the change of `L`, and rounding.
            let bound = eps.abs() + 1e-13 * zero.val();
            assert!((l.val() - zero.val()).abs() <= bound, "L {lum:e}");
        }
    }
}
