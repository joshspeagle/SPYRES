// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's other local mixing-length options against the frozen engine
//! (`#2225`).
//!
//! `'ML1'`, `'ML2'` and `'Mihalas'` are Henyey's formula with other
//! constants `ff1..ff4` (`turb/private/mlt.f90:86-105`); `'none'` returns
//! the radiative values before any theory, criterion or semiconvection
//! (`star/private/turb_support.f90:283-293`). The frozen `spyres-turb`
//! `set_mlt` reproduces `calc_MLT` bit for bit. This crate's kernel
//! evaluates the same formula in its own order of operations, so the
//! comparison is relative: every option must sit within a factor 2 of
//! Henyey's own distance from the frozen result, measured on the same
//! faces.

use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
use spyres_next_star::mlt::{
    mlt_criterion, Convection, Criterion, FaceIn, LedouxMlt, MixClass,
    MltOption, Semiconvection, HENYEY_NU, HENYEY_Y,
};
use spyres_turb::mlt::{set_mlt, MltInputs, MltOption as Frozen, MltParams};

type P = Plain<Exact>;

const ALPHA: f64 = 1.8;

/// A face at temperature `t` (K) and density `rho` (g cm^-3) with an
/// ideal-gas plus radiation pressure, `grad_ad = 0.4`, and the luminosity
/// that gives `grad_rad`.
fn face(t: f64, rho: f64, kap: f64, grad_rad: f64) -> FaceIn<P> {
    let m = 3e33;
    let p = rho * 1.380_649e-16 * t / (0.6 * 1.660_539e-24)
        + A_RAD * t * t * t * t / 3.0;
    let lum =
        grad_rad * 4.0 * FOUR_PI * A_RAD * C_LIGHT * G * m * t * t * t * t
            / (3.0 * kap * p);
    let c = P::new;
    FaceIn {
        t: c(t),
        rho: c(rho),
        p: c(p),
        kap: c(kap),
        cp: c(3e8),
        grad_ad: c(0.4),
        chi_rho: c(1.0),
        chi_t: c(1.0),
        m,
        r: c(1e11),
        lum: c(lum),
        gradr_factor: c(1.0),
        starspot: None,
        thermo: None,
        cgrav: spyres_next_star::consts::G,
    }
}

fn conv(option: MltOption, criterion: Criterion) -> Convection {
    Convection {
        alpha: ALPHA,
        criterion,
        schwarzschild_small_d_limit: None,
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    }
}

/// Faces from deep and dense (efficient convection) to thin and hot
/// (superadiabatic), each convective under Schwarzschild.
fn faces() -> Vec<FaceIn<P>> {
    let mut v = Vec::new();
    for &(t, rho, kap) in &[
        (1e7, 10.0, 1.0),
        (3e6, 0.1, 5.0),
        (1e5, 1e-6, 50.0),
        (3e4, 1e-8, 1e3),
        (2e5, 1e-9, 0.4),
    ] {
        for &gr in &[0.41, 0.5, 2.0, 30.0] {
            v.push(face(t, rho, kap, gr));
        }
    }
    v
}

/// The largest relative difference of `[grad_T, v_c, D]` between this
/// crate's `option` and the frozen `frozen` over [`faces`].
fn worst(option: MltOption, frozen: Frozen) -> f64 {
    let params = MltParams {
        option: frozen,
        mixing_length_alpha: ALPHA,
        henyey_nu: HENYEY_NU,
        henyey_y: HENYEY_Y,
        max_conv_vel: 1e99,
    };
    let mut worst = 0.0_f64;
    for f in faces() {
        let (o, class) =
            mlt_criterion(&f, &conv(option, Criterion::Schwarzschild), 0.0);
        assert_eq!(class, MixClass::Convective, "{option:?}");
        let g = G * f.m / (f.r.val() * f.r.val());
        let inp = MltInputs {
            chi_t: f.chi_t.val(),
            chi_rho: f.chi_rho.val(),
            cp: f.cp.val(),
            grav: g,
            lambda: ALPHA * o.h_p.val(),
            rho: f.rho.val(),
            p: f.p.val(),
            t: f.t.val(),
            opacity: f.kap.val(),
            gradr: o.grad_rad.val(),
            grada: f.grad_ad.val(),
            gradl: f.grad_ad.val(),
        };
        let r = set_mlt(&params, &inp).unwrap();
        for (a, b) in [
            (o.grad_t.val(), r.grad_t),
            (o.v_c.val(), r.conv_vel),
            (o.d_mix.val(), r.d),
        ] {
            assert!(b > 0.0, "{option:?}: frozen value {b}");
            worst = worst.max(((a - b) / b).abs());
        }
    }
    worst
}

#[test]
fn ml1_ml2_and_mihalas_match_the_frozen_engine_as_closely_as_henyey() {
    let henyey = worst(MltOption::Henyey, Frozen::Henyey);
    // Henyey's own distance from the frozen kernel (6.8e-7 relative,
    // from the faces of least efficient convection, where MESA's closed
    // form for the efficiency cubic loses digits that this crate's form
    // keeps) bounds the others within a factor 2; measured: ML1 6.4e-7,
    // ML2 3.9e-8, Mihalas 2.6e-7. A wrong constant moves the result by
    // order unity ([`ml2_differs_from_henyey_on_the_same_face`]).
    let bound = 2.0 * henyey.max(f64::EPSILON);
    for (ours, frozen) in [
        (MltOption::Ml1, Frozen::Ml1),
        (MltOption::Ml2, Frozen::Ml2),
        (MltOption::Mihalas, Frozen::Mihalas),
    ] {
        let w = worst(ours, frozen);
        assert!(w <= bound, "{ours:?}: {w:e} against Henyey {henyey:e}");
    }
}

#[test]
fn ml2_differs_from_henyey_on_the_same_face() {
    let f = face(1e5, 1e-6, 50.0, 2.0);
    let s = Criterion::Schwarzschild;
    let (h, _) = mlt_criterion(&f, &conv(MltOption::Henyey, s), 0.0);
    let (m, _) = mlt_criterion(&f, &conv(MltOption::Ml2, s), 0.0);
    assert!((h.v_c.val() / m.v_c.val() - 1.0).abs() > 1e-3);
}

#[test]
fn none_gives_the_radiative_gradient_and_no_mixing_even_where_ledoux_would_mix()
{
    let led = LedouxMlt {
        alpha_semiconvection: 0.1,
        semiconvection: Semiconvection::GradTIsGradr,
        thermohaline_coeff: 2.0,
        thermohaline: spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
        remove_small_d_limit: 1e-6,
    };
    for f in faces() {
        for (criterion, glc) in [
            (Criterion::Schwarzschild, 0.0),
            // Semiconvective: Schwarzschild-unstable, Ledoux-stable.
            (Criterion::Ledoux(led), 50.0),
            // Thermohaline: a negative composition term.
            (Criterion::Ledoux(led), -0.01),
        ] {
            let (o, class) =
                mlt_criterion(&f, &conv(MltOption::Radiative, criterion), glc);
            assert_eq!(class, MixClass::None);
            assert_eq!(o.grad_t.val().to_bits(), o.grad_rad.val().to_bits());
            assert_eq!((o.v_c.val(), o.d_mix.val()), (0.0, 0.0));
        }
    }
}
