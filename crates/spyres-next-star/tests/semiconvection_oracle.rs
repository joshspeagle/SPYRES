// SPDX-License-Identifier: GPL-3.0-or-later
//! Semiconvection and thermohaline mixing under the Ledoux criterion
//! against the frozen engine (`#2225`, P3a).
//!
//! MESA's `Get_results` calls `set_semiconvection` at a face that is
//! Schwarzschild-unstable and Ledoux-stable, and `set_thermohaline` at a
//! face that is not convective and has a negative composition term
//! (`star/private/turb_support.f90:397-419`), then drops mixing below
//! `remove_small_D_limit` (`:421-429`). The frozen `spyres-turb` routines
//! reproduce `turb/private/semiconvection.f90` and `thermohaline.f90` bit
//! for bit. Here [`mlt_criterion`] and the frozen routines run on the same
//! face values (the radiative gradient and scale height of this crate's
//! kernel, MESA's `Pr = crad T^4 / 3`, `beta = (P - Pr) / P` with
//! `auto_diff`'s division, `Lambda = alpha H_P`, `grad_L = grad_ad + B`),
//! over both semiconvection options,
//! efficiencies below, at and above 1 (Langer's `min(1, alpha)`), and
//! thermohaline coefficients; `D`, `grad_T`, `v_c` and the class must agree
//! in every bit, including the faces whose `D` falls below the limit.

use spyres_const::{MixingType, CLIGHT, CRAD, STANDARD_CGRAV};
use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
use spyres_next_star::mlt::{
    mlt_criterion, Convection, Criterion, FaceIn, FaceOut, LedouxMlt, MixClass,
    Semiconvection,
};
use spyres_turb::semiconvection::{
    set_semiconvection, SemiconvectionInputs, SemiconvectionOption,
    SemiconvectionParams,
};
use spyres_turb::thermohaline::{
    set_thermohaline, DrivingSpecies, ThermohalineInputs, ThermohalineOption,
    ThermohalineParams,
};

type P = Plain<Exact>;

const ALPHA: f64 = 1.8;
const LIMIT: f64 = 1e-6;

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

fn conv(led: LedouxMlt) -> Convection {
    Convection {
        alpha: ALPHA,
        criterion: Criterion::Ledoux(led),
        schwarzschild_small_d_limit: None,
        henyey_y: spyres_next_star::mlt::HENYEY_Y,
        henyey_nu: spyres_next_star::mlt::HENYEY_NU,
        option: spyres_next_star::mlt::MltOption::Henyey,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    }
}

/// `[D, grad_T, v_c]` bits of this crate's result.
fn ours(o: &FaceOut<P>) -> [u64; 3] {
    [o.d_mix, o.grad_t, o.v_c].map(|v| v.val().to_bits())
}

/// The frozen result after `Get_results`' small-D removal, as
/// `([D, grad_T, v_c] bits, class)`.
fn frozen_after_limit(
    d: f64,
    grad_t: f64,
    conv_vel: f64,
    kind: MixingType,
    gradr: f64,
) -> ([u64; 3], MixClass) {
    if d < LIMIT || !d.is_finite() {
        return (
            [0.0_f64.to_bits(), gradr.to_bits(), 0.0_f64.to_bits()],
            MixClass::None,
        );
    }
    let class = match kind {
        MixingType::SemiconvectiveMixing => MixClass::Semiconvective,
        MixingType::ThermohalineMixing => MixClass::Thermohaline,
        other => panic!("unexpected frozen class {other:?}"),
    };
    ([d.to_bits(), grad_t.to_bits(), conv_vel.to_bits()], class)
}

#[test]
fn semiconvection_matches_the_frozen_routine_bit_for_bit() {
    let mut kept = [0_usize; 2];
    let mut removed = 0;
    for option in [Semiconvection::GradTIsGradr, Semiconvection::Langer85] {
        for alpha_sc in [1e-30, 1e-9, 0.01, 0.1, 1.0, 3.0] {
            for (t, rho, kap) in
                [(2e7, 30.0, 0.5), (5e6, 2.0, 3.0), (1e8, 1e3, 0.2)]
            {
                for (gr, glc) in
                    [(0.41, 0.05), (0.45, 0.06), (0.55, 0.2), (0.4001, 1e-3)]
                {
                    let f = face(t, rho, kap, gr);
                    let led = LedouxMlt {
                        alpha_semiconvection: alpha_sc,
                        semiconvection: option,
                        thermohaline_coeff: 0.0,
                        thermohaline: spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
                        remove_small_d_limit: LIMIT,
                    };
                    let (o, class) = mlt_criterion(&f, &conv(led), glc);
                    let gradr = o.grad_rad.val();
                    assert!(
                        gradr > 0.4 && gradr < 0.4 + glc,
                        "not semiconvective"
                    );
                    let (tv, pv) = (t, f.p.val());
                    // As the frozen `get_results` forms them: `auto_diff`
                    // divides as `x * (1 / y)`.
                    let pr = (1.0 / 3.0) * (spyres_math::pow4(tv) * CRAD);
                    let params = SemiconvectionParams {
                        option: match option {
                            Semiconvection::GradTIsGradr => {
                                SemiconvectionOption::Langer85GradTIsGradr
                            }
                            Semiconvection::Langer85 => {
                                SemiconvectionOption::Langer85
                            }
                        },
                        alpha_semiconvection: alpha_sc,
                        cgrav: STANDARD_CGRAV,
                        gradl_composition_term: glc,
                        m: f.m,
                    };
                    let inp = SemiconvectionInputs {
                        l: f.lum.val(),
                        lambda: ALPHA * o.h_p.val(),
                        t: tv,
                        p: pv,
                        pr,
                        beta: (pv - pr) * (1.0 / pv),
                        opacity: kap,
                        rho,
                        cp: f.cp.val(),
                        gradr,
                        grada: 0.4,
                        gradl: 0.4 + glc,
                    };
                    let z = set_semiconvection(&params, &inp).expect("frozen");
                    let (want, want_class) = frozen_after_limit(
                        z.d,
                        z.grad_t,
                        z.conv_vel,
                        z.mixing_type,
                        gradr,
                    );
                    let tag = format!("{option:?} alpha_sc {alpha_sc} T {t} gradr {gr} B {glc}");
                    assert_eq!(ours(&o), want, "{tag}");
                    assert_eq!(class, want_class, "{tag}");
                    match class {
                        MixClass::None => removed += 1,
                        _ => {
                            kept[usize::from(
                                option == Semiconvection::Langer85,
                            )] += 1;
                        }
                    }
                }
            }
        }
    }
    // Both options mixed on many faces, and the small-D removal acted.
    assert!(kept[0] >= 20 && kept[1] >= 20, "kept {kept:?}");
    assert!(removed >= 3, "removed {removed}");
}

#[test]
fn thermohaline_matches_the_frozen_routine_bit_for_bit() {
    let mut kept = 0;
    let mut removed = 0;
    for coeff in [0.0, 1.0, 2.0, 666.0] {
        for (t, rho, kap) in [(2e7, 30.0, 0.5), (5e6, 2.0, 3.0)] {
            // Ledoux-stable: grad_rad < grad_ad + B.
            for (gr, glc) in [(0.3, -1e-4), (0.37, -0.02), (0.1, -1e-9)] {
                let f = face(t, rho, kap, gr);
                let led = LedouxMlt {
                    alpha_semiconvection: 0.0,
                    semiconvection: Semiconvection::GradTIsGradr,
                    thermohaline_coeff: coeff,
                    thermohaline:
                        spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
                    remove_small_d_limit: LIMIT,
                };
                let (o, class) = mlt_criterion(&f, &conv(led), glc);
                let gradr = o.grad_rad.val();
                assert!(gradr < 0.4 + glc, "not Ledoux-stable");
                let params = ThermohalineParams {
                    option: ThermohalineOption::Kippenhahn,
                    gradl_composition_term: glc,
                    xh1: 0.7,
                    thermohaline_coeff: coeff,
                    species: DrivingSpecies::new(2.0, 3.0),
                };
                let inp = ThermohalineInputs {
                    lambda: ALPHA * o.h_p.val(),
                    grada: 0.4,
                    gradr,
                    t,
                    opacity: kap,
                    rho,
                    cp: f.cp.val(),
                };
                let z = set_thermohaline(&params, &inp).expect("frozen");
                let (want, want_class) = frozen_after_limit(
                    z.d,
                    z.grad_t,
                    z.conv_vel,
                    z.mixing_type,
                    gradr,
                );
                let tag = format!("coeff {coeff} T {t} gradr {gr} B {glc}");
                assert_eq!(ours(&o), want, "{tag}");
                assert_eq!(class, want_class, "{tag}");
                if class == MixClass::None {
                    removed += 1;
                } else {
                    kept += 1;
                }
            }
        }
    }
    assert!(kept >= 10 && removed >= 6, "kept {kept}, removed {removed}");
    // The constants of both sides are the same numbers.
    assert_eq!(A_RAD.to_bits(), CRAD.to_bits());
    assert_eq!(C_LIGHT.to_bits(), CLIGHT.to_bits());
    assert_eq!(G.to_bits(), STANDARD_CGRAV.to_bits());
}

/// Number of independent face variables in [`semiconvective_partials_match_finite_differences`].
const NV: usize = 8;

type D = spyres_next_star::dual::Dual<Exact, NV>;

/// The face of [`face`] with its eight inputs (`T`, `rho`, `P`, `kappa`,
/// `Cp`, `grad_ad`, `L`, `r`) as `x`, carried by `R`.
fn face_of<R: Real>(x: &[f64; NV], var: impl Fn(f64, usize) -> R) -> FaceIn<R> {
    FaceIn {
        t: var(x[0], 0),
        rho: var(x[1], 1),
        p: var(x[2], 2),
        kap: var(x[3], 3),
        cp: var(x[4], 4),
        grad_ad: var(x[5], 5),
        chi_rho: R::cst(1.0),
        chi_t: R::cst(1.0),
        m: 3e33,
        r: var(x[7], 7),
        lum: var(x[6], 6),
        gradr_factor: R::cst(1.0),
        starspot: None,
        thermo: None,
        cgrav: spyres_next_star::consts::G,
    }
}

#[test]
fn semiconvective_partials_match_finite_differences() {
    // Our duals against central differences of our own values (MESA's
    // partials are not compared): at semiconvective faces of both options,
    // `D`, `grad_T` and `v_c` with respect to each face input. A relative
    // step `h = 1e-6` keeps the truncation error near `h^2` and the
    // rounding error near `1e-16 / h`; the bound `1e-7` of the largest
    // partial times the input sits between those and the size of a wrong
    // partial.
    let mut checked = 0;
    for option in [Semiconvection::GradTIsGradr, Semiconvection::Langer85] {
        for alpha_sc in [0.01, 0.5, 3.0] {
            for (t, rho, kap, gr, glc) in
                [(2e7, 30.0, 0.5, 0.45, 0.06), (5e6, 2.0, 3.0, 0.55, 0.2)]
            {
                let f0 = face(t, rho, kap, gr);
                let x = [t, rho, f0.p.val(), kap, 3e8, 0.4, f0.lum.val(), 1e11];
                let led = LedouxMlt {
                    alpha_semiconvection: alpha_sc,
                    semiconvection: option,
                    thermohaline_coeff: 0.0,
                    thermohaline:
                        spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
                    remove_small_d_limit: LIMIT,
                };
                let c = conv(led);
                let (od, class) =
                    mlt_criterion(&face_of::<D>(&x, D::var), &c, glc);
                assert_eq!(class, MixClass::Semiconvective);
                let duals = [od.d_mix, od.grad_t, od.v_c];
                let value = |x: &[f64; NV]| -> [f64; 3] {
                    let (o, cl) = mlt_criterion(
                        &face_of::<P>(x, |v, _| P::new(v)),
                        &c,
                        glc,
                    );
                    assert_eq!(cl, MixClass::Semiconvective, "branch moved");
                    [o.d_mix.val(), o.grad_t.val(), o.v_c.val()]
                };
                for (q, dual) in duals.iter().enumerate() {
                    let scale = (0..NV)
                        .map(|i| (dual.d[i] * x[i]).abs())
                        .fold(0.0, f64::max);
                    for i in 0..NV {
                        let h = 1e-6 * x[i];
                        let (mut xp, mut xm) = (x, x);
                        xp[i] += h;
                        xm[i] -= h;
                        let fd = (value(&xp)[q] - value(&xm)[q]) / (2.0 * h);
                        let err = (fd - dual.d[i]).abs() * x[i].abs();
                        assert!(
                            err <= 1e-7 * scale,
                            "{option:?} alpha_sc {alpha_sc} T {t}: output {q} \
                             input {i}: dual {:e} fd {fd:e}",
                            dual.d[i]
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 2 * 3 * 2 * 3 * NV);
}
