// SPDX-License-Identifier: GPL-3.0-or-later
//! The thermohaline options of Traxler et al. (2011) and Brown et al.
//! (2013) against the frozen engine (`#2225`).
//!
//! MESA's `Get_results` calls `set_thermohaline` at a face that is not
//! convective and has a negative composition term, with the hydrogen
//! fraction of the cell below the face and the species that drives the
//! inversion (`star/private/turb_support.f90:173-174`, `:397-419`), then
//! drops mixing below `remove_small_D_limit` (`:421-429`). Two checks:
//!
//! 1. [`mlt_criterion`] with a face's [`ThermoFace`] against the frozen
//!    `set_thermohaline` on the same face values, over both options, three
//!    driving species, two hydrogen fractions and four coefficients: `D`,
//!    `grad_T`, `v_c` and the class agree in every bit, including faces
//!    whose `D` falls below the limit. A face without its [`ThermoFace`]
//!    is unmixed with the radiative gradient.
//! 2. [`thermo_faces`] against the frozen `set_grads`
//!    (`star/private/hydro_vars.f90:1099-1117`) on the start of
//!    `star/1M_thermohaline` (`1M.mod`, `basic.net`): the driving species
//!    of every face and the hydrogen fraction it reads. `MESA_DIR` names
//!    the test-inputs bundle.

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_const::MixingType;
use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::consts::{A_RAD, C_LIGHT, FOUR_PI, G};
use spyres_next_star::init_mod::{load_mod_file, StartOverrides};
use spyres_next_star::mlt::{
    mlt_criterion, thermo_faces, Convection, Criterion, DrivingSpecies, FaceIn,
    LedouxMlt, MixClass, Semiconvection, ThermoFace, ThermohalineOption,
};
use spyres_next_star::species::Species;
use spyres_star::{StarControls, StarJobControls, StarModel};
use spyres_turb::thermohaline::{
    set_thermohaline, ThermohalineInputs, ThermohalineParams,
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

#[test]
fn traxler_and_brown_options_match_the_frozen_routine_bit_for_bit() {
    let (mut kept, mut removed) = (0, 0);
    for option in [
        ThermohalineOption::TraxlerGaraudStellmach11,
        ThermohalineOption::BrownGaraudStellmach13,
    ] {
        for coeff in [0.0, 1.0, 2.0, 666.0] {
            for species in [
                DrivingSpecies::he3(),
                DrivingSpecies::he4(),
                DrivingSpecies::c12(),
            ] {
                for xh1 in [0.7, 0.0] {
                    for (t, rho, kap) in [(2e7, 30.0, 0.5), (5e6, 2.0, 3.0)] {
                        for (gr, glc) in
                            [(0.3, -1e-4), (0.37, -0.02), (0.1, -1e-9)]
                        {
                            let th = ThermoFace { xh1, species };
                            let f = face(t, rho, kap, gr).with_thermo(Some(th));
                            let led = LedouxMlt {
                                alpha_semiconvection: 0.0,
                                semiconvection: Semiconvection::GradTIsGradr,
                                thermohaline_coeff: coeff,
                                thermohaline: option,
                                remove_small_d_limit: LIMIT,
                            };
                            let (o, class) = mlt_criterion(&f, &conv(led), glc);
                            let gradr = o.grad_rad.val();
                            assert!(gradr < 0.4 + glc, "not Ledoux-stable");
                            let z = set_thermohaline(
                                &ThermohalineParams {
                                    option,
                                    gradl_composition_term: glc,
                                    xh1,
                                    thermohaline_coeff: coeff,
                                    species,
                                },
                                &ThermohalineInputs {
                                    lambda: ALPHA * o.h_p.val(),
                                    grada: 0.4,
                                    gradr,
                                    t,
                                    opacity: kap,
                                    rho,
                                    cp: f.cp.val(),
                                },
                            )
                            .expect("frozen");
                            assert_eq!(
                                z.mixing_type,
                                MixingType::ThermohalineMixing
                            );
                            // `remove_small_D_limit` (`turb_support.f90:421-429`).
                            let (want, want_class) =
                                if z.d < LIMIT || !z.d.is_finite() {
                                    ([gradr, 0.0, 0.0], MixClass::None)
                                } else {
                                    (
                                        [z.grad_t, z.conv_vel, z.d],
                                        MixClass::Thermohaline,
                                    )
                                };
                            let got =
                                [o.grad_t.val(), o.v_c.val(), o.d_mix.val()];
                            let tag = format!(
                                "{option:?} coeff {coeff} {species:?} X {xh1} T {t} gradr {gr} B {glc}"
                            );
                            for (a, b) in got.iter().zip(&want) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{tag}: {got:?} against {want:?}"
                                );
                            }
                            assert_eq!(class, want_class, "{tag}");
                            if class == MixClass::None {
                                removed += 1;
                            } else {
                                kept += 1;
                            }
                            // Without the face's composition: unmixed, with
                            // the radiative gradient.
                            let (o, class) = mlt_criterion(
                                &f.with_thermo(None),
                                &conv(led),
                                glc,
                            );
                            assert_eq!(class, MixClass::None, "{tag}");
                            assert_eq!(
                                o.grad_t.val().to_bits(),
                                gradr.to_bits()
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(
        kept >= 50 && removed >= 50,
        "kept {kept}, removed {removed}"
    );
}

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn model_path() -> Option<PathBuf> {
    let p = std::env::var_os("MESA_DIR").map(|d| {
        PathBuf::from(d).join("star/test_suite/1M_thermohaline/1M.mod")
    });
    let p = p.filter(|p| p.is_file());
    if p.is_none() {
        assert!(
            !require_zero_skips(),
            "MESA_DIR unset: set it to the test-inputs bundle, or \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        eprintln!("SKIPPED: MESA_DIR unset");
    }
    p
}

#[test]
fn driving_species_of_the_1m_thermohaline_start_match_the_frozen_set_grads() {
    let Some(path) = model_path() else { return };
    let sp = Species::of_net_name("basic.net").expect("species");
    let loaded =
        load_mod_file(&path, &sp, &StartOverrides::default()).expect("load");
    let nz = loaded.state.n_zones();
    let ns = sp.names().len();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let controls = StarControls {
        calculate_brunt_b: false,
        use_ledoux_criterion: false,
        ..StarControls::default()
    };
    let mut fm =
        StarModel::new(nz, chem_id, StarJobControls::default(), controls);
    for k in 0..nz {
        for j in 0..ns {
            fm.xa[k * ns + j] = loaded.state.x.get(j, k);
        }
    }
    spyres_star::mix::mixing_state::try_set_grads(&mut fm)
        .expect("frozen set_grads");
    let az: Vec<(f64, f64)> =
        sp.a().iter().copied().zip(sp.z().iter().copied()).collect();
    let ours = thermo_faces(&loaded.state.x, &az).expect("thermo_faces");
    let h1 = sp.names().iter().position(|n| n == "h1").expect("h1");
    let mut kinds = std::collections::BTreeSet::new();
    for (k, th) in ours.iter().enumerate() {
        let cid = fm.aux.mixing.dominant_iso_for_thermohaline[k];
        let want = spyres_star::mix::mixing_state::driving_species_for_cid(cid);
        assert_eq!(th.species, want, "face {k}");
        assert_eq!(th.xh1.to_bits(), fm.xa[k * ns + h1].to_bits(), "face {k}");
        kinds.insert(cid);
    }
    // The start has composition gradients, so more than one species
    // drives somewhere.
    assert!(kinds.len() >= 2, "driving species {kinds:?}");
}
