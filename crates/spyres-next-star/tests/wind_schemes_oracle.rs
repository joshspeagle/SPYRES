// SPDX-License-Identifier: GPL-3.0-or-later
//! `run::wind_mass_rate` with every wind scheme the intake honours
//! (`#2225`, the 12M keys, patch B) against the frozen
//! `spyres_star::winds::winds::do_set_mdot`, bit for bit.
//!
//! Each point is a made-up surface and centre (`L`, `Teff`, `M`, surface
//! `X`, `Y`, centre `h1`, `he4`, `T_center`, `Zbase`) chosen to reach one
//! branch: each scheme on its own, every branch of `Dutch` (low-T with
//! each of its three schemes and an unknown name, the 1.0e4 to 1.1e4 K
//! transition, Vink above it, Nugis and Lamers below surface `X = 0.4`,
//! zero factor), the Vink bistability sides, the hot/cool blend, the RGB
//! and AGB choice, and both `T_center` gates.
//!
//! The frozen engine is given the photosphere the engine's join forms
//! from the state: with `tau_factor >= 1` MESA's photosphere is the outer
//! face (`star_utils.f90:1149-1151`), `L = max(1, L(1))` and `Teff` its
//! black-body temperature at `r(1)`.
//!
//! The comparison is exact: the engine's own join and kernels
//! (`run::wind_mass_rate_with`, generic over the math policy) run under
//! [`FrozenMath`], a test-side policy that takes the frozen engine's
//! (CRMATH's) functions: `log10_rz` for `log10`, `exp_rd(x ln 10)` for
//! `10^x`, and its `exp`, `log` and `pow`. The engine itself runs under
//! [`Exact`] (round to nearest); its difference from the frozen engine is
//! printed, not judged.

use spyres_chem::NuclideCatalog;
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_micro::consts::{
    BOLTZ_SIGMA, FOUR_PI, LSUN, MSUN, RSUN, STANDARD_CGRAV,
};
use spyres_next_num::{Arithmetic, Exact, MathPolicy};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::run::wind_mass_rate_with;
use spyres_next_star::species::Species;
use spyres_next_star::winds::{DutchLowTScheme, WindControls, WindScheme};
use spyres_star::winds::winds as ref_winds;
use spyres_star::{StarControls, StarJobControls, StarModel};

/// The frozen engine's elementary functions (`spyres_math`, CRMATH's
/// rounding) as a math policy, for the exact comparison.
#[derive(Debug, Clone, Copy, Default)]
struct FrozenMath;

impl MathPolicy for FrozenMath {
    const ARITHMETIC: Arithmetic = Arithmetic::Exact;
    fn exp(x: f64) -> f64 {
        spyres_math::exp(x)
    }
    fn ln(x: f64) -> f64 {
        spyres_math::log(x)
    }
    fn log10(x: f64) -> f64 {
        spyres_math::log10(x)
    }
    fn pow(x: f64, y: f64) -> f64 {
        spyres_math::pow(x, y)
    }
    fn exp10(x: f64) -> f64 {
        spyres_math::exp10(x)
    }
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

/// One made-up star.
#[derive(Clone, Copy)]
struct Point {
    m_msun: f64,
    l_lsun: f64,
    teff: f64,
    surf_h1: f64,
    surf_he4: f64,
    center_h1: f64,
    center_he4: f64,
    t_center: f64,
    zbase: f64,
}

const P: Point = Point {
    m_msun: 20.0,
    l_lsun: 1.0e5,
    teff: 3.0e4,
    surf_h1: 0.70,
    surf_he4: 0.28,
    center_h1: 0.3,
    center_he4: 0.68,
    t_center: 4.0e7,
    zbase: 0.02,
};

fn state(p: Point) -> (State, Species) {
    let species = Species::of_net_name("basic.net").unwrap();
    let h1 = species.index("h1").unwrap();
    let he4 = species.index("he4").unwrap();
    let c12 = species.index("c12").unwrap();
    let mut x = SpeciesMajor::zeros(species.n(), 2);
    x.set(h1, 0, p.surf_h1);
    x.set(he4, 0, p.surf_he4);
    x.set(c12, 0, 1.0 - p.surf_h1 - p.surf_he4);
    x.set(h1, 1, p.center_h1);
    x.set(he4, 1, p.center_he4);
    x.set(c12, 1, 1.0 - p.center_h1 - p.center_he4);
    let l = p.l_lsun * LSUN;
    let r = (l / (FOUR_PI * BOLTZ_SIGMA * p.teff.powi(4))).sqrt();
    let m = p.m_msun * MSUN;
    let s = State {
        ln_rho: vec![-12.0, 2.0],
        ln_t: vec![p.teff.ln(), p.t_center.ln()],
        ln_r: vec![r.ln(), (0.1 * r).ln()],
        lum: vec![l, 0.5 * l],
        x,
        dm: vec![0.5 * m, 0.5 * m],
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        dt: 1.0e10,
        age: 1.0e14,
        model_number: 1,
        vel: None,
        u: None,
        j_rot: None,
        fields: Vec::new(),
    };
    (s, species)
}

fn mesa_name(s: WindScheme) -> &'static str {
    match s {
        WindScheme::None => "",
        WindScheme::Reimers => "Reimers",
        WindScheme::Blocker => "Blocker",
        WindScheme::Vink => "Vink",
        WindScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        WindScheme::DeJager => "de Jager",
        WindScheme::VanLoon => "van Loon",
        WindScheme::Bjorklund => "Bjorklund",
        WindScheme::Dutch => "Dutch",
        WindScheme::Other => "other",
    }
}

fn low_t_name(s: DutchLowTScheme) -> &'static str {
    match s {
        DutchLowTScheme::DeJager => "de Jager",
        DutchLowTScheme::VanLoon => "van Loon",
        DutchLowTScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        DutchLowTScheme::Unknown => "Kudritzki",
    }
}

/// The frozen `do_set_mdot` at `p`, given the `L`, `Teff`, `M` and
/// `T_center` the engine's join forms from `s`.
fn frozen<P: MathPolicy>(w: &WindControls, p: Point, s: &State) -> f64 {
    let mut sc = StarControls::default();
    mesa_name(w.cool_wind_rgb_scheme).clone_into(&mut sc.cool_wind_rgb_scheme);
    mesa_name(w.cool_wind_agb_scheme).clone_into(&mut sc.cool_wind_agb_scheme);
    mesa_name(w.hot_wind_scheme).clone_into(&mut sc.mix_wind.hot_wind_scheme);
    low_t_name(w.dutch_wind_lowt_scheme)
        .clone_into(&mut sc.mix_wind.dutch_wind_lowt_scheme);
    sc.cool_wind_full_on_t = w.cool_wind_full_on_t;
    sc.hot_wind_full_on_t = w.hot_wind_full_on_t;
    sc.mix_wind.rgb_to_agb_wind_switch = w.rgb_to_agb_wind_switch;
    sc.reimers_scaling_factor = w.reimers_scaling_factor;
    sc.blocker_scaling_factor = w.blocker_scaling_factor;
    sc.vink_scaling_factor = w.vink_scaling_factor;
    sc.dutch_scaling_factor = w.dutch_scaling_factor;
    sc.mix_wind.de_jager_scaling_factor = w.de_jager_scaling_factor;
    sc.mix_wind.van_loon_scaling_factor = w.van_loon_scaling_factor;
    sc.mix_wind.nieuwenhuijzen_scaling_factor = w.nieuwenhuijzen_scaling_factor;
    sc.mix_wind.bjorklund_scaling_factor = w.bjorklund_scaling_factor;
    sc.mix_wind.max_t_center_for_any_mass_loss =
        w.max_t_center_for_any_mass_loss;
    sc.mix_wind.max_t_center_for_full_mass_loss =
        w.max_t_center_for_full_mass_loss;
    sc.rotation_flag = false;
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![
        cat.get_nuclide_index("h1").unwrap(),
        cat.get_nuclide_index("he4").unwrap(),
    ];
    let mut fm = StarModel::new(2, chem_id, StarJobControls::default(), sc);
    // What the join forms from the state (`run::wind_mass_rate`).
    let r = P::exp(s.ln_r[0]);
    let l = s.lum[0].max(1.0);
    let teff = P::pow(
        l / (FOUR_PI * r * r * spyres_next_star::consts::SIGMA_SB),
        0.25,
    );
    let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    fm.mstar = m;
    fm.teff = teff;
    fm.cgrav.fill(STANDARD_CGRAV);
    fm.dt = s.dt;
    fm.override_kap_config_with("test", "wind schemes oracle", |k| {
        k.zbase = p.zbase;
    })
    .unwrap();
    fm.photosphere = Some(spyres_star::io::report::PhotosphereInfo {
        r_cm: r,
        l_erg: l,
        r_rsun: r / RSUN,
        m_msun: m / MSUN,
        v_cm_s: 0.0,
        l_lsun: l / LSUN,
        t_phot: teff,
        black_body_t: teff,
        csound: 0.0,
        opacity: 0.0,
        logg: 0.0,
        column_density: None,
        cell_k_1based: 1,
    });
    fm.aux.step_hist.prev_ledd = Some(f64::INFINITY);
    fm.aux.step_hist.starting_t_center = Some(P::exp(s.ln_t[1]));
    fm.aux.step_hist.report_star_mass = m / MSUN;
    fm.aux.step_hist.he_core_mass = 0.0;
    fm.aux.step_hist.co_core_mass = 0.0;
    fm.cell_xa_mut(0)[0] = p.surf_h1;
    fm.cell_xa_mut(0)[1] = p.surf_he4;
    fm.cell_xa_mut(1)[0] = p.center_h1;
    fm.cell_xa_mut(1)[1] = p.center_he4;
    ref_winds::do_set_mdot(&mut fm).unwrap()
}

/// The engine's wind under `P` and the frozen wind given the inputs the
/// join forms under `P`.
fn engine<P: MathPolicy>(w: &WindControls, p: Point) -> (f64, f64) {
    let mut cfg = StarConfig::new("basic.net", p.zbase, p.m_msun);
    cfg.zbase = p.zbase;
    cfg.winds = w.clone();
    let (s, species) = state(p);
    let got = wind_mass_rate_with::<P>(&cfg, &s, &species, None, None)
        .unwrap()
        .map_or(0.0, |r| r.mdot);
    (got, frozen::<P>(w, p, &s))
}

fn hot(s: WindScheme) -> WindControls {
    WindControls {
        hot_wind_scheme: s,
        vink_scaling_factor: 1.0,
        de_jager_scaling_factor: 0.8,
        van_loon_scaling_factor: 0.7,
        nieuwenhuijzen_scaling_factor: 0.9,
        bjorklund_scaling_factor: 1.1,
        dutch_scaling_factor: 0.4,
        ..WindControls::default()
    }
}

/// Every point, labelled; the engine's mass rate must equal the frozen
/// one bit for bit and be non-zero where a wind is expected.
#[allow(clippy::too_many_lines)]
fn points() -> Vec<(&'static str, WindControls, Point, bool)> {
    let cool_p = Point {
        m_msun: 12.0,
        l_lsun: 8.0e4,
        teff: 4.0e3,
        ..P
    };
    let dutch_all = WindControls {
        cool_wind_rgb_scheme: WindScheme::Dutch,
        cool_wind_agb_scheme: WindScheme::Dutch,
        ..hot(WindScheme::Dutch)
    };
    let mut v = vec![
        ("Vink hot side", hot(WindScheme::Vink), P, true),
        (
            "Vink cool side of the jump",
            hot(WindScheme::Vink),
            Point { teff: 1.5e4, ..P },
            true,
        ),
        (
            "Vink at the jump",
            hot(WindScheme::Vink),
            Point { teff: 2.5e4, ..P },
            true,
        ),
        ("de Jager", hot(WindScheme::DeJager), P, true),
        ("van Loon", hot(WindScheme::VanLoon), P, true),
        ("Nieuwenhuijzen", hot(WindScheme::Nieuwenhuijzen), P, true),
        ("Bjorklund", hot(WindScheme::Bjorklund), P, true),
        ("Dutch high T, Vink", hot(WindScheme::Dutch), P, true),
        (
            "Dutch high T, Nugis and Lamers",
            hot(WindScheme::Dutch),
            Point {
                surf_h1: 0.3,
                surf_he4: 0.68,
                ..P
            },
            true,
        ),
        (
            "Dutch transition",
            hot(WindScheme::Dutch),
            Point { teff: 1.05e4, ..P },
            true,
        ),
        (
            "Dutch zero factor",
            WindControls {
                dutch_scaling_factor: 0.0,
                ..dutch_all.clone()
            },
            P,
            false,
        ),
        (
            "Zbase below zero: Z from the surface",
            hot(WindScheme::Dutch),
            Point {
                surf_h1: 0.3,
                surf_he4: 0.68,
                zbase: -1.0,
                ..P
            },
            true,
        ),
    ];
    for low in [
        DutchLowTScheme::DeJager,
        DutchLowTScheme::VanLoon,
        DutchLowTScheme::Nieuwenhuijzen,
        DutchLowTScheme::Unknown,
    ] {
        v.push((
            match low {
                DutchLowTScheme::DeJager => "Dutch low T, de Jager",
                DutchLowTScheme::VanLoon => "Dutch low T, van Loon",
                DutchLowTScheme::Nieuwenhuijzen => {
                    "Dutch low T, Nieuwenhuijzen"
                }
                DutchLowTScheme::Unknown => "Dutch low T, unknown name",
            },
            WindControls {
                dutch_wind_lowt_scheme: low,
                ..dutch_all.clone()
            },
            cool_p,
            low != DutchLowTScheme::Unknown,
        ));
    }
    let blend = WindControls {
        cool_wind_rgb_scheme: WindScheme::Reimers,
        cool_wind_agb_scheme: WindScheme::Blocker,
        reimers_scaling_factor: 0.5,
        blocker_scaling_factor: 0.1,
        ..hot(WindScheme::Dutch)
    };
    v.push((
        "hot Dutch and cool Reimers blend",
        blend.clone(),
        Point { teff: 1.0e4, ..P },
        true,
    ));
    v.push((
        "cool Blocker on the AGB",
        blend.clone(),
        Point {
            center_h1: 0.0,
            center_he4: 0.0,
            ..cool_p
        },
        true,
    ));
    v.push((
        "cool Reimers on the RGB",
        blend.clone(),
        Point {
            center_h1: 0.0,
            center_he4: 0.5,
            ..cool_p
        },
        true,
    ));
    let gated = WindControls {
        max_t_center_for_any_mass_loss: 1.1e9,
        max_t_center_for_full_mass_loss: 1.0e9,
        ..dutch_all
    };
    for (label, tc, on) in [
        ("T_center below the full gate", 9.0e8, true),
        ("T_center between the gates", 1.05e9, true),
        ("T_center above the any gate", 1.2e9, false),
    ] {
        v.push((
            label,
            gated.clone(),
            Point {
                t_center: tc,
                center_h1: 0.0,
                center_he4: 0.0,
                ..P
            },
            on,
        ));
    }
    v
}

#[test]
fn every_honoured_wind_scheme_and_gate_matches_the_frozen_set_mdot_bit_for_bit()
{
    let mut bad = Vec::new();
    let mut worst = (0.0_f64, "");
    for (label, w, p, on) in points() {
        let (got, want) = engine::<FrozenMath>(&w, p);
        assert_eq!(on, got != 0.0, "{label}: wind on = {}", got != 0.0);
        // The engine reports no rate as +0, the frozen engine as -0.
        let same =
            got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0);
        if !same {
            bad.push(format!("{label}: engine {got:e} frozen {want:e}"));
        }
        // The engine's own policy: printed, not judged.
        let (ex, fz) = engine::<Exact>(&w, p);
        let rel = if fz == 0.0 {
            ex.abs()
        } else {
            (ex - fz).abs() / fz.abs()
        };
        eprintln!("{label}: Exact against frozen, rel {rel:.2e}");
        if rel > worst.0 {
            worst = (rel, label);
        }
    }
    eprintln!(
        "largest Exact against frozen: {:.2e} ({})",
        worst.0, worst.1
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// 12M and 20M run with `Dutch_scaling_factor = 0` in all three slots,
/// the de Jager low-T scheme and the T_center gates at 1.1e9 and 1e9 K:
/// MESA skips the kernels (`winds.f90:350-351`) and the wind is zero on
/// every branch, in both engines.
#[test]
fn the_core_collapse_setting_dutch_factor_zero_gives_no_wind_on_any_branch() {
    let w = WindControls {
        hot_wind_scheme: WindScheme::Dutch,
        cool_wind_rgb_scheme: WindScheme::Dutch,
        cool_wind_agb_scheme: WindScheme::Dutch,
        dutch_scaling_factor: 0.0,
        dutch_wind_lowt_scheme: DutchLowTScheme::DeJager,
        max_t_center_for_any_mass_loss: 1.1e9,
        max_t_center_for_full_mass_loss: 1.0e9,
        ..WindControls::default()
    };
    let agb = Point {
        center_h1: 0.0,
        center_he4: 0.0,
        ..P
    };
    for (label, p) in [
        ("hot, Vink branch", P),
        (
            "hot, Nugis and Lamers branch",
            Point {
                surf_h1: 0.3,
                surf_he4: 0.68,
                ..P
            },
        ),
        ("Dutch transition", Point { teff: 1.05e4, ..P }),
        ("hot/cool blend", Point { teff: 1.0e4, ..P }),
        ("cool RGB", Point { teff: 4.0e3, ..P }),
        ("cool AGB", Point { teff: 4.0e3, ..agb }),
        (
            "T_center between the gates",
            Point {
                t_center: 1.05e9,
                ..agb
            },
        ),
    ] {
        let (got, want) = engine::<FrozenMath>(&w, p);
        assert!(
            got == 0.0 && want == 0.0,
            "{label}: engine {got:e} frozen {want:e}"
        );
    }
}

/// The super-Eddington wind through the join (`winds.f90:92-102,
/// 637-658`; `adjust_mass.f90:41-48`): it needs `prev_Ledd`; below
/// `L / Ledd_factor` it is zero and accretion stays; above it, it is
/// `factor (L/f - Ledd) / (G M / R1)` and replaces the accretion, with
/// `R1` the black-body radius of `L` and `Teff` the join forms.
#[test]
fn the_super_eddington_wind_needs_prev_ledd_and_replaces_accretion() {
    let (s, species) = state(P);
    let mut cfg = StarConfig::new("basic.net", P.zbase, P.m_msun);
    cfg.zbase = P.zbase;
    cfg.winds = WindControls {
        mass_change: 1e-9,
        super_eddington_scaling_factor: 1.0,
        super_eddington_wind_ledd_factor: 5.0,
        ..WindControls::default()
    };
    assert!(
        wind_mass_rate_with::<Exact>(&cfg, &s, &species, None, None).is_err()
    );
    let l = s.lum[0].max(1.0);
    let acc =
        1e-9 * spyres_next_star::consts::M_SUN / spyres_next_star::consts::YEAR;
    // Ledd above L/5: no wind, the accretion.
    let below =
        wind_mass_rate_with::<Exact>(&cfg, &s, &species, Some(l / 4.0), None)
            .unwrap()
            .unwrap();
    assert_eq!(below.mdot, acc);
    // Ledd below L/5: mass loss at the super-Eddington rate.
    let ledd = l / 10.0;
    let got =
        wind_mass_rate_with::<Exact>(&cfg, &s, &species, Some(ledd), None)
            .unwrap()
            .unwrap()
            .mdot;
    assert!(got < 0.0);
    let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    let r = Exact::exp(s.ln_r[0]);
    let lf =
        (l / spyres_next_star::consts::L_SUN) * spyres_next_star::consts::L_SUN;
    let teff = Exact::pow(
        l / (4.0
            * std::f64::consts::PI
            * r
            * r
            * spyres_next_star::consts::SIGMA_SB),
        0.25,
    );
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
    // The rate is the kernel's at the join's inputs.
    let r1 = (lf
        / (spyres_next_star::consts::PI
            * spyres_next_star::consts::A_RAD
            * spyres_next_star::consts::C_LIGHT
            * teff
            * teff
            * teff
            * teff))
        .sqrt();
    let want = spyres_next_star::winds::eval_super_eddington_wind(
        lf,
        m,
        r1,
        ledd,
        spyres_next_micro::consts::STANDARD_CGRAV,
        1.0,
        5.0,
    );
    assert!(rel(-got, want) < 1e-14, "{got:e} vs {want:e}");
}
