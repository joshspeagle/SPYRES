// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for the convective boundaries and the overshooting
//! (`#2225`, P3a): this crate's `set_cz_boundary_info`,
//! `locate_convection_boundaries` and `add_overshooting` against the
//! frozen engine's transcriptions of MESA's routines
//! (`star/private/mix_info.f90:428-788`, `star/private/overshoot.f90`,
//! `overshoot_exp.f90`, `overshoot_step.f90`, `overshoot_utils.f90`), on
//! the same face table, bit for bit.
//!
//! The table is a frozen 4 Msun ZAMS model (convective core) with two
//! convective shells added on both sides alike, one in a hydrogen-burning
//! temperature range and one below `burn_h_mix_region_logT`, so that top
//! and bottom boundaries, core and shell zones and burning and
//! non-burning zones all occur. The parameter sets cover both schemes, the
//! zone matchers, a leading `'none'` set, `D0` and `Delta0`, the scale
//! height limited by the zone size or by `overshoot_alpha` or not at all,
//! `min_overshoot_q`, and an overshoot that starts below `overshoot_D_min`
//! so that MESA unmixes the rest of the zone (`overshoot.f90:294-301`).

#![allow(clippy::float_cmp, clippy::too_many_lines, clippy::too_many_arguments)]

mod frozen_table;

use frozen_table::{bits, class_of, table, zams_4m, MesaMath};
use spyres_const::MixingType;
use spyres_next_star::mixinfo::BurnRegions;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::overshoot::{
    add_overshooting, BdyLoc, Overshoot, OvershootSet, Scheme, ZoneLoc,
    ZoneType,
};
use spyres_star::controls::mix_wind::OvershootParamSet;
use spyres_star::StarModel;

/// The frozen 4 Msun ZAMS model with two convective shells added.
fn model() -> StarModel {
    let mut m = zams_4m();
    let nz = m.nz;
    let log_t = |k: usize| m.ln_t[k] / std::f64::consts::LN_10;
    // Shells of 30 faces starting where log T first exceeds 6.9 and 6.2,
    // from the surface in.
    let start = |lt: f64| (0..nz).find(|&k| log_t(k) > lt).expect("shell");
    let shells = [start(6.9), start(6.2)];
    for k0 in shells {
        assert_eq!(m.mixing_type[k0 - 1], MixingType::NoMixing);
        for k in k0..k0 + 30 {
            assert_eq!(m.mixing_type[k], MixingType::NoMixing, "face {k}");
            m.mixing_type[k] = MixingType::ConvectiveMixing;
            m.gradr[k] = m.gradl[k] + 0.05;
            m.d_mix[k] = 1e11;
            m.conv_vel[k] = 2e4;
            m.aux.mixing.cdc[k] = 1e40;
        }
        assert_eq!(m.mixing_type[k0 + 30], MixingType::NoMixing);
    }
    m
}

fn frozen_set(s: &OvershootSet) -> OvershootParamSet {
    let w = |v: &str| v.to_owned();
    OvershootParamSet {
        scheme: w(match s.scheme {
            Scheme::Exponential => "exponential",
            Scheme::Step => "step",
            Scheme::None => "none",
            Scheme::Other => "other",
        }),
        zone_type: w(match s.zone_type {
            ZoneType::BurnH => "burn_H",
            ZoneType::BurnHe => "burn_He",
            ZoneType::BurnZ => "burn_Z",
            ZoneType::Nonburn => "nonburn",
            ZoneType::Any => "any",
        }),
        zone_loc: w(match s.zone_loc {
            ZoneLoc::Core => "core",
            ZoneLoc::Shell => "shell",
            ZoneLoc::Any => "any",
        }),
        bdy_loc: w(match s.bdy_loc {
            BdyLoc::Bottom => "bottom",
            BdyLoc::Top => "top",
            BdyLoc::Any => "any",
        }),
        f: s.f,
        f0: s.f0,
        d0: s.d0,
        delta0: s.delta0,
        mass_full_on: 0.0,
        mass_full_off: 0.0,
    }
}

const fn set(
    scheme: Scheme,
    zone_type: ZoneType,
    zone_loc: ZoneLoc,
    bdy_loc: BdyLoc,
    f: f64,
    f0: f64,
    d0: f64,
    delta0: f64,
) -> OvershootSet {
    OvershootSet {
        scheme,
        zone_type,
        zone_loc,
        bdy_loc,
        f,
        f0,
        d0,
        delta0,
    }
}

fn cases() -> Vec<(&'static str, Overshoot)> {
    use BdyLoc as B;
    use Scheme as S;
    use ZoneLoc as L;
    use ZoneType as T;
    let base = Overshoot::default();
    let with = |sets: Vec<OvershootSet>| Overshoot {
        sets,
        ..base.clone()
    };
    vec![
        (
            "exponential everywhere",
            with(vec![set(
                S::Exponential,
                T::Any,
                L::Any,
                B::Any,
                0.014,
                0.004,
                0.0,
                1.0,
            )]),
        ),
        (
            "step everywhere with D0",
            with(vec![set(
                S::Step,
                T::Any,
                L::Any,
                B::Any,
                0.2,
                0.01,
                1e3,
                0.5,
            )]),
        ),
        (
            "matchers: burn_H core top, nonburn shell bottom, else step",
            with(vec![
                set(
                    S::Exponential,
                    T::BurnH,
                    L::Core,
                    B::Top,
                    0.02,
                    0.005,
                    0.0,
                    1.0,
                ),
                set(
                    S::Exponential,
                    T::Nonburn,
                    L::Shell,
                    B::Bottom,
                    0.05,
                    0.01,
                    0.0,
                    1.0,
                ),
                set(S::Step, T::Any, L::Shell, B::Any, 0.1, 0.02, 0.0, 1.0),
            ]),
        ),
        (
            "'none' first blocks the core",
            with(vec![
                set(S::None, T::Any, L::Core, B::Any, 0.0, 0.0, 0.0, 1.0),
                set(
                    S::Exponential,
                    T::Any,
                    L::Any,
                    B::Any,
                    0.014,
                    0.004,
                    0.0,
                    1.0,
                ),
            ]),
        ),
        (
            "burn_He and burn_Z match nothing",
            with(vec![
                set(
                    S::Exponential,
                    T::BurnHe,
                    L::Any,
                    B::Any,
                    0.014,
                    0.004,
                    0.0,
                    1.0,
                ),
                set(S::Step, T::BurnZ, L::Any, B::Any, 0.2, 0.01, 0.0, 1.0),
            ]),
        ),
        (
            "scale height not limited",
            Overshoot {
                limit_hp_by_zone: false,
                ..with(vec![set(
                    S::Exponential,
                    T::Any,
                    L::Any,
                    B::Any,
                    0.03,
                    0.01,
                    0.0,
                    1.0,
                )])
            },
        ),
        (
            "scale height limited by overshoot_alpha",
            Overshoot {
                overshoot_alpha: 0.5,
                ..with(vec![set(
                    S::Step,
                    T::Any,
                    L::Any,
                    B::Any,
                    0.3,
                    0.05,
                    0.0,
                    1.0,
                )])
            },
        ),
        (
            "min_overshoot_q skips the core",
            Overshoot {
                min_q: 0.5,
                ..with(vec![set(
                    S::Exponential,
                    T::Any,
                    L::Any,
                    B::Any,
                    0.014,
                    0.004,
                    0.0,
                    1.0,
                )])
            },
        ),
        (
            "overshoot_D_min raised",
            Overshoot {
                d_min: 1e6,
                ..with(vec![set(
                    S::Exponential,
                    T::Any,
                    L::Any,
                    B::Any,
                    0.014,
                    0.004,
                    0.0,
                    1.0,
                )])
            },
        ),
        (
            "starts below overshoot_D_min: the rest of the zone unmixed",
            with(vec![set(
                S::Exponential,
                T::Any,
                L::Any,
                B::Any,
                0.05,
                0.2,
                0.0,
                1e-30,
            )]),
        ),
    ]
}

#[test]
fn boundaries_and_overshooting_match_the_frozen_routines_bit_for_bit() {
    let m0 = model();
    let nz = m0.nz;
    let (mut changed_cases, mut unmixed_cases, mut overshoot_faces) = (0, 0, 0);
    for (name, o) in cases() {
        o.check().expect(name);
        let mut fm = m0.clone();
        let sets = o.sets.clone();
        let (d_min, min_q, limit, alpha) =
            (o.d_min, o.min_q, o.limit_hp_by_zone, o.overshoot_alpha);
        fm.override_controls_with("test:overshoot_oracle", "case", |c| {
            for (j, s) in sets.iter().enumerate() {
                c.mix_wind.overshoot_sets[j] = frozen_set(s);
            }
            c.mix_wind.overshoot_d_min = d_min;
            c.mix_wind.min_overshoot_q = min_q;
            c.mix_wind.limit_overshoot_hp_using_size_of_convection_zone = limit;
            c.mix_wind.overshoot_alpha = alpha;
        })
        .expect("controls");
        let burn = BurnRegions {
            z_log_t: fm.controls.mix_wind.burn_z_mix_region_logt,
            he_log_t: fm.controls.mix_wind.burn_he_mix_region_logt,
            h_log_t: fm.controls.mix_wind.burn_h_mix_region_logt,
            max_y_for_z: fm.controls.mix_wind.max_y_for_burn_z_mix_region,
            max_x_for_he: fm.controls.mix_wind.max_x_for_burn_he_mix_region,
        };
        assert_eq!(burn, BurnRegions::default(), "MESA's defaults");
        let mut t = table(&fm);

        spyres_star::mix::mix_info::locate_convection_boundaries(&mut fm)
            .expect("frozen locate");
        t.set_cz_boundary_info().expect("cz_bdy_dq");
        let b = t.locate_convection_boundaries(&burn);
        let mx = &fm.aux.mixing;
        assert_eq!(
            bits(&t.cz_bdy_dq),
            bits(&mx.cz_bdy_dq[..nz]),
            "{name}: cz_bdy_dq"
        );
        assert_eq!(b.loc, mx.conv_bdy_loc, "{name}: conv_bdy_loc");
        assert_eq!(bits(&b.q), bits(&mx.conv_bdy_q), "{name}: conv_bdy_q");
        assert_eq!(b.top, mx.top_conv_bdy, "{name}: top_conv_bdy");
        assert_eq!(b.burn_h, mx.burn_h_conv_region, "{name}: burn_h");
        assert_eq!(b.burn_he, mx.burn_he_conv_region, "{name}: burn_he");
        assert_eq!(b.burn_z, mx.burn_z_conv_region, "{name}: burn_z");
        // Core top, two shells (bottom and top each); a surface zone, if
        // any, adds more.
        assert!(b.len() >= 5, "{name}: {} boundaries", b.len());
        assert!(b.burn_h.iter().any(|x| *x) && !b.burn_h.iter().all(|x| *x));

        let before = t.clone();
        spyres_star::mix::overshoot::add_overshooting(&mut fm)
            .expect("frozen overshoot");
        add_overshooting::<MesaMath>(&mut t, &b, &o).expect(name);
        assert_eq!(bits(&t.d), bits(&fm.d_mix[..nz]), "{name}: D_mix");
        assert_eq!(bits(&t.cdc), bits(&fm.aux.mixing.cdc[..nz]), "{name}: cdc");
        assert_eq!(
            bits(&t.conv_vel),
            bits(&fm.conv_vel[..nz]),
            "{name}: conv_vel"
        );
        let fc: Vec<MixClass> =
            fm.mixing_type[..nz].iter().map(|x| class_of(*x)).collect();
        assert_eq!(t.class, fc, "{name}: mixing_type");
        assert_eq!(
            bits(&t.cz_bdy_dq),
            bits(&fm.aux.mixing.cz_bdy_dq[..nz]),
            "{name}: cz_bdy_dq after"
        );
        if t != before {
            changed_cases += 1;
        }
        overshoot_faces += t
            .class
            .iter()
            .filter(|c| **c == MixClass::Overshoot)
            .count();
        if (0..nz).any(|k| {
            before.class[k] == MixClass::Convective
                && t.class[k] == MixClass::None
        }) {
            unmixed_cases += 1;
        }
    }
    // Not vacuous: most cases overshoot, and the unmixing branch ran.
    assert!(
        changed_cases >= 8,
        "{changed_cases} cases changed the table"
    );
    assert!(overshoot_faces >= 50, "{overshoot_faces} overshoot faces");
    assert!(unmixed_cases >= 1, "the rest-of-zone unmixing never ran");
}

/// MESA's `other_alpha_mlt` in the scale-height limit (`#2225`;
/// `overshoot_utils.f90:219`, with `overshoot_alpha <= 0`: `if
/// (s%alpha_mlt(k)*Hp > dr) Hp = dr/s%mixing_length_alpha`, two different
/// alphas): every case again with `alpha_mlt = ALPHA_H` on every other face
/// and `mixing_length_alpha` elsewhere, bit for bit against the
/// frozen routines. Not vacuous: some case's `D_mix` moves with the
/// per-face alpha.
/// The per-face alpha of the per-face check: well below
/// `mixing_length_alpha`, so that `alpha_mlt(k) Hp > dr` fails at zone
/// edges of this model where `mixing_length_alpha Hp > dr` holds (its
/// zones are thin against `Hp`).
const ALPHA_H: f64 = 0.1;

#[test]
fn overshooting_with_a_per_face_alpha_matches_the_frozen_routines_bit_for_bit()
{
    let uniform = model();
    let nz = uniform.nz;
    let mut m0 = uniform.clone();
    let base = m0.controls.mixing_length_alpha;
    for k in (0..nz).step_by(2) {
        m0.aux.mixing.alpha_mlt[k] = ALPHA_H;
    }
    assert_ne!(base, ALPHA_H, "two different alphas");
    let mut moved = 0;
    for (name, o) in cases() {
        let mut d_bits = Vec::new();
        for start in [&uniform, &m0] {
            let mut fm = start.clone();
            let sets = o.sets.clone();
            let (d_min, min_q, limit, alpha) =
                (o.d_min, o.min_q, o.limit_hp_by_zone, o.overshoot_alpha);
            fm.override_controls_with("test:overshoot_oracle", "case", |c| {
                for (j, s) in sets.iter().enumerate() {
                    c.mix_wind.overshoot_sets[j] = frozen_set(s);
                }
                c.mix_wind.overshoot_d_min = d_min;
                c.mix_wind.min_overshoot_q = min_q;
                c.mix_wind.limit_overshoot_hp_using_size_of_convection_zone =
                    limit;
                c.mix_wind.overshoot_alpha = alpha;
            })
            .expect("controls");
            let mut t = table(&fm);
            let burn = BurnRegions::default();
            spyres_star::mix::mix_info::locate_convection_boundaries(&mut fm)
                .expect("frozen locate");
            t.set_cz_boundary_info().expect("cz_bdy_dq");
            let b = t.locate_convection_boundaries(&burn);
            spyres_star::mix::overshoot::add_overshooting(&mut fm)
                .expect("frozen overshoot");
            add_overshooting::<MesaMath>(&mut t, &b, &o).expect(name);
            assert_eq!(bits(&t.d), bits(&fm.d_mix[..nz]), "{name}: D_mix");
            assert_eq!(
                bits(&t.cdc),
                bits(&fm.aux.mixing.cdc[..nz]),
                "{name}: cdc"
            );
            let fc: Vec<MixClass> =
                fm.mixing_type[..nz].iter().map(|x| class_of(*x)).collect();
            assert_eq!(t.class, fc, "{name}: mixing_type");
            d_bits.push(bits(&t.d));
        }
        if d_bits[0] != d_bits[1] {
            moved += 1;
        }
    }
    println!("cases whose D_mix moves with the per-face alpha: {moved}");
    assert!(moved >= 1, "the per-face alpha never reached the overshoot");
}
