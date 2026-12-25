// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for MESA's removal of mixing glitches and its `min_D_mix` floor
//! (`#2225`, P3a): this crate's [`MixTable::remove_glitches`],
//! [`MixTable::apply_min_d_mix`] and [`ye`] against the frozen engine's
//! transcriptions (`clean_mixing_glitches_from_controls`,
//! `apply_min_d_mix_floor`, the frozen model's `ye`;
//! `star/private/mix_info.f90:157-173, 238-246, 969-1341`), on the same
//! face table, bit for bit, and the stages in MESA's order with the
//! overshooting between them.
//!
//! The table is the frozen 4 Msun ZAMS model with, added alike on both
//! sides: an unmixed face inside the convective core and a mixed face in
//! the radiative envelope (singletons), two convective shells two faces
//! apart, thermohaline zones with a three-face dropout where `gradL -
//! grada` is small and one where it is not, two semiconvective zones two
//! faces apart, and a run of alternating convective and semiconvective
//! faces (embedded semiconvection).

#![allow(clippy::float_cmp, clippy::too_many_lines)]

mod frozen_table;

use frozen_table::{bits, class_of, table, zams_4m, MesaMath};
use spyres_const::{MixingType, M_SUN};
use spyres_next_star::glitches::{ye, Glitches, MinDMix};
use spyres_next_star::mixinfo::{BurnRegions, MixTable};
use spyres_next_star::mlt::MixClass;
use spyres_next_star::overshoot::{
    add_overshooting, BdyLoc, Overshoot, OvershootSet, Scheme, ZoneLoc,
    ZoneType,
};
use spyres_star::controls::mix_wind::OvershootParamSet;
use spyres_star::mix::mix_info::{
    apply_min_d_mix_floor, clean_mixing_glitches_from_controls,
    locate_convection_boundaries,
};
use spyres_star::StarModel;

/// Sets face `k` of `m` to class `t` with the given mixing.
fn put(m: &mut StarModel, k: usize, t: MixingType, d: f64) {
    m.mixing_type[k] = t;
    m.d_mix[k] = d;
    m.conv_vel[k] = if d > 0.0 { 1e-3 * d.sqrt() } else { 0.0 };
    m.aux.mixing.cdc[k] = if d > 0.0 { 1e29 * d } else { 0.0 };
}

/// Lays the runs of `pattern` (class, faces, `D`) into `m` from face `k`
/// outwards, then leaves ten faces.
fn lay(m: &mut StarModel, k: &mut usize, pattern: &[(MixingType, usize, f64)]) {
    for &(t, n, d) in pattern {
        for _ in 0..n {
            assert_eq!(
                m.mixing_type[*k],
                MixingType::NoMixing,
                "face {k} taken"
            );
            put(m, *k, t, d);
            *k -= 1;
        }
    }
    *k -= 10;
}

/// The frozen model with the glitches described at the top added, and
/// the innermost faces of the dropout with small `gradL - grada` and of
/// the one without.
fn model() -> (StarModel, usize, usize) {
    use MixingType::{
        ConvectiveMixing as C, NoMixing as N, SemiconvectiveMixing as S,
        ThermohalineMixing as T,
    };
    let mut m = zams_4m();
    let nz = m.nz;
    let core_top = (0..nz)
        .rev()
        .find(|&k| m.mixing_type[k] != C)
        .expect("core");
    assert!(nz - core_top > 20, "core of {} faces", nz - core_top);
    // An unmixed singleton inside the core.
    put(&mut m, nz - 6, N, 0.0);
    // Regions from a third of the way in, outwards, in the radiative
    // envelope: each pattern is a run of classes, surface first.
    let mut k = nz / 3;
    // A mixed singleton.
    lay(&mut m, &mut k, &[(C, 1, 1e9)]);
    // Two convective shells two faces apart.
    lay(&mut m, &mut k, &[(C, 8, 1e10), (N, 2, 0.0), (C, 8, 2e10)]);
    // Two semiconvective zones two faces apart.
    lay(&mut m, &mut k, &[(S, 5, 1e3), (N, 2, 0.0), (S, 5, 2e3)]);
    // Embedded semiconvection.
    lay(
        &mut m,
        &mut k,
        &[
            (C, 4, 1e9),
            (S, 3, 1e4),
            (C, 4, 2e9),
            (S, 3, 3e4),
            (C, 4, 3e9),
        ],
    );
    // A face with D below a clip limit of 1e2 in an unmixed stretch.
    lay(&mut m, &mut k, &[(S, 2, 10.0)]);
    // Thermohaline zones, midway between those regions and the core so
    // that no convective gap closure reaches them: one with a dropout
    // where gradL - grada is small ...
    let mut k = (nz / 3 + core_top) / 2;
    assert!(
        k - 60 > nz / 3 + 10,
        "no room between the regions and the core"
    );
    let k_drop = k - 6;
    lay(&mut m, &mut k, &[(T, 6, 500.0), (N, 3, 0.0), (T, 6, 800.0)]);
    for j in k_drop - 2..=k_drop {
        m.gradl[j] = m.aux.mixing.grada_face[j] + 1e-4;
    }
    // ... and one where it is not.
    let k_nodrop = k - 6;
    lay(&mut m, &mut k, &[(T, 6, 500.0), (N, 3, 0.0), (T, 6, 800.0)]);
    for j in k_nodrop - 2..=k_nodrop {
        m.gradl[j] = m.aux.mixing.grada_face[j] + 0.1;
    }
    (m, k_drop, k_nodrop)
}

fn frozen_controls(
    m: &mut StarModel,
    g: Option<&Glitches>,
    f: Option<&MinDMix>,
) {
    let (g, f) = (g.copied(), f.copied());
    m.override_controls_with("test:glitches_oracle", "case", |c| {
        if let Some(g) = g {
            let w = &mut c.mix_wind;
            w.clip_d_limit = g.clip_d_limit;
            w.okay_to_remove_mixing_singleton = g.remove_singleton;
            w.min_convective_gap = g.min_convective_gap;
            w.min_thermohaline_gap = g.min_thermohaline_gap;
            w.min_thermohaline_dropout = g.min_thermohaline_dropout;
            w.max_dropout_gradl_sub_grada = g.max_dropout_gradl_sub_grada;
            w.min_semiconvection_gap = g.min_semiconvection_gap;
            w.remove_embedded_semiconvection = g.remove_embedded_semiconvection;
        }
        if let Some(f) = f {
            c.min_d_mix = f.min_d_mix;
            c.mix_wind.set_min_d_mix = true;
            c.mix_wind.mass_lower_limit_for_min_d_mix = f.mass_lower_msun;
            c.mix_wind.mass_upper_limit_for_min_d_mix = f.mass_upper_msun;
            c.mix_wind.min_center_ye_for_min_d_mix = f.min_center_ye;
        }
    })
    .expect("controls");
}

fn compare(name: &str, t: &MixTable, m: &StarModel) {
    let nz = m.nz;
    assert_eq!(bits(&t.d), bits(&m.d_mix[..nz]), "{name}: D_mix");
    assert_eq!(bits(&t.cdc), bits(&m.aux.mixing.cdc[..nz]), "{name}: cdc");
    assert_eq!(
        bits(&t.conv_vel),
        bits(&m.conv_vel[..nz]),
        "{name}: conv_vel"
    );
    let fc: Vec<MixClass> =
        m.mixing_type[..nz].iter().map(|x| class_of(*x)).collect();
    assert_eq!(t.class, fc, "{name}: mixing_type");
    assert_eq!(
        bits(&t.mixing_length),
        bits(&m.aux.mixing.mlt_mixing_length[..nz]),
        "{name}: mlt_mixing_length"
    );
}

fn glitch_cases() -> Vec<(&'static str, Glitches)> {
    let all = Glitches {
        clip_d_limit: 1e2,
        remove_singleton: true,
        min_convective_gap: 1.0,
        // Off, so the dropouts reach `remove_thermohaline_dropouts`.
        min_thermohaline_gap: -1.0,
        min_thermohaline_dropout: 1.0,
        max_dropout_gradl_sub_grada: 1e-3,
        min_semiconvection_gap: 1.0,
        remove_embedded_semiconvection: true,
    };
    vec![
        ("MESA's defaults", Glitches::default()),
        ("every stage on", all),
        (
            "singletons kept, small gaps",
            Glitches {
                remove_singleton: false,
                min_convective_gap: 0.01,
                min_semiconvection_gap: 0.01,
                ..Glitches::default()
            },
        ),
        (
            "gaps of 50 scale heights (filled down to the centre)",
            Glitches {
                min_convective_gap: 50.0,
                min_thermohaline_gap: 50.0,
                min_semiconvection_gap: 50.0,
                ..all
            },
        ),
    ]
}

#[test]
fn glitch_removal_matches_the_frozen_routines_bit_for_bit() {
    let (m0, k_drop, k_nodrop) = model();
    let before = table(&m0);
    let mut changed = Vec::new();
    for (name, g) in glitch_cases() {
        let mut fm = m0.clone();
        frozen_controls(&mut fm, Some(&g), None);
        clean_mixing_glitches_from_controls(&mut fm).expect("frozen");
        let mut t = table(&m0);
        t.remove_glitches(&g).expect(name);
        compare(name, &t, &fm);
        // The dropout of small `gradL - grada` is filled when the dropout
        // stage is on, the other is not; neither by MESA's defaults.
        let filled = |k0: usize| {
            (k0 - 2..=k0).all(|j| t.class[j] == MixClass::Thermohaline)
        };
        match name {
            "MESA's defaults" => assert!(!filled(k_drop) && !filled(k_nodrop)),
            "every stage on" => assert!(filled(k_drop) && !filled(k_nodrop)),
            _ => {}
        }
        changed.push(
            (0..t.nz())
                .filter(|&k| t.class[k] != before.class[k])
                .count(),
        );
    }
    // Not vacuous: every case changes faces, turning stages on changes
    // more than the defaults, and with every stage on exactly the one
    // dropout of small `gradL - grada` is filled.
    assert!(changed.iter().all(|n| *n > 0), "{changed:?}");
    assert!(
        changed[1] > changed[0] && changed[3] > changed[1],
        "{changed:?}"
    );
}

#[test]
fn ye_and_the_min_d_mix_floor_match_the_frozen_model_bit_for_bit() {
    let (fm0, _, _) = model();
    let nz = fm0.nz;
    let sp = fm0.species;
    let az: Vec<(f64, f64)> = fm0
        .iso_names
        .iter()
        .map(|n| match n.as_str() {
            "h1" => (1.0, 1.0),
            "he3" => (3.0, 2.0),
            "he4" => (4.0, 2.0),
            "c12" => (12.0, 6.0),
            "n14" => (14.0, 7.0),
            "o16" => (16.0, 8.0),
            "ne20" => (20.0, 10.0),
            "mg24" => (24.0, 12.0),
            other => panic!("species {other} not in the list"),
        })
        .collect();
    for k in 0..nz {
        let mine = ye(&fm0.xa[k * sp..(k + 1) * sp], &az);
        assert_eq!(mine.to_bits(), fm0.ye[k].to_bits(), "ye at cell {k}");
    }
    let center_ye = fm0.ye[nz - 1];
    let mut floored = Vec::new();
    for (name, f) in [
        ("MESA's defaults", MinDMix::default()),
        (
            "mass limits 0.5 to 2 Msun, floor 1e5",
            MinDMix {
                min_d_mix: 1e5,
                mass_lower_msun: 0.5,
                mass_upper_msun: 2.0,
                ..MinDMix::default()
            },
        ),
        (
            "central Ye below the limit",
            MinDMix {
                min_center_ye: center_ye + 1e-3,
                ..MinDMix::default()
            },
        ),
    ] {
        let mut fm = fm0.clone();
        frozen_controls(&mut fm, None, Some(&f));
        apply_min_d_mix_floor(&mut fm);
        let mut t = table(&fm0);
        t.apply_min_d_mix(&f, center_ye, M_SUN);
        compare(name, &t, &fm);
        floored
            .push(t.class.iter().filter(|c| **c == MixClass::Minimum).count());
    }
    assert!(
        floored[0] > floored[1] && floored[1] > 0 && floored[2] == 0,
        "{floored:?}"
    );
}

#[test]
fn glitches_overshoot_and_floor_in_mesa_order_match_the_frozen_routines() {
    // The glitch removal switches faces to radiative, which the
    // overshooting reads (their mixing length); then the floor.
    let (m0, _, _) = model();
    let g = Glitches::default();
    let f = MinDMix::default();
    let o = Overshoot {
        sets: vec![OvershootSet {
            scheme: Scheme::Exponential,
            zone_type: ZoneType::Any,
            zone_loc: ZoneLoc::Any,
            bdy_loc: BdyLoc::Any,
            f: 0.014,
            f0: 0.004,
            d0: 0.0,
            delta0: 1.0,
        }],
        ..Overshoot::default()
    };
    let mut fm = m0.clone();
    frozen_controls(&mut fm, Some(&g), Some(&f));
    fm.override_controls_with("test:glitches_oracle", "overshoot", |c| {
        c.mix_wind.overshoot_sets[0] = OvershootParamSet {
            scheme: "exponential".into(),
            zone_type: "any".into(),
            zone_loc: "any".into(),
            bdy_loc: "any".into(),
            f: 0.014,
            f0: 0.004,
            d0: 0.0,
            delta0: 1.0,
            mass_full_on: 0.0,
            mass_full_off: 0.0,
        };
    })
    .expect("controls");
    clean_mixing_glitches_from_controls(&mut fm).expect("frozen glitches");
    locate_convection_boundaries(&mut fm).expect("frozen locate");
    spyres_star::mix::overshoot::add_overshooting(&mut fm)
        .expect("frozen overshoot");
    apply_min_d_mix_floor(&mut fm);

    let mut t = table(&m0);
    t.remove_glitches(&g).expect("glitches");
    t.set_cz_boundary_info().expect("cz_bdy_dq");
    let b = t.locate_convection_boundaries(&BurnRegions::default());
    add_overshooting::<MesaMath>(&mut t, &b, &o).expect("overshoot");
    t.apply_min_d_mix(&f, fm.ye[fm.nz - 1], M_SUN);
    compare("pipeline", &t, &fm);
    assert!(t.class.contains(&MixClass::Overshoot));
    assert!(t.class.contains(&MixClass::Minimum));
}
