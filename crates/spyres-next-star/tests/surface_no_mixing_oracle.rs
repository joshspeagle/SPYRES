// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle for `mlt_make_surface_no_mixing` (`#2225`, P3a): this crate's
//! [`MixTable::set_surface_no_mixing`] on the mixing-length values of a
//! frozen model (what MESA's `set_mixing_info` starts from) against the
//! frozen engine's mixing-length pass with the switch on
//! (`star/private/turb_info.f90:138-141`, `set_no_mixing` at `:291-330`),
//! bit for bit in every column at every face.
//!
//! MESA's singleton removal then gives the surface face the values of the
//! face below whenever that face mixes (`mix_info.f90:1038-1053`), and the
//! table ends with the same copy for plotting (`:373-376`); with MESA's
//! default glitch removal the switch therefore leaves the mixing as it is,
//! in the frozen engine and in this crate alike. What it changes is the
//! surface face's mixing-length output (`gradT = gradr`, no convective
//! speed or flux), which in this engine is not computed at the surface.
//!
//! The model is the frozen 0.3 Msun ZAMS, fully convective, whose surface
//! face convects without the switch, so the test is not vacuous (the
//! frozen 0.7 to 1.5 Msun ZAMS models have a radiative surface face).

#![allow(clippy::float_cmp)]

mod frozen_table;

use frozen_table::{bits, class_of, table};
use spyres_const::SECYER;
use spyres_next_star::glitches::Glitches;
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls, StarModel,
};

/// The frozen 0.3 Msun ZAMS after `set_hydro_vars`, with or without the
/// switch.
fn zams_0p3m(surface_no_mixing: bool) -> StarModel {
    let ctrl = StarControls {
        initial_mass: 0.3,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m = load_zams_model(ctrl, StarJobControls::default())
        .expect("0.3 Msun ZAMS");
    m.override_controls_with("test:surface_no_mixing_oracle", "case", |c| {
        c.mix_wind.mlt_make_surface_no_mixing = surface_no_mixing;
    })
    .expect("controls");
    m.aux.okay_to_set_mlt_vc = true;
    m.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m
}

/// [`table`] of `m` with the mixing-length values that MESA's
/// `set_mixing_info` copies at its start (`mlt_mixing_type`, `mlt_D`,
/// `mlt_cdc`, `mlt_vc`; `mix_info.f90:112`, `:149-151`).
fn mlt_table(m: &StarModel) -> MixTable {
    let nz = m.nz;
    let mut t = table(m);
    t.class = m.aux.mixing.mlt_mixing_type[..nz]
        .iter()
        .map(|x| class_of(*x))
        .collect();
    t.d = m.mlt_d[..nz].to_vec();
    t.cdc = m.mlt_cdc[..nz].to_vec();
    t.conv_vel = m.mlt_vc[..nz].to_vec();
    t
}

/// Every per-face column of `t`, by name.
fn columns(t: &MixTable) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("d", bits(&t.d)),
        ("cdc", bits(&t.cdc)),
        ("conv_vel", bits(&t.conv_vel)),
        ("gradr", bits(&t.gradr)),
        ("grad_l", bits(&t.grad_l)),
        ("grada", bits(&t.grada)),
        ("scale_height", bits(&t.scale_height)),
        ("mixing_length", bits(&t.mixing_length)),
        ("alpha_mlt", bits(&t.alpha_mlt)),
        ("r", bits(&t.r)),
        ("rho", bits(&t.rho)),
        ("ln_t", bits(&t.ln_t)),
        ("grav", bits(&t.grav)),
        ("q", bits(&t.q)),
        ("dq", bits(&t.dq)),
    ]
}

#[test]
fn the_surface_face_stops_mixing_exactly_as_the_frozen_mixing_length_pass_sets_it(
) {
    let off = zams_0p3m(false);
    let on = zams_0p3m(true);
    let mut ours = mlt_table(&off);
    // Not vacuous: without the switch the surface face convects.
    assert_eq!(ours.class[0], MixClass::Convective);
    assert!(ours.d[0] > 0.0 && ours.conv_vel[0] > 0.0 && ours.grad_l[0] > 0.0);
    ours.set_surface_no_mixing();
    let frozen = mlt_table(&on);
    assert_eq!(frozen.class[0], MixClass::None);
    assert_eq!(ours.class, frozen.class);
    for ((name, a), (_, b)) in columns(&ours).iter().zip(columns(&frozen)) {
        assert_eq!(*a, b, "column {name} differs from the frozen engine");
    }
}

#[test]
fn under_mesa_s_default_glitch_removal_the_switch_leaves_the_mixing_as_it_is() {
    let off = zams_0p3m(false);
    let on = zams_0p3m(true);
    // The frozen engine's finished tables agree with and without it.
    let (f_off, f_on) = (table(&off), table(&on));
    assert_eq!(f_off.class, f_on.class);
    assert_eq!(bits(&f_off.d), bits(&f_on.d));
    // So do this crate's after the glitch removal at MESA's defaults: the
    // same mixing type at every face, and the same values below the
    // surface. At the surface face the singleton rule copies the face
    // below (`mix_info.f90:1038-1045`) where the table without the switch
    // keeps its own mixing-length `D`; MESA's final copy for plotting
    // (`:373-376`) makes the two equal again, and this engine never mixes
    // across the surface face.
    let mut a = mlt_table(&off);
    a.remove_glitches(&Glitches::default()).expect("glitches");
    let mut b = mlt_table(&off);
    b.set_surface_no_mixing();
    b.remove_glitches(&Glitches::default()).expect("glitches");
    assert_eq!(a.class, b.class);
    assert_eq!(b.d[0], b.d[1]);
    for ((name, x), (_, y)) in columns(&a).iter().zip(columns(&b)) {
        assert_eq!(x[1..], y[1..], "column {name} moved below the surface");
    }
}

#[test]
fn the_switch_touches_only_the_surface_face() {
    let before = mlt_table(&zams_0p3m(false));
    let mut after = before.clone();
    after.set_surface_no_mixing();
    assert_eq!(before.class[1..], after.class[1..]);
    for ((name, a), (_, b)) in columns(&before).iter().zip(columns(&after)) {
        assert_eq!(a[1..], b[1..], "column {name} moved below the surface");
    }
    assert_ne!(before.d[0], after.d[0]);
}
