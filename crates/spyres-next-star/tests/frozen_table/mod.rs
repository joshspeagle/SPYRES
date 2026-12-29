// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared by the oracle tests of the mixing table (`#2225`, P3a): MESA's
//! math policy, the frozen 4 Msun ZAMS model, and this crate's
//! [`MixTable`] of a frozen model.

#![allow(dead_code)]

use spyres_const::{MixingType, SECYER};
use spyres_next_num::{Arithmetic, MathPolicy};
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls, StarModel,
};

/// MESA's math (`spyres-math`), as the frozen engine uses it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MesaMath;

impl MathPolicy for MesaMath {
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

    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

pub fn class_of(t: MixingType) -> MixClass {
    match t {
        MixingType::NoMixing => MixClass::None,
        MixingType::ConvectiveMixing => MixClass::Convective,
        MixingType::OvershootMixing => MixClass::Overshoot,
        MixingType::SemiconvectiveMixing => MixClass::Semiconvective,
        MixingType::ThermohalineMixing => MixClass::Thermohaline,
        MixingType::MinimumMixing => MixClass::Minimum,
        other => panic!("mixing type {other:?} not in this crate"),
    }
}

/// The frozen 4 Msun ZAMS model (convective core) after `set_hydro_vars`.
pub fn zams_4m() -> StarModel {
    let ctrl = StarControls {
        initial_mass: 4.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m =
        load_zams_model(ctrl, StarJobControls::default()).expect("4 Msun ZAMS");
    m.aux.okay_to_set_mlt_vc = true;
    m.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m
}

/// This crate's table of the frozen model `m`.
pub fn table(m: &StarModel) -> MixTable {
    let nz = m.nz;
    assert!(m.cgrav.iter().all(|g| *g == m.cgrav[0]));
    MixTable {
        d: m.d_mix[..nz].to_vec(),
        cdc: m.aux.mixing.cdc[..nz].to_vec(),
        conv_vel: m.conv_vel[..nz].to_vec(),
        class: m.mixing_type[..nz].iter().map(|t| class_of(*t)).collect(),
        floor_only: Vec::new(),
        cz_bdy_dq: vec![0.0; nz],
        gradr: m.gradr[..nz].to_vec(),
        grad_t: m.gradt[..nz].to_vec(),
        grad_l: m.gradl[..nz].to_vec(),
        grada: m.aux.mixing.grada_face[..nz].to_vec(),
        scale_height: m.scale_height[..nz].to_vec(),
        mixing_length: m.aux.mixing.mlt_mixing_length[..nz].to_vec(),
        alpha_mlt: m.aux.mixing.alpha_mlt[..nz].to_vec(),
        r: m.r[..nz].to_vec(),
        rho: m.rho[..nz].to_vec(),
        ln_t: m.ln_t[..nz].to_vec(),
        peos: m.peos[..nz].to_vec(),
        ln_peos: m.ln_peos[..nz].to_vec(),
        ln_d: m.lnd[..nz].to_vec(),
        grav: m.grav[..nz].to_vec(),
        q: m.q[..nz].to_vec(),
        dq: m.dq[..nz].to_vec(),
        m: m.m[..nz].to_vec(),
        x: m.xh_mass[..nz].to_vec(),
        y: m.yhe_mass[..nz].to_vec(),
        cgrav: m.cgrav[..nz].to_vec(),
        m_center: m.m_center,
        xmstar: m.xmstar,
        r_center: m.r_center,
        mixing_length_alpha: m.controls.mixing_length_alpha,
    }
}

/// Bit patterns of `v`.
pub fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}
