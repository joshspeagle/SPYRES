// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's second limit on the mixing coefficients (`#2225`,
//! [`spyres_next_star::sig_limit`]) against the frozen engine's
//! `compute_convection_sigmas` (`get_convection_sigmas`,
//! `star/private/mix_info.f90:1384-1557`), bit for bit.
//!
//! The frozen engine forms `D_mix`, the mixing types and the mixing
//! regions in `set_hydro_vars` (its `set_mixing_info`), then the
//! coefficients twice: once with `sig_min_factor_for_high_Tcenter = 1`
//! (the first limit alone, `mix_info.f90:1433-1445`) and once with the
//! limit under test. This crate's limit, given the first result, the
//! frozen regions and the frozen cells, must give the second bit for bit.
//! With MESA's default controls nothing changes the mixing types after
//! `locate_mixing_boundaries` (no overshooting, predictive mixing or
//! `min_D_mix` floor), so the frozen types also locate the regions here,
//! and those must equal the frozen regions.
//!
//! The states, each above `2.8e9` K at the centre or close to it:
//!
//! - the shipped start models of the last part of 12M and 20M
//!   (`standard_lgTmax.mod`) and MESA's own final models (`final.mod`);
//! - the captured states of `12M_pre_ms_to_core_collapse/p1_states-
//!   profiles` (models 2592-2603, where the centre passes `2.8e9` K) and
//!   `20M_pre_ms_to_core_collapse/p1_states-profiles` (2099-2110, above
//!   it). Their manifests say `start_state = "solver state at the call:
//!   after remeshing and any operator-split burn of the step, before the
//!   first Newton correction"`.
//!
//! Each state is taken with MESA's settings of the two cases (the
//! defaults) and with the ramp moved to put its centre below, inside and
//! above the ramp, a factor of 1, and the region-mass bounds in grams of
//! a solar mass (the middle branch of `do1_region`).

use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_const::MixingType;
use spyres_next_engine::state::State;
use spyres_next_star::consts::M_SUN;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::physics::face_masses;
use spyres_next_star::sig_limit::{
    locate_mixing_boundaries, MixBdy, SigCells, SigLimit,
};
use spyres_next_star::species::Species;
use spyres_star::io::model_io::do_read_saved_model;
use spyres_star::mix::mix_info::compute_convection_sigmas;
use spyres_star::{set_hydro_vars, StarControls, StarJobControls, StarModel};

const NET: &str = "approx21_cr60_plus_co56.net";
const ZBASE: f64 = 0.0142;

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn env_dir(var: &str, sub: &str, what: &str) -> Option<PathBuf> {
    let d = std::env::var_os(var)
        .map(|d| PathBuf::from(d).join(sub))
        .filter(|p| p.is_dir());
    if d.is_none() {
        assert!(
            !require_zero_skips(),
            "{var} unset: set it to {what}, or SPYRES_REQUIRE_ZERO_SKIPS=0 \
             to skip"
        );
        eprintln!("SKIPPED: {var} unset");
    }
    d
}

fn controls() -> (StarControls, StarJobControls) {
    let sc = StarControls {
        zbase: ZBASE,
        ..StarControls::default()
    };
    let job = StarJobControls {
        net_name: NET.to_owned(),
        ..StarJobControls::default()
    };
    (sc, job)
}

/// The frozen model of a `.mod` file after `set_hydro_vars`.
fn frozen_mod(path: &Path, dir: &Path) -> StarModel {
    let (sc, job) = controls();
    let text = std::fs::read_to_string(path).expect("read .mod");
    let mut m = do_read_saved_model(&text, sc, job, Some(dir)).expect("frozen");
    m.aux.okay_to_set_mlt_vc = true;
    if m.dt.is_nan() || m.dt <= 0.0 {
        m.dt = 1.0e3;
    }
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    m
}

/// The frozen model of a captured state after `set_hydro_vars`, its `q`
/// and `m` formed from the cells' masses, over a step `dt` (s).
fn frozen_state(s: &State, sp: &Species, dt: f64) -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let (mut sc, job) = controls();
    sc.v_flag = s.vel.is_some();
    let nz = s.n_zones();
    let mut fm = StarModel::new(nz, chem_id, job, sc);
    let face = face_masses(&s.dm);
    let xmstar = face[0];
    fm.m_center = s.inner.m;
    fm.r_center = s.inner.r;
    fm.l_center = s.inner.l;
    fm.xmstar = xmstar;
    fm.mstar = s.inner.m + xmstar;
    fm.q = face.iter().map(|f| f / xmstar).collect();
    fm.dq = s.dm.iter().map(|d| d / xmstar).collect();
    fm.m = fm.q.iter().map(|q| s.inner.m + q * xmstar).collect();
    fm.dm.clone_from(&s.dm);
    fm.lnd.clone_from(&s.ln_rho);
    fm.ln_t.clone_from(&s.ln_t);
    fm.ln_r.clone_from(&s.ln_r);
    fm.r = s.ln_r.iter().map(|l| spyres_math::exp(*l)).collect();
    fm.lum.clone_from(&s.lum);
    if let Some(v) = &s.vel {
        fm.v.clone_from(v);
    }
    for k in 0..nz {
        for j in 0..sp.n() {
            fm.xa[k * sp.n() + j] = s.x.get(j, k);
        }
    }
    fm.aux.okay_to_set_mlt_vc = true;
    fm.dt = dt;
    set_hydro_vars(&mut fm, false, false).expect("set_hydro_vars");
    fm
}

fn class_of(t: MixingType) -> MixClass {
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

/// The frozen coefficients of `m` under `l`.
fn frozen_sig(m: &mut StarModel, l: SigLimit) -> Vec<f64> {
    m.override_controls_with("test:sig_limit_oracle", "case", |c| {
        let mw = &mut c.mix_wind;
        mw.sig_min_factor_for_high_tcenter = l.factor;
        mw.tcenter_min_for_sig_min_factor_full_on = l.full_on;
        mw.tcenter_max_for_sig_min_factor_full_off = l.full_off;
        mw.max_delta_m_to_bdy_for_sig_min_factor = l.max_delta_m_to_bdy;
        mw.delta_m_upper_for_sig_min_factor = l.delta_m_upper;
        mw.delta_m_lower_for_sig_min_factor = l.delta_m_lower;
    })
    .expect("controls");
    let (dt, mix_factor, cap) =
        (m.dt, m.controls.mix_factor, m.controls.sig_term_limit);
    compute_convection_sigmas(m, dt, mix_factor, cap).expect("sigmas");
    m.sig[..m.nz].to_vec()
}

/// The settings of a state of central temperature `tc`: MESA's, the
/// ramp moved below, inside and above it, a factor of 1, and the
/// region-mass bounds in grams of a solar mass.
fn settings(tc: f64) -> Vec<(&'static str, SigLimit)> {
    let d = SigLimit::default();
    vec![
        ("MESA's", d),
        (
            "below the ramp",
            SigLimit {
                full_off: tc * 1.01,
                full_on: tc * 1.2,
                ..d
            },
        ),
        (
            "inside the ramp",
            SigLimit {
                full_off: tc * 0.9,
                full_on: tc * 1.1,
                ..d
            },
        ),
        (
            "above the ramp",
            SigLimit {
                full_off: tc * 0.5,
                full_on: tc * 0.8,
                ..d
            },
        ),
        (
            "factor 1",
            SigLimit {
                factor: 1.0,
                full_off: tc * 0.5,
                full_on: tc * 0.8,
                ..d
            },
        ),
        (
            "region bounds in g",
            SigLimit {
                full_off: tc * 0.5,
                full_on: tc * 0.8,
                delta_m_upper: 0.3 * M_SUN,
                delta_m_lower: 0.1 * M_SUN,
                ..d
            },
        ),
    ]
}

/// Checks every setting on `m`; returns the faces MESA's settings change
/// and the largest factor by which they lower a coefficient.
fn check(label: &str, m: &mut StarModel) -> (usize, f64) {
    let nz = m.nz;
    let tc = m.t[nz - 1];
    let mut mesa = (0, 1.0_f64);
    for (what, l) in settings(tc) {
        let first = frozen_sig(m, SigLimit { factor: 1.0, ..l });
        let want = frozen_sig(m, l);
        let bdys: Vec<MixBdy> = m
            .aux
            .mixing
            .mix_bdy_loc
            .iter()
            .zip(&m.aux.mixing.top_mix_bdy)
            .map(|(&loc, &top)| MixBdy { loc, top })
            .collect();
        let class: Vec<MixClass> =
            m.mixing_type.iter().map(|t| class_of(*t)).collect();
        assert_eq!(
            locate_mixing_boundaries(&class),
            bdys,
            "{label}: the regions"
        );
        let sp = m.species;
        let x = |j: usize, k: usize| m.xa[k * sp + j];
        let cells = SigCells {
            t_center: tc,
            q: &m.q,
            m: &m.m,
            xmstar: m.xmstar,
            dm: &m.dm,
            x: &x,
            n_species: sp,
        };
        let mut got = first.clone();
        // The first limit ran where some coefficient is at least 1.
        let ran = first.iter().any(|v| *v >= 1.0);
        let n = if ran {
            l.apply(&mut got, &bdys, &cells, m.dt).expect("limit")
        } else {
            0
        };
        for k in 0..nz {
            assert_eq!(
                got[k].to_bits(),
                want[k].to_bits(),
                "{label}, {what}: face {k}: ours {:e}, frozen {:e}",
                got[k],
                want[k]
            );
        }
        let low = first
            .iter()
            .zip(&want)
            .filter(|(a, b)| **a > 0.0 && a.to_bits() != b.to_bits())
            .map(|(a, b)| b / a)
            .fold(1.0_f64, f64::min);
        eprintln!(
            "{label} (Tc {tc:.4e} K, {} regions), {what}: {n} faces \
             changed, smallest ratio {low:.3e}",
            bdys.iter().filter(|b| b.top).count()
        );
        if what == "MESA's" {
            mesa = (n, low);
        }
        if what == "below the ramp" || what == "factor 1" {
            assert_eq!(n, 0, "{label}, {what}");
        }
    }
    mesa
}

#[test]
fn the_start_and_final_models_of_12m_and_20m_limit_as_the_frozen_engine() {
    let Some(suite) = env_dir(
        "MESA_DIR",
        "star/test_suite",
        "the MESA test inputs (star/test_suite)",
    ) else {
        return;
    };
    let Some(runs) = env_dir(
        "SPYRES_MESA_RUNS",
        "star",
        "the MESA 26.4.1 reference runs (mesa-histories-v4 runs/)",
    ) else {
        return;
    };
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let dir = suite.join(case);
        let mut m = frozen_mod(&dir.join("standard_lgTmax.mod"), &dir);
        check(&format!("{case} lgTmax"), &mut m);
        let rdir = runs.join(case);
        let mut m = frozen_mod(&rdir.join("final.mod"), &dir);
        let (n, _) = check(&format!("{case} final"), &mut m);
        // Far above the ramp the limit acts.
        assert!(n > 0, "{case} final");
    }
}

#[test]
fn the_captured_late_states_of_12m_and_20m_limit_as_the_frozen_engine() {
    let sp = Species::of_net_name(NET).expect("species");
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let Some(dir) = env_dir(
            "SPYRES_LAB_CAPTURES",
            &format!("star/{case}/p1_states-profiles"),
            "the lab captures",
        ) else {
            return;
        };
        let cap = spyres_next_capture::Capture::open(&dir).expect("capture");
        assert!(cap.manifest.snapshots.len() >= 12, "{case}");
        let mut total = 0;
        for e in &cap.manifest.snapshots {
            let snap = cap.snapshot(e.star, e.model, e.call).expect("snapshot");
            let s = snap.state_with_age(0.0).expect("state");
            let mut m = frozen_state(&s, &sp, e.dt_s);
            let (n, _) = check(
                &format!("{case} model {} call {}", e.model, e.call),
                &mut m,
            );
            total += n;
        }
        eprintln!("{case}: {total} faces changed over the captured states");
    }
}

#[test]
fn the_regions_and_the_ramp_follow_mesas_branches() {
    use MixClass::{Convective as C, None as N};
    // Mixed centre and surface: no bottom boundary at the centre, the top
    // at cell 0.
    assert_eq!(
        locate_mixing_boundaries(&[C, C, N, N, C, C]),
        [
            MixBdy { loc: 3, top: true },
            MixBdy { loc: 2, top: false },
            MixBdy { loc: 0, top: true },
        ]
    );
    // Unmixed centre and surface; MESA's loop stops at its face 2, so a
    // mixed face 1 alone (here 0) starts no region.
    assert_eq!(
        locate_mixing_boundaries(&[C, N, C, C, N, N]),
        [MixBdy { loc: 4, top: false }, MixBdy { loc: 1, top: true },]
    );
    assert_eq!(locate_mixing_boundaries(&[N, N, N]), Vec::<MixBdy>::new());
    let l = SigLimit::default();
    assert_eq!(l.factor_at(2.8e9), None);
    assert_eq!(l.factor_at(3.2e9), Some(0.01));
    assert_eq!(l.factor_at(4.0e9), Some(0.01));
    let mid = l.factor_at(3.0e9).expect("inside");
    assert!((mid - 0.505).abs() < 1e-12, "{mid}");
    assert_eq!(SigLimit { factor: 1.0, ..l }.factor_at(4.0e9), None);
    // A bottom boundary with no top after it is upstream's error 1.
    let x = |_: usize, _: usize| 0.5;
    let cells = SigCells {
        t_center: 4e9,
        q: &[1.0, 0.5, 0.2],
        m: &[2.0, 1.0, 0.4],
        xmstar: 2.0,
        dm: &[1.0, 0.6, 0.4],
        x: &x,
        n_species: 1,
    };
    let bad = [
        MixBdy { loc: 2, top: false },
        MixBdy { loc: 1, top: false },
        MixBdy { loc: 0, top: true },
    ];
    assert!(l.apply(&mut [0.0, 5.0, 5.0], &bad, &cells, 1.0).is_err());
}
