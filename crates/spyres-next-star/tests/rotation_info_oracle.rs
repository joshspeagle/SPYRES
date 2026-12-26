// SPDX-License-Identifier: GPL-3.0-or-later
//! The rotation information of the faces (`#2225`, rotation slice S1,
//! [`spyres_next_star::rotation`]) against the frozen engine's
//! `set_rotation_info` (`star/private/hydro_rotation.f90:537-586`), bit for
//! bit: `w_div_w_crit_roche`, `i_rot`, `omega`, `fp_rot`, `ft_rot`,
//! `r_polar` and `r_equatorial` of every face.
//!
//! The states are the 12 captured structures of
//! `12M_pre_ms_to_core_collapse/p1_states-profiles` (models 2592-2603, a star MESA never rotates),
//! with a specific angular momentum imposed on every face: uniform at
//! `w = 0.1`, `0.5` and `0.9` (above `w_div_wcrit_max = 0.89`, so clipped or
//! capped), and a profile running from `-0.95` to `0.95` across the star
//! with zeros, each under `w_div_wc_flag` off and on and with
//! `simple_i_rot_flag`. Both engines read the same `j_rot`, `r` and `m`
//! (`m` the inner boundary's mass plus the mass inside the face, as the
//! report forms it); MESA's math (`spyres-math`) is the policy.

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_next_num::{Arithmetic, Exact, MathPolicy};
use spyres_next_star::consts::G;
use spyres_next_star::physics::face_masses;
use spyres_next_star::rotation::{RotationControls, RotationInfo};
use spyres_next_star::species::Species;
use spyres_star::hydro::rotation::set_rotation_info;
use spyres_star::{StarControls, StarJobControls, StarModel};

const NET: &str = "approx21_cr60_plus_co56.net";

/// MESA's math (`spyres-math`), as the frozen engine uses it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MesaMath;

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

fn capture_dir() -> Option<PathBuf> {
    let d = std::env::var_os("SPYRES_LAB_CAPTURES")
        .map(|d| {
            PathBuf::from(d)
                .join("star/12M_pre_ms_to_core_collapse/p1_states-profiles")
        })
        .filter(|p| p.is_dir());
    if d.is_none() {
        assert!(
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0"),
            "SPYRES_LAB_CAPTURES unset: set it to the lab capture root, or \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        eprintln!("SKIPPED: SPYRES_LAB_CAPTURES unset");
    }
    d
}

/// The dimensionless `j / sqrt(G m r)` of `w` (`(2/3) w C(w) / A(w)`).
fn dimless_j(w: f64) -> f64 {
    let lt = spyres_math::log(1.0 - spyres_math::pow(w, 5.626));
    let (w2, w4, w6) = (w * w, w * w * w * w, w * w * w * w * w * w);
    let c = 1.0 + (17.0 / 60.0) * w2 + 0.4010 * w4 - 0.8606 * w6 - 0.9305 * lt;
    let a = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * lt;
    2.0 / 3.0 * w * c / a
}

/// `j_rot` of each face for the target `w` of each face.
fn j_for(r: &[f64], m: &[f64], w: impl Fn(usize) -> f64) -> Vec<f64> {
    (0..r.len())
        .map(|k| {
            let wk: f64 = w(k);
            wk.signum() * dimless_j(wk.abs()) * (G * m[k] * r[k]).sqrt()
        })
        .collect()
}

fn frozen(
    r: &[f64],
    m: &[f64],
    j: &[f64],
    chem_id: &[usize],
    c: &RotationControls,
) -> StarModel {
    let nz = r.len();
    let mut sc = StarControls {
        rotation_flag: true,
        w_div_wc_flag: c.w_div_wc_flag,
        ..StarControls::default()
    };
    let mw = &mut sc.mix_wind;
    mw.simple_i_rot_flag = c.simple_i_rot;
    mw.w_div_wcrit_max = c.w_max;
    mw.w_div_wcrit_max2 = c.w_max2;
    let mut fm =
        StarModel::new(nz, chem_id.to_vec(), StarJobControls::default(), sc);
    fm.r = r.to_vec();
    fm.m = m.to_vec();
    fm.j_rot = j.to_vec();
    set_rotation_info(&mut fm, false);
    fm
}

fn same(label: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label} {what}: length");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label} {what} face {k}: ours {x:e}, frozen {y:e}"
        );
    }
}

#[test]
fn the_rotation_information_of_the_12m_structures_is_the_frozen_engines() {
    let Some(dir) = capture_dir() else {
        return;
    };
    let sp = Species::of_net_name(NET).expect("species");
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let cap = spyres_next_capture::Capture::open(&dir).expect("capture");
    assert!(cap.manifest.snapshots.len() >= 12);
    let mut checked = 0;
    let mut max_rel_exact = 0.0_f64;
    for e in &cap.manifest.snapshots {
        let s = cap
            .snapshot(e.star, e.model, e.call)
            .expect("snapshot")
            .state_with_age(0.0)
            .expect("state");
        let nz = s.n_zones();
        let face = face_masses(&s.dm);
        let m: Vec<f64> = face.iter().map(|f| s.inner.m + f).collect();
        let r: Vec<f64> = s.ln_r.iter().map(|l| spyres_math::exp(*l)).collect();
        #[allow(clippy::cast_precision_loss)]
        let profile = |k: usize| {
            if k.is_multiple_of(97) {
                0.0
            } else {
                -0.95 + 1.9 * k as f64 / (nz - 1) as f64
            }
        };
        let cases: [(&str, Vec<f64>); 4] = [
            ("w 0.1", j_for(&r, &m, |_| 0.1)),
            ("w 0.5", j_for(&r, &m, |_| 0.5)),
            ("w 0.9", j_for(&r, &m, |_| 0.9)),
            ("profile", j_for(&r, &m, profile)),
        ];
        for (name, j) in &cases {
            for c in [
                RotationControls::default(),
                RotationControls {
                    w_div_wc_flag: true,
                    ..RotationControls::default()
                },
                RotationControls {
                    simple_i_rot: true,
                    ..RotationControls::default()
                },
            ] {
                let label = format!(
                    "model {} {name} (wc flag {}, simple {})",
                    e.model, c.w_div_wc_flag, c.simple_i_rot
                );
                let ours = RotationInfo::form::<MesaMath>(&r, &m, j, G, &c);
                let fm = frozen(&r, &m, j, &chem_id, &c);
                same(&label, "w", &ours.w, &fm.aux.w_div_wc);
                same(&label, "i_rot", &ours.i_rot, &fm.aux.i_rot);
                same(&label, "omega", &ours.omega, &fm.omega);
                same(&label, "fp", &ours.fp, &fm.aux.fp_rot);
                same(&label, "ft", &ours.ft, &fm.aux.ft_rot);
                same(&label, "r_polar", &ours.r_polar, &fm.aux.r_polar);
                same(
                    &label,
                    "r_equatorial",
                    &ours.r_equatorial,
                    &fm.aux.r_equatorial,
                );
                // The engine's own policy, printed: crlibm against MESA's
                // math.
                let ex = RotationInfo::form::<Exact>(&r, &m, j, G, &c);
                for (a, b) in ex.fp.iter().zip(&ours.fp) {
                    max_rel_exact = max_rel_exact.max((a - b).abs() / b.abs());
                }
                checked += 1;
            }
        }
    }
    eprintln!(
        "{checked} state-settings bit-identical; Exact against MESA's math: \
         fp max rel {max_rel_exact:.2e}"
    );
    assert_eq!(checked, 12 * 4 * 3);
}
