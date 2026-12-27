// SPDX-License-Identifier: GPL-3.0-or-later
//! The super-Eddington wind's inputs: MESA's `eval_Ledd`
//! (`star/private/star_utils.f90:1771-1796`) bit for bit against the
//! frozen engine's port (`spyres-star` `eval_ledd_erg_s`, oracle only) on
//! stars whose optical-depth cut falls on different cells, and the
//! override of the mass-change rate by that wind
//! (`star/private/adjust_mass.f90:41-48`) on hand cases.

#![allow(clippy::float_cmp)]

use spyres_chem::NuclideCatalog;
use spyres_next_micro::consts::STANDARD_CGRAV;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::winds::{
    eval_ledd_with, super_eddington_override, SURF_AVG_TAU,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

/// A star of `nz` cells (surface first): radii falling inward from
/// `r_surf`, cell masses growing inward, and opacities `kap(k)`.
fn star(
    nz: usize,
    r_surf: f64,
    kap: impl Fn(usize) -> f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let r: Vec<f64> = (0..nz)
        .map(|k| r_surf * (1.0 - 0.6 * k as f64 / nz as f64))
        .collect();
    let dm: Vec<f64> = (0..nz).map(|k| 1e24 * 1.3_f64.powi(k as i32)).collect();
    let kap: Vec<f64> = (0..nz).map(kap).collect();
    (r, dm, kap, 0.35 * r_surf)
}

fn frozen(
    (r, dm, kap, r_center): &(Vec<f64>, Vec<f64>, Vec<f64>, f64),
    m: f64,
    tau_factor: f64,
    tau_base: f64,
) -> f64 {
    let nz = r.len();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![cat.get_nuclide_index("he4").expect("he4")];
    let mut sc = StarControls::default();
    sc.tau_factor = tau_factor;
    sc.output.surf_avg_tau = SURF_AVG_TAU;
    let mut md = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    md.tau_base = tau_base;
    let xm: f64 = dm.iter().sum();
    for k in 0..nz {
        md.dm[k] = dm[k];
        md.dq[k] = dm[k] / xm;
        md.opacity[k] = kap[k];
        let rp = if k + 1 < nz { r[k + 1] } else { *r_center };
        md.rmid[k] =
            Exact::pow(0.5 * (r[k] * r[k] * r[k] + rp * rp * rp), 1.0 / 3.0);
        md.cgrav[k] = STANDARD_CGRAV;
    }
    md.m_grav[0] = m;
    spyres_star::io::report::scalars::eval_ledd_erg_s(&md)
}

/// `eval_Ledd` equals the frozen port bit for bit, with the cut at
/// `surf_avg_tau` falling after one cell, after several, past every cell,
/// and with the surface face already below it (`tau_factor * tau_base >
/// surf_avg_tau`: the outer cell alone).
#[test]
fn eval_ledd_matches_the_frozen_port_bit_for_bit() {
    let m = 1.35 * M_SUN;
    let tau_base = 2.0 / 3.0;
    let mut cut_cells = Vec::new();
    for (kap0, tau_factor) in [
        (0.2, 1.0),
        (2e-4, 1.0),
        (1e-11, 1.0),
        (0.2, 300.0),
        (5e-5, 100.0),
    ] {
        let s = star(40, 1e9, |k| kap0 * (1.0 + 0.05 * k as f64));
        let want = frozen(&s, m, tau_factor, tau_base);
        let (r, dm, kap, rc) = &s;
        let got = eval_ledd_with::<Exact>(
            dm,
            kap,
            r,
            *rc,
            m,
            STANDARD_CGRAV,
            tau_factor * tau_base,
            SURF_AVG_TAU,
        )
        .unwrap();
        assert!(want > 0.0 && want.is_finite());
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "kap0 {kap0} tf {tau_factor}"
        );
        // Which cells the average took: the outer one alone, all, or part
        // (the mass-weighted mean of 4 pi c G m / kap over the first n).
        let x = |k: usize| {
            4.0 * std::f64::consts::PI
                * spyres_next_star::consts::C_LIGHT
                * STANDARD_CGRAV
                * m
                / kap[k]
        };
        let mean = |n: usize| {
            let w: f64 = dm[..n].iter().sum();
            (0..n).map(|k| dm[k] * x(k)).sum::<f64>() / w
        };
        let n = (1..=kap.len())
            .find(|&n| (mean(n) - got).abs() <= 1e-13 * got)
            .expect("a prefix of the cells");
        cut_cells.push(n);
    }
    assert_eq!(cut_cells[0], 1);
    assert_eq!(cut_cells[3], 1);
    assert_eq!(cut_cells[2], 40);
    assert!(cut_cells[1] > 1 && cut_cells[1] < 40, "{cut_cells:?}");
    // tau_factor 100 (wd_he_shell_ignition): the face at 66.7, some cells.
    assert!(cut_cells[4] > 1 && cut_cells[4] < 40, "{cut_cells:?}");
}

/// `cgrav <= 0` gives `0` (`star_utils.f90:1780`); unequal arrays are
/// refused.
#[test]
fn eval_ledd_returns_zero_without_gravity_and_refuses_bad_input() {
    let (r, dm, kap, rc) = star(5, 1e9, |_| 0.2);
    assert_eq!(
        eval_ledd_with::<Exact>(&dm, &kap, &r, rc, M_SUN, 0.0, 1.0, 100.0)
            .unwrap(),
        0.0
    );
    assert!(eval_ledd_with::<Exact>(
        &dm,
        &kap[..4],
        &r,
        rc,
        M_SUN,
        STANDARD_CGRAV,
        1.0,
        100.0
    )
    .is_err());
}

/// The override: a super-Eddington wind larger than the loss replaces the
/// rate (accretion too), capped by a positive `max_wind`; a smaller one,
/// or none, leaves it.
#[test]
fn the_super_eddington_wind_replaces_a_smaller_rate_capped_by_max_wind() {
    let yr = M_SUN / YEAR;
    // Accretion 1e-9 Msun/yr and a wind of 1e-6 Msun/yr: the wind.
    assert_eq!(
        super_eddington_override(1e-9 * yr, 1e-6 * yr, 0.0),
        -1e-6 * yr
    );
    // Capped at max_wind 1e-7.
    assert_eq!(
        super_eddington_override(1e-9 * yr, 1e-6 * yr, 1e-7),
        -1e-7 * yr
    );
    // A larger loss stays.
    assert_eq!(
        super_eddington_override(-1e-5 * yr, 1e-6 * yr, 0.0),
        -1e-5 * yr
    );
    // No wind: the rate stays.
    assert_eq!(super_eddington_override(1e-9 * yr, 0.0, 1e-7), 1e-9 * yr);
}
