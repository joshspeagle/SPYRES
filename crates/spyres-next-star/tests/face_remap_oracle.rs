// SPDX-License-Identifier: GPL-3.0-or-later
//! The face remap of the convective speed (`#2225`, P4) against the frozen
//! engine's port of MESA's piecewise monotone cubic (`interp_pm` and
//! `interp_values`, `interp_1d/private/interp_1d_pm.f90`), which MESA's
//! remesh uses for `mlt_vc` (`star/private/mesh_adjust.f90:245-248,
//! 812-871`).
//!
//! MESA's abscissa is the fraction of the mass from the surface; the engine
//! takes the mass itself, so the two agree to round-off, not bit for bit.

use spyres_next_star::conv_speed::remap_faces;

/// A profile with a convective core, a gap and an envelope, the shape the
/// remesh meets.
fn profile(n: usize) -> (Vec<f64>, Vec<f64>) {
    let dm: Vec<f64> = (0..n)
        .map(|k| 1e30 * (1.0 + 0.5 * ((k as f64) * 0.37).sin()))
        .collect();
    let v: Vec<f64> = (0..n)
        .map(|k| {
            let q = k as f64 / n as f64;
            if q < 0.15 {
                2e4 * (0.15 - q) + 50.0 * ((k as f64) * 1.3).cos().abs()
            } else if q < 0.6 {
                0.0
            } else {
                1e5 * (q - 0.6) * (1.0 - q)
            }
        })
        .collect();
    (dm, v)
}

#[test]
fn face_remap_matches_the_frozen_monotone_cubic_to_round_off() {
    let n = 120;
    let (dm, v) = profile(n);
    let total: f64 = dm.iter().sum();
    // A new mesh: every old cell in three unequal parts.
    let new_dm: Vec<f64> = dm
        .iter()
        .flat_map(|m| [0.2 * m, 0.5 * m, 0.3 * m])
        .collect();
    let same = vec![None; new_dm.len()];
    let got = remap_faces(&dm, &v, &new_dm, &same).expect("remap");

    // MESA: nodes xq of the old faces plus the centre (value 0), the new
    // faces' xq.
    let xq = |dm: &[f64]| {
        let mut x = Vec::with_capacity(dm.len() + 1);
        let mut a = 0.0;
        for m in dm {
            x.push(a / total);
            a += m;
        }
        x
    };
    let mut x_old = xq(&dm);
    x_old.push(1.0);
    let mut f_old = v.clone();
    f_old.push(0.0);
    let coeffs = spyres_interp1d::api::interp_pm(&x_old, &f_old).expect("pm");
    let want =
        spyres_interp1d::api::interp_values(&x_old, &coeffs, &xq(&new_dm))
            .expect("values");
    let scale = v.iter().fold(0.0_f64, |a, b| a.max(*b));
    let mut worst = 0.0_f64;
    for (j, (g, w)) in got.iter().zip(&want).enumerate() {
        let w = w.max(0.0);
        let e = (g - w).abs() / scale;
        assert!(e <= 1e-12, "face {j}: {g:e} against {w:e}");
        worst = worst.max(e);
    }
    // Not vacuous: the new faces between old ones take the cubic, not a
    // line.
    let line: f64 = (0..n - 1)
        .map(|k| {
            let lin = 0.8 * v[k] + 0.2 * v[k + 1];
            (got[3 * k + 1] - lin).abs()
        })
        .fold(0.0, f64::max);
    assert!(line > 1e-6 * scale, "the remap is linear ({line:e})");
    eprintln!("largest difference {worst:e} of the largest speed");
}
