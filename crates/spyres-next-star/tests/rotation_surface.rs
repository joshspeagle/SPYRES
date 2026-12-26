// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's surface averages of rotation (`set_surf_avg_rotation_info`,
//! `#2225`, rotation slice S2 step 2) against the frozen engine bit for
//! bit, and their refusals.

use spyres_next_num::Exact;
use spyres_next_star::consts::FOUR_PI;
use spyres_next_star::rotation::fp_ft;
use spyres_next_star::rotation_surface::{
    surf_avg_rotation, SurfAvgRotation, SurfAvgWindow, SurfaceProfile,
};
use spyres_star::io::report::set_surf_avg_rotation_info;
use spyres_star::{
    load_zams_model, set_hydro_vars, set_rotation_info,
    use_xh_to_update_i_rot_and_j_rot, StarControls, StarJobControls, StarModel,
};

/// The frozen engine's 1 Msun rotating ZAMS model (`omega` rising
/// linearly inward from `omega_surf` to `2 omega_surf`, rad s^-1).
fn frozen_rotating(omega_surf: f64, win: Option<(f64, f64)>) -> StarModel {
    let mut controls = StarControls {
        rotation_flag: true,
        ..StarControls::default()
    };
    controls.initial_mass = 1.0;
    controls.initial_z = 0.02;
    controls.zbase = 0.02;
    if let Some((lo, hi)) = win {
        controls.output.surf_avg_tau_min = lo;
        controls.output.surf_avg_tau = hi;
    }
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    let nz = model.nz;
    #[allow(clippy::cast_precision_loss)]
    for (k, w) in model.omega.iter_mut().enumerate().take(nz) {
        *w = omega_surf * (1.0 + k as f64 / (nz - 1) as f64);
    }
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// The ten averages the `#181` fix leaves alone (all but the opacity).
fn bits(a: &SurfAvgRotation) -> [u64; 10] {
    [
        a.omega,
        a.omega_crit,
        a.w_div_w_crit,
        a.j_rot,
        a.v_rot,
        a.v_crit,
        a.v_div_v_crit,
        a.lrad_div_ledd,
        a.log_t,
        a.log_rho,
    ]
    .map(f64::to_bits)
}

/// The cells the second loop adds (`:663-737`), counted as it walks them.
fn cells_in_window(p: &SurfaceProfile<'_>, w: SurfAvgWindow) -> usize {
    let (mut tau, mut n) = (p.tau_surface, 0);
    for k in 0..p.dm.len() - 1 {
        let rmid = 0.5 * (p.r_equatorial[k] + p.r_equatorial[k + 1]);
        let dtau = p.dm[k] * p.opacity[k] / (FOUR_PI * rmid * rmid);
        if tau + dtau > w.tau_min {
            n += 1;
        }
        tau += dtau;
        if n > 0 && tau >= w.tau_max {
            break;
        }
    }
    n
}

/// Departure from MESA (`#181`): MESA's opacity average adds each of the
/// window's `n` terms `a_i = dm_i kap_i` twice, this crate's once, so
/// MESA's value is twice ours up to rounding. Bound: the products `a_i`
/// round the same on both sides; recursive summation of `N` positive terms
/// errs by at most `(N - 1) u` times their sum (to first order in
/// `u = 2^-53`), so ours (`N = n`) by `(n - 1) u A` and MESA's (`N = 2n`,
/// sum `2A`) by `(2n - 1) u 2A`; doubling is exact, and the two divisions
/// by the same `dmsum` add `u` each. Relative to MESA's value:
/// `|2 ours - mesa| <= (3n - 1) u` to first order, taken here as
/// `3 (n + 1) u`.
fn assert_opacity_is_half_of_mesas(ours: f64, mesa: f64, n: usize) {
    #[allow(clippy::cast_precision_loss)]
    let bound = 3.0 * (n as f64 + 1.0) * f64::EPSILON / 2.0;
    let rel = ((2.0 * ours - mesa) / mesa).abs();
    assert!(n > 0 && ours > 0.0, "{n} cells, opacity {ours:e}");
    assert!(
        rel <= bound,
        "2 x ours {:e} vs MESA's {mesa:e}: {rel:e} > {bound:e} ({n} cells)",
        2.0 * ours
    );
}

/// The oracle: the frozen engine's `set_surf_avg_rotation_info` (after its
/// own `set_rotation_info(s, .true.)`) and [`surf_avg_rotation`] on the
/// model it leaves, with `r_equatorial` from this crate's [`fp_ft`] on the
/// model's stored `w`, agree in ten averages to the bit, and MESA's opacity
/// average is twice ours within the bound of
/// [`assert_opacity_is_half_of_mesas`] (`#181`), at two rotation rates and
/// with the default and a narrow window (the narrow one cuts inside a cell
/// at both ends).
#[test]
fn surface_averages_are_the_frozen_engines_bit_for_bit() {
    let mut seen = Vec::new();
    for (omega_surf, win) in
        [(1e-4, None), (3e-4, None), (1e-4, Some((3.0, 7.0)))]
    {
        let mut model = frozen_rotating(omega_surf, win);
        set_surf_avg_rotation_info(&mut model);
        let f = model.aux.surf_avg_rot;
        let want = SurfAvgRotation {
            omega: f.omega,
            omega_crit: f.omega_crit,
            w_div_w_crit: f.w_div_w_crit,
            j_rot: f.j_rot,
            v_rot: f.v_rot_cm_s,
            v_crit: f.v_crit_cm_s,
            v_div_v_crit: f.v_div_v_crit,
            lrad_div_ledd: f.lrad_div_ledd,
            opacity: f.opacity,
            log_t: f.log_t,
            log_rho: f.log_rho,
        };
        let nz = model.nz;
        assert!(model.cgrav[..nz].iter().all(|&g| g == model.cgrav[0]));
        let r_eq: Vec<f64> = (0..nz)
            .map(|k| fp_ft::<Exact>(model.r[k], model.aux.w_div_wc[k]).3)
            .collect();
        let p = SurfaceProfile {
            r: &model.r[..nz],
            m: &model.m_grav[..nz],
            omega: &model.omega[..nz],
            j_rot: &model.j_rot[..nz],
            r_equatorial: &r_eq,
            dm: &model.dm[..nz],
            t: &model.t[..nz],
            ln_t: &model.ln_t[..nz],
            ln_rho: &model.lnd[..nz],
            opacity: &model.opacity[..nz],
            rmid: &model.rmid[..nz],
            cgrav: model.cgrav[0],
            tau_surface: model.controls.tau_factor * model.tau_base,
        };
        let w = SurfAvgWindow {
            tau_min: model.controls.output.surf_avg_tau_min,
            tau_max: model.controls.output.surf_avg_tau,
        };
        let ours = surf_avg_rotation::<Exact>(&p, w).expect("ours");
        let n = cells_in_window(&p, w);
        assert_opacity_is_half_of_mesas(ours.opacity, want.opacity, n);
        eprintln!(
            "{omega_surf:e} {win:?}: {n} cells, 2 x opacity - MESA's = {:e}",
            2.0 * ours.opacity - want.opacity
        );
        assert_eq!(
            bits(&ours),
            bits(&want),
            "{omega_surf:e} {win:?}: {ours:?} vs {want:?}"
        );
        assert!(ours.v_div_v_crit > 0.0 && ours.v_div_v_crit < 1.0);
        assert!(ours.omega.is_finite() && ours.lrad_div_ledd > 0.0);
        seen.push(bits(&ours));
    }
    // Not vacuous: the rate moves omega; the window moves omega and the
    // Eddington ratio.
    assert_ne!(seen[0][0], seen[1][0], "the rate moves omega");
    assert_ne!(seen[0][0], seen[2][0], "the window moves omega");
    assert_ne!(seen[0][7], seen[2][7], "the window moves Lrad/Ledd");
    assert_ne!(seen[0][8], seen[2][8], "the window moves log T");
}

/// Fewer than two cells and arrays of different lengths are refused.
#[test]
fn surface_averages_refuse_short_and_mismatched_profiles() {
    const ONE: &[f64] = &[1.0];
    const TWO: &[f64] = &[1.0, 2.0];
    let p = |a: &'static [f64], b: &'static [f64]| SurfaceProfile {
        r: a,
        m: a,
        omega: a,
        j_rot: a,
        r_equatorial: a,
        dm: a,
        t: a,
        ln_t: a,
        ln_rho: a,
        opacity: b,
        rmid: a,
        cgrav: 1.0,
        tau_surface: 1.0,
    };
    let w = SurfAvgWindow::default();
    assert!(surf_avg_rotation::<Exact>(&p(ONE, ONE), w).is_err());
    assert!(surf_avg_rotation::<Exact>(&p(TWO, ONE), w).is_err());
}
