// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `lib.rs`.

use crate::search::{driver as search_driver, simplex, track_extras};
use crate::*;
use spyres_math::pow;

#[test]
fn test_surface_effect_corrections_recover_upstream_synthetic_targets() {
    // Exact synthetic target recovery test from
    // `astero/test_suite/surface_effects/src/run_star_extras.f90:194-245`
    // and `targets.inc` (`perfect_tol = 1.0e-12`).
    let target_a3 = -1.979_289_417_129_323_8e-18;
    let target_b1 = -5.125_972_793_567_201_1e-5;
    let target_b3 = -1.446_307_489_879_336_1e-18;
    let target_p0 = -6.157_582_281_235_104_2;
    let target_p1 = 4.342_864_640_344_271_4;
    let target_s0 = -4.380_735_022_728_040_1e-3;
    let target_s1 = 7.143_783_592_158_950_3;

    let nu_max = 3090.0_f64;
    let l0_freqs: Vec<f64> =
        (14..=25).map(|n| 135.0 * (f64::from(n) + 1.45)).collect();
    let l0_inertias: Vec<f64> = l0_freqs
        .iter()
        .map(|&f| 1.0e-7 * spyres_math::exp((3100.0 - f) / 1000.0))
        .collect();
    let sigmas = vec![0.15_f64; l0_freqs.len()];

    // 1. Ball & Gizon (2014) 1-term cubic
    let obs_cubic: Vec<f64> = l0_freqs
        .iter()
        .zip(&l0_inertias)
        .map(|(&f, &e)| f + target_a3 * (f * f * f) / e)
        .collect();
    let (corr_cubic, a3_fit) =
        eval_cubic_corr(&obs_cubic, &sigmas, &l0_freqs, &l0_inertias, 1.0);
    assert!((a3_fit / target_a3 - 1.0).abs() < 1.0e-12);
    for (c, o) in corr_cubic.iter().zip(&obs_cubic) {
        assert!((c - o).abs() < 1.0e-11);
    }

    // 2. Ball & Gizon (2014) 2-term combined
    let obs_comb: Vec<f64> = l0_freqs
        .iter()
        .zip(&l0_inertias)
        .map(|(&f, &e)| f + (target_b1 / f + target_b3 * (f * f * f)) / e)
        .collect();
    let (corr_comb, b3_fit, b1_fit) =
        eval_combined_corr(&obs_comb, &sigmas, &l0_freqs, &l0_inertias, 1.0);
    assert!((b3_fit / target_b3 - 1.0).abs() < 1.0e-12);
    assert!((b1_fit / target_b1 - 1.0).abs() < 1.0e-12);
    for (c, o) in corr_comb.iter().zip(&obs_comb) {
        assert!((c - o).abs() < 1.0e-11);
    }

    // 3. Ball & Gizon (2017) power-law
    let obs_pl: Vec<f64> = l0_freqs
        .iter()
        .map(|&f| f + target_p0 * pow(f / nu_max, target_p1))
        .collect();
    let (_, p0_fit, p1_fit) = eval_power_law_corr(
        &obs_pl,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &l0_freqs,
        &l0_inertias,
        nu_max,
        1.0,
    );
    assert!((p0_fit / target_p0 - 1.0).abs() < 1.0e-12);
    assert!((p1_fit / target_p1 - 1.0).abs() < 1.0e-12);

    // 4. Sonoi et al. (2015) modified Lorentzian
    let obs_sonoi: Vec<f64> = l0_freqs
        .iter()
        .map(|&f| {
            f + target_s0
                * nu_max
                * (1.0 - 1.0 / (1.0 + pow(f / nu_max, target_s1)))
        })
        .collect();
    let (_, s0_fit, s1_fit) = eval_sonoi_corr(
        &obs_sonoi,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &l0_freqs,
        &l0_inertias,
        nu_max,
        1.0,
    );
    assert!((s0_fit / target_s0 - 1.0).abs() < 1.0e-12);
    assert!((s1_fit / target_s1 - 1.0).abs() < 1.0e-12);
}

#[test]
fn test_nelder_mead_and_powell_quadratic_optimizers_recover_minimum() {
    let target = [1.02_f64, 0.275_f64];
    let (x_nm, f_nm, _) = nelder_mead_minimize(
        &[1.0, 0.25],
        &[0.8, 0.20],
        &[1.3, 0.35],
        300,
        1.0e-7,
        1.0e-7,
        1.0e-12,
        0.0,
        |x| {
            spyres_math::pow2(x[0] - target[0])
                + 10.0 * spyres_math::pow2(x[1] - target[1])
        },
    );
    assert!(f_nm < 1.0e-10);
    assert!((x_nm[0] - target[0]).abs() < 1.0e-5);
    assert!((x_nm[1] - target[1]).abs() < 1.0e-5);

    let (x_pq, f_pq, _) = powell_quadratic_minimize(
        &[1.0, 0.25],
        &[0.8, 0.20],
        &[1.3, 0.35],
        200,
        0.45,
        1.0e-6,
        |x| {
            spyres_math::pow2(x[0] - target[0])
                + 10.0 * spyres_math::pow2(x[1] - target[1])
        },
    );
    assert!(f_pq < 1.0e-10);
    assert!((x_pq[0] - target[0]).abs() < 1.0e-5);
    assert!((x_pq[1] - target[1]).abs() < 1.0e-5);
}

#[test]
fn test_fidelity3_radial_only_surface_corr_and_ratio_interpolators() {
    let nu_max = 3090.0_f64;
    let l0_freqs: Vec<f64> =
        (18..=22).map(|n| 135.0 * (f64::from(n) + 1.45)).collect();
    let l0_inertias = vec![1.0e-7_f64; l0_freqs.len()];
    let sigmas = vec![0.10_f64; l0_freqs.len()];

    let target_a = -4.5_f64;
    let target_b = 4.2_f64;
    let l0_obs: Vec<f64> = l0_freqs
        .iter()
        .map(|&f| f + target_a * pow(f / nu_max, target_b))
        .collect();
    let (corr_ro, a_ro, b_ro) = eval_power_law_corr_radial_only(
        &l0_obs,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &l0_freqs,
        &l0_inertias,
        nu_max,
        1.0,
    )
    .expect("pure l=0 power_law radial_only");
    assert!((a_ro - target_a).abs() < 1.0e-10);
    assert!((b_ro - target_b).abs() < 1.0e-10);
    for (c, o) in corr_ro.iter().zip(&l0_obs) {
        assert!((c - o).abs() < 1.0e-9);
    }
    let mut nonradial_f = l0_freqs.clone();
    nonradial_f.push(l0_freqs[0] + 62.0);
    let mut nonradial_i = l0_inertias.clone();
    nonradial_i.push(1.0e-7_f64);
    let pl_err = eval_power_law_corr_radial_only(
        &l0_obs,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &nonradial_f,
        &nonradial_i,
        nu_max,
        1.0,
    )
    .expect_err("non-radial power_law radial_only must error (#1414)");
    assert!(pl_err.to_string().contains("#1414"), "{pl_err}");

    let l1_freqs: Vec<f64> = l0_freqs.iter().map(|&f| f + 62.0).collect();
    let l2_freqs: Vec<f64> = l0_freqs[1..].iter().map(|&f| f - 9.0).collect();
    let l2_sigmas = vec![0.10_f64; l2_freqs.len()];
    let (r02, sig_r02) = eval_frequency_ratios_r02(
        &l0_freqs, &sigmas, &l1_freqs, &sigmas, &l2_freqs, &l2_sigmas,
    );
    assert_eq!(r02.len(), l0_freqs.len() - 1);
    for (&r, &s) in r02.iter().zip(&sig_r02) {
        assert!((r - 9.0 / 135.0).abs() < 1.0e-12);
        assert!(s > 0.0);
    }

    let mid_f = 0.5 * (l0_freqs[1] + l0_freqs[2]);
    let r02_interp =
        interpolate_ratio_r02(mid_f, &l0_freqs, &r02, &sig_r02, l0_freqs.len());
    assert!((r02_interp - 9.0 / 135.0).abs() < 1.0e-12);
    let r010_interp = interpolate_ratio_r010(mid_f, &l0_freqs[1..], &r02);
    assert!((r010_interp - 9.0 / 135.0).abs() < 1.0e-12);
}

/// A failed track is `Ok(1e99)` and the search goes on
/// (`astero_run_support.f90:749-753`); an `Err` winds the search down.
#[test]
fn test_simplex_failed_track_continues_and_error_aborts() {
    use spyres_star::StarError;
    let run = |fail: Result<f64, StarError>| {
        let mut calls = 0_usize;
        let r = simplex::try_simplex_minimize_with_budget(
            &[1.0, 1.7],
            &[0.0, 0.0],
            &[2.0, 3.0],
            8,
            30,
            1.0e-10,
            1.0e-10,
            0.0,
            0.0,
            false,
            false,
            1_074_698_122,
            |x| {
                calls += 1;
                if calls == 3 {
                    return fail.clone();
                }
                Ok(spyres_math::pow2(x[0] - 0.9)
                    + spyres_math::pow2(x[1] - 1.8))
            },
        );
        (r, calls)
    };
    let (r, n) = run(Ok(track_extras::FAILED_TRACK_CHI2));
    assert!(r.is_ok(), "{r:?}");
    assert!(n > 3, "the search must continue past a failed track: {n}");
    let (r, n) = run(Err(StarError::InvalidInput(String::from("bad"))));
    assert!(r.is_err());
    assert!(n <= 4, "an error winds the search down: {n}");
}

#[test]
fn test_simplex_budget_preserves_unclamped_first_param_and_itermax() {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    let (x_best, f_best, evals) = simplex::try_simplex_minimize_with_budget(
        &[1.00, 1.70],
        &[1.24, 1.50],
        &[1.32, 1.90],
        2,
        5,
        1.0e-10,
        1.0e-10,
        0.0,
        0.0,
        false,
        false,
        1_074_698_122,
        |x| {
            pts.push((x[0], x[1]));
            // Mirrors upstream 7-eval simplex trajectory where expand
            // fails with 1e99 and inside contraction succeeds.
            let val = if x[0] < 0.97 {
                track_extras::FAILED_TRACK_CHI2
            } else {
                spyres_math::pow2(x[0] - 0.98)
                    + spyres_math::pow2(x[1] - 1.80)
                    + 0.046
            };
            Ok(val)
        },
    )
    .expect("simplex with enforce_bounds=false succeeds");
    assert!((pts[0].0 - 1.00).abs() < 1.0e-15);
    assert!((pts[0].1 - 1.70).abs() < 1.0e-15);
    assert!((pts[1].0 - 1.02).abs() < 1.0e-15);
    assert!((pts[2].1 - 1.80).abs() < 1.0e-15);
    // Iter 1 does reflect + expand (5 evals); Iter 2 runs because
    // `num_evals == 5 <= max_evals` (`mod_simplex.f90:127`), taking 7 evals.
    assert_eq!(evals, 7);
    assert!((x_best[0] - 0.98).abs() < 1.0e-12);
    assert!((x_best[1] - 1.80).abs() < 1.0e-12);
    assert!((f_best - 0.046).abs() < 1.0e-12);
}

#[test]
fn test_failed_track_scores_1e99() {
    let ctrl = spyres_star::StarControls::default();
    let job = spyres_star::StarJobControls::default();
    let model = spyres_star::load_zams_model(ctrl, job)
        .expect("1 Msun ZAMS for sentinel check");
    let failed = search_driver::failed_sample_result(
        &model,
        AsteroSearchControls::default().first_params(),
        1,
    )
    .expect("failed_sample_result");
    assert_eq!(failed.chi2, 1.0e99);
    assert_eq!(failed.chi2_seismo, 1.0e99);
    assert_eq!(failed.chi2_spectro, 1.0e99);
    assert!(failed.model_freqs.iter().all(Vec::is_empty));
}

#[test]
fn test_newuoa_minimize_recovers_convex_quadratic() {
    let target = [1.02_f64, 0.275_f64];
    let (x_nw, f_nw, evals) = newuoa_minimize(
        &[1.0, 0.25],
        &[0.8, 0.20],
        &[1.3, 0.35],
        200,
        0.2,
        1.0e-6,
        |x| {
            spyres_math::pow2(x[0] - target[0])
                + 10.0 * spyres_math::pow2(x[1] - target[1])
        },
    );
    assert!(evals > 0 && f_nw < 1.0e-10);
    assert!((x_nw[0] - target[0]).abs() < 1.0e-5);
    assert!((x_nw[1] - target[1]).abs() < 1.0e-5);
}

#[test]
fn test_eval_sonoi_corr_radial_only_recovers_synthetic_target() {
    let nu_max = 3090.0_f64;
    let l0_freqs: Vec<f64> =
        (16..=23).map(|n| 135.0 * (f64::from(n) + 1.45)).collect();
    let l0_inertias = vec![1.0e-7_f64; l0_freqs.len()];
    let sigmas = vec![0.10_f64; l0_freqs.len()];

    let target_s0 = -4.38e-3_f64;
    let target_s1 = 7.14_f64;
    let l0_obs: Vec<f64> = l0_freqs
        .iter()
        .map(|&f| {
            f + target_s0
                * nu_max
                * (1.0 - 1.0 / (1.0 + pow(f / nu_max, target_s1)))
        })
        .collect();
    let (corr_ro, s0_ro, s1_ro) = eval_sonoi_corr_radial_only(
        &l0_obs,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &l0_freqs,
        &l0_inertias,
        nu_max,
        1.0,
    )
    .expect("pure l=0 sonoi radial_only");
    assert!((s0_ro - target_s0).abs() < 1.0e-10);
    assert!((s1_ro - target_s1).abs() < 1.0e-10);
    for (c, o) in corr_ro.iter().zip(&l0_obs) {
        assert!((c - o).abs() < 1.0e-9);
    }
    let mut nonradial_f = l0_freqs.clone();
    nonradial_f.push(l0_freqs[0] + 62.0);
    let mut nonradial_i = l0_inertias.clone();
    nonradial_i.push(1.0e-7_f64);
    let sn_err = eval_sonoi_corr_radial_only(
        &l0_obs,
        &sigmas,
        &l0_freqs,
        &l0_inertias,
        &nonradial_f,
        &nonradial_i,
        nu_max,
        1.0,
    )
    .expect_err("non-radial sonoi radial_only must error (#1414)");
    assert!(sn_err.to_string().contains("#1414"), "{sn_err}");
}

#[test]
fn spcout_adi_gyre_mode_info_and_inlist_depth_and_unit_bobyqa_work() {
    use crate::inlist::parser::parse_astero_search_controls_from_file;
    use crate::pulse::adipls_support::spcout_adi;
    use crate::pulse::gyre_support::{
        num_string, save_gyre_mode_info, OscResult,
    };
    use crate::search::powell_grid::try_bobyqa_mesa_unit_bounds;
    use spyres_adipls::{Csummm, ObsSt};
    use spyres_star::InlistLoadOptions;

    assert_eq!(num_string(42, 4), "0042");

    let tmp_dir = std::env::temp_dir()
        .join(format!("spyres_astero_m6b2_unit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    // 1. `save_gyre_mode_info` triggers at `save_mode_model_number == 0` with `0pe` (`e20.10`).
    let g_path = tmp_dir.join("gyre_mode0.data");
    save_gyre_mode_info(
        OscResult {
            el: 0,
            order: 12,
            em: 0,
            inertia: 1.25e-8,
            cyclic_freq: 2100.0,
            growth_rate: -3.5e-6,
        },
        0,
        0,
        0,
        12,
        &tmp_dir,
        "gyre_mode0.data",
    )
    .expect("save_gyre_mode_info");
    let g_txt = std::fs::read_to_string(&g_path).expect("read gyre mode");
    assert!(
        g_txt.contains("0.1250000000E-07"),
        "expected 0pe in:\n{g_txt}"
    );

    // 2. `spcout_adi` populates `OscResult` and writes ADIPLS mode file when matched.
    let mut obs = ObsSt([0.0; 10]);
    obs.0[0] = 1.0;
    obs.0[1] = 10.0;
    obs.0[2] = 2500.0;
    obs.0[3] = 0.5 / (4.0 * spyres_const::PI);
    let mut csummm = Csummm::zeroed();
    csummm.set_f64(38, 0.0).expect("set em_raw");
    let a_path = tmp_dir.join("adi_mode.data");
    let mut osc_store = Vec::new();
    let rec = spcout_adi(
        &obs,
        &csummm,
        &mut osc_store,
        &[0.0, 0.5, 1.0],
        &[0.0, 0.0, 0.25, 0.1, 1.0, 0.2],
        3,
        2,
        0,
        0,
        1,
        10,
        &a_path,
    )
    .expect("spcout_adi");
    assert_eq!(osc_store.len(), 1);
    assert_eq!((rec.el, rec.order), (1, 10));
    let a_txt = std::fs::read_to_string(&a_path).expect("read adi mode");
    assert!(
        a_txt.contains("0.5000000000E+00"),
        "expected 0pe in:\n{a_txt}"
    );

    // 3. Explicit custom inlist file & `level >= 10` cycle guard (`astero_def.f90:862-866`).
    let custom = tmp_dir.join("custom_controls.inlist");
    std::fs::write(
        &custom,
        "&astero_search_controls\n  search_type = 'bobyqa'\n  save_controls_filename = 'dumped.txt'\n/\n",
    )
    .expect("write custom inlist");
    let parsed = parse_astero_search_controls_from_file(
        &tmp_dir,
        "custom_controls.inlist",
        InlistLoadOptions::default(),
    )
    .expect("parse custom astero inlist");
    assert_eq!(parsed.search_type, "bobyqa");
    parsed
        .write_astero_search_controls(&tmp_dir, "")
        .expect("default filename fallback");
    assert!(tmp_dir.join("astero_search_controls.out").is_file());

    std::fs::write(
        tmp_dir.join("loop.inlist"),
        "&astero_search_controls\n  read_extra_astero_search_inlist(1) = .true.\n  extra_astero_search_inlist_name(1) = 'loop.inlist'\n/\n",
    )
    .expect("write loop");
    let loop_err = parse_astero_search_controls_from_file(
        &tmp_dir,
        "loop.inlist",
        InlistLoadOptions::default(),
    )
    .expect_err("depth >= 10 cycle must fail");
    assert!(loop_err.to_string().contains("level"));

    // 4. `do_bobyqa_or_newuoa` unit box `[0, 1]^n` recovers optimum in `[first, max]`.
    let (xb, fb, _) = try_bobyqa_mesa_unit_bounds(
        &[1.0, 0.25],
        &[0.8, 0.20],
        &[1.3, 0.35],
        200,
        0.45,
        1.0e-6,
        |x| {
            Ok(spyres_math::pow2(x[0] - 1.15)
                + 10.0 * spyres_math::pow2(x[1] - 0.30))
        },
    )
    .expect("bobyqa [0,1]");
    assert!(fb < 1.0e-10);
    assert!((xb[0] - 1.15).abs() < 1.0e-5 && (xb[1] - 0.30).abs() < 1.0e-5);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
