// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `diffusion_smoothness` (literal vs 3-point stencil) and the
//! shared read-only `gyre_in_mesa` finish-step hook (`#2555`, `#2561`).

use spyres_extras_next::{
    build_gyre_model, diffusion_smoothness_metrics, format_mode_row,
    mode_matches_target, CaseValues, DiffusionSmoothness, GyreInMesa,
    SMOOTHNESS_LIMIT,
};
use spyres_next_astero::gyre::compute_grad_t_and_brunt_n2;
use spyres_next_engine::micro::{EosOut, Field, KapOut, NetOut, NeuOut};
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_star::hooks::{
    CheckVerdict, EndView, FinishView, GyreAux, StarHooks,
};
use spyres_next_star::mlt::{
    Convection, Criterion, MltOption, ZetaForm, HENYEY_NU, HENYEY_Y,
};
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::run::HistoryRow;
use spyres_next_star::species::Species;

struct MapVals<'a>(&'a [(&'a str, &'a str)]);

impl CaseValues for MapVals<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_owned())
    }
}

fn field(vals: Vec<f64>) -> Field {
    let n = vals.len();
    Field {
        val: vals,
        d_ln_rho: vec![0.0; n],
        d_ln_t: vec![0.0; n],
    }
}

fn test_star() -> (State, Species, Derived, NetOut, Convection) {
    let nz = 4;
    let mut x = SpeciesMajor::zeros(2, nz);
    for k in 0..nz {
        x.set(0, k, 0.7);
        x.set(1, k, 0.3);
    }
    let state = State {
        ln_rho: vec![1.0_f64.ln(), 2.0_f64.ln(), 5.0_f64.ln(), 10.0_f64.ln()],
        ln_t: vec![
            5.0e6_f64.ln(),
            6.5e6_f64.ln(),
            8.0e6_f64.ln(),
            1.0e7_f64.ln(),
        ],
        ln_r: vec![
            6.0e10_f64.ln(),
            4.5e10_f64.ln(),
            3.0e10_f64.ln(),
            1.5e10_f64.ln(),
        ],
        lum: vec![3.8e33, 3.6e33, 3.0e33, 1.5e33],
        dm: vec![2.0e32, 3.0e32, 4.0e32, 5.0e32],
        x,
        ..State::default()
    };
    let species = Species::new(
        vec!["h1".to_owned(), "he4".to_owned()],
        vec![1.0, 4.0],
        vec![1.0, 2.0],
    )
    .expect("species");
    let derived = Derived {
        eos: EosOut {
            ln_p: field(vec![
                1.0e15_f64.ln(),
                3.0e15_f64.ln(),
                1.0e16_f64.ln(),
                3.0e16_f64.ln(),
            ]),
            e: field(vec![1.0e15; nz]),
            s: field(vec![1.0e9; nz]),
            grad_ad: field(vec![0.4; nz]),
            cp: field(vec![3.0e8; nz]),
            gamma1: field(vec![5.0 / 3.0; nz]),
            chi_rho: field(vec![1.0; nz]),
            chi_t: field(vec![1.0; nz]),
            delta: field(vec![1.0; nz]),
        },
        kap: KapOut {
            kap: Field {
                val: vec![0.5, 0.6, 0.7, 0.8],
                d_ln_rho: vec![0.1; nz],
                d_ln_t: vec![-2.5; nz],
            },
        },
        neu: NeuOut {
            eps_neu: field(vec![0.0; nz]),
        },
        ..Derived::default()
    };
    let net = NetOut {
        eps_nuc: Field {
            val: vec![0.0, 1.0, 5.0, 15.0],
            d_ln_rho: vec![0.0, 1.0, 1.0, 1.0],
            d_ln_t: vec![0.0, 4.0, 4.0, 4.0],
        },
        ..NetOut::default()
    };
    let conv = Convection {
        alpha: 2.0,
        criterion: Criterion::Schwarzschild,
        schwarzschild_small_d_limit: None,
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option: MltOption::Radiative,
        zeta_form: ZetaForm::default(),
    };
    (state, species, derived, net, conv)
}

#[test]
fn diffusion_smoothness_distinguishes_literal_bug_from_3pt_stencil() {
    // Linear ramp: 3-point second difference is identically 0, while MESA's
    // literal loop reduces to a first difference: 0.5*|n2(nz-2)-n2(nz)|/n2(nz)
    // on the first step and 0.5*|n2(k)-n2(k+1)|/n2(k+1) thereafter.
    let n2: Vec<f64> = (0..200).map(|i| 1.0 + 0.01 * f64::from(i)).collect();
    let m = diffusion_smoothness_metrics(&n2).expect("metrics");
    let mut want_lit = 0.5 * (n2[197] - n2[199]).abs() / n2[199];
    for k0 in (49..=196).rev() {
        want_lit += 0.5 * (n2[k0] - n2[k0 + 1]).abs() / n2[k0 + 1];
    }
    want_lit /= 150.0;
    assert_eq!(m.count, 149);
    assert!(m.stencil_3pt <= 1.0e-14, "stencil={}", m.stencil_3pt);
    assert!(m.stencil_good);
    assert!((m.literal - want_lit).abs() <= 1.0e-15, "lit={}", m.literal);
    assert!(m.literal_good);
    assert_eq!(SMOOTHNESS_LIMIT, 5.0e-2);

    // Exponential ramp exp(0.15*i): literal first difference ~0.5*(1-e^-0.15)
    // (~0.070 > 5e-2, BAD), while 3-point stencil ~0.5*(cosh(0.15)-1)
    // (~0.0056 < 5e-2, GOOD).
    let steep: Vec<f64> =
        (0..200).map(|i| (0.15 * f64::from(i)).exp()).collect();
    let ms = diffusion_smoothness_metrics(&steep).expect("steep metrics");
    assert!(ms.stencil_3pt < SMOOTHNESS_LIMIT && ms.stencil_good);
    assert!(ms.literal > SMOOTHNESS_LIMIT && !ms.literal_good);

    // Constant array: both metrics are identically 0 (GOOD).
    let flat = vec![2.5; 200];
    let mf = diffusion_smoothness_metrics(&flat).expect("flat metrics");
    assert_eq!(mf.literal, 0.0);
    assert_eq!(mf.stencil_3pt, 0.0);
    assert!(mf.literal_good && mf.stencil_good);

    let mut hook = DiffusionSmoothness::from_values(&MapVals(&[(
        "x_integer_ctrl(1)",
        "1",
    )]))
    .expect("parse");
    assert_eq!(hook.part, 1);

    // after_evolve verdict: unavailable -> Failed, steep (BAD literal) ->
    // Failed, linear (GOOD literal) -> Passed.
    let (state, species, _, _, _) = test_star();
    let report = Report::new(&state, &species, &[], ReportControls::default());
    let unavail = EndView {
        state: &state,
        species: &species,
        report: &report,
        stop: "max_age",
        brunt_n2_comp: None,
        end_diags: None,
    };
    let err_u = hook
        .after_evolve(&unavail)
        .expect("unavailable brunt_n2_comp returns ending")
        .expect("ending");
    assert_eq!(err_u.verdict, CheckVerdict::Failed);
    assert!(
        err_u.lines[0].contains("0 checked") && err_u.lines[0].contains("BAD"),
        "{}",
        err_u.lines[0]
    );

    let bad_view = EndView {
        brunt_n2_comp: Some(&steep),
        ..unavail
    };
    let err_b = hook
        .after_evolve(&bad_view)
        .expect("literal >= 5e-2 returns ending even when stencil_3pt < 5e-2")
        .expect("ending");
    assert_eq!(err_b.verdict, CheckVerdict::Failed);
    assert!(err_b.lines[0].contains("BAD"), "{}", err_b.lines[0]);

    let good_view = EndView {
        brunt_n2_comp: Some(&n2),
        ..unavail
    };
    let ok_end = hook
        .after_evolve(&good_view)
        .expect("literal < 5e-2 must pass")
        .expect("ending");
    assert_eq!(ok_end.verdict, CheckVerdict::Passed);
    assert!(ok_end.lines[0].contains("GOOD"), "{:?}", ok_end.lines);
    assert!(
        ok_end.lines[1].contains("note (not verdict)"),
        "{:?}",
        ok_end.lines
    );
}

#[test]
fn gyre_in_mesa_target_matching_and_read_only_parsing() {
    assert!(mode_matches_target(1.01e-4, 0.0, 1.0e-4, 0.0));
    assert!(!mode_matches_target(1.05e-4, 0.0, 1.0e-4, 0.0));
    assert!(mode_matches_target(1.01e-4, 1.0e-2, 1.0e-4, 1.0));
    assert!(!mode_matches_target(1.01e-4, -1.0e-2, 1.0e-4, 1.0));

    let (row, matched) = format_mode_row(10, -2, 1.0e-4, 1.0e-6, 1.0e-4, 10.0);
    assert!(matched);
    assert!(row.contains("10") && row.contains("-2"), "{row}");

    let vals = MapVals(&[
        ("x_integer_ctrl(1)", "10"),
        ("x_integer_ctrl(2)", "3"),
        ("x_integer_ctrl(3)", "1"),
        ("x_ctrl(1)", "0.6d-4"),
        ("x_ctrl(2)", "0.3d4"),
    ]);
    let g = GyreInMesa::from_values(false, &vals).expect("parse gyre");
    assert_eq!(g.step_interval, 10);
    assert_eq!(g.max_modes, 3);
    assert_eq!(g.mode_l, 1);
    assert!((g.freq_target_hz - 0.6e-4).abs() <= 1.0e-18);
    assert!((g.growth_lim_days - 0.3e4).abs() <= 1.0e-12);
    assert!(g.wants_gyre_step(10));
    assert!(g.wants_gyre_step(20));
    assert!(!g.wants_gyre_step(15));
    assert!(g.declaration().redo.is_empty());
    assert!(g.declaration().redo_or_retry.is_empty());
}

#[test]
fn gyre_in_mesa_refuses_missing_gyre_aux() {
    let (state, species, derived, net, _) = test_star();
    let row = HistoryRow::default();
    let report = Report::new(&state, &species, &[], ReportControls::default());
    let view = FinishView {
        state: &state,
        species: &species,
        derived: &derived,
        net: &net,
        row: &row,
        report: &report,
        pulse: None,
        gyre_aux: None,
        drag_energy_total: None,
    };
    let err = build_gyre_model(&view).expect_err("must refuse missing aux");
    assert!(err.contains("gyre_aux"), "unexpected error: {err}");
}

#[test]
fn gyre_in_mesa_builds_schema_120_reusing_astero_with_real_columns() {
    let (state, species, derived, net, conv) = test_star();
    let brunt_b = vec![0.0, 0.05, 0.12, 0.20];
    let eps_grav = vec![1.0, 2.0, 3.0, 4.0];
    let omega_rot = vec![1.0e-5, 1.5e-5, 2.0e-5, 2.5e-5];
    let r_phot_cm = 6.1e10;
    let row = HistoryRow::default();
    let report = Report::new(&state, &species, &[], ReportControls::default());
    let view = FinishView {
        state: &state,
        species: &species,
        derived: &derived,
        net: &net,
        row: &row,
        report: &report,
        pulse: None,
        gyre_aux: Some(GyreAux {
            brunt_b: &brunt_b,
            conv,
            r_phot_cm,
            eps_grav: Some(&eps_grav),
            omega_rot: Some(&omega_rot),
        }),
        drag_energy_total: None,
    };
    let model = build_gyre_model(&view).expect("schema-120 model");
    assert_eq!(model.version, 120);
    assert_eq!(model.global_data[1], r_phot_cm);
    // `keep_surface_point = false`, `add_center_point = false` (`#2490`):
    // nz - 1 = 3 interior faces (surface-first indices 3, 2, 1).
    assert_eq!(model.point_data.len(), 3);
    assert!(model.point_data.iter().all(|r| r.len() == 19));

    let (want_grad_t, want_n2, _) =
        compute_grad_t_and_brunt_n2(&state, &derived, conv, &brunt_b, 0.0, 1.0);
    // Centre-to-surface order: point_data[0] is surface-first index 3 and
    // point_data[2] is surface-first index 1 (MESA face k = 2).
    for (j, k) in (1..4).rev().enumerate() {
        assert_eq!(model.point_data[j][6].to_bits(), want_grad_t[k].to_bits());
        assert_eq!(model.point_data[j][7].to_bits(), want_n2[k].to_bits());
        assert_eq!(model.point_data[j][18].to_bits(), omega_rot[k].to_bits());
    }
    assert!(
        model.point_data[0][7] != 0.0 && model.point_data[0][7].is_finite(),
        "expected non-zero brunt_N2, got {}",
        model.point_data[0][7]
    );
    assert!(
        model.point_data.iter().any(|r| r[17] != 0.0),
        "expected non-zero face-interpolated eps_grav"
    );

    // `#2490`: with `r_phot_cm == r_surf` (tau_factor = 1), `build_gyre_model`
    // drops surface face `k = 0` so `nn == nz - 1` and `x_outer < 1.0` matches
    // surface-first face index `1` (MESA `k = 2`).
    let r_surf = state.ln_r[0].exp();
    let r_face_k2 = state.ln_r[1].exp();
    let view_surf = FinishView {
        gyre_aux: Some(GyreAux {
            r_phot_cm: r_surf,
            ..view.gyre_aux.expect("gyre_aux")
        }),
        ..view
    };
    let model_surf = build_gyre_model(&view_surf).expect("schema-120 model");
    assert_eq!(model_surf.point_data.len(), state.n_zones() - 1);
    let outer = model_surf.point_data.last().expect("outermost point");
    let x_outer = outer[0] / model_surf.global_data[1];
    assert!(x_outer < 1.0, "expected x_outer < 1.0, got {x_outer}");
    assert!((outer[0] - r_face_k2).abs() <= 1.0e-12 * r_face_k2);
    assert!((x_outer - r_face_k2 / r_surf).abs() <= 1.0e-14);
}
