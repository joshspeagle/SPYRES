// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for read-only generic `s%` field lookup (`#1832`).

#![forbid(unsafe_code)]

use spyres_chem::NuclideCatalog;
use spyres_const::L_SUN;
use spyres_star::{
    star_field_catalog, star_get_field, FieldLookupError, StarControls,
    StarFieldValue, StarJobControls, StarModel,
};

fn build_synthetic_star() -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1 nuclide id");
    let he4 = cat.get_nuclide_index("he4").expect("he4 nuclide id");
    let job = StarJobControls {
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let mut controls = StarControls {
        tau_factor: 1.25,
        ..StarControls::default()
    };
    controls.output.need_to_set_history_names_etc = true;
    let mut model = StarModel::new(4, vec![h1, he4], job, controls);
    model.star_age = 1.234_567_89e9;
    model.time_sec = 86_400.0 * 100.0;
    model.dt = 86_400.0 * 2.5;
    model.mstar_dot = -1.0e20;
    model.model_number = 42;
    model.mstar = 1.988_409_87e33;
    model.lum = vec![2.5 * L_SUN, 2.0 * L_SUN, 1.5 * L_SUN, 1.0 * L_SUN];
    model.ln_r = vec![24.9, 24.5, 24.0, 23.0];
    model.lnd = vec![-16.0, -8.0, -2.0, 4.0];
    model.ln_t = vec![8.6, 11.0, 14.0, 16.5];
    model.ln_t_start = vec![8.5, 10.9, 13.9, 16.4];
    model.ln_peos = vec![10.0, 18.0, 26.0, 38.0];
    model.tau = vec![0.66, 2.0, 10.0, 1.0e8];
    model.dq = vec![0.1, 0.2, 0.3, 0.4];
    model.xa = vec![0.7, 0.3, 0.65, 0.35, 0.5, 0.5, 0.2, 0.8];
    model.aux.total_energy_integrals_start =
        Some([1.0e48, -2.0e48, 3.0e45, 4.0e45, 5.0e44, -9.9e47]);
    model.aux.rate_factors = Some((7, vec![1.0, 1.25, 0.5]));
    model.aux.step_hist.xtra[0] = 1.0;
    model.aux.mixing.cz_bot_mass = vec![0.2, 0.8];
    model.aux.r_equatorial = vec![7.0e10, 6.0e10, 5.0e10, 4.0e10];
    model.aux.kap_frac = vec![
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.2, 0.2, 0.1],
        [0.0, 0.7, 0.1, 0.2],
        [0.0, 0.0, 0.0, 1.0],
    ];
    model.aux.nonnucneu_channels = vec![
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [6.0, 7.0, 8.0, 9.0, 10.0],
        [11.0, 12.0, 13.0, 14.0, 15.0],
        [16.0, 17.0, 18.0, 19.0, 20.0],
    ];
    model.eos_res = vec![[0.0; spyres_eos::NUM_EOS_BASIC_RESULTS]; 4];
    model.eos_res[0][spyres_eos::I_FRAC_HELM] = 0.75;
    model.eos_res[3][spyres_eos::I_DE_DRHO] = 4.25e12;
    model
}

#[test]
fn star_field_catalog_matches_expected_row_count() {
    assert_eq!(star_field_catalog().len(), 1_079);
}

#[test]
fn star_get_field_reads_scalars_arrays_matrices_and_computed_values() {
    let model = build_synthetic_star();

    assert_eq!(
        model.get_field("star_age"),
        Ok(StarFieldValue::F64(model.star_age))
    );
    assert_eq!(
        model.get_field("STAR:Star_Age"),
        Ok(StarFieldValue::F64(model.star_age))
    );
    match (
        star_get_field(&model, "star_age").expect("star_age"),
        model.star_age,
    ) {
        (StarFieldValue::F64(got), exp) => {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        other => panic!("unexpected star_age value: {other:?}"),
    }

    assert_eq!(
        model.get_field("model_number"),
        Ok(StarFieldValue::Usize(model.model_number))
    );
    assert_eq!(
        model.get_field("tau_factor"),
        Ok(StarFieldValue::F64(model.controls.tau_factor))
    );
    assert_eq!(
        model.get_field("pre_ms_initial_zfracs"),
        Ok(StarFieldValue::I64(6))
    );
    assert_eq!(
        model.get_field("need_to_set_history_names_etc"),
        Ok(StarFieldValue::Bool(true))
    );
    match model.get_field("L_surf").expect("L_surf") {
        StarFieldValue::F64(got) => {
            assert_eq!(got.to_bits(), model.surface_l_lsun().to_bits());
        }
        other => panic!("unexpected L_surf value: {other:?}"),
    }
    match model.get_field("lnd").expect("lnd") {
        StarFieldValue::F64Vec(got) => {
            assert_eq!(got.len(), model.nz);
            for (a, b) in got.iter().zip(model.lnd.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        other => panic!("unexpected lnd value: {other:?}"),
    }
    match model.get_field("xa").expect("xa") {
        StarFieldValue::F64Matrix { rows, cols, data } => {
            assert_eq!((rows, cols), (model.nz, model.species));
            assert_eq!(data.len(), model.xa.len());
            for (a, b) in data.iter().zip(model.xa.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        other => panic!("unexpected xa value: {other:?}"),
    }
    match model.get_field("total_energy_start").expect("total_energy_start") {
        StarFieldValue::F64(got) => {
            assert_eq!(got.to_bits(), (-9.9e47_f64).to_bits());
        }
        other => panic!("unexpected total_energy_start value: {other:?}"),
    }
    assert_eq!(
        model.get_field("rate_factors"),
        Ok(StarFieldValue::F64Vec(vec![1.0, 1.25, 0.5]))
    );
    assert_eq!(
        model.get_field("center_eps_burn").map(|v| match v {
            StarFieldValue::F64Vec(xs) => xs.len(),
            _ => 0,
        }),
        Ok(spyres_chem::NUM_CATEGORIES)
    );
}

#[test]
fn star_get_field_reads_unit_scaled_and_column_extracted_values() {
    let model = build_synthetic_star();
    assert_eq!(model.get_field("dt_days"), Ok(StarFieldValue::F64(2.5)));
    assert_eq!(model.get_field("time_days"), Ok(StarFieldValue::F64(100.0)));
    match model.get_field("star_mdot").expect("star_mdot") {
        StarFieldValue::F64(got) => {
            let exp = model.mstar_dot
                * (spyres_const::SECYER / spyres_const::M_SUN);
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        other => panic!("unexpected star_mdot value: {other:?}"),
    }
    assert_eq!(model.get_field("len_extra_work"), Ok(StarFieldValue::Usize(30)));
    assert_eq!(model.get_field("n_conv_regions"), Ok(StarFieldValue::Usize(2)));
    assert_eq!(
        model.get_field("surf_r_equatorial"),
        Ok(StarFieldValue::F64(7.0e10))
    );
    assert_eq!(
        model.get_field("tau_center"),
        Ok(StarFieldValue::F64(1.0e8))
    );
    assert_eq!(
        model.get_field("kap_frac_lowT"),
        Ok(StarFieldValue::F64Vec(vec![0.1, 0.5, 0.0, 0.0]))
    );
    assert_eq!(
        model.get_field("nonnucneu_brem"),
        Ok(StarFieldValue::F64Vec(vec![2.0, 7.0, 12.0, 17.0]))
    );
    match model.get_field("eos_frac_HELM").expect("eos_frac_HELM") {
        StarFieldValue::F64Vec(xs) => {
            assert_eq!(xs[0].to_bits(), 0.75_f64.to_bits());
        }
        other => panic!("unexpected eos_frac_HELM value: {other:?}"),
    }
    match model.get_field("dE_dRho").expect("dE_dRho") {
        StarFieldValue::F64Vec(xs) => {
            assert_eq!(xs[3].to_bits(), 4.25e12_f64.to_bits());
        }
        other => panic!("unexpected dE_dRho value: {other:?}"),
    }
    match model.get_field("T_start").expect("T_start") {
        StarFieldValue::F64Vec(xs) => {
            assert_eq!(xs[0].to_bits(), spyres_math::exp(8.5).to_bits());
        }
        other => panic!("unexpected T_start value: {other:?}"),
    }
}

#[test]
fn star_get_field_reports_unavailable_and_unmapped_explicitly() {
    let model = build_synthetic_star();

    let deferred = model
        .get_field("mass_correction_start")
        .expect_err("deferred field must error");
    match deferred {
        FieldLookupError::Unavailable {
            suite,
            name,
            status,
            issues,
            ..
        } => {
            assert_eq!(suite, "star");
            assert_eq!(name, "star:mass_correction_start");
            assert_eq!(status, "deferred");
            assert!(issues.contains(&"#1698"));
        }
        other @ FieldLookupError::Unmapped { .. } => {
            panic!("expected Unavailable for deferred field: {other:?}")
        }
    }

    let pg = model.get_field("pg").expect_err("pg must error");
    assert!(matches!(
        pg,
        FieldLookupError::Unavailable {
            status: "headless_plotting",
            ..
        }
    ));

    let na = model.get_field("AF1").expect_err("AF1 must error");
    assert!(matches!(
        na,
        FieldLookupError::Unavailable {
            status: "not_applicable",
            ..
        }
    ));

    let unmapped = model
        .get_field("definitely_not_a_mesa_field")
        .expect_err("unknown field must error");
    assert!(matches!(
        unmapped,
        FieldLookupError::Unmapped { suite: "star", .. }
    ));
}

#[test]
fn star_get_field_reads_profile_extra_and_profile_extra_name() {
    let mut model = build_synthetic_star();
    match model
        .get_field("star:profile_extra")
        .expect("empty profile_extra")
    {
        StarFieldValue::F64Matrix { rows, cols, data } => {
            assert_eq!(rows, model.nz);
            assert_eq!(cols, 0);
            assert_eq!(data, [] as [f64; 0]);
        }
        other => {
            panic!("expected empty F64Matrix for profile_extra: {other:?}")
        }
    }
    match model
        .get_field("star:profile_extra_name")
        .expect("default profile_extra_name")
    {
        StarFieldValue::StrVec(names) => {
            assert_eq!(names.len(), 100);
            assert_eq!(names[0], "profile_extra_1");
            assert_eq!(names[99], "profile_extra_100");
        }
        other => panic!("expected StrVec for profile_extra_name: {other:?}"),
    }
    model
        .set_profile_extra(2, vec![7.0; model.nz])
        .expect("set slot 2");
    let sparse_err = model
        .get_field("star:profile_extra")
        .expect_err("sparse unset slot 1 must error loudly");
    assert!(matches!(
        sparse_err,
        FieldLookupError::Unavailable {
            name: "star:profile_extra",
            status: "ported",
            ..
        }
    ));
    model
        .set_profile_extra(1, vec![3.0; model.nz])
        .expect("set slot 1");
    model
        .set_profile_extra_name(1, String::from("debug_one"))
        .expect("set name 1");
    match model
        .get_field("star:profile_extra")
        .expect("dense profile_extra")
    {
        StarFieldValue::F64Matrix { rows, cols, data } => {
            assert_eq!((rows, cols, data.len()), (model.nz, 2, model.nz * 2));
            assert_eq!(data[0].to_bits(), 3.0_f64.to_bits());
            assert_eq!(data[1].to_bits(), 7.0_f64.to_bits());
        }
        other => {
            panic!("expected 2-col F64Matrix for profile_extra: {other:?}")
        }
    }
    match model
        .get_field("star:profile_extra_name")
        .expect("updated profile_extra_name")
    {
        StarFieldValue::StrVec(names) => {
            assert_eq!(names[0], "debug_one");
            assert_eq!(names[1], "profile_extra_2");
        }
        other => panic!("expected StrVec for profile_extra_name: {other:?}"),
    }
}
