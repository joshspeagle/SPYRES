//! Exhaustive 26-channel parity test for `Route::Table` zones (#2225):
//! verifies that all 21 populated entries (explicitly including `I_MU`) match
//! the frozen `eosDT` cascade and all 5 absent entries (`TABLE_ABSENT_RESULTS`)
//! are unconditionally `f64::NAN`.

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, CmsTableSet, EosConfig, EosDtTableSet,
    HelmTable, EOS_BASIC_RESULT_NAMES, I_MU, I_PHASE, NUM_EOS_BASIC_RESULTS,
};
use spyres_math::{exp, exp10};
use spyres_next_eos::fast::TABLE_ABSENT_RESULTS;
use spyres_next_eos::{FastEos, Route, ZoneEos};

fn basic_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

fn assert_close(label: &str, got: f64, want: f64) {
    let scale = want.abs().max(1.0);
    let diff = (got - want).abs();
    assert!(
        diff <= 1.0e-11 * scale,
        "{label}: got {got:.17e}, want {want:.17e}, diff {diff:.3e} (scale {scale:.3e})"
    );
}

#[test]
fn route_table_matches_frozen_across_all_26_channels_and_marks_absent_nan() {
    let chem_id = basic_chem_ids();
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, &chem_id).expect("props");
    let a_baryon = props.a.clone();
    let azion = props.z.clone();
    let cfg = EosConfig::default();
    let fast = FastEos::with_config(chem_id, cfg.clone()).expect("FastEos");
    let ht = HelmTable::builtin().expect("HelmTable");
    let dt = EosDtTableSet::builtin();
    let cms = CmsTableSet::builtin();
    let ln10 = spyres_const::LN10;

    let compositions: &[(&str, [f64; 8])] = &[
        (
            "h_rich",
            [0.70, 3.0e-5, 0.28, 3.0e-3, 1.0e-3, 1.0e-2, 2.0e-3, 3.97e-3],
        ),
        (
            "he_enriched",
            [0.20, 0.0, 0.78, 3.0e-3, 1.0e-3, 1.0e-2, 2.0e-3, 4.0e-3],
        ),
    ];
    let points: &[(&str, f64, f64)] = &[
        ("hot_core_table", 7.2, 0.6),
        ("solar_interior", 7.0, 1.0),
        ("cool_envelope", 4.5, -6.0),
    ];

    for &(comp_name, xa) in compositions {
        let comp = get_composition_info_from_props(&props, &xa, true);
        for &(pt_name, log_t, log_rho) in points {
            let label = format!("{comp_name}/{pt_name}");
            let ln_t = log_t * ln10;
            let ln_rho = log_rho * ln10;
            let z = fast.eval_zone(ln_rho, ln_t, &xa, 0).expect("eval_zone");
            assert_eq!(z.route, Route::Table, "{label}: expected Route::Table");

            let want = eos_dt_get_from_weights_with_tables(
                ht,
                dt,
                cms,
                comp.xh,
                comp.xz,
                exp(ln_rho),
                log_rho,
                exp(ln_t),
                log_t,
                comp.abar,
                comp.zbar,
                &xa,
                &props.z_int,
                &azion,
                &props.w,
                &a_baryon,
                &cfg,
            )
            .expect("frozen eos");

            // Sanity: I_MU must be strictly positive and finite.
            assert!(
                z.res[I_MU].is_finite() && z.res[I_MU] > 0.0,
                "{label}: invalid I_MU = {}",
                z.res[I_MU]
            );

            for k in 0..NUM_EOS_BASIC_RESULTS {
                let name = EOS_BASIC_RESULT_NAMES[k];
                let ch = format!("{label} [{k}:{name}]");
                if TABLE_ABSENT_RESULTS.contains(&k) {
                    assert!(
                        z.res[k].is_nan(),
                        "{ch} res must be NaN, got {}",
                        z.res[k]
                    );
                    assert!(
                        z.d_dlnd[k].is_nan(),
                        "{ch} d_dlnd must be NaN, got {}",
                        z.d_dlnd[k]
                    );
                    assert!(
                        z.d_dln_t[k].is_nan(),
                        "{ch} d_dln_t must be NaN, got {}",
                        z.d_dln_t[k]
                    );
                } else if k >= I_PHASE {
                    assert_eq!(
                        z.res[k].to_bits(),
                        want.res[k].to_bits(),
                        "{ch} res"
                    );
                    assert_eq!(
                        z.d_dlnd[k].to_bits(),
                        want.d_dlnd[k].to_bits(),
                        "{ch} d_dlnd"
                    );
                    assert_eq!(
                        z.d_dln_t[k].to_bits(),
                        want.d_dln_t[k].to_bits(),
                        "{ch} d_dln_t"
                    );
                } else {
                    assert_close(&format!("{ch} res"), z.res[k], want.res[k]);
                    assert_close(
                        &format!("{ch} d_dlnd"),
                        z.d_dlnd[k],
                        want.d_dlnd[k],
                    );
                    assert_close(
                        &format!("{ch} d_dln_t"),
                        z.d_dln_t[k],
                        want.d_dln_t[k],
                    );
                }
            }
        }
    }
}

fn xa_for_xz(x: f64, z: f64) -> [f64; 8] {
    let y = 1.0 - x - z;
    assert!(y >= 0.0);
    [x, 0.0, y, 0.2 * z, 0.05 * z, 0.5 * z, 0.15 * z, 0.10 * z]
}

fn assert_exact_26(
    label: &str,
    got: &ZoneEos,
    want: &spyres_eos::EosEvalOutput,
) {
    assert_eq!(got.route, Route::Table, "{label}: expected Route::Table");
    assert!(
        got.res[I_MU].is_finite() && got.res[I_MU] > 0.0,
        "{label}: invalid I_MU = {}",
        got.res[I_MU]
    );
    for k in 0..NUM_EOS_BASIC_RESULTS {
        let name = EOS_BASIC_RESULT_NAMES[k];
        let ch = format!("{label} [{k}:{name}]");
        if TABLE_ABSENT_RESULTS.contains(&k) {
            assert!(
                got.res[k].is_nan(),
                "{ch} res must be NaN, got {}",
                got.res[k]
            );
            assert!(
                got.d_dlnd[k].is_nan(),
                "{ch} d_dlnd must be NaN, got {}",
                got.d_dlnd[k]
            );
            assert!(
                got.d_dln_t[k].is_nan(),
                "{ch} d_dln_t must be NaN, got {}",
                got.d_dln_t[k]
            );
        } else {
            assert_eq!(
                got.res[k].to_bits(),
                want.res[k].to_bits(),
                "{ch} res: got {:.17e} != want {:.17e}",
                got.res[k],
                want.res[k]
            );
            assert_eq!(
                got.d_dlnd[k].to_bits(),
                want.d_dlnd[k].to_bits(),
                "{ch} d_dlnd: got {:.17e} != want {:.17e}",
                got.d_dlnd[k],
                want.d_dlnd[k]
            );
            assert_eq!(
                got.d_dln_t[k].to_bits(),
                want.d_dln_t[k].to_bits(),
                "{ch} d_dln_t: got {:.17e} != want {:.17e}",
                got.d_dln_t[k],
                want.d_dln_t[k]
            );
        }
    }
}

#[test]
fn tiled_exact_route_matches_frozen_across_all_26_channels_and_marks_absent_nan(
) {
    let chem_id = basic_chem_ids();
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, &chem_id).expect("props");
    let a_baryon = props.a.clone();
    let azion = props.z.clone();
    let cfg = EosConfig::default();
    let fast = FastEos::with_config(chem_id, cfg.clone()).expect("FastEos");
    let ht = HelmTable::builtin().expect("HelmTable");
    let dt = EosDtTableSet::builtin();
    let cms = CmsTableSet::builtin();
    let ln10 = spyres_const::LN10;

    // (label, log_t, log_rho, x, z, check_eval_zone)
    let cases: &[(&str, f64, f64, f64, f64, bool)] = &[
        ("pure_free_eos", 6.8, 0.0, 0.70, 0.02, false),
        ("free_opal_blend", 6.45, 1.0, 0.70, 0.02, true),
        ("pure_opal_bd", 4.8, 0.5, 0.7599, 0.0001, true),
        ("pure_opal_x30", 4.5, -1.0, 0.30, 0.02, true),
    ];

    for &(label, log_t, log_rho, x, z, check_eval_zone) in cases {
        let xa = xa_for_xz(x, z);
        let comp = get_composition_info_from_props(&props, &xa, true);

        let got_dt = fast
            .eval_dt_exact(log_rho, log_t, comp.xh, comp.xz)
            .expect("eval_dt_exact store ok")
            .unwrap_or_else(|| {
                panic!("{label}: expected Some from eval_dt_exact")
            });
        let want_dt = eos_dt_get_from_weights_with_tables(
            ht,
            dt,
            cms,
            comp.xh,
            comp.xz,
            exp10(log_rho),
            log_rho,
            exp10(log_t),
            log_t,
            comp.abar,
            comp.zbar,
            &xa,
            &props.z_int,
            &azion,
            &props.w,
            &a_baryon,
            &cfg,
        )
        .expect("frozen eos dt");
        assert_exact_26(&format!("{label}/eval_dt_exact"), &got_dt, &want_dt);

        if check_eval_zone {
            let ln_rho = log_rho * ln10;
            let ln_t = log_t * ln10;
            let got_z =
                fast.eval_zone(ln_rho, ln_t, &xa, 0).expect("eval_zone");
            let want_z = eos_dt_get_from_weights_with_tables(
                ht,
                dt,
                cms,
                comp.xh,
                comp.xz,
                exp(ln_rho),
                ln_rho / ln10,
                exp(ln_t),
                ln_t / ln10,
                comp.abar,
                comp.zbar,
                &xa,
                &props.z_int,
                &azion,
                &props.w,
                &a_baryon,
                &cfg,
            )
            .expect("frozen eos eval_zone");
            assert_exact_26(&format!("{label}/eval_zone"), &got_z, &want_z);
        }
    }
}
