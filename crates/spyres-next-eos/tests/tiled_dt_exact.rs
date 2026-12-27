//! 0-ULP oracle tests for tiled `OPAL/SCVH` and exact-order `FreeEOS`
//! evaluation (`CombinedTable::eval_exact`, `FastEos::eval_dt_exact`, and
//! `FastEos::eval_zone` on `OPAL/SCVH` + `FreeEOS`/`OPAL/SCVH` blends) against
//! frozen `spyres_eos::eos_dt_get_from_weights_with_tables`.

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, get_free_eos_alfa,
    get_opal_scvh_alfa_and_partials, CmsTableSet, EosConfig, EosDtTableSet,
    HelmTable, I_FRAC_FREE_EOS, I_FRAC_OPAL_SCVH,
};
use spyres_math::{exp, exp10};
use spyres_next_eos::table::QUANTITIES;
use spyres_next_eos::{FastEos, Route};

fn basic_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

fn xa_for_xz(x: f64, z: f64) -> [f64; 8] {
    let y = 1.0 - x - z;
    assert!(y >= 0.0);
    [x, 0.0, y, 0.2 * z, 0.05 * z, 0.5 * z, 0.15 * z, 0.10 * z]
}

fn assert_bits_eq(label: &str, got: f64, want: f64) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: got {got:.17e} (0x{:016x}) != want {want:.17e} (0x{:016x})",
        got.to_bits(),
        want.to_bits()
    );
}

#[test]
fn tiled_dt_exact_matches_frozen_to_zero_ulp() {
    let chem_id = basic_chem_ids();
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, &chem_id).expect("props");
    let a_baryon = props.a.clone();
    let azion = props.z.clone();
    let cfg = EosConfig::default();
    let fast =
        FastEos::with_config(chem_id.clone(), cfg.clone()).expect("FastEos");
    let ht = HelmTable::builtin().expect("HelmTable");
    let dt = EosDtTableSet::builtin();
    let cms = CmsTableSet::builtin();
    let ln10 = spyres_const::LN10;

    // (label, log_t, log_rho, x, z, expected_kind)
    //   "free"  => a_free == 0.0
    //   "blend" => 0.0 < a_free < 1.0 && a_opal == 0.0
    //   "opal"  => a_free == 1.0 && a_opal == 0.0
    let cases: &[(&str, f64, f64, f64, f64, &str)] = &[
        // FreeEOS-only
        ("free_zams_hot", 5.4, -2.0, 0.72, 0.01, "free"),
        ("free_solar_mid", 6.8, 0.0, 0.70, 0.02, "free"),
        ("free_z0", 5.8, -2.0, 0.75, 0.0, "free"),
        ("free_z_tiny", 5.5, -2.5, 0.7599, 0.0001, "free"),
        ("free_x0", 6.0, -1.0, 0.0, 0.02, "free"),
        ("free_xmax", 5.5, -3.0, 0.98, 0.02, "free"),
        // FreeEOS + OPAL/SCVH blend
        ("blend_logt_lo_q", 6.45, 1.0, 0.70, 0.02, "blend"),
        ("blend_logt_hi_q", 6.45, 2.0, 0.70, 0.02, "blend"),
        ("blend_logq_5", 5.0, -2.0, 0.73, 0.01, "blend"),
        ("blend_logq_4", 4.0, -4.0, 0.7599, 0.0001, "blend"),
        // OPAL/SCVH-only (make_brown_dwarf + make_zams + X-interp branches)
        ("bd_first_guess", 4.0, -0.9335, 0.7599, 0.0001, "opal"),
        ("bd_interior", 4.8, 0.5, 0.7599, 0.0001, "opal"),
        ("bd_cool_env", 3.3, -4.0, 0.7599, 0.0001, "opal"),
        ("bd_degenerate", 5.2, 1.8, 0.7599, 0.0001, "opal"),
        ("zams_center", 5.477, -0.5, 0.73, 0.01, "opal"),
        ("zams_env", 3.7, -3.8, 0.73, 0.01, "opal"),
        ("opal_z02_x70", 4.5, -1.0, 0.70, 0.02, "opal"),
        ("opal_z02_x30", 4.5, -1.0, 0.30, 0.02, "opal"),
        ("opal_z02_x10", 4.5, -1.0, 0.10, 0.02, "opal"),
        ("opal_z02_x85", 4.5, -1.0, 0.85, 0.02, "opal"),
        ("opal_z00_x00", 4.2, -1.5, 0.0, 0.0, "opal"),
        ("opal_z03_x60", 4.6, -0.8, 0.60, 0.03, "opal"),
    ];

    for &(label, log_t, log_rho, x, z, expected_kind) in cases {
        let xa = xa_for_xz(x, z);
        let comp = get_composition_info_from_props(&props, &xa, true);
        let a_free =
            get_free_eos_alfa(&cfg.free_eos, log_rho, log_t, comp.xz).0;
        let a_opal = get_opal_scvh_alfa_and_partials(
            &cfg.opal_scvh,
            log_t,
            log_rho,
            comp.xz,
        )
        .expect("opal alfa")
        .0;
        match expected_kind {
            "free" => assert_eq!(a_free, 0.0, "{label}: expected FreeEOS-only"),
            "blend" => {
                assert!(
                    a_free > 0.0 && a_free < 1.0 && a_opal == 0.0,
                    "{label}: expected blend, got a_free={a_free}, a_opal={a_opal}"
                );
            }
            "opal" => {
                assert!(
                    a_free == 1.0 && a_opal == 0.0,
                    "{label}: expected OPAL/SCVH-only, got a_free={a_free}, a_opal={a_opal}"
                );
            }
            _ => unreachable!(),
        }

        let got = fast
            .eval_dt_exact(log_rho, log_t, comp.xh, comp.xz)
            .expect("store ok")
            .unwrap_or_else(|| {
                panic!("{label}: expected Some from eval_dt_exact")
            });
        assert_eq!(got.route, Route::Table, "{label}: route");

        let want = eos_dt_get_from_weights_with_tables(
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
        .expect("frozen eos");

        for &k in &QUANTITIES {
            assert_bits_eq(
                &format!("{label} res[{k}]"),
                got.res[k],
                want.res[k],
            );
            assert_bits_eq(
                &format!("{label} d_dlnd[{k}]"),
                got.d_dlnd[k],
                want.d_dlnd[k],
            );
            assert_bits_eq(
                &format!("{label} d_dln_t[{k}]"),
                got.d_dln_t[k],
                want.d_dln_t[k],
            );
        }
        assert_bits_eq(
            &format!("{label} frac_free"),
            got.res[I_FRAC_FREE_EOS],
            want.res[I_FRAC_FREE_EOS],
        );
        assert_bits_eq(
            &format!("{label} frac_opal"),
            got.res[I_FRAC_OPAL_SCVH],
            want.res[I_FRAC_OPAL_SCVH],
        );

        // Also confirm eval_zone stays on Route::Table (never Route::Frozen).
        let ln_rho = log_rho * ln10;
        let ln_t = log_t * ln10;
        let z_eval = fast.eval_zone(ln_rho, ln_t, &xa, 0).expect("eval_zone");
        assert_eq!(z_eval.route, Route::Table, "{label}: eval_zone route");
        if expected_kind != "free" {
            let z_want = eos_dt_get_from_weights_with_tables(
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
            .expect("frozen eval_zone");
            for &k in &QUANTITIES {
                assert_bits_eq(
                    &format!("{label} eval_zone res[{k}]"),
                    z_eval.res[k],
                    z_want.res[k],
                );
                assert_bits_eq(
                    &format!("{label} eval_zone d_dlnd[{k}]"),
                    z_eval.d_dlnd[k],
                    z_want.d_dlnd[k],
                );
                assert_bits_eq(
                    &format!("{label} eval_zone d_dln_t[{k}]"),
                    z_eval.d_dln_t[k],
                    z_want.d_dln_t[k],
                );
            }
        }
    }

    // Outside OPAL/SCVH (low T -> HELM/Ideal) and outside Skye-free box: None.
    assert!(fast
        .eval_dt_exact(-2.0, 2.1, 0.70, 0.02)
        .expect("ok")
        .is_none());
    assert!(fast
        .eval_dt_exact(0.0, 7.6, 0.70, 0.02)
        .expect("ok")
        .is_none());
}
