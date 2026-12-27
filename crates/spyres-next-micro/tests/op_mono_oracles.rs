// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for OP monochromatic opacity wiring (`#2225`):
//! - Always-run exact checks for `frac_op_mono`, `op_mono_beta_for_cell`, and
//!   `blend_op_mono` (value + `ln rho`/`ln T` partials).
//! - Data-backed checks for `hu`, `hu_alt` (`use_op_mono_alt_get_kap`), and
//!   `mombarg` against frozen `spyres_kap::op_mono`, marked `#[ignore]` so
//!   they never pass silently when the on-demand bundles are absent (`#1999`).

use spyres_chem::composition::{get_composition_info_from_props, SpeciesProps};
use spyres_chem::NuclideCatalog;
use spyres_kap::op_mono::mombarg::mixture_fk;
use spyres_kap::op_mono::{
    get_op_mono_args, kap_get_op_mono_with_alt, loaded_master_grid,
    loaded_op4stars, mombarg_state,
};
use spyres_next_micro::consts::LN10;
use spyres_next_micro::{
    blend_op_mono, frac_op_mono, op_mono_beta_for_cell, species_of_net, Ad2,
    KapConfig, KapSource, OpMonoConfig, OracleEos, OracleKap,
};

fn basic_cfg() -> OpMonoConfig {
    OpMonoConfig {
        high_logt_op_mono_full_off: 6.3,
        high_logt_op_mono_full_on: 5.8,
        low_logt_op_mono_full_off: -99.0,
        low_logt_op_mono_full_on: -99.0,
        ..OpMonoConfig::default()
    }
}

#[test]
fn frac_op_mono_matches_quintic_blend_and_partials() {
    let c = basic_cfg();
    // Inside plateau -> beta = 1, zero partials.
    let on = frac_op_mono(&c, 5.5).expect("plateau");
    assert_eq!(on, Ad2::constant(1.0));
    // Above high_off -> beta = 0, zero partials.
    let off = frac_op_mono(&c, 6.5).expect("off");
    assert_eq!(off, Ad2::constant(0.0));
    // Midpoint alfa = 0.5 -> quintic = 0.5, d(beta)/d(ln T) = -1.875/(0.5*LN10).
    let mid = frac_op_mono(&c, 6.05).expect("midpoint");
    assert!((mid.val - 0.5).abs() < 1e-14, "{}", mid.val);
    let want_dt = -1.875 / (0.5 * LN10);
    assert!((mid.d1val2 - want_dt).abs() < 1e-13, "{}", mid.d1val2);
    assert_eq!(mid.d1val1, 0.0);

    // Non-positive high limits disable OP mono.
    let disabled = OpMonoConfig::default();
    assert_eq!(
        frac_op_mono(&disabled, 5.5).expect("disabled"),
        Ad2::constant(0.0)
    );

    // Out-of-order limits fail explicitly.
    let bad = OpMonoConfig {
        high_logt_op_mono_full_off: 5.5,
        high_logt_op_mono_full_on: 5.8,
        ..c.clone()
    };
    assert!(frac_op_mono(&bad, 5.6).is_err());

    // Mombarg skips k_1based < 2 (kap_support.f90:309-313).
    let mb = OpMonoConfig {
        op_mono_method: String::from("mombarg"),
        ..c
    };
    assert_eq!(
        op_mono_beta_for_cell(&mb, 1, 5.5).expect("k=1"),
        Ad2::constant(0.0)
    );
    assert_eq!(
        op_mono_beta_for_cell(&mb, 2, 5.5).expect("k=2"),
        Ad2::constant(1.0)
    );
}

#[test]
fn blend_op_mono_matches_closed_form_ln_kap_and_product_rule() {
    let beta = Ad2 {
        val: 0.35,
        d1val1: 0.0,
        d1val2: -0.8,
    };
    let lnkap_op = Ad2 {
        val: 2.5_f64.ln(),
        d1val1: -0.2,
        d1val2: -1.5,
    };
    let (kap_std, d_rho_std, d_t_std) = (1.4, 0.4, -2.1);
    let (kap, d_rho, d_t) =
        blend_op_mono(beta, lnkap_op, kap_std, d_rho_std, d_t_std);
    let want_ln = (1.0 - beta.val) * kap_std.ln() + beta.val * lnkap_op.val;
    assert!((kap - want_ln.exp()).abs() <= 1e-14 * kap);
    let want_drho = (1.0 - beta.val) * d_rho_std + beta.val * lnkap_op.d1val1;
    let want_dt = (1.0 - beta.val) * d_t_std
        + beta.val * lnkap_op.d1val2
        + beta.d1val2 * (lnkap_op.val - kap_std.ln());
    assert!((d_rho - want_drho).abs() <= 1e-14);
    assert!((d_t - want_dt).abs() <= 1e-14);
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (set MESA_OP_MONO_DATA_PATH or MESA_OP_MONO_DATA_CACHE_FILENAME)"]
fn hu_and_hu_alt_match_frozen_spyres_kap_when_data_present() {
    let data_path = std::env::var("MESA_OP_MONO_DATA_PATH").unwrap_or_default();
    let cache =
        std::env::var("MESA_OP_MONO_DATA_CACHE_FILENAME").unwrap_or_default();
    assert!(
        !data_path.is_empty() || !cache.is_empty(),
        "set MESA_OP_MONO_DATA_PATH or MESA_OP_MONO_DATA_CACHE_FILENAME to \
         run the OP4STARS oracle"
    );
    let sp = species_of_net("basic_plus_fe56_ni58.net").expect("net");
    let chem_id: Vec<usize> = sp.iter().map(|s| s.chem_id).collect();
    let mut xa = vec![0.0; chem_id.len()];
    xa[0] = 0.70;
    xa[1] = 0.28;
    xa[chem_id.len() - 2] = 0.015;
    xa[chem_id.len() - 1] = 0.005;
    let kap_cfg = KapConfig {
        zbase: 0.02,
        ..KapConfig::default()
    };
    let (log_rho, log_t) = (-1.5, 5.5);
    let ln_rho = log_rho * LN10;
    let ln_t = log_t * LN10;
    let props =
        SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &chem_id)
            .expect("props");
    let zbar = get_composition_info_from_props(&props, &xa, true).zbar;
    let cat = NuclideCatalog::builtin_ref();
    let z: Vec<i32> = chem_id
        .iter()
        .map(|&id| i32::try_from(cat.get_by_id(id).unwrap().z).unwrap())
        .collect();
    let a: Vec<i32> = chem_id
        .iter()
        .map(|&id| i32::try_from(cat.get_by_id(id).unwrap().z_plus_n).unwrap())
        .collect();
    let factors = vec![1.0; chem_id.len()];
    let args = get_op_mono_args(&xa, 1e-20, &z, &a, &factors).expect("args");

    for alt in [false, true] {
        let om = OpMonoConfig {
            op_mono_data_path: data_path.clone(),
            op_mono_data_cache_filename: cache.clone(),
            use_op_mono_alt_get_kap: alt,
            ..basic_cfg()
        };
        let eos = OracleEos::new(chem_id.clone());
        let kap = OracleKap::new(&eos, &kap_cfg, KapSource::Frozen)
            .expect("kap")
            .with_op_mono(Some(&om))
            .expect("with_op_mono");
        let got = kap
            .zone(&xa, ln_rho, ln_t, [0.0; 3], [0.0; 3], 5)
            .expect("zone");
        let data = loaded_op4stars().expect("loaded op4stars");
        let want = kap_get_op_mono_with_alt(
            &data, &kap_cfg, zbar, log_rho, log_t, alt, &args, true,
        )
        .expect("frozen hu");
        assert!((got[0] - want.kap).abs() <= 1e-13 * want.kap, "alt={alt}");
        assert!(
            (got[1] - want.dlnkap_dlnrho).abs() <= 1e-13,
            "alt={alt} drho"
        );
        assert!((got[2] - want.dlnkap_dlnt).abs() <= 1e-13, "alt={alt} dt");
    }
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_master_grid bundle (set MESA_OP_MONO_MASTER_GRID) and about 4.5 GB"]
fn mombarg_matches_frozen_spyres_kap_when_master_grid_present() {
    let grid_path = std::env::var("MESA_OP_MONO_MASTER_GRID").expect(
        "set MESA_OP_MONO_MASTER_GRID to OP_mono_master_grid_MESA_emesh.txt",
    );
    let sp = species_of_net("basic_plus_fe56_ni58.net").expect("net");
    let chem_id: Vec<usize> = sp.iter().map(|s| s.chem_id).collect();
    let mut xa = vec![0.0; chem_id.len()];
    xa[0] = 0.70;
    xa[1] = 0.28;
    xa[chem_id.len() - 2] = 0.015;
    xa[chem_id.len() - 1] = 0.005;
    let om = OpMonoConfig {
        op_mono_method: String::from("mombarg"),
        emesh_data_for_op_mono_path: grid_path,
        low_logt_op_mono_full_off: 4.0,
        low_logt_op_mono_full_on: 4.5,
        high_logt_op_mono_full_on: 6.0,
        high_logt_op_mono_full_off: 6.5,
        ..OpMonoConfig::default()
    };
    let kap_cfg = KapConfig {
        zbase: 0.02,
        ..KapConfig::default()
    };
    let eos = OracleEos::new(chem_id.clone());
    let kap = OracleKap::new(&eos, &kap_cfg, KapSource::Frozen)
        .expect("kap")
        .with_op_mono(Some(&om))
        .expect("with_op_mono");
    kap.prepare_mombarg(&xa).expect("prepare_mombarg");
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, &chem_id).expect("props");
    let zbar = get_composition_info_from_props(&props, &xa, true).zbar;
    let fk = mixture_fk(chem_id.iter().zip(&xa).map(|(&id, &x)| {
        let e = cat.get_by_id(id).unwrap();
        (e.name.as_str(), e.w, x)
    }));
    let grid = loaded_master_grid().expect("grid");
    for (log_rho, log_t) in [(-4.215, 5.504), (-3.271, 5.758)] {
        let got = kap
            .zone(&xa, log_rho * LN10, log_t * LN10, [0.0; 3], [0.0; 3], 5)
            .expect("zone");
        let want = mombarg_state()
            .call_compute_kappa_mombarg(
                &grid, &kap_cfg, 6, &fk, log_t, log_rho, zbar,
            )
            .expect("frozen mombarg");
        assert!((got[0] - want.kap).abs() <= 1e-13 * want.kap);
        assert!((got[1] - want.dlnkap_dlnrho).abs() <= 1e-13);
        assert!((got[2] - want.dlnkap_dlnt).abs() <= 1e-13);
    }
}
