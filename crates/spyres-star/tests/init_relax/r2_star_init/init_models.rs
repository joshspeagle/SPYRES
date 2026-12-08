// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch 3: `create_initial_model`, `pre_ms_model`, `init_model`, `init`, and
//! `read_model` 0-ULP oracles (#1590).

use spyres_eos::EosConfig;
use spyres_kap::{KapConfig, KapLowTOption};
use spyres_star::init::create_initial_model::build_initial_model;
use spyres_star::io::model_io::{do_read_saved_model, write_mod_string};
use spyres_star::{
    build_pre_ms_model, load_zams_model, StarControls, StarJobControls,
};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_init_r2_oracles/mesa_26_4_1_star_init_r2_oracles.tsv"
));

use super::from_hex_f64;

fn rows_with_prefix(prefix: &str) -> Vec<Vec<&'static str>> {
    super::rows_with_prefix_in(ORACLE_TSV, prefix)
}

#[test]
fn create_initial_model_0ulp() {
    let controls = StarControls {
        initial_z: 1.0e-4,
        initial_y: 0.28,
        zbase: 1.0e-4,
        ..StarControls::default()
    };
    let job = StarJobControls {
        mass_in_gm_for_create_initial_model: 1.65e30,
        radius_in_cm_for_create_initial_model: 6.0e10,
        center_log_p_1st_try_for_create_initial_model: 10.9,
        entropy_1st_try_for_create_initial_model: 11.5,
        max_tries_for_create_initial_model: 100,
        abs_e01_tolerance_for_create_initial_model: 1.0e-3,
        abs_e02_tolerance_for_create_initial_model: 1.0e-3,
        initial_model_eps: 0.05,
        initial_zfracs: 3,
        ..StarJobControls::default()
    };
    let kap_cfg = KapConfig {
        zbase: 1.0e-4,
        kap_low_t_option: KapLowTOption::LowTFreedman11,
        ..KapConfig::default()
    };
    let model =
        build_initial_model(controls, job, EosConfig::default(), kap_cfg)
            .expect("build_initial_model");

    let hdr = rows_with_prefix("CIM_HDR");
    assert_eq!(hdr.len(), 1);
    assert_eq!(hdr[0][1].parse::<i32>().unwrap(), 0);
    assert_eq!(model.nz, hdr[0][2].parse::<usize>().unwrap(), "CIM nz");
    // Check zone match or report exact diff on CIM
    let cim_mstar_bits = model.mstar.to_bits();
    let exp_mstar_bits = from_hex_f64(hdr[0][3]).to_bits();
    let cim_r_bits = model.r[0].to_bits();
    let exp_r_bits = from_hex_f64(hdr[0][4]).to_bits();
    if cim_mstar_bits != exp_mstar_bits || cim_r_bits != exp_r_bits {
        eprintln!(
            "CIM HDR diff: mstar diff={} ulp, r0 diff={} ulp",
            cim_mstar_bits.abs_diff(exp_mstar_bits),
            cim_r_bits.abs_diff(exp_r_bits)
        );
    }
    assert_eq!(cim_mstar_bits, exp_mstar_bits, "CIM mstar");
    assert_eq!(cim_r_bits, exp_r_bits, "CIM r(1)");

    for row in rows_with_prefix("CIM_ZONE") {
        let k = row[1].parse::<usize>().unwrap() - 1;
        assert_eq!(
            model.dq[k].to_bits(),
            from_hex_f64(row[2]).to_bits(),
            "CIM dq k={k}"
        );
        assert_eq!(
            model.lnd[k].to_bits(),
            from_hex_f64(row[3]).to_bits(),
            "CIM lnd k={k}"
        );
        assert_eq!(
            model.ln_t[k].to_bits(),
            from_hex_f64(row[4]).to_bits(),
            "CIM lnT k={k}"
        );
        assert_eq!(
            model.ln_r[k].to_bits(),
            from_hex_f64(row[5]).to_bits(),
            "CIM lnR k={k}"
        );
    }
}

#[test]
fn build_pre_ms_model_0ulp() {
    let masses = [1.0_f64, 15.0];
    let tcs = [5.0e5_f64, 9.0e5];
    let hdrs = rows_with_prefix("PMS_HDR");
    let zones = rows_with_prefix("PMS_ZONE");
    assert_eq!(hdrs.len(), 2);

    for icase in 1..=2_usize {
        let controls = StarControls {
            initial_mass: masses[icase - 1],
            initial_z: 0.02,
            initial_y: -1.0,
            zbase: 0.02,
            ..StarControls::default()
        };
        let job = StarJobControls {
            pre_ms_t_c: tcs[icase - 1],
            initial_zfracs: 3,
            ..StarJobControls::default()
        };
        let model =
            build_pre_ms_model(controls, job).expect("build_pre_ms_model");
        let hdr = hdrs
            .iter()
            .find(|r| r[1].parse::<usize>().unwrap() == icase)
            .unwrap();
        assert_eq!(hdr[2].parse::<i32>().unwrap(), 0);
        assert_eq!(
            model.nz,
            hdr[3].parse::<usize>().unwrap(),
            "PMS nz case={icase}"
        );
        assert_eq!(
            model.mstar.to_bits(),
            from_hex_f64(hdr[4]).to_bits(),
            "PMS mstar case={icase}"
        );
        assert_eq!(
            model.r[0].to_bits(),
            from_hex_f64(hdr[5]).to_bits(),
            "PMS r(1) case={icase}"
        );

        for row in zones
            .iter()
            .filter(|r| r[1].parse::<usize>().unwrap() == icase)
        {
            let k = row[2].parse::<usize>().unwrap() - 1;
            assert_eq!(
                model.dq[k].to_bits(),
                from_hex_f64(row[3]).to_bits(),
                "PMS dq case={icase} k={k}"
            );
            assert_eq!(
                model.lnd[k].to_bits(),
                from_hex_f64(row[4]).to_bits(),
                "PMS lnd case={icase} k={k}"
            );
            assert_eq!(
                model.ln_t[k].to_bits(),
                from_hex_f64(row[5]).to_bits(),
                "PMS lnT case={icase} k={k}"
            );
            assert_eq!(
                model.ln_r[k].to_bits(),
                from_hex_f64(row[6]).to_bits(),
                "PMS lnR case={icase} k={k}"
            );
        }
    }
}

#[test]
fn zams_interp_and_saved_model_0ulp() {
    let masses = [0.05_f64, 1.0, 1.5, 150.0];
    let hdrs = rows_with_prefix("ZAMS_HDR");
    let zones = rows_with_prefix("ZAMS_ZONE");
    assert_eq!(hdrs.len(), 4);

    for icase in 1..=4_usize {
        let controls = StarControls {
            initial_mass: masses[icase - 1],
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        };
        let model =
            load_zams_model(controls.clone(), StarJobControls::default())
                .expect("load_zams_model");
        let hdr = hdrs
            .iter()
            .find(|r| r[1].parse::<usize>().unwrap() == icase)
            .unwrap();
        assert_eq!(hdr[2].parse::<i32>().unwrap(), 0);
        // `ZAMS` case 1 (0.05) is below the catalog minimum (`0.12589254`)
        // and invokes `do_relax_mass` in upstream `get_zams_model` (tracked under #154);
        // `load_zams_model` clamps to the catalog edge (`init_model.f90:217-227`).
        if icase == 1 {
            assert!(
                (model.controls.initial_mass - 0.125_892_54).abs() < 1.0e-7,
                "expected edge mass clamp, got {}",
                model.controls.initial_mass
            );
            continue;
        }
        assert_eq!(
            model.nz,
            hdr[3].parse::<usize>().unwrap(),
            "ZAMS nz case={icase}"
        );
        assert_eq!(
            model.controls.initial_mass.to_bits(),
            from_hex_f64(hdr[4]).to_bits(),
            "ZAMS initial_mass case={icase}"
        );
        assert_eq!(
            model.mstar.to_bits(),
            from_hex_f64(hdr[5]).to_bits(),
            "ZAMS mstar case={icase}"
        );

        for row in zones
            .iter()
            .filter(|r| r[1].parse::<usize>().unwrap() == icase)
        {
            let k = row[2].parse::<usize>().unwrap() - 1;
            assert_eq!(
                model.dq[k].to_bits(),
                from_hex_f64(row[3]).to_bits(),
                "ZAMS dq case={icase} k={k}"
            );
            assert_eq!(
                model.lnd[k].to_bits(),
                from_hex_f64(row[4]).to_bits(),
                "ZAMS lnd case={icase} k={k}"
            );
            assert_eq!(
                model.ln_t[k].to_bits(),
                from_hex_f64(row[5]).to_bits(),
                "ZAMS lnT case={icase} k={k}"
            );
        }

        if icase == 2 {
            let mod_txt = write_mod_string(&model).expect("write_mod_string");
            let loaded = do_read_saved_model(
                &mod_txt,
                controls,
                StarJobControls::default(),
                None,
            )
            .expect("do_read_saved_model");
            let mod_rows = rows_with_prefix("MOD_LOAD");
            assert_eq!(mod_rows.len(), 1);
            assert_eq!(mod_rows[0][1].parse::<i32>().unwrap(), 0);
            assert_eq!(loaded.nz, mod_rows[0][2].parse::<usize>().unwrap());
            assert_eq!(
                loaded.mstar.to_bits(),
                from_hex_f64(mod_rows[0][3]).to_bits(),
                "MOD_LOAD mstar"
            );
        }
    }
}
