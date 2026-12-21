// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for `rsp_config`, `rsp_def`, `rsp_eos_kap`, `rsp_eos_inv`,
//! and lossless `32812` (`RSP`) / `RSP2` `.mod` and `.photo` serialization.

use std::path::PathBuf;

use spyres_kap::{KapCoOption, KapLowTOption, KapOption};
use spyres_star::{
    compute_photo_checksum, eval1_gamma_pt_get_rho, eval1_mesa_eos_de_and_kap,
    eval1_mesa_eos_degas_and_kap, eval1_mesa_rho_given_pt,
    eval1_mesa_t_given_dp, eval_mesa_eos_and_kap, get_or_load_net,
    get_surf_p_t_kap, load_photo_bytes, read_mod_str, read_photo_bytes,
    set_rho_for_new_pgas, set_t_for_new_egas, set_t_for_new_energy,
    set_t_for_new_pgas, write_mod_string, write_photo_bytes, InlistBundle,
    RspChemCache, RspDerivedConsts, StarControls, StarJobControls,
};

fn rsp_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/rsp")
}

/// Verifies that `RspChemCache::from_controls` matches the 10-isotope
/// `o18_and_ne22.net` mass fractions in `rsp_cepheid_cycle0.mod` to 14+ digits.
#[test]
fn test_rsp_standard_metals_xa_matches_cepheid_cycle0_to_15_digits() {
    let mod_text = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read rsp_cepheid_cycle0.mod");
    let model = read_mod_str(
        &mod_text,
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("parse rsp_cepheid_cycle0.mod");

    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    assert_eq!(net.chem_id, model.chem_id);

    let job = StarJobControls {
        initial_zfracs: 6, // AGSS09 (`inlist_rsp_common`)
        ..StarJobControls::default()
    };
    let controls = StarControls {
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };

    let chem =
        RspChemCache::from_controls(&net.chem_id, &job, &controls).expect("xa");
    let xa_golden = model.cell_xa(0);
    for (j, (&got, &want)) in chem.xa.iter().zip(xa_golden.iter()).enumerate() {
        let rel = (got - want).abs() / want.abs().max(1.0e-30);
        assert!(
            rel <= 5.0e-14,
            "isotope {} ({}): got={got:.17e}, want={want:.17e}, rel={rel:.3e}",
            j,
            model.iso_names[j]
        );
    }
}

/// Verifies lossless `.mod` (`32812`) and `.photo` round-tripping across all 7
/// upstream `RSP` cycle-0 golden `.mod` fixtures.
#[test]
fn test_all_seven_rsp_golden_mods_and_photos_roundtrip_losslessly() {
    let fixtures = [
        "rsp_cepheid_cycle0.mod",
        "rsp_cepheid_6M_cycle0.mod",
        "rsp_RR_Lyrae_cycle0.mod",
        "rsp_Delta_Scuti_cycle0.mod",
        "rsp_BEP_cycle0.mod",
        "rsp_BLAP_cycle0.mod",
        "rsp_Type_II_Cepheid_cycle0.mod",
    ];
    for fname in fixtures {
        let raw = std::fs::read_to_string(rsp_fixture_dir().join(fname))
            .unwrap_or_else(|e| panic!("read {fname}: {e}"));
        let mut m1 = read_mod_str(
            &raw,
            StarControls::default(),
            StarJobControls::default(),
        )
        .unwrap_or_else(|e| panic!("parse {fname}: {e}"));
        assert!(m1.controls.rsp_flag && m1.controls.v_flag);

        // The fixtures carry a previous model (`bit_for_2models`); loading
        // resets `generations` to 1 (`read_model.f90:438,463`), and upstream
        // writes that bit and block only when `generations > 1`
        // (`write_model.f90:74-77`), so mark a stored previous model to
        // round-trip the full `32812` file.
        m1.generations = 2;
        // `dt_next (seconds)` is `s% dt_next_unclipped`
        // (`write_model.f90:229`), set by `finish_step` on every step.
        m1.aux.step_hist.dt_next_unclipped = m1.dt_next;
        let serialized = write_mod_string(&m1).expect("write_mod_string");
        assert!(serialized.contains("         32812 -- model for mesa/star"));
        let m2 = read_mod_str(
            &serialized,
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("re-parse serialized .mod");

        assert_eq!((m2.nz, m2.species), (m1.nz, m1.species));
        assert!((m2.xmstar - m1.xmstar).abs() <= 1.0e-15 * m1.xmstar);
        assert!((m2.r_center - m1.r_center).abs() <= 1.0e-15 * m1.r_center);
        assert!((m2.l_center - m1.l_center).abs() <= 1.0e-15 * m1.l_center);
        assert!((m2.dt - m1.dt).abs() <= 1.0e-15 * m1.dt);
        for k in 0..m1.nz {
            assert!(
                (m2.lnd[k] - m1.lnd[k]).abs()
                    <= 1.0e-15 * m1.lnd[k].abs().max(1.0)
            );
            assert!(
                (m2.ln_t[k] - m1.ln_t[k]).abs()
                    <= 1.0e-15 * m1.ln_t[k].abs().max(1.0)
            );
            assert!((m2.dq[k] - m1.dq[k]).abs() <= 1.0e-15 * m1.dq[k]);
            assert!(
                (m2.aux.rsp.et_rsp[k] - m1.aux.rsp.et_rsp[k]).abs()
                    <= 1.0e-15 * m1.aux.rsp.et_rsp[k].abs().max(1.0e-30)
            );
            assert!(
                (m2.aux.rsp.erad_rsp[k] - m1.aux.rsp.erad_rsp[k]).abs()
                    <= 1.0e-15 * m1.aux.rsp.erad_rsp[k].abs().max(1.0)
            );
            assert!(
                (m2.aux.rsp.fr_rsp[k] - m1.aux.rsp.fr_rsp[k]).abs()
                    <= 1.0e-15 * m1.aux.rsp.fr_rsp[k].abs().max(1.0)
            );
        }

        m1.aux.rsp.num_periods = 3;
        m1.aux.rsp.period = 4.123_456_789e5;
        m1.aux.rsp.have_set_velocities = true;
        m1.aux.rsp.work[10] = 9.876_543_21e35;
        let photo1 = write_photo_bytes(&m1);
        let restored = load_photo_bytes(&photo1).expect("load_photo_bytes");
        let photo2 = write_photo_bytes(&restored);
        assert_eq!(
            compute_photo_checksum(&photo1),
            compute_photo_checksum(&photo2),
            "{fname} .photo round-trip checksum mismatch"
        );
        assert_eq!(restored.aux.rsp.num_periods, 3);
        assert!((restored.aux.rsp.work[10] - 9.876_543_21e35).abs() <= 1.0e-15);
    }
}

/// Verifies `RSP2` (`w`, `Hp`) `.mod` columns and `RSP` / `RSP2` inlist parsing.
#[test]
fn test_rsp2_mod_columns_and_inlist_namelist_roundtrip() {
    let raw = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read cepheid");
    let mut rsp2_mod =
        read_mod_str(&raw, StarControls::default(), StarJobControls::default())
            .expect("parse");
    rsp2_mod.override_controls_with("test:rsp_io_eos", "test setup", |__cfg| {
        __cfg.rsp_flag = false;
        __cfg.rsp2_flag = true;
    }).unwrap();
    for k in 0..rsp2_mod.nz {
        let idx = f64::from(u32::try_from(k).unwrap_or(0));
        let w = 1.0e4 * (idx + 1.0);
        rsp2_mod.aux.etrb[k] = w * w;
        rsp2_mod.aux.rsp.hp_face[k] = 5.0e10 + 1.0e8 * idx;
    }
    let rsp2_str = write_mod_string(&rsp2_mod).expect("write RSP2 .mod");
    let rsp2_back = read_mod_str(
        &rsp2_str,
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("read RSP2 .mod");
    assert!(rsp2_back.controls.rsp2_flag && !rsp2_back.controls.rsp_flag);
    for k in [0, rsp2_mod.nz / 2, rsp2_mod.nz - 1] {
        assert!(
            (rsp2_back.aux.etrb[k] - rsp2_mod.aux.etrb[k]).abs()
                <= 1.0e-13 * rsp2_mod.aux.etrb[k]
        );
        assert!(
            (rsp2_back.aux.rsp.hp_face[k] - rsp2_mod.aux.rsp.hp_face[k]).abs()
                <= 1.0e-14 * rsp2_mod.aux.rsp.hp_face[k]
        );
    }

    let inlist_str = "&star_job\n  change_RSP2_flag = .true.\n  new_RSP2_flag = .true.\n/\n&controls\n  RSP_nz = 200\n  RSP_nz_outer = 60\n  RSP_alfap = 0.5d0\n  RSP2_alfad = 1.25d0\n/\n";
    let tmp_path = std::env::temp_dir().join(format!(
        "spyres_rsp_inlist_test_{}.namelist",
        std::process::id()
    ));
    std::fs::write(&tmp_path, inlist_str).expect("write temp inlist");
    let bundle = InlistBundle::from_file(&tmp_path).expect("inlist");
    let _ = std::fs::remove_file(&tmp_path);
    // The reader leaves `RSP2_flag` alone; `change_RSP2_flag` is applied to
    // the model at load (`star/job/run_star_support.f90:2094-2106`).
    assert!(!bundle.controls.rsp2_flag);
    assert!(
        bundle.controls.rsp2.change_rsp2_flag
            && bundle.controls.rsp2.new_rsp2_flag
    );
    assert_eq!(
        (bundle.controls.rsp.nz, bundle.controls.rsp.nz_outer),
        (200, 60)
    );
    assert!((bundle.controls.rsp.alfap - 0.5).abs() <= 1.0e-15);
    assert!((bundle.controls.rsp2.alfad - 1.25).abs() <= 1.0e-15);
}

/// Verifies analytical $(V, T)$ partials against centered finite differences
/// and the `get_surf_p_t_kap` undefined-`Teff` error.
#[test]
fn test_rsp_eos_kap_jacobians_and_surf_bc() {
    let raw = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read cepheid");
    let mut model =
        read_mod_str(&raw, StarControls::default(), StarJobControls::default())
            .expect("parse cepheid");
    model.override_kap_config_with("test:rsp_io_eos", "test setup", |__cfg| {
        __cfg.zbase = 0.007;
        __cfg.kap_option = KapOption::A09;
        __cfg.kap_co_option = KapCoOption::A09Co;
        __cfg.kap_low_t_option = KapLowTOption::LowTFa05A09p;
    }).unwrap();

    let chem = RspChemCache::from_model_zone0(&model).expect("chem cache");
    let derived = RspDerivedConsts::from_config(&model.controls.rsp, model.nz);
    assert_eq!(derived.ibotom, 5);
    assert!((derived.alfa - 1.5).abs() <= 1.0e-15);

    for &k in &[5_usize, 45, 110] {
        let t0 = spyres_math::exp(model.ln_t[k]);
        let v0 = 1.0 / spyres_math::exp(model.lnd[k]);
        let base = eval_mesa_eos_and_kap(&mut model, &chem, Some(k), t0, v0)
            .expect("base eos_kap");

        let dt = 1.0e-6 * t0;
        let t_hi = eval_mesa_eos_and_kap(&mut model, &chem, None, t0 + dt, v0)
            .unwrap();
        let t_lo = eval_mesa_eos_and_kap(&mut model, &chem, None, t0 - dt, v0)
            .unwrap();
        let dpgas_temp_fd = (t_hi.pgas - t_lo.pgas) / (2.0 * dt);
        let denergy_temp_fd = (t_hi.egas - t_lo.egas) / (2.0 * dt);
        let dkap_temp_fd = (t_hi.op - t_lo.op) / (2.0 * dt);
        assert!(
            (base.d_pg_dt - dpgas_temp_fd).abs() <= 1.0e-5 * base.d_pg_dt.abs()
        );
        assert!(
            (base.d_egas_dt - denergy_temp_fd).abs()
                <= 1.0e-5 * base.d_egas_dt.abs()
        );
        assert!(
            (base.opt - dkap_temp_fd).abs()
                <= 2.0e-4 * base.opt.abs().max(base.op / t0)
        );

        let dv = 1.0e-6 * v0;
        let v_hi = eval_mesa_eos_and_kap(&mut model, &chem, None, t0, v0 + dv)
            .unwrap();
        let v_lo = eval_mesa_eos_and_kap(&mut model, &chem, None, t0, v0 - dv)
            .unwrap();
        let dpgas_vol_fd = (v_hi.pgas - v_lo.pgas) / (2.0 * dv);
        let denergy_vol_fd = (v_hi.egas - v_lo.egas) / (2.0 * dv);
        assert!(
            (base.d_pg_dv - dpgas_vol_fd).abs() <= 1.0e-5 * base.d_pg_dv.abs()
        );
        assert!(
            (base.d_egas_dv - denergy_vol_fd).abs()
                <= 1.0e-4 * base.d_egas_dv.abs().max(base.egas / v0)
        );
    }

    // `get_surf_P_T_kap` reads an undefined `Teff` upstream
    // (`star/private/rsp_eval_eos_and_kap.f90:817-822`, `#169`).
    let r0 = spyres_math::exp(model.ln_r[0]);
    assert!(get_surf_p_t_kap(
        &model,
        &chem,
        model.mstar,
        r0,
        model.lum[0],
        0.0015,
        1.0e-2,
    )
    .is_err());
}

/// Verifies all 8 inverse EOS root-finders converge to `< 1e-9`..`< 1e-10`.
#[test]
fn test_rsp_inverse_eos_root_finders_converge() {
    let raw = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read cepheid");
    let mut model =
        read_mod_str(&raw, StarControls::default(), StarJobControls::default())
            .expect("parse cepheid");
    model.override_kap_config_with("test:rsp_io_eos", "test setup", |__cfg| {
        __cfg.zbase = 0.007;
    }).unwrap();
    let chem = RspChemCache::from_model_zone0(&model).expect("chem cache");

    for &k in &[5_usize, 45, 110] {
        let t0 = spyres_math::exp(model.ln_t[k]);
        let v0 = 1.0 / spyres_math::exp(model.lnd[k]);
        let base = eval_mesa_eos_and_kap(&mut model, &chem, Some(k), t0, v0)
            .expect("base eos_kap");
        let ptot = base.pgas + base.prad;

        let rho_guess = eval1_gamma_pt_get_rho(&chem, ptot, t0)
            .expect("eval1_gamma_pt_get_rho");
        let rho_inv =
            eval1_mesa_rho_given_pt(&model, &chem, ptot, t0, rho_guess)
                .expect("rho_given_pt");
        assert!(((1.0 / rho_inv) - v0).abs() <= 1.0e-9 * v0);

        let temp_from_p =
            eval1_mesa_t_given_dp(&model, &chem, v0, ptot, t0 * 0.97)
                .expect("t_given_dp");
        assert!((temp_from_p - t0).abs() <= 1.0e-10 * t0);

        model.t[k] = t0 * 1.02;
        let (temp_from_egas, _) = eval1_mesa_eos_degas_and_kap(
            &mut model, &chem, k, true, base.egas, v0,
        )
        .expect("eos_degas");
        assert!((temp_from_egas - t0).abs() <= 1.0e-10 * t0);

        model.t[k] = t0 * 0.98;
        let (temp_from_etot, _) = eval1_mesa_eos_de_and_kap(
            &mut model,
            &chem,
            k,
            true,
            base.egas + base.erad,
            v0,
        )
        .expect("eos_de");
        assert!((temp_from_etot - t0).abs() <= 1.0e-10 * t0);

        model.pgas[k] = base.pgas;
        model.rho[k] = (1.0 / v0) * 1.03;
        model.ln_t[k] = spyres_math::log(t0);
        set_rho_for_new_pgas(&mut model, &chem, k).expect("rho_for_pgas");
        assert!((model.rho[k] - 1.0 / v0).abs() <= 1.0e-10 / v0);

        model.lnd[k] = spyres_math::log(1.0 / v0);
        model.rho[k] = 1.0 / v0;
        model.aux.rsp.egas_rsp[k] = base.egas;
        model.t[k] = t0 * 1.02;
        set_t_for_new_egas(&mut model, &chem, k).expect("t_for_egas");
        assert!((model.t[k] - t0).abs() <= 1.0e-10 * t0);

        model.t[k] = t0 * 0.98;
        set_t_for_new_pgas(&mut model, &chem, k).expect("t_for_pgas");
        assert!((model.t[k] - t0).abs() <= 1.0e-10 * t0);

        model.energy[k] = base.egas + base.erad;
        model.t[k] = t0 * 1.02;
        set_t_for_new_energy(&mut model, &chem, k, 1.0e-11, 1.0e-11)
            .expect("t_for_energy");
        assert!((model.t[k] - t0).abs() <= 1.0e-10 * t0);
    }
}

/// A photo carries the RSP module composition (`xa, X, Z, ...`, written by
/// `rsp_photo_out` and read back by `rsp_photo_in`,
/// `star/private/rsp_def.f90:371-372, 410-411`), so a restart with different
/// `RSP_X`/`RSP_Z` controls keeps the saved composition; the restart also
/// stops map writing (`star/private/rsp_def.f90:433-436`) and restores
/// `tau_factor = rsp_tau_factor` (`star/private/rsp.f90:296`).
#[test]
fn photo_restart_keeps_rsp_module_composition_stops_map_and_restores_tau_factor(
) {
    let mod_text = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read rsp_cepheid_cycle0.mod");
    // A photo restart runs `set_vars` in `finish_load_model`
    // (`star/private/init.f90:899-911`), which needs the opacity base Z
    // (`Zbase = 0.007d0` in `star/test_suite/rsp_Cepheid/inlist_rsp_Cepheid`);
    // the photo carries the model's opacity configuration.
    let controls = StarControls {
        rsp_x: 0.7,
        rsp_z: 0.008,
        zbase: 0.007,
        ..Default::default()
    };
    let mut model =
        read_mod_str(&mod_text, controls.clone(), StarJobControls::default())
            .expect("parse rsp_cepheid_cycle0.mod");
    assert!(model.controls.rsp_flag);
    spyres_star::rsp_setup_model(&mut model, false, false)
        .expect("rsp_setup_model");
    let saved = RspChemCache::from_controls(
        &model.chem_id,
        &model.job,
        &model.controls,
    )
    .expect("chem");
    model.aux.rsp.chem = Some(saved.clone());
    model.aux.rsp.writing_map = true;
    model.aux.rsp.rsp_tau_factor = 3.0;
    model.override_controls_with("test:rsp_io_eos", "test setup", |__cfg| {
        __cfg.tau_factor = 1.0;
    }).unwrap();
    let bytes = write_photo_bytes(&model);

    let mut restart_controls = controls;
    restart_controls.rsp_x = 0.75;
    restart_controls.rsp_z = 0.02;
    restart_controls.tau_factor = 1.0;
    let restarted =
        read_photo_bytes(&bytes, restart_controls, StarJobControls::default())
            .expect("read photo");
    let chem = restarted.aux.rsp.chem.as_ref().expect("photo composition");
    assert_eq!(
        chem.xa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        saved.xa.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(chem.x.to_bits(), saved.x.to_bits());
    assert_eq!(chem.z.to_bits(), saved.z.to_bits());
    assert!(!restarted.aux.rsp.writing_map);
    assert_eq!(restarted.controls.tau_factor.to_bits(), 3.0_f64.to_bits());
    // `finish_rsp_photo_in` restores the photo's arrays after `set_vars`
    // (`star/private/rsp_def.f90:452-482`).
    let nz = model.nz;
    for (name, got, want) in [
        ("T", &restarted.t, &model.t),
        ("Pgas", &restarted.pgas, &model.pgas),
        ("opacity", &restarted.opacity, &model.opacity),
        ("r", &restarted.r, &model.r),
        ("v", &restarted.v, &model.v),
    ] {
        for k in 0..nz {
            assert_eq!(got[k].to_bits(), want[k].to_bits(), "{name}({k})");
        }
    }
}

/// Upstream registers a case's `other_*` hooks in `extras_controls`
/// (`star/job/run_star_support.f90:430`) before `do_load1_star` reads the
/// photo (`:459`), so the `set_vars` of the restart's `finish_load_model`
/// (`star/private/init.f90:899-911`) calls them: here `other_opacity_factor`
/// from `set_micro_vars` (`star/private/micro.f90:152-156`). Without the
/// case's extras no hook runs and `extra_opacity_factor` is
/// `opacity_factor`, as with upstream's default hook.
#[test]
fn photo_restart_installs_case_hooks_before_restart_set_vars() {
    use spyres_star::inlist::runner::StarExtras;
    use spyres_star::read_photo_bytes_with_extras;
    use spyres_star::state::aux_hooks::{StarModelHook, StarModelHookHandle};
    use spyres_star::{StarError, StarModel};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingFactor(Arc<AtomicUsize>);
    impl StarModelHook for CountingFactor {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let nz = model.nz;
            model.aux.extra_opacity_factor[..nz].fill(1.5);
            Ok(())
        }
    }
    struct Extras(Arc<AtomicUsize>);
    impl StarExtras for Extras {
        fn other_opacity_factor_handle(&self) -> Option<StarModelHookHandle> {
            Some(StarModelHookHandle::new(CountingFactor(Arc::clone(
                &self.0,
            ))))
        }
    }

    let mod_text = std::fs::read_to_string(
        rsp_fixture_dir().join("rsp_cepheid_cycle0.mod"),
    )
    .expect("read rsp_cepheid_cycle0.mod");
    let controls = StarControls {
        rsp_x: 0.7,
        rsp_z: 0.008,
        zbase: 0.007,
        ..Default::default()
    };
    let mut model =
        read_mod_str(&mod_text, controls.clone(), StarJobControls::default())
            .expect("parse rsp_cepheid_cycle0.mod");
    spyres_star::rsp_setup_model(&mut model, false, false)
        .expect("rsp_setup_model");
    let bytes = write_photo_bytes(&model);
    let mut restart_controls = controls;
    restart_controls.use_other_opacity_factor = true;

    let calls = Arc::new(AtomicUsize::new(0));
    let restarted = read_photo_bytes_with_extras(
        &bytes,
        restart_controls.clone(),
        StarJobControls::default(),
        &Extras(Arc::clone(&calls)),
    )
    .expect("restart with hooks");
    assert!(
        calls.load(Ordering::SeqCst) > 0,
        "hook ran in restart set_vars"
    );
    assert!(restarted.aux.extra_opacity_factor[..restarted.nz]
        .iter()
        .all(|&f| f.to_bits() == 1.5_f64.to_bits()));

    let plain =
        read_photo_bytes(&bytes, restart_controls, StarJobControls::default())
            .expect("restart without hooks");
    assert!(plain.aux.extra_opacity_factor[..plain.nz]
        .iter()
        .all(|&f| f.to_bits() == plain.controls.opacity_factor.to_bits()));
}
