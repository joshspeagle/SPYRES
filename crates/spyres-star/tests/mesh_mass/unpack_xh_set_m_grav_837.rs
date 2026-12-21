// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `#837` (`unpack_xh`, `set_m_grav_and_grav`, and `set_rmid`
//! separation of concerns matching MESA `26.4.1` `star/private/hydro_vars.f90:271-367`,
//! `star/private/star_utils.f90:387-410, 1024-1064`, `star/private/rsp.f90:178, 199`,
//! and `star/private/rsp_def.f90:520-586, 778-861`).

#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss, clippy::manual_midpoint)]

use spyres_const::{M_SUN, PI, R_SUN, STANDARD_CGRAV};
use spyres_math::{exp, log, pow, pow3};
use spyres_star::rsp::def::RspDerivedConsts;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::rsp::grid::{set_star_vars_rsp, RspEnvGrid};
use spyres_star::{
    copy_results, finish_build_rsp_model, StarControls, StarError,
    StarJobControls, StarModel, VarLayout,
};

fn build_basic_geometry_model() -> StarModel {
    let nz = 4_usize;
    let mut model = StarModel::new(
        nz,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.m_center = 1.0 * M_SUN;
    model.xmstar = 0.2 * M_SUN;
    model.mstar = model.m_center + model.xmstar;
    model.r_center = 0.5 * R_SUN;
    model.dq = vec![0.25; nz];
    model.set_qs().expect("set_qs");
    model.set_xqs().expect("set_xqs");
    model.set_m_and_dm();
    for k in 0..nz {
        model.ln_r[k] = log((2.0 - 0.3 * (k as f64)) * R_SUN);
        model.cgrav[k] = STANDARD_CGRAV * (1.0 + 0.05 * (k as f64));
        model.aux.mass_correction[k] = 0.999 - 0.001 * (k as f64);
    }
    model
}

#[test]
fn test_set_m_grav_and_grav_reads_xh_lnr_preserves_r_rmid_and_errors_short_xh()
{
    let mut model = build_basic_geometry_model();
    model.pack_xh();
    let r_sentinels = [1.23e10, 2.34e10, 3.45e10, 4.56e10];
    let rmid_sentinels = [9.87e9, 8.76e9, 7.65e9, 6.54e9];
    model.r.copy_from_slice(&r_sentinels);
    model.rmid.copy_from_slice(&rmid_sentinels);
    // Diverge `model.ln_r[0]` from `xh(i_lnR, 0)` to confirm `set_m_grav_and_grav`
    // follows upstream `get_r_and_lnR_from_xh` (`star_utils.f90:405-408, 423-424`).
    let xh_lnr0 = model.xh[model.layout.i_lnr];
    model.ln_r[0] = xh_lnr0 + 0.25;

    for mass_corr in [false, true] {
        model.override_controls_with("test:unpack_xh_set_m_grav_837", "test setup", |__cfg| {
            __cfg.use_mass_corrections = mass_corr;
        }).unwrap();
        model.set_m_grav_and_grav().expect("set_m_grav_and_grav");
        for k in 0..model.nz {
            assert_eq!(
                model.r[k].to_bits(),
                r_sentinels[k].to_bits(),
                "set_m_grav_and_grav must not mutate r[{k}]"
            );
            assert_eq!(
                model.rmid[k].to_bits(),
                rmid_sentinels[k].to_bits(),
                "set_m_grav_and_grav must not mutate rmid[{k}]"
            );
            let r_from_xh =
                exp(model.xh[k * model.layout.nvar_hydro + model.layout.i_lnr]);
            let expected_grav =
                model.cgrav[k] * model.m_grav[k] / (r_from_xh * r_from_xh);
            assert_eq!(
                model.grav[k].to_bits(),
                expected_grav.to_bits(),
                "grav[{k}] must use exp(xh(i_lnR, k))"
            );
        }
    }

    // Short `xh` must return an explicit error, never silently skip/fallback.
    model.xh.pop();
    let err = model
        .set_m_grav_and_grav()
        .expect_err("short xh must fail set_m_grav_and_grav");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
}

#[test]
fn test_unpack_xh_sets_rho_t_r_and_set_rmid_bounds_and_latch() {
    let mut model = build_basic_geometry_model();
    model.lnd = vec![-12.5, -11.5, -10.5, -9.5];
    model.ln_t = vec![10.1, 10.6, 11.1, 11.6];
    model.lum = vec![1.0e33, 0.9e33, 0.8e33, 0.7e33];
    model.pack_xh();
    model.rho.fill(0.0);
    model.t.fill(0.0);
    model.r.fill(0.0);

    model.unpack_xh();
    for k in 0..model.nz {
        assert_eq!(model.rho[k].to_bits(), exp(model.lnd[k]).to_bits());
        assert_eq!(model.t[k].to_bits(), exp(model.ln_t[k]).to_bits());
        assert_eq!(model.r[k].to_bits(), exp(model.ln_r[k]).to_bits());
    }

    // Volumetric `set_rmid` vs linear RSP `set_rmid`, plus `rmid_start < 0` latch.
    model.override_controls_with("test:unpack_xh_set_m_grav_837", "test setup", |__cfg| {
        __cfg.rsp_flag = false;
    }).unwrap();
    model.set_rmid().expect("volumetric set_rmid");
    let latched_start = model.rmid.clone();
    assert_eq!(model.aux.rmid_start, latched_start);
    for k in 0..model.nz {
        let r_in = if k + 1 < model.nz {
            model.r[k + 1]
        } else {
            model.r_center
        };
        let want = pow(0.5 * (pow3(model.r[k]) + pow3(r_in)), 1.0 / 3.0);
        assert_eq!(model.rmid[k].to_bits(), want.to_bits());
    }

    model.override_controls_with("test:unpack_xh_set_m_grav_837", "test setup", |__cfg| {
        __cfg.rsp_flag = true;
    }).unwrap();
    model.set_rmid_range(1, 3).expect("partial rsp set_rmid");
    assert_ne!(
        model.rmid[0].to_bits(),
        (0.5 * (model.r[0] + model.r[1])).to_bits()
    );
    assert_eq!(
        model.rmid[1].to_bits(),
        (0.5 * (model.r[1] + model.r[2])).to_bits()
    );
    assert_eq!(
        model.rmid[2].to_bits(),
        (0.5 * (model.r[2] + model.r[3])).to_bits()
    );
    // `rmid_start` stays latched across subsequent `set_rmid` calls until reset.
    assert_eq!(model.aux.rmid_start, latched_start);

    // Upstream `set_rmid` (`star_utils.f90:1024-1064`) sets `ierr = 0` without
    // erroring when `r[k] < r_inner`.
    model.r[2] = model.r[3] * 0.5;
    model
        .set_rmid()
        .expect("set_rmid must not reject r < r_inner");

    // Out-of-bounds `set_rmid_range` must return `InvalidInput`, never silently clamp.
    let err = model
        .set_rmid_range(3, model.nz + 1)
        .expect_err("out-of-bounds range must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");

    // `pack_xh` / `unpack_xh` must preserve `hp_face <= 0.0` (the sentinel
    // `set_RSP2_vars` uses to initialize from `get_scale_height_face_val`,
    // `hydro_rsp2.f90:63-66`) and physical values `< 1.0` (`hydro_vars.f90:323-325`).
    let mut hp_model = build_basic_geometry_model();
    hp_model.override_controls_with("test:unpack_xh_set_m_grav_837", "test setup", |__cfg| {
        __cfg.rsp2_flag = true;
    }).unwrap();
    hp_model.layout = VarLayout::with_rsp2(2, true, false, true);
    hp_model.lnd = vec![-12.5, -11.5, -10.5, -9.5];
    hp_model.ln_t = vec![10.1, 10.6, 11.1, 11.6];
    hp_model.lum = vec![1.0e33; 4];
    hp_model.aux.rsp.resize(4);
    hp_model.aux.rsp.hp_face = vec![0.0, 0.25, -1.0, 2.5e9];
    hp_model.pack_xh();
    hp_model.aux.rsp.hp_face.fill(-99.0);
    hp_model.unpack_xh();
    assert_eq!(hp_model.aux.rsp.hp_face, vec![0.0, 0.25, -1.0, 2.5e9]);
}

#[test]
fn test_rsp_build_r_uses_two_round_trips_not_three() {
    // Pick radii where three consecutive (exp o log) round trips differ from
    // two, so any spurious round trip inside `finish_build_rsp_model` fails.
    let find_distinguishable_r = |base: f64| -> f64 {
        for delta in 0_u64..10_000 {
            let r0 = f64::from_bits(base.to_bits() + delta);
            let r1 = exp(log(r0));
            let r2 = exp(log(r1));
            let r3 = exp(log(r2));
            if r1.to_bits() != r0.to_bits()
                && r2.to_bits() != r1.to_bits()
                && r3.to_bits() != r2.to_bits()
            {
                return r0;
            }
        }
        panic!("expected three distinct (exp o log) round trips near {base}");
    };
    let r_outer = find_distinguishable_r(3.0e12);
    let r_inner = find_distinguishable_r(2.0e12);

    let mut ctrl = StarControls {
        rsp_flag: true,
        v_flag: true,
        rsp_mass: 4.0,
        rsp_teff: 6000.0,
        rsp_l: 1400.0,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    ctrl.zbase = ctrl.rsp_z;
    let job = StarJobControls {
        create_rsp_model: true,
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let dc = RspDerivedConsts::from_config(&ctrl.rsp, 2);
    let mut model = StarModel::new(2, vec![2, 7], job.clone(), ctrl.clone());
    let chem =
        RspChemCache::from_controls(&model.chem_id, &job, &ctrl).expect("chem");

    let r_center = 1.0e12_f64;
    let dm0 = 1.0e28_f64;
    let dm1 = 1.0e28_f64;
    model.m_center = 3.9 * M_SUN;
    model.xmstar = dm0 + dm1;
    model.mstar = model.m_center + model.xmstar;
    model.r_center = r_center;
    model.cgrav.fill(STANDARD_CGRAV);
    let vol1 = (4.0 / 3.0) * PI * (pow3(r_inner) - pow3(r_center)) / dm1;
    let vol2 = (4.0 / 3.0) * PI * (pow3(r_outer) - pow3(r_inner)) / dm0;

    let mut grid = RspEnvGrid::new(2);
    grid.m[1] = model.m_center + dm1;
    grid.m[2] = model.m_center + dm1 + dm0;
    grid.dm[1] = dm1;
    grid.dm[2] = dm0;
    grid.dm_bar[1] = dm1;
    grid.dm_bar[2] = 0.5 * (dm1 + dm0);
    grid.r[1] = r_inner;
    grid.r[2] = r_outer;
    grid.vol[1] = vol1;
    grid.vol[2] = vol2;
    grid.t[1] = 1.0e5;
    grid.t[2] = 6000.0;
    grid.p[1] = 1.0e6;
    grid.p[2] = 1.0e4;
    grid.lr[1] = 1.4e36;
    grid.lr[2] = 1.4e36;

    finish_build_rsp_model(&mut model, &chem, &dc, &grid, 1.4e36)
        .expect("finish_build_rsp_model");
    assert_eq!(model.r[0].to_bits(), r_outer.to_bits());
    assert_eq!(model.r[1].to_bits(), r_inner.to_bits());
    let base0 = 0;
    let base1 = model.layout.nvar_hydro;
    let i_lnr = model.layout.i_lnr;
    assert_eq!(
        model.xh[base0 + i_lnr].to_bits(),
        log(r_outer).to_bits(),
        "finish_build_rsp_model must pack xh before set_m_grav_and_grav"
    );
    assert_eq!(model.xh[base1 + i_lnr].to_bits(), log(r_inner).to_bits());

    set_star_vars_rsp(&mut model, &dc).expect("set_star_vars_rsp");
    let r_after_set = [exp(log(r_outer)), exp(log(r_inner))];
    assert_eq!(model.r[0].to_bits(), r_after_set[0].to_bits());
    assert_eq!(model.r[1].to_bits(), r_after_set[1].to_bits());

    copy_results(&mut model, &dc).expect("copy_results");
    let r_after_copy = [exp(log(r_after_set[0])), exp(log(r_after_set[1]))];
    assert_eq!(model.r[0].to_bits(), r_after_copy[0].to_bits());
    assert_eq!(model.r[1].to_bits(), r_after_copy[1].to_bits());
    assert_ne!(model.r[0].to_bits(), exp(log(r_after_copy[0])).to_bits());
    assert_ne!(model.r[1].to_bits(), exp(log(r_after_copy[1])).to_bits());
}

#[test]
fn test_rsp_eval_eos_syncs_lnd_and_lnt_to_xh_before_unpack() {
    use spyres_star::{
        eval_mesa_eos_and_kap, set_rho_for_new_pgas, set_t_for_new_pgas,
    };

    let mut ctrl = StarControls {
        rsp_flag: true,
        v_flag: true,
        rsp_mass: 4.0,
        rsp_teff: 6000.0,
        rsp_l: 1400.0,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    ctrl.zbase = ctrl.rsp_z;
    let job = StarJobControls {
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let mut model = StarModel::new(1, vec![2, 7], job.clone(), ctrl.clone());
    model.m_center = 3.9 * M_SUN;
    model.dm[0] = 1.0e28;
    model.xmstar = model.dm[0];
    model.m[0] = model.m_center + model.dm[0];
    model.r_center = 1.0e12;
    model.r[0] = 1.1e12;
    model.ln_r[0] = log(model.r[0]);
    let t_init = 5_077.123_516_012_709_f64;
    let vol = 1.0e8_f64;
    model.t[0] = t_init;
    model.ln_t[0] = log(t_init);
    model.lnd[0] = log(1.0 / vol);
    model.rho[0] = exp(model.lnd[0]);
    model.pack_xh();

    // Perturb `t` slightly so `eval_mesa_eos_and_kap` writes a distinct `ln_t`
    // and must keep `xh[i_lnt]` synchronized (`rsp_eval_eos_and_kap.f90:216-219`).
    let t_eval = f64::from_bits(t_init.to_bits() + 4);
    let chem =
        RspChemCache::from_controls(&model.chem_id, &job, &ctrl).expect("chem");
    model.cell_xa_mut(0).copy_from_slice(&chem.xa);
    eval_mesa_eos_and_kap(&mut model, &chem, Some(0), t_eval, vol)
        .expect("eval_mesa_eos_and_kap");
    let expected_t = model.t[0];
    let expected_lnt = model.ln_t[0];
    let expected_rho = model.rho[0];
    let expected_log_rho = model.lnd[0];
    assert_eq!(
        model.xh[model.layout.i_lnt].to_bits(),
        expected_lnt.to_bits()
    );
    assert_eq!(
        model.xh[model.layout.i_lnd].to_bits(),
        expected_log_rho.to_bits()
    );
    model.unpack_xh();
    assert_eq!(model.t[0].to_bits(), expected_t.to_bits());
    assert_eq!(model.rho[0].to_bits(), expected_rho.to_bits());

    // Inversion helpers must likewise keep `xh[i_lnd]` / `xh[i_lnt]` updated
    // (`rsp_eval_eos_and_kap.f90:887, 1002`).
    model.pgas[0] *= 1.05;
    set_rho_for_new_pgas(&mut model, &chem, 0).expect("set_rho_for_new_pgas");
    let rho_inv = model.rho[0];
    assert_eq!(
        model.xh[model.layout.i_lnd].to_bits(),
        model.lnd[0].to_bits()
    );
    model.unpack_xh();
    assert_eq!(model.rho[0].to_bits(), rho_inv.to_bits());

    model.pgas[0] *= 1.05;
    set_t_for_new_pgas(&mut model, &chem, 0).expect("set_t_for_new_pgas");
    let t_inv = model.t[0];
    assert_eq!(
        model.xh[model.layout.i_lnt].to_bits(),
        model.ln_t[0].to_bits()
    );
    model.unpack_xh();
    assert_eq!(model.t[0].to_bits(), t_inv.to_bits());

    // Short `xh` must fail `store_cell_*_in_xh` rather than silently skipping.
    model.xh.clear();
    let short_err =
        eval_mesa_eos_and_kap(&mut model, &chem, Some(0), t_eval, vol)
            .expect_err("short xh must fail store_eos_cell");
    assert!(
        matches!(short_err, StarError::InvalidInput(_)),
        "{short_err}"
    );
}
