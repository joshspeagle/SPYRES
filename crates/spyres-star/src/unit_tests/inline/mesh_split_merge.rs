// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `mesh/split_merge.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_get_cell_energies_u_flag_uses_pow2_grouping() {
    let mut model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    let dm = 1.3e29_f64;
    let u = 3.7e5_f64;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
        ctl_mut.rsp2_flag = false;
    }).unwrap();
    model.cgrav[0] = 0.0;
    model.dm[0] = dm;
    model.energy[0] = 1.0e14;
    model.u[0] = u;

    let (_, ke, _, _, _) =
        get_cell_energies(&model, 0).expect("get_cell_energies");
    let expected_ke = 0.5 * dm * spyres_math::pow2(u);
    let legacy_ke = 0.5 * dm * u * u;
    assert_ne!(expected_ke.to_bits(), legacy_ke.to_bits());
    assert_eq!(ke.to_bits(), expected_ke.to_bits());
}

#[test]
fn test_split_merge_small_mesh_and_rsp2_cell_energies() {
    let mut model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = true;
    }).unwrap();
    model.resize_zones(1);
    // A one-cell merge reads cell 0 (`adjust_mesh_split_merge.f90:528-541`).
    let err_merge = do_merge(&mut model, 1, &mut vec![false; 1])
        .expect_err("do_merge nz < 2 must return explicit #169/#1416 error");
    assert!(err_merge.to_string().contains("#1416"), "{err_merge}");

    model.resize_zones(0);
    let err = remesh_split_merge(&mut model)
        .expect_err("nz == 0 must return explicit #169/#1416 error");
    assert!(err.to_string().contains("#1416"), "{err}");

    let err_prev = preview_split_merge_amr(&model)
        .expect_err("preview nz == 0 must return explicit #169/#1416 error");
    assert!(err_prev.to_string().contains("#1416"), "{err_prev}");

    model.resize_zones(2);
    let err_split = do_split(&mut model, 1, 1.0, &mut vec![false; 2])
        .expect_err("do_split nz < 3 must return explicit #169/#1416 error");
    assert!(err_split.to_string().contains("#1416"), "{err_split}");

    let mut rsp_m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    rsp_m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = true;
        ctl_mut.u_flag = false;
        ctl_mut.v_flag = false;
    }).unwrap();
    rsp_m.cgrav[0] = 0.0;
    rsp_m.dm[0] = 2.0e28;
    rsp_m.energy[0] = 1.0e14;
    let w0 = 1.2345e5_f64;
    rsp_m.aux.rsp.w[0] = w0;
    let (_, _, _, _, etrb) =
        get_cell_energies(&rsp_m, 0).expect("rsp2 get_cell_energies");
    let expected_etrb = spyres_math::pow2(w0) * rsp_m.dm[0];
    assert_eq!(etrb.to_bits(), expected_etrb.to_bits());
}

#[test]
fn test_split_merge_nan_operand_order_and_negative_zero_ke_parity() {
    // 1. `split1_non_negative` matches `maxsd 0.0, minsd 1.0, val +/- expr`:
    //    when `grad` is NaN, `x_l`/`x_r` hit `(1.0, 1.0)` (not `0.0`).
    let (nl, nr) = split1_non_negative(0.4, f64::NAN, 1.0, 3.0, 2.0, 1.0);
    let expected: f64 = (0.4 * 3.0) / 3.0;
    assert_eq!(nl.to_bits(), expected.to_bits());
    assert_eq!(nr.to_bits(), expected.to_bits());

    // 2. `biggest_smallest` `log_zoning` uses `f_max_mesa(r_center, 1.0)`
    //    (`adjust_mesh_split_merge.o:0x8306`): `r_center = NaN` collapses to 1.0.
    let mut m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.split_merge_amr_log_zoning = true;
        ctl_mut.mix_wind.split_merge_amr_hybrid_zoning = false;
    }).unwrap();
    m.r_center = f64::NAN;
    let has_undergone = vec![false; m.nz];
    let (_, _, i_big, i_small) = biggest_smallest(&m, 1.0, &has_undergone)
        .expect("log_zoning NaN r_center");
    assert_ne!(i_big, 0);
    assert_ne!(i_small, 0);

    // 3. `biggest_smallest` `hybrid_zoning` uses `f_max_mesa(1.0, r_core_cm)`
    //    (`adjust_mesh_split_merge.o:0x6c43`): `r_core_cm = r_center = NaN`
    //    propagates `NaN` into `target_dlnr_envelope`, leaving `too_big = 0.0`.
    m.r_center = f64::NAN;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.split_merge_amr_hybrid_zoning = true;
        ctl_mut.mix_wind.split_merge_amr_log_zoning = false;
        ctl_mut.mix_wind.split_merge_amr_nz_r_core = 100;
        ctl_mut.mix_wind.split_merge_amr_r_core_cm = 0.0;
        ctl_mut.mix_wind.split_merge_amr_nz_r_core_fraction = 0.0;
    }).unwrap();
    let (too_big, too_small, _, _) = biggest_smallest(&m, 1.0, &has_undergone)
        .expect("hybrid NaN r_core_cm");
    assert_eq!(too_big.to_bits(), 0.0_f64.to_bits());
    assert!(too_small >= 0.0);

    // 4. `do_merge` negative velocity sign (`u < 0`) preserved through
    //    `(ke / (0.5 * dm)).sqrt()` without `.max(0.0)`.
    let mut m_merge =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    m_merge.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
        ctl_mut.v_flag = false;
        ctl_mut.rsp2_flag = false;
    }).unwrap();
    m_merge.u[0] = -1.2e4;
    m_merge.u[1] = 0.8e4;
    let expected_u0 = -{
        let (_, ke0, _, _, _) = get_cell_energies(&m_merge, 0).expect("ke0");
        let (_, ke1, _, _, _) = get_cell_energies(&m_merge, 1).expect("ke1");
        let dm = m_merge.dm[0] + m_merge.dm[1];
        ((ke0 + ke1) / (0.5 * dm)).sqrt()
    };
    let nz0 = m_merge.nz;
    let mut has_undergone = vec![false; nz0];
    do_merge(&mut m_merge, 1, &mut has_undergone).expect("do_merge neg u");
    assert_eq!(m_merge.u[0].to_bits(), expected_u0.to_bits());
}

#[test]
fn test_flipped_hybrid_zoning_reads_snan_target_dr_core_outside_core() {
    // `target_dr_core` is the `-finit-real=snan` value on the flipped branch
    // (`star/private/adjust_mesh_split_merge.f90:253, 362`;
    // `adjust_mesh_split_merge.o` `remesh_split_merge+0x6aa6`): every cell
    // outside `r_core_cm` has a NaN baseline, so none is split.
    let mut m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        let mw = &mut ctl_mut.mix_wind;
        mw.split_merge_amr_hybrid_zoning = false;
        mw.split_merge_amr_flipped_hybrid_zoning = true;
        mw.split_merge_amr_r_core_cm = 1.0;
        mw.split_merge_amr_nz_baseline = 10;
        mw.split_merge_amr_nz_r_core = 5;
        mw.split_merge_amr_okay_to_split_1 = true;
        mw.split_merge_amr_okay_to_split_nz = true;
        mw.merge_amr_max_abs_du_div_cs = -1.0;
    })
    .unwrap();
    let has_undergone = vec![false; m.nz];
    let (too_big, too_small, i_big, i_small) =
        biggest_smallest(&m, 1.0, &has_undergone)
            .expect("flipped hybrid zoning is ported");
    assert_eq!(too_big.to_bits(), 0.0_f64.to_bits());
    assert_eq!(i_big, -1);
    // The undersize ratio is `max(dq_min/dq, NaN)` = NaN (`maxsd` returns
    // its source operand), so no cell is merged either.
    assert_eq!(too_small.to_bits(), 0.0_f64.to_bits());
    assert_eq!(i_small, -1);
}

#[test]
fn test_do_merge_resets_rmid_start_of_merged_cell() {
    // `s% rmid_start(i) = -1` then `set_rmid(s, i, i)` stores the merged
    // cell's new `rmid` (`star/private/adjust_mesh_split_merge.f90:689-690`,
    // `star_utils.f90:1059`); the other entries are not shifted.
    let mut m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = false;
        ctl_mut.v_flag = false;
        ctl_mut.rotation_flag = false;
        ctl_mut.mix_wind.split_merge_amr_avoid_repeated_remesh = false;
    }).unwrap();
    let nz0 = m.nz;
    m.aux.rmid_start = (0..nz0).map(|k| 1.0e9 + k as f64).collect();
    let i_merge = nz0 / 2;
    let mut has_undergone = vec![false; nz0];
    do_merge(&mut m, i_merge, &mut has_undergone).expect("do_merge");
    assert_eq!(m.nz, nz0 - 1);
    let merged: Vec<usize> = (0..m.nz)
        .filter(|&k| {
            m.aux.rmid_start[k].to_bits() != (1.0e9 + k as f64).to_bits()
        })
        .collect();
    assert_eq!(merged.len(), 1, "{merged:?}");
    let k = merged[0];
    assert_eq!(m.aux.rmid_start[k].to_bits(), m.rmid[k].to_bits());
}

#[test]
fn test_do_mesh_runs_split_merge_below_remesh_dt_limit() {
    // `do_mesh` calls `remesh_split_merge` with no `remesh_dt_limit` check;
    // only `remesh` has one (`star/private/evolve.f90:1975-1976`,
    // `adjust_mesh.f90:99`; #778).
    let mut m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mix_wind.use_split_merge_amr = true;
        ctl_mut.mix_wind.split_merge_amr_max_iters = 0;
        ctl_mut.mix_wind.split_merge_amr_dq_min = 0.0;
    }).unwrap();
    {
        let val_rhs = 0.5
        * m.dq[..m.nz]
            .iter()
            .fold(0.0_f64, |acc, &x| spyres_math::f_max_mesa(acc, x));
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.split_merge_amr_dq_max = val_rhs;
        }).unwrap();
    }
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.remesh_dt_limit = 1.0e99;
    }).unwrap();
    m.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.zbase = 0.02;
    }).unwrap();
    m.doing_first_model_of_run = false;
    m.dt = 1.0;
    let dt_prev = m.dt;
    let (ns, _nm, _) =
        crate::evolve::support::remesh_star_before_step(&mut m, dt_prev)
            .expect("split-merge remesh");
    assert!(ns > 0, "split-merge AMR must run below remesh_dt_limit");
}
