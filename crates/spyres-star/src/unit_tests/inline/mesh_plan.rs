// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for [`PlanCtx::split1`] (`star/private/mesh_plan.f90:404-409`).

use super::*;
use crate::controls::{StarControls, StarJobControls};

fn build_unit_plan_fixture<'a>(
    model: &'a StarModel,
    mw: &'a MixWindControls,
    fcns: &'a MeshFunctionData,
    max_allowed_nz: isize,
    xq_old_0: &[f64],
    dq_old_0: &[f64],
) -> PlanCtx<'a> {
    let nz_old = dq_old_0.len();
    let mut xq_old = vec![0.0; nz_old + 1];
    xq_old[1..=nz_old].copy_from_slice(xq_old_0);
    let mut dq_old = vec![0.0; nz_old + 1];
    dq_old[1..=nz_old].copy_from_slice(dq_old_0);
    PlanCtx {
        model,
        mw,
        xa: &model.xa,
        nz_old,
        max_allowed_nz,
        okay_to_merge: false,
        max_k_old_for_split: (nz_old as isize) - 1,
        min_k_old_for_split: 1,
        xq_old,
        dq_old,
        min_dq: 1.0e-2,
        max_dq: 0.9,
        min_dq_for_split: 1.0e-2,
        mesh_max_allowed_ratio: 2.0,
        do_not_split: vec![false; nz_old + 1],
        num_gvals: 1,
        fcns,
        delta_gval_max: vec![0.5; nz_old + 1],
        max_dq_cntr: 0.35,
        max_surface_cell_dq: 0.10,
        min_surface_cell_dq: 0.0,
        max_num_subcells: 10,
        max_num_merge_cells: 10,
        max_num_merge_surface_cells: 10,
    }
}

#[test]
fn test_split1_increments_nz_new_before_max_allowed_nz_error() {
    let dq_old_0 = [0.10, 0.35, 0.25, 0.15, 0.10, 0.05];
    let xq_old_0 = [0.0, 0.10, 0.45, 0.70, 0.85, 0.95];
    let model = StarModel::new(
        dq_old_0.len(),
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mw = MixWindControls::default();
    let fcns = MeshFunctionData {
        names: vec![String::from("xa_h1")],
        is_xa_function: vec![true],
        is_logt_function: vec![false],
        vals: vec![1.0; dq_old_0.len()],
    };
    let ctx =
        build_unit_plan_fixture(&model, &mw, &fcns, 4, &xq_old_0, &dq_old_0);

    let mut st = PlanState::with_capacity(dq_old_0.len());
    st.nz_new = 4;
    st.xq_new[1..=4].copy_from_slice(&[0.0, 0.10, 0.45, 0.70]);
    st.dq_new[1..=4].copy_from_slice(&[0.10, 0.35, 0.25, 0.30]);
    st.which_gval[1..=4].copy_from_slice(&[1, 1, 1, 0]);
    st.comes_from[1..=4].copy_from_slice(&[1, 2, 3, 4]);

    let err = ctx
        .split1(&mut st, 2)
        .expect_err("split1 must fail when nz_new exceeds max_allowed_nz");
    assert!(matches!(err, StarError::InvalidInput(_)));
    assert_eq!(
        st.nz_new, 5,
        "split1 must increment st.nz_new before returning max_allowed_nz error (mesh_plan.f90:404-409)"
    );
}

#[test]
fn test_split1_non_merger_and_from_merger_split_coordinates() {
    let dq_old_0 = [0.15, 0.15, 0.15, 0.15, 0.20, 0.20];
    let xq_old_0 = [0.0, 0.15, 0.30, 0.45, 0.60, 0.80];
    let model = StarModel::new(
        dq_old_0.len(),
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mw = MixWindControls::default();
    let fcns = MeshFunctionData {
        names: vec![String::from("xa_h1")],
        is_xa_function: vec![true],
        is_logt_function: vec![false],
        vals: vec![1.0; dq_old_0.len()],
    };
    let ctx =
        build_unit_plan_fixture(&model, &mw, &fcns, 64, &xq_old_0, &dq_old_0);

    // Non-merger split halves dq_new[k].
    let mut st_non = PlanState::with_capacity(dq_old_0.len());
    st_non.nz_new = 6;
    st_non.xq_new[1..=6].copy_from_slice(&xq_old_0);
    st_non.dq_new[1..=6].copy_from_slice(&dq_old_0);
    st_non.which_gval[1..=6].copy_from_slice(&[1, 1, 1, 1, 1, 0]);
    st_non.comes_from[1..=6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    ctx.split1(&mut st_non, 5).expect("non-merger split");
    assert_eq!(st_non.nz_new, 7);
    assert_eq!(st_non.dq_new[5].to_bits(), 0.10_f64.to_bits());
    assert_eq!(st_non.dq_new[6].to_bits(), 0.10_f64.to_bits());

    // Merger split breaks merged cell (2..=4, dq = 0.45) along old boundary.
    let mut st_merg = PlanState::with_capacity(dq_old_0.len());
    st_merg.nz_new = 4;
    st_merg.xq_new[1..=4].copy_from_slice(&[0.0, 0.15, 0.60, 0.80]);
    st_merg.dq_new[1..=4].copy_from_slice(&[0.15, 0.45, 0.20, 0.20]);
    st_merg.which_gval[1..=4].copy_from_slice(&[1, 1, 1, 0]);
    st_merg.comes_from[1..=4].copy_from_slice(&[1, 2, 5, 6]);
    ctx.split1(&mut st_merg, 2).expect("from_merger split");
    assert_eq!(st_merg.nz_new, 5);
    assert_eq!(st_merg.comes_from[2], 2);
    assert_eq!(st_merg.comes_from[3], 3);
    assert_eq!(st_merg.dq_new[2].to_bits(), 0.15_f64.to_bits());
    assert_eq!(st_merg.dq_new[3].to_bits(), (0.15_f64 + 0.15_f64).to_bits());
}

#[test]
fn test_do_mesh_plan_rejects_zero_max_num_subcells_without_clamp() {
    let dq_old_0 = [0.25, 0.25, 0.25, 0.25];
    let xq_old_0 = [0.0, 0.25, 0.50, 0.75];
    let mut model = StarModel::new(
        dq_old_0.len(),
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.r = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    model.ln_r = model.r.iter().map(|&r| spyres_math::log(r)).collect();
    model.csound = vec![1.0e7; 4];
    model.gradr = vec![0.1; 4];
    model.grada = vec![0.4; 4];
    let mw = MixWindControls {
        max_num_subcells: 0,
        ..MixWindControls::default()
    };
    let fcns = MeshFunctionData {
        names: vec![String::from("xa_h1")],
        is_xa_function: vec![true],
        is_logt_function: vec![false],
        vals: vec![0.0, 1.0, 2.0, 3.0],
    };
    let err = do_mesh_plan(
        &model,
        &mw,
        &xq_old_0,
        &dq_old_0,
        1.0e-3,
        0.5,
        1.0e-3,
        2.5,
        &[false; 4],
        &fcns,
        &[0.5; 4],
        0.5,
        0.5,
        0.0,
    )
    .expect_err("max_num_subcells = 0 must not clamp to 1");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}
