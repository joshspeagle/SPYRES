// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mesh/support.rs`.

use crate::controls::mix_wind::MixWindControls;
use crate::controls::{StarControls, StarError, StarJobControls};
use crate::mesh::support::set_delta_gval_max_with_controls;
use crate::state::model::StarModel;
use spyres_chem::{category_id, NUM_CATEGORIES};
use spyres_const::LN10;

#[test]
fn test_mesh_dlog_pnhe4_and_photo_target_mesa_category_indices() {
    let mut model = StarModel::new(
        3,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.ln_peos = vec![10.0 * LN10, 10.1 * LN10, 10.2 * LN10];
    model.aux.eps_nuc_categories = vec![[0.0; NUM_CATEGORIES]; 3];

    // Put a steep burning gradient strictly in `ipnhe4` (0-based slot 19).
    let i_pnhe4 = category_id("pnhe4") - 1;
    let i_photo = category_id("photo") - 1;
    assert_eq!(i_pnhe4, 19);
    assert_eq!(i_photo, 20);
    model.aux.eps_nuc_categories[0][i_pnhe4] = 1.0e4;
    model.aux.eps_nuc_categories[1][i_pnhe4] = 1.0e7;
    model.aux.eps_nuc_categories[2][i_pnhe4] = 1.0e10;

    let mw_base = MixWindControls {
        mesh_dlog_eps_min_for_extra: 2.0,
        mesh_dlog_eps_dlogp_full_off: 0.5,
        mesh_dlog_eps_dlogp_full_on: 1.0,
        mesh_delta_coeff_factor_smooth_iters: 0,
        mesh_dlog_pnhe4_dlogp_extra: 1.0,
        mesh_dlog_photo_dlogp_extra: 1.0,
        ..MixWindControls::default()
    };

    // Activating only `mesh_dlog_photo_dlogp_extra` must not refine a pure `pnhe4` gradient.
    let mut mw_photo_only = mw_base.clone();
    mw_photo_only.mesh_dlog_photo_dlogp_extra = 0.2;
    let dg_photo =
        set_delta_gval_max_with_controls(&model, &mw_photo_only, &model.xa)
            .expect("photo only");
    assert!(
        dg_photo.iter().all(|&v| (v - 1.0).abs() < 1.0e-12),
        "photo extra must ignore slot 19 (pnhe4): {dg_photo:?}"
    );

    // Activating `mesh_dlog_pnhe4_dlogp_extra` must refine slot 19 (`pnhe4`).
    let mut mw_pnhe4_only = mw_base;
    mw_pnhe4_only.mesh_dlog_pnhe4_dlogp_extra = 0.2;
    let dg_pnhe4 =
        set_delta_gval_max_with_controls(&model, &mw_pnhe4_only, &model.xa)
            .expect("pnhe4 only");
    assert!(
        dg_pnhe4[1] < 0.25 && dg_pnhe4[2] < 0.25,
        "pnhe4 extra must refine slot 19 (pnhe4): {dg_pnhe4:?}"
    );
}

#[test]
fn test_do1_dlog_eps_dlogp_rejects_short_eps_nuc_categories() {
    let mut model = StarModel::new(
        3,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.aux.eps_nuc_categories.truncate(1);
    let mw = MixWindControls {
        mesh_dlog_pp_dlogp_extra: 0.2,
        ..MixWindControls::default()
    };
    let err = set_delta_gval_max_with_controls(&model, &mw, &model.xa)
        .expect_err("short eps_nuc_categories must error instead of silent Ok");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}
