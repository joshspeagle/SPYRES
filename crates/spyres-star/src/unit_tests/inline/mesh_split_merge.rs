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
    model.controls.u_flag = true;
    model.controls.rsp2_flag = false;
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
    model.controls.okay_to_remesh = true;
    model.resize_zones(1);
    let err = remesh_split_merge(&mut model)
        .expect_err("nz < 2 must return explicit #169/#1416 error");
    assert!(err.to_string().contains("#1416"), "{err}");

    let err_prev = preview_split_merge_amr(&model)
        .expect_err("preview nz < 2 must return explicit #169/#1416 error");
    assert!(err_prev.to_string().contains("#1416"), "{err_prev}");

    model.resize_zones(2);
    let err_split = do_split(&mut model, 1, 1.0, &mut vec![false; 2])
        .expect_err("do_split nz < 3 must return explicit #169/#1416 error");
    assert!(err_split.to_string().contains("#1416"), "{err_split}");

    let mut rsp_m =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load ZAMS");
    rsp_m.controls.rsp2_flag = true;
    rsp_m.controls.u_flag = false;
    rsp_m.controls.v_flag = false;
    rsp_m.cgrav[0] = 0.0;
    rsp_m.dm[0] = 2.0e28;
    rsp_m.energy[0] = 1.0e14;
    let w0 = 1.2345e5_f64;
    rsp_m.aux.rsp.et_rsp[0] = spyres_math::pow2(w0);
    let (_, _, _, _, etrb) =
        get_cell_energies(&rsp_m, 0).expect("rsp2 get_cell_energies");
    let expected_etrb = spyres_math::pow2(w0) * rsp_m.dm[0];
    assert_eq!(etrb.to_bits(), expected_etrb.to_bits());
}
