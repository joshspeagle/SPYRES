// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `rsp/driver.rs` (`#[cfg(test)] #[path]`).

use super::set_rsp_xyz_from_surface;
use crate::controls::{StarControls, StarJobControls};
use crate::micro::micro::get_or_load_net;
use crate::rsp::eos_kap::compute_standard_metals_xa;
use crate::state::model::StarModel;

#[test]
fn test_set_rsp_xyz_from_surface_matches_upstream_get_xyz() {
    use spyres_chem::NuclideCatalog;

    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        1,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl.clone(),
    );
    let xa =
        compute_standard_metals_xa(&net.chem_id, 0.73, 0.007, -1.0, 6, true)
            .expect("xa");
    model.xa.copy_from_slice(&xa);

    // Transcription check of `rsp.f90:259` calling `get_XYZ`
    // (`star/private/star_utils.f90:2029-2043`), summing H and He isotopes
    // and computing `Z = clamp(1 - (X + Y), 0, 1)`.
    let catalog = NuclideCatalog::builtin_ref();
    let idx = |name: &str| {
        net.chem_id
            .iter()
            .position(|&cid| {
                catalog.get_by_id(cid).is_some_and(|i| i.name == name)
            })
            .expect(name)
    };
    let expected_x = xa[idx("h1")].clamp(0.0, 1.0);
    let expected_y = (xa[idx("he3")] + xa[idx("he4")]).clamp(0.0, 1.0);
    let expected_z = (1.0 - (expected_x + expected_y)).clamp(0.0, 1.0);
    set_rsp_xyz_from_surface(&mut model).expect("set_rsp_xyz");
    assert_eq!(model.controls.rsp_x.to_bits(), expected_x.to_bits());
    assert_eq!(model.controls.rsp_z.to_bits(), expected_z.to_bits());
    assert_ne!(model.controls.rsp_z.to_bits(), 0.007_f64.to_bits());

    let mut empty = StarModel::new(
        0,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl,
    );
    assert!(matches!(
        set_rsp_xyz_from_surface(&mut empty),
        Err(crate::StarError::InvalidInput(_))
    ));
}

#[test]
fn test_set_rsp_xyz_from_surface_nan_uses_mesa_max_min_operand_order() {
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp_x: 0.73,
        rsp_z: 0.007,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        1,
        net.chem_id.clone(),
        StarJobControls::default(),
        ctrl,
    );
    let mut xa =
        compute_standard_metals_xa(&net.chem_id, 0.73, 0.007, -1.0, 6, true)
            .expect("xa");
    // `star_utils.f90:2037-2042`: `max(0d0, X)` then `min(1d0, ...)` turns NaN to 0.0.
    xa.fill(f64::NAN);
    model.xa.copy_from_slice(&xa);
    set_rsp_xyz_from_surface(&mut model).expect("set_rsp_xyz NaN");
    assert_eq!(model.controls.rsp_x.to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.controls.rsp_z.to_bits(), 1.0_f64.to_bits());
}
