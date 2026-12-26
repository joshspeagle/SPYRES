// SPDX-License-Identifier: GPL-3.0-or-later
//! The mixing table's `gradT` (`#2225`): MESA's `switch_to_radiative`
//! (`star/private/turb_info.f90:389-399`) sets a face's `gradT` to its
//! `gradr` when the glitch removal unmixes it, and the element diffusion
//! reads that value (`star/private/element_diffusion.f90:565`).
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;

/// Five faces, surface first: face 2 mixed between unmixed faces 1 and 3,
/// faces 0 and 4 unmixed; `gradT` 0.4 on every face, `gradr` 0.1 to 0.5.
fn table() -> MixTable {
    let nz = 5;
    let cdc = vec![0.0, 0.0, 2.0, 0.0, 0.0];
    MixTable {
        class: cdc
            .iter()
            .map(|c| {
                if *c > 0.0 {
                    MixClass::Convective
                } else {
                    MixClass::None
                }
            })
            .collect(),
        d: cdc.clone(),
        conv_vel: cdc.clone(),
        cdc,
        gradr: vec![0.1, 0.2, 0.3, 0.4, 0.5],
        grad_t: vec![0.4; nz],
        mixing_length: vec![1.0; nz],
        alpha_mlt: vec![2.0; nz],
        scale_height: vec![1.0; nz],
        r: vec![1.0; nz],
        rho: vec![1.0; nz],
        dq: vec![0.2; nz],
        ..MixTable::default()
    }
}

#[test]
fn a_removed_mixing_singleton_takes_gradr_as_its_gradt() {
    let mut t = table();
    t.remove_mixing_singletons(true);
    assert_eq!(t.cdc[2], 0.0, "face 2 is a singleton and is unmixed");
    assert_eq!(t.grad_t[2].to_bits(), t.gradr[2].to_bits());
    for k in [0, 1, 3, 4] {
        assert_eq!(t.grad_t[k].to_bits(), 0.4_f64.to_bits(), "face {k}");
    }
}

#[test]
fn a_kept_mixing_singleton_keeps_its_gradt() {
    let mut t = table();
    t.remove_mixing_singletons(false);
    assert_eq!(t.cdc[2], 2.0, "face 2 kept without the removal");
    assert_eq!(t.grad_t[2].to_bits(), 0.4_f64.to_bits());
}
