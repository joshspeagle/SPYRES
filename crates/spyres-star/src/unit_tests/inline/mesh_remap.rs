// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `mesh/remap.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::mesh::adjust::{try_plan_standard_mesh, MeshFunctionConfig};
use crate::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_execute_adjust_mesh_for_step_interpolates_d_omega() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            okay_to_remesh: true,
            rotation_flag: true,
            d_omega_flag: true,
            mesh_delta_coeff: 0.5,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    let nz_old = model.nz;
    let d_omega_orig: Vec<f64> = (0..nz_old)
        .map(|k| 1.0e6 + 500.0 * f64::from(u32::try_from(k).expect("k")))
        .collect();
    model.aux.rotmix.d_omega = d_omega_orig.clone();
    let d_surf_bits = d_omega_orig[0].to_bits();
    let d_core_bits = d_omega_orig[nz_old - 1].to_bits();

    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let plan = try_plan_standard_mesh(&model, &cfg)
        .expect("try_plan_standard_mesh")
        .expect("some mesh plan");
    assert!(plan.num_splits + plan.num_merges > 0);

    let nz = plan.dq_new.len();
    let mut nzlo1 = 0_usize;
    for (k, &ct) in plan.cell_type.iter().enumerate() {
        if ct != CellType::Unchanged {
            nzlo1 = k + 1;
            break;
        }
    }
    if nzlo1 == 0 {
        nzlo1 = nz;
    }
    let mut nzhi1 = nzlo1;
    for k1 in (nzlo1..=nz).rev() {
        if plan.cell_type[k1 - 1] != CellType::Unchanged {
            nzhi1 = k1;
            break;
        }
    }
    if nzhi1 < nz {
        nzhi1 += 1;
    }
    if nzlo1 > 1 {
        nzlo1 -= 1;
    }
    let mut xq_old_plus1 = Vec::with_capacity(nz_old + 1);
    xq_old_plus1.extend_from_slice(&plan.xq_old);
    xq_old_plus1.push(1.0);

    execute_adjust_mesh_from_plan_with(&mut model, plan, false)
        .expect("execute_adjust_mesh_from_plan_with step");
    assert_eq!(model.aux.rotmix.d_omega.len(), model.nz);
    assert!(model
        .aux
        .rotmix
        .d_omega
        .iter()
        .all(|&v| v.is_finite() && v >= 0.0));
    assert_eq!(model.aux.rotmix.d_omega[0].to_bits(), d_surf_bits);
    assert_eq!(
        model.aux.rotmix.d_omega[model.nz - 1].to_bits(),
        d_core_bits
    );

    let xq_new_slice = model.xq[(nzlo1 - 1)..nzhi1].to_vec();
    let mut expected = vec![0.0_f64; model.nz];
    do_interp_pt_val(
        model.nz,
        nz_old,
        nzlo1,
        nzhi1,
        &mut expected,
        &d_omega_orig,
        0.0,
        &xq_old_plus1,
        &xq_new_slice,
        true,
    )
    .expect("reference do_interp_pt_val");
    for (k, (&got, &want)) in
        model.aux.rotmix.d_omega.iter().zip(&expected).enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "d_omega[{k}] mismatch");
    }
}

// Tests of the recycled-`omega` emulation (`#796`).

/// A tidal hook whose blend weight depends on `omega`, as upstream's
/// `synchronicity` does (`binary/private/binary_roche_deformation.f90:367-411`),
/// recording every `(k, omega)` it is called with.
struct RecordingTidalHook {
    seen: std::sync::Mutex<Vec<(usize, f64)>>,
}

impl crate::state::aux_hooks::TidalDeformationHook for RecordingTidalHook {
    fn eval_shell(
        &self,
        k: usize,
        r_cm: f64,
        omega: f64,
    ) -> crate::state::aux_hooks::TidalShellDeformation {
        self.seen.lock().expect("lock").push((k, omega));
        let f_switch = if omega.is_nan() {
            0.0
        } else {
            (omega.abs() * 1.0e4).min(1.0)
        };
        crate::state::aux_hooks::TidalShellDeformation {
            fp: 0.9,
            d_fp_dlnr: 0.01,
            ft: 0.95,
            d_ft_dlnr: 0.02,
            i_rot: 0.1 * r_cm * r_cm,
            d_irot_dlnr: 0.2 * r_cm * r_cm,
            f_switch,
        }
    }
}

fn rotating_model_for_remesh() -> StarModel {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            okay_to_remesh: true,
            rotation_flag: true,
            mesh_delta_coeff: 0.5,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.omega.fill(2.0e-5);
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(&mut model);
    crate::hydro::rotation::set_rotation_info(&mut model, false);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

fn remesh_once(model: &mut StarModel) -> Result<(), StarError> {
    let cfg = MeshFunctionConfig::from_controls(&model.controls);
    let plan = try_plan_standard_mesh(model, &cfg)?.expect("some mesh plan");
    execute_adjust_mesh_from_plan_with(model, plan, false)
}

fn rotation_bits(model: &StarModel) -> Vec<[u64; 4]> {
    (0..model.nz)
        .map(|k| {
            [
                model.omega[k].to_bits(),
                model.j_rot[k].to_bits(),
                model.aux.i_rot[k].to_bits(),
                model.aux.w_div_wc[k].to_bits(),
            ]
        })
        .collect()
}

/// The first-remesh values of the stand-in demonstration: `0.0`, the
/// value read by MESA (`0x00007586524042F0`), the smallest and largest
/// denormals, `1e-300`, `1.0`, an `omega_sync` of `6.06e-5`, `-1.0` and NaN.
fn stand_in_sweep() -> [f64; 9] {
    [
        0.0,
        f64::from_bits(0x0000_7586_5240_42F0),
        f64::from_bits(0x1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::from_bits(0x01A5_6E1F_C2F8_F359),
        1.0,
        6.06e-5,
        -1.0,
        f64::NAN,
    ]
}

fn spare_prefix(model: &StarModel, n: usize) -> Vec<Option<f64>> {
    let spare = model.aux.remesh_omega_storage.spare().expect("spare");
    (0..n).map(|k| spare.get(k)).collect()
}

fn attach_recording_hook(
    model: &mut StarModel,
) -> std::sync::Arc<RecordingTidalHook> {
    let hook = std::sync::Arc::new(RecordingTidalHook {
        seen: std::sync::Mutex::new(Vec::new()),
    });
    model.aux.tidal_deformation = Some(
        crate::state::aux_hooks::TidalDeformationHandle(hook.clone()),
    );
    hook
}

#[test]
fn test_first_remesh_without_tidal_hook_gives_identical_rotation_for_any_held_omega(
) {
    let base = rotating_model_for_remesh();
    assert!(base.aux.tidal_deformation.is_none());
    assert!(base.aux.remesh_omega_storage.spare().is_none());
    let mut reference = base.clone();
    remesh_once(&mut reference).expect("first remesh, stand-in");
    let want = rotation_bits(&reference);
    for held in stand_in_sweep() {
        let mut m = base.clone();
        m.aux.remesh_omega_storage.set_spare(Some(
            crate::rotation::recycled_omega::OmegaStorage::from_values(vec![
                held;
                base.nz + 300
            ]),
        ));
        remesh_once(&mut m).expect("remesh with held omega");
        assert_eq!(rotation_bits(&m), want, "held omega {held:e}");
    }
    // `omega_read_by_i_rot_blend` itself: without a hook an unwritten
    // face reads the stand-in, and a written one reads its value.
    let site = OmegaReadSite::Remesh(
        crate::rotation::recycled_omega::IncomingOmegaStorage::FirstAllocation,
    );
    assert_eq!(
        omega_read_by_i_rot_blend(&base, None, site, 3)
            .expect("no hook")
            .to_bits(),
        UNRECORDED_OMEGA_STAND_IN.to_bits()
    );
    assert_eq!(
        omega_read_by_i_rot_blend(&base, Some(2.5), site, 1).expect("held"),
        2.5
    );
}

#[test]
fn test_held_omega_reaches_i_rot_only_through_tidal_hook_and_first_remesh_with_hook_errors(
) {
    // Control: with a hook attached the held value does change `i_rot`,
    // so the sweep above is sensitive to it only through the blend.
    let mut base = rotating_model_for_remesh();
    attach_recording_hook(&mut base);
    let filled = |v: f64| {
        Some(crate::rotation::recycled_omega::OmegaStorage::from_values(
            vec![v; base.nz + 300],
        ))
    };
    let mut a = base.clone();
    a.aux.remesh_omega_storage.set_spare(filled(0.0));
    remesh_once(&mut a).expect("held 0");
    let mut b = base.clone();
    b.aux.remesh_omega_storage.set_spare(filled(6.06e-5));
    remesh_once(&mut b).expect("held 6.06e-5");
    assert_ne!(rotation_bits(&a), rotation_bits(&b));
    // The first remesh with a hook reads freshly allocated memory
    // upstream: an explicit error (`#169`, `#796`).
    let mut c = base.clone();
    let err = remesh_once(&mut c).expect_err("first remesh with hook");
    assert!(err.to_string().contains("freshly allocated"), "{err}");
    assert!(err.to_string().contains("#169, #796"), "{err}");
}

/// The other two undefined reads with a hook attached are explicit
/// errors as well (`#169`, `#796`): a recycled storage too small
/// for the new mesh is reallocated (`star/private/alloc.f90:1457-1460`),
/// a face the recycled storage never held is uninitialised, and so is a
/// split/merge face past the starting mesh.
#[test]
fn test_reallocation_unwritten_tail_and_split_merge_tail_with_hook_error() {
    let mut base = rotating_model_for_remesh();
    attach_recording_hook(&mut base);

    let mut small = base.clone();
    small.aux.remesh_omega_storage.set_spare(Some(
        crate::rotation::recycled_omega::OmegaStorage::from_values(vec![
            1.0e-5;
            4
        ]),
    ));
    let err = remesh_once(&mut small).expect_err("reallocation");
    assert!(err.to_string().contains("reallocated"), "{err}");
    assert!(err.to_string().contains("#169, #796"), "{err}");

    let mut tail = base.clone();
    tail.aux.remesh_omega_storage.set_spare(Some(
        crate::rotation::recycled_omega::OmegaStorage::with_prefix(
            base.nz + 300,
            &[1.0e-5; 3],
        ),
    ));
    let err = remesh_once(&mut tail).expect_err("unwritten tail");
    assert!(err.to_string().contains("never held"), "{err}");
    assert!(err.to_string().contains("s% omega(4)"), "{err}");

    let err = omega_read_by_i_rot_blend(
        &base,
        None,
        OmegaReadSite::SplitMergeTail,
        base.nz,
    )
    .expect_err("split/merge tail");
    assert!(err.to_string().contains("split/merge"), "{err}");
    assert!(err.to_string().contains("#169, #796"), "{err}");
}

#[test]
fn test_retry_restores_leave_recycled_storage_and_next_remesh_reads_it() {
    let mut model = rotating_model_for_remesh();
    let omega_at_first_remesh = model.omega[..model.nz].to_vec();
    let n1 = omega_at_first_remesh.len();
    remesh_once(&mut model).expect("first remesh");
    let want: Vec<Option<f64>> =
        omega_at_first_remesh.iter().copied().map(Some).collect();
    assert_eq!(spare_prefix(&model, n1), want);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.save_old_values();
    let snap = crate::PrimaryStateBuffer::from_model(&model);

    // A failed try changes `omega`; the retry restores the model the way
    // both step drivers do (`restore_from_old`, and the snapshot restore
    // of the binary loop). Upstream's retry does not remesh or swap the
    // recycled arrays (`star/private/evolve.f90:2176-2277`).
    model.omega.iter_mut().for_each(|w| *w *= 3.0);
    crate::evolve::evolve::restore_from_old(&mut model)
        .expect("restore_from_old");
    snap.restore_into(&mut model).expect("restore snapshot");
    assert_eq!(spare_prefix(&model, n1), want);

    // The next remesh blends with that storage: the hook sees, at every
    // face the load storage held, the omega the first remesh left there.
    let omega_at_second_remesh = model.omega[..model.nz].to_vec();
    let hook = attach_recording_hook(&mut model);
    let n_new = {
        let cfg = MeshFunctionConfig::from_controls(&model.controls);
        try_plan_standard_mesh(&model, &cfg)
            .expect("plan")
            .expect("some plan")
            .dq_new
            .len()
    };
    let res = remesh_once(&mut model);
    if n_new > n1 {
        // Faces past the load mesh were never written: uninitialised.
        let err = res.expect_err("tail past the load mesh");
        assert!(err.to_string().contains("never held"), "{err}");
        return;
    }
    res.expect("second remesh");
    let seen = hook.seen.lock().expect("lock").clone();
    assert!(seen.len() >= n_new);
    for (k, &(k_seen, omega)) in seen.iter().take(n_new).enumerate() {
        assert_eq!(k_seen, k);
        assert_eq!(
            omega.to_bits(),
            omega_at_first_remesh[k].to_bits(),
            "face {k}"
        );
    }
    let want2: Vec<Option<f64>> =
        omega_at_second_remesh.iter().copied().map(Some).collect();
    assert_eq!(spare_prefix(&model, omega_at_second_remesh.len()), want2);
}
