// SPDX-License-Identifier: GPL-3.0-or-later
//! Start-state `mesa_faces` seeding before step-1 remesh when `min_dq_for_xa`
//! differentiates convective (`gradr > grada`) and radiative cells.

use std::sync::{Arc, Mutex};

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{Declaration, FinishView, StarHooks, StepEdit};
use spyres_next_star::remesh::MesaFaces;
use spyres_next_star::run::{evolve, evolve_hooked};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

#[test]
fn evolve_continued_convective_core_seeds_mesa_faces_before_step_one_remesh() {
    let toy = ToyConfig::baseline(5.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("5 Msun ZAMS").state;
    start.dt = 5.0e5 * YEAR;

    let mf = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.5;
    cfg.mesh_smooth_planner = true;
    cfg.first_model_of_run = false;
    cfg.mesh_min_dq_for_xa = 1e-6;
    cfg.mesh_mesa_min_dq_for_xa = 1e-4;
    cfg.mesh_mesa_min_dq_for_xa_active = true;
    cfg.mesa_faces = Some(MesaFaces(Arc::clone(&mf)));

    let out =
        evolve::<Exact>(&cfg, start, 0.0, 1, |_, _, _| {}).expect("step 1");
    assert_eq!(out.steps.len(), 1, "stopped early: {}", out.stop);
    assert!(
        out.steps[0].remap.is_some(),
        "expected step 1 to remesh when first_model_of_run is false"
    );
    assert_eq!(
        out.plans_without_face_maps, 0,
        "seeded start mesa_faces must eliminate plans_without_face_maps on step 1"
    );
    let faces = mf.lock().expect("mesa_faces").clone();
    assert_eq!(faces.len(), out.final_state.n_zones());
    assert!(
        faces.iter().skip(1).any(|f| f[0] && f[1]),
        "expected convective core faces in mesa_faces"
    );
    assert!(
        faces.iter().skip(1).any(|f| !f[1]),
        "expected radiative envelope faces in mesa_faces"
    );
}

static COMP_EDIT_DECL: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

struct OneShotCompEditHook {
    edited: bool,
}

impl StarHooks for OneShotCompEditHook {
    fn declaration(&self) -> &Declaration {
        &COMP_EDIT_DECL
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        if self.edited {
            return Ok(StepEdit::default());
        }
        self.edited = true;
        let mut s = view.state.clone();
        let x0 = s.x.get(0, 0);
        let x1 = s.x.get(1, 0);
        let d = 1e-6_f64.min(x0);
        s.x.set(0, 0, x0 - d);
        s.x.set(1, 0, x1 + d);
        Ok(StepEdit {
            state: Some(s),
            ..StepEdit::default()
        })
    }
}

#[test]
fn structure_edit_reseeds_mesa_faces_for_next_step_with_min_dq_for_xa() {
    let toy = ToyConfig::baseline(5.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("5 Msun ZAMS").state;
    start.dt = 5.0e5 * YEAR;

    let mf = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.5;
    cfg.mesh_smooth_planner = true;
    cfg.first_model_of_run = false;
    cfg.mesh_min_dq_for_xa = 1e-6;
    cfg.mesh_mesa_min_dq_for_xa = 1e-4;
    cfg.mesh_mesa_min_dq_for_xa_active = true;
    cfg.mesa_faces = Some(MesaFaces(Arc::clone(&mf)));

    let mut hook = OneShotCompEditHook { edited: false };
    let out = evolve_hooked::<Exact>(
        &cfg,
        start,
        0.0,
        2,
        |_, _, _| {},
        Some(&mut hook),
    )
    .expect("two steps across structure edit");
    assert!(hook.edited);
    assert_eq!(out.steps.len(), 2, "stopped early: {}", out.stop);
    assert_eq!(
        out.plans_without_face_maps, 0,
        "re-seeded mesa_faces must stay populated across structure_edited restore"
    );
    assert_eq!(
        mf.lock().expect("mesa_faces").len(),
        out.final_state.n_zones()
    );
}
