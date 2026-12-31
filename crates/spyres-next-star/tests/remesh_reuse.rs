// SPDX-License-Identifier: GPL-3.0-or-later
//! What a remesh reuses instead of evaluating (`#2222`, `#2225`).
//!
//! - The plan takes `ln P`, `e` and `eps_nuc` handed to it by the driver
//!   (the history row's microphysics) for every cell whose inputs match in
//!   every bit, and evaluates the others: with fresh values handed over,
//!   the mesh and the remapped state are its own evaluation's bit for bit.
//! - After the remap the engine moves the microphysics of the cells the
//!   remesh kept. Moving only cells evaluated at their state gives the
//!   full refresh's trajectory bit for bit; moving cache-kept cells too
//!   stays within the cache's own tolerance.

use std::sync::{Arc, Mutex};

use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
use spyres_next_engine::dial::Accuracy;
use spyres_next_engine::mesh::Mesh;
use spyres_next_engine::state::State;
use spyres_next_engine::RemeshRefresh;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{
    Declaration, FinishView, HydroModeEdit, StarHooks, StepEdit,
};
use spyres_next_star::remesh::{MixedFaces, PlanInputs, StarMesh};
use spyres_next_star::run::{evolve, evolve_hooked, Micro, RunOutput};
use spyres_next_star::wind_mesh::WindMesh;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 10;

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    zams_model::<Exact>(&toy).expect("toy model").state
}

/// The unknowns and composition of `s`, as bits.
fn fingerprint(s: &State) -> Vec<u64> {
    let mut v: Vec<u64> = [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum]
        .iter()
        .flat_map(|f| f.iter().map(|x| x.to_bits()))
        .collect();
    for i in 0..s.x.n_species() {
        v.extend(s.x.species(i).iter().map(|x| x.to_bits()));
    }
    v
}

/// `from` planned and remapped by `mesh` (a plan is expected).
fn remesh(mesh: &mut StarMesh, from: &State) -> State {
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    mesh.controls.delta_coeff = 0.5;
    let plan = <StarMesh as Mesh<Exact>>::plan(mesh, from, &budget)
        .expect("plan")
        .expect("the toy model remeshes");
    let mut to = from.clone();
    <StarMesh as Mesh<Exact>>::remap(
        mesh,
        &plan,
        from,
        &mut to,
        &mut CostCounters::default(),
    )
    .expect("remap");
    to
}

#[test]
fn a_plan_from_handed_inputs_gives_its_own_evaluations_mesh_and_remap() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let s = start();
    let mesh = || {
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    };
    let own = remesh(&mut mesh(), &s);

    let (d, net) = micro.evaluate(&s).expect("evaluate");
    let mut inputs = PlanInputs {
        ln_rho: s.ln_rho.clone(),
        ln_t: s.ln_t.clone(),
        x: s.x.clone(),
        ln_p: d.eos.ln_p.val.clone(),
        e: d.eos.e.val.clone(),
        eps_nuc: net.eps_nuc.val.clone(),
        eps_cats: net.eps_cats.clone(),
        kap: d.kap.kap.val.clone(),
        exact: vec![true; s.n_zones()],
    };
    // A cell whose inputs differ in one bit, or whose values are marked
    // as not exact (a shifted row value), is evaluated by the plan, so the
    // wrong values handed for it are never read.
    let k = s.n_zones() / 2;
    inputs.ln_t[k] = f64::from_bits(inputs.ln_t[k].to_bits() + 1);
    let j = k + 3;
    inputs.exact[j] = false;
    for c in [k, j] {
        inputs.ln_p[c] = f64::NAN;
        inputs.e[c] = f64::NAN;
        inputs.eps_nuc[c] = f64::NAN;
    }
    let mut handed = mesh();
    *handed.plan_inputs.lock().expect("slot") = Some(inputs);
    let reused = remesh(&mut handed, &s);
    assert_eq!(handed.plan_cells, (s.n_zones() as u64 - 2, 2));
    assert!(
        handed.plan_inputs.lock().expect("slot").is_none(),
        "not taken"
    );
    assert_eq!(fingerprint(&own), fingerprint(&reused));
}

fn run(refresh: RemeshRefresh) -> RunOutput {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.remesh_refresh = refresh;
    let mut s = start();
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

#[test]
fn moving_the_cells_evaluated_at_their_state_gives_the_full_refresh_bits() {
    let full = run(RemeshRefresh::Full);
    let exact = run(RemeshRefresh::Exact);
    assert_eq!(full.moved_cells, 0);
    assert!(exact.moved_cells > 0, "no cell moved: the check is empty");
    assert_eq!(
        fingerprint(&full.final_state),
        fingerprint(&exact.final_state)
    );
    for (a, b) in full.history.iter().zip(&exact.history) {
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
}

#[test]
fn moving_cache_kept_cells_too_stays_within_the_cache_tolerance() {
    let exact = run(RemeshRefresh::Exact);
    let held = run(RemeshRefresh::Held);
    assert!(
        held.moved_cells > exact.moved_cells,
        "held moved {} cells, exact {}",
        held.moved_cells,
        exact.moved_cells
    );
    // The cache keeps data within a relative bound of 1e-4 of the cache
    // share (`StarConfig::cache_target`); the trajectory moves far less.
    for (a, b) in exact.history.iter().zip(&held.history) {
        assert_eq!(a.num_zones, b.num_zones, "model {}", a.model_number);
        let d = (a.log_l - b.log_l).abs();
        assert!(d < 1e-6, "model {}: log L differs by {d:e}", a.model_number);
    }
}

static U_ONLY_DECLARATION: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

struct UOnlyHydroEditHook {
    edits: u64,
    faces: Arc<Mutex<Vec<bool>>>,
    baseline_refs: Option<usize>,
}

impl StarHooks for UOnlyHydroEditHook {
    fn declaration(&self) -> &Declaration {
        &U_ONLY_DECLARATION
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        let refs = Arc::strong_count(&self.faces);
        if let Some(base) = self.baseline_refs {
            assert_eq!(
                refs, base,
                "mixed_faces Arc refcount changed on step {}: engine rebuilt",
                view.state.model_number
            );
        } else {
            assert!(refs >= 2, "expected shared mixed_faces held by engine");
            self.baseline_refs = Some(refs);
        }
        self.edits += 1;
        let mut s = view.state.clone();
        let nz = s.n_zones();
        let u = s.u.get_or_insert_with(|| vec![0.0; nz]);
        let mid = u.len() / 2;
        u[mid] = self.edits as f64;
        Ok(StepEdit {
            hydro_mode: Some(HydroModeEdit::default()),
            state: Some(s),
            ..StepEdit::default()
        })
    }
}

#[test]
fn u_only_hydro_mode_edit_keeps_engine_and_runs_due_remeshes() {
    const HOOK_EDITS: u64 = 5;
    const HOOK_STEPS: u64 = HOOK_EDITS + 1;
    let faces = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.remesh_refresh = RemeshRefresh::Exact;
    cfg.first_model_of_run = true;
    cfg.mesa_limits = true;
    let mut s = start();
    s.dt = 10.0;
    s.u = Some(vec![0.0; s.n_zones()]);

    cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    cfg.start_energy = spyres_next_star::recipe::StartEnergy::Held;
    cfg.time_scheme = spyres_next_star::physics::TimeScheme::BackwardEuler;
    cfg.total_work = spyres_next_star::physics::TotalWork::EndPressure;
    cfg.u_flag = Some(true);
    cfg.momentum_outer_bc = false;
    cfg.riemann = spyres_next_star::physics::Riemann {
        compression_bc: true,
        dprad_form: true,
        ..spyres_next_star::physics::Riemann::MESA_DEFAULTS
    };
    cfg.amr.use_split_merge_amr = true;
    cfg.amr.split_merge_amr_okay_to_split_1 = false;
    cfg.amr.split_merge_amr_nz_baseline = s.n_zones() as i64;
    cfg.amr.split_merge_amr_mesh_delta_coeff = 1.0;
    cfg.amr.split_merge_amr_max_long = 1.5;
    cfg.amr.split_merge_amr_max_short = 1.5;
    cfg.mixed_faces = Some(MixedFaces(Arc::clone(&faces)));

    let plain_cfg = cfg.clone();
    let mut hook = UOnlyHydroEditHook {
        edits: 0,
        faces: Arc::clone(&faces),
        baseline_refs: None,
    };
    let out_hooked = evolve_hooked::<Exact>(
        &cfg,
        s.clone(),
        0.0,
        HOOK_STEPS,
        |_, _, _| {},
        Some(&mut hook),
    )
    .expect("hooked run");
    let out_plain =
        evolve::<Exact>(&plain_cfg, s, 0.0, HOOK_STEPS, |_, _, _| {})
            .expect("plain run");

    assert_eq!(
        out_hooked.steps.len() as u64,
        HOOK_STEPS,
        "hooked stopped early: {}",
        out_hooked.stop
    );
    assert_eq!(hook.edits, HOOK_EDITS);
    assert!(hook.baseline_refs.is_some());
    let hooked_remeshes: Vec<bool> = out_hooked
        .steps
        .iter()
        .map(|st| st.remap.is_some())
        .collect();
    let plain_remeshes: Vec<bool> = out_plain
        .steps
        .iter()
        .map(|st| st.remap.is_some())
        .collect();
    assert!(
        !hooked_remeshes[0],
        "expected first_model_of_run to skip remesh on step 1"
    );
    assert!(
        hooked_remeshes[1..].iter().any(|&r| r),
        "expected a due remesh after u-only edits, got {hooked_remeshes:?}"
    );
    assert_eq!(hooked_remeshes, plain_remeshes);
}

#[derive(Clone, Copy)]
enum PlainEditMode {
    DtOnly,
    CompSameNz,
    DmSameNz,
}

struct PlainStateEditHook {
    mode: PlainEditMode,
    edited: bool,
    saw_before: Option<bool>,
    mixed_faces: Arc<Mutex<Vec<bool>>>,
    mesa_faces: Arc<Mutex<Vec<[bool; 2]>>>,
}

impl StarHooks for PlainStateEditHook {
    fn declaration(&self) -> &Declaration {
        &U_ONLY_DECLARATION
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        if self.edited {
            return Ok(StepEdit::default());
        }
        self.edited = true;
        let mx_len = self.mixed_faces.lock().expect("mixed").len();
        let mf_len = self.mesa_faces.lock().expect("mesa").len();
        assert!(mx_len > 0, "expected populated mixed_faces before edit");
        assert!(mf_len > 0, "expected populated mesa_faces before edit");
        self.saw_before = Some(true);
        let mut s = view.state.clone();
        match self.mode {
            PlainEditMode::DtOnly => {
                s.dt *= 0.99;
            }
            PlainEditMode::CompSameNz => {
                let x0 = s.x.get(0, 0);
                let x1 = s.x.get(1, 0);
                let d = 1e-6_f64.min(x0);
                s.x.set(0, 0, x0 - d);
                s.x.set(1, 0, x1 + d);
            }
            PlainEditMode::DmSameNz => {
                let d = 1e-6 * s.dm[0].min(s.dm[1]);
                s.dm[0] += d;
                s.dm[1] -= d;
            }
        }
        Ok(StepEdit {
            state: Some(s),
            ..StepEdit::default()
        })
    }
}

#[test]
fn edit_state_value_only_preserves_face_caches() {
    let mx = Arc::new(Mutex::new(Vec::new()));
    let mf = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.remesh_refresh = RemeshRefresh::Exact;
    cfg.first_model_of_run = true;
    cfg.mesa_limits = true;
    cfg.mesh_mesa_merge = true;
    cfg.mesh_smooth_planner = true;
    cfg.mesh_smooth_delta_scale = 0.72;
    cfg.mesh_smooth_target_ratio_cap = Some(1.25);
    cfg.mixed_faces = Some(MixedFaces(Arc::clone(&mx)));
    cfg.mesa_faces = Some(spyres_next_star::remesh::MesaFaces(Arc::clone(&mf)));
    let s = start();
    let mut hook = PlainStateEditHook {
        mode: PlainEditMode::DtOnly,
        edited: false,
        saw_before: None,
        mixed_faces: Arc::clone(&mx),
        mesa_faces: Arc::clone(&mf),
    };
    let out =
        evolve_hooked::<Exact>(&cfg, s, 0.0, 2, |_, _, _| {}, Some(&mut hook))
            .expect("value-only edit run");
    assert_eq!(out.steps.len(), 2);
    assert_eq!(hook.saw_before, Some(true));
    assert_eq!(
        out.plans_without_face_maps, 0,
        "value-only edit must preserve face maps for the next plan"
    );
    let nz_end = out.final_state.n_zones();
    assert_eq!(mx.lock().expect("mx").len(), nz_end + 1);
    assert_eq!(mf.lock().expect("mf").len(), nz_end);
}

#[test]
fn edit_state_structure_change_clears_face_caches_across_restore() {
    for mode in [PlainEditMode::CompSameNz, PlainEditMode::DmSameNz] {
        let mx = Arc::new(Mutex::new(Vec::new()));
        let mf = Arc::new(Mutex::new(Vec::new()));
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.remesh = true;
        cfg.remesh_refresh = RemeshRefresh::Exact;
        cfg.first_model_of_run = true;
        cfg.mesa_limits = true;
        cfg.mesh_mesa_merge = true;
        cfg.mesh_smooth_planner = true;
        cfg.mesh_smooth_delta_scale = 0.72;
        cfg.mesh_smooth_target_ratio_cap = Some(1.25);
        cfg.mixed_faces = Some(MixedFaces(Arc::clone(&mx)));
        cfg.mesa_faces =
            Some(spyres_next_star::remesh::MesaFaces(Arc::clone(&mf)));
        let s = start();
        let mut hook = PlainStateEditHook {
            mode,
            edited: false,
            saw_before: None,
            mixed_faces: Arc::clone(&mx),
            mesa_faces: Arc::clone(&mf),
        };
        let out = evolve_hooked::<Exact>(
            &cfg,
            s,
            0.0,
            2,
            |_, _, _| {},
            Some(&mut hook),
        )
        .expect("structure edit run");
        assert_eq!(out.steps.len(), 2);
        assert_eq!(hook.saw_before, Some(true));
        // Step 1's `edit_step` cleared face caches inside the snapshot before
        // `Engine::restore`, so step 2's plan ran with empty maps (counted!)
        // and step 2's solve then repopulated both mutexes.
        assert_eq!(
            out.plans_without_face_maps, 1,
            "structure edit must clear face caches across StarMesh::restore"
        );
        let nz_end = out.final_state.n_zones();
        assert_eq!(mx.lock().expect("mx").len(), nz_end + 1);
        assert_eq!(mf.lock().expect("mf").len(), nz_end);
    }
}
