// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `mesh/remove_surface_cut.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};
use crate::inlist::runner::DefaultStarExtras;

/// A 1 Msun ZAMS model whose composition varies smoothly with `q`
/// (`X_{h1}` raised by `0.1 (1 - q)`, `X_{he4}` lowered to match), set up
/// as `prepare_new_model_for_relax` leaves a model for a relax.
fn graded_zams_model() -> StarModel {
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS should load");
    let sp = model.species;
    let h1 = model.iso_names.iter().position(|n| n == "h1").unwrap();
    let he4 = model.iso_names.iter().position(|n| n == "he4").unwrap();
    for k in 0..model.nz {
        let d = 0.1 * (1.0 - model.q[k]);
        model.xa[k * sp + h1] += d;
        model.xa[k * sp + he4] -= d;
    }
    model.job.num_steps_to_relax_composition = 2;
    model.job.max_steps_to_relax_entropy = 3;
    model
}

fn h1_index(model: &StarModel) -> usize {
    model.iso_names.iter().position(|n| n == "h1").unwrap()
}

#[test]
fn cut_keeps_mass_composition_and_restores_run_state() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    model.job.remove_surface_by_relax_to_star_cut = true;
    let kr = 300;
    let m_cut = model.m[kr - 1];
    let q_cut = model.q[kr - 1];
    let h1 = h1_index(&model);
    let sp = model.species;
    let x_h1_cut = model.xa[(kr - 1) * sp + h1];
    let x_h1_center = model.xa[(model.nz - 1) * sp + h1];
    let nz_old = model.nz;
    model.model_number = 7;
    model.star_age = 3.5e6;
    model.time_sec = 11.0;
    model.dt_next = 1.0e3;
    model.num_retries = 9;
    model.aux.step_hist.have_initial_energy_integrals = true;
    model.aux.step_hist.total_energy_initial = -3.620_760_429_654_997e49;
    model.tau_base = 0.55;
    model.init_model_number = 828;
    model.aux.num_solver_setvars = 5;
    model.solver_call_number = 1;
    model.aux.diffusion_call_number = 19;
    model.aux.mesh_call_number = 12;
    model.aux.step_hist.timestep_hold = 42;
    model.aux.step_hist.model_number_for_last_retry = 5;
    model.aux.step_hist.dt_why_count[1] = 1;
    model.aux.step_hist.dt_why_count[20] = 7;
    model.aux.step_hist.dt_why_retry_count[3] = 2;
    model.aux.num_hydro_merges = 3;
    model.aux.num_hydro_splits = 4;
    let sh = &mut model.aux.step_hist;
    sh.total_step_attempts = 101;
    sh.total_step_retries = 11;
    sh.total_step_redos = 2;
    sh.total_steps_finished = 90;
    sh.total_relax_step_attempts = 202;
    sh.total_relax_step_retries = 22;
    sh.total_relax_step_redos = 3;
    sh.total_relax_steps_finished = 180;
    sh.ixtra[1] = 7;
    sh.ixtra_old[1] = 6;
    sh.xtra[2] = -3.25;
    sh.xtra_old[2] = -2.5;
    sh.lxtra[0] = true;
    sh.lxtra_old[0] = false;
    model.controls_namelist =
        Some(crate::controls::read_controls::ControlsNamelist {
            section: crate::inlist::parser::SectionControls::default(),
            allow_unsupported_controls: false,
        });
    let before = (
        model.model_number,
        model.time_sec,
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
        model.controls.eps_nuc_factor,
        model.controls.non_nuc_neu_factor,
        model.controls.output.photo_interval,
        model.job.net_name.clone(),
        model.dt_next,
    );

    remove_surface_at_cell_k(&mut model, kr, None, &mut DefaultStarExtras)
        .expect("relax to star cut");

    assert!(model.nz < nz_old);
    // The new model holds the mass interior to the cut.
    assert!((model.mstar - m_cut).abs() <= 1.0e-12 * m_cut);
    assert!(model.m_center == 0.0 && model.r_center == 0.0);
    // `do_relax_composition` sets the new cells to the saved profile.
    let sp_new = model.species;
    assert_eq!(sp_new, sp);
    let x_surf = model.xa[h1];
    let x_cent = model.xa[(model.nz - 1) * sp_new + h1];
    assert!((x_surf - x_h1_cut).abs() <= 2.0e-3, "{x_surf} {x_h1_cut}");
    assert!(
        (x_cent - x_h1_center).abs() <= 2.0e-3,
        "{x_cent} {x_h1_center}"
    );
    assert!(q_cut > 0.99, "the cut keeps nearly all the mass");
    // State restored by `remove_shells.f90:1384-1402` and carried over.
    let after = (
        model.model_number,
        model.time_sec,
        model.controls.initial_z,
        model.controls.initial_y,
        model.controls.initial_mass,
        model.controls.eps_nuc_factor,
        model.controls.non_nuc_neu_factor,
        model.controls.output.photo_interval,
        model.job.net_name.clone(),
        model.dt_next,
    );
    assert_eq!(before, after);
    // Only `time` is restored (`remove_shells.f90:1386`): `star_age` is
    // the `0` the load derived from `time = 0` and `model_number = 0`.
    assert_eq!(model.star_age.to_bits(), 0.0_f64.to_bits());
    assert!(!model.doing_first_model_of_run);
    assert_eq!(model.generations, 1);
    assert!(model.aux.need_to_setvars);
    assert!(model.aux.relax_entropy.is_none());
    // The `&controls` namelist state survives the load
    // (`star/private/ctrls_io.f90:600-711`), for a later
    // `star_read_controls`.
    assert!(model.controls_namelist.is_some());
    // `num_retries` keeps the run's count (`init.f90:500, 739`).
    assert_eq!(model.num_retries, 9);
    // Initial energy integrals (#867) and alloc/set_starting_star_data
    // counters (#856) survive `load_zams_model`.
    assert!(model.aux.step_hist.have_initial_energy_integrals);
    assert_eq!(
        model.aux.step_hist.total_energy_initial.to_bits(),
        (-3.620_760_429_654_997e49_f64).to_bits()
    );
    assert_eq!(model.tau_base.to_bits(), 0.55_f64.to_bits());
    assert_eq!(model.init_model_number, 828);
    assert_eq!(model.aux.diffusion_call_number, 19);
    assert!(model.aux.num_solver_setvars > 5);
    assert!(model.solver_call_number > 1);
    assert!(model.aux.step_hist.dt_why_count[1] >= 1);
    assert_eq!(model.aux.step_hist.dt_why_count[20], 7);
    assert_eq!(model.aux.step_hist.dt_why_retry_count[3], 2);
    // `12` carried across `load_zams_model`, then incremented across relax steps.
    assert!(
        model.aux.mesh_call_number > 12,
        "expected carried mesh_call_number (12) + relax increments, got {}",
        model.aux.mesh_call_number
    );
    // Cleared at relax exit (`star/private/relax.f90:4159-4160`) after entry.
    assert_eq!(model.aux.step_hist.timestep_hold, -100);
    assert_eq!(model.aux.step_hist.model_number_for_last_retry, -100);
    assert_eq!(model.aux.num_hydro_merges, 3);
    assert_eq!(model.aux.num_hydro_splits, 4);
    // Run-wide step counters survive `load_zams_model` (`remove_shells.f90:1306`);
    // every relax step inside `do_relax_to_star_cut` increments both the
    // overall counters and `total_relax_*` in lockstep (`evolve.f90:72-75`).
    let sh = &model.aux.step_hist;
    let relax_attempts = sh.total_relax_step_attempts - 202;
    let relax_retries = sh.total_relax_step_retries - 22;
    let relax_redos = sh.total_relax_step_redos - 3;
    let relax_finished = sh.total_relax_steps_finished - 180;
    assert!(relax_attempts > 0);
    assert!(relax_finished > 0);
    assert_eq!(sh.total_step_attempts, 101 + relax_attempts);
    assert_eq!(sh.total_step_retries, 11 + relax_retries);
    assert_eq!(sh.total_step_redos, 2 + relax_redos);
    assert_eq!(sh.total_steps_finished, 90 + relax_finished);
    assert_eq!(sh.ixtra[1], 7);
    // `do_relax_entropy` advances steps via `new_generation` (`evolve_support.f90:115-117`).
    assert_eq!(sh.ixtra_old[1], 7);
    assert_eq!(sh.xtra[2].to_bits(), (-3.25_f64).to_bits());
    assert_eq!(sh.xtra_old[2].to_bits(), (-3.25_f64).to_bits());
    assert!(sh.lxtra[0]);
    assert!(sh.lxtra_old[0]);
}

/// Records `(gradT_excess_alpha, gradT_excess_alpha_old)` at the first
/// `other_alpha_mlt` call, then stops the cut.
struct RecordGradtExcessAlpha(std::sync::Mutex<Option<(f64, f64)>>);

impl crate::state::aux_hooks::StarModelHook for RecordGradtExcessAlpha {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let mut seen = self.0.lock().expect("recorder lock");
        seen.get_or_insert((
            model.aux.mixing.gradt_excess_alpha,
            model.aux.mixing.gradt_excess_alpha_old,
        ));
        Err(StarError::InvalidInput(String::from("recorded")))
    }
}

struct AlphaRecorderExtras(crate::state::aux_hooks::StarModelHookHandle);

impl crate::inlist::runner::StarExtras for AlphaRecorderExtras {
    fn other_alpha_mlt_handle(
        &self,
    ) -> Option<crate::state::aux_hooks::StarModelHookHandle> {
        Some(self.0.clone())
    }
}

/// `gradT_excess_alpha` and `gradT_excess_alpha_old` are zeroed only
/// when the star is allocated (`star/private/init.f90:701-702`), so the
/// first `set_vars` on the model inside the cut sees the values from
/// before the cut.
#[test]
fn cut_carries_gradt_excess_alpha_into_the_first_set_vars_after_the_load() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    model.aux.mixing.gradt_excess_alpha = 0.375;
    model.aux.mixing.gradt_excess_alpha_old = 0.25;
    model.controls.use_other_alpha_mlt = true;
    let recorder = std::sync::Arc::new(RecordGradtExcessAlpha(
        std::sync::Mutex::new(None),
    ));
    let mut extras = AlphaRecorderExtras(
        crate::state::aux_hooks::StarModelHookHandle(recorder.clone()),
    );
    let err = do_relax_to_star_cut(
        &mut model,
        300,
        false,
        false,
        false,
        None,
        &mut extras,
    )
    .expect_err("the recorder stops the cut");
    assert!(err.to_string().contains("recorded"), "{err}");
    let seen = recorder.0.lock().expect("recorder lock").expect("called");
    assert_eq!(seen.0.to_bits(), 0.375_f64.to_bits());
    assert_eq!(seen.1.to_bits(), 0.25_f64.to_bits());
}

/// `entropy(:) = s% entropy(k_remove:nz)*avo*kerg` with `s% entropy =
/// exp(lnS)/(avo*kerg)` from `do_report` (`remove_shells.f90:1253-1255`,
/// `report.f90:278`): the saved target is the cgs entropy `exp(lnS)`
/// with upstream's two roundings, not `exp(lnS)*avo*kerg`.
#[test]
fn saved_entropy_is_report_entropy_times_avo_kerg_in_cgs() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    let kr = 299;
    let saved = saved_entropy_profile(&model, kr);
    assert_eq!(saved.len(), model.nz - kr);
    for (j, &s) in saved.iter().enumerate() {
        let ln_s = model.ln_s[kr + j];
        let report = spyres_math::exp(ln_s) / (AVO * KERG);
        assert_eq!(s.to_bits(), (report * AVO * KERG).to_bits(), "{j}");
        // `prepare_new_model_for_relax` ends in `do_report_entropy`, so
        // `model.entropy` holds `exp(lnS)/(AVO*KERG)` (`report.f90:278`).
        assert_eq!(report.to_bits(), model.entropy[kr + j].to_bits(), "{j}");
        // Within rounding of the cgs `exp(lnS)` that `set_vars` stores.
        let cgs = spyres_math::exp(ln_s);
        assert!((s - cgs).abs() <= 4.0 * f64::EPSILON * cgs, "{j}");
    }
}

#[test]
fn cut_without_entropy_relax_skips_the_entropy_hook() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    do_relax_to_star_cut(
        &mut model,
        300,
        false,
        false,
        false,
        None,
        &mut DefaultStarExtras,
    )
    .expect("composition-only cut");
    assert!(model.aux.relax_entropy.is_none());
    assert!(!model.controls.use_other_energy);
}

/// `load_zams_model` leaves `other_star_info` alone (it is nullified only
/// when the star is created, `star/private/init.f90:265`) and allocates
/// new, uninitialised arrays for the star (`alloc.f90:414-420`), so the
/// recycled storage comes through the cut unchanged and the star's own
/// storage is fresh (`#796`). Remeshing is off during the
/// relaxes, so nothing swaps them.
#[test]
fn cut_keeps_the_recycled_storage_and_marks_the_star_storage_fresh() {
    let mut model = graded_zams_model();
    model.controls.okay_to_remesh = false;
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    let held: Vec<f64> = (0..model.nz)
        .map(|k| 1.0e-6 * (1.0 + f64::from(u32::try_from(k).expect("k"))))
        .collect();
    let nz_before = model.nz;
    let spare =
        crate::rotation::recycled_omega::OmegaStorage::from_values(held);
    model
        .aux
        .remesh_omega_storage
        .set_spare(Some(spare.clone()));
    do_relax_to_star_cut(
        &mut model,
        300,
        false,
        false,
        false,
        None,
        &mut DefaultStarExtras,
    )
    .expect("composition-only cut");
    let st = &model.aux.remesh_omega_storage;
    assert_eq!(st.spare(), Some(&spare));
    let active = st.active().expect("fresh star storage");
    assert_eq!(active.written(), 0);
    // `s% prev_mesh_nz = 0` before the load (`remove_shells.f90:1301`).
    assert_eq!(
        active.capacity(),
        model.nz + crate::rotation::recycled_omega::NZ_ALLOC_EXTRA
    );
    // Here the ZAMS mesh is not smaller than the pre-cut one, so this
    // check does not tell `0` from the pre-cut `nz`; the unit test of
    // `mark_fresh_load` does (`recycled_omega::tests`).
    assert!(nz_before <= model.nz);
}

#[test]
fn cut_rejects_bad_requests_and_leaves_the_model_unchanged() {
    let mut model = graded_zams_model();
    let nz = model.nz;
    let run = |model: &mut StarModel, k, jrot| {
        do_relax_to_star_cut(
            model,
            k,
            jrot,
            true,
            true,
            None,
            &mut DefaultStarExtras,
        )
    };
    assert!(run(&mut model, 0, false).is_err());
    assert!(run(&mut model, nz + 1, false).is_err());
    // The innermost cell holds a mass below the ZAMS catalog.
    assert!(run(&mut model, nz, false).is_err());
    assert_eq!(model.nz, nz);
}

/// With `do_jrot` on a rotating star, rotation comes back on and
/// `do_relax_angular_momentum` relaxes `j_rot` toward the saved profile
/// (`remove_shells.f90:1327-1342`); without `do_jrot` the model stays
/// non-rotating (`:1277-1280`).
#[test]
fn cut_with_do_jrot_relaxes_angular_momentum_and_keeps_rotation() {
    let rotating = || {
        let mut model = graded_zams_model();
        prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
            .expect("prepare");
        crate::controls::job_rotation::set_flags_rotation_flag_on(&mut model);
        model.controls.rotation_flag = true;
        crate::init::relax::apply_uniform_rotation(&mut model, 1.0e-6);
        // Few steps of the angular-momentum relax keep the test short.
        model.job.max_steps_to_relax_angular_momentum = 3;
        model
    };
    let kr = 300;

    let mut model = rotating();
    let j_target = model.j_rot[kr - 1];
    // `set_rotation_flag(id, .false.)` turns `w_div_wc_flag` off for the
    // cut (`set_flags.f90:766-772`), and it stays off after it.
    model.controls.w_div_wc_flag = true;
    do_relax_to_star_cut(
        &mut model,
        kr,
        true,
        false,
        true,
        None,
        &mut DefaultStarExtras,
    )
    .expect("cut with do_jrot");
    assert!(model.controls.rotation_flag);
    assert!(!model.controls.w_div_wc_flag);
    assert_eq!(model.j_rot.len(), model.nz);
    assert!(model.j_rot.iter().all(|j| j.is_finite()));
    // The surface cell's `j_rot` has moved from the zero
    // `set_rotation_flag` leaves toward the saved value.
    assert!(model.j_rot[0] > 0.0 && model.j_rot[0] <= j_target);

    let mut model = rotating();
    do_relax_to_star_cut(
        &mut model,
        kr,
        false,
        false,
        true,
        None,
        &mut DefaultStarExtras,
    )
    .expect("cut without do_jrot");
    assert!(!model.controls.rotation_flag);
}

#[test]
fn remove_surface_dispatch_follows_upstream_guards() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    let nz = model.nz;
    let m_k5 = model.m[4];
    let mut ex = DefaultStarExtras;
    // `k <= 1` returns without a job control (`remove_shells.f90:738`).
    remove_surface_at_cell_k(&mut model, 1, None, &mut ex).unwrap();
    remove_surface_at_cell_k(&mut model, 0, None, &mut ex).unwrap();
    // `skip >= nz_old` is a no-op (`star/private/remove_shells.f90:1041`).
    remove_surface_at_cell_k(&mut model, nz + 1, None, &mut ex).unwrap();
    assert_eq!(model.nz, nz);
    // `k_remove == nz` indexes `L(nz + 1)` out of bounds upstream (#169, #1392).
    assert!(remove_surface_at_cell_k(&mut model, nz, None, &mut ex).is_err());

    // Mesh-pruning branch (`!remove_surface_by_relax_to_star_cut`):
    // trims outer 4 shells (`nz - 4`), sets `mstar = m(5)`, and updates
    // `tau_factor` from `tau_eff` when `use_momentum_outer_bc` is enabled.
    let mut pruned = model.clone();
    pruned.controls.use_momentum_outer_bc = true;
    let expected_tau_eff = eval_tau_eff(&pruned, 4);
    let expected_tau_factor =
        pruned.controls.tau_factor * expected_tau_eff / pruned.tau[0];
    remove_surface_at_cell_k(&mut pruned, 5, None, &mut ex).unwrap();
    assert_eq!(pruned.nz, nz - 4);
    assert_eq!(pruned.mstar.to_bits(), m_k5.to_bits());
    assert_eq!(
        pruned.controls.tau_factor.to_bits(),
        expected_tau_factor.to_bits()
    );
    assert!(pruned.aux.need_to_setvars);

    model.job.remove_surface_by_relax_to_star_cut = true;
    model.r_center = 1.0e8;
    let e = remove_surface_at_cell_k(&mut model, 5, None, &mut ex)
        .unwrap_err()
        .to_string();
    assert!(e.contains("true center"), "{e}");
    assert_eq!(model.nz, nz);
}
