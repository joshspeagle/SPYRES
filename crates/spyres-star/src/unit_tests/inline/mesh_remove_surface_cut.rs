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
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.num_steps_to_relax_composition = 2;
        ctl_mut.max_steps_to_relax_entropy = 3;
    }).unwrap();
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
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.remove_surface_by_relax_to_star_cut = true;
    }).unwrap();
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
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_alpha_mlt = true;
    }).unwrap();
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
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = false;
    }).unwrap();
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
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rotation_flag = true;
        }).unwrap();
        crate::init::relax::apply_uniform_rotation(&mut model, 1.0e-6);
        // Few steps of the angular-momentum relax keep the test short.
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.max_steps_to_relax_angular_momentum = 3;
        }).unwrap();
        model
    };
    let kr = 300;

    let mut model = rotating();
    let j_target = model.j_rot[kr - 1];
    // `set_rotation_flag(id, .false.)` turns `w_div_wc_flag` off for the
    // cut (`set_flags.f90:766-772`), and it stays off after it.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.w_div_wc_flag = true;
    }).unwrap();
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
    pruned.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_momentum_outer_bc = true;
    }).unwrap();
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

    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.remove_surface_by_relax_to_star_cut = true;
    }).unwrap();
    model.r_center = 1.0e8;
    let e = remove_surface_at_cell_k(&mut model, 5, None, &mut ex)
        .unwrap_err()
        .to_string();
    assert!(e.contains("true center"), "{e}");
    assert_eq!(model.nz, nz);
}

fn non_default_surf_pt() -> SurfPt {
    SurfPt {
        ln_t: 8.75,
        dlnt_dl: 0.11,
        dlnt_dlnr: -0.22,
        dlnt_dlnm: 0.33,
        dlnt_dlnkap: -0.44,
        ln_p: 11.25,
        dlnp_dl: 0.55,
        dlnp_dlnr: -0.66,
        dlnp_dlnm: 0.77,
        dlnp_dlnkap: -0.88,
    }
}

struct RecordPrePhotTeff(std::sync::Mutex<Option<f64>>);

impl crate::state::aux_hooks::StarModelHook for RecordPrePhotTeff {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let mut seen = self.0.lock().expect("teff lock");
        seen.get_or_insert(model.teff);
        Err(StarError::InvalidInput(String::from("recorded teff")))
    }
}

/// `#856` & `#867`: `PreCutCarriedState` preserves counters, `tau_base`,
/// `teff`, surface BC state, `force_*_factor`, `timestep_hold`,
/// `model_number_for_last_retry`, `dt_why_count`, `xtra`, `terminal_output`,
/// `timing`, `have_initial_energy_integrals`, and all 6 `total_*_initial`
/// integrals across a ZAMS reload, and `do_relax_to_star_cut` keeps them
/// (with `timestep_hold` / `model_number_for_last_retry` reset to `-100` only
/// on `do_relax_composition` exit, `star/private/relax.f90:4159-4160`).
#[test]
fn pre_cut_carried_state_and_cut_preserve_run_surface_energy_and_hook_state() {
    let mut model = graded_zams_model();
    prepare_new_model_for_relax(&mut model, &mut DefaultStarExtras)
        .expect("prepare");
    let surf_pt = non_default_surf_pt();
    let mut ln_t_ad = StarAdOrder1::constant(surf_pt.ln_t);
    ln_t_ad.d1[crate::state::star_ad::I_LND_00] = 0.125;
    let mut ln_p_ad = StarAdOrder1::constant(surf_pt.ln_p);
    ln_p_ad.d1[crate::state::star_ad::I_LND_00] = -0.25;

    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.remove_surface_by_relax_to_star_cut = true;
    }).unwrap();
    model.teff = 6123.5;
    model.surf_pt = surf_pt;
    model.ln_t_surf_ad = ln_t_ad;
    model.ln_peos_surf_ad = ln_p_ad;
    model.t_surf = spyres_math::exp(9.5);
    model.p_surf = spyres_math::exp(35.0);
    model.tau_base = 0.625;
    model.num_retries = 7;
    model.num_redos = 4;
    model.solver_call_number = 13;
    model.total_num_solver_iterations = 88;
    model.total_num_solver_calls = 29;
    model.run_counters.num_setvars = 55;
    model.run_counters.num_skipped_setvars = 6;
    model.aux.num_solver_setvars = 17;
    model.aux.diffusion_call_number = 21;
    model.aux.mesh_call_number = 15;
    model.aux.num_hydro_merges = 5;
    model.aux.num_hydro_splits = 6;
    model.aux.timing.doing_timing = true;
    model.aux.timing.time_eos = 1.25;
    model.aux.timing.timing_num_get_eos_calls = 41;
    model.aux.net_search_dir = Some(std::path::PathBuf::from("custom_nets"));
    model.aux.mesh_adjust_ie_conservation = 1.0e-11;
    let sh = &mut model.aux.step_hist;
    sh.force_tau_factor = 1.125;
    sh.force_tsurf_factor = 0.875;
    sh.force_opacity_factor = 1.375;
    sh.timestep_hold = 42;
    sh.model_number_for_last_retry = 19;
    sh.dt_why_count[12] = 9;
    sh.dt_why_retry_count[4] = 3;
    sh.xtra[5] = -7.25;
    sh.xtra_old[5] = -6.5;
    sh.last_solver_iterations = 14;
    sh.burn_max_num_substeps = 8;
    sh.num_diffusion_solver_steps = 11;
    sh.num_diffusion_solver_iters = 27;
    sh.num_rotation_solver_steps = 3;
    sh.total_step_attempts = 110;
    sh.total_step_retries = 12;
    sh.total_step_redos = 4;
    sh.total_steps_finished = 94;
    sh.total_relax_step_attempts = 205;
    sh.total_relax_step_retries = 25;
    sh.total_relax_step_redos = 5;
    sh.total_relax_steps_finished = 180;
    sh.terminal_output = Some(TerminalOutputTarget {
        root: std::path::PathBuf::from("test_terminal_root"),
        star_id: Some(2),
    });
    sh.dt_why_str_binary = Some(String::from("rlof"));
    sh.last_direct_saved_profile_number = Some(18);
    sh.have_initial_energy_integrals = true;
    sh.total_internal_energy_initial = 1.1e49;
    sh.total_gravitational_energy_initial = -4.2e49;
    sh.total_radial_kinetic_energy_initial = 2.3e42;
    sh.total_rotational_kinetic_energy_initial = 3.4e44;
    sh.total_turbulent_energy_initial = 4.5e43;
    sh.total_energy_initial = -3.099_999_64e49;

    // 1. Direct `PreCutCarriedState` roundtrip into a fresh catalog model.
    let carried = PreCutCarriedState::capture(&model);
    let mut old_tmp = model.clone();
    let mut fresh = crate::init::zams::load_zams_model(
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("fresh zams");
    carried.apply_before_tail(&mut old_tmp, &mut fresh);
    assert_eq!(fresh.teff.to_bits(), 6123.5_f64.to_bits());
    assert_eq!(fresh.surf_pt, surf_pt);
    assert_eq!(fresh.ln_t_surf_ad, ln_t_ad);
    assert_eq!(fresh.ln_peos_surf_ad, ln_p_ad);
    assert_eq!(fresh.t_surf.to_bits(), spyres_math::exp(9.5).to_bits());
    assert_eq!(fresh.p_surf.to_bits(), spyres_math::exp(35.0).to_bits());
    assert_eq!(fresh.tau_base.to_bits(), 0.625_f64.to_bits());
    assert_eq!(fresh.num_retries, 7);
    assert_eq!(fresh.num_redos, 4);
    assert_eq!(fresh.solver_call_number, 13);
    assert_eq!(fresh.total_num_solver_iterations, 88);
    assert_eq!(fresh.total_num_solver_calls, 29);
    assert_eq!(fresh.run_counters.num_setvars, 55);
    assert_eq!(fresh.run_counters.num_skipped_setvars, 6);
    assert_eq!(fresh.aux.num_solver_setvars, 17);
    assert_eq!(fresh.aux.diffusion_call_number, 21);
    assert_eq!(fresh.aux.mesh_call_number, 15);
    assert_eq!(fresh.aux.num_hydro_merges, 5);
    assert_eq!(fresh.aux.num_hydro_splits, 6);
    assert!(fresh.aux.timing.doing_timing);
    assert_eq!(fresh.aux.timing.time_eos.to_bits(), 1.25_f64.to_bits());
    assert_eq!(fresh.aux.timing.timing_num_get_eos_calls, 41);
    assert_eq!(
        fresh.aux.net_search_dir,
        Some(std::path::PathBuf::from("custom_nets"))
    );
    assert_eq!(
        fresh.aux.mesh_adjust_ie_conservation.to_bits(),
        1.0e-11_f64.to_bits()
    );
    let fsh = &fresh.aux.step_hist;
    assert_eq!(fsh.force_tau_factor.to_bits(), 1.125_f64.to_bits());
    assert_eq!(fsh.force_tsurf_factor.to_bits(), 0.875_f64.to_bits());
    assert_eq!(fsh.force_opacity_factor.to_bits(), 1.375_f64.to_bits());
    assert_eq!(fsh.timestep_hold, 42);
    assert_eq!(fsh.model_number_for_last_retry, 19);
    assert_eq!(fsh.dt_why_count[12], 9);
    assert_eq!(fsh.dt_why_retry_count[4], 3);
    assert_eq!(fsh.xtra[5].to_bits(), (-7.25_f64).to_bits());
    assert_eq!(fsh.terminal_output, model.aux.step_hist.terminal_output);
    assert_eq!(fsh.dt_why_str_binary.as_deref(), Some("rlof"));
    assert_eq!(fsh.last_direct_saved_profile_number, Some(18));
    assert!(fsh.have_initial_energy_integrals);
    assert_eq!(
        fsh.total_internal_energy_initial.to_bits(),
        1.1e49_f64.to_bits()
    );
    assert_eq!(
        fsh.total_gravitational_energy_initial.to_bits(),
        (-4.2e49_f64).to_bits()
    );
    assert_eq!(
        fsh.total_radial_kinetic_energy_initial.to_bits(),
        2.3e42_f64.to_bits()
    );
    assert_eq!(
        fsh.total_rotational_kinetic_energy_initial.to_bits(),
        3.4e44_f64.to_bits()
    );
    assert_eq!(
        fsh.total_turbulent_energy_initial.to_bits(),
        4.5e43_f64.to_bits()
    );
    assert_eq!(
        fsh.total_energy_initial.to_bits(),
        (-3.099_999_64e49_f64).to_bits()
    );

    // 2. Directly-installed `other_alpha_mlt` sees carried `teff` in
    // `finish_load_model -> set_vars` prior to `do_report -> set_phot_info`.
    let mut pre_phot = model.clone();
    let rec =
        std::sync::Arc::new(RecordPrePhotTeff(std::sync::Mutex::new(None)));
    pre_phot.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_alpha_mlt = true;
    }).unwrap();
    pre_phot.aux.other_alpha_mlt =
        Some(crate::state::aux_hooks::StarModelHookHandle(rec.clone()));
    let err = do_relax_to_star_cut(
        &mut pre_phot,
        300,
        false,
        false,
        false,
        None,
        &mut DefaultStarExtras,
    )
    .expect_err("teff hook aborts before overwrite");
    assert!(err.to_string().contains("recorded teff"), "{err}");
    assert_eq!(
        rec.0.lock().expect("teff lock").expect("seen").to_bits(),
        6123.5_f64.to_bits()
    );

    // 3. Full `do_relax_to_star_cut` keeps surface BC, energy integrals,
    // `force_*_factor`, counters, and `xtra`, while recomputing `teff`.
    do_relax_to_star_cut(
        &mut model,
        300,
        false,
        false,
        false,
        None,
        &mut DefaultStarExtras,
    )
    .expect("relax to star cut");
    assert_ne!(model.teff.to_bits(), (-1.0_f64).to_bits());
    assert_ne!(model.teff.to_bits(), 6123.5_f64.to_bits());
    assert_ne!(model.surf_pt, surf_pt);
    assert_ne!(model.ln_t_surf_ad, ln_t_ad);
    assert_ne!(model.ln_peos_surf_ad, ln_p_ad);
    assert_ne!(model.t_surf.to_bits(), spyres_math::exp(9.5).to_bits());
    assert_ne!(model.p_surf.to_bits(), spyres_math::exp(35.0).to_bits());
    assert_eq!(model.tau_base.to_bits(), 0.625_f64.to_bits());
    assert_eq!(model.num_retries, 7);
    assert!(model.num_redos >= 4);
    assert!(model.total_num_solver_iterations > 88);
    assert!(model.total_num_solver_calls > 29);
    assert!(model.run_counters.num_setvars > 55);
    assert_eq!(model.aux.num_hydro_merges, 5);
    assert_eq!(model.aux.num_hydro_splits, 6);
    assert!(model.aux.timing.doing_timing);
    assert_eq!(
        model.aux.net_search_dir,
        Some(std::path::PathBuf::from("custom_nets"))
    );
    let msh = &model.aux.step_hist;
    assert_eq!(msh.force_tau_factor.to_bits(), 1.125_f64.to_bits());
    assert_eq!(msh.force_tsurf_factor.to_bits(), 0.875_f64.to_bits());
    assert_eq!(msh.force_opacity_factor.to_bits(), 1.375_f64.to_bits());
    assert_eq!(msh.timestep_hold, -100);
    assert_eq!(msh.model_number_for_last_retry, -100);
    assert_eq!(msh.dt_why_count[12], 9);
    assert_eq!(msh.dt_why_retry_count[4], 3);
    assert_eq!(msh.xtra[5].to_bits(), (-7.25_f64).to_bits());
    assert_eq!(
        msh.terminal_output,
        Some(TerminalOutputTarget {
            root: std::path::PathBuf::from("test_terminal_root"),
            star_id: Some(2),
        })
    );
    assert_eq!(msh.dt_why_str_binary.as_deref(), Some("rlof"));
    assert_eq!(msh.last_direct_saved_profile_number, Some(18));
    assert!(msh.have_initial_energy_integrals);
    assert_eq!(
        msh.total_internal_energy_initial.to_bits(),
        1.1e49_f64.to_bits()
    );
    assert_eq!(
        msh.total_gravitational_energy_initial.to_bits(),
        (-4.2e49_f64).to_bits()
    );
    assert_eq!(
        msh.total_radial_kinetic_energy_initial.to_bits(),
        2.3e42_f64.to_bits()
    );
    assert_eq!(
        msh.total_rotational_kinetic_energy_initial.to_bits(),
        3.4e44_f64.to_bits()
    );
    assert_eq!(
        msh.total_turbulent_energy_initial.to_bits(),
        4.5e43_f64.to_bits()
    );
    assert_eq!(
        msh.total_energy_initial.to_bits(),
        (-3.099_999_64e49_f64).to_bits()
    );
}

/// `#867`: `record_initial_energy_integrals` captures all 6 initial-model
/// energy integrals on the first step and leaves them untouched thereafter
/// (`star/private/evolve.f90:441-452`).
#[test]
fn record_initial_energy_integrals_captures_six_terms_once_and_keeps_first() {
    let mut sh = crate::state::aux_hooks::StepHistoryScalars::default();
    assert!(!sh.have_initial_energy_integrals);

    sh.record_initial_energy_integrals(
        1.25e49,
        -4.5e49,
        3.5e42,
        6.25e44,
        7.5e41,
        -3.249371e49,
    );
    assert!(sh.have_initial_energy_integrals);
    assert_eq!(
        sh.total_internal_energy_initial.to_bits(),
        1.25e49_f64.to_bits()
    );
    assert_eq!(
        sh.total_gravitational_energy_initial.to_bits(),
        (-4.5e49_f64).to_bits()
    );
    assert_eq!(
        sh.total_radial_kinetic_energy_initial.to_bits(),
        3.5e42_f64.to_bits()
    );
    assert_eq!(
        sh.total_rotational_kinetic_energy_initial.to_bits(),
        6.25e44_f64.to_bits()
    );
    assert_eq!(
        sh.total_turbulent_energy_initial.to_bits(),
        7.5e41_f64.to_bits()
    );
    assert_eq!(
        sh.total_energy_initial.to_bits(),
        (-3.249371e49_f64).to_bits()
    );

    sh.record_initial_energy_integrals(
        9.0e49, -1.0e49, 8.0e43, 2.0e45, 5.0e43, 8.0e49,
    );
    assert!(sh.have_initial_energy_integrals);
    assert_eq!(
        sh.total_internal_energy_initial.to_bits(),
        1.25e49_f64.to_bits()
    );
    assert_eq!(
        sh.total_gravitational_energy_initial.to_bits(),
        (-4.5e49_f64).to_bits()
    );
    assert_eq!(
        sh.total_radial_kinetic_energy_initial.to_bits(),
        3.5e42_f64.to_bits()
    );
    assert_eq!(
        sh.total_rotational_kinetic_energy_initial.to_bits(),
        6.25e44_f64.to_bits()
    );
    assert_eq!(
        sh.total_turbulent_energy_initial.to_bits(),
        7.5e41_f64.to_bits()
    );
    assert_eq!(
        sh.total_energy_initial.to_bits(),
        (-3.249371e49_f64).to_bits()
    );
}

/// `#856`: exhaustive field-disposition guard for [`StarModel`] across
/// `do_relax_to_star_cut` (compile error if a new field is added without
/// deciding carry vs overwrite/reset).
#[test]
fn star_model_fields_have_explicit_cut_disposition() {
    let model = graded_zams_model();
    // Carried pre-tail or cut-restored vs overwritten by ZAMS load /
    // `prepare_new_model_for_relax` / step 1; destructuring without `..` forces
    // every newly added `StarModel` field to be reviewed here.
    let StarModel {
        nz: _,
        species: _,
        chem_id: _,
        iso_names: _,
        net_iso: _,
        layout: _,
        job: _,
        controls: _,
        eos_config: _,
        kap_config: _,
        model_number: _,
        model_number_old: _,
        generations: _,
        init_model_number: _,
        doing_first_model_of_run: _,
        star_age: _,
        star_age_old: _,
        time_sec: _,
        time_old_sec: _,
        dt: _,
        dt_next: _,
        dt_old: _,
        dt_limit_ratio: _,
        dt_limit_ratio_old: _,
        mstar: _,
        mstar_start: _,
        mstar_old: _,
        xmstar: _,
        mstar_dot: _,
        m_center: _,
        m_center_old: _,
        xmstar_old: _,
        r_center: _,
        r_center_old: _,
        l_center: _,
        l_center_old: _,
        v_center: _,
        v_center_old: _,
        k_below_just_added: _,
        surf_lns: _,
        num_surf_revisions: _,
        used_extra_iter_in_solver_for_accretion: _,
        using_gold_tolerances: _,
        why_tlim_neg_x: _,
        why_tlim: _,
        solver_skip_global_corr_coeff_limit: _,
        solver_first_try_of_step: _,
        step_retry_cnt: _,
        solver_adjust_iter: _,
        residual_norm: _,
        max_residual: _,
        retry_message: _,
        solver_call_number: _,
        adjust_j_q: _,
        total_num_solver_iterations: _,
        total_num_solver_calls: _,
        num_retries: _,
        run_counters: _,
        history_names: _,
        zone_rates: _,
        num_redos: _,
        micro_cache_hits: _,
        micro_cache_misses: _,
        lnd: _,
        ln_t: _,
        ln_r: _,
        lum: _,
        v: _,
        u: _,
        omega: _,
        j_rot: _,
        xa: _,
        xh: _,
        lnd_start: _,
        ln_t_start: _,
        ln_r_start: _,
        lum_start: _,
        v_start: _,
        u_start: _,
        ln_pgas_start: _,
        ln_peos_start: _,
        ln_e_start: _,
        ln_s_start: _,
        gam_start: _,
        energy_start: _,
        peos_start: _,
        non_nuc_neu_start: _,
        ye_start: _,
        eps_nuc_start: _,
        mu_start: _,
        lum_by_category_start: _,
        xa_start: _,
        xa_sub_xa_start: _,
        xh_start: _,
        lnd_old: _,
        ln_t_old: _,
        ln_r_old: _,
        lum_old: _,
        v_old: _,
        u_old: _,
        xa_old: _,
        dq_old: _,
        dq: _,
        q: _,
        xq: _,
        dm: _,
        dm_bar: _,
        m: _,
        m_grav: _,
        cgrav: _,
        grav: _,
        r: _,
        rmid: _,
        abar: _,
        zbar: _,
        z2bar: _,
        z53bar: _,
        ye: _,
        xh_mass: _,
        yhe_mass: _,
        z_mass: _,
        rho: _,
        t: _,
        pgas: _,
        ln_pgas: _,
        prad: _,
        peos: _,
        ln_peos: _,
        energy: _,
        ln_e: _,
        entropy: _,
        ln_s: _,
        grada: _,
        cv: _,
        cp: _,
        chi_rho: _,
        chi_t: _,
        gamma1: _,
        gamma3: _,
        eta: _,
        gam: _,
        mu: _,
        lnfree_e: _,
        csound: _,
        eos_res: _,
        eos_d_dlnd: _,
        eos_d_dlnt: _,
        ln_peos_ad: _,
        ln_e_ad: _,
        ln_s_ad: _,
        opacity: _,
        d_opacity_dlnd: _,
        d_opacity_dlnt: _,
        tau: _,
        tau_base: _,
        non_nuc_neu: _,
        d_non_nuc_neu_dlnd: _,
        d_non_nuc_neu_dlnt: _,
        eps_nuc: _,
        d_epsnuc_dlnd: _,
        d_epsnuc_dlnt: _,
        d_epsnuc_dx: _,
        eps_nuc_neu_total: _,
        dxdt_nuc: _,
        d_dxdt_nuc_dlnd: _,
        d_dxdt_nuc_dlnt: _,
        d_dxdt_nuc_dx: _,
        eps_grav_ad: _,
        eps_mdot: _,
        gradt: _,
        gradr: _,
        gradl: _,
        scale_height: _,
        mlt_vc: _,
        mlt_d: _,
        mlt_cdc: _,
        mlt_gamma: _,
        d_mix: _,
        conv_vel: _,
        sig: _,
        mixing_type: _,
        brunt_b: _,
        brunt_n2: _,
        gradt_ad: _,
        gradr_ad: _,
        gradl_ad: _,
        scale_height_ad: _,
        mlt_vc_ad: _,
        mlt_d_ad: _,
        mlt_cdc_ad: _,
        teff: _,
        photosphere: _,
        surf_pt: _,
        ln_peos_surf_ad: _,
        ln_t_surf_ad: _,
        t_surf: _,
        p_surf: _,
        aux: _,
        controls_namelist: _,
        rates_run: _,
        net_definition: _,
        doing_first_model_after_restart: _,
    } = &model;
}
