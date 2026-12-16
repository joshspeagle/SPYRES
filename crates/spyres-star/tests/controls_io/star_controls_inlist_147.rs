// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#147` tests for `steps_to_take_before_terminate` execution
//! (`inlist_runner.rs`), `num_accretion_species` bounds, `predictive_*` and
//! `diffusion_isolve_solver` `trim_end` matching, bounded positional `xa_*`
//! limit arrays (`NUM_XA_LIMITS = 9`), and explicit slice rejection on
//! user/micro/diffusion/abundance controls.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    run_inlist_stage, DefaultStarExtras, StageRunReport,
};
use spyres_star::winds::winds::get_xa_for_accretion;
use spyres_star::{init_or_update_model_from_bundle, StarError, StarModel};

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_star_147_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp test dir");
        Self { root }
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn run_steps_before_terminate_case(
    tag: &str,
    extra_star_job: &str,
    steps: isize,
    cap: Option<usize>,
) -> (StageRunReport, StarModel, TempCaseGuard) {
    let tmp = TempCaseGuard::new(tag);
    let inlist_path = tmp.root.join("inlist_steps");
    fs::write(
        &inlist_path,
        format!(
            "&star_job\n\
               {extra_star_job}\n\
               steps_to_take_before_terminate = {steps}\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               photo_interval = -1\n\
             /\n"
        ),
    )
    .expect("write inlist_steps");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut extras = DefaultStarExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    let report =
        run_inlist_stage(&mut model, &bundle, &mut extras, cap).expect("run");
    (report, model, tmp)
}

/// Verifies `steps_to_take_before_terminate >= 0` matches MESA `26.4.1`:
/// sets `max_model_number = model_number + steps_to_take_before_terminate`,
/// executes at least 1 step when `steps_to_take_before_terminate == 0`,
/// emits `"max_model_number"` (never `"steps_to_take_before_terminate"`),
/// and honors caller `max_steps_cap` for smoke runs
/// (`star/job/run_star_support.f90:108-116, 2014-2019`;
/// `star/private/do_one_utils.f90:798-803`).
#[test]
fn test_147_steps_to_take_before_terminate() {
    // 1. Positive steps (= 2) terminates with `"max_model_number"` and
    //    honors `required_termination_code_string`.
    let (r2, m2, tmp2) = run_steps_before_terminate_case(
        "steps_pos",
        "save_model_when_terminate = .true.\n\
         save_model_filename = 'done.mod'\n\
         required_termination_code_string(1) = 'max_model_number'",
        2,
        None,
    );
    assert_eq!(r2.steps_taken, 2);
    assert_eq!(r2.termination_code, "max_model_number");
    assert_eq!(m2.controls.max_model_number, Some(2));
    assert!(
        tmp2.root.join("done.mod").is_file(),
        "save_model_when_terminate must write model for max_model_number"
    );

    // 2. Zero steps (`steps_to_take_before_terminate = 0`) still enters
    //    evolve_loop once -> 1 step, `"max_model_number"`.
    let (r0, m0, _tmp0) =
        run_steps_before_terminate_case("steps_zero", "", 0, None);
    assert_eq!(r0.steps_taken, 1);
    assert_eq!(r0.termination_code, "max_model_number");
    assert_eq!(m0.controls.max_model_number, Some(0));

    // 3. Offset initial model_number = 5 + steps = 1 -> max_model_number = 6.
    let (roff, moff, _tmp_off) = run_steps_before_terminate_case(
        "steps_offset",
        "set_initial_model_number = .true.\ninitial_model_number = 5",
        1,
        None,
    );
    assert_eq!(roff.steps_taken, 1);
    assert_eq!(moff.model_number, 6);
    assert_eq!(moff.controls.max_model_number, Some(6));
    assert_eq!(roff.termination_code, "max_model_number");

    // 4. Caller smoke cap (`Some(1)`) stops before steps = 4.
    let (rcap, mcap, _tmp_cap) =
        run_steps_before_terminate_case("steps_cap", "", 4, Some(1));
    assert_eq!(rcap.steps_taken, 1);
    assert_eq!(rcap.termination_code, "max_steps_cap");
    assert_eq!(mcap.controls.max_model_number, Some(4));
}

/// Verifies 1-based positional indexing, chronological overrides (including
/// scalar slot-1 overrides and `extra_controls_inlist`), and alignment of
/// `xa_*` and `accretion_species_*` arrays (`NUM_XA_LIMITS = 9`).
#[test]
fn test_147_positional_xa_limits_and_accretion() {
    let tmp = TempCaseGuard::new("xa_pos");
    let main_p = tmp.root.join("inlist_main");
    let extra_p = tmp.root.join("inlist_extra_xa");

    fs::write(
        &main_p,
        "&kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           accrete_same_as_surface = .false.\n\
           accrete_given_mass_fractions = .true.\n\
           num_accretion_species = 2\n\
           accretion_species_id(1) = 'h1'\n\
           accretion_species_id(2) = 'he4'\n\
           accretion_species_xa(2) = 1.0d0\n\
           xa_central_lower_limit_species(1) = 'h1'\n\
           xa_central_lower_limit_species(2) = 'he4'\n\
           xa_central_lower_limit = 0.15d0\n\
           xa_central_lower_limit(1) = 0.1d0\n\
           xa_central_lower_limit(2) = 0.05d0\n\
           xa_central_upper_limit_species(2) = 'he4'\n\
           xa_central_upper_limit(2) = 0.5d0\n\
           xa_surface_lower_limit_species(9) = 'o16'\n\
           xa_surface_lower_limit(9) = 0.15d0\n\
           xa_average_upper_limit_species(9) = 'c12'\n\
           xa_average_upper_limit(9) = 0.8d0\n\
           read_extra_controls_inlist(1) = .true.\n\
           extra_controls_inlist_name(1) = 'inlist_extra_xa'\n\
         /\n",
    )
    .expect("write main xa inlist");
    fs::write(
        &extra_p,
        "&controls\n\
           xa_central_lower_limit(1) = 0.2d0\n\
         /\n",
    )
    .expect("write extra xa inlist");

    let bundle = InlistBundle::from_file(&main_p).expect("load sparse xa");
    assert_eq!(
        bundle.controls.xa_central_lower_limit_species,
        ["h1", "he4"]
    );
    assert_eq!(bundle.controls.xa_central_lower_limit.len(), 2);
    assert!((bundle.controls.xa_central_lower_limit[0] - 0.2).abs() < 1.0e-15);
    assert!((bundle.controls.xa_central_lower_limit[1] - 0.05).abs() < 1.0e-15);

    assert_eq!(bundle.controls.xa_central_upper_limit_species, ["", "he4"]);
    assert_eq!(bundle.controls.xa_central_upper_limit.len(), 2);
    assert!((bundle.controls.xa_central_upper_limit[0] - 0.0).abs() < 1.0e-15);
    assert!((bundle.controls.xa_central_upper_limit[1] - 0.5).abs() < 1.0e-15);

    let ts = &bundle.controls.ts_stop;
    assert_eq!(ts.xa_surface_lower_limit_species.len(), 9);
    assert_eq!(ts.xa_surface_lower_limit_species[0], "");
    assert_eq!(ts.xa_surface_lower_limit_species[8], "o16");
    assert_eq!(ts.xa_surface_lower_limit.len(), 9);
    assert!((ts.xa_surface_lower_limit[8] - 0.15).abs() < 1.0e-15);
    assert_eq!(ts.xa_average_upper_limit_species[8], "c12");
    assert_eq!(ts.xa_average_upper_limit.len(), 9);
    assert!((ts.xa_average_upper_limit[8] - 0.8).abs() < 1.0e-15);

    // Sparse accretion_species_xa(2) = 1.0 stays aligned at slot 2 (`he4`).
    assert_eq!(bundle.controls.accretion_species_id, ["h1", "he4"]);
    assert_eq!(bundle.controls.accretion_species_xa.len(), 2);
    assert!((bundle.controls.accretion_species_xa[0] - 0.0).abs() < 1.0e-15);
    assert!((bundle.controls.accretion_species_xa[1] - 1.0).abs() < 1.0e-15);

    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("init accretion model");
    let xa_acc = get_xa_for_accretion(&model).expect("accretion xa");
    let ih1 = model
        .iso_names
        .iter()
        .position(|n| n == "h1")
        .expect("h1 slot");
    let ihe4 = model
        .iso_names
        .iter()
        .position(|n| n == "he4")
        .expect("he4 slot");
    assert!((xa_acc[ih1] - 0.0).abs() < 1.0e-15);
    assert!((xa_acc[ihe4] - 1.0).abs() < 1.0e-15);
}

/// Verifies `NUM_XA_LIMITS = 9` bounds (`> 9` and `0`) on `xa_*` arrays.
#[test]
fn test_147_xa_out_of_bounds_subscripts_fail() {
    let tmp = TempCaseGuard::new("xa_bounds");
    for (idx, body) in [
        "&controls\n  xa_central_lower_limit(10) = 0.1d0\n/\n",
        "&controls\n  xa_central_upper_limit_species(10) = 'he4'\n/\n",
        "&controls\n  xa_surface_lower_limit(10) = 0.1d0\n/\n",
        "&controls\n  xa_average_upper_limit(10) = 0.8d0\n/\n",
        "&controls\n  xa_central_lower_limit(0) = 0.1d0\n/\n",
    ]
    .into_iter()
    .enumerate()
    {
        let bad_p = tmp.root.join(format!("inlist_xa_bad_{idx}"));
        fs::write(&bad_p, body).expect("write bad xa");
        let err = InlistBundle::from_file(&bad_p)
            .expect_err("out-of-bounds xa subscript must fail loudly");
        assert!(matches!(err, StarError::InvalidInput(_)));
    }
}

/// Verifies `xa_*` array slices follow gfortran semantics (setting only the
/// leading element when given a single RHS item and leaving trailing slots at
/// defaults).
#[test]
fn test_147_xa_slice_sets_leading_element_only() {
    let tmp = TempCaseGuard::new("xa_slice_ok");
    let p = tmp.root.join("inlist_xa_slice");
    fs::write(
        &p,
        "&controls\n\
           xa_central_lower_limit(:) = 0.1d0\n\
           xa_surface_lower_limit(2:4) = 0.15d0\n\
           xa_average_upper_limit(:2) = 0.8d0\n\
         /\n",
    )
    .expect("write slice xa");
    let b = InlistBundle::from_file(&p).expect("valid xa slice");
    assert_eq!(b.controls.xa_central_lower_limit.len(), 1);
    assert!((b.controls.xa_central_lower_limit[0] - 0.1).abs() < 1.0e-12);
    assert_eq!(b.controls.ts_stop.xa_surface_lower_limit.len(), 2);
    assert!(
        (b.controls.ts_stop.xa_surface_lower_limit[0] - 0.0).abs() < 1.0e-12
    );
    assert!(
        (b.controls.ts_stop.xa_surface_lower_limit[1] - 0.15).abs() < 1.0e-12
    );
    assert_eq!(b.controls.ts_stop.xa_average_upper_limit.len(), 1);
    assert!(
        (b.controls.ts_stop.xa_average_upper_limit[0] - 0.8).abs() < 1.0e-12
    );
}

/// Verifies `predictive_*` and `diffusion_isolve_solver` `trim_end` semantics
/// (trailing blanks accepted; leading blanks and wrong case rejected) and
/// `num_accretion_species > 250` loading (upstream reads it as a scalar,
/// `ctrls_io.f90:1408`; the error is deferred to `get_xa_for_accretion`,
/// `#169`, `#566`).
#[test]
fn test_147_trim_end_and_num_accretion_species_bound() {
    let tmp = TempCaseGuard::new("trim_acc");

    let ok_p = tmp.root.join("inlist_ok");
    fs::write(
        &ok_p,
        "&controls\n\
           predictive_mix(1) = .true.\n\
           predictive_zone_type(1) = 'burn_H  '\n\
           predictive_zone_loc(1) = 'core  '\n\
           predictive_bdy_loc(1) = 'top  '\n\
           diffusion_isolve_solver = 'ros2_solver  '\n\
           num_accretion_species = 250\n\
         /\n",
    )
    .expect("write ok inlist");
    let b = InlistBundle::from_file(&ok_p).expect("valid trim_end & 250");
    assert!(b.controls.mix_wind.predictive_sets[0].predictive_mix);
    assert_eq!(b.controls.mix_wind.num_accretion_species, 250);
    assert_eq!(b.controls.diffusion.diffusion_isolve_solver, "ros2_solver");

    // Upstream copies `diffusion_isolve_solver` unchecked at load
    // (`star/private/ctrls_io.f90:1807`) and rejects unknown names only when
    // the isolve path runs (`star/private/diffusion.f90:482`).
    for (idx, body) in [
        "&controls\n  diffusion_isolve_solver = ' ros2_solver'\n/\n",
        "&controls\n  diffusion_isolve_solver = 'ROS2_SOLVER'\n/\n",
    ]
    .into_iter()
    .enumerate()
    {
        let p = tmp.root.join(format!("inlist_solver_{idx}"));
        fs::write(&p, body).expect("write solver inlist");
        let b = InlistBundle::from_file(&p).expect("loads unchecked");
        let name = &b.controls.diffusion.diffusion_isolve_solver;
        assert!(
            spyres_star::diffusion::diffusion::IsolveSolver::from_name(name)
                .is_err(),
            "leading blank or wrong case must fail at use"
        );
    }

    for (idx, body) in [
        "&controls\n  predictive_mix(1) = .true.\n  predictive_zone_type(1) = ' burn_H'\n/\n",
        "&controls\n  predictive_mix(1) = .true.\n  predictive_zone_loc(1) = ' core'\n/\n",
        "&controls\n  predictive_mix(1) = .true.\n  predictive_bdy_loc(1) = ' top'\n/\n",
    ]
    .into_iter()
    .enumerate()
    {
        let bad_p = tmp.root.join(format!("inlist_bad_{idx}"));
        fs::write(&bad_p, body).expect("write bad inlist");
        let err = InlistBundle::from_file(&bad_p)
            .expect_err("leading blank, wrong case, or >250 must fail");
        assert!(matches!(err, StarError::InvalidInput(_)));
    }

    // `num_accretion_species = 251` loads (upstream scalar read,
    // `ctrls_io.f90:1408`); only the `get_xa_for_accretion` loop errors.
    let big_p = tmp.root.join("inlist_251");
    fs::write(&big_p, "&controls\n  num_accretion_species = 251\n/\n")
        .expect("write 251 inlist");
    let b = InlistBundle::from_file(&big_p).expect("251 species must load");
    assert_eq!(b.controls.mix_wind.num_accretion_species, 251);
}

/// Verifies that slice subscripts on `x_*_ctrl`, `&eos`/`&kap` arrays, and
/// `diffusion_class_*` assign leading elements only (`#562`) without filling.
#[test]
fn test_147_slices_on_user_micro_and_diffusion_arrays_set_leading_only() {
    let tmp = TempCaseGuard::new("slice_leading");
    let p = tmp.root.join("inlist_slice_leading");
    fs::write(
        &p,
        "&controls\n\
           x_ctrl(2:3) = 7.5d0\n\
           x_integer_ctrl(:2) = 9\n\
           x_logical_ctrl(1:2) = .true.\n\
           x_character_ctrl(1:) = 'a'\n\
           diffusion_class_A_max(2:4) = 2.5d0\n\
         /\n\
         &eos\n\
           eos_ctrl(2:4) = 3.25d0\n\
         /\n\
         &kap\n\
           kap_ctrl(1:3) = 0.5d0\n\
         /\n",
    )
    .expect("write slice inlist");
    let b = InlistBundle::from_file(&p).expect("slice leading must load");
    assert!((b.controls.x_ctrl[1] - 7.5).abs() < 1.0e-12);
    assert!((b.controls.x_ctrl[2] - 0.0).abs() < 1.0e-12);
    assert_eq!(b.controls.x_integer_ctrl[0], 9);
    assert_eq!(b.controls.x_integer_ctrl[1], 0);
    assert!(b.controls.x_logical_ctrl[0]);
    assert!(!b.controls.x_logical_ctrl[1]);
    assert_eq!(b.controls.x_character_ctrl[0], "a");
    assert_eq!(b.controls.x_character_ctrl[1], "");
    assert_eq!(b.controls.diffusion.diffusion_class_a_max.len(), 5);
    assert!((b.controls.diffusion.diffusion_class_a_max[0] - 2.0).abs() < 1.0e-12);
    assert!((b.controls.diffusion.diffusion_class_a_max[1] - 2.5).abs() < 1.0e-12);
    assert!((b.controls.diffusion.diffusion_class_a_max[2] - 4.0).abs() < 1.0e-12);
    assert!((b.eos_config.eos_ctrl[1] - 3.25).abs() < 1.0e-12);
    assert!((b.eos_config.eos_ctrl[2] - 0.0).abs() < 1.0e-12);
    assert!((b.kap_config.kap_ctrl[0] - 0.5).abs() < 1.0e-12);
    assert!((b.kap_config.kap_ctrl[1] - 0.0).abs() < 1.0e-12);
}

#[test]
fn test_147_inverted_slice_returns_invalid_input() {
    let tmp = TempCaseGuard::new("slice_err_inv");
    let p = tmp.root.join("inlist_slice_err_inv");
    fs::write(&p, "&controls\n  x_ctrl(4:2) = 1.0d0\n/\n")
        .expect("write inverted slice");
    let err = InlistBundle::from_file(&p)
        .expect_err("inverted slice must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_147_zero_stride_slice_returns_invalid_input() {
    let tmp = TempCaseGuard::new("slice_err_stride");
    let p = tmp.root.join("inlist_slice_err_stride");
    fs::write(&p, "&controls\n  x_ctrl(1:3:0) = 1.0d0\n/\n")
        .expect("write zero stride slice");
    let err = InlistBundle::from_file(&p)
        .expect_err("zero stride slice must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_147_overflow_slice_values_returns_invalid_input() {
    let tmp = TempCaseGuard::new("slice_err_overflow");
    let p = tmp.root.join("inlist_slice_err_overflow");
    fs::write(&p, "&controls\n  x_ctrl(2:3) = 1.0d0, 2.0d0, 3.0d0\n/\n")
        .expect("write overflow slice");
    let err = InlistBundle::from_file(&p)
        .expect_err("overflow slice values must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_147_overshoot_whole_slice_sets_slot_one_only_leaving_slot_two_default() {
    let tmp = TempCaseGuard::new("starspots_ov");
    let p = tmp.root.join("inlist_ov_whole");
    fs::write(
        &p,
        "&controls\n\
           overshoot_scheme(:) = 'exponential'\n\
           overshoot_zone_type(:) = 'any'\n\
           overshoot_f(:) = 0.014d0\n\
         /\n",
    )
    .expect("write starspots overshoot");
    let b = InlistBundle::from_file(&p).expect("whole slice overshoot");
    assert_eq!(b.controls.mix_wind.overshoot_sets[0].scheme, "exponential");
    assert_eq!(b.controls.mix_wind.overshoot_sets[1].scheme, "");
    assert_eq!(b.controls.mix_wind.overshoot_sets[0].zone_type, "any");
    assert_eq!(b.controls.mix_wind.overshoot_sets[1].zone_type, "");
    assert!((b.controls.mix_wind.overshoot_sets[0].f - 0.014).abs() < 1.0e-12);
    assert!((b.controls.mix_wind.overshoot_sets[1].f - 0.0).abs() < 1.0e-12);
}

#[test]
fn test_147_overshoot_partial_range_assigns_explicit_elements_only() {
    let tmp = TempCaseGuard::new("ov_partial");
    let p = tmp.root.join("inlist_ov_partial");
    fs::write(&p, "&controls\n  overshoot_f(2:4) = 0.01d0, 0.02d0\n/\n")
        .expect("write ok overshoot");
    let b = InlistBundle::from_file(&p).expect("partial range ok");
    assert!((b.controls.mix_wind.overshoot_sets[1].f - 0.01).abs() < 1.0e-12);
    assert!((b.controls.mix_wind.overshoot_sets[2].f - 0.02).abs() < 1.0e-12);
    assert!((b.controls.mix_wind.overshoot_sets[3].f - 0.0).abs() < 1.0e-12);
}

/// `change_net` and `change_initial_net` are separate `&star_job` flags
/// (`star_data/private/star_job_controls.inc:291`): upstream applies
/// `change_initial_net` only off a photo restart
/// (`star/job/run_star_support.f90:1666, 1695, 1912`) and `build_rsp_model`
/// reads it alone (`star/private/rsp.f90:82`). Each loads into its own
/// field, whatever the other says.
#[test]
fn change_initial_net_loads_separately_from_change_net() {
    let tmp = TempCaseGuard::new("initial_net");
    let p = tmp.root.join("inlist_nets");
    fs::write(
        &p,
        "&star_job\n\
           change_net = .false.\n\
           change_initial_net = .true.\n\
           new_net_name = 'approx21.net'\n\
         /\n",
    )
    .expect("write inlist");
    let b = InlistBundle::from_file(&p).expect("load nets");
    assert!(!b.job.change_net);
    assert!(b.job.change_initial_net);
    assert_eq!(b.job.new_net_name, "approx21.net");
    // A fresh run builds on `new_net_name` under either flag (`:1695`).
    assert_eq!(b.job.net_name, "approx21.net");

    let p2 = tmp.root.join("inlist_change_net");
    fs::write(&p2, "&star_job\n  change_net = .true.\n/\n")
        .expect("write inlist");
    let b2 = InlistBundle::from_file(&p2).expect("load change_net");
    assert!(b2.job.change_net);
    assert!(!b2.job.change_initial_net);
}
