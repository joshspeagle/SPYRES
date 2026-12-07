// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for the mid-run `star_read_controls` (`star/public/star_lib.f90:
//! 663-669`, `star/private/ctrls_io.f90:616-711`). The oracle is a fresh
//! read: upstream's namelist variables keep every earlier read, so reading
//! `inlist_b` after `inlist_a` stores what one read of `inlist_a` followed by
//! the extra controls inlist `inlist_b` stores.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use std::path::{Path, PathBuf};

use spyres_star::controls::read_controls::{
    star_read_controls, ControlsNamelist,
};
use spyres_star::{InlistBundle, StarControls, StarError, StarModel};

const INLIST_A: &str = "&star_job
/
&controls
   max_years_for_timestep = 5d0
   mesh_delta_coeff = 1.5d0
   MLT_option = 'TDC'
   use_other_wind = .false.
   x_ctrl(3) = 7d0
   x_integer_ctrl(1) = 4
/
";

const INLIST_B: &str = "&star_job
   pgstar_flag = .true.
/
&controls
   use_other_wind = .true.
   MLT_option = 'none'
   x_ctrl(3) = 9d0
/
";

const INLIST_AB: &str = "&star_job
/
&controls
   max_years_for_timestep = 5d0
   mesh_delta_coeff = 1.5d0
   MLT_option = 'TDC'
   use_other_wind = .false.
   x_ctrl(3) = 7d0
   x_integer_ctrl(1) = 4
   read_extra_controls_inlist(1) = .true.
   extra_controls_inlist_name(1) = 'inlist_b'
/
";

const INLIST_BAD: &str = "&controls
   not_a_mesa_control = 1
/
";

fn case_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_read_controls_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create case dir");
    for (name, text) in [
        ("inlist_a", INLIST_A),
        ("inlist_b", INLIST_B),
        ("inlist_ab", INLIST_AB),
        ("inlist_bad", INLIST_BAD),
    ] {
        std::fs::write(dir.join(name), text).expect("write inlist");
    }
    dir
}

fn model_from(dir: &Path, inlist: &str) -> StarModel {
    let bundle =
        InlistBundle::from_file_in_case_dir(dir, inlist).expect("read inlist");
    let mut model =
        StarModel::new(0, Vec::new(), bundle.job.clone(), bundle.controls);
    model.controls_namelist = Some(ControlsNamelist {
        section: bundle.sections["controls"].clone(),
        allow_unsupported_controls: false,
    });
    model
}

fn fresh_controls(dir: &Path, inlist: &str) -> StarControls {
    InlistBundle::from_file_in_case_dir(dir, inlist)
        .expect("read inlist")
        .controls
}

#[test]
fn test_read_controls_after_inlist_stores_what_one_read_of_both_stores() {
    let dir = case_dir("both");
    let mut model = model_from(&dir, "inlist_a");
    star_read_controls(&mut model, &dir, "inlist_b").expect("re-read");
    let fresh = fresh_controls(&dir, "inlist_ab");
    assert_eq!(format!("{:?}", model.controls), format!("{fresh:?}"));
    assert!(model.controls.use_other_wind);
    assert_eq!(model.controls.max_years_for_timestep, 5.0);
    // `&star_job` in the re-read file is not read.
    assert!(!model.job.pgstar_flag);
}

#[test]
fn test_read_controls_of_same_inlist_undoes_changes_made_since_the_read() {
    let dir = case_dir("same");
    let mut model = model_from(&dir, "inlist_a");
    // Code changes a control set in the inlist and one left at its default.
    model.controls.max_years_for_timestep = 1.0;
    model.controls.ts_stop.max_timestep = 123.0;
    model.controls.use_other_wind = true;
    star_read_controls(&mut model, &dir, "inlist_a").expect("re-read");
    let fresh = fresh_controls(&dir, "inlist_a");
    assert_eq!(format!("{:?}", model.controls), format!("{fresh:?}"));
    assert_eq!(
        model.controls.ts_stop.max_timestep,
        StarControls::default().ts_stop.max_timestep
    );
}

#[test]
fn test_read_controls_keeps_star_state_that_is_not_a_namelist_variable() {
    let dir = case_dir("state");
    let mut model = model_from(&dir, "inlist_a");
    model.controls.u_flag = true;
    model.controls.using_velocity_time_centering = true;
    model.controls.do_burn = false;
    star_read_controls(&mut model, &dir, "inlist_b").expect("re-read");
    assert!(model.controls.u_flag);
    assert!(model.controls.using_velocity_time_centering);
    assert!(!model.controls.do_burn);
}

#[test]
fn test_read_controls_rejects_unknown_control_and_leaves_model_unchanged() {
    let dir = case_dir("bad");
    let mut model = model_from(&dir, "inlist_a");
    let before = format!("{:?}", model.controls);
    let err = star_read_controls(&mut model, &dir, "inlist_bad")
        .expect_err("unknown control");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err:?}");
    assert_eq!(format!("{:?}", model.controls), before);
    // The rejected read did not reach the namelist state either.
    star_read_controls(&mut model, &dir, "inlist_b").expect("re-read");
    let fresh = fresh_controls(&dir, "inlist_ab");
    assert_eq!(format!("{:?}", model.controls), format!("{fresh:?}"));
}

#[test]
fn test_read_controls_missing_file_preserves_model_and_succeeds() {
    let dir = case_dir("missing");
    let mut model = model_from(&dir, "inlist_a");
    let before = format!("{:?}", model.controls);
    star_read_controls(&mut model, &dir, "no_such_inlist")
        .expect("missing file discards open error (#1201)");
    assert_eq!(format!("{:?}", model.controls), before);
}

#[test]
fn test_read_controls_blank_filename_restores_namelist_controls() {
    let dir = case_dir("blank_name");
    let mut model = model_from(&dir, "inlist_a");
    let expected = model.controls.max_years_for_timestep;
    model.controls.max_years_for_timestep = 42.0;
    star_read_controls(&mut model, &dir, "   ")
        .expect("blank filename re-stores existing namelist controls (#1201)");
    assert_eq!(model.controls.max_years_for_timestep, expected);
}

#[test]
fn test_read_controls_missing_extra_inlist_keeps_parent_edits() {
    let dir = case_dir("missing_extra");
    std::fs::write(
        dir.join("inlist_parent"),
        "&controls\n\
           read_extra_controls_inlist(1) = .true.\n\
           extra_controls_inlist_name(1) = 'no_such_extra'\n\
           xa_central_lower_limit(1) = 0.25d0\n\
         /\n",
    )
    .expect("write parent");
    let mut model = model_from(&dir, "inlist_a");
    star_read_controls(&mut model, &dir, "inlist_parent")
        .expect("missing extra include discards open error (#1201)");
    assert_eq!(model.controls.xa_central_lower_limit[0], 0.25);
}

#[test]
fn test_read_controls_syntax_error_still_fails_loudly() {
    let dir = case_dir("syntax_err");
    std::fs::write(
        dir.join("inlist_bad"),
        "&controls\n  not a valid line\n/\n",
    )
    .expect("write bad inlist");
    let mut model = model_from(&dir, "inlist_a");
    let before = format!("{:?}", model.controls);
    let err = star_read_controls(&mut model, &dir, "inlist_bad")
        .expect_err("malformed namelist syntax must still fail");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err:?}");
    assert_eq!(format!("{:?}", model.controls), before);
}

#[test]
fn test_read_controls_without_namelist_state_is_an_error() {
    let dir = case_dir("nostate");
    let mut model = model_from(&dir, "inlist_a");
    model.controls_namelist = None;
    assert!(star_read_controls(&mut model, &dir, "inlist_b").is_err());
}

#[test]
fn test_read_controls_nested_missing_extra_stops_remaining_slots_at_all_levels()
{
    let dir = case_dir("nested_missing_extra");
    std::fs::write(
        dir.join("inlist_parent"),
        "&controls\n\
           xa_central_lower_limit(1) = 0.25d0\n\
           read_extra_controls_inlist(1) = .true.\n\
           extra_controls_inlist_name(1) = 'inlist_mid'\n\
           read_extra_controls_inlist(2) = .true.\n\
           extra_controls_inlist_name(2) = 'inlist_sibling'\n\
         /\n",
    )
    .expect("write parent");
    std::fs::write(
        dir.join("inlist_mid"),
        "&controls\n\
           x_ctrl(10) = 11d0\n\
           read_extra_controls_inlist(1) = .true.\n\
           extra_controls_inlist_name(1) = 'no_such_nested'\n\
           read_extra_controls_inlist(2) = .true.\n\
           extra_controls_inlist_name(2) = 'inlist_mid_after'\n\
         /\n",
    )
    .expect("write mid");
    std::fs::write(
        dir.join("inlist_mid_after"),
        "&controls\n  x_ctrl(11) = 22d0\n/\n",
    )
    .expect("write mid_after");
    std::fs::write(
        dir.join("inlist_sibling"),
        "&controls\n  x_ctrl(12) = 33d0\n/\n",
    )
    .expect("write sibling");
    let mut model = model_from(&dir, "inlist_a");
    star_read_controls(&mut model, &dir, "inlist_parent")
        .expect("missing nested extra returns Ok via ignore_open_errors");
    // Controls already read before the failed open are retained; remaining
    // extra slots at both child (`inlist_mid`) and parent (`inlist_parent`)
    // levels are skipped (`star/private/ctrls_io.f90:705-706`, `#1201`).
    assert_eq!(model.controls.xa_central_lower_limit[0], 0.25);
    assert_eq!(model.controls.x_ctrl[9], 11.0);
    assert_eq!(model.controls.x_ctrl[10], 0.0);
    assert_eq!(model.controls.x_ctrl[11], 0.0);
}
