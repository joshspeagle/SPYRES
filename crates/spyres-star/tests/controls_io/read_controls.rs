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
use spyres_star::inlist::runner::{install_star_aux_hooks, StarExtras};
use spyres_star::{
    init_or_update_model_from_bundle, InlistBundle, StarControls, StarError,
    StarModel,
};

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
    assert_eq!(format!("{:?}", *model.controls), format!("{fresh:?}"));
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
    model.override_controls_with("test:read_controls", "test setup", |__cfg| {
        __cfg.max_years_for_timestep = 1.0;
        __cfg.ts_stop.max_timestep = 123.0;
        __cfg.use_other_wind = true;
    }).unwrap();
    star_read_controls(&mut model, &dir, "inlist_a").expect("re-read");
    let fresh = fresh_controls(&dir, "inlist_a");
    assert_eq!(format!("{:?}", *model.controls), format!("{fresh:?}"));
    assert_eq!(
        model.controls.ts_stop.max_timestep,
        StarControls::default().ts_stop.max_timestep
    );
}

#[test]
fn test_read_controls_keeps_star_state_that_is_not_a_namelist_variable() {
    let dir = case_dir("state");
    let mut model = model_from(&dir, "inlist_a");
    model.override_controls_with("test:read_controls", "test setup", |__cfg| {
        __cfg.u_flag = true;
        __cfg.using_velocity_time_centering = true;
        __cfg.do_burn = false;
    }).unwrap();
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
    assert_eq!(format!("{:?}", *model.controls), format!("{fresh:?}"));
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
    model.override_controls_with("test:read_controls", "test setup", |__cfg| {
        __cfg.max_years_for_timestep = 42.0;
    }).unwrap();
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

#[test]
fn test_read_controls_in_extras_startup_succeeds_and_persists_namelist() {
    struct StartupReadControls {
        case_dir: PathBuf,
    }
    impl StarExtras for StartupReadControls {
        fn extras_startup(
            &mut self,
            model: &mut StarModel,
            _restart: bool,
        ) -> Result<(), StarError> {
            star_read_controls(model, &self.case_dir, "inlist_b")
        }
    }

    let dir = case_dir("startup_read");
    std::fs::write(
        dir.join("inlist_init_a"),
        "&star_job\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           max_years_for_timestep = 5d0\n\
           mesh_delta_coeff = 1.5d0\n\
           MLT_option = 'TDC'\n\
           use_other_wind = .false.\n\
           x_ctrl(3) = 7d0\n\
           x_integer_ctrl(1) = 4\n\
         /\n",
    )
    .expect("write init_a");
    std::fs::write(dir.join("inlist_c"), "&controls\n  x_ctrl(4) = 12d0\n/\n")
        .expect("write inlist_c");

    let bundle = InlistBundle::from_file_in_case_dir(&dir, "inlist_init_a")
        .expect("parse inlist_init_a");
    let mut extras = StartupReadControls {
        case_dir: dir.clone(),
    };
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init with star_read_controls in extras_startup");
    assert!(model.controls.use_other_wind);
    assert_eq!(model.controls.x_ctrl[2], 9.0);
    assert_eq!(model.controls.x_integer_ctrl[0], 4);
    assert_eq!(model.controls.max_years_for_timestep, 5.0);

    // Subsequent read retains `inlist_b` state stored during `extras_startup`.
    star_read_controls(&mut model, &dir, "inlist_c")
        .expect("subsequent star_read_controls");
    assert!(model.controls.use_other_wind);
    assert_eq!(model.controls.x_ctrl[2], 9.0);
    assert_eq!(model.controls.x_ctrl[3], 12.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_read_controls_in_extras_controls_succeeds_and_persists_to_startup() {
    struct ControlsReadControls {
        case_dir: PathBuf,
        saw_b_in_startup: bool,
    }
    impl StarExtras for ControlsReadControls {
        fn extras_controls(
            &mut self,
            model: &mut StarModel,
        ) -> Result<(), StarError> {
            install_star_aux_hooks(self, model);
            star_read_controls(model, &self.case_dir, "inlist_b")
        }

        fn extras_startup(
            &mut self,
            model: &mut StarModel,
            _restart: bool,
        ) -> Result<(), StarError> {
            self.saw_b_in_startup = model.controls.use_other_wind
                && model.controls.x_ctrl[2] == 9.0;
            star_read_controls(model, &self.case_dir, "inlist_c")
        }
    }

    let dir = case_dir("controls_read");
    std::fs::write(
        dir.join("inlist_init_a"),
        "&star_job\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           max_years_for_timestep = 5d0\n\
           mesh_delta_coeff = 1.5d0\n\
           MLT_option = 'TDC'\n\
           use_other_wind = .false.\n\
           x_ctrl(3) = 7d0\n\
           x_integer_ctrl(1) = 4\n\
         /\n",
    )
    .expect("write init_a");
    std::fs::write(dir.join("inlist_c"), "&controls\n  x_ctrl(4) = 12d0\n/\n")
        .expect("write inlist_c");

    let bundle = InlistBundle::from_file_in_case_dir(&dir, "inlist_init_a")
        .expect("parse inlist_init_a");
    let mut extras = ControlsReadControls {
        case_dir: dir.clone(),
        saw_b_in_startup: false,
    };
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("init with star_read_controls in extras_controls");
    assert!(extras.saw_b_in_startup);
    assert!(model.controls.use_other_wind);
    assert_eq!(model.controls.x_ctrl[2], 9.0);
    assert_eq!(model.controls.x_ctrl[3], 12.0);
    assert_eq!(model.controls.x_integer_ctrl[0], 4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_controls_namelist_writes_named_and_default_files_only_when_enabled() {
    let dir = case_dir("save_controls_namelist");

    // Disabled: writes neither the named file nor the default dump file.
    std::fs::write(
        dir.join("inlist_off"),
        "&controls\n\
           initial_mass = 1.3d0\n\
           save_controls_namelist = .false.\n\
           controls_namelist_name = 'should_not_exist.nml'\n\
         /\n",
    )
    .expect("write inlist_off");
    let _ = InlistBundle::from_file_in_case_dir(&dir, "inlist_off")
        .expect("parse inlist_off");
    assert!(!dir.join("should_not_exist.nml").exists());
    assert!(!dir.join("dump_controls.txt").exists());

    // Enabled with explicit name: writes that file with the `&controls` values.
    // Checking the emitted namelist text directly avoids the separate
    // `tdc_num_innermost_cells_forced_nonturbulent` real-vs-integer re-parse
    // mismatch (`ctrls_io.rs:8370` writes `0.0`, `populate_phase5b.rs:548`
    // expects an integer).
    std::fs::write(
        dir.join("inlist_named"),
        "&controls\n\
           initial_mass = 1.3d0\n\
           save_controls_namelist = .true.\n\
           controls_namelist_name = 'saved_ctrls.nml'\n\
         /\n",
    )
    .expect("write inlist_named");
    let _ = InlistBundle::from_file_in_case_dir(&dir, "inlist_named")
        .expect("parse inlist_named");
    let named_text = std::fs::read_to_string(dir.join("saved_ctrls.nml"))
        .expect("read saved_ctrls.nml");
    assert!(named_text.contains(" INITIAL_MASS=1.3,\n"), "{named_text}");
    assert!(
        named_text.contains(" SAVE_CONTROLS_NAMELIST=T,\n"),
        "{named_text}"
    );
    assert!(
        named_text.contains(" CONTROLS_NAMELIST_NAME=\"saved_ctrls.nml\",\n"),
        "{named_text}"
    );

    // Enabled with blank name: writes default `dump_controls.txt`.
    std::fs::write(
        dir.join("inlist_default"),
        "&controls\n\
           initial_mass = 1.3d0\n\
           save_controls_namelist = .true.\n\
           controls_namelist_name = ''\n\
         /\n",
    )
    .expect("write inlist_default");
    let _ = InlistBundle::from_file_in_case_dir(&dir, "inlist_default")
        .expect("parse inlist_default");
    let default_text = std::fs::read_to_string(dir.join("dump_controls.txt"))
        .expect("read dump_controls.txt");
    assert!(
        default_text.contains(" INITIAL_MASS=1.3,\n"),
        "{default_text}"
    );
    assert!(
        default_text.contains(" SAVE_CONTROLS_NAMELIST=T,\n"),
        "{default_text}"
    );
    assert!(
        default_text.contains(" CONTROLS_NAMELIST_NAME=\"\",\n"),
        "{default_text}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
