// SPDX-License-Identifier: GPL-3.0-or-later
//! `read_star_photo` (`star/private/photo_in.f90:31-319`) on star photos
//! MESA 26.4.1 wrote, and the write-read round trip of the MESA layout
//! (`output_star_photo`, `star/private/photo_out.f90:31-176`). #1024.

use std::path::PathBuf;

use spyres_star::io::photo_mesa::MesaStarPhoto;
use spyres_star::io::photo_mesa_build::MesaPhotoContext;
use spyres_star::io::photo_mesa_in::{
    read_star_photo, read_star_photo_with_extras,
};
use spyres_star::{StarControls, StarJobControls};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_photos")
        .join(name)
}

fn read(path: &std::path::Path) -> (spyres_star::StarModel, MesaPhotoContext) {
    // The cases use Type 2 opacities with `Zbase` at the photo's `initial_z`.
    let z = MesaStarPhoto::decode(&std::fs::read(path).unwrap())
        .map_or(0.02, |p| p.initial_z);
    read_star_photo(
        StarControls {
            zbase: z,
            ..StarControls::default()
        },
        StarJobControls::default(),
        "restart_photo",
        path,
        None,
    )
    .expect("read_star_photo")
}

/// The restart's `finish_load_model(s, .true.)` (`init.f90:907-911`).
fn restart(m: &mut spyres_star::StarModel) {
    spyres_star::init::restart::finish_restart(
        m,
        &mut spyres_star::inlist::runner::DefaultStarExtras,
    )
    .expect("restart set-up");
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every word of MESA's photo that `SPYRES` keeps comes back bit for bit
/// when the star read from it is written again, every counter of
/// `photo_in.f90:179-188` included. The words `SPYRES` does not track
/// (`model_number_for_last_retry_old`, `have_previous_conv_vel`)
/// and the rotation words MESA writes from unset memory with rotation off
/// (`j_rot`, `D_ST_start`, `nu_ST_start`, #1673) are not compared.
#[test]
fn mesa_photo_read_then_written_keeps_every_tracked_word() {
    let path = fixture("irradiated_planet_x084");
    let orig = MesaStarPhoto::decode(&std::fs::read(&path).unwrap()).unwrap();
    let (model, ctx) = read(&path);
    assert_eq!(model.nz, 441);
    assert_eq!(model.model_number, 84);
    assert!(model.aux.need_to_setvars);
    assert_eq!(ctx.most_recent_photo_name, "photos/x084");
    assert_eq!(ctx.history.as_ref().unwrap().names.len(), 64);
    let back = MesaStarPhoto::from_model(&model, &ctx).unwrap();
    assert_eq!(back.initial_z.to_bits(), orig.initial_z.to_bits());
    assert_eq!(back.flags, orig.flags);
    assert_eq!(back.num_reactions, orig.num_reactions);
    assert_eq!(
        bits(&back.mass_and_time[1..]),
        bits(&orig.mass_and_time[1..])
    );
    assert_eq!(bits(&back.dq), bits(&orig.dq));
    assert_eq!(bits(&back.xa), bits(&orig.xa));
    assert_eq!(bits(&back.xh), bits(&orig.xh));
    assert_eq!(bits(&back.omega), bits(&orig.omega));
    assert_eq!(bits(&back.mlt_vc), bits(&orig.mlt_vc));
    assert_eq!(bits(&back.conv_vel), bits(&orig.conv_vel));
    assert_eq!(back.have_st_start_info, orig.have_st_start_info);
    assert_eq!(back.dt_limit_ratio.to_bits(), orig.dt_limit_ratio.to_bits());
    assert_eq!(back.tau_base.to_bits(), orig.tau_base.to_bits());
    assert_eq!(back.var_indices, orig.var_indices);
    assert_eq!(back.filenames, orig.filenames);
    assert_eq!(back.recent_log_header, orig.recent_log_header);
    assert_eq!(back.phase_of_evolution, orig.phase_of_evolution);
    assert_eq!(back.dt_next.to_bits(), orig.dt_next.to_bits());
    assert_eq!(
        back.dt_next_unclipped.to_bits(),
        orig.dt_next_unclipped.to_bits()
    );
    assert_eq!(back.counters, orig.counters);
    assert_eq!(bits(&back.step_reals), bits(&orig.step_reals));
    assert_eq!(back.why_tlim, orig.why_tlim);
    assert_eq!(back.dt_why_count, orig.dt_why_count);
    assert_eq!(back.dt_why_retry_count, orig.dt_why_retry_count);
    assert_eq!(back.retry_ints[0], orig.retry_ints[0]);
    assert_eq!(back.retry_ints[1], orig.retry_ints[1]);
    assert_eq!(back.retry_ints[3], orig.retry_ints[3]);
    assert_eq!(back.rand_i97, orig.rand_i97);
    assert_eq!(back.rand_j97, orig.rand_j97);
    assert_eq!(bits(&back.rand_u), bits(&orig.rand_u));
    assert_eq!(bits(&back.rand_c_cd_cm), bits(&orig.rand_c_cd_cm));
    assert_eq!(back.history_column_spec, orig.history_column_spec);
    assert_eq!(back.history_names, orig.history_names);
    assert_eq!(back.history_value_is_integer, orig.history_value_is_integer);
    assert_eq!(
        back.model_number_of_history_values,
        orig.model_number_of_history_values
    );
}

/// A photo `SPYRES` writes reads back to a star that writes the same bytes.
#[test]
fn spyres_mesa_photo_round_trip_is_byte_identical() {
    let (model, ctx) = read(&fixture("irradiated_planet_x084"));
    let first = MesaStarPhoto::from_model(&model, &ctx)
        .unwrap()
        .encode()
        .unwrap();
    let dir = std::env::temp_dir()
        .join(format!("spyres_photo_round_trip_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("restart_photo");
    std::fs::write(&path, &first).unwrap();
    let (again, ctx2) = read(&path);
    let second = MesaStarPhoto::from_model(&again, &ctx2)
        .unwrap()
        .encode()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert!(first == second, "round-trip photo bytes differ");
}

/// A photo from another `star_def_version` is refused
/// (`photo_in.f90:57-64`).
#[test]
fn read_star_photo_refuses_other_star_def_version() {
    let mut bytes = std::fs::read(fixture("irradiated_planet_x084")).unwrap();
    bytes[4] = 16;
    let dir = std::env::temp_dir()
        .join(format!("spyres_photo_version_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("restart_photo");
    std::fs::write(&path, &bytes).unwrap();
    let res = read_star_photo(
        StarControls::default(),
        StarJobControls::default(),
        "restart_photo",
        &path,
        None,
    );
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert!(res.is_err());
}

/// The `RSP` block (`rsp_photo_in`, `star/private/rsp_def.f90:395-437`)
/// of MESA's `rsp_BEP` photo comes back word for word when the star read
/// from it is set up for the restart and written again (`rsp_photo_out`,
/// `:365-394`), apart from `NSTART`, which the restart sets to `2`, the
/// cell past `NZN`, which SPYRES writes as `0.0` (#1024), and the photo
/// words SPYRES does not track (see
/// [`mesa_photo_read_then_written_keeps_every_tracked_word`]).
#[test]
fn mesa_rsp_photo_block_read_then_written_keeps_every_word() {
    let path = fixture("rsp_BEP_x255");
    let orig = MesaStarPhoto::decode(&std::fs::read(&path).unwrap()).unwrap();
    let (mut model, ctx) = read(&path);
    assert!(model.controls.rsp_flag);
    // The restart's `finish_load_model`: `RSP_setup_part1` with `restart`
    // sets `NSTART = 2` (`star/private/rsp.f90:248`), and
    // `finish_rsp_photo_in` puts the `photo_*` arrays back after `set_vars`
    // (`star/private/rsp_def.f90:452-482`).
    spyres_star::init::restart::finish_restart(
        &mut model,
        &mut spyres_star::inlist::runner::DefaultStarExtras,
    )
    .expect("RSP restart set-up");
    let back = MesaStarPhoto::from_model(&model, &ctx).unwrap();
    assert_eq!(bits(&back.xh), bits(&orig.xh));
    assert_eq!(back.var_indices, orig.var_indices);
    assert_eq!(back.rsp_num_periods, orig.rsp_num_periods);
    assert_eq!(back.rsp_dt.to_bits(), orig.rsp_dt.to_bits());
    assert_eq!(back.rsp_period.to_bits(), orig.rsp_period.to_bits());
    assert_eq!(back.rsp_have_set_velocities, orig.rsp_have_set_velocities);
    let (b, o) = (back.rsp.unwrap(), orig.rsp.unwrap());
    let nz = usize::try_from(o.nzn).unwrap();
    assert_eq!(b.nzn, o.nzn);
    assert_eq!(bits(&b.xa), bits(&o.xa));
    assert_eq!(bits(&b.comp), bits(&o.comp));
    assert_eq!(b.ibotom, o.ibotom);
    assert_eq!(b.rsp_num_periods, o.rsp_num_periods);
    assert_eq!(bits(&b.period_stats), bits(&o.period_stats));
    assert_eq!(bits(&b.min_scales), bits(&o.min_scales));
    assert_eq!(b.min_scale_zones, o.min_scale_zones);
    assert_eq!(b.psurf_from_atm.to_bits(), o.psurf_from_atm.to_bits());
    for (i, (x, y)) in b.face_arrays.iter().zip(&o.face_arrays).enumerate() {
        assert_eq!(bits(&x[..nz]), bits(&y[..nz]), "face array {i}");
        assert_eq!(x[nz].to_bits(), 0, "face array {i} ghost cell");
    }
    assert_eq!(bits(&b.energies), bits(&o.energies));
    let mut want_ints = o.period_ints;
    want_ints[3] = 2;
    assert_eq!(b.period_ints, want_ints);
    assert_eq!(bits(&b.lina_periods), bits(&o.lina_periods));
    assert_eq!(bits(&b.lina_growth_rates), bits(&o.lina_growth_rates));
    assert_eq!(b.prev_period_counts, o.prev_period_counts);
    assert_eq!(b.writing_map, o.writing_map);
    for (i, (x, y)) in b.work_arrays.iter().zip(&o.work_arrays).enumerate() {
        assert_eq!(bits(&x[..nz]), bits(&y[..nz]), "work array {i}");
    }
}

/// An `RSP` photo `SPYRES` writes after a restart set-up reads back and
/// sets up to a star that writes the same bytes, apart from the one
/// `set_vars` the second set-up counts in `num_setvars`.
#[test]
fn spyres_rsp_photo_round_trip_is_byte_identical_but_num_setvars() {
    let (mut model, ctx) = read(&fixture("rsp_BEP_x255"));
    restart(&mut model);
    let first = MesaStarPhoto::from_model(&model, &ctx)
        .unwrap()
        .encode()
        .unwrap();
    let dir = std::env::temp_dir().join(format!(
        "spyres_rsp_photo_round_trip_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("restart_photo");
    std::fs::write(&path, &first).unwrap();
    let (mut again, ctx2) = read(&path);
    restart(&mut again);
    let second = MesaStarPhoto::from_model(&again, &ctx2)
        .unwrap()
        .encode()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    // The second restart's `set_vars` counts once more, as upstream's does
    // (`star/private/hydro_vars.f90:78`); every other byte comes back.
    let mut b = MesaStarPhoto::decode(&second).unwrap();
    let a = MesaStarPhoto::decode(&first).unwrap();
    assert_eq!(b.counters[2], a.counters[2] + 1, "num_setvars");
    b.counters[2] = a.counters[2];
    assert!(first == b.encode().unwrap(), "round-trip RSP photo bytes differ");
}

/// A star read from MESA's `irradiated_planet` photo goes through the
/// restart's `finish_load_model(s, .true.)`
/// (`star/private/init.f90:907-911`) and still writes the photo's words.
#[test]
fn mesa_photo_restart_set_up_keeps_the_photo_state() {
    let path = fixture("irradiated_planet_x084");
    let orig = MesaStarPhoto::decode(&std::fs::read(&path).unwrap()).unwrap();
    let (mut model, ctx) = read(&path);
    spyres_star::init::restart::finish_restart(
        &mut model,
        &mut spyres_star::inlist::runner::DefaultStarExtras,
    )
    .expect("restart set-up");
    let back = MesaStarPhoto::from_model(&model, &ctx).unwrap();
    assert_eq!(bits(&back.dq), bits(&orig.dq));
    assert_eq!(bits(&back.xa), bits(&orig.xa));
    assert_eq!(bits(&back.xh), bits(&orig.xh));
    assert_eq!(back.have_st_start_info, orig.have_st_start_info);
    assert_eq!(back.dt_next.to_bits(), orig.dt_next.to_bits());
}

#[derive(Default)]
struct RecordingPhotoReadExtras {
    seen_records: Vec<Vec<u8>>,
    override_x_ctrl_0: Option<f64>,
}

impl spyres_star::StarExtras for RecordingPhotoReadExtras {
    fn supports_photo_xtra(&self) -> bool {
        true
    }

    fn other_photo_read(
        &mut self,
        m: &mut spyres_star::StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), spyres_star::StarError> {
        self.seen_records = records.to_vec();
        if let Some(val) = self.override_x_ctrl_0 {
            m.override_controls_with("test:photo_restart_read_1024", "test setup", |__cfg| {
                __cfg.x_ctrl[0] = val;
            }).unwrap();
        }
        Ok(())
    }
}

#[test]
fn star_photo_round_trips_model_xtra_and_prefers_non_empty_ctx() {
    let path = fixture("irradiated_planet_x084");
    let (mut model, mut ctx) = read(&path);
    model.aux.step_hist.ixtra[1] = 7;
    model.aux.step_hist.xtra[7] = 123.5;
    model.aux.step_hist.lxtra[0] = true;

    // Context read from the fixture has all-zero 30-element vecs; clear them
    // to exercise the `StarModel` fallback path, then verify `ctx` overrides.
    ctx.ixtra.clear();
    ctx.xtra.clear();
    ctx.lxtra.clear();
    let encoded = MesaStarPhoto::from_model(&model, &ctx)
        .unwrap()
        .encode()
        .unwrap();

    let dir = std::env::temp_dir().join(format!(
        "spyres_photo_xtra_round_trip_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = dir.join("xtra_photo");
    std::fs::write(&out_path, &encoded).unwrap();
    let ctrl = StarControls {
        zbase: model.controls.initial_z,
        ..StarControls::default()
    };
    let mut extras = RecordingPhotoReadExtras::default();
    let (reloaded, reloaded_ctx) = read_star_photo_with_extras(
        ctrl,
        StarJobControls::default(),
        "xtra_photo",
        &out_path,
        None,
        &mut extras,
    )
    .unwrap();
    std::fs::remove_file(&out_path).unwrap();
    std::fs::remove_dir(&dir).unwrap();

    assert_eq!(reloaded.aux.step_hist.ixtra[1], 7);
    assert_eq!(
        reloaded.aux.step_hist.xtra[7].to_bits(),
        123.5_f64.to_bits()
    );
    assert!(reloaded.aux.step_hist.lxtra[0]);
    assert_eq!(reloaded_ctx.ixtra[1], 7);
    assert_eq!(reloaded_ctx.xtra[7].to_bits(), 123.5_f64.to_bits());
    assert!(reloaded_ctx.lxtra[0]);
    assert!(reloaded_ctx.has_non_default_xtra());

    // Explicit `ctx` values still override `model` (aligning with `#1751`).
    ctx.ixtra = vec![42];
    let from_ctx = MesaStarPhoto::from_model(&model, &ctx).unwrap();
    assert_eq!(from_ctx.ixtra.len(), 30);
    assert_eq!(from_ctx.ixtra[0], 42);
    assert_eq!(from_ctx.ixtra[1], 0);
}

#[test]
fn star_photo_preserves_xtra_and_dispatches_other_photo_read() {
    let (model, mut ctx) = read(&fixture("irradiated_planet_x084"));
    ctx.extra_info = (vec![7, -3], vec![1.25, -2.5]);
    ctx.ixtra[0] = 42;
    ctx.xtra[3] = 3.5;
    ctx.lxtra[2] = true;
    ctx.other_photo_records = vec![b"hook_state_v1".to_vec()];
    let bytes = MesaStarPhoto::from_model(&model, &ctx)
        .unwrap()
        .encode()
        .unwrap();

    let dir = std::env::temp_dir()
        .join(format!("spyres_photo_xtra_hook_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("restart_photo");
    std::fs::write(&path, &bytes).unwrap();

    let ctrl = StarControls {
        zbase: model.controls.initial_z,
        ..StarControls::default()
    };
    let err = read_star_photo(
        ctrl.clone(),
        StarJobControls::default(),
        "restart_photo",
        &path,
        None,
    )
    .expect_err(
        "default extras must reject non-default xtra inside read_star_photo",
    );
    assert!(err.to_string().contains("supports_photo_xtra"), "{err}");

    let mut extras = RecordingPhotoReadExtras {
        override_x_ctrl_0: Some(9.25),
        ..RecordingPhotoReadExtras::default()
    };
    let (mut m_ok, ctx2) = read_star_photo_with_extras(
        ctrl,
        StarJobControls::default(),
        "restart_photo",
        &path,
        None,
        &mut extras,
    )
    .expect("read_star_photo_with_extras must invoke other_photo_read");
    assert_eq!(ctx2.extra_info, (vec![7, -3], vec![1.25, -2.5]));
    assert_eq!(ctx2.ixtra[0], 42);
    assert_eq!(ctx2.xtra[3].to_bits(), 3.5_f64.to_bits());
    assert!(ctx2.lxtra[2]);
    assert_eq!(ctx2.other_photo_records, vec![b"hook_state_v1".to_vec()]);
    assert_eq!(extras.seen_records, vec![b"hook_state_v1".to_vec()]);
    assert!(m_ok.aux.need_to_setvars);
    assert_eq!(m_ok.controls.x_ctrl[0].to_bits(), 9.25_f64.to_bits());
    m_ok.aux.restart_photo = Some(ctx2);
    spyres_star::init::restart::finish_restart(
        &mut m_ok,
        &mut spyres_star::inlist::runner::DefaultStarExtras,
    )
    .expect("finish_restart runs after read_star_photo_with_extras");

    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn star_photo_xtra_only_and_records_only_reject_default_extras_in_read() {
    let (model, ctx) = read(&fixture("irradiated_planet_x084"));
    let dir = std::env::temp_dir().join(format!(
        "spyres_photo_xtra_records_only_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let ctrl = StarControls {
        zbase: model.controls.initial_z,
        ..StarControls::default()
    };

    // Non-empty `other_photo_records` with clean xtra must fail directly
    // inside `read_star_photo` (`star/private/photo_in.f90:284-288`).
    let ctx_records_only = MesaPhotoContext {
        history: ctx.history.clone(),
        filenames: ctx.filenames.clone(),
        most_recent_photo_name: ctx.most_recent_photo_name.clone(),
        other_photo_records: vec![b"hook_state_v1".to_vec()],
        ..MesaPhotoContext::default()
    };
    let records_only_bytes =
        MesaStarPhoto::from_model(&model, &ctx_records_only)
            .unwrap()
            .encode()
            .unwrap();
    let records_only_path = dir.join("restart_photo_records_only");
    std::fs::write(&records_only_path, &records_only_bytes).unwrap();
    let rec_err = read_star_photo(
        ctrl.clone(),
        StarJobControls::default(),
        "restart_photo",
        &records_only_path,
        None,
    )
    .expect_err(
        "default extras must reject other_photo_records inside read_star_photo",
    );
    assert!(
        rec_err.to_string().contains("other_photo_read"),
        "{rec_err}"
    );

    // Non-default xtra/extra_info with empty other_photo_records must also fail
    // inside `read_star_photo` under DefaultStarExtras and succeed under
    // `read_star_photo_with_extras` with supports_photo_xtra.
    let mut ctx_xtra_only = ctx;
    ctx_xtra_only.xtra[3] = 3.5;
    ctx_xtra_only.other_photo_records = Vec::new();
    let xtra_only_bytes = MesaStarPhoto::from_model(&model, &ctx_xtra_only)
        .unwrap()
        .encode()
        .unwrap();
    let xtra_only_path = dir.join("restart_photo_xtra_only");
    std::fs::write(&xtra_only_path, &xtra_only_bytes).unwrap();

    let xtra_err = read_star_photo(
        ctrl.clone(),
        StarJobControls::default(),
        "restart_photo",
        &xtra_only_path,
        None,
    )
    .expect_err(
        "default extras must reject non-default xtra in read_star_photo",
    );
    assert!(xtra_err.to_string().contains("supports_photo_xtra"));

    let mut extras_xtra = RecordingPhotoReadExtras::default();
    let (mut m_xtra_ok, ctx_xtra_2) = read_star_photo_with_extras(
        ctrl,
        StarJobControls::default(),
        "restart_photo",
        &xtra_only_path,
        None,
        &mut extras_xtra,
    )
    .expect(
        "supports_photo_xtra accepts non-default xtra in read_star_photo_with_extras",
    );
    m_xtra_ok.aux.restart_photo = Some(ctx_xtra_2);
    spyres_star::init::restart::finish_restart(
        &mut m_xtra_ok,
        &mut extras_xtra,
    )
    .expect("finish_restart preserves model");

    std::fs::remove_file(&records_only_path).unwrap();
    std::fs::remove_file(&xtra_only_path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

static PHOTO_LOAD_SEQ: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

struct PhotoLoadCaseDir {
    path: PathBuf,
}

impl PhotoLoadCaseDir {
    fn from_fixture(
        tag: &str,
        photo_fixture: &str,
        staged_photo_name: &str,
        star_job_extra: &str,
        controls_extra: &str,
    ) -> (Self, spyres_star::InlistBundle) {
        let src = fixture(photo_fixture);
        let bytes = std::fs::read(&src).expect("read fixture bytes");
        let z = MesaStarPhoto::decode(&bytes)
            .expect("decode photo fixture")
            .initial_z;
        Self::from_fixture_with_zbase(
            tag,
            photo_fixture,
            staged_photo_name,
            z,
            star_job_extra,
            controls_extra,
        )
    }

    fn from_fixture_with_zbase(
        tag: &str,
        photo_fixture: &str,
        staged_photo_name: &str,
        zbase: f64,
        star_job_extra: &str,
        controls_extra: &str,
    ) -> (Self, spyres_star::InlistBundle) {
        let seq =
            PHOTO_LOAD_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("spyres_1784_{tag}_{}_{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp photo load dir");

        let src = fixture(photo_fixture);
        let bytes = std::fs::read(&src).expect("read fixture bytes");
        std::fs::write(dir.join(staged_photo_name), &bytes)
            .expect("stage photo file");

        let inlist = format!(
            "&star_job\n{star_job_extra}\n/\n\n&kap\n   Zbase = {zbase}\n/\n\n&controls\n{controls_extra}\n/\n"
        );
        std::fs::write(dir.join("inlist"), inlist).expect("write test inlist");
        let bundle =
            spyres_star::InlistBundle::from_file_in_case_dir(&dir, "inlist")
                .expect("parse test inlist");
        (Self { path: dir }, bundle)
    }

    fn zams_default(tag: &str) -> (Self, spyres_star::InlistBundle) {
        let seq =
            PHOTO_LOAD_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("spyres_1784_{tag}_{}_{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp zams dir");
        let inlist = "&star_job\n/\n\n&kap\n   Zbase = 0.02\n/\n\n&controls\n/\n";
        std::fs::write(dir.join("inlist"), inlist).expect("write zams inlist");
        let bundle =
            spyres_star::InlistBundle::from_file_in_case_dir(&dir, "inlist")
                .expect("parse zams inlist");
        (Self { path: dir }, bundle)
    }
}

impl Drop for PhotoLoadCaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Default)]
struct StartupRestartRecorder {
    seen_restart: Option<bool>,
}

impl spyres_star::StarExtras for StartupRestartRecorder {
    fn extras_startup(
        &mut self,
        _m: &mut spyres_star::StarModel,
        r: bool,
    ) -> Result<(), spyres_star::StarError> {
        self.seen_restart = Some(r);
        Ok(())
    }
}

fn load_rsp_bep_saved_photo(
    tag: &str,
    star_job_extra: &str,
    controls_extra: &str,
) -> (PhotoLoadCaseDir, spyres_star::StarModel) {
    let sj = format!(
        "   load_saved_photo = .true.\n   saved_photo_name = 'saved_photo'\n{star_job_extra}"
    );
    let (dir, bundle) = PhotoLoadCaseDir::from_fixture(
        tag,
        "rsp_BEP_x255",
        "saved_photo",
        &sj,
        controls_extra,
    );
    let model = spyres_star::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut spyres_star::DefaultStarExtras,
    )
    .expect("load_saved_photo on rsp_BEP_x255");
    (dir, model)
}

#[test]
fn extras_startup_rsp_load_saved_photo_receives_restart_false() {
    let (_dir, bundle) = PhotoLoadCaseDir::from_fixture(
        "startup_photo",
        "rsp_BEP_x255",
        "saved_photo",
        "   load_saved_photo = .true.\n   saved_photo_name = 'saved_photo'",
        "",
    );
    let mut extras = StartupRestartRecorder::default();
    let _model =
        spyres_star::init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("load_saved_photo on RSP photo");
    assert_eq!(extras.seen_restart, Some(false));
}

#[test]
fn extras_startup_rsp_restart_photo_receives_restart_true() {
    let (_dir, bundle) = PhotoLoadCaseDir::from_fixture(
        "startup_restart",
        "rsp_BEP_x255",
        "restart_photo",
        "",
        "",
    );
    let mut extras = StartupRestartRecorder::default();
    let _model =
        spyres_star::init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("restart_photo on RSP photo");
    assert_eq!(extras.seen_restart, Some(true));
}

#[test]
fn rsp_photo_load_saved_photo_keeps_doing_first_model_of_run_false() {
    let (_dir, model) = load_rsp_bep_saved_photo("first_model_run", "", "");
    assert!(!model.doing_first_model_of_run);
}

#[test]
fn rsp_photo_load_saved_photo_sets_doing_first_model_after_restart_true() {
    let (_dir, model) = load_rsp_bep_saved_photo("first_after_restart", "", "");
    assert!(model.doing_first_model_after_restart);
}

#[test]
fn rsp_photo_load_saved_photo_preserves_rsp_flag_true() {
    let (_dir, model) = load_rsp_bep_saved_photo("preserves_rsp", "", "");
    assert!(model.controls.rsp_flag);
}

#[test]
fn rsp_photo_load_saved_photo_preserves_rsp_time_sec() {
    let (_dir, model) = load_rsp_bep_saved_photo("rsp_time_keep", "", "");
    assert_eq!(model.aux.rsp.time_sec.to_bits(), model.time_sec.to_bits());
}

#[test]
fn rsp_photo_load_saved_photo_set_initial_age_updates_rsp_time_sec() {
    let (_dir, model) = load_rsp_bep_saved_photo(
        "rsp_time_age",
        "   set_initial_age = .true.\n   initial_age = 1.25d0",
        "",
    );
    assert_eq!(
        model.aux.rsp.time_sec.to_bits(),
        (1.25_f64 * spyres_const::SECYER).to_bits()
    );
}

#[test]
fn rsp_photo_load_saved_photo_new_rsp_flag_false_clears_rsp_flag() {
    let (_dir, model) = load_rsp_bep_saved_photo(
        "rsp_to_non_rsp",
        "   change_initial_rsp_flag = .true.\n   new_rsp_flag = .false.",
        "",
    );
    assert!(!model.controls.rsp_flag);
}

#[test]
fn rsp_photo_load_saved_photo_new_rsp_flag_false_installs_lum_layout() {
    let (_dir, model) = load_rsp_bep_saved_photo(
        "rsp_lum_layout",
        "   change_initial_rsp_flag = .true.\n   new_rsp_flag = .false.",
        "",
    );
    assert_eq!(model.xh[model.layout.i_lum].to_bits(), model.lum[0].to_bits());
}

#[test]
fn rsp_photo_load_saved_photo_new_rsp2_flag_true_sets_rsp2_flag() {
    let (_dir, model) = load_rsp_bep_saved_photo(
        "rsp_to_rsp2",
        "   change_initial_rsp2_flag = .true.\n   new_rsp2_flag = .true.",
        "   alt_scale_height_flag = .false.\n   RSP2_remesh_when_load = .false.",
    );
    assert!(model.controls.rsp2_flag);
}

#[test]
fn rsp_photo_load_saved_photo_new_rsp2_flag_true_clears_rsp_flag() {
    let (_dir, model) = load_rsp_bep_saved_photo(
        "rsp_to_rsp2_off",
        "   change_initial_rsp2_flag = .true.\n   new_rsp2_flag = .true.",
        "   alt_scale_height_flag = .false.\n   RSP2_remesh_when_load = .false.",
    );
    assert!(!model.controls.rsp_flag);
}

#[test]
fn non_rsp_photo_load_saved_photo_new_rsp_flag_true_sets_rsp_flag() {
    let (_dir, bundle) = PhotoLoadCaseDir::from_fixture(
        "non_rsp_to_rsp",
        "irradiated_planet_x084",
        "saved_photo",
        "   load_saved_photo = .true.\n   saved_photo_name = 'saved_photo'\n   change_initial_rsp_flag = .true.\n   new_rsp_flag = .true.",
        "",
    );
    let model = spyres_star::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut spyres_star::DefaultStarExtras,
    )
    .expect("load_saved_photo non-RSP turning rsp_flag on");
    assert!(model.controls.rsp_flag);
}

#[test]
fn rsp_photo_load_saved_photo_profile_starting_model_writes_profile() {
    let (dir, mut model) = load_rsp_bep_saved_photo(
        "prof_start_photo",
        "   profile_starting_model = .true.",
        "   write_profiles_flag = .true.",
    );
    let _writer =
        spyres_star::StarLogsOptions::from_target(&dir.path, true, true, true)
            .build_writer_with_extras(
                &mut model,
                &dir.path,
                None,
                &spyres_star::DefaultStarExtras,
            )
            .expect("build_writer_with_extras on load_saved_photo");
    assert!(dir.path.join("LOGS/profile1.data").is_file());
}

#[test]
fn rsp_photo_restart_profile_starting_model_skips_profile() {
    let (dir, bundle) = PhotoLoadCaseDir::from_fixture(
        "prof_start_restart",
        "rsp_BEP_x255",
        "restart_photo",
        "   profile_starting_model = .true.",
        "   write_profiles_flag = .true.",
    );
    let mut model = spyres_star::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut spyres_star::DefaultStarExtras,
    )
    .expect("restart_photo init");
    let _writer =
        spyres_star::StarLogsOptions::from_target(&dir.path, true, true, true)
            .build_writer_with_extras(
                &mut model,
                &dir.path,
                None,
                &spyres_star::DefaultStarExtras,
            )
            .expect("build_writer_with_extras on restart");
    assert!(!dir.path.join("LOGS/profile1.data").exists());
}

#[test]
fn rsp_photo_load_saved_photo_save_model_number_writes_initial_mod() {
    let (dir, mut model) = load_rsp_bep_saved_photo(
        "save_init_mod",
        "   save_model_number = 7255",
        "",
    );
    let _writer =
        spyres_star::StarLogsOptions::from_target(&dir.path, true, true, false)
            .build_writer_with_extras(
                &mut model,
                &dir.path,
                None,
                &spyres_star::DefaultStarExtras,
            )
            .expect("build_writer_with_extras with save_model_number");
    assert!(dir.path.join("initial.mod").is_file());
}

#[test]
fn zams_model_init_keeps_doing_first_model_of_run_true() {
    let (_dir, bundle) = PhotoLoadCaseDir::zams_default("zams_first");
    let model = spyres_star::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut spyres_star::DefaultStarExtras,
    )
    .expect("ZAMS init");
    assert!(model.doing_first_model_of_run);
}

#[test]
fn zams_model_init_sets_doing_first_model_after_restart_false() {
    let (_dir, bundle) = PhotoLoadCaseDir::zams_default("zams_after");
    let model = spyres_star::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut spyres_star::DefaultStarExtras,
    )
    .expect("ZAMS init");
    assert!(!model.doing_first_model_after_restart);
}

const RSP_PHOTO_LOAD_ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/rsp_photo_load/mesa_26_4_1_rsp_photo_load.tsv"
));

type OracleVectors = (Vec<(String, i64)>, Vec<(String, String)>);

fn expected_rsp_photo_load_oracle(case_id: &str) -> OracleVectors {
    let mut ints = Vec::new();
    let mut vals = Vec::new();
    for raw in RSP_PHOTO_LOAD_ORACLE_TSV.lines() {
        if raw.is_empty()
            || raw.starts_with('#')
            || raw.starts_with("case_id")
        {
            continue;
        }
        let cols: Vec<&str> = raw.split('\t').collect();
        assert!(cols.len() >= 6, "malformed oracle row: {raw}");
        if cols[0] != case_id {
            continue;
        }
        let field = cols[2].to_string();
        match cols[3] {
            "int" => {
                let v = cols[5]
                    .trim()
                    .parse::<i64>()
                    .unwrap_or_else(|e| panic!("bad int in {raw}: {e}"));
                ints.push((field, v));
            }
            "val" => {
                vals.push((field, cols[4].trim().to_string()));
            }
            other => panic!("unknown oracle part '{other}' in {raw}"),
        }
    }
    assert!(!ints.is_empty(), "missing oracle ints for {case_id}");
    assert!(!vals.is_empty(), "missing oracle vals for {case_id}");
    (ints, vals)
}

fn hex_f64(val: f64) -> String {
    format!("{:016X}", val.to_bits())
}

fn push_rsp_photo_snapshot(
    prefix: &str,
    model: &spyres_star::StarModel,
    vals: &mut Vec<(String, String)>,
) {
    vals.push((format!("{prefix}time"), hex_f64(model.time_sec)));
    vals.push((format!("{prefix}star_age"), hex_f64(model.star_age)));
    vals.push((format!("{prefix}r(1)"), hex_f64(model.r[0])));
    vals.push((format!("{prefix}v(1)"), hex_f64(model.v[0])));
    vals.push((format!("{prefix}L(1)"), hex_f64(model.lum[0])));
    if model.controls.rsp_flag && model.nz >= 75 {
        vals.push((
            format!("{prefix}RSP_Et(75)"),
            hex_f64(model.aux.rsp.et_rsp[74]),
        ));
        let max_et = model.aux.rsp.et_rsp[..model.nz]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        vals.push((format!("{prefix}max_RSP_Et"), hex_f64(max_et)));
    }
}

fn run_rsp_photo_load_oracle_case(
    tag: &str,
    star_job_extra: &str,
    take_step: bool,
) -> OracleVectors {
    spyres_math::with_numerics_mode(spyres_math::NumericsMode::Strict, || {
        let sj = format!(
            "   show_log_description_at_start = .false.\n\
                warn_run_star_extras = .false.\n\
                load_saved_photo = .true.\n\
                saved_photo_name = 'saved_photo'\n{star_job_extra}"
        );
        let ctrls = "   photo_interval = 100000\n   profile_interval = 100000\n   history_interval = 100000\n   terminal_interval = 100000";
        let (_dir, bundle) = PhotoLoadCaseDir::from_fixture_with_zbase(
            tag,
            "rsp_BEP_x255",
            "saved_photo",
            0.01,
            &sj,
            ctrls,
        );
        let mut recorder = StartupRestartRecorder::default();
        let mut model = spyres_star::init_or_update_model_from_bundle(
            &bundle,
            None,
            &mut recorder,
        )
        .expect("init_or_update_model_from_bundle");
        let seen_restart = recorder
            .seen_restart
            .expect("extras_startup must be invoked");

        let mut ints = vec![
            (String::from("extras_startup_restart"), i64::from(seen_restart)),
            (
                String::from("doing_first_model_of_run"),
                i64::from(model.doing_first_model_of_run),
            ),
            (
                String::from("doing_first_model_after_restart"),
                i64::from(model.doing_first_model_after_restart),
            ),
            (String::from("rsp_flag"), i64::from(model.controls.rsp_flag)),
            (
                String::from("model_number"),
                i64::try_from(model.model_number).expect("model_number"),
            ),
        ];
        let mut vals = Vec::new();
        push_rsp_photo_snapshot("", &model, &mut vals);

        if take_step {
            spyres_star::run_inlist_stage(
                &mut model,
                &bundle,
                &mut spyres_star::DefaultStarExtras,
                Some(1),
            )
            .expect("run_inlist_stage step 1");
            ints.push((
                String::from("post_doing_first_model_after_restart"),
                i64::from(model.doing_first_model_after_restart),
            ));
            ints.push((
                String::from("post_model_number"),
                i64::try_from(model.model_number).expect("post_model_number"),
            ));
            push_rsp_photo_snapshot("post_", &model, &mut vals);
        }

        (ints, vals)
    })
}

fn cached_rsp_photo_load_default() -> &'static OracleVectors {
    static CACHE: std::sync::OnceLock<OracleVectors> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| run_rsp_photo_load_oracle_case("ora_step", "", true))
}

fn cached_rsp_photo_load_flag_off() -> &'static OracleVectors {
    static CACHE: std::sync::OnceLock<OracleVectors> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        run_rsp_photo_load_oracle_case(
            "ora_off",
            "   change_initial_rsp_flag = .true.\n   new_rsp_flag = .false.",
            false,
        )
    })
}

fn cached_rsp_photo_load_set_age() -> &'static OracleVectors {
    static CACHE: std::sync::OnceLock<OracleVectors> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        run_rsp_photo_load_oracle_case(
            "ora_age",
            "   set_initial_age = .true.\n   initial_age = 1.25",
            true,
        )
    })
}

#[test]
fn rsp_photo_load_default_flags_match_mesa_oracle() {
    let (exp_ints, _) = expected_rsp_photo_load_oracle("rsp_load_step");
    let (act_ints, _) = cached_rsp_photo_load_default();
    assert_eq!(act_ints, &exp_ints);
}

#[test]
fn rsp_photo_load_default_state_matches_mesa_0ulp() {
    let (_, exp_vals) = expected_rsp_photo_load_oracle("rsp_load_step");
    let (_, act_vals) = cached_rsp_photo_load_default();
    assert_eq!(act_vals, &exp_vals);
}

#[test]
fn rsp_photo_load_flag_off_flags_match_mesa_oracle() {
    let (exp_ints, _) = expected_rsp_photo_load_oracle("rsp_load_flag_off");
    let (act_ints, _) = cached_rsp_photo_load_flag_off();
    assert_eq!(act_ints, &exp_ints);
}

#[test]
fn rsp_photo_load_flag_off_state_matches_mesa_0ulp() {
    let (_, exp_vals) = expected_rsp_photo_load_oracle("rsp_load_flag_off");
    let (_, act_vals) = cached_rsp_photo_load_flag_off();
    assert_eq!(act_vals, &exp_vals);
}

#[test]
fn rsp_photo_load_set_age_flags_match_mesa_oracle() {
    let (exp_ints, _) = expected_rsp_photo_load_oracle("rsp_load_set_age");
    let (act_ints, _) = cached_rsp_photo_load_set_age();
    assert_eq!(act_ints, &exp_ints);
}

#[test]
fn rsp_photo_load_set_age_state_matches_mesa_0ulp() {
    let (_, exp_vals) = expected_rsp_photo_load_oracle("rsp_load_set_age");
    let (_, act_vals) = cached_rsp_photo_load_set_age();
    assert_eq!(act_vals, &exp_vals);
}

#[test]
fn rsp_photo_load_oracle_tsv_consumes_every_row() {
    let total_rows = RSP_PHOTO_LOAD_ORACLE_TSV
        .lines()
        .filter(|raw| {
            !raw.is_empty()
                && !raw.starts_with('#')
                && !raw.starts_with("case_id")
        })
        .count();
    let consumed_rows: usize =
        ["rsp_load_step", "rsp_load_flag_off", "rsp_load_set_age"]
            .into_iter()
            .map(|case_id| {
                let (ints, vals) = expected_rsp_photo_load_oracle(case_id);
                ints.len() + vals.len()
            })
            .sum();
    assert_eq!(
        consumed_rows, total_rows,
        "every oracle row must be consumed"
    );
}

#[test]
fn read_star_photo_applies_force_factors_and_revised_max_yr_dt() {
    let (model, ctx) = read(&fixture("irradiated_planet_x084"));
    let mut base = MesaStarPhoto::from_model(&model, &ctx).unwrap();
    base.force_factors = [0.0, 1.35, 1.45];
    base.using_revised_max_yr_dt = true;
    base.revised_max_yr_dt = 123.0;
    base.astero_using_revised_max_yr_dt = false;
    base.astero_revised_max_yr_dt = 0.0;

    let dir = std::env::temp_dir()
        .join(format!("spyres_photo_ctrl_writes_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path1 = dir.join("photo_revised");
    std::fs::write(&path1, base.encode().unwrap()).unwrap();
    let (m1, _) = read_star_photo(
        StarControls {
            zbase: model.controls.initial_z,
            max_years_for_timestep: 10.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
        "photo_revised",
        &path1,
        None,
    )
    .unwrap();
    assert_eq!(m1.controls.misc.tsurf_factor.to_bits(), 1.35_f64.to_bits());
    assert_eq!(m1.controls.opacity_factor.to_bits(), 1.45_f64.to_bits());
    assert_eq!(
        m1.controls.max_years_for_timestep.to_bits(),
        123.0_f64.to_bits()
    );
    let sites1: Vec<&str> = m1
        .controls
        .write_log()
        .events()
        .iter()
        .filter_map(|ev| ev.site_id.as_deref())
        .collect();
    assert!(sites1.contains(&"photo_in:force_tsurf_factor:l101"));
    assert!(sites1.contains(&"photo_in:force_opacity_factor:l107"));
    assert!(sites1.contains(&"photo_in:revised_max_yr_dt"));

    base.using_revised_max_yr_dt = false;
    base.astero_using_revised_max_yr_dt = true;
    base.astero_revised_max_yr_dt = 456.0;
    let path2 = dir.join("photo_astero_revised");
    std::fs::write(&path2, base.encode().unwrap()).unwrap();
    let (m2, _) = read_star_photo(
        StarControls {
            zbase: model.controls.initial_z,
            max_years_for_timestep: 10.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
        "photo_astero_revised",
        &path2,
        None,
    )
    .unwrap();
    assert_eq!(
        m2.controls.max_years_for_timestep.to_bits(),
        456.0_f64.to_bits()
    );
    assert!(m2
        .controls
        .write_log()
        .events()
        .iter()
        .any(|ev| ev.site_id.as_deref()
            == Some("photo_in:astero_revised_max_yr_dt")));

    std::fs::remove_file(&path1).unwrap();
    std::fs::remove_file(&path2).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}
