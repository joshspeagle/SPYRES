// SPDX-License-Identifier: GPL-3.0-or-later
//! `read_star_photo` (`star/private/photo_in.f90:31-319`) on a star photo
//! MESA 26.4.1 wrote, and the write-read round trip of the MESA layout
//! (`output_star_photo`, `star/private/photo_out.f90:31-176`). #1024.

use std::path::PathBuf;

use spyres_star::io::photo_mesa::MesaStarPhoto;
use spyres_star::io::photo_mesa_build::MesaPhotoContext;
use spyres_star::io::photo_mesa_in::read_star_photo;
use spyres_star::{StarControls, StarJobControls};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_photos")
        .join(name)
}

fn read(path: &std::path::Path) -> (spyres_star::StarModel, MesaPhotoContext) {
    read_star_photo(
        StarControls::default(),
        StarJobControls::default(),
        "x084",
        path,
        None,
    )
    .expect("read_star_photo")
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every word of MESA's photo that `SPYRES` keeps comes back bit for bit
/// when the star read from it is written again. The words `SPYRES` does not
/// track (the setvars, relax, attempt, retry, redo and finished-step
/// counters, `model_number_for_last_retry_old`, `have_previous_conv_vel`)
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
    for i in [1, 3, 5, 17, 18, 19, 20, 21, 22] {
        assert_eq!(back.counters[i], orig.counters[i], "counter {i}");
    }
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

/// The `RSP` block (`rsp_photo_in`) is not ported to this layout yet and is
/// an explicit error (#1024).
#[test]
fn read_star_photo_refuses_rsp_block() {
    let res = read_star_photo(
        StarControls::default(),
        StarJobControls::default(),
        "x255",
        &fixture("rsp_BEP_x255"),
        None,
    );
    assert!(res.is_err());
}
