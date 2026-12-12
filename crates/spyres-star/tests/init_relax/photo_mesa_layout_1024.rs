// SPDX-License-Identifier: GPL-3.0-or-later
//! Layout check of [`MesaStarPhoto`] against star photos MESA 26.4.1 wrote
//! (`output_star_photo`, `star/private/photo_out.f90:31-176`, and the RSP
//! block of `rsp_photo_out`, `star/private/rsp_def.f90:365-394`). #1024.
//!
//! Each fixture in `tests/data/mesa_26_4_1_photos/` is decoded field by field,
//! re-encoded, and compared byte for byte with the original, so every record
//! length, item type, part number and character length is pinned to what
//! `gfortran` wrote. The decoded values checked below are read directly from
//! the fixture bytes by an independent decoder and agree with the run's own
//! history (model number, zone count, network).

use spyres_star::io::photo_mesa::{MesaStarPhoto, FLAG_RSP};

const IRRADIATED_PLANET_X084: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/mesa_26_4_1_photos/irradiated_planet_x084"
));
const RSP_BEP_X255: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/mesa_26_4_1_photos/rsp_BEP_x255"
));

#[test]
fn mesa_star_photo_decodes_and_reencodes_byte_for_byte() {
    let p = MesaStarPhoto::decode(IRRADIATED_PLANET_X084).unwrap();
    assert_eq!(p.model_number, 84);
    assert_eq!(p.nz, 441);
    assert_eq!(p.species, 8);
    assert_eq!(p.nvar_hydro, 4);
    assert_eq!(p.net_name, "basic.net");
    assert_eq!(p.most_recent_photo_name, "photos/x084");
    assert_eq!(p.number_of_history_columns, 64);
    assert_eq!(p.history_names[0], "model_number");
    assert_eq!(p.history_names[63], "num_iters");
    assert!(p.rsp.is_none());
    assert_eq!(p.other_photo_records.len(), 0);
    assert_eq!(p.encode().unwrap(), IRRADIATED_PLANET_X084);
}

#[test]
fn mesa_rsp_star_photo_decodes_rsp_block_and_reencodes_byte_for_byte() {
    let p = MesaStarPhoto::decode(RSP_BEP_X255).unwrap();
    assert!(p.flags[FLAG_RSP]);
    assert_eq!(p.model_number, 7255);
    assert_eq!(p.nz, 150);
    assert_eq!(p.species, 10);
    assert_eq!(p.net_name, "o18_and_ne22.net");
    let rsp = p.rsp.as_ref().unwrap();
    assert_eq!(rsp.nzn, 150);
    assert_eq!(rsp.face_arrays[0].len(), 151);
    assert_eq!(p.encode().unwrap(), RSP_BEP_X255);
}

#[test]
fn mesa_star_photo_decode_rejects_truncation_and_wrong_version() {
    let n = IRRADIATED_PLANET_X084.len();
    assert!(MesaStarPhoto::decode(&IRRADIATED_PLANET_X084[..n - 4]).is_err());
    let mut bad = IRRADIATED_PLANET_X084.to_vec();
    bad[4] = 16;
    assert!(MesaStarPhoto::decode(&bad).is_err());
}

/// Every `history_column_spec` code below the first offset in MESA's photos
/// is the `star_history_def` id of the column it names, and every
/// `set_var_info` index agrees with the photo's flags
/// (`star/private/history_specs.f90:30-66`, `star/private/alloc.f90:
/// 2301-2437`).
#[test]
fn history_spec_codes_and_var_indices_match_mesa_photos() {
    use spyres_star::io::history::specs::HistoryColumnSpec;
    use spyres_star::io::photo_mesa_build::{
        history_spec_code, mesa_var_indices,
    };
    use spyres_star::io::star_history_def::{
        history_column_names_init, HISTORY_COLUMNS,
    };
    let reg = history_column_names_init().unwrap();
    for bytes in [IRRADIATED_PLANET_X084, RSP_BEP_X255] {
        let p = MesaStarPhoto::decode(bytes).unwrap();
        let spec = p.history_column_spec.as_ref().unwrap();
        let mut checked = 0;
        for (code, name) in spec.iter().zip(&p.history_names) {
            let Some(&(_, sname)) =
                HISTORY_COLUMNS.iter().find(|(_, n)| *n == name.as_str())
            else {
                continue;
            };
            let ours =
                history_spec_code(&HistoryColumnSpec::Scalar(sname), &reg);
            assert_eq!(ours, Some(*code), "history column {name}");
            checked += 1;
        }
        assert!(checked > 40, "only {checked} scalar columns checked");
        let f = p.flags;
        let (idx, nvar) =
            mesa_var_indices(f[0], f[1], f[5], f[4], f[3], f[6], f[7]);
        assert_eq!(idx, p.var_indices);
        assert_eq!(nvar, p.nvar_hydro);
    }
}
