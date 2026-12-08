//! Unit tests covering upstream-ported public helpers (`winding_number` and
//! `eosdt_relative_data_path`) retained for Phase B verification.

use crate::blend::winding_number;
use crate::tables_4d::spline::{
    check_xeos_interpolation_data, EosDtTableKind, EosDtVertex,
};
use crate::tables_4d::table_set::{
    eosdt_relative_data_path, eosdt_table_stem_with_controls,
    get_eosdt_table_filenames, DtXzInfo,
};

#[test]
fn test_winding_number_matches_mesa_eos_blend() {
    let ccw_square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    assert_eq!(winding_number(&ccw_square), 4);

    let cw_square = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
    assert_eq!(winding_number(&cw_square), -4);

    let outside = [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]];
    assert_eq!(winding_number(&outside), 0);
}

#[test]
fn test_eosdt_relative_data_path_matches_mesa_filenames() {
    let opal_xz = DtXzInfo::opal_scvh();
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::OpalScvh, &opal_xz, 4, 2),
        "eosDT_data/mesa-eosDT_02z60x.data"
    );

    let free_xz = DtXzInfo::free_eos();
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::FreeEos, &free_xz, 1, 2),
        "eosFreeEOS_data/mesa-FreeEOS_02z00x.data"
    );
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::FreeEos, &free_xz, 1, 13),
        "eosFreeEOS_data/mesa-FreeEOS_80z00x_CO.data"
    );

    let custom_suffixes = vec![String::from("_ALT"); free_xz.zs.len()];
    assert_eq!(
        eosdt_table_stem_with_controls(
            EosDtTableKind::FreeEos,
            &free_xz,
            1,
            2,
            "custom",
            &custom_suffixes,
        ),
        "custom-FreeEOS_02z00x_ALT"
    );
    let (fname, cache, temp_cache) = get_eosdt_table_filenames(
        EosDtTableKind::FreeEos,
        &free_xz,
        1,
        13,
        "mesa",
        &[],
        "/data",
        "/cache",
        "/tmp_cache",
    );
    assert_eq!(fname, "/data/eosFreeEOS_data/mesa-FreeEOS_80z00x_CO.data");
    assert_eq!(cache, "/cache/mesa-FreeEOS_80z00x_CO.bin");
    assert_eq!(temp_cache, "/tmp_cache/mesa-FreeEOS_80z00x_CO.bin");
}

#[test]
fn test_check_xeos_interpolation_data_zeroes_non_finite_entries() {
    let mut vert = EosDtVertex::default();
    vert.coeffs[0] = 3.25;
    vert.coeffs[1] = f64::NAN;
    vert.coeffs[2] = f64::INFINITY;
    vert.coeffs[3] = f64::NEG_INFINITY;
    let mut verts = vec![vert];
    check_xeos_interpolation_data(&mut verts);
    assert_eq!(verts[0].coeffs[0], 3.25);
    assert_eq!(verts[0].coeffs[1], 0.0);
    assert_eq!(verts[0].coeffs[2], 0.0);
    assert_eq!(verts[0].coeffs[3], 0.0);
}
