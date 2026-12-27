// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_mix_envelope` (`T_mix_limit`, `star/private/mix_info.f90:1344-1384`;
//! [`MixTable::mix_envelope`]) on small tables whose answer follows from
//! the routine's three loops by hand.

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass::{self, Convective as C, None as N};

/// A table of cell temperatures `t` (K), surface first, with the face
/// classes and `cdc`, `D_mix` = `10 cdc` and `conv_vel` = `100 cdc`.
fn table(t: &[f64], class: &[MixClass], cdc: &[f64]) -> MixTable {
    MixTable {
        ln_t: t.iter().map(|&x| Exact::ln(x)).collect(),
        dq: vec![0.1; t.len()],
        class: class.to_vec(),
        cdc: cdc.to_vec(),
        d: cdc.iter().map(|c| 10.0 * c).collect(),
        conv_vel: cdc.iter().map(|c| 100.0 * c).collect(),
        ..MixTable::default()
    }
}

#[test]
fn a_limit_of_zero_or_below_changes_nothing() {
    let t0 = table(&[1e3, 2e4, 1e5], &[C, N, N], &[1.0, 2.0, 3.0]);
    for limit in [0.0, -1.0] {
        let mut t = t0.clone();
        t.mix_envelope::<Exact>(limit);
        assert_eq!(t, t0);
    }
}

#[test]
fn the_innermost_convective_face_above_the_limit_mixes_to_the_surface_with_the_largest_cdc(
) {
    // T reaches 1e4 at cell 3 (j = 3); the innermost convective face at
    // or above it is 2 (i = 2); the largest cdc in 0..=2 is face 1's.
    let mut t = table(
        &[3e3, 5e3, 8e3, 2e4, 5e4],
        &[N, C, C, N, C],
        &[1.0, 7.0, 4.0, 9.0, 11.0],
    );
    t.mix_envelope::<Exact>(1e4);
    assert_eq!(t.class, [C, C, C, N, C]);
    assert_eq!(t.cdc, [7.0, 7.0, 7.0, 9.0, 11.0]);
    assert_eq!(t.d, [70.0, 70.0, 70.0, 90.0, 110.0]);
    assert_eq!(t.conv_vel, [700.0, 700.0, 700.0, 900.0, 1100.0]);
}

#[test]
fn the_first_face_wins_a_tie_of_cdc() {
    let mut t = table(&[3e3, 5e3, 2e4], &[C, C, N], &[5.0, 5.0, 1.0]);
    t.conv_vel[1] = -1.0;
    t.mix_envelope::<Exact>(1e4);
    // Face 0 is the first maximum (maxloc), so its conv_vel is kept.
    assert_eq!(t.conv_vel[..2], [500.0, 500.0]);
}

#[test]
fn no_convective_face_above_the_limit_changes_nothing() {
    let t0 = table(&[3e3, 5e3, 2e4, 5e4], &[N, N, N, C], &[1.0, 2.0, 3.0, 4.0]);
    let mut t = t0.clone();
    t.mix_envelope::<Exact>(1e4);
    assert_eq!(t, t0);
}

#[test]
fn a_star_cooler_than_the_limit_everywhere_searches_from_the_centre() {
    // No cell reaches 1e6: j is the centre, and the innermost convective
    // face is the centre's.
    let mut t = table(&[3e3, 5e3, 8e3], &[N, N, C], &[1.0, 2.0, 3.0]);
    t.mix_envelope::<Exact>(1e6);
    assert_eq!(t.class, [C, C, C]);
    assert_eq!(t.cdc, [3.0, 3.0, 3.0]);
}
