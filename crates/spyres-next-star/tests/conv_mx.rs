// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `conv_mx1_top` ... `conv_mx2_bot` from a mixing table
//! (`find_conv_mx_regions`, `star/private/report.f90:595-648`, over
//! `get_mixing_regions`, `report.f90:1389-1417`).

use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;

/// A table of ten faces with equal `dq = 0.1`, `q` from 1 at the surface,
/// no `cz_bdy_dq` except where given, and the face classes `class`.
fn table(class: &[MixClass]) -> MixTable {
    let nz = class.len();
    let mut t = MixTable {
        class: class.to_vec(),
        dq: vec![0.1; nz],
        cz_bdy_dq: vec![0.0; nz],
        ..MixTable::default()
    };
    let mut q = 1.0;
    for _ in 0..nz {
        t.q.push(q);
        q -= 0.1;
    }
    t
}

#[test]
fn the_largest_and_second_largest_convective_regions_give_their_faces_q() {
    use MixClass::{Convective as C, None as N, Overshoot as O};
    // Surface face, a convective run of 2 (faces 1-2), overshoot, a
    // convective run of 3 (faces 5-7), a gap, then one convective face at
    // the centre, which is no region: MESA closes a region only when the
    // type before it is not no_mixing (`report.f90:1402`).
    let mut t = table(&[N, C, C, O, N, C, C, C, N, C]);
    t.cz_bdy_dq[5] = 0.01;
    let mx = t.conv_mx();
    let q = |k: usize| t.q[k];
    // mx1: faces 5-7 (dq 0.3), top q[5] - 0.01; mx2: faces 1-2 (dq 0.2).
    let want = [q(5) - 0.01, q(7), q(1), q(2)];
    for (g, w) in mx.iter().zip(want) {
        assert_eq!(g.to_bits(), w.to_bits(), "{mx:?} against {want:?}");
    }
}

#[test]
fn without_a_convective_region_every_column_is_zero() {
    use MixClass::{None as N, Overshoot as O};
    let t = table(&[N, O, O, N, N, N, N, N, N, N]);
    assert_eq!(t.conv_mx(), [0.0; 4]);
}

#[test]
fn a_change_of_type_at_the_innermost_face_keeps_it_in_the_last_region() {
    use MixClass::{Convective as C, None as N, Overshoot as O};
    // MESA ends the last region at the innermost face even when that
    // face's type differs (`report.f90:1405-1409`).
    let t = table(&[N, N, N, N, N, N, C, C, C, O]);
    let mx = t.conv_mx();
    assert_eq!(mx[0].to_bits(), t.q[6].to_bits());
    assert_eq!(mx[1].to_bits(), t.q[9].to_bits());
    assert_eq!([mx[2], mx[3]], [0.0, 0.0]);
}
