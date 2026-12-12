// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rotation/recycled_omega.rs`.

use crate::rotation::recycled_omega::*;

fn seq(n: usize, base: f64) -> Vec<f64> {
    (0..n)
        .map(|k| base + f64::from(u32::try_from(k).expect("k")))
        .collect()
}

/// Two alternating storages through a shrink and a growth of the mesh:
/// a face past the last mesh the incoming storage held reads what an
/// earlier, larger mesh in that same storage left.
#[test]
fn test_alternating_storages_keep_stale_tails_across_shrink_then_growth() {
    let mut st = RecycledOmegaStorage::default();
    let a = seq(10, 100.0);
    let b = seq(8, 200.0);
    let c = seq(6, 300.0);
    let d = seq(9, 400.0);

    // Remesh 1, 10 -> 8: the load storage S keeps `a`; the star gets a
    // fresh storage F of max(10, 8) + 200 faces.
    assert_eq!(
        st.swap_for_remesh(&a, 8),
        IncomingOmegaStorage::FirstAllocation
    );
    assert_eq!(st.active().map(OmegaStorage::capacity), Some(210));
    assert_eq!(st.read(0), None);
    // Remesh 2, 8 -> 6: F keeps `b`; the star gets S back with `a`.
    assert_eq!(st.swap_for_remesh(&b, 6), IncomingOmegaStorage::Reused);
    assert_eq!(st.read(7), Some(a[7]));
    assert_eq!(st.read(9), Some(a[9]));
    assert_eq!(st.read(10), None);
    // Remesh 3, 6 -> 9: S keeps `c` over `a`; the star gets F with `b`.
    assert_eq!(st.swap_for_remesh(&c, 9), IncomingOmegaStorage::Reused);
    assert_eq!(st.read(7), Some(b[7]));
    assert_eq!(st.read(8), None, "F never held more than 8 faces");
    // Remesh 4, 9 -> 12: F keeps `d`; the star gets S, holding `c` up
    // to face 6 and the stale tail of `a` beyond.
    assert_eq!(st.swap_for_remesh(&d, 12), IncomingOmegaStorage::Reused);
    assert_eq!(st.read(5), Some(c[5]));
    assert_eq!(st.read(6), Some(a[6]));
    assert_eq!(st.read(9), Some(a[9]));
    assert_eq!(st.read(10), None);
    assert_eq!(st.spare().map(OmegaStorage::written), Some(9));
}

/// A split/merge remesh reads the star's own storage: past the starting
/// mesh, faces an earlier, larger mesh wrote keep their values, as
/// `do_reallocate` keeps the contents (`star/private/alloc.f90:1771-1785`);
/// faces never written are `None`.
#[test]
fn test_split_merge_reads_star_storage_tail_written_by_larger_mesh() {
    let mut st = RecycledOmegaStorage::default();
    let big = seq(10, 10.0);
    st.sync_active(&big);
    let small = seq(6, 20.0);
    st.sync_active(&small);
    assert_eq!(st.read(5), Some(small[5]));
    assert_eq!(st.read(8), Some(big[8]));
    assert_eq!(st.read(10), None);
    // Growth past the capacity keeps the contents.
    let huge = seq(250, 30.0);
    st.sync_active(&huge);
    assert_eq!(st.active().map(OmegaStorage::capacity), Some(450));
    assert_eq!(st.read(249), Some(huge[249]));
    assert_eq!(st.read(250), None);
}

/// A remesh to more faces than the recycled storage holds reallocates
/// it (`star/private/alloc.f90:1457-1460`): nothing in it is written.
#[test]
fn test_growth_past_capacity_reallocates_fresh_storage() {
    let mut st = RecycledOmegaStorage::default();
    st.set_spare(Some(OmegaStorage::from_values(seq(5, 1.0))));
    assert_eq!(
        st.swap_for_remesh(&seq(4, 9.0), 6),
        IncomingOmegaStorage::Reallocated
    );
    assert_eq!(st.active().map(OmegaStorage::capacity), Some(206));
    assert_eq!(st.read(0), None);
}

/// After the cut's `load_zams_model` the star's storage is fresh and the
/// recycled one is kept; the storage the load allocated becomes the
/// recycled one at the next remesh, written only up to the loaded `nz`.
#[test]
fn test_fresh_load_marks_star_storage_uninitialised_and_keeps_spare() {
    let mut st = RecycledOmegaStorage::default();
    let pre = seq(12, 50.0);
    st.set_spare(Some(OmegaStorage::from_values(pre.clone())));
    // `prev_mesh_nz = 0` before the load (`remove_shells.f90:1301`).
    st.mark_fresh_load(0, 7);
    assert_eq!(st.active().map(OmegaStorage::written), Some(0));
    assert_eq!(st.active().map(OmegaStorage::capacity), Some(207));
    let loaded = seq(7, 70.0);
    assert_eq!(st.swap_for_remesh(&loaded, 8), IncomingOmegaStorage::Reused);
    assert_eq!(st.read(10), Some(pre[10]));
    let next = seq(8, 80.0);
    assert_eq!(st.swap_for_remesh(&next, 9), IncomingOmegaStorage::Reused);
    assert_eq!(st.read(6), Some(loaded[6]));
    assert_eq!(st.read(7), None, "the load storage's tail is uninitialised");
}

/// Under `zero_when_allocate` a fresh storage holds zeros
/// (`star/private/alloc.f90:1460, 1468`), so the first remesh reads 0 where
/// it would otherwise read uninitialised memory, and a reused storage still
/// keeps the stale tail an earlier mesh left.
#[test]
fn test_zero_when_allocate_zeroes_fresh_storage_but_keeps_reused_tails() {
    let mut st = RecycledOmegaStorage::default();
    st.zero_when_allocate = true;
    let a = seq(10, 100.0);
    assert_eq!(
        st.swap_for_remesh(&a, 8),
        IncomingOmegaStorage::FirstAllocation
    );
    assert_eq!(st.read(0), Some(0.0));
    assert_eq!(st.read(209), Some(0.0));
    let b = seq(8, 200.0);
    assert_eq!(st.swap_for_remesh(&b, 9), IncomingOmegaStorage::Reused);
    // The load storage holds `a` in faces 0..10 and 0 past it.
    assert_eq!(st.read(9), Some(109.0));
    assert_eq!(st.read(10), Some(0.0));
}
