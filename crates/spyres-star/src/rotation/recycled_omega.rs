// SPDX-License-Identifier: GPL-3.0-or-later
//! The `omega` storage that upstream's remesh recycles (`#796`, deferred
//! issue #796).
//!
//! `remesh` sets `s% nz = nz_new` and then swaps the star's arrays with
//! those held in `other_star_info`: `prv = s` keeps the current pointers and
//! `resize_star_info_arrays(s, c)` hands the star the arrays `prv` held
//! before (`star/private/adjust_mesh.f90:302-319`). The two storages
//! alternate. Each keeps its contents up to its allocated capacity, so after
//! a swap the faces past the current `nz` still hold what an earlier, larger
//! mesh left there. `adjust1_omega` reads `s% omega(k)` in the tidal `i_rot`
//! blend before it sets it (`star/private/mesh_adjust.f90:2101-2103`,
//! `star/private/hydro_rotation.f90:317-336`).
//!
//! Capacity follows `star_info_arrays` (`star/private/alloc.f90:486-497`):
//! a storage is allocated with `max(prev_mesh_nz, nz) + nz_alloc_extra`
//! faces, and on a swap it is kept when that `max` fits in it
//! (`alloc.f90:1448-1456`) and replaced by a fresh allocation otherwise
//! (`:1457-1460`). The first remesh of a star allocates the second storage
//! fresh (`c` is null, `alloc.f90:492-497`). With `fill_arrays_with_NaNs`
//! and `zero_when_allocate` off (their defaults,
//! `star/defaults/controls.defaults:11574, 11584`) a fresh allocation holds
//! uninitialised memory; under `zero_when_allocate` it is zeroed, as is the
//! tail a reallocation adds (`alloc.f90:1457-1460, 1782-1789`).
//! `fill_arrays_with_NaNs` is supported only at `.false.`. Every write to a
//! storage is a prefix `omega(1:nz)`, so the faces ever written are the
//! prefix up to the largest `nz` it has held.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// `nz_alloc_extra` (`star_data/public/star_data_def.inc:6`).
pub const NZ_ALLOC_EXTRA: usize = 200;

/// One of the two alternating `omega` storages, as allocated: `capacity`
/// faces, of which the prefix `0..written` has been written at some point.
/// Only that prefix is held: the unwritten tail has no defined value
/// upstream (#796, #1780), so none is stored for it (#1606).
#[derive(Debug, Clone, PartialEq)]
pub struct OmegaStorage {
    /// The written prefix `0..written`.
    data: Vec<f64>,
    capacity: usize,
}

impl OmegaStorage {
    /// A fresh allocation of `capacity` faces, none written.
    #[must_use]
    pub fn fresh(capacity: usize) -> Self {
        Self {
            data: Vec::new(),
            capacity,
        }
    }

    /// A fresh allocation under `zero_when_allocate`: every face holds 0
    /// (`ptr(:) = 0`, `star/private/alloc.f90:1460, 1468`).
    #[must_use]
    pub fn fresh_zeroed(capacity: usize) -> Self {
        Self {
            data: vec![0.0; capacity],
            capacity,
        }
    }

    fn allocate(capacity: usize, zero_when_allocate: bool) -> Self {
        if zero_when_allocate {
            Self::fresh_zeroed(capacity)
        } else {
            Self::fresh(capacity)
        }
    }

    /// A storage whose faces all hold `values` (capacity `values.len()`).
    #[must_use]
    pub fn from_values(values: Vec<f64>) -> Self {
        let capacity = values.len();
        Self {
            data: values,
            capacity,
        }
    }

    /// A storage of `capacity` faces whose prefix holds `values` and whose
    /// tail was never written.
    #[must_use]
    pub fn with_prefix(capacity: usize, values: &[f64]) -> Self {
        let mut st = Self::fresh(capacity.max(values.len()));
        st.write_prefix(values, false);
        st
    }

    /// Allocated faces (`size(ptr)`).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Faces `0..written` have been written at some point.
    #[must_use]
    pub fn written(&self) -> usize {
        self.data.len()
    }

    /// The value face `k` holds, or `None` if it has never been written.
    #[must_use]
    pub fn get(&self, k: usize) -> Option<f64> {
        self.data.get(k).copied()
    }

    /// Writes `omega(1:nz)` into the storage. A storage too small for it
    /// (`nz` grown without a swap) is reallocated keeping its contents, as
    /// `do_reallocate` does (`star/private/alloc.f90:1771-1785`).
    /// Under `zero_when_allocate` the added tail is zeroed
    /// (`alloc.f90:1786-1789`).
    fn write_prefix(&mut self, omega: &[f64], zero_when_allocate: bool) {
        let n = omega.len();
        if n > self.capacity {
            self.capacity = n + NZ_ALLOC_EXTRA;
            if zero_when_allocate {
                self.data.resize(self.capacity, 0.0);
            }
        }
        if self.data.len() < n {
            // Every face of `0..n` is overwritten just below.
            self.data.resize(n, 0.0);
        }
        self.data[..n].copy_from_slice(omega);
    }
}

/// How the storage a remesh hands the star was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncomingOmegaStorage {
    /// `other_star_info` was not allocated yet: a fresh allocation
    /// (`star/private/alloc.f90:492-497`).
    FirstAllocation,
    /// The recycled storage was too small and was reallocated
    /// (`star/private/alloc.f90:1457-1460`).
    Reallocated,
    /// The recycled storage, with its contents (`alloc.f90:1453-1456`).
    Reused,
}

#[derive(Debug, Default)]
struct UninitializedFillHits {
    first_allocation: AtomicUsize,
    reused_tail: AtomicUsize,
    has_fill: AtomicBool,
    last_fill_bits: AtomicU64,
}

impl Clone for UninitializedFillHits {
    fn clone(&self) -> Self {
        Self {
            first_allocation: AtomicUsize::new(
                self.first_allocation.load(Ordering::Relaxed),
            ),
            reused_tail: AtomicUsize::new(
                self.reused_tail.load(Ordering::Relaxed),
            ),
            has_fill: AtomicBool::new(self.has_fill.load(Ordering::Relaxed)),
            last_fill_bits: AtomicU64::new(
                self.last_fill_bits.load(Ordering::Relaxed),
            ),
        }
    }
}

/// Both `omega` storages of a star.
#[derive(Debug, Clone, Default)]
pub struct RecycledOmegaStorage {
    /// The star's own `s% omega` storage. `None` until the first remesh,
    /// when it is taken to be the one the model load allocated, with
    /// `nz + nz_alloc_extra` faces (`alloc.f90:486-489`).
    active: Option<OmegaStorage>,
    /// The storage `other_star_info` holds, `None` before the first remesh.
    spare: Option<OmegaStorage>,
    /// `s% zero_when_allocate` (`star/private/alloc.f90:1460, 1468,
    /// 1786-1789`), set by the caller from the star's controls.
    pub zero_when_allocate: bool,
    /// Internal fill value supplied for uninitialised `FirstAllocation` and
    /// `Reused` tail reads when a tidal deformation hook is attached
    /// (`#796`); test-only; never set outside tests. Defaults to `0.0` in
    /// strict production runs.
    #[doc(hidden)]
    pub uninitialized_fill: f64,
    fill_hits: UninitializedFillHits,
}

impl RecycledOmegaStorage {
    /// The star's own storage, if modelled yet.
    #[must_use]
    pub fn active(&self) -> Option<&OmegaStorage> {
        self.active.as_ref()
    }

    /// The storage `other_star_info` holds.
    #[must_use]
    pub fn spare(&self) -> Option<&OmegaStorage> {
        self.spare.as_ref()
    }

    /// Sets the storage `other_star_info` holds.
    pub fn set_spare(&mut self, spare: Option<OmegaStorage>) {
        self.spare = spare;
    }

    pub(crate) fn record_uninitialized_fill_hit(
        &self,
        kind: IncomingOmegaStorage,
        fill: f64,
    ) {
        match kind {
            IncomingOmegaStorage::FirstAllocation => {
                self.fill_hits.first_allocation.fetch_add(1, Ordering::Relaxed);
            }
            IncomingOmegaStorage::Reused => {
                self.fill_hits.reused_tail.fetch_add(1, Ordering::Relaxed);
            }
            IncomingOmegaStorage::Reallocated => {}
        }
        self.fill_hits
            .last_fill_bits
            .store(fill.to_bits(), Ordering::Relaxed);
        self.fill_hits.has_fill.store(true, Ordering::Relaxed);
    }

    /// Counts `(first_allocation, reused_tail)` uninitialised tail reads on
    /// the tidal `i_rot` blend path; test-only; never read outside tests.
    #[doc(hidden)]
    #[must_use]
    pub fn uninitialized_fill_hits(&self) -> (usize, usize) {
        (
            self.fill_hits.first_allocation.load(Ordering::Relaxed),
            self.fill_hits.reused_tail.load(Ordering::Relaxed),
        )
    }

    /// Last IEEE-754 bit pattern returned on an uninitialised
    /// `FirstAllocation`/`Reused` read, if any occurred; test-only; never read
    /// outside tests.
    #[doc(hidden)]
    #[must_use]
    pub fn last_uninitialized_fill_bits(&self) -> Option<u64> {
        self.fill_hits
            .has_fill
            .load(Ordering::Relaxed)
            .then(|| self.fill_hits.last_fill_bits.load(Ordering::Relaxed))
    }

    /// The swap of `remesh` (`star/private/adjust_mesh.f90:302-319`) for a
    /// star whose `omega(1:nz_old)` is `omega_old`, remeshed to `nz_new`
    /// faces. `prev_mesh_nz` is `nz_old` (`star/private/evolve.f90:1869`).
    pub fn swap_for_remesh(
        &mut self,
        omega_old: &[f64],
        nz_new: usize,
    ) -> IncomingOmegaStorage {
        let nz_old = omega_old.len();
        let mut active = self
            .active
            .take()
            .unwrap_or_else(|| {
                OmegaStorage::allocate(
                    nz_old + NZ_ALLOC_EXTRA,
                    self.zero_when_allocate,
                )
            });
        active.write_prefix(omega_old, self.zero_when_allocate);
        // `nz = max(s% prev_mesh_nz, s% nz)` (`alloc.f90:488`).
        let need = nz_old.max(nz_new);
        let (incoming, kind) = match self.spare.take() {
            None => (
                OmegaStorage::allocate(
                    need + NZ_ALLOC_EXTRA,
                    self.zero_when_allocate,
                ),
                IncomingOmegaStorage::FirstAllocation,
            ),
            Some(spare) if need <= spare.capacity() => {
                (spare, IncomingOmegaStorage::Reused)
            }
            Some(_) => (
                OmegaStorage::allocate(
                    need + NZ_ALLOC_EXTRA,
                    self.zero_when_allocate,
                ),
                IncomingOmegaStorage::Reallocated,
            ),
        };
        self.spare = Some(active);
        self.active = Some(incoming);
        kind
    }

    /// What `s% omega(k)` holds in the star's storage, `None` if never
    /// written.
    #[must_use]
    pub fn read(&self, k: usize) -> Option<f64> {
        self.active.as_ref().and_then(|a| a.get(k))
    }

    /// Writes the star's current `omega(1:nz)` into its own storage, as the
    /// star has done by the time a split/merge remesh reads it
    /// (`star/private/adjust_mesh_split_merge.f90:165-173`). Growth past the
    /// capacity keeps the contents, as `do_reallocate` does
    /// (`star/private/alloc.f90:1771-1785`).
    pub fn sync_active(&mut self, omega: &[f64]) {
        let zero = self.zero_when_allocate;
        self.active
            .get_or_insert_with(|| {
                OmegaStorage::allocate(omega.len() + NZ_ALLOC_EXTRA, zero)
            })
            .write_prefix(omega, zero);
    }

    /// `load_zams_model` inside `do_relax_to_star_cut`
    /// (`star/private/remove_shells.f90:1306`) allocates new arrays for
    /// the star (`allocate_star_info_arrays`, `alloc.f90:414-420`) with
    /// `max(prev_mesh_nz, nz) + nz_alloc_extra` faces, holding uninitialised
    /// memory (`prev_mesh_nz` is set to `0` just before, `:1301`), and leaves `other_star_info` alone (it is nullified only when
    /// the star is created, `star/private/init.f90:265`).
    pub fn mark_fresh_load(&mut self, prev_mesh_nz: usize, nz: usize) {
        self.active = Some(OmegaStorage::allocate(
            prev_mesh_nz.max(nz) + NZ_ALLOC_EXTRA,
            self.zero_when_allocate,
        ));
    }
}
