// SPDX-License-Identifier: GPL-3.0-or-later
//! Record/replay routine oracles from an instrumented MESA 26.4.1 (`#552`).
//!
//! An overlay build of MESA 26.4.1 (`benchmarks/fortran_mesa/replay/`)
//! appends one record per call of a chosen routine during a real run: the
//! call context and every input and output as IEEE-754 bit patterns. This
//! crate reads such a capture, calls the matching `SPYRES` port with
//! exactly the captured inputs, and compares the outputs bit for bit,
//! reporting the first differing call and output component.
//!
//! Families replayed:
//! - `TDC`: `set_TDC` (`turb/public/turb.f90:114-204`) through
//!   [`spyres_turb::set_tdc`];
//! - `MLT`: `set_MLT` (`turb/public/turb.f90:275-292`) through
//!   [`spyres_turb::set_mlt`];
//! - `EOS`: the cell `get_eos` call of `do_eos_for_cell`
//!   (`star/private/micro.f90:357-361`, `eosDT_get`) through
//!   [`spyres_eos::eos_dt_get_zones_with_logs`], configured from the
//!   run's `CONFIG EOS` line ([`eos`]);
//! - `KAP`: `kap_get` (`kap/public/kap_lib.f90:161-235`) through
//!   [`spyres_kap::kap_get`], configured from `CONFIG KAP` ([`kap`]);
//! - `KAP_EC`: `kap_get_elect_cond_opacity`
//!   (`kap/public/kap_lib.f90:238-267`) through
//!   [`spyres_kap::kap_get_elect_cond_opacity`], configured from
//!   `CONFIG KAP_EC` ([`kap`]).
//!
//! Records of a caller's arguments (`GETR`, `Get_results`) depend on star
//! state and cannot be replayed stand-alone; [`argdiff`] instead compares a
//! MESA capture with the same records written by `SPYRES`'s own tap
//! (`spyres-star` built with `--features replay-tap`, `SPYRES_REPLAY_TAP`), call
//! by call.
//!
//! The full captures (first two models of 18 star cases) are the opt-in data
//! bundle `mesa_replay`: `spyres data fetch --bundle mesa_replay` unpacks
//! `mesa_replay/star/<case>.replay` under the data directory (it is not part
//! of `--include-test-inputs`: 4.7 GB unpacked). Replaying `EOS` records reads
//! the EOS tables of the default `spyres data fetch`.
//!
//! The comparison is strict-mode only: replay runs under the default
//! numerics mode of `spyres-math`.

#![forbid(unsafe_code)]

pub mod argdiff;
pub mod compare;
pub mod eos;
pub mod kap;
pub mod record;
pub mod registry;
pub mod spec;
pub mod turb;

use std::collections::BTreeMap;
use std::io::BufRead;

use compare::FamilySummary;
use record::FormatError;

/// Summary of a replayed capture, by family.
#[derive(Debug, Default)]
pub struct ReplaySummary {
    /// Provenance header of the capture.
    pub header: Vec<String>,
    /// Per-family results.
    pub families: BTreeMap<String, FamilySummary>,
    /// Total records compared with [`argdiff::compare_captures`] rather than
    /// replayed (`GETR` and other `compare_only` families).
    pub argument_records: usize,
    /// Per-family counts of `compare_only` records seen in the capture.
    pub argument_families: BTreeMap<String, usize>,
    /// Record counts for `kernel` families declared in the active
    /// [`spec::ProbeManifest`] that do not yet have a registered Rust kernel.
    pub unimplemented_families: BTreeMap<String, usize>,
}

impl ReplaySummary {
    /// True when every record was replayed by a registered kernel and all
    /// outputs are identical.
    #[must_use]
    pub fn all_identical(&self) -> bool {
        self.unimplemented_families.is_empty()
            && self
                .families
                .values()
                .all(|f| f.identical == f.calls && f.not_replayed.is_empty())
    }
}

/// Replays every record of a capture using [`registry::ReplayRegistry::builtin`].
///
/// # Errors
/// Returns [`FormatError`] for a malformed capture, a schema this tool does
/// not implement, or a record of an undeclared family.
pub fn replay<R: BufRead>(reader: R) -> Result<ReplaySummary, FormatError> {
    registry::ReplayRegistry::builtin().replay(reader)
}

/// Replays a capture using built-in Rust kernels augmented or overridden by an
/// external declarative [`spec::ProbeManifest`].
///
/// # Errors
/// Returns [`FormatError`] for a malformed capture, a schema mismatch against
/// `manifest`, an invalid or missing `CONFIG`, or a record of an undeclared
/// family.
pub fn replay_with_manifest<R: BufRead>(
    reader: R,
    manifest: spec::ProbeManifest,
) -> Result<ReplaySummary, FormatError> {
    let mut reg = registry::ReplayRegistry::builtin();
    reg.register_manifest(manifest);
    reg.replay(reader)
}
