// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 STELLA (`#172`).
//!
//! # Scope
//!
//! - Stage S1a (`eve2`): the 7 Fortran files (8 routines, 2,268 source lines)
//!   linked by `eve2` in `stella/obj/f90StellaGF.mak`:
//!   - Shared core: `stella/src/azdat.f` ([`azdat`]), `stella/src/length.f`
//!     ([`mod@length`]), `stella/src/stradio.f` ([`stradio`]).
//!   - Shared EOS: `stella/src/sahaandd.f` ([`sahaandd`]).
//!   - `eve2` target: `stella/eve/evesn2.f` ([`evesn2`]), `stella/src/opazr.f`
//!     ([`opazr`]), `stella/src/sahaz.f` ([`sahaz`]).
//! - Stage S1b (`xronfict`): the active multigroup opacity table generator and
//!   its atomic/EOS/math dependencies under `stella/vladsf/` (`ronfndec.f`,
//!   `opacityt.f`, `lineexpab_cor.f`, `edensol.f`, `sahaeqn.f`, `pfsaha.f`,
//!   `gshfdxsec.f`, `gffcalc.f`, `hMinusAbsorp.f`, `setnucms.f`, `ndex.f`,
//!   `tablsort.f`, `valence_nl.f`, `bessi0.f`, `bessk0ex.f`, `dmach.f`,
//!   `lnblnk.f`, plus the 6 called BLAS/sparseBLAS routines from `blas.f` and
//!   `sparseblas.f`): [`ronfndec`], [`opacityt`], [`lineexpab`], [`edensol`],
//!   [`mod@sahaeqn`], [`mod@pfsaha`], [`gshfdxsec`], [`mod@setnucms`], and
//!   [`xronf_math`].
//!   Linked but uncalled units (`hypho.f`, `hydxsecl.f`, `hydxsecn.f`,
//!   `rad_photo_cross_section.f90`) are classified `not_applicable`
//!   (`dead_code`) in S1c-0 (`#172`).
//! - Stage S1c-1 (zero-`COMMON` sparse LU solver and utilities): the 19 called
//!   zero-`COMMON` Fortran files (`2,690` lines; uncalled `f01brtt.f` excluded)
//!   under `stella/strad/` and `stella/src/`:
//!   - Sparse LU solver and Harwell/NAG helpers: `m28y12.f` ([`mod@m28y12`]),
//!     `m28aux.f` ([`m30y12`], [`m28aux`]), `f01brqt.f`..`f01brzt.f`
//!     ([`f01br`]), and `p01abf.f`, `p01abz.f`, `x04aaf.f`, `x04abf.f`,
//!     `x04baf.f` ([`nag_io`]).
//!   - Utilities: `words.f` ([`mod@words`]), `burnc.f` ([`mod@burnc`]), and
//!     `vtimef90.f` ([`mod@vtime`]).
//!
//! # Upstream Build Semantics (`-fno-automatic`)
//!
//! MESA 26.4.1 builds fixed-form `.f` STELLA sources with
//! `FFLAGS_FIX = -c -O2 -ffixed-line-length-132 -w -fno-automatic`
//! (`stella/obj/f90StellaGF.mak:176-185`, not `-finit-real=snan`). Every local
//! variable in fixed-form `.f` routines is static: initialized to zero once at
//! program startup and retaining its prior value across calls. Persistent
//! `COMMON` blocks and any static local readable before write (for example
//! `sahaz.f`'s `PotZM` at `:71,95,97`, `edensol.f`'s warm-start `eden`, and
//! `lineexpab_cor.f`'s `enrwt(1)`) live on explicit state structs without
//! per-call resets.

#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]

pub mod azdat;
pub mod burnc;
pub mod constants;
pub mod edensol;
pub mod error;
pub mod evesn2;
pub mod f01br;
pub mod gshfdxsec;
pub mod length;
pub mod lineexpab;
pub mod m28aux;
pub mod m28y12;
pub mod nag_io;
pub mod opacityt;
pub mod opazr;
pub mod pfsaha;
pub(crate) mod pfsaha_tables;
pub mod ronfndec;
pub(crate) mod saha_tables;
pub mod sahaandd;
pub mod sahaeqn;
pub(crate) mod sahaeqn_tables;
pub mod sahaz;
pub mod setnucms;
pub mod state;
pub mod stradio;
pub mod vtime;
pub mod words;
pub mod xronf_math;

pub use azdat::{AzdatCommon, AZ, CHAMES_EVE, SAMPLE_Z, ZN, ZN_CO};
pub use burnc::burnc;
pub use constants::{
    StellaUnits, KOMAX, MAXDER, MFREQ, MZON, NATOM, NFREQ, NSTAGE, NSTAGEZ,
    NVARS, NYDIM,
};
pub use edensol::EdensolState;
pub use error::StellaError;
pub use evesn2::{
    parse_eve_file_list, parse_mesa_abn, parse_mesa_hyd, parse_sn2_eve,
    run_eve2, Eve2Outputs, EveDefaults, EveFileList, MesaAbn, MesaHyd,
    Sn2EveParams,
};
pub use f01br::{
    f01brq, f01brr, f01brs, f01bru, f01brv, f01brw, f01brx, f01bry, f01brz,
};
pub use gshfdxsec::GshfdState;
pub use length::length;
pub use lineexpab::{
    parse_lineatom_dat, read_linedata_dump, write_linedata_dump, LineDumpData,
    LineExpState,
};
pub use m28aux::{m28bys, m28cyn, m28cys, m28dys, m30bys, m30cyn, m30cys};
pub use m28y12::{m28y12, m30y12};
pub use nag_io::{p01abf, p01abz, x04aaf, x04abf, x04baf, NagState};
pub use opacityt::OpacityState;
pub use opazr::opacit;
pub use pfsaha::pfsaha;
pub use ronfndec::{
    decode_opacity_table, parse_mesa_xni, run_xronfict_all, run_xronfict_table,
    OpacityTableRecord, XronfictAllOutputs, XronfictTableOutputs,
};
pub use sahaandd::ursos;
pub use sahaeqn::sahaeqn;
pub use sahaz::ursosz;
pub use setnucms::{setnucms, NUCMASS};
pub use state::EosState;
pub use stradio::{
    decode_fortran_record, encode_fortran_record, read_eve_model_bytes,
    validate_stradio_mode, write_eve_model_bytes, EveModelRecord, StradIoMode,
};
pub use vtime::{
    bas_tat, dat_tim, date_time, format_unix_datetime, ltime, second, tremain,
    tremain_with_elapsed, vtime, RUN_TIME_SECONDS,
};
pub use words::words;
