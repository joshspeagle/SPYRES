// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 STELLA (`#172`).
//!
//! # Scope (Stage S1a: `eve2`)
//!
//! Ports the 7 Fortran files (8 routines, 2,268 source lines) linked by the
//! `eve2` target in `stella/obj/f90StellaGF.mak`:
//!
//! - Shared core: `stella/src/azdat.f` ([`azdat`]), `stella/src/length.f`
//!   ([`mod@length`]), `stella/src/stradio.f` ([`stradio`]).
//! - Shared EOS: `stella/src/sahaandd.f` ([`sahaandd`]).
//! - `eve2` target: `stella/eve/evesn2.f` ([`evesn2`]), `stella/src/opazr.f`
//!   ([`opazr`]), `stella/src/sahaz.f` ([`sahaz`]).
//!
//! # Upstream Build Semantics (`-fno-automatic`)
//!
//! MESA 26.4.1 builds fixed-form `.f` STELLA sources with
//! `FFLAGS_FIX = -c -O2 -ffixed-line-length-132 -w -fno-automatic`
//! (`stella/obj/f90StellaGF.mak:176-185`, not `-finit-real=snan`). Every local
//! variable in fixed-form `.f` routines is static: initialized to zero once at
//! program startup and retaining its prior value across calls. Persistent
//! `COMMON` blocks and any static local readable before write (for example
//! `sahaz.f`'s `PotZM` at `:71,95,97`) live on [`EosState`] without per-call
//! resets.

#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]

pub mod azdat;
pub mod constants;
pub mod error;
pub mod evesn2;
pub mod length;
pub mod opazr;
pub(crate) mod saha_tables;
pub mod sahaandd;
pub mod sahaz;
pub mod state;
pub mod stradio;

pub use azdat::{AzdatCommon, AZ, CHAMES_EVE, SAMPLE_Z, ZN, ZN_CO};
pub use constants::{
    StellaUnits, KOMAX, MAXDER, MFREQ, MZON, NATOM, NFREQ, NSTAGE, NSTAGEZ,
    NVARS, NYDIM,
};
pub use error::StellaError;
pub use evesn2::{
    parse_eve_file_list, parse_mesa_abn, parse_mesa_hyd, parse_sn2_eve,
    run_eve2, Eve2Outputs, EveDefaults, EveFileList, MesaAbn, MesaHyd,
    Sn2EveParams,
};
pub use length::length;
pub use opazr::opacit;
pub use sahaandd::ursos;
pub use sahaz::ursosz;
pub use state::EosState;
pub use stradio::{
    decode_fortran_record, encode_fortran_record, read_eve_model_bytes,
    validate_stradio_mode, write_eve_model_bytes, EveModelRecord, StradIoMode,
};
