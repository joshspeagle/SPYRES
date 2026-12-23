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
//! - Stage S1c-2 (consolidated `StradState` and 13 physics, opacity, transport,
//!   Jacobian, photometry, and multistep-coefficient files; `4,395` source
//!   lines):
//!   - State: [`strad_state`] (`COMMON` blocks, heap-backed `REAL*4` opacity
//!     slices replacing `EQUIVALENCE`, and explicit `-fno-automatic` locals).
//!   - Opacity and heating: `hapsepnc.f` ([`hapsepnc`]), `oparon.f`
//!     ([`oparon`]), and `volenpumnoint.f` ([`volenpumnoint`]).
//!   - Gamma deposition and zoning: `gdepos6.f` ([`gdepos6`]) and `nthnew.f`
//!     ([`nthnew`]).
//!   - Transport and Eddington factors: `traneq.f` ([`mod@traneq`]) and `eddi.f`
//!     ([`eddi`]).
//!   - Jacobian and RHS assembly: `hcdhaph.f` ([`hcdhaph`]), `hcdfjrad.f`
//!     ([`hcdfjrad`]), and `hcdfnrad.f` ([`hcdfnrad`]).
//!   - Photometry and multistep coefficients: `ubv.f` ([`mod@ubv`]),
//!     `obsubvri.f` ([`obsubvri`]), and `cosetbgh.f` ([`cosetbgh`]).
//!
//! - Stage S1c-3 (`xstella6_mesa` integration driver and post-processing; the
//!   final 7 `FILES_TNR6_MESA` files, `7,591` source lines):
//!   - `begradsep.f` ([`begradsep`]), `begtt.f` ([`begtt`]), `lbol.f`
//!     ([`lbol`]), `stiffbgh.f` ([`stiffbgh`]), `lbalsw.f` ([`lbalsw`]),
//!     `tt4strad.f` ([`mod@tt4strad`]), and `stradsep5tt.f` ([`stradsep5tt`]).
//!   - All 15 output files are returned in memory; `SYSTEM(...)` shell calls
//!     at `stradsep5tt.f:1286-1300` are omitted.
//!
//! - Stage S1d (`stella_extras`): the standalone post-processor
//!   `stella/res/stella_extras.f90` (`670` source lines; [`stella_extras`]),
//!   returning all 34 outputs (`<filestr>.lbol_lnuc.txt`,
//!   `<filestr>.inner_boundary.txt`, `<filestr>.swd.ph`, `<filestr>.vel_feII`,
//!   and the 30 `<filestr>.day*_post_Lbol_max.data` snapshots) in memory.
//!
//! # User-Visible Run Controls
//!
//! - **`stop` file control (`stradsep5tt.f:1208-1215`):** when
//!   [`StellaRunOptions::run_dir`] is set, the driver checks every 10 steps for
//!   a regular file named `stop` inside that directory. If present, it sets
//!   `NSTMAX = NSTEP`, appends
//!   `"found file named stop, so terminating run now"` to
//!   [`StellaRunOutputs::stdout_lines`], saves the final model snapshot, and
//!   exits cleanly.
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
pub mod begradsep;
pub mod begtt;
pub mod burnc;
pub mod constants;
pub mod cosetbgh;
pub mod eddi;
pub mod edensol;
pub mod error;
pub mod evesn2;
pub mod f01br;
pub(crate) mod fortran_fmt;
pub mod gdepos6;
pub mod gshfdxsec;
pub mod hapsepnc;
pub mod hcdfjrad;
pub mod hcdfnrad;
pub mod hcdhaph;
pub mod lbalsw;
pub mod lbol;
pub mod length;
pub mod lineexpab;
pub mod m28aux;
pub mod m28y12;
pub mod nag_io;
pub mod nthnew;
pub mod obsubvri;
pub mod opacityt;
pub mod oparon;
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
pub mod stella_extras;
pub mod stiffbgh;
pub mod strad_state;
pub mod stradio;
pub mod stradsep5tt;
pub mod traneq;
pub mod tt4strad;
pub mod ubv;
pub mod volenpumnoint;
pub mod vtime;
pub mod words;
pub mod xronf_math;

pub use azdat::{AzdatCommon, AZ, CHAMES_EVE, SAMPLE_Z, ZN, ZN_CO};
pub use begradsep::{
    begin, init_stdata, parse_strad_dat, savem_prf_record, savem_wc_records,
    StradDatParams,
};
pub use begtt::begintt;
pub use burnc::burnc;
pub use constants::{
    StellaUnits, KOMAX, MAXDER, MFREQ, MZON, NATOM, NFREQ, NSTAGE, NSTAGEZ,
    NVARS, NYDIM,
};
pub use cosetbgh::{coset, rescal};
pub use eddi::feau;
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
pub use gdepos6::gdepos;
pub use gshfdxsec::GshfdState;
pub use hapsepnc::happa;
pub use hcdfjrad::difjac;
pub use hcdfnrad::difmat;
pub use hcdhaph::dhaph;
pub use lbalsw::{
    lossen, lthick_for_print_checked, pribal, primag, BalOutputs,
};
pub use lbol::compute_lbol;
pub use length::length;
pub use lineexpab::{
    parse_lineatom_dat, read_linedata_dump, write_linedata_dump, LineDumpData,
    LineExpState,
};
pub use m28aux::{m28bys, m28cyn, m28cys, m28dys, m30bys, m30cyn, m30cys};
pub use m28y12::{m28y12, m30y12};
pub use nag_io::{p01abf, p01abz, x04aaf, x04abf, x04baf, NagState};
pub use nthnew::{nth, smooth};
pub use obsubvri::ubvnew;
pub use opacityt::OpacityState;
pub use oparon::opacit as oparon_opacit;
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
pub use stella_extras::{
    format_obs_time_prefix, get1_data, interp_log_lbol, run_stella_extras,
    save_day_post_lbol_max, smooth_density_in_place, StellaExtrasInputs,
    StellaExtrasModel, StellaExtrasOutputs, DAY_POST_LBOL_MAX_SPECS,
};
pub use stiffbgh::{vtstif, StiffLocals};
pub use strad_state::{
    DifjacState, GdeposState, HcdfnradState, StradState, VolenState, ALFCON,
    DELTA, LCURDM, LICN, LIRN, MSTA_DIM, NFRGAM, NFRMIN, NFUNC, NP, NPTSB,
    NPTSI, NPTSMAX, NPTSR, NPTSU, NPTSV, NZ, OP_SLICE_LEN, RADC3, ZERJ,
};
pub use stradio::{
    decode_fortran_record, encode_fortran_record, read_eve_model_bytes,
    validate_stradio_mode, write_eve_model_bytes, EveModelRecord, StradIoMode,
};
pub use stradsep5tt::{
    run_xstella6_mesa, run_xstella6_mesa_with_options, StellaRunInputs,
    StellaRunOptions, StellaRunOutputs,
};
pub use traneq::traneq;
pub use tt4strad::{tt4strad, Tt4StradOutputs};
pub use ubv::{fp, ubv};
pub use volenpumnoint::volen;
pub use vtime::{
    bas_tat, dat_tim, date_time, format_unix_datetime, ltime, second, tremain,
    tremain_with_elapsed, vtime, RUN_TIME_SECONDS,
};
pub use words::words;
