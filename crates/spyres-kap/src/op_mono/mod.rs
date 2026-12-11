// SPDX-License-Identifier: GPL-3.0-or-later
//! OP monochromatic opacities (`op_mono`, `#286`).
//!
//! Ported so far: the loader of the Mombarg master grid
//! (`kap/private/op_load_master.f90`, [`master_grid`]) and the Mombarg
//! opacity (`kap/private/op_eval_mombarg.f90`,
//! `kap/private/cubic_interpolator.f90` and the Mombarg routines of
//! `kap/public/kap_lib.f90`, [`mombarg`]), and the loader of the OP4STARS data
//! that `op_mono_method = 'hu'` evaluates (`kap/private/op_load.f`,
//! [`op4stars`]) and the `'hu'` opacity itself (`kap/private/op_eval.f90`,
//! `op_ev.f90`, `op_common.f` and the `'hu'` routines of `kap_lib.f90`,
//! [`hu`]) and its radiative accelerations (`kap/private/op_radacc.f90` and
//! `eval_op_radacc`, [`radacc`]).

use std::fmt;

pub mod cubic_interpolator;
pub(crate) mod fortran_read;
pub(crate) mod fortran_unformatted;
pub mod fortran_write;
pub mod hu;
pub mod master_grid;
pub mod mombarg;
pub mod mombarg_grad;
pub mod op4stars;
pub mod op_osc;
pub mod radacc;

pub use hu::{
    get_op_mono_args, kap_get_op_mono, kap_get_op_mono_with_alt,
    op_mono_get_kap, HuKap, OpMonoArgs, OpMonoGetKap,
};
pub use master_grid::{
    call_load_op_master, load_master_grid, loaded_master_grid, MasterGrid, NEL,
    NP, NPTOT, RECORD_LEN,
};
pub use mombarg::{mombarg_state, MombargBranch, MombargKap, MombargKapResult};
pub use mombarg_grad::{
    compute_gamma_grid, compute_grad, compute_grad_fast, mombarg_grad_state,
    ComputedGrad, GammaGrid, MombargGradResult, MombargGradState, NGP,
};
pub use op4stars::{
    load_op_mono_data, load_op_mono_data_with_cache, loaded_op4stars, Op4Stars,
};
pub use op_osc::{eval_alt_op, op_mono_alt_get_kap};
pub use radacc::{op_mono_get_radacc, OpMonoRadacc};

/// `get_op_mono_params` (`kap/public/kap_lib.f90:444-451`): returns
/// `(op_nptot, op_ipe, op_nrad)` = `(10000, 17, 17)`.
#[must_use]
pub const fn get_op_mono_params() -> (i32, i32, i32) {
    (NPTOT as i32, op4stars::IPE as i32, op4stars::NRAD as i32)
}

/// Failure of an OP mono routine, classified by what upstream does there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpMonoError {
    /// Upstream returns this nonzero `ierr` before setting its outputs, so a
    /// caller that goes on to read them reads unset values.
    Ierr(i32, String),
    /// Upstream reads an unset variable or out of bounds; there is no defined
    /// behaviour to reproduce (`#169`).
    Unset(String),
    /// Upstream stops the run (`stop`, `mesa_error`).
    Stop(String),
}

impl fmt::Display for OpMonoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ierr(ierr, msg) => write!(f, "ierr = {ierr}: {msg}"),
            Self::Unset(msg) => write!(f, "upstream reads unset values: {msg}"),
            Self::Stop(msg) => write!(f, "upstream stops: {msg}"),
        }
    }
}

impl std::error::Error for OpMonoError {}

/// The signalling NaN `-finit-real=snan` gives an unset local real
/// (`utils/makefile_header:132`, `#1491`).
const UNSET_SNAN: f64 = f64::from_bits(0x7FF4_0000_0000_0000);

/// `combine_rad_with_conduction` as the OP mono callers meet it
/// (`kap/private/kap_eval.f90:705-790`): `(kap, dlnkap_dlnRho, dlnkap_dlnT,
/// ierr)`. With electron conduction, a bad `kap` returns `ierr = -1` before
/// either partial is set, and a bad `dlnkap_dlnRho` before `dlnkap_dlnT` is
/// set (`:751-781`). The unset outputs are dummy arguments, so they keep the
/// caller's value: upstream's only caller chain ends in `get_kap`'s locals
/// `dlnkap_op_dlnRho` and `dlnkap_op_dlnT`
/// (`star/private/kap_support.f90:238`), which `-finit-real=snan` sets to
/// [`UNSET_SNAN`] on every entry (`kap_support.o`, `get_kap+0x798`,
/// `+0x7a1`, `+0x1c02`, `+0x1c0b`, `+0x1c2c`, `+0x1c3a`, from `.LC19`), and
/// that value is what they hold here (`#1491`). It is never used: with
/// `ierr /= 0` `get_kap` sets `beta = 0` (`:447-451`), either returns on
/// `is_bad(kap_op)` (a bad `kap`) or copies the derivatives into `lnkap_op`
/// (`:470-471`, `get_kap+0x1892`) and returns before the blend on
/// `beta == 0` (`:506-508`).
///
/// # Errors
/// [`OpMonoError::Ierr`] with `-1` when the electron conduction itself fails
/// (`:731-735`).
pub(crate) fn combine_with_ierr(
    cfg: &crate::KapConfig,
    log_rho: f64,
    log_t: f64,
    zbar: f64,
    kap_rad: f64,
    dlnkap_rad_dlnrho: f64,
    dlnkap_rad_dlnt: f64,
) -> Result<(f64, f64, f64, i32), OpMonoError> {
    let (kap, d_rho, d_t) = crate::eval::combine_rad_with_conduction_raw(
        cfg,
        log_rho,
        log_t,
        zbar,
        kap_rad,
        dlnkap_rad_dlnrho,
        dlnkap_rad_dlnt,
        None,
    )
    .map_err(|e| match e {
        crate::eval::CombineRawError::ElectronCond(kap_err) => {
            OpMonoError::Ierr(
                -1,
                format!(
                    "combine_rad_with_conduction \
                     (kap/private/kap_eval.f90:731-735): {kap_err}"
                ),
            )
        }
        crate::eval::CombineRawError::BadKapEc => {
            OpMonoError::Stop(String::from(
                "combine_rad_with_conduction \
                 (kap/private/kap_eval.f90:737-740): non-finite kap_ec",
            ))
        }
    })?;
    let (mut ierr, mut dlnkap_dlnrho, mut dlnkap_dlnt) = (0, d_rho, d_t);
    if cfg.include_electron_conduction {
        if spyres_utils::is_bad(kap) {
            ierr = -1;
            dlnkap_dlnrho = UNSET_SNAN;
            dlnkap_dlnt = UNSET_SNAN;
        } else if spyres_utils::is_bad(d_rho) {
            ierr = -1;
            dlnkap_dlnt = UNSET_SNAN;
        } else if spyres_utils::is_bad(d_t) {
            ierr = -1;
        }
    }
    Ok((kap, dlnkap_dlnrho, dlnkap_dlnt, ierr))
}
