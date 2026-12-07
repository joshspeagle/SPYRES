// SPDX-License-Identifier: GPL-3.0-or-later
//! Default "null" hook implementations matching MESA `26.4.1` `kap/other/`.
//!
//! Each routine mirrors its upstream MESA fallback verbatim: prints the exact
//! unimplemented diagnostic (`write(*,*) ...`) and sets `ierr = -1` without
//! producing fallback physics values (`#169`, `#1163`, `#1164`).

/// Hook signature for `other_elect_cond_opacity` (`kap/public/kap_def.f90:28-42`).
pub type OtherElectCondFn = fn(i32, f64, f64, f64) -> (f64, f64, f64, i32);

/// Hook signature for `other_compton_opacity` (`kap/public/kap_def.f90:44-60`).
pub type OtherComptonFn =
    fn(i32, f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64, f64, i32);

/// Hook signature for `other_radiative_opacity` (`kap/public/kap_def.f90:62-77`).
pub type OtherRadiativeFn = fn(
    i32,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
) -> (f64, f64, f64, f64, f64, f64, i32);

/// Default `other_compton_opacity` implementation
/// (`kap/other/other_compton_opacity.f90:33-60`).
///
/// Writes `'no implementation for other_compton_opacity'` and returns `ierr = -1`
/// with unset (`NaN`) outputs matching upstream's `intent(out)` contract.
#[must_use]
pub fn null_other_compton_opacity(
    _handle: i32,
    _rho: f64,
    _t: f64,
    _lnfree_e: f64,
    _d_lnfree_e_dln_rho: f64,
    _d_lnfree_e_dln_t: f64,
    _eta: f64,
    _d_eta_dln_rho: f64,
    _d_eta_dln_t: f64,
) -> (f64, f64, f64, i32) {
    println!(" no implementation for other_compton_opacity");
    (f64::NAN, f64::NAN, f64::NAN, -1)
}

/// Default `other_elect_cond_opacity` implementation
/// (`kap/other/other_elect_cond_opacity.f90:33-57`).
///
/// Writes `'no implementation for other_elect_cond_opacity'` and returns `ierr = -1`
/// with unset (`NaN`) outputs matching upstream's `intent(out)` contract.
#[must_use]
pub fn null_other_elect_cond_opacity(
    _handle: i32,
    _zbar: f64,
    _log_rho: f64,
    _log_t: f64,
) -> (f64, f64, f64, i32) {
    println!(" no implementation for other_elect_cond_opacity");
    (f64::NAN, f64::NAN, f64::NAN, -1)
}

/// Default `other_radiative_opacity` implementation
/// (`kap/other/other_radiative_opacity.f90:33-64`).
///
/// Writes `'no implementation for other_radiative_opacity'` and returns `ierr = -1`
/// with unset (`NaN`) outputs matching upstream's `intent(out)` contract.
#[must_use]
pub fn null_other_radiative_opacity(
    _handle: i32,
    _x: f64,
    _z: f64,
    _xc: f64,
    _xn: f64,
    _xo: f64,
    _xne: f64,
    _log_rho: f64,
    _log_t: f64,
) -> (f64, f64, f64, f64, f64, f64, i32) {
    println!(" no implementation for other_radiative_opacity");
    (
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        -1,
    )
}
