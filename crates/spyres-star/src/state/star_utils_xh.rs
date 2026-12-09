// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-cell accessors of the primary-variable array `xh`
//! (`star/private/star_utils.f90:413-603`).
//!
//! Upstream stores `xh(i_var, k)` column-major; [`StarModel::xh`] holds the
//! same values cell by cell, `xh[k * nvar_hydro + i_var]` with 0-based `k`
//! and `i_var` (`k - 1` and `i_var - 1` in upstream's numbering). Each
//! routine reads or writes `xh_in` when it is given and `s% xh` otherwise,
//! as upstream's optional `xh_in` pointer argument does.
//!
//! A cell or slot outside `xh` is a read or write past the end of the array
//! upstream, which has no defined result: these return an explicit error
//! (`#169`).

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Index of `xh(i_var, k)` in a cell-major `xh` slice of length `len`.
fn xh_index(
    nvar: usize,
    i_var: usize,
    k: usize,
    len: usize,
    routine: &str,
) -> Result<usize, StarError> {
    let idx = k
        .checked_mul(nvar)
        .and_then(|b| b.checked_add(i_var))
        .filter(|&i| i_var < nvar && i < len);
    idx.ok_or_else(|| {
        StarError::InvalidInput(format!(
            "{routine}: xh({}, {}) is outside xh (nvar_hydro = {nvar}, \
             len = {len}); upstream reads past the array (#169)",
            i_var + 1,
            k + 1
        ))
    })
}

fn read_xh(
    model: &StarModel,
    i_var: usize,
    k: usize,
    xh_in: Option<&[f64]>,
    routine: &str,
) -> Result<f64, StarError> {
    let xh = xh_in.unwrap_or(&model.xh);
    let idx = xh_index(model.layout.nvar_hydro, i_var, k, xh.len(), routine)?;
    Ok(xh[idx])
}

fn write_xh(
    model: &mut StarModel,
    i_var: usize,
    k: usize,
    val: f64,
    xh_in: Option<&mut [f64]>,
    routine: &str,
) -> Result<(), StarError> {
    let nvar = model.layout.nvar_hydro;
    let xh: &mut [f64] = match xh_in {
        Some(x) => x,
        None => &mut model.xh,
    };
    let idx = xh_index(nvar, i_var, k, xh.len(), routine)?;
    xh[idx] = val;
    Ok(())
}

/// `get_r_and_lnR_from_xh` (`star/private/star_utils.f90:413-426`):
/// `lnR = xh(i_lnR,k)`, `r = exp(lnR)`. Returns `(r, lnR)` in (cm, ln cm).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnR,k)` is outside `xh`.
pub fn get_r_and_lnr_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<(f64, f64), StarError> {
    let ln_r = read_xh(
        model,
        model.layout.i_lnr,
        k,
        xh_in,
        "get_r_and_lnR_from_xh",
    )?;
    Ok((spyres_math::exp(ln_r), ln_r))
}

/// `get_r_from_xh` (`star/private/star_utils.f90:429-440`):
/// `r = exp(xh(i_lnR,k))` in cm.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnR,k)` is outside `xh`.
pub fn get_r_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<f64, StarError> {
    let ln_r =
        read_xh(model, model.layout.i_lnr, k, xh_in, "get_r_from_xh")?;
    Ok(spyres_math::exp(ln_r))
}

/// `get_lnR_from_xh` (`star/private/star_utils.f90:443-453`):
/// `lnR = xh(i_lnR,k)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnR,k)` is outside `xh`.
pub fn get_lnr_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<f64, StarError> {
    read_xh(model, model.layout.i_lnr, k, xh_in, "get_lnR_from_xh")
}

/// `store_r_in_xh` (`star/private/star_utils.f90:456-468`):
/// `xh(i_lnR,k) = log(r)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnR,k)` is outside `xh`.
pub fn store_r_in_xh(
    model: &mut StarModel,
    k: usize,
    r: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnr;
    write_xh(model, i, k, spyres_math::log(r), xh_in, "store_r_in_xh")
}

/// `store_lnR_in_xh` (`star/private/star_utils.f90:471-483`):
/// `xh(i_lnR,k) = lnR`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnR,k)` is outside `xh`.
pub fn store_lnr_in_xh(
    model: &mut StarModel,
    k: usize,
    ln_r: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnr;
    write_xh(model, i, k, ln_r, xh_in, "store_lnR_in_xh")
}

/// `get_T_and_lnT_from_xh` (`star/private/star_utils.f90:486-499`):
/// `lnT = xh(i_lnT,k)`, `T = exp(lnT)`. Returns `(T, lnT)` in (K, ln K).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnT,k)` is outside `xh`.
pub fn get_t_and_lnt_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<(f64, f64), StarError> {
    let ln_t = read_xh(
        model,
        model.layout.i_lnt,
        k,
        xh_in,
        "get_T_and_lnT_from_xh",
    )?;
    Ok((spyres_math::exp(ln_t), ln_t))
}

/// `get_lnT_from_xh` (`star/private/star_utils.f90:516-527`):
/// `lnT = xh(i_lnT,k)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnT,k)` is outside `xh`.
pub fn get_lnt_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<f64, StarError> {
    read_xh(model, model.layout.i_lnt, k, xh_in, "get_lnT_from_xh")
}

/// `store_T_in_xh` (`star/private/star_utils.f90:530-542`):
/// `xh(i_lnT,k) = log(T)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnT,k)` is outside `xh`.
pub fn store_t_in_xh(
    model: &mut StarModel,
    k: usize,
    t: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnt;
    write_xh(model, i, k, spyres_math::log(t), xh_in, "store_T_in_xh")
}

/// `store_lnT_in_xh` (`star/private/star_utils.f90:545-557`):
/// `xh(i_lnT,k) = lnT`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnT,k)` is outside `xh`.
pub fn store_lnt_in_xh(
    model: &mut StarModel,
    k: usize,
    ln_t: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnt;
    write_xh(model, i, k, ln_t, xh_in, "store_lnT_in_xh")
}

/// `get_rho_and_lnd_from_xh` (`star/private/star_utils.f90:560-573`):
/// `lnd = xh(i_lnd,k)`, `rho = exp(lnd)`. Returns `(rho, lnd)` in
/// (g cm^-3, ln g cm^-3).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnd,k)` is outside `xh`.
pub fn get_rho_and_lnd_from_xh(
    model: &StarModel,
    k: usize,
    xh_in: Option<&[f64]>,
) -> Result<(f64, f64), StarError> {
    let lnd = read_xh(
        model,
        model.layout.i_lnd,
        k,
        xh_in,
        "get_rho_and_lnd_from_xh",
    )?;
    Ok((spyres_math::exp(lnd), lnd))
}

/// `store_rho_in_xh` (`star/private/star_utils.f90:576-588`):
/// `xh(i_lnd,k) = log(rho)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnd,k)` is outside `xh`.
pub fn store_rho_in_xh(
    model: &mut StarModel,
    k: usize,
    rho: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnd;
    write_xh(model, i, k, spyres_math::log(rho), xh_in, "store_rho_in_xh")
}

/// `store_lnd_in_xh` (`star/private/star_utils.f90:591-603`):
/// `xh(i_lnd,k) = lnd`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `xh(i_lnd,k)` is outside `xh`.
pub fn store_lnd_in_xh(
    model: &mut StarModel,
    k: usize,
    lnd: f64,
    xh_in: Option<&mut [f64]>,
) -> Result<(), StarError> {
    let i = model.layout.i_lnd;
    write_xh(model, i, k, lnd, xh_in, "store_lnd_in_xh")
}
