// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS shooting integration (`shtint.c.d.f`, `sigint.n.d.f`).

use spyres_math::libm_pow;

use crate::error::AdiplsError;
use crate::gensr::leq;
use crate::model::AmdlAa;
use crate::rhs::{danorm, geninh, setbcs};
use crate::tap::{AdiplsTapEvent, AdiplsTapObserver, SolverContext};

/// Shooting integration from center and surface and matching determinant
/// computation, matching `shtint` (`adipls/adipack.c/adipls/shtint.c.d.f:1-235`).
///
/// All indices (`nw1`, `nibc`, `nn`, `nev1`, `nd`, `ny`, `nfit`) are 1-based.
///
/// # Errors
/// Propagates errors from [`geninh`] / [`adirhs`](crate::rhs::adirhs).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn shtint(
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    _nw1: usize,
    nibc: usize,
    _nn: usize,
    nev1: i64,
    nd: usize,
    ny: usize,
    iasn: usize,
    ii: usize,
    ig: usize,
    nfit: usize,
    mdintg: i32,
    det: &mut f64,
    ddsol: &mut f64,
    ds1: &mut [f64; 16],
    iord: &mut i32,
    icry: &mut i32,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
) -> Result<(), AdiplsError> {
    *icry = 0;

    // Fortran signed integer arithmetic (shtint.c.d.f:60-86). Index
    // arguments below 1 or a surface span without a point read x(0) or beyond
    // the array, which upstream leaves undefined (deferred issue #1420).
    let (i_nibc, i_nev1, i_nfit, i_nd, i_iasn) =
        (nibc as i64, nev1, nfit as i64, nd as i64, iasn as i64);
    if iasn > 1
        && ((i_nev1 - i_nibc) % i_iasn != 0
            || (i_nfit - i_nev1) % i_iasn != 0
            || (i_nd - i_nfit) % i_iasn != 0)
    {
        *icry = -1;
        return Ok(());
    }
    let nni1_i = (i_nev1 - i_nibc) / i_iasn + 1;
    let nni2_i = (i_nfit - i_nev1) / i_iasn + 1;
    let nnis_i = (i_nd - i_nfit) / i_iasn + 1;
    if nibc == 0 || nfit == 0 || nd == 0 || ny == 0 || nnis_i < 1 {
        return Err(AdiplsError::Solver {
            routine: "shtint",
            message: format!(
                "indices nibc={nibc}, nev1={nev1}, nfit={nfit}, nd={nd}, \
                 ny={ny} read outside x and y (shtint.c.d.f:102, :140); \
                 upstream behaviour is undefined, deferred issue #1420"
            ),
        });
    }
    let nd1 = nibc;
    let nni1 = usize::try_from(nni1_i).unwrap_or(0);
    if nni2_i > 1 && nev1 < 1 {
        // shtint.c.d.f:115 reads x(nev1) for the intermediate region.
        return Err(AdiplsError::Solver {
            routine: "shtint",
            message: format!(
                "nev1 = {nev1} <= 0 reads x(nev1) outside the mesh \
                 (shtint.c.d.f:115); upstream behaviour is undefined, \
                 deferred issue #1420"
            ),
        });
    }
    let nd2 = usize::try_from(nev1).unwrap_or(0);
    let nni2 = usize::try_from(nni2_i).unwrap_or(0);
    let nnis = nnis_i as usize;

    *iord = 0;
    let iasn_s = isize::try_from(iasn).unwrap_or(1);

    // Integrate from center (`shtint.c.d.f:92-110`).
    let mut isn = iasn_s;
    ctx.rhs.anres = 0.0_f64;

    if nni1 > 1 {
        ctx.rhs.el1 = if ctx.cincnt.iplneq == 1 {
            ctx.rhs.el
        } else {
            ctx.rhs.el - 1.0_f64
        };
        let iclcn = geninh(
            x,
            y,
            ii,
            iy,
            ig,
            isn,
            nd1,
            nni1,
            nibc - 1,
            nibc - 1,
            mdintg,
            aa,
            ctx.rhs,
            ctx.rot,
            ctx.cincnt,
            ctx.csexpc,
        )?;
        *iord = iclcn;
    }

    // Integrate in intermediate region (`shtint.c.d.f:113-121`).
    if nni2 > 1 {
        ctx.rhs.el1 = 0.0_f64;
        let iclcn = geninh(
            x,
            y,
            ii,
            iy,
            ig,
            isn,
            nd2,
            nni2,
            nd2 - 1,
            nd2 - 1,
            mdintg,
            aa,
            ctx.rhs,
            ctx.rot,
            ctx.cincnt,
            ctx.csexpc,
        )?;
        *iord += iclcn;
    }

    // Integrate from surface (`shtint.c.d.f:125-174`).
    isn = -iasn_s;
    ctx.rhs.el1 = 0.0_f64;
    ctx.rhs.anres = if ctx.rhs.data[6] < 1.0_f64
        && ctx.rhs.data[6] > 0.0_f64
        && ii == 4
        && mdintg == 1
    {
        ctx.rhs.data[6]
    } else {
        0.0_f64
    };

    let iclcn = geninh(
        x,
        y,
        ii,
        iy,
        ig,
        isn,
        nd,
        nnis,
        nd - 1,
        ny - 1,
        mdintg,
        aa,
        ctx.rhs,
        ctx.rot,
        ctx.cincnt,
        ctx.csexpc,
    )?;

    if ctx.rhs.anres != 0.0_f64 {
        for n in 1..=nnis {
            let n1 = nd + 1 - n;
            let n2 = ny + 1 - n;
            let t = 1.0_f64 - x[n1 - 1];
            let tn = libm_pow(t, ctx.rhs.anres);
            let y_col = (n2 - 1) * iy;
            y[y_col + 3] += ctx.csexpc.yt41 * tn;
            y[y_col + 7] += ctx.csexpc.yt43 * tn;
        }
    }

    *iord += iclcn;

    if mdintg == 2 && y[(nibc - 1) * iy] * y[(nibc - 1) * iy + 1] < 0.0_f64 {
        *iord += 1;
    }

    // Calculate matching determinant (`shtint.c.d.f:179-223`).
    let detnrm = if ig == 1 {
        let n0 = nfit - 1;
        let n1 = nfit;
        *det = y[n0 * iy] * y[n1 * iy + 1] - y[n0 * iy + 1] * y[n1 * iy];
        danorm(&y[n0 * iy..], 2, ctx.cprcns.eprufl)
            * danorm(&y[n1 * iy..], 2, ctx.cprcns.eprufl)
    } else {
        let mut ds = [0.0_f64; 16];
        let mut j = 0_usize;
        for n in nfit..=nfit + 1 {
            let col_base = (n - 1) * iy;
            let mut l = 0_usize;
            for _k in 0..2 {
                for i in 0..4 {
                    let val = y[col_base + l];
                    ds[j * 4 + i] = val;
                    ds1[j * 4 + i] = val;
                    l += 1;
                }
                j += 1;
            }
        }
        let mut nrm = 1.0_f64;
        for j in 0..4 {
            nrm *= danorm(&ds[j * 4..], 4, ctx.cprcns.eprufl);
        }
        let mut dummy_b = [0.0_f64; 4];
        *det = leq(&mut ds, &mut dummy_b, 4, 0, 4, 4);
        nrm
    };

    if detnrm == 0.0_f64 {
        *icry = -1;
    } else {
        *ddsol = det.abs() / detnrm;
    }

    Ok(())
}

/// Integrate the oscillation equations for fixed `(sig, el)` by setting
/// boundary conditions via [`setbcs`] and integrating via [`shtint`], matching
/// `sigint` (`adipls/adipack.c/adipls/sigint.n.d.f:1-93`).
///
/// Emits [`AdiplsTapEvent::Det`] on exit.
///
/// # Errors
/// Propagates errors from [`setbcs`], [`shtint`] and, for `mdintg == 3`,
/// [`nrkint`](crate::adipls_nrkint::nrkint).
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn sigint(
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    mdintg: i32,
    nev1: i64,
    iasn: usize,
    ii: usize,
    ig: usize,
    initnr: &mut i32,
    nfit: usize,
    istsb1: &mut i32,
    isig: i32,
    det: &mut f64,
    ddsol: &mut f64,
    ds1: &mut [f64; 16],
    iord: &mut i32,
    icry: &mut i32,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
    observer: &mut impl AdiplsTapObserver,
) -> Result<(), AdiplsError> {
    // sigint.n.d.f:15-19
    let istnrk = i32::from(mdintg == 3);
    let icncbc = if nibc as i64 == nev1 && ctx.cincnt.irsevn < 3 {
        2
    } else {
        1
    };
    ctx.rhs.anres = if ctx.rhs.data[6] > 0.0_f64
        && ctx.rhs.data[6] < 1.0_f64
        && ii == 4
        && mdintg == 1
    {
        ctx.rhs.data[6]
    } else {
        0.0_f64
    };

    let mut nd = 0_usize;
    let mut ny = 0_usize;
    setbcs(
        x,
        y,
        iy,
        nn,
        nibc,
        icncbc,
        istsb1,
        ii,
        ig,
        &mut nd,
        &mut ny,
        isig,
        istnrk,
        aa,
        ctx.rhs,
        ctx.bcs,
        ctx.cincnt,
        ctx.csexpc,
        ctx.cnrkbc,
        ctx.kdgbcs,
        ctx.setbcs_saved,
    )?;
    ctx.rhs.anres = 0.0_f64;

    if mdintg == 3 {
        // sigint.n.d.f:42-49; `ncnorm` truncates the real expression.
        let ncnorm =
            (nibc as f64 + ctx.cincnt.fcnorm * ((nn - nibc) as f64)) as i64;
        if *initnr == 1 && ctx.cincnt.nnwwin == 0 {
            ctx.nrkint_state.nrkm.nrkwsp = 0;
        }
        let args = crate::adipls_nrkint::NrkintArgs {
            iy,
            nw1,
            nibc: nibc as i64,
            nn: nn as i64,
            nev1,
            iasn: iasn as i64,
            ii,
            initnr: *initnr,
            nfit: nfit as i64,
        };
        let cm = crate::adipls_nrkint::NrkintCommon {
            cnrkbc: &*ctx.cnrkbc,
            bcs: &*ctx.bcs,
            cprcns: ctx.cprcns,
            cincnt: &*ctx.cincnt,
            aa,
            rot: &*ctx.rot,
            csexpc: &*ctx.csexpc,
        };
        let o = crate::adipls_nrkint::nrkint(
            x,
            y,
            args,
            ncnorm,
            ctx.rhs,
            &cm,
            ctx.nrkint_state,
        )?;
        *det = o.det;
        *ddsol = o.ddsol;
        *icry = o.icry;
        *initnr = 0;
    } else {
        shtint(
            x, y, iy, nw1, nibc, nn, nev1, nd, ny, iasn, ii, ig, nfit, mdintg,
            det, ddsol, ds1, iord, icry, aa, ctx,
        )?;
    }

    observer.on_tap(AdiplsTapEvent::Det {
        sig: ctx.rhs.sig,
        det: *det,
        ddsol: *ddsol,
        iord: *iord,
        icry: *icry,
        nfit,
    });

    Ok(())
}
