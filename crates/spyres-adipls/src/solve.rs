// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS shooting, iteration, matching,
//! mode-order classification, and frequency-scanning routines (`#171`,
//! Package A2a):
//!
//! - [`shtint`] (`adipls/adipack.c/adipls/shtint.c.d.f`)
//! - [`sigint`] (`adipls/adipack.c/adipls/sigint.n.d.f`)
//! - [`mchcff`], [`mchcf1`] (`adipls/adipack.c/adipls/mchcff.d.f`)
//! - [`mchsol`] (`adipls/adipack.c/adipls/mchsol.n.d.f`)
//! - [`stevft`] (`adipls/adipack.c/adipls/stevft.n.d.f`)
//! - [`rsnfit`] (`adipls/adipack.c/adipls/rsnfit.n.d.f`)
//! - [`order`] (`adipls/adipack.c/adipls/order.d.f`) and [`takata`]
//!   (`adipls/adipack.c/adipls/takata.d.f`)
//! - [`signew`] (`adipls/adipack.c/adipls/signew.n.d.f`) and [`signw_pg`]
//!   (`adipls/adipack.c/adipls/sigscn.c.d.f`)
//! - [`sigitr`] (`adipls/adipack.c/adipls/sigitr.n.d.f`)
//! - [`sigitc`] (`adipls/adipack.c/adipls/sigitc.c.d.f`)
//! - [`sigsol`] (`adipls/adipack.c/adipls/sigsol.c.d.f`)
//! - [`sigscn`] (`adipls/adipack.c/adipls/sigscn.c.d.f`)
//! - [`setlog`] (`adipls/adipack.c/adipls/adipls.c.d.f:2095-2205`)

use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, libm_pow, powi_f90,
};

use crate::error::AdiplsError;
use crate::gensr::{leq, notwin};
use crate::model::AmdlAa;
use crate::print;
use crate::rhs::{
    danorm, geninh, sclasl, setbcs, sp_radial_eps, Cincnt, RhsDat,
};
use crate::tap::{
    AdiStatusLogEntry, AdiplsTapEvent, AdiplsTapObserver, SignwPgState,
    SigoutArgs, SigoutHandler, SolverContext,
};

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

/// Compute matching coefficients `c(1:4)` for one ignored equation `is`
/// (1-based `1..=4`) and fixed coefficient `js` (1-based `1..=4`), matching
/// `mchcf1` (`adipls/adipack.c/adipls/mchcff.d.f:72-149`).
///
/// `ds` is column-major `4x4`. Returns the residual norm `err` (`-1.0` when
/// singular).
#[must_use]
#[allow(clippy::similar_names)]
pub fn mchcf1(ds: &[f64; 16], c: &mut [f64; 4], is: usize, js: usize) -> f64 {
    let mut ds1 = *ds;
    let is0 = is - 1;
    let js0 = js - 1;

    for i in 0..4 {
        ds1[i * 4 + is0] = 0.0_f64;
        ds1[js0 * 4 + i] = 0.0_f64;
        c[i] = -ds[js0 * 4 + i];
    }
    ds1[js0 * 4 + is0] = 1.0_f64;
    c[js0] = 0.0_f64;

    let det = leq(&mut ds1, c, 4, 1, 4, 4);
    if det == 0.0_f64 {
        // `mchcff.d.f:141-146`: format 100 on `istdou`, and on `istdpr` when
        // it differs (no test for a positive `istdpr`). Fixed integer
        // formats cannot fail.
        let f100 = "(//' ***** in s/r mchcf1 determinant is zero',' for is, js =',2i5)";
        let items = [
            print::fi(i32::try_from(is).unwrap_or(i32::MAX)),
            print::fi(i32::try_from(js).unwrap_or(i32::MAX)),
        ];
        let (ou, pr) = (print::istdou(), print::istdpr());
        let _ = print::wfmt(ou, f100, &items);
        if pr != ou {
            let _ = print::wfmt(pr, f100, &items);
        }
        return -1.0_f64;
    }

    c[js0] = 1.0_f64;

    let mut cmax = 0.0_f64;
    let mut imax = 0_usize;
    for (i, &ci) in c.iter().enumerate() {
        let ca = ci.abs();
        // mchcff.d.f:119: `if(ca.lt.cmax) go to 30`, so a NaN `ca` falls
        // through and replaces `imax` and `cmax`.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let replace = !(ca < cmax);
        if replace {
            imax = i;
            cmax = ca;
        }
    }

    // `mchcff.d.o` (`mchcf1_`) +0x35a, +0x3af: `cimax` is the destination
    // of `cimax*c(i)` (#1606).
    let cimax = f_div_mesa(f64::from(1.0_f32), c[imax]);
    for ci in c.iter_mut() {
        *ci = f_mul_mesa(cimax, *ci);
    }

    // +0x493, +0x4a3: `c(j)` is the destination of the product and the
    // product of the sum, so `Inf*0` from an infinite `ds` is created here;
    // +0x4fa, +0x4fe and `sqrtsd` at +0x52d likewise.
    let mut err = 0.0_f64;
    for i in 0..4 {
        let mut ssi = 0.0_f64;
        for j in 0..4 {
            ssi = f_add_mesa(f_mul_mesa(c[j], ds[j * 4 + i]), ssi);
        }
        err = f_add_mesa(f_mul_mesa(ssi, ssi), err);
    }
    f_sqrt_mesa(err)
}

/// Select matching coefficients `c(1:4)` for the almost-singular `4x4` matrix
/// `ds`, matching `mchcff` (`adipls/adipack.c/adipls/mchcff.d.f:1-71`).
///
/// When `isetsl == 1`, searches all 16 `(is, js)` pairs and updates `*is` and
/// `*js` to the minimum-residual pair.
///
/// # Errors
/// [`AdiplsError::Solver`] when `is` or `js` is outside `1..=4` with
/// `isetsl != 1`: upstream then writes `ds1(is, i)` and `ds1(i, js)` outside
/// the array (`mchcff.d.f:99-100`), which is undefined (deferred issue
/// #1424).
pub fn mchcff(
    ds: &[f64; 16],
    c: &mut [f64; 4],
    is: &mut i32,
    js: &mut i32,
    isetsl: i32,
    err: &mut f64,
) -> Result<(), AdiplsError> {
    if isetsl != 1 {
        let (Some(isu), Some(jsu)) = (
            usize::try_from(*is).ok().filter(|v| (1..=4).contains(v)),
            usize::try_from(*js).ok().filter(|v| (1..=4).contains(v)),
        ) else {
            return Err(AdiplsError::Solver {
                routine: "mchcff",
                message: format!(
                    "is = {is}, js = {js} outside 1..=4 writes ds1 out of \
                     bounds (mchcff.d.f:99-100); upstream behaviour is \
                     undefined, deferred issue #1424"
                ),
            });
        };
        *err = mchcf1(ds, c, isu, jsu);
        return Ok(());
    }

    let mut ismin = 0_i32;
    let mut jsmin = 0_i32;
    let mut errmin = 0.0_f64;
    let mut c1 = [0.0_f64; 4];

    for is1 in 1..=4 {
        for js1 in 1..=4 {
            let e = mchcf1(ds, &mut c1, is1, js1);
            *err = e;
            if e < 0.0_f64 {
                continue;
            }
            if ismin > 0 && e > errmin {
                continue;
            }
            ismin = i32::try_from(is1).unwrap_or(1);
            jsmin = i32::try_from(js1).unwrap_or(1);
            errmin = e;
            *c = c1;
        }
    }

    if ismin == 0 {
        return Ok(());
    }

    *is = ismin;
    *js = jsmin;
    *err = errmin;
    if print::istdpr() > 0 {
        print::wfmt(
            print::istdpr(),
            "(//' error minimizing is, js =',2i5)",
            &[print::fi(*is), print::fi(*js)],
        )?;
    }
    Ok(())
}

/// Combine center- and surface-integrated shooting solutions at fitting point
/// `nfit`, matching `mchsol` (`adipls/adipack.c/adipls/mchsol.n.d.f:1-166`).
///
/// Emits [`AdiplsTapEvent::Match`] on normal completion.
///
/// For `moddet == 1` the determinant is analysed by
/// [`anldet`](crate::adipls_misc::anldet) (`mchsol.n.d.f:94`).
///
/// # Errors
/// Propagates errors from `mchcff` and `aa` row reads.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn mchsol(
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    iasn: usize,
    ii: usize,
    ig: usize,
    nfit: usize,
    npout: i32,
    imissl: &mut i32,
    imjssl: &mut i32,
    imstsl: i32,
    moddet: i32,
    det: &mut f64,
    ds1: &mut [f64; 16],
    aa: &AmdlAa,
    alb: f64,
    els: f64,
    icry: &mut i32,
    observer: &mut impl AdiplsTapObserver,
) -> Result<(), AdiplsError> {
    let (ou, pr) = (print::istdou(), print::istdpr());
    // `ndpout=iasn*max0(1,nnw/npout)` and the first printed point `nw11`
    // (`mchsol.n.d.f:50-57, 100-107`).
    let print_steps = |npout: i32| -> (usize, usize) {
        let nnw = i32::try_from(nn - nw1 + 1).unwrap_or(i32::MAX);
        let ndpout = iasn * usize::try_from((nnw / npout).max(1)).unwrap_or(1);
        let nw11 = if nw1 < nibc { nibc } else { nw1 + ndpout };
        (ndpout, nw11)
    };
    // One `(n, x(n), (y(i, n + shift), i=1, ni))` group.
    let row = |y: &[f64], n: usize, shift: usize, ni: usize| {
        let mut v = vec![
            print::fi(i32::try_from(n).unwrap_or(i32::MAX)),
            print::fr(x[n - 1]),
        ];
        let base = (n - 1 + shift) * iy;
        v.extend(y[base..base + ni].iter().map(|&t| print::fr(t)));
        v
    };
    // The degeneracy tables print `n = nfit-20, ..., nfit+20`
    // (`mchsol.n.d.f:37-38, 84-85`); outside the mesh upstream reads past
    // `x` and `y` (#169).
    let window_ok =
        nfit > 20 && nfit + 20 <= x.len() && (nfit + 20) * iy <= y.len();
    let window_err = || AdiplsError::Solver {
        routine: "mchsol",
        message: format!(
            "the diagnostic table for nfit = {nfit} reads past the mesh \
             (mchsol.n.d.f:37-38, 84-85, #169)"
        ),
    };
    if ig == 1 {
        let col_fit = (nfit - 1) * iy;
        let if_idx = usize::from(y[col_fit] == 0.0_f64);
        if y[col_fit + if_idx] == 0.0_f64 {
            // Diagnostic table of the zero solution (`mchsol.n.d.f:34-42`).
            if !window_ok {
                return Err(window_err());
            }
            let f132 = "(/(i5,0pf10.7,1p2e11.3))";
            let items: Vec<_> = ((nfit - 20)..=(nfit + 20))
                .flat_map(|n| row(&*y, n, 0, 2))
                .collect();
            print::wfmt(ou, f132, &items)?;
            if pr != ou && pr > 0 {
                print::wfmt(pr, f132, &items)?;
            }
            *icry = -1;
            return Ok(());
        }
        let c1 = y[nfit * iy + if_idx] / y[col_fit + if_idx];
        if npout > 0 && pr > 0 {
            let (ndpout, nw11) = print_steps(npout);
            print::wfmt(
                pr,
                "(//'  n,x,y(1-2):'//(i5,0pf10.7,1p2e11.3))",
                &row(&*y, nw1, 0, 2),
            )?;
            let a: Vec<_> = (nw11..=nfit)
                .step_by(ndpout)
                .flat_map(|n| row(&*y, n, 0, 2))
                .collect();
            print::wfmt(pr, "(/(i5,0pf10.7,1p2e11.3))", &a)?;
            let b: Vec<_> = (nfit..=nn)
                .step_by(ndpout)
                .flat_map(|n| row(&*y, n, 1, 2))
                .collect();
            print::wfmt(pr, "(/(i5,0pf10.7,1p2e11.3))", &b)?;
        }
        for n in nw1..=nfit {
            let base = (n - 1) * iy;
            y[base] *= c1;
            y[base + 1] *= c1;
        }
        for n in (nfit + 1)..=nn {
            let dst = (n - 1) * iy;
            let src = n * iy;
            y[dst] = y[src];
            y[dst + 1] = y[src + 1];
        }
    } else {
        let mut c = [0.0_f64; 4];
        mchcff(ds1, &mut c, imissl, imjssl, imstsl, det)?;
        if *det < 0.0_f64 {
            // Diagnostic table of the degenerate solution
            // (`mchsol.n.d.f:80-89`).
            if !window_ok {
                return Err(window_err());
            }
            let f120 = "(///1x,10(1h*),' degeneracy at fitting point. solution:'//(i5,0pf12.7,1p8e13.5))";
            let items: Vec<_> = ((nfit - 20)..=(nfit + 20))
                .flat_map(|n| row(&*y, n, 0, 8))
                .collect();
            print::wfmt(ou, f120, &items)?;
            if pr != ou && pr > 0 {
                print::wfmt(pr, f120, &items)?;
            }
            *icry = -1;
            return Ok(());
        }
        if moddet == 1 {
            // mchsol.n.d.f:50; anldet reads only aa(1,nfit) and aa(5,nfit).
            let mut aa_col = vec![0.0_f64; nfit * 10];
            aa_col[(nfit - 1) * 10] = aa.row(1)?[nfit - 1];
            aa_col[(nfit - 1) * 10 + 4] = aa.row(5)?[nfit - 1];
            crate::adipls_misc::anldet(
                ds1, &mut c, y, iy, &aa_col, 10, nn, nfit, alb, els,
            );
        }
        if pr > 0 {
            let items: Vec<_> = c.iter().map(|&t| print::fr(t)).collect();
            print::wfmt(pr, "(//'  c:',1p4e13.5)", &items)?;
        }
        if npout > 0 && pr > 0 {
            let (ndpout, nw11) = print_steps(npout);
            print::wfmt(
                pr,
                "(//'  n,x,y(1-8):'//(i5,0pf10.7,1p8e11.3))",
                &row(&*y, nw1, 0, 8),
            )?;
            let a: Vec<_> = (nw11..=nfit)
                .step_by(ndpout)
                .flat_map(|n| row(&*y, n, 0, 8))
                .collect();
            print::wfmt(pr, "(/(i5,0pf10.7,1p8e11.3))", &a)?;
            let b: Vec<_> = (nfit..=nn)
                .step_by(ndpout)
                .flat_map(|n| row(&*y, n, 1, 8))
                .collect();
            print::wfmt(pr, "(/(i5,0pf10.7,1p8e11.3))", &b)?;
        }
        // `fccan`, the cancellation factor (`mchsol.n.d.f:117-133`).
        let mut fccan = 0.0_f64;
        for n in nw1..=nfit {
            let base = (n - 1) * iy;
            for i in 0..4 {
                let yy1 = c[0] * y[base + i];
                let yy2 = c[1] * y[base + i + 4];
                if n > 1 {
                    fccan += (yy1 + yy2).abs()
                        / (yy1.abs() + yy2.abs() + 1.0e-10_f64);
                }
                y[base + i] = yy1 + yy2;
            }
        }
        for n in (nfit + 1)..=nn {
            let dst = (n - 1) * iy;
            let src = n * iy;
            for i in 0..4 {
                let yy1 = -c[2] * y[src + i];
                let yy2 = -c[3] * y[src + i + 4];
                y[dst + i] = yy1 + yy2;
                fccan +=
                    (yy1 + yy2).abs() / (yy1.abs() + yy2.abs() + 1.0e-10_f64);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let denom = (4 * nn) as f64;
        fccan /= denom;
        if fccan <= 1.0e-5_f64 {
            let f150 = "(//1x,10(1h*),' *** warning. cancellation factor =',1pe13.5,'  is dangerously small')";
            print::wfmt(ou, f150, &[print::fr(fccan)])?;
            if pr != ou && pr > 0 {
                print::wfmt(pr, f150, &[print::fr(fccan)])?;
            }
        } else if pr > 0 {
            print::wfmt(
                pr,
                "(/' cancellation factor =',1pe13.5)",
                &[print::fr(fccan)],
            )?;
        }
    }

    *icry = 0;
    let fit_base = (nfit - 1) * iy;
    let y_nfit = y[fit_base..fit_base + ii].to_vec();
    observer.on_tap(AdiplsTapEvent::Match { det: *det, y_nfit });
    Ok(())
}

/// Locate the inner evanescent transition index `nev1` (and optionally reset
/// `nfit` / `xfit1`), matching `stevft` (`adipls/adipack.c/adipls/stevft.n.d.f:1-152`).
///
/// All mesh indices (`nibc`, `nfit`, `nev1`) are 1-based.
///
/// # Errors
/// Propagates [`AdiplsError`] from `aa.get(...)`, and returns [`AdiplsError::Solver`]
/// when `xfit = -1` and `nev1` is outside `1..=nn` (`stevft.n.d.f:114`, #1423).
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_lines)]
pub fn stevft(
    x: &[f64],
    nn: usize,
    nibc: usize,
    nfit: &mut usize,
    iasn: usize,
    radial: bool,
    fulmod: bool,
    nev1: &mut i64,
    xfit1: &mut f64,
    aa: &AmdlAa,
    rhs: &RhsDat,
    cincnt: &Cincnt,
) -> Result<(), AdiplsError> {
    // `ifnev`: set only by the evanescent-region search; read at
    // `stevft.n.d.f:120` after `xfit.ne.-1`, which holds whenever the
    // search did not run with `nev1 > nibc`.
    let mut ifnev = 0_i32;
    if radial || cincnt.irsevn == -1 {
        *nev1 = nibc as i64;
    } else {
        *nev1 = *nfit as i64;
        if *nfit > 5 || cincnt.xfit != -1.0_f64 {
            let nsev = if fulmod { 5_usize } else { nibc };
            let nlev = if cincnt.xfit == -1.0_f64 || cincnt.irsevn >= 2 {
                nn
            } else {
                *nfit
            };
            for n in nsev..=nlev {
                *nev1 = n as i64;
                let a1 = aa.get(1, n - 1)?;
                let a2 = aa.get(2, n - 1)?;
                let a4 = aa.get(4, n - 1)?;
                let akr = (1.0_f64 - rhs.sig * a2 / (a1 * rhs.ell))
                    * (1.0_f64 - a1 * a4 / rhs.sig);
                if akr < f64::from(0.25_f32) && x[n - 1] >= cincnt.xmnevn {
                    ifnev = 1;
                    break;
                }
            }
        }
    }

    // stevft.n.d.f:90: `nev1 - nibc .le. 5`.
    let nibc_i = nibc as i64;
    if *nev1 - nibc_i <= 5 {
        *nev1 = nibc_i;
    }
    // stevft.n.d.f:95-100: signed integer arithmetic; for nn <= 30 this
    // makes nev1 <= 0, which is defined here and only read out of bounds
    // below (x(nfit) at :114, #1423) or in shtint (#1420).
    let nn_i = nn as i64;
    let (ou, pr) = (print::istdou(), print::istdpr());
    if *nev1 >= nn_i - 30 {
        let f110 = "(//' ***** Warning in s/r stevft. nev1 =',i5,' too close to surface'/'       nev1 reset to',i5/)";
        let items = [
            print::fi(i32::try_from(*nev1).unwrap_or(i32::MAX)),
            print::fi(i32::try_from(nn_i - 30).unwrap_or(i32::MAX)),
        ];
        print::wfmt(ou, f110, &items)?;
        if pr > 0 && pr != ou {
            print::wfmt(pr, f110, &items)?;
        }
        *nev1 = nn_i - 30;
    }
    // stevft.n.d.f:105-108 (Fortran `mod` and `/` truncate toward zero).
    let iasn_s = iasn as i64;
    if (*nev1 - nibc_i) % iasn_s != 0 {
        let nstp = (*nev1 - nibc_i) / iasn_s + 1;
        *nev1 = nibc_i + nstp * iasn_s;
    }
    if cincnt.xfit == -1.0_f64 {
        // stevft.n.d.f:113-114: nfit = nev1; xfit1 = x(nfit).
        let idx = usize::try_from(*nev1)
            .ok()
            .filter(|&i| i >= 1 && i <= nn)
            .ok_or_else(|| AdiplsError::Solver {
                routine: "stevft",
                message: format!(
                    "nfit = nev1 = {} reads x(nfit) outside the mesh \
                     (stevft.n.d.f:114); upstream behaviour is undefined, \
                     deferred issue #1423",
                    *nev1
                ),
            })?;
        *nfit = idx;
        *xfit1 = x[idx - 1];
        if pr > 0 {
            print::wfmt(
                pr,
                "(///' xfit = -1. nfit reset to',i5,' in s/r stevft')",
                &[print::fi(i32::try_from(idx).unwrap_or(i32::MAX))],
            )?;
        }
    }
    if *nev1 > nibc_i {
        // nev1 > nibc >= 1 here.
        let xev = x[*nev1 as usize - 1];
        let f130 = "(//' factor x**(l-1) taken out up to x =',f10.6/)";
        let f135 =
            "(' *** Warning: this was restricted by the fitting point.')";
        if pr > 0 {
            print::wfmt(pr, f130, &[print::fr(xev)])?;
        }
        if *nev1 == *nfit as i64 && cincnt.xfit != -1.0_f64 && ifnev == 0 {
            if pr != ou {
                print::wfmt(ou, f130, &[print::fr(xev)])?;
                print::wfmt(ou, f135, &[])?;
            }
            if pr > 0 {
                print::wfmt(pr, f135, &[])?;
            }
        } else if cincnt.irsevn >= 2 && *nev1 > *nfit as i64 {
            // stevft.n.d.f:126-131.
            *nfit = *nev1 as usize;
            *xfit1 = x[*nfit - 1];
            let f150 = "(/' *** Warning. fitting point reset to be at transition point'/'     New nfit, xfit =',i5,f10.5)";
            let items = [
                print::fi(i32::try_from(*nfit).unwrap_or(i32::MAX)),
                print::fr(*xfit1),
            ];
            print::wfmt(ou, f150, &items)?;
            if ou != pr && pr > 0 {
                print::wfmt(pr, f150, &items)?;
            }
        }
    } else if pr > 0 {
        print::wfmt(
            pr,
            "(//' integration of ordinary equations on whole',' interval'/)",
            &[],
        )?;
    }

    Ok(())
}

/// Shift the fitting point index `nfit` on convergence retry, matching
/// `rsnfit` (`adipls/adipack.c/adipls/rsnfit.n.d.f:1-68`) including the
/// default-real `0.05` arithmetic and `nint`.
///
/// Upstream has no clamp beyond `max0(10, .)` (odd retry, `rsnfit.n.d.f:29`),
/// `min0(., nn - 10)` (even retry, `rsnfit.n.d.f:31`) and
/// `min(nn - 10, max(10, .))` (`nftrcs != 0`, `rsnfit.n.d.f:52`).
///
/// # Errors
/// [`AdiplsError::Solver`] when the final `nfit` is outside `1..=nn`, where
/// upstream reads `x(nfit)` outside the mesh (`rsnfit.n.d.f:61`, #1397).
pub fn rsnfit(
    x: &[f64],
    nibc: usize,
    nn: usize,
    nfit: &mut usize,
    xfit1: &mut f64,
    nftcnt: &mut i32,
    nftrcs: i32,
) -> Result<(), AdiplsError> {
    let xfitst = *xfit1;
    rsnfit_xfitst(x, nibc, nn, nfit, xfit1, xfitst, nftcnt, nftrcs)
}

/// [`rsnfit`] with the `xfitst` argument that format 140 prints
/// (`rsnfit.n.d.f:62-66`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rsnfit_xfitst(
    x: &[f64],
    nibc: usize,
    nn: usize,
    nfit: &mut usize,
    xfit1: &mut f64,
    xfitst: f64,
    nftcnt: &mut i32,
    nftrcs: i32,
) -> Result<(), AdiplsError> {
    *nftcnt += 1;
    let nn_i = i64::try_from(nn).unwrap_or(i64::MAX);
    let mut nf = i64::try_from(*nfit).unwrap_or(i64::MAX);
    if nftrcs == 0 {
        if print::istdpr() > 0 {
            print::wlist(
                print::istdpr(),
                &[
                    print::fs("nftcnt, orig. nfit:"),
                    print::fi(*nftcnt),
                    print::fu(*nfit),
                ],
            )?;
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        {
            let step = (0.05_f32 * (*nftcnt as f32)) * (nn as f32);
            if *nftcnt % 2 == 1 {
                nf = ((nf as f32) - step).round() as i64;
                nf = nf.max(10);
            } else {
                nf = ((nf as f32) + step).round() as i64;
                nf = nf.min(nn_i - 10);
            }
        }
    } else {
        // rsnfit.n.d.f:38; `minsd` with destination `xfit1` (offset 0x217 of
        // `rsnfit_`): ties and NaN return `1 - xfit1`.
        let other = 1.0_f64 - *xfit1;
        let dx = 0.05_f64 * if *xfit1 < other { *xfit1 } else { other };
        if *nftcnt % 2 == 1 {
            *xfit1 -= f64::from(*nftcnt) * dx;
        } else {
            *xfit1 += f64::from(*nftcnt) * dx;
        }
        for (n0, &xn) in x.iter().take(nn).enumerate() {
            nf = i64::try_from(n0 + 1).unwrap_or(i64::MAX);
            if xn > *xfit1 {
                break;
            }
        }
        nf = (nn_i - 10).min(nf.max(10));
    }
    if (nf - i64::try_from(nibc).unwrap_or(0)) % 2 != 0 {
        nf += 1;
    }
    if nf < 1 || nf > nn_i || x.len() < nn {
        return Err(AdiplsError::Solver {
            routine: "rsnfit",
            message: format!(
                "nfit = {nf} is outside the mesh of {nn} points (rsnfit.n.d.f:61, #1397)"
            ),
        });
    }
    *nfit = usize::try_from(nf).unwrap_or(1);
    *xfit1 = x[*nfit - 1];
    print::ou_pr(
        "(//' Retry iteration, changing nfit to',i6/' Changing xfit from',f10.5,' to',f10.5)",
        &[print::fu(*nfit), print::fr(xfitst), print::fr(*xfit1)],
    )?;
    Ok(())
}

/// `nnmax` of `takata`'s static arrays (`adipls/adipack.c/adipls/adipls.c.d.incl:4`,
/// included at `takata.d.f:26`).
pub const TAKATA_NNMAX: usize = 20000;

/// Takata (2006) dipolar ($l = 1$) radial order classifier matching `takata`
/// (`adipls/adipack.c/adipls/takata.d.f:1-96`), on a fresh `yy` (the values
/// upstream's `save`d `.bss` storage holds in a first call).
///
/// # Errors
/// As [`takata_with_state`].
#[allow(clippy::too_many_arguments)]
pub fn takata(
    x: &[f64],
    y: &[f64],
    nn: usize,
    iasn: usize,
    data: &[f64; 8],
    aa: &AmdlAa,
    iy: usize,
    sig: f64,
    cgrav: f64,
) -> Result<i32, AdiplsError> {
    let mut yy = Vec::new();
    takata_with_state(x, y, nn, iasn, data, aa, iy, sig, cgrav, &mut yy)
}

/// Takata (2006) dipolar ($l = 1$) radial order classifier matching `takata`
/// (`adipls/adipack.c/adipls/takata.d.f:1-96`).
///
/// Preserves upstream's literal `pi = 3.141593_f64` (`takata.d.f:37`),
/// `powi_f90(data[1], 3)`, and `data[1].powi(2) -> data[1] * data[1]`.
///
/// `yy` is upstream's `save`d `yy(2, nnmax)` (`takata.d.f:29`), flat
/// column-major and kept by the caller between calls; an empty vector is
/// the zeroed `.bss` storage of the first call (ADIPLS is compiled without
/// `-finit-real`, `adipls/make/makefile_adipls:77-80`). Upstream sets
/// `yy(., n)` only at the points it visits (`takata.d.f:52-54`) and reads
/// `yy(., k + iasn)` at points it may not have set in this call (`iasn = 2`,
/// odd `k + iasn`, and `k + iasn = nn + 1`), so those reads return what the
/// storage holds from earlier calls, as here (#1398).
///
/// # Errors
/// Propagates [`AdiplsError`] from `aa.get(...)`, and returns
/// [`AdiplsError::Solver`] when `nn` or `nn - 1 + iasn` exceeds `nnmax`,
/// where upstream writes or reads past its static arrays (#1398, `#169`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn takata_with_state(
    x: &[f64],
    y: &[f64],
    nn: usize,
    iasn: usize,
    data: &[f64; 8],
    aa: &AmdlAa,
    iy: usize,
    sig: f64,
    cgrav: f64,
    yy: &mut Vec<f64>,
) -> Result<i32, AdiplsError> {
    #[allow(clippy::approx_constant)]
    const PI_TAKATA: f64 = 3.141_593_f64;
    if nn > TAKATA_NNMAX || nn + iasn > TAKATA_NNMAX + 1 {
        return Err(AdiplsError::Solver {
            routine: "takata",
            message: format!(
                "nn = {nn}, iasn = {iasn} index past yy(2, nnmax = \
                 {TAKATA_NNMAX}) (takata.d.f:26-29, 52-54, 63-64); upstream \
                 behaviour is undefined (#1398)"
            ),
        });
    }
    if yy.len() != 2 * TAKATA_NNMAX {
        yy.clear();
        yy.resize(2 * TAKATA_NNMAX, 0.0_f64);
    }
    let g = cgrav;
    let r3 = powi_f90(data[1], 3);
    let r2 = data[1] * data[1];

    for n in 1..=nn {
        if n == 1 || (n - 2) % iasn == 0 {
            let n0 = n - 1;
            let a1 = aa.get(1, n0)?;
            let a5 = aa.get(5, n0)?;
            let rho_n = data[0] * a1 * a5 / (4.0_f64 * PI_TAKATA * r3);
            let j_n = 1.0_f64 - a5 / 3.0_f64;
            let gr_n = g * a1 * x[n0] * data[0] / r2;
            if x[n0] > 0.0_f64 {
                let y_base = n0 * iy;
                let dphipdr_n = -(gr_n / x[n0])
                    * (y[y_base + 3] - y[y_base + 2])
                    - (y[y_base + 2]
                        * g
                        * data[1]
                        * 4.0_f64
                        * PI_TAKATA
                        * rho_n);
                let t2_n = -y[y_base + 2] / (3.0_f64 * x[n0])
                    - dphipdr_n / (3.0_f64 * gr_n);
                yy[2 * n0] = (j_n * y[y_base] / x[n0]) + t2_n;
                yy[2 * n0 + 1] = j_n * y[y_base + 1] * g * data[0] * sig
                    / (2.0_f64 * gr_n * r2)
                    + j_n * y[y_base + 2] / x[n0]
                    + t2_n;
            }
        }
    }

    if x[0] == 0.0_f64 {
        yy[0] = yy[2];
        yy[1] = yy[3];
    }

    let mut iordp = 0_i32;
    let mut iordg = 0_i32;
    for k in 1..nn {
        if k == 1 || (k - 2) % iasn == 0 {
            let k0 = k - 1;
            let k1 = k0 + iasn;
            let phx1 = yy[2 * k0];
            let phy1 = yy[2 * k0 + 1];
            let phx2 = yy[2 * k1];
            let phy2 = yy[2 * k1 + 1];
            let dfyy = phx2 * phy1 - phx1 * phy2;
            if phx1 * phx2 <= 0.0_f64 && dfyy < 0.0_f64 {
                iordp += 1;
            } else if phx1 * phx2 <= 0.0_f64 && dfyy > 0.0_f64 {
                iordg += 1;
            }
        }
    }

    Ok(if iordp >= iordg {
        iordp - iordg + 1
    } else {
        iordp - iordg
    })
}

/// Local `save`d storage of `order` (`order.d.f:64`): `irsor1` keeps its
/// value between calls, and label 25 reads it when `mdintg == 2` skips the
/// assignment (`order.d.f:88-93`, label 25 at `:236-238`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrderState {
    /// `irsor1` of the previous call (zero before the first).
    pub irsor1: i32,
    /// `takata`'s `save`d `yy(2, nnmax)` (`takata.d.f:29`), flat
    /// column-major; empty before the first call (zeroed `.bss`).
    pub takata_yy: Vec<f64>,
}

fn order_past_end(what: &str, lines: &str, issue: &str) -> AdiplsError {
    AdiplsError::Solver {
        routine: "order",
        message: format!(
            "{what} reads past the end of the solution array (order.d.f:{lines}); \
             upstream behaviour is undefined, deferred issue {issue}"
        ),
    }
}

/// Compute mode radial order `iord` using Scuflaire, Lee, or Takata
/// classification, matching `order` (`adipls/adipack.c/adipls/order.d.f:1-293`).
///
/// `y` is column-major `(iy, nn+1)`. `iprint == -1` skips the whole
/// classification (`order.d.f:70`) and goes to the printing of label 30,
/// which is [`order_print`].
///
/// # Errors
/// Propagates [`AdiplsError`] from [`takata`], and returns an error where the
/// upstream scan reads beyond `y`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::cast_possible_wrap
)]
pub fn order(
    x: &[f64],
    y: &[f64],
    data: &[f64; 8],
    aa: &AmdlAa,
    el: f64,
    sig: f64,
    icow: i32,
    irsord: i32,
    iy: usize,
    iord: &mut i32,
    nn: usize,
    iasn: usize,
    mdintg: i32,
    iprint: i32,
    st: &mut OrderState,
    eprufl: f64,
    cgrav: f64,
) -> Result<(), AdiplsError> {
    // order.d.f:70: iprint == -1 goes to label 30, which only prints.
    if iprint == -1 {
        return Ok(());
    }
    if mdintg != 2 {
        if irsord == 20 && (el - 1.0_f64).abs() <= 1.0e-10_f64 {
            *iord = takata_with_state(
                x,
                y,
                nn,
                iasn,
                data,
                aa,
                iy,
                sig,
                cgrav,
                &mut st.takata_yy,
            )?;
            if print::istdpr() > 0 {
                print::wfmt(
                    print::istdpr(),
                    "(/' Use Takata/Dogan order')",
                    &[],
                )?;
            }
            return Ok(());
        }
        st.irsor1 = if ((el - 1.0_f64).abs() > 1.0e-10_f64
            && (!(-11..=11).contains(&irsord)))
            || icow != 0
        {
            0
        } else {
            irsord
        };
        let irsor1 = st.irsor1;
        if irsor1 > 10 && print::istdpr() > 0 {
            print::wlist(print::istdpr(), &[print::fs("Using Lee scheme")])?;
        }
        // order.d.f:101; the `max` operand order follows the reference
        // object's `maxsd` (|y(1,nn)| is the destination).
        let last = nn
            .checked_sub(1)
            .ok_or_else(|| order_past_end("phxmin", "101", "#1418"))?;
        let a1 = y
            .get(last * iy)
            .ok_or_else(|| order_past_end("phxmin", "101", "#1418"))?
            .abs();
        let a3 = y
            .get(last * iy + 2)
            .ok_or_else(|| order_past_end("phxmin", "101", "#1418"))?
            .abs();
        let phxmin = eprufl * if a1 > a3 { a1 } else { a3 };

        let mut ns = if x[0] == 0.0_f64 { 2_usize } else { 1_usize };
        let nsr = if data[6] < 0.0_f64 { nn } else { nn - 1 };
        if (nsr as i64 - ns as i64) % (iasn as i64) != 0 {
            // `100 format` (`order.d.f:119-123, 281-283`).
            let f100 = "(/' **** error in s/r order.',' number of steps is not integral multiplum of iasn'/'            nn, nsr, nc, iasn =',4i6)";
            let items = [
                print::fi(i32::try_from(nn).unwrap_or(i32::MAX)),
                print::fi(i32::try_from(nsr).unwrap_or(i32::MAX)),
                print::fi(i32::try_from(ns).unwrap_or(i32::MAX)),
                print::fi(i32::try_from(iasn).unwrap_or(i32::MAX)),
            ];
            let (ou, pr) = (print::istdou(), print::istdpr());
            print::wfmt(ou, f100, &items)?;
            if ou != pr && pr > 0 {
                print::wfmt(pr, f100, &items)?;
            }
            return Ok(());
        }
        while y
            .get((ns - 1) * iy)
            .ok_or_else(|| order_past_end("scan", "127-130", "#1418"))?
            .abs()
            <= phxmin
        {
            ns += iasn;
        }

        let (ncase, mut iphx) = if irsor1 < -10 {
            (2_usize, 2_i32)
        } else if irsor1 > 10 {
            (1_usize, 2_i32)
        } else {
            (1_usize, 1_i32)
        };
        let col = |n: usize| -> Result<&[f64], AdiplsError> {
            y.get((n - 1) * iy..(n - 1) * iy + 3)
                .ok_or_else(|| order_past_end("mesh point", "127-130", "#1418"))
        };
        let mut iordst = [0_i32; 2];
        for slot in iordst.iter_mut().take(ncase) {
            let c = col(ns)?;
            let mut phx2 = if iphx == 1 { c[0] } else { c[0] - c[2] };
            let mut phy2 = c[1];
            let mut iordp = i32::from(phx2 * phy2 < 0.0_f64 && irsor1 <= 10);
            let mut iordg = 0_i32;
            // order.d.f:181: `ns` itself advances, so a second case starts
            // one step further on.
            ns += iasn;
            let mut n = ns;
            while n <= nsr {
                let phx1 = phx2;
                let phy1 = phy2;
                let c = col(n)?;
                phx2 = if iphx == 1 { c[0] } else { c[0] - c[2] };
                phy2 = c[1];
                if phx2.abs() >= phxmin && phx1 * phx2 <= 0.0_f64 {
                    let phy2m = (phx1 * phy2 - phx2 * phy1) / (phx1 - phx2);
                    let dfyy = phy2m * (phx2 - phx1);
                    if dfyy < 0.0_f64 {
                        iordp += 1;
                    } else if dfyy > 0.0_f64 {
                        iordg += 1;
                    }
                }
                n += iasn;
            }
            *slot = if iphx == 2 && iordp >= iordg {
                iordp - iordg + 1
            } else {
                iordp - iordg
            };
            iphx = 1;
        }
        if ncase == 2 && iordst[0] != iordst[1] && print::istdpr() > 0 {
            print::wfmt(
                print::istdpr(),
                "(/' **** warning in s/r order. original order =',i4,' Lee order =',i4)",
                &[print::fi(iordst[1]), print::fi(iordst[0])],
            )?;
        }
        *iord = iordst[0];
    }
    // Label 25 (order.d.f:236-238) uses the saved `irsor1`.
    let irsor1 = st.irsor1;
    if (1..=10).contains(&irsor1)
        && el == 1.0_f64
        && icow <= 1
        && (0..=irsor1).contains(iord)
    {
        *iord += 1;
        if print::istdpr() > 0 {
            print::wfmt(
                print::istdpr(),
                "(//' ***** in s/r order, order has been incremented',' by 1 to',i4,' for l =',f6.1)",
                &[print::fi(*iord), print::fr(el)],
            )?;
        }
    }
    Ok(())
}

/// Label 30 of `order` (`order.d.f:240-279`): print the order of the mode,
/// for `iprint` 1 or -1 (the call of `sigout`, `sigout.c.d.f:199-200`).
///
/// # Errors
/// The gfortran runtime errors of the formatted writes.
pub(crate) fn order_print(
    el: f64,
    iord: i32,
    iprint: i32,
    irotsl: i32,
    em: f64,
) -> Result<(), AdiplsError> {
    let pr = print::istdpr();
    // `ial=el`, `iam=nint(em)`.
    #[allow(clippy::cast_possible_truncation)]
    let ial = el as i32;
    if (iprint != 1 && iprint != -1) || pr <= 0 {
        return Ok(());
    }
    let rot = irotsl == 1;
    let iam = if rot { crate::print::nint(em) } else { 0 };
    if iord == 0 {
        if rot {
            print::wfmt(
                pr,
                "(///' this is an f(l =',i4,', m =',i4,') mode')",
                &[print::fi(ial), print::fi(iam)],
            )?;
        } else {
            print::wfmt(
                pr,
                "(///' this is an f(l =',i4,') mode')",
                &[print::fi(ial)],
            )?;
        }
        return Ok(());
    }
    let (mtype, iord1) = if iord < 0 { ("g", -iord) } else { ("p", iord) };
    let items_rot = [
        print::fs(mtype),
        print::fi(iord1),
        print::fi(ial),
        print::fi(iam),
    ];
    match (iord1 < 100, rot) {
        (true, false) => print::wfmt(
            pr,
            "(///' this is a ',a1,i2,'(l =',i4,') mode')",
            &items_rot[..3],
        ),
        (true, true) => print::wfmt(
            pr,
            "(///' this is a ',a1,i2,'(l =',i4,', m =',i4,') mode')",
            &items_rot,
        ),
        (false, false) => print::wfmt(
            pr,
            "(///' this is a ',a1,i4,'(l =',i4,') mode')",
            &items_rot[..3],
        ),
        (false, true) => print::wfmt(
            pr,
            "(///' this is a ',a1,i4,'(l =',i4,', m =',i4,') mode')",
            &items_rot,
        ),
    }
}

/// Step trial squared frequency $\sigma^2$ from the previous value
/// (`signew` for `itrsig = 1`, `adipls/adipack.c/adipls/signew.n.d.f:92-141`).
/// The modes that read trial frequencies from a summary file
/// (`|itrsig| >= 2`) are [`signew_full`](crate::adipls_signew::signew_full).
///
/// `sign_saved` receives the value upstream stores in its `save`d `sign`
/// (`signew.n.d.f:68,92-141`) before the window test, so a later call that
/// returns the saved `sign` sees it (`:243-265`); it is left untouched when
/// `nsig` is out of range, as upstream returns before assigning `sign`.
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when upstream leaves its function value
/// unset (`icry = -1`, see `signew_unset_error`).
#[allow(clippy::similar_names)]
pub fn signew(
    nsig: i32,
    sigp: f64,
    dfsig: f64,
    sgtrw1: f64,
    sgtrw2: f64,
    icry: &mut i32,
    sign_saved: &mut Option<f64>,
) -> Result<f64, AdiplsError> {
    *icry = 1;

    let sign = if nsig == 1 {
        sigp + dfsig
    } else if nsig == 2 || nsig == 3 {
        let isig = if sigp < 0.0_f64 { -1.0_f64 } else { 1.0_f64 };
        let mut s = f_sqrt_mesa(isig * sigp);
        if nsig == 2 {
            s += dfsig;
        } else {
            s /= 1.0_f64 + dfsig * s;
        }
        isig * s * s
    } else {
        *icry = -1;
        return Err(signew_unset_error());
    };
    *sign_saved = Some(sign);

    if notwin(sgtrw1, sgtrw2, sign) {
        *icry = -1;
        Err(signew_unset_error())
    } else {
        Ok(sign)
    }
}

/// `signew` leaves its function value unset when it sets `icry = -1`
/// (`signew.n.d.f:119-135`: `nsig` out of range or `sigma**2` outside the
/// window); every caller assigns and then uses it (`adipls.c.d.f:1837`,
/// `:1976`, `:1980`, `:1999`, `:2003`; `sigscn.c.d.f:177`). The value
/// is undefined upstream (deferred issues #1465 and #1421).
fn signew_unset_error() -> AdiplsError {
    AdiplsError::Solver {
        routine: "signew",
        message: "signew returned an unset value with icry = -1 \
                  (signew.n.d.f:119-135); upstream behaviour is undefined, \
                  deferred issues #1465, #1421"
            .to_string(),
    }
}

/// Mixed p/g-mode frequency scan stepping function (`nsig == 4`), matching
/// `signw_pg` (`adipls/adipack.c/adipls/sigscn.c.d.f:443-480`).
#[must_use]
#[allow(clippy::similar_names)]
pub fn signw_pg(
    sig1: f64,
    sig2: f64,
    iscan: i32,
    isig: i32,
    icry: &mut i32,
    state: &mut SignwPgState,
) -> f64 {
    const SIGC: f64 = 4.0_f64;

    if isig <= 2 {
        let iscan1 = f64::from(iscan - 1);
        state.beta = (f_sqrt_mesa(sig2) - f_sqrt_mesa(sig1)
            + SIGC
                * (1.0_f64 / f_sqrt_mesa(sig1) - 1.0_f64 / f_sqrt_mesa(sig2)))
            / iscan1;
        state.gamma =
            (SIGC / f_sqrt_mesa(sig1) - f_sqrt_mesa(sig1)) / state.beta;
        state.bsigc = 4.0_f64 * SIGC / (state.beta * state.beta);
    }

    let disig = f64::from(isig - 1) - state.gamma;
    let sign = 0.5_f64
        * state.beta
        * (disig + f_sqrt_mesa(disig * disig + state.bsigc));
    *icry = 0;
    sign * sign
}

/// Secant iteration for dimensionless squared frequency $\sigma^2$, matching
/// `sigitr` (`adipls/adipack.c/adipls/sigitr.n.d.f:1-243`).
///
/// # Errors
/// Propagates errors from [`stevft`] and [`sigint`].
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub fn sigitr(
    sig: &mut f64,
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    mdintg: i32,
    nev1: &mut i64,
    iasn: usize,
    ii: usize,
    ig: usize,
    ifrich: i32,
    nfit: &mut usize,
    istsb1: &mut i32,
    iscan: i32,
    xfit1: &mut f64,
    det: &mut f64,
    ddsig: &mut f64,
    ddsol: &mut f64,
    ds1: &mut [f64; 16],
    iord: &mut i32,
    icry: &mut i32,
    isolcv: &mut i32,
    isigcv: &mut i32,
    istatus: &mut i32,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
    observer: &mut impl AdiplsTapObserver,
) -> Result<(), AdiplsError> {
    let radial = ctx.rhs.el <= sp_radial_eps();
    let fulmod = nibc == 2;

    *isolcv = 1;
    *isigcv = 1;
    *det = 0.0_f64;
    let mut detp;

    if ifrich != 2 && (iscan <= 1 || ctx.cincnt.irsevn >= 1) {
        ctx.rhs.els = ctx.rhs.ell / *sig;
        ctx.rhs.sig = *sig;
        stevft(
            x, nn, nibc, nfit, iasn, radial, fulmod, nev1, xfit1, aa, ctx.rhs,
            ctx.cincnt,
        )?;
    }

    let mut initnr = 1_i32;
    let (ou, pr) = (print::istdou(), print::istdpr());
    if pr > 0 {
        print::wfmt(pr, "(/)", &[])?;
    }
    let mut isig = -1_i32;
    let mut dsig = 0.0_f64;
    // `sigp`, set at the first step (`sigitr.n.d.f:118`) and printed by
    // format 119.
    let mut sigp = 0.0_f64;

    loop {
        isig += 1;
        detp = *det;
        ctx.rhs.els = ctx.rhs.ell / *sig;
        ctx.rhs.sig = *sig;

        sigint(
            x,
            y,
            iy,
            nw1,
            nibc,
            nn,
            mdintg,
            *nev1,
            iasn,
            ii,
            ig,
            &mut initnr,
            *nfit,
            istsb1,
            isig,
            det,
            ddsol,
            ds1,
            iord,
            icry,
            aa,
            ctx,
            observer,
        )?;

        if *icry < 0 {
            return Ok(());
        }

        if pr > 0 {
            if mdintg == 2 {
                print::wfmt(
                    pr,
                    "(' isig,sig,det,det/detnrm,order:',i3,f16.9,1p2e11.3,i8)",
                    &[
                        print::fi(isig),
                        print::fr(*sig),
                        print::fr(*det),
                        print::fr(*ddsol),
                        print::fi(*iord),
                    ],
                )?;
            } else {
                print::wfmt(
                    pr,
                    "(' isig,sig,det,det/detnrm:',i4,f17.10,1p2e11.3)",
                    &[
                        print::fi(isig),
                        print::fr(*sig),
                        print::fr(*det),
                        print::fr(*ddsol),
                    ],
                )?;
            }
        }

        if ctx.cincnt.itmax == 0 {
            if *ddsol >= ctx.cincnt.epssol {
                print::ou_pr(
                    "(//' **** solution discontinuous for',' itmax = 0')",
                    &[],
                )?;
                *isolcv = -1;
                *isigcv = -1;
            }
            break;
        }

        if isig == 0 {
            sigp = *sig;
            dsig = ctx.cincnt.fsig * sigp;
            *sig = sigp + dsig;
            ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
            continue;
        }

        if (detp - *det).abs() <= ctx.cprcns.epsprc * detp.abs() {
            print::ou_pr(
                "(//' ********** no change in det in s/r adipls.'/12x,'det, detp =',1p2e23.15/12x,'sig, sigp =',2e23.15)",
                &[print::fr(*det), print::fr(detp), print::fr(*sig), print::fr(sigp)],
            )?;
            dsig = 0.0_f64;
            *isolcv = -1;
            *isigcv = -1;
        } else {
            dsig = dsig * *det / (detp - *det);
        }

        *ddsig = (dsig / *sig).abs();
        if *ddsig >= ctx.cincnt.dsigmx {
            dsig = ctx.cincnt.dsigmx.abs().copysign(dsig) * sig.abs();
            *ddsig = ctx.cincnt.dsigmx;
        }
        *sig += dsig;
        ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)

        if *ddsig > ctx.cincnt.eps {
            if isig < ctx.cincnt.itmax {
                continue;
            }
            *isigcv = -1;
            *isolcv = -1;
            *istatus = 1;
            print::ou_pr(
                "(//1x,10(1h*),'  iteration unconverged. dsig =',1pe13.5,' .gt.  eps =',e13.5)",
                &[print::fr(*ddsig), print::fr(ctx.cincnt.eps)],
            )?;
            break;
        }

        if *ddsol < ctx.cincnt.epssol {
            break;
        }

        if *ddsig > ctx.cprcns.epsprc && isig < ctx.cincnt.itmax {
            continue;
        }

        print::ou_pr(
            "(//1x,10(1h*),' ddsig =',1pe13.5,' has converged,',' but ddsol =',e13.5,' .gt. epssol =',e13.5/11x,' eigenfunction may be inaccurate')",
            &[print::fr(*ddsig), print::fr(*ddsol), print::fr(ctx.cincnt.epssol)],
        )?;
        *isolcv = -1;
        *istatus = 2;
        break;
    }

    if pr != ou && *isigcv == 1 {
        print::wfmt(
            ou,
            "(' Iteration converged after ',i3,' steps.    sigma**2 =',1pe12.4)",
            &[print::fi(isig), print::fr(*sig)],
        )?;
    }
    Ok(())
}

/// Bit pattern marking `sigitc`'s `ds1` as never written by `shtint`: a
/// signalling NaN payload that IEEE arithmetic never produces (#169).
const DS1_UNWRITTEN_BITS: u64 = 0x7FF0_0000_0D51_0001;

/// Iteration driver with fitting-point retries (`rsnfit`), solution matching
/// (`mchsol`), and evanescent interior rescaling (`sclasl`), matching `sigitc`
/// (`adipls/adipack.c/adipls/sigitc.c.d.f:1-114`).
///
/// Emits [`AdiplsTapEvent::Itc`] on exit.
///
/// # Errors
/// Propagates errors from [`sigitr`] and [`mchsol`].
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_lines)]
pub fn sigitc(
    sig: &mut f64,
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    mdintg: i32,
    nev1: &mut i64,
    iasn: usize,
    ii: usize,
    ig: usize,
    ifrich: i32,
    nfit: &mut usize,
    istsb1: &mut i32,
    iscan: i32,
    xfit1: &mut f64,
    ddsig: &mut f64,
    ddsol: &mut f64,
    iord: &mut i32,
    icry: &mut i32,
    isolcv: &mut i32,
    isigcv: &mut i32,
    istatus: &mut i32,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
    observer: &mut impl AdiplsTapObserver,
) -> Result<(), AdiplsError> {
    let radial = ctx.rhs.el <= sp_radial_eps();
    let nftrcs = ctx.cincnt.nftmax / 10;
    let nftmx1 = ctx.cincnt.nftmax % 10;

    let mut nftcnt = 0_i32;
    let nfitst = *nfit;
    let sigst = *sig;
    *xfit1 = x[nfitst - 1];
    let xfitst = *xfit1;
    // `ds1(4,5)` is an unsaved, uninitialised local (`sigitc.c.d.f:29`);
    // only `shtint` writes it, for `ig /= 1` (`shtint.c.d.f:196-204`). The
    // sentinel marks "never written" so that reading it is an explicit error.
    let mut ds1 = [f64::from_bits(DS1_UNWRITTEN_BITS); 16];
    let mut det = 0.0_f64;

    loop {
        sigitr(
            sig, x, y, iy, nw1, nibc, nn, mdintg, nev1, iasn, ii, ig, ifrich,
            nfit, istsb1, iscan, xfit1, &mut det, ddsig, ddsol, &mut ds1, iord,
            icry, isolcv, isigcv, istatus, aa, ctx, observer,
        )?;

        if *isigcv == 1 && *isolcv == 1 {
            break;
        }
        if nftcnt <= nftmx1 {
            rsnfit_xfitst(
                x,
                nibc,
                nn,
                nfit,
                xfit1,
                xfitst,
                &mut nftcnt,
                nftrcs,
            )?;
            *sig = sigst;
            ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
            *istatus = 3;
            continue;
        }
        print::ou_pr(
            "(//' ***** Convergence failed after ',i3,' attempts to change nfit'/'       Give up.')",
            &[print::fi(nftmx1)],
        )?;
        *istatus = if *isigcv == -1 { 1 } else { 2 };
        break;
    }

    if mdintg != 3 {
        if ig != 1 && ds1.iter().all(|v| v.to_bits() == DS1_UNWRITTEN_BITS) {
            // `shtint` left through its `icry = -1` exit (`shtint.c.d.f:60-79`)
            // before setting `ds1`, and `mchsol` (`sigitc.c.d.f:98`,
            // `mchsol.n.d.f:78`) reads the uninitialised stack array (#169).
            return Err(AdiplsError::Solver {
                routine: "sigitc",
                message: "mchsol would read ds1, which shtint never set in \
                          this call; upstream reads uninitialised stack \
                          memory (sigitc.c.d.f:29, mchsol.n.d.f:78, #169)"
                    .to_string(),
            });
        }
        let moddet = ctx.cincnt.moddet;
        let imstsl = ctx.cincnt.imstsl;
        mchsol(
            x,
            y,
            iy,
            nw1,
            nibc,
            nn,
            iasn,
            ii,
            ig,
            *nfit,
            ctx.npout,
            &mut ctx.cincnt.imissl,
            &mut ctx.cincnt.imjssl,
            imstsl,
            moddet,
            &mut det,
            &mut ds1,
            aa,
            ctx.rhs.alb,
            ctx.rhs.els,
            icry,
            observer,
        )?;
    }

    if *nev1 > nibc as i64 && !radial {
        sclasl(
            x,
            y,
            iy,
            nn,
            ii,
            *nev1 as usize,
            nw1,
            ctx.rhs.el,
            ctx.cincnt.iplneq,
            ctx.xlmult_cache,
        );
    }

    observer.on_tap(AdiplsTapEvent::Itc {
        sig: *sig,
        ddsig: *ddsig,
        ddsol: *ddsol,
        xfit1: *xfit1,
        nfit: *nfit,
        iord: *iord,
        icry: *icry,
        isolcv: *isolcv,
        isigcv: *isigcv,
        istatus: *istatus,
    });

    Ok(())
}

/// Record a convergence/diagnostic entry matching `setlog`
/// (`adipls/adipack.c/adipls/adipls.c.d.f:2095-2205`).
#[allow(clippy::too_many_arguments)]
pub fn setlog(
    istatus: i32,
    el: f64,
    iord: i32,
    iordtr: i32,
    iord1: i32,
    iord2: i32,
    dsolrc: f64,
    dsig1: f64,
    dsig2: f64,
    sig: f64,
    ddsig: f64,
    ddsol: f64,
    xfit1: f64,
    xfitst: f64,
    perfac: f64,
    epsufl: f64,
    log: &mut Vec<AdiStatusLogEntry>,
) {
    // `maxsd` with destination `abs(sig)` (offset 0x9ef4 of `setlog_`).
    let sa = sig.abs();
    let per = perfac / f_sqrt_mesa(if sa > epsufl { sa } else { epsufl });
    let anu = 16666.667_f64 / per;
    log.push(AdiStatusLogEntry {
        istatus,
        el,
        iord,
        per_min: per,
        nu_uhz: anu,
        sig,
        ddsig,
        ddsol,
        xfit1,
        xfitst,
        iord1,
        iord2,
        dsolrc,
        dsig1,
        dsig2,
        iordtr,
    });
}

/// Values `sigsol` keeps between calls (`save`, `sigsol.c.d.f:65`): the
/// retry counters of the Richardson loop, and the stored solution `yri`
/// (`common/yyyyri/`). Upstream sets `i_dsigremax = 3` only when a call
/// ends, so the first call starts with both counters at zero.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SigsolState {
    /// `i_dsigre`.
    pub i_dsigre: i32,
    /// `i_dsigremax`.
    pub i_dsigremax: i32,
    /// `dsig`, the last `gravpo` correction (`sigsol.c.d.f:142-286`); a
    /// `gravpo` error return leaves it holding the previous value (#1422).
    pub dsig: f64,
    /// `dsig1` (`sigsol.c.d.f:218-221`).
    pub dsig1: f64,
    /// `dsig2` (`sigsol.c.d.f:283-286`).
    pub dsig2: f64,
    /// `dsolrc`, returned by `testri` (`sigsol.c.d.f:300-302`).
    pub dsolrc: f64,
    /// `iord1` (`sigsol.c.d.f:228`).
    pub iord1: i32,
    /// `iord2` (`sigsol.c.d.f:255`).
    pub iord2: i32,
}

/// Copies the `aa` rows that upstream reads into a flat `(10, nn)` array; the
/// other rows stay zero and are never read. Rows 6 to 9 are unset after
/// `store_amdl` (#479), so only the rows the callee uses may be requested:
/// `gravpo` reads 1, 2, 4, 5 and 10 (`gravpo.n.d.f:94-95`, `:127`, `:162`,
/// `:172`; the row 1 to 5 `write(81,...)` at `:183` is a diagnostic, omitted)
/// and `testri` reads 1 and 5 (`adipls.c.d.f:2246`, `:2261`).
fn aa_flat10(aa: &AmdlAa, rows: &[usize]) -> Result<Vec<f64>, AdiplsError> {
    let nn = aa.nn();
    let mut out = vec![0.0_f64; 10 * nn];
    for &r in rows {
        let row = aa.row(r)?;
        for n in 0..nn {
            out[n * 10 + r - 1] = row[n];
        }
    }
    Ok(out)
}

/// Solve for an eigenfrequency and eigenfunction from a trial $\sigma^2$,
/// matching `sigsol` (`adipls/adipack.c/adipls/sigsol.c.d.f:1-470`),
/// including Richardson extrapolation (`iriche == 1`) and the Cowling
/// variants (`icow` 1 to 3). The `write` diagnostics are omitted.
///
/// `y` is column-major `(iy, nn + 1)`.
///
/// # Errors
/// Propagates errors from [`sigitc`], [`order`], [`rsnfit`] and the model
/// rows read for `gravpo` and `testri`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity,
    unused_assignments,
    clippy::float_cmp,
    clippy::cast_precision_loss
)]
pub fn sigsol(
    sig: &mut f64,
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    nnw: usize,
    mdintg: i32,
    nev1: &mut i64,
    nfit: &mut usize,
    istsb1: &mut i32,
    iscan: i32,
    iord: &mut i32,
    icry: &mut i32,
    isolcv: &mut i32,
    isigcv: &mut i32,
    sigtst: &mut f64,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
    observer: &mut impl AdiplsTapObserver,
) -> Result<(), AdiplsError> {
    let dsigre0 = ctx.cincnt.dsigre;
    let mut istatus = 0_i32;
    let nftrcs = ctx.cincnt.nftmax / 10;
    let nftmx1 = ctx.cincnt.nftmax % 10;
    let radial = ctx.rhs.el <= sp_radial_eps();
    let mut nftcnt = 0_i32;

    let nfitst = *nfit;
    let sigst = *sig;
    let mut xfit1 = x[nfitst - 1];
    let xfitst = xfit1;
    let icowc = ctx.cincnt.icow;

    // `ddsig` and `ddsol` are `common/csumma/` words 28 and 29
    // (`sigsol.c.d.f:46-49`): they keep their previous values wherever the
    // iteration does not set them.
    let mut ddsig = ctx.csummm.get_f64(28)?;
    let mut ddsol = ctx.csummm.get_f64(29)?;
    let mut sigc = 0.0_f64;
    // `save`d locals (`sigsol.c.d.f:65`): they start from the previous
    // call's values and are written back after label 90.
    let mut dsig = ctx.sigsol_state.dsig;
    let (mut sigrc1, mut sigrc2) = (0.0_f64, 0.0_f64);
    let mut dsig1 = ctx.sigsol_state.dsig1;
    let mut dsig2 = ctx.sigsol_state.dsig2;
    let mut dsolrc = ctx.sigsol_state.dsolrc;
    let mut iord1 = ctx.sigsol_state.iord1;
    let mut iord2 = ctx.sigsol_state.iord2;
    let mut iasn;
    let mut ifrich;
    let mut yri = vec![0.0_f64; 4 * (nn + 1)];

    // gravpo call shared by labels 136, 181, 267 (`y(3,nw1)` receives the
    // corrected third component, `aa` is passed from its first zone).
    macro_rules! gravpo_call {
        ($iasn:expr, $icry:expr) => {{
            let aaf = aa_flat10(aa, &[1, 2, 4, 5, 10])?;
            let off = (nw1 - 1) * iy;
            let yin = y[off..].to_vec();
            let out = crate::adipls_kernels::gravpo(
                &x[nw1 - 1..],
                &yin,
                &ctx.rhs.data,
                &aaf,
                iy,
                10,
                nnw,
                $iasn,
                &mut y[off + 2..],
                iy,
                ctx.rhs.el,
                ctx.rhs.ell,
                ctx.rhs.els,
                ctx.cprcns.eprufl,
                ctx.xlmult_cache,
            );
            if out.icry < 0 {
                // gravpo leaves `dsig` unset (#1422): upstream's `save`d
                // `dsig` keeps its current value, the previous call's at label 136 (#1422).
                *$icry = out.icry;
                dsig
            } else {
                out.dsig
            }
        }};
    }

    'l10: loop {
        let mut dsgrcp = 0.0_f64;
        if ctx.cincnt.iriche == 1 {
            ifrich = 1_i32;
            iasn = 2_usize;
        } else {
            ifrich = 0_i32;
            iasn = 1_usize;
        }
        let (mut ii, mut ig);
        if radial {
            ii = 2_usize;
            ig = 1_usize;
            if ctx.cincnt.icow == 1 {
                ctx.cincnt.icow = 0;
            }
        } else if ctx.cincnt.icow == 0 {
            ii = 4;
            ig = 2;
        } else if ctx.cincnt.icow == 1 {
            ii = 2;
            ig = 1;
            sigitc(
                sig,
                x,
                y,
                iy,
                nw1,
                nibc,
                nn,
                mdintg,
                nev1,
                iasn,
                ii,
                ig,
                ifrich,
                nfit,
                istsb1,
                iscan,
                &mut xfit1,
                &mut ddsig,
                &mut ddsol,
                iord,
                icry,
                isolcv,
                isigcv,
                &mut istatus,
                aa,
                ctx,
                observer,
            )?;
            dsig = gravpo_call!(iasn, icry);
            *sig += dsig;
            ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
            ii = 4;
            ig = 2;
            ctx.cincnt.icow = 0;
        } else {
            ii = 2;
            ig = 1;
        }

        'l20: loop {
            sigitc(
                sig,
                x,
                y,
                iy,
                nw1,
                nibc,
                nn,
                mdintg,
                nev1,
                iasn,
                ii,
                ig,
                ifrich,
                nfit,
                istsb1,
                iscan,
                &mut xfit1,
                &mut ddsig,
                &mut ddsol,
                iord,
                icry,
                isolcv,
                isigcv,
                &mut istatus,
                aa,
                ctx,
                observer,
            )?;
            sigc = *sig;
            dsig = 0.0_f64;
            if ig == 1 && !radial {
                dsig = gravpo_call!(iasn, icry);
                sigc = *sig + dsig;
                for n in nw1..=nn {
                    y[(n - 1) * iy + 3] = 0.0_f64;
                }
            }
            let nwor1 = if ctx.rhs.el < 50.0_f64 {
                nw1
            } else {
                // sigsol.c.d.f:199-203: `nwor1 = nev1`, then x(nwor1).
                usize::try_from(*nev1).ok().filter(|&v| v >= 1).ok_or_else(
                    || AdiplsError::Solver {
                        routine: "sigsol",
                        message: format!(
                            "nev1 = {} <= 0 gives x(nwor1) outside the mesh \
                             (sigsol.c.d.f:199-203); upstream behaviour is undefined, \
                             deferred issue #1438",
                            *nev1
                        ),
                    },
                )?
            };
            let nnwor = nn - nwor1 + 1;
            macro_rules! order_call {
                ($iord:expr) => {{
                    let aa_ord: std::borrow::Cow<'_, AmdlAa> = if nwor1 == 1
                        || mdintg == 2
                        || ctx.cincnt.irsord != 20
                        || (ctx.rhs.el - 1.0_f64).abs() > 1.0e-10_f64
                    {
                        std::borrow::Cow::Borrowed(aa)
                    } else {
                        std::borrow::Cow::Owned(aa.slice_from(nwor1 - 1)?)
                    };
                    order(
                        &x[nwor1 - 1..],
                        &y[(nwor1 - 1) * iy..],
                        &ctx.rhs.data,
                        aa_ord.as_ref(),
                        ctx.rhs.el,
                        *sig,
                        ctx.cincnt.icow,
                        ctx.cincnt.irsord,
                        iy,
                        $iord,
                        nnwor,
                        iasn,
                        mdintg,
                        0,
                        ctx.order_state,
                        ctx.cprcns.eprufl,
                        ctx.cgrav,
                    )?;
                }};
            }
            order_call!(iord);

            if ctx.cincnt.iriche == 1 {
                if *isigcv < 0 {
                    break 'l10;
                }
                if ctx.cincnt.icow == 3 {
                    sigrc1 = *sig;
                    dsig1 = 0.0_f64;
                } else {
                    sigrc1 = sigc;
                    dsig1 = dsig;
                }
                *sigtst = *sig;
                iord1 = *iord;
                for n in nw1..=nn {
                    for i in 0..4 {
                        yri[(n - 1) * 4 + i] = y[(n - 1) * iy + i];
                    }
                }
                ifrich = 2;
                iasn = 1;
                ctx.cincnt.fsig = ctx.cincnt.fsig0;
                if ctx.cincnt.dsigre > -1.0_f64 {
                    *sig *= 1.0_f64 + ctx.cincnt.dsigre;
                    ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
                }
                sigitc(
                    sig,
                    x,
                    y,
                    iy,
                    nw1,
                    nibc,
                    nn,
                    mdintg,
                    nev1,
                    iasn,
                    ii,
                    ig,
                    ifrich,
                    nfit,
                    istsb1,
                    iscan,
                    &mut xfit1,
                    &mut ddsig,
                    &mut ddsol,
                    iord,
                    icry,
                    isolcv,
                    isigcv,
                    &mut istatus,
                    aa,
                    ctx,
                    observer,
                )?;
                iord2 = *iord;
                sigc = *sig;
                dsig = 0.0_f64;
                if ig == 1 && !radial {
                    dsig = gravpo_call!(iasn, icry);
                    sigc = *sig + dsig;
                    for n in nw1..=nn {
                        y[(n - 1) * iy + 3] = 0.0_f64;
                    }
                }
                if *isigcv < 0 {
                    break 'l10;
                }
                if ctx.cincnt.icow == 3 {
                    sigrc2 = *sig;
                    dsig2 = 0.0_f64;
                } else {
                    sigrc2 = sigc;
                    dsig2 = dsig;
                }
                order_call!(&mut iord2);
                if iord1 != iord2 && ctx.cincnt.itsord != -1 {
                    let aaf = aa_flat10(aa, &[1, 5])?;
                    let o = crate::adipls_misc::testri(
                        &x[nw1 - 1..],
                        &y[(nw1 - 1) * iy..],
                        &yri[(nw1 - 1) * 4..],
                        iy,
                        4,
                        nnw,
                        2,
                        &aaf,
                        10,
                        ctx.rhs.el,
                        sigrc1,
                        sigrc2,
                        dsgrcp,
                    );
                    dsolrc = o.dsolrc;
                    *isigcv = o.isigcv;
                    istatus = o.istatus;
                }
                if dsig2 != 0.0_f64
                    && *isigcv == 1
                    && (dsig1 / dsig2 - 1.0_f64).abs() >= f64::from(0.2_f32)
                {
                    *isigcv = -3;
                    istatus = 9;
                }
                if *isigcv == 1 {
                    let sigrce = (4.0_f64 * sigrc2 - sigrc1) / 3.0_f64;
                    let perrce = ctx.rhs.perfac / f_sqrt_mesa(sigrce);
                    let frqrce = 16.666_666_666_667_f64 / perrce;
                    ctx.csummm.set_f64(37, frqrce)?;
                    dsgrcp = (sigrc1 - sigrc2).abs();
                    let _ = dsgrcp;
                    *iord = iord2;
                } else if ctx.sigsol_state.i_dsigre
                    <= ctx.sigsol_state.i_dsigremax
                    && dsigre0 <= -1.0_f64
                {
                    ctx.sigsol_state.i_dsigre += 1;
                    let k = f64::from(ctx.sigsol_state.i_dsigre);
                    let f = (sigrc2 / sigrc1 - 1.0_f64).abs();
                    ctx.cincnt.dsigre = if iord2 > iord1 {
                        -(k * 0.5_f64) * f
                    } else {
                        (k * 0.5_f64) * f
                    };
                    *sig = sigst;
                    ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
                    istatus = 6;
                    ifrich = 1;
                    iasn = 2;
                    continue 'l20;
                } else if nftcnt <= nftmx1 {
                    rsnfit_xfitst(
                        x,
                        nibc,
                        nn,
                        nfit,
                        &mut xfit1,
                        xfitst,
                        &mut nftcnt,
                        nftrcs,
                    )?;
                    *sig = sigst;
                    ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
                    istatus = 6;
                    ifrich = 1;
                    iasn = 2;
                    continue 'l20;
                } else {
                    if istatus != 9 {
                        istatus = 4;
                    }
                    break 'l10;
                }
            } else {
                *sigtst = *sig;
            }

            if ctx.cincnt.itsord == 1 && *iord != ctx.iordtr {
                if nftcnt <= nftmx1 {
                    rsnfit_xfitst(
                        x,
                        nibc,
                        nn,
                        nfit,
                        &mut xfit1,
                        xfitst,
                        &mut nftcnt,
                        nftrcs,
                    )?;
                    *sig = sigst;
                    ctx.rhs.sig = *sig; // `sig` is common `/rhsdat/` storage (#171)
                    istatus = 8;
                    continue 'l10;
                }
                istatus = 7;
            }
            if radial {
                for n in nw1..=nn {
                    let base = (n - 1) * iy;
                    y[base + 2] = 0.0_f64;
                    y[base + 3] = 0.0_f64;
                }
            }
            break 'l10;
        }
    }

    // Label 90. `xfit1`, `sigc`, `ddsig` and `ddsol` live in
    // `common/csumma/` upstream (`adipls.c.d.f:40-44`).
    ctx.csummm.set_f64(14, xfit1)?;
    ctx.csummm.set_f64(21, sigc)?;
    ctx.csummm.set_f64(28, ddsig)?;
    ctx.csummm.set_f64(29, ddsol)?;

    if *nfit != nfitst {
        print::ou_pr(
            "(/' Reset nfit to ',i5,' from temporary value ',i5)",
            &[print::fu(nfitst), print::fu(*nfit)],
        )?;
        *nfit = nfitst;
    }
    if ctx.cincnt.icow != icowc {
        ctx.cincnt.icow = icowc;
    }

    ctx.sigsol_state.dsig = dsig;
    ctx.sigsol_state.dsig1 = dsig1;
    ctx.sigsol_state.dsig2 = dsig2;
    ctx.sigsol_state.dsolrc = dsolrc;
    ctx.sigsol_state.iord1 = iord1;
    ctx.sigsol_state.iord2 = iord2;
    if istatus > 0 {
        setlog(
            istatus,
            ctx.rhs.el,
            *iord,
            ctx.iordtr,
            iord1,
            iord2,
            dsolrc,
            dsig1,
            dsig2,
            *sig,
            ddsig,
            ddsol,
            xfit1,
            xfitst,
            ctx.rhs.perfac,
            ctx.cprcns.epsufl,
            ctx.status_log,
        );
    }

    ctx.cincnt.dsigre = dsigre0;
    ctx.sigsol_state.i_dsigre = 0;
    ctx.sigsol_state.i_dsigremax = 3;
    Ok(())
}

/// Bit pattern marking `sigscn`'s `sigtst` as not yet set by `sigsol`: a
/// signalling NaN payload that IEEE arithmetic never produces (#169).
const SIGTST_UNSET_BITS: u64 = 0x7FF0_0000_5167_0001;

/// Scan in squared dimensionless frequency $\sigma^2$ between `sig1` and `sig2`
/// and iterate on zero crossings of the matching determinant when `itrsig == 1`,
/// matching `sigscn` (`adipls/adipack.c/adipls/sigscn.c.d.f:1-442`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] (upstream `stop`) if `nsig` is outside `1..=4` or
/// propagates errors from [`stevft`], [`sigint`], [`signew`], [`sigsol`], and
/// `sigout_handler`. `sign_saved` carries the value `signew` last saved
/// (`sigscn.c.d.f:177`) back to the caller.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
pub fn sigscn(
    sig1: f64,
    sig2: f64,
    iscan: &mut i32,
    nsig: &mut i32,
    itrsig: i32,
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nw1: usize,
    nibc: usize,
    nn: usize,
    nnw: usize,
    mdintg: i32,
    nev1: &mut i64,
    nfit: &mut usize,
    istsb1: &mut i32,
    icry: &mut i32,
    nfmscn: i32,
    sgtrw1: f64,
    sgtrw2: f64,
    aa: &AmdlAa,
    ctx: &mut SolverContext<'_>,
    observer: &mut impl AdiplsTapObserver,
    sigout: &mut impl SigoutHandler,
    sign_saved: &mut Option<f64>,
) -> Result<(), AdiplsError> {
    let iscan_orig = *iscan;
    let nsig_orig = *nsig;
    let mut ifine = 0_i32;

    *istsb1 = ctx.bcs.istsbc;
    let radial = ctx.rhs.el <= sp_radial_eps();
    let fulmod = nibc == 2;
    let iasn = if ctx.cincnt.iriche == 1 {
        2_usize
    } else {
        1_usize
    };

    // `ii` is `common/sysord/` (`sigscn.c.d.f:38`): `sigsol` resets it
    // (`sigsol.c.d.f:115-158`) and later `sigint` and `sigout` calls read it.
    let (mut ii, ig) = if radial || ctx.cincnt.icow > 0 {
        (2_usize, 1_usize)
    } else {
        (4_usize, 2_usize)
    };

    ctx.rhs.els = ctx.rhs.ell / sig1;
    ctx.rhs.sig = sig1;
    let mut xfit1 = x[*nfit - 1];
    stevft(
        x, nn, nibc, nfit, iasn, radial, fulmod, nev1, &mut xfit1, aa, ctx.rhs,
        ctx.cincnt,
    )?;

    let mut isig = 0_i32;
    let mut isigfn = 1_i32;

    let iscan1 = f64::from(*iscan - 1);
    let mut dsigs = match *nsig {
        1 => (sig2 - sig1) / iscan1,
        2 => (f_sqrt_mesa(sig2) - f_sqrt_mesa(sig1)) / iscan1,
        3 => {
            (1.0_f64 / f_sqrt_mesa(sig2) - 1.0_f64 / f_sqrt_mesa(sig1)) / iscan1
        }
        4 => 0.0_f64,
        other => {
            // Upstream writes format 110 and executes `stop`
            // (`sigscn.c.d.f:131-135`).
            print::ou_pr(
                "(//' ***** Error in s/r sigscn. nsig = ',i4,' not allowed')",
                &[print::fi(other)],
            )?;
            return Err(AdiplsError::Solver {
                routine: "sigscn",
                message: format!(
                    "nsig = {other} not allowed; upstream stops \
                     (sigscn.c.d.f:131-135)"
                ),
            });
        }
    };

    let mut det = 0.0_f64;
    let mut detp = 0.0_f64;
    let mut detpp;
    let mut sigp = 0.0_f64;
    let mut sigpp = 0.0_f64;
    let mut istsbp = ctx.bcs.istsbc;
    let mut istspp;

    let mut istop = 0_i32;
    let mut initnr = 1_i32;
    let mut sig = sig1;

    // Saved coarse-scan state during fine scan (`ifine == 1`).
    let mut isigst = 0_i32;
    let mut sigfst = 0.0_f64;
    let mut sigpst = 0.0_f64;
    let mut detst = 0.0_f64;
    let mut detpst = 0.0_f64;
    let mut iscans = 0_i32;
    let mut nsigst = 0_i32;
    let mut dsigst = 0.0_f64;

    let mut ddsol = 0.0_f64;
    let mut ds1 = [0.0_f64; 16];
    // `iord` and `sigtst` are unsaved locals of `sigscn` (no `save` before
    // `sigscn.c.d.f:459`, which belongs to `signw_pg`): `iord` is set only
    // by `shtint` (`mdintg /= 3`, `shtint.c.d.f:88`) and `sigsol`, `sigtst`
    // only by `sigsol` (`sigsol.c.d.f:226, 373`). Reading either before it is
    // set reads uninitialised stack memory (#169).
    let mut iord = 0_i32;
    let mut iord_set = false;
    let mut sigtst = f64::from_bits(SIGTST_UNSET_BITS);

    let (ou, pr) = (print::istdou(), print::istdpr());
    if pr > 0 {
        print::wfmt(pr, "(///'  scan in sigma**2'//)", &[])?;
    }

    loop {
        if istop > 0 {
            print::wfmt(ou, "(//' Premature stop of scan'/)", &[])?;
            if pr > 0 && pr != ou {
                print::wfmt(pr, "(//' Premature stop of scan'/)", &[])?;
            }
            *iscan = iscan_orig;
            *nsig = nsig_orig;
            return Ok(());
        }

        isig += 1;
        if isig >= 2 {
            sigpp = sigp;
            sigp = sig;
            sig = if *nsig == 4 {
                signw_pg(sig1, sig2, *iscan, isig, icry, ctx.signw_pg_state)
            } else {
                // `signew` errors itself when its value is unset
                // (`icry = -1`, signew.n.d.f:128-135; used at
                // sigscn.c.d.f:177; #1421, #1465).
                signew(*nsig, sigp, dsigs, sgtrw1, sgtrw2, icry, sign_saved)?
            };
        }

        ctx.rhs.els = ctx.rhs.ell / sig;
        ctx.rhs.sig = sig;
        detpp = detp;
        detp = det;
        istspp = istsbp;
        istsbp = *istsb1;

        sigint(
            x,
            y,
            iy,
            nw1,
            nibc,
            nn,
            mdintg,
            *nev1,
            iasn,
            ii,
            ig,
            &mut initnr,
            *nfit,
            istsb1,
            isig,
            &mut det,
            &mut ddsol,
            &mut ds1,
            &mut iord,
            icry,
            aa,
            ctx,
            observer,
        )?;
        iord_set |= mdintg != 3;

        if *icry < 0 {
            return Ok(());
        }

        if ctx.cincnt.inomd1 >= 2 && *ctx.kdgbcs < 0 {
            istop = 1;
        }
        if pr > 0 {
            if mdintg == 2 {
                print::wfmt(
                    pr,
                    "(' isig,sig,det,det/detnrm,order:',i3,f16.9,1p2e11.3,i8)",
                    &[
                        print::fi(isig),
                        print::fr(sig),
                        print::fr(det),
                        print::fr(ddsol),
                        print::fi(iord),
                    ],
                )?;
            } else {
                print::wfmt(
                    pr,
                    "(' isig,sig,det,det/detnrm:',i6,f17.10,1p2e11.3)",
                    &[
                        print::fi(isig),
                        print::fr(sig),
                        print::fr(det),
                        print::fr(ddsol),
                    ],
                )?;
            }
        }

        if itrsig == 1 && isig >= 2 {
            if isig > isigfn + 1
                && detpp * det > 0.0_f64
                && ifine == 0
                && (2.0_f64 * detp) / (detpp + det) <= f64::from(0.6_f32)
            {
                isigst = isig;
                sigfst = sig;
                sigpst = sigp;
                detst = det;
                detpst = detp;
                iscans = *iscan;
                nsigst = *nsig;
                dsigst = dsigs;
                *nsig = 1;
                *iscan = 50;
                dsigs = (sig - sigpp) / f64::from(*iscan - 1);
                isig = 1;
                isigfn = 1;
                ifine = 1;
                print::wfmt(ou, "(//' Start fine scan'/)", &[])?;
                if ou != pr && pr > 0 {
                    print::wfmt(
                        pr,
                        "(//' Fine scan from sig =',1pe13.6,' to',e14.6)",
                        &[print::fr(sigpp), print::fr(sig)],
                    )?;
                }
                *istsb1 = istspp;
                sig = sigpp;
                ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
                continue;
            } else if isig == isigfn + 1 && det * detp < 0.0_f64 && ifine == 0 {
                isigst = isig;
                sigfst = sig;
                sigpst = sigp;
                detst = det;
                detpst = detp;
                iscans = *iscan;
                nsigst = *nsig;
                dsigst = dsigs;
                *nsig = 1;
                *iscan = 25;
                dsigs = (sig - sigp) / f64::from(*iscan - 1);
                isig = 1;
                isigfn = 1;
                ifine = 1;
                print::wfmt(ou, "(//' Start fine scan'/)", &[])?;
                if ou != pr && pr > 0 {
                    print::wfmt(
                        pr,
                        "(//' Fine scan from sig =',1pe13.6,' to',e14.6)",
                        &[print::fr(sigp), print::fr(sig)],
                    )?;
                }
                *istsb1 = istsbp;
                sig = sigp;
                ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
                det = detp;
                continue;
            }

            let mut ismode = 0_i32;
            let mut sigi1 = 0.0_f64;
            let mut sigi2 = 0.0_f64;
            let mut deti1 = 0.0_f64;
            let mut deti2 = 0.0_f64;
            let mut deti3 = 0.0_f64;

            if isig > isigfn + 1 && (detpp * detp < 0.0_f64 || detp == 0.0_f64)
            {
                ismode = 1;
                sigi1 = sigpp;
                sigi2 = sigp;
                deti1 = detpp;
                deti2 = detp;
                deti3 = det;
                if *istsb1 != istsbp {
                    if pr > 0 {
                        print::wfmt(
                            pr,
                            "(//' Try to reset istsb1 to',i2,' to use isothermal b.c. for iteration')",
                            &[print::fi(istsbp)],
                        )?;
                    }
                    *istsb1 = istsbp;
                }
            } else if isig == *iscan && (detp * det < 0.0_f64 || det == 0.0_f64)
            {
                ismode = 1;
                sigi1 = sig;
                sigi2 = sigp;
                deti1 = det;
                deti2 = detp;
                deti3 = detpp;
            }

            if mdintg == 3 && isig >= 3 && deti2.abs() > deti3.abs() {
                ismode = 0;
            }

            if ismode == 1 {
                if pr > 0 {
                    print::wfmt(pr, "(//' begin iteration for sig'/)", &[])?;
                }
                let sigst = sig;
                let fsigst = ctx.cincnt.fsig;
                let mut iretry = 0_i32;
                let mut isolcv = 0_i32;
                let mut isigcv = 0_i32;

                loop {
                    ctx.cincnt.fsig = 0.1_f64 * (sigi2 - sigi1).abs() / sigi1;
                    if deti2 != deti1 {
                        let dsig = (sigi1 - sigi2) * deti1 / (deti2 - deti1);
                        sig = sigi1 + dsig;
                        ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
                    }
                    let sig0 = sig;
                    ctx.rhs.els = ctx.rhs.ell / sig;
                    ctx.rhs.sig = sig;

                    sigsol(
                        &mut sig,
                        x,
                        y,
                        iy,
                        nw1,
                        nibc,
                        nn,
                        nnw,
                        mdintg,
                        nev1,
                        nfit,
                        istsb1,
                        *iscan,
                        &mut iord,
                        icry,
                        &mut isolcv,
                        &mut isigcv,
                        &mut sigtst,
                        aa,
                        ctx,
                        observer,
                    )?;
                    iord_set = true;
                    // `common/sysord/ ii` as `sigsol` leaves it
                    // (`sigsol.c.d.f:115-158`), with `icow` restored (`:430-434`).
                    ii = if radial
                        || !(ctx.cincnt.icow == 0 || ctx.cincnt.icow == 1)
                    {
                        2
                    } else {
                        4
                    };
                    if sigtst.to_bits() == SIGTST_UNSET_BITS {
                        return Err(AdiplsError::Solver {
                            routine: "sigscn",
                            message: "sigtst read before sigsol set it \
                                      (sigscn.c.d.f:340, sigsol.c.d.f:214); \
                                      upstream reads an uninitialised local \
                                      (#169)"
                                .to_string(),
                        });
                    }

                    // `sigtst < min(sigi1,sigi2) .or. sigtst > max(...)`
                    // (sigscn.c.d.f:339-340). The reference object computes
                    // `minsd sigi2,sigi1` (offset 0x14cf of `sigscn_`: the
                    // destination is `sigi1`, so ties and NaN return `sigi2`)
                    // and `maxsd sigi2,sigi1` (0x14e3), then `comisd`/`seta`
                    // (0x14ef, 0x1501).
                    let mn = if sigi1 < sigi2 { sigi1 } else { sigi2 };
                    let mx = if sigi1 > sigi2 { sigi1 } else { sigi2 };
                    if (mn > sigtst || sigtst > mx || isolcv < 0) && iretry <= 3
                    {
                        if pr > 0 {
                            if isolcv >= 0 {
                                print::wfmt(
                                    pr,
                                    "(//' ***** Warning. Converged sig =',1pe13.5/'       not in correct interval: (',2e13.5,')'//'       Try new iteration.'/)",
                                    &[print::fr(sig), print::fr(sigi1), print::fr(sigi2)],
                                )?;
                            } else {
                                print::wfmt(
                                    pr,
                                    "(//' ***** Warning. Iteration not converged.'/'       Try new iteration.'/)",
                                    &[],
                                )?;
                            }
                        }
                        iretry += 1;
                        sig = sig0;
                        ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
                                           // Upstream `sigscn.c.d.f:350-352` updates `sig` in
                                           // `common/rhsdat/` without recomputing `els = ell/sig`
                                           // before the retry `sigint` call.
                        ctx.rhs.sig = sig;
                        let mut det0 = 0.0_f64;
                        sigint(
                            x,
                            y,
                            iy,
                            nw1,
                            nibc,
                            nn,
                            mdintg,
                            *nev1,
                            iasn,
                            ii,
                            ig,
                            &mut initnr,
                            *nfit,
                            istsb1,
                            isig,
                            &mut det0,
                            &mut ddsol,
                            &mut ds1,
                            &mut iord,
                            icry,
                            aa,
                            ctx,
                            observer,
                        )?;
                        if det0 * deti1 < 0.0_f64 {
                            deti2 = det0;
                            sigi2 = sig0;
                        } else {
                            deti1 = det0;
                            sigi1 = sig0;
                        }
                        continue;
                    }
                    break;
                }

                ctx.cincnt.fsig = fsigst;
                if *icry < 0 {
                    return Ok(());
                }

                let mut args = SigoutArgs {
                    sig,
                    x,
                    y,
                    iy,
                    ii,
                    nw1,
                    nibc,
                    nn,
                    nnw,
                    mdintg,
                    nev1: *nev1,
                    nfit: *nfit,
                    istsb1: *istsb1,
                    iord,
                    isolcv,
                    isigcv,
                    aa,
                    rhs: ctx.rhs,
                    rot: ctx.rot,
                    nrkint: &*ctx.nrkint_state,
                    csexpc: &*ctx.csexpc,
                    bcs: ctx.bcs,
                    cincnt: ctx.cincnt,
                    cprcns: ctx.cprcns,
                    csummm: ctx.csummm,
                    observer,
                };
                sigout.on_sigout(&mut args)?;

                sig = sigst;
                ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
                *istsb1 = ctx.bcs.istsbc;
                initnr = 1;
                if pr > 0 {
                    print::wfmt(
                        pr,
                        "(//1x,30(1h*)//' continue scan in sig'/)",
                        &[],
                    )?;
                }
            }
        } else if nfmscn > 0 {
            if !iord_set {
                // `iord` is never set for `mdintg = 3` before this `sigout`
                // call (`sigscn.c.d.f:397-398`, `nrkint` does not set it).
                return Err(AdiplsError::Solver {
                    routine: "sigscn",
                    message: "sigout reads iord, an unset local, for \
                              mdintg = 3 (sigscn.c.d.f:397-398, #169)"
                        .to_string(),
                });
            }
            let mut args = SigoutArgs {
                sig,
                x,
                y,
                iy,
                ii,
                nw1,
                nibc,
                nn,
                nnw,
                mdintg,
                nev1: *nev1,
                nfit: *nfit,
                istsb1: *istsb1,
                iord,
                isolcv: 1,
                isigcv: 1,
                aa,
                rhs: ctx.rhs,
                rot: ctx.rot,
                nrkint: &*ctx.nrkint_state,
                csexpc: &*ctx.csexpc,
                bcs: ctx.bcs,
                cincnt: ctx.cincnt,
                cprcns: ctx.cprcns,
                csummm: ctx.csummm,
                observer,
            };
            sigout.on_sigout(&mut args)?;
            initnr = 1;
        }

        if isig < *iscan {
            continue;
        }
        if ifine == 1 {
            ifine = 0;
            *iscan = iscans;
            isig = isigst;
            isigfn = isig;
            sig = sigfst;
            ctx.rhs.sig = sig; // `sig` is common `/rhsdat/` storage (#171)
            sigp = sigpst;
            det = detst;
            detp = detpst;
            dsigs = dsigst;
            *nsig = nsigst;
            if pr > 0 {
                print::wfmt(pr, "(//' End fine scan'/)", &[])?;
            }
            continue;
        }
        return Ok(());
    }
}
