// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS interior matching (`mchcff.d.f`, `mchsol.n.d.f`), fitting-point
//! selection (`stevft.n.d.f`), and fitting-point reset (`rsnfit.n.d.f`).

use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa};

use crate::error::AdiplsError;
use crate::gensr::leq;
use crate::model::AmdlAa;
use crate::print;
use crate::rhs::{Cincnt, RhsDat};
use crate::tap::{AdiplsTapEvent, AdiplsTapObserver};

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
