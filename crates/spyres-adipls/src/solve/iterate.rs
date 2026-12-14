// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS iteration step drivers (`signew.n.d.f`, `sigitr.n.d.f`,
//! `sigitc.c.d.f`) and status logging (`setlog`).

use spyres_math::f_sqrt_mesa;

use crate::error::AdiplsError;
use crate::gensr::notwin;
use crate::model::AmdlAa;
use crate::print;
use crate::rhs::{sclasl, sp_radial_eps};
use crate::tap::{
    AdiStatusLogEntry, AdiplsTapEvent, AdiplsTapObserver, SignwPgState,
    SolverContext,
};

use super::match_fit::{mchsol, rsnfit_xfitst, stevft};
use super::shoot::sigint;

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
