// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS frequency scan driver (`sigscn.c.d.f`).

use spyres_math::f_sqrt_mesa;

use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::print;
use crate::rhs::sp_radial_eps;
use crate::tap::{AdiplsTapObserver, SigoutArgs, SigoutHandler, SolverContext};

use super::iterate::{signew, signw_pg};
use super::match_fit::stevft;
use super::shoot::sigint;
use super::sigsol::sigsol;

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
