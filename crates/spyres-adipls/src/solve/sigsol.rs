// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS eigenvalue/eigenfunction solver (`sigsol.c.d.f`).

use spyres_math::f_sqrt_mesa;

use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::print;
use crate::rhs::sp_radial_eps;
use crate::tap::{AdiplsTapObserver, SolverContext};

use super::iterate::{setlog, sigitc};
use super::match_fit::rsnfit_xfitst;
use super::order::order;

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
/// Propagates errors from [`sigitc`], [`order`], [`rsnfit`](super::match_fit::rsnfit) and the model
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
