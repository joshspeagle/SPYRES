// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS model-redistribution helpers:
//! `rseta4` (`adipls/adipack.c/adiajobs/sr/rseta4.c.d.f`) and `resexp`,
//! `stcvzb` and `tstaml` (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f`,
//! `#171`, `#1301`).
//!
//! Arrays keep their Fortran column-major layout with the stated leading
//! dimensions, and routines index them from one as upstream does. The
//! `write` diagnostics go to the units of `common/cstdio/` through the print
//! context of the crate's `print` module (dropped outside one).

#![allow(
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::error::AdiplsError;
use crate::gensr::{derive, vinta};
use crate::print::{fi, fr, fs, fu, istdou, istdpr, wfmt, wlist};
use spyres_math::{f_sqrt_mesa, libm_log};

/// Single-precision `0.3` promoted to double (`srdist.c.d.f:1448`).
const SP_0P3: f64 = 0.3_f32 as f64;
/// Single-precision `0.6` promoted to double (`srdist.c.d.f:1452`).
const SP_0P6: f64 = 0.6_f32 as f64;
/// Single-precision `6.6732e-8` promoted to double (`srdist.c.d.f:1466`).
const SP_GRAV: f64 = 6.6732e-8_f32 as f64;
/// `16.*atan(1.)` at default real precision. gfortran folds `atan(1.)` of a
/// constant at compile time to the correctly rounded `real` value of
/// pi/4, and the product with 16 is exact (`srdist.c.d.f:1466`).
const SP_16_ATAN_1: f64 = (std::f32::consts::FRAC_PI_4 * 16.0_f32) as f64;
/// Single-precision `1.e-10` promoted to double (`srdist.c.d.f:1487`).
const SP_1E_10: f64 = 1.0e-10_f32 as f64;
/// Single-precision `1.e-4` promoted to double (`srdist.c.d.f:1531`).
const SP_1E_M4: f64 = 1.0e-4_f32 as f64;
/// Single-precision `0.99` promoted to double (`srdist.c.d.f:1553`).
const SP_0P99: f64 = 0.99_f32 as f64;
/// Single-precision `0.01` promoted to double (`srdist.c.d.f:1553`).
const SP_0P01: f64 = 0.01_f32 as f64;
/// Single-precision `1.e-5` promoted to double (`srdist.c.d.f:1675`).
const SP_1E_M5: f64 = 1.0e-5_f32 as f64;
/// Single-precision `1.01` promoted to double (`srdist.c.d.f:2052`).
const SP_1P01: f64 = 1.01_f32 as f64;

/// Reset `A_4` near the centre (`rseta4`,
/// `adipls/adipack.c/adiajobs/sr/rseta4.c.d.f:1-116`).
///
/// `aa(iaa, nn)` is modified in rows 4 (and read in rows 1, 2 and 5);
/// `data(6)` is reset in a convective core when `iresa4 < 10`.
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn rseta4(
    x: &[f64],
    aa: &mut [f64],
    nn: usize,
    data: &mut [f64],
    iaa: usize,
    iresa4: i32,
) -> Result<(), AdiplsError> {
    let at = |i: usize, n: usize| (n - 1) * iaa + i - 1;
    let (ou, pr) = (istdou(), istdpr());
    // rseta4.c.d.f:29
    if pr > 0 {
        wfmt(pr, "(/' Entering rseta4'/)", &[])?;
    }
    if iresa4 < 10 {
        // rseta4.c.d.f:37-73
        let axc = data[5] - data[4];
        let nref = 5_usize;
        let axref = aa[at(4, nref)] / (x[nref - 1] * x[nref - 1]);
        let mut ireset = 0;
        for n in 2..nref {
            let ax = aa[at(4, n)] / (x[n - 1] * x[n - 1]);
            if (axc - ax) * (ax - axref) < 0.0 {
                ireset = 1;
            }
        }
        if ireset == 1 {
            if axref < 0.0 {
                const F105: &str = "(//' Resetting of A4 near centre suppressed in convective core')";
                const F107: &str =
                    "(/ 'Reset data(6). Old, new values =',1p2e13.5)";
                wfmt(ou, F105, &[])?;
                if ou != pr && pr > 0 {
                    wfmt(pr, F105, &[])?;
                }
                let datan6 = data[4] + axref;
                wfmt(ou, F107, &[fr(data[5]), fr(datan6)])?;
                if ou != pr && pr > 0 {
                    wfmt(pr, F107, &[fr(data[5]), fr(datan6)])?;
                }
                data[5] = datan6;
                return Ok(());
            }
            // `write(istdpr,110)` without a sign test (rseta4.c.d.f:62).
            wfmt(
                pr,
                "(//' Reset A4 near centre. ',' n, x, old, new values of A4/x**2:'/)",
                &[],
            )?;
            let axcoef = (axref - axc) / (x[nref - 1] * x[nref - 1]);
            for n in 2..nref {
                let x2 = x[n - 1] * x[n - 1];
                let ax = aa[at(4, n)] / x2;
                let axnew = axc + axcoef * x2;
                wfmt(
                    pr,
                    "(i5,1p3e13.5)",
                    &[fu(n), fr(x[n - 1]), fr(ax), fr(axnew)],
                )?;
                aa[at(4, n)] = axnew * x2;
            }
        }
        return Ok(());
    }
    // rseta4.c.d.f:83-108
    let iw = 5_usize;
    let mut w = vec![0.0_f64; iw * nn];
    for n in 1..=nn {
        w[(n - 1) * iw] = libm_log(aa[at(1, n)] * aa[at(5, n)]);
    }
    let w1 = w.clone();
    derive(x, &w1, &mut w[1..], nn, iw, iw, 1, 1);
    for n in 1..=nn {
        let mut a4_new = -aa[at(2, n)] - x[n - 1] * w[(n - 1) * iw + 1];
        if n + 3 >= nn && a4_new <= 0.0 {
            // rseta4.c.d.f:94-102: the second write also goes to `istdou`.
            const F: &str = "(' **** Warning. At n, x =',i5,f12.7,' A4_new = ',1pe13.5,' is negative'/'      Replace by old A_4 =',e13.5)";
            let items = [fu(n), fr(x[n - 1]), fr(a4_new), fr(aa[at(4, n)])];
            wfmt(ou, F, &items)?;
            if pr > 0 && pr != ou {
                wfmt(ou, F, &items)?;
            }
            a4_new = aa[at(4, n)];
        }
        aa[at(4, n)] = a4_new;
    }
    Ok(())
}

/// Expand the centre of a model in powers of `x` (`resexp`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1408-1500`).
///
/// `x(nh)` and `aa(iaa, nh)` are the old model, `xn(nn)` the new mesh and
/// `an(ian, nn)` the new model; points with `xn(n) >= x(2)` are untouched
/// apart from the cap `an(5, n) <= 3` applied to every point.
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn resexp(
    x: &[f64],
    aa: &[f64],
    iaa: usize,
    xn: &[f64],
    an: &mut [f64],
    nn: usize,
    ian: usize,
    data: &[f64],
    ioldex: i32,
) -> Result<(), AdiplsError> {
    let a = |i: usize, n: usize| aa[(n - 1) * iaa + i - 1];
    let pr = istdpr();
    let ani = |i: usize, n: usize| (n - 1) * ian + i - 1;
    let x2 = x[1] * x[1];
    let x4 = x2 * x2;
    let (ca1, cc1, ca4, cc4, ca5, cc5);
    if ioldex == 1 {
        ca1 = (a(1, 2) - a(1, 1)) / x2;
        cc1 = 0.0_f64;
        ca4 = a(4, 2) / x2;
        cc4 = 0.0_f64;
        ca5 = (a(5, 2) - a(5, 1)) / x2;
        cc5 = 0.0_f64;
    } else {
        ca1 = -(SP_0P3 * a(1, 1) * data[5]);
        cc1 = (a(1, 2) - a(1, 1) - ca1 * x2) / x4;
        ca4 = data[5] - data[4];
        cc4 = (a(4, 2) - ca4 * x2) / x4;
        ca5 = -(SP_0P6 * data[5]);
        cc5 = (a(5, 2) - a(5, 1) - ca5 * x2) / x4;
    }
    let ca3 = (a(3, 2) - a(3, 1)) / x2;
    let cc3 = 0.0_f64;
    // srdist.c.d.f:1460-1461
    if pr > 0 {
        wfmt(
            pr,
            "(//' coefficients in s/r resexp:'//' ca1, ca3, ca4, ca5 =',1p4e14.6/' cc1, cc3, cc4, cc5 =',4e14.6)",
            &[
                fr(ca1),
                fr(ca3),
                fr(ca4),
                fr(ca5),
                fr(cc1),
                fr(cc3),
                fr(cc4),
                fr(cc5),
            ],
        )?;
    }
    let xo2 = x[1];
    let amr2 = data[0] / (data[1] * data[1]);
    let pfct = SP_GRAV * (amr2 * amr2) / SP_16_ATAN_1;
    let cc2 = 0.5_f64 * a(3, 1) * data[4];
    for n in 1..=nn {
        let xx = xn[n - 1];
        if xx >= xo2 {
            continue;
        }
        let x2 = xx * xx;
        let x4 = x2 * x2;
        an[ani(1, n)] = a(1, 1) + ca1 * x2 + cc1 * x4;
        an[ani(3, n)] = a(3, 1) + ca3 * x2;
        an[ani(4, n)] = ca4 * x2 + cc4 * x4;
        an[ani(5, n)] = a(5, 1) + ca5 * x2 + cc5 * x4;
        let a1 = an[ani(1, n)];
        an[ani(2, n)] = pfct * x2 * (a1 * a1) * an[ani(5, n)]
            / (an[ani(3, n)] * data[2] * (1.0_f64 - cc2 * x2));
    }
    for n in 1..=nn {
        if an[ani(5, n)] - 3.0_f64 > SP_1E_10 {
            if pr > 0 {
                wfmt(
                    pr,
                    "(' **** warning. at n =',i5,'  x =',f12.7,'   aa(5,n) =',1pe15.7,' .gt. 3'/'      has been reset to 3.')",
                    &[fu(n), fr(xn[n - 1]), fr(an[ani(5, n)])],
                )?;
            }
            an[ani(5, n)] = 3.0_f64;
        }
    }
    Ok(())
}

/// Insert a mesh point at the lower edge of the convective envelope
/// (`stcvzb`, `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1501-1600`).
///
/// On return `nn`
/// is the new number of points and `ncb1` the index of the boundary point
/// (zero when no edge is found).
///
/// # Errors
///
/// [`AdiplsError::Solver`] when the scan reaches `n = nn` with
/// `aa(4, nn) >= 1.e-4`, where upstream reads `aa(4, nn + 1)`
/// (`srdist.c.d.f:1534`), when the printed table of points `ncb1 - 10` to
/// `ncb1 + 10` reaches outside the model (`:1587-1588`), and when `x` or
/// `aa` has no room for the added
/// point: upstream declares `xn(nnmax)` (`srdist.c.d.f:46`) and
/// `x(nnmax)`, `aa(iaa,nnmax)` (`redistrb.c.d.f:72`), reads `nn` from input
/// unchecked and writes `x(nn+1)`, `aa(i,nn+1)` (`:1568-1570`), which is
/// undefined (#1486).
pub fn stcvzb(
    x: &mut [f64],
    aa: &mut [f64],
    nn: &mut usize,
    iaa: usize,
    ncb1: &mut usize,
) -> Result<(), AdiplsError> {
    let at = |i: usize, n: usize| (n - 1) * iaa + i - 1;
    let nn0 = *nn;
    let mut ncb = 0_usize;
    let mut found = false;
    for n in 2..=nn0 {
        ncb = n;
        if aa[at(4, n)] >= SP_1E_M4 {
            // Deferred #1369: aa(4, nn + 1) is undefined upstream.
            if n == nn0 {
                return Err(AdiplsError::Solver {
                    routine: "stcvzb",
                    message: "aa(4, nn + 1) is read beyond the model (srdist.c.d.f:1534, deferred #1369)"
                        .to_string(),
                });
            }
            if aa[at(4, n + 1)] < SP_1E_M4 {
                found = true;
                break;
            }
        }
    }
    let pr = istdpr();
    if !found {
        if pr > 0 {
            wfmt(
                pr,
                "(///' ********* no lower edge of convective envelope ','found in s/r stcvzb')",
                &[],
            )?;
        }
        *ncb1 = 0;
        return Ok(());
    }
    // srdist.c.d.f:1545-1553
    let ncp = ncb - 1;
    let fcp = aa[at(4, ncb)] / (aa[at(4, ncb)] - aa[at(4, ncp)]);
    let fcb = 1.0_f64 - fcp;
    *ncb1 = ncb + 1;
    let ncb1v = *ncb1;
    let xcb = fcp * x[ncp - 1] + fcb * x[ncb - 1];
    let nn1;
    if xcb < SP_0P99 * x[ncb1v - 1] + SP_0P01 * x[ncb - 1] {
        // srdist.c.d.f:1561-1581
        if x.len() < nn0 + 1 || aa.len() < nn0 * iaa + iaa {
            return Err(AdiplsError::Solver {
                routine: "stcvzb",
                message: "no room for the added point; upstream writes past \
                          its declared arrays (srdist.c.d.f:1568-1570, \
                          #1486)"
                    .to_string(),
            });
        }
        let nns = nn0 - ncb;
        nn1 = nn0 + 1;
        for n in 1..=nns {
            let n1 = nn1 - n;
            let n2 = n1 + 1;
            x[n2 - 1] = x[n1 - 1];
            for i in 1..=5 {
                aa[at(i, n2)] = aa[at(i, n1)];
            }
        }
        let fcb1 = (xcb - x[ncb - 1]) / (x[ncb1v - 1] - x[ncb - 1]);
        let fcb = 1.0_f64 - fcb1;
        x[ncb1v - 1] = xcb;
        for i in 1..=5 {
            aa[at(i, ncb1v)] = fcb * aa[at(i, ncb)] + fcb1 * aa[at(i, ncb1v)];
        }
        aa[at(4, ncb1v)] = 0.0;
    } else {
        if pr > 0 {
            wfmt(
                pr,
                "(///' extrapolated x at convection zone boundary =',f10.5,'  is outside or too close to next mesh point =',f10.5/' no point added.')",
                &[fr(xcb), fr(x[ncb1v - 1])],
            )?;
        }
        nn1 = nn0;
    }
    // srdist.c.d.f:1585-1588
    if pr > 0 {
        let (n1, n2) = (ncb1v as i64 - 10, ncb1v + 10);
        if n1 < 1 || n2 > x.len() || n2 * iaa > aa.len() {
            return Err(AdiplsError::Solver {
                routine: "stcvzb",
                message: format!(
                    "the table of points n = {n1}..{n2} reads outside the \
                     model (srdist.c.d.f:1587-1588), which is undefined \
                     (#169)"
                ),
            });
        }
        let mut items = Vec::with_capacity(7 * 21);
        for n in n1 as usize..=n2 {
            items.push(fu(n));
            items.push(fr(x[n - 1]));
            for i in 1..=5 {
                items.push(fr(aa[at(i, n)]));
            }
        }
        wfmt(
            pr,
            "(///' points near lower boundary of convective envelope.'//' n, x, aa(1-5):'//(i5,0pf12.7,1p5e15.7))",
            &items,
        )?;
    }
    *nn = nn1;
    Ok(())
}

/// Reset zero mesh points (`tstaml`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1601-1622`).
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn tstaml(x: &mut [f64], nn: usize) -> Result<(), AdiplsError> {
    let pr = istdpr();
    for n in 2..=nn {
        if x[n - 1] == 0.0 {
            if pr > 0 {
                wfmt(
                    pr,
                    "(/' ********** conversion error for adiabatic',' model. x(',i4,') = 0 has been reset to 1')",
                    &[fu(n)],
                )?;
            }
            x[n - 1] = 1.0;
        }
    }
    Ok(())
}

/// Reset `A_4` at discontinuities (`resdsc`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1640-1721`).
///
/// `nsdisc(2, kdisc)` holds the first and last point of each
/// discontinuity.
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn resdsc(
    x: &[f64],
    aa: &mut [f64],
    nn: usize,
    nsdisc: &[usize],
    kdisc: usize,
    iaa: usize,
    ndisc: i32,
) -> Result<(), AdiplsError> {
    const F120: &str = "(i5,1pe17.9,2e13.5)";
    let at = |i: usize, n: usize| (n - 1) * iaa + i - 1;
    let pr = istdpr();
    let mut dlrh = 0.0_f64;
    for k in 1..=kdisc {
        let n2 = nsdisc[2 * (k - 1)];
        let n1 = n2.saturating_sub(4).max(2);
        let n3 = nsdisc[2 * (k - 1) + 1];
        let n4 = (n3 + 4).min(nn - 1);
        if pr > 0 {
            wfmt(
                pr,
                "(/' Reset A_4 at discontinuity no.',i3/' n, x, old A_4, new A_4:')",
                &[fu(k)],
            )?;
        }
        if ndisc > 0 {
            // srdist.c.d.f:1666-1677
            let mut dlrhp;
            for n in n1..=n2 {
                if n == n1 {
                    dlrhp = -(aa[at(2, n - 1)] + aa[at(4, n - 1)]);
                } else {
                    dlrhp = dlrh;
                }
                dlrh = 2.0_f64
                    * libm_log(
                        aa[at(1, n)] * aa[at(5, n)]
                            / (aa[at(1, n - 1)] * aa[at(5, n - 1)]),
                    )
                    / libm_log(x[n - 1] / x[n - 2])
                    - dlrhp;
                let mut aa4new = -aa[at(2, n)] - dlrh;
                if x[n - 1] - x[n - 2] < SP_1E_M5 * x[n - 1] {
                    aa4new = aa[at(4, n - 1)];
                }
                if pr > 0 {
                    wfmt(
                        pr,
                        F120,
                        &[fu(n), fr(x[n - 1]), fr(aa[at(4, n)]), fr(aa4new)],
                    )?;
                }
                aa[at(4, n)] = aa4new;
            }
            // srdist.c.d.f:1680-1691
            let mut n = n4;
            while n >= n3 {
                if n == n4 {
                    dlrhp = -(aa[at(2, n + 1)] + aa[at(4, n + 1)]);
                } else {
                    dlrhp = dlrh;
                }
                dlrh = 2.0_f64
                    * libm_log(
                        aa[at(1, n)] * aa[at(5, n)]
                            / (aa[at(1, n + 1)] * aa[at(5, n + 1)]),
                    )
                    / libm_log(x[n - 1] / x[n])
                    - dlrhp;
                let mut aa4new = -aa[at(2, n)] - dlrh;
                if x[n] - x[n - 1] < SP_1E_M5 * x[n - 1] {
                    aa4new = aa[at(4, n + 1)];
                }
                if pr > 0 {
                    wfmt(
                        pr,
                        F120,
                        &[fu(n), fr(x[n - 1]), fr(aa[at(4, n)]), fr(aa4new)],
                    )?;
                }
                aa[at(4, n)] = aa4new;
                n -= 1;
            }
        } else {
            // srdist.c.d.f:1697-1712
            dlrh = libm_log(
                aa[at(1, n1)] * aa[at(5, n1)] / (aa[at(1, n2)] * aa[at(5, n2)]),
            ) / libm_log(x[n1 - 1] / x[n2 - 1]);
            for n in n1..=n2 {
                let mut aa4new = -aa[at(2, n)] - dlrh;
                if x[n - 1] - x[n - 2] < SP_1E_M5 * x[n - 1] {
                    aa4new = aa[at(4, n - 1)];
                }
                if pr > 0 {
                    wfmt(
                        pr,
                        F120,
                        &[fu(n), fr(x[n - 1]), fr(aa[at(4, n)]), fr(aa4new)],
                    )?;
                }
                aa[at(4, n)] = aa4new;
            }
            dlrh = libm_log(
                aa[at(1, n4)] * aa[at(5, n4)] / (aa[at(1, n3)] * aa[at(5, n3)]),
            ) / libm_log(x[n4 - 1] / x[n3 - 1]);
            let mut n = n4;
            while n >= n3 {
                let mut aa4new = -aa[at(2, n)] - dlrh;
                if x[n] - x[n - 1] < SP_1E_M5 * x[n - 1] {
                    aa4new = aa[at(4, n + 1)];
                }
                if pr > 0 {
                    wfmt(
                        pr,
                        F120,
                        &[fu(n), fr(x[n - 1]), fr(aa[at(4, n)]), fr(aa4new)],
                    )?;
                }
                aa[at(4, n)] = aa4new;
                n -= 1;
            }
        }
    }
    Ok(())
}

/// Limit the density-gradient parameter `cg` (`testcg`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1722-1769`).
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn testcg(
    x: &[f64],
    aa: &[f64],
    iaa: usize,
    nh: usize,
    ppfrac: f64,
    cg: &mut f64,
) -> Result<(), AdiplsError> {
    let a = |i: usize, n: usize| aa[(n - 1) * iaa + i - 1];
    let iw = 4_usize;
    let mut w = vec![0.0_f64; iw * nh];
    for n in 2..=nh {
        w[(n - 1) * iw] =
            f_sqrt_mesa(a(2, n) / (a(1, n) * x[n - 1] * x[n - 1]));
        w[(n - 1) * iw + 1] =
            f_sqrt_mesa(a(4, n).abs() * a(1, n) / (x[n - 1] * x[n - 1]));
    }
    w[0] = w[iw];
    w[1] = w[iw + 1];
    let w1 = w.clone();
    vinta(x, &w1, &mut w[2..], nh, iw, iw);
    let w2 = w.clone();
    vinta(x, &w2[1..], &mut w[3..], nh, iw, iw);
    let cgmax0 = (1.0_f64 - ppfrac) * w[(nh - 1) * iw + 2]
        / (ppfrac * w[(nh - 1) * iw + 3]);
    let cgmax = cgmax0 * cgmax0;
    let pr = istdpr();
    if pr > 0 {
        wlist(pr, &[fs("w(3,nh),w(4,nh),cgmax,cg")])?;
        wlist(
            pr,
            &[
                fr(w[(nh - 1) * iw + 2]),
                fr(w[(nh - 1) * iw + 3]),
                fr(cgmax),
                fr(*cg),
            ],
        )?;
    }
    if *cg > cgmax {
        if pr > 0 {
            wfmt(
                pr,
                "(//' ***** Warning: cg = ',1pe13.5,' gt cgmax =',e13.5/'                cg reset to', e13.5)",
                &[fr(*cg), fr(cgmax), fr(cgmax)],
            )?;
        }
        *cg = cgmax;
    }
    Ok(())
}

/// Find the edge of a convective core from `A_4` (`cont_ccore`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1770-1825`). Returns
/// `(hcore, nxcore)` with `nxcore = -1` when no core is used.
///
/// # Errors
///
/// [`AdiplsError::Solver`] when no point satisfies the core test, where
/// upstream reads `x(-1)` (`srdist.c.d.f:1816`).
pub fn cont_ccore(
    adda4: f64,
    cgr: f64,
    x: &[f64],
    aa: &[f64],
    nh: usize,
    iaa: usize,
) -> Result<(f64, i64), AdiplsError> {
    let a = |i: usize, n: usize| aa[(n - 1) * iaa + i - 1];
    let mut nxcore: i64 = -1;
    if adda4 <= 0.0 {
        return Ok((0.0, nxcore));
    }
    if a(4, 2) / a(2, 2) > 1.0e-3_f64 {
        let pr = istdpr();
        if pr > 0 {
            wfmt(pr, "(/' No convective core found in s/r cont_ccore'/)", &[])?;
        }
        return Ok((0.0, nxcore));
    }
    let iw = 2_usize;
    let mut w = vec![0.0_f64; iw * nh];
    for n in 2..=nh {
        w[(n - 1) * iw] = f_sqrt_mesa(cgr)
            * f_sqrt_mesa((a(4, n) * a(1, n)).abs())
            / x[n - 1];
        if nxcore == -1 && a(4, n) / a(2, n) > 1.0e-3_f64 {
            nxcore = n as i64;
        }
    }
    w[0] = w[iw];
    let w1 = w.clone();
    vinta(x, &w1, &mut w[1..], nh, iw, iw);
    // Deferred #1370: x(-1) is undefined upstream.
    if nxcore < 1 {
        return Err(AdiplsError::Solver {
            routine: "cont_ccore",
            message: "x(nxcore) is read with nxcore = -1 (srdist.c.d.f:1816, deferred #1370)"
                .to_string(),
        });
    }
    // srdist.c.d.f:1813-1814, without a sign test on `istdpr`.
    wlist(
        istdpr(),
        &[
            fs("nxcore, x(nxcore),w(2,iw)"),
            fi(nxcore as i32),
            fr(x[nxcore as usize - 1]),
            fr(w[(nh - 1) * iw + 1]),
        ],
    )?;
    let hcore = adda4 * w[(nh - 1) * iw + 1] / x[nxcore as usize - 1];
    nxcore = -1;
    for n in 1..=nh {
        if nxcore == -1 && w[(n - 1) * iw] >= hcore {
            nxcore = n as i64;
        }
    }
    Ok((hcore, nxcore))
}

/// Monotonicity repair of `xsi` (`test_mono`,
/// `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1952-2014`).
///
/// Upstream's `xsi1(nnmax)` is 160000 bytes, so gfortran keeps it in static
/// zeroed `.bss` (`xsi1.146` in `srdist.c.d.f`'s object). No statement writes
/// `xsi1(1:2)`, so the `xsi1(2)` read at `srdist.c.d.f:1994` (first
/// violation at `n = 3`) is always `0.0`, and every other cell read is
/// written earlier in the same call (#1371).
///
/// # Errors
///
/// [`AdiplsError::Io`] from formatting a printed record.
pub fn test_mono(
    x: &[f64],
    xn: &[f64],
    xsi: &mut [f64],
    nh: usize,
) -> Result<(), AdiplsError> {
    let (ou, pr) = (istdou(), istdpr());
    let mut ireset = false;
    let mut xsi1 = vec![0.0_f64; nh + 1];
    let mut n = 2_usize;
    let mut dxsi = 0.0_f64;
    loop {
        n += 1;
        if xsi[n - 1] <= xsi[n - 2] {
            let ns = n - 1;
            let mut nf = 0;
            for n1 in n..=nh {
                if xsi[n1 - 1] > xsi[ns - 1] {
                    nf = n1;
                    break;
                }
            }
            if nf == 0 {
                const F: &str = "(/' **** Warning. In test_mono no monotonic point found'/'      Reset to surface'/)";
                wfmt(ou, F, &[])?;
                if pr > 0 && pr != ou {
                    wfmt(pr, F, &[])?;
                }
                nf = nh;
            }
            for n1 in (ns + 1)..=nf {
                xsi1[n1 - 1] = xsi1[n1 - 2]
                    + 0.5_f64
                        * (x[n1 - 1] - x[n1 - 2])
                        * (xn[n1 - 2] + xn[n1 - 1]);
            }
            ireset = true;
            n = nf;
            dxsi = xsi1[nf - 1] - xsi[nf - 1];
        } else {
            xsi1[n - 1] = xsi[n - 1] + dxsi;
        }
        if n >= nh {
            break;
        }
    }
    // srdist.c.d.f:2006-2012; the table rows have no sign test.
    if ireset && pr > 0 {
        wfmt(pr, "(//' n, x, old xsi, new xsi:'/)", &[])?;
    }
    for n in 3..=nh {
        if xsi1[n - 1] != xsi[n - 1] {
            wfmt(
                pr,
                "(i5,f12.7,1p2e13.5)",
                &[fu(n), fr(x[n - 1]), fr(xsi[n - 1]), fr(xsi1[n - 1])],
            )?;
        }
        xsi[n - 1] = xsi1[n - 1];
    }
    Ok(())
}

/// Search for the inner edge of the radiative-core region and reset `xsi`
/// (`cont_rcore`, `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1826-1951`).
///
/// `ninter(2, .)` is flat column-major.
///
/// # Errors
///
/// [`AdiplsError::Solver`] when `x` or `aa` has no room for the two added
/// points: upstream writes `x(nh+2)`, `aa(i,nh+2)` (`srdist.c.d.f:1866-1880`)
/// into arrays declared `x(nnmax)`, `aa(iaa,nnmax)` (`redistrb.c.d.f:72`)
/// with `nh` read from the model file unchecked, which is undefined
/// (#1486), and, with a print context open, when the model has fewer than
/// the 20 points the table of `:1936-1937` prints.
pub fn cont_rcore(
    x: &mut [f64],
    aa: &mut [f64],
    nh: &mut usize,
    iaa: usize,
    ix: usize,
    sig1: f64,
    xsi: &mut [f64],
    ninter: &[i64],
    kdisc: usize,
    icase: i32,
) -> Result<(), AdiplsError> {
    let at = |i: usize, n: usize| (n - 1) * iaa + i - 1;
    let xsilim = 10.0_f64;
    let mut bv = 0.0_f64;
    let mut x1 = 0.0_f64;
    let mut n1 = 0_usize;
    let mut found = false;
    for n in 2..=*nh {
        let bvp = bv;
        bv = f_sqrt_mesa(aa[at(1, n)] * aa[at(4, n)].abs());
        if bv >= sig1 {
            x1 = x[n - 1] + (x[n - 1] - x[n - 2]) * (sig1 - bv) / (bv - bvp);
            n1 = n;
            found = true;
            break;
        }
    }
    let pr = istdpr();
    if !found && x1 == 0.0 {
        if pr > 0 {
            wfmt(
                pr,
                "(/' No point with N = ',1pe13.5,' found in cont_rcore')",
                &[fr(sig1)],
            )?;
        }
        return Ok(());
    }
    if x1 <= 0.5_f64 * x[1] && icase == 1 {
        if x.len() < *nh + 2 || aa.len() < (*nh + 2) * iaa {
            return Err(AdiplsError::Solver {
                routine: "cont_rcore",
                message: "no room for the two added points; upstream writes \
                          past its declared arrays (srdist.c.d.f:1866-1880, \
                          #1486)"
                    .to_string(),
            });
        }
        let mut n = *nh;
        while n >= 2 {
            x[n + 1] = x[n - 1];
            for i in 1..=iaa {
                aa[at(i, n + 2)] = aa[at(i, n)];
            }
            n -= 1;
        }
        *nh += 2;
        x[2] = x1;
        x[1] = x1 / 2.0_f64;
        for n in 2..=3 {
            let r = x[n - 1] / x[3];
            let xrsq = r * r;
            for i in 1..=5 {
                aa[at(i, n)] =
                    aa[at(i, 1)] + xrsq * (aa[at(i, 4)] - aa[at(i, 1)]);
            }
            xsi[n - 1] = xsi[3] * x[n - 1] / x[3];
            aa[at(ix, n)] = x[n - 1];
        }
        if pr > 0 {
            let mut items = Vec::with_capacity(7 * 5);
            for n in 1..=5 {
                items.push(fu(n));
                items.push(fr(x[n - 1]));
                for i in 1..=5 {
                    items.push(fr(aa[at(i, n)]));
                }
            }
            wfmt(
                pr,
                "(/' New innermost points:'/' n, x, aa:'/(i5,1p6e12.4))",
                &items,
            )?;
        }
    }
    if icase == 1 {
        return Ok(());
    }
    let xsi1 = xsi[n1 - 1]
        + (xsi[n1 - 1] - xsi[n1 - 2]) * (x1 - x[n1 - 1])
            / (x[n1 - 1] - x[n1 - 2]);
    if xsi1 >= xsilim && n1 > 2 {
        if pr > 0 {
            wfmt(
                pr,
                "(/' xsi at sig =',1pe13.5,' ge xsilim =',0pf5.1/' No need to reset xsi')",
                &[fr(sig1), fr(xsilim)],
            )?;
        }
        return Ok(());
    }
    let (xsishf, xsif) = if n1 > 2 {
        (xsilim, xsi1)
    } else {
        (xsilim * x[1] / x1, xsi[1])
    };
    let nhres = if kdisc > 0 { ninter[1] as usize } else { *nh };
    let alpha = (xsi[nhres - 1] - xsishf) / (xsi[nhres - 1] - xsif);
    let beta = xsishf / alpha - xsif;
    for n in 2..=nhres {
        xsi[n - 1] = alpha * (xsi[n - 1] + beta);
    }
    if pr > 0 {
        wfmt(
            pr,
            "(/' In cont_rcore xsi reset with alpha =',1pe13.5,' beta =',e13.5)",
            &[fr(alpha), fr(beta)],
        )?;
    }
    // srdist.c.d.f:1936-1937, without a sign test on `istdpr`.
    if crate::print::active() && x.len() < 20 {
        return Err(AdiplsError::Solver {
            routine: "cont_rcore",
            message: "x(n) printed for n up to 20 beyond the model \
                      (srdist.c.d.f:1936-1937), which is undefined (#169)"
                .to_string(),
        });
    }
    let mut items = Vec::with_capacity(3 * 20);
    for n in 1..=20 {
        items.push(fu(n));
        items.push(fr(x[n - 1]));
        items.push(fr(xsi[n - 1]));
    }
    wfmt(
        pr,
        "(/' First points:'/' n, x, xsi:'/(i5,1p2e15.7))",
        &items,
    )?;
    Ok(())
}

/// Rescale the mesh function from the contributions of the model
/// (`rescale_mesh`, `adipls/adipack.c/adiajobs/sr/srdist.c.d.f:2015-2102`).
///
/// `ww(iww, nh)` is the work array (rows 1 to 12 used) and `xn(nh)`
/// receives the new mesh function. `nout` and `istdpr` are the upstream
/// argument and `common/cstdio/` unit that set the print stride `nd`; the
/// table goes to `istdpr` every `nd` points and in full to unit 99
/// (`ttt.adimesh`, `idiag = 1`).
///
/// # Errors
///
/// [`AdiplsError::Solver`] when `nout <= 0` or `istdpr <= 0`: upstream then
/// sets `nd = 0` and evaluates `mod(n-1, nd)` in the loop without
/// short-circuit (`srdist.c.d.f:2090`), an integer division by zero that is
/// undefined (#1479).
#[allow(clippy::too_many_arguments)]
pub fn rescale_mesh(
    x: &[f64],
    ww: &mut [f64],
    nh: usize,
    cg: f64,
    ca: f64,
    cx: f64,
    accrmn: f64,
    iww: usize,
    xn: &mut [f64],
    kdisc: usize,
    nsdisc: &[usize],
    nout: i32,
    istdpr: i32,
) -> Result<(), AdiplsError> {
    let _ = cg;
    let at = |i: usize, n: usize| (n - 1) * iww + i - 1;
    let w0 = ww.to_vec();
    derive(x, &w0[3..], &mut ww[8..], nh, iww, iww, 1, 1);
    for k in 1..=kdisc {
        let n1 = nsdisc[2 * (k - 1)] - 3;
        let n2 = nsdisc[2 * (k - 1) + 1] + 3;
        for n in n1..=n2 {
            ww[at(9, n)] = ww[at(9, n1)]
                + (ww[at(9, n2)] - ww[at(9, n1)]) * (x[n - 1] - x[n1 - 1])
                    / (x[n2 - 1] - x[n1 - 1]);
        }
    }
    for n in 1..=nh {
        ww[at(6, n)] = f_sqrt_mesa(ww[at(2, n)]);
        let r =
            (SP_1P01 * x[nh - 1] - x[n - 1]) / (SP_1P01 * x[nh - 1] + x[n - 1]);
        ww[at(9, n)] *= r * r;
        ww[at(7, n)] = ww[at(9, n)].abs();
    }
    for k in 5..=7 {
        let w1 = ww.to_vec();
        vinta(x, &w1[k - 1..], &mut ww[k + 4..], nh, iww, iww);
    }
    let cra = ca * ww[at(10, nh)] / ww[at(11, nh)];
    let crda = accrmn * ww[at(10, nh)] / ww[at(12, nh)];
    let crx = cx * ww[at(10, nh)];
    let cxx = crx * crx;
    let nd = if nout > 0 && istdpr > 0 {
        wfmt(
            istdpr,
            "(/' Rescale mesh contributions.'/' cra, crda, cxx =',1p3e13.5//' n,x,php,pha,phg,pda,cx,dxsi:'/)",
            &[fr(cra), fr(crda), fr(cxx)],
        )?;
        (nh / nout as usize).max(1)
    } else {
        0
    };
    wfmt(
        99,
        "('#'/'# Rescale mesh contributions.'/'# cra, crda, cxx =',1p3e13.5/'#'/'# n, x, php, pha, phg, phda, cx, dxsi'/'#')",
        &[fr(cra), fr(crda), fr(cxx)],
    )?;
    // srdist.c.d.f:2081-2087 sets nd = 0 unless nout > 0 and istdpr > 0.
    if !(nout > 0 && istdpr > 0) && nh >= 1 {
        return Err(AdiplsError::Solver {
            routine: "rescale_mesh",
            message: "mod(n-1,nd) is evaluated with nd = 0 (srdist.c.d.f:2090, #1479)"
                .to_string(),
        });
    }
    for n in 1..=nh {
        let dxsi = ww[at(5, n)];
        let phra = cra * cra * ww[at(2, n)];
        let phrda = crda * crda * ww[at(9, n)] * ww[at(9, n)];
        let dxsi = f_sqrt_mesa(dxsi * dxsi + phra + phrda + cxx);
        xn[n - 1] = dxsi;
        let row = [
            fu(n),
            fr(x[n - 1]),
            fr(ww[at(1, n)]),
            fr(phra),
            fr(ww[at(3, n)]),
            fr(phrda),
            fr(cxx),
            fr(dxsi),
        ];
        if nd > 0 && (n - 1) % nd == 0 {
            wfmt(istdpr, "(i5,f10.7,1p8e13.5)", &row)?;
        }
        wfmt(99, "(i5,f10.7,1p8e13.5)", &row)?;
    }
    Ok(())
}
