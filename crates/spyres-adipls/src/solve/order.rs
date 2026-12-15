// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS radial/mode-order classification (`order.d.f`, `takata.d.f`).

use spyres_math::powi_f90;

use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::print;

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
/// which is `order_print`.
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
