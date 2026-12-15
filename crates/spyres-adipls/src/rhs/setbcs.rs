// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS boundary-condition setup (`setbcs.n.d.f`).

use spyres_math::{f_sqrt_mesa, libm_pow};

use crate::error::AdiplsError;
use crate::model::AmdlAa;
use crate::print;

use super::{
    sp_radial_eps, BcsDat, Cincnt, Cnrkbc, Csexpc, RhsDat, SetbcsSaved,
};

/// Set central and surface boundary conditions in `y` (or NRK boundary
/// matrices when `istnrk == 1`), matching `setbcs` (`adipls/adipack.c/adipls/setbcs.n.d.f:1-774`).
///
/// Updates `(nd, ny)`, `kdgbcs`, `*istsb1`, `bcs.ibotbc`, `csexpc`, and
/// `cnrkbc` identically to upstream. All indices `nn`, `nibc`, `nd`, `ny` are
/// 1-based.
///
/// # Errors
/// Returns:
/// - [`AdiplsError::Solver`] if `ig` is not `1` or `2`.
/// - [`AdiplsError::UnsetAmdlRow`] or [`AdiplsError::InvalidAmdlIndex`] on invalid `aa` access.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::manual_midpoint
)]
pub fn setbcs(
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    nn: usize,
    nibc: usize,
    icncbc: i32,
    istsb1: &mut i32,
    ii: usize,
    ig: usize,
    nd: &mut usize,
    ny: &mut usize,
    isig: i32,
    istnrk: i32,
    aa: &AmdlAa,
    rhs: &RhsDat,
    bcs: &mut BcsDat,
    cincnt: &Cincnt,
    csexpc: &mut Csexpc,
    cnrkbc: &mut Cnrkbc,
    kdgbcs: &mut i32,
    saved: &mut SetbcsSaved,
) -> Result<(), AdiplsError> {
    const AC11: f64 = 1.0_f64;
    const AC31: f64 = 0.0_f64;
    const AC12: f64 = 1.0_f64;
    const AC32: f64 = 1.0_f64;
    const AS11: f64 = 1.0_f64;
    const AS31: f64 = 0.0_f64;
    const AS12: f64 = 0.0_f64;
    const AS32: f64 = 1.0_f64;

    *kdgbcs = 0;

    let el = rhs.el;
    let ell = rhs.ell;
    let alb = rhs.alb;
    let els = rhs.els;
    let sig = rhs.sig;
    let anres = rhs.anres;
    let data = &rhs.data;

    let radial = el <= sp_radial_eps();
    let fulmod = nibc == 2;
    let singsf = data[6] >= 0.0_f64;

    let kex = match ig {
        1 => 1_usize,
        2 => 5_usize,
        _ => {
            print::ou_pr(
                "(//' ***** ig =',i4,' not allowed in s/r setbcs.'/'       Execution terminated.')",
                &[print::fu(ig)],
            )?;
            return Err(AdiplsError::Solver {
                routine: "setbcs",
                message: format!("ig = {ig} not allowed (expected 1 or 2)"),
            });
        }
    };

    let mut gm1 = 1.666_666_666_666_7_f64;

    if istnrk == 1 {
        cnrkbc.isngbt = 0;
        cnrkbc.isngsf = 0;
        cnrkbc.cbc = [[0.0_f64; 4]; 4];
        cnrkbc.cavc = [[0.0_f64; 4]; 4];
        cnrkbc.cavs = [[0.0_f64; 4]; 4];
    }

    // Center / inner boundary conditions (`setbcs.n.d.f:146-398`).
    if fulmod {
        cnrkbc.ibotb1 = -1;
        let p2 = data[4];
        let rh2 = data[5];
        let a2 = rh2 - p2;
        let bc = aa.get(1, 0)?;
        let x1 = x[1];

        if radial {
            // Radial center expansion (`setbcs.n.d.f:359-397`).
            let x2 = x1 * x1;
            if aa.get(3, 0)? > f64::from(0.1_f32) {
                gm1 = aa.get(3, 0)?;
            }
            let f2 = p2 * sig / bc;
            let c1 = if cincnt.icow == 0 {
                p2 * (sig / bc + 3.0_f64 * alb)
            } else {
                f2
            };
            let c12 = x1
                * f2
                * (-1.0_f64
                    + 0.1_f64 * (p2 * (1.0_f64 - 3.0_f64 * gm1) + c1) * x2)
                / 3.0_f64;
            let c22 = 1.0_f64 + x2 * (0.5_f64 * a2 - c1 / 6.0_f64);

            if istnrk == 1 {
                cnrkbc.cbc[0][0] = c22;
                cnrkbc.cbc[0][1] = -c12;
                cnrkbc.cavc[1][1] = 1.0_f64 / c22;
                cnrkbc.isngbt = 1;
            } else {
                y[0] = 0.0_f64;
                y[1] = 1.0_f64;
                y[iy] = c12;
                y[iy + 1] = c22;
            }
        } else {
            let ec = els * bc;
            let x2 = 0.5_f64 * x1 * x1 / (2.0_f64 * el + 3.0_f64);
            let f2 = 1.0_f64 - sig / (bc * el);
            let c1 = (p2 * (el + 2.0_f64) - ec * a2) * x2;
            let c2 = ell * (p2 - (el + 3.0_f64) * bc * a2 / sig) * x2;

            saved.c11 = 1.0_f64 + c1 * f2;
            saved.c13 = -c1;
            saved.c21 = el + 1.0_f64 + c2 * f2;
            saved.c23 = -c2;
            saved.c31 = -3.0_f64 * alb * (a2 + (el + 1.0_f64) * p2 / ec) * x2;
            let c3 = 3.0_f64
                * (0.4_f64 * (el - 1.0_f64) * rh2 + a2 + (1.0_f64 - alb) * p2)
                * x2;
            saved.c33 = 1.0_f64 + c3;
            saved.c41 = el * saved.c31;
            saved.c43 = el - 2.0_f64 + el * c3;

            if istnrk == 1 {
                cnrkbc.isngbt = 1;
                if ii == 2 {
                    cnrkbc.cbc[0][0] = saved.c21;
                    cnrkbc.cbc[0][1] = -saved.c11;
                    cnrkbc.cavc[0][0] = 1.0_f64 / saved.c11;
                    cnrkbc.cavc[1][0] = (el + 1.0_f64) / saved.c11;
                } else {
                    let delta = saved.c11 * saved.c33 - saved.c31 * saved.c13;
                    cnrkbc.cbc[0][1] = -delta;
                    cnrkbc.cbc[0][0] =
                        saved.c21 * saved.c33 - saved.c23 * saved.c31;
                    cnrkbc.cbc[0][2] =
                        saved.c23 * saved.c11 - saved.c21 * saved.c13;
                    cnrkbc.cbc[1][3] = -delta;
                    cnrkbc.cbc[1][0] =
                        saved.c41 * saved.c33 - saved.c43 * saved.c31;
                    cnrkbc.cbc[1][2] =
                        saved.c43 * saved.c11 - saved.c41 * saved.c13;

                    cnrkbc.cavc[0][0] = saved.c33 / delta;
                    cnrkbc.cavc[0][2] = -saved.c13 / delta;
                    cnrkbc.cavc[1][0] = (el + 1.0_f64) * saved.c33 / delta;
                    cnrkbc.cavc[1][2] = -(el + 1.0_f64) * saved.c13 / delta;
                    cnrkbc.cavc[2][0] = -saved.c31 / delta;
                    cnrkbc.cavc[2][2] = saved.c11 / delta;
                    cnrkbc.cavc[3][0] = -(el - 2.0_f64) * saved.c31 / delta;
                    cnrkbc.cavc[3][2] = (el - 2.0_f64) * saved.c11 / delta;
                }
            } else {
                let mut a10 = AC11;
                let mut a30 = AC31;
                let mut k = 1_usize;
                while k <= kex {
                    let k0 = k - 1;
                    y[iy + k0] = saved.c11 * a10 + saved.c13 * a30;
                    y[iy + k0 + 1] = saved.c21 * a10 + saved.c23 * a30;
                    if ii != 2 {
                        y[iy + k0 + 2] = saved.c31 * a10 + saved.c33 * a30;
                        y[iy + k0 + 3] = saved.c41 * a10 + saved.c43 * a30;
                    }
                    y[k0] = a10;
                    y[k0 + 1] = (el + 1.0_f64) * a10;
                    if ii != 2 {
                        y[k0 + 2] = a30;
                        y[k0 + 3] = (el - 2.0_f64) * a30;
                    }
                    a10 = AC12;
                    a30 = AC32;
                    k += 4;
                }

                if icncbc == 2 && el != 1.0_f64 {
                    let xl1 = libm_pow(x1, el - 1.0_f64);
                    let mut k = 1_usize;
                    while k <= kex {
                        for i1 in (k - 1..).take(ii) {
                            y[iy + i1] *= xl1;
                            if el > 1.0_f64 {
                                y[i1] = 0.0_f64;
                            }
                        }
                        k += 4;
                    }
                }
            }
        }
    } else {
        cnrkbc.ibotb1 = bcs.ibotbc;
        if radial && bcs.ibotbc == 0 {
            bcs.ibotbc = 1;
            cnrkbc.ibotb1 = 1;
            print::ou_pr(
                "(//1x,10(1h*),' ibotbc = 0 not allowed for radial modes.'/11x,' ibotbc has been reset to 1')",
                &[],
            )?;
            *kdgbcs -= 1;
        }
        let nibc0 = nibc - 1;
        // The chain has no `else` (`setbcs.n.d.f:163-220`): for any other
        // `ibotbc`, `saved.c11` and `saved.c21` keep what an earlier call left (`save`,
        // `setbcs.n.d.f:95`; `.bss`, so zero before the first call).
        if bcs.ibotbc == 1 {
            saved.c21 = bcs.fcttbc;
            saved.c11 = 1.0_f64 - bcs.fcttbc;
        } else if bcs.ibotbc == 0 {
            let qxs = aa.get(1, nibc0)? / sig;
            let ak1 = 1.0_f64 - aa.get(2, nibc0)? / (qxs * ell);
            let ak2 = 1.0_f64 - qxs * aa.get(4, nibc0)?;
            let akr = ak1 * ak2;
            if akr > 0.0_f64 {
                saved.c11 = 1.0_f64;
                saved.c21 = f_sqrt_mesa(ell * akr) / ak1;
            } else {
                if isig == 0 && print::istdpr() > 0 {
                    print::wfmt(
                        print::istdpr(),
                        "(///1x,10(1h*),'  xtrnct =',f16.6,' is in oscillatory',' interval for sig =',1pe13.5,'.  fcttbc =',e13.5,' used'//)",
                        &[print::fr(x[nibc0]), print::fr(sig), print::fr(bcs.fcttbc)],
                    )?;
                }
                saved.c21 = bcs.fcttbc;
                saved.c11 = 1.0_f64 - bcs.fcttbc;
                cnrkbc.ibotb1 = 1;
                *kdgbcs -= 2;
            }
        } else if bcs.ibotbc == 2 {
            saved.c11 = if radial {
                -sig * aa.get(2, nibc0)? / (x[nibc0] * aa.get(1, nibc0)?)
            } else {
                1.0_f64 - sig * aa.get(2, nibc0)? / (ell * aa.get(1, nibc0)?)
            };
            saved.c21 = 2.0_f64 - aa.get(2, nibc0)?;
        } else if bcs.ibotbc == 3 {
            saved.c11 = if radial {
                -sig * aa.get(2, nibc0)? / (x[nibc0] * aa.get(1, nibc0)?)
            } else {
                1.0_f64 - sig * aa.get(2, nibc0)? / (ell * aa.get(1, nibc0)?)
            };
            saved.c21 = 3.0_f64 - aa.get(2, nibc0)?;
        }
        let (c11, c21) = (saved.c11, saved.c21);

        if istnrk == 1 {
            cnrkbc.cbc[0][0] = c21;
            cnrkbc.cbc[0][1] = -c11;
        } else {
            y[nibc0 * iy] = c11;
            y[nibc0 * iy + 1] = c21;
        }
    }

    // Surface boundary conditions (`setbcs.n.d.f:404-763`).
    let an = data[6];
    let mut ny1 = 0_usize;

    if singsf {
        // Singular surface (`setbcs.n.d.f:508-657`).
        if nn < 2 {
            // `nd = nn-1 = 0`, then `x(nd)` and `aa(5,nd)` are read before
            // the arrays (`setbcs.n.d.f:508,514,518`): undefined upstream
            // (#1483).
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "setbcs with a singular surface and nn={nn} reads x(0) and aa(5,0) (setbcs.n.d.f:508,514,518, #1483)"
                ),
            });
        }
        *nd = nn - 1;
        *ny = *nd + 1;
        ny1 = *nd + 2;
        let nd0 = *nd - 1;
        let ang = (an + 1.0_f64) / gm1;
        let as_val = an - ang;
        let dt = 1.0_f64 - x[nd0];

        let u01 = aa.get(5, nd0)? / libm_pow(dt, an);
        let u02 = u01 / (1.0_f64 - (3.0_f64 - an) * dt);
        let corr = (8.0_f64 / ((an + 1.0_f64) * (an + 2.0_f64)))
            * u02
            * libm_pow(dt, an + 1.0_f64)
            / (1.0_f64 - (3.0_f64 - an) * dt);
        let u0 = 2.0_f64 * u02 / (1.0_f64 + f_sqrt_mesa(1.0_f64 + corr));

        if radial {
            // Radial singular surface (`setbcs.n.d.f:631-657`).
            csexpc.y11 = (2.0_f64 * gm1 - 4.0_f64 - sig) / gm1;
            csexpc.yt11 = 0.0_f64;
            saved.c11 = 1.0_f64 + csexpc.y11 * dt;
            csexpc.y13 = 0.0_f64;
            csexpc.yt13 = 0.0_f64;
            saved.c13 = 0.0_f64;

            if an <= f64::from(1.0e-10_f32) {
                csexpc.y21 = -(3.0_f64
                    + 4.0_f64 / gm1
                    + sig * (1.0_f64 + 1.0_f64 / gm1))
                    / sig;
                saved.c21 = 1.0_f64 / sig + csexpc.y21 * dt;
                csexpc.yt21 = 0.0_f64;
            } else {
                csexpc.y21 = (4.0_f64 * as_val - sig * (ang + 1.0_f64))
                    / ((an + 1.0_f64) * sig);
                csexpc.yt21 = u0 / (sig * (an + 1.0_f64));
                saved.c21 = 1.0_f64 / sig
                    + csexpc.y21 * dt
                    + csexpc.yt21 * libm_pow(dt, an + 1.0_f64);
            }
            csexpc.y23 = 0.0_f64;
            csexpc.yt23 = 0.0_f64;
            saved.c23 = 0.0_f64;
        } else if an > f64::from(1.0e-10_f32) {
            let dt_an = libm_pow(dt, an);
            let dt_an1 = libm_pow(dt, an + 1.0_f64);
            let dt_2an1 = libm_pow(dt, 2.0_f64 * an + 1.0_f64);

            csexpc.y11 = -1.0_f64
                - ((els - 3.0_f64) * (1.0_f64 + as_val)
                    + ang * (1.0_f64 + sig))
                    / (an + 1.0_f64);
            csexpc.yt11 =
                (1.0_f64 - alb) * u0 / (gm1 * (2.0_f64 * an + 1.0_f64));
            saved.c11 = 1.0_f64 + csexpc.y11 * dt + csexpc.yt11 * dt_an1;

            csexpc.y13 = ((1.0_f64 + as_val) * els + (el + 1.0_f64) * ang)
                / (an + 1.0_f64);
            csexpc.yt13 = 0.0_f64;
            saved.c13 = csexpc.y13 * dt;

            csexpc.y21 = -els
                + (els * as_val * (6.0_f64 - els)
                    + (1.0_f64 + ang) * (2.0_f64 * els - ell))
                    / (an + 1.0_f64);
            csexpc.yt21 = (1.0_f64 - alb) * els * u0 * as_val
                / ((an + 1.0_f64) * (2.0_f64 * an + 1.0_f64));
            saved.c21 = els + csexpc.y21 * dt + csexpc.yt21 * dt_an1;

            csexpc.y23 = els
                * (1.0_f64
                    + (as_val * (els - 3.0_f64 - el)
                        - 2.0_f64 * (1.0_f64 + ang))
                        / (an + 1.0_f64));
            saved.c23 = -els + csexpc.y23 * dt;

            csexpc.y31 = 0.0_f64;
            csexpc.yt31 = -alb * u0 / (an + 1.0_f64);
            saved.c31 = csexpc.yt31 * dt_an1;

            csexpc.y33 = el - 1.0_f64;
            csexpc.yt33 = u0 / (an + 1.0_f64);
            saved.c33 = 1.0_f64 + csexpc.y33 * dt + csexpc.yt33 * dt_an1;

            csexpc.y41 = 0.0_f64;
            csexpc.yt41 = u0 * alb;
            csexpc.yt241 = u0
                * (alb * as_val * csexpc.y11 + (alb * ang / els) * csexpc.y21
                    - (as_val + (1.0_f64 - alb) * ang) * csexpc.y31
                    + alb * (an * (an - 2.0_f64) - 2.0_f64 - 3.0_f64 * ang))
                / (1.0_f64 + an);
            let denom_sq = libm_pow(2.0_f64 * an + 1.0_f64, 2.0_f64);
            csexpc.ytt41 = u0
                * u0
                * alb
                * (((1.0_f64 - alb) / denom_sq)
                    * (4.0_f64 * an + 1.0_f64
                        - 2.0_f64 * (an + 1.0_f64) / gm1)
                    / gm1
                    + (an + 4.0_f64) / ((an + 1.0_f64) * (an + 2.0_f64)));
            saved.c41 = if anres == 0.0_f64 {
                csexpc.yt41 * dt_an
                    + csexpc.yt241 * dt_an1
                    + csexpc.ytt41 * dt_2an1
            } else {
                csexpc.yt241 * dt_an1 + csexpc.ytt41 * dt_2an1
            };

            csexpc.y43 = -el * (el - 1.0_f64);
            csexpc.yt43 = -u0;
            csexpc.yt243 = u0
                * (alb * as_val * csexpc.y13 + (alb * ang / els) * csexpc.y23
                    - (as_val + (1.0_f64 - alb) * ang) * csexpc.y33
                    + (3.0_f64 * alb * ang - an * (an - 2.0_f64) + 4.0_f64
                        - 2.0_f64 * el))
                / (1.0_f64 + an);
            csexpc.ytt43 =
                -u0 * u0 * (an + 4.0_f64) / ((an + 1.0_f64) * (an + 2.0_f64));
            saved.c43 = if anres == 0.0_f64 {
                -el + csexpc.y43 * dt
                    + csexpc.yt43 * dt_an
                    + csexpc.yt243 * dt_an1
                    + csexpc.ytt43 * dt_2an1
            } else {
                -el + csexpc.y43 * dt
                    + csexpc.yt243 * dt_an1
                    + csexpc.ytt43 * dt_2an1
            };
            saved.us = 0.0_f64;
        } else {
            csexpc.y11 =
                els * (ang - 1.0_f64) - ang * (4.0_f64 + sig) + 2.0_f64;
            csexpc.y13 = (1.0_f64 + el) * ang - els * (ang - 1.0_f64);
            csexpc.y21 = els * (els * ang + 1.0_f64 - 4.0_f64 * ang)
                - ell * (1.0_f64 + ang);
            csexpc.y23 = els * ((1.0_f64 + el - els) * ang - 1.0_f64);
            csexpc.y31 = -3.0_f64;
            csexpc.y33 = 2.0_f64 + el;
            csexpc.y41 =
                3.0_f64 * ang * (-csexpc.y11 + csexpc.y21 / els + csexpc.y31)
                    + 12.0_f64;
            csexpc.y43 = -(6.0_f64 + el * (el + 5.0_f64))
                + 3.0_f64 * ang * (-csexpc.y13 + csexpc.y23 / els + csexpc.y33);

            saved.c11 = 1.0_f64 + csexpc.y11 * dt;
            saved.c13 = csexpc.y13 * dt;
            saved.c21 = els + csexpc.y21 * dt;
            saved.c23 = -els + csexpc.y23 * dt;
            saved.c31 = csexpc.y31 * dt;
            saved.c33 = 1.0_f64 + csexpc.y33 * dt;
            saved.c41 = 3.0_f64 + csexpc.y41 * dt;
            saved.c43 = -(3.0_f64 + el) + csexpc.y43 * dt;
            saved.us = 3.0_f64;
        }
    } else {
        *nd = nn;
        *ny = *nd + 1;
        let nn0 = nn - 1;
        let fctsb1 = 1.0_f64 - bcs.fctsbc;

        let mut c21_iso = 0.0_f64;
        let mut vg_iso = 0.0_f64;
        let mut a_iso = 0.0_f64;
        let mut sigx_iso = 0.0_f64;
        let mut elsx_iso = 0.0_f64;

        if *istsb1 == 1 {
            vg_iso = aa.get(2, nn0)?;
            if aa.get(3, 0)? > f64::from(0.1_f32) {
                gm1 = aa.get(3, nn0)?;
            }
            sigx_iso = sig / aa.get(1, nn0)?;
            elsx_iso = ell / sigx_iso;
            a_iso = vg_iso * (gm1 - 1.0_f64);
            let g0 = a_iso - vg_iso + 4.0_f64;
            let gamma =
                g0 * g0 + 4.0_f64 * (elsx_iso - vg_iso) * (sigx_iso - a_iso);
            if gamma >= 0.0_f64 {
                c21_iso = ((vg_iso - a_iso + f_sqrt_mesa(gamma)) / 2.0_f64
                    - 2.0_f64)
                    / (vg_iso - elsx_iso);
            } else {
                print::ou_pr(
                    "(//1x,10(1h*),' for sig =',1pe13.5,'  gamma =',e13.5,' is negative'/12x,'standard condition used, istsbc reset to 0')",
                    &[print::fr(sig), print::fr(gamma)],
                )?;
                *istsb1 = 0;
                *kdgbcs -= 20;
            }
        }

        if *istsb1 == 9 {
            saved.c11 = 0.0_f64;
            saved.c13 = 0.0_f64;
            saved.c21 = 1.0_f64;
            saved.c23 = 0.0_f64;
            saved.c31 = 0.0_f64;
            saved.c33 = 1.0_f64;
            saved.c41 = 0.0_f64;
            saved.c43 = -el - aa.get(5, nn0)?;
        } else if radial {
            saved.c11 = 1.0_f64;
            saved.c13 = 0.0_f64;
            saved.c23 = 0.0_f64;
            saved.c21 = if *istsb1 == 1 {
                x[nn0] * c21_iso / sigx_iso
            } else {
                fctsb1 * aa.get(1, nn0)? * x[nn0] / sig
            };
        } else {
            saved.c11 = 1.0_f64;
            saved.c13 = 0.0_f64;
            saved.c31 = 0.0_f64;
            saved.c33 = 1.0_f64;
            saved.c41 = aa.get(5, nn0)?;
            saved.c43 = -el - saved.c41;
            if *istsb1 == 1 {
                saved.c21 = elsx_iso * c21_iso;
                saved.c23 = -elsx_iso
                    * (1.0_f64 - (el + 1.0_f64 - elsx_iso) / (vg_iso + a_iso));
            } else {
                let etat = els * aa.get(1, nn0)?;
                saved.c21 = fctsb1 * etat;
                saved.c23 = -aa.get(10, nn0)? * etat;
            }
        }
    }

    if istnrk == 1 {
        if an >= 0.0_f64 {
            cnrkbc.isngsf = 1;
        }
        if ii == 2 {
            cnrkbc.cbc[2][0] = saved.c21;
            cnrkbc.cbc[2][1] = -saved.c11;
            if cnrkbc.isngsf == 0 {
                return Ok(());
            }
            cnrkbc.cavs[0][0] = 1.0_f64 / saved.c11;
            cnrkbc.cavs[1][0] = if radial {
                1.0_f64 / (sig * saved.c11)
            } else {
                els / saved.c11
            };
        } else {
            let delta = saved.c11 * saved.c33 - saved.c31 * saved.c13;
            cnrkbc.cbc[2][1] = -delta;
            cnrkbc.cbc[2][0] = saved.c21 * saved.c33 - saved.c23 * saved.c31;
            cnrkbc.cbc[2][2] = saved.c23 * saved.c11 - saved.c21 * saved.c13;
            cnrkbc.cbc[3][3] = -delta;
            cnrkbc.cbc[3][0] = saved.c41 * saved.c33 - saved.c43 * saved.c31;
            cnrkbc.cbc[3][2] = saved.c43 * saved.c11 - saved.c41 * saved.c13;
            if cnrkbc.isngsf == 0 {
                return Ok(());
            }
            cnrkbc.cavs[0][0] = saved.c33 / delta;
            cnrkbc.cavs[0][2] = -saved.c13 / delta;
            cnrkbc.cavs[1][0] = els * (saved.c31 + saved.c33) / delta;
            cnrkbc.cavs[1][2] = -els * (saved.c11 + saved.c13) / delta;
            cnrkbc.cavs[2][0] = -saved.c31 / delta;
            cnrkbc.cavs[2][2] = saved.c11 / delta;
            cnrkbc.cavs[3][0] =
                (saved.us * saved.c33 + (el + saved.us) * saved.c31) / delta;
            cnrkbc.cavs[3][2] =
                -(saved.us * saved.c13 + (el + saved.us) * saved.c11) / delta;
        }
        return Ok(());
    }

    // Populate surface values `y(:, ny)` (and `y(:, ny1)` when `an >= 0`).
    let ny0 = *ny - 1;
    let ny1_0 = ny1.saturating_sub(1);
    let mut a10 = AS11;
    let mut a30 = AS31;
    let mut k = 1_usize;
    while k <= kex {
        let k0 = k - 1;
        y[ny0 * iy + k0] = a10 * saved.c11 + a30 * saved.c13;
        y[ny0 * iy + k0 + 1] = a10 * saved.c21 + a30 * saved.c23;
        if ii != 2 {
            y[ny0 * iy + k0 + 2] = a10 * saved.c31 + a30 * saved.c33;
            y[ny0 * iy + k0 + 3] = a10 * saved.c41 + a30 * saved.c43;
        }
        if an >= 0.0_f64 {
            y[ny1_0 * iy + k0] = a10;
            y[ny1_0 * iy + k0 + 1] =
                if radial { a10 / sig } else { els * (a10 - a30) };
            if ii != 2 {
                y[ny1_0 * iy + k0 + 2] = a30;
                y[ny1_0 * iy + k0 + 3] = saved.us * a10 - (el + saved.us) * a30;
            }
        }
        a30 = AS32;
        a10 = AS12;
        k += 4;
    }

    Ok(())
}
