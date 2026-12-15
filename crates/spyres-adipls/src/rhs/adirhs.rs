// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS ODE right-hand sides (`adirhs.c.d.f`, `geninh.d.f`), norm (`danorm.d.f`),
//! and eigenfunction scaling (`xlmult.d.f`, `sclasl.c.d.f`).

use spyres_math::{f_sqrt_mesa, libm_exp, libm_log, libm_pow};

use crate::error::AdiplsError;
use crate::gensr::lininh4;
use crate::model::AmdlAa;

use super::{sp_radial_eps, Cincnt, Csexpc, RhsDat, RotDat, XlmultCache};

/// Evaluate the adiabatic oscillation ODE right-hand side matrix `fd(1:ii, 1:ii)`
/// and inhomogeneous forcing `finh`, matching `adirhs`
/// (`adipls/adipack.c/adipls/adirhs.c.d.f:1-252`).
///
/// Honors `#479` (`#169`): if `iturpr == 2` attempts to read `aa(6, n)`
/// when row `6` is unset, returns [`AdiplsError::UnsetAmdlRow`].
///
/// # Errors
/// Returns [`AdiplsError::UnsetAmdlRow`] or [`AdiplsError::InvalidAmdlIndex`]
/// when reading `aa`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]
pub fn adirhs(
    x: f64,
    fd: &mut [[f64; 4]; 4],
    finh: &mut [f64; 8],
    n_1based: usize,
    aa: &AmdlAa,
    rhs: &RhsDat,
    rot: &RotDat,
    cincnt: &Cincnt,
    csexpc: &Csexpc,
) -> Result<(), AdiplsError> {
    let n = n_1based - 1;
    let el = rhs.el;
    let ell = rhs.ell;
    let alb = rhs.alb;
    let els = rhs.els;
    let el1 = rhs.el1;
    let sig = rhs.sig;
    let anres = rhs.anres;
    let iturpr = cincnt.iturpr;
    let icow = cincnt.icow;

    if cincnt.iplneq == 1 {
        let a2 = aa.get(2, n)?;
        let a4 = aa.get(4, n)?;
        fd[0][0] = a2 - el1;
        fd[0][1] = 1.0_f64 - a2 / els;
        fd[1][0] = ell - a4 * els;
        fd[1][1] = a4 - el1;
        finh[0] = 0.0_f64;
        finh[1] = 0.0_f64;
        return Ok(());
    }

    let xi = 1.0_f64 / x;
    let vgt = aa.get(2, n)?;
    let at = aa.get(4, n)?;
    let u = aa.get(5, n)?;

    let (ggt, vg, a) = if iturpr == 1 || iturpr == 8 {
        let ggt = aa.get(10, n)?;
        let vg = ggt * vgt;
        let a = at - (vg - vgt);
        (ggt, vg, a)
    } else {
        (1.0_f64, vgt, at)
    };

    let (vg1, vg0, a1, a0) = if iturpr == 2 {
        let vg1 = aa.get(2, n)?;
        let r6 = aa.get(6, n)?;
        let vg0 = vg1 + r6;
        let a1 = aa.get(4, n)?;
        let a0 = a1 - r6;
        (vg1, vg0, a1, a0)
    } else {
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64)
    };

    if el <= sp_radial_eps() {
        // Radial case (`adirhs.c.d.f:223-251`).
        let qxt = aa.get(1, n)?;
        let qx = ggt * qxt;
        if iturpr == 2 {
            fd[0][0] = (vg0 - 2.0_f64) * xi;
            fd[0][1] = (-vg1 * sig) / ((qx * x) * x);
            fd[1][0] = if icow == 0 {
                1.0_f64 - (qxt * a0 - alb * qx * u) / sig
            } else {
                1.0_f64 - qxt * a0 / sig
            };
            fd[1][1] = a1 * xi;
        } else {
            fd[0][0] = (vgt - 2.0_f64) * xi;
            fd[0][1] = (-vg * sig) / ((qx * x) * x);
            fd[1][0] = if icow == 0 {
                1.0_f64 - (qxt * at - alb * qx * u) / sig
            } else {
                1.0_f64 - qxt * at / sig
            };
            fd[1][1] = at * xi;
        }
        finh[0] = 0.0_f64;
        finh[1] = 0.0_f64;
        return Ok(());
    }

    // Nonradial case (`adirhs.c.d.f:123-219`).
    let etat = els * aa.get(1, n)?;
    let eta = ggt * etat;
    let vge = vg / eta;
    let aet = at * etat;

    if iturpr == 2 {
        fd[0][0] = (vg0 - el1 - 2.0_f64) * xi;
        fd[0][1] = (1.0_f64 - vg1 / eta) * xi;
        fd[1][0] = (ell - eta * a0) * xi;
        fd[1][1] = (a1 - el1 - 1.0_f64) * xi;
    } else {
        fd[0][0] = (vgt - el1 - 2.0_f64) * xi;
        fd[0][1] = (1.0_f64 - vge) * xi;
        fd[1][0] = (ell - aet) * xi;
        fd[1][1] = (at - el1 - 1.0_f64) * xi;
    }

    finh[0] = 0.0_f64;
    finh[1] = 0.0_f64;

    if icow != 0 {
        return Ok(());
    }

    if iturpr == 2 {
        fd[0][2] = -vg1 * xi;
        fd[0][3] = 0.0_f64;
        fd[1][2] = eta * a1 * xi;
        fd[1][3] = 0.0_f64;
        fd[2][0] = 0.0_f64;
        fd[2][1] = 0.0_f64;
        fd[2][2] = (1.0_f64 - el1) * xi;
        fd[2][3] = xi;
        fd[3][0] = -alb * u * a0 * xi;
        fd[3][1] = -alb * u * (vg1 / eta) * xi;
        fd[3][2] = (ell + u * (a1 - 2.0_f64) + (1.0_f64 - alb) * u * vg1) * xi;
        fd[3][3] = (2.0_f64 - el1 - 2.0_f64 * u) * xi;
    } else {
        fd[0][2] = -vg * xi;
        fd[0][3] = 0.0_f64;
        fd[1][2] = eta * at * xi;
        fd[1][3] = 0.0_f64;
        fd[2][0] = 0.0_f64;
        fd[2][1] = 0.0_f64;
        fd[2][2] = (1.0_f64 - el1) * xi;
        fd[2][3] = xi;
        fd[3][0] = -alb * u * at * xi;
        fd[3][1] = -alb * u * vge * xi;
        fd[3][2] = (ell + u * (a - 2.0_f64) + (1.0_f64 - alb) * u * vg) * xi;
        fd[3][3] = (2.0_f64 - el1 - 2.0_f64 * u) * xi;
    }

    finh[4] = 0.0_f64;
    finh[5] = 0.0_f64;

    if anres == 0.0_f64 {
        finh[2] = 0.0_f64;
        finh[3] = 0.0_f64;
        finh[6] = 0.0_f64;
        finh[7] = 0.0_f64;
    } else {
        let t = 1.0_f64 - x;
        let tn = libm_pow(t, anres);
        finh[2] = xi * csexpc.yt41 * tn;
        finh[3] = (fd[3][3] + anres / t) * csexpc.yt41 * tn;
        finh[6] = xi * csexpc.yt43 * tn;
        finh[7] = (fd[3][3] + anres / t) * csexpc.yt43 * tn;
    }

    if rot.irotsl == 1 && rot.em != 0.0_f64 {
        let sigom2 = 1.5_f64 * (aa.get(10, n)? - 1.0_f64) * aa.get(1, n)?;
        let sigom = f_sqrt_mesa(sigom2);
        let sighat = f_sqrt_mesa(sig) + rot.em * sigom;
        let sigfct = sighat * sighat / sig;
        let alpha = 2.0_f64 * rot.em * sigom / sighat;
        let ellfct = ell / (ell - alpha);
        let h1 = ellfct * alpha;
        let zeta = ellfct * etat / sigfct;

        fd[0][0] += h1 * xi;
        fd[0][1] = (zeta - vgt) * xi / etat;
        fd[1][0] = (ell * sigfct - etat * (at + h1 * h1 / zeta)) * xi;
        fd[1][1] -= h1 * xi;
        fd[3][2] =
            (ell + u * (a - 2.0_f64) + (1.0_f64 / ggt - alb) * u * vg) * xi;
    }

    Ok(())
}

/// Dispatch initial-value ODE integration according to `mdintg`, matching
/// `geninh` (`adipls/adipack.c/adipls/geninh.d.f:1-60`).
///
/// `mdintg = 1` calls `lininh`, `2` calls `eiginh` (returning its `icl`),
/// `4` calls `eigin4`, which is an empty subroutine (`geninh.d.f:52-60`), and
/// `5` calls `lininh4`. `mdintg = 3` stops upstream (`geninh.d.f:41-42`).
/// The computed `go to` at `geninh.d.f:30` has no branch for a value outside
/// `1..=5`, so control falls through to label 10 (`geninh.d.f:32-34`) and
/// `lininh` runs, as for `mdintg = 1`.
/// `common/modfac/ ntld` is never assigned in ADIPLS, so `lininh` reads the
/// static zero value (#1399); `r21` is assigned at `lininh.new.d.f:242`.
///
/// # Errors
/// [`AdiplsError::Solver`] for `mdintg = 3`, where upstream stops; an
/// [`AdiplsError::Solver`] where `lininh`, `eiginh` or [`lininh4`] would step
/// outside the mesh; otherwise errors of [`adirhs`].
#[allow(clippy::too_many_arguments)]
pub fn geninh(
    x: &[f64],
    y: &mut [f64],
    ii: usize,
    iy: usize,
    ig: usize,
    isn: isize,
    nd1: usize,
    nn: usize,
    x_start: usize,
    y_start: usize,
    mdintg: i32,
    aa: &AmdlAa,
    rhs: &RhsDat,
    rot: &RotDat,
    cincnt: &Cincnt,
    csexpc: &Csexpc,
) -> Result<i32, AdiplsError> {
    let bad = |m: &str| AdiplsError::Solver {
        routine: "geninh",
        message: format!("{m} (mdintg={mdintg})"),
    };
    match mdintg {
        2 | 1 | i32::MIN..=0 | 6..=i32::MAX => {
            let mut err: Option<AdiplsError> = None;
            // Adapter from the flat `fd(ifd, .)` of upstream's callers to `adirhs`.
            let mut call = |xv: f64,
                            fd: &mut [f64],
                            finh: &mut [f64],
                            ifd: usize,
                            nd: usize,
                            nrow: usize| {
                if err.is_some() {
                    return;
                }
                let mut fd4 = [[0.0_f64; 4]; 4];
                let mut fin8 = [0.0_f64; 8];
                match adirhs(
                    xv, &mut fd4, &mut fin8, nd, aa, rhs, rot, cincnt, csexpc,
                ) {
                    Ok(()) => {
                        for j in 0..nrow {
                            for i in 0..nrow {
                                fd[j * ifd + i] = fd4[i][j];
                            }
                        }
                        for (d, s) in finh.iter_mut().zip(fin8.iter()) {
                            *d = *s;
                        }
                    }
                    Err(e) => err = Some(e),
                }
            };
            let iclcn = if mdintg == 2 {
                crate::gensr_ode::eiginh(
                    x,
                    x_start,
                    y,
                    y_start,
                    |xv, fd, finh, ifd, nd| call(xv, fd, finh, ifd, nd, 2),
                    ii,
                    iy,
                    ig,
                    isn,
                    nd1,
                    nn,
                )?
            } else {
                // `ntld` below is the unset common value, read as zero (#1399).
                let mut r21 = 0.0_f64;
                crate::gensr_ode::lininh(
                    x,
                    x_start,
                    y,
                    y_start,
                    |xv, fd, finh, ifd, nd| call(xv, fd, finh, ifd, nd, ii),
                    ii,
                    iy,
                    ig,
                    isn,
                    nd1,
                    nn,
                    &mut r21,
                    0,
                )?;
                0
            };
            match err {
                Some(e) => Err(e),
                None => Ok(iclcn),
            }
        }
        3 => Err(bad("upstream stops (geninh.d.f:41-42)")),
        4 => Ok(0),
        5 => {
            lininh4(
                x,
                y,
                iy,
                ii,
                ig,
                isn,
                nd1,
                nn,
                x_start,
                y_start,
                |xv, fd, finh, nd| {
                    adirhs(xv, fd, finh, nd, aa, rhs, rot, cincnt, csexpc)
                },
            )?;
            Ok(0)
        }
    }
}

/// Overflow-safe Euclidean norm of `a[..n]` using underflow threshold `eprufl`,
/// matching `danorm` (`adipls/adipack.c/adipls/danorm.d.f:1-34`).
#[must_use]
pub fn danorm(a: &[f64], n: usize, eprufl: f64) -> f64 {
    let mut amx = 0.0_f64;
    for &val in a.iter().take(n) {
        // danorm.d.f:18; `maxsd` with destination `abs(a(i))` (offset 0x6f
        // of `danorm_`): ties and NaN return `amx`.
        let av = val.abs();
        amx = if av > amx { av } else { amx };
    }
    if amx <= 0.0_f64 {
        return 0.0_f64;
    }
    let mut sum = 0.0_f64;
    for &val in a.iter().take(n) {
        let mut b = (val / amx).abs();
        if b < eprufl {
            b = 0.0_f64;
        }
        sum += b * b;
    }
    f_sqrt_mesa(sum) * amx
}

/// Evaluate `y * x**el` with overflow/sign guards and single-call caching,
/// matching `xlmult` (`adipls/adipack.c/adipls/xlmult.d.f:1-124`) and routing `pow`/`log`/`exp`
/// through `spyres_math::libm_*` (`#171`).
///
/// Returns `(value, ierr)`.
pub fn xlmult(
    y: f64,
    x: f64,
    el: f64,
    icxm: i32,
    cache: &mut XlmultCache,
) -> (f64, i32) {
    const ALIMLN: f64 = 85.0_f64;

    if y == 0.0_f64 {
        return (0.0_f64, 0);
    }

    #[allow(clippy::float_cmp)]
    let samex = x == cache.xp && el == cache.elp && icxm == cache.icxp;
    cache.xp = x;
    cache.elp = el;
    cache.icxp = icxm;

    let mut ierr = 0_i32;
    let (mut isx, ax) = if x < 0.0_f64 {
        let ax = -x;
        #[allow(clippy::cast_possible_truncation)]
        let iel = el as i32;
        #[allow(clippy::float_cmp)]
        let s = if f64::from(iel) == el {
            if iel % 2 != 0 {
                -1_i32
            } else {
                1_i32
            }
        } else {
            ierr = -1;
            1_i32
        };
        (s, ax)
    } else if x == 0.0_f64 {
        if el < 0.0_f64 {
            return (0.0_f64, -2);
        }
        if el == 0.0_f64 {
            return (y, 0);
        }
        return (0.0_f64, 0);
    } else {
        (1_i32, x)
    };

    if icxm == 0 {
        if !samex {
            cache.axl = libm_pow(ax, el);
        }
        let xlm = f64::from(isx) * y * cache.axl;
        return (xlm, ierr);
    }

    let ay = if y < 0.0_f64 {
        isx = -isx;
        -y
    } else {
        y
    };
    if !samex {
        cache.axl = el * libm_log(ax);
    }
    let xml = libm_log(ay) + cache.axl;
    if xml.abs() > ALIMLN {
        return (0.0_f64, 1);
    }
    let xlm = f64::from(isx) * libm_exp(xml);
    (xlm, ierr)
}

/// Rescale interior solution by `(x / x(nev1))**(el - 1)` (or exponential in
/// plane-parallel geometry), matching `sclasl` (`adipls/adipack.c/adipls/sclasl.c.d.f:1-45`).
///
/// Indices `nev1` and `nw1` are 1-based.
#[allow(clippy::too_many_arguments)]
pub fn sclasl(
    x: &[f64],
    y: &mut [f64],
    iy: usize,
    _nn: usize,
    ii: usize,
    nev1: usize,
    nw1: usize,
    el: f64,
    iplneq: i32,
    cache: &mut XlmultCache,
) {
    let xev1 = x[nev1 - 1];
    if iplneq == 1 {
        for n in nw1..=nev1 {
            let yy = libm_exp(el * (x[n - 1] - xev1));
            let base = (n - 1) * iy;
            for i in 0..ii {
                y[base + i] *= yy;
            }
        }
    } else {
        let icxm = i32::from(el > 15.0_f64);
        for n in nw1..=nev1 {
            let xx = x[n - 1] / xev1;
            let base = (n - 1) * iy;
            for i in 0..ii {
                let (yy, _) =
                    xlmult(y[base + i], xx, el - 1.0_f64, icxm, cache);
                y[base + i] = yy;
            }
        }
    }
}
