//! Hairer's DOPRI5 integrator as in `num/private/mod_dopri5.f`: `do_dopri5`
//! (argument checks and work-array layout), `dopcor` (the integration
//! loop), `hinit` (initial step) and `contd5` (dense output). The
//! coefficients are [`crate::dense_output::cdopri`].
//!
//! `work` and `iwork` keep the Fortran layout (`work(1:7)`, `iwork(1:20)`
//! are parameters and statistics; `y1`, `k1..k6`, `ysti` and the dense
//! store follow from `work(21)`, and `icomp` from `iwork(21)`). Messages
//! upstream writes to unit `lout` are not reproduced; the branches that
//! depend on `lout` are.

use crate::dense_output::cdopri;
use crate::mod_dop853::{fsign, Fcn, Solout};
use crate::NumError;
use spyres_autodiff::{f_max_mesa, f_min_mesa};

// Operand order of every Fortran `min`/`max` follows the reference object
// (`minsd`/`maxsd dst, src`; a NaN or a tie gives `src`), checked in
// `mod_dopri5.o` of the MESA 26.4.1 build. `dopcor`: `max(|y|,|y1|)` at
// 0x268f and 0x3834 (dst `|y|`), `min(fac11/safe, facc1)` at 0x310e,
// `max(1e-4, err)` at 0x31a4, `fac` at 0x3465 and 0x346b, `min(|hnew|,|h|)`
// at 0x34dd. `hinit`: 0x6bc, 0x95c, 0x97e, 0x996 and 0x9a3.
use spyres_math::{pow, pow2};

/// Scalar controls `do_dopri5` hands to `dopcor`.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct DopcorParams {
    /// Maximum step count (`nmax`).
    pub nmax: i32,
    /// Rounding unit (`uround`).
    pub uround: f64,
    /// Stiffness check cadence (`nstiff`).
    pub nstiff: i32,
    /// Safety factor (`safe`).
    pub safe: f64,
    /// Step-size stabilization parameter (`beta`).
    pub beta: f64,
    /// Step-size shrink factor bound (`fac1`).
    pub fac1: f64,
    /// Step-size growth factor bound (`fac2`).
    pub fac2: f64,
}

/// `contd5` (`mod_dopri5.f:547-587`): the dense-output approximation to the
/// `ii`-th component at `x` (Shampine). Unlike `contd8` the search for
/// `ii` in `icomp` has no `exit`, so the last match wins. Returns
/// `(value, ierr)`.
///
/// # Panics
///
/// Panics if `iwork[0]` is negative or the slices are shorter than the
/// Fortran arrays.
#[must_use]
pub fn contd5(ii: i32, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    let nd = usize::try_from(iwork[0]).expect("contd5: negative nd");
    let xold = rwork[0];
    let h = rwork[1];
    let con = |k: usize| rwork[1 + k];
    let mut i = 0_usize;
    for j in 1..=nd {
        if iwork[j] == ii {
            i = j;
        }
    }
    if i == 0 {
        return (0.0, -1);
    }
    let theta = (x - xold) / h;
    let theta1 = 1.0 - theta;
    let value = con(i)
        + theta
            * (con(nd + i)
                + theta1
                    * (con(2 * nd + i)
                        + theta
                            * (con(3 * nd + i) + theta1 * con(4 * nd + i))));
    (value, 0)
}

fn contd5_interp(i: i32, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    contd5(i, x, rwork, iwork)
}

/// `do_dopri5` (`mod_dopri5.f:24-200`). Integrates `y' = f(x, y)` from `x`
/// to `xend`; `x`, `y` and `h` are updated (`work(7)` receives the final
/// `h`, as the reference object does). Returns `idid`: 1 success, 2 stopped
/// by `solout`, -1 bad input, -2 too many steps, -3 step too small, -4
/// stiff (with `lout < 0`), -5 `fcn` failed at the start.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when upstream would read what it
/// never set (`#169`): `iwork(2)` of 2 or 3 passes the input check but
/// leaves the coefficients unset (`mod_dopri5.f:242-249`, #1403), and the
/// dense-output store is not covered by the storage check, which uses
/// `ieys` instead of `ieco` (`mod_dopri5.f:168`, #1404). It also returns
/// an error when `fcn` fails inside `hinit`: upstream returns before setting
/// the step (`mod_dopri5.f:516` against `:540`), and the unset value would
/// become `h` (`:266`) and leave through `work(7)` (`:190`).
///
/// # Panics
///
/// Panics if `n` does not fit in `i32`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn do_dopri5(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    h: &mut f64,
    max_step_size: f64,
    max_steps: i32,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    work: &mut [f64],
    iwork: &mut [i32],
    lout: i32,
) -> Result<i32, NumError> {
    let lwork = work.len();
    let liwork = iwork.len();
    let mut arret = false;
    let nmax = if max_steps == 0 { 100_000 } else { max_steps };
    if max_steps != 0 && nmax <= 0 {
        arret = true;
    }
    let meth = if iwork[1] == 0 { 1 } else { iwork[1] };
    if meth <= 0 || meth >= 4 {
        arret = true;
    }
    let mut nstiff = iwork[3];
    if nstiff == 0 {
        nstiff = 1000;
    }
    if nstiff < 0 {
        nstiff = nmax + 10;
    }
    let nrdens = iwork[4];
    let nrd = usize::try_from(nrdens).unwrap_or(0);
    if nrdens < 0 || nrd > n {
        arret = true;
    } else if nrd == n {
        for i in 1..=nrd {
            iwork[20 + i - 1] = i32::try_from(i).expect("dopri5: n fits i32");
        }
    }
    let uround = if work[0] == 0.0 { 2.3e-16 } else { work[0] };
    if work[0] != 0.0 && (uround <= 1.0e-35 || uround >= 1.0) {
        arret = true;
    }
    let safe = if work[1] == 0.0 { 0.9 } else { work[1] };
    if work[1] != 0.0 && (safe >= 1.0 || safe <= 1.0e-4) {
        arret = true;
    }
    let fac1 = if work[2] == 0.0 { 0.2 } else { work[2] };
    let fac2 = if work[3] == 0.0 { 10.0 } else { work[3] };
    let beta;
    if work[4] == 0.0 {
        beta = 0.04;
    } else if work[4] < 0.0 {
        beta = 0.0;
    } else {
        beta = work[4];
        if beta > 0.2 {
            // `mod_dopri5.f:116-121`.
            arret = true;
        }
    }
    let hmax = if max_step_size == 0.0 {
        xend - *x
    } else {
        max_step_size
    };
    // iey1 = 21, then k1..k6, ysti; ieco = ieys + n.
    let iey1 = 21_usize;
    let ieys = iey1 + 7 * n;
    let ieco = ieys + n;
    let istore = ieys + (3 + 5 * nrd) - 1;
    if istore > lwork {
        arret = true;
    }
    let icomp = 21_usize;
    if icomp + nrd - 1 > liwork {
        arret = true;
    }
    if arret {
        return Ok(-1);
    }
    if meth != 1 {
        return Err(NumError::InvalidParameter(
            "dopri5: iwork(2) of 2 or 3 leaves the coefficients unset \
             upstream (mod_dopri5.f:242-249, #1403, #169)",
        ));
    }
    if ieco - 1 + 3 + 5 * nrd > lwork {
        return Err(NumError::InvalidParameter(
            "dopri5: work too short for the dense-output store, which \
             upstream's storage check misses (mod_dopri5.f:168, #1404, #169)",
        ));
    }
    let params = DopcorParams {
        nmax,
        uround,
        nstiff,
        safe,
        beta,
        fac1,
        fac2,
    };
    let mut stats = [0_i32; 4];
    let idid;
    {
        let (_, rest) = work.split_at_mut(iey1 - 1);
        let (y1, rest) = rest.split_at_mut(n);
        let (k1, rest) = rest.split_at_mut(n);
        let (k2, rest) = rest.split_at_mut(n);
        let (k3, rest) = rest.split_at_mut(n);
        let (k4, rest) = rest.split_at_mut(n);
        let (k5, rest) = rest.split_at_mut(n);
        let (k6, rest) = rest.split_at_mut(n);
        let (ysti, rwork) = rest.split_at_mut(n);
        let icomp_s: Vec<i32> = iwork[icomp - 1..icomp - 1 + nrd].to_vec();
        idid = dopcor(
            n,
            fcn,
            x,
            y,
            xend,
            hmax,
            h,
            rtol,
            atol,
            itol,
            lout,
            solout,
            iout,
            &params,
            [y1, k1, k2, k3, k4, k5, k6, ysti],
            rwork,
            &icomp_s,
            nrd,
            &mut stats,
        )?;
    }
    work[6] = *h;
    iwork[16..20].copy_from_slice(&stats);
    Ok(idid)
}

/// `dopcor` (`mod_dopri5.f:202-543`): the DOPRI5 integration loop. `v` holds
/// `y1, k1..k6, ysti`; `stats` is `(nfcn, nstep, naccpt, nrejct)`.
///
/// # Errors
///
/// Propagates `hinit` `fcn` evaluation failures (`#169`).
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn dopcor(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    hmax_in: f64,
    h_out: &mut f64,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    lout: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    p: &DopcorParams,
    v: [&mut [f64]; 8],
    rwork: &mut [f64],
    icomp: &[i32],
    nrd: usize,
    stats: &mut [i32; 4],
) -> Result<i32, NumError> {
    let [y1, k1, k2, k3, k4, k5, k6, ysti] = v;
    let cf = cdopri();
    let [c2, c3, c4, c5] = cf.c;
    let [e1, e3, e4, e5, e6, e7] = cf.e;
    let a21 = cf.a21;
    let [a31, a32] = cf.a3;
    let [a41, a42, a43] = cf.a4;
    let [a51, a52, a53, a54] = cf.a5;
    let [a61, a62, a63, a64, a65] = cf.a6;
    let [a71, a73, a74, a75, a76] = cf.a7;
    let [d1, d3, d4, d5, d6, d7] = cf.d;
    let (uround, safe, beta, fac1, fac2) =
        (p.uround, p.safe, p.beta, p.fac1, p.fac2);
    let mut h = *h_out;
    let mut facold = 1.0e-4_f64;
    let expo1 = 0.2 - beta * 0.75;
    let facc1 = 1.0 / fac1;
    let facc2 = 1.0 / fac2;
    let posneg = fsign(1.0, xend - *x);
    let mut nonsti = 0_i32;
    let atoli = atol[0];
    let rtoli = rtol[0];
    let mut last = false;
    let mut hlamb = 0.0_f64;
    let mut iasti = 0_i32;
    let mut hnew: f64;
    let idid;
    let mut iwork_l = vec![0_i32; nrd + 1];
    let idx = |i: i32| usize::try_from(i).expect("dopri5: icomp") - 1;
    let nrd_i = i32::try_from(nrd).expect("dopri5: nrd fits i32");
    let mut ierr = fcn(n, *x, h, y, k1);
    if ierr != 0 {
        *h_out = h;
        return Ok(-5);
    }
    let hmax = hmax_in.abs();
    let iord = 5;
    if h == 0.0 {
        let (hh, e) = hinit(
            n, fcn, *x, y, posneg, k1, k2, k3, iord, hmax, atol, rtol, itol,
        );
        if e != 0 {
            // `hinit` returns before setting its result (`mod_dopri5.f:516`
            // against `:540`), so the unset value would become `h` (`:266`)
            // and leave through `work(7)` (`:190`): no defined behaviour.
            return Err(NumError::InvalidParameter(
                "dopri5: fcn failed in hinit; h is unset upstream (#169)",
            ));
        }
        h = hh;
        ierr = e;
    }
    if ierr != 0 {
        *h_out = h;
        return Ok(-5);
    }
    stats[0] += 2;
    let mut reject = false;
    let mut xold = *x;
    let mut irtrn = 0_i32;
    if iout != 0 {
        irtrn = 1;
        let hout = h;
        rwork[0] = xold;
        rwork[1] = hout;
        iwork_l[0] = nrd_i;
        iwork_l[1..=nrd].copy_from_slice(&icomp[..nrd]);
        if iout >= 2 {
            let cont = &mut rwork[2..];
            for j in 1..=nrd {
                let i = idx(icomp[j - 1]);
                cont[j - 1] = y[i];
                cont[nrd + j - 1] = 0.0;
                cont[2 * nrd + j - 1] = 0.0;
                cont[3 * nrd + j - 1] = 0.0;
            }
        }
        solout(
            stats[2] + 1,
            xold,
            *x,
            n,
            y,
            &mut rwork[..3 + 5 * nrd],
            &mut iwork_l,
            &contd5_interp,
            &mut irtrn,
        );
        if irtrn < 0 {
            *h_out = h;
            return Ok(2);
        }
    }
    macro_rules! try_fcn {
        ($e:expr) => {
            if $e != 0 {
                hnew = h / facc1;
                h = hnew;
                continue;
            }
        };
    }
    loop {
        if stats[1] > p.nmax {
            idid = -2;
            break;
        }
        if 0.1 * h.abs() <= x.abs() * uround {
            idid = -3;
            break;
        }
        if (*x + 1.01 * h - xend) * posneg > 0.0 {
            h = xend - *x;
            last = true;
        }
        stats[1] += 1;
        if irtrn >= 2 {
            try_fcn!(fcn(n, *x, h, y, k1));
        }
        for i in 0..n {
            y1[i] = y[i] + h * a21 * k1[i];
        }
        try_fcn!(fcn(n, *x + c2 * h, h, y1, k2));
        for i in 0..n {
            y1[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
        }
        try_fcn!(fcn(n, *x + c3 * h, h, y1, k3));
        for i in 0..n {
            y1[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        }
        try_fcn!(fcn(n, *x + c4 * h, h, y1, k4));
        for i in 0..n {
            y1[i] = y[i]
                + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        }
        try_fcn!(fcn(n, *x + c5 * h, h, y1, k5));
        for i in 0..n {
            ysti[i] = y[i]
                + h * (a61 * k1[i]
                    + a62 * k2[i]
                    + a63 * k3[i]
                    + a64 * k4[i]
                    + a65 * k5[i]);
        }
        let xph = *x + h;
        try_fcn!(fcn(n, xph, h, ysti, k6));
        for i in 0..n {
            y1[i] = y[i]
                + h * (a71 * k1[i]
                    + a73 * k3[i]
                    + a74 * k4[i]
                    + a75 * k5[i]
                    + a76 * k6[i]);
        }
        try_fcn!(fcn(n, xph, h, y1, k2));
        if iout >= 2 {
            let cont = &mut rwork[2..];
            for j in 1..=nrd {
                let i = idx(icomp[j - 1]);
                cont[4 * nrd + j - 1] = h
                    * (d1 * k1[i]
                        + d3 * k3[i]
                        + d4 * k4[i]
                        + d5 * k5[i]
                        + d6 * k6[i]
                        + d7 * k2[i]);
            }
        }
        for i in 0..n {
            k4[i] = (e1 * k1[i]
                + e3 * k3[i]
                + e4 * k4[i]
                + e5 * k5[i]
                + e6 * k6[i]
                + e7 * k2[i])
                * h;
        }
        stats[0] += 6;
        let mut err = 0.0_f64;
        for i in 0..n {
            let sk = if itol == 0 {
                atoli + rtoli * f_max_mesa(y[i].abs(), y1[i].abs())
            } else {
                atol[i] + rtol[i] * f_max_mesa(y[i].abs(), y1[i].abs())
            };
            err += pow2(k4[i] / sk);
        }
        err = (err / n as f64).sqrt();
        let fac11 = pow(err, expo1);
        let mut fac = fac11 / pow(facold, beta);
        fac = f_max_mesa(f_min_mesa(fac / safe, facc1), facc2);
        hnew = h / fac;
        if err <= 1.0 {
            facold = f_max_mesa(1.0e-4, err);
            stats[2] += 1;
            if stats[2] % p.nstiff == 0 || iasti > 0 {
                let mut stnum = 0.0_f64;
                let mut stden = 0.0_f64;
                for i in 0..n {
                    stnum += pow2(k2[i] - k6[i]);
                    stden += pow2(y1[i] - ysti[i]);
                }
                if stden > 0.0 {
                    hlamb = h * (stnum / stden).sqrt();
                }
                if hlamb > 3.25 {
                    nonsti = 0;
                    iasti += 1;
                    if iasti == 15 && lout < 0 {
                        idid = -4;
                        break;
                    }
                } else {
                    nonsti += 1;
                    if nonsti == 6 {
                        iasti = 0;
                    }
                }
            }
            if iout >= 2 {
                let cont = &mut rwork[2..];
                for j in 1..=nrd {
                    let i = idx(icomp[j - 1]);
                    let yd0 = y[i];
                    let ydiff = y1[i] - yd0;
                    let bspl = h * k1[i] - ydiff;
                    cont[j - 1] = y[i];
                    cont[nrd + j - 1] = ydiff;
                    cont[2 * nrd + j - 1] = bspl;
                    cont[3 * nrd + j - 1] = -h * k2[i] + ydiff - bspl;
                }
            }
            k1[..n].copy_from_slice(&k2[..n]);
            y[..n].copy_from_slice(&y1[..n]);
            xold = *x;
            *x = xph;
            if iout != 0 {
                irtrn = 1;
                rwork[0] = xold;
                rwork[1] = h;
                iwork_l[0] = nrd_i;
                iwork_l[1..=nrd].copy_from_slice(&icomp[..nrd]);
                solout(
                    stats[2] + 1,
                    xold,
                    *x,
                    n,
                    y,
                    &mut rwork[..3 + 5 * nrd],
                    &mut iwork_l,
                    &contd5_interp,
                    &mut irtrn,
                );
                if irtrn < 0 {
                    idid = 2;
                    break;
                }
            }
            if last {
                h = hnew;
                idid = 1;
                break;
            }
            if hnew.abs() > hmax {
                hnew = posneg * hmax;
            }
            if reject {
                hnew = posneg * f_min_mesa(hnew.abs(), h.abs());
            }
            reject = false;
        } else {
            hnew = h / f_min_mesa(fac11 / safe, facc1);
            reject = true;
            if stats[2] >= 1 {
                stats[3] += 1;
            }
            last = false;
        }
        h = hnew;
    }
    *h_out = h;
    Ok(idid)
}

/// `hinit` of `mod_dopri5.f` (`:455-545`): the initial step size. Returns
/// `(h, ierr)`; the value is meaningless when `fcn` fails, as upstream
/// returns it unset, and the caller turns that into an error (`#169`).
#[allow(clippy::too_many_arguments)]
pub fn hinit(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: f64,
    y: &[f64],
    posneg: f64,
    f0: &[f64],
    f1: &mut [f64],
    y1: &mut [f64],
    iord: i32,
    hmax: f64,
    atol: &[f64],
    rtol: &[f64],
    itol: i32,
) -> (f64, i32) {
    let mut dnf = 0.0_f64;
    let mut dny = 0.0_f64;
    let atoli = atol[0];
    let rtoli = rtol[0];
    for i in 0..n {
        let sk = if itol == 0 {
            atoli + rtoli * y[i].abs()
        } else {
            atol[i] + rtol[i] * y[i].abs()
        };
        dnf += pow2(f0[i] / sk);
        dny += pow2(y[i] / sk);
    }
    let mut h = if dnf <= 1.0e-10 || dny <= 1.0e-10 {
        1.0e-6
    } else {
        (dny / dnf).sqrt() * 0.01
    };
    h = f_min_mesa(h, hmax);
    h = fsign(h, posneg);
    for i in 0..n {
        y1[i] = y[i] + h * f0[i];
    }
    let ierr = fcn(n, x + h, h, y1, f1);
    if ierr != 0 {
        return (0.0, ierr);
    }
    let mut der2 = 0.0_f64;
    for i in 0..n {
        let sk = if itol == 0 {
            atoli + rtoli * y[i].abs()
        } else {
            atol[i] + rtol[i] * y[i].abs()
        };
        der2 += pow2((f1[i] - f0[i]) / sk);
    }
    der2 = der2.sqrt() / h;
    let der12 = f_max_mesa(der2.abs(), dnf.sqrt());
    let h1 = if der12 <= 1.0e-15 {
        f_max_mesa(h.abs() * 1.0e-3, 1.0e-6)
    } else {
        pow(0.01 / der12, 1.0 / f64::from(iord))
    };
    h = f_min_mesa(f_min_mesa(100.0 * h.abs(), hmax), h1);
    (fsign(h, posneg), 0)
}

/// `dopri5` of `num_dopri5.dek:21-55`: the public entry point, which calls
/// [`do_dopri5`] unchanged.
///
/// # Errors
///
/// As [`do_dopri5`].
///
/// # Panics
///
/// Panics if `n` does not fit in `i32`.
#[allow(clippy::too_many_arguments)]
pub fn dopri5(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    h: &mut f64,
    max_step_size: f64,
    max_steps: i32,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    work: &mut [f64],
    iwork: &mut [i32],
    lout: i32,
) -> Result<i32, NumError> {
    do_dopri5(
        n,
        fcn,
        x,
        y,
        xend,
        h,
        max_step_size,
        max_steps,
        rtol,
        atol,
        itol,
        solout,
        iout,
        work,
        iwork,
        lout,
    )
}
