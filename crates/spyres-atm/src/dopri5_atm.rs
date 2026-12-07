// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact `dopri5` solver for `spyres-atm` (`num/private/mod_dopri5.f`).
//!
//! Preserves MESA `mod_dopri5.f` control flow and numerical behavior needed by
//! `atm_t_tau_uniform.f90` and `atm_t_tau_varying.f90`:
//! - Online `solout(nr, xold, x, y)` callback invoked at start and after every
//!   accepted step, where returning `SoloutAction::Stop` (`irtrn = -1`) exits
//!   cleanly with `idid = 2` (`mod_dopri5.f:291, 423, 457-461`).
//! - Initial `fcn` and `hinit` `fcn` failures return `idid = -5` immediately,
//!   whereas stage 2..7 failures halve the step by `facc1` (`1/0.2 = 5`) and
//!   retry (`mod_dopri5.f:262-268, 307-339`).
//! - NaN error estimates fail `err <= 1.0`, reject the step cleanly, and shrink
//!   `h` using Fortran `min`/`max` (`mod_dopri5.f:372, 434-441`) until hitting
//!   `idid = -3` (or `idid = -2` when `h` itself is `NaN`).
//! - Dormand-Prince stiffness monitoring with `lout = 0` (`mod_dopri5.f:377-396`).

use crate::types::AtmError;
use spyres_math::pow;

/// Maps `Dopri5AtmError<AtmError>` onto `AtmError` matching Fortran `idid < 0`.
pub(crate) fn map_dopri5_atm_error(
    err: Dopri5AtmError<AtmError>,
    context: &'static str,
) -> AtmError {
    match err {
        Dopri5AtmError::InitialCallback(e) => match e {
            AtmError::UnknownId { .. } => e,
            other => AtmError::ConvergenceFailed {
                context,
                detail: format!(
                    "dopri5 initial callback failed (idid=-5): {other}"
                ),
            },
        },
        Dopri5AtmError::MaxStepsExceeded { nmax } => {
            AtmError::ConvergenceFailed {
                context,
                detail: format!("dopri5 exceeded max_steps={nmax} (idid=-2)"),
            }
        }
        Dopri5AtmError::StepTooSmall { x, h } => AtmError::ConvergenceFailed {
            context,
            detail: format!(
                "dopri5 step size too small at x={x}, h={h} (idid=-3)"
            ),
        },
    }
}

const C: [f64; 5] = [0.2, 0.3, 0.8, 8.0 / 9.0, 1.0];
const A21: f64 = 0.2;
const A3: [f64; 2] = [3.0 / 40.0, 9.0 / 40.0];
const A4: [f64; 3] = [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0];
const A5: [f64; 4] = [
    19_372.0 / 6_561.0,
    -25_360.0 / 2_187.0,
    64_448.0 / 6_561.0,
    -212.0 / 729.0,
];
const A6: [f64; 5] = [
    9_017.0 / 3_168.0,
    -355.0 / 33.0,
    46_732.0 / 5_247.0,
    49.0 / 176.0,
    -5_103.0 / 18_656.0,
];
const A7: [f64; 6] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1_113.0,
    125.0 / 192.0,
    -2_187.0 / 6_784.0,
    11.0 / 84.0,
];
const E: [f64; 7] = [
    71.0 / 57_600.0,
    0.0,
    -71.0 / 16_695.0,
    71.0 / 1_920.0,
    -17_253.0 / 339_200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];

/// Control signal returned by a `solout` observer (`irtrn` in `mod_dopri5.f`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoloutAction {
    /// Continue integration (`irtrn = 1`).
    Continue,
    /// Terminate integration cleanly with `idid = 2` (`irtrn = -1`).
    Stop,
}

/// Successful completion of `dopri5_atm`.
#[derive(Debug, Clone)]
pub(crate) struct Dopri5AtmExit<const N: usize> {
    /// Final state vector at termination or `xend`.
    pub(crate) y: [f64; N],
    /// Fortran `idid` status (`1` at `xend`, `2` when stopped by `solout`).
    #[allow(dead_code)]
    pub(crate) idid: i32,
}

/// Failure modes mirroring negative Fortran `idid` codes in `mod_dopri5.f`.
#[derive(Debug, Clone)]
pub(crate) enum Dopri5AtmError<E> {
    /// Initial `fcn` or `hinit` `fcn` returned non-zero `ierr` (`idid = -5`).
    InitialCallback(E),
    /// Exceeded `nmax` integration steps (`idid = -2`).
    MaxStepsExceeded { nmax: usize },
    /// Step size became smaller than roundoff (`idid = -3`).
    StepTooSmall { x: f64, h: f64 },
}

/// Matches gfortran `min(a, b)` semantics when `b` may be `NaN`.
#[inline]
fn fortran_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Matches gfortran `max(a, b)` semantics when `b` may be `NaN`.
#[inline]
fn fortran_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

#[allow(clippy::too_many_arguments)]
fn hinit<const N: usize, C, F>(
    ctx: &mut C,
    fcn: &mut F,
    x: f64,
    y: [f64; N],
    xend: f64,
    posneg: f64,
    f0: &[f64; N],
    hmax: f64,
    atol: f64,
    rtol: f64,
) -> Result<f64, ()>
where
    F: FnMut(&mut C, f64, f64, [f64; N]) -> Result<[f64; N], ()>,
{
    let mut dnf = 0.0_f64;
    let mut dny = 0.0_f64;
    for i in 0..N {
        let sk = atol + rtol * y[i].abs();
        let rf = f0[i] / sk;
        let ry = y[i] / sk;
        dnf += rf * rf;
        dny += ry * ry;
    }
    let mut h = if dnf <= 1.0e-10 || dny <= 1.0e-10 {
        1.0e-6
    } else {
        (dny / dnf).sqrt() * 0.01
    };
    h = fortran_min(h, hmax);
    h = h.copysign(posneg);

    let mut y1 = [0.0_f64; N];
    for i in 0..N {
        y1[i] = y[i] + h * f0[i];
    }
    let f1 = fcn(ctx, x + h, h, y1)?;

    let mut der2 = 0.0_f64;
    for i in 0..N {
        let sk = atol + rtol * y[i].abs();
        let r = (f1[i] - f0[i]) / sk;
        der2 += r * r;
    }
    der2 = der2.sqrt() / h;

    let der12 = fortran_max(der2.abs(), dnf.sqrt());
    let h1 = if der12 <= 1.0e-15 {
        fortran_max(1.0e-6, h.abs() * 1.0e-3)
    } else {
        pow(0.01 / der12, 1.0 / 5.0)
    };
    h = fortran_min(100.0 * h.abs(), fortran_min(h1, hmax));
    let _ = xend;
    Ok(h.copysign(posneg))
}

/// Integrates $y'(x) = f(x, y)$ using `mod_dopri5.f` (`dopcor`) with
/// default tolerances/parameters (`lout = 0`, scalar `rtol = errtol`, `atol = errtol`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dopri5_atm<const N: usize, C, F, S, E>(
    ctx: &mut C,
    x0: f64,
    xend: f64,
    y0: [f64; N],
    mut h: f64,
    max_step_size: f64,
    rtol: f64,
    atol: f64,
    max_steps: usize,
    mut fcn: F,
    mut solout: Option<S>,
) -> Result<Dopri5AtmExit<N>, Dopri5AtmError<E>>
where
    F: FnMut(&mut C, f64, f64, [f64; N]) -> Result<[f64; N], E>,
    S: FnMut(&mut C, usize, f64, f64, [f64; N]) -> SoloutAction,
{
    const UROUND: f64 = 2.3e-16;
    const SAFE: f64 = 0.9;
    const FAC1: f64 = 0.2;
    const FAC2: f64 = 10.0;
    const BETA: f64 = 0.04;
    const NSTIFF: usize = 1000;

    let nmax = if max_steps == 0 { 100_000 } else { max_steps };
    let mut facold = 1.0e-4_f64;
    let expo1 = 0.2_f64 - BETA * 0.75_f64;
    let facc1 = 1.0_f64 / FAC1;
    let facc2 = 1.0_f64 / FAC2;
    let posneg = 1.0_f64.copysign(xend - x0);

    let mut x = x0;
    let mut y = y0;
    let mut last = false;
    let mut hlamb = 0.0_f64;
    let mut iasti = 0_usize;
    let mut nonsti = 0_usize;
    let mut nstep = 0_usize;
    let mut naccpt = 0_usize;
    let mut _nrejct = 0_usize;

    let mut last_err: Option<E> = None;
    let mut k1 = match fcn(ctx, x, h, y) {
        Ok(k) => k,
        Err(e) => return Err(Dopri5AtmError::InitialCallback(e)),
    };

    let hmax_raw = if max_step_size == 0.0 {
        xend - x
    } else {
        max_step_size
    };
    let hmax = hmax_raw.abs();

    if h == 0.0 {
        h = match hinit(
            ctx,
            &mut |c, tx, th, ty| {
                fcn(c, tx, th, ty).map_err(|e| {
                    last_err = Some(e);
                })
            },
            x,
            y,
            xend,
            posneg,
            &k1,
            hmax,
            atol,
            rtol,
        ) {
            Ok(hh) => hh,
            Err(()) => {
                return Err(Dopri5AtmError::InitialCallback(
                    last_err.expect("hinit error captured"),
                ));
            }
        };
    }

    let mut reject = false;
    let mut xold = x;
    if let Some(ref mut obs) = solout {
        if obs(ctx, naccpt + 1, xold, x, y) == SoloutAction::Stop {
            return Ok(Dopri5AtmExit { y, idid: 2 });
        }
    }

    let mut y1 = [0.0_f64; N];
    let mut ysti = [0.0_f64; N];
    let mut k2;
    let mut k3;
    let mut k4;
    let mut k5;
    let mut k6;

    loop {
        if nstep > nmax {
            return Err(Dopri5AtmError::MaxStepsExceeded { nmax });
        }
        if 0.1_f64 * h.abs() <= x.abs() * UROUND {
            return Err(Dopri5AtmError::StepTooSmall { x, h });
        }
        if (x + 1.01_f64 * h - xend) * posneg > 0.0 {
            h = xend - x;
            last = true;
        }
        nstep += 1;

        for i in 0..N {
            y1[i] = y[i] + h * A21 * k1[i];
        }
        k2 = if let Ok(v) = fcn(ctx, x + C[0] * h, h, y1) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            y1[i] = y[i] + h * (A3[0] * k1[i] + A3[1] * k2[i]);
        }
        k3 = if let Ok(v) = fcn(ctx, x + C[1] * h, h, y1) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            y1[i] = y[i] + h * (A4[0] * k1[i] + A4[1] * k2[i] + A4[2] * k3[i]);
        }
        k4 = if let Ok(v) = fcn(ctx, x + C[2] * h, h, y1) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            y1[i] = y[i]
                + h * (A5[0] * k1[i]
                    + A5[1] * k2[i]
                    + A5[2] * k3[i]
                    + A5[3] * k4[i]);
        }
        k5 = if let Ok(v) = fcn(ctx, x + C[3] * h, h, y1) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            ysti[i] = y[i]
                + h * (A6[0] * k1[i]
                    + A6[1] * k2[i]
                    + A6[2] * k3[i]
                    + A6[3] * k4[i]
                    + A6[4] * k5[i]);
        }
        let xph = x + h;
        k6 = if let Ok(v) = fcn(ctx, xph, h, ysti) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            y1[i] = y[i]
                + h * (A7[0] * k1[i]
                    + A7[2] * k3[i]
                    + A7[3] * k4[i]
                    + A7[4] * k5[i]
                    + A7[5] * k6[i]);
        }
        k2 = if let Ok(v) = fcn(ctx, xph, h, y1) {
            v
        } else {
            h /= facc1;
            continue;
        };

        for i in 0..N {
            k4[i] = (E[0] * k1[i]
                + E[2] * k3[i]
                + E[3] * k4[i]
                + E[4] * k5[i]
                + E[5] * k6[i]
                + E[6] * k2[i])
                * h;
        }

        let mut err = 0.0_f64;
        for i in 0..N {
            let sk = atol + rtol * fortran_max(y[i].abs(), y1[i].abs());
            let r = k4[i] / sk;
            err += r * r;
        }
        err = (err / (N as f64)).sqrt();

        let fac11 = pow(err, expo1);
        let fac_lund = fac11 / pow(facold, BETA);
        let fac = fortran_max(facc2, fortran_min(facc1, fac_lund / SAFE));
        let mut hnew = h / fac;

        if err <= 1.0_f64 {
            facold = fortran_max(err, 1.0e-4_f64);
            naccpt += 1;

            if naccpt.is_multiple_of(NSTIFF) || iasti > 0 {
                let mut stnum = 0.0_f64;
                let mut stden = 0.0_f64;
                for i in 0..N {
                    let dn = k2[i] - k6[i];
                    let dd = y1[i] - ysti[i];
                    stnum += dn * dn;
                    stden += dd * dd;
                }
                if stden > 0.0_f64 {
                    hlamb = h * (stnum / stden).sqrt();
                }
                if hlamb > 3.25_f64 {
                    nonsti = 0;
                    iasti += 1;
                } else {
                    nonsti += 1;
                    if nonsti == 6 {
                        iasti = 0;
                    }
                }
            }

            k1 = k2;
            y = y1;
            xold = x;
            x = xph;

            if let Some(ref mut obs) = solout {
                if obs(ctx, naccpt + 1, xold, x, y) == SoloutAction::Stop {
                    return Ok(Dopri5AtmExit { y, idid: 2 });
                }
            }

            if last {
                return Ok(Dopri5AtmExit { y, idid: 1 });
            }
            if hnew.abs() > hmax {
                hnew = hmax.copysign(posneg);
            }
            if reject {
                hnew = fortran_min(hnew.abs(), h.abs()).copysign(posneg);
            }
            reject = false;
        } else {
            hnew = h / fortran_min(facc1, fac11 / SAFE);
            reject = true;
            if naccpt >= 1 {
                _nrejct += 1;
            }
            last = false;
        }
        h = hnew;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dopri5_atm_handles_hinit_solout_stop_and_error_codes() {
        let mut pts = Vec::new();
        let exit = dopri5_atm(
            &mut pts,
            0.0,
            2.0,
            [1.0],
            0.0,
            0.0,
            1.0e-8,
            1.0e-8,
            0,
            |_ctx, _x, _h, y| Ok::<[f64; 1], ()>([y[0]]),
            Some(|ctx: &mut Vec<f64>, _nr, _xold, x, y: [f64; 1]| {
                ctx.push(y[0]);
                if x >= 0.5 {
                    SoloutAction::Stop
                } else {
                    SoloutAction::Continue
                }
            }),
        )
        .expect("solout stop exits with idid=2");
        assert_eq!(exit.idid, 2);
        assert!(pts.len() >= 2);

        let err_init = dopri5_atm(
            &mut (),
            0.0,
            1.0,
            [1.0],
            0.1,
            0.0,
            1.0e-6,
            1.0e-6,
            0,
            |(), _, _, _| Err::<[f64; 1], &str>("boom"),
            None::<fn(&mut (), usize, f64, f64, [f64; 1]) -> SoloutAction>,
        )
        .expect_err("initial failure -> idid=-5");
        assert!(matches!(err_init, Dopri5AtmError::InitialCallback("boom")));

        let err_nmax = dopri5_atm(
            &mut (),
            0.0,
            10.0,
            [1.0],
            0.01,
            0.01,
            1.0e-8,
            1.0e-8,
            3,
            |(), _, _, y| Ok::<[f64; 1], ()>([y[0]]),
            None::<fn(&mut (), usize, f64, f64, [f64; 1]) -> SoloutAction>,
        )
        .expect_err("max_steps exceeded -> idid=-2");
        assert!(matches!(
            err_nmax,
            Dopri5AtmError::MaxStepsExceeded { nmax: 3 }
        ));
    }
}
