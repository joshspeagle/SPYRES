// SPDX-License-Identifier: GPL-3.0-or-later
//! `dopri5` adapter for `spyres-atm` over the verbatim port
//! `spyres_num::mod_dopri5::do_dopri5` (`num/private/mod_dopri5.f`).
//!
//! `atm_t_tau_uniform.f90` and `atm_t_tau_varying.f90` call `dopri5` with
//! per-component `rtol`/`atol` arrays (`itol = 1`), `lout = 0`, and either a
//! `solout` storing one point per accepted step (`iout = 1`) or none
//! (`iout = 0`). A `solout` that sets `irtrn = -1` ends the run with
//! `idid = 2` and no error; only `idid < 0` is an error. The integration
//! itself (step control, stiffness test, `fcn` failures halving the step) is
//! `do_dopri5`.

use crate::types::AtmError;
use spyres_num::mod_dopri5::do_dopri5;
use spyres_num::NumError;
use std::cell::RefCell;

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
        Dopri5AtmError::Failed { idid } => AtmError::ConvergenceFailed {
            context,
            detail: format!("dopri5 failed (idid={idid})"),
        },
        Dopri5AtmError::Undefined(e) => AtmError::ConvergenceFailed {
            context,
            detail: format!("dopri5 reads a value upstream leaves unset: {e}"),
        },
    }
}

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
    /// Any other negative `idid` (`-1` bad input, `-4` stiff with `lout < 0`).
    Failed { idid: i32 },
    /// `do_dopri5` reached a value upstream leaves unset (`#169`).
    Undefined(NumError),
}

/// Integrates $y'(x) = f(x, y)$ with `do_dopri5` and the arguments the atm
/// routines use (`itol = 1`, scalar `errtol` expanded to `rtol(:)`/`atol(:)`,
/// `lout = 0`). `solout` present means `iout = 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dopri5_atm<const N: usize, C, F, S, E>(
    ctx: &mut C,
    x0: f64,
    xend: f64,
    y0: [f64; N],
    h: f64,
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
    let ctx = RefCell::new(ctx);
    let last_err: RefCell<Option<E>> = RefCell::new(None);
    let mut x = x0;
    let mut h = h;
    let mut y = y0;
    let mut work = vec![0.0_f64; 8 * N + 24];
    let mut iwork = vec![0_i32; 21];
    let rtol_a = [rtol; N];
    let atol_a = [atol; N];
    let iout = i32::from(solout.is_some());
    let nmax = i32::try_from(max_steps).unwrap_or(i32::MAX);

    let idid = {
        let mut fcn_cb = |_n: usize, xx: f64, hh: f64, yy: &[f64], f: &mut [f64]| {
            let mut ya = [0.0_f64; N];
            ya.copy_from_slice(&yy[..N]);
            match fcn(&mut **ctx.borrow_mut(), xx, hh, ya) {
                Ok(v) => {
                    f[..N].copy_from_slice(&v);
                    0
                }
                Err(e) => {
                    *last_err.borrow_mut() = Some(e);
                    1
                }
            }
        };
        let mut solout_cb = |nr: i32,
                             xold: f64,
                             xx: f64,
                             _n: usize,
                             yy: &mut [f64],
                             _rw: &mut [f64],
                             _iw: &mut [i32],
                             _interp: spyres_num::mod_dop853::InterpY<'_>,
                             irtrn: &mut i32| {
            if let Some(obs) = solout.as_mut() {
                let mut ya = [0.0_f64; N];
                ya.copy_from_slice(&yy[..N]);
                let nr = usize::try_from(nr).unwrap_or(0);
                if obs(&mut **ctx.borrow_mut(), nr, xold, xx, ya)
                    == SoloutAction::Stop
                {
                    *irtrn = -1;
                }
            }
        };
        do_dopri5(
            N,
            &mut fcn_cb,
            &mut x,
            &mut y,
            xend,
            &mut h,
            max_step_size,
            nmax,
            &rtol_a,
            &atol_a,
            1,
            &mut solout_cb,
            iout,
            &mut work,
            &mut iwork,
            0,
        )
        .map_err(Dopri5AtmError::Undefined)?
    };

    match idid {
        1 | 2 => Ok(Dopri5AtmExit { y, idid }),
        -5 => Err(Dopri5AtmError::InitialCallback(
            last_err
                .into_inner()
                .expect("dopri5 -5 follows a failed fcn"),
        )),
        -2 => Err(Dopri5AtmError::MaxStepsExceeded {
            nmax: if max_steps == 0 { 100_000 } else { max_steps },
        }),
        -3 => Err(Dopri5AtmError::StepTooSmall { x, h }),
        other => Err(Dopri5AtmError::Failed { idid: other }),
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
