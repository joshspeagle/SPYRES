// SPDX-License-Identifier: GPL-3.0-or-later
//! The split burn's Bader-Deuflhard step with one quadrature row (`#2347`):
//! the frozen `stifbs` and `simpr` (`spyres_net::burn_stepper`,
//! `net/private/net_burn_support.f90:187-574`) carrying, beside the `n`
//! abundances `Y`, a variable `E` whose rate `f_E(Y)` depends on `Y` but
//! does not feed back on it. The split burn integrates the reaction
//! neutrino energy this way, where MESA multiplies the loss of the last
//! evaluation by the step (`net/private/net_burn.f90:273`). Departure from
//! MESA (#2347): the loss integrated over the burn.
//!
//! With `E` appended, the semi-implicit midpoint matrix `1 - h J` gains
//! the row `(-h g, 1)`, `g = d f_E / dY`, and a zero column, so each solve
//! is the abundances' solve as before plus `x_E = b_E + h g . x_Y`, one
//! dot product per stage. The abundances therefore take the same values,
//! bit for bit, as in the frozen step, as long as `E` stays out of the
//! error norm (`yscal_e = None`): the work model counts only the `n`
//! abundances and the polynomial extrapolation is per component.

use crate::lu::{getf2, getrs1, LuPattern};
use spyres_math::{f_max_mesa, f_min_mesa};
use spyres_net::burn_stepper::net_pzextr;
use spyres_net::NetError;

const QCOL_IMAX: usize = 13;
const KMAXX: usize = 7;
const STIFBS_IMAX: usize = KMAXX + 1;
const NSEQ: [usize; STIFBS_IMAX + 1] = [0, 2, 6, 10, 14, 22, 34, 50, 70];

/// State kept across consecutive steps, as the frozen `StifbsState`, for
/// `n` abundances and the quadrature variable (`n + 1` entries per
/// vector).
#[derive(Debug, Clone)]
pub struct QuadStifbsState {
    a: [f64; STIFBS_IMAX + 1],
    alf: [[f64; KMAXX + 1]; KMAXX + 1],
    epsold: f64,
    xnew: f64,
    scale: f64,
    red: f64,
    first: bool,
    kmax: usize,
    kopt: usize,
    nvold: usize,
    ysav: Vec<f64>,
    yseq: Vec<f64>,
    yerr: Vec<f64>,
    qcol: Vec<[f64; QCOL_IMAX + 1]>,
    del: Vec<f64>,
    ytemp: Vec<f64>,
    d_pz: Vec<f64>,
    indx: Vec<i32>,
    pat: LuPattern,
}

impl Default for QuadStifbsState {
    fn default() -> Self {
        Self {
            a: [0.0; STIFBS_IMAX + 1],
            alf: [[0.0; KMAXX + 1]; KMAXX + 1],
            epsold: -1.0,
            xnew: -1.0e29,
            scale: 1.0,
            red: 1.0,
            first: true,
            kmax: KMAXX,
            kopt: KMAXX,
            nvold: 0,
            ysav: Vec::new(),
            yseq: Vec::new(),
            yerr: Vec::new(),
            qcol: Vec::new(),
            del: Vec::new(),
            ytemp: Vec::new(),
            d_pz: Vec::new(),
            indx: Vec::new(),
            pat: LuPattern::default(),
        }
    }
}

impl QuadStifbsState {
    /// The state a later step reads (step-size and order control, the
    /// work coefficients), without the scratch vectors, which every step
    /// writes before it reads them and which are sized again at the next
    /// step ([`SplitBurner`](crate::split_burn::SplitBurner) resumes a
    /// burn from this, `#2205`).
    #[must_use]
    pub fn persistent_clone(&self) -> Self {
        Self {
            a: self.a,
            alf: self.alf,
            epsold: self.epsold,
            xnew: self.xnew,
            scale: self.scale,
            red: self.red,
            first: self.first,
            kmax: self.kmax,
            kopt: self.kopt,
            nvold: self.nvold,
            ..Self::default()
        }
    }

    fn ensure_scratch(&mut self, nvar: usize) {
        let m = nvar + 1;
        if self.ysav.len() != m {
            for v in [
                &mut self.ysav,
                &mut self.yseq,
                &mut self.yerr,
                &mut self.del,
                &mut self.ytemp,
                &mut self.d_pz,
            ] {
                v.resize(m, 0.0);
            }
            self.qcol.resize(m, [0.0; QCOL_IMAX + 1]);
            self.indx.resize(nvar, 0);
        }
    }
}

/// One adaptive step of the frozen `stifbs` on `y = (Y_1..Y_n, E)`.
///
/// `dydx` holds the `n + 1` rates at the start; `derivs` fills the `n + 1`
/// rates at a state; `jakob` fills the row-major `n x n` abundance
/// Jacobian `dfdy` and the row `g = d f_E / dY` (length `n`). `yscal` holds
/// the `n` abundance error scales; `yscal_e` is `E`'s, or `None` to leave
/// `E` out of the error norm.
///
/// # Errors
/// As the frozen `stifbs`: the step underflows, or a callback fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn stifbs_quad<W, D, J>(
    y: &mut [f64],
    dydx: &[f64],
    nvar: usize,
    x: &mut f64,
    htry: f64,
    eps: f64,
    (yscal, yscal_e): (&[f64], Option<f64>),
    hdid: &mut f64,
    hnext: &mut f64,
    state: &mut QuadStifbsState,
    (dfdy, g): (&mut [f64], &mut [f64]),
    dmat: &mut [f64],
    work: &mut W,
    derivs: &mut D,
    jakob: &mut J,
) -> Result<(), NetError>
where
    D: FnMut(f64, &mut [f64], &mut [f64], &mut W) -> Result<(), NetError>,
    J: FnMut(
        f64,
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut W,
    ) -> Result<(), NetError>,
{
    const SAFE1: f64 = 0.25;
    const SAFE2: f64 = 0.7;
    const REDMAX: f64 = 1.0e-5;
    const REDMIN: f64 = 0.7;
    const TINY: f64 = 1.0e-30;
    const SCALMX: f64 = 0.1;
    let m = nvar + 1;

    if eps != state.epsold || nvar != state.nvold {
        *hnext = -1.0e29;
        state.xnew = -1.0e29;
        let eps1 = SAFE1 * eps;
        state.a[1] = (NSEQ[1] + 1) as f64;
        for k in 1..=KMAXX {
            state.a[k + 1] = state.a[k] + (NSEQ[k + 1] as f64);
        }
        for iq in 2..=KMAXX {
            for k in 1..iq {
                state.alf[k][iq] = spyres_math::pow(
                    eps1,
                    (state.a[k + 1] - state.a[iq + 1])
                        / ((state.a[iq + 1] - state.a[1] + 1.0)
                            * ((2 * k + 1) as f64)),
                );
            }
        }
        state.epsold = eps;
        state.nvold = nvar;
        // The work model counts the abundances only, so that `E` leaves
        // the order and step choice as they are.
        state.a[1] += nvar as f64;
        for k in 1..=KMAXX {
            state.a[k + 1] = state.a[k] + (NSEQ[k + 1] as f64);
        }
        let mut kopt_found = KMAXX;
        for ko in 2..KMAXX {
            if state.a[ko + 1] > state.a[ko] * state.alf[ko - 1][ko] {
                kopt_found = ko;
                break;
            }
        }
        state.kopt = kopt_found;
        state.kmax = state.kopt;
    }

    state.ensure_scratch(nvar);
    let mut h = htry;
    state.ysav.copy_from_slice(&y[..m]);
    jakob(*x, y, dfdy, g, work)?;

    if h != *hnext || *x != state.xnew {
        state.first = true;
        state.kopt = state.kmax;
    }
    let mut reduct = false;
    state.yseq.fill(0.0);
    state.yerr.fill(0.0);
    let mut err = [0.0_f64; KMAXX + 1];
    state.qcol.fill([0.0_f64; QCOL_IMAX + 1]);
    let mut x_pzextr = [0.0_f64; QCOL_IMAX + 1];
    let mut km = 1_usize;

    'outer: loop {
        let mut k_final = 1_usize;
        let mut converged = false;
        for k in 1..=state.kmax {
            k_final = k;
            state.xnew = *x + h;
            if state.xnew == *x {
                return Err(NetError::IntegrationError(
                    "stepsize too small in stifbs".to_string(),
                ));
            }
            if simpr_quad(
                &state.ysav,
                dydx,
                nvar,
                *x,
                h,
                NSEQ[k],
                &mut state.yseq,
                (dfdy, g),
                dmat,
                (&mut state.indx, &mut state.pat),
                (&mut state.del, &mut state.ytemp),
                work,
                derivs,
            )
            .is_err()
            {
                h *= 0.1;
                reduct = true;
                continue 'outer;
            }
            let h_sub = h / (NSEQ[k] as f64);
            net_pzextr(
                k,
                h_sub * h_sub,
                &state.yseq,
                y,
                &mut state.yerr,
                m,
                &mut state.qcol,
                &mut x_pzextr,
                &mut state.d_pz,
            )?;
            let mut errmax = TINY;
            if k != 1 {
                for i in 0..nvar {
                    // The frozen `if (dum >= errmax)` (NaN-safe).
                    let dum = (state.yerr[i] / yscal[i]).abs();
                    if dum >= errmax {
                        errmax = dum;
                    }
                }
                if let Some(s) = yscal_e {
                    let dum = (state.yerr[nvar] / s).abs();
                    if dum >= errmax {
                        errmax = dum;
                    }
                }
                errmax /= eps;
                km = k - 1;
                err[km] = spyres_math::pow(
                    errmax / SAFE1,
                    1.0 / ((2 * km + 1) as f64),
                );
            }
            if k != 1 && (k >= state.kopt - 1 || state.first) {
                if errmax < 1.0 {
                    converged = true;
                    break;
                }
                if k == state.kmax || k == state.kopt + 1 {
                    state.red = SAFE2 / err[km];
                    break;
                } else if k == state.kopt {
                    if state.alf[state.kopt - 1][state.kopt] < err[km] {
                        state.red = 1.0 / err[km];
                        break;
                    }
                } else if state.kopt == state.kmax {
                    if state.alf[km][state.kmax - 1] < err[km] {
                        state.red =
                            state.alf[km][state.kmax - 1] * SAFE2 / err[km];
                        break;
                    }
                } else if state.alf[km][state.kopt] < err[km] {
                    state.red = state.alf[km][state.kopt - 1] / err[km];
                    break;
                }
            }
        }

        if converged {
            *x = state.xnew;
            *hdid = h;
            state.first = false;
            let mut wrkmin = 1.0e35_f64;
            for kk in 1..=km {
                let fact = f_max_mesa(err[kk], SCALMX);
                let work_k = fact * state.a[kk + 1];
                if work_k < wrkmin {
                    state.scale = fact;
                    wrkmin = work_k;
                    state.kopt = kk + 1;
                }
            }
            *hnext = h / state.scale;
            if state.kopt >= k_final && state.kopt != state.kmax && !reduct {
                let fact = f_max_mesa(
                    state.scale / state.alf[state.kopt - 1][state.kopt],
                    SCALMX,
                );
                if state.a[state.kopt + 1] * fact <= wrkmin {
                    *hnext = h / fact;
                    state.kopt += 1;
                }
            }
            return Ok(());
        }

        state.red = f_max_mesa(f_min_mesa(state.red, REDMIN), REDMAX);
        h *= state.red;
        reduct = true;
    }
}

/// Solves `(1 - h J_aug) x = b` in place in `b` (`n + 1` entries) with the
/// LU factors of the abundance block: the frozen solve of `b[..n]`, then
/// `b[n] += h g . b[..n]`.
fn solve_quad(
    nvar: usize,
    h: f64,
    dmat: &[f64],
    (indx, pat): (&[i32], &LuPattern),
    g: &[f64],
    b: &mut [f64],
) -> Result<(), NetError> {
    let (bs, be) = b.split_at_mut(nvar);
    let info = getrs1(nvar, &dmat[..nvar * nvar], indx, bs, pat)
        .map_err(NetError::IntegrationError)?;
    if info != 0 {
        return Err(NetError::IntegrationError(format!(
            "my_getrs1 failed in simpr with info={info}"
        )));
    }
    let mut dot = 0.0;
    for (gj, bj) in g.iter().zip(bs.iter()) {
        dot += gj * bj;
    }
    be[0] += h * dot;
    Ok(())
}

/// The frozen `simpr` (`net_burn_support.f90:410-574`) on the `n + 1`
/// variables, with the quadrature row solved by [`solve_quad`].
#[allow(clippy::too_many_arguments)]
fn simpr_quad<W, D>(
    y: &[f64],
    dydx: &[f64],
    nvar: usize,
    xs: f64,
    htot: f64,
    nstep: usize,
    yout: &mut [f64],
    (dfdy, g): (&[f64], &[f64]),
    dmat: &mut [f64],
    (indx, pat): (&mut [i32], &mut LuPattern),
    (del, ytemp): (&mut [f64], &mut [f64]),
    work: &mut W,
    derivs: &mut D,
) -> Result<(), NetError>
where
    D: FnMut(f64, &mut [f64], &mut [f64], &mut W) -> Result<(), NetError>,
{
    let m = nvar + 1;
    let h = htot / (nstep as f64);
    for j in 0..nvar {
        for i in 0..nvar {
            dmat[j * nvar + i] = -h * dfdy[i * nvar + j];
        }
        dmat[j * nvar + j] += 1.0;
    }
    let mut info = 0_i32;
    getf2(nvar, &mut dmat[..nvar * nvar], indx, &mut info, pat)
        .map_err(NetError::IntegrationError)?;
    if info != 0 {
        return Err(NetError::IntegrationError(format!(
            "my_getf2 failed in simpr with info={info}"
        )));
    }

    for i in 0..m {
        yout[i] = h * dydx[i];
    }
    solve_quad(nvar, h, dmat, (indx, pat), g, yout)?;
    del[..m].copy_from_slice(&yout[..m]);
    for i in 0..m {
        ytemp[i] = y[i] + del[i];
    }
    let mut x = xs + h;
    derivs(x, ytemp, yout, work)?;

    for _nn in 2..=nstep {
        for i in 0..m {
            yout[i] = h * yout[i] - del[i];
        }
        solve_quad(nvar, h, dmat, (indx, pat), g, yout)?;
        for i in 0..m {
            del[i] += 2.0_f64 * yout[i];
            ytemp[i] += del[i];
        }
        x += h;
        derivs(x, ytemp, yout, work)?;
    }

    for i in 0..m {
        yout[i] = h * yout[i] - del[i];
    }
    solve_quad(nvar, h, dmat, (indx, pat), g, yout)?;
    for i in 0..m {
        yout[i] += ytemp[i];
    }
    Ok(())
}
